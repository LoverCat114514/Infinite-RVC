package com.rvc.android.env

import android.content.Context
import java.io.File
import java.nio.file.Files
import java.nio.file.attribute.BasicFileAttributes

/**
 * `rvc-env/` 目录的占用审计。
 *
 * ## 为什么需要它
 *
 * 这个 App 的磁盘占用散在十几个子目录里：rootfs 解包、proot 二进制、Python
 * 后端代码、上传缓存、成品输出、导出的 ONNX 加速图（每个模型约 105MB）、
 * 各种下载中转文件。设置页原来只有「上传缓存 / 成品输出」
 * 两个数字，剩下的全看不见 —— 用户感觉「明明没存多少东西，怎么就占了十几 G」，
 * 而且旧 bug 版本留下的残留文件根本找不到入口清。
 *
 * 这里把 `rvc-env/` 下**所有**子目录逐个量出来，标明哪些能删、删了会怎样，
 * 让用户自己决定。
 *
 * ## 硬链接去重
 *
 * 硬链接与符号链接都按去重后的真实占用统计，
 * 两个目录各报 306MB 会让总占用虚高一倍。按 `fileKey()` 去重。
 *
 * ## models/ 里的 .onnx 单独成条
 *
 * `.pth` 是用户自己的东西（USER_DATA，不给删），但 `.onnx` 是 App 自己导出来的
 * 可重建产物（每个约 105MB）。混在「声音模型」里既看不见也删不掉，
 * 所以量 models 时把它们排除，再逐个加成 CACHE 条目。
 */
object StorageAudit {

    /** 一个子目录/文件的占用条目。 */
    data class Entry(
        val id: String,
        val label: String,
        val detail: String,
        val bytes: Long,
        val files: Int,
        val mode: Mode,
        val path: File,
    )

    enum class Mode {
        /** 缓存或可重建物，删了自动重下/重建，给删。 */
        CACHE,

        /** 用户自己的东西（模型、成品、上传的音频），不给删 —— 误删无法恢复。 */
        USER_DATA,

        /** 运行环境本体，删了要重新初始化几十分钟，给删但强提示。 */
        RUNTIME,
    }

    /**
     * 已知目录的展示信息。
     *
     * 没列在这里的子目录一律当缓存处理（旧版本残留就是这种），
     * 这样「不知道哪来的占用」也能被看见、被清掉。
     */
    private data class Meta(val label: String, val detail: String, val mode: Mode)

    private val KNOWN = linkedMapOf(
        "env" to Meta("Ubuntu 运行环境", "rootfs 解包后的完整根文件系统", Mode.RUNTIME),
        "app" to Meta("后端代码", "Python 后端工作副本", Mode.RUNTIME),
        "bin" to Meta("proot 等工具", "启动 guest 用的二进制", Mode.RUNTIME),
        "models" to Meta("声音模型", "你导入的 .pth / .index，删了不可恢复", Mode.USER_DATA),
        "outputs" to Meta("成品输出", "转换与合成结果，删了不可恢复", Mode.USER_DATA),
        "uploads" to Meta("上传缓存", "导入的待处理音频，可重新导入", Mode.CACHE),
        "logs" to Meta("运行日志", "排错用，删了不影响功能", Mode.CACHE),
        "cache" to Meta("组件下载缓存", "可选组件的中转文件", Mode.CACHE),
        "tmp" to Meta("临时目录", "proot 的 shm 与临时文件", Mode.CACHE),
        "update" to Meta("更新包", "应用内更新下载的 apk", Mode.CACHE),
    )

    /** 导出时后端在 models/ 里建的临时目录名（见 server.py 的 ONNX_TMP_DIR）。 */
    private const val ONNX_EXPORT_DIR = ".onnx-export"

    /** ONNX 条目的 id 前缀，用来把它和普通目录条目区分开。 */
    private const val ONNX_ID_PREFIX = "onnx:"

    /**
     * 条目是否是导出的 Synthesizer ONNX。
     *
     * 返回模型名（不含 .onnx），不是则返回 null。调用方据此改走后端删除接口，
     * 让后端顺手卸掉已加载的 session —— 文件没了内存里还留着 105MB 的图
     * 就白占了。
     */
    fun onnxModelName(entry: Entry): String? {
        if (!entry.id.startsWith(ONNX_ID_PREFIX)) return null
        return entry.id.removePrefix(ONNX_ID_PREFIX).removeSuffix(".onnx")
    }

    /** 根目录下的独立文件（不在任何子目录里）。 */
    private val ROOT_FILES = mapOf(
        "rootfs.tar.gz" to Meta("rootfs 压缩包", "解包完成后就没用了", Mode.CACHE),
    )

    /**
     * 扫描全部占用，按字节数从大到小排。
     *
     * 必须跑在后台线程 —— 几万个文件 stat 一遍。
     */
    fun scan(context: Context): List<Entry> {
        val root = EnvPaths.root(context)
        if (!root.isDirectory) return emptyList()

        val seen = HashSet<Any>()
        val out = ArrayList<Entry>()

        root.listFiles()?.forEach { child ->
            if (child.isDirectory) {
                val meta = KNOWN[child.name]
                    ?: Meta(child.name, "旧版本残留或未识别的目录", Mode.CACHE)
                val isModels = child.name == "models"
                // models/ 里的 .onnx 单独成条（能重新导出，属于可清理内容），
                // 量 models 本身时要把它们排除掉，否则总占用会重复计算。
                val (bytes, files) = measure(
                    child,
                    seen,
                    if (isModels) {
                        { f ->
                            (f.isDirectory && f.name == ONNX_EXPORT_DIR) ||
                                (!f.isDirectory && f.extension.equals("onnx", ignoreCase = true))
                        }
                    } else {
                        { false }
                    },
                )
                if (bytes > 0L) {
                    out += Entry(
                        id = child.name,
                        label = meta.label,
                        detail = if (meta === KNOWN[child.name]) meta.detail
                        else "未识别的目录：${child.name}",
                        bytes = bytes,
                        files = files,
                        mode = meta.mode,
                        path = child,
                    )
                }
                if (isModels) {
                    child.listFiles()?.forEach { f ->
                        if (!f.isFile) return@forEach
                        if (!f.extension.equals("onnx", ignoreCase = true)) return@forEach
                        if (f.length() <= 0L) return@forEach
                        fileKeyOf(f)?.let { seen.add(it) }
                        out += Entry(
                            id = ONNX_ID_PREFIX + f.name,
                            label = "ONNX 加速 · " + f.nameWithoutExtension,
                            detail = "导出的 Synthesizer 加速图（v2 40k 约 105MB），" +
                                "删了能在模型卡上重新导出",
                            bytes = f.length(),
                            files = 1,
                            mode = Mode.CACHE,
                            path = f,
                        )
                    }
                    val tmp = File(child, ONNX_EXPORT_DIR)
                    if (tmp.isDirectory) {
                        val (tb, tf) = measure(tmp, seen)
                        if (tb > 0L) {
                            out += Entry(
                                id = "onnx-export-tmp",
                                label = "ONNX 导出临时文件",
                                detail = "导出中断留下的半成品。导出进行中不要清理",
                                bytes = tb,
                                files = tf,
                                mode = Mode.CACHE,
                                path = tmp,
                            )
                        }
                    }
                }
            } else if (child.isFile && child.length() > 0L) {
                val meta = ROOT_FILES[child.name]
                out += Entry(
                    id = child.name,
                    label = meta?.label ?: child.name,
                    detail = meta?.detail ?: "根目录下的文件",
                    bytes = child.length(),
                    files = 1,
                    mode = meta?.mode ?: Mode.CACHE,
                    path = child,
                )
            }
        }
        return out.sortedByDescending { it.bytes }
    }

    /** 总占用（硬链接去重后）。 */
    fun total(entries: List<Entry>): Long = entries.sumOf { it.bytes }

    /** 可清理的总量（只算 CACHE，运行环境和用户数据不算）。 */
    fun reclaimable(entries: List<Entry>): Long =
        entries.filter { it.mode == Mode.CACHE }.sumOf { it.bytes }

    /**
     * 删除一个条目，返回实际释放的字节数。
     *
     * 删完不回读磁盘算增量 —— 硬链接会让增量算不准，直接用删之前量好的值。
     */
    fun delete(entry: Entry): Long {
        val before = entry.bytes
        runCatching {
            if (entry.path.isDirectory) entry.path.deleteRecursively()
            else entry.path.delete()
        }
        return before
    }

    /** 清掉所有 CACHE 条目。 */
    fun deleteAllCache(entries: List<Entry>): Long {
        var freed = 0L
        entries.filter { it.mode == Mode.CACHE }.forEach { freed += delete(it) }
        return freed
    }

    // ---------------------------------------------------------------- 内部

    /** 文件的 inode 标识；读不到时返回 null（按未去重处理）。 */
    private fun fileKeyOf(f: File): Any? = runCatching {
        Files.readAttributes(f.toPath(), BasicFileAttributes::class.java).fileKey()
    }.getOrNull()

    /**
     * 递归量一个目录；[seen] 跨条目共享，保证硬链接只算一次。
     *
     * [exclude] 命中的文件不计入、命中的目录整个剪掉（不往下走）。
     */
    private fun measure(
        dir: File,
        seen: MutableSet<Any>,
        exclude: (File) -> Boolean = { false },
    ): Pair<Long, Int> {
        var bytes = 0L
        var files = 0
        dir.walkTopDown().onEnter { !exclude(it) }.forEach { f ->
            if (!f.isFile || exclude(f)) return@forEach
            files++
            val key = fileKeyOf(f)
            if (key == null || seen.add(key)) bytes += f.length()
        }
        return bytes to files
    }
}
