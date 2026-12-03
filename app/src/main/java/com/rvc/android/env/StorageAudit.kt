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
 * 后端代码、上传缓存、成品输出、TTS 图与权重（两个版本各 1.5GB）、QNN 运行时
 * （93MB）、各种下载中转文件。设置页原来只有「上传缓存 / 成品输出」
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
                val (bytes, files) = measure(child, seen)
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

    /** 递归量一个目录；[seen] 跨条目共享，保证硬链接只算一次。 */
    private fun measure(dir: File, seen: MutableSet<Any>): Pair<Long, Int> {
        var bytes = 0L
        var files = 0
        dir.walkTopDown().forEach { f ->
            if (!f.isFile) return@forEach
            files++
            val key = runCatching {
                Files.readAttributes(f.toPath(), BasicFileAttributes::class.java).fileKey()
            }.getOrNull()
            if (key == null || seen.add(key)) bytes += f.length()
        }
        return bytes to files
    }
}
