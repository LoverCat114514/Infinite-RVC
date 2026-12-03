package com.rvc.android.env

import android.content.Context
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.TimeUnit

/**
 * 可选组件的按需安装。
 *
 * 为什么要有这个：
 *
 * 后端的四种音高提取方法里，有两条依赖不是必需的：
 *
 *  · `pm`    需要 `praat-parselmouth` —— PyPI 上只有源码的 C++ 包（解压后 111MB、
 *            1681 个 C/C++ 文件），没有 aarch64 wheel，在手机上编译十几分钟起步
 *            且极易被 OOM killer 杀掉。所以本项目自行编译好 .so 随 APK 预置，
 *            安装只是解压，几百毫秒完成，全程离线。
 *
 *  · `rmvpe` 需要 `rmvpe.pt` 权重 —— 173MB，没法塞进 APK（会让安装包从 9MB
 *            涨到 180MB，且绝大多数人用 harvest 就够）。所以走联网按需下载，
 *            支持断点续传与多源回退。
 *
 * 两者都不进首启安装流程：让永远用 harvest 的用户替它们付代价是不合理的，
 * 之前正是 parselmouth 把安装卡在第 9/14 步。
 *
 * 安装日志走独立通道（[LogStore.optional]），不干扰环境安装的进度。
 */
object OptionalPkg {

    /** 组件的获取方式。 */
    enum class Kind {
        /** 随 APK 预置的已编译扩展模块（assets 里的 .xz），安装即解压。 */
        ASSET_MODULE,

        /** 联网下载的模型权重，落到 app 工作目录。 */
        REMOTE_FILE,

        /**
         * 联网下载的归档包（.tar.xz），解压到 app 私有目录下的某个子目录。
         *
         * 与 [REMOTE_FILE] 的区别：那个是单个文件、落地即用；这个是一个目录里
         * 的一组文件，下完要解压，判定"已装好"也要看目录内容而不是单个文件长度。
         */
    }

    /**
     * 一个可选组件。
     *
     * @param id            稳定标识，用于日志与并发控制
     * @param title         界面标题
     * @param why           一句话说明用途与代价
     * @param kind          获取方式
     * @param pipName       pip 包名（仅 ASSET_MODULE 的兜底 pip 路径使用）
     * @param importName    探测用的 Python 模块名（仅 ASSET_MODULE）
     * @param asset         assets 路径（仅 ASSET_MODULE）
     * @param remoteUrls    下载源，按顺序回退（仅 REMOTE_FILE）
     * @param guestDest     相对 app 工作目录的落地路径（仅 REMOTE_FILE）
     * @param minBytes      认为文件完整的最小字节数
     * @param sizeLabel     界面展示的体积描述
     */
    data class Pkg(
        val id: String,
        val title: String,
        val why: String,
        val kind: Kind,
        val pipName: String = "",
        val importName: String = "",
        val asset: String? = null,
        val remoteUrls: List<String> = emptyList(),
        val guestDest: String = "",
        val minBytes: Long = 0L,
        val sizeLabel: String = "",
    )

    val PARSELMOUTH = Pkg(
        id = "parselmouth",
        title = "praat-parselmouth（PM 音高提取）",
        why = "只有「PM（快速）」方法需要。已内置编译好的扩展模块，安装只需解压，几秒完成。",
        kind = Kind.ASSET_MODULE,
        pipName = "praat-parselmouth",
        importName = "parselmouth",
        asset = "optional/parselmouth.cpython-310-aarch64-linux-gnu.so.xz",
        minBytes = 30_000_000L,
        sizeLabel = "36MB（已内置）",
    )

    val RMVPE = Pkg(
        id = "rmvpe",
        title = "RMVPE 音高模型（RMVPE 音高提取）",
        why = "只有「RMVPE（最高精度）」方法需要。模型权重约 173MB，需联网下载，支持断点续传。",
        kind = Kind.REMOTE_FILE,
        // 国内镜像优先，官方源垫底：绝大多数用户不挂梯子也能下完。
        // 三家镜像的同一份文件已交叉核对为同一二进制
        // （sha256 = 6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193）。
        remoteUrls = listOf(
            // HuggingFace 国内镜像（大陆 IP 直出；海外 IP 会 308 跳回原站，由 OkHttp 跟随）
            "https://hf-mirror.com/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
            // 码云上的 HF 模型镜像，国内直连。走 LFS，需带 Referer（见 downloadOne）
            "https://gitee.com/hf-models/VoiceConversionWebUI/raw/main/rmvpe.pt",
            // 另一家 HF 镜像站，作为 hf-mirror.com 的替补
            "https://hf-mirror.net/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
            // 官方源，国内需梯子，最后兜底
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt",
        ),
        guestDest = "assets/rmvpe/rmvpe.pt",
        // 官方 rmvpe.pt 为 181184272 字节；放宽到 170MB 容忍镜像的微小差异。
        minBytes = 170_000_000L,
        sizeLabel = "173MB（需下载）",
    )

    /**
     * HuBERT 特征提取权重。
     *
     * 它是**推理必需**的，不是可选项 —— 放在这里是因为它的获取方式与 rmvpe
     * 完全一样（同一个 HF 仓库、同一批镜像、同样的断点续传），复用一套下载
     * 代码比在 bootstrap 里再写一遍可靠。
     *
     * 为什么需要它单独可装：bootstrap 里 hubert 下载失败会让整个安装失败
     * （否则用户会得到一个"环境就绪"但一转换就报 FileNotFoundError 的空壳）。
     * 但失败后让用户重跑一遍 apt + pip（十几分钟）只为补一个 180MB 的文件
     * 是荒谬的，所以这里提供单独补下载的入口。
     */
    val HUBERT = Pkg(
        id = "hubert",
        title = "HuBERT 特征提取权重（必需）",
        why = "所有音高提取方法都依赖它。约 181MB，需联网下载，支持断点续传。",
        kind = Kind.REMOTE_FILE,
        remoteUrls = listOf(
            "https://hf-mirror.com/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
            "https://gitee.com/hf-models/VoiceConversionWebUI/raw/main/hubert_base.pt",
            "https://hf-mirror.net/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
            "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
        ),
        guestDest = "assets/hubert/hubert_base.pt",
        // 官方 189507909 字节，放宽到 150MB 容忍镜像差异（与 bootstrap.sh 一致）
        minBytes = 150_000_000L,
        sizeLabel = "181MB（需下载）",
    )

    /**
     * HuBERT ONNX 加速模型（v1 用 layer9，v2 用 layer12）。
     *
     * 为什么值得做：HuBERT 特征提取是整个流程里最重的一段，ONNX Runtime 的
     * XNNPACK EP 在手机 ARM 上比 PyTorch CPU 后端快得多（构建机实测 layer9
     * 8 秒音频 0.80s、layer12 1.10s）。
     *
     * 为什么不进 APK：两个文件共 671MB，会把安装包从 9MB 撑到 680MB。
     * 绝大多数用户用 harvest 就够，不该让他们为这个付体积代价。
     *
     * 为什么放 GitHub Release 而不是 HuggingFace：这是本项目自己导出的产物
     * （opset 17、动态帧维度、输入已 pad 到 640 倍数），和上游权重不是一回事，
     * 放自己仓库便于版本对齐。国内走反代，实测三家反代都能 206 续传。
     */
    val HUBERT_ONNX_V1 = Pkg(
        id = "hubert_onnx_v1",
        title = "HuBERT ONNX 加速（v1 模型）",
        why = "只有 RVC v1 模型能用。开启后特征提取走 ONNX Runtime，比 PyTorch 快。约 280MB，需联网下载。",
        kind = Kind.REMOTE_FILE,
        remoteUrls = onnxUrls("hubert_layer9.onnx"),
        guestDest = "assets/hubert/hubert_layer9.onnx",
        // 实际 293506349 字节
        minBytes = 280_000_000L,
        sizeLabel = "280MB（需下载）",
    )

    val HUBERT_ONNX_V2 = Pkg(
        id = "hubert_onnx_v2",
        title = "HuBERT ONNX 加速（v2 模型）",
        why = "只有 RVC v2 模型能用。开启后特征提取走 ONNX Runtime，比 PyTorch 快。约 360MB，需联网下载。",
        kind = Kind.REMOTE_FILE,
        remoteUrls = onnxUrls("hubert_layer12.onnx"),
        guestDest = "assets/hubert/hubert_layer12.onnx",
        // 实际 377859897 字节
        minBytes = 360_000_000L,
        sizeLabel = "360MB（需下载）",
    )

    /**
     * ONNX 资产的下载源。
     *
     * GitHub Release 直链在国内时通时不通，所以反代排在前面。顺序按构建机
     * 2026-12-03 串行实测的 1MB 分片速度排（gh-proxy.com 0.9MB/s >
     * gh-proxy.org 0.5MB/s > ghfast.top 0.3MB/s > ghproxy.net 0.15MB/s），
     * 全部返回 206，断点续传可用。直连最后兜底。
     */
    private fun onnxUrls(fileName: String): List<String> {
        val direct =
            "https://github.com/LoverCat114514/Infinite-RVC/releases/download/onnx-hubert-v1/$fileName"
        return listOf(
            "https://gh-proxy.com/$direct",
            "https://gh-proxy.org/$direct",
            "https://ghfast.top/$direct",
            "https://ghproxy.net/$direct",
            direct,
        )
    }

    val ALL =
        listOf(PARSELMOUTH, HUBERT, RMVPE, HUBERT_ONNX_V1, HUBERT_ONNX_V2)

    /** 已装上的 ONNX 加速模型（可能 0、1 或 2 个）。 */
    fun installedOnnx(context: Context): List<Pkg> =
        listOf(HUBERT_ONNX_V1, HUBERT_ONNX_V2).filter { isInstalled(context, it) }

    /**
     * 推理必需但当前缺失的组件。
     *
     * 供启动自检与界面横幅使用：权重没下来时不能让用户去点「补齐依赖」
     * （那会重跑 apt/pip，十几分钟且修不好这个问题），要直接补下载。
     */
    fun missingRequired(context: Context): List<Pkg> =
        listOf(HUBERT).filterNot { isInstalled(context, it) }

    fun byId(id: String): Pkg? = ALL.firstOrNull { it.id == id }

    /**
     * 某个音高提取方法需要哪个可选组件；不需要则返回 null。
     *
     * harvest / crepe 的依赖是必需的，已随环境装好，这里返回 null。
     */
    fun requiredBy(f0Method: String): Pkg? = when (f0Method) {
        "pm" -> PARSELMOUTH
        "rmvpe" -> RMVPE
        else -> null
    }

    /** 某个模型版本能用的 ONNX 加速包。 */
    fun onnxFor(version: String): Pkg =
        if (version == "v2") HUBERT_ONNX_V2 else HUBERT_ONNX_V1

    /** 是不是 ONNX 加速包（界面文案要区分，它不改音高方法）。 */
    fun isOnnx(pkg: Pkg): Boolean =
        pkg.id == HUBERT_ONNX_V1.id || pkg.id == HUBERT_ONNX_V2.id

    interface Listener {
        /** 进度提示（主线程外的调用方自行切线程）。 */
        fun onLog(line: String) = Unit

        /**
         * 进度变化。
         *
         * @param percent 0..100；总长度未知时为 -1（此时只能看 [detail] 里的已下载量）
         * @param detail  形如 "12.3 / 25.7 MB · 6.8 MB/s" 的可直接显示的文案
         */
        fun onProgress(percent: Int, detail: String) = Unit

        fun onDone(success: Boolean, message: String) {}
    }

    private val installLock = Any()
    private val observers = CopyOnWriteArrayList<Listener>()

    @Volatile
    private var running: String? = null

    /** 当前进度，供界面随时取（不依赖回调时机）。 */
    @Volatile
    private var progressPct: Int = 0

    @Volatile
    private var progressDetail: String = ""

    /**
     * 只观察进度，不发起安装。
     *
     * [install] 的 listener 只在真正开始安装那一次有效；已经在下的时候再进
     * 抽屉就只能靠这个挂上去，否则进度条是死的。
     */
    fun addObserver(listener: Listener) {
        observers.addIfAbsent(listener)
    }

    fun removeObserver(listener: Listener) {
        observers.remove(listener)
    }

    /** 界面轮询用：拿当前进度快照。没有任务在跑时返回 null。 */
    fun progressSnapshot(): Pair<Int, String>? =
        if (running == null) null else progressPct to progressDetail

    /**
     * 上报进度。
     *
     * 只广播不落盘 —— 进度一秒能变好几次，写进日志通道会把有用的行冲掉。
     */
    private fun reportProgress(percent: Int, detail: String) {
        progressPct = percent
        progressDetail = detail
        for (l in observers) {
            try {
                l.onProgress(percent, detail)
            } catch (_: Exception) {
            }
        }
    }

    fun isInstalling(id: String): Boolean = running == id

    fun isAnyRunning(): Boolean = running != null

    /** 正在安装的组件 id，供界面显示文案。 */
    fun runningId(): String? = running

    /**
     * 检查是否已就绪。
     *
     * ASSET_MODULE 用 proot 内 import 探测 —— 文件名对不代表 ABI 对；
     * REMOTE_FILE 只看文件存在且尺寸达标 —— 权重文件没有可靠的快速校验手段，
     * 尺寸是唯一能秒判的信号（下载时已经做过长度校验）。
     */
    fun isInstalled(context: Context, pkg: Pkg): Boolean = when (pkg.kind) {
        Kind.ASSET_MODULE -> probeImport(context, pkg)
        Kind.REMOTE_FILE -> {
            val f = remoteTarget(context, pkg)
            f.isFile && f.length() >= pkg.minBytes
        }
    }

    private fun probeImport(context: Context, pkg: Pkg): Boolean {
        val log = File(EnvPaths.logsDir(context), "optional-probe.log")
        return try {
            ProotRunner(context).execSync(
                listOf("/bin/bash", "-lc", "python3 -c 'import ${pkg.importName}'"),
                log
            ) == 0
        } catch (e: Exception) {
            RvcLog.e("optional: probe ${pkg.id} failed", e)
            false
        }
    }

    /** REMOTE_FILE 的宿主侧落地路径。app 工作目录在 proot 内就是 /root/rvc-app。 */
    private fun remoteTarget(context: Context, pkg: Pkg): File =
        File(EnvPaths.appRoot(context), pkg.guestDest)

    /** 把 guest 路径转成给用户看的路径，避免界面里出现宿主私有目录。 */
    fun guestPathOf(pkg: Pkg): String =
        if (pkg.kind == Kind.REMOTE_FILE) "/root/rvc-app/${pkg.guestDest}" else ""

    /**
     * 安装。
     *
     * 同一时刻只允许一个组件在装：两个组件都是 IO 密集 + 写同一个 app 目录，
     * 并发只会互相拖慢，且日志通道会交错到无法阅读。
     */
    fun install(context: Context, pkg: Pkg, listener: Listener? = null) {
        listener?.let { observers.addIfAbsent(it) }
        synchronized(installLock) {
            if (running != null) {
                broadcast("已有组件在安装（${running}），本次只观察进度", false)
                return
            }
            running = pkg.id
        }

        LogStore.optional.append("===== 开始安装：${pkg.title} =====")
        LogStore.optional.append(pkg.why)

        Thread {
            var ok = false
            val msg: String
            try {
                ok = when (pkg.kind) {
                    Kind.ASSET_MODULE -> installFromAsset(context, pkg)
                    Kind.REMOTE_FILE -> downloadRemote(context, pkg)
                }
                msg = if (ok) {
                    if (isOnnx(pkg)) {
                        "安装成功，重启后端后自动启用 ONNX 加速"
                    } else {
                        "安装成功，可以把音高提取方法切换为「${pkg.title.substringBefore('（')}」了"
                    }
                } else {
                    "安装失败，详见上方日志（其余功能不受影响）"
                }
                LogStore.optional.append(if (ok) "[ok] $msg" else "[error] $msg")
            } catch (e: Exception) {
                RvcLog.e("optional: install ${pkg.id} failed", e)
                LogStore.optional.append("[error] 安装异常：${e.message}")
                broadcast("安装异常：${e.message}", false)
                synchronized(installLock) { running = null }
                observers.clear()
                return@Thread
            } finally {
                synchronized(installLock) { running = null }
            }
            broadcast(msg, ok)
            observers.clear()
        }.also { it.name = "rvc-optional-${pkg.id}"; it.start() }
    }

    // ==================== ASSET_MODULE ====================

    /**
     * 从 APK assets 解压预置的扩展模块到 guest 的 dist-packages。
     *
     * 落点是 rootfs 内的 /usr/local/lib/python3.10/dist-packages —— 这是 pip 在
     * Ubuntu 22.04 上装全局包的默认位置，guest 里的 python3 天然会搜索它，
     * 不需要改 PYTHONPATH。
     *
     * 写入是宿主侧直接流式解压（不经过 proot），几百毫秒完成。
     */
    private fun installFromAsset(context: Context, pkg: Pkg): Boolean {
        val assetPath = pkg.asset ?: return false
        val fileName = assetPath.substringAfterLast('/').removeSuffix(".xz")
        val destDir = File(
            EnvPaths.envRoot(context),
            "usr/local/lib/python3.10/dist-packages"
        )
        val dest = File(destDir, fileName)

        LogStore.optional.append("[optional] 从内置资源解压：$assetPath")
        LogStore.optional.append("[optional] 目标：/usr/local/lib/python3.10/dist-packages/$fileName")

        try {
            if (!destDir.exists() && !destDir.mkdirs()) {
                LogStore.optional.append("[error] 无法创建目录 ${destDir.absolutePath}")
                return false
            }
            val started = System.currentTimeMillis()
            context.assets.open(assetPath).use { raw ->
                org.tukaani.xz.XZInputStream(raw).use { xz ->
                    val tmp = File(destDir, "$fileName.tmp")
                    var done = 0L
                    var lastReport = 0L
                    tmp.outputStream().buffered(256 * 1024).use { out ->
                        val buf = ByteArray(256 * 1024)
                        var read: Int
                        while (xz.read(buf).also { read = it } > 0) {
                            out.write(buf, 0, read)
                            done += read
                            if (done - lastReport >= 4L * 1024 * 1024) {
                                lastReport = done
                                // 内置模块的总量要解完才知道，只能报已解出多少
                                reportProgress(-1, "解压中 %.1f MB".format(done / 1048576.0))
                            }
                        }
                    }
                    if (!tmp.renameTo(dest)) {
                        tmp.copyTo(dest, overwrite = true)
                        tmp.delete()
                    }
                }
            }
            val cost = System.currentTimeMillis() - started
            val size = dest.length()
            LogStore.optional.append("[optional] 解压完成：${size / 1048576} MB，耗时 $cost ms")
            if (size < pkg.minBytes) {
                // 尺寸明显不对说明解压被截断，宁可报错也不要留个坏文件
                LogStore.optional.append("[error] 解压结果异常（$size 字节），已删除")
                dest.delete()
                return false
            }
            dest.setReadable(true, false)
        } catch (e: Exception) {
            RvcLog.e("optional: extract asset failed", e)
            LogStore.optional.append("[error] 解压失败：${e.message}")
            return false
        }

        // 解压完必须真跑一次 import —— 文件名对不代表 ABI 对。
        LogStore.optional.append("[optional] 校验：在 proot 内 import ${pkg.importName}")
        val probeLog = File(EnvPaths.logsDir(context), "optional-probe.log")
        val code = try {
            ProotRunner(context).execSync(
                listOf(
                    "/bin/bash", "-lc",
                    "python3 -c 'import ${pkg.importName} as m; " +
                        "print(\"OK\", getattr(m, \"__version__\", \"?\"))'"
                ),
                probeLog
            )
        } catch (e: Exception) {
            LogStore.optional.append("[error] 校验无法执行：${e.message}")
            return false
        }
        if (code != 0) {
            val tail = runCatching { probeLog.readText().takeLast(1200) }.getOrDefault("")
            LogStore.optional.append("[error] import 校验失败（返回码 $code）：")
            for (l in tail.lines()) LogStore.optional.append("[error]   $l")
            return false
        }
        LogStore.optional.append("[ok] import 校验通过")
        return true
    }

    // ==================== REMOTE_FILE ====================

    /**
     * 下载模型权重。
     *
     * 直接写宿主侧的 app 工作目录（proot 里就是 /root/rvc-app），
     * 不经过 guest —— 大文件走 proot 只会多一层开销，没有任何好处。
     *
     * 断点续传逻辑与 rootfs 下载同源：416 说明已下完、206 校验区间、
     * 200 清空重写。区别是这里不需要解压校验，尺寸达标即可。
     */
    private fun downloadRemote(context: Context, pkg: Pkg): Boolean {
        val dest = remoteTarget(context, pkg)
        dest.parentFile?.mkdirs()

        if (dest.isFile && dest.length() >= pkg.minBytes) {
            LogStore.optional.append("[optional] 已存在（${dest.length() / 1048576} MB），跳过下载")
            return true
        }

        val part = File(dest.parentFile, dest.name + ".part")
        val client = OkHttpClient.Builder()
            .connectTimeout(30, TimeUnit.SECONDS)
            // 大文件读超时给足：手机上后台下载时系统可能长时间不给带宽
            .readTimeout(120, TimeUnit.SECONDS)
            // 302/308 是常态：gitee 会 302 到 lfs.gitee.com，
            // hf-mirror.com 对非大陆 IP 会 308 跳回 huggingface.co
            .followRedirects(true)
            .followSslRedirects(true)
            // 连接层自动重试一次，省掉大部分瞬时抖动
            .retryOnConnectionFailure(true)
            .build()

        LogStore.optional.append("[optional] 目标：${guestPathOf(pkg)}")

        for ((index, url) in pkg.remoteUrls.withIndex()) {
            LogStore.optional.append("[optional] 源（${index + 1}/${pkg.remoteUrls.size}）：$url")
            try {
                if (downloadOne(client, url, part, pkg)) {
                    if (dest.exists()) dest.delete()
                    if (!part.renameTo(dest)) {
                        part.copyTo(dest, overwrite = true)
                        part.delete()
                    }
                    LogStore.optional.append(
                        "[ok] 下载完成：${dest.length() / 1048576} MB"
                    )
                    return true
                }
            } catch (e: Exception) {
                LogStore.optional.append("[optional] 该源失败：${e.message}")
                RvcLog.w("optional: ${pkg.id} download failed from $url: ${e.message}")
            }
        }
        if (part.exists()) part.delete()
        return false
    }

    /**
     * 单源下载，带断点续传。
     *
     * @return 是否拿到完整文件（已写入 [part]）
     */
    private fun downloadOne(
        client: OkHttpClient,
        url: String,
        part: File,
        pkg: Pkg,
    ): Boolean {
        var attempt = 0
        var restart = false
        while (true) {
            attempt++
            if (attempt > 100) {
                LogStore.optional.append("[error] 重试次数过多，放弃该源")
                return false
            }
            val localLen = if (restart) 0L else part.length()
            if (restart && part.exists()) part.delete()
            restart = false

            val req = Request.Builder()
                .url(url)
                .header("Range", "bytes=$localLen-")
                .header("User-Agent", "Infinite-RVC/1.0")
                // gitee 的 raw 地址走 LFS，302 到 lfs.gitee.com 后按 Referer 防盗链，
                // 不带就回 403。只对 gitee 加，别的源不需要。
                .apply {
                    if (url.contains("gitee.com/")) {
                        header("Referer", "https://gitee.com/")
                    }
                }
                .get()
                .build()

            client.newCall(req).execute().use { resp ->
                when (resp.code) {
                    416 -> {
                        // 本地已下满（或超出），直接判定完成
                        val total = resp.header("Content-Range")
                            ?.substringAfter('/', "")?.trim()?.toLongOrNull() ?: -1L
                        if (part.length() >= pkg.minBytes) {
                            LogStore.optional.append("[optional] 本地文件已完整，跳过")
                            return true
                        }
                        if (total > 0 && part.length() > total) {
                            java.io.RandomAccessFile(part, "rw").use { it.setLength(total) }
                            return part.length() >= pkg.minBytes
                        }
                        restart = true
                    }

                    200, 206 -> {
                        val body = resp.body ?: throw IllegalStateException("空响应体")
                        val total: Long
                        if (resp.code == 206) {
                            val cr = resp.header("Content-Range") ?: run {
                                restart = true
                                throw IllegalStateException("服务器 206 缺少 Content-Range")
                            }
                            val parsed = Regex("""bytes\s+(\d+)-(\d+)/(\d+)""").find(cr)
                                ?: run {
                                    restart = true
                                    throw IllegalStateException("Content-Range 格式异常：$cr")
                                }
                            val start = parsed.groupValues[1].toLong()
                            total = parsed.groupValues[3].toLong()
                            if (start != localLen) {
                                restart = true
                                throw IllegalStateException("续传起点 $start 与本地 $localLen 不一致")
                            }
                        } else {
                            total = body.contentLength()
                            if (localLen > 0 && part.exists()) part.delete()
                        }

                        var written = if (resp.code == 206) localLen else 0L
                        var lastReport = 0L
                        var lastLog = 0L
                        val tickStart = System.currentTimeMillis()
                        val tickBytes = written
                        FileOutputStream(part, resp.code == 206).use { out ->
                            body.byteStream().use { input ->
                                val buf = ByteArray(256 * 1024)
                                var read: Int
                                while (input.read(buf).also { read = it } > 0) {
                                    out.write(buf, 0, read)
                                    written += read
                                    // 进度条要跟手：每 512KB 上报一次（26MB 的包约 50 次，
                                    // 对 UI 线程毫无压力）。日志另算，4MB 一条足够。
                                    if (written - lastReport >= 512L * 1024) {
                                        lastReport = written
                                        val pct = if (total > 0) {
                                            (written * 100 / total).toInt().coerceIn(0, 100)
                                        } else {
                                            -1
                                        }
                                        val elapsed = System.currentTimeMillis() - tickStart
                                        val speed = if (elapsed > 200) {
                                            (written - tickBytes) * 1000 / elapsed
                                        } else {
                                            0L
                                        }
                                        reportProgress(pct, downloadDetail(written, total, speed))
                                    }
                                    if (written - lastLog >= 4L * 1024 * 1024) {
                                        lastLog = written
                                        LogStore.optional.append(
                                            "[optional] 已下载 ${written / 1048576} MB" +
                                                if (total > 0) "（${written * 100 / total}%）" else ""
                                        )
                                    }
                                }
                            }
                        }

                        if (total > 0 && part.length() == total) return true
                        if (total > 0 && part.length() > total) {
                            java.io.RandomAccessFile(part, "rw").use { it.setLength(total) }
                            return part.length() >= pkg.minBytes
                        }
                        // 连接提前结束：下一轮按新长度续传
                        LogStore.optional.append(
                            "[optional] 连接中断（${part.length() / 1048576} MB），继续续传"
                        )
                    }

                    else -> throw IllegalStateException("HTTP ${resp.code}")
                }
            }
        }
    }

    /**
     * 进度文案：已下载 / 总长 · 速度。
     *
     * 速度是按本次连接算的，续传后从头计 —— 反正用户关心的是"现在快不快"。
     * 总长未知（服务器不给 Content-Length）时就只报已下载量，不编个百分比。
     */
    private fun downloadDetail(done: Long, total: Long, speed: Long): String {
        val a = "%.1f".format(done / 1048576.0)
        val b = if (total > 0) " / %.1f MB".format(total / 1048576.0) else " MB"
        val v = if (speed > 0) " · %.1f MB/s".format(speed / 1048576.0) else ""
        return "$a$b$v"
    }

    private fun broadcast(message: String, success: Boolean) {
        for (l in observers) {
            try {
                l.onDone(success, message)
            } catch (_: Exception) {
            }
        }
    }
}
