package com.rvc.android.env

import android.content.Context
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import java.io.File
import java.util.concurrent.CopyOnWriteArrayList
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 可选 Python 组件的按需安装。
 *
 * 为什么要有这个：
 *
 *  `praat-parselmouth` 是 PyPI 上只有源码的 C++ 包（解压后 111MB、1681 个 C/C++ 文件），
 *  没有 aarch64 预编译 wheel，在手机上编译十几分钟起步且极易被 OOM killer 杀掉。
 *  但整个后端只有 `f0_method="pm"` 用到它 —— harvest / crepe / rmvpe 都不需要。
 *
 *  因此默认不装；用户真的要用 pm 时，在这里一键安装：
 *  日志走独立通道（[LogStore.optional]），不干扰环境安装的进度，
 *  成功后 resume 后端即可使用 pm。
 */
object OptionalPkg {

    /** 已知的可选组件。 */
    data class Pkg(
        val id: String,
        val pipName: String,
        val title: String,
        val why: String,
        /**
         * 随 APK 预置的、已编译好的扩展模块（assets 路径，xz 压缩）。
         *
         * 为什么走预置而不是 pip 现场编译：
         *  praat-parselmouth 是 22.5MB 的 C++ 源码包（解压 111MB、1681 个源文件），
         *  PyPI 上没有 Linux aarch64 的 wheel，只能在手机上编译 —— 十几分钟起步，
         *  还常被 OOM killer 杀掉。用户实测跑过一次，界面上就是无穷的
         *  "Building wheel ... still running..."。
         *
         *  这份 .so 由本项目自行编译产出（Parselmouth + Praat 6.1.38 未修改
         *  编译产物，CPython 3.10 / Linux aarch64，36MB），已实测能 import
         *  且 to_pitch_ac 输出正确基频，xz 压缩后 6.9MB。
         *  安装即解压，几百毫秒完成，全程离线。
         *  重新构建方式见 THIRD_PARTY_NOTICES.md。
         */
        val asset: String? = null,
    )

    val PARSELMOUTH = Pkg(
        id = "parselmouth",
        pipName = "praat-parselmouth",
        title = "praat-parselmouth（pm 音高提取）",
        why = "只有「PM（快速）」方法需要。已内置编译好的扩展模块，安装只需解压，几秒完成。",
        asset = "optional/parselmouth.cpython-310-aarch64-linux-gnu.so.xz",
    )

    val ALL = listOf(PARSELMOUTH)

    interface Listener {
        /** 进度提示（主线程外的调用方自行切线程）。 */
        fun onLog(line: String) = Unit
        fun onDone(success: Boolean, message: String) {}
    }

    private val installLock = Any()
    private val observers = CopyOnWriteArrayList<Listener>()

    @Volatile
    private var running: String? = null

    fun isInstalling(id: String): Boolean = running == id

    fun isAnyRunning(): Boolean = running != null

    /** 检查是否已安装（用 import 探测，比查 pip 元数据可靠）。 */
    fun isInstalled(context: Context, pkg: Pkg): Boolean {
        val log = File(EnvPaths.logsDir(context), "optional-probe.log")
        val code = try {
            ProotRunner(context).execSync(
                listOf("/bin/bash", "-lc", "python3 -c 'import ${importName(pkg)}'"),
                log
            )
        } catch (_: Exception) {
            return false
        }
        return code == 0
    }

    private fun importName(pkg: Pkg): String = when (pkg.id) {
        "parselmouth" -> "parselmouth"
        else -> pkg.pipName.replace('-', '_')
    }

    /**
     * 安装。
     *
     * @param mirror pip 源；null 时按国内镜像顺序尝试
     */
    fun install(context: Context, pkg: Pkg, listener: Listener? = null) {
        listener?.let { observers.addIfAbsent(it) }
        synchronized(installLock) {
            if (running != null) {
                broadcast("已有可选组件在安装（$running），本次只观察进度", false)
                return
            }
            running = pkg.id
        }

        LogStore.optional.append("===== 开始安装可选组件：${pkg.title} =====")
        LogStore.optional.append(pkg.why)

        Thread {
            var ok = false
            var msg = ""
            try {
                if (pkg.asset != null) {
                    // 预置扩展：解压到 guest 的 dist-packages 即可，全程离线。
                    ok = installFromAsset(context, pkg)
                    msg = if (ok) {
                        "安装成功，可以把音高提取方法切换为「PM（快速）」了"
                    } else {
                        "安装失败，详见上方日志（可改用 harvest / crepe）"
                    }
                } else {
                    // 没有预置产物时才回退到 pip。
                    val mirrors = listOf(
                        "https://mirrors.aliyun.com/pypi/simple",
                        "https://pypi.tuna.tsinghua.edu.cn/simple",
                        "https://mirrors.huaweicloud.com/repository/pypi/simple",
                    )
                    for ((idx, m) in mirrors.withIndex()) {
                        LogStore.optional.append("[optional] 使用源（${idx + 1}/${mirrors.size}）：$m")
                        val code = installFrom(context, pkg, m)
                        if (code == 0) {
                            ok = true
                            break
                        }
                        // 编译失败换源没意义：只在能判断为网络问题时才继续下一个源
                        val tail = readOptionalTail(context)
                        val networkIssue = tail.contains("Connection") ||
                            tail.contains("timeout", true) ||
                            tail.contains("Temporary failure")
                        if (!networkIssue) {
                            LogStore.optional.append("[optional] 非网络错误，停止换源")
                            break
                        }
                        LogStore.optional.append("[optional] 该源不通，换下一个")
                    }
                    msg = if (ok) {
                        "安装成功，可以把音高提取方法切换为「PM（快速）」了"
                    } else {
                        "安装失败，详见日志（可改用 harvest / crepe）"
                    }
                }

                if (ok) LogStore.optional.append("[ok] $msg")
                else LogStore.optional.append("[error] $msg")
            } catch (e: Exception) {
                RvcLog.e("optional: install failed", e)
                msg = "安装异常：${e.message}"
                LogStore.optional.append("[error] $msg")
            } finally {
                synchronized(installLock) { running = null }
                broadcast(msg, ok)
                observers.clear()
            }
        }.also { it.name = "rvc-optional-${pkg.id}"; it.start() }
    }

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
                    tmp.outputStream().buffered(256 * 1024).use { out ->
                        xz.copyTo(out, 256 * 1024)
                    }
                    if (!tmp.renameTo(dest)) {
                        tmp.copyTo(dest, overwrite = true)
                        tmp.delete()
                    }
                }
            }
            val cost = System.currentTimeMillis() - started
            val size = dest.length()
            LogStore.optional.append(
                "[optional] 解压完成：${size / 1048576} MB，耗时 ${cost} ms"
            )
            if (size < 30_000_000L) {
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
        LogStore.optional.append("[optional] 校验：在 proot 内 import ${importName(pkg)}")
        val probeLog = File(EnvPaths.logsDir(context), "optional-probe.log")
        val code = try {
            ProotRunner(context).execSync(
                listOf(
                    "/bin/bash", "-lc",
                    "python3 -c 'import ${importName(pkg)} as m; " +
                        "print(\"OK\", getattr(m, \"__version__\", \"?\"))'"
                ),
                probeLog
            )
        } catch (e: Exception) {
            LogStore.optional.append("[error] 校验无法执行：${e.message}")
            return false
        }
        if (code != 0) {
            val tail = runCatching {
                probeLog.readText().takeLast(1200)
            }.getOrDefault("")
            LogStore.optional.append("[error] import 校验失败（返回码 $code）：")
            for (l in tail.lines()) LogStore.optional.append("[error]   $l")
            return false
        }
        LogStore.optional.append("[ok] import 校验通过")
        return true
    }

    /** 最近一次安装的日志尾部，用于判断失败是否属于网络问题。 */
    @Volatile
    private var lastTail = ""

    /**
     * 在 proot 内执行 pip install，**逐行**把输出送进可选通道。
     *
     * 不用 execSync：那个方法把输出重定向到文件，界面上看不到任何进度，
     * 而这个包要编译十几分钟，全程没输出用户会以为卡死。
     */
    private fun installFrom(context: Context, pkg: Pkg, mirror: String): Int {
        val latch = java.util.concurrent.CountDownLatch(1)
        val exit = java.util.concurrent.atomic.AtomicInteger(-1)
        val sb = StringBuilder()
        val maxJobs = "MAX_JOBS=1"   // 手机上并发编译容易 OOM，限单线程
        try {
            ProotRunner(context).execStreaming(
                args = listOf(
                    "/bin/bash", "-lc",
                    "cd /root/rvc-app && $maxJobs python3 -m pip install " +
                        "--no-cache-dir --timeout 120 --retries 3 " +
                        "-i $mirror ${pkg.pipName}"
                ),
                onLine = { line ->
                    LogStore.optional.append(line)
                    synchronized(sb) {
                        sb.append(line).append('\n')
                        if (sb.length > 16_000) sb.delete(0, sb.length - 8_000)
                    }
                },
                onExit = { code ->
                    exit.set(code)
                    latch.countDown()
                }
            )
            // pip 编译可能很久，这里按"有输出就在动"来判断，不设硬上限；
            // 用户可以在界面上取消（见 cancel()）。
            latch.await()
        } catch (e: Exception) {
            LogStore.optional.append("[error] 无法启动安装进程：${e.message}")
            return -1
        }
        lastTail = synchronized(sb) { sb.toString() }
        return exit.get()
    }

    private fun readOptionalTail(context: Context): String = lastTail

    private fun broadcast(message: String, success: Boolean) {
        for (l in observers) {
            try {
                l.onDone(success, message)
            } catch (_: Exception) {
            }
        }
    }
}
