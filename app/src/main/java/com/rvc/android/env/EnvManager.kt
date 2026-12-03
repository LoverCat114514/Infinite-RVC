package com.rvc.android.env

import android.content.Context
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.TimeUnit

/**
 * 环境安装器：下载 Ubuntu rootfs → 解压 → 部署后端代码 → proot 内执行 bootstrap.sh。
 * 下载支持多镜像回退 + 断点续传 + 长度校验。
 */
class EnvManager(private val context: Context) {

    companion object {
        // 使用 ubuntu-base 官方 rootfs（26MB，minbase）——比 cloudimg 的 392MB 小 15 倍，
        // 且国内镜像站均完整同步 ubuntu-cdimage，多源回退真实可用。
        // 精简环境缺失的 python3/pip/ffmpeg 等由 bootstrap.sh 内 apt 安装补齐。
        // 实测（2026-11）：cdimage 官方 / 清华 / 北外 / 南大 / 阿里云 全部 HTTP 200，长度一致 27671306。
        private const val ROOTFS_FILE = "ubuntu-base-22.04.5-base-arm64.tar.gz"
        val ROOTFS_URLS = listOf(
            "https://mirrors.tuna.tsinghua.edu.cn/ubuntu-cdimage/ubuntu-base/releases/22.04/release/$ROOTFS_FILE",
            "https://mirrors.aliyun.com/ubuntu-cdimage/ubuntu-base/releases/22.04/release/$ROOTFS_FILE",
            "https://mirror.nju.edu.cn/ubuntu-cdimage/ubuntu-base/releases/22.04/release/$ROOTFS_FILE",
            "https://mirrors.bfsu.edu.cn/ubuntu-cdimage/ubuntu-base/releases/22.04/release/$ROOTFS_FILE",
            "https://cdimage.ubuntu.com/ubuntu-base/releases/22.04/release/$ROOTFS_FILE",
        )

        private const val CONNECT_TIMEOUT = 30L
        private const val READ_TIMEOUT = 600L
        /** 后端代码版本标记。改了 assets/app/ 下任何东西都必须同步 +1。 */
        const val BACKEND_REVISION = "2026-12-03-infinite-rvc-v15"

        // ==================== 安装执行权（进程级唯一）====================
        // 之前 MainActivity 和 RvcService 各自 new EnvManager().install()，
        // 两个线程同时往同一个 rootfs.tar.gz 追加写、同时解压到同一个目录，
        // 结果文件长度被截断到正确值但内容全乱 —— 解压时报
        // "ZipException: invalid code lengths set"。
        // 现在只允许一个执行者，其余调用者作为观察者接收广播。
        private val installLock = Any()
        private val observers = java.util.concurrent.CopyOnWriteArrayList<Listener>()

        @Volatile
        private var installing = false

        @Volatile
        private var lastResult: Pair<Boolean, String>? = null

        /** 当前是否正在安装（UI 用来判断该显示进度还是重试按钮）。 */
        fun isInstalling(): Boolean = installing

        // ---------------- 阶段进度缓存 ----------------
        // 界面退到后台期间（detach）进度仍在推进，回来时要能立刻显示正确状态，
        // 否则会停在上一次的旧百分比上。
        @Volatile private var stageName: String? = null
        @Volatile private var stagePercent: Float = 0f
        @Volatile private var stageDetail: String? = null

        fun cachedStage(): String? = stageName
        fun cachedPercent(): Float = stagePercent
        fun cachedDetail(): String? = stageDetail

        // 阶段回调统一切到主线程：调用方在安装线程，直接改 UI 会抛异常
        private val main = android.os.Handler(android.os.Looper.getMainLooper())
    }

    interface Listener {
        fun onStage(stage: String, percent: Float, detail: String)

        /**
         * 保留给需要逐行处理的调用方。
         *
         * 注意：日志本身从这里不再分发 —— 全部走 [com.rvc.android.log.LogStore]，
         * 由它做批量合并后再交给界面。否则 apt 阶段 1700+ 行会逐行打穿主线程。
         */
        fun onLog(line: String) = Unit

        fun onDone(success: Boolean, message: String)
    }

    private val client = OkHttpClient.Builder()
        .connectTimeout(CONNECT_TIMEOUT, TimeUnit.SECONDS)
        .readTimeout(READ_TIMEOUT, TimeUnit.SECONDS)
        .build()

    /**
     * 检查环境是否已就绪：rootfs 存在且标记已安装。
     */
    fun isReady(): Boolean {
        if (!EnvSettings.isInstalled(context)) return false
        return EnvPaths.envRoot(context).exists() &&
            File(EnvPaths.envRoot(context), "etc").exists()
    }

    /**
     * 执行安装全流程。必须在后台线程调用。
     *
     * 阶段：下载 rootfs → 解压 → 部署代码 → bootstrap（proot 内 apt+pip+权重）
     */
    fun install(listener: Listener) {
        observers.addIfAbsent(listener)

        synchronized(installLock) {
            if (installing) {
                RvcLog.i("env: 已有安装在进行，本次调用仅作为观察者")
                return
            }
            val done = lastResult
            if (done != null && done.first) {
                // 安装已结束，直接回放结果（若 success 为 true，调用方会自行判断环境就绪）
                RvcLog.i("env: 安装已结束，回放结果 success=${done.first}")
                lastResult = null   // 失败结果只回放一次，之后允许重新尝试
                Thread {
                    try {
                        listener.onDone(done.first, done.second)
                    } catch (_: Exception) {
                    }
                    observers.remove(listener)
                }.start()
                return
            }
            installing = true
            lastResult = null
        }

        Thread {
            try {
                installInternal()
            } catch (e: Exception) {
                RvcLog.e("env: install failed", e)
                broadcastDone(false, "安装失败：${e.message}")
            } finally {
                synchronized(installLock) {
                    installing = false
                    observers.clear()
                }
            }
        }.also { it.name = "rvc-install"; it.start() }
    }

    /** 移除观察者（Activity 销毁时调用，避免泄漏）。 */
    fun removeListener(listener: Listener) {
        observers.remove(listener)
    }

    private fun broadcastStage(stage: String, percent: Float, detail: String) {
        stageName = stage
        stagePercent = percent
        stageDetail = detail
        // 高频调用（每行日志都可能带一次阶段更新），全部 post 到主线程；
        // Handler 的队列会自然合并，界面只处理最新状态。
        main.post {
            for (l in observers) {
                try {
                    l.onStage(stage, percent, detail)
                } catch (_: Exception) {
                }
            }
        }
    }

    /**
     * 日志统一进 [LogStore]。
     *
     * 不再向 observers 逐个分发：apt install 实测 1723 行，逐行分发到界面
     * 就是逐行重排文本，主线程直接饱和（切后台回来黑屏的根因）。
     * LogStore 会把 100ms 内的行合并成一次回调。
     */
    private fun broadcastLog(line: String) {
        LogStore.install.append(line)
    }

    private fun broadcastDone(success: Boolean, message: String) {
        lastResult = success to message
        for (l in observers) {
            try {
                l.onDone(success, message)
            } catch (_: Exception) {
            }
        }
    }

    private fun installInternal() {
        try {
            EnvPaths.ensureDirs(context)

            // 阶段 1：下载 rootfs
            broadcastStage("下载系统环境", 0f, "准备下载 Ubuntu 22.04 rootfs")
            val tarball = downloadRootfs()

            // 阶段 2：解压 rootfs
            //
            // 断点续装的关键：已解压好的 rootfs 不能删。
            // 旧实现无条件 deleteRecursively()，等于每次重装都把 apt 装好的
            // python3/ffmpeg/gcc（约 500MB）和 pip 装好的 torch（1.5GB）全丢掉，
            // 于是每轮都从 apt update 开始重来。用户点一次"重新安装"就重下 200MB+。
            //
            // 现在用 marker 判断：解压完整完成后写 .env-ready，下次直接跳过。
            broadcastStage("解压系统环境", 0f, "解压 rootfs")
            val envRoot = EnvPaths.envRoot(context)
            val envReady = File(envRoot, ".env-ready")
            val rootfsOk = envReady.exists() &&
                File(envRoot, "usr/bin/bash").exists() &&
                File(envRoot, "etc").exists()

            if (rootfsOk) {
                broadcastLog("已有可用的系统环境，跳过解压（保留已安装的软件包）")
                broadcastStage("解压系统环境", 1f, "使用已有环境")
            } else {
                // 只有确实不可用时才清理，避免半棵树混着新解压
                if (envRoot.exists()) {
                    RvcLog.i("env: 清理不可用的 rootfs 目录")
                    envRoot.deleteRecursively()
                }
                envRoot.mkdirs()
                java.io.FileInputStream(tarball).use { input ->
                    TarXzExtractor.extract(input, envRoot) { done, _ ->
                        broadcastStage("解压系统环境", 0.9f, "已解压 ${formatSize(done)}")
                    }
                }
            }
            // 预建 guest 侧的 /dev/shm。
            //
            // 它是 proot 绑定 /dev/shm 的挂载点。宿主这边我们已经造了真实目录
            // 并绑上去，但绑定目标在 guest 里必须存在（proot 各版本对"自动创建
            // 挂载点"的行为不一致），这里预建一个，两条路径都保险。
            // 缺它的后果见 ProotRunner.ensureShm() 注释：fairseq 导入失败。
            runCatching {
                val shm = File(envRoot, "dev/shm")
                if (!shm.exists()) shm.mkdirs()
                shm.setReadable(true, false)
                shm.setWritable(true, false)
                shm.setExecutable(true, false)
                RvcLog.i("env: guest /dev/shm ready at ${shm.absolutePath}")
            }.onFailure { RvcLog.w("env: create guest /dev/shm failed: ${it.message}") }

            // ubuntu-base 不含 /etc/resolv.conf，且我们不 bind 宿主文件，这里主动写入
            try {
                File(envRoot, "etc").mkdirs()
                File(envRoot, "etc/resolv.conf").writeText(
                    "nameserver 223.5.5.5\nnameserver 119.29.29.29\nnameserver 114.114.114.114\n"
                )
                File(envRoot, "etc/hosts").writeText("127.0.0.1 localhost\n::1 localhost\n")
            } catch (e: Exception) {
                RvcLog.w("env: write resolv.conf failed: ${e.message}")
            }
            RvcLog.i("env: rootfs extracted to ${envRoot.absolutePath}")

            // 关键补丁：ubuntu-base 的 /usr/bin/sh、dash、bash 等必须是可执行文件，
            // 否则 proot 启动时报 execve("/usr/bin/sh"): Permission denied。
            // tar 头部权限位在多数设备上能正确恢复，但个别 ROM 的文件系统/权限 API
            // 行为不一致，这里再做一遍兜底：凡是 ELF 或带 shebang 的文件一律加执行位。
            broadcastStage("解压系统环境", 0.95f, "修复文件权限")
            val fixed = repairExecPermissions(envRoot)
            broadcastLog("权限修复：${fixed.first} 个可执行文件，${fixed.second} 个目录")
            RvcLog.i("env: exec perm repair fixed=${fixed.first} dirs=${fixed.second}")
            // 标记 rootfs 已可用。下次进安装流程直接跳过下载+解压，
            // 从而保留 apt/pip 已经装在里面的所有东西（这是"缺什么补什么"的基础）。
            runCatching { envReady.writeText(System.currentTimeMillis().toString()) }

            // 阶段 3：拷贝后端代码到 app 工作副本
            broadcastStage("部署后端代码", 0.5f, "拷贝 App 工作副本")
            copyAssetsApp()
        migrateUserData()
            runCatching {
                File(EnvPaths.appRoot(context), ".android-assets-revision")
                    .writeText(BACKEND_REVISION)
            }

            // 阶段 3.5：proot 自检——这是整个方案的地基，先验证再装依赖。
            // 失败通常意味着：targetSdk 未锁 28（W^X 禁止执行 app 目录二进制）、
            // 依赖库缺失（libtalloc.so.2）、或 ABI 不匹配。把原始报错交给用户。
            broadcastStage("启动系统环境", 0.2f, "检查 proot 是否可用")
            val runner = ProotRunner(context)
            runner.ensureProot()
            runner.ensureLibs()
            var checkOk = false
            var checkOut = ""
            val checkLatch = java.util.concurrent.CountDownLatch(1)
            runner.selfCheck { ok, out ->
                checkOk = ok
                checkOut = out
                checkLatch.countDown()
            }
            checkLatch.await(60, java.util.concurrent.TimeUnit.SECONDS)
            if (!checkOk) {
                RvcLog.e("env: proot selfcheck failed: $checkOut")
                broadcastLog("【proot 自检失败】$checkOut")
                broadcastStage("启动系统环境", 0f, "proot 无法运行")
                broadcastDone(false, "proot 无法在当前设备运行：$checkOut")
                return
            }
            broadcastLog("proot 自检通过：${checkOut.replace("\n", " | ")}")
            broadcastStage("启动系统环境", 1f, "proot 可用")

            // 阶段 4：proot 内执行 bootstrap.sh（apt + pip + 权重下载）
            broadcastStage("安装依赖环境", 0f, "在 Ubuntu 内安装 Python 依赖")
            val bootstrapLog = java.io.File(EnvPaths.logsDir(context), "bootstrap.log")
            bootstrapLog.writeText("")
            var bootstrapOk = true
            val bootstrapExited = java.util.concurrent.atomic.AtomicBoolean(false)
            // 常开 BufferedWriter：旧实现每行 appendText = 每行 open/close 一次
            // FileOutputStream，1700+ 行无缓冲写，和 UI 抢 IO。
            val logWriter = java.io.BufferedWriter(
                java.io.FileWriter(bootstrapLog, true), 64 * 1024
            )
            val logWriterLock = Any()
            runner.execStreaming(
                args = listOf("/bin/bash", "/root/rvc-app/bootstrap.sh"),
                onLine = { line ->
                    RvcLog.i("bootstrap: $line")
                    synchronized(logWriterLock) {
                        runCatching {
                            logWriter.write(line)
                            logWriter.newLine()
                            logWriter.flush()
                        }
                    }
                    // 界面日志走 LogStore（批量合并），不再逐行分发
                    LogStore.install.append(line)
                    // 根据日志关键字更新阶段进度
                    when {
                        line.contains("apt update") -> broadcastStage("安装依赖环境", 0.1f, line)
                        line.contains("安装 Python3.10") || line.contains("apt install") -> broadcastStage("安装依赖环境", 0.2f, line)
                        line.contains("安装 Python 依赖") -> broadcastStage("安装依赖环境", 0.35f, line)
                        line.contains("hubert_base.pt") && !line.contains("跳过") -> broadcastStage("安装依赖环境", 0.75f, line)
                        line.contains("hubert_base.pt 下载完成") -> broadcastStage("安装依赖环境", 0.85f, line)
                        line.contains("rmvpe.pt") && !line.contains("跳过") -> broadcastStage("安装依赖环境", 0.92f, line)
                        line.contains("环境准备完成") -> broadcastStage("安装依赖环境", 1f, line)
                        line.contains("警告: hubert_base.pt 下载失败") -> broadcastStage("安装依赖环境", 0.9f, "权重待手动补下载")
                    }
                },
                onExit = { code ->
                    bootstrapExited.set(true)
                    if (code != 0) {
                        bootstrapOk = false
                        RvcLog.e("env: bootstrap exited code=$code, log at ${bootstrapLog.absolutePath}")
                    }
                }
            )
            // 等待 bootstrap 完成（execStreaming 提交到单线程池，这里轮询等待）
            waitForBootstrap(bootstrapExited)
            runCatching { synchronized(logWriterLock) { logWriter.flush(); logWriter.close() } }

            if (!bootstrapOk) {
                // 之前这里仍然标记"安装完成"，结果后端启动时 python3 根本不存在，
                // 只报一个 code=127，用户完全不知道发生了什么。现在必须失败即失败。
                val tail = readLogTail(bootstrapLog, 40)
                RvcLog.e("env: bootstrap 失败，日志尾部:\n$tail")
                broadcastLog("依赖安装失败，日志尾部：")
                for (l in tail.lines()) broadcastLog("  $l")
                broadcastStage("安装依赖环境", 0f, "依赖安装失败")
                // 失败原因要说到点上。最常见的是 apt/pip 全装好了、只有权重没下来，
                // 这时让用户看到"权重未下载"能直接指向补下载按钮；
                // 否则只有一句"依赖安装失败（见上方日志）"，用户面对 1700 行
                // apt 输出根本找不到问题在哪。
                val weightMsg = missingWeightHint()
                broadcastDone(false, weightMsg ?: "依赖安装失败（见上方日志）")
                return
            }

            EnvSettings.setInstalled(context, true)
            broadcastStage("完成", 1f, "环境就绪")
            broadcastDone(true, "环境安装完成")
        } catch (e: Exception) {
            RvcLog.e("env: install failed", e)
            broadcastDone(false, "安装失败：${e.message}")
        }
    }

    /**
     * 轮询等待 bootstrap 执行完成。
     */
    private fun waitForBootstrap(exited: java.util.concurrent.atomic.AtomicBoolean) {
        // bootstrap 通过单线程池执行，轮询日志文件末尾出现结束标记或进程退出。
        // 只读末尾 8KB：旧实现每秒把整个日志 readText() 进内存，
        // 日志涨到几 MB 后读取量是 O(n²)。
        val logFile = java.io.File(EnvPaths.logsDir(context), "bootstrap.log")
        val deadline = System.currentTimeMillis() + 30 * 60 * 1000L
        val tailBuf = ByteArray(8192)
        while (System.currentTimeMillis() < deadline) {
            if (exited.get()) return
            try {
                if (logFile.exists()) {
                    java.io.RandomAccessFile(logFile, "r").use { raf ->
                        val len = raf.length().toInt()
                        val start = maxOf(0, len - tailBuf.size)
                        raf.seek(start.toLong())
                        val read = raf.read(tailBuf, 0, minOf(tailBuf.size, len - start))
                        val tail = String(tailBuf, 0, maxOf(0, read))
                        if (tail.contains("环境准备完成") || tail.contains("警告: hubert_base.pt 下载失败")) {
                            return
                        }
                    }
                }
            } catch (_: Exception) {
            }
            Thread.sleep(1000)
        }
        RvcLog.w("env: bootstrap 等待超时")
    }

    /**
     * 多镜像回退 + 断点续传下载。
     */
    private fun downloadRootfs(): File {
        val finalFile = EnvPaths.rootfsTarball(context)
        // 已下载且校验通过则直接复用，避免每次重装都重下 26MB
        if (finalFile.exists()) {
            if (verifyTarball(finalFile)) {
                broadcastLog("已存在校验通过的 rootfs，跳过下载")
                return finalFile
            }
            RvcLog.w("env: existing rootfs 校验失败，删除重下")
            finalFile.delete()
        }

        val part = File(finalFile.parentFile, finalFile.name + ".part")
        var lastErr: Exception? = null

        // 两轮：第一轮可能因为镜像侧瞬断/数据损坏失败，第二轮全新重下
        for (round in 1..2) {
            for (url in ROOTFS_URLS) {
                try {
                    RvcLog.i("env: try mirror round=$round $url")
                    broadcastLog("尝试镜像：$url")
                    val total = downloadWithResume(url, part)
                    if (total <= 0) throw IllegalStateException("无法确定远端文件长度")
                    if (part.length() != total) {
                        throw IllegalStateException("长度不符 ${part.length()}/$total")
                    }
                    // 关键：光看长度不够，必须真解一遍确认数据完整（gzip CRC 校验）
                    broadcastStage("下载系统环境", 1f, "校验下载文件完整性")
                    if (!verifyTarball(part)) {
                        part.delete()
                        throw IllegalStateException("下载文件损坏，已删除准备重下")
                    }
                    if (finalFile.exists()) finalFile.delete()
                    if (!part.renameTo(finalFile)) {
                        part.copyTo(finalFile, true)
                        part.delete()
                    }
                    broadcastLog("镜像下载完成：$url（${formatSize(total)}）")
                    return finalFile
                } catch (e: Exception) {
                    lastErr = e
                    RvcLog.w("env: mirror failed: $url -> ${e.message}")
                    broadcastLog("镜像失败：${e.message}")
                }
            }
            // 第一轮全失败：清掉可能损坏的 .part，第二轮从零开始
            if (part.exists()) part.delete()
        }
        throw lastErr ?: IllegalStateException("所有镜像均不可用")
    }

    /**
     * 遍历 rootfs，把 ELF 与带 shebang 的文件补上可执行位，目录补 0755。
     *
     * 为什么需要：tar 里记录了 0755 这类权限位，正常解压会恢复；但 Android 各 ROM
     * 对 java.nio POSIX API 的支持不一致，一旦权限没落地，proot 会直接报
     * `execve("/usr/bin/sh"): Permission denied`（EACCES），表现为环境永远起不来。
     * 这里不依赖 tar 头，按文件内容判断——只要它需要被执行，就确保能被执行。
     */
    /**
     * 权重缺失的精确提示；没有缺失则返回 null。
     *
     * 判据与 bootstrap.sh / OptionalPkg.kt 完全一致（尺寸下限），
     * 三处标准必须相同，否则会出现"bootstrap 认为没下完、App 认为已就绪"。
     */
    private fun missingWeightHint(): String? {
        val appRoot = EnvPaths.appRoot(context)
        val hubert = File(appRoot, "assets/hubert/hubert_base.pt")
        if (!hubert.isFile || hubert.length() < 150_000_000L) {
            val got = if (hubert.isFile) "${hubert.length() / 1048576} MB" else "缺失"
            return "HuBERT 权重未下载完成（$got / 181MB）。" +
                "软件环境已装好，无需重装，点下方「下载 HuBERT 权重」单独补齐即可。"
        }
        return null
    }

    private fun repairExecPermissions(envRoot: File): Pair<Int, Int> {
        var execFixed = 0
        var dirFixed = 0
        val stack = ArrayDeque<File>()
        stack.add(envRoot)
        val head = ByteArray(4)
        while (stack.isNotEmpty()) {
            val dir = stack.removeLast()
            val children = dir.listFiles() ?: continue
            for (f in children) {
                // 符号链接不处理：链接目标自身的权限才是关键
                if (isSymlink(f)) continue
                if (f.isDirectory) {
                    if (!f.canExecute()) {
                        f.setExecutable(true, false)
                        f.setReadable(true, false)
                        dirFixed++
                    }
                    stack.add(f)
                    continue
                }
                if (!f.isFile) continue
                var needsExec = false
                try {
                    java.io.FileInputStream(f).use { input ->
                        val n = input.read(head)
                        if (n >= 4 && head[0] == 0x7f.toByte() && head[1] == 'E'.code.toByte() &&
                            head[2] == 'L'.code.toByte() && head[3] == 'F'.code.toByte()
                        ) {
                            needsExec = true
                        } else if (n >= 2 && head[0] == '#'.code.toByte() && head[1] == '!'.code.toByte()) {
                            needsExec = true
                        }
                    }
                } catch (_: Exception) {
                }
                if (needsExec && !f.canExecute()) {
                    f.setExecutable(true, false)
                    if (!f.canExecute()) {
                        // 再试一次：部分 ROM 的 setExecutable 需要 ownerOnly=false 才生效
                        f.setExecutable(true, true)
                    }
                    if (f.canExecute()) execFixed++
                }
            }
        }
        return execFixed to dirFixed
    }

    private fun isSymlink(f: File): Boolean = try {
        java.nio.file.Files.isSymbolicLink(f.toPath())
    } catch (_: Exception) {
        false
    }

    /** 把文件截断到指定长度（File 无 setLength，必须走 RandomAccessFile）。 */
    private fun truncate(f: File, len: Long) {
        try {
            java.io.RandomAccessFile(f, "rw").use { it.setLength(len) }
        } catch (e: Exception) {
            RvcLog.w("env: truncate failed: ${e.message}")
        }
    }

    /**
     * 校验 tar.gz 是否完整可用。
     *
     * 只比长度是不够的：断点续传一旦错位，长度完全可能刚好对上，
     * 但 gzip 解压到中途就会炸（ZipException: invalid code lengths set）。
     * 这里完整走一遍 GZIPInputStream 读完，gzip 尾部 CRC 会自然校验全部数据。
     */
    private fun verifyTarball(f: File): Boolean {
        if (!f.exists() || f.length() < 1024) return false
        return try {
            java.io.FileInputStream(f).use { fin ->
                val magic = ByteArray(2)
                val n = fin.read(magic)
                fin.close()
                if (n < 2 || magic[0] != 0x1f.toByte() || magic[1] != 0x8b.toByte()) {
                    RvcLog.w("env: verify 失败：不是 gzip 文件")
                    return false
                }
            }
            var count = 0L
            java.util.zip.GZIPInputStream(
                java.io.BufferedInputStream(java.io.FileInputStream(f), 256 * 1024),
                256 * 1024
            ).use { gz ->
                val buf = ByteArray(256 * 1024)
                while (true) {
                    val r = gz.read(buf)
                    if (r < 0) break
                    count += r
                    if (count > 400L * 1024 * 1024) return false // 防御性上限
                }
            }
            RvcLog.i("env: verify OK, 解压后 ${formatSize(count)}")
            true
        } catch (e: Exception) {
            RvcLog.w("env: verify 失败：${e.message}")
            false
        }
    }

    /**
     * 带断点续传的单镜像下载，返回远端总长度。
     *
     * 严格区分四种情况（任何不确定的情况一律丢档重下，绝不猜测）：
     *  - 416：dest 已 >= 总长，若相等视为完成，否则删除重下
     *  - 206 + Content-Range 且起止与本地文件长度一致：安全续写
     *  - 206 但缺少 Content-Range / 起始位置不匹配：不可信，删除后返回 -1 重来
     *  - 200：服务器忽略 Range 返回全量，清空重写
     */
    private fun downloadWithResume(url: String, dest: File): Long {
        var total = -1L
        var attempt = 0
        var restartFromZero = false
        while (true) {
            attempt++
            if (attempt > 200) throw IllegalStateException("下载重试次数过多")
            val localLen = if (restartFromZero) 0L else dest.length()
            if (restartFromZero && dest.exists()) dest.delete()
            restartFromZero = false

            val req = Request.Builder()
                .url(url)
                .header("Range", "bytes=$localLen-")
                .header("User-Agent", "RVC-Android/1.0")
                .get()
                .build()
            client.newCall(req).execute().use { resp ->
                when (resp.code) {
                    416 -> {
                        val cr = resp.header("Content-Range")
                        val t = cr?.substringAfter('/', "")?.trim()?.toLongOrNull() ?: -1L
                        if (t > 0) total = t
                        if (total > 0 && dest.length() == total) return total
                        if (total > 0 && dest.length() > total) {
                            truncate(dest, total)
                            return total
                        }
                        // 长度不可信，从零重下
                        restartFromZero = true
                    }
                    200, 206 -> {
                        val body = resp.body ?: throw IllegalStateException("空响应体")
                        val contentRange = resp.header("Content-Range")
                        if (resp.code == 206) {
                            // "bytes 800-999/1000"
                            val parsed = parseContentRange(contentRange)
                            if (parsed == null) {
                                // 206 不带 Content-Range：违反 RFC，无法安全续写
                                restartFromZero = true
                                throw IllegalStateException("服务器 206 缺少 Content-Range")
                            }
                            val (start, end, tot) = parsed
                            if (start != localLen) {
                                restartFromZero = true
                                throw IllegalStateException("Content-Range 起点 $start 与本地 $localLen 不一致")
                            }
                            total = tot
                            if (body.contentLength() > 0 && end - start + 1 != body.contentLength()) {
                                restartFromZero = true
                                throw IllegalStateException("Content-Range 区间与 Content-Length 不符")
                            }
                        } else {
                            total = body.contentLength()
                            if (localLen > 0 && dest.exists()) dest.delete()
                        }
                        // resumed 只在本机偏移与响应起点一致时为真
                        FileOutputStream(dest, localLen > 0).use { out ->
                            body.byteStream().use { input ->
                                val buf = ByteArray(256 * 1024)
                                var read: Int
                                var lastReported = 0L
                                var sinceReport = 0L
                                while (input.read(buf).also { read = it } > 0) {
                                    out.write(buf, 0, read)
                                    sinceReport += read
                                    // 节流：每 1MB 才回调一次，避免上万次回调拖慢下载
                                    if (sinceReport >= 1024L * 1024) {
                                        sinceReport = 0
                                        val now = dest.length()
                                        if (now - lastReported >= 512L * 1024) {
                                            lastReported = now
                                            val pct = if (total > 0) (now.toFloat() / total) else -1f
                                            broadcastStage("下载系统环境", pct, "已下载 ${formatSize(now)}")
                                        }
                                    }
                                }
                            }
                        }
                        RvcLog.i("env: attempt=$attempt local=${dest.length()} total=$total")
                        if (total > 0 && dest.length() == total) return total
                        if (total > 0 && dest.length() > total) {
                            truncate(dest, total)
                            return total
                        }
                        if (total > 0 && dest.length() < total) {
                            // 连接提前结束：下一轮按新长度继续续传
                            RvcLog.w("env: 下载中断 ${dest.length()}/$total，继续续传")
                        }
                    }
                    else -> throw IllegalStateException("HTTP ${resp.code}")
                }
            }
        }
    }

    /** 解析 "bytes 800-999/1000"，返回 (start, end, total)；格式不符返回 null。 */
    private fun parseContentRange(v: String?): Triple<Long, Long, Long>? {
        if (v == null) return null
        val m = Regex("""bytes\s+(\d+)-(\d+)/(\d+)""").find(v) ?: return null
        return try {
            Triple(m.groupValues[1].toLong(), m.groupValues[2].toLong(), m.groupValues[3].toLong())
        } catch (_: Exception) {
            null
        }
    }

    /**
     * App 覆盖安装后同步后端工作副本。
     *
     * 正常升级不会再次进入 installInternal，如果只在这里拷贝 assets，新版 server.py
     * 的修复永远不会落到已安装环境。revision 变化时才覆盖代码，不删除 models、
     * uploads、outputs 等用户文件。
     */
    fun syncAppCodeIfNeeded(): Boolean {
        val stamp = File(EnvPaths.appRoot(context), ".android-assets-revision")
        if (runCatching { stamp.readText().trim() }.getOrNull() == BACKEND_REVISION) return false
        copyAssetsApp()
        migrateUserData()
        stamp.writeText(BACKEND_REVISION)
        return true
    }

    /**
     * 从 assets 拷贝 Python 后端代码工作副本。
     */
    private fun copyAssetsApp() {
        val appRoot = EnvPaths.appRoot(context)
        appRoot.mkdirs()

        // 注意：assets.list() 返回的名字不带 "/"，所以不能用 endsWith("/") 判目录；
        // 而且必须递归——infer/ 是后端核心库，models/ 放着示例模型，
        // 只拷第一层会导致后端缺模块无法启动。
        // 判断方式：list() 返回非空 => 目录，返回空 => 文件。
        // 不删除 appRoot：models/ 里可能有用户已上传的模型。
        val files = ArrayList<Pair<String, String>>()  // assetPath to 相对路径
        collectAssets("app", "", files)
        if (files.isEmpty()) throw IllegalStateException("assets/app 为空，安装包异常")

        broadcastLog("部署后端：共 ${files.size} 个文件")
        var done = 0
        var bytes = 0L
        for ((assetPath, rel) in files) {
            val out = File(appRoot, rel)
            out.parentFile?.mkdirs()
            context.assets.open(assetPath).use { input ->
                FileOutputStream(out).use { input.copyTo(it, 256 * 1024) }
            }
            // assets 里的脚本会丢失可执行位，显式补上
            if (rel.endsWith(".sh")) out.setExecutable(true, false)
            bytes += out.length()
            done++
            broadcastStage(
                "部署后端代码", done.toFloat() / files.size,
                "已部署 $done/${files.size} 个文件（${formatSize(bytes)}）"
            )
            if (done % 20 == 0 || rel.endsWith(".pth")) broadcastLog("部署后端：$rel")
        }
        broadcastLog("后端代码部署完成：${files.size} 个文件，${formatSize(bytes)}")
    }

    /**
     * 将旧版位于 app/ 内的用户资产移入外层目录，再交给 proot 独立绑定。
     * 旧文件默认移动；失败时复制，绝不覆盖已有同名文件。
     */
    private fun migrateUserData() {
        val appRoot = EnvPaths.appRoot(context)
        for (name in listOf("models", "uploads", "outputs")) {
            val old = File(appRoot, name)
            val dest = when (name) {
                "models" -> EnvPaths.modelsDir(context)
                "uploads" -> EnvPaths.uploadsDir(context)
                else -> EnvPaths.outputsDir(context)
            }
            dest.mkdirs()
            if (!old.isDirectory) continue
            old.listFiles()?.forEach { src ->
                val out = File(dest, src.name)
                if (out.exists()) return@forEach
                try {
                    if (!src.renameTo(out)) src.copyRecursively(out, overwrite = false)
                    RvcLog.i("env: migrated ${src.absolutePath} -> ${out.absolutePath}")
                } catch (e: Exception) {
                    RvcLog.e("env: migrate ${src.name} failed", e)
                }
            }
        }
    }

    /** 递归收集 assets 目录下所有文件，返回 (assetPath, 相对路径) 列表。 */
    private fun collectAssets(
        assetPath: String,
        rel: String,
        out: MutableList<Pair<String, String>>
    ) {
        val children = try {
            context.assets.list(assetPath) ?: return
        } catch (e: Exception) {
            RvcLog.w("env: list assets $assetPath failed: ${e.message}")
            return
        }
        if (children.isEmpty()) {
            // 文件（空目录在 assets 里不会出现）
            out.add(assetPath to rel)
            return
        }
        for (child in children) {
            val childAsset = "$assetPath/$child"
            val childRel = if (rel.isEmpty()) child else "$rel/$child"
            collectAssets(childAsset, childRel, out)
        }
    }

    /** 读取日志文件最后 n 行，用于把失败原因直接呈现给用户。 */
    private fun readLogTail(f: File, n: Int): String {
        return try {
            if (!f.exists()) return "（日志文件不存在：${f.absolutePath}）"
            val lines = f.readLines()
            if (lines.isEmpty()) "（日志为空）" else lines.takeLast(n).joinToString("\n")
        } catch (e: Exception) {
            "（读取日志失败：${e.message}）"
        }
    }

    private fun formatSize(bytes: Long): String {
        val mb = bytes / 1024.0 / 1024.0
        return if (mb >= 1024) "%.2f GB".format(mb / 1024) else "%.1f MB".format(mb)
    }
}
