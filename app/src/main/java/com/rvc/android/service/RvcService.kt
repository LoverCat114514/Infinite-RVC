package com.rvc.android.service

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.IBinder
import android.os.PowerManager
import com.rvc.android.env.EnvPaths
import com.rvc.android.env.EnvSettings
import com.rvc.android.env.EnvManager
import com.rvc.android.env.ProotRunner
import com.rvc.android.backend.BackendClient
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog

/**
 * 前台服务：常驻保活 + proot 后端进程守护。
 *
 * 职责：
 *  1. 首启时若环境未安装，触发 [EnvManager.install] 安装流程
 *  2. 环境就绪后启动 proot 内 server.py，持有 Process 引用
 *  3. 进程崩溃自动重启（用户可手动停止）
 *  4. 持有 WakeLock，防止转换中途系统杀后台导致闪退丢音频
 *  5. 前台通知展示后端存活状态
 */
class RvcService : Service() {

    companion object {
        /**
         * 最近一次后端自检失败的原因（多行）。界面横幅读它。
         *
         * 放在 companion 而不是走回调：服务可能比任何 Activity 都活得久，
         * 界面重建后需要能立刻拿到"当前为什么起不来"，而不是等下一次自检。
         */
        @Volatile
        var lastDependencyError: String? = null
            private set

        fun clearDependencyError() {
            lastDependencyError = null
        }

        const val CHANNEL_ID = "rvc-foreground"
        const val NOTIF_ID = 1001
        private const val MAX_RESTART_INTERVAL_MS = 30_000L
        /** 连续异常退出超过这个次数就停止自动重启（依赖缺失时重启没有意义）。 */
        private const val MAX_CRASH_RESTART = 3

        private const val PREFLIGHT_BAD = "PREFLIGHT_BAD "
        private const val PREFLIGHT_WEIGHT = "PREFLIGHT_WEIGHT "
        private const val PREFLIGHT_SUMMARY = "PREFLIGHT_SUMMARY"

        /**
         * 后端依赖探测脚本（写进 app 目录，在 proot 内以 `python3 preflight.py` 执行）。
         *
         * 设计要点：
         *  - 逐个 import，一个失败不影响后续探测，能一次报出全部缺失项；
         *  - 捕获 BaseException，ImportError 里套着的 OSError（如 libgomp.so.1 缺失）
         *    也会把类型和消息带出来；
         *  - 始终 exit 0，退出码在这个场景没有信息量。
         */
        /**
         * 启动前自检。
         *
         * 两部分：Python 模块能不能 import，以及**推理必需的权重文件在不在**。
         *
         * 只查模块是不够的 —— 权重是 bootstrap 联网下载的，apt/pip 全装好了、
         * 模块 13/13 全通过，但 hubert_base.pt 没下下来，后端照样能启动，
         * 界面显示「环境就绪」，用户点转换才炸出一个 FileNotFoundError。
         * 这个错误本来可以在启动时就拦住，并用一句人话告诉用户去补下载。
         *
         * 权重按「文件存在 + 尺寸达标」判断：与 OptionalPkg / bootstrap 的
         * 判据保持一致，避免三处标准不一。
         */
        private val PREFLIGHT_SCRIPT = """
import os
import sys

MODULES = [
    "flask", "flask_cors", "numpy", "scipy", "librosa", "soundfile",
    "torch", "torchaudio", "fairseq", "faiss", "pyworld", "torchcrepe",
    "onnxruntime",
]

bad = []
for name in MODULES:
    try:
        __import__(name)
    except BaseException as exc:
        msg = str(exc).replace(chr(10), " ").strip()
        print("PREFLIGHT_BAD %s :: %s: %s" % (name, type(exc).__name__, msg))
        bad.append(name)
    else:
        print("PREFLIGHT_OK %s" % name)

# 权重文件：大小下限与 bootstrap.sh / OptionalPkg.kt 保持一致
WEIGHTS = [
    ("hubert_base.pt", "/root/rvc-app/assets/hubert/hubert_base.pt", 150000000, True),
    ("rmvpe.pt", "/root/rvc-app/assets/rmvpe/rmvpe.pt", 170000000, False),
]

missing_required = []
for label, path, min_size, required in WEIGHTS:
    try:
        size = os.path.getsize(path)
    except OSError:
        size = -1
    if size < min_size:
        if size < 0:
            print("PREFLIGHT_WEIGHT %s :: 缺失" % label)
        else:
            print("PREFLIGHT_WEIGHT %s :: 不完整（%d / %d 字节）" % (label, size, min_size))
        if required:
            missing_required.append(label)
    else:
        print("PREFLIGHT_WEIGHT_OK %s :: %d" % (label, size))

print("PREFLIGHT_SUMMARY bad=%d total=%d weights_missing=%d"
      % (len(bad), len(MODULES), len(missing_required)))
sys.exit(0)
"""

        @Volatile
        var instance: RvcService? = null
            private set

        /** 后端进程是否存活（供 UI 查询） */
        @Volatile
        var serverProcess: Process? = null
            private set

        @Volatile
        var isInstalling: Boolean = false
            private set

        fun start(context: Context) {
            val intent = Intent(context, RvcService::class.java)
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                context.startForegroundService(intent)
            } else {
                context.startService(intent)
            }
        }

        fun stop(context: Context) {
            context.stopService(Intent(context, RvcService::class.java))
        }

        /**
         * 重启后端：停服务再拉起来。
         *
         * 补完权重/依赖后必须走这条路 —— 预检结果缓存在 [lastDependencyError]，
         * 不重启的话界面横幅会一直挂着「权重未就绪」，即使文件已经下好。
         */
        fun restart(context: Context) {
            stop(context)
            start(context)
        }
    }

    private var wakeLock: PowerManager.WakeLock? = null
    private var restartRunnable: Runnable? = null
    private val restartExecutor = java.util.concurrent.Executors.newSingleThreadExecutor()

    /** 后端连续异常退出次数，用于放弃无意义的重启循环。 */
    @Volatile
    private var crashCount = 0

    /**
     * 后端启动任务线程池（单线程，串行）。
     *
     * 单独用一个池而不是复用 restartExecutor：restartExecutor 里排的是延时重启，
     * 如果把启动也塞进去，一次慢自检会把它后面的重启等待一起推迟。
     */
    private val startExecutor = java.util.concurrent.Executors.newSingleThreadExecutor()

    /** 已有一次启动流程在排队/执行中，避免 onStartCommand 多次触发重复启动。 */
    @Volatile
    private var startInFlight = false

    override fun onCreate() {
        super.onCreate()
        instance = this
        ensureChannel()
        acquireWakeLock()
        startForegroundCompat(buildNotification("正在初始化…"))
        RvcLog.i("service: onCreate")
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        RvcLog.i("service: onStartCommand")
        startForegroundCompat(buildNotification("正在初始化…"))

        if (EnvSettings.isInstalled(this) && !isInstalling) {
            // 环境已就绪，拉起后端。
            //
            // 注意不能在这里直接调 ensureServer()：onStartCommand 跑在主线程，
            // 而 ensureServer 里要做 proot exec + python3 import torch 自检，
            // 在手机上要 5~15 秒。之前就是这一句把整个界面冻住 ——
            // 用户看到的"每次打开软件都卡死，等一会儿才行"就是这个。
            requestEnsureServer()
        } else {
            // 首次启动：安装环境
            startInstall()
        }
        return START_STICKY
    }

    override fun onDestroy() {
        super.onDestroy()
        RvcLog.i("service: onDestroy, 停止后端进程")
        restartExecutor.shutdownNow()
        startExecutor.shutdownNow()
        restartRunnable = null
        serverProcess?.let { runCatching { it.destroy() } }
        wakeLock?.let { runCatching { if (it.isHeld) it.release() } }
        instance = null
        serverProcess = null
    }

    override fun onBind(intent: Intent?): IBinder? = null

    // ==================== 环境安装 ====================

    private fun startInstall() {
        if (isInstalling) return
        isInstalling = true
        updateNotification("正在下载系统环境…")
        val manager = EnvManager(this)
        Thread {
            manager.install(object : EnvManager.Listener {
                override fun onStage(stage: String, percent: Float, detail: String) {
                    RvcLog.i("service: install stage=$stage $percent detail=$detail")
                    updateNotification("$stage ${(percent * 100).toInt()}%")
                }

                override fun onLog(line: String) {
                    RvcLog.i("service: install log: $line")
                }

                override fun onDone(success: Boolean, message: String) {
                    isInstalling = false
                    if (success) {
                        RvcLog.i("service: 环境安装完成，启动后端")
                        startForegroundCompat(buildNotification("环境就绪，启动后端…"))
                        ensureServer()
                    } else {
                        RvcLog.e("service: 环境安装失败: $message")
                        // 失败不要 stopSelf：那会拆掉前台服务，用户回到 App 时
                        // 看到的就是一个已经退出的界面（这就是"卡住"的观感）。
                        // 保留服务与通知，把错误留在通知里，界面提供"重新安装"入口。
                        updateNotification("环境安装失败：$message（可在 App 内重试）")
                    }
                }
            })
        }.also { it.name = "rvc-env-install"; it.start() }
    }

    // ==================== 后端进程守护 ====================

    /**
     * 请求拉起后端：**立即返回**，真正的启动在 [startExecutor] 上执行。
     *
     * 加 in-flight 标记的原因：onStartCommand 可能被连续调用多次（Activity 重建、
     * 通知点开等），没有这个标记就会并发起两三个 proot 进程，端口被占、
     * 日志互相覆盖。
     */
    private fun requestEnsureServer() {
        if (serverProcess?.isAlive == true) return
        synchronized(startLock) {
            if (startInFlight) return
            startInFlight = true
        }
        startExecutor.execute {
            try {
                ensureServer()
            } catch (e: Exception) {
                RvcLog.e("service: ensureServer 异常", e)
            } finally {
                synchronized(startLock) { startInFlight = false }
            }
        }
    }

    private val startLock = Any()

    private fun ensureServer() {
        if (serverProcess?.isAlive == true) return

        // 覆盖安装 APK 后进程会被系统停止，这里是同步新版后端代码的可靠时机。
        // 否则已安装用户会一直运行旧 server.py，界面修复与接口修复对不上。
        runCatching { EnvManager(this).syncAppCodeIfNeeded() }
            .onFailure { RvcLog.e("service: 同步后端工作副本失败", it) }

        // ---- 启动前置检查 ----
        //
        // 直接拉起 server.py 时，如果 Python 依赖没装全（比如 pip 装到一半失败），
        // 进程会立刻以 code=1 退出，而日志里只有一句"后端异常退出(code=1)"，
        // 看不出是缺 flask 还是缺 torch。
        // 这里先用一条 import 探测把真实缺失的模块名抓出来，再决定要不要启动。
        val preflight = runPreflight()
        if (preflight != null) {
            RvcLog.e("service: 后端依赖自检失败 -> $preflight")
            lastDependencyError = preflight
            // 通知文字会被系统截断（"fairseq" 后面的原因就看不见了），
            // 只放短名；完整原因由界面横幅展示。
            updateNotification("后端依赖缺失（点开 App 查看详情）")
            LogStore.install.append("[error] 后端启动前自检失败：")
            for (l in preflight.lines()) LogStore.install.append("[error]   $l")
            LogStore.install.append("[error] 说明安装未完成，请在 App 内点「补齐依赖」")
            // 依赖缺失时重启没有意义，只会每 30 秒刷一条同样的错误
            return
        }
        lastDependencyError = null

        RvcLog.i("service: 启动 proot 后端 server.py")
        updateNotification("启动后端服务…")
        try {
            val runner = ProotRunner(this)
            runner.ensureProot()
            val logFile = java.io.File(EnvPaths.logsDir(this), "server.log")
            val proc = runner.startServer(logFile)
            serverProcess = proc
            watchServerReady(proc)

            Thread {
                val code = proc.waitFor()
                RvcLog.w("service: 后端进程退出 code=$code")
                serverProcess = null
                if (code == 0) {
                    // 正常退出（用户停止）：不重启
                    updateNotification("后端已停止")
                    stopSelf()
                    return@Thread
                }

                // 连续异常退出计数：避免"崩-重启-崩"无限循环刷通知
                crashCount++
                if (crashCount > MAX_CRASH_RESTART) {
                    RvcLog.e("service: 后端已连续异常退出 $crashCount 次，停止自动重启")
                    updateNotification("后端反复异常退出（code=$code），已停止自动重启")
                    LogStore.install.append(
                        "[error] 后端连续 $crashCount 次异常退出，已停止自动重启。" +
                            "请查看 logs/server.log 或点「重新安装环境」修复。"
                    )
                    return@Thread
                }

                // 异常退出：延时重启，避免快速崩溃循环
                val delayMs = MAX_RESTART_INTERVAL_MS * crashCount
                updateNotification("后端异常退出(code=$code)，${delayMs / 1000}s 后重启…")
                restartExecutor.execute {
                    Thread.sleep(delayMs)
                    if (!isInstalling) {
                        RvcLog.i("service: 重启后端进程")
                        requestEnsureServer()
                    }
                }
            }.also { it.name = "rvc-server-watch"; it.isDaemon = true; it.start() }
        } catch (e: Exception) {
            RvcLog.e("service: 启动后端失败", e)
            updateNotification("后端启动失败：${e.message}")
        }
    }

    /**
     * 后端依赖自检：在 proot 里 import 一遍关键模块。
     *
     * @return null 表示全部就绪；否则返回缺失模块名（或异常摘要）
     */
    private fun runPreflight(): String? {
        val logFile = java.io.File(EnvPaths.logsDir(this), "preflight.log")
        // 每次清空：这个文件是追加写的，上一次失败留下的 traceback 会一直
        // 留在尾部，让新的判断读到旧内容。
        runCatching { logFile.delete() }
        runCatching { logFile.createNewFile() }

        // 把探测脚本写成文件再执行，不用 `python3 -c '...'`。
        //
        // 为什么：模块列表一长，单引号嵌套就变成了易错且难读的一团长串；
        // 而且 -c 的失败输出只有一段 traceback 的尾部，第一个 import 挂了
        // 后面的模块根本没被测到，无法一次看清缺哪些。
        // 脚本逐个 import 并打印结构化结果，**永远 exit 0**——我们要的是
        // 诊断信息，不是退出码。
        val probe = java.io.File(EnvPaths.appRoot(this), "preflight.py")
        try {
            probe.parentFile?.mkdirs()
            probe.writeText(PREFLIGHT_SCRIPT)
        } catch (e: Exception) {
            return "无法写入自检脚本：${e.message}"
        }

        val code = try {
            ProotRunner(this).execSync(
                listOf("/bin/bash", "-lc", "cd /root/rvc-app && python3 preflight.py"),
                logFile
            )
        } catch (e: Exception) {
            return "无法执行自检：${e.message}"
        }

        val out = runCatching { logFile.readText() }.getOrDefault("")

        // 脚本没跑起来（python3 不存在、proot 起不来、脚本本身语法错）时
        // 不会有 SUMMARY 行，这时直接把原始输出交给用户，比"返回码 N"有用得多。
        if (!out.contains(PREFLIGHT_SUMMARY)) {
            val raw = out.lines()
                .map { it.trim() }
                .filter { it.isNotEmpty() }
                .takeLast(6)
                .joinToString(" / ")
            return if (raw.isEmpty()) {
                "自检没有产生任何输出（返回码 $code），proot 或 python3 可能不可用"
            } else {
                "自检异常（返回码 $code）：$raw"
            }
        }

        val bad = out.lines()
            .filter { it.startsWith(PREFLIGHT_BAD) }
            .map { it.removePrefix(PREFLIGHT_BAD).trim() }
        // 权重缺失单独归类：它不是 pip 能修的，要走「补下载」而不是「补齐依赖」，
        // 文案必须区分开，否则用户点了「补齐依赖」跑完一轮 apt/pip 依然失败。
        val missingWeights = out.lines()
            .filter { it.startsWith(PREFLIGHT_WEIGHT) }
            .map { it.removePrefix(PREFLIGHT_WEIGHT).trim() }
        if (bad.isEmpty() && missingWeights.isEmpty()) return null

        val parts = ArrayList<String>()
        if (bad.isNotEmpty()) {
            // 例如 libgomp.so.1 缺失会呈现为
            // "torch :: ImportError: libgomp.so.1: cannot open shared object file"，
            // 把原因一起带上，免得只看到模块名不知道为何装不上。
            val detail = bad.joinToString("；") { line ->
                val name = line.substringBefore(" :: ").trim()
                val why = line.substringAfter(" :: ", "").trim()
                if (why.isNotEmpty()) "$name（$why）" else name
            }
            parts.add("缺少/无法导入 ${bad.size} 个模块：$detail")
        }
        if (missingWeights.isNotEmpty()) {
            val detail = missingWeights.joinToString("；") { line ->
                val name = line.substringBefore(" :: ").trim()
                val why = line.substringAfter(" :: ", "").trim()
                if (why.isNotEmpty()) "$name（$why）" else name
            }
            parts.add("推理权重未就绪：$detail")
        }
        return parts.joinToString("\n")
    }

    // ==================== 通知与保活 ====================

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val mgr = getSystemService(NotificationManager::class.java)
            if (mgr.getNotificationChannel(CHANNEL_ID) == null) {
                mgr.createNotificationChannel(
                    NotificationChannel(
                        CHANNEL_ID,
                        "RVC 运行状态",
                        NotificationManager.IMPORTANCE_LOW
                    )
                )
            }
        }
    }

    private fun startForegroundCompat(notification: Notification) {
        // 三参数 startForeground(id, notif, type) 是 API 29+ 才有的；
        // 在 API 26~28 上调用会抛 NoSuchMethodError，必须分开判断。
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                NOTIF_ID, notification,
                android.content.pm.ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC
            )
        } else {
            startForeground(NOTIF_ID, notification)
        }
    }

    private fun buildNotification(text: String): Notification {
        val builder = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            Notification.Builder(this, CHANNEL_ID)
        } else {
            Notification.Builder(this)
        }
        return builder
            .setContentTitle(getString(com.rvc.android.R.string.app_name))
            .setContentText(text)
            .setSmallIcon(com.rvc.android.R.drawable.ic_notification)
            .setOngoing(true)
            .build()
    }

    /** 上一次推送的文案；相同则不重复 notify，避免通知栏闪烁。 */
    @Volatile
    private var lastNotifText: String? = null

    private fun updateNotification(text: String) {
        if (text == lastNotifText) return
        lastNotifText = text
        val mgr = getSystemService(NotificationManager::class.java)
        mgr.notify(NOTIF_ID, buildNotification(text))
    }

    /**
     * 进程拉起后轮询 /api/status，确认后端真的在监听端口再改通知。
     *
     * 为什么需要它：ensureServer() 在 startServer() 之后没有任何成功分支更新通知，
     * 于是"启动后端服务…"成了终态，后端早就绪了通知栏还挂着这句。
     * 冷启动 import torch 可能要十几秒，所以这里给足 120 秒，超时也只提示"较慢"，
     * 不报失败——否则用户会以为崩了。
     */
    private fun watchServerReady(proc: Process) {
        Thread {
            val deadline = System.currentTimeMillis() + 120_000
            var ok = false
            while (System.currentTimeMillis() < deadline) {
                if (!proc.isAlive) return@Thread
                if (BackendClient.isServerAlive()) {
                    ok = true
                    break
                }
                try {
                    Thread.sleep(1000)
                } catch (_: InterruptedException) {
                    return@Thread
                }
            }
            if (!ok) {
                updateNotification("后端启动较慢，仍在加载…")
                return@Thread
            }
            crashCount = 0
            updateNotification("后端已就绪 · 可开始转换")
            LogStore.install.append("[ok] 后端已就绪，可以开始转换")
        }.apply { name = "rvc-ready-watch"; isDaemon = true }.start()
    }

    private fun acquireWakeLock() {
        try {
            val pm = getSystemService(Context.POWER_SERVICE) as PowerManager
            wakeLock = pm.newWakeLock(
                PowerManager.PARTIAL_WAKE_LOCK,
                "RvcService:convert"
            ).apply {
                setReferenceCounted(false)
                acquire(10 * 60 * 1000L) // 最多持有 10 分钟，随任务周期刷新
            }
        } catch (e: Exception) {
            RvcLog.w("service: wakelock 获取失败: ${e.message}")
        }
    }
}
