package com.rvc.android.backend

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import com.rvc.android.env.EnvManager
import com.rvc.android.env.EnvPaths
import com.rvc.android.env.EnvSettings
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 诊断报告生成器。
 *
 * 为什么要有这个：
 *
 *  用户翻唱失败时，界面上只有一句「转换失败」。想反馈问题，能提供的信息
 *  基本为零 —— 哪个模型、什么参数、哪一步炸的、缺不缺依赖，全不知道。
 *  让人截图日志也不现实，安装日志动辄上千行，截几张图什么也看不出来。
 *
 *  这里把「复现问题需要的东西」拼成一份纯文本，用户可以复制到剪贴板、
 *  存成文件、或者直接分享出去。不联网、不上传，完全本地生成。
 *
 * 内容取舍原则：
 *  - 带上能定位问题的：设备、系统、App 版本、后端依赖版本、失败任务的
 *    参数与完整 traceback、最近日志尾部
 *  - 不带任何隐私内容：不含音频内容、模型权重、账号信息、文件路径里的
 *    用户名（Android 私有目录路径是 /data/user/0/<pkg>/，本来就没有用户
 *    名，但显式说明一下让人放心）
 */
object DiagnosticReport {

    /** 日志尾部保留行数。太多没人看，太少不够定位。 */
    private const val LOG_TAIL_LINES = 200

    /** 生成的报告文件名前缀。 */
    private const val PREFIX = "rvc-diagnostic"

    /**
     * 生成报告文本。
     *
     * @param context 用于读设备信息与包信息
     * @param taskStatus 失败任务的最终状态（可为 null，比如后端根本起不来）
     * @param extraNote 用户自己填的补充说明
     */
    fun build(
        context: Context,
        taskStatus: BackendClient.TaskStatus? = null,
        extraNote: String = "",
    ): String {
        val sb = StringBuilder()
        val line = "=".repeat(60)

        sb.appendLine(line)
        sb.appendLine("Infinite RVC 诊断报告")
        sb.appendLine(line)
        sb.appendLine("生成时间: ${stamp()}")
        sb.appendLine()

        // ---- 设备与系统 ----
        sb.appendLine("[设备]")
        sb.appendLine("型号: ${Build.MANUFACTURER} ${Build.MODEL}")
        sb.appendLine("设备代号: ${Build.DEVICE}")
        sb.appendLine("Android: ${Build.VERSION.RELEASE} (API ${Build.VERSION.SDK_INT})")
        sb.appendLine("ABI: ${Build.SUPPORTED_ABIS.joinToString(", ")}")
        sb.appendLine("CPU 核心: ${Runtime.getRuntime().availableProcessors()}")
        val rt = Runtime.getRuntime()
        sb.appendLine("堆内存上限: ${rt.maxMemory() / 1024 / 1024} MB")
        sb.appendLine()

        // ---- App ----
        sb.appendLine("[App]")
        try {
            val pm = context.packageManager
            val info = pm.getPackageInfo(context.packageName, 0)
            @Suppress("DEPRECATION")
            val code = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
                info.longVersionCode
            } else {
                info.versionCode.toLong()
            }
            sb.appendLine("版本: ${info.versionName} ($code)")
            sb.appendLine("包名: ${context.packageName}")
        } catch (e: PackageManager.NameNotFoundException) {
            sb.appendLine("版本: 读取失败 (${e.message})")
        }
        sb.appendLine("后端版本: ${EnvManager.BACKEND_REVISION}")
        sb.appendLine("环境已安装: ${EnvSettings.isInstalled(context)}")
        sb.appendLine()

        // ---- 后端状态 ----
        sb.appendLine("[后端]")
        val diag = BackendClient.fetchDiagnostics()
        if (diag == null) {
            sb.appendLine("状态: 无法连接 (127.0.0.1:18080)")
            sb.appendLine("  后端没起来时，转换失败的直接原因通常在这里。")
            sb.appendLine("  请同时查看下方「服务日志」。")
        } else {
            val env = diag.env
            sb.appendLine("状态: 运行中")
            sb.appendLine("Python: ${env.optString("python", "?")}")
            sb.appendLine("推理设备: ${env.optString("device", "?")}")
            sb.appendLine("ONNX 加速: ${env.optBoolean("onnx", false)}")
            sb.appendLine("模型已加载: ${env.optBoolean("model_loaded", false)}")
            sb.appendLine("HuBERT 已加载: ${env.optBoolean("hubert_loaded", false)}")
            sb.appendLine("模型数量: ${env.optInt("models_count", 0)}")
            // 线程数会影响 proot 下 PyTorch 卷积能否跑通（Broken promise 的诱因），
            // 排查这类问题第一眼看的就是它。
            sb.appendLine("线程数: OMP=${env.optString("threads", "-")} / torch=${env.optInt("torch_threads", -1)}")
            sb.appendLine("任务总数: ${diag.totalTasks}（运行中 ${diag.runningTasks}）")
            sb.appendLine()
            sb.appendLine("[依赖模块]")
            val keys = diag.modules.keys().asSequence().toList().sorted()
            for (k in keys) {
                val v = diag.modules.optString(k, "?")
                val mark = if (v.startsWith("MISSING") || v == "not installed") " ✗" else ""
                sb.appendLine("  $k: $v$mark")
            }
            // 后端侧记录的最近一次失败，与本次 UI 状态可能不同（比如重启过）
            val re = diag.recentError
            if (re != null && taskStatus?.errorTrace.isNullOrEmpty()) {
                sb.appendLine()
                sb.appendLine("[后端记录的最近一次失败]")
                sb.appendLine("任务: ${re.optString("task_id", "?")}")
                sb.appendLine("时间: ${re.optString("created_at", "?")}")
                sb.appendLine("状态: ${re.optString("status", "?")}")
                sb.appendLine("错误: ${re.optString("error", "?")}")
                sb.appendLine("类型: ${re.optString("error_type", "?")}")
                re.optJSONObject("params")?.let { p ->
                    sb.appendLine("参数: ${p.toString()}")
                }
                val tr = re.optString("error_trace", "")
                if (tr.isNotEmpty()) {
                    sb.appendLine("栈:")
                    sb.appendLine(tr.trimEnd())
                }
            }
        }
        sb.appendLine()

        // ---- 本次失败的任务 ----
        if (taskStatus != null) {
            sb.appendLine("[本次任务]")
            sb.appendLine("任务 ID: ${taskStatus.id}")
            sb.appendLine("状态: ${taskStatus.status}")
            sb.appendLine("阶段: ${taskStatus.stage}")
            sb.appendLine("进度: ${taskStatus.progress}%")
            if (taskStatus.message.isNotEmpty()) {
                sb.appendLine("说明: ${taskStatus.message}")
            }
            if (taskStatus.error.isNotEmpty()) {
                sb.appendLine("错误: ${taskStatus.error}")
            }
            if (taskStatus.errorType.isNotEmpty()) {
                sb.appendLine("异常类型: ${taskStatus.errorType}")
            }
            if (taskStatus.errorTrace.isNotEmpty()) {
                sb.appendLine()
                sb.appendLine("[异常栈]")
                sb.appendLine(taskStatus.errorTrace.trimEnd())
            }
            sb.appendLine()
        }

        // ---- 用户补充 ----
        if (extraNote.isNotBlank()) {
            sb.appendLine("[用户描述]")
            sb.appendLine(extraNote.trim())
            sb.appendLine()
        }

        // ---- 日志尾部 ----
        sb.appendLine("[安装日志 · 末 $LOG_TAIL_LINES 行]")
        appendTail(sb, LogStore.install.snapshot(), LOG_TAIL_LINES)
        sb.appendLine()

        sb.appendLine("[服务日志 · 末 $LOG_TAIL_LINES 行]")
        val serverLog = File(EnvPaths.logsDir(context), "server.log")
        appendTail(sb, readTail(serverLog, 64 * 1024), LOG_TAIL_LINES)
        sb.appendLine()

        sb.appendLine("[可选组件日志 · 末 60 行]")
        appendTail(sb, LogStore.optional.snapshot(), 60)
        sb.appendLine()

        // bootstrap.log 必须单独带上。
        //
        // LogStore.install 是内存里的环形缓冲（5000 行），但 App 重启过之后
        // 它就从空开始；而 apt/pip 的完整输出只在 bootstrap.log 里。
        // 之前有个用户报「装完提示就绪，一转换就说 HuBERT 不存在」，
        // 报告里安装日志只有 4 行（重启后的残余），完全看不出权重到底下没下、
        // 下到哪一步断的 —— 恰恰是最需要的信息。
        sb.appendLine("[bootstrap 日志 · 末 $LOG_TAIL_LINES 行]")
        val bootLog = File(EnvPaths.logsDir(context), "bootstrap.log")
        appendTail(sb, readTail(bootLog, 128 * 1024), LOG_TAIL_LINES)
        sb.appendLine()

        val appRoot = EnvPaths.appRoot(context)

        // 原生崩溃栈。后端被 SIGKILL/SIGABRT 打死时 Python 的 except 抓不到，
        // server.log 只会停在最后一行普通日志（真机上的表现就是「卡在 5%」）。
        // 这份文件是唯一能看出死在哪一步的证据。
        sb.appendLine("[后端崩溃日志 · crash.log 末 80 行]")
        val crashLog = File(appRoot, ".state/crash.log")
        if (crashLog.isFile && crashLog.length() > 0) {
            appendTail(sb, readTail(crashLog, 64 * 1024), 80)
        } else {
            sb.appendLine("（无，说明后端没有发生过原生崩溃）")
        }
        sb.appendLine()

        // 任务账本：后端重启后内存任务表会清空，账本里保留着
        // 上次没跑完的任务与中断原因。
        sb.appendLine("[任务账本 · 最近 5 条]")
        val ledger = File(appRoot, ".state/tasks.json")
        if (ledger.isFile && ledger.length() > 0) {
            val text = readTail(ledger, 64 * 1024)
            appendTail(sb, text, 5)
        } else {
            sb.appendLine("（无）")
        }
        sb.appendLine()

        // 权重文件的实际状态：报告的价值在于"一眼看出缺什么"，
        // 让用户去日志里翻文件大小是浪费他的时间。
        sb.appendLine("[推理权重]")
        for ((label, rel, minBytes) in listOf(
            Triple("hubert_base.pt", "assets/hubert/hubert_base.pt", 150_000_000L),
            Triple("rmvpe.pt", "assets/rmvpe/rmvpe.pt", 170_000_000L),
        )) {
            val f = File(appRoot, rel)
            val size = if (f.isFile) f.length() else -1L
            val state = when {
                size < 0 -> "缺失 ✗"
                size < minBytes -> "不完整（$size / $minBytes 字节）✗"
                else -> "${size / 1048576} MB ✓"
            }
            sb.appendLine("  $label: $state")
        }
        sb.appendLine()

        sb.appendLine(line)
        sb.appendLine("报告结束。本文件在本地生成，未上传任何服务器。")
        sb.appendLine("不含音频内容、模型权重与账号信息。")
        sb.appendLine(line)

        return sb.toString()
    }

    /** 写到缓存目录并返回文件，供分享/保存。 */
    fun write(context: Context, text: String): File? {
        return try {
            val dir = File(context.cacheDir, "diagnostics").apply { mkdirs() }
            val f = File(dir, "$PREFIX-${SimpleDateFormat("MMdd-HHmmss", Locale.US).format(Date())}.txt")
            f.writeText(text)
            RvcLog.i("diagnostic report: ${f.absolutePath} (${text.length} chars)")
            f
        } catch (e: Exception) {
            RvcLog.e("diagnostic report write failed", e)
            null
        }
    }

    /** 日志目录下全部日志打包清单（给用户"导出全部日志"用）。 */
    fun listLogFiles(context: Context): List<File> {
        val dir = EnvPaths.logsDir(context)
        return dir.listFiles()?.filter { it.isFile && it.length() > 0 }?.sortedBy { it.name } ?: emptyList()
    }

    private fun appendTail(sb: StringBuilder, text: String, lines: Int) {
        if (text.isEmpty()) {
            sb.appendLine("(空)")
            return
        }
        val all = text.split('\n')
        val start = (all.size - lines).coerceAtLeast(0)
        if (start > 0) sb.appendLine("... 省略前 $start 行 ...")
        for (i in start until all.size) {
            sb.appendLine(all[i])
        }
    }

    private fun readTail(f: File, maxBytes: Int): String {
        if (!f.isFile) return ""
        return try {
            java.io.RandomAccessFile(f, "r").use { raf ->
                val len = raf.length()
                val start = (len - maxBytes).coerceAtLeast(0)
                raf.seek(start)
                val buf = ByteArray((len - start).toInt())
                raf.readFully(buf)
                String(buf, Charsets.UTF_8)
            }
        } catch (e: Exception) {
            "(读取失败: ${e.message})"
        }
    }

    private fun stamp(): String =
        SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(Date())
}
