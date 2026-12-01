package com.rvc.android.log

import android.util.Log
import com.rvc.android.env.EnvPaths
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

/**
 * 统一日志：同时输出到 logcat 与环境 logs/ 目录，便于排查后端问题。
 */
object RvcLog {
    private const val TAG = "RVC"
    private val lock = Any()
    private var logFile: File? = null
    private var logFileInitContext: android.content.Context? = null

    fun init(context: android.content.Context) {
        logFileInitContext = context
        try {
            EnvPaths.ensureDirs(context)
            logFile = File(EnvPaths.logsDir(context), "rvc.log")
        } catch (_: Exception) {
        }
    }

    fun i(msg: String) = write(3, msg, null)
    fun w(msg: String) = write(5, msg, null)
    fun e(msg: String, t: Throwable? = null) = write(6, msg, t)

    private fun write(level: Int, msg: String, t: Throwable?) {
        val line = buildString {
            append(SimpleDateFormat("HH:mm:ss.SSS", Locale.US).format(Date()))
            append("  ")
            append(msg)
            if (t != null) append("  << ").append(t.javaClass.simpleName).append(": ").append(t.message)
        }
        when (level) {
            3 -> Log.i(TAG, line)
            5 -> Log.w(TAG, line)
            else -> Log.e(TAG, line, t)
        }
        synchronized(lock) {
            logFile?.let { f ->
                try {
                    java.io.FileOutputStream(f, true).use { it.write((line + "\n").toByteArray()) }
                } catch (_: Exception) {
                }
            }
        }
    }
}
