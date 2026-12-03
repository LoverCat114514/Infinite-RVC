package com.rvc.android.ui

import android.content.Context
import android.os.Handler
import android.os.Looper
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import com.rvc.android.tts.GsvAssets
import com.rvc.android.tts.GsvEngine
import com.rvc.android.tts.GsvSessions
import com.rvc.android.tts.GsvStore
import com.rvc.android.tts.GsvWav
import java.io.File
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * TTS 会话管理：把 [GsvEngine] 的生命周期、后台线程和结果文件从 Activity 里剥离。
 *
 * ## 为什么单独一层
 *
 * 引擎加载要几十秒（1.9GB 权重）、合成一次要几十秒，都必须在后台线程；而
 * Activity 随时可能被回收。这一层负责：
 *
 *  · 串行化（同一时刻只跑一个合成任务，避免两份 1.9GB 权重同时驻留）
 *  · 缓存引擎实例（下次合成不用重新加载）
 *  · 取消（用户点「停止」时能真正中断）
 *  · 结果文件落盘到 outputs 目录，供试听/导出/发送到翻唱页复用
 */
object GsvTts {

    /** 合成结果。 */
    data class Output(
        val file: File,
        val seconds: Float,
        val tokens: Int,
        val elapsedMs: Long,
        val variant: GsvEngine.Variant,
    )

    /** 进度回调，全部在主线程调用。 */
    interface Listener {
        fun onStage(stage: String, percent: Int, message: String = "")
        fun onDone(output: Output)
        fun onError(message: String, detail: String? = null)
    }

    private val main = Handler(Looper.getMainLooper())
    private val worker: ExecutorService = Executors.newSingleThreadExecutor { r ->
        Thread(r, "gsv-tts").apply { priority = Thread.NORM_PRIORITY - 1 }
    }

    @Volatile
    private var engine: GsvEngine? = null
    private var lastBackend: GsvSessions.Backend? = null

    @Volatile
    private var running = false

    private val cancelled = AtomicBoolean(false)

    /** 上次用的参考音频与文本，界面上可以只改目标文本。 */
    @Volatile
    var lastVoice: GsvEngine.Voice? = null
        private set

    fun isRunning(): Boolean = running

    /** 某版本是否已准备好（图 + 权重齐）。 */
    fun isReady(context: Context, variant: GsvEngine.Variant): Boolean =
        GsvStore.isReady(context, variant)

    /** 某版本还缺多少字节。 */
    fun missingBytes(context: Context, variant: GsvEngine.Variant): Long =
        GsvStore.missingBytes(context, variant)

    /**
     * 准备某版本资源（下载 + 转换权重）。
     *
     * 这是重活：约 2.4GB 下载 + 几分钟转换。界面必须显示进度。
     */
    fun prepare(
        context: Context,
        variant: GsvEngine.Variant,
        listener: Listener,
    ) {
        if (running) {
            main.post { listener.onError("已有任务在跑") }
            return
        }
        running = true
        cancelled.set(false)
        val app = context.applicationContext

        worker.execute {
            try {
                val ok = GsvAssets.prepare(
                    context = app,
                    variant = variant,
                    onStage = { stage, pct ->
                        main.post { listener.onStage(stage, pct) }
                    },
                    onDetail = { detail ->
                        main.post { listener.onStage("下载中", -1, detail) }
                    },
                    cancelled = { cancelled.get() },
                )
                if (cancelled.get()) {
                    main.post { listener.onError("已取消") }
                } else if (ok) {
                    main.post {
                        listener.onStage("准备完成", 100)
                        listener.onDone(Output(File("/dev/null"), 0f, 0, 0, variant))
                    }
                } else {
                    main.post { listener.onError("资源准备失败，请检查网络后重试") }
                }
            } catch (t: Throwable) {
                RvcLog.e("gsv: 准备失败", t)
                main.post { listener.onError(t.message ?: "资源准备失败", t.stackTraceToString()) }
            } finally {
                running = false
            }
        }
    }

    /**
     * 合成。
     *
     * @param refAudio 参考音频（3~10 秒）
     * @param refText 参考音频对应的文本
     */
    fun synthesize(
        context: Context,
        text: String,
        variant: GsvEngine.Variant,
        refAudio: File?,
        refText: String,
        speed: Double = 1.0,
        steps: Int = 0,
        backend: String = "auto",
        cacheDit: Boolean = false,
        listener: Listener,
    ) {
        if (running) {
            main.post { listener.onError("正在合成中，请稍候") }
            return
        }
        if (text.isBlank()) {
            main.post { listener.onError("请先输入要合成的文本") }
            return
        }
        // 参考音频可选：为空时引擎会用内置默认音色
        if (refAudio != null && !refAudio.isFile) {
            main.post { listener.onError("参考音频不存在") }
            return
        }
        if (!isReady(context, variant)) {
            main.post { listener.onError("${variant.label} 资源尚未准备好，请先下载") }
            return
        }

        running = true
        cancelled.set(false)
        val app = context.applicationContext
        val voice = GsvEngine.Voice(refAudio, refText)
        lastVoice = voice

        worker.execute {
            val started = System.currentTimeMillis()
            try {
                main.post { listener.onStage("加载模型", 2, "首次加载约需 20-40 秒") }

                val be = GsvSessions.Backend.of(backend)
                // 换后端必须重建引擎（会话的 EP 在创建时就定死了）
                if (engine == null || lastBackend != be) {
                    engine?.close()
                    engine = GsvEngine(app, backend = be)
                    lastBackend = be
                }
                val e = engine!!
                e.load(variant)

                main.post { listener.onStage("合成中", 10) }
                val result = e.synthesize(
                    text = text,
                    voice = voice,
                    options = GsvEngine.Options(
                        variant = variant,
                        speed = speed,
                        steps = steps,
                        cacheDit = cacheDit,
                    ),
                ) { stage, pct ->
                    if (cancelled.get()) return@synthesize
                    main.post { listener.onStage(stage, 10 + pct * 85 / 100) }
                }

                if (cancelled.get()) {
                    main.post { listener.onError("已取消") }
                    return@execute
                }

                // 落盘到 outputs，供试听/导出/发到翻唱页
                val dir = File(app.filesDir, "rvc-env/outputs").apply { mkdirs() }
                val name = "tts_${variant.name.lowercase()}_${System.currentTimeMillis()}.wav"
                val out = File(dir, name)
                GsvWav.write(out, result.audio, result.sampleRate)

                val seconds = result.audio.size.toFloat() / result.sampleRate
                LogStore.optional.append(
                    "[tts] ${variant.label} 完成：${"%.1f".format(seconds)} 秒音频，" +
                        "${result.tokens} tokens，用时 ${(System.currentTimeMillis() - started) / 1000} 秒"
                )

                main.post {
                    listener.onStage("完成", 100)
                    listener.onDone(
                        Output(
                            file = out,
                            seconds = seconds,
                            tokens = result.tokens,
                            elapsedMs = System.currentTimeMillis() - started,
                            variant = variant,
                        )
                    )
                }
            } catch (t: Throwable) {
                RvcLog.e("gsv: 合成失败", t)
                main.post { listener.onError(t.message ?: "合成失败", t.stackTraceToString()) }
            } finally {
                running = false
            }
        }
    }

    fun cancel() {
        cancelled.set(true)
    }

    /** 释放引擎（Activity 销毁或内存紧张时调用）。 */
    fun release() {
        val e = engine ?: return
        engine = null
        runCatching { e.close() }
    }
}
