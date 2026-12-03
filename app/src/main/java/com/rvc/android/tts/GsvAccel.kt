package com.rvc.android.tts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.rvc.android.log.RvcLog
import java.io.File
import java.nio.FloatBuffer

/**
 * 推理后端探测。
 *
 * ## 为什么不看 `OrtEnvironment.getAvailableProviders()`
 *
 * 官方 AAR 里 `libonnxruntime.so` 编进了 WebGPU 与 NNAPI 的注册代码，所以
 * `getAvailableProviders()` **总是**把它们列出来 —— 哪怕这台设备的 GPU 驱动
 * 根本跑不起来，或者 NNAPI 后端一建会话就崩。
 *
 * 所以这里不看名字，直接拿一张 234 字节的探针图（`device-acceleration/probe.onnx`，
 * 内容是一次 `x * 2 + 1`）真跑一遍。跑通才算可用。
 *
 * ## 为什么要缓存结果
 *
 * 探测本身要建/毁一次会话，约 100-300ms。每张图都试一次会让首次加载多花几秒，
 * 所以结果缓存在 [cache] 里，一次进程生命周期只探一次。
 */
object GsvAccel {

    private val cache = HashMap<GsvSessions.Backend, Boolean>()

    /** 探针图内容：`out = x * 2 + 1`，输入 `[1,4]`。 */
    private val PROBE_INPUT = floatArrayOf(1f, 2f, 3f, 4f)
    private val PROBE_EXPECT = floatArrayOf(3f, 5f, 7f, 9f)

    /**
     * 探测某个后端是否真的可用。
     *
     * @return true 表示建会话成功、跑出正确结果、且没回退到 CPU
     */
    fun probe(backend: GsvSessions.Backend): Boolean {
        if (backend == GsvSessions.Backend.CPU) return true
        cache[backend]?.let { return it }
        val ok = runCatching { probeOnce(backend) }.getOrElse {
            RvcLog.w("gsv: 探测 $backend 失败：${it.message}")
            false
        }
        cache[backend] = ok
        RvcLog.i("gsv: 后端 $backend 可用 = $ok")
        return ok
    }

    private fun probeOnce(backend: GsvSessions.Backend): Boolean {
        val env = OrtEnvironment.getEnvironment()
        val bytes = loadProbeGraph() ?: return false
        val so = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(1)
            setInterOpNumThreads(1)
            // 关键：禁用 CPU 回退。否则即使 GPU 起不来，ORT 也会悄悄用 CPU 算完，
            // 探测就会误报「可用」。
            runCatching { addConfigEntry("session.disable_cpu_ep_fallback", "1") }
            when (backend) {
                GsvSessions.Backend.GPU -> addWebGPU(emptyMap())
                GsvSessions.Backend.NPU -> addNnapi()
                else -> return true
            }
        }
        env.createSession(bytes, so).use { session ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(PROBE_INPUT), longArrayOf(1, 4)).use { input ->
                session.run(mapOf("x" to input)).use { r ->
                    val out = r.get(0) as OnnxTensor
                    val v = out.floatBuffer
                    val got = FloatArray(4)
                    v.get(got)
                    return got.indices.all { kotlin.math.abs(got[it] - PROBE_EXPECT[it]) < 1e-3f }
                }
            }
        }
    }

    /**
     * 读取内置探针图。
     *
     * 这张 234 字节的图只有两个算子：`Mul(x, scale) -> Add(scaled, bias) -> y`，
     * 输入 `x` 是 `[1,4]`，`scale=2`、`bias=1` 作为 initializer 固化在图里。
     * 用它而不是现造一张图，是因为手写 ONNX protobuf 极易出错，而这张图本来
     * 就是 VoiceBag 用来做同一件事的。
     */
    private fun loadProbeGraph(): ByteArray? = runCatching {
        val f = File(cacheDir, "probe.onnx")
        if (!f.isFile || f.length() == 0L) {
            cacheDir.mkdirs()
            GsvAssets.assetBytes(context, "gsv/accel/probe.onnx")?.let { f.writeBytes(it) }
        }
        if (f.isFile) f.readBytes() else null
    }.getOrNull()

    private lateinit var context: android.content.Context
    private lateinit var cacheDir: File

    /** 必须在使用 [probe] 前调用一次。 */
    fun init(ctx: android.content.Context) {
        context = ctx.applicationContext
        cacheDir = File(com.rvc.android.env.EnvPaths.root(context), "gsv-accel").apply { mkdirs() }
        cache.clear()
    }
}
