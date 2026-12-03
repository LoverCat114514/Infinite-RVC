package com.rvc.android.tts

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.rvc.android.log.RvcLog
import java.io.File

/**
 * ONNX 会话工厂。
 *
 * ## 为什么图和权重必须在同一个目录
 *
 * 这些图都是「图 + 外置权重」的分离布局：`.onnx` 里只存计算图，权重放在同目录的
 * `xxx_fp32.bin`，靠 initializer 的 `external_data.location` 用**相对路径**引用。
 * 一旦把 `.onnx` 和 `.bin` 分开，加载会直接失败：
 *
 * ```
 * External data path does not exist: ".../v4_sovits_fp32.bin"
 * ```
 *
 * 所以 [graphDir] 同时是权重目录，`GsvWeights.build` 的输出也必须写到这里。
 *
 * ## 内存策略
 *
 * V4 全部权重展开约 2.2GB（sovits 1.53G + t2s 0.31G + vocoder 58M +
 * hubert 377M + roberta 600M），不可能同时驻留。策略：
 *
 *  · HuBERT / RoBERTa 只在准备阶段用一次，用完立刻关
 *  · GPT 三图共享 `t2s_shared_fp32.bin`，一起常驻（0.31G）
 *  · 声学四图共享 `v4_sovits_fp32.bin`，dit 独占 1.33G
 *  · vocoder 单独 58M，常驻
 *
 * 峰值约 1.9G。OnePlus 13T 这类 12/16G 机型够用；小内存机型需要关掉 CPU arena。
 */
class GsvSessions(
    private val graphDir: File,
    private val threads: Int = defaultThreads(),
    private val backend: Backend = Backend.AUTO,
) : AutoCloseable {

    /**
     * 推理后端。
     *
     * `AUTO` 会按 GPU → NPU → CPU 的顺序挑第一个真正可用的 —— 不是查名字，
     * 而是拿一个 234 字节的探针图真跑一次（`GsvAccel.probe`），跑通才算数。
     */
    enum class Backend { AUTO, CPU, GPU, NPU;

        companion object {
            fun of(name: String): Backend = when (name.lowercase()) {
                "cpu" -> CPU
                "gpu" -> GPU
                "npu" -> NPU
                else -> AUTO
            }
        }
    }

    /** 实际生效的后端（AUTO 解析后的结果）。 */
    var resolved: Backend = Backend.CPU
        private set

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val open = ArrayList<OrtSession>(12)
    private var autoResolved = false

    /**
     * 建会话。
     *
     * @param arena CPU arena 会预留一大块内存不还给系统。加载 1.3G 的 dit 之后
     *   如果不关，后续 vocoder 分配容易 OOM。
     * @param xnnpack XNNPACK 对卷积密集的 vocoder 有帮助，但会抬高峰值内存。
     */
    fun make(
        name: String,
        arena: Boolean = true,
        xnnpack: Boolean = false,
        fullOptimize: Boolean = true,
    ): OrtSession {
        val path = File(graphDir, name)
        if (!path.isFile) throw IllegalStateException("缺少图文件：${path.absolutePath}")
        val target = resolveBackend()
        val so = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
            // 前端图（RoBERTa/HuBERT）是 fp16 权重，ORT 的 ALL_OPT 会做 MatMul+Add+Gelu
            // 融合，而 CPU EP 的 BiasGelu 只实现了 float32 版本，融合后直接加载失败。
            // BASIC 保留常量折叠与布局优化但不做算子融合，实测能正常跑。
            setOptimizationLevel(
                if (fullOptimize) OrtSession.SessionOptions.OptLevel.ALL_OPT
                else OrtSession.SessionOptions.OptLevel.BASIC_OPT
            )
            if (xnnpack) runCatching { addXnnpack(emptyMap()) }
            if (!arena) runCatching { addConfigEntry("session.use_env_allocators", "0") }
            applyBackend(this, target)
        }
        val started = System.currentTimeMillis()
        val session = env.createSession(path.absolutePath, so)
        RvcLog.i("gsv: 加载 $name 用时 ${System.currentTimeMillis() - started}ms")
        open.add(session)
        return session
    }

    /** AUTO 时探测一次并缓存，避免每张图都试。 */
    private fun resolveBackend(): Backend {
        if (backend != Backend.AUTO) {
            resolved = backend
            return backend
        }
        if (autoResolved) return resolved
        autoResolved = true
        resolved = when {
            GsvAccel.probe(Backend.GPU) -> Backend.GPU
            GsvAccel.probe(Backend.NPU) -> Backend.NPU
            else -> Backend.CPU
        }
        RvcLog.i("gsv: 推理后端 = $resolved")
        return resolved
    }

    private fun applyBackend(so: OrtSession.SessionOptions, target: Backend) {
        when (target) {
            Backend.GPU -> runCatching { so.addWebGPU(emptyMap()) }
                .onFailure { RvcLog.w("gsv: WebGPU 不可用 ${it.message}") }
            // addNnapi() 只接受 EnumSet<NNAPIFlags>，没有 Map 重载。
            // 用空集合 = 默认行为（允许 FP16 快速路径）。
            Backend.NPU -> runCatching { so.addNnapi() }
                .onFailure { RvcLog.w("gsv: NNAPI 不可用 ${it.message}") }
            else -> Unit
        }
    }

    /** 释放指定会话（HuBERT / RoBERTa 这类一次性的大模型）。 */
    fun release(session: OrtSession?) {
        if (session == null) return
        open.remove(session)
        runCatching { session.close() }
    }

    override fun close() {
        for (s in open) runCatching { s.close() }
        open.clear()
    }

    companion object {
        /**
         * 线程数。
         *
         * 手机上 4 线程通常是甜点：再往上会因为大小核调度和内存带宽反而变慢，
         * 而且 proot/后台场景更容易被系统限流。
         */
        fun defaultThreads(): Int =
            Runtime.getRuntime().availableProcessors().coerceIn(2, 6)
    }
}
