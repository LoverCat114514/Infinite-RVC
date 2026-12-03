package com.rvc.android.tts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.util.Random
import kotlin.math.exp

/**
 * GPT 语义 token 解码。
 *
 * ## 为什么采样要自己写
 *
 * VoiceBag 导出的 ONNX 图把采样也编进了计算图（Softmax → RandomUniformLike →
 * ArgMax 的 gumbel 技巧）。这带来两个致命问题：
 *
 *  · 采样在图内是**确定性**的（同一输入永远同一输出），连跑 8 次结果完全相同，
 *    短文本会稳定地一步就吐 EOS
 *  · 无法实现上游「前 11 步屏蔽 EOS」的保护
 *
 * 所以本项目把采样移出图：图里 ArgMax 的输入换成新增的 `forced_token`，
 * 同时把 logits 暴露为最后一个图输出。采样在 Kotlin 侧实现，与上游
 * `sample()`（repetition_penalty → top_p → temperature → top_k → multinomial）
 * 逐步对齐。
 *
 * ## 前 11 步屏蔽 EOS
 *
 * 上游 `infer_panel_naive` 有 `if idx < 11: logits = logits[:, :-1]`，强制至少
 * 生成 10 个语义 token（约 0.4 秒音频）。短句（如「你好」）的自然预测就是
 * 立刻 EOS，没有这层保护会输出空音频。
 *
 * ## 输出布局（已实测确认）
 *
 *  first_stage: [y, y_emb, present_k_0, present_v_0, …, present_k_23, present_v_23, logits]
 *                └─ 0 ─┘└─ 1 ─┘ └────────── 2 … 49 ──────────┘        └── 50 ──┘
 *
 *  stage:       [y, y_emb, stop_condition, present_k_0, …, present_v_23, logits]
 *                └0┘└─1─┘ └────── 2 ──────┘ └──── 3 … 50 ────┘        └─ 51 ─┘
 *
 * 注意 stage 的 KV 从**第 3 个**输出开始（中间多插了 stop_condition），
 * 第一轮之后每次都要按这个新偏移取。
 */
class GsvSemanticDecoder(
    private val env: OrtEnvironment,
    private val encoder: OrtSession,
    private val firstStage: OrtSession,
    private val stage: OrtSession,
    private val random: Random = Random(),
) {

    /** 采样参数。默认值取自 s1v3.ckpt 的 `inference.top_k = 5`。 */
    data class Sampling(
        val temperature: Float = 1.0f,
        val topK: Int = 5,
        val topP: Float = 1.0f,
        val repetitionPenalty: Float = 1.35f,
    )

    data class Result(
        /** 语义 token，已剔除 EOS 与 pad。 */
        val tokens: LongArray,
        /** encoder 输出 x，声学阶段不直接用，但保留便于调试。 */
        val x: FloatArray,
        val xShape: LongArray,
        /** encoder 输出的 prompts（参考音频的语义 token）。 */
        val prompts: LongArray,
        val steps: Int,
    )

    fun decode(
        refSeq: LongArray,
        refLen: Int,
        textSeq: LongArray,
        textLen: Int,
        refBert: FloatArray,
        textBert: FloatArray,
        sslContent: FloatArray,
        sslShape: LongArray,
        sampling: Sampling = Sampling(),
        maxSteps: Int = 1500,
        eosShieldSteps: Int = 11,
    ): Result {
        // ---------- encoder ----------
        val xOut: FloatArray
        val xShape: LongArray
        val prompts: LongArray
        OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(refSeq), longArrayOf(1, refLen.toLong())).use { refT ->
            OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(textSeq), longArrayOf(1, textLen.toLong())).use { txtT ->
                GsvTensor.f32(env, refBert, longArrayOf(refLen.toLong(), 1024)).use { rb ->
                    GsvTensor.f32(env, textBert, longArrayOf(textLen.toLong(), 1024)).use { tb ->
                        GsvTensor.f32(env, sslContent, sslShape).use { ssl ->
                            encoder.run(
                                mapOf(
                                    "ref_seq" to refT,
                                    "text_seq" to txtT,
                                    "ref_bert" to rb,
                                    "text_bert" to tb,
                                    "ssl_content" to ssl,
                                )
                            ).use { r ->
                                val xT = r.get(0) as OnnxTensor
                                xShape = xT.info.shape
                                xOut = GsvTensor.floats(xT)
                                prompts = GsvTensor.longs(r.get(1) as OnnxTensor)
                            }
                        }
                    }
                }
            }
        }

        val promptLen = prompts.size
        val samplingArr = floatArrayOf(
            sampling.temperature,
            sampling.topK.toFloat(),
            sampling.topP,
            sampling.repetitionPenalty,
        )

        // ---------- first stage ----------
        // y 会一路增长，用它同时充当 stage 的 iy 输入
        var y: LongArray
        var yEmb: FloatArray
        var yEmbShape: LongArray
        var kvs: Array<OnnxTensor?>
        var logits: FloatArray
        val produced = ArrayList<Long>(64)

        OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(longArrayOf(0L)), longArrayOf(1)).use { forced ->
            GsvTensor.f32(env, xOut, xShape).use { xT ->
                OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(prompts), longArrayOf(1, promptLen.toLong())).use { pT ->
                    GsvTensor.f32(env, samplingArr, longArrayOf(4)).use { sT ->
                        firstStage.run(
                            mapOf(
                                "x" to xT,
                                "prompts" to pT,
                                "sampling" to sT,
                                "forced_token" to forced,
                            )
                        ).use { r ->
                            y = GsvTensor.longs(r.get(0) as OnnxTensor)
                            val embT = r.get(1) as OnnxTensor
                            yEmbShape = embT.info.shape
                            yEmb = GsvTensor.floats(embT)
                            kvs = Array(48) { i -> copyOf(r.get(2 + i) as OnnxTensor) }
                            logits = GsvTensor.floats(r.get(r.size().toInt() - 1) as OnnxTensor)
                        }
                    }
                }
            }
        }

        var step = 0
        var tok = sample(logits, prompts, sampling, shieldEos = true)
        produced.add(tok)
        y = y + tok
        step = 1
        var stopped = tok == GsvSemanticDecoder.EOS.toLong() ||
            argmax(logits, shieldEos = true) == GsvSemanticDecoder.EOS

        // ---------- stage loop ----------
        while (!stopped && step < maxSteps) {
            val iyLen = y.size
            val nextKv = arrayOfNulls<OnnxTensor>(48)
            var nextY: LongArray? = null
            var nextEmb: FloatArray? = null
            var nextEmbShape: LongArray? = null
            var nextLogits: FloatArray? = null

            val tensors = ArrayList<OnnxTensor>(52)
            try {
                tensors.add(
                    OnnxTensor.createTensor(
                        env, java.nio.LongBuffer.wrap(y), longArrayOf(1, iyLen.toLong())
                    )
                )
                tensors.add(GsvTensor.f32(env, yEmb, yEmbShape))
                for (i in 0 until 48) tensors.add(kvs[i] ?: error("KV $i 未就绪"))
                tensors.add(GsvTensor.f32(env, samplingArr, longArrayOf(4)))
                tensors.add(
                    OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(longArrayOf(0L)), longArrayOf(1))
                )

                // 按图的输入名顺序喂，而不是硬编码 —— stage 图的输入顺序是
                // iy, iy_emb, past_k_0, past_v_0, …, sampling, forced_token
                val feed = HashMap<String, OnnxTensor>(52)
                val names = stage.inputNames.toList()
                for (i in names.indices) feed[names[i]] = tensors[i]

                stage.run(feed).use { r ->
                    nextY = GsvTensor.longs(r.get(0) as OnnxTensor)
                    val embT = r.get(1) as OnnxTensor
                    nextEmbShape = embT.info.shape
                    nextEmb = GsvTensor.floats(embT)
                    // r.get(2) 是 stop_condition_tensor，图里用未屏蔽的 argmax 算的，
                    // 恒为 true，不可采信（见下方注释）。读出来仅为跳过该位置。
                    for (i in 0 until 48) nextKv[i] = copyOf(r.get(3 + i) as OnnxTensor)
                    nextLogits = GsvTensor.floats(r.get(r.size().toInt() - 1) as OnnxTensor)
                }
            } finally {
                for (t in tensors) runCatching { t.close() }
            }

            // 换 KV：旧的一律关掉，防止 24 层 × N 步把内存吃穿
            for (i in 0 until 48) {
                runCatching { kvs[i]?.close() }
                kvs[i] = nextKv[i]
            }
            y = nextY ?: break
            yEmb = nextEmb ?: break
            yEmbShape = nextEmbShape ?: break

            logits = nextLogits ?: break
            // 屏蔽计数必须与上游一致：上游是 `mask = steps < 11`，steps 从 1 起算，
            // 即前 10 次采样都屏蔽。这里 step 尚未自增，正好对上。
            val shield = step < eosShieldSteps
            tok = sample(logits, y, sampling, shield)
            produced.add(tok)
            y = y + tok
            step++

            // 图里的 stop_condition_tensor 用的是**未屏蔽**的 argmax，而 EOS 的
            // logit 天然最高，所以它在第一步就会为 true —— 直接采信会让短文本
            // 一个 token 都生成不出来。上游同样忽略它，只看屏蔽后的判定。
            if (tok == GsvSemanticDecoder.EOS.toLong() ||
                argmax(logits, shield) == GsvSemanticDecoder.EOS
            ) {
                stopped = true
            }
        }

        for (t in kvs) runCatching { t?.close() }

        return Result(sliceSemantic(produced), xOut, xShape, prompts, step)
    }

    /**
     * 剔除特殊 token。
     *
     * 上游的做法是 `[t for t in toks if t < 1024]`（VoiceBag 的
     * `SemanticTokenSlicing` 是先截到第一个 >=1024 再检查末位 0，两者等价
     * 于「只要正常 token」）。这里取前者，逻辑更直白。
     */
    private fun sliceSemantic(produced: List<Long>): LongArray {
        val out = LongArray(produced.size)
        var n = 0
        // 必须用 `t < EOS` 而不是 `t < VOCAB_SIZE`：VOCAB_SIZE 是 1025，
        // 正好把 EOS(1024) 放行，送进 condition 图会在 Gather 上炸
        // （idx=1024 超出 [-1024,1023]）。
        for (t in produced) if (t < EOS) out[n++] = t
        return out.copyOf(n)
    }

    /**
     * 采样。
     *
     * 顺序与上游 `logits_to_probs` 一致：
     * repetition_penalty → top_p → temperature → top_k → softmax → multinomial。
     *
     * @param history 已生成的 token（含 prompts），用于 repetition penalty
     * @param shieldEos 把 EOS 的 logit 压到 -inf
     */
    private fun sample(
        rawLogits: FloatArray,
        history: LongArray,
        s: Sampling,
        shieldEos: Boolean,
    ): Long {
        val logits = rawLogits.copyOf()
        if (shieldEos && logits.size > EOS) logits[EOS] = Float.NEGATIVE_INFINITY

        if (s.repetitionPenalty != 1.0f) {
            // 用 HashSet 去重：history 会随步数线性增长，逐 token 处理会 O(n²)
            val seen = HashSet<Int>(history.size * 2)
            for (t in history) seen.add(t.toInt())
            for (i in seen) {
                if (i in logits.indices && logits[i] != Float.NEGATIVE_INFINITY) {
                    logits[i] = if (logits[i] > 0) logits[i] / s.repetitionPenalty
                    else logits[i] * s.repetitionPenalty
                }
            }
        }

        if (s.topP < 1.0f) {
            val probs = softmax(logits)
            val order = probs.indices.sortedByDescending { probs[it] }
            val keep = BooleanArray(logits.size)
            var cum = 0f
            for (i in order) {
                keep[i] = true
                cum += probs[i]
                if (cum >= s.topP) break
            }
            for (i in logits.indices) if (!keep[i]) logits[i] = Float.NEGATIVE_INFINITY
        }

        if (s.temperature != 1.0f) {
            val t = s.temperature.coerceAtLeast(1e-5f)
            for (i in logits.indices) {
                if (logits[i] != Float.NEGATIVE_INFINITY) logits[i] /= t
            }
        }

        if (s.topK in 1 until logits.size) {
            val sorted = logits.sortedDescending()
            val threshold = sorted[s.topK - 1]
            for (i in logits.indices) {
                if (logits[i] < threshold) logits[i] = Float.NEGATIVE_INFINITY
            }
        }

        return multinomial(softmax(logits)).toLong()
    }

    private fun argmax(logits: FloatArray, shieldEos: Boolean): Int {
        var best = 0
        var bestV = Float.NEGATIVE_INFINITY
        val limit = if (shieldEos) minOf(logits.size, EOS) else logits.size
        for (i in 0 until limit) {
            if (logits[i] > bestV) { bestV = logits[i]; best = i }
        }
        return best
    }

    private fun softmax(logits: FloatArray): FloatArray {
        var max = Float.NEGATIVE_INFINITY
        for (v in logits) if (v > max) max = v
        val out = FloatArray(logits.size)
        var sum = 0.0
        for (i in logits.indices) {
            if (logits[i] == Float.NEGATIVE_INFINITY) { out[i] = 0f; continue }
            val e = exp((logits[i] - max).toDouble())
            out[i] = e.toFloat()
            sum += e
        }
        if (sum > 0.0) for (i in out.indices) out[i] = (out[i] / sum).toFloat()
        return out
    }

    /** 累积分布采样，O(n) 单次遍历。 */
    private fun multinomial(probs: FloatArray): Int {
        var total = 0.0
        for (p in probs) total += p
        if (total <= 0.0) return probs.indices.maxByOrNull { probs[it] } ?: 0
        var r = random.nextDouble() * total
        for (i in probs.indices) {
            r -= probs[i]
            if (r <= 0.0) return i
        }
        return probs.indexOfLast { it > 0f }.coerceAtLeast(0)
    }

    /**
     * 深拷贝张量。
     *
     * OrtSession.Result 关闭后其内部张量的数据失效，而 KV cache 要跨步持有，
     * 所以必须复制。直接 `t.value` 拿到的是 Ort 内部缓冲的视图，不能留。
     */
    private fun copyOf(t: OnnxTensor): OnnxTensor = GsvTensor.copy(env, t)

    companion object {
        const val VOCAB_SIZE = 1025
        const val EOS = 1024
    }
}
