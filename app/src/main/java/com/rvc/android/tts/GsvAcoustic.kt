package com.rvc.android.tts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.rvc.android.log.LogStore
import java.util.Random

/**
 * 声学模型：语义 token + 参考音频 → 波形。
 *
 * ## 链路
 *
 * ```
 * 参考音频 32k ──► reference-audio.onnx ──► ge[1,512,1], mel[1,100,T]
 * 参考语义 token ──┐
 * 参考 phoneme  ──┼► condition.onnx ──► ref_features[1,512,T]
 * ge ────────────┘
 * 目标语义 token ──┐
 * 目标 phoneme  ──┼► condition.onnx ──► target_features[1,512,T']
 * ge ────────────┘
 * [ref_features | target_features] ──► static.onnx ──► condition[1,L,1024], rope[1,L,64]
 * 4 步 CFM（dit.onnx）──► mel[1,100,T']
 * mel ──► vocoder ──► 48kHz 波形
 * ```
 *
 * ## 两个必须注意的细节
 *
 *  1. `condition.onnx` 的 `speed` 输入是 **float64**。传 float32 会直接报
 *     `Unexpected input data type`。
 *  2. CFM 迭代时参考段（前 R 帧）必须**每步清零**。这是 inpainting 的
 *     条件：参考部分不参与去噪，只作为条件输入。
 */
/** 上游 `AUTO_MIN_STEPS`：低于这个步数 cache-dit 无收益。 */
private const val CACHE_MIN_STEPS = 16

/**
 * 步级 DBCache。
 *
 * 上游 `cache_dit.py` 是**块级**的：DiT 被切成 front / middle / back 三段，
 * front 每步都跑，middle 在残差变化小于阈值时整段跳过，直接复用上一次的
 * middle 输出。我们的 `dit.onnx` 是一张整体导出的图，切不开，所以退化成
 * **步级**：比较相邻两步速度场的相对变化，足够小就跳过本步前向、沿用上一步
 * 的速度场。
 *
 * 判据沿用上游的归一化 L1：
 *
 * ```
 * fd = Σ|v - v_prev| / (Σ|v_prev| + eps)
 * ```
 *
 * `fd < threshold` 且连续命中次数未超 `fn` 时跳过。
 *
 * 只在 `steps >= 16` 时启用 —— 4 步蒸馏模型的每一步都在大幅改变速度场，
 * 任何一步跳过都会直接听出破音。
 */
internal class DitCache(
    private val fn: Int,
    private val threshold: Float,
    private val warmup: Int,
) {
    var lastVelocity: FloatArray = FloatArray(0)
        private set

    /** 上一步的位移向量 `x_t - x_{t-1}`。 */
    private var prevDelta: FloatArray = FloatArray(0)
    /** 上一步的输入 `x_t`，用来算本步的位移。 */
    private var prevX: FloatArray = FloatArray(0)
    private var hits = 0

    /**
     * 本步能否跳过 DiT 前向。
     *
     * 判据是**位移一致性**而不是潜变量大小：
     *
     * ```
     * delta      = x_t - x_{t-1}
     * fd         = Σ|delta - prevDelta| / (Σ|prevDelta| + eps)
     * ```
     *
     * 轨迹收敛时相邻两步的位移几乎相同（`fd → 0`），这时跳过一步只是少走
     * 一次几乎相同的增量，听感无损；发散时 `fd` 立刻变大，缓存自动失效。
     *
     * 用「相对潜变量大小」做判据是错的：早期步 x 的绝对值大，`dt*v / |x|`
     * 天然很小，会在最该算的时候就把缓存打开。
     */
    fun shouldSkip(x: FloatArray, step: Int): Boolean {
        if (fn <= 0) return false
        if (step < warmup) return false
        if (lastVelocity.size != x.size) return false
        if (prevX.size != x.size || prevDelta.size != x.size) return false
        if (hits >= fn) return false

        var diff = 0.0
        var base = 0.0
        for (i in x.indices) {
            val delta = x[i] - prevX[i]
            diff += kotlin.math.abs(delta - prevDelta[i]).toDouble()
            base += kotlin.math.abs(prevDelta[i]).toDouble()
        }
        val fd = diff / (base + 1e-8)
        return if (fd < threshold) {
            hits++
            true
        } else {
            hits = 0
            false
        }
    }

    /**
     * 记录本步的状态。
     *
     * @param x 本步的输入潜变量（**必须在更新前调用**）
     * @param velocity 本步 DiT 输出的速度场
     */
    fun record(x: FloatArray, velocity: FloatArray, step: Int) {
        if (step < 0) return
        lastVelocity = velocity.copyOf()
        if (prevX.size == x.size) {
            val d = FloatArray(x.size)
            for (i in x.indices) d[i] = x[i] - prevX[i]
            prevDelta = d
        } else {
            prevDelta = FloatArray(0)
        }
        prevX = x.copyOf()
    }
}

class GsvAcoustic(
    private val env: OrtEnvironment,
    private val refAudio: OrtSession,
    private val static: OrtSession,
    private val condition: OrtSession,
    private val dit: OrtSession,
    private val vocoder: OrtSession,
    private val random: Random = Random(),
) {

    data class Reference(
        /** `ge` 嵌入 `[1,512,1]`。 */
        val ge: FloatArray,
        /** 参考音频的 mel `[1,100,T]`。 */
        val mel: FloatArray,
        val melFrames: Int,
        /** 参考音频的 phoneme id。 */
        val phones: LongArray,
        /** 参考音频的语义 token。 */
        val promptCodes: LongArray,
        /** 参考特征 `[1,512,R]`（已截到最多 500 帧）。 */
        val features: FloatArray,
        val featureFrames: Int,
    )

    data class Options(
        val steps: Int = 4,
        val speed: Double = 1.0,
        /** v5dev 用 1.3，v5turbo / v4 用 0。 */
        val cfgRate: Float = 0f,
        val maxReferenceFrames: Int = 500,
        /** v5 的噪声缩放，v4 为 1.0。 */
        val noiseScale: Float = 1.0f,
        /**
         * 目标段分块帧数，0 表示不分块（V4）。
         *
         * V5 Turbo 官方按 640 帧一块跑，每块用上一块的尾部 32 帧 + 参考特征
         * 前段拼成新的条件，这样长文本的显存/内存占用是常数级。不分块也能出
         * 声，但长句的中间张量会线性膨胀。
         */
        val chunkFrames: Int = 0,
        /** 分块时保留的滚动尾部帧数（V5_ROLLING_TAIL_FRAMES）。 */
        val rollingTailFrames: Int = 32,
        /**
         * DBCache 步级缓存加速（对应上游 `cache_dit`）。
         *
         * 上游默认 `auto`：采样步数 < 16 时**直接关闭**（`AUTO_MIN_STEPS=16`），
         * 因为少步蒸馏模型没有可跳的冗余步。这里保持一致，`effectiveCacheFn`
         * 会把小于 16 步的请求折算成 0。
         */
        val cacheDit: Boolean = false,
        /** 缓存阈值，上游默认 0.02。 */
        val cacheThreshold: Float = 0.02f,
        /** 前若干步不缓存（上游 DEFAULT_WARMUP=8，这里按步数自适应）。 */
        val cacheWarmup: Int = 0,
    ) {
        /**
         * 实际生效的 `fn`：0 表示不启用。
         *
         * 上游 `resolve_fn` 的 `auto` 分支：`steps >= 16` 才给 `AUTO_FN=8`，
         * 再被 `depth - 1` 夹一次。这里 `fn` 取 `steps / 4`（16 步→4、
         * 32 步→8），保证不会把整段 CFM 全跳掉。
         */
        fun effectiveCacheFn(): Int {
            if (!cacheDit) return 0
            if (steps < CACHE_MIN_STEPS) return 0
            return (steps / 4).coerceIn(1, 8)
        }
    }

    /**
     * 准备参考音频特征。
     *
     * @param audio32k 32kHz 单声道
     */
    fun prepareReference(
        audio32k: FloatArray,
        phones: LongArray,
        promptCodes: LongArray,
        opts: Options = Options(),
    ): Reference {
        // 1) reference-audio → ge + mel
        val ge: FloatArray
        val geShape: LongArray
        val mel: FloatArray
        val melShape: LongArray
        GsvTensor.f32(env, audio32k, longArrayOf(1, audio32k.size.toLong())).use { a ->
            refAudio.run(mapOf("audio" to a)).use { r ->
                val g = r.get(0) as OnnxTensor
                geShape = g.info.shape
                ge = GsvTensor.floats(g)
                val m = r.get(1) as OnnxTensor
                melShape = m.info.shape
                mel = GsvTensor.floats(m)
            }
        }

        // 2) condition → 参考特征
        val refFeatures = runCondition(
            codes = promptCodes,
            phones = phones,
            ge = ge,
            geShape = geShape,
            speed = opts.speed,
        )
        val refShape = refFeatures.second

        // 3) 截到末 500 帧（官方默认 V5_REFERENCE_FRAMES）
        val melFrames = melShape[2].toInt()
        val featFrames = refShape[2].toInt()
        val usable = minOf(melFrames, featFrames)
        val start = maxOf(0, usable - opts.maxReferenceFrames)
        val keep = usable - start

        val melOut = sliceFrames(mel, channels = 100, total = melFrames, start = start, count = keep)
        val featOut = sliceFrames(refFeatures.first, channels = 512, total = featFrames, start = start, count = keep)

        return Reference(
            ge = ge,
            mel = melOut,
            melFrames = keep,
            phones = phones,
            promptCodes = promptCodes,
            features = featOut,
            featureFrames = keep,
        )
    }

    /**
     * 生成目标 mel。
     *
     * @param semantic 目标语义 token（不含 EOS）
     * @param targetPhones 目标文本的 phoneme id
     */
    fun synthesizeMel(
        reference: Reference,
        semantic: LongArray,
        targetPhones: LongArray,
        opts: Options = Options(),
        onProgress: ((Int, Int) -> Unit)? = null,
    ): FloatArray {
        if (semantic.isEmpty()) throw IllegalArgumentException("语义 token 为空")

        // 目标特征
        val target = runCondition(
            codes = semantic,
            phones = targetPhones,
            ge = reference.ge,
            geShape = longArrayOf(1, 512, 1),
            speed = opts.speed,
        )
        val targetShape = target.second
        val targetFrames = targetShape[2].toInt()

        val refFrames = reference.featureFrames

        // V5：分块跑，每块都重新拼条件。V4：一次性跑完。
        if (opts.chunkFrames > 0 && targetFrames > opts.chunkFrames) {
            return synthesizeMelChunked(reference, target.first, targetFrames, opts, onProgress)
        }

        val totalFrames = refFrames + targetFrames

        // 拼接 [ref | target]
        val feats = FloatArray(512 * totalFrames)
        for (c in 0 until 512) {
            System.arraycopy(reference.features, c * refFrames, feats, c * totalFrames, refFrames)
            System.arraycopy(target.first, c * targetFrames, feats, c * totalFrames + refFrames, targetFrames)
        }

        // prompt：前 refFrames 帧填参考 mel，其余补 0
        val prompt = FloatArray(100 * totalFrames)
        for (c in 0 until 100) {
            System.arraycopy(reference.mel, c * refFrames, prompt, c * totalFrames, refFrames)
        }

        // static → condition / rope
        val cond: FloatArray
        val condShape: LongArray
        val rope: FloatArray
        val ropeShape: LongArray
        GsvTensor.f32(env, prompt, longArrayOf(1, 100, totalFrames.toLong())).use { pT ->
            GsvTensor.f32(env, feats, longArrayOf(1, 512, totalFrames.toLong())).use { fT ->
                static.run(mapOf("prompt" to pT, "features" to fT)).use { r ->
                    val c = r.get(0) as OnnxTensor
                    condShape = c.info.shape
                    cond = GsvTensor.floats(c)
                    val rp = r.get(1) as OnnxTensor
                    ropeShape = rp.info.shape
                    rope = GsvTensor.floats(rp)
                }
            }
        }

        // CFM 迭代
        val steps = opts.steps.coerceIn(1, 32)
        val dt = 1.0f / steps
        val x = FloatArray(100 * totalFrames)
        for (i in 0 until 100 * totalFrames) {
            x[i] = (random.nextGaussian().toFloat()) * opts.noiseScale
        }
        // 参考段清零
        for (c in 0 until 100) {
            java.util.Arrays.fill(x, c * totalFrames, c * totalFrames + refFrames, 0f)
        }

        val ditSession = dit
        val hasDt = ditSession.inputNames.contains("dt")

        // DBCache：步数不足 16 时 effectiveCacheFn() 返回 0，等价于关闭
        val cacheFn = opts.effectiveCacheFn()
        val warmup = if (opts.cacheWarmup > 0) opts.cacheWarmup
        else minOf(cacheFn, maxOf(1, steps / 2))
        val cache = DitCache(cacheFn, opts.cacheThreshold, warmup)
        val cacheOn = cacheFn > 0

        for (step in 0 until steps) {
            val time = step * dt
            // 命中缓存时跳过这一步的 DiT 前向，直接沿用上一次的速度场
            if (cacheOn && cache.shouldSkip(x, step)) {
                for (i in x.indices) x[i] += dt * cache.lastVelocity[i]
                for (c in 0 until 100) {
                    java.util.Arrays.fill(x, c * totalFrames, c * totalFrames + refFrames, 0f)
                }
                onProgress?.invoke(step + 1, steps)
                continue
            }
            GsvTensor.f32(env, x, longArrayOf(1, 100, totalFrames.toLong())).use { xT ->
                GsvTensor.f32(env, cond, condShape).use { cT ->
                    GsvTensor.f32(env, rope, ropeShape).use { rT ->
                        GsvTensor.scalarF32(env, time).use { tT ->
                            val feed = HashMap<String, OnnxTensor>(5)
                            feed["x"] = xT
                            feed["condition"] = cT
                            feed["rope"] = rT
                            feed["time"] = tT
                            if (hasDt) {
                                GsvTensor.scalarF32(env, dt).use { dT ->
                                    feed["dt"] = dT
                                    runDit(ditSession, feed, x, dt, refFrames, totalFrames, cache, step)
                                }
                            } else {
                                runDit(ditSession, feed, x, dt, refFrames, totalFrames, cache, step)
                            }
                        }
                    }
                }
            }
            onProgress?.invoke(step + 1, steps)
        }

        // 取目标段
        return sliceFrames(x, channels = 100, total = totalFrames, start = refFrames, count = targetFrames)
    }

    private fun runDit(
        session: OrtSession,
        feed: Map<String, OnnxTensor>,
        x: FloatArray,
        dt: Float,
        refFrames: Int,
        totalFrames: Int,
        cache: DitCache? = null,
        step: Int = -1,
    ) {
        session.run(feed).use { r ->
            val v = GsvTensor.floats(r.get(0) as OnnxTensor)
            cache?.record(x, v, step)
            for (i in x.indices) x[i] += dt * v[i]
        }
        // 参考段每步重置（inpainting 条件）
        for (c in 0 until 100) {
            java.util.Arrays.fill(x, c * totalFrames, c * totalFrames + refFrames, 0f)
        }
    }

    /** mel → 48kHz 波形。 */
    fun vocode(mel: FloatArray, frames: Int): FloatArray {
        GsvTensor.f32(env, mel, longArrayOf(1, 100, frames.toLong())).use { mT ->
            vocoder.run(mapOf("mel" to mT)).use { r ->
                return GsvTensor.floats(r.get(0) as OnnxTensor)
            }
        }
    }

    private fun runCondition(
        codes: LongArray,
        phones: LongArray,
        ge: FloatArray,
        geShape: LongArray,
        speed: Double,
    ): Pair<FloatArray, LongArray> {
        OnnxTensor.createTensor(
            env, java.nio.LongBuffer.wrap(codes), longArrayOf(1, 1, codes.size.toLong())
        ).use { cT ->
            OnnxTensor.createTensor(
                env, java.nio.LongBuffer.wrap(phones), longArrayOf(1, phones.size.toLong())
            ).use { pT ->
                GsvTensor.f32(env, ge, geShape).use { gT ->
                    GsvTensor.scalarF64(env, speed).use { sT ->
                        condition.run(
                            mapOf("codes" to cT, "phones" to pT, "ge" to gT, "speed" to sT)
                        ).use { r ->
                            val f = r.get(0) as OnnxTensor
                            return GsvTensor.floats(f) to f.info.shape
                        }
                    }
                }
            }
        }
    }

    /**
     * V5 的分块合成。
     *
     * 第 0 块直接用原始参考特征；之后每块把参考特征的前 `refFrames - tail` 帧
     * 与上一块尾部的 `tail` 帧拼起来当条件，这样块与块之间不会出现音色跳变。
     */
    private fun synthesizeMelChunked(
        reference: Reference,
        targetFeatures: FloatArray,
        targetFrames: Int,
        opts: Options,
        onProgress: ((Int, Int) -> Unit)?,
    ): FloatArray {
        val refFrames = reference.featureFrames
        val tail = opts.rollingTailFrames.coerceIn(0, refFrames)
        val head = refFrames - tail
        val chunk = opts.chunkFrames
        val steps = opts.steps.coerceIn(1, 32)
        val dt = 1.0f / steps

        val chunks = (targetFrames + chunk - 1) / chunk
        val out = FloatArray(100 * targetFrames)

        // 滚动状态：上一块的生成结果与它对应的目标特征
        var rollMel = FloatArray(0)
        var rollFeat = FloatArray(0)

        for (ci in 0 until chunks) {
            val start = ci * chunk
            val count = minOf(chunk, targetFrames - start)
            val total = refFrames + count

            // 条件特征 = [参考前段 | 上一块尾部 | 本块目标]
            // 第一块没有滚动历史，条件就是**完整**参考特征（官方 index==0 分支）；
            // 之后每块用「参考前 head 帧 + 上一块生成尾部 tail 帧」。
            val hasRoll = rollFeat.isNotEmpty()
            val feats = FloatArray(512 * total)
            for (c in 0 until 512) {
                if (hasRoll) {
                    System.arraycopy(reference.features, c * refFrames, feats, c * total, head)
                    System.arraycopy(rollFeat, c * tail, feats, c * total + head, tail)
                } else {
                    System.arraycopy(reference.features, c * refFrames, feats, c * total, refFrames)
                }
                System.arraycopy(targetFeatures, c * targetFrames + start, feats, c * total + refFrames, count)
            }

            // prompt mel 同布局
            val prompt = FloatArray(100 * total)
            for (c in 0 until 100) {
                if (hasRoll) {
                    System.arraycopy(reference.mel, c * refFrames, prompt, c * total, head)
                    System.arraycopy(rollMel, c * tail, prompt, c * total + head, tail)
                } else {
                    System.arraycopy(reference.mel, c * refFrames, prompt, c * total, refFrames)
                }
            }

            val cond: FloatArray
            val condShape: LongArray
            val rope: FloatArray
            val ropeShape: LongArray
            GsvTensor.f32(env, prompt, longArrayOf(1, 100, total.toLong())).use { pT ->
                GsvTensor.f32(env, feats, longArrayOf(1, 512, total.toLong())).use { fT ->
                    static.run(mapOf("prompt" to pT, "features" to fT)).use { r ->
                        val c0 = r.get(0) as OnnxTensor
                        condShape = c0.info.shape
                        cond = GsvTensor.floats(c0)
                        val rp = r.get(1) as OnnxTensor
                        ropeShape = rp.info.shape
                        rope = GsvTensor.floats(rp)
                    }
                }
            }

            val x = FloatArray(100 * total)
            for (i in x.indices) x[i] = random.nextGaussian().toFloat() * opts.noiseScale
            for (c in 0 until 100) {
                java.util.Arrays.fill(x, c * total, c * total + refFrames, 0f)
            }

            val hasDt = dit.inputNames.contains("dt")
            // 每块独立计数，缓存不跨块复用（块间条件是滚动拼出来的）
            val cacheFn = opts.effectiveCacheFn()
            val warmup = if (opts.cacheWarmup > 0) opts.cacheWarmup
            else minOf(cacheFn, maxOf(1, steps / 2))
            val cache = DitCache(cacheFn, opts.cacheThreshold, warmup)
            val cacheOn = cacheFn > 0
            for (step in 0 until steps) {
                val time = step * dt
                if (cacheOn && cache.shouldSkip(x, step)) {
                    for (i in x.indices) x[i] += dt * cache.lastVelocity[i]
                    for (c in 0 until 100) {
                        java.util.Arrays.fill(x, c * total, c * total + refFrames, 0f)
                    }
                    onProgress?.invoke(ci * steps + step + 1, chunks * steps)
                    continue
                }
                GsvTensor.f32(env, x, longArrayOf(1, 100, total.toLong())).use { xT ->
                    GsvTensor.f32(env, cond, condShape).use { cT ->
                        GsvTensor.f32(env, rope, ropeShape).use { rT ->
                            GsvTensor.scalarF32(env, time).use { tT ->
                                val feed = HashMap<String, OnnxTensor>(5)
                                feed["x"] = xT
                                feed["condition"] = cT
                                feed["rope"] = rT
                                feed["time"] = tT
                                if (hasDt) {
                                    GsvTensor.scalarF32(env, dt).use { dT ->
                                        feed["dt"] = dT
                                        runDit(dit, feed, x, dt, refFrames, total, cache, step)
                                    }
                                } else {
                                    runDit(dit, feed, x, dt, refFrames, total, cache, step)
                                }
                            }
                        }
                    }
                }
                onProgress?.invoke(ci * steps + step + 1, chunks * steps)
            }

            // 本块结果写进总输出
            val gen = sliceFrames(x, channels = 100, total = total, start = refFrames, count = count)
            for (c in 0 until 100) {
                System.arraycopy(gen, c * count, out, c * targetFrames + start, count)
            }

            // 滚动尾部：生成 mel 的末 tail 帧 + 本块目标特征的末 tail 帧
            if (tail > 0) {
                val keep = minOf(tail, count)
                rollMel = FloatArray(100 * keep)
                rollFeat = FloatArray(512 * keep)
                for (c in 0 until 100) {
                    System.arraycopy(gen, c * count + (count - keep), rollMel, c * keep, keep)
                }
                for (c in 0 until 512) {
                    System.arraycopy(targetFeatures, c * targetFrames + (start + count - keep), rollFeat, c * keep, keep)
                }
            }
        }
        return out
    }

    /** 从 `[1, C, T]` 布局里切出 `[start, start+count)` 帧。 */
    private fun sliceFrames(
        src: FloatArray,
        channels: Int,
        total: Int,
        start: Int,
        count: Int,
    ): FloatArray {
        val out = FloatArray(channels * count)
        for (c in 0 until channels) {
            System.arraycopy(src, c * total + start, out, c * count, count)
        }
        return out
    }
}
