package com.rvc.android.tts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.util.Random

/**
 * GPT-SoVITS 原生推理引擎（V4 / V5 Turbo）。
 *
 * 整条链路不经过 Python，全部在 ONNX Runtime 上跑：
 *
 * ```
 * 目标文本 ─► G2P ─► phoneme id ─► RoBERTa ─► BERT 特征 ─┐
 *                                                       ├─► GPT 解码 ─► 语义 token
 * 参考音频 ─► HuBERT ─► SSL 特征 ───────────────────────┘
 *
 * 参考音频 + 参考语义 ─┐
 *                    ├─► condition ─► static ─► DiT(CFM) ─► mel ─► vocoder ─► 48k
 * 目标语义 + phoneme ─┘
 * ```
 *
 * ## V4 与 V5 Turbo 的关系
 *
 * 两者图**结构同构**（condition / static / reference-audio 的节点数完全一样），
 * 差别只在权重、DiT 的 `dt` 输入和噪声尺度。所以共用一套代码，靠 [Variant]
 * 切换前缀与参数。
 *
 * 两个必须记住的差异：
 *
 *  · **vocoder 是不同文件**：`v4-vocoder-subpixel.onnx` / `v5-vocoder-subpixel.onnx`
 *    （两者 sha256 不同，权重也分别来自 `gsv-v4-pretrained/vocoder.pth` 与
 *    `gsv-v5-pretrained/vocoder.pth`）
 *  · **v4-dit 有 `dt` 输入，v5-dit 没有**（V5 Turbo 的步长被编进图里）
 */
class GsvEngine(
    private val context: android.content.Context,
    private val threads: Int = GsvSessions.defaultThreads(),
    private val backend: GsvSessions.Backend = GsvSessions.Backend.AUTO,
) : AutoCloseable {

    /** 模型版本。 */
    enum class Variant(
        val prefix: String,
        val label: String,
        /** CFM 步数。V5 Turbo 是蒸馏过的 4 步模型。 */
        val steps: Int,
        /** V5 Turbo 的噪声温度，V4 为 1.0。 */
        val noiseScale: Float,
        /** V5 dev 用 1.3，V5 Turbo 与 V4 用 0。 */
        val cfgRate: Float,
        val vocoder: String,
    ) {
        V4("v4", "V4", 4, 1.0f, 0f, "v4-vocoder-subpixel.onnx"),
        V5("v5", "V5 Turbo", 4, 0.875f, 0f, "v5-vocoder-subpixel.onnx"),
        ;

        companion object {
            fun of(name: String): Variant =
                entries.firstOrNull { it.name.equals(name, ignoreCase = true) } ?: V4
        }
    }

    /**
     * 参考音色。
     *
     * 参考音频是可选的：不提供时用内置的默认音色（一张预置的 3 秒音频 +
     * 对应文本，随 APK 分发）。GPT-SoVITS 是零样本克隆模型，没有参考音频
     * 也能出声，只是音色固定为内置那个。
     */
    data class Voice(
        /** 参考音频文件（3~10 秒）。null 表示用内置默认音色。 */
        val audio: File?,
        /** 参考音频对应的文本，必须与音频内容一致。 */
        val promptText: String,
    )

    data class Options(
        val variant: Variant = Variant.V4,
        val speed: Double = 1.0,
        /** 0 表示用版本默认值。 */
        val steps: Int = 0,
        val topK: Int = 5,
        val temperature: Float = 1.0f,
        val repetitionPenalty: Float = 1.35f,
        val seed: Long? = null,
        /**
         * DBCache 步级缓存加速。
         *
         * 只在 [steps]（或版本默认步数）≥ 16 时真正生效，见
         * [GsvAcoustic.Options.effectiveCacheFn]。
         */
        val cacheDit: Boolean = false,
    )

    data class Result(
        val audio: FloatArray,
        val sampleRate: Int,
        val tokens: Int,
        val frames: Int,
        val elapsedMs: Long,
    )

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var sessions: GsvSessions? = null
    private val g2p = GsvG2P(GsvLexicon.get(context))
    private val tokenizer = GsvTokenizer.fromAsset(context, "gsv/bert/tokenizer.json")

    private var loadedVariant: Variant? = null
    private var decoder: GsvSemanticDecoder? = null
    private var acoustic: GsvAcoustic? = null
    private var bertSession: OrtSession? = null
    private var hubertSession: OrtSession? = null
    private var random: Random = Random()

    /** 参考音频的 phoneme / 语义 token 缓存，键是路径 + 修改时间。 */
    private val promptCache = HashMap<String, LongArray>()

    // ---------------------------------------------------------------- 加载

    /**
     * 加载某个版本所需的图。
     *
     * 权重必须已经由 [GsvWeights] 构建到对应版本目录（见 [GsvStore]）。
     */
    fun load(variant: Variant) {
        if (loadedVariant == variant && decoder != null) return
        closeLoaded()

        // 每个版本一个独立工作目录，图与权重都在里面（公共文件是硬链接）
        GsvStore.prepare(context, variant)
        val dir = GsvStore.variantDir(context, variant)
        val s = GsvSessions(dir, threads, backend)
        sessions = s

        // GPT 三图共用 t2s_shared_fp32.bin
        val enc = s.make("enc_v2.onnx")
        val fs = s.make("fs_v2.onnx", arena = false)
        val st = s.make("st_v2.onnx", arena = false)
        decoder = GsvSemanticDecoder(env, enc, fs, st, random)

        // 声学四图共用 xxx_sovits_fp32.bin
        val refAudio = s.make("${variant.prefix}-reference-audio.onnx")
        val static = s.make("${variant.prefix}-static.onnx", arena = false)
        val condition = s.make("${variant.prefix}-condition.onnx", arena = false)
        val dit = s.make("${variant.prefix}-dit.onnx", arena = false)
        val vocoder = s.make(variant.vocoder)
        acoustic = GsvAcoustic(env, refAudio, static, condition, dit, vocoder, random)

        loadedVariant = variant
    }

    // ---------------------------------------------------------------- 合成

    fun synthesize(
        text: String,
        voice: Voice,
        options: Options = Options(),
        onProgress: ((String, Int) -> Unit)? = null,
    ): Result {
        val started = System.currentTimeMillis()
        load(options.variant)
        val v = options.variant
        options.seed?.let { random = Random(it) }

        onProgress?.invoke("文本分析", 3)
        val target = g2p.g2p(text)
        val (targetPhones, targetWord2Ph) = alignPhones(target)
        if (targetPhones.isEmpty()) throw IllegalArgumentException("文本没有可发音内容")

        onProgress?.invoke("读取参考音频", 8)
        // 参考音频可选：为空时用内置默认音色
        val audioFile = voice.audio ?: defaultVoiceFile(context)
        val (raw, sr) = GsvWav.read(audioFile)
        // 参考音频链固定 32kHz（reference-audio 图就是按 32k 训练的），
        // 48000 是**输出**采样率，两者不能混用。
        val audio32k = if (sr == REFERENCE_RATE) raw else GsvWav.resample(raw, sr, REFERENCE_RATE)
        val seconds = audio32k.size.toFloat() / REFERENCE_RATE
        if (seconds < 2.5f || seconds > 11f) {
            throw IllegalArgumentException("参考音频需在 3~10 秒，当前 ${"%.1f".format(seconds)} 秒")
        }

        val promptText = voice.promptText.ifBlank { DEFAULT_VOICE_TEXT }
        // key 必须带上 promptText：同一段音频配不同文本时，phones 变了，
        // prompts（VQ 结果依赖 phones 参与 encoder）也要重算。
        val promptKey = "${audioFile.absolutePath}:${audioFile.lastModified()}:${promptText.hashCode()}"
        val promptG2P = g2p.g2p(promptText)
        val (promptPhones, promptWord2Ph) = alignPhones(promptG2P)

        onProgress?.invoke("提取音色特征", 15)
        val sslRef = runHubert(audio32k, pad = true)
        val promptCodes = promptCache.getOrPut(promptKey) {
            // encoder 图内部的 VQ 层会顺手吐出参考语义 token，不需要单独跑一张图
            decodePromptCodes(sslRef, promptPhones)
        }
        sessions?.release(hubertSession)
        hubertSession = null

        onProgress?.invoke("分析参考文本", 25)
        val refBert = runBert(promptG2P.normalized, promptWord2Ph, promptPhones.size)
        sessions?.release(bertSession)
        bertSession = null

        onProgress?.invoke("分析目标文本", 32)
        val textBert = runBert(target.normalized, targetWord2Ph, targetPhones.size)

        onProgress?.invoke("生成语义", 40)
        val dec = decoder ?: error("解码器未加载")
        val decoded = dec.decode(
            refSeq = promptPhones,
            refLen = promptPhones.size,
            textSeq = targetPhones,
            textLen = targetPhones.size,
            refBert = refBert.first,
            textBert = textBert.first,
            sslContent = sslRef.first,
            sslShape = sslRef.second,
            sampling = GsvSemanticDecoder.Sampling(
                temperature = options.temperature,
                topK = options.topK,
                topP = 1.0f,
                repetitionPenalty = options.repetitionPenalty,
            ),
        )
        if (decoded.tokens.isEmpty()) {
            throw IllegalStateException("语义 token 为空，换一段参考音频或调低温度重试")
        }

        onProgress?.invoke("生成声学特征", 50)
        val ac = acoustic ?: error("声学模型未加载")
        val acOpts = GsvAcoustic.Options(
            steps = if (options.steps > 0) options.steps else v.steps,
            speed = options.speed,
            cfgRate = v.cfgRate,
            noiseScale = v.noiseScale,
            // V5 Turbo 官方按 640 帧一块跑；V4 不分块
            chunkFrames = if (v == Variant.V5) 640 else 0,
            cacheDit = options.cacheDit,
        )
        val reference = ac.prepareReference(audio32k, promptPhones, promptCodes, acOpts)
        val mel = ac.synthesizeMel(
            reference = reference,
            semantic = decoded.tokens,
            targetPhones = targetPhones,
            opts = acOpts,
        ) { step, total -> onProgress?.invoke("生成声学特征 $step/$total", 50 + step * 35 / total) }

        onProgress?.invoke("合成波形", 90)
        val frames = mel.size / 100
        val audio = ac.vocode(mel, frames)

        onProgress?.invoke("完成", 100)
        return Result(
            audio = audio,
            sampleRate = SAMPLE_RATE,
            tokens = decoded.tokens.size,
            frames = frames,
            elapsedMs = System.currentTimeMillis() - started,
        )
    }

    // ---------------------------------------------------------------- 内部

    /**
     * 从 encoder 输出里取参考语义 token。
     *
     * encoder 图内部的 VQ 层会对 `ssl_content` 做最近邻查表，`prompts` 输出就是
     * 参考音频的语义序列 —— 所以不需要单独跑一张 VQ 图。
     *
     * BERT 部分这里传零：`prompts` 只依赖 ssl 分支，`x` 才依赖 BERT，而我们只取
     * `prompts`。用零占位能省一次 RoBERTa 推理（约 1.5 秒）。
     */
    private fun decodePromptCodes(ssl: Pair<FloatArray, LongArray>, phones: LongArray): LongArray {
        val dec = decoder ?: error("解码器未加载")
        val placeholder = longArrayOf(GsvSymbols.idOf("UNK").coerceAtLeast(0).toLong())
        // refBert 必须是 [refLen, 1024]，只给 1 行会让 encoder 报形状不匹配。
        // 这里要的只是 prompts（图内 VQ 量化 ssl_proj 的产物），BERT 是无关输入，
        // 所以按 refLen 铺零即可 —— 不跑 RoBERTa 也省一次 600MB 模型的加载。
        val zeroRefBert = FloatArray(phones.size * 1024)
        val zeroTextBert = FloatArray(1024)
        return dec.decode(
            refSeq = phones,
            refLen = phones.size,
            textSeq = placeholder,
            textLen = 1,
            refBert = zeroRefBert,
            textBert = zeroTextBert,
            sslContent = ssl.first,
            sslShape = ssl.second,
            maxSteps = 1,
        ).prompts
    }

    private fun toIds(symbols: List<String>): LongArray {
        val out = ArrayList<Long>(symbols.size)
        for (s in symbols) {
            val id = GsvSymbols.idOf(s)
            if (id >= 0) out.add(id.toLong())
        }
        return out.toLongArray()
    }

    /**
     * 把 G2P 结果拆成「可用的 phoneme id」与「对齐后的 word2ph」。
     *
     * G2P 输出的 symbol 里可能混入音素表没有的项（罕见字、生僻韵母），这些
     * 必须丢弃 —— 但丢弃之后 word2ph 也要同步减，否则 BERT 特征的展开长度
     * 会和 phoneme 序列对不上，encoder 直接报 shape 不符。
     */
    private fun alignPhones(r: GsvG2P.Result): Pair<LongArray, IntArray> {
        val ids = ArrayList<Long>(r.symbols.size)
        val counts = IntArray(r.word2ph.size)
        var k = 0
        for (i in r.word2ph.indices) {
            var kept = 0
            for (j in 0 until r.word2ph[i]) {
                if (k >= r.symbols.size) break
                val id = GsvSymbols.idOf(r.symbols[k])
                k++
                if (id >= 0) {
                    ids.add(id.toLong())
                    kept++
                }
            }
            counts[i] = kept
        }
        return ids.toLongArray() to counts
    }

    /**
     * RoBERTa 特征。
     *
     * 这张图**自带 `repeats` 输入**，内部就把 token 级特征按 word2ph 展开成
     * phone 级并拼好了 `[total_phones, 1024]`，所以这边不用再做 repeat ——
     * 传入 `repeats` 就够了。输出是 **float16**，要转 float32。
     *
     * 早期版本按「图输出 token 级、本地 repeat」实现，喂了不存在的
     * `token_type_ids`，而且 `repeats` 缺失直接崩，是错的。
     */
    private fun runBert(text: String, word2Ph: IntArray, phoneCount: Int): Pair<FloatArray, LongArray> {
        val session = bertSession ?: requireSessions().make("roberta.onnx", fullOptimize = false).also { bertSession = it }
        val enc = tokenizer.encode(text)
        // 去掉首尾 [CLS]/[SEP] 后每个 token 对应的音素数就是 word2Ph
        val inner = enc.ids.size - 2
        if (inner <= 0) throw IllegalStateException("文本 tokenize 后为空")
        val reps = LongArray(inner) { i -> (word2Ph.getOrNull(i) ?: 0).toLong() }
        // 全 0 会让图输出 0 行，兜一个 1 防止下游除零
        if (reps.all { it == 0L }) reps[0] = 1

        val len = enc.ids.size
        val ids = LongArray(len) { enc.ids[it].toLong() }
        val mask = LongArray(len) { 1L }

        OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(ids), longArrayOf(1, len.toLong())).use { iT ->
            OnnxTensor.createTensor(env, java.nio.LongBuffer.wrap(mask), longArrayOf(1, len.toLong())).use { mT ->
                OnnxTensor.createTensor(
                    env, java.nio.LongBuffer.wrap(reps), longArrayOf(reps.size.toLong())
                ).use { rT ->
                    session.run(mapOf("input_ids" to iT, "attention_mask" to mT, "repeats" to rT)).use { r ->
                        val out = r.get(0) as OnnxTensor
                        val shape = out.info.shape
                        val data = GsvTensor.floats(out)
                        val rows = shape[0].toInt()
                        val dim = shape[1].toInt()
                        // 行数应与 phoneCount 相等；不等时按需截断/补齐，避免图与 G2P 口径不一致时崩掉
                        val fixed = if (rows == phoneCount) data else resizeRows(data, rows, dim, phoneCount)
                        return fixed to longArrayOf(phoneCount.toLong(), dim.toLong())
                    }
                }
            }
        }
    }

    /** 把 `[rows, dim]` 调整成 `[want, dim]`（多则截断，少则用末行补齐）。 */
    private fun resizeRows(data: FloatArray, rows: Int, dim: Int, want: Int): FloatArray {
        if (rows == want) return data
        val out = FloatArray(want * dim)
        val copy = minOf(rows, want)
        System.arraycopy(data, 0, out, 0, copy * dim)
        if (copy < want && rows > 0) {
            val last = (rows - 1) * dim
            for (r in copy until want) System.arraycopy(data, last, out, r * dim, dim)
        }
        return out
    }

    /** HuBERT 特征 `[1,768,T]`。 */
    private fun runHubert(audio32k: FloatArray, pad: Boolean): Pair<FloatArray, LongArray> {
        val session = hubertSession ?: requireSessions().make("hubert.onnx", fullOptimize = false).also { hubertSession = it }
        var audio16k = GsvWav.resample(audio32k, REFERENCE_RATE, 16000)
        if (pad) {
            // 官方在 16k 尾部补 0.3 秒静音，避免 HuBERT 把末帧截掉
            audio16k = audio16k.copyOf(audio16k.size + (16000 * 0.3f).toInt())
        }
        GsvTensor.f32(env, audio16k, longArrayOf(1, audio16k.size.toLong())).use { aT ->
            session.run(mapOf("input_values" to aT)).use { r ->
                val out = r.get(0) as OnnxTensor
                return GsvTensor.floats(out) to out.info.shape
            }
        }
    }


    /**
     * 把 token 级 BERT 特征按 word2ph 展开到 phone 级。
     *
     * 上游是 `res[i].repeat(word2ph[i], 1)` 然后 `.T`，但 ONNX encoder 图的
     * `ref_bert` / `text_bert` 输入声明是 `[N, 1024]`（图内部自己 Transpose），
     * 所以这里**不做转置**，直接输出行优先的 `[N, 1024]`。
     *
     * @param word2Ph 每个字符对应的 phoneme 个数（已与过滤后的 id 对齐）
     */
    private fun expandBert(
        data: FloatArray,
        shape: LongArray,
        word2Ph: IntArray,
        phoneCount: Int,
    ): Pair<FloatArray, LongArray> {
        val dim = shape.last().toInt()
        val rows = if (shape.size >= 2) shape[shape.size - 2].toInt() else data.size / dim
        // 去掉首尾 [CLS] / [SEP]
        val trim = rows == word2Ph.size + 2
        val start = if (trim) 1 else 0
        val usable = if (trim) rows - 2 else rows

        val out = FloatArray(phoneCount * dim)
        var w = 0
        for (i in word2Ph.indices) {
            val src = (start + i).coerceIn(0, (rows - 1).coerceAtLeast(0))
            for (r in 0 until word2Ph[i]) {
                if (w >= phoneCount) break
                System.arraycopy(data, src * dim, out, w * dim, dim)
                w++
            }
        }
        // 行数不够时（BERT token 数少于字符数）用最后一行补齐，避免后面越界读
        val last = ((start + usable - 1).coerceAtLeast(0)).coerceAtMost(rows - 1)
        while (w < phoneCount) {
            System.arraycopy(data, last * dim, out, w * dim, dim)
            w++
        }
        return out to longArrayOf(phoneCount.toLong(), dim.toLong())
    }

    private fun requireSessions(): GsvSessions =
        sessions ?: throw IllegalStateException("引擎未加载，先调 load()")

    private fun closeLoaded() {
        decoder = null
        acoustic = null
        runCatching { bertSession?.close() }
        runCatching { hubertSession?.close() }
        bertSession = null
        hubertSession = null
        sessions?.close()
        sessions = null
    }

    override fun close() {
        closeLoaded()
        promptCache.clear()
    }

    /** 内置默认音色（无参考音频时使用）。 */
    private fun defaultVoiceFile(context: android.content.Context): File {
        val f = File(GsvStore.commonDir(context), "default_voice.wav")
        if (!f.isFile || f.length() < 1024) {
            f.parentFile?.mkdirs()
            context.assets.open("gsv/voice/default_voice.wav").use { input ->
                f.outputStream().use { input.copyTo(it, 64 * 1024) }
            }
        }
        return f
    }

    companion object {
        /** 输出采样率（vocoder 出来就是 48k）。 */
        const val SAMPLE_RATE = 48000

        /** 内置默认音色对应的文本。 */
        const val DEFAULT_VOICE_TEXT = "今天天气不错，我们出去走走吧。"

        /** 参考音频链采样率，reference-audio 图按 32k 训练。 */
        const val REFERENCE_RATE = 32000
    }
}
