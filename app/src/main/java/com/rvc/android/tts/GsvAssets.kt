package com.rvc.android.tts

import android.content.Context
import com.rvc.android.env.EnvPaths
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.RandomAccessFile
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * GPT-SoVITS 资源下载与权重构建调度。
 *
 * ## 需要下载什么
 *
 * | 文件 | 大小 | 说明 |
 * |---|---|---|
 * | `s1v3.ckpt` | 148 MB | GPT 语义模型（V4/V5 共用） |
 * | `s2Gv4.pth` | 733 MB | V4 声学模型 |
 * | `s2Gv5turbo.pth` | 731 MB | V5 声学模型 |
 * | `gsv-v4-pretrained/vocoder.pth` | 55 MB | V4 vocoder |
 * | `gsv-v5-pretrained/vocoder.pth` | 55 MB | V5 vocoder |
 * | `chinese-hubert-base/` 整个目录 | 180 MB | HuBERT（音色特征） |
 * | `roberta-wwm-ext-large-onnx/model.onnx` | 571 MB | 中文 BERT |
 *
 * 加起来约 2.4GB。**不能塞进 APK**，只能首次使用时下载。
 *
 * ## 下载后要做什么
 *
 * `.ckpt` / `.pth` 是 PyTorch 存档，ONNX 图要的是按 manifest 顺序摊平的
 * `xxx_fp32.bin`。转换在 [GsvWeights.build] 里做，纯 Kotlin 读写，不依赖 Python。
 *
 * ## 断点续做
 *
 * 三级别：
 *  · 下载层：`.part` + `Range` 续传
 *  · 转换层：每个 bin 独立完成，尺寸对就跳过
 *  · 完成后删掉原始 `.ckpt`/`.pth`，省 2.4GB
 */
object GsvAssets {

    /** 官方权重的下载源。顺序即优先级。 */
    private const val HF = "https://hf-mirror.com/lj1995/GPT-SoVITS/resolve"
    private const val HF_OFFICIAL = "https://huggingface.co/lj1995/GPT-SoVITS/resolve"
    private const val MODELSCOPE = "https://www.modelscope.cn/models/AI-ModelScope/GPT-SoVITS/resolve/master"
    /** 国内镜像（无需梯子）。 */
    private const val HF_MIRROR_NET = "https://hf-mirror.net/lj1995/GPT-SoVITS/resolve"
    private const val GENIE_MIRROR_NET = "https://hf-mirror.net/High-Logic/Genie/resolve"
    private const val GENIE_HF = "https://hf-mirror.com/High-Logic/Genie/resolve"
    private const val GENIE_HF_OFFICIAL = "https://huggingface.co/High-Logic/Genie/resolve"

    private const val REV = "8f8857563c040d542de108a2c18b0425abd6c9c5"
    private const val GENIE_REV = "52b17272e0b7032415e85ad37b551db2386b1810"

    /** 全部源跑一轮算一轮，最多这么多轮。 */
    private const val MAX_ROUNDS = 6

    /** 单个源内部最多续传这么多次，仍无进展就换源。 */
    private const val MAX_ATTEMPTS_PER_SOURCE = 8

    /** 一个待下载文件。 */
    data class Spec(
        val id: String,
        val name: String,
        val bytes: Long,
        val urls: List<String>,
    )

    val GPT = Spec(
        id = "gpt",
        name = "s1v3.ckpt",
        bytes = 155_284_856,
        urls = listOf(
            "$HF/$REV/s1v3.ckpt",
            "$HF_MIRROR_NET/$REV/s1v3.ckpt",
            "$MODELSCOPE/s1v3.ckpt",
            "$HF_OFFICIAL/$REV/s1v3.ckpt",
        ),
    )

    fun sovits(variant: GsvEngine.Variant): Spec = when (variant) {
        GsvEngine.Variant.V4 -> Spec(
            id = "sovits_v4",
            name = "s2Gv4.pth",
            bytes = 769_025_545,
            urls = listOf(
                "$HF/$REV/gsv-v4-pretrained/s2Gv4.pth",
                "$HF_MIRROR_NET/$REV/gsv-v4-pretrained/s2Gv4.pth",
                "$MODELSCOPE/gsv-v4-pretrained/s2Gv4.pth",
                "$HF_OFFICIAL/$REV/gsv-v4-pretrained/s2Gv4.pth",
            ),
        )
        GsvEngine.Variant.V5 -> Spec(
            id = "sovits_v5",
            name = "s2Gv5turbo.pth",
            bytes = 766_406_144,
            urls = listOf(
                "$HF/$REV/gsv-v5-pretrained/s2Gv5turbo.pth",
                "$HF_MIRROR_NET/$REV/gsv-v5-pretrained/s2Gv5turbo.pth",
                "$MODELSCOPE/gsv-v5-pretrained/s2Gv5turbo.pth",
                "$HF_OFFICIAL/$REV/gsv-v5-pretrained/s2Gv5turbo.pth",
            ),
        )
    }

    fun vocoder(variant: GsvEngine.Variant): Spec = when (variant) {
        GsvEngine.Variant.V4 -> Spec(
            id = "vocoder_v4",
            name = "v4_vocoder.pth",
            bytes = 57_781_109,
            urls = listOf(
                "$HF/$REV/gsv-v4-pretrained/vocoder.pth",
                "$HF_MIRROR_NET/$REV/gsv-v4-pretrained/vocoder.pth",
                "$MODELSCOPE/gsv-v4-pretrained/vocoder.pth",
                "$HF_OFFICIAL/$REV/gsv-v4-pretrained/vocoder.pth",
            ),
        )
        GsvEngine.Variant.V5 -> Spec(
            id = "vocoder_v5",
            name = "v5_vocoder.pth",
            bytes = 57_761_163,
            urls = listOf(
                "$HF/$REV/gsv-v5-pretrained/vocoder.pth",
                "$HF_MIRROR_NET/$REV/gsv-v5-pretrained/vocoder.pth",
                "$MODELSCOPE/gsv-v5-pretrained/vocoder.pth",
                "$HF_OFFICIAL/$REV/gsv-v5-pretrained/vocoder.pth",
            ),
        )
    }

    val HUBERT = Spec(
        id = "hubert",
        name = "hubert.onnx",
        bytes = 237_741,
        urls = listOf(
            "$GENIE_HF/$GENIE_REV/GenieData/chinese-hubert-base/chinese-hubert-base.onnx",
            "$GENIE_MIRROR_NET/$GENIE_REV/GenieData/chinese-hubert-base/chinese-hubert-base.onnx",
            "$GENIE_HF_OFFICIAL/$GENIE_REV/GenieData/chinese-hubert-base/chinese-hubert-base.onnx",
        ),
    )

    val HUBERT_WEIGHTS = Spec(
        id = "hubert_w",
        name = "hubert_weights_fp16.bin",
        bytes = 188_741_632,
        urls = listOf(
            "$GENIE_HF/$GENIE_REV/GenieData/chinese-hubert-base/chinese-hubert-base_weights_fp16.bin",
            "$GENIE_MIRROR_NET/$GENIE_REV/GenieData/chinese-hubert-base/chinese-hubert-base_weights_fp16.bin",
            "$GENIE_HF_OFFICIAL/$GENIE_REV/GenieData/chinese-hubert-base/chinese-hubert-base_weights_fp16.bin",
        ),
    )

    val ROBERTA = Spec(
        id = "roberta",
        name = "roberta.onnx",
        bytes = 598_977_160,
        urls = listOf(
            "$GENIE_HF/$GENIE_REV/GenieData(Optional)/RoBERTa/RoBERTa.onnx",
            "$GENIE_MIRROR_NET/$GENIE_REV/GenieData(Optional)/RoBERTa/RoBERTa.onnx",
            "$GENIE_HF_OFFICIAL/$GENIE_REV/GenieData(Optional)/RoBERTa/RoBERTa.onnx",
        ),
    )

    /** 某版本需要的全部下载项。 */
    fun specsFor(variant: GsvEngine.Variant): List<Spec> =
        listOf(GPT, sovits(variant), vocoder(variant), HUBERT, HUBERT_WEIGHTS, ROBERTA)

    /** 源不支持 Range（对续传请求回 200），续传无意义，必须换源。 */
    private class RangeUnsupported(val url: String) : Exception("range unsupported: $url")

    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        // 镜像对大文件常有限速，60s 无数据就断会把慢速源直接判死；
        // 放宽到 120s，真正的断流仍会由 SocketTimeoutException 捕获。
        .readTimeout(120, TimeUnit.SECONDS)
        .writeTimeout(120, TimeUnit.SECONDS)
        .retryOnConnectionFailure(true)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()

    /** 读一个 asset 的全部字节（不存在返回 null）。 */
    fun assetBytes(context: Context, path: String): ByteArray? = runCatching {
        context.assets.open(path).use { it.readBytes() }
    }.getOrNull()

    fun cacheDir(context: Context): File =
        File(EnvPaths.root(context), "gsv-download").apply { mkdirs() }

    // ---------------------------------------------------------------- 下载

    /**
     * 下载单个文件，支持断点续传。
     *
     * @return 是否成功
     */
    fun download(
        context: Context,
        spec: Spec,
        progress: ((Long, Long) -> Unit)? = null,
        cancelled: () -> Boolean = { false },
    ): Boolean {
        val dest = File(cacheDir(context), spec.name)
        if (dest.isFile && dest.length() == spec.bytes) {
            LogStore.optional.append("[gsv] ${spec.name} 已存在（${mb(spec.bytes)}），跳过")
            return true
        }
        val part = File(dest.parentFile, spec.name + ".part")

        // 轮转所有源，直到拿满为止。
        //
        // 之前每个源只试一次、且「写不满就删档」—— 网络抖一下 730MB 白下。
        // 现在：单源内部先重试几次（接着 .part 续传），一轮跑完还没齐就换源再
        // 来一轮，最多 MAX_ROUNDS 轮。只有服务器明确说长度不对才丢档。
        var round = 0
        while (round < MAX_ROUNDS) {
            if (cancelled()) return false
            round++
            for (url in spec.urls) {
                if (cancelled()) return false
                var attempt = 0
                while (attempt < MAX_ATTEMPTS_PER_SOURCE) {
                    if (cancelled()) return false
                    attempt++
                    val before = if (part.isFile) part.length() else 0L
                    var rangeUnsupported = false
                    val ok = runCatching {
                        downloadOne(url, part, spec.bytes, progress, cancelled)
                    }.onFailure { t ->
                        if (t is RangeUnsupported) {
                            rangeUnsupported = true
                        } else {
                            LogStore.optional.append("[gsv] 下载失败 $url：${t.message}")
                            RvcLog.w("gsv: 下载失败 $url：${t.message}")
                        }
                    }.getOrDefault(false)
                    if (rangeUnsupported) break   // 换源，不消耗重试次数

                    if (ok) {
                        if (!part.renameTo(dest)) {
                            part.copyTo(dest, overwrite = true)
                            part.delete()
                        }
                        LogStore.optional.append(
                            "[gsv] 下载完成 ${spec.name}（${mb(dest.length())}）"
                        )
                        return true
                    }
                    if (cancelled()) return false

                    val now = if (part.isFile) part.length() else 0L
                    // 一点进展都没有就别在同一源上耗了，换下一个
                    if (now <= before) break
                    LogStore.optional.append(
                        "[gsv] ${spec.name} 中断于 ${mb(now)} / ${mb(spec.bytes)}，续传重试"
                    )
                }
                if (part.isFile && part.length() == spec.bytes) {
                    if (!part.renameTo(dest)) {
                        part.copyTo(dest, overwrite = true)
                        part.delete()
                    }
                    LogStore.optional.append("[gsv] 下载完成 ${spec.name}（${mb(dest.length())}）")
                    return true
                }
            }
            if (cancelled()) return false
            if (round < MAX_ROUNDS) {
                LogStore.optional.append("[gsv] ${spec.name} 第 $round 轮未完成，重试")
                runCatching { Thread.sleep(1500L * round) }
            }
        }
        val left = if (part.isFile) part.length() else 0L
        LogStore.optional.append(
            "[gsv] ${spec.name} 下载未完成（${mb(left)} / ${mb(spec.bytes)}），已保留进度，下次继续"
        )
        return false
    }

    /**
     * 单次下载尝试。
     *
     * 返回值语义：
     *  · `true`  —— 文件已完整
     *  · `false` —— 没下完，但**可以续传**（`.part` 保留）
     *  · 抛 [RangeUnsupported] —— 该源对 `Range` 请求回 200，续传无意义
     *
     * 最后一种情况是「下到 6MB 就停」的真正原因：镜像走 CDN 时首个请求拿
     * 200 全量流，中途被掐断；重试带 `Range` 又回 200，代码把 `.part` 清空
     * 重写，于是永远在同一段 6MB 上循环。必须直接换源。
     */
    private fun downloadOne(
        url: String,
        part: File,
        expected: Long,
        progress: ((Long, Long) -> Unit)?,
        cancelled: () -> Boolean,
    ): Boolean {
        var have = if (part.isFile) part.length() else 0L
        if (have == expected) return true
        if (have > expected) {
            // 残留比目标还大，说明上一次写坏了，重来
            part.delete()
            have = 0
        }

        val builder = Request.Builder().url(url).header("User-Agent", "Infinite-RVC/1.0")
        if (have > 0) builder.header("Range", "bytes=$have-")
        val request = builder.build()

        client.newCall(request).execute().use { resp ->
            if (resp.code == 416) {
                // 服务器认为已经完整
                return part.length() == expected
            }
            if (!resp.isSuccessful) {
                LogStore.optional.append("[gsv] HTTP ${resp.code}：$url")
                return false
            }
            val body = resp.body ?: return false
            // 只有明确的 206 才能续写。服务器对 Range 请求返回 200 意味着它不支持
            // 断点续传 —— 这时**不能**清空重写继续下：镜像会再次在同一个位置断流，
            // 于是永远停在第一次拿到的字节数上（用户看到的「6MB 后就不动了」）。
            // 直接抛出去让上层换源。
            if (have > 0 && resp.code != 206) {
                LogStore.optional.append(
                    "[gsv] 源不支持断点续传（Range 返回 ${resp.code}）：$url，换下一个源"
                )
                throw RangeUnsupported(url)
            }
            val append = resp.code == 206 && have > 0
            if (!append) have = 0
            val declared = body.contentLength()
            if (declared > 0 && !append && declared != expected) {
                LogStore.optional.append(
                    "[gsv] 长度不符：$url 声明 $declared，期望 $expected，跳过该源"
                )
                return false
            }
            var written = have
            var lastReport = 0L
            RandomAccessFile(part, "rw").use { raf ->
                if (append) raf.seek(have) else raf.setLength(0)
                body.byteStream().use { input ->
                    val buf = ByteArray(256 * 1024)
                    while (true) {
                        if (cancelled()) return false
                        val n = input.read(buf)
                        if (n <= 0) break
                        raf.write(buf, 0, n)
                        written += n
                        if (written - lastReport >= 4L * 1024 * 1024) {
                            lastReport = written
                            progress?.invoke(written, expected)
                        }
                    }
                }
            }
            progress?.invoke(written, expected)
            if (written != expected) {
                // 只是没下完（网络断了 / 被取消），保留 .part 让下次续传。
                // 只有写多了才说明数据脏了，必须丢掉重来。
                if (written > expected) {
                    LogStore.optional.append("[gsv] 写入 ${written} 字节超过期望 $expected，丢弃")
                    part.delete()
                } else {
                    LogStore.optional.append("[gsv] 本轮只拿到 ${mb(written)}，保留续传")
                }
                return false
            }
            return true
        }
    }

    // ---------------------------------------------------------------- 构建

    /**
     * 把下载好的官方权重转成 ONNX 图要的 bin。
     *
     * 结果写进对应版本目录，公共部分（t2s 两文件）写进 common 后硬链接过去。
     */
    fun buildWeights(
        context: Context,
        variant: GsvEngine.Variant,
        progress: ((String, Long, Long) -> Unit)? = null,
        cancelled: () -> Boolean = { false },
    ): Boolean {
        val dir = GsvStore.variantDir(context, variant)
        GsvStore.prepare(context, variant)
        val manifest = GsvWeights.readManifest(context, variant)

        val ckptDir = cacheDir(context)
        val gpt = File(ckptDir, GPT.name)
        val sovits = File(ckptDir, sovits(variant).name)
        if (!gpt.isFile || !sovits.isFile) {
            LogStore.optional.append("[gsv] 缺少原始权重，无法构建")
            return false
        }

        // 只有 t2s_shared 是纯 gpt 张量、可两版本共用；
        // t2s_encoder 里混了 sovits 的 ssl_proj/quantizer，必须按版本各建一份。
        val sharedGroups = manifest.groups.filter { it.file == "t2s_shared_fp16.bin" }
        val ownGroups = manifest.groups.filterNot { it.file == "t2s_shared_fp16.bin" }

        if (sharedGroups.isNotEmpty()) {
            val common = GsvStore.commonDir(context)
            val sharedManifest = GsvWeights.Manifest(manifest.architecture, sharedGroups)
            if (!GsvWeights.isComplete(common, sharedManifest)) {
                LogStore.optional.append("[gsv] 构建公共权重（t2s）")
                val ok = GsvWeights.build(common, gpt, sovits, sharedManifest, wrap(progress), cancelled)
                if (!ok) return false
            }
            GsvStore.afterWeightsBuilt(context, variant)
        }

        if (ownGroups.isNotEmpty()) {
            val ownManifest = GsvWeights.Manifest(manifest.architecture, ownGroups)
            if (!GsvWeights.isComplete(dir, ownManifest)) {
                LogStore.optional.append("[gsv] 构建 ${variant.label} 声学权重")
                val ok = GsvWeights.build(dir, gpt, sovits, ownManifest, wrap(progress), cancelled)
                if (!ok) return false
            }
        }

        // 前端图（HuBERT / RoBERTa）放到 common，供两个版本硬链接
        if (!installFrontendGraphs(context)) return false

        // vocoder 单独一套（图与 json 已在 assets，权重从 pth 转）
        val vocOk = buildVocoder(context, variant, progress, cancelled)
        if (!vocOk) return false

        // HuBERT / RoBERTa：图已下载，权重 fp16 → fp32 展开
        val hubertOk = expandHubert(context)
        if (!hubertOk) return false

        return true
    }

    /** 把下载好的 hubert.onnx / roberta.onnx 放进 common 目录。 */
    private fun installFrontendGraphs(context: Context): Boolean {
        val common = GsvStore.commonDir(context)
        val downloads = cacheDir(context)
        var ok = true
        for ((src, dstName) in listOf(HUBERT.name to "hubert.onnx", ROBERTA.name to "roberta.onnx")) {
            val from = File(downloads, src)
            val to = File(common, dstName)
            if (to.isFile && to.length() > 0) continue
            if (!from.isFile) {
                LogStore.optional.append("[gsv] 缺少 $src，无法安装 $dstName")
                ok = false
                continue
            }
            runCatching { from.copyTo(to, overwrite = true) }
                .onFailure {
                    LogStore.optional.append("[gsv] 复制 $dstName 失败：${it.message}")
                    ok = false
                }
        }
        return ok
    }

    /**
     * vocoder 权重。
     *
     * 与 sovits 不同，vocoder 的清单是单独一份 `xxx-vocoder.json`，且权重文件
     * 来自 `gsv-v{4,5}-pretrained/vocoder.pth`。
     */
    private fun buildVocoder(
        context: Context,
        variant: GsvEngine.Variant,
        progress: ((String, Long, Long) -> Unit)?,
        cancelled: () -> Boolean,
    ): Boolean {
        val dir = GsvStore.variantDir(context, variant)
        val jsonName = if (variant == GsvEngine.Variant.V5) "v5-vocoder.json" else "v4-vocoder.json"
        val jsonFile = File(dir, jsonName)
        if (!jsonFile.isFile) {
            // 从 assets 补
            runCatching {
                context.assets.open("gsv/graphs/${variant.name.lowercase()}/$jsonName").use { input ->
                    jsonFile.outputStream().use { input.copyTo(it) }
                }
            }
        }
        if (!jsonFile.isFile) {
            LogStore.optional.append("[gsv] 缺少 $jsonName，跳过 vocoder 构建")
            return false
        }

        val dest = File(dir, GsvStore.vocoderWeight(variant))
        val spec = parseVocoderSpec(jsonFile.readText(), GsvStore.vocoderWeight(variant))
        val expected = spec.tensors.sumOf { it.elements } * 4
        if (dest.isFile && dest.length() == expected) {
            LogStore.optional.append("[gsv] vocoder 权重已存在，跳过")
            return true
        }

        val pth = File(cacheDir(context), vocoder(variant).name)
        if (!pth.isFile) {
            LogStore.optional.append("[gsv] 缺少 ${pth.name}")
            return false
        }

        LogStore.optional.append("[gsv] 构建 vocoder 权重（${expected / 1048576} MB）")
        val manifest = GsvWeights.Manifest(
            architecture = variant.name.lowercase(),
            groups = listOf(GsvWeights.Group(dest.name, "fp32", spec.tensors)),
        )
        return GsvWeights.build(dir, pth, pth, manifest, wrap(progress), cancelled)
    }

    /** vocoder 的 json 结构简单，单独解析（与 manifest 字段名不同）。 */
    private fun parseVocoderSpec(json: String, file: String): GsvWeights.Group {
        val root = org.json.JSONObject(json)
        val arr = root.getJSONArray("tensors")
        val list = ArrayList<GsvWeights.TensorSpec>(arr.length())
        for (i in 0 until arr.length()) {
            val t = arr.getJSONObject(i)
            val sh = t.getJSONArray("shape")
            list.add(
                GsvWeights.TensorSpec(
                    checkpoint = t.optString("checkpoint", "vocoder"),
                    key = t.getString("key"),
                    shape = LongArray(sh.length()) { sh.getLong(it) },
                    elements = t.getLong("elements"),
                )
            )
        }
        return GsvWeights.Group(file, "fp32", list)
    }

    /**
     * HuBERT 权重 fp16 → fp32。
     *
     * 官方只提供 `chinese-hubert-base_weights_fp16.bin`（188MB），但图里声明的
     * 是 fp32 字节空间（377MB）。不展开会报：
     * `External data path does not exist: ".../chinese-hubert-base_weights.bin"`
     */
    private fun expandHubert(context: Context): Boolean {
        // 图里写死引用 chinese-hubert-base_weights.bin，名字必须一致。
        // 放在 common：两个版本共用同一份 377MB。
        val dir = GsvStore.commonDir(context)
        val out = File(dir, "chinese-hubert-base_weights.bin")
        val src = File(cacheDir(context), HUBERT_WEIGHTS.name)
        if (!src.isFile) {
            LogStore.optional.append("[gsv] 缺少 HuBERT 权重")
            return false
        }
        val expected = src.length() * 2
        if (out.isFile && out.length() == expected) {
            GsvStore.afterWeightsBuilt(context, GsvEngine.Variant.V4)
            GsvStore.afterWeightsBuilt(context, GsvEngine.Variant.V5)
            return true
        }

        LogStore.optional.append("[gsv] 展开 HuBERT 权重 fp16 → fp32（${expected / 1048576} MB）")
        val tmp = File(dir, "chinese-hubert-base_weights.bin.tmp")
        runCatching {
            RandomAccessFile(tmp, "rw").use { raf ->
                raf.setLength(0)
                src.inputStream().buffered(1 shl 16).use { input ->
                    val buf = ByteArray(1 shl 16)
                    val outBuf = ByteArray(1 shl 17)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        val pairs = n / 2
                        for (i in 0 until pairs) {
                            val lo = buf[i * 2].toInt() and 0xFF
                            val hi = buf[i * 2 + 1].toInt() and 0xFF
                            val bits = lo or (hi shl 8)
                            val f = GsvTorchCheckpoint.halfToFloat(bits).toRawBits()
                            outBuf[i * 4] = (f and 0xFF).toByte()
                            outBuf[i * 4 + 1] = ((f ushr 8) and 0xFF).toByte()
                            outBuf[i * 4 + 2] = ((f ushr 16) and 0xFF).toByte()
                            outBuf[i * 4 + 3] = ((f ushr 24) and 0xFF).toByte()
                        }
                        raf.write(outBuf, 0, pairs * 4)
                    }
                }
            }
            if (!tmp.renameTo(out)) {
                tmp.copyTo(out, overwrite = true)
                tmp.delete()
            }
        }.onFailure {
            LogStore.optional.append("[gsv] HuBERT 权重展开失败：${it.message}")
            return false
        }

        GsvStore.afterWeightsBuilt(context, GsvEngine.Variant.V4)
        GsvStore.afterWeightsBuilt(context, GsvEngine.Variant.V5)
        return true
    }

    // ---------------------------------------------------------------- 编排

    /**
     * 一键准备某个版本：下载 → 构建 → 清理。
     *
     * @return 是否全部成功
     */
    fun prepare(
        context: Context,
        variant: GsvEngine.Variant,
        onStage: ((String, Int) -> Unit)? = null,
        onDetail: ((String) -> Unit)? = null,
        cancelled: () -> Boolean = { false },
    ): Boolean {
        val specs = specsFor(variant)
        val total = specs.sumOf { it.bytes }

        // 1) 下载
        var done = 0L
        for ((i, spec) in specs.withIndex()) {
            if (cancelled()) return false
            val base = done
            onStage?.invoke("下载 ${spec.name}", 2 + (i * 55 / specs.size))
            val ok = download(
                context = context,
                spec = spec,
                progress = { got, _ ->
                    val pct = ((base + got) * 100 / total).toInt().coerceIn(0, 100)
                    onDetail?.invoke("${spec.name}：${mb(got)} / ${mb(spec.bytes)}（总 $pct%）")
                },
                cancelled = cancelled,
            )
            if (!ok) return false
            done += spec.bytes
        }

        // 2) 构建
        onStage?.invoke("转换权重", 60)
        val built = buildWeights(context, variant, { stage, d, t ->
            val pct = 60 + if (t > 0) (d * 35 / t).toInt() else 0
            onStage?.invoke(stage, pct.coerceIn(60, 95))
        }, cancelled)
        if (!built) return false

        // 3) 清理原始 ckpt/pth（每个几百 MB，留着纯占地方）
        onStage?.invoke("清理临时文件", 97)
        cleanup(context, variant)

        onStage?.invoke("完成", 100)
        return GsvStore.isReady(context, variant)
    }

    /** 删掉该版本用完的原始 PyTorch 权重。 */
    fun cleanup(context: Context, variant: GsvEngine.Variant) {
        val dir = cacheDir(context)
        for (spec in listOf(sovits(variant), vocoder(variant))) {
            File(dir, spec.name).delete()
            File(dir, spec.name + ".part").delete()
        }
        // GPT 与 HuBERT/RoBERTa 两个版本共用，等两个都好了再删
        val othersReady = GsvEngine.Variant.entries
            .filter { it != variant }
            .all { GsvStore.isReady(context, it) }
        if (othersReady) {
            File(dir, GPT.name).delete()
            File(dir, GPT.name + ".part").delete()
            File(dir, HUBERT_WEIGHTS.name).delete()
            File(dir, HUBERT_WEIGHTS.name + ".part").delete()
        }
    }

    private fun wrap(p: ((String, Long, Long) -> Unit)?): GsvWeights.Progress? =
        if (p == null) null else GsvWeights.Progress { stage, done, total -> p(stage, done, total) }

    private fun mb(v: Long): String = when {
        v >= 1024L * 1024 * 1024 -> "%.2f GB".format(v / 1024.0 / 1024 / 1024)
        else -> "%.0f MB".format(v / 1024.0 / 1024)
    }
}
