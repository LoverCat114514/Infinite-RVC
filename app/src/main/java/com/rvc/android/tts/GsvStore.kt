package com.rvc.android.tts

import android.content.Context
import com.rvc.android.env.EnvPaths
import com.rvc.android.log.RvcLog
import java.io.File

/**
 * GPT-SoVITS 资源目录管理。
 *
 * ## 为什么按版本分目录
 *
 * 图和权重是分离布局，`.onnx` 里用**相对路径**引用同目录的 `xxx.bin`：
 *
 * ```
 * v4-dit.onnx  ──external_data──►  v4_sovits_fp32.bin
 * v5-dit.onnx  ──external_data──►  v5_sovits_fp16.bin
 * ```
 *
 * 如果把 V4 / V5 混在一个目录里，两边各自 1.5GB 的权重会堆在一起，
 * 卸载一个版本时也分不清哪些文件该删。所以按版本分：
 *
 * ```
 * <root>/gsv/
 *   common/   t2s 三图 + 它们的权重（V4/V5 完全共用）
 *   v4/       v4 四图 + v4 权重 + v4 vocoder
 *   v5/       v5 四图 + v5 权重 + v5 vocoder
 * ```
 *
 * ## 公共文件怎么进版本目录
 *
 * ONNX 的 external_data 只认**同目录**相对路径，所以 `v4/` 里必须有
 * `t2s_shared_fp32.bin`。但这两个文件有 318MB，复制两份太浪费 ——
 * 用**硬链接**（同一文件系统内零开销），失败时退回复制。
 */
object GsvStore {

    private const val ROOT = "gsv"

    /** 三个 t2s 图与它们引用的权重文件名。 */
    private val SHARED_GRAPHS = listOf("enc_v2.onnx", "fs_v2.onnx", "st_v2.onnx")
    /**
     * 真正可共用的权重：只有 `t2s_shared_fp32.bin`（291 个 gpt 张量，306MB）。
     *
     * `t2s_encoder_fp32.bin` **不能共用** —— 它的 7 个张量里混了 sovits 的
     * `ssl_proj.*` 与 `quantizer.vq.layers.0._codebook.embed`，这些来自各版本
     * 自己的 `s2Gv*.pth`。共用会让其中一个版本用错音色编码器。
     */
    private val SHARED_WEIGHTS = listOf("t2s_shared_fp32.bin")

    /** 每版本独占、但要放在版本目录里的 encoder 权重。 */
    private val ENCODER_WEIGHT = "t2s_encoder_fp32.bin"

    /**
     * 文本/音频前端图与权重，两个版本共用。
     *
     * `hubert.onnx` 内部用 `external_data.location = "chinese-hubert-base_weights.bin"`
     * 引用权重 —— 名字写死在图里，改不了，所以文件名必须严格对齐。
     */
    private val FRONTEND_GRAPHS = listOf("hubert.onnx", "roberta.onnx")
    private val FRONTEND_WEIGHTS = listOf("chinese-hubert-base_weights.bin")

    /** 每个版本自己的图。 */
    private fun variantGraphs(v: GsvEngine.Variant): List<String> = listOf(
        "${v.prefix}-reference-audio.onnx",
        "${v.prefix}-static.onnx",
        "${v.prefix}-condition.onnx",
        "${v.prefix}-dit.onnx",
        v.vocoder,
    )

    fun root(context: Context): File = File(EnvPaths.root(context), ROOT).apply { mkdirs() }

    fun commonDir(context: Context): File = File(root(context), "common").apply { mkdirs() }

    /** 版本工作目录：图、权重、vocoder 全在这里，可直接交给 ONNX Runtime。 */
    fun variantDir(context: Context, v: GsvEngine.Variant): File =
        File(root(context), v.name.lowercase()).apply { mkdirs() }

    /** 某版本独占的权重文件名（sovits 主体）。 */
    fun sovitsWeight(v: GsvEngine.Variant): String =
        if (v == GsvEngine.Variant.V5) "v5_sovits_fp32.bin" else "v4_sovits_fp32.bin"

    /** 某版本 vocoder 的权重文件名。 */
    fun vocoderWeight(v: GsvEngine.Variant): String =
        if (v == GsvEngine.Variant.V5) "v5_vocoder_fp32.bin" else "v4_vocoder_fp32.bin"

    /**
     * 把 assets 里的图释放到工作目录，并把公共文件链接进版本目录。
     *
     * 幂等：已存在且尺寸一致就跳过，避免每次启动都重写 5MB。
     */
    fun prepare(context: Context, v: GsvEngine.Variant) {
        val common = commonDir(context)
        val target = variantDir(context, v)

        for (name in SHARED_GRAPHS) {
            copyAssetIfNeeded(context, "gsv/graphs/common/$name", File(common, name))
        }
        for (name in variantGraphs(v)) {
            copyAssetIfNeeded(context, "gsv/graphs/${v.name.lowercase()}/$name", File(target, name))
        }
        // manifest 也带上，构建权重时要用
        copyAssetIfNeeded(
            context,
            "gsv/graphs/${v.name.lowercase()}/manifest.json",
            File(target, "manifest.json"),
        )

        // 公共图与公共权重链接进版本目录
        for (name in SHARED_GRAPHS + SHARED_WEIGHTS) {
            val src = File(common, name)
            if (!src.isFile) continue
            linkInto(src, File(target, name))
        }
        // 前端图（HuBERT / RoBERTa）也从 common 链过去
        for (name in FRONTEND_GRAPHS + FRONTEND_WEIGHTS) {
            val src = File(common, name)
            if (!src.isFile) continue
            linkInto(src, File(target, name))
        }
    }

    /**
     * 把公共权重建到 common 目录后，再链接进版本目录。
     *
     * 权重构建很慢（V4 约 1.5GB 要写几分钟），所以只建一次，两个版本共用。
     */
    fun afterWeightsBuilt(context: Context, v: GsvEngine.Variant) {
        val common = commonDir(context)
        val target = variantDir(context, v)
        for (name in SHARED_WEIGHTS) {
            val src = File(common, name)
            if (src.isFile) linkInto(src, File(target, name))
        }
    }

    /** 版本是否已经完整可用（图齐 + 权重齐）。 */
    fun isReady(context: Context, v: GsvEngine.Variant): Boolean {
        val target = variantDir(context, v)
        val need = variantGraphs(v) + SHARED_GRAPHS + FRONTEND_GRAPHS +
            listOf(sovitsWeight(v), vocoderWeight(v), ENCODER_WEIGHT, "t2s_shared_fp32.bin") +
            FRONTEND_WEIGHTS
        return need.all { File(target, it).let { f -> f.isFile && f.length() > 0 } }
    }

    /** 该版本还缺多少字节（用于估算下载量）。 */
    fun missingBytes(context: Context, v: GsvEngine.Variant): Long {
        val target = variantDir(context, v)
        val specs = buildList {
            add(sovitsWeight(v) to if (v == GsvEngine.Variant.V5) 1_524_000_000L else 1_529_200_000L)
            add(vocoderWeight(v) to 57_700_000L)
            add("t2s_shared_fp32.bin" to 306_827_268L)
            add("t2s_encoder_fp32.bin" to 11_465_732L)
        }
        return specs.sumOf { (name, size) ->
            val f = File(target, name)
            if (f.isFile) (size - f.length()).coerceAtLeast(0) else size
        }
    }

    /** 删除某个版本的全部文件（保留 common）。 */
    fun clearVariant(context: Context, v: GsvEngine.Variant) {
        variantDir(context, v).deleteRecursively()
    }

    /** 某版本已占用的字节数（目录递归求和，目录不存在返回 0）。 */
    fun variantBytes(context: Context, v: GsvEngine.Variant): Long {
        val dir = variantDir(context, v)
        if (!dir.isDirectory) return 0L
        return dir.walkTopDown().filter { it.isFile }.sumOf { it.length() }
    }

    // ---------------------------------------------------------------- 内部

    private fun copyAssetIfNeeded(context: Context, assetPath: String, dest: File) {
        if (dest.isFile && dest.length() > 0) return
        dest.parentFile?.mkdirs()
        val tmp = File(dest.parentFile, dest.name + ".tmp")
        context.assets.open(assetPath).use { input ->
            tmp.outputStream().use { output -> input.copyTo(output, 64 * 1024) }
        }
        if (!tmp.renameTo(dest)) {
            tmp.copyTo(dest, overwrite = true)
            tmp.delete()
        }
    }

    /**
     * 把 [src] 放进 [dest]：优先硬链接，失败退回复制。
     *
     * 硬链接要求同一文件系统且文件系统支持，app 私有目录满足条件；
     * 部分机型的分区策略可能不允许，所以必须有回退。
     */
    private fun linkInto(src: File, dest: File) {
        if (dest.isFile && dest.length() == src.length()) return
        dest.delete()
        val ok = runCatching {
            java.nio.file.Files.createLink(dest.toPath(), src.toPath())
        }.isSuccess
        if (!ok) {
            runCatching { src.copyTo(dest, overwrite = true) }
                .onFailure { RvcLog.w("gsv: 无法链接 ${src.name} -> ${dest.parent}：${it.message}") }
        }
    }
}
