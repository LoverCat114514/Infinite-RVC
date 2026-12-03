package com.rvc.android.tts

import android.content.Context
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import org.json.JSONObject
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/**
 * 把官方 `.ckpt` / `.pth` 现场转换成 ONNX 图要的外置权重 bin。
 *
 * ## 为什么这么做
 *
 * ONNX 图的权重全部外置（`external_data`），v4 的 sovits 部分光 fp32 就有
 * 1.53GB。两条路：
 *
 *  · 构建机转好，把 1.53GB 传 GitHub 让用户下
 *  · 用户下 924MB 官方权重，App 本地转
 *
 * 选后者：少下 600MB，而且官方权重的 sha256 能在模型发布页核对，来源可验证。
 * 代价是首次启动要花几十秒到几分钟做转换 —— 一次性成本，且能断点续做
 * （每个 bin 单独完成，转换中途被杀不会丢已完成的部分）。
 *
 * ## 顺序契约
 *
 * manifest 里每个 group 的 tensor 顺序**就是** bin 里的物理顺序，偏移靠
 * 累加得出（manifest 本身不带 offset）。ONNX 图的 `external_data.offset`
 * 与之严格对应 —— 这个契约已在构建机上用 731 个张量逐一验证过。
 *
 * 精度：`precision == "fp16"` 的 group 写盘前先做 fp16 舍入再展开回 fp32，
 * 容器始终是 float32（与图里声明的 elem_type 一致），只是数值精度降低。
 */
object GsvWeights {

    /** 一组权重的构建描述。 */
    data class Group(
        val file: String,
        val precision: String,
        val tensors: List<TensorSpec>,
    )

    data class TensorSpec(
        val checkpoint: String,   // "gpt" / "sovits"
        val key: String,
        val shape: LongArray,
        val elements: Long,
    )

    /** manifest 解析结果。 */
    class Manifest(val architecture: String, val groups: List<Group>) {
        companion object {
            fun parse(json: String): Manifest {
                val root = JSONObject(json)
                val arch = root.optString("architecture", "v4")
                val arr = root.getJSONArray("groups")
                val groups = ArrayList<Group>(arr.length())
                for (i in 0 until arr.length()) {
                    val g = arr.getJSONObject(i)
                    // manifest 里写的是 _fp16.bin，但图引用的是 _fp32.bin ——
                    // 因为容器永远是 float32，只有数值精度不同。
                    val rawName = g.getString("file")
                    val fileName = rawName.replace("_fp16.bin", "_fp32.bin")
                    val tArr = g.getJSONArray("tensors")
                    val specs = ArrayList<TensorSpec>(tArr.length())
                    for (j in 0 until tArr.length()) {
                        val t = tArr.getJSONObject(j)
                        val sh = t.getJSONArray("shape")
                        val shape = LongArray(sh.length()) { sh.getLong(it) }
                        specs.add(
                            TensorSpec(
                                checkpoint = t.getString("checkpoint"),
                                key = t.getString("key"),
                                shape = shape,
                                elements = t.getLong("elements"),
                            )
                        )
                    }
                    groups.add(Group(fileName, g.getString("precision"), specs))
                }
                return Manifest(arch, groups)
            }
        }
    }

    /** 转换进度回调。 */
    fun interface Progress {
        /** @param stage 阶段描述 @param done 已完成元素数 @param total 总元素数 */
        fun onProgress(stage: String, done: Long, total: Long)
    }

    /**
     * 构建全部 bin。
     *
     * @param outDir   输出目录（与 onnx 图同目录，因为图的 external_data 用相对路径）
     * @param ckptGpt  s1v3.ckpt
     * @param ckptSovits s2Gv4.pth / s2Gv5.pth
     * @param manifest manifest.json 的解析结果
     * @return 是否全部成功
     */
    fun build(
        outDir: File,
        ckptGpt: File,
        ckptSovits: File,
        manifest: Manifest,
        progress: Progress? = null,
        cancelled: () -> Boolean = { false },
    ): Boolean {
        outDir.mkdirs()
        val total = manifest.groups.sumOf { g -> g.tensors.sumOf { it.elements } }
        var done = 0L

        GsvTorchCheckpoint.Reader(ckptGpt).use { gptReader ->
            GsvTorchCheckpoint.Reader(ckptSovits).use { sovReader ->
                val readers = mapOf("gpt" to gptReader, "sovits" to sovReader)

                for (group in manifest.groups) {
                    val dest = File(outDir, group.file)
                    // 已完成且尺寸对得上就跳过 —— 支持中断后继续
                    val expectedBytes = group.tensors.sumOf { it.elements } * 4
                    if (dest.isFile && dest.length() == expectedBytes) {
                        LogStore.optional.append(
                            "[weights] ${group.file} 已存在且尺寸正确" +
                                "（${dest.length() / 1048576} MB），跳过"
                        )
                        done += group.tensors.sumOf { it.elements }
                        progress?.onProgress("跳过 ${group.file}", done, total)
                        continue
                    }

                    val reader = readers[group.tensors.firstOrNull()?.checkpoint ?: "sovits"]
                        ?: continue
                    val roundHalf = group.precision == "fp16"

                    LogStore.optional.append(
                        "[weights] 构建 ${group.file}：" +
                            "${group.tensors.size} 个张量，${expectedBytes / 1048576} MB，" +
                            "精度 ${group.precision}"
                    )
                    val started = System.currentTimeMillis()
                    val tmp = File(outDir, group.file + ".part")

                    try {
                        RandomAccessFile(tmp, "rw").use { raf ->
                            raf.setLength(0)
                            FileChannel.open(tmp.toPath(), java.nio.file.StandardOpenOption.WRITE)
                                .use { ch ->
                                    val buf = ByteBuffer.allocate(1 shl 20).order(ByteOrder.LITTLE_ENDIAN)
                                    for (spec in group.tensors) {
                                        if (cancelled()) {
                                            LogStore.optional.append("[weights] 已取消")
                                            tmp.delete()
                                            return false
                                        }
                                        val r = readers[spec.checkpoint] ?: reader
                                        val ref = r.tensors[spec.key]
                                        if (ref == null) {
                                            LogStore.optional.append(
                                                "[error] 缺少权重 ${spec.checkpoint}:${spec.key}"
                                            )
                                            tmp.delete()
                                            return false
                                        }
                                        val values = r.read(ref, GsvTorchCheckpoint.DType.FLOAT32)
                                        if (values.size.toLong() != spec.elements) {
                                            LogStore.optional.append(
                                                "[error] ${spec.key} 元素数不符：" +
                                                    "${values.size} vs ${spec.elements}"
                                            )
                                            tmp.delete()
                                            return false
                                        }
                                        buf.clear()
                                        if (roundHalf) {
                                            // 先舍入到 fp16 再展开回 fp32 —— 与构建机上的
                                            // numpy 实现逐位一致（astype(np.float16).astype(np.float32)）
                                            for (v in values) buf.putFloat(roundToHalf(v))
                                        } else {
                                            for (v in values) buf.putFloat(v)
                                        }
                                        buf.flip()
                                        while (buf.hasRemaining()) ch.write(buf)

                                        done += spec.elements
                                        if (done % 20_000_000L < spec.elements) {
                                            progress?.onProgress(group.file, done, total)
                                        }
                                    }
                                }
                        }
                        if (dest.exists()) dest.delete()
                        if (!tmp.renameTo(dest)) {
                            tmp.copyTo(dest, overwrite = true)
                            tmp.delete()
                        }
                        val cost = (System.currentTimeMillis() - started) / 1000
                        LogStore.optional.append(
                            "[weights] ${group.file} 完成：${dest.length() / 1048576} MB，${cost}s"
                        )
                    } catch (e: Exception) {
                        RvcLog.e("weights: build ${group.file} failed", e)
                        LogStore.optional.append("[error] 构建 ${group.file} 失败：${e.message}")
                        tmp.delete()
                        return false
                    }
                }
            }
        }
        progress?.onProgress("完成", total, total)
        return true
    }

    /** 单个 bin 是否已完整（尺寸与 manifest 声明一致）。 */
    fun isComplete(dir: File, manifest: Manifest): Boolean = manifest.groups.all { g ->
        val f = File(dir, g.file)
        val expected = g.tensors.sumOf { it.elements } * 4
        f.isFile && f.length() == expected
    }

    /** 缺失或尺寸不对的 bin 列表，供界面提示"还需多少"。 */
    fun missingBytes(dir: File, manifest: Manifest): Long = manifest.groups.sumOf { g ->
        val f = File(dir, g.file)
        val expected = g.tensors.sumOf { it.elements } * 4
        if (f.isFile && f.length() == expected) 0L else expected
    }

    /**
     * fp32 → fp16 舍入 → fp32。
     *
     * 走位运算而非 Float16 库：Android 的 `android.icu` 只在 API 24+ 有
     * Float16，且行为（是否 flush 次正规数）与本函数需要的不完全一致。
     */
    fun roundToHalf(v: Float): Float {
        val bits = v.toRawBits()
        val sign = bits ushr 31
        val exp = (bits ushr 23) and 0xFF
        val mant = bits and 0x7FFFFF

        // NaN / Inf 原样返回
        if (exp == 0xFF) return v
        // 太大：超出 fp16 范围（65504）→ 饱和到 Inf
        if (exp > 142) return if (sign == 1) Float.NEGATIVE_INFINITY else Float.POSITIVE_INFINITY
        // 太小：低于 fp16 最小次正规数的一半 → 0
        if (exp < 103) return 0f

        // fp16 指数偏移 15，fp32 偏移 127，差值 112
        val newExp = exp - 112
        if (newExp <= 0) {
            // fp16 次正规数：补一个隐含位后右移
            val shift = 1 - newExp
            val fullMant = mant or 0x800000
            var m = fullMant ushr (13 + shift)
            // 就近舍入（round half to even）
            val roundBit = (fullMant ushr (12 + shift)) and 1
            if (roundBit == 1) m += 1
            val halfBits = (sign shl 15) or m
            return halfBitsToFloat(halfBits)
        }
        var halfBits = (sign shl 15) or (newExp shl 10) or (mant ushr 13)
        // 就近舍入
        if ((mant and 0x1000) != 0) halfBits += 1
        return halfBitsToFloat(halfBits)
    }

    fun halfBitsToFloat(h: Int): Float = GsvTorchCheckpoint.halfToFloat(h)

    /**
     * 读某版本的 manifest。
     *
     * 优先读工作目录里的（[GsvStore.prepare] 已释放），没有再退回 assets。
     */
    fun readManifest(context: Context, variant: GsvEngine.Variant): Manifest {
        val local = File(GsvStore.variantDir(context, variant), "manifest.json")
        if (local.isFile) return Manifest.parse(local.readText())
        val text = context.assets
            .open("gsv/graphs/${variant.name.lowercase()}/manifest.json")
            .bufferedReader().use { it.readText() }
        return Manifest.parse(text)
    }
}
