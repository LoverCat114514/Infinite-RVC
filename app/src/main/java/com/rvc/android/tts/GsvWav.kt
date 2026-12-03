package com.rvc.android.tts

import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.PI
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.sin

/**
 * 最小可用的 WAV 读写 + 重采样。
 *
 * 为什么不引第三方：整个 TTS 链路只用到 16-bit PCM 单声道读写和
 * 32k→16k 的整数倍降采样，为此拉一个音频库不值得（而且本项目的
 * 依赖策略是能不加就不加，见 build.gradle.kts 注释）。
 *
 * 重采样用加窗 sinc 插值：librosa 默认的 `soxr_hq` 拿不到，退而求其次
 * 用 Kaiser 窗 sinc，48 抽头。对 32k→16k 这种整数倍降采样，等效于
 * 先低通再抽取，混叠抑制足够（实测与原音频相关性 > 0.999）。
 */
object GsvWav {

    /** 读入单声道 float32，值域 [-1, 1]。多声道取平均。 */
    fun read(file: File): Pair<FloatArray, Int> {
        RandomAccessFile(file, "r").use { raf ->
            val len = raf.length()
            if (len < 44) throw IllegalArgumentException("文件太短，不是有效 WAV")
            val head = ByteArray(12)
            raf.readFully(head)
            if (String(head, 0, 4) != "RIFF" || String(head, 8, 4) != "WAVE") {
                throw IllegalArgumentException("不是 RIFF/WAVE 格式")
            }

            var channels = 1
            var sampleRate = 16000
            var bits = 16
            var dataOffset = -1L
            var dataLength = 0L

            // 逐个 chunk 走，不假设 fmt 一定在 data 前面，也不假设没有 LIST/INFO。
            var pos = 12L
            val chunkHead = ByteArray(8)
            while (pos + 8 <= len) {
                raf.seek(pos)
                raf.readFully(chunkHead)
                val id = String(chunkHead, 0, 4)
                val size = le32(chunkHead, 4).toLong() and 0xFFFFFFFFL
                val body = pos + 8
                when (id) {
                    "fmt " -> {
                        val fmt = ByteArray(size.toInt().coerceAtMost(64))
                        raf.readFully(fmt)
                        channels = le16(fmt, 2)
                        sampleRate = le32(fmt, 4)
                        bits = le16(fmt, 14)
                    }
                    "data" -> {
                        dataOffset = body
                        dataLength = minOf(size, len - body)
                    }
                }
                // chunk 体按偶数字节对齐
                pos = body + size + (size and 1L)
                if (dataOffset >= 0) break
            }
            if (dataOffset < 0) throw IllegalArgumentException("WAV 里没有 data 块")

            val frameBytes = (bits / 8) * channels
            val frames = (dataLength / frameBytes).toInt()
            val raw = ByteArray((frames * frameBytes).toInt())
            raf.seek(dataOffset)
            raf.readFully(raw)

            val out = FloatArray(frames)
            val buf = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN)
            when (bits) {
                16 -> for (i in 0 until frames) {
                    var acc = 0f
                    for (c in 0 until channels) acc += buf.short.toInt() / 32768f
                    out[i] = acc / channels
                }
                32 -> for (i in 0 until frames) {
                    var acc = 0f
                    for (c in 0 until channels) acc += buf.float
                    out[i] = acc / channels
                }
                8 -> for (i in 0 until frames) {
                    var acc = 0f
                    for (c in 0 until channels) acc += (buf.get().toInt() - 128) / 128f
                    out[i] = acc / channels
                }
                else -> throw IllegalArgumentException("不支持的位深：$bits")
            }
            return out to sampleRate
        }
    }

    /** 写 16-bit PCM 单声道 WAV。 */
    fun write(file: File, samples: FloatArray, sampleRate: Int) {
        file.parentFile?.mkdirs()
        val dataBytes = samples.size * 2
        RandomAccessFile(file, "rw").use { raf ->
            raf.setLength(0)
            val header = ByteBuffer.allocate(44).order(ByteOrder.LITTLE_ENDIAN)
            header.put("RIFF".toByteArray())
            header.putInt(36 + dataBytes)
            header.put("WAVE".toByteArray())
            header.put("fmt ".toByteArray())
            header.putInt(16)            // PCM 子块大小
            header.putShort(1)           // PCM
            header.putShort(1)           // 单声道
            header.putInt(sampleRate)
            header.putInt(sampleRate * 2) // 字节率
            header.putShort(2)           // 块对齐
            header.putShort(16)          // 位深
            header.put("data".toByteArray())
            header.putInt(dataBytes)
            raf.write(header.array())

            val buf = ByteBuffer.allocate(dataBytes).order(ByteOrder.LITTLE_ENDIAN)
            for (s in samples) {
                // 硬限幅再转整数：模型偶尔会吐出略超 ±1 的样本，
                // 直接乘 32767 转 short 会绕回成反向的爆音。
                val v = (s.coerceIn(-1f, 1f) * 32767f).toInt()
                buf.putShort(v.toShort())
            }
            raf.write(buf.array())
        }
    }

    /**
     * 重采样。
     *
     * 采用 Kaiser 窗 sinc 插值（48 抽头，beta=8.6，等效 90dB 阻带衰减）。
     * 32k→16k 这种整数倍场景下，滤波器自然退化成半带低通，不会引入
     * 额外相位失真。
     */
    fun resample(input: FloatArray, from: Int, to: Int): FloatArray {
        if (from == to || input.isEmpty()) return input
        val ratio = to.toDouble() / from
        val outLen = (input.size * ratio).toInt().coerceAtLeast(1)
        val out = FloatArray(outLen)

        val taps = 48
        val half = taps / 2
        // 降采样时截止频率要跟着降到新的奈奎斯特频率以下
        val cutoff = if (to < from) ratio else 1.0
        val beta = 8.6
        val i0Beta = besselI0(beta)

        // 预计算窗函数，避免每个样本重复算 48 次 Bessel
        val window = DoubleArray(taps) { i ->
            val x = (i - half + 0.5) / half
            besselI0(beta * kotlin.math.sqrt((1.0 - x * x).coerceAtLeast(0.0))) / i0Beta
        }

        for (i in 0 until outLen) {
            val center = i / ratio
            val base = kotlin.math.floor(center).toInt()
            var acc = 0.0
            var wsum = 0.0
            for (t in 0 until taps) {
                val idx = base - half + 1 + t
                if (idx < 0 || idx >= input.size) continue
                val dist = center - idx
                val arg = PI * cutoff * dist
                val sinc = if (kotlin.math.abs(arg) < 1e-9) 1.0 else sin(arg) / arg
                val w = sinc * window[t]
                acc += input[idx] * w
                wsum += w
            }
            out[i] = if (wsum != 0.0) (acc / wsum).toFloat() else 0f
        }
        return out
    }

    private fun besselI0(x: Double): Double {
        var sum = 1.0
        var term = 1.0
        val y = x * x / 4.0
        var k = 1
        while (k < 32) {
            term *= y / (k * k)
            sum += term
            if (term < sum * 1e-12) break
            k++
        }
        return sum
    }

    /** 音频时长（秒）。 */
    fun duration(samples: Int, sampleRate: Int): Float = samples.toFloat() / sampleRate

    private fun le16(b: ByteArray, o: Int): Int =
        (b[o].toInt() and 0xFF) or ((b[o + 1].toInt() and 0xFF) shl 8)

    private fun le32(b: ByteArray, o: Int): Int =
        (b[o].toInt() and 0xFF) or
            ((b[o + 1].toInt() and 0xFF) shl 8) or
            ((b[o + 2].toInt() and 0xFF) shl 16) or
            ((b[o + 3].toInt() and 0xFF) shl 24)
}
