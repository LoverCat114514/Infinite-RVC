package com.rvc.android.tts

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer

/**
 * ONNX 张量的便捷构造与读取。
 *
 * 单独拆出来是因为 `GsvEngine` / `GsvAcoustic` / `GsvSemanticDecoder` 都要用，
 * 放在哪个类里都别扭。
 */
object GsvTensor {

    fun f32(env: OrtEnvironment, data: FloatArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(data), shape)

    fun i64(env: OrtEnvironment, data: LongArray, shape: LongArray): OnnxTensor =
        OnnxTensor.createTensor(env, LongBuffer.wrap(data), shape)

    /** 标量/长度 1 的 float32，用于 DiT 的 `time` / `dt`。 */
    fun scalarF32(env: OrtEnvironment, v: Float): OnnxTensor =
        OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(v)), longArrayOf(1))

    /**
     * `speed` 在 condition 图里是 **float64**。
     *
     * 传 float32 会直接报
     * `Unexpected input data type. Actual: (tensor(float)) , expected: (tensor(double))`。
     */
    fun scalarF64(env: OrtEnvironment, v: Double): OnnxTensor =
        OnnxTensor.createTensor(env, java.nio.DoubleBuffer.wrap(doubleArrayOf(v)), longArrayOf(1))

    /** 读成 FloatArray（复制一份，随后可安全关闭结果）。 */
    fun floats(t: OnnxTensor): FloatArray {
        val fb = t.floatBuffer
        val out = FloatArray(fb.remaining())
        fb.get(out)
        return out
    }

    fun longs(t: OnnxTensor): LongArray {
        val lb = t.longBuffer
        val out = LongArray(lb.remaining())
        lb.get(out)
        return out
    }

    /**
     * 读布尔标量。
     *
     * `stop_condition_tensor` 在导出后是 0 维 bool，Java 侧可能拿到 Boolean /
     * BooleanArray / Array&lt;BooleanArray&gt; / ByteArray，全都兜一遍。
     */
    fun boolScalar(t: OnnxTensor): Boolean {
        val v = t.value
        return when (v) {
            is Boolean -> v
            is BooleanArray -> v.firstOrNull() ?: false
            is Array<*> -> (v.firstOrNull() as? BooleanArray)?.firstOrNull() ?: false
            is ByteArray -> (v.firstOrNull() ?: 0) != 0.toByte()
            is IntArray -> (v.firstOrNull() ?: 0) != 0
            else -> false
        }
    }

    fun shapeOf(t: OnnxTensor): LongArray = t.info.shape

    /**
     * 深拷贝张量。
     *
     * `OrtSession.Result` 关闭后其内部张量失效，而 KV cache 要跨步持有，
     * 所以必须复制。
     */
    fun copy(env: OrtEnvironment, t: OnnxTensor): OnnxTensor {
        val info = t.info as ai.onnxruntime.TensorInfo
        val shape = info.shape
        return when (info.type) {
            ai.onnxruntime.OnnxJavaType.INT64 -> i64(env, longs(t), shape)
            ai.onnxruntime.OnnxJavaType.FLOAT -> f32(env, floats(t), shape)
            else -> i64(env, longs(t), shape)
        }
    }
}
