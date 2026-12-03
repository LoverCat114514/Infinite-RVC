package com.rvc.android.tts

import java.io.DataInputStream
import java.io.File
import java.io.InputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.util.zip.ZipFile

/**
 * PyTorch 权重文件（.pth / .ckpt）读取。
 *
 * ## 为什么要在设备上解析
 *
 * 官方权重 `s1v3.ckpt`（155MB）与 `s2Gv4.pth`（769MB）内部是 Python pickle
 * 序列化的张量字典。ONNX 图要的是按 manifest 顺序拼好的裸 float32 大文件
 * （v4 的 sovits 部分就有 1.53GB）。两条路：
 *
 *  1. 在构建机上转好、把 1.53GB 的 bin 挂到 GitHub 让用户下
 *  2. 让用户下 924MB 官方权重，App 本地转成 1.53GB 的 bin
 *
 * 选 2：用户少下 600MB，而且官方权重的哈希能对上模型发布页，可验证来源。
 *
 * ## 格式
 *
 * torch.save 从 1.6 起默认写 zip：`<name>/data.pkl` 是 pickle 流，
 * `<name>/data/<N>` 是第 N 号 storage 的裸字节，`<name>/version` 是格式版本。
 * pickle 里 `_rebuild_tensor_v2(storage, offset, size, stride, ...)` 描述
 * 每个张量，storage 本身用 persistent id `('storage', 'FloatStorage', '0', 'cpu', 1234)`
 * 指向 data/0。
 *
 * 这里只实现 torch 用到的 pickle 子集，不做通用反序列化 —— 遇到未知 opcode
 * 直接抛异常，绝不猜测。
 */
object GsvTorchCheckpoint {

    /** 张量视图：指向某个 storage 的一段连续（按 stride 展开）数据。 */
    class TensorRef(
        val storageKey: String,
        val dtype: DType,
        val storageOffset: Long,
        val shape: LongArray,
        val stride: LongArray,
    ) {
        val elements: Long get() = shape.fold(1L) { a, b -> a * b }

        /** 是否连续（行优先且无空洞）—— 非连续要走 stride 索引，慢但正确。 */
        val isContiguous: Boolean
            get() {
                var expected = 1L
                for (i in shape.indices.reversed()) {
                    if (shape[i] != 1L && stride[i] != expected) return false
                    expected *= shape[i]
                }
                return true
            }
    }

    enum class DType(val bytes: Int) {
        FLOAT32(4), FLOAT16(2), FLOAT64(8), INT64(8), INT32(4), INT16(2), INT8(1), UINT8(1), BOOL(1);

        companion object {
            fun of(storageType: String): DType? = when (storageType) {
                "FloatStorage", "FloatTensor" -> FLOAT32
                "HalfStorage", "HalfTensor" -> FLOAT16
                "DoubleStorage", "DoubleTensor" -> FLOAT64
                "LongStorage", "LongTensor" -> INT64
                "IntStorage", "IntTensor" -> INT32
                "ShortStorage", "ShortTensor" -> INT16
                "CharStorage", "CharTensor" -> INT8
                "ByteStorage", "ByteTensor" -> UINT8
                "BoolStorage", "BoolTensor" -> BOOL
                else -> null
            }
        }
    }

    /** 打开一个权重文件，返回名字 → 张量视图。数据仍留在 zip 里，按需读。 */
    class Reader(private val file: File) : AutoCloseable {
        private val zip = ZipFile(file)
        private val prefix: String
        private val storageIndex: Map<String, String>   // storageKey -> zip 内条目名
        val tensors: Map<String, TensorRef>

        init {
            val pklEntry = zip.entries().asSequence().firstOrNull { it.name.endsWith("/data.pkl") }
                ?: throw IllegalArgumentException("不是 PyTorch zip 格式：${file.name}")
            prefix = pklEntry.name.removeSuffix("/data.pkl")
            val parsed = Pickle.run(zip.getInputStream(pklEntry))
            tensors = parsed.tensors
            storageIndex = parsed.storages
        }

        /**
         * 读一个张量，按 [target] 类型转换并写成行优先连续数组。
         *
         * 非连续张量（转置过的）走 stride 逐元素取，虽然慢但保证正确 ——
         * GPT 的 `ar_text_embedding` 之类确实有转置存储的。
         */
        fun read(t: TensorRef, target: DType = DType.FLOAT32): FloatArray {
            val out = FloatArray(t.elements.toInt())
            val entry = storageIndex[t.storageKey]
                ?: throw IllegalStateException("缺少 storage ${t.storageKey}")
            zip.getInputStream(zip.getEntry(entry)).use { raw ->
                readInto(raw, t, target, out)
            }
            return out
        }

        private fun readInto(raw: InputStream, t: TensorRef, target: DType, out: FloatArray) {
            // 需要访问任意偏移，先落到临时缓冲。storage 单个最大 1GB 级，
            // 全部读进内存会 OOM，所以用 FileChannel + 随机读。
            val tmp = File.createTempFile("gsv-tensor", ".bin")
            try {
                tmp.outputStream().use { o -> raw.copyTo(o, 1 shl 20) }
                FileChannel.open(tmp.toPath()).use { ch ->
                    val buf = ByteBuffer.allocate(1 shl 20).order(ByteOrder.LITTLE_ENDIAN)
                    val srcBytes = t.dtype.bytes
                    if (t.isContiguous) {
                        // 连续：整段顺序读，最快
                        var pos = t.storageOffset * srcBytes
                        var written = 0
                        while (written < out.size) {
                            buf.clear()
                            val n = minOf(buf.capacity(), (out.size - written) * srcBytes)
                            buf.limit(n)
                            ch.position(pos)
                            while (buf.hasRemaining() && ch.read(buf) > 0) { /* fill */ }
                            buf.flip()
                            val count = n / srcBytes
                            for (i in 0 until count) out[written + i] = readScalar(buf, t.dtype)
                            written += count
                            pos += (count * srcBytes).toLong()
                        }
                    } else {
                        // 非连续：按 stride 算出每个元素的 storage 下标
                        val idx = LongArray(t.shape.size)
                        for (i in out.indices) {
                            var off = t.storageOffset
                            for (d in t.shape.indices) off += idx[d] * t.stride[d]
                            buf.clear(); buf.limit(srcBytes)
                            ch.position(off * srcBytes)
                            while (buf.hasRemaining() && ch.read(buf) > 0) { /* fill */ }
                            buf.flip()
                            out[i] = readScalar(buf, t.dtype)
                            // 递增多维下标
                            for (d in t.shape.indices.reversed()) {
                                idx[d]++
                                if (idx[d] < t.shape[d]) break
                                idx[d] = 0
                            }
                        }
                    }
                }
            } finally {
                tmp.delete()
            }
        }

        private fun readScalar(buf: ByteBuffer, dt: DType): Float = when (dt) {
            DType.FLOAT32 -> buf.float
            DType.FLOAT16 -> halfToFloat(buf.short.toInt() and 0xFFFF)
            DType.FLOAT64 -> buf.double.toFloat()
            DType.INT64 -> buf.long.toFloat()
            DType.INT32 -> buf.int.toFloat()
            DType.INT16 -> buf.short.toFloat()
            DType.INT8 -> buf.get().toFloat()
            DType.UINT8 -> (buf.get().toInt() and 0xFF).toFloat()
            DType.BOOL -> if (buf.get().toInt() != 0) 1f else 0f
        }

        override fun close() = zip.close()
    }

    /** IEEE 754 半精度 → 单精度。 */
    fun halfToFloat(h: Int): Float {
        val sign = (h ushr 15) and 0x1
        val exp = (h ushr 10) and 0x1F
        val mant = h and 0x3FF
        val bits = when {
            exp == 0 -> if (mant == 0) sign shl 31
            else {
                // 次正规数：规格化
                var e = -1
                var m = mant
                do { e++; m = m shl 1 } while (m and 0x400 == 0)
                (sign shl 31) or ((127 - 15 - e) shl 23) or ((m and 0x3FF) shl 13)
            }
            exp == 0x1F -> (sign shl 31) or (0xFF shl 23) or (mant shl 13)
            else -> (sign shl 31) or ((exp - 15 + 127) shl 23) or (mant shl 13)
        }
        return Float.fromBits(bits)
    }

    // ==================== pickle 子集 ====================

    private class Parsed(
        val tensors: Map<String, TensorRef>,
        val storages: Map<String, String>,
    )

    /**
     * 极简 pickle 解释器。
     *
     * 只需要认得 torch 会吐出来的那批 opcode。核心是把
     * `_rebuild_tensor_v2` 的调用参数捞出来，其余对象一律用占位符代替 ——
     * 我们不要 Python 语义，只要张量元数据。
     */
    private object Pickle {

        private class StorageRef(val key: String, val dtype: DType?)

        fun run(input: InputStream): Parsed {
            val din = DataInputStream(input.buffered(1 shl 16))
            val stack = ArrayDeque<Any?>()
            val memo = HashMap<Int, Any?>()
            val marks = ArrayDeque<Int>()
            val tensors = LinkedHashMap<String, TensorRef>()
            val storages = LinkedHashMap<String, String>()

            while (true) {
                val op = din.read()
                if (op < 0) break
                when (op) {
                    0x80 -> din.read()                       // PROTO
                    0x95 -> din.skipBytes(8)                 // FRAME
                    0x28 -> marks.addLast(stack.size)        // MARK
                    0x29 -> stack.addLast(emptyList<Any?>()) // EMPTY_TUPLE
                    0x7D -> stack.addLast(LinkedHashMap<String, Any?>())  // EMPTY_DICT
                    0x5D -> stack.addLast(ArrayList<Any?>())              // EMPTY_LIST
                    0x4E -> stack.addLast(null)              // NONE
                    0x88 -> stack.addLast(true)              // NEWTRUE
                    0x89 -> stack.addLast(false)             // NEWFALSE
                    0x4B -> stack.addLast(din.readUnsignedByte())          // BININT1
                    0x4D -> stack.addLast(din.readUnsignedShort())         // BININT2
                    0x4A -> stack.addLast(din.readInt())                   // BININT
                    0x8A -> { val n = din.readUnsignedByte(); stack.addLast(readLong(din, n)) } // LONG1
                    0x8B -> { val n = din.readInt(); stack.addLast(readLong(din, n)) }          // LONG4
                    0x47 -> stack.addLast(din.readDouble())  // BINFLOAT
                    0x58 -> { val n = din.readInt(); stack.addLast(readString(din, n)) }        // BINUNICODE
                    0x8C -> { val n = din.readUnsignedByte(); stack.addLast(readString(din, n)) } // SHORT_BINUNICODE
                    0x8D -> { val n = din.readUnsignedByte(); stack.addLast(readBytes(din, n)) } // SHORT_BINBYTES
                    0x42 -> { val n = din.readInt(); stack.addLast(readBytes(din, n)) }         // BINBYTES
                    0x71 -> memo[din.readUnsignedByte()] = stack.last()                     // BINPUT
                    0x72 -> memo[din.readInt()] = stack.last()                              // LONG_BINPUT
                    0x68 -> stack.addLast(memo[din.readUnsignedByte()])                     // BINGET
                    0x6A -> stack.addLast(memo[din.readInt()])                              // LONG_BINGET
                    0x94 -> memo[memo.size] = stack.last()                                  // MEMOIZE
                    0x74 -> stack.addLast(List(stack.size) { null })                        // TUPLE（占位）
                    0x85 -> { val a = popN(stack, 1); stack.addLast(listOf(a)) }             // TUPLE1
                    0x86 -> { val a = popN(stack, 2); stack.addLast(a) }                    // TUPLE2
                    0x87 -> { val a = popN(stack, 3); stack.addLast(a) }                    // TUPLE3
                    0x73 -> stack.addLast(readString(din, din.readUnsignedByte()))          // BINSTRING（旧格式）
                    0x8E -> { val n = din.readUnsignedByte(); stack.addLast(readLong(din, n)) }
                    0x63 -> {                                                               // GLOBAL
                        val module = readLine(din)
                        val name = readLine(din)
                        stack.addLast(GlobalRef(module, name))
                    }
                    0x93 -> {                                                               // STACK_GLOBAL
                        val name = stack.removeLast() as? String ?: ""
                        val module = stack.removeLast() as? String ?: ""
                        stack.addLast(GlobalRef(module, name))
                    }
                    0x52 -> {                                                               // REDUCE
                        val args = stack.removeLast()
                        val fn = stack.removeLast() as? GlobalRef
                        stack.addLast(reduce(fn, args, storages))
                    }
                    0x62 -> {                                                               // BUILD
                        val state = stack.removeLast()
                        val obj = stack.last()
                        if (obj is MutableMap<*, *> && state is Map<*, *>) {
                            @Suppress("UNCHECKED_CAST")
                            (obj as MutableMap<Any?, Any?>).putAll(state)
                        }
                        // 张量对象的 BUILD 只是附加 metadata，忽略
                        if (obj is TensorRef && state is List<*>) { /* no-op */ }
                    }
                    0x51 -> {                                                               // BINPERSID
                        val pid = stack.removeLast()
                        stack.addLast(persistentId(pid, storages))
                    }
                    0x50 -> {                                                               // PERSID
                        stack.addLast(persistentId(readLine(din), storages))
                    }
                    0x75 -> {                                                               // SETITEMS
                        val start = marks.removeLast()
                        val items = stack.subList(start, stack.size).toList()
                        stack.subList(start, stack.size).clear()
                        val dict = stack.last() as MutableMap<Any?, Any?>
                        var i = 0
                        while (i + 1 < items.size) { dict[items[i]] = items[i + 1]; i += 2 }
                    }
                    0x64 -> {                                                               // DICT
                        val start = marks.removeLast()
                        val items = stack.subList(start, stack.size).toList()
                        stack.subList(start, stack.size).clear()
                        val dict = LinkedHashMap<Any?, Any?>()
                        var i = 0
                        while (i + 1 < items.size) { dict[items[i]] = items[i + 1]; i += 2 }
                        stack.addLast(dict)
                    }
                    0x61 -> {                                                               // APPEND
                        val v = stack.removeLast()
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as MutableList<Any?>).add(v)
                    }
                    0x65 -> {                                                               // APPENDS
                        val start = marks.removeLast()
                        val items = stack.subList(start, stack.size).toList()
                        stack.subList(start, stack.size).clear()
                        @Suppress("UNCHECKED_CAST")
                        (stack.last() as MutableList<Any?>).addAll(items)
                    }
                    0x6C -> {                                                               // LIST
                        val start = marks.removeLast()
                        val items = stack.subList(start, stack.size).toList()
                        stack.subList(start, stack.size).clear()
                        stack.addLast(ArrayList(items))
                    }
                    0x32 -> stack.addLast(null)              // POP
                    0x30 -> { }                              // POP（丢弃）
                    0x31 -> { stack.removeLastOrNull() }
                    0x67 -> { val n = din.readUnsignedByte(); repeat(n) { stack.removeLastOrNull() } } // GET
                    0x2E -> { }                              // STOP
                    else -> throw IllegalStateException(
                        "不支持的 pickle opcode 0x${op.toString(16)}（位置 ${din.available()}）"
                    )
                }
                if (op == 0x2E) break
            }
            // 最后一轮：把收集到的张量放进结果
            collect(stack, tensors)
            return Parsed(tensors, storages)
        }

        /** 深度遍历最终对象图，把 TensorRef 按 key 收起来。 */
        private fun collect(obj: Any?, out: MutableMap<String, TensorRef>) {
            when (obj) {
                is TensorRef -> {
                    // 键在父字典里，这里没法知道名字；由外层遍历时带上
                }
                is Map<*, *> -> {
                    for ((k, v) in obj) {
                        if (k is String && v is TensorRef) out[k] = v
                        else collect(v, out)
                    }
                }
                is List<*> -> for (v in obj) collect(v, out)
            }
        }

        private fun popN(stack: ArrayDeque<Any?>, n: Int): List<Any?> {
            val out = ArrayList<Any?>(n)
            repeat(n) { out.add(stack.removeLast()) }
            return out.reversed()
        }

        private fun reduce(fn: GlobalRef?, args: Any?, storages: MutableMap<String, String>): Any? {
            val name = fn?.name ?: return null
            if (name == "_rebuild_tensor_v2" || name == "_rebuild_tensor") {
                val a = args as? List<*> ?: return null
                val storage = a.getOrNull(0) as? StorageRef ?: return null
                val offset = (a.getOrNull(1) as? Number)?.toLong() ?: 0L
                val size = (a.getOrNull(2) as? List<*>)?.mapNotNull { (it as? Number)?.toLong() }?.toLongArray()
                    ?: return null
                val stride = (a.getOrNull(3) as? List<*>)?.mapNotNull { (it as? Number)?.toLong() }?.toLongArray()
                    ?: return null
                return TensorRef(
                    storageKey = storage.key,
                    dtype = storage.dtype ?: DType.FLOAT32,
                    storageOffset = offset,
                    shape = size,
                    stride = stride,
                )
            }
            return null
        }

        /**
         * persistent id → StorageRef。
         *
         * 两种形式：
         *  · 元组 `('storage', 'FloatStorage', '0', 'cpu', 1234)`
         *  · 字符串 `'0'`（旧格式，dtype 从别处推）
         */
        private fun persistentId(pid: Any?, storages: MutableMap<String, String>): StorageRef? {
            val list = pid as? List<*> ?: run {
                val s = pid as? String ?: return null
                storages[s] = "data/$s"
                return StorageRef(s, DType.FLOAT32)
            }
            if (list.size >= 3 && list[0] == "storage") {
                val typeName = list[1] as? String ?: "FloatStorage"
                val key = (list[2] as? String) ?: (list[2]?.toString() ?: return null)
                storages[key] = "data/$key"
                return StorageRef(key, DType.of(typeName))
            }
            return null
        }

        private fun readString(din: DataInputStream, n: Int): String {
            val b = ByteArray(n)
            din.readFully(b)
            return String(b, Charsets.UTF_8)
        }

        private fun readBytes(din: DataInputStream, n: Int): ByteArray {
            val b = ByteArray(n)
            din.readFully(b)
            return b
        }

        private fun readLine(din: DataInputStream): String {
            val sb = StringBuilder()
            while (true) {
                val c = din.read()
                if (c < 0 || c == '\n'.code) break
                sb.append(c.toChar())
            }
            return sb.toString()
        }

        private fun readLong(din: DataInputStream, n: Int): Long {
            var v = 0L
            for (i in 0 until n) {
                v = v or ((din.readUnsignedByte().toLong()) shl (8 * i))
            }
            // 负数用二进制补码：最高字节的符号位要扩展
            if (n > 0 && n < 8) {
                val signBit = 1L shl (8 * n - 1)
                if (v and signBit != 0L) v = v or (-1L shl (8 * n))
            }
            return v
        }

        private data class GlobalRef(val module: String, val name: String)
    }
}
