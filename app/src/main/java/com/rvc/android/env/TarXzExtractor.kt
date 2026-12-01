package com.rvc.android.env

import org.tukaani.xz.XZInputStream
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.io.InputStream
import java.nio.file.Files
import java.nio.file.Paths
import java.util.zip.GZIPInputStream

/**
 * 流式 tar 解压器（自实现 tar 解析，避免引入额外依赖）。
 *
 * 自动识别压缩格式（按魔数）：gzip(1f 8b) / xz(fd 37 7a 58 5a 00) / 裸 tar。
 * 支持：普通文件、目录、符号链接、硬链接、GNU 长文件名（type 'L'）。
 * 带防路径穿越保护。
 */
object TarXzExtractor {

    fun extract(input: InputStream, dest: File, progress: ((Long, Long) -> Unit)? = null): Long {
        dest.mkdirs()
        val buffered = if (input is BufferedInputStream) input
                       else BufferedInputStream(input, 128 * 1024)
        // 按魔数嗅探压缩格式（mark 8 字节足够覆盖 xz 的 6 字节签名）
        buffered.mark(8)
        val magic = ByteArray(6)
        val n = try { buffered.read(magic) } catch (_: Exception) { 0 }
        try { buffered.reset() } catch (_: Exception) { }
        val isGz = n >= 2 && magic[0] == 0x1f.toByte() && magic[1] == 0x8b.toByte()
        val isXz = n >= 6 && magic[0] == 0xfd.toByte() && magic[1] == '7'.code.toByte() &&
                   magic[2] == 'z'.code.toByte() && magic[3] == 'X'.code.toByte() &&
                   magic[4] == 'Z'.code.toByte() && magic[5] == 0x00.toByte()
        val stream: InputStream = when {
            isGz -> GZIPInputStream(buffered, 128 * 1024)
            isXz -> XZInputStream(buffered)
            else -> buffered
        }
        return untar(stream, dest, progress)
    }

    private fun untar(input: InputStream, dest: File, progress: ((Long, Long) -> Unit)?): Long {
        var totalOut = 0L
        var pendingLongName: String? = null
        val destCanonical = dest.canonicalFile
        val buf = ByteArray(64 * 1024)

        while (true) {
            // 读取 512 字节块头
            val header = readFully(input, 512) ?: break
            if (header.all { it.toInt() == 0 }) continue // 填充块，跳过

            var name = String(header, 0, 100).trimEnd('\u0000', ' ')
            val sizeStr = String(header, 124, 12).trim { c -> c == ' ' || c == '\u0000' }
            val size = if (sizeStr.isEmpty()) 0L else sizeStr.toLong(8)
            val typeFlag = header[156].toInt()
            val linkName = String(header, 157, 100).trimEnd('\u0000', ' ')
            // 权限位（八进制，偏移 100）：ubuntu-base 的 /usr/bin/dash 是 0755，
            // 不恢复权限则解压出来全是 0600，rootfs 里没有任何可执行文件，proot 无法启动。
            val modeStr = String(header, 100, 8).trim { c -> c == ' ' || c == '\u0000' }
            val mode = if (modeStr.isEmpty()) 0b110100100 else modeStr.toInt(8) // 默认 0644

            // GNU 长文件名
            if (typeFlag == 'L'.code) {
                val data = ByteArray(size.toInt())
                readFully(input, data)
                pendingLongName = String(data).trimEnd('\u0000', ' ')
                skipPadding(input, size)   // tar 数据块按 512 对齐，必须跳过填充
                continue
            }
            if (pendingLongName != null) {
                name = pendingLongName
                pendingLongName = null
            }
            if (name.isEmpty()) continue

            val file = dest.resolve(name).normalize()
            if (!file.startsWith(destCanonical)) continue // 防路径穿越

            when (typeFlag) {
                '5'.code -> {
                    file.mkdirs()
                    applyMode(file, mode)
                }
                '0'.code, '\u0000'.code, '7'.code -> { // 普通文件 / 硬链接占位
                    file.parentFile?.mkdirs()
                    var written = 0L
                    FileOutputStream(file).use { out ->
                        while (written < size) {
                            val toRead = minOf(buf.size, (size - written).toInt())
                            val r = input.read(buf, 0, toRead)
                            if (r < 0) break
                            out.write(buf, 0, r)
                            written += r
                        }
                        totalOut += written
                        progress?.invoke(totalOut, -1)
                    }
                    applyMode(file, mode)
                    skipPadding(input, size)   // 关键：不对齐会导致后续块头错位
                }
                '2'.code -> { // 符号链接：目标在头部 linkname 字段，不是数据块
                    file.parentFile?.mkdirs()
                    if (linkName.isNotEmpty()) {
                        try {
                            file.delete()
                            Files.createSymbolicLink(file.toPath(), Paths.get(linkName))
                        } catch (_: Exception) {
                            // Android 私有目录允许建链接；失败时忽略（proot 会自动补）
                        }
                    }
                    if (size > 0) input.skip(size)
                    skipPadding(input, size)
                }
                '1'.code -> { // 硬链接：优先建硬链接，失败退回复制
                    file.parentFile?.mkdirs()
                    if (linkName.isNotEmpty()) {
                        val src = dest.resolve(linkName).normalize()
                        if (src.startsWith(destCanonical) && src.exists()) {
                            try {
                                Files.createLink(file.toPath(), src.toPath())
                            } catch (_: Exception) {
                                try { Files.copy(src.toPath(), file.toPath()) } catch (_: Exception) { }
                            }
                        }
                    }
                    if (size > 0) input.skip(size)
                    skipPadding(input, size)
                }
                else -> {
                    // '3'/'4'/'6'（字符/块设备、FIFO）在 proot 中由 bind 提供，跳过数据块
                    if (size > 0) input.skip(size)
                    skipPadding(input, size)
                }
            }
        }
        return totalOut
    }

    /**
     * 按 tar 头部记录的八进制权限位设置 POSIX 权限。
     * setExecutable 等 File API 只区分 rwx 三组，无法精确表达 4755 之类，
     * 这里直接用 Files.setPosixFilePermissions（API 26+，与 minSdk 一致）。
     */
    private fun applyMode(f: File, mode: Int) {
        try {
            val perms = HashSet<java.nio.file.attribute.PosixFilePermission>(9)
            val P = java.nio.file.attribute.PosixFilePermission::class.java
            fun put(bit: Int, name: String) {
                if (mode and bit != 0) perms.add(
                    java.nio.file.attribute.PosixFilePermission.valueOf(name)
                )
            }
            put(0b100000000, "OWNER_READ"); put(0b010000000, "OWNER_WRITE"); put(0b001000000, "OWNER_EXECUTE")
            put(0b000100000, "GROUP_READ"); put(0b000010000, "GROUP_WRITE"); put(0b000001000, "GROUP_EXECUTE")
            put(0b000000100, "OTHERS_READ"); put(0b000000010, "OTHERS_WRITE"); put(0b000000001, "OTHERS_EXECUTE")
            java.nio.file.Files.setPosixFilePermissions(f.toPath(), perms)
        } catch (e: Exception) {
            // 部分文件系统不支持 POSIX 权限（如 FAT），退化为 File API
            try {
                f.setReadable(true, false)
                if (mode and 0b000000010 != 0) f.setWritable(true, false)
                if (mode and 0b001000000 != 0) f.setExecutable(true, false)
            } catch (_: Exception) { }
        }
    }

    /** 跳过 tar 条目的 512 字节对齐填充（数据区长度非 512 整数倍时存在）。 */
    private fun skipPadding(input: InputStream, size: Long) {
        var left = (512 - (size % 512)) % 512
        val junk = ByteArray(512)
        while (left > 0) {
            val r = input.read(junk, 0, left.toInt())
            if (r < 0) return
            left -= r
        }
    }

    private fun readFully(input: InputStream, n: Int): ByteArray? {
        val out = ByteArray(n)
        var read = 0
        while (read < n) {
            val r = input.read(out, read, n - read)
            if (r < 0) return if (read == 0) null else out.copyOf(read)
            read += r
        }
        return out
    }

    private fun readFully(input: InputStream, into: ByteArray) {
        var read = 0
        while (read < into.size) {
            val r = input.read(into, read, into.size - read)
            if (r < 0) break
            read += r
        }
    }
}
