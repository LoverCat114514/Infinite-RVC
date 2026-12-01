package com.rvc.android.ui

import android.media.MediaPlayer
import java.io.File
import java.io.RandomAccessFile

/**
 * 简易播放器封装：同一时刻只播一个文件，切歌自动停旧的。
 *
 * 关键点（都是踩过的坑）：
 *  1. 用 prepareAsync 而不是 prepare —— 大文件在主线程同步准备会卡住界面，
 *     用户看到的就是"点了没反应"。
 *  2. 必须挂 OnCompletion / OnError 回调 —— 否则播完按钮永远停在"停止"，
 *     出错时也毫无提示，观感同样是"点了没反应"。
 *  3. 播放前先校验 WAV 头 —— 下载被截断的文件头里声明的长度大于实际字节数，
 *     MediaPlayer 会播一小段就停，这正是"播放一下就停"的原因。
 */
object AudioPlayer {

    private var player: MediaPlayer? = null
    private var currentPath: String? = null

    /** 播放状态回调：playing=是否正在播放，error=失败原因（成功时为 null）。 */
    fun interface Listener {
        fun onState(playing: Boolean, error: String?)
    }

    /** 播放/停止切换。回调在主线程。 */
    fun toggle(file: File, listener: Listener? = null) {
        val path = file.absolutePath
        if (currentPath == path && player?.isPlaying == true) {
            stop()
            listener?.onState(false, null)
            return
        }
        stop()

        val problem = validate(file)
        if (problem != null) {
            listener?.onState(false, problem)
            return
        }

        try {
            val mp = MediaPlayer()
            player = mp
            currentPath = path
            mp.setOnPreparedListener {
                try {
                    it.start()
                    listener?.onState(true, null)
                } catch (e: Exception) {
                    stop()
                    listener?.onState(false, "播放失败：${e.message}")
                }
            }
            mp.setOnCompletionListener {
                stop()
                listener?.onState(false, null)
            }
            mp.setOnErrorListener { _, what, extra ->
                stop()
                listener?.onState(false, "播放出错（$what/$extra）")
                true
            }
            mp.setDataSource(path)
            mp.prepareAsync()
        } catch (e: Exception) {
            stop()
            listener?.onState(false, "无法播放：${e.message}")
        }
    }

    fun stop() {
        try {
            player?.stop()
        } catch (_: Exception) {
        }
        try {
            player?.release()
        } catch (_: Exception) {
        }
        player = null
        currentPath = null
    }

    fun isPlaying(file: File): Boolean =
        currentPath == file.absolutePath && player?.isPlaying == true

    /**
     * 播放前体检。返回 null 表示可以播，否则返回给用户看的原因。
     *
     * WAV 的 RIFF 头里写着 data 段的长度；下载被截断时文件实际字节数会小于
     * 头里声明的值，此时播放器播到真实末尾就停，表现为"播放一下就停"。
     */
    fun validate(file: File): String? {
        if (!file.exists()) return "文件不存在"
        val len = file.length()
        if (len < 1024) return "文件损坏（仅 $len 字节）"

        val ext = file.extension.lowercase()
        if (ext != "wav") return null

        return try {
            RandomAccessFile(file, "r").use { raf ->
                val head = ByteArray(12)
                raf.readFully(head)
                val riff = String(head, 0, 4, Charsets.US_ASCII)
                val wave = String(head, 8, 4, Charsets.US_ASCII)
                if (riff != "RIFF" || wave != "WAVE") {
                    return "不是有效的 WAV 文件（可能是下载不完整）"
                }
                // 顺着 chunk 找 data 段，读出它声明的长度
                var declared = -1L
                var pos = 12L
                val chunkHead = ByteArray(8)
                while (pos + 8 <= len) {
                    raf.seek(pos)
                    raf.readFully(chunkHead)
                    val id = String(chunkHead, 0, 4, Charsets.US_ASCII)
                    val size = (chunkHead[4].toLong() and 0xFF) or
                        ((chunkHead[5].toLong() and 0xFF) shl 8) or
                        ((chunkHead[6].toLong() and 0xFF) shl 16) or
                        ((chunkHead[7].toLong() and 0xFF) shl 24)
                    if (id == "data") {
                        declared = size
                        break
                    }
                    pos += 8 + size + (size and 1L)
                }
                if (declared > 0 && declared > len) {
                    "音频不完整（头声明 $declared 字节，实际只有 $len 字节），请重新下载"
                } else {
                    null
                }
            }
        } catch (e: Exception) {
            "文件读取失败：${e.message}"
        }
    }
}
