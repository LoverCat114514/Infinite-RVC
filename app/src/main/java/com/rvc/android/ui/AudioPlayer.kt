package com.rvc.android.ui

import android.media.MediaPlayer
import android.os.Handler
import android.os.Looper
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
 *  4. 必须自己起定时器把播放位置推给界面。MediaPlayer 不提供位置回调，
 *     只给 seekTo 而不轮询位置，SeekBar 就永远停在 0 —— 用户拖到一半，
 *     下一次刷新又被拽回去，观感就是"拖动无反应"。
 */
object AudioPlayer {

    private var player: MediaPlayer? = null
    private var currentPath: String? = null
    private var durationMs: Int = 0

    private val main = Handler(Looper.getMainLooper())
    private var ticker: Runnable? = null

    /**
     * 播放状态回调。
     *
     * @param playing  是否正在播放
     * @param error    失败原因（成功时为 null）
     * @param position 当前播放位置（毫秒）；0 表示停在开头
     * @param duration 总时长（毫秒）；未知时为 0
     */
    fun interface Listener {
        fun onState(playing: Boolean, error: String?, position: Int, duration: Int)
    }

    /**
     * 播放/暂停切换。回调在主线程。
     *
     * 暂停不销毁 MediaPlayer —— 一销毁位置和时长就丢了，SeekBar 的 max 被清成 0，
     * 暂停之后连拖都拖不动（这正是"进度条拖动无反应"的一半原因）。
     */
    fun toggle(file: File, listener: Listener? = null) {
        val path = file.absolutePath
        val cur = player
        if (currentPath == path && cur != null) {
            val playing = try {
                cur.isPlaying
            } catch (_: Exception) {
                false
            }
            if (playing) {
                try {
                    cur.pause()
                } catch (_: Exception) {
                }
                stopTicker()
                val pos = try {
                    cur.currentPosition
                } catch (_: Exception) {
                    0
                }
                listener?.onState(false, null, pos, durationMs)
            } else {
                try {
                    cur.start()
                    val pos = try {
                        cur.currentPosition
                    } catch (_: Exception) {
                        0
                    }
                    listener?.onState(true, null, pos, durationMs)
                    startTicker(listener)
                } catch (e: Exception) {
                    stop()
                    listener?.onState(false, "播放失败：${e.message}", 0, 0)
                }
            }
            return
        }
        stop()

        val problem = validate(file)
        if (problem != null) {
            listener?.onState(false, problem, 0, 0)
            return
        }

        try {
            val mp = MediaPlayer()
            player = mp
            currentPath = path
            mp.setOnPreparedListener {
                durationMs = try {
                    it.duration.coerceAtLeast(0)
                } catch (_: Exception) {
                    0
                }
                try {
                    it.start()
                    listener?.onState(true, null, 0, durationMs)
                    startTicker(listener)
                } catch (e: Exception) {
                    stop()
                    listener?.onState(false, "播放失败：${e.message}", 0, 0)
                }
            }
            mp.setOnCompletionListener {
                stop()
                listener?.onState(false, null, 0, 0)
            }
            mp.setOnErrorListener { _, what, extra ->
                stop()
                listener?.onState(false, "播放出错（$what/$extra）", 0, 0)
                true
            }
            mp.setDataSource(path)
            mp.prepareAsync()
        } catch (e: Exception) {
            stop()
            listener?.onState(false, "无法播放：${e.message}", 0, 0)
        }
    }

    /**
     * 跳到指定毫秒。
     *
     * @param autoPlay true 时跳完立即播放；false 时只定位，等用户自己点播放。
     *   拖动进度条不该自动出声 —— 用户只是想知道拖到哪了。
     */
    fun seekTo(file: File, ms: Int, listener: Listener? = null, autoPlay: Boolean = true) {
        val mp = player
        if (mp == null || currentPath != file.absolutePath) {
            // 还没加载过这个文件：准备好后跳到目标位置
            val problem = validate(file)
            if (problem != null) {
                listener?.onState(false, problem, 0, 0)
                return
            }
            try {
                val p = MediaPlayer()
                player = p
                currentPath = file.absolutePath
                p.setOnPreparedListener {
                    durationMs = try {
                        it.duration.coerceAtLeast(0)
                    } catch (_: Exception) {
                        0
                    }
                    try {
                        it.seekTo(ms)
                        if (autoPlay) {
                            it.start()
                            listener?.onState(true, null, ms, durationMs)
                            startTicker(listener)
                        } else {
                            listener?.onState(false, null, ms, durationMs)
                        }
                    } catch (e: Exception) {
                        stop()
                        listener?.onState(false, "播放失败：${e.message}", 0, 0)
                    }
                }
                p.setOnCompletionListener {
                    stop()
                    listener?.onState(false, null, 0, 0)
                }
                p.setOnErrorListener { _, what, extra ->
                    stop()
                    listener?.onState(false, "播放出错（$what/$extra）", 0, 0)
                    true
                }
                p.setDataSource(file.absolutePath)
                p.prepareAsync()
            } catch (e: Exception) {
                stop()
                listener?.onState(false, "无法播放：${e.message}", 0, 0)
            }
            return
        }

        try {
            mp.seekTo(ms.coerceAtLeast(0))
            val playing = try {
                mp.isPlaying
            } catch (_: Exception) {
                false
            }
            if (playing && !autoPlay) {
                try {
                    mp.pause()
                    stopTicker()
                } catch (_: Exception) {
                }
            }
            listener?.onState(playing && autoPlay, null, ms, durationMs)
        } catch (e: Exception) {
            listener?.onState(false, "跳转失败：${e.message}", 0, durationMs)
        }
    }

    /** 当前已加载文件的时长（毫秒），未知为 0。 */
    fun duration(): Int = durationMs

    /**
     * 不播放、只读时长。
     *
     * 这一步是「拖动进度条没反应」的根因：SeekBar 的 max 为 0 时滑块根本
     * 不可拖（progress 恒等于 0），而之前只有点过播放、MediaPlayer 准备完成
     * 才会把 max 设上。导入音频后从没播过，max 就一直是 0。
     */
    fun probeDuration(file: File): Int {
        if (!file.exists()) return 0
        val mmr = android.media.MediaMetadataRetriever()
        return try {
            mmr.setDataSource(file.absolutePath)
            val ms = mmr.extractMetadata(android.media.MediaMetadataRetriever.METADATA_KEY_DURATION)
                ?.toLongOrNull() ?: 0L
            ms.coerceIn(0L, Int.MAX_VALUE.toLong()).toInt()
        } catch (_: Exception) {
            0
        } finally {
            try {
                mmr.release()
            } catch (_: Exception) {
            }
        }
    }

    private fun startTicker(listener: Listener?) {
        stopTicker()
        if (listener == null) return
        val r = object : Runnable {
            override fun run() {
                val mp = player ?: return
                val pos = try {
                    mp.currentPosition
                } catch (_: Exception) {
                    return
                }
                val playing = try {
                    mp.isPlaying
                } catch (_: Exception) {
                    false
                }
                listener.onState(playing, null, pos, durationMs)
                if (playing) main.postDelayed(this, 250L)
            }
        }
        ticker = r
        main.postDelayed(r, 250L)
    }

    private fun stopTicker() {
        ticker?.let { main.removeCallbacks(it) }
        ticker = null
    }

    /** 彻底停止并释放。切文件、切页面时用。 */
    fun stop() {
        stopTicker()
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
        durationMs = 0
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
