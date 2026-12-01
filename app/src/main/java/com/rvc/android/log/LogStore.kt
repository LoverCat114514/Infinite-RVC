package com.rvc.android.log

import android.os.Handler
import android.os.Looper
import java.util.concurrent.CopyOnWriteArrayList

/**
 * 进程级日志中枢。
 *
 * 为什么需要它：
 *
 *  旧实现里，bootstrap 每输出一行，就沿「EnvManager → Listener → runOnUiThread →
 *  TextView.text = 整个 Spannable」这条链同步刷一次。apt install 实测 1723 行，
 *  密集时每秒十几行，每行都要把几千行文本整体重新布局，主线程被彻底占满
 *  （退到后台还在刷，导致切回来黑屏）。
 *
 * 这里做三件事：
 *  1. **合并**：任意线程 append，先进 pending 队列；主线程每 [Channel.FLUSH_MS] 毫秒
 *     一次性把整批交给监听者。1700 行 → 约 30 次回调，而不是 1700 次。
 *  2. **脱离界面存活**：日志存在这里，不依赖 Activity/View 是否还在。
 *     界面重建（转屏、切后台被回收）后重新订阅即可恢复。
 *  3. **分通道**：环境安装与可选组件安装是两件独立的事，
 *     日志不能混在同一个视图里，否则用户没法判断当前在装什么。
 *
 * 线程模型：append 可从任意线程调用；监听回调一定在主线程。
 */
object LogStore {

    /** 环境安装主流程。 */
    val install = Channel("install", maxLines = 5000)

    /** 可选组件安装（如 praat-parselmouth）。量小，上限放宽即可。 */
    val optional = Channel("optional", maxLines = 3000)

    /**
     * 一个独立的日志通道。
     *
     * [startIndex] 是本批第一行的**全局绝对行号**（从 0 开始，丢弃头部也不会回退）。
     * 监听者据此跳过已经显示过的行。
     */
    fun interface Listener {
        fun onLines(startIndex: Long, lines: List<String>)
    }

    class Channel(
        val name: String,
        private val maxLines: Int,
        private val dropChunk: Int = maxLines / 5,
    ) {
        private val all = ArrayList<String>(maxLines + dropChunk)
        private val pending = ArrayList<String>(256)
        private val listeners = CopyOnWriteArrayList<Listener>()
        private val lock = Any()

        /** 已被丢弃的行数。全局行号 = baseOffset + 在 all 中的下标。 */
        private var baseOffset = 0L

        /** 已写入的总行数。 */
        private var totalWritten = 0L

        private val main = Handler(Looper.getMainLooper())
        private var flushScheduled = false
        private val flushTask = Runnable { flush() }

        /** 追加一行。任意线程可调。 */
        fun append(line: String) {
            var needSchedule = false
            synchronized(lock) {
                pending.add(line)
                all.add(line)
                totalWritten++
                trimLocked()
                if (!flushScheduled) {
                    flushScheduled = true
                    needSchedule = true
                }
            }
            if (needSchedule) main.postDelayed(flushTask, FLUSH_MS)
        }

        /** 一次性追加多行。 */
        fun appendAll(lines: List<String>) {
            if (lines.isEmpty()) return
            var needSchedule = false
            synchronized(lock) {
                for (l in lines) {
                    pending.add(l)
                    all.add(l)
                    totalWritten++
                }
                trimLocked()
                if (!flushScheduled) {
                    flushScheduled = true
                    needSchedule = true
                }
            }
            if (needSchedule) main.postDelayed(flushTask, FLUSH_MS)
        }

        private fun trimLocked() {
            if (all.size <= maxLines + dropChunk) return
            val drop = all.size - maxLines
            all.subList(0, drop).clear()
            baseOffset += drop
        }

        private fun flush() {
            val batch: List<String>
            val startIndex: Long
            synchronized(lock) {
                flushScheduled = false
                if (pending.isEmpty()) return
                batch = ArrayList(pending)
                pending.clear()
                startIndex = totalWritten - batch.size
            }
            for (l in listeners) {
                try {
                    l.onLines(startIndex, batch)
                } catch (_: Exception) {
                }
            }
        }

        /** 订阅。会立刻在主线程回放一次当前全量（带绝对行号）。 */
        fun addListener(listener: Listener) {
            listeners.addIfAbsent(listener)
            val snapshot: List<String>
            val startIndex: Long
            synchronized(lock) {
                if (all.isEmpty()) return
                snapshot = ArrayList(all)
                startIndex = baseOffset
            }
            main.post {
                if (listeners.contains(listener)) listener.onLines(startIndex, snapshot)
            }
        }

        fun removeListener(listener: Listener) {
            listeners.remove(listener)
        }

        /** 完整日志文本，供复制/导出。 */
        fun snapshot(): String {
            val copy = synchronized(lock) { ArrayList(all) }
            return copy.joinToString("\n")
        }

        fun lineCount(): Int = synchronized(lock) { all.size }

        fun clear() {
            synchronized(lock) {
                all.clear()
                pending.clear()
                baseOffset = 0L
                totalWritten = 0L
            }
        }

        private companion object {
            /** 合并窗口：这个间隔内的所有行合并成一次回调。 */
            const val FLUSH_MS = 100L
        }
    }
}
