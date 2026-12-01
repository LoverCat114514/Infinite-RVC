package com.rvc.android.ui.widget

import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.util.AttributeSet
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.FrameLayout
import android.widget.TextView
import android.widget.Toast
import androidx.core.content.FileProvider
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.rvc.android.R
import com.rvc.android.log.LogStore
import com.rvc.android.log.LogStore.Channel
import java.io.File

/**
 * 安装日志控制台（RecyclerView 版）。
 *
 * 为什么从 TextView 换成 RecyclerView：
 *
 *  1. 旧实现每次追加都 `text.text = 整个 Spannable`，3000 行时等于每行都拷贝
 *     一份 24 万字符的文本并触发全量 measure/layout。apt install 输出 1700+ 行，
 *     主线程被这种 O(n) 操作按行灌满 → 界面冻死，切后台回来黑屏。
 *     RecyclerView 里追加一条是 O(1)：新建一个 item，其它 item 不动。
 *  2. 布局只发生在可见项上，内存与日志总量无关（配合 [MAX_LINES] 上限）。
 *  3. 滚动与"跟随最新"不再互相打架：跟随用 scrollToPosition，不再用
 *     fullScroll —— 后者会 requestChildFocus，把视图拽回内容顶部
 *     （这就是"划到下面就弹回顶头"的原因）。
 *
 * 日志数据本身放在 [LogStore]，本控件只是它的一个视图；界面重建后
 * 重新订阅即可拿回全部历史。
 */
class LogConsole @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyle: Int = 0,
) : FrameLayout(context, attrs, defStyle) {

    private val list: RecyclerView
    private val followTag: TextView
    private val adapter = LineAdapter()
    private var store: Channel = LogStore.install
    private val layoutManager: LinearLayoutManager

    /** 视图侧保留的行（与 LogStore 同步，但独立裁剪，避免无限增长）。 */
    private val lines = ArrayList<String>(1024)

    private var follow = true

    /** 是否已订阅 LogStore。 */
    private var attached = false

    /** 已显示的绝对行号上界：小于它的行都已在列表里，用于回放/增量去重。 */
    private var appliedUpTo = 0L

    private val storeListener = LogStore.Listener { startIndex, batch ->
        onBatch(startIndex, batch)
    }

    init {
        LayoutInflater.from(context).inflate(R.layout.widget_log_console, this, true)
        list = findViewById(R.id.logList)
        followTag = findViewById(R.id.logFollowTag)

        layoutManager = LinearLayoutManager(context).apply {
            stackFromEnd = true   // 新行从底部堆上来，跟随最新时不需要滚动补偿
        }
        list.layoutManager = layoutManager
        list.adapter = adapter
        list.itemAnimator = null            // 日志追加不需要动画，省掉这层开销
        list.setHasFixedSize(false)
        list.overScrollMode = View.OVER_SCROLL_NEVER

        followTag.visibility = View.GONE
        followTag.setOnClickListener {
            follow = true
            followTag.visibility = View.GONE
            scrollToBottom()
        }

        list.addOnScrollListener(object : RecyclerView.OnScrollListener() {
            override fun onScrolled(rv: RecyclerView, dx: Int, dy: Int) {
                if (lines.isEmpty()) return
                // stackFromEnd=true 时，最后一个可见项就是"最新"
                val last = layoutManager.findLastVisibleItemPosition()
                val atBottom = last >= lines.size - 2
                if (!atBottom && follow) {
                    follow = false
                    followTag.visibility = View.VISIBLE
                } else if (atBottom && !follow) {
                    follow = true
                    followTag.visibility = View.GONE
                }
            }
        })

        findViewById<TextView>(R.id.btnLogCopy).setOnClickListener { copyAll() }
        findViewById<TextView>(R.id.btnLogShare).setOnClickListener { shareAll() }
    }

    // ==================== 订阅生命周期 ====================

    /** 绑定日志通道（必须在 [attach] 之前调用）。 */
    fun bind(channel: Channel) {
        if (attached) detach()
        store = channel
        lines.clear()
        appliedUpTo = 0L
        adapter.notifyDataSetChanged()
    }

    /** 开始接收日志。重复调用安全。 */
    fun attach() {
        if (attached) return
        attached = true
        store.addListener(storeListener)
    }

    /** 停止接收。界面退到后台时必须调用，否则后台持续刷 UI 会拖死主线程。 */
    fun detach() {
        if (!attached) return
        attached = false
        store.removeListener(storeListener)
    }

    // ==================== 数据 ====================

    /**
     * 收到一批行（主线程）。
     *
     * 一次性 notifyItemRangeInserted，避免逐条 notify 触发多次布局。
     *
     * 去重：LogStore 的"回放全量"与"增量刷新"可能交错到达，
     * 两边都带绝对行号，这里只接收 [appliedUpTo, ...) 的部分。
     */
    private fun onBatch(startIndex: Long, batch: List<String>) {
        if (batch.isEmpty()) return

        val begin = (appliedUpTo - startIndex).coerceAtLeast(0L).toInt()
        if (begin >= batch.size) return   // 整批都是旧的

        val fresh = if (begin == 0) batch else batch.subList(begin, batch.size)
        val inserted = fresh.size
        if (inserted == 0) return

        val start = lines.size
        lines.addAll(fresh)
        appliedUpTo = startIndex + batch.size
        adapter.notifyItemRangeInserted(start, inserted)

        trimIfNeeded()

        if (follow) scrollToBottom()
    }

    /**
     * 超上限时成块丢弃最旧的行。
     *
     * 逐行丢会让内容每行都整体上移，观感是在跳；成块丢只在跨过阈值时发生一次。
     */
    private fun trimIfNeeded() {
        if (lines.size <= MAX_LINES) return
        val drop = lines.size - MAX_LINES + DROP_CHUNK
        if (drop <= 0) return
        lines.subList(0, drop).clear()
        adapter.notifyItemRangeRemoved(0, drop)
    }

    private fun scrollToBottom() {
        if (lines.isEmpty()) return
        // 纯滚动定位，不碰焦点（fullScroll 会 requestChildFocus 并拽回顶部）
        list.scrollToPosition(lines.size - 1)
    }

    fun clear() {
        lines.clear()
        appliedUpTo = 0L
        adapter.notifyDataSetChanged()
        follow = true
        followTag.visibility = View.GONE
    }

    // ==================== 复制 / 导出 ====================

    fun copyAll() {
        val ch = store
        val content = ch.snapshot()
        if (content.isBlank()) {
            toast("暂无日志可复制")
            return
        }
        try {
            val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
            cm.setPrimaryClip(ClipData.newPlainText("rvc-log", content))
            toast("已复制 ${ch.lineCount()} 行日志")
        } catch (e: Exception) {
            toast("复制失败：${e.message}")
        }
    }

    fun shareAll() {
        val ch = store
        val content = ch.snapshot()
        if (content.isBlank()) {
            toast("暂无日志可导出")
            return
        }
        try {
            val dir = File(context.cacheDir, "share").apply { mkdirs() }
            val stamp = java.text.SimpleDateFormat("MMdd-HHmm", java.util.Locale.US)
                .format(java.util.Date())
            val f = File(dir, "rvc-install-$stamp.log")
            f.writeText(content)

            val uri = FileProvider.getUriForFile(
                context, "${context.packageName}.fileprovider", f
            )
            val i = Intent(Intent.ACTION_SEND).apply {
                type = "text/plain"
                putExtra(Intent.EXTRA_STREAM, uri)
                putExtra(Intent.EXTRA_SUBJECT, "RVC 安装日志")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            context.startActivity(
                Intent.createChooser(i, "导出日志")
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            )
        } catch (e: Exception) {
            toast("导出失败：${e.message}")
        }
    }

    private fun toast(msg: String) = Toast.makeText(context, msg, Toast.LENGTH_SHORT).show()

    // ==================== 适配器 ====================

    private inner class LineAdapter : RecyclerView.Adapter<LineHolder>() {

        override fun getItemCount(): Int = lines.size

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): LineHolder {
            val v = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_log_line, parent, false)
            return LineHolder(v)
        }

        override fun onBindViewHolder(holder: LineHolder, position: Int) {
            holder.bind(lines[position])
        }
    }

    private class LineHolder(view: View) : RecyclerView.ViewHolder(view) {
        private val text: TextView = view as TextView

        fun bind(line: String) {
            text.text = line
            text.setTextColor(colorFor(line))
        }
    }

    private companion object {
        const val MAX_LINES = 5000
        const val DROP_CHUNK = 1000

        /** 按内容着色。抽成静态方法，避免每行都捕获外部类。 */
        fun colorFor(line: String): Int = when {
            line.contains("[error]", true) || line.contains("错误", true) ||
                line.contains("失败", true) || line.contains("Exception", true) ->
                0xFFFF7B72.toInt()

            line.contains("[warn]", true) || line.contains("警告", true) ->
                0xFFE3B341.toInt()

            line.contains("[ok]", true) || line.contains("完成", true) ||
                line.contains("成功", true) ->
                0xFF56D364.toInt()

            line.startsWith(">>>") -> 0xFF79C0FF.toInt()
            line.startsWith("<<<") -> 0xFF8B949E.toInt()
            else -> 0xFFC8E6D9.toInt()
        }
    }
}
