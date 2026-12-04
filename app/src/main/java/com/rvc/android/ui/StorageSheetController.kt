package com.rvc.android.ui

import android.content.Context
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.bottomsheet.BottomSheetBehavior
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.google.android.material.button.MaterialButton
import com.rvc.android.R
import com.rvc.android.env.StorageAudit
import java.util.Locale

/**
 * 存储明细 BottomSheet。
 *
 * 设置页原来只显示两个数字（上传缓存 / 成品输出），而这个 App 真正的占用大头
 * 都在别处：rootfs 解包后 1.2GB、Python 后端代码、每个模型导出的 ONNX 加速图
 * （约 105MB/个）、各种下载中转。
 * 用户看到「总共 3GB」但存储里少了几 GB，就是因为这些全没显示。
 *
 * 这里把 `rvc-env/` 下每个子目录都量出来，按占用排序，标明能不能删。
 * `models/` 里的 `.onnx` 会单独成条 —— 它是 App 自己导出的可重建产物，
 * 混在「声音模型」里既看不见也删不掉。
 */
class StorageSheetController(
    private val context: Context,
    private val callbacks: Callbacks,
) {

    interface Callbacks {
        /** 请求重新扫描（后台线程），完成后调 [update]。 */
        fun onRefreshStorage()

        /** 用户点了某一项的清理按钮。 */
        fun onDeleteStorageEntry(entry: StorageAudit.Entry)

        /** 清理全部缓存。 */
        fun onClearAllCache()

        /** 用户把自己的模型/成品删了之后，页面数据要整体刷新。 */
        fun onStorageChanged()

        /** 面板关闭，调用方要把持有的引用置空，否则下次打不开。 */
        fun onClosed()
    }

    private var dialog: BottomSheetDialog? = null
    private var adapter: StorageAdapter? = null
    private var tvTotal: TextView? = null
    private var tvSummary: TextView? = null

    fun show() {
        val sheet = BottomSheetDialog(context)
        val view = LayoutInflater.from(context).inflate(R.layout.sheet_rvc_storage, null)
        sheet.setContentView(view)

        tvTotal = view.findViewById(R.id.rvc_sheet_storage_total)
        tvSummary = view.findViewById(R.id.rvc_sheet_storage_summary)

        val rv = view.findViewById<RecyclerView>(R.id.rvc_sheet_storage_list)
        rv.layoutManager = LinearLayoutManager(context)
        adapter = StorageAdapter(mutableListOf()) { entry -> callbacks.onDeleteStorageEntry(entry) }
        rv.adapter = adapter

        view.findViewById<MaterialButton>(R.id.rvc_sheet_btn_clear_cache).setOnClickListener {
            callbacks.onClearAllCache()
        }
        view.findViewById<MaterialButton>(R.id.rvc_sheet_btn_storage_refresh).setOnClickListener {
            tvSummary?.text = "正在统计…"
            callbacks.onRefreshStorage()
        }

        // 列表可能很长（十几项），直接展开到 80% 高度，别让用户先拖一下
        sheet.setOnShowListener {
            val sheetView = sheet.findViewById<View>(com.google.android.material.R.id.design_bottom_sheet)
            sheetView?.let {
                val behavior = BottomSheetBehavior.from(it)
                val height = (context.resources.displayMetrics.heightPixels * 0.82).toInt()
                it.layoutParams.height = height
                behavior.state = BottomSheetBehavior.STATE_EXPANDED
            }
        }

        sheet.setOnDismissListener {
            dialog = null
            adapter = null
            callbacks.onClosed()
        }

        dialog = sheet
        sheet.show()
        callbacks.onRefreshStorage()
    }

    fun dismiss() {
        dialog?.dismiss()
        dialog = null
        adapter = null
    }

    /** 扫描完成，刷新列表。 */
    fun update(entries: List<StorageAudit.Entry>) {
        val total = StorageAudit.total(entries)
        val reclaimable = StorageAudit.reclaimable(entries)
        tvTotal?.text = formatBytes(total)
        tvSummary?.text = if (entries.isEmpty()) {
            "还没有任何数据"
        } else {
            "共 ${entries.size} 项 · 可清理 ${formatBytes(reclaimable)}（缓存与可重建内容）"
        }
        adapter?.replaceAll(entries)
    }

    private class StorageAdapter(
        private val data: MutableList<StorageAudit.Entry>,
        private val onDelete: (StorageAudit.Entry) -> Unit,
    ) : RecyclerView.Adapter<StorageAdapter.VH>() {

        class VH(v: View) : RecyclerView.ViewHolder(v) {
            val label: TextView = v.findViewById(R.id.rvc_item_storage_label)
            val size: TextView = v.findViewById(R.id.rvc_item_storage_size)
            val detail: TextView = v.findViewById(R.id.rvc_item_storage_detail)
            val action: MaterialButton = v.findViewById(R.id.rvc_item_storage_action)
        }

        fun replaceAll(items: List<StorageAudit.Entry>) {
            data.clear()
            data.addAll(items)
            notifyDataSetChanged()
        }

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
            val v = LayoutInflater.from(parent.context)
                .inflate(R.layout.item_rvc_storage, parent, false)
            return VH(v)
        }

        override fun getItemCount(): Int = data.size

        override fun onBindViewHolder(holder: VH, position: Int) {
            val e = data[position]
            holder.label.text = e.label
            holder.size.text = formatBytes(e.bytes)
            val files = if (e.files > 1) " · ${e.files} 个文件" else ""
            holder.detail.text = e.detail + files

            // 用户数据（模型/成品）不给删：误删无法恢复，只能自己从系统
            // 文件管理器里处理。运行时环境给删但文案要警告。
            when (e.mode) {
                StorageAudit.Mode.USER_DATA -> {
                    holder.action.text = "保留"
                    holder.action.isEnabled = false
                    holder.action.alpha = 0.4f
                }
                StorageAudit.Mode.RUNTIME -> {
                    holder.action.text = "重置"
                    holder.action.isEnabled = true
                    holder.action.alpha = 1f
                }
                StorageAudit.Mode.CACHE -> {
                    holder.action.text = "清理"
                    holder.action.isEnabled = true
                    holder.action.alpha = 1f
                }
            }
            holder.action.setOnClickListener { onDelete(e) }
        }
    }

    companion object {
        fun formatBytes(bytes: Long): String {
            if (bytes <= 0) return "0 MB"
            val kb = bytes / 1024.0
            val mb = kb / 1024.0
            return when {
                mb >= 1024.0 -> String.format(Locale.US, "%.2f GB", mb / 1024.0)
                mb >= 1.0 -> String.format(Locale.US, "%.1f MB", mb)
                else -> String.format(Locale.US, "%.0f KB", kb)
            }
        }
    }
}
