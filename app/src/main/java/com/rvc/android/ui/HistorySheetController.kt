package com.rvc.android.ui

import android.content.Context
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.ImageButton
import android.widget.TextView
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.rvc.android.R

/**
 * 作品历史 BottomSheet（对应原 HistoryActivity 的完整功能：试听、导出、删除与空间显示）。
 */
class HistorySheetController(
    private val context: Context,
    private val callbacks: HistoryCallbacks
) {
    private var dialog: BottomSheetDialog? = null
    private var adapter: HistoryAdapter? = null
    private var tvEmpty: TextView? = null
    private var tvStorage: TextView? = null

    /** sheet 当前是否还在屏幕上（没被返回键/手势划掉）。 */
    fun isShowing(): Boolean = dialog?.isShowing == true

    fun show(items: List<HistoryItemUi>, storageLabel: String) {
        // 已经开着就原地刷新，不许再叠一层。
        // 原来每次 show() 都新建 BottomSheetDialog，旧 dialog 只被覆盖引用、
        // 从没 dismiss()，于是删一条作品就多一层历史页。
        if (isShowing()) {
            updateItems(items)
            tvStorage?.text = storageLabel
            return
        }

        val sheet = BottomSheetDialog(context)
        val view = LayoutInflater.from(context).inflate(R.layout.sheet_rvc_history, null)
        sheet.setContentView(view)

        tvStorage = view.findViewById(R.id.rvc_sheet_history_storage)
        tvEmpty = view.findViewById(R.id.rvc_tv_history_empty)
        val rv = view.findViewById<RecyclerView>(R.id.rvc_rv_history)
        rv.layoutManager = LinearLayoutManager(context)
        adapter = HistoryAdapter(items.toMutableList(), callbacks)
        rv.adapter = adapter

        tvStorage?.text = storageLabel
        tvEmpty?.visibility = if (items.isEmpty()) View.VISIBLE else View.GONE
        dialog = sheet
        sheet.show()
    }

    fun updateItems(items: List<HistoryItemUi>) {
        adapter?.replaceAll(items)
        tvEmpty?.visibility = if (items.isEmpty()) View.VISIBLE else View.GONE
    }

    fun dismiss() {
        dialog?.dismiss()
    }

    private class HistoryAdapter(
        private val data: MutableList<HistoryItemUi>,
        private val callbacks: HistoryCallbacks
    ) : RecyclerView.Adapter<HistoryAdapter.VH>() {

        class VH(v: View) : RecyclerView.ViewHolder(v) {
            val tvTitle: TextView = v.findViewById(R.id.rvc_item_history_title)
            val tvMeta: TextView = v.findViewById(R.id.rvc_item_history_meta)
            val btnPlay: ImageButton = v.findViewById(R.id.rvc_item_history_play)
            val btnDownload: ImageButton = v.findViewById(R.id.rvc_item_history_download)
            val btnDelete: ImageButton = v.findViewById(R.id.rvc_item_history_delete)
        }

        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): VH {
            val v = LayoutInflater.from(parent.context).inflate(R.layout.item_rvc_history, parent, false)
            return VH(v)
        }

        override fun onBindViewHolder(holder: VH, position: Int) {
            val item = data[position]
            holder.tvTitle.text = item.outputFilename
            holder.tvMeta.text = "${item.modelName} · ${item.summary}"
            holder.btnPlay.setOnClickListener { callbacks.onPlayHistory(item) }
            holder.btnDownload.setOnClickListener { callbacks.onDownloadHistory(item) }
            holder.btnDelete.setOnClickListener { callbacks.onDeleteHistory(item) }
        }

        override fun getItemCount(): Int = data.size

        fun replaceAll(newItems: List<HistoryItemUi>) {
            data.clear()
            data.addAll(newItems)
            notifyDataSetChanged()
        }
    }
}
