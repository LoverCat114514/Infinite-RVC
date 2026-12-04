package com.rvc.android.ui

import android.app.AlertDialog
import android.content.Intent
import android.os.Bundle
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.Button
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.rvc.android.R
import com.rvc.android.backend.BackendClient
import com.rvc.android.env.EnvPaths
import com.rvc.android.log.RvcLog
import org.json.JSONObject
import java.io.File
import java.text.SimpleDateFormat
import java.util.Locale

/**
 * 作品历史。
 *
 * 删除语义由用户明确要求：删记录 = 删记录 + 删输出音频 + 删输入副本，三件一起，
 * 不存在"只删记录留文件"的路径 —— 否则占空间且与"清理"诉求矛盾。
 */
class HistoryActivity : AppCompatActivity() {

    private lateinit var list: RecyclerView
    private lateinit var empty: TextView
    private lateinit var usageText: TextView
    private lateinit var cleanOrphans: TextView
    private lateinit var adapter: Adapter
    /** 孤儿成品字节数：不在历史里、也不属于运行中任务的输出文件。 */
    private var orphanBytes = 0L
    private val items = mutableListOf<JSONObject>()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_history)
        setTitle(R.string.history_title)

        list = findViewById(R.id.historyList)
        empty = findViewById(R.id.historyEmpty)
        usageText = findViewById(R.id.historyUsage)
        cleanOrphans = findViewById(R.id.btnCleanOrphans)
        cleanOrphans.setOnClickListener { confirmCleanOrphans() }
        adapter = Adapter()
        list.layoutManager = LinearLayoutManager(this)
        list.adapter = adapter
        load()
    }

    private fun load() {
        Thread {
            val arr = try {
                BackendClient.history()
            } catch (e: Exception) {
                RvcLog.e("history: load failed", e)
                null
            }
            runOnUiThread {
                items.clear()
                if (arr != null) {
                    for (i in 0 until arr.length()) arr.optJSONObject(i)?.let { items.add(it) }
                }
                adapter.notifyDataSetChanged()
                empty.visibility = if (items.isEmpty()) View.VISIBLE else View.GONE
                if (arr == null) toast("读取作品列表失败")
                refreshUsage()
            }
        }.start()
    }

    private fun delete(item: JSONObject) {
        val id = item.optString("id")
        AlertDialog.Builder(this)
            .setTitle(R.string.action_delete)
            .setMessage(R.string.history_delete_confirm)
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.action_delete) { _, _ ->
                Thread {
                    var freed = 0L
                    val err = try {
                        freed = BackendClient.deleteHistory(id)
                        null
                    } catch (e: Exception) {
                        e.message
                    }
                    runOnUiThread {
                        if (err == null) {
                            // 后端已回读磁盘确认文件真的没了才返回成功，
                            // 这里把实测释放量报出来，用户不必猜"到底删掉没有"。
                            toast("已删除，实际释放 ${formatSize(freed)}")
                            load()
                        } else {
                            toast("删除失败：$err")
                        }
                    }
                }.start()
            }
            .show()
    }

    private fun formatSize(bytes: Long): String = when {
        bytes >= 1024L * 1024 * 1024 -> String.format(Locale.US, "%.2f GB", bytes / 1024.0 / 1024 / 1024)
        bytes >= 1024L * 1024 -> String.format(Locale.US, "%.1f MB", bytes / 1024.0 / 1024)
        bytes >= 1024L -> String.format(Locale.US, "%.0f KB", bytes / 1024.0)
        else -> "$bytes B"
    }

    /**
     * 顶部显示后端实测的磁盘占用。
     *
     * 作品数取历史记录条数而不是 outputs 文件数：文件数会把残留分片、
     * 删记录时没删掉的孤儿成品也算进去，用户就会看到"删光了还显示有作品"。
     */
    private fun refreshUsage() {
        Thread {
            val usage = try {
                BackendClient.storageUsage()
            } catch (e: Exception) {
                null
            }
            if (usage == null) return@Thread
            val outputs = usage.optJSONObject("outputs")
            val uploads = usage.optJSONObject("uploads")
            val outBytes = outputs?.optLong("bytes") ?: 0L
            val upBytes = uploads?.optLong("bytes") ?: 0L
            val upCount = uploads?.optInt("audio_count") ?: 0
            val works = usage.optInt("history_count", items.size)
            val orphans = try {
                BackendClient.orphanBytes()
            } catch (e: Exception) {
                0L
            }
            runOnUiThread {
                usageText.text = getString(
                    R.string.history_usage_format, works, formatSize(outBytes), formatSize(upBytes)
                )
                orphanBytes = orphans
                cleanOrphans.visibility = if (orphans > 1024) View.VISIBLE else View.GONE
                if (orphans > 1024) {
                    cleanOrphans.text = "清理残留 ${formatSize(orphans)}"
                }
                // 原声一直占着是用户最直接的困惑点，直接给出去处提示
                if (upBytes > 8L * 1024 * 1024) {
                    usageText.append("\n原声副本 $upCount 个，可在音频管理中清理")
                }
            }
        }.start()
    }

    private fun confirmCleanOrphans() {
        AlertDialog.Builder(this)
            .setTitle(R.string.history_clean_orphans)
            .setMessage("将删除不属于任何作品的残留音频文件（约 ${formatSize(orphanBytes)}），确定吗？")
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.action_delete) { _, _ ->
                Thread {
                    var freed = 0L
                    val err = try {
                        freed = BackendClient.cleanupOrphans()
                        null
                    } catch (e: Exception) {
                        e.message
                    }
                    runOnUiThread {
                        if (err == null) {
                            toast(getString(R.string.history_clean_orphans_done, formatSize(freed)))
                            load()
                        } else {
                            toast("清理失败：$err")
                        }
                    }
                }.start()
            }
            .show()
    }

    /** 导出到 /sdcard/RVC/成品，导出后不删私有原件。 */
    private fun export(item: JSONObject) {
        val name = item.optString("output_file").takeIf { it.isNotEmpty() } ?: run {
            toast("该记录没有可导出的音频"); return
        }
        Thread {
            val err = try {
                val dir = EnvPaths.publicOutputsDir().apply { mkdirs() }
                val dest = File(dir, name)
                BackendClient.downloadResult(name, dest)
                android.media.MediaScannerConnection.scanFile(
                    this, arrayOf(dest.absolutePath), arrayOf("audio/wav"), null
                )
                null
            } catch (e: Exception) {
                e.message
            }
            runOnUiThread {
                if (err == null) toast(getString(R.string.export_success)) else toast("导出失败：$err")
            }
        }.start()
    }

    private fun play(item: JSONObject) {
        val name = item.optString("output_file").takeIf { it.isNotEmpty() } ?: run {
            toast("该记录没有音频"); return
        }
        val file = File(EnvPaths.outputsDir(this), name)
        if (!file.exists()) {
            toast("音频文件已不存在")
            return
        }
        AudioPlayer.toggle(file) { playing, error, _, _ ->
            if (error != null) toast(error) else if (playing) toast("开始播放")
        }
    }

    private fun share(item: JSONObject) {
        val name = item.optString("output_file").takeIf { it.isNotEmpty() } ?: return
        val file = File(EnvPaths.outputsDir(this), name)
        if (!file.exists()) {
            toast("音频文件已不存在")
            return
        }
        try {
            val uri = androidx.core.content.FileProvider.getUriForFile(
                this, "$packageName.fileprovider", file
            )
            val i = Intent(Intent.ACTION_SEND).apply {
                type = "audio/wav"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(i, "分享作品"))
        } catch (e: Exception) {
            toast("分享失败：${e.message}")
        }
    }

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private inner class Adapter : RecyclerView.Adapter<Holder>() {
        override fun onCreateViewHolder(parent: ViewGroup, viewType: Int) =
            Holder(LayoutInflater.from(parent.context).inflate(R.layout.item_history, parent, false))

        override fun getItemCount() = items.size

        override fun onBindViewHolder(holder: Holder, position: Int) = holder.bind(items[position])
    }

    private inner class Holder(view: View) : RecyclerView.ViewHolder(view) {
        private val title: TextView = view.findViewById(R.id.itemTitle)
        private val meta: TextView = view.findViewById(R.id.itemMeta)
        private val status: TextView = view.findViewById(R.id.itemStatus)

        fun bind(item: JSONObject) {
            val model = item.optString("model").ifEmpty { "未知模型" }
            title.text = model
            val when_ = formatTime(item.optString("finished_at").ifEmpty { item.optString("created_at") })
            val size = item.optLong("size", 0L)
            val input = item.optString("input_name").ifEmpty { "-" }
            meta.text = "$when_ · $input · ${humanSize(size)}"

            val st = item.optString("status")
            status.text = when (st) {
                "done" -> "完成"
                "partial" -> "部分完成"
                else -> "失败"
            }
            status.setTextColor(
                when (st) {
                    "done" -> 0xFF22B8A6.toInt()
                    "partial" -> 0xFFF08A24.toInt()
                    else -> 0xFFD95065.toInt()
                }
            )

            itemView.setOnClickListener { play(item) }
            itemView.findViewById<Button>(R.id.btnItemPlay).apply {
                isEnabled = !item.optString("output_file").isNullOrEmpty()
                setOnClickListener { play(item) }
            }
            itemView.findViewById<Button>(R.id.btnItemExport).apply {
                isEnabled = !item.optString("output_file").isNullOrEmpty()
                setOnClickListener { export(item) }
            }
            itemView.findViewById<Button>(R.id.btnItemShare).setOnClickListener { share(item) }
            itemView.findViewById<Button>(R.id.btnItemDelete).setOnClickListener { delete(item) }
        }

        private fun formatTime(raw: String): String = try {
            val parser = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss", Locale.US)
            val date = parser.parse(raw) ?: return raw
            SimpleDateFormat("MM-dd HH:mm", Locale.US).format(date)
        } catch (_: Exception) {
            raw
        }

        private fun humanSize(bytes: Long): String = when {
            bytes >= 1 shl 20 -> String.format("%.1f MB", bytes / 1048576.0)
            bytes >= 1 shl 10 -> String.format("%.0f KB", bytes / 1024.0)
            else -> "$bytes B"
        }
    }

    override fun onStop() {
        super.onStop()
        AudioPlayer.stop()
    }
}
