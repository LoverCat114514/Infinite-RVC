package com.rvc.android.ui

import android.content.Context
import android.content.Intent
import android.net.Uri
import android.view.LayoutInflater
import android.view.View
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatDelegate
import com.google.android.material.button.MaterialButton
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.rvc.android.R
import java.util.Locale

/**
 * 设置 Tab 控制器：整合运行环境、5 项可选组件(OptionalPkg)、存储空间与清理、
 * 日志/诊断报告、深浅色与 Material You 动态取色、版本更新检查。
 */
class SettingsTabController(
    private val context: Context,
    private val root: View,
    private val callbacks: SettingsCallbacks
) {
    private val tvServiceStatus: TextView = root.findViewById(R.id.rvc_tv_set_service_status)
    private val pkgsContainer: LinearLayout = root.findViewById(R.id.rvc_optional_pkgs_container)
    private val tvStorageTotal: TextView = root.findViewById(R.id.rvc_tv_storage_total)
    private val tvStorageBreakdown: TextView = root.findViewById(R.id.rvc_tv_storage_breakdown)
    private val tvThemeMode: TextView = root.findViewById(R.id.rvc_tv_theme_mode)
    private val switchDynamicColor: MaterialSwitch = root.findViewById(R.id.rvc_switch_dynamic_color)
    private val tvAppVersion: TextView = root.findViewById(R.id.rvc_tv_app_version)
    private val tvUpdateBadge: TextView = root.findViewById(R.id.rvc_tv_update_badge)

    init {
        root.findViewById<View>(R.id.rvc_set_row_service).setOnClickListener { callbacks.onRestartOrCheckService() }
        root.findViewById<View>(R.id.rvc_set_row_logs).setOnClickListener { callbacks.onOpenLogs() }
        root.findViewById<View>(R.id.rvc_set_row_diagnostic).setOnClickListener { callbacks.onExportDiagnosticReport() }
        root.findViewById<View>(R.id.rvc_set_row_reinstall).setOnClickListener {
            MaterialAlertDialogBuilder(context)
                .setTitle("确认重装运行环境？")
                .setMessage("将重新初始化 proot 与 Python 依赖，已导入的模型与成品不会丢失。")
                .setPositiveButton("重装") { _, _ -> callbacks.onReinstallEnvironment() }
                .setNegativeButton("取消", null)
                .show()
        }
        root.findViewById<View>(R.id.rvc_btn_set_history).setOnClickListener { callbacks.onOpenHistory() }
        root.findViewById<View>(R.id.rvc_btn_clean_audio_cache).setOnClickListener { callbacks.onCleanAudioCache() }
        root.findViewById<View>(R.id.rvc_btn_clean_orphans).setOnClickListener { callbacks.onCleanOrphans() }
        root.findViewById<View>(R.id.rvc_btn_storage_detail)
            .setOnClickListener { callbacks.onOpenStorageDetail() }
        root.findViewById<View>(R.id.rvc_set_row_theme).setOnClickListener { showThemeDialog() }
        switchDynamicColor.setOnCheckedChangeListener { _, isChecked ->
            callbacks.onToggleDynamicColor(isChecked)
        }
        root.findViewById<View>(R.id.rvc_set_row_update).setOnClickListener { callbacks.onCheckUpdate() }
        root.findViewById<View>(R.id.rvc_card_github).setOnClickListener {
            val url = context.getString(R.string.rvc_github_url)
            callbacks.onOpenGitHub(url)
            runCatching {
                context.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
            }
        }
    }

    private fun showThemeDialog() {
        val labels = arrayOf("跟随系统", "浅色模式", "深色模式")
        val modes = intArrayOf(
            AppCompatDelegate.MODE_NIGHT_FOLLOW_SYSTEM,
            AppCompatDelegate.MODE_NIGHT_NO,
            AppCompatDelegate.MODE_NIGHT_YES
        )
        MaterialAlertDialogBuilder(context)
            .setTitle("选择主题模式")
            .setItems(labels) { _, which ->
                tvThemeMode.text = labels[which]
                callbacks.onSelectThemeMode(modes[which])
            }
            .show()
    }

    fun renderServiceStatus(text: String) {
        tvServiceStatus.text = text
    }

    fun renderOptionalPackages(packages: List<OptionalPkgUi>) {
        pkgsContainer.removeAllViews()
        val inflater = LayoutInflater.from(context)
        packages.forEachIndexed { idx, pkg ->
            val row = inflater.inflate(R.layout.item_rvc_optional_pkg, pkgsContainer, false)
            row.findViewById<TextView>(R.id.rvc_pkg_name).text = pkg.title
            row.findViewById<TextView>(R.id.rvc_pkg_size).text = pkg.sizeLabel
            row.findViewById<TextView>(R.id.rvc_pkg_desc).text = pkg.description
            val btn = row.findViewById<MaterialButton>(R.id.rvc_pkg_action_btn)
            val progress = row.findViewById<LinearProgressIndicator>(R.id.rvc_pkg_progress)

            when {
                pkg.downloading -> {
                    btn.text = if (pkg.progressUnknown) "处理中…" else "${pkg.progress}%"
                    btn.isEnabled = false
                    progress.visibility = View.VISIBLE
                    progress.isIndeterminate = pkg.progressUnknown
                    if (!pkg.progressUnknown) progress.setProgressCompat(pkg.progress, true)
                }
                pkg.installed -> {
                    btn.text = "已安装"
                    btn.isEnabled = false
                    progress.visibility = View.GONE
                }
                else -> {
                    btn.text = "安装"
                    btn.isEnabled = true
                    progress.visibility = View.GONE
                    btn.setOnClickListener { callbacks.onInstallOptionalPkg(pkg.id) }
                }
            }
            row.tag = pkg.id
            pkgsContainer.addView(row)
        }
    }

    /**
     * 只刷新某一行正在下载的进度，不重建整个列表。
     *
     * 列表重建会把滚动位置弹回去，用户在设置页往下看时体验很差。
     */
    fun updateOptionalProgress(pkgId: String, percent: Int, unknown: Boolean) {
        val row = pkgsContainer.findViewWithTag<View>(pkgId) ?: return
        val btn = row.findViewById<MaterialButton>(R.id.rvc_pkg_action_btn)
        val progress = row.findViewById<LinearProgressIndicator>(R.id.rvc_pkg_progress)
        btn.text = if (unknown) "处理中…" else "${percent}%"
        btn.isEnabled = false
        progress.visibility = View.VISIBLE
        progress.isIndeterminate = unknown
        if (!unknown) progress.setProgressCompat(percent, true)
    }

    fun renderStorage(storage: StorageUi) {
        tvStorageTotal.text = formatBytes(storage.totalBytes)
        tvStorageBreakdown.text =
            "上传缓存: ${formatBytes(storage.uploadsBytes)} · 成品输出: ${formatBytes(storage.outputsBytes)}"
    }

    fun renderUpdateState(versionLabel: String, hasUpdate: Boolean) {
        tvAppVersion.text = versionLabel
        tvUpdateBadge.visibility = if (hasUpdate) View.VISIBLE else View.GONE
    }

    private fun formatBytes(bytes: Long): String {
        val mb = bytes / (1024.0 * 1024.0)
        return if (mb >= 1024.0) String.format(Locale.US, "%.2f GB", mb / 1024.0)
        else String.format(Locale.US, "%.1f MB", mb)
    }
}
