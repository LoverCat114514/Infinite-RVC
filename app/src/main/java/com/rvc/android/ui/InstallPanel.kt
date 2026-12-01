package com.rvc.android.ui

import android.view.View
import android.widget.Button
import android.widget.ProgressBar
import android.widget.TextView
import com.rvc.android.R
import com.rvc.android.env.EnvManager
import com.rvc.android.env.EnvSettings
import com.rvc.android.ui.widget.LogConsole

/**
 * 安装页控制器。
 *
 * 生命周期分三段，必须分开：
 *
 *  - [show] / [hide]  只控制显隐，首次进入安装页时调用。
 *  - [attach] / [detach]  订阅 / 退订日志与安装进度。
 *    界面退到后台**必须 detach**：否则 bootstrap 每秒十几行日志仍在往主线程刷，
 *    用户切回来时窗口要画的第一帧排在任务队列后面，表现就是黑屏卡死。
 *  - [restart]  用户点"重新安装环境"时清状态重来。
 *
 * 进度与日志都从外部缓存读取（[EnvManager] 的阶段缓存、[com.rvc.android.log.LogStore]），
 * 所以 detach 期间产生的内容不会丢，attach 后能补齐。
 */
class InstallPanel(
    private val host: MainActivity,
    private val root: View,
) {

    private val stageText: TextView = root.findViewById(R.id.installStage)
    private val percentText: TextView = root.findViewById(R.id.installPercent)
    private val detailText: TextView = root.findViewById(R.id.installDetail)
    private val progress: ProgressBar = root.findViewById(R.id.installProgress)
    private val console: LogConsole = root.findViewById(R.id.logConsole)
    private val btnRetry: Button = root.findViewById(R.id.btnRetryInstall)

    private var manager: EnvManager? = null
    private var listener: EnvManager.Listener? = null
    private var attached = false

    fun show() {
        root.visibility = View.VISIBLE
        btnRetry.visibility = View.GONE
        btnRetry.setOnClickListener { restart() }
        renderStage(EnvManager.cachedStage(), EnvManager.cachedPercent(), EnvManager.cachedDetail())
        attach()
    }

    fun hide() {
        detach()
        root.visibility = View.GONE
    }

    /** 订阅日志与进度。重复调用安全。 */
    fun attach() {
        if (attached) return
        attached = true

        console.attach()

        val mgr = EnvManager(host)
        manager = mgr
        val l = object : EnvManager.Listener {
            override fun onStage(stage: String, percent: Float, detail: String) {
                // EnvManager 已在主线程投递（见其 broadcastStage），这里直接改 UI
                renderStage(stage, percent, detail)
            }

            override fun onLog(line: String) = Unit   // 日志统一走 LogStore，避免二次分发

            override fun onDone(success: Boolean, message: String) {
                if (success) {
                    stageText.setText(R.string.install_done)
                    percentText.text = "100%"
                    progress.progress = 100
                    detailText.text = message
                    host.onInstallFinished()
                } else {
                    stageText.setText(R.string.install_failed)
                    detailText.text = message
                    btnRetry.visibility = View.VISIBLE
                    progress.progress = 0
                }
            }
        }
        listener = l

        // 若上次已结束（成功或失败），这里会回放结果；若正在进行，只作为观察者加入，
        // 不会重复下载/解压（EnvManager 内部有 installLock 保证单执行者）。
        mgr.install(l)

        // 进度缓存可能是 detach 期间更新的，补一次
        renderStage(EnvManager.cachedStage(), EnvManager.cachedPercent(), EnvManager.cachedDetail())
    }

    /**
     * 仅当安装页可见时重新订阅（onStart 时调用）。
     * 若用户在安装期间切后台再回来，进度与日志会从缓存补齐。
     */
    fun attachIfVisible() {
        if (root.visibility == View.VISIBLE) attach()
    }

    /** 退订。界面不可见时必须调用。 */
    fun detach() {
        console.detach()
        if (!attached) return
        attached = false
        listener?.let { manager?.removeListener(it) }
        listener = null
        manager = null
    }

    private fun renderStage(stage: String?, percent: Float, detail: String?) {
        val p = (percent * 100).toInt().coerceIn(0, 100)
        progress.progress = p
        percentText.text = "$p%"
        if (!stage.isNullOrEmpty()) stageText.text = stage
        if (!detail.isNullOrEmpty()) detailText.text = detail
    }

    /**
     * 重新安装。
     *
     * 注意这里**不会**清除已经装好的部分：rootfs、apt 软件包、pip 依赖都保留，
     * bootstrap 里的 marker 会让已完成的步骤直接跳过，只补没装成的。
     * 否则每点一次重试就要重下 87MB torch + 重装 500MB apt 包。
     */
    private fun restart() {
        detach()
        EnvSettings.setInstalled(host, false)
        com.rvc.android.log.LogStore.install.clear()
        console.clear()
        btnRetry.visibility = View.GONE
        progress.progress = 0
        percentText.text = "0%"
        stageText.setText(R.string.install_running)
        detailText.text = "准备中…"
        attach()
    }
}
