package com.rvc.android.ui

import android.animation.ValueAnimator
import android.annotation.SuppressLint
import android.content.res.ColorStateList
import android.os.Bundle
import android.view.LayoutInflater
import android.view.HapticFeedbackConstants
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import android.view.animation.DecelerateInterpolator
import android.view.animation.OvershootInterpolator
import kotlin.math.abs
import android.widget.FrameLayout
import android.widget.ImageView
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.google.android.material.bottomsheet.BottomSheetDialog
import com.google.android.material.color.DynamicColors
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.rvc.android.R

/**
 * Infinite-RVC 新版主外壳 Activity（纯 UI 层实现）。
 * 底部悬浮胶囊导航栏固定为 3 项：翻唱 / TTS / 设置。
 * 接入现有项目时，可继承本类或通过公开的 coverController / ttsController / settingsController 绑定业务。
 */
open class RvcMainActivity : AppCompatActivity() {

    lateinit var coverController: CoverTabController
        private set
    lateinit var ttsController: TtsTabController
        private set
    lateinit var settingsController: SettingsTabController
        private set

    private lateinit var tvPageTitle: TextView
    private lateinit var statusPill: View
    private lateinit var statusDot: View
    private lateinit var statusText: TextView
    private lateinit var updateDot: View

    private lateinit var tabCoverView: View
    private lateinit var tabTtsView: View
    private lateinit var tabSettingsView: View
    private lateinit var installOverlay: View

    private lateinit var bottomDock: View
    private lateinit var navItemsRow: View
    private lateinit var navIndicator: View
    private var dockDragging = false
    private var dockMoved = false
    private var dockDownX = 0f
    private var dockHoverIndex = 0
    private val navColorAnimators = arrayOfNulls<ValueAnimator>(3)
    private lateinit var navCover: View
    private lateinit var navTts: View
    private lateinit var navSettings: View
    private lateinit var navIconCover: ImageView
    private lateinit var navIconTts: ImageView
    private lateinit var navIconSettings: ImageView
    private lateinit var navLabelCover: TextView
    private lateinit var navLabelTts: TextView
    private lateinit var navLabelSettings: TextView

    private var currentTab: MainTab = MainTab.COVER
    private var availableModels: List<String> = emptyList()
    private var onInstallRetry: (() -> Unit)? = null

    private val coverCallbacks: CoverCallbacks by lazy { createCoverCallbacks() }
    private val ttsCallbacks: TtsCallbacks by lazy { createTtsCallbacks() }
    private val settingsCallbacks: SettingsCallbacks by lazy { createSettingsCallbacks() }
    protected val historyCallbacks: HistoryCallbacks by lazy { createHistoryCallbacks() }

    // 宿主可覆写以下工厂方法接入现有业务模块
    protected open fun createCoverCallbacks(): CoverCallbacks = EmptyCoverCallbacks
    protected open fun createTtsCallbacks(): TtsCallbacks = EmptyTtsCallbacks
    protected open fun createSettingsCallbacks(): SettingsCallbacks = EmptySettingsCallbacks
    protected open fun createHistoryCallbacks(): HistoryCallbacks = EmptyHistoryCallbacks
    protected open fun onAttachLogConsole(container: FrameLayout) = Unit

    override fun onCreate(savedInstanceState: Bundle?) {
        // 动态取色开关放在设置页，默认开启；关掉后下次进界面即按静态配色渲染。
        val dynamicOn = getSharedPreferences("rvc-ui", MODE_PRIVATE)
            .getBoolean("dynamic_color", true)
        if (dynamicOn) DynamicColors.applyToActivityIfAvailable(this)
        super.onCreate(savedInstanceState)
        WindowCompat.setDecorFitsSystemWindows(window, false)
        setContentView(R.layout.activity_rvc_main)

        bindViews()
        applyEdgeToEdgeInsets()

        coverController = CoverTabController(this, tabCoverView, coverCallbacks) {
            showModelPickerSheet(availableModels)
        }
        ttsController = TtsTabController(this, tabTtsView, ttsCallbacks)
        settingsController = SettingsTabController(this, tabSettingsView, settingsCallbacks)

        selectTab(MainTab.COVER, animate = false)
    }

    fun renderModelList(models: List<String>) {
        availableModels = models
    }

    fun setInstallRetryListener(listener: () -> Unit) {
        onInstallRetry = listener
        installOverlay.findViewById<View>(R.id.rvc_btn_install_retry).setOnClickListener {
            onInstallRetry?.invoke()
        }
    }

    private fun bindViews() {
        tvPageTitle = findViewById(R.id.rvc_tv_page_title)
        statusPill = findViewById(R.id.rvc_status_pill)
        statusDot = findViewById(R.id.rvc_status_dot)
        statusText = findViewById(R.id.rvc_status_text)
        updateDot = findViewById(R.id.rvc_update_dot)

        tabCoverView = findViewById(R.id.rvc_tab_cover)
        tabTtsView = findViewById(R.id.rvc_tab_tts)
        tabSettingsView = findViewById(R.id.rvc_tab_settings)
        installOverlay = findViewById(R.id.rvc_install_overlay)

        bottomDock = findViewById(R.id.rvc_bottom_dock)
        navItemsRow = findViewById(R.id.rvc_nav_items_row)
        navIndicator = findViewById(R.id.rvc_nav_indicator)
        navCover = findViewById(R.id.rvc_nav_item_cover)
        navTts = findViewById(R.id.rvc_nav_item_tts)
        navSettings = findViewById(R.id.rvc_nav_item_settings)
        navIconCover = findViewById(R.id.rvc_nav_icon_cover)
        navIconTts = findViewById(R.id.rvc_nav_icon_tts)
        navIconSettings = findViewById(R.id.rvc_nav_icon_settings)
        navLabelCover = findViewById(R.id.rvc_nav_label_cover)
        navLabelTts = findViewById(R.id.rvc_nav_label_tts)
        navLabelSettings = findViewById(R.id.rvc_nav_label_settings)

        // 底栏现在整块是一个手势区域（长按拖动 + 单击），子项不再各自 clickable。
        // 但读屏用户没法做"长按拖动"，双击也落不到具体 Tab 上，
        // 所以开启 TalkBack 时退回最朴素的三段点击，手势整套不装。
        val touchExploration = getSystemService(android.view.accessibility.AccessibilityManager::class.java)
            ?.isTouchExplorationEnabled == true
        if (touchExploration) {
            navCover.isClickable = true
            navTts.isClickable = true
            navSettings.isClickable = true
            navCover.setOnClickListener { selectTab(MainTab.COVER, animate = true) }
            navTts.setOnClickListener { selectTab(MainTab.TTS, animate = true) }
            navSettings.setOnClickListener { selectTab(MainTab.SETTINGS, animate = true) }
        } else {
            setupDockDragAndTapGestures()
        }

        navItemsRow.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            if (!dockDragging) syncIndicatorGeometry(animate = false)
        }
        // 冷启动时宽度还是 0，尺寸不变则 layoutChange 不一定触发，
        // 补一次 post 保证指示器一进来就落在当前 Tab 上
        navItemsRow.post { if (!dockDragging) syncIndicatorGeometry(animate = false) }

        findViewById<View>(R.id.rvc_btn_top_history).setOnClickListener {
            settingsCallbacks.onOpenHistory()
        }
        findViewById<View>(R.id.rvc_btn_top_logs).setOnClickListener {
            showLogConsoleSheet()
        }
        statusPill.setOnClickListener {
            settingsCallbacks.onRestartOrCheckService()
        }
    }

    private fun applyEdgeToEdgeInsets() {
        val topBar = findViewById<View>(R.id.rvc_top_bar)
        val dockWrapper = findViewById<View>(R.id.rvc_bottom_dock_wrapper)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.rvc_root)) { _, insets ->
            val sys = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            topBar.setPadding(topBar.paddingLeft, sys.top + 12, topBar.paddingRight, topBar.paddingBottom)
            dockWrapper.setPadding(dockWrapper.paddingLeft, 0, dockWrapper.paddingRight, sys.bottom + 14)
            insets
        }
    }

    /**
     * 液态胶囊风格底栏手势：
     * - 支持单击快速切换（带弹性滑动与图标回弹）
     * - 支持长按后在底栏上横向拖动，胶囊指示器 120Hz 实时跟手放大滑动，跨 Tab 触发微震动，松手回弹吸附并切换页面
     */
    @SuppressLint("ClickableViewAccessibility")
    private fun setupDockDragAndTapGestures() {
        val touchSlop = ViewConfiguration.get(this).scaledTouchSlop
        val tabs = arrayOf(MainTab.COVER, MainTab.TTS, MainTab.SETTINGS)
        val longPressRunnable = Runnable {
            if (!dockDragging) {
                dockDragging = true
                bottomDock.performHapticFeedback(HapticFeedbackConstants.LONG_PRESS)
                liftDockIndicator(true)
            }
        }

        bottomDock.setOnTouchListener { v, event ->
            val rowWidth = navItemsRow.width
            if (rowWidth <= 0) return@setOnTouchListener false
            val padStart = bottomDock.paddingLeft.toFloat()
            val tabWidth = rowWidth / 3f
            val localX = (event.x - padStart).coerceIn(0f, rowWidth.toFloat())
            val hoveredIdx = (localX / tabWidth).toInt().coerceIn(0, 2)

            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    dockDownX = event.x
                    dockDragging = false
                    dockMoved = false
                    dockHoverIndex = tabIndex(currentTab)
                    v.postDelayed(longPressRunnable, 130L)
                    // 按下只做极轻微的预压感；真正的浮起交给 liftDockIndicator，
                    // 避免两个动画互相 cancel 造成抖动
                    navIndicator.animate().cancel()
                    navIndicator.scaleX = 1.03f
                    navIndicator.scaleY = 1.04f
                    true
                }
                MotionEvent.ACTION_MOVE -> {
                    if (!dockDragging && abs(event.x - dockDownX) > touchSlop) {
                        v.removeCallbacks(longPressRunnable)
                        dockDragging = true
                        dockMoved = true
                        liftDockIndicator(true)
                    }
                    if (dockDragging) {
                        navIndicator.animate().cancel()
                        val maxTx = (rowWidth - tabWidth).coerceAtLeast(0f)
                        navIndicator.translationX = (localX - tabWidth / 2f).coerceIn(0f, maxTx)
                        if (hoveredIdx != dockHoverIndex) {
                            dockHoverIndex = hoveredIdx
                            v.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
                            updateNavColorsOnly(hoveredIdx, animate = true)
                        }
                    }
                    true
                }
                MotionEvent.ACTION_UP -> {
                    v.removeCallbacks(longPressRunnable)
                    val wasDragging = dockDragging
                    dockDragging = false
                    liftDockIndicator(false)
                    // 长按触发后如果根本没横向移动过，说明用户只是按得慢了一点，
                    // 仍然按他按下的那个 Tab 处理；只有真的拖动过才用悬停索引
                    val targetTab = tabs[if (wasDragging && dockMoved) dockHoverIndex else hoveredIdx]
                    selectTab(targetTab, animate = true, forceSnap = wasDragging)
                    true
                }
                MotionEvent.ACTION_CANCEL -> {
                    v.removeCallbacks(longPressRunnable)
                    dockDragging = false
                    liftDockIndicator(false)
                    syncIndicatorGeometry(animate = true)
                    updateNavColorsOnly(tabIndex(currentTab), animate = true)
                    true
                }
                else -> false
            }
        }
    }

    private fun liftDockIndicator(lifted: Boolean) {
        navIndicator.animate()
            .scaleX(if (lifted) 1.06f else 1f)
            .scaleY(if (lifted) 1.08f else 1f)
            .setDuration(if (lifted) 110L else 170L)
            .setInterpolator(if (lifted) DecelerateInterpolator() else OvershootInterpolator(1.2f))
            .start()
    }

    private fun tabIndex(tab: MainTab): Int = when (tab) {
        MainTab.COVER -> 0
        MainTab.TTS -> 1
        MainTab.SETTINGS -> 2
    }

    fun selectTab(tab: MainTab, animate: Boolean = true, forceSnap: Boolean = false) {
        val changed = currentTab != tab
        currentTab = tab

        val targetView = when (tab) {
            MainTab.COVER -> tabCoverView
            MainTab.TTS -> tabTtsView
            MainTab.SETTINGS -> tabSettingsView
        }
        listOf(tabCoverView, tabTtsView, tabSettingsView).forEach { v ->
            v.animate().cancel()
            if (v === targetView) {
                v.visibility = View.VISIBLE
                if (animate && changed) {
                    v.alpha = 0f
                    v.animate()
                        .alpha(1f)
                        .withLayer()
                        .setDuration(130L)
                        .setInterpolator(DecelerateInterpolator())
                        .start()
                } else {
                    v.alpha = 1f
                }
            } else {
                v.visibility = View.GONE
            }
        }

        val titleRes = when (tab) {
            MainTab.COVER -> R.string.rvc_nav_cover
            MainTab.TTS -> R.string.rvc_nav_tts
            MainTab.SETTINGS -> R.string.rvc_nav_settings
        }
        if (animate && changed) {
            tvPageTitle.animate().cancel()
            tvPageTitle.alpha = 0.25f
            tvPageTitle.setText(titleRes)
            tvPageTitle.animate().alpha(1f).setDuration(140L).start()
        } else {
            tvPageTitle.setText(titleRes)
        }

        syncIndicatorGeometry(animate = animate && (changed || forceSnap))
        updateNavColorsOnly(tabIndex(tab), animate = animate && changed, bounceActive = animate && changed)
    }

    private fun syncIndicatorGeometry(animate: Boolean) {
        val rowWidth = navItemsRow.width
        if (rowWidth <= 0) return
        val tabWidth = rowWidth / 3
        if (navIndicator.layoutParams.width != tabWidth) {
            navIndicator.layoutParams = navIndicator.layoutParams.apply { width = tabWidth }
        }
        val targetX = (tabWidth * tabIndex(currentTab)).toFloat()
        navIndicator.animate().cancel()
        if (animate) {
            navIndicator.animate()
                .translationX(targetX)
                .scaleX(1f)
                .scaleY(1f)
                .setDuration(240L)
                .setInterpolator(OvershootInterpolator(0.9f))
                .start()
        } else {
            navIndicator.translationX = targetX
            navIndicator.scaleX = 1f
            navIndicator.scaleY = 1f
        }
    }

    private fun updateNavColorsOnly(activeIdx: Int, animate: Boolean, bounceActive: Boolean = false) {
        val icons = arrayOf(navIconCover, navIconTts, navIconSettings)
        val labels = arrayOf(navLabelCover, navLabelTts, navLabelSettings)
        for (i in 0..2) {
            styleNavItem(i, icons[i], labels[i], i == activeIdx, animate, bounceActive && i == activeIdx)
        }
    }

    private fun styleNavItem(
        idx: Int,
        icon: ImageView,
        label: TextView,
        active: Boolean,
        animate: Boolean,
        bounce: Boolean
    ) {
        val targetColor = getColor(if (active) R.color.rvc_primary else R.color.rvc_text_secondary)
        val fromColor = label.currentTextColor
        label.setTypeface(null, if (active) android.graphics.Typeface.BOLD else android.graphics.Typeface.NORMAL)

        navColorAnimators[idx]?.cancel()
        if (animate && fromColor != targetColor) {
            navColorAnimators[idx] = ValueAnimator.ofArgb(fromColor, targetColor).apply {
                duration = 160L
                addUpdateListener { anim ->
                    val c = anim.animatedValue as Int
                    icon.setColorFilter(c)
                    label.setTextColor(c)
                }
                start()
            }
        } else {
            icon.setColorFilter(targetColor)
            label.setTextColor(targetColor)
        }

        if (bounce) {
            icon.animate().cancel()
            icon.scaleX = 0.88f
            icon.scaleY = 0.88f
            icon.animate()
                .scaleX(1.06f)
                .scaleY(1.06f)
                .setDuration(110L)
                .withEndAction {
                    icon.animate().scaleX(1f).scaleY(1f).setDuration(90L).start()
                }
                .start()
        }
    }

    fun renderBackendHealth(health: BackendHealth) {
        val (textRes, fgRes, bgRes) = when (health) {
            BackendHealth.READY -> Triple(R.string.rvc_status_ready, R.color.rvc_status_ok, R.color.rvc_status_ok_bg)
            BackendHealth.STARTING -> Triple(R.string.rvc_status_starting, R.color.rvc_status_warn, R.color.rvc_status_warn_bg)
            BackendHealth.INSTALLING -> Triple(R.string.rvc_status_installing, R.color.rvc_primary, R.color.rvc_primary_container)
            BackendHealth.OFFLINE -> Triple(R.string.rvc_status_offline, R.color.rvc_status_idle, R.color.rvc_status_idle_bg)
        }
        statusText.setText(textRes)
        statusText.setTextColor(getColor(fgRes))
        statusDot.backgroundTintList = ColorStateList.valueOf(getColor(fgRes))
        statusPill.backgroundTintList = ColorStateList.valueOf(getColor(bgRes))
    }

    fun renderUpdateDot(hasUpdate: Boolean) {
        updateDot.visibility = if (hasUpdate) View.VISIBLE else View.GONE
    }

    fun renderInstallOverlay(visible: Boolean, stage: String = "", progress: Int = 0, showRetry: Boolean = false) {
        installOverlay.visibility = if (visible) View.VISIBLE else View.GONE
        if (visible) {
            installOverlay.findViewById<TextView>(R.id.rvc_install_stage).text = stage
            installOverlay.findViewById<TextView>(R.id.rvc_install_pct).text = "$progress%"
            installOverlay.findViewById<LinearProgressIndicator>(R.id.rvc_install_progress)
                .setProgressCompat(progress.coerceIn(0, 100), true)
            installOverlay.findViewById<View>(R.id.rvc_btn_install_retry).visibility =
                if (showRetry) View.VISIBLE else View.GONE
            onAttachLogConsole(installOverlay.findViewById(R.id.rvc_install_log_slot))
        }
    }

    fun showModelPickerSheet(models: List<String>) {
        val sheet = BottomSheetDialog(this)
        val view = LayoutInflater.from(this).inflate(R.layout.sheet_rvc_model_manager, null)
        sheet.setContentView(view)
        view.findViewById<View>(R.id.rvc_sheet_btn_upload_model).setOnClickListener {
            sheet.dismiss()
            coverCallbacks.onUploadModel()
        }
        val rv = view.findViewById<RecyclerView>(R.id.rvc_rv_models)
        rv.layoutManager = LinearLayoutManager(this)
        rv.adapter = SimpleModelAdapter(models) { chosen ->
            sheet.dismiss()
            coverCallbacks.onSelectModel(chosen)
        }
        sheet.show()
    }

    fun showLogConsoleSheet() {
        val sheet = BottomSheetDialog(this)
        val view = LayoutInflater.from(this).inflate(R.layout.sheet_rvc_log_console, null)
        sheet.setContentView(view)
        view.findViewById<View>(R.id.rvc_sheet_btn_diag).setOnClickListener {
            settingsCallbacks.onExportDiagnosticReport()
        }
        onAttachLogConsole(view.findViewById(R.id.rvc_sheet_log_slot))
        sheet.show()
    }

    private class SimpleModelAdapter(
        private val items: List<String>,
        private val onClick: (String) -> Unit
    ) : RecyclerView.Adapter<SimpleModelAdapter.VH>() {
        class VH(val tv: TextView) : RecyclerView.ViewHolder(tv)
        override fun onCreateViewHolder(parent: android.view.ViewGroup, viewType: Int): VH {
            val tv = TextView(parent.context).apply {
                setPadding(36, 32, 36, 32)
                textSize = 15f
                setTextColor(context.getColor(R.color.rvc_text_primary))
            }
            return VH(tv)
        }
        override fun onBindViewHolder(holder: VH, position: Int) {
            val name = items[position]
            holder.tv.text = name
            holder.tv.setOnClickListener { onClick(name) }
        }
        override fun getItemCount(): Int = items.size
    }

    // No-op default callbacks so UI compiles and previews standalone without backend
    private object EmptyCoverCallbacks : CoverCallbacks {
        override fun onRefreshModels() = Unit
        override fun onSelectModel(modelName: String) = Unit
        override fun onUploadModel() = Unit
        override fun onUploadIndex(modelName: String) = Unit
        override fun onDeleteModel(modelName: String) = Unit
        override fun onInstallOnnx() = Unit
        override fun onFixDependency() = Unit
        override fun onSelectAudio() = Unit
        override fun onToggleAudioPlay() = Unit
        override fun onSeekAudio(progress: Int) = Unit
        override fun onRemoveAudio() = Unit
        override fun onParamsChanged(params: RvcParamsUi) = Unit
        override fun onSelectPreset(presetName: String) = Unit
        override fun onSavePreset(presetName: String, params: RvcParamsUi) = Unit
        override fun onDeletePreset(presetName: String) = Unit
        override fun onResetParams() = Unit
        override fun onInstallMethodPkg(method: String) = Unit
        override fun onStartConvert(params: RvcParamsUi, autoDeleteInput: Boolean) = Unit
        override fun onToggleResultPlay() = Unit
        override fun onSeekResult(progress: Int) = Unit
        override fun onDownloadResult(outputFilename: String) = Unit
        override fun onConvertAgain() = Unit
    }

    private object EmptyTtsCallbacks : TtsCallbacks {
        override fun onPickVoice(engine: String) = Unit
        override fun onSynthesize(request: TtsRequestUi) = Unit
        override fun onToggleTtsPlay() = Unit
        override fun onExportTtsResult() = Unit
        override fun onSendTtsToCover() = Unit
    }

    private object EmptySettingsCallbacks : SettingsCallbacks {
        override fun onRestartOrCheckService() = Unit
        override fun onOpenLogs() = Unit
        override fun onExportDiagnosticReport() = Unit
        override fun onReinstallEnvironment() = Unit
        override fun onInstallOptionalPkg(pkgId: String) = Unit
        override fun onOpenHistory() = Unit
        override fun onCleanAudioCache() = Unit
        override fun onCleanOrphans() = Unit
        override fun onSelectThemeMode(mode: Int) = Unit
        override fun onToggleDynamicColor(enabled: Boolean) = Unit
        override fun onCheckUpdate() = Unit
    }

    private object EmptyHistoryCallbacks : HistoryCallbacks {
        override fun onPlayHistory(item: HistoryItemUi) = Unit
        override fun onDownloadHistory(item: HistoryItemUi) = Unit
        override fun onDeleteHistory(item: HistoryItemUi) = Unit
    }
}
