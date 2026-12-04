package com.rvc.android.ui

import android.animation.Animator
import android.animation.AnimatorListenerAdapter
import android.animation.ValueAnimator
import android.content.Context
import android.view.View
import android.view.ViewGroup
import android.view.animation.DecelerateInterpolator
import android.widget.EditText
import android.widget.ImageButton
import android.widget.SeekBar
import android.widget.TextView
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.Chip
import com.google.android.material.chip.ChipGroup
import com.google.android.material.dialog.MaterialAlertDialogBuilder
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.rvc.android.R
import com.rvc.android.ui.widget.RvcParamSliderView
import java.util.Locale
import kotlin.math.roundToInt

/**
 * 翻唱 Tab 控制器：完整覆盖原 view_workbench.xml 与 MainActivity.kt 的全部交互与状态。
 */
class CoverTabController(
    private val context: Context,
    private val root: View,
    private val callbacks: CoverCallbacks,
    private val onOpenModelSheet: () -> Unit
) {
    private val depBanner: View = root.findViewById(R.id.rvc_dependency_banner)
    private val tvDepTitle: TextView = root.findViewById(R.id.rvc_dep_title)
    private val tvDepDesc: TextView = root.findViewById(R.id.rvc_dep_desc)
    private val btnFixDep: MaterialButton = root.findViewById(R.id.rvc_btn_fix_dependency)

    private val noticeHeader: View = root.findViewById(R.id.rvc_notice_header)
    private val noticeTitle: TextView = root.findViewById(R.id.rvc_notice_title)
    private val noticeBodyContainer: ViewGroup = root.findViewById(R.id.rvc_notice_body_container)
    private val noticeBody: TextView = root.findViewById(R.id.rvc_notice_body)
    private val noticeStructuredGuide: View = root.findViewById(R.id.rvc_notice_structured_guide)
    private val noticeToggleHint: TextView = root.findViewById(R.id.rvc_notice_toggle_hint)
    private val noticeChevron: View = root.findViewById(R.id.rvc_notice_chevron)
    private var noticeExpanded = false
    private var noticeAnimator: ValueAnimator? = null

    /** 公告卡片展开/收起时回调，供外层持久化选择。 */
    var onNoticeExpandedChanged: ((Boolean) -> Unit)? = null

    private val rowSelectModel: View = root.findViewById(R.id.rvc_row_select_model)
    private val tvModelName: TextView = root.findViewById(R.id.rvc_tv_model_name)
    private val tvModelSubtitle: TextView = root.findViewById(R.id.rvc_tv_model_subtitle)
    private val modelMetaScroll: View = root.findViewById(R.id.rvc_model_meta_scroll)
    private val pillVersion: TextView = root.findViewById(R.id.rvc_pill_model_version)
    private val pillRate: TextView = root.findViewById(R.id.rvc_pill_model_rate)
    private val pillSpeakers: TextView = root.findViewById(R.id.rvc_pill_model_speakers)
    private val pillF0: TextView = root.findViewById(R.id.rvc_pill_model_f0)
    private val pillIndex: TextView = root.findViewById(R.id.rvc_pill_model_index)

    private val btnUploadModel: MaterialButton = root.findViewById(R.id.rvc_btn_upload_model)
    private val btnUploadIndex: MaterialButton = root.findViewById(R.id.rvc_btn_upload_index)
    private val btnRefreshModels: ImageButton = root.findViewById(R.id.rvc_btn_refresh_models)
    private val btnDeleteModel: ImageButton = root.findViewById(R.id.rvc_btn_delete_model)

    private val tvOnnxState: TextView = root.findViewById(R.id.rvc_tv_onnx_state)
    private val btnInstallOnnx: MaterialButton = root.findViewById(R.id.rvc_btn_install_onnx)

    private val synthOnnxRow: View = root.findViewById(R.id.rvc_synth_onnx_row)
    private val tvSynthOnnxState: TextView = root.findViewById(R.id.rvc_tv_synth_onnx_state)
    private val synthOnnxProgress: LinearProgressIndicator =
        root.findViewById(R.id.rvc_synth_onnx_progress)
    private val btnExportSynthOnnx: MaterialButton =
        root.findViewById(R.id.rvc_btn_export_synth_onnx)

    /** 按钮在「导出」和「删除」之间切换，全看当前状态。 */
    private var synthOnnxReady = false

    private val audioEmptyBox: View = root.findViewById(R.id.rvc_audio_empty_box)
    private val audioSelectedBox: View = root.findViewById(R.id.rvc_audio_selected_box)
    private val btnAudioPlay: ImageButton = root.findViewById(R.id.rvc_btn_audio_play)
    private val tvAudioName: TextView = root.findViewById(R.id.rvc_tv_audio_name)
    private val tvAudioSize: TextView = root.findViewById(R.id.rvc_tv_audio_size)
    private val btnAudioReplace: MaterialButton = root.findViewById(R.id.rvc_btn_audio_replace)
    private val btnAudioRemove: ImageButton = root.findViewById(R.id.rvc_btn_audio_remove)
    private val audioSeekBar: SeekBar = root.findViewById(R.id.rvc_audio_seekbar)
    private val switchAutoDelete: MaterialSwitch = root.findViewById(R.id.rvc_switch_auto_delete_input)

    private val presetChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_presets)
    private val btnSavePreset: View = root.findViewById(R.id.rvc_btn_save_preset)
    private val btnResetParams: View = root.findViewById(R.id.rvc_btn_reset_params)
    private val methodChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_method)
    private val methodHintBox: View = root.findViewById(R.id.rvc_method_hint_box)
    private val tvMethodHint: TextView = root.findViewById(R.id.rvc_tv_method_hint)
    private val btnMethodHintInstall: MaterialButton = root.findViewById(R.id.rvc_btn_method_hint_install)

    private val sliderKey: RvcParamSliderView = root.findViewById(R.id.rvc_param_key)
    private val sliderIndexRate: RvcParamSliderView = root.findViewById(R.id.rvc_param_index_rate)
    private val sliderFilterRadius: RvcParamSliderView = root.findViewById(R.id.rvc_param_filter_radius)
    private val sliderRmsMix: RvcParamSliderView = root.findViewById(R.id.rvc_param_rms_mix)
    private val sliderProtect: RvcParamSliderView = root.findViewById(R.id.rvc_param_protect)

    private val btnConvert: MaterialButton = root.findViewById(R.id.rvc_btn_convert)
    private val progressCard: View = root.findViewById(R.id.rvc_convert_progress_card)
    private val tvConvertStage: TextView = root.findViewById(R.id.rvc_tv_convert_stage)
    private val tvConvertPct: TextView = root.findViewById(R.id.rvc_tv_convert_pct)
    private val convertProgress: LinearProgressIndicator = root.findViewById(R.id.rvc_convert_progress)
    private val tvConvertMsg: TextView = root.findViewById(R.id.rvc_tv_convert_message)

    private val resultCard: View = root.findViewById(R.id.rvc_result_card)
    private val tvResultStatus: TextView = root.findViewById(R.id.rvc_tv_result_status)
    private val tvResultElapsed: TextView = root.findViewById(R.id.rvc_tv_result_elapsed)
    private val btnResultPlay: ImageButton = root.findViewById(R.id.rvc_btn_result_play)
    private val resultSeekBar: SeekBar = root.findViewById(R.id.rvc_result_seekbar)
    private val btnResultDownload: MaterialButton = root.findViewById(R.id.rvc_btn_result_download)
    private val btnConvertAgain: MaterialButton = root.findViewById(R.id.rvc_btn_convert_again)

    private var currentParams = RvcParamsUi()
    private var currentModelName: String? = null
    private var currentResultFile: String? = null

    /** 用户正在拖进度条时暂停自动刷新，否则定时器会把手指按住的滑块拽回去。 */
    private var draggingAudio = false
    private var draggingResult = false
    private var audioDurationMs = 0
    private var resultDurationMs = 0
    // 上一帧的百分比。秒表每秒回调一次，进度没变就别碰动画。
    private var lastProgressPct = -1

    init {
        setupStaticListeners()
        setupParamSliders()
    }

    private fun setupStaticListeners() {
        btnFixDep.setOnClickListener { callbacks.onFixDependency() }
        noticeHeader.setOnClickListener {
            toggleNotice(!noticeExpanded, animate = true)
        }
        rowSelectModel.setOnClickListener { onOpenModelSheet() }
        btnUploadModel.setOnClickListener { callbacks.onUploadModel() }
        btnUploadIndex.setOnClickListener { currentModelName?.let { callbacks.onUploadIndex(it) } }
        pillIndex.setOnClickListener { currentModelName?.let { callbacks.onUploadIndex(it) } }
        btnRefreshModels.setOnClickListener { callbacks.onRefreshModels() }
        btnDeleteModel.setOnClickListener { currentModelName?.let { callbacks.onDeleteModel(it) } }
        btnInstallOnnx.setOnClickListener { callbacks.onInstallOnnx() }
        btnExportSynthOnnx.setOnClickListener {
            if (synthOnnxReady) callbacks.onDeleteSynthOnnx() else callbacks.onExportSynthOnnx()
        }

        audioEmptyBox.setOnClickListener { callbacks.onSelectAudio() }
        btnAudioReplace.setOnClickListener { callbacks.onSelectAudio() }
        btnAudioPlay.setOnClickListener { callbacks.onToggleAudioPlay() }
        btnAudioRemove.setOnClickListener { callbacks.onRemoveAudio() }
        audioSeekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            // 拖动过程中不 seek。一次拖动 onProgressChanged 会触发上百次，
            // 每次都调 MediaPlayer.seekTo 会把主线程和播放器都拖垮，观感是卡住。
            // 位置只在抬手时提交一次（见 onStopTrackingTouch）。
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) = Unit

            override fun onStartTrackingTouch(sb: SeekBar?) {
                draggingAudio = true
            }

            override fun onStopTrackingTouch(sb: SeekBar?) {
                draggingAudio = false
                // 抬手时把最终位置再送一次：拖动过程中的 onProgressChanged
                // 已经连续发过，这里兜住最后一次，保证落点精确。
                callbacks.onSeekAudio(sb?.progress ?: 0)
            }
        })

        methodChips.setOnCheckedStateChangeListener { _, checkedIds ->
            val method = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_method_pm -> "pm"
                R.id.rvc_chip_method_crepe -> "crepe"
                R.id.rvc_chip_method_rmvpe -> "rmvpe"
                else -> "harvest"
            }
            if (currentParams.method != method) {
                currentParams = currentParams.copy(method = method)
                callbacks.onParamsChanged(currentParams)
            }
        }
        btnMethodHintInstall.setOnClickListener { callbacks.onInstallMethodPkg(currentParams.method) }

        btnSavePreset.setOnClickListener { showSavePresetDialog() }
        btnResetParams.setOnClickListener {
            renderParams(RvcParamsUi())
            callbacks.onResetParams()
        }

        btnConvert.setOnClickListener {
            callbacks.onStartConvert(currentParams, switchAutoDelete.isChecked)
        }
        btnResultPlay.setOnClickListener { callbacks.onToggleResultPlay() }
        resultSeekBar.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, p: Int, fromUser: Boolean) = Unit

            override fun onStartTrackingTouch(sb: SeekBar?) {
                draggingResult = true
            }

            override fun onStopTrackingTouch(sb: SeekBar?) {
                draggingResult = false
                callbacks.onSeekResult(sb?.progress ?: 0)
            }
        })
        btnResultDownload.setOnClickListener {
            currentResultFile?.let { callbacks.onDownloadResult(it) }
        }
        btnConvertAgain.setOnClickListener { callbacks.onConvertAgain() }
    }

    private fun setupParamSliders() {
        sliderKey.configure(
            label = "变调 (半音 Key)",
            min = -12f, max = 12f, step = 1f, initial = currentParams.key.toFloat(),
            valueFormatter = { v ->
                val i = v.roundToInt()
                if (i > 0) "+$i" else i.toString()
            }
        ) { v ->
            currentParams = currentParams.copy(key = v.roundToInt())
            callbacks.onParamsChanged(currentParams)
        }

        sliderIndexRate.configure(
            label = "特征检索率 (Index Rate)",
            min = 0f, max = 1f, step = 0.01f, initial = currentParams.indexRate
        ) { v ->
            currentParams = currentParams.copy(indexRate = v)
            callbacks.onParamsChanged(currentParams)
        }

        sliderFilterRadius.configure(
            label = "中值滤波半径 (Filter Radius)",
            min = 0f, max = 7f, step = 1f, initial = currentParams.filterRadius.toFloat()
        ) { v ->
            currentParams = currentParams.copy(filterRadius = v.roundToInt())
            callbacks.onParamsChanged(currentParams)
        }

        sliderRmsMix.configure(
            label = "音量包络混合 (RMS Mix)",
            min = 0f, max = 1f, step = 0.01f, initial = currentParams.rmsMixRate
        ) { v ->
            currentParams = currentParams.copy(rmsMixRate = v)
            callbacks.onParamsChanged(currentParams)
        }

        sliderProtect.configure(
            label = "清辅音保护 (Protect)",
            min = 0f, max = 0.5f, step = 0.01f, initial = currentParams.protect
        ) { v ->
            currentParams = currentParams.copy(protect = v)
            callbacks.onParamsChanged(currentParams)
        }
    }

    private fun showSavePresetDialog() {
        val input = EditText(context).apply { hint = "输入预设名称（如：女声高音）" }
        MaterialAlertDialogBuilder(context)
            .setTitle("保存当前参数为预设")
            .setView(input)
            .setPositiveButton("保存") { _, _ ->
                val name = input.text?.toString()?.trim().orEmpty()
                if (name.isNotEmpty()) callbacks.onSavePreset(name, currentParams)
            }
            .setNegativeButton("取消", null)
            .show()
    }

    // ---- Public Render APIs (供宿主页调用) ----

    fun renderDependencyBanner(visible: Boolean, title: String = "缺少必需组件", desc: String = "") {
        depBanner.visibility = if (visible) View.VISIBLE else View.GONE
        tvDepTitle.text = title
        tvDepDesc.text = desc
    }

    private fun toggleNotice(expand: Boolean, animate: Boolean) {
        val changed = noticeExpanded != expand
        noticeExpanded = expand
        if (changed) onNoticeExpandedChanged?.invoke(expand)
        noticeAnimator?.cancel()
        noticeToggleHint.text = if (expand) "收起" else "展开"
        noticeChevron.animate().cancel()
        if (animate) {
            noticeChevron.animate().rotation(if (expand) 270f else 90f).setDuration(150L).start()
        } else {
            noticeChevron.rotation = if (expand) 270f else 90f
        }

        if (!animate) {
            noticeBodyContainer.visibility = if (expand) View.VISIBLE else View.GONE
            noticeBodyContainer.alpha = if (expand) 1f else 0f
            noticeBodyContainer.layoutParams = noticeBodyContainer.layoutParams.apply {
                height = if (expand) ViewGroup.LayoutParams.WRAP_CONTENT else 0
            }
            return
        }

        // 用容器自己的宽度量；容器还没布局过（width==0）时退到卡片宽度，
        // 最后才用 header —— 千万不能用 0 去 EXACTLY 量，那样文字会按 1px 宽折行，
        // 量出来的高度能有好几屏，动画一开始就跳。
        val measureWidth = sequenceOf(noticeBodyContainer.width, noticeHeader.width)
            .firstOrNull { it > 0 } ?: 1
        val widthSpec = View.MeasureSpec.makeMeasureSpec(measureWidth, View.MeasureSpec.EXACTLY)
        val heightSpec = View.MeasureSpec.makeMeasureSpec(0, View.MeasureSpec.UNSPECIFIED)
        noticeBodyContainer.measure(widthSpec, heightSpec)
        val fullHeight = noticeBodyContainer.measuredHeight.coerceAtLeast(1)

        val startHeight = if (noticeBodyContainer.visibility == View.VISIBLE) {
            noticeBodyContainer.height.takeIf { it > 0 } ?: if (expand) 0 else fullHeight
        } else 0
        val endHeight = if (expand) fullHeight else 0

        if (expand) {
            noticeBodyContainer.visibility = View.VISIBLE
            noticeBodyContainer.layoutParams = noticeBodyContainer.layoutParams.apply { height = startHeight }
        }

        noticeAnimator = ValueAnimator.ofInt(startHeight, endHeight).apply {
            duration = 160L
            interpolator = DecelerateInterpolator(1.6f)
            addUpdateListener { anim ->
                val h = anim.animatedValue as Int
                noticeBodyContainer.layoutParams = noticeBodyContainer.layoutParams.apply { height = h }
                noticeBodyContainer.alpha = (h.toFloat() / fullHeight).coerceIn(0f, 1f)
                noticeBodyContainer.requestLayout()
            }
            addListener(object : AnimatorListenerAdapter() {
                override fun onAnimationEnd(animation: Animator) {
                    if (expand) {
                        noticeBodyContainer.layoutParams = noticeBodyContainer.layoutParams.apply {
                            height = ViewGroup.LayoutParams.WRAP_CONTENT
                        }
                        noticeBodyContainer.alpha = 1f
                    } else {
                        noticeBodyContainer.visibility = View.GONE
                    }
                }
            })
            start()
        }
    }

    fun renderNotice(title: String? = null, body: String? = null, expanded: Boolean? = null) {
        if (!title.isNullOrBlank()) noticeTitle.text = title
        if (!body.isNullOrBlank()) {
            noticeStructuredGuide.visibility = View.GONE
            noticeBody.visibility = View.VISIBLE
            noticeBody.text = body
        }
        if (expanded != null) toggleNotice(expanded, animate = false)
    }

    fun renderSelectedModel(meta: ModelMetaUi?) {
        currentModelName = meta?.name
        if (meta == null) {
            tvModelName.setText(R.string.rvc_cover_select_model)
            tvModelSubtitle.text = "点击切换模型或导入 .pth / .index"
            modelMetaScroll.visibility = View.GONE
            synthOnnxRow.visibility = View.GONE
            return
        }
        tvModelName.text = meta.name
        tvModelSubtitle.text = "点击切换其他已导入模型"
        modelMetaScroll.visibility = View.VISIBLE
        synthOnnxRow.visibility = View.VISIBLE
        pillVersion.text = meta.version
        pillRate.text = meta.sampleRate
        pillSpeakers.text = "${meta.speakers} 说话人"
        pillF0.text = if (meta.ifF0) "支持 F0" else "无 F0"
        pillIndex.text = if (meta.hasIndex) "已绑定 .index" else "未绑定索引 · 点击上传"
    }

    fun renderOnnxState(installed: Boolean, label: String, buttonText: String) {
        tvOnnxState.text = label
        btnInstallOnnx.text = buttonText
        btnInstallOnnx.isEnabled = !installed
    }

    /** 刷新 Synthesizer ONNX 那一行：状态文案 + 按钮语义 + 导出进度条。 */
    fun renderSynthOnnx(ui: SynthOnnxUi) {
        synthOnnxReady = ui.state == "ready"
        tvSynthOnnxState.text = if (ui.error.isNullOrEmpty()) ui.label else "${ui.label}\n${ui.error}"
        btnExportSynthOnnx.text = ui.buttonText
        btnExportSynthOnnx.isEnabled = ui.buttonEnabled
        if (ui.state == "exporting") {
            synthOnnxProgress.visibility = View.VISIBLE
            synthOnnxProgress.isIndeterminate = false
            synthOnnxProgress.setProgressCompat(ui.progress.coerceIn(0, 100), true)
        } else {
            synthOnnxProgress.visibility = View.GONE
        }
    }

    fun renderSelectedAudio(name: String?, sizeText: String?, playing: Boolean = false) {
        if (name.isNullOrEmpty()) {
            audioEmptyBox.visibility = View.VISIBLE
            audioSelectedBox.visibility = View.GONE
            audioSeekBar.progress = 0
            audioSeekBar.max = 0
            audioDurationMs = 0
        } else {
            audioEmptyBox.visibility = View.GONE
            audioSelectedBox.visibility = View.VISIBLE
            tvAudioName.text = name
            tvAudioSize.text = sizeText.orEmpty()
            btnAudioPlay.setImageResource(if (playing) R.drawable.rvc_ic_pause else R.drawable.rvc_ic_play)
        }
    }

    /**
     * 刷新输入音频的播放位置。
     *
     * 拖动中直接返回 —— 手指按着滑块时若被定时器改写，滑块会跳回原处，
     * 用户看到的就是"拖不动"。
     */
    fun renderAudioProgress(positionMs: Int, durationMs: Int) {
        if (draggingAudio) return
        audioDurationMs = durationMs
        if (durationMs <= 0) {
            audioSeekBar.max = 0
            audioSeekBar.progress = 0
            return
        }
        if (audioSeekBar.max != durationMs) audioSeekBar.max = durationMs
        audioSeekBar.progress = positionMs.coerceIn(0, durationMs)
    }

    /** 刷新成品音频的播放位置，拖动中同样不覆盖。 */
    fun renderResultProgress(positionMs: Int, durationMs: Int) {
        if (draggingResult) return
        resultDurationMs = durationMs
        if (durationMs <= 0) {
            resultSeekBar.max = 0
            resultSeekBar.progress = 0
            return
        }
        if (resultSeekBar.max != durationMs) resultSeekBar.max = durationMs
        resultSeekBar.progress = positionMs.coerceIn(0, durationMs)
    }

    fun renderPresets(presetNames: List<String>, activeName: String? = null) {
        presetChips.removeAllViews()
        presetNames.forEach { name ->
            val chip = Chip(context).apply {
                text = name
                isCheckable = true
                isChecked = name == activeName
                setOnClickListener { callbacks.onSelectPreset(name) }
                setOnLongClickListener {
                    MaterialAlertDialogBuilder(context)
                        .setTitle("删除预设")
                        .setMessage("确认删除预设 ${name}？")
                        .setPositiveButton("删除") { _, _ -> callbacks.onDeletePreset(name) }
                        .setNegativeButton("取消", null)
                        .show()
                    true
                }
            }
            presetChips.addView(chip)
        }
    }

    fun renderParams(params: RvcParamsUi) {
        currentParams = params
        sliderKey.setValue(params.key.toFloat())
        sliderIndexRate.setValue(params.indexRate)
        sliderFilterRadius.setValue(params.filterRadius.toFloat())
        sliderRmsMix.setValue(params.rmsMixRate)
        sliderProtect.setValue(params.protect)
        val chipId = when (params.method) {
            "pm" -> R.id.rvc_chip_method_pm
            "crepe" -> R.id.rvc_chip_method_crepe
            "rmvpe" -> R.id.rvc_chip_method_rmvpe
            else -> R.id.rvc_chip_method_harvest
        }
        methodChips.check(chipId)
    }

    fun renderMethodHint(visible: Boolean, text: String = "", buttonText: String = "安装") {
        methodHintBox.visibility = if (visible) View.VISIBLE else View.GONE
        tvMethodHint.text = text
        btnMethodHintInstall.text = buttonText
    }

    fun renderConvertProgress(state: ConvertProgressUi) {
        btnConvert.isEnabled = !state.running
        btnConvert.text = if (state.running) "正在转换…" else context.getString(R.string.rvc_cover_start)
        progressCard.visibility = if (state.running || state.error != null) View.VISIBLE else View.GONE
        // 秒表每秒都会进来一次，进度值没变时不要重启动画，
        // 否则进度条的流动效果会被每秒打断一次，看起来一顿一顿的。
        val pct = state.progress.coerceIn(0, 100)
        if (pct != lastProgressPct) {
            lastProgressPct = pct
            convertProgress.setProgressCompat(pct, true)
        }
        // 百分比旁边带上已用时间。只有百分比的话，用户分不清是卡死了
        // 还是在慢慢跑 —— 秒数在走就说明还活着。
        val pctText = String.format(Locale.US, "%d%%", pct)
        tvConvertPct.text = if (state.elapsedSec > 0) {
            String.format(Locale.US, "%s · %ds", pctText, state.elapsedSec)
        } else {
            pctText
        }
        tvConvertStage.text = state.error ?: state.stage.ifEmpty { "处理中" }
        tvConvertMsg.text = state.errorTrace ?: state.message
    }

    fun renderResult(result: ConvertResultUi?, playing: Boolean = false) {
        currentResultFile = result?.outputFilename
        if (result == null) {
            resultCard.visibility = View.GONE
            resultSeekBar.progress = 0
            resultSeekBar.max = 0
            resultDurationMs = 0
            return
        }
        resultCard.visibility = View.VISIBLE
        tvResultStatus.text = result.statusText
        tvResultElapsed.text = result.elapsedText
        btnResultPlay.setImageResource(if (playing) R.drawable.rvc_ic_pause else R.drawable.rvc_ic_play)
    }
}
