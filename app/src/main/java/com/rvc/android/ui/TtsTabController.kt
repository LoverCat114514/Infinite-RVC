package com.rvc.android.ui

import android.content.ClipboardManager
import android.content.Context
import android.text.Editable
import android.text.TextWatcher
import android.view.View
import android.widget.EditText
import android.widget.ImageButton
import android.widget.TextView
import com.google.android.material.button.MaterialButton
import com.google.android.material.chip.ChipGroup
import com.google.android.material.materialswitch.MaterialSwitch
import com.google.android.material.progressindicator.LinearProgressIndicator
import com.rvc.android.R
import com.rvc.android.ui.widget.RvcParamSliderView
import java.util.Locale
import kotlin.math.roundToInt

/**
 * GPT-Sovitis (GPT-SoVITS V5) Tab 控制器：
 * 完整支持目标文本与语种、V5 Turbo/Dev 模式、Vulkan/QNN/CPU 后端选择、
 * 3–10s 参考音频与提示文本、采样步数 / Temperature / Top-K / Top-P / 切分策略 / Cache-DiT、
 * 实时合成进度、48kHz 成品试听导出及可选 RVC 二次变声联动。
 */
class TtsTabController(
    private val context: Context,
    private val root: View,
    private val callbacks: TtsCallbacks
) {
    private val statusBanner: View = root.findViewById(R.id.rvc_tts_status_banner)
    private val etText: EditText = root.findViewById(R.id.rvc_et_tts_text)
    private val tvCharCount: TextView = root.findViewById(R.id.rvc_tv_tts_char_count)
    private val btnPaste: View = root.findViewById(R.id.rvc_btn_tts_paste)
    private val btnClear: View = root.findViewById(R.id.rvc_btn_tts_clear)
    private val textLangChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_text_lang)

    private val rowVoice: View = root.findViewById(R.id.rvc_row_tts_voice)
    private val tvVoice: TextView = root.findViewById(R.id.rvc_tv_tts_voice)
    private val btnImportModel: MaterialButton = root.findViewById(R.id.rvc_btn_tts_import_model)
    private val variantChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_v5_variant)
    private val deviceChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_tts_device)

    private val refEmptyBox: View = root.findViewById(R.id.rvc_tts_ref_empty_box)
    private val refSelectedBox: View = root.findViewById(R.id.rvc_tts_ref_selected_box)
    private val btnRefPlay: ImageButton = root.findViewById(R.id.rvc_btn_tts_ref_play)
    private val tvRefName: TextView = root.findViewById(R.id.rvc_tv_tts_ref_name)
    private val tvRefMeta: TextView = root.findViewById(R.id.rvc_tv_tts_ref_meta)
    private val btnRefReplace: MaterialButton = root.findViewById(R.id.rvc_btn_tts_ref_replace)
    private val btnRefRemove: ImageButton = root.findViewById(R.id.rvc_btn_tts_ref_remove)
    private val promptLangChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_prompt_lang)
    private val etPromptText: EditText = root.findViewById(R.id.rvc_et_tts_prompt_text)

    private val btnResetParams: View = root.findViewById(R.id.rvc_btn_tts_reset_params)
    private val sliderRate: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_rate)
    private val sliderSteps: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_steps)
    private val sliderTemperature: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_temperature)
    private val sliderTopK: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_top_k)
    private val sliderTopP: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_top_p)
    private val splitChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_split_method)
    private val switchCacheDit: MaterialSwitch = root.findViewById(R.id.rvc_switch_tts_cache_dit)

    private val switchApplyRvc: MaterialSwitch = root.findViewById(R.id.rvc_switch_tts_apply_rvc)
    private val tvRvcModel: TextView = root.findViewById(R.id.rvc_tv_tts_rvc_model)

    private val btnSynthesize: MaterialButton = root.findViewById(R.id.rvc_btn_tts_synthesize)
    private val progressCard: View = root.findViewById(R.id.rvc_tts_progress_card)
    private val tvProgressStage: TextView = root.findViewById(R.id.rvc_tv_tts_progress_stage)
    private val tvProgressPct: TextView = root.findViewById(R.id.rvc_tv_tts_progress_pct)
    private val progressBar: LinearProgressIndicator = root.findViewById(R.id.rvc_tts_progress_bar)
    private val tvProgressMsg: TextView = root.findViewById(R.id.rvc_tv_tts_progress_msg)

    private val resultCard: View = root.findViewById(R.id.rvc_tts_result_card)
    private val tvResultTitle: TextView = root.findViewById(R.id.rvc_tv_tts_result_title)
    private val tvResultMeta: TextView = root.findViewById(R.id.rvc_tv_tts_result_meta)
    private val btnPlay: ImageButton = root.findViewById(R.id.rvc_btn_tts_play)
    private val btnExport: MaterialButton = root.findViewById(R.id.rvc_btn_tts_export)
    private val btnSendCover: MaterialButton = root.findViewById(R.id.rvc_btn_tts_send_cover)

    private var currentVoiceId = "v5turbo_default"
    private var currentTextLang = "auto"
    private var currentVariant = "v5turbo"
    private var currentDevice = "auto"
    private var currentRefAudioPath: String? = null
    private var currentPromptLang = "auto"
    private var currentSplitMethod = "cut5"

    private var rate = 1.0f
    private var sampleSteps = 4
    private var temperature = 1.0f
    private var topK = 15
    private var topP = 1.0f

    init {
        setupTextListeners()
        setupModelAndRefListeners()
        setupSamplingSliders()
        setupActionListeners()
    }

    private fun setupTextListeners() {
        etText.addTextChangedListener(object : TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, st: Int, c: Int, a: Int) = Unit
            override fun onTextChanged(s: CharSequence?, st: Int, b: Int, c: Int) {
                tvCharCount.text = "${s?.length ?: 0} 字"
            }
            override fun afterTextChanged(s: Editable?) = Unit
        })

        btnPaste.setOnClickListener {
            val cm = context.getSystemService(Context.CLIPBOARD_SERVICE) as? ClipboardManager
            val clip = cm?.primaryClip?.getItemAt(0)?.coerceToText(context)?.toString().orEmpty()
            if (clip.isNotEmpty()) etText.setText(clip)
        }
        btnClear.setOnClickListener { etText.setText("") }

        textLangChips.setOnCheckedStateChangeListener { _, checkedIds ->
            currentTextLang = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_tlang_zh -> "zh"
                R.id.rvc_chip_tlang_en -> "en"
                R.id.rvc_chip_tlang_ja -> "ja"
                R.id.rvc_chip_tlang_ko -> "ko"
                R.id.rvc_chip_tlang_yue -> "yue"
                else -> "auto"
            }
        }
    }

    private fun setupModelAndRefListeners() {
        rowVoice.setOnClickListener { callbacks.onPickVoice(currentVariant) }
        btnImportModel.setOnClickListener { callbacks.onImportTtsModel() }

        variantChips.setOnCheckedStateChangeListener { _, checkedIds ->
            val isDev = checkedIds.firstOrNull() == R.id.rvc_chip_v5_dev
            currentVariant = if (isDev) "v5dev" else "v5turbo"
            sampleSteps = if (isDev) 32 else 4
            sliderSteps.setValue(sampleSteps.toFloat())
            switchCacheDit.isChecked = isDev
        }

        deviceChips.setOnCheckedStateChangeListener { _, checkedIds ->
            currentDevice = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_dev_vulkan -> "vulkan"
                R.id.rvc_chip_dev_qnn -> "qnn"
                R.id.rvc_chip_dev_cpu -> "cpu"
                else -> "auto"
            }
        }

        refEmptyBox.setOnClickListener { callbacks.onSelectRefAudio() }
        btnRefReplace.setOnClickListener { callbacks.onSelectRefAudio() }
        btnRefPlay.setOnClickListener { callbacks.onToggleRefAudioPlay() }
        btnRefRemove.setOnClickListener { callbacks.onRemoveRefAudio() }

        promptLangChips.setOnCheckedStateChangeListener { _, checkedIds ->
            currentPromptLang = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_plang_zh -> "zh"
                R.id.rvc_chip_plang_en -> "en"
                R.id.rvc_chip_plang_ja -> "ja"
                R.id.rvc_chip_plang_ko -> "ko"
                R.id.rvc_chip_plang_yue -> "yue"
                else -> "auto"
            }
        }
    }

    private fun setupSamplingSliders() {
        sliderRate.configure(
            label = "语速 (Speed Factor)", min = 0.5f, max = 2.0f, step = 0.05f, initial = rate,
            valueFormatter = { v -> String.format(Locale.US, "%.2fx", v) }
        ) { rate = it }

        sliderSteps.configure(
            label = "采样步数 (Sample Steps)", min = 4f, max = 32f, step = 2f, initial = sampleSteps.toFloat(),
            valueFormatter = { v -> "${v.roundToInt()} 步" }
        ) { sampleSteps = it.roundToInt() }

        sliderTemperature.configure(
            label = "随机温度 (Temperature)", min = 0.1f, max = 2.0f, step = 0.05f, initial = temperature
        ) { temperature = it }

        sliderTopK.configure(
            label = "Top-K 采样", min = 1f, max = 50f, step = 1f, initial = topK.toFloat()
        ) { topK = it.roundToInt() }

        sliderTopP.configure(
            label = "Top-P 核采样", min = 0.1f, max = 1.0f, step = 0.05f, initial = topP
        ) { topP = it }

        splitChips.setOnCheckedStateChangeListener { _, checkedIds ->
            currentSplitMethod = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_split_cut3 -> "cut3"
                R.id.rvc_chip_split_cut0 -> "cut0"
                else -> "cut5"
            }
        }

        btnResetParams.setOnClickListener {
            rate = 1.0f
            sampleSteps = if (currentVariant == "v5dev") 32 else 4
            temperature = 1.0f
            topK = 15
            topP = 1.0f
            sliderRate.setValue(rate)
            sliderSteps.setValue(sampleSteps.toFloat())
            sliderTemperature.setValue(temperature)
            sliderTopK.setValue(topK.toFloat())
            sliderTopP.setValue(topP)
            splitChips.check(R.id.rvc_chip_split_cut5)
            switchCacheDit.isChecked = currentVariant == "v5dev"
        }
    }

    private fun setupActionListeners() {
        btnSynthesize.setOnClickListener {
            callbacks.onSynthesize(
                TtsRequestUi(
                    text = etText.text?.toString()?.trim().orEmpty(),
                    engine = "gsv_v5",
                    voiceId = currentVoiceId,
                    rate = rate,
                    pitch = 0,
                    volume = 100,
                    applyRvc = switchApplyRvc.isChecked,
                    textLang = currentTextLang,
                    v5Variant = currentVariant,
                    device = currentDevice,
                    refAudioPath = currentRefAudioPath,
                    promptText = etPromptText.text?.toString()?.trim().orEmpty(),
                    promptLang = currentPromptLang,
                    sampleSteps = sampleSteps,
                    temperature = temperature,
                    topK = topK,
                    topP = topP,
                    textSplitMethod = currentSplitMethod,
                    cacheDit = switchCacheDit.isChecked
                )
            )
        }
        btnPlay.setOnClickListener { callbacks.onToggleTtsPlay() }
        btnExport.setOnClickListener { callbacks.onExportTtsResult() }
        btnSendCover.setOnClickListener { callbacks.onSendTtsToCover() }
    }

    // ---- Public Render APIs (向后兼容 v0.0.10 + V5 新增渲染方法) ----

    fun setPendingBannerVisible(visible: Boolean) {
        statusBanner.visibility = if (visible) View.VISIBLE else View.GONE
    }

    fun renderVoice(voiceId: String, displayName: String) {
        currentVoiceId = voiceId
        tvVoice.text = displayName
    }

    fun renderRefAudio(path: String?, displayName: String?, metaText: String? = null, playing: Boolean = false) {
        currentRefAudioPath = path
        if (path.isNullOrEmpty() || displayName.isNullOrEmpty()) {
            refEmptyBox.visibility = View.VISIBLE
            refSelectedBox.visibility = View.GONE
        } else {
            refEmptyBox.visibility = View.GONE
            refSelectedBox.visibility = View.VISIBLE
            tvRefName.text = displayName
            tvRefMeta.text = metaText ?: "3–10s 干声参考"
            btnRefPlay.setImageResource(if (playing) R.drawable.rvc_ic_pause else R.drawable.rvc_ic_play)
        }
    }

    fun renderLinkedRvcModel(modelName: String?) {
        tvRvcModel.text = if (modelName.isNullOrEmpty()) {
            "V5 支持零样本直出；如需二次变声请先在翻唱页选择模型"
        } else {
            "开启后将套用翻唱模型：$modelName"
        }
    }

    fun renderSynthesizing(running: Boolean) {
        btnSynthesize.isEnabled = !running
        btnSynthesize.text = if (running) "正在合成…" else context.getString(R.string.rvc_tts_start)
        if (!running) progressCard.visibility = View.GONE
    }

    fun renderProgress(running: Boolean, progress: Int, stage: String, message: String = "") {
        renderSynthesizing(running)
        progressCard.visibility = if (running) View.VISIBLE else View.GONE
        progressBar.setProgressCompat(progress.coerceIn(0, 100), true)
        tvProgressPct.text = String.format(Locale.US, "%d%%", progress.coerceIn(0, 100))
        tvProgressStage.text = stage.ifEmpty { "正在合成…" }
        tvProgressMsg.text = message
    }

    fun renderResult(visible: Boolean, title: String = "合成完成", playing: Boolean = false, meta: String = "48kHz WAV") {
        resultCard.visibility = if (visible) View.VISIBLE else View.GONE
        tvResultTitle.text = title
        tvResultMeta.text = meta
        btnPlay.setImageResource(if (playing) R.drawable.rvc_ic_pause else R.drawable.rvc_ic_play)
    }
}
