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

/** 与 `GsvAcoustic` 的 `CACHE_MIN_STEPS` 保持一致：低于 16 步 cache-dit 无收益。 */
private const val CACHE_MIN_STEPS = 16

/**
 * GPT-SoVITS TTS Tab 控制器：
 * 支持目标文本与语种、V4 / V5 Turbo 两种底模版本、CPU/GPU/NPU 后端、
 * 3–10s 参考音频与提示文本、采样步数 / Temperature / Top-K / Top-P / 切分策略 / Cache-DiT、
 * 实时合成进度、成品试听导出及可选 RVC 二次变声联动。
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
    private val versionChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_model_version)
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
    private val voiceModeChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_voice_mode)
    private val tvSectionRef: View = root.findViewById(R.id.rvc_tv_section_ref)
    private val cardRef: View = root.findViewById(R.id.rvc_card_tts_ref)

    private val btnResetParams: View = root.findViewById(R.id.rvc_btn_tts_reset_params)
    private val sliderRate: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_rate)
    private val sliderSteps: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_steps)
    private val sliderTemperature: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_temperature)
    private val sliderTopK: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_top_k)
    private val sliderTopP: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_top_p)
    private val splitChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_split_method)
    private val switchCacheDit: MaterialSwitch = root.findViewById(R.id.rvc_switch_tts_cache_dit)
    private val tvCacheDitTitle: TextView = root.findViewById(R.id.rvc_tv_tts_cache_dit_title)
    private val tvCacheDitDesc: TextView = root.findViewById(R.id.rvc_tv_tts_cache_dit_desc)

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

    private var currentVoiceId = "v4_default"
    private var currentTextLang = "auto"
    private var currentVersion = "v4"
    private var currentDevice = "auto"
    private var currentRefAudioPath: String? = null
    private var currentPromptLang = "auto"
    private var currentSplitMethod = "cut5"

    /**
     * 音色模式。
     *
     * 默认音色只用内置参考音频，不需要用户填参考文本；克隆音色才展开
     * 「参考音频 + 提示文本」整块。之前两块同时显示，用户不知道该填哪个。
     */
    private var cloneMode = false

    private var rate = 1.0f
    private var sampleSteps = 32
    private var temperature = 1.0f
    private var topK = 15
    private var topP = 1.0f

    init {
        setupTextListeners()
        setupModelAndRefListeners()
        setupSamplingSliders()
        setupActionListeners()
        applyVoiceMode()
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
        rowVoice.setOnClickListener { callbacks.onPickVoice(currentVersion) }
        btnImportModel.setOnClickListener { callbacks.onImportTtsModel() }
        root.findViewById<android.view.View>(R.id.rvc_btn_tts_manage_models)
            .setOnClickListener { callbacks.onManageTtsModels() }

        versionChips.setOnCheckedStateChangeListener { _, checkedIds ->
            currentVersion = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_ver_v5 -> "v5"
                else -> "v4"
            }
            // V4 / V5 Turbo 都是蒸馏过的少步模型，默认 4 步即可出好结果
            sampleSteps = 4
            sliderSteps.setValue(sampleSteps.toFloat())
            switchCacheDit.isChecked = false
            refreshCacheDitAvailability()
            callbacks.onSelectVersion(currentVersion)
        }

        deviceChips.setOnCheckedStateChangeListener { _, checkedIds ->
            currentDevice = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_dev_cpu -> "cpu"
                R.id.rvc_chip_dev_gpu -> "gpu"
                R.id.rvc_chip_dev_npu -> "npu"
                else -> "auto"
            }
            callbacks.onSelectDevice(currentDevice)
        }

        refEmptyBox.setOnClickListener { callbacks.onSelectRefAudio() }
        btnRefReplace.setOnClickListener { callbacks.onSelectRefAudio() }
        btnRefPlay.setOnClickListener { callbacks.onToggleRefAudioPlay() }
        btnRefRemove.setOnClickListener { callbacks.onRemoveRefAudio() }

        voiceModeChips.setOnCheckedStateChangeListener { _, checkedIds ->
            cloneMode = checkedIds.firstOrNull() == R.id.rvc_chip_mode_clone
            applyVoiceMode()
        }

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

    /**
     * 按当前模式显示/隐藏「参考音频 + 提示文本」整块。
     *
     * 默认音色下这块是多余的，藏起来能让页面短一半。
     */
    private fun applyVoiceMode() {
        val v = if (cloneMode) View.VISIBLE else View.GONE
        tvSectionRef.visibility = v
        cardRef.visibility = v
    }

    private fun setupSamplingSliders() {
        sliderRate.configure(
            label = "语速 (Speed Factor)", min = 0.5f, max = 2.0f, step = 0.05f, initial = rate,
            valueFormatter = { v -> String.format(Locale.US, "%.2fx", v) }
        ) { rate = it }

        sliderSteps.configure(
            label = "采样步数 (Sample Steps)", min = 4f, max = 32f, step = 2f, initial = sampleSteps.toFloat(),
            valueFormatter = { v -> "${v.roundToInt()} 步" }
        ) {
            sampleSteps = it.roundToInt()
            refreshCacheDitAvailability()
        }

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
            sampleSteps = 32
            temperature = 1.0f
            topK = 15
            topP = 1.0f
            sliderRate.setValue(rate)
            sliderSteps.setValue(sampleSteps.toFloat())
            sliderTemperature.setValue(temperature)
            sliderTopK.setValue(topK.toFloat())
            sliderTopP.setValue(topP)
            splitChips.check(R.id.rvc_chip_split_cut5)
            switchCacheDit.isChecked = false
            refreshCacheDitAvailability()
        }
    }

    /**
     * Cache-DiT 只在步数 ≥ 16 时有收益。
     *
     * 上游 `cache_dit.py` 的 `auto` 策略把 `AUTO_MIN_STEPS` 定在 16，低于这个
     * 步数直接返回 `fn=0`；4 步蒸馏模型的每一步都在大幅改变速度场，跳任何一步
     * 都会听出破音。所以这里直接置灰，而不是让用户点了没反应。
     */
    private fun refreshCacheDitAvailability() {
        val usable = sampleSteps >= CACHE_MIN_STEPS
        switchCacheDit.isEnabled = usable
        tvCacheDitTitle.alpha = if (usable) 1f else 0.38f
        tvCacheDitDesc.alpha = if (usable) 1f else 0.38f
        if (!usable) switchCacheDit.isChecked = false
    }

    private fun setupActionListeners() {
        btnSynthesize.setOnClickListener {
            callbacks.onSynthesize(
                TtsRequestUi(
                    text = etText.text?.toString()?.trim().orEmpty(),
                    engine = "gsv",
                    voiceId = currentVoiceId,
                    rate = rate,
                    pitch = 0,
                    volume = 100,
                    applyRvc = switchApplyRvc.isChecked,
                    textLang = currentTextLang,
                    modelVersion = currentVersion,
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

    // ---- Public Render APIs ----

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

    /** 由外部把「应用到翻唱音色」开关打开（选中音色时自动置位）。 */
    fun setApplyRvc(checked: Boolean) {
        switchApplyRvc.isChecked = checked
    }

    fun renderLinkedRvcModel(modelName: String?) {
        tvRvcModel.text = if (modelName.isNullOrEmpty()) {
            "零样本即可直出；如需二次变声请先在翻唱页选择模型"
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
