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
import com.rvc.android.R
import com.rvc.android.ui.widget.RvcParamSliderView
import java.util.Locale
import kotlin.math.roundToInt

/**
 * TTS Tab 控制器：提供文本输入、合成引擎/发音人选择、语速/音调/音量控制、
 * RVC 音色联动开关及合成试听/导出/一键发到翻唱工作台 UI。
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

    private val engineChips: ChipGroup = root.findViewById(R.id.rvc_chip_group_tts_engine)
    private val rowVoice: View = root.findViewById(R.id.rvc_row_tts_voice)
    private val tvVoice: TextView = root.findViewById(R.id.rvc_tv_tts_voice)

    private val sliderRate: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_rate)
    private val sliderPitch: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_pitch)
    private val sliderVolume: RvcParamSliderView = root.findViewById(R.id.rvc_tts_param_volume)

    private val switchApplyRvc: MaterialSwitch = root.findViewById(R.id.rvc_switch_tts_apply_rvc)
    private val tvRvcModel: TextView = root.findViewById(R.id.rvc_tv_tts_rvc_model)

    private val btnSynthesize: MaterialButton = root.findViewById(R.id.rvc_btn_tts_synthesize)
    private val resultCard: View = root.findViewById(R.id.rvc_tts_result_card)
    private val tvResultTitle: TextView = root.findViewById(R.id.rvc_tv_tts_result_title)
    private val btnPlay: ImageButton = root.findViewById(R.id.rvc_btn_tts_play)
    private val btnExport: MaterialButton = root.findViewById(R.id.rvc_btn_tts_export)
    private val btnSendCover: MaterialButton = root.findViewById(R.id.rvc_btn_tts_send_cover)

    private var currentEngine = "edge"
    private var currentVoiceId = "zh-CN-XiaoxiaoNeural"
    private var rate = 1.0f
    private var pitch = 0
    private var volume = 100

    init {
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

        engineChips.setOnCheckedStateChangeListener { _, checkedIds ->
            currentEngine = when (checkedIds.firstOrNull()) {
                R.id.rvc_chip_engine_system -> "system"
                R.id.rvc_chip_engine_local -> "local"
                else -> "edge"
            }
        }
        rowVoice.setOnClickListener { callbacks.onPickVoice(currentEngine) }

        sliderRate.configure(
            label = "语速 (Rate)", min = 0.5f, max = 2.0f, step = 0.05f, initial = rate,
            valueFormatter = { v -> String.format(Locale.US, "%.2fx", v) }
        ) { rate = it }

        sliderPitch.configure(
            label = "音调偏移 (Pitch)", min = -12f, max = 12f, step = 1f, initial = pitch.toFloat(),
            valueFormatter = { v ->
                val i = v.roundToInt()
                if (i > 0) "+$i" else i.toString()
            }
        ) { pitch = it.roundToInt() }

        sliderVolume.configure(
            label = "音量 (Volume)", min = 0f, max = 100f, step = 5f, initial = volume.toFloat(),
            valueFormatter = { v -> "${v.roundToInt()}%" }
        ) { volume = it.roundToInt() }

        btnSynthesize.setOnClickListener {
            callbacks.onSynthesize(
                TtsRequestUi(
                    text = etText.text?.toString()?.trim().orEmpty(),
                    engine = currentEngine,
                    voiceId = currentVoiceId,
                    rate = rate,
                    pitch = pitch,
                    volume = volume,
                    applyRvc = switchApplyRvc.isChecked
                )
            )
        }
        btnPlay.setOnClickListener { callbacks.onToggleTtsPlay() }
        btnExport.setOnClickListener { callbacks.onExportTtsResult() }
        btnSendCover.setOnClickListener { callbacks.onSendTtsToCover() }
    }

    fun setPendingBannerVisible(visible: Boolean) {
        statusBanner.visibility = if (visible) View.VISIBLE else View.GONE
    }

    fun renderVoice(voiceId: String, displayName: String) {
        currentVoiceId = voiceId
        tvVoice.text = displayName
    }

    fun renderLinkedRvcModel(modelName: String?) {
        tvRvcModel.text = if (modelName.isNullOrEmpty()) {
            "未选择 RVC 模型（请先在翻唱页选择模型）"
        } else {
            "联动翻唱模型：$modelName"
        }
    }

    fun renderSynthesizing(running: Boolean) {
        btnSynthesize.isEnabled = !running
        btnSynthesize.text = if (running) "正在合成…" else context.getString(R.string.rvc_tts_start)
    }

    fun renderResult(visible: Boolean, title: String = "合成完成", playing: Boolean = false) {
        resultCard.visibility = if (visible) View.VISIBLE else View.GONE
        tvResultTitle.text = title
        btnPlay.setImageResource(if (playing) R.drawable.rvc_ic_pause else R.drawable.rvc_ic_play)
    }
}
