package com.rvc.android.ui.widget

import android.content.Context
import android.util.AttributeSet
import android.view.LayoutInflater
import android.widget.LinearLayout
import android.widget.TextView
import com.google.android.material.slider.Slider
import com.rvc.android.R
import java.util.Locale
import kotlin.math.roundToInt

/**
 * Infinite-RVC 新版参数滑条控件：标题 + 胶囊数值 + 微调按钮(-/+) + Material 3 Slider。
 */
class RvcParamSliderView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyleAttr: Int = 0
) : LinearLayout(context, attrs, defStyleAttr) {

    private val tvLabel: TextView
    private val tvValue: TextView
    private val btnMinus: TextView
    private val btnPlus: TextView
    private val slider: Slider

    private var stepSizeValue: Float = 1f
    private var formatter: (Float) -> String = { it.toString() }
    private var onValueChanged: ((Float) -> Unit)? = null
    private var suppressCallback = false

    init {
        orientation = VERTICAL
        LayoutInflater.from(context).inflate(R.layout.view_rvc_param_slider, this, true)
        tvLabel = findViewById(R.id.rvc_slider_label)
        tvValue = findViewById(R.id.rvc_slider_value)
        btnMinus = findViewById(R.id.rvc_slider_minus)
        btnPlus = findViewById(R.id.rvc_slider_plus)
        slider = findViewById(R.id.rvc_slider_control)

        slider.addOnChangeListener { _, value, _ ->
            tvValue.text = formatter(value)
            if (!suppressCallback) onValueChanged?.invoke(value)
        }
        btnMinus.setOnClickListener {
            val next = (slider.value - stepSizeValue).coerceAtLeast(slider.valueFrom)
            setValue(next, notify = true)
        }
        btnPlus.setOnClickListener {
            val next = (slider.value + stepSizeValue).coerceAtMost(slider.valueTo)
            setValue(next, notify = true)
        }
    }

    fun configure(
        label: String,
        min: Float,
        max: Float,
        step: Float,
        initial: Float,
        valueFormatter: (Float) -> String = { v ->
            if (step >= 1f) v.roundToInt().toString()
            else String.format(Locale.US, "%.2f", v)
        },
        listener: (Float) -> Unit
    ) {
        tvLabel.text = label
        stepSizeValue = step
        formatter = valueFormatter
        onValueChanged = listener
        suppressCallback = true
        slider.valueFrom = min
        slider.valueTo = max
        slider.stepSize = step
        slider.value = initial.coerceIn(min, max)
        tvValue.text = formatter(slider.value)
        suppressCallback = false
    }

    fun setValue(value: Float, notify: Boolean = false) {
        val clamped = value.coerceIn(slider.valueFrom, slider.valueTo)
        suppressCallback = !notify
        slider.value = clamped
        tvValue.text = formatter(clamped)
        suppressCallback = false
    }

    fun getValue(): Float = slider.value
}
