package com.rvc.android.ui.widget

import com.rvc.android.R
import android.content.Context
import android.util.AttributeSet
import android.view.LayoutInflater
import android.widget.LinearLayout
import android.widget.SeekBar
import android.widget.TextView
import kotlin.math.abs
import kotlin.math.roundToInt

/**
 * 参数滑条：标题 + 当前值 + SeekBar，支持小数步长。
 *
 * SeekBar 只有整数刻度，所以内部把 [psMin, psMax] 按 step 映射成 0..N 的整数档位，
 * 对外暴露 float 值。小数步长（如 0.01）也能精确落到刻度上。
 */
class ParamSlider @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
    defStyle: Int = 0,
) : LinearLayout(context, attrs, defStyle) {

    private val labelView: TextView
    private val valueView: TextView
    private val seek: SeekBar
    private val hintView: TextView

    private var min = 0f
    private var max = 1f
    private var step = 1f
    private var suffix = ""
    private var integer = false
    private var steps = 1

    var onValueChanged: ((Float) -> Unit)? = null

    var value: Float
        get() = fromProgress(seek.progress)
        set(v) {
            seek.progress = toProgress(v)
            render(v)
        }

    init {
        LayoutInflater.from(context).inflate(R.layout.view_param_slider, this, true)
        orientation = VERTICAL
        labelView = findViewById(R.id.paramLabel)
        valueView = findViewById(R.id.paramValue)
        seek = findViewById(R.id.paramSeek)
        hintView = findViewById(R.id.paramHint)

        val a = context.obtainStyledAttributes(attrs, R.styleable.ParamSlider, defStyle, 0)
        try {
            labelView.text = a.getString(R.styleable.ParamSlider_psLabel) ?: ""
            min = a.getFloat(R.styleable.ParamSlider_psMin, 0f)
            max = a.getFloat(R.styleable.ParamSlider_psMax, 1f)
            step = a.getFloat(R.styleable.ParamSlider_psStep, 1f).takeIf { it > 0f } ?: 1f
            suffix = a.getString(R.styleable.ParamSlider_psSuffix) ?: ""
            integer = a.getBoolean(R.styleable.ParamSlider_psInteger, false)
            val hint = a.getString(R.styleable.ParamSlider_psHint)
            val def = a.getFloat(R.styleable.ParamSlider_psDefault, min)

            if (!hint.isNullOrEmpty()) {
                hintView.text = hint
                hintView.visibility = VISIBLE
            }

            // 档位总数：区间内按 step 切分的段数
            steps = (((max - min) / step).roundToInt()).coerceAtLeast(1)
            seek.max = steps
            seek.progress = toProgress(def)
            render(def)
        } finally {
            a.recycle()
        }

        seek.setOnSeekBarChangeListener(object : SeekBar.OnSeekBarChangeListener {
            override fun onProgressChanged(sb: SeekBar?, progress: Int, fromUser: Boolean) {
                val v = fromProgress(progress)
                render(v)
                if (fromUser) onValueChanged?.invoke(v)
            }

            override fun onStartTrackingTouch(sb: SeekBar?) = Unit
            override fun onStopTrackingTouch(sb: SeekBar?) = Unit
        })
    }

    private fun toProgress(v: Float): Int {
        val clamped = v.coerceIn(min, max)
        return (((clamped - min) / step).roundToInt()).coerceIn(0, steps)
    }

    private fun fromProgress(p: Int): Float {
        val raw = min + p * step
        return if (integer) raw.roundToInt().toFloat() else raw
    }

    private fun render(v: Float) {
        valueView.text = if (integer) {
            "${v.roundToInt()}$suffix"
        } else {
            val decimals = if (step >= 1f) 0 else decimalsOf(step)
            String.format("%.${decimals}f", v) + suffix
        }
    }

    private fun decimalsOf(step: Float): Int {
        var d = 0
        var s = step
        while (abs(s - s.roundToInt()) > 1e-6f && d < 4) {
            s *= 10
            d++
        }
        return d
    }
}
