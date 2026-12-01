package com.rvc.android.env

import android.content.Context

/**
 * 简单的 SharedPreferences 配置封装。
 */
object EnvSettings {
    private const val PREFS = "rvc-env"
    private const val KEY_INSTALLED = "installed"

    fun isInstalled(ctx: Context): Boolean = prefs(ctx).getBoolean(KEY_INSTALLED, false)

    fun setInstalled(ctx: Context, v: Boolean) {
        prefs(ctx).edit().putBoolean(KEY_INSTALLED, v).apply()
    }

    private fun prefs(ctx: Context) =
        ctx.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
}
