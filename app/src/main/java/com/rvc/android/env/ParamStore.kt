package com.rvc.android.env

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject

/** 六项翻唱参数及命名预设；不保存模型名。 */
object ParamStore {
    data class Params(
        val key: Float = 0f,
        val method: Int = 0,
        val index: Float = .55f,
        val filter: Float = 3f,
        val rms: Float = 1f,
        val protect: Float = .33f,
    ) {
        fun toJson() = JSONObject().put("key", key).put("method", method)
            .put("index", index).put("filter", filter).put("rms", rms).put("protect", protect)
        companion object {
            fun from(json: JSONObject) = Params(
                json.optDouble("key", 0.0).toFloat(),
                json.optInt("method", 0),
                json.optDouble("index", .55).toFloat(),
                json.optDouble("filter", 3.0).toFloat(),
                json.optDouble("rms", 1.0).toFloat(),
                json.optDouble("protect", .33).toFloat(),
            )
        }
    }
    data class Preset(val name: String, val params: Params)
    private fun prefs(ctx: Context) = ctx.getSharedPreferences("rvc-ui", Context.MODE_PRIVATE)
    fun last(ctx: Context): Params = try {
        Params.from(JSONObject(prefs(ctx).getString("param_last", "{}") ?: "{}"))
    } catch (_: Exception) { Params() }
    fun saveLast(ctx: Context, p: Params) = prefs(ctx).edit().putString("param_last", p.toJson().toString()).apply()
    fun presets(ctx: Context): List<Preset> = try {
        val arr = JSONArray(prefs(ctx).getString("param_presets", "[]") ?: "[]")
        (0 until arr.length()).mapNotNull { i ->
            val o = arr.optJSONObject(i) ?: return@mapNotNull null
            val name = o.optString("name").takeIf { it.isNotBlank() } ?: return@mapNotNull null
            Preset(name, Params.from(o.optJSONObject("params") ?: JSONObject()))
        }
    } catch (_: Exception) { emptyList() }
    fun savePreset(ctx: Context, name: String, params: Params) {
        val arr = JSONArray()
        presets(ctx).filter { it.name != name }.forEach { arr.put(JSONObject().put("name", it.name).put("params", it.params.toJson())) }
        arr.put(JSONObject().put("name", name).put("params", params.toJson()))
        prefs(ctx).edit().putString("param_presets", arr.toString()).apply()
    }
    fun deletePreset(ctx: Context, name: String) {
        val arr = JSONArray()
        presets(ctx).filter { it.name != name }.forEach { arr.put(JSONObject().put("name", it.name).put("params", it.params.toJson())) }
        prefs(ctx).edit().putString("param_presets", arr.toString()).apply()
    }
    fun noticeExpanded(ctx: Context) = prefs(ctx).getBoolean("notice_expanded", false)
    fun setNoticeExpanded(ctx: Context, value: Boolean) = prefs(ctx).edit().putBoolean("notice_expanded", value).apply()
    fun autoDeleteInput(ctx: Context) = prefs(ctx).getBoolean("auto_delete_input", false)
    fun setAutoDeleteInput(ctx: Context, value: Boolean) = prefs(ctx).edit().putBoolean("auto_delete_input", value).apply()
}
