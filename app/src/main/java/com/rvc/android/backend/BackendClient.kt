package com.rvc.android.backend

import com.rvc.android.env.EnvPaths
import com.rvc.android.log.RvcLog
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import org.json.JSONObject
import org.json.JSONArray
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.File
import java.util.concurrent.TimeUnit

/**
 * 后端 Flask 服务客户端。
 * 服务固定监听 127.0.0.1:18080，仅 App 本机访问。
 */
object BackendClient {

    private const val HOST = "127.0.0.1"
    private const val PORT = 18080
    private const val BASE = "http://$HOST:$PORT"

    private val client: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(30, TimeUnit.SECONDS)
            .readTimeout(120, TimeUnit.SECONDS)
            .writeTimeout(120, TimeUnit.SECONDS)
            .retryOnConnectionFailure(true)
            .build()
    }

    /**
     * 提交异步转换任务。返回 task_id。
     *
     * @param audioFile 待转换音频
     * @param modelName 模型名（不含 .pth）
     * @param key 变调（半音，-12~12）
     * @param method 音高提取方法 harvest/pm/crepe
     * @param indexRate 索引匹配率 0~1
     * @param filterRadius 滤波半径 0~7
     * @param rmsMixRate RMS 混合率 0~1
     * @param protect 保护参数 0~0.5
     */
    fun submitConvert(
        audioFile: File,
        modelName: String,
        key: Int = 0,
        method: String = "harvest",
        indexRate: Double = 0.55,
        filterRadius: Int = 3,
        rmsMixRate: Double = 1.0,
        protect: Double = 0.33,
        autoDeleteInput: Boolean = false,
    ): String {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "audio",
                audioFile.name,
                RequestBody.create("audio/wav".toMediaType(), audioFile)
            )
            .addFormDataPart("model", modelName)
            .addFormDataPart("key", key.toString())
            .addFormDataPart("method", method)
            .addFormDataPart("index_rate", indexRate.toString())
            .addFormDataPart("filter_radius", filterRadius.toString())
            .addFormDataPart("rms_mix_rate", rmsMixRate.toString())
            .addFormDataPart("protect", protect.toString())
            .addFormDataPart("auto_delete_input", if (autoDeleteInput) "1" else "0")
            .build()

        val req = Request.Builder()
            .url("$BASE/api/convert")
            .post(body)
            .build()

        client.newCall(req).execute().use { resp ->
            val bodyStr = resp.body?.string() ?: ""
            RvcLog.i("backend: submit convert http=${resp.code} body=$bodyStr")
            val obj = JSONObject(bodyStr)
            if (!obj.optBoolean("success", false)) {
                throw IllegalStateException(obj.optString("error", "提交转换任务失败"))
            }
            return obj.optString("task_id")
        }
    }

    /** 轮询结果。必须区分「网络抖动」和「后端明确说任务没了」—— */
    /** 前者可以重试，后者重试一万次也不会有结果。 */
    sealed class Poll {
        /** 后端明确答复任务不存在（后端重启过，任务已丢）。 */
        class Gone(val message: String) : Poll()

        /** 这一次没问到（网络/服务未就绪），可以重试。 */
        object Retry : Poll()

        class Ok(val status: TaskStatus) : Poll()
    }

    /**
     * 轮询任务状态。
     *
     * 旧实现把 404（任务不存在）、网络失败、success=false 全部压成 null，
     * 调用方只能一律「重试中…」——真机上后端被系统杀掉重启后，任务表是空的，
     * 界面就会永远停在「查询任务失败，重试中…」，用户看到的就是卡死。
     */
    fun pollTaskOnce(taskId: String): Poll {
        val req = Request.Builder()
            .url("$BASE/api/task/$taskId")
            .get()
            .build()
        return try {
            client.newCall(req).execute().use { resp ->
                if (resp.code == 404) {
                    val body = try {
                        resp.body?.string() ?: ""
                    } catch (_: Exception) {
                        ""
                    }
                    val msg = try {
                        JSONObject(body).optString("error", "")
                    } catch (_: Exception) {
                        ""
                    }
                    return Poll.Gone(msg.ifEmpty { "后端已重启，任务丢失" })
                }
                if (!resp.isSuccessful) return Poll.Retry
                val obj = JSONObject(resp.body?.string() ?: "{}")
                if (!obj.optBoolean("success", false)) {
                    val err = obj.optString("error", "")
                    // success=false 且带「任务不存在」也是明确丢失
                    return if (err.contains("不存在")) Poll.Gone(err) else Poll.Retry
                }
                val task = obj.optJSONObject("task") ?: return Poll.Retry
                Poll.Ok(
                    TaskStatus(
                        id = task.optString("id"),
                        status = task.optString("status"),
                        stage = task.optString("stage"),
                        progress = task.optInt("progress", 0),
                        message = task.optString("message", ""),
                        error = task.optString("error", ""),
                        outputFile = task.optString("output_file", "").ifEmpty { null },
                        downloadUrl = task.optString("download_url", "").ifEmpty { null },
                        errorType = task.optString("error_type", ""),
                        errorTrace = task.optString("error_trace", ""),
                    )
                )
            }
        } catch (_: Exception) {
            Poll.Retry
        }
    }

    /** 兼容旧调用：拿不到明确状态时返回 null。 */
    fun pollTask(taskId: String): TaskStatus? = when (val r = pollTaskOnce(taskId)) {
        is Poll.Ok -> r.status
        else -> null
    }

    /**
     * 上传 RVC 模型（.pth）。
     */
    fun uploadModel(modelFile: File): String {
        val body = MultipartBody.Builder()
            .setType(MultipartBody.FORM)
            .addFormDataPart(
                "model",
                modelFile.name,
                RequestBody.create("application/octet-stream".toMediaType(), modelFile)
            )
            .build()
        val req = Request.Builder()
            .url("$BASE/api/models/upload")
            .post(body)
            .build()
        client.newCall(req).execute().use { resp ->
            val bodyStr = resp.body?.string() ?: ""
            val obj = JSONObject(bodyStr)
            val ok = obj.optBoolean("success", false)
            RvcLog.i("backend: upload model http=${resp.code} success=$ok")
            if (!ok) throw IllegalStateException(obj.optString("error", "模型上传失败"))
            val uploadedName = obj.optJSONObject("model")?.optString("name").orEmpty()
            if (uploadedName.isEmpty()) throw IllegalStateException("上传成功，但后端未返回模型名称")
            return uploadedName
        }
    }

    /**
     * 列出后端已注册模型。
     */
    fun listModels(): List<String> {
        val req = Request.Builder()
            .url("$BASE/api/models")
            .get()
            .build()
        client.newCall(req).execute().use { resp ->
            val body = resp.body?.string().orEmpty()
            val obj = try { JSONObject(body) } catch (e: Exception) {
                throw IllegalStateException("模型接口返回了无效响应（HTTP ${resp.code}）")
            }
            if (!resp.isSuccessful || !obj.optBoolean("success", false)) {
                throw IllegalStateException(obj.optString("error", "模型列表获取失败（HTTP ${resp.code}）"))
            }
            val arr = obj.optJSONArray("models") ?: return emptyList()
            // 正式接口每项是 {name,path,size}；兼容字符串项，且过滤空名称，
            // 否则 Spinner 可能显示一个看不见、也无法转换的空项。
            return (0 until arr.length()).mapNotNull { index ->
                when (val item = arr.opt(index)) {
                    is JSONObject -> item.optString("name")
                    is String -> item
                    else -> ""
                }.trim().takeIf { it.isNotEmpty() }
            }
        }
    }

    fun deleteModel(name: String) {
        val req = Request.Builder().url("$BASE/api/models/${java.net.URLEncoder.encode(name, "UTF-8")}").delete().build()
        checkedJson(req)
    }

    // ---------------- Synthesizer ONNX ----------------
    //
    // 后端 load_model 发现同名 .onnx 就自动走 ORT，所以这里没有开关，只有
    // 「导出 / 删除」两个动作。实测（SM8750，3800 帧）PyTorch 49.67s →
    // ORT CPU EP 27.65s，约 1.80x；v2 40k 的 .onnx 约 105MB。

    private fun onnxUrl(name: String) =
        "$BASE/api/models/${java.net.URLEncoder.encode(name, "UTF-8")}/onnx"

    /** 查询模型的 Synthesizer ONNX 状态；网络失败返回 null。 */
    fun modelOnnxStatus(name: String): OnnxStatus? {
        val req = Request.Builder().url(onnxUrl(name)).get().build()
        return try {
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return null
                val obj = JSONObject(resp.body?.string() ?: "{}")
                if (!obj.optBoolean("success", false)) return null
                OnnxStatus(
                    state = obj.optString("state", "none"),
                    sizeBytes = obj.optLong("size", 0L),
                    progress = obj.optInt("progress", 0),
                    message = obj.optString("message", ""),
                    error = obj.optString("error", ""),
                )
            }
        } catch (_: Exception) {
            null
        }
    }

    /** 启动导出，返回后端任务 id。已有 ONNX / 有任务在跑时后端回 409，异常里带原因。 */
    fun exportModelOnnx(name: String): String {
        val req = Request.Builder().url(onnxUrl(name))
            .post(ByteArray(0).toRequestBody(null))
            .build()
        return checkedJson(req).optString("task_id", "")
    }

    /** 删除 ONNX，返回实际释放字节数。 */
    fun deleteModelOnnx(name: String): Long =
        checkedJson(Request.Builder().url(onnxUrl(name)).delete().build()).optLong("freed", 0L)

    fun uploadIndex(modelName: String, file: File) {
        val body = MultipartBody.Builder().setType(MultipartBody.FORM)
            .addFormDataPart("index", file.name, RequestBody.create("application/octet-stream".toMediaType(), file)).build()
        checkedJson(Request.Builder().url("$BASE/api/models/${java.net.URLEncoder.encode(modelName, "UTF-8")}/index").post(body).build())
    }

    fun history(): JSONArray {
        return checkedJson(Request.Builder().url("$BASE/api/history").get().build()).optJSONArray("history") ?: JSONArray()
    }

    /** 删除历史记录，返回后端实测释放的字节数。 */
    /** 清理孤儿成品：不在历史里也不在运行任务里的输出文件。返回实际释放字节数。 */
    fun cleanupOrphans(): Long {
        val obj = checkedJson(Request.Builder().url("$BASE/api/storage/orphans").delete().build())
        return obj.optLong("freed", 0L)
    }

    /** 只查询孤儿成品（不删除），用于界面提示。 */
    fun orphanBytes(): Long {
        val obj = checkedJson(Request.Builder().url("$BASE/api/storage/orphans").get().build())
        return obj.optLong("bytes", 0L)
    }

    fun deleteHistory(id: String): Long {
        val obj = checkedJson(Request.Builder().url("$BASE/api/history/$id").delete().build())
        return obj.optLong("freed", 0L)
    }

    /** 真实磁盘占用：uploads / outputs / total 字节数。 */
    fun storageUsage(): JSONObject =
        checkedJson(Request.Builder().url("$BASE/api/storage").get().build()).optJSONObject("usage")
            ?: JSONObject()

    fun deleteAudio(name: String? = null): JSONObject {
        val req = Request.Builder().url("$BASE/api/audio-files")
        if (name == null) req.delete() else req.delete(JSONObject().put("name", name).toString().toRequestBody("application/json".toMediaType()))
        return checkedJson(req.build())
    }

    fun audioFiles(): JSONArray = checkedJson(Request.Builder().url("$BASE/api/audio-files").get().build()).optJSONArray("files") ?: JSONArray()

    private fun checkedJson(req: Request): JSONObject {
        client.newCall(req).execute().use { resp ->
            val text = resp.body?.string().orEmpty()
            val obj = try { JSONObject(text) } catch (_: Exception) { throw IllegalStateException("接口返回无效（HTTP ${resp.code}）") }
            if (!resp.isSuccessful || !obj.optBoolean("success", false)) throw IllegalStateException(obj.optString("error", "请求失败（HTTP ${resp.code}）"))
            return obj
        }
    }

    /**
     * 下载转换结果到本地。返回本地文件。
     */
    fun downloadResult(outputFilename: String, dest: File): File {
        // 先写临时文件、校验通过再改名覆盖。
        // 直接写 dest 会在打开瞬间截断已有文件；而 dest 很可能正是后端
        // 通过 bind mount 正在读写的同一个文件，截断后两边一起坏。
        val tmp = File(dest.parentFile, dest.name + ".part")
        // 文件名可能含中文/空格，必须走 HttpUrl 的路径段编码，
        // 直接字符串拼接会把中文原样塞进 URL 并被后端校验拒绝。
        val url = HttpUrl.Builder()
            .scheme("http")
            .host(HOST)
            .port(PORT)
            .addPathSegment("api")
            .addPathSegment("download")
            .addPathSegment(outputFilename)
            .build()
        val req = Request.Builder()
            .url(url)
            .get()
            .build()
        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) {
                throw IllegalStateException("下载失败 HTTP ${resp.code}")
            }
            val body = resp.body ?: throw IllegalStateException("空响应体")
            val expected = body.contentLength()
            var copied = 0L
            try {
                val input = body.byteStream()
                java.io.FileOutputStream(tmp).use { out ->
                    val buf = ByteArray(64 * 1024)
                    while (true) {
                        val n = input.read(buf)
                        if (n <= 0) break
                        out.write(buf, 0, n)
                        copied += n
                    }
                    out.flush()
                    out.fd.sync()
                }
            } catch (e: Exception) {
                tmp.delete()
                throw IllegalStateException("下载中断（已收到 $copied 字节）：${e.message}", e)
            }
            if (expected > 0 && copied != expected) {
                tmp.delete()
                throw IllegalStateException("下载不完整：应为 $expected 字节，实际 $copied 字节")
            }
            if (copied < 1024) {
                tmp.delete()
                throw IllegalStateException("下载内容异常（仅 $copied 字节）")
            }
        }
        // 只有校验通过才覆盖正式文件，失败时原文件保持原样。
        if (dest.exists()) dest.delete()
        if (!tmp.renameTo(dest)) {
            tmp.copyTo(dest, overwrite = true)
            tmp.delete()
        }
        return dest
    }

    /**
     * 查询服务状态（服务存活探测）。
     */
    fun isServerAlive(): Boolean {
        return try {
            val req = Request.Builder().url("$BASE/api/status").get().build()
            client.newCall(req).execute().use { it.isSuccessful }
        } catch (e: Exception) {
            false
        }
    }


    /**
     * 读取单个模型的详细信息（版本 / 采样率 / 说话人数 / 是否支持变调）。
     */
    fun modelInfo(name: String): ModelInfo? {
        val req = Request.Builder()
            .url("$BASE/api/models/${java.net.URLEncoder.encode(name, "UTF-8")}/info")
            .get()
            .build()
        client.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) return null
            val obj = JSONObject(resp.body?.string() ?: "{}")
            if (!obj.optBoolean("success", false)) return null
            val model = obj.optJSONObject("model") ?: return null
            val info = model.optJSONObject("info") ?: return null
            return ModelInfo(
                version = info.optString("version", "-"),
                sampleRate = info.optInt("sample_rate", 0),
                speakers = info.optInt("speakers", 1),
                f0 = info.optInt("f0", 1) == 1,
                hasIndex = model.optBoolean("has_index", false),
                hasOnnx = model.optBoolean("has_onnx", false),
                onnxSize = model.optLong("onnx_size", 0L),
            )
        }
    }

    /**
     * 服务状态详情。
     */
    fun status(): ServerStatus? {
        val req = Request.Builder().url("$BASE/api/status").get().build()
        return try {
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return null
                val obj = JSONObject(resp.body?.string() ?: "{}")
                ServerStatus(
                    running = obj.optBoolean("success", false),
                    device = obj.optString("device", "-"),
                    modelLoaded = obj.optBoolean("model_loaded", false),
                    modelsCount = obj.optInt("models_count", 0),
                )
            }
        } catch (_: Exception) {
            null
        }
    }

    /**
     * 任务状态数据类。
     */
    data class TaskStatus(
        val id: String,
        val status: String,
        val stage: String,
        val progress: Int,
        val message: String,
        val error: String,
        val outputFile: String?,
        val downloadUrl: String?,
        /** 异常类型名，如 RuntimeError。用于诊断报告。 */
        val errorType: String = "",
        /** 完整 traceback。可能很长，只在导出报告时用。 */
        val errorTrace: String = "",
    ) {
        val isTerminal: Boolean
            get() = status in setOf("done", "failed", "partial")
    }

    /** 模型元信息。 */
    data class ModelInfo(
        val version: String,
        val sampleRate: Int,
        val speakers: Int,
        val f0: Boolean,
        val hasIndex: Boolean = false,
        val hasOnnx: Boolean = false,
        val onnxSize: Long = 0L,
    )

    /** Synthesizer ONNX 状态。 */
    data class OnnxStatus(
        /** none / exporting / ready / failed */
        val state: String,
        val sizeBytes: Long = 0L,
        val progress: Int = 0,
        val message: String = "",
        val error: String = "",
    )

    /** 服务状态。 */
    data class ServerStatus(
        val running: Boolean,
        val device: String,
        val modelLoaded: Boolean,
        val modelsCount: Int,
    )

    /** 诊断素材。字段全部原样来自 /api/diagnostics，不做加工。 */
    data class Diagnostics(
        val env: JSONObject,
        val modules: JSONObject,
        val recentError: JSONObject?,
        val totalTasks: Int,
        val runningTasks: Int,
    )

    /**
     * 拉取诊断素材。
     *
     * 后端没起来时返回 null —— 报告里"后端连不上"本身就是关键信息，
     * 由调用方填进报告，不是错误。
     */
    fun fetchDiagnostics(): Diagnostics? {
        return try {
            val req = Request.Builder().url("$BASE/api/diagnostics").get().build()
            client.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) return null
                val obj = JSONObject(resp.body?.string() ?: "{}")
                if (!obj.optBoolean("success", false)) return null
                val tasks = obj.optJSONObject("tasks")
                Diagnostics(
                    env = obj.optJSONObject("env") ?: JSONObject(),
                    modules = obj.optJSONObject("modules") ?: JSONObject(),
                    recentError = obj.optJSONObject("recent_error"),
                    totalTasks = tasks?.optInt("total", 0) ?: 0,
                    runningTasks = tasks?.optInt("running", 0) ?: 0,
                )
            }
        } catch (e: Exception) {
            RvcLog.w("diagnostics: ${e.message}")
            null
        }
    }
}
