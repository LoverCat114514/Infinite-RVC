package com.rvc.android.backend

import android.content.Context
import android.content.pm.PackageManager
import android.os.Build
import com.rvc.android.env.EnvPaths
import com.rvc.android.log.RvcLog
import okhttp3.OkHttpClient
import okhttp3.Request
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

/**
 * 版本检查与 APK 下载。
 *
 * 版本清单走仓库里的 version.json，三条路按顺序试：
 *   1. jsDelivr  —— 有 CDN，国内直连稳定，且带缓存（发布后约 10 分钟生效）
 *   2. raw.githubusercontent.com —— 官方源，国内时通时不通
 *   3. ghproxy / ghfast —— 反代，兜底
 *
 * 为什么不直接查 GitHub API：
 *  - api.github.com 有未认证限流（60 次/小时/IP），公共项目被刷爆很常见
 *  - 返回体大（整个 release 对象），移动网络下没必要
 *  - 国内直连 api.github.com 的失败率明显高于 jsDelivr
 *
 * 下载 APK 同理，四条路：GitHub 直链 → ghproxy → ghfast → gh-proxy。
 * 全部走断点续传，失败换源不丢进度。
 */
object UpdateChecker {

    private const val REPO = "LoverCat114514/Infinite-RVC"

    /**
     * 版本来源，按优先级。
     *
     * 主路径是 GitHub Release API：发布 Release 就是唯一动作，不用额外
     * 维护清单文件，也就不存在"忘了更新 version.json"这种事。
     *
     * 兜底是仓库里的 version.json：API 有未认证限流（60 次/小时/IP），
     * 被刷到 403 时走静态文件。静态文件走 jsDelivr 有 CDN，国内比
     * api.github.com 稳。
     *
     * 实测（2026-12）：ghproxy.net 与 ghfast.top 对 api.github.com 返回
     * 403（只反代 raw/下载，不反代 API），gh-proxy.com 可用。
     */
    private val SOURCES = listOf(
        "https://api.github.com/repos/$REPO/releases/latest",
        "https://gh-proxy.com/https://api.github.com/repos/$REPO/releases/latest",
        "https://cdn.jsdelivr.net/gh/$REPO@main/version.json",
        "https://raw.githubusercontent.com/$REPO/main/version.json",
        "https://ghfast.top/https://raw.githubusercontent.com/$REPO/main/version.json",
    )

    /** APK 下载反代前缀。空串代表直连 GitHub。 */
    private val DOWNLOAD_PROXIES = listOf(
        "",
        "https://ghproxy.net/",
        "https://ghfast.top/",
        "https://gh-proxy.com/",
    )

    /** 弹窗里显示的更新说明最多这么长，再长用户也不会读。 */
    private const val MAX_NOTES_CHARS = 1600

    private const val CONNECT_TIMEOUT = 15L
    private const val READ_TIMEOUT = 60L

    private val client: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(CONNECT_TIMEOUT, TimeUnit.SECONDS)
            .readTimeout(READ_TIMEOUT, TimeUnit.SECONDS)
            .followRedirects(true)
            .followSslRedirects(true)
            .retryOnConnectionFailure(true)
            .build()
    }

    /**
     * 版本清单。
     *
     * @param versionName 最新版本名，如 "0.0.5"
     * @param versionCode 最新 versionCode，用于比较（不依赖字符串排序）
     * @param apkUrl 官方 APK 直链（github.com/.../releases/download/...）
     * @param sha256 APK 的 sha256，下载后校验
     * @param size APK 字节数
     * @param notes 更新说明（纯文本，换行分隔）
     * @param mandatory 是否强制更新（破坏性变更时用）
     */
    data class Release(
        val versionName: String,
        val versionCode: Int,
        val apkUrl: String,
        val sha256: String,
        val size: Long,
        val notes: String,
        val mandatory: Boolean,
    )

    /** 检查结果。 */
    sealed class Result {
        /** 已是最新。 */
        data class UpToDate(val current: String) : Result()

        /** 有新版本。 */
        data class Available(val release: Release) : Result()

        /** 检查失败（网络问题等）。不弹错误，只在设置页显示"检查失败"。 */
        data class Failed(val reason: String) : Result()
    }

    /**
     * 检查更新。
     *
     * 所有源都失败时返回 [Result.Failed]，**不抛异常** —— 启动时静默检查，
     * 网络不通是常态，不能因此打扰用户。
     */
    fun check(context: Context): Result {
        val currentCode = currentVersionCode(context)
        val currentName = currentVersionName(context)

        var lastError = "无可用源"
        for (url in SOURCES) {
            try {
                val req = Request.Builder()
                    .url(url)
                    .get()
                    .header("Accept", "application/vnd.github+json")
                    .header("User-Agent", "Infinite-RVC-Updater")
                    .build()
                val parsed = client.newCall(req).execute().use { resp ->
                    if (!resp.isSuccessful) {
                        lastError = "HTTP ${resp.code}"
                        return@use null
                    }
                    val text = resp.body?.string().orEmpty()
                    if (text.isBlank()) {
                        lastError = "空响应"
                        return@use null
                    }
                    parse(text)
                }
                if (parsed == null) {
                    RvcLog.w("update: $url 解析失败（$lastError）")
                    continue
                }
                if (parsed.versionCode <= currentCode) {
                    return Result.UpToDate(currentName)
                }
                if (parsed.apkUrl.isEmpty()) {
                    lastError = "缺少下载地址"
                    continue
                }
                return Result.Available(parsed)
            } catch (e: Exception) {
                lastError = e.message ?: e.javaClass.simpleName
                RvcLog.w("update: $url -> $lastError")
            }
        }
        return Result.Failed(lastError)
    }

    /**
     * 解析两种格式。
     *
     * GitHub Release API（tag_name / assets[]）与 version.json（versionName /
     * apkUrl）字段名完全不同，靠 tag_name 是否存在来分辨。versionCode 从
     * tag 推导：v0.0.4 → 0*10000 + 0*100 + 4 = 4，与 build.gradle.kts 的
     * 规则一致，不依赖字符串比较（否则 0.0.10 会被判成比 0.0.9 旧）。
     */
    private fun parse(text: String): Release? {
        val obj = try {
            JSONObject(text)
        } catch (e: Exception) {
            return null
        }
        // ---- GitHub Release API ----
        val tag = obj.optString("tag_name", "")
        if (tag.isNotEmpty()) {
            if (obj.optBoolean("draft", false) || obj.optBoolean("prerelease", false)) return null
            val code = versionCodeOf(tag) ?: return null
            val assets = obj.optJSONArray("assets")
            var apk: JSONObject? = null
            if (assets != null) {
                for (i in 0 until assets.length()) {
                    val a = assets.optJSONObject(i) ?: continue
                    if (a.optString("name", "").endsWith(".apk", ignoreCase = true)) {
                        apk = a
                        break
                    }
                }
            }
            if (apk == null) return null
            // digest 形如 "sha256:abc..."，老 Release 可能没有
            val digest = apk.optString("digest", "")
            val sha = if (digest.startsWith("sha256:")) digest.removePrefix("sha256:") else ""
            return Release(
                versionName = tag.removePrefix("v"),
                versionCode = code,
                apkUrl = apk.optString("browser_download_url", ""),
                sha256 = sha,
                size = apk.optLong("size", 0L),
                notes = cleanNotes(obj.optString("body", "")),
                mandatory = false,
            )
        }
        // ---- version.json ----
        val code = obj.optInt("versionCode", 0)
        if (code <= 0) return null
        return Release(
            versionName = obj.optString("versionName", code.toString()),
            versionCode = code,
            apkUrl = obj.optString("apkUrl", ""),
            sha256 = obj.optString("sha256", ""),
            size = obj.optLong("size", 0L),
            notes = obj.optString("notes", ""),
            mandatory = obj.optBoolean("mandatory", false),
        )
    }

    /**
     * Release body 是给网页看的 Markdown（表格、代码块、分隔线），塞进
     * AlertDialog 会显示成一堆 `##` 和 `|`。这里做轻量清理：
     * 去掉标题井号、表格行、分隔线、图片与链接语法，保留纯文字，
     * 并且只留前 [MAX_NOTES_CHARS] 个字。
     */
    private fun cleanNotes(raw: String): String {
        if (raw.isBlank()) return ""
        val out = StringBuilder()
        for (line in raw.lineSequence()) {
            val t = line.trim()
            when {
                t.isEmpty() -> if (out.isNotEmpty() && !out.endsWith("\n\n")) out.append('\n')
                t.startsWith("---") || t.startsWith("***") -> {}
                t.startsWith("|") -> {}
                t.startsWith("```") -> {}
                else -> {
                    var v = t
                    // "## 标题" → "标题"
                    v = v.replace(Regex("^#{1,6}\\s*"), "")
                    // "**粗体**" / "`代码`" → 去掉标记
                    v = v.replace("**", "").replace("`", "")
                    // [文字](链接) → 文字
                    v = v.replace(Regex("\\[([^]]*)]\\([^)]*\\)"), "$1")
                    if (v.isNotBlank()) out.append(v).append('\n')
                }
            }
        }
        val text = out.toString().trim()
        return if (text.length <= MAX_NOTES_CHARS) text
        else text.take(MAX_NOTES_CHARS).trimEnd() + "…"
    }

    /** 从 tag 推导 versionCode，规则同 build.gradle.kts。 */
    private fun versionCodeOf(tag: String): Int? {
        val m = Regex("""v?(\d+)\.(\d+)\.(\d+)""").find(tag) ?: return null
        val (a, b, c) = m.destructured
        return a.toIntOrNull()?.let { major ->
            b.toIntOrNull()?.let { minor ->
                c.toIntOrNull()?.let { patch -> major * 10000 + minor * 100 + patch }
            }
        }
    }

    /** 当前 versionCode。 */
    fun currentVersionCode(context: Context): Int = try {
        val info = context.packageManager.getPackageInfo(context.packageName, 0)
        @Suppress("DEPRECATION")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            info.longVersionCode.toInt()
        } else {
            info.versionCode
        }
    } catch (_: PackageManager.NameNotFoundException) {
        0
    }

    fun currentVersionName(context: Context): String = try {
        context.packageManager.getPackageInfo(context.packageName, 0).versionName ?: "?"
    } catch (_: PackageManager.NameNotFoundException) {
        "?"
    }

    /** 下载进度回调（已下载字节 / 总字节，总字节未知时为 -1）。 */
    fun interface Progress {
        fun onProgress(done: Long, total: Long)
    }

    /**
     * 下载 APK 到缓存目录。
     *
     * 多源 + 断点续传 + sha256 校验。任何一个源下完但校验不过，删掉重下。
     *
     * @return 下载好的文件；全部失败返回 null
     */
    fun download(
        context: Context,
        release: Release,
        progress: Progress? = null,
        cancelled: () -> Boolean = { false },
    ): File? {
        val dir = File(EnvPaths.root(context), "update").apply { mkdirs() }
        val target = File(dir, "Infinite-RVC-${release.versionName}.apk")
        val part = File(dir, "${target.name}.part")

        // 已经下好且校验通过，直接用
        if (target.isFile && release.size > 0 && target.length() == release.size) {
            if (release.sha256.isEmpty() || sha256Of(target) == release.sha256) return target
            target.delete()
        }

        for (proxy in DOWNLOAD_PROXIES) {
            if (cancelled()) return null
            val url = proxy + release.apkUrl
            try {
                downloadOne(url, part, release, progress, cancelled)?.let { ok ->
                    if (ok) {
                        if (target.exists()) target.delete()
                        if (part.renameTo(target)) return target
                        // rename 失败就复制
                        part.copyTo(target, overwrite = true)
                        part.delete()
                        return target
                    }
                }
            } catch (e: Exception) {
                RvcLog.w("update: download $url failed: ${e.message}")
            }
        }
        return null
    }

    /** 单个源下载。成功且校验通过返回 true。 */
    private fun downloadOne(
        url: String,
        part: File,
        release: Release,
        progress: Progress?,
        cancelled: () -> Boolean,
    ): Boolean? {
        var start = if (part.isFile) part.length() else 0L
        if (release.size > 0 && start > release.size) {
            part.delete()
            start = 0
        }
        if (release.size > 0 && start == release.size) {
            return verify(part, release)
        }

        val builder = Request.Builder().url(url).get()
        if (start > 0) builder.header("Range", "bytes=$start-")
        val resp = try {
            client.newCall(builder.build()).execute()
        } catch (e: Exception) {
            RvcLog.w("update: $url connect failed: ${e.message}")
            return null
        }
        resp.use {
            when (resp.code) {
                200 -> {
                    // 服务器不支持 Range，从头写
                    if (start > 0) {
                        RvcLog.i("update: $url 不支持续传，从头下载")
                        part.delete()
                        start = 0
                    }
                }
                206 -> {
                    val cr = resp.header("Content-Range") ?: ""
                    val m = Regex("bytes\\s+(\\d+)-(\\d+)/(\\d+)").find(cr)
                    if (m == null) {
                        part.delete()
                        return null
                    }
                    val from = m.groupValues[1].toLong()
                    if (from != start) {
                        // 服务器给的起点和我们本地的不一致，丢掉重来
                        RvcLog.w("update: $url 续传起点不符（本地 $start，服务器 $from）")
                        part.delete()
                        return null
                    }
                }
                416 -> {
                    // 本地已经够了
                    return verify(part, release)
                }
                else -> {
                    RvcLog.w("update: $url HTTP ${resp.code}")
                    return null
                }
            }

            val total = if (release.size > 0) {
                release.size
            } else {
                resp.body?.contentLength()?.takeIf { it > 0 } ?: -1L
            }

            val body = resp.body ?: return null
            var done = start
            FileOutputStream(part, start > 0).use { out ->
                body.byteStream().use { input ->
                    val buf = ByteArray(64 * 1024)
                    var lastReport = 0L
                    while (true) {
                        if (cancelled()) return false
                        val n = input.read(buf)
                        if (n < 0) break
                        out.write(buf, 0, n)
                        done += n
                        if (done - lastReport >= 512 * 1024) {
                            lastReport = done
                            progress?.onProgress(done, total)
                        }
                    }
                }
            }
            progress?.onProgress(done, total)

            if (total > 0 && done != total) {
                RvcLog.w("update: $url 长度不符 $done/$total")
                return null
            }
            return verify(part, release)
        }
    }

    private fun verify(f: File, release: Release): Boolean? {
        if (release.size > 0 && f.length() != release.size) {
            RvcLog.w("update: 长度校验失败 ${f.length()}/${release.size}")
            return null
        }
        if (release.sha256.isNotEmpty()) {
            val actual = sha256Of(f)
            if (!actual.equals(release.sha256, ignoreCase = true)) {
                RvcLog.w("update: sha256 不符\n  期望 ${release.sha256}\n  实际 $actual")
                f.delete()
                return false
            }
        }
        return true
    }

    fun sha256Of(f: File): String = try {
        val md = MessageDigest.getInstance("SHA-256")
        f.inputStream().use { input ->
            val buf = ByteArray(64 * 1024)
            while (true) {
                val n = input.read(buf)
                if (n < 0) break
                md.update(buf, 0, n)
            }
        }
        md.digest().joinToString("") { "%02x".format(it) }
    } catch (e: Exception) {
        RvcLog.e("update: sha256 failed", e)
        ""
    }
}
