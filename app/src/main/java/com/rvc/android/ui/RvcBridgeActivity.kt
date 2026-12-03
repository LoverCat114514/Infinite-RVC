package com.rvc.android.ui

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.OpenableColumns
import android.view.View
import android.widget.EditText
import android.widget.FrameLayout
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.appcompat.app.AppCompatDelegate
import androidx.core.content.ContextCompat
import com.rvc.android.R
import com.rvc.android.backend.BackendClient
import com.rvc.android.backend.DiagnosticReport
import com.rvc.android.backend.UpdateChecker
import com.rvc.android.env.EnvManager
import com.rvc.android.env.EnvPaths
import com.rvc.android.env.EnvSettings
import com.rvc.android.env.OptionalPkg
import com.rvc.android.env.ParamStore
import com.rvc.android.log.LogStore
import com.rvc.android.log.RvcLog
import com.rvc.android.service.RvcService
import com.rvc.android.tts.GsvEngine
import com.rvc.android.tts.GsvStore
import com.rvc.android.tts.GsvWav
import com.rvc.android.ui.widget.LogConsole
import java.io.File
import java.util.Locale

/**
 * 新 UI 外壳（[RvcMainActivity]）与现有业务层之间的桥。
 *
 * 设计原则：**业务逻辑一行不改，只换渲染目标**。
 *
 * 旧 [MainActivity] 直接 findViewById 操作 view_workbench.xml 的控件；新外壳把
 * 每个 Tab 拆成独立 Controller，各自暴露 renderXxx() 方法。所以这里做的是
 * 「状态 → render 调用」的翻译，不重复实现任何业务。
 *
 * 状态集中在本类，因为三个 Tab 共享同一份模型/参数/任务状态：
 *   - 翻唱页改参数 → 设置页的存储统计不受影响，但模型名要同步到 TTS 页
 *   - 转换失败 → 需要同时更新翻唱页进度卡与「导出诊断报告」入口
 */
class RvcBridgeActivity : RvcMainActivity() {

    private val ui = Handler(Looper.getMainLooper())

    // ---- 环境安装 ----
    private var installConsole: LogConsole? = null
    private var installListener: EnvManager.Listener? = null
    private var installManager: EnvManager? = null
    private var installOverlayVisible = false

    // ---- 模型 ----
    private val models = mutableListOf<String>()
    private var currentModelName: String? = null
    private var currentModelMeta: ModelMetaUi? = null
    private var modelRefreshGeneration = 0
    private var modelInfoGeneration = 0
    private var onnxPkg: OptionalPkg.Pkg? = null

    // ---- 音频 ----
    private var selectedAudio: File? = null

    // ---- 参数 ----
    private var params = RvcParamsUi()
    private var paramsLoaded = false
    private val paramSaver = Runnable { persistParams() }

    // ---- 转换 ----
    private var currentTaskId: String? = null
    private var resultFile: File? = null
    private var convertStartedAt = 0L
    private var convertAutoDelete = false
    private var lastFailedTask: BackendClient.TaskStatus? = null
    private var progressState = ConvertProgressUi()
    private var taskPoll: Runnable? = null
    private var serverPoll: Runnable? = null

    // ---- 可选组件 ----
    @Volatile private var optionalPkg: OptionalPkg.Pkg? = null
    @Volatile private var optionalInstalledId: String? = null
    private var optionalCheckGeneration = 0
    private val optionalExecutor = java.util.concurrent.Executors.newSingleThreadExecutor()

    // ---- 更新 ----
    @Volatile private var pendingUpdate: UpdateChecker.Release? = null
    private var updateCheckRunning = false

    // ---- 健康状态 ----
    private var backendHealth = BackendHealth.OFFLINE

    // ==================== 生命周期 ====================

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        // 基类 onCreate 已 setContentView + 建好三个 Controller，
        // 这里接着把业务状态灌进去。
        requestLegacyStorageIfNeeded()
        route()
    }

    override fun onStart() {
        super.onStart()
        attachInstallConsole()
    }

    override fun onStop() {
        super.onStop()
        ui.removeCallbacks(paramSaver)
        persistParams()
        detachInstallConsole()
        AudioPlayer.stop()
    }

    override fun onDestroy() {
        super.onDestroy()
        stopServerPoll()
        stopTaskPoll()
        detachInstallConsole()
        AudioPlayer.stop()
        optionalExecutor.shutdownNow()
    }

    override fun onResume() {
        super.onResume()
        // 作品页可能删掉了当前结果文件，回来时同步状态
        if (resultFile?.exists() == false) {
            resultFile = null
            coverController.renderResult(null)
        }
        refreshStorage()
    }

    // ==================== 回调工厂 ====================

    override fun createCoverCallbacks(): CoverCallbacks = object : CoverCallbacks {
        override fun onRefreshModels() = refreshModels()
        override fun onSelectModel(modelName: String) = selectModel(modelName)
        override fun onUploadModel() = pickModel()
        override fun onUploadIndex(modelName: String) = pickIndex()
        override fun onDeleteModel(modelName: String) = confirmDeleteModel(modelName)
        override fun onInstallOnnx() = startInstallOnnx()
        override fun onFixDependency() = handleFixDependency()
        override fun onSelectAudio() = pickAudio()
        override fun onToggleAudioPlay() = toggleAudioPreview()
        override fun onSeekAudio(progress: Int) = Unit // AudioPlayer 无 seek 能力
        override fun onRemoveAudio() = clearAudio()
        override fun onParamsChanged(p: RvcParamsUi) {
            params = p
            schedulePersist()
            refreshMethodHint()
        }
        override fun onSelectPreset(presetName: String) = applyPreset(presetName)
        override fun onSavePreset(presetName: String, p: RvcParamsUi) {
            ParamStore.savePreset(this@RvcBridgeActivity, presetName, toStoreParams(p))
            ParamStore.saveLast(this@RvcBridgeActivity, toStoreParams(p))
            renderPresets(presetName)
            toast("已保存预设：$presetName")
        }
        override fun onDeletePreset(presetName: String) {
            ParamStore.deletePreset(this@RvcBridgeActivity, presetName)
            renderPresets(null)
            toast("已删除预设：$presetName")
        }
        override fun onResetParams() {
            params = RvcParamsUi()
            ParamStore.saveLast(this@RvcBridgeActivity, toStoreParams(params))
            renderPresets(null)
            toast("已恢复推荐参数")
        }
        override fun onInstallMethodPkg(method: String) = startInstallOptional(method)
        override fun onStartConvert(p: RvcParamsUi, autoDeleteInput: Boolean) =
            startConvert(p, autoDeleteInput)
        override fun onToggleResultPlay() = toggleResultPreview()
        override fun onSeekResult(progress: Int) = Unit
        override fun onDownloadResult(outputFilename: String) = exportResult()
        override fun onConvertAgain() = resetForAnotherRun()
    }

    override fun createTtsCallbacks(): TtsCallbacks = object : TtsCallbacks {
        override fun onPickVoice(engine: String) = showTtsModelPicker()

        override fun onSelectVersion(version: String) = selectTtsVersion(version)

        override fun onImportTtsModel() = pickTtsModel()

        override fun onSelectDevice(device: String) {
            ttsBackend = device
        }

        override fun onManageTtsModels() = showTtsModelManager()

        override fun onSynthesize(request: TtsRequestUi) = startTtsSynthesis(request)

        override fun onToggleTtsPlay() = toggleTtsPlay()

        override fun onExportTtsResult() = exportTtsResult()

        override fun onSendTtsToCover() = sendTtsToCover()

        override fun onSelectRefAudio() = pickTtsRefAudio()

        override fun onToggleRefAudioPlay() = toggleTtsRefPlay()

        override fun onRemoveRefAudio() {
            ttsRefAudio = null
            AudioPlayer.stop()
            ttsController.renderRefAudio(null, null)
        }
    }

    override fun createSettingsCallbacks(): SettingsCallbacks = object : SettingsCallbacks {
        override fun onRestartOrCheckService() = onRestartService()
        override fun onOpenLogs() = showLogConsoleSheet()
        override fun onExportDiagnosticReport() = showDiagnosticReport()
        override fun onReinstallEnvironment() = confirmReinstallEnvironment()
        override fun onInstallOptionalPkg(pkgId: String) = startInstallOptionalPkg(pkgId)
        override fun onOpenHistory() = openHistory()
        override fun onCleanAudioCache() = cleanAudioCache()
        override fun onCleanOrphans() = cleanOrphans()
        override fun onSelectThemeMode(mode: Int) {
            AppCompatDelegate.setDefaultNightMode(mode)
            getSharedPreferences("rvc-ui", MODE_PRIVATE).edit()
                .putInt("theme_mode", mode).apply()
        }
        override fun onToggleDynamicColor(enabled: Boolean) {
            getSharedPreferences("rvc-ui", MODE_PRIVATE).edit()
                .putBoolean("dynamic_color", enabled).apply()
            toast(if (enabled) "动态取色已开启，下次进入生效" else "动态取色已关闭，下次进入生效")
        }
        override fun onCheckUpdate() = onUpdateClicked()

        // SettingsTabController 内部已经 startActivity 打开仓库，
        // 这里不要再开一次，否则会连续弹出两个浏览器页面
        override fun onOpenGitHub(url: String) = Unit
    }

    override fun createHistoryCallbacks(): HistoryCallbacks = object : HistoryCallbacks {
        override fun onPlayHistory(item: HistoryItemUi) = playHistory(item)
        override fun onDownloadHistory(item: HistoryItemUi) = exportHistory(item)
        override fun onDeleteHistory(item: HistoryItemUi) = deleteHistory(item)
    }

    override fun onAttachLogConsole(container: FrameLayout) {
        // 同一个 LogConsole 会在安装遮罩与日志抽屉之间来回挂，
        // 每次挂载前先摘掉旧的，避免一个视图同时有两个 parent。
        val old = installConsole
        if (old != null && old.parent === container) {
            old.attach()
            return
        }
        old?.let {
            it.detach()
            (it.parent as? android.view.ViewGroup)?.removeView(it)
        }
        val console = LogConsole(this)
        console.bind(LogStore.install)
        container.addView(
            console,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )
        installConsole = console
        console.attach()
    }

    // ==================== 启动路由 ====================

    /**
     * 决定首屏：环境就绪 → 直接进翻唱页；否则 → 铺满安装遮罩。
     */
    fun route() {
        RvcService.start(this)

        val ready = EnvSettings.isInstalled(this) && EnvManager(this).isReady()
        if (ready) {
            renderBackendHealth(BackendHealth.STARTING)
            refreshModels()
            waitForServer()
            renderInstallOverlay(false)
            // 服务比 Activity 活得久，上次自检失败的原因要立刻显示
            RvcService.lastDependencyError?.let { showDependencyError(it) }
        } else {
            startInstallFlow()
        }

        // TTS 后端已接入（GsvTts），不再显示"功能开发中"提示
        ttsController.setPendingBannerVisible(false)
        // 初始化 TTS 页：显示当前版本与资源状态
        ttsController.renderVoice(ttsVariant.name.lowercase() + "_default", ttsVariant.label)
        ttsController.renderLinkedRvcModel(currentModelName)
        renderTtsReadiness()

        // 公告卡片的展开状态跨启动记忆，否则每次进来都要重新点开
        coverController.onNoticeExpandedChanged = { expanded ->
            ParamStore.setNoticeExpanded(this, expanded)
        }
        coverController.renderNotice(expanded = ParamStore.noticeExpanded(this))

        // 恢复参数、预设、可选组件状态
        params = fromStoreParams(ParamStore.last(this))
        paramsLoaded = true
        coverController.renderParams(params)
        renderPresets(null)
        refreshMethodHint()

        // 版本与更新
        settingsController.renderUpdateState(
            UpdateChecker.currentVersionName(this), false
        )
        checkUpdateSilently()
        refreshStorage()
        refreshOptionalPackages()
    }

    // ==================== 安装 ====================

    private fun startInstallFlow() {
        installOverlayVisible = true
        renderInstallOverlay(true, getString(R.string.install_running), 0, false)
        renderBackendHealth(BackendHealth.INSTALLING)
        setInstallRetryListener { restartInstall() }
        attachInstallConsole()
        bindInstallListener()
    }

    private fun bindInstallListener() {
        if (installListener != null) return
        val mgr = EnvManager(this)
        installManager = mgr
        val l = object : EnvManager.Listener {
            override fun onStage(stage: String, percent: Float, detail: String) {
                renderInstallOverlay(
                    true, stage.ifEmpty { getString(R.string.install_running) },
                    (percent * 100).toInt().coerceIn(0, 100), false
                )
            }

            override fun onLog(line: String) = Unit // 日志统一走 LogStore

            override fun onDone(success: Boolean, message: String) {
                ui.post {
                    if (success) {
                        installOverlayVisible = false
                        renderInstallOverlay(false)
                        onInstallFinished()
                    } else {
                        renderInstallOverlay(
                            true, getString(R.string.install_failed), 0, true
                        )
                        renderBackendHealth(BackendHealth.OFFLINE)
                        toast(message)
                    }
                }
            }
        }
        installListener = l
        // 已在跑就只当观察者，不会重复下载
        mgr.install(l)
        renderInstallOverlay(
            true,
            EnvManager.cachedStage() ?: getString(R.string.install_running),
            (EnvManager.cachedPercent() * 100).toInt().coerceIn(0, 100),
            false
        )
    }

    private fun attachInstallConsole() {
        val c = installConsole ?: return
        if (installOverlayVisible) c.attach()
    }

    private fun detachInstallConsole() {
        installConsole?.detach()
    }

    private fun restartInstall() {
        detachInstallConsole()
        EnvSettings.setInstalled(this, false)
        LogStore.install.clear()
        installConsole?.clear()
        renderInstallOverlay(true, getString(R.string.install_running), 0, false)
        renderBackendHealth(BackendHealth.INSTALLING)
        bindInstallListener()
        attachInstallConsole()
    }

    private fun onInstallFinished() {
        if (isFinishing || isDestroyed) return
        installOverlayVisible = false
        renderInstallOverlay(false)
        renderBackendHealth(BackendHealth.STARTING)
        refreshModels()
        waitForServer()
        refreshStorage()
        refreshOptionalPackages()
    }

    // ==================== 后端健康 ====================

    private fun setHealth(h: BackendHealth) {
        backendHealth = h
        renderBackendHealth(h)
        settingsController.renderServiceStatus(
            when (h) {
                BackendHealth.READY -> getString(R.string.status_online)
                BackendHealth.STARTING -> getString(R.string.status_probing)
                BackendHealth.INSTALLING -> getString(R.string.status_installing)
                BackendHealth.OFFLINE -> getString(R.string.status_offline)
            }
        )
    }

    private fun waitForServer() {
        stopServerPoll()
        val r = object : Runnable {
            override fun run() {
                Thread {
                    val st = BackendClient.status()
                    ui.post {
                        if (st != null) {
                            setHealth(BackendHealth.READY)
                            coverController.renderDependencyBanner(false)
                            refreshModels()
                        } else {
                            // 自检已明确报缺依赖：继续每 3 秒打 HTTP 是空转
                            val depErr = RvcService.lastDependencyError
                            if (depErr != null) {
                                showDependencyError(depErr)
                                setHealth(BackendHealth.OFFLINE)
                                return@post
                            }
                            setHealth(BackendHealth.STARTING)
                            ui.postDelayed(this, 3000)
                        }
                    }
                }.start()
            }
        }
        serverPoll = r
        ui.post(r)
    }

    private fun stopServerPoll() {
        serverPoll?.let { ui.removeCallbacks(it) }
        serverPoll = null
    }

    private fun onRestartService() {
        toast("正在重启后端…")
        RvcService.restart(this)
        setHealth(BackendHealth.STARTING)
        waitForServer()
    }

    // ==================== 模型 ====================

    private fun refreshModels(preferred: String? = null) {
        val previous = currentModelName
        val generation = ++modelRefreshGeneration
        Thread {
            val list = try {
                BackendClient.listModels()
            } catch (e: Exception) {
                RvcLog.e("ui: listModels failed", e)
                null
            }
            ui.post {
                // 上传/刷新/轮询可能交错返回，只允许最后一次改列表
                if (generation != modelRefreshGeneration || isDestroyed) return@post
                if (list == null) {
                    toast(getString(R.string.model_load_failed))
                    return@post
                }
                models.clear()
                models.addAll(list)
                renderModelList(models)
                if (models.isEmpty()) {
                    currentModelName = null
                    currentModelMeta = null
                    coverController.renderSelectedModel(null)
                    coverController.renderOnnxState(false, "", getString(R.string.onnx_install))
                    refreshOptionalPackages()
                    return@post
                }
                val target = preferred ?: previous
                val index = models.indexOf(target).takeIf { it >= 0 } ?: 0
                selectModel(models[index])
            }
        }.start()
    }

    private fun selectModel(name: String) {
        currentModelName = name
        coverController.renderSelectedModel(
            currentModelMeta?.takeIf { it.name == name } ?: ModelMetaUi(
                name = name, version = "…", sampleRate = "…", speakers = 0,
                ifF0 = false, hasIndex = false
            )
        )
        loadModelInfo(name)
        ttsController.renderLinkedRvcModel(name)
    }

    private fun loadModelInfo(name: String) {
        val generation = ++modelInfoGeneration
        Thread {
            val info = try {
                BackendClient.modelInfo(name)
            } catch (_: Exception) {
                null
            }
            ui.post {
                if (generation != modelInfoGeneration || isDestroyed) return@post
                if (info == null) {
                    coverController.renderSelectedModel(null)
                    return@post
                }
                val meta = ModelMetaUi(
                    name = name,
                    version = info.version,
                    sampleRate = if (info.sampleRate > 0)
                        String.format(Locale.US, "%dkHz", info.sampleRate / 1000)
                    else "-",
                    speakers = info.speakers,
                    ifF0 = info.f0,
                    hasIndex = info.hasIndex,
                )
                currentModelMeta = meta
                coverController.renderSelectedModel(meta)
                refreshOnnxState(info.version)
            }
        }.start()
    }

    private fun pickModel() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("application/octet-stream", "*/*"))
        }
        startActivityForResult(i, RC_PICK_MODEL)
    }

    private fun uploadModel(file: File) {
        toast("正在导入模型…")
        Thread {
            try {
                val uploadedName = BackendClient.uploadModel(file)
                file.delete() // 中转文件用完即删
                ui.post {
                    toast("模型「$uploadedName」已添加")
                    refreshModels(uploadedName)
                }
            } catch (e: Exception) {
                RvcLog.e("ui: upload model failed", e)
                file.delete()
                ui.post { toast("导入失败：${e.message}") }
            }
        }.start()
    }

    private fun confirmDeleteModel(name: String) {
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(R.string.model_delete)
            .setMessage(getString(R.string.model_delete_confirm) + "\n\n$name")
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.action_delete) { _, _ ->
                Thread {
                    val err = try {
                        BackendClient.deleteModel(name); null
                    } catch (e: Exception) {
                        e.message
                    }
                    ui.post {
                        if (err == null) {
                            toast("已删除模型：$name")
                            refreshModels()
                        } else {
                            toast("删除失败：$err")
                        }
                    }
                }.start()
            }
            .show()
    }

    private fun pickIndex() {
        if (currentModelName == null) {
            toast("请先选择一个模型")
            return
        }
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
        }
        startActivityForResult(i, RC_PICK_INDEX)
    }

    private fun uploadIndex(file: File) {
        val model = currentModelName ?: return
        toast("正在导入索引…")
        Thread {
            val err = try {
                BackendClient.uploadIndex(model, file); null
            } catch (e: Exception) {
                e.message
            }
            file.delete()
            ui.post {
                if (err == null) {
                    toast("索引已关联到「$model」")
                    loadModelInfo(model)
                } else {
                    toast("索引导入失败：$err")
                }
            }
        }.start()
    }

    // ==================== ONNX ====================

    private fun refreshOnnxState(version: String) {
        val pkg = OptionalPkg.onnxFor(version)
        onnxPkg = pkg
        if (OptionalPkg.isInstalled(this, pkg)) {
            coverController.renderOnnxState(
                true, getString(R.string.onnx_state_ready), getString(R.string.onnx_install)
            )
            return
        }
        // 装了另一个版本：对当前模型没用，明说
        val other = if (version == "v2") OptionalPkg.HUBERT_ONNX_V1 else OptionalPkg.HUBERT_ONNX_V2
        val label = if (OptionalPkg.isInstalled(this, other)) {
            getString(R.string.onnx_state_wrong_version)
        } else {
            getString(R.string.onnx_state_missing)
        }
        coverController.renderOnnxState(false, label, getString(R.string.onnx_install))
    }

    private fun startInstallOnnx() {
        val pkg = onnxPkg ?: return
        if (OptionalPkg.isAnyRunning()) {
            toast(getString(R.string.optional_installing_short))
            return
        }
        val version = if (pkg.id == OptionalPkg.HUBERT_ONNX_V2.id) "v2" else "v1"
        val body = getString(
            if (version == "v2") R.string.onnx_dialog_body_v2 else R.string.onnx_dialog_body_v1
        )
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(R.string.onnx_dialog_title)
            .setMessage(body)
            .setNegativeButton(R.string.optional_close, null)
            .setPositiveButton(R.string.onnx_install) { _, _ -> doInstallOnnx(pkg, version) }
            .show()
    }

    private fun doInstallOnnx(pkg: OptionalPkg.Pkg, version: String) {
        coverController.renderOnnxState(
            false, getString(R.string.onnx_installing), getString(R.string.onnx_install)
        )
        showOptionalLogSheet(pkg)
        OptionalPkg.install(this, pkg, object : OptionalPkg.Listener {
            override fun onDone(success: Boolean, message: String) {
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    toast(message)
                    // HuBERT 在进程启动时按文件存在与否决定走 ONNX 还是 PyTorch
                    if (success) RvcService.restart(this@RvcBridgeActivity)
                    refreshOnnxState(version)
                    refreshOptionalPackages()
                }
            }
        })
    }

    // ==================== 音频 ====================

    private fun pickAudio() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(
                Intent.EXTRA_MIME_TYPES,
                arrayOf("audio/*", "application/octet-stream", "*/*")
            )
        }
        startActivityForResult(i, RC_PICK_AUDIO)
    }

    private fun clearAudio() {
        AudioPlayer.stop()
        selectedAudio = null
        coverController.renderSelectedAudio(null, null, false)
    }

    private fun toggleAudioPreview() {
        val f = selectedAudio ?: return
        AudioPlayer.toggle(f) { playing, error ->
            coverController.renderSelectedAudio(f.name, humanSize(f.length()), playing)
            if (error != null) toast(error)
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        when (requestCode) {
            RC_PICK_MODEL -> {
                val name = displayName(uri) ?: "model.pth"
                val dest = copyToTemp(uri, if (name.endsWith(".pth")) name else "$name.pth")
                if (dest != null) uploadModel(dest)
            }

            RC_PICK_INDEX -> {
                val name = displayName(uri) ?: "model.index"
                val dest = copyToTemp(uri, if (name.endsWith(".index")) name else "$name.index")
                if (dest != null) uploadIndex(dest)
            }

            RC_PICK_TTS_REF -> onTtsRefPicked(uri)

            RC_PICK_TTS_MODEL -> {
                val name = displayName(uri) ?: "voice.pth"
                val dest = copyToTemp(uri, if (name.endsWith(".pth", true)) name else "$name.pth")
                if (dest != null) importTtsModel(dest)
            }

            RC_PICK_AUDIO -> {
                val name = displayName(uri) ?: "audio.wav"
                val dest = copyToUploads(uri, name)
                if (dest != null) {
                    selectedAudio = dest
                    coverController.renderSelectedAudio(dest.name, humanSize(dest.length()), false)
                    refreshStorage()
                }
            }
        }
    }

    private fun displayName(uri: Uri): String? = try {
        contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { c -> if (c.moveToFirst()) c.getString(0) else null }
    } catch (_: Exception) {
        uri.lastPathSegment
    }

    /**
     * 模型/索引的中转目录：上传成功后立即删除。
     *
     * 不能放进 uploads/ —— 那里是「已导入音频」的数据源，
     * 模型混进去会让用户在音频列表里看到一堆 .pth/.index。
     */
    private fun copyToTemp(uri: Uri, name: String): File? = try {
        val dir = File(cacheDir, "import").apply { mkdirs() }
        val dest = File(dir, name.replace("/", "_"))
        val opened = contentResolver.openInputStream(uri)
        if (opened == null) {
            toast("无法读取该文件")
            null
        } else {
            opened.use { input -> dest.outputStream().use { out -> input.copyTo(out) } }
            dest
        }
    } catch (e: Exception) {
        RvcLog.e("ui: copy temp failed", e)
        toast("文件读取失败：${e.message}")
        null
    }

    private fun copyToUploads(uri: Uri, name: String): File? = try {
        val dir = EnvPaths.uploadsDir(this).apply { mkdirs() }
        val dest = File(dir, name.replace("/", "_"))
        val opened = contentResolver.openInputStream(uri)
        if (opened == null) {
            toast("无法读取该文件")
            null
        } else {
            opened.use { input -> dest.outputStream().use { out -> input.copyTo(out) } }
            dest
        }
    } catch (e: Exception) {
        RvcLog.e("ui: copy uri failed", e)
        toast("文件读取失败：${e.message}")
        null
    }

    // ==================== 转换 ====================

    private fun startConvert(p: RvcParamsUi, autoDeleteInput: Boolean) {
        val audio = selectedAudio
        if (audio == null) {
            toast("请先选择音频")
            return
        }
        val model = currentModelName
        if (model == null) {
            toast("请先添加模型")
            return
        }

        AudioPlayer.stop()
        resultFile = null
        lastFailedTask = null
        progressState = ConvertProgressUi(running = true, progress = 0, stage = "提交中", message = "正在提交任务…")
        coverController.renderConvertProgress(progressState)
        coverController.renderResult(null)
        convertStartedAt = System.currentTimeMillis()
        convertAutoDelete = autoDeleteInput

        Thread {
            try {
                val id = BackendClient.submitConvert(
                    audioFile = audio,
                    modelName = model,
                    key = p.key,
                    method = p.method,
                    indexRate = p.indexRate.toDouble(),
                    filterRadius = p.filterRadius,
                    rmsMixRate = p.rmsMixRate.toDouble(),
                    protect = p.protect.toDouble(),
                    autoDeleteInput = autoDeleteInput,
                )
                currentTaskId = id
                ui.post { pollTask(id) }
            } catch (e: Exception) {
                RvcLog.e("ui: submit convert failed", e)
                ui.post {
                    // 提交阶段就失败，后端还没 task_id —— 造一个本地状态，
                    // 让「导出诊断报告」入口照常出现，栈信息放 errorTrace
                    val local = BackendClient.TaskStatus(
                        id = "", status = "failed", stage = "submit", progress = 0,
                        message = "提交失败", error = e.message ?: e.javaClass.simpleName,
                        outputFile = null, downloadUrl = null,
                        errorType = e.javaClass.simpleName,
                        errorTrace = e.stackTraceToString(),
                    )
                    lastFailedTask = local
                    progressState = ConvertProgressUi(
                        running = false, progress = 0, stage = "提交失败",
                        message = "", error = local.error, errorTrace = null
                    )
                    coverController.renderConvertProgress(progressState)
                    stopTaskPoll()
                }
            }
        }.start()
    }

    private fun pollTask(taskId: String) {
        stopTaskPoll()
        val r = object : Runnable {
            override fun run() {
                Thread {
                    val st = try {
                        BackendClient.pollTask(taskId)
                    } catch (_: Exception) {
                        null
                    }
                    ui.post {
                        if (st == null) {
                            progressState = progressState.copy(message = "查询任务失败，重试中…")
                            coverController.renderConvertProgress(progressState)
                            ui.postDelayed(this, 3000)
                            return@post
                        }
                        val elapsed = (System.currentTimeMillis() - convertStartedAt) / 1000
                        when (st.status) {
                            "done" -> {
                                progressState = ConvertProgressUi(
                                    running = false, progress = 100, stage = "完成",
                                    message = st.message.ifEmpty { "转换完成" }
                                )
                                coverController.renderConvertProgress(progressState)
                                finishTask(st, "完成", elapsed)
                            }

                            "partial" -> {
                                progressState = ConvertProgressUi(
                                    running = false,
                                    progress = if (st.progress > 0) st.progress else 90,
                                    stage = "部分完成",
                                    message = st.message.ifEmpty { "转换中断，已保留已完成部分" }
                                )
                                lastFailedTask = st
                                coverController.renderConvertProgress(progressState)
                                finishTask(st, "部分完成", elapsed)
                            }

                            "failed" -> {
                                progressState = ConvertProgressUi(
                                    running = false, progress = 0, stage = "失败",
                                    message = "", error = st.error.ifEmpty { "转换失败" },
                                    errorTrace = null
                                )
                                lastFailedTask = st
                                coverController.renderConvertProgress(progressState)
                                stopTaskPoll()
                            }

                            else -> {
                                progressState = ConvertProgressUi(
                                    running = true, progress = st.progress,
                                    stage = st.stage.ifEmpty { "处理中" },
                                    message = st.message.ifEmpty {
                                        if (st.stage.isNotEmpty()) st.stage else "处理中…"
                                    }
                                )
                                coverController.renderConvertProgress(progressState)
                                ui.postDelayed(this, 1500)
                            }
                        }
                    }
                }.start()
            }
        }
        taskPoll = r
        ui.post(r)
    }

    private fun stopTaskPoll() {
        taskPoll?.let { ui.removeCallbacks(it) }
        taskPoll = null
    }

    private fun finishTask(st: BackendClient.TaskStatus, label: String, elapsed: Long) {
        // 后端按 auto_delete_input 删掉了本次输入，界面上的"已选音频"
        // 就指向一个不存在的文件了 —— 试听会静默失败，下次转换也会 404。
        // 这里主动清空，让用户看到"重新选择音频"而不是对着坏状态发呆。
        if (convertAutoDelete) {
            selectedAudio = null
            coverController.renderSelectedAudio(null, null, false)
        }
        val name = st.outputFile ?: st.downloadUrl?.substringAfterLast("/")
        if (name.isNullOrEmpty()) {
            progressState = progressState.copy(message = "$label，但未找到输出文件")
            coverController.renderConvertProgress(progressState)
            stopTaskPoll()
            return
        }
        // 结果文件已经通过 proot bind mount 直接落在 outputs/ 里，
        // 不需要再走 HTTP 下载 —— 之前的"下载"目标正是服务器正在读的同一个文件，
        // FileOutputStream 一打开就把文件截断，服务器读到的自然是空流
        // （这就是 unexpected end of stream 和"试听没反应"的真正原因）。
        val dir = EnvPaths.outputsDir(this).apply { mkdirs() }
        val dest = File(dir, name)
        if (dest.exists() && dest.length() > 1024) {
            resultFile = dest
            coverController.renderResult(
                ConvertResultUi(
                    outputFilename = name,
                    statusText = label,
                    elapsedText = "${elapsed}s",
                    downloadUrl = st.downloadUrl ?: ""
                )
            )
            stopTaskPoll()
            refreshStorage()
            return
        }
        // 兜底：文件还没落盘（极少数，如输出目录权限异常）才走下载
        Thread {
            try {
                BackendClient.downloadResult(name, dest)
                ui.post {
                    resultFile = dest
                    coverController.renderResult(
                        ConvertResultUi(
                            outputFilename = name,
                            statusText = label,
                            elapsedText = "${elapsed}s",
                            downloadUrl = st.downloadUrl ?: ""
                        )
                    )
                    stopTaskPoll()
                    refreshStorage()
                }
            } catch (e: Exception) {
                RvcLog.e("ui: auto download failed", e)
                ui.post {
                    progressState = progressState.copy(message = "$label，自动下载失败：${e.message}")
                    coverController.renderConvertProgress(progressState)
                    stopTaskPoll()
                }
            }
        }.start()
    }

    private fun toggleResultPreview() {
        val f = resultFile ?: return
        AudioPlayer.toggle(f) { playing, error ->
            coverController.renderResult(
                ConvertResultUi(
                    outputFilename = f.name,
                    statusText = progressState.stage,
                    elapsedText = "",
                    downloadUrl = ""
                ),
                playing
            )
            if (error != null) toast(error)
        }
    }

    private fun exportResult() {
        val f = resultFile ?: return
        shareFile(f, "audio/wav", "分享转换结果")
    }

    private fun resetForAnotherRun() {
        AudioPlayer.stop()
        resultFile = null
        currentTaskId = null
        lastFailedTask = null
        progressState = ConvertProgressUi()
        coverController.renderConvertProgress(progressState)
        coverController.renderResult(null)
    }

    private fun shareFile(f: File, mime: String, title: String) {
        try {
            val uri = androidx.core.content.FileProvider.getUriForFile(
                this, "$packageName.fileprovider", f
            )
            val i = Intent(Intent.ACTION_SEND).apply {
                type = mime
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(i, title))
        } catch (e: Exception) {
            RvcLog.w("ui: share failed: ${e.message}")
            toast("已保存：${f.absolutePath}")
        }
    }

    // ==================== 参数与预设 ====================

    private fun toStoreParams(p: RvcParamsUi) = ParamStore.Params(
        key = p.key.toFloat(),
        method = methodIndex(p.method),
        index = p.indexRate,
        filter = p.filterRadius.toFloat(),
        rms = p.rmsMixRate,
        protect = p.protect,
    )

    private fun fromStoreParams(p: ParamStore.Params) = RvcParamsUi(
        key = p.key.toInt(),
        method = methodValue(p.method),
        indexRate = p.index,
        filterRadius = p.filter.toInt(),
        rmsMixRate = p.rms,
        protect = p.protect,
    )

    private fun methodIndex(value: String): Int =
        resources.getStringArray(R.array.f0_method_values).indexOf(value).coerceAtLeast(0)

    private fun methodValue(index: Int): String =
        resources.getStringArray(R.array.f0_method_values).getOrElse(index) { "harvest" }

    private fun persistParams() {
        if (!paramsLoaded) return
        ParamStore.saveLast(this, toStoreParams(params))
    }

    private fun schedulePersist() {
        if (!paramsLoaded) return
        ui.removeCallbacks(paramSaver)
        ui.postDelayed(paramSaver, 500)
    }

    private fun renderPresets(active: String?) {
        coverController.renderPresets(ParamStore.presets(this).map { it.name }, active)
    }

    private fun applyPreset(name: String) {
        val p = ParamStore.presets(this).firstOrNull { it.name == name } ?: return
        params = fromStoreParams(p.params)
        coverController.renderParams(params)
        renderPresets(name)
        toast("已应用：$name")
    }

    // ==================== 可选组件 ====================

    /**
     * 按当前音高方法决定提示条内容。
     *
     * harvest / crepe 的依赖随环境装好，走不到这里；
     * pm 需要 praat-parselmouth（内置模块），rmvpe 需要 173MB 权重。
     */
    private fun refreshMethodHint() {
        val pkg = OptionalPkg.requiredBy(params.method)
        optionalPkg = pkg
        if (pkg == null) {
            coverController.renderMethodHint(false)
            return
        }
        if (optionalInstalledId == pkg.id) {
            coverController.renderMethodHint(false)
            return
        }
        // 先按「未装」露出，探测结果回来再纠正 —— 晚出现比闪一下好
        coverController.renderMethodHint(
            true, hintText(pkg, false), buttonText()
        )
        val generation = ++optionalCheckGeneration
        optionalExecutor.execute {
            val installed = try {
                OptionalPkg.isInstalled(this, pkg)
            } catch (e: Exception) {
                RvcLog.e("optional: check ${pkg.id} failed", e)
                false
            }
            runOnUiThread {
                if (generation != optionalCheckGeneration) return@runOnUiThread
                if (installed) optionalInstalledId = pkg.id
                if (installed || optionalPkg?.id != pkg.id) {
                    coverController.renderMethodHint(false)
                } else {
                    coverController.renderMethodHint(true, hintText(pkg, false), buttonText())
                }
            }
        }
    }

    private fun hintText(pkg: OptionalPkg.Pkg, installed: Boolean): String {
        val name = pkg.title.substringBefore('（')
        return when {
            OptionalPkg.isAnyRunning() -> getString(R.string.optional_installing, name)
            installed -> ""
            pkg.kind == OptionalPkg.Kind.REMOTE_FILE ->
                getString(R.string.optional_hint_remote, name, pkg.sizeLabel)
            else -> getString(R.string.optional_hint_asset, name)
        }
    }

    private fun buttonText(): String = getString(
        if (OptionalPkg.isAnyRunning()) R.string.optional_installing_short
        else R.string.optional_install
    )

    private fun startInstallOptional(method: String) {
        val pkg = OptionalPkg.byId(OptionalPkg.requiredBy(method)?.id ?: "") ?: return
        installOptionalNow(pkg)
    }

    private fun startInstallOptionalPkg(pkgId: String) {
        val pkg = OptionalPkg.byId(pkgId) ?: return
        installOptionalNow(pkg)
    }

    private fun installOptionalNow(pkg: OptionalPkg.Pkg) {
        if (OptionalPkg.isAnyRunning()) {
            toast(getString(R.string.optional_installing_short))
            return
        }
        showOptionalLogSheet(pkg)
        OptionalPkg.install(this, pkg, object : OptionalPkg.Listener {
            override fun onDone(success: Boolean, message: String) {
                runOnUiThread {
                    if (isDestroyed) return@runOnUiThread
                    if (success) {
                        optionalInstalledId = pkg.id
                        toast(message)
                        // 权重到位后重启后端，让预检重新跑并清掉错误状态
                        if (pkg.id == OptionalPkg.HUBERT.id) {
                            RvcService.restart(this@RvcBridgeActivity)
                            setHealth(BackendHealth.STARTING)
                            waitForServer()
                        }
                    } else {
                        toast(getString(R.string.optional_failed))
                    }
                    refreshMethodHint()
                    refreshOptionalPackages()
                }
            }
        })
    }

    /**
     * 可选组件安装日志抽屉。
     *
     * 为什么单独开一个 BottomSheet 而不是塞进主安装遮罩：这些组件是少数派需求，
     * 装的时候用户往往已经在正常用 App 了，铺满全屏打断感太强。
     */
    private fun showOptionalLogSheet(pkg: OptionalPkg.Pkg) {
        val sheet = com.google.android.material.bottomsheet.BottomSheetDialog(this)
        val view = layoutInflater.inflate(R.layout.sheet_rvc_log_console, null)
        sheet.setContentView(view)
        view.findViewById<View>(R.id.rvc_sheet_btn_diag).setOnClickListener {
            sheet.dismiss()
            showDiagnosticReport()
        }
        val console = LogConsole(this)
        console.bind(LogStore.optional)
        val slot = view.findViewById<FrameLayout>(R.id.rvc_sheet_log_slot)
        slot.addView(
            console,
            FrameLayout.LayoutParams(
                FrameLayout.LayoutParams.MATCH_PARENT,
                FrameLayout.LayoutParams.MATCH_PARENT
            )
        )
        sheet.setOnShowListener { console.attach() }
        sheet.setOnDismissListener { console.detach() }
        sheet.show()
    }

    /**
     * 刷新设置页的可选组件列表。
     *
     * 必须走后台线程：ASSET_MODULE 类的"是否已装"要起一个 proot 子进程
     * 去 `python3 -c 'import xxx'`，在主线程做等于把界面冻住十几秒
     * （proot 启动 + 加载 torch 的导入链）。REMOTE_FILE 类只看文件大小，
     * 但没必要为它单独开一条路径。
     */
    private fun refreshOptionalPackages() {
        val runningId = OptionalPkg.runningId()
        // 先用已知状态垫一版，避免设置页出现空白闪烁
        val quick = OptionalPkg.ALL.map { pkg ->
            OptionalPkgUi(
                id = pkg.id, title = pkg.title, sizeLabel = pkg.sizeLabel,
                description = pkg.why, installed = false,
                downloading = runningId == pkg.id, progress = 0,
            )
        }
        settingsController.renderOptionalPackages(quick)

        val generation = ++optionalListGeneration
        optionalExecutor.execute {
            val resolved = OptionalPkg.ALL.map { pkg ->
                OptionalPkgUi(
                    id = pkg.id,
                    title = pkg.title,
                    sizeLabel = pkg.sizeLabel,
                    description = pkg.why,
                    installed = try {
                        OptionalPkg.isInstalled(this, pkg)
                    } catch (_: Exception) {
                        false
                    },
                    downloading = OptionalPkg.runningId() == pkg.id,
                    progress = 0,
                )
            }
            runOnUiThread {
                if (generation != optionalListGeneration || isDestroyed) return@runOnUiThread
                settingsController.renderOptionalPackages(resolved)
            }
        }
    }

    @Volatile private var optionalListGeneration = 0

    // ==================== 依赖缺失 ====================

    private fun showDependencyError(detail: String) {
        val missingWeights = OptionalPkg.missingRequired(this)
        val title = getString(R.string.dep_banner_title)
        coverController.renderDependencyBanner(true, title, detail)
        // 按钮行为按缺的东西分岔：缺权重走补下载（几分钟），
        // 缺 pip 模块走补齐依赖（十几分钟）。用同一个按钮但文案不同。
        pendingDepFixIsWeight = missingWeights.isNotEmpty()
    }

    private var pendingDepFixIsWeight = false

    /**
     * 「重新安装环境」：连 rootfs 一起重来。
     *
     * 和「补齐依赖」的区别在于是否信任现有 rootfs。bootstrap 只会补装缺的东西，
     * 当 apt 数据库本身坏了（dpkg 半配置状态）、或者用户想彻底清干净时，
     * 必须把 .env-ready 摘掉 —— EnvManager 看到 marker 缺失才会重新解压整棵树。
     * 下载好的 rootfs.tar.gz 保留，所以这一步不重新下 26MB。
     */
    private fun confirmReinstallEnvironment() {
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(R.string.reinstall_title)
            .setMessage(R.string.reinstall_body)
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.reinstall_confirm) { _, _ ->
                Thread {
                    // 只删 marker，不删 envRoot：EnvManager 的 rootfsOk 判断会失败，
                    // 由它自己走「清理不可用 rootfs → 重新解压」的既有分支
                    File(EnvPaths.envRoot(this), ".env-ready").delete()
                    ui.post {
                        toast("正在重新安装环境…")
                        fixDependencies()
                    }
                }.start()
            }
            .show()
    }

    private fun handleFixDependency() {
        if (pendingDepFixIsWeight) {
            val missing = OptionalPkg.missingRequired(this)
            if (missing.isNotEmpty()) {
                coverController.renderDependencyBanner(false)
                installOptionalNow(missing.first())
                return
            }
        }
        fixDependencies()
    }

    /**
     * 「补齐依赖」：回到安装遮罩并保留已有内容续跑 bootstrap。
     *
     * 为什么不是直接调 EnvManager.install()：遮罩要显示出来，
     * 用户才能看到 apt/pip 实时输出 —— 这一轮大概率要装几分钟。
     */
    private fun fixDependencies() {
        coverController.renderDependencyBanner(false)
        RvcService.clearDependencyError()
        EnvSettings.setInstalled(this, false)
        RvcService.stop(this) // 停后端，避免 bootstrap 期间反复重启抢资源
        installOverlayVisible = true
        renderInstallOverlay(true, getString(R.string.install_running), 0, false)
        renderBackendHealth(BackendHealth.INSTALLING)
        bindInstallListener()
        attachInstallConsole()
    }

    // ==================== 存储与清理 ====================

    private fun refreshStorage() {
        Thread {
            val usage = try {
                BackendClient.storageUsage()
            } catch (_: Exception) {
                null
            }
            ui.post {
                if (usage == null) {
                    settingsController.renderStorage(StorageUi())
                    return@post
                }
                val up = usage.optJSONObject("uploads")?.optLong("bytes", 0L) ?: 0L
                val out = usage.optJSONObject("outputs")?.optLong("bytes", 0L) ?: 0L
                settingsController.renderStorage(
                    StorageUi(
                        uploadsBytes = up,
                        outputsBytes = out,
                        totalBytes = usage.optLong("total", up + out)
                    )
                )
            }
        }.start()
    }

    private fun cleanAudioCache() {
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setMessage("将删除全部已导入音频（正在转换的会跳过），确定吗？")
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.action_clear) { _, _ ->
                Thread {
                    val err = try {
                        BackendClient.deleteAudio(null); null
                    } catch (e: Exception) {
                        e.message
                    }
                    ui.post {
                        toast(if (err == null) "已清理全部音频" else "清理失败：$err")
                        clearAudio()
                        refreshStorage()
                    }
                }.start()
            }
            .show()
    }

    private fun cleanOrphans() {
        Thread {
            val freed = try {
                BackendClient.cleanupOrphans()
            } catch (_: Exception) {
                -1L
            }
            ui.post {
                if (freed >= 0) {
                    toast(getString(R.string.history_clean_orphans_done, humanSize(freed)))
                    refreshStorage()
                } else {
                    toast("清理失败")
                }
            }
        }.start()
    }

    // ==================== 作品历史 ====================

    private var historySheet: HistorySheetController? = null

    private fun openHistory() {
        Thread {
            val arr = try {
                BackendClient.history()
            } catch (_: Exception) {
                null
            }
            val usage = try {
                BackendClient.storageUsage()
            } catch (_: Exception) {
                null
            }
            ui.post {
                if (arr == null) {
                    toast("读取作品记录失败")
                    return@post
                }
                val items = (0 until arr.length()).mapNotNull { i ->
                    val o = arr.optJSONObject(i) ?: return@mapNotNull null
                    val status = o.optString("status")
                    val when_ = o.optString("finished_at").ifEmpty { o.optString("created_at") }
                    HistoryItemUi(
                        id = o.optString("id"),
                        outputFilename = o.optString("output_file").ifEmpty { "（无输出）" },
                        modelName = o.optString("model").ifEmpty { "未知模型" },
                        summary = buildString {
                            append(if (status == "done") "完成" else if (status == "partial") "部分完成" else "失败")
                            if (when_.isNotEmpty()) append(" · ").append(when_.replace('T', ' ').take(16))
                            val size = o.optLong("size", 0L)
                            if (size > 0) append(" · ").append(humanSize(size))
                        },
                        downloadUrl = o.optString("output_file"),
                    )
                }
                val outBytes = usage?.optJSONObject("outputs")?.optLong("bytes", 0L) ?: 0L
                val sheet = historySheet ?: HistorySheetController(this, historyCallbacks).also {
                    historySheet = it
                }
                sheet.show(
                    items,
                    getString(
                        R.string.history_usage_format,
                        usage?.optInt("history_count", items.size) ?: items.size,
                        humanSize(outBytes),
                        humanSize(usage?.optJSONObject("uploads")?.optLong("bytes", 0L) ?: 0L)
                    )
                )
            }
        }.start()
    }

    private fun playHistory(item: HistoryItemUi) {
        val name = item.outputFilename
        if (name.isEmpty() || name.startsWith("（")) {
            toast("该记录没有音频")
            return
        }
        val file = File(EnvPaths.outputsDir(this), name)
        if (!file.exists()) {
            toast("音频文件已不存在")
            return
        }
        AudioPlayer.toggle(file) { playing, error ->
            if (error != null) toast(error) else if (playing) toast("开始播放")
        }
    }

    private fun exportHistory(item: HistoryItemUi) {
        val name = item.outputFilename
        if (name.isEmpty() || name.startsWith("（")) {
            toast("该记录没有可导出的音频")
            return
        }
        Thread {
            val err = try {
                val dir = EnvPaths.publicOutputsDir().apply { mkdirs() }
                val dest = File(dir, name)
                BackendClient.downloadResult(name, dest)
                android.media.MediaScannerConnection.scanFile(
                    this, arrayOf(dest.absolutePath), arrayOf("audio/wav"), null
                )
                null
            } catch (e: Exception) {
                e.message
            }
            runOnUiThread {
                if (err == null) toast(getString(R.string.export_success))
                else toast("导出失败：$err")
            }
        }.start()
    }

    private fun deleteHistory(item: HistoryItemUi) {
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setMessage(R.string.history_delete_confirm)
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.action_delete) { _, _ ->
                Thread {
                    val freed = try {
                        BackendClient.deleteHistory(item.id)
                    } catch (_: Exception) {
                        -1L
                    }
                    ui.post {
                        if (freed >= 0) {
                            toast("已删除，释放 ${humanSize(freed)}")
                            openHistory()
                            refreshStorage()
                        } else {
                            toast("删除失败")
                        }
                    }
                }.start()
            }
            .show()
    }

    // ==================== 诊断报告 ====================

    private fun showDiagnosticReport() {
        val progress = android.app.AlertDialog.Builder(this)
            .setMessage(R.string.report_generating)
            .setCancelable(false)
            .create()
        progress.show()

        Thread {
            val task = lastFailedTask
            val text = try {
                DiagnosticReport.build(this, task)
            } catch (e: Exception) {
                RvcLog.e("ui: build diagnostic failed", e)
                null
            }
            ui.post {
                progress.dismiss()
                if (text == null) {
                    toast(getString(R.string.report_failed, "收集信息出错"))
                    return@post
                }
                showReportDialog(text)
            }
        }.start()
    }

    private fun showReportDialog(initial: String) {
        val pad = (16 * resources.displayMetrics.density).toInt()
        val container = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(pad, pad, pad, 0)
        }

        // 变量名不能叫 hint —— 会遮蔽下面 EditText 的 hint 属性
        val hintView = android.widget.TextView(this).apply {
            text = getString(R.string.report_hint)
            textSize = 12f
            setTextColor(ContextCompat.getColor(context, R.color.text_muted))
        }
        container.addView(hintView)

        val noteLabel = android.widget.TextView(this).apply {
            text = getString(R.string.report_note_label)
            textSize = 13f
            setTextColor(ContextCompat.getColor(context, R.color.text_primary))
            setPadding(0, pad, 0, 0)
        }
        container.addView(noteLabel)

        val note = android.widget.EditText(this).apply {
            hint = getString(R.string.report_note_hint)
            textSize = 13f
            minLines = 2
            maxLines = 4
            inputType = android.text.InputType.TYPE_CLASS_TEXT or
                android.text.InputType.TYPE_TEXT_FLAG_MULTI_LINE
        }
        container.addView(note)

        val preview = android.widget.TextView(this).apply {
            text = initial
            textSize = 10f
            setTextColor(ContextCompat.getColor(context, R.color.log_text))
            setBackgroundColor(ContextCompat.getColor(context, R.color.log_bg))
            typeface = android.graphics.Typeface.MONOSPACE
            setPadding(pad / 2, pad / 2, pad / 2, pad / 2)
            setTextIsSelectable(true)
        }
        val previewWrap = android.widget.ScrollView(this).apply {
            addView(preview)
            isVerticalScrollBarEnabled = true
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                (200 * resources.displayMetrics.density).toInt()
            ).apply { topMargin = pad }
        }
        container.addView(previewWrap)

        // 备注边写边进预览：不然用户写完不知道那句话会插到哪
        note.addTextChangedListener(object : android.text.TextWatcher {
            override fun beforeTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
            override fun onTextChanged(s: CharSequence?, a: Int, b: Int, c: Int) = Unit
            override fun afterTextChanged(s: android.text.Editable?) {
                preview.text = withNote(initial, s?.toString().orEmpty())
            }
        })

        val dialog = android.app.AlertDialog.Builder(this)
            .setTitle(R.string.report_title)
            .setView(container)
            .setPositiveButton(R.string.report_copy, null)
            .setNeutralButton(R.string.report_share, null)
            .setNegativeButton(R.string.report_close, null)
            .create()

        dialog.setOnShowListener {
            // 复制/分享都要带上用户临时写的备注，所以在点击时才拼最终文本
            dialog.getButton(android.app.AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                val full = withNote(initial, note.text.toString())
                val cm = getSystemService(CLIPBOARD_SERVICE) as android.content.ClipboardManager
                cm.setPrimaryClip(android.content.ClipData.newPlainText("RVC 诊断报告", full))
                toast(getString(R.string.report_copied))
            }
            dialog.getButton(android.app.AlertDialog.BUTTON_NEUTRAL).setOnClickListener {
                val full = withNote(initial, note.text.toString())
                val f = DiagnosticReport.write(this, full)
                if (f == null) {
                    toast(getString(R.string.report_failed, "写入失败"))
                    return@setOnClickListener
                }
                val uri = androidx.core.content.FileProvider.getUriForFile(
                    this, "$packageName.fileprovider", f
                )
                val send = Intent(Intent.ACTION_SEND).apply {
                    type = "text/plain"
                    putExtra(Intent.EXTRA_SUBJECT, "Infinite RVC 诊断报告")
                    putExtra(Intent.EXTRA_STREAM, uri)
                    addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                }
                startActivity(Intent.createChooser(send, getString(R.string.report_share)))
            }
        }
        dialog.show()
    }

    /** 把用户备注插到报告末尾（在结束线之前）。 */
    private fun withNote(base: String, note: String): String {
        if (note.isBlank()) return base
        val marker = "[用户描述]"
        return if (base.contains(marker)) {
            base.replace("$marker\n(未填写)", "$marker\n${note.trim()}")
        } else {
            base.replaceFirst("\n报告结束", "\n[用户描述]\n${note.trim()}\n\n报告结束")
        }
    }

    // ==================== 更新 ====================

    private fun checkUpdateSilently() {
        if (updateCheckRunning) return
        updateCheckRunning = true
        Thread {
            val result = try {
                UpdateChecker.check(this)
            } catch (e: Exception) {
                RvcLog.w("ui: update check failed: ${e.message}")
                null
            }
            ui.post {
                updateCheckRunning = false
                when (result) {
                    is UpdateChecker.Result.Available -> {
                        pendingUpdate = result.release
                        renderUpdateDot(true)
                        settingsController.renderUpdateState(
                            UpdateChecker.currentVersionName(this), true
                        )
                    }

                    is UpdateChecker.Result.UpToDate -> {
                        pendingUpdate = null
                        renderUpdateDot(false)
                        settingsController.renderUpdateState(result.current, false)
                    }

                    else -> {
                        pendingUpdate = null
                        renderUpdateDot(false)
                    }
                }
            }
        }.start()
    }

    private fun onUpdateClicked() {
        val known = pendingUpdate
        if (known != null) {
            showUpdateDialog(known)
            return
        }
        toast(getString(R.string.update_checking))
        Thread {
            val result = try {
                UpdateChecker.check(this)
            } catch (e: Exception) {
                UpdateChecker.Result.Failed(e.message ?: "未知错误")
            }
            ui.post {
                when (result) {
                    is UpdateChecker.Result.Available -> {
                        pendingUpdate = result.release
                        renderUpdateDot(true)
                        showUpdateDialog(result.release)
                    }

                    is UpdateChecker.Result.UpToDate -> {
                        renderUpdateDot(false)
                        toast(getString(R.string.update_uptodate, result.current))
                    }

                    is UpdateChecker.Result.Failed ->
                        toast(getString(R.string.update_failed, result.reason))
                }
            }
        }.start()
    }

    /**
     * 更新详情弹窗。
     *
     * Release notes 可能上千字，AlertDialog 的 setMessage 不会滚动，
     * 长文本会把按钮挤出屏幕，所以自建带 ScrollView 的视图限高。
     */
    private fun showUpdateDialog(release: UpdateChecker.Release) {
        val density = resources.displayMetrics.density
        val pad = (20 * density).toInt()

        val head = android.widget.TextView(this).apply {
            text = buildString {
                append(getString(R.string.update_current, UpdateChecker.currentVersionName(this@RvcBridgeActivity)))
                if (release.mandatory) {
                    append("\n")
                    append(getString(R.string.update_mandatory))
                }
            }
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@RvcBridgeActivity, R.color.text_secondary))
            setPadding(pad, pad, pad, (8 * density).toInt())
        }

        val body = android.widget.TextView(this).apply {
            text = release.notes.ifBlank { getString(R.string.update_notes_title) }
            textSize = 13.5f
            setLineSpacing(0f, 1.25f)
            setTextColor(ContextCompat.getColor(this@RvcBridgeActivity, R.color.text_primary))
            setPadding(pad, 0, pad, pad)
        }

        val scroll = android.widget.ScrollView(this).apply {
            addView(body)
            layoutParams = android.widget.LinearLayout.LayoutParams(
                android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                (320 * density).toInt()
            )
        }

        val container = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            addView(head)
            addView(scroll)
        }

        android.app.AlertDialog.Builder(this)
            .setTitle(getString(R.string.update_available_title, release.versionName))
            .setView(container)
            .setPositiveButton(R.string.update_download) { _, _ -> startDownloadUpdate(release) }
            .setNegativeButton(R.string.update_later, null)
            .show()
    }

    private fun startDownloadUpdate(release: UpdateChecker.Release) {
        val dlg = android.app.AlertDialog.Builder(this)
            .setTitle(getString(R.string.update_downloading, release.versionName))
            .setMessage("0%")
            .setCancelable(false)
            .setNegativeButton(R.string.action_cancel, null)
            .create()
        dlg.show()

        val cancelled = java.util.concurrent.atomic.AtomicBoolean(false)
        dlg.setOnDismissListener { cancelled.set(true) }

        Thread {
            val file = try {
                UpdateChecker.download(
                    this, release,
                    progress = UpdateChecker.Progress { done, total ->
                        if (total > 0) {
                            val pct = (done * 100 / total).toInt()
                            ui.post {
                                dlg.setMessage("$pct%  (${humanSize(done)} / ${humanSize(total)})")
                            }
                        } else {
                            ui.post { dlg.setMessage(humanSize(done)) }
                        }
                    },
                    cancelled = { cancelled.get() },
                )
            } catch (e: Exception) {
                RvcLog.e("ui: update download failed", e)
                null
            }
            ui.post {
                dlg.dismiss()
                if (file == null) {
                    if (!cancelled.get()) toast(getString(R.string.update_download_failed))
                    return@post
                }
                installApk(file)
            }
        }.start()
    }

    /**
     * 拉起系统安装界面。
     *
     * Android 8.0 起装 APK 需要「安装未知应用」授权。没授权时 startActivity
     * 会直接失败（部分机型抛 ActivityNotFoundException，部分静默不弹），
     * 用户只看到「安装失败」完全不知道下一步做什么 —— 所以先自己查一遍。
     */
    private fun installApk(file: File) {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
            !packageManager.canRequestPackageInstalls()
        ) {
            android.app.AlertDialog.Builder(this)
                .setTitle(R.string.update_install_permission_title)
                .setMessage(R.string.update_install_permission_body)
                .setPositiveButton(R.string.update_install_permission_go) { _, _ ->
                    try {
                        startActivity(
                            Intent(
                                android.provider.Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES,
                                Uri.parse("package:$packageName")
                            )
                        )
                    } catch (e: Exception) {
                        RvcLog.w("ui: open install permission settings failed: ${e.message}")
                        toast(getString(R.string.update_install_permission_manual))
                    }
                }
                .setNegativeButton(R.string.action_cancel, null)
                .show()
            return
        }
        try {
            val uri = androidx.core.content.FileProvider.getUriForFile(
                this, "$packageName.fileprovider", file
            )
            val intent = Intent(Intent.ACTION_VIEW).apply {
                setDataAndType(uri, "application/vnd.android.package-archive")
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
                addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            }
            toast(getString(R.string.update_install_hint))
            startActivity(intent)
        } catch (e: Exception) {
            RvcLog.e("ui: install apk failed", e)
            toast(getString(R.string.update_download_failed))
        }
    }

    // ==================== GPT-SoVITS 语音合成 ====================

    /** 当前选中的 TTS 版本。 */
    private var ttsVariant: GsvEngine.Variant = GsvEngine.Variant.V4
    private var ttsBackend: String = "auto"

    /** 选中的 RVC 音色（翻唱页上传过的 .pth），null 表示不用。 */
    private var ttsRvcVoice: String? = null
    private var ttsRvcIndex: File? = null

    /** 参考音频（3~10 秒）。 */
    private var ttsRefAudio: File? = null

    /** 参考音频对应的文本。 */
    private var ttsRefText: String = ""

    /** 最近一次合成结果。 */
    private var ttsResult: File? = null

    /**
     * 模型与推理后端选择。
     *
     * 分两段列：
     *
     *  · **底模版本**（V4 / V5 Turbo）—— 决定用哪套 ONNX 图与权重
     *  · **RVC 音色**（翻唱页上传过的 .pth）—— 合成后做音色转换
     *
     * 以前只列底模，导致在翻唱页传过的音色在这里看不到，还得绕回去开
     * 「应用到翻唱音色」那个开关。现在两件事在同一处选。
     *
     * 音色直接从 `modelsDir` 扫，不依赖后端是否在跑 —— TTS 是原生推理，
     * 不需要 proot 环境就绪。
     */
    /**
     * 刷新 TTS 页顶部的「资源就绪」提示。
     *
     * 只关心当前选中的版本：没下就提示还差多少，下好了就把提示收起来。
     */
    private fun renderTtsReadiness() {
        if (GsvTts.isReady(this, ttsVariant)) {
            ttsController.renderProgress(false, 0, "", "")
            return
        }
        val missing = GsvTts.missingBytes(this, ttsVariant)
        val size = if (missing > 1024L * 1024 * 1024) {
            "%.1f GB".format(missing / 1024.0 / 1024 / 1024)
        } else {
            "%.0f MB".format(missing / 1024.0 / 1024)
        }
        ttsController.renderProgress(
            false, 0, "资源未就绪", "${ttsVariant.label} 还需下载 $size"
        )
    }

    /**
     * 选择音色。
     *
     * 这里**只列角色**（翻唱页上传的 .pth / 可选 index），不再混进 V4 / V5 Turbo
     * 底模 —— 底模属于「模型模式」，选了哪个版本才去下哪个，混在一起会让人以为
     * 要先把两个底模都下完。
     */
    private fun showTtsModelPicker() {
        val voices = scanRvcVoices()

        if (voices.isEmpty()) {
            AlertDialog.Builder(this)
                .setTitle(R.string.tts_model_title)
                .setMessage("还没有可用音色。\n\n先去「翻唱」页上传 .pth 音色模型，这里就能选到了。\n不选也可以合成，会用默认音色。")
                .setPositiveButton(R.string.action_ok, null)
                .show()
            return
        }

        val items = ArrayList<String>()
        val actions = ArrayList<() -> Unit>()

        items += if (ttsRvcVoice == null) "● 默认音色（内置参考音频）" else "默认音色（内置参考音频）"
        actions += {
            ttsRvcVoice = null
            ttsRvcIndex = null
            ttsController.renderVoice(ttsVariant.name.lowercase() + "_default", "默认音色")
            ttsController.renderLinkedRvcModel(null)
            ttsController.setApplyRvc(false)
            toast("已切回默认音色")
        }

        voices.forEach { voice ->
            val mark = if (voice.name == ttsRvcVoice) "● " else ""
            val index = if (voice.index != null) " · 含 index" else ""
            items += "${mark}${voice.name}$index"
            actions += { pickTtsRvcVoice(voice) }
        }

        AlertDialog.Builder(this)
            .setTitle(R.string.tts_model_title)
            .setItems(items.toTypedArray()) { _, which -> actions[which].invoke() }
            .setNegativeButton(R.string.action_cancel, null)
            .show()
    }

    /**
     * 切换底模版本。
     *
     * 没下载过就先问要不要下（单版本约 2.2GB），不擅自开下载。
     */
    private fun selectTtsVersion(version: String) {
        val v = if (version.equals("v5", true)) GsvEngine.Variant.V5 else GsvEngine.Variant.V4
        ttsVariant = v
        val ready = GsvTts.isReady(this, v)
        if (ready) {
            ttsController.renderVoice(
                v.name.lowercase() + "_default",
                if (ttsRvcVoice != null) ttsRvcVoice!! else "默认音色"
            )
            renderTtsReadiness()
            return
        }
        confirmPrepareTts(v)
    }

    /** 一个 RVC 音色：pth 必需，index 可选。 */
    private data class RvcVoice(val name: String, val pth: File, val index: File?)

    /**
     * 扫 `modelsDir` 里的音色。
     *
     * 后端约定的文件名是 `<名字>.pth` 配同名 `<名字>.index`（也可能是
     * `<名字>_index.index`，两种都认）。
     */
    private fun scanRvcVoices(): List<RvcVoice> {
        val dir = EnvPaths.modelsDir(this)
        if (!dir.isDirectory) return emptyList()
        val files = dir.listFiles().orEmpty()
        val indexes = files.filter { it.isFile && it.name.endsWith(".index", true) }
            .associateBy { it.name.substringBeforeLast('.').removeSuffix("_index") }
        return files
            .filter { it.isFile && it.name.endsWith(".pth", true) }
            .map { pth ->
                val base = pth.name.substringBeforeLast('.')
                RvcVoice(base, pth, indexes[base])
            }
            .sortedBy { it.name.lowercase() }
    }

    /** 选中一个 RVC 音色：记住它，并把「应用到翻唱音色」自动打开。 */
    private fun pickTtsRvcVoice(voice: RvcVoice) {
        ttsRvcVoice = voice.name
        ttsRvcIndex = voice.index
        ttsController.renderLinkedRvcModel(voice.name)
        // 选了音色就说明要用，别再让用户单独去开开关
        ttsController.setApplyRvc(true)
        toast("音色：${voice.name}${if (voice.index != null) "（含 index）" else ""}")
    }

    /**
     * 已下载模型管理。
     *
     * 每个版本独立占约 2.2GB（sovits 1.53G + 共享 0.31G + vocoder 58M），
     * 两个版本都装就是 4.4GB。这里让用户看清占用并单独删掉不用的那个，
     * 而不是只能整个清空。
     */
    private fun showTtsModelManager() {
        val variants = GsvEngine.Variant.entries
        val labels = variants.map { v ->
            val bytes = GsvStore.variantBytes(this, v)
            if (bytes <= 0) "${v.label}（未下载）"
            else "${v.label}（占用 ${humanSize(bytes)}）"
        }.toTypedArray()

        AlertDialog.Builder(this)
            .setTitle("已下载的 TTS 模型")
            .setItems(labels) { _, which ->
                val v = variants[which]
                val bytes = GsvStore.variantBytes(this, v)
                if (bytes <= 0) {
                    toast("${v.label} 尚未下载")
                    return@setItems
                }
                AlertDialog.Builder(this)
                    .setTitle("删除 ${v.label}")
                    .setMessage("将释放 ${humanSize(bytes)}。下次使用需要重新下载。")
                    .setPositiveButton(R.string.action_delete) { _, _ ->
                        GsvStore.clearVariant(this, v)
                        // 引擎里可能还持有会话，必须重建
                        GsvTts.release()
                        toast("已删除 ${v.label}")
                        ttsController.renderVoice(
                            ttsVariant.name.lowercase() + "_default",
                            ttsVariant.label
                        )
                    }
                    .setNegativeButton(R.string.action_cancel, null)
                    .show()
            }
            .setNegativeButton(R.string.action_close, null)
            .show()
    }

    /** 资源没准备好时提示下载量并确认。 */
    private fun confirmPrepareTts(variant: GsvEngine.Variant) {
        val missing = GsvTts.missingBytes(this, variant)
        val size = if (missing > 1024L * 1024 * 1024) {
            "%.1f GB".format(missing / 1024.0 / 1024 / 1024)
        } else {
            "%.0f MB".format(missing / 1024.0 / 1024)
        }
        AlertDialog.Builder(this)
            .setTitle(getString(R.string.tts_download_title, variant.label))
            .setMessage(getString(R.string.tts_download_body, size))
            .setPositiveButton(R.string.tts_download_go) { _, _ -> prepareTts(variant) }
            .setNegativeButton(R.string.action_cancel, null)
            .show()
    }

    private fun prepareTts(variant: GsvEngine.Variant) {
        showLogConsoleSheet()
        GsvTts.prepare(this, variant, object : GsvTts.Listener {
            override fun onStage(stage: String, percent: Int, message: String) {
                if (percent >= 0) {
                    ttsController.renderProgress(true, percent, stage, message)
                } else {
                    ttsController.renderProgress(true, 0, stage, message)
                }
            }

            override fun onDone(output: GsvTts.Output) {
                ttsController.renderProgress(false, 100, "准备完成", "")
                toast(getString(R.string.tts_ready, variant.label))
            }

            override fun onError(message: String, detail: String?) {
                ttsController.renderProgress(false, 0, "", "")
                toast(message)
            }
        })
    }

    /**
     * TTS 页的「导入模型」。
     *
     * 和翻唱页的 `pickModel()` 分开：那条链路会走 `BackendClient.uploadModel`
     * 把文件 multipart 推给 proot 里的 Flask，要求后端已启动。TTS 是纯原生推理，
     * 不该被后端状态绑住 —— 直接把 .pth 落到 `modelsDir`，`scanRvcVoices()`
     * 下次扫盘就能看到，翻唱页也一并可见（两边共用同一个目录）。
     */
    private fun importTtsModel(file: File) {
        val dir = EnvPaths.modelsDir(this).apply { mkdirs() }
        val base = file.name.substringBeforeLast('.')
        val dest = File(dir, file.name)
        try {
            // 同名直接覆盖，避免出现 a(1).pth 这种扫不到 index 的名字
            if (dest.exists()) dest.delete()
            file.copyTo(dest, overwrite = true)
            file.delete()
        } catch (e: Exception) {
            RvcLog.e("ui: import tts model failed", e)
            file.delete()
            toast("导入失败：${e.message}")
            return
        }
        toast("已导入音色：$base")
        // 立刻选中刚导入的这个，省得再点一次
        scanRvcVoices().firstOrNull { it.name == base }?.let { pickTtsRvcVoice(it) }
    }

    private fun pickTtsModel() {
        val i = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(
                Intent.EXTRA_MIME_TYPES,
                arrayOf("application/octet-stream", "application/x-pytorch", "*/*")
            )
        }
        startActivityForResult(i, RC_PICK_TTS_MODEL)
    }

    private fun pickTtsRefAudio() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "audio/*"
        }
        startActivityForResult(intent, RC_PICK_TTS_REF)
    }

    private fun onTtsRefPicked(uri: Uri) {
        val name = displayName(uri) ?: "ref_${System.currentTimeMillis()}.wav"
        val dest = File(File(EnvPaths.uploadsDir(this), "tts-ref").apply { mkdirs() }, name)
        runCatching {
            contentResolver.openInputStream(uri)?.use { input ->
                dest.outputStream().use { input.copyTo(it, 64 * 1024) }
            }
        }.onFailure {
            toast("读取参考音频失败：${it.message}")
            return
        }
        ttsRefAudio = dest
        val (samples, sr) = runCatching { GsvWav.read(dest) }.getOrNull() ?: (FloatArray(0) to 0)
        val seconds = if (sr > 0) samples.size.toFloat() / sr else 0f
        val meta = if (seconds > 0) "%.1f 秒".format(seconds) else null
        ttsController.renderRefAudio(dest.absolutePath, name, meta)

        if (seconds in 0.1f..0.1f) return
        if (seconds < 2.5f || seconds > 11f) {
            toast("参考音频建议 3~10 秒，当前 ${"%.1f".format(seconds)} 秒")
        }
        askTtsRefText()
    }

    /** 参考音频必须配文本，否则 GPT 拿不到音素对齐。 */
    private fun askTtsRefText() {
        val input = EditText(this).apply {
            hint = getString(R.string.tts_ref_text_hint)
            setText(ttsRefText)
            setPadding(48, 32, 48, 32)
        }
        AlertDialog.Builder(this)
            .setTitle(R.string.tts_ref_text_title)
            .setMessage(R.string.tts_ref_text_body)
            .setView(input)
            .setPositiveButton(R.string.action_ok) { _, _ ->
                ttsRefText = input.text.toString().trim()
            }
            .setNegativeButton(R.string.action_cancel, null)
            .show()
    }

    private fun toggleTtsRefPlay() {
        val f = ttsRefAudio ?: return
        AudioPlayer.toggle(f) { playing, error ->
            if (error != null) toast("播放失败：$error")
            ttsController.renderRefAudio(f.absolutePath, f.name, null, playing)
        }
    }

    private fun startTtsSynthesis(request: TtsRequestUi) {
        // 参考音频是可选的：没选就用内置默认音色，只在选了音频但没填文本时才追问
        val ref = ttsRefAudio
        if (ref != null && ttsRefText.isBlank()) {
            askTtsRefText()
            return
        }

        AudioPlayer.stop()
        ttsController.renderSynthesizing(true)
        ttsController.renderResult(false)

        GsvTts.synthesize(
            context = this,
            text = request.text,
            variant = ttsVariant,
            refAudio = ref,
            refText = ttsRefText,
            speed = request.rate.toDouble(),
            steps = request.sampleSteps,
            backend = ttsBackend,
            cacheDit = request.cacheDit,
            listener = object : GsvTts.Listener {
                override fun onStage(stage: String, percent: Int, message: String) {
                    ttsController.renderProgress(true, percent.coerceIn(0, 100), stage, message)
                }

                override fun onDone(output: GsvTts.Output) {
                    ttsResult = output.file
                    ttsController.renderSynthesizing(false)
                    ttsController.renderProgress(false, 100, "完成", "")
                    ttsController.renderResult(
                        visible = true,
                        title = getString(
                            R.string.tts_result_title,
                            "%.1f".format(output.seconds),
                            output.elapsedMs / 1000
                        ),
                    )
                }

                override fun onError(message: String, detail: String?) {
                    ttsController.renderSynthesizing(false)
                    ttsController.renderProgress(false, 0, "", "")
                    toast(message)
                }
            },
        )
    }

    private fun toggleTtsPlay() {
        val f = ttsResult ?: return
        AudioPlayer.toggle(f) { playing, error ->
            if (error != null) toast("播放失败：$error")
            ttsController.renderResult(true, playing = playing)
        }
    }

    private fun exportTtsResult() {
        val f = ttsResult
        if (f == null || !f.isFile) {
            toast(getString(R.string.tts_no_result))
            return
        }
        shareFile(f, "audio/wav", getString(R.string.tts_export_title))
    }

    /** 把 TTS 结果送到翻唱页当输入音频。 */
    private fun sendTtsToCover() {
        val f = ttsResult
        if (f == null || !f.isFile) {
            toast(getString(R.string.tts_no_result))
            return
        }
        val dest = File(EnvPaths.uploadsDir(this), f.name)
        runCatching { f.copyTo(dest, overwrite = true) }
            .onFailure {
                toast("复制失败：${it.message}")
                return
            }
        selectedAudio = dest
        coverController.renderSelectedAudio(dest.name, humanSize(dest.length()))
        selectTab(MainTab.COVER)
        toast(getString(R.string.tts_sent_to_cover))
    }

    // ==================== 存储权限 ====================

    /** 导出成品到 /sdcard/RVC/ 需要传统存储权限（targetSdk=28 走运行时授权）。 */
    fun requestLegacyStorageIfNeeded() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
            val need = ContextCompat.checkSelfPermission(
                this, Manifest.permission.WRITE_EXTERNAL_STORAGE
            ) != PackageManager.PERMISSION_GRANTED
            if (need) requestPermissions(
                arrayOf(
                    Manifest.permission.READ_EXTERNAL_STORAGE,
                    Manifest.permission.WRITE_EXTERNAL_STORAGE
                ), RC_PERM
            )
        }
    }

    // ==================== 工具 ====================

    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun humanSize(bytes: Long): String = when {
        bytes >= 1 shl 30 -> String.format(Locale.US, "%.2f GB", bytes / 1073741824.0)
        bytes >= 1 shl 20 -> String.format(Locale.US, "%.1f MB", bytes / 1048576.0)
        bytes >= 1 shl 10 -> String.format(Locale.US, "%.0f KB", bytes / 1024.0)
        else -> "$bytes B"
    }

    private companion object {
        const val RC_PICK_MODEL = 1001
        const val RC_PICK_AUDIO = 1002
        const val RC_PERM = 1003
        const val RC_PICK_INDEX = 1004
        const val RC_PICK_TTS_REF = 1005
        const val RC_PICK_TTS_MODEL = 1006
    }
}
