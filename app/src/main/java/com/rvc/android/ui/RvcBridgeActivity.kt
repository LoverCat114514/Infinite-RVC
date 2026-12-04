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
import android.widget.TextView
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
 *   - 翻唱页改参数 → 设置页的存储统计不受影响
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
    // 秒表独立于轮询。轮询是 1500ms 一次，用它的时间差显示秒数会出现
    // 「有时两秒一跳」——1.5s 间隔向下取整，奇数轮少走一秒、偶数轮补回来。
    private var elapsedTick: Runnable? = null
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
        // BottomSheetDialog 持有 Activity 的 Context，不 dismiss 会随 Activity 一起泄漏
        historySheet?.dismiss()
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
        override fun onExportSynthOnnx() = startExportSynthOnnx()
        override fun onDeleteSynthOnnx() = confirmDeleteSynthOnnx()
        override fun onFixDependency() = handleFixDependency()
        override fun onSelectAudio() = pickAudio()
        override fun onToggleAudioPlay() = toggleAudioPreview()
        override fun onSeekAudio(positionMs: Int) {
            val f = selectedAudio ?: return
            // 正在播就继续播，没播就只定位不出声 —— 拖动不该自动开始放音
            val keepPlaying = AudioPlayer.isPlaying(f)
            AudioPlayer.seekTo(f, positionMs, { playing, error, pos, dur ->
                coverController.renderSelectedAudio(f.name, humanSize(f.length()), playing)
                coverController.renderAudioProgress(pos, dur)
                if (error != null) toast(error)
            }, autoPlay = keepPlaying)
        }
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
        override fun onSeekResult(positionMs: Int) {
            val f = resultFile ?: return
            val keepPlaying = AudioPlayer.isPlaying(f)
            AudioPlayer.seekTo(f, positionMs, { playing, error, pos, dur ->
                renderResultPlaying(playing)
                coverController.renderResultProgress(pos, dur)
                if (error != null) toast(error)
            }, autoPlay = keepPlaying)
        }
        override fun onDownloadResult(outputFilename: String) = exportResult()
        override fun onConvertAgain() = resetForAnotherRun()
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

        override fun onOpenStorageDetail() = openStorageDetail()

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
                    refreshSynthOnnxState(null)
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
        refreshSynthOnnxState(name)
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

    // ---------------- Synthesizer ONNX ----------------
    //
    // 后端 load_model 发现同名 .onnx 就自动走 ORT，这里只负责导出与删除。
    // 实测（SM8750，3800 帧）PyTorch 49.67s → ORT CPU EP 27.65s，约 1.80x；
    // v2 40k 的 .onnx 约 105MB。导出要同时驻留权重 + net_g + protobuf，
    // 所以后端会拒绝「有任务在跑时导出」，这里也在客户端先拦一道。

    private var synthOnnxPoll: Runnable? = null
    private var synthOnnxGeneration = 0

    private fun refreshSynthOnnxState(name: String?) {
        val generation = ++synthOnnxGeneration
        synthOnnxPoll?.let { ui.removeCallbacks(it) }
        synthOnnxPoll = null
        if (name == null) {
            coverController.renderSynthOnnx(SynthOnnxUi(state = "none"))
            return
        }
        // 先占位，避免网络返回前那一瞬间行内文案是空的、按钮却可点
        coverController.renderSynthOnnx(
            SynthOnnxUi(
                state = "loading",
                label = "正在查询 ONNX 状态…",
                buttonText = "导出加速",
                buttonEnabled = false,
            )
        )
        Thread {
            val st = try {
                BackendClient.modelOnnxStatus(name)
            } catch (_: Exception) {
                null
            }
            ui.post {
                if (generation != synthOnnxGeneration || isDestroyed) return@post
                if (st == null) {
                    coverController.renderSynthOnnx(
                        SynthOnnxUi(
                            state = "none",
                            label = "暂时查不到 ONNX 状态（后端可能正在启动）",
                            buttonText = "导出加速",
                        )
                    )
                    return@post
                }
                renderSynthOnnxStatus(st)
                if (st.state == "exporting") scheduleSynthOnnxPoll(name, generation)
            }
        }.start()
    }

    private fun renderSynthOnnxStatus(st: BackendClient.OnnxStatus) {
        when (st.state) {
            "ready" -> coverController.renderSynthOnnx(
                SynthOnnxUi(
                    state = "ready",
                    label = "已导出 ${humanSize(st.sizeBytes)}，转换走 ONNX（约快 1.8 倍）",
                    buttonText = "删除",
                    sizeBytes = st.sizeBytes,
                )
            )
            // 旧版（v0.0.19 及更早）导出的图内是 float32 相位累加或有随机节点，
            // 会出电音且每次结果都不同。按钮给「重新导出」，后端已允许直接覆盖，
            // 不用先删。
            "legacy" -> coverController.renderSynthOnnx(
                SynthOnnxUi(
                    state = "none",
                    label = "当前 ONNX 是旧版导出的（float32 相位累加），会出电音，点「重新导出」覆盖它",
                    buttonText = "重新导出",
                    sizeBytes = st.sizeBytes,
                )
            )
            "exporting" -> coverController.renderSynthOnnx(
                SynthOnnxUi(
                    state = "exporting",
                    label = st.message.ifEmpty { "正在导出…" },
                    buttonText = "导出中",
                    buttonEnabled = false,
                    progress = st.progress,
                )
            )
            "failed" -> coverController.renderSynthOnnx(
                SynthOnnxUi(
                    state = "failed",
                    label = "上次导出失败",
                    buttonText = "重试",
                    error = st.error.ifEmpty { null },
                )
            )
            else -> coverController.renderSynthOnnx(
                SynthOnnxUi(
                    state = "none",
                    label = "未导出（导出后转换约快 1.8 倍，占约 105MB）",
                    buttonText = "导出加速",
                )
            )
        }
    }

    private fun scheduleSynthOnnxPoll(name: String, generation: Int) {
        val r = object : Runnable {
            override fun run() {
                if (generation != synthOnnxGeneration || isDestroyed) return
                Thread {
                    val st = try {
                        BackendClient.modelOnnxStatus(name)
                    } catch (_: Exception) {
                        null
                    }
                    ui.post {
                        if (generation != synthOnnxGeneration || isDestroyed) return@post
                        if (st == null) {
                            // 轮询期间后端可能正好在重启，不判失败，下一轮再问
                            ui.postDelayed(this, 3000)
                            return@post
                        }
                        renderSynthOnnxStatus(st)
                        if (st.state == "exporting") {
                            ui.postDelayed(this, 1500)
                        } else {
                            synthOnnxPoll = null
                            if (st.state == "ready") toast("ONNX 导出完成，下次转换自动生效")
                        }
                    }
                }.start()
            }
        }
        synthOnnxPoll = r
        ui.postDelayed(r, 1500)
    }

    private fun startExportSynthOnnx() {
        val name = currentModelName ?: run {
            toast("请先选择一个模型")
            return
        }
        if (progressState.running) {
            toast("正在转换，导出与转换不能同时进行")
            return
        }
        coverController.renderSynthOnnx(
            SynthOnnxUi(
                state = "exporting",
                label = "正在启动导出…",
                buttonText = "导出中",
                buttonEnabled = false,
            )
        )
        Thread {
            val err = try {
                BackendClient.exportModelOnnx(name); null
            } catch (e: Exception) {
                e.message
            }
            ui.post {
                if (err != null) toast("导出失败：$err")
                refreshSynthOnnxState(name)
            }
        }.start()
    }

    private fun confirmDeleteSynthOnnx() {
        val name = currentModelName ?: return
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle("删除 ONNX")
            .setMessage(
                "删除「$name」的 Synthesizer ONNX？\n\n" +
                    "转换会退回 PyTorch，速度回到原来的水平。.pth 模型本身不受影响。"
            )
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.action_delete) { _, _ ->
                Thread {
                    val err = try {
                        BackendClient.deleteModelOnnx(name); null
                    } catch (e: Exception) {
                        e.message
                    }
                    ui.post {
                        if (err == null) toast("已删除 ONNX") else toast("删除失败：$err")
                        refreshSynthOnnxState(name)
                    }
                }.start()
            }
            .show()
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
        AudioPlayer.toggle(f) { playing, error, pos, dur ->
            coverController.renderSelectedAudio(f.name, humanSize(f.length()), playing)
            coverController.renderAudioProgress(pos, dur)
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

            RC_PICK_AUDIO -> {
                val name = displayName(uri) ?: "audio.wav"
                val dest = copyToUploads(uri, name)
                if (dest != null) {
                    selectedAudio = dest
                    coverController.renderSelectedAudio(dest.name, humanSize(dest.length()), false)
                    // 导入后立刻量时长：SeekBar 的 max 为 0 时滑块不可拖，
                    // 而 max 只有在播放器准备完成时才会被设上。用户导入后
                    // 直接拖，就会遇到"拖不动"。
                    val dur = AudioPlayer.probeDuration(dest)
                    coverController.renderAudioProgress(0, dur)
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
        startElapsedTicker()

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
        // 连续拿不到状态就放弃：后端整个进程死掉时 HTTP 会一直连不上，
        // 只靠 404 判断不够。60 次 × 3 秒 ≈ 3 分钟，足够覆盖后端重启。
        var retries = 0
        val r = object : Runnable {
            override fun run() {
                Thread {
                    val poll = try {
                        BackendClient.pollTaskOnce(taskId)
                    } catch (_: Exception) {
                        BackendClient.Poll.Retry
                    }
                    ui.post {
                        if (poll is BackendClient.Poll.Gone) {
                            // 后端重启过，内存里的任务表已经没了。
                            // 继续重试毫无意义，直接告诉用户发生了什么。
                            val lost = BackendClient.TaskStatus(
                                id = taskId,
                                status = "failed",
                                stage = "后端中断",
                                progress = progressState.progress,
                                message = "",
                                error = poll.message.ifEmpty { "后端已重启，任务丢失" } +
                                    "（转换期间后端进程被系统结束，通常是内存不足）",
                                outputFile = null,
                                downloadUrl = null,
                            )
                            lastFailedTask = lost
                            progressState = ConvertProgressUi(
                                running = false,
                                progress = progressState.progress,
                                stage = "后端中断",
                                message = "",
                                error = lost.error,
                            )
                            coverController.renderConvertProgress(progressState)
                            stopTaskPoll()
                            return@post
                        }
                        val st = (poll as? BackendClient.Poll.Ok)?.status
                        if (st == null) {
                            retries++
                            if (retries > MAX_POLL_RETRIES) {
                                val lost = BackendClient.TaskStatus(
                                    id = taskId,
                                    status = "failed",
                                    stage = "后端中断",
                                    progress = progressState.progress,
                                    message = "",
                                    error = "后端连续 ${MAX_POLL_RETRIES} 次无响应，任务已丢失" +
                                        "（后端进程可能已被系统结束，通常是内存不足）",
                                    outputFile = null,
                                    downloadUrl = null,
                                )
                                lastFailedTask = lost
                                progressState = ConvertProgressUi(
                                    running = false,
                                    progress = progressState.progress,
                                    stage = "后端中断",
                                    message = "",
                                    error = lost.error,
                                )
                                coverController.renderConvertProgress(progressState)
                                stopTaskPoll()
                                return@post
                            }
                            progressState = progressState.copy(
                                message = "查询任务失败，重试中…（$retries/$MAX_POLL_RETRIES）"
                            )
                            coverController.renderConvertProgress(progressState)
                            ui.postDelayed(this, 3000)
                            return@post
                        }
                        retries = 0
                        val elapsed = elapsedSec()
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
                                    },
                                    elapsedSec = elapsed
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
        stopElapsedTicker()
    }

    /**
     * 独立秒表。
     *
     * 之前秒数是在轮询回调里算的：轮询 1500ms 一次，`/1000` 向下取整，
     * 于是 t=1.5s 显示 1、t=3.0s 显示 3 —— 看起来就是「有时两秒一跳」。
     * 现在秒表自己每秒走一次，轮询只管拿后端进度。
     */
    private fun elapsedSec(): Long =
        ((System.currentTimeMillis() - convertStartedAt) / 1000L).coerceAtLeast(0L)

    private fun startElapsedTicker() {
        stopElapsedTicker()
        val r = object : Runnable {
            override fun run() {
                if (!progressState.running) return
                val sec = (System.currentTimeMillis() - convertStartedAt) / 1000L
                progressState = progressState.copy(elapsedSec = sec)
                coverController.renderConvertProgress(progressState)
                ui.postDelayed(this, 1000)
            }
        }
        elapsedTick = r
        ui.postDelayed(r, 1000)
    }

    private fun stopElapsedTicker() {
        elapsedTick?.let { ui.removeCallbacks(it) }
        elapsedTick = null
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
            coverController.renderResultProgress(0, AudioPlayer.probeDuration(dest))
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
                    coverController.renderResultProgress(0, AudioPlayer.probeDuration(dest))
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
        AudioPlayer.toggle(f) { playing, error, pos, dur ->
            renderResultPlaying(playing)
            coverController.renderResultProgress(pos, dur)
            if (error != null) toast(error)
        }
    }

    /** 只刷新成品卡的播放按钮图标，不重建整张卡（重建会把进度条清零）。 */
    private fun renderResultPlaying(playing: Boolean) {
        val f = resultFile ?: return
        coverController.renderResult(
            ConvertResultUi(
                outputFilename = f.name,
                statusText = progressState.stage,
                elapsedText = "",
                downloadUrl = ""
            ),
            playing
        )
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
        // 进度条：先按当前快照垫一版，再靠 onProgress 持续刷新。
        // 安装已经开始才进这个抽屉，所以快照通常不是空。
        val progressBox = view.findViewById<View>(R.id.rvc_sheet_progress_box)
        val progressBar = view.findViewById<com.google.android.material.progressindicator.LinearProgressIndicator>(
            R.id.rvc_sheet_progress_bar
        )
        val progressPct = view.findViewById<TextView>(R.id.rvc_sheet_progress_pct)
        val progressDetail = view.findViewById<TextView>(R.id.rvc_sheet_progress_detail)
        val progressListener = object : OptionalPkg.Listener {
            override fun onProgress(percent: Int, detail: String) {
                view.post {
                    if (!sheet.isShowing) return@post
                    progressBox.visibility = View.VISIBLE
                    progressDetail.text = detail
                    if (percent < 0) {
                        // 总量未知：用不确定态的滚动条，别画一个假的百分比
                        progressBar.isIndeterminate = true
                        progressPct.text = ""
                    } else {
                        progressBar.isIndeterminate = false
                        progressBar.setProgressCompat(percent, true)
                        progressPct.text = "$percent%"
                    }
                }
            }
        }
        OptionalPkg.progressSnapshot()?.let { (pct, detail) ->
            progressListener.onProgress(pct, detail)
        }
        OptionalPkg.addObserver(progressListener)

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
        sheet.setOnDismissListener {
            console.detach()
            OptionalPkg.removeObserver(progressListener)
        }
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
        val snapshot = OptionalPkg.progressSnapshot()
        // 先用已知状态垫一版，避免设置页出现空白闪烁
        val quick = OptionalPkg.ALL.map { pkg ->
            OptionalPkgUi(
                id = pkg.id, title = pkg.title, sizeLabel = pkg.sizeLabel,
                description = pkg.why, installed = false,
                downloading = runningId == pkg.id,
                progress = if (runningId == pkg.id) snapshot?.first?.coerceAtLeast(0) ?: 0 else 0,
                progressUnknown = runningId == pkg.id && (snapshot?.first ?: 0) < 0,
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
                    progress = if (OptionalPkg.runningId() == pkg.id) {
                        OptionalPkg.progressSnapshot()?.first?.coerceAtLeast(0) ?: 0
                    } else {
                        0
                    },
                    progressUnknown = OptionalPkg.runningId() == pkg.id &&
                        (OptionalPkg.progressSnapshot()?.first ?: 0) < 0,
                )
            }
            runOnUiThread {
                if (generation != optionalListGeneration || isDestroyed) return@runOnUiThread
                settingsController.renderOptionalPackages(resolved)
            }
        }

        // 有任务在跑就自己续一拍：设置页那行百分比要跟手，光靠事件驱动
        // 只在开始/结束各刷一次，中间几百秒都是 0%。
        if (OptionalPkg.isAnyRunning()) {
            settingsHandler.removeCallbacks(optionalProgressTick)
            settingsHandler.postDelayed(optionalProgressTick, 600)
        }
    }

    private val settingsHandler = android.os.Handler(android.os.Looper.getMainLooper())

    private val optionalProgressTick = object : Runnable {
        override fun run() {
            if (isDestroyed || isFinishing) return
            val runningId = OptionalPkg.runningId() ?: return
            val snapshot = OptionalPkg.progressSnapshot()
            // 只更新那一行的按钮与进度条，不整表重建 —— 重建会闪，还会
            // 把用户正在看的滚动位置弹回去。
            settingsController.updateOptionalProgress(
                runningId,
                snapshot?.first ?: 0,
                (snapshot?.first ?: 0) < 0,
            )
            settingsHandler.postDelayed(this, 600)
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

    private var storageSheet: StorageSheetController? = null
    private val storageExecutor = java.util.concurrent.Executors.newSingleThreadExecutor()

    /**
     * 存储明细面板。
     *
     * 扫描要遍历几万个文件 stat 一遍（rootfs 解包后就有两万多个），
     * 必须后台线程。面板打开时先给一版空的，扫完再填。
     */
    private fun openStorageDetail() {
        if (storageSheet != null) return
        val sheet = StorageSheetController(this, object : StorageSheetController.Callbacks {
            override fun onRefreshStorage() = scanStorage()

            override fun onDeleteStorageEntry(entry: com.rvc.android.env.StorageAudit.Entry) {
                confirmDeleteStorageEntry(entry)
            }

            override fun onClearAllCache() = confirmClearAllCache()

            override fun onStorageChanged() {
                scanStorage()
                refreshStorage()
            }

            override fun onClosed() {
                storageSheet = null
            }
        })
        storageSheet = sheet
        sheet.show()
    }

    private fun scanStorage() {
        val sheet = storageSheet ?: return
        storageExecutor.execute {
            val entries = runCatching {
                com.rvc.android.env.StorageAudit.scan(this)
            }.getOrElse {
                RvcLog.e("storage: 扫描失败", it)
                emptyList()
            }
            runOnUiThread {
                if (isDestroyed || storageSheet !== sheet) return@runOnUiThread
                sheet.update(entries)
            }
        }
    }

    /**
     * 删除单个条目。
     *
     * 分三档文案：缓存直接删、运行环境要警告（删完得重新初始化几十分钟）、
     * 用户数据（模型/成品）根本不给删 —— 那是他们自己存的东西，误删没法恢复，
     * 要删请走系统文件管理器，那里有回收站。
     */
    private fun confirmDeleteStorageEntry(entry: com.rvc.android.env.StorageAudit.Entry) {
        val size = StorageSheetController.formatBytes(entry.bytes)
        val (title, body, positive) = when (entry.mode) {
            com.rvc.android.env.StorageAudit.Mode.CACHE ->
                Triple(
                    "清理「${entry.label}」？",
                    "将释放 $size。\n\n${entry.detail}。删掉后需要时会重新下载或重建。",
                    "清理",
                )
            com.rvc.android.env.StorageAudit.Mode.RUNTIME ->
                Triple(
                    "重置「${entry.label}」？",
                    "将释放 $size。\n\n${entry.detail}。\n\n" +
                        "这是运行环境的一部分，删掉后下次使用需要重新初始化（约 10-30 分钟，视网络而定）。",
                    "重置",
                )
            com.rvc.android.env.StorageAudit.Mode.USER_DATA ->
                Triple(
                    "「${entry.label}」是你的数据",
                    "占用 $size。\n\n${entry.detail}。\n\n" +
                        "这里不提供删除 —— 误删无法恢复。要清理请用系统文件管理器打开 App 私有目录，或先导出。",
                    "知道了",
                )
        }
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(title)
            .setMessage(body)
            .setPositiveButton(positive) { _, _ ->
                if (entry.mode == com.rvc.android.env.StorageAudit.Mode.USER_DATA) return@setPositiveButton
                // ONNX 走后台接口删：后端会顺手把已加载的 session 卸掉。
                // 直接删文件的话，文件没了但内存里还留着那份 105MB 的图，
                // 下次转换照样用它 —— 占了内存又看不出所以然。
                val onnxName = com.rvc.android.env.StorageAudit.onnxModelName(entry)
                storageExecutor.execute {
                    var freed = 0L
                    var viaBackend = false
                    var toastMsg: String? = null
                    if (onnxName != null) {
                        runCatching { BackendClient.deleteModelOnnx(onnxName) }
                            .onSuccess {
                                freed = it
                                viaBackend = true
                            }
                            .onFailure { exc ->
                                val msg = exc.message.orEmpty()
                                if ("正在导出" in msg || "exporting" in msg) {
                                    // 导出进行中，不能删：临时文件还在写，删了目标会被重新覆盖
                                    toastMsg = "该模型正在导出 ONNX，请稍后再试"
                                } else {
                                    RvcLog.w("storage: 后端删除 ONNX 失败，改为直接删文件：${exc.message}")
                                    freed = com.rvc.android.env.StorageAudit.delete(entry)
                                    viaBackend = true
                                }
                            }
                    }
                    // 目录条目（env / app / cache …）与 ONNX 之外的普通文件都走这里。
                    // 不能加 isFile 判断：目录会被整个跳过，用户点了「清理」什么也没发生。
                    // toastMsg != null 表示后端拒绝（正在导出），这时绝不能退回直接删文件：
                    // 临时文件还在写，删掉目标后导出完成时会把 .onnx 重新落位。
                    if (!viaBackend && toastMsg == null) {
                        freed = com.rvc.android.env.StorageAudit.delete(entry)
                    }
                    runOnUiThread {
                        if (toastMsg != null) {
                            toast(toastMsg)
                        } else {
                            toast("已释放 ${StorageSheetController.formatBytes(freed)}")
                        }
                        if (onnxName != null && toastMsg == null) {
                            // 模型卡上的「已导出 / 导出加速」状态要跟着变
                            refreshSynthOnnxState(currentModelName)
                            refreshModels(currentModelName)
                        }
                        storageSheet?.let { scanStorage() }
                        refreshStorage()
                    }
                }
            }
            .setNegativeButton(R.string.action_cancel, null)
            .show()
    }

    /** 清掉所有 CACHE 条目，保留运行环境与用户数据。 */
    private fun confirmClearAllCache() {
        storageExecutor.execute {
            val entries = runCatching {
                com.rvc.android.env.StorageAudit.scan(this)
            }.getOrElse { emptyList() }
            val bytes = com.rvc.android.env.StorageAudit.reclaimable(entries)
            runOnUiThread {
                androidx.appcompat.app.AlertDialog.Builder(this)
                    .setTitle("清理全部缓存？")
                    .setMessage(
                        "将释放 ${StorageSheetController.formatBytes(bytes)}。\n\n" +
                            "只删缓存与可重建内容（上传缓存、下载中转、可选组件解压产物等）。" +
                            "你的声音模型和成品输出不会动。"
                    )
                    .setPositiveButton(R.string.action_clear) { _, _ ->
                        storageExecutor.execute {
                            var freed = 0L
                            var onnxTouched = false
                            // ONNX 条目要先走后端接口：文件删了但后端内存里还挂着那份
                            // 105MB 的图，下次转换照样用它。其余条目直接删文件即可。
                            entries.filter { it.mode == com.rvc.android.env.StorageAudit.Mode.CACHE }
                                .forEach { entry ->
                                    val onnxName =
                                        com.rvc.android.env.StorageAudit.onnxModelName(entry)
                                    if (onnxName != null) {
                                        val ok = runCatching {
                                            BackendClient.deleteModelOnnx(onnxName)
                                        }.onFailure {
                                            RvcLog.w("storage: 批量清理时后端删 ONNX 失败：${it.message}")
                                        }.isSuccess
                                        if (ok) {
                                            freed += entry.bytes
                                            onnxTouched = true
                                        }
                                        // 后端拒绝（正在导出）就整条跳过，绝不退回直接删文件
                                    } else {
                                        freed += com.rvc.android.env.StorageAudit.delete(entry)
                                    }
                                }
                            val touched = onnxTouched
                            runOnUiThread {
                                toast("已释放 ${StorageSheetController.formatBytes(freed)}")
                                if (touched) {
                                    refreshSynthOnnxState(currentModelName)
                                    refreshModels(currentModelName)
                                }
                                scanStorage()
                                refreshStorage()
                            }
                        }
                    }
                    .setNegativeButton(R.string.action_cancel, null)
                    .show()
            }
        }
    }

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
        AudioPlayer.toggle(file) { playing, error, _, _ ->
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

        /** 轮询连续失败上限：3 秒一次，约 3 分钟。后端重启通常 10~30 秒内完成。 */
        const val MAX_POLL_RETRIES = 60
    }
}
