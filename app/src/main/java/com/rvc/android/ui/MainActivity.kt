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
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.Spinner
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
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
import com.rvc.android.ui.widget.ParamSlider
import java.io.File

/**
 * 主界面。
 *
 * 结构：
 *   顶栏（标题 + 状态胶囊）
 *   ├─ 安装页 InstallPanel      环境未就绪时显示，含独立的日志控制台
 *   └─ 工作台 Workbench         环境就绪后显示，功能对齐原 Web 版 index.html
 *
 * 与原 Web 版的功能对应：
 *   模型下拉 + 刷新 + 模型信息           → modelSpinner / btnRefreshModels / modelInfoBox
 *   上传模型（拖拽区 → 文件选择）        → btnUploadModel
 *   音频选择 + 试听 + 移除               → btnSelectAudio / audioBox / btnAudioPlay / btnAudioRemove
 *   六项参数（滑条 + 下拉）              → ParamSlider × 5 + methodSpinner
 *   开始翻唱 + 进度                      → btnConvert / convertProgress / convertMessage
 *   结果试听 + 下载 + 再次转换           → btnResultPlay / btnDownload / btnConvertAgain
 */
class MainActivity : AppCompatActivity() {

    private val ui = Handler(Looper.getMainLooper())

    // 顶栏
    private lateinit var statusPill: TextView

    // 面板
    private lateinit var installPanel: InstallPanel
    private lateinit var installRoot: View
    private lateinit var workbenchRoot: View

    // 模型
    private lateinit var modelSpinner: Spinner
    private lateinit var modelAdapter: ArrayAdapter<String>
    private lateinit var modelEmpty: TextView
    private lateinit var modelInfoBox: View
    private lateinit var modelVersion: TextView
    private lateinit var modelRate: TextView
    private lateinit var modelSpeakers: TextView
    private lateinit var modelF0: TextView

    // 音频
    private lateinit var audioEmpty: TextView
    private lateinit var audioBox: View
    private lateinit var audioName: TextView
    private lateinit var audioSize: TextView
    private lateinit var btnAudioPlay: TextView

    // 参数
    private lateinit var paramKey: ParamSlider
    private lateinit var paramIndex: ParamSlider
    private lateinit var paramFilter: ParamSlider
    private lateinit var paramRms: ParamSlider
    private lateinit var paramProtect: ParamSlider
    private lateinit var methodSpinner: Spinner

    // 转换
    private lateinit var btnConvert: android.widget.Button
    private lateinit var convertProgress: android.widget.ProgressBar
    private lateinit var convertMessage: TextView
    private lateinit var resultCard: View
    private lateinit var resultStatus: TextView
    private lateinit var resultElapsed: TextView
    private lateinit var btnResultPlay: android.widget.Button
    private lateinit var btnDownload: android.widget.Button

    // 依赖缺失横幅
    private lateinit var dependencyBanner: View
    private lateinit var dependencyText: TextView
    private lateinit var btnFixDependency: Button

    // 公告折叠
    private lateinit var noticeHeader: View
    private lateinit var noticeArrow: android.widget.ImageView
    private lateinit var noticeBody: TextView

    // 模型删除 / 索引
    private lateinit var btnDeleteModel: View
    private lateinit var modelIndexState: TextView

    // 参数记忆
    private var paramsLoaded = false
    private val paramSaver = Runnable { persistParams() }

    // 可选组件（praat-parselmouth / RMVPE 音高模型）
    private lateinit var pmHintBox: View
    private lateinit var pmHintText: TextView
    private lateinit var pmHintButton: TextView
    private val pmCheckExecutor = java.util.concurrent.Executors.newSingleThreadExecutor()
    /** 当前方法对应的可选组件；不需要时是 null。 */
    @Volatile private var optionalPkg: OptionalPkg.Pkg? = null
    /** 上一个已确认安装完成的组件 id，避免每次切方法都起一次 proot 探测。 */
    @Volatile private var optionalInstalledId: String? = null
    private var pmCheckGeneration = 0

    // ONNX 加速（HuBERT 特征提取的 ONNX Runtime 版本）
    private lateinit var onnxRow: View
    private lateinit var onnxState: TextView
    private lateinit var btnInstallOnnx: TextView
    /** 当前模型版本对应的 ONNX 包（v1→layer9 / v2→layer12）。 */
    private var onnxPkg: OptionalPkg.Pkg? = null

    // 状态
    private val models = mutableListOf<String>()
    private var selectedAudio: File? = null
    private var modelRefreshGeneration = 0
    private var modelInfoGeneration = 0
    private var currentTaskId: String? = null
    private var resultFile: File? = null
    private var convertStartedAt = 0L

    private var serverPoll: Runnable? = null
    private var taskPoll: Runnable? = null

    // 诊断报告
    private lateinit var btnReport: TextView
    /** 最后一次失败的任务，导出报告时带上。成功时清空。 */
    private var lastFailedTask: BackendClient.TaskStatus? = null

    // 更新
    private lateinit var updateDot: TextView
    /** 启动时静默检查发现的新版本，点图标时直接展示，不用再查一次。 */
    @Volatile private var pendingUpdate: UpdateChecker.Release? = null
    private var updateCheckRunning = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        wireEvents()
        requestLegacyStorageIfNeeded()
        route()
    }

    // ==================== 初始化 ====================

    private fun bindViews() {
        statusPill = findViewById(R.id.statusPill)
        updateDot = findViewById(R.id.updateDot)

        installRoot = findViewById(R.id.installPanel)
        workbenchRoot = findViewById(R.id.workbenchPanel)
        installPanel = InstallPanel(this, installRoot)

        modelSpinner = findViewById(R.id.modelSpinner)
        modelEmpty = findViewById(R.id.modelEmpty)
        modelInfoBox = findViewById(R.id.modelInfoBox)
        modelVersion = findViewById(R.id.modelVersion)
        modelRate = findViewById(R.id.modelRate)
        modelSpeakers = findViewById(R.id.modelSpeakers)
        modelF0 = findViewById(R.id.modelF0)

        audioEmpty = findViewById(R.id.audioEmpty)
        audioBox = findViewById(R.id.audioBox)
        audioName = findViewById(R.id.audioName)
        audioSize = findViewById(R.id.audioSize)
        btnAudioPlay = findViewById(R.id.btnAudioPlay)

        paramKey = findViewById(R.id.paramKey)
        paramIndex = findViewById(R.id.paramIndex)
        paramFilter = findViewById(R.id.paramFilter)
        paramRms = findViewById(R.id.paramRms)
        paramProtect = findViewById(R.id.paramProtect)
        methodSpinner = findViewById(R.id.methodSpinner)
        pmHintBox = findViewById(R.id.pmHintBox)
        pmHintText = findViewById(R.id.pmHintText)
        pmHintButton = findViewById(R.id.btnInstallPm)
        dependencyBanner = findViewById(R.id.dependencyBanner)
        dependencyText = findViewById(R.id.dependencyText)
        btnFixDependency = findViewById(R.id.btnFixDependency)
        noticeHeader = findViewById(R.id.noticeHeader)
        noticeArrow = findViewById(R.id.noticeArrow)
        noticeBody = findViewById(R.id.noticeBody)
        btnDeleteModel = findViewById(R.id.btnDeleteModel)
        modelIndexState = findViewById(R.id.modelIndexState)
        onnxRow = findViewById(R.id.onnxRow)
        onnxState = findViewById(R.id.onnxState)
        btnInstallOnnx = findViewById(R.id.btnInstallOnnx)

        btnConvert = findViewById(R.id.btnConvert)
        convertProgress = findViewById(R.id.convertProgress)
        convertMessage = findViewById(R.id.convertMessage)
        resultCard = findViewById(R.id.resultCard)
        resultStatus = findViewById(R.id.resultStatus)
        resultElapsed = findViewById(R.id.resultElapsed)
        btnResultPlay = findViewById(R.id.btnResultPlay)
        btnDownload = findViewById(R.id.btnDownload)
        btnReport = findViewById(R.id.btnReport)

        modelAdapter = ArrayAdapter(this, R.layout.item_spinner_selected, models).apply {
            setDropDownViewResource(R.layout.item_spinner_dropdown)
        }
        modelSpinner.adapter = modelAdapter

        ArrayAdapter.createFromResource(
            this, R.array.f0_methods, R.layout.item_spinner_selected
        ).also {
            it.setDropDownViewResource(R.layout.item_spinner_dropdown)
            methodSpinner.adapter = it
        }
    }

    private fun wireEvents() {
        findViewById<View>(R.id.btnRefreshModels).setOnClickListener { refreshModels() }
        findViewById<View>(R.id.btnResetParams).setOnClickListener { resetParams() }
        findViewById<View>(R.id.btnUploadModel).setOnClickListener { pickModel() }
        findViewById<View>(R.id.btnSelectAudio).setOnClickListener { pickAudio() }
        findViewById<View>(R.id.btnAudioRemove).setOnClickListener { clearAudio() }
        btnAudioPlay.setOnClickListener { toggleAudioPreview() }
        pmHintButton.setOnClickListener { startInstallOptional() }
        btnInstallOnnx.setOnClickListener { startInstallOnnx() }

        findViewById<View>(R.id.btnDeleteModel).setOnClickListener { confirmDeleteModel() }
        findViewById<View>(R.id.btnUploadIndex).setOnClickListener { pickIndex() }
        findViewById<View>(R.id.btnManageAudio).setOnClickListener { showAudioManager() }
        findViewById<androidx.appcompat.widget.SwitchCompat>(R.id.switchAutoDelete).apply {
            isChecked = ParamStore.autoDeleteInput(this@MainActivity)
            setOnCheckedChangeListener { _, checked ->
                ParamStore.setAutoDeleteInput(this@MainActivity, checked)
            }
        }
        findViewById<View>(R.id.btnPresets).setOnClickListener { showPresets() }
        findViewById<View>(R.id.btnHistory).setOnClickListener {
            startActivity(Intent(this, HistoryActivity::class.java))
        }
        setupNotice()

        btnConvert.setOnClickListener { startConvert() }
        btnResultPlay.setOnClickListener { toggleResultPreview() }
        btnDownload.setOnClickListener { saveResult() }
        findViewById<View>(R.id.btnConvertAgain).setOnClickListener { resetForAnotherRun() }
        btnReport.setOnClickListener { showDiagnosticReport() }
        findViewById<View>(R.id.btnUpdate).setOnClickListener { onUpdateClicked() }

        modelSpinner.setOnItemSelectedListener(
            object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(
                    parent: android.widget.AdapterView<*>?, view: View?,
                    position: Int, id: Long,
                ) {
                    val name = models.getOrNull(position) ?: return
                    btnDeleteModel.visibility = View.VISIBLE
                    loadModelInfo(name)
                }

                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
            }
        )

        // 参数变化 500ms 防抖落盘；退出时 onStop 再强制写一次兜底。
        val onParam: (Float) -> Unit = { schedulePersist() }
        paramKey.onValueChanged = onParam
        paramIndex.onValueChanged = onParam
        paramFilter.onValueChanged = onParam
        paramRms.onValueChanged = onParam
        paramProtect.onValueChanged = onParam
        methodSpinner.onItemSelectedListener =
            object : android.widget.AdapterView.OnItemSelectedListener {
                override fun onItemSelected(
                    parent: android.widget.AdapterView<*>?, view: View?, position: Int, id: Long,
                ) {
                    refreshOptionalHint()
                    schedulePersist()
                }

                override fun onNothingSelected(parent: android.widget.AdapterView<*>?) = Unit
            }
        // 恢复顺序必须在监听器注册之后：先设值再挂监听，能避免恢复过程触发防抖写回。
        paramsLoaded = true
        restoreParams()
    }

    /** 导出成品到 /sdcard/RVC/ 需要传统存储权限（targetSdk=28 走运行时授权）。 */
    private fun requestLegacyStorageIfNeeded() {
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

    /**
     * 决定进哪个面板：环境已就绪 → 工作台；否则 → 安装页。
     */
    private fun route() {
        RvcService.start(this)   // 常驻服务：负责安装 / 保活后端进程

        val installed = EnvSettings.isInstalled(this) && EnvManager(this).isReady()
        if (installed) {
            showWorkbench()
            // 后端上一次自检失败的结果可能还在：服务比 Activity 活得久，
            // 界面重建后要立刻把原因显示出来，不能等它再自检一次。
            RvcService.lastDependencyError?.let { showDependencyError(it) }
            refreshModels()
            waitForServer()
        } else {
            showInstall()
        }
        checkUpdateSilently()
    }

    private fun showInstall() {
        workbenchRoot.visibility = View.GONE
        setStatus(R.string.status_installing, StatusKind.BUSY)
        installPanel.show()
    }

    private fun showWorkbench() {
        installPanel.hide()   // detach + 隐藏，退订日志与进度
        installRoot.visibility = View.GONE
        workbenchRoot.visibility = View.VISIBLE
        setStatus(R.string.status_probing, StatusKind.BUSY)
    }

    /** 安装页完成时回调。 */
    fun onInstallFinished() {
        if (isFinishing || isDestroyed) return
        showWorkbench()
        refreshModels()
        waitForServer()
    }

    // ==================== 顶栏状态 ====================

    private enum class StatusKind { OK, BUSY, ERR }

    private fun setStatus(textRes: Int, kind: StatusKind) {
        statusPill.setText(textRes)
        statusPill.setBackgroundResource(
            when (kind) {
                StatusKind.OK -> R.drawable.pill_ok
                StatusKind.BUSY -> R.drawable.pill_warn
                StatusKind.ERR -> R.drawable.pill_err
            }
        )
    }

    private fun setStatus(text: String, kind: StatusKind) {
        statusPill.text = text
        statusPill.setBackgroundResource(
            when (kind) {
                StatusKind.OK -> R.drawable.pill_ok
                StatusKind.BUSY -> R.drawable.pill_warn
                StatusKind.ERR -> R.drawable.pill_err
            }
        )
    }

    // ==================== 后端就绪探测 ====================

    /** 轮询后端存活，就绪后切换状态胶囊并刷新模型。 */
    private fun waitForServer() {
        stopWaitForServer()
        val r = object : Runnable {
            override fun run() {
                Thread {
                    val st = BackendClient.status()
                    ui.post {
                        if (st != null) {
                            setStatus(R.string.status_online, StatusKind.OK)
                            btnConvert.isEnabled = true
                            hideDependencyError()
                            refreshModels()
                        } else {
                            // 自检已经明确报了缺依赖：继续每 3 秒打一次 HTTP 是空转，
                            // 而且状态胶囊一直闪"离线"会让人以为是网络问题。
                            val depErr = RvcService.lastDependencyError
                            if (depErr != null) {
                                showDependencyError(depErr)
                                setStatus(R.string.status_dep_error, StatusKind.ERR)
                                return@post     // 不再排下一次轮询
                            }
                            setStatus(R.string.status_offline, StatusKind.BUSY)
                            ui.postDelayed(this, 3000)
                        }
                    }
                }.start()
            }
        }
        serverPoll = r
        ui.post(r)
    }

    private fun stopWaitForServer() {
        serverPoll?.let { ui.removeCallbacks(it) }
        serverPoll = null
    }

    // ==================== 模型 ====================

    private fun refreshModels(preferredModel: String? = null) {
        val previous = models.getOrNull(modelSpinner.selectedItemPosition)
        val generation = ++modelRefreshGeneration
        Thread {
            val list = try {
                BackendClient.listModels()
            } catch (e: Exception) {
                RvcLog.e("ui: listModels failed", e)
                null
            }
            ui.post {
                // 上传完成、手动刷新、后端轮询可能交错返回，只允许最后一次请求改列表。
                if (generation != modelRefreshGeneration || isDestroyed) return@post
                if (list == null) {
                    modelEmpty.visibility = View.VISIBLE
                    modelEmpty.setText(R.string.model_load_failed)
                    toast(getString(R.string.model_load_failed))
                    return@post
                }
                models.clear()
                models.addAll(list)
                modelAdapter.notifyDataSetChanged()

                val empty = models.isEmpty()
                modelEmpty.setText(R.string.model_none)
                modelEmpty.visibility = if (empty) View.VISIBLE else View.GONE
                modelSpinner.visibility = if (empty) View.GONE else View.VISIBLE
                modelInfoBox.visibility = if (empty) View.GONE else View.VISIBLE
                btnDeleteModel.visibility = if (empty) View.GONE else View.VISIBLE
                modelIndexState.visibility = View.GONE
                onnxRow.visibility = View.GONE
                if (!empty) {
                    val target = preferredModel ?: previous
                    val index = models.indexOf(target).takeIf { it >= 0 } ?: 0
                    modelSpinner.setSelection(index, false)
                    loadModelInfo(models[index])
                }
            }
        }.start()
    }

    private fun loadModelInfo(name: String) {
        val generation = ++modelInfoGeneration
        modelVersion.text = "…"
        modelRate.text = "…"
        modelSpeakers.text = "…"
        modelF0.text = "…"
        modelInfoBox.visibility = View.VISIBLE
        Thread {
            val info = try {
                BackendClient.modelInfo(name)
            } catch (_: Exception) {
                null
            }
            ui.post {
                if (generation != modelInfoGeneration || isDestroyed) return@post
                if (info == null) {
                    modelInfoBox.visibility = View.GONE
                    onnxRow.visibility = View.GONE
                    return@post
                }
                modelVersion.text = info.version
                modelRate.text = if (info.sampleRate > 0) "${info.sampleRate} Hz" else "-"
                modelSpeakers.text = "${info.speakers}"
                modelF0.text = if (info.f0) "支持" else "不支持"
                modelIndexState.visibility = View.VISIBLE
                modelIndexState.text = if (info.hasIndex) "索引：已关联" else "索引：未关联（音色还原会打折）"
                modelIndexState.setTextColor(
                    if (info.hasIndex) 0xFF22B8A6.toInt() else 0xFFF08A24.toInt()
                )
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
        val button = findViewById<View>(R.id.btnUploadModel)
        button.isEnabled = false
        Thread {
            try {
                val uploadedName = BackendClient.uploadModel(file)
                file.delete()   // 中转文件用完即删，不留在任何用户可见目录
                ui.post {
                    button.isEnabled = true
                    toast("模型「$uploadedName」已添加")
                    refreshModels(uploadedName)
                }
            } catch (e: Exception) {
                RvcLog.e("ui: upload model failed", e)
                file.delete()
                ui.post {
                    button.isEnabled = true
                    toast("导入失败：${e.message}")
                }
            }
        }.start()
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
        audioBox.visibility = View.GONE
        audioEmpty.visibility = View.VISIBLE
    }

    private fun toggleAudioPreview() {
        val f = selectedAudio ?: return
        AudioPlayer.toggle(f, previewListener(btnAudioPlay))
    }

    /** 播放状态回调：按钮文案跟着真实播放状态走，出错时给出原因。 */
    private fun previewListener(button: android.widget.TextView) =
        AudioPlayer.Listener { playing, error, _, _ ->
            button.text = if (playing) "停止" else getString(R.string.result_play)
            if (error != null) toast(error)
        }

    // ==================== 结果选择回调 ====================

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
                    audioName.text = dest.name
                    audioSize.text = humanSize(dest.length())
                    audioEmpty.visibility = View.GONE
                    audioBox.visibility = View.VISIBLE
                    btnAudioPlay.text = getString(R.string.result_play)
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
     * 为什么不能放进 uploads/ —— 那里是「已导入音频」的数据源，
     * 模型文件混进去会让用户在音频列表里看到一堆 .pth/.index。
     */
    private fun copyToTemp(uri: Uri, name: String): File? {
        return try {
            val dir = File(cacheDir, "import").apply { mkdirs() }
            val dest = File(dir, name.replace("/", "_"))
            val opened = contentResolver.openInputStream(uri)
            if (opened == null) {
                toast("无法读取该文件")
                return null
            }
            opened.use { input -> dest.outputStream().use { out -> input.copyTo(out) } }
            dest
        } catch (e: Exception) {
            RvcLog.e("ui: copy temp failed", e)
            toast("文件读取失败：${e.message}")
            null
        }
    }

    private fun copyToUploads(uri: Uri, name: String): File? {
        return try {
            val dir = EnvPaths.uploadsDir(this).apply { mkdirs() }
            val dest = File(dir, name.replace("/", "_"))
            val opened = contentResolver.openInputStream(uri)
            if (opened == null) {
                toast("无法读取该文件")
                return null
            }
            opened.use { input ->
                dest.outputStream().use { out -> input.copyTo(out) }
            }
            dest
        } catch (e: Exception) {
            RvcLog.e("ui: copy uri failed", e)
            toast("文件读取失败：${e.message}")
            null
        }
    }

    // ==================== 转换 ====================

    private fun resetParams() {
        paramKey.value = 0f
        paramIndex.value = 0.55f
        paramFilter.value = 3f
        paramRms.value = 1f
        paramProtect.value = 0.33f
        methodSpinner.setSelection(0, false)
        ParamStore.saveLast(this, snapshotParams())
        toast("已恢复推荐参数")
    }

    private fun startConvert() {
        val audio = selectedAudio
        if (audio == null) {
            toast("请先选择音频")
            return
        }
        val model = models.getOrNull(modelSpinner.selectedItemPosition)
        if (model == null) {
            toast("请先添加模型")
            return
        }

        AudioPlayer.stop()
        btnConvert.isEnabled = false
        btnConvert.setText(R.string.convert_running)
        resultCard.visibility = View.VISIBLE
        settleProgress(0)
        convertMessage.text = "正在提交任务…"
        resultStatus.text = "提交中"
        resultElapsed.text = "-"
        btnResultPlay.isEnabled = false
        btnDownload.isEnabled = false
        resultFile = null
        showReportEntry(null)
        convertStartedAt = System.currentTimeMillis()

        val method = resources.getStringArray(R.array.f0_method_values)
            .getOrElse(methodSpinner.selectedItemPosition) { "harvest" }

        Thread {
            try {
                val id = BackendClient.submitConvert(
                    audioFile = audio,
                    modelName = model,
                    key = paramKey.value.toInt(),
                    method = method,
                    indexRate = paramIndex.value.toDouble(),
                    filterRadius = paramFilter.value.toInt(),
                    rmsMixRate = paramRms.value.toDouble(),
                    protect = paramProtect.value.toDouble(),
                    autoDeleteInput = ParamStore.autoDeleteInput(this),
                )
                currentTaskId = id
                ui.post {
                    convertMessage.text = "转换中…"
                    resultStatus.text = "转换中"
                    pollTask(id)
                }
            } catch (e: Exception) {
                RvcLog.e("ui: submit convert failed", e)
                ui.post {
                    btnConvert.isEnabled = true
                    btnConvert.setText(R.string.convert_start)
                    convertMessage.text = "提交失败：${e.message}"
                    resultStatus.text = "失败"
                    // 提交阶段就失败，后端还没有 task_id —— 造一个本地状态，
                    // 让「导出诊断报告」按钮照常出现，栈信息放 errorTrace 里
                    showReportEntry(
                        BackendClient.TaskStatus(
                            id = "",
                            status = "failed",
                            stage = "submit",
                            progress = 0,
                            message = "提交失败",
                            error = e.message ?: e.javaClass.simpleName,
                            outputFile = null,
                            downloadUrl = null,
                            errorType = e.javaClass.simpleName,
                            errorTrace = e.stackTraceToString(),
                        )
                    )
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
                    val poll = try {
                        BackendClient.pollTaskOnce(taskId)
                    } catch (_: Exception) {
                        BackendClient.Poll.Retry
                    }
                    ui.post {
                        if (poll is BackendClient.Poll.Gone) {
                            // 后端重启导致任务丢失：明确失败，不再无限重试
                            settleProgress(0)
                            resultStatus.text = "后端中断"
                            convertMessage.text =
                                poll.message.ifEmpty { "后端已重启，任务丢失" } +
                                    "（后端进程被系统结束，通常是内存不足）"
                            resetConvertButton()
                            stopTaskPoll()
                            return@post
                        }
                        val st = (poll as? BackendClient.Poll.Ok)?.status
                        if (st == null) {
                            convertMessage.text = "查询任务失败，重试中…"
                            ui.postDelayed(this, 3000)
                            return@post
                        }
                        val elapsed = (System.currentTimeMillis() - convertStartedAt) / 1000
                        resultElapsed.text = "${elapsed}s"
                        settleProgress(st.progress)

                        when (st.status) {
                            "done" -> {
                                settleProgress(100)
                                resultStatus.text = "完成"
                                convertMessage.text = st.message.ifEmpty { "转换完成" }
                                finishTask(st, "完成")
                            }

                            "partial" -> {
                                settleProgress(if (st.progress > 0) st.progress else 90)
                                resultStatus.text = "部分完成"
                                convertMessage.text = st.message.ifEmpty { "转换中断，已保留已完成部分" }
                                showReportEntry(st)
                                finishTask(st, "部分完成")
                            }

                            "failed" -> {
                                settleProgress(0)
                                resultStatus.text = "失败"
                                convertMessage.text = st.error.ifEmpty { "转换失败" }
                                showReportEntry(st)
                                resetConvertButton()
                                stopTaskPoll()
                            }

                            else -> {
                                resultStatus.text = "转换中"
                                convertMessage.text = st.message.ifEmpty {
                                    if (st.stage.isNotEmpty()) st.stage else "处理中…"
                                }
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

    private fun finishTask(st: BackendClient.TaskStatus, label: String) {
        val name = st.outputFile ?: st.downloadUrl?.substringAfterLast("/")
        if (name.isNullOrEmpty()) {
            convertMessage.text = "$label，但未找到输出文件"
            resetConvertButton()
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
            btnResultPlay.isEnabled = true
            btnDownload.isEnabled = true
            resetConvertButton()
            stopTaskPoll()
            return
        }
        // 兜底：文件还没落盘（极少数情况，如输出目录权限异常）才走下载。
        Thread {
            try {
                BackendClient.downloadResult(name, dest)
                ui.post {
                    resultFile = dest
                    btnResultPlay.isEnabled = true
                    btnDownload.isEnabled = true
                    resetConvertButton()
                    stopTaskPoll()
                }
            } catch (e: Exception) {
                RvcLog.e("ui: auto download failed", e)
                ui.post {
                    convertMessage.text = "$label，自动下载失败：${e.message}"
                    resetConvertButton()
                    stopTaskPoll()
                }
            }
        }.start()
    }

    private fun resetConvertButton() {
        btnConvert.isEnabled = true
        btnConvert.setText(R.string.convert_start)
    }

    /**
     * 进度条终态收尾。
     *
     * 之前布局里写的是 indeterminate="true"（不确定模式跑马灯），
     * 那种模式下 progress 赋值完全无效，所以任务完成后进度条还在转 ——
     * 用户看到的就是"转换完了进度条还在跑"。现在改为确定模式，
     * 并且每个终态都显式 stopIndeterminate()，双保险。
     */
    private fun settleProgress(progress: Int) {
        convertProgress.isIndeterminate = false
        convertProgress.progress = progress.coerceIn(0, 100)
    }

    private fun stopTaskPoll() {
        taskPoll?.let { ui.removeCallbacks(it) }
        taskPoll = null
    }

    private fun toggleResultPreview() {
        val f = resultFile ?: return
        AudioPlayer.toggle(f, previewListener(btnResultPlay))
    }

    private fun saveResult() {
        val f = resultFile ?: return
        val dir = EnvPaths.outputsDir(this).apply { mkdirs() }
        toast("已保存到 ${dir.absolutePath}/${f.name}")
        shareFile(f)
    }

    private fun shareFile(f: File) {
        try {
            val uri = androidx.core.content.FileProvider.getUriForFile(
                this, "$packageName.fileprovider", f
            )
            val i = Intent(Intent.ACTION_SEND).apply {
                type = "audio/wav"
                putExtra(Intent.EXTRA_STREAM, uri)
                addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
            }
            startActivity(Intent.createChooser(i, "分享转换结果"))
        } catch (e: Exception) {
            RvcLog.w("ui: share failed: ${e.message}")
            toast("已保存：${f.absolutePath}")
        }
    }

    private fun resetForAnotherRun() {
        AudioPlayer.stop()
        resultCard.visibility = View.GONE
        settleProgress(0)
        convertMessage.setText(R.string.result_none)
        resultStatus.text = "-"
        resultElapsed.text = "-"
        btnResultPlay.isEnabled = false
        btnDownload.isEnabled = false
        resultFile = null
        currentTaskId = null
        showReportEntry(null)
        resetConvertButton()
    }

    // ==================== 生命周期 ====================

    // ==================== 生命周期 ====================
    //
    // onStop 必须退订：否则退到后台后 bootstrap 日志仍在往主线程刷，
    // 回前台时窗口第一帧排在积压任务后面，表现就是黑屏卡死（ANR 级）。
    // onStart 重新订阅，LogStore/EnvManager 的缓存会把后台期间的内容补齐。

    override fun onStart() {
        super.onStart()
        installPanel.attachIfVisible()
    }

    override fun onStop() {
        super.onStop()
        ui.removeCallbacks(paramSaver)
        persistParams()
        installPanel.detach()
        AudioPlayer.stop()
    }

    override fun onDestroy() {
        super.onDestroy()
        stopWaitForServer()
        stopTaskPoll()
        installPanel.detach()
        AudioPlayer.stop()
        pmCheckExecutor.shutdownNow()
    }

    override fun onResume() {
        super.onResume()
        // 作品页可能删掉了当前结果文件，回到工作台时同步一次状态。
        if (resultFile?.exists() == false) {
            resultFile = null
            btnResultPlay.isEnabled = false
            btnDownload.isEnabled = false
        }
        findViewById<View>(R.id.btnHistory).visibility =
            if (EnvSettings.isInstalled(this)) View.VISIBLE else View.GONE
    }

    // ==================== 依赖缺失横幅 ====================

    private fun showDependencyError(detail: String) {
        dependencyBanner.visibility = View.VISIBLE
        dependencyText.text = detail
        // 按钮行为要按缺的东西分岔：缺权重（hubert）走补下载，几分钟；
        // 缺 pip 模块走补齐依赖，可能十几分钟。用同一个按钮但文案不同，
        // 否则用户看到「补齐依赖」会以为要重装整个环境而不敢点。
        val missingWeights = OptionalPkg.missingRequired(this)
        if (missingWeights.isNotEmpty()) {
            btnFixDependency.text = getString(R.string.dep_fix_weight)
            btnFixDependency.setOnClickListener { downloadMissingWeights(missingWeights) }
        } else {
            btnFixDependency.text = getString(R.string.dep_fix)
            btnFixDependency.setOnClickListener { fixDependencies() }
        }
    }

    /**
     * 补下载推理必需的权重（目前只有 HuBERT）。
     *
     * 这是「环境装完了但权重没下来」的唯一合理出路：重跑 EnvManager.install()
     * 会走完整 bootstrap（apt + pip 十几分钟），而实际上只差一个文件。
     */
    private fun downloadMissingWeights(pkgs: List<OptionalPkg.Pkg>) {
        val pkg = pkgs.firstOrNull() ?: return
        hideDependencyError()
        setStatus(R.string.status_downloading_weight, StatusKind.BUSY)
        OptionalPkg.install(this, pkg, object : OptionalPkg.Listener {
            override fun onDone(success: Boolean, message: String) {
                ui.post {
                    if (success) {
                        // 权重到位后重启后端，让预检重新跑一遍并清掉错误状态
                        RvcService.restart(this@MainActivity)
                        setStatus(R.string.status_probing, StatusKind.BUSY)
                        waitForServer()
                    } else {
                        showDependencyError(message)
                        setStatus(R.string.status_dep_error, StatusKind.ERR)
                    }
                }
            }
        })
    }

    private fun hideDependencyError() {
        dependencyBanner.visibility = View.GONE
    }

    /**
     * 「补齐依赖」：回到安装页并以保留已有内容的方式续跑 bootstrap。
     *
     * 为什么不是直接调 EnvManager.install()：安装页需要被显示出来，
     * 用户才能看到 apt/pip 的实时输出 —— 这一轮大概率要装几分钟。
     */
    private fun fixDependencies() {
        hideDependencyError()
        RvcService.clearDependencyError()
        EnvSettings.setInstalled(this, false)
        // 停掉后端，避免它在 bootstrap 期间反复重启抢资源
        RvcService.stop(this)
        showInstall()
        installPanel.attach()
        EnvManager(this).install(object : EnvManager.Listener {
            override fun onStage(stage: String, percent: Float, detail: String) = Unit
            override fun onLog(line: String) = Unit
            override fun onDone(success: Boolean, message: String) {
                ui.post {
                    if (success) {
                        onInstallFinished()
                    }
                }
            }
        })
    }

    // ==================== 可选组件（praat-parselmouth）====================

    /**
     * 当前选中的音高提取方法值（harvest / pm / crepe）。
     *
     * 下拉里显示的是本地化名字，真正发给后端的是 [R.array.f0_method_values] 里的值，
     * 两者靠下标一一对应。
     */
    private fun currentMethod(): String =
        resources.getStringArray(R.array.f0_method_values)
            .getOrElse(methodSpinner.selectedItemPosition) { "harvest" }

    /**
     * 检查当前音高方法需要的可选组件装没装，决定是否露出提示条。
     *
     * harvest / crepe 的依赖是必需的，已随环境装好，走不到这里。
     * pm 需要 praat-parselmouth（内置模块，解压即可），rmvpe 需要模型权重（要下载）。
     *
     * 为什么不启动时就查：两个组件都是可选项，多数人用 harvest 就够。
     * 每次进界面都起一次 proot 去 import / 扫文件是白花几百毫秒，所以按需查。
     */
    private fun refreshOptionalHint() {
        val pkg = OptionalPkg.requiredBy(currentMethod())
        optionalPkg = pkg
        if (pkg == null) {
            pmHintBox.visibility = View.GONE
            return
        }
        if (optionalInstalledId == pkg.id) {
            pmHintBox.visibility = View.GONE
            return
        }

        // 先按「未装」露出提示条，探测结果回来再纠正 —— 提示条晚出现比闪一下更好。
        pmHintBox.visibility = View.VISIBLE
        applyOptionalHintText(pkg, installed = false)

        // proot 内 import 一次要几百毫秒，不能放主线程。用代次号丢弃过期结果：
        // 用户快速来回切方法时，早先那次探测的结果可能晚到。
        val generation = ++pmCheckGeneration
        pmCheckExecutor.execute {
            val installed = try {
                OptionalPkg.isInstalled(this, pkg)
            } catch (e: Exception) {
                RvcLog.e("optional: check ${pkg.id} failed", e)
                false
            }
            runOnUiThread {
                if (generation != pmCheckGeneration) return@runOnUiThread
                if (installed) optionalInstalledId = pkg.id
                if (installed || optionalPkg?.id != pkg.id) {
                    pmHintBox.visibility = View.GONE
                } else {
                    pmHintBox.visibility = View.VISIBLE
                    applyOptionalHintText(pkg, installed = false)
                }
            }
        }
    }

    /**
     * 按组件类型填提示条文案与按钮。
     *
     * 两种组件的代价差一个数量级（几秒解压 vs 173MB 下载），文案必须分开说，
     * 否则用户会以为点了按钮就立刻能用。
     */
    private fun applyOptionalHintText(pkg: OptionalPkg.Pkg, installed: Boolean) {
        if (installed) {
            pmHintBox.visibility = View.GONE
            return
        }
        val running = OptionalPkg.isAnyRunning()
        val name = pkg.title.substringBefore('（')
        pmHintText.text = when {
            running -> getString(R.string.optional_installing, name)
            pkg.kind == OptionalPkg.Kind.REMOTE_FILE ->
                getString(R.string.optional_hint_remote, name, pkg.sizeLabel)
            else ->
                getString(R.string.optional_hint_asset, name)
        }
        pmHintButton.text = getString(
            if (running) R.string.optional_installing_short else R.string.optional_install
        )
        pmHintButton.isEnabled = !running
        pmHintButton.alpha = if (running) 0.5f else 1f
    }

    /**
     * 按需安装当前方法需要的可选组件，并用一个对话框展示安装日志。
     *
     * 为什么不放进主安装流程：两个组件都是少数派需求 —— parselmouth 装一次要
     * 编译十几分钟，rmvpe 权重 173MB。把它们塞进首启安装，等于让所有用户
     * （包括永远用 harvest 的人）都替它们付代价。
     */
    private fun startInstallOptional() {
        val pkg = optionalPkg ?: OptionalPkg.requiredBy(currentMethod()) ?: return
        if (OptionalPkg.isAnyRunning()) {
            toast(getString(R.string.optional_installing_short))
            return
        }

        // 注意：不能用 layoutInflater.inflate(R.layout.widget_log_console) 再强转。
        // 那个布局是 LogConsole **内部**用的（根节点是 LinearLayout，在 LogConsole.init
        // 里 inflate 到自己这个 FrameLayout 中），直接 inflate 出来的是 LinearLayout，
        // 强转会在运行时抛 ClassCastException。这里必须直接构造控件实例。
        val console = com.rvc.android.ui.widget.LogConsole(this)
        console.bind(LogStore.optional)

        val hint = TextView(this).apply {
            text = if (pkg.kind == OptionalPkg.Kind.REMOTE_FILE) {
                getString(R.string.optional_dialog_hint_remote, pkg.sizeLabel)
            } else {
                getString(R.string.optional_dialog_hint_asset)
            }
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_secondary))
            textSize = 12f
        }
        val wrap = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            val pad = (16 * resources.displayMetrics.density).toInt()
            setPadding(pad, pad / 2, pad, 0)
            addView(
                hint,
                android.widget.LinearLayout.LayoutParams(
                    android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                    android.widget.LinearLayout.LayoutParams.WRAP_CONTENT
                )
            )
            addView(
                console,
                android.widget.LinearLayout.LayoutParams(
                    android.widget.LinearLayout.LayoutParams.MATCH_PARENT,
                    (300 * resources.displayMetrics.density).toInt()
                ).apply { topMargin = pad / 2 }
            )
        }

        val dialog = androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(getString(R.string.optional_dialog_title, pkg.title.substringBefore('（')))
            .setView(wrap)
            .setNegativeButton(R.string.optional_close, null)
            .create()

        // 订阅必须在对话框显示后建立：LogConsole 靠 attach() 挂到通道上，
        // 提前挂也能工作，但显示后再挂可以保证第一屏就是最新的日志。
        dialog.setOnShowListener { console.attach() }
        dialog.setOnDismissListener {
            console.detach()
            refreshOptionalHint()
        }
        dialog.setCanceledOnTouchOutside(false)
        dialog.show()

        applyOptionalHintText(pkg, installed = false)

        OptionalPkg.install(
            this, pkg,
            object : OptionalPkg.Listener {
                override fun onDone(success: Boolean, message: String) {
                    runOnUiThread {
                        if (success) {
                            optionalInstalledId = pkg.id
                            pmHintBox.visibility = View.GONE
                            toast(message)
                        } else {
                            toast(getString(R.string.optional_failed))
                            refreshOptionalHint()
                        }
                    }
                }
            }
        )
    }

    // ==================== ONNX 加速 ====================

    /**
     * 按当前模型的版本刷新 ONNX 加速那一行。
     *
     * 为什么要看版本：v1 模型走 layer9（256 维输出），v2 模型走 layer12（768 维）。
     * 拿错层的模型喂进去维度就对不上，直接崩。所以这里不是"有没有 ONNX"，
     * 而是"这个版本的 ONNX 有没有"。
     */
    private fun refreshOnnxState(version: String) {
        val pkg = OptionalPkg.onnxFor(version)
        onnxPkg = pkg
        onnxRow.visibility = View.VISIBLE
        btnInstallOnnx.visibility = View.GONE
        onnxState.setTextColor(ContextCompat.getColor(this, R.color.text_secondary))
        onnxState.text = getString(R.string.onnx_state_missing)

        // 已装过就别再探了：文件大小检查要 stat 一个 300MB 的文件，虽然快，
        // 但每次切模型都做一遍没必要。
        if (OptionalPkg.isInstalled(this, pkg)) {
            onnxState.text = getString(R.string.onnx_state_ready)
            onnxState.setTextColor(0xFF22B8A6.toInt())
            return
        }

        // 另一种情况：装了另一个版本的 ONNX，对当前模型没用。明说出来，
        // 免得用户以为自己开过了。
        val other = if (version == "v2") OptionalPkg.HUBERT_ONNX_V1 else OptionalPkg.HUBERT_ONNX_V2
        if (OptionalPkg.isInstalled(this, other)) {
            onnxState.text = getString(R.string.onnx_state_wrong_version)
        }
        btnInstallOnnx.visibility = View.VISIBLE
    }

    /**
     * 下载当前模型版本对应的 ONNX 加速模型。
     *
     * 跟音高组件的按需安装分开写，因为文案不同（这个装完要重启后端才生效，
     * 而且它不改变音高方法，只影响速度）。
     */
    private fun startInstallOnnx() {
        val pkg = onnxPkg ?: return
        if (OptionalPkg.isAnyRunning()) {
            toast(getString(R.string.optional_installing_short))
            return
        }
        val version = if (pkg.id == OptionalPkg.HUBERT_ONNX_V2.id) "v2" else "v1"
        val label = getString(
            if (version == "v2") R.string.onnx_dialog_body_v2 else R.string.onnx_dialog_body_v1
        )
        val body = TextView(this).apply {
            text = label
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_secondary))
            textSize = 12f
            val pad = (16 * resources.displayMetrics.density).toInt()
            setPadding(pad, pad / 2, pad, 0)
        }

        val dialog = androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(R.string.onnx_dialog_title)
            .setView(body)
            .setNegativeButton(R.string.optional_close, null)
            .create()
        dialog.setOnDismissListener { refreshOnnxState(version) }
        dialog.show()

        onnxState.text = getString(R.string.onnx_installing)
        btnInstallOnnx.visibility = View.GONE

        OptionalPkg.install(
            this, pkg,
            object : OptionalPkg.Listener {
                override fun onDone(success: Boolean, message: String) {
                    runOnUiThread {
                        if (isDestroyed) return@runOnUiThread
                        toast(message)
                        // 装完必须重启后端：HuBERT 在进程启动时按文件存在与否
                        // 决定走 ONNX 还是 PyTorch，运行期不会自己切。
                        if (success) RvcService.restart(this@MainActivity)
                        refreshOnnxState(version)
                    }
                }
            }
        )
    }

    // ==================== 公告折叠 ====================

    private fun setupNotice() {
        val expanded = ParamStore.noticeExpanded(this)
        noticeBody.visibility = if (expanded) View.VISIBLE else View.GONE
        noticeArrow.rotation = if (expanded) 180f else 0f
        noticeHeader.setOnClickListener {
            val show = noticeBody.visibility != View.VISIBLE
            noticeBody.visibility = if (show) View.VISIBLE else View.GONE
            noticeArrow.animate().rotation(if (show) 180f else 0f).setDuration(120).start()
            ParamStore.setNoticeExpanded(this, show)
        }
    }

    // ==================== 参数记忆与预设 ====================

    private fun snapshotParams() = ParamStore.Params(
        key = paramKey.value,
        method = methodSpinner.selectedItemPosition,
        index = paramIndex.value,
        filter = paramFilter.value,
        rms = paramRms.value,
        protect = paramProtect.value,
    )

    private fun applyParams(p: ParamStore.Params) {
        paramsLoaded = false
        paramKey.value = p.key
        paramIndex.value = p.index
        paramFilter.value = p.filter
        paramRms.value = p.rms
        paramProtect.value = p.protect
        methodSpinner.setSelection(
            p.method.coerceIn(0, resources.getStringArray(R.array.f0_method_values).size - 1),
            false
        )
        paramsLoaded = true
    }

    private fun restoreParams() {
        applyParams(ParamStore.last(this))
    }

    private fun persistParams() {
        if (!paramsLoaded) return
        ParamStore.saveLast(this, snapshotParams())
    }

    private fun schedulePersist() {
        if (!paramsLoaded) return
        ui.removeCallbacks(paramSaver)
        ui.postDelayed(paramSaver, 500)
    }

    private fun showPresets() {
        val presets = ParamStore.presets(this)
        val labels = ArrayList<String>()
        labels.add(getString(R.string.preset_last))
        labels.add(getString(R.string.preset_default))
        presets.forEach { labels.add(it.name) }
        labels.add(getString(R.string.params_save))

        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(R.string.params_presets)
            .setItems(labels.toTypedArray()) { _, which ->
                when {
                    which == 0 -> {
                        applyParams(ParamStore.last(this))
                        toast("已应用上次使用的参数")
                    }
                    which == 1 -> resetParams()
                    which == labels.size - 1 -> promptSavePreset()
                    else -> {
                        val p = presets[which - 2]
                        applyParams(p.params)
                        toast("已应用：${p.name}")
                    }
                }
            }
            .setNeutralButton(R.string.action_delete) { _, _ -> showDeletePreset(presets) }
            .setNegativeButton(R.string.action_cancel, null)
            .show()
    }

    private fun promptSavePreset() {
        val input = android.widget.EditText(this).apply {
            hint = getString(R.string.preset_name_hint)
            setText("预设 ${ParamStore.presets(this@MainActivity).size + 1}")
        }
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(R.string.params_save)
            .setView(input)
            .setNegativeButton(R.string.action_cancel, null)
            .setPositiveButton(R.string.action_save) { _, _ ->
                val name = input.text.toString().trim()
                if (name.isEmpty()) {
                    toast("名称不能为空")
                    return@setPositiveButton
                }
                ParamStore.savePreset(this, name, snapshotParams())
                ParamStore.saveLast(this, snapshotParams())
                toast("已保存预设：$name")
            }
            .show()
    }

    private fun showDeletePreset(presets: List<ParamStore.Preset>) {
        if (presets.isEmpty()) {
            toast("还没有自定义预设")
            return
        }
        val names = presets.map { it.name }.toTypedArray()
        androidx.appcompat.app.AlertDialog.Builder(this)
            .setTitle(R.string.action_delete)
            .setItems(names) { _, which ->
                val name = names[which]
                androidx.appcompat.app.AlertDialog.Builder(this)
                    .setMessage(getString(R.string.delete_confirm) + "\n\n$name")
                    .setNegativeButton(R.string.action_cancel, null)
                    .setPositiveButton(R.string.action_delete) { _, _ ->
                        ParamStore.deletePreset(this, name)
                        toast("已删除预设：$name")
                    }
                    .show()
            }
            .setNegativeButton(R.string.action_cancel, null)
            .show()
    }

    // ==================== 模型删除 / 索引 ====================

    private fun currentModel(): String? = models.getOrNull(modelSpinner.selectedItemPosition)

    private fun confirmDeleteModel() {
        val name = currentModel() ?: run {
            toast("请先选择模型")
            return
        }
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
        if (currentModel() == null) {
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
        val model = currentModel() ?: return
        toast("正在导入索引…")
        Thread {
            val err = try {
                BackendClient.uploadIndex(model, file); null
            } catch (e: Exception) {
                e.message
            }
            file.delete()   // 中转文件用完即删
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

    // ==================== 已导入音频管理 ====================

    private fun showAudioManager() {
        Thread {
            val arr = try {
                BackendClient.audioFiles()
            } catch (e: Exception) {
                null
            }
            ui.post {
                if (arr == null) {
                    toast("读取音频列表失败")
                    return@post
                }
                val names = ArrayList<String>()
                val busy = HashSet<String>()
                for (i in 0 until arr.length()) {
                    val o = arr.optJSONObject(i) ?: continue
                    val n = o.optString("name")
                    if (n.isEmpty()) continue
                    names.add(n)
                    if (o.optBoolean("busy")) busy.add(n)
                }
                if (names.isEmpty()) {
                    toast("还没有导入过音频")
                    return@post
                }
                val labels = names.map { if (it in busy) "$it（转换中）" else it }.toTypedArray()
                androidx.appcompat.app.AlertDialog.Builder(this)
                    .setTitle(R.string.audio_manage)
                    .setItems(labels) { _, which ->
                        val n = names[which]
                        if (n in busy) {
                            toast("该音频正在转换，不能删除")
                            return@setItems
                        }
                        androidx.appcompat.app.AlertDialog.Builder(this)
                            .setMessage(getString(R.string.delete_confirm) + "\n\n$n")
                            .setNegativeButton(R.string.action_cancel, null)
                            .setPositiveButton(R.string.action_delete) { _, _ ->
                                Thread {
                                    val err = try {
                                        BackendClient.deleteAudio(n); null
                                    } catch (e: Exception) {
                                        e.message
                                    }
                                    ui.post {
                                        if (err == null) toast("已删除：$n") else toast("删除失败：$err")
                                        if (selectedAudio?.name == n) clearAudio()
                                    }
                                }.start()
                            }
                            .show()
                    }
                    .setNeutralButton(R.string.action_clear) { _, _ ->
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
                                        if (err == null) toast("已清理全部音频") else toast("清理失败：$err")
                                    }
                                }.start()
                            }
                            .show()
                    }
                    .setNegativeButton(R.string.action_cancel, null)
                    .show()
            }
        }.start()
    }

    // ==================== 诊断报告 ====================

    /**
     * 失败后显示「导出诊断报告」入口。
     *
     * 只在 failed / partial 时出现 —— 成功时用户没有反馈需求，
     * 多一个按钮只会增加噪音。
     */
    private fun showReportEntry(st: BackendClient.TaskStatus?) {
        lastFailedTask = st
        btnReport.visibility = if (st == null) View.GONE else View.VISIBLE
    }

    /**
     * 生成并展示诊断报告。
     *
     * 收集放在后台线程（要读文件、要打后端接口），弹窗回主线程。
     * 报告生成期间先显示一个不可取消的进度弹窗，避免用户以为没反应。
     */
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

    /** 报告预览弹窗：可加备注、复制、分享、存文件。 */
    private fun showReportDialog(initial: String) {
        val pad = (16 * resources.displayMetrics.density).toInt()
        val container = android.widget.LinearLayout(this).apply {
            orientation = android.widget.LinearLayout.VERTICAL
            setPadding(pad, pad, pad, 0)
        }

        // 变量名不能叫 hint —— 会遮蔽下面 EditText 的 hint 属性
        val hintView = TextView(this).apply {
            text = getString(R.string.report_hint)
            textSize = 12f
            setTextColor(ContextCompat.getColor(context, R.color.text_muted))
        }
        container.addView(hintView)

        val noteLabel = TextView(this).apply {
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

        val preview = TextView(this).apply {
            text = initial
            textSize = 10f
            setTextColor(ContextCompat.getColor(context, R.color.log_text))
            setBackgroundColor(ContextCompat.getColor(context, R.color.log_bg))
            typeface = android.graphics.Typeface.MONOSPACE
            setPadding(pad / 2, pad / 2, pad / 2, pad / 2)
            // 不要 maxLines + ScrollingMovementMethod：那会让外层 ScrollView
            // 和 TextView 抢滚动手势。固定高度 + 自己一个 ScrollView 更省事。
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

        // 容器本身就是定高的（提示 + 备注框 + 200dp 预览），不再套一层
        // ScrollView —— 嵌套滚动会让预览区的手势被外层吃掉。
        val dialog = android.app.AlertDialog.Builder(this)
            .setTitle(R.string.report_title)
            .setView(container)
            .setPositiveButton(R.string.report_copy, null)
            .setNeutralButton(R.string.report_share, null)
            .setNegativeButton(R.string.report_close, null)
            .create()

        dialog.setOnShowListener {
            // 复制 / 分享都要带上用户临时写的备注，所以在点击时才拼最终文本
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
            // 已经有位置就替换掉空段
            base.replace("$marker\n(未填写)", "$marker\n${note.trim()}")
        } else {
            base.replaceFirst(
                "\n报告结束",
                "\n[用户描述]\n${note.trim()}\n\n报告结束"
            )
        }
    }

    // ==================== 检查更新 ====================

    /**
     * 启动时静默检查。
     *
     * 有新版只在顶栏图标下方点一个小圆点提示，不弹窗 —— 用户打开 App
     * 是要转换音频的，被更新弹窗拦在门外很烦。用户主动点图标才展示详情。
     */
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
                        updateDot.text = getString(R.string.update_available_short)
                        updateDot.setTextColor(ContextCompat.getColor(this, R.color.accent))
                    }
                    is UpdateChecker.Result.UpToDate -> {
                        pendingUpdate = null
                        updateDot.text = getString(R.string.update_check)
                        updateDot.setTextColor(ContextCompat.getColor(this, R.color.text_on_header))
                    }
                    else -> {
                        pendingUpdate = null
                        updateDot.text = getString(R.string.update_check)
                    }
                }
            }
        }.start()
    }

    /** 点顶栏更新图标。 */
    private fun onUpdateClicked() {
        val known = pendingUpdate
        if (known != null) {
            showUpdateDialog(known)
            return
        }
        updateDot.text = getString(R.string.update_checking)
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
                        showUpdateDialog(result.release)
                    }
                    is UpdateChecker.Result.UpToDate -> {
                        updateDot.text = getString(R.string.update_check)
                        toast(getString(R.string.update_uptodate, result.current))
                    }
                    is UpdateChecker.Result.Failed -> {
                        updateDot.text = getString(R.string.update_check)
                        toast(getString(R.string.update_failed, result.reason))
                    }
                }
            }
        }.start()
    }

    /**
     * 更新详情弹窗。
     *
     * 说明文字可能上千字（Release notes 会写完整更新内容），AlertDialog 的
     * setMessage 不会滚动，长文本会把弹窗撑到屏幕外、按钮被挤掉。所以自己
     * 搭一个带 ScrollView 的视图，正文限高可滚动，按钮始终可见。
     */
    private fun showUpdateDialog(release: UpdateChecker.Release) {
        val density = resources.displayMetrics.density
        val pad = (20 * density).toInt()

        val head = TextView(this).apply {
            text = buildString {
                append(getString(R.string.update_current, UpdateChecker.currentVersionName(this@MainActivity)))
                if (release.mandatory) {
                    append("\n")
                    append(getString(R.string.update_mandatory))
                }
            }
            textSize = 13f
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_secondary))
            setPadding(pad, pad, pad, (8 * density).toInt())
        }

        val body = TextView(this).apply {
            text = release.notes.ifBlank { getString(R.string.update_notes_title) }
            textSize = 13.5f
            setLineSpacing(0f, 1.25f)
            setTextColor(ContextCompat.getColor(this@MainActivity, R.color.text_primary))
            setPadding(pad, 0, pad, pad)
        }

        val scroll = android.widget.ScrollView(this).apply {
            addView(body)
            // 限高：小屏上也不至于把按钮挤出去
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

    /** 下载 APK 并拉起系统安装界面。 */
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
                    progress = { done, total ->
                        if (total > 0) {
                            val pct = (done * 100 / total).toInt()
                            ui.post { dlg.setMessage("$pct%  (${humanSize(done)} / ${humanSize(total)})") }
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
     * 用户只看到「安装失败」完全不知道下一步做什么 —— 所以先自己查一遍，
     * 没权限就引导去系统设置页，回来再点一次即可。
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
                                android.net.Uri.parse("package:$packageName")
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

    // ==================== 工具 ====================
    private fun toast(msg: String) = Toast.makeText(this, msg, Toast.LENGTH_SHORT).show()

    private fun humanSize(bytes: Long): String = when {
        bytes >= 1 shl 20 -> String.format("%.1f MB", bytes / 1048576.0)
        bytes >= 1 shl 10 -> String.format("%.0f KB", bytes / 1024.0)
        else -> "$bytes B"
    }

    private companion object {
        const val RC_PICK_MODEL = 1001
        const val RC_PICK_AUDIO = 1002
        const val RC_PERM = 1003
        const val RC_PICK_INDEX = 1004
    }
}
