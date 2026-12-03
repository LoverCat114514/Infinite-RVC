package com.rvc.android.ui

/**
 * 独立 UI 层数据模型与回调契约（完全向后兼容 v0.0.10 的 RvcBridgeActivity）。
 * GPT-SoVITS V5 新增字段均提供默认值，新增回调均提供空实现，不破坏现有桥接代码编译。
 */

enum class MainTab { COVER, TTS, SETTINGS }

enum class BackendHealth { READY, STARTING, OFFLINE, INSTALLING }

data class ModelMetaUi(
    val name: String,
    val version: String,      // "v1" / "v2"
    val sampleRate: String,   // e.g. "40kHz" / "48kHz"
    val speakers: Int,
    val ifF0: Boolean,
    val hasIndex: Boolean
)

data class RvcParamsUi(
    val key: Int = 0,                // -12..12
    val method: String = "harvest",  // harvest / pm / crepe / rmvpe
    val indexRate: Float = 0.55f,    // 0..1
    val filterRadius: Int = 3,       // 0..7
    val rmsMixRate: Float = 1.0f,    // 0..1
    val protect: Float = 0.33f       // 0..0.5
)

data class ConvertProgressUi(
    val running: Boolean = false,
    val progress: Int = 0,           // 0..100
    val stage: String = "",
    val message: String = "",
    val error: String? = null,
    val errorTrace: String? = null
)

data class ConvertResultUi(
    val outputFilename: String,
    val statusText: String,
    val elapsedText: String,
    val downloadUrl: String
)

data class HistoryItemUi(
    val id: String,
    val outputFilename: String,
    val modelName: String,
    val summary: String,
    val downloadUrl: String
)

data class OptionalPkgUi(
    val id: String,           // parselmouth / rmvpe / hubert / hubert_onnx_v1 / hubert_onnx_v2 / gsv_v5_*
    val title: String,
    val sizeLabel: String,
    val description: String,
    val installed: Boolean,
    val downloading: Boolean = false,
    val progress: Int = 0
)

data class StorageUi(
    val uploadsBytes: Long = 0L,
    val outputsBytes: Long = 0L,
    val totalBytes: Long = 0L
)

data class TtsRequestUi(
    val text: String,
    val engine: String = "gsv",            // gsv（GPT-SoVITS） / system（系统 TTS）
    val voiceId: String = "v4_default",    // 角色包标识
    val rate: Float = 1.0f,                // 语速 speed_factor: 0.5..2.0
    val pitch: Int = 0,                    // 兼容保留字段
    val volume: Int = 100,                 // 兼容保留字段
    val applyRvc: Boolean = false,
    // ---- GPT-SoVITS 专用参数 ----
    val textLang: String = "auto",         // auto / zh / en / ja / ko / yue
    val modelVersion: String = "v4",       // v4（48kHz） / v5（V5 Turbo，48kHz）
    val device: String = "auto",           // auto / cpu
    val refAudioPath: String? = null,      // 3–10 秒干声参考音频路径或 URI
    val promptText: String = "",           // 参考音频对应文本
    val promptLang: String = "auto",       // auto / zh / en / ja / ko / yue
    val sampleSteps: Int = 4,              // V4 / V5 Turbo 的 CFM 步数，默认 4
    val temperature: Float = 1.0f,         // 0.1..2.0
    val topK: Int = 15,                    // 1..50
    val topP: Float = 1.0f,                // 0.1..1.0
    val textSplitMethod: String = "cut5",  // cut5 / cut3 / cut0
    val cacheDit: Boolean = false          // V4 32 步 DBCache 加速开关
)

interface CoverCallbacks {
    fun onRefreshModels()
    fun onSelectModel(modelName: String)
    fun onUploadModel()
    fun onUploadIndex(modelName: String)
    fun onDeleteModel(modelName: String)
    fun onInstallOnnx()
    fun onFixDependency()
    fun onSelectAudio()
    fun onToggleAudioPlay()
    fun onSeekAudio(progress: Int)
    fun onRemoveAudio()
    fun onParamsChanged(params: RvcParamsUi)
    fun onSelectPreset(presetName: String)
    fun onSavePreset(presetName: String, params: RvcParamsUi)
    fun onDeletePreset(presetName: String)
    fun onResetParams()
    fun onInstallMethodPkg(method: String)
    fun onStartConvert(params: RvcParamsUi, autoDeleteInput: Boolean)
    fun onToggleResultPlay()
    fun onSeekResult(progress: Int)
    fun onDownloadResult(outputFilename: String)
    fun onConvertAgain()
}

interface TtsCallbacks {
    fun onPickVoice(engine: String)
    fun onSynthesize(request: TtsRequestUi)
    fun onToggleTtsPlay()
    fun onExportTtsResult()
    fun onSendTtsToCover()
    // ---- GPT-SoVITS V5 新增回调（提供默认实现，不破坏现有 RvcBridgeActivity）----
    fun onImportTtsModel() = Unit
    fun onSelectRefAudio() = Unit
    fun onToggleRefAudioPlay() = Unit
    fun onRemoveRefAudio() = Unit
    /** 切换 V4 / V5 Turbo。 */
    fun onSelectVersion(version: String) = Unit
    /** 切换推理后端：auto / cpu / gpu / npu。 */
    fun onSelectDevice(device: String) = Unit

    /** 管理已下载的 TTS 模型（查看占用、删除单个版本）。 */
    fun onManageTtsModels() = Unit
}

interface SettingsCallbacks {
    fun onRestartOrCheckService()
    fun onOpenLogs()
    fun onExportDiagnosticReport()
    fun onReinstallEnvironment()
    fun onInstallOptionalPkg(pkgId: String)
    fun onOpenHistory()
    fun onCleanAudioCache()
    fun onCleanOrphans()
    fun onSelectThemeMode(mode: Int) // AppCompatDelegate.MODE_NIGHT_*
    fun onToggleDynamicColor(enabled: Boolean)
    fun onCheckUpdate()
    fun onOpenGitHub(url: String) = Unit
}

interface HistoryCallbacks {
    fun onPlayHistory(item: HistoryItemUi)
    fun onDownloadHistory(item: HistoryItemUi)
    fun onDeleteHistory(item: HistoryItemUi)
}
