package com.rvc.android.ui

/**
 * 独立 UI 层数据模型与回调契约。
 * 接入现有项目时，仅需将 BackendClient / ParamStore / OptionalPkg / EnvManager / AudioPlayer
 * 绑定到下方接口即可，无需修改 UI 布局和视图控制代码。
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
    val id: String,           // parselmouth / rmvpe / hubert / hubert_onnx_v1 / hubert_onnx_v2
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
    val engine: String,       // "edge" / "system" / "local"
    val voiceId: String,
    val rate: Float,          // 0.5..2.0
    val pitch: Int,           // -12..12
    val volume: Int,          // 0..100
    val applyRvc: Boolean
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
