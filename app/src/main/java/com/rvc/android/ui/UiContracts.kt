package com.rvc.android.ui

/**
 * 独立 UI 层数据模型与回调契约（完全向后兼容 v0.0.10 的 RvcBridgeActivity）。
 * 新增字段均提供默认值，新增回调均提供空实现，不破坏现有桥接代码编译。
 */

enum class MainTab { COVER, SETTINGS }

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
    val errorTrace: String? = null,
    /** 已用秒数。0 表示还没开始计时，界面不显示。 */
    val elapsedSec: Long = 0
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
    val progress: Int = 0,
    /** 总长度未知（如内置模块解压），进度条走不确定态。 */
    val progressUnknown: Boolean = false,
)

/**
 * 当前模型的 Synthesizer ONNX 状态。
 *
 * 后端 load_model 只要发现同名 .onnx 存在就自动走 ORT，不需要任何开关，
 * 所以这里只有「导出 / 删除」两个动作，没有「启用 / 停用」。
 */
data class SynthOnnxUi(
    /** none / exporting / ready / failed */
    val state: String = "none",
    val label: String = "",
    val buttonText: String = "",
    val buttonEnabled: Boolean = true,
    val progress: Int = 0,
    val sizeBytes: Long = 0L,
    val error: String? = null,
)

data class StorageUi(
    val uploadsBytes: Long = 0L,
    val outputsBytes: Long = 0L,
    val totalBytes: Long = 0L
)

interface CoverCallbacks {
    fun onRefreshModels()
    fun onSelectModel(modelName: String)
    fun onUploadModel()
    fun onUploadIndex(modelName: String)
    fun onDeleteModel(modelName: String)
    fun onInstallOnnx()
    fun onFixDependency()

    /**
     * 把当前模型的 Synthesizer 就地导出成同名 .onnx（v2 40k 约 105MB）。
     * 导出与转换互斥：后端会拒绝同时进行。
     */
    fun onExportSynthOnnx() = Unit

    /** 删除当前模型的 .onnx，下次转换退回 PyTorch。 */
    fun onDeleteSynthOnnx() = Unit
    fun onSelectAudio()
    fun onToggleAudioPlay()

    /** 拖动输入音频进度条，positionMs 是目标播放位置（毫秒）。 */
    fun onSeekAudio(positionMs: Int)
    fun onRemoveAudio()
    fun onParamsChanged(params: RvcParamsUi)
    fun onSelectPreset(presetName: String)
    fun onSavePreset(presetName: String, params: RvcParamsUi)
    fun onDeletePreset(presetName: String)
    fun onResetParams()
    fun onInstallMethodPkg(method: String)
    fun onStartConvert(params: RvcParamsUi, autoDeleteInput: Boolean)
    fun onToggleResultPlay()

    /** 拖动成品进度条，positionMs 是目标播放位置（毫秒）。 */
    fun onSeekResult(positionMs: Int)
    fun onDownloadResult(outputFilename: String)
    fun onConvertAgain()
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

    /** 打开存储明细面板（逐目录占用 + 清理入口）。 */
    fun onOpenStorageDetail() = Unit
}

interface HistoryCallbacks {
    fun onPlayHistory(item: HistoryItemUi)
    fun onDownloadHistory(item: HistoryItemUi)
    fun onDeleteHistory(item: HistoryItemUi)
}
