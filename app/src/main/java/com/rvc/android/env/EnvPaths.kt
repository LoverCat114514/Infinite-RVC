package com.rvc.android.env

import android.content.Context
import android.os.Environment
import java.io.File

/**
 * 环境目录存储抽象。
 *
 * 只用 App 私有目录（context.filesDir/rvc-env），这是唯一实现。
 *
 * 曾经设计过"公有目录模式"（/storage/emulated/0/rvc-env），但切换开关
 * 从未接到界面上（setMode 零调用），等于死代码 —— 留着只会让人误以为
 * 数据存在公有目录里。私有目录另有硬性理由：targetSdk 28 的 W^X 限制下
 * proot 必须在私有目录才能执行，公有目录（FUSE 挂载）根本无法运行 guest。
 * 需要把成品拿出去时走"导出"，见 [publicOutputsDir]。
 *
 * 目录结构：
 *   rvc-env/
 *     env/        Ubuntu rootfs（解包后的完整根文件系统）
 *     app/        Python 后端代码工作副本
 *     models/     用户上传的 RVC 模型
 *     uploads/    用户上传的待转换音频
 *     outputs/    转换结果
 *     bin/        proot 等工具二进制
 *     logs/       运行日志
 *     rootfs.tar.gz  下载缓存的压缩包（ubuntu-base rootfs）
 */
object EnvPaths {

    const val ENV_NAME = "rvc-env"

    /** 环境根目录：永远是 App 私有目录。 */
    fun root(context: Context): File = File(context.filesDir, ENV_NAME)

    fun envRoot(context: Context): File = File(root(context), "env")
    fun appRoot(context: Context): File = File(root(context), "app")
    fun modelsDir(context: Context): File = File(root(context), "models")
    fun uploadsDir(context: Context): File = File(root(context), "uploads")
    fun outputsDir(context: Context): File = File(root(context), "outputs")
    fun binDir(context: Context): File = File(root(context), "bin")
    fun logsDir(context: Context): File = File(root(context), "logs")

    /** 用户可直接通过系统文件管理器访问的导出目录。 */
    fun publicOutputsDir(): File = File(File(Environment.getExternalStorageDirectory(), "RVC"), "成品")
    fun publicInputsDir(): File = File(File(Environment.getExternalStorageDirectory(), "RVC"), "原声")

    fun prootBinary(context: Context): File = File(binDir(context), "proot")
    fun serverScript(context: Context): File = File(appRoot(context), "server.py")
    fun bootstrapScript(context: Context): File = File(appRoot(context), "bootstrap.sh")
    fun rootfsTarball(context: Context): File = File(root(context), "rootfs.tar.gz")

    fun ensureDirs(context: Context) {
        listOf(
            root(context), envRoot(context), appRoot(context),
            modelsDir(context), uploadsDir(context), outputsDir(context),
            binDir(context), logsDir(context)
        ).forEach { it.mkdirs() }
    }
}
