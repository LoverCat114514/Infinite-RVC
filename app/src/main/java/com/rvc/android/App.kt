package com.rvc.android

import android.app.Application
import com.rvc.android.log.RvcLog

/**
 * Application 入口：初始化日志与全局环境。
 */
class App : Application() {
    override fun onCreate() {
        super.onCreate()
        instance = this
        RvcLog.init(this)
        RvcLog.i("App: onCreate, 工作目录=${filesDir.absolutePath}")
    }

    companion object {
        @JvmStatic
        lateinit var instance: App
            private set
    }
}
