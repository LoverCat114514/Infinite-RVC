plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

/**
 * 单模块应用。
 *
 * 包结构（com.rvc.android 下）：
 *   env/       环境安装、proot 运行、tar 解压、路径与设置
 *   backend/   本地 Flask 服务客户端
 *   log/       日志
 *   service/   前台保活服务
 *   ui/        界面：Activity、安装页控制器、播放器、自定义控件
 *   ui/widget/ 日志控制台、参数滑条
 */
android {
    namespace = "com.rvc.android"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.rvc.android"
        minSdk = 26
        // 必须锁 28：Android 10（API 29）起，"app home 目录不可执行"（W^X）限制
        // 对 targetSdk >= 29 的应用生效。proot 二进制与整棵 Ubuntu rootfs 都在
        // app 私有目录下，targetSdk 34 会导致 execve 直接被内核拒绝，proot 无法启动。
        // Termux / UserLAnd 同样锁定 28。本应用为侧载分发，不走上架审核。
        targetSdk = 28
        // 测试期固定 0.0.1；正式发布前由用户明确指定后再改。
        versionCode = 14
        versionName = "0.0.14"
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    androidResources {
        // .xz 已经是压缩数据，再让 aapt 压一遍纯属浪费构建时间。
        // 存而不压还能让运行时直接流式解压，少一次解压中间环节。
        noCompress += listOf("xz")
    }

    lint {
        // ExpiredTargetSdkVersion：Google Play 上架要求 targetSdk>=33，本应用为侧载分发，
        // 且 targetSdk 必须锁 28 才能执行 app 私有目录下的二进制（proot/W^X 限制）。
        disable += "ExpiredTargetSdkVersion"
        abortOnError = false
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            // R8：代码压缩 + 资源收缩
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
        // ONNX Runtime 的 .so 已经有 26MB，strip 只能省几 MB，而构建机是
        // arm64、NDK 里的 llvm-strip 是 x86_64 二进制跑不起来（要 qemu 模拟）。
        // 保留原始符号，既省一次模拟调用，也方便真机崩溃时看栈。
        jniLibs.keepDebugSymbols += "**/*.so"
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.constraintlayout:constraintlayout:2.2.0")
    // 日志控制台用 RecyclerView：单 TextView 承载上千行时每次追加都要全量重排，
    // 会把主线程占满（详见 ui/widget/LogConsole.kt 注释）。
    implementation("androidx.recyclerview:recyclerview:1.3.2")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.tukaani:xz:1.10")
    // ONNX Runtime：GPT-SoVITS 原生推理（tts/ 包）。官方 AAR 的 arm64 库已内置
    // CPU / NNAPI / QNN / WebGPU / XNNPACK 五个 EP，不需要自己编译。
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.29.0")
}
