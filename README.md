<div align="center">

# Infinite RVC

**在 Android 上跑 RVC 语音转换，不需要 Termux。**

[![Platform](https://img.shields.io/badge/platform-Android%208.0%2B-3DDC84?logo=android&logoColor=white)](#系统要求)
[![ABI](https://img.shields.io/badge/ABI-arm64--v8a-7559F2)](#系统要求)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue)](LICENSE)

</div>

---

## 这是什么

Infinite RVC 把 [Retrieval-based Voice Conversion](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 完整搬进了 Android 应用。装一个 APK，选模型、选音频、点转换，成品直接落在手机里。

和"在 Termux 里跑脚本"的老路相比，它解决的是三个具体问题：

| 老路的问题 | 这里的做法 |
|---|---|
| 转换到一半切后台就被系统杀掉，成品没了 | 前台服务 + WakeLock 保活，切片级落盘：每段推理完立刻写分片，崩了也能合并出已完成部分 |
| 网页界面要开浏览器、记端口、还可能被局域网里别人访问 | 原生界面，后端只听 `127.0.0.1`，外部无法访问 |
| 环境配置要背一堆命令，出错了不知道错在哪 | 首启一键部署，全程实时日志，失败能定位到具体包 |

## 它是怎么跑起来的

不是一个把 Python 打包进 APK 的怪物，而是一个**薄壳 + 按需部署**的结构：

```
┌─────────────────────────────────────────┐
│  Infinite RVC (APK ~9MB)                │
│  ├─ 原生 Kotlin UI                       │
│  ├─ 前台服务（保活 + 崩溃重启）            │
│  └─ proot 二进制 + loader + 依赖库        │
└──────────────┬──────────────────────────┘
               │ 首次启动自动部署
               ▼
┌─────────────────────────────────────────┐
│  Ubuntu 22.04 base (arm64, ~26MB 下载)   │
│  └─ proot 容器内                          │
│     ├─ Python 3.10 + torch 2.3.1          │
│     ├─ RVC 推理代码                       │
│     └─ Flask 后端 127.0.0.1:18080        │
└─────────────────────────────────────────┘
```

首次启动会从镜像站拉取 Ubuntu base rootfs，解压后用 apt 装系统依赖、pip 装推理依赖。**已完成的步骤有标记，中断后不会重头再来**。

推理本身没有改动 RVC 的算法，只做了三处工程改造：切片级落盘、异步任务化、进度上报。

## 功能

- **声音模型管理** — 导入 `.pth`，支持中文文件名；同名 `.index` 可单独上传，用于提升音色相似度
- **完整参数** — 音高算法（Harvest / PM / Crepe / RMVPE）、变调、索引强度、滤波半径、音量包络、气声保护
- **参数预设** — 存一套常用组合，下次一键切回；上次用的参数自动记住
- **作品历史** — 最近 100 次转换记录，可试听、导出到 `/sdcard/RVC/成品`、分享
- **中断保护** — 转换中断也能拿到已完成部分（标记为"部分完成"）
- **按需组件** — 两个音高方法各需要一个额外组件，都不进首启安装流程，用到才装：
  - **PM** 需要 `praat-parselmouth`。APK 内已预置编译好的 aarch64 扩展模块，点一下解压即用，几秒完成、全程离线，不需要在手机上编译 C++（详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)）
  - **RMVPE** 需要 `rmvpe.pt` 权重（约 173MB），点一下联网下载，支持断点续传，中断后再点会从断点继续
- **磁盘管理** — 原声副本可一键清空，孤儿成品可扫描清理，实际释放字节数会告诉你

## 系统要求

| 项目 | 要求 |
|---|---|
| 系统 | Android 8.0 (API 26) 及以上 |
| 架构 | **arm64-v8a**（armeabi-v7a / x86 不支持） |
| 存储 | 首次部署约 3GB，之后每个模型约 50–200MB |
| 内存 | 建议 6GB 以上。4GB 设备能跑，但长音频容易 OOM |
| 网络 | 首次部署需要，之后完全离线可用 |

> **关于 targetSdk = 28**
> 这不是偷懒。Android 10 起对 `targetSdk >= 29` 的应用启用了 W^X 限制，应用私有目录下的文件不可执行。proot 二进制和整棵 rootfs 都在私有目录里，targetSdk 提到 29 会导致 `execve` 直接被内核拒绝。Termux、UserLAnd 同样锁定 28。本项目侧载分发，不走上架审核。

## 构建

需要 JDK 17、Android SDK（compileSdk 35、build-tools 34+）。

```bash
git clone https://github.com/<你的用户名>/Infinite-RVC.git
cd Infinite-RVC

# local.properties 指向你的 SDK
echo "sdk.dir=/path/to/android-sdk" > local.properties

./gradlew assembleRelease
```

产物在 `app/build/outputs/apk/release/`，未签名。

签名：

```bash
apksigner sign --ks your.keystore \
  --out Infinite-RVC.apk \
  app/build/outputs/apk/release/app-release-unsigned.apk
```

### 交叉架构构建

如果你在 arm64 机器上构建（比如树莓派、ARM 云主机），而 SDK 里的 `aapt2` 是 x86_64 二进制，需要 qemu 包装：

```bash
cat > ~/aapt2 <<'EOF'
#!/bin/sh
exec /usr/bin/qemu-x86_64-static -L /opt/x86sysroot \
     /path/to/android-sdk/build-tools/35.0.0/aapt2 "$@"
EOF
chmod +x ~/aapt2

# 注意：路径必须以 aapt2 结尾，AGP 只校验字符串后缀，不看文件类型
echo "android.aapt2FromMavenOverride=$HOME/aapt2" >> ~/.gradle/gradle.properties
```

### 目录结构

```
Infinite-RVC/
├── app/
│   ├── build.gradle.kts
│   ├── proguard-rules.pro
│   └── src/main/
│       ├── AndroidManifest.xml
│       ├── assets/
│       │   ├── app/          # 部署到设备的后端代码（Flask + RVC 推理）
│       │   ├── bin/          # proot 二进制与 loader
│       │   ├── lib/          # proot 依赖库（libtalloc / libandroid-shmem）
│       │   └── optional/     # 按需安装的预编译组件
│       ├── java/com/rvc/android/
│       │   ├── env/          # 环境部署、proot 运行、tar 解压、路径
│       │   ├── backend/      # 本地 Flask 客户端
│       │   ├── log/          # 分通道日志
│       │   ├── service/      # 前台保活服务
│       │   └── ui/           # 界面
│       └── res/
├── build.gradle.kts
├── settings.gradle.kts
└── gradle.properties
```

## 已知限制

- **只支持 arm64-v8a**。32 位设备内存和性能都不足以跑 torch 推理。
- **RMVPE 需首次下载**。模型权重约 173MB，不随 APK 分发（会让安装包从 9MB 涨到 180MB，而多数人用 Harvest 就够）。首次选 RMVPE 时按提示下载，之后离线可用。
- **首次部署依赖网络**。国内镜像站不提供 Ubuntu cloud-images，rootfs 走 `ubuntu-base` 的官方源与清华、阿里、南大、北外镜像。
- **长音频需要耐心**。手机 CPU 上 1 分钟音频大约需要 3–8 分钟，取决于设备和参数。

## 许可

本项目为 GPL-3.0。详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

推理核心来自 [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)（MIT），proot 来自 [Termux](https://github.com/termux/proot)（GPL-2.0+）。**使用他人声音模型前请确保已获得授权**。
