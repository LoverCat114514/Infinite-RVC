<div align="center">

# Infinite RVC

**在 Android 上跑 RVC 语音转换，进行本地翻唱，不需要 Termux。**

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

首次启动会从镜像站拉取 Ubuntu base rootfs，解压后用 apt 装系统依赖、pip 装推理依赖。**已完成的步骤有标记，中断后不会重头再来**。所有下载源都是国内镜像优先，大陆网络无需梯子，详见[下载源与网络要求](#下载源与网络要求)。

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
- **ONNX 加速** — HuBERT 特征提取可以换成 ONNX Runtime（XNNPACK）执行，比 PyTorch CPU 后端快一截。模型卡会按当前模型的版本（v1 / v2）提示对应的加速包，点「开启加速」下载，约 280MB / 360MB，装完自动生效。不装也能正常转换，只是慢一点
- **磁盘管理** — 原声副本可一键清空，孤儿成品可扫描清理，实际释放字节数会告诉你
- **诊断报告** — 转换失败时结果卡多出一个「导出诊断报告」，一键打包设备信息、后端环境、依赖版本、异常栈、安装/服务日志末 200 行，可直接分享给开发者。报告只在本地生成，不上传任何服务器
- **检查更新** — 顶栏右上角图标，启动时静默检查，有新版在图标下方点一个小圆点。可直接在应用内下载并拉起系统安装器；GitHub 连不通自动走镜像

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

## 下载源与网络要求

首次部署和按需下载都要联网。所有源都按「国内镜像优先、官方源兜底」排列，**大陆网络下不需要梯子**。

| 用途 | 大小 | 源（按尝试顺序） |
|------|------|------------------|
| Ubuntu base rootfs | 26MB | 清华 → 阿里云 → 南大 → 北外 → cdimage.ubuntu.com |
| apt 系统依赖 | ~120MB | 清华 → 阿里云 → 南大 → 北外 → 华为云 → ports.ubuntu.com |
| pip 推理依赖 | ~1.2GB | 阿里云 → 清华 → 华为云 → 腾讯云 → pypi.org |
| hubert_base.pt | 181MB | hf-mirror.com → Gitee 镜像 → hf-mirror.net → huggingface.co |
| rmvpe.pt（可选） | 173MB | hf-mirror.com → Gitee 镜像 → hf-mirror.net → huggingface.co |
| HuBERT ONNX（可选） | 280MB / 360MB | ghfast.top → ghproxy.net → gh-proxy.com → github.com |
| 版本清单（检查更新） | ~8KB | api.github.com → gh-proxy.com → jsDelivr → raw → ghfast |
| 更新 APK | ~9MB | github.com → ghproxy.net → ghfast.top → gh-proxy.com |

几点说明：

- **只有 `huggingface.co` 需要梯子**，它是最后一档兜底。前面三个源在大陆都能直连：
  - `hf-mirror.com`：HuggingFace 的国内镜像，大陆 IP 直出，海外 IP 会被 308 跳回原站。
  - `gitee.com/hf-models`：码云上的 HF 模型镜像。走 LFS，请求要带 `Referer: https://gitee.com/` 才放行（代码里已处理）。
  - `hf-mirror.net`：另一家 HF 镜像站，作为 hf-mirror.com 的替补。
- 模型权重**支持断点续传**：173MB 在手机网络上一次下完的概率不高，中途断了重进会从断点接着下，不会从零开始。换源时也会带着已下载的进度。
- 三家镜像的 `rmvpe.pt` 已核对为同一份二进制（sha256 `6d62215f…c193`），`hubert_base.pt` 亦已从两个独立来源交叉验证（sha256 `f54b40fd…db96`），换源不会拿到不同的文件。
- 下载完成后按文件大小判断完整性，不额外算 sha256 —— 手机上算 180MB 的哈希要十几秒，而长度校验配合 torch 加载时的 zip 结构检查已经够用。
- 万一所有源都不可达，安装会明确报错而不是静默失败；已完成的部分（apt 包、已装好的 pip 包、已下好的权重）都有标记，网络恢复后重试只补缺的部分。

## 已知限制

- **只支持 arm64-v8a**。32 位设备内存和性能都不足以跑 torch 推理。
- **RMVPE 需首次下载**。模型权重约 173MB，不随 APK 分发（会让安装包从 9MB 涨到 180MB，而多数人用 Harvest 就够）。首次选 RMVPE 时按提示下载，支持断点续传与国内镜像，之后离线可用。
- **ONNX 加速包需首次下载**。HuBERT 的 ONNX 版本按模型版本分两份（v1 用 layer9 约 280MB，v2 用 layer12 约 360MB），同样不随 APK 分发。它只加速特征提取这一步，Synthesizer 仍走 PyTorch，所以不是"装完快一倍"。装在 GitHub Release 上，国内走反代。
- **首次部署依赖网络**。国内镜像站不提供 Ubuntu cloud-images，rootfs 走 `ubuntu-base` 的官方源与清华、阿里、南大、北外镜像。全部下载源见[上一节](#下载源与网络要求)，大陆网络无需梯子。
- **长音频需要耐心**。手机 CPU 上 1 分钟音频大约需要 3–8 分钟，取决于设备和参数。
- **HuBERT 权重是推理必需的**。约 181MB，首次安装时下载。若因网络问题没下完，App 会明确提示并在横幅提供「下载 HuBERT 权重」单独补齐，不需要重装整个环境。
- **应用内更新需要「安装未知应用」授权**。Android 8.0 起这是系统硬性要求，首次更新时会引导去设置页开启一次，之后不再询问。
- **检查更新依赖 GitHub**。版本清单优先走 `api.github.com`，失败后依次走 `gh-proxy.com` 反代与仓库内的 `version.json`（jsDelivr / raw / ghfast）。全部不可达时只提示「检查失败」，不影响已有功能。

## 许可

本项目为 GPL-3.0。详见 [LICENSE](LICENSE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

推理核心来自 [RVC-Project](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)（MIT），proot 来自 [Termux](https://github.com/termux/proot)（GPL-2.0+）。**使用他人声音模型前请确保已获得授权**。
