# Third-Party Notices

## RVC (Retrieval-based Voice Conversion)

`infer/` 目录下的代码基于以下开源项目改造：

- 项目：https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
- 协议：MIT License
- 版权：Copyright (c) 2023 liujing04

按 MIT 协议要求，保留原始版权与许可声明如下：

```
MIT License

Copyright (c) 2023 liujing04

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 预训练模型

- HuBERT（`assets/hubert/`）、RMVPE（`assets/rmvpe/`）等模型版权归各自作者所有，请遵循其各自的使用条款与许可。
- `models/` 下的声音模型版权归对应声源人及其训练者所有，使用前请确认已获得授权。

---

## proot

`app/src/main/assets/bin/proot`、`proot-loader` 来自 Termux 项目构建的 proot。

- 项目：https://github.com/termux/proot
- 协议：GPL-2.0-or-later
- 版权：Copyright (C) 2015 STMicroelectronics

proot 将 guest 的 loader 路径硬编码为 `/data/data/com.termux/files/usr/libexec/proot/loader`，
本应用通过 `PROOT_LOADER` 环境变量覆盖该路径，因此需要单独分发 `proot-loader`。

## libtalloc / libandroid-shmem

`app/src/main/assets/lib/` 下的两个共享库来自 Termux 包仓库，为 proot 的运行时依赖。

- libtalloc：https://talloc.samba.org/ — LGPL-3.0-or-later
- libandroid-shmem：https://github.com/termux/libandroid-shmem — BSD-2-Clause

## praat-parselmouth

`app/src/main/assets/optional/parselmouth.cpython-310-aarch64-linux-gnu.so.xz`
为 aarch64 预编译扩展模块，仅在用户选择 PM 音高算法并按需安装时解压使用。

- 项目：https://github.com/YannickJadoul/Parselmouth
- 协议：GPL-3.0-or-later（继承自 Praat）

## PyTorch / fairseq / faiss / librosa 等

首次部署时通过 pip 安装，不随本仓库分发。各组件遵循其原始许可协议。
