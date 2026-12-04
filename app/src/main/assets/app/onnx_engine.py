# -*- coding: utf-8 -*-
"""
ONNX Runtime 推理封装（手机端）

用 onnxruntime 替代 PyTorch 执行 RVC 的两个大模型前向，提供与
PyTorch 模型接口兼容的 wrapper，使 RVC 官方 Pipeline 代码无需改动。

依赖: onnxruntime。实测设备端 ORT 只提供 Azure / CPU 两个 EP，
      XNNPACK 并不存在，_create_session 会静默回落到 CPU EP。

模型文件（由 PC 端 export_onnx.py 导出）:
  assets/hubert/hubert_layer9.onnx    (RVC v1 特征提取)
  assets/hubert/hubert_layer12.onnx   (RVC v2 特征提取)
  models/<模型名>.onnx                (Synthesizer)
"""
import logging
import math
import os

import numpy as np
import onnxruntime as ort
import torch

logger = logging.getLogger(__name__)

# 有 XNNPACK 就用，没有自动落到 CPU EP（设备实测没有）
_PROVIDERS = ["XnnpackExecutionProvider", "CPUExecutionProvider"]


# 旧版（v0.0.17 及更早）导出的 Synthesizer 图内仍带 RandomNormalLike /
# RandomUniformLike 随机节点：ONNX 用自己的 RNG，SineGen 的谐波相位初值
# 与激励噪声跟 PyTorch 不同源，听感就是「莫名其妙的电音」，而且每次转换
# 都不一样。新版把三处随机（z_p 的 noise、SineGen 的 rand_ini 与
# noise_source）全提成了显式输入，图变成完全确定的。
#
# 判据：带 f0 的图里一定有 nsff0；新版的图一定有 rand_ini。
#   带 nsff0 却没有 rand_ini  => 旧版，会出电音。
# 无 f0 的图本来就只有一个随机源（z_p 的 noise，v0.0.17 已提成输入），
# 不存在这个问题。
#
# 不用 onnx.load / ORT session 判断：105MB 的 protobuf 加载一次要吃几百 MB
# 峰值内存，而这里只需要查两个字符串。分块扫描 1MB、留 64 字节重叠防止
# 名字被切在块边界上。
_LEGACY_CACHE = {}


def onnx_is_legacy(onnx_path):
    """图内仍带随机节点的旧版 ONNX 返回 True（会产生电音）。"""
    try:
        st = os.stat(onnx_path)
    except OSError:
        return False
    key = (onnx_path, st.st_size, int(st.st_mtime))
    cached = _LEGACY_CACHE.get(key)
    if cached is not None:
        return cached

    has_f0 = False
    has_rand_ini = False
    overlap = 64
    try:
        with open(onnx_path, 'rb') as fp:
            tail = b''
            while True:
                chunk = fp.read(1024 * 1024)
                if not chunk:
                    break
                buf = tail + chunk
                if b'nsff0' in buf:
                    has_f0 = True
                if b'rand_ini' in buf:
                    has_rand_ini = True
                if has_f0 and has_rand_ini:
                    break
                tail = buf[-overlap:]
    except OSError:
        return False

    legacy = has_f0 and not has_rand_ini
    _LEGACY_CACHE[key] = legacy
    return legacy


def _make_session_options(threads):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, threads)
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return opts


def _create_session(path, opts):
    """创建 ORT session，XNNPACK 不可用时自动回退纯 CPU"""
    try:
        return ort.InferenceSession(path, sess_options=opts, providers=_PROVIDERS)
    except Exception:
        logger.warning("XNNPACK EP 不可用，回退到 CPU EP: %s", path)
        return ort.InferenceSession(
            path, sess_options=opts, providers=["CPUExecutionProvider"]
        )


class OnnxHubertWrapper:
    """兼容 hubert_model 接口：extract_features() / final_proj()"""

    def __init__(self, model_dir, threads=4):
        self.model_dir = model_dir
        self.sessions = {}
        self.opts = _make_session_options(threads)

    def _load(self, layer):
        if layer not in self.sessions:
            path = os.path.join(self.model_dir, "hubert_layer%d.onnx" % layer)
            if not os.path.exists(path):
                raise FileNotFoundError(
                    "缺少 ONNX 模型: %s（请先用 PC 端 export_onnx.py 导出）" % path
                )
            logger.info("加载 HuBERT ONNX (layer %d): %s", layer, path)
            self.sessions[layer] = _create_session(path, self.opts)
        return self.sessions[layer]

    def extract_features(self, source, padding_mask=None, mask=False,
                         ret_conv=False, output_layer=9):
        """与 hubert_model.extract_features 兼容。

        ONNX 导出时 padding_mask 传 None，模型内部自动创建帧维度 mask，
        因此这里忽略传入的 padding_mask（波形维度与帧维度不一致，
        直接喂给 ONNX 会导致 Where 广播失败）。

        Args:
            source: [1, N] float32 (CPU tensor)
            output_layer: 9 (v1) 或 12 (v2)，决定使用哪个 ONNX 模型

        Returns:
            (feats, padding_mask): feats 为 [1, T, C] float32 torch tensor
        """
        layer = int(output_layer) if output_layer is not None else 9
        sess = self._load(layer)

        src = source.detach().cpu().numpy().astype(np.float32)
        # HuBERT conv 下采样后帧数 T 的奇偶由输入长度决定：640 倍数的输入
        # 恒得奇数帧（T=2k-1），与导出时 trace 的 pad/undo-pad 分支一致，
        # 保证 Where 等节点广播正确且输出帧数与 PyTorch 版相同。
        n = src.shape[1]
        n_pad = 640 * max(1, math.ceil(n / 640))
        if n_pad != n:
            src = np.pad(src, ((0, 0), (0, n_pad - n)), mode="constant")

        feats = sess.run(["feats"], {"source": src})[0]
        logger.info(
            "HuBERT feats shape: %s (输入 %d samples, pad 到 %d)",
            feats.shape, n, n_pad,
        )
        return torch.from_numpy(feats), None

    def final_proj(self, x):
        # final_proj 已并入 hubert_layer9.onnx，恒等返回
        return x


class OnnxSynthesizerWrapper:
    """兼容 net_g 接口：infer()，按模型是否含 f0 输入自动适配调用方式"""

    def __init__(self, onnx_path, threads=4, inter_channels=192, upp=400):
        self.opts = _make_session_options(threads)
        logger.info("加载 Synthesizer ONNX: %s", onnx_path)
        self.session = _create_session(onnx_path, self.opts)
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.has_f0 = "pitch" in self.input_names
        # 图内三处随机采样已改成显式输入（见 export_onnx 的 wrapper 注释）：
        #   noise        [1, inter_channels, T]  z_p 的采样噪声
        #   rand_ini     [1, 1]                  SineGen 谐波相位初值
        #   noise_source [1, T*upp, 1]           SineGen 激励噪声
        # inter_channels / upp 都由调用方从 checkpoint 的 config 里取出来传进来。
        self.needs_noise = "noise" in self.input_names
        self.needs_rand_ini = "rand_ini" in self.input_names
        self.needs_noise_source = "noise_source" in self.input_names
        self.inter_channels = int(inter_channels)
        self.upp = int(upp)

    def infer(self, *args):
        """与 net_g.infer 兼容。

        有 f0 模型: args = (phone, phone_lengths, pitch, nsff0, sid)
        无 f0 模型: args = (phone, phone_lengths, sid)

        Returns:
            (audio, x_mask, None): audio 为 [1, 1, samples] torch tensor
        """
        if self.has_f0:
            phone, phone_lengths, pitch, nsff0, sid = args[:5]
        else:
            phone, phone_lengths, sid = args[:3]
            pitch = nsff0 = None

        ort_inputs = {
            "phone": phone.detach().cpu().numpy().astype(np.float32),
            "phone_lengths": phone_lengths.detach().cpu().numpy().astype(np.int64),
            "sid": sid.detach().cpu().numpy().astype(np.int64),
        }
        if pitch is not None:
            ort_inputs["pitch"] = pitch.detach().cpu().numpy().astype(np.int64)
        if nsff0 is not None:
            ort_inputs["nsff0"] = nsff0.detach().cpu().numpy().astype(np.float32)
        # m_p 的形状是 [b, inter_channels, t]，t 就是 phone 的帧数；
        # dec 把每帧上采样成 upp 个采样，所以激励噪声长度是 t*upp。
        frames = int(ort_inputs["phone"].shape[1])
        if self.needs_noise:
            ort_inputs["noise"] = np.random.randn(
                1, self.inter_channels, frames
            ).astype(np.float32)
        if self.needs_rand_ini:
            # SineGen.dim = harmonic_num + 1，RVC 的 GeneratorNSF 固定
            # harmonic_num=0，且 rand_ini[:, 0] 会被置零，所以这里是全 0。
            ort_inputs["rand_ini"] = np.zeros((1, 1), dtype=np.float32)
        if self.needs_noise_source:
            ort_inputs["noise_source"] = np.random.randn(
                1, frames * self.upp, 1
            ).astype(np.float32)

        audio = self.session.run(["audio"], ort_inputs)[0]  # [1, 1, samples]
        logger.info(
            "Synth infer: phone=%s lengths=%s audio=%s (%.2fs, 输入类型 %s)",
            list(ort_inputs["phone"].shape),
            ort_inputs["phone_lengths"].tolist(),
            audio.shape,
            audio.shape[2] / 40000,
            self.session.get_inputs()[0].type,
        )
        return torch.from_numpy(audio), None, None
