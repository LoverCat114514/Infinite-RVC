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


# 旧版导出的 Synthesizer 图不能用：图内要么带随机节点，要么相位累加是
# float32 —— 两种都会出「莫名其妙的电音」，而且每次转换都不一样。
#
# 判据：带 f0 的图里一定有 nsff0；只有把 SineGen 整段移出图的最新版才有
# sine_waves_ext 输入。
#   带 nsff0 却没有 sine_waves_ext  => 旧版（v0.0.17 及更早：图内随机节点；
#                                     v0.0.18/v0.0.19：rand_ini/noise_source
#                                     提成输入了，但相位累加仍是 float32）。
# 无 f0 的图本来就只有一个随机源（z_p 的 noise），不存在这个问题。
#
# 不用 onnx.load / ORT session 判断：105MB 的 protobuf 加载一次要吃几百 MB
# 峰值内存，而这里只需要查两个字符串。分块扫描 1MB、留 64 字节重叠防止
# 名字被切在块边界上。
_LEGACY_CACHE = {}
_EXT_MARK = b'sine_waves_ext'


def onnx_is_legacy(onnx_path):
    """图内仍带随机节点或 float32 相位累加的旧版 ONNX 返回 True（会产生电音）。"""
    try:
        st = os.stat(onnx_path)
    except OSError:
        return False
    key = (onnx_path, st.st_size, int(st.st_mtime))
    cached = _LEGACY_CACHE.get(key)
    if cached is not None:
        return cached

    has_f0 = False
    has_ext = False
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
                if _EXT_MARK in buf:
                    has_ext = True
                if has_f0 and has_ext:
                    break
                tail = buf[-overlap:]
    except OSError:
        return False

    legacy = has_f0 and not has_ext
    _LEGACY_CACHE[key] = legacy
    return legacy


def _as_numpy(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def sine_source(
    nsff0,
    upp,
    sampling_rate,
    rand_ini=None,
    noise=None,
    harmonic_num=0,
    sine_amp=0.1,
    noise_std=0.003,
    voiced_threshold=0,
):
    """在图外用 float64 复算 SineGen 的输出，形状 [1, T*upp, dim]。

    与 models.SineGen.forward 逐行等价，唯一区别是两处相位累加与 upp 乘法
    都走 float64：
        tmp_over_one = cumsum(rad_values, axis=1) * upp      量级 ~3858
        sine_phase   = cumsum(rad_values + cumsum_shift)     量级可达 1e5
    float32 在 1e5 量级的 ULP 是 0.0078（≈0.05 rad 相位噪声），而 ORT 与
    PyTorch 的累加顺序不同，两边在 % 1 处分叉 —— 实测 T=3858 时相对偏差
    77%、相关系数掉到 0.756，听感就是忽隐忽现的电音。

    图里不能带 double：ORT 的 Resize(13) 没有 double kernel，导出时直接
    NOT_IMPLEMENTED。所以整段相位计算必须留在图外，作为普通 float32 输入
    sine_waves_ext 喂进去。

    Args:
        nsff0: 每帧基频 [1, T]（torch.Tensor 或 ndarray）
        upp: 解码器每帧上采样出的采样数（v2 40k 为 400）
        sampling_rate: SineGen.sampling_rate，等于解码器采样率
        rand_ini: 谐波相位初值 [1, dim]，不给则现掷
        noise: 激励噪声 [1, T*upp, dim]，不给则现掷
    Returns:
        float32 ndarray [1, T*upp, dim]
    """
    f0 = _as_numpy(nsff0).astype(np.float64)
    if f0.ndim == 2:  # [1, T] -> [1, T, 1]
        f0 = f0[:, :, None]
    b, T, _ = f0.shape
    dim = int(harmonic_num) + 1
    upp = int(upp)
    out_len = T * upp

    f0_buf = np.zeros((b, T, dim), dtype=np.float64)
    f0_buf[:, :, 0] = f0[:, :, 0]
    for idx in range(int(harmonic_num)):
        f0_buf[:, :, idx + 1] = f0_buf[:, :, 0] * (idx + 2)
    rad_values = (f0_buf / float(sampling_rate)) % 1.0

    if rand_ini is None:
        rand_ini = np.random.rand(b, dim)
    else:
        rand_ini = _as_numpy(rand_ini).astype(np.float64).copy()
    rand_ini[:, 0] = 0.0
    rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini

    # 第一次累加：跨 T 帧。量级 ~3858，float32 的 ULP 是 2^-23。
    tmp_over_one = np.cumsum(rad_values, axis=1, dtype=np.float64) * float(upp)

    # F.interpolate(mode="linear", align_corners=True)：scale = (T-1)/(out_len-1)
    if T > 1 and out_len > 1:
        scale = (T - 1) / float(out_len - 1)
        src = np.arange(out_len, dtype=np.float64) * scale
        lo = np.floor(src).astype(np.int64)
        hi = lo + 1
        lam = src - lo
        lo = np.clip(lo, 0, T - 1)
        hi = np.clip(hi, 0, T - 1)
    else:
        lo = np.zeros(out_len, dtype=np.int64)
        hi = lo
        lam = np.zeros(out_len, dtype=np.float64)
    lam = lam[None, :, None]
    tmp_over_one = tmp_over_one[:, lo, :] * (1.0 - lam) + tmp_over_one[:, hi, :] * lam

    # F.interpolate(mode="nearest")：src = floor(i / upp)，就是每帧重复 upp 次
    rad_up = np.repeat(rad_values, upp, axis=1)

    tmp_over_one = tmp_over_one % 1.0
    idx_mask = (tmp_over_one[:, 1:, :] - tmp_over_one[:, :-1, :]) < 0
    cumsum_shift = np.zeros_like(rad_up)
    cumsum_shift[:, 1:, :] = idx_mask * -1.0

    # 第二次累加：跨 T*upp（v2 40k 下 1.54e6）个元素，相位量级可达 1e5。
    sine_phase = np.cumsum(rad_up + cumsum_shift, axis=1, dtype=np.float64)
    sine_waves = np.sin(sine_phase * 2.0 * np.pi) * float(sine_amp)

    uv = (f0 > float(voiced_threshold)).astype(np.float64)
    uv = np.repeat(uv, upp, axis=1)
    noise_amp = uv * float(noise_std) + (1.0 - uv) * float(sine_amp) / 3.0
    if noise is None:
        noise = np.random.randn(b, out_len, dim)
    else:
        noise = _as_numpy(noise).astype(np.float64)
    sine_waves = sine_waves * uv + noise_amp * noise
    return sine_waves.astype(np.float32)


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

    def __init__(self, onnx_path, threads=4, inter_channels=192, upp=400,
                 sampling_rate=40000):
        self.opts = _make_session_options(threads)
        logger.info("加载 Synthesizer ONNX: %s", onnx_path)
        self.session = _create_session(onnx_path, self.opts)
        self.input_names = {i.name for i in self.session.get_inputs()}
        self.has_f0 = "pitch" in self.input_names
        # 图内两处随机采样已改成显式输入（见 export_onnx 的 wrapper 注释）：
        #   noise           [1, inter_channels, T]  z_p 的采样噪声
        #   sine_waves_ext  [1, T*upp, 1]          SineGen 整段输出（含 rand_ini
        #                                          与激励噪声，图外用 float64 算）
        # inter_channels / upp / sampling_rate 都由调用方从 checkpoint 的
        # config 里取出来传进来。
        self.needs_noise = "noise" in self.input_names
        self.needs_sine_ext = "sine_waves_ext" in self.input_names
        self.inter_channels = int(inter_channels)
        self.upp = int(upp)
        self.sampling_rate = int(sampling_rate)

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
        # dec 把每帧上采样成 upp 个采样，所以 SineGen 输出长度是 t*upp。
        frames = int(ort_inputs["phone"].shape[1])
        if self.needs_noise:
            ort_inputs["noise"] = np.random.randn(
                1, self.inter_channels, frames
            ).astype(np.float32)
        if self.needs_sine_ext:
            # SineGen.dim = harmonic_num + 1，RVC 的 GeneratorNSF 固定
            # harmonic_num=0，且 rand_ini[:, 0] 会被置零，所以 rand_ini 传全 0。
            # 相位累加在图内是 float32，ORT 与 PyTorch 的累加顺序不同，
            # % 1 处分叉会炸成 2π 级相位差 —— 所以整段在图外用 float64 算。
            ort_inputs["sine_waves_ext"] = sine_source(
                nsff0,
                self.upp,
                self.sampling_rate,
                rand_ini=np.zeros((1, 1), dtype=np.float32),
            )

        # 导出器会把没有消费者的图输入剪掉。SineGen 整段移出图之后，
        # nsff0 在图里就没有任何消费者了（SourceModuleHnNSF 传了 sine_waves
        # 就完全跳过 l_sin_gen，形参 x 变成死参数），导出的图里因此没有
        # nsff0 这个输入名 —— 而 f0 信息是通过 sine_waves_ext 传进图的，
        # 图本身是完整的。这里按 session 实际声明的输入名过滤一遍：
        # 多喂一个不存在的名字，ORT 会直接抛
        # InvalidArgument: INVALID_ARGUMENT: Invalid input name: nsff0。
        ort_inputs = {k: v for k, v in ort_inputs.items() if k in self.input_names}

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
