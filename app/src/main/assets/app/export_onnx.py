#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RVC ONNX 导出脚本

把 RVC 的两个大模型从 PyTorch 导出为 ONNX，供 onnxruntime 加速推理使用。
f0 提取（pyworld 等 C 库）无需导出。

两种调用方式：

1. 命令行（PC 端）:
     python export_onnx.py --model models/kikiV1.pth
     python export_onnx.py --model models/kikiV1.pth --out-dir /tmp/onnx

2. 被 server.py 导入（手机端）:
     from export_onnx import export_synthesizer
     export_synthesizer(pth, out_dir, progress=cb, verify=True)

PC 端需要: python3 + torch + fairseq（与 requirements.txt 一致，CPU 即可）

输出（复制到手机对应位置）:
    <out-dir>/hubert_layer9.onnx     -> assets/hubert/
    <out-dir>/hubert_layer12.onnx    -> assets/hubert/
    <out-dir>/<模型名>.onnx          -> models/（与 .pth 同名，如 kikiV1.onnx）
"""
import argparse
import gc
import math
import os
import sys

import torch

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

OP_SET = 17  # onnxruntime >= 1.17 均支持


def _sine_source():
    """懒加载 onnx_engine.sine_source。

    onnx_engine 顶层 import onnxruntime，而 onnxruntime 在 proot 里直到
    bootstrap 装完依赖才存在；导出脚本本身（PC 端跑 export_hubert）不该
    因为缺它而 import 失败，所以放到函数里按需取。
    """
    from onnx_engine import sine_source

    return sine_source


def export_hubert(hubert_path, out_dir, opset=OP_SET):
    """导出 HuBERT 特征提取模型。

    - hubert_layer9: 第9层输出 + final_proj（RVC v1 用，输出 256 维）
    - hubert_layer12: 第12层输出（RVC v2 用，输出 768 维）

    输入: source [1, N] float32, padding_mask [1, N] bool（N 动态）
    输出: feats [1, T, C] float32
    """
    from infer.lib.jit.get_hubert import get_hubert_model

    model = get_hubert_model(hubert_path, torch.device("cpu"))
    model.eval()

    # N 取 640 倍数：conv 下采样后帧数 T 恒为奇数，走 pad 1 帧分支；
    # padding_mask 传 None 让模型内部自动创建帧维度 mask（形状恒正确），
    # 避免波形维度 [1, N] 的 mask 与帧维度 [1, T] 错配导致 ONNX Where 广播失败。
    # 运行时手机端 wrapper 也会把输入补齐到 640 倍数，保证分支一致。
    N = 16000 * 8
    source = torch.randn(1, N, dtype=torch.float32)
    padding_mask = torch.zeros(1, N, dtype=torch.bool)

    class HubertLayer9(torch.nn.Module):
        """RVC v1: output_layer=9 后接 final_proj"""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, source):
            logits = self.m.extract_features(
                source=source, padding_mask=None, output_layer=9
            )
            return self.m.final_proj(logits[0])

    class HubertLayer12(torch.nn.Module):
        """RVC v2: output_layer=12 直接输出"""

        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, source):
            logits = self.m.extract_features(
                source=source, padding_mask=None, output_layer=12
            )
            return logits[0]

    specs = [
        ("hubert_layer9", HubertLayer9(model)),
        ("hubert_layer12", HubertLayer12(model)),
    ]
    for name, wrapper in specs:
        path = os.path.join(out_dir, name + ".onnx")
        torch.onnx.export(
            wrapper,
            (source,),
            path,
            input_names=["source"],
            output_names=["feats"],
            dynamic_axes={
                "source": {1: "time"},
                "feats": {1: "frames"},
            },
            opset_version=opset,
        )
        print("已导出: %s" % path)


class SynthF0Wrapper(torch.nn.Module):
    """有 f0 模型的导出 wrapper（torch 2.3+ 要求导出对象是 nn.Module）

    这里刻意**不**调用 net_g.infer()，而是把它的 5 行重写一遍，原因只有一个：
    infer() 里有一句
        z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
    每次调用都重新掷随机数。导出成 ONNX 后它变成 RandomNormalLike，
    ORT 用自己的随机数发生器，跟 PyTorch 的完全不是同一串数，
    于是「同一个输入」在两边会得到两个独立样本 —— 逐元素比对必然
    出现 100% 以上的相对误差，校验形同虚设，用户也会听到每次转换都不一样。

    把 noise 提成图的显式输入后，图完全确定：同一组输入必然同一份输出，
    校验才能真的校验，转换结果也稳定可复现。

    解码器里的 SineGen 是电音的根源：它的相位累加器 tmp_over_one 要跨
    T 帧累加后再乘 upp 取 % 1（T=3858 时量级 ~3858，float32 的 ULP 是
    2^-23），第二次 cumsum 更是跨 T*upp（v2 40k 下 1.54e6）个元素、相位
    量级可达 1e5（float32 的 ULP 0.0078 ≈ 0.05 rad 相位噪声）。PyTorch 与
    ORT 的 float32 累加策略不同，两边在 % 1 处分叉，实测 T=3858 时相对
    偏差 77%、相关系数掉到 0.756 —— 听感就是忽隐忽现的电音。

    把 cumsum 提到 float64 能解决精度，但 ORT 的 Resize(13) 没有 double
    kernel，图里一带 double 就直接 NOT_IMPLEMENTED。所以改为整段移出图：
    onnx_engine.sine_source() 用 numpy float64 算好 SineGen 的输出，作为
    显式输入 sine_waves_ext 喂进来，图里因此没有 SineGen、没有 double、
    也没有 rand_ini / noise_source 两个随机输入。
    """

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(
        self, phone, phone_lengths, pitch, nsff0, sid, noise, sine_waves_ext
    ):
        g = self.net_g.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, pitch, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
        z = self.net_g.flow(z_p, x_mask, g=g, reverse=True)
        o = self.net_g.dec(z * x_mask, nsff0, g=g, sine_waves=sine_waves_ext)
        return o, x_mask


class SynthNoF0Wrapper(torch.nn.Module):
    """无 f0 模型的导出 wrapper。

    只提 noise：无 f0 模型的解码器是 Generator（不是 GeneratorNSF），
    里面没有 SineGen，所以没有 rand_ini / noise_source 两处随机。
    """

    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, phone_lengths, sid, noise):
        g = self.net_g.emb_g(sid).unsqueeze(-1)
        m_p, logs_p, x_mask = self.net_g.enc_p(phone, None, phone_lengths)
        z_p = (m_p + torch.exp(logs_p) * noise * 0.66666) * x_mask
        z = self.net_g.flow(z_p, x_mask, g=g, reverse=True)
        o = self.net_g.dec(z * x_mask, g=g)
        return o, x_mask


def _progress(progress, pct, msg):
    """把进度同时给回调和 stdout。回调异常不能影响导出本身。"""
    if progress is not None:
        try:
            progress(pct, msg)
        except Exception:
            pass
    print("[%3d%%] %s" % (pct, msg))


def _pip_install_onnx(report):
    """按需安装 onnx 包。返回 (ok, 失败原因尾部)。"""
    import subprocess

    mirrors = [
        "https://mirrors.aliyun.com/pypi/simple",
        "https://pypi.tuna.tsinghua.edu.cn/simple",
        "https://mirrors.cloud.tencent.com/pypi/simple",
        "https://pypi.org/simple",
    ]
    spec = "onnx==1.16.2"
    tail = ""
    for m in mirrors:
        report("安装 %s（源 %s）" % (spec, m.split("/")[2]))
        try:
            p = subprocess.run(
                [sys.executable, "-m", "pip", "install", "--timeout", "120",
                 "--retries", "2", "-i", m, spec],
                capture_output=True, text=True,
            )
        except Exception as exc:  # 连 pip 都起不来
            tail = "无法启动 pip：%s" % exc
            continue
        if p.returncode == 0:
            return True, ""
        tail = ((p.stdout or "") + (p.stderr or ""))[-400:]
    return False, tail


def ensure_onnx(progress=None):
    """确保 onnx 可导入，缺了就按需装一次。

    为什么需要：torch 2.3.1 的 legacy（TorchScript）导出器在
    torch/onnx/utils.py 里无条件调用 onnx_proto_utils._add_onnxscript_fn，
    那里第一行就是 `import onnx`。缺包时抛的是
    `OnnxExporterError: Module onnx is not installed!`，而不是 ImportError，
    所以不能靠 try/except ImportError 兜住导出本身。

    bootstrap 的 requirements.txt 里有 onnx，新装环境直接就有；
    这里覆盖的是「环境早就装好、后来才加了导出功能」的老用户。
    """
    try:
        import onnx  # noqa: F401
        return
    except ImportError:
        pass

    _progress(progress, 2, "缺少 onnx 依赖，正在安装（约 16MB）")
    ok, tail = _pip_install_onnx(lambda s: _progress(progress, 2, s))
    if not ok:
        raise RuntimeError(
            "onnx 依赖安装失败（导出必须用到它）。请检查网络后重试，或在 proot 里手动执行 "
            "`python3 -m pip install onnx==1.16.2`。pip 输出尾部：%s" % tail
        )

    # 新装的包落在已经位于 sys.path 的目录里，但 import 系统的目录缓存
    # 是进程启动时建的，不刷新会继续报 ModuleNotFoundError。
    import importlib
    importlib.invalidate_caches()
    try:
        import onnx  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("onnx 依赖已安装但无法导入：%s" % exc)
    _progress(progress, 4, "onnx 依赖就绪")


def _dummy_inputs(
    T, version, if_f0, inter_channels, upp, sampling_rate=40000, input_names=None
):
    """造一组导出/校验用的假输入。

    图里的随机源分两种：
      noise          [1, inter_channels, T]  enc_p 之后 z_p 的采样噪声（仍在图内使用）
      sine_waves_ext [1, T*upp, dim]         SineGen 的完整输出（整段移出图）

    有 f0 的模型把 SineGen 整段移出了图：相位累加在 T*upp（v2 40k 下 1.54e6）
    个元素上做 float32 cumsum，PyTorch 与 ORT 的累加策略不同，两边在 % 1
    处分叉，实测 T=3858 相对偏差 77%。提到 float64 也不行 —— ORT 的
    Resize(13) 没有 double kernel，图里一带 double 就 NOT_IMPLEMENTED。
    所以改由 onnx_engine.sine_source() 在图外算好，作为普通输入喂进来。

    Returns:
        (args, feed): args 是喂给 wrapper 的 torch 元组，
        feed 是喂给 ORT session 的 numpy 字典。input_names 只用来决定
        *额外* 保留哪些喂法（nsff0 被导出器剪掉后仍可能想喂），真正的
        输入集合对齐由 verify_synthesizer 的 expected/ignored 断言负责。
    """
    dim = 768 if version == "v2" else 256
    phone = torch.randn(1, T, dim, dtype=torch.float32)
    phone_lengths = torch.tensor([T], dtype=torch.long)
    sid = torch.tensor([0], dtype=torch.long)
    # 形状必须和 enc_p 出来的 m_p 一致：[b, inter_channels, t]
    noise = torch.randn(1, inter_channels, T, dtype=torch.float32)
    if if_f0 == 1:
        pitch = torch.randint(1, 256, (1, T), dtype=torch.long)
        nsff0 = torch.rand(1, T, dtype=torch.float32)
        # SineGen 的两个随机源在图外掷，图里因此没有随机节点
        rand_ini = torch.zeros(1, 1, dtype=torch.float32)
        noise_source = torch.randn(1, T * upp, 1, dtype=torch.float32)
        sine_ext = _sine_source()(
            nsff0, upp, sampling_rate, rand_ini=rand_ini, noise=noise_source
        )
        # sine_source 返回 float32 ndarray；喂 ORT 用 ndarray，喂
        # torch.onnx.export 要 torch tensor。
        sine_ext_t = torch.from_numpy(np.ascontiguousarray(sine_ext))
        args = (phone, phone_lengths, pitch, nsff0, sid, noise, sine_ext_t)
        feed = {
            "phone": phone.numpy(),
            "phone_lengths": phone_lengths.numpy(),
            "pitch": pitch.numpy(),
            "nsff0": nsff0.numpy(),
            "sid": sid.numpy(),
            "noise": noise.numpy(),
            "sine_waves_ext": sine_ext,
        }
    else:
        # Generator 没有 SineGen，只需要 noise
        args = (phone, phone_lengths, sid, noise)
        feed = {
            "phone": phone.numpy(),
            "phone_lengths": phone_lengths.numpy(),
            "sid": sid.numpy(),
            "noise": noise.numpy(),
        }
    if input_names is not None:
        feed = {k: v for k, v in feed.items() if k in input_names}
    return args, feed


def _torch_onnx_export(wrapper, args, path, input_names, dynamic_axes, opset):
    """torch.onnx.export 的版本兼容封装。

    torch 2.3.1（手机端）的导出器不认识 dynamo 参数，传了直接 TypeError；
    torch 2.6+ 默认改用 dynamo 导出器，而 RVC 的 Synthesizer 在 dynamo
    下会因为 UNet 的 /32 整除约束推导失败：
        ValueError: The following inconsistencies were found:
        Eq((s71//16), 2*((s71//32))) is inconsistent!
    所以先显式要求 TorchScript 导出器，参数不被接受时再退回不带该参数的调用。
    """
    kwargs = dict(
        input_names=input_names,
        output_names=["audio", "x_mask"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
    )
    try:
        torch.onnx.export(wrapper, args, path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(wrapper, args, path, **kwargs)


def verify_synthesizer(
    net_g, onnx_path, version, if_f0, inter_channels, upp, sampling_rate=40000,
    thred=0.05,
):
    """用 ORT 跑一遍导出的图，与 PyTorch 输出逐元素比对。

    dynamic_axes 写错、或者某个算子在 ORT 上行为有差异，在这里就会暴露；
    比等到用户下一次转换时才报「ORT 解析错误」要早得多。

    比对能成立的前提是两边用**同一份**随机量与激励源：
      noise          z_p 的采样噪声，仍在图内使用
      sine_waves_ext SineGen 的输出，整段在图外用 float64 算好
    同时还要校验图的输入集合与推理端喂的完全一致（见下面 expected/ignored），
    免得「导出阶段校验通过、真机一转换才炸」。

    Returns:
        最大相对误差（相对 PyTorch 输出的峰值）。
    Raises:
        RuntimeError: 形状不一致或偏差超过 thred。
    """
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    # 校验只跑一次，线程开多了反而和别的进程抢核
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        onnx_path, sess_options=so, providers=["CPUExecutionProvider"]
    )
    names = {i.name for i in sess.get_inputs()}
    # 推理端（onnx_engine.OnnxSynthesizerWrapper.infer）会喂且只会喂下面这些输入，
    # 两边必须严格对齐：
    #   少了 —— 推理端按 session 实际输入名过滤后静默不喂，图按缺输入算，输出是错的
    #           但不报错，比到用户面前才发现要晚得多；
    #   多了 —— 推理端不认识，ORT 直接抛 Invalid input name。
    # nsff0 例外：SineGen 整段移出图之后它在图里没有消费者（SourceModuleHnNSF 传了
    # sine_waves 就完全跳过 l_sin_gen，形参 x 变成死参数），会被导出器剪掉。f0 信息
    # 走 sine_waves_ext，图是完整的，所以它在不在都合法：推理端按 session 实际输入
    # 名过滤喂法（onnx_engine.infer），在就喂、不在就不喂。
    expected = ["phone", "phone_lengths", "sid", "noise"]
    if if_f0 == 1:
        expected += ["pitch", "sine_waves_ext"]
    ignored = {"nsff0"}
    missing = [n for n in expected if n not in names]
    if missing:
        raise RuntimeError(
            "导出的图缺少输入 %s：推理端不会喂它，转换会静默出错"
            % ", ".join(missing)
        )
    extra = sorted(names - set(expected) - ignored)
    if extra:
        raise RuntimeError(
            "导出的图多出输入 %s：推理端不喂它，ORT 会直接抛 Invalid input name"
            % ", ".join(extra)
        )

    wrapper = SynthF0Wrapper(net_g) if if_f0 == 1 else SynthNoF0Wrapper(net_g)
    worst = 0.0
    # 64 帧是导出时 trace 用的长度，100 帧用来验证动态轴真的生效
    for T in (64, 100):
        torch.manual_seed(1234)
        args, feed = _dummy_inputs(
            T, version, if_f0, inter_channels, upp, sampling_rate, names
        )
        with torch.no_grad():
            ref = wrapper(*args)[0].numpy()
        got = sess.run(["audio"], feed)[0]
        if ref.shape != got.shape:
            raise RuntimeError(
                "导出结果形状不一致：PyTorch %s vs ONNX %s（%d 帧）"
                % (ref.shape, got.shape, T)
            )
        peak = max(1e-9, float(np.abs(ref).max()))
        rel = float(np.abs(ref - got).max()) / peak
        worst = max(worst, rel)
        if rel > thred:
            raise RuntimeError(
                "导出结果与 PyTorch 偏差过大（%d 帧相对误差 %.2f%% > %.0f%%）"
                % (T, rel * 100, thred * 100)
            )
    return worst


def export_synthesizer(pth_path, out_dir, opset=OP_SET, progress=None, verify=True):
    """导出 RVC Synthesizer（VITS 变体）推理模型。

    输入: phone [1, T, C] float32, phone_lengths [1] int64, sid [1] int64,
          noise [1, inter_channels, T] float32
          有 f0 模型另含 pitch [1, T] int64, nsff0 [1, T] float32,
          sine_waves_ext [1, T*upp, 1] float32（SineGen 输出，图外 float64 算好）
    输出: audio [1, 1, samples] float32

    Args:
        progress: 可选回调 progress(pct: int, msg: str)，导出过程分阶段打点。
        verify: 导出后用 ORT 实跑并与 PyTorch 比对，不一致就抛异常。

    Returns:
        dict(path, version, f0, size, max_rel_error)
    """
    from infer.lib.infer_pack.models import (
        SynthesizerTrnMs256NSFsid,
        SynthesizerTrnMs256NSFsid_nono,
        SynthesizerTrnMs768NSFsid,
        SynthesizerTrnMs768NSFsid_nono,
    )

    # 放在最前面：缺 onnx 时与其把权重读完、网络建好才炸，不如立刻装。
    ensure_onnx(progress)

    _progress(progress, 5, "读取权重 %s" % os.path.basename(pth_path))
    cpt = torch.load(pth_path, map_location=torch.device("cpu"))
    cpt["config"][-3] = cpt["weight"]["emb_g.weight"].shape[0]
    if_f0 = cpt.get("f0", 1)
    version = cpt.get("version", "v1")
    # 无 f0 分支拿不到 SineGen.sampling_rate（Generator 没有 m_source），
    # 只能从 config 尾部取采样率。cpt 下面会被 del 掉，所以先取。
    cpt_cfg_sr = int(cpt["config"][-1]) if cpt["config"] else 0

    klass = {
        ("v1", 1): SynthesizerTrnMs256NSFsid,
        ("v1", 0): SynthesizerTrnMs256NSFsid_nono,
        ("v2", 1): SynthesizerTrnMs768NSFsid,
        ("v2", 0): SynthesizerTrnMs768NSFsid_nono,
    }[(version, if_f0)]

    _progress(progress, 20, "构建网络（%s，f0=%d）" % (version, if_f0))
    net_g = klass(*cpt["config"], is_half=False)
    del net_g.enc_q
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval().float()
    # 权重已经灌进 net_g，checkpoint 立刻释放：下面还要建一份 ONNX protobuf
    # （v2 40k 约 105MB），留着 cpt 会让峰值再叠一层。
    del cpt
    gc.collect()

    # noise 的形状必须和 enc_p 出来的 m_p 完全一致：[b, inter_channels, t]。
    # 直接问 net_g 拿，比按 config 下标猜稳（各版本 config 顺序可能不同）。
    inter_channels = net_g.inter_channels
    # dec 的采样上采样总倍数：T 帧 → T*upp 个采样。
    # 有 f0 的 GeneratorNSF 自己带 upp；无 f0 的 Generator 没有该属性，
    # 但两个解码器的 upsample_rates 都来自 Synthesizer 的同名字段。
    upp = getattr(net_g.dec, "upp", None) or math.prod(net_g.upsample_rates)
    # SineGen.sampling_rate 就是解码器的采样率（GeneratorNSF 用 sr 建的 m_source）。
    # GeneratorNSF 自己不保存 sr，所以直接问 SineGen 实例拿。
    # 无 f0 的 dec 是 Generator，没有 m_source —— 只有 f0 路径才需要这个值，
    # 无 f0 分支的 _dummy_inputs 根本不用它，但照样不能让它抛 AttributeError。
    if if_f0 == 1:
        sampling_rate = int(net_g.dec.m_source.l_sin_gen.sampling_rate)
    else:
        sampling_rate = int(cpt_cfg_sr) if cpt_cfg_sr else 40000
    args, _ = _dummy_inputs(64, version, if_f0, inter_channels, upp, sampling_rate)
    if if_f0 == 1:
        wrapper = SynthF0Wrapper(net_g)
        input_names = [
            "phone", "phone_lengths", "pitch", "nsff0", "sid",
            "noise", "sine_waves_ext",
        ]
        dynamic_axes = {
            "phone": {1: "frames"},
            "pitch": {1: "frames"},
            "nsff0": {1: "frames"},
            "noise": {2: "frames"},
            "sine_waves_ext": {1: "samples"},
            "audio": {2: "samples"},
        }
    else:
        wrapper = SynthNoF0Wrapper(net_g)
        input_names = ["phone", "phone_lengths", "sid", "noise"]
        dynamic_axes = {
            "phone": {1: "frames"},
            "noise": {2: "frames"},
            "audio": {2: "samples"},
        }

    out_name = os.path.splitext(os.path.basename(pth_path))[0] + ".onnx"
    path = os.path.join(out_dir, out_name)
    _progress(progress, 45, "导出计算图 → %s" % out_name)
    _torch_onnx_export(wrapper, args, path, input_names, dynamic_axes, opset)

    rel = None
    if verify:
        _progress(progress, 80, "校验 ONNX 与 PyTorch 一致性")
        rel = verify_synthesizer(
            net_g, path, version, if_f0, inter_channels, upp, sampling_rate
        )

    size = os.path.getsize(path)
    print("已导出: %s (version=%s, f0=%d, %.0f MB)" % (path, version, if_f0, size / 1048576))
    _progress(progress, 100, "完成 %s（%.0f MB）" % (out_name, size / 1048576))
    return {
        "path": path,
        "version": version,
        "f0": if_f0,
        "size": size,
        "max_rel_error": rel,
    }


def main():
    parser = argparse.ArgumentParser(description="导出 RVC ONNX 模型（PC 端运行）")
    parser.add_argument(
        "--model", required=True, help="RVC .pth 模型路径，如 models/kikiV1.pth"
    )
    parser.add_argument(
        "--hubert",
        default=os.path.join("assets", "hubert", "hubert_base.pt"),
        help="hubert_base.pt 路径",
    )
    parser.add_argument("--out-dir", default="onnx_out", help="ONNX 输出目录")
    parser.add_argument("--opset", type=int, default=OP_SET)
    parser.add_argument(
        "--only",
        choices=["hubert", "synth"],
        default=None,
        help="只导出部分模型（hubert 或 synth），跳过已完成的部分",
    )
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    if args.only in (None, "hubert"):
        print("== 导出 HuBERT ==")
        export_hubert(args.hubert, args.out_dir, args.opset)
    if args.only in (None, "synth"):
        print("\n== 导出 Synthesizer ==")
        export_synthesizer(args.model, args.out_dir, args.opset)
    print("\n完成。将 onnx_out 下的文件复制到手机对应位置：")
    print("  hubert_layer9.onnx / hubert_layer12.onnx -> assets/hubert/")
    print("  %s.onnx -> models/（与 .pth 同名）" % os.path.splitext(
        os.path.basename(args.model))[0])


if __name__ == "__main__":
    main()
