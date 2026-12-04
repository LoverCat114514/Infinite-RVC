#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""逐阶段对比 SineGen 在 PyTorch 与 ONNX Runtime 下的中间张量，定位数值分叉起点。

用法（构建机单进程）：
    python3 tools/ab_sinegen.py [frames] [f32|f64|both]

只读诊断脚本：不 import、不修改 infer/lib/infer_pack/models.py。
把 SineGen.forward 的算法在本文件里独立复刻一份，并把每个中间量都作为
额外输出返回，这样导出后的 ONNX 图能吐出与 PyTorch 完全对应的中间量，
逐元素比对就能看出是哪一步开始分叉。

为什么不用 forward hook：hook 抓不到函数内部的局部变量，只能抓输入输出。
为什么不用「原模型 + hook」：原模型的 SineGen.forward 只返回 3 个量，
中间量出不来。要抓中间量就必须把算法复刻一份，这是只读诊断的最小代价。

f64 模式验证候选修法：把第一次 cumsum 与 *upp 提到 float64，
看 ORT 是否接受 double 的 CumSum / Resize(linear) / Mod，
以及 %1 之后的相位是否与 PyTorch 对齐。
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
torch.manual_seed(1234)

SAMP_RATE = 40000
UPP = 400
SINE_AMP = 0.1
NOISE_STD = 0.003


class SineGenProbe(torch.nn.Module):
    """SineGen.forward 的逐行复刻，额外返回全部中间量。

    use_f64=True 时把 cumsum#1 与 *upp 放到 float64 里做（候选修法）。
    """

    def __init__(self, harmonic_num=0, use_f64=False):
        super().__init__()
        self.harmonic_num = harmonic_num
        self.dim = harmonic_num + 1
        self.sine_amp = SINE_AMP
        self.noise_std = NOISE_STD
        self.sampling_rate = SAMP_RATE
        self.voiced_threshold = 0
        self.use_f64 = use_f64

    def forward(self, f0, rand_ini, noise):
        # 与 models.py 的 SineGen.forward 逐行对应，只把 in-place 改成非 in-place
        f0 = f0[:, None].transpose(1, 2)
        f0_buf = torch.zeros(f0.shape[0], f0.shape[1], self.dim, device=f0.device)
        f0_buf[:, :, 0] = f0[:, :, 0]
        for idx in range(self.harmonic_num):
            f0_buf[:, :, idx + 1] = f0_buf[:, :, 0] * (idx + 2)
        rad_values = (f0_buf / self.sampling_rate) % 1
        rand_ini = rand_ini.clone()
        rand_ini[:, 0] = 0
        rad_values = rad_values.clone()
        rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini

        # --- 候选分叉点 A：第一次 cumsum ---
        if self.use_f64:
            tmp_over_one = torch.cumsum(rad_values.double(), 1)
        else:
            tmp_over_one = torch.cumsum(rad_values, 1)
        tmp_over_one_scaled = tmp_over_one * UPP
        tmp_over_one_interp = F.interpolate(
            tmp_over_one_scaled.transpose(2, 1),
            scale_factor=float(UPP),
            mode="linear",
            align_corners=True,
        ).transpose(2, 1)
        rad_values_interp = F.interpolate(
            rad_values.transpose(2, 1), scale_factor=float(UPP), mode="nearest"
        ).transpose(2, 1)
        # --- 候选分叉点 B：% 1 会把累加误差变成相位差 ---
        tmp_over_one_mod = tmp_over_one_interp % 1
        tmp_over_one_idx = (
            tmp_over_one_mod[:, 1:, :] - tmp_over_one_mod[:, :-1, :]
        ) < 0
        cumsum_shift = torch.zeros_like(rad_values_interp)
        cumsum_shift[:, 1:, :] = tmp_over_one_idx * -1.0
        # --- 候选分叉点 C：第二次 cumsum（154 万元素）---
        sine_phase = torch.cumsum(rad_values_interp + cumsum_shift, dim=1) * 2 * torch.pi
        sine_waves = torch.sin(sine_phase)
        sine_waves = sine_waves * self.sine_amp
        uv = torch.ones_like(f0)
        uv = uv * (f0 > self.voiced_threshold)
        uv = F.interpolate(
            uv.transpose(2, 1), scale_factor=float(UPP), mode="nearest"
        ).transpose(2, 1)
        noise_amp = uv * self.noise_std + (1 - uv) * self.sine_amp / 3
        noise_scaled = noise_amp * noise
        out = sine_waves * uv + noise_scaled
        return (
            out,
            rad_values,          # 0 累加前，形状 [1,T,1]
            tmp_over_one,        # 1 第一次 cumsum 后
            tmp_over_one_scaled, # 2 *upp
            tmp_over_one_interp, # 3 线性插值后 [1,T*upp,1]
            rad_values_interp,   # 4 最近邻插值后
            tmp_over_one_mod,    # 5 %1 之后
            cumsum_shift,        # 6 跳变补偿
            sine_phase,          # 7 第二次 cumsum 后 *2pi
            sine_waves,          # 8
            uv,                  # 9
            noise_scaled,        # 10
        )


NAMES = [
    "out", "rad_values", "tmp_over_one(cumsum#1)", "tmp_over_one*upp",
    "tmp_over_one(linear插值)", "rad_values(nearest插值)", "tmp_over_one(%1)",
    "cumsum_shift", "sine_phase(cumsum#2*2pi)", "sine_waves", "uv", "noise_scaled",
]


def make_f0(frames):
    """接近真实人声的 F0：100~800Hz，带滑音与若干清音段（f0=0）。"""
    t = np.arange(frames, dtype=np.float64) / 16000.0  # 16k 帧率
    base = 180.0 + 120.0 * np.sin(2 * np.pi * 0.7 * t) + 40.0 * np.sin(2 * np.pi * 3.1 * t)
    base = np.clip(base, 100.0, 800.0)
    rng = np.random.default_rng(7)
    pos = 0
    while pos < frames:
        seg = int(rng.integers(frames // 6, frames // 3))
        pos += seg
        gap = int(rng.integers(frames // 40, frames // 20))
        base[pos:pos + gap] = 0.0
        pos += gap
    return base.astype(np.float32)


def report(idx, a, b):
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    peak = max(1e-9, float(np.abs(a).max()))
    d = np.abs(a - b)
    rel = float(d.max()) / peak
    bad = int((d > 1e-4).sum())
    flag = "  <<< 分叉" if rel > 1e-4 else ""
    print("  [%2d] %-28s len=%-8d max|diff|=%.3e  rel=%9.5f%%  超差元素=%d/%d%s"
          % (idx, NAMES[idx], n, float(d.max()), rel * 100, bad, n, flag))
    return rel


def export_probe(net, f0, rand_ini, noise, onnx_path):
    n_out = 12
    dyn = {}
    for i in range(n_out):
        if i in (1, 2, 3):
            dyn["o%d" % i] = {1: "frames"}
        else:
            dyn["o%d" % i] = {1: "samples"}
    kwargs = dict(
        input_names=["f0", "rand_ini", "noise"],
        output_names=["o%d" % i for i in range(n_out)],
        dynamic_axes=dict(f0={1: "frames"}, noise={1: "samples"}, **dyn),
        opset_version=17,
    )
    try:
        torch.onnx.export(net, (f0, rand_ini, noise), onnx_path, dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(net, (f0, rand_ini, noise), onnx_path, **kwargs)
    return onnx_path


def run_mode(frames, f0, rand_ini, noise, use_f64):
    tag = "f64" if use_f64 else "f32"
    print("\n" + "=" * 72)
    print("模式 %s：cumsum#1 用 %s" % (tag, "float64" if use_f64 else "float32"))
    print("=" * 72)

    net = SineGenProbe(use_f64=use_f64).eval()
    with torch.no_grad():
        ref = net(f0, rand_ini, noise)
    print("PyTorch 完成，%d 个输出；dtype: %s"
          % (len(ref), [str(t.dtype).replace("torch.", "") for t in ref]))

    onnx_path = "/tmp/ab_sinegen_%s.onnx" % tag
    try:
        export_probe(net, f0, rand_ini, noise, onnx_path)
    except Exception as exc:
        print("导出失败: %s: %s" % (type(exc).__name__, exc))
        return None
    print("导出 %s  %.2f MB" % (onnx_path, os.path.getsize(onnx_path) / 1e6))

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    try:
        sess = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
    except Exception as exc:
        print("ORT 建 session 失败: %s: %s" % (type(exc).__name__, exc))
        return None
    try:
        got = sess.run(None, {
            "f0": f0.numpy(), "rand_ini": rand_ini.numpy(), "noise": noise.numpy(),
        })
    except Exception as exc:
        print("ORT 推理失败: %s: %s" % (type(exc).__name__, exc))
        return None
    print("ORT 完成，%d 个输出" % len(got))

    print("\n--- 逐阶段对比（相对误差 = max|diff| / 该量自身峰值）---")
    rels = {}
    for i in range(len(ref)):
        rels[NAMES[i]] = report(i, ref[i].numpy(), got[i])

    print("\n--- 关键量首个超差位置与分位数 ---")
    for i in (1, 3, 6, 7, 8, 9):
        a = np.asarray(ref[i].numpy(), dtype=np.float64).ravel()
        b = np.asarray(got[i], dtype=np.float64).ravel()
        n = min(len(a), len(b))
        d = np.abs(a[:n] - b[:n])
        first = int(np.argmax(d > 1e-4)) if (d > 1e-4).any() else -1
        print("  %-28s 首个超差=%s/%d  p50=%.3e p99=%.3e p99.9=%.3e"
              % (NAMES[i], first if first >= 0 else "无", n,
                 float(np.percentile(d, 50)), float(np.percentile(d, 99)),
                 float(np.percentile(d, 99.9))))

    out_rel = rels["out"]
    print("\n>>> %s 结论：out 相对误差 %.5f%%  %s"
          % (tag, out_rel * 100, "可接受" if out_rel < 0.05 else "仍分叉"))
    return out_rel


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 3858
    mode = sys.argv[2] if len(sys.argv) > 2 else "both"
    print("frames=%d  upp=%d  采样率=%d  目标样本数=%d"
          % (frames, UPP, SAMP_RATE, frames * UPP))

    f0 = torch.from_numpy(make_f0(frames))[None, :]
    samples = frames * UPP
    rand_ini = torch.zeros(1, 1, dtype=torch.float32)
    noise = torch.randn(1, samples, 1, dtype=torch.float32)
    print("F0 统计: min=%.1f max=%.1f 清音帧=%d/%d"
          % (float(f0.min()), float(f0.max()), int((f0 <= 0).sum()), frames))

    results = {}
    if mode in ("f32", "both"):
        results["f32"] = run_mode(frames, f0, rand_ini, noise, False)
    if mode in ("f64", "both"):
        results["f64"] = run_mode(frames, f0, rand_ini, noise, True)

    print("\n" + "#" * 72)
    for k, v in results.items():
        if v is None:
            print("# %s: 未能跑完" % k)
        else:
            print("# %s: out 相对误差 %.5f%%" % (k, v * 100))
    print("#" * 72)


if __name__ == "__main__":
    main()
