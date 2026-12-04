#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SineGen 参考实验：分别量 PyTorch / numpy-f64 / numpy-f32 离 float64 参考多远。

用法（构建机单进程，内存紧张时别加参数直接跑默认 T=3858）：
    python3 tools/ab_sinegen_ref.py [frames]

背景（为什么做这个实验）：
  tools/ab_sinegen.py 已定位到 PyTorch 与 ORT 在 tmp_over_one %= 1 这一行
  分叉（T=3858 时 out 相对误差 136%）。但 PyTorch 自己也是 float32，所以
  「两者差 136%」只能证明实现不同，**不能证明 ORNX 听感更差**。要判定谁错，
  必须拿一个更高精度的实现当基准，分别量两条路径离它多远。

  参考实现用 numpy float64 顺序累加：float64 在 1e5 量级的 ULP 是 1.4e-11，
  累积误差 ~1e-9，比任何有意义的阈值都小几个数量级，可以当基准。

被测对象：
  A  PyTorch SineGen.forward 现状 —— cumsum#1 已提到 float64，cumsum#2 仍
     float32（用户 m16045 明确只要求改 cumsum#1 与 *upp 两处）。
  B  onnx_engine.sine_source —— 相位移出图后的实现，全程 float64。
  C  全 float32 复刻 —— v0.0.17 及更早的 PyTorch 行为，用来看「不提 float64
     到底差多少」。

只读诊断：不修改任何生产代码。
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
APP = os.path.join(os.path.dirname(HERE), "app", "src", "main", "assets", "app")
sys.path.insert(0, APP)

torch.set_num_threads(1)

SAMP_RATE = 40000
UPP = 400
SINE_AMP = 0.1
NOISE_STD = 0.003
HARMONIC_NUM = 0


def make_f0(frames):
    """接近真实人声的 F0：100~800Hz，带滑音与若干清音段（f0=0）。

    必须用真实量级（100~800Hz）：ab_sinegen.py 里用 rand(0,1) 测出的偏差
    是被严重低估的 —— rad_values 比真实输入小两个数量级。
    """
    t = np.arange(frames, dtype=np.float64) / 16000.0
    base = 180.0 + 120.0 * np.sin(2 * np.pi * 0.7 * t) + 40.0 * np.sin(2 * np.pi * 3.1 * t)
    base = np.clip(base, 100.0, 800.0)
    rng = np.random.default_rng(7)
    pos = 0
    while pos < frames:
        pos += int(rng.integers(frames // 6, frames // 3))
        gap = int(rng.integers(frames // 40, frames // 20))
        base[pos:pos + gap] = 0.0
        pos += gap
    return base.astype(np.float32)


def reference(f0, rand_ini, noise, dtype=np.float64):
    """SineGen 的数学定义，全程用指定 dtype 顺序累加。dtype=np.float64 即参考基准。

    与 models.SineGen.forward 逐行对应，只把 in-place 改成非 in-place。
    """
    f0 = f0.astype(dtype)
    b, T = f0.shape
    dim = HARMONIC_NUM + 1
    out_len = T * UPP

    f0_buf = np.zeros((b, T, dim), dtype=dtype)
    f0_buf[:, :, 0] = f0
    for idx in range(HARMONIC_NUM):
        f0_buf[:, :, idx + 1] = f0_buf[:, :, 0] * (idx + 2)
    rad = (f0_buf / dtype(SAMP_RATE)) % dtype(1)
    ri = rand_ini.astype(dtype).copy()
    ri[:, 0] = 0
    rad[:, 0, :] = rad[:, 0, :] + ri

    tmp = np.cumsum(rad, axis=1, dtype=dtype) * dtype(UPP)

    # F.interpolate(mode="linear", align_corners=True)
    if T > 1 and out_len > 1:
        src = np.arange(out_len, dtype=np.float64) * ((T - 1) / float(out_len - 1))
        lo = np.clip(np.floor(src).astype(np.int64), 0, T - 1)
        hi = np.clip(lo + 1, 0, T - 1)
        lam = (src - np.floor(src)).astype(dtype)[None, :, None]
    else:
        lo = np.zeros(out_len, dtype=np.int64)
        hi = lo
        lam = np.zeros(out_len, dtype=dtype)[None, :, None]
    tmp = tmp[:, lo, :] * (dtype(1) - lam) + tmp[:, hi, :] * lam

    rad_up = np.repeat(rad, UPP, axis=1)
    tmp = tmp % dtype(1)
    idx = (tmp[:, 1:, :] - tmp[:, :-1, :]) < 0
    shift = np.zeros_like(rad_up)
    shift[:, 1:, :] = idx * dtype(-1)

    phase = np.cumsum(rad_up + shift, axis=1, dtype=dtype)
    sine = np.sin(phase * dtype(2) * dtype(np.pi)) * dtype(SINE_AMP)

    uv = np.repeat((f0 > 0).astype(dtype)[:, :, None], UPP, axis=1)
    amp = uv * dtype(NOISE_STD) + (dtype(1) - uv) * dtype(SINE_AMP) / dtype(3)
    out = sine * uv + amp * noise.astype(dtype)
    return out, phase


def metrics(name, ref, got):
    """报告离参考的偏差（out 波形逐元素）。"""
    ref = np.asarray(ref, dtype=np.float64).ravel()
    got = np.asarray(got, dtype=np.float64).ravel()
    n = min(len(ref), len(got))
    ref, got = ref[:n], got[:n]
    peak = max(1e-9, float(np.abs(ref).max()))
    d = np.abs(ref - got)
    rel = float(d.max()) / peak
    corr = float(np.corrcoef(ref, got)[0, 1]) if d.max() > 0 else 1.0
    print("  %-34s max|diff|=%.3e  rel=%10.5f%%  corr=%.6f  超差(>1e-4)=%d/%d"
          % (name, float(d.max()), rel * 100, corr, int((d > 1e-4).sum()), n))
    return rel


def main():
    frames = int(sys.argv[1]) if len(sys.argv) > 1 else 3858
    samples = frames * UPP
    print("frames=%d  upp=%d  采样率=%d  样本数=%d"
          % (frames, UPP, SAMP_RATE, samples))

    f0 = make_f0(frames)[None, :]
    rng = np.random.default_rng(1234)
    rand_ini = np.zeros((1, HARMONIC_NUM + 1), dtype=np.float32)
    noise = rng.standard_normal((1, samples, HARMONIC_NUM + 1)).astype(np.float32)
    print("F0: min=%.1f max=%.1f 清音帧=%d/%d"
          % (float(f0.min()), float(f0.max()), int((f0 <= 0).sum()), frames))

    print("\n" + "=" * 78)
    print("基准：numpy float64 顺序累加")
    print("=" * 78)
    ref_out, ref_phase = reference(f0, rand_ini, noise, np.float64)
    print("  参考 out 峰值=%.6f  相位量级 max=%.3e"
          % (float(np.abs(ref_out).max()), float(np.abs(ref_phase).max())))

    print("\n" + "=" * 78)
    print("被测 A：PyTorch SineGen.forward 现状（cumsum#1 f64 / cumsum#2 f32）")
    print("=" * 78)
    from infer.lib.infer_pack.models import SineGen

    gen = SineGen(SAMP_RATE, HARMONIC_NUM, SINE_AMP, NOISE_STD, 0)
    with torch.no_grad():
        pt_out, _pt_uv, _pt_noise = gen(
            torch.from_numpy(f0),
            UPP,
            rand_ini=torch.from_numpy(rand_ini),
            noise=torch.from_numpy(noise),
        )
    rel_a = metrics("PyTorch 现状", ref_out, pt_out.numpy())

    print("\n" + "=" * 78)
    print("被测 B：onnx_engine.sine_source（全程 float64，图外那条路）")
    print("=" * 78)
    from onnx_engine import sine_source

    ss = sine_source(
        f0, UPP, SAMP_RATE, rand_ini=rand_ini, noise=noise,
        harmonic_num=HARMONIC_NUM, sine_amp=SINE_AMP, noise_std=NOISE_STD,
    )
    rel_b = metrics("sine_source (f64)", ref_out, ss)

    print("\n" + "=" * 78)
    print("被测 C：全 float32 复刻（v0.0.17 及更早的行为）")
    print("=" * 78)
    f32_out, _ = reference(f0, rand_ini, noise, np.float32)
    rel_c = metrics("全 float32", ref_out, f32_out)

    print("\n" + "=" * 78)
    print("判定")
    print("=" * 78)
    print("  A PyTorch 现状      离参考 %.5f%%" % (rel_a * 100))
    print("  B sine_source f64   离参考 %.5f%%" % (rel_b * 100))
    print("  C 全 float32        离参考 %.5f%%" % (rel_c * 100))
    print()
    if rel_b < rel_a:
        print("  -> sine_source 比 PyTorch 现状更接近参考：B 的实现更准。")
    else:
        print("  -> PyTorch 现状比 sine_source 更接近参考。")
    if rel_a > 0.05:
        print("  -> A 仍超 5%%：只把 cumsum#1 提到 float64 不够，")
        print("     第二次 cumsum（%d 元素、相位量级 1e5）也是 float32，" % samples)
        print("     它的误差才是主项。")
    else:
        print("  -> A 已低于 5%%：cumsum#1 一处就够。")
    if rel_c > max(rel_a, rel_b) * 1.5:
        print("  -> C 明显最差：float32 累加确实是病根。")
    print()
    print("  A 与 B 的互差（校验能否通过）: ", end="")
    pa = np.asarray(pt_out.numpy(), dtype=np.float64).ravel()
    pb = np.asarray(ss, dtype=np.float64).ravel()
    n = min(len(pa), len(pb))
    peak = max(1e-9, float(np.abs(pa[:n]).max()))
    print("%.5f%%" % (float(np.abs(pa[:n] - pb[:n]).max()) / peak * 100))


if __name__ == "__main__":
    main()
