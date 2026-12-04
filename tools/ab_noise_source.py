#!/usr/bin/env python3
"""A/B：同一输入、同一份随机张量，PyTorch infer vs ONNX session。

目的：把「随机源统计差异」与「图/算子实现差异」分开。
做法：噪声只生成一份，两条路都喂它，输出逐样本比。
若偏差仍可闻 -> 问题在图或算子，不在随机源。
若偏差 ~0 -> 问题在随机源的具体取值（分布相同但样本不同）。

单进程、限内存：OMP/MKL/OPENBLAS 全设 1，torch.set_num_threads(1)。
用法：python3 tools/ab_noise_source.py <model.pth> <model.onnx> [frames]
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "src", "main", "assets", "app"))

import numpy as np
import torch

torch.set_num_threads(1)

import onnxruntime as ort
from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid

PTH = sys.argv[1]
ONNX = sys.argv[2]
FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 200


def load_net_g(pth):
    cpt = torch.load(pth, map_location="cpu")
    cfg = cpt["config"]
    net_g = SynthesizerTrnMs768NSFsid(
        *cfg,
        version=cpt.get("version", "v2"),
        is_half=False,
    )
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    inter = net_g.inter_channels
    upp = net_g.dec.upp
    del cpt
    return net_g, cfg, inter, upp


def main():
    net_g, cfg, inter, upp = load_net_g(PTH)
    dim = 768 if True else 256
    T = FRAMES

    # ---- 只生成一份随机量，两条路共用 ----
    phone = np.random.randn(1, T, dim).astype(np.float32)
    phone_lengths = np.array([T], dtype=np.int64)
    pitch = np.random.randint(1, 256, (1, T)).astype(np.int64)
    nsff0 = np.random.rand(1, T).astype(np.float32)
    sid = np.array([0], dtype=np.int64)
    noise = np.random.randn(1, inter, T).astype(np.float32)
    rand_ini = np.zeros((1, 1), dtype=np.float32)
    noise_source = np.random.randn(1, T * upp, 1).astype(np.float32)

    with torch.no_grad():
        ref, _, _ = net_g.infer(
            torch.from_numpy(phone),
            torch.from_numpy(phone_lengths),
            torch.from_numpy(pitch),
            torch.from_numpy(nsff0),
            torch.from_numpy(sid),
            None,
            torch.from_numpy(noise),
            torch.from_numpy(rand_ini),
            torch.from_numpy(noise_source),
        )
    ref = ref[0, 0].numpy()

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
    got = sess.run(["audio"], {
        "phone": phone,
        "phone_lengths": phone_lengths,
        "pitch": pitch,
        "nsff0": nsff0,
        "sid": sid,
        "noise": noise,
        "rand_ini": rand_ini,
        "noise_source": noise_source,
    })[0][0, 0]

    n = min(len(ref), len(got))
    ref, got = ref[:n], got[:n]
    peak = max(1e-9, float(np.abs(ref).max()))
    ad = np.abs(ref - got)
    print(f"frames={T} upp={upp} inter={inter} samples={n}")
    print(f"  ref peak={peak:.6f} rms={np.sqrt((ref**2).mean()):.6f}")
    print(f"  got peak={float(np.abs(got).max()):.6f} rms={np.sqrt((got**2).mean()):.6f}")
    print(f"  max|diff|={ad.max():.6f}  rel={ad.max()/peak*100:.4f}%")
    print(f"  mean|diff|={ad.mean():.6f}  p99={np.percentile(ad,99):.6f}  p99.9={np.percentile(ad,99.9):.6f}")

    # 逐帧看误差分布：如果是某一层数值漂移，会全段均匀；
    # 如果是高频抖动，误差应集中在高频段。
    seg = min(4000, n)
    sp_ref = np.abs(np.fft.rfft(ref[:seg] * np.hanning(seg)))
    sp_err = np.abs(np.fft.rfft((ref[:seg] - got[:seg]) * np.hanning(seg)))
    f = np.fft.rfftfreq(seg, 1 / 40000)
    tot = sp_ref.sum() + 1e-12
    lo = sp_err[f < 2000].sum() / tot
    mid = sp_err[(f >= 2000) & (f < 8000)].sum() / tot
    hi = sp_err[f >= 8000].sum() / tot
    print(f"  误差频段占比: <2k={lo:.5f}  2k-8k={mid:.5f}  >8k={hi:.5f}")

    # 相关性：1.0 表示波形形状一致只差幅度/相位
    corr = float(np.corrcoef(ref, got)[0, 1])
    print(f"  相关系数={corr:.6f}")


if __name__ == "__main__":
    main()
