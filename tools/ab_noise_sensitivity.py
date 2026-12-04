#!/usr/bin/env python3
"""A/B 第二半：量化「随机源本身」对输出的影响。

同一路径（ONNX）、同一输入，只换 noise / noise_source 的取值，
看输出波形差多少。若差异远大于「同噪声下 PyTorch vs ONNX」的差异，
说明随机源的具体取值对听感影响很大；若两者同量级，说明随机源不是电音主因。

单进程、限内存：OMP/MKL/OPENBLAS 全设 1，torch.set_num_threads(1)。
用法：python3 tools/ab_noise_sensitivity.py <model.pth> <model.onnx> [frames]
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "src", "main", "assets", "app"))

import numpy as np
import onnxruntime as ort

PTH = sys.argv[1]
ONNX = sys.argv[2]
FRAMES = int(sys.argv[3]) if len(sys.argv) > 3 else 200


def stat(tag, a, b):
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    peak = max(1e-9, float(np.abs(a).max()))
    d = np.abs(a - b)
    corr = float(np.corrcoef(a, b)[0, 1]) if n > 1 else 1.0
    seg = min(4000, n)
    sp_a = np.abs(np.fft.rfft(a[:seg] * np.hanning(seg)))
    sp_d = np.abs(np.fft.rfft((a[:seg] - b[:seg]) * np.hanning(seg)))
    f = np.fft.rfftfreq(seg, 1 / 40000)
    tot = sp_a.sum() + 1e-12
    hi = sp_d[f >= 8000].sum() / tot
    print(f"{tag}: max|diff|={d.max():.6f} rel={d.max()/peak*100:.4f}% "
          f"mean={d.mean():.6f} p99.9={np.percentile(d,99.9):.6f} "
          f">8k占比={hi:.5f} corr={corr:.6f}")


def main():
    import torch
    torch.set_num_threads(1)
    from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid

    cpt = torch.load(PTH, map_location="cpu")
    cfg = cpt["config"]
    net_g = SynthesizerTrnMs768NSFsid(*cfg, version=cpt.get("version", "v2"), is_half=False)
    inter = net_g.inter_channels
    upp = net_g.dec.upp
    del cpt

    T = FRAMES
    dim = 768
    rng = np.random.RandomState(7)
    phone = rng.randn(1, T, dim).astype(np.float32)
    phone_lengths = np.array([T], dtype=np.int64)
    pitch = rng.randint(1, 256, (1, T)).astype(np.int64)
    nsff0 = rng.rand(1, T).astype(np.float32)
    sid = np.array([0], dtype=np.int64)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])

    def run(seed):
        r = np.random.RandomState(seed)
        feed = {
            "phone": phone, "phone_lengths": phone_lengths, "pitch": pitch,
            "nsff0": nsff0, "sid": sid,
            "noise": r.randn(1, inter, T).astype(np.float32),
            "rand_ini": np.zeros((1, 1), dtype=np.float32),
            "noise_source": r.randn(1, T * upp, 1).astype(np.float32),
        }
        return sess.run(["audio"], feed)[0][0, 0]

    print(f"frames={T} upp={upp} inter={inter}")
    a1, a2 = run(1), run(2)
    stat("换全部随机量      ", a1, a2)

    # 只换 noise_source（latent 噪声固定）
    r1 = np.random.RandomState(11)
    base_noise = r1.randn(1, inter, T).astype(np.float32)

    def run_ns(seed):
        r = np.random.RandomState(seed)
        return sess.run(["audio"], {
            "phone": phone, "phone_lengths": phone_lengths, "pitch": pitch,
            "nsff0": nsff0, "sid": sid, "noise": base_noise,
            "rand_ini": np.zeros((1, 1), dtype=np.float32),
            "noise_source": r.randn(1, T * upp, 1).astype(np.float32),
        })[0][0, 0]

    b1, b2 = run_ns(21), run_ns(22)
    stat("只换 noise_source ", b1, b2)

    # 只换 latent noise（SineGen 噪声固定）
    r2 = np.random.RandomState(31)
    base_ns = r2.randn(1, T * upp, 1).astype(np.float32)

    def run_lat(seed):
        r = np.random.RandomState(seed)
        return sess.run(["audio"], {
            "phone": phone, "phone_lengths": phone_lengths, "pitch": pitch,
            "nsff0": nsff0, "sid": sid,
            "noise": r.randn(1, inter, T).astype(np.float32),
            "rand_ini": np.zeros((1, 1), dtype=np.float32),
            "noise_source": base_ns,
        })[0][0, 0]

    c1, c2 = run_lat(41), run_lat(42)
    stat("只换 latent noise  ", c1, c2)


if __name__ == "__main__":
    main()
