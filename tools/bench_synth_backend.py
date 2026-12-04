# -*- coding: utf-8 -*-
"""
Synthesizer 后端对比：PyTorch CPU vs ONNX Runtime CPU EP。

用随机权重的 SynthesizerTrnMs768NSFsid（v2 / 40kHz / f0=1）测纯计算量，
权重随机不影响耗时。目的是回答一个问题：设备的 ORT 没有 XNNPACK
（只有 AzureExecutionProvider + CPUExecutionProvider），
那把 Synthesizer 换成 ONNX 到底还有没有收益。

用法: python3 tools/bench_synth_backend.py [--frames 1000,2000,3800] [--threads 4]
"""
import argparse
import os
import sys
import time

import numpy as np
import torch

APP = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "app", "src", "main", "assets", "app"
)
sys.path.insert(0, APP)

# RVC v2 / 40kHz / 单说话人 的标准配置，与设备上「版本 v2 采样率 40000」一致
V2_40K_CONFIG = [
    1025, 12800, 192, 192, 768, 2, 6, 3, 0, "1",
    [3, 7, 11], [[1, 3, 5], [1, 3, 5], [1, 3, 5]],
    [10, 8, 2, 2], 512, [16, 16, 4, 4],
    109, 256, 40000,
]


def build_net():
    from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid

    net = SynthesizerTrnMs768NSFsid(*V2_40K_CONFIG, is_half=False)
    del net.enc_q
    net.eval().float()
    return net


class SynthF0Wrapper(torch.nn.Module):
    def __init__(self, net_g):
        super().__init__()
        self.net_g = net_g

    def forward(self, phone, phone_lengths, pitch, nsff0, sid):
        return self.net_g.infer(phone, phone_lengths, pitch, nsff0, sid)


def make_inputs(T, dim=768):
    phone = torch.randn(1, T, dim, dtype=torch.float32)
    phone_lengths = torch.tensor([T], dtype=torch.long)
    pitch = torch.randint(1, 256, (1, T), dtype=torch.long)
    nsff0 = torch.rand(1, T, dtype=torch.float32)
    sid = torch.tensor([0], dtype=torch.long)
    return phone, phone_lengths, pitch, nsff0, sid


def bench_torch(net, T, repeats):
    args = make_inputs(T)
    with torch.no_grad():
        net.infer(*args)  # 预热
        ts = []
        for _ in range(repeats):
            t0 = time.time()
            net.infer(*args)
            ts.append(time.time() - t0)
    return ts


def export(net, path, T=64):
    wrapper = SynthF0Wrapper(net)
    args = make_inputs(T)
    torch.onnx.export(
        wrapper,
        args,
        path,
        input_names=["phone", "phone_lengths", "pitch", "nsff0", "sid"],
        output_names=["audio", "x_mask"],
        dynamic_axes={
            "phone": {1: "frames"},
            "pitch": {1: "frames"},
            "nsff0": {1: "frames"},
            "audio": {2: "samples"},
        },
        opset_version=17,
        dynamo=False,
    )
    return path


def bench_ort(path, T, repeats, threads):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(
        path, sess_options=so, providers=["CPUExecutionProvider"]
    )
    phone, phone_lengths, pitch, nsff0, sid = make_inputs(T)
    feed = {
        "phone": phone.numpy(),
        "phone_lengths": phone_lengths.numpy(),
        "pitch": pitch.numpy(),
        "nsff0": nsff0.numpy(),
        "sid": sid.numpy(),
    }
    sess.run(None, feed)  # 预热
    ts = []
    for _ in range(repeats):
        t0 = time.time()
        sess.run(None, feed)
        ts.append(time.time() - t0)
    return ts, sess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", default="1000,2000,3800")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="/tmp/bench_synth")
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    frames = [int(x) for x in a.frames.split(",")]

    print(f"线程数 {a.threads}，每档跑 {a.repeats} 次取中位")
    net = build_net()
    nparam = sum(p.numel() for p in net.parameters())
    print(f"Synthesizer 参数量 {nparam/1e6:.1f}M")

    onnx_path = os.path.join(a.out, "synth_v2_40k.onnx")
    t0 = time.time()
    export(net, onnx_path)
    print(f"ONNX 导出 {time.time()-t0:.1f}s，体积 {os.path.getsize(onnx_path)/1048576:.0f} MB")

    # 精度：同一组输入对比输出
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])
    T_chk = 200
    args = make_inputs(T_chk)
    with torch.no_grad():
        pt_out = net.infer(*args)[0].numpy()
    ort_out = sess.run(None, {
        "phone": args[0].numpy(), "phone_lengths": args[1].numpy(),
        "pitch": args[2].numpy(), "nsff0": args[3].numpy(), "sid": args[4].numpy(),
    })[0]
    print(
        f"精度（{T_chk} 帧）: 形状 {pt_out.shape} vs {ort_out.shape} "
        f"最大绝对误差 {np.abs(pt_out-ort_out).max():.3e} "
        f"相对 {np.abs(pt_out-ort_out).max()/max(1e-9,np.abs(pt_out).max()):.3e}"
    )

    print()
    print(f"{'帧数':>6} {'音频时长':>8} {'PyTorch':>10} {'ORT CPU':>10} {'提速':>8}")
    for T in frames:
        pt = bench_torch(net, T, a.repeats)
        ot, _ = bench_ort(onnx_path, T, a.repeats, a.threads)
        pm, om = float(np.median(pt)), float(np.median(ot))
        print(
            f"{T:>6} {T*160/16000:>7.1f}s {pm:>9.2f}s {om:>9.2f}s {pm/om:>7.2f}x"
        )


if __name__ == "__main__":
    main()
