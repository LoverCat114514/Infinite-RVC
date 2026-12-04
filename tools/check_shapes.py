#!/usr/bin/env python3
"""只读检查：SineGen / SourceModuleHnNSF 的真实张量形状，以及 ONNX 图声明的输入形状。

目的：验证 onnx_engine.py 里 noise_source 喂 [1, T*upp, 1] 是否与
PyTorch 生产路径（pipeline.vc 只传 5 个参数、noise_source=None）一致。

不改任何文件，单进程单线程。
用法：python3 tools/check_shapes.py <model.pth> <model.onnx> [frames]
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

from infer.lib.infer_pack.models import SynthesizerTrnMs768NSFsid

PTH = sys.argv[1]
ONNX = sys.argv[2]
T = int(sys.argv[3]) if len(sys.argv) > 3 else 20


def main():
    cpt = torch.load(PTH, map_location="cpu")
    cfg = cpt["config"]
    net_g = SynthesizerTrnMs768NSFsid(*cfg, version=cpt.get("version", "v2"), is_half=False)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    inter = net_g.inter_channels
    upp = net_g.dec.upp
    del cpt

    print(f"cfg={cfg}")
    print(f"inter_channels={inter}  dec.upp={upp}  dec={type(net_g.dec).__name__}")
    print(f"SineGen.dim={net_g.dec.m_source.l_sin_gen.dim} "
          f"sine_amp={net_g.dec.m_source.l_sin_gen.sine_amp} "
          f"noise_std={net_g.dec.m_source.l_sin_gen.noise_std}")

    # ---- 1. 生产路径：pipeline.vc 只传 5 个参数 ----
    hooks = []

    def mk(name):
        def h(mod, args, out):
            def desc(x):
                return tuple(x.shape) if torch.is_tensor(x) else type(x).__name__
            if isinstance(out, tuple):
                print(f"  [{name}] in={desc(args[0])} out={[desc(o) for o in out]}")
            else:
                print(f"  [{name}] in={desc(args[0])} out={desc(out)}")
        return h

    for nm, mod in (("SourceModuleHnNSF", net_g.dec.m_source),
                    ("SineGen", net_g.dec.m_source.l_sin_gen)):
        hooks.append(mod.register_forward_hook(mk(nm)))

    dim = 768
    phone = torch.randn(1, T, dim)
    p_len = torch.tensor([T], dtype=torch.long)
    pitch = torch.randint(1, 256, (1, T))
    nsff0 = torch.rand(1, T)
    sid = torch.tensor([0], dtype=torch.long)

    print("\n== 生产路径（只传 5 个参数，noise/rand_ini/noise_source 全 None）==")
    with torch.no_grad():
        o = net_g.infer(phone, p_len, pitch, nsff0, sid)
    print(f"  输出 audio shape={tuple(o[0].shape)}  => {o[0].shape[2]} samples, "
          f"= T*upp*? -> T={T} upp={upp} T*upp={T*upp} hop={o[0].shape[2]/(T*upp):.2f}")

    # ---- 2. 显式传 [1, T*upp, 1]（onnx_engine 的喂法）----
    print("\n== 显式传 noise_source=[1, T*upp, 1]（onnx_engine.py 的喂法）==")
    ns = torch.randn(1, T * upp, 1)
    try:
        with torch.no_grad():
            o2 = net_g.infer(phone, p_len, pitch, nsff0, sid, None,
                             torch.randn(1, inter, T), torch.zeros(1, 1), ns)
        print(f"  不报错，输出 shape={tuple(o2[0].shape)}")
    except Exception as e:
        print(f"  抛异常: {type(e).__name__}: {e}")

    # ---- 3. 显式传 [1, T, upp]（按代码推出来的形状）----
    print("\n== 显式传 noise_source=[1, T, upp]（按代码推的形状）==")
    ns3 = torch.randn(1, T, upp)
    try:
        with torch.no_grad():
            o3 = net_g.infer(phone, p_len, pitch, nsff0, sid, None,
                             torch.randn(1, inter, T), torch.zeros(1, 1), ns3)
        print(f"  不报错，输出 shape={tuple(o3[0].shape)}")
    except Exception as e:
        print(f"  抛异常: {type(e).__name__}: {e}")

    for h in hooks:
        h.remove()

    # ---- 4. ONNX 图声明的输入形状 ----
    print("\n== ONNX 图声明的输入形状 ==")
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(ONNX, so, providers=["CPUExecutionProvider"])
    for i in sess.get_inputs():
        print(f"  {i.name:14s} shape={i.shape} type={i.type}")


if __name__ == "__main__":
    main()
