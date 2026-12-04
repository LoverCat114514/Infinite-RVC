#!/usr/bin/env python3
"""对比两个转换结果 WAV：判断差异是全局相位漂移还是局部爆音。

单进程、只读、不加载任何模型。
用法：python3 tools/compare_wavs.py <a.wav> <b.wav>
"""
import sys
import wave

import numpy as np

A, B = sys.argv[1], sys.argv[2]


def load(p):
    w = wave.open(p, "rb")
    sr = w.getframerate()
    ch = w.getnchannels()
    n = w.getnframes()
    d = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        d = d.reshape(-1, ch).mean(axis=1)
    w.close()
    return d, sr


def main():
    a, sra = load(A)
    b, srb = load(B)
    print(f"A: {len(a)} samples @{sra}Hz  peak={np.abs(a).max():.4f} rms={np.sqrt((a**2).mean()):.4f}")
    print(f"B: {len(b)} samples @{srb}Hz  peak={np.abs(b).max():.4f} rms={np.sqrt((b**2).mean()):.4f}")
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]

    peak = max(1e-9, float(np.abs(a).max()))
    d = np.abs(a - b)
    print(f"\n整体: max|diff|={d.max():.6f} rel={d.max()/peak*100:.3f}% "
          f"mean={d.mean():.6f} p99={np.percentile(d,99):.6f} p99.9={np.percentile(d,99.9):.6f}")
    print(f"相关系数={np.corrcoef(a, b)[0,1]:.6f}")

    # 逐秒：相关系数 + 差异幅度。相位漂移会表现为全段相关性都低；
    # 局部爆音只在个别秒崩。
    sr = sra
    win = sr
    print("\n每秒明细（只列相关 < 0.90 或 rel > 5% 的秒）:")
    bad = 0
    rows = []
    for i in range(0, n - win + 1, win):
        sa, sb = a[i:i + win], b[i:i + win]
        pk = max(1e-9, float(np.abs(sa).max()))
        dd = np.abs(sa - sb)
        c = float(np.corrcoef(sa, sb)[0, 1]) if dd.max() > 0 else 1.0
        rel = dd.max() / pk * 100
        rows.append((i / sr, c, rel))
        if c < 0.90 or rel > 5.0:
            bad += 1
            print(f"  {i/sr:6.1f}s  corr={c:.4f}  rel={rel:7.3f}%")
    cs = np.array([r[1] for r in rows])
    rs = np.array([r[2] for r in rows])
    print(f"\n共 {len(rows)} 秒，异常 {bad} 秒")
    print(f"corr: min={cs.min():.4f} median={np.median(cs):.4f} max={cs.max():.4f}")
    print(f"rel%: min={rs.min():.3f} median={np.median(rs):.3f} max={rs.max():.3f}")

    # 高频能量对比：电音表现为 >8kHz 占比系统性偏高
    def hf(x):
        seg = min(len(x), 4000)
        sp = np.abs(np.fft.rfft(x[:seg] * np.hanning(seg)))
        f = np.fft.rfftfreq(seg, 1 / sr)
        return sp[f >= 8000].sum() / (sp.sum() + 1e-12)

    ha = np.array([hf(a[i:i + win]) for i in range(0, n - win + 1, win)])
    hb = np.array([hf(b[i:i + win]) for i in range(0, n - win + 1, win)])
    print(f"\n>8kHz 能量占比  A: median={np.median(ha):.4f} max={ha.max():.4f}")
    print(f">8kHz 能量占比  B: median={np.median(hb):.4f} max={hb.max():.4f}")
    print(f"差值(A-B): median={np.median(ha-hb):+.4f}  "
          f"最大偏离={np.abs(ha-hb).max():.4f} 出现在第 {int(np.argmax(np.abs(ha-hb)))} 秒")

    # 相邻样本跳变（爆音/不连续）
    def jumps(x):
        return np.where(np.abs(np.diff(x)) > 0.5)[0]
    ja, jb = jumps(a), jumps(b)
    print(f"\n>0.5 的跳变  A: {len(ja)} 处  B: {len(jb)} 处")
    if len(ja):
        print("  A 位置(秒):", np.round(ja[:12] / sr, 3))
    if len(jb):
        print("  B 位置(秒):", np.round(jb[:12] / sr, 3))


if __name__ == "__main__":
    main()
