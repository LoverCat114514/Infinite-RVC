# -*- coding: utf-8 -*-
"""
Harvest F0 缓存生命周期回归测试。

验证 2.4 的修复：
1. 音频副本用完即丢，不留在全局字典里（原来每条音频永久泄漏 38MB/300s）。
2. 缓存键带上文件大小与 mtime，内容变了不会命中旧 F0。
3. F0 结果缓存仍然有效（同一音频重复转换走缓存）。
4. 连续转换 10 条不同音频，音频暂存槽始终为空。

只依赖 numpy / pyworld / soundfile，不加载任何模型。
"""
import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app", "src", "main", "assets", "app"))

from infer.modules.vc.pipeline import (  # noqa: E402
    Pipeline,
    _harvest_audio,
    cache_harvest_f0,
    clear_f0_cache,
)

TMP = "/tmp/harvest_cache_test"
os.makedirs(TMP, exist_ok=True)


class Cfg:
    x_pad, x_query, x_center, x_max = 1, 6, 38, 41
    is_half = False
    device = "cpu"


def make_audio(path, seconds, freq):
    """写一段类人声的谐波信号。

    纯正弦波 harvest 几乎判不出有声帧（实测 501 帧里只有 2 帧），
    而且中位频率会掉到一半（八度错误）。叠几个谐波才接近真实人声。
    """
    sr = 16000
    t = np.linspace(0, seconds, int(sr * seconds), endpoint=False)
    x = np.zeros_like(t)
    for h, a in ((1, 1.0), (2, 0.5), (3, 0.33), (4, 0.25), (5, 0.2), (6, 0.16)):
        x += a * np.sin(2 * np.pi * freq * h * t)
    x = (0.25 * x / x.max()).astype(np.float32)
    sf.write(path, x, sr, subtype="PCM_16")
    return x


def rss_mb():
    with open("/proc/self/status", encoding="utf-8") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return -1.0


def main():
    pl = Pipeline(40000, Cfg())
    fails = []

    # ---- 1. 音频副本不常驻 ----
    path = os.path.join(TMP, "a.wav")
    x = make_audio(path, 5.0, 220.0)
    p_len = x.shape[0] // pl.window
    pl.get_f0(path, x, p_len, 0, "harvest", 3, None)
    if _harvest_audio:
        fails.append(f"音频副本仍留在暂存槽：{list(_harvest_audio.keys())}")
    else:
        print("[ok] 1. get_f0 返回后音频暂存槽为空")

    # ---- 2. 缓存键含 size/mtime，内容变化不命中旧值 ----
    clear_f0_cache()
    f0_first = pl.get_f0(path, x, p_len, 0, "harvest", 3, None)[1]
    x2 = make_audio(path, 5.0, 440.0)  # 同名文件，内容换成高八度
    f0_second = pl.get_f0(path, x2, p_len, 0, "harvest", 3, None)[1]
    voiced1 = f0_first[f0_first > 0]
    voiced2 = f0_second[f0_second > 0]
    if voiced1.size and voiced2.size:
        ratio = float(np.median(voiced2) / np.median(voiced1))
        if 1.8 < ratio < 2.2:
            print(f"[ok] 2. 同名文件内容变化后 F0 正确重算（中位频率比 {ratio:.2f}）")
        else:
            fails.append(f"同名文件内容变化后仍命中旧 F0（比值 {ratio:.2f}，应为 ~2.0）")
    else:
        fails.append("测试音频没有有声帧，无法判断")

    # ---- 3. 同一音频重复转换仍然命中缓存 ----
    clear_f0_cache()
    t0 = time.time()
    pl.get_f0(path, x2, p_len, 0, "harvest", 3, None)
    t_cold = time.time() - t0
    t0 = time.time()
    pl.get_f0(path, x2, p_len, 0, "harvest", 3, None)
    t_warm = time.time() - t0
    info = cache_harvest_f0.cache_info()
    if info.hits >= 1 and t_warm < t_cold:
        print(
            f"[ok] 3. 重复转换命中缓存（冷 {t_cold:.2f}s → 热 {t_warm:.2f}s，"
            f"hits={info.hits} misses={info.misses}）"
        )
    else:
        fails.append(f"缓存未生效（hits={info.hits} 冷={t_cold:.2f}s 热={t_warm:.2f}s）")

    # ---- 4. 连续 10 条不同音频：暂存槽始终为空、RSS 不累积 ----
    clear_f0_cache()
    rss_before = rss_mb()
    slot_max = 0
    for i in range(10):
        p = os.path.join(TMP, f"seq{i}.wav")
        xi = make_audio(p, 8.0, 180.0 + 20 * i)
        pl.get_f0(p, xi, xi.shape[0] // pl.window, 0, "harvest", 3, None)
        slot_max = max(slot_max, len(_harvest_audio))
    rss_after = rss_mb()
    if slot_max != 0:
        fails.append(f"连续转换中暂存槽出现残留：{slot_max} 条")
    else:
        print(f"[ok] 4a. 连续 10 条音频，暂存槽全程为空（RSS {rss_before:.0f}→{rss_after:.0f} MB）")
    # F0 缓存限定 4 条，不会随转换次数增长
    info = cache_harvest_f0.cache_info()
    if info.currsize <= 4:
        print(f"[ok] 4b. F0 缓存受 maxsize 约束（currsize={info.currsize}/4）")
    else:
        fails.append(f"F0 缓存超出 maxsize：currsize={info.currsize}")

    # ---- 5. clear_f0_cache 真的清空 ----
    clear_f0_cache()
    info = cache_harvest_f0.cache_info()
    if info.currsize == 0 and not _harvest_audio:
        print("[ok] 5. clear_f0_cache 清空缓存与暂存槽")
    else:
        fails.append(f"clear_f0_cache 未清空（currsize={info.currsize} 槽={len(_harvest_audio)}）")

    print()
    if fails:
        for f in fails:
            print(f"[FAIL] {f}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
