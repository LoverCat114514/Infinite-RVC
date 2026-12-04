import os
import sys
import traceback
import logging

logger = logging.getLogger(__name__)

from functools import lru_cache
from time import time as ttime

import faiss
import librosa
import numpy as np
# parselmouth（praat-parselmouth）是可选依赖：它是 22MB 的 C++ 源码包，
# 在手机上编译要十几分钟甚至更久，而且只有 f0_method="pm" 才会用到。
# 这里改成惰性导入 —— 缺它时 harvest / crepe / rmvpe 全部照常工作，
# 用户选了 pm 才报错，不至于让整个后端启动失败。
try:
    import parselmouth  # noqa: F401
    _PARSELMOUTH_OK = True
except Exception:  # pragma: no cover - 环境相关
    parselmouth = None
    _PARSELMOUTH_OK = False
import pyworld
import torch
import torch.nn.functional as F
import torchcrepe
from scipy import signal

now_dir = os.getcwd()
sys.path.append(now_dir)


def _thread_counts():
    """候选线程数，严格从多到少，最后一级必定是 1。

    单核机器上 n//2 会算成 0 再被 max 抬到 1，导致序列变成
    [1, 2]——线程数反而往上走，重试没意义。这里统一过滤，
    保证单调递减。
    """
    n = max(1, os.cpu_count() or 4)
    out = []
    for v in (n, n // 2, 2, 1):
        v = max(1, v)
        if v < (out[-1] if out else v + 1) or not out:
            if v not in out:
                out.append(v)
    return out


def _is_thread_pool_error(exc):
    """判断是否 PyTorch 线程池崩了。

    proot 用 ptrace 转译 syscall，clone()/futex() 被拦时
    at::parallel_for 提交的任务收不回来，promise 没 set_value，
    future.get() 就抛 std::future_error: Broken promise。
    """
    msg = str(exc)
    return (
        "Broken promise" in msg
        or "future_error" in msg
        or "std::system_error" in msg
        or "Resource temporarily unavailable" in msg
        or "pthread_create" in msg
    )


def run_with_thread_fallback(fn, what="推理"):
    """按线程数降级重试执行 fn。

    proot 下 PyTorch 多线程可能因 clone 失败抛 Broken promise，
    降线程数通常能过；单线程仍失败就把原异常抛给上层。
    注意：只有线程池类错误才重试，别的异常（比如维度不匹配）
    重试没意义，直接抛。
    """
    last = None
    counts = _thread_counts()
    for i, threads in enumerate(counts):
        try:
            torch.set_num_threads(threads)
            if i > 0:
                logger.warning("%s：降级到 %d 线程重试", what, threads)
            return fn()
        except Exception as exc:  # noqa: BLE001
            if not _is_thread_pool_error(exc):
                raise
            last = exc
            if i + 1 < len(counts):
                logger.warning(
                    "%s：%d 线程失败（%s），降级重试", what, threads, exc
                )
            else:
                logger.error(
                    "%s：单线程仍失败（%s），已无更低的线程数可降", what, exc
                )
    raise last


bh, ah = signal.butter(N=5, Wn=48, btype="high", fs=16000)


def vmrss_mb():
    """当前进程常驻内存（MB）。读不到返回 -1。

    只看 RSS，不看 Python 对象数：torch 的缓存分配器会把释放的内存留在
    进程里不还给系统，gc 之后对象数降了但 RSS 未必降。
    """
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return -1.0

# harvest 的音频暂存槽。只在 cache_harvest_f0() 这一次调用期间有内容，
# 调用结束立刻清掉（见 get_f0 的 finally）。
#
# 原来这里是一个永不清理的全局字典：每转换一条新音频就往里塞一份
# x.astype(np.double) —— float64 是 8 字节/采样，300 秒 16kHz 音频
# 就是 38MB，而且再也释放不掉。连续转换十条不同音频会累积近 400MB，
# 这正是「转换几次之后后端就被系统杀掉」的诱因之一。
_harvest_audio = {}


@lru_cache(maxsize=4)
def cache_harvest_f0(ident, fs, f0max, f0min, frame_period):
    audio = _harvest_audio[ident]
    f0, t = pyworld.harvest(
        audio,
        fs=fs,
        f0_ceil=f0max,
        f0_floor=f0min,
        frame_period=frame_period,
    )
    f0 = pyworld.stonemask(audio, f0, t, fs)
    return f0


def clear_f0_cache():
    """清空 harvest 的音频暂存槽与 F0 结果缓存。

    F0 结果本身很小（300 秒音频约 240KB），所以缓存保留、限定 4 条；
    音频副本很大，所以用完即丢。需要彻底回收时调这个。
    """
    _harvest_audio.clear()
    cache_harvest_f0.cache_clear()


def change_rms(data1, sr1, data2, sr2, rate):  # 1是输入音频，2是输出音频,rate是2的占比
    # print(data1.max(),data2.max())
    rms1 = librosa.feature.rms(
        y=data1, frame_length=sr1 // 2 * 2, hop_length=sr1 // 2
    )  # 每半秒一个点
    rms2 = librosa.feature.rms(y=data2, frame_length=sr2 // 2 * 2, hop_length=sr2 // 2)
    rms1 = torch.from_numpy(rms1)
    rms1 = F.interpolate(
        rms1.unsqueeze(0), size=data2.shape[0], mode="linear"
    ).squeeze()
    rms2 = torch.from_numpy(rms2)
    rms2 = F.interpolate(
        rms2.unsqueeze(0), size=data2.shape[0], mode="linear"
    ).squeeze()
    rms2 = torch.max(rms2, torch.zeros_like(rms2) + 1e-6)
    data2 *= (
        torch.pow(rms1, torch.tensor(1 - rate))
        * torch.pow(rms2, torch.tensor(rate - 1))
    ).numpy()
    return data2


class Pipeline(object):
    def __init__(self, tgt_sr, config):
        self.x_pad, self.x_query, self.x_center, self.x_max, self.is_half = (
            config.x_pad,
            config.x_query,
            config.x_center,
            config.x_max,
            config.is_half,
        )
        self.sr = 16000  # hubert输入采样率
        self.window = 160  # 每帧点数
        self.t_pad = self.sr * self.x_pad  # 每条前后pad时间
        self.t_pad_tgt = tgt_sr * self.x_pad
        self.t_pad2 = self.t_pad * 2
        self.t_query = self.sr * self.x_query  # 查询切点前后查询时间
        self.t_center = self.sr * self.x_center  # 查询切点位置
        self.t_max = self.sr * self.x_max  # 免查询时长阈值
        self.device = config.device

    def get_f0(
        self,
        input_audio_path,
        x,
        p_len,
        f0_up_key,
        f0_method,
        filter_radius,
        inp_f0=None,
    ):
        """音高提取入口。外面这层只负责打点，逻辑全在 _get_f0_impl。

        rmvpe 自己会在内部再拆 mel / 网络 / 解码三段（见 infer/lib/rmvpe.py），
        这里记的是四种方法统一的口径：总耗时 + RSS 变化，用来横向对比
        harvest / pm / crepe / rmvpe 的代价。
        """
        t0 = ttime()
        rss0 = vmrss_mb()
        try:
            return self._get_f0_impl(
                input_audio_path, x, p_len, f0_up_key, f0_method, filter_radius, inp_f0
            )
        finally:
            logger.info(
                "[F0] %s 音频 %.1fs 耗时 %.2fs | RSS %.0f→%.0f MB",
                f0_method,
                x.shape[0] / float(self.sr),
                ttime() - t0,
                rss0,
                vmrss_mb(),
            )

    def _get_f0_impl(
        self,
        input_audio_path,
        x,
        p_len,
        f0_up_key,
        f0_method,
        filter_radius,
        inp_f0=None,
    ):
        time_step = self.window / self.sr * 1000
        f0_min = 50
        f0_max = 1100
        f0_mel_min = 1127 * np.log(1 + f0_min / 700)
        f0_mel_max = 1127 * np.log(1 + f0_max / 700)
        if f0_method == "pm":
            if not _PARSELMOUTH_OK:
                raise RuntimeError(
                    "当前环境未安装 praat-parselmouth，无法使用 pm 音高提取方法；"
                    "请改用 harvest 或 crepe"
                )
            f0 = (
                parselmouth.Sound(x, self.sr)
                .to_pitch_ac(
                    time_step=time_step / 1000,
                    voicing_threshold=0.6,
                    pitch_floor=f0_min,
                    pitch_ceiling=f0_max,
                )
                .selected_array["frequency"]
            )
            pad_size = (p_len - len(f0) + 1) // 2
            if pad_size > 0 or p_len - len(f0) - pad_size > 0:
                f0 = np.pad(
                    f0, [[pad_size, p_len - len(f0) - pad_size]], mode="constant"
                )
        elif f0_method == "harvest":
            # 缓存键带上文件大小与修改时间：同名文件被重新导入（内容变了）
            # 时不会命中旧 F0。原来只拿路径当键，会直接返回过期结果。
            try:
                st = os.stat(input_audio_path)
                ident = (input_audio_path, st.st_size, int(st.st_mtime))
            except OSError:
                ident = (input_audio_path, 0, 0)
            _harvest_audio[ident] = x.astype(np.double)
            try:
                f0 = cache_harvest_f0(ident, self.sr, f0_max, f0_min, 10)
            finally:
                # 音频副本用完即丢。命中缓存时这里本来就是空操作，
                # 未命中时也不会让 38MB 的 float64 副本留在全局字典里。
                _harvest_audio.pop(ident, None)
            if filter_radius > 2:
                f0 = signal.medfilt(f0, 3)
        elif f0_method == "crepe":
            model = "full"
            # Pick a batch size that doesn't cause memory errors on your gpu
            batch_size = 512
            # Compute pitch using first gpu
            audio = torch.tensor(np.copy(x))[None].float()

            def _run_crepe():
                f0_local, pd_local = torchcrepe.predict(
                    audio,
                    self.sr,
                    self.window,
                    f0_min,
                    f0_max,
                    model,
                    batch_size=batch_size,
                    device=self.device,
                    return_periodicity=True,
                )
                pd_local = torchcrepe.filter.median(pd_local, 3)
                f0_local = torchcrepe.filter.mean(f0_local, 3)
                f0_local[pd_local < 0.1] = 0
                return f0_local[0].cpu().numpy()

            # crepe 是 CNN，和 rmvpe 一样会撞上 proot 下的线程池问题
            f0 = run_with_thread_fallback(_run_crepe, what="Crepe 音高提取")
        elif f0_method == "rmvpe":
            if not hasattr(self, "model_rmvpe"):
                from infer.lib.rmvpe import RMVPE

                rmvpe_path = "%s/rmvpe.pt" % os.environ["rmvpe_root"]
                logger.info("Loading rmvpe model,%s", rmvpe_path)
                # 模型构建本身就是整条链路的内存峰值点：torch.load 要把
                # 173MB 的 state_dict 读进内存，再拷进模型参数，峰值接近两倍。
                # 真机上 proot 里的 Python 一旦撞到内存天花板就是被 SIGKILL，
                # 不会抛异常、不会留 traceback，server.log 只停在上一行。
                # 所以构建也走线程降级保护，并逐步打点，死了也知道死在哪。
                def _build_rmvpe():
                    logger.info("RMVPE 构建: 开始读取权重")
                    m = RMVPE(rmvpe_path, is_half=self.is_half, device=self.device)
                    logger.info("RMVPE 构建: 权重已就绪")
                    return m

                self.model_rmvpe = run_with_thread_fallback(
                    _build_rmvpe, what="RMVPE 模型加载"
                )
                logger.info("RMVPE 构建: 完成")
            f0 = run_with_thread_fallback(
                lambda: self.model_rmvpe.infer_from_audio(x, thred=0.03),
                what="RMVPE 音高提取",
            )

            if "privateuseone" in str(self.device):  # clean ortruntime memory
                del self.model_rmvpe.model
                del self.model_rmvpe
                logger.info("Cleaning ortruntime memory")

        f0 *= pow(2, f0_up_key / 12)
        # with open("test.txt","w")as f:f.write("\n".join([str(i)for i in f0.tolist()]))
        tf0 = self.sr // self.window  # 每秒f0点数
        if inp_f0 is not None:
            delta_t = np.round(
                (inp_f0[:, 0].max() - inp_f0[:, 0].min()) * tf0 + 1
            ).astype("int16")
            replace_f0 = np.interp(
                list(range(delta_t)), inp_f0[:, 0] * 100, inp_f0[:, 1]
            )
            shape = f0[self.x_pad * tf0 : self.x_pad * tf0 + len(replace_f0)].shape[0]
            f0[self.x_pad * tf0 : self.x_pad * tf0 + len(replace_f0)] = replace_f0[
                :shape
            ]
        # with open("test_opt.txt","w")as f:f.write("\n".join([str(i)for i in f0.tolist()]))
        f0bak = f0.copy()
        f0_mel = 1127 * np.log(1 + f0 / 700)
        f0_mel[f0_mel > 0] = (f0_mel[f0_mel > 0] - f0_mel_min) * 254 / (
            f0_mel_max - f0_mel_min
        ) + 1
        f0_mel[f0_mel <= 1] = 1
        f0_mel[f0_mel > 255] = 255
        f0_coarse = np.rint(f0_mel).astype(np.int32)
        return f0_coarse, f0bak  # 1-0

    def vc_safe(self, *args, **kwargs):
        """vc() 的线程降级包装。

        推理段是逐段执行的，某段因线程池炸掉只需重跑这一段，
        已经落盘的分片不受影响。
        """
        return run_with_thread_fallback(
            lambda: self.vc(*args, **kwargs), what="语音转换"
        )

    def vc(
        self,
        model,
        net_g,
        sid,
        audio0,
        pitch,
        pitchf,
        times,
        index,
        big_npy,
        index_rate,
        version,
        protect,
    ):  # ,file_index,file_big_npy
        feats = torch.from_numpy(audio0)
        if self.is_half:
            feats = feats.half()
        else:
            feats = feats.float()
        if feats.dim() == 2:  # double channels
            feats = feats.mean(-1)
        assert feats.dim() == 1, feats.dim()
        feats = feats.view(1, -1)
        padding_mask = torch.BoolTensor(feats.shape).to(self.device).fill_(False)

        inputs = {
            "source": feats.to(self.device),
            "padding_mask": padding_mask,
            "output_layer": 9 if version == "v1" else 12,
        }
        t0 = ttime()
        with torch.no_grad():
            logits = model.extract_features(**inputs)
            feats = model.final_proj(logits[0]) if version == "v1" else logits[0]
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = feats.clone()
        if (
            not isinstance(index, type(None))
            and not isinstance(big_npy, type(None))
            and index_rate != 0
        ):
            npy = feats[0].cpu().numpy()
            if self.is_half:
                npy = npy.astype("float32")

            # _, I = index.search(npy, 1)
            # npy = big_npy[I.squeeze()]

            score, ix = index.search(npy, k=8)
            weight = np.square(1 / score)
            weight /= weight.sum(axis=1, keepdims=True)
            npy = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)

            if self.is_half:
                npy = npy.astype("float16")
            feats = (
                torch.from_numpy(npy).unsqueeze(0).to(self.device) * index_rate
                + (1 - index_rate) * feats
            )

        feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2).permute(0, 2, 1)
        if protect < 0.5 and pitch is not None and pitchf is not None:
            feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2).permute(
                0, 2, 1
            )
        t1 = ttime()
        p_len = audio0.shape[0] // self.window
        if pitch is not None and pitchf is not None:
            # ONNX 路径下 HuBERT 帧数与 f0（rmvpe/harvest 等）帧数可能相差 1 帧：
            # 例如 feats 3665 帧而 pitchf 3664 帧、且 p_len 恰好等于 3665。
            # 旧逻辑只在 feats< p_len 或 feats> p_len 时截断，这种“相等”情形
            # 两个分支都不进，长度未对齐 -> feats * pitchff 维度不匹配而崩溃。
            # 这里统一截到四者最短的公共帧数，任何长度组合都保证严格对齐。
            common = feats.shape[1]
            if protect < 0.5:
                common = min(common, feats0.shape[1])
            common = min(common, pitch.shape[1], pitchf.shape[1])
            feats = feats[:, :common]
            if protect < 0.5:
                feats0 = feats0[:, :common]
            pitch = pitch[:, :common]
            pitchf = pitchf[:, :common]
            p_len = common
        else:
            # 无 f0 场景：仅需把 feats 对齐到 p_len
            if feats.shape[1] < p_len:
                p_len = feats.shape[1]
            elif feats.shape[1] > p_len:
                feats = feats[:, :p_len]

        if protect < 0.5 and pitch is not None and pitchf is not None:
            pitchff = pitchf.clone()
            pitchff[pitchf > 0] = 1
            pitchff[pitchf < 1] = protect
            pitchff = pitchff.unsqueeze(-1)
            feats = feats * pitchff + feats0 * (1 - pitchff)
            feats = feats.to(feats0.dtype)
        p_len = torch.tensor([p_len], device=self.device).long()
        with torch.no_grad():
            hasp = pitch is not None and pitchf is not None
            arg = (feats, p_len, pitch, pitchf, sid) if hasp else (feats, p_len, sid)
            audio1 = (net_g.infer(*arg)[0][0, 0]).data.cpu().float().numpy()
            del hasp, arg
        del feats, p_len, padding_mask
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        t2 = ttime()
        times[0] += t1 - t0
        times[2] += t2 - t1
        return audio1

    def pipeline(
        self,
        model,
        net_g,
        sid,
        audio,
        input_audio_path,
        times,
        f0_up_key,
        f0_method,
        file_index,
        index_rate,
        if_f0,
        filter_radius,
        tgt_sr,
        resample_sr,
        rms_mix_rate,
        version,
        protect,
        f0_file=None,
        segment_callback=None,
    ):
        if (
            file_index != ""
            # and file_big_npy != ""
            # and os.path.exists(file_big_npy) == True
            and os.path.exists(file_index)
            and index_rate != 0
        ):
            try:
                index = faiss.read_index(file_index)
                # big_npy = np.load(file_big_npy)
                big_npy = index.reconstruct_n(0, index.ntotal)
            except:
                traceback.print_exc()
                index = big_npy = None
        else:
            index = big_npy = None
        audio = signal.filtfilt(bh, ah, audio)
        audio_pad = np.pad(audio, (self.window // 2, self.window // 2), mode="reflect")
        opt_ts = []
        if audio_pad.shape[0] > self.t_max:
            audio_sum = np.zeros_like(audio)
            for i in range(self.window):
                audio_sum += np.abs(audio_pad[i : i - self.window])
            for t in range(self.t_center, audio.shape[0], self.t_center):
                opt_ts.append(
                    t
                    - self.t_query
                    + np.where(
                        audio_sum[t - self.t_query : t + self.t_query]
                        == audio_sum[t - self.t_query : t + self.t_query].min()
                    )[0][0]
                )
        s = 0
        audio_opt = []
        t = None
        t1 = ttime()
        audio_pad = np.pad(audio, (self.t_pad, self.t_pad), mode="reflect")
        p_len = audio_pad.shape[0] // self.window
        inp_f0 = None
        if hasattr(f0_file, "name"):
            try:
                with open(f0_file.name, "r") as f:
                    lines = f.read().strip("\n").split("\n")
                inp_f0 = []
                for line in lines:
                    inp_f0.append([float(i) for i in line.split(",")])
                inp_f0 = np.array(inp_f0, dtype="float32")
            except:
                traceback.print_exc()
        sid = torch.tensor(sid, device=self.device).unsqueeze(0).long()
        pitch, pitchf = None, None
        if if_f0 == 1:
            pitch, pitchf = self.get_f0(
                input_audio_path,
                audio_pad,
                p_len,
                f0_up_key,
                f0_method,
                filter_radius,
                inp_f0,
            )
            pitch = pitch[:p_len]
            pitchf = pitchf[:p_len]
            if "mps" not in str(self.device) or "xpu" not in str(self.device):
                pitchf = pitchf.astype(np.float32)
            pitch = torch.tensor(pitch, device=self.device).unsqueeze(0).long()
            pitchf = torch.tensor(pitchf, device=self.device).unsqueeze(0).float()
        t2 = ttime()
        times[1] += t2 - t1
        for t in opt_ts:
            t = t // self.window * self.window
            if if_f0 == 1:
                seg = self.vc_safe(
                    model,
                    net_g,
                    sid,
                    audio_pad[s : t + self.t_pad2 + self.window],
                    pitch[:, s // self.window : (t + self.t_pad2) // self.window],
                    pitchf[:, s // self.window : (t + self.t_pad2) // self.window],
                    times,
                    index,
                    big_npy,
                    index_rate,
                    version,
                    protect,
                )[self.t_pad_tgt : -self.t_pad_tgt]
                audio_opt.append(seg)
                if segment_callback is not None:
                    segment_callback(seg)
            else:
                seg = self.vc_safe(
                    model,
                    net_g,
                    sid,
                    audio_pad[s : t + self.t_pad2 + self.window],
                    None,
                    None,
                    times,
                    index,
                    big_npy,
                    index_rate,
                    version,
                    protect,
                )[self.t_pad_tgt : -self.t_pad_tgt]
                audio_opt.append(seg)
                if segment_callback is not None:
                    segment_callback(seg)
            s = t
        if if_f0 == 1:
            seg = self.vc_safe(
                model,
                net_g,
                sid,
                audio_pad[t:],
                pitch[:, t // self.window :] if t is not None else pitch,
                pitchf[:, t // self.window :] if t is not None else pitchf,
                times,
                index,
                big_npy,
                index_rate,
                version,
                protect,
            )[self.t_pad_tgt : -self.t_pad_tgt]
            audio_opt.append(seg)
            if segment_callback is not None:
                segment_callback(seg)
        else:
            seg = self.vc_safe(
                model,
                net_g,
                sid,
                audio_pad[t:],
                None,
                None,
                times,
                index,
                big_npy,
                index_rate,
                version,
                protect,
            )[self.t_pad_tgt : -self.t_pad_tgt]
            audio_opt.append(seg)
            if segment_callback is not None:
                segment_callback(seg)
        audio_opt = np.concatenate(audio_opt)
        if rms_mix_rate != 1:
            audio_opt = change_rms(audio, 16000, audio_opt, tgt_sr, rms_mix_rate)
        if tgt_sr != resample_sr >= 16000:
            audio_opt = librosa.resample(
                audio_opt, orig_sr=tgt_sr, target_sr=resample_sr
            )
        audio_max = np.abs(audio_opt).max() / 0.99
        max_int16 = 32768
        if audio_max > 1:
            max_int16 /= audio_max
        audio_opt = (audio_opt * max_int16).astype(np.int16)
        del pitch, pitchf, sid
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return audio_opt
