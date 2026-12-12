from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass(slots=True)
class AudioAnalysisResult:
    available: bool
    n_seconds: int
    features: dict[str, np.ndarray]
    confidence_per_sec: np.ndarray
    voiced_ratio: float
    mean_f0_hz: float
    note: str = ""


def _empty_audio(n_seconds: int, note: str) -> AudioAnalysisResult:
    zeros = lambda: np.zeros(n_seconds, dtype=np.float64)
    return AudioAnalysisResult(
        available=False,
        n_seconds=n_seconds,
        features={
            "f0_mean": zeros(),
            "f0_std": zeros(),
            "jitter_pct": zeros(),
            "shimmer_pct": zeros(),
            "energy_db": zeros(),
            "pause_ratio": zeros(),
            "speech_rate": zeros(),
        },
        confidence_per_sec=zeros(),
        voiced_ratio=0.0,
        mean_f0_hz=0.0,
        note=note,
    )


def _yin_f0_frame(
    frame: np.ndarray,
    sr: int,
    fmin: float = 75.0,
    fmax: float = 400.0,
    threshold: float = 0.15,
) -> float:
    """Estimate fundamental frequency (Hz) on a single frame via YIN CMNDF with parabolic interpolation."""
    n = frame.size
    tau_min = max(2, int(sr / fmax))
    tau_max = min(n // 2 - 1, int(sr / fmin))
    if tau_max <= tau_min + 2:
        return float("nan")

    x = frame.astype(np.float64, copy=False)
    x = x - float(np.mean(x))
    w_len = n - tau_max
    if w_len < tau_max:
        return float("nan")

    x0 = x[:w_len]
    cs = np.empty(n + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(x * x, out=cs[1:])

    e0 = cs[w_len] - cs[0]
    if e0 < 1e-10:
        return float("nan")

    # Vectorized autocorrelation via FFT for fast O(N log N) difference function
    n_fft = 1 << int(math.ceil(math.log2(n + w_len)))
    fx = np.fft.rfft(x, n=n_fft)
    fx0 = np.fft.rfft(x0, n=n_fft)
    ac_full = np.fft.irfft(fx * np.conj(fx0), n=n_fft)
    ac = ac_full[: tau_max + 1]

    taus = np.arange(0, tau_max + 1, dtype=np.int32)
    e_tau = cs[w_len + taus] - cs[taus]
    diff = np.maximum(0.0, e0 + e_tau - 2.0 * ac)
    diff[0] = 0.0

    cmndf = np.ones(tau_max + 1, dtype=np.float64)
    running = np.cumsum(diff[1:])
    nonzero = running > 1e-12
    idx_1 = np.arange(1, tau_max + 1, dtype=np.float64)
    cmndf[1:] = np.where(nonzero, diff[1:] * idx_1 / np.where(nonzero, running, 1.0), 1.0)

    # First local minimum below YIN threshold avoids half/double pitch octave errors
    chosen_tau = -1
    tau = tau_min
    while tau <= tau_max:
        if cmndf[tau] < threshold:
            while tau + 1 <= tau_max and cmndf[tau + 1] < cmndf[tau]:
                tau += 1
            chosen_tau = tau
            break
        tau += 1

    if chosen_tau < 0:
        sub = cmndf[tau_min : tau_max + 1]
        rel = int(np.argmin(sub))
        if float(sub[rel]) < 0.28:
            chosen_tau = tau_min + rel
        else:
            return float("nan")

    # Parabolic refinement around chosen_tau
    refined_tau = float(chosen_tau)
    if tau_min < chosen_tau < tau_max:
        y0 = float(cmndf[chosen_tau - 1])
        y1 = float(cmndf[chosen_tau])
        y2 = float(cmndf[chosen_tau + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 <= delta <= 0.5:
                refined_tau += delta

    f0 = float(sr) / refined_tau
    if fmin <= f0 <= fmax:
        return f0
    return float("nan")


def _median_smooth_voiced(f0: np.ndarray) -> np.ndarray:
    out = f0.copy()
    n = f0.size
    for i in range(1, n - 1):
        if np.isfinite(f0[i - 1]) and np.isfinite(f0[i]) and np.isfinite(f0[i + 1]):
            out[i] = float(np.median(f0[i - 1 : i + 2]))
    return out


def _refine_peak_index(arr: np.ndarray, idx: int) -> float:
    if 0 < idx < arr.size - 1:
        y0, y1, y2 = float(arr[idx - 1]), float(arr[idx]), float(arr[idx + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 <= delta <= 0.5:
                return float(idx) + delta
    return float(idx)


def _estimate_cycle_jitter_shimmer(seg: np.ndarray, sr: int, f0_hz: float) -> tuple[float, float]:
    """Compute cycle-to-cycle local jitter (%) and shimmer (%) guided by YIN pitch period."""
    if not np.isfinite(f0_hz) or f0_hz <= 0.0 or seg.size < 16:
        return float("nan"), float("nan")
    period = float(sr) / float(f0_hz)
    if seg.size < int(round(3.2 * period)):
        return float("nan"), float("nan")

    first_end = min(seg.size, max(3, int(round(1.25 * period))))
    cur = int(np.argmax(seg[:first_end]))
    peaks_raw = [cur]
    peaks_ref = [_refine_peak_index(seg, cur)]

    min_step = max(2, int(round(0.75 * period)))
    max_step = max(min_step + 1, int(round(1.25 * period)))
    while cur + min_step < seg.size:
        lo = cur + min_step
        hi = min(seg.size, cur + max_step + 1)
        if hi - lo < 2:
            break
        nxt = lo + int(np.argmax(seg[lo:hi]))
        peaks_raw.append(nxt)
        peaks_ref.append(_refine_peak_index(seg, nxt))
        cur = nxt

    cycle_periods: list[float] = []
    cycle_amps: list[float] = []
    for k in range(len(peaks_raw) - 1):
        dt = peaks_ref[k + 1] - peaks_ref[k]
        if 0.65 * period <= dt <= 1.35 * period:
            cycle_periods.append(dt)
            c_slice = seg[peaks_raw[k] : peaks_raw[k + 1] + 1]
            if c_slice.size >= 3:
                cycle_amps.append(float(np.max(c_slice) - np.min(c_slice)))

    if len(cycle_periods) < 3 or len(cycle_amps) < 3:
        return float("nan"), float("nan")

    p_arr = np.asarray(cycle_periods, dtype=np.float64)
    a_arr = np.asarray(cycle_amps, dtype=np.float64)
    mean_p = float(np.mean(p_arr))
    mean_a = float(np.mean(a_arr))
    if mean_p <= 1e-6 or mean_a <= 1e-8:
        return float("nan"), float("nan")

    jit = float(np.clip(100.0 * np.mean(np.abs(np.diff(p_arr))) / mean_p, 0.0, 25.0))
    shim = float(np.clip(100.0 * np.mean(np.abs(np.diff(a_arr))) / mean_a, 0.0, 50.0))
    return jit, shim


def analyze_audio(
    samples: np.ndarray,
    sample_rate: int,
    duration_sec: float,
) -> AudioAnalysisResult:
    """Extract paralinguistic vocal stress features using 65Hz HPF, adaptive VAD, and YIN CMNDF F0."""
    n_seconds = max(1, int(math.ceil(max(float(duration_sec), 1.0))))
    arr = np.asarray(samples, dtype=np.float64).reshape(-1)
    if arr.size == 0 or sample_rate < 4000:
        return _empty_audio(n_seconds, "无有效音频采样，语音副语言声学模态已降级。")

    peak_amp = float(np.max(np.abs(arr)))
    if peak_amp < 1e-4:
        return _empty_audio(n_seconds, "音轨近乎完全静音，语音副语言声学模态已自动降级。")

    # 2nd-order 65Hz Butterworth high-pass filter removes mains hum and rumble
    sos = signal.butter(2, 65.0, btype="highpass", fs=sample_rate, output="sos")
    if arr.size > 32:
        filtered = signal.sosfiltfilt(sos, arr)
    else:
        filtered = arr

    frame_len = max(64, int(round(0.040 * sample_rate)))
    hop_len = max(32, int(round(0.020 * sample_rate)))
    if filtered.size < frame_len:
        return _empty_audio(n_seconds, "音频时长过短，无法提取声学帧特征。")

    n_frames = 1 + (filtered.size - frame_len) // hop_len
    frame_times = (np.arange(n_frames, dtype=np.float64) * hop_len + 0.5 * frame_len) / float(sample_rate)

    rms = np.empty(n_frames, dtype=np.float64)
    for idx in range(n_frames):
        s0 = idx * hop_len
        seg = filtered[s0 : s0 + frame_len]
        rms[idx] = math.sqrt(float(np.mean(seg * seg)))

    rms_db = 20.0 * np.log10(rms + 1e-8)
    noise_floor = float(np.percentile(rms_db, 15))
    max_db = float(np.max(rms_db))
    vad_thresh = max(-45.0, noise_floor + 8.0)
    # Prevent continuous-speech recordings with little silence from cutting out valid speech
    if max_db > -42.0:
        vad_thresh = min(vad_thresh, max(-38.0, max_db - 12.0))

    active_mask = rms_db >= vad_thresh
    if int(np.count_nonzero(active_mask)) < 3:
        return _empty_audio(n_seconds, "未检测到足够的有效人声片段，声学模态已降级。")

    # YIN F0 estimation on active speech frames
    f0_raw = np.full(n_frames, np.nan, dtype=np.float64)
    for idx in np.flatnonzero(active_mask):
        s0 = int(idx) * hop_len
        f0_raw[idx] = _yin_f0_frame(filtered[s0 : s0 + frame_len], sr=sample_rate)

    f0_smooth = _median_smooth_voiced(f0_raw)
    voiced_mask = np.isfinite(f0_smooth)

    # Cycle-to-cycle jitter (%) and shimmer (%) over 60ms local pitch-guided windows
    jitter_frames = np.full(n_frames, np.nan, dtype=np.float64)
    shimmer_frames = np.full(n_frames, np.nan, dtype=np.float64)
    ext_half = max(frame_len // 2, int(round(0.030 * sample_rate)))
    for i in range(n_frames):
        if not voiced_mask[i]:
            continue
        center = i * hop_len + frame_len // 2
        w0 = max(0, center - ext_half)
        w1 = min(filtered.size, center + ext_half)
        jit_c, shim_c = _estimate_cycle_jitter_shimmer(filtered[w0:w1], sample_rate, float(f0_smooth[i]))
        if np.isfinite(jit_c) and np.isfinite(shim_c):
            jitter_frames[i] = jit_c
            shimmer_frames[i] = shim_c
        elif i > 0 and voiced_mask[i - 1]:
            ratio = f0_smooth[i] / f0_smooth[i - 1]
            if 0.70 <= ratio <= 1.40:
                t0 = 1.0 / f0_smooth[i - 1]
                t1 = 1.0 / f0_smooth[i]
                jitter_frames[i] = 100.0 * abs(t1 - t0) / (0.5 * (t0 + t1))
                a0 = rms[i - 1]
                a1 = rms[i]
                shimmer_frames[i] = 100.0 * abs(a1 - a0) / (0.5 * (a0 + a1) + 1e-8)

    # Syllable rate envelope peaks (2s sliding window)
    env_kernel = np.hanning(5)
    env_kernel /= np.sum(env_kernel)
    rms_smooth = np.convolve(rms, env_kernel, mode="same") if n_frames >= 5 else rms
    peak_height = 10.0 ** (vad_thresh / 20.0)
    min_syl_dist = max(2, int(round(0.12 / 0.020)))
    syl_peaks, _ = signal.find_peaks(rms_smooth, height=peak_height, distance=min_syl_dist, prominence=peak_height * 0.25)
    syl_peak_times = frame_times[syl_peaks]

    f0_mean_sec = np.full(n_seconds, np.nan, dtype=np.float64)
    f0_std_sec = np.full(n_seconds, np.nan, dtype=np.float64)
    jitter_sec = np.full(n_seconds, np.nan, dtype=np.float64)
    shimmer_sec = np.full(n_seconds, np.nan, dtype=np.float64)
    energy_sec = np.full(n_seconds, noise_floor, dtype=np.float64)
    pause_sec = np.zeros(n_seconds, dtype=np.float64)
    rate_sec = np.zeros(n_seconds, dtype=np.float64)
    conf_sec = np.zeros(n_seconds, dtype=np.float64)

    for s in range(n_seconds):
        in_sec = (frame_times >= float(s)) & (frame_times < float(s + 1))
        total_in_sec = int(np.count_nonzero(in_sec))
        if total_in_sec == 0:
            continue

        act_in_sec = in_sec & active_mask
        act_ratio = float(np.count_nonzero(act_in_sec)) / float(total_in_sec)

        # Windowed speech-turn context [s - 1.0, s + 2.0] for intra-turn pause ratio and speech rate
        in_win = (frame_times >= max(0.0, float(s) - 1.0)) & (frame_times < min(duration_sec, float(s) + 2.0))
        win_total = int(np.count_nonzero(in_win))
        win_act = int(np.count_nonzero(in_win & active_mask))
        win_span = max(1.0, min(duration_sec, float(s) + 2.0) - max(0.0, float(s) - 1.0))

        if win_act > 0 and win_total > 0:
            pause_sec[s] = float(win_total - win_act) / float(win_total)
            syl_cnt = int(
                np.count_nonzero(
                    (syl_peak_times >= max(0.0, float(s) - 1.0))
                    & (syl_peak_times < min(duration_sec, float(s) + 2.0))
                )
            )
            rate_sec[s] = syl_cnt / win_span

        if np.any(act_in_sec):
            energy_sec[s] = float(np.mean(rms_db[act_in_sec]))

        voiced_in_sec = in_sec & voiced_mask
        if np.any(voiced_in_sec):
            vals = f0_smooth[voiced_in_sec]
            f0_mean_sec[s] = float(np.mean(vals))
            f0_std_sec[s] = float(np.std(vals))

        jit_in_sec = in_sec & np.isfinite(jitter_frames)
        if np.any(jit_in_sec):
            jitter_sec[s] = float(np.mean(jitter_frames[jit_in_sec]))

        shim_in_sec = in_sec & np.isfinite(shimmer_frames)
        if np.any(shim_in_sec):
            shimmer_sec[s] = float(np.mean(shimmer_frames[shim_in_sec]))

        voiced_ratio_s = float(np.count_nonzero(voiced_in_sec)) / float(total_in_sec)
        # Confidence driven by active speech presence (non-zero in turns with pauses too)
        if act_ratio > 0.0:
            conf_sec[s] = float(np.clip(max(act_ratio * 1.5, voiced_ratio_s * 1.8, 0.35), 0.0, 1.0))
        elif win_act > 0 and pause_sec[s] < 0.92:
            # Intra-turn pause second still carries hesitation timing signal at modest confidence
            conf_sec[s] = 0.25

    voiced_total = float(np.count_nonzero(voiced_mask)) / float(max(1, n_frames))
    valid_f0 = f0_smooth[voiced_mask]
    mean_f0 = float(np.mean(valid_f0)) if valid_f0.size > 0 else 0.0

    # Keep silent/pause seconds at 0.0 instead of interpolating voiced pitch/jitter across pauses
    f0_mean_filled = np.where(np.isfinite(f0_mean_sec), f0_mean_sec, 0.0)
    f0_std_filled = np.where(np.isfinite(f0_std_sec), f0_std_sec, 0.0)
    jitter_filled = np.where(np.isfinite(jitter_sec), jitter_sec, 0.0)
    shimmer_filled = np.where(np.isfinite(shimmer_sec), shimmer_sec, 0.0)

    return AudioAnalysisResult(
        available=True,
        n_seconds=n_seconds,
        features={
            "f0_mean": f0_mean_filled,
            "f0_std": f0_std_filled,
            "jitter_pct": jitter_filled,
            "shimmer_pct": shimmer_filled,
            "energy_db": energy_sec,
            "pause_ratio": pause_sec,
            "speech_rate": rate_sec,
        },
        confidence_per_sec=conf_sec,
        voiced_ratio=voiced_total,
        mean_f0_hz=mean_f0,
    )


class AudioAnalyzer:
    """Wrapper class for paralinguistic vocal stress analysis."""

    def analyze(
        self,
        samples: np.ndarray,
        sample_rate: int,
        duration_sec: float,
    ) -> AudioAnalysisResult:
        return analyze_audio(samples=samples, sample_rate=sample_rate, duration_sec=duration_sec)
