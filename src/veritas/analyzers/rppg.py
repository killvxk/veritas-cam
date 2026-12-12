from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import interpolate, signal


@dataclass(slots=True)
class RPPGAnalysisResult:
    available: bool
    n_seconds: int
    bpm_per_sec: np.ndarray
    hrv_rmssd_per_sec: np.ndarray
    snr_db_per_sec: np.ndarray
    confidence_per_sec: np.ndarray
    mean_bpm: float
    mean_rmssd_ms: float
    mean_snr_db: float
    note: str = ""


def _empty_rppg(n_seconds: int, note: str) -> RPPGAnalysisResult:
    zeros = np.zeros(n_seconds, dtype=np.float64)
    return RPPGAnalysisResult(
        available=False,
        n_seconds=n_seconds,
        bpm_per_sec=zeros.copy(),
        hrv_rmssd_per_sec=zeros.copy(),
        snr_db_per_sec=zeros.copy(),
        confidence_per_sec=zeros.copy(),
        mean_bpm=0.0,
        mean_rmssd_ms=0.0,
        mean_snr_db=0.0,
        note=note,
    )


def _pos_projection(rgb_uniform: np.ndarray, fs: float, gap_mask: np.ndarray) -> np.ndarray:
    """Plane-Orthogonal-to-Skin (POS) algorithm from Wang et al., IEEE TBME 2016."""
    n = rgb_uniform.shape[0]
    win_len = max(16, int(round(1.6 * fs)))
    if n < win_len:
        return np.zeros(n, dtype=np.float64)

    proj = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]], dtype=np.float64)
    pulse = np.zeros(n, dtype=np.float64)
    counts = np.zeros(n, dtype=np.float64)

    for start in range(0, n - win_len + 1):
        end = start + win_len
        if float(np.mean(gap_mask[start:end])) > 0.30:
            continue
        c_win = rgb_uniform[start:end].T  # (3, win_len)
        mean_c = np.mean(c_win, axis=1, keepdims=True)
        c_norm = c_win / (mean_c + 1e-8)
        s_mat = proj @ c_norm
        std_s0 = float(np.std(s_mat[0]))
        std_s1 = float(np.std(s_mat[1]))
        alpha = std_s0 / (std_s1 + 1e-8)
        h_win = s_mat[0] + alpha * s_mat[1]
        h_win = h_win - float(np.mean(h_win))
        pulse[start:end] += h_win
        counts[start:end] += 1.0

    valid = counts > 0
    pulse[valid] /= counts[valid]
    return pulse


def _estimate_window_bpm_snr(seg: np.ndarray, fs: float) -> tuple[float, float]:
    n = seg.size
    if n < 16 or float(np.std(seg)) < 1e-9:
        return 0.0, -20.0

    win = np.hanning(n)
    windowed = (seg - float(np.mean(seg))) * win
    n_fft = max(1024, 1 << int(math.ceil(math.log2(max(n * 4, 1024)))))
    spec = np.fft.rfft(windowed, n=n_fft)
    psd = (spec.real * spec.real + spec.imag * spec.imag)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)

    search_mask = (freqs >= 0.75) & (freqs <= 2.80)
    if not np.any(search_mask):
        return 0.0, -20.0

    search_indices = np.flatnonzero(search_mask)
    rel_peak = int(np.argmax(psd[search_indices]))
    peak_idx = int(search_indices[rel_peak])

    # Parabolic frequency refinement around peak bin
    peak_freq = float(freqs[peak_idx])
    if 0 < peak_idx < psd.size - 1:
        y0, y1, y2 = float(psd[peak_idx - 1]), float(psd[peak_idx]), float(psd[peak_idx + 1])
        denom = (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-12:
            delta = 0.5 * (y0 - y2) / denom
            if -0.5 <= delta <= 0.5:
                peak_freq = float(freqs[peak_idx] + delta * (freqs[1] - freqs[0]))

    sig_mask = np.abs(freqs - peak_freq) <= 0.15
    band_mask = (freqs >= 0.50) & (freqs <= 4.00) & (~sig_mask)
    sig_power = float(np.sum(psd[sig_mask]))
    noise_power = float(np.sum(psd[band_mask]))
    snr_db = 10.0 * math.log10((sig_power + 1e-12) / (noise_power + 1e-12))
    return peak_freq * 60.0, snr_db


def _estimate_hrv_rmssd_ms(seg_100hz: np.ndarray, fs_hrv: float = 100.0) -> float | None:
    if seg_100hz.size < int(4.0 * fs_hrv):
        return None
    std_val = float(np.std(seg_100hz))
    if std_val < 1e-8:
        return None
    norm_sig = (seg_100hz - float(np.mean(seg_100hz))) / std_val
    min_dist = int(round(0.35 * fs_hrv))
    peaks, _ = signal.find_peaks(norm_sig, distance=min_dist, prominence=0.35)
    if peaks.size < 4:
        return None

    ibis = np.diff(peaks) / fs_hrv
    valid_ibis = ibis[(ibis >= 0.35) & (ibis <= 1.40)]
    if valid_ibis.size < 3:
        return None
    med_ibi = float(np.median(valid_ibis))
    clean_ibis = valid_ibis[np.abs(valid_ibis - med_ibi) <= 0.35 * med_ibi]
    if clean_ibis.size < 3:
        return None

    diffs_ms = np.diff(clean_ibis) * 1000.0
    if diffs_ms.size == 0:
        return None
    return float(np.sqrt(np.mean(diffs_ms * diffs_ms)))


def analyze_rppg(
    skin_rgb: np.ndarray,
    timestamps_sec: np.ndarray,
    duration_sec: float,
    fps: float,
    valid_mask: np.ndarray | None = None,
) -> RPPGAnalysisResult:
    """Extract non-contact heart rate (BPM) and 100Hz-upsampled HRV RMSSD via POS rPPG."""
    n_seconds = max(1, int(math.ceil(max(float(duration_sec), 1.0))))
    rgb = np.asarray(skin_rgb, dtype=np.float64)
    ts = np.asarray(timestamps_sec, dtype=np.float64)

    if rgb.ndim != 2 or rgb.shape[1] != 3 or rgb.shape[0] != ts.size or ts.size == 0:
        return _empty_rppg(n_seconds, "皮肤 ROI 色彩序列为空，无法提取非接触脉搏信号。")

    if valid_mask is None:
        mask = np.all(np.isfinite(rgb), axis=1) & np.isfinite(ts)
    else:
        mask = np.asarray(valid_mask, dtype=bool) & np.all(np.isfinite(rgb), axis=1) & np.isfinite(ts)

    valid_ratio = float(np.count_nonzero(mask)) / float(max(1, ts.size))
    if valid_ratio < 0.50:
        return _empty_rppg(
            n_seconds,
            f"有效人脸皮肤 ROI 帧占比仅 {valid_ratio * 100:.1f}%，低于 50% 要求，rPPG 模态已降级。",
        )

    v_ts = ts[mask]
    v_rgb = rgb[mask]
    # Ensure strictly increasing timestamps for interpolation
    order = np.argsort(v_ts)
    v_ts = v_ts[order]
    v_rgb = v_rgb[order]
    unique_mask = np.concatenate(([True], np.diff(v_ts) > 1e-5))
    v_ts = v_ts[unique_mask]
    v_rgb = v_rgb[unique_mask]

    effective_span = float(v_ts[-1] - v_ts[0]) if v_ts.size >= 2 else 0.0
    effective_fps = float(fps) if fps > 0 else ((v_ts.size - 1) / max(effective_span, 1e-3))

    if duration_sec < 6.0 or effective_span < 5.5:
        return _empty_rppg(
            n_seconds,
            f"有效连续时长不足 6 秒（当前 {effective_span:.1f} 秒），无法稳定估计心率谱。",
        )
    if effective_fps < 12.0:
        return _empty_rppg(
            n_seconds,
            f"平均有效帧率仅 {effective_fps:.1f} fps，低于 12 fps 生理脉搏采样下限，rPPG 模态已降级。",
        )

    fs = float(min(max(effective_fps, 15.0), 30.0))
    t_start = float(v_ts[0])
    t_end = float(v_ts[-1])
    t_uniform = np.arange(t_start, t_end, 1.0 / fs, dtype=np.float64)
    if t_uniform.size < int(5.0 * fs):
        return _empty_rppg(n_seconds, "重采样后的有效脉搏序列过短，无法完成频谱分析。")

    # Identify prolonged face-loss gaps > 1.0s
    gap_mask = np.zeros(t_uniform.size, dtype=bool)
    dt_gaps = np.diff(v_ts)
    for idx in np.flatnonzero(dt_gaps > 1.0):
        g_start = v_ts[idx]
        g_end = v_ts[idx + 1]
        gap_mask |= (t_uniform > g_start) & (t_uniform < g_end)

    rgb_uniform = np.empty((t_uniform.size, 3), dtype=np.float64)
    for ch in range(3):
        rgb_uniform[:, ch] = np.interp(t_uniform, v_ts, v_rgb[:, ch])

    pulse_raw = _pos_projection(rgb_uniform, fs=fs, gap_mask=gap_mask)
    if float(np.std(pulse_raw)) < 1e-10:
        return _empty_rppg(n_seconds, "POS 投影脉搏信号无有效波动，可能视频画面静态或过度压缩。")

    # 4th-order zero-phase Butterworth bandpass 0.7 - 3.0 Hz
    sos = signal.butter(4, [0.7, 3.0], btype="bandpass", fs=fs, output="sos")
    try:
        pulse_filt = signal.sosfiltfilt(sos, pulse_raw)
    except ValueError:
        pulse_filt = pulse_raw

    # Upsample filtered pulse to 100Hz via cubic spline for sub-frame HRV precision
    fs_hrv = 100.0
    t_100 = np.arange(t_start, t_end, 1.0 / fs_hrv, dtype=np.float64)
    spline = interpolate.CubicSpline(t_uniform, pulse_filt)
    pulse_100 = spline(t_100)

    bpm_arr = np.full(n_seconds, np.nan, dtype=np.float64)
    rmssd_arr = np.full(n_seconds, np.nan, dtype=np.float64)
    snr_arr = np.full(n_seconds, -10.0, dtype=np.float64)
    conf_arr = np.zeros(n_seconds, dtype=np.float64)

    win_bpm = min(8.0, effective_span)
    win_hrv = min(10.0, effective_span)

    for s in range(n_seconds):
        tc = float(s) + 0.5
        w0 = tc - win_bpm * 0.5
        w1 = tc + win_bpm * 0.5
        is_boundary = False
        if w0 < t_start:
            w0 = t_start
            w1 = min(t_end, t_start + win_bpm)
            is_boundary = True
        elif w1 > t_end:
            w1 = t_end
            w0 = max(t_start, t_end - win_bpm)
            is_boundary = True

        i0 = int(np.searchsorted(t_uniform, w0, side="left"))
        i1 = int(np.searchsorted(t_uniform, w1, side="right"))
        if i1 - i0 < int(3.0 * fs) or float(np.mean(gap_mask[i0:i1])) > 0.35:
            conf_arr[s] = 0.0
            continue

        bpm, snr_db = _estimate_window_bpm_snr(pulse_filt[i0:i1], fs=fs)
        bpm_arr[s] = bpm
        snr_arr[s] = snr_db

        # Map SNR (dB) to confidence [0, 1]; pure white noise sits around -6 to -1 dB
        raw_conf = float(np.clip((snr_db + 1.0) / 8.5, 0.0, 1.0))
        if is_boundary:
            raw_conf *= 0.88
        conf_arr[s] = raw_conf

        if snr_db > 1.5:
            h0 = tc - win_hrv * 0.5
            h1 = tc + win_hrv * 0.5
            if h0 < t_start:
                h0 = t_start
                h1 = min(t_end, t_start + win_hrv)
            elif h1 > t_end:
                h1 = t_end
                h0 = max(t_start, t_end - win_hrv)
            hi0 = int(np.searchsorted(t_uniform, h0, side="left"))
            hi1 = int(np.searchsorted(t_uniform, h1, side="right"))
            if hi1 > hi0 and float(np.mean(gap_mask[hi0:hi1])) <= 0.20:
                j0 = int(np.searchsorted(t_100, h0, side="left"))
                j1 = int(np.searchsorted(t_100, h1, side="right"))
                rmssd = _estimate_hrv_rmssd_ms(pulse_100[j0:j1], fs_hrv=fs_hrv)
                if rmssd is not None:
                    rmssd_arr[s] = rmssd

    # Fill missing BPM / RMSSD via interpolation for continuity (confidence stays accurate)
    valid_bpm = np.flatnonzero(np.isfinite(bpm_arr))
    if valid_bpm.size == 0:
        return _empty_rppg(n_seconds, "未能从皮肤信号中提取有效心率主峰。")
    if valid_bpm.size < n_seconds:
        bpm_arr = np.interp(np.arange(n_seconds), valid_bpm, bpm_arr[valid_bpm])

    valid_hrv = np.flatnonzero(np.isfinite(rmssd_arr))
    if valid_hrv.size > 0:
        mean_rmssd = float(np.mean(rmssd_arr[valid_hrv]))
        rmssd_arr = np.where(np.isfinite(rmssd_arr), rmssd_arr, 0.0)
    else:
        rmssd_arr = np.zeros(n_seconds, dtype=np.float64)
        mean_rmssd = 0.0

    mean_conf = float(np.mean(conf_arr))
    mean_snr = float(np.mean(snr_arr))
    mean_bpm = float(np.mean(bpm_arr))

    return RPPGAnalysisResult(
        available=True,
        n_seconds=n_seconds,
        bpm_per_sec=bpm_arr,
        hrv_rmssd_per_sec=rmssd_arr,
        snr_db_per_sec=snr_arr,
        confidence_per_sec=conf_arr,
        mean_bpm=mean_bpm,
        mean_rmssd_ms=mean_rmssd,
        mean_snr_db=mean_snr,
        note="" if mean_conf >= 0.25 else "rPPG 脉搏信噪比较低，在融合评分中已自动降低权重。",
    )


class RPPGAnalyzer:
    """Wrapper class for POS non-contact heart rate and HRV analysis."""

    def analyze(
        self,
        skin_rgb: np.ndarray,
        timestamps_sec: np.ndarray,
        duration_sec: float,
        fps: float,
        valid_mask: np.ndarray | None = None,
    ) -> RPPGAnalysisResult:
        return analyze_rppg(
            skin_rgb=skin_rgb,
            timestamps_sec=timestamps_sec,
            duration_sec=duration_sec,
            fps=fps,
            valid_mask=valid_mask,
        )
