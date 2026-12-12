from __future__ import annotations

import numpy as np

from veritas.analyzers.rppg import analyze_rppg


def test_rppg_tracks_72_to_108_bpm_with_jittered_timestamps() -> None:
    rng = np.random.default_rng(2025)
    fps = 20.0
    duration_sec = 20.0
    n = int(duration_sec * fps)

    ts = np.arange(n, dtype=np.float64) / fps + rng.uniform(-0.008, 0.008, size=n)
    ts = np.sort(np.clip(ts, 0.0, duration_sec - 0.01))

    f1 = 72.0 / 60.0
    f2 = 108.0 / 60.0
    phase = np.where(
        ts < 10.0,
        2.0 * np.pi * f1 * ts,
        2.0 * np.pi * f1 * 10.0 + 2.0 * np.pi * f2 * (ts - 10.0),
    )
    pulse = np.sin(phase)

    rgb = np.column_stack(
        [
            195.0 + 0.65 * pulse + rng.normal(0.0, 0.06, size=n),
            152.0 + 1.90 * pulse + rng.normal(0.0, 0.06, size=n),
            132.0 + 0.45 * pulse + rng.normal(0.0, 0.06, size=n),
        ]
    )

    res = analyze_rppg(rgb, ts, duration_sec=duration_sec, fps=fps)
    assert res.available is True
    assert float(np.mean(res.confidence_per_sec)) > 0.50

    bpm_calm = float(np.median(res.bpm_per_sec[1:7]))
    bpm_stress = float(np.median(res.bpm_per_sec[13:19]))
    assert abs(bpm_calm - 72.0) < 3.0
    assert abs(bpm_stress - 108.0) < 3.0


def test_rppg_pure_gaussian_white_noise_has_low_confidence() -> None:
    rng = np.random.default_rng(99)
    fps = 20.0
    duration_sec = 20.0
    n = int(duration_sec * fps)
    ts = np.arange(n, dtype=np.float64) / fps
    noise_rgb = np.column_stack(
        [
            185.0 + rng.normal(0.0, 2.5, size=n),
            148.0 + rng.normal(0.0, 2.5, size=n),
            128.0 + rng.normal(0.0, 2.5, size=n),
        ]
    )
    res = analyze_rppg(noise_rgb, ts, duration_sec=duration_sec, fps=fps)
    assert float(np.mean(res.confidence_per_sec)) < 0.25


def test_rppg_rejects_low_fps_or_short_duration() -> None:
    # Low FPS (< 12 fps)
    ts_low = np.arange(120, dtype=np.float64) / 10.0
    rgb_low = np.full((120, 3), [180.0, 150.0, 130.0])
    res_low = analyze_rppg(rgb_low, ts_low, duration_sec=12.0, fps=10.0)
    assert res_low.available is False
    assert float(np.max(res_low.confidence_per_sec)) == 0.0

    # Short duration (< 6s)
    ts_short = np.arange(90, dtype=np.float64) / 20.0
    rgb_short = np.full((90, 3), [180.0, 150.0, 130.0])
    res_short = analyze_rppg(rgb_short, ts_short, duration_sec=4.5, fps=20.0)
    assert res_short.available is False
    assert float(np.max(res_short.confidence_per_sec)) == 0.0


def test_rppg_missing_hrv_does_not_fill_35_constant_and_skips_gap_windows() -> None:
    fps = 20.0
    duration_sec = 14.0
    n = int(duration_sec * fps)
    ts = np.arange(n, dtype=np.float64) / fps
    # Pure pulse with two 2.3s face-loss gaps so BPM succeeds on local windows while every 10s HRV window exceeds 20% gap
    pulse = np.sin(2.0 * np.pi * 1.2 * ts)
    rgb = np.column_stack([195.0 + 0.6 * pulse, 152.0 + 1.8 * pulse, 132.0 + 0.4 * pulse])
    valid_mask = (ts < 4.5) | ((ts >= 6.8) & (ts < 9.5)) | (ts >= 11.8)
    res = analyze_rppg(rgb, ts, duration_sec=duration_sec, fps=fps, valid_mask=valid_mask)
    assert res.available is True
    assert res.mean_rmssd_ms == 0.0
    assert float(np.max(res.hrv_rmssd_per_sec)) == 0.0
