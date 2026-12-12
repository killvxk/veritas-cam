from __future__ import annotations

import numpy as np

from veritas.analyzers.audio import analyze_audio


def test_yin_audio_tracks_pitch_increase_jitter_and_pauses_without_octave_jumps() -> None:
    sr = 16000
    duration_sec = 12.0
    total = int(sr * duration_sec)
    t = np.arange(total, dtype=np.float64) / float(sr)
    sig = np.zeros(total, dtype=np.float64)

    # First 6 seconds: steady 140 Hz harmonic speech with minimal pause
    calm_mask = (t >= 0.25) & (t < 5.75)
    p1 = 2.0 * np.pi * 140.0 * t[calm_mask]
    sig[calm_mask] = 0.45 * np.sin(p1) + 0.24 * np.sin(2.0 * p1) + 0.12 * np.sin(3.0 * p1)

    # Second 6 seconds: 210 Hz with rapid frequency/amplitude micro-perturbation and hesitation gaps
    for seg_start in (6.5, 8.3, 10.1):
        m = (t >= seg_start) & (t < seg_start + 0.85)
        tt = t[m] - seg_start
        f0_inst = 210.0 + 17.0 * np.sin(2.0 * np.pi * 12.0 * tt)
        ph = 2.0 * np.pi * np.cumsum(f0_inst) / float(sr)
        shimmer = 1.0 + 0.18 * np.sin(2.0 * np.pi * 15.0 * tt)
        sig[m] = shimmer * (0.45 * np.sin(ph) + 0.25 * np.sin(2.0 * ph) + 0.10 * np.sin(3.0 * ph))

    res = analyze_audio(sig.astype(np.float32), sample_rate=sr, duration_sec=duration_sec)
    assert res.available is True

    f0_calm = float(np.median(res.features["f0_mean"][1:5]))
    f0_stress = float(np.median(res.features["f0_mean"][7:11]))
    jitter_calm = float(np.mean(res.features["jitter_pct"][1:5]))
    jitter_stress = float(np.mean(res.features["jitter_pct"][7:11]))
    pause_calm = float(np.mean(res.features["pause_ratio"][1:5]))
    pause_stress = float(np.mean(res.features["pause_ratio"][7:11]))

    assert abs(f0_calm - 140.0) < 6.0
    assert abs(f0_stress - 210.0) < 12.0
    assert f0_stress > f0_calm + 50.0
    assert jitter_stress > jitter_calm + 1.0
    assert pause_stress > pause_calm + 0.15


def test_silent_audio_returns_unavailable() -> None:
    silent = np.zeros(16000 * 4, dtype=np.float32)
    res = analyze_audio(silent, sample_rate=16000, duration_sec=4.0)
    assert res.available is False
    assert float(np.max(res.confidence_per_sec)) == 0.0


def test_audio_pause_seconds_not_interpolated_with_fake_f0() -> None:
    sr = 16000
    duration_sec = 8.0
    t = np.arange(int(sr * duration_sec), dtype=np.float64) / float(sr)
    sig = np.zeros_like(t)
    m = (t >= 0.2) & (t < 3.5)
    p = 2.0 * np.pi * 150.0 * t[m]
    sig[m] = 0.4 * np.sin(p) + 0.2 * np.sin(2.0 * p)

    res = analyze_audio(sig.astype(np.float32), sample_rate=sr, duration_sec=duration_sec)
    assert res.available is True
    assert float(res.features["f0_mean"][1]) > 140.0
    # Trailing silent seconds must stay 0.0 instead of being interpolated
    assert float(res.features["f0_mean"][5]) == 0.0
    assert float(res.features["jitter_pct"][6]) == 0.0
