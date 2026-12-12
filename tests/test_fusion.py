from __future__ import annotations

import numpy as np

from veritas.fusion import DeceptionScorer, RawFeatureBundle, select_auto_baseline
from veritas.models import QuestionMarker, TranscriptSegment


def _make_bundle(
    n_seconds: int = 20,
    *,
    stress_start: int = 10,
    stress_modalities: set[str] | None = None,
    rppg_stress_bpm: float = 108.0,
) -> RawFeatureBundle:
    mods = stress_modalities if stress_modalities is not None else {
        "micro_expression",
        "ocular_head",
        "rppg",
        "audio_prosody",
        "linguistic",
    }

    def _series(base: float, hi: float, active: bool) -> list[float]:
        return [hi if (active and t >= stress_start) else base for t in range(n_seconds)]

    features = {
        "micro_expression": {
            "brow_tension": _series(0.08, 0.52, "micro_expression" in mods),
            "lip_compression": _series(0.06, 0.48, "micro_expression" in mods),
            "smile_asymmetry": _series(0.05, 0.45, "micro_expression" in mods),
            "micro_impulse": _series(0.00, 0.32, "micro_expression" in mods),
        },
        "ocular_head": {
            "blink_rate": _series(18.0, 48.0, "ocular_head" in mods),
            "blink_rebound": _series(2.0, 36.0, "ocular_head" in mods),
            "gaze_aversion": _series(0.08, 0.62, "ocular_head" in mods),
            "head_angular_speed": _series(4.0, 38.0, "ocular_head" in mods),
        },
        "rppg": {
            "bpm": _series(72.0, rppg_stress_bpm, "rppg" in mods),
            "hrv_rmssd": _series(48.0, 18.0, "rppg" in mods),
        },
        "audio_prosody": {
            "f0_mean": _series(145.0, 215.0, "audio_prosody" in mods),
            "f0_std": _series(6.0, 28.0, "audio_prosody" in mods),
            "jitter_pct": _series(0.5, 3.2, "audio_prosody" in mods),
            "shimmer_pct": _series(2.0, 9.5, "audio_prosody" in mods),
            "energy_db": _series(-22.0, -11.0, "audio_prosody" in mods),
            "pause_ratio": _series(0.10, 0.55, "audio_prosody" in mods),
            "speech_rate": _series(3.2, 5.8, "audio_prosody" in mods),
        },
        "linguistic": {
            "filler_rate": _series(0.1, 2.2, "linguistic" in mods),
            "hedging_rate": _series(0.1, 2.5, "linguistic" in mods),
            "honesty_emphasis_rate": _series(0.0, 2.4, "linguistic" in mods),
            "negation_rate": _series(0.2, 2.2, "linguistic" in mods),
            "first_person_singular_rate": _series(2.5, 0.2, "linguistic" in mods),
            "response_latency": _series(0.0, 2.6, "linguistic" in mods),
            "intra_pause_rate": _series(0.0, 2.5, "linguistic" in mods),
        },
    }
    conf = {m: [0.9] * n_seconds for m in features}
    return RawFeatureBundle(
        duration_sec=float(n_seconds),
        fps=20.0,
        n_seconds=n_seconds,
        modality_available={m: True for m in features},
        modality_notes={m: "" for m in features},
        features=features,
        confidences=conf,
        transcript=[
            TranscriptSegment(id=0, start_sec=1.0, end_sec=7.0, text="我按计划完成了工作。"),
            TranscriptSegment(id=1, start_sec=11.0, end_sec=18.0, text="嗯，说实话大概也许真的没有碰过。"),
        ],
    )


def test_auto_manual_and_external_baseline_modes() -> None:
    scorer = DeceptionScorer()
    bundle = _make_bundle(n_seconds=20, stress_start=10)

    b0, b1 = select_auto_baseline(bundle, 20.0)
    assert 0.0 <= b0 < b1 <= 8.5

    rep_auto = scorer.score(bundle, baseline_mode="auto", scene_preset="standard_interview")
    assert rep_auto.baseline.mode == "auto"
    assert rep_auto.overall_score >= 65.0
    assert rep_auto.risk_level == "elevated"
    assert len(rep_auto.anomalies) >= 1

    # Manual baseline placed directly on the stress segment should drop scores on stress segment
    rep_manual = scorer.score(
        bundle,
        baseline_mode="manual_segment",
        baseline_start=10.0,
        baseline_end=18.0,
        scene_preset="standard_interview",
    )
    assert rep_manual.baseline.mode == "manual_segment"
    assert rep_manual.timeline[14].overall < 25.0

    # External calm baseline video compared against an all-stress target video
    calm_ext = _make_bundle(n_seconds=10, stress_start=99, stress_modalities=set())
    calm_ext.metadata["source_filename"] = "calm_ref.mp4"
    all_stress = _make_bundle(n_seconds=12, stress_start=0)
    rep_ext = scorer.score(
        all_stress,
        baseline_bundle=calm_ext,
        baseline_mode="external_video",
        scene_preset="standard_interview",
    )
    assert rep_ext.baseline.mode == "external_video"
    assert rep_ext.has_external_baseline is True
    assert rep_ext.overall_score >= 65.0


def test_scene_presets_weight_differences_and_synergy_vs_single_modality_damping() -> None:
    scorer = DeceptionScorer()

    # Only rPPG spikes: compressed_remote downweights rPPG (0.06 vs 0.18) -> much lower score
    rppg_only = _make_bundle(n_seconds=20, stress_start=10, stress_modalities={"rppg"})
    rep_std = scorer.score(rppg_only, scene_preset="standard_interview")
    rep_rem = scorer.score(rppg_only, scene_preset="compressed_remote")
    assert rep_rem.overall_score < rep_std.overall_score
    assert rep_rem.modalities["rppg"].weight == 0.06
    assert rep_std.modalities["rppg"].weight == 0.18

    # Single-modality spike is damped (0.85x), while 3-modality synergy receives bonus up to +10
    multi = _make_bundle(
        n_seconds=20,
        stress_start=10,
        stress_modalities={"micro_expression", "rppg", "audio_prosody"},
    )
    rep_multi = scorer.score(multi, scene_preset="standard_interview")
    assert rep_multi.timeline[15].overall > rep_std.timeline[15].overall + 25.0


def test_qa_markers_comparison_and_bundle_roundtrip_serialization() -> None:
    scorer = DeceptionScorer()
    bundle = _make_bundle(n_seconds=20, stress_start=10)

    # JSON-compatible dict roundtrip
    restored = RawFeatureBundle.from_dict(bundle.to_dict())
    assert restored.n_seconds == bundle.n_seconds
    assert np.allclose(restored.features["rppg"]["bpm"], bundle.features["rppg"]["bpm"])
    assert len(restored.transcript) == len(bundle.transcript)

    markers = [
        QuestionMarker(id="q1", label="中性日常题", kind="neutral", start_sec=0.0, end_sec=8.0),
        QuestionMarker(id="q2", label="核心关键题", kind="critical", start_sec=11.0, end_sec=19.0),
    ]
    rep = scorer.score(restored, baseline_mode="manual_segment", baseline_start=0.0, baseline_end=8.0, qa_markers=markers)
    assert len(rep.qa_comparison) == 2
    q1, q2 = rep.qa_comparison
    assert q1.label == "中性日常题"
    assert q2.label == "核心关键题"
    assert q2.avg_score > q1.avg_score + 40.0
    assert q2.delta_vs_baseline > 40.0
    assert len(q2.triggered_modalities) >= 2
    assert "说实话" in q2.transcript_excerpt


def test_modality_score_excludes_baseline_external_avg_is_real_and_pause_seconds_skip_f0() -> None:
    scorer = DeceptionScorer()
    bundle = _make_bundle(n_seconds=20, stress_start=10)

    rep = scorer.score(bundle, baseline_mode="manual_segment", baseline_start=0.0, baseline_end=8.0)
    # Modality summary score must match non-baseline evaluation window (close to stress levels, not diluted by baseline)
    assert rep.modalities["micro_expression"].score >= 60.0

    # External baseline average is computed from baseline_bundle instead of hardcoded 12.0
    calm_ext = _make_bundle(n_seconds=10, stress_start=99, stress_modalities=set())
    all_stress = _make_bundle(n_seconds=12, stress_start=0)
    rep_ext = scorer.score(all_stress, baseline_bundle=calm_ext, baseline_mode="external_video")
    assert rep_ext.baseline.baseline_avg_score < 5.0

    # Pause seconds with f0_mean == 0.0 and hrv_rmssd == 0.0 must not fabricate huge Z-scores
    pause_bundle = _make_bundle(n_seconds=12, stress_start=99, stress_modalities=set())
    for t in range(8, 12):
        pause_bundle.features["audio_prosody"]["f0_mean"][t] = 0.0
        pause_bundle.features["audio_prosody"]["f0_std"][t] = 0.0
        pause_bundle.features["audio_prosody"]["jitter_pct"][t] = 0.0
        pause_bundle.features["audio_prosody"]["shimmer_pct"][t] = 0.0
        pause_bundle.features["rppg"]["hrv_rmssd"][t] = 0.0
    rep_pause = scorer.score(pause_bundle, baseline_mode="manual_segment", baseline_start=0.0, baseline_end=6.0)
    assert rep_pause.timeline[10].f0_hz is None
    assert rep_pause.timeline[10].rppg < 15.0
    assert rep_pause.timeline[10].audio_prosody < 15.0
