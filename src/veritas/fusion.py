from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np

from veritas.config import (
    MODALITY_KEYS,
    MODALITY_LABELS,
    RISK_LABELS,
    SCENE_PRESETS,
    SCENE_PRESET_LABELS,
    SCIENTIFIC_DISCLAIMER,
)
from veritas.models import (
    AnalysisReport,
    AnomalyEvent,
    BaselineMode,
    BaselineSpec,
    FaceSelectionPolicy,
    FaceTrackSample,
    ModalitySummary,
    QuestionComparisonRow,
    QuestionMarker,
    RiskLevel,
    ScenePreset,
    TimelinePoint,
    TranscriptSegment,
)

# (direction, internal_weight, min_robust_scale)
# direction: "pos" -> increase above baseline; "neg" -> drop below baseline; "abs" -> bidirectional shift
MODALITY_FEATURE_SPECS: dict[str, dict[str, tuple[str, float, float]]] = {
    "micro_expression": {
        "brow_tension": ("pos", 0.28, 0.06),
        "lip_compression": ("pos", 0.24, 0.05),
        "smile_asymmetry": ("pos", 0.22, 0.05),
        "micro_impulse": ("pos", 0.26, 0.04),
    },
    "ocular_head": {
        "blink_rate": ("abs", 0.26, 5.0),
        "blink_rebound": ("pos", 0.26, 6.0),
        "gaze_aversion": ("pos", 0.24, 0.07),
        "head_angular_speed": ("abs", 0.24, 4.0),
    },
    "rppg": {
        "bpm": ("pos", 0.75, 4.0),
        "hrv_rmssd": ("neg", 0.25, 6.0),
    },
    "audio_prosody": {
        "f0_mean": ("pos", 0.24, 10.0),
        "f0_std": ("pos", 0.14, 4.0),
        "jitter_pct": ("pos", 0.18, 0.45),
        "shimmer_pct": ("pos", 0.12, 1.20),
        "energy_db": ("pos", 0.08, 3.0),
        "pause_ratio": ("pos", 0.14, 0.08),
        "speech_rate": ("abs", 0.10, 0.45),
    },
    "linguistic": {
        "filler_rate": ("pos", 0.18, 0.35),
        "hedging_rate": ("pos", 0.20, 0.35),
        "honesty_emphasis_rate": ("pos", 0.22, 0.30),
        "negation_rate": ("pos", 0.12, 0.40),
        "first_person_singular_rate": ("neg", 0.10, 0.45),
        "response_latency": ("pos", 0.10, 0.50),
        "intra_pause_rate": ("pos", 0.08, 0.40),
    },
}


def classify_risk(score: float) -> tuple[RiskLevel, str]:
    if score >= 65.0:
        return "elevated", RISK_LABELS["elevated"]
    if score >= 40.0:
        return "moderate", RISK_LABELS["moderate"]
    return "low", RISK_LABELS["low"]


def _as_float_list(values: Any, length: int) -> list[float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == length:
        return [float(x) if np.isfinite(x) else 0.0 for x in arr]
    if arr.size == 0:
        return [0.0] * length
    if arr.size > length:
        arr = arr[:length]
    else:
        pad = np.full(length - arr.size, arr[-1], dtype=np.float64)
        arr = np.concatenate([arr, pad])
    return [float(x) if np.isfinite(x) else 0.0 for x in arr]


@dataclass
class RawFeatureBundle:
    """Serializable 1-second aligned multimodal feature container enabling instant recalibration."""

    duration_sec: float
    fps: float
    n_seconds: int
    face_policy: FaceSelectionPolicy = "largest"
    multi_face_detected: bool = False
    modality_available: dict[str, bool] = field(default_factory=dict)
    modality_notes: dict[str, str] = field(default_factory=dict)
    features: dict[str, dict[str, list[float]]] = field(default_factory=dict)
    confidences: dict[str, list[float]] = field(default_factory=dict)
    transcript: list[TranscriptSegment] = field(default_factory=list)
    face_tracks: list[FaceTrackSample] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_sec": float(self.duration_sec),
            "fps": float(self.fps),
            "n_seconds": int(self.n_seconds),
            "face_policy": self.face_policy,
            "multi_face_detected": bool(self.multi_face_detected),
            "modality_available": {k: bool(v) for k, v in self.modality_available.items()},
            "modality_notes": {k: str(v) for k, v in self.modality_notes.items()},
            "features": {
                mod: {
                    fk: _as_float_list(fv, self.n_seconds)
                    for fk, fv in fdict.items()
                }
                for mod, fdict in self.features.items()
            },
            "confidences": {
                mod: _as_float_list(cv, self.n_seconds)
                for mod, cv in self.confidences.items()
            },
            "transcript": [seg.model_dump() for seg in self.transcript],
            "face_tracks": [ft.model_dump() for ft in self.face_tracks],
            "warnings": list(self.warnings),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RawFeatureBundle:
        n_sec = max(1, int(data["n_seconds"]))
        return cls(
            duration_sec=float(data["duration_sec"]),
            fps=float(data.get("fps", 20.0)),
            n_seconds=n_sec,
            face_policy=data.get("face_policy", "largest"),
            multi_face_detected=bool(data.get("multi_face_detected", False)),
            modality_available={k: bool(v) for k, v in data.get("modality_available", {}).items()},
            modality_notes={k: str(v) for k, v in data.get("modality_notes", {}).items()},
            features={
                mod: {fk: _as_float_list(fv, n_sec) for fk, fv in fdict.items()}
                for mod, fdict in data.get("features", {}).items()
            },
            confidences={
                mod: _as_float_list(cv, n_sec)
                for mod, cv in data.get("confidences", {}).items()
            },
            transcript=[
                TranscriptSegment.model_validate(item)
                for item in data.get("transcript", [])
            ],
            face_tracks=[
                FaceTrackSample.model_validate(item)
                for item in data.get("face_tracks", [])
            ],
            warnings=list(data.get("warnings", [])),
            metadata=dict(data.get("metadata", {})),
        )


def select_auto_baseline(bundle: RawFeatureBundle, duration_sec: float) -> tuple[float, float]:
    """Select the calmest window within the first 40% of the recording as automatic baseline."""
    dur = max(1.0, float(duration_sec))
    n_sec = max(1, bundle.n_seconds)
    if dur < 6.0 or n_sec < 6:
        return (0.0, round(max(1.0, dur * 0.5), 2))

    win_len = int(round(max(4.0, min(12.0, dur * 0.20))))
    win_len = max(2, min(win_len, n_sec))
    search_end = min(n_sec, max(win_len, int(math.ceil(dur * 0.40))))

    face_conf = np.asarray(
        bundle.confidences.get("micro_expression", [0.0] * n_sec),
        dtype=np.float64,
    )
    brow = np.asarray(
        bundle.features.get("micro_expression", {}).get("brow_tension", [0.0] * n_sec),
        dtype=np.float64,
    )
    lip = np.asarray(
        bundle.features.get("micro_expression", {}).get("lip_compression", [0.0] * n_sec),
        dtype=np.float64,
    )
    energy = np.asarray(
        bundle.features.get("audio_prosody", {}).get("energy_db", [0.0] * n_sec),
        dtype=np.float64,
    )

    def _norm(arr: np.ndarray) -> np.ndarray:
        s = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (s + 1e-6)

    brow_n = _norm(brow)
    lip_n = _norm(lip)
    energy_n = _norm(energy)

    best_s = 0
    best_cost = float("inf")
    has_visual = bool(bundle.modality_available.get("micro_expression", False))

    for s in range(0, max(1, search_end - win_len + 1)):
        e = s + win_len
        var_term = (
            float(np.var(brow_n[s:e]))
            + float(np.var(lip_n[s:e]))
            + 0.6 * float(np.var(energy_n[s:e]))
        )
        face_penalty = (1.0 - float(np.mean(face_conf[s:e]))) * (3.5 if has_visual else 0.0)
        cost = var_term + face_penalty
        if cost < best_cost:
            best_cost = cost
            best_s = s

    return (float(best_s), round(min(dur, float(best_s + win_len)), 2))


class BaselineCalibrator:
    """Computes robust per-feature median and 1.4826*MAD scales with floor protection."""

    def fit(
        self,
        source_bundle: RawFeatureBundle,
        start_sec: float | None = None,
        end_sec: float | None = None,
    ) -> dict[str, dict[str, tuple[float, float]]]:
        n = source_bundle.n_seconds
        if start_sec is None or end_sec is None:
            i0, i1 = 0, n
        else:
            i0 = max(0, min(n - 1, int(math.floor(start_sec))))
            i1 = max(i0 + 1, min(n, int(math.ceil(end_sec))))

        params: dict[str, dict[str, tuple[float, float]]] = {}
        for mod, specs in MODALITY_FEATURE_SPECS.items():
            mod_feats = source_bundle.features.get(mod, {})
            mod_conf = np.asarray(
                source_bundle.confidences.get(mod, [0.0] * n),
                dtype=np.float64,
            )[i0:i1]
            valid_idx = mod_conf > 0.10
            mod_params: dict[str, tuple[float, float]] = {}

            f0_slice = (
                np.asarray(mod_feats.get("f0_mean", [0.0] * n), dtype=np.float64)[i0:i1]
                if mod == "audio_prosody"
                else None
            )

            for fname, (_, _, min_scale) in specs.items():
                raw = np.asarray(mod_feats.get(fname, [0.0] * n), dtype=np.float64)[i0:i1]
                if mod == "audio_prosody" and f0_slice is not None and fname in (
                    "f0_mean",
                    "f0_std",
                    "jitter_pct",
                    "shimmer_pct",
                ):
                    voiced_valid = valid_idx & (f0_slice > 0.0)
                    sample = raw[voiced_valid] if np.any(voiced_valid) else (raw[valid_idx] if np.any(valid_idx) else raw)
                elif mod == "rppg" and fname == "hrv_rmssd":
                    hrv_valid = valid_idx & (raw > 0.0)
                    sample = raw[hrv_valid] if np.any(hrv_valid) else (raw[valid_idx] if np.any(valid_idx) else raw)
                else:
                    sample = raw[valid_idx] if np.any(valid_idx) else raw
                sample = sample[np.isfinite(sample)]
                if sample.size == 0:
                    mod_params[fname] = (0.0, min_scale)
                    continue
                med = float(np.median(sample))
                mad = float(np.median(np.abs(sample - med)))
                scale = max(min_scale, 1.4826 * mad)
                mod_params[fname] = (med, scale)

            params[mod] = mod_params
        return params


def _extract_transcript_excerpt(
    transcript: list[TranscriptSegment],
    start_sec: float,
    end_sec: float,
    max_chars: int = 160,
) -> str:
    parts = [
        seg.text.strip()
        for seg in transcript
        if seg.text.strip() and seg.end_sec > start_sec and seg.start_sec < end_sec
    ]
    joined = " ".join(parts).strip()
    if len(joined) > max_chars:
        return joined[: max_chars - 1].rstrip() + "…"
    return joined


class DeceptionScorer:
    """Multimodal baseline-calibrated deviation & cognitive-load scoring engine."""

    def __init__(self) -> None:
        self._calibrator = BaselineCalibrator()

    def _compute_modality_and_overall(
        self,
        bundle: RawFeatureBundle,
        baseline_params: dict[str, dict[str, tuple[float, float]]],
        base_weights: dict[str, float],
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, np.ndarray],
        dict[str, dict[str, np.ndarray]],
        np.ndarray,
        np.ndarray,
    ]:
        n = max(1, bundle.n_seconds)
        mod_scores: dict[str, np.ndarray] = {}
        mod_confs: dict[str, np.ndarray] = {}
        mod_feature_z: dict[str, dict[str, np.ndarray]] = {}

        for mod in MODALITY_KEYS:
            avail = bool(bundle.modality_available.get(mod, False))
            conf = np.asarray(bundle.confidences.get(mod, [0.0] * n), dtype=np.float64)
            conf = np.clip(conf, 0.0, 1.0)
            if not avail:
                conf = np.zeros(n, dtype=np.float64)
            mod_confs[mod] = conf

            specs = MODALITY_FEATURE_SPECS[mod]
            z_num = np.zeros(n, dtype=np.float64)
            w_den = np.zeros(n, dtype=np.float64)
            feat_z_map: dict[str, np.ndarray] = {}

            if avail:
                mod_feats = bundle.features.get(mod, {})
                f0_arr = (
                    np.asarray(mod_feats.get("f0_mean", [0.0] * n), dtype=np.float64)
                    if mod == "audio_prosody"
                    else None
                )
                for fname, (direction, weight, min_scale) in specs.items():
                    vals = np.asarray(mod_feats.get(fname, [0.0] * n), dtype=np.float64)
                    med, scale = baseline_params.get(mod, {}).get(fname, (0.0, min_scale))
                    scale = max(min_scale, scale)
                    if direction == "pos":
                        z = np.clip((vals - med) / scale, 0.0, 5.0)
                    elif direction == "neg":
                        z = np.clip((med - vals) / scale, 0.0, 5.0)
                    else:
                        z = np.clip(np.abs(vals - med) / scale, 0.0, 5.0)

                    if mod == "audio_prosody" and f0_arr is not None and fname in (
                        "f0_mean",
                        "f0_std",
                        "jitter_pct",
                        "shimmer_pct",
                    ):
                        feat_valid = (f0_arr > 0.0) & (med > 0.0)
                    elif mod == "rppg" and fname == "hrv_rmssd":
                        feat_valid = (vals > 0.0) & (med > 0.0)
                    else:
                        feat_valid = np.ones(n, dtype=bool)

                    z_masked = np.where(feat_valid, z, 0.0)
                    feat_z_map[fname] = z_masked
                    z_num += np.where(feat_valid, weight * z_masked, 0.0)
                    w_den += np.where(feat_valid, weight, 0.0)

            z_total = np.where(w_den > 1e-9, z_num / np.maximum(w_den, 1e-9), 0.0)
            score_arr = 100.0 * (1.0 - np.exp(-0.45 * z_total))
            score_arr = np.where((conf > 0.0) & (w_den > 1e-9), score_arr, 0.0)
            mod_scores[mod] = score_arr
            mod_feature_z[mod] = feat_z_map

        overall_sec = np.zeros(n, dtype=np.float64)
        overall_conf_sec = np.zeros(n, dtype=np.float64)

        for t in range(n):
            num = 0.0
            den = 0.0
            high_scores: list[float] = []
            low_high_conf_count = 0

            for mod in MODALITY_KEYS:
                c = float(mod_confs[mod][t])
                if c <= 0.0 or not bundle.modality_available.get(mod, False):
                    continue
                w = base_weights[mod] * c
                s_val = float(mod_scores[mod][t])
                num += w * s_val
                den += w
                if c >= 0.25 and s_val >= 55.0:
                    high_scores.append(s_val)
                elif c >= 0.35 and s_val < 30.0:
                    low_high_conf_count += 1

            if den > 1e-9:
                fused = num / den
                if len(high_scores) >= 2:
                    synergy_bonus = min(
                        10.0,
                        4.0 * (len(high_scores) - 1) + 0.08 * (float(np.mean(high_scores)) - 55.0),
                    )
                    fused += synergy_bonus
                elif len(high_scores) == 1 and low_high_conf_count >= 2:
                    fused *= 0.85
                overall_sec[t] = float(np.clip(fused, 0.0, 100.0))
                overall_conf_sec[t] = float(np.clip(den / max(sum(base_weights.values()), 1e-6), 0.0, 1.0))

        return mod_scores, mod_confs, mod_feature_z, overall_sec, overall_conf_sec

    def score(
        self,
        bundle: RawFeatureBundle,
        baseline_bundle: RawFeatureBundle | None = None,
        baseline_mode: BaselineMode = "auto",
        baseline_start: float | None = None,
        baseline_end: float | None = None,
        scene_preset: ScenePreset = "standard_interview",
        qa_markers: list[QuestionMarker] | None = None,
        job_id: str = "",
        title: str = "",
        created_at: str = "",
    ) -> AnalysisReport:
        n = max(1, bundle.n_seconds)
        dur = max(1.0, float(bundle.duration_sec))
        preset_key: ScenePreset = scene_preset if scene_preset in SCENE_PRESETS else "standard_interview"
        base_weights = SCENE_PRESETS[preset_key]

        # Resolve baseline priority: external_video > manual_segment > auto
        effective_mode: BaselineMode
        b_start: float | None = None
        b_end: float | None = None
        ext_name: str | None = None

        if baseline_mode == "external_video" and baseline_bundle is not None:
            effective_mode = "external_video"
            ext_name = str(baseline_bundle.metadata.get("source_filename") or "独立平静基线视频")
            baseline_params = self._calibrator.fit(baseline_bundle, None, None)
            baseline_desc = f"使用独立平静基线视频（{ext_name}，时长 {baseline_bundle.duration_sec:.1f}s）全部有效片段建立个体基线。"
        elif (
            baseline_mode == "manual_segment"
            and baseline_start is not None
            and baseline_end is not None
            and baseline_end > baseline_start
            and baseline_start < dur
        ):
            effective_mode = "manual_segment"
            b_start = round(max(0.0, float(baseline_start)), 2)
            b_end = round(min(dur, float(baseline_end)), 2)
            if b_end <= b_start:
                b_start, b_end = select_auto_baseline(bundle, dur)
                effective_mode = "auto"
                baseline_desc = f"手动基线区间无效，已自动回退至前段平稳窗口 {b_start:.1f}s - {b_end:.1f}s。"
            else:
                baseline_desc = f"手动指定基线校准区间：{b_start:.1f}s - {b_end:.1f}s。"
            baseline_params = self._calibrator.fit(bundle, b_start, b_end)
        else:
            effective_mode = "auto"
            b_start, b_end = select_auto_baseline(bundle, dur)
            baseline_params = self._calibrator.fit(bundle, b_start, b_end)
            baseline_desc = f"自动选择前段人脸最稳且波动最小的窗口 {b_start:.1f}s - {b_end:.1f}s 作为个体基线。"

        # Compute directional robust Z-scores and 0-100 scores per modality per second
        mod_scores, mod_confs, mod_feature_z, overall_sec, overall_conf_sec = (
            self._compute_modality_and_overall(bundle, baseline_params, base_weights)
        )

        # Baseline average score on target timeline (or actual calibrated baseline video average)
        non_base_mask = np.ones(n, dtype=bool)
        if effective_mode in ("auto", "manual_segment") and b_start is not None and b_end is not None:
            bi0 = max(0, min(n - 1, int(math.floor(b_start))))
            bi1 = max(bi0 + 1, min(n, int(math.ceil(b_end))))
            non_base_mask[bi0:bi1] = False
            b_slice = overall_sec[bi0:bi1]
            b_conf_slice = overall_conf_sec[bi0:bi1]
            valid_b = b_slice[b_conf_slice > 0.0]
            baseline_avg = float(np.mean(valid_b)) if valid_b.size > 0 else float(np.mean(b_slice))
        elif effective_mode == "external_video" and baseline_bundle is not None:
            _, _, _, base_overall, base_conf = self._compute_modality_and_overall(
                baseline_bundle, baseline_params, base_weights
            )
            valid_ext = base_overall[base_conf > 0.0]
            baseline_avg = float(np.mean(valid_ext)) if valid_ext.size > 0 else 0.0
        else:
            baseline_avg = 0.0

        # Overall score summary emphasizing non-baseline valid seconds & top stress load
        valid_mask = overall_conf_sec > 0.0
        if np.any(valid_mask):
            non_base_valid = valid_mask & non_base_mask
            eval_mask = non_base_valid if int(np.count_nonzero(non_base_valid)) >= 2 else valid_mask
            eval_vals = overall_sec[eval_mask]
            top_k = max(1, int(math.ceil(eval_vals.size * 0.35)))
            top_mean = float(np.mean(np.sort(eval_vals)[-top_k:]))
            overall_score = round(0.55 * float(np.mean(eval_vals)) + 0.45 * top_mean, 1)
            peak_score = round(float(np.max(overall_sec[valid_mask])), 1)
            overall_conf = round(float(np.mean(overall_conf_sec[valid_mask])), 3)
        else:
            overall_score = 0.0
            peak_score = 0.0
            overall_conf = 0.0

        risk_level, risk_label = classify_risk(overall_score)

        # Build per-modality summaries using the same non-baseline evaluation window as overall_score
        modality_summaries: dict[str, ModalitySummary] = {}
        for mod in MODALITY_KEYS:
            avail = bool(bundle.modality_available.get(mod, False))
            sc = mod_scores[mod]
            cf = mod_confs[mod]
            v = cf > 0.0
            if avail and np.any(v):
                m_non_base = v & non_base_mask
                m_eval = m_non_base if int(np.count_nonzero(m_non_base)) >= 2 else v
                vals = sc[m_eval]
                top_k = max(1, int(math.ceil(vals.size * 0.35)))
                m_score = round(0.55 * float(np.mean(vals)) + 0.45 * float(np.mean(np.sort(vals)[-top_k:])), 1)
                m_peak = round(float(np.max(sc[v])), 1)
                m_conf = round(float(np.mean(cf)), 3)
            else:
                m_score = 0.0
                m_peak = 0.0
                m_conf = 0.0

            b_stats = {
                fk: round(baseline_params.get(mod, {}).get(fk, (0.0, 1.0))[0], 3)
                for fk in MODALITY_FEATURE_SPECS[mod]
            }
            k_metrics: dict[str, float] = {}
            mod_feats = bundle.features.get(mod, {})
            f0_valid_arr = (
                np.asarray(mod_feats.get("f0_mean", [0.0] * n), dtype=np.float64)
                if mod == "audio_prosody"
                else None
            )
            for fk in MODALITY_FEATURE_SPECS[mod]:
                arr = np.asarray(mod_feats.get(fk, [0.0] * n), dtype=np.float64)
                if mod == "audio_prosody" and f0_valid_arr is not None and fk in (
                    "f0_mean",
                    "f0_std",
                    "jitter_pct",
                    "shimmer_pct",
                ):
                    sub = arr[v & (f0_valid_arr > 0.0)]
                elif mod == "rppg" and fk == "hrv_rmssd":
                    sub = arr[v & (arr > 0.0)]
                else:
                    sub = arr[v] if np.any(v) else arr
                k_metrics[fk] = round(float(np.mean(sub)) if sub.size else 0.0, 3)

            modality_summaries[mod] = ModalitySummary(
                key=mod,
                name=MODALITY_LABELS[mod],
                available=avail,
                score=m_score,
                peak_score=m_peak,
                confidence=m_conf,
                weight=base_weights[mod],
                baseline_stats=b_stats,
                key_metrics=k_metrics,
                note=bundle.modality_notes.get(mod, ""),
            )

        # Build timeline points
        rppg_avail = bool(bundle.modality_available.get("rppg", False))
        audio_avail = bool(bundle.modality_available.get("audio_prosody", False))
        vis_avail = bool(bundle.modality_available.get("ocular_head", False))
        bpm_arr = bundle.features.get("rppg", {}).get("bpm", [0.0] * n)
        f0_arr = bundle.features.get("audio_prosody", {}).get("f0_mean", [0.0] * n)
        blink_arr = bundle.features.get("ocular_head", {}).get("blink_rate", [0.0] * n)

        timeline: list[TimelinePoint] = []
        for t in range(n):
            timeline.append(
                TimelinePoint(
                    t=float(t),
                    overall=round(float(overall_sec[t]), 1),
                    micro_expression=round(float(mod_scores["micro_expression"][t]), 1),
                    ocular_head=round(float(mod_scores["ocular_head"][t]), 1),
                    rppg=round(float(mod_scores["rppg"][t]), 1),
                    audio_prosody=round(float(mod_scores["audio_prosody"][t]), 1),
                    linguistic=round(float(mod_scores["linguistic"][t]), 1),
                    confidence=round(float(overall_conf_sec[t]), 3),
                    bpm=round(float(bpm_arr[t]), 1) if (rppg_avail and mod_confs["rppg"][t] > 0.05) else None,
                    f0_hz=(
                        round(float(f0_arr[t]), 1)
                        if (audio_avail and mod_confs["audio_prosody"][t] > 0.05 and float(f0_arr[t]) > 0.0)
                        else None
                    ),
                    blink_rate=round(float(blink_arr[t]), 1) if (vis_avail and mod_confs["ocular_head"][t] > 0.05) else None,
                )
            )

        # Merge contiguous anomaly segments where overall_score >= 58 (bridging 1s dips)
        anomalies = self._extract_anomalies(
            overall_sec=overall_sec,
            mod_scores=mod_scores,
            mod_confs=mod_confs,
            bundle=bundle,
            baseline_params=baseline_params,
            duration_sec=dur,
        )

        # Q&A marker per-question comparison table
        markers = list(qa_markers or [])
        qa_rows = self._build_qa_comparison(
            markers=markers,
            overall_sec=overall_sec,
            mod_scores=mod_scores,
            mod_confs=mod_confs,
            baseline_avg=baseline_avg,
            transcript=bundle.transcript,
            n_seconds=n,
        )

        warnings = list(bundle.warnings)
        if bundle.multi_face_detected:
            msg = "画面中检测到多张人脸，已按所选主受试者策略连续锁定目标；如锁定偏移请切换位置策略重新分析。"
            if msg not in warnings:
                warnings.append(msg)
        for mod in MODALITY_KEYS:
            note = bundle.modality_notes.get(mod, "").strip()
            if note and not bundle.modality_available.get(mod, False) and note not in warnings:
                warnings.append(note)

        return AnalysisReport(
            job_id=job_id,
            title=title or "未命名分析记录",
            created_at=created_at or datetime.now(timezone.utc).isoformat(),
            duration_sec=round(dur, 2),
            fps=round(float(bundle.fps), 2),
            scene_preset=preset_key,
            scene_preset_label=SCENE_PRESET_LABELS[preset_key],
            face_policy=bundle.face_policy,
            overall_score=overall_score,
            peak_score=peak_score,
            risk_level=risk_level,
            risk_label=risk_label,
            overall_confidence=overall_conf,
            multi_face_detected=bundle.multi_face_detected,
            has_external_baseline=baseline_bundle is not None,
            warnings=warnings,
            disclaimer=SCIENTIFIC_DISCLAIMER,
            baseline=BaselineSpec(
                mode=effective_mode,
                start_sec=b_start,
                end_sec=b_end,
                external_video_name=ext_name,
                baseline_avg_score=round(baseline_avg, 1),
                description=baseline_desc,
            ),
            modalities=modality_summaries,
            timeline=timeline,
            anomalies=anomalies,
            qa_markers=markers,
            qa_comparison=qa_rows,
            transcript=list(bundle.transcript),
            face_tracks=list(bundle.face_tracks),
        )

    def _extract_anomalies(
        self,
        overall_sec: np.ndarray,
        mod_scores: dict[str, np.ndarray],
        mod_confs: dict[str, np.ndarray],
        bundle: RawFeatureBundle,
        baseline_params: dict[str, dict[str, tuple[float, float]]],
        duration_sec: float,
    ) -> list[AnomalyEvent]:
        n = overall_sec.size
        flagged = overall_sec >= 58.0
        # Bridge single-second dips between adjacent flagged seconds
        bridged = flagged.copy()
        for t in range(1, n - 1):
            if not flagged[t] and flagged[t - 1] and flagged[t + 1] and overall_sec[t] >= 48.0:
                bridged[t] = True

        events: list[AnomalyEvent] = []
        i = 0
        ev_idx = 0
        while i < n:
            if not bridged[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and bridged[j + 1]:
                j += 1

            seg_scores = overall_sec[i : j + 1]
            peak_rel = int(np.argmax(seg_scores))
            peak_t = i + peak_rel
            peak_val = round(float(seg_scores[peak_rel]), 1)
            avg_val = round(float(np.mean(seg_scores)), 1)
            r_lvl, _ = classify_risk(peak_val)

            triggered: list[str] = []
            evidence: list[str] = []
            for mod in MODALITY_KEYS:
                cf_seg = mod_confs[mod][i : j + 1]
                sc_seg = mod_scores[mod][i : j + 1]
                if np.any(cf_seg > 0.1) and (float(np.mean(sc_seg)) >= 45.0 or float(np.max(sc_seg)) >= 55.0):
                    label = MODALITY_LABELS[mod]
                    triggered.append(label)
                    evidence.append(self._describe_modality_evidence(mod, i, j + 1, sc_seg, bundle, baseline_params))

            if not triggered:
                triggered.append("综合波动")
                evidence.append(f"该时段综合偏离分数升至 {peak_val:.1f} 分。")

            start_s = float(i)
            end_s = round(min(duration_sec, float(j + 1)), 2)
            excerpt = _extract_transcript_excerpt(bundle.transcript, start_s, end_s)
            summary = f"{start_s:.0f}s - {end_s:.0f}s 出现{'、'.join(triggered[:3])}协同偏离基线，峰值 {peak_val:.1f} 分。"

            ev_idx += 1
            events.append(
                AnomalyEvent(
                    id=f"ev-{ev_idx}",
                    start_sec=start_s,
                    end_sec=end_s,
                    peak_sec=float(peak_t),
                    peak_score=peak_val,
                    avg_score=avg_val,
                    risk_level=r_lvl,
                    modalities=triggered,
                    summary=summary,
                    evidence=evidence,
                    transcript_excerpt=excerpt,
                )
            )
            i = j + 1

        return events

    def _describe_modality_evidence(
        self,
        mod: str,
        i0: int,
        i1: int,
        sc_seg: np.ndarray,
        bundle: RawFeatureBundle,
        baseline_params: dict[str, dict[str, tuple[float, float]]],
    ) -> str:
        peak = float(np.max(sc_seg))
        feats = bundle.features.get(mod, {})
        b_map = baseline_params.get(mod, {})
        if mod == "rppg" and "bpm" in feats:
            bpm_now = float(np.mean(feats["bpm"][i0:i1]))
            bpm_base = b_map.get("bpm", (bpm_now, 4.0))[0]
            delta = bpm_now - bpm_base
            return f"非接触脉搏较基线变化 {delta:+.1f} BPM（当前约 {bpm_now:.0f} BPM，峰值分 {peak:.1f}）"
        if mod == "audio_prosody" and "f0_mean" in feats:
            f0_now = float(np.mean(feats["f0_mean"][i0:i1]))
            f0_base = b_map.get("f0_mean", (f0_now, 10.0))[0]
            jit_now = float(np.mean(feats.get("jitter_pct", [0.0] * bundle.n_seconds)[i0:i1]))
            return f"语音基频偏移 {f0_now - f0_base:+.1f} Hz 且声音微扰 {jit_now:.2f}%（峰值分 {peak:.1f}）"
        if mod == "micro_expression":
            return f"面部皱眉、抿唇或非对称微表情脉冲显著高于基线（峰值分 {peak:.1f}）"
        if mod == "ocular_head":
            return f"眨眼节律异常、视线回避或头部角速度偏离基线（峰值分 {peak:.1f}）"
        return f"语言迟疑填充、模糊回避或刻意强调诚实线索密度抬升（峰值分 {peak:.1f}）"

    def _build_qa_comparison(
        self,
        markers: list[QuestionMarker],
        overall_sec: np.ndarray,
        mod_scores: dict[str, np.ndarray],
        mod_confs: dict[str, np.ndarray],
        baseline_avg: float,
        transcript: list[TranscriptSegment],
        n_seconds: int,
    ) -> list[QuestionComparisonRow]:
        rows: list[QuestionComparisonRow] = []
        for m in sorted(markers, key=lambda x: (x.start_sec, x.end_sec)):
            i0 = max(0, min(n_seconds - 1, int(math.floor(m.start_sec))))
            i1 = max(i0 + 1, min(n_seconds, int(math.ceil(m.end_sec))))
            seg = overall_sec[i0:i1]
            avg_s = round(float(np.mean(seg)), 1)
            peak_s = round(float(np.max(seg)), 1)
            delta = round(avg_s - baseline_avg, 1)
            r_lvl, r_lbl = classify_risk(max(avg_s, peak_s * 0.85))

            triggered: list[str] = []
            for mod in MODALITY_KEYS:
                cf_seg = mod_confs[mod][i0:i1]
                sc_seg = mod_scores[mod][i0:i1]
                if np.any(cf_seg > 0.1) and (float(np.mean(sc_seg)) >= 45.0 or float(np.max(sc_seg)) >= 55.0):
                    triggered.append(MODALITY_LABELS[mod])

            excerpt = _extract_transcript_excerpt(transcript, m.start_sec, m.end_sec, max_chars=120)
            rows.append(
                QuestionComparisonRow(
                    marker_id=m.id,
                    label=m.label,
                    kind=m.kind,
                    start_sec=round(m.start_sec, 2),
                    end_sec=round(m.end_sec, 2),
                    avg_score=avg_s,
                    peak_score=peak_s,
                    delta_vs_baseline=delta,
                    risk_level=r_lvl,
                    risk_label=r_lbl,
                    triggered_modalities=triggered,
                    transcript_excerpt=excerpt,
                )
            )
        return rows
