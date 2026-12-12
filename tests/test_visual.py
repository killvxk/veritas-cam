from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from veritas.analyzers.visual import (
    FrameObservation,
    VisualAnalyzer,
    compute_visual_series,
    ensure_face_landmarker_model,
    select_primary_face_index,
)


def test_visual_series_detects_micro_impulse_asymmetry_blink_rebound_and_head_motion() -> None:
    fps = 20.0
    duration_sec = 18.0
    n_frames = int(duration_sec * fps)
    observations: list[FrameObservation] = []

    # Blink schedule:
    # Baseline 0-6s: steady ~1 blink every 2.0s (t = 1.0, 3.0, 5.0)
    # Suppression 6-10s: 0 blinks (cognitive freeze)
    # Rebound 10-14s: rapid cluster (10.3, 10.9, 11.5, 12.1, 12.7)
    blink_times = [1.0, 3.0, 5.0, 10.3, 10.9, 11.5, 12.1, 12.7]

    for i in range(n_frames):
        t = i / fps
        in_stress = t >= 10.0

        is_blink = any(0.0 <= (t - bt) <= 0.08 for bt in blink_times)
        # Brief 0.20s micro-expression impulse at t=13.5s
        in_impulse = 13.40 <= t <= 13.60

        bs = {
            "browDownLeft": (0.45 if in_stress else 0.05) + (0.50 if in_impulse else 0.0),
            "browDownRight": (0.45 if in_stress else 0.05) + (0.50 if in_impulse else 0.0),
            "browInnerUp": (0.30 if in_stress else 0.04) + (0.40 if in_impulse else 0.0),
            "mouthPressLeft": (0.50 if in_stress else 0.05) + (0.45 if in_impulse else 0.0),
            "mouthPressRight": (0.48 if in_stress else 0.05) + (0.45 if in_impulse else 0.0),
            "mouthFrownLeft": 0.35 if in_stress else 0.04,
            "mouthFrownRight": 0.35 if in_stress else 0.04,
            "mouthPucker": 0.25 if in_stress else 0.03,
            "mouthRollUpper": 0.25 if in_stress else 0.03,
            "mouthRollLower": 0.25 if in_stress else 0.03,
            "mouthSmileLeft": 0.55 if in_stress else 0.15,
            "mouthSmileRight": 0.05 if in_stress else 0.14,
            "cheekSquintLeft": 0.04 if in_stress else 0.14,
            "cheekSquintRight": 0.04 if in_stress else 0.14,
            "noseSneerLeft": 0.45 if in_impulse else 0.03,
            "noseSneerRight": 0.45 if in_impulse else 0.03,
            "mouthShrugUpper": 0.40 if in_impulse else 0.03,
            "mouthStretchLeft": 0.40 if in_impulse else 0.03,
            "mouthStretchRight": 0.40 if in_impulse else 0.03,
            "mouthClose": 0.40 if in_impulse else 0.04,
            "eyeBlinkLeft": 0.90 if is_blink else 0.02,
            "eyeBlinkRight": 0.90 if is_blink else 0.02,
            "eyeLookOutLeft": 0.65 if in_stress else 0.05,
            "eyeLookInRight": 0.60 if in_stress else 0.05,
        }
        euler = (
            (12.0 * math.sin(6.0 * t) if in_stress else 0.3 * math.sin(0.5 * t)),
            (15.0 * math.cos(5.0 * t) if in_stress else 0.3 * math.cos(0.5 * t)),
            (4.0 * math.sin(4.0 * t) if in_stress else 0.1),
        )
        observations.append(
            FrameObservation(
                timestamp_sec=t,
                face_detected=True,
                multi_face_detected=(i == 40),
                ear=0.14 if is_blink else 0.32,
                blendshapes=bs,
                euler_deg=euler,
                skin_rgb=(180.0, 145.0, 125.0),
            )
        )

    res = compute_visual_series(observations, duration_sec=duration_sec, fps=fps)
    assert res.available is True
    assert res.multi_face_detected is True
    assert res.face_detection_rate == 1.0

    # Micro-expressions elevate in stress window and transient impulse fires at second 13
    assert float(np.mean(res.micro_features["brow_tension"][11:17])) > float(np.mean(res.micro_features["brow_tension"][0:5])) + 0.3
    assert float(np.mean(res.micro_features["smile_asymmetry"][11:17])) > float(np.mean(res.micro_features["smile_asymmetry"][0:5])) + 0.3
    assert float(res.micro_features["micro_impulse"][13]) > 0.15

    # Blink suppression (sec 8-9) followed by rebound (sec 11-13)
    assert float(np.mean(res.ocular_features["blink_rate"][7:10])) < float(np.mean(res.ocular_features["blink_rate"][2:6]))
    assert float(np.max(res.ocular_features["blink_rebound"][11:15])) > 30.0

    # Gaze aversion & head angular speed
    assert float(np.mean(res.ocular_features["gaze_aversion"][11:17])) > float(np.mean(res.ocular_features["gaze_aversion"][0:5])) + 0.4
    assert float(np.mean(res.ocular_features["head_angular_speed"][11:17])) > float(np.mean(res.ocular_features["head_angular_speed"][0:5])) + 20.0


def test_multi_face_primary_subject_selection_and_tracking_continuity() -> None:
    # Two faces: index 0 on left (smaller), index 1 on right (larger)
    frame0_boxes = [(0.10, 0.25, 0.30, 0.65), (0.55, 0.18, 0.88, 0.78)]
    assert select_primary_face_index(frame0_boxes, policy="largest", prev_center=None) == 1
    assert select_primary_face_index(frame0_boxes, policy="left", prev_center=None) == 0
    assert select_primary_face_index(frame0_boxes, policy="right", prev_center=None) == 1

    # Continuity: previously locked left face (0.20, 0.45) stays locked even when order swaps
    frame1_swapped = [(0.56, 0.18, 0.89, 0.78), (0.11, 0.25, 0.31, 0.65)]
    assert select_primary_face_index(frame1_swapped, policy="left", prev_center=(0.20, 0.45)) == 1


def test_low_face_detection_degrades_cleanly() -> None:
    obs = [
        FrameObservation(timestamp_sec=i * 0.1, face_detected=(i < 2))
        for i in range(40)
    ]
    res = compute_visual_series(obs, duration_sec=4.0, fps=10.0)
    assert res.available is False
    assert res.face_detection_rate < 0.20


def test_face_landmarker_real_portrait_detection_skin_roi_and_features() -> None:
    model_path = ensure_face_landmarker_model()
    assert model_path.exists()
    assert model_path.stat().st_size > 1_000_000

    fixture_path = Path(__file__).parent / "fixtures" / "real_face.jpg"
    assert fixture_path.exists(), f"Missing real portrait fixture: {fixture_path}"
    bgr = cv2.imread(str(fixture_path))
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]

    analyzer = VisualAnalyzer(model_path=model_path)

    # Single real portrait stream with slight motion to exercise tracking, ROI, blendshapes, and head velocity
    real_frames = []
    for i in range(20):
        dx = 2.5 * math.sin(i * 0.4)
        mat = np.float32([[1.0, 0.0, dx], [0.0, 1.0, 0.0]])
        shifted = cv2.warpAffine(rgb, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
        real_frames.append((i / 20.0, shifted))

    res = analyzer.analyze_stream(real_frames, scene_preset="standard_interview", face_policy="largest")
    assert res.available is True
    assert res.face_detection_rate >= 0.90
    assert res.multi_face_detected is False
    assert int(np.count_nonzero(res.skin_valid_mask)) >= 18

    mean_skin = res.skin_rgb[res.skin_valid_mask].mean(axis=0)
    assert np.all(np.isfinite(mean_skin))
    assert 40.0 <= float(mean_skin[0]) <= 240.0
    assert mean_skin[0] > mean_skin[1] > mean_skin[2]

    # Assert real nonzero blendshape & ocular/head outputs
    assert float(np.max(res.micro_features["brow_tension"])) > 0.01
    assert float(np.max(res.micro_features["lip_compression"])) > 0.01
    assert float(np.max(res.micro_features["smile_asymmetry"])) > 0.01
    assert float(np.max(res.ocular_features["gaze_aversion"])) > 0.01
    assert float(np.max(res.ocular_features["head_angular_speed"])) > 0.5
    assert len(res.face_tracks) >= 3
    first_ft = res.face_tracks[0]
    assert first_ft["detected"] is True
    assert len(first_ft["bbox"]) == 4
    assert all(0.0 <= v <= 1.0 for v in first_ft["bbox"])
    assert len(first_ft["forehead"]) == 4

    # Two real portraits side by side must trigger genuine multi-face detection
    dual_rgb = np.hstack([rgb, rgb])
    dual_frames = [(i / 10.0, dual_rgb) for i in range(5)]
    res_multi = analyzer.analyze_stream(dual_frames, scene_preset="multi_person", face_policy="left")
    assert res_multi.available is True
    assert res_multi.face_detection_rate >= 0.80
    assert res_multi.multi_face_detected is True

    # Blank non-face frames still degrade cleanly
    blank_frames = [(i * 0.05, np.full((240, 320, 3), 110, dtype=np.uint8)) for i in range(6)]
    res_blank = analyzer.analyze_stream(blank_frames, scene_preset="standard_interview", face_policy="center")
    assert res_blank.available is False


def test_first_second_single_blink_does_not_spike_to_60_bpm() -> None:
    fps = 20.0
    duration_sec = 8.0
    n_frames = int(duration_sec * fps)
    obs = []
    for i in range(n_frames):
        t = i / fps
        is_blink = 0.40 <= t <= 0.48
        obs.append(
            FrameObservation(
                timestamp_sec=t,
                face_detected=True,
                ear=0.14 if is_blink else 0.31,
                blendshapes={"eyeBlinkLeft": 0.9 if is_blink else 0.02, "eyeBlinkRight": 0.9 if is_blink else 0.02},
                skin_rgb=(190.0, 150.0, 130.0),
            )
        )
    res = compute_visual_series(obs, duration_sec=duration_sec, fps=fps)
    assert res.available is True
    assert float(res.ocular_features["blink_rate"][0]) <= 20.5
