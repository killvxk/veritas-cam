from __future__ import annotations

import math
import os
import urllib.request
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from scipy.spatial.transform import Rotation

from veritas.config import (
    FACE_LANDMARKER_FILENAME,
    FACE_LANDMARKER_URLS,
    configure_tls,
    get_model_dir,
)
from veritas.models import FaceSelectionPolicy, ScenePreset

# MediaPipe 478-point face mesh polygon indices
FOREHEAD_IDX = [109, 10, 338, 297, 299, 151, 69, 67]
LEFT_CHEEK_IDX = [117, 118, 101, 36, 206, 207, 187, 123]
RIGHT_CHEEK_IDX = [346, 347, 330, 266, 426, 427, 411, 352]

LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]

MICRO_TENSION_KEYS: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "noseSneerLeft",
    "noseSneerRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthShrugUpper",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthClose",
)

GAZE_KEYS: tuple[str, ...] = (
    "eyeLookOutLeft",
    "eyeLookInRight",
    "eyeLookInLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
)


@dataclass(slots=True)
class FrameObservation:
    timestamp_sec: float
    face_detected: bool
    multi_face_detected: bool = False
    ear: float = 0.0
    blendshapes: dict[str, float] = field(default_factory=dict)
    euler_deg: tuple[float, float, float] = (0.0, 0.0, 0.0)
    skin_rgb: tuple[float, float, float] | None = None
    face_bbox: tuple[float, float, float, float] | None = None
    forehead_bbox: tuple[float, float, float, float] | None = None
    left_cheek_bbox: tuple[float, float, float, float] | None = None
    right_cheek_bbox: tuple[float, float, float, float] | None = None


@dataclass(slots=True)
class VisualAnalysisResult:
    available: bool
    duration_sec: float
    fps: float
    n_seconds: int
    face_detection_rate: float
    multi_face_detected: bool
    micro_features: dict[str, np.ndarray]
    ocular_features: dict[str, np.ndarray]
    confidence_per_sec: np.ndarray
    skin_rgb: np.ndarray
    skin_timestamps: np.ndarray
    skin_valid_mask: np.ndarray
    face_tracks: list[dict[str, Any]] = field(default_factory=list)
    note: str = ""


def ensure_face_landmarker_model(model_dir: Path | None = None) -> Path:
    """Resolve or download MediaPipe FaceLandmarker float16 task bundle atomically."""
    override = os.environ.get("VERITAS_FACE_MODEL_PATH")
    if override:
        override_path = Path(override).expanduser()
        if override_path.exists() and override_path.stat().st_size > 1_000_000:
            return override_path

    base_dir = Path(model_dir) if model_dir is not None else get_model_dir()
    base_dir.mkdir(parents=True, exist_ok=True)
    target = base_dir / FACE_LANDMARKER_FILENAME
    if target.exists() and target.stat().st_size > 1_000_000:
        return target

    configure_tls()
    part_path = target.with_suffix(".task.part")
    errors: list[str] = []

    for url in FACE_LANDMARKER_URLS:
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "veritas-cam/0.1 (+local-analysis)"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(part_path, "wb") as fout:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    fout.write(chunk)
            if part_path.stat().st_size > 1_000_000:
                os.replace(part_path, target)
                return target
            errors.append(f"{url}: 下载文件大小异常 ({part_path.stat().st_size} bytes)")
        except Exception as exc:
            errors.append(f"{url}: {exc}")
        finally:
            if part_path.exists():
                try:
                    part_path.unlink()
                except OSError:
                    pass

    raise RuntimeError(
        "无法下载 MediaPipe FaceLandmarker 模型文件，请检查网络或通过环境变量 "
        f"VERITAS_FACE_MODEL_PATH 指定离线模型。失败详情：{' ; '.join(errors)}"
    )


def _landmarks_bbox(landmarks: Sequence[Any]) -> tuple[float, float, float, float]:
    xs = [float(lm.x) for lm in landmarks]
    ys = [float(lm.y) for lm in landmarks]
    return (min(xs), min(ys), max(xs), max(ys))


def _subset_bbox(
    landmarks: Sequence[Any],
    indices: Sequence[int],
) -> tuple[float, float, float, float] | None:
    if not landmarks or max(indices) >= len(landmarks):
        return None
    xs = [float(np.clip(float(landmarks[i].x), 0.0, 1.0)) for i in indices]
    ys = [float(np.clip(float(landmarks[i].y), 0.0, 1.0)) for i in indices]
    return (min(xs), min(ys), max(xs), max(ys))


def _expand_bbox(
    bbox: tuple[float, float, float, float],
    pad_frac: float = 0.04,
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = bbox
    w = max(0.0, x1 - x0)
    h = max(0.0, y1 - y0)
    return (
        float(np.clip(x0 - w * pad_frac, 0.0, 1.0)),
        float(np.clip(y0 - h * pad_frac * 1.2, 0.0, 1.0)),
        float(np.clip(x1 + w * pad_frac, 0.0, 1.0)),
        float(np.clip(y1 + h * pad_frac, 0.0, 1.0)),
    )


def select_primary_face_index(
    bboxes: Sequence[tuple[float, float, float, float]],
    policy: FaceSelectionPolicy = "largest",
    prev_center: tuple[float, float] | None = None,
) -> int:
    """Select the primary subject face using initial policy and centroid+area continuity."""
    if len(bboxes) <= 1:
        return 0

    areas = [max(1e-6, (b[2] - b[0]) * (b[3] - b[1])) for b in bboxes]
    centers = [((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5) for b in bboxes]

    if prev_center is None:
        if policy == "left":
            return int(min(range(len(bboxes)), key=lambda i: centers[i][0]))
        if policy == "right":
            return int(max(range(len(bboxes)), key=lambda i: centers[i][0]))
        if policy == "center":
            return int(
                min(
                    range(len(bboxes)),
                    key=lambda i: math.hypot(centers[i][0] - 0.5, centers[i][1] - 0.5),
                )
            )
        return int(max(range(len(bboxes)), key=lambda i: areas[i]))

    max_area = max(areas)
    px, py = prev_center
    best_idx = 0
    best_score = -1e9
    for idx, (cx, cy) in enumerate(centers):
        dist = math.hypot(cx - px, cy - py)
        prox = 1.0 - min(dist / 0.55, 1.0)
        area_norm = areas[idx] / max_area
        score = 0.72 * prox + 0.28 * area_norm
        if score > best_score:
            best_score = score
            best_idx = idx
    return best_idx


def extract_skin_rgb(
    rgb_frame: np.ndarray,
    landmarks: Sequence[Any],
) -> tuple[float, float, float] | None:
    """Compute mean RGB on forehead and cheek skin polygons while rejecting shadows and glare."""
    h, w = rgb_frame.shape[:2]
    if len(landmarks) < 430 or h < 16 or w < 16:
        return None

    mask = np.zeros((h, w), dtype=np.uint8)
    for indices in (FOREHEAD_IDX, LEFT_CHEEK_IDX, RIGHT_CHEEK_IDX):
        pts = np.array(
            [
                [
                    int(np.clip(round(float(landmarks[idx].x) * (w - 1)), 0, w - 1)),
                    int(np.clip(round(float(landmarks[idx].y) * (h - 1)), 0, h - 1)),
                ]
                for idx in indices
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 255)

    roi_pixels = rgb_frame[mask == 255]
    if roi_pixels.shape[0] < 5:
        return None

    px_f = roi_pixels.astype(np.float32)
    luma = 0.299 * px_f[:, 0] + 0.587 * px_f[:, 1] + 0.114 * px_f[:, 2]
    luma_good = (luma >= 40.0) & (luma <= 235.0)
    cr = 128.0 + 0.5 * px_f[:, 0] - 0.418688 * px_f[:, 1] - 0.081312 * px_f[:, 2]
    cb = 128.0 - 0.168736 * px_f[:, 0] - 0.331264 * px_f[:, 1] + 0.5 * px_f[:, 2]
    skin_good = luma_good & (cr >= 133.0) & (cr <= 173.0) & (cb >= 77.0) & (cb <= 127.0)
    if int(np.count_nonzero(skin_good)) >= 15:
        chosen = px_f[skin_good]
    elif int(np.count_nonzero(luma_good)) >= 15:
        chosen = px_f[luma_good]
    else:
        chosen = px_f

    mean_rgb = chosen.mean(axis=0)
    return (float(mean_rgb[0]), float(mean_rgb[1]), float(mean_rgb[2]))


def compute_ear(landmarks: Sequence[Any], width: int, height: int) -> float:
    """Compute mean Eye Aspect Ratio (EAR) from left and right eye landmarks."""
    if len(landmarks) < 390:
        return 0.0

    def _pt(idx: int) -> np.ndarray:
        return np.array(
            [float(landmarks[idx].x) * width, float(landmarks[idx].y) * height],
            dtype=np.float64,
        )

    def _single_ear(indices: Sequence[int]) -> float:
        p1, p2, p3, p4, p5, p6 = (_pt(i) for i in indices)
        horiz = float(np.linalg.norm(p1 - p4))
        if horiz < 1e-6:
            return 0.0
        vert = float(np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5))
        return vert / (2.0 * horiz)

    return 0.5 * (_single_ear(LEFT_EYE_IDX) + _single_ear(RIGHT_EYE_IDX))


def matrix_to_euler_deg(matrix_4x4: np.ndarray) -> tuple[float, float, float]:
    """Decompose the upper-left 3x3 rotation matrix of a 4x4 face transform into XYZ Euler degrees."""
    mat = np.asarray(matrix_4x4, dtype=np.float64)
    if mat.shape != (4, 4):
        return (0.0, 0.0, 0.0)
    rot3 = mat[:3, :3]
    u, _, vt = np.linalg.svd(rot3)
    ortho = u @ vt
    if np.linalg.det(ortho) < 0:
        u[:, -1] *= -1
        ortho = u @ vt
    angles = Rotation.from_matrix(ortho).as_euler("xyz", degrees=True)
    return (float(angles[0]), float(angles[1]), float(angles[2]))


def _rolling_median_time(values: np.ndarray, timestamps: np.ndarray, window_sec: float) -> np.ndarray:
    n = values.size
    if n == 0:
        return np.zeros(0, dtype=np.float64)
    half = window_sec * 0.5
    out = np.empty(n, dtype=np.float64)
    left = 0
    right = 0
    for i in range(n):
        ti = timestamps[i]
        while left < n and timestamps[left] < ti - half:
            left += 1
        while right < n and timestamps[right] <= ti + half:
            right += 1
        out[i] = float(np.median(values[left:right]))
    return out


def compute_visual_series(
    observations: Sequence[FrameObservation],
    duration_sec: float,
    fps: float,
) -> VisualAnalysisResult:
    """Compute 1-second aligned micro-expression, ocular, and head-motion series from observations."""
    total_frames = len(observations)
    safe_duration = max(
        float(duration_sec),
        (observations[-1].timestamp_sec + 1.0 / max(fps, 1.0)) if total_frames else 1.0,
    )
    n_seconds = max(1, int(math.ceil(safe_duration)))
    safe_fps = float(fps) if fps > 0 else 20.0

    zeros = lambda: np.zeros(n_seconds, dtype=np.float64)
    empty_skin = np.full((total_frames, 3), np.nan, dtype=np.float64)
    skin_ts = np.array([o.timestamp_sec for o in observations], dtype=np.float64)
    skin_valid = np.zeros(total_frames, dtype=bool)
    for idx, obs in enumerate(observations):
        if obs.face_detected and obs.skin_rgb is not None:
            empty_skin[idx] = obs.skin_rgb
            skin_valid[idx] = True

    face_tracks: list[dict[str, Any]] = []
    last_track_ts = -1e9
    for idx, obs in enumerate(observations):
        if idx == 0 or idx == total_frames - 1 or (obs.timestamp_sec - last_track_ts) >= 0.19:
            last_track_ts = obs.timestamp_sec
            face_tracks.append(
                {
                    "t": round(float(obs.timestamp_sec), 3),
                    "detected": bool(obs.face_detected),
                    "bbox": [round(float(v), 4) for v in obs.face_bbox] if obs.face_bbox else [],
                    "forehead": [round(float(v), 4) for v in obs.forehead_bbox] if obs.forehead_bbox else [],
                    "left_cheek": [round(float(v), 4) for v in obs.left_cheek_bbox] if obs.left_cheek_bbox else [],
                    "right_cheek": [round(float(v), 4) for v in obs.right_cheek_bbox] if obs.right_cheek_bbox else [],
                }
            )

    multi_face = any(o.multi_face_detected for o in observations)
    detected_count = sum(1 for o in observations if o.face_detected)
    face_rate = float(detected_count) / float(max(1, total_frames))

    if total_frames == 0 or face_rate < 0.20:
        return VisualAnalysisResult(
            available=False,
            duration_sec=safe_duration,
            fps=safe_fps,
            n_seconds=n_seconds,
            face_detection_rate=face_rate,
            multi_face_detected=multi_face,
            micro_features={
                "brow_tension": zeros(),
                "lip_compression": zeros(),
                "smile_asymmetry": zeros(),
                "micro_impulse": zeros(),
            },
            ocular_features={
                "blink_rate": zeros(),
                "blink_rebound": zeros(),
                "gaze_aversion": zeros(),
                "head_angular_speed": zeros(),
            },
            confidence_per_sec=zeros(),
            skin_rgb=empty_skin,
            skin_timestamps=skin_ts,
            skin_valid_mask=skin_valid,
            face_tracks=face_tracks,
            note=f"有效人脸检出率仅 {face_rate * 100:.1f}%，低于 20% 门槛，视觉微表情与眼动模态已自动降级。",
        )

    # Frame-level extraction on valid face observations
    sec_total = np.zeros(n_seconds, dtype=np.int32)
    sec_detected = np.zeros(n_seconds, dtype=np.int32)

    sec_brow: list[list[float]] = [[] for _ in range(n_seconds)]
    sec_lip: list[list[float]] = [[] for _ in range(n_seconds)]
    sec_smile: list[list[float]] = [[] for _ in range(n_seconds)]
    sec_gaze: list[list[float]] = [[] for _ in range(n_seconds)]
    sec_head_vel: list[list[float]] = [[] for _ in range(n_seconds)]

    det_ts: list[float] = []
    det_tension: list[float] = []

    blink_events: list[float] = []
    in_blink = False
    last_blink_start = -1e9

    prev_euler: tuple[float, float, float] | None = None
    prev_euler_ts: float | None = None

    for obs in observations:
        sec_idx = min(n_seconds - 1, max(0, int(math.floor(obs.timestamp_sec))))
        sec_total[sec_idx] += 1
        if not obs.face_detected:
            in_blink = False
            prev_euler = None
            prev_euler_ts = None
            continue

        sec_detected[sec_idx] += 1
        bs = obs.blendshapes

        def _g(key: str) -> float:
            return float(bs.get(key, 0.0))

        brow = 0.5 * (_g("browDownLeft") + _g("browDownRight")) + 0.3 * _g("browInnerUp")
        lip = (
            0.35 * 0.5 * (_g("mouthPressLeft") + _g("mouthPressRight"))
            + 0.25 * 0.5 * (_g("mouthFrownLeft") + _g("mouthFrownRight"))
            + 0.20 * _g("mouthPucker")
            + 0.20 * 0.5 * (_g("mouthRollUpper") + _g("mouthRollLower"))
        )
        smile_l = _g("mouthSmileLeft")
        smile_r = _g("mouthSmileRight")
        cheek_avg = 0.5 * (_g("cheekSquintLeft") + _g("cheekSquintRight"))
        smile_asym = 0.6 * abs(smile_l - smile_r) + 0.4 * max(0.0, 0.5 * (smile_l + smile_r) - cheek_avg)
        gaze = max((_g(k) for k in GAZE_KEYS), default=0.0)

        sec_brow[sec_idx].append(brow)
        sec_lip[sec_idx].append(lip)
        sec_smile[sec_idx].append(smile_asym)
        sec_gaze[sec_idx].append(gaze)

        tension_val = float(sum(_g(k) for k in MICRO_TENSION_KEYS)) / float(len(MICRO_TENSION_KEYS))
        det_ts.append(obs.timestamp_sec)
        det_tension.append(tension_val)

        # Blink detection with 120 ms debounce
        blink_bs = max(_g("eyeBlinkLeft"), _g("eyeBlinkRight"))
        ear_closed = 0.0 < obs.ear < 0.21
        is_closed = (blink_bs > 0.45) or ear_closed
        if is_closed and not in_blink:
            if (obs.timestamp_sec - last_blink_start) >= 0.12:
                blink_events.append(obs.timestamp_sec)
                last_blink_start = obs.timestamp_sec
            in_blink = True
        elif not is_closed:
            in_blink = False

        # Head angular velocity (deg/sec)
        if prev_euler is not None and prev_euler_ts is not None:
            dt = obs.timestamp_sec - prev_euler_ts
            if 1e-3 < dt <= 0.5:
                dp = obs.euler_deg[0] - prev_euler[0]
                dy = obs.euler_deg[1] - prev_euler[1]
                dr = obs.euler_deg[2] - prev_euler[2]
                ang_speed = min(180.0, math.sqrt(dp * dp + dy * dy + dr * dr) / dt)
                sec_head_vel[sec_idx].append(ang_speed)
        prev_euler = obs.euler_deg
        prev_euler_ts = obs.timestamp_sec

    # Micro-expression impulse detection (0.04s - 0.55s transient positive spikes above 1.5s median)
    micro_impulse = zeros()
    if len(det_ts) >= 3:
        ts_arr = np.asarray(det_ts, dtype=np.float64)
        ten_arr = np.asarray(det_tension, dtype=np.float64)
        med_arr = _rolling_median_time(ten_arr, ts_arr, window_sec=1.5)
        resid = ten_arr - med_arr
        thresh = 0.035

        i = 0
        n_det = resid.size
        while i < n_det:
            if resid[i] > thresh:
                j = i
                while j + 1 < n_det and resid[j + 1] > thresh and (ts_arr[j + 1] - ts_arr[j]) <= 0.25:
                    j += 1
                step_dt = 1.0 / max(safe_fps, 1.0)
                pulse_dur = (ts_arr[j] - ts_arr[i]) + step_dt
                if 0.04 <= pulse_dur <= 0.55:
                    peak_rel = int(np.argmax(resid[i : j + 1]))
                    peak_idx = i + peak_rel
                    peak_val = float(resid[peak_idx])
                    s_idx = min(n_seconds - 1, max(0, int(math.floor(ts_arr[peak_idx]))))
                    micro_impulse[s_idx] = max(micro_impulse[s_idx], peak_val)
                i = j + 1
            else:
                i += 1

    # Aggregate 1-second metrics
    confidence = np.where(sec_total > 0, sec_detected / np.maximum(sec_total, 1), 0.0).astype(np.float64)

    def _agg_list(buckets: list[list[float]]) -> np.ndarray:
        arr = np.full(n_seconds, np.nan, dtype=np.float64)
        for idx, vals in enumerate(buckets):
            if vals:
                arr[idx] = float(np.mean(vals))
        valid_idx = np.flatnonzero(~np.isnan(arr))
        if valid_idx.size == 0:
            return np.zeros(n_seconds, dtype=np.float64)
        if valid_idx.size < n_seconds:
            all_idx = np.arange(n_seconds)
            arr = np.interp(all_idx, valid_idx, arr[valid_idx])
        return arr

    brow_arr = _agg_list(sec_brow)
    lip_arr = _agg_list(sec_lip)
    smile_arr = _agg_list(sec_smile)
    gaze_arr = _agg_list(sec_gaze)
    head_arr = _agg_list(sec_head_vel)

    # Blink rate (blinks/min over 3s sliding window) & 3s rebound
    blink_ts_arr = np.asarray(blink_events, dtype=np.float64)
    blink_rate = zeros()
    blink_rebound = zeros()
    win_sec = 3.0
    for s in range(n_seconds):
        w_end = min(safe_duration, max(float(s + 1), min(win_sec, safe_duration)))
        w_start = max(0.0, w_end - win_sec)
        span = max(1.0, w_end - w_start)
        cnt = int(np.count_nonzero((blink_ts_arr >= w_start) & (blink_ts_arr < w_end)))
        blink_rate[s] = (cnt / span) * 60.0

        prev_end = max(0.0, float(s + 1) - win_sec)
        prev_start = max(0.0, prev_end - win_sec)
        if prev_end - prev_start >= 1.0:
            prev_cnt = int(np.count_nonzero((blink_ts_arr >= prev_start) & (blink_ts_arr < prev_end)))
            prev_rate = (prev_cnt / (prev_end - prev_start)) * 60.0
            blink_rebound[s] = max(0.0, blink_rate[s] - prev_rate)

    return VisualAnalysisResult(
        available=True,
        duration_sec=safe_duration,
        fps=safe_fps,
        n_seconds=n_seconds,
        face_detection_rate=face_rate,
        multi_face_detected=multi_face,
        micro_features={
            "brow_tension": brow_arr,
            "lip_compression": lip_arr,
            "smile_asymmetry": smile_arr,
            "micro_impulse": micro_impulse,
        },
        ocular_features={
            "blink_rate": blink_rate,
            "blink_rebound": blink_rebound,
            "gaze_aversion": gaze_arr,
            "head_angular_speed": head_arr,
        },
        confidence_per_sec=confidence,
        skin_rgb=empty_skin,
        skin_timestamps=skin_ts,
        skin_valid_mask=skin_valid,
        face_tracks=face_tracks,
    )


class VisualAnalyzer:
    """Streaming MediaPipe FaceLandmarker analyzer with multi-face primary subject tracking."""

    def __init__(self, model_path: Path | None = None) -> None:
        self._model_path = model_path

    def analyze_stream(
        self,
        frame_iter: Iterable[tuple[float, np.ndarray]],
        scene_preset: ScenePreset = "standard_interview",
        face_policy: FaceSelectionPolicy = "largest",
        progress_cb: Callable[[int, float], None] | None = None,
    ) -> VisualAnalysisResult:
        model_path = self._model_path or ensure_face_landmarker_model()
        num_faces = 4 if scene_preset == "multi_person" else 2

        base_options = mp.tasks.BaseOptions(model_asset_path=str(model_path))
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=0.45,
            min_face_presence_confidence=0.45,
            min_tracking_confidence=0.45,
        )

        observations: list[FrameObservation] = []
        last_ts_ms = -1
        prev_center: tuple[float, float] | None = None
        frame_count = 0
        max_ts = 0.0

        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as landmarker:
            for ts, rgb in frame_iter:
                frame_count += 1
                if ts > max_ts:
                    max_ts = ts

                ts_ms = max(last_ts_ms + 1, int(round(ts * 1000.0)))
                last_ts_ms = ts_ms

                rgb_contig = np.ascontiguousarray(rgb)
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_contig)
                result = landmarker.detect_for_video(mp_img, ts_ms)

                face_lms = getattr(result, "face_landmarks", None) or []
                if not face_lms:
                    observations.append(
                        FrameObservation(timestamp_sec=ts, face_detected=False)
                    )
                else:
                    bboxes = [_landmarks_bbox(lms) for lms in face_lms]
                    multi = len(face_lms) > 1
                    chosen = select_primary_face_index(
                        bboxes=bboxes,
                        policy=face_policy,
                        prev_center=prev_center,
                    )
                    b = bboxes[chosen]
                    prev_center = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5)

                    chosen_lms = face_lms[chosen]
                    h, w = rgb_contig.shape[:2]
                    ear = compute_ear(chosen_lms, width=w, height=h)
                    skin = extract_skin_rgb(rgb_contig, chosen_lms)

                    blendshapes: dict[str, float] = {}
                    all_bs = getattr(result, "face_blendshapes", None) or []
                    if chosen < len(all_bs):
                        for cat in all_bs[chosen]:
                            blendshapes[str(cat.category_name)] = float(cat.score)

                    euler = (0.0, 0.0, 0.0)
                    all_mats = getattr(result, "facial_transformation_matrixes", None) or []
                    if chosen < len(all_mats):
                        euler = matrix_to_euler_deg(np.asarray(all_mats[chosen]))

                    observations.append(
                        FrameObservation(
                            timestamp_sec=ts,
                            face_detected=True,
                            multi_face_detected=multi,
                            ear=ear,
                            blendshapes=blendshapes,
                            euler_deg=euler,
                            skin_rgb=skin,
                            face_bbox=_expand_bbox(b, 0.04),
                            forehead_bbox=_subset_bbox(chosen_lms, FOREHEAD_IDX),
                            left_cheek_bbox=_subset_bbox(chosen_lms, LEFT_CHEEK_IDX),
                            right_cheek_bbox=_subset_bbox(chosen_lms, RIGHT_CHEEK_IDX),
                        )
                    )

                if progress_cb is not None and (frame_count % 15 == 0):
                    progress_cb(frame_count, ts)

        duration = max_ts + (max_ts / max(1, frame_count - 1) if frame_count > 1 and max_ts > 0 else 0.05)
        fps = frame_count / max(duration, 1e-3) if frame_count > 0 else 20.0
        return compute_visual_series(observations, duration_sec=duration, fps=fps)
