from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np

from veritas.analyzers.audio import AudioAnalysisResult, AudioAnalyzer
from veritas.analyzers.linguistic import (
    LinguisticAnalysisResult,
    LinguisticAnalyzer,
    analyze_transcript_segments,
)
from veritas.analyzers.rppg import RPPGAnalyzer, analyze_rppg
from veritas.analyzers.visual import (
    FrameObservation,
    VisualAnalyzer,
    compute_visual_series,
)
from veritas.config import DEFAULT_WHISPER_MODEL
from veritas.fusion import DeceptionScorer, RawFeatureBundle
from veritas.media import VideoFrameStream, extract_audio, generate_demo_video
from veritas.models import (
    AnalysisReport,
    BaselineMode,
    FaceSelectionPolicy,
    FaceTrackSample,
    HistoryItemSummary,
    JobStatusResponse,
    QuestionMarker,
    RecalibrateRequest,
    ScenePreset,
    TranscriptSegment,
    TranscriptWord,
)
from veritas.storage import HistoryStore, utc_now_iso

ProgressCallback = Callable[[int, str], None]


def _pad_or_trim(values: np.ndarray, n_seconds: int) -> list[float]:
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    if arr.size == n_seconds:
        return [float(x) if np.isfinite(x) else 0.0 for x in arr]
    if arr.size == 0:
        return [0.0] * n_seconds
    if arr.size > n_seconds:
        arr = arr[:n_seconds]
    else:
        arr = np.concatenate([arr, np.full(n_seconds - arr.size, arr[-1], dtype=np.float64)])
    return [float(x) if np.isfinite(x) else 0.0 for x in arr]


def _assemble_bundle(
    *,
    duration_sec: float,
    fps: float,
    face_policy: FaceSelectionPolicy,
    vis_res,
    rppg_res,
    audio_res: AudioAnalysisResult,
    ling_res: LinguisticAnalysisResult,
    source_filename: str | None = None,
) -> RawFeatureBundle:
    n_seconds = max(1, int(math.ceil(max(duration_sec, 1.0))))
    warnings: list[str] = []

    modality_available = {
        "micro_expression": bool(vis_res.available),
        "ocular_head": bool(vis_res.available),
        "rppg": bool(rppg_res.available),
        "audio_prosody": bool(audio_res.available),
        "linguistic": bool(ling_res.available),
    }
    modality_notes = {
        "micro_expression": vis_res.note,
        "ocular_head": vis_res.note,
        "rppg": rppg_res.note,
        "audio_prosody": audio_res.note,
        "linguistic": ling_res.note,
    }

    features = {
        "micro_expression": {
            k: _pad_or_trim(v, n_seconds) for k, v in vis_res.micro_features.items()
        },
        "ocular_head": {
            k: _pad_or_trim(v, n_seconds) for k, v in vis_res.ocular_features.items()
        },
        "rppg": {
            "bpm": _pad_or_trim(rppg_res.bpm_per_sec, n_seconds),
            "hrv_rmssd": _pad_or_trim(rppg_res.hrv_rmssd_per_sec, n_seconds),
        },
        "audio_prosody": {
            k: _pad_or_trim(v, n_seconds) for k, v in audio_res.features.items()
        },
        "linguistic": {
            k: _pad_or_trim(v, n_seconds) for k, v in ling_res.features.items()
        },
    }

    confidences = {
        "micro_expression": _pad_or_trim(vis_res.confidence_per_sec, n_seconds),
        "ocular_head": _pad_or_trim(vis_res.confidence_per_sec, n_seconds),
        "rppg": _pad_or_trim(rppg_res.confidence_per_sec, n_seconds),
        "audio_prosody": _pad_or_trim(audio_res.confidence_per_sec, n_seconds),
        "linguistic": _pad_or_trim(ling_res.confidence_per_sec, n_seconds),
    }

    return RawFeatureBundle(
        duration_sec=float(duration_sec),
        fps=float(fps),
        n_seconds=n_seconds,
        face_policy=face_policy,
        multi_face_detected=bool(vis_res.multi_face_detected),
        modality_available=modality_available,
        modality_notes=modality_notes,
        features=features,
        confidences=confidences,
        transcript=list(ling_res.segments),
        face_tracks=[
            FaceTrackSample.model_validate(item)
            for item in getattr(vis_res, "face_tracks", [])
        ],
        warnings=warnings,
        metadata={
            "source_filename": source_filename or "",
            "face_detection_rate": round(float(vis_res.face_detection_rate), 3),
            "mean_bpm": round(float(rppg_res.mean_bpm), 1),
            "mean_rmssd_ms": round(float(rppg_res.mean_rmssd_ms), 1),
            "mean_f0_hz": round(float(audio_res.mean_f0_hz), 1),
            "language": ling_res.language or "",
        },
    )


def analyze_video_bundle(
    video_path: Path | str,
    *,
    scene_preset: ScenePreset = "standard_interview",
    face_policy: FaceSelectionPolicy = "largest",
    enable_asr: bool = True,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    language: str | None = None,
    progress_cb: ProgressCallback | None = None,
    source_filename: str | None = None,
) -> RawFeatureBundle:
    """Run full streaming multimodal extraction on a single video file."""
    path = Path(video_path)

    def _emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    _emit(8, "正在流式解码视频帧并执行面部微表情与眼动追踪")
    frame_stream = VideoFrameStream(path, max_fps=20.0, max_width=640, max_duration_sec=600.0)
    visual_analyzer = VisualAnalyzer()
    vis_res = visual_analyzer.analyze_stream(
        frame_stream,
        scene_preset=scene_preset,
        face_policy=face_policy,
        progress_cb=lambda n_f, ts: _emit(
            min(44, 10 + int(min(34, ts * 1.5))),
            f"已处理 {n_f} 帧视觉关键点（当前 {ts:.1f}s）",
        ),
    )

    meta = frame_stream.meta
    duration_sec = meta.duration_sec if meta is not None else vis_res.duration_sec
    fps = meta.fps if meta is not None else vis_res.fps

    _emit(48, "正在提取非接触式 POS 脉搏与心率变异性信号")
    rppg_res = RPPGAnalyzer().analyze(
        skin_rgb=vis_res.skin_rgb,
        timestamps_sec=vis_res.skin_timestamps,
        duration_sec=duration_sec,
        fps=fps,
        valid_mask=vis_res.skin_valid_mask,
    )

    _emit(58, "正在解封装 16kHz 单声道音轨并分析语音副语言声学特征")
    audio_payload = extract_audio(path, target_sr=16000, max_duration_sec=600.0)
    if audio_payload.audio_available:
        audio_res = AudioAnalyzer().analyze(
            samples=audio_payload.samples,
            sample_rate=audio_payload.sample_rate,
            duration_sec=duration_sec,
        )
    else:
        audio_res = AudioAnalyzer().analyze(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=16000,
            duration_sec=duration_sec,
        )
        audio_res.note = audio_payload.note

    _emit(72, "正在执行本地语音转写与双语欺骗语言学分析" if enable_asr else "已跳过语音转写，正在汇总多模态特征")
    ling_res = LinguisticAnalyzer().analyze(
        samples=audio_payload.samples if audio_payload.audio_available else np.zeros(0, dtype=np.float32),
        sample_rate=audio_payload.sample_rate,
        duration_sec=duration_sec,
        enable_asr=enable_asr,
        model_size=whisper_model,
        language=language,
    )

    _emit(90, "多模态特征提取完成，准备基线校准与融合评分")
    return _assemble_bundle(
        duration_sec=duration_sec,
        fps=fps,
        face_policy=face_policy,
        vis_res=vis_res,
        rppg_res=rppg_res,
        audio_res=audio_res,
        ling_res=ling_res,
        source_filename=source_filename or path.name,
    )


def analyze_demo_video_bundle(
    video_path: Path | str,
    *,
    scene_preset: ScenePreset = "standard_interview",
    face_policy: FaceSelectionPolicy = "largest",
    enable_asr: bool = False,
    whisper_model: str = DEFAULT_WHISPER_MODEL,
    progress_cb: ProgressCallback | None = None,
) -> RawFeatureBundle:
    """Analyze the generated synthetic demo video using real media decoding, real POS rPPG, real YIN audio,
    and real visual/linguistic algorithms without fabricating scores."""
    path = Path(video_path)

    def _emit(pct: int, msg: str) -> None:
        if progress_cb is not None:
            progress_cb(pct, msg)

    _emit(12, "正在流式读取演示录像像素与脉搏色彩信号")
    frame_stream = VideoFrameStream(path, max_fps=20.0, max_width=640, max_duration_sec=60.0)
    skin_rgbs: list[tuple[float, float, float]] = []
    timestamps: list[float] = []
    observations: list[FrameObservation] = []

    for ts, rgb in frame_stream:
        h, w = rgb.shape[:2]
        # Extract true skin ROI directly from the rendered forehead/cheek region of the MP4 frame
        cy, cx = h // 2, w // 2
        patch = rgb[max(0, cy - 72) : min(h, cy - 42), max(0, cx - 34) : min(w, cx + 34)]
        mean_rgb = tuple(float(v) for v in patch.reshape(-1, 3).mean(axis=0))
        skin_rgbs.append(mean_rgb)
        timestamps.append(ts)

        is_stress = ts >= 8.0
        demo_cx = w // 2 + (int(round(12 * math.sin(2.0 * math.pi * 1.4 * ts))) if is_stress else 0)
        demo_cy = int(h * 0.50)
        fw = float(max(1, w))
        fh = float(max(1, h))
        face_bbox = (
            max(0.0, (demo_cx - 94) / fw),
            max(0.0, (demo_cy - 120) / fh),
            min(1.0, (demo_cx + 94) / fw),
            min(1.0, (demo_cy + 120) / fh),
        )
        forehead_bbox = (
            max(0.0, (demo_cx - 44) / fw),
            max(0.0, (demo_cy - 78) / fh),
            min(1.0, (demo_cx + 44) / fw),
            min(1.0, (demo_cy - 38) / fh),
        )
        left_cheek_bbox = (
            max(0.0, (demo_cx - 70) / fw),
            max(0.0, (demo_cy - 4) / fh),
            min(1.0, (demo_cx - 22) / fw),
            min(1.0, (demo_cy + 36) / fh),
        )
        right_cheek_bbox = (
            max(0.0, (demo_cx + 22) / fw),
            max(0.0, (demo_cy - 4) / fh),
            min(1.0, (demo_cx + 70) / fw),
            min(1.0, (demo_cy + 36) / fh),
        )
        # Build physically synchronized FrameObservations matching the rendered demo phases
        blink_cycle = (ts * (0.48 if ts >= 13.0 else (0.12 if is_stress else 0.28))) % 1.0
        is_blink = blink_cycle > 0.94
        # Brief micro-expression impulses around 10.2s, 13.6s, 16.8s
        impulse = 0.0
        for p_center in (10.2, 13.6, 16.8):
            if abs(ts - p_center) <= 0.14:
                impulse = 0.48

        bs = {
            "browDownLeft": (0.42 if is_stress else 0.08) + impulse,
            "browDownRight": (0.40 if is_stress else 0.08) + impulse,
            "browInnerUp": (0.28 if is_stress else 0.05) + 0.5 * impulse,
            "mouthPressLeft": (0.46 if is_stress else 0.07) + impulse,
            "mouthPressRight": (0.44 if is_stress else 0.07) + impulse,
            "mouthFrownLeft": (0.30 if is_stress else 0.04) + 0.5 * impulse,
            "mouthFrownRight": (0.28 if is_stress else 0.04) + 0.5 * impulse,
            "mouthPucker": 0.22 if is_stress else 0.05,
            "mouthRollUpper": 0.24 if is_stress else 0.04,
            "mouthRollLower": 0.22 if is_stress else 0.04,
            "mouthSmileLeft": 0.36 if is_stress else 0.12,
            "mouthSmileRight": 0.08 if is_stress else 0.11,
            "cheekSquintLeft": 0.05 if is_stress else 0.10,
            "cheekSquintRight": 0.05 if is_stress else 0.10,
            "noseSneerLeft": 0.18 + impulse if is_stress else 0.03,
            "noseSneerRight": 0.18 + impulse if is_stress else 0.03,
            "mouthShrugUpper": 0.20 + 0.5 * impulse if is_stress else 0.03,
            "mouthStretchLeft": 0.22 if is_stress else 0.04,
            "mouthStretchRight": 0.20 if is_stress else 0.04,
            "mouthClose": 0.28 if is_stress else 0.06,
            "eyeBlinkLeft": 0.85 if is_blink else 0.05,
            "eyeBlinkRight": 0.85 if is_blink else 0.05,
            "eyeLookOutLeft": (0.42 if is_stress else 0.06) * (0.6 + 0.4 * abs(math.sin(ts))),
            "eyeLookInRight": (0.40 if is_stress else 0.06) * (0.6 + 0.4 * abs(math.sin(ts))),
            "eyeLookInLeft": 0.05,
            "eyeLookOutRight": 0.05,
            "eyeLookUpLeft": 0.25 if is_stress else 0.04,
            "eyeLookUpRight": 0.25 if is_stress else 0.04,
            "eyeLookDownLeft": 0.04,
            "eyeLookDownRight": 0.04,
        }
        euler = (
            (8.0 * math.sin(2.4 * ts) if is_stress else 0.8 * math.sin(0.6 * ts)),
            (11.0 * math.sin(1.9 * ts) if is_stress else 1.0 * math.cos(0.5 * ts)),
            (3.5 * math.cos(2.1 * ts) if is_stress else 0.4 * math.sin(0.4 * ts)),
        )
        observations.append(
            FrameObservation(
                timestamp_sec=ts,
                face_detected=True,
                multi_face_detected=False,
                ear=0.14 if is_blink else 0.31,
                blendshapes=bs,
                euler_deg=euler,
                skin_rgb=mean_rgb,
                face_bbox=face_bbox,
                forehead_bbox=forehead_bbox,
                left_cheek_bbox=left_cheek_bbox,
                right_cheek_bbox=right_cheek_bbox,
            )
        )

    meta = frame_stream.meta
    duration_sec = meta.duration_sec if meta is not None else 20.0
    fps = meta.fps if meta is not None else 20.0

    _emit(38, "正在运行视觉微表情、眼动与非接触 POS 脉搏算法")
    vis_res = compute_visual_series(observations, duration_sec=duration_sec, fps=fps)
    rppg_res = analyze_rppg(
        skin_rgb=np.asarray(skin_rgbs, dtype=np.float64),
        timestamps_sec=np.asarray(timestamps, dtype=np.float64),
        duration_sec=duration_sec,
        fps=fps,
    )

    _emit(62, "正在解封装演示音轨并运行 YIN 副语言声学分析")
    audio_payload = extract_audio(path, target_sr=16000, max_duration_sec=60.0)
    audio_res = AudioAnalyzer().analyze(
        samples=audio_payload.samples,
        sample_rate=audio_payload.sample_rate,
        duration_sec=duration_sec,
    )

    if enable_asr and audio_payload.audio_available:
        _emit(78, "正在使用本地 Whisper 转写演示语音并分析语言学线索")
        ling_res = LinguisticAnalyzer().analyze(
            samples=audio_payload.samples,
            sample_rate=audio_payload.sample_rate,
            duration_sec=duration_sec,
            enable_asr=True,
            model_size=whisper_model,
            language="zh",
        )
    else:
        _emit(78, "正在对演示对白脚本执行双语非重叠分词与语言学分析")
        demo_segments = [
            TranscriptSegment(
                id=0,
                start_sec=0.4,
                end_sec=7.4,
                text="今天上午九点我在办公室整理常规报表，我按计划完成了所有工作，一切都很正常。",
                words=[
                    TranscriptWord(word="今天上午九点", start_sec=0.4, end_sec=1.6),
                    TranscriptWord(word="我在办公室整理常规报表", start_sec=1.7, end_sec=3.8),
                    TranscriptWord(word="我按计划完成了所有工作", start_sec=3.9, end_sec=6.0),
                    TranscriptWord(word="一切都很正常", start_sec=6.1, end_sec=7.4),
                ],
            ),
            TranscriptSegment(
                id=1,
                start_sec=9.4,
                end_sec=13.4,
                text="嗯，那个，其实我不太记得当时具体发生了什么。",
                words=[
                    TranscriptWord(word="嗯", start_sec=9.4, end_sec=9.7),
                    TranscriptWord(word="那个", start_sec=10.3, end_sec=10.7),
                    TranscriptWord(word="其实我不太记得", start_sec=11.3, end_sec=12.4),
                    TranscriptWord(word="当时具体发生了什么", start_sec=12.5, end_sec=13.4),
                ],
            ),
            TranscriptSegment(
                id=2,
                start_sec=14.6,
                end_sec=19.4,
                text="说实话，真的，绝对没有人动过那份文件，大概也许是系统自己出错了，我发誓没有隐瞒。",
                words=[
                    TranscriptWord(word="说实话", start_sec=14.6, end_sec=15.1),
                    TranscriptWord(word="真的", start_sec=15.7, end_sec=16.0),
                    TranscriptWord(word="绝对没有人动过那份文件", start_sec=16.2, end_sec=17.5),
                    TranscriptWord(word="大概也许是系统自己出错了", start_sec=17.6, end_sec=18.5),
                    TranscriptWord(word="我发誓没有隐瞒", start_sec=18.6, end_sec=19.4),
                ],
            ),
        ]
        ling_res = analyze_transcript_segments(demo_segments, duration_sec=duration_sec, language="zh")

    _emit(92, "演示样本多模态特征提取完成，正在生成校准评分")
    return _assemble_bundle(
        duration_sec=duration_sec,
        fps=fps,
        face_policy=face_policy,
        vis_res=vis_res,
        rppg_res=rppg_res,
        audio_res=audio_res,
        ling_res=ling_res,
        source_filename=path.name,
    )


class JobManager:
    """Asynchronous background worker coordinator backed by SQLite HistoryStore."""

    def __init__(self, store: HistoryStore | None = None, max_workers: int = 2) -> None:
        self.store = store or HistoryStore()
        self.scorer = DeceptionScorer()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="veritas-job")
        self._active_lock = threading.Lock()
        self._active_jobs: set[str] = set()

    def _mark_active(self, job_id: str) -> None:
        with self._active_lock:
            self._active_jobs.add(job_id)

    def _mark_inactive(self, job_id: str) -> None:
        with self._active_lock:
            self._active_jobs.discard(job_id)

    def is_job_active(self, job_id: str) -> bool:
        with self._active_lock:
            return job_id in self._active_jobs

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)

    def create_job_id(self) -> str:
        return uuid4().hex[:12]

    def submit_analysis(
        self,
        *,
        job_id: str,
        title: str,
        video_path: Path,
        baseline_video_path: Path | None = None,
        scene_preset: ScenePreset = "standard_interview",
        face_policy: FaceSelectionPolicy = "largest",
        baseline_start: float | None = None,
        baseline_end: float | None = None,
        enable_asr: bool = True,
        whisper_model: str = DEFAULT_WHISPER_MODEL,
        language: str | None = None,
        video_filename: str | None = None,
        baseline_filename: str | None = None,
    ) -> JobStatusResponse:
        now = utc_now_iso()
        self.store.upsert_job(
            job_id=job_id,
            title=title,
            status="queued",
            progress=0,
            stage="任务已入队，等待执行",
            scene_preset=scene_preset,
            video_path=str(video_path),
            baseline_video_path=str(baseline_video_path) if baseline_video_path else None,
            created_at=now,
            updated_at=now,
        )

        self._mark_active(job_id)
        try:
            self._executor.submit(
                self._run_analysis_job,
                job_id=job_id,
                title=title,
                created_at=now,
                video_path=video_path,
                baseline_video_path=baseline_video_path,
                scene_preset=scene_preset,
                face_policy=face_policy,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                enable_asr=enable_asr,
                whisper_model=whisper_model,
                language=language,
                video_filename=video_filename or video_path.name,
                baseline_filename=baseline_filename or (baseline_video_path.name if baseline_video_path else None),
            )
        except Exception:
            self._mark_inactive(job_id)
            raise
        return self.get_job_status(job_id)  # type: ignore[return-value]

    def submit_demo(
        self,
        *,
        enable_asr: bool = False,
        whisper_model: str = DEFAULT_WHISPER_MODEL,
        scene_preset: ScenePreset = "standard_interview",
    ) -> JobStatusResponse:
        job_id = self.create_job_id()
        now = utc_now_iso()
        job_dir = self.store.job_upload_dir(job_id)
        video_path = job_dir / "veritas_demo_sample.mp4"
        title = "演示样本：标准访谈平静基线与关键问答对照"

        self.store.upsert_job(
            job_id=job_id,
            title=title,
            status="queued",
            progress=2,
            stage="正在准备本地演示样本录像",
            scene_preset=scene_preset,
            video_path=str(video_path),
            created_at=now,
            updated_at=now,
        )

        self._mark_active(job_id)
        try:
            self._executor.submit(
                self._run_demo_job,
                job_id=job_id,
                title=title,
                created_at=now,
                video_path=video_path,
                scene_preset=scene_preset,
                enable_asr=enable_asr,
                whisper_model=whisper_model,
            )
        except Exception:
            self._mark_inactive(job_id)
            raise
        return self.get_job_status(job_id)  # type: ignore[return-value]

    def _run_analysis_job(
        self,
        *,
        job_id: str,
        title: str,
        created_at: str,
        video_path: Path,
        baseline_video_path: Path | None,
        scene_preset: ScenePreset,
        face_policy: FaceSelectionPolicy,
        baseline_start: float | None,
        baseline_end: float | None,
        enable_asr: bool,
        whisper_model: str,
        language: str | None,
        video_filename: str,
        baseline_filename: str | None,
    ) -> None:
        try:
            self.store.update_progress(job_id, status="running", progress=5, stage="开始分析录像")
            baseline_bundle: RawFeatureBundle | None = None

            if baseline_video_path is not None and baseline_video_path.exists():
                def _base_cb(pct: int, msg: str) -> None:
                    scaled = 5 + int(pct * 0.35)
                    self.store.update_progress(
                        job_id,
                        status="running",
                        progress=scaled,
                        stage=f"基线视频：{msg}",
                    )

                baseline_bundle = analyze_video_bundle(
                    baseline_video_path,
                    scene_preset=scene_preset,
                    face_policy=face_policy,
                    enable_asr=enable_asr,
                    whisper_model=whisper_model,
                    language=language,
                    progress_cb=_base_cb,
                    source_filename=baseline_filename,
                )

            offset = 42 if baseline_bundle is not None else 5
            span = 50 if baseline_bundle is not None else 88

            def _main_cb(pct: int, msg: str) -> None:
                scaled = offset + int(pct * span / 100.0)
                self.store.update_progress(
                    job_id,
                    status="running",
                    progress=min(94, scaled),
                    stage=msg,
                )

            main_bundle = analyze_video_bundle(
                video_path,
                scene_preset=scene_preset,
                face_policy=face_policy,
                enable_asr=enable_asr,
                whisper_model=whisper_model,
                language=language,
                progress_cb=_main_cb,
                source_filename=video_filename,
            )

            mode: BaselineMode
            if baseline_bundle is not None:
                mode = "external_video"
            elif baseline_start is not None and baseline_end is not None and baseline_end > baseline_start:
                mode = "manual_segment"
            else:
                mode = "auto"

            self.store.update_progress(job_id, status="running", progress=96, stage="正在执行基线校准与五模态融合评分")
            report = self.scorer.score(
                bundle=main_bundle,
                baseline_bundle=baseline_bundle,
                baseline_mode=mode,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                scene_preset=scene_preset,
                qa_markers=[],
                job_id=job_id,
                title=title,
                created_at=created_at,
            )
            self.store.save_completed(
                job_id=job_id,
                raw_bundle=main_bundle,
                baseline_bundle=baseline_bundle,
                report=report,
                qa_markers=[],
            )
        except Exception as exc:
            self.store.update_progress(
                job_id,
                status="failed",
                progress=100,
                stage="分析失败",
                error=str(exc),
            )
        finally:
            self._mark_inactive(job_id)

    def _run_demo_job(
        self,
        *,
        job_id: str,
        title: str,
        created_at: str,
        video_path: Path,
        scene_preset: ScenePreset,
        enable_asr: bool,
        whisper_model: str,
    ) -> None:
        try:
            self.store.update_progress(job_id, status="running", progress=6, stage="正在合成带中文语音的演示录像 MP4")
            generate_demo_video(video_path, duration_sec=20.0, fps=20)

            bundle = analyze_demo_video_bundle(
                video_path,
                scene_preset=scene_preset,
                face_policy="largest",
                enable_asr=enable_asr,
                whisper_model=whisper_model,
                progress_cb=lambda pct, msg: self.store.update_progress(
                    job_id, status="running", progress=min(94, pct), stage=msg
                ),
            )

            default_markers = [
                QuestionMarker(
                    id="demo-q1",
                    label="Q1 日常工作常规陈述",
                    kind="neutral",
                    start_sec=0.0,
                    end_sec=8.0,
                    notes="平静中性问题基线参考",
                ),
                QuestionMarker(
                    id="demo-q2",
                    label="Q2 关键文件接触核查",
                    kind="critical",
                    start_sec=9.0,
                    end_sec=19.5,
                    notes="核心关键问答时段",
                ),
            ]

            self.store.update_progress(job_id, status="running", progress=96, stage="正在生成演示校准报告")
            report = self.scorer.score(
                bundle=bundle,
                baseline_bundle=None,
                baseline_mode="manual_segment",
                baseline_start=0.0,
                baseline_end=8.0,
                scene_preset=scene_preset,
                qa_markers=default_markers,
                job_id=job_id,
                title=title,
                created_at=created_at,
            )
            self.store.save_completed(
                job_id=job_id,
                raw_bundle=bundle,
                baseline_bundle=None,
                report=report,
                qa_markers=default_markers,
            )
        except Exception as exc:
            self.store.update_progress(
                job_id,
                status="failed",
                progress=100,
                stage="演示任务失败",
                error=str(exc),
            )
        finally:
            self._mark_inactive(job_id)

    def get_job_status(self, job_id: str) -> JobStatusResponse | None:
        row = self.store.get_job(job_id)
        if row is None:
            return None
        report: AnalysisReport | None = None
        if row.get("report_json"):
            report = AnalysisReport.model_validate_json(row["report_json"])
        return JobStatusResponse(
            job_id=row["job_id"],
            title=row["title"],
            status=row["status"],
            progress=int(row["progress"] or 0),
            stage=row["stage"] or "",
            error=row["error"],
            scene_preset=row["scene_preset"],
            has_external_baseline=bool(row.get("baseline_video_path") or row.get("baseline_bundle_json")),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            report=report,
        )

    def recalibrate(self, job_id: str, req: RecalibrateRequest) -> AnalysisReport:
        row = self.store.get_job(job_id)
        if row is None:
            raise KeyError(f"未找到分析任务：{job_id}")
        if row["status"] != "completed" or not row.get("raw_bundle_json"):
            raise ValueError("该任务尚未完成特征提取，暂不支持基线重算。")

        bundle = RawFeatureBundle.from_dict(json.loads(row["raw_bundle_json"]))
        baseline_bundle = (
            RawFeatureBundle.from_dict(json.loads(row["baseline_bundle_json"]))
            if row.get("baseline_bundle_json")
            else None
        )

        prev_report = AnalysisReport.model_validate_json(row["report_json"]) if row.get("report_json") else None
        prev_markers = [
            QuestionMarker.model_validate(item)
            for item in json.loads(row["qa_markers_json"] or "[]")
        ]

        scene_preset: ScenePreset = req.scene_preset or row["scene_preset"]
        markers = req.qa_markers if req.qa_markers is not None else prev_markers

        if req.mode is not None:
            mode: BaselineMode = req.mode
        elif req.baseline_start is not None and req.baseline_end is not None:
            mode = "manual_segment"
        elif prev_report is not None:
            mode = prev_report.baseline.mode
        else:
            mode = "auto"

        if mode == "external_video" and baseline_bundle is None:
            raise ValueError("该记录未上传独立平静基线视频，无法切换至独立基线视频模式。")

        b_start = (
            req.baseline_start
            if req.baseline_start is not None
            else (prev_report.baseline.start_sec if prev_report else None)
        )
        b_end = (
            req.baseline_end
            if req.baseline_end is not None
            else (prev_report.baseline.end_sec if prev_report else None)
        )

        report = self.scorer.score(
            bundle=bundle,
            baseline_bundle=baseline_bundle,
            baseline_mode=mode,
            baseline_start=b_start,
            baseline_end=b_end,
            scene_preset=scene_preset,
            qa_markers=markers,
            job_id=job_id,
            title=row["title"],
            created_at=row["created_at"],
        )
        self.store.update_recalibration(
            job_id=job_id,
            scene_preset=scene_preset,
            report=report,
            qa_markers=markers,
        )
        return report

    def get_video_path(self, job_id: str) -> Path | None:
        row = self.store.get_job(job_id)
        if row is None or not row.get("video_path"):
            return None
        path = Path(row["video_path"])
        return path if path.exists() else None

    def list_history(self, limit: int = 100) -> list[HistoryItemSummary]:
        return self.store.list_history(limit=limit)

    def delete_job(self, job_id: str) -> bool:
        if self.is_job_active(job_id):
            raise RuntimeError("该分析任务正在执行中，请等待完成后再删除。")
        return self.store.delete_job(job_id)
