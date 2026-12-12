from __future__ import annotations

from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator

ScenePreset = Literal["standard_interview", "multi_person", "compressed_remote"]
FaceSelectionPolicy = Literal["largest", "left", "right", "center"]
BaselineMode = Literal["auto", "manual_segment", "external_video"]
QuestionKind = Literal["neutral", "critical", "control"]
RiskLevel = Literal["low", "moderate", "elevated"]
JobState = Literal["queued", "running", "completed", "failed"]


class QuestionMarker(BaseModel):
    id: str = Field(default_factory=lambda: uuid4().hex[:8])
    label: str = Field(min_length=1, max_length=120)
    kind: QuestionKind = "critical"
    start_sec: float = Field(ge=0.0)
    end_sec: float = Field(gt=0.0)
    notes: str = ""

    @model_validator(mode="after")
    def _validate_range(self) -> QuestionMarker:
        if self.end_sec <= self.start_sec:
            raise ValueError("问答标记结束时间必须大于开始时间")
        return self


class QuestionComparisonRow(BaseModel):
    marker_id: str
    label: str
    kind: QuestionKind
    start_sec: float
    end_sec: float
    avg_score: float
    peak_score: float
    delta_vs_baseline: float
    risk_level: RiskLevel
    risk_label: str
    triggered_modalities: list[str] = Field(default_factory=list)
    transcript_excerpt: str = ""


class ModalitySummary(BaseModel):
    key: str
    name: str
    available: bool
    score: float
    peak_score: float
    confidence: float
    weight: float
    baseline_stats: dict[str, float] = Field(default_factory=dict)
    key_metrics: dict[str, float] = Field(default_factory=dict)
    note: str = ""


class TimelinePoint(BaseModel):
    t: float
    overall: float
    micro_expression: float
    ocular_head: float
    rppg: float
    audio_prosody: float
    linguistic: float
    confidence: float
    bpm: float | None = None
    f0_hz: float | None = None
    blink_rate: float | None = None


class AnomalyEvent(BaseModel):
    id: str
    start_sec: float
    end_sec: float
    peak_sec: float
    peak_score: float
    avg_score: float
    risk_level: RiskLevel
    modalities: list[str] = Field(default_factory=list)
    summary: str
    evidence: list[str] = Field(default_factory=list)
    transcript_excerpt: str = ""


class TranscriptWord(BaseModel):
    word: str
    start_sec: float
    end_sec: float
    probability: float = 1.0


class TranscriptCue(BaseModel):
    category: str
    category_label: str
    text: str
    start_char: int
    end_char: int


class TranscriptSegment(BaseModel):
    id: int
    start_sec: float
    end_sec: float
    text: str
    words: list[TranscriptWord] = Field(default_factory=list)
    cues: list[TranscriptCue] = Field(default_factory=list)
    response_latency_sec: float = 0.0
    intra_pause_count: int = 0
    risk_score: float = 0.0


class BaselineSpec(BaseModel):
    mode: BaselineMode
    start_sec: float | None = None
    end_sec: float | None = None
    external_video_name: str | None = None
    baseline_avg_score: float = 0.0
    description: str = ""


class FaceTrackSample(BaseModel):
    t: float
    detected: bool = True
    bbox: list[float] = Field(default_factory=list)
    forehead: list[float] = Field(default_factory=list)
    left_cheek: list[float] = Field(default_factory=list)
    right_cheek: list[float] = Field(default_factory=list)


class AnalysisReport(BaseModel):
    job_id: str = ""
    title: str = ""
    created_at: str = ""
    duration_sec: float
    fps: float
    scene_preset: ScenePreset
    scene_preset_label: str
    face_policy: FaceSelectionPolicy = "largest"
    overall_score: float
    peak_score: float
    risk_level: RiskLevel
    risk_label: str
    overall_confidence: float
    multi_face_detected: bool = False
    has_external_baseline: bool = False
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str
    baseline: BaselineSpec
    modalities: dict[str, ModalitySummary]
    timeline: list[TimelinePoint]
    anomalies: list[AnomalyEvent]
    qa_markers: list[QuestionMarker] = Field(default_factory=list)
    qa_comparison: list[QuestionComparisonRow] = Field(default_factory=list)
    transcript: list[TranscriptSegment] = Field(default_factory=list)
    face_tracks: list[FaceTrackSample] = Field(default_factory=list)


class HistoryItemSummary(BaseModel):
    job_id: str
    title: str
    status: JobState
    scene_preset: ScenePreset
    duration_sec: float
    overall_score: float | None = None
    risk_level: RiskLevel | None = None
    risk_label: str = ""
    has_external_baseline: bool = False
    created_at: str
    updated_at: str


class JobStatusResponse(BaseModel):
    job_id: str
    title: str
    status: JobState
    progress: int
    stage: str
    error: str | None = None
    scene_preset: ScenePreset
    has_external_baseline: bool = False
    created_at: str
    updated_at: str
    report: AnalysisReport | None = None


class RecalibrateRequest(BaseModel):
    mode: BaselineMode | None = None
    baseline_start: float | None = Field(default=None, ge=0.0)
    baseline_end: float | None = Field(default=None, gt=0.0)
    scene_preset: ScenePreset | None = None
    qa_markers: list[QuestionMarker] | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> RecalibrateRequest:
        if (
            self.baseline_start is not None
            and self.baseline_end is not None
            and self.baseline_end <= self.baseline_start
        ):
            raise ValueError("基线结束时间必须大于开始时间")
        return self
