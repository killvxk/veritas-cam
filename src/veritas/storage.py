from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import json
import re
import shutil
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from veritas.config import RISK_LABELS, get_data_dir
from veritas.fusion import RawFeatureBundle
from veritas.models import AnalysisReport, HistoryItemSummary, QuestionMarker, ScenePreset

_JOB_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{4,64}$")


def validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not _JOB_ID_RE.fullmatch(job_id):
        raise ValueError("非法的任务编号。")
    return job_id


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HistoryStore:
    """SQLite WAL-backed local persistence for analysis jobs, raw feature bundles, and reports."""

    def __init__(self, data_dir: Path | str | None = None) -> None:
        self.data_dir = Path(data_dir) if data_dir is not None else get_data_dir()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir = self.data_dir / "uploads"
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "veritas_history.db"
        self._lock = threading.Lock()
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0, check_same_thread=False)
        try:
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    status TEXT NOT NULL,
                    progress INTEGER NOT NULL DEFAULT 0,
                    stage TEXT NOT NULL DEFAULT '',
                    error TEXT,
                    scene_preset TEXT NOT NULL DEFAULT 'standard_interview',
                    video_path TEXT,
                    baseline_video_path TEXT,
                    duration_sec REAL NOT NULL DEFAULT 0.0,
                    overall_score REAL,
                    risk_level TEXT,
                    raw_bundle_json TEXT,
                    baseline_bundle_json TEXT,
                    report_json TEXT,
                    qa_markers_json TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs(created_at DESC)"
            )
            conn.execute(
                """
                UPDATE jobs
                SET status = 'failed',
                    stage = '服务重启导致任务中断',
                    error = '分析执行过程中服务重启或异常退出，请重新提交分析。',
                    updated_at = ?
                WHERE status IN ('queued', 'running')
                """,
                (utc_now_iso(),),
            )
            conn.commit()

    def job_upload_dir(self, job_id: str) -> Path:
        safe_id = validate_job_id(job_id)
        path = (self.uploads_dir / safe_id).resolve()
        if self.uploads_dir.resolve() not in path.parents:
            raise ValueError("非法的任务目录路径。")
        path.mkdir(parents=True, exist_ok=True)
        return path

    def upsert_job(
        self,
        *,
        job_id: str,
        title: str,
        status: str,
        progress: int,
        stage: str,
        scene_preset: ScenePreset,
        video_path: str | None = None,
        baseline_video_path: str | None = None,
        error: str | None = None,
        duration_sec: float = 0.0,
        overall_score: float | None = None,
        risk_level: str | None = None,
        raw_bundle_json: str | None = None,
        baseline_bundle_json: str | None = None,
        report_json: str | None = None,
        qa_markers_json: str | None = None,
        created_at: str | None = None,
        updated_at: str | None = None,
    ) -> None:
        now = utc_now_iso()
        c_at = created_at or now
        u_at = updated_at or now
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO jobs (
                    job_id, title, status, progress, stage, error, scene_preset,
                    video_path, baseline_video_path, duration_sec, overall_score,
                    risk_level, raw_bundle_json, baseline_bundle_json,
                    report_json, qa_markers_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(job_id) DO UPDATE SET
                    title = excluded.title,
                    status = excluded.status,
                    progress = excluded.progress,
                    stage = excluded.stage,
                    error = excluded.error,
                    scene_preset = excluded.scene_preset,
                    video_path = COALESCE(excluded.video_path, jobs.video_path),
                    baseline_video_path = COALESCE(excluded.baseline_video_path, jobs.baseline_video_path),
                    duration_sec = excluded.duration_sec,
                    overall_score = excluded.overall_score,
                    risk_level = excluded.risk_level,
                    raw_bundle_json = COALESCE(excluded.raw_bundle_json, jobs.raw_bundle_json),
                    baseline_bundle_json = COALESCE(excluded.baseline_bundle_json, jobs.baseline_bundle_json),
                    report_json = COALESCE(excluded.report_json, jobs.report_json),
                    qa_markers_json = COALESCE(excluded.qa_markers_json, jobs.qa_markers_json),
                    updated_at = excluded.updated_at
                """,
                (
                    job_id,
                    title,
                    status,
                    int(progress),
                    stage,
                    error,
                    scene_preset,
                    video_path,
                    baseline_video_path,
                    float(duration_sec),
                    overall_score,
                    risk_level,
                    raw_bundle_json,
                    baseline_bundle_json,
                    report_json,
                    qa_markers_json,
                    c_at,
                    u_at,
                ),
            )
            conn.commit()

    def update_progress(
        self,
        job_id: str,
        *,
        status: str,
        progress: int,
        stage: str,
        error: str | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = ?, progress = ?, stage = ?, error = ?, updated_at = ?
                WHERE job_id = ?
                """,
                (status, int(progress), stage, error, utc_now_iso(), job_id),
            )
            conn.commit()

    def save_completed(
        self,
        *,
        job_id: str,
        raw_bundle: RawFeatureBundle,
        baseline_bundle: RawFeatureBundle | None,
        report: AnalysisReport,
        qa_markers: list[QuestionMarker],
    ) -> None:
        raw_json = json.dumps(raw_bundle.to_dict(), ensure_ascii=False)
        base_json = json.dumps(baseline_bundle.to_dict(), ensure_ascii=False) if baseline_bundle else None
        rep_json = report.model_dump_json()
        qa_json = json.dumps([m.model_dump() for m in qa_markers], ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET status = 'completed',
                    progress = 100,
                    stage = '分析完成',
                    error = NULL,
                    scene_preset = ?,
                    duration_sec = ?,
                    overall_score = ?,
                    risk_level = ?,
                    raw_bundle_json = ?,
                    baseline_bundle_json = ?,
                    report_json = ?,
                    qa_markers_json = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    report.scene_preset,
                    float(report.duration_sec),
                    float(report.overall_score),
                    report.risk_level,
                    raw_json,
                    base_json,
                    rep_json,
                    qa_json,
                    utc_now_iso(),
                    job_id,
                ),
            )
            conn.commit()

    def update_recalibration(
        self,
        *,
        job_id: str,
        scene_preset: ScenePreset,
        report: AnalysisReport,
        qa_markers: list[QuestionMarker],
    ) -> None:
        rep_json = report.model_dump_json()
        qa_json = json.dumps([m.model_dump() for m in qa_markers], ensure_ascii=False)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE jobs
                SET scene_preset = ?,
                    overall_score = ?,
                    risk_level = ?,
                    report_json = ?,
                    qa_markers_json = ?,
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    scene_preset,
                    float(report.overall_score),
                    report.risk_level,
                    rep_json,
                    qa_json,
                    utc_now_iso(),
                    job_id,
                ),
            )
            conn.commit()

    def get_job(self, job_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
            return dict(row) if row is not None else None

    def list_history(self, limit: int = 100) -> list[HistoryItemSummary]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT job_id, title, status, scene_preset, duration_sec,
                       overall_score, risk_level, baseline_video_path,
                       baseline_bundle_json, created_at, updated_at
                FROM jobs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

        items: list[HistoryItemSummary] = []
        for row in rows:
            r_lvl = row["risk_level"]
            items.append(
                HistoryItemSummary(
                    job_id=row["job_id"],
                    title=row["title"],
                    status=row["status"],
                    scene_preset=row["scene_preset"],
                    duration_sec=float(row["duration_sec"] or 0.0),
                    overall_score=float(row["overall_score"]) if row["overall_score"] is not None else None,
                    risk_level=r_lvl,
                    risk_label=RISK_LABELS.get(r_lvl, "") if r_lvl else "",
                    has_external_baseline=bool(row["baseline_video_path"] or row["baseline_bundle_json"]),
                    created_at=row["created_at"],
                    updated_at=row["updated_at"],
                )
            )
        return items

    def delete_job(self, job_id: str) -> bool:
        safe_id = validate_job_id(job_id)
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT video_path, baseline_video_path FROM jobs WHERE job_id = ?",
                (safe_id,),
            ).fetchone()
            if row is None:
                return False
            conn.execute("DELETE FROM jobs WHERE job_id = ?", (safe_id,))
            conn.commit()

        # Remove uploaded files and job directory inside uploads_dir
        uploads_resolved = self.uploads_dir.resolve()
        job_dir = (self.uploads_dir / safe_id).resolve()
        if job_dir.exists() and uploads_resolved in job_dir.parents:
            shutil.rmtree(job_dir, ignore_errors=True)

        uploads_resolved = self.uploads_dir.resolve()
        for path_str in (row["video_path"], row["baseline_video_path"]):
            if not path_str:
                continue
            p = Path(path_str)
            try:
                resolved = p.resolve()
                if resolved.exists() and uploads_resolved in resolved.parents:
                    resolved.unlink(missing_ok=True)
            except OSError:
                pass
        return True
