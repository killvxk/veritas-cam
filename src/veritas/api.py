from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
import shutil
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from veritas import __version__
from veritas.config import (
    ALLOWED_WHISPER_MODELS,
    DEFAULT_WHISPER_MODEL,
    FEATURE_LABELS,
    SCENE_PRESETS,
    SCENE_PRESET_DESCRIPTIONS,
    SCENE_PRESET_LABELS,
    _TLS_CONFIGURED,
    get_max_upload_bytes,
)
from veritas.models import (
    AnalysisReport,
    FaceSelectionPolicy,
    HistoryItemSummary,
    JobStatusResponse,
    RecalibrateRequest,
    ScenePreset,
)
from veritas.pipeline import JobManager
from veritas.report import render_html_report
from veritas.storage import HistoryStore, validate_job_id

STATIC_DIR = Path(__file__).resolve().parent / "static"


class DemoRequest(BaseModel):
    enable_asr: bool = False
    whisper_model: str = DEFAULT_WHISPER_MODEL
    scene_preset: ScenePreset = "standard_interview"


async def _save_upload_with_limit(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    total = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(dest, "wb") as fout:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"上传视频超过大小限制（上限 {max_bytes // (1024 * 1024)} MB），请裁剪或压缩后重试。",
                    )
                fout.write(chunk)
    except HTTPException:
        dest.unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if total == 0:
        dest.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="上传的视频文件为空，请重新选择有效录像。")
    return total


def _safe_suffix(filename: str | None) -> str:
    if not filename:
        return ".mp4"
    suf = Path(filename).suffix.lower()
    if suf in (".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"):
        return suf
    return ".mp4"


def _ensure_valid_job_id(job_id: str) -> str:
    try:
        return validate_job_id(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(data_dir: Path | str | None = None) -> FastAPI:
    store = HistoryStore(data_dir=data_dir)
    manager = JobManager(store=store)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            manager.shutdown()

    app = FastAPI(title="Veritas Cam 多模态视频分析台", version=__version__, lifespan=lifespan)
    app.state.store = store
    app.state.manager = manager

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> FileResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="前端页面尚未部署。")
        return FileResponse(str(index_file), media_type="text/html; charset=utf-8")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "version": __version__,
            "tls_configured": _TLS_CONFIGURED,
            "max_upload_mb": get_max_upload_bytes() // (1024 * 1024),
            "allowed_whisper_models": list(ALLOWED_WHISPER_MODELS),
            "feature_labels": {
                k: {"label": lbl, "unit": unit}
                for k, (lbl, unit) in FEATURE_LABELS.items()
            },
            "scene_presets": {
                k: {
                    "label": SCENE_PRESET_LABELS[k],
                    "description": SCENE_PRESET_DESCRIPTIONS[k],
                    "weights": v,
                }
                for k, v in SCENE_PRESETS.items()
            },
        }

    @app.get("/api/history", response_model=list[HistoryItemSummary])
    def list_history() -> list[HistoryItemSummary]:
        return manager.list_history()

    @app.post("/api/analyze", response_model=JobStatusResponse)
    async def submit_analyze(
        video: UploadFile = File(...),
        baseline_video: UploadFile | None = File(default=None),
        scene_preset: ScenePreset = Form(default="standard_interview"),
        face_policy: FaceSelectionPolicy = Form(default="largest"),
        baseline_start: float | None = Form(default=None),
        baseline_end: float | None = Form(default=None),
        enable_asr: bool = Form(default=True),
        whisper_model: str = Form(default=DEFAULT_WHISPER_MODEL),
        language: str | None = Form(default=None),
        title: str | None = Form(default=None),
    ) -> JobStatusResponse:
        if whisper_model not in ALLOWED_WHISPER_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的 Whisper 模型：{whisper_model}，可选范围：{', '.join(ALLOWED_WHISPER_MODELS)}。",
            )
        if baseline_start is not None and baseline_end is not None and baseline_end <= baseline_start:
            raise HTTPException(status_code=400, detail="基线结束时间必须大于基线开始时间。")

        max_bytes = get_max_upload_bytes()
        job_id = manager.create_job_id()
        job_dir = store.job_upload_dir(job_id)

        try:
            main_path = job_dir / f"target{_safe_suffix(video.filename)}"
            await _save_upload_with_limit(video, main_path, max_bytes=max_bytes)

            base_path: Path | None = None
            base_name: str | None = None
            if baseline_video is not None and baseline_video.filename:
                base_name = baseline_video.filename
                base_path = job_dir / f"baseline{_safe_suffix(baseline_video.filename)}"
                await _save_upload_with_limit(baseline_video, base_path, max_bytes=max_bytes)

            job_title = (title or "").strip() or (video.filename or "本地录像分析")
            return manager.submit_analysis(
                job_id=job_id,
                title=job_title,
                video_path=main_path,
                baseline_video_path=base_path,
                scene_preset=scene_preset,
                face_policy=face_policy,
                baseline_start=baseline_start,
                baseline_end=baseline_end,
                enable_asr=enable_asr,
                whisper_model=whisper_model,
                language=(language or "").strip() or None,
                video_filename=video.filename,
                baseline_filename=base_name,
            )
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise

    @app.post("/api/demo", response_model=JobStatusResponse)
    def run_demo(req: DemoRequest | None = None) -> JobStatusResponse:
        payload = req or DemoRequest()
        if payload.whisper_model not in ALLOWED_WHISPER_MODELS:
            raise HTTPException(
                status_code=400,
                detail=f"不支持的 Whisper 模型：{payload.whisper_model}。",
            )
        return manager.submit_demo(
            enable_asr=payload.enable_asr,
            whisper_model=payload.whisper_model,
            scene_preset=payload.scene_preset,
        )

    @app.get("/api/jobs/{job_id}", response_model=JobStatusResponse)
    def get_job(job_id: str) -> JobStatusResponse:
        safe_id = _ensure_valid_job_id(job_id)
        status = manager.get_job_status(safe_id)
        if status is None:
            raise HTTPException(status_code=404, detail="未找到该分析任务记录。")
        return status

    @app.get("/api/jobs/{job_id}/video")
    def get_job_video(job_id: str) -> FileResponse:
        safe_id = _ensure_valid_job_id(job_id)
        path = manager.get_video_path(safe_id)
        if path is None:
            raise HTTPException(status_code=404, detail="未找到该任务对应的视频文件。")
        media_map = {
            ".mp4": "video/mp4",
            ".webm": "video/webm",
            ".mov": "video/quicktime",
            ".mkv": "video/x-matroska",
        }
        media_type = media_map.get(path.suffix.lower(), "video/mp4")
        return FileResponse(str(path), media_type=media_type, filename=path.name)

    @app.post("/api/jobs/{job_id}/recalibrate", response_model=AnalysisReport)
    def recalibrate_job(job_id: str, req: RecalibrateRequest) -> AnalysisReport:
        safe_id = _ensure_valid_job_id(job_id)
        try:
            return manager.recalibrate(safe_id, req)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}/report.html", response_class=HTMLResponse)
    def get_job_report_html(job_id: str, download: bool = False) -> HTMLResponse:
        safe_id = _ensure_valid_job_id(job_id)
        status = manager.get_job_status(safe_id)
        if status is None or status.report is None:
            raise HTTPException(status_code=404, detail="报告尚未生成或记录不存在。")
        html_doc = render_html_report(status.report)
        headers: dict[str, str] = {}
        if download:
            headers["Content-Disposition"] = f'attachment; filename="veritas_report_{safe_id}.html"'
        return HTMLResponse(content=html_doc, headers=headers)

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str) -> dict[str, Any]:
        safe_id = _ensure_valid_job_id(job_id)
        try:
            deleted = manager.delete_job(safe_id)
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail="未找到要删除的分析记录。")
        return {"deleted": True, "job_id": safe_id}

    return app


app = create_app()
