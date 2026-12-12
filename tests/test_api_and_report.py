from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from veritas.api import create_app
from conftest import make_synthetic_mp4


def _wait_for_job(client: TestClient, job_id: str, timeout_sec: float = 35.0) -> dict:
    deadline = time.monotonic() + timeout_sec
    last = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        last = resp.json()
        if last["status"] in ("completed", "failed"):
            return last
        time.sleep(0.2)
    raise AssertionError(f"Job {job_id} did not finish within {timeout_sec}s: {last}")


def test_full_api_lifecycle_demo_recalibrate_html_range_persistence_and_delete(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # 1. Health & frontend landing page
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert "compressed_remote" in health.json()["scene_presets"]

    root = client.get("/")
    assert root.status_code == 200
    assert "Veritas Cam" in root.text

    # 2. Demo job submission & polling
    demo = client.post("/api/demo", json={"enable_asr": False, "scene_preset": "standard_interview"})
    assert demo.status_code == 200
    job_id = demo.json()["job_id"]
    finished = _wait_for_job(client, job_id)
    assert finished["status"] == "completed", finished
    report = finished["report"]
    assert report["overall_score"] > 40.0
    assert len(report["timeline"]) >= 18
    assert len(report["face_tracks"]) >= 50
    sample_ft = report["face_tracks"][0]
    assert sample_ft["detected"] is True
    assert len(sample_ft["bbox"]) == 4 and len(sample_ft["forehead"]) == 4

    # 3. Video Range response for HTML5 seeking
    vid_resp = client.get(f"/api/jobs/{job_id}/video", headers={"Range": "bytes=0-2047"})
    assert vid_resp.status_code in (200, 206)
    assert len(vid_resp.content) > 0

    # 4. Recalibrate baseline + scene_preset + qa_markers
    recal = client.post(
        f"/api/jobs/{job_id}/recalibrate",
        json={
            "mode": "manual_segment",
            "baseline_start": 0.0,
            "baseline_end": 7.5,
            "scene_preset": "compressed_remote",
            "qa_markers": [
                {"id": "qa-neutral", "label": "平静背景核对", "kind": "neutral", "start_sec": 0.0, "end_sec": 7.5},
                {"id": "qa-critical", "label": "核心涉案文件追问", "kind": "critical", "start_sec": 10.0, "end_sec": 19.0},
            ],
        },
    )
    assert recal.status_code == 200, recal.text
    rep2 = recal.json()
    assert rep2["scene_preset"] == "compressed_remote"
    assert len(rep2["qa_comparison"]) == 2
    assert rep2["qa_comparison"][1]["delta_vs_baseline"] > 20.0

    # 5. Offline HTML report contains inline SVG curve & Q&A comparison table with Chinese labels
    html_resp = client.get(f"/api/jobs/{job_id}/report.html")
    assert html_resp.status_code == 200
    assert "<svg" in html_resp.text
    assert "问答分段逐题风险对比表" in html_resp.text
    assert "核心涉案文件追问" in html_resp.text
    assert "非接触心率" in html_resp.text
    assert "brow_tension" not in html_resp.text
    assert "https://" not in html_resp.text  # Strictly zero external CDN links

    # 6. Cross-instance SQLite persistence check
    app.state.manager.shutdown()
    app2 = create_app(data_dir=tmp_path)
    client2 = TestClient(app2)
    hist = client2.get("/api/history").json()
    assert len(hist) == 1
    assert hist[0]["job_id"] == job_id
    assert hist[0]["scene_preset"] == "compressed_remote"

    # 7. Delete thoroughly removes DB record AND uploaded video folder
    upload_dir = tmp_path / "uploads" / job_id
    assert upload_dir.exists()
    del_resp = client2.delete(f"/api/jobs/{job_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client2.get("/api/history").json() == []
    assert not upload_dir.exists()
    assert client2.get(f"/api/jobs/{job_id}").status_code == 404
    app2.state.manager.shutdown()


def test_dual_video_analyze_upload_and_size_limit(tmp_path: Path, monkeypatch) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    target_mp4 = make_synthetic_mp4(tmp_path / "src_target.mp4", duration_sec=2.0, fps=15, audio_freq_hz=210.0)
    base_mp4 = make_synthetic_mp4(tmp_path / "src_base.mp4", duration_sec=2.0, fps=15, audio_freq_hz=140.0)

    with open(target_mp4, "rb") as f_t, open(base_mp4, "rb") as f_b:
        resp = client.post(
            "/api/analyze",
            files={
                "video": ("target.mp4", f_t, "video/mp4"),
                "baseline_video": ("calm_base.mp4", f_b, "video/mp4"),
            },
            data={
                "scene_preset": "multi_person",
                "face_policy": "left",
                "enable_asr": "false",
                "title": "双视频基线对照测试",
            },
        )
    assert resp.status_code == 200, resp.text
    job_id = resp.json()["job_id"]
    done = _wait_for_job(client, job_id)
    assert done["status"] == "completed", done
    assert done["has_external_baseline"] is True
    assert done["report"]["baseline"]["mode"] == "external_video"
    assert done["report"]["scene_preset"] == "multi_person"

    # Upload exceeding limit returns HTTP 413 with clear Chinese message
    monkeypatch.setattr("veritas.api.get_max_upload_bytes", lambda: 1024)
    big_resp = client.post(
        "/api/analyze",
        files={"video": ("huge.mp4", b"0" * 4096, "video/mp4")},
        data={"enable_asr": "false"},
    )
    assert big_resp.status_code == 413
    assert "超过大小限制" in big_resp.json()["detail"]
    app.state.manager.shutdown()


def test_whisper_model_whitelist_rollback_and_stale_job_recovery(tmp_path: Path) -> None:
    app = create_app(data_dir=tmp_path)
    client = TestClient(app)

    # 1. Invalid whisper_model rejected with 400
    bad_demo = client.post("/api/demo", json={"whisper_model": "evil-model"})
    assert bad_demo.status_code == 400

    # 2. Failed second file upload cleans up orphan directory created by first file
    uploads_root = tmp_path / "uploads"
    before_dirs = set(p.name for p in uploads_root.iterdir()) if uploads_root.exists() else set()
    target_mp4 = make_synthetic_mp4(tmp_path / "src_ok.mp4", duration_sec=1.5, fps=15)
    with open(target_mp4, "rb") as f_t:
        fail_resp = client.post(
            "/api/analyze",
            files={
                "video": ("target.mp4", f_t, "video/mp4"),
                "baseline_video": ("empty.mp4", b"", "video/mp4"),
            },
            data={"enable_asr": "false"},
        )
    assert fail_resp.status_code == 400
    after_dirs = set(p.name for p in uploads_root.iterdir()) if uploads_root.exists() else set()
    assert after_dirs == before_dirs

    # 3. Stale running job recovers to failed on app restart
    app.state.store.upsert_job(
        job_id="stale123456",
        title="中断测试任务",
        status="running",
        progress=42,
        stage="处理中",
        scene_preset="standard_interview",
    )
    app.state.manager.shutdown()

    app2 = create_app(data_dir=tmp_path)
    client2 = TestClient(app2)
    recovered = client2.get("/api/jobs/stale123456")
    assert recovered.status_code == 200
    assert recovered.json()["status"] == "failed"
    assert "中断" in recovered.json()["stage"]
    app2.state.manager.shutdown()
