from __future__ import annotations

from pathlib import Path

import av
import numpy as np
import pytest


def make_synthetic_mp4(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: int = 20,
    duration_sec: float = 2.0,
    with_audio: bool = True,
    rotation_deg: int = 0,
    audio_freq_hz: float = 180.0,
) -> Path:
    """Create a deterministic synthetic MP4 fixture using PyAV without external ffmpeg."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(1, int(round(duration_sec * fps)))
    sr = 16000

    with av.open(str(path), mode="w") as container:
        try:
            vstream = container.add_stream("libx264", rate=fps)
            vctx = getattr(vstream, "cctx", vstream)
            vctx.options = {"crf": "24", "preset": "ultrafast"}
        except Exception:
            vstream = container.add_stream("mpeg4", rate=fps)
            vctx = getattr(vstream, "cctx", vstream)
        vctx.width = width
        vctx.height = height
        vctx.pix_fmt = "yuv420p"

        if rotation_deg in (90, 180, 270):
            if hasattr(vstream, "set_display_rotation"):
                vstream.set_display_rotation(rotation_deg)
            else:
                vstream.metadata["rotate"] = str(rotation_deg)

        astream = None
        if with_audio:
            astream = container.add_stream("aac", rate=sr)
            actx = getattr(astream, "cctx", astream)
            actx.layout = "mono"

        for idx in range(n_frames):
            rgb = np.zeros((height, width, 3), dtype=np.uint8)
            rgb[:, :, 0] = 160
            rgb[:, :, 1] = int(120 + (idx % 40))
            rgb[:, :, 2] = 100
            vf = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            vf.pts = idx
            for pkt in vstream.encode(vf):
                container.mux(pkt)

        if astream is not None:
            total_samples = int(round(duration_sec * sr))
            t = np.arange(total_samples, dtype=np.float32) / float(sr)
            wave = (0.35 * np.sin(2.0 * np.pi * audio_freq_hz * t)).astype(np.float32)
            frame_size = astream.codec_context.frame_size or 1024
            pts = 0
            for start in range(0, wave.size, frame_size):
                chunk = wave[start : start + frame_size]
                af = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
                af.sample_rate = sr
                af.pts = pts
                pts += chunk.size
                for pkt in astream.encode(af):
                    container.mux(pkt)

        for pkt in vstream.encode(None):
            container.mux(pkt)
        if astream is not None:
            for pkt in astream.encode(None):
                container.mux(pkt)
    return path


@pytest.fixture
def sample_mp4(tmp_path: Path) -> Path:
    return make_synthetic_mp4(tmp_path / "sample.mp4", duration_sec=2.0, fps=20, with_audio=True)


@pytest.fixture
def silent_mp4(tmp_path: Path) -> Path:
    return make_synthetic_mp4(tmp_path / "no_audio.mp4", duration_sec=1.5, fps=20, with_audio=False)
