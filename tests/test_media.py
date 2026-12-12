from __future__ import annotations

from pathlib import Path

import pytest

from veritas.media import (
    MediaDecodeError,
    VideoFrameStream,
    extract_audio,
    generate_demo_video,
    iter_video_frames,
)
from conftest import make_synthetic_mp4


def test_streaming_mp4_decode_and_audio_extraction(sample_mp4: Path) -> None:
    stream = VideoFrameStream(sample_mp4, max_fps=20.0, max_width=640)
    frames = list(stream)

    assert len(frames) >= 35
    ts0, rgb0 = frames[0]
    assert ts0 == pytest.approx(0.0, abs=1e-3)
    assert rgb0.shape == (240, 320, 3)
    assert stream.meta is not None
    assert stream.meta.has_audio is True
    assert stream.meta.duration_sec == pytest.approx(2.0, abs=0.25)

    # Also validate standalone generator helper
    gen_frames = list(iter_video_frames(sample_mp4, max_fps=10.0, max_width=160))
    assert 15 <= len(gen_frames) <= 25
    assert gen_frames[0][1].shape[1] == 160

    audio = extract_audio(sample_mp4, target_sr=16000)
    assert audio.audio_available is True
    assert audio.sample_rate == 16000
    assert audio.samples.ndim == 1
    assert audio.duration_sec == pytest.approx(2.0, abs=0.25)
    assert float(abs(audio.samples).max()) > 0.1


def test_rotated_phone_video_auto_upright(tmp_path: Path) -> None:
    rot_path = make_synthetic_mp4(
        tmp_path / "portrait_rot90.mp4",
        width=320,
        height=240,
        fps=10,
        duration_sec=1.0,
        with_audio=False,
        rotation_deg=90,
    )
    stream = VideoFrameStream(rot_path, max_fps=20.0, max_width=640)
    frames = list(stream)
    assert len(frames) >= 8
    # Rotated 90/270 swaps 320x240 landscape into 240x320 upright portrait (H=320, W=240)
    assert frames[0][1].shape == (320, 240, 3)
    assert stream.meta is not None
    assert stream.meta.rotation_deg in (90, 270)
    assert stream.meta.width == 240
    assert stream.meta.height == 320


def test_video_without_audio_track_returns_unavailable(silent_mp4: Path) -> None:
    audio = extract_audio(silent_mp4)
    assert audio.audio_available is False
    assert audio.samples.size == 0
    assert "音轨" in audio.note


def test_corrupted_file_raises_media_decode_error(tmp_path: Path) -> None:
    bad = tmp_path / "corrupt.mp4"
    bad.write_bytes(b"not a valid media container payload 0123456789")

    with pytest.raises(MediaDecodeError):
        list(iter_video_frames(bad))

    with pytest.raises(MediaDecodeError):
        extract_audio(bad)


def test_generate_demo_video_produces_valid_av_mp4(tmp_path: Path) -> None:
    out = tmp_path / "demo_short.mp4"
    generate_demo_video(out, duration_sec=6.0, fps=20)
    assert out.exists() and out.stat().st_size > 10_000

    stream = VideoFrameStream(out, max_fps=20.0)
    frames = list(stream)
    assert len(frames) >= 110
    audio = extract_audio(out, target_sr=16000)
    assert audio.audio_available is True
    assert audio.duration_sec == pytest.approx(6.0, abs=0.4)
