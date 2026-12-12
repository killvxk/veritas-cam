from __future__ import annotations

import math
import os
import subprocess
import tempfile
import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import av
import cv2
import numpy as np


class MediaDecodeError(RuntimeError):
    """Raised when a video or audio container cannot be decoded."""


@dataclass(slots=True)
class VideoStreamMeta:
    width: int
    height: int
    fps: float
    duration_sec: float
    frame_count: int
    rotation_deg: int
    has_audio: bool


@dataclass(slots=True)
class AudioPayload:
    samples: np.ndarray
    sample_rate: int
    duration_sec: float
    audio_available: bool
    note: str = ""


def _normalize_rotation_deg(angle: float | int) -> int:
    rounded = int(round(angle / 90.0) * 90) % 360
    if rounded in (0, 90, 180, 270):
        return rounded
    return 0


def _rotation_from_displaymatrix(raw_bytes: bytes) -> int:
    if len(raw_bytes) < 36:
        return 0
    mat = np.frombuffer(raw_bytes[:36], dtype=np.int32)
    a = float(mat[0]) / 65536.0
    b = float(mat[1]) / 65536.0
    if abs(a) < 1e-6 and abs(b) < 1e-6:
        return 0
    # Clockwise degrees needed to make stored pixels upright.
    deg = math.degrees(math.atan2(b, a))
    return _normalize_rotation_deg(deg)


def _extract_displaymatrix_from_container(side_data: object) -> int:
    if not side_data:
        return 0
    # PyAV 19 SideDataContainer is mapping-like keyed by SideData Type enum.
    if hasattr(side_data, "__getitem__"):
        for key in side_data:
            if "DISPLAYMATRIX" in str(key).upper():
                try:
                    return _rotation_from_displaymatrix(bytes(side_data[key]))
                except (TypeError, ValueError, KeyError, BufferError):
                    pass
    for item in side_data:  # type: ignore[union-attr]
        sd_type = str(getattr(item, "type", "")).upper()
        if "DISPLAYMATRIX" in sd_type:
            try:
                return _rotation_from_displaymatrix(bytes(item))
            except (TypeError, ValueError, BufferError):
                pass
    return 0


def _detect_rotation_from_stream(stream: av.video.stream.VideoStream) -> int:
    meta = getattr(stream, "metadata", None) or {}
    for key, value in meta.items():
        if str(key).lower() == "rotate":
            try:
                return _normalize_rotation_deg(float(value))
            except (TypeError, ValueError):
                pass

    return _extract_displaymatrix_from_container(getattr(stream, "side_data", None))


def _detect_rotation_from_frame(frame: av.VideoFrame) -> int:
    return _extract_displaymatrix_from_container(getattr(frame, "side_data", None))


def _apply_rotation(rgb: np.ndarray, rotation_deg: int) -> np.ndarray:
    if rotation_deg == 90:
        return cv2.rotate(rgb, cv2.ROTATE_90_CLOCKWISE)
    if rotation_deg == 180:
        return cv2.rotate(rgb, cv2.ROTATE_180)
    if rotation_deg == 270:
        return cv2.rotate(rgb, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return rgb


def _resize_if_needed(rgb: np.ndarray, max_width: int) -> np.ndarray:
    if max_width <= 0:
        return rgb
    h, w = rgb.shape[:2]
    if w <= max_width:
        return rgb
    scale = max_width / float(w)
    new_w = max(2, int(round(w * scale)) & ~1)
    new_h = max(2, int(round(h * scale)) & ~1)
    return cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)


class VideoFrameStream:
    """Single-pass streaming RGB frame iterator that tracks true decoded duration."""

    def __init__(
        self,
        video_path: Path | str,
        max_fps: float = 20.0,
        max_width: int = 640,
        max_duration_sec: float = 600.0,
    ) -> None:
        self.video_path = Path(video_path)
        self.max_fps = max_fps
        self.max_width = max_width
        self.max_duration_sec = max_duration_sec
        self.meta: VideoStreamMeta | None = None

    def __iter__(self) -> Iterator[tuple[float, np.ndarray]]:
        if not self.video_path.exists():
            raise MediaDecodeError(f"视频文件不存在：{self.video_path}")

        try:
            container = av.open(str(self.video_path))
        except Exception as exc:
            raise MediaDecodeError(f"无法打开视频文件，可能格式不受支持或文件已损坏：{exc}") from exc

        with container:
            if not container.streams.video:
                raise MediaDecodeError("文件不包含有效的视频轨道，请上传标准 MP4、MOV、MKV 或 WebM 录像。")

            vstream = container.streams.video[0]
            getattr(vstream, "cctx", vstream).thread_type = "AUTO"
            has_audio = len(container.streams.audio) > 0

            avg_rate = vstream.average_rate or vstream.guessed_rate
            src_fps = float(avg_rate) if avg_rate and float(avg_rate) > 0 else 25.0
            if src_fps > 240.0 or src_fps < 1.0:
                src_fps = 25.0

            stream_rotation = _detect_rotation_from_stream(vstream)
            min_interval = (1.0 / self.max_fps) if self.max_fps > 0 else 0.0

            first_pts_sec: float | None = None
            last_emitted_ts: float | None = None
            max_seen_ts = 0.0
            decoded_index = 0
            emitted_count = 0
            out_w = 0
            out_h = 0
            effective_rotation = stream_rotation

            try:
                for frame in container.decode(vstream):
                    if frame.pts is not None and frame.time_base is not None:
                        raw_ts = float(frame.pts * frame.time_base)
                    else:
                        raw_ts = decoded_index / src_fps
                    decoded_index += 1

                    if first_pts_sec is None:
                        first_pts_sec = raw_ts
                        if effective_rotation == 0:
                            effective_rotation = _detect_rotation_from_frame(frame)

                    ts = max(0.0, raw_ts - first_pts_sec)
                    if ts > self.max_duration_sec + 1e-6:
                        break
                    if ts > max_seen_ts:
                        max_seen_ts = ts

                    if (
                        last_emitted_ts is not None
                        and min_interval > 0.0
                        and (ts - last_emitted_ts) < (min_interval - 1e-4)
                    ):
                        continue

                    rgb = frame.to_ndarray(format="rgb24")
                    if effective_rotation:
                        rgb = _apply_rotation(rgb, effective_rotation)
                    rgb = _resize_if_needed(rgb, self.max_width)
                    out_h, out_w = rgb.shape[:2]

                    last_emitted_ts = ts
                    emitted_count += 1
                    yield ts, rgb
            except av.AVError as exc:
                if emitted_count == 0:
                    raise MediaDecodeError(f"视频帧解码失败，文件可能已损坏：{exc}") from exc

            if emitted_count == 0:
                raise MediaDecodeError("未能从视频文件中解码出任何有效画面帧。")

            frame_step = (
                (max_seen_ts / max(1, emitted_count - 1))
                if emitted_count > 1 and max_seen_ts > 0
                else (1.0 / min(src_fps, self.max_fps if self.max_fps > 0 else src_fps))
            )
            true_duration = max_seen_ts + frame_step
            if true_duration <= 0.0:
                true_duration = emitted_count / max(1.0, min(src_fps, self.max_fps or src_fps))
            true_duration = min(true_duration, self.max_duration_sec)
            effective_fps = emitted_count / max(true_duration, 1e-3)

            self.meta = VideoStreamMeta(
                width=out_w,
                height=out_h,
                fps=effective_fps,
                duration_sec=true_duration,
                frame_count=emitted_count,
                rotation_deg=effective_rotation,
                has_audio=has_audio,
            )


def iter_video_frames(
    video_path: Path | str,
    max_fps: float = 20.0,
    max_width: int = 640,
    max_duration_sec: float = 600.0,
) -> Iterator[tuple[float, np.ndarray]]:
    """Stream upright, resized RGB video frames without buffering the entire video in RAM."""
    stream = VideoFrameStream(
        video_path=video_path,
        max_fps=max_fps,
        max_width=max_width,
        max_duration_sec=max_duration_sec,
    )
    yield from stream


def extract_audio(
    video_path: Path | str,
    target_sr: int = 16000,
    max_duration_sec: float = 600.0,
) -> AudioPayload:
    """Decode and resample audio track to mono float32 at target_sr."""
    path = Path(video_path)
    if not path.exists():
        raise MediaDecodeError(f"媒体文件不存在：{path}")

    try:
        container = av.open(str(path))
    except Exception as exc:
        raise MediaDecodeError(f"无法解析媒体容器：{exc}") from exc

    with container:
        if not container.streams.video and not container.streams.audio:
            raise MediaDecodeError("文件中既不包含视频轨也不包含音频轨。")
        if not container.streams.audio:
            return AudioPayload(
                samples=np.zeros(0, dtype=np.float32),
                sample_rate=target_sr,
                duration_sec=0.0,
                audio_available=False,
                note="视频不包含音轨，声学与语音转写模态已自动跳过。",
            )

        astream = container.streams.audio[0]
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=target_sr)
        max_samples = int(max(1.0, max_duration_sec) * target_sr)
        chunks: list[np.ndarray] = []
        collected = 0

        try:
            for frame in container.decode(astream):
                out_frames = resampler.resample(frame)
                if out_frames is None:
                    continue
                if not isinstance(out_frames, list):
                    out_frames = [out_frames]
                for out_f in out_frames:
                    arr = out_f.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                    if arr.size == 0:
                        continue
                    remaining = max_samples - collected
                    if remaining <= 0:
                        break
                    if arr.size > remaining:
                        arr = arr[:remaining]
                    chunks.append(arr.copy())
                    collected += arr.size
                if collected >= max_samples:
                    break

            flushed = resampler.resample(None)
            if flushed and collected < max_samples:
                if not isinstance(flushed, list):
                    flushed = [flushed]
                for out_f in flushed:
                    arr = out_f.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                    if arr.size == 0:
                        continue
                    remaining = max_samples - collected
                    if remaining <= 0:
                        break
                    if arr.size > remaining:
                        arr = arr[:remaining]
                    chunks.append(arr.copy())
                    collected += arr.size
        except av.AVError as exc:
            if not chunks:
                return AudioPayload(
                    samples=np.zeros(0, dtype=np.float32),
                    sample_rate=target_sr,
                    duration_sec=0.0,
                    audio_available=False,
                    note=f"音频轨道解码异常，已自动降级：{exc}",
                )

    if not chunks:
        return AudioPayload(
            samples=np.zeros(0, dtype=np.float32),
            sample_rate=target_sr,
            duration_sec=0.0,
            audio_available=False,
            note="音频轨道未包含有效采样数据。",
        )

    samples = np.concatenate(chunks).astype(np.float32, copy=False)
    samples = np.clip(samples, -1.0, 1.0)
    duration = float(samples.size) / float(target_sr)
    return AudioPayload(
        samples=samples,
        sample_rate=target_sr,
        duration_sec=duration,
        audio_available=True,
    )


def _read_wav_mono_float32(wav_path: Path, target_sr: int = 16000) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        framerate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        return np.zeros(0, dtype=np.float32)

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)

    if framerate != target_sr and data.size > 1:
        new_len = max(1, int(round(data.size * target_sr / float(framerate))))
        x_old = np.linspace(0.0, 1.0, data.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)

    return data.astype(np.float32, copy=False)


def _synthesize_sapi_clip(text: str, rate: int, target_sr: int = 16000) -> np.ndarray | None:
    """Use Windows SAPI SpeechSynthesizer to render real Chinese speech into memory."""
    try:
        with tempfile.TemporaryDirectory(prefix="veritas_sapi_") as tmpdir:
            wav_path = Path(tmpdir) / "speech.wav"
            ps_script = (
                "Add-Type -AssemblyName System.Speech; "
                "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                "$zh = $synth.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -like 'zh*' } | Select-Object -First 1; "
                "if ($zh) { $synth.SelectVoice($zh.VoiceInfo.Name) }; "
                f"$synth.Rate = {int(rate)}; "
                "$synth.Volume = 95; "
                "$synth.SetOutputToWaveFile($env:VERITAS_TTS_OUT); "
                "$synth.Speak($env:VERITAS_TTS_TEXT); "
                "$synth.Dispose();"
            )
            env = {
                **os.environ,
                "VERITAS_TTS_TEXT": text,
                "VERITAS_TTS_OUT": str(wav_path),
            }
            res = subprocess.run(
                ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                capture_output=True,
                env=env,
                timeout=12,
                check=False,
            )
            if res.returncode != 0 or not wav_path.exists() or wav_path.stat().st_size < 1024:
                return None
            arr = _read_wav_mono_float32(wav_path, target_sr=target_sr)
            if arr.size < target_sr // 2 or float(np.max(np.abs(arr))) < 1e-3:
                return None
            return arr
    except Exception:
        return None


def _synthesize_fallback_demo_audio(duration_sec: float, sr: int = 16000) -> np.ndarray:
    """Deterministic two-segment voiced harmonic speech proxy when SAPI is unavailable."""
    total_samples = int(round(duration_sec * sr))
    t = np.arange(total_samples, dtype=np.float64) / float(sr)
    audio = np.zeros(total_samples, dtype=np.float64)

    split_sec = min(8.0, duration_sec * 0.4)

    # Baseline calm voiced syllables: ~145 Hz steady pitch, regular cadence
    pos = 0.4
    while pos + 0.55 < split_sec:
        s0 = int(pos * sr)
        s1 = int(min(split_sec - 0.15, pos + 0.55) * sr)
        seg_t = t[s0:s1] - pos
        env = np.sin(np.pi * np.clip(seg_t / max(seg_t[-1], 1e-3), 0.0, 1.0)) ** 0.5
        f0 = 145.0 + 3.0 * np.sin(2.0 * np.pi * 1.2 * seg_t)
        phase = 2.0 * np.pi * np.cumsum(f0) / sr
        sig = 0.55 * np.sin(phase) + 0.28 * np.sin(2.0 * phase) + 0.14 * np.sin(3.0 * phase)
        audio[s0:s1] = 0.35 * env * sig
        pos += 0.72

    # Stress segment: response latency then elevated ~210 Hz pitch with jitter and hesitations
    rng = np.random.default_rng(42)
    pos = split_sec + 1.4
    while pos + 0.42 < duration_sec - 0.3:
        dur = 0.40
        s0 = int(pos * sr)
        s1 = int(min(duration_sec - 0.2, pos + dur) * sr)
        seg_t = t[s0:s1] - pos
        env = np.sin(np.pi * np.clip(seg_t / max(seg_t[-1], 1e-3), 0.0, 1.0)) ** 0.45
        amp_shimmer = 1.0 + 0.16 * np.sin(2.0 * np.pi * 14.0 * seg_t)
        f0 = 210.0 + 18.0 * np.sin(2.0 * np.pi * 6.5 * seg_t) + rng.normal(0.0, 3.5, seg_t.size)
        phase = 2.0 * np.pi * np.cumsum(f0) / sr
        sig = 0.52 * np.sin(phase) + 0.30 * np.sin(2.0 * phase) + 0.16 * np.sin(3.0 * phase)
        audio[s0:s1] = 0.42 * env * amp_shimmer * sig
        pos += 1.08

    return np.clip(audio, -0.95, 0.95).astype(np.float32)


def _build_demo_audio(duration_sec: float, sr: int = 16000) -> np.ndarray:
    total_samples = int(round(duration_sec * sr))
    split_sec = min(8.0, duration_sec * 0.4)

    calm_text = "今天上午九点我在办公室整理常规报表，我按计划完成了所有工作，一切都很正常。"
    stress_part1 = "嗯，那个，其实我不太记得当时具体发生了什么。"
    stress_part2 = "说实话，真的，绝对没有人动过那份文件，大概也许是系统自己出错了，我发誓没有隐瞒。"

    calm_clip = _synthesize_sapi_clip(calm_text, rate=0, target_sr=sr)
    stress_clip1 = _synthesize_sapi_clip(stress_part1, rate=1, target_sr=sr)
    stress_clip2 = _synthesize_sapi_clip(stress_part2, rate=2, target_sr=sr)

    if calm_clip is None or stress_clip1 is None or stress_clip2 is None:
        return _synthesize_fallback_demo_audio(duration_sec, sr=sr)

    canvas = np.zeros(total_samples, dtype=np.float32)

    def _place(clip: np.ndarray, start_s: float, max_end_s: float, gain: float = 0.92) -> float:
        i0 = int(round(start_s * sr))
        i_max = min(total_samples, int(round(max_end_s * sr)))
        if i0 >= i_max:
            return start_s
        n = min(clip.size, i_max - i0)
        peak = float(np.max(np.abs(clip[:n]))) + 1e-6
        canvas[i0 : i0 + n] = (clip[:n] / peak) * gain
        return (i0 + n) / float(sr)

    _place(calm_clip, 0.35, split_sec - 0.25, gain=0.78)
    end1 = _place(stress_clip1, split_sec + 1.35, duration_sec - 3.5, gain=0.88)
    _place(stress_clip2, min(end1 + 0.75, duration_sec - 2.5), duration_sec - 0.25, gain=0.94)
    return np.clip(canvas, -0.95, 0.95).astype(np.float32)


def _render_demo_frame(t: float, duration_sec: float, width: int = 640, height: int = 480) -> np.ndarray:
    """Render synthetic interview demo frame with physiological pulse color cue and phase overlays."""
    split_sec = min(8.0, duration_sec * 0.4)
    is_stress = t >= split_sec

    img = np.zeros((height, width, 3), dtype=np.uint8)
    # Dark studio background gradient
    y_grad = np.linspace(18, 34, height, dtype=np.uint8)[:, None]
    img[:, :, 0] = y_grad
    img[:, :, 1] = np.clip(y_grad + 4, 0, 255)
    img[:, :, 2] = np.clip(y_grad + 14, 0, 255)

    # Pulse modulation: 72 BPM in calm baseline -> 108 BPM in critical segment
    hr_hz = (108.0 / 60.0) if is_stress else (72.0 / 60.0)
    pulse = math.sin(2.0 * math.pi * hr_hz * t)

    cx = width // 2 + (int(round(12 * math.sin(2.0 * math.pi * 1.4 * t))) if is_stress else 0)
    cy = int(height * 0.50)

    # Shoulders
    cv2.ellipse(img, (cx, cy + 165), (155, 95), 0, 180, 360, (44, 52, 68), -1)

    # Face oval with subtle rPPG skin color pulse in green channel
    skin_r = int(np.clip(212 + 2.2 * pulse, 0, 255))
    skin_g = int(np.clip(174 + 5.8 * pulse, 0, 255))
    skin_b = int(np.clip(154 + 1.8 * pulse, 0, 255))
    cv2.ellipse(img, (cx, cy), (88, 114), 0, 0, 360, (skin_r, skin_g, skin_b), -1)

    # Forehead & cheek rPPG telemetry patches (subtle glow)
    patch_color = (skin_r, int(np.clip(skin_g + 4, 0, 255)), skin_b)
    cv2.ellipse(img, (cx, cy - 58), (44, 20), 0, 0, 360, patch_color, -1)

    # Eyes with blink suppression/rebound & gaze shift during stress
    gaze_dx = int(round(8 * math.sin(2.0 * math.pi * 0.9 * t))) if is_stress else 0
    blink_phase = (t * (0.45 if is_stress else 0.25)) % 1.0
    eye_h = 2 if blink_phase > 0.92 else 11
    for ex in (cx - 32, cx + 32):
        cv2.ellipse(img, (ex, cy - 16), (17, eye_h), 0, 0, 360, (242, 244, 248), -1)
        if eye_h > 3:
            cv2.circle(img, (ex + gaze_dx, cy - 16), 6, (38, 44, 58), -1)

    # Brows (furrowed during stress)
    brow_drop = 8 if (is_stress and math.sin(2.0 * math.pi * 0.8 * t) > 0.1) else 0
    cv2.line(img, (cx - 52, cy - 38), (cx - 14, cy - 38 + brow_drop), (52, 42, 38), 4)
    cv2.line(img, (cx + 14, cy - 38 + brow_drop), (cx + 52, cy - 38), (52, 42, 38), 4)

    # Nose bridge
    cv2.line(img, (cx, cy - 12), (cx - 4, cy + 20), (178, 140, 122), 3)
    cv2.line(img, (cx - 4, cy + 20), (cx + 8, cy + 20), (178, 140, 122), 2)

    # Mouth (pressed & asymmetric during stress)
    if is_stress:
        cv2.line(img, (cx - 28, cy + 50), (cx + 26, cy + 44), (138, 74, 78), 4)
    else:
        cv2.ellipse(img, (cx, cy + 44), (28, 12), 0, 15, 165, (150, 82, 84), 3)

    # Clean HUD bar
    phase_rgb = (226, 76, 84) if is_stress else (54, 186, 142)
    phase_text = "CRITICAL Q&A SEGMENT" if is_stress else "CALM BASELINE SEGMENT"
    cv2.rectangle(img, (16, 14), (width - 16, 52), (16, 22, 34), -1)
    cv2.circle(img, (34, 33), 6, phase_rgb, -1)
    cv2.putText(img, phase_text, (50, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 236, 245), 1, cv2.LINE_AA)
    cv2.putText(
        img,
        f"T={t:05.2f}s | PULSE={int(round(hr_hz * 60))}BPM",
        (width - 235, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 188, 212),
        1,
        cv2.LINE_AA,
    )
    return img


def generate_demo_video(output_path: Path | str, duration_sec: float = 20.0, fps: int = 20) -> Path:
    """Generate a local MP4 demo sample with calm baseline + critical stress speech and visual pulse cues."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    width, height = 640, 480
    audio_sr = 16000
    audio_samples = _build_demo_audio(duration_sec=duration_sec, sr=audio_sr)
    total_frames = max(1, int(round(duration_sec * fps)))

    with av.open(str(out), mode="w") as container:
        try:
            vstream = container.add_stream("libx264", rate=fps)
            vctx = getattr(vstream, "cctx", vstream)
            vctx.options = {"crf": "23", "preset": "ultrafast"}
        except Exception:
            vstream = container.add_stream("mpeg4", rate=fps)
            vctx = getattr(vstream, "cctx", vstream)
        vctx.width = width
        vctx.height = height
        vctx.pix_fmt = "yuv420p"

        astream = container.add_stream("aac", rate=audio_sr)
        actx = getattr(astream, "cctx", astream)
        actx.layout = "mono"

        for idx in range(total_frames):
            t = idx / float(fps)
            rgb = _render_demo_frame(t, duration_sec=duration_sec, width=width, height=height)
            vframe = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            vframe.pts = idx
            for packet in vstream.encode(vframe):
                container.mux(packet)

        frame_size = astream.codec_context.frame_size or 1024
        audio_pts = 0
        for start in range(0, audio_samples.size, frame_size):
            chunk = audio_samples[start : start + frame_size]
            if chunk.size == 0:
                continue
            aframe = av.AudioFrame.from_ndarray(chunk.reshape(1, -1), format="fltp", layout="mono")
            aframe.sample_rate = audio_sr
            aframe.pts = audio_pts
            audio_pts += chunk.size
            for packet in astream.encode(aframe):
                container.mux(packet)

        for packet in vstream.encode(None):
            container.mux(packet)
        for packet in astream.encode(None):
            container.mux(packet)

    return out
