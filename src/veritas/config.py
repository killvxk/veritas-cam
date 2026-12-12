from __future__ import annotations

import os
from pathlib import Path

_TLS_CONFIGURED = False


def configure_tls() -> bool:
    """Inject the OS native certificate store into Python SSL so HTTPS downloads work on Windows."""
    global _TLS_CONFIGURED
    if _TLS_CONFIGURED:
        return True
    try:
        import truststore

        truststore.inject_into_ssl()
        _TLS_CONFIGURED = True
        return True
    except Exception:
        return False


def get_model_dir() -> Path:
    raw = os.environ.get("VERITAS_MODEL_DIR")
    path = Path(raw).expanduser() if raw else Path.cwd() / ".veritas_models"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_data_dir() -> Path:
    raw = os.environ.get("VERITAS_DATA_DIR")
    path = Path(raw).expanduser() if raw else Path.cwd() / ".veritas_data"
    path.mkdir(parents=True, exist_ok=True)
    return path


FACE_LANDMARKER_FILENAME = "face_landmarker.task"

FACE_LANDMARKER_URLS: tuple[str, ...] = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "https://huggingface.co/litert-community/MediaPipe-FaceLandmarker/resolve/main/face_landmarker.task",
)

DEFAULT_WHISPER_MODEL = "base"
ALLOWED_WHISPER_MODELS: tuple[str, ...] = ("tiny", "base", "small", "medium")

VERITAS_MAX_UPLOAD_MB = 300


def get_max_upload_bytes() -> int:
    raw = os.environ.get("VERITAS_MAX_UPLOAD_MB")
    mb = VERITAS_MAX_UPLOAD_MB
    if raw:
        try:
            mb = max(1, int(raw))
        except ValueError:
            mb = VERITAS_MAX_UPLOAD_MB
    return mb * 1024 * 1024


MODALITY_KEYS: tuple[str, ...] = (
    "micro_expression",
    "ocular_head",
    "rppg",
    "audio_prosody",
    "linguistic",
)

MODALITY_LABELS: dict[str, str] = {
    "micro_expression": "面部微表情",
    "ocular_head": "眼动与头部姿态",
    "rppg": "非接触脉搏与心率变异性",
    "audio_prosody": "语音副语言声学",
    "linguistic": "语言学与应答模式",
}

FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "brow_tension": ("皱眉张力", ""),
    "lip_compression": ("抿唇压迫", ""),
    "smile_asymmetry": ("微笑不对称", ""),
    "micro_impulse": ("微表情脉冲", ""),
    "blink_rate": ("眨眼速率", "次/分"),
    "blink_rebound": ("眨眼反弹", "次/分"),
    "gaze_aversion": ("视线回避", ""),
    "head_angular_speed": ("头部角速度", "°/s"),
    "bpm": ("非接触心率", "BPM"),
    "hrv_rmssd": ("心率变异 RMSSD", "ms"),
    "f0_mean": ("基频均值", "Hz"),
    "f0_std": ("基频抖动", "Hz"),
    "jitter_pct": ("周期微扰 Jitter", "%"),
    "shimmer_pct": ("振幅微扰 Shimmer", "%"),
    "energy_db": ("语音能量", "dB"),
    "pause_ratio": ("停顿占比", ""),
    "speech_rate": ("近似语速", "音节/s"),
    "filler_rate": ("迟疑填充", "/10词"),
    "hedging_rate": ("模糊回避", "/10词"),
    "honesty_emphasis_rate": ("强调诚实", "/10词"),
    "negation_rate": ("否定防御", "/10词"),
    "first_person_singular_rate": ("第一人称", "/10词"),
    "response_latency": ("应答延迟", "s"),
    "intra_pause_rate": ("句内停顿", "/5s"),
}

SCENE_PRESETS: dict[str, dict[str, float]] = {
    "standard_interview": {
        "micro_expression": 0.26,
        "ocular_head": 0.18,
        "rppg": 0.18,
        "audio_prosody": 0.20,
        "linguistic": 0.18,
    },
    "multi_person": {
        "micro_expression": 0.24,
        "ocular_head": 0.18,
        "rppg": 0.14,
        "audio_prosody": 0.22,
        "linguistic": 0.22,
    },
    "compressed_remote": {
        "micro_expression": 0.22,
        "ocular_head": 0.18,
        "rppg": 0.06,
        "audio_prosody": 0.28,
        "linguistic": 0.26,
    },
}

SCENE_PRESET_LABELS: dict[str, str] = {
    "standard_interview": "标准访谈单人近景",
    "multi_person": "多人同框访谈",
    "compressed_remote": "远程会议与压缩视频",
}

SCENE_PRESET_DESCRIPTIONS: dict[str, str] = {
    "standard_interview": "单人清晰正脸、光照稳定且音画同步良好的常规录制场景，五模态均衡融合。",
    "multi_person": "画面存在多名人物，启用多人脸主受试者连续锁定并适度提升声学与语言权重。",
    "compressed_remote": "线上会议录屏或高压缩码率视频，压低易受压缩干扰的 rPPG 权重并偏重声学与语言学线索。",
}

RISK_LABELS: dict[str, str] = {
    "low": "平稳接近基线",
    "moderate": "轻中度认知负荷波动",
    "elevated": "多模态显著偏离基线",
}

SCIENTIFIC_DISCLAIMER = (
    "科学说明：本工具量化受试者相对自身平静基线的面部动作单元、眼动、非接触脉搏信号、"
    "声学压力与语言学模式偏离程度，反映的是生理唤醒度与认知负荷变化，并非绝对意义上的测谎定论。"
    "单一指标波动可能由紧张、疲劳、光照或环境噪音引发，请结合具体问答语境与多源事实综合研判。"
)

configure_tls()
