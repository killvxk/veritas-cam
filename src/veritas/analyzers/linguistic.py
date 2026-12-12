from __future__ import annotations

import math
import re
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from veritas.config import ALLOWED_WHISPER_MODELS, DEFAULT_WHISPER_MODEL, configure_tls, get_model_dir
from veritas.models import TranscriptCue, TranscriptSegment, TranscriptWord

_WHISPER_LOCK = threading.Lock()
_WHISPER_INFER_LOCK = threading.Lock()
_WHISPER_MODELS: dict[str, Any] = {}

CUE_CATEGORY_LABELS: dict[str, str] = {
    "filler": "认知填充迟疑",
    "hedging": "模糊回避疏离",
    "honesty_emphasis": "刻意强调诚实",
    "negation": "否定防御",
    "first_person_singular": "第一人称单数",
}

# Chinese multi-char exclusions that contain "我" but are NOT first-person singular
ZH_FPS_EXCLUSIONS: tuple[str, ...] = (
    "我们",
    "咱们",
    "自我",
    "忘我",
    "无我",
    "敌我",
    "你我",
)

ZH_LEXICON: dict[str, tuple[str, ...]] = {
    "honesty_emphasis": (
        "老实告诉你",
        "说句实话",
        "凭良心说",
        "天地良心",
        "千真万确",
        "毫无疑问",
        "实话实说",
        "百分之百",
        "说实话",
        "老实说",
        "坦白说",
        "我发誓",
        "说真的",
        "我保证",
        "讲真",
        "发誓",
        "绝对",
    ),
    "hedging": (
        "据我所知",
        "记不清楚",
        "记不太清",
        "不太记得",
        "不太清楚",
        "不太确定",
        "差不多",
        "基本上",
        "大致上",
        "说不好",
        "不好说",
        "不确定",
        "好像是",
        "应该吧",
        "大概",
        "也许",
        "好像",
        "似乎",
        "大约",
        "貌似",
        "或许",
    ),
    "negation": (
        "从来没有",
        "绝对没有",
        "根本没有",
        "完全没有",
        "绝不可能",
        "绝对不是",
        "绝不会",
        "绝不能",
        "没做过",
        "没碰过",
        "不知道",
        "不清楚",
        "从未",
        "绝不",
        "否认",
        "隐瞒",
        "说谎",
    ),
    "filler": (
        "怎么说呢",
        "这个那个",
        "就是说",
        "怎么说",
        "其实吧",
        "嗯嗯",
        "呃呃",
        "嗯",
        "呃",
        "哎",
    ),
    "first_person_singular": (
        "我自己",
        "本人",
        "自己",
        "我",
    ),
}

EN_LEXICON: dict[str, tuple[str, ...]] = {
    "honesty_emphasis": (
        "to tell the truth",
        "honestly speaking",
        "to be honest",
        "100 percent",
        "believe me",
        "trust me",
        "i swear",
        "truthfully",
        "absolutely",
        "definitely",
        "honestly",
        "literally",
        "frankly",
        "promise",
    ),
    "hedging": (
        "as far as i know",
        "don't remember",
        "can't recall",
        "i suppose",
        "not sure",
        "i think",
        "i guess",
        "approximately",
        "supposedly",
        "apparently",
        "probably",
        "possibly",
        "perhaps",
        "roughly",
        "maybe",
        "seems",
        "seem",
    ),
    "negation": (
        "wouldn't",
        "haven't",
        "hasn't",
        "doesn't",
        "wasn't",
        "weren't",
        "didn't",
        "cannot",
        "neither",
        "nothing",
        "nowhere",
        "nobody",
        "denied",
        "don't",
        "can't",
        "won't",
        "never",
        "none",
        "deny",
        "not",
        "no",
    ),
    "filler": (
        "you know",
        "kind of",
        "sort of",
        "i mean",
        "well",
        "like",
        "hmm",
        "erm",
        "uh",
        "um",
        "er",
    ),
    "first_person_singular": (
        "myself",
        "mine",
        "i've",
        "i'll",
        "i'm",
        "i'd",
        "me",
        "my",
        "i",
    ),
}

_CATEGORY_PRIORITY: dict[str, int] = {
    "honesty_emphasis": 0,
    "hedging": 1,
    "negation": 2,
    "filler": 3,
    "first_person_singular": 4,
}

# Pre-sorted unified match tables (longest first, then priority)
_ZH_ENTRIES: list[tuple[str, str]] = sorted(
    [(term, cat) for cat, terms in ZH_LEXICON.items() for term in terms],
    key=lambda kv: (-len(kv[0]), _CATEGORY_PRIORITY[kv[1]]),
)

_ZH_CONTEXT_ENTRIES: list[tuple[str, re.Pattern[str]]] = [
    ("honesty_emphasis", re.compile(r"(?<![\u4e00-\u9fff])真的(?=[，,、。！!…\s]|$)")),
    ("filler", re.compile(r"(?<![\u4e00-\u9fff])(?:那个|其实)(?=[，,、。…\s]|$)")),
]

_EN_ENTRIES: list[tuple[str, str, re.Pattern[str]]] = [
    (
        term,
        cat,
        re.compile(rf"(?<![a-z']){re.escape(term)}(?![a-z'])", flags=re.IGNORECASE),
    )
    for term, cat in sorted(
        [(term, cat) for cat, terms in EN_LEXICON.items() for term in terms],
        key=lambda kv: (-len(kv[0]), _CATEGORY_PRIORITY[kv[1]]),
    )
]

_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff]")


@dataclass(slots=True)
class LinguisticAnalysisResult:
    available: bool
    n_seconds: int
    features: dict[str, np.ndarray]
    confidence_per_sec: np.ndarray
    segments: list[TranscriptSegment] = field(default_factory=list)
    language: str | None = None
    note: str = ""


def _empty_linguistic(n_seconds: int, note: str) -> LinguisticAnalysisResult:
    zeros = lambda: np.zeros(n_seconds, dtype=np.float64)
    return LinguisticAnalysisResult(
        available=False,
        n_seconds=n_seconds,
        features={
            "filler_rate": zeros(),
            "hedging_rate": zeros(),
            "honesty_emphasis_rate": zeros(),
            "negation_rate": zeros(),
            "first_person_singular_rate": zeros(),
            "response_latency": zeros(),
            "intra_pause_rate": zeros(),
        },
        confidence_per_sec=zeros(),
        segments=[],
        language=None,
        note=note,
    )


def get_whisper_model(model_size: str = DEFAULT_WHISPER_MODEL) -> Any:
    """Thread-safe lazy singleton loader for local faster-whisper CPU int8 model."""
    if model_size not in ALLOWED_WHISPER_MODELS:
        raise ValueError(f"不支持的 Whisper 模型：{model_size}，仅允许 {', '.join(ALLOWED_WHISPER_MODELS)}。")
    configure_tls()
    with _WHISPER_LOCK:
        cached = _WHISPER_MODELS.get(model_size)
        if cached is not None:
            return cached

        from faster_whisper import WhisperModel

        download_root = get_model_dir() / "whisper"
        download_root.mkdir(parents=True, exist_ok=True)
        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(download_root),
        )
        _WHISPER_MODELS[model_size] = model
        return model


def extract_cues_from_text(text: str) -> tuple[list[TranscriptCue], dict[str, int], float]:
    """Extract non-overlapping bilingual Newman-style linguistic cues using longest-match masking."""
    n = len(text)
    if n == 0:
        return [], {k: 0 for k in CUE_CATEGORY_LABELS}, 1.0

    occupied = [False] * n
    fps_blocked = [False] * n

    # Mark Chinese plural / compound exclusions containing "我" so they never match first_person_singular
    for excl in ZH_FPS_EXCLUSIONS:
        start = 0
        while True:
            pos = text.find(excl, start)
            if pos < 0:
                break
            for k in range(pos, pos + len(excl)):
                fps_blocked[k] = True
            start = pos + len(excl)

    cues: list[TranscriptCue] = []
    counts: dict[str, int] = {k: 0 for k in CUE_CATEGORY_LABELS}

    def _claim(start_idx: int, end_idx: int, cat: str) -> None:
        for k in range(start_idx, end_idx):
            occupied[k] = True
        counts[cat] += 1
        cues.append(
            TranscriptCue(
                category=cat,
                category_label=CUE_CATEGORY_LABELS[cat],
                text=text[start_idx:end_idx],
                start_char=start_idx,
                end_char=end_idx,
            )
        )

    # 1. Chinese longest-match non-overlapping scan
    for term, cat in _ZH_ENTRIES:
        tlen = len(term)
        pos = 0
        while True:
            idx = text.find(term, pos)
            if idx < 0:
                break
            end = idx + tlen
            if any(occupied[idx:end]):
                pos = idx + 1
                continue
            if cat == "first_person_singular" and any(fps_blocked[idx:end]):
                pos = idx + 1
                continue
            _claim(idx, end, cat)
            pos = idx + tlen

    # 1b. Chinese boundary-constrained hesitation/discourse markers
    for cat, pattern in _ZH_CONTEXT_ENTRIES:
        for match in pattern.finditer(text):
            s0, s1 = match.start(), match.end()
            if not any(occupied[s0:s1]):
                _claim(s0, s1, cat)

    # 2. English longest-match word-boundary non-overlapping scan
    for _, cat, pattern in _EN_ENTRIES:
        for match in pattern.finditer(text):
            s0, s1 = match.start(), match.end()
            if not any(occupied[s0:s1]):
                _claim(s0, s1, cat)

    cues.sort(key=lambda c: (c.start_char, c.end_char))

    en_words = _EN_WORD_RE.findall(text)
    cjk_chars = _CJK_CHAR_RE.findall(text)
    effective_tokens = max(1.0, float(len(en_words)) + float(len(cjk_chars)) / 1.5)
    return cues, counts, effective_tokens


def analyze_transcript_segments(
    segments: Sequence[TranscriptSegment],
    duration_sec: float,
    language: str | None = None,
) -> LinguisticAnalysisResult:
    """Pure bilingual linguistic deception-cue analyzer mapping spoken segments to a 1-second grid."""
    n_seconds = max(1, int(math.ceil(max(float(duration_sec), 1.0))))
    if not segments:
        return _empty_linguistic(n_seconds, "未转写出有效语音文本，语言学模态已跳过。")

    sorted_segs = sorted(segments, key=lambda s: (s.start_sec, s.end_sec))

    sec_buckets: dict[str, list[list[float]]] = {
        "filler_rate": [[] for _ in range(n_seconds)],
        "hedging_rate": [[] for _ in range(n_seconds)],
        "honesty_emphasis_rate": [[] for _ in range(n_seconds)],
        "negation_rate": [[] for _ in range(n_seconds)],
        "first_person_singular_rate": [[] for _ in range(n_seconds)],
        "response_latency": [[] for _ in range(n_seconds)],
        "intra_pause_rate": [[] for _ in range(n_seconds)],
    }
    conf_sec = np.zeros(n_seconds, dtype=np.float64)
    enriched_segments: list[TranscriptSegment] = []

    prev_end: float | None = None
    for idx, seg in enumerate(sorted_segs):
        text = (seg.text or "").strip()
        cues, counts, eff_tokens = extract_cues_from_text(text)

        scale = 10.0 / eff_tokens
        filler_r = counts["filler"] * scale
        hedging_r = counts["hedging"] * scale
        honesty_r = counts["honesty_emphasis"] * scale
        negation_r = counts["negation"] * scale
        fps_r = counts["first_person_singular"] * scale

        # Intra-utterance hesitation pauses > 0.45s between consecutive word timestamps
        intra_pauses = 0
        if len(seg.words) >= 2:
            for w_i in range(1, len(seg.words)):
                w_gap = seg.words[w_i].start_sec - seg.words[w_i - 1].end_sec
                if w_gap > 0.45:
                    intra_pauses += 1
        elif seg.intra_pause_count > 0:
            intra_pauses = seg.intra_pause_count

        # Inter-utterance response latency > 1.0s
        resp_lat = 0.0
        if prev_end is not None:
            gap = max(0.0, seg.start_sec - prev_end)
            if gap > 1.0:
                resp_lat = gap
        elif seg.response_latency_sec > 1.0:
            resp_lat = seg.response_latency_sec
        prev_end = max(prev_end or 0.0, seg.end_sec)

        # Heuristic per-segment local cue load score (0-100) for UI highlight badges
        seg_load = (
            1.1 * filler_r
            + 1.3 * hedging_r
            + 1.6 * honesty_r
            + 0.9 * negation_r
            + 1.8 * intra_pauses
            + 1.2 * min(resp_lat, 5.0)
        )
        seg_risk = float(round(100.0 * (1.0 - math.exp(-0.22 * max(0.0, seg_load))), 1))

        enriched = TranscriptSegment(
            id=seg.id if seg.id >= 0 else idx,
            start_sec=round(float(seg.start_sec), 2),
            end_sec=round(float(seg.end_sec), 2),
            text=text,
            words=list(seg.words),
            cues=cues,
            response_latency_sec=round(resp_lat, 2),
            intra_pause_count=intra_pauses,
            risk_score=seg_risk,
        )
        enriched_segments.append(enriched)

        if not text:
            continue

        seg_dur = max(1.5, float(seg.end_sec) - float(seg.start_sec))
        intra_pause_rate = float(intra_pauses) * 5.0 / seg_dur

        s_start = max(0, int(math.floor(seg.start_sec)))
        s_end = min(n_seconds, max(s_start + 1, int(math.ceil(seg.end_sec))))
        for s in range(s_start, s_end):
            overlap = min(float(s + 1), seg.end_sec) - max(float(s), seg.start_sec)
            if overlap <= 0.0 and s_end - s_start > 1:
                continue
            sec_buckets["filler_rate"][s].append(filler_r)
            sec_buckets["hedging_rate"][s].append(hedging_r)
            sec_buckets["honesty_emphasis_rate"][s].append(honesty_r)
            sec_buckets["negation_rate"][s].append(negation_r)
            sec_buckets["first_person_singular_rate"][s].append(fps_r)
            sec_buckets["response_latency"][s].append(resp_lat if s < s_start + 2 else 0.0)
            sec_buckets["intra_pause_rate"][s].append(intra_pause_rate)
            conf_sec[s] = max(conf_sec[s], float(np.clip(max(overlap, 0.55), 0.0, 1.0)))

    features: dict[str, np.ndarray] = {}
    for key, buckets in sec_buckets.items():
        arr = np.zeros(n_seconds, dtype=np.float64)
        for s, vals in enumerate(buckets):
            if vals:
                arr[s] = float(np.mean(vals))
        features[key] = arr

    has_any_speech = bool(np.any(conf_sec > 0.0))
    return LinguisticAnalysisResult(
        available=has_any_speech,
        n_seconds=n_seconds,
        features=features,
        confidence_per_sec=conf_sec,
        segments=enriched_segments,
        language=language,
        note="" if has_any_speech else "转写片段均为空文本，语言学模态已跳过。",
    )


class LinguisticAnalyzer:
    """Local faster-whisper ASR plus Newman-style bilingual linguistic analyzer."""

    def analyze(
        self,
        samples: np.ndarray,
        sample_rate: int,
        duration_sec: float,
        enable_asr: bool = True,
        model_size: str = DEFAULT_WHISPER_MODEL,
        language: str | None = None,
    ) -> LinguisticAnalysisResult:
        n_seconds = max(1, int(math.ceil(max(float(duration_sec), 1.0))))
        if not enable_asr:
            return _empty_linguistic(n_seconds, "用户关闭了本地语音转写，语言学模态未启用，系统已自动降级为四模态。")

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        if arr.size == 0 or float(np.max(np.abs(arr))) < 1e-4:
            return _empty_linguistic(n_seconds, "无有效人声音轨，语音转写与语言学模态已自动降级。")

        # faster-whisper expects 16kHz mono float32
        if sample_rate != 16000 and arr.size > 1:
            new_len = max(1, int(round(arr.size * 16000.0 / float(sample_rate))))
            x_old = np.linspace(0.0, 1.0, arr.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            arr = np.interp(x_new, x_old, arr).astype(np.float32)

        try:
            model = get_whisper_model(model_size=model_size)
            lang_arg = language if (language and language.lower() != "auto") else None
            parsed: list[TranscriptSegment] = []
            with _WHISPER_INFER_LOCK:
                raw_segments, info = model.transcribe(
                    arr,
                    language=lang_arg,
                    word_timestamps=True,
                    vad_filter=True,
                    beam_size=1,
                )

                for idx, seg in enumerate(raw_segments):
                    words: list[TranscriptWord] = []
                    for w in getattr(seg, "words", None) or []:
                        w_txt = str(getattr(w, "word", "")).strip()
                        if not w_txt:
                            continue
                        words.append(
                            TranscriptWord(
                                word=w_txt,
                                start_sec=float(getattr(w, "start", seg.start)),
                                end_sec=float(getattr(w, "end", seg.end)),
                                probability=float(getattr(w, "probability", 1.0)),
                            )
                        )
                    text = str(getattr(seg, "text", "")).strip()
                    if not text:
                        continue
                    parsed.append(
                        TranscriptSegment(
                            id=idx,
                            start_sec=float(seg.start),
                            end_sec=float(seg.end),
                            text=text,
                            words=words,
                        )
                    )
                detected_lang = getattr(info, "language", lang_arg)

            return analyze_transcript_segments(parsed, duration_sec=duration_sec, language=detected_lang)
        except Exception as exc:
            return _empty_linguistic(
                n_seconds,
                f"本地 Whisper 语音转写不可用，系统已自动降级为四模态分析：{exc}",
            )
