from __future__ import annotations

import numpy as np

from veritas.analyzers.linguistic import (
    LinguisticAnalyzer,
    analyze_transcript_segments,
    extract_cues_from_text,
)
from veritas.models import TranscriptSegment, TranscriptWord


def test_chinese_plural_we_not_miscounted_as_first_person_singular() -> None:
    _, counts_plural, _ = extract_cues_from_text("我们一起核对了报表，咱们团队没有任何问题。")
    assert counts_plural["first_person_singular"] == 0

    _, counts_singular, _ = extract_cues_from_text("我按计划完成了工作，本人自己复核过。")
    assert counts_singular["first_person_singular"] >= 2


def test_bilingual_cues_non_overlapping_and_silence_seconds_zero_confidence() -> None:
    segments = [
        TranscriptSegment(
            id=0,
            start_sec=0.5,
            end_sec=3.2,
            text="今天上午我按时完成了任务，I finished my report on time.",
            words=[
                TranscriptWord(word="今天上午", start_sec=0.5, end_sec=1.2),
                TranscriptWord(word="我按时完成了任务", start_sec=1.3, end_sec=2.3),
                TranscriptWord(word="I finished my report", start_sec=2.4, end_sec=3.2),
            ],
        ),
        TranscriptSegment(
            id=1,
            start_sec=7.5,
            end_sec=11.0,
            text="嗯，那个，说实话大概也许绝对没有碰过，um honestly maybe I don't remember.",
            words=[
                TranscriptWord(word="嗯", start_sec=7.5, end_sec=7.7),
                TranscriptWord(word="那个", start_sec=8.4, end_sec=8.7),
                TranscriptWord(word="说实话", start_sec=9.4, end_sec=9.9),
                TranscriptWord(word="honestly maybe", start_sec=10.1, end_sec=11.0),
            ],
        ),
    ]

    res = analyze_transcript_segments(segments, duration_sec=14.0)
    assert res.available is True

    # Silent seconds (4, 5, 6, 12, 13) MUST have 0.0 confidence so silence is never penalized
    for silent_s in (4, 5, 6, 12, 13):
        assert res.confidence_per_sec[silent_s] == 0.0

    assert res.confidence_per_sec[1] > 0.5
    assert res.confidence_per_sec[8] > 0.5

    # Stress segment cues detected and elevate rates over calm segment
    assert res.features["filler_rate"][8] > res.features["filler_rate"][1]
    assert res.features["hedging_rate"][8] > res.features["hedging_rate"][1]
    assert res.features["honesty_emphasis_rate"][8] > res.features["honesty_emphasis_rate"][1]
    assert res.features["negation_rate"][8] > res.features["negation_rate"][1]
    assert res.features["response_latency"][8] > 3.0
    assert res.features["intra_pause_rate"][8] >= 2.0

    # Ensure highlighted cues never overlap in character offsets
    cues = res.segments[1].cues
    assert len(cues) >= 5
    for prev, curr in zip(cues, cues[1:]):
        assert prev.end_char <= curr.start_char


def test_linguistic_analyzer_degrades_when_asr_disabled() -> None:
    samples = np.ones(16000 * 3, dtype=np.float32) * 0.1
    res = LinguisticAnalyzer().analyze(samples, sample_rate=16000, duration_sec=3.0, enable_asr=False)
    assert res.available is False
    assert float(np.max(res.confidence_per_sec)) == 0.0
    assert "降级" in res.note or "关闭" in res.note


def test_chinese_normal_sentences_zero_false_positives_and_latency_window() -> None:
    import pytest

    from veritas.analyzers.linguistic import get_whisper_model

    cues, counts, _ = extract_cues_from_text("我们应该按计划推进，这不是系统问题，保证金和其实验均没有异常。")
    assert counts["honesty_emphasis"] == 0
    assert counts["hedging"] == 0
    assert counts["negation"] == 0
    assert counts["filler"] == 0
    assert len(cues) == 0

    segments = [
        TranscriptSegment(id=0, start_sec=0.0, end_sec=2.0, text="我准备好了。"),
        TranscriptSegment(
            id=1,
            start_sec=6.0,
            end_sec=16.0,
            text="我按计划核对了报表。",
            words=[
                TranscriptWord(word="我按计划", start_sec=6.0, end_sec=8.0),
                TranscriptWord(word="核对了", start_sec=9.0, end_sec=11.0),
                TranscriptWord(word="报表", start_sec=12.0, end_sec=16.0),
            ],
        ),
    ]
    res = analyze_transcript_segments(segments, duration_sec=16.0)
    # Response latency only applies to first 2 seconds of segment [6, 8)
    assert res.features["response_latency"][6] > 3.0
    assert res.features["response_latency"][7] > 3.0
    assert res.features["response_latency"][10] == 0.0
    # Intra-pause rate normalized per 5 seconds: 2 pauses / 10s * 5 = 1.0
    assert res.features["intra_pause_rate"][10] == pytest.approx(1.0, abs=1e-3)

    with pytest.raises(ValueError):
        get_whisper_model("invalid-model-name")
