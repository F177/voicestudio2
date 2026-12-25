"""Automatic dub quality score (#3129): the measurements behind each verdict."""
from __future__ import annotations

import numpy as np
import pytest

from services import dub_quality as dq

SR = 16000


def _speech(spans, total=6.0, sr=SR, amp=0.2):
    audio = np.zeros(int(total * sr), dtype=np.float32)
    rng = np.random.default_rng(0)
    for a, b in spans:
        audio[int(a * sr):int(b * sr)] = amp * rng.standard_normal(int(b * sr) - int(a * sr))
    return audio


def test_text_errors_ignore_case_accents_punctuation_and_tags():
    assert dq.char_error_rate("Ele faleceu.", "[Brazilian accent] ele FALECEU") == 0.0
    assert dq.char_error_rate("Ele faleceu.", "Ele passou.") > 0.2
    assert dq.char_error_rate("", "x") is None


def test_words_after_the_end_are_the_engine_running_on():
    out = dq.word_alignment("De repente um significado diferente.",
                            "De repente, um significado diferente. French")
    assert out == {"missing": 0, "extra": 1, "after_end": "french"}
    assert dq.word_alignment("Boa sorte.", "Boa sorte.")["after_end"] == ""
    assert dq.word_alignment("Eu juro que não sabia", "Eu juro")["missing"] == 3


def test_length_ratio_catches_padding():
    assert dq.length_ratio("Adopted?", "Adotado?") == pytest.approx(1.0, abs=0.01)
    padded = dq.length_ratio("Adopted?", "Adotado? Tipo, a semelhança não é muito evidente, né?")
    assert padded > 4


def test_voiced_mask_bridges_short_gaps_only():
    mask = dq.voiced_mask(_speech([(1.0, 2.0), (2.1, 3.0), (4.0, 5.0)]), SR)
    frame = lambda t: int(t / dq.FRAME_S)  # noqa: E731
    assert mask[frame(2.05)]          # 0.1 s gap bridged
    assert not mask[frame(3.5)]       # 1 s gap is silence
    assert mask[frame(4.5)] and not mask[frame(0.5)]


def test_sync_measures_talking_through_a_laugh():
    original = dq.voiced_mask(_speech([(1.0, 2.0), (4.0, 5.0)]), SR)   # pause = laugh
    in_sync = dq.voiced_mask(_speech([(1.0, 2.0), (4.0, 5.0)]), SR)
    through = dq.voiced_mask(_speech([(1.0, 5.0)]), SR)                 # one fluent sentence
    good = dq.sync_metrics(original, in_sync, 1.0, 5.0)
    bad = dq.sync_metrics(original, through, 1.0, 5.0)
    assert good["overlap"] > 0.9 and good["dub_over_silence_s"] < 0.1
    assert bad["overlap"] < 0.6 and bad["dub_over_silence_s"] > 1.5
    late = dq.sync_metrics(original, dq.voiced_mask(_speech([(1.6, 2.6)]), SR), 1.0, 2.0)
    assert late["onset_offset_s"] == pytest.approx(0.6, abs=0.05)


def _line(**kw):
    base = dict(id="s1", speaker="Speaker 1", start=0.0, end=2.0, source="He passed.",
                target="Ele faleceu.")
    return dq.LineQuality(**{**base, **kw})


def test_a_clean_line_scores_very_good():
    line = dq.score_line(_line(heard="Ele faleceu.", cer=0.0, heard_language="pt", language_prob=0.99,
                               sync={"overlap": 0.85, "onset_offset_s": 0.05, "dub_over_silence_s": 0.1,
                                     "silent_over_speech_s": 0.1},
                               voice_similarity=0.75, length_ratio=1.1, meaning=5), "pt")
    assert line.score >= 85 and line.issues == []
    assert dq.grade(line.score) == "very good"


def test_each_problem_lowers_the_score_and_says_why():
    leaked = dq.score_line(_line(heard="Ele faleceu french", cer=0.1, after_end="french"), "pt")
    assert any("after the line's end" in i for i in leaked.issues)
    english = dq.score_line(_line(heard_language="en", language_prob=0.9, cer=0.0), "pt")
    assert english.subscores["language"] == 0.0 and any("heard as en" in i for i in english.issues)
    through = dq.score_line(_line(sync={"overlap": 0.4, "onset_offset_s": 0.0, "dub_over_silence_s": 2.5,
                                        "silent_over_speech_s": 0.0}), "pt")
    assert through.score < 30 and any("while the original is silent" in i for i in through.issues)
    wrong = dq.score_line(_line(meaning=1, judge_issues=["wrong_meaning"]), "pt")
    assert wrong.score == 0.0 and "translation: wrong meaning" in wrong.issues
    padded = dq.score_line(_line(length_ratio=2.2), "pt")
    assert padded.subscores["length"] < 0.2


def test_missing_measurements_are_left_out_not_scored_as_zero():
    only_text = dq.score_line(_line(cer=0.0), "pt")
    assert only_text.score == 100.0 and set(only_text.subscores) == {"intelligibility"}
    assert dq.score_line(_line(), "pt").score is None


def test_video_score_is_duration_weighted_and_lists_the_worst_lines():
    long_good = dq.score_line(_line(id="a", end=8.0, cer=0.0), "pt")
    short_bad = dq.score_line(_line(id="b", start=8.0, end=9.0, cer=0.3), "pt")
    video = dq.score_video([long_good, short_bad], consistency={"Speaker 1": 0.7})
    assert video["score"] == pytest.approx(100 * 8 / 9, abs=0.2)
    assert video["worst_lines"][0]["id"] == "b"
    assert video["speaker_consistency"] == {"Speaker 1": 0.7}
    assert dq.score_video([])["score"] is None


def test_speaker_consistency_shows_voice_switching():
    a, b = np.array([1.0, 0.0]), np.array([0.9, 0.1])
    other = np.array([0.0, 1.0])
    out = dq.speaker_consistency({"steady": [a, b, a], "switching": [a, other], "single": [a]})
    assert out["steady"] > 0.95 and out["switching"] < 0.1 and out["single"] is None


def test_judge_reply_is_parsed_strictly():
    assert dq.parse_judge('Sure! {"meaning": 2, "issues": ["wrong_meaning", "made_up"]}') == (
        2, ["wrong_meaning"])
    assert dq.parse_judge("no json here") == (None, [])
    assert dq.parse_judge('{"meaning": 9, "issues": []}') == (None, [])


def test_judge_context_marks_the_judged_line():
    rows = [{"source": f"en{i}", "target": f"pt{i}"} for i in range(5)]
    ctx = dq.judge_context(rows, 2, window=1)
    assert ctx.splitlines() == ["    en1 => pt1", ">>> en2 => pt2", "    en3 => pt3"]


def test_sync_is_line_relative_when_the_video_was_retimed():
    original = dq.voiced_mask(_speech([(1.0, 2.0), (3.0, 4.0)], total=12.0), SR)
    # The same two phrases, played later and 1.5x slower on the output timeline.
    retimed = dq.voiced_mask(_speech([(6.0, 7.5), (9.0, 10.5)], total=12.0), SR)
    out = dq.sync_for_spans(original, retimed, (1.0, 4.0), (6.0, 10.5))
    assert out["overlap"] > 0.85 and abs(out["onset_offset_s"]) < 0.1
    assert dq.sync_for_spans(original, retimed, (20.0, 21.0), (6.0, 7.0)) is None
