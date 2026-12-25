"""Source-performance detection becomes per-line dub directions."""
from __future__ import annotations

import json

import pytest

from services import delivery_analysis as da
from services.prosody_mirror import SegmentSpan


def _acoustic(emotion="neutral", score=0.9, laugh=0.0, sigh=0.0):
    return {"emotion": emotion, "emotion_score": score,
            "nonverbal": {"laughing": laugh, "sighing": sigh}}


def test_confident_emotion_and_laugh_become_direction():
    r = da.merge_line("s1", None, _acoustic("happy", 0.83, laugh=0.71))
    assert r.tokens == {"emotion": ["happy"], "nonverbal": ["laughing"]}
    assert r.direction == "happy, laughing"
    assert r.evidence["emotion"] == {"label": "happy", "score": 0.83}


def test_unsure_or_neutral_emotion_adds_nothing():
    assert da.merge_line("s", None, _acoustic("angry", 0.41)).direction == ""
    assert da.merge_line("s", None, _acoustic("neutral", 0.99)).direction == ""
    assert da.merge_line("s", None, _acoustic("disgusted", 0.95)).direction == ""


def test_prosody_keeps_delivery_but_never_emotion():
    prosody = {"tokens": {"energy": ["energetic"], "pace": ["quick"], "emotion": ["happy"]},
               "z": {"loudness_db": 1.4}, "measured": True}
    r = da.merge_line("s", prosody, None)
    assert r.tokens == {"energy": ["energetic"], "pace": ["quick"]}
    assert r.direction == "energetic, quick"


def test_sad_voice_drops_contradicting_energy():
    prosody = {"tokens": {"energy": ["urgent"], "intimacy": ["whispered"]}, "measured": True}
    r = da.merge_line("s", prosody, _acoustic("sad", 0.9))
    assert "energy" not in r.tokens and r.tokens["intimacy"] == ["whispered"]


def test_skipped_line_keeps_prosody_only():
    r = da.merge_line("s", {"tokens": {"pace": ["slow"]}}, {"id": "s", "skipped": "too short"})
    assert r.direction == "slow" and "emotion" not in r.evidence


def test_directions_reach_drama3_as_tags():
    from engines.audiocpp import drama3_tags

    r = da.merge_line("s", {"tokens": {"intimacy": ["announcing"]}}, _acoustic("angry", 0.8, laugh=0.6))
    assert drama3_tags(r.direction) == ["[laughs]", "[shouting]"]


@pytest.mark.parametrize(
    ("score", "z", "level"),
    [
        (0.95, {"loudness_db": 1.6}, "strong"),     # confident and loud
        (0.95, {"loudness_db": 0.2}, None),         # confident but at normal level: medium
        (0.66, {"loudness_db": 0.1}, "light"),      # unsure and calm
        (0.66, {"pitch_spread_st": 1.2}, None),     # unsure but animated: medium
    ],
)
def test_intensity_combines_confidence_and_arousal(score, z, level):
    assert da.intensity_of(score, z) == level


def test_strong_and_light_reach_the_direction():
    loud = {"tokens": {}, "z": {"loudness_db": 1.5}}
    assert da.merge_line("s", loud, _acoustic("angry", 0.93)).direction == "angry, strong"
    calm = {"tokens": {}, "z": {"loudness_db": 0.0}}
    assert da.merge_line("s", calm, _acoustic("angry", 0.65)).direction == "angry, light"


class FakeLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def chat(self, system, user):
        self.calls.append(user)
        return self.reply


def test_llm_marks_performed_anger_as_playful():
    lines = [da.merge_line("s1", None, _acoustic("angry", 0.9)).to_dict(),
             da.merge_line("s2", None, _acoustic("happy", 0.9)).to_dict()]
    texts = {"s1": "Get out of here, you animal!", "s2": "I love this crowd."}
    llm = FakeLLM('```json\n{"s1": "playful", "s2": "sincere", "zz": "teasing"}\n```')
    intents = da.refine_intent(lines, texts, llm=llm)
    assert intents == {"s1": "playful"}            # only ambiguous emotions are judged
    assert "s2: emotion" not in llm.calls[0]
    da.apply_intent(lines, intents)
    assert lines[0]["direction"] == "angry, playful"
    assert lines[1]["direction"] == "happy"


def test_intent_failures_keep_the_acoustic_direction():
    lines = [da.merge_line("s1", None, _acoustic("angry", 0.9)).to_dict()]
    assert da.refine_intent(lines, {"s1": "x"}, llm=FakeLLM("not json")) == {}
    assert da.refine_intent(lines, {"s1": "x"}, llm=FakeLLM('{"s1": "furious"}')) == {}
    assert lines[0]["direction"] == "angry"


def test_detect_falls_back_to_prosody_without_the_analyzer(monkeypatch, tmp_path):
    import numpy as np
    import soundfile as sf

    sr = 16000
    t = np.arange(sr * 2) / sr
    sf.write(str(tmp_path / "v.wav"), (0.2 * np.sin(2 * np.pi * 180 * t)).astype("float32"), sr)
    monkeypatch.delenv(da.PYTHON_ENV, raising=False)
    out = da.detect(str(tmp_path / "v.wav"), [SegmentSpan("a", 0.1, 0.9), SegmentSpan("b", 1.0, 1.9)])
    assert out["acoustic"]["available"] is False and da.PYTHON_ENV in out["acoustic"]["reason"]
    assert [s["id"] for s in out["segments"]] == ["a", "b"]


def test_analyzer_output_is_merged(monkeypatch, tmp_path):
    monkeypatch.setattr(da, "run_analyzer", lambda audio, spans: {
        "emotion_model": "e2v", "nonverbal_model": "ast", "device": "cuda",
        "lines": [{"id": "a", **_acoustic("surprised", 0.77)}],
    })
    monkeypatch.setattr("services.prosody_mirror.mirror_file", lambda path, spans: [])
    out = da.detect("unused.wav", [SegmentSpan("a", 0.0, 1.0)])
    assert out["acoustic"]["available"] is True
    assert out["segments"][0]["direction"] == "surprised"


def test_analyzer_failure_is_reported(monkeypatch, tmp_path):
    fake = tmp_path / "python"
    fake.write_text("")
    monkeypatch.setenv(da.PYTHON_ENV, str(fake))

    class Done:
        returncode, stdout, stderr = 1, "", "CUDA error: out of memory"

    monkeypatch.setattr(da.subprocess, "run", lambda *a, **k: Done())
    with pytest.raises(RuntimeError, match="out of memory"):
        da.run_analyzer("a.wav", [SegmentSpan("a", 0.0, 1.0)])
