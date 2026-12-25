"""scripts/dub_quality.py end to end with fake models (#3129)."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

SR = 16000
SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "dub_quality.py"


def _load():
    spec = importlib.util.spec_from_file_location("dub_quality_script", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _speech(spans, total=6.0):
    audio = np.zeros(int(total * SR), dtype=np.float32)
    rng = np.random.default_rng(1)
    for a, b in spans:
        audio[int(a * SR):int(b * SR)] = 0.2 * rng.standard_normal(int(b * SR) - int(a * SR))
    return audio


class FakeModels:
    """Hears the line as given in ``heard``; one voice for everything."""

    def __init__(self, heard):
        self.heard = heard
        self.calls = 0

    def transcribe(self, audio):
        self.calls += 1
        return self.heard.pop(0), "pt", 0.98

    def embed(self, audio):
        return np.array([1.0, 0.2]) if len(audio) >= SR else None

    def judge(self, prompt):
        return (5, []) if "Ele faleceu" in prompt.split(">>>")[1].splitlines()[0] else (1, ["wrong_meaning"])


def _job(tmp_path):
    sf.write(tmp_path / "vocals.wav", _speech([(1.0, 2.0), (3.5, 4.5)]), SR)
    return {
        "vocals_path": str(tmp_path / "vocals.wav"),
        "segments": [{"id": "a", "speaker_id": "Speaker 1"}, {"id": "b", "speaker_id": "Speaker 1"}],
        "dubbed_tracks": {"pt": {"source_segments": [
            {"id": "a", "start": 1.0, "end": 2.0, "text": "Ele faleceu."},
            {"id": "b", "start": 3.5, "end": 4.5, "text": "Ele passou."},
        ]}},
    }


TRANSLATION = [{"id": "a", "speaker": "Speaker 1", "en": "He passed.", "pt": "Ele faleceu."},
               {"id": "b", "speaker": "Speaker 1", "en": "He passed.", "pt": "Ele passou."}]


def test_job_lines_join_timeline_speakers_and_texts(tmp_path):
    mod = _load()
    rows = mod.job_lines(_job(tmp_path), "pt", TRANSLATION)
    assert [(r["id"], r["source"], r["target"], r["src"], r["dub"]) for r in rows] == [
        ("a", "He passed.", "Ele faleceu.", (1.0, 2.0), (1.0, 2.0)),
        ("b", "He passed.", "Ele passou.", (3.5, 4.5), (3.5, 4.5)),
    ]


def test_a_good_dub_outscores_one_that_talks_through_the_pause(tmp_path):
    mod = _load()
    job = _job(tmp_path)
    rows = mod.job_lines(job, "pt", TRANSLATION)
    sf.write(tmp_path / "good_voice.wav", _speech([(1.0, 2.0), (3.5, 4.5)]), SR)
    sf.write(tmp_path / "bad_voice.wav", _speech([(1.0, 4.5)]), SR)  # speaks through the gap
    good = mod.score_version(FakeModels(["Ele faleceu.", "Ele passou."]), job, rows,
                             tmp_path / "good_voice.wav", "pt", "en", {})
    bad = mod.score_version(FakeModels(["Ele faleceu french", "Ele passou."]), job, rows,
                            tmp_path / "bad_voice.wav", "pt", "en", {})
    assert good["video"]["score"] > bad["video"]["score"]
    line_a = bad["lines"][0]
    assert line_a["after_end"] == "french"
    assert any("after the line's end" in i for i in line_a["issues"])
    # The judge flags the literal "ele passou" for "he passed" (died).
    assert good["lines"][1]["meaning"] == 1 and "translation: wrong meaning" in good["lines"][1]["issues"]
    md = mod.report_md({"video": {"versions": {"good": good, "bad": bad}}})
    assert "| video | bad | good |" in md and "wrong meaning" in md


def test_the_judge_runs_once_per_line_across_versions(tmp_path):
    mod = _load()
    job = _job(tmp_path)
    rows = mod.job_lines(job, "pt", TRANSLATION)
    sf.write(tmp_path / "v_voice.wav", _speech([(1.0, 2.0), (3.5, 4.5)]), SR)
    judged: dict = {}
    calls = []

    class Counting(FakeModels):
        def judge(self, prompt):
            calls.append(prompt)
            return super().judge(prompt)

    for _ in range(2):
        mod.score_version(Counting(["Ele faleceu.", "Ele passou."]), job, rows,
                          tmp_path / "v_voice.wav", "pt", "en", judged)
    assert len(calls) == 2  # two lines, judged once each
