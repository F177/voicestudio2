"""'Match original' pulls a dry dub toward the original recording."""
from __future__ import annotations

import os

import numpy as np
import soundfile as sf

from services import acoustic_match as am

SR = 16000


def _speech(seconds: float, f0: float, seed: int) -> np.ndarray:
    """Pseudo-speech: harmonic bursts with pauses (phrases of ~0.8 s)."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
    gate = ((t % 1.3) < 0.8).astype(np.float32)
    return (0.1 * tone * gate + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def _job(spans_src, spans_dub, speaker="Speaker 1"):
    return {
        "dubbed_tracks": {"pt": {"source_segments": [{"start": a, "end": b} for a, b in spans_src]}},
        "fit_plans": {"pt": {"fitted_segments": [{"id": f"s{i}", "start": a, "end": b}
                                                 for i, (a, b) in enumerate(spans_dub)]}},
        "segments": [{"start": a, "end": b, "speaker_id": speaker,
                      "words": [{"start": a, "end": b - 0.4, "text": "x"}]} for a, b in spans_src],
    }


def test_eq_pulls_the_spectrum_toward_the_original():
    dub = _speech(6.0, 140, 1)
    b, a = __import__("scipy.signal", fromlist=["butter"]).butter(4, 3000 / (SR / 2), "low")
    original = __import__("scipy.signal", fromlist=["lfilter"]).lfilter(b, a, _speech(6.0, 140, 2)).astype(np.float32)
    spans = [(0.0, 2.6), (2.6, 5.2)]
    out, stats = am.process(_job(spans, spans), "pt", dub, original, SR)
    spk = stats["speakers"]["Speaker 1"]["spectral_distance_db"]
    assert spk["after_eq"] < spk["before"] * 0.5
    assert out.shape == dub.shape and np.max(np.abs(out)) <= 0.98 + 1e-6


def test_lines_take_the_source_loudness():
    dub = _speech(6.0, 150, 3)
    original = _speech(6.0, 150, 4)
    original[: int(2.6 * SR)] *= 0.25   # the original's first line was quiet
    spans = [(0.0, 2.6), (2.6, 5.2)]
    out, _ = am.process(_job(spans, spans), "pt", dub, original, SR)
    first = am.level_db(out[: int(2.6 * SR)], SR)
    second = am.level_db(out[int(2.6 * SR): int(5.2 * SR)], SR)
    assert second - first > 8  # ~12 dB quieter in the source stays quieter in the dub


def test_room_never_exceeds_the_cap():
    dub = _speech(8.0, 160, 5)
    original = _speech(8.0, 160, 6) + 0.05 * np.random.default_rng(7).standard_normal(8 * SR).astype(np.float32)
    spans = [(0.0, 2.6), (2.6, 5.2), (5.2, 7.8)]
    _, stats = am.process(_job(spans, spans), "pt", dub, original, SR)
    assert am.WET_MIN <= stats["room"]["wet_db"] <= am.WET_MAX


def test_match_track_caches_and_never_touches_the_dub(tmp_path):
    spans = [(0.0, 2.6), (2.6, 5.2)]
    track = tmp_path / "dubbed_pt.wav"
    vocals = tmp_path / "vocals.wav"
    sf.write(str(track), _speech(6.0, 150, 8), SR)
    sf.write(str(vocals), _speech(6.0, 150, 9), SR)
    before = track.read_bytes()
    first = am.match_track(_job(spans, spans), "pt", str(track), str(vocals), str(tmp_path))
    assert os.path.exists(first) and track.read_bytes() == before
    mtime = os.path.getmtime(first)
    assert am.match_track(_job(spans, spans), "pt", str(track), str(vocals), str(tmp_path)) == first
    assert os.path.getmtime(first) == mtime  # cached, not rebuilt
    assert os.path.exists(os.path.splitext(first)[0] + ".json")
