"""Off-mic replies stay in their original voice (#3129).

Crowd work: the audience's short reply ("I'm his cousin.") was transcribed
into the comedian's line and voiced by the comedian's clone. Its level on the
vocals stem gives it away; it leaves the dub and is copied into the bed.
"""
from __future__ import annotations

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

from services import offmic_speech as om  # noqa: E402

SR = 16000


def _tone(seconds, amp, sr=SR, freq=220.0):
    t = np.arange(int(seconds * sr)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _words(spec):
    """[(text, start, end), ...] → word dicts."""
    return [{"text": t, "start": a, "end": b} for t, a, b in spec]


def _crowd_work_audio(sr=SR):
    """Loud comedian everywhere except a quiet reply at 4.8–5.8 s."""
    audio = np.zeros(int(12 * sr), dtype=np.float32)
    for a, b in [(0.0, 1.2), (2.0, 2.9), (3.5, 4.4), (6.6, 7.6), (8.9, 11.6)]:
        audio[int(a * sr):int(a * sr) + int((b - a) * sr)] = _tone(b - a, 0.3, sr)
    audio[int(4.8 * sr):int(4.8 * sr) + int(1.0 * sr)] = _tone(1.0, 0.01, sr, 330.0)  # ~ -30 dB
    return audio


def _segments():
    return [
        {"id": "s0", "start": 0.0, "end": 6.3, "speaker_id": "Speaker 1",
         "text": "My boy over here? What's up, man? Who you here with? I'm his cousin.",
         "text_original": "My boy over here? What's up, man? Who you here with? I'm his cousin.",
         "words": _words([("My", 0.0, 0.3), ("boy", 0.3, 0.6), ("over", 0.6, 0.9), ("here?", 0.9, 1.2),
                          ("What's", 2.0, 2.3), ("up,", 2.3, 2.6), ("man?", 2.6, 2.9),
                          ("Who", 3.5, 3.7), ("you", 3.7, 3.9), ("here", 3.9, 4.1), ("with?", 4.1, 4.4),
                          ("I'm", 4.8, 5.2), ("his", 5.2, 5.4), ("cousin.", 5.4, 5.8)])},
        {"id": "s1", "start": 6.6, "end": 11.6, "speaker_id": "Speaker 1",
         "text": "You here with your cousin? Jake, good to meet you, dog.",
         "words": _words([("You", 6.6, 6.8), ("here", 6.8, 7.0), ("with", 7.0, 7.2), ("your", 7.2, 7.4),
                          ("cousin?", 7.4, 7.6), ("Jake,", 8.9, 9.4), ("good", 9.4, 9.8), ("to", 9.8, 10.0),
                          ("meet", 10.0, 10.5), ("you,", 10.5, 11.0), ("dog.", 11.0, 11.6)])},
    ]


def test_quiet_short_sentence_is_found_and_loud_ones_are_not():
    found = om.find_offmic_sentences(_segments(), _crowd_work_audio(), SR)
    assert [s.text for s in found] == ["I'm his cousin."]
    reply = found[0]
    assert reply.segment_id == "s0" and (reply.start, reply.end) == (4.8, 5.8)
    assert reply.speaker_db - reply.level_db >= om.OFFMIC_DB


def test_trailing_reply_leaves_the_line_and_the_line_keeps_its_start():
    segs = _segments()
    found = om.find_offmic_sentences(segs, _crowd_work_audio(), SR)
    out = om.strip_offmic(segs, found)
    assert [s["id"] for s in out] == ["s0", "s1"]
    assert out[0]["text"] == "My boy over here? What's up, man? Who you here with?"
    assert out[0]["text_original"] == out[0]["text"]
    assert out[0]["start"] == 0.0 and out[0]["end"] == 4.4  # ends before the reply
    assert out[1] is segs[1]  # untouched line passes through


def test_reply_in_the_middle_splits_the_line_around_it():
    seg = _segments()[1]
    found = [om.OffMicSentence("s1", 5, 5, 8.9, 9.4, "Jake,", -30.0, -12.0)]
    out = om.strip_offmic([seg], found)
    assert [s["id"] for s in out] == ["s1", "s1-o1"]
    assert out[0]["text"] == "You here with your cousin?" and out[0]["end"] == 7.6
    assert out[1]["text"] == "good to meet you, dog." and out[1]["start"] == 9.4
    assert out[1]["end"] == 11.6


def test_a_speaker_with_too_few_sentences_is_left_alone():
    seg = _segments()[0]
    seg["words"] = seg["words"][:4] + seg["words"][-3:]  # 2 sentences
    assert om.find_offmic_sentences([seg], _crowd_work_audio(), SR) == []


def test_long_quiet_passage_is_the_speaker_not_a_reply():
    segs = _segments()
    audio = _crowd_work_audio()
    # Make "Jake, good to meet you, dog." (2.7 s) quiet: still a reply-length
    # sentence, so it is found; stretch it past OFFMIC_MAX_S and it is not.
    audio[int(8.9 * SR):int(11.6 * SR)] *= 0.03
    assert "Jake, good to meet you, dog." in [s.text for s in om.find_offmic_sentences(segs, audio, SR)]
    segs[1]["words"][5]["start"] = 7.9
    assert "Jake, good to meet you, dog." not in [
        s.text for s in om.find_offmic_sentences(segs, audio, SR)
    ]


def test_bed_gets_the_reply_faded_in_and_nothing_else(tmp_path):
    sr = 44100
    bed = np.full((sr * 3, 2), 0.05, dtype=np.float32)
    voc = np.full((sr * 3, 2), 0.2, dtype=np.float32)
    sf.write(tmp_path / "bed.wav", bed, sr, subtype="FLOAT")
    sf.write(tmp_path / "voc.wav", voc, sr, subtype="FLOAT")
    out = om.bed_with_offmic(str(tmp_path / "bed.wav"), str(tmp_path / "voc.wav"),
                             [(1.0, 1.5)], str(tmp_path / "out.wav"))
    mixed, _ = sf.read(out, dtype="float32", always_2d=True)
    assert mixed.shape == bed.shape
    assert np.allclose(mixed[: int(0.9 * sr)], 0.05)            # before: bed only
    assert np.allclose(mixed[int(1.1 * sr):int(1.4 * sr)], 0.25)  # reply: bed + vocals
    assert np.allclose(mixed[int(1.8 * sr):], 0.05)              # after: bed only
    assert 0.05 < mixed[int((1.0 - om._PAD_BEFORE_S) * sr) + 10, 0] < 0.25  # faded edge


def test_keep_offmic_replies_end_to_end_and_rerun_rebuilds_from_the_base(tmp_path):
    sr = SR
    audio = _crowd_work_audio(sr)
    sf.write(tmp_path / "vocals.wav", audio, sr)
    sf.write(tmp_path / "no_vocals.wav", np.zeros_like(audio), sr)
    segs, updates, found = om.keep_offmic_replies(
        _segments(), vocals_path=str(tmp_path / "vocals.wav"),
        base_bed=str(tmp_path / "no_vocals.wav"), job_dir=str(tmp_path),
    )
    assert [s.text for s in found] == ["I'm his cousin."]
    assert updates["no_vocals_base_path"] == str(tmp_path / "no_vocals.wav")
    assert updates["no_vocals_path"] == str(tmp_path / om.BED_FILENAME)
    assert updates["offmic_replies"][0]["text"] == "I'm his cousin."
    assert "cousin" not in segs[0]["text"]
    bed, _ = sf.read(updates["no_vocals_path"], dtype="float32")
    assert np.abs(bed[int(5.0 * sr):int(5.5 * sr)]).max() > 0.005  # the reply is in the bed
    assert np.abs(bed[int(0.2 * sr):int(1.0 * sr)]).max() == 0.0   # the comedian is not

    # A transcript without replies resets the bed to the untouched one.
    quiet_free = [dict(_segments()[1])]
    _segs, updates2, found2 = om.keep_offmic_replies(
        quiet_free, vocals_path=str(tmp_path / "vocals.wav"),
        base_bed=str(tmp_path / "no_vocals.wav"), job_dir=str(tmp_path),
    )
    assert found2 == [] and updates2["no_vocals_path"] == str(tmp_path / "no_vocals.wav")


def test_without_a_separated_bed_nothing_changes(tmp_path):
    segs = _segments()
    out, updates, found = om.keep_offmic_replies(segs, vocals_path=None, base_bed=None, job_dir=str(tmp_path))
    assert out is segs and updates == {} and found == []
