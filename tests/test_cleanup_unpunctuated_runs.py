"""Clean-up re-cuts unpunctuated ASR runs at pauses (#3129).

Whisper returned the end of the 2-chairs short with no punctuation, chopped
every few seconds wherever its window ended, so lines like "here against this
we don't know it could" were translated as fragments.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMNIVOICE_DISABLE_FILE_LOG", "1")

from services.segmentation import MAX_DUR, clean_up_segments


def _seg(sid, words, speaker="Speaker 2"):
    text = " ".join(t for t, _a, _b in words)
    return {"id": sid, "start": words[0][1], "end": words[-1][2], "speaker_id": speaker,
            "text": text, "text_original": text,
            "words": [{"text": t, "start": a, "end": b} for t, a, b in words]}


def _two_chairs_tail():
    # Real word times from the short; pauses at 34.4→36.3 and 39.4→41.1.
    return [
        _seg("s4", [("shut", 33.7, 34.0), ("up", 34.0, 34.4), ("he's", 36.3, 36.6), ("at", 36.6, 36.7),
                    ("a", 36.7, 36.8), ("comedy", 36.8, 37.2), ("show", 37.2, 37.5), ("he", 37.5, 37.6),
                    ("know", 37.6, 37.8), ("what", 37.8, 38.08)]),
        _seg("s5", [("he", 38.08, 38.3), ("came", 38.3, 38.7), ("for", 38.7, 39.43),
                    ("all", 41.07, 41.3), ("right", 41.3, 41.6), ("that's", 41.6, 41.9), ("not", 41.9, 42.0),
                    ("sure", 42.0, 42.2), ("he", 42.2, 42.3), ("can", 42.3, 42.4), ("totally", 42.4, 42.5)]),
        _seg("s6", [("be", 42.5, 42.7), ("here", 42.7, 43.0), ("against", 43.0, 43.4), ("this", 43.4, 43.7),
                    ("we", 43.7, 43.8), ("don't", 43.8, 44.0), ("know", 44.0, 44.16), ("it", 44.31, 44.4),
                    ("could", 44.4, 44.43)]),
        _seg("s7", [("have", 44.43, 44.6), ("been", 44.6, 44.8), ("just", 44.8, 45.0), ("Jake", 45.0, 45.4),
                    ("that", 45.4, 45.6), ("wanted", 45.6, 45.9), ("to", 45.9, 46.0), ("come", 46.0, 46.2),
                    ("to", 46.2, 46.3), ("the", 46.3, 46.4), ("show", 46.4, 46.7), ("he", 46.7, 46.8),
                    ("was", 46.8, 46.95)]),
        _seg("s8", [("like", 46.95, 47.2), ("oh", 47.2, 47.4), ("but", 47.4, 47.6), ("parking", 47.6, 48.0),
                    ("is", 48.0, 48.1), ("gonna", 48.1, 48.3), ("be", 48.3, 48.4), ("a", 48.4, 48.5),
                    ("disaster", 48.5, 49.0), ("Logan", 49.0, 49.28)]),
    ]


def test_unpunctuated_run_is_cut_at_its_pauses_not_its_asr_windows():
    out = clean_up_segments(_two_chairs_tail())
    texts = [s["text"] for s in out]
    # "shut up" is its own beat: 1.9 s of silence follows it, so it is not
    # folded into the next line (KEEP_APART_GAP).
    assert texts == [
        "shut up",
        "he's at a comedy show he know what he came for",
        "all right that's not sure he can totally be here against this we don't know it could "
        "have been just Jake that wanted to come to the show he was like oh but parking is gonna "
        "be a disaster Logan",
    ]
    # No piece straddles a pause and none exceeds the length limit.
    for s in out:
        assert s["end"] - s["start"] <= MAX_DUR + 1e-6
        w = s["words"]
        assert sum(b["start"] - a["end"] >= 1.0 for a, b in zip(w, w[1:])) <= 1
    # Every word survives exactly once, in order, and each piece's text is its words.
    words = [w["text"] for s in out for w in s["words"]]
    assert words == [w["text"] for s in _two_chairs_tail() for w in s["words"]]
    for s in out:
        assert s["text"] == " ".join(w["text"] for w in s["words"]) == s["text_original"]
    # The run keeps its outer bounds and the first line's id.
    assert out[0]["id"].startswith("s4") and out[0]["start"] == 33.7 and out[-1]["end"] == 49.28
    assert len({s["id"] for s in out}) == len(out)


def test_an_over_long_piece_is_split_at_its_longest_pause():
    tail = _two_chairs_tail()
    # Close the 39.4→41.1 pause: "he's at a comedy show … Logan" now runs on
    # for 11.5 s, over MAX_DUR, so it is cut at its longest remaining pause.
    for s in tail:
        for w in s["words"]:
            if w["start"] >= 41.0:
                w["start"] -= 1.5
                w["end"] -= 1.5
        s["start"], s["end"] = s["words"][0]["start"], s["words"][-1]["end"]
    out = clean_up_segments(tail)
    assert all(s["end"] - s["start"] <= MAX_DUR + 1e-6 for s in out)
    assert [w["text"] for s in out for w in s["words"]] == [
        w["text"] for s in _two_chairs_tail() for w in s["words"]
    ]
    assert len(out) >= 2


def test_punctuated_lines_are_untouched():
    segs = [
        _seg("a", [("Shut", 17.7, 18.0), ("up.", 18.0, 18.4), ("Everybody", 18.4, 18.7),
                   ("shut", 18.7, 19.0), ("up", 19.0, 19.2), ("already.", 19.2, 19.7)]),
        _seg("b", [("I", 19.9, 20.2), ("can", 20.2, 20.4), ("already", 20.4, 20.6), ("tell", 20.6, 21.0),
                   ("how", 21.0, 21.3), ("y'all", 21.3, 21.6), ("feel.", 21.6, 22.0)]),
    ]
    # Same result as without word timings (which turn the new pass off).
    plain = [{k: v for k, v in s.items() if k != "words"} for s in segs]
    assert [s["text"] for s in clean_up_segments(segs)] == [s["text"] for s in clean_up_segments(plain)]


def test_runs_do_not_cross_speakers_or_lines_without_word_times():
    tail = _two_chairs_tail()
    tail[1]["speaker_id"] = "Speaker 1"
    out = clean_up_segments(tail[:2])
    assert {s["speaker_id"] for s in out} == {"Speaker 1", "Speaker 2"}
    plain = [dict(s) for s in _two_chairs_tail()[:2]]
    for s in plain:
        s.pop("words")
    assert [s["text"] for s in clean_up_segments(plain)] == [plain[0]["text"], plain[1]["text"]]


# ── Evenly spread (estimated) word times: re-timed from the vocals ──────────

import numpy as np  # noqa: E402

from services.segmentation import _spread_words, _serialize_words, retime_estimated_words  # noqa: E402

TAIL_TEXT = ("shut up he's at a comedy show he know what he came for all right that's not sure "
             "he can totally be here against this we don't know it could have been just Jake "
             "that wanted to come to the show he was like oh but parking is gonna be a disaster Logan")


def _tail_vocals(sr=16000):
    """Speech at the 2-chairs tail's voiced stretches, silence in its pauses."""
    audio = np.zeros(int(52 * sr), dtype=np.float32)
    rng = np.random.default_rng(0)
    for a, b in [(33.5, 34.4), (36.3, 39.43), (41.07, 44.16), (44.31, 49.26)]:
        audio[int(a * sr):int(b * sr)] = 0.2 * rng.standard_normal(int(b * sr) - int(a * sr))
    return audio, sr


def _estimated_tail():
    words = _serialize_words(_spread_words(TAIL_TEXT, 33.5, 50.17))
    return {"id": "s00004", "start": 33.5, "end": 50.17, "speaker_id": "Speaker 2",
            "text": TAIL_TEXT, "text_original": TAIL_TEXT, "words": words}


def test_spread_words_are_marked_estimated_and_the_mark_survives():
    seg = _estimated_tail()
    assert all(w["estimated"] for w in seg["words"])
    gaps = {round(b["start"] - a["end"], 6) for a, b in zip(seg["words"], seg["words"][1:])}
    assert gaps == {0.0}  # no pause information at all
    from services.segmentation import Word

    assert "estimated" not in _serialize_words([Word(start=0.0, end=0.4, text="hi")])[0]


def test_retiming_puts_the_real_pauses_between_words():
    seg = _estimated_tail()
    audio, sr = _tail_vocals()
    assert retime_estimated_words([seg], audio, sr) == 1
    words = seg["words"]
    big = [(a["text"], b["text"]) for a, b in zip(words, words[1:]) if b["start"] - a["end"] >= 1.0]
    assert len(big) == 2  # the two pauses, and only them
    assert all(w["estimated"] for w in words)
    assert all(a["start"] < a["end"] <= b["start"] for a, b in zip(words, words[1:]))


def test_retimed_tail_is_cut_into_sentences_not_slivers():
    seg = _estimated_tail()
    audio, sr = _tail_vocals()
    retime_estimated_words([seg], audio, sr)
    out = clean_up_segments([seg])
    assert 2 <= len(out) <= 4
    assert all(len(s["text"].split()) >= 4 for s in out)  # no "know what he came" slivers
    # Spoken length (a line keeps the segment's outer end, past the last word).
    assert all(s["words"][-1]["end"] - s["words"][0]["start"] <= MAX_DUR + 1e-6 for s in out)
    assert " ".join(s["text"] for s in out) == TAIL_TEXT


def test_unretimed_estimated_run_is_split_near_its_middle():
    out = clean_up_segments([_estimated_tail()])  # no audio: still evenly spread
    assert len(out) == 2
    sizes = [len(s["words"]) for s in out]
    assert abs(sizes[0] - sizes[1]) <= 1


def test_measured_lines_and_single_stretches_are_not_retimed():
    audio, sr = _tail_vocals()
    measured = _two_chairs_tail()[0]
    before = [dict(w) for w in measured["words"]]
    one_stretch = {"id": "x", "start": 36.4, "end": 39.3, "words": _serialize_words(
        _spread_words("he's at a comedy show", 36.4, 39.3))}
    assert retime_estimated_words([measured, one_stretch], audio, sr) == 0
    assert measured["words"] == before


# ── Real ASR word times reach the dub; short beats stay apart ───────────────

from services.segmentation import (  # noqa: E402
    KEEP_APART_GAP,
    _words_from_whisper,
    segment_transcript,
    shift_timed_segments,
)


def _faster_whisper_like():
    """faster-whisper's shape: segment chunks AND segments with real words."""
    words = [("Tall,", 0.3, 0.7), ("skinny,", 0.8, 1.2), ("what?", 1.3, 1.6),
             ("Black", 4.0, 4.3), ("kid?", 4.3, 4.6),
             ("That's", 7.9, 8.2), ("your", 8.2, 8.4), ("son?", 8.4, 8.8)]
    return [{"text": "Tall, skinny, what? Black kid? That's your son?", "start": 0.3, "end": 8.8,
             "words": [{"word": f" {t}", "start": a, "end": b, "probability": 0.9} for t, a, b in words]}]


def test_chunk_words_are_shifted_to_the_recording_timeline():
    out = shift_timed_segments(_faster_whisper_like(), 30.0)
    assert out[0]["start"] == 30.3 and out[0]["end"] == 38.8
    assert out[0]["words"][0] == {"word": "Tall,", "start": 30.3, "end": 30.7}
    assert shift_timed_segments([{"text": "x", "start": 0, "end": 1, "words": []}], 5) is None
    assert shift_timed_segments(None, 5) is None


def test_real_word_times_are_used_not_spread_evenly():
    words = _words_from_whisper({"segments": shift_timed_segments(_faster_whisper_like(), 0.0),
                                 "chunks": [{"text": "ignored", "timestamp": (0.3, 8.8)}]})
    assert [round(w.start, 1) for w in words][:4] == [0.3, 0.8, 1.3, 4.0]
    assert not any(w.estimated for w in words)


def test_questions_between_laughs_stay_separate_lines():
    """Once: "Tall, skinny, what?" … laugh … "Black kid?" … laugh … "That's your son?"
    were glued into one 8.5 s line, so the dub talked through the laughs."""
    segs = segment_transcript({"segments": _faster_whisper_like()}, duration=10.0)
    texts = [s["text"] for s in segs]
    assert texts == ["Tall, skinny, what?", "Black kid?", "That's your son?"]
    for a, b in zip(segs, segs[1:]):
        assert b["start"] - a["end"] >= KEEP_APART_GAP
    again = clean_up_segments(segs)
    assert [s["text"] for s in again] == texts


def test_close_short_fragments_still_merge():
    words = [("I", 0.0, 0.2), ("mean", 0.2, 0.5), ("it.", 0.5, 0.8),
             ("Really", 1.0, 1.4), ("do.", 1.4, 1.7)]
    seg = [{"text": "I mean it. Really do.", "start": 0.0, "end": 1.7,
            "words": [{"word": t, "start": a, "end": b} for t, a, b in words]}]
    out = segment_transcript({"segments": seg}, duration=2.0)
    assert len(out) == 1
