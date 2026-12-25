"""Cut what a cloning engine says after the line's last word (#3129).

A Drama 3 dub of an English short had 0.3-0.9 s of voiced audio after the last
word of 7 of 8 lines, heard as English word endings leaking at each line end.
"""
from __future__ import annotations

import numpy as np

from services import tail_guard as tg

SR = 16000


def _words(spec):
    return [{"word": f" {w}", "start": a, "end": b} for w, a, b in spec]


LINE = "De repente, um significado diferente."
HEARD = _words([("De", 0.0, 0.1), ("repente,", 0.1, 0.5), ("um", 0.5, 0.6),
                ("significado", 0.6, 1.2), ("diferente.", 1.2, 1.9), ("French", 2.2, 2.6)])


def test_cut_lands_after_the_last_requested_word_and_reports_the_junk():
    audio = np.ones(int(2.9 * SR), dtype=np.float32)
    out, cut = tg.trim_tail(audio, SR, LINE, HEARD)
    assert cut is not None
    assert cut.cut_at == round(1.9 + tg.KEEP_AFTER_S, 3)
    assert out.shape[-1] == int(cut.cut_at * SR)
    assert cut.removed_words == "French"
    assert out[-1] == 0.0 and out[0] == 1.0  # faded out, start untouched


def test_accents_case_and_punctuation_do_not_matter():
    heard = _words([("de", 0.0, 0.1), ("repente", 0.1, 0.5), ("um", 0.5, 0.6),
                    ("significado", 0.6, 1.2), ("DIFERENTE", 1.2, 1.9), ("uh", 2.3, 2.5)])
    assert tg.find_line_end(LINE, heard) == 4


def test_a_near_miss_on_the_last_word_still_matches():
    heard = _words([("Você", 0.0, 0.3), ("poderia", 0.3, 0.8), ("ter", 0.8, 1.0),
                    ("feito", 1.0, 1.3), ("cocô", 1.3, 1.7), ("na", 1.7, 1.8),
                    ("porta", 1.8, 2.1), ("dele", 2.1, 2.5), ("Feliz!", 3.0, 3.4)])
    assert tg.find_line_end("Você poderia ter feito cocô na porta deles.", heard) == 7


def test_nothing_is_cut_when_the_recognition_does_not_match_the_line():
    heard = _words([("completely", 0.0, 0.5), ("different", 0.5, 1.0), ("words", 1.0, 1.4)])
    audio = np.ones(SR * 3, dtype=np.float32)
    out, cut = tg.trim_tail(audio, SR, LINE, heard)
    assert cut is None and out is audio


def test_nothing_is_cut_when_too_little_of_the_line_was_heard():
    heard = _words([("diferente", 0.2, 0.8), ("blah", 1.0, 1.3)])
    assert tg.find_line_end(LINE, heard) is None


def test_a_short_leftover_is_kept():
    heard = _words([("De", 0.0, 0.1), ("repente,", 0.1, 0.5), ("um", 0.5, 0.6),
                    ("significado", 0.6, 1.2), ("diferente.", 1.2, 1.9)])
    audio = np.ones(int((1.9 + tg.KEEP_AFTER_S + 0.1) * SR), dtype=np.float32)
    out, cut = tg.trim_tail(audio, SR, LINE, heard)
    assert cut is None and out is audio


def test_inline_tags_in_the_text_are_ignored():
    assert tg.find_line_end("[Brazilian accent] [excited] " + LINE, HEARD) == 4


def test_stereo_and_batched_shapes_cut_along_time():
    audio = np.ones((2, int(2.9 * SR)), dtype=np.float32)
    out, cut = tg.trim_tail(audio, SR, LINE, HEARD)
    assert out.shape == (2, int(cut.cut_at * SR))


def test_guard_line_keeps_the_line_when_the_asr_fails():
    audio = np.ones(SR, dtype=np.float32)

    def boom(_a, _sr):
        raise RuntimeError("asr down")

    out, cut = tg.guard_line(audio, SR, LINE, boom)
    assert out is audio and cut is None


def test_recognised_words_reads_asr_segments():
    result = {"segments": [{"words": [{"word": " Oi", "start": 0.1, "end": 0.3},
                                      {"word": " bad"}]}]}
    assert tg.recognised_words(result) == [{"word": " Oi", "start": 0.1, "end": 0.3}]
