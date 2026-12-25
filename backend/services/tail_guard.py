"""Cut what a cloning engine says after the line's last word (#3129).

Zero-shot cloners sometimes keep talking after the requested text: a fraction
of a syllable, a breath shaped like the reference speaker, a stray word. On a
Fish Audio Drama 3 dub of an English stand-up short, 7 of 8 Portuguese lines
carried 0.3-0.9 s of voiced audio after their last word, heard as "the end of
an English word leaking" where each line stopped. Level gates cannot catch it
(it is as loud as speech), so the line is checked by content: the generated
audio is transcribed with word times, the last words of the requested text are
found in it, and everything after them goes. When the recognition does not
match the text well enough to be sure where the line ends, nothing is cut.
"""
from __future__ import annotations

import difflib
import logging
import re
import unicodedata
from dataclasses import dataclass
from typing import Callable, Optional, Sequence

import numpy as np

logger = logging.getLogger("omnivoice.tail_guard")

#: Kept after the last word's recognised end (ASR word ends run early).
KEEP_AFTER_S = 0.18
#: Shorter leftovers are breath or decay, not worth a cut.
MIN_TAIL_S = 0.15
FADE_S = 0.04
#: How close a recognised word must be to one of the line's last words.
MATCH_RATIO = 0.75
#: Share of the line's words that must be recognised before the cut point.
MIN_COVERAGE = 0.6


@dataclass
class TailCut:
    cut_at: float          # seconds; audio after this was removed
    removed_s: float
    removed_words: str     # what the ASR heard in the removed part


def _norm(word: str) -> str:
    word = unicodedata.normalize("NFKD", word.lower())
    word = "".join(c for c in word if not unicodedata.combining(c))
    return re.sub(r"[^\w]", "", word)


def _tokens(text: str) -> list[str]:
    return [t for t in (_norm(w) for w in re.sub(r"\[[^\]]*\]", " ", text or "").split()) if t]


def _similar(a: str, b: str) -> bool:
    return a == b or difflib.SequenceMatcher(None, a, b).ratio() >= MATCH_RATIO


def find_line_end(target_text: str, words: Sequence[dict]) -> Optional[int]:
    """Index of the recognised word that ends the requested line, or None.

    ``words`` are ``{"word"|"text", "start", "end"}`` in order. The match is
    the LAST recognised word similar to one of the line's final two words,
    provided enough of the line was recognised up to it.
    """
    target = _tokens(target_text)
    heard = [_norm(str(w.get("word", w.get("text", "")))) for w in words]
    if not target or not any(heard):
        return None
    finals = target[-2:]
    for j in range(len(heard) - 1, -1, -1):
        if heard[j] and any(_similar(heard[j], f) for f in finals):
            matcher = difflib.SequenceMatcher(None, target, [h for h in heard[: j + 1] if h])
            covered = sum(b.size for b in matcher.get_matching_blocks())
            if covered / len(target) >= MIN_COVERAGE:
                return j
            return None
    return None


def trim_tail(audio: np.ndarray, sr: int, target_text: str, words: Sequence[dict]
              ) -> tuple[np.ndarray, Optional[TailCut]]:
    """``audio`` (last axis = time) without what follows the line's last word."""
    j = find_line_end(target_text, words)
    if j is None:
        return audio, None
    total = audio.shape[-1] / sr
    cut_at = float(words[j]["end"]) + KEEP_AFTER_S
    if total - cut_at < MIN_TAIL_S:
        return audio, None
    n = int(cut_at * sr)
    out = audio[..., :n].copy()
    fade = min(int(FADE_S * sr), n)
    if fade:
        out[..., n - fade:] *= np.linspace(1.0, 0.0, fade, dtype=out.dtype)
    removed = " ".join(str(w.get("word", w.get("text", ""))).strip() for w in words[j + 1:])
    return out, TailCut(cut_at=round(cut_at, 3), removed_s=round(total - cut_at, 3), removed_words=removed)


def recognised_words(result: dict) -> list[dict]:
    """Word dicts from an ASR result (``segments[].words``)."""
    out: list[dict] = []
    for seg in (result or {}).get("segments") or []:
        for w in seg.get("words") or []:
            try:
                out.append({"word": str(w.get("word", w.get("text", ""))),
                            "start": float(w["start"]), "end": float(w["end"])})
            except (KeyError, TypeError, ValueError):
                continue
    return out


def guard_line(audio: np.ndarray, sr: int, target_text: str,
               transcribe: Callable[[np.ndarray, int], dict]) -> tuple[np.ndarray, Optional[TailCut]]:
    """Transcribe one generated line and trim it; any failure keeps the line."""
    try:
        words = recognised_words(transcribe(audio, sr))
    except Exception as exc:  # noqa: BLE001 — a check must never fail a render
        logger.warning("tail guard skipped: %s", type(exc).__name__)
        return audio, None
    return trim_tail(audio, sr, target_text, words)
