"""Keep off-mic replies in their original voice instead of dubbing them.

Crowd work: the comedian asks "Who you here with?" and someone in the audience
answers "I'm his cousin." The reply is in the separated vocals and Whisper
transcribes it, but it is too short and quiet for diarization to give it a turn
of its own, so it lands inside the comedian's line and the dub has the
comedian say it.

Its level gives it away. On the 2-chairs short the comedian's sentences sit at
-11.7 to -16.9 dBFS on the vocals stem and the replies at -21 to -39 dBFS;
speaker embeddings could not tell them apart (sentences under ~1.5 s). So a
short sentence well below its speaker's usual level is treated as someone
else, off-mic:

* its words leave the dubbed line, which is split around it so the dub never
  plays over the reply, and
* that stretch of the original vocals is copied into the background bed every
  mix and export already uses, so the reply stays audible in its own voice.

The untouched bed is kept (``no_vocals_base_path``), so transcribing again
rebuilds from it instead of stacking replies.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from services.segmentation import _SENTENCE_END, _join_text

logger = logging.getLogger("omnivoice.offmic")

#: A sentence this far below its speaker's median sentence level is off-mic.
#: The comedian's quietest sentence was 2.4 dB under his median; the
#: loudest reply ("Yeah.") 6.6 dB.
OFFMIC_DB = 6.0
#: Replies are short; a long quiet passage is the speaker dropping their voice.
OFFMIC_MAX_S = 3.0
#: Too few sentences give no reliable "usual level" for the speaker.
MIN_SENTENCES = 4
#: Speech level = mean of the loudest third of 50 ms frames, so pauses inside
#: a sentence do not pull it down.
_FRAME_S = 0.05
#: Margins and fade for the stretch copied into the bed.
_PAD_BEFORE_S = 0.06
_PAD_AFTER_S = 0.15
_FADE_S = 0.03

BED_FILENAME = "no_vocals_offmic.wav"


@dataclass
class OffMicSentence:
    segment_id: str
    first: int  # index of its first word in the segment
    last: int   # index of its last word (inclusive)
    start: float
    end: float
    text: str
    level_db: float
    speaker_db: float


def _word_text(word: dict) -> str:
    return str(word.get("text", word.get("word", "")) or "").strip()


def _timed_words(segment: dict) -> list[dict]:
    words = segment.get("words")
    if not isinstance(words, list):
        return []
    out = []
    for w in words:
        if not isinstance(w, dict):
            return []
        try:
            float(w["start"]), float(w["end"])
        except (KeyError, TypeError, ValueError):
            return []
        out.append(w)
    return out


def _sentences(words: Sequence[dict]) -> list[tuple[int, int]]:
    """``(first, last)`` word index spans, split after sentence-end words."""
    spans, first = [], 0
    for i, w in enumerate(words):
        if _SENTENCE_END.search(_word_text(w) + " "):
            spans.append((first, i))
            first = i + 1
    if first < len(words):
        spans.append((first, len(words) - 1))
    return spans


def speech_level_db(audio: np.ndarray, sr: int, start: float, end: float) -> float:
    a, b = max(0, int(start * sr)), max(0, int(end * sr))
    x = audio[a:b]
    frame = max(1, int(_FRAME_S * sr))
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    frames = x[: len(x) // frame * frame].reshape(-1, frame)
    levels = np.sort(20 * np.log10(np.sqrt((frames ** 2).mean(axis=1)) + 1e-9))[::-1]
    return float(levels[: max(1, len(levels) // 3)].mean())


def find_offmic_sentences(segments: Sequence[dict], audio: np.ndarray, sr: int) -> list[OffMicSentence]:
    """Short sentences at least ``OFFMIC_DB`` below their speaker's median.

    ``audio`` is the mono vocals stem the transcript was made from.
    """
    rows: list[tuple[str, dict, int, int, float, float, float]] = []
    for seg in segments:
        words = _timed_words(seg)
        for first, last in _sentences(words):
            start, end = float(words[first]["start"]), float(words[last]["end"])
            if end <= start:
                continue
            level = speech_level_db(audio, sr, start, end)
            rows.append((str(seg.get("speaker_id") or "Speaker 1"), seg, first, last, start, end, level))
    found: list[OffMicSentence] = []
    for speaker in {r[0] for r in rows}:
        mine = [r for r in rows if r[0] == speaker]
        if len(mine) < MIN_SENTENCES:
            continue
        usual = float(np.median([r[6] for r in mine]))
        for _spk, seg, first, last, start, end, level in mine:
            if usual - level >= OFFMIC_DB and end - start <= OFFMIC_MAX_S:
                words = _timed_words(seg)
                found.append(OffMicSentence(
                    segment_id=str(seg.get("id")), first=first, last=last, start=start, end=end,
                    text=_join_text(_word_text(w) for w in words[first:last + 1]),
                    level_db=round(level, 1), speaker_db=round(usual, 1),
                ))
    return sorted(found, key=lambda s: s.start)


def strip_offmic(segments: Sequence[dict], found: Sequence[OffMicSentence]) -> list[dict]:
    """Remove the off-mic sentences, splitting a line around each one.

    The first piece of a line keeps its id and start; the last keeps its end.
    A line that was only off-mic speech disappears.
    """
    by_segment: dict[str, list[OffMicSentence]] = {}
    for s in found:
        by_segment.setdefault(s.segment_id, []).append(s)
    out: list[dict] = []
    for seg in segments:
        drop = by_segment.get(str(seg.get("id")))
        if not drop:
            out.append(seg)
            continue
        words = _timed_words(seg)
        removed = {i for s in drop for i in range(s.first, s.last + 1)}
        runs: list[list[int]] = []
        for i in range(len(words)):
            if i in removed:
                if runs and runs[-1]:
                    runs.append([])
                continue
            if not runs:
                runs.append([])
            runs[-1].append(i)
        runs = [r for r in runs if r]
        for n, run in enumerate(runs):
            piece_words = [words[i] for i in run]
            text = _join_text(_word_text(w) for w in piece_words)
            piece = dict(seg)
            piece["words"] = piece_words
            piece["text"] = text
            if "text_original" in seg:
                piece["text_original"] = text
            piece["start"] = float(seg["start"]) if run[0] == 0 else float(piece_words[0]["start"])
            piece["end"] = float(seg["end"]) if run[-1] == len(words) - 1 else float(piece_words[-1]["end"])
            if n:
                piece["id"] = f"{seg.get('id')}-o{n}"
            out.append(piece)
    return out


def bed_with_offmic(base_bed: str, vocals: str, spans: Sequence[tuple[float, float]], out_path: str) -> str:
    """Write ``base_bed`` plus the original vocals over ``spans`` (faded)."""
    import soundfile as sf

    bed, sr = sf.read(base_bed, dtype="float32", always_2d=True)
    voc, vsr = sf.read(vocals, dtype="float32", always_2d=True)
    if vsr != sr:
        import torch
        import torchaudio

        voc = torchaudio.functional.resample(torch.from_numpy(voc.T.copy()), vsr, sr).numpy().T
    if voc.shape[1] != bed.shape[1]:
        voc = np.repeat(voc.mean(axis=1, keepdims=True), bed.shape[1], axis=1)
    n = min(len(bed), len(voc))
    gain = np.zeros(n, dtype=np.float32)
    fade = max(1, int(_FADE_S * sr))
    for start, end in spans:
        a = max(0, int((start - _PAD_BEFORE_S) * sr))
        b = min(n, int((end + _PAD_AFTER_S) * sr))
        if b <= a:
            continue
        window = np.ones(b - a, dtype=np.float32)
        k = min(fade, (b - a) // 2)
        if k:
            ramp = np.linspace(0.0, 1.0, k, dtype=np.float32)
            window[:k] = ramp
            window[-k:] = ramp[::-1]
        gain[a:b] = np.maximum(gain[a:b], window)
    mixed = bed.copy()
    mixed[:n] += voc[:n] * gain[:, None]
    np.clip(mixed, -1.0, 1.0, out=mixed)
    subtype = sf.info(base_bed).subtype
    tmp = out_path + ".tmp.wav"
    sf.write(tmp, mixed, sr, subtype=subtype)
    os.replace(tmp, out_path)
    return out_path


def keep_offmic_replies(
    segments: list[dict], *, vocals_path: Optional[str], base_bed: Optional[str], job_dir: Optional[str],
) -> tuple[list[dict], dict, list[OffMicSentence]]:
    """``(segments, job_updates, found)``; a no-op without a separated bed.

    ``job_updates`` always resets ``no_vocals_path`` to a bed built for THIS
    transcript (or the untouched one), so a re-transcription never inherits
    replies cut for the previous one.
    """
    if not (vocals_path and base_bed and job_dir
            and os.path.isfile(vocals_path) and os.path.isfile(base_bed)):
        return segments, {}, []
    import soundfile as sf

    audio, sr = sf.read(vocals_path, dtype="float32", always_2d=True)
    found = find_offmic_sentences(segments, audio.mean(axis=1), sr)
    updates: dict = {"no_vocals_base_path": base_bed, "no_vocals_path": base_bed, "offmic_replies": []}
    if not found:
        return segments, updates, []
    bed = bed_with_offmic(base_bed, vocals_path, [(s.start, s.end) for s in found],
                          os.path.join(job_dir, BED_FILENAME))
    updates["no_vocals_path"] = bed
    updates["offmic_replies"] = [
        {"start": s.start, "end": s.end, "text": s.text, "level_db": s.level_db, "speaker_db": s.speaker_db}
        for s in found
    ]
    logger.info("kept %d off-mic replies in the original voice: %s",
                len(found), "; ".join(s.text for s in found))
    return strip_offmic(segments, found), updates, found
