"""Automatic quality score for a finished dub, per line and per video (#3129).

Turns what listening found wrong into numbers, so a change can be judged on
many videos instead of one person's ears on six:

* intelligibility — the dub, transcribed again, against the text it should say
  (character error rate), plus words heard after the line's end (an engine
  running on) and lines heard in the wrong language (English leaking in);
* sync — the dub's speech against the original speaker's speech on the same
  timeline: how much they overlap, speech where the performer is silent
  (talking through a laugh) and silence where the performer speaks;
* voice — similarity of the dubbed line to its speaker's original voice, and
  how consistent a speaker sounds across lines;
* translation — length against the source (padding) and, when a local LLM
  judge is available, whether the meaning, register and joke survived.

Pure functions only: models and audio loading live in scripts/dub_quality.py.
The thresholds below are first estimates; calibrate them against listening
verdicts before trusting small differences.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional, Sequence

import numpy as np

FRAME_S = 0.02
#: Voiced = within this many dB of the track's loud frames (and above the floor).
VOICED_DROP_DB = 30.0
VOICED_FLOOR_DB = -50.0
#: Gaps shorter than this inside speech are not silence.
BRIDGE_S = 0.2

#: Sub-score weights for a line (renormalised over the sub-scores available).
WEIGHTS = {
    "intelligibility": 0.20,
    "language": 0.10,
    "sync": 0.25,
    "voice": 0.15,
    "length": 0.10,
    "meaning": 0.20,
}
GRADES = ((85, "very good"), (70, "good"), (50, "fair"), (0, "poor"))

#: The LLM judge may only report these issues.
JUDGE_ISSUES = ("wrong_meaning", "added_content", "missing_content", "softened",
                "lost_joke", "unnatural", "wrong_register")


# ── Text ────────────────────────────────────────────────────────────────────


def tokens(text: str) -> list[str]:
    text = re.sub(r"\[[^\]]*\]", " ", text or "")  # inline tags are not spoken
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"\w+", text)


def char_error_rate(reference: str, heard: str) -> Optional[float]:
    ref, hyp = " ".join(tokens(reference)), " ".join(tokens(heard))
    if not ref:
        return None
    return _edit_distance(ref, hyp) / len(ref)


def _edit_distance(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def word_alignment(reference: str, heard: str) -> dict:
    """Missing words, extra words, and words heard after the line's last word."""
    ref, hyp = tokens(reference), tokens(heard)
    matcher = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    matched_ref = matched_hyp = 0
    last_hyp = -1
    for block in matcher.get_matching_blocks():
        if block.size:
            matched_ref += block.size
            matched_hyp += block.size
            last_hyp = block.b + block.size - 1
    trailing = hyp[last_hyp + 1:] if last_hyp >= 0 else []
    return {
        "missing": len(ref) - matched_ref,
        "extra": len(hyp) - matched_hyp,
        "after_end": " ".join(trailing),
    }


def length_ratio(source: str, target: str) -> Optional[float]:
    src = len(" ".join(tokens(source)))
    return round(len(" ".join(tokens(target))) / src, 3) if src else None


# ── Audio: voiced masks and sync ────────────────────────────────────────────


def voiced_mask(audio: np.ndarray, sr: int) -> np.ndarray:
    """One bool per FRAME_S frame: speech-level energy, short gaps bridged."""
    frame = max(1, int(FRAME_S * sr))
    n = len(audio) // frame
    if n == 0:
        return np.zeros(0, dtype=bool)
    db = 20 * np.log10(np.sqrt((audio[: n * frame].reshape(n, frame) ** 2).mean(axis=1)) + 1e-9)
    loud = np.percentile(db, 95)
    mask = (db >= loud - VOICED_DROP_DB) & (db >= VOICED_FLOOR_DB)
    bridge = int(BRIDGE_S / FRAME_S)
    idx = np.flatnonzero(mask)
    for a, b in zip(idx, idx[1:]):
        if 1 < b - a <= bridge:
            mask[a:b] = True
    return mask


def sync_metrics(original: np.ndarray, dub: np.ndarray, start: float, end: float,
                 pad: float = 0.3) -> Optional[dict]:
    """Original speaker vs dub on the same timeline around one line.

    ``original`` and ``dub`` are voiced masks (voiced_mask) of the original
    speech and the dub voice track. Returns overlap (IoU), onset offset,
    seconds of dub where the original is silent and the reverse.
    """
    a = max(0, int((start - pad) / FRAME_S))
    b = int((end + pad) / FRAME_S)
    o, d = original[a:b], dub[a:b]
    n = min(len(o), len(d))
    if n == 0:
        return None
    o, d = o[:n], d[:n]
    union = int((o | d).sum())
    if union == 0:
        return None
    first = lambda m: (int(np.argmax(m)) * FRAME_S) if m.any() else None  # noqa: E731
    onset = None
    if o.any() and d.any():
        onset = round(first(d) - first(o), 2)
    return {
        "overlap": round(int((o & d).sum()) / union, 3),
        "onset_offset_s": onset,
        "dub_over_silence_s": round(int((d & ~o).sum()) * FRAME_S, 2),
        "silent_over_speech_s": round(int((o & ~d).sum()) * FRAME_S, 2),
    }


def sync_for_spans(original: np.ndarray, dub: np.ndarray, src: tuple[float, float],
                   dub_span: tuple[float, float], pad: float = 0.3) -> Optional[dict]:
    """sync_metrics for a line whose dub plays at ``dub_span`` on its own timeline.

    When Smart Fit retimes the video, the dub track's timeline differs from the
    original's. Each side is cut around its own span and the dub's mask is
    stretched to the original's length, so the comparison is line-relative.
    """
    a0, a1 = max(0, int((src[0] - pad) / FRAME_S)), int((src[1] + pad) / FRAME_S)
    b0, b1 = max(0, int((dub_span[0] - pad) / FRAME_S)), int((dub_span[1] + pad) / FRAME_S)
    o, d = original[a0:a1], dub[b0:b1]
    if not len(o) or not len(d):
        return None
    if len(d) != len(o):
        d = d[np.minimum((np.arange(len(o)) * len(d) / len(o)).astype(int), len(d) - 1)]
    return sync_metrics(o, d, pad, pad + (src[1] - src[0]), pad=pad)


def cosine(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
    if a is None or b is None:
        return None
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return round(float(np.dot(a, b) / (na * nb)), 3) if na and nb else None


# ── Scores ──────────────────────────────────────────────────────────────────


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


@dataclass
class LineQuality:
    id: str
    speaker: str
    start: float
    end: float
    source: str
    target: str
    heard: str = ""
    cer: Optional[float] = None
    missing: int = 0
    extra: int = 0
    after_end: str = ""
    heard_language: Optional[str] = None
    language_prob: Optional[float] = None
    sync: Optional[dict] = None
    voice_similarity: Optional[float] = None
    length_ratio: Optional[float] = None
    meaning: Optional[int] = None
    judge_issues: list = field(default_factory=list)
    audio_rate: Optional[float] = None
    subscores: dict = field(default_factory=dict)
    score: Optional[float] = None
    issues: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def score_line(line: LineQuality, target_language: str) -> LineQuality:
    """Fill ``subscores``, ``score`` (0-100) and readable ``issues``."""
    sub: dict[str, float] = {}
    issues: list[str] = []
    if line.cer is not None:
        intel = _clamp(1 - line.cer / 0.3)
        if line.after_end:
            intel *= 0.7
            issues.append(f"words after the line's end: {line.after_end!r}")
        if line.cer >= 0.25:
            issues.append(f"heard differently (CER {line.cer:.2f}): {line.heard!r}")
        sub["intelligibility"] = intel
    if line.heard_language:
        same = line.heard_language.split("-")[0] == target_language.split("-")[0]
        sub["language"] = 1.0 if same or (line.language_prob or 0) < 0.5 else 0.0
        if not sub["language"]:
            issues.append(f"heard as {line.heard_language} ({line.language_prob:.2f})")
    if line.sync:
        s = _clamp((line.sync["overlap"] - 0.3) / 0.5)
        over = line.sync["dub_over_silence_s"]
        if over > 0.5:
            s *= _clamp(1 - (over - 0.5) / 2)
            issues.append(f"dub speaks {over:.1f}s while the original is silent")
        if line.sync["silent_over_speech_s"] > 0.8:
            issues.append(f"dub silent {line.sync['silent_over_speech_s']:.1f}s while the original speaks")
        sub["sync"] = s
    if line.voice_similarity is not None:
        sub["voice"] = _clamp((line.voice_similarity - 0.3) / 0.4)
        if line.voice_similarity < 0.4:
            issues.append(f"voice unlike the speaker ({line.voice_similarity:.2f})")
    if line.length_ratio is not None:
        r = line.length_ratio
        sub["length"] = 1.0 if r <= 1.35 else _clamp(1 - (r - 1.35) / 0.65)
        if r > 1.5:
            issues.append(f"translation {r:.1f}x the source length")
    if line.meaning is not None:
        sub["meaning"] = _clamp((line.meaning - 1) / 4)
        issues += [f"translation: {i.replace('_', ' ')}" for i in line.judge_issues]
    if line.audio_rate and line.audio_rate >= 1.25:
        issues.append(f"sped up {line.audio_rate:.2f}x to fit")
    line.subscores = {k: round(v, 3) for k, v in sub.items()}
    if sub:
        total = sum(WEIGHTS[k] for k in sub)
        line.score = round(100 * sum(WEIGHTS[k] * v for k, v in sub.items()) / total, 1)
    line.issues = issues
    return line


def grade(score: Optional[float]) -> str:
    if score is None:
        return "unscored"
    return next(label for floor, label in GRADES if score >= floor)


def speaker_consistency(embeddings: dict[str, Sequence[np.ndarray]]) -> dict[str, Optional[float]]:
    """Mean pairwise similarity of each speaker's dubbed lines (voice switching shows low)."""
    out: dict[str, Optional[float]] = {}
    for speaker, embs in embeddings.items():
        sims = [cosine(a, b) for i, a in enumerate(embs) for b in embs[i + 1:]]
        sims = [s for s in sims if s is not None]
        out[speaker] = round(float(np.mean(sims)), 3) if sims else None
    return out


def score_video(lines: Iterable[LineQuality], *, consistency: Optional[dict] = None,
                naturalness: Optional[float] = None) -> dict:
    """Duration-weighted video score plus each sub-score's mean."""
    scored = [ln for ln in lines if ln.score is not None]
    if not scored:
        return {"score": None, "grade": grade(None), "lines": 0}
    w = np.array([max(ln.end - ln.start, 0.1) for ln in scored])
    score = round(float(np.average([ln.score for ln in scored], weights=w)), 1)
    means = {}
    for key in WEIGHTS:
        vals = [(ln.subscores[key], wi) for ln, wi in zip(scored, w) if key in ln.subscores]
        if vals:
            means[key] = round(100 * float(np.average([v for v, _ in vals], weights=[x for _, x in vals])), 1)
    return {
        "score": score,
        "grade": grade(score),
        "lines": len(scored),
        "subscores": means,
        "speaker_consistency": consistency or {},
        "naturalness_mos": naturalness,
        "worst_lines": [
            {"id": ln.id, "start": ln.start, "score": ln.score, "target": ln.target, "issues": ln.issues}
            for ln in sorted(scored, key=lambda x: x.score)[:5]
        ],
    }


def parse_judge(reply: str) -> tuple[Optional[int], list[str]]:
    """``(meaning 1-5, issues)`` from the judge's JSON reply; tolerant of chatter."""
    import json

    match = re.search(r"\{.*\}", reply or "", re.DOTALL)
    if not match:
        return None, []
    try:
        data = json.loads(match.group(0))
    except ValueError:
        return None, []
    meaning = data.get("meaning")
    if not isinstance(meaning, (int, float)) or not 1 <= meaning <= 5:
        meaning = None
    issues = [i for i in data.get("issues") or [] if i in JUDGE_ISSUES]
    return (int(round(meaning)) if meaning is not None else None), issues


JUDGE_PROMPT = """You review one line of a dub. Source ({src_lang}) and its translation ({tgt_lang}), \
with the lines around it for context. Judge only the line marked >>>.

{context}

Reply with JSON only: {{"meaning": 1-5, "issues": [...]}}
meaning: 5 = same meaning, tone and joke; 3 = gist kept, detail lost; 1 = wrong or invented.
issues, any of: wrong_meaning, added_content, missing_content, softened (profanity or insult made milder), \
lost_joke, unnatural (not how a native speaker talks), wrong_register."""


def judge_context(rows: Sequence[dict], index: int, window: int = 2) -> str:
    """The judged line and its neighbours as ``source => translation`` pairs."""
    out = []
    for i in range(max(0, index - window), min(len(rows), index + window + 1)):
        mark = ">>> " if i == index else "    "
        out.append(f"{mark}{rows[i]['source']} => {rows[i]['target']}")
    return "\n".join(out)
