"""Detect how each source line was performed, as dub directions.

Three local signals per line, read from the speech-only stem:

* emotion   — emotion2vec+ (angry/happy/sad/surprised/fearful…)
* nonverbal — the speaker's own laughter or sigh (AudioSet AST)
* prosody   — loudness/pace/pitch against the speaker's norm (prosody_mirror:
              energetic, urgent, calm, whispered, announcing, quick, slow)

They merge into one director-taxonomy direction per line ("happy, energetic,
laughing"), which engines voice their own way — Fish Audio Drama 3 as inline
tags. The emotion/nonverbal models run in an isolated virtualenv through
``scripts/delivery_analyzer.py`` (``OMNIVOICE_DELIVERY_ANALYZER_PYTHON``);
without it, prosody alone is returned and ``acoustic`` says why.
"""
from __future__ import annotations

import json
import os
import subprocess  # nosec B404 — fixed argv: the configured interpreter + bundled script
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Optional, Sequence

PYTHON_ENV = "OMNIVOICE_DELIVERY_ANALYZER_PYTHON"
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "delivery_analyzer.py"
TIMEOUT_S = 1800.0

#: emotion2vec label → director emotion. Others (neutral, other, unknown,
#: disgusted) carry no direction.
EMOTION_MAP = {"angry": "angry", "happy": "happy", "sad": "sad",
               "surprised": "surprised", "fearful": "fearful"}
#: Minimum confidence before an emotion becomes a direction. emotion2vec's
#: utterance scores are a softmax over 9 classes; below this the line is
#: treated as neutral rather than over-acted.
EMOTION_MIN = 0.6
#: AudioSet sigmoid probability for the speaker's own laughter / sigh.
NONVERBAL_MIN = {"laughing": 0.3, "sighing": 0.3}
#: Prosody dimensions kept from prosody_mirror (it never infers emotion).
PROSODY_DIMS = ("energy", "pace", "intimacy")
#: Intensity from confidence + how far the line departs from the speaker's
#: norm (prosody z-scores): a confident emotion played loud is "strong", an
#: unsure one at normal level is "light"; everything else stays medium.
STRONG_SCORE, LIGHT_SCORE = 0.85, 0.75
STRONG_AROUSAL, LIGHT_AROUSAL = 1.0, 0.5
#: Emotions whose *intent* is ambiguous from audio alone (performed vs sincere).
INTENT_EMOTIONS = {"angry", "sad", "fearful", "surprised"}


def _arousal(z: Mapping[str, float]) -> float:
    """How animated the line is versus the speaker's norm (loudness/pitch movement)."""
    keys = ("loudness_db", "pitch_spread_st", "rate_hz")
    values = [float(z[k]) for k in keys if k in z]
    return max(values) if values else 0.0


def intensity_of(score: float, z: Mapping[str, float]) -> str | None:
    """'strong', 'light' or None (medium) for a detected emotion."""
    arousal = _arousal(z)
    if score >= STRONG_SCORE and arousal >= STRONG_AROUSAL:
        return "strong"
    if score < LIGHT_SCORE and arousal < LIGHT_AROUSAL:
        return "light"
    return None


@dataclass
class DeliveryResult:
    id: str
    direction: str = ""
    tokens: dict[str, list[str]] = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"id": self.id, "direction": self.direction, "tokens": self.tokens,
                "evidence": self.evidence}


def merge_line(line_id: str, prosody: Optional[Mapping], acoustic: Optional[Mapping]) -> DeliveryResult:
    """One line's direction from its prosody and acoustic evidence (pure)."""
    from services.director import Direction

    tokens: dict[str, list[str]] = {}
    evidence: dict = {}
    if prosody:
        evidence["prosody"] = {"z": prosody.get("z", {}), "measured": prosody.get("measured", False)}
        for dim in PROSODY_DIMS:
            values = (prosody.get("tokens") or {}).get(dim) or []
            if values:
                tokens[dim] = list(values)
    if acoustic and not acoustic.get("skipped"):
        label = str(acoustic.get("emotion") or "").lower()
        score = float(acoustic.get("emotion_score") or 0.0)
        evidence["emotion"] = {"label": label, "score": round(score, 3)}
        if label in EMOTION_MAP and score >= EMOTION_MIN:
            tokens["emotion"] = [EMOTION_MAP[label]]
            level = intensity_of(score, (prosody or {}).get("z") or {})
            if level:
                tokens["intensity"] = [level]
            evidence["intensity"] = level or "medium"
        nonverbal = acoustic.get("nonverbal") or {}
        evidence["nonverbal"] = nonverbal
        heard = [name for name, floor in NONVERBAL_MIN.items() if float(nonverbal.get(name, 0.0)) >= floor]
        if heard:
            tokens["nonverbal"] = heard
    # A whisper is not shouted and a sad line is not "energetic": prosody
    # cues that contradict the voice's emotion are dropped, emotion wins.
    if "sad" in tokens.get("emotion", []) and set(tokens.get("energy", [])) & {"energetic", "urgent", "frantic"}:
        tokens.pop("energy")
    direction = Direction(tokens=tokens).instruct_prompt()
    return DeliveryResult(id=line_id, direction=direction, tokens=tokens, evidence=evidence)


_INTENT_PROMPT = """\
You are a dubbing director. You get the full transcript of a recording and a
list of lines whose voice was detected as carrying an emotion. Decide, from the
context, the INTENT behind each listed line:

  sincere   - the speaker really feels it
  playful   - performed/joking emotion (e.g. mock anger in a comedy bit)
  teasing   - needling or provoking someone, good-naturedly
  sarcastic - says the opposite of what they mean

Comedy, stand-up, banter and crowd work are mostly playful, teasing or
sarcastic; use sincere only when the context is clearly serious.
Reply ONLY with JSON: {"<id>": "<intent>", ...} for every listed id."""


def refine_intent(lines: list[dict], texts: Mapping[str, str], llm=None) -> dict[str, str]:
    """Ask the configured (local) LLM whether ambiguous emotions are sincere or
    performed. Returns {line_id: intent}; empty when no LLM is available."""
    targets = [r for r in lines if set(r["tokens"].get("emotion", [])) & INTENT_EMOTIONS]
    if not targets:
        return {}
    if llm is None:
        from services.llm_backend import OffBackend, get_active_llm_backend

        llm = get_active_llm_backend()
        if isinstance(llm, OffBackend):
            return {}
    transcript = "\n".join(f"[{i}] {texts.get(i, '')}" for i in texts)
    listed = "\n".join(f"{r['id']}: emotion={r['tokens']['emotion'][0]} :: {texts.get(r['id'], '')}"
                       for r in targets)
    try:
        raw = llm.chat(system=_INTENT_PROMPT,
                       user=f"Transcript:\n{transcript[:12000]}\n\nLines to judge:\n{listed}")
        raw = raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
        parsed = json.loads(raw)
    except Exception:  # noqa: BLE001 — intent is an enhancement; keep the acoustic direction
        return {}
    allowed = {"sincere", "playful", "teasing", "sarcastic"}
    ids = {r["id"] for r in targets}
    return {str(k): str(v).lower() for k, v in (parsed or {}).items()
            if str(k) in ids and str(v).lower() in allowed}


def apply_intent(lines: list[dict], intents: Mapping[str, str]) -> None:
    """Fold LLM intents into the line directions (in place)."""
    from services.director import Direction

    for row in lines:
        intent = intents.get(row["id"])
        if not intent:
            continue
        row["tokens"]["intent"] = [intent]
        row["evidence"]["intent"] = intent
        row["direction"] = Direction(tokens=row["tokens"]).instruct_prompt()


def run_analyzer(audio_path: str, spans: Sequence) -> dict:
    """Run the isolated emotion/nonverbal analyzer; raises RuntimeError."""
    python = os.environ.get(PYTHON_ENV, "").strip()
    if not python or not os.path.isfile(python):
        raise RuntimeError(f"{PYTHON_ENV} is not set to the delivery-analysis interpreter")
    with tempfile.TemporaryDirectory(prefix="delivery-") as tmp:
        seg_file = Path(tmp) / "segments.json"
        out_file = Path(tmp) / "result.json"
        seg_file.write_text(json.dumps([{"id": s.id, "start": s.start, "end": s.end} for s in spans]),
                            encoding="utf-8")
        proc = subprocess.run(  # nosec B603 — fixed interpreter + bundled script, no shell
            [python, str(SCRIPT), "--audio", audio_path, "--segments", str(seg_file), "--out", str(out_file)],
            capture_output=True, text=True, timeout=TIMEOUT_S, check=False,
        )
        if proc.returncode != 0 or not out_file.exists():
            tail = (proc.stderr or proc.stdout or "")[-800:]
            raise RuntimeError(f"delivery analyzer exited with code {proc.returncode}: {tail}")
        return json.loads(out_file.read_text(encoding="utf-8"))


def detect(audio_path: str, spans: Sequence, texts: Optional[Mapping[str, str]] = None) -> dict:
    """Directions for every span: prosody always, emotion/nonverbal when
    available, and the LLM's intent (sincere/playful/…) when ``texts`` are given."""
    from services.prosody_mirror import mirror_file

    prosody = {r.id: r.to_dict() for r in mirror_file(audio_path, spans)}
    acoustic: dict[str, dict] = {}
    status = {"available": False}
    try:
        result = run_analyzer(audio_path, spans)
        acoustic = {row["id"]: row for row in result.get("lines", [])}
        status = {"available": True, "emotion_model": result.get("emotion_model"),
                  "nonverbal_model": result.get("nonverbal_model"), "device": result.get("device")}
    except (RuntimeError, OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        status = {"available": False, "reason": str(exc)[:300]}
    lines = [merge_line(s.id, prosody.get(s.id), acoustic.get(s.id)).to_dict() for s in spans]
    intent_status = {"available": False}
    if texts:
        intents = refine_intent(lines, texts)
        apply_intent(lines, intents)
        intent_status = {"available": True, "judged": len(intents)}
    return {"acoustic": status, "intent": intent_status, "segments": lines}
