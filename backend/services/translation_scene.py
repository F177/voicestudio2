"""Scene context for line-by-line LLM translation (#3129, "option A").

The LLM translator used to get one line and nothing else: not the line before
or after, not who says it, not how long it may take. Fragments like "here
against this we don't know it could" were guessed at ("Aqui não sabemos se
podemos"), and a punchline lost its setup when the setup was the previous
line.

Each line's SYSTEM prompt now carries a short window of the scene around it,
the speaker, and a length budget; the USER message is still the single line.
Keeping the window out of the user turn matters on small local models: they
translate whatever the user turn holds, so the output stays one line and the
existing script/format checks keep working. The window is the original text
(lines translate in parallel, so neighbours' translations do not exist yet).

``OMNIVOICE_TRANSLATE_CONTEXT_LINES`` sets the lines before (after is one
fewer, at least 1); ``0`` turns the window off.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Optional

DEFAULT_BEFORE = 3
#: Output longer than this many times the source (and +60 chars) means the
#: model translated the context too: retry the line without it.
RUNAWAY_RATIO = 2.2


@dataclass
class LineWindow:
    speaker: Optional[str]
    before: list[tuple[Optional[str], str]] = field(default_factory=list)
    after: list[tuple[Optional[str], str]] = field(default_factory=list)


def window_sizes() -> tuple[int, int]:
    raw = os.environ.get("OMNIVOICE_TRANSLATE_CONTEXT_LINES", "").strip()
    try:
        before = max(0, min(10, int(raw))) if raw else DEFAULT_BEFORE
    except ValueError:
        before = DEFAULT_BEFORE
    return before, (max(1, before - 1) if before else 0)


def scene_windows(
    request_rows: Iterable[Mapping], job_rows: Optional[Iterable[Mapping]] = None,
    *, before: Optional[int] = None, after: Optional[int] = None,
) -> dict[str, LineWindow]:
    """``{line id: LineWindow}`` for every requested line.

    The scene is the job's full transcript when available (a request may hold
    only the lines being re-translated), with the request's text winning for
    its lines (the editor may have changed them); otherwise the request's own
    lines. Rows are ordered by start time when every row has one.
    """
    if before is None or after is None:
        b, a = window_sizes()
        before = b if before is None else before
        after = a if after is None else after
    requested = [dict(r) for r in request_rows]
    if not before and not after:
        return {}
    by_id = {str(r.get("id")): r for r in requested}
    scene = [dict(r) for r in (job_rows or [])]
    if scene:
        for row in scene:
            mine = by_id.get(str(row.get("id")))
            if mine is not None:
                row["text"] = mine.get("text") or row.get("text_original") or row.get("text")
                if mine.get("speaker"):
                    row["speaker"] = mine["speaker"]
            else:
                row["text"] = row.get("text_original") or row.get("text")
        known = {str(r.get("id")) for r in scene}
        scene += [r for r in requested if str(r.get("id")) not in known]
    else:
        scene = requested
    if all(isinstance(r.get("start"), (int, float)) for r in scene):
        scene.sort(key=lambda r: float(r["start"]))

    def speaker(row: Mapping) -> Optional[str]:
        value = row.get("speaker") or row.get("speaker_id")
        return str(value) if value else None

    def text(row: Mapping) -> str:
        return " ".join(str(row.get("text") or "").split())

    out: dict[str, LineWindow] = {}
    for i, row in enumerate(scene):
        rid = str(row.get("id"))
        if rid not in by_id:
            continue
        prev_rows = [r for r in scene[max(0, i - before):i] if text(r)]
        next_rows = [r for r in scene[i + 1:i + 1 + after] if text(r)]
        out[rid] = LineWindow(
            speaker=speaker(by_id[rid]) or speaker(row),
            before=[(speaker(r), text(r)) for r in prev_rows],
            after=[(speaker(r), text(r)) for r in next_rows],
        )
    return out


def line_context_clause(window: Optional[LineWindow], *, source_text: str,
                        slot_seconds: Optional[float] = None) -> str:
    """The system-prompt clause for one line; empty without a window."""
    if window is None or not (window.before or window.after):
        return ""

    def fmt(rows):
        return "\n".join(f"[{spk or 'Speaker'}] {t}" for spk, t in rows)

    parts = ["Scene around the line, in the original language. Context only: "
             "never translate it or copy anything from it into your answer."]
    if window.before:
        parts.append("Before:\n" + fmt(window.before))
    if window.after:
        parts.append("After:\n" + fmt(window.after))
    who = f" It is spoken by {window.speaker}." if window.speaker else ""
    budget = ""
    if slot_seconds and slot_seconds > 0:
        budget = (f" It must fit about {slot_seconds:.1f} s of speech: keep it about as "
                  f"short as the original ({len(source_text.strip())} characters).")
    parts.append("The user's message is the line to translate." + who + budget
                 + " Use the scene only to understand fragments, references and jokes; "
                 "translate only that line. Never bring names, people, facts or words "
                 "from the scene into the translation unless the line itself says them, "
                 "and keep every detail the line does say.")
    return "\n\n".join(parts)


def runaway(output: str, source: str) -> bool:
    """True when the output is far longer than the line: the model pulled in context."""
    out_len, src_len = len((output or "").strip()), len((source or "").strip())
    return out_len > max(RUNAWAY_RATIO * src_len, src_len + 60)
