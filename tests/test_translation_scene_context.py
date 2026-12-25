"""Scene context for line-by-line LLM translation (#3129, option A).

Each line's system prompt carries its neighbours, speaker and time budget; the
user turn stays the single line, and a reply that translated the scene too is
retried without it.
"""
from __future__ import annotations

import pytest

from services import translation_scene as ts
from test_dub_translation_quality import (  # noqa: E402 — shared fakes
    _ScriptedLLMClient,
    _is_direct_call,
    _req,
    _wire_skill_client,
)

# The 2-chairs tail: fragments that were translated blind.
ROWS = [
    {"id": "a", "text": "shut up he's at a comedy show he", "speaker": "Speaker 2", "start": 33.7},
    {"id": "b", "text": "know what he came", "speaker": "Speaker 2", "start": 37.2},
    {"id": "c", "text": "for all right that's not sure", "speaker": "Speaker 2", "start": 39.0},
    {"id": "d", "text": "he can totally be here against this", "speaker": "Speaker 2", "start": 41.5},
]


def test_each_line_gets_its_neighbours_in_order():
    w = ts.scene_windows(ROWS, before=2, after=1)
    assert w["a"].before == [] and w["a"].after == [("Speaker 2", "know what he came")]
    assert [t for _s, t in w["c"].before] == ["shut up he's at a comedy show he", "know what he came"]
    assert [t for _s, t in w["c"].after] == ["he can totally be here against this"]
    assert w["d"].after == [] and w["d"].speaker == "Speaker 2"


def test_scene_comes_from_the_job_when_only_some_lines_are_requested():
    job = [{"id": r["id"], "text": "dubbed already", "text_original": r["text"],
            "speaker_id": r["speaker"], "start": r["start"]} for r in ROWS]
    requested = [{"id": "c", "text": "for all right, that's not sure", "start": 39.0}]
    w = ts.scene_windows(requested, job, before=2, after=1)
    assert list(w) == ["c"]
    # Neighbours are the ORIGINAL text, not the job's current (dubbed) text.
    assert [t for _s, t in w["c"].before] == ["shut up he's at a comedy show he", "know what he came"]
    assert w["c"].speaker == "Speaker 2"  # from the job


def test_rows_sort_by_time_and_blank_lines_are_skipped():
    rows = [ROWS[2], ROWS[0], {"id": "x", "text": "  ", "start": 35.0}, ROWS[1]]
    w = ts.scene_windows(rows, before=3, after=0)
    assert [t for _s, t in w["c"].before] == ["shut up he's at a comedy show he", "know what he came"]


def test_window_size_env_and_off(monkeypatch):
    monkeypatch.setenv("OMNIVOICE_TRANSLATE_CONTEXT_LINES", "0")
    assert ts.window_sizes() == (0, 0)
    assert ts.scene_windows(ROWS) == {}
    monkeypatch.setenv("OMNIVOICE_TRANSLATE_CONTEXT_LINES", "1")
    assert ts.window_sizes() == (1, 1)
    monkeypatch.setenv("OMNIVOICE_TRANSLATE_CONTEXT_LINES", "junk")
    assert ts.window_sizes() == (ts.DEFAULT_BEFORE, ts.DEFAULT_BEFORE - 1)


def test_clause_names_speaker_budget_and_forbids_translating_context():
    w = ts.scene_windows(ROWS, before=1, after=1)["b"]
    clause = ts.line_context_clause(w, source_text="know what he came", slot_seconds=1.84)
    assert "[Speaker 2] shut up he's at a comedy show he" in clause
    assert "[Speaker 2] for all right that's not sure" in clause
    assert "never translate it" in clause
    # "My boy in a wheelchair" came out as "Ei, Jake": no names from the scene.
    assert "Never bring names" in clause and "keep every detail" in clause
    assert "spoken by Speaker 2" in clause
    assert "about 1.8 s" in clause and "17 characters" in clause
    assert ts.line_context_clause(None, source_text="x") == ""
    assert ts.line_context_clause(ts.LineWindow(speaker="S"), source_text="x") == ""


def test_runaway_detects_a_reply_that_translated_the_scene():
    assert not ts.runaway("sabe pra que ele veio", "know what he came")
    assert ts.runaway("cala a boca, ele está num show de comédia, sabe pra que ele veio, "
                      "pô, não tenho certeza", "know what he came")


# ── Through the translate route ──────────────────────────────────────────────


def _segs_with_times():
    from schemas.requests import TranslateSegment
    return [TranslateSegment(id=r["id"], text=r["text"], start=r["start"], speaker=r["speaker"],
                             slot_seconds=2.0) for r in ROWS]


@pytest.mark.asyncio
async def test_route_puts_the_scene_in_the_system_prompt_and_the_line_alone_in_the_user_turn(monkeypatch):
    from api.routers import dub_translate

    client = _ScriptedLLMClient(lambda kw: "ok")
    _wire_skill_client(monkeypatch, client)
    resp = await dub_translate.dub_translate(
        _req(_segs_with_times(), target_lang="pt", reflect=False, auto_glossary=False))
    assert all(r["text"] == "ok" for r in resp["translated"])
    direct = {client.user_of(c): client.system_of(c) for c in client.calls if _is_direct_call(client, c)}
    assert set(direct) == {r["text"] for r in ROWS}  # user turn = just the line
    sys_b = direct["know what he came"]
    assert "shut up he's at a comedy show he" in sys_b and "for all right that's not sure" in sys_b
    assert "never add words" in sys_b  # the no-additions rule rides every prompt


@pytest.mark.asyncio
async def test_route_retries_a_runaway_line_without_the_scene(monkeypatch):
    from api.routers import dub_translate

    def script(kw):
        system, user = kw["messages"][0]["content"], kw["messages"][1]["content"]
        if user == "know what he came" and "Scene around the line" in system:
            return "cala a boca ele está num show de comédia sabe pra que ele veio pô não tenho certeza"
        return "sabe pra que ele veio" if user == "know what he came" else "ok"

    client = _ScriptedLLMClient(script)
    _wire_skill_client(monkeypatch, client)
    resp = await dub_translate.dub_translate(
        _req(_segs_with_times(), target_lang="pt", reflect=False, auto_glossary=False))
    by_id = {r["id"]: r for r in resp["translated"]}
    assert by_id["b"]["text"] == "sabe pra que ele veio" and "error" not in by_id["b"]
    tries = [c for c in client.calls if client.user_of(c) == "know what he came"]
    assert len(tries) == 2
    assert "Scene around the line" not in client.system_of(tries[1])


@pytest.mark.asyncio
async def test_request_can_turn_the_scene_off(monkeypatch):
    from api.routers import dub_translate

    client = _ScriptedLLMClient(lambda kw: "ok")
    _wire_skill_client(monkeypatch, client)
    await dub_translate.dub_translate(_req(
        _segs_with_times(), target_lang="pt", reflect=False, auto_glossary=False,
        scene_context=False))
    assert not any("Scene around the line" in client.system_of(c) for c in client.calls)


@pytest.mark.asyncio
async def test_route_without_context_window_keeps_old_prompts(monkeypatch):
    from api.routers import dub_translate

    monkeypatch.setenv("OMNIVOICE_TRANSLATE_CONTEXT_LINES", "0")
    client = _ScriptedLLMClient(lambda kw: "ok")
    _wire_skill_client(monkeypatch, client)
    await dub_translate.dub_translate(
        _req(_segs_with_times(), target_lang="pt", reflect=False, auto_glossary=False))
    assert not any("Scene around the line" in client.system_of(c) for c in client.calls)


@pytest.mark.asyncio
async def test_translation_and_polish_keep_profanity_at_full_strength(monkeypatch):
    """#3129: "Fuck you" came out as "que se dane" in one line and "se foda" in
    the next; "shat in their oven" became "você estragou tudo"."""
    from api.routers import dub_translate

    client = _ScriptedLLMClient(lambda kw: "ok")
    _wire_skill_client(monkeypatch, client)
    await dub_translate.dub_translate(
        _req(_segs_with_times(), target_lang="pt", auto_glossary=False))
    systems = [client.system_of(c) for c in client.calls]
    direct = [s for s in systems if "professional dubbing translator" in s]
    polish = [s for s in systems if "professional dubbing translator" not in s]
    assert direct and all("never softened, censored" in s for s in direct)
    assert polish and all("never softened, censored" in s for s in polish)
