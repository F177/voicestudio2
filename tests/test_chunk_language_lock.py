"""Later transcription chunks keep the language the first one detected (#3129).

An English stand-up short came back half in invented Welsh: its second 30 s
chunk detected its own language from crowd noise and fast speech.
"""
from __future__ import annotations

from services.dub_language import chunk_language_hint


def test_user_choice_always_wins():
    assert chunk_language_hint("es", "en") == "es"
    assert chunk_language_hint("es", None) == "es"


def test_first_chunk_detects_and_later_chunks_follow_it(monkeypatch):
    monkeypatch.delenv("OMNIVOICE_TRANSCRIBE_LOCK_LANGUAGE", raising=False)
    assert chunk_language_hint(None, None) is None  # first chunk: auto-detect
    assert chunk_language_hint(None, "en") == "en"
    assert chunk_language_hint("", "en") == "en"


def test_lock_can_be_turned_off_for_multilingual_sources(monkeypatch):
    monkeypatch.setenv("OMNIVOICE_TRANSCRIBE_LOCK_LANGUAGE", "0")
    assert chunk_language_hint(None, "en") is None
    assert chunk_language_hint("es", "en") == "es"
