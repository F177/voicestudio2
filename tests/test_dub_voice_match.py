"""Dub voice-match toggle (owner report: "still 4 segments different in voice").

Wave 3.2 clones each dub line from a reference cut from ITS OWN source audio —
great prosody match, but the voice IDENTITY drifts line to line, and
heuristic-diarized jobs have no pooled speaker clones to anchor it.
`DubRequest.voice_match` adds user control:

  "per_line"   (DEFAULT) — unchanged behaviour: segment clip preferred,
               per-speaker clone fallback.
  "consistent" — ONE reference per speaker for the whole dub: the pooled
               speaker clone, else (heuristic diarization — no speaker_clones
               at all, the key case) a deterministic pick among that speaker's
               segment clips (longest ≥3 s, tie-break lowest segment id).

Hermetic: fake backend, no DB, no ffmpeg, WAVs under tmp_path — same harness
as tests/test_dub_multispeaker_voice_486.py.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMNIVOICE_DISABLE_FILE_LOG", "1")

import asyncio

import pytest
import torch

from schemas.requests import DubRequest


SR = 24000


# ── Unit: the deterministic consistent pick ─────────────────────────────────


def _job(segments, seg_clones, speaker_clones=None):
    return {
        "segments": segments,
        "segment_clones": seg_clones,
        "speaker_clones": speaker_clones or {},
    }


def test_consistent_pick_prefers_speaker_clone():
    from api.routers.dub_generate import resolve_consistent_ref

    job = _job(
        [{"id": "0", "speaker_id": "Speaker 1"}],
        {"0": {"ref_audio": "/v/seg0.wav", "ref_text": "s0", "duration": 9.0}},
        speaker_clones={"Speaker 1": {"ref_audio": "/v/spk1.wav", "ref_text": "one"}},
    )
    ref = resolve_consistent_ref(job, "speaker_1")
    assert ref["ref_audio"] == "/v/spk1.wav"


def test_consistent_pick_no_speaker_clone_longest_clip_at_least_3s_wins():
    from api.routers.dub_generate import resolve_consistent_ref

    job = _job(
        [
            {"id": "0", "speaker_id": "Speaker 1"},
            {"id": "1", "speaker_id": "Speaker 1"},
            {"id": "2", "speaker_id": "Speaker 1"},
        ],
        {
            "0": {"ref_audio": "/v/seg0.wav", "ref_text": "s0", "duration": 2.4},
            "1": {"ref_audio": "/v/seg1.wav", "ref_text": "s1", "duration": 5.7},
            "2": {"ref_audio": "/v/seg2.wav", "ref_text": "s2", "duration": 3.2},
        },
    )
    ref = resolve_consistent_ref(job, "speaker_1")
    assert ref["ref_audio"] == "/v/seg1.wav"


def test_consistent_pick_tie_breaks_on_lowest_segment_id():
    from api.routers.dub_generate import resolve_consistent_ref

    job = _job(
        [
            {"id": "10", "speaker_id": "Speaker 1"},
            {"id": "2", "speaker_id": "Speaker 1"},
        ],
        {
            "10": {"ref_audio": "/v/seg10.wav", "ref_text": "sA", "duration": 4.0},
            "2": {"ref_audio": "/v/seg2.wav", "ref_text": "sB", "duration": 4.0},
        },
    )
    # Numeric-aware tie-break: 2 < 10 (a plain string sort would pick "10").
    ref = resolve_consistent_ref(job, "speaker_1")
    assert ref["ref_audio"] == "/v/seg2.wav"


def test_consistent_pick_all_clips_short_degrades_to_longest_overall():
    from api.routers.dub_generate import resolve_consistent_ref

    job = _job(
        [
            {"id": "0", "speaker_id": "Speaker 1"},
            {"id": "1", "speaker_id": "Speaker 1"},
        ],
        {
            "0": {"ref_audio": "/v/seg0.wav", "ref_text": "s0", "duration": 1.1},
            "1": {"ref_audio": "/v/seg1.wav", "ref_text": "s1", "duration": 2.0},
        },
    )
    ref = resolve_consistent_ref(job, "speaker_1")
    assert ref["ref_audio"] == "/v/seg1.wav"


def test_consistent_pick_scoped_per_speaker_and_memoized():
    from api.routers.dub_generate import resolve_consistent_ref

    job = _job(
        [
            {"id": "0", "speaker_id": "Speaker 1"},
            {"id": "1", "speaker_id": "Speaker 2"},
        ],
        {
            "0": {"ref_audio": "/v/seg0.wav", "ref_text": "s0", "duration": 4.0},
            "1": {"ref_audio": "/v/seg1.wav", "ref_text": "s1", "duration": 8.0},
        },
    )
    memo: dict = {}
    # Speaker 2's longer clip must NOT leak into Speaker 1's pick.
    assert resolve_consistent_ref(job, "speaker_1", memo)["ref_audio"] == "/v/seg0.wav"
    assert resolve_consistent_ref(job, "speaker_2", memo)["ref_audio"] == "/v/seg1.wav"
    # Memoized: same object handed back for every later segment of the speaker.
    again = resolve_consistent_ref(job, "speaker_1", memo)
    assert again is memo["speaker_1"]


def test_consistent_pick_unknown_speaker_returns_none():
    from api.routers.dub_generate import resolve_consistent_ref

    job = _job([{"id": "0", "speaker_id": "Speaker 1"}], {})
    assert resolve_consistent_ref(job, "speaker_9") is None


def test_clone_lookup_uses_the_same_portable_speaker_slug_as_profile_ids():
    from api.routers.dub_generate import _find_speaker_clone

    clone = {"ref_audio": "/v/speaker.wav"}
    assert _find_speaker_clone({"SPEAKER_00": clone}, "speaker00") is clone
    assert _find_speaker_clone({"Guest-2!": clone}, "guest_2") is clone


# ── Schema: validation + default ────────────────────────────────────────────


def _minimal_body(**over):
    body = {
        "segments": [{"start": 0.0, "end": 1.0, "text": "hi"}],
        "language": "Auto",
        "language_code": "es",
    }
    body.update(over)
    return body


def test_voice_match_default_is_per_line():
    req = DubRequest(**_minimal_body())
    assert req.voice_match == "per_line"


def test_voice_match_accepts_both_modes_and_rejects_junk():
    assert DubRequest(**_minimal_body(voice_match="consistent")).voice_match == "consistent"
    assert DubRequest(**_minimal_body(voice_match="per_line")).voice_match == "per_line"
    with pytest.raises(Exception):
        DubRequest(**_minimal_body(voice_match="blend"))


# ── Fingerprints: flipping the toggle must read as stale (#281 class) ───────


def test_fingerprint_mixes_in_voice_match_only_when_non_default():
    from services.incremental import segment_fingerprint

    seg = {"text": "hola", "profile_id": "auto:speaker_1"}
    legacy = segment_fingerprint(seg, track_lang="es")
    per_line = segment_fingerprint(seg, track_lang="es", voice_match="per_line")
    consistent = segment_fingerprint(seg, track_lang="es", voice_match="consistent")
    # per_line == legacy: hashes stored by previous builds stay valid.
    assert per_line == legacy
    # consistent differs: flipping the toggle marks segments stale.
    assert consistent != legacy


# ── Generate-time resolution through the real dub_generate path ─────────────


class _RefCapturingModel:
    """Records (ref_audio, ref_text, cache_ref) per call so the test can
    assert which reference the resolver picked and its cache semantics."""

    sampling_rate = SR

    def __init__(self):
        self.refs: list[tuple] = []

    def generate(self, text=None, ref_audio=None, ref_text=None, cache_ref=None, **kwargs):
        self.refs.append((ref_audio, ref_text, cache_ref))
        return [torch.full((1, int(0.5 * SR)), 0.1)]


class _FakeBackend:
    applies_own_mastering = False

    def __init__(self, model):
        self._model = model

    @property
    def sample_rate(self):
        return self._model.sampling_rate

    def generate(self, *a, **kw):
        return self._model.generate(*a, **kw)[0]


# A heuristic-diarized job: NO speaker_clones (extraction is skipped for
# heuristic labels), one per-segment clip per line, single detected speaker.
# dub_core's assignment loop binds every long line to `auto-seg:{its own id}`.
_HEURISTIC_JOB = {
    "duration": 12.0,
    "dubbed_tracks": {},
    "speaker_clones": {},
    "segment_clones": {
        "0": {"ref_audio": "/v/seg0.wav", "ref_text": "seg0 ref", "duration": 3.1},
        "1": {"ref_audio": "/v/seg1.wav", "ref_text": "seg1 ref", "duration": 6.8},
        "2": {"ref_audio": "/v/seg2.wav", "ref_text": "seg2 ref", "duration": 4.0},
        "3": {"ref_audio": "/v/seg3.wav", "ref_text": "seg3 ref", "duration": 2.2},
    },
    "segments": [
        {"id": "0", "speaker_id": "Speaker 1"},
        {"id": "1", "speaker_id": "Speaker 1"},
        {"id": "2", "speaker_id": "Speaker 1"},
        {"id": "3", "speaker_id": "Speaker 1"},
    ],
}

# A diarized job WITH pooled speaker clones + per-segment clips for both segs.
_DIARIZED_JOB = {
    "duration": 6.0,
    "dubbed_tracks": {},
    "speaker_clones": {
        "Speaker 1": {"ref_audio": "/v/spk1.wav", "ref_text": "spk1 ref"},
        "Speaker 2": {"ref_audio": "/v/spk2.wav", "ref_text": "spk2 ref"},
    },
    "segment_clones": {
        "0": {"ref_audio": "/v/seg0.wav", "ref_text": "seg0 ref", "duration": 4.0},
        "1": {"ref_audio": "/v/seg1.wav", "ref_text": "seg1 ref", "duration": 4.0},
    },
    "segments": [
        {"id": "0", "speaker_id": "Speaker 1"},
        {"id": "1", "speaker_id": "Speaker 2"},
    ],
}


@pytest.fixture
def patched_generate(monkeypatch, tmp_path):
    import api.routers.dub_generate as dg

    model = _RefCapturingModel()

    async def _fake_resolve_generation_backend(**kwargs):
        return _FakeBackend(model)

    job_dir = tmp_path / "jobX"
    job_dir.mkdir()
    state = {"job": None}

    monkeypatch.setattr(dg, "resolve_generation_backend", _fake_resolve_generation_backend)
    monkeypatch.setattr(dg, "_get_job", lambda job_id: state["job"])
    monkeypatch.setattr(dg, "_save_job", lambda job_id, j: None)
    monkeypatch.setattr(dg, "DUB_DIR", str(tmp_path))
    monkeypatch.setattr(
        dg, "dub_seg_path",
        lambda job_id, seg_id: str(job_dir / f"seg_{seg_id}.wav"),
    )
    monkeypatch.setattr(dg, "rvc_is_enabled", lambda: False)
    monkeypatch.setattr(dg, "mark_synthetic", lambda wav, sr, **kw: wav)
    monkeypatch.setattr(dg, "apply_mastering", lambda a, sample_rate=None: a)
    monkeypatch.setattr(dg, "get_effect_chain", lambda preset: None)
    monkeypatch.setattr(dg, "apply_effects_chain", lambda a, **k: a)
    monkeypatch.setattr(dg, "normalize_audio", lambda a, target_dBFS=None: a)

    class _StubTaskManager:
        def is_cancelled(self, task_id):
            return False

        async def add_task(self, task_id, task_type, func, *args, **kwargs):
            async for _ in func(*args):
                pass

    monkeypatch.setattr(dg, "task_manager", _StubTaskManager())

    def run(job: dict, body: dict):
        import copy

        state["job"] = copy.deepcopy(job)
        model.refs.clear()
        req = DubRequest(**body)
        asyncio.run(dg.dub_generate("jobX", req))
        return model

    return run


def _heuristic_body(**over):
    """4 lines, all server-default bound to their OWN auto-seg clip — the
    exact shape prepare produces for a heuristic-diarized job."""
    body = {
        "segments": [
            {"start": 0.0, "end": 3.0, "text": "uno", "profile_id": "auto-seg:0"},
            {"start": 3.0, "end": 6.0, "text": "dos", "profile_id": "auto-seg:1"},
            {"start": 6.0, "end": 9.0, "text": "tres", "profile_id": "auto-seg:2"},
            {"start": 9.0, "end": 12.0, "text": "cuatro", "profile_id": "auto-seg:3"},
        ],
        "segment_ids": ["0", "1", "2", "3"],
        "language": "Auto",
        "language_code": "es",
        "num_step": 4,
        "timing_strategy": "concise",
    }
    body.update(over)
    return body


def test_per_line_default_unchanged_four_different_refs(patched_generate):
    """DEFAULT (voice_match omitted): the reported behaviour — each of the 4
    lines clones from its own clip. Guards that the default didn't change."""
    model = patched_generate(_HEURISTIC_JOB, _heuristic_body())
    assert [r[0] for r in model.refs] == [
        "/v/seg0.wav", "/v/seg1.wav", "/v/seg2.wav", "/v/seg3.wav",
    ]
    # Per-segment single-use refs bypass the prompt cache (#1132).
    assert [r[2] for r in model.refs] == [False, False, False, False]


def test_consistent_heuristic_job_all_lines_share_one_ref(patched_generate):
    """THE key case (fail-before/pass-after): heuristic diarization has no
    speaker_clones, so consistent mode must unify all 4 lines on ONE
    deterministic pick — the longest clip ≥3 s (seg1, 6.8 s)."""
    model = patched_generate(
        _HEURISTIC_JOB, _heuristic_body(voice_match="consistent")
    )
    assert [r[0] for r in model.refs] == ["/v/seg1.wav"] * 4
    assert [r[1] for r in model.refs] == ["seg1 ref"] * 4
    # The shared pick is multi-use → cache it so segments 2..4 reuse the
    # encoded prompt instead of re-encoding per line (#1132 semantics).
    assert [r[2] for r in model.refs] == [True, True, True, True]


def test_consistent_pick_is_deterministic_across_runs(patched_generate):
    """Same job, two runs → byte-identical reference choice."""
    first = list(
        patched_generate(_HEURISTIC_JOB, _heuristic_body(voice_match="consistent")).refs
    )
    second = list(
        patched_generate(_HEURISTIC_JOB, _heuristic_body(voice_match="consistent")).refs
    )
    assert first == second


def test_consistent_auto_binding_uses_speaker_clone_not_segment_clip(patched_generate):
    """With pooled speaker clones, consistent mode ignores the per-segment
    clips (per_line would have preferred them) and multi-uses the clone."""
    body = {
        "segments": [
            {"start": 0.0, "end": 3.0, "text": "hola", "profile_id": "auto:speaker_1"},
            {"start": 3.0, "end": 6.0, "text": "buenas", "profile_id": "auto:speaker_2"},
        ],
        "segment_ids": ["0", "1"],
        "language": "Auto",
        "language_code": "es",
        "num_step": 4,
        "timing_strategy": "concise",
        "voice_match": "consistent",
    }
    model = patched_generate(_DIARIZED_JOB, body)
    assert model.refs[0] == ("/v/spk1.wav", "spk1 ref", True)
    assert model.refs[1] == ("/v/spk2.wav", "spk2 ref", True)


def test_per_line_auto_binding_still_prefers_segment_clip(patched_generate):
    """The #486 contract is untouched in the default mode."""
    body = {
        "segments": [
            {"start": 0.0, "end": 3.0, "text": "hola", "profile_id": "auto:speaker_1"},
        ],
        "segment_ids": ["0"],
        "language": "Auto",
        "language_code": "es",
        "num_step": 4,
        "timing_strategy": "concise",
        "voice_match": "per_line",
    }
    model = patched_generate(_DIARIZED_JOB, body)
    assert model.refs[0] == ("/v/seg0.wav", "seg0 ref", False)


def test_per_line_cross_speaker_cast_uses_the_selected_speaker(patched_generate):
    """Choosing Speaker 2 on Speaker 1's row must not silently keep that
    row's Speaker 1 segment reference."""
    body = {
        "segments": [
            {
                "start": 0.0,
                "end": 3.0,
                "text": "hola",
                "profile_id": "auto:speaker_2",
            },
        ],
        "segment_ids": ["0"],
        "language": "Auto",
        "language_code": "es",
        "num_step": 4,
        "timing_strategy": "concise",
        "voice_match": "per_line",
    }
    model = patched_generate(_DIARIZED_JOB, body)
    assert model.refs[0] == ("/v/spk2.wav", "spk2 ref", True)


def test_per_line_auto_binding_short_line_uses_speakers_best_video_clip(patched_generate):
    """A cast choice applies to short lines too; they must not fall back to
    the engine default merely because that line has no segment reference."""
    job = {
        **_HEURISTIC_JOB,
        "segment_clones": {
            "0": _HEURISTIC_JOB["segment_clones"]["0"],
            "1": _HEURISTIC_JOB["segment_clones"]["1"],
        },
    }
    body = _heuristic_body()
    body["segments"][2]["profile_id"] = "auto:speaker_1"
    model = patched_generate(job, body)
    assert model.refs[2][0:2] == ("/v/seg1.wav", "seg1 ref")


def test_consistent_explicit_cross_auto_seg_binding_is_honoured(patched_generate):
    """An auto-seg binding to ANOTHER segment's clip can only come from an
    explicit request — consistent mode must not override it. Only the
    self-binding (the server default) joins the speaker-consistent pick."""
    body = _heuristic_body(voice_match="consistent")
    # Segment 0 explicitly cross-bound to segment 3's clip.
    body["segments"][0]["profile_id"] = "auto-seg:3"
    model = patched_generate(_HEURISTIC_JOB, body)
    assert model.refs[0] == ("/v/seg3.wav", "seg3 ref", False)  # explicit wins
    assert [r[0] for r in model.refs[1:]] == ["/v/seg1.wav"] * 3  # rest unified


def test_consistent_pick_rejects_oversized_fallback_reference():
    from api.routers.dub_generate import resolve_consistent_ref
    job = _job(
        [{'id': 'too-long', 'speaker_id': 'Speaker 1'}, {'id': 'usable', 'speaker_id': 'Speaker 1'}],
        {'too-long': {'ref_audio': '/v/long.wav', 'ref_text': 'long', 'duration': 20.92},
         'usable': {'ref_audio': '/v/usable.wav', 'ref_text': 'usable', 'duration': 9.0}},
    )
    assert resolve_consistent_ref(job, 'speaker_1')['ref_audio'] == '/v/usable.wav'


@pytest.mark.parametrize("kind", ["clone", "design"])
@pytest.mark.parametrize("locked", [False, True])
def test_saved_profile_instructions_keep_the_reference_for_every_dub_line(
    patched_generate, monkeypatch, tmp_path, kind, locked,
):
    """A style instruction must not discard the saved speaker's identity."""
    import contextlib
    import sqlite3

    import api.routers.dub_generate as dg
    from services.audio_io import atomic_save_wav

    voices = tmp_path / "voices"
    voices.mkdir()
    monkeypatch.setattr(dg, "VOICES_DIR", str(voices))
    with contextlib.closing(sqlite3.connect(":memory:", check_same_thread=False)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute(
            "CREATE TABLE voice_profiles (id TEXT, kind TEXT, instruct TEXT, "
            "is_locked INTEGER, locked_audio_path TEXT, ref_audio_path TEXT, "
            "ref_text TEXT, seed INTEGER, vd_states TEXT)"
        )
        expected = []
        for index in range(2):
            ref = f"voice-{index}.wav"
            take = f"locked-{index}.wav"
            for name in (ref, take):
                atomic_save_wav(str(voices / name), torch.full((1, SR), 0.1), SR)
            conn.execute(
                "INSERT INTO voice_profiles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (f"saved-{index}", kind, "[gender:female]", int(locked), take,
                 ref, f"Reference for speaker {index}.", 42 + index, "{}"),
            )
            expected.append((str(voices / (take if locked else ref)),
                             f"Reference for speaker {index}.", True))
        monkeypatch.setattr(dg, "db_conn", lambda: contextlib.nullcontext(conn))
        body = {
            "segments": [
                {"start": 0.0, "end": 3.0, "text": "hola", "profile_id": "saved-0"},
                {"start": 3.0, "end": 6.0, "text": "buenas", "profile_id": "saved-1"},
            ],
            "segment_ids": ["0", "1"],
            "language": "Auto",
            "language_code": "es",
            "num_step": 4,
            "timing_strategy": "concise",
        }
        model = patched_generate({"duration": 6.0, "dubbed_tracks": {}}, body)
        assert model.refs == expected


# ── #3129: engines that flip accent between draws get one seed per speaker ──


class _SeedCapturingModel(_RefCapturingModel):
    def __init__(self):
        super().__init__()
        self.seeds: list = []

    def generate(self, text=None, ref_audio=None, ref_text=None, cache_ref=None, **kwargs):
        self.seeds.append(kwargs.get("seed"))
        return super().generate(text, ref_audio, ref_text, cache_ref, **kwargs)


def _seeded_backend(monkeypatch, model, *, seeds_speakers: bool):
    import api.routers.dub_generate as dg

    class _SeedBackend(_FakeBackend):
        supports_generation_seed = True
        seeds_cloned_speakers = seeds_speakers

    async def _resolve(**kwargs):
        return _SeedBackend(model)

    monkeypatch.setattr(dg, "resolve_generation_backend", _resolve)


def _two_speaker_body(**over):
    body = {
        "segments": [
            {"start": 0.0, "end": 1.5, "text": "oi", "profile_id": "auto:speaker_1"},
            {"start": 1.5, "end": 3.0, "text": "olá", "profile_id": "auto:speaker_2"},
            {"start": 3.0, "end": 4.5, "text": "tudo bem", "profile_id": "auto:speaker_1"},
        ],
        "segment_ids": ["0", "1", "2"],
        "language": "Auto",
        "language_code": "pt-BR",
        "num_step": 4,
        "timing_strategy": "concise",
    }
    body.update(over)
    return body


_THREE_LINE_JOB = {
    **_DIARIZED_JOB,
    "segments": [
        {"id": "0", "speaker_id": "Speaker 1"},
        {"id": "1", "speaker_id": "Speaker 2"},
        {"id": "2", "speaker_id": "Speaker 1"},
    ],
}


@pytest.mark.parametrize("voice_match", ["consistent", "per_line"])
def test_accent_drifting_engine_gets_one_stable_seed_per_speaker(
    patched_generate, monkeypatch, voice_match
):
    """Drama 3 flipped pt-BR/pt-PT line to line when every line drew a fresh
    sample: each cloned speaker now keeps one seed, distinct per speaker and
    identical across runs."""
    from services.tts_backend import speaker_seed

    model = _SeedCapturingModel()
    _seeded_backend(monkeypatch, model, seeds_speakers=True)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(voice_match=voice_match))
    first = list(model.seeds)
    assert first[0] == first[2] == speaker_seed("speaker_1")
    assert first[1] == speaker_seed("speaker_2") != first[0]

    model.seeds.clear()
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(voice_match=voice_match))
    assert model.seeds == first


def test_auto_seg_default_binding_seeds_by_the_segments_speaker(patched_generate, monkeypatch):
    model = _SeedCapturingModel()
    _seeded_backend(monkeypatch, model, seeds_speakers=True)
    patched_generate(_HEURISTIC_JOB, _heuristic_body(language_code="pt-BR"))
    assert len(set(model.seeds)) == 1 and model.seeds[0] is not None


def test_other_engines_keep_fresh_draws_per_line(patched_generate, monkeypatch):
    model = _SeedCapturingModel()
    _seeded_backend(monkeypatch, model, seeds_speakers=False)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(voice_match="consistent"))
    assert model.seeds == [None, None, None]


def test_speaker_seed_is_stable_and_31_bit():
    from services.tts_backend import speaker_seed

    assert speaker_seed("speaker_1") == speaker_seed("speaker_1")
    assert speaker_seed("speaker_1") != speaker_seed("speaker_2")
    assert 0 <= speaker_seed("x") < 2**31


def test_drama3_opts_into_per_speaker_seeds():
    from engines.audiocpp import AudioCPPBackend, AudioCPPDrama3Backend

    assert AudioCPPDrama3Backend.seeds_cloned_speakers is True
    assert AudioCPPDrama3Backend.supports_generation_seed is True
    assert AudioCPPBackend.seeds_cloned_speakers is False


# ── #3129: the dub's dialect reaches engines that voice an accent from it ──


class _DialectCapturingModel(_RefCapturingModel):
    def __init__(self):
        super().__init__()
        self.dialects: list = []

    def generate(self, text=None, ref_audio=None, ref_text=None, cache_ref=None, **kwargs):
        self.dialects.append(kwargs.get("dialect", "<absent>"))
        return super().generate(text, ref_audio, ref_text, cache_ref, **kwargs)


def _dialect_backend(monkeypatch, model, *, accepts: bool):
    import api.routers.dub_generate as dg

    class _DialectBackend(_FakeBackend):
        accepts_dialect = accepts

    async def _resolve(**kwargs):
        return _DialectBackend(model)

    monkeypatch.setattr(dg, "resolve_generation_backend", _resolve)


def test_dialect_reaches_engines_that_voice_it(patched_generate, monkeypatch):
    model = _DialectCapturingModel()
    _dialect_backend(monkeypatch, model, accepts=True)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(language="Portuguese", dialect="pt-BR"))
    assert model.dialects == ["pt-BR"] * 3


def test_dialect_never_reaches_other_engines(patched_generate, monkeypatch):
    model = _DialectCapturingModel()
    _dialect_backend(monkeypatch, model, accepts=False)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(language="Portuguese", dialect="pt-BR"))
    assert model.dialects == ["<absent>"] * 3


def test_line_in_another_language_does_not_get_the_dubs_accent(patched_generate, monkeypatch):
    model = _DialectCapturingModel()
    _dialect_backend(monkeypatch, model, accepts=True)
    body = _two_speaker_body(language="Portuguese", dialect="pt-BR")
    body["segments"][1]["target_lang"] = "Spanish"
    patched_generate(_THREE_LINE_JOB, body)
    assert model.dialects == ["pt-BR", "<absent>", "pt-BR"]


def test_dub_request_dialect_is_optional_and_bounded():
    one = [{"start": 0.0, "end": 1.0, "text": "oi"}]
    assert DubRequest(segments=one).dialect is None
    assert DubRequest(segments=one, dialect="pt-BR").dialect == "pt-BR"
    with pytest.raises(ValueError):
        DubRequest(segments=one, dialect="x" * 36)


# ── #3129: lines from engines that run on past their text are tail-guarded ──


def _guarded_backend(monkeypatch, *, trims: bool):
    import api.routers.dub_generate as dg

    model = _RefCapturingModel()

    class _TailBackend(_FakeBackend):
        trims_generated_tail = trims

    async def _resolve(**kwargs):
        return _TailBackend(model)

    monkeypatch.setattr(dg, "resolve_generation_backend", _resolve)
    calls = []

    def fake_transcribe(self, audio, sr, language):
        calls.append({"language": language, "samples": audio.shape[-1]})
        n = audio.shape[-1] / sr
        return {"segments": [{"words": [{"word": "x", "start": 0.0, "end": 0.05}]}], "_dur": n}

    monkeypatch.setattr(dg._TailGuard, "_transcribe", fake_transcribe)
    seen = []
    import services.tail_guard as tg
    real = tg.guard_line

    def spy(audio, sr, text, transcribe):
        seen.append(text)
        return real(audio, sr, text, transcribe)

    monkeypatch.setattr(tg, "guard_line", spy)
    return calls, seen


def test_tail_guard_checks_each_line_of_a_flagged_engine(patched_generate, monkeypatch):
    monkeypatch.delenv("OMNIVOICE_DUB_TAIL_GUARD", raising=False)
    calls, seen = _guarded_backend(monkeypatch, trims=True)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(language="Portuguese"))
    assert seen == ["oi", "olá", "tudo bem"]
    assert {c["language"] for c in calls} == {"pt"}  # the track's language, no region


def test_tail_guard_is_off_for_other_engines_and_when_disabled(patched_generate, monkeypatch):
    monkeypatch.delenv("OMNIVOICE_DUB_TAIL_GUARD", raising=False)
    _calls, seen = _guarded_backend(monkeypatch, trims=False)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(language="Portuguese"))
    assert seen == []

    monkeypatch.setenv("OMNIVOICE_DUB_TAIL_GUARD", "off")
    _calls, seen = _guarded_backend(monkeypatch, trims=True)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(language="Portuguese"))
    assert seen == []

    monkeypatch.setenv("OMNIVOICE_DUB_TAIL_GUARD", "all")
    _calls, seen = _guarded_backend(monkeypatch, trims=False)
    patched_generate(_THREE_LINE_JOB, _two_speaker_body(language="Portuguese"))
    assert len(seen) == 3


def test_drama3_declares_its_tail_is_guarded():
    from engines.audiocpp import AudioCPPBackend, AudioCPPDrama3Backend

    assert AudioCPPDrama3Backend.trims_generated_tail is True
    assert AudioCPPBackend.trims_generated_tail is False


# ── #3129: dub review takes and the per-line seed that keeps a picked take ──


def test_a_picked_take_seed_replaces_the_speaker_seed(patched_generate, monkeypatch):
    from services.tts_backend import speaker_seed

    model = _SeedCapturingModel()
    _seeded_backend(monkeypatch, model, seeds_speakers=True)
    body = _two_speaker_body(voice_match="consistent")
    body["segments"][2]["seed"] = 123456
    patched_generate(_THREE_LINE_JOB, body)
    assert model.seeds == [speaker_seed("speaker_1"), speaker_seed("speaker_2"), 123456]


def test_a_picked_take_changes_the_line_fingerprint():
    from schemas.requests import DubSegment
    from services.incremental import segment_fingerprint

    plain = DubSegment(start=0, end=1, text="oi", profile_id="auto:speaker_1")
    picked = DubSegment(start=0, end=1, text="oi", profile_id="auto:speaker_1", seed=7)
    assert plain.seed is None and picked.seed == 7

    def fp(seg):
        return segment_fingerprint(
            {"text": seg.text, "profile_id": seg.profile_id, "seed": seg.seed},
            track_lang="pt", voice_match="consistent")

    assert fp(plain) != fp(picked)
    # Hashes stored before takes existed (no seed key) stay valid.
    legacy = segment_fingerprint({"text": "oi", "profile_id": "auto:speaker_1"},
                                 track_lang="pt", voice_match="consistent")
    assert fp(plain) == legacy


def test_resolve_auto_reference_matches_the_render_paths():
    from api.routers.dub_generate import resolve_auto_reference

    assert resolve_auto_reference(_DIARIZED_JOB, "profile-123", "0", "consistent") is None
    ref = resolve_auto_reference(_DIARIZED_JOB, "auto:speaker_2", "1", "consistent")
    assert (ref.ref_audio, ref.ref_text, ref.single_use, ref.speaker) == (
        "/v/spk2.wav", "spk2 ref", False, "speaker_2")
    per_line = resolve_auto_reference(_DIARIZED_JOB, "auto:speaker_1", "0", "per_line")
    assert (per_line.ref_audio, per_line.single_use) == ("/v/seg0.wav", True)


def _takes_env(patched_generate, monkeypatch, tmp_path):
    import api.routers.dub_generate as dg
    import services.pronunciation as pron

    model = _SeedCapturingModel()
    _seeded_backend(monkeypatch, model, seeds_speakers=True)
    patched_generate(_DIARIZED_JOB, {**_two_speaker_body(), "segments": _two_speaker_body()["segments"][:1],
                                     "segment_ids": ["0"]})
    model.seeds.clear()

    async def direct(fn, **kw):
        return fn()

    monkeypatch.setattr(dg, "run_on_gpu_pool_guarded", direct)
    monkeypatch.setattr(pron, "prepare_speech_text", lambda text, lang, **kw: text)
    monkeypatch.setattr(dg, "warn_if_ref_missing", lambda ref, **kw: ref)
    monkeypatch.setenv("OMNIVOICE_DUB_TAIL_GUARD", "off")
    return dg, model


def test_takes_are_new_seeds_voiced_like_the_render(patched_generate, monkeypatch, tmp_path):
    dg, model = _takes_env(patched_generate, monkeypatch, tmp_path)
    req = dg.TakesRequest(segment_id="0", text="oi", language="Portuguese", language_code="pt",
                          profile_id="auto:speaker_1", count=3)
    resp = asyncio.run(dg.generate_takes("jobX", req))
    seeds = [t["seed"] for t in resp["takes"]]
    assert len(set(seeds)) == 3 and model.seeds == seeds
    assert all(t["url"] == f"/dub/takes/jobX/0/{t['seed']}.wav" for t in resp["takes"])
    served = asyncio.run(dg.get_take("jobX", "0", f"{seeds[0]}.wav"))
    assert served.path.endswith(f"{seeds[0]}.wav")


def test_takes_refuse_voices_not_cloned_from_the_video(patched_generate, monkeypatch, tmp_path):
    from fastapi import HTTPException

    dg, _model = _takes_env(patched_generate, monkeypatch, tmp_path)
    req = dg.TakesRequest(segment_id="0", text="oi", profile_id="my-saved-voice")
    with pytest.raises(HTTPException) as err:
        asyncio.run(dg.generate_takes("jobX", req))
    assert err.value.status_code == 400


@pytest.mark.parametrize("bad", ["../x", "a/b", "..", "a" * 200])
def test_take_paths_cannot_leave_the_job(patched_generate, monkeypatch, tmp_path, bad):
    from fastapi import HTTPException

    dg, _model = _takes_env(patched_generate, monkeypatch, tmp_path)
    with pytest.raises(HTTPException) as err:
        asyncio.run(dg.get_take("jobX", bad, "1.wav"))
    assert err.value.status_code in (400, 404)
    with pytest.raises(HTTPException):
        asyncio.run(dg.get_take("jobX", "0", "../../etc.wav"))
