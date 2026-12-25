"""Fish Audio Drama 3 on the managed audio.cpp runtime (#3129).

audio.cpp v0.9.3+ ships the ``fish_drama3`` family. Its runnable GGUFs live
outside the shared audio.cpp repository (Jmica/Drama-3-GGUF), so the package
carries its own pinned repo/revision; the model is ~23 GB, so the server gets
session options that keep it within the GPU's memory. Breeze-TTS-2 and
dots.tts must stay exactly as they were.
"""
from __future__ import annotations

import base64
import importlib
import io
import json
from unittest.mock import Mock

import pytest

DRAMA3_VARS = (
    "OMNIVOICE_AUDIOCPP_DRAMA3_MODEL",
    "OMNIVOICE_AUDIOCPP_DRAMA3_PACKAGE",
    "OMNIVOICE_AUDIOCPP_DRAMA3_PORT",
    "OMNIVOICE_AUDIOCPP_DRAMA3_CPU_EXPERT_LAYERS",
    "OMNIVOICE_AUDIOCPP_DRAMA3_CONTEXT",
    "OMNIVOICE_AUDIOCPP_DRAMA3_CUDA_PERF",
)


@pytest.fixture(autouse=True)
def scrub_env(monkeypatch):
    for var in DRAMA3_VARS:
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def mods():
    audiocpp = importlib.import_module("engines.audiocpp")
    bootstrap = importlib.import_module("engines.audiocpp.bootstrap")
    return audiocpp, bootstrap


def _selection(bootstrap, *, cuda: bool, vram_gb: float = 0.0):
    if cuda:
        device = bootstrap.AudioCPPDevice(
            registry="CUDA", backend="cuda", index=0, name="NVIDIA A40",
            kind="GPU", target="cuda", hardware_family="cuda",
        )
    else:
        device = bootstrap.AudioCPPDevice(
            registry="CPU", backend="cpu", index=0, name="Test CPU",
            kind="CPU", target="cpu", hardware_family="cpu",
        )
    return bootstrap.AudioCPPSelection(device, verified_vram_gb=vram_gb)


def test_drama3_package_is_isolated_and_pinned(mods):
    _audiocpp, bootstrap = mods
    drama3 = bootstrap.DRAMA3
    assert drama3.family == "fish_drama3"
    assert drama3.hf_repo == "Jmica/Drama-3-GGUF"
    assert len(drama3.hf_revision) == 40 and drama3.hf_revision == bootstrap.DRAMA3_HF_REVISION
    assert drama3.package_path(drama3.default_package) == (
        "drama-3-backbone-8bit-experts-Q4_K_S.gguf"
    )
    others = (bootstrap.BREEZE, bootstrap.DOTS)
    ports = {bootstrap.server_port(p) for p in others}
    assert bootstrap.server_port(drama3) == 17862 and 17862 not in ports
    assert drama3.workdir not in {p.workdir for p in others}
    for other in others:
        assert {drama3.package_env, drama3.port_env, drama3.model_env}.isdisjoint(
            {other.package_env, other.port_env, other.model_env}
        )
        # Existing packages keep the shared audio.cpp repository pin.
        assert (other.hf_repo, other.hf_revision) == (
            bootstrap.HF_MODEL_REPO, bootstrap.HF_MODEL_REVISION,
        )
        assert other.package_path("x.gguf") == f"{other.package_dir}/x.gguf"


def test_drama3_pin_matches_the_central_registry(mods):
    _audiocpp, bootstrap = mods
    from services.hf_revisions import revision_for

    # The catalogue download and the runtime resolver must agree, or an
    # installed package would never be found.
    assert revision_for(bootstrap.DRAMA3_HF_REPO) == bootstrap.DRAMA3_HF_REVISION


def test_drama3_resolves_its_own_repo_at_its_revision(monkeypatch, tmp_path, mods):
    _audiocpp, bootstrap = mods
    model = tmp_path / "drama-3-backbone-8bit-experts-Q4_K_S.gguf"
    model.write_bytes(b"GGUF")
    calls = []

    def fake_snapshot(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr("huggingface_hub.snapshot_download", fake_snapshot)
    assert bootstrap.resolve_model_file(bootstrap.DRAMA3) == model
    assert calls == [{
        "repo_id": "Jmica/Drama-3-GGUF",
        "revision": bootstrap.DRAMA3_HF_REVISION,
        "allow_patterns": ["drama-3-backbone-8bit-experts-Q4_K_S.gguf"],
        "local_files_only": True,
    }]


def test_drama3_cache_alias_uses_its_own_revision(tmp_path, mods):
    _audiocpp, bootstrap = mods
    blob = tmp_path / "blob"
    blob.write_bytes(b"GGUF")
    link = tmp_path / "drama.gguf"
    try:
        link.symlink_to(blob)
    except OSError:
        pytest.skip("symlinks unavailable")
    alias = bootstrap._materialize_gguf_cache_path(link, bootstrap.DRAMA3_HF_REVISION)
    assert bootstrap.DRAMA3_HF_REVISION[:12] in alias.name
    assert alias.suffix == ".gguf"


def test_missing_drama3_weights_name_drama3(monkeypatch, mods):
    _audiocpp, bootstrap = mods
    from huggingface_hub.utils import LocalEntryNotFoundError

    def missing(**_kwargs):
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setattr("huggingface_hub.snapshot_download", missing)
    with pytest.raises(
        RuntimeError, match=r"Fish Audio Drama 3 is not installed.*OMNIVOICE_AUDIOCPP_DRAMA3_MODEL"
    ):
        bootstrap.resolve_model_file(bootstrap.DRAMA3)


@pytest.mark.parametrize(
    ("vram_gb", "layers"),
    [(46.0, 0), (32.0, 0), (24.0, 4), (22.0, 4), (16.0, 24), (14.0, 24), (12.0, 40), (0.0, 40)],
)
def test_expert_offload_follows_gpu_memory(vram_gb, layers, mods):
    audiocpp, _bootstrap = mods
    assert audiocpp.drama3_cpu_expert_layers(vram_gb) == layers


def test_drama3_server_config_carries_memory_placement(tmp_path, monkeypatch, mods):
    audiocpp, bootstrap = mods
    backend = audiocpp.AudioCPPDrama3Backend()
    binary = tmp_path / "audiocpp_server"
    binary.write_bytes(b"binary")
    model = tmp_path / "drama.gguf"
    model.write_bytes(b"GGUF")
    seen = []
    monkeypatch.setattr(bootstrap, "resolve_server_binary", lambda: binary)
    monkeypatch.setattr(
        bootstrap, "resolve_model_file", lambda package: seen.append(package) or model,
    )
    monkeypatch.setattr(
        bootstrap, "resolve_compute_selection",
        lambda *a, **k: _selection(bootstrap, cuda=True, vram_gb=24.0),
    )
    monkeypatch.setattr(importlib.import_module("core.config"), "DATA_DIR", tmp_path / "data")
    proc = Mock()
    proc.poll.return_value = None
    monkeypatch.setattr(audiocpp, "spawn_owned", Mock(return_value=proc))
    monkeypatch.setattr(backend, "_wait_for_health", lambda: None)

    backend._ensure_loaded()

    assert seen == [bootstrap.DRAMA3]
    assert backend._server_json == tmp_path / "data" / "audiocpp-drama3" / "server.json"
    config = json.loads(backend._server_json.read_text(encoding="utf-8"))
    assert config["port"] == 17862
    (entry,) = config["models"]
    assert entry["family"] == "fish_drama3"
    assert entry["id"].startswith("fish-drama3-")
    assert entry["session_options"] == {
        "fish_drama3.context_length": "8192",
        "fish_drama3.cpu_expert_layers": "4",
    }
    assert "default_request_options" not in entry
    backend._proc = None


def test_drama3_env_overrides_and_cuda_perf(monkeypatch, mods):
    audiocpp, bootstrap = mods
    backend = audiocpp.AudioCPPDrama3Backend()
    monkeypatch.setenv("OMNIVOICE_AUDIOCPP_DRAMA3_CPU_EXPERT_LAYERS", "12")
    monkeypatch.setenv("OMNIVOICE_AUDIOCPP_DRAMA3_CONTEXT", "4096")
    monkeypatch.setenv("OMNIVOICE_AUDIOCPP_DRAMA3_CUDA_PERF", "1")
    session, defaults = backend._server_model_options(
        _selection(bootstrap, cuda=True, vram_gb=46.0)
    )
    assert session == {
        "fish_drama3.context_length": "4096",
        "fish_drama3.cpu_expert_layers": "12",
        "fish_drama3.perf_mode": "cuda_perf",
    }
    assert defaults == {}


def test_drama3_invalid_overrides_fall_back(monkeypatch, mods):
    audiocpp, bootstrap = mods
    backend = audiocpp.AudioCPPDrama3Backend()
    monkeypatch.setenv("OMNIVOICE_AUDIOCPP_DRAMA3_CPU_EXPERT_LAYERS", "99")
    monkeypatch.setenv("OMNIVOICE_AUDIOCPP_DRAMA3_CONTEXT", "lots")
    session, _ = backend._server_model_options(_selection(bootstrap, cuda=True, vram_gb=46.0))
    assert session["fish_drama3.cpu_expert_layers"] == "0"
    assert session["fish_drama3.context_length"] == "8192"


def test_drama3_on_cpu_sends_no_gpu_placement(mods):
    audiocpp, bootstrap = mods
    session, _ = audiocpp.AudioCPPDrama3Backend()._server_model_options(
        _selection(bootstrap, cuda=False)
    )
    assert session == {"fish_drama3.context_length": "8192"}


def test_other_engines_keep_bare_server_config(mods):
    audiocpp, bootstrap = mods
    for cls in (audiocpp.AudioCPPBackend, audiocpp.AudioCPPDotsBackend):
        assert cls()._server_model_options(_selection(bootstrap, cuda=True, vram_gb=24.0)) == ({}, {})
    config = audiocpp.build_server_config(
        model_id="m", family="breeze_tts", model_path="/m.gguf", port=17860,
    )
    assert set(config["models"][0]) == {"id", "family", "path", "task", "mode"}


def _wav_json() -> dict:
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(441, dtype="float32"), 44100, format="WAV")
    return {"audio": base64.b64encode(buf.getvalue()).decode()}


def test_drama3_clone_request_has_no_design_or_guidance(monkeypatch, mods):
    audiocpp, bootstrap = mods
    backend = audiocpp.AudioCPPDrama3Backend()

    def loaded():
        backend._port = 17862
        backend._server_model_id = "fish-drama3-launch"
        backend._selection = _selection(bootstrap, cuda=True, vram_gb=46.0)

    sent = []
    monkeypatch.setattr(backend, "_ensure_loaded", loaded)
    monkeypatch.setattr(
        backend, "_post_json", lambda path, payload, timeout: sent.append(payload) or _wav_json(),
    )
    wav = backend.generate(
        "Olá, tudo bem?", ref_audio="/tmp/ref.wav", ref_text="Hello there.",
        instruct="whisper", language="pt", seed=11,
    )
    assert wav.shape[0] == 1
    assert backend.sample_rate == 44100
    (payload,) = sent
    assert "instructions" not in payload
    assert "guidance_scale" not in payload
    assert payload["voice_ref"] == {"type": "path", "path": "/tmp/ref.wav"}
    assert payload["reference_text"] == "Hello there."
    assert payload["seed"] == 11


@pytest.mark.parametrize(
    ("instruct", "tags"),
    [
        (None, []),
        ("", []),
        ("happy", ["[happy]"]),
        ("happy, energetic", ["[excited]"]),          # one delivery tag, by priority
        ("sad, whispered", ["[whispering]"]),          # a whisper beats an emotion
        ("angry, announcing", ["[shouting]"]),
        ("sarcastic, laughing", ["[laughs]", "[sarcastic]"]),
        ("calm, casual, warm", []),                     # untested words never become tags
        ("laughing, sighing", ["[laughs]"]),            # one non-verbal sound per line
    ],
)
def test_direction_words_become_validated_tags(instruct, tags, mods):
    audiocpp, _bootstrap = mods
    assert audiocpp.drama3_tags(instruct) == tags


@pytest.mark.parametrize(
    ("instruct", "tags"),
    [
        ("angry, playful", ["[teasing]"]),            # performed anger is needling, not rage
        ("angry, teasing", ["[teasing]"]),
        ("angry, sarcastic", ["[sarcastic]"]),
        ("angry, light", []),                          # an angry text already reads angry
        ("angry, light, playful", ["[teasing]"]),
        ("angry, strong, sincere", ["[angry]"]),
        ("angry", ["[angry]"]),
        ("sad, playful", ["[playful]"]),
        ("sad, light", []),
        ("surprised", ["[surprised]"]),
        ("fearful", []),                                # never validated as a tag
        ("angry, playful, laughing", ["[laughs]", "[teasing]"]),
        ("angry, whispered", ["[whispering]"]),         # a whisper still wins
    ],
)
def test_intent_and_intensity_shape_the_tag(instruct, tags, mods):
    audiocpp, _bootstrap = mods
    assert audiocpp.drama3_tags(instruct) == tags


def test_hand_placed_tags_win(mods):
    audiocpp, _bootstrap = mods
    text = "Eu não acredito [laughs] que você fez isso."
    assert audiocpp.apply_drama3_tags(text, "angry") == text
    assert audiocpp.apply_drama3_tags("Oi.", "angry") == "[angry] Oi."
    assert audiocpp.apply_drama3_tags("Oi.", None) == "Oi."


def test_dub_direction_reaches_drama3_as_tags(monkeypatch, mods):
    """The dub pipeline passes direction as `instruct`; Drama 3 voices it inline."""
    audiocpp, bootstrap = mods
    from services.director import _heuristic_parse

    backend = audiocpp.AudioCPPDrama3Backend()

    def loaded():
        backend._port = 17862
        backend._server_model_id = "fish-drama3-launch"
        backend._selection = _selection(bootstrap, cuda=True, vram_gb=46.0)

    sent = []
    monkeypatch.setattr(backend, "_ensure_loaded", loaded)
    monkeypatch.setattr(
        backend, "_post_json", lambda path, payload, timeout: sent.append(payload) or _wav_json(),
    )
    instruct = _heuristic_parse("he laughs, sarcastic").instruct_prompt()
    backend.generate("Claro, ótima ideia.", instruct=instruct, ref_audio="/tmp/r.wav", ref_text="hi")
    assert sent[0]["input"] == "[laughs] [sarcastic] Claro, ótima ideia."
    assert "instructions" not in sent[0]


def test_brazilian_dialect_leads_with_the_accent_tag(mods):
    """An English clone reads pt-BR with an American accent at any seed; the
    validated accent tag fixes it, ahead of direction or hand-placed tags."""
    audiocpp, _bootstrap = mods
    assert audiocpp.apply_drama3_tags("Oi.", None, "pt-BR") == "[Brazilian accent] Oi."
    assert audiocpp.apply_drama3_tags("Oi.", "angry", "pt_br") == "[Brazilian accent] [angry] Oi."
    hand = "Eu não acredito [laughs] nisso."
    assert audiocpp.apply_drama3_tags(hand, "angry", "pt-BR") == "[Brazilian accent] " + hand
    # Already tagged by hand: not doubled.
    assert audiocpp.apply_drama3_tags("[brazilian accent] Oi.", None, "pt-BR") == "[brazilian accent] Oi."
    # No validated tag for other dialects (or none): text unchanged.
    for dialect in (None, "", "pt-PT", "es-AR"):
        assert audiocpp.apply_drama3_tags("Oi.", None, dialect) == "Oi."


def test_dialect_reaches_drama3_request_as_accent_tag(monkeypatch, mods):
    audiocpp, bootstrap = mods
    backend = audiocpp.AudioCPPDrama3Backend()
    assert backend.accepts_dialect is True
    assert audiocpp.AudioCPPBackend.accepts_dialect is False

    def loaded():
        backend._port = 17862
        backend._server_model_id = "fish-drama3-launch"
        backend._selection = _selection(bootstrap, cuda=True, vram_gb=46.0)

    sent = []
    monkeypatch.setattr(backend, "_ensure_loaded", loaded)
    monkeypatch.setattr(
        backend, "_post_json", lambda path, payload, timeout: sent.append(payload) or _wav_json(),
    )
    backend.generate("Tudo bem?", dialect="pt-BR", ref_audio="/tmp/r.wav", ref_text="hi")
    assert sent[0]["input"] == "[Brazilian accent] Tudo bem?"
    assert "dialect" not in sent[0]


def test_drama3_is_registered_and_documented(mods):
    audiocpp, _bootstrap = mods
    tts_backend = importlib.import_module("services.tts_backend")
    cls = tts_backend.get_backend_class("audiocpp-drama3")
    assert cls is audiocpp.AudioCPPDrama3Backend
    assert cls.supports_voice_design is False
    assert cls.supports_guidance_scale is False
    assert cls().supported_languages == ["multi"]
    assert cls().sample_rate == 44100
    assert "Built with Fish Audio" in cls.display_name or "built with Fish Audio" in cls.display_name
    assert "glibc" in tts_backend._INSTALL_HINTS["audiocpp-drama3"]
    assert tts_backend._engine_docs_url("audiocpp-drama3")


def test_drama3_gpu_floor_is_higher_than_breeze(mods):
    audiocpp, bootstrap = mods
    gpu = _selection(bootstrap, cuda=True).device
    assert audiocpp._device_min_vram_gb(gpu, audiocpp.AudioCPPDrama3Backend._GPU_MIN_VRAM_GB) == 16.0
    assert audiocpp._device_min_vram_gb(gpu) == 6.0


def test_running_server_is_visible_to_inventory_and_unload_all(monkeypatch, mods):
    """A managed audio.cpp server holds the model; "Unload all" must stop it."""
    audiocpp, _bootstrap = mods
    import asyncio

    from api.routers import engines as engines_router
    from services import model_lifecycle

    backend = audiocpp.AudioCPPDrama3Backend()
    proc = Mock()
    proc.poll.return_value = None
    backend._proc = proc
    backend._port = 17862
    monkeypatch.setattr(backend, "_post_json", Mock(return_value={}))
    monkeypatch.setitem(engines_router._ENGINE_INSTANCES, audiocpp.AudioCPPDrama3Backend, backend)

    loaded = {m["id"] for m in model_lifecycle.list_loaded()["models"]}
    assert "engine:audiocpp-drama3" in loaded

    result = asyncio.run(model_lifecycle.unload("engine:audiocpp-drama3"))
    assert result["success"] is True
    proc.terminate.assert_called_once()
    assert backend._proc is None
    loaded = {m["id"] for m in model_lifecycle.list_loaded()["models"]}
    assert "engine:audiocpp-drama3" not in loaded


def test_idle_audiocpp_engine_is_not_reported_loaded(monkeypatch, mods):
    audiocpp, _bootstrap = mods
    from api.routers import engines as engines_router
    from services import model_lifecycle

    monkeypatch.setitem(
        engines_router._ENGINE_INSTANCES, audiocpp.AudioCPPDotsBackend, audiocpp.AudioCPPDotsBackend(),
    )
    loaded = {m["id"] for m in model_lifecycle.list_loaded()["models"]}
    assert "engine:audiocpp-dots" not in loaded


GLIBC_STDERR = (
    "./audiocpp_server: /lib/x86_64-linux-gnu/libm.so.6: version `GLIBC_2.43' "
    "not found (required by ./audiocpp_server)\n"
)


def test_glibc_mismatch_explains_the_fix(mods):
    _audiocpp, bootstrap = mods
    message = bootstrap.glibc_requirement_error(GLIBC_STDERR)
    assert message is not None
    assert "glibc 2.43" in message
    assert bootstrap.BIN_ENV in message
    assert "build_linux.sh" in message
    assert bootstrap.glibc_requirement_error("segmentation fault") is None
    assert bootstrap.glibc_requirement_error(None) is None


def test_device_probe_reports_glibc_instead_of_generic_failure(monkeypatch, mods):
    _audiocpp, bootstrap = mods
    bootstrap._probe_device_outcome.cache_clear()
    result = Mock(returncode=1, stdout="", stderr=GLIBC_STDERR)
    monkeypatch.setattr(bootstrap.subprocess, "run", Mock(return_value=result))
    try:
        outcome = bootstrap._probe_device_outcome("/opt/audiocpp_server")
    finally:
        bootstrap._probe_device_outcome.cache_clear()
    assert outcome.error and "glibc 2.43" in outcome.error
