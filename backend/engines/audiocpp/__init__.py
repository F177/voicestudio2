"""audio.cpp TTS backend — Breeze-TTS-2 via a managed native server.

audio.cpp (0xShug0/audio.cpp) is a pure-C++ ggml runtime: prebuilt
``audiocpp_server`` binaries for Windows/macOS/Linux, no Python venv, no
``transformers`` pin — so this engine needs neither the venv-isolation
(``engines.dots_tts``) nor the per-generate CLI-spawn (``engines
.omnivoice_gguf``) patterns. The parent instead:

1. resolves the binary + GGUF model (``bootstrap.py``),
2. spawns ONE long-lived ``audiocpp_server`` on 127.0.0.1 (lazy model load,
   so model memory is only held after the first generate), and
3. speaks its OpenAI-style ``POST /v1/audio/speech`` per generate.

v1 serves the ``breeze_tts`` family only (Breeze-TTS-2, en+zh, voice clone
+ voice design + voice direction). The server is task-agnostic on the
speech route — reference-audio presence selects clone/direction vs design —
so a single ``task: tts`` model entry covers all three modes.

License honesty: Breeze-TTS-2 weights (``BreezeBlue/Breeze-TTS-2`` and the
audio.cpp GGUF repack) are RESEARCH AND NON-COMMERCIAL ONLY
(``BreezeBlue Research and Non-Commercial License``); only the audio.cpp
code is Apache-2.0. There is no in-tree acceptance dialog for this engine
yet (settings ``/license`` allow-list), so the restriction is surfaced in
the display name, the install hint, and ``docs/engines/audio-cpp.md`` —
not silently.
"""
from __future__ import annotations

import atexit
import base64
import io
import json
import logging
import os
import re
import secrets

# Used only for stream constants; spawn_owned performs the process launch.
import subprocess  # nosec B404
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

from core.contained_subprocess import spawn_owned
from services.tts_backend import TTSBackend, TTSInputError

if TYPE_CHECKING:
    import torch

logger = logging.getLogger("omnivoice.audiocpp")

#: Engine id in the TTS registry.
ENGINE_ID = "audiocpp"

#: How long to wait for ``/health`` after spawning the server (first spawn
#: extracts nothing heavy — the model loads lazily on first generate).
_HEALTH_TIMEOUT_S = 120.0

#: Finish the inner HTTP request before the canonical generation guard can
#: abandon its worker thread. This leaves enough time to terminate the owned
#: native process and release its model memory synchronously.
_TERMINATE_GRACE_S = 5.0
_TERMINATE_KILL_S = 5.0
_GENERATE_TIMEOUT_MARGIN_S = (
    _TERMINATE_GRACE_S + _TERMINATE_KILL_S + 5.0
)


# ── pure request/config builders (unit-tested, no I/O) ──────────────────────


def _cpu_thread_count() -> int:
    """Use up to 16 physical cores, with a stdlib fallback."""
    try:
        import psutil

        cores = psutil.cpu_count(logical=False)
    except (ImportError, OSError):
        cores = None
    return min(16, max(1, cores or os.cpu_count() or 1))


def _device_min_vram_gb(device, floor_gb: float = 6.0) -> float:
    """Dedicated-memory comfort floor for one discovered native device."""
    return floor_gb if (
        device
        and device.kind == "GPU"
        and (
            device.backend == "vulkan"
            or device.hardware_family in {"cuda", "rocm"}
        )
    ) else 0.0


def build_server_config(
    *, model_id: str, family: str, model_path: str, port: int,
    backend: str = "cpu", device: int = 0,
    execution_target: str | None = None,
    session_options: dict[str, str] | None = None,
    default_request_options: dict[str, str] | None = None,
) -> dict:
    """``server.json`` dict for the managed ``audiocpp_server``.

    ``lazy_load`` defers the ~4.73 GiB GGUF load to the first generate;
    ``max_loaded_models: 1`` bounds residency to the one model we serve.
    ``session_options`` (``<family>.<option>`` keys) apply when the model
    loads; ``default_request_options`` fill any option a request omits.
    """
    model: dict[str, Any] = {
        "id": model_id,
        "family": family,
        "path": model_path,
        "task": "tts",
        "mode": "offline",
    }
    if session_options:
        model["session_options"] = dict(session_options)
    if default_request_options:
        model["default_request_options"] = dict(default_request_options)
    return {
        "host": "127.0.0.1",
        "port": port,
        "backend": backend,
        "device": device,
        # The pinned CPU runtime scales strongly through 16 workers while
        # producing byte-identical audio.
        "threads": _cpu_thread_count()
        if (execution_target or backend) == "cpu" else 1,
        "lazy_load": True,
        "max_loaded_models": 1,
        "models": [model],
    }


def build_speech_payload(
    *, model_id: str, text: str, ref_audio: str | None = None,
    ref_text: str | None = None, instructions: str | None = None,
    guidance_scale: float | None = None, seed: int | None = None,
) -> dict:
    """``POST /v1/audio/speech`` JSON body.

    Field spellings verified against ``app/server/runtime.cpp``
    (``build_speech_request``): ``instructions`` (plural, OpenAI spelling)
    feeds the ``instruction`` request option; ``reference_text`` and
    ``guidance_scale``/``seed`` pass through top-level; ``voice_ref`` takes
    a ``{"type": "path", ...}`` object so the reference stays on disk
    (the 5 MiB base64 cap never bites). ``response_format: json`` returns
    the WAV base64-in-JSON — one round trip, no binary framing.
    """
    payload: dict[str, Any] = {
        "model": model_id,
        "input": text,
        "response_format": "json",
    }
    if instructions:
        payload["instructions"] = instructions
    if ref_audio:
        payload["voice_ref"] = {"type": "path", "path": str(ref_audio)}
        if ref_text:
            payload["reference_text"] = ref_text
    if guidance_scale is not None:
        payload["guidance_scale"] = float(guidance_scale)
    if seed is not None:
        payload["seed"] = int(seed)
    return payload


def decode_speech_json(obj: dict) -> tuple[int, object]:
    """``(sample_rate, mono float32 numpy)`` from a ``response_format=json``
    speech body. Raises ``ValueError`` on a server error payload."""
    if not isinstance(obj, dict):
        raise TypeError(f"audio.cpp speech reply is not JSON: {obj!r:.120}")
    if "audio" not in obj:
        raise ValueError(f"audio.cpp speech failed: {obj.get('error', obj)!r:.300}")
    import numpy as np
    import soundfile as sf

    wav_bytes = base64.b64decode(obj["audio"])
    wav, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=False)
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return int(sr), wav


# ── backend ─────────────────────────────────────────────────────────────────


class AudioCPPBackend(TTSBackend):
    """Breeze-TTS-2 through a parent-managed ``audiocpp_server``."""

    id = ENGINE_ID
    display_name = (
        "audio.cpp · Breeze-TTS-2 (native GGUF, en+zh, clone+design; "
        "weights research/non-commercial)"
    )
    supports_voice_design = True
    # The seed travels in the request body; the C++ server's sampler never
    # sees the parent's torch RNG, so /generate must forward it (#3413).
    supports_generation_seed = True
    applies_own_mastering = True  # model-decoded 24 kHz studio output
    # The server payload carries guidance_scale but no step count — explicit
    # num_step 400s instead of silently doing nothing (#3654).
    supports_num_step = False
    gpu_compat = ("cpu",)
    runs_out_of_process = True
    # Same marker SubprocessBackend sets: this engine lives in another OS
    # process. Consumers only branch the matrix label and the self-test
    # route (spawn-and-ping instead of in-process synth) — both correct
    # here; nothing assumes the stdio protocol from it.
    _is_subprocess_isolated = True
    _DEFAULT_SAMPLE_RATE = 24000  # Breeze-TTS-2 native rate
    #: audio.cpp model package this engine serves (bootstrap.ModelPackage).
    #: Resolved lazily so importing this module never imports bootstrap.
    _package_name = "BREEZE"
    #: Dedicated GPU memory below which the routing note warns (GiB).
    _GPU_MIN_VRAM_GB = 6.0
    #: What "holds a model" means for model_lifecycle's inventory and global
    #: unload. The weights live in the managed native server, not in a Python
    #: attribute, so without this the server (up to ~24 GB for Drama 3) was
    #: invisible to Model Settings and survived "Unload all".
    _MODEL_ATTRS = ("_proc",)

    def _server_model_options(self, selection) -> tuple[dict[str, str], dict[str, str]]:
        """``(session_options, default_request_options)`` for server.json.

        Breeze-TTS-2 and dots.tts run on upstream defaults; families with
        memory placement or sampling contracts override this hook.
        """
        return {}, {}

    @classmethod
    def _package(cls):
        from engines.audiocpp import bootstrap

        return getattr(bootstrap, cls._package_name)

    def __init__(self) -> None:
        self._proc: Any | None = None
        self._port: int | None = None
        self._server_model_id: str | None = None
        self._sr = self._DEFAULT_SAMPLE_RATE
        self._lock = threading.RLock()
        self._server_json: Path | None = None
        self._selection = None
        self._device = None
        self._provider = None

    # ── availability ────────────────────────────────────────────────────

    @classmethod
    def is_available(cls) -> tuple[bool, str]:
        from engines.audiocpp import bootstrap

        try:
            bootstrap.resolve_server_binary()
            bootstrap.resolve_model_file(cls._package())
        except RuntimeError as exc:
            return False, str(exc)
        return True, "ready"

    @classmethod
    def runtime_compute_profile(cls, caps) -> dict:
        from dataclasses import replace

        from engines.audiocpp import bootstrap
        from services.engine_routing import low_vram_caveat

        try:
            selection = bootstrap.resolve_compute_selection(caps)
            targets = bootstrap.runtime_targets()
        except RuntimeError as exc:
            return {
                "gpu_compat": cls.gpu_compat,
                "min_vram_gb": 0.0,
                "effective_device": "cpu",
                "routing_status": "unavailable",
                "routing_reason": str(exc),
                "runtime_backend": None,
                "runtime_device_index": None,
                "runtime_device_name": None,
                "runtime_hardware_family": None,
                "runtime_vram_gb": None,
                "runtime_device_verified": False,
            }
        selected = selection.device
        accelerated = selected.target != "cpu"
        min_vram_gb = _device_min_vram_gb(selected, cls._GPU_MIN_VRAM_GB)
        dedicated = min_vram_gb > 0
        reason = selection.fallback_reason
        if accelerated and dedicated and reason is None:
            selected_caps = replace(
                caps,
                device_name=selected.name,
                vram_gb=selection.verified_vram_gb,
            )
            reason = low_vram_caveat(
                selected_caps,
                min_vram_gb,
                family=selected.hardware_family,
                vram_gb=selection.verified_vram_gb,
            )
        status = "accelerated" if accelerated else (
            "cpu_fallback" if selection.fallback_reason else "cpu_only"
        )
        return {
            "gpu_compat": targets,
            "min_vram_gb": min_vram_gb,
            "effective_device": selected.target,
            "routing_status": status,
            "routing_reason": reason,
            "runtime_backend": selected.backend,
            "runtime_device_index": selected.index,
            "runtime_device_name": selected.name,
            "runtime_hardware_family": selected.hardware_family,
            "runtime_vram_gb": selection.verified_vram_gb,
            "runtime_device_verified": selection.verified_vram_gb > 0,
        }

    # ── TTSBackend protocol ─────────────────────────────────────────────

    @property
    def sample_rate(self) -> int:
        return self._sr

    @property
    def supported_languages(self) -> list[str]:
        return ["en", "zh"]

    def model_identity(self) -> str | None:
        from engines.audiocpp import bootstrap

        package = self._package()
        return f"{package.family}/{bootstrap.package_filename(package)}"

    # ── server lifecycle ────────────────────────────────────────────────

    def _base_url(self) -> str:
        return f"http://127.0.0.1:{self._port}"

    def _ensure_loaded(self) -> None:
        """Spawn the server (once) and wait for ``/health``. Idempotent."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._proc = None  # stale handle — respawn below
            from engines.audiocpp import bootstrap

            package = self._package()
            binary = bootstrap.resolve_server_binary()
            selection = bootstrap.resolve_compute_selection()
            model_file = bootstrap.resolve_model_file(package)
            self._port = bootstrap.server_port(package)
            # The random model id is a per-launch challenge. Before sending
            # speech text or a reference path, _verify_server_identity asks
            # /v1/models to prove this is the child configured by this process,
            # not an unrelated listener that pre-bound the loopback port.
            self._server_model_id = f"{package.model_id}-{secrets.token_hex(16)}"
            session_options, request_defaults = self._server_model_options(selection)
            config = build_server_config(
                model_id=self._server_model_id,
                family=package.family,
                model_path=str(model_file),
                port=self._port,
                backend=selection.device.backend,
                device=selection.device.index,
                execution_target=selection.device.target,
                session_options=session_options,
                default_request_options=request_defaults,
            )
            self._selection = selection
            self._device = selection.device.target
            self._provider = selection.device.backend
            from core.config import DATA_DIR

            workdir = Path(str(DATA_DIR)) / package.workdir
            workdir.mkdir(parents=True, exist_ok=True)
            self._server_json = workdir / "server.json"
            flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
            config_fd = os.open(self._server_json, flags, 0o600)
            try:
                if os.name != "nt":
                    os.fchmod(config_fd, 0o600)
                with os.fdopen(config_fd, "w", encoding="utf-8") as config_fh:
                    config_fd = -1
                    json.dump(config, config_fh, indent=2)
            finally:
                if config_fd >= 0:
                    os.close(config_fd)
            log_path = workdir / "server.log"
            logger.info(
                "audio.cpp: starting %s (backend=%s, device=%d, port=%d, model=%s)",
                binary.name, selection.device.backend, selection.device.index,
                self._port, model_file.name,
            )
            with open(log_path, "ab") as log_fh:
                self._proc = spawn_owned(
                    [str(binary), "--config", str(self._server_json)],
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    stdin=subprocess.DEVNULL,
                )
            atexit.register(self._terminate_server)
            self._wait_for_health()

    def _wait_for_health(self) -> None:
        if self._proc is None or self._port is None:
            raise RuntimeError("managed audio.cpp server was not started")
        deadline = time.monotonic() + _HEALTH_TIMEOUT_S
        last_err = "unknown"
        url = self._base_url() + "/health"
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    "audiocpp_server exited during startup "
                    f"(code {self._proc.returncode}). See the server log next "
                    "to server.json under the app data audiocpp/ directory — "
                    "the managed port may already be in use."
                )
            try:
                # ``url`` is always the hard-coded loopback host plus a
                # validated integer port; arbitrary schemes are impossible.
                with urllib.request.urlopen(url, timeout=5) as resp:  # nosec B310
                    if resp.status == 200:
                        self._verify_server_identity()
                        if self._proc.poll() is None:
                            logger.info(
                                "audio.cpp: managed server is healthy on loopback"
                            )
                            return
                    last_err = f"HTTP {resp.status}"
            except Exception as exc:  # noqa: BLE001 — still starting; retry
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(1.0)
        self._terminate_server()
        raise RuntimeError(
            f"audiocpp_server did not become healthy within "
            f"{_HEALTH_TIMEOUT_S:.0f}s (last: {last_err})."
        )

    def _get_json(self, path: str, timeout: float = 5.0) -> dict:
        """GET one loopback JSON endpoint without sending request content."""
        if self._port is None:
            raise RuntimeError("managed audio.cpp server port is missing")
        req = urllib.request.Request(self._base_url() + path, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
            obj = json.loads(resp.read().decode("utf-8"))
        if not isinstance(obj, dict):
            raise TypeError("audio.cpp returned an invalid JSON response")
        return obj

    def _verify_server_identity(self) -> None:
        """Prove the loopback listener owns this launch's random model id."""
        if self._proc is None or self._proc.poll() is not None:
            raise RuntimeError("managed audio.cpp server is not running")
        expected = self._server_model_id
        if not expected:
            raise RuntimeError("managed audio.cpp server identity is missing")
        obj = self._get_json("/v1/models")
        data = obj.get("data", [])
        if not isinstance(data, list):
            raise TypeError("managed audio.cpp server identity is invalid")
        model_ids = {
            item.get("id") for item in data
            if isinstance(item, dict)
        }
        if expected not in model_ids or self._proc.poll() is not None:
            raise RuntimeError(
                "loopback listener did not prove managed audio.cpp ownership"
            )

    def _post_json(self, path: str, payload: dict, timeout: float) -> dict:
        """Verify child ownership, then POST JSON to the managed server."""
        if self._port is None:
            raise RuntimeError("managed audio.cpp server port is missing")
        self._verify_server_identity()
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            self._base_url() + path,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            # ``req`` targets only ``_base_url()`` (127.0.0.1 + validated
            # integer port), never a caller-provided URL.
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # nosec B310
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError(
                f"audio.cpp {path} failed (HTTP {exc.code}): {detail}"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError("audio.cpp request timed out") from exc
            raise

    def _terminate_server(self) -> None:
        proc, self._proc = self._proc, None
        self._server_model_id = None
        if proc is None:
            return
        try:
            proc.terminate()
            proc.wait(timeout=_TERMINATE_GRACE_S)
        except Exception:  # noqa: BLE001 — kill as last resort, never raise
            try:
                proc.kill()
                proc.wait(timeout=_TERMINATE_KILL_S)
            except Exception as exc:  # noqa: BLE001 — process is already failing
                logger.debug("audio.cpp: final server kill failed: %s", exc)

    # ── generate ────────────────────────────────────────────────────────

    def _request_options(self, kw: dict, ref_audio) -> tuple[str | None, float]:
        """``(instructions, guidance_scale)`` for one Breeze-TTS-2 request."""
        # Voice design: our `description=` (no ref) and voice direction
        # (`instruct=` + ref) both ride the server's `instructions` field —
        # verified spelling against app/server/runtime.cpp.
        instruct = kw.get("instruct") or kw.get("description") or None

        language = kw.get("language")
        # Same resolution as the language check, so "Chinese (Simplified)"
        # or "zh-CN" is recognised as Chinese rather than logged as ignored.
        if isinstance(language, str) and self._normalize_language_code(language) not in {
            None, "en", "zh",
        }:
            logger.info(
                "audio.cpp (Breeze-TTS-2) is en+zh only; ignoring "
                "language=%r.", language,
            )
        return instruct, kw.get("guidance_scale", 1.0)

    def generate(self, text: str, **kw) -> torch.Tensor:
        self._check_language(kw.get("language"))
        import torch
        from services.model_manager import (
            GENERATE_PROGRESS_GRACE_S,
            generate_timeout_s,
            report_generate_progress,
        )

        if not text or not text.strip():
            raise TTSInputError(
                "audio.cpp: the input contains no speakable text — "
                "send at least one word."
            )
        ref_audio = kw.get("ref_audio")
        ref_text = kw.get("ref_text")
        if ref_text and not ref_audio:
            logger.info(
                "audio.cpp: ref_text supplied without ref_audio; ignoring."
            )
            ref_text = None

        instruct, guidance_scale = self._request_options(kw, ref_audio)
        if kw.get("speed", 1.0) != 1.0:
            logger.info("audio.cpp: speed is not supported; ignoring.")

        request_started = time.monotonic()
        with self._lock:
            self._ensure_loaded()
            selected = self._selection.device if self._selection else None
            min_vram_gb = _device_min_vram_gb(selected, self._GPU_MIN_VRAM_GB)
            request_budget = generate_timeout_s(
                text,
                execution_device=selected.target if selected else "cpu",
                min_vram_gb=min_vram_gb,
                hardware_family=selected.hardware_family if selected else None,
                vram_gb=self._selection.verified_vram_gb
                if self._selection else 0.0,
            )
            if not self._server_model_id:
                raise RuntimeError("managed audio.cpp server identity is missing")
            payload = build_speech_payload(
                model_id=self._server_model_id,
                text=text,
                ref_audio=str(ref_audio) if ref_audio else None,
                ref_text=ref_text,
                instructions=instruct,
                guidance_scale=guidance_scale,
                seed=kw.get("seed"),
            )
            # Device discovery and server startup can consume part of the soft
            # budget. This fresh synthesis lease gives the lazy model load and
            # request a bounded window. The inner request always expires early
            # enough to reap the owned server before the outer guard abandons us.
            report_generate_progress()
            soft_remaining = request_budget - (time.monotonic() - request_started)
            timeout = (
                max(soft_remaining, GENERATE_PROGRESS_GRACE_S)
                - _GENERATE_TIMEOUT_MARGIN_S
            )
            if timeout <= 0:
                self._terminate_server()
                raise TimeoutError(
                    "audio.cpp startup exhausted the generation time budget"
                )
            try:
                obj = self._post_json(
                    "/v1/audio/speech", payload, timeout=timeout,
                )
            except TimeoutError:
                self._terminate_server()
                raise RuntimeError(
                    "audio.cpp generation timed out; its managed server was reset"
                ) from None
        sr, wav_np = decode_speech_json(obj)
        self._sr = sr
        wav = torch.from_numpy(wav_np).float()
        if wav.ndim == 0:
            raise RuntimeError("audio.cpp produced empty audio")
        return wav.unsqueeze(0)

    # ── lifecycle ───────────────────────────────────────────────────────

    def unload(self) -> None:
        """Free the model server-side, then stop it. Idempotent."""
        with self._lock:
            if self._port is not None and self._proc is not None \
                    and self._proc.poll() is None:
                try:
                    self._post_json("/v1/tasks/unload_all_models", {}, timeout=30)
                except Exception as exc:  # noqa: BLE001 — best effort
                    logger.warning("audio.cpp: server unload failed: %s", exc)
            self._port = None
            self._terminate_server()
        super().unload()


#: Engine id of the dots.tts package (#2665).
DOTS_ENGINE_ID = "audiocpp-dots"


class AudioCPPDotsBackend(AudioCPPBackend):
    """dots.tts SOAR through the same managed ``audiocpp_server`` runtime.

    The pinned audio.cpp release runs the ``dots_tts`` family natively on
    Windows, macOS and Linux, so this is dots.tts without the Python stack the
    ``dots-tts`` engine needs (which has no Windows install path). Zero-shot
    voice cloning only: ``instructions`` belong to the separate Edit package,
    so no voice design is offered and none is sent.
    """

    id = DOTS_ENGINE_ID
    display_name = "audio.cpp · dots.tts (native GGUF, multilingual voice cloning; Apache-2.0)"
    supports_voice_design = False
    _package_name = "DOTS"
    #: dots.tts SOAR's vocoder emits 48 kHz (checkpoint ``vocoder.sample_rate``,
    #: as in ``engines.dots_tts``). ``sample_rate`` is read before the first
    #: generate sets ``_sr``, so the default must already be the real rate.
    _DEFAULT_SAMPLE_RATE = 48000
    #: Upstream default for dots.tts SOAR (``model_specs`` guidance_scale).
    _DEFAULT_GUIDANCE_SCALE = 1.2
    # _request_options always returns the upstream default — caller-supplied
    # knobs never reach the server, so explicit values 400 (#3654).
    supports_num_step = False
    supports_guidance_scale = False

    @property
    def supported_languages(self) -> list[str]:
        # Multilingual: the model reads the language from the text.
        return ["multi"]

    def _request_options(self, kw: dict, ref_audio) -> tuple[str | None, float]:
        if kw.get("instruct") or kw.get("description"):
            logger.info("audio.cpp dots.tts: voice design is not supported; ignoring.")
        # The shared guidance control is calibrated for OmniVoice (default
        # 2.0); dots.tts is tuned for its own upstream default instead.
        return None, self._DEFAULT_GUIDANCE_SCALE


#: Engine id of the Fish Audio Drama 3 package (#3129).
DRAMA3_ENGINE_ID = "audiocpp-drama3"

#: Drama 3 has 40 routed-expert layers; offloading all of them keeps only the
#: dense backbone, audio tower and codec on the GPU.
_DRAMA3_EXPERT_LAYERS = 40
#: Context the converter validated with (tokens of text + reference + speech).
_DRAMA3_DEFAULT_CONTEXT = 8192


def drama3_cpu_expert_layers(vram_gb: float) -> int:
    """Routed-expert layers to keep on the CPU for ``vram_gb`` of GPU memory.

    Starting points from the audio.cpp ``fish_drama3`` guide for the default
    Q4_K-experts package (24 layers at 16 GB, 4 at 24 GB). A 46 GB A40 runs it
    fully resident at ~22.3 GB peak with an 8192-token context, so 32 GB and
    up offloads nothing. Unknown memory (0) offloads everything: slower, but
    it cannot exhaust a small card.
    """
    if vram_gb >= 32:
        return 0
    if vram_gb >= 22:
        return 4
    if vram_gb >= 14:
        return 24
    return _DRAMA3_EXPERT_LAYERS


#: Director taxonomy words (services.director) → Drama 3 inline tags. Only
#: tags that passed scripts/drama3_tag_test.py are used: every one kept all
#: words of a Portuguese line, with no runaway reaction, across two seeds.
_DRAMA3_NONVERBAL = {"laughing": "[laughs]", "sighing": "[sighs]"}
#: Delivery/emotion, highest priority first: one is applied per line, so a
#: whisper is never also "excited" and lines are not over-acted.
_DRAMA3_DELIVERY = (
    ("whispered", "[whispering]"),
    ("shouting", "[shouting]"),
    ("announcing", "[shouting]"),
    ("projected", "[shouting]"),
    ("angry", "[angry]"),
    ("sad", "[sad]"),
    ("surprised", "[surprised]"),
    ("sarcastic", "[sarcastic]"),
    ("excited", "[excited]"),
    ("frantic", "[excited]"),
    ("urgent", "[excited]"),
    ("energetic", "[excited]"),
    ("happy", "[happy]"),
)
_TAG_RE = re.compile(r"\[[a-z][a-z _-]{1,30}\]", re.IGNORECASE)


#: Emotions whose voicing depends on intent/intensity (see _nuanced_tag).
_NUANCED = {"angry", "sad", "fearful", "surprised"}


def _nuanced_tag(words: set[str]) -> tuple[bool, str | None]:
    """(handled, tag) for emotions that need intent/intensity.

    Measured with scripts/drama3_tag_test.py --set nuance (emotion2vec on the
    renders): Drama 3 does not grade anger — [slightly angry], [mock angry],
    [playfully angry] and [very angry] all render as full anger — while
    [teasing] turns an angry line into good-natured needling (happy 0.98,
    angry 0.00) and an angry *text* already reads angry with no tag (0.95).
    So performed anger becomes [teasing], light anger gets no tag, and only
    sincere medium/strong anger gets [angry].
    """
    intent = next((w for w in ("playful", "teasing", "sarcastic", "sincere") if w in words), None)
    light = "light" in words
    if "angry" in words:
        if intent in ("playful", "teasing"):
            return True, "[teasing]"
        if intent == "sarcastic":
            return True, "[sarcastic]"
        return True, None if light else "[angry]"
    for emotion in ("sad", "fearful", "surprised"):
        if emotion in words:
            if intent in ("playful", "teasing"):
                return True, "[playful]"
            if intent == "sarcastic":
                return True, "[sarcastic]"
            if light or emotion == "fearful":  # [fearful] was never validated
                return True, None
            return True, f"[{emotion}]"
    return False, None


def drama3_tags(instruct: str | None) -> list[str]:
    """Inline tags for a line from its direction words (at most two:
    one non-verbal sound, then one delivery/emotion)."""
    words = {w.strip().lower() for w in re.split(r"[,;/]", instruct or "") if w.strip()}
    tags = [tag for word, tag in _DRAMA3_NONVERBAL.items() if word in words][:1]
    # Whisper/shout are physical deliveries and win over any emotion.
    for word, tag in _DRAMA3_DELIVERY[:4]:
        if word in words:
            return tags + [tag]
    if words & _NUANCED:
        _handled, tag = _nuanced_tag(words)
        return tags + ([tag] if tag else [])
    for word, tag in _DRAMA3_DELIVERY:
        if word in words:
            tags.append(tag)
            break
    return tags


#: Target dialect (BCP-47, lower case) → accent tag. A clone of an English
#: speaker reads Portuguese with that speaker's American accent whatever the
#: seed; the tag gives it a Brazilian one and keeps every word
#: (scripts/drama3_tag_test.py --set accent, 2-chairs comedian, two seeds).
_DRAMA3_ACCENT = {"pt-br": "[Brazilian accent]"}


def drama3_accent_tag(dialect: str | None) -> str | None:
    return _DRAMA3_ACCENT.get((dialect or "").strip().replace("_", "-").lower())


def apply_drama3_tags(text: str, instruct: str | None, dialect: str | None = None) -> str:
    """Prefix the line with its tags unless the text already carries tags
    (hand-placed ones, e.g. a ``[laughs]`` mid-sentence, win). The dialect's
    accent tag always leads, hand-placed tags or not."""
    tagged = text
    if not _TAG_RE.search(text or ""):
        tags = drama3_tags(instruct)
        tagged = f"{' '.join(tags)} {text}" if tags else text
    accent = drama3_accent_tag(dialect)
    if accent and accent.lower() not in (text or "").lower():
        tagged = f"{accent} {tagged}"
    return tagged


def _env_int(name: str, *, minimum: int, maximum: int) -> int | None:
    """Validated integer env override, or None when unset/invalid."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        logger.warning("Ignoring %s=%r: not an integer.", name, raw)
        return None
    if not minimum <= value <= maximum:
        logger.warning("Ignoring %s=%r: outside %d-%d.", name, raw, minimum, maximum)
        return None
    return value


class AudioCPPDrama3Backend(AudioCPPBackend):
    """Fish Audio Drama 3 (``fish_drama3``) on the managed audio.cpp runtime.

    A 40-layer hybrid attention/MoE model (256 experts, 8 active) with the
    Fish DAC codec: expressive multilingual speech and zero-shot cloning from a
    reference clip plus its transcript. The default Q4_K package is ~23 GB on
    disk; on GPUs below 32 GB its routed experts are partly offloaded to system
    RAM (``fish_drama3.cpu_expert_layers``), trading speed for fit.

    Built with Fish Audio. Weights: Fish Audio Community License 1.0 — free for
    research/non-commercial use, commercial use only under USD 500k annual
    revenue, never as a self-serve hosted TTS service, and cloning a real
    person's voice needs their consent.
    """

    id = DRAMA3_ENGINE_ID
    display_name = (
        "audio.cpp · Fish Audio Drama 3 (native GGUF, multilingual voice "
        "cloning; ~23 GB; Fish Audio Community License — built with Fish Audio)"
    )
    supports_voice_design = False
    _package_name = "DRAMA3"
    #: Fish DAC decodes at 44.1 kHz (verified on the pinned V2 package).
    _DEFAULT_SAMPLE_RATE = 44100
    #: Below this the default package needs expert offload to fit.
    _GPU_MIN_VRAM_GB = 16.0
    # Drama 3 samples with temperature/top-p/top-k, not classifier-free
    # guidance, and has no step count: explicit knobs 400 instead of no-ops.
    supports_num_step = False
    supports_guidance_scale = False
    # Independent draws of one clone flip accent line to line (pt-BR ↔ pt-PT
    # heard on the 2-chairs dub); one seed per speaker keeps them aligned.
    seeds_cloned_speakers = True
    # The target dialect becomes an accent tag (see drama3_accent_tag).
    accepts_dialect = True
    # 7 of 8 lines of a Drama 3 dub carried 0.3-0.9 s of voiced audio after
    # their last word, heard as English word endings (#3129).
    trims_generated_tail = True

    @property
    def supported_languages(self) -> list[str]:
        # The model card declares "auto": language follows the text.
        return ["multi"]

    def _request_options(self, kw: dict, ref_audio) -> tuple[str | None, None]:
        # Directions are voiced through inline tags (see generate); Drama 3
        # has no instruction field and no voice-design mode.
        return None, None

    def generate(self, text: str, **kw):
        """Voice the line's direction (emotion, whisper, laugh…) as inline
        Drama 3 tags. Free-form voice design text is not a direction and is
        not converted. A ``dialect`` with a known accent tag (pt-BR) adds it."""
        if kw.get("description") and not kw.get("ref_audio"):
            logger.info("audio.cpp Drama 3: voice design is not supported; ignoring the description.")
        tagged = apply_drama3_tags(text, kw.get("instruct"), kw.pop("dialect", None))
        if tagged != text:
            logger.info("audio.cpp Drama 3: delivery tags %s", tagged[: len(tagged) - len(text)].strip())
        return super().generate(tagged, **kw)

    def _server_model_options(self, selection) -> tuple[dict[str, str], dict[str, str]]:
        device = selection.device if selection else None
        session: dict[str, str] = {
            "fish_drama3.context_length": str(
                _env_int(
                    "OMNIVOICE_AUDIOCPP_DRAMA3_CONTEXT",
                    minimum=1024, maximum=65536,
                ) or _DRAMA3_DEFAULT_CONTEXT
            ),
        }
        if device is not None and device.target != "cpu":
            layers = _env_int(
                "OMNIVOICE_AUDIOCPP_DRAMA3_CPU_EXPERT_LAYERS",
                minimum=0, maximum=_DRAMA3_EXPERT_LAYERS,
            )
            if layers is None:
                layers = drama3_cpu_expert_layers(
                    selection.verified_vram_gb if selection else 0.0
                )
            session["fish_drama3.cpu_expert_layers"] = str(layers)
            # Opt-in fused CUDA path; it can change sampled audio, so the
            # validated host-sampling default stays unless asked for.
            if (
                device.backend == "cuda"
                and os.environ.get("OMNIVOICE_AUDIOCPP_DRAMA3_CUDA_PERF", "").strip() == "1"
            ):
                session["fish_drama3.perf_mode"] = "cuda_perf"
        logger.info("audio.cpp Drama 3 session options: %s", session)
        return session, {}


__all__ = [
    "DOTS_ENGINE_ID",
    "DRAMA3_ENGINE_ID",
    "ENGINE_ID",
    "AudioCPPBackend",
    "AudioCPPDotsBackend",
    "AudioCPPDrama3Backend",
    "drama3_cpu_expert_layers",
    "build_server_config",
    "build_speech_payload",
    "decode_speech_json",
]
