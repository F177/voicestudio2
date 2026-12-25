"""Crowd-aware dialogue separation for dubbing (RoFormer chain).

Demucs (``htdemucs --two-stems vocals``) splits *voice* from *music*. Audience
laughter, applause and shouts are human sounds, so they land in the vocal stem
— and a dub that replaces the vocal stem deletes them. Stand-up, live shows and
talk shows lose their audience entirely.

This chain keeps the audience in the background instead:

1. BS-RoFormer (vocals/instrumental) — cleaner voice/music split than htdemucs.
2. Mel-RoFormer Crowd on the vocal stem — pulls laughter/applause/cheering out
   of the voice.

    vocals.wav    = speech only            (ASR, cloning references, emotion)
    no_vocals.wav = instrumental + crowd   (kept under the dub)

It runs the ``audio-separator`` CLI from its own virtualenv (its ONNX/torch pins
are not the app's), selected with ``OMNIVOICE_SEPARATOR=roformer_crowd`` and
``OMNIVOICE_AUDIO_SEPARATOR_BIN``. Any failure raises, and the caller falls back
to the existing Demucs ladder, so the default path is unchanged.
"""
from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

MODE_ENV = "OMNIVOICE_SEPARATOR"
BIN_ENV = "OMNIVOICE_AUDIO_SEPARATOR_BIN"
MODEL_DIR_ENV = "OMNIVOICE_AUDIO_SEPARATOR_MODELS"
ROFORMER_CROWD = "roformer_crowd"

#: Stage 1: vocals vs instrumental (viperx BS-RoFormer, ~12.98 dB vocal SDR).
VOCALS_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
#: Stage 2: crowd vs everything else, run on the stage-1 vocals.
CROWD_MODEL = "mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144.ckpt"
#: Stage 3 (optional): reverb-free speech for clone references only, so the
#: clone is studio-dry and the mix adds the room back under control.
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"

STEP_TIMEOUT_S = 1800.0


@dataclass(frozen=True)
class SeparationPlan:
    binary: str
    model_dir: str | None


def selected_plan() -> SeparationPlan | None:
    """The configured RoFormer chain, or None for the default Demucs path."""
    if os.environ.get(MODE_ENV, "").strip().lower() != ROFORMER_CROWD:
        return None
    binary = os.environ.get(BIN_ENV, "").strip() or shutil.which("audio-separator") or ""
    if not binary or not os.path.isfile(binary):
        raise RuntimeError(
            f"{MODE_ENV}={ROFORMER_CROWD} needs the audio-separator CLI: set {BIN_ENV} "
            "to its path (see docs/dubbing/separation.md)."
        )
    return SeparationPlan(binary=binary, model_dir=os.environ.get(MODEL_DIR_ENV, "").strip() or None)


def separator_cmd(plan: SeparationPlan, audio_in: str, model: str, out_dir: str) -> list[str]:
    cmd = [plan.binary, audio_in, "-m", model, "--output_dir", out_dir, "--output_format", "WAV"]
    if plan.model_dir:
        cmd += ["--model_file_dir", plan.model_dir]
    return cmd


def _stem(out_dir: str, *names: str) -> Path:
    """The output file whose ``(Stem)`` tag matches one of ``names``."""
    files = sorted(Path(out_dir).glob("*.wav"))
    for name in names:
        for path in files:
            if f"({name.lower()})" in path.name.lower():
                return path
    raise RuntimeError(f"separator produced no {'/'.join(names)} stem in {[f.name for f in files]}")


def stage1_stems(out_dir: str) -> tuple[Path, Path]:
    return _stem(out_dir, "Vocals"), _stem(out_dir, "Instrumental")


def stage2_stems(out_dir: str) -> tuple[Path, Path]:
    """(speech, crowd) from the crowd model run on the vocal stem."""
    crowd = _stem(out_dir, "Crowd")
    files = [p for p in sorted(Path(out_dir).glob("*.wav")) if p != crowd]
    if not files:
        raise RuntimeError("crowd separation produced no speech stem")
    return files[0], crowd


def stage3_dry_stem(out_dir: str) -> Path:
    """The reverb-free speech from the de-reverb model."""
    return _stem(out_dir, "noreverb", "No Reverb", "dry")


def write_stems(speech: Path, instrumental: Path, crowd: Path, vocals_out: str, background_out: str) -> dict:
    """Write the job's two stems: speech, and instrumental + crowd summed."""
    import numpy as np
    import soundfile as sf

    music, sr = sf.read(str(instrumental), dtype="float32", always_2d=True)
    audience, sr2 = sf.read(str(crowd), dtype="float32", always_2d=True)
    if sr2 != sr:
        raise RuntimeError(f"stem sample rates differ ({sr} vs {sr2})")
    n = min(len(music), len(audience))
    channels = max(music.shape[1], audience.shape[1])
    if music.shape[1] != channels:
        music = np.repeat(music, channels, axis=1)
    if audience.shape[1] != channels:
        audience = np.repeat(audience, channels, axis=1)
    background = music[:n] + audience[:n]
    peak = float(np.max(np.abs(background))) if n else 0.0
    if peak > 0.999:
        background /= peak / 0.999
    tmp_bg = background_out + ".tmp.wav"
    sf.write(tmp_bg, background, sr, subtype="PCM_16")
    os.replace(tmp_bg, background_out)
    tmp_voc = vocals_out + ".tmp.wav"
    shutil.copyfile(speech, tmp_voc)
    os.replace(tmp_voc, vocals_out)

    def rms_db(x):
        return round(float(10 * np.log10(np.mean(x ** 2) + 1e-12)), 1)

    return {"instrumental_db": rms_db(music[:n]), "crowd_db": rms_db(audience[:n]),
            "background_db": rms_db(background)}
