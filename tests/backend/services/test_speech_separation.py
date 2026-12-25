"""Crowd-aware dialogue separation keeps the audience in the background.

Demucs puts laughter and applause in the vocal stem, so a dub that replaces
the vocals deletes the audience. The RoFormer chain writes speech-only vocals
and instrumental + crowd as background; it is opt-in and falls back to Demucs.
"""
from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from services import speech_separation as ss


@pytest.fixture(autouse=True)
def scrub_env(monkeypatch):
    for var in (ss.MODE_ENV, ss.BIN_ENV, ss.MODEL_DIR_ENV):
        monkeypatch.delenv(var, raising=False)


def test_default_path_is_demucs():
    assert ss.selected_plan() is None


def test_roformer_mode_needs_the_cli(monkeypatch):
    monkeypatch.setenv(ss.MODE_ENV, "roformer_crowd")
    monkeypatch.setattr(ss.shutil, "which", lambda _name: None)
    with pytest.raises(RuntimeError, match=ss.BIN_ENV):
        ss.selected_plan()


def test_roformer_plan_and_command(monkeypatch, tmp_path):
    cli = tmp_path / "audio-separator"
    cli.write_text("#!/bin/sh\n")
    monkeypatch.setenv(ss.MODE_ENV, "ROFORMER_CROWD")
    monkeypatch.setenv(ss.BIN_ENV, str(cli))
    monkeypatch.setenv(ss.MODEL_DIR_ENV, "/models")
    plan = ss.selected_plan()
    assert plan == ss.SeparationPlan(binary=str(cli), model_dir="/models")
    assert ss.separator_cmd(plan, "in.wav", ss.CROWD_MODEL, "out") == [
        str(cli), "in.wav", "-m", ss.CROWD_MODEL, "--output_dir", "out",
        "--output_format", "WAV", "--model_file_dir", "/models",
    ]


def _write(path, data, sr=44100):
    sf.write(str(path), data, sr, subtype="FLOAT")
    return path


def test_stems_are_found_by_their_tags(tmp_path):
    s1 = tmp_path / "s1"
    s1.mkdir()
    _write(s1 / "audio_(Vocals)_model_bs_roformer.wav", np.zeros(10, dtype="float32"))
    _write(s1 / "audio_(Instrumental)_model_bs_roformer.wav", np.zeros(10, dtype="float32"))
    vocals, inst = ss.stage1_stems(str(s1))
    assert "(Vocals)" in vocals.name and "(Instrumental)" in inst.name

    s2 = tmp_path / "s2"
    s2.mkdir()
    _write(s2 / "voc_(crowd)_mel_band_roformer_crowd.wav", np.zeros(10, dtype="float32"))
    _write(s2 / "voc_(other)_mel_band_roformer_crowd.wav", np.zeros(10, dtype="float32"))
    speech, crowd = ss.stage2_stems(str(s2))
    assert "(crowd)" in crowd.name and "(other)" in speech.name


def test_dereverb_stem_is_the_dry_one(tmp_path):
    _write(tmp_path / "vocals_(reverb)_dereverb_mel_band_roformer.wav", np.zeros(10, dtype="float32"))
    _write(tmp_path / "vocals_(noreverb)_dereverb_mel_band_roformer.wav", np.zeros(10, dtype="float32"))
    assert "(noreverb)" in ss.stage3_dry_stem(str(tmp_path)).name


def test_missing_stem_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match="Crowd"):
        ss.stage2_stems(str(tmp_path))


def test_background_keeps_the_audience(tmp_path):
    """The crowd stem is summed into the background, never dropped."""
    sr, n = 44100, 44100
    t = np.arange(n) / sr
    music = np.stack([0.1 * np.sin(2 * np.pi * 220 * t)] * 2, axis=1).astype("float32")
    laughter = (0.2 * np.random.default_rng(1).standard_normal(n)).astype("float32")
    speech = (0.3 * np.sin(2 * np.pi * 150 * t)).astype("float32")
    inst = _write(tmp_path / "x_(Instrumental).wav", music)
    crowd = _write(tmp_path / "v_(Crowd).wav", laughter)  # mono: upmixed to the music's channels
    spk = _write(tmp_path / "v_(Other).wav", speech)
    vocals_out, bg_out = tmp_path / "vocals.wav", tmp_path / "no_vocals.wav"

    stats = ss.write_stems(spk, inst, crowd, str(vocals_out), str(bg_out))

    bg, sr_bg = sf.read(str(bg_out), dtype="float32", always_2d=True)
    assert sr_bg == sr and bg.shape == (n, 2)
    expected = music + laughter[:, None]
    assert np.allclose(bg, expected, atol=1e-3)
    voc, _ = sf.read(str(vocals_out), dtype="float32")
    assert np.allclose(voc, speech, atol=1e-6)
    assert stats["crowd_db"] > stats["instrumental_db"]  # louder audience than music here
    assert not (tmp_path / "no_vocals.wav.tmp.wav").exists()


def test_background_is_limited_not_clipped(tmp_path):
    loud = np.full((100, 2), 0.8, dtype="float32")
    inst = _write(tmp_path / "a_(Instrumental).wav", loud)
    crowd = _write(tmp_path / "b_(Crowd).wav", loud)
    spk = _write(tmp_path / "b_(Other).wav", np.zeros(100, dtype="float32"))
    ss.write_stems(spk, inst, crowd, str(tmp_path / "v.wav"), str(tmp_path / "bg.wav"))
    bg, _ = sf.read(str(tmp_path / "bg.wav"), dtype="float32")
    assert np.max(np.abs(bg)) <= 1.0
