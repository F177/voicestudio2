"""Probe which Fish Audio Drama 3 inline tags are safe for dubbing.

Generates one Portuguese line per tag with the audio.cpp CLI (cloned voice),
then measures duration and loudness and transcribes each take with
faster-whisper to catch dropped words or runaway reactions. Writes the WAVs,
results.json and a summary to --out.

  .venv/bin/python scripts/drama3_tag_test.py --cli <audiocpp_cli> --model <gguf> \
      --ref <wav> --ref-text "<transcript>" --out /workspace/tag_test

``--set accent`` is for the pt-BR/pt-PT flip heard when cloning (#3129):
each variant renders a short four-line pt-BR scene and joins it into one
``scene_<variant>_s<seed>.wav`` to listen to (ASR cannot tell the accents
apart). ``random_seeds`` re-draws every line (the old dub behaviour),
``fixed_seed`` keeps one seed per speaker (the new one), the tag variants ask
for the accent, and with ``--anchor-ref``/``--anchor-text`` a pt-BR take you
liked becomes the voice reference (``anchor``). Dropping the reference's
transcript is not an option: Drama 3 refuses a reference without it.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

LINE = "Eu não acredito que você fez isso comigo de novo, cara."
TAGS = {
    "none": LINE,
    "excited": "[excited] " + LINE,
    "happy": "[happy] " + LINE,
    "sad": "[sad] " + LINE,
    "angry": "[angry] " + LINE,
    "surprised": "[surprised] " + LINE,
    "whispering": "[whispering] " + LINE,
    "shouting": "[shouting] " + LINE,
    "sarcastic": "[sarcastic] " + LINE,
    "laughs_mid": "Eu não acredito [laughs] que você fez isso comigo de novo, cara.",
    "laughs_start": "[laughs] " + LINE,
    "sighs_start": "[sighs] " + LINE,
}


#: Nuance probe: does Drama 3 grade intensity and intent, or only know the
#: basic emotion words? (`--set nuance`)
NUANCE_LINE = "Para com isso, cara, você tá me deixando maluco com essa história."
NUANCE_TAGS = {
    "none": NUANCE_LINE,
    "angry": "[angry] " + NUANCE_LINE,
    "very_angry": "[very angry] " + NUANCE_LINE,
    "slightly_angry": "[slightly angry] " + NUANCE_LINE,
    "slightly_annoyed": "[slightly annoyed] " + NUANCE_LINE,
    "playfully_angry": "[playfully angry] " + NUANCE_LINE,
    "mock_angry": "[mock angry] " + NUANCE_LINE,
    "teasing": "[teasing] " + NUANCE_LINE,
    "playful": "[playful] " + NUANCE_LINE,
    "joking": "[joking] " + NUANCE_LINE,
    "amused": "[amused] " + NUANCE_LINE,
    "happy": "[happy] " + NUANCE_LINE,
}


#: Accent probe (`--set accent`): colloquial pt-BR lines dense in the sounds
#: where the accents split — "de"/"te" (dji/tchi), unstressed vowels, final s.
ACCENT_SCENE = [
    "Cara, você tem que ver o que aconteceu ontem de noite.",
    "A gente tava saindo do teatro e todo mundo começou a rir.",
    "Eu juro que não sabia de nada, de verdade.",
    "Então tá, depois a gente conversa direito sobre isso.",
]
#: variant → (text prefix, fresh seed per line?, keep the reference transcript?)
ACCENT_VARIANTS = {
    "random_seeds": ("", True, True),
    "fixed_seed": ("", False, True),
    "tag_brazilian_accent": ("[Brazilian accent] ", False, True),
    "tag_brazilian_portuguese": ("[Brazilian Portuguese] ", False, True),
    "tag_sotaque_carioca": ("[sotaque carioca] ", False, True),
}


def render(args, text: str, seed: int, wav: Path, *, ref: str, ref_text: str | None) -> dict:
    """One take through the audio.cpp CLI (skipped when already on disk)."""
    if wav.exists() and wav.stat().st_size > 1000:
        return {"ok": True, "limit": False}
    cmd = [args.cli, "--task", "tts", "--family", "fish_drama3", "--backend", "cuda",
           "--mode", "offline", "--model", args.model, "--voice-ref", ref]
    if ref_text:
        cmd += ["--reference-text", ref_text]
    cmd += ["--text", text, "--seed", str(seed), "--max-tokens", "1024",
            "--session-option", "fish_drama3.context_length=8192", "--out", str(wav)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    ok = proc.returncode == 0 and wav.exists()
    if not ok:
        print("  failed:", proc.stderr[-300:])
    return {"ok": ok, "limit": "\"reached_limit\":true" in proc.stdout}


def accent_main(args) -> int:
    variants = dict(ACCENT_VARIANTS)
    if args.anchor_ref:
        variants["anchor"] = ("", False, True)
    if args.variants:
        unknown = set(args.variants) - set(variants)
        if unknown:
            raise SystemExit(f"unknown variants: {sorted(unknown)}; have {sorted(variants)}")
        variants = {k: v for k, v in variants.items() if k in args.variants}
    rows = []
    for name, (prefix, per_line, keep_text) in variants.items():
        ref, ref_text = args.ref, args.ref_text
        if name == "anchor":
            ref, ref_text = args.anchor_ref, args.anchor_text
        for seed in args.seeds:
            parts, sr = [], None
            for i, line in enumerate(ACCENT_SCENE):
                line_seed = seed + 1000 * i if per_line else seed
                wav = args.out / f"{name}_s{seed}_l{i}.wav"
                res = render(args, prefix + line, line_seed, wav, ref=ref,
                             ref_text=ref_text if keep_text else None)
                rows.append({"variant": name, "seed": seed, "line": i, "text": line,
                             "wav": wav.name, **res})
                print(name, seed, i, "ok" if res["ok"] else "FAILED")
                if res["ok"]:
                    audio, sr = sf.read(wav, dtype="float32", always_2d=False)
                    parts.append(audio.mean(axis=1) if audio.ndim > 1 else audio)
            if parts and sr:
                gap = np.zeros(int(0.5 * sr), dtype=np.float32)
                scene = np.concatenate([x for part in parts for x in (part, gap)])
                sf.write(args.out / f"scene_{name}_s{seed}.wav", scene, sr)
    (args.out / "accent.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
    print(f"Listen to {args.out}/scene_*.wav; a line that sounds right can be the --anchor-ref.")
    return 0


def words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z]+", text)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-text", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 22])
    ap.add_argument("--set", choices=("basic", "nuance", "accent"), default="basic")
    ap.add_argument("--anchor-ref", help="accent set: a pt-BR take to clone from instead")
    ap.add_argument("--anchor-text", help="accent set: the --anchor-ref take's text")
    ap.add_argument("--variants", nargs="+", help="accent set: only these variants")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.set == "accent":
        if bool(args.anchor_ref) != bool(args.anchor_text):
            ap.error("--anchor-ref and --anchor-text go together")
        return accent_main(args)
    global LINE, TAGS
    if args.set == "nuance":
        LINE, TAGS = NUANCE_LINE, NUANCE_TAGS

    from faster_whisper import WhisperModel

    takes = []
    for name, text in TAGS.items():
        for seed in args.seeds:
            wav = args.out / f"{name}_s{seed}.wav"
            if wav.exists() and wav.stat().st_size > 1000:
                takes.append({"tag": name, "seed": seed, "text": text, "wav": wav.name,
                              "ok": True, "limit": False})
                continue
            cmd = [args.cli, "--task", "tts", "--family", "fish_drama3", "--backend", "cuda",
                   "--mode", "offline", "--model", args.model,
                   "--voice-ref", args.ref, "--reference-text", args.ref_text,
                   "--text", text, "--seed", str(seed), "--max-tokens", "1024",
                   "--session-option", "fish_drama3.context_length=8192",
                   "--out", str(wav)]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            takes.append({"tag": name, "seed": seed, "text": text, "wav": wav.name,
                          "ok": proc.returncode == 0 and wav.exists(),
                          "limit": "\"reached_limit\":true" in proc.stdout})
            print(name, seed, "ok" if takes[-1]["ok"] else proc.stderr[-300:])

    # CPU int8: outside the app the CUDA build of CTranslate2 may not find
    # the cuDNN it was linked against; 24 short clips are quick on CPU.
    asr = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=16)
    target = words(LINE)
    for take in takes:
        if not take["ok"]:
            continue
        audio, sr = sf.read(args.out / take["wav"], dtype="float32", always_2d=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        take["seconds"] = round(len(audio) / sr, 2)
        take["rms_db"] = round(float(20 * np.log10(np.sqrt(np.mean(audio ** 2)) + 1e-9)), 1)
        segs, _ = asr.transcribe(str(args.out / take["wav"]), language="pt", beam_size=5)
        heard = " ".join(s.text for s in segs).strip()
        take["heard"] = heard
        got = set(words(heard))
        take["word_recall"] = round(sum(w in got for w in target) / len(target), 2)

    base = [t["seconds"] for t in takes if t["tag"] == "none" and t.get("seconds")]
    base_s = sum(base) / len(base) if base else None
    summary = {}
    for name in TAGS:
        rows = [t for t in takes if t["tag"] == name and t.get("seconds")]
        if not rows:
            summary[name] = {"status": "failed"}
            continue
        secs = sum(t["seconds"] for t in rows) / len(rows)
        recall = min(t["word_recall"] for t in rows)
        stretch = round(secs / base_s, 2) if base_s else None
        safe = recall >= 0.9 and (stretch is None or stretch <= 1.6) and not any(t["limit"] for t in rows)
        summary[name] = {"seconds": round(secs, 2), "vs_plain": stretch, "min_word_recall": recall,
                         "rms_db": round(sum(t["rms_db"] for t in rows) / len(rows), 1),
                         "safe": safe}
    (args.out / "results.json").write_text(json.dumps({"takes": takes, "summary": summary},
                                                      ensure_ascii=False, indent=2), "utf-8")
    for name, row in summary.items():
        print(f"{name:13s} {row}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
