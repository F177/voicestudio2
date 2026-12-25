"""Objective scoreboard for dub versions (runs in the analysis virtualenv).

For every video folder produced by scripts/dub_experiment.py and every version
voice track (<label>_voice.wav), measures:

  cer        Whisper transcript of the dub vs the intended translation
             (character error rate: lower = said exactly what it should).
  speaker    cosine similarity of WavLM speaker embeddings between each
             speaker's dubbed lines and their original speech (higher = the
             clone sounds more like the person). Per speaker, then averaged.
  utmos      UTMOS22 predicted listener score, 1–5 (higher = more natural).

Writes <results>/scoreboard.json and prints a table. Needs the backend's job
folder (original speech + line timeline), so run it on the pod:

  /workspace/.venvs/analysis/bin/python scripts/dub_scoreboard.py /workspace/dub_results_v3
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf

DB = Path("/root/.omnivoice/omnivoice.db")
WHISPER = "openai/whisper-large-v3-turbo"
SPEAKER_MODEL = "microsoft/wavlm-base-plus-sv"
SR = 16000


def load16(path) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SR:
        from math import gcd
        from scipy.signal import resample_poly

        g = gcd(sr, SR)
        audio = resample_poly(audio, SR // g, sr // g).astype(np.float32)
    return audio


def norm_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text.lower())
    text = re.sub(r"\[[^\]]*\]", " ", text)  # inline tags are not spoken words
    text = re.sub(r"[^\w\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def cer(ref: str, hyp: str) -> float:
    import jiwer

    ref, hyp = norm_text(ref), norm_text(hyp)
    return float(jiwer.cer(ref, hyp)) if ref else float("nan")


def job_lines(job_id: str, lang: str) -> tuple[dict, list[dict]]:
    row = sqlite3.connect(DB).execute("SELECT job_data FROM dub_history WHERE id=?", (job_id,)).fetchone()
    job = json.loads(row[0])
    track = job["dubbed_tracks"][lang]
    src = track.get("source_segments") or []
    fitted = ((job.get("fit_plans") or {}).get(lang) or {}).get("fitted_segments")
    dub = [(c["start"], c["end"]) for c in fitted] if fitted else [(s["start"], s["end"]) for s in src]
    lines = []
    for s, d in zip(src, dub):
        mid = (s["start"] + s["end"]) / 2
        spk = next((g.get("speaker_id") for g in job.get("segments") or [] if g["start"] <= mid <= g["end"]),
                   "Speaker")
        lines.append({"speaker": spk or "Speaker", "src": (s["start"], s["end"]), "dub": d})
    return job, lines


class Models:
    def __init__(self, device: str):
        import torch
        from transformers import (AutoFeatureExtractor, WavLMForXVector, pipeline)

        self.torch, self.device = torch, device
        self.asr = pipeline("automatic-speech-recognition", model=WHISPER, device=device,
                            torch_dtype=torch.float16 if device == "cuda" else torch.float32)
        self.fe = AutoFeatureExtractor.from_pretrained(SPEAKER_MODEL)
        self.spk = WavLMForXVector.from_pretrained(SPEAKER_MODEL).to(device).eval()
        self.mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device).eval()

    def transcribe(self, audio: np.ndarray, lang: str) -> str:
        out = self.asr({"array": audio, "sampling_rate": SR}, chunk_length_s=30, batch_size=8,
                       generate_kwargs={"language": lang, "task": "transcribe"})
        return out["text"]

    def embed(self, audio: np.ndarray) -> np.ndarray | None:
        if len(audio) < SR:  # under a second says little about a voice
            return None
        audio = audio[: SR * 30]
        inputs = self.fe(audio, sampling_rate=SR, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            emb = self.spk(**inputs).embeddings[0]
        emb = self.torch.nn.functional.normalize(emb, dim=-1)
        return emb.cpu().numpy()

    def utmos(self, audio: np.ndarray) -> float | None:
        chunks = [audio[i: i + SR * 10] for i in range(0, len(audio), SR * 10)]
        chunks = [c for c in chunks if len(c) >= SR * 2 and np.sqrt(np.mean(c ** 2)) > 1e-3]
        if not chunks:
            return None
        scores = []
        with self.torch.no_grad():
            for c in chunks:
                wave = self.torch.from_numpy(c).unsqueeze(0).to(self.device)
                scores.append(float(self.mos(wave, SR).item()))
        return float(np.mean(scores))


def cut(audio: np.ndarray, spans) -> np.ndarray:
    parts = [audio[int(a * SR): int(b * SR)] for a, b in spans]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def score_video(models: Models, vdir: Path, lang: str) -> dict:
    report = json.loads((vdir / "report.json").read_text("utf-8"))
    translation = json.loads((vdir / "translation.json").read_text("utf-8"))
    intended = " ".join(row.get(lang, "") for row in translation)
    job, lines = job_lines(report["job_id"], lang)
    original = load16(job["vocals_path"])
    speakers = sorted({ln["speaker"] for ln in lines})
    ref_emb = {s: models.embed(cut(original, [ln["src"] for ln in lines if ln["speaker"] == s]))
               for s in speakers}
    out = {"original_utmos": models.utmos(cut(original, [ln["src"] for ln in lines])), "versions": {}}
    for voice in sorted(vdir.glob("*_voice.wav")):
        label = voice.name[: -len("_voice.wav")]
        audio = load16(voice)
        sims = []
        for s in speakers:
            dub_emb = models.embed(cut(audio, [ln["dub"] for ln in lines if ln["speaker"] == s]))
            if dub_emb is not None and ref_emb[s] is not None:
                sims.append(float(np.dot(dub_emb, ref_emb[s])))
        heard = models.transcribe(audio, lang)
        out["versions"][label] = {
            "cer": round(cer(intended, heard), 3),
            "speaker_similarity": round(float(np.mean(sims)), 3) if sims else None,
            "utmos": None if (m := models.utmos(audio)) is None else round(m, 2),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--lang", default="pt")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    models = Models(args.device)
    board = {}
    for vdir in sorted(p for p in args.results.iterdir() if (p / "report.json").exists()):
        try:
            board[vdir.name] = score_video(models, vdir, args.lang)
        except Exception as exc:  # noqa: BLE001 — score the rest
            board[vdir.name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
    (args.results / "scoreboard.json").write_text(json.dumps(board, indent=2), "utf-8")

    labels = sorted({lab for v in board.values() for lab in v.get("versions", {})})
    print(f"{'video':28s} " + " | ".join(f"{lab:>22s}" for lab in labels))
    print(f"{'':28s} " + " | ".join(f"{'CER  spk   MOS':>22s}" for _ in labels))
    totals = {lab: {"cer": [], "speaker_similarity": [], "utmos": []} for lab in labels}
    for name, v in board.items():
        if "error" in v:
            print(f"{name[:28]:28s} ERROR {v['error']}")
            continue
        cells = []
        for lab in labels:
            m = v["versions"].get(lab)
            if not m:
                cells.append(f"{'-':>22s}")
                continue
            for key in totals[lab]:
                if m[key] is not None and m[key] == m[key]:
                    totals[lab][key].append(m[key])
            cells.append(f"{m['cer']:>5} {m['speaker_similarity'] or '-':>5} {m['utmos'] or '-':>5}".rjust(22))
        print(f"{name[:28]:28s} " + " | ".join(cells))
    print(f"{'MEAN':28s} " + " | ".join(
        (" ".join(f"{np.mean(totals[lab][k]):.3f}" if totals[lab][k] else "-"
                  for k in ("cer", "speaker_similarity", "utmos"))).rjust(22) for lab in labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
