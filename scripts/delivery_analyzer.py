"""Per-line acoustic delivery analysis (runs in its own virtualenv).

Reads the speech-only stem and a JSON list of line spans, and writes, per line:
  - emotion   : emotion2vec+ large (angry/happy/sad/surprised/neutral/...) + score
  - nonverbal : AudioSet AST probabilities for the speaker's own laughter/sigh

It is a CLI so its torch/funasr/transformers pins never touch the app's
environment (services/delivery_analysis.py calls it; see
docs/dubbing/delivery-analysis.md).

  python delivery_analyzer.py --audio vocals.wav --segments segs.json --out result.json
  segs.json: [{"id": "s00001", "start": 1.2, "end": 3.4}, ...]
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import soundfile as sf

EMOTION_MODEL = "emotion2vec/emotion2vec_plus_large"
AST_MODEL = "MIT/ast-finetuned-audioset-10-10-0.4593"
#: AudioSet classes that mean the *speaker* laughs or sighs.
NONVERBAL_CLASSES = {
    "laughing": ("Laughter", "Giggle", "Chuckle, chortle", "Belly laugh", "Snicker"),
    "sighing": ("Sigh",),
}
MIN_SECONDS = 0.4


def load_mono_16k(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != 16000:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(sr, 16000)
        audio = resample_poly(audio, 16000 // g, sr // g).astype(np.float32)
    return audio


def emotion_model(device: str):
    from funasr import AutoModel

    return AutoModel(model=EMOTION_MODEL, hub="hf", device=device, disable_update=True)


def emotion_of(model, clip: np.ndarray) -> tuple[str, float, dict]:
    res = model.generate(clip, granularity="utterance", extract_embedding=False)
    row = res[0] if isinstance(res, list) else res
    labels = [str(lab).split("/")[-1].strip().lower() for lab in row["labels"]]
    scores = [float(s) for s in row["scores"]]
    best = int(np.argmax(scores))
    return labels[best], scores[best], dict(zip(labels, [round(s, 3) for s in scores]))


def ast_model(device: str):
    import torch
    from transformers import ASTFeatureExtractor, ASTForAudioClassification

    fe = ASTFeatureExtractor.from_pretrained(AST_MODEL)
    model = ASTForAudioClassification.from_pretrained(AST_MODEL).to(device).eval()
    labels = model.config.id2label
    index = {name: [i for i, lab in labels.items() if lab in classes]
             for name, classes in NONVERBAL_CLASSES.items()}
    return torch, fe, model, index


def nonverbal_of(ast, clip: np.ndarray, device: str) -> dict:
    torch, fe, model, index = ast
    inputs = fe(clip, sampling_rate=16000, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(**inputs).logits)[0].cpu().numpy()
    return {name: round(float(max(probs[i] for i in ids)) if ids else 0.0, 3)
            for name, ids in index.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--segments", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch

    device = args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu"
    audio = load_mono_16k(args.audio)
    segments = json.loads(open(args.segments, encoding="utf-8").read())
    emo = emotion_model(device)
    ast = ast_model(device)
    out = []
    for seg in segments:
        a, b = int(float(seg["start"]) * 16000), int(float(seg["end"]) * 16000)
        clip = audio[max(0, a): max(a, b)]
        row = {"id": seg["id"]}
        if len(clip) < MIN_SECONDS * 16000 or float(np.sqrt(np.mean(clip ** 2))) < 1e-4:
            row["skipped"] = "too short or silent"
            out.append(row)
            continue
        label, score, all_scores = emotion_of(emo, clip)
        row.update(emotion=label, emotion_score=round(score, 3), emotion_scores=all_scores,
                   nonverbal=nonverbal_of(ast, clip, device))
        out.append(row)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"emotion_model": EMOTION_MODEL, "nonverbal_model": AST_MODEL,
                   "device": device, "lines": out}, fh, indent=2)
    print(f"analyzed {len(out)} lines on {device}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
