"""Score finished dubs per line and per video (#3129); see services/dub_quality.py.

Reads the folders scripts/dub_experiment.py writes (report.json, translation.json,
<version>_voice.wav) and each job's timeline from the backend database, then
measures every line: the dub transcribed again (faster-whisper, the language it
is heard in), sync against the original speaker's speech, voice similarity to
the speaker (pyannote's speaker embedding) and, with a local LLM judge
(Ollama), whether the translation kept the meaning, register and joke.

Writes <video>/quality_<version>.json, <results>/quality.json and a readable
<results>/quality_report.md. Run on the pod with the backend environment:

  cd /workspace/VoiceStudio && .venv/bin/python -u scripts/dub_quality.py /workspace/dub_results5
"""
from __future__ import annotations

import argparse
import json
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))
os.environ.setdefault("OMNIVOICE_DISABLE_FILE_LOG", "1")

from services import dub_quality as dq  # noqa: E402

DB = Path(os.environ.get("OMNIVOICE_DB", "/root/.omnivoice/omnivoice.db"))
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


def cut(audio: np.ndarray, spans) -> np.ndarray:
    parts = [audio[int(a * SR):int(b * SR)] for a, b in spans]
    parts = [p for p in parts if len(p)]
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def job_data(job_id: str) -> dict:
    row = sqlite3.connect(DB).execute("SELECT job_data FROM dub_history WHERE id=?", (job_id,)).fetchone()
    if not row:
        raise RuntimeError(f"job {job_id} not in {DB}")
    return json.loads(row[0])


def job_lines(job: dict, lang: str, translation: list[dict]) -> list[dict]:
    """One row per dubbed line: speaker, source/target text, source and dub spans."""
    track = (job.get("dubbed_tracks") or {}).get(lang) or {}
    src = track.get("source_segments") or job.get("segments") or []
    fitted = ((job.get("fit_plans") or {}).get(lang) or {}).get("fitted_segments")
    by_id = {str(r.get("id")): r for r in translation}
    speakers = {str(s.get("id")): s.get("speaker_id") for s in job.get("segments") or []}
    rows = []
    for i, seg in enumerate(src):
        sid = str(seg.get("id", i))
        tr = by_id.get(sid, {})
        dub = fitted[i] if fitted and i < len(fitted) else seg
        rows.append({
            "id": sid,
            "speaker": speakers.get(sid) or tr.get("speaker") or seg.get("speaker_id") or "Speaker 1",
            "source": tr.get("en") or seg.get("text_original") or "",
            "target": tr.get(lang) or seg.get("text") or "",
            "src": (float(seg["start"]), float(seg["end"])),
            "dub": (float(dub["start"]), float(dub["end"])),
            "audio_rate": (dub.get("fit_status") or {}).get("audio_rate") if isinstance(dub, dict) else None,
        })
    return [r for r in rows if r["target"].strip()]


class Models:
    def __init__(self, judge_model: str | None, ollama: str):
        from faster_whisper import WhisperModel

        # CPU int8: CTranslate2's CUDA build cannot find cuDNN on the pod.
        self.asr = WhisperModel("large-v3", device="cpu", compute_type="int8", cpu_threads=16)
        self._embed = None
        self.judge_model, self.ollama = judge_model, ollama

    def transcribe(self, audio: np.ndarray) -> tuple[str, str | None, float | None]:
        if len(audio) < int(0.2 * SR):
            return "", None, None
        segs, info = self.asr.transcribe(audio, beam_size=5, vad_filter=False,
                                         condition_on_previous_text=False)
        return " ".join(s.text.strip() for s in segs).strip(), info.language, info.language_probability

    def embed(self, audio: np.ndarray):
        if len(audio) < SR:  # under a second says little about a voice
            return None
        if self._embed is None:
            import torch
            from services.model_manager import get_diarization_pipeline

            self._torch = torch
            self._embed = get_diarization_pipeline()._embedding
        with self._torch.inference_mode():
            emb = self._embed(self._torch.from_numpy(audio[: SR * 30])[None, None])
        return np.asarray(emb)[0]

    def judge(self, prompt: str) -> tuple[int | None, list[str]]:
        if not self.judge_model:
            return None, []
        import httpx

        try:
            r = httpx.post(f"{self.ollama}/api/chat", timeout=120, json={
                "model": self.judge_model, "stream": False, "format": "json",
                "options": {"temperature": 0},
                "messages": [{"role": "user", "content": prompt}],
            })
            return dq.parse_judge(r.json()["message"]["content"])
        except Exception as exc:  # noqa: BLE001 — the judge is advisory
            print("   judge failed:", type(exc).__name__)
            return None, []


def score_version(models: Models, job: dict, rows: list[dict], voice: Path, lang: str,
                  src_lang: str, judged: dict) -> dict:
    original = load16(job["vocals_path"])
    dub = load16(voice)
    o_mask, d_mask = dq.voiced_mask(original, SR), dq.voiced_mask(dub, SR)
    refs = {}
    for spk in {r["speaker"] for r in rows}:
        refs[spk] = models.embed(cut(original, [r["src"] for r in rows if r["speaker"] == spk]))
    per_speaker: dict[str, list] = {}
    lines = []
    for r in rows:
        clip = cut(dub, [r["dub"]])
        heard, lang_heard, prob = models.transcribe(clip)
        align = dq.word_alignment(r["target"], heard)
        emb = models.embed(clip)
        if emb is not None:
            per_speaker.setdefault(r["speaker"], []).append(emb)
        if r["id"] not in judged:
            ctx = dq.judge_context(rows, rows.index(r))
            judged[r["id"]] = models.judge(dq.JUDGE_PROMPT.format(
                src_lang=src_lang, tgt_lang=lang, context=ctx))
        meaning, judge_issues = judged[r["id"]]
        line = dq.LineQuality(
            id=r["id"], speaker=r["speaker"], start=r["src"][0], end=r["src"][1],
            source=r["source"], target=r["target"], heard=heard,
            cer=dq.char_error_rate(r["target"], heard), missing=align["missing"],
            extra=align["extra"], after_end=align["after_end"],
            heard_language=lang_heard, language_prob=round(prob, 3) if prob else None,
            sync=dq.sync_for_spans(o_mask, d_mask, r["src"], r["dub"]),
            voice_similarity=dq.cosine(emb, refs.get(r["speaker"])),
            length_ratio=dq.length_ratio(r["source"], r["target"]),
            meaning=meaning, judge_issues=judge_issues, audio_rate=r.get("audio_rate"),
        )
        lines.append(dq.score_line(line, lang))
    video = dq.score_video(lines, consistency=dq.speaker_consistency(per_speaker))
    return {"video": video, "lines": [ln.to_dict() for ln in lines]}


def report_md(board: dict) -> str:
    out = ["# Dub quality report", "",
           "Scores are 0-100 (85+ very good, 70+ good, 50+ fair). Thresholds are first estimates.", ""]
    versions = sorted({v for video in board.values() for v in video.get("versions", {})})
    out += ["| video | " + " | ".join(versions) + " |", "|---|" + "---|" * len(versions)]
    for name, video in board.items():
        cells = []
        for v in versions:
            res = video.get("versions", {}).get(v, {}).get("video", {})
            cells.append(f"{res.get('score')} ({res.get('grade', '-')})" if res else "-")
        out.append(f"| {name[:40]} | " + " | ".join(cells) + " |")
    for name, video in board.items():
        out += ["", f"## {name}"]
        if "error" in video:
            out.append(f"Error: {video['error']}")
            continue
        for v, res in video.get("versions", {}).items():
            vid = res["video"]
            out += ["", f"### {v}: {vid.get('score')} ({vid.get('grade')})",
                    "Sub-scores: " + ", ".join(f"{k} {s}" for k, s in vid.get("subscores", {}).items()),
                    "Speaker consistency: " + ", ".join(
                        f"{k} {s}" for k, s in vid.get("speaker_consistency", {}).items())]
            for w in vid.get("worst_lines", []):
                out.append(f"- {w['start']:.1f}s, {w['score']}: {w['target'][:80]!r}"
                           + (f" — {'; '.join(w['issues'])}" if w["issues"] else ""))
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--lang", default="pt")
    ap.add_argument("--source-lang", default="en")
    ap.add_argument("--versions", help="comma list (default: every <version>_voice.wav)")
    ap.add_argument("--only", help="substring filter on video folders")
    ap.add_argument("--judge", default="qwen2.5:14b", help="Ollama model, or '' to skip the LLM judge")
    ap.add_argument("--ollama", default="http://127.0.0.1:11434")
    args = ap.parse_args()
    models = Models(args.judge or None, args.ollama)
    wanted = {v.strip() for v in args.versions.split(",")} if args.versions else None
    board: dict = {}
    for vdir in sorted(p for p in args.results.iterdir() if (p / "report.json").exists()):
        if args.only and args.only not in vdir.name:
            continue
        print(vdir.name)
        try:
            report = json.loads((vdir / "report.json").read_text("utf-8"))
            translation = json.loads((vdir / "translation.json").read_text("utf-8"))
            job = job_data(report["job_id"])
            rows = job_lines(job, args.lang, translation)
            judged: dict = {}  # same text in every version: judge each line once
            board[vdir.name] = {"versions": {}}
            for voice in sorted(vdir.glob("*_voice.wav")):
                label = voice.name[: -len("_voice.wav")]
                if wanted and label not in wanted:
                    continue
                res = score_version(models, job, rows, voice, args.lang, args.source_lang, judged)
                (vdir / f"quality_{label}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), "utf-8")
                board[vdir.name]["versions"][label] = res
                print(f"   {label}: {res['video']['score']} ({res['video']['grade']})")
        except Exception as exc:  # noqa: BLE001 — score the rest
            board[vdir.name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            print("   ERROR", board[vdir.name]["error"])
    (args.results / "quality.json").write_text(json.dumps(board, ensure_ascii=False, indent=2), "utf-8")
    (args.results / "quality_report.md").write_text(report_md(board), "utf-8")
    print("wrote", args.results / "quality_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
