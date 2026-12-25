"""Translate the same dub transcripts with and without scene context, side by side.

Reads each video's transcript.json + report.json written by dub_experiment.py
and calls /dub/translate twice per video (scene_context False, then True) with
the same settings, so the only difference is the context window (#3129).
Writes ab.json per video and ab_report.md in --results.

  .venv/bin/python -u scripts/translation_ab.py /workspace/dub_results3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dub_experiment import DEFAULT_INSTRUCTIONS  # noqa: E402


def translate(client, job_id, segments, *, scene: bool, args) -> dict[str, str]:
    payload = {
        "job_id": job_id, "source_lang": "en", "target_lang": args.target, "provider": "openai",
        "quality": args.quality, "dialect": args.dialect, "translation_instructions": DEFAULT_INSTRUCTIONS,
        "scene_context": scene,
        "segments": [{"id": s["id"], "text": s.get("text_original") or s["text"], "start": s["start"],
                      "end": s["end"], "slot_seconds": s["end"] - s["start"],
                      "speaker": s.get("speaker_id")} for s in segments],
    }
    r = client.post("/dub/translate", json=payload, timeout=1800)
    r.raise_for_status()
    return {str(row["id"]): row.get("text", "") for row in r.json().get("translated", [])}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", type=Path)
    ap.add_argument("--api", default="http://127.0.0.1:3900")
    ap.add_argument("--target", default="pt")
    ap.add_argument("--dialect", default="pt-BR")
    ap.add_argument("--quality", default="autofit")
    args = ap.parse_args()
    report = ["# Translation A/B: each line alone vs. with scene context", ""]
    with httpx.Client(base_url=args.api) as client:
        for vdir in sorted(p for p in args.results.iterdir() if (p / "transcript.json").exists()):
            segments = json.loads((vdir / "transcript.json").read_text("utf-8"))
            job_id = json.loads((vdir / "report.json").read_text("utf-8"))["job_id"]
            print(vdir.name, len(segments), "lines")
            off = translate(client, job_id, segments, scene=False, args=args)
            on = translate(client, job_id, segments, scene=True, args=args)
            rows = [{"id": s["id"], "speaker": s.get("speaker_id"), "seconds": round(s["end"] - s["start"], 1),
                     "en": s.get("text_original") or s["text"], "alone": off.get(str(s["id"]), ""),
                     "scene": on.get(str(s["id"]), "")} for s in segments]
            (vdir / "ab.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf-8")
            report += [f"## {vdir.name}", ""]
            for r in rows:
                report += [f"- **[{r['speaker']}] {r['seconds']}s** {r['en']}",
                           f"  - alone: {r['alone']}", f"  - scene: {r['scene']}", ""]
    (args.results / "ab_report.md").write_text("\n".join(report), "utf-8")
    print("wrote", args.results / "ab_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
