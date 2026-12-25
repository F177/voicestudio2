"""Dub every video in a folder twice through the running VoiceStudio API.

For each video the transcript and translation are made ONCE, then speech is
generated twice with the active TTS engine (e.g. audiocpp-drama3):

  A_auto   — no voice reference: the engine's own voice ("automatic dub").
  B_clone  — each speaker is cloned from the video itself and that one voice
             is reused for all of the speaker's lines (voice_match=consistent).

Outputs per video in --out/<video-stem>/:
  A_auto.mp4, B_clone.mp4, transcript.json, translation.json, report.json

Run on the machine hosting the backend:
  .venv/bin/python scripts/dub_experiment.py /workspace/videotest --out /workspace/dub_results
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
import uuid
from pathlib import Path

import httpx

#: pt-BR stand-up style brief sent with every translation.
DEFAULT_INSTRUCTIONS = (
    "Português brasileiro coloquial, como um comediante de stand-up brasileiro falaria. "
    "Adapte piadas, gírias e expressões para soarem naturais no Brasil; nunca use "
    "português de Portugal (nada de 'tu', 'podes', 'estás a'). Mantenha nomes próprios. "
    "Traduza o que foi dito, sem acrescentar perguntas, comentários, reações ou informações "
    "que não estejam no original. Frases curtas, para caber no tempo da fala original.")

TERMINAL_OK = {"done", "ready", "final_done"}
TERMINAL_FAIL = {"error", "cancelled", "failed"}


def auto_profile_id(speaker_id: str) -> str:
    """Same id the desktop app gives a detected speaker (segments.js)."""
    out = []
    for ch in str(speaker_id or "").lower():
        if ch.isalnum():
            out.append(ch)
        elif ch in " -":
            out.append("_")
    return "auto:" + ("".join(out) or "speaker")


def sse(client: httpx.Client, url: str, *, stop_on=("done", "ready"), timeout=3600.0):
    """Yield SSE JSON events until a terminal event or the stream closes.

    Mirrors the app's consumeTaskStream: an ``event:`` line names the event
    (falling back to the JSON ``type``), and ``data:`` lines accumulate until
    a blank line dispatches them.
    """
    with client.stream("GET", url, timeout=httpx.Timeout(timeout, connect=30)) as resp:
        resp.raise_for_status()
        name, data = "", []
        for line in list_lines(resp):
            if line.startswith("event:"):
                name = line[6:].strip()
                continue
            if line.startswith("data:"):
                data.append(line[5:].lstrip())
                continue
            if line or not data:
                continue
            raw, data = "\n".join(data), []
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                name = ""
                continue
            if not isinstance(event, dict):
                name = ""
                continue
            event["type"] = name or event.get("type") or "message"
            name = ""
            yield event
            kind = event["type"]
            if kind in TERMINAL_FAIL:
                raise RuntimeError(f"{url}: {kind}: {event.get('error') or event.get('detail') or event}")
            if kind in stop_on:
                return


def list_lines(resp):
    """Lines of a streaming response, with a final blank line to flush."""
    yield from resp.iter_lines()
    yield ""


def upload_and_prepare(client: httpx.Client, video: Path) -> str:
    job_id = str(uuid.uuid4())
    with video.open("rb") as fh:
        r = client.post(
            "/dub/upload",
            files={"video": (video.name, fh, "video/mp4")},
            data={"job_id": job_id, "input_type": "video"},
            timeout=600,
        )
    r.raise_for_status()
    body = r.json()
    for _ in sse(client, f"/tasks/stream/{body['task_id']}", stop_on=("ready", "done")):
        pass
    return body["job_id"]


def transcribe(client: httpx.Client, job_id: str) -> dict:
    final = None
    for event in sse(client, f"/dub/transcribe-stream/{job_id}", stop_on=("done",)):
        if event.get("type") == "final":
            final = event
        if event.get("type") == "warning":
            print("   warning:", event.get("detail") or event.get("fallback_speakers"))
    if not final:
        raise RuntimeError("transcription ended without a result")
    return final


def translate(client: httpx.Client, job_id: str, segments: list[dict], source_lang: str,
              target: str, provider: str, *, dialect: str | None = None,
              quality: str = "fast", instructions: str | None = None) -> dict[str, str]:
    payload = {
        "job_id": job_id,
        "source_lang": source_lang or None,
        "target_lang": target,
        "provider": provider,
        "quality": quality,
        "dialect": dialect,
        "translation_instructions": instructions,
        "segments": [
            {
                "id": s["id"], "text": s.get("text_original") or s["text"],
                "start": s["start"], "end": s["end"], "slot_seconds": s["end"] - s["start"],
            }
            for s in segments
        ],
    }
    r = client.post("/dub/translate", json=payload, timeout=1800)
    r.raise_for_status()
    out = {}
    for row in r.json()["translated"]:
        if row.get("error"):
            print(f"   translation error on segment {row['id']}: {row['error']}")
        out[str(row["id"])] = row.get("text") or ""
    return out


def cleanup_segments(client: httpx.Client, job_id: str, segments: list[dict]) -> list[dict]:
    """The app's own fragment merge / split-sentence stitching (stored segments)."""
    r = client.post(f"/dub/cleanup-segments/{job_id}", timeout=300)
    if r.status_code >= 400:
        print(f"   cleanup skipped (HTTP {r.status_code})")
        return segments
    cleaned = r.json().get("segments") or segments
    return [dict(s, id=str(s.get("id", i))) for i, s in enumerate(cleaned)]


def detect_delivery(client: httpx.Client, job_id: str, segments: list[dict]) -> dict:
    """Per-line directions from the source performance (emotion, laughs, prosody)."""
    body = {"segments": [{"id": s["id"], "start": s["start"], "end": s["end"],
                          "speaker_id": s.get("speaker_id")} for s in segments if s["end"] > s["start"]]}
    r = client.post(f"/dub/detect-delivery/{job_id}", json=body, timeout=3600)
    r.raise_for_status()
    return r.json()


# Acronyms only. Asking a 14B local model to respell ordinary names produced
# harmful entries ("Carolina" -> "Ka Ra Ni Li"), and the dictionary is global
# per language, so a bad respelling would degrade every later dub.
_NAME_RE = re.compile(r"\b[A-Z]{2,5}\b")


def auto_pronunciation(client: httpx.Client, args, translated: dict[str, str], english: list[str]) -> dict:
    """Ask the local LLM how English names/acronyms in the Portuguese lines
    should be respelled for a Brazilian voice, and store them in the app's
    pronunciation dictionary (language-scoped, so other languages are untouched)."""
    pt_text = " ".join(translated.values())
    en_words = {w for line in english for w in _NAME_RE.findall(line)}
    candidates = sorted(w for w in en_words if re.search(rf"\b{re.escape(w)}\b", pt_text))
    if not candidates or not args.ollama_model:
        return {}
    prompt = (
        "Para cada termo abaixo (nomes, marcas ou siglas em inglês que aparecem num texto "
        "em português do Brasil), diga como escrevê-lo foneticamente para que um locutor "
        "brasileiro o pronuncie como um brasileiro pronunciaria esse nome em inglês. "
        "Siglas são soletradas em português (BTS -> Bi Ti És). Palavras que já são lidas "
        "corretamente em português devem ser omitidas. Responda só com JSON "
        '{"termo": "grafia fonética"}.\nTermos: ' + ", ".join(candidates)
    )
    try:
        r = httpx.post(f"{args.ollama_url}/api/generate", timeout=300, json={
            "model": args.ollama_model, "prompt": prompt, "stream": False, "format": "json",
            "options": {"temperature": 0}})
        mapping = json.loads(r.json().get("response") or "{}")
    except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
        print("   pronunciation skipped:", exc)
        return {}
    def plausible(term: str, spelled: str) -> bool:
        # A spelled-out acronym has one syllable group per letter (BTS -> "Bi Ti És").
        return len(spelled.split()) == len(term)

    entries = [{"term": k, "replacement": str(v).strip(), "type": "respelling", "language": args.target}
               for k, v in mapping.items()
               if k in candidates and isinstance(v, str) and v.strip() and v.strip() != k
               and plausible(k, v.strip())]
    if entries:
        client.post("/pronunciation/import", json={"entries": entries, "replace": False}, timeout=60)
    return {e["term"]: e["replacement"] for e in entries}


def generate(client: httpx.Client, job_id: str, segments: list[dict], translated: dict[str, str],
             *, target: str, clone: bool, clones: dict, timing: str = "strict_slot",
             fit_options: dict | None = None, directions: dict[str, str] | None = None,
             dialect: str | None = None) -> dict:
    rows, ids = [], []
    for s in segments:
        text = translated.get(str(s["id"]), "").strip()
        if not text or s["end"] - s["start"] <= 0.05:
            continue
        if clone:
            speaker = s.get("speaker_id")
            if speaker and speaker in clones:
                profile = auto_profile_id(speaker)
            else:
                # Heuristic diarization has no pooled clone: the server's own
                # per-line binding resolves to one reference per speaker under
                # voice_match=consistent.
                profile = s.get("profile_id") or (auto_profile_id(speaker) if speaker else "")
        else:
            profile = ""
        row = {"start": s["start"], "end": s["end"], "text": text, "instruct": "", "profile_id": profile}
        direction = (directions or {}).get(str(s["id"]))
        if direction:
            row["direction"] = direction
        rows.append(row)
        ids.append(str(s["id"]))
    body = {
        "segments": rows,
        "segment_ids": ids,
        "regen_only": None,
        "language": "Portuguese",
        "language_code": target,
        # Drama 3 voices it as an accent tag ([Brazilian accent] for pt-BR).
        "dialect": dialect,
        "speed": 1,
        "timing_strategy": timing,
        "voice_match": "consistent" if clone else "per_line",
        "preview": False,
    }
    if timing == "smart_fit" and fit_options:
        body["fit_options"] = fit_options
    r = client.post(f"/dub/generate/{job_id}", json=body, timeout=600)
    if r.status_code >= 400:
        raise RuntimeError(f"generate HTTP {r.status_code}: {r.text[:500]}")
    done = {}
    for event in sse(client, f"/tasks/stream/{r.json()['task_id']}", stop_on=("done",)):
        if event.get("type") == "done":
            done = event
    return {"segments": len(rows), "profiles": sorted({row["profile_id"] for row in rows}),
            "timing": timing, "sync_scores": done.get("sync_scores"),
            "fit_status": done.get("fit_status")}


def generate_with_fallback(client, job_id, segments, translated, *, target, clone, clones, args,
                           directions=None):
    """Try natural-rate timing first, then a slightly faster Smart Fit, and only
    then Strict slot (which may slow short lines), so no video is lost."""
    attempts = []
    if args.timing == "smart_fit":
        attempts.append(("smart_fit", {"min_audio_rate": args.min_rate}))
        attempts.append(("smart_fit", {"min_audio_rate": args.min_rate,
                                       "max_audio_only_rate": 1.4, "audio_rate_cap": 1.8}))
    elif args.timing != "strict_slot":
        attempts.append((args.timing, None))
    attempts.append(("strict_slot", None))
    reasons = []
    for timing, fit in attempts:
        try:
            out = generate(client, job_id, segments, translated, target=target, clone=clone,
                           clones=clones, timing=timing, fit_options=fit, directions=directions,
                           dialect=args.dialect)
            out["fit_options"] = fit
            if reasons:
                out["fallback_reasons"] = reasons
            return out
        except RuntimeError as exc:
            reasons.append(f"{timing} {fit}: {str(exc)[-200:]}")
            print(f"   {timing} {fit or ''} did not fit; trying the next timing")
    raise RuntimeError("; ".join(reasons))


def free_gpu(client: httpx.Client, args, *, tts: bool = True, llm: bool = True) -> None:
    """Release models another stage needs room for (one GPU, several models)."""
    if tts:
        try:
            client.post("/system/flush-memory", params={"unload_model": "true"}, timeout=120)
        except httpx.HTTPError as exc:
            print("   flush failed:", exc)
    if llm and args.ollama_model:
        try:
            httpx.post(f"{args.ollama_url}/api/generate",
                       json={"model": args.ollama_model, "keep_alive": 0}, timeout=60)
        except httpx.HTTPError as exc:
            print("   ollama unload failed:", exc)


def download(client: httpx.Client, job_id: str, target: str, dest: Path, *, match: bool = False) -> None:
    params = {"preserve_bg": "true", "include_tracks": f"original,{target}", "default_track": target}
    if match:
        params["match_original"] = "true"
    with client.stream("GET", f"/dub/download/{job_id}", params=params,
                       timeout=httpx.Timeout(1800, connect=30)) as resp:
        if resp.status_code >= 400:
            raise RuntimeError(f"download HTTP {resp.status_code}: {resp.read()[:300]!r}")
        with dest.open("wb") as fh:
            for chunk in resp.iter_bytes():
                fh.write(chunk)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--api", default="http://127.0.0.1:3900")
    ap.add_argument("--target", default="pt")
    ap.add_argument("--provider", default="openai",
                    help="translation engine; 'openai' = the configured LLM (local Ollama)")
    ap.add_argument("--dialect", default="pt-BR")
    ap.add_argument("--quality", default="autofit",
                    help="fast | autofit (LLM fits lines to the slot) | cinematic")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    ap.add_argument("--ollama-model", default="qwen2.5:14b",
                    help="local LLM to unload between stages; empty to skip")
    ap.add_argument("--instructions", default=DEFAULT_INSTRUCTIONS)
    ap.add_argument("--versions", default="A,B,C,D",
                    help="A=engine voice, B=cloned voices, C=cloned voices + detected delivery, "
                         "D=C exported with the Match original mix")
    ap.add_argument("--no-cleanup", action="store_true", help="skip merging split sentences")
    ap.add_argument("--jobs-dir", default="/root/.omnivoice/dub_jobs",
                    help="where the backend keeps dub jobs (to copy each version's voice track)")
    ap.add_argument("--timing", default="smart_fit", help="smart_fit | strict_slot | concise")
    ap.add_argument("--min-rate", type=float, default=1.0,
                    help="Smart Fit slowest speed; 1.0 never slows the voice down")
    ap.add_argument("--only", help="substring filter on video filenames")
    args = ap.parse_args()

    videos = sorted(p for p in args.videos.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".mkv", ".webm"})
    if args.only:
        videos = [v for v in videos if args.only in v.name]
    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    with httpx.Client(base_url=args.api) as client:
        engine = client.get("/engines/tts").json().get("active")
        print(f"engine: {engine} | {len(videos)} videos -> {args.out}")
        for n, video in enumerate(videos, 1):
            name = video.stem.replace("YTDown.com_Shorts_Media_", "")[:60]
            vdir = args.out / name
            vdir.mkdir(exist_ok=True)
            report = {"video": video.name, "engine": engine, "target": args.target,
                      "translation": {"provider": args.provider, "dialect": args.dialect,
                                      "quality": args.quality}}
            t0 = time.monotonic()
            print(f"[{n}/{len(videos)}] {name}")
            try:
                free_gpu(client, args)  # room for separation, Whisper and pyannote
                job_id = upload_and_prepare(client, video)
                report["job_id"] = job_id
                final = transcribe(client, job_id)
                segments = [dict(s, id=str(s.get("id", i))) for i, s in enumerate(final.get("segments") or [])]
                raw_count = len(segments)
                if not args.no_cleanup:
                    segments = cleanup_segments(client, job_id, segments)
                report["segments_before_cleanup"] = raw_count
                clones = final.get("cast_sources") or final.get("speaker_clones") or {}
                speakers = sorted({s.get("speaker_id") for s in segments if s.get("speaker_id")})
                report.update(source_lang=final.get("source_lang"), segments=len(segments),
                              speakers=speakers, cloned_speakers=sorted(clones))
                print(f"   transcribed: {raw_count} -> {len(segments)} segments after cleanup, "
                      f"{len(speakers)} speakers, lang={final.get('source_lang')}")
                (vdir / "transcript.json").write_text(json.dumps(segments, ensure_ascii=False, indent=2), "utf-8")
                versions = {v.strip().upper() for v in args.versions.split(",") if v.strip()}
                directions: dict[str, str] = {}
                if "C" in versions:
                    delivery = detect_delivery(client, job_id, segments)
                    (vdir / "delivery.json").write_text(json.dumps(delivery, ensure_ascii=False, indent=2), "utf-8")
                    directions = {row["id"]: row["direction"] for row in delivery["segments"] if row["direction"]}
                    report["delivery"] = {"acoustic": delivery.get("acoustic"),
                                          "lines_with_direction": len(directions)}
                    print(f"   delivery: {len(directions)}/{len(segments)} lines directed "
                          f"(acoustic models: {delivery.get('acoustic', {}).get('available')})")
                translated = translate(client, job_id, segments, final.get("source_lang"), args.target,
                                       args.provider, dialect=args.dialect, quality=args.quality,
                                       instructions=args.instructions)
                english = [s.get("text_original") or s["text"] for s in segments]
                report["pronunciation"] = auto_pronunciation(client, args, translated, english)
                if report["pronunciation"]:
                    print(f"   pronunciation: {report['pronunciation']}")
                free_gpu(client, args, tts=False)  # the LLM is done; Drama 3 needs the room
                (vdir / "translation.json").write_text(json.dumps(
                    [{"id": s["id"], "speaker": s.get("speaker_id"), "en": s.get("text_original") or s["text"],
                      args.target: translated.get(s["id"], "")} for s in segments],
                    ensure_ascii=False, indent=2), "utf-8")
                plan = [("A_auto", False, None), ("B_clone", True, None), ("C_emotion", True, directions)]
                for label, clone, dirs in plan:
                    if label[0] not in versions:
                        continue
                    t1 = time.monotonic()
                    gen = generate_with_fallback(client, job_id, segments, translated,
                                                 target=args.target, clone=clone, clones=clones,
                                                 args=args, directions=dirs)
                    download(client, job_id, args.target, vdir / f"{label}.mp4")
                    # Voice-only track of this version, for the scoreboard.
                    track = Path(args.jobs_dir) / job_id / f"dubbed_{args.target}.wav"
                    if track.exists():
                        shutil.copyfile(track, vdir / f"{label}_voice.wav")
                    gen["seconds"] = round(time.monotonic() - t1, 1)
                    report[label] = gen
                    print(f"   {label}: {gen['segments']} lines in {gen['seconds']}s -> {label}.mp4")
                if "D" in versions and "C" in versions:
                    # D = the C render exported with the app's "Match original" mix.
                    t1 = time.monotonic()
                    download(client, job_id, args.target, vdir / "D_match.mp4", match=True)
                    matched = sorted((Path(args.jobs_dir) / job_id / "exports").glob("matched_*.wav"),
                                     key=lambda p: p.stat().st_mtime)
                    if matched:
                        shutil.copyfile(matched[-1], vdir / "D_match_voice.wav")
                        stats = matched[-1].with_suffix(".json")
                        if stats.exists():
                            report["D_match"] = json.loads(stats.read_text("utf-8"))
                    print(f"   D_match: exported in {round(time.monotonic() - t1, 1)}s -> D_match.mp4")
                report["status"] = "ok"
            except Exception as exc:  # noqa: BLE001 — record and continue with the next video
                report["status"] = "failed"
                report["error"] = f"{type(exc).__name__}: {exc}"[:800]
                print("   FAILED:", report["error"])
            report["total_seconds"] = round(time.monotonic() - t0, 1)
            (vdir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
            summary.append(report)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), "utf-8")
    ok = sum(r["status"] == "ok" for r in summary)
    print(f"done: {ok}/{len(summary)} ok")
    return 0 if ok == len(summary) else 1


if __name__ == "__main__":
    sys.exit(main())
