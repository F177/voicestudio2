"""Match a dub's voice track to the original recording ("Match original" mix).

ADR-style dialogue matching, automatic and per speaker (prototyped in
scripts/match_acoustics.py, measured on six stand-up shorts):

  1. EQ match   — each speaker's dubbed lines get the long-term spectrum of
                  their original speech (stage mic, PA, codec bandwidth).
  2. Room match — the room's decay time is measured at real pauses (Whisper
                  word timestamps) and a synthetic room tail is added, its level
                  calibrated against the original's pauses and capped at
                  WET_MAX so crowd noise cannot drive it echoey.
  3. Loudness   — every dubbed line takes the loudness of the source line it
                  replaces, instead of one flat broadcast level.

``match_track`` writes a processed copy of the voice track; the original track
is never modified. Export applies it with ``match_original=true``.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

FRAME = 0.02  # seconds, envelope resolution
#: Bump when the processing changes so cached matched tracks are rebuilt.
VERSION = 1


# ── analysis helpers ────────────────────────────────────────────────────────

def mono(x: np.ndarray) -> np.ndarray:
    return x.mean(axis=1) if x.ndim > 1 else x


def load(path: str | Path, sr: int) -> np.ndarray:
    audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
    audio = mono(audio)
    if rate != sr:
        audio = signal.resample_poly(audio, sr, rate).astype(np.float32)
    return audio


def env_db(x: np.ndarray, sr: int) -> np.ndarray:
    hop = int(FRAME * sr)
    n = len(x) // hop
    if n == 0:
        return np.zeros(0)
    frames = x[: n * hop].reshape(n, hop)
    return 10 * np.log10(np.mean(frames ** 2, axis=1) + 1e-12)


def regions(x: np.ndarray, sr: int, spans: list[tuple[float, float]]) -> list[np.ndarray]:
    out = []
    for a, b in spans:
        i, j = max(0, int(a * sr)), min(len(x), int(b * sr))
        if j - i > int(0.2 * sr):
            out.append(x[i:j])
    return out


def active(x: np.ndarray, sr: int) -> np.ndarray:
    """Only the speech-active frames (top of the level distribution)."""
    hop = int(FRAME * sr)
    e = env_db(x, sr)
    if not len(e):
        return x
    keep = e > (np.max(e) - 35)
    frames = x[: len(e) * hop].reshape(len(e), hop)[keep]
    return frames.reshape(-1)


def ltas(chunks: list[np.ndarray], sr: int, nfft: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    speech = np.concatenate([active(c, sr) for c in chunks]) if chunks else np.zeros(nfft)
    f, p = signal.welch(speech, sr, nperseg=min(nfft, max(256, len(speech))), noverlap=None)
    return f, 10 * np.log10(p + 1e-14)


def smooth_octave(f: np.ndarray, db: np.ndarray, frac: float = 1 / 3) -> np.ndarray:
    out = np.empty_like(db)
    for k, fc in enumerate(f):
        lo, hi = fc * 2 ** (-frac / 2), fc * 2 ** (frac / 2)
        sel = (f >= lo) & (f <= hi)
        out[k] = db[sel].mean() if sel.any() else db[k]
    return out


def level_db(x: np.ndarray, sr: int) -> float:
    a = active(x, sr)
    return float(10 * np.log10(np.mean(a ** 2) + 1e-12)) if len(a) else -120.0


def offsets(x: np.ndarray, sr: int, min_drop: float = 15.0) -> list[int]:
    """Frame indices where a phrase ends on dry speech: loud speech, then at
    least 250 ms that all stay well below it (a real pause, not a word gap)."""
    e = env_db(x, sr)
    if len(e) < 30:
        return []
    top = np.percentile(e, 90)
    hits, k = [], 3
    while k < len(e) - 15:
        if e[k] > top - 12 and np.all(e[k + 3: k + 13] < e[k] - min_drop):
            hits.append(k)
            k += 15
        else:
            k += 1
    return hits


def tail_at(e: np.ndarray, frames: list[int], floor_db: float | None = None,
            q: float = 50.0) -> float | None:
    """Median energy 60–300 ms after the given phrase-end frames, relative to
    the 100 ms before (dB). A reverberant room keeps it high; a dry booth drops
    it toward silence. ``floor_db`` removes a steady noise floor first, so
    crowd/separation residue is not mistaken for room echo."""
    vals = []
    floor = 0.0 if floor_db is None else 10 ** (floor_db / 10)
    for k in frames:
        pre = e[max(0, k - 4): k + 1]
        post = e[k + 3: k + 12]  # 60–240 ms: inside the pause
        if len(pre) < 3 or len(post) < 6:
            continue
        p_pre = np.mean(10 ** (pre / 10)) - floor
        p_post = max(np.mean(10 ** (post / 10)) - floor, p_pre * 1e-4)
        if p_pre <= 0:
            continue
        vals.append(10 * np.log10(p_post / p_pre))
    return float(np.percentile(vals, q)) if len(vals) >= 2 else None


def phrase_ends_from_words(job: dict, speaker: str, min_gap: float = 0.35) -> list[float]:
    """Times (original timeline) where this speaker stops for at least ``min_gap``
    — from Whisper word timestamps, so they are real pauses, not dips."""
    segs = sorted(job.get("segments") or [], key=lambda s: s["start"])
    words = [(w["start"], w["end"], s.get("speaker_id")) for s in segs for w in (s.get("words") or [])
             if w.get("end") is not None]
    words.sort()
    ends = []
    for (s0, e0, spk), nxt in zip(words, words[1:] + [(1e9, 1e9, None)]):
        if spk == speaker and nxt[0] - e0 >= min_gap:
            ends.append(e0)
    return ends


def tail_ratio(x: np.ndarray, sr: int) -> float | None:
    """Tail measure at phrase ends detected on ``x`` itself (clean dry speech)."""
    return tail_at(env_db(x, sr), offsets(x, sr))


def rt60_at(e: np.ndarray, frames: list[int], floor_db: float) -> float | None:
    """Decay time from the slope after known phrase ends, above the noise floor."""
    slopes = []
    for k in frames:
        seg = e[k + 1: k + 14]
        seg = seg[seg > floor_db + 6]  # only the part of the decay above the floor
        if len(seg) < 4 or seg[0] - seg[-1] < 6:
            continue
        slope = np.polyfit(np.arange(len(seg)) * FRAME, seg, 1)[0]
        if slope < -20:
            slopes.append(slope)
    if len(slopes) < 2:
        return None
    return float(np.clip(-60.0 / np.median(slopes), 0.15, 2.0))


def rt60(x: np.ndarray, sr: int) -> float | None:
    """Decay time from the slope of phrase-end decays (blind, speech-only)."""
    e = env_db(x, sr)
    slopes = []
    for k in offsets(x, sr):
        seg = e[k + 1: k + 12]  # 20–240 ms after the offset
        if len(seg) < 6 or seg[0] - seg.min() < 10:
            continue
        t = np.arange(len(seg)) * FRAME
        slope = np.polyfit(t, seg, 1)[0]  # dB per second (negative)
        if slope < -20:
            slopes.append(slope)
    if len(slopes) < 2:
        return None
    return float(np.clip(-60.0 / np.median(slopes), 0.15, 2.0))


# ── processing ──────────────────────────────────────────────────────────────

def eq_filter(f, orig_db, dub_db, sr, *, max_boost=10.0, max_cut=24.0, taps=2047):
    gain = smooth_octave(f, orig_db) - smooth_octave(f, dub_db)
    band = (f >= 80) & (f <= 12000)
    gain -= np.average(gain[band], weights=None)  # EQ shape only; loudness is set later
    gain = np.clip(gain, -max_cut, max_boost)
    gain[f < 60] = -max_cut
    freq = np.concatenate([[0.0], f[1:-1] / (sr / 2), [1.0]])
    amp = 10 ** (np.concatenate([[gain[0]], gain[1:-1], [gain[-1]]]) / 20)
    return signal.firwin2(taps, freq, amp), gain


def room_ir(rt: float, sr: int, seed: int = 7) -> np.ndarray:
    n = int(sr * min(2.5, 1.3 * rt + 0.05))
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    ir = rng.standard_normal(n) * np.exp(-6.9078 * t / rt)
    ir[: int(0.006 * sr)] = 0.0  # pre-delay: no early comb with the dry signal
    b, a = signal.butter(2, 6000 / (sr / 2), "low")  # air absorption
    ir = signal.lfilter(b, a, ir)
    return (ir / np.sqrt(np.sum(ir ** 2))).astype(np.float32)


def add_room(x: np.ndarray, ir: np.ndarray, wet_db: float) -> np.ndarray:
    wet = signal.fftconvolve(x, ir)[: len(x)]
    return x + wet * (10 ** (wet_db / 20))


# A handheld stage mic through a PA is mostly direct sound: past about -12 dB
# of added room the dub turns echoey, whatever a noisy measurement asks for.
WET_MIN, WET_MAX, WET_DEFAULT = -35.0, -12.0, -20.0
#: Typical small club / comedy stage when too few pauses exist to measure.
DEFAULT_RT60 = 0.6


def calibrate_wet(lines: list[np.ndarray], ir: np.ndarray, sr: int, target: float | None
                  ) -> tuple[float, float | None, float | None]:
    """Wet level (dB re dry) whose phrase tails measure like the original's.

    Phrase ends are found once on the DRY dub (unambiguous there) and the
    processed signal is measured at those same frames, so more reverb always
    means longer tails and the bisection converges. Returns
    (wet_db, dry_tail_db, matched_tail_db)."""
    probe = np.concatenate([np.pad(c, (0, int(0.4 * sr))) for c in lines])
    ends = offsets(probe, sr)
    dry_tail = tail_at(env_db(probe, sr), ends)
    if target is None or len(ends) < 2 or dry_tail is None:
        return WET_DEFAULT, dry_tail, None
    if target <= dry_tail:
        return WET_MIN, dry_tail, dry_tail
    lo, hi = WET_MIN, WET_MAX
    for _ in range(14):
        mid = (lo + hi) / 2
        got = tail_at(env_db(add_room(probe, ir, mid), sr), ends)
        if got is None or got < target:
            lo = mid
        else:
            hi = mid
    wet = (lo + hi) / 2
    return wet, dry_tail, tail_at(env_db(add_room(probe, ir, wet), sr), ends)



def line_table(job: dict, lang: str) -> list[dict]:
    """Each dubbed line: speaker, source span (original timeline), dub span (track timeline)."""
    track = job["dubbed_tracks"][lang]
    src = track.get("source_segments") or []
    fitted = ((job.get("fit_plans") or {}).get(lang) or {}).get("fitted_segments")
    dub_spans = [(c["start"], c["end"]) for c in fitted] if fitted else [(s["start"], s["end"]) for s in src]
    segments = job.get("segments") or []
    rows = []
    for k, (s, d) in enumerate(zip(src, dub_spans)):
        mid = (float(s["start"]) + float(s["end"])) / 2
        spk = next((seg.get("speaker_id") for seg in segments
                    if float(seg["start"]) <= mid <= float(seg["end"])), None)
        rows.append({"i": k, "speaker": spk or "Speaker", "src": (float(s["start"]), float(s["end"])),
                     "dub": (float(d[0]), float(d[1]))})
    return rows


def ltas_distance(f, a_db, b_db) -> float:
    band = (f >= 100) & (f <= 8000)
    diff = smooth_octave(f, a_db) - smooth_octave(f, b_db)
    diff = diff[band] - np.mean(diff[band])
    return float(np.sqrt(np.mean(diff ** 2)))


def _r(v):
    return None if v is None else round(v, 1)


def process(job: dict, lang: str, dub: np.ndarray, vocals: np.ndarray, sr: int) -> tuple[np.ndarray, dict]:
    """The matched voice track (same length as ``dub``) and what was measured."""
    lines = line_table(job, lang)
    v_env = env_db(vocals, sr)
    floor_db = float(np.percentile(v_env, 10)) if len(v_env) else -90.0
    all_ends = sorted({int(t / FRAME) for spk in {r["speaker"] for r in lines}
                       for t in phrase_ends_from_words(job, spk)})
    measured_rt = rt60_at(v_env, all_ends, floor_db)
    global_rt = measured_rt or DEFAULT_RT60
    out = np.zeros(len(dub) + int(2.5 * sr), dtype=np.float32)
    ir = room_ir(global_rt, sr)
    # 25th percentile: residual crowd fills many pauses; the quietest are the room.
    target_tail = tail_at(v_env, all_ends, floor_db, q=25.0)
    stats = {"version": VERSION, "rt60_s": round(global_rt, 3), "rt60_measured": measured_rt is not None,
             "phrase_ends": len(all_ends), "speakers": {}, "lines": []}

    speaker_fir: dict[str, np.ndarray] = {}
    for spk in sorted({r["speaker"] for r in lines}):
        mine = [r for r in lines if r["speaker"] == spk]
        orig_chunks = regions(vocals, sr, [r["src"] for r in mine])
        dub_chunks = regions(dub, sr, [r["dub"] for r in mine])
        if not orig_chunks or not dub_chunks:
            orig_chunks, dub_chunks = [vocals], [dub]
        f, o_db = ltas(orig_chunks, sr)
        _, d_db = ltas(dub_chunks, sr)
        fir, gain_curve = eq_filter(f, o_db, d_db, sr)
        eqd = [signal.fftconvolve(c, fir, mode="same").astype(np.float32) for c in dub_chunks]
        _, e_db = ltas(eqd, sr)
        speaker_fir[spk] = fir
        stats["speakers"][spk] = {
            "lines": len(mine),
            "spectral_distance_db": {"before": round(ltas_distance(f, o_db, d_db), 2),
                                     "after_eq": round(ltas_distance(f, o_db, e_db), 2)},
        }

    all_dub = regions(dub, sr, [r["dub"] for r in lines])
    eq_all = [signal.fftconvolve(c, speaker_fir[r["speaker"]], mode="same")
              for c, r in zip(all_dub, lines)] if len(all_dub) == len(lines) else all_dub or [dub]
    wet, dry_tail, matched = calibrate_wet(eq_all, ir, sr, target_tail)
    stats["room"] = {"tail_db": {"original": _r(target_tail), "dub_before": _r(dry_tail),
                                 "dub_after": _r(matched)}, "wet_db": round(wet, 1)}

    fade = int(0.01 * sr)
    for r in lines:
        a, b = int(r["dub"][0] * sr), int(r["dub"][1] * sr)
        clip = dub[max(0, a): min(len(dub), b)]
        if len(clip) < int(0.05 * sr):
            continue
        clip = signal.fftconvolve(clip, speaker_fir[r["speaker"]], mode="same")
        clip = add_room(np.pad(clip, (0, int(0.6 * sr))), ir, wet)
        src = regions(vocals, sr, [r["src"]]) or regions(
            vocals, sr, [x["src"] for x in lines if x["speaker"] == r["speaker"]]) or [vocals]
        target = level_db(src[0], sr)
        gain = float(np.clip(target - level_db(clip, sr), -12, 12))
        clip = clip * 10 ** (gain / 20)
        clip[:fade] *= np.linspace(0, 1, fade)
        out[a: a + len(clip)] += clip[: len(out) - a]
        stats["lines"].append({"i": r["i"], "speaker": r["speaker"], "gain_db": round(gain, 1)})
    out = out[: len(dub)]
    peak = float(np.max(np.abs(out))) if len(out) else 0.0
    if peak > 0.98:
        out *= 0.98 / peak
    return out.astype(np.float32), stats


def _load(path: str, sr: int | None = None) -> tuple[np.ndarray, int]:
    audio, rate = sf.read(path, dtype="float32", always_2d=False)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr is not None and rate != sr:
        audio = signal.resample_poly(audio, sr, rate).astype(np.float32)
        rate = sr
    return audio, rate


def match_track(job: dict, lang: str, track_path: str, vocals_path: str, out_dir: str) -> str:
    """Path of the matched voice track, rebuilt only when the dub changed."""
    stat = os.stat(track_path)
    key = f"v{VERSION}_{lang}_{int(stat.st_mtime_ns)}_{stat.st_size}"
    out_path = os.path.join(out_dir, f"matched_{key}.wav")
    if os.path.exists(out_path):
        return out_path
    dub, sr = _load(track_path)
    vocals, _ = _load(vocals_path, sr)
    matched, stats = process(job, lang, dub, vocals, sr)
    tmp = out_path + ".tmp.wav"
    sf.write(tmp, matched, sr, subtype="PCM_24")
    os.replace(tmp, out_path)
    Path(out_path).with_suffix(".json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return out_path
