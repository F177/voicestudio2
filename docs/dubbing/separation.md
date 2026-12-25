# Separation: keep the audience in the background

Dubbing replaces the original *voice* and keeps everything else. By default
VoiceStudio separates with Demucs (`htdemucs --two-stems vocals`), which splits
**voice from music**. Audience laughter, applause, whistles and shouts are
human sounds, so Demucs puts them in the voice stem — and a dub that replaces
the voice deletes them. Stand-up, live shows and talk shows come out with a
silent audience.

## Crowd-aware separation (RoFormer chain)

With `OMNIVOICE_SEPARATOR=roformer_crowd` the job is separated in three stages
with the [`audio-separator`](https://github.com/nomadkaraoke/python-audio-separator) CLI:

| Stage | Model | Result |
|---|---|---|
| 1 | BS-RoFormer (viperx, `model_bs_roformer_ep_317_sdr_12.9755`) | vocals / instrumental |
| 2 | Mel-RoFormer Crowd (aufr33 & viperx, `mel_band_roformer_crowd_aufr33_viperx_sdr_8.7144`) on the vocals | crowd / speech |
| 3 (optional) | Mel-RoFormer De-Reverb (anvuew, `dereverb_mel_band_roformer_anvuew_sdr_19.1729`) on the speech | reverb-free speech |

The job then holds:

- `vocals.wav` — **speech only**, with its room (transcription, delivery analysis, Match original).
- `no_vocals.wav` — **instrumental + crowd**: laughter and applause stay under the dub.
- `vocals_dry.wav` — reverb-free speech, used **only for clone references**, so
  clones are dry and the room is added back at mix time.

Measured on a 3-minute stand-up short: the Demucs-style background was active
7% of the time (about −31 dB, effectively silent); with the crowd stem it rose
by 7 dB and carried the audience, which overlapped speech 23% of the time.

## Setup

```bash
uv venv ~/.venvs/separator --python 3.11
uv pip install --python ~/.venvs/separator/bin/python "audio-separator[gpu]"
export OMNIVOICE_SEPARATOR=roformer_crowd
export OMNIVOICE_AUDIO_SEPARATOR_BIN=~/.venvs/separator/bin/audio-separator
export OMNIVOICE_AUDIO_SEPARATOR_MODELS=~/.cache/audio-separator   # optional model cache
```

`scripts/runpod-dev.sh` does this by default (`SEPARATOR=demucs` opts out).
Models download on first use (~1 GB in total). The separator has its own
virtualenv because its ONNX/torch pins are not the app's.

If the chain fails for any reason, the job falls back to Demucs automatically
and the log says why. If only the de-reverb stage fails, clones use the
speech with its room, as before.

The RoFormer checkpoints are community models without a documented licence;
review them before commercial use.
