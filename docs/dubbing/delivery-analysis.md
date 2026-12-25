# Delivery analysis: carry the original performance into the dub

`POST /dub/detect-delivery/{job_id}` reads how each source line was performed
and suggests a **Direction** for it. It is read-only: the client applies the
suggestions to the Direction field, where they stay editable. The request body
is the same as the prosody mirror's (`{"segments": [{id, start, end, speaker_id}]}`).

Three local signals per line, from the speech-only stem (see
[Separation](separation.md) — crowd laughter in the voice stem would otherwise
be read as the speaker laughing):

| Signal | Model | Directions |
|---|---|---|
| Emotion | emotion2vec+ large (`emotion2vec/emotion2vec_plus_large`) | `angry`, `happy`, `sad`, `surprised`, `fearful` when its confidence is ≥ 0.6 |
| Non-verbal | AudioSet AST (`MIT/ast-finetuned-audioset-10-10-0.4593`) | `laughing`, `sighing` (the speaker's own) |
| Prosody | the existing prosody mirror | `energetic`, `urgent`, `calm`, `whispered`, `announcing`, `quick`, `slow` |

A sad voice drops a contradicting `energetic`/`urgent` cue; prosody never
infers emotion. The emotion and non-verbal models run in their own virtualenv
through `scripts/delivery_analyzer.py`:

```bash
uv venv ~/.venvs/analysis --python 3.11
uv pip install --python ~/.venvs/analysis/bin/python torch torchaudio \
  --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ~/.venvs/analysis/bin/python funasr transformers soundfile scipy numpy
export OMNIVOICE_DELIVERY_ANALYZER_PYTHON=~/.venvs/analysis/bin/python
```

Without it the endpoint returns prosody-only directions and `acoustic.available`
is `false` with the reason.

## How engines use directions

Directions use the director taxonomy (`services/director.py`), which now also
has `excited`, `sarcastic`, `shouting` and the `nonverbal` dimension
(`laughing`, `sighing`). Fish Audio Drama 3 voices them as inline tags — at most
one non-verbal sound and one delivery per line, and only tags that passed
`scripts/drama3_tag_test.py` (every word kept, no runaway reaction):

| Direction | Drama 3 tag |
|---|---|
| laughing / sighing | `[laughs]` / `[sighs]` |
| whispered | `[whispering]` |
| shouting, announcing, projected | `[shouting]` |
| angry, sad, surprised, sarcastic, happy | `[angry]`, `[sad]`, `[surprised]`, `[sarcastic]`, `[happy]` |
| excited, energetic, urgent, frantic | `[excited]` |

Tags typed into the line itself (for example a `[laughs]` mid-sentence) win
over the direction.
