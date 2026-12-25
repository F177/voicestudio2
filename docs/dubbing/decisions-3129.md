# Dubbing quality work (#3129): decisions log

Running record of what changed in the dubbing pipeline on this fork, why, what
was measured, and what was rejected. Newest topics last. Test material is the
six stand-up shorts in `videotest/`; the quick check is the
"2 chairs 1 show" short (58 s, two speakers, crowd work). Target is Brazilian
Portuguese (pt-BR), translated by a local LLM (Ollama, qwen2.5:14b), voiced by
Fish Audio Drama 3 (`audiocpp-drama3`).

## 1. Accent: pt-BR clones sounded American or European

**Problem.** Cloned voices switched accent from line to line and often sounded
European or American instead of Brazilian.

**Findings.**
- Drama 3 has no language or accent setting; a clone speaks the target text
  with its reference speaker's accent. An English speaker reads Portuguese with
  an American accent.
- The dub pipeline drew a fresh random seed for every line, so each line
  re-rolled the accent.
- Drama 3 requires the reference transcript; it cannot be dropped to weaken
  the English prior.
- Listening test (`scripts/drama3_tag_test.py --set accent`, comedian clone,
  two seeds): fixed and random seeds both sounded strongly American; the
  `[Brazilian accent]`, `[Brazilian Portuguese]` and `[sotaque carioca]` tags
  all sounded Brazilian and kept every word.

**Decisions.**
- Every line of a pt-BR dub gets a leading `[Brazilian accent]` tag, ahead of
  emotion tags (`AudioCPPDrama3Backend.accepts_dialect`). The dialect travels
  with the generate and preview requests; only engines that declare
  `accepts_dialect` receive it, and lines whose language differs from the
  dub's do not.
- Each cloned speaker also gets one stable seed (`speaker_seed`, CRC32 of the
  speaker key), so lines stop drifting. Opt-in per engine
  (`seeds_cloned_speakers`); other engines are unchanged.

**Rejected.** A fixed seed alone (consistent but still American). A pt-BR
"anchor" re-clone (not needed once tags worked).

**Open.** Only pt-BR has a tested tag. Other dialects need the same probe.

## 2. Crowd work: the audience's replies came out in the comedian's voice

**Problem.** "Who you here with?" / "I'm his cousin." The reply was transcribed
into the comedian's line and voiced by the comedian's clone.

**Findings (2-chairs).**
- The reply is in the separated vocals (0 dB vocals-to-mix), so separation is
  not removing it.
- pyannote gives it no turn of its own (too short and quiet), with or without
  `min_speakers=3`.
- Speaker embeddings cannot separate sentences this short: "I'm his cousin."
  scored 0.46 against the comedian's centroid while his own "Who you here
  with?" scored 0.28.
- Loudness does separate them: the comedian's sentences measure -11.7 to -16.9
  dBFS on the vocals stem; the replies -21 ("Yeah."), -30 ("I'm his
  cousin."), -37 ("Jake."), -39 ("Logan.").

**Decision** (`services/offmic_speech.py`, run during transcription): a
sentence of at most 3 s that is at least 6 dB below its speaker's median
sentence level is off-mic. Its words leave the dubbed line (the line is split
around it, so the dub never plays over it) and that stretch of the original
vocals is copied into the background bed, so the reply stays audible in its own
voice. The untouched bed is kept (`no_vocals_base_path`) and each
transcription rebuilds from it. 2-chairs: exactly the four replies found.

**Rejected.** Embedding-based re-splitting (unreliable on short sentences).
Dubbing the replies with a second voice (possible later as an option; keeping
the original is what professional crowd-work dubs do).

**Open.** Spot-check the other videos' detections; one lone "on" in the
Christmas short looks suspicious. Overlapping speech (see 6) is not handled.

## 3. Fragmented lines from unpunctuated transcripts

**Problem.** Whisper sometimes returns a stretch with no punctuation or
capitals, cut every few seconds wherever its window ended ("he know what" |
"he came for all right"). Clean-up merges on punctuation, so these fragments
were translated one by one.

**Decisions.**
- Clean-up re-cuts runs of one speaker's unpunctuated lines from their words:
  at sentence ends, at pauses of 1 s or more, then at the longest pause inside
  any piece still over 9 s (nearest the middle when pauses tie). A single
  unpunctuated line over 9 s or holding a real pause is re-cut too.
- When forced alignment skips a line, its words are spread evenly over it and
  carry no pauses. Those words are now flagged `estimated`, and transcription
  re-times them onto the voiced stretches of the separated vocals, so the real
  pauses come back before clean-up runs.

**Limit.** The re-timing places words in proportion to their length, so a
pause can land a few words off when the speaker changes pace (measured: the
2-chairs pause landed after "he's at a" instead of after "shut up"). Real
alignment of the skipped lines would fix it.

## 4. Invented Welsh in an English video

**Problem.** In the Jimmy Carr short, the second 30 s transcription chunk
auto-detected Welsh and came back as an invented Welsh transcript, which was
then dubbed.

**Decision.** Later chunks are transcribed in the language the earlier chunks
detected (a manual source language still wins). `OMNIVOICE_TRANSCRIBE_LOCK_LANGUAGE=0`
restores per-chunk detection for genuinely multilingual sources.

## 5. Translation saw one line at a time

**Problem.** Each line went to the LLM alone, with only a whole-video theme
summary and glossary: no neighbouring lines, no speaker, no time budget.
Fragments were guessed at; punchlines lost their setup; the model padded short
replies ("Estou aqui com ele, sou primo dele" for "I'm his cousin").

**Options considered.**
- A. Per-line context window: the line plus its neighbours, speaker and time
  budget; output stays one line.
- B. Whole scene per call: numbered lines in, JSON out; best coherence, but a
  14B local model may drop, merge or renumber lines and runs into its 8192-token
  context on long videos, so it needs batching, validation and a fallback.

**Decision: A first** (`services/translation_scene.py`).
- The neighbours (3 before, 2 after, original text, from the job's full
  transcript so re-translating one line still sees its scene), the speaker and
  "about N s, about as short as the original's N characters" go in the
  system prompt; the user message is still the single line. Small models
  translate whatever the user turn holds, so this keeps the output to one line
  and the existing format checks working.
- Every prompt now says to translate only what the line says, with no added
  words, replies or details.
- If a reply comes back far longer than the line (over 2.2x and +60
  characters), the model translated the scene too; the line is retried once
  without the scene.
- `OMNIVOICE_TRANSLATE_CONTEXT_LINES` sets the window; 0 turns it off.
- The reflect (polish) pass still sees only the line, to keep it from pulling
  in context. Revisit if fragments still come out stiff.

**Next.** B, with A as its fallback, if A is not enough.

## 5b. First listening of the six dubs (2026-11-20)

Feedback: 2-chairs and Christmas good; BTS, DIVORCE and Jimmy Carr "not
translated at all"; Once badly out of sync with English lines left in.

**"Not translated" was the player, not the dub.** Every exported MP4 held the
original English as audio track 1 and the dub as track 2 (flagged default).
Language detection on each track: all six dub tracks are Portuguese. A player
that ignores the default flag plays track 1. **Decision:** the dub tracks come
first, the original last (`dub_export`), so any player plays the dub.

**Once was out of sync because lines ignored the performer's pauses.**
- The comedian asks short questions between seconds of laughter ("Tall,
  skinny, what?" … "Black kid?" … "That's your son?"). They were one 16.7 s
  line; the Portuguese, one fluent sentence, ran through the laughs.
- Root cause 1: the dub's chunk transcriber passed on only Whisper's
  segment-level `chunks` and dropped its per-word times, so **every word in
  every dub was spread evenly over its Whisper segment**. Nothing downstream
  (line cuts, word-level speaker re-splits, off-mic detection, karaoke) ever
  saw a real pause. **Decision:** pass the ASR's `segments[].words` through,
  shifted to the recording timeline (`shift_timed_segments`).
- Root cause 2: the short-fragment rule merged a short line into the same
  speaker's neighbour at any distance, gluing beats back together.
  **Decisions:** a pause of 1 s or more ends a line when it is built
  (`KEEP_APART_GAP`), and a short line is no longer merged across such a
  pause (ultra-short stray tokens still fold into their speaker's line).

**Whisper's voice-activity filter cost the transcript its punctuation.**
After the fixes above, Once still came out as "tall skinny what black kid
that's" with no punctuation, so the pause cuts fell mid-phrase ("adopted hold"
| "on is your husband black") and the translator padded the fragments. Same
model, same 30 s of vocals, four decode settings:

| vad_filter | condition_on_previous_text | result |
|---|---|---|
| on | off / on | "tall skinny what black kid that's your son you see…" |
| off | off / on | "I haven't met you in like... Tall, skinny, what? Black kid? That's your son? … Adopted? Hold on, hold on. That's my daughter." |

With the filter on, Whisper also dropped words, including the mother's
"That's my daughter." Silero VAD glues the speech pieces together and Whisper
loses the context between them. **Decision:** when the dub transcribes
separated vocals (music and crowd already removed; line starts are snapped to
speech afterwards), faster-whisper runs with `vad_filter=False`. Mixed-audio
transcription keeps the filter. Watch for Whisper inventing text in long
silences ("Thanks for watching"), the usual cost of running without VAD.

**Diarization split one comedian into four speakers** on Once, so his lines
got different cloned voices. Not addressed yet.

**Re-run with all of the above (`dub_results5`, 6/6 ok).** The dub is audio
track 1 in every export. Once is now punctuated sentences cut at the laughs
("Tall, skinny, what? Black kid?" … "That's your son? You see what I see,
right? Adopted?" … "Hold on, hold on."), 1 of 12 lines needed speeding up, and
the mother's lines ("I haven't met you in like...", "That's my daughter.",
"What?") stay in her own voice. Remaining on Once is translation quality:
"He passed." → "Ele passou." (should be "faleceu"), "Hold on." → "Pega leve",
"What did you wash him?" loses the joke, and "Adopted?" is padded.

**Still heard in English after the track-order fix.** The listened file was
byte-identical to the pod's, and language detection in 10 s windows found
track 1 Portuguese for the whole Jimmy Carr video, track 2 English. The dub
track had no language tag: MP4 keeps only three-letter codes and we wrote
"pt", so the tag was dropped while the original kept "und". **Decision:** tag
dub tracks with ISO 639-2 codes (`container_language_tag`, "pt-BR" → "por").
For listening tests, single-track Portuguese copies remove any player choice
(`DUBS_PT_only`). Which player was used is not yet known.

**Translation errors seen:** "he passed" (died) became "he just passed by";
"sure that was pretty" was padded into a long invented sentence; the
Jimmy Carr catchphrase "I'm sorry you feel that way" came out three different
ways, which breaks the running joke. Candidates: a glossary entry for repeated
catchphrases, and the scene context (5) for idioms like "passed".

## 5c. English word endings at the end of dubbed lines

**Report.** On Jimmy Carr, "the end of an English word leaks" at 21 s, 27 s
and 35 s, exactly where lines end. The fix must work for any video.

**Findings.** The background bed is clean there (no intelligible speech; the
"Match original" room is a synthetic impulse response, not the original's
echo). The generated lines themselves run on: 7 of 8 Drama 3 lines carried
0.3-0.9 s of voiced audio after their last word, as loud as the speech, which
the ASR heard as fragments ("Per esempio.", "Gracias por ver el video.",
"Feliz!"). The existing `trim_speech_padding` only removes silence below
-50 dB, so it never touched them.

**Decision** (`services/tail_guard.py`, wired in `dub_generate`): each
generated line is transcribed with word times by the ASR the user already has
installed (never a new download; without an ASR model the guard is off), the
last words of the requested text are found in it, and the audio is cut
0.18 s after them with a 40 ms fade. If the recognition does not cover at
least 60 % of the line, or the last word is not found, nothing is cut. On for
engines that declare `trims_generated_tail` (Drama 3);
`OMNIVOICE_DUB_TAIL_GUARD=all|off` overrides. Re-dub of Jimmy Carr: 7 of 8
lines cut by 0.2-0.66 s; what remains after the last word is 0.1-0.33 s, the
safety margin and fade. Cost: one ASR pass per line.

**Open: a moment of European Portuguese (Jimmy Carr, 44 s).** Same line had
the loudest leftover; re-listen after the guard before treating it as an
accent problem.

## 5d. Profanity was softened; accent drifts late in long lines

**Profanity.** Nothing in the pipeline censors, but the local LLM softened on
its own and inconsistently: "Fuck you" became "que se dane" in one line and
"se foda" in the next; "you might as well have shat in their oven" became
"você estragou tudo", losing the joke. **Decision:** translation and polish
prompts both say to keep profanity, insults, slang and crude jokes as strong as
the original (`_REGISTER_RULE`); a user's style brief can still ask for a
clean version.

**Accent drift at 40-42 s (Jimmy Carr).** The line is three sentences ("Boa
sorte é legal, né? Boa sorte. Mas acrescente as palavras com isso.") and the
American accent comes back near its end, as if the `[Brazilian accent]` tag at
the line's start fades over a long line. Candidate: repeat the tag at every
sentence start. Probe (clone of the same speaker, two seeds): both variants keep
every word and never read the tag aloud; the accent itself is being judged by
ear (`teste_sotaque_frases`).

## 5e. Human review: lines and speakers before the dub, takes after it

**Request.** Review the automatic line breaks and speakers before dubbing,
then review the dub and fix imperfections. Decided with the user: review is
guided but never required; a bad line is fixed by generating three takes and
picking one; both passes ship together.

**What already existed.** Split, merge, insert and delete lines; per-line
speaker reassignment and new speakers; per-line preview; "regenerate changed";
QC signals; a Review mode (Settings, on by default) with checkpoint banners
after transcription and after the dub; a player that plays a time range and
switches between the original and dubbed audio. The review is built on these
instead of a parallel workflow.

**Added.**
- Per-line review state for two passes (`review.transcript`, `review.dub`),
  a progress count, and "next to review" that, in the dub pass, visits
  suspicious lines first (translation failure, line that does not fit, sped
  up 1.25x or more, recognition that disagrees with the text). Toggling it is
  not a content edit: QC results and fingerprints stay.
- Per line: play only that line in the original, play it in the dub.
- Takes (`POST /dub/takes/{job}`): three takes of a line with new seeds,
  voiced exactly like the render (shared `resolve_auto_reference`, the
  direction's tags, the dialect's accent, the tail guard, the same mastering).
  Picking one stores its seed on the line (`DubSegment.seed`) and re-renders
  only that line. Drama 3 is deterministic per seed (same file byte for byte),
  so the render reproduces the picked take. The seed is part of the line's
  fingerprint only when set, so earlier hashes stay valid. Takes are offered
  for voices cloned from the video; a saved designed voice's seed is its
  identity, so it is not varied.
- The automatic pass now opens the matching review: a finished transcript
  shows the line pass, a finished dub shows the audio pass.

## 5f. Automatic quality score

**Why.** Every verdict so far came from one person listening to six clips.
Changes need a number that can run on many videos.

**What it measures** (`services/dub_quality.py`, run by `scripts/dub_quality.py`),
per line, then a duration-weighted score per video:

| Sub-score | Measurement | Catches |
|---|---|---|
| intelligibility (20 %) | the dub transcribed again vs the text it should say (CER); words heard after the line's last word | garbled speech, dropped words, the engine running on |
| language (10 %) | language the line is heard in | English leaking into the dub |
| sync (25 %) | voiced-frame overlap of dub and original speaker, line-relative even when the video was retimed; seconds of dub over the performer's silence and of silence over their speech | talking through a laugh, late or missing lines |
| voice (15 %) | speaker-embedding similarity to the speaker's original speech; per-speaker consistency across lines | wrong or drifting voice, one person split into several voices |
| length (10 %) | target vs source length | padded translations |
| meaning (20 %) | local LLM judge (Ollama), fixed issue list | wrong meaning ("he passed"), invented content, softened profanity, lost joke |

Grades: 85+ very good, 70+ good, 50+ fair. Missing measurements are left out
and the weights renormalised, never scored as zero. The report lists each
video's five worst lines with readable reasons.

**Not measured yet.** Brazilian vs European accent (no reliable local
classifier); naturalness (the older `dub_scoreboard.py` has UTMOS; it needs a
torch.hub download, so it was left out of this tool).

**Calibration pending.** Thresholds are first estimates. Check: the run the
user judged bad (`dub_results3`: Once out of sync) must score clearly below the
fixed run (`dub_results5`), with Once's sync sub-score showing the difference.

## 6. Known hard problems (no general solution)

- **Overlapping speech.** Two people talking at once: separation bleeds on real
  recordings with a crowd and a room, Whisper writes one stream, and the
  overlap is given to one speaker. Studios handle it with human adaptation.
- **Wordplay and cultural jokes.** A pun often has no target-language
  equivalent that also fits the same seconds; human adapters rewrite the joke.

## 7. Backlog

Easy: speaker-count hint to diarization; accent probes for other dialects.
Medium: LLM punctuation and regrouping of the transcript before translation
(keeping word times and speakers); real alignment for skipped lines; automatic
scoring (back-transcribe the dub, speaker similarity, timing) so changes can be
judged without listening to every dub. Larger: option B translation; a second
voice for audience replies as an option.

Infrastructure: the RunPod pod has no network volume (wiped twice; about
45 minutes to restore). Work on this fork is not committed yet.
