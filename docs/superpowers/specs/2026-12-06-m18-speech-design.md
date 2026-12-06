# M18 · Speech-to-text (Whisper) — design

Status: draft for approval. Approach chosen by the user ("yes" to: clips spoken by macOS's own
voices, a spike, then this design); everything else here is Claude's call (the user delegates
technical and pedagogy calls).

## Why

Part G ("Beyond text", optional) shows that the course's ideas carry over to models that aren't
text-only chat models. M18 is the second: a model that listens. It is also the course's first
**encoder-decoder** model (every earlier model was decoder-only), and its first full fine-tune
since M5. The domain is one the learner already knows: **notes dictated about this course**
("Fine-tune Qwen with LoRA rank 8, then export the GGUF at Q4_K_M"). Whisper mishears exactly
those words ("Valid Jason", "KV cash", "Lama.CPP", "Lollarang 4"), which is COURSE.md's
"why domain words get misheard" made concrete.

## Goals / non-goals / anti-goals

Goals
- The learner sees what Whisper receives: a waveform at 16 kHz, padded to 30 seconds, turned into
  a log-mel spectrogram (80 × 3000), and how the encoder and decoder split the work.
- They score transcripts with word error rate (WER) they compute themselves, after normalising
  text, and see why normalising matters.
- They fine-tune Whisper small's decoder (encoder frozen) on MPS and beat the base model on clips
  in **unseen voices and unseen sentences**, with an interval (M11).

Non-goals
- Real recordings or a downloaded speech dataset; accents beyond what macOS voices give.
- Training the encoder; timestamps; languages other than English; streaming.
- Export to whisper.cpp or MLX (COURSE.md's old stretch: new dependencies). Replaced by "test it
  on your own voice" (below).

Anti-goals
- A test set that rewards memorised sentences: the test uses held-out voices **and** held-out
  sentence templates (the spike showed both versions memorise sentence patterns).
- A checkpoint graded on "the files exist": the tuned WER must beat the base WER, interval above
  zero.
- Hiding cost: every run reports time and peak memory.

## Constraints

- Mac with 36 GB, other apps ~20 GB: script peak ≤ 16 GB, lesson ≤ 12 GB.
- Download: `openai/whisper-small` (~970 MB, MIT licence) once. No new Python dependency: audio
  is written by macOS `say` as 16-bit 16 kHz WAV and read with the standard `wave` module and
  numpy; the spectrogram comes from `transformers`' `WhisperFeatureExtractor` (numpy, no
  torchaudio); WER is the learner's own code (no `jiwer`).
- `say` must run **one clip at a time, with a timeout** (6 in parallel hung for hours in the
  spike). One at a time is ~0.8 s per clip.
- Voices: macOS ones. `train.py` checks the needed voices exist and names any missing one with
  how to add it (System Settings › Accessibility › Spoken Content › System voice › Manage Voices).
- Course conventions as M7–M17 (starter/solutions/root exercises, answers with hashes, hints,
  module.toml, README with glossary, lesson = starter, video, CHANGELOG, COURSE.md, tiny mode,
  `FTCOURSE_OUTPUTS`/`FTCOURSE_SOLUTIONS`).

## Approaches

1. **Clips spoken on the learner's Mac by `say` (chosen).** No dependency, no download, exact
   transcripts, deterministic on a given macOS, accents from US/UK/Indian/Australian/Irish/South
   African voices. Synthetic speech (said plainly in the README).
2. Kokoro clips made by the course author and committed: better voices, but 50–100 MB of audio
   in git, and Kokoro is an author-only dependency.
3. A public accented-speech dataset: real voices, but audio-decoding dependencies, licences, a big
   download, and no control over the domain-word story.

Model: Whisper small (244 M parameters, the size COURSE.md names) over base (74 M, makes too few
interesting mistakes to fix) and medium (769 M, slow on MPS).
What to train: the decoder with the encoder frozen (chosen, below) over LoRA on the decoder
(kept as the stretch `--lora`).

## Spike results (2026-12-06, throwaway code in the session scratchpad)

600 training clips in 10 voices, 100 test clips in 4 other voices; 23 test clips from 4 sentence
templates never used in training. Batch 8, AdamW, greedy decoding, `language="en"`,
`task="transcribe"`. WER on lowercased text with punctuation removed.

| | WER, all test | WER, unseen templates | train | peak |
|---|---|---|---|---|
| base | 29.0% | 25.0% | – | – |
| decoder (encoder frozen), lr 1e-5, 300 steps | 7.9% | **11.3%** | 5.5 min | 6.2 GB |
| LoRA r=16 α32 on decoder q/k/v/out, lr 1e-3, 300 steps | 7.7% | 15.4% | 4.9 min | 4.9 GB |

- Training loss is ~0 by step 100 in both: 300 steps is far more than needed.
- What remains is partly formatting ("Q4KM" vs "Q4_K_M", "Q8-0" vs "Q8_0"): the scorer must
  normalise those away (exercise 3), so WER counts misheard words, not spelling conventions.
- LoRA copied training sentence patterns into unseen ones ("with QLoRA rank 16", dropping "at").

## The design

### Data (`clips.py`, course-owned, seeded)

- Dictated notes from about 24 sentence templates with slots (model names, numbers), using about
  30 domain terms. Each term has a **written form** (the transcript: `LoRA`, `GGUF`, `llama.cpp`,
  `Q4_K_M`, `JSON`) and a **spoken form** (what `say` reads: "Lora", "G G U F", "llama dot C P P",
  "Q four K M", "jason"). Numbers are written as digits and spoken as words.
- Six templates are held out: they appear only in the test set. Every term in the held-out
  templates also appears in some training template (the test checks words learned, in new
  sentences).
- Voices: ten for training, four held out for the test. Training: Samantha, Daniel, Karen, Rishi,
  Eddy (US), Flo (UK), Reed (UK), Shelley (US), Fred, Kathy; test: Moira (Irish), Tessa (South
  African), Sandy (UK), Rocko (UK). All ship with macOS 13+ (Tara, used in the spike, is a
  download, so it is replaced). Speaking rate drawn from 160/175/190.
- 400 training clips, 100 test clips, all generated by `train.py` into `outputs/m18/clips/`
  (one at a time, ~7 minutes the first time, cached by key after that). No audio is committed.

### What the learner writes (`exercises.py`, six)

1. `n_frames(seconds, sample_rate, hop_length) -> int` — spectrogram frames for a clip
   (30 s × 16000 / 160 = 3000).
2. `pad_or_trim(audio, n_samples) -> np.ndarray` — Whisper always hears exactly 30 seconds.
3. `normalize(text) -> list[str]` — the words to score: lowercase; `_ - . '` removed inside words
   (so `Q4_K_M`, `Q4-KM`, `Q4KM` all match, as do `llama.cpp` and `llamacpp`); every other
   non-letter, non-digit is a space.
4. `word_errors(ref, hyp) -> int` — edit distance on words (substitutions, deletions,
   insertions); WER = total errors / total reference words (course code sums).
5. `transcript_labels(ids, sot_id, length) -> list[int]` — the decoder's labels: drop the leading
   start-of-transcript token (the model adds it back when it shifts the labels right), pad with
   -100 to `length`.
6. `is_trainable(param_name) -> bool` — True for the decoder's parameters, False for the
   encoder's (the frozen half).

Scoring helpers (bootstrap interval and paired difference as in M11) are course-owned
(`score.py`), so M18 stands alone (Part G can start after M8).

### `train.py` (one command)

Check voices → make clips (cached) → base model on the test clips → train the decoder (encoder
frozen by `is_trainable`; lr 1e-5, AdamW, batch 8, **150 steps**, seed 0, fp32 on MPS) → tuned
model on the test clips → save the model, reload it, check the transcripts match → `run.json`,
`report.md` (WER base vs tuned with intervals, per-term accuracy: how often each domain term
comes out exactly right, examples of fixed and still-wrong clips). Each heavy step in its own
process, keyed caches as M17. `--lora` writes to `outputs/m18/lora/` (stretch). `--tiny` uses a
small fake with Whisper's module names (no download), as M17.
Expected: ~7 min of clips the first time, then ~4 min (eval ~15 s each, training ~3 min).

`transcribe.py <file>` transcribes any audio file with the base and the tuned model, side by side
(converted with macOS's built-in `afconvert` to 16 kHz WAV first): the stretch for your own voice.

### Pass rule (`make check M=18`)

Exercises (unit tests) plus, from `run.json` (current: M18's `exercises.py` sha; not tiny; not
solutions): tuned WER below base WER with a paired interval excluding zero; tuned WER at most
two thirds of base WER (COURSE.md's "target margin"; the spike gives about a quarter); the
reloaded model gives the same transcripts on ≥ 95% of test clips; peak ≤ 16 GB; answers (six).

### Lesson (≤ 12 GB; never trains)

0 speech models vs the course's chat models (encoder-decoder); 1 a clip: waveform, sample rate,
listen in the notebook; 2 a spectrogram by hand (numpy FFT over 25 ms windows), then the feature
extractor's 80 × 3000; 3 padding to 30 s, and what the encoder outputs (1500 positions);
4 the decoder's special tokens (start, language, task, no timestamps); 5 the base model on a few
clips, WER and normalising; 6 why domain words get misheard (how the tokenizer splits "GGUF";
the decoder's language-model habits); 7 what to train (parameter counts of encoder and decoder;
freeze the encoder); 8 the run's numbers (yours or the reference); 9 your own voice and other
domains (medical, legal, product names).

### Content

README (steps, time, memory, reference numbers, glossary, syntax), hints, answers (6), module.toml
(metrics `wer_base`, `wer_tuned`, `train_seconds`, `peak_gb`), video (~10 scenes), reference run,
CHANGELOG, COURSE.md M18 lines (stretch changed to `--lora` and your own voice).

## Builder-check answers (Claude's calls)

- **Steps.** 150 is a guess from the spike's loss curve, not measured. The plan's real-run task
  measures 150 against 300 on the unseen-template WER and keeps the cheaper one unless it is worse
  by more than the interval; thresholds are set only after that run.
- **Voices.** The lists above are all preinstalled; `train.py` names any missing voice in one
  line (and how to add it) before doing anything else, with no substitute voices (a different
  voice would change the test).
- **Determinism.** The clip cache key includes the macOS version (`sw_vers -productVersion`) and
  the voice list, so an OS update re-makes the clips. The pass rule is relative (tuned vs base on
  the learner's own clips), so drift across macOS versions doesn't matter; the README's reference
  numbers say which macOS they come from.
- **Whose code scores.** The run uses the learner's six functions: `pad_or_trim` before the
  feature extractor, `transcript_labels` for training, `is_trainable` to freeze the encoder, and
  `normalize` + `word_errors` for the WER in `run.json` and the report. A preflight checks each
  one on fixed cases before the model loads and names the exercise that fails (as M17). The
  checkpoint also re-scores the saved transcripts with the course's own scorer (`score.py`) and
  requires the same WER, so a scoring bug can't pass. "Current" = the sha of M18's
  `exercises.py`.
- **Per-term accuracy** (report only, not graded): a term counts as right when its normalised
  words appear, in order, in the normalised transcript.
- **Tiny mode.** A real `WhisperForConditionalGeneration` built from a tiny config (random weights,
  2 layers, d_model 64), so parameter names (`model.encoder.*`, `model.decoder.*`) and the label
  shift are real; a fake tokenizer and reply table (no download), as M17's fake processor.

## Left to the builder

Exact templates and term list (from the spike's), the rest of the `normalize` rules if a real run
shows another spelling convention, tiny mode's mechanism, thresholds after a real run (set with
margin), lesson cell details, video scenes.
