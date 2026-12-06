# M18 · Speech-to-text (Whisper)

**Part G · Beyond text (optional).** Start any time after M8: M18 doesn't use your code from earlier modules. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** see what a speech model hears, then teach Whisper the words of this course. Before training, it writes what these words sound like:

```
said:   After SFT, Gemma writes valid JSON almost every time.
base:   After SFT, Gemma writes valid Jason almost every time.
said:   Serve the GGUF with llama.cpp and compare it with Ollama.
base:   Serve the GTF with Lama.cpp and compare it with O-Lama.
```

You write six small exercises about how the model listens (spectrogram frames, padding to 30 seconds, normalizing text, counting wrong words, the decoder's labels, which half to train), and one command, `train.py`, uses them to fine-tune Whisper small's decoder on the Mac's GPU.

**Time:** about 4 hours.

**Download:** [Whisper small](https://huggingface.co/openai/whisper-small) (about 1 GB, MIT licence), the first time `train.py` or the lesson runs.

**Memory and disk:** `train.py` peaked at about 9 GB in the reference run. The lesson peaks at about 3 GB. Close the lesson notebook (or restart its kernel) before you run `train.py`. The clips take about 70 MB and the saved model about 1 GB in `outputs/m18/`.

**Mac only for the runs:** the clips are spoken by macOS's own voices (`say`) and the model runs on the Mac's GPU (PyTorch's MPS). The exercises run anywhere. The voices are synthetic: real recordings are harder (see [Stretch](#stretch)).

## The idea in one picture

```
"After SFT, Gemma writes valid JSON"   (spoken by macOS's voice Tessa, 16,000 samples a second)
      │
      ▼ pad with silence to 30 s, cut into 25 ms frames every 10 ms, 80 mel bands
log-mel spectrogram: 80 × 3000
      │
      ▼ encoder (12 layers, frozen)                       1500 vectors of 768 numbers
      ▼ decoder (12 layers, trained): looks at those vectors through cross-attention
<|startoftranscript|><|en|><|transcribe|><|notimestamps|> After SFT, Gemma writes valid JSON
```

## The clips

`train.py` has your Mac's voices speak short notes about this course: 24 sentence patterns with model names and numbers filled in, full of words like LoRA, GGUF, Q4_K_M, llama.cpp and JSON. Each sentence has a written form (the transcript) and a spoken form (what the voice reads: "G G U F", "Q four K M", "jason").

- **Training:** 400 clips, 10 voices (US, UK, Australian and Indian English), 18 sentence patterns.
- **Testing:** 100 clips, 4 other voices (Irish, South African, two UK), and the other 6 sentence patterns.

So the test asks whether the model learned the *words*, in voices and sentences it never heard. All 14 voices come with macOS 13 or later; `train.py` names any that's missing and how to add it. The clips are made once (about 5 minutes) and reused; a macOS update makes them again.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M18's first step: a 3½-minute narrated animation, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m18_speech_to_text/lesson.ipynb
   ```

2. **Write the exercises** in `modules/m18_speech_to_text/exercises.py`, and check as you go:
   ```bash
   make check M=18
   ```

3. **Answer the questions** in `modules/m18_speech_to_text/answers.toml`.

4. **Train:**
   ```bash
   uv run python modules/m18_speech_to_text/train.py
   ```
   The first time, your Mac speaks the 500 clips into `outputs/m18/clips/` (about 5 minutes). Then it takes about 4 minutes: Whisper small transcribes the 100 test clips, its decoder trains for 150 steps of 8 clips with the encoder frozen, it transcribes them again, and the saved model is loaded back and checked to write the same. A second run reuses every step whose inputs didn't change. Read `outputs/m18/report.md` after: which course words it gets right before and after, and which clips are still wrong.

5. **Check:**
   ```bash
   make check M=18
   ```
   It passes when your exercises and answers are right, and your run (your code, not `--tiny`, current):
   - beats the base model's word error rate, with the interval of the difference below zero
   - is at most **two thirds** of the base model's word error rate
   - was scored right: the course's own scorer, on the transcripts your run saved, gets the same numbers
   - loads back the same: the saved model writes the same transcript for at least **95%** of the test clips
   - peaked under 16 GB

## What the reference run measured

On the reference Mac (M-series, 36 GB, macOS 26.7), with the reference solutions: about 4 minutes after the clips, peak 8.7 GB; 153,580,800 decoder numbers trained in 169 s.

| model | word error rate (95% interval) | wrong words / words said |
|---|---|---|
| base | 31.3% (27.7 to 35.3) | 300 / 959 |
| tuned | 6.9% (4.4 to 9.9) | 66 / 959 |

Tuned − base: −24.4 points (−29.1 to −19.8). Before training, Whisper wrote what the words sound like: "small VLM" for SmolVLM (0 of 66 right), "Quinn" for Qwen, "safe tensors", "KV Cush", "GTF". After training it spelled SmolVLM, Qwen, QLoRA, GGUF, llama.cpp and Ollama right every time. 42 of the 66 wrong words left are in one test sentence, "MLX was faster than PEFT on the Mac for …": PEFT is still hard (9 of 20 right), and the only 6 clips that came out worse than before training are this sentence ("MLX was fast as it pepped on the Mac"). Fine-tuning can break what worked: always look at the clips that got worse, not only the average.

The stretch runs, on the same 100 test clips:

| run | word error rate | vs the default run | training | peak |
|---|---|---|---|---|
| default (decoder, 150 steps) | 6.9% | | 169 s | 8.7 GB |
| 300 steps | 6.8% | −0.1 points (−0.3 to 0.0) | 339 s | 8.8 GB |
| `--lora` (rank 16 on the decoder's attention, 150 steps) | 6.4% | −0.5 points (−2.1 to +1.0) | 150 s | 6.3 GB |

Twice the steps bought nothing: the training loss was near zero by step 100. LoRA trained 2.4 million numbers instead of 154 million and did as well, within the noise, with less memory.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **encoder-decoder** | A model in two halves: one reads the whole input into vectors, the other writes the output while looking at them. | 0 |
| **encoder** | Whisper's half that turns 30 seconds of sound into 1500 vectors. | 0 |
| **decoder** | Whisper's half that writes the transcript, token by token, like a chat model. | 0 |
| **cross-attention** | The decoder's look at the encoder's vectors, in every decoder layer. | 0 |
| **sample rate** | How many numbers a second a recording has: 16,000 for Whisper. | 1 |
| **waveform** | The recording as numbers between -1 and 1, one per sample. | 1 |
| **spectrogram** | For every short slice of time, how loud each pitch is: a picture of sound. | 2 |
| **mel bands** | Groups of frequencies, narrow for low pitches and wide for high ones, the way ears hear. | 2 |
| **special tokens** | Tokens that aren't words: start of transcript, the language, the task, no timestamps, the end. | 4 |
| **word error rate** | Wrong words (substituted, deleted or inserted) over all clips, divided by the words said. Lower is better. | 5 |
| **normalize** | Make both texts comparable before scoring: lowercase, no punctuation, so only misheard words count. | 5 |
| **frozen** | Not trained: its weights stay as they are. | 7 |
| **full fine-tune** | Training the weights themselves, not a LoRA adapter on top. | 7 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `round(seconds * sample_rate) // hop_length` | Whole hops that fit. | Exercise 1. |
| `np.concatenate([audio, np.zeros(k, dtype=audio.dtype)])` | Add k zeros (silence) at the end. | Exercise 2. |
| `re.sub(r"[^a-z0-9]+", " ", text)` | Replace every run of other characters with a space. | Exercise 3. |
| `d = [[0] * (m + 1) for _ in range(n + 1)]` | A table of zeros, n + 1 rows of m + 1. | Exercise 4. |
| `ids[1:] + [-100] * k` | Drop the first item, add k copies of -100. | Exercise 5. |
| `name.startswith(("a.", "b."))` | True if it starts with any of them. | Exercise 6. |

## Stretch

- **Your own voice.** Record yourself saying a few of the course's sentences (QuickTime Player › File › New Audio Recording, or Voice Memos), then compare the base and tuned models on it:
  ```bash
  uv run python modules/m18_speech_to_text/transcribe.py my_note.m4a
  ```
  Did training on synthetic voices carry over to yours? Where it didn't, a few dozen of your own recordings, transcribed by hand, are the next step.
- `--lora`: LoRA on the decoder instead of training it all. Compare the word error rate, the time and the memory.
- New words: add a term and a sentence to `clips.py` (both spellings), delete `outputs/m18/clips.json` and run again.

## Stuck?

- `make hint M=18 EX=1` gives a nudge for exercise 1 (and `EX=q1` for a question).
- `train.py` stops with a plain message when a voice is missing, a clip won't speak, an exercise isn't written or returns something it can't use, your `is_trainable` trains nothing or the encoder, or the model can't be downloaded.
- A clip that won't speak twice usually means macOS's speech service is stuck: `killall SpeechSynthesisServer`, then run `train.py` again.
