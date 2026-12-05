# M17 · Vision-language models

**Part G · Beyond text (optional).** Start any time after M8: M17 doesn't use your code from earlier modules. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** see how a picture becomes tokens, then teach a small vision-language model to read receipts. The receipts are drawn from M16's expense records, and the model reads each one into the same JSON record:

```
[a photo of a receipt: "UBER · 3rd march 2026 · ride to the airport · TOTAL 23.50 bucks · AMEX"]
   → {"vendor": "Uber", "date": "2026-03-03", "amount": 23.5, "currency": "USD",
      "category": "travel", "paid_with": "card"}
```

You write six small exercises about how the model sees (patches, the projector, image tokens, the chat with an image in it, the answer labels, which layers to train), and one command, `train.py`, uses them to train a LoRA adapter with `peft` on the Mac's GPU.

**Time:** about 4 hours.

**Download:** [SmolVLM-500M-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM-500M-Instruct) (about 1 GB, Apache-2.0 licence), the first time `train.py` or the lesson runs.

**Memory:** `train.py` peaked at about 4 GB in the reference run. The lesson peaks at about 3 GB. Close the lesson notebook (or restart its kernel) before you run `train.py`.

**Mac only for the runs:** the receipts are drawn with macOS system fonts and the model runs on the Mac's GPU (PyTorch's MPS). The exercises run anywhere.

## The idea in one picture

```
receipt (384 × 512) ──resize──▶ 512 × 512 ──cut──▶ 32 × 32 = 1024 patches of 16 × 16 pixels
      │
      ▼ vision encoder (SigLIP, 12 layers, frozen)          1024 vectors of 768 numbers
      ▼ projector: pixel shuffle, 4 × 4 patches → 1 token    64 vectors of 12288 → 960 numbers
      ▼ the 64 image tokens go where <image> is in the chat
language model (SmolLM2, 32 layers) ──LoRA on q, k, v, o──▶ {"vendor": "Uber", ...}
```

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M17's first step: a 4-minute narrated animation, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m17_vision_language/lesson.ipynb
   ```

2. **Write the exercises** in `modules/m17_vision_language/exercises.py`, and check as you go:
   ```bash
   make check M=17
   ```

3. **Answer the questions** in `modules/m17_vision_language/answers.toml`.

4. **Train:**
   ```bash
   uv run python modules/m17_vision_language/train.py
   ```
   It takes about 4 minutes (plus the download the first time). It draws 600 training receipts and 100 test receipts (50 with a date, 50 without) into `outputs/m17/receipts/`, asks the base model to read the test ones, trains, reads them again, loads the saved adapter back and checks it gives the same replies. A second run reuses every step whose inputs didn't change.

5. **Check:**
   ```bash
   make check M=17
   ```
   It passes when your exercises and answers are right, and your run (your code, not `--tiny`, current):
   - beats the base model on receipts with every field right, with the interval above zero
   - writes valid records for at least **95%** of the test receipts
   - loads back the same: the saved adapter gives the same reply for at least **95%** of them
   - peaked under 16 GB

## What the reference run measured

On the reference Mac (M-series, 36 GB), with the reference solutions: 4 minutes, peak 3.7 GB; 64 image tokens per receipt; 1,638,400 adapter numbers trained in 92 s.

| model | valid | every field right (95% interval) | vendor | date | amount | currency | category | paid_with |
|---|---|---|---|---|---|---|---|---|
| base | 0% | 0% (0 to 0) | 64% | 6% | 0% | 47% | 9% | 29% |
| tuned | 99% | 69% (60 to 78) | 99% | 100% | 99% | 88% | 90% | 88% |

Tuned − base: +69 points (+60 to +78). The base model never wrote a valid record: amounts as text (`"17652.80"`), dates it made up, every category listed. The tuned model's misses are spread over the category (never printed: it has to guess it from what was bought), the currency word and the payment line.

The stretch runs, on the same 100 test receipts:

| run | image tokens | every field right | vs the default run | training | peak |
|---|---|---|---|---|---|
| default (language model only, one 512 × 512 image) | 64 | 69% | | 92 s | 3.7 GB |
| `--connector` (the projector too) | 64 | 78% | +9 points (+2 to +17) | 89 s | 3.7 GB |
| `--tiles` (12 tiles + a whole copy) | 832 | 74% | +5 points (-1 to +11) | 338 s | 13.3 GB |

Training the projector too helped, beyond the noise, for nothing extra. Tiling may have helped a little (the interval includes zero) at about four times the time and memory.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **vision-language model** | A language model that also takes pictures: an image encoder, a projector and a language model. | 0 |
| **patch** | A small square of the picture (16 × 16 pixels here), the vision encoder's unit, like a token. | 2 |
| **vision encoder** | The part that turns patches into vectors (SigLIP here). | 3 |
| **projector** | The layer between the vision encoder and the language model; here pixel shuffle and one linear layer. | 3 |
| **pixel shuffle** | Joining each block of neighbouring patches into one longer token: fewer tokens, each longer. | 3 |
| **image tokens** | The vectors the projector hands to the language model, in the place of `<image>` in the chat. | 4 |
| **tiling** | Cutting a big picture into tiles, each encoded separately, plus a shrunk copy of the whole. | 5 |
| **frozen** | Not trained: its weights stay as they are. | 7 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `math.isqrt(n)` | The whole-number square root. | Exercise 2. |
| `math.ceil(x)` | Round up. | Exercise 3. |
| `[{"type": "image"}, {"type": "text", "text": t}]` | A message with a picture, then words. | Exercise 4. |
| `[-100 if i < n else t for i, t in enumerate(ids)]` | A list built from each item and its position. | Exercise 5. |
| `"\|".join(patterns)` | A regular expression that matches any of them. | Exercise 6. |

## Stretch

- `--connector`: train the projector too. Does reading improve beyond the noise?
- `--tiles`: SmolVLM's default tiling. Compare the time, the memory and the score.
- Draw your own receipts: change `receipts.py`'s fonts or rotation and see what gets harder.
- Try Qwen2.5-VL-3B (about 7 GB): the same recipe, a bigger model; mind the memory.

## Stuck?

- `make hint M=17 EX=1` gives a nudge for exercise 1 (and `EX=q1` for a question).
- `train.py` stops with a plain message when an exercise isn't written or returns something it can't use, when your LoRA targets pick nothing or the vision encoder, or when the model can't be downloaded.
