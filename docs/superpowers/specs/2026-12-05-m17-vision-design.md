# M17 · Vision-language models — design

Status: draft for approval. Approach chosen by the user ("ok" to: rendered receipts, SmolVLM-500M,
`peft`); everything else here is Claude's call (the user delegates technical and pedagogy calls).

## Why

Part G ("Beyond text", optional) shows that the course's ideas carry over to models that see. M17
is the first: the same LoRA, data and honest-evaluation habits, applied to a model whose input is
an image. The thread continues from M16: the expense notes become **photographed receipts**, and
the model reads each one into the same JSON record, scored by the same field rules as M16.

## Goals / non-goals / anti-goals

Goals
- The learner sees how an image becomes tokens: patches → vision encoder → the projector's pixel
  shuffle → image tokens in the chat template; and computes how many.
- They train a LoRA adapter on a vision-language model with `peft` on MPS and beat the base model
  on held-out receipts, with an interval (M11).
- They measure two choices that matter on a Mac: image resolution (tiling) vs memory and accuracy,
  and what to train (language model only, or the projector too).

Non-goals
- Training the vision encoder (it stays frozen; the lesson says why).
- Real photos, OCR datasets, or a second model family. Qwen2.5-VL-3B is mentioned, not used.
- MLX for vision (`mlx-vlm` would be a new dependency; `peft` + `transformers` are installed).

Anti-goals
- A checkpoint graded on "the files exist": the tuned model must beat the base model, interval
  above zero.
- Hiding cost: every run reports image tokens, time and peak memory.

## Constraints

- Mac with 36 GB, other apps ~20 GB: script peak ≤ 16 GB, lesson ≤ 12 GB.
- Downloads: SmolVLM-500M-Instruct (~1 GB, Apache-2.0) once. No new Python dependency
  (`transformers` 5.23, `peft` 0.22, `torch` MPS, `pillow` are there).
- Fonts: macOS system fonts (the runs are Mac-only, as MLX modules already are); the exercise
  tests don't need them.
- Course conventions as M7–M16 (starter/solutions/root exercises, answers with hashes, hints,
  module.toml, README with glossary, lesson = starter, video, CHANGELOG, COURSE.md, tiny mode,
  `FTCOURSE_OUTPUTS`/`FTCOURSE_SOLUTIONS`).

## Approaches

1. **Receipts drawn from M16's records (chosen).** Exact ground truth, reuses the learner's M16
   scorer, continues the story. Images are synthetic (said plainly in the README).
2. Charts/diagrams drawn by code: checkable, but disconnected from the course.
3. A public set (ChartQA/DocVQA): real images, but licences, downloads and fuzzy answers.

Model: SmolVLM-500M-Instruct (small, fast, Idefics3 architecture: SigLIP encoder + pixel-shuffle
projector + SmolLM2 language model) over Qwen2.5-VL-3B (~7 GB, slow on MPS). Tool: `peft` (in the
course since M7) over `mlx-vlm` (new dependency).

## Spike results (2026-12-05, throwaway code in the session scratchpad)

600 training receipts, 100 test receipts (from M16's `mixed.jsonl` and `test.jsonl` records),
LoRA r=8 alpha 16 on the language model's q/k/v/o, lr 2e-4, batch 1, one pass, greedy decoding.

| | image tokens | train | peak | valid | exact | vendor | date | amount | currency | category | paid_with |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base, tiled | 832 | – | 2.5 GB | 0% | 0% | 66% | 4% | 1% | 37% | 11% | 26% |
| LoRA, tiled | 832 | 349 s | 14.3 GB | 100% | 58% | 99% | 99% | 100% | 80% | 86% | 78% |
| base, one tile | 64 | – | 1.4 GB | 0% | 0% | 71% | 5% | 0% | 41% | 10% | 27% |
| LoRA, one tile | 64 | **77 s** | **2.9 GB** | 100% | **67%** | 99% | 98% | 100% | 80% | 86% | 88% |

- Base model: never a valid record (amounts as strings, invented 2023 dates, every category
  listed).
- How an image becomes tokens (SmolVLM): the image is resized so its longest edge is 2048, cut
  into 512×512 tiles (a 384×512 receipt → 1536×2048 → 3×4 = 12 tiles) plus one downscaled copy;
  each 512 image is 32×32 = 1024 patches of 16 px; the projector's pixel shuffle (scale 4) packs
  each 4×4 block of patches into one token: 1024 / 16 = 64 tokens per image. Tiled: 13 × 64 = 832.
- Tiling costs 13× the tokens, 4.5× the time and 5× the memory, and here does worse: receipt text
  is big enough at 512 px. Default: no tiling; `--tiles` re-runs with it (stretch, ~6 min, ~14 GB).

## The design

### Data (`receipts.py`, course-owned, seeded)

Draws a receipt for a record: vendor heading, date line (if any, in M16's date formats), item
(one of the vendor's two usual purchases, M16's `usual_items`: category is never printed, so the
model infers it from the item, which caps exact match below 100%),
TOTAL with M16's amount/currency spellings, payment line (if any), a footer; random font from a
list of macOS system fonts, size, paper and ink colour, slight rotation, optional blur. Records
come from M16's committed data (`mixed.jsonl` for training, `test.jsonl` for testing), so no
image is committed: `train.py` draws them into `outputs/m17/receipts/` (seeded: the same images
every time). Fixes from the spike: the divider and long totals stay inside the paper.
Training: the first 600 of `mixed.jsonl`; test: 100 of `test.jsonl`, 50 dated and 50 undated
(the first of each), scored overall and by that slice. The instruction is M16's system prompt
with "user's note" replaced by "receipt" (as in the spike).

### What the learner writes (`exercises.py`, six)

1. `patches(image_size, patch_size) -> int` — patches in one square image (32 × 32 = 1024).
2. `pixel_shuffle_shape(n_patches, dim, scale) -> tuple[int, int]` — what the projector's
   pixel shuffle does to the shape: (1024, 768) with scale 4 → (64, 12288).
3. `image_tokens(width, height, longest_edge, tile, tokens_per_tile, split) -> int` — how many
   image tokens SmolVLM spends on a picture (resize to the longest edge, ceil tiles each way,
   +1 global image; one tile when not split). Checked against the real processor in the tests
   that have it.
4. `vlm_messages(instruction) -> list[dict]` — the chat with an image placeholder and the
   instruction, in the format the processor's chat template takes.
5. `answer_labels(input_ids, prompt_len) -> list[int]` — -100 for every prompt token (the image
   tokens included), the ids for the answer (as M10's mask, simpler).
6. `lora_target_regex(parts) -> str` — the `peft` `target_modules` regex for the parts to train:
   `"text"` (language model q/k/v/o), `"connector"` (the projector), never the vision encoder.

Scoring is course-owned (`score.py`): the same rules as M16's exercises (one fixed JSON
spelling to train on, parse a reply, check it against the schema, compare field by field) and a
bootstrap interval and paired difference as in M11, so M17 stands alone: Part G can start after
M8 (COURSE.md), and a learner who skipped M11 or M16, or made M16 their own task, is not blocked.
The README says where each piece first appeared.

### `train.py` (one command, about 4 minutes)

Draw receipts (600 train, 100 test, cached) → base model on the test receipts → LoRA (language
model only, no tiling, one pass, settings above) → tuned model on the test receipts → reload
the saved adapter and check the replies match → `run.json`, `report.md`, examples. Each heavy
step in its own process (base eval, train+eval). `--tiles` and `--connector` for the stretch runs
(written to `outputs/m17/<variant>/`). `--tiny` uses a tiny random Idefics3 model built in code
(or skips the model with a fake, whichever the builder finds workable) for the solutions test.

### Pass rule (`make check M=17`)

Exercises (unit tests) plus, from `run.json` (current: M17's `exercises.py` sha, the only
learner code the run uses; not tiny; not solutions):
tuned exact rate beats the base model with a paired interval excluding zero; tuned valid rate
≥ 95%; reloaded adapter gives the same replies on ≥ 95% of the test receipts; peak ≤ 16 GB;
answers (six).

### Lesson (≤ 12 GB; never trains)

0 what a vision-language model is; 1 a receipt and its record; 2 patches by hand (cut a receipt
into 16 px squares, count); 3 the vision encoder and the projector (shapes through the real
model on one receipt); 4 image tokens in the chat template (find them in the token ids); 5 tiling
and memory (the processor on one receipt both ways); 6 the base model's replies; 7 what to train
(freeze the encoder; parameter counts of each part); 8 the run's numbers (yours or the reference);
9 your task (other image tasks; Qwen2.5-VL).

### Content

README (steps, time, memory, reference numbers, glossary, syntax), hints, answers (6), module.toml
(metrics `exact_base`, `exact_tuned`, `image_tokens`, `train_seconds`, `peak_gb`), video
(~10 scenes), reference run, CHANGELOG, COURSE.md M17 lines (checkpoint wording updated: exact
match scored with the learner's M16 code; stretch: projector, tiling).

## Builder-check answers (Claude's calls)

- Prerequisites: none beyond M8's knowledge; scoring is course-owned (see "What the learner
  writes").
- "Current": M17's exercises only.
- Receipt text and prompt: as in the spike (above); test set 50 dated + 50 undated.
- Folder: `modules/m17_vision_language/` (COURSE.md's name).

## Left to the builder

Font list and receipt layout details, the exact number of training steps (one pass of 600 is the
spike's; more if cheap), tiny mode's mechanism, the checkpoint thresholds after a real run (set
with margin), lesson cell details, video scenes.

## Changed during the build (measured)

- **Tiling.** The spike's "tiled does worse" (58% vs 67%) didn't reproduce in the reference run: tiled 74% vs one tile 69%, a difference of +5 (−1 to +11) that may be noise, at 3.7× the time and 3.6× the memory. Lesson, README, video and q2 say exactly that; one tile stays the default.
- **The projector.** `--connector` measured +9 points (+2 to +17) over the default for nothing extra. The default stays language-model-only (the cleaner lesson); the README reports the gain as the stretch's payoff.
- **Reference run:** base 0% → tuned 69% (60 to 78) every field right; 99% valid; reloaded adapter identical; about 4 minutes, peak 3.7 GB.
- **Dashboard total:** 18 modules (M0–M17).
