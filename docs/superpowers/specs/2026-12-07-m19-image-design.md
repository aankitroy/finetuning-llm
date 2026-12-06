# M19 · Image generation (diffusion LoRA) — design

Status: draft for approval. Approach chosen by the user ("ok" to: a mascot the course draws,
then SD 1.5 in half precision after the spike); everything else here is Claude's call (the user
delegates technical and pedagogy calls).

## Why

Part G ("Beyond text", optional) ends with a model that makes pictures. It's the course's first
**diffusion** model: not a next-token predictor but a network that learns to remove noise. The
same LoRA idea from M6–M8 carries over, applied to a U-Net, and the same honest-evaluation habit
(M11) applies to pictures, measured with CLIP. The learner teaches Stable Diffusion a subject it
has never seen, "ftbot", a robot mascot the course draws, from 20 pictures and a trigger word.

## Goals / non-goals / anti-goals

Goals
- The learner sees diffusion work: noise added to a picture step by step (the forward process),
  and the model's guess at the clean picture at each step of removing it.
- They know the pieces: the VAE (pictures ↔ latents), the text encoder, the U-Net that predicts
  noise, the scheduler, classifier-free guidance; and how LoRA attaches to the U-Net's attention.
- They train a LoRA with `diffusers` + `peft` on MPS, and measure with CLIP that trigger-word
  images moved toward ftbot (interval above zero) while other prompts did not.

Non-goals
- SDXL, SD 3, Flux (too big or too slow on a Mac for a 15-minute run); DreamBooth's full
  fine-tune with prior preservation; textual inversion; ControlNet.
- MLX for diffusion (`mflux` would be another dependency; `diffusers` is what COURSE.md names).

Anti-goals
- A checkpoint graded on "the files exist" or on how pictures look to the author: it needs CLIP
  numbers with intervals.
- Hiding cost: every run reports training time, seconds per image and peak memory.

## Constraints

- Mac with 36 GB, other apps ~20 GB: script peak ≤ 16 GB, lesson ≤ 12 GB.
- Downloads: `stable-diffusion-v1-5/stable-diffusion-v1-5` fp16 weights (2.1 GB, CreativeML
  OpenRAIL-M: the README states its use restrictions) and `openai/clip-vit-base-patch32`
  (~600 MB, MIT) once.
- One new dependency: `diffusers` (0.43 tested with the course's `transformers` 5.23 and
  `peft` 0.22) in the `course` group. No `torchvision`.
- The safety checker is off (it's another 1.2 GB model and the prompts are fixed); the README
  says so.
- Course conventions as M7–M18 (starter/solutions/root exercises, answers with hashes, hints,
  module.toml, README with glossary, lesson = starter, video, CHANGELOG, COURSE.md, tiny mode,
  `FTCOURSE_OUTPUTS`/`FTCOURSE_SOLUTIONS`).

## Approaches

1. **A mascot the course draws (chosen).** Seeded PIL drawings: the same pictures for every
   learner, no licence question, a subject the model has never seen (so the change is easy to see
   and to measure). Drawn, not photographed (said plainly).
2. A public photo set (DreamBooth's dogs): realistic, but a download, a licence to check, and
   more variable results.
3. Only the learner's own photos: personal, but a weak checkpoint. Kept as the stretch
   (`--images DIR`).

Model: SD 1.5 in half precision (chosen) over SD 1.5 in full precision (18 GB in training: over
budget) and the distilled `nota-ai/bk-sdm-small` (lighter, but visibly worse pictures and only
~25% faster to train).

## Spike results (2026-12-06/07, throwaway code in the session scratchpad)

20 mascot pictures at 512 × 512, caption "a picture of ftbot robot"; LoRA rank 8, alpha 8 on the
U-Net's `to_q/to_k/to_v/to_out.0`, lr 1e-4, AdamW, batch 2, latents encoded once. Generation:
4 trigger prompts and 4 other prompts × seeds 0 and 1, 20–25 steps, guidance 7.5. CLIP
ViT-B/32: cosine similarity of each image to the mean of the 20 training pictures.

| | steps | train | process peak | per image | trigger: base → tuned | others: base → tuned | others, same picture |
|---|---|---|---|---|---|---|---|
| SD 1.5 fp32 | 400 | 561 s | 18 GB (MPS) | 16 s | 0.80 → 0.87 | 0.60 → 0.55 | 0.84 |
| SD 1.5 fp16 (LoRA fp32) | 400 | 416 s | 15.4 GB (MPS) | 10 s | 0.78 → 0.88 | 0.58 → 0.55 | 0.90 |
| bk-sdm-small fp32 | 400 | 306 s | 13.1 GB (MPS) | 8–20 s | 0.72 → 0.85 | 0.55 → 0.57 | 0.91 |
| SD 1.5 fp16 + gradient checkpointing | 300 | 327 s | **12.4 GB** (process) | 7.6 s | 0.78 → 0.84 | 0.58 → 0.55 | 0.89 |

- Pictures: after training, "ftbot robot on a beach / in a kitchen" draws the mascot (orange body,
  teal visor, three chest dots) in the scene; prompts without the trigger (fruit, cat, lighthouse,
  car) look almost the same as before, same seed.
- 300 steps is visibly weaker than 400; per picture the gain varies a lot (−0.02 to +0.20), so
  the test needs more than 8 trigger images.
- The first generation after loading was much slower once (a one-time warm-up).

## The design

### Data (`mascot.py`, course-owned, seeded)

`draw(rng) -> Image` draws ftbot (the spike's drawing: orange body, teal visor with two eyes,
antenna, three chest dots, arms up or down, scale, position, slight rotation, background colour,
optional floor, sometimes a slight blur). `make(out_dir, n=20)` writes the training pictures to
`outputs/m19/ftbot/` (seeded; reused when present). No picture is committed. Caption for every
picture: "a picture of ftbot robot".

### Prompts (fixed, in `evaluate.py`)

- Trigger: 6 prompts ("a picture of ftbot robot", "ftbot robot on a beach", "ftbot robot in a
  kitchen", "ftbot robot waving, cartoon", "ftbot robot in the snow", "a drawing of ftbot robot
  reading a book") × seeds 0, 1, 2 = 18 images.
- Others: 4 prompts (car, cat, fruit, lighthouse) × seeds 0, 1 = 8 images.
- 20 steps, guidance 7.5, 512 × 512, the pipeline's default scheduler, CPU generator seeded per
  image (so base and tuned use the same starting noise).

### What the learner writes (`exercises.py`, six)

1. `latent_shape(height, width, channels, factor) -> tuple[int, int, int]` — what the VAE turns a
   picture into: (4, 64, 64) for 512 × 512.
2. `noise_schedule(n_steps, beta_start, beta_end) -> np.ndarray` — SD's "scaled linear" ᾱ_t:
   betas = linspace(√β_start, √β_end, n)², ᾱ = cumulative product of (1 − β). Checked against
   diffusers' `DDPMScheduler.alphas_cumprod`.
3. `add_noise(x0, noise, alpha_bar) -> np.ndarray` — √ᾱ·x0 + √(1 − ᾱ)·noise (the forward
   process). Checked against `DDPMScheduler.add_noise`.
4. `predict_x0(xt, noise_pred, alpha_bar) -> np.ndarray` — the clean picture implied by a noise
   guess: (xt − √(1 − ᾱ)·noise_pred) / √ᾱ. The lesson uses it to show the model's guess at each
   step.
5. `is_lora_target(module_name) -> bool` — True for the U-Net's attention projections
   (`…attn1.to_q`, `…attn2.to_k`, `to_v`, `to_out.0`), False for everything else (convolutions,
   `proj_in`, feed-forward, the time embedding). `train.py` builds `peft`'s target list with it
   and stops if it picks nothing.
6. `cosine_to_set(embedding, references) -> float` — cosine similarity of one (unnormalised) CLIP
   embedding to the mean direction of the (normalised) reference embeddings. The evaluation uses
   it for every image.

Course-owned `score.py`: CLIP loading and embedding, M11's bootstrap interval and paired
difference (reference copies), so M19 stands alone.

### `train.py` (one command, about 15 minutes)

Draw the mascot (once) → base model makes the 26 images → train the LoRA (the learner's
`latent_shape` checked against the VAE, `noise_schedule`/`add_noise` used to make the noisy
latents instead of the scheduler's own, `is_lora_target` for the targets; fp16 U-Net, LoRA in
fp32, gradient checkpointing, rank 8, alpha 8, lr 1e-4, batch 2, 400 steps, seed 0) → save the
adapter → tuned model makes the 26 images → reload the adapter onto a fresh pipeline and remake
one image (must match) → CLIP scores with the learner's `cosine_to_set` → `run.json`,
`report.md`, a contact sheet `outputs/m19/compare.png` (base row, tuned row). Base images,
training and tuned images each in their own process, keyed caches as M17/M18. `--rank`,
`--steps` (stretch: chart quality against time), `--images DIR` (your own photos, with
`--trigger WORD`; ungraded). `--tiny` uses a tiny random U-Net/VAE/text encoder built from
configs (no download).

### Pass rule (`make check M=19`)

Exercises plus, from `run.json` (current: M19's `exercises.py` sha; not tiny; not solutions;
default ftbot data): trigger images' similarity to ftbot, tuned − base paired over the 18
images, above zero with the interval; other prompts' images no closer to ftbot (tuned − base at
most +0.02); other prompts' images still match their own words (CLIP text–image score, tuned −
base no lower than −0.02); the reloaded adapter remakes the same image (mean pixel difference
< 1%); peak ≤ 16 GB; answers (six). Exact thresholds set after the real run, with margin.

### Lesson (≤ 12 GB; never trains)

0 a model that removes noise; 1 the mascot and its caption; 2 latents: the VAE squeezes a picture
to 4 × 64 × 64 and back; 3 adding noise: ᾱ_t and the forward process on the mascot (a strip of
pictures from t = 0 to 999); 4 removing noise: the pipeline step by step, with the model's x0
guess at each step; 5 the text encoder and guidance (the same seed at guidance 1, 4, 7.5, 15);
6 the base model on "ftbot robot" (it has never heard of it); 7 what LoRA trains (count the
attention projections; parameters); 8 the run's numbers and contact sheet (yours or the
reference); 9 your turn (your own photos; overfitting on few pictures).

### Content

README (steps, time, memory, licence, reference numbers, glossary, syntax), hints, answers (6),
module.toml (metrics `sim_base`, `sim_tuned`, `train_seconds`, `seconds_per_image`, `peak_gb`),
video (~10 scenes), reference run (with the contact sheet committed as a small JPEG for the
README), CHANGELOG, COURSE.md M19 lines.

## Builder-check answers (Claude's calls)

- **Shipped recipe:** 400 steps, batch 2, fp16 U-Net, LoRA in fp32, gradient checkpointing.
  Gradient checkpointing changes memory and time, not the result. The real-run task measures it
  first. If the process peak goes over 16 GB, batch 1 with 800 steps is the fallback. Rank and
  the 16 GB cap stay. Thresholds are set only after that run.
- **The "others" rules are one-sided.** Drifting *away* from ftbot (the spike's −0.03) passes,
  and so does matching their words *better*. Only moving toward ftbot by more than +0.02, or
  matching their own words worse by more than 0.02, fails. "Others, same picture" is reported
  (how similar each tuned picture is to its base twin), not graded.
- **Dtypes:**
  - The learner's `noise_schedule` returns float64 numpy. `train.py` turns ᾱ into a float32 torch
    tensor on MPS.
  - `add_noise` and `predict_x0` use only `*`, `+`, `-`, `/` and `** 0.5`, so they work the same
    on numpy arrays and torch tensors.
  - In training they run in float32, and the result is cast to fp16 for the U-Net.
  - The learner's `add_noise` replaces the scheduler's inside the training loop. The VAE stays
    fp16 and encodes the 20 pictures once.
  - Preflight compares `noise_schedule` and `add_noise` with diffusers' `DDPMScheduler` in float64
    at 1e-6, before any model loads.
- **Bootstrap:** resample the 18 trigger images, each pair being the same prompt and seed before
  and after. A seed is fresh noise, so the images vary a lot within a prompt. The README says the
  6 prompts are few and that the interval is about these prompts.
- **Text–image score:** course-owned in `score.py`: CLIP's similarity between each picture and its
  own bare prompt. It isn't an exercise.
- **Data key:** the mascot cache key is a hash of the drawn pixels. A Pillow or OS change that
  alters a picture retrains, as M18's clips do for macOS. `run.json` records `data: "ftbot"` or
  the folder; the checkpoint needs `"ftbot"`. `--images DIR` runs are written to
  `outputs/m19/custom/` and never graded.
- **Tiny mode:** a tiny `UNet2DConditionModel` (cross-attention blocks, so it has `attn1`,
  `attn2`, `to_out.0`, `proj_in`, `ff` and `time_embedding`), a tiny `AutoencoderKL` and a tiny
  `CLIPTextModel` built from configs with random weights, plus a stand-in tokenizer. No download.
  The `is_lora_target` tests use a fixture list of real SD 1.5 module names, taken from the model
  once.
- **Dependency:** `diffusers>=0.43` in the `course` group, and `uv.lock` updated. If `diffusers`
  is missing, `train.py` stops with one line: run `uv sync`. `make doctor` reports it if it
  checks imports.

## Left to the builder

Mascot drawing details, the exact prompts within the lists above, tiny mode's mechanism,
thresholds after a real run (with margin), lesson cell details, video scenes.
