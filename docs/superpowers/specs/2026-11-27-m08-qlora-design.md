# M8 · QLoRA: bigger models, same laptop — design

Model chosen in chat on 2026-11-27: option A, `Qwen/Qwen2.5-7B-Instruct` at full precision (~15 GB
download), quantized by the learner in MLX ("go as recommended").

## Why
M5 → M7 tuned 0.5B and 1.5B models. COURSE.md M8: fine-tune a 7B–8B model on 36 GB by quantizing
the frozen base to 4 bits in MLX and training LoRA adapters on top (QLoRA). Concepts: quantization
(int8/int4, group size), the quality vs memory trade-off, why gradients still flow through the
adapters, gradient checkpointing. Checkpoint: a QLoRA run on a 7B-class model finishes within the
memory budget and beats an untuned 4-bit baseline on the eval set.

## Goals / non-goals / anti-goals
- Goals: same beginner-first shape as M1–M7 (narrated video first, concept-first lesson with a
  **What each line does** box after every code cell, bold terms, glossary + syntax table, numbered
  steps and "In plain words" in every exercise, Predict cells, hints, `make solution`). The learner
  quantizes by hand (so 4-bit is not magic), quantizes the real 7B model with their own call, and
  trains QLoRA on it with mlx-lm. Same M5 task and data, so M5 → M8 is one comparable line.
- Non-goals: PEFT/bitsandbytes QLoRA (CUDA-only), GGUF export (M14), new data (M9).
- Anti-goals: runs that push the Mac into heavy swap (keep every step under the memory budget, with
  other apps open as on the user's Mac); a module whose only 7B step is "run this command".

## Constraints
- Mac M5 Max, 36 GB, ~20 GB usually in use by other apps. Memory budget for the graded training run:
  set after measuring, target ≤ 16 GB peak (macOS footprint, M7's measure).
- `Qwen/Qwen2.5-7B-Instruct` (Apache-2.0, ~15.2 GB bf16) is downloaded once into the HF cache.
  The 4-bit copy (~4.3 GB) is written to `outputs/m08/qwen7b-4bit/` by the learner's code.
- mlx-lm only (Apple silicon). Off macOS everything mlx skips, as in M7. CI uses tiny models.
- Never touch the learner's `exercises.py`, `answers.toml`, `lesson.ipynb`, `.progress`, `outputs`;
  real runs use `FTCOURSE_OUTPUTS` pointing at a temp folder.

## Approaches
1. **mlx-lm end to end; the learner writes quantization by hand and the conversion call (chosen).**
   Quantize/dequantize one weight matrix by hand (affine, per group), check against `mx.quantize`,
   count sizes, then convert the 7B with `mlx_lm.convert` from their code and train QLoRA with M7's
   machinery. Teaches every concept on the real model, one tool the learner already knows.
2. PEFT + bitsandbytes: the "classic" QLoRA, but bitsandbytes 4-bit needs CUDA, not Apple silicon.
3. A pre-quantized download: smaller, but the learner never quantizes the big model (rejected by
   the user's choice of option A).

## Design
- **Model / data:** Qwen2.5-7B-Instruct (28 blocks, hidden 3584). M5's `data/` read in place, the
  same system prompt, chat template, batches (learner's M5 `build_example`/`collate`, padded to
  multiples of 32), course-owned loss, M5 schedule, clipping and AdamW with bias correction —
  M7's `train.py` helpers reused as a library where possible.
- **Exercises (`exercises.py`):**
  1. `quantize(w, bits, group_size) -> (codes, scales, biases)`: affine per-group quantization of a
     2-D array (each row split into groups of `group_size`; per group `scale = (max - min) /
     (2**bits - 1)`, `bias = min`, `codes = round((w - bias) / scale)` as integers 0..2**bits-1).
  2. `dequantize(codes, scales, biases, group_size) -> w`: `codes * scale + bias`, back to the
     original shape. Checked: error ≤ scale / 2 per weight, and close to `mx.dequantize(mx.quantize(…))`.
  3. `bits_per_weight(bits, group_size) -> float`: `bits + 32 / group_size` (a 16-bit scale and a
     16-bit bias shared by each group): 4.5 at 4 bits, group 64.
  4. `quantized_gb(n_params, bits, group_size) -> float`: `n_params * bits_per_weight / 8 / 1e9`.
  5. `convert_to_4bit(hf_path, out_dir, bits, group_size)`: calls `mlx_lm.convert(hf_path, out_dir,
     quantize=True, q_bits=bits, q_group_size=group_size)`; `prepare.py` uses it on the real 7B.
- **Runs:**
  - `prepare.py` (once, ~5 min): converts the 7B to 4-bit, group 64, with exercise 5 into
    `outputs/m08/qwen7b-4bit/`; reports the size on disk next to exercise 4's prediction.
    `--bits 8` makes an 8-bit copy too, for the quality-vs-memory comparison (stretch, or measured
    once by the builder for the lesson and README tables).
  - `train.py`: QLoRA on the 4-bit model: rank 8, alpha 16, q/k/v/o in all 28 blocks, gradient
    checkpointing on, batch 8, M5 data, steps/learning rate set after measuring. Measures the
    untuned 4-bit baseline (held-out loss, chrF, general questions) and the tuned model the same way,
    saves the adapter, reloads it (M7's check), peak memory (macOS footprint), tokens/sec. `--tiny`
    for CI. `--no-checkpointing` for the lesson's / stretch comparison of gradient checkpointing.
    Writes `outputs/m08/run.json`.
- **Checkpoint:** exercise tests (tiny arrays, tiny mlx model; mlx ones skip off macOS); six
  understanding questions (bits and levels, group size trade-off, size arithmetic, why gradients
  flow through the adapters while the 4-bit weights stay frozen, what gradient checkpointing trades,
  quality cost of 4 bits); the run: full size, own code (sha256), the 4-bit model was made by the
  learner's `prepare.py`, peak under the budget, held-out loss below the untuned 4-bit baseline by a
  margin set after measuring, chrF gain over the baseline (as M7), reload matches.
  Dashboard metrics as in `module.toml`: `final_loss`, `peak_mem_gb`, `tokens_per_sec`, `trainable_pct`.
- **Lesson sections:** 0 why 7B doesn't fit (bf16 7B = 15 GB just to hold; training it fully would
  need ~120 GB); 1 numbers in fewer bits (int8, int4, levels); 2 quantize one matrix by hand
  (scale and bias per group, error); 3 group size (error vs extra bits, sweep 32/64/128);
  4 quantize a real model (1.5B from M7 for speed: size and held-out loss at 16/8/4 bits) and the
  7B numbers measured by the builder; 5 LoRA on a quantized layer: gradients flow through the frozen
  4-bit weights to A and B (shown on one `QuantizedLinear`); 6 gradient checkpointing (memory vs
  time, measured on a short run); 7 the QLoRA run and the M5 → M8 table; 8 your task.
- **Video:** narrated, Kokoro `af_heart`, step 1, same player, about 4 minutes.
- **Stretch:** `prepare.py --bits 8` and train on it; group size 32 vs 128; rank 16; compare with M7's
  1.5B run on the same task.

## Calls made after the builder check (author's, open to the user's correction)
- **Reuse of M7 code:** `train.py` uses the learner's own M7 `to_chat_record`, `mlx_lora_config`
  and `load_mlx_adapter`, and their M5 `build_example`/`collate` (as M6 used M5's): their code all
  the way down, so M7 is a prerequisite and errors name the M7 exercise. The sha256 check covers
  M8's `exercises.py` only, as before.
- **Time budget:** `train.py` should finish in about 15 minutes or less in all (baseline and tuned
  generation, training, reload) and `prepare.py` in about 5. If 2 epochs don't fit, train fewer
  steps (1 epoch) and set the margins from that run.
- **If a step doesn't fit the memory budget**, in this order: gradient accumulation (2 x 4 instead of
  batch 8, same effective batch); then a shorter generation length for scoring; then raise the
  training budget to M7's 18 GB. Never shrink the model or skip the learner's own conversion.
  If `mlx_lm.convert` on the bf16 checkpoint can't fit, tell the user before changing exercise 5.
- **Exercise 1 vs `mx.quantize`:** MLX's affine quantization snaps a range end to a level, so codes
  and scales won't match MLX exactly; tests compare dequantized weights within scale / 2, and the
  lesson says why.
- **Lesson section 4's 16/8/4 comparison** uses the 1.5B model (the bf16 7B alone is 15 GB); the 7B's
  4-bit vs 8-bit numbers are measured by the builder and shown in a table.

## Left to the builder
Steps, learning rate, the memory budget and margins (from real runs); whether the lesson's 16/8/4
comparison uses the 1.5B or the 7B (keep the lesson under ~16 GB and a few minutes); lesson wording
and numbers; video scenes; exact question wording.
