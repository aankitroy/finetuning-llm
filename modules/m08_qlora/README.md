# M8 · QLoRA: bigger models, same laptop

**Builds on M5 to M7.** You fine-tuned every weight of a 0.5B model (M5), built LoRA by hand (M6), and trained it with mlx-lm on a 1.5B model (M7). Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** fine-tune a model with **7.6 billion** parameters, Qwen2.5-7B-Instruct, on your Mac. In 16 bits its weights alone are 15 GB, and a full fine-tune would need about 120 GB. So you **quantize** it: store each frozen weight in 4 bits, a group at a time, and train LoRA adapters on top. That's **QLoRA**. You'll quantize a matrix by hand first, so 4 bits isn't magic, then quantize the 7B model with your own code and train it on the M5 task in under 9 GB.

**Time:** about 4 hours.

**Download:** [Qwen2.5-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct) (about 15 GB, Apache-2.0 licence), once, by `prepare.py`. After that only your 4.3 GB 4-bit copy is used. The lesson uses the 1.5B model from M7. The checkpoint's exercise tests use tiny random models.

**Memory:** `prepare.py` peaked at about 8 GB and `train.py` at about 8.5 GB on the reference Mac. The lesson peaks at about QQ_LESSON_PEAK GB. Close the lesson notebook (or restart its kernel) before you run `train.py`.

**Mac only:** MLX runs only on Apple-silicon Macs.

**Builds on your code:** `train.py` uses your M5 `build_example` and `collate` for the batches, and your M7 `to_chat_record`, `mlx_lora_config`, `tokens_per_sec` and `load_mlx_adapter`. Finish M7 first.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M8's first step: a 4-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m08_qlora/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | Why a 7B model doesn't fit | what 15 GB of weights costs to train |
   | 1 | Numbers in fewer bits | bits, levels, int8 and int4 |
   | 2 | Quantize one matrix by hand | scale, bias, codes, and the error |
   | 3 | Group size | why groups, and what they cost in extra bits |
   | 4 | Quantize a real model | the 1.5B at 16, 8 and 4 bits: size and loss |
   | 5 | LoRA on a 4-bit layer | how gradients reach A and B through frozen 4-bit weights |
   | 6 | Gradient checkpointing | trading a little time for a lot of memory |
   | 7 | QLoRA on the 7B | the run, and M5 to M8 side by side |
   | 8 | Your task | the exercises and the runs |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `quantize(w, bits, group_size)` | codes, a scale and a bias per group | 2 |
   | 2 | `dequantize(codes, scales, biases, group_size)` | back to numbers, and the rounding error | 2 |
   | 3 | `bits_per_weight(bits, group_size)` | what the scales and biases add | 3 |
   | 4 | `quantized_gb(n_params, bits, group_size)` | a model's size before you make it | 3 |
   | 5 | `convert_to_4bit(hf_path, out_dir, bits, group_size)` | quantizing a whole model with mlx-lm | 4 |

   Check your progress any time with `make check M=08`. The exercise tests run in seconds.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on levels, group size, model sizes, gradients, checkpointing and what 4 bits cost. Predict first, then check yourself in the notebook.

4. **Quantize the 7B model:**
   ```bash
   uv run python modules/m08_qlora/prepare.py
   ```
   It downloads Qwen2.5-7B-Instruct the first time, quantizes it to 4 bits in groups of 64 with your exercise 5 (about 7 seconds once downloaded), writes it to `outputs/m08/qwen7b-4bit/`, and compares its size with your exercise 4's prediction: 15.23 GB becomes 4.28 GB.

5. **Train QLoRA:**
   ```bash
   uv run python modules/m08_qlora/train.py
   ```
   It scores the untuned 4-bit model, puts rank-8 adapters (alpha 16) on `q_proj`, `k_proj`, `v_proj` and `o_proj` in all 28 blocks (5,046,272 numbers, 0.066% of the weights), trains them for 2 epochs (100 steps) at learning rate 2e-4 with gradient checkpointing, scores the tuned model, saves the adapter (about 20 MB), and loads it back onto a fresh 4-bit model with your M7 `load_mlx_adapter` to check it gives the same replies. About 3 minutes. It also prints your M5, M6 and M7 results next to it, if you have them.

6. **Pass the checkpoint:** run `make check M=08`. M8 turns green when every exercise passes, your answers are right, `prepare.py` made a 4-bit model with your current code, and your latest `train.py` run, with your current code (re-run both after you change `exercises.py`):
   - trained on the 4-bit model
   - brought the held-out loss down by at least **1.0** below the untuned 4-bit model's (2.37 → 0.54 in the reference run)
   - rewrote the test set at least **3** chrF points closer to the reference rewrites than the untuned model did (+6.4 in the reference run)
   - loaded back from disk and gave the same reply for at least **95%** of the 60 fixed prompts
   - peaked under **12 GB** (8.5 GB with gradient checkpointing; 13.8 GB without it)

## What the reference runs measured

The 7B model at three sizes (held-out loss on the M5 task, untuned):

| | size on disk | memory to run | held-out loss |
|---|---|---|---|
| 16 bits (bf16) | 15.2 GB | 17.3 GB | 2.388 |
| 8 bits, groups of 64 | 8.1 GB | 10.5 GB | 2.377 |
| 4 bits, groups of 64 | 4.3 GB | 6.8 GB | 2.374 |

QLoRA on the 4-bit 7B, 100 steps:

| | gradient checkpointing on | off |
|---|---|---|
| training time | 92–106 s | 85 s |
| peak memory (macOS) | 8.4–8.5 GB | 13.8 GB |
| held-out loss after | 0.542 | 0.542 |

The same task, all the way through:

| | model | what trains | held-out loss after |
|---|---|---|---|
| M5 | 0.5B, 32-bit | every weight | 0.94 |
| M6 | 0.5B, 32-bit | your LoRA, 0.22% | 0.90 |
| M7 | 1.5B, 16-bit | mlx-lm LoRA, 0.14% | 0.685 |
| M8 | 7.6B, 4-bit | QLoRA, 0.066% | 0.542 |

The untuned 7B starts at a higher loss (2.37) than the 1.5B (1.16): it writes good rewrites, but in its own words, so it gives the house style's exact wording a low probability. That's what the adapters teach it.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **quantization** | Storing numbers with fewer bits, by rounding each to the nearest of a few levels. | 1 |
| **bits** | How much space one stored number takes. n bits give 2**n levels. | 1 |
| **level** | One of the evenly spaced values a quantized number can take. | 1 |
| **int8**, **int4** | Whole numbers stored in 8 or 4 bits: 256 or 16 levels. | 1 |
| **code** | The whole number a weight is stored as: which level it's nearest to. | 2 |
| **scale** | The spacing between neighbouring levels in a group. | 2 |
| **bias** | Where level 0 sits in a group: its smallest number. (Not a layer's bias.) | 2 |
| **group size** | How many weights share one scale and one bias. | 3 |
| **QLoRA** | LoRA adapters trained on top of a quantized, frozen model. | 5 |
| **gradient checkpointing** | Keeping only some activations, and recomputing the rest during the backward pass. | 6 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `w.reshape(rows, cols // g, g)` | Splits each row into groups of g. | Quantizing group by group. |
| `x.min(axis=-1, keepdims=True)` | The smallest number in each group, keeping the shape lined up. | Each group's bias. |
| `mx.round(x)` | Rounds to the nearest whole number. | Picking each weight's level. |
| `mx.clip(x, 0, 15)` | Keeps numbers between 0 and 15. | Codes that fit in 4 bits. |
| `mx.where(cond, a, b)` | `a` where cond is true, else `b`. | Avoiding a divide by zero. |
| `.astype(mx.uint8)` | Stores as unsigned 8-bit whole numbers. | The codes. |
| `x[..., None]` | Adds a size-1 last axis, so one value spreads over a group. | Dequantizing. |
| `mx.quantize(w, group_size, bits)` | MLX's own quantization (it packs the codes). | Checking yours. |
| `convert(path, out, quantize=True, q_bits=4, q_group_size=64)` | mlx-lm's whole-model quantization. | Exercise 5. |
| `TrainingArgs(..., grad_checkpoint=True)` | Turns on gradient checkpointing in mlx-lm. | train.py. |

## Stretch

- `uv run python modules/m08_qlora/prepare.py --bits 8` makes an 8-bit copy (`outputs/m08/qwen7b-8bit/`). Train on it with `train.py --model-dir outputs/m08/qwen7b-8bit`: is it any better, and what does it cost in memory? (The checkpoint wants the 4-bit run, so run the 4-bit one again afterwards.)
- Run `train.py --no-checkpointing` and compare the peak memory and the time.
- Quantize with `--group-size 32` and `--group-size 128` and compare the size on disk with your exercise 4.

## Stuck?

- `make hint M=08 EX=3` gives a nudge for exercise 3 (`EX=q2` for question 2).
- `make solution M=08 EX=3` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=08`, which also puts the lesson notebook back to unrun.
