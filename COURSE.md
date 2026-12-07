# LLM Fine-Tuning, Step by Step — Course Structure

A hands-on course that teaches LLM fine-tuning by building it yourself, one step at a time, on a single Apple Silicon laptop.

**Reference hardware:** MacBook Pro, Apple M5 Max, 36 GB unified memory
**Philosophy:** first build each idea from scratch on a tiny model so you understand it, then use the production tool for the same job on a real model.

---

## 1. Who this is for

- Comfortable with Python and basic NumPy
- Has used an LLM API or chat app, but has never trained or fine-tuned a model
- Wants intuition *and* working code, not just a script copied from somewhere

No prior PyTorch is required. Module 1 covers what you need.

---

## 2. What fits on a 36 GB Mac

Unified memory is shared by the CPU, the GPU and macOS, so plan on roughly **26–28 GB** being usable for training. The figures below are rough guides. Sequence length and batch size move them a lot.

| Technique | Comfortable | Possible, but tight | Notes |
|---|---|---|---|
| Full fine-tune (bf16 + AdamW) | 0.5B | ~1.5B | About 12–16 bytes per parameter, plus activations |
| LoRA (bf16 base) | 1B–4B | 7B–8B | Base weights take ~2 bytes per parameter; adapters are tiny |
| QLoRA (4-bit base) | 7B–8B | 14B | Base weights take ~0.5–0.6 bytes per parameter |
| Inference (4-bit) | ≤ 14B | ~30B | Useful for running the larger "teacher" models used in eval |

**Toolchain choice:**

- **MLX + `mlx-lm`** is the main engine for real fine-tuning runs. It's Apple-native, fast, and supports LoRA, QLoRA and full fine-tuning on Apple Silicon.
- **PyTorch (MPS backend)** is used for the from-scratch modules, because it's the most common framework and the clearest way to learn.
- **Hugging Face `transformers` / `peft` / `trl` / `datasets`** cover the industry-standard APIs. They run on MPS, but `bitsandbytes` 4-bit quantization is CUDA-only, so QLoRA happens in MLX.
- **llama.cpp / Ollama** handle export and local serving.

Default models are small open-weight models from the Qwen, Llama, Gemma, SmolLM and Phi families. Every lesson names a "tiny" model (≤ 0.5B) for fast iteration and a "real" model (1B–8B) for the full run.

---

## 3. Course map

```
Part A  Foundations          M0 Setup → M1 Tensors & PyTorch → M2 How LLMs work → M3 Tokenizers
Part B  Training from zero   M4 Training loop from scratch → M5 Full fine-tune of a small model
Part C  Efficient tuning     M6 LoRA from scratch → M7 LoRA with MLX/PEFT → M8 QLoRA
Part D  Making it useful     M9 Data curation → M10 Instruction & chat tuning → M11 Evaluation
Part E  Alignment            M12 Preference tuning (DPO/ORPO) → M13 RL with verifiable rewards (GRPO)
Part F  Shipping             M14 Merge, quantize, export → M15 Serve & integrate
Capstone                     M16 End-to-end domain specialist
Part G  Beyond text          M17 Vision-language → M18 Speech-to-text → M19 Image generation   (optional)
```

Estimated total time: **40–60 hours** for M0–M16, plus about **12–15 hours** for the optional Part G. Each module takes about 2–4 hours.

Part G is optional: the core course is complete at the capstone. Do it after M8 at the earliest, since it reuses LoRA, QLoRA and the evaluation habits from Parts C and D.

---

## 4. Modules

Each module lists **Goal**, **You'll build**, **Checkpoint** (the auto-graded check that you got it right), and **Stretch**.

### Part A — Foundations

#### M0 · Environment & Apple Silicon setup
- **Goal:** get a reproducible environment and understand unified memory.
- **You'll build:** a `uv`-managed environment, plus a `doctor.py` script that checks MPS and MLX availability, free memory, and the Python version.
- **Concepts:** unified memory vs VRAM, MPS vs MLX, dtypes (fp32/bf16/fp16), watching memory with `asitop` / Activity Monitor.
- **Checkpoint:** `make doctor` passes.
- **Stretch:** benchmark matmul throughput on the CPU, MPS and MLX.

#### M1 · Tensors, autograd & PyTorch essentials
- **Goal:** know just enough PyTorch to read and write training code.
- **You'll build:** linear regression, then a 2-layer MLP, trained with a handwritten loop and no high-level trainer.
- **Concepts:** tensors, broadcasting, `requires_grad`, `.backward()`, optimizers, `nn.Module`, device placement.
- **Checkpoint:** the MLP reaches 95% or better on a toy classification set.

#### M2 · How an LLM actually works
- **Goal:** a working mental model of a decoder-only transformer.
- **You'll build:** load a tiny pretrained model, inspect its layers, extract logits by hand, and write greedy, temperature and top-p sampling yourself.
- **Concepts:** embeddings, attention, the KV cache, next-token prediction, logits → probabilities, what "weights" and "parameters" mean.
- **Checkpoint:** your handwritten generation loop matches `model.generate()` token for token in greedy mode.
- **Stretch:** visualize attention patterns for one prompt.

#### M3 · Tokenizers & chat templates
- **Goal:** understand what the model really sees.
- **You'll build:** a toy BPE tokenizer; then inspect a real tokenizer's special tokens and render conversations through `apply_chat_template`.
- **Concepts:** BPE, special tokens, BOS/EOS, padding sides, chat templates, why template mismatches silently ruin fine-tunes.
- **Checkpoint:** correctly predict the token count and the template output for five tricky inputs.

### Part B — Training from zero

#### M4 · The training loop, from scratch
- **Goal:** demystify "training" completely.
- **You'll build:** a character-level GPT (about 1–10M parameters) trained from zero on a small text corpus.
- **Concepts:** causal LM loss, train/val split, learning-rate schedules (warmup + cosine), gradient clipping, gradient accumulation, overfitting, loss curves.
- **Checkpoint:** validation loss drops below the target threshold and samples look like plausible text.
- **Stretch:** add mixed precision and measure the speedup and the memory saved.

#### M5 · Your first real fine-tune (full fine-tune)
- **Goal:** fine-tune a pretrained ~0.5B model by updating every weight.
- **You'll build:** a full fine-tune for a narrow style task (for example, rewriting text in a fixed tone), done twice: once with your own loop and once with the HF `Trainer`.
- **Concepts:** pretrained vs fine-tuned weights, loss masking on prompt tokens, catastrophic forgetting, measuring the memory cost of optimizer state.
- **Checkpoint:** the fine-tuned model beats the base model on a held-out style test, and you can report the peak memory you measured.
- **Lesson to take away:** you'll see why full fine-tuning doesn't scale on a laptop, which motivates Part C.

### Part C — Parameter-efficient fine-tuning

#### M6 · LoRA from scratch
- **Goal:** understand low-rank adaptation down to the math.
- **You'll build:** a `LoRALinear` layer from scratch; inject it into the M5 model's attention projections; freeze the base; train.
- **Concepts:** the update ΔW = BA, rank `r`, `alpha` scaling, which modules to target, trainable-parameter counts, merging adapters back into the weights.
- **Checkpoint:** a unit test confirms the layer equals the base layer at initialization, the trainable parameter count is under 1%, and quality comes within a few percent of the M5 full fine-tune.
- **Stretch:** sweep `r ∈ {2, 8, 32}` and plot quality against parameter count.

#### M7 · LoRA with real tools (MLX & PEFT)
- **Goal:** run LoRA at a realistic scale with production tooling.
- **You'll build:** the same task on a 1B–4B model, once with `mlx_lm.lora` and once with `peft`, with a side-by-side comparison of speed and memory.
- **Concepts:** adapter configs, saving and loading adapters, the effect of sequence length on memory, tokens/sec as the metric to watch.
- **Checkpoint:** an adapter that loads and produces the expected style on a fixed prompt set.

#### M8 · QLoRA: bigger models, same laptop
- **Goal:** fine-tune a 7B–8B model on 36 GB.
- **You'll build:** quantize a base model to 4-bit in MLX and train LoRA adapters on top of it.
- **Concepts:** quantization (int8/int4, group size), the quality vs memory trade-off, why gradients still flow through the adapters, gradient checkpointing.
- **Checkpoint:** a QLoRA run on a 7B-class model finishes within the memory budget and beats an untuned 4-bit baseline on the eval set.

### Part D — Making it useful

#### M9 · Data: the part that actually matters
- **Goal:** learn to build training data that works.
- **You'll build:** a data pipeline covering loading, cleaning, deduplication (exact and MinHash), length filtering, formatting to chat JSONL, and train/val/test splits. You'll also generate synthetic data with a larger local model and filter it.
- **Concepts:** quality over quantity, data contamination, diversity, licensing, synthetic data pitfalls, how many examples are "enough".
- **Checkpoint:** the dataset validator passes (schema, no leakage between splits, length distribution within bounds).

#### M10 · Instruction & chat tuning (SFT)
- **Goal:** turn a base model into an assistant for your task.
- **You'll build:** supervised fine-tuning with `trl`'s `SFTTrainer` (or MLX) on the M9 dataset, with loss masked to assistant turns only.
- **Concepts:** base vs instruct models, multi-turn formatting, completion-only loss, packing, system prompts, stop-token problems.
- **Checkpoint:** the model follows the output format on 90% or more of held-out prompts.

#### M11 · Evaluation you can trust
- **Goal:** stop guessing whether your fine-tune got better.
- **You'll build:** an eval harness with exact-match / regex metrics, an LLM-as-judge using a local model, a regression suite for general capability (to catch forgetting), and a comparison report across runs.
- **Concepts:** perplexity vs task metrics, judge bias, sample sizes and noise, experiment tracking (MLflow, W&B, or plain JSON logs).
- **Checkpoint:** a single command produces a report comparing the base, M7, M8 and M10 models.

### Part E — Alignment

#### M12 · Preference tuning: DPO & ORPO
- **Goal:** teach the model *which* answer is better, not just *an* answer.
- **You'll build:** a preference dataset of (prompt, chosen, rejected) triples; implement the DPO loss by hand, then train your M10 model with it (MLX); `trl`'s `DPOTrainer` is shown alongside.
- **Concepts:** RLHF in brief, reward models, the DPO objective, β, reference models, ORPO as a single-stage alternative.
- **Checkpoint:** your handwritten DPO loss matches a library implementation to within tolerance; on held-out pairs the model learned the preferences (reward accuracy at least 60%, DPO loss below its starting value), and nothing (format, stops, MMLU, the code score) got worse beyond noise. The win rate against the SFT model is reported with its interval, not required.

#### M13 · RL with verifiable rewards (GRPO)
- **Goal:** improve reasoning on tasks where correctness can be checked.
- **You'll build:** GRPO on Qwen2.5-1.5B-Instruct for generated arithmetic word problems, with a reward checked by code, your own advantages, KL estimate, loss and pass@k.
- **Concepts:** policy optimization, group-relative advantages, reward hacking, KL penalties, pass@k and sharpening, why RL is expensive.
- **Checkpoint:** accuracy on 500 held-out problems improves over the starting (SFT) model beyond noise (the paired 95% interval lies above 0), with the answer format and MMLU no worse.

### Part F — Shipping

#### M14 · Merge, quantize & export
- **Goal:** turn adapters into deployable artifacts.
- **You'll build:** merge your M10 and M12 adapters into Qwen2.5-1.5B by hand, write the GGUF file yourself (llama.cpp's tensor names, the model's settings, the vocabulary), Q8_0 quantization byte for byte with llama.cpp's, Q4_K_M with `llama-quantize`, and a model card; compare quality and size in `llama-server`.
- **Concepts:** merged vs separate adapters, GGUF, quantization formats (Q8_0, K-quants), bits per weight, model cards, licensing for redistribution.
- **Checkpoint:** your merge matches mlx-lm's, llama.cpp tokenizes like Hugging Face and your Q8_0 bytes match `llama-quantize`'s; every GGUF answers in the format at least 95% of the time, Q8_0 is no worse than F16 beyond noise, and Q4_K_M keeps at least 90% of F16's MMLU (M11's regression score).
- **Stretch:** model merging (linear, TIES, SLERP) of two adapters.

#### M15 · Serve & integrate
- **Goal:** use your model like a real product.
- **You'll build:** serve your M14 GGUF with `llama-server` behind an OpenAI-compatible API (Ollama shown as an option); write the client side yourself (requests, streamed replies, trimming history to the context, latency percentiles, reply checks, retries) and a terminal chat (`chat.py`) on it; measure 1 vs 8 users, prompt caching, and your fine-tuned model against Qwen2.5-1.5B-Instruct told the format and given examples.
- **Concepts:** throughput vs latency, continuous batching, time to first token, context length limits, prompt caching, retries, when to fine-tune vs when to use RAG or prompting.
- **Checkpoint:** an end-to-end smoke test hits the local API and validates its responses with your checks and the course's (which must agree, including on a reply cut off at its token limit); streamed text matches non-streamed, 8 users at once give at least 1.5× the throughput of 1, the cache saves at least 90% of a long prompt's work, a too-long conversation is trimmed and answered, and your model stays in the format at least 95% of the time.

### Capstone

#### M16 · Build a domain specialist end to end
- **Goal:** take a task you haven't seen from data to a served model, on your own code, and find out honestly whether it got better.
- **You'll build:** the guided track is a structured extractor: messy expense notes → one JSON record (vendor, date, amount, currency, category, payment). You write the task's pieces (the canonical reply, reading a reply, checking a record against the schema, scoring each field and each slice, the leakage check); one command, `capstone.py`, runs the whole loop with them and your M7, M10, M11, M14 and M15 code: data check and dataset card → two LoRA runs on Qwen2.5-1.5B-Instruct (every note dated, then one note in five undated) → scoring against the base model by field and by slice → export as Q4_K_M and Q8_0 → serving with the JSON schema forced → report. Then you write it up.
- **Concepts:** dataset cards, leakage and held-out slices, canonical targets, exact match vs per-field accuracy, finding a gap by slice and fixing it in the data, measuring what quantization costs on your task, constrained decoding.
- **Checkpoint:** the shipped run beats the base model with an interval above zero, the by-slice table is there, the served file gives the same records as MLX at least 90% of the time and only valid records with the schema forced, and the dataset card, configs, report, GGUF and write-up are all there.
- **Other tracks:** `capstone.py --task DIR` runs any task folder (a `task.toml`, data, and a schema or a scoring function). The README describes the other tracks in those terms; they're yours to try, not graded:
  1. **Support bot:** answers in a company's voice from its docs (SFT + DPO).
  2. **Structured extractor:** reliable JSON output from messy text (SFT + format eval): the guided track.
  3. **Code helper:** a small model that's good at one library or language (SFT + unit-test reward via GRPO).
  4. **Personal writing style:** a model that writes like you (data curation focus).

**Deliverables:** dataset card, training config, eval report against the base model, exported GGUF, a short write-up of what worked and what didn't.

### Part G — Beyond text (optional)

The same ideas apply to models that see and hear: a training loop, LoRA, good data and honest evaluation. What changes is how the input becomes embeddings. Images are cut into patches and audio into short frames, and an *encoder* turns each one into a list of numbers, like a token embedding. Each module first shows that change on its own, then fine-tunes a real model on the Mac.

M17, M18 and M19 are built. Model choices and memory figures are measured on the reference Mac before each module is written.

#### M17 · Vision-language models
- **Goal:** fine-tune a model that reads images: here, receipts into the same JSON record as M16.
- **You'll build:** follow one receipt through SmolVLM-500M-Instruct (SigLIP vision encoder, pixel-shuffle projector, SmolLM2 language model): patches, the projector, image tokens in the chat template, tiling; then `train.py` draws 700 receipts from M16's records, trains a LoRA adapter with `peft` on the Mac's GPU using your exercises, and scores the base and tuned models on 100 held-out receipts.
- **Concepts:** the vision encoder, image patches as tokens, the projector that joins vision to language, image tokens in chat templates, freezing the vision encoder vs training it, image resolution (tiling) vs memory.
- **Checkpoint:** the tuned model beats the base model on the held-out receipts (every field right, M16's rules) with an interval above zero, writes valid records at least 95% of the time, and the saved adapter loads back the same.
- **Stretch:** LoRA on the projector too (`--connector`); tiled images (`--tiles`).

#### M18 · Speech-to-text (Whisper)
- **Goal:** fine-tune a speech model so it writes a domain's words right: here, the words of this course (LoRA, GGUF, llama.cpp, JSON), which Whisper writes as they sound ("Jason").
- **You'll build:** turn a clip into a log-mel spectrogram by hand and see what Whisper's encoder receives; then `train.py` has your Mac's voices speak 500 notes about the course, and trains Whisper small's decoder (encoder frozen) with `transformers` on the Mac's GPU, using your exercises; it scores the base and tuned models on 100 clips in voices and sentences it never trained on.
- **Concepts:** sample rate, spectrograms and mel bands, padding to 30 seconds, encoder-decoder models (vs the decoder-only LLMs of the main course), the decoder's special tokens, word error rate (WER) and normalizing text, why domain words get misheard, freezing the encoder.
- **Checkpoint:** the tuned model's WER on the held-out clips is below the base model's with an interval above zero and at most two thirds of it, the run's scoring matches the course's, and the saved model loads back the same.
- **Stretch:** your own voice with `transcribe.py`; LoRA instead (`--lora`).

#### M19 · Image generation (diffusion LoRA)
- **Goal:** teach an image model a new subject from a handful of pictures: here, ftbot, a robot mascot the course draws, which Stable Diffusion has never seen.
- **You'll build:** squeeze a picture into latents with the VAE, add noise to it step by step, and write out the denoising loop with the model's guess at the clean picture at every step; then `train.py` trains a LoRA on Stable Diffusion 1.5's U-Net attention with `diffusers` and `peft` on the Mac's GPU, using your noise schedule and `add_noise` in the training loop, and makes the same 26 pictures before and after from the same seeds.
- **Concepts:** diffusion and denoising, latents and the VAE, the noise schedule and the forward process, the U-Net that predicts noise, the text encoder and cross-attention, classifier-free guidance, trigger words, CLIP similarity, language drift, overfitting on a few images, why this is slow on a Mac and how to keep runs short.
- **Checkpoint:** with the trigger word, generated pictures score closer to the training pictures (CLIP similarity) than the base model's, with a paired interval above zero; pictures of other things don't move toward them or away from their own words; and the saved LoRA loads back and makes the same picture.
- **Stretch:** different LoRA ranks and step counts, charting quality against training time; your own pictures (`--images DIR --trigger WORD`).

---

## 5. How each module is laid out

```
modules/
  m06_lora_from_scratch/
    README.md          # concept explainer + learning objectives
    lesson.ipynb       # guided, runnable walkthrough
    exercises.ipynb    # TODO cells for you to complete
    solutions/         # reference solutions (try first!)
    src/               # reusable code the lesson builds up
    tests/
      test_checkpoint.py   # the auto-graded checkpoint
    config.yaml        # model names, hyperparams, memory notes
```

**What makes it interactive:**
- **Checkpoint tests:** `make check M=06` runs that module's pytest suite against *your* exercise code and gives specific hints when a test fails.
- **Progress dashboard:** `make progress` opens a local page that updates live as you pass checkpoints. It shows the next step to take, the route through the course, and charts of your results across attempts. `make progress TEXT=1` prints the same in the terminal.
- **Memory meter:** a shared helper prints peak memory and tokens/sec for every training run, so you build intuition for the hardware.
- **Predict-then-run cells:** before key cells, the notebook asks you to predict the loss, memory or output, then shows the actual result.
- **Tiny-first defaults:** every config has a `--tiny` flag that finishes in under 2 minutes for fast iteration.

---

## 6. Proposed repo layout

```
finetuning-llm/
  README.md              # quick start + course pitch
  COURSE.md              # this document
  pyproject.toml         # uv-managed deps
  Makefile               # doctor, check, progress, clean
  common/                # shared utils: memory meter, data loaders, eval harness
  data/                  # small bundled datasets (+ download scripts for larger ones)
  modules/
    m00_setup/
    m01_pytorch_essentials/
    ...
    m16_capstone/
    m17_vision_language/   # Part G (optional)
    m18_speech_to_text/
    m19_image_generation/
  scripts/
    doctor.py
    progress.py
  outputs/               # gitignored: checkpoints, adapters, logs
```

---

## 7. Build order (suggested roadmap for the repo)

1. **Skeleton:** `pyproject.toml`, `Makefile`, `doctor.py`, `common/memory.py`, the M0 checkpoint.
2. **Core path:** M2 → M4 → M5 → M6 → M7. This is the minimum viable course and teaches the essence.
3. **Scale and data:** M8, M9, M10, M11.
4. **Advanced:** M12, M13.
5. **Shipping:** M14, M15, then the capstone (M16).
6. **Polish:** M1 and M3 deep dives, stretch goals, diagrams, troubleshooting FAQ.
7. **Beyond text (optional):** M17, M18, M19, after the core course. Each one starts by measuring memory and speed on the reference Mac.

---

## 8. Common pitfalls to cover (troubleshooting appendix)

- Chat template mismatch between training and inference
- Forgetting to mask prompt tokens, so the model learns to echo the prompt
- EOS token missing from training data, so generation never stops
- MPS operations that silently fall back to the CPU (`PYTORCH_ENABLE_MPS_FALLBACK`)
- Memory pressure and swap ruining throughput (watch the memory pressure graph, not just "used")
- Learning rate too high for LoRA, so loss spikes and the model collapses
- Evaluating on data that leaked into training
