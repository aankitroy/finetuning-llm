# M14 · Merge, quantize & export — design

Chosen in chat on 2026-12-03: approach 1 below ("ok"), after the user had handed technical choices
to Claude ("please proceed with what you feel right"). Calls not quoted from COURSE.md are
*Claude's call*.

## Why
COURSE.md M14: turn adapters into deployable artifacts. Merge LoRA into the base weights, convert
to GGUF, quantize (Q4_K_M, Q8_0), compare quality and size. Concepts: merged vs separate adapters,
GGUF, quantization formats, model cards, licensing for redistribution. Checkpoint: the GGUF model
runs in llama.cpp and passes the M11 regression suite with little degradation. Stretch: model
merging (linear, TIES, SLERP) of two adapters.

The learner's product so far is a rewrite assistant that lives as a base model plus two adapter
folders and only runs inside this course's Python. M14 makes it one file any llama.cpp-based tool
can run (M15 serves it). The learner should leave knowing what is inside that file.

## Goals / non-goals / anti-goals
- Goals: same beginner-first shape as M1–M13 (video first, concept-first lesson with **What each
  line does** boxes, glossary, syntax table, numbered steps and "In plain words" in exercises,
  Predict cells, hints, `make solution`). The learner writes the LoRA merge, the GGUF tensor
  names, the model's GGUF settings, the vocabulary, Q8_0 quantization (byte-for-byte with
  llama.cpp's), and the size arithmetic; their code produces the file llama.cpp runs.
- Non-goals: Ollama (M15); serving (M15); writing K-quants (Q4_K_M) by hand (explained, done by
  `llama-quantize`); llama.cpp's own `convert_hf_to_gguf.py` (mentioned as the normal route);
  uploading to the Hugging Face Hub (shown, not run); merging M13's maths adapter.
- Anti-goals: a checkpoint that passes on a file llama.cpp merely loads (it must answer in the
  format and keep its MMLU); claims about quality without intervals; touching the learner's
  earlier outputs; runs that push the Mac into swap.

## Constraints
- Mac M5 Max, 36 GB, ~20 GB used by other apps: `export.py` peak ≤ 16 GB, lesson ≤ 12 GB, one
  model in memory at a time; the llama-server runs one at a time.
- New dependencies: the `gguf` Python package (MIT, from the llama.cpp project, pure Python) in the
  `course` group; llama.cpp from Homebrew (`brew install llama.cpp`) for `llama-quantize`,
  `llama-server`, `llama-tokenize`. A missing binary gives a plain "brew install llama.cpp"
  message before anything loads. No new model download.
- Prerequisites: the learner's M10 adapter and M12 DPO adapter (`outputs/m10/adapter`,
  `outputs/m12/adapter`), their M7 loader (via M12's `dpo_model`), their M11 exercises (bootstrap,
  paired difference, MMLU prompt, letter pick) and M11's 285 MMLU questions; M5's test sentences
  and buzzword list. Missing ones get a plain "run M12's train.py first" message.
- Never touch the learner's own files; build-time runs use `FTCOURSE_OUTPUTS` in scratch and
  `FTCOURSE_SOLUTIONS=1`.

## Approaches
How the GGUF file gets written:
1. **The learner writes the converter (chosen).** Merge by hand; write the GGUF with the `gguf`
   package: llama.cpp's tensor names, the qwen2 settings, the GPT-2-style vocabulary with token
   types; Q8_0 by hand, checked byte for byte against `llama-quantize`; Q4_K_M by `llama-quantize`.
2. Download llama.cpp's `convert_hf_to_gguf.py`: less to learn, and the script must match the
   installed llama.cpp version.
3. `ollama create --quantize`: one command, nothing learned about the file.

## Spike results (2026-12-03, throwaway code in the session scratchpad)
Base Qwen2.5-1.5B + the M12 build's M10 adapter + its DPO adapter, fused in MLX (3.6 s), written
as GGUF F16 with `gguf` 0.19.0 (338 tensors, 3.09 GB, 8 s). Homebrew llama.cpp build 12774 loads
it; `llama-tokenize` gives the same ids as the Hugging Face tokenizer on a mixed test string
(accents, an em dash, `<|im_end|>`); greedy output is in the format, differing from MLX by one
near-tie word (bf16 vs f16 arithmetic). `llama-quantize`: Q8_0 1.65 GB (2.6 s), Q4_K_M 0.99 GB
(4.2 s). A hand-written Q8_0 (blocks of 32, f16 scale = max|x|/127, round half away from zero)
matched `llama-quantize`'s bytes exactly on three tensors including the embedding.

llama-server, M5's 50 test sentences (greedy, 96 tokens) and M11's 285 MMLU questions (letter
with the highest log-probability on the plain prompt, from `n_probs`):

| | size | format | chrF | buzzword-free | MMLU | tokens/s |
|---|---|---|---|---|---|---|
| F16 | 3.09 GB | 100% | 60.6 | 90% | 63.2% | 98 |
| Q8_0 | 1.65 GB | 100% | 60.6 | 90% | 63.5% | 144 |
| Q4_K_M | 0.99 GB | 100% | 62.1 | 88% | 59.3% | 179 |

Q4_K_M costs about 4 MMLU points (to be checked with intervals); Q8_0 nothing visible.

## The design
### What the learner writes (`exercises.py`, six)
1. `merge_lora(weight, lora_a, lora_b, scale, embedding=False)`: a linear layer gets
   W + scale · (A @ B)ᵀ (mlx-lm's layout: A is in × r, B is r × out); the token embedding, which the
   M10 and M12 adapters also train, gets W + scale · (A @ B) with no transpose (A is vocab × r,
   B is r × dims). Checked against mlx-lm's own `fuse()` for both. *(Claude's call, builder
   check: one function with a flag, not a seventh exercise.)* Qwen2.5-1.5B ties its output layer
   to the embedding, so merging the embedding changes the output layer too; the lesson says so.
2. `gguf_tensor_name(name)`: Hugging Face/MLX name → llama.cpp's (`model.layers.3.self_attn.q_proj.weight`
   → `blk.3.attn_q.weight`, embeddings, final norm, biases); None for a name llama.cpp doesn't use.
3. `gguf_settings(config)`: the `qwen2.*` keys from `config.json` (context length, embedding
   length, block count, feed-forward length, head counts, RoPE base, RMS-norm epsilon).
4. `build_vocab(tokenizer_json, n_vocab)`: tokens in id order with their types and the merges as
   strings. Types follow llama.cpp's own converter *(Claude's call, builder check)*: an added
   token is control if it is marked special *or looks special* (`<|...|>`, like Qwen's FIM and repo
   tokens, which tokenizer.json marks not special); other added tokens user-defined; the rest
   normal; padding up to the embedding's row count `[PAD<i>]`, unused. This also silences the
   load-time warning the spike's literal reading produced.
5. `quantize_q8_0(x)` → bytes (and `dequantize_q8_0`): 34 bytes per 32 weights; must equal
   `llama-quantize`'s Q8_0 bytes.
6. `bits_per_weight(n_bytes, n_weights)` and the size table (bf16, Q8_0's 8.5, Q4_K_M's ≈ 5).

Given: `gguf` writing calls, the tokenizer files, the llama.cpp process handling.

### `export.py`
Each heavy step in its own process; outputs in `outputs/m14/`:
1. **Merge:** base + the learner's M10 adapter, merged with their `merge_lora`; then + their M12
   DPO adapter, merged again; compared with mlx-lm's `fuse()` (max difference recorded).
2. **Write** `rewrite-f16.gguf` with their names, settings and vocabulary (and the chat template);
   check `llama-tokenize` against the Hugging Face tokenizer on fixed texts.
3. **Quantize:** `llama-quantize` to Q8_0 and Q4_K_M; their `quantize_q8_0` re-done on a few
   tensors and compared byte for byte with the Q8_0 file.
4. **Evaluate** each GGUF with `llama-server` (one at a time): M5's 50 test sentences (format,
   stopped, chrF, buzzword-free), 285 MMLU questions, tokens/s, file size, bits per weight; MLX
   merged model's MMLU as the reference. Intervals and paired differences with the learner's M11
   code. Cached by file hash.
5. **Model card** `outputs/m14/MODEL_CARD.md`: base model and its licence (Qwen2.5-1.5B,
   Apache-2.0), what was trained (M9 data, M10 SFT, M12 DPO), intended use and limits, the
   numbers above. `run.json`, `report.md`, `runs.jsonl`.

### Pass rule
Exercises pass; answers right; the latest run, with current code and current M10/M12 adapters:
- merge matches mlx-lm's fuse (max abs difference ≤ 1e-2 in bf16 terms); tokenization identical;
  the learner's Q8_0 equals llama-quantize's bytes on the checked tensors;
- every GGUF answers in the format ≥ 95% of the time;
- Q8_0 no worse than F16 beyond noise on format and MMLU (paired interval not entirely below 0);
- Q4_K_M keeps ≥ 90% of F16's MMLU (M11's regression score; the spike: 0.94) and is reported with
  its interval, not required to be within noise;
- model card present with the base licence; peak ≤ 16 GB.

### Lesson (≤ 12 GB)
*(Claude's call, builder check)*: the lesson runs before the exercises and `export.py`, so it needs
no real GGUF and no hidden converter. It writes and reads back a *toy* GGUF (two small tensors and
a few settings) to show the format, works on the tokenizer files directly for the vocabulary, does
Q8_0 on a random array, and takes quality numbers (sizes, MMLU, perplexity) from the course's
reference run in `data/reference_run.json`. No llama.cpp process and no model load beyond the
1.5B for the merge demo.

0 From adapters to one file · 1 Merging by hand (and why merged vs separate) · 2 Inside a GGUF
file (read the header with `gguf.GGUFReader`) · 3 Names and settings · 4 The vocabulary and
special tokens · 5 Q8_0 by hand · 6 K-quants in brief and the size table · 7 Quality vs size
(the reference run's sizes, speeds, MMLU and perplexity, read from `data/reference_run.json`) · 8 Licences and model
cards · 9 Model merging (linear and SLERP of two adapters, TIES in brief) · 10 Your task.

### Content
README (numbers from the reference run, glossary, syntax table, `brew install llama.cpp`),
answers.toml (six), hints, module.toml metrics (`size_q4_gb`, `mmlu_q4_ratio`, `q8_bytes_match`,
`tokens_per_sec_q4`, `peak_mem_gb`), `data/reference_run.json`, video (≈ 5 min), content and
export tests, `test_module_solutions` tiny run (a tiny GGUF, if the tiny model can be written and
run by llama.cpp; otherwise skip the llama.cpp parts in tiny mode with a test that says so),
CHANGELOG, COURSE.md M14 line, `doctor` (M0) learns to report llama.cpp as optional.

## Left to the builder
Exact fixed tokenization texts; how many tensors to byte-compare (at least 3, including the
embedding); llama-server flags; the MLX reference row's exact shape; the stretch merge script.
