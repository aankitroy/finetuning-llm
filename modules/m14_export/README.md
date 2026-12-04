# M14 · Merge, quantize & export

**Builds on M10, M11 and M12.** Your rewrite assistant is, so far, three things: the base model, your M10 adapter and your M12 adapter, and it only runs inside this course's Python. In M14 it becomes **one file** that llama.cpp, and the tools built on it (Ollama, LM Studio), can run on any computer. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** you write what turns the model into that file: the **merge** that adds an adapter into the weights, llama.cpp's **name** for every tensor, the model's **settings**, the **vocabulary** with its special tokens, **Q8_0 quantization** (so exact that your bytes are the same as llama.cpp's), and the size arithmetic. Then one command, `export.py`, makes the file in three sizes and tests each one, the M11 way.

**Time:** about 4 hours.

**Install:** llama.cpp, from Homebrew (it takes a minute):
```bash
brew install llama.cpp
```
`make doctor` shows whether it's there. `export.py` uses three of its programs: `llama-quantize`, `llama-server` and `llama-tokenize`. The `gguf` Python package (from the llama.cpp project) comes with `uv sync`.

**Download:** none. Qwen2.5-1.5B is already on your Mac (M10 used it).

**Memory and disk:** `export.py` peaked at about 10 GB in the reference run (merging); `llama-server` uses about 3.3 GB more while it tests the F16 file, but never at the same time as the merge. The lesson peaks at about 4 GB. The three files take about 5.7 GB of disk in `outputs/m14/`. Close the lesson notebook before you run `export.py`.

**Mac only for the runs:** MLX runs only on Apple-silicon Macs. Exercises 2 to 6 run anywhere; 1 needs MLX.

**Builds on your code:** `export.py` exports your M10 adapter (`outputs/m10/adapter`) and your M12 DPO adapter (`outputs/m12/adapter`), so run M12's `train.py` first. It scores the files with your M5 `chrf` and `count_buzzwords` and your M11 `bootstrap_ci`, `paired_difference`, `mmlu_prompt` and `pick_letter`.

## The idea in one picture

```
Qwen2.5-1.5B ─┐
 M10 adapter ─┼─ your merge_lora ──▶ one set of weights (bf16, 3 GB)
 M12 adapter ─┘                              │
            your names, settings, vocabulary ▼
                                      rewrite-f16.gguf (3.1 GB) ──llama-quantize──▶ Q8_0 (1.6 GB)
                                             │                                 └──▶ Q4_K_M (1.0 GB)
                         your quantize_q8_0 ─┴─ the same bytes as llama.cpp's Q8_0?
          each file in llama-server: M5's 50 test sentences + 285 MMLU questions, with intervals
```

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M14's first step: a 5-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m14_export/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | From adapters to one file | why export, and what llama.cpp needs |
   | 1 | Merging by hand | W + scale · (A @ B), and merged vs separate |
   | 2 | Inside a GGUF file | a header, settings, a vocabulary, tensors |
   | 3 | Names and settings | what llama.cpp calls each tensor |
   | 4 | The vocabulary and special tokens | normal, control, user-defined, unused |
   | 5 | Q8_0 by hand | 34 bytes for 32 weights |
   | 6 | K-quants and the size table | Q4_K_M in brief, bits per weight |
   | 7 | Quality vs size | what the reference run measured |
   | 8 | Licences and model cards | what Apache-2.0 asks of you |
   | 9 | Model merging | two adapters blended: linear, SLERP, TIES |
   | 10 | Your task | the exercises and `export.py` |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `merge_lora(weight, lora_a, lora_b, scale, embedding=False)` | an adapter, added into the weights | 1 |
   | 2 | `gguf_tensor_name(name)` | llama.cpp's names | 3 |
   | 3 | `gguf_settings(config)` | the model's shape, in the file | 3 |
   | 4 | `build_vocab(tokenizer_json, n_vocab)` | the vocabulary and its special tokens | 4 |
   | 5 | `quantize_q8_0(x)`, `dequantize_q8_0(data, n)` | 8-bit quantization, exactly | 5 |
   | 6 | `bits_per_weight(n_bytes, n_weights)` | what a size means | 6 |

   Check your progress any time with `make check M=14`. Your merge is compared with mlx-lm's own `fuse()`, and your Q8_0 with bytes llama.cpp's `llama-quantize` wrote.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on what merging gives up, the embedding's missing `.T`, Q8_0's bits per weight, control tokens, a file size by hand, and Apache-2.0.

4. **Export your model:**
   ```bash
   uv run python modules/m14_export/export.py
   ```
   1. **Merge:** the base model, plus your M10 adapter, plus your M12 adapter, each added with your `merge_lora`. mlx-lm does the same merge as a check.
   2. **Write** `outputs/m14/rewrite-f16.gguf` with your names, settings and vocabulary, and the chat template. Five fixed texts (accents, an em dash, code, an emoji, a chat prompt) must split into exactly the tokens Hugging Face's tokenizer gives.
   3. **Quantize** with `llama-quantize` to `rewrite-q8_0.gguf` and `rewrite-q4_k_m.gguf`. Your `quantize_q8_0` redoes three tensors (the embedding among them) and must give the same bytes.
   4. **Test** each file in `llama-server`, one at a time: M5's 50 test sentences (greedy, in the `Plain:` format?, chrF, buzzwords) and M11's 285 MMLU questions (the letter with the highest log-probability). The MLX model it came from is measured too, for reference.
   5. **Model card:** `outputs/m14/MODEL_CARD.md`, with the base model, its licence, what was trained, the numbers and the limits. Then `run.json`, `report.md`, and a line in `runs.jsonl`.

   About 4 minutes. A rerun reuses what still holds: the F16 file until your exercises or an adapter change, the small files until the F16 file changes, and each file's answers until the file changes (your M5 and M11 code score them afresh each time).

5. **Pass the checkpoint:** run `make check M=14`. M14 turns green when every exercise passes, your answers are right, and your latest `export.py` run, with your current code and adapters:
   - merged within 0.01 of mlx-lm's merge; tokenized the five texts exactly as Hugging Face does; gave the same Q8_0 bytes as `llama-quantize`
   - answered in the `Plain:` format at least 95% of the time with **every** file
   - Q8_0 no worse than F16 beyond noise on the format and MMLU; **Q4_K_M kept at least 90% of F16's MMLU** (M11's regression score)
   - wrote a model card naming the base model and its licence, and peaked under **16 GB**

## What the reference run measured

50 test sentences, 285 MMLU questions; each number the mean and its 95% interval.

| | MLX (before export) | F16 | Q8_0 | Q4_K_M |
|---|---|---|---|---|
| size | – | 3.09 GB | 1.65 GB | 0.99 GB |
| bits per weight | – | 16.03 | 8.53 | 5.11 |
| tokens/s (llama-server) | – | 56 | 78 | 103 |
| in the `Plain:` format | 100% | 100% | 100% | 100% |
| chrF | 61.2 | 60.5 (56.8–63.9) | 60.6 (56.9–64.0) | 61.6 (57.9–64.9) |
| buzzword-free | 90% | 90% | 90% | 88% |
| MMLU | 62.5% | 63.2% (57.5–68.8) | 63.5% (57.9–69.1) | 59.7% (54.0–65.6) |

Paired against F16 on the same questions: Q8_0's MMLU +0.4 points (+0.0 to +1.1), Q4_K_M's −3.5 points (−7.0 to −0.4). Q4_K_M keeps 94% of F16's MMLU. The merge was at most 0.002 from mlx-lm's; all five texts tokenized the same; the Q8_0 bytes matched. The merge and the F16 file took 20 seconds; quantizing and testing the three files, 2.5 minutes. Peak 9.9 GB.

Four things to read in it:

- **Q8_0 is free here.** Half the size, faster, and nothing measurable lost. This is why Q8_0 is the safe default when it fits.
- **Q4_K_M costs a little general knowledge, not the task.** A third of the size and almost twice as fast as F16, still always in the format, chrF no worse. But MMLU dropped 3.5 points, and the interval leaves out 0: a real, small loss. Whether it matters depends on what the model is for: check the thing you care about, as M11 taught.
- **Bits per weight is more than the format's name.** Q8_0 is 8.5 bits per weight by design (a scale per 32 weights), and the file's 8.53 includes the vocabulary. Q4_K_M's 5.11 is above 4.5 because the M (medium) mix keeps some tensors at 6 bits (Q6_K), where 4 bits would cost the most: the embedding, and half the layers' `attn_v` and `ffn_down`.
- **The GGUF files are the MLX model.** F16 and MLX differ by less than their intervals: the merge, the names, the vocabulary and the settings carried everything over. The small differences come from float16 vs bfloat16 arithmetic, and from reading the answer letter a little differently: from llama-server's 40 likeliest tokens, as `A` or ` A`, where MLX reads ` A` only, as M11 does.

Speeds are from this Mac with other apps open, one request at a time; yours will differ.

## Merged or separate, and where the file goes next

A merged file runs anywhere with no adapter support and costs nothing extra per token. Separate adapters let one base model serve many tasks, and let you switch an adapter off; `llama.cpp` can also load LoRA adapters as GGUF files at run time (`--lora`). For one product, merging is simpler.

Shown, not run (M15 serves the model):
```bash
llama-cli -m outputs/m14/rewrite-q4_k_m.gguf -sys "$(uv run python -c 'import sys; sys.path.insert(0, "modules/m10_sft"); import reply_format; print(reply_format.SYSTEM)')"
ollama create rewrite -f Modelfile        # a Modelfile whose first line is: FROM ./rewrite-q4_k_m.gguf
hf upload <you>/rewrite-assistant outputs/m14/rewrite-q4_k_m.gguf outputs/m14/MODEL_CARD.md
```
The usual way to make a GGUF file from a Hugging Face model is llama.cpp's own `convert_hf_to_gguf.py`; it does what your exercises do, for hundreds of model types.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **merge (fuse)** | Adding an adapter's change, scale · (A @ B), into the weight it sits on, once. | 1 |
| **merged vs separate adapters** | One set of weights, or a base model plus adapter files loaded on top. | 1 |
| **GGUF** | llama.cpp's file format: settings, vocabulary and tensors in one file. | 2 |
| **tensor** | An array of numbers with a name, like `blk.3.attn_q.weight`. | 2 |
| **llama.cpp** | A C++ program that runs language models on CPUs and GPUs, from GGUF files. | 0 |
| **tied embeddings** | The output layer reuses the token embedding's numbers instead of having its own. | 1 |
| **control token** | A special token, like `<|im_end|>`, that ordinary text can't produce and the program acts on. | 4 |
| **BPE merges** | The tokenizer's rules for joining pieces of text into tokens, in order. | 4 |
| **quantization** | Storing weights with fewer bits, plus a scale to get them back approximately. | 5 |
| **Q8_0** | 8-bit quantization: blocks of 32 weights, one float16 scale each. | 5 |
| **K-quants (Q4_K_M)** | llama.cpp's smarter formats: blocks within blocks, and more bits where they matter most. | 6 |
| **bits per weight** | A file's size in bits divided by the number of weights. | 6 |
| **model card** | A short document with a model: what it is, how it was made and tested, its limits and licence. | 8 |
| **Apache-2.0** | A permissive licence: use, change and share, also commercially, keeping the notices and stating changes. | 8 |
| **SLERP, TIES** | Ways of blending two fine-tuned models' changes into one. | 9 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `(A @ B).T` | A matrix product, turned around. | Exercise 1. |
| `re.fullmatch(pattern, s).group(1)` | The first bracketed part of a match, or no match at all. | Exercise 2. |
| `{new: config[old] for ...}`, `dict.get(key, default)` | Build a dict; look up with a fallback. | Exercises 3 and 4. |
| `" ".join(["a", "b"])` | `"a b"`. | Exercise 4. |
| `x.reshape(-1, 32)` | Rows of 32, as many as there are. | Exercise 5. |
| `np.sign(v) * np.floor(np.abs(v) + 0.5)` | Round, halves away from zero. | Exercise 5. |
| `a.astype(np.float16).view(np.uint8)` | The bytes of a float16, as numbers. | Exercise 5. |
| `arr.tobytes()`, `np.frombuffer(b, np.uint8)` | Array to bytes and back. | Exercise 5. |

## Stretch

- Blend your M10 model and your M12 model with lesson section 9's `slerp` at t = 0.5, export it with `export.py`'s steps, and compare its chrF and MMLU with both.
- Try `llama-quantize` with `Q4_0`, `Q5_K_M` and `Q6_K` (`llama-quantize outputs/m14/rewrite-f16.gguf out.gguf Q5_K_M`) and test each with `llama-perplexity` or `llama-server`. Where does the MMLU loss start?
- Read llama.cpp's `convert_hf_to_gguf.py` for Qwen2 and find each of your six exercises in it.

## Stuck?

- `make hint M=14 EX=5` gives a nudge for exercise 5 (`EX=q2` for question 2).
- `make solution M=14 EX=5` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=14`, which also puts the lesson notebook back to unrun.
