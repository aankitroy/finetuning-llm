# M9 · Data: the part that actually matters

**Builds on M5 to M8.** Since M5 you've trained on 500 clean, hand-written jargon → plain English pairs. Real data never arrives like that. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** build training data that works, and measure what it does to a model. You get a messy **raw dump** of 937 lines built around your 400 training pairs: duplicates, near duplicates, test sentences that leaked in, broken lines, HTML, bad lengths, and text you may not train on. You write the pipeline that cleans it, have your 7B model from M8 write new pairs (**synthetic data**), filter those with the same code, and train M7's 1.5B model on the result.

**Time:** about 4 hours.

**Download:** none. The lesson uses the 0.5B model from M5, `generate.py` uses your 4-bit 7B from M8, and `train.py` the 1.5B from M7. The checkpoint's exercise tests use a few sentences.

**Memory:** `generate.py` peaked at about 13 GB and `train.py` at about 9.5 GB on the reference Mac. The lesson peaks at about 6 GB (about 9 GB when your M8 model is there for one live demo). Close the lesson notebook (or restart its kernel) before you run the scripts.

**Mac only for the runs:** MLX runs only on Apple-silicon Macs. The exercises, `build.py` and `validate.py` run anywhere.

**Builds on your code:** `build.py` formats each example with your M7 `to_chat_record`; `train.py` uses your M5 `build_example` and `collate` and your M7 exercises, as M7's did. `generate.py` needs the 4-bit model your M8 `prepare.py` made. Finish M8 first.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M9's first step: a 4-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m09_data/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | Data matters most | what a model learns from, and what goes wrong |
   | 1 | Loading a messy dump | JSON lines, and every way a line breaks |
   | 2 | Cleaning text | Unicode, HTML and spacing |
   | 3 | Exact duplicates | why they hurt, and a normalised key |
   | 4 | Near duplicates with MinHash | shingles, Jaccard, signatures, a threshold |
   | 5 | Contamination | test answers in the training data, and the score that lies |
   | 6 | Licences and dataset cards | what you may train on, and writing it down |
   | 7 | Synthetic data | a bigger model writes pairs; what goes wrong with them |
   | 8 | How much is enough? | 100, 200 and 400 examples, measured |
   | 9 | The funnel and the retrain | every step's count, and M7 vs M9 |
   | 10 | Your task | the exercises and the runs |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `clean_text(text)` | Unicode, HTML and spacing, undone | 2 |
   | 2 | `parse_line(line, allowed_licenses)` | reading a messy line without crashing; licences | 1, 6 |
   | 3 | `minhash_signature(text, num_hashes, n)` | a fingerprint for near duplicates | 4 |
   | 4 | `estimated_jaccard(sig_a, sig_b)` | how alike two texts are, from fingerprints | 4 |
   | 5 | `dedupe(rows, threshold)` | exact and near duplicates out | 3, 4 |
   | 6 | `drop_leaks(rows, held_out, threshold)` | no test answers in training | 5 |
   | 7 | `passes_filters(row, buzzwords)` | lengths and quality rules | 2, 7 |

   Check your progress any time with `make check M=09`. The exercise tests run in seconds, and one of them runs all seven on the real dump: a correct pipeline keeps exactly your 400 original pairs.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on fixed test sets, exact vs near duplicates, MinHash, contamination, licences and synthetic data. Predict first, then check yourself in the notebook.

4. **Write synthetic pairs:**
   ```bash
   uv run python modules/m09_data/generate.py
   ```
   Your 4-bit 7B model reads 8 of M5's training pairs (never val or test) and writes 5 new ones on a random topic, 120 times: about 600 lines in about 70 seconds. They go to `outputs/m09/synthetic_raw.jsonl`. Open it and read a few.

5. **Build the dataset:**
   ```bash
   uv run python modules/m09_data/build.py
   ```
   Runs your exercises in order (parse, filter, dedupe, drop leaks) on the dump and the synthetic pairs together, keeps at most one synthetic pair per real one, and writes `outputs/m09/train.jsonl`, `val.jsonl` and `test.jsonl` (val and test are M5's, unchanged), a dataset card (`README.md`) and `build.json`. Then it runs [`validate.py`](validate.py), the course's dataset validator, on the result. The reference run:

   | step | real | synthetic |
   |---|---|---|
   | lines | 937 | 600 |
   | parse_line | 800 | 585 |
   | passes_filters | 710 | 578 |
   | dedupe | 460 | 578 |
   | drop_leaks | 400 | 578 |
   | mix (at most 1:1) | 400 | 400 |

6. **Train on your data:**
   ```bash
   uv run python modules/m09_data/train.py
   ```
   Trains Qwen2.5-1.5B-Instruct exactly as M7 did (rank 8, alpha 16, learning rate 2e-4, 100 steps) on your 800 pairs instead of M5's 400, and prints your M7 run next to it. About a minute.

7. **Pass the checkpoint:** run `make check M=09`. M9 turns green when every exercise passes, your answers are right, and, with your current code:
   - `generate.py` wrote at least **100** usable pairs with your 7B model
   - `build.py` kept exactly the **400** real pairs a correct pipeline keeps, and at least **100** synthetic ones
   - `validate.py` finds no problems: schema, duplicates, leakage between splits, lengths
   - `train.py` trained on that dataset for **100** steps, peaked under **18 GB**, and its held-out loss stayed under **0.90** (M7 reached 0.693 on M5's pairs alone; it doesn't have to beat that)

## What the reference runs measured

The 1.5B model, trained as in M7 (100 steps), on different data. Held-out loss on M5's val set and chrF on its test set, the same exam as M5 to M8:

| trained on | held-out loss after | test chrF after |
|---|---|---|
| M5's 400 pairs (M7's run) | 0.693 | 62.4 |
| 400 pairs + 400 synthetic (M9's default) | 0.766 | 58.9 |
| 400 pairs + 1,121 synthetic (a 240-prompt run) | 0.820 | 57.3 |
| those 1,121 synthetic only | 1.001 | 53.6 |

The synthetic pairs made it **worse**, in every mix. They're good rewrites, but in the 7B's own words, and the val and test pairs were written by people in one house style: the model learns the wrong style. Training on all 1,521 for two full epochs (382 steps) still only reached 0.758. More data helps only when it's like the data you're tested on. That's the result to take away, and the checkpoint doesn't ask you to beat M7.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **raw dump** | Data as it arrives: exported, scraped or merged, before anyone has cleaned it. | 0 |
| **JSON lines** (JSONL) | A file with one JSON object per line. | 1 |
| **licence** | What the owner of a text allows you to do with it. | 6 |
| **normalise** | Rewrite text in one standard form, so the same sentence always looks the same. | 2 |
| **exact duplicate** | The same example twice, once normalised. | 3 |
| **near duplicate** | The same example with a small change: a word, a mark, the ending. | 4 |
| **shingle** | One overlapping piece of a text, n characters long. | 4 |
| **Jaccard similarity** | Shared shingles divided by all the different shingles of two texts: 0 to 1. | 4 |
| **MinHash** | A short signature per text whose agreement estimates the Jaccard similarity. | 4 |
| **contamination** | Test examples (or near copies) inside the training data. | 5 |
| **dataset card** | A short document saying what's in a dataset, where it came from and how it was made. | 6 |
| **synthetic data** | Training examples written by a model instead of people. | 7 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `json.loads(line)` | Turns one line of JSON text into Python values. | Reading the dump. |
| `isinstance(x, dict)` | Is x a dictionary? | A line can be valid JSON but not a row. |
| `unicodedata.normalize("NFKC", s)` | Odd characters (non-breaking spaces, ligatures) to plain ones. | Cleaning text. |
| `re.sub(r"<[^>]+>", " ", s)` | Replaces every HTML tag with a space. | Cleaning text. |
| `html.unescape(s)` | `&amp;` back to `&`. | Cleaning text. |
| `" ".join(s.split())` | Collapses every run of whitespace to one space. | Cleaning text. |
| `{s[i:i+5] for i in range(...)}` | A set of overlapping 5-character pieces. | Shingles. |
| `a ^ b` | XOR: mixes two whole numbers bit by bit. | MinHash masks. |
| `x[:, None]` | Adds an axis, so a column meets a row in one table. | Every shingle against every mask. |
| `np.mean(a == b)` | The share of positions where two arrays agree. | Estimated Jaccard. |

## Stretch

- `build.py --no-synthetic`, then `train.py`: the cleaned dump alone. Is it M7's number again?
- `build.py --synthetic-per-real 0.25` (or 2): less or more synthetic data. Where does the held-out loss go? (Below 0.25 keeps under 100, which the checkpoint won't pass.)
- `generate.py --seed 1` writes a different set. Change the prompt in `generate.py` to ask for the house style more firmly: can you close the gap?
- Lower `DEDUP_THRESHOLD` in `build.py` to 0.3: what does it start throwing away? (Put it back to 0.6 and rebuild before `make check`.)

## Stuck?

- `make hint M=09 EX=3` gives a nudge for exercise 3 (`EX=q2` for question 2).
- `make solution M=09 EX=3` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=09`, which also puts the lesson notebook back to unrun.
