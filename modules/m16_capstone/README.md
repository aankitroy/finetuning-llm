# M16 · Capstone: a domain specialist end to end

**Builds on M5 to M15.** Every module so far built one model, the rewrite assistant, one step at a time. The capstone is where you take a task you haven't seen from data to a served model, on your own code, and find out honestly whether it got better. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** turn messy expense notes into one JSON record each, the kind an expense system could read:

```
"pls add Uber 23.50 bucks for ride to the airport, 3rd march 2026, amex"
   → {"vendor": "Uber", "date": "2026-03-03", "amount": 23.5, "currency": "USD",
      "category": "travel", "paid_with": "card"}
```

You write the parts that belong to the task (the reply to train on, reading a reply, checking a record, scoring each field and each slice, the leakage check), and one command, `capstone.py`, runs the whole loop with them and with your code from M7, M10, M11, M14 and M15. Then you write it up.

**Time:** about 6 hours, with the write-up.

**Download:** none. Qwen2.5-1.5B-Instruct is already on your Mac (M7), and llama.cpp too (M14).

**Memory:** `capstone.py` peaked at about 11 GB in the reference run (one step at a time, each in its own process). The lesson peaks at about 5 GB. Close the lesson notebook (or restart its kernel) before you run `capstone.py`.

**Mac only for the runs:** MLX runs only on Apple-silicon Macs. The exercises run anywhere.

**Builds on your code:** training uses your M7 `mlx_lora_config` and `load_mlx_adapter` and your M10 `assistant_mask` and `pack`; scoring your M11 `bootstrap_ci` and `paired_difference`; export your M14 exercises; serving your M15 `chat_request` and `with_retries`. `capstone.py` says which one to finish if any isn't written.

## The idea in one picture

```
data/expenses/ ──your check_record, leakage──▶ dataset_card.md
      │
      ├─ dated.jsonl (every note dated)  ──LoRA──▶ run1 ─┐
      └─ mixed.jsonl (1 in 5 undated)    ──LoRA──▶ run2 ─┼─▶ 200 test notes ──your parse_record,
                       the base model, untrained ────────┘   field_matches, by_slice──▶ report.md

  run2 ──your M14 code──▶ Q4_K_M and Q8_0 files ──llama-server, schema forced──▶ the smaller
                                                    one that gives the same records as MLX
```

## The deliverables

| What | Where (in `outputs/m16/expenses/`) | Made by |
|---|---|---|
| dataset card | `dataset_card.md` | `capstone.py` |
| training config | `run1/config.json`, `run2/config.json` | `capstone.py` |
| eval report against the base model | `report.md` (and `run.json`) | `capstone.py` |
| exported model | `expenses-q8_0.gguf` or `expenses-q4_k_m.gguf` (`export.file` in `run.json`) | `capstone.py`, with your M14 code |
| write-up | `writeup.md` | you |

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M16's first step: a 5-minute narrated animation of the whole capstone, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m16_capstone/lesson.ipynb
   ```
   Run the cells top to bottom. It never trains: where it needs training results it reads your run, or the course's reference run if you haven't made one.

2. **Write the exercises** in `modules/m16_capstone/exercises.py`. Each says in plain words what it is and has numbered steps. Check as you go:
   ```bash
   make check M=16
   ```

3. **Answer the questions** in `modules/m16_capstone/answers.toml`.

4. **Run the capstone:**
   ```bash
   uv run python modules/m16_capstone/capstone.py
   ```
   It takes about 11 minutes the first time; a second run reuses every step whose inputs didn't change (serving runs again, a few minutes). It writes everything to `outputs/m16/expenses/`, prints the report, and copies `writeup_template.md` to `writeup.md`.

5. **Read `report.md`.** Look at the by-slice table and at a few wrong replies (`misses` in `run.json`).

6. **Write `outputs/m16/expenses/writeup.md`**: what you built, the data, what worked, what didn't, what you'd do next. In your own words, at least **30 words** a section, with numbers from the report and the card.

7. **Check:**
   ```bash
   make check M=16
   ```
   It passes when:
   - your exercises pass their tests and your answers are right
   - the data check passed and no test note is in a training file
   - run 2 beats the base model on exact match, with the interval above zero
   - the report has the by-slice table
   - the served file gives the same record as MLX for at least **90%** of the test notes, and **100%** valid records with the schema forced
   - the deliverables are there and `writeup.md` is written (at least **30 words** a section, no "replace this" left)
   - the run is yours (your code, not `--tiny`) and current (nothing it used has changed since)

## What the reference run measured

On the reference Mac (M-series, 36 GB), with the reference solutions: 11 minutes, peak 10.8 GB.

Every model on the 200 test notes (exact match with its 95% interval, then each field):

| model | exact match | vendor | date | amount | currency | category | paid_with |
|---|---|---|---|---|---|---|---|
| base | 24% (19 to 31) | 94% | 56% | 100% | 94% | 64% | 82% |
| run1 | 44% (38 to 51) | 97% | 49% | 100% | 98% | 94% | 100% |
| run2 | 90% (86 to 94) | 96% | 99% | 100% | 98% | 97% | 100% |

Run 1 vs the base model: +19.5 points (+13.0 to +26.0). Run 2 vs the base model: +66.0 points (+59.0 to +73.0). Run 2 vs run 1: +46.5 points (+39.5 to +53.5).

By slice (`dated`: the 100 test notes with a date; `undated`: the 100 without):

| model | exact, dated | exact, undated | date right, dated | date right, undated |
|---|---|---|---|---|
| base | 44% | 5% | 99% | 14% |
| run1 | 88% | 0% | 98% | 0% |
| run2 | 93% | 88% | 98% | 100% |

Run 1 is far better than the base model overall and gets 0% of the undated notes right: every note it trained on had a date, so it always writes one. (The base model gets 5%: it rarely writes `null` either.) Run 2 changes only the data, about one note in five undated, and gets 88%.

Each file served (run 2), plain and with the schema forced:

| file | size | same record as MLX | exact, plain | valid, forced | exact, forced |
|---|---|---|---|---|---|
| expenses-q4_k_m.gguf | 0.99 GB | 84% | 84% | 100% | 84% |
| expenses-q8_0.gguf | 1.65 GB | 98% | 90% | 100% | 90% |

Q4_K_M rounds the weights enough to undo some of what the fine-tune changed, so it gives a different record for more notes than the 10% the checkpoint allows; `capstone.py` ships `expenses-q8_0.gguf`, the smallest file that passes. 920 ms per note, 4 at a time.

Your numbers will differ a little; the pattern should not.

## The data

`data/expenses/` was made by `make_data.py` (seeded, so it always makes the same bytes; you never need to run it). The notes are made up from templates: real brand names, made-up purchases, amounts, dates and wording, no real people or receipts. Each vendor has two usual purchases (Delta: flights), as real expense notes do. `dataset_card.md` (made by `capstone.py`) describes the files.

| file | notes | used for |
|---|---|---|
| `dated.jsonl` | 900 | run 1's training notes, every one with a date (as if exported from a system that required one) |
| `mixed.jsonl` | 900 | run 2's training notes: the same vendors, about one in five without a date |
| `valid.jsonl` | 50 | held out, for checks while you work |
| `test.jsonl` | 200 | the test set: 100 `dated`, 100 `undated`; a quarter of each from 24 vendors in no training file |

## The four tracks

COURSE.md offers four capstone tracks. The guided task above is track 2, and it's the one `make check M=16` grades. The others make good second projects with the same `capstone.py` (see "Your own task"); here's what each needs.

| Track | The data | How to score it | Beyond SFT |
|---|---|---|---|
| **Support bot**: answers in a company's voice from its docs | Real questions and good answers, written from the docs (a few hundred); a test set of questions the docs answer | Your M11 LLM judge against a reference answer, or key facts that must appear | DPO (M12) on pairs of a better and a worse answer, to set the voice |
| **Structured extractor**: reliable JSON from messy text | Text and the record it should give; the guided task | `json_fields` with a `schema.json`, as above | Rarely needed: constrained decoding fixes the shape |
| **Code helper**: good at one library or language | Problems with unit tests (a few hundred) | Run the tests on the model's code: 1 if they pass | GRPO (M13) with the test result as the reward; about 15 GB, so one model at a time |
| **Personal writing style**: writes like you | Your own writing, cut into prompt and reply pairs; curation is most of the work (M9) | Hard to score by code: your M11 judge comparing two replies, or your own blind ranking | DPO on pairs you rank yourself |

## Your own task

`capstone.py --task path/to/folder` runs everything above on any task folder. A folder holds:

- `task.toml`: `name`, `base` (a Hugging Face model id; Qwen2.5-1.5B-Instruct fits the memory), `system` (the system prompt), `valid` and `test` (file names), `scorer`, optional `slice_key`, `entity`, `ship`, and `[train]` with one line per run (`run1 = "train.jsonl"`). See `data/expenses/task.toml`.
- the data files: one JSON object per line, `{"text": ..., "gold": ...}`, and in the test file the field `slice_key` names, if you want the by-slice table.
- the scorer: `scorer = "json_fields"` with a `schema.json` (as the guided task), or `scorer = "score.py:score"`, a Python file in the folder with `def score(reply, gold)` returning 0 to 1. `tests/data/m16_byo/` is the smallest working example.

It writes to `outputs/m16/<name>/`, never over the guided run. Your own task isn't graded by `make check`: `capstone.py` prints the same rules as a self-check, with `n/a` for the ones that don't apply (no schema, no slices). Keep a test set the model never trains on, and slices for the cases your data might miss.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **capstone** | The last project of a course: everything done again, on a task of your own choosing. | 0 |
| **task folder** | What `capstone.py` runs: a `task.toml`, the data, and a schema or a scoring function. | 0 |
| **schema** | What every right answer must look like: the fields, their types, the allowed values, which may be null. | 1 |
| **dataset card** | A short description of a dataset: where it came from, how big, what's in it, its limits. | 1 |
| **data leakage** | Test data that found its way into training, so the score partly measures memory. | 2 |
| **held-out** | Kept out of training, so it can test the model honestly. | 2 |
| **slice** | A part of the test set scored on its own, like notes whose vendors the model never saw. | 2 |
| **canonical target** | The one fixed way of writing each answer that training uses. | 4 |
| **exact match** | Every field of the record right. | 3 |
| **per-field accuracy** | The share of notes with one field right. | 3 |
| **memorisation** | Learning the training examples themselves instead of the rule behind them. | 6 |
| **constrained decoding** | Letting the model choose only tokens that keep the reply in a fixed shape. | 7 |
| **grammar** | The rules constrained decoding follows; `llama-server` builds one from a JSON Schema. | 7 |
| **write-up** | Your own account of what you built, what worked, what didn't and what's next. | 9 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `json.dumps(d, ensure_ascii=False)` | A dict as JSON text, keeping letters like é. | Exercise 1. |
| `text.removesuffix("```")` | Drop an ending if it's there. | Exercise 2. |
| `isinstance(v, bool)` | True for True and False; check it before `int`, since a bool is an int in Python. | Exercises 3 and 4. |
| `date.fromisoformat(s)` | Read a `YYYY-MM-DD` date; raises `ValueError` if there's no such day. | Exercise 3. |
| `groups.setdefault(k, []).append(x)` | Add to the list for `k`, making it the first time. | Exercise 5. |
| `len(a & b) / len(b)` | The share of `b` that's also in `a` (sets). | Exercise 6. |

## Stretch

- Ship run 1 instead (`--ship run1`) and compare the served numbers.
- Add a third run to `task.toml` with only 300 of the mixed notes. How many undated notes does the fix need?
- Slice the test set by vendor instead: notes whose vendor is in a training file, and notes whose vendor isn't (`gold.vendor` against `dated.jsonl`). Does either run memorise vendors?
- Take one of the other tracks through `--task` with a folder of your own.

## Stuck?

- `make hint M=16 EX=1` gives a nudge for exercise 1 (and `EX=q1` for a question); it's logged on your dashboard.
- `capstone.py` stops with a plain message when an earlier module's exercise isn't written, or llama.cpp isn't installed (`brew install llama.cpp`, as in M14).
- A run stopped by macOS (out of memory): close the lesson notebook and other big apps, then run it again. Finished steps are reused.
