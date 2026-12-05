# M16 · Capstone: a domain specialist end to end — design

Status: approved approach ("go with the best recommended", 2026-12-05). Approaches, track and
every choice below are Claude's calls, made on the user's behalf (they delegate technical and
pedagogy calls; see memory `claude-decides-ml-calls`).

## Why

M9 to M15 built one project, the jargon → plain English rewrite assistant, and every script was
written for that task. The capstone is where the learner shows they can do it **without the
rails**: take a new task from data to a served model, find out honestly whether it got better,
find where it didn't, fix it, and ship it. COURSE.md promises: pick a track (support bot,
structured extractor, code helper, writing style, or your own) and hand in a dataset card, a
training config, an eval report against the base model, an exported GGUF and a short write-up.

## Goals / non-goals / anti-goals

Goals
- A **guided track** every learner can finish on the reference Mac: track 2, the structured
  extractor — messy expense notes → one JSON record. Code can check every answer, so the
  grade is honest.
- The learner runs the **whole loop** once more, on a task they haven't seen: data checks and a
  dataset card → train → score against the base model → read the report by slice → fix the data
  → retrain → export → serve, with JSON forced by the server.
- **One pipeline** (`capstone.py`) driven by a small task folder, so a learner with their own
  task (any track whose answers code can score) swaps in data and a scorer.
- The deliverables COURSE.md lists, all written to `outputs/m16/`, and a `make check M=16`
  that grades them the same way for every track.

Non-goals
- Scaffolding tracks 1, 3 and 4 as guided tracks. They are described in the README as
  bring-your-own, with what each needs (data source, scorer).
- DPO or GRPO in the guided track. One SFT LoRA run (twice) is enough to show the loop; the
  README says when a track would add M12 or M13 and how.
- A new training loop, a new exporter, a new server. Everything is reused from M7/M10/M11/M14/M15.

Anti-goals (failure even if it "works")
- A capstone graded by "the files exist". The checkpoint must confirm the model got better,
  with an interval, on held-out data.
- A headline number that hides a regression: the spike showed one (below), and the module is
  built to find it.
- Doing the learner's thinking for them in the write-up: the course checks it is filled in, not
  what it says.

## Constraints

- Mac with 36 GB, other apps using ~20 GB: script peak ≤ 16 GB, lesson ≤ 12 GB. Heavy steps run
  one at a time, each in its own process (M12–M15 pattern).
- Runs use the learner's own code from earlier modules, like every module since M5.
- Course conventions: `starter/` + `solutions/` + root `exercises.py`, `answers.toml` with hashed
  answers, `hints.toml`, `module.toml`, README with glossary, `lesson.ipynb` (= starter), narrated
  `video/`, CHANGELOG + COURSE.md lines, `FTCOURSE_OUTPUTS` and `FTCOURSE_SOLUTIONS` honoured,
  `--tiny` mode for the solutions test.
- No downloads beyond what earlier modules fetched: Qwen2.5-1.5B-Instruct is on disk (M7);
  llama.cpp from M14.

## Approaches

1. **Guided extractor + bring-your-own pipeline (chosen).** Ready data and task-specific
   exercises for one track; the same `capstone.py` runs any task folder; one grading rule.
   Everyone can finish; the bring-your-own path is real but optional.
2. **Open brief + checklist.** Cheapest to build, but `make check` could only see files, not
   whether the model improved: fails the first anti-goal.
3. **Four fully guided tracks.** Most choice, but four datasets, four scorers, and tracks 3 (GRPO
   unit-test reward, ~15 GB) and 1 (needs company docs) don't fit the time or the data we can
   ship. Rejected.

## Spike results (2026-12-05, throwaway code in the session scratchpad)

Seeded generator of expense notes (6 categories × 4–8 vendors, 5 currencies written ~4 ways
each, 6 date formats or none, payment method or none, chatter, lower-casing). Gold record:
`vendor, date (YYYY-MM-DD|null), amount (number), currency, category, paid_with (|null)`.

| | valid JSON | all six fields right | vendor, seen | vendor, unseen |
|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct, system prompt with the schema | 100% | 45% | 96% | 99% |
| + LoRA (900 notes, 200 steps, batch 4, lr 1e-4, 16 layers) | 100% | 91% | 100% | **89%** |

- Stock model misses: `"category": "food"`, travel for a conference ticket, wrong date formats,
  `paid_with` guessed when absent.
- Tuned model misses: an unseen vendor ("indigo") renamed to a training vendor ("Delta"): it
  memorised the vendor list. On unseen vendors it is **worse than the stock model**.
- LoRA training: 2 minutes, ~3.5 GB resident. Scoring 200 notes: ~25 s per model.
- Without the held-out split (random split) the same run scores 94% and the regression is
  invisible, which is the lesson.

## The design

### The guided track: expense notes → JSON

`data/` (committed, made by a committed seeded `make_data.py`; the learner doesn't edit it):
- `notes_narrow.jsonl` — training notes from a **narrow** vendor list (the spike's ~35 vendors).
- `notes_wide.jsonl` — the same number of training notes from a **wide** list (~200 vendors,
  with mixed capitalisation, multi-word names, names that look like words). The wide list is a
  **superset** of the narrow one, so the "seen" slice means the same thing for both runs.
- `valid.jsonl`, `test.jsonl` — held-out notes; `test` is half seen-in-narrow vendors, half
  vendors in neither training list (so neither run has seen them), marked `"slice"`.
- `schema.json` — field names, types, enums; `task.toml` (below).
Each row: `{"text": note, "gold": record, "slice": "seen"|"unseen"}`.

Run 1 trains on `narrow`, run 2 on `wide`. The report shows the regression in run 1 and the fix
in run 2. The learner chooses which run to export from the report (`--ship run2` default; the
checkpoint requires that the shipped run beats the base model).

### What the learner writes (`exercises.py`, six)

1. `target(record, keys) -> str` — the canonical reply: JSON with keys in schema order, compact
   separators, numbers as given. (Why: one spelling of the answer = no wasted learning.)
2. `parse_record(text) -> dict | None` — the reply as a dict: strips whitespace and a ```json
   fence; `None` if it isn't one JSON object.
3. `check_record(record, schema) -> list[str]` — every problem: missing/extra keys, wrong
   types (bool is not a number), value not in its enum, date not `YYYY-MM-DD` real date,
   null where not allowed. Used on the gold data (data check) and on replies.
4. `field_matches(pred, gold, schema) -> dict[str, bool]` — per field: strings compare
   case-insensitively and trimmed, numbers within 0.005, others exact; a `None` pred → all False.
5. `by_slice(rows, key) -> dict[str, float]` — mean of a 0/1 score per slice value (and "all").
6. `leakage(train, test) -> dict` — exact-text overlap, normalised-text overlap (lower-case,
   collapsed spaces), and the share of test vendors seen in training; feeds the dataset card.

They use the learner's M7 `mlx_lora_config`, M10 `assistant_mask` and `pack` (training),
M11 `bootstrap_ci` and `paired_difference` (intervals), and M14's exercises (merge, names,
settings, vocab) for the GGUF, plus M15's `chat_request`, `with_retries` (serving).

### `capstone.py` (one command, about 10 minutes)

Stages (each heavy one in a child process; results cached by a key of inputs + exercises sha):
1. **check** — every gold record passes `check_record`; `leakage` on each training set vs test;
   fails with a clear message if gold data is broken or test text leaked.
2. **card** — `outputs/m16/dataset_card.md`: sizes, field distributions (currency, category,
   nulls), slices, leakage numbers, source and licence, known limits.
3. **train run1 (narrow) and run2 (wide)** — Qwen2.5-1.5B-Instruct + LoRA, the spike's settings,
   M10's batching with the learner's `assistant_mask`/`pack`; `config.json` per run (every
   hyperparameter, data sha, seed, steps, time, peak).
4. **score** — base, run1, run2 on `test` with MLX greedy decoding: valid rate, exact rate, per
   field, by slice; M11 intervals; paired run − base and run2 − run1.
5. **export** — the shipped run merged into the Instruct weights with the learner's M14
   `merge_lora`, written with their M14 exercises, `llama-quantize` → Q4_K_M; template carried.
6. **serve** — M15's `Server` on the Q4 file: the test notes once plain and once with
   `response_format` JSON schema (llama-server grammar); valid rate (must be 100% constrained),
   exact rate, agreement with the MLX run; ms per note. Server stopped after.
7. **report** — `outputs/m16/report.md` + `run.json`: the table, slices, intervals, the
   regression sentence written from the numbers (conditional), the shipped file's path and sha.

`--tiny` uses a tiny model and fake server (M15's `FakeServer`) for the solutions test.
`--task DIR` points at another task folder (bring-your-own).

### Bring-your-own task folder

Outputs go to `outputs/m16/<task name>/` (the guided track is `outputs/m16/expenses/`), so a
BYO run never overwrites the guided one. `make check M=16` grades **the guided track only**
(that's what completes M16, the same for everyone). For a BYO task, `capstone.py` prints the
same rules as an advisory self-check: rules needing `schema.json` (valid JSON, forced schema)
apply only with a schema; the by-slice table only with `slice_key`; agreement between served
and MLX replies is "same per-reply score (within 0.05)" for any scorer. A tiny sample BYO task
(reference-string scorer) lives in the tests to keep the path working.

`task.toml`: `name`, `system` prompt, `base` model id, data paths (`train` list of runs, `valid`,
`test`), optional `slice_key`, `scorer = "json_fields"` (the guided scorer, needs `schema.json`)
or `"module:function"` of a Python file in the folder returning a 0–1 score per reply. Rows are
`{"text","gold"}` (gold a record or a reference string). The README describes tracks 1, 3 and 4
in these terms (where the data comes from, which scorer, when to add DPO/GRPO), honestly
noting which need more memory or time.

### The story must be measured, not assumed

The first build task tunes the data generator (vendor lists, templates, sizes, steps) until a
real run shows: base exact rate < 70%; run1 unseen-vendor accuracy below the base model's;
run2 unseen-vendor accuracy recovering at least half of that gap; run2 overall exact ≥ run1's
− 2 points. If that can't be reached in reasonable tuning, the content is written from the
measured numbers (report sentences are conditional on the numbers in any case). The pass rule
does not depend on the unseen metrics.

### Pass rule (`make check M=16`)

Exercises (unit tests, as every module) plus, from `run.json` (must be current: exercises sha,
data sha, GGUF sha match):
- data check passed and no exact-text leakage;
- the shipped run's exact rate beats the base model's, paired interval excluding zero;
- the report has the by-slice table (unseen slice reported);
- the GGUF served: 100% valid JSON with the schema forced, and agreement with the MLX replies
  at or above a threshold set from the measured reference run with margin (expected ~90%; Q4
  may flip a few);
- deliverables exist: `dataset_card.md`, `config.json` for the shipped run, `report.md`, the
  GGUF, and `writeup.md` filled in — the learner copies `writeup_template.md`; the check
  requires each heading present, each section ≥ 30 words, no template placeholder left;
- understanding questions (`answers.toml`, six).

### Lesson (≤ 12 GB)

Sections: 0 the task and the deliverables; 1 the data (look, `check_record`, card); 2 leakage
and why the test has unseen vendors; 3 the base model's misses (live, 20 notes); 4 the canonical
target and training (reads run1 results if present, else explains); 5 scoring by field and slice
— the regression; 6 fixing the data (narrow vs wide), run2; 7 constrained decoding (grammar
guarantees shape, not truth: a forced-valid wrong answer); 8 export + serve recap; 9 the
write-up and bring-your-own. The lesson never trains; `capstone.py` does.

### Content

README (steps, time ~6 h incl. write-up, memory, reference numbers, glossary, tracks, BYO),
`hints.toml`, `answers.toml` (6), `module.toml` (metrics: `exact_base`, `exact_shipped`,
`unseen_vendor_run1`, `unseen_vendor_run2`, `served_valid_rate`), `writeup_template.md`,
`data/reference_run.json`, video (~10 scenes, ~4–5 min), CHANGELOG, COURSE.md M16 lines.

## Builder-check answers (Claude's calls)

- BYO grading, outputs and advisory checks: see "Bring-your-own task folder".
- Wide ⊇ narrow; the story is measured first: see "The story must be measured".
- Q4 agreement threshold: the measured value with margin is the one that counts.
- llama-server 12774 accepts `response_format: {"type": "json_schema", "json_schema": {"name",
  "schema"}}` (verified: vague prompt, stock Instruct Q4: 0/20 shape-valid plain, 20/20 forced).

## Left to the builder

Exact vendor lists and note templates (must keep stock-model exact rate well below 90% and make
narrow-run1 show the unseen regression; re-measure), set sizes (≈900 train per run, 50 valid,
200 test), whether run2 needs more steps, the `response_format` payload shape llama-server
12774 accepts (verify), Q4 agreement threshold (measure, then set with margin), tiny-mode
details, exact lesson cells and video scenes.

## Changed during the build (measured)

- **The guided story.** With the course's LoRA settings (alpha 16, rank 8: scale 2) run 1 never memorised the narrow vendor list (unseen vendors 98–99% right in four configurations); the spike's regression came from mlx-lm's command-line default scale of 20. The story became **dated vs mixed** data: run 1 trains on `dated.jsonl` (every note has a date), run 2 on `mixed.jsonl` (same vendors, about one in five undated); the test slices are `dated` / `undated` (100 each), a quarter of each from vendors in no training file. Reference: undated notes exactly right 5% (base), 0% (run 1), 88% (run 2). Metrics `undated_run1` / `undated_run2` replace the unseen-vendor ones; `task.toml` gains `slice_scores`.
- **Export.** Q4_K_M gave the same record as MLX for only 84% of notes (Q8_0 98%, F16 ~95% on a sample), so `capstone.py` makes both, serves both and ships the smallest that passes the 90% agreement rule; the report shows each.
- **Dashboard.** A `writeup` step kind: done when no "replace this" placeholder is left.
