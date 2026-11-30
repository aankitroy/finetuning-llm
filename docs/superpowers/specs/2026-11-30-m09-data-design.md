# M9 · Data: the part that actually matters — design

Approach chosen in chat on 2026-11-30: option A, "your own task, made bigger" ("do as
recommended"): the learner cleans a messy raw dump built around the course's jargon → plain pairs,
adds synthetic pairs written by their M8 4-bit 7B model and filtered by their code, and retrains
M7's 1.5B LoRA on the result (the larger model teaches the smaller one; chosen in chat on
2026-11-30 after the builder check: "1.5B learns").

## Why
COURSE.md M9: "learn to build training data that works". You build a pipeline for loading,
cleaning, deduplication (exact and MinHash), length filtering, formatting to chat JSONL and
train/val/test splits, and generate synthetic data with a larger local model and filter it.
Concepts: quality over quantity, data contamination, diversity, licensing, synthetic data pitfalls,
how many examples are "enough". Checkpoint: the dataset validator passes (schema, no leakage between
splits, length distribution within bounds).

M5 to M8 all trained on the same 500 clean, hand-written pairs, so nothing has needed cleaning yet.
M9 keeps that task so its effect is measured on the same held-out set (M7's 1.5B: 0.685), and its output
is the dataset M10 (SFT) and M11 (evaluation) build on.

## Goals / non-goals / anti-goals
- Goals: same beginner-first shape as M1–M8 (narrated video first, concept-first lesson with a
  **What each line does** box after every code cell, bold terms, glossary and syntax table, numbered
  steps and "In plain words" in every exercise, Predict cells, hints, `make solution`). The learner
  writes every cleaning and filtering step themselves, sees each step's effect as a count (a funnel
  from raw rows to kept rows), and measures what data does to a model: contamination makes a score
  lie, and more data is not automatically better.
- Non-goals: downloading a public dataset; embedding-based dedup (MinHash is the method named in
  COURSE.md; embeddings get one paragraph in the lesson); multi-turn chat data (M10); an LLM judge
  (M11).
- Anti-goals: a "pipeline" that is one library call; a checkpoint that punishes the learner when
  the synthetic data honestly doesn't help (that's a valid finding, and the lesson says so); any
  change to M5's held-out val and test sets (every later module compares against them); runs that
  push the Mac into heavy swap.

## Constraints
- Mac M5 Max, 36 GB, about 20 GB usually used by other apps. No download: the synthetic step uses
  the learner's own 4-bit 7B from M8 (`outputs/m08/qwen7b-4bit/`, so M8's `prepare.py` is a
  prerequisite). The retrain reuses M7's `train.py` (mlx tool, 1.5B) and its 18 GB budget.
- Pure Python and NumPy for the pipeline (no new dependency; `datasketch` is not used, the learner
  writes MinHash).
- Off macOS: the pipeline, validator and exercise tests run everywhere; generation and training skip,
  as in M7/M8. CI uses `--tiny` paths.
- Never touch the learner's `exercises.py`, `answers.toml`, `lesson.ipynb`, `.progress`, `outputs`;
  real runs use `FTCOURSE_OUTPUTS` pointing at a temp folder.
- Licence: the raw dump and everything generated is CC BY 4.0 like the rest of the content.

## Approaches
1. **Your own task, made bigger (chosen).** A course-built messy dump around the 500 pairs, plus
   synthetic pairs from the learner's 7B; same task and held-out set, so the effect of data is
   measured, and M10 builds on it.
2. A real public dataset (e.g. Dolly-15k): more authentic mess, but a download, and it leaves the
   task the course has measured since M5.
3. The learner's own field: most personal, but can't be graded the same way for everyone, and it is
   what the capstone (M16) is for.

## Design
- **Held-out sets stay fixed.** M5's `val.jsonl` (50) and `test.jsonl` (50) are the val and test
  splits, unchanged. The learner builds the train split. The lesson explains why a fixed held-out
  set matters (comparability across M5 → M11) and how a random split is made and why it is seeded.
- **The raw dump** (`modules/m09_data/data/raw.jsonl`, about 2,000 lines, committed, with the
  script that built it committed next to it so it is reproducible and auditable). Built from M5's
  400 train pairs plus deliberate problems, each a known, counted kind:
  - exact duplicates, and near duplicates (changed case, punctuation, whitespace, a word or two)
  - copies and near copies of val and test sentences (leakage)
  - lines that aren't valid JSON, rows with a missing or empty field, inconsistent key names
    (`jargon`/`input`/`text`, `plain`/`output`/`rewrite`)
  - HTML scraps and entities (`<p>`, `&amp;`), odd Unicode (non-breaking spaces, smart quotes),
    stray whitespace
  - rows too long or too short, and "rewrites" longer than or identical to the original
  - rows whose `license` field is not one the course may train on (e.g. "all rights reserved",
    "unknown"): the licensing lesson made concrete
  Each row carries `source` and `license` fields. The builder records the true count of each kind,
  so tests and the lesson know exactly what a correct pipeline keeps.
- **Exercises (`exercises.py`)**, one function each:
  1. `clean_text(text) -> str`: Unicode NFKC, HTML tags removed and entities unescaped, whitespace
     collapsed and stripped.
  2. `parse_line(line, allowed_licenses) -> dict | None`: one raw line to `{"jargon", "plain",
     "source"}` with cleaned text, or `None` for bad JSON, missing/empty fields, or a licence not
     allowed. Maps the known key aliases.
  3. `minhash_signature(text, num_hashes=128, n=5) -> list[int]`: lowercased character n-gram
     shingles, hashed with `num_hashes` seeded hash functions (course gives a stable hash helper),
     the minimum per function.
  4. `estimated_jaccard(sig_a, sig_b) -> float`: the share of positions that agree.
  5. `dedupe(rows, threshold) -> list[dict]`: exact duplicates (on a normalised key) then near
     duplicates (estimated Jaccard of the jargon side ≥ threshold), keeping the first.
  6. `drop_leaks(rows, held_out, threshold) -> list[dict]`: removes any row whose jargon or plain
     side is a near match for any held-out row's.
  7. `passes_filters(row, buzzwords) -> bool`: length bounds (words), the plain side shorter than the
     jargon side and different from it, and no buzzword left in the plain side (M5's
     `buzzwords.txt`).
  Formatting to chat JSONL reuses the learner's M7 `to_chat_record` (their code all the way down,
  as M8 did).
- **Runs:**
  - `generate.py`: the learner's 4-bit 7B writes new jargon → plain pairs from varied few-shot
    prompts (topics × registers, seeded), batched where mlx-lm allows. Writes
    `outputs/m09/synthetic_raw.jsonl` with `source: "synthetic"`, `license: "CC-BY-4.0"`. Target
    about 10 minutes or less; how many candidates follows from that. `--tiny` for CI.
  - `build.py`: raw dump + synthetic candidates → the learner's exercises in order (parse, filters,
    dedupe across both sources, drop leaks against val+test) → chat records → `outputs/m09/
    {train,val,test}.jsonl`, a dataset card (`outputs/m09/README.md`: sources, licences, counts,
    lengths, how it was built) and `outputs/m09/build.json` (the funnel: count after each step, per
    source; examples; own-code sha256). Seconds.
  - `validate.py` (course-owned, not an exercise): schema (system/user/assistant chat records), no
    duplicates within train, no leakage between splits (exact and MinHash, the course's own
    implementation), length distribution within bounds. Prints a plain report; exit code for the
    checkpoint. M10 will run it on its input too, so the schema accepts multi-turn chats: an
    optional system turn, then user/assistant turns alternating, ending with the assistant (M9's
    own records are single-turn).
  - `train.py`: M7's mlx LoRA run on Qwen2.5-1.5B-Instruct with the M9 train split instead of
    M5's, same settings and a fixed 100 steps (M7's count), so the comparison changes only the data;
    held-out loss on the fixed val set and chrF on the fixed test set (M7's convention). Writes
    `outputs/m09/run.json`, and prints the learner's M7 mlx run next to it.
- **Checkpoint:** exercise tests (tiny strings and rows, plus the raw dump's known counts);
  six understanding questions (contamination, why exact dedup misses near duplicates, what a MinHash
  agreement estimates, why the held-out set is fixed, licences, a synthetic-data pitfall); the runs:
  full size, own code (sha256), `build.json` from the current code, `validate.py` passes on the
  learner's output, at least a minimum number of synthetic rows kept, the train run on the M9 split
  finished under the 18 GB budget with held-out loss within a margin of M7's 0.685 (set after
  measuring; it must not require beating M7).
  Dashboard metric `examples` (already in `module.toml`), plus `heldout_after`.
- **Lesson sections:** 0 why data matters most (garbage in); 1 loading messy data (the funnel
  starts); 2 cleaning text; 3 exact duplicates; 4 near duplicates with MinHash (shingles, Jaccard,
  why the minimum estimates it, threshold sweep on the dump); 5 contamination: train a small model
  (0.5B or 1.5B, fast) on the dump with leaks vs without and watch the test score lie; 6 licences
  and dataset cards; 7 synthetic data: generate a few pairs live, pitfalls (sameness: share of
  repeated openings, buzzwords left in, copying the few-shot examples), filtering; 8 how much is
  enough (a short curve: 100/200/400 examples on the small model); 9 the funnel and the retrain
  table (M7 vs M9 on the 1.5B); 10 your task. Keep the lesson under about 16 GB and a few minutes per section.
- **Video:** narrated, Kokoro `af_heart`, step 1, same player, about 4 minutes.
- **Stretch:** a stricter or looser dedup threshold and its effect; train on synthetic only;
  random split instead of the fixed one, and what it does to comparability.

## Calls made after the builder check (author's, open to the user's correction)
- **Retrain model:** the 7B writes, the 1.5B learns (the user's choice). The same 7B writing and
  learning would mostly teach it its own wording.
- **Fixed steps:** the retrain uses M7's 100 steps whatever the train split's size, so M7 vs M9
  changes only the data and the time stays about the same. "More data" is the lesson's separate
  100/200/400 curve.
- **Validator schema** accepts multi-turn chats so M10 can reuse it unchanged.
- **Held-out loss** is on the val set, chrF on the test set, as in M5–M8.
- **Generator:** the untuned 4-bit 7B (M8's `prepare.py` output), not the M8-tuned one, which would
  echo the 400 training pairs.

## Left to the builder
The raw dump's exact mix and counts; dedup and leak thresholds (from a sweep on the dump); length
bounds; how many synthetic candidates fit in the time target and the minimum kept; the checkpoint
margin against M8 (from real runs); lesson numbers and wording; video scenes; exact question
wording.
