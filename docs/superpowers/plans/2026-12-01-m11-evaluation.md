# M11 · Evaluation you can trust Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Module M11: the learner builds an eval harness (contains/exact match, a regex check, MMLU by letter probability, a local LLM judge asked in both orders, bootstrap intervals, paired comparisons) and one command, `report.py`, that scores six models (three tuned ones and their starting points) the same way and writes a report with an interval on every number.

**Architecture:** Same layout as M7–M10. Exercises are pure Python over strings, numbers and lists. `report.py` runs one row per subprocess (so each row's memory is freed), loads the model and adapter with the learner's M7 `load_mlx_adapter`, generates greedily, scores MMLU from next-token log-probs, caches generations by key; then loads the judge (the learner's untuned 4-bit 7B) once and judges three pairs in both orders. All scoring and comparison goes through the learner's exercises plus their M5 `chrf`/`count_buzzwords`.

**Tech Stack:** mlx 0.32.5 / mlx-lm 0.32.2; Qwen2.5-1.5B-Instruct, Qwen2.5-1.5B (cached), the learner's `outputs/m08/qwen7b-4bit/`; MMLU (`cais/mmlu`, MIT) subset fetched once with `huggingface_hub`, with the user's permission.

**Spec:** `docs/superpowers/specs/2026-12-01-m11-evaluation-design.md`

## Global Constraints
- Six rows, exactly these ids: `instruct-1.5b`, `m7`, `base-1.5b`, `m10`, `q4-7b`, `m8`. Pairs: `m7` vs `instruct-1.5b`, `m10` vs `base-1.5b`, `m8` vs `q4-7b`.
- Task system prompt only on the 50 rewrite prompts (M5's for instruct/M7/7B/M8; `reply_format.SYSTEM` for `m10` and `base-1.5b`). No system prompt for general questions and MMLU on any row. Chat template on every row except MMLU, which is scored on the plain prompt (see the spec). Greedy, same max tokens for all.
- `m10`/`base-1.5b` rewrite = `reply_format.parse_plain(reply)` if not None, else the raw reply; format rate reported for both. General answers always raw.
- General: `contains_match` (as M5's `score()`); task: chrF, buzzword-free rate, `is_single_rewrite` rate; MMLU: accuracy by letter log-prob; judge: win/tie/loss per pair and position-bias rate (share of prompts where the two orders disagree).
- Every reported metric has a 95% bootstrap interval; each pair has paired differences. n=1000 resamples, seed 0.
- Checkpoint never requires a tuned model to win.
- No new dependency. No model download. MMLU fetch needs the user's explicit permission first.
- Never touch the learner's `exercises.py`, `answers.toml`, `lesson.ipynb`, `.progress`, `outputs`; real runs use `FTCOURSE_OUTPUTS` (scratch) and `FTCOURSE_SOLUTIONS=1`. Never run `make check`/`make doctor` at the real repo root. Beginner style as M1–M10.

## Review Focus
1. A missing prerequisite (no M8 4-bit model, no M10 adapter) → `report.py` stops before loading anything with "run M8's prepare.py / train.py first", naming the module; `--only` without that row works.
2. A stale cache (adapter retrained, settings changed) silently reused → cache key includes adapter sha256, model id, prompt set hash and max tokens; test that changing the adapter file reruns the row.
3. `parse_verdict` on messy judge output ("Answer: 1.", "**2**", "Both are equally good", "1 or 2") → table of cases; anything not clearly one verdict is `None` and counts as a tie, and the report says how many.
4. `bootstrap_ci` / `paired_difference` with all-equal scores or n=1 → interval collapses to the point, no crash; paired uses the same resampled indices for both lists (test: identical lists give difference exactly 0 with interval (0, 0)).
5. A judge that never stops (long ramble) → judge generation capped at a small max tokens and parsed from the start; never hangs.

---

### Task 1: MMLU subset and spike
- [ ] Ask the user for permission to fetch `cais/mmlu` (test split, parquet via `huggingface_hub`). Do nothing else in this task until they say yes.
- [ ] `modules/m11_evaluation/data/fetch_mmlu.py` (course-owned, rerunnable): seed 0, about 300 questions spread evenly across subjects, writes `data/mmlu.jsonl` rows `{"subject", "question", "choices": [4 str], "answer": "A"|"B"|"C"|"D"}`; `data/README.md` with source, licence (MIT), seed and count. Commit both files plus the jsonl.
- [ ] Spike (scratch only, M7/M8/M10 reruns into `FTCOURSE_OUTPUTS` scratch with solutions): time and peak per row for generation + MMLU; the judge on 10 prompts in both orders (parse rate, position-bias rate); check the 4-bit 7B fits as judge with nothing else loaded. Record max tokens (task, general, judge), memory budget and expected run time in a ledger in the plan's task notes. Target full run ≤ 25 min, peak ≤ 16 GB.

### Task 2: Exercises and exercise tests
**Files:** `modules/m11_evaluation/{starter,solutions}/exercises.py`, root `exercises.py` (copy of starter), `tests/conftest.py`, `tests/test_checkpoint.py` (exercise part).
**Produces:**
- `normalize(text) -> str`; `exact_match(pred, expect) -> bool`; `contains_match(pred, expect) -> bool` (exercise 1)
- `is_single_rewrite(text) -> bool` (2)
- `mmlu_prompt(item) -> str` (3): question, `A. …` to `D. …` on their own lines, ends with `Answer:`
- `pick_letter(logprobs: dict[str, float]) -> str` (4)
- `judge_prompt(source, first, second) -> str`; `parse_verdict(text) -> "1"|"2"|"tie"|None` (5)
- `combine_orders(verdict_ab, verdict_ba) -> "a"|"b"|"tie"` (6): `verdict_ab` judged with a first, `verdict_ba` with b first; a wins only if `("1","2")`, b only if `("2","1")`, else tie (None counts as tie)
- `bootstrap_ci(scores, n=1000, seed=0) -> tuple[float, float]` (7): 2.5th/97.5th percentiles of resampled means, `numpy.random.default_rng(seed)`
- `paired_difference(scores_a, scores_b, n=1000, seed=0) -> dict` (8): `{"diff", "low", "high", "excludes_zero"}`, diff = mean(a) − mean(b)
- [ ] Tests: normalize strips case, punctuation, "a/an/the", extra spaces; `contains_match("The capital of France is Paris.", "paris")` True, `exact_match` False; `is_single_rewrite` False for "Sure, here's…", quoted, bulleted or multi-paragraph replies, True for one plain sentence; `mmlu_prompt` exact string on one item; `pick_letter`; Review Focus 3 (verdict table) and 4 (bootstrap edges); `combine_orders` all 9 combos; `bootstrap_ci` on a known list with seed 0 contains the mean and is reproducible.
- [ ] Starter fails 8/8, solutions pass. Commit.

### Task 3: `report.py`
**Files:** `modules/m11_evaluation/report.py`, `tests/test_m11_report.py`, `tests/test_module_solutions.py` (add `("m11_evaluation", [["report.py", "--tiny"]])`, MLX-only skip).
**Consumes:** Task 2 functions; M5 `chrf`, `count_buzzwords`, data and system prompt; M7 `load_mlx_adapter`, `tiny_mlx_dir`; `reply_format.SYSTEM`, `parse_plain`.
- `report.py [--only ROWS] [--fresh] [--tiny]`: preflight (exercises written, prerequisites present: Review Focus 1); per row in a subprocess: generate task + general, MMLU log-probs, save `outputs/m11/generations/<row>.jsonl` with cache key (Review Focus 2); judge each pair both orders (Review Focus 5) to `outputs/m11/judge/<pair>.jsonl`; write `report.json` (per row: metrics + intervals, format rate for m10/base-1.5b, peak, seconds; per pair: paired differences per metric, judge win/tie/loss, unparsed count, position-bias rate; settings, model ids, adapter shas, `exercises_sha256`, `used_solutions`, `tiny`, `mmlu_n`), `report.md`, append to `runs.jsonl`; print the table.
- [ ] Tests: Review Focus 1, 2; tiny end to end (all six rows on the tiny model, files written, every metric has `low ≤ value ≤ high`); unwritten exercise caught before loading. Full run with solutions in scratch: record time and peak against Task 1's ledger. Commit.

### Task 4: Checkpoint, answers, hints, module.toml, README
- [ ] Run test: not tiny, own code (sha256), all six rows and three pairs, `mmlu_n` equals the committed subset size, every metric has an interval, peak ≤ budget. No win threshold. Metrics in `module.toml`: `regression_score` (mean over pairs of tuned / starting MMLU accuracy), `judge_win_rate`, `position_bias_rate`. Six questions from the spec with `answer_hashes.json`; hints per exercise; steps (video, lesson, exercises, answers, report, checkpoint); README with prerequisites (M7, M8, M10 runs) and numbers matching constants. Commit.

### Task 5: Lesson (sections 0–10 from the spec), executed top to bottom on cached scratch generations, peak ≤ 16 GB and a few minutes. Commit.
### Task 6: Video (~4 min, Kokoro `af_heart`, agent), stills checked. Commit.
### Task 7: Content tests, changelog, full suite, learner-style flow in scratch, independent review, fix pass.
