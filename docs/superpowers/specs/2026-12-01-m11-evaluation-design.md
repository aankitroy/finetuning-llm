# M11 · Evaluation you can trust — design

Chosen in chat on 2026-12-01:
- General-capability (regression) suite: option A, a fixed subset of a public benchmark ("go with
  A, your recommendation"). Author's pick within A: MMLU (MIT licence), scored by the answer letter
  the model finds most likely.
- Harness: option 1, one harness that scores every model live with the learner's code ("go with 1,
  your recommendation").

## Why
COURSE.md M11: "stop guessing whether your fine-tune got better". You build an eval harness with
exact-match / regex metrics, an LLM-as-judge using a local model, a regression suite for general
capability (to catch forgetting), and a comparison report across runs. Concepts: perplexity vs
task metrics, judge bias, sample sizes and noise, experiment tracking. Checkpoint: a single command
produces a report comparing the base, M7, M8 and M10 models.

Until now each module scored its own run its own way (M7 chrF and buzzwords, M8 the same plus 10
general questions, M10 format compliance), so numbers across modules aren't comparable, and none of
them say how sure we are. M11 puts every model through the same tests, with the learner's code, and
attaches an uncertainty to every number. M14 reuses the regression suite ("passes the M11
regression suite with little degradation") and M12 reuses the judge (win rate vs the SFT model).

## Goals / non-goals / anti-goals
- Goals: same beginner-first shape as M1–M10 (narrated video first, concept-first lesson with a
  **What each line does** box after every code cell, bold terms, glossary and syntax table,
  numbered steps and "In plain words" in every exercise, Predict cells, hints, `make solution`).
  The learner writes every metric, the MMLU letter scoring, the judge's prompt and verdict
  parsing, the swap-order fix for position bias, the bootstrap confidence interval and the
  comparison. They see that a small score difference on 50 prompts is often noise, that a judge
  prefers whichever answer comes first (and possibly its own family), and that loss/perplexity and
  task metrics can disagree.
- Non-goals: lm-evaluation-harness, MLflow or W&B as dependencies (shown as snippets in the
  lesson, not run; tracking is plain JSON logs); a hosted/API judge; new training (M11 trains
  nothing); human evaluation beyond a short lesson section where the learner hand-grades 10 replies
  and compares with the judge.
- Anti-goals: a checkpoint that fails the learner when a tuned model honestly doesn't win (an
  honest "no difference" is a valid result, as in M9); scores reported without uncertainty; a
  judge whose verdicts are trusted without a bias check; models compared on different prompts or
  settings; runs that push the Mac into heavy swap.

## Constraints
- Mac M5 Max, 36 GB, about 20 GB usually used by other apps. mlx-lm only for generation and
  scoring (every model in the comparison is an mlx model or adapter). Off macOS mlx parts skip, as
  in M7–M10. CI uses tiny models.
- Models are already on disk: `Qwen2.5-1.5B-Instruct` (M7), `Qwen2.5-1.5B` (M10), the learner's
  4-bit 7B (`outputs/m08/qwen7b-4bit/`). No new model download.
- One new download, with the user's permission before the builder fetches it: MMLU (`cais/mmlu`,
  MIT) test split, fetched once with `huggingface_hub` (already installed), a fixed subset written
  to `modules/m11_evaluation/data/mmlu.jsonl` and committed, with the licence noted. No `datasets`
  dependency; works offline and on CI.
- Prerequisites: the learner's M7 (mlx adapter), M8 (4-bit model and adapter) and M10 (adapter)
  runs. Missing ones get a clear "run M8's train.py first" message naming the module.
- Never touch the learner's `exercises.py`, `answers.toml`, `lesson.ipynb`, `.progress`,
  `outputs`; real runs during the build use `FTCOURSE_OUTPUTS` pointing at a scratch folder and
  `FTCOURSE_SOLUTIONS=1`. The builder reruns M7–M10 into that scratch folder to have models to
  compare.

## Approaches
1. **One harness, every model scored live (chosen).** `report.py` loads each model in turn, runs
   the same fixed sets, saves every generation, judges, and writes one report with confidence
   intervals. Every number comes from the same prompts, settings and code.
2. Collect each module's saved `run.json` and add only MMLU and the judge: faster, but each module
   scored differently, so the comparison stays apples to oranges.
3. Off-the-shelf tools (lm-evaluation-harness, MLflow): realistic, but new dependencies and the
   learner mostly runs commands. Shown as lesson snippets instead.

## Design
- **Models in the report (six rows, three pairs):** each tuned model is compared with the model it
  started from, since they don't share one base.
  | row | model | adapter |
  |---|---|---|
  | `instruct-1.5b` | Qwen2.5-1.5B-Instruct | none |
  | `m7` | Qwen2.5-1.5B-Instruct | `outputs/m07/mlx/adapter` |
  | `base-1.5b` | Qwen2.5-1.5B (base) | none |
  | `m10` | Qwen2.5-1.5B (base) | `outputs/m10/adapter` |
  | `q4-7b` | learner's 4-bit 7B | none |
  | `m8` | learner's 4-bit 7B | `outputs/m08/adapter` |
  "The base" in COURSE.md's checkpoint is read as each tuned model's own starting point.
- **Prompting:** every row uses its model's chat template. The task system prompt appears only on
  the 50 rewrite prompts: M5's for the instruct rows and M7/M8, M10's (`reply_format.SYSTEM`) for
  `m10` and `base-1.5b` (so that pair differs only by the adapter). General questions and MMLU
  get no system prompt on any row (as M7/M8 asked the general questions), so no row is pushed to
  rewrite a question instead of answering it. Greedy decoding, same max tokens for all.
- **Getting the rewrite out of a reply:** for `m10` and `base-1.5b`, the rewrite is the `Plain:`
  line when `reply_format.parse_plain` parses the reply, otherwise the raw reply; the same rule
  for both rows, for every task metric and for the judge, so the base model is judged on what it
  actually wrote, not on an empty string. Their format rate is reported as an extra column. Other
  rows use the raw reply. General answers are always the raw reply.
- **Fixed sets:**
  - Task: M5's 50 test pairs (unchanged since M5; M9 kept them fixed). Metrics: chrF (learner's
    M5 `chrf`), buzzword-free rate (learner's M5 `count_buzzwords` == 0), and a regex check that
    the reply is a single rewrite (no preamble like "Sure, here's", no quotes or lists).
  - General: M5's 10 general questions, scored as M5/M7/M8 did: the normalised expected answer
    is contained in the normalised reply. Strict exact match is shown next to it in the lesson
    (verbose replies fail it), as a point about how the metric's rule changes the number.
  - Regression: the MMLU subset, about 300 questions (fixed seed, spread evenly across subjects).
    Scored without generation: the prompt shows the question and choices A–D and ends with
    "Answer:"; the model's pick is the letter (" A"…" D" tokens) with the highest next-token
    log-probability. Scored on the plain prompt, without the chat template, for every row
    (letters " A"…" D"): in chat form the base model and M10 put about 3% of their probability on
    the letters and score chance (21%), on the plain text 95% and 63%. (Changed during the build:
    see the plan's ledger.)
  - Judge: the same 50 task prompts. For each pair, the judge sees the user's text and the two
    rewrites (tuned vs its starting point) and says which is better plain English or "tie". Asked
    twice, once in each order; a win counts only if both orders agree, otherwise a tie. The rate
    at which the two orders disagree is reported as the judge's position-bias rate.
- **Judge model:** the learner's untuned 4-bit 7B. It is the strongest local model the course has
  and needs no download. Its own fine-tune (M8) is one of the contestants, so the lesson names the
  self-preference risk and the learner compares the judge's verdicts with their own on 10 replies.
- **Exercises (`exercises.py`)**, one function each (names may change in the plan):
  1. `normalize(text) -> str`, `exact_match(pred, expect) -> bool` and
     `contains_match(pred, expect) -> bool`: lowercase, strip punctuation and articles, then
     compare whole strings or look for the answer inside. (Three functions, one exercise number,
     as M7's exercise 5.) The report uses `contains_match` for the general questions.
  2. `is_single_rewrite(text) -> bool`: the regex check above.
  3. `mmlu_prompt(item) -> str`: question, lettered choices, "Answer:".
  4. `pick_letter(logprobs) -> str`: given log-probabilities for " A"…" D", the chosen letter.
  5. `judge_prompt(source, first, second) -> str` and `parse_verdict(text) -> "1"|"2"|"tie"|None`.
  6. `combine_orders(verdict_ab, verdict_ba) -> "a"|"b"|"tie"`: the swap-order rule.
  7. `bootstrap_ci(scores, n=1000, seed=0) -> (low, high)`: a 95% interval for the mean of
     per-prompt scores, resampling prompts with replacement.
  8. `paired_difference(scores_a, scores_b, n=1000, seed=0) -> dict`: mean difference, its
     bootstrap 95% interval (paired: resample prompt indices once for both), and whether the
     interval excludes 0.
- **Run:** `report.py` (the one command). For each row in turn, in its own process so memory is
  freed: load, generate on the task and general prompts, score MMLU, save every generation to
  `outputs/m11/generations/<row>.jsonl`. Then load the judge once and judge the three pairs (both
  orders), saved to `outputs/m11/judge/<pair>.jsonl`. Cached: a rerun reuses generations whose
  row's adapter file and settings haven't changed (sha256 in the cache key); `--fresh` ignores the
  cache, `--only m7,instruct-1.5b` runs a subset, `--tiny` for CI. Writes `outputs/m11/report.json`
  (every metric per row, its 95% CI, each pair's paired differences and judge win/tie/loss and
  position-bias rate, plus the settings, model ids and code hashes) and `outputs/m11/report.md` (a
  readable table), and appends a one-line summary to `outputs/m11/runs.jsonl` (the plain JSON
  experiment log). Prints the table.
- **Checkpoint:** exercise tests (tiny inputs, fixed seeds); six understanding questions (why a
  score on 50 prompts needs an interval; what position bias is and how swapping fixes it; why a
  judge from the same family as a contestant is suspect; perplexity vs task metric, which to trust
  for "is the rewrite better"; why MMLU is scored by letter probability rather than generation;
  what "the interval includes 0" means); the run: full size, own code (sha256 of `exercises.py`),
  all six rows and three judged pairs present, MMLU on the full subset, every metric with an
  interval. No threshold on whether tuned models win. Dashboard metric `regression_score`: the
  mean, over the three pairs, of tuned MMLU accuracy divided by its starting point's (1.0 = no
  forgetting), as in `module.toml`; plus `judge_win_rate` (mean over pairs) and
  `position_bias_rate`.
- **Lesson sections:** 0 why M5–M10's numbers can't be lined up; 1 loss/perplexity vs task metrics
  (one example where they disagree); 2 exact match and regex checks; 3 the regression suite and
  forgetting, MMLU by letter probability; 4 noise: the same model, two random halves of the test
  set, different scores; bootstrap intervals; 5 paired comparisons; 6 an LLM judge; 7 judge bias:
  position (swap the order and watch verdicts flip) and self-preference; you vs the judge on 10
  replies; 8 experiment tracking (plain JSON log; MLflow/W&B and lm-evaluation-harness as
  snippets, not run); 9 the report on your models; 10 your task. Lesson cells use cached
  generations or small slices so it stays under about 16 GB and a few minutes.
- **Video:** narrated, Kokoro `af_heart`, step 1, same player, about 4 minutes.
- **Stretch:** a single-answer 1–10 judge score vs pairwise; more MMLU questions and watch the
  interval shrink; judge with the 1.5B-Instruct and compare agreement; add M9's retrained model
  as a seventh row.

## Calls made after the builder check (author's, open to the user's correction)
- **System prompts:** task prompt on the rewrite prompts only; none for general and MMLU, on
  every row (see Prompting).
- **General questions are scored by containment,** as M5's `score()` actually does (M7/M8 used
  it), so the numbers line up with earlier modules; strict exact match is a lesson comparison.
- **Off-format replies** from `m10`/`base-1.5b` fall back to the raw reply rather than an empty
  rewrite, so the `m10` vs `base-1.5b` judge pair compares two real texts; format rate is its own
  column.
- **Loss/perplexity is lesson-only** (section 1, from a cached example), not in `report.py`:
  M10's chat format makes per-row loss incomparable, and it would cost run time.
- **M9's test split** equals M5's test pairs (leakage removed in M9), so `m10` is not contaminated
  on the 50 task prompts.

## Left to the builder
The MMLU subset size within about 250–400 and its subject spread; max tokens for generation; the
judge prompt's wording; the regex check's exact patterns; the memory budget and time (target the
full run under about 25 minutes and 16 GB peak, from measuring); lesson numbers and wording; video
scenes; exact question wording.
