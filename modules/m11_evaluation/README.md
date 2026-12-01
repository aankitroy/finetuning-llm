# M11 · Evaluation you can trust

**Builds on M5 to M10.** Each of those modules scored its own run its own way, so their numbers can't be lined up, and none of them said how sure it was. This module builds the harness that fixes both. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** stop guessing whether a fine-tune got better. You write the metrics, the **regression suite** scoring, an **LLM judge** and the fix for its **position bias**, and the **bootstrap** that puts an interval on every number. Then one command, `report.py`, scores six models the same way with your code: each of your tuned models next to the model it started from.

**Time:** about 4 hours.

**Download:** none. The models are the ones from M7, M8 and M10. The regression suite (285 MMLU questions, MIT licence) is in [`data/`](data/).

**Memory:** `report.py` loads one model at a time, each in its own process; the reference run peaked at about 8 GB (the 7B with its adapter). The lesson peaks at about 11 GB. Close the lesson notebook (or restart its kernel) before you run `report.py`.

**Mac only for the runs:** MLX runs only on Apple-silicon Macs. The exercises run anywhere.

**Builds on your runs and code:** `report.py` needs your M7 adapter (`outputs/m07/mlx/adapter`), your M8 4-bit model and adapter (`outputs/m08/`), and your M10 adapter (`outputs/m10/adapter`). It uses your M5 `chrf` and `count_buzzwords` and your M7 `load_mlx_adapter`.

## The six models

| row | model | adapter |
|---|---|---|
| `instruct-1.5b` | Qwen2.5-1.5B-Instruct | none |
| `m7` | Qwen2.5-1.5B-Instruct | your M7 adapter |
| `base-1.5b` | Qwen2.5-1.5B (base) | none |
| `m10` | Qwen2.5-1.5B (base) | your M10 adapter |
| `q4-7b` | your 4-bit Qwen2.5-7B-Instruct | none |
| `m8` | your 4-bit Qwen2.5-7B-Instruct | your M8 adapter |

Each tuned model is compared with its own start, since they don't share one. Every model gets the same prompts: M5's 50 test sentences to rewrite, M5's 10 general questions, and the 285 MMLU questions.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M11's first step: a 4-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m11_evaluation/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | Why the numbers don't line up | what M5 to M10 each measured |
   | 1 | Loss vs task metrics | when perplexity and quality disagree |
   | 2 | Metrics checked by code | exact match, contains, a regex check |
   | 3 | The regression suite | forgetting, and MMLU by letter probability |
   | 4 | Noise | the same model on two halves; bootstrap intervals |
   | 5 | Paired comparisons | the same prompts, two models |
   | 6 | An LLM judge | asking a model which rewrite is better |
   | 7 | Judge bias | position, self-preference, and you vs the judge |
   | 8 | Experiment tracking | a plain JSON log; MLflow, W&B, lm-evaluation-harness |
   | 9 | The report | your six models |
   | 10 | Your task | the exercises and the run |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `normalize`, `exact_match`, `contains_match` | how the rule changes the number | 2 |
   | 2 | `is_single_rewrite(text)` | a regex check on the reply's shape | 2 |
   | 3 | `mmlu_prompt(item)` | a multiple-choice prompt | 3 |
   | 4 | `pick_letter(logprobs)` | scoring without generating | 3 |
   | 5 | `judge_prompt`, `parse_verdict` | asking a judge, and reading its answer | 6 |
   | 6 | `combine_orders(verdict_ab, verdict_ba)` | the swap that cancels position bias | 7 |
   | 7 | `bootstrap_ci(scores, n, seed)` | how sure a score is | 4 |
   | 8 | `paired_difference(scores_a, scores_b, n, seed)` | how sure a difference is | 5 |

   Check your progress any time with `make check M=11`. The exercise tests run in seconds.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on intervals, the swap rule, judge bias, loss vs task metrics, scoring MMLU and reading a difference. Predict first, then check yourself in the notebook.

4. **Build the report:**
   ```bash
   uv run python modules/m11_evaluation/report.py
   ```
   For each of the six models in turn, in its own process: it generates greedy replies (at most 96 tokens) to the 50 rewrites and 10 general questions, and scores the 285 MMLU questions by the letter the model finds most likely (one forward pass each). Every reply is saved in `outputs/m11/generations/`. Then your untuned 4-bit 7B judges each pair's 50 rewrites, asked twice with the order swapped. Everything is scored with your exercises, with 1,000 bootstrap draws (seed 0). It writes `outputs/m11/report.json`, `report.md`, and a line in `runs.jsonl`. About 2 to 3 minutes the first time; a rerun reuses every saved reply whose model, adapter and prompts haven't changed (`--fresh` to redo them, `--only m7,instruct-1.5b` to rerun some).

5. **Pass the checkpoint:** run `make check M=11`. M11 turns green when every exercise passes, your answers are right, and your latest `report.py` run, with your current code:
   - has all six models and all three judged pairs
   - scored all 285 MMLU questions, each model putting at least **50%** of its probability on the four letters
   - put every number inside its own interval
   - peaked under **12 GB**

   No model has to win. An honest "no clear difference" passes.

## What the reference run measured

Every number is the mean over prompts, then its 95% interval.

| | chrF | no buzzwords | one clean rewrite | M10 format | general | MMLU |
|---|---|---|---|---|---|---|
| instruct-1.5b | 55.2 (51.3–59.1) | 98% | 98% | – | 10/10 | 62% (57–68%) |
| m7 | 62.1 (58.2–65.8) | 98% | 98% | – | 10/10 | 62% (57–68%) |
| base-1.5b | 26.0 (23.2–29.0) | 36% | 0% | 0% | 2/10 | 63% (58–69%) |
| m10 | 60.7 (56.9–64.4) | 96% | 100% | 100% | 4/10 | 63% (57–69%) |
| q4-7b | 59.8 (55.9–63.4) | 96% | 98% | – | 10/10 | 73% (68–78%) |
| m8 | 66.1 (61.5–70.5) | 100% | 98% | – | 10/10 | 74% (68–79%) |

Each tuned model against its start (paired differences; * = the interval leaves out 0):

| pair | chrF | MMLU | judge W / T / L | judge picked a position |
|---|---|---|---|---|
| m7 vs instruct-1.5b | +6.9 (+3.3 to +10.4) * | +0.0 pts (−1.8 to +1.8) | 16 / 20 / 14 | 40% |
| m10 vs base-1.5b | +34.7 (+30.6 to +38.5) * | +0.0 pts (−3.5 to +3.5) | 13 / 37 / 0 | 74% |
| m8 vs q4-7b | +6.3 (+2.6 to +9.7) * | +0.7 pts (−1.4 to +2.8) | 8 / 22 / 20 | 42% |

Regression score 1.003 (no measurable forgetting on MMLU). The full run took about 2 minutes; a rerun with saved replies, seconds.

Three things to read in it:

- **Every tuned model clearly beats its start on chrF**, and no interval on MMLU leaves out 0: by this test, none of them forgot general knowledge. The intervals are ±2 to ±3.5 points, so a small loss would go unnoticed; more questions would narrow them.
- **The judge picked a position, not a rewrite, 40% to 74% of the time.** Asked twice with the order swapped, it often chose "Rewrite 1" both times. Counting only verdicts that survive the swap is what keeps that out of the score.
- **The judge prefers its own writing.** On chrF M8 beats the untuned 7B by 6 points, yet the untuned 7B, judging, picked its own rewrites 20 times and M8's 8. Judging strangers it leans the way chrF does: M10 over the base model 13 to 0, and M7 over the instruct model 16 to 14 (close to a coin flip). Lesson section 7 has you grade ten rewrites yourself and compare.

**Why MMLU is scored on the plain prompt.** In chat form, the base model and M10 put only about 3% of their probability on the four letters (M10 wants to start with "Plain:") and score 21%: chance, picking "A" every time. On the plain text, ending in "Answer:", they put over 90% there and score 63%, about the same as the instruct model (62%). Benchmarks score multiple choice this way. Lesson section 3 shows both.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **task metric** | A score of what the model writes, for the job you care about. | 1 |
| **perplexity** | e to the loss: how surprised the model is by the reference text. | 1 |
| **exact match** | The reply, cleaned up, is exactly the answer. | 2 |
| **regression suite** | Fixed tests of general skills, run after every change to catch what got worse. | 3 |
| **catastrophic forgetting** | Losing general skills while learning a narrow task. | 3 |
| **MMLU** | A benchmark of multiple-choice questions on 57 subjects. | 3 |
| **bootstrap** | Resampling your prompts with replacement to see how much a score could move. | 4 |
| **confidence interval** | The range a score would likely fall in with other prompts like these. | 4 |
| **paired comparison** | Comparing two models prompt by prompt, on the same prompts. | 5 |
| **LLM judge** | A model asked which of two answers is better. | 6 |
| **position bias** | A judge preferring whichever answer comes first (or second). | 7 |
| **self-preference** | A judge preferring text like its own. | 7 |
| **experiment tracking** | Writing down every run's settings and scores, so you can compare them later. | 8 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `c.isalnum()` | Is the character a letter or a digit? | Normalizing text. |
| `re.compile(r"^(sure\|ok)\b", re.I)` | A pattern; `^` is the start, `\b` a word's edge, `re.I` ignores case. | The regex check. |
| `pattern.match(text)` | Does the text start with the pattern? `None` if not. | The regex check, parsing verdicts. |
| `max(LETTERS, key=lambda L: d[L])` | The item with the biggest value. | Picking a letter. |
| `np.random.default_rng(seed)` | A random generator that gives the same draws every time. | The bootstrap. |
| `rng.integers(0, n, size=(1000, n))` | 1,000 rows of n random indices. | Resampling prompts. |
| `scores[idx].mean(axis=1)` | The mean of every row. | One mean per draw. |
| `np.percentile(x, [2.5, 97.5])` | The values below which 2.5% and 97.5% fall. | The interval's ends. |

## Stretch

- Ask the judge for a 1 to 10 score for each rewrite alone, instead of choosing between two. Is it more or less consistent?
- Double the MMLU subset (`PER_SUBJECT = 10` in `data/fetch_mmlu.py`) and watch the intervals shrink. (Put it back before `make check`.)
- Judge with the 1.5B-Instruct instead of the 7B. How often do the two judges agree?
- Add your M9 retrained model as a seventh row.

## Stuck?

- `make hint M=11 EX=7` gives a nudge for exercise 7 (`EX=q2` for question 2).
- `make solution M=11 EX=7` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=11`, which also puts the lesson notebook back to unrun.
