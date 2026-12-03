# M13 · RL with verifiable rewards (GRPO) — design

Chosen in chat on 2026-12-02/03: the user said "ok please continue" to the proposal of generated
arithmetic word problems and a spike first, having handed technical choices to Claude ("please
proceed with what you feel right"). Every call below not quoted from COURSE.md is *Claude's call*.

## Why
COURSE.md M13: improve reasoning on tasks where correctness can be checked, with GRPO on a small
model (≤ 1.5B) and a programmatic reward. Concepts: policy optimization, group-relative
advantages, reward hacking, KL penalties, why RL is expensive. Checkpoint: held-out accuracy
improves measurably over the SFT baseline.

M12 learned from fixed pairs and never generated during training. M13 is the first module where
the model writes while it learns: every step it answers each problem several times, code marks
each answer right or wrong, and the answers that beat their group's average are pushed up. The
learner should leave knowing what that buys (a reward with no judge and no labels beyond the
answer) and what it costs (most of the time is generation).

## Goals / non-goals / anti-goals
- Goals: same beginner-first shape as M1–M12 (narrated video first, concept-first lesson with a
  **What each line does** box after every code cell, bold terms, glossary, syntax table, numbered
  steps and "In plain words" in each exercise, Predict cells, hints, `make solution`). The learner
  writes the reward, the group advantages, the KL estimate, the GRPO loss and pass@k; their loss
  trains the model. They see accuracy rise on problems the model never trained on, see that RL
  mostly *sharpens* what the model could already sometimes do (pass@k), and see how a careless
  reward gets gamed.
- Non-goals: `trl` as a dependency (a `GRPOTrainer` snippet in the lesson, not run, as in M10 and
  M12); PPO with a value model (explained, not built); long chain-of-thought "aha" reasoning;
  GSM8K or any download; continuing the M9–M12 rewrite task (a rewrite has no single checkable
  answer).
- Anti-goals: a checkpoint that passes on format alone (the starting model must already get the
  format right, so the gain is in the arithmetic); test problems that appear in training; claiming
  an improvement without an interval; runs that push the Mac into swap.

## Constraints
- Mac M5 Max, 36 GB, about 20 GB used by other apps. **`train.py` peak ≤ 16 GB** (spike: 13.8),
  **lesson peak ≤ 12 GB**, one model per process, nothing heavy in parallel. Off macOS the MLX
  parts skip; CI uses tiny models.
- mlx-lm 0.32.2 only. No new dependency, **no new download**: Qwen2.5-1.5B-Instruct and
  Qwen2.5-0.5B-Instruct are already cached (M12 lesson, M8).
- Never touch the learner's `exercises.py`, `answers.toml`, `lesson.ipynb`, `.progress`,
  `outputs`; build-time runs use `FTCOURSE_OUTPUTS` in scratch and `FTCOURSE_SOLUTIONS=1`.
- Uses the learner's M11 `bootstrap_ci` / paired difference and MMLU exercises; missing ones get
  a plain "finish M11's exercises first" message before any model loads.

## Approaches
The task the reward checks:
1. **Generated arithmetic word problems (chosen).** Five templates, three to four steps each, two
   two-digit products ("Ria has 23 boxes with 17 pens in each, buys 4 more boxes with 12…").
   Any number of fresh problems, answers known exactly, no download, difficulty set by the
   templates. Qwen2.5-1.5B-Instruct gets the format right 98% of the time and the answer 72–74%:
   room to improve, and the improvement is arithmetic, not format.
2. GSM8K. Real problems, but a download, contamination risk (Qwen trained on it), longer answers
   and slower steps.
3. Countdown / logic puzzles. Classic RL demos, but known to need hundreds of GPU steps before the
   reward moves; a 10-minute run on a Mac would most likely show nothing.

Which model: Qwen2.5-1.5B-Instruct (chosen; the ≤ 1.5B limit, already SFT'd by Qwen, already
right on format). Qwen2.5-0.5B-Instruct was tried: it writes `\boxed{}` instead of `Answer:` 93%
of the time, so GRPO's gain would be mostly format. The learner's M10 model is a rewrite model,
not a solver. **"The SFT baseline" in COURSE.md = Qwen2.5-1.5B-Instruct as downloaded**; the
lesson says plainly that Qwen's instruct model is itself SFT + preference-tuned.

## Spike results (2026-12-03, throwaway code in the session scratchpad)
| | before | after 50 steps |
|---|---|---|
| greedy accuracy, 500 held-out | 73.6% | 85.2% |
| `Answer:` format | 98.2% | 100% |
| words per answer (tokens) | 101 | 139 |

8 problems × 8 answers per step, temperature 1.0, ≤ 300 new tokens, LoRA rank 8 on q/k/v/o,
lr 1e-5, β 0.04, AdamW. Training reward (sampled) 0.31 → about 0.7. 10 minutes in all, 74% of it
generation; peak 13.8 GB. A first run with a second model copy as the reference peaked at 18.4 GB;
switching the LoRA scale to 0 to get the reference (M12's "the model is its own reference" idea)
fixed it. A first try at scoring 16 long answers per batch peaked at 39 GB: logits over a 152k
vocabulary are the memory, so the loss runs on 4 answers at a time with summed gradients.

### Robustness (Task 1, 2026-12-03)
Default settings, 3 sampling seeds, 500 test problems, paired bootstrap: +9.4 (+5.8 to +13.0),
+10.2 (+6.8 to +13.8), +11.6 (+8.2 to +15.0) points. MMLU 62.1% → 61.4% (−0.7, −2.1 to +0.7).
pass@1 48% → 78%, pass@8 87% → 94% (first 100 test problems, 8 samples): mostly sharpening.
`--beta 0`: +5.2 (+1.6 to +8.8), smaller than with the KL. Groups of 2 (32 problems × 2): +9.6.
Peaks 13.6–13.9 GB. Constants unchanged.

## The design
### What the learner writes (`exercises.py`, six)
1. `extract_answer(text) -> int | None`: the number after the last `Answer:` (commas allowed).
2. `reward(text, answer, stopped) -> float`: 1.0 if the reply stopped by itself and its
   extracted answer equals the true one, else 0.0.
3. `group_advantages(rewards, group_size, eps=1e-4) -> list[float]`: per group,
   (r − mean) / (std + eps), population std; a group whose rewards are all equal gets zeros.
4. `kl_estimate(logp, ref_logp)`: the per-token "k3" estimate exp(ref−logp) − (ref−logp) − 1
   (≥ 0, 0 when equal).
5. `grpo_loss(logp, old_logp, ref_logp, advantages, mask, beta, clip_eps=0.2)`: per token
   −min(ratio·A, clip(ratio, 1±ε)·A) + β·KL, averaged over each answer's tokens, then over answers;
   returns `(loss, mean_kl, clip_fraction)` with the extras `stop_gradient`ed. Matches a PyTorch
   version written the way `trl` computes it (per-sequence mean, the original GRPO paper's
   normalisation) to 1e-5.
6. `pass_at_k(n, c, k) -> float`: the unbiased estimator 1 − C(n−c, k)/C(n, k).

Given helpers: the problem generator, the chat prompt, and the MLX per-token log-prob function
(the learner already wrote `sequence_logprob` in M12; M13 needs per-token values, so it is given).

### `train.py`
Each heavy step its own process, outputs in `outputs/m13/`:
1. **Problems:** 4000 train (seed 1), 500 test (seed 123), checked for zero overlap by text;
   `problems.json`.
2. **Before:** the starting model answers the 500 test problems greedily (accuracy, format,
   stopped, length) and 8 samples at temperature 1.0 for the first 100 (pass@1 and pass@8 with
   the learner's `pass_at_k`); the 285 MMLU questions. Cached by fingerprint as in M11/M12.
3. **Train:** 50 steps of 8 problems × 8 answers, the learner's reward → advantages → loss; the
   reference is the same model with the adapter's scale at 0; loss on 4 answers at a time,
   gradients summed. Logs reward, length, KL, clip fraction, used answers per step to
   `train.json`. Adapter saved to `outputs/m13/adapter` and reloaded to check.
4. **After:** the same greedy test, pass@k and MMLU with the adapter.
5. **Compare** with the learner's M11 bootstrap: accuracy difference with a paired 95% interval,
   format, MMLU. Writes `run.json`, `report.md`, a line in `runs.jsonl`.

Options: `--beta 0` (no KL: watch the KL column and length), `--group 2` (advantages from
tiny groups), `--tiny` (CI). Defaults are the spike's numbers. The stretch runs write to their
own subfolders (`outputs/m13/beta0/`, `group2/`), as M12's `--orpo` does, so they never replace
the run the checkpoint reads.

Implementation calls (*builder check, Claude's call*): one update per batch, so `old_logp` is
`stop_gradient(logp)` and the clip fraction is always 0 in the default run (an understanding
question asks why); the cached "before" is keyed by the hash of `exercises.py`, the model and
`problems.json`, and that key goes in `run.json`; the spike's templates and answer checker are
the starting point for the given helpers.

### Pass rule (`make check M=13`)
Exercises pass; answers right; the latest run, with current code:
- the paired 95% interval of (after − before) greedy accuracy on the 500 test problems lies
  entirely above 0 ("improves measurably");
- format rate and MMLU not worse beyond noise (interval of the difference not entirely below 0);
- the adapter reloads to the same accuracy on 20 problems; peak under 16 GB;
- steps run = 50 and the starting model's test accuracy measured in this run.

### Lesson (≤ 12 GB; Qwen2.5-1.5B-Instruct for anything sampled, since 0.5B's groups would be almost all zero reward; 0.5B only where its format failure is the point)
0 Why RL after SFT and DPO · 1 Verifiable rewards (write one, try it on hand-made replies) ·
2 A group of answers (8 samples, mixed right/wrong) · 3 Group-relative advantages by hand ·
4 PPO in brief and what GRPO drops (no value model) · 5 The loss: ratio, clip, KL ·
6 One GRPO step on 1.5B with numbers moving · 7 Reward hacking: a "last number in the reply"
reward and three replies that fool it · 8 Sharpening vs new skill: pass@1 vs pass@8 ·
9 Why RL is expensive: tokens generated vs tokens trained, from the spike's numbers ·
10 `trl`'s `GRPOTrainer` and your task.

### Content
`README.md` (reference numbers, glossary, syntax table), `answers.toml` (six questions: group
size 1, all-equal groups, the role of β, clipping when there is one update per batch, a hackable
reward, pass@k vs accuracy), `hints.toml`, `module.toml` metrics (accuracy, reward, KL,
peak_mem_gb, tokens_per_sec, trainable_pct), `data/reference_run.json`, video (≈ 5 min,
11 scenes), content and train tests, `CHANGELOG.md`, `COURSE.md` checkpoint line.

## Before the pass rule is fixed
The spike is one 50-step run, and MMLU after GRPO was not measured. The first build task repeats
the default run with the reference solutions on 3 seeds and measures MMLU after. If the accuracy
interval does not stay clearly above 0 on every seed, steps or learning rate change and this
document's numbers are updated before the checkpoint is written.

## Left to the builder
Template wording; exact plot/printing; tiny-model settings for CI; the number of MMLU questions
if time demands (M11's 285 by default); lesson cell-by-cell content within the sections above.
