# M13 · RL with verifiable rewards (GRPO)

**Builds on M11 and M12.** M10 taught a model from one right answer per prompt and M12 from fixed pairs; both were written before training. In M13 the model writes answers **while it learns**: code checks each one, and the answers that beat the model's other tries for the same problem are made more likely. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** you write the pieces of **GRPO** (group relative policy optimization): reading the model's answer, a **reward** checked by code, **group-relative advantages**, the **KL** estimate that keeps the model near where it started, the GRPO loss, and **pass@k**. Your loss is what trains the model. Then one command, `train.py`, trains Qwen2.5-1.5B-Instruct on word problems and measures it before and after, the M11 way.

**Time:** about 5 hours.

**Download:** none. Qwen2.5-1.5B-Instruct is already on your Mac (M12's lesson used it).

**Memory:** `train.py` runs each heavy step in its own process; the reference run peaked at about 15 GB (training). The lesson peaks at about 8 GB. Close the lesson notebook (or restart its kernel) before you run `train.py`.

**Mac only for the runs:** MLX runs only on Apple-silicon Macs. Exercises 1, 2, 3 and 6 run anywhere; 4 and 5 need MLX.

**Builds on your code:** `train.py` uses your M11 `bootstrap_ci`, `paired_difference`, `mmlu_prompt` and `pick_letter`, and M11's 285 MMLU questions. It doesn't need any earlier run.

## The idea in one picture

```
a word problem ──the model answers it 8 times──▶ your reward: 1 if right, 0 if wrong
                                                         │
                 your group_advantages: above the group's ▼ average +, below −
  the model with the adapter off (the reference) ──▶ your kl_estimate
  the model + adapter ──▶ log-probs of its own answers ──▶ your grpo_loss ──▶ the adapter learns
                                        repeat with new problems, 50 times
```

GRPO is PPO without the value model: "better than usual?" is answered by the group's own average, not by a second network.

## The task

Word problems made by code (`problems.py`), five templates with three to four steps and two-digit multiplications:

> Lena buys 21 chairs at $16 each and 22 lamps at $7 each, and pays with $700. How many dollars of change does Lena get?

Every answer is known exactly, so the reward is **verifiable**: right or wrong, no judge. The reply's last line must be `Answer: <number>`. 4000 problems to train on, 500 to test on, never the same question.

**Why this model:** Qwen2.5-1.5B-Instruct already writes `Answer:` 98% of the time and gets 74% of the test problems right, so there is room to improve and the gain is mostly arithmetic. Mostly: a few points are the format, replies that had the right number but wrote it as `\boxed{}` or as `4, 422` and learned to write `Answer: 4422`. Qwen fine-tuned it already (SFT, then preference tuning): it is M13's **SFT baseline**. Qwen2.5-0.5B-Instruct was tried and writes `\boxed{}` instead of `Answer:` most of the time, so GRPO would mostly teach it the format.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M13's first step: a 5-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m13_grpo/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | Why RL, after SFT and DPO | learning from tries, not from written answers |
   | 1 | A reward checked by code | right or wrong, and why stopping matters |
   | 2 | A group of answers | 8 answers to one problem |
   | 3 | Group-relative advantages | better or worse than the group, by hand |
   | 4 | PPO in brief | what GRPO keeps and what it drops |
   | 5 | The loss | ratio, clip and KL |
   | 6 | One GRPO step | watch right and wrong answers move apart |
   | 7 | Reward hacking | a careless reward, fooled |
   | 8 | pass@k | sharpening vs a new skill |
   | 9 | Why RL is expensive | most of the time is writing answers |
   | 10 | `trl` and your task | `GRPOTrainer`, the exercises and the run |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `extract_answer(text)` | reading the model's final answer | 1 |
   | 2 | `reward(text, answer, stopped)` | a reward code can check | 1 |
   | 3 | `group_advantages(rewards, group_size)` | better or worse than the group | 3 |
   | 4 | `kl_estimate(logp, ref_logp)` | how far the model has moved, per token | 5 |
   | 5 | `grpo_loss(logp, old_logp, ref_logp, advantages, mask, beta)` | the GRPO objective | 5 |
   | 6 | `pass_at_k(n, c, k)` | could it get there with k tries? | 8 |

   Check your progress any time with `make check M=13`. Your `grpo_loss` is compared with the course's PyTorch version, written from the DeepSeekMath paper the way `trl`'s `GRPOTrainer` computes it, to within 0.00001.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on groups of one, an advantage by hand, what β does, clipping with one update per batch, a hackable reward, and pass@k.

4. **Train with GRPO:**
   ```bash
   uv run python modules/m13_grpo/train.py
   ```
   1. The problems: `outputs/m13/problems.json`.
   2. **Before:** the model answers the 500 test problems (greedy), the first 100 eight times each at temperature 1.0 (for your `pass_at_k`), and the 285 MMLU questions.
   3. **GRPO:** 50 steps. Each step: 8 problems, 8 answers each at temperature 1.0 (at most 300 tokens). Your `reward`, then your `group_advantages`; groups whose answers all scored the same are skipped. The reference is the same model with the adapter switched off; your `grpo_loss` (β = 0.04) on 4 answers at a time, learning rate 1e-5. The adapter is saved (`outputs/m13/adapter`).
   4. **After:** the same tests, with the adapter loaded back from disk.
   5. Before vs after, with your M11 bootstrap: `outputs/m13/run.json`, `report.md`, and a line in `runs.jsonl`.

   About 15 minutes and about 15 GB. A rerun reuses the saved "before" replies (your exercises score them afresh each time). Stretch: `--beta 0` (no KL) and `--group 2` (groups of 2, 32 problems a step, so still 64 answers); they save to `outputs/m13/beta0/` and `group2/` and are not graded.

5. **Pass the checkpoint:** run `make check M=13`. M13 turns green when every exercise passes, your answers are right, and your latest `train.py` run, with your current code:
   - trained 50 steps, started with KL 0 (the model was its own reference), and the adapter loads back the same
   - **improved accuracy on the 500 test problems beyond noise** (the 95% interval of after minus before lies entirely above 0)
   - made nothing worse beyond noise: the `Answer:` format and MMLU
   - put every number inside its own interval, and peaked under **16 GB**

## What the reference run measured

500 test problems (pass@k on the first 100, 8 samples each), 285 MMLU questions. Each number the mean and its 95% interval; * = the interval of the difference leaves out 0.

| | before | after GRPO | after minus before |
|---|---|---|---|
| accuracy (greedy) | 73.6% (69.8–77.6) | 84.8% (81.8–88.0) | +11.2 pts (+7.6 to +14.6) * |
| `Answer:` format | 98.2% | 100% | +1.8 pts * |
| tokens per answer | 101 | 147 | +46 * |
| pass@1 (sampled) | 51.4% | 77.2% | +25.9 pts * |
| pass@8 | 87.0% | 94.0% | +7.0 pts * |
| MMLU | 62.1% | 61.4% | −0.7 pts (−2.1 to +0.7) |

Training: 612 seconds, 309 of them writing answers; 3200 answers written, 2048 in groups that differed. Reward 0.41 at step 1, 0.72 over the last 10 steps; mean KL 0.013. 2.2M adapter numbers (0.14% of the model). Peak 14.6 GB; the whole run 14 minutes.

In test runs during the build (the same settings, an earlier version of one problem template, three sampling seeds) the gain was +9.4, +10.2 and +11.6 points, every interval above 0. Expect your own run to land in that neighbourhood, not on 11.2 exactly.

Four things to read in it:

- **It worked, on problems it never saw.** +11 points of greedy accuracy, with format and MMLU no worse. No answer was ever written out for it: only "right" or "wrong".
- **It mostly sharpened.** pass@1 rose 26 points, pass@8 only 7: the model could already reach the right answer for 87% of problems if it tried 8 times. GRPO made it reach it reliably. RL on a small model mostly refines what is there (lesson section 8).
- **Answers got longer.** 101 → 147 tokens. Nobody asked for that: writing out each step simply led to more right answers, so it was rewarded. Before, on the chair-and-lamp problem above, the model wrote `21*16+22*7=442` and answered 258; after, it worked each product out on its own line and answered 210.
- **Without the KL the gain was smaller.** In the test runs during the build, `--beta 0` gave +5.2 points (+1.6 to +8.8). Here the pull back toward the starting model helped; on a different task it can cost. Groups of 2 (32 problems a step, the same 64 answers) gave +9.6: smaller groups, more problems, about the same. Your `--beta 0` and `--group 2` runs will differ by a few points: compare them with your own plain run.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **reinforcement learning (RL)** | Learning from tries and a score, not from written answers. | 0 |
| **verifiable reward** | A reward code can check exactly, like a final number. | 1 |
| **reward** | One number saying how good a reply was; here 1 or 0. | 1 |
| **group** | Several answers to the same problem, sampled. | 2 |
| **advantage** | How much better an answer did than its group's average, in standard deviations. | 3 |
| **policy** | RL's word for the model being trained. | 4 |
| **PPO** | Proximal policy optimization: RL with a clip and a value model. | 4 |
| **value model** | A second network that guesses the reward to expect. GRPO doesn't need one. | 4 |
| **GRPO** | Group relative policy optimization: PPO with the group's average instead of a value model. | 4 |
| **ratio** | How much more likely the model now finds a token than when it wrote it. | 5 |
| **clip** | Holding the ratio within 1 ± 0.2, so one batch can't push too far. | 5 |
| **KL penalty** | A charge for moving away from the reference model, weighted by β. | 5 |
| **reference model** | The starting model, frozen; here, the model with its adapter switched off. | 5 |
| **reward hacking** | The model scoring well by a loophole in the reward, not by doing the task. | 7 |
| **pass@k** | The chance at least one of k tries is right. | 8 |
| **sharpening** | Making an answer the model could sometimes reach come out reliably. | 8 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `re.compile(r"Answer:\s*\$?(-?\d[\d,]*)").findall(text)` | Every number after `Answer:`, as text. | Exercise 1. |
| `range(0, len(xs), size)` | The start of each group. | Exercise 3. |
| `x[:, None]` | Add an axis, so one number per row multiplies every column. | Exercise 5. |
| `mx.clip(x, low, high)`, `mx.minimum(a, b)` | Hold within bounds; elementwise smaller. | Exercise 5. |
| `(x * mask).sum(axis=1) / mask.sum(axis=1)` | The average over each row's real tokens. | Exercise 5. |
| `math.comb(n, k)` | "n choose k". | Exercise 6. |

## Stretch

- Run `--beta 0` and `--group 2` and compare accuracy, length and KL in their `report.md`. Run plain `train.py` again afterwards if you changed anything else.
- Change the reward to the "last number" reward from lesson section 7. Does training reward rise faster? Does test accuracy?
- Add a small penalty for answers over 200 tokens. Do answers shrink, and what happens to accuracy?
- Make the problems harder (three-digit numbers in `problems.py`). How does the share of groups that differ change?

## Stuck?

- `make hint M=13 EX=5` gives a nudge for exercise 5 (`EX=q2` for question 2).
- `make solution M=13 EX=5` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=13`, which also puts the lesson notebook back to unrun.
