# M12 · Preference tuning: DPO & ORPO

**Builds on M9, M10 and M11.** M10 taught your model to write *a* rewrite in the right format. This module teaches it which of two rewrites is *better*, using pairs it wrote itself. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** you write the pieces of **DPO** (Direct Preference Optimization): how likely a model finds a reply, a score that ranks rewrites, the (chosen, rejected) **pairs**, the DPO loss with its **β** and **implicit rewards**, and **preference accuracy**. Your loss is what trains the model. You also write **ORPO**, a loss that needs no **reference model**. Then one command, `train.py`, trains your M10 model with DPO and compares it with where it started, the M11 way.

**Time:** about 4 hours.

**Download:** none. The model is the base Qwen2.5-1.5B with your M10 adapter; the judge is your 4-bit 7B from M8.

**Memory:** `train.py` runs each heavy step in its own process; the reference run peaked at about 13 GB (training, and the ORPO run). The lesson peaks at about 12 GB. Close the lesson notebook (or restart its kernel) before you run `train.py`.

**Mac only for the runs:** MLX runs only on Apple-silicon Macs. Exercises 2, 3 and 5 run anywhere; 1, 4 and 6 need MLX.

**Builds on your runs and code:** `train.py` needs your M9 dataset (`outputs/m09/`), your M10 adapter (`outputs/m10/adapter`) and your M8 4-bit model (`outputs/m08/qwen7b-4bit`, the judge). It uses your M7 `load_mlx_adapter`, your M10 `assistant_mask`, and your M11 judge, bootstrap and MMLU exercises.

## The idea in one picture

```
your M10 model ──writes 4 rewrites per prompt──▶ your score_reply ranks them
                                                         │
                         best = chosen, worst = rejected ▼
  frozen M10 (the reference) ──▶ log-probs, once      pairs.jsonl
  M10 + a new adapter ──▶ log-probs every step ──▶ your dpo_loss ──▶ the adapter learns
```

DPO never writes anything during training and needs no separate **reward model**: it learns from fixed pairs with one loss.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M12's first step: a 4-minute narrated animation of the whole module, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m12_preference_tuning/lesson.ipynb
   ```

   | § | Section | You learn |
   |---|---|---|
   | 0 | One answer vs a better answer | what SFT can't teach |
   | 1 | RLHF in brief | reward models, PPO, and why it's expensive |
   | 2 | Your model's own variety | four rewrites of one sentence |
   | 3 | Scoring by code | ranking rewrites; you check ten pairs |
   | 4 | How likely is a reply? | log-probabilities; the reference model |
   | 5 | The DPO loss | the margin, by hand; what β does |
   | 6 | One DPO step | watch chosen and rejected move |
   | 7 | Implicit rewards | reward margin, reward accuracy, preference accuracy |
   | 8 | Did it get better? | SFT vs DPO, the judge, and its taste for length |
   | 9 | ORPO | one stage, no reference; the `trl` equivalents |
   | 10 | Your task | the exercises and the run |

2. **Do the exercises** in [`exercises.py`](exercises.py). Each one says in plain words what it is and lists numbered steps as comments.

   | # | You write | What it teaches | Lesson § |
   |---|---|---|---|
   | 1 | `sequence_logprob(logits, targets, mask)` | how likely a model finds a whole reply | 4 |
   | 2 | `score_reply(reply, reference, user_text, buzzwords)` | a preference you can check by code | 3 |
   | 3 | `make_pairs(samples, scores, min_gap)` | best vs worst, and why near-ties are dropped | 3 |
   | 4 | `dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta)` | the DPO objective and its rewards | 5 |
   | 5 | `preference_accuracy(...)` | does the model itself prefer the better rewrite? | 7 |
   | 6 | `orpo_loss(...)` | preference and training in one loss | 9 |

   Check your progress any time with `make check M=12`. Your `dpo_loss` and `orpo_loss` are compared with the course's PyTorch versions, written from the papers the way `trl` computes them, to within 0.00001.

3. **Answer the understanding checks** in [`answers.toml`](answers.toml): six questions on β, the reference model, DPO vs RLHF, why the judge stays out of training, reading a reward margin, and ORPO.

4. **Train with DPO:**
   ```bash
   uv run python modules/m12_preference_tuning/train.py
   ```
   1. Your M10 model writes 4 rewrites (temperature 0.7) for each of 700 prompts from your M9 train split, and for 150 held-out prompts (100 train prompts it never trains on, plus M9's 50 val).
   2. Your `score_reply` scores each one and your `make_pairs` keeps the best and the worst, if they're at least 5 points apart: `outputs/m12/pairs.jsonl` and `val_pairs.jsonl`. Read a few.
   3. A new adapter goes on the M10 model (fused). Before training the model is its own reference: every pair is measured once with your `sequence_logprob`. The first step's loss is exactly log 2 = 0.693.
   4. 150 steps of 4 pairs with your `dpo_loss`, β = 0.5, learning rate 5e-6. The adapter is saved (`outputs/m12/adapter`) and loaded back to check it.
   5. SFT and DPO each reply to 200 prompts (M5's 50 test sentences and the 150 held out) and answer the 285 MMLU questions; your 4-bit 7B judges each pair of rewrites twice, with the order swapped. Everything gets an interval with your M11 code.

   It writes `outputs/m12/run.json`, `report.md`, and a line in `runs.jsonl`. About 5 minutes the first time; a rerun reuses the saved rewrites. Optional: `--orpo` (ORPO from the base model, below) and `--beta 0.1` (watch DPO go wrong; run without it again before `make check`).

5. **Pass the checkpoint:** run `make check M=12`. M12 turns green when every exercise passes, your answers are right, and your latest `train.py` run, with your current code, M10 adapter and M9 data:
   - started at loss log 2 and loads back the same
   - on the held-out pairs: DPO loss below 0.693, and **reward accuracy of at least 60%** (a coin flip is 50%)
   - made nothing worse beyond noise: format, stops, MMLU, and the code score (the 95% interval of DPO minus SFT may not lie entirely below 0)
   - put every number inside its own interval, and peaked under **16 GB**

   DPO doesn't have to beat SFT on the judge. An honest "the judge can't tell" passes.

## What the reference run measured

On 200 prompts, each number the mean and its 95% interval; * = the interval of the difference leaves out 0.

| | SFT (M10) | DPO, β = 0.5 | DPO minus SFT |
|---|---|---|---|
| chrF | 63.3 (61.2–65.3) | 66.2 (64.4–68.1) | +2.9 (+1.5 to +4.4) * |
| no buzzwords left | 96% | 92% | −3.5 pts (−6.5 to −1.0) * |
| Removed line exact | 74% | 74% | +0.0 pts |
| format / stopped | 100% / 100% | 100% / 100% | +0.0 |
| words per rewrite | 14.7 | 16.0 | +1.2 * |
| code score | 60.2 | 62.8 | +2.5 (+1.0 to +4.0) * |
| MMLU | 62% | 62% | −0.7 pts (−2.1 to +0.7) |

676 training pairs, 149 held out. Held-out DPO loss 0.693 → 0.583, reward accuracy 70%. Training: 60 seconds, 3.4M adapter numbers (0.22% of the model). Judge: DPO wins 90% of the pairs it could decide (90 / 100 / 10), picking a position 48% of the time.

Four things to read in it:

- **DPO helped, a little, and not everywhere.** Closer to the reference rewrites (chrF +2.9), but slightly more buzzwords left. On M5's 50 test sentences alone the gain is inside the noise; it takes 200 prompts to see it. Preference tuning refines; it doesn't transform.
- **The textbook β made it worse.** With `--beta 0.1` the same pairs gave: buzzwords left +19.5 points, rewrites 2.4 words longer, code score −2.5 (−4.8 to −0.3). A small β lets the model drift far from M10. That run fails the checkpoint.
- **The judge liked the worse model too.** It preferred the β = 0.1 model 83% of the time, longer rewrites, buzzwords and all. Judges like length. Your code score caught what the judge missed, and the judge caught nothing the code score didn't: use both, trust neither alone.
- **Your preference_accuracy fell slightly** (74% → 72%) while reward accuracy rose to 70%. DPO moves each reply *relative to where it started*; a reply can become less likely in absolute terms and still be preferred more. Lesson section 7.

**ORPO** (`--orpo`), from the base model with no M10 and no reference, on the same pairs: 46 seconds of training, format 88%, chrF 60.8, Removed line exact 36%, code score 36.6. One stage gets close to M10 on the rewrite, but not on the format details, and well short of SFT followed by DPO.

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **preference pair** | A prompt with two replies: the better (chosen) and the worse (rejected). | 0 |
| **RLHF** | Reinforcement learning from human feedback: train a reward model, then the model against it. | 1 |
| **reward model** | A model that scores how good a reply is. DPO doesn't need one. | 1 |
| **PPO** | The reinforcement-learning method classic RLHF uses; the model writes replies while it trains. | 1 |
| **log-probability of a reply** | The sum of the log-probabilities of its tokens: how likely the model finds it. | 4 |
| **reference model** | The frozen starting model; DPO measures every move from it. | 4 |
| **DPO** | Direct Preference Optimization: one loss that raises the chosen reply relative to the rejected, from where the model started. | 5 |
| **β (beta)** | How much a move counts; a larger β keeps the model closer to the reference. | 5 |
| **implicit reward** | β times how far the model moved on a reply; DPO's reward model, hidden in the loss. | 7 |
| **reward accuracy** | How often the chosen reply's implicit reward beats the rejected one's. | 7 |
| **ORPO** | Odds Ratio Preference Optimization: training loss plus a preference term, no reference model. | 9 |
| **Goodhart's law** | A score you train on stops being a fair test. | 8 |
| **length bias** | A judge preferring longer answers. | 8 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `logits - mx.logsumexp(logits, axis=-1, keepdims=True)` | log-softmax: logits to log-probabilities. | Exercise 1. |
| `mx.take_along_axis(x, idx[..., None], axis=-1)[..., 0]` | Pick one number per position. | Exercise 1. |
| `max(range(len(s)), key=lambda i: s[i])` | The index of the biggest score. | Exercise 3. |
| `mx.logaddexp(0, -x)` | −log(sigmoid(x)), without overflow. | Exercises 4 and 6. |
| `mx.stop_gradient(x)` | The same numbers, with no gradient through them. | Exercise 4. |
| `mx.log1p(-mx.exp(lp))` | log(1 − p) from log p, accurately. | Exercise 6. |
| `nn.value_and_grad(model, loss_fn)` | The loss and its gradient for the trainable numbers. | `train.py` |

## Stretch

- Run `--beta 0.1` and `--beta 1.0`, and compare buzzwords left and length. Run plain `train.py` again afterwards.
- Change `BUZZ_PENALTY` to 25 so leftover buzzwords decide more pairs. Does DPO stop leaving them in?
- Make the pairs from the reference rewrite (chosen) and the worst sample (rejected). Is that still DPO, or closer to SFT?
- Judge with the length of each rewrite shown. Does the judge's taste change?

## Stuck?

- `make hint M=12 EX=4` gives a nudge for exercise 4 (`EX=q2` for question 2).
- `make solution M=12 EX=4` shows the reference answer for just that exercise.

Both are logged on your dashboard. Try for a while first. To redo the module from scratch, run `make reset M=12`, which also puts the lesson notebook back to unrun.
