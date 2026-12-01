# M12 · Preference tuning: DPO & ORPO Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Module M12: the learner's M10 model writes several rewrites per prompt, the learner's code score picks chosen/rejected pairs, and one command, `train.py`, trains a DPO LoRA on top of M10 with the learner's own `dpo_loss`, then compares SFT vs DPO the M11 way (code metrics with intervals, judge in both orders, MMLU).

**Architecture:** Same layout as M7–M11. Exercises are MLX/plain Python functions. `train.py` runs in stages, each heavy stage in its own subprocess so memory is freed: sample + score + pairs → reference log-probs → DPO training (hand-written MLX loop around the learner's loss) → test generations for SFT and DPO → the M11 judge → MMLU → `run.json`/`report.md`. `dpo_model.py` rebuilds the DPO model (base → M10 adapter → fuse → DPO adapter) for the reload check, the lesson, M13 and M14.

**Tech Stack:** mlx / mlx-lm 0.32.2 (`batch_generate`, LoRA layers, `linear_to_lora_layers`); Qwen2.5-1.5B (cached); the learner's M10 adapter, M9 build, M8 4-bit 7B judge, M11 exercises and MMLU subset; PyTorch only in the tests' reference losses. No new dependency, no download.

**Spec:** `docs/superpowers/specs/2026-12-01-m12-preference-tuning-design.md`

## Global Constraints
- Starting (SFT) model: `Qwen/Qwen2.5-1.5B` + the learner's `outputs/m10/adapter`, loaded with the learner's M7 `load_mlx_adapter`, fused in memory. New DPO LoRA: rank 8, scale 2.0, keys q/k/v/o + `model.embed_tokens` (M10's). Reference = fused SFT model with the DPO adapter off; its log-probs computed once and stored.
- System prompt and reply format: `reply_format.SYSTEM`, `parse_reply` (M10). Buzzwords: M5's list.
- Prompts: M9 train jargon (800) minus 100 held out with seed 0 → pair-building; held-out 100 + M9 val 50 → DPO val set; M5's 50 test sentences → final comparison. Greedy for test generations, max tokens as M10.
- Loss (exercise 4): `loss = mean(-logsigmoid(beta * ((pc - rc) - (pr - rr))))`, rewards `beta*(pc-rc)`, `beta*(pr-rr)` with `stop_gradient`. ORPO (exercise 6): `mean(nll_c / len_c) - lam * mean(logsigmoid(log_odds_c - log_odds_r))`, `log_odds = lp - log1p(-exp(lp))` on length-normalised `lp`. Tolerance vs the PyTorch reference: 1e-5.
- Comparison set: 200 prompts = M5's 50 test + the 150 DPO-val prompts (spec, spike decisions).
- Pass conditions (checkpoint): held-out implicit reward accuracy ≥ 0.60 and held-out DPO loss < log 2 (exercise 5 reported, not gated: see the spec, Task 3 change); format rate, stop rate and MMLU not worse than SFT beyond noise (paired 95% interval entirely below 0 fails). Code-score win rate and judge win rate reported with intervals, never gated.
- Memory: `train.py` peak ≤ 16 GB, lesson ≤ 12 GB; one model in memory at a time; nothing heavy in parallel (the user's Mac swapped hard during M11).
- Saved: `outputs/m12/adapter` (DPO LoRA only), `pairs.jsonl`, `ref_logps.json`, `generations/`, `judge/`, `run.json`, `report.md`, `runs.jsonl`. `run.json` records M10 adapter path + sha256 and M9 train sha256.
- Never touch the learner's `exercises.py`, `answers.toml`, `lesson.ipynb`, `.progress`, `outputs`; real runs use `FTCOURSE_OUTPUTS` (scratch) and `FTCOURSE_SOLUTIONS=1` or a scratch repo copy. Never run `make check`/`make doctor` at the real repo root. Beginner style as M1–M11.

## Review Focus
1. A sample that is empty, unparseable, or stopped at max tokens; or all K samples identical → `score_reply` gives the lowest score for unparseable, `make_pairs` drops identical/near-tie prompts; the loss never sees a pair whose chosen and rejected token ids are equal (test in Task 2 and Task 3).
2. Policy and reference log-probs computed over different tokens (different truncation, template or mask) → at step 0 with the adapter freshly initialised (B = 0), every pair's loss is exactly `log 2` and both rewards 0 (Task 3 test on the tiny model).
3. Stale cache: M10 retrained or M9 rebuilt after pairs/ref log-probs were saved → cache keys include M10 adapter sha256, M9 train sha256, K, T and the learner's `exercises.py` sha; changing the adapter file regenerates (Task 3 test).
4. A missing prerequisite (no M9 build, no M10 adapter, no M8 4-bit model, M11 exercises unwritten) → stops before loading any model with "run M10's train.py first" naming the module (Task 3 and Task 4 tests).
5. Large margins → `dpo_loss` stays finite (margin ±1000 gives loss ≈ 0 / ≈ 1000β·…, no inf/NaN) and `orpo_loss` with log-probs near 0 (`exp(lp) → 1`) stays finite (Task 2 test).

---

### Task 1: Spike (scratch only, no module commits)
Use the scratch outputs from M11's build (M9, M10, M8 runs) via `FTCOURSE_OUTPUTS`; scratch scripts only.
- [ ] Sampling: K ∈ {4, 6}, T ∈ {0.7, 1.0} on the 700 pair prompts with `batch_generate`; time, peak, score spread, pairs surviving min gap; also on the 150 val prompts.
- [ ] Code score penalties: per leftover buzzword and wrong `Removed:` line, sized so chrF, buzzwords and `Removed:` each decide a share of pairs (report shares).
- [ ] DPO: β ∈ {0.05, 0.1, 0.3}, lr ∈ {5e-6, 2e-5}, steps up to ~5 min; val preference accuracy SFT vs DPO, reward margin, peak, tokens/sec; test set: format, stop, MMLU, chrF, buzzword-free, Removed-exact, length, code-score win rate, judge win rate and position bias.
- [ ] `--orpo` from base: time, peak, format rate.
- [ ] Ledger below: chosen K, T, penalties, min gap, β, lr, steps, batch size, val accuracy threshold (comfortably below the measured value, as M10's), expected time and peak. **Gate:** if DPO doesn't clearly raise val preference accuracy over SFT, or costs format/stop/MMLU beyond noise at every setting, stop and bring the numbers to the user.

**Ledger:** in `.superpowers/sdd/2026-12-01-m12-preference-tuning/progress.md`; decisions copied into the spec's "Spike results and decisions". Constants: K=4, T=0.7, BUZZ_PENALTY=10, REMOVED_PENALTY=10, MIN_GAP=5, BETA=0.5, LR=5e-6, STEPS=150, PAIRS_PER_STEP=4.

### Task 2: Exercises and exercise tests
**Files:** `modules/m12_preference_tuning/{starter,solutions}/exercises.py`, root `exercises.py` (copy of starter), `tests/conftest.py`, `tests/reference_losses.py` (PyTorch, course-owned), `tests/test_checkpoint.py` (exercise part).
**Produces:**
- `sequence_logprob(logits, targets, mask) -> mx.array` (1): per-row sum of `log_softmax(logits)[target]` where mask is 1; shapes `(B, L, V)`, `(B, L)`, `(B, L)` → `(B,)`
- `score_reply(reply, reference, user_text, buzzwords) -> float` (2): `parse_reply` None → `-100.0`; else M5 `chrf(plain, reference)` − `BUZZ_PENALTY` × buzzwords left in plain − `REMOVED_PENALTY` if removed ≠ buzzwords found in `user_text` (sets, M10's rule); penalties are module constants from the ledger
- `make_pairs(samples, scores, min_gap) -> list[dict]` (3): per prompt, best vs worst; drop if gap < `min_gap` or best text == worst text; keys `prompt, chosen, rejected, chosen_score, rejected_score`; input `samples: dict[prompt, list[str]]`, `scores` same shape
- `dpo_loss(pol_chosen, pol_rejected, ref_chosen, ref_rejected, beta) -> tuple[mx.array, mx.array, mx.array]` (4)
- `preference_accuracy(chosen_logps, rejected_logps, chosen_lens, rejected_lens) -> float` (5): share with `c/len_c > r/len_r`, ties wrong
- `orpo_loss(nll_chosen, logp_chosen, logp_rejected, len_chosen, len_rejected, lam) -> mx.array` (6)
- [ ] Tests: `sequence_logprob` on a hand-built 1×4×3 example equals the hand sum over masked positions only; `score_reply` table (perfect reply = chrF 100; one buzzword left = 100 − penalty; wrong Removed; unparseable = −100); `make_pairs` drops ties and identical texts, picks best/worst; `dpo_loss` and `orpo_loss` vs `reference_losses.py` on seeded random inputs for β ∈ {0, 0.1, 0.5} within 1e-5; policy == reference → loss `log 2`, rewards 0; Review Focus 5; `preference_accuracy` ties count wrong; length-normalisation changes the answer on a crafted case.
- [ ] Starter fails 6/6, solutions pass. Commit.

### Task 3: `dpo_model.py` and `train.py` up to the saved adapter
**Files:** `modules/m12_preference_tuning/{dpo_model.py,train.py}`, `tests/test_m12_train.py`, `tests/test_module_solutions.py` (add `("m12_preference_tuning", [["train.py", "--tiny"]])`, MLX-only skip).
**Consumes:** Task 2 functions; M5 `chrf`, buzzwords, test data; M7 `load_mlx_adapter`, `tiny_mlx_dir`; M9 splits; M10 `reply_format`, `assistant_mask`, M10 adapter config.
**Produces:** `load_sft_model(tiny=False) -> (model, tokenizer)` (fused); `load_dpo_model(adapter_dir=None, tiny=False) -> (model, tokenizer)`; `train.py` stages `sample`, `pairs`, `ref`, `train` writing the files in Global Constraints.
- [ ] Preflight (Review Focus 4) before any model load. Each stage in a subprocess; outputs cached by key (Review Focus 3). Training: batch of pairs (size from ledger) concatenated chosen+rejected, M10's `assistant_mask` for reply tokens, the learner's `sequence_logprob` and `dpo_loss`, AdamW, val preference accuracy and reward margin logged before/after; save adapter + config; reload with `load_dpo_model` and check val log-probs match (max abs diff ≤ 1e-3).
- [ ] Tests: Review Focus 2 (step-0 loss = log 2 on tiny), 3, 4; Review Focus 1 (pair with equal token ids never reaches the loss); tiny end to end to the saved adapter; unwritten exercise caught before loading. Full run with solutions in scratch: time and peak against the ledger. Commit.

### Task 4: Evaluation stages and the report
**Files:** `train.py` (stages `eval`, `judge`, `mmlu`, `report`), `tests/test_m12_train.py`.
**Consumes:** M11's learner exercises (`judge_prompt`, `parse_verdict`, `combine_orders`, `bootstrap_ci`, `paired_difference`, `pick_letter`, `mmlu_prompt`) and its `data/mmlu.jsonl`; M11's generation/judging helpers where importable (reuse, don't copy).
- [ ] Greedy test generations for SFT and DPO; metrics per model with intervals: chrF, buzzword-free, Removed-exact, format, stop, mean reply length, code score; paired differences; code-score win rate with interval; judge in both orders (DPO as Rewrite 1 in `ab`) with W/T/L, win rate = W/(W+L) with interval, position-bias rate; MMLU both; pass-condition flags; `run.json` fields per the spec; `report.md`; append `runs.jsonl`. Print the table.
- [ ] Tests: tiny end to end through `report`; every metric `low ≤ value ≤ high`; missing M8 judge → Review Focus 4 message; judge order test (DPO is "a"). Full run in scratch; record numbers. Commit.

### Task 5: `--orpo`
- [ ] `train.py --orpo`: base model (no M10, no reference), new LoRA, same pairs, learner's `orpo_loss` with λ from the ledger; output to `outputs/m12/orpo/`; eval stage on its test replies (format, stop, chrF, code score) added to the report as an extra row. Test: tiny ORPO run end to end. Marked `optional_checkpoint`. Commit.

### Task 6: Checkpoint, answers, hints, module.toml, README, COURSE.md
- [ ] Run test: not tiny, own code (sha256), M10 adapter and M9 shas match the learner's current files, trainable > 0, steps as configured, pass conditions from Global Constraints, reload matches, every metric has an interval, peak ≤ 16 GB. `module.toml` metrics: `final_loss` (DPO val loss), `pref_accuracy`, `win_rate` (judge), `code_win_rate`, `peak_mem_gb`, `tokens_per_sec`, `trainable_pct`; `[next].why` rewritten to the new pass conditions. Six questions from the spec + `answer_hashes.json` (`make answer-hashes M=12`); hints per exercise and question; steps (video, lesson, exercises, answers, train, checkpoint); README with prerequisites and numbers from the run; COURSE.md M12 checkpoint line updated. Commit.

### Task 7: Lesson (sections 0–10 from the spec), executed top to bottom on cached scratch outputs, peak ≤ 12 GB, a few minutes; section 6 on Qwen2.5-0.5B-Instruct (M5's, cached). Starter copy identical except outputs cleared. Commit.

### Task 8: Video (~4 min, Kokoro `af_heart`, agent), stills checked. Commit.

### Task 9: Content tests (`tests/test_m12_content.py`), CHANGELOG, full suite (alone, nothing else heavy running), learner-style flow in a scratch repo copy (solutions for M0–M12, scratch outputs, checkpoint passes, real `.progress` untouched), independent review, fix pass.
