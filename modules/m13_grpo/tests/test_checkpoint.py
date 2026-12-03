"""M13 checkpoint: RL with verifiable rewards (GRPO).

Run `uv run python modules/m13_grpo/train.py` first, then `make check M=13`.
The exercise tests run in seconds and need nothing else.
"""

import hashlib
import json
import math
import os

import numpy as np
import problems
import pytest
import reference_losses as ref
import torch
from conftest import MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric


@pytest.fixture(scope="module")
def mx():
    return pytest.importorskip("mlx.core", reason="M13 trains with MLX, on Apple-silicon Macs only")


# --- the problems (course-owned, checked here so a broken split never reaches a run) ---


def test_problems_split_never_shares_a_question():
    train, test = problems.make_splits(400, 100)
    assert len(train) == 400 and len(test) == 100
    assert not {p["question"] for p in train} & {p["question"] for p in test}
    assert all(isinstance(p["answer"], int) and p["answer"] >= 0 for p in train + test)
    assert problems.make_problems(20, 5) == problems.make_problems(20, 5), "same seed, same set"


# --- exercise 1 ---


@pytest.mark.parametrize(
    "text, want",
    [
        ("3 * 4 = 12\nAnswer: 12", 12),
        ("Answer: 7\nOops, let me redo it.\nAnswer: 9", 9),
        ("The total is 1,234.\nAnswer: 1,234", 1234),
        ("Answer: $45", 45),
        ("Answer: -3", -3),
        ("Answer: 42.", 42),
        ("The answer is \\boxed{12}", None),
        ("Answer: twelve", None),
        ("", None),
    ],
)
def test_extract_answer(ex, text, want):
    got = ex.extract_answer(text)
    assert got == want, f"extract_answer({text!r}) should be {want!r}, got {got!r}"


# --- exercise 2 ---


def test_reward(ex):
    assert ex.reward("2 + 2 = 4\nAnswer: 4", 4, True) == 1.0
    assert ex.reward("Answer: 5", 4, True) == 0.0, "a wrong answer earns nothing"
    assert ex.reward("Answer: 4", 4, False) == 0.0, (
        "a reply that never stopped (it hit the token limit) earns nothing, even if right"
    )
    assert ex.reward("It is 4.", 4, True) == 0.0, "no 'Answer:' line, no reward"


# --- exercise 3 ---


def test_group_advantages(ex):
    # group 1: mean 0.25, std 0.433; group 2: mean 0.75, std 0.433
    got = ex.group_advantages([1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 4)
    want = [1.7317, -0.5772, -0.5772, -0.5772, -1.7317, 0.5772, 0.5772, 0.5772]
    assert np.allclose(got, want, atol=1e-3), (
        f"Each group of 4 on its own: (reward - group mean) / (group std + eps). Got {got}"
    )


@pytest.mark.parametrize(
    "rewards, size", [([1.0, 1.0, 1.0, 1.0], 4), ([0.0, 0.0, 0.0, 0.0], 2), ([1.0, 0.0, 1.0], 1)]
)
def test_group_advantages_equal_rewards_give_zero(ex, rewards, size):
    got = ex.group_advantages(rewards, size)
    assert len(got) == len(rewards)
    assert all(a == 0 for a in got) and not any(math.isnan(a) for a in got), (
        f"A group whose rewards are all equal has nothing to learn from: zeros. Got {got}"
    )


# --- exercise 4 ---


def test_kl_estimate(ex, mx):
    rng = np.random.default_rng(0)
    lp = (rng.normal(size=(3, 5)) - 2).astype(np.float32)
    rf = (rng.normal(size=(3, 5)) - 2).astype(np.float32)
    got = np.array(ex.kl_estimate(mx.array(lp), mx.array(rf)))
    want = np.exp(rf - lp) - (rf - lp) - 1
    assert got.shape == (3, 5), "one number per token"
    assert np.allclose(got, want, atol=1e-5)
    assert (got >= -1e-6).all(), "never negative"
    same = np.array(ex.kl_estimate(mx.array(lp), mx.array(lp)))
    assert np.allclose(same, 0), "0 where the model and the reference agree"


# --- exercise 5 ---


def _loss_inputs(seed, spread):
    rng = np.random.default_rng(seed)
    b, t = 6, 9
    logp = (rng.normal(size=(b, t)) - 2).astype(np.float32)
    old = (logp + rng.normal(size=(b, t)) * spread).astype(np.float32)
    refp = (logp + rng.normal(size=(b, t)) * 0.3).astype(np.float32)
    adv = rng.normal(size=b).astype(np.float32)
    mask = (rng.random(size=(b, t)) > 0.3).astype(np.float32)
    mask[:, 0] = 1
    return logp, old, refp, adv, mask


@pytest.mark.parametrize("beta", [0.0, 0.04])
@pytest.mark.parametrize("spread", [0.0, 0.5])  # 0.5: many ratios outside the clip
def test_grpo_loss_matches_reference(ex, mx, beta, spread):
    a = _loss_inputs(1, spread)
    loss, kl, clip = ex.grpo_loss(*[mx.array(x) for x in a], beta)
    want, want_kl, want_clip = ref.grpo_loss(*[torch.tensor(x) for x in a], beta)
    assert abs(float(loss) - float(want)) < 1e-5, f"loss {float(loss)} vs {float(want)}"
    assert abs(float(kl) - float(want_kl)) < 1e-5, f"mean KL {float(kl)} vs {float(want_kl)}"
    assert abs(float(clip) - float(want_clip)) < 1e-5, f"clip {float(clip)} vs {float(want_clip)}"


def test_grpo_loss_one_update_never_clips(ex, mx):
    logp, _, refp, adv, mask = _loss_inputs(2, 0.0)
    loss, kl, clip = ex.grpo_loss(*[mx.array(x) for x in (logp, logp, refp, adv, mask)], 0.04)
    assert float(clip) == 0.0, "when old_logp is logp the ratio is 1: nothing is clipped"


def test_grpo_loss_ignores_masked_tokens(ex, mx):
    logp, old, refp, adv, mask = _loss_inputs(3, 0.5)
    noisy = logp.copy()
    noisy[mask == 0] = 50.0  # padding: must not change anything
    a, _, _ = ex.grpo_loss(*[mx.array(x) for x in (logp, old, refp, adv, mask)], 0.04)
    b, _, _ = ex.grpo_loss(*[mx.array(x) for x in (noisy, old, refp, adv, mask)], 0.04)
    assert abs(float(a) - float(b)) < 1e-5, "tokens where mask is 0 (prompt, padding) don't count"


# --- exercise 6 ---


@pytest.mark.parametrize(
    "n, c, k, want",
    [(8, 0, 1, 0.0), (8, 8, 1, 1.0), (8, 2, 1, 0.25), (8, 2, 8, 1.0), (8, 1, 2, 0.25),
     (10, 3, 5, 1 - math.comb(7, 5) / math.comb(10, 5)), (4, 3, 2, 1.0)],
)  # fmt: skip
def test_pass_at_k(ex, n, c, k, want):
    got = ex.pass_at_k(n, c, k)
    assert got == pytest.approx(want), f"pass_at_k({n}, {c}, {k}) should be {want}, got {got}"


# --- your train.py run ---

MAX_PEAK_GB = 16
MMLU_N = 285
N_TEST = 500
STEPS = 50
NO_COST = ["format_rate", "mmlu"]


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), "No run yet. Run: uv run python modules/m13_grpo/train.py"
    return json.loads(f.read_text())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_run_is_yours_and_current(outputs):
    r = _run(outputs)
    for key in ("accuracy", "accuracy_gain", "mean_reward", "mean_kl", "peak_mem_gb",
                "tokens_per_sec", "trainable_pct"):  # fmt: skip
        report_metric(key, r[key])
    if os.environ.get("FTCOURSE_SOLUTIONS"):
        return
    assert not r["tiny"], "That was a --tiny run. Run train.py without --tiny."
    assert not r["used_solutions"], "That run used the reference solutions; use your own code."
    assert r["exercises_sha256"] == _sha(MODULE_DIR / "exercises.py"), (
        "exercises.py has changed since your last train.py run. Run it again (it reuses the "
        "saved 'before' replies, so it's quicker)."
    )
    problems_file = outputs / "problems.json"
    assert problems_file.exists() and r["problems_sha256"] == _sha(problems_file), (
        "outputs/m13/problems.json has changed since this run. Run train.py again."
    )


def test_grpo_trained_and_reloads(outputs):
    r = _run(outputs)
    assert r["trainable"] > 0 and r["steps"] > 0, "No adapter was trained"
    if not r["tiny"]:
        assert r["steps"] == STEPS, f"{STEPS} steps, not {r['steps']}: run train.py as it is"
    assert r["first_kl"] < 1e-4, (
        f"At the first step the KL to the reference was {r['first_kl']}, not 0. Before training "
        "the model is its own reference. Check kl_estimate (exercise 4) and grpo_loss (5)."
    )
    assert r["reload_ok"], (
        f"The saved adapter, loaded back, gives different numbers (max difference "
        f"{r['reload_max_diff']}). Run train.py again."
    )


def test_grpo_improved_held_out_accuracy(outputs):
    r = _run(outputs)
    if r["tiny"]:
        pytest.skip("a --tiny run checks the pipeline, not the numbers")
    d = r["diffs"]["accuracy"]
    assert d["low"] > 0, (
        f"Accuracy on the {r['n_test']} test problems changed by {100 * d['diff']:+.1f} points "
        f"({100 * d['low']:+.1f} to {100 * d['high']:+.1f}): not clearly better. Check reward "
        "and group_advantages (exercises 2 and 3): do right answers get positive advantages?"
    )


def test_grpo_cost_nothing_visible(outputs):
    r = _run(outputs)
    for key in NO_COST:
        d = r["diffs"][key]
        assert d["high"] >= 0, (
            f"GRPO made {key} worse beyond noise: {d['diff']:+.3f} ({d['low']:+.3f} to "
            f"{d['high']:+.3f}). Run without --beta, which keeps the model near where it started."
        )
    if not r["tiny"]:
        assert r["n_test"] == N_TEST, f"All {N_TEST} test problems, not {r['n_test']}"
        assert r["mmlu_n"] == MMLU_N, f"All {MMLU_N} MMLU questions, not {r['mmlu_n']}"
        assert r["peak_mem_gb"] <= MAX_PEAK_GB, (
            f"A step peaked at {r['peak_mem_gb']:.1f} GB; the budget is {MAX_PEAK_GB} GB. Close "
            "the lesson notebook and other big apps, then run train.py again."
        )


def test_every_number_has_an_interval(outputs):
    r = _run(outputs)
    for model, metrics in r["models"].items():
        for name, m in metrics.items():
            assert m["low"] <= m["value"] <= m["high"], (
                f"{model} {name}: {m['value']} is outside its interval. Check your M11 bootstrap_ci"
            )
    for name, d in r["diffs"].items():
        assert d["low"] - 1e-9 <= d["diff"] <= d["high"] + 1e-9, (
            f"{name}: the difference is outside its interval. Check your M11 paired_difference"
        )


@pytest.mark.optional_checkpoint
def test_stretch_runs(outputs):
    found = sorted(outputs.glob("*/run.json"))
    if not found:
        pytest.skip("Optional: uv run python modules/m13_grpo/train.py --beta 0 (or --group 2)")
    for f in found:
        r = json.loads(f.read_text())
        assert "accuracy" in r["diffs"], f"{f} is incomplete; run that stretch again"


# --- understanding ---

ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m13", qid)
    assert ok, message
