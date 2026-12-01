"""M12 checkpoint: preference tuning with DPO.

Run `uv run python modules/m12_preference_tuning/train.py` first, then `make check M=12`.
The exercise tests run in seconds and need nothing else.
"""

import hashlib
import json
import math
import os

import numpy as np
import pytest
import reference_losses as ref
import torch
from conftest import MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric

BUZZ = ["leverage", "synergy", "circle back"]
USER = "We will leverage our synergy and circle back."
REFERENCE = "We will work together and talk again later."


@pytest.fixture(scope="module")
def mx():
    return pytest.importorskip("mlx.core", reason="M12 trains with MLX, on Apple-silicon Macs only")


def reply(text, stopped=True):
    return {"text": text, "stopped": stopped}


# --- exercise 1 ---


def test_sequence_logprob_counts_reply_tokens_only(ex, mx):
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(2, 4, 3)).astype(np.float32)
    targets = np.array([[2, 0, 1, 2], [1, 1, 0, 0]])
    mask = np.array([[0, 1, 1, 0], [1, 1, 1, 1]])
    logp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    picked = np.take_along_axis(logp, targets[..., None], axis=-1)[..., 0]
    want = (picked * mask).sum(-1)
    got = np.array(ex.sequence_logprob(mx.array(logits), mx.array(targets), mx.array(mask)))
    assert got.shape == (2,), f"One number per row, please: got shape {got.shape}"
    assert np.allclose(got, want, atol=1e-5), (
        f"Sum of log_softmax at each target, where the mask is 1 only: want {want}, got {got}"
    )


# --- exercise 2 ---


def test_score_reply(ex):
    both = "Removed: leverage, synergy, circle back"
    perfect = ex.score_reply(reply(f"Plain: {REFERENCE}\n{both}"), REFERENCE, USER, BUZZ)
    assert perfect == pytest.approx(100.0), "The reference itself, with the right Removed line"
    plain = "We will leverage it together and talk again later."
    left = ex.score_reply(reply(f"Plain: {plain}\n{both}"), REFERENCE, USER, BUZZ)
    assert left == pytest.approx(ex.chrf(plain, REFERENCE) - ex.BUZZ_PENALTY), (
        "chrF minus BUZZ_PENALTY for each buzzword still in the rewrite"
    )
    wrong = ex.score_reply(reply(f"Plain: {REFERENCE}\nRemoved: synergy"), REFERENCE, USER, BUZZ)
    assert wrong == pytest.approx(100.0 - ex.REMOVED_PENALTY), (
        "The Removed line must list exactly the buzzwords in the user's text"
    )
    shuffled = f"Plain: {REFERENCE}\nRemoved: circle back, synergy, leverage"
    assert ex.score_reply(reply(shuffled), REFERENCE, USER, BUZZ) == pytest.approx(100.0), (
        "The order of the Removed words doesn't matter"
    )


@pytest.mark.parametrize(
    "r",
    [
        reply(REFERENCE),
        reply(f"Plain: {REFERENCE}"),
        reply(f"Plain: {REFERENCE}\nRemoved: leverage, synergy, circle back", stopped=False),
        reply(""),
    ],
)
def test_score_reply_unusable(ex, r):
    assert ex.score_reply(r, REFERENCE, USER, BUZZ) == ex.UNUSABLE, (
        "A reply that isn't in the two-line format, or never stopped, gets the lowest score"
    )


# --- exercise 3 ---


def test_make_pairs(ex):
    samples = {
        "p1": ["a", "b", "c", "d"],
        "p2": ["x", "x"],
        "p3": ["m", "n"],
        "p4": ["y", "y", "z"],
    }
    scores = {"p1": [50, 80, 20, 60], "p2": [30, 30], "p3": [50, 52], "p4": [90, 10, 50]}
    pairs = ex.make_pairs(samples, scores, min_gap=5)
    assert pairs == [
        {"prompt": "p1", "chosen": "b", "rejected": "c", "chosen_score": 80, "rejected_score": 20}
    ], (
        "Best vs worst per prompt; drop a prompt whose gap is under min_gap (p2, p3) or whose "
        f"best and worst are the same text (p4). Got {pairs}"
    )


# --- exercise 4 ---


def _random_logps(seed, n=16):
    rng = np.random.default_rng(seed)
    return [(rng.normal(size=n) * 20 - 60).astype(np.float32) for _ in range(4)]


@pytest.mark.parametrize("beta", [0.0, 0.1, 0.5])
def test_dpo_loss_matches_reference(ex, mx, beta):
    a = _random_logps(1)
    loss, cr, rr = ex.dpo_loss(*[mx.array(x) for x in a], beta)
    want, want_cr, want_rr = ref.dpo_loss(*[torch.tensor(x) for x in a], beta)
    assert abs(float(loss) - float(want)) < 1e-5, f"loss {float(loss)} vs {float(want)}"
    assert np.allclose(np.array(cr), want_cr.numpy(), atol=1e-5), "chosen rewards differ"
    assert np.allclose(np.array(rr), want_rr.numpy(), atol=1e-5), "rejected rewards differ"


def test_dpo_loss_starts_at_log2(ex, mx):
    pc, pr = mx.array([-40.0, -12.0]), mx.array([-35.0, -50.0])
    loss, cr, rr = ex.dpo_loss(pc, pr, pc, pr, 0.5)
    assert float(loss) == pytest.approx(math.log(2), abs=1e-6), (
        "When the policy is the reference (before any training), every pair's loss is log 2"
    )
    assert np.allclose(np.array(cr), 0) and np.allclose(np.array(rr), 0)


def test_dpo_loss_large_margins_stay_finite(ex, mx):
    zero = mx.array([0.0])
    good, _, _ = ex.dpo_loss(mx.array([1000.0]), zero, zero, zero, 1.0)
    bad, _, _ = ex.dpo_loss(mx.array([-1000.0]), zero, zero, zero, 1.0)
    assert float(good) == pytest.approx(0.0, abs=1e-6), "A huge right margin: loss near 0"
    assert float(bad) == pytest.approx(1000.0, rel=1e-4), (
        "A huge wrong margin: loss near 1000, not inf. Use logaddexp, not log(sigmoid(x))"
    )


def test_dpo_rewards_carry_no_gradient(ex, mx):
    a = [mx.array(x) for x in _random_logps(2, n=4)]

    def rewards(pc):
        _, cr, rr = ex.dpo_loss(pc, a[1], a[2], a[3], 0.5)
        return (cr + rr).sum()

    def loss(pc):
        return ex.dpo_loss(pc, a[1], a[2], a[3], 0.5)[0]

    assert np.allclose(np.array(mx.grad(rewards)(a[0])), 0), (
        "Wrap the rewards in mx.stop_gradient: they are for reading, not for training"
    )
    assert (np.array(mx.grad(loss)(a[0])) < 0).all(), (
        "Raising the chosen reply's log-probability must lower the loss"
    )


# --- exercise 5 ---


def test_preference_accuracy(ex):
    acc = ex.preference_accuracy([-10, -20, -5], [-12, -10, -5], [5, 10, 5], [4, 5, 5])
    assert acc == pytest.approx(1 / 3), (
        "Per token: -2 > -3 is right; -2 vs -2 and -1 vs -1 are ties, and ties count as wrong"
    )


def test_preference_accuracy_uses_length(ex):
    assert ex.preference_accuracy([-20], [-12], [10], [4]) == 1.0, (
        "-20 over 10 tokens (-2 each) beats -12 over 4 tokens (-3 each): divide by the length"
    )


# --- exercise 6 ---


@pytest.mark.parametrize("lam", [0.0, 0.1, 1.0])
def test_orpo_loss_matches_reference(ex, mx, lam):
    rng = np.random.default_rng(3)
    lens = [rng.integers(5, 30, size=16).astype(np.float32) for _ in range(2)]
    per_token = [rng.uniform(-3, -0.05, size=16).astype(np.float32) for _ in range(2)]
    lc, lr = per_token[0] * lens[0], per_token[1] * lens[1]
    got = ex.orpo_loss(mx.array(lc), mx.array(lr), mx.array(lens[0]), mx.array(lens[1]), lam)
    want = ref.orpo_loss(*[torch.tensor(x) for x in (lc, lr, lens[0], lens[1])], lam)
    assert abs(float(got) - float(want)) < 1e-5, f"ORPO loss {float(got)} vs {float(want)}"


def test_orpo_loss_near_certain_replies_stay_finite(ex, mx):
    n = mx.array([10.0])
    loss = ex.orpo_loss(mx.array([-1e-5]), mx.array([-2e-5]), n, n, 1.0)
    assert math.isfinite(float(loss)), "Log-probabilities near 0 must not give inf or nan"


# --- your run: train.py ---

MAX_PEAK_GB = 16
MMLU_N = 285
PASS_REWARD_ACCURACY = 0.60
NO_COST = ["format_rate", "stop_rate", "mmlu", "code_score"]


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), "No run yet. Run: uv run python modules/m12_preference_tuning/train.py"
    return json.loads(f.read_text())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_run_is_yours_and_current(outputs):
    r = _run(outputs)
    for key in ("final_loss", "win_rate", "peak_mem_gb", "tokens_per_sec", "trainable_pct"):
        report_metric(key, r[key])
    report_metric("reward_accuracy", r["after"]["reward_accuracy"])
    report_metric("code_win_rate", r["code_win_rate"]["value"])
    if os.environ.get("FTCOURSE_SOLUTIONS"):
        return
    assert not r["tiny"], "That was a --tiny run. Run train.py without --tiny."
    assert not r["used_solutions"], "That run used the reference solutions; use your own code."
    assert r["exercises_sha256"] == _sha(MODULE_DIR / "exercises.py"), (
        "exercises.py has changed since your last train.py run. Run it again (it reuses the "
        "saved rewrites, so it's quicker)."
    )
    m10 = outputs.parent / "m10" / "adapter" / "adapters.safetensors"
    assert m10.exists() and r["m10_adapter_sha256"] == _sha(m10), (
        "Your M10 adapter has changed since this run: M12 must start from the M10 model you "
        "have now. Run train.py again."
    )
    m9 = outputs.parent / "m09" / "train.jsonl"
    assert m9.exists() and r["m09_train_sha256"] == _sha(m9), (
        "Your M9 dataset has changed since this run. Run train.py again."
    )


def test_dpo_trained_and_reloads(outputs):
    r = _run(outputs)
    assert r["trainable"] > 0 and r["steps"] > 0, "No adapter was trained"
    assert r["reload_ok"], (
        f"The saved adapter, loaded back, gives different numbers (max difference "
        f"{r['reload_max_diff']}). Run train.py again; if it repeats, check sequence_logprob."
    )
    assert abs(r["first_loss"] - math.log(2)) < 1e-3, (
        f"The first step's loss was {r['first_loss']:.4f}, not log 2 = 0.6931. Before training "
        "the model is its own reference, so every margin is 0. Check dpo_loss (exercise 4) and "
        "sequence_logprob (exercise 1)."
    )


def test_dpo_learned_the_preferences(outputs):
    a = _run(outputs)["after"]
    assert a["dpo_loss"] < math.log(2), (
        f"On held-out pairs the DPO loss is {a['dpo_loss']:.3f}, no better than before training "
        "(0.693). The model didn't learn which rewrite is better."
    )
    assert a["reward_accuracy"] >= PASS_REWARD_ACCURACY, (
        f"On held-out pairs the model moved toward the better rewrite only "
        f"{100 * a['reward_accuracy']:.0f}% of the time; at least "
        f"{100 * PASS_REWARD_ACCURACY:.0f}% is needed (a coin flip is 50%). Check score_reply and "
        "make_pairs (exercises 2 and 3): are the chosen rewrites really the better ones?"
    )


def test_dpo_cost_nothing_visible(outputs):
    r = _run(outputs)
    for key in NO_COST:
        d = r["diffs"][key]
        assert d["high"] >= 0, (
            f"DPO made {key} worse than your M10 model, beyond noise: {d['diff']:+.3f} "
            f"({d['low']:+.3f} to {d['high']:+.3f}). Run without --beta (0.5), which keeps the "
            "model closer to M10."
        )
    if not r["tiny"]:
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
    for w in (r["code_win_rate"], r["judge"]["win_rate"]):
        assert w["low"] <= w["value"] <= w["high"]


@pytest.mark.optional_checkpoint
def test_orpo_run(outputs):
    f = outputs / "orpo" / "run.json"
    if not f.exists():
        pytest.skip("Optional: uv run python modules/m12_preference_tuning/train.py --orpo")
    r = json.loads(f.read_text())
    assert {"sft", "dpo", "orpo"} <= set(r["models"]), "The ORPO run compares three models"


# --- understanding ---

ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m12", qid)
    assert ok, message
