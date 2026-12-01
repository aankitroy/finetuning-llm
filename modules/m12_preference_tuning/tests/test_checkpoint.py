"""M12 checkpoint: preference tuning with DPO.

Run `uv run python modules/m12_preference_tuning/train.py` first, then `make check M=12`.
The exercise tests run in seconds and need nothing else.
"""

import math

import numpy as np
import pytest
import reference_losses as ref
import torch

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
