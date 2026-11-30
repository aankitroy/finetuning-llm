"""M8 checkpoint: quantize by hand, convert a 7B model to 4 bits, and train QLoRA on it.

Run `uv run python modules/m08_qlora/prepare.py` and then `train.py` first, then
`make check M=08`.
"""

import hashlib
import json
import os
import sys
from pathlib import Path

import pytest
from conftest import MODULE_DIR, ROOT

from common.checkpoint import check_answer
from common.progress import report_metric

mx = pytest.importorskip("mlx.core", reason="M8 uses MLX, which runs only on Apple-silicon Macs")
sys.path.insert(0, str(ROOT / "modules" / "m07_lora_tools"))
from tiny_models import save_tiny_mlx_model  # noqa: E402


def _matrix():
    """Two rows, four groups of 8, with very different ranges: tiny, huge, negative, constant."""
    mx.random.seed(0)
    tiny = mx.random.uniform(-0.01, 0.01, (2, 8))
    huge = mx.random.uniform(-10.0, 10.0, (2, 8))
    neg = mx.random.uniform(-3.0, -2.0, (2, 8))
    const = mx.full((2, 8), 0.5)
    return mx.concatenate([tiny, huge, neg, const], axis=1)


# --- exercises 1 and 2 ---


def test_quantize(ex):
    w = _matrix()
    out = ex.quantize(w, 4, 8)
    assert isinstance(out, tuple) and len(out) == 3, "Return three things: codes, scales, biases"
    codes, scales, biases = out
    assert tuple(codes.shape) == (2, 32), (
        f"codes has one entry per weight: (2, 32), not {codes.shape}"
    )
    assert tuple(scales.shape) == (2, 4) and tuple(biases.shape) == (2, 4), (
        "One scale and one bias per group: 32 numbers per row in groups of 8 is (2, 4). "
        "Did you squeeze(-1) them?"
    )
    assert codes.dtype in (mx.uint8, mx.uint16, mx.uint32, mx.int32, mx.int64), (
        "Codes are whole numbers: .astype(mx.uint8)"
    )
    assert int(codes.min()) >= 0 and int(codes.max()) <= 15, "4 bits gives codes 0 to 15"
    assert int(codes.max()) == 15, "The largest number in each group should get the top code, 15"


def test_dequantize(ex):
    w = _matrix()
    codes, scales, biases = ex.quantize(w, 4, 8)
    back = ex.dequantize(codes, scales, biases, 8)
    assert tuple(back.shape) == (2, 32), "Give back the original shape"
    assert not bool(mx.isnan(back).any()), "No NaNs: a constant group comes back exactly"
    groups = w.reshape(2, 4, 8)
    err = mx.abs(back - w).reshape(2, 4, 8).max(axis=-1)
    step = (groups.max(axis=-1) - groups.min(axis=-1)) / 15  # each group's own level spacing
    allowed = step / 2 + 1e-5
    assert bool((err[:, 0] <= allowed[:, 0]).all()), (
        "The tiny-range group moved too much. Each group needs its own scale: with one scale "
        "for the whole row, small groups lose everything"
    )
    assert bool((err <= allowed).all()), (
        "Every number should end up within half a step (scale / 2) of where it started"
    )
    assert float(err[:, 3].max()) < 1e-6, "A constant group should come back exactly"


def test_matches_mlx_quantization(ex):
    mx.random.seed(1)
    w = mx.random.normal((4, 256))
    ours = ex.dequantize(*ex.quantize(w, 4, 64), 64)
    theirs = mx.dequantize(*mx.quantize(w, 64, 4), 64, 4)
    ours_err = float(mx.abs(ours - w).mean())
    theirs_err = float(mx.abs(theirs - w).mean())
    assert ours_err < 1.5 * theirs_err, (
        f"Your 4-bit round trip is off by {ours_err:.4f} on average; MLX's by {theirs_err:.4f}. "
        "They should be about the same"
    )


# --- exercises 3 and 4 ---


def test_bits_per_weight(ex):
    assert ex.bits_per_weight(4, 64) == pytest.approx(4.5), (
        "4 bits, plus a 16-bit scale and a 16-bit bias shared by 64 weights: 4 + 32/64 = 4.5"
    )
    assert ex.bits_per_weight(8, 64) == pytest.approx(8.5)
    assert ex.bits_per_weight(4, 32) == pytest.approx(5.0), "Smaller groups cost more extra bits"


def test_quantized_gb(ex):
    got = ex.quantized_gb(7_615_616_512, 4, 64)
    assert got == pytest.approx(4.284, abs=0.01), (
        f"7.6 billion weights x 4.5 bits / 8 bits per byte / 1e9 = about 4.28 GB, not {got}"
    )


# --- exercise 5 ---


def test_convert_to_4bit(ex, tmp_path):
    from mlx_lm import load

    src = save_tiny_mlx_model(tmp_path / "tiny")
    out = tmp_path / "tiny-4bit"
    ex.convert_to_4bit(str(src), str(out), 4, 32)
    config = json.loads((out / "config.json").read_text())
    q = config.get("quantization", {})
    assert q.get("bits") == 4 and q.get("group_size") == 32, (
        f"The saved config should say bits 4, group size 32; it says {q or 'nothing'}. "
        "Pass quantize=True, q_bits=bits and q_group_size=group_size"
    )
    model, _ = load(str(out))
    assert model(mx.array([[2, 5, 9]])).shape[-1] == 128, "The converted model should still run"


# --- the runs ---

MAX_PEAK_GB = 12.0  # training must fit in this much memory (gradient checkpointing: about 8.5)
LOSS_DROP = 1.0  # the held-out loss must fall at least this far below the untuned 4-bit model's
STYLE_GAIN = 3.0  # rewrites must score at least this much more chrF than the untuned model's
RELOAD_SHARE = 0.95  # the reloaded adapter must give the same reply for this share of prompts


def _json(outputs, name, command):
    f = outputs / name
    assert f.exists(), f"Nothing from {command} yet. Run: uv run python modules/m08_qlora/{command}"
    return json.loads(f.read_text())


def _own_code(s, what):
    if os.environ.get("FTCOURSE_SOLUTIONS"):
        return
    assert not s["tiny"], f"That {what} was a --tiny run. Run it without --tiny."
    assert not s.get("used_solutions"), (
        f"That {what} used the reference solutions. Run it again with your own code."
    )
    now = hashlib.sha256((MODULE_DIR / "exercises.py").read_bytes()).hexdigest()
    assert s.get("exercises_sha256") == now, (
        f"exercises.py has changed since your last {what}. Run it again, so it uses the code "
        "you're being checked on."
    )


def test_prepare_made_a_4bit_model_with_your_code(outputs):
    s = _json(outputs, "prepare.json", "prepare.py")
    assert s["bits"] == 4, f"prepare.json is from a {s['bits']}-bit run; run prepare.py (4 bits)"
    assert abs(s["size_gb"] - s["predicted_gb"]) <= 0.05 * s["size_gb"] + 1e-6, (
        f"Your exercise 4 predicted {s['predicted_gb']:.2f} GB but the model is "
        f"{s['size_gb']:.2f} GB on disk"
    )
    _own_code(s, "prepare.py run")


def test_qlora_run_beats_the_untuned_model_within_budget(outputs):
    s = _json(outputs, "run.json", "train.py")
    for key in ("final_loss", "peak_mem_gb", "tokens_per_sec", "trainable_pct"):
        report_metric(key, s[key])
    assert s["bits"] == 4, (
        f"That run trained on a {s['bits']}-bit model. M8 is QLoRA on the 4-bit one: run "
        "train.py without --model-dir"
    )
    prep = _json(outputs, "prepare.json", "prepare.py")
    same = Path(s["model_dir"]).resolve() == Path(prep["model_dir"]).resolve()
    assert same and (s["tiny"] or s["params"] > 7e9), (
        "That run didn't train the model your prepare.py made. Run train.py without "
        "--model-dir, after prepare.py"
    )
    assert s["grad_checkpoint"], (
        "That run had gradient checkpointing off. M8's budget expects it on: run train.py "
        "without --no-checkpointing"
    )
    need = round(RELOAD_SHARE * s["reload_total"])
    assert s["reload_matches"] >= need, (
        f"The adapter loaded back from disk gave the same reply for only {s['reload_matches']} "
        f"of {s['reload_total']} prompts: check your M7 load_mlx_adapter"
    )
    if s["tiny"]:
        assert s["heldout_after"] < s["heldout_before"], "The tiny run should still learn"
        return
    drop = s["heldout_before"] - s["heldout_after"]
    assert drop >= LOSS_DROP, (
        f"The held-out loss went from {s['heldout_before']:.3f} to {s['heldout_after']:.3f}; it "
        f"should fall by at least {LOSS_DROP:g}. Try the defaults: rank 8, alpha 16, "
        "learning rate 2e-4, 2 epochs"
    )
    gain = s["tuned"]["chrf"] - s["base"]["chrf"]
    assert gain >= STYLE_GAIN, (
        f"The rewrites scored chrF {s['tuned']['chrf']:.1f}, vs {s['base']['chrf']:.1f} before "
        f"training: they should be at least {STYLE_GAIN:g} points closer to the house style"
    )
    assert s["peak_mem_gb"] <= MAX_PEAK_GB, (
        f"Training peaked at {s['peak_mem_gb']:.1f} GB; the budget is {MAX_PEAK_GB:g} GB. Keep "
        "gradient checkpointing on (don't pass --no-checkpointing), and close the lesson notebook"
    )


def test_qlora_run_was_full_size_with_your_code(outputs):
    _own_code(_json(outputs, "run.json", "train.py"), "train.py run")


ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m08", qid)
    assert ok, message
