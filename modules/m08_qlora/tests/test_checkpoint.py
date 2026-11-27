"""M8 checkpoint: quantize by hand, convert a 7B model to 4 bits, and train QLoRA on it.

Run `uv run python modules/m08_qlora/prepare.py` and then `train.py` first, then
`make check M=08`.
"""

import json
import sys

import pytest
from conftest import ROOT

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
    assert not bool(mx.isnan(scales).any()), "A constant group must not give NaN: see step 6"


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
