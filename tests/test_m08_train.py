"""M8's prepare.py and train.py: plain messages for the mistakes a learner makes.

Uses tiny models only. Skipped where MLX isn't available (it needs an Apple-silicon Mac).
"""

import importlib.util
import json

import pytest

from tests.conftest import REPO_ROOT

pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

M = REPO_ROOT / "modules" / "m08_qlora"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def train():
    mod = _load(M / "train.py", "m08_train_under_test")
    if not mod.load_m07_train().HAS_MLX:
        pytest.skip("MLX needs an Apple-silicon Mac with a GPU")
    return mod


def test_no_model_folder_says_run_prepare(train, tmp_path):
    with pytest.raises(train.ExerciseError, match="Run prepare.py first"):
        train.check_model_dir(tmp_path / "nothing-here")


def test_unquantized_model_folder_says_so(train, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    with pytest.raises(train.ExerciseError, match="isn't quantized"):
        train.check_model_dir(tmp_path)


def test_quantized_folder_passes(train, tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64}})
    )
    assert train.check_model_dir(tmp_path) == {"bits": 4, "group_size": 64}


def test_unwritten_m7_exercise_is_named_before_anything_loads(train):
    m7 = train.load_m07_train()
    ex8 = _load(M / "solutions" / "exercises.py", "m08_sol")
    ex7 = _load(
        REPO_ROOT / "modules" / "m07_lora_tools" / "starter" / "exercises.py", "m07_starter"
    )
    with pytest.raises(NotImplementedError, match="M7's Exercise 1"):
        train.preflight(ex8, ex7, m7)


def test_unwritten_m8_exercise_is_caught_by_preflight(train):
    m7 = train.load_m07_train()
    ex8 = _load(M / "starter" / "exercises.py", "m08_starter")
    ex7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m07_sol")
    with pytest.raises(NotImplementedError, match="Exercise 1: quantize"):
        train.preflight(ex8, ex7, m7)


def test_weight_count_sees_through_packing(train, tmp_path):
    import mlx.nn as nn

    layer = nn.Linear(64, 32, bias=False)
    plain = train.weight_count(layer)
    quantized = nn.QuantizedLinear.from_linear(layer, group_size=32, bits=4)
    assert plain == 64 * 32
    assert train.weight_count(quantized) == plain, (
        "a 4-bit layer still has 64 x 32 weights, even though it stores them packed"
    )


def test_prepare_refuses_a_conversion_that_is_not_quantized(tmp_path, monkeypatch, capsys):
    prepare = _load(M / "prepare.py", "m08_prepare_under_test")
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    sol = _load(M / "solutions" / "exercises.py", "m08_sol_for_prepare")

    def plain_copy(hf_path, out_dir, bits, group_size):  # forgets quantize=True
        from mlx_lm import convert

        convert(hf_path, out_dir)

    monkeypatch.setattr(sol, "convert_to_4bit", plain_copy)
    monkeypatch.setattr(prepare, "load_exercise", lambda _: sol)
    monkeypatch.setattr("sys.argv", ["prepare.py", "--tiny"])
    assert prepare.main() == 1
    assert "exercise 5" in capsys.readouterr().out
