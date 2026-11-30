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
    with pytest.raises(train.MissingStep, match="Run prepare.py first"):
        train.check_model_dir(tmp_path / "nothing-here")


def test_unquantized_model_folder_says_so(train, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen2"}))
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "tokenizer_config.json").write_text("{}")
    with pytest.raises(train.ExerciseError, match="isn't quantized"):
        train.check_model_dir(tmp_path)


def test_quantized_folder_passes(train, tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps({"quantization": {"bits": 4, "group_size": 64}})
    )
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "tokenizer_config.json").write_text("{}")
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


def test_half_written_model_folder_says_run_prepare_again(train, tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"quantization": {"bits": 4}}))
    with pytest.raises(train.MissingStep, match="incomplete"):
        train.check_model_dir(tmp_path)


def test_prepare_refuses_a_conversion_that_is_not_quantized(train, tmp_path, monkeypatch, capsys):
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


# --- what the final review found ---


def _good_runs(folder, model_dir):
    """A prepare.json and run.json that pass, for the solutions, to break one thing at a time."""
    out = folder / "m08"
    out.mkdir(parents=True)
    sha = "x"
    prep = {
        "bits": 4,
        "group_size": 64,
        "size_gb": 4.284,
        "predicted_gb": 4.284,
        "model_dir": str(model_dir),
        "tiny": False,
        "used_solutions": True,
        "exercises_sha256": sha,
    }
    run = {
        "final_loss": 0.54,
        "peak_mem_gb": 8.5,
        "tokens_per_sec": 500.0,
        "trainable_pct": 0.066,
        "bits": 4,
        "reload_matches": 60,
        "reload_total": 60,
        "tiny": False,
        "heldout_before": 2.37,
        "heldout_after": 0.54,
        "base": {"chrf": 59.6},
        "tuned": {"chrf": 66.0},
        "grad_checkpoint": True,
        "model_dir": str(model_dir),
        "params": 7_615_616_512,
        "used_solutions": True,
        "exercises_sha256": sha,
    }
    return out, prep, run


def _check(outputs):
    import os
    import subprocess
    import sys

    env = {
        **os.environ,
        "FTCOURSE_SOLUTIONS": "1",
        "FTCOURSE_OUTPUTS": str(outputs),
        "PYTHONPATH": str(REPO_ROOT),
    }
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-k",
            "qlora_run",
            str(M / "tests"),
        ],
        env=env,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
    )


@pytest.mark.parametrize(
    "change, message",
    [
        ({"grad_checkpoint": False}, "gradient checkpointing"),
        ({"model_dir": "/somewhere/else"}, "the model your prepare.py made"),
        ({"params": 1_543_714_304}, "the model your prepare.py made"),
    ],
    ids=["no-checkpointing", "other-folder", "smaller-model"],
)
def test_checkpoint_catches_runs_that_skip_the_work(train, tmp_path, change, message):
    out, prep, run = _good_runs(tmp_path, tmp_path / "m08" / "qwen7b-4bit")
    (out / "prepare.json").write_text(json.dumps(prep))
    (out / "run.json").write_text(json.dumps(run))
    assert _check(tmp_path).returncode == 0, "the untouched runs should pass"
    (out / "run.json").write_text(json.dumps(run | change))
    result = _check(tmp_path)
    assert result.returncode != 0 and message in result.stdout, result.stdout[-1500:]


def test_m8_exercise_bugs_are_named_m8(train, tmp_path):
    m7 = train.load_m07_train()
    bad = tmp_path / "m08_qlora" / "exercises.py"
    bad.parent.mkdir()
    bad.write_text("def quantize(w, bits, group_size):\n    return 1 / 0\n")
    ex = _load(bad, "m08_bad")
    with pytest.raises(ZeroDivisionError) as info:
        ex.quantize(None, 4, 64)
    assert "your M8 quantize" in m7.where(info.value)
    assert "make check M=08" in m7.check_hint(info.value)


def test_explain_names_the_model_it_was_given(train, capsys):
    m7 = train.load_m07_train()
    assert m7.explain(OSError("disk full"), model="Qwen/Qwen2.5-7B-Instruct", size="15 GB") == 1
    out = capsys.readouterr().out
    assert "Qwen2.5-7B-Instruct" in out and "1.5B" not in out


def test_preflight_wants_numbers_from_exercises_3_and_4(train):
    prepare = _load(M / "prepare.py", "m08_prepare_numbers")
    sol = _load(M / "solutions" / "exercises.py", "m08_sol_numbers")
    sol.quantized_gb = lambda *_: None  # forgot to return
    with pytest.raises(prepare.ExerciseError, match="exercise 4"):
        prepare.preflight(sol)
    sol = _load(M / "solutions" / "exercises.py", "m08_sol_numbers2")
    sol.bits_per_weight = lambda *_: None
    with pytest.raises(prepare.ExerciseError, match="exercise 3"):
        prepare.preflight(sol)


def test_prepare_says_when_convert_wrote_nothing(train, tmp_path, monkeypatch, capsys):
    prepare = _load(M / "prepare.py", "m08_prepare_nothing")
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    sol = _load(M / "solutions" / "exercises.py", "m08_sol_nothing")
    monkeypatch.setattr(sol, "convert_to_4bit", lambda *_: None)
    monkeypatch.setattr(prepare, "load_exercise", lambda _: sol)
    monkeypatch.setattr("sys.argv", ["prepare.py", "--tiny"])
    assert prepare.main() == 1
    assert "didn't write a model" in capsys.readouterr().out
