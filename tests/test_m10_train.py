"""M10's train.py: plain messages for the mistakes a learner makes, and the parts that must not hang.

Uses tiny models and temp folders only. Skipped where MLX isn't available.
"""

import importlib.util
import json
import sys

import pytest

from tests.conftest import REPO_ROOT

pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

M = REPO_ROOT / "modules" / "m10_sft"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def train():
    mod = _load(M / "train.py", "m10_train_under_test")
    if not mod.load_m07_train().HAS_MLX:
        pytest.skip("MLX needs an Apple-silicon Mac with a GPU")
    return mod


def test_no_m9_build_says_run_it(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    with pytest.raises(train.MissingStep, match="Run M9's build.py first"):
        train.m09_pairs()


def test_a_failed_m9_build_says_fix_it(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    m9 = tmp_path / "m09"
    m9.mkdir()
    for s in ("train", "val", "test"):
        (m9 / f"{s}.jsonl").write_text("")
    (m9 / "build.json").write_text(json.dumps({"validator_ok": False}))
    with pytest.raises(train.MissingStep, match="didn't pass validate.py"):
        train.m09_pairs()


def test_unwritten_exercise_is_caught_before_loading(train):
    m7 = train.load_m07_train()
    starter = _load(M / "starter" / "exercises.py", "m10_starter")
    m7_sol = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m07_s")
    with pytest.raises(NotImplementedError, match="Exercise 1: format_reply"):
        train.preflight(starter, m7_sol, m7)


def test_unwritten_m7_exercise_is_named(train):
    m7 = train.load_m07_train()
    sol = _load(M / "solutions" / "exercises.py", "m10_sol")
    m7_starter = _load(
        REPO_ROOT / "modules" / "m07_lora_tools" / "starter" / "exercises.py", "m7st"
    )
    with pytest.raises(NotImplementedError, match="Exercise 1"):
        train.preflight(sol, m7_starter, m7)


def test_report_without_rates_is_named(train):
    with pytest.raises(train.ExerciseError, match="exercise 6"):
        train.as_report({"format_rate": 1.0})


def test_a_reply_that_never_ends_stops_at_the_limit(train, tmp_path):
    """The base model may never write the end token: generation must stop, and say so."""
    from mlx_lm import load

    sys.path.insert(0, str(REPO_ROOT / "modules" / "m07_lora_tools"))
    from tiny_models import save_tiny_mlx_model

    model, _ = load(str(save_tiny_mlx_model(tmp_path / "tiny")))
    text = train.TinyChat()
    text.end_id = 127  # an id the tiny model will essentially never pick first
    replies = train.generate(model, text, [[5, 6, 7], [8, 9]], 5)
    assert len(replies) == 2
    assert all(r["stopped"] is False for r in replies), "Out of tokens is not a stop"


def test_packed_batches_keep_labels_lined_up(train):
    sol = _load(M / "solutions" / "exercises.py", "m10_sol_batches")
    import argparse

    chats = [
        sol.build_chat([{"jargon": f"We leverage thing {i}.", "plain": f"We use {i}."}], "S", [])
        for i in range(10)
    ]
    args = argparse.Namespace(no_packing=False, seed=0, tiny=True)
    batches, info = train.training_batches(sol, train.TinyChat(), chats, args)
    assert info["chats"] == 10 and info["rows"] < 10, "Packing should put several chats in a row"
    for ids, labels in batches:
        assert ids.shape == labels.shape
    args.no_packing = True
    _, plain = train.training_batches(sol, train.TinyChat(), chats, args)
    assert plain["rows"] == 10


# --- what the final review found ---


def test_a_pack_that_returns_no_rows_is_named_not_a_hang(train):
    import argparse

    sol = _load(M / "solutions" / "exercises.py", "m10_sol_empty_pack")
    sol.pack = lambda examples, max_len: []  # e.g. `return rows` indented into the loop, emptied
    chats = [sol.build_chat([{"jargon": "We leverage it.", "plain": "We use it."}], "S", [])]
    args = argparse.Namespace(no_packing=False, seed=0, tiny=True)
    with pytest.raises(train.ExerciseError, match="exercise 4"):
        train.training_batches(sol, train.TinyChat(), chats, args)


def test_preflight_checks_pack_keeps_examples(train):
    m7 = train.load_m07_train()
    m7_sol = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m7s2")
    sol = _load(M / "solutions" / "exercises.py", "m10_sol_pack_pf")
    sol.pack = lambda examples, max_len: [examples[0]]  # drops all but the first
    with pytest.raises(train.ExerciseError, match="exercise 4"):
        train.preflight(sol, m7_sol, m7)
