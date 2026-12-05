"""M16's capstone.py: stages, caching, and the tiny end-to-end run."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m16_capstone"
GUIDED = MODULE / "data" / "expenses"
sys.path.insert(0, str(MODULE))

import capstone  # noqa: E402
import task as tasks  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402


def _mlx():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("MLX has no GPU here")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("outputs")
    mp.setenv("FTCOURSE_OUTPUTS", str(out))
    mp.setenv("FTCOURSE_SOLUTIONS", "1")
    yield out
    mp.undo()


def tiny_task(folder):
    """The task as capstone.py --tiny loads it (its outputs in <name>-tiny)."""
    return capstone.load_task(argparse.Namespace(task=str(folder), tiny=True))


def test_preflight_names_an_unwritten_exercise(monkeypatch):
    monkeypatch.delenv("FTCOURSE_SOLUTIONS", raising=False)
    ex = load_exercise(MODULE)  # the starter: nothing written
    with pytest.raises(capstone.MissingStep, match="Exercise 1: target"):
        capstone.preflight(ex, None)


def test_preflight_passes_with_solutions(monkeypatch):
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    t = tasks.load_task(GUIDED)
    capstone.preflight(load_exercise(MODULE), t.schema)
    capstone.preflight_training(load_exercise(capstone.M7_DIR), load_exercise(capstone.M10_DIR))
    capstone.preflight_scoring(load_exercise(capstone.M11_DIR))


def test_check_stage_stops_on_bad_data(env, tmp_path):
    folder = tmp_path / "expenses"
    shutil.copytree(GUIDED, folder)
    lines = (folder / "valid.jsonl").read_text().splitlines()
    row = json.loads(lines[2])
    row["gold"]["currency"] = "usd"
    lines[2] = json.dumps(row)
    (folder / "valid.jsonl").write_text("\n".join(lines) + "\n")
    ex = load_exercise(MODULE)
    with pytest.raises(capstone.MissingStep, match=r"valid.jsonl:3: currency"):
        capstone.stage_check(ex, tasks.load_task(folder))


def test_train_and_score_tiny(env):
    _mlx()
    t = tiny_task(GUIDED)
    info = capstone.train_run(t, "run1", tiny=True)
    out = capstone.outputs_dir("expenses-tiny")
    assert (out / "run1" / "adapter" / "adapters.safetensors").exists()
    assert info["data"] == "dated.jsonl" and info["steps"] == 4 and info["tiny"]
    assert info["lora"]["rank"] == 8 and info["lora"]["lr"] == 1e-4
    capstone.train_run(t, "run2", tiny=True)
    replies = {w: capstone.model_replies(t, w, tiny=True) for w in ("base", "run1", "run2")}
    assert all(len(r["replies"]) == 6 for r in replies.values())
    ex = load_exercise(MODULE)
    test_rows = capstone.test_rows(t, tiny=True)
    scores = {w: tasks.score_replies(ex, t, r["replies"], test_rows) for w, r in replies.items()}
    result = capstone.compare(load_exercise(capstone.M11_DIR), t, scores)
    assert set(result["differences"]) == {"run1 - base", "run2 - base", "run2 - run1"}


def test_second_run_reuses_and_changed_data_retrains(env, tmp_path):
    _mlx()
    t = tiny_task(GUIDED)
    calls = []

    def fake(stage, task, tiny, extra=None):
        calls.append((stage, extra))

    capstone.train_run(t, "run1", tiny=True, launch=fake)
    capstone.model_replies(t, "run1", tiny=True, launch=fake)
    assert calls == []
    folder = tmp_path / "expenses"
    shutil.copytree(GUIDED, folder)
    with (folder / "dated.jsonl").open("a") as f:
        f.write((GUIDED / "dated.jsonl").read_text().splitlines()[0] + "\n")
    changed = tiny_task(folder)
    capstone.train_run(changed, "run1", tiny=True, launch=fake)
    capstone.train_run(changed, "run2", tiny=True, launch=fake)
    capstone.model_replies(changed, "base", tiny=True, launch=fake)
    assert calls == [("train", ["--run", "run1"])]


BYO = ROOT / "tests" / "data" / "m16_byo"


def test_agree_uses_the_rows_gold_for_your_own_scorer():
    t = tasks.load_task(BYO)
    assert capstone.agree(None, t, "APPLE", "APPLE ", "APPLE")
    assert not capstone.agree(None, t, "APPLE", "nope", "APPLE")


def test_worse_than_base_names_the_slice():
    t = tasks.load_task(GUIDED)
    by = lambda seen, unseen: {"exact": {"all": 0.9, "seen": seen, "unseen": unseen}}  # noqa: E731
    result = {"models": {"base": {"slices": by(0.9, 0.93)}, "run1": {"slices": by(1.0, 0.89)},
                         "run2": {"slices": by(1.0, 0.99)}}}  # fmt: skip
    lines = capstone.worse_than_base(t, result)
    assert lines == ["run1 is worse than the base model on exact for the unseen slice: "
                     "89% vs 93%."]  # fmt: skip
    result["models"]["run1"]["slices"] = by(1.0, 0.92)
    assert capstone.worse_than_base(t, result) == []


def test_tiny_end_to_end(env, capsys):
    _mlx()
    assert capstone.main(["--tiny"]) == 0
    out = capstone.outputs_dir("expenses-tiny")
    for name in ("run.json", "report.md", "dataset_card.md", "writeup.md", "run1/config.json",
                 "run2/config.json", "export.json", "expenses-tiny-f16.gguf"):  # fmt: skip
        assert (out / name).exists(), name
    run = json.loads((out / "run.json").read_text())
    assert set(run["quants"]) == {"f16"} and run["export"]["file"] == "expenses-tiny-f16.gguf"
    assert run["tiny"] and run["ship"] == "run2" and run["n_test"] == 6
    assert run["serve"]["forced"]["valid"] == 1.0
    assert set(run["compare"]["differences"]) == {"run1 - base", "run2 - base", "run2 - run1"}
    report = (out / "report.md").read_text()
    assert "## By slice (slice)" in report and "| run2 |" in report and "NO: a real run" in report
    assert "make check M=16" in capsys.readouterr().out
    assert capstone.servers_left() == []


def test_existing_writeup_is_kept(env):
    _mlx()
    out = capstone.outputs_dir("expenses-tiny")
    (out / "writeup.md").write_text("mine")
    assert capstone.main(["--tiny"]) == 0
    assert (out / "writeup.md").read_text() == "mine"


def test_failure_while_serving_writes_no_run(env, monkeypatch):
    _mlx()
    out = capstone.outputs_dir("expenses-tiny")
    (out / "run.json").unlink(missing_ok=True)
    real = capstone.serve_stage

    def broken(*a, **k):
        def boom():
            raise KeyboardInterrupt

        return real(*a, **k, after_plain=boom)

    monkeypatch.setattr(capstone, "serve_stage", broken)
    with pytest.raises(KeyboardInterrupt):
        capstone.main(["--tiny"])
    assert not (out / "run.json").exists()
    assert capstone.servers_left() == []


def test_byo_tiny_run(env, capsys):
    _mlx()
    assert capstone.main(["--tiny", "--task", str(BYO)]) == 0
    out = capstone.outputs_dir("m16_byo-tiny")
    assert (out / "run.json").exists() and (out / "report.md").exists()
    printed = capsys.readouterr().out
    assert "isn't graded by make check" in printed
    assert "n/a  served with the schema forced" in printed
    assert not (capstone.outputs_dir("expenses-tiny") / "m16_byo").exists()


def test_unknown_ship_is_a_plain_message(env, capsys):
    assert capstone.main(["--tiny", "--ship", "run9"]) == 1
    assert "run9" in capsys.readouterr().out


def test_ship_the_smallest_file_that_agrees():
    def served(agreement, valid=1.0):
        return {"agreement": agreement, "forced": {"valid": valid, "exact": 0.9}}

    assert capstone.choose_file({"q4_k_m": served(0.84), "q8_0": served(0.95)}) == "q8_0"
    assert capstone.choose_file({"q4_k_m": served(0.93), "q8_0": served(0.95)}) == "q4_k_m"
    assert capstone.choose_file({"q4_k_m": served(0.95, 0.99), "q8_0": served(0.95)}) == "q8_0"
    assert capstone.choose_file({"q4_k_m": served(0.5), "q8_0": served(0.6)}) == "q8_0"
    no_schema = {"agreement": 0.95, "forced": None}
    assert capstone.choose_file({"q4_k_m": no_schema, "q8_0": no_schema}) == "q4_k_m"


def test_tiny_runs_have_their_own_folder(env):
    _mlx()
    real = capstone.outputs_dir("expenses")
    (real / "run.json").unlink(missing_ok=True)
    assert capstone.main(["--tiny"]) == 0
    assert not (real / "run.json").exists()
    assert (capstone.outputs_dir("expenses-tiny") / "run.json").exists()


def test_changing_another_m16_exercise_doesnt_retrain(monkeypatch):
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    t = tasks.load_task(GUIDED)
    before = capstone.train_key(t, "run1", tiny=True)
    real = capstone.exercises_sha256

    def other(module_dir=capstone.MODULE_DIR):
        return "changed" if module_dir == capstone.MODULE_DIR else real(module_dir)

    monkeypatch.setattr(capstone, "exercises_sha256", other)
    assert capstone.train_key(t, "run1", tiny=True) == before


def test_server_errors_are_a_plain_message(env, monkeypatch, capsys):
    _mlx()

    def down(*a, **k):
        raise ConnectionError("no server at http://127.0.0.1:1")

    monkeypatch.setattr(capstone, "serve_stage", down)
    assert capstone.main(["--tiny"]) == 1
    assert "no server at" in capsys.readouterr().out
