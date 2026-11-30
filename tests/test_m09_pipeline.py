"""M9's build.py, validate.py and train.py: plain messages for the mistakes a learner makes.

Uses the reference solutions and temp folders only. The MLX parts skip where MLX can't run.
"""

import importlib.util
import json
import shutil
import subprocess
import sys

import pytest

from tests.conftest import REPO_ROOT

pytest.importorskip("numpy")

M = REPO_ROOT / "modules" / "m09_data"
M5_DATA = REPO_ROOT / "modules" / "m05_full_finetune" / "data"
SYSTEM = "Rewrite the user's text in plain English. Reply with the rewrite only."


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def validate():
    return _load(M / "validate.py", "m09_validate_under_test")


def _chat(user, answer, system=SYSTEM):
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user},
        {"role": "assistant", "content": answer},
    ]
    return {"messages": msgs}


def _pairs(name):
    return [json.loads(line) for line in (M5_DATA / f"{name}.jsonl").open()]


def _write(folder, train=None, val=None, test=None):
    """A dataset that passes: M5's train, val and test as chats. Override any split."""
    folder.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": train
        if train is not None
        else [_chat(p["jargon"], p["plain"]) for p in _pairs("train")],
        "val": val if val is not None else [_chat(p["jargon"], p["plain"]) for p in _pairs("val")],
        "test": test
        if test is not None
        else [_chat(p["jargon"], p["plain"]) for p in _pairs("test")],
    }
    for name, rows in splits.items():
        (folder / f"{name}.jsonl").write_text(
            "".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows)
        )


def _train_with(*extra):
    return [_chat(p["jargon"], p["plain"]) for p in _pairs("train")] + list(extra)


def test_clean_dataset_passes(validate, tmp_path):
    _write(tmp_path)
    problems, stats = validate.validate(tmp_path)
    assert problems == [], problems
    assert stats["train"] == 400 and stats["test"] == 50


def test_multi_turn_chats_are_fine(validate, tmp_path):
    two_turns = {
        "messages": [
            {"role": "user", "content": _pairs("train")[0]["jargon"]},
            {"role": "assistant", "content": _pairs("train")[0]["plain"]},
            {"role": "user", "content": _pairs("train")[1]["jargon"]},
            {"role": "assistant", "content": _pairs("train")[1]["plain"]},
        ]
    }
    _write(tmp_path, train=[two_turns] + _train_with()[2:])
    assert validate.validate(tmp_path)[0] == [], "M10's multi-turn chats must pass the schema"


@pytest.mark.parametrize(
    "bad, reason",
    [
        ("not json", "not valid JSON"),
        (json.dumps({"text": "a"}), 'not {"messages"'),
        (json.dumps(_chat("We will leverage synergies to win big this quarter.", "")), "no text"),
        (
            json.dumps({"messages": [{"role": "user", "content": "a b c d e f g h"}]}),
            "end with an assistant",
        ),
        (
            json.dumps(
                {
                    "messages": [
                        {"role": "assistant", "content": "a b c d"},
                        {"role": "assistant", "content": "a b c d"},
                    ]
                }
            ),
            "take turns",
        ),
    ],
    ids=["bad-json", "no-messages", "empty-answer", "no-answer", "wrong-order"],
)
def test_schema_problems_are_named(validate, tmp_path, bad, reason):
    _write(tmp_path, train=_train_with(bad))
    problems, _ = validate.validate(tmp_path)
    assert any(reason in p and "train.jsonl line 401" in p for p in problems), problems


def test_leaks_are_caught_on_either_side(validate, tmp_path):
    t = _pairs("test")
    edited = t[0]["jargon"].replace(" the ", " our ", 1)
    other = "The printer on floor two is broken again, so please use the one on floor three."
    _write(
        tmp_path,
        train=_train_with(
            _chat(edited, "Something else, said plainly here."), _chat(other, t[1]["plain"])
        ),
    )
    problems, _ = validate.validate(tmp_path)
    leaks = [p for p in problems if "nearly matches test.jsonl" in p]
    assert any("line 401: its prompt" in p for p in leaks), problems
    assert any("line 402: its answer" in p for p in leaks), problems


def test_duplicates_and_lengths_are_caught(validate, tmp_path):
    p = _pairs("train")
    long_prompt = " ".join(x["jargon"] for x in p[:4])
    _write(
        tmp_path,
        train=_train_with(
            _chat(p[0]["jargon"].upper(), p[0]["plain"]),
            _chat(p[1]["jargon"].replace(" the ", " our ", 1), p[1]["plain"]),
            _chat(long_prompt, p[2]["plain"]),
        ),
    )
    problems, stats = validate.validate(tmp_path)
    assert any("line 401: the same prompt as line 1" in x for x in problems), problems
    assert any("line 402: nearly the same prompt as line 2" in x for x in problems), problems
    assert any("line 403: the prompt has" in x for x in problems), problems
    assert set(stats["problems"]) == {"duplicate", "length"}


def test_answers_much_shorter_than_tests_are_flagged(validate, tmp_path):
    short = [_chat(p["jargon"], " ".join(p["plain"].split()[:5])) for p in _pairs("train")]
    _write(tmp_path, train=short)
    problems, _ = validate.validate(tmp_path)
    assert any("middle training answer" in p for p in problems), problems


def test_missing_split_is_named(validate, tmp_path):
    _write(tmp_path)
    (tmp_path / "val.jsonl").unlink()
    assert any("val.jsonl is missing" in p for p in validate.validate(tmp_path)[0])


def test_build_without_synthetic_uses_the_dump_alone(tmp_path):
    env = {
        "FTCOURSE_SOLUTIONS": "1",
        "FTCOURSE_OUTPUTS": str(tmp_path),
        "PYTHONPATH": str(REPO_ROOT),
    }
    run = subprocess.run(
        [sys.executable, str(M / "build.py")], env={**_env(), **env}, capture_output=True, text=True
    )
    assert run.returncode == 0, run.stdout + run.stderr
    assert "run generate.py" in run.stdout
    s = json.loads((tmp_path / "m09" / "build.json").read_text())
    assert s["examples"] == 400 and s["synthetic_kept"] == 0 and s["validator_ok"]
    assert (tmp_path / "m09" / "README.md").read_text().startswith("# M9 dataset")


def test_build_caps_synthetic_per_real(tmp_path):
    syn = tmp_path / "m09"
    syn.mkdir(parents=True)
    good = [json.loads(line) for line in (M / "data" / "unlicensed_pairs.jsonl").open()]
    lines = [json.dumps(r | {"source": "synthetic", "license": "CC-BY-4.0"}) for r in good]
    (syn / "synthetic_raw.jsonl").write_text("\n".join(lines) + "\n")
    env = {
        "FTCOURSE_SOLUTIONS": "1",
        "FTCOURSE_OUTPUTS": str(tmp_path),
        "PYTHONPATH": str(REPO_ROOT),
    }
    run = subprocess.run(
        [sys.executable, str(M / "build.py"), "--synthetic-per-real", "0.05"],
        env={**_env(), **env},
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stdout + run.stderr
    s = json.loads((syn / "build.json").read_text())
    assert s["real_kept"] == 400 and s["synthetic_kept"] == 20, s["funnel"]
    assert s["synthetic_capped"] > 20 and s["examples"] == 420
    assert "weren't needed" in run.stdout


def test_build_names_an_unwritten_exercise():
    build = _load(M / "build.py", "m09_build_under_test")
    starter = _load(M / "starter" / "exercises.py", "m09_starter")
    m7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m07_sol")
    with pytest.raises(NotImplementedError, match="Exercise 1: clean_text"):
        build.preflight(starter, m7)


def test_build_wants_a_return_value():
    build = _load(M / "build.py", "m09_build_returns")
    sol = _load(M / "solutions" / "exercises.py", "m09_sol_returns")
    m7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m07_sol2")
    sol.dedupe = lambda rows, threshold: None
    with pytest.raises(build.ExerciseError, match="exercise 5"):
        build.preflight(sol, m7)
    sol = _load(M / "solutions" / "exercises.py", "m09_sol_returns2")
    sol.passes_filters = lambda row, buzzwords: None
    with pytest.raises(build.ExerciseError, match="exercise 7"):
        build.preflight(sol, m7)


def test_build_system_prompt_is_m7s():
    m7_source = (REPO_ROOT / "modules" / "m07_lora_tools" / "train.py").read_text()
    build = _load(M / "build.py", "m09_build_system")
    assert f'SYSTEM = "{build.SYSTEM}"' in m7_source, "M9 trains on M7's exact system prompt"


def test_train_before_build_says_run_build(tmp_path):
    train = _load(M / "train.py", "m09_train_under_test")
    with pytest.raises(train.MissingStep, match="Run build.py first"):
        train.training_pairs(tmp_path)


def test_raw_dump_thresholds_match_build():
    counts = json.loads((M / "data" / "raw_counts.json").read_text())
    build = _load(M / "build.py", "m09_build_thresholds")
    assert counts["dedup_threshold"] == build.DEDUP_THRESHOLD
    assert counts["leak_threshold"] == build.LEAK_THRESHOLD
    assert tuple(counts["allowed_licenses"]) == build.ALLOWED_LICENSES


def _env():
    import os

    env = dict(os.environ)
    env.pop("FTCOURSE_RECORD", None)
    return env


# --- what the final review found ---


def test_preflight_accepts_a_correct_jaccard_written_with_arrays():
    build = _load(M / "build.py", "m09_build_arrays")
    sol = _load(M / "solutions" / "exercises.py", "m09_sol_arrays")
    m7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m07_sol3")
    sol.estimated_jaccard = lambda a, b: float((a == b).mean())  # right for real signatures
    build.preflight(sol, m7)


def test_build_counts_real_and_synthetic_even_if_rows_are_copied(tmp_path):
    """A pipeline that returns fresh rows with just jargon, plain and source is still correct."""
    work = tmp_path / "copying"
    shutil.copytree(M, work / "modules" / "m09_data", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(REPO_ROOT / "modules" / "m07_lora_tools", work / "modules" / "m07_lora_tools",
                    ignore=shutil.ignore_patterns("__pycache__"))  # fmt: skip
    shutil.copytree(M5_DATA, work / "modules" / "m05_full_finetune" / "data")
    shutil.copytree(REPO_ROOT / "common", work / "common")
    sol = work / "modules" / "m09_data" / "solutions" / "exercises.py"
    sol.write_text(
        sol.read_text()
        + "\n\n_dedupe, _drop = dedupe, drop_leaks\n"
        + "def _fresh(r):\n    return {k: r.get(k) for k in ('jargon', 'plain', 'source')}\n"
        + "def dedupe(rows, threshold):\n    return [_fresh(r) for r in _dedupe(rows, threshold)]\n"
        + "def drop_leaks(rows, held_out, threshold):\n"
        + "    return [_fresh(r) for r in _drop(rows, held_out, threshold)]\n"
    )
    out = tmp_path / "out" / "m09"
    out.mkdir(parents=True)
    good = [json.loads(line) for line in (M / "data" / "unlicensed_pairs.jsonl").open()]
    lines = [json.dumps(r | {"source": "synthetic", "license": "CC-BY-4.0"}) for r in good]
    (out / "synthetic_raw.jsonl").write_text("\n".join(lines) + "\n")
    env = {"FTCOURSE_SOLUTIONS": "1", "FTCOURSE_OUTPUTS": str(tmp_path / "out"),
           "PYTHONPATH": str(work)}  # fmt: skip
    run = subprocess.run([sys.executable, str(work / "modules" / "m09_data" / "build.py")],
                         env={**_env(), **env}, capture_output=True, text=True)  # fmt: skip
    assert (out / "build.json").exists(), run.stdout + run.stderr
    s = json.loads((out / "build.json").read_text())
    assert s["real_kept"] == 400 and s["synthetic_kept"] > 0, run.stdout + run.stderr


def test_raw_dump_rebuilds_exactly_without_touching_the_repo(tmp_path):
    before = {f: (M / "data" / f).stat().st_mtime_ns for f in ("raw.jsonl", "raw_counts.json")}
    subprocess.run(
        [sys.executable, str(M / "data" / "build_raw.py"), "--out", str(tmp_path)],
        check=True,
        capture_output=True,
    )
    for f in ("raw.jsonl", "raw_counts.json"):
        assert (tmp_path / f).read_bytes() == (M / "data" / f).read_bytes(), f
        assert (M / "data" / f).stat().st_mtime_ns == before[f], f"{f} in the repo was rewritten"
