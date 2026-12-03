"""M13 is written for beginners who have done M1 to M12: these pin the structure that makes it so.

They read the *starter* copies, so a learner who has run the lesson or written
exercises doesn't break `make test`.
"""

import ast
import json
import re
import shutil
import subprocess
import tomllib

import pytest

from tests.conftest import REPO_ROOT

M = REPO_ROOT / "modules" / "m13_grpo"
STARTER_NB = M / "starter" / "lesson.ipynb"
MODELS = ["Qwen/Qwen2.5-1.5B-Instruct"]

SECTIONS = [
    "## 0. Why RL, after SFT and DPO?",
    "## 1. A reward checked by code",
    "## 2. A group of answers",
    "## 3. Group-relative advantages",
    "## 4. PPO in brief, and what GRPO drops",
    "## 5. The loss: ratio, clip and KL",
    "## 6. One GRPO step",
    "## 7. Reward hacking",
    "## 8. Sharpening or a new skill? pass@k",
    "## 9. Why RL is expensive",
    "## 10. With `trl`, and your task",
]

TERMS = [
    "GRPO",
    "verifiable reward",
    "reward",
    "stopped by itself",
    "sampling",
    "group",
    "advantage",
    "eps",
    "population",
    "PPO",
    "value model",
    "policy",
    "ratio",
    "clip",
    "KL penalty",
    "β",
    "reward hacking",
    "Goodhart's law",
    "pass@k",
    "sharpened",
]

GLOSSARY = [
    "reinforcement learning (RL)",
    "verifiable reward",
    "reward",
    "group",
    "advantage",
    "policy",
    "PPO",
    "value model",
    "GRPO",
    "ratio",
    "clip",
    "KL penalty",
    "reference model",
    "reward hacking",
    "pass@k",
    "sharpening",
]

EXERCISES = [
    "extract_answer",
    "reward",
    "group_advantages",
    "kl_estimate",
    "grpo_loss",
    "pass_at_k",
]

SYNTAX = [
    "`range(0, len(xs), size)`",
    "`x[:, None]`",
    "`mx.clip(x, low, high)`, `mx.minimum(a, b)`",
    "`(x * mask).sum(axis=1) / mask.sum(axis=1)`",
    "`math.comb(n, k)`",
]


def _cells():
    return json.loads(STARTER_NB.read_text())["cells"]


def _src(cell):
    s = cell["source"]
    return "".join(s) if isinstance(s, list) else s


def _markdown():
    return "\n".join(_src(c) for c in _cells() if c["cell_type"] == "markdown")


def _code():
    return "\n".join(_src(c) for c in _cells() if c["cell_type"] == "code")


# --- the lesson ---


def test_starter_lesson_is_unrun():
    code = [c for c in _cells() if c["cell_type"] == "code"]
    assert code
    for c in code:
        assert c["execution_count"] is None and c["outputs"] == []


def test_lesson_sections_in_order():
    headings = [line for line in _markdown().splitlines() if line.startswith("## ")]
    found = [next((h for h in headings if h.startswith(s)), None) for s in SECTIONS]
    missing = [s for s, f in zip(SECTIONS, found, strict=True) if f is None]
    assert not missing, f"missing: {missing}"
    assert [headings.index(f) for f in found] == sorted(headings.index(f) for f in found)


def test_every_code_cell_is_explained():
    cells = _cells()
    for i, c in enumerate(cells):
        if c["cell_type"] != "code":
            continue
        nxt = cells[i + 1] if i + 1 < len(cells) else None
        assert nxt and nxt["cell_type"] == "markdown", f"cell {i} has no explanation after it"
        assert _src(nxt).startswith("**What each line does**"), f"cell {i}: {_src(c)[:60]!r}"


def test_key_terms_are_defined():
    text = _markdown().lower()
    missing = [t for t in TERMS if f"**{t.lower()}**" not in text]
    assert not missing, f"not defined in bold: {missing}"


def _models_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return all(isinstance(try_to_load_from_cache(m, "config.json"), str) for m in MODELS)


def test_lesson_runs_top_to_bottom(tmp_path, monkeypatch):
    """Runs on the learner's machine (the model cached); needs no earlier run."""
    pytest.importorskip("mlx_lm")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    if not _models_cached():
        pytest.skip("the lesson's model isn't downloaded on this machine")
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path / "outputs"))
    ignore = shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__")
    work = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "common", work / "common", ignore=ignore)
    shutil.copytree(M, work / "modules" / M.name, ignore=ignore)
    nb = nbformat.read(work / "modules" / M.name / "starter" / "lesson.ipynb", as_version=4)
    client = nbclient.NotebookClient(
        nb,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(work / "modules" / M.name)}},
    )
    client.execute()


def test_lesson_matches_starter():
    changed = subprocess.run(
        ["git", "diff", "--quiet", "--", str(M / "lesson.ipynb")], cwd=REPO_ROOT
    ).returncode
    if changed == 1:  # 1 = differs; other codes mean no git checkout
        pytest.skip("you've run or edited the lesson")
    mine = [_src(c) for c in json.loads((M / "lesson.ipynb").read_text())["cells"]]
    assert mine == [_src(c) for c in _cells()]


def test_lesson_shows_the_tools_the_exercises_need():
    code = _code()
    for tool in [
        'ANSWER = re.compile(r"Answer:\\s*\\$?(-?\\d[\\d,]*)")',
        "found[-1]",
        "range(0, len(rewards), group_size)",
        "mx.exp(d) - d - 1",
        "mx.minimum(",
        "mx.clip(",
        ".sum(axis=1) / mask.sum(axis=1)",
        "math.comb(",
    ]:
        assert tool in code, f"the lesson never shows {tool}"


# --- the exercises ---


def _starter_defs():
    source = (M / "starter" / "exercises.py").read_text()
    tree = ast.parse(source)
    defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef | ast.ClassDef)}
    return source.splitlines(), defs


@pytest.mark.parametrize("name", EXERCISES)
def test_each_exercise_has_steps(name):
    lines, defs = _starter_defs()
    body = lines[defs[name].lineno - 1 : defs[name].end_lineno]
    assert any(re.match(r"^\s+# 1\. ", line) for line in body), f"{name}: no '# 1. ' step"


@pytest.mark.parametrize("name", EXERCISES)
def test_each_exercise_has_plain_words_and_a_section(name):
    _, defs = _starter_defs()
    doc = ast.get_docstring(defs[name]) or ""
    assert "In plain words:" in doc
    assert re.search(r"sections? \d", doc), f"{name} should point to a lesson section"


def test_step_comments_dont_count_as_written():
    from common.guide import _written

    _, defs = _starter_defs()
    assert not any(_written(defs, name) for name in EXERCISES)


def test_question_ids_line_up():
    starter = set(tomllib.loads((M / "starter" / "answers.toml").read_text()))
    solutions = set(tomllib.loads((M / "solutions" / "answers.toml").read_text()))
    hints = {
        str(e["id"])
        for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]
        if str(e["id"]).startswith("q")
    }
    hashes = set(json.loads((M / "tests" / "answer_hashes.json").read_text()))
    assert starter == solutions == hints == hashes == {f"q{i}" for i in range(1, 7)}


def test_answers_match_starter():
    changed = subprocess.run(
        ["git", "diff", "--quiet", "--", str(M / "answers.toml")], cwd=REPO_ROOT
    ).returncode
    if changed == 1:
        pytest.skip("you've started answering")
    assert (M / "answers.toml").read_text() == (M / "starter" / "answers.toml").read_text()


def test_hints_cover_every_exercise_number():
    ids = {str(e["id"]) for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]}
    assert {str(i) for i in range(1, 7)} <= ids


def test_hint_tests_exist():
    test = (M / "tests" / "test_checkpoint.py").read_text()
    for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]:
        name = e["test"].split("[")[0]
        assert f"def {name}(" in test, f"hint {e['id']} names a test that doesn't exist: {name}"


def test_hints_are_nudges_not_solutions():
    hints = {
        str(e["id"]): e["hint"] for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]
    }
    assert "[-1]" not in hints["1"]
    assert "mx.exp(d) - d - 1" not in hints["4"] and "exp(d)" not in hints["4"]
    assert "mx.minimum" not in hints["5"] and "mx.clip" not in hints["5"]
    assert "math.comb" not in hints["6"]
    assert "1.73" not in hints["q2"]


def test_right_answer_is_not_just_the_longest():
    starter = tomllib.loads((M / "starter" / "answers.toml").read_text())
    solutions = tomllib.loads((M / "solutions" / "answers.toml").read_text())
    longest_wins = 0
    for qid, sol in solutions.items():
        if sol["kind"] != "choice":
            continue
        options = dict(re.findall(r"^\s+([a-d])\) (.+)$", starter[qid]["question"], re.MULTILINE))
        right = len(options[sol["answer"]])
        if all(right > len(t) for k, t in options.items() if k != sol["answer"]):
            longest_wins += 1
    assert longest_wins <= 1, f"the longest option is the answer in {longest_wins} questions"


def test_choice_answers_are_spread_out():
    solutions = tomllib.loads((M / "solutions" / "answers.toml").read_text())
    letters = [s["answer"] for s in solutions.values() if s["kind"] == "choice"]
    assert max(letters.count(x) for x in set(letters)) <= 2, letters


# --- the README ---


def _readme_section(title):
    text = (M / "README.md").read_text()
    assert f"## {title}" in text, f"README has no '## {title}' section"
    return text.split(f"## {title}", 1)[1].split("\n## ", 1)[0]


def test_readme_glossary_covers_terms():
    rows = [
        line.lower() for line in _readme_section("Glossary").splitlines() if line.startswith("|")
    ]
    missing = [t for t in GLOSSARY if not any(r.startswith(f"| **{t.lower()}**") for r in rows)]
    assert not missing, f"glossary is missing: {missing}"


def test_readme_syntax_table():
    rows = [
        line for line in _readme_section("Syntax at a glance").splitlines() if line.startswith("|")
    ]
    missing = [s for s in SYNTAX if not any(r.startswith(f"| {s}") for r in rows)]
    assert not missing, f"syntax table is missing: {missing}"


def _const(path, name):
    return float(re.search(rf"^{name} = ([\d.e-]+)", path.read_text(), re.M).group(1))


def test_readme_and_lesson_state_the_checkpoints_targets():
    readme = (M / "README.md").read_text()
    lesson = _markdown()
    peak = f"{_const(M / 'tests' / 'test_checkpoint.py', 'MAX_PEAK_GB'):g} GB"
    assert f"under **{peak}**" in readme and f"under {peak}" in lesson
    assert "improved accuracy on the 500 test problems beyond noise" in readme
    assert "500 test problems to rise beyond noise" in lesson


# --- specific to M13 ---


def test_checkpoint_and_train_agree():
    train = (M / "train.py").read_text()
    test = (M / "tests" / "test_checkpoint.py").read_text()
    no_cost = re.search(r"^NO_COST = (\[.*\])", test, re.M).group(1)
    assert f"NO_COST = {no_cost}" in train
    assert _const(M / "train.py", "STEPS") == _const(M / "tests" / "test_checkpoint.py", "STEPS")


def test_readme_states_train_settings():
    readme = (M / "README.md").read_text()
    t = M / "train.py"
    assert f"{_const(t, 'STEPS'):g} steps" in readme
    assert (
        f"{_const(t, 'PROMPTS_PER_STEP'):g} problems, {_const(t, 'GROUP'):g} answers each at "
        f"temperature {_const(t, 'TEMP'):.1f}"
    ) in readme
    assert f"β = {_const(t, 'BETA'):g}" in readme
    lr = f"{_const(t, 'LR'):.0e}".replace("e-0", "e-")  # 1e-05 -> 1e-5
    assert f"learning rate {lr}" in readme
    assert f"{_const(t, 'CHUNK'):g} answers at a time" in readme


def test_reference_numbers_match_the_readme():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    readme = (M / "README.md").read_text()
    b, a = ref["models"]["before"], ref["models"]["after"]
    d = ref["diffs"]["accuracy"]
    assert f"| accuracy (greedy) | {100 * b['accuracy']['value']:.1f}%" in readme
    assert f"{100 * a['accuracy']['value']:.1f}%" in readme
    assert f"+{100 * d['diff']:.1f} pts (+{100 * d['low']:.1f} to +{100 * d['high']:.1f})" in readme
    assert f"pass@8 | {100 * b['pass_at_k']['value']:.1f}%" in readme
    assert f"{ref['train_seconds']:.0f} seconds, {ref['gen_seconds']:.0f} of them" in readme
    assert ref["pass"]["passed"] and len(ref["examples"]) >= 1


def test_run_time_and_peak_are_stated_the_same_everywhere():
    docstring = (M / "train.py").read_text().split("\n", 1)[0]
    texts = {
        "train.py": docstring,
        "README": (M / "README.md").read_text(),
        "module.toml": (M / "module.toml").read_text(),
        "lesson": _markdown(),
    }
    for name, text in texts.items():
        assert "About 15 minutes" in text, f"{name} should say 'About 15 minutes'"
    for name in ("README", "module.toml", "lesson"):
        assert "about 15 GB" in texts[name], f"{name} should say 'about 15 GB'"


def test_problems_never_leak_into_training():
    import sys

    sys.path.insert(0, str(M))
    import problems

    train, test = problems.make_splits()
    assert len(test) == 500 and len(train) == 4000
    assert not {p["question"] for p in train} & {p["question"] for p in test}


# --- final review fixes: claims a learner can check against their own run ---


def test_gain_is_not_claimed_to_be_all_arithmetic():
    readme, lesson = (M / "README.md").read_text(), _markdown()
    for name, text in (("README", readme), ("lesson", lesson)):
        assert "gain is arithmetic, not format" not in text, name
        assert "whatever it gains here is arithmetic" not in text, name
    assert "a few points are the format" in readme


def test_build_time_numbers_are_labelled_as_such():
    readme = (M / "README.md").read_text()
    assert "The same settings with three different sampling seeds" not in readme
    assert "test runs during the build" in readme


def test_reward_hacking_text_matches_section_1():
    lesson = _markdown()
    why = tomllib.loads((M / "solutions" / "answers.toml").read_text())["q5"]["why"]
    assert "one committed `Answer:`" not in lesson
    assert "insists on one 'Answer:' line" not in why


def test_trl_snippet_uses_the_courses_loss():
    code = _src(next(c for c in _cells() if "GRPOConfig" in _src(c)))
    assert 'loss_type="grpo"' in code and "mask_truncated_completions=True" in code
