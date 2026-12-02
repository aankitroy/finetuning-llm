"""M12 is written for beginners who have done M1 to M11: these pin the structure that makes it so.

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

M = REPO_ROOT / "modules" / "m12_preference_tuning"
M5 = REPO_ROOT / "modules" / "m05_full_finetune"
M10 = REPO_ROOT / "modules" / "m10_sft"
STARTER_NB = M / "starter" / "lesson.ipynb"
MODELS = ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]

SECTIONS = [
    "## 0. One answer vs a better answer",
    "## 1. RLHF in brief",
    "## 2. Your model's own variety",
    "## 3. Scoring by code",
    "## 4. How likely is a whole reply?",
    "## 5. The DPO loss",
    "## 6. One DPO step, watched",
    "## 7. Implicit rewards",
    "## 8. Did it get better?",
    "## 9. ORPO, and the library versions",
    "## 10. Your task",
]

TERMS = [
    "SFT",
    "preference pair",
    "chosen",
    "rejected",
    "RLHF",
    "reward model",
    "PPO",
    "DPO",
    "sampling",
    "fused",
    "score checked by code",
    "log-probability of a reply",
    "log-softmax",
    "reference model",
    "β",
    "implicit reward",
    "reward margin",
    "reward accuracy",
    "preference accuracy",
    "length bias",
    "Goodhart's law",
    "ORPO",
    "odds",
]

GLOSSARY = [
    "preference pair",
    "RLHF",
    "reward model",
    "PPO",
    "log-probability of a reply",
    "reference model",
    "DPO",
    "β (beta)",
    "implicit reward",
    "reward accuracy",
    "ORPO",
    "Goodhart's law",
    "length bias",
]

EXERCISES = [
    "sequence_logprob",
    "score_reply",
    "make_pairs",
    "dpo_loss",
    "preference_accuracy",
    "orpo_loss",
]

SYNTAX = [
    "`logits - mx.logsumexp(logits, axis=-1, keepdims=True)`",
    "`mx.take_along_axis(x, idx[..., None], axis=-1)[..., 0]`",
    "`max(range(len(s)), key=lambda i: s[i])`",
    "`mx.logaddexp(0, -x)`",
    "`mx.stop_gradient(x)`",
    "`mx.log1p(-mx.exp(lp))`",
    "`nn.value_and_grad(model, loss_fn)`",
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
    """Runs on the learner's machine (models cached); without an M10 adapter it uses the
    1.5B-Instruct, as it says."""
    pytest.importorskip("mlx_lm")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    if not _models_cached():
        pytest.skip("the lesson's models aren't downloaded on this machine")
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path / "outputs"))  # no M10 adapter here
    ignore = shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__")
    work = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "common", work / "common", ignore=ignore)
    shutil.copytree(M, work / "modules" / M.name, ignore=ignore)
    shutil.copytree(M5 / "data", work / "modules" / M5.name / "data")
    (work / "modules" / M10.name).mkdir()
    shutil.copy(M10 / "reply_format.py", work / "modules" / M10.name)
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
        "mx.logsumexp(logits, axis=-1, keepdims=True)",
        "mx.take_along_axis(",
        'set(parsed["removed"])',
        "sorted(zip(scores, samples, strict=True), reverse=True)",
        "mx.logaddexp(0, -margin)",
        "c / nc > r / nr",
        "mx.log1p(-mx.exp(lc))",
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


def test_given_helpers_are_the_earlier_modules_own():
    """chrf (M5), words, found_buzzwords and parse_reply (M10) are given: the same code."""

    def body(path, name):
        tree = ast.parse(path.read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        fn.body = [s for s in fn.body if not isinstance(s, ast.Expr)]  # drop the docstring
        return "".join(ast.dump(stmt) for stmt in fn.body)

    for f in ("starter/exercises.py", "solutions/exercises.py"):
        mine = M / f
        assert body(mine, "chrf") == body(M5 / "solutions" / "exercises.py", "chrf")
        for name in ("words", "found_buzzwords", "parse_reply"):
            assert body(mine, name) == body(M10 / "solutions" / "exercises.py", name), (f, name)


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
    assert "logsumexp" not in hints["1"]
    assert "log1p" not in hints["6"] and "log_odds =" not in hints["6"]
    assert "logaddexp" not in hints["4"]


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
    test = M / "tests" / "test_checkpoint.py"
    acc = f"{100 * _const(test, 'PASS_REWARD_ACCURACY'):g}%"
    assert f"**reward accuracy of at least {acc}**" in readme
    assert f"reward accuracy of at least {acc}" in lesson
    peak = f"{_const(test, 'MAX_PEAK_GB'):g} GB"
    assert f"under **{peak}**" in readme and f"under {peak}" in lesson
    assert "doesn't have to beat SFT on the judge" in readme
    assert "doesn't have to beat SFT on the judge" in lesson


# --- specific to M12 ---


def test_checkpoint_and_train_agree_on_the_pass_conditions():
    train = (M / "train.py").read_text()
    test = (M / "tests" / "test_checkpoint.py").read_text()
    assert _const(M / "train.py", "PASS_REWARD_ACCURACY") == _const(
        M / "tests" / "test_checkpoint.py", "PASS_REWARD_ACCURACY"
    )
    no_cost = re.search(r"^NO_COST = (\[.*\])", test, re.M).group(1)
    assert f"NO_COST = {no_cost}" in train


def test_readme_states_train_settings():
    readme = (M / "README.md").read_text()
    t = M / "train.py"
    assert f"150 steps of {_const(t, 'PAIRS_PER_STEP'):g} pairs" in readme
    assert _const(t, "STEPS") == 150
    assert f"β = {_const(t, 'BETA'):g}" in readme
    lr = f"{_const(t, 'LR'):.0e}".replace("e-0", "e-")  # 5e-06 -> 5e-6
    assert f"learning rate {lr}" in readme
    assert f"{_const(t, 'K'):g} rewrites (temperature {_const(t, 'TEMP'):g})" in readme
    assert f"at least {_const(t, 'MIN_GAP'):g} points apart" in readme


def test_dpo_adapter_matches_m10s():
    """M12's new adapter has M10's shape: rank 8 on q/k/v/o and the token embedding."""
    dpo = (M / "dpo_model.py").read_text()
    m10 = (M10 / "train.py").read_text()
    targets = re.search(r"^TARGETS = (\[.*\])", m10, re.M).group(1)
    embedding = re.search(r'^EMBEDDING = "(.*)"', m10, re.M).group(1)
    for t in json.loads(targets):
        assert f'"self_attn.{t}"' in dpo
    assert f'"{embedding}"' in dpo and '"rank": 8' in dpo


def test_reference_numbers_match_the_readme():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    readme = (M / "README.md").read_text()
    sft, dpo = ref["beta_0.5"]["models"]["sft"], ref["beta_0.5"]["models"]["dpo"]
    assert f"| chrF | {sft['chrf']['value']:.1f}" in readme
    assert f"{dpo['chrf']['value']:.1f}" in readme
    d01 = ref["beta_0.1"]["diffs"]
    assert f"buzzwords left +{-100 * d01['buzzword_free']['diff']:.1f} points" in readme
    judge01 = 100 * ref["beta_0.1"]["judge"]["win_rate"]["value"]
    assert f"preferred the β = 0.1 model {judge01:.0f}%" in readme
    assert len(ref["held_out_pairs"]) == 10


def test_run_time_and_peak_are_stated_the_same_everywhere():
    docstring = (M / "train.py").read_text().split("\n", 1)[0]
    texts = {
        "train.py": docstring,
        "README": (M / "README.md").read_text(),
        "module.toml": (M / "module.toml").read_text(),
        "lesson": _markdown(),
    }
    for name, text in texts.items():
        assert "About 5 minutes" in text, f"{name} should say 'About 5 minutes'"
    assert "about 14 GB" in texts["README"] and "14 GB" in texts["module.toml"]


def test_module_summary_doesnt_overclaim():
    why = tomllib.loads((M / "module.toml").read_text())["next"]["why"]
    assert "without getting worse" not in why, "buzzwords left did get worse in the reference run"
