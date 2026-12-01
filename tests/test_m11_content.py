"""M11 is written for beginners who have done M1 to M10: these pin the structure that makes it so.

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

M = REPO_ROOT / "modules" / "m11_evaluation"
M5 = REPO_ROOT / "modules" / "m05_full_finetune"
STARTER_NB = M / "starter" / "lesson.ipynb"
MODELS = ["Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-0.5B-Instruct"]

SECTIONS = [
    "## 0. Why the numbers don't line up",
    "## 1. Loss vs task metrics",
    "## 2. Metrics checked by code",
    "## 3. The regression suite",
    "## 4. Noise",
    "## 5. Paired comparisons",
    "## 6. An LLM judge",
    "## 7. Judge bias",
    "## 8. Experiment tracking",
    "## 9. The report",
    "## 10. Your task",
]

TERMS = [
    "perplexity",
    "task metric",
    "exact match",
    "catastrophic forgetting",
    "regression suite",
    "MMLU",
    "bootstrap",
    "confidence interval",
    "paired comparison",
    "LLM judge",
    "position bias",
    "self-preference",
    "experiment tracking",
]

GLOSSARY = TERMS

EXERCISES = [
    "normalize",
    "exact_match",
    "contains_match",
    "is_single_rewrite",
    "mmlu_prompt",
    "pick_letter",
    "judge_prompt",
    "parse_verdict",
    "combine_orders",
    "bootstrap_ci",
    "paired_difference",
]

SYNTAX = [
    "`c.isalnum()`",
    "`pattern.match(text)`",
    "`max(LETTERS, key=lambda L: d[L])`",
    "`np.random.default_rng(seed)`",
    "`rng.integers(0, n, size=(1000, n))`",
    "`scores[idx].mean(axis=1)`",
    "`np.percentile(x, [2.5, 97.5])`",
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


def test_lesson_runs_top_to_bottom(tmp_path):
    """Runs on the learner's machine (models cached); the judge falls back to the 1.5B here."""
    pytest.importorskip("mlx_lm")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    if not _models_cached():
        pytest.skip("the lesson's models aren't downloaded on this machine")
    ignore = shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__")
    work = tmp_path / "modules"
    shutil.copytree(M, work / M.name, ignore=ignore)
    shutil.copytree(M5 / "data", work / M5.name / "data")  # the lesson reads M5's data
    nb = nbformat.read(work / M.name / "starter" / "lesson.ipynb", as_version=4)
    client = nbclient.NotebookClient(
        nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(work / M.name)}}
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


@pytest.mark.parametrize(
    "name",
    ["normalize", "contains_match", "is_single_rewrite", "mmlu_prompt", "pick_letter",
     "judge_prompt", "parse_verdict", "combine_orders", "bootstrap_ci", "paired_difference"],
)  # fmt: skip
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


def test_hints_cover_every_exercise_number():
    ids = {str(e["id"]) for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]}
    assert {str(i) for i in range(1, 9)} <= ids


def test_hint_tests_exist():
    test = (M / "tests" / "test_checkpoint.py").read_text()
    for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]:
        name = e["test"].split("[")[0]
        assert f"def {name}(" in test, f"hint {e['id']} names a test that doesn't exist: {name}"


def test_hints_are_nudges_not_solutions():
    hints = {
        str(e["id"]): e["hint"] for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]
    }
    assert "np.percentile" not in hints["7"] and "rng.integers" not in hints["7"]
    assert '("1", "2")' not in hints["6"]
    assert "group(" not in hints["5"]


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


def _const(name):
    test = (M / "tests" / "test_checkpoint.py").read_text()
    return float(re.search(rf"^{name} = ([\d.]+)", test, re.M).group(1))


def test_readme_and_lesson_state_the_checkpoints_targets():
    readme = (M / "README.md").read_text()
    lesson = _markdown()
    n = sum(1 for _ in (M / "data" / "mmlu.jsonl").open())
    assert f"all {n} MMLU questions" in readme and f"all {n} MMLU questions" in lesson
    mass = f"{100 * _const('MIN_LETTER_MASS'):g}%"
    assert f"at least **{mass}**" in readme and f"at least {mass}" in lesson
    peak = f"{_const('MAX_PEAK_GB'):g} GB"
    assert f"under **{peak}**" in readme and f"under {peak}" in lesson
    assert "No model has to win" in readme and "No model has to win" in lesson


# --- specific to M11 ---


def test_mmlu_subset_is_well_formed():
    rows = [json.loads(line) for line in (M / "data" / "mmlu.jsonl").read_text().splitlines()]
    assert len(rows) == 285
    assert len({r["subject"] for r in rows}) == 57
    assert all(len(r["choices"]) == 4 and r["answer"] in "ABCD" for r in rows)
    items = {(r["question"], tuple(r["choices"])) for r in rows}
    assert len(items) == len(rows), "no question twice (with the same choices)"
    assert "MIT" in (M / "data" / "README.md").read_text()


def test_report_uses_the_prompts_the_lesson_teaches():
    report = (M / "report.py").read_text()
    lesson = _code()
    m5 = (M5 / "train.py").read_text()
    system = re.search(r'^M5_SYSTEM = (".*")$', report, re.M).group(1)
    assert f"SYSTEM = {system}" in m5, "report.py's M5 system prompt differs from M5's"
    assert f"SYSTEM = {system}" in lesson, "the lesson's system prompt differs from report.py's"
    assert "MAX_NEW = 96" in report and "at most 96 tokens" in (M / "README.md").read_text()
    sol = (M / "solutions" / "exercises.py").read_text()
    assert "Answer with the letter of the correct choice only." in lesson
    assert "Answer with the letter of the correct choice only." in sol
    assert "Answer with only 1, 2, or tie." in lesson and "Answer with only 1, 2, or tie." in sol


def test_lesson_shows_the_tools_the_exercises_need():
    code = _code()
    for tool in [
        "c.isalnum()",
        "re.compile(",
        "PREAMBLE.match(",
        '"Answer:"',
        "integers(0, len(scores), size=(n, len(scores)))",
        "np.percentile(",
        "small_chrf[i]",
        "judge_prompt(",
    ]:
        assert tool in code, f"the lesson never shows {tool!r}"
