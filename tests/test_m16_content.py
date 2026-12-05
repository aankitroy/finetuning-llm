"""M16 is written for beginners who have done M1 to M15: these pin the structure that makes it so.

They read the *starter* copies, so a learner who has run the lesson or written
exercises doesn't break `make test`.
"""

import ast
import json
import os
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from tests.conftest import REPO_ROOT

M = REPO_ROOT / "modules" / "m16_capstone"
STARTER_NB = M / "starter" / "lesson.ipynb"

SECTIONS = [
    "## 0. The capstone",
    "## 1. The data and its schema",
    "## 2. Leakage, and a test set that can say no",
    "## 3. What the base model gets wrong",
    "## 4. One right spelling, then training",
    "## 5. Scoring by field and by slice",
    "## 6. Fixing the data",
    "## 7. Forcing the shape",
    "## 8. Export and serve",
    "## 9. Your write-up, and your own task",
]

TERMS = [
    "capstone", "deliverables", "schema", "dataset card", "leakage", "held-out", "slice",
    "canonical target", "exact match", "per-field accuracy", "memorise", "constrained decoding",
    "grammar",
]  # fmt: skip

GLOSSARY = [
    "capstone", "task folder", "schema", "dataset card", "data leakage", "held-out", "slice",
    "canonical target", "exact match", "per-field accuracy", "memorisation",
    "constrained decoding", "grammar", "write-up",
]  # fmt: skip

EXERCISES = ["target", "parse_record", "check_record", "field_matches", "by_slice", "leakage"]

SYNTAX = [
    "`json.dumps(d, ensure_ascii=False)`",
    '`text.removesuffix("```")`',
    "`isinstance(v, bool)`",
    "`date.fromisoformat(s)`",
    "`groups.setdefault(k, []).append(x)`",
    "`len(a & b) / len(b)`",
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


def test_root_exercises_match_starter():
    changed = subprocess.run(
        ["git", "diff", "--quiet", "--", str(M / "exercises.py")], cwd=REPO_ROOT
    ).returncode
    if changed == 1:
        pytest.skip("you've started the exercises")
    assert (M / "exercises.py").read_text() == (M / "starter" / "exercises.py").read_text()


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
    sol = tomllib.loads((M / "solutions" / "answers.toml").read_text())
    assert "removesuffix" not in hints["2"]
    assert "setdefault" not in hints["5"]
    assert sol["q2"]["answer"] not in hints["q2"]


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


def test_q2_matches_the_reference_run():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    q2 = tomllib.loads((M / "starter" / "answers.toml").read_text())["q2"]["question"]
    run1, run2 = round(100 * ref["undated_run1"]), round(100 * ref["undated_run2"])
    assert f"{run1}%" in q2 and f"{run2}%" in q2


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


def test_readme_describes_every_track_and_your_own_task():
    tracks = _readme_section("The four tracks")
    for name in ("Support bot", "Structured extractor", "Code helper", "Personal writing style"):
        assert name in tracks, name
    own = _readme_section("Your own task")
    for word in ("task.toml", "scorer", "--task", "slice_key", "isn't graded"):
        assert word in own, word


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


def test_lesson_shows_the_tools_the_exercises_need():
    code = _code()
    for tool in [
        "json.dumps(ordered, ensure_ascii=False)",
        'removesuffix("```")',
        "date.fromisoformat(",
        "isinstance(value, bool)",
        "abs(got - want) < 0.005",
        "setdefault(",
        "normalise(",
    ]:
        assert tool in code, f"the lesson never shows {tool}"


def test_lesson_never_trains():
    code = _code()
    for word in ("trainer.train", "linear_to_lora_layers", "mlx_lm.lora", "capstone.main("):
        assert word not in code, word


def test_lesson_stops_its_server():
    assert "srv.stop()" in _code()


def test_lesson_matches_starter():
    changed = subprocess.run(
        ["git", "diff", "--quiet", "--", str(M / "lesson.ipynb")], cwd=REPO_ROOT
    ).returncode
    if changed == 1:  # 1 = differs; other codes mean no git checkout
        pytest.skip("you've run or edited the lesson")
    mine = [_src(c) for c in json.loads((M / "lesson.ipynb").read_text())["cells"]]
    assert mine == [_src(c) for c in _cells()]


def test_lesson_runs_top_to_bottom(tmp_path, monkeypatch):
    """Runs where MLX works; uses the reference run when there's no capstone run of yours."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("MLX has no GPU here")
    out = tmp_path / "outputs"
    out.mkdir()
    real = Path(os.environ.get("FTCOURSE_OUTPUTS") or REPO_ROOT / "outputs")
    if (real / "m15").exists():
        (out / "m15").symlink_to(real / "m15")  # its instruct file, for section 7
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(out))
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    ignore = shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__", "video", "*.gguf")
    work = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "common", work / "common", ignore=ignore)
    for name in ("m14_export", "m15_serve", M.name):
        shutil.copytree(REPO_ROOT / "modules" / name, work / "modules" / name, ignore=ignore)
    shutil.copytree(REPO_ROOT / "tests" / "data" / "m16_byo", work / "tests" / "data" / "m16_byo")
    nb = nbformat.read(work / "modules" / M.name / "starter" / "lesson.ipynb", as_version=4)
    client = nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(work / "modules" / M.name)}})  # fmt: skip
    client.execute()
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "lesson done" in text


# --- the numbers ---


def _const(path, name):
    return float(re.search(rf"^{name} = ([\d.e-]+)", path.read_text(), re.M).group(1))


def test_checkpoint_and_capstone_agree():
    cap, test = M / "capstone.py", M / "tests" / "test_checkpoint.py"
    assert _const(cap, "AGREE_MIN") == _const(test, "AGREE_MIN")


def test_readme_and_lesson_state_the_checkpoints_targets():
    readme, lesson = (M / "README.md").read_text(), _markdown()
    agree = f"{100 * _const(M / 'capstone.py', 'AGREE_MIN'):.0f}%"
    words = int(_const(M / "tests" / "test_checkpoint.py", "MIN_WORDS"))
    assert f"at least **{agree}**" in readme and f"at least {agree}" in lesson
    assert f"at least **{words} words**" in readme


def test_reference_numbers_match_the_readme():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    readme = (M / "README.md").read_text()
    for name, row in ref["models"].items():
        e = row["exact"]
        assert (f"| {name} | {100 * e['value']:.0f}% ({100 * e['low']:.0f} to "
                f"{100 * e['high']:.0f}) |") in readme, name  # fmt: skip
    assert not ref["tiny"] and ref["passed"]


def test_run_time_and_memory_are_stated_the_same_everywhere():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    minutes = f"about {ref['minutes_stated']} minutes"
    gb = f"about {ref['gb_stated']} GB"
    texts = {
        "capstone.py": (M / "capstone.py").read_text().split('"""', 2)[1],
        "README": (M / "README.md").read_text(),
        "module.toml": (M / "module.toml").read_text(),
    }
    for name, text in texts.items():
        assert minutes in text, f"{name} should say {minutes!r}"
        assert gb in text, f"{name} should say {gb!r}"


def test_writeup_template_matches_the_checkpoint():
    template = (M / "writeup_template.md").read_text()
    test = (M / "tests" / "test_checkpoint.py").read_text()
    sections = re.findall(r'"(What[^"]*|The data)"', test.split("SECTIONS = ", 1)[1].split("\n")[0])
    assert sections and all(f"## {s}\n" in template for s in sections)
    assert template.count("<!-- replace this") == len(sections) + 1  # and the title


def test_data_is_made_by_make_data():
    assert "make_data.py" in (M / "README.md").read_text()
