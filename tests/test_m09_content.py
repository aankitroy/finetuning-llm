"""M9 is written for beginners who have done M1 to M8: these pin the structure that makes it so.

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

M = REPO_ROOT / "modules" / "m09_data"
M5 = REPO_ROOT / "modules" / "m05_full_finetune"
STARTER_NB = M / "starter" / "lesson.ipynb"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"  # the lesson's quick runs use M5's model

SECTIONS = [
    "## 0. Data matters most",
    "## 1. Loading a messy dump",
    "## 2. Cleaning text",
    "## 3. Exact duplicates",
    "## 4. Near duplicates with MinHash",
    "## 5. Contamination",
    "## 6. Licences and dataset cards",
    "## 7. Synthetic data",
    "## 8. How much is enough?",
    "## 9. The funnel and the retrain",
    "## 10. Your task",
]

TERMS = [
    "raw dump",
    "JSON lines",
    "normalise",
    "exact duplicate",
    "near duplicate",
    "shingles",
    "Jaccard similarity",
    "MinHash",
    "contamination",
    "licence",
    "dataset card",
    "synthetic data",
    "diversity",
]

GLOSSARY = [
    "raw dump",
    "JSON lines",
    "licence",
    "normalise",
    "exact duplicate",
    "near duplicate",
    "shingle",
    "Jaccard similarity",
    "MinHash",
    "contamination",
    "dataset card",
    "synthetic data",
]

EXERCISES = [
    "clean_text",
    "parse_line",
    "minhash_signature",
    "estimated_jaccard",
    "dedupe",
    "drop_leaks",
    "passes_filters",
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


def _model_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(MODEL, "model.safetensors"), str)


def test_lesson_runs_top_to_bottom(tmp_path):
    pytest.importorskip("mlx_lm")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    if not _model_cached():
        pytest.skip(f"{MODEL} isn't downloaded on this machine")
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
def test_each_exercise_has_steps_and_plain_words(name):
    lines, defs = _starter_defs()
    body = lines[defs[name].lineno - 1 : defs[name].end_lineno]
    assert any(re.match(r"^\s+# 1\. ", line) for line in body), f"{name}: no '# 1. ' step"
    doc = ast.get_docstring(defs[name]) or ""
    assert "In plain words:" in doc
    assert re.search(r"sections? \d", doc), f"{name} should point to a lesson section"


def test_step_comments_dont_count_as_written():
    from common.guide import _written

    _, defs = _starter_defs()
    assert not any(_written(defs, name) for name in EXERCISES)


def test_given_helpers_match_the_solutions():
    """stable_hash, hash_masks and words are given: the starter's must be the reference's."""
    starter = ast.parse((M / "starter" / "exercises.py").read_text())
    sol = ast.parse((M / "solutions" / "exercises.py").read_text())

    def body(tree, name):
        (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        return ast.dump(fn.body[-1])

    for name in ("stable_hash", "hash_masks", "words"):
        assert body(starter, name) == body(sol, name), name

    def consts(tree):
        return {
            n.targets[0].id: ast.dump(n.value)
            for n in tree.body
            if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)
        }

    assert consts(starter) == consts(sol)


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


def test_hints_name_every_exercise():
    names = {e.get("name") for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]} - {
        None
    }
    assert names == set(EXERCISES)


def test_hint_tests_exist():
    test = (M / "tests" / "test_checkpoint.py").read_text()
    for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]:
        name = e["test"].split("[")[0]
        assert f"def {name}(" in test, f"hint {e['id']} names a test that doesn't exist: {name}"


# --- the README ---

SYNTAX = [
    "`json.loads(line)`",
    "`isinstance(x, dict)`",
    '`unicodedata.normalize("NFKC", s)`',
    '`re.sub(r"<[^>]+>", " ", s)`',
    "`html.unescape(s)`",
    '`" ".join(s.split())`',
    "`a ^ b`",
    "`x[:, None]`",
    "`np.mean(a == b)`",
]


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


# --- specific to M9 ---


def test_lesson_shows_the_tools_the_exercises_need():
    code = _code()
    for tool in [
        "json.loads(line)",
        "isinstance(data, dict)",
        'unicodedata.normalize("NFKC"',
        're.sub(r"<[^>]+>", " "',
        "html.unescape(",
        '" ".join(',
        "text[i : i + n] for i in range(max(1, len(text) - n + 1))",
        "hashes[:, None] ^ masks[None, :]",
        ".min(axis=0)",
        "np.mean(sig_a == sig_b)",
        ".lower() not in originals",
    ]:
        assert tool in code, f"the lesson never shows {tool!r}"


def test_hints_are_nudges_not_solutions():
    hints = {
        str(e["id"]): e["hint"] for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]
    }
    assert "NFKC" not in hints["1"]
    assert "json.loads" not in hints["2"]
    assert "^" not in hints["3"] and "min(" not in hints["3"]
    assert "np.mean" not in hints["4"]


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


def _const(name):
    test = (M / "tests" / "test_checkpoint.py").read_text()
    return float(re.search(rf"^{name} = ([\d.]+)", test, re.M).group(1))


def test_readme_and_lesson_state_the_checkpoints_targets():
    readme = (M / "README.md").read_text()
    lesson = _markdown()
    assert f"at least **{_const('MIN_SYNTHETIC'):g}** synthetic" in readme
    assert f"under **{_const('MAX_HELDOUT'):.2f}**" in readme
    assert f"under **{_const('MAX_PEAK_GB'):g} GB**" in readme
    assert f"for **{_const('STEPS'):g}** steps" in readme
    assert f"at least {_const('MIN_SYNTHETIC'):g} synthetic" in lesson
    assert f"under {_const('MAX_HELDOUT'):.2f}" in lesson
    assert f"under {_const('MAX_PEAK_GB'):g} GB" in lesson


def test_readme_funnel_matches_the_dump():
    counts = json.loads((M / "data" / "raw_counts.json").read_text())["funnel"]
    readme = (M / "README.md").read_text()
    for step, key in [
        ("lines", "lines"),
        ("parse_line", "parsed"),
        ("passes_filters", "filtered"),
        ("dedupe", "deduped"),
        ("drop_leaks", "no_leaks"),
    ]:
        assert re.search(rf"^\s*\| {step} \| {counts[key]} \|", readme, re.M), step


def test_scripts_agree_on_the_settings():
    build = (M / "build.py").read_text()
    validate = (M / "validate.py").read_text()
    train = (M / "train.py").read_text()
    m7 = (REPO_ROOT / "modules" / "m07_lora_tools" / "train.py").read_text()
    assert "DEDUP_THRESHOLD = 0.6" in build and "LEAK_THRESHOLD = 0.5" in build
    # the validator flags only what's clearly over build.py's lines
    assert "NEAR = 0.7" in validate and "LEAK = 0.6" in validate
    assert f"STEPS = {_const('STEPS'):g}" in train
    for setting in ["epochs=2", "batch=8", "lr=2e-4", "r=8", "alpha=16.0", "max_len=160"]:
        assert setting in train, f"train.py should train as M7 did: {setting}"
    assert "default=2e-4" in m7 and "default=160" in m7
