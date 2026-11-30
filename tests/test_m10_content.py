"""M10 is written for beginners who have done M1 to M9: these pin the structure that makes it so.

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

M = REPO_ROOT / "modules" / "m10_sft"
M5 = REPO_ROOT / "modules" / "m05_full_finetune"
STARTER_NB = M / "starter" / "lesson.ipynb"
MODEL = "Qwen/Qwen2.5-1.5B"  # the lesson loads the base model (and the instruct one from M7)

SECTIONS = [
    "## 0. Base vs instruct",
    "## 1. Chat templates again",
    "## 2. A reply format",
    "## 3. Multi-turn chats",
    "## 4. Learn from the replies only",
    "## 5. The end token",
    "## 6. Packing",
    "## 7. System prompts",
    "## 8. The same in trl",
    "## 9. The run",
    "## 10. Your task",
]

TERMS = [
    "base model",
    "instruct model",
    "supervised fine-tuning",
    "chat template",
    "special tokens",
    "reply format",
    "multi-turn",
    "loss mask",
    "end token",
    "stop-token problem",
    "packing",
    "system prompt",
]

GLOSSARY = [
    "base model",
    "instruct model",
    "supervised fine-tuning",
    "chat template",
    "special token",
    "reply format",
    "multi-turn",
    "loss mask",
    "end token",
    "packing",
    "system prompt",
]

EXERCISES = [
    "format_reply",
    "build_chat",
    "assistant_mask",
    "pack",
    "parse_reply",
    "format_report",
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


# --- specific to M10 ---

SYNTAX = [
    '`{"role": "user", "content": text}`',
    "`tok.apply_chat_template(messages)`",
    "`add_generation_prompt=True`",
    "`[-100] * len(ids)`",
    "`ids[i : i + len(start)] == start`",
    '`text.strip().split("\\n")`',
    '`line.startswith("Plain: ")`',
    "`zip(replies, prompts)`",
]


def test_given_helpers_match_everywhere():
    """words and found_buzzwords are given: starter, solutions and reply_format.py agree."""

    def body(path, name):
        tree = ast.parse(path.read_text())
        (fn,) = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
        return [ast.dump(s) for s in fn.body[1:]]  # skip the docstring

    for name in ("words", "found_buzzwords"):
        bodies = {
            body(M / f, name).__repr__()
            for f in ("starter/exercises.py", "solutions/exercises.py", "reply_format.py")
        }
        assert len(bodies) == 1, f"{name} differs between the copies"


def test_lesson_and_train_use_the_same_system_prompt():
    rf = ast.parse((M / "reply_format.py").read_text())
    lesson = [
        ast.parse(_src(c)) for c in _cells() if c["cell_type"] == "code" and "SYSTEM = (" in _src(c)
    ]

    def system(tree):
        for node in tree.body:
            if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "SYSTEM":
                return ast.literal_eval(node.value)
        return None

    assert lesson and system(lesson[0]) == system(rf), "the lesson's SYSTEM differs from train.py's"


def test_lesson_shows_the_tools_the_exercises_need():
    code = _code()
    for tool in [
        "apply_chat_template(",
        "add_generation_prompt=True",
        "[-100] * len(ids)",
        "ids[i : i + len(start)] == start",
        'text.strip().split("\\n")',
        'startswith("Plain: ")',
        "embed_tokens",
        "len(row) + len(ids) > 512",
    ]:
        assert tool in code, f"the lesson never shows {tool!r}"


def test_hints_are_nudges_not_solutions():
    hints = {
        str(e["id"]): e["hint"] for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]
    }
    assert "-100" not in hints["3"]
    assert "max_len" not in hints["4"] and "+" not in hints["4"]
    assert "startswith" not in hints["5"]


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
    pct = lambda name: f"{100 * _const(name):g}%"  # noqa: E731
    assert f"at least **{pct('FORMAT_RATE')}** of the held-out prompts" in readme
    assert f"at least **{pct('STOP_RATE')}** of its replies" in readme
    assert f"at least **{pct('REMOVED_EXACT')}**" in readme
    assert f"at least **{pct('RELOAD_SHARE')}**" in readme
    assert f"under **{_const('MAX_PEAK_GB'):g} GB**" in readme
    for name in ("FORMAT_RATE", "STOP_RATE", "REMOVED_EXACT", "RELOAD_SHARE"):
        assert f"at least {pct(name)}" in lesson, name
    assert f"under {_const('MAX_PEAK_GB'):g} GB" in lesson


def test_scripts_agree_on_the_settings():
    train = (M / "train.py").read_text()
    readme = (M / "README.md").read_text()
    assert 'MODEL = "Qwen/Qwen2.5-1.5B"' in train
    assert 'TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]' in train
    assert 'EMBEDDING = "model.embed_tokens"' in train
    assert "STEPS = 150" in train and "for 150 steps" in readme
    assert '"--r", type=int, default=8' in train and '"--alpha", type=float, default=16.0' in train
    assert '"--lr", type=float, default=2e-4' in train and "learning rate 2e-4" in readme
    assert "MAX_LEN = 512" in train and "rows of 512 tokens" in readme
    test = (M / "tests" / "test_checkpoint.py").read_text()
    assert 'MODEL = "Qwen/Qwen2.5-1.5B"' in test


def test_trl_snippet_says_what_the_template_needs():
    """trl's assistant_only_loss raises on Qwen2.5's stock template: the lesson must say so."""
    text = _markdown()
    assert "{% generation %}" in text, "say which markers trl needs in the chat template"
