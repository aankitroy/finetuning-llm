"""M14 is written for beginners who have done M1 to M13: these pin the structure that makes it so.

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

M = REPO_ROOT / "modules" / "m14_export"
STARTER_NB = M / "starter" / "lesson.ipynb"
MODELS = ["Qwen/Qwen2.5-1.5B"]

SECTIONS = [
    "## 0. From adapters to one file",
    "## 1. Merging by hand",
    "## 2. Inside a GGUF file",
    "## 3. Names and settings",
    "## 4. The vocabulary and special tokens",
    "## 5. Q8_0 by hand",
    "## 6. K-quants in brief, and the size table",
    "## 7. Quality vs size",
    "## 8. Licences and model cards",
    "## 9. Model merging: blending two fine-tunes",
    "## 10. Your task",
]

TERMS = [
    "llama.cpp",
    "GGUF",
    "merge",
    "model card",
    "merging",
    "fuse",
    "token embedding",
    "no `.T`",
    "tied embeddings",
    "header",
    "key-value settings",
    "tensors",
    "blocks",
    "byte-level BPE",
    "merges",
    "added tokens",
    "unused",
    "type",
    "normal",
    "control",
    "user-defined",
    "quantization",
    "Q8_0",
    "scale",
    "away from zero",
    "8.5 bits per weight",
    "K-quants",
    "Q4_K_M",
    "bits per weight",
    "paired",
    "regression score",
    "Apache-2.0",
    "model merging",
    "SLERP",
    "TIES",
]

GLOSSARY = [
    "merge (fuse)",
    "merged vs separate adapters",
    "GGUF",
    "tensor",
    "llama.cpp",
    "tied embeddings",
    "control token",
    "BPE merges",
    "quantization",
    "Q8_0",
    "K-quants (Q4_K_M)",
    "bits per weight",
    "model card",
    "Apache-2.0",
    "SLERP, TIES",
]

EXERCISES = [
    "merge_lora",
    "gguf_tensor_name",
    "gguf_settings",
    "build_vocab",
    "quantize_q8_0",
    "dequantize_q8_0",
    "bits_per_weight",
]

SYNTAX = [
    "`(A @ B).T`",
    "`re.fullmatch(pattern, s).group(1)`",
    "`x.reshape(-1, 32)`",
    "`np.sign(v) * np.floor(np.abs(v) + 0.5)`",
    "`a.astype(np.float16).view(np.uint8)`",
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
    assert ".T" not in hints["1"]
    assert "np.floor" not in hints["5"] and "floor(" not in hints["5"]
    assert "8 * n_bytes" not in hints["6"]
    assert "8.5" not in hints["q3"] and "4.5" not in hints["q5"]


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
        "(lora.lora_a @ lora.lora_b).T",
        "LAYER.fullmatch(",
        "np.float32(127)",
        "np.floor(np.abs(",
        ".tobytes()",
        "n_weights * bits / 8",
    ]:
        assert tool in code, f"the lesson never shows {tool}"


def test_lesson_writes_nothing_into_the_module_folder():
    code = _code()
    assert "tempfile.mkdtemp()" in code and 'Path("toy.gguf")' not in code


def _const(path, name):
    return float(re.search(rf"^{name} = ([\d.e-]+)", path.read_text(), re.M).group(1))


def test_readme_and_lesson_state_the_checkpoints_targets():
    readme = (M / "README.md").read_text()
    lesson = _markdown()
    peak = f"{_const(M / 'tests' / 'test_checkpoint.py', 'MAX_PEAK_GB'):g} GB"
    assert f"under **{peak}**" in readme and f"under {peak}" in lesson
    tol = f"{_const(M / 'export.py', 'MERGE_TOL'):g}"
    assert f"within {tol} of mlx-lm" in readme and f"within {tol} of mlx-lm" in lesson
    fmt = f"{100 * _const(M / 'export.py', 'FORMAT_MIN'):.0f}%"
    ratio = f"{100 * _const(M / 'export.py', 'Q4_RATIO'):.0f}%"
    for text in (readme, lesson):
        assert f"at least {fmt} of the time" in text
        assert f"at least {ratio} of F16's MMLU" in text


# --- specific to M14 ---


def test_checkpoint_and_export_agree():
    export = (M / "export.py").read_text()
    test = (M / "tests" / "test_checkpoint.py").read_text()
    no_cost = re.search(r"^NO_COST = (\[.*\])", test, re.M).group(1)
    assert f"NO_COST = {no_cost}" in export
    assert f">= {_const(M / 'export.py', 'FORMAT_MIN'):g}" in test
    assert f">= {_const(M / 'export.py', 'Q4_RATIO'):.2f}" in test


def test_byte_check_covers_the_embedding():

    names = re.search(r"^BYTE_CHECK = (\[.*\])", (M / "export.py").read_text(), re.M).group(1)
    names = ast.literal_eval(names)
    assert len(names) >= 3 and "token_embd.weight" in names


def test_reference_numbers_match_the_readme():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    readme = (M / "README.md").read_text()
    m = ref["models"]
    sizes = " | ".join(f"{m[k]['size_gb']:.2f} GB" for k in ("f16", "q8_0", "q4_k_m"))
    assert f"| size | – | {sizes} |" in readme
    for k in ("f16", "q8_0", "q4_k_m"):
        mm = m[k]["mmlu"]
        assert f"{100 * mm['value']:.1f}% ({100 * mm['low']:.1f}–{100 * mm['high']:.1f})" in readme
    d = ref["diffs"]["q4_k_m"]["mmlu"]
    assert (
        f"−{-100 * d['diff']:.1f} points (−{-100 * d['low']:.1f} to −{-100 * d['high']:.1f})"
        in readme
    )
    assert f"keeps {100 * ref['mmlu_q4_ratio']:.0f}% of F16's MMLU" in readme
    assert ref["pass"]["passed"] and ref["q8_bytes_match"] and not ref["tiny"]


def test_run_time_and_peak_are_stated_the_same_everywhere():
    docstring = (M / "export.py").read_text().split("\n", 1)[0]
    texts = {
        "export.py": docstring,
        "README": (M / "README.md").read_text(),
        "module.toml": (M / "module.toml").read_text(),
        "lesson": _markdown(),
    }
    for name, text in texts.items():
        assert "about 4 minutes" in text.lower(), f"{name} should say 'about 4 minutes'"
    for name in ("README", "module.toml", "lesson"):
        assert "about 10 GB" in texts[name], f"{name} should say 'about 10 GB'"


def test_llama_cpp_install_is_named_everywhere_it_is_needed():
    for path in (M / "README.md", M / "module.toml", M / "gguf_file.py"):
        assert "brew install llama.cpp" in path.read_text(), path.name
    assert "brew install llama.cpp" in _markdown()
