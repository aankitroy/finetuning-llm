"""M18 is written for beginners who have done M1 to M8: these pin the structure that makes it so.

They read the *starter* copies, so a learner who has run the lesson or written
exercises doesn't break `make test`.
"""

import ast
import json
import re
import shutil
import subprocess
import sys
import tomllib

import pytest

from tests.conftest import REPO_ROOT

M = REPO_ROOT / "modules" / "m18_speech_to_text"
STARTER_NB = M / "starter" / "lesson.ipynb"

SECTIONS = [
    "## 0. A model that listens",
    "## 1. A clip",
    "## 2. A spectrogram",
    "## 3. Always 30 seconds",
    "## 4. The decoder's special tokens",
    "## 5. What the base model writes, and how to score it",
    "## 6. Why course words come out wrong",
    "## 7. What to train",
    "## 8. What training did",
    "## 9. Your turn",
]

TERMS = [
    "encoder-decoder", "encoder", "decoder", "cross-attention", "sample rate", "waveform",
    "spectrogram", "mel bands", "special tokens", "word error rate", "normalized", "frozen",
    "full fine-tune",
]  # fmt: skip

GLOSSARY = [
    "encoder-decoder", "encoder", "decoder", "cross-attention", "sample rate", "waveform",
    "spectrogram", "mel bands", "special tokens", "word error rate", "normalize", "frozen",
    "full fine-tune",
]  # fmt: skip

EXERCISES = ["n_frames", "pad_or_trim", "normalize", "word_errors", "transcript_labels",
             "is_trainable"]  # fmt: skip

SYNTAX = [
    "`round(seconds * sample_rate) // hop_length`",
    "`np.concatenate([audio, np.zeros(k, dtype=audio.dtype)])`",
    '`re.sub(r"[^a-z0-9]+", " ", text)`',
    "`d = [[0] * (m + 1) for _ in range(n + 1)]`",
    "`ids[1:] + [-100] * k`",
    '`name.startswith(("a.", "b."))`',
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


def test_lesson_matches_starter():
    changed = subprocess.run(
        ["git", "diff", "--quiet", "--", str(M / "lesson.ipynb")], cwd=REPO_ROOT
    ).returncode
    if changed == 1:  # 1 = differs; other codes mean no git checkout
        pytest.skip("you've run or edited the lesson")
    mine = [_src(c) for c in json.loads((M / "lesson.ipynb").read_text())["cells"]]
    assert mine == [_src(c) for c in _cells()]


def _const(path, name):
    return float(re.search(rf"^{name} = ([\d.e-]+)", path.read_text(), re.M).group(1))


def test_hints_are_nudges_not_solutions():
    hints = {
        str(e["id"]): e["hint"] for e in tomllib.loads((M / "hints.toml").read_text())["exercise"]
    }
    sol = tomllib.loads((M / "solutions" / "answers.toml").read_text())
    assert "re.sub(r" not in hints["3"] and "min(" not in hints["4"]
    assert "ids[1:]" not in hints["5"]
    assert sol["q1"]["answer"] not in hints["q1"] and sol["q6"]["answer"] not in hints["q6"]


def test_lesson_shows_the_tools_the_exercises_need():
    code = _code()
    for tool in ["round(seconds * 16000) // hop", "np.zeros(n - len(audio), dtype=audio.dtype)",
                 'r"[_\\-.\']"', 'r"[^a-z0-9]+"', "d[i - 1][j - 1] + cost", "ids[1:] + [-100]",
                 'startswith(("model.decoder.", "proj_out."))']:  # fmt: skip
        assert tool in code, f"the lesson never shows {tool}"


def test_lesson_never_trains():
    code = _code()
    for word in ("get_peft_model", ".backward()", "optimizer", "train.main("):
        assert word not in code, word


def test_lesson_runs_top_to_bottom(tmp_path, monkeypatch):
    """Runs where the Mac's GPU works and say exists; uses the reference run (no outputs of yours)."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    torch = pytest.importorskip("torch")
    if not torch.backends.mps.is_available() or not shutil.which("say"):
        pytest.skip("needs the Mac's GPU (MPS) and macOS's say")
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path / "outputs"))
    ignore = shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__", "video")
    work = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "common", work / "common", ignore=ignore)
    shutil.copytree(M, work / "modules" / M.name, ignore=ignore)
    nb = nbformat.read(work / "modules" / M.name / "starter" / "lesson.ipynb", as_version=4)
    client = nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(work / "modules" / M.name)}})  # fmt: skip
    client.execute()
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "lesson done" in text and "(1, 80, 3000)" in text and "(1, 1500, 768)" in text


def _const(path, name):
    return float(re.search(rf"^{name} = ([\d.e/ -]+)$", path.read_text(), re.M).group(1).split()[0])


def test_readme_states_the_checkpoints_targets():
    readme = (M / "README.md").read_text()
    test = M / "tests" / "test_checkpoint.py"
    assert "MAX_RATIO = 2 / 3" in test.read_text() and "at most **two thirds**" in readme
    assert f"at least **{100 * _const(test, 'MIN_RELOAD'):.0f}%**" in readme
    assert f"under {_const(test, 'MAX_PEAK_GB'):.0f} GB" in readme


def test_reference_numbers_match_the_readme():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    readme = (M / "README.md").read_text()
    for name in ("base", "tuned"):
        e = ref["compare"][name]
        s = ref["scores"][name]
        row = (f"| {name} | {100 * e['value']:.1f}% ({100 * e['low']:.1f} to {100 * e['high']:.1f}) "
               f"| {s['errors']} / {s['words']} |")  # fmt: skip
        assert row in readme, row
    d = ref["compare"]["tuned - base"]
    assert f"Tuned − base: −{-100 * d['diff']:.1f} points" in readme
    assert not ref["tiny"] and ref["passed"] and ref["steps"] == 150
    for v in ref["variants"].values():
        assert f"{100 * v['wer_tuned']:.1f}%" in readme


def test_the_video_uses_the_reference_numbers():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    js = (M / "video" / "scenes.js").read_text()
    for name in ("base", "tuned"):
        e = ref["compare"][name]
        assert f"wer: {e['value']:.3f}, low: {e['low']:.3f}, high: {e['high']:.3f}" in js, name
    assert f"seconds: {round(ref['train_seconds'])}" in js


def test_run_time_and_memory_are_stated_the_same_everywhere():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    minutes, gb = f"about {ref['minutes_stated']} minutes", f"about {ref['gb_stated']} GB"
    clips = f"about {ref['clips_minutes_stated']} minutes"
    texts = {"train.py": (M / "train.py").read_text().split('"""', 2)[1],
             "README": (M / "README.md").read_text(), "module.toml": (M / "module.toml").read_text()}  # fmt: skip
    for name, text in texts.items():
        assert minutes in text, f"{name} should say {minutes!r}"
        assert clips in text, f"{name} should say {clips!r} for the clips"
        if name != "module.toml":
            assert gb in text, f"{name} should say {gb!r}"
    assert f"{ref['gb_stated']} GB" in texts["module.toml"]


def test_no_new_dependency():
    for path in M.glob("*.py"):
        tree = ast.parse(path.read_text())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                 for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom) and n.module}  # fmt: skip
        assert not names & {"librosa", "soundfile", "torchaudio", "jiwer", "datasets", "evaluate",
                            "openai", "requests"}, path  # fmt: skip
    assert "sys" in sys.modules
