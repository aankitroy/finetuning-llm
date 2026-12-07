"""M19 is written for beginners who have done M1 to M8: these pin the structure that makes it so.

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

M = REPO_ROOT / "modules" / "m19_image_generation"
STARTER_NB = M / "starter" / "lesson.ipynb"

SECTIONS = [
    "## 0. A model that removes noise",
    "## 1. ftbot",
    "## 2. Latents",
    "## 3. Adding noise",
    "## 4. Removing noise",
    "## 5. Words and guidance",
    "## 6. Ask it for ftbot",
    "## 7. What LoRA trains",
    "## 8. Measuring pictures, and what training did",
    "## 9. Your turn",
]

TERMS = [
    "diffusion model", "VAE", "latents", "U-Net", "scheduler", "forward process", "x0", "seed",
    "cross-attention", "self-attention", "classifier-free guidance", "trigger word", "CLIP",
    "paired", "LoRA", "overfitting", "language drift", "safety checker",
]  # fmt: skip

GLOSSARY = [
    "diffusion model", "VAE", "latents", "U-Net", "scheduler", "noise schedule",
    "forward process", "x0", "seed", "cross-attention", "self-attention", "guidance",
    "trigger word", "CLIP", "language drift", "safety checker",
]  # fmt: skip

EXERCISES = ["latent_shape", "noise_schedule", "add_noise", "predict_x0", "is_lora_target",
             "cosine_to_set"]  # fmt: skip

SYNTAX = [
    "`height % factor`",
    "`np.linspace(a, b, n) ** 2`",
    "`np.cumprod(1 - betas)`",
    "`alpha_bar ** 0.5 * x0`",
    '`parts[-2:] == ["to_out", "0"]`',
    "`r / np.linalg.norm(r, axis=1, keepdims=True)`",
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
    assert "cumprod" not in hints["2"] and "linalg" not in hints["6"]
    assert sol["q1"]["answer"] not in hints["q1"] and sol["q6"]["answer"] not in hints["q6"]


def test_lesson_shows_the_tools_the_exercises_need():
    code = _code()
    for tool in ["pipe.vae.encode(", "np.linspace(0.00085**0.5, 0.012**0.5, 1000) ** 2",
                 "np.cumprod(1 - betas)", "a**0.5 * latents + (1 - a) ** 0.5 * noise",
                 "(x - (1 - a) ** 0.5 * noise_guess) / a**0.5",
                 'parts[-2:] == ["to_out", "0"]', "np.linalg.norm(centre)"]:  # fmt: skip
        assert tool in code, f"the lesson never shows {tool}"


def test_lesson_never_trains():
    code = _code()
    for word in ("add_adapter", "get_peft_model", ".backward()", "optimizer", "train.main("):
        assert word not in code, word


def test_lesson_runs_top_to_bottom(tmp_path, monkeypatch):
    """Runs where the Mac's GPU works; uses the reference run (no outputs of yours)."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    torch = pytest.importorskip("torch")
    pytest.importorskip("diffusers")
    if not torch.backends.mps.is_available():
        pytest.skip("needs the Mac's GPU (MPS)")
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path / "outputs"))
    ignore = shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__", "video")
    work = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "common", work / "common", ignore=ignore)
    shutil.copytree(M, work / "modules" / M.name, ignore=ignore)
    nb = nbformat.read(work / "modules" / M.name / "starter" / "lesson.ipynb", as_version=4)
    client = nbclient.NotebookClient(nb, timeout=900, kernel_name="python3",
                                     resources={"metadata": {"path": str(work / "modules" / M.name)}})  # fmt: skip
    client.execute()
    text = "".join(o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    assert "lesson done" in text and "latents: (1, 4, 64, 64) = 16384 numbers" in text
    assert "same as the model's own schedule: True" in text and "32 attention layers, 128" in text
    assert "from data/reference_run.json" in text


def test_readme_states_the_checkpoints_targets():
    readme = (M / "README.md").read_text()
    test = M / "tests" / "test_checkpoint.py"
    assert f"(by more than **+{_const(test, 'MAX_OTHERS_CLOSER'):.2f}**)" in readme
    assert f"by at most **{_const(test, 'MAX_OTHERS_WORDS_DROP'):.2f}**" in readme
    assert f"less than **{100 * _const(test, 'MAX_RELOAD_DIFF'):.0f}%**" in readme
    assert f"under {_const(test, 'MAX_PEAK_GB'):.0f} GB" in readme


def test_reference_numbers_match_the_readme():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    readme = (M / "README.md").read_text()
    c, d = ref["compare"], ref["paired"]
    row = (f"| asking for ftbot (18) | {c['base']['value']:.3f} ({c['base']['low']:.3f} to "
           f"{c['base']['high']:.3f}) | {c['tuned']['value']:.3f} ({c['tuned']['low']:.3f} to "
           f"{c['tuned']['high']:.3f}) | +{d['diff']:.3f} (+{d['low']:.3f} to +{d['high']:.3f}) |")  # fmt: skip
    assert row in readme, row
    assert (
        f"| other prompts (8) | {ref['others_sim_base']:.3f} | {ref['others_sim_tuned']:.3f} |"
        in readme
    )
    assert f"{ref['others_text_base']:.3f} → {ref['others_text_tuned']:.3f}" in readme
    assert f"{ref['trainable']:,} LoRA numbers" in readme
    assert f"trained in {round(ref['train_seconds'])} s" in readme
    assert f"peak {ref['peak_gb']:.1f} GB" in readme
    assert not ref["tiny"] and ref["data"] == "ftbot" and ref["paired"]["above_zero"]
    assert ref["reload_diff"] < 0.01 and ref["steps"] == 400 and ref["rank"] == 8
    v = ref["variants"]["rank4"]
    assert f"| `--rank 4` | {v['trainable']:,} | {v['sim_tuned']:.3f} |" in readme


def test_the_video_uses_the_reference_numbers():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    js = (M / "video" / "scenes.js").read_text()
    c, d = ref["compare"], ref["paired"]
    assert (f"trigger: {{ base: {c['base']['value']:.3f}, tuned: {c['tuned']['value']:.3f}, "
            f"diff: {d['diff']:.3f}, low: {d['low']:.3f}, high: {d['high']:.3f} }}") in js  # fmt: skip
    assert f"base: {ref['others_sim_base']:.3f}, tuned: {ref['others_sim_tuned']:.3f}" in js
    assert f"seconds: {round(ref['train_seconds'])}" in js
    assert f"gb: {ref['peak_gb']:.1f}" in js


def test_run_time_and_memory_are_stated_the_same_everywhere():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    minutes, gb = f"about {ref['minutes_stated']} minutes", f"about {ref['gb_stated']} GB"
    texts = {"train.py": (M / "train.py").read_text().split('"""', 2)[1],
             "README": (M / "README.md").read_text(), "module.toml": (M / "module.toml").read_text(),
             "video": (M / "video" / "script.toml").read_text().replace("seventeen", "17")}  # fmt: skip
    for name, text in texts.items():
        assert minutes in text, f"{name} should say {minutes!r}"
        if name in ("train.py", "README"):
            assert gb in text, f"{name} should say {gb!r}"
    assert f"about {ref['gb_stated']} GB" in texts["module.toml"]


def test_the_contact_sheet_is_small():
    assert (M / "data" / "compare.jpg").stat().st_size < 300_000


def test_the_checkpoint_passes_on_the_reference_run_and_fails_on_a_drifted_one(tmp_path):
    ref = json.loads((M / "data" / "reference_run.json").read_text())

    def check(run):
        out = tmp_path / "outputs"
        (out / "m19").mkdir(parents=True, exist_ok=True)
        (out / "m19" / "run.json").write_text(json.dumps(run))
        env = {"FTCOURSE_OUTPUTS": str(out), "FTCOURSE_SOLUTIONS": "1", "PATH": "/usr/bin:/bin"}
        return subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-k",
             "moved or turn or words or loads_back or memory or scores_are_right or current",
             str(M / "tests" / "test_checkpoint.py")],
            env={**__import__("os").environ, **env}, capture_output=True, text=True, cwd=REPO_ROOT,
        )  # fmt: skip

    ok = check(ref)
    assert ok.returncode == 0 and "skipped" not in ok.stdout, ok.stdout
    drifted = {**ref, "others_sim_tuned": ref["others_sim_base"] + 0.05}
    bad = check(drifted)
    assert bad.returncode == 1 and "toward ftbot" in bad.stdout, bad.stdout
    reload = {**ref, "reload_diff": 0.02}
    assert check(reload).returncode == 1
    worse = {**ref, "others_text_tuned": ref["others_text_base"] - 0.05}
    assert check(worse).returncode == 1


def test_no_new_dependency_beyond_diffusers():
    for path in M.glob("*.py"):
        tree = ast.parse(path.read_text())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                 for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom) and n.module}  # fmt: skip
        assert not names & {"torchvision", "open_clip", "mflux", "datasets", "evaluate", "openai",
                            "requests", "accelerate", "compel"}, path  # fmt: skip
    assert "sys" in sys.modules


def test_the_modules_own_files_have_their_own_names():
    # one pytest run imports every module's helpers by bare name (`import mascot`): a name another
    # module also uses (M18's scoring.py) would hand M19 the wrong file
    mine = {p.name for p in M.glob("*.py")} - {"train.py", "exercises.py"}
    for other in (REPO_ROOT / "modules").glob("m*"):
        if other != M:
            clash = mine & {p.name for p in other.glob("*.py")}
            assert not clash, f"{other.name} also has {clash}"


def test_the_lesson_and_docs_say_the_right_numbers():
    text = _markdown()
    assert "few hundred thousand" not in text  # LoRA trains 1.6 million
    assert "99.8% noise" not in text  # 7% + 99.8% isn't how the mix works: √ᾱ is a multiplier
    assert "is how much of the picture is left" not in text
    starter = (M / "starter" / "exercises.py").read_text()
    assert "How much of the picture is left at each noise step" not in starter
    changelog = (REPO_ROOT / "CHANGELOG.md").read_text().split("- M18 ·")[0]
    assert "`scoring.py`" not in changelog and "`image_scoring.py`" in changelog
