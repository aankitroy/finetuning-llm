"""M15 is written for beginners who have done M1 to M14: these pin the structure that makes it so.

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

M = REPO_ROOT / "modules" / "m15_serve"
STARTER_NB = M / "starter" / "lesson.ipynb"

SECTIONS = [
    "## 0. From a file to a service",
    "## 1. One request by hand",
    "## 2. Streaming",
    "## 3. Latency: time to first token, and percentiles",
    "## 4. Throughput vs latency",
    "## 5. Prompt caching",
    "## 6. Context length limits",
    "## 7. When things go wrong",
    "## 8. Fine-tune, prompt, or retrieve?",
    "## 9. Other servers, the same API",
    "## 10. Your task",
]

TERMS = [
    "model server", "clients", "slots", "OpenAI-compatible API", "streaming",
    "server-sent events (SSE)", "delta", "latency", "time to first token", "percentiles",
    "nearest-rank", "throughput", "continuous batching", "prompt caching", "smoke test",
    "retry with backoff", "Prompting", "Fine-tuning", "Retrieval (RAG, retrieval-augmented generation)",
]  # fmt: skip

GLOSSARY = [
    "model server", "OpenAI-compatible API", "streaming", "server-sent events (SSE)",
    "time to first token", "latency", "percentile (p50, p95)", "throughput", "slot",
    "continuous batching", "prompt caching", "context length", "retry with backoff", "smoke test",
    "RAG (retrieval-augmented generation)",
]  # fmt: skip

EXERCISES = ["chat_request", "read_stream", "fit_history", "percentile", "validate_reply",
             "with_retries"]  # fmt: skip

SYNTAX = [
    "`json.loads(text)`, `json.dumps(obj)`",
    "`yield piece`",
    "`messages[:1]`, `messages[1:-1]`, `messages[-1:]`",
    "`math.ceil(x)`",
    "`base_delay * 2**k`",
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
    assert "[DONE]" not in hints["2"] and "json.loads" not in hints["2"]
    assert "middle[2:]" not in hints["3"]
    assert "math.ceil" not in hints["4"]
    assert "2**k" not in hints["6"]
    assert "3.3" not in hints["q2"]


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


def _m14_file():
    outputs = Path(os.environ.get("FTCOURSE_OUTPUTS") or REPO_ROOT / "outputs")
    return outputs / "m14"


def test_lesson_runs_top_to_bottom(tmp_path, monkeypatch):
    """Runs where M14 has been run (it serves your M14 file); writes only to a temp folder."""
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    m14 = _m14_file()
    if not (m14 / "rewrite-q4_k_m.gguf").exists() or not shutil.which("llama-server"):
        pytest.skip("needs your M14 run (outputs/m14/rewrite-q4_k_m.gguf) and llama.cpp")
    out = tmp_path / "outputs"
    out.mkdir()
    (out / "m14").symlink_to(m14)
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(out))
    ignore = shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__", "video", "*.gguf")
    work = tmp_path / "repo"
    shutil.copytree(REPO_ROOT / "common", work / "common", ignore=ignore)
    for name in ("m05_full_finetune", "m10_sft", "m14_export", M.name):
        shutil.copytree(REPO_ROOT / "modules" / name, work / "modules" / name, ignore=ignore)
    nb = nbformat.read(work / "modules" / M.name / "starter" / "lesson.ipynb", as_version=4)
    client = nbclient.NotebookClient(nb, timeout=600, kernel_name="python3",
                                     resources={"metadata": {"path": str(work / "modules" / M.name)}})  # fmt: skip
    client.execute()
    assert "server stopped: True" in "".join(
        o.get("text", "") for c in nb.cells if c.cell_type == "code" for o in c.outputs
    )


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
        '"max_tokens": 96, "temperature": 0.0, "stream": False',
        'line.startswith("data: ")',
        '["choices"][0]["delta"].get("content")',
        "math.ceil(q / 100 * len(ordered))",
        "del trimmed[1:3]",
        "0.5 * 2**k",
        "except ConnectionError",
    ]:
        assert tool in code, f"the lesson never shows {tool}"


def test_lesson_stops_its_server():
    cells = _cells()
    assert "srv.start()" in _code()
    assert "srv.stop()" in _src(cells[-2]), "the last code cell stops the server"


def _const(path, name):
    return float(re.search(rf"^{name} = ([\d.e-]+)", path.read_text(), re.M).group(1))


def test_readme_and_lesson_state_the_checkpoints_targets():
    readme, lesson = (M / "README.md").read_text(), _markdown()
    test = M / "tests" / "test_checkpoint.py"
    speedup = f"{_const(test, 'MIN_SPEEDUP'):g}×"
    cache = f"{100 * _const(test, 'MAX_CACHE_SHARE'):.0f}%"
    fmt = f"{100 * _const(test, 'MIN_FORMAT'):.0f}%"
    assert f"at least **{speedup}**" in readme and f"at least {speedup}" in lesson
    assert f"at most **{cache}**" in readme and f"at most {cache}" in lesson
    assert f"at least **{fmt}**" in readme and f"at least {fmt}" in lesson


# --- specific to M15 ---


def test_checkpoint_and_bench_agree():
    bench, test = M / "bench.py", M / "tests" / "test_checkpoint.py"
    assert _const(bench, "SPEEDUP_MIN") == _const(test, "MIN_SPEEDUP")
    assert _const(bench, "CACHE_SHARE_MAX") == _const(test, "MAX_CACHE_SHARE")
    assert _const(bench, "FORMAT_MIN") == _const(test, "MIN_FORMAT")


def test_reference_numbers_match_the_readme():
    ref = json.loads((M / "data" / "reference_run.json").read_text())
    readme = (M / "README.md").read_text()
    for users, row in ref["throughput"]["users"].items():
        assert (f"| {users} | {row['tokens_per_sec']:.0f} | {row['requests_per_sec']:.1f} | "
                f"{row['p50_ms']:.0f} ms | {row['p95_ms']:.0f} ms |") in readme, users  # fmt: skip
    m = ref["compare"]["models"]
    assert (
        f"| your fine-tuned model | {100 * m['finetuned']['format_rate']['value']:.0f}% | {m['finetuned']['chrf']['value']:.1f}"
        in readme
    )
    d = ref["compare"]["finetuned_minus_few_shot"]["chrf"]
    assert f"+{d['diff']:.1f} (+{d['low']:.1f} to +{d['high']:.1f})" in readme
    ca = ref["caching"]
    assert f"{100 * ca['share']:.1f}% of the work" in readme
    assert ref["pass"]["passed"] and not ref["tiny"]


def test_run_time_and_memory_are_stated_the_same_everywhere():
    texts = {
        "bench.py": (M / "bench.py").read_text().split("\n", 1)[0],
        "README": (M / "README.md").read_text(),
        "module.toml": (M / "module.toml").read_text(),
        "lesson": _markdown(),
    }
    for name, text in texts.items():
        assert "about a minute" in text.lower(), f"{name} should say 'about a minute'"
    for name in ("README", "module.toml", "lesson"):
        assert "about 9 GB" in texts[name], f"{name} should say 'about 9 GB'"


def test_no_new_dependency():
    for path in (M / "client.py", M / "fake_server.py", M / "bench.py", M / "chat.py"):
        tree = ast.parse(path.read_text())
        names = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import)
                 for a in n.names} | {n.module.split(".")[0] for n in ast.walk(tree)
                 if isinstance(n, ast.ImportFrom) and n.module}  # fmt: skip
        assert "openai" not in names and "requests" not in names and "httpx" not in names, path


# --- final review fixes ---


def test_rerunning_the_first_cell_stops_the_old_server():
    first = next(_src(c) for c in _cells() if "srv.start()" in _src(c))
    assert first.index('if "srv" in globals()') < first.index("srv.start()")


def test_continuous_batching_is_defined_by_joining_and_leaving():
    readme, lesson = (M / "README.md").read_text(), _markdown()
    script = (M / "video" / "script.toml").read_text()
    for name, text in (("README", readme), ("lesson", lesson), ("video", script)):
        assert "join" in text and "leave" in text, f"{name}: say requests join and leave the batch"


def test_ollama_steps_are_in_the_right_order_and_place():
    readme, lesson = (M / "README.md").read_text(), _markdown()
    assert "num_ctx 4096" in readme
    assert "in the course folder" in readme
    assert "then `ollama serve`" not in lesson
