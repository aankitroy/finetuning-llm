"""M11's report.py: plain messages for missing steps, a cache that notices change, and scoring.

Uses temp folders and made-up replies only. The whole run, on tiny models, is in
test_module_solutions.py. Skipped where MLX isn't available.
"""

import importlib.util
import json
import sys

import pytest

from tests.conftest import REPO_ROOT

pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

M = REPO_ROOT / "modules" / "m11_evaluation"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def report():
    mod = _load(M / "report.py", "m11_report_under_test")
    if not mod.load_m07_train().HAS_MLX:
        pytest.skip("MLX needs an Apple-silicon Mac with a GPU")
    return mod


@pytest.fixture(scope="module")
def sol():
    return _load(M / "solutions" / "exercises.py", "m11_sol_for_report")


# --- Review Focus 1: missing earlier steps ---


def test_missing_m8_model_names_the_step(report, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    with pytest.raises(report.MissingStep, match=r"M8.*prepare\.py"):
        report.check_prerequisites(["q4-7b"], tiny=False)


def test_missing_m10_adapter_names_the_step(report, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    with pytest.raises(report.MissingStep, match=r"M10.*m10_sft/train\.py"):
        report.check_prerequisites(["m10"], tiny=False)


def test_rows_without_an_adapter_need_nothing(report, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    report.check_prerequisites(["instruct-1.5b", "base-1.5b"], tiny=False)


def test_only_accepts_known_rows(report):
    with pytest.raises(report.MissingStep, match="m9"):
        report.parse_only("m7,m9")
    assert report.parse_only("m7, instruct-1.5b") == ["instruct-1.5b", "m7"], "In report order"


# --- Review Focus 2: a stale cache ---


def test_cache_key_changes_when_the_adapter_does(report, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    adapter = tmp_path / "m07" / "mlx" / "adapter"
    adapter.mkdir(parents=True)
    (adapter / "adapters.safetensors").write_bytes(b"one")
    prompts = {"task": ["p"], "general": ["q"], "mmlu": ["r"]}
    k1 = report.cache_key("m7", prompts, tiny=False)
    assert report.cache_key("m7", prompts, tiny=False) == k1, "Nothing changed: same key"
    (adapter / "adapters.safetensors").write_bytes(b"two")
    assert report.cache_key("m7", prompts, tiny=False) != k1, "A retrained adapter: new key"
    assert report.cache_key("m7", {**prompts, "mmlu": ["s"]}, tiny=False) != report.cache_key(
        "m7", prompts, tiny=False
    ), "Different prompts (say, a changed mmlu_prompt): new key"


def test_stale_generations_are_not_reused(report, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    report.save_generations("instruct-1.5b", {"key": "old", "task": ["x"]})
    assert report.cached_generations("instruct-1.5b", "old") == {"key": "old", "task": ["x"]}
    assert report.cached_generations("instruct-1.5b", "new") is None
    assert report.cached_generations("m7", "old") is None


# --- getting the rewrite out of a reply ---


def test_rewrite_of_format_rows_falls_back_to_the_raw_reply(report):
    assert report.rewrite_of("Plain: We use it.\nRemoved: leverage", fmt=True) == "We use it."
    assert report.rewrite_of("We leverage it, said the CEO", fmt=True) == (
        "We leverage it, said the CEO"
    ), "Not in the format: the raw reply, so the judge sees what the model wrote"
    assert report.rewrite_of("Plain: We use it.\nRemoved: none", fmt=False) == (
        "Plain: We use it.\nRemoved: none"
    ), "Rows without the format use the raw reply as it is"


def test_score_row(report, sol):
    ex5 = _load(REPO_ROOT / "modules" / "m05_full_finetune" / "solutions" / "exercises.py", "e5")
    data = {
        "task": [{"jargon": "We leverage it.", "plain": "We use it."}] * 2,
        "general": [{"question": "Capital of France?", "expect": "paris"}],
        "mmlu": [{"answer": "B"}, {"answer": "C"}],
    }
    gens = {
        "task": ["Plain: We use it.\nRemoved: leverage", "Sure! We leverage it."],
        "general": ["It is Paris."],
        "mmlu": ["B", "A"],
    }
    got = report.score_row(sol, ex5, gens, data, ["leverage"], fmt=True)
    m = got["metrics"]
    assert m["format_rate"]["value"] == pytest.approx(0.5)
    assert m["buzzword_free"]["value"] == pytest.approx(0.5)
    assert m["single_rewrite"]["value"] == pytest.approx(0.5), "The Plain line is one rewrite"
    assert m["general"]["value"] == pytest.approx(1.0), "contains_match"
    assert m["mmlu"]["value"] == pytest.approx(0.5)
    for metric in m.values():
        assert metric["low"] <= metric["value"] <= metric["high"]
    assert got["per_prompt"]["mmlu"] == [1.0, 0.0], "Kept per prompt, for the paired comparison"
    no_fmt = report.score_row(sol, ex5, gens, data, ["leverage"], fmt=False)["metrics"]
    assert "format_rate" not in no_fmt


# --- Review Focus 3 and 5: the judge ---


def test_judge_summary(report, sol):
    ab = ["1", "1", "2", "tie", None, "1"]  # tuned shown first
    ba = ["2", "1", "1", "tie", "2", "2"]  # tuned shown second
    got = report.judge_summary(sol, ab, ba)
    assert (got["wins"], got["ties"], got["losses"]) == (2, 3, 1)
    assert got["position_bias_rate"] == pytest.approx(1 / 6, abs=1e-4), (
        "Prompt 2 picked position 1 both times: the order, not the rewrite, decided"
    )
    assert got["unparsed"] == 1
    assert got["win_rate"] == pytest.approx(2 / 6, abs=1e-4)
    assert got["score"]["low"] <= got["score"]["value"] <= got["score"]["high"]
    assert got["score"]["value"] == pytest.approx((2 + 0.5 * 3) / 6, abs=1e-4), (
        "win 1, tie 0.5, loss 0"
    )


def test_the_judge_answers_briefly(report):
    assert report.JUDGE_MAX_NEW <= 32, "A verdict is one word: a rambling judge must be cut off"


def test_unwritten_exercise_is_caught_before_loading(report):
    starter = _load(M / "starter" / "exercises.py", "m11_starter")
    ex5 = _load(REPO_ROOT / "modules" / "m05_full_finetune" / "solutions" / "exercises.py", "e5b")
    ex7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "e7b")
    with pytest.raises(NotImplementedError, match="Exercise 1"):
        report.preflight(starter, ex5, ex7)


def test_unwritten_m5_exercise_is_named(report, sol):
    ex5 = _load(REPO_ROOT / "modules" / "m05_full_finetune" / "starter" / "exercises.py", "e5s")
    ex7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "e7c")
    with pytest.raises(NotImplementedError):
        report.preflight(sol, ex5, ex7)


def test_markdown_table_has_every_row(report):
    rows = {
        r: {"metrics": {"chrf": {"value": 50.0, "low": 45.0, "high": 55.0}}}
        for r in ("instruct-1.5b", "m7")
    }
    md = report.markdown({"rows": rows, "pairs": {}, "summary": {}})
    assert "instruct-1.5b" in md and "m7" in md and "50.0 (45.0–55.0)" in md
    json.dumps(md)


# --- MMLU is scored on the plain prompt, not in chat form ---


class _Tok:
    """Just enough tokenizer: a text is its own single "token", and no chat template allowed."""

    def encode(self, text, add_special_tokens=True):
        return [text]

    def apply_chat_template(self, *a, **k):
        raise AssertionError("MMLU is scored without the chat template")


def test_mmlu_uses_the_plain_prompt_and_spaced_letters(report):
    assert report.mmlu_ids(_Tok(), "Q?\nAnswer:", tiny=False) == ["Q?\nAnswer:"]
    assert report.letter_ids(_Tok(), tiny=False) == [" A", " B", " C", " D"], (
        "After 'Answer:' the next token is the letter with its space"
    )


def test_score_row_reports_letter_mass(report, sol):
    ex5 = _load(REPO_ROOT / "modules" / "m05_full_finetune" / "solutions" / "exercises.py", "e5m")
    data = {
        "task": [{"jargon": "x", "plain": "y"}],
        "general": [{"question": "q", "expect": "a"}],
        "mmlu": [{"answer": "A"}, {"answer": "B"}],
    }
    gens = {"task": ["y"], "general": ["a"], "mmlu": ["A", "A"], "mmlu_letter_mass": [0.9, 0.7]}
    got = report.score_row(sol, ex5, gens, data, [], fmt=False)
    assert got["metrics"]["mmlu_letter_mass"]["value"] == pytest.approx(0.8), (
        "How much of the model's probability went to the four letters: near 0 means the "
        "score is meaningless"
    )
