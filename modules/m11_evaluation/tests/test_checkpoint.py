"""M11 checkpoint: evaluation you can trust.

Run `uv run python modules/m11_evaluation/report.py` first, then `make check M=11`.
The exercise tests run in seconds and need nothing else.
"""

import hashlib
import json
import os

import pytest
from conftest import MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric

# --- exercise 1 ---


@pytest.mark.parametrize(
    "text, want",
    [
        ("Paris", "paris"),
        ("  The   capital is PARIS!  ", "capital is paris"),
        ("An apple, a day.", "apple day"),
        ("It's 12:30", "it s 12 30"),
        ("", ""),
    ],
)
def test_normalize(ex, text, want):
    assert ex.normalize(text) == want, (
        f"Lowercase, punctuation becomes a space, drop a/an/the, single spaces: {text!r} gave "
        f"{ex.normalize(text)!r}"
    )


def test_exact_and_contains_match(ex):
    reply = "The capital of France is Paris."
    assert ex.exact_match("Paris.", "paris"), "Exact match ignores case and punctuation"
    assert not ex.exact_match(reply, "paris"), "A whole sentence is not an exact match for 'paris'"
    assert ex.contains_match(reply, "paris"), "contains_match finds the answer inside the reply"
    assert ex.contains_match("It is 144.", "144")
    assert not ex.contains_match("It is 1440.", "144"), (
        "Whole words only: '144' is not inside '1440'"
    )
    assert ex.contains_match("Answer: new york city", "New York"), "Several words, in order"
    assert not ex.contains_match("york new", "new york")


# --- exercise 2 ---


@pytest.mark.parametrize(
    "text, want",
    [
        ("We'll work together from now on.", True),
        ("  Send the report by Friday.  \n", True),
        ("Sure, here's the rewrite: Send it Friday.", False),
        ("Here is a plainer version: Send it Friday.", False),
        ("Certainly! Send it Friday.", False),
        ('"Send the report by Friday."', False),
        ("- Send the report\n- by Friday", False),
        ("1. Send the report by Friday.", False),
        ("Send the report by Friday.\n\nThis version drops the jargon.", False),
        ("", False),
    ],
    ids=["plain", "spaces", "sure", "here-is", "certainly", "quoted", "bullets", "numbered",
         "two-paragraphs", "empty"],
)  # fmt: skip
def test_is_single_rewrite(ex, text, want):
    assert ex.is_single_rewrite(text) is want, f"{text!r} should give {want}"


# --- exercise 3 ---

ITEM = {
    "subject": "astronomy",
    "question": "What is the closest star to Earth?",
    "choices": ["Sirius", "The Sun", "Proxima Centauri", "Vega"],
    "answer": "B",
}


def test_mmlu_prompt(ex):
    want = (
        "Answer with the letter of the correct choice only.\n\n"
        "What is the closest star to Earth?\n"
        "A. Sirius\n"
        "B. The Sun\n"
        "C. Proxima Centauri\n"
        "D. Vega\n"
        "Answer:"
    )
    got = ex.mmlu_prompt(ITEM)
    assert got == want, f"Got:\n{got}\n\nWanted:\n{want}"


# --- exercise 4 ---


def test_pick_letter(ex):
    assert ex.pick_letter({"A": -3.2, "B": -0.4, "C": -2.0, "D": -5.1}) == "B"
    assert ex.pick_letter({"A": -1.0, "B": -1.0, "C": -2.0, "D": -3.0}) == "A", (
        "On a tie, the first letter in A-D order"
    )
    assert ex.pick_letter({"D": -0.1, "C": -0.2, "B": -9.0, "A": -9.0}) == "D", (
        "The dict's order doesn't matter"
    )


# --- exercise 5 ---


def test_judge_prompt(ex):
    got = ex.judge_prompt("We leverage synergy.", "We work together.", "We synergize.")
    assert "We leverage synergy." in got, "The judge must see the original text"
    i, j = got.find("We work together."), got.find("We synergize.")
    assert 0 <= i < j, "The first rewrite comes before the second"
    assert "Rewrite 1" in got and "Rewrite 2" in got, "Label them Rewrite 1 and Rewrite 2"
    assert "tie" in got.lower(), "Tell the judge it may answer tie"


@pytest.mark.parametrize(
    "text, want",
    [
        ("1", "1"),
        ("2", "2"),
        ("Tie", "tie"),
        ("tie.", "tie"),
        ("**2**", "2"),
        ("Answer: 1.", "1"),
        ("Verdict: Rewrite 2", "2"),
        ("Rewrite 1 is clearer because it drops the jargon.", "1"),
        ("2\n\nExplanation: Rewrite 1 keeps a buzzword.", "2"),
        ("1 or 2", None),
        ("1/2", None),
        ("Both are equally good.", None),
        ("12", None),
        ("", None),
    ],
    ids=["one", "two", "Tie", "tie-dot", "bold", "answer-prefix", "verdict-prefix", "sentence",
         "explained", "or", "slash", "words", "twelve", "empty"],
)  # fmt: skip
def test_parse_verdict(ex, text, want):
    got = ex.parse_verdict(text)
    assert got == want, f"{text!r} should give {want!r}, got {got!r}"


# --- exercise 6 ---


@pytest.mark.parametrize(
    "ab, ba, want",
    [
        ("1", "2", "a"),
        ("2", "1", "b"),
        ("1", "1", "tie"),
        ("2", "2", "tie"),
        ("tie", "tie", "tie"),
        ("1", "tie", "tie"),
        ("tie", "1", "tie"),
        (None, "2", "tie"),
        ("1", None, "tie"),
    ],
)
def test_combine_orders(ex, ab, ba, want):
    got = ex.combine_orders(ab, ba)
    assert got == want, (
        f"a won in the first order ('1' = a) and the second ('2' = a) only if ({ab!r}, {ba!r}) is "
        f"('1', '2'). Got {got!r}, wanted {want!r}"
    )


# --- exercise 7 ---

SCORES = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]


def test_bootstrap_ci(ex):
    low, high = ex.bootstrap_ci(SCORES, n=1000, seed=0)
    assert isinstance(low, float) and isinstance(high, float), "Return two plain floats"
    assert low <= 0.7 <= high, "The interval contains the mean (0.7)"
    assert (low, high) == pytest.approx((0.4, 1.0)), (
        f"With rng = np.random.default_rng(seed), rng.integers(0, len(scores), size=(n, "
        f"len(scores))) and the 2.5th/97.5th percentiles, seed 0 gives (0.4, 1.0). Got "
        f"{(low, high)}"
    )
    assert ex.bootstrap_ci(SCORES, n=1000, seed=0) == (low, high), "Same seed, same interval"


def test_bootstrap_ci_edges(ex):
    assert ex.bootstrap_ci([0.5] * 8) == pytest.approx((0.5, 0.5)), "All equal: no spread"
    assert ex.bootstrap_ci([3.0]) == pytest.approx((3.0, 3.0)), "One score: no spread"
    with pytest.raises(ValueError):
        ex.bootstrap_ci([])


def test_bootstrap_ci_shrinks_with_more_prompts(ex):
    small = ex.bootstrap_ci(SCORES)
    big = ex.bootstrap_ci(SCORES * 10)
    assert big[1] - big[0] < small[1] - small[0], "Ten times the prompts, a narrower interval"


# --- exercise 8 ---


def test_paired_difference(ex):
    a = [0.9, 0.8, 0.7, 0.9, 0.6, 0.8, 0.9, 0.7, 0.8, 0.9]
    b = [0.5, 0.6, 0.4, 0.6, 0.5, 0.5, 0.7, 0.4, 0.6, 0.6]
    got = ex.paired_difference(a, b, n=1000, seed=0)
    assert set(got) == {"diff", "low", "high", "excludes_zero"}
    assert got["diff"] == pytest.approx(0.26), "diff is mean(a) - mean(b): 0.80 - 0.54"
    assert got["low"] > 0 and got["excludes_zero"], "a is better on every prompt: clearly above 0"
    assert isinstance(got["excludes_zero"], bool)


def test_paired_difference_same_lists(ex):
    got = ex.paired_difference(SCORES, SCORES)
    assert got == {"diff": 0.0, "low": 0.0, "high": 0.0, "excludes_zero": False}, (
        "The same scores twice: resample the same prompt indices for both lists, so every "
        f"difference is exactly 0. Got {got}"
    )


def test_paired_difference_noise(ex):
    a = [1, 0, 1, 0, 1, 0, 1, 1, 0, 1]
    b = [0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    got = ex.paired_difference(a, b)
    assert got["diff"] == pytest.approx(0.0)
    assert got["low"] < 0 < got["high"] and not got["excludes_zero"], (
        "Wins and losses that cancel out: the interval includes 0"
    )
    with pytest.raises(ValueError):
        ex.paired_difference([1, 0], [1, 0, 1])


# --- the run ---

ROWS = ["instruct-1.5b", "m7", "base-1.5b", "m10", "q4-7b", "m8"]
PAIRS = ["m7_vs_instruct-1.5b", "m10_vs_base-1.5b", "m8_vs_q4-7b"]
MMLU_N = sum(1 for _ in (MODULE_DIR / "data" / "mmlu.jsonl").open())
MAX_PEAK_GB = 12.0  # the reference run peaked at 8.0 GB (the 7B with an adapter)
MIN_LETTER_MASS = 0.5  # the reference models: 0.95 to 0.99


def _report(outputs):
    f = outputs / "report.json"
    assert f.exists(), "No report yet. Run: uv run python modules/m11_evaluation/report.py"
    return json.loads(f.read_text())


def test_report_compares_every_model(outputs):
    r = _report(outputs)
    for key in ("regression_score", "judge_win_rate", "position_bias_rate"):
        if key in r["summary"]:
            report_metric(key, r["summary"][key])
    if not os.environ.get("FTCOURSE_SOLUTIONS"):
        assert not r["tiny"], "That was a --tiny run. Run report.py without --tiny."
        assert not r["used_solutions"], "That run used the reference solutions; use your own code."
        now = hashlib.sha256((MODULE_DIR / "exercises.py").read_bytes()).hexdigest()
        assert r["exercises_sha256"] == now, (
            "exercises.py has changed since your last report.py run. Run it again (it reuses "
            "the saved replies, so it's quick)."
        )
    missing = [row for row in ROWS if row not in r["rows"]]
    assert not missing, (
        f"The report has no {', '.join(missing)}. Run report.py without --only, so all six "
        "models are in it."
    )
    assert sorted(r["pairs"]) == sorted(PAIRS), f"Three judged pairs, please: {sorted(r['pairs'])}"
    for row, data in r["rows"].items():
        for name, m in data["metrics"].items():
            assert m["low"] <= m["value"] <= m["high"], (
                f"{row} {name}: {m['value']} is outside its interval ({m['low']}, {m['high']}). "
                "Check bootstrap_ci (exercise 7)"
            )
    for name, p in r["pairs"].items():
        for metric, d in p["diffs"].items():
            assert d["low"] <= d["diff"] <= d["high"] or d["low"] == d["high"], (
                f"{name} {metric}: the difference {d['diff']} is outside its interval. Check "
                "paired_difference (exercise 8)"
            )
    if r["tiny"]:
        return
    assert r["mmlu_n"] == MMLU_N, f"All {MMLU_N} MMLU questions, not {r['mmlu_n']}"
    for row, data in r["rows"].items():
        mass = data["metrics"]["mmlu_letter_mass"]["value"]
        assert mass >= MIN_LETTER_MASS, (
            f"{row} put only {100 * mass:.0f}% of its probability on the four letters, so its "
            "MMLU pick means little. Check that mmlu_prompt ends with 'Answer:' (exercise 3)"
        )
    assert r["peak_mem_gb"] <= MAX_PEAK_GB, (
        f"A model peaked at {r['peak_mem_gb']:.1f} GB; the budget is {MAX_PEAK_GB:g} GB. Close "
        "the lesson notebook and other big apps, then run report.py --fresh"
    )


ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m11", qid)
    assert ok, message
