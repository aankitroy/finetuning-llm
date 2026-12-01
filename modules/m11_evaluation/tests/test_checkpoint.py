"""M11 checkpoint: evaluation you can trust.

Run `uv run python modules/m11_evaluation/report.py` first, then `make check M=11`.
The exercise tests run in seconds and need nothing else.
"""

import pytest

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
