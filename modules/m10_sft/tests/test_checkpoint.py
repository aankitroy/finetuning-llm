"""M10 checkpoint: turn a base model into your rewrite assistant.

Run `uv run python modules/m10_sft/train.py` first, then `make check M=10`.
The exercise tests run in seconds and need nothing else.
"""

import hashlib
import json
import os

import pytest
from conftest import MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric

BUZZWORDS = ["leverage", "synergy", "circle back", "going forward", "bandwidth"]
SYSTEM = "Rewrite it."
PAIRS = [
    {"jargon": "Going forward we will leverage our synergy.", "plain": "We'll work together."},
    {"jargon": "Please share the report by Friday.", "plain": "Send the report by Friday."},
    {
        "jargon": "Let's circle back when you have bandwidth.",
        "plain": "Let's talk when you're free.",
    },
]
START, END = [1, 2, 3], 9  # stand-ins for "<|im_start|>assistant\n" and <|im_end|>


# --- exercise 1 ---


def test_format_reply(ex):
    got = ex.format_reply(PAIRS[0], BUZZWORDS)
    assert got == "Plain: We'll work together.\nRemoved: going forward, leverage, synergy", (
        f"Two lines: 'Plain: ' + the rewrite, then 'Removed: ' + the buzzwords in the order they "
        f"appear, joined with ', '. Got {got!r}"
    )
    assert ex.format_reply(PAIRS[1], BUZZWORDS) == (
        "Plain: Send the report by Friday.\nRemoved: none"
    ), "With no buzzwords, the second line is 'Removed: none'"
    assert not ex.format_reply(PAIRS[2], BUZZWORDS).endswith("\n"), "Nothing after the second line"


# --- exercise 2 ---


def test_build_chat(ex):
    chat = ex.build_chat(PAIRS, SYSTEM, BUZZWORDS)
    msgs = chat["messages"]
    roles = [m["role"] for m in msgs]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user", "assistant"], (
        f"A system turn, then user and assistant for each pair, in order: {roles}"
    )
    assert msgs[0]["content"] == SYSTEM
    assert msgs[3]["content"] == PAIRS[1]["jargon"], "The user says the jargon"
    assert msgs[4]["content"] == ex.format_reply(PAIRS[1], BUZZWORDS), (
        "The assistant answers with format_reply"
    )
    one = ex.build_chat(PAIRS[:1], SYSTEM, BUZZWORDS)["messages"]
    assert [m["role"] for m in one] == ["system", "user", "assistant"]


# --- exercise 3 ---


def test_assistant_mask_every_reply_and_its_end(ex):
    #       system ... | header  | reply  end | \n user ... end \n | header  | reply end | \n
    ids = [50, 51, 9, 7, 1, 2, 3, 60, 61, 9, 7, 52, 53, 9, 7, 1, 2, 3, 62, 9, 7]
    got = ex.assistant_mask(ids, START, END)
    want = [-100] * 7 + [60, 61, 9] + [-100] * 8 + [62, 9] + [-100]
    assert len(got) == len(ids), "One label per token"
    assert got[7:10] == [60, 61, 9], (
        "The first reply's tokens are labels, and so is its end token (9): that's how it learns "
        "to stop"
    )
    assert got[18:20] == [62, 9], "Every assistant reply is labelled, not just the first"
    assert got == want, (
        "Everything else (system, user, the assistant header itself, the newline after the end "
        f"token) is -100. Got {got}"
    )


def test_assistant_mask_ignores_a_user_turn_that_ends(ex):
    ids = [50, 9, 7, 52, 9]  # no assistant header at all
    assert ex.assistant_mask(ids, START, END) == [-100] * 5, (
        "An end token outside an assistant reply isn't a label"
    )


# --- exercise 4 ---


def _ex(n, tag):
    return ([tag] * n, [tag] * n)


def test_pack(ex):
    rows = ex.pack([_ex(3, 1), _ex(4, 2), _ex(5, 3), _ex(2, 4)], 8)
    assert [r[0] for r in rows] == [[1, 1, 1, 2, 2, 2, 2], [3, 3, 3, 3, 3, 4, 4]], (
        "Whole examples, one after another, while they fit in max_len; a new row when the next "
        f"one doesn't fit. Got {[r[0] for r in rows]}"
    )
    assert all(ids == labels for ids, labels in rows), "Labels stay lined up with their ids"


def test_pack_never_splits_and_cuts_a_long_one(ex):
    rows = ex.pack([_ex(3, 1), _ex(12, 2), _ex(3, 3)], 8)
    assert [r[0] for r in rows] == [[1, 1, 1], [2] * 8, [3, 3, 3]], (
        "An example longer than max_len is cut to max_len and gets a row of its own; the others "
        f"are never split. Got {[r[0] for r in rows]}"
    )
    assert ex.pack([], 8) == [], "No examples, no rows"


# --- exercise 5 ---


@pytest.mark.parametrize(
    "text, want",
    [
        ("Plain: We'll win.\nRemoved: leverage, going forward", ["leverage", "going forward"]),
        ("Plain: We'll win.\nRemoved: none", []),
        ("Plain: We'll win.\nRemoved: None", []),
        ("  Plain: We'll win.  \nRemoved: Leverage ,synergy \n", ["leverage", "synergy"]),
        ("Plain: We'll win.", None),
        ("Sure! Plain: We'll win.\nRemoved: none", None),
        ("Plain: We'll win.\nRemoved: none\nAnything else?", None),
        ("Plain: \nRemoved: none", None),
        ("Plain: We'll win.\nRemoved: ", None),
        ("plain: We'll win.\nremoved: none", None),
    ],
    ids=["two", "none", "None", "spaces", "one-line", "chatty", "third-line", "empty-plain",
         "empty-removed", "lowercase-keys"],
)  # fmt: skip
def test_parse_reply(ex, text, want):
    got = ex.parse_reply(text)
    if want is None:
        assert got is None, f"{text!r} isn't in the format: return None, not {got}"
    else:
        assert got == {"plain": "We'll win.", "removed": want}, f"{text!r} gave {got}"


# --- exercise 6 ---


def test_format_report(ex):
    replies = [
        {"text": "Plain: We'll work together.\nRemoved: going forward, leverage, synergy",
         "stopped": True},
        {"text": "Plain: Send it Friday.\nRemoved: none", "stopped": True},
        {"text": "Plain: Let's talk.\nRemoved: circle back", "stopped": True},
        {"text": "Plain: Let's talk.\nRemoved: circle back, bandwidth", "stopped": False},
    ]  # fmt: skip
    prompts = [p["jargon"] for p in PAIRS] + [PAIRS[2]["jargon"]]
    got = ex.format_report(replies, prompts, BUZZWORDS)
    assert got["n"] == 4
    assert got["stop_rate"] == pytest.approx(0.75)
    assert got["format_rate"] == pytest.approx(0.75), (
        "The last reply is well formed but ran out of tokens: it doesn't follow the format"
    )
    assert got["removed_exact_rate"] == pytest.approx(0.5), (
        "Replies 1 and 2 list exactly the buzzwords in their prompt; reply 3 misses one, and "
        "reply 4 doesn't count (it didn't stop)"
    )


# --- the run ---

FORMAT_RATE = 0.90  # replies in the format, and the model stopped (COURSE.md's 90%)
STOP_RATE = 0.90  # replies the model ended itself
REMOVED_EXACT = 0.45  # replies whose Removed line names exactly the right buzzwords (ref: 0.62)
RELOAD_SHARE = 0.95  # the reloaded adapter gives the same reply for this share of prompts
MAX_PEAK_GB = 18.0  # the reference run peaked at about 15 GB
MODEL = "Qwen/Qwen2.5-1.5B"  # the base model: M10 is about turning one into an assistant


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), "Nothing from train.py yet. Run: uv run python modules/m10_sft/train.py"
    return json.loads(f.read_text())


def test_sft_run_follows_the_format(outputs):
    s = _run(outputs)
    for key in ("final_loss", "peak_mem_gb", "tokens_per_sec", "trainable_pct", "format_rate"):
        report_metric(key, s[key])
    solutions = bool(os.environ.get("FTCOURSE_SOLUTIONS"))
    if not solutions:
        assert not s["tiny"], "That was a --tiny run. Run train.py without --tiny."
        assert not s["used_solutions"], "That run used the reference solutions; use your own code."
        now = hashlib.sha256((MODULE_DIR / "exercises.py").read_bytes()).hexdigest()
        assert s["exercises_sha256"] == now, (
            "exercises.py has changed since your last train.py run. Run it again."
        )
    m09 = outputs.parent / "m09" / "train.jsonl"
    assert m09.exists() and hashlib.sha256(m09.read_bytes()).hexdigest() == s["m09_train_sha256"], (
        "Your M9 dataset changed since this run (or is gone). Run train.py again."
    )
    assert s["trainable"] > 0 and s["end_token"], (
        "That was a stretch run (--no-end-token). Run train.py as is for the checkpoint."
    )
    need = round(RELOAD_SHARE * s["reload_total"])
    assert s["reload_matches"] >= need, (
        f"The adapter loaded back from disk gave the same reply for only {s['reload_matches']} "
        f"of {s['reload_total']} prompts: check your M7 load_mlx_adapter"
    )
    if s["tiny"]:
        return
    assert s["model"] == MODEL, f"M10 tunes the base model {MODEL}, not {s['model']}"
    assert s["format_rate"] >= FORMAT_RATE, (
        f"{100 * s['format_rate']:.0f}% of the replies followed the format (two lines, and the "
        f"model stopped); at least {100 * FORMAT_RATE:.0f}%, please. If it never stops, check "
        "that assistant_mask labels the end token"
    )
    assert s["stop_rate"] >= STOP_RATE, (
        f"The model ended only {100 * s['stop_rate']:.0f}% of its replies itself: check that "
        "assistant_mask gives the end token its label"
    )
    assert s["removed_exact_rate"] >= REMOVED_EXACT, (
        f"Only {100 * s['removed_exact_rate']:.0f}% of the Removed lines named exactly the right "
        f"buzzwords; at least {100 * REMOVED_EXACT:.0f}%. Check format_reply's second line"
    )
    assert s["peak_mem_gb"] <= MAX_PEAK_GB, (
        f"Training peaked at {s['peak_mem_gb']:.1f} GB; the budget is {MAX_PEAK_GB:g} GB. "
        "Close the lesson notebook and other big apps, then run it again"
    )
    assert json.dumps(s["before"])  # recorded, for the before/after table


ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m10", qid)
    assert ok, message
