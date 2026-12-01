"""M11 exercises: reference solutions."""

import re

import numpy as np

ARTICLES = {"a", "an", "the"}
LETTERS = ["A", "B", "C", "D"]


def normalize(text):
    text = text.lower()
    text = "".join(c if c.isalnum() else " " for c in text)
    return " ".join(w for w in text.split() if w not in ARTICLES)


def exact_match(pred, expect):
    return normalize(pred) == normalize(expect)


def contains_match(pred, expect):
    p = " " + normalize(pred) + " "
    e = " " + normalize(expect) + " "
    return e in p


PREAMBLE = re.compile(r"^(sure|certainly|of course|okay|ok|here's|here is|here are)\b", re.I)
LIST_ITEM = re.compile(r"^\s*([-*•]|\d+[.)])\s")


def is_single_rewrite(text):
    t = text.strip()
    if not t:
        return False
    if "\n" in t:
        return False
    if PREAMBLE.match(t) or LIST_ITEM.match(t):
        return False
    if len(t) > 1 and t.startswith('"') and t.endswith('"'):
        return False
    return True


def mmlu_prompt(item):
    lines = ["Answer with the letter of the correct choice only.", "", item["question"]]
    for letter, choice in zip(LETTERS, item["choices"], strict=True):
        lines.append(f"{letter}. {choice}")
    lines.append("Answer:")
    return "\n".join(lines)


def pick_letter(logprobs):
    return max(LETTERS, key=lambda letter: logprobs[letter])


def judge_prompt(source, first, second):
    return (
        f"Original: {source}\n"
        f"Rewrite 1: {first}\n"
        f"Rewrite 2: {second}\n\n"
        "Which rewrite keeps the meaning of the original in plainer English? "
        "Answer with only 1, 2, or tie."
    )


VERDICT = re.compile(r"^(?:answer|verdict)?\s*:?\s*(?:rewrite\s+)?(1|2|tie)\b(.*)", re.S)


def parse_verdict(text):
    t = text.lower().replace("*", "").strip()
    m = VERDICT.match(t)
    if not m:
        return None
    if re.match(r"\s*(or|/)", m.group(2)):
        return None
    return m.group(1)


def combine_orders(verdict_ab, verdict_ba):
    if (verdict_ab, verdict_ba) == ("1", "2"):
        return "a"
    if (verdict_ab, verdict_ba) == ("2", "1"):
        return "b"
    return "tie"


def bootstrap_ci(scores, n=1000, seed=0):
    scores = np.asarray(scores, dtype=float)
    if len(scores) == 0:
        raise ValueError("bootstrap_ci needs at least one score")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(scores), size=(n, len(scores)))
    means = scores[idx].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def paired_difference(scores_a, scores_b, n=1000, seed=0):
    a = np.asarray(scores_a, dtype=float)
    b = np.asarray(scores_b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("paired_difference needs two lists of the same, non-zero length")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": float(a.mean() - b.mean()),
        "low": float(low),
        "high": float(high),
        "excludes_zero": bool(low > 0 or high < 0),
    }
