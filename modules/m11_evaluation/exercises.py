"""M11 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

Exercises 1 and 2 are metrics checked by code: does the reply contain the answer, is it a single
clean rewrite. 3 and 4 score the regression suite (MMLU) without generating any text. 5 and 6 are
the LLM judge and the fix for its position bias. 7 and 8 say how sure you can be of a score, and
of a difference between two models. report.py uses all eight, plus your M5 chrf and
count_buzzwords and your M7 load_mlx_adapter.

Check your work any time with:  make check M=11
Stuck?  make hint M=11 EX=1  (a nudge, logged on your dashboard)
"""

import re

import numpy as np  # noqa: F401  (exercises 7 and 8 use it)

ARTICLES = {"a", "an", "the"}
LETTERS = ["A", "B", "C", "D"]


def normalize(text):
    """Exercise 1a. Text in a form where small differences don't count.

    In plain words: lowercase it, turn every character that isn't a letter or a digit into a
    space, drop the words "a", "an" and "the", and join what's left with single spaces.
    "  The capital is PARIS!" becomes "capital is paris". See lesson section 2.
    """
    # 1. text = text.lower()
    # 2. text = "".join(c if c.isalnum() else " " for c in text)
    # 3. Keep the words (text.split()) that aren't in ARTICLES, joined with " "
    raise NotImplementedError("Exercise 1: normalize")


def exact_match(pred, expect):
    """Exercise 1b. True if the reply, normalized, is exactly the expected answer, normalized."""
    # 1. Return normalize(pred) == normalize(expect)
    raise NotImplementedError("Exercise 1: exact_match")


def contains_match(pred, expect):
    """Exercise 1c. True if the expected answer's words appear, in order, inside the reply.

    In plain words: "The capital of France is Paris." contains "paris". Whole words only: "1440"
    does not contain "144". Adding a space on each side of both normalized strings and looking
    for one inside the other does exactly that. See lesson section 2.
    """
    # 1. p = " " + normalize(pred) + " " and e = " " + normalize(expect) + " "
    # 2. Return e in p
    raise NotImplementedError("Exercise 1: contains_match")


PREAMBLE = re.compile(r"^(sure|certainly|of course|okay|ok|here's|here is|here are)\b", re.I)
LIST_ITEM = re.compile(r"^\s*([-*•]|\d+[.)])\s")


def is_single_rewrite(text):
    """Exercise 2. True if the reply is just one rewrite, with nothing wrapped around it.

    In plain words: after trimming spaces, the reply must not be empty, must be one line, must
    not start with chat like "Sure," or "Here is" (the PREAMBLE pattern), must not be a list
    item (LIST_ITEM) and must not be wrapped in quotes. A model that chats around its answer is
    harder to use, even when the rewrite inside is good. See lesson section 2.
    """
    # 1. t = text.strip(); if not t: return False
    # 2. If "\n" in t: return False   (a second line or paragraph)
    # 3. If PREAMBLE.match(t) or LIST_ITEM.match(t): return False
    # 4. If t starts and ends with '"' (and is longer than 1 character): return False
    # 5. Return True
    raise NotImplementedError("Exercise 2: is_single_rewrite")


def mmlu_prompt(item):
    """Exercise 3. One MMLU question as the text the model sees.

    In plain words: an instruction line, a blank line, the question, then each choice on its own
    line as "A. ...", "B. ...", "C. ...", "D. ...", and last "Answer:". The model's very next
    token is its pick. See lesson section 3.
    """
    # 1. lines = ["Answer with the letter of the correct choice only.", "", item["question"]]
    # 2. For each letter and choice (zip(LETTERS, item["choices"])): add f"{letter}. {choice}"
    # 3. Add "Answer:" and return the lines joined with "\n"
    raise NotImplementedError("Exercise 3: mmlu_prompt")


def pick_letter(logprobs):
    """Exercise 4. The model's answer: the letter it finds most likely.

    In plain words: logprobs maps "A".."D" to the log-probability of that letter being the
    next token. Return the letter with the highest one. If two are equal, the earlier letter
    (A before B) wins. See lesson section 3.
    """
    # 1. Return max(LETTERS, key=lambda letter: logprobs[letter])
    #    (max keeps the first of equal values, and LETTERS is in A-D order)
    raise NotImplementedError("Exercise 4: pick_letter")


def judge_prompt(source, first, second):
    """Exercise 5a. What the judge model is asked.

    In plain words: show the original text, then "Rewrite 1:" with the first rewrite and
    "Rewrite 2:" with the second, then ask which one says the same thing in plainer English.
    Tell it to answer with only 1, 2 or tie. See lesson section 6.
    """
    # 1. Return one string with, in this order:
    #    "Original: " + source
    #    "Rewrite 1: " + first
    #    "Rewrite 2: " + second
    #    A question: which rewrite keeps the meaning in plainer English? Answer 1, 2, or tie.
    raise NotImplementedError("Exercise 5: judge_prompt")


VERDICT = re.compile(r"^(?:answer|verdict)?\s*:?\s*(?:rewrite\s+)?(1|2|tie)\b(.*)", re.S)


def parse_verdict(text):
    """Exercise 5b. The judge's answer: "1", "2", "tie", or None if it isn't clear.

    In plain words: judges don't always answer cleanly. Lowercase the reply, take out markdown
    stars, then the VERDICT pattern finds a 1, 2 or tie at the start (after an optional
    "Answer:" or "Verdict:" and an optional "Rewrite"). Anything after it is fine ("2. Rewrite
    1 keeps a buzzword"), unless it goes on with "or" or "/" ("1 or 2"): that's not a verdict.
    See lesson section 6.
    """
    # 1. t = text.lower().replace("*", "").strip()
    # 2. m = VERDICT.match(t); if not m: return None
    # 3. If re.match(r"\s*(or|/)", m.group(2)): return None
    # 4. Return m.group(1)
    raise NotImplementedError("Exercise 5: parse_verdict")


def combine_orders(verdict_ab, verdict_ba):
    """Exercise 6. One verdict from asking the judge twice, once in each order.

    In plain words: verdict_ab was given with a shown first, verdict_ba with b shown first. A
    judge that likes whatever comes first says "1" both times. So a wins only if it won both
    times ("1" then "2"), b only if it won both times ("2" then "1"); anything else, including
    a None, is a tie. See lesson section 7.
    """
    # 1. If (verdict_ab, verdict_ba) == ("1", "2"): return "a"
    # 2. If (verdict_ab, verdict_ba) == ("2", "1"): return "b"
    # 3. Return "tie"
    raise NotImplementedError("Exercise 6: combine_orders")


def bootstrap_ci(scores, n=1000, seed=0):
    """Exercise 7. A 95% interval for the mean score: how much it could move by chance.

    In plain words: pretend the prompts you have are all the prompts there are. Draw a new set
    of the same size from them, with replacement, n times, and take each set's mean. The
    middle 95% of those means (from the 2.5th to the 97.5th percentile) is the interval.
    Raise ValueError for an empty list. See lesson section 4.
    """
    # 1. scores = np.asarray(scores, dtype=float); if len(scores) == 0: raise ValueError(...)
    # 2. rng = np.random.default_rng(seed)
    # 3. idx = rng.integers(0, len(scores), size=(n, len(scores)))   (n sets of indices)
    # 4. means = scores[idx].mean(axis=1)
    # 5. low, high = np.percentile(means, [2.5, 97.5]); return float(low), float(high)
    raise NotImplementedError("Exercise 7: bootstrap_ci")


def paired_difference(scores_a, scores_b, n=1000, seed=0):
    """Exercise 8. How much better a is than b on the same prompts, and how sure you can be.

    In plain words: both lists score the same prompts, in the same order. diff is mean(a) minus
    mean(b). For the interval, draw prompt indices exactly as in exercise 7 and use the same
    indices for both lists (that's what "paired" means), so each draw's difference compares
    the two models on the same prompts. excludes_zero is True when the whole interval is above
    0 or below 0: then the difference is unlikely to be luck. Raise ValueError if the lists
    differ in length. See lesson section 5.
    """
    # 1. a, b = np.asarray(scores_a, float), np.asarray(scores_b, float); check the lengths
    # 2. rng and idx as in exercise 7 (one idx, used for both)
    # 3. diffs = a[idx].mean(axis=1) - b[idx].mean(axis=1)
    # 4. low, high = np.percentile(diffs, [2.5, 97.5])
    # 5. Return {"diff": float(a.mean() - b.mean()), "low": float(low), "high": float(high),
    #            "excludes_zero": bool(low > 0 or high < 0)}
    raise NotImplementedError("Exercise 8: paired_difference")
