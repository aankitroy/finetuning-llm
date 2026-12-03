"""The M13 problems: arithmetic word problems made by code, so every answer is known exactly.

Five templates, three or four steps each, with two-digit multiplications. `make_splits` gives
the training problems and the held-out test problems, which never share a question.
"""

import random

SYSTEM = (
    "Solve the problem. Think step by step, briefly. On the last line write only "
    "'Answer: ' followed by the number."
)

NAMES = ["Ria", "Tom", "Aisha", "Ken", "Lena", "Omar", "Mei", "Sam", "Priya", "Leo"]
ITEMS = ["pens", "apples", "stickers", "marbles", "cards", "books", "shells", "coins"]
BOXES = ["boxes", "bags", "packs", "jars", "crates"]

TRAIN_SEED = 1
TEST_SEED = 123
N_TRAIN = 4000
N_TEST = 500


def _boxes(r):
    n, it, bx = r.choice(NAMES), r.choice(ITEMS), r.choice(BOXES)
    a, b = r.randint(12, 48), r.randint(13, 39)
    c, d = r.randint(3, 9), r.randint(11, 29)
    q = (
        f"{n} has {a} {bx} with {b} {it} in each, and buys {c} more {bx} with {d} {it} in each. "
        f"Then {n} gives away {a + c} {it}. How many {it} does {n} have now?"
    )
    return q, a * b + c * d - (a + c)


def _change(r):
    n = r.choice(NAMES)
    p1, q1, p2, q2 = r.randint(11, 39), r.randint(12, 28), r.randint(6, 19), r.randint(13, 31)
    cost = p1 * q1 + p2 * q2
    paid = (cost // 100 + 1) * 100 + r.choice([0, 100, 200])
    q = (
        f"{n} buys {q1} chairs at ${p1} each and {q2} lamps at ${p2} each, and pays with "
        f"${paid}. How many dollars of change does {n} get?"
    )
    return q, paid - cost


def _wages(r):
    n = r.choice(NAMES)
    a, d, b, e = r.randint(14, 47), r.randint(12, 30), r.randint(11, 25), r.randint(6, 15)
    earned = a * d + b * e
    rent = r.randint(50, min(300, earned - 1))
    q = (
        f"{n} earns ${a} a day for {d} days, then ${b} a day for {e} more days, and spends "
        f"${rent} on rent. How many dollars does {n} have left?"
    )
    return q, earned - rent


def _share(r):
    n, it = r.choice(NAMES), r.choice(ITEMS)
    k, each = r.randint(13, 29), r.randint(14, 37)
    extra = r.randint(1, k - 1)
    total = k * each + extra
    g = r.randint(11, 40)
    q = (
        f"{n} has {total} {it} and {g} more arrive. {n} puts the {g} new ones aside, then shares "
        f"the other {total} equally among {k} friends, keeping the remainder. How many {it} does "
        f"{n} keep in total, including the ones put aside?"
    )
    return q, extra + g


def _garden(r):
    n = r.choice(NAMES)
    w, h, c, s = r.randint(12, 45), r.randint(11, 38), r.randint(3, 9), r.randint(25, 99)
    q = (
        f"A garden is {w} metres by {h} metres. {n} plants {c} flowers per square metre and then "
        f"removes {s} flowers. How many flowers are left?"
    )
    return q, w * h * c - s


TEMPLATES = [_boxes, _change, _wages, _share, _garden]


def make_problems(n: int, seed: int) -> list[dict]:
    """n problems, {"question": ..., "answer": int}, the same for the same seed."""
    r = random.Random(seed)
    out = []
    for i in range(n):
        question, answer = TEMPLATES[i % len(TEMPLATES)](r)
        out.append({"question": question, "answer": answer})
    r.shuffle(out)
    return out


def make_splits(n_train: int = N_TRAIN, n_test: int = N_TEST) -> tuple[list[dict], list[dict]]:
    """(train, test): the test problems, and training problems that never repeat one of them."""
    test = make_problems(n_test, TEST_SEED)
    seen = {p["question"] for p in test}
    train, extra = [], 0
    while len(train) < n_train:
        train = [p for p in make_problems(n_train + extra, TRAIN_SEED) if p["question"] not in seen]
        extra += 50
    return train[:n_train], test


def messages(question: str) -> list[dict]:
    """The chat messages for one problem: the system prompt, then the question."""
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
