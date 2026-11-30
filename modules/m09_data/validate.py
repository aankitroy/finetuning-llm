"""Check a chat dataset before you train on it: the course's dataset validator.

    uv run python modules/m09_data/validate.py                  # checks outputs/m09/
    uv run python modules/m09_data/validate.py some/folder      # any folder with the three splits

Reads train.jsonl, val.jsonl and test.jsonl and checks:
  - schema: every line is {"messages": [...]}: an optional system turn, then user and assistant
    turns taking turns, ending with the assistant, each with some text
  - no duplicates in train: no two training examples with the same, or nearly the same, prompt
  - no leakage: no training example nearly matches a val or test example (prompt or answer), and
    val and test don't overlap
  - lengths: every prompt and answer within bounds, and the training answers about as long, in
    the middle, as the test answers

It uses its own MinHash, not yours, so a bug in your exercises can't hide a problem here.
Prints a report and exits 0 if everything passes, 1 if not. M10 runs it on its data too.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
SPLITS = ("train", "val", "test")
# Estimated Jaccard at or above these is a problem. They sit 0.1 above build.py's thresholds, so
# a pair your pipeline judged just below its line isn't flagged by a slightly different estimate.
NEAR = 0.7  # between two training prompts: a near duplicate
LEAK = 0.6  # between a training and a held-out example: a leak
MIN_PROMPT_WORDS, MAX_PROMPT_WORDS = 8, 40
MIN_ANSWER_WORDS, MAX_ANSWER_WORDS = 4, 42
MEDIAN_RATIO = (0.7, 1.3)  # train's middle answer length, as a share of test's
MIN_TRAIN = 100
SHOW = 5  # problems listed per kind; the rest are counted


def _words(text: str) -> int:
    return len("".join(c if c.isalpha() else " " for c in text.lower()).split())


_MASKS = np.random.default_rng(12345).integers(0, 2**63, size=128, dtype=np.uint64) * 2 + 1


def _signature(text: str) -> np.ndarray:
    t = text.lower()
    shingles = {t[i : i + 5] for i in range(max(1, len(t) - 4))}
    hashes = np.array(
        [
            int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "little")
            for s in shingles
        ],
        dtype=np.uint64,
    )
    return (hashes[:, None] ^ _MASKS[None, :]).min(axis=0)


def _signatures(texts: list[str]) -> np.ndarray:
    return np.stack([_signature(t) for t in texts]) if texts else np.zeros((0, 128), np.uint64)


def _best_match(a: np.ndarray, b: np.ndarray, same: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """For each row of a: the highest estimated Jaccard with any row of b, and which row."""
    best = np.zeros(len(a))
    where = np.full(len(a), -1)
    for i in range(len(a)):
        if not len(b):
            break
        sims = (b == a[i]).mean(axis=1)
        if same:  # a row against its own split: only earlier rows count as its original
            sims = np.where(np.arange(len(b)) < i, sims, -1.0)
        j = int(sims.argmax())
        best[i], where[i] = sims[j], j
    return best, where


def _schema(rec) -> tuple[str, str] | str:
    """(prompt, answer) of an example's last exchange, or what's wrong with it."""
    msgs = rec.get("messages") if isinstance(rec, dict) else None
    if not isinstance(msgs, list) or not msgs:
        return 'not {"messages": [...]}'
    if not all(isinstance(m, dict) for m in msgs):
        return "a message isn't an object"
    roles = [m.get("role") for m in msgs]
    turns = roles[1:] if roles[0] == "system" else roles
    if not turns or turns[-1] != "assistant":
        return f"should end with an assistant turn (roles: {roles})"
    if any(r != ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(turns)):
        return f"user and assistant turns should take turns, starting with user (roles: {roles})"
    for m in msgs:
        if not isinstance(m.get("content"), str) or not m["content"].strip():
            return f"the {m.get('role')} turn has no text"
    return msgs[-2]["content"], msgs[-1]["content"]


def validate(folder: Path) -> tuple[list[str], dict]:
    """Every problem found (empty if none), and the numbers for the report."""
    folder = Path(folder)
    problems: list[str] = []
    kinds: dict[str, int] = {}

    def problem(kind: str, text: str) -> None:
        kinds[kind] = kinds.get(kind, 0) + 1
        if kinds[kind] <= SHOW:
            problems.append(text)
        elif kinds[kind] == SHOW + 1:
            problems.append(f"... and more {kind} problems (counted below)")

    pairs: dict[str, list[tuple[int, str, str]]] = {}
    for split in SPLITS:
        f = folder / f"{split}.jsonl"
        if not f.exists():
            problem("missing", f"{split}.jsonl is missing from {folder}")
            pairs[split] = []
            continue
        rows = []
        for n, line in enumerate(f.read_text().splitlines(), 1):
            try:
                got = _schema(json.loads(line))
            except ValueError:
                got = "not valid JSON"
            if isinstance(got, str):
                problem("schema", f"{split}.jsonl line {n}: {got}")
            else:
                rows.append((n, *got))
        pairs[split] = rows

    for split, rows in pairs.items():
        for n, prompt, answer in rows:
            p, a = _words(prompt), _words(answer)
            if not MIN_PROMPT_WORDS <= p <= MAX_PROMPT_WORDS:
                problem(
                    "length",
                    f"{split}.jsonl line {n}: the prompt has {p} words "
                    f"(between {MIN_PROMPT_WORDS} and {MAX_PROMPT_WORDS}, please)",
                )
            if not MIN_ANSWER_WORDS <= a <= MAX_ANSWER_WORDS:
                problem(
                    "length",
                    f"{split}.jsonl line {n}: the answer has {a} words "
                    f"(between {MIN_ANSWER_WORDS} and {MAX_ANSWER_WORDS}, please)",
                )

    train, val, test = pairs["train"], pairs["val"], pairs["test"]
    if len(train) < MIN_TRAIN and (folder / "train.jsonl").exists():
        problem("size", f"train.jsonl has {len(train)} good examples; at least {MIN_TRAIN}, please")

    medians = {
        s: float(np.median([_words(a) for _, _, a in r])) if r else 0.0 for s, r in pairs.items()
    }
    if train and test:
        ratio = medians["train"] / medians["test"]
        if not MEDIAN_RATIO[0] <= ratio <= MEDIAN_RATIO[1]:
            problem(
                "length",
                f"the middle training answer is {medians['train']:.0f} words but the middle test "
                f"answer is {medians['test']:.0f}: train on answers like the ones you test on",
            )

    if train:
        seen: dict[str, int] = {}
        for n, prompt, _ in train:
            key = prompt.strip().lower()
            if key in seen:
                problem("duplicate", f"train.jsonl line {n}: the same prompt as line {seen[key]}")
            else:
                seen[key] = n
        sigs = _signatures([p for _, p, _ in train])
        best, where = _best_match(sigs, sigs, same=True)
        for i in np.flatnonzero(best >= NEAR):
            n, other = train[i][0], train[where[i]][0]
            if train[i][1].strip().lower() != train[where[i]][1].strip().lower():
                problem(
                    "duplicate",
                    f"train.jsonl line {n}: nearly the same prompt as line {other} "
                    f"(estimated Jaccard {best[i]:.2f})",
                )

    def leaks(a_name, a_rows, b_name, b_rows):
        if not a_rows or not b_rows:
            return
        for side, label in ((1, "prompt"), (2, "answer")):
            a = _signatures([r[side] for r in a_rows])
            b = _signatures([r[side] for r in b_rows])
            best, where = _best_match(a, b)
            for i in np.flatnonzero(best >= LEAK):
                problem(
                    "leak",
                    f"{a_name}.jsonl line {a_rows[i][0]}: its {label} nearly matches "
                    f"{b_name}.jsonl line {b_rows[where[i]][0]} (estimated Jaccard {best[i]:.2f})",
                )

    leaks("train", train, "val", val)
    leaks("train", train, "test", test)
    leaks("val", val, "test", test)
    stats = {s: len(r) for s, r in pairs.items()} | {
        "median_answer_words": medians,
        "problems": kinds,
    }
    return problems, stats


def main() -> int:
    default = Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m09"
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else default
    problems, stats = validate(folder)
    print(f"Checking {folder}")
    print(
        f"  examples: train {stats['train']}, val {stats['val']}, test {stats['test']}; "
        "middle answer length (words): "
        + ", ".join(f"{s} {m:.0f}" for s, m in stats["median_answer_words"].items())
    )
    if not problems:
        print("  schema, duplicates, leakage, lengths: all fine. Ready to train on.")
        return 0
    counts = ", ".join(f"{k} {v}" for k, v in stats["problems"].items())
    print(f"  {sum(stats['problems'].values())} problems ({counts}):")
    for p in problems:
        print(f"  - {p}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
