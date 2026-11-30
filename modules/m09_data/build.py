"""Build M9's dataset with your exercises: the raw dump plus your synthetic pairs, cleaned. Seconds.

    uv run python modules/m09_data/build.py                       # after generate.py
    uv run python modules/m09_data/build.py --no-synthetic        # the cleaned dump only
    uv run python modules/m09_data/build.py --synthetic-per-real 2   # let more synthetic in

Runs your exercises in order on data/raw.jsonl and outputs/m09/synthetic_raw.jsonl (from
generate.py): parse_line, passes_filters, dedupe, drop_leaks. Then keeps at most one synthetic
pair per real one (the mix that measured best), formats every row as a chat with your M7
to_chat_record, and writes outputs/m09/train.jsonl, val.jsonl and test.jsonl (val and test are
M5's, unchanged), a dataset card (README.md), and build.json (how many rows each step kept).
Then runs validate.py on the result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M5_DATA = ROOT / "modules" / "m05_full_finetune" / "data"
M7_DIR = ROOT / "modules" / "m07_lora_tools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODULE_DIR))

from validate import validate  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

ALLOWED_LICENSES = ("CC-BY-4.0", "CC0-1.0")
DEDUP_THRESHOLD = 0.6
LEAK_THRESHOLD = 0.5
SYSTEM = "Rewrite the user's text in plain English. Reply with the rewrite only."  # as M5 to M8


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


class MissingStep(Exception):
    """An earlier step hasn't been run."""


def outputs_dir() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m09"


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256((folder / "exercises.py").read_bytes()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def preflight(ex, ex7) -> None:
    """Call every exercise once on something tiny: an unwritten or broken one stops us here."""
    row = {"jargon": "We will leverage synergies going forward to win.", "plain": "We'll win."}

    def same(sig):  # a real signature against itself, as dedupe will call it
        return ex.estimated_jaccard(sig, sig)

    checks = [
        (1, "clean_text", lambda: ex.clean_text(" a "), str),
        (2, "parse_line", lambda: ex.parse_line("[]", ALLOWED_LICENSES), type(None)),
        (3, "minhash_signature", lambda: ex.minhash_signature("hello there"), None),
        (4, "estimated_jaccard", lambda: same(ex.minhash_signature("hello there")), (int, float)),
        (5, "dedupe", lambda: ex.dedupe([row, row], 0.6), list),
        (6, "drop_leaks", lambda: ex.drop_leaks([row], [row], 0.5), list),
        (7, "passes_filters", lambda: ex.passes_filters(row, ["synergies"]), None),
    ]
    for n, name, call, kind in checks:
        value = call()
        if n == 3:
            if value is None or not hasattr(value, "__len__") or len(value) != 128:
                raise ExerciseError(
                    f"minhash_signature should return 128 numbers, one per hash; it returned "
                    f"{value!r:.80}. Did you forget the return (exercise 3)?"
                )
        elif n == 7:
            if value not in (True, False):
                raise ExerciseError(
                    f"passes_filters should return True or False, not {value!r}. Did you forget "
                    "the return (exercise 7)?"
                )
        elif not isinstance(value, kind) or isinstance(value, bool) and n == 4:
            raise ExerciseError(
                f"{name} returned {value!r:.80}, which isn't what it should return. Did you "
                f"forget the return (exercise {n})?"
            )
    ex7.to_chat_record({"jargon": "a", "plain": "b"}, SYSTEM)


def chat(ex7, row: dict) -> dict:
    rec = ex7.to_chat_record({"jargon": row["jargon"], "plain": row["plain"]}, SYSTEM)
    msgs = rec.get("messages") if isinstance(rec, dict) else None
    roles = [m.get("role") for m in msgs] if isinstance(msgs, list) else None
    if roles != ["system", "user", "assistant"]:
        raise ExerciseError(
            "Your M7 to_chat_record should return {'messages': [system, user, assistant]} "
            "(M7 exercise 1)."
        )
    return rec


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def build(args) -> dict:
    ex = load_exercise(MODULE_DIR)
    ex7 = load_exercise(M7_DIR)
    preflight(ex, ex7)
    out = outputs_dir()
    buzzwords = [w for w in (M5_DATA / "buzzwords.txt").read_text().splitlines() if w.strip()]
    val, test = read_jsonl(M5_DATA / "val.jsonl"), read_jsonl(M5_DATA / "test.jsonl")

    real_lines = (MODULE_DIR / "data" / "raw.jsonl").read_text().splitlines()
    syn_file = out / "synthetic_raw.jsonl"
    syn_lines = (
        [] if args.no_synthetic or not syn_file.exists() else syn_file.read_text().splitlines()
    )
    if not args.no_synthetic and not syn_file.exists():
        print("No synthetic pairs yet (run generate.py for those): building from the dump alone.\n")
    gen = {}
    if syn_lines and (out / "generate.json").exists():
        gen = json.loads((out / "generate.json").read_text())

    funnel = [{"step": "lines", "real": len(real_lines), "synthetic": len(syn_lines)}]

    def step(name, real, syn):
        funnel.append({"step": name, "real": len(real), "synthetic": len(syn)})

    real = [r for r in (ex.parse_line(line, ALLOWED_LICENSES) for line in real_lines) if r]
    syn = [r for r in (ex.parse_line(line, ALLOWED_LICENSES) for line in syn_lines) if r]
    step("parse_line", real, syn)
    real = [r for r in real if ex.passes_filters(r, buzzwords)]
    syn = [r for r in syn if ex.passes_filters(r, buzzwords)]
    step("passes_filters", real, syn)
    # Which rows are synthetic, by their text: your dedupe and drop_leaks may return new dicts
    real_texts = {r["jargon"] for r in real}

    def split(rows):
        return [r for r in rows if r["jargon"] in real_texts], [
            r for r in rows if r["jargon"] not in real_texts
        ]

    both = ex.dedupe(real + syn, DEDUP_THRESHOLD)  # real first: a synthetic copy of one goes
    step("dedupe", *split(both))
    real, syn = split(ex.drop_leaks(both, val + test, LEAK_THRESHOLD))
    step("drop_leaks", real, syn)
    cap = int(args.synthetic_per_real * len(real))
    capped = len(syn) - min(len(syn), cap)
    syn = syn[:cap]
    step("mix", real, syn)

    train = real + syn
    random.Random(0).shuffle(train)
    out.mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "train.jsonl", [chat(ex7, r) for r in train])
    write_jsonl(out / "val.jsonl", [chat(ex7, r) for r in val])
    write_jsonl(out / "test.jsonl", [chat(ex7, r) for r in test])
    problems, stats = validate(out)
    summary = {
        "funnel": funnel,
        "examples": len(train),
        "real_kept": len(real),
        "synthetic_candidates": len(syn_lines),
        "synthetic_kept": len(syn),
        "synthetic_capped": capped,
        "synthetic_per_real": args.synthetic_per_real,
        "synthetic_tiny": bool(gen.get("tiny")),
        "sources": sorted({r.get("source", "unknown") for r in train}),
        "validator_ok": not problems,
        "problems": problems,
        "median_answer_words": stats["median_answer_words"],
        "train_sha256": hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest(),
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
    }
    (out / "build.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "README.md").write_text(card(summary, stats))
    return summary


def card(s: dict, stats: dict) -> str:
    """A dataset card: what's in it, where it came from, what you may do with it."""
    rows = "\n".join(f"| {f['step']} | {f['real']} | {f['synthetic']} |" for f in s["funnel"])
    med = stats["median_answer_words"]
    return f"""# M9 dataset: jargon to plain English

Made by `modules/m09_data/build.py` from the course's raw dump and pairs written by
Qwen2.5-7B-Instruct (4-bit) with `generate.py`, cleaned by your M9 exercises.

**Task:** rewrite a sentence full of business jargon in plain English. Chat format: a system
turn (`{SYSTEM}`), the jargon as the user turn, the rewrite as the assistant turn.

**Splits:** train {stats["train"]} ({s["real_kept"]} written by people, {s["synthetic_kept"]}
synthetic), val {stats["val"]} and test {stats["test"]} (M5's, unchanged and written by people).
Middle answer length: train {med["train"]:.0f} words, test {med["test"]:.0f}.

**Licence:** CC BY 4.0. Only rows licensed {" or ".join(ALLOWED_LICENSES)} were kept.
The synthetic pairs were written by Qwen2.5-7B-Instruct (Apache-2.0); check a model's terms
before you train on what it writes.

**How it was built:** each step and how many rows it kept.

| step | real | synthetic |
|---|---|---|
{rows}

Near duplicates: estimated Jaccard (MinHash, 128 hashes, 5-character shingles) of
{DEDUP_THRESHOLD} or more on the jargon side. Leaks: {LEAK_THRESHOLD} or more against any val
or test example, either side. At most {s["synthetic_per_real"]:g} synthetic pair(s) per real one.

**Known limits:** the synthetic pairs are in the 7B model's own words, not the house style the
test set was written in; in the reference runs they lowered the test scores (see M9's README).
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-synthetic", action="store_true", help="the cleaned dump only")
    ap.add_argument(
        "--synthetic-per-real",
        type=float,
        default=1.0,
        help="the most synthetic pairs to keep per real one (default 1)",
    )
    args = ap.parse_args()
    try:
        s = build(args)
    except NotImplementedError as e:
        if "M7" in str(e) or "to_chat_record" in str(e):
            print(f"This uses your M7 to_chat_record too, and M7's {e} isn't written yet.")
            print("Finish M7 first (make check M=07), then run this again.")
        else:
            print(f"Not yet: {e} isn't written. Finish all seven exercises, then run this again.")
        return 1
    except Exception as e:
        sys.path.insert(0, str(M7_DIR))
        import importlib.util

        spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
        m7 = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m7)
        return m7.explain(e)

    print(f"{'step':<16}{'real':>6}{'synthetic':>11}")
    for f in s["funnel"]:
        print(f"{f['step']:<16}{f['real']:>6}{f['synthetic']:>11}")
    if s["synthetic_capped"]:
        print(
            f"({s['synthetic_capped']} more synthetic pairs passed, but the mix allows "
            f"{s['synthetic_per_real']:g} per real pair, so they weren't needed)"
        )
    print(
        f"\n{s['examples']} training examples ({s['real_kept']} real, {s['synthetic_kept']} "
        f"synthetic) written to {outputs_dir()}, with a dataset card (README.md).\n"
    )
    folder = outputs_dir()
    print(f"validate.py on {folder}:")
    if s["validator_ok"]:
        print("  schema, duplicates, leakage, lengths: all fine.")
        print("Next: uv run python modules/m09_data/train.py")
        return 0
    for p in s["problems"]:
        print(f"  - {p}")
    print("Fix your exercises (make check M=09 shows which), then run build.py again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
