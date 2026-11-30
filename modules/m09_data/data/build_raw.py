"""How raw.jsonl was made: M5's 400 training pairs, plus every problem M9 teaches you to find.

    uv run python modules/m09_data/data/build_raw.py      # rewrites raw.jsonl and raw_counts.json

You never need to run this: raw.jsonl is already here. It's kept so you can see exactly what was
planted, and so the dump can be rebuilt byte for byte (it's seeded). Every problem is simulated:
the "forum" rows, for example, were written for this course and are really CC BY 4.0, but they
play the part of text you may not train on.

raw_counts.json records how many rows of each kind went in, and how many a correct pipeline keeps
after each step. The tests check your pipeline against it.
"""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
M5_DATA = HERE.parent.parent / "m05_full_finetune" / "data"

ALLOWED_LICENSES = ("CC-BY-4.0", "CC0-1.0")
DEDUP_THRESHOLD = 0.6
LEAK_THRESHOLD = 0.5

# Swapped in for a near duplicate: same meaning, a word or two different.
SWAPS = {
    "will": "shall",
    "our": "the",
    "the": "our",
    "to": "in order to",
    "all": "every",
    "team": "group",
    "staff": "employees",
    "new": "fresh",
    "help": "assist",
    "use": "utilize",
    "make": "create",
    "improve": "enhance",
    "start": "begin",
    "plan": "roadmap",
}


def read(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def keyed(rng, jargon, plain, **extra) -> dict:
    """A row with one of the three spellings of the keys real exports use."""
    j, p = rng.choice([("jargon", "plain"), ("input", "output"), ("text", "rewrite")])
    return {j: jargon, p: plain, **extra}


def noisy(rng, text: str) -> str:
    """The same text as a careless export would write it: tags, entities, odd spaces."""
    kind = rng.randrange(5)
    if kind == 0:
        return f"<p>{text}</p>"
    if kind == 1:
        return text.replace("&", "&amp;").replace(" ", "  ", 2)
    if kind == 2:
        return text.replace(" ", " ", 3)  # non-breaking spaces
    if kind == 3:
        return f"  {text}\n"
    return text.replace(", ", ",<br> ", 1)


def near(rng, text: str) -> str:
    """The same sentence with one small edit: a word swapped, or a different ending."""
    tokens = text.split(" ")
    spots = [i for i, t in enumerate(tokens) if t.lower() in SWAPS]
    if spots and rng.random() < 0.8:
        i = rng.choice(spots)
        swap = SWAPS[tokens[i].lower()]
        tokens[i] = swap.capitalize() if tokens[i][0].isupper() else swap
        return " ".join(tokens)
    return text.rstrip(".") + "!"


def build() -> tuple[list[str], dict]:
    rng = random.Random(9)
    train = read(M5_DATA / "train.jsonl")
    val, test = read(M5_DATA / "val.jsonl"), read(M5_DATA / "test.jsonl")
    unlicensed = read(HERE / "unlicensed_pairs.jsonl")
    lines: list[tuple[str, str]] = []  # (kind, line)

    def add(kind, row):
        lines.append((kind, row if isinstance(row, str) else json.dumps(row, ensure_ascii=False)))

    wiki = {"source": "course-wiki", "license": "CC-BY-4.0"}
    mirror = {"source": "wiki-mirror", "license": "CC-BY-4.0"}
    for r in train:
        j, p = (
            (noisy(rng, r["jargon"]), r["plain"])
            if rng.random() < 0.3
            else (r["jargon"], r["plain"])
        )
        add("original", keyed(rng, j, p, **wiki))
    for r in rng.choices(train, k=150):
        text = r["jargon"].upper() if rng.random() < 0.2 else noisy(rng, r["jargon"])
        add("exact_duplicate", keyed(rng, text, r["plain"], **mirror))
    for r in rng.sample(train, 100):
        add("near_duplicate", keyed(rng, near(rng, r["jargon"]), r["plain"], **mirror))
    for split, rows, n in (("test", test, 40), ("val", val, 20)):
        for i, r in enumerate(rng.sample(rows, n)):
            j = r["jargon"] if i % 2 == 0 else near(rng, r["jargon"])
            add(f"leak_{split}", keyed(rng, j, r["plain"], **mirror))
    for i, r in enumerate(unlicensed):
        lic = ["all rights reserved", "unknown", None][i % 3]
        extra = {"source": "forum-scrape"} | ({"license": lic} if lic else {})
        add("unlicensed", keyed(rng, r["jargon"], r["plain"], **extra))
    for r in rng.sample(train, 30):  # cut off mid-line, as a crashed export leaves it
        full = json.dumps({"jargon": r["jargon"], "plain": r["plain"], **mirror})
        add("bad_json", full[: rng.randrange(10, len(full) - 5)])
    for bad in ["[1, 2, 3]", "42", "null", '"just a string"', "true", "[]", "{}"]:
        add("not_a_row", bad)
    for _ in range(10):
        add("blank", "")
    for r in rng.sample(train, 15):
        add("missing_field", {"jargon": r["jargon"], **mirror})
    for i, r in enumerate(rng.sample(train, 15)):
        empty = ["", "   ", "<p></p>", "&nbsp;", None][i % 5]
        add("empty_field", {"jargon": r["jargon"], "plain": empty, **mirror})
    for r in rng.sample(train, 20):
        add(
            "too_short",
            keyed(
                rng,
                " ".join(r["jargon"].split()[:5]) + ".",
                " ".join(r["plain"].split()[:4]) + ".",
                **mirror,
            ),
        )
    for _ in range(20):
        parts = rng.sample(train, 4)
        add(
            "too_long",
            keyed(
                rng,
                " ".join(p["jargon"] for p in parts),
                " ".join(p["plain"] for p in parts),
                **mirror,
            ),
        )
    clear = [r for r in unlicensed if len(r["plain"].split()) <= len(r["jargon"].split()) - 5]
    for r in rng.sample(clear, 15):
        add("swapped", keyed(rng, r["plain"], r["jargon"], **mirror))
    for r in rng.sample(unlicensed, 15):
        add("unchanged", keyed(rng, r["jargon"], r["jargon"], **mirror))
    buzz = ["going forward", "leverage", "synergy", "circle back", "bandwidth"]
    for r in rng.sample(unlicensed, 20):
        add(
            "buzzword_left",
            keyed(rng, r["jargon"], r["plain"].rstrip(".") + f", {rng.choice(buzz)}.", **mirror),
        )

    originals = lines[: len(train)]
    rest = lines[len(train) :]
    rng.shuffle(rest)
    # The originals come first, as the oldest rows of a dump usually do; the rest are mixed in.
    ordered = originals + rest
    kinds: dict[str, int] = {}
    for kind, _ in ordered:
        kinds[kind] = kinds.get(kind, 0) + 1
    return [line for _, line in ordered], kinds


def expected_funnel(lines: list[str]) -> dict:
    """What a correct pipeline keeps, step by step, worked out with the reference solutions."""
    spec = importlib.util.spec_from_file_location(
        "m09_ref", HERE.parent / "solutions" / "exercises.py"
    )
    ref = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ref)
    buzzwords = [w for w in (M5_DATA / "buzzwords.txt").read_text().splitlines() if w.strip()]
    held_out = read(M5_DATA / "val.jsonl") + read(M5_DATA / "test.jsonl")
    parsed = [r for r in (ref.parse_line(line, ALLOWED_LICENSES) for line in lines) if r]
    filtered = [r for r in parsed if ref.passes_filters(r, buzzwords)]
    deduped = ref.dedupe(filtered, DEDUP_THRESHOLD)
    clean = ref.drop_leaks(deduped, held_out, LEAK_THRESHOLD)
    return {
        "lines": len(lines),
        "parsed": len(parsed),
        "filtered": len(filtered),
        "deduped": len(deduped),
        "no_leaks": len(clean),
    }


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Rebuild raw.jsonl and raw_counts.json.")
    ap.add_argument("--out", default=str(HERE), help="where to write them (default: here)")
    out = Path(ap.parse_args().out)
    out.mkdir(parents=True, exist_ok=True)
    lines, kinds = build()
    funnel = expected_funnel(lines)
    (out / "raw.jsonl").write_text("".join(line + "\n" for line in lines))
    counts = {
        "kinds": kinds,
        "funnel": funnel,
        "allowed_licenses": list(ALLOWED_LICENSES),
        "dedup_threshold": DEDUP_THRESHOLD,
        "leak_threshold": LEAK_THRESHOLD,
    }
    (out / "raw_counts.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
