"""Fetch M11's fixed MMLU subset: 5 test questions from each of MMLU's 57 subjects (285 in all).

Owned by the course; you don't need to run it, mmlu.jsonl is already here. It is kept so anyone
can see exactly how the subset was made, and rebuild it: the same seed gives the same questions.

Source: cais/mmlu on Hugging Face (MIT licence), its one test file. Reading that file needs
pyarrow, which the course doesn't install, so uv adds it for this one run only:

    uv run --with pyarrow python modules/m11_evaluation/data/fetch_mmlu.py
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

PER_SUBJECT = 5
SEED = 0
OUT = Path(__file__).with_name("mmlu.jsonl")


def main() -> None:
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    path = hf_hub_download("cais/mmlu", "all/test-00000-of-00001.parquet", repo_type="dataset")
    by_subject, seen = defaultdict(list), set()
    for row in pq.read_table(path).to_pylist():
        key = (row["question"], tuple(row["choices"]))
        if key not in seen:  # MMLU has a few rows twice, word for word
            seen.add(key)
            by_subject[row["subject"]].append(row)

    rng = random.Random(SEED)
    rows = []
    for subject in sorted(by_subject):
        pool = by_subject[subject]
        for idx in sorted(rng.sample(range(len(pool)), PER_SUBJECT)):
            row = pool[idx]
            rows.append(
                {
                    "subject": subject,
                    "question": row["question"],
                    "choices": list(row["choices"]),
                    "answer": "ABCD"[row["answer"]],
                }
            )
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(f"Wrote {len(rows)} questions from {len(by_subject)} subjects to {OUT}")


if __name__ == "__main__":
    main()
