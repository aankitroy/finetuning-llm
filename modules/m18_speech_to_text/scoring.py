"""Scoring for M18 (given by the course): word error rate, which words came out right, intervals.

normalize and word_errors are the course's reference versions of your exercises 3 and 4. train.py
scores with yours; make check re-scores the saved transcripts with these and needs the same number.
interval and paired are M11's bootstrap, for WER: errors summed over clips, divided by words.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np


def normalize(text: str) -> list[str]:
    """The words to score: lowercase, _ - . ' dropped (Q4_K_M = Q4KM), anything else a space."""
    text = re.sub(r"[_\-.']", "", text.lower())  # exactly exercise 3's rule
    return re.sub(r"[^a-z0-9]+", " ", text).split()


def word_errors(ref: list[str], hyp: list[str]) -> int:
    """Fewest substitutions, deletions and insertions that turn ref into hyp."""
    row = list(range(len(hyp) + 1))
    for i in range(1, len(ref) + 1):
        diag, row[0] = row[0], i
        for j in range(1, len(hyp) + 1):
            diag, row[j] = (
                row[j],
                min(row[j] + 1, row[j - 1] + 1, diag + (ref[i - 1] != hyp[j - 1])),
            )
    return row[-1]


def wer(refs: list[str], hyps: list[str], norm=normalize, errors=word_errors) -> dict:
    """Word error rate over all clips: total errors / total reference words."""
    per = []
    for ref, hyp in zip(refs, hyps, strict=True):
        r, h = norm(ref), norm(hyp)
        per.append({"errors": int(errors(r, h)), "words": len(r)})
    e, n = sum(p["errors"] for p in per), sum(p["words"] for p in per)
    return {"wer": round(e / n, 6) if n else 0.0, "errors": e, "words": n, "per_clip": per}


def _contains(words: list[str], part: list[str]) -> bool:
    return any(words[i : i + len(part)] == part for i in range(len(words) - len(part) + 1))


def term_hits(refs: list[str], hyps: list[str], terms: list[str]) -> dict:
    """For each term said in some clip: in how many clips, and how often the transcript had it."""
    out = {}
    for term in terms:
        t = normalize(term)
        for ref, hyp in zip(refs, hyps, strict=True):
            if _contains(normalize(ref), t):
                hit = out.setdefault(term, {"n": 0, "right": 0})
                hit["n"] += 1
                hit["right"] += _contains(normalize(hyp), t)
    return out


def _boot(errors, words, n, seed):
    e, w = np.asarray(errors, dtype=float), np.asarray(words, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(e), size=(n, len(e)))
    return e, w, idx


def interval(errors, words, n=1000, seed=0) -> dict:
    """WER and its 95% bootstrap interval, resampling clips (M11)."""
    e, w, idx = _boot(errors, words, n, seed)
    low, high = np.percentile(e[idx].sum(axis=1) / w[idx].sum(axis=1), [2.5, 97.5])
    return {"value": round(float(e.sum() / w.sum()), 4), "low": round(float(low), 4),
            "high": round(float(high), 4)}  # fmt: skip


def paired(base_errors, tuned_errors, words, n=1000, seed=0) -> dict:
    """Tuned WER minus base WER on the same clips, with its interval (M11). Below zero = better."""
    b, w, idx = _boot(base_errors, words, n, seed)
    t = np.asarray(tuned_errors, dtype=float)
    ws = w[idx].sum(axis=1)
    low, high = np.percentile(t[idx].sum(axis=1) / ws - b[idx].sum(axis=1) / ws, [2.5, 97.5])
    return {"diff": round(float((t.sum() - b.sum()) / w.sum()), 4), "low": round(float(low), 4),
            "high": round(float(high), 4), "excludes_zero": bool(low > 0 or high < 0)}  # fmt: skip


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
