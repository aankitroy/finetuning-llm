"""Scoring for M17 (given by the course): the same rules as M16's, and M11's intervals.

M17 doesn't need your earlier modules' code, so Part G can start after M8. These are the reference
versions of what you wrote (or will write) in M16 (target, parse_record, check_record,
field_matches) and M11 (bootstrap_ci, paired_difference), fixed to the expense schema.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import receipts

SCHEMA = json.loads((receipts.M16_DATA / "schema.json").read_text())
KEYS = [f["name"] for f in SCHEMA["fields"]]
INSTRUCTION = receipts.instruction()


def target(record: dict) -> str:
    """The one JSON spelling of a record the model is trained to write (M16, exercise 1)."""
    return json.dumps({k: record[k] for k in KEYS}, ensure_ascii=False)


def parse_record(text: str):
    """A reply as a dict, or None if it isn't one JSON object (M16, exercise 2)."""
    text = (text or "").strip()
    if text.startswith("```"):
        text = text.removeprefix("```").removeprefix("json").removesuffix("```").strip()
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def check_record(record) -> list[str]:
    """Every problem with a record against the schema (M16, exercise 3)."""
    if not isinstance(record, dict):
        return ["not a JSON object"]
    problems = [f"extra key: {k}" for k in record if k not in KEYS]
    for f in SCHEMA["fields"]:
        name = f["name"]
        if name not in record:
            problems.append(f"missing key: {name}")
            continue
        value = record[name]
        if value is None:
            if not f["nullable"]:
                problems.append(f"{name} is null")
            continue
        if f["type"] == "string" and not isinstance(value, str):
            problems.append(f"{name} is not text")
        if f["type"] == "number" and (
            isinstance(value, bool) or not isinstance(value, int | float)
        ):
            problems.append(f"{name} is not a number")
        if f["type"] == "enum" and value not in f["values"]:
            problems.append(f"{name} not allowed: {value}")
        if f["type"] == "date":
            ok = isinstance(value, str) and len(value) == 10
            try:
                ok = ok and bool(date.fromisoformat(value))
            except ValueError:
                ok = False
            if not ok:
                problems.append(f"{name} is not a YYYY-MM-DD date")
    return problems


def field_matches(pred, gold: dict) -> dict[str, bool]:
    """Each field right or not (M16, exercise 4)."""
    result = {}
    for f in SCHEMA["fields"]:
        name = f["name"]
        want = gold[name]
        if not isinstance(pred, dict) or name not in pred:
            result[name] = False
            continue
        got = pred[name]
        if f["type"] == "string" and isinstance(got, str) and isinstance(want, str):
            same = got.strip().lower() == want.strip().lower()
        elif f["type"] == "number" and got is not None and want is not None:
            number = isinstance(got, int | float) and not isinstance(got, bool)
            same = number and abs(got - want) < 0.005
        else:
            same = got == want
        result[name] = bool(same)
    return result


def score(replies: list, rows: list[dict]) -> dict:
    """Every reply scored: valid, exact (every field right), each field; totals; by slice."""
    scored = []
    for reply, row in zip(replies, rows, strict=True):
        record = parse_record(reply if isinstance(reply, str) else "")
        fields = field_matches(record, row["gold"])
        valid = record is not None and not check_record(record)
        scored.append({"reply": reply if isinstance(reply, str) else "", "slice": row.get("slice"),
                       "valid": float(valid), "exact": float(valid and all(fields.values())),
                       **{k: float(v) for k, v in fields.items()}})  # fmt: skip
    n = len(scored)
    slices = {}
    for name in ["exact", *KEYS]:
        groups = {}
        for r in scored:
            groups.setdefault(r["slice"], []).append(r[name])
        slices[name] = {"all": sum(r[name] for r in scored) / n,
                        **{k: sum(v) / len(v) for k, v in sorted(groups.items()) if k}}  # fmt: skip
    return {
        "rows": scored,
        "valid_rate": sum(r["valid"] for r in scored) / n,
        "exact_rate": sum(r["exact"] for r in scored) / n,
        "fields": {k: sum(r[k] for r in scored) / n for k in KEYS},
        "slices": slices,
    }


def interval(values, n=1000, seed=0) -> dict:
    """The mean and its 95% bootstrap interval (M11, exercise: bootstrap_ci)."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), size=(n, len(v)))
    low, high = np.percentile(v[idx].mean(axis=1), [2.5, 97.5])
    return {"value": round(float(v.mean()), 4), "low": round(float(low), 4),
            "high": round(float(high), 4)}  # fmt: skip


def paired(a, b, n=1000, seed=0) -> dict:
    """a minus b on the same items, with its interval (M11, exercise: paired_difference)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))
    low, high = np.percentile(a[idx].mean(axis=1) - b[idx].mean(axis=1), [2.5, 97.5])
    return {"diff": round(float(a.mean() - b.mean()), 4), "low": round(float(low), 4),
            "high": round(float(high), 4), "excludes_zero": bool(low > 0 or high < 0)}  # fmt: skip


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
