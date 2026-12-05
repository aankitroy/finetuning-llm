"""A capstone task folder: what capstone.py trains on, and how it scores the replies.

Given by the course. A task folder holds a task.toml, the data files it names, and either a
schema.json (scorer = "json_fields") or a Python file with a scoring function
(scorer = "score.py:score"). The guided task is data/expenses/; the README's "Your own task"
says how to make another one.

Each data row is one JSON object per line: {"text": what the user writes, "gold": the right
answer (a record for json_fields, or whatever your scoring function compares against)}, and in
the test file an optional slice field (named by slice_key) for the by-slice table.
"""

from __future__ import annotations

import importlib.util
import json
import tomllib
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

# A date in the grammar: a real month (01 to 12) and a day from 01 to 31. (A grammar can't know
# that February has no 30th: check_record still checks that.)
DATE_PATTERN = "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$"


class TaskError(Exception):
    """Something is wrong with a task folder. The message names the file."""


class ExerciseFailed(TaskError):
    """One of your exercises raised an error on a real reply. The message says which, and how."""


EXERCISE_NUMBER = {"target": 1, "parse_record": 2, "check_record": 3, "field_matches": 4,
                   "by_slice": 5, "leakage": 6}  # fmt: skip
FIELD_TYPES = {"string", "number", "date", "enum"}


def _call(ex, name: str, *args, reply: str = ""):
    """Your exercise, and if it raises, a message that says which one and on what."""
    try:
        return getattr(ex, name)(*args)
    except Exception as e:  # anything a learner's code can raise
        raise ExerciseFailed(
            f"Your {name} raised {type(e).__name__} ({e}) on this reply:\n  {reply[:200]!r}\n"
            f"Fix exercise {EXERCISE_NUMBER[name]} (make check M=16), then run capstone.py again: "
            "training and replies are reused."
        ) from e


@dataclass
class Task:
    name: str
    folder: Path
    system: str
    base: str
    runs: dict[str, Path]
    valid: Path
    test: Path
    scorer: str
    ship: str
    slice_key: str | None = None
    slice_scores: list[str] = field(default_factory=lambda: ["exact"])
    entity: str | None = None
    schema: dict | None = None
    score_fn: Callable | None = None
    card: dict = field(default_factory=dict)

    @property
    def keys(self) -> list[str]:
        return [f["name"] for f in self.schema["fields"]] if self.schema else []


def _file(folder: Path, name, what: str) -> Path:
    if not isinstance(name, str) or not name:
        raise TaskError(f"{folder / 'task.toml'}: {what} should name a file")
    path = folder / name
    if not path.is_file():
        raise TaskError(f"{path} isn't there ({what} in task.toml names it)")
    return path


def _score_fn(folder: Path, scorer: str) -> Callable:
    """The function a "file.py:function" scorer names."""
    file_name, _, fn_name = scorer.partition(":")
    path = _file(folder, file_name, "scorer")
    try:
        spec = importlib.util.spec_from_file_location(f"task_scorer_{folder.name}", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # anything the learner's file raises on import
        raise TaskError(f"{path} didn't load: {e!r}") from e
    fn = getattr(mod, fn_name, None)
    if not callable(fn):
        raise TaskError(f"{path} has no function {fn_name!r} (scorer = {scorer!r} in task.toml)")
    return fn


def _schema(path: Path) -> dict:
    """schema.json, checked: every field has a name, a known type, nullable, and enum values."""
    try:
        schema = json.loads(path.read_text())
    except ValueError as e:
        raise TaskError(f"{path} isn't valid JSON: {e}") from e
    fields = schema.get("fields") if isinstance(schema, dict) else None
    if not isinstance(fields, list) or not fields:
        raise TaskError(f'{path} should be {{"fields": [...]}}, one entry per field')
    for f in fields:
        name = f.get("name", "?") if isinstance(f, dict) else "?"
        if not isinstance(f, dict) or not isinstance(f.get("name"), str):
            raise TaskError(f"{path}: every field needs a name")
        if f.get("type") not in FIELD_TYPES:
            raise TaskError(f"{path}: {name}'s type should be one of {sorted(FIELD_TYPES)}")
        if not isinstance(f.get("nullable"), bool):
            raise TaskError(f"{path}: {name} needs nullable = true or false")
        if f["type"] == "enum" and not (isinstance(f.get("values"), list) and f["values"]):
            raise TaskError(f"{path}: {name} is an enum, so it needs a list of values")
    return schema


def load_task(folder) -> Task:
    """Read a task folder's task.toml and check that everything it names is there."""
    folder = Path(folder).resolve()
    toml = folder / "task.toml"
    if not toml.is_file():
        raise TaskError(f"{toml} isn't there: a task folder needs one (see the README)")
    try:
        cfg = tomllib.loads(toml.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        raise TaskError(f"{toml} isn't valid TOML: {e}") from e
    for key in ("name", "base", "system", "train", "valid", "test", "scorer"):
        if key not in cfg:
            raise TaskError(f"{toml} has no {key} = ...")
    if not isinstance(cfg["train"], dict) or not cfg["train"]:
        raise TaskError(f'{toml}: [train] should list at least one run, like run1 = "a.jsonl"')
    runs = {name: _file(folder, f, f"train.{name}") for name, f in cfg["train"].items()}
    ship = cfg.get("ship", list(runs)[-1])
    if ship not in runs:
        raise TaskError(f"{toml}: ship = {ship!r}, but [train] has only {', '.join(runs)}")
    schema, score_fn = None, None
    if cfg["scorer"] == "json_fields":
        schema = _schema(_file(folder, "schema.json", "scorer json_fields"))
    elif ":" in cfg["scorer"]:
        score_fn = _score_fn(folder, cfg["scorer"])
    else:
        raise TaskError(
            f'{toml}: scorer should be "json_fields" or "file.py:function", not {cfg["scorer"]!r}'
        )
    test = _file(folder, cfg["test"], "test")
    if cfg.get("slice_key"):
        for i, row in enumerate(rows(test), 1):
            if not isinstance(row.get(cfg["slice_key"]), str):
                raise TaskError(f'{test.name}:{i} has no "{cfg["slice_key"]}" (slice_key in '
                                "task.toml): every test row needs one")  # fmt: skip
    return Task(
        name=cfg["name"], folder=folder, system=cfg["system"], base=cfg["base"], runs=runs,
        valid=_file(folder, cfg["valid"], "valid"), test=test,
        scorer=cfg["scorer"], ship=ship, slice_key=cfg.get("slice_key"),
        slice_scores=cfg.get("slice_scores", ["exact"]),
        entity=cfg.get("entity"), schema=schema, score_fn=score_fn, card=cfg.get("card", {}),
    )  # fmt: skip


def rows(path) -> list[dict]:
    """Every row of a .jsonl data file. A broken line stops with its file and line number."""
    path = Path(path)
    out = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as e:
            raise TaskError(f"{path.name}:{i} isn't valid JSON ({e})") from e
        if not isinstance(row, dict) or "text" not in row or "gold" not in row:
            raise TaskError(f'{path.name}:{i} should be {{"text": ..., "gold": ...}}')
        out.append(row)
    return out


def _entities(task: Task, data: list[dict]) -> set:
    if not task.entity:
        return set()
    return {r["gold"].get(task.entity) for r in data if isinstance(r["gold"], dict)}


def check_data(ex, task: Task) -> dict:
    """Every gold record checked with your check_record (json_fields tasks), and the test set
    checked for leakage into each training file with your leakage. ok is False on any problem."""
    problems = []
    files = {**{f"train.{n}": p for n, p in task.runs.items()}, "valid": task.valid,
             "test": task.test}  # fmt: skip
    data = {}
    for path in dict.fromkeys(files.values()):
        data[path] = rows(path)
        if task.schema is None:
            continue
        for i, row in enumerate(data[path], 1):
            for p in ex.check_record(row["gold"], task.schema):
                problems.append(f"{path.name}:{i}: {p}")
    test_rows = data[task.test]
    test_texts = [r["text"] for r in test_rows]
    leak = {}
    for name, path in {**task.runs, "valid": task.valid}.items():
        train_rows = data[path]
        texts = [r["text"] for r in train_rows]
        leak[name] = ex.leakage(
            texts, test_texts, _entities(task, train_rows), _entities(task, test_rows)
        )
        if leak[name]["exact"]:
            problems.append(f"{path.name}: {leak[name]['exact']} test note(s) also in this file")
    sizes = {p.name: len(r) for p, r in data.items()}
    return {"ok": not problems, "problems": problems[:10], "n_problems": len(problems),
            "leakage": leak, "sizes": sizes}  # fmt: skip


def _table(header: list[str], body: list[list]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in body]


def card_markdown(task: Task, check: dict) -> str:
    """The dataset card: what the data is, how big, what's in it, and what it can't tell you."""
    out = [f"# Dataset card: {task.name}", ""]
    out += [f"**Source:** {task.card.get('source', 'not given (add [card] source to task.toml)')}",
            f"**Licence:** {task.card.get('licence', 'not given')}",
            f"**Task:** {task.system}", ""]  # fmt: skip
    out += ["## Files", ""]
    use = {p.name: f"training, {n}" for n, p in task.runs.items()}
    use |= {task.valid.name: "validation", task.test.name: "test (never trained on)"}
    out += _table(["file", "rows", "used for"],
                  [[f, n, use.get(f, "")] for f, n in check["sizes"].items()])  # fmt: skip
    test_rows = rows(task.test)
    if task.schema:
        out += ["", "## What's in it", ""]
        files = [*dict.fromkeys(task.runs.values()), task.test]
        data = {p: rows(p) for p in files}
        for f in task.schema["fields"]:
            if f["type"] == "enum":
                values = [*f["values"]] + ([None] if f["nullable"] else [])
                body = []
                for v in values:
                    body.append(["null" if v is None else v]
                                + [Counter(r["gold"].get(f["name"]) for r in data[p])[v]
                                   for p in files])  # fmt: skip
                out += [f"**{f['name']}**", ""]
                out += _table([f["name"]] + [p.name for p in files], body) + [""]
            elif f["nullable"]:
                nulls = [sum(r["gold"].get(f["name"]) is None for r in data[p]) for p in files]
                out += [f"**{f['name']}** is null in " + ", ".join(
                    f"{n} of {len(data[p])} ({p.name})" for n, p in zip(nulls, files, strict=True)
                ) + ".", ""]  # fmt: skip
    if task.slice_key:
        counts = Counter(r.get(task.slice_key) for r in test_rows)
        out += ["## Test slices", "", f"By `{task.slice_key}`: "
                + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())) + ".", ""]  # fmt: skip
    out += ["## Leakage", ""]
    body = [[n, x["exact"], x["normalised"], f"{x['vendor_overlap']:.0%}"]
            for n, x in check["leakage"].items()]  # fmt: skip
    head = [
        "checked against test",
        "same text",
        "same after normalising",
        f"test {task.entity}s also in it" if task.entity else "entity overlap (no entity)",
    ]
    out += _table(head, body)
    out += ["", f"Data check: {'passed' if check['ok'] else 'FAILED'}"
            + ("" if check["ok"] else f" ({check['n_problems']} problems)"), ""]  # fmt: skip
    limits = task.card.get("limits", "not given (add [card] limits to task.toml)")
    out += ["## Limits", "", limits, ""]
    return "\n".join(out)


def json_schema(schema: dict) -> dict:
    """The task's schema as a JSON Schema, which llama-server turns into a grammar: every reply
    it writes then has exactly these keys, of these types (see lesson section 7)."""
    props = {}
    for f in schema["fields"]:
        if f["type"] == "enum":
            p = {"enum": list(f["values"]) + ([None] if f["nullable"] else [])}
        else:
            kind = {"string": "string", "number": "number", "date": "string"}[f["type"]]
            p = {"type": [kind, "null"] if f["nullable"] else kind}
            if f["type"] == "date":
                p["pattern"] = DATE_PATTERN
        props[f["name"]] = p
    return {"type": "object", "properties": props, "required": list(props),
            "additionalProperties": False}  # fmt: skip


def score_replies(ex, task: Task, replies: list, test_rows: list[dict]) -> dict:
    """Each reply scored against its test row; the totals; and, with a slice_key, by slice.

    json_fields: valid = one JSON object that passes your check_record; each field right by
    your field_matches; exact = valid and every field right. A custom scorer gives exact (its
    0-1 score) only."""
    scored = []
    for reply, row in zip(replies, test_rows, strict=True):
        reply = reply if isinstance(reply, str) else ""
        out = {"reply": reply, "slice": row.get(task.slice_key) if task.slice_key else None}
        if task.schema:
            record = _call(ex, "parse_record", reply, reply=reply)
            problems = _call(ex, "check_record", record, task.schema, reply=reply)
            valid = record is not None and not problems
            fields = _call(ex, "field_matches", record, row["gold"], task.schema, reply=reply)
            out |= {k: float(v) for k, v in fields.items()}
            out |= {"valid": float(valid), "exact": float(valid and all(fields.values()))}
        else:
            out |= {"valid": None, "exact": float(task.score_fn(reply, row["gold"]))}
        scored.append(out)
    n = len(scored)
    result = {
        "rows": scored,
        "valid_rate": sum(r["valid"] for r in scored) / n if task.schema else None,
        "exact_rate": sum(r["exact"] for r in scored) / n,
        "fields": {k: sum(r[k] for r in scored) / n for k in task.keys},
        "slices": None,
    }
    if task.slice_key:
        result["slices"] = {s: _call(ex, "by_slice", scored, "slice", s)
                            for s in ["exact", *task.keys]}  # fmt: skip
    return result
