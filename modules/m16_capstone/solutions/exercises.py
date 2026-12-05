"""M16 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

These are the parts of the capstone that belong to the task: what the model should write (1),
reading what it did write (2), checking a record against the schema (3), scoring each field (4),
scoring by slice (5) and checking that the test set didn't leak into training (6).
capstone.py uses all six, with your code from M7, M10, M11, M14 and M15.

Check your work any time with:  make check M=16
Stuck?  make hint M=16 EX=1  (a nudge, logged on your dashboard)
"""

import json  # noqa: F401  (exercises 1 and 2 use it)
from datetime import date  # noqa: F401  (exercise 3 uses it)


def normalise(text):
    """Lower-case, with every run of spaces made one space: 'Paid  Uber' gives 'paid uber'."""
    return " ".join(text.lower().split())


# --- your exercises ---


def target(record, keys):
    """Exercise 1. The one reply the model is trained to write for a record: its JSON.

    In plain words: the same record can be written as JSON many ways (key order, spaces).
    Training on one fixed way means the model never wastes effort on choosing. Keys go in the
    order of keys; json.dumps with ensure_ascii=False keeps "Café" as it is. See lesson
    section 4.
    """
    # 1. ordered = {k: record[k] for k in keys}
    # 2. Return json.dumps(ordered, ensure_ascii=False)
    ordered = {k: record[k] for k in keys}
    return json.dumps(ordered, ensure_ascii=False)


def parse_record(text):
    """Exercise 2. The model's reply as a dict, or None if it isn't one JSON object.

    In plain words: small models sometimes wrap JSON in ```json fences; that's fine, take it
    out. Anything else around the JSON (a "Sure!" before it, "thanks" after it) means the reply
    isn't what we asked for: return None. A list, a number or a string is not a record either.
    See lesson section 3.
    """
    # 1. text = text.strip()
    # 2. If text starts with "```": drop the first line (```json or ```), and a last "```"
    #       (text.split("\n", 1)[1], then .strip(), then .removesuffix("```").strip())
    # 3. Try: value = json.loads(text); except ValueError: return None
    # 4. Return value if isinstance(value, dict) else None
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.strip().removesuffix("```").strip()
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def check_record(record, schema):
    """Exercise 3. Every problem with a record, as a list of strings ([] if it's good).

    In plain words: schema["fields"] lists each field: its "name", its "type" ("string",
    "number", "date" or "enum"), for an enum its allowed "values", and whether it may be null
    ("nullable"). Name the field in each problem. A bool is not a number (in Python, True is
    an int), and a date must be a real one written YYYY-MM-DD. See lesson section 1.
    """
    # 1. If record isn't a dict: return ["not a JSON object"]
    # 2. names = [f["name"] for f in schema["fields"]]; problems = []
    # 3. For each key in record that isn't in names: add f"extra key: {key}"
    # 4. For f in schema["fields"]:
    #        name = f["name"]
    #        If name not in record: add f"missing key: {name}"; continue
    #        value = record[name]
    #        If value is None: if not f["nullable"]: add f"{name} is null"; continue
    #        If f["type"] == "string" and not a str: add f"{name} is not text"
    #        If f["type"] == "number" and (a bool, or not an int or float):
    #            add f"{name} is not a number"
    #        If f["type"] == "enum" and value not in f["values"]: add f"{name} not allowed: {value}"
    #        If f["type"] == "date": it must be a str, 10 characters long, and
    #            date.fromisoformat(value) must not raise ValueError; else add f"{name} is not
    #            a YYYY-MM-DD date"
    # 5. Return problems
    if not isinstance(record, dict):
        return ["not a JSON object"]
    names = [f["name"] for f in schema["fields"]]
    problems = [f"extra key: {key}" for key in record if key not in names]
    for f in schema["fields"]:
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


def field_matches(pred, gold, schema):
    """Exercise 4. For each field, True if the model got it right.

    In plain words: compare field by field. Text compares ignoring case and spaces at the ends
    ("ryman " is "Ryman"); numbers count as equal within 0.005 (12.504 is 12.5), but a bool is
    never a number; everything else must be equal. A missing key is wrong. If there's no record
    at all (pred is None), every field is wrong. See lesson section 5.
    """
    # 1. result = {}
    # 2. For f in schema["fields"]:
    #        name = f["name"]; want = gold[name]
    #        If pred isn't a dict or name not in pred: result[name] = False; continue
    #        got = pred[name]
    #        If f["type"] == "string" and both are str: same = got.strip().lower() ==
    #            want.strip().lower()
    #        Elif f["type"] == "number" and neither got nor want is None:
    #            same = got is an int or float but not a bool, and abs(got - want) < 0.005
    #        Else: same = got == want
    #        result[name] = bool(same)
    # 3. Return result
    result = {}
    for f in schema["fields"]:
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


def by_slice(rows, key, score):
    """Exercise 5. The mean of row[score] for all rows, and for each value of row[key].

    In plain words: one number for the whole test set can hide a part that got worse. Each row
    has a slice (row[key], like "seen" or "unseen") and a 0/1 score (row[score]; True counts
    as 1). Return {"all": mean of every row, then one entry per slice in sorted order}. See
    lesson section 5.
    """
    # 1. groups = {}  (slice -> list of scores)
    # 2. For row in rows: groups.setdefault(row[key], []).append(float(row[score]))
    # 3. result = {"all": sum of every score / len(rows)}
    # 4. For name in sorted(groups): result[name] = sum(groups[name]) / len(groups[name])
    # 5. Return result
    groups = {}
    for row in rows:
        groups.setdefault(row[key], []).append(float(row[score]))
    result = {"all": sum(float(r[score]) for r in rows) / len(rows)}
    for name in sorted(groups):
        result[name] = sum(groups[name]) / len(groups[name])
    return result


def leakage(train, test, train_vendors, test_vendors):
    """Exercise 6. How much of the test set the model could have seen in training.

    In plain words: "exact" counts the test notes whose text is in train exactly. "normalised"
    counts those found after normalise() on both sides (so it includes the exact ones).
    "vendor_overlap" is the share of test vendors that are also training vendors (0.0 when
    there are no test vendors). See lesson section 2.
    """
    # 1. exact_set = set(train); norm_set = {normalise(t) for t in train}
    # 2. exact = how many t in test are in exact_set
    # 3. normalised = how many t in test have normalise(t) in norm_set
    # 4. overlap = len(test_vendors & train_vendors) / len(test_vendors), or 0.0 if none
    # 5. Return {"exact": exact, "normalised": normalised, "vendor_overlap": overlap}
    exact_set = set(train)
    norm_set = {normalise(t) for t in train}
    exact = sum(t in exact_set for t in test)
    normalised = sum(normalise(t) in norm_set for t in test)
    overlap = len(test_vendors & train_vendors) / len(test_vendors) if test_vendors else 0.0
    return {"exact": exact, "normalised": normalised, "vendor_overlap": overlap}
