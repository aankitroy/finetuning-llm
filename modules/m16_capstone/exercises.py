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
    raise NotImplementedError("Exercise 1: target")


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
    raise NotImplementedError("Exercise 2: parse_record")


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
    raise NotImplementedError("Exercise 3: check_record")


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
    raise NotImplementedError("Exercise 4: field_matches")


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
    raise NotImplementedError("Exercise 5: by_slice")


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
    raise NotImplementedError("Exercise 6: leakage")
