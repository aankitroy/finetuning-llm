"""M16 checkpoint: the capstone.

Run `uv run python modules/m16_capstone/capstone.py` first, fill in outputs/m16/expenses/writeup.md,
then `make check M=16`. The exercise tests run in seconds and need no model.
"""

import hashlib
import json
import os
import tomllib

import pytest
from conftest import MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric

SCHEMA = json.loads((MODULE_DIR / "data" / "expenses" / "schema.json").read_text())
KEYS = [f["name"] for f in SCHEMA["fields"]]
GOOD = {"vendor": "Ryman", "date": "2026-03-04", "amount": 12.5, "currency": "GBP",
        "category": "office", "paid_with": None}  # fmt: skip


def _with(**change):
    return {**GOOD, **change}


# --- exercise 1 ---


def test_target_follows_the_key_order(ex):
    assert ex.target({"b": 1, "a": None}, ["a", "b"]) == '{"a": null, "b": 1}'


def test_target_of_a_record(ex):
    got = ex.target(dict(reversed(list(GOOD.items()))), KEYS)
    assert got == ('{"vendor": "Ryman", "date": "2026-03-04", "amount": 12.5, "currency": "GBP", '
                   '"category": "office", "paid_with": null}')  # fmt: skip
    assert json.loads(got) == GOOD


def test_target_keeps_non_english_text(ex):
    assert ex.target({"v": "Café ₹"}, ["v"]) == '{"v": "Café ₹"}'


# --- exercise 2 ---


@pytest.mark.parametrize("text", [
    '{"a": 1}', '  {"a": 1}\n', '```json\n{"a": 1}\n```', '```\n{"a": 1}\n```',
])  # fmt: skip
def test_parse_record_reads_an_object(ex, text):
    assert ex.parse_record(text) == {"a": 1}


def test_parse_record_one_line_fence(ex):
    assert ex.parse_record('```{"a": 1}```') == {"a": 1}
    assert ex.parse_record('```json {"a": 1}```') == {"a": 1}


@pytest.mark.parametrize("text", [
    "", "[1]", '"text"', "42", '{"a": 1} thanks', 'Sure! {"a": 1}', '{"a": 1', "null", "```json",
    "```",
])  # fmt: skip
def test_parse_record_none_when_not_one_object(ex, text):
    assert ex.parse_record(text) is None


# --- exercise 3 ---


def test_check_record_good(ex):
    assert ex.check_record(GOOD, SCHEMA) == []


@pytest.mark.parametrize("record, word", [
    ({k: v for k, v in GOOD.items() if k != "date"}, "date"),
    (_with(tip=1), "tip"),
    (_with(amount=True), "amount"),
    (_with(amount="12.50"), "amount"),
    (_with(date="2026-02-30"), "date"),
    (_with(date="04/03/2026"), "date"),
    (_with(currency="usd"), "currency"),
    (_with(category=None), "category"),
    (_with(vendor=7), "vendor"),
    (_with(vendor=None), "vendor"),
])  # fmt: skip
def test_check_record_names_the_problem(ex, record, word):
    problems = ex.check_record(record, SCHEMA)
    assert len(problems) == 1, problems
    assert word in problems[0]


def test_check_record_date_that_is_a_number(ex):
    problems = ex.check_record(_with(date=20260304), SCHEMA)
    assert len(problems) == 1 and "date" in problems[0]


def test_check_record_allows_null_where_nullable(ex):
    assert ex.check_record(_with(date=None, paid_with=None), SCHEMA) == []


def test_check_record_integer_amount_is_a_number(ex):
    assert ex.check_record(_with(amount=12), SCHEMA) == []


def test_check_record_not_a_dict(ex):
    assert ex.check_record(None, SCHEMA)


# --- exercise 4 ---


def test_field_matches_all_right(ex):
    pred = _with(vendor=" ryman ", amount=12.504)
    assert ex.field_matches(pred, GOOD, SCHEMA) == {k: True for k in KEYS}


def test_field_matches_names_wrong_fields(ex):
    got = ex.field_matches(_with(amount=12.51, category="meals", date=None), GOOD, SCHEMA)
    assert [k for k, v in got.items() if not v] == ["date", "amount", "category"]


def test_field_matches_amount_as_text_is_wrong(ex):
    got = ex.field_matches(_with(amount="12.50", date=20260304), GOOD, SCHEMA)
    assert got["amount"] is False and got["date"] is False and got["vendor"] is True


def test_field_matches_none_is_all_wrong(ex):
    assert ex.field_matches(None, GOOD, SCHEMA) == {k: False for k in KEYS}


def test_field_matches_missing_key_and_bool_amount(ex):
    pred = {k: v for k, v in GOOD.items() if k != "vendor"} | {"amount": True}
    got = ex.field_matches(pred, _with(amount=1.0), SCHEMA)
    assert got["vendor"] is False and got["amount"] is False and got["currency"] is True


# --- exercise 5 ---


def test_by_slice(ex):
    rows = [{"s": "seen", "x": 1}, {"s": "seen", "x": 0}, {"s": "unseen", "x": 1},
            {"s": "unseen", "x": 1}]  # fmt: skip
    assert ex.by_slice(rows, "s", "x") == {"all": 0.75, "seen": 0.5, "unseen": 1.0}
    assert list(ex.by_slice(rows, "s", "x")) == ["all", "seen", "unseen"]


def test_by_slice_counts_true_as_one(ex):
    assert ex.by_slice([{"s": "a", "x": True}, {"s": "a", "x": False}], "s", "x")["a"] == 0.5


# --- exercise 6 ---


def test_leakage(ex):
    train = ["Paid Uber $5", "lunch at Pret", "coffee"]
    test = ["paid  uber $5", "lunch at Pret", "train ticket"]
    got = ex.leakage(train, test, {"Uber", "Pret"}, {"Uber", "Pret", "Amtrak", "Ola"})
    assert got == {"exact": 1, "normalised": 2, "vendor_overlap": 0.5}


def test_leakage_none(ex):
    got = ex.leakage(["a"], ["b"], {"X"}, {"Y"})
    assert got == {"exact": 0, "normalised": 0, "vendor_overlap": 0.0}


# --- your capstone.py run ---

AGREE_MIN = 0.90  # the same as capstone.AGREE_MIN
SECTIONS = ["What I built", "The data", "What worked", "What didn't", "What I'd do next"]
MIN_WORDS = 30
METRICS = ["exact_base", "exact_shipped", "undated_run1", "undated_run2",
           "served_valid_rate"]  # fmt: skip
CAPSTONE = "uv run python modules/m16_capstone/capstone.py"
SHIP = tomllib.loads((MODULE_DIR / "data" / "expenses" / "task.toml").read_text())["ship"]


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), f"No run yet. Run: {CAPSTONE}"
    return json.loads(f.read_text())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _learner():
    return not os.environ.get("FTCOURSE_SOLUTIONS")


def test_the_run_is_yours_and_current(outputs):
    r = _run(outputs)
    assert r["task"] in ("expenses", "expenses-tiny"), "make check grades the guided task."
    if not _learner():
        return
    assert not r["tiny"], f"That was a --tiny run (a tiny model). Run: {CAPSTONE}"
    assert not r["used_solutions"], "That run used the reference solutions; use your own code."
    assert r["exercises_sha256"] == _sha(MODULE_DIR / "exercises.py"), (
        f"exercises.py has changed since your last capstone.py run. Run it again: {CAPSTONE}"
    )
    data = MODULE_DIR / "data" / "expenses"
    for name, sha in r["data_sha256"].items():
        assert _sha(data / name) == sha, (
            f"data/expenses/{name} has changed since your run. Run capstone.py again."
        )
    for key in METRICS:  # the dashboard shows a real run made with your own code only
        if isinstance(r.get(key), int | float):
            report_metric(key, float(r[key]))


def test_the_data_check_passed(outputs):
    check = _run(outputs)["check"]
    assert check["ok"], f"The data check found problems: {check['problems']}"
    assert all(x["exact"] == 0 for x in check["leakage"].values()), (
        "Test notes appear in a training file (see dataset_card.md, Leakage)."
    )


def test_the_shipped_model_beats_the_base_model(outputs):
    r = _run(outputs)
    if r["tiny"]:
        pytest.skip("a --tiny run's tiny model learns nothing")
    assert r["ship"] == SHIP, (
        f"This run shipped {r['ship']}; the capstone ships {SHIP}, the run with the data fix. "
        f"Run capstone.py again without --ship."
    )
    d = r["compare"]["differences"][f"{r['ship']} - base"]
    assert d["diff"] > 0 and d["excludes_zero"], (
        f"{r['ship']} vs the base model: {100 * d['diff']:+.1f} points ({100 * d['low']:+.1f} to "
        f"{100 * d['high']:+.1f}). It should be above zero with the interval too. Look at the "
        "per-field table in report.md: which field is wrong? Check target (exercise 1)."
    )


def test_the_report_has_the_slices(outputs):
    r = _run(outputs)
    slices = r["compare"]["models"]["base"].get("slices")
    assert slices and "undated" in slices["exact"], "report.md should show the undated slice"
    report = (outputs / "report.md").read_text()
    assert "## By slice" in report and "undated" in report


def test_the_served_file(outputs):
    r = _run(outputs)
    s = r["serve"]
    assert s["forced"]["valid"] == 1.0, (
        f"With the schema forced, only {s['forced']['valid']:.0%} of replies were valid records. "
        "Check check_record (exercise 3): is it stricter than the schema?"
    )
    if r["tiny"]:
        return
    assert s["agreement"] >= AGREE_MIN, (
        f"The served file gave the same record as MLX for {s['agreement']:.0%} of the notes "
        f"(at least {AGREE_MIN:.0%} expected). Did M14's checkpoint pass? Run capstone.py again."
    )
    gguf = outputs / r["export"]["file"]
    assert gguf.exists() and _sha(gguf) == r["export"]["sha256"], (
        f"{gguf.name} is missing or changed since the run. Run capstone.py again."
    )


def test_the_deliverables_are_there(outputs):
    r = _run(outputs)
    for name in ("dataset_card.md", "report.md", f"{r['ship']}/config.json", r["export"]["file"],
                 "writeup.md"):  # fmt: skip
        assert (outputs / name).exists(), f"{name} is missing from {outputs}. Run capstone.py."


def _sections(text):
    found, current = {}, None
    for line in text.splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            found[current] = []
        elif current:
            found[current].append(line)
    return {k: "\n".join(v) for k, v in found.items()}


def test_the_writeup_is_written(outputs):
    if not _learner():
        pytest.skip("the write-up is yours to write")
    f = outputs / "writeup.md"
    assert f.exists(), f"No writeup.md yet. Run capstone.py; it makes one from a template in {f}"
    text = f.read_text()
    assert "<!-- replace this" not in text, (
        "writeup.md still has a 'replace this' line: write that part in your own words."
    )
    sections = _sections(text)
    for name in SECTIONS:
        assert name in sections, f'writeup.md needs a "## {name}" section (see the template)'
        words = len(sections[name].split())
        assert words >= MIN_WORDS, (
            f'"## {name}" has {words} words; write at least {MIN_WORDS} in your own words.'
        )


# --- understanding ---

ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m16", qid)
    assert ok, message
