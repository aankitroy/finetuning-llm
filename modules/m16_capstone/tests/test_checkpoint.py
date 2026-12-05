"""M16 checkpoint: the capstone.

Run `uv run python modules/m16_capstone/capstone.py` first, fill in outputs/m16/expenses/writeup.md,
then `make check M=16`. The exercise tests run in seconds and need no model.
"""

import json

import pytest
from conftest import MODULE_DIR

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


@pytest.mark.parametrize("text", [
    "", "[1]", '"text"', "42", '{"a": 1} thanks', 'Sure! {"a": 1}', '{"a": 1', "null",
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
