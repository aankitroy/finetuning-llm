"""M17's receipts.py and score.py: the course-owned data and scoring."""

import importlib.util
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m17_vision_language"
sys.path.insert(0, str(MODULE))

import receipts  # noqa: E402
import score  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M16 = _load(ROOT / "modules" / "m16_capstone" / "solutions" / "exercises.py", "m16_sol")
M11 = _load(ROOT / "modules" / "m11_evaluation" / "solutions" / "exercises.py", "m11_sol")
M16_DATA = ROOT / "modules" / "m16_capstone" / "data" / "expenses"
GOOD = {"vendor": "Uber", "date": "2026-03-03", "amount": 23.5, "currency": "USD",
        "category": "travel", "paid_with": "card"}  # fmt: skip
needs_fonts = pytest.mark.skipif(not receipts.FONTS, reason="no macOS fonts here")


@needs_fonts
def test_drawing_is_deterministic():
    a = receipts.draw(GOOD, random.Random(3)).tobytes()
    b = receipts.draw(GOOD, random.Random(3)).tobytes()
    assert a == b


@needs_fonts
def test_every_line_fits_the_paper():
    record = dict(GOOD, vendor="Mandarin Oriental Hotel Group", amount=12345678.9, currency="INR")
    for seed in range(20):
        lines = receipts.layout(record, random.Random(seed))
        for text, font, x, _y, anchor in lines:
            width = font.getlength(text)
            left = x - (width / 2 if anchor == "ma" else width if anchor == "ra" else 0)
            assert (
                left >= receipts.MARGIN - 1
                and left + width <= receipts.SIZE[0] - receipts.MARGIN + 1
            ), (text, seed)


@needs_fonts
def test_make_writes_the_splits(tmp_path):
    info = receipts.make(tmp_path)
    assert len(info["train"]) == 600 and len(info["test"]) == 100
    assert sum(r["slice"] == "undated" for r in info["test"]) == 50
    assert all((r["gold"]["date"] is None) == (r["slice"] == "undated") for r in info["test"])
    assert Path(info["test"][0]["image"]).exists()
    again = receipts.make(tmp_path)  # cached: the same, not drawn again
    assert again == info


@needs_fonts
def test_tiny_make_is_small(tmp_path):
    info = receipts.make(tmp_path, tiny=True)
    assert len(info["train"]) == 8 and len(info["test"]) == 4


def test_instruction_is_m16s_for_receipts():
    assert "receipt" in score.INSTRUCTION and "user's note" not in score.INSTRUCTION
    assert '"paid_with"' in score.INSTRUCTION


REPLIES = [
    None, "", "Sure! {}", "[1, 2]", '{"vendor": "x"', "```json\n{}\n```", '"text"', "{}",
    '```{"vendor": "Uber", "date": "2026-03-03", "amount": 23.5, "currency": "USD", '
    '"category": "travel", "paid_with": "card"}```',
    '{"vendor": "uber ", "date": null, "amount": "23.50", "currency": "usd", '
    '"category": "travel", "paid_with": "card"}',
    json.dumps(GOOD),
]  # fmt: skip


def test_rules_match_m16():
    schema = json.loads((M16_DATA / "schema.json").read_text())
    keys = [f["name"] for f in schema["fields"]]
    assert score.KEYS == keys
    assert score.target(GOOD) == M16.target(GOOD, keys)
    for r in REPLIES:
        text = r or ""
        assert score.parse_record(text) == M16.parse_record(text), r
        rec = score.parse_record(text)
        assert score.check_record(rec) == M16.check_record(rec, schema), r
        assert score.field_matches(rec, GOOD) == M16.field_matches(rec, GOOD, schema), r


def test_score_never_raises_and_counts():
    rows = [{"gold": GOOD, "slice": "dated"}] * len(REPLIES)
    s = score.score(REPLIES, rows)
    assert s["exact_rate"] == pytest.approx(2 / len(REPLIES))
    assert s["slices"]["exact"]["dated"] == s["exact_rate"]
    assert set(s["fields"]) == set(score.KEYS)


def test_intervals_match_m11():
    a = [float(i % 3 == 0) for i in range(100)]
    b = [float(i % 4 == 0) for i in range(100)]
    low, high = M11.bootstrap_ci(a)
    i = score.interval(a)
    assert (i["low"], i["high"]) == (round(low, 4), round(high, 4))
    assert score.paired(a, b) == {k: (round(v, 4) if isinstance(v, float) else v)
                                  for k, v in M11.paired_difference(a, b).items()}  # fmt: skip
