"""M16's data: made by make_data.py, reproducible, and split so the undated slice is honest."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m16_capstone"
DATA = MODULE / "data" / "expenses"


def make_data():
    spec = importlib.util.spec_from_file_location("m16_make_data", MODULE / "make_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(name):
    return [json.loads(x) for x in (DATA / f"{name}.jsonl").read_text().splitlines()]


def vendors(name):
    return {r["gold"]["vendor"] for r in rows(name)}


def test_data_is_reproducible(tmp_path):
    make_data().main(tmp_path)
    for f in sorted(DATA.iterdir()):
        assert (tmp_path / f.name).read_bytes() == f.read_bytes(), f.name


def test_run1_notes_all_have_a_date_and_run2_some_dont():
    assert all(r["gold"]["date"] is not None for r in rows("dated"))
    undated = sum(r["gold"]["date"] is None for r in rows("mixed"))
    assert 150 <= undated <= 250


def test_the_two_runs_have_the_same_vendors():
    md = make_data()
    allowed = set().union(*md.VENDORS.values())
    assert vendors("dated") <= allowed and vendors("mixed") <= allowed


def test_test_slices_are_by_date():
    test = rows("test")
    assert sum(r["slice"] == "undated" for r in test) == 100
    assert all((r["gold"]["date"] is None) == (r["slice"] == "undated") for r in test)


def test_some_test_vendors_are_in_no_training_file():
    unseen = vendors("test") - (vendors("dated") | vendors("mixed") | vendors("valid"))
    assert set().union(*make_data().UNSEEN.values()) >= unseen
    assert sum(r["gold"]["vendor"] in unseen for r in rows("test")) == 50


def test_sizes():
    assert [len(rows(n)) for n in ("dated", "mixed", "valid", "test")] == [900, 900, 50, 200]


def test_no_test_text_in_training():
    norm = make_data().normalise
    test = {norm(r["text"]) for r in rows("test")}
    for n in ("dated", "mixed", "valid"):
        assert not test & {norm(r["text"]) for r in rows(n)}
