"""M16's data: made by make_data.py, reproducible, and split so the unseen slice is honest."""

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


def test_wide_contains_narrow_vendors():
    md = make_data()
    for cat, names in md.NARROW.items():
        assert set(names) <= set(md.WIDE[cat])
    assert vendors("narrow") <= vendors("wide") | set().union(*md.NARROW.values())


def test_unseen_vendors_in_no_training_file():
    unseen = {r["gold"]["vendor"] for r in rows("test") if r["slice"] == "unseen"}
    assert unseen
    assert not unseen & (vendors("narrow") | vendors("wide") | vendors("valid"))
    seen = {r["gold"]["vendor"] for r in rows("test") if r["slice"] == "seen"}
    assert seen <= vendors("narrow") | set().union(*make_data().NARROW.values())


def test_sizes():
    assert [len(rows(n)) for n in ("narrow", "wide", "valid", "test")] == [900, 900, 50, 200]
    assert sum(r["slice"] == "unseen" for r in rows("test")) == 100


def test_no_test_text_in_training():
    norm = make_data().normalise
    test = {norm(r["text"]) for r in rows("test")}
    for n in ("narrow", "wide", "valid"):
        assert not test & {norm(r["text"]) for r in rows(n)}
