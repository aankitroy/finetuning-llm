"""M19's mascot.py and image_scoring.py: the course-owned pictures and scoring."""

import importlib.util
import os
import random
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m19_image_generation"
sys.path.insert(0, str(MODULE))

import image_scoring  # noqa: E402
import mascot  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M11 = _load(ROOT / "modules" / "m11_evaluation" / "solutions" / "exercises.py", "m11_sol_m19")


def test_pictures_are_the_same_every_time():
    a, b = mascot.pictures(), mascot.pictures()
    assert len(a) == 20
    assert mascot.key(a) == mascot.key(b)
    assert all(p.size == (512, 512) and p.mode == "RGB" for p in a)


def _near(img, colour, tol=10):
    px = np.asarray(img, dtype=int)
    return (np.abs(px - np.array(colour)).max(axis=-1) <= tol).sum()


def test_every_picture_shows_ftbot():
    for p in mascot.pictures():
        assert _near(p, mascot.BODY) > 1000  # the orange body
        assert _near(p, mascot.VISOR) > 200  # the teal visor


def test_pictures_differ():
    pics = mascot.pictures()
    assert len({mascot.key([p]) for p in pics}) == 20


def test_key_changes_with_one_pixel():
    pics = mascot.pictures(n=2)
    k = mascot.key(pics)
    pics[1].putpixel((0, 0), (1, 2, 3))
    assert mascot.key(pics) != k


def test_make_writes_then_reuses(tmp_path):
    paths = mascot.make(tmp_path, n=3, size=64)
    assert [p.name for p in paths] == ["ftbot_00.png", "ftbot_01.png", "ftbot_02.png"]
    assert (tmp_path / "key.txt").exists()
    before = [os.stat(p).st_mtime_ns for p in paths]
    again = mascot.make(tmp_path, n=3, size=64)
    assert again == paths
    assert [os.stat(p).st_mtime_ns for p in paths] == before


def test_make_redraws_when_a_picture_changed(tmp_path):
    paths = mascot.make(tmp_path, n=2, size=64)
    Image.new("RGB", (64, 64)).save(paths[0])
    mascot.make(tmp_path, n=2, size=64)
    assert mascot.key([Image.open(p).convert("RGB") for p in paths]) == mascot.key(
        mascot.pictures(n=2, size=64)
    )


def test_load_folder_crops_and_resizes(tmp_path):
    Image.new("RGB", (300, 200), (255, 0, 0)).save(tmp_path / "a.png")
    Image.new("RGB", (100, 100), (0, 255, 0)).save(tmp_path / "b.JPG")
    (tmp_path / "notes.txt").write_text("hi")
    pics = mascot.load_folder(tmp_path)
    assert len(pics) == 2
    assert all(p.size == (512, 512) and p.mode == "RGB" for p in pics)


def test_load_folder_empty(tmp_path):
    with pytest.raises(ValueError, match=str(tmp_path)):
        mascot.load_folder(tmp_path)


def test_draw_uses_its_rng():
    a = mascot.draw(random.Random(1), size=64)
    b = mascot.draw(random.Random(1), size=64)
    assert mascot.key([a]) == mascot.key([b])


def test_cosine_to_set():
    assert image_scoring.cosine_to_set([1.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]) == pytest.approx(
        0.70710678
    )
    assert image_scoring.cosine_to_set([5.0, 0.0], [[1.0, 0.0], [0.0, 1.0]]) == pytest.approx(
        0.70710678
    )
    assert image_scoring.cosine_to_set([0.0, 3.0], [[0.0, 1.0]]) == pytest.approx(1.0)


def test_paired_and_interval_match_m11():
    rng = np.random.default_rng(3)
    base = rng.uniform(0.6, 0.8, 18).tolist()
    tuned = (np.array(base) + rng.normal(0.05, 0.05, 18)).tolist()
    got = image_scoring.paired(base, tuned)
    want = M11.paired_difference(tuned, base)
    assert got["above_zero"] == (want["low"] > 0)
    for k in ("diff", "low", "high"):
        assert got[k] == pytest.approx(want[k], abs=1e-4)
    i = image_scoring.interval(tuned)
    low, high = M11.bootstrap_ci(tuned)
    assert i["value"] == pytest.approx(np.mean(tuned), abs=1e-4)
    assert (i["low"], i["high"]) == (pytest.approx(low, abs=1e-4), pytest.approx(high, abs=1e-4))


def test_diffusers_is_installed():
    import diffusers

    major, minor = (int(x) for x in diffusers.__version__.split(".")[:2])
    assert (major, minor) >= (0, 43)
