"""M17's train.py: the tiny end-to-end run, caching, and plain messages for what can go wrong."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m17_vision_language"
sys.path.insert(0, str(MODULE))

import fake_vlm  # noqa: E402
import train  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

pytest.importorskip("torch")
pytest.importorskip("peft")


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("outputs")
    mp.setenv("FTCOURSE_OUTPUTS", str(out))
    mp.setenv("FTCOURSE_SOLUTIONS", "1")
    yield out
    mp.undo()


def test_tiny_end_to_end(env, capsys):
    assert train.main(["--tiny"]) == 0
    out = train.outputs_dir(tiny=True)
    assert out.name == "m17-tiny"
    run = json.loads((out / "run.json").read_text())
    assert run["tiny"] and run["variant"] == "default" and run["image_tokens"] == 64
    assert run["exact_tuned"] == 1.0 and run["reload_same"] == 1.0
    assert set(run["compare"]) >= {"base", "tuned", "tuned - base"}
    assert (out / "report.md").exists() and (out / "default" / "adapter").exists()
    assert not (env / "m17" / "run.json").exists()
    assert "make check M=17" in capsys.readouterr().out


def test_second_run_reuses(env):
    calls = []

    def fake(stage, tiny, extra=None):
        calls.append(stage)

    train.base_replies(tiny=True, split=False, launch=fake)
    train.variant_run("default", tiny=True, launch=fake)
    assert calls == []


def test_keys_follow_only_what_each_step_uses(env, monkeypatch):
    ex = load_exercise(MODULE)
    before = (train.base_key(ex, True, False), train.train_key(ex, "default", True))

    class Other:
        def __getattr__(self, name):
            return getattr(ex, name)

        def patches(self, *a):  # an exercise training doesn't use
            return 7

    assert (
        train.base_key(Other(), True, False),
        train.train_key(Other(), "default", True),
    ) == before

    class Labels(Other):
        def answer_labels(self, ids, n):  # one training does use
            return [-100] * len(ids)

    assert train.base_key(Labels(), True, False) == before[0]
    assert train.train_key(Labels(), "default", True) != before[1]


def test_an_exercise_that_raises_is_named(monkeypatch):
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    ex = load_exercise(MODULE)

    class Broken:
        def __getattr__(self, name):
            return getattr(ex, name)

        def answer_labels(self, ids, n):
            return ids[n + 1]  # an off-by-one that raises

    with pytest.raises(train.ExerciseError, match="answer_labels"):
        train.preflight(Broken())


def test_preflight_names_an_unwritten_exercise(monkeypatch):
    monkeypatch.delenv("FTCOURSE_SOLUTIONS", raising=False)
    with pytest.raises(train.MissingStep, match="Exercise 1: patches"):
        train.preflight(load_exercise(MODULE))


def test_targets_matching_nothing_or_the_vision_encoder_stop():
    model = fake_vlm.FakeVLM()
    with pytest.raises(train.ExerciseError, match="matched no layer"):
        train.check_targets(model, r"nothing_like_this")
    with pytest.raises(train.ExerciseError, match="vision_model"):
        train.check_targets(model, r".*q_proj")
    names = train.check_targets(model, load_exercise(MODULE).lora_target_regex(["text"]))
    assert names and all("text_model" in n for n in names)


def test_a_missing_model_is_one_plain_line(monkeypatch):
    def offline(*a, **k):
        raise OSError("couldn't connect")

    monkeypatch.setattr(train, "_from_pretrained", offline)
    with pytest.raises(train.MissingStep, match=r"SmolVLM-500M-Instruct.*1 GB"):
        train.load_model(tiny=False)


def test_a_crash_while_training_writes_no_run(env, monkeypatch):
    out = train.outputs_dir(tiny=True)
    (out / "run.json").unlink(missing_ok=True)

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "variant_run", boom)
    with pytest.raises(KeyboardInterrupt):
        train.main(["--tiny"])
    assert not (out / "run.json").exists()
