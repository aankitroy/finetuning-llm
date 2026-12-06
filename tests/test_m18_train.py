"""M18's train.py and transcribe.py: the tiny end-to-end run, caching, and plain messages."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m18_speech_to_text"
sys.path.insert(0, str(MODULE))

import clips  # noqa: E402
import scoring  # noqa: E402
import tiny_whisper  # noqa: E402
import transcribe  # noqa: E402

train = transcribe.train  # M18's train.py, under its own name (M17's tests import a `train` too)

from common.checkpoint import load_exercise  # noqa: E402

pytest.importorskip("torch")
pytest.importorskip("peft")
if sys.platform != "darwin" or not shutil.which("say"):
    pytest.skip("M18's clips are spoken by macOS's say", allow_module_level=True)


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("outputs")
    mp.setenv("FTCOURSE_OUTPUTS", str(out))
    mp.setenv("FTCOURSE_SOLUTIONS", "1")
    assert train.main(["--tiny"]) == 0
    yield out
    mp.undo()


class Wrap:
    """The solutions, with some exercises swapped for broken ones."""

    def __init__(self, ex, **swaps):
        self._ex, self._swaps = ex, swaps

    def __getattr__(self, name):
        return self._swaps.get(name) or getattr(self._ex, name)


@pytest.fixture
def sol(monkeypatch):
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    return load_exercise(MODULE)


def test_tiny_end_to_end(env, capsys):
    out = train.outputs_dir(tiny=True)
    assert out.name == "m18-tiny" and not (env / "m18" / "run.json").exists()
    run = json.loads((out / "run.json").read_text())
    assert run["tiny"] and run["variant"] == "default" and run["n_test"] == 8
    assert run["wer_base"] > 0.5 and run["wer_tuned"] == 0.0 and run["reload_same"] == 1.0
    assert set(run["compare"]) == {"base", "tuned", "tuned - base"}
    assert (out / "report.md").exists() and (out / "default" / "model").exists()
    assert run["terms"] and all(t["tuned"] == t["n"] for t in run["terms"].values())


def test_the_run_wer_is_what_scoring_gives_on_its_transcripts(env):
    run = json.loads((train.outputs_dir(tiny=True) / "run.json").read_text())
    refs = [c["text"] for c in run["clips"]]
    for name in ("base", "tuned"):
        assert scoring.wer(refs, [c[name] for c in run["clips"]])["wer"] == run[f"wer_{name}"]


def test_second_run_reuses(env):
    calls = []

    def fake(stage, tiny, extra=None):
        calls.append(stage)

    train.base_transcripts(tiny=True, launch=fake)
    train.variant_run("default", tiny=True, steps=train.TINY_STEPS, launch=fake)
    assert calls == []


def test_keys_follow_only_what_each_step_uses(env, sol):
    before = (train.base_key(sol, True), train.train_key(sol, "default", True, 6))
    scorer = Wrap(sol, normalize=lambda t: t.split())  # an exercise neither step uses
    assert (train.base_key(scorer, True), train.train_key(scorer, "default", True, 6)) == before
    labels = Wrap(sol, transcript_labels=lambda ids, s, n: ids + [-100] * (n - len(ids)))
    assert train.base_key(labels, True) == before[0]
    assert train.train_key(labels, "default", True, 6) != before[1]
    pad = Wrap(sol, pad_or_trim=lambda a, n: np.zeros(n, dtype=np.float32))
    assert train.base_key(pad, True) != before[0]
    assert train.train_key(sol, "default", True, 7) != before[1]


def test_missing_voices_stop_first_with_their_names(env, monkeypatch, capsys):
    monkeypatch.setattr(clips, "installed_voices", lambda: {"Samantha"})

    def never(*a, **k):
        raise AssertionError("nothing else should run")

    monkeypatch.setattr(train, "preflight", never)
    monkeypatch.setattr(clips, "make", never)
    assert train.main(["--tiny"]) == 1
    out = capsys.readouterr().out
    assert "Moira" in out and "Fred" in out and "Manage Voices" in out
    assert out.strip().count("\n") == 0


@pytest.mark.parametrize("name, number, broken", [
    ("transcript_labels", 5, lambda ids, s, n: list(ids) + [-100] * (n + 1 - len(ids))),
    ("is_trainable", 6, lambda name: True),
    ("is_trainable", 6, lambda name: "decoder" in name and "layers" in name),
    ("normalize", 3, lambda text: text.lower().split()),
    ("pad_or_trim", 2, lambda a, n: a),
    ("word_errors", 4, lambda r, h: len(h)),
    ("n_frames", 1, lambda s, r, h: s * r // 512),
])  # fmt: skip
def test_a_wrong_exercise_is_named_before_the_model_loads(sol, name, number, broken):
    with pytest.raises(train.ExerciseError, match=rf"{name} \(exercise {number}\)"):
        train.preflight(Wrap(sol, **{name: broken}))


def test_an_exercise_that_raises_is_named(sol):
    def boom(ids, sot, n):
        return ids[n + 10]

    with pytest.raises(train.ExerciseError, match=r"transcript_labels \(exercise 5\) raised"):
        train.preflight(Wrap(sol, transcript_labels=boom))


def test_preflight_names_an_unwritten_exercise(monkeypatch):
    monkeypatch.delenv("FTCOURSE_SOLUTIONS", raising=False)
    with pytest.raises(train.MissingStep, match="Exercise 1: n_frames"):
        train.preflight(load_exercise(MODULE))


def test_freeze_stops_on_the_encoder_or_nothing(sol):
    model = tiny_whisper.fresh()
    with pytest.raises(train.ExerciseError, match="encoder"):
        train.freeze(Wrap(sol, is_trainable=lambda n: True), model)
    with pytest.raises(train.ExerciseError, match="froze every parameter"):
        train.freeze(Wrap(sol, is_trainable=lambda n: False), model)
    trained, total = train.freeze(sol, model)
    assert 0 < trained < total
    assert all(not p.requires_grad for n, p in model.named_parameters() if "encoder." in n)


def test_a_missing_model_is_one_plain_line(monkeypatch):
    def offline(*a, **k):
        raise OSError("We couldn't connect to 'https://huggingface.co'.\nCheck your internet...")

    monkeypatch.setattr(train, "_from_pretrained", offline)
    with pytest.raises(train.MissingStep, match=r"openai/whisper-small.*1 GB") as e:
        train.load_model(tiny=False)
    assert "\n" not in str(e.value) and "couldn't connect" not in str(e.value)


def test_a_clip_that_wont_speak_is_a_plain_message(env, monkeypatch, capsys):
    def stuck(*a, **k):
        raise clips.ClipError("macOS couldn't speak the clip test0003.wav with the voice Moira")

    monkeypatch.setattr(clips, "make", stuck)
    assert train.main(["--tiny"]) == 1
    assert "test0003.wav" in capsys.readouterr().out


def test_a_crash_while_training_writes_no_run(env, monkeypatch):
    out = train.outputs_dir(tiny=True)
    (out / "run.json").unlink(missing_ok=True)

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "variant_run", boom)
    with pytest.raises(KeyboardInterrupt):
        train.main(["--tiny"])
    assert not (out / "run.json").exists()


def test_a_stage_stopped_by_macos_is_explained(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, -9))
    with pytest.raises(train.StageFailed, match="memory"):
        train.run_child("train", tiny=True)


def test_transcribe_side_by_side(env, monkeypatch, capsys):
    data = json.loads((train.outputs_dir(tiny=True) / "clips.json").read_text())
    clip = data["test"][0]

    def fake_afconvert(cmd, **k):
        shutil.copy(cmd[-2], cmd[-1])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(tiny_whisper.TinyWhisper, "answers", {}, raising=False)
    assert transcribe.main([clip["audio"], "--tiny"], run=fake_afconvert) == 0
    out = capsys.readouterr().out
    assert "base:  I hear speech." in out and "tuned:" in out


def test_transcribe_before_training_says_what_to_run(env, monkeypatch, capsys):
    monkeypatch.setattr(train, "outputs_dir", lambda tiny=False: env / "nothing-here")
    wav = env / "x.wav"
    wav.write_bytes(b"")
    assert transcribe.main([str(wav), "--tiny"]) == 1
    assert "Run first" in capsys.readouterr().out
