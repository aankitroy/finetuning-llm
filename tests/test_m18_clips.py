"""M18's clips.py and scoring.py: the course-owned data and scoring."""

import importlib.util
import json
import random
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m18_speech_to_text"
sys.path.insert(0, str(MODULE))

import clips  # noqa: E402
import scoring  # noqa: E402


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M11 = _load(ROOT / "modules" / "m11_evaluation" / "solutions" / "exercises.py", "m11_sol_m18")


def _terms_in(text):
    return {t for t in list(clips.TERMS) + clips.MODELS if re.search(clips.term_pattern(t), text)}


def test_held_templates_only_reuse_trained_terms():
    held = [t for i, t in enumerate(clips.TEMPLATES) if i in clips.HELD]
    trained = [t for i, t in enumerate(clips.TEMPLATES) if i not in clips.HELD]
    assert len(clips.HELD) == 6 and len(trained) >= 16
    seen = set().union(*(_terms_in(t) for t in trained))
    for t in held:
        assert _terms_in(t) <= seen, t
        assert t not in trained


def test_test_voices_are_not_training_voices():
    assert not set(clips.TEST_VOICES) & set(clips.TRAIN_VOICES)
    assert len(clips.TRAIN_VOICES) == 10 and len(clips.TEST_VOICES) == 4


def test_every_template_term_is_known():
    # a term spelled in a template but missing from TERMS would be read out letter by letter
    for t in clips.TEMPLATES:
        for word in re.findall(
            r"[A-Za-z0-9_.]*[A-Z0-9_][A-Za-z0-9_.]*", t.format(m="", m2="", n="")
        ):
            word = word.strip(".")
            if word and word not in {"I", "The", "A"} and not word.istitle():
                assert any(word in k for k in clips.TERMS), (word, t)


def test_spoken_forms_have_no_written_spellings():
    rng = random.Random(1)
    for split in ("train", "test"):
        for _ in range(300):
            written, spoken = clips.sentence(rng, split)
            assert not re.search(r"[0-9_]|GGUF|JSON|LoRA|\.cpp", spoken), spoken
            assert written != spoken


def test_splits_use_their_own_templates():
    rows = clips.rows()
    held = {clips.TEMPLATES[i].split("{")[0][:18] for i in clips.HELD}
    for r in rows["test"]:
        assert r["template"] in clips.HELD and r["voice"] in clips.TEST_VOICES
    for r in rows["train"]:
        assert r["template"] not in clips.HELD and r["voice"] in clips.TRAIN_VOICES
    assert held


def test_rows_are_deterministic_and_sized():
    a, b = clips.rows(), clips.rows()
    assert a == b
    assert len(a["train"]) == 400 and len(a["test"]) == 100
    tiny = clips.rows(tiny=True)
    assert len(tiny["train"]) == 16 and len(tiny["test"]) == 8
    assert {r["rate"] for r in a["train"]} <= {160, 175, 190}


def test_installed_voices_parses_say_output():
    out = (
        "Samantha            en_US    # Hello! My name is Samantha.\n"
        "Eddy (English (US)) en_US    # Hello! My name is Eddy.\n"
        "Tara (English (India)) en_IN    # Hello!\n"
        "Bad News            en_US    # Hello\n"
    )

    def fake(cmd, **kw):
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr="")

    assert clips.installed_voices(run=fake) == {
        "Samantha", "Eddy (English (US))", "Tara (English (India))", "Bad News"
    }  # fmt: skip


def test_missing_voices():
    everything = set(clips.TRAIN_VOICES + clips.TEST_VOICES)
    assert clips.missing_voices(everything) == []
    assert clips.missing_voices(everything - {"Moira", "Fred"}) == ["Fred", "Moira"]


def _write_wav(path, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(np.asarray(samples, dtype=np.int16).tobytes())


class FakeSay:
    """Stands in for subprocess.run: writes a short WAV to the -o path, or fails on cue."""

    def __init__(self, fail=()):
        self.fail = list(fail)  # per call: None (ok), "timeout", "error", "partial"
        self.calls = 0

    def __call__(self, cmd, **kw):
        self.calls += 1
        what = self.fail.pop(0) if self.fail else None
        out = Path(cmd[cmd.index("-o") + 1])
        if what == "timeout":
            out.write_bytes(b"RIFF")  # a half-written file
            raise subprocess.TimeoutExpired(cmd, kw.get("timeout"))
        if what == "error":
            raise subprocess.CalledProcessError(1, cmd)
        if what == "partial":
            out.write_bytes(b"RIFF")
            return subprocess.CompletedProcess(cmd, 0)
        _write_wav(out, [100, -100] * 800)
        return subprocess.CompletedProcess(cmd, 0)


def test_speak_writes_the_clip(tmp_path):
    say = FakeSay()
    clips.speak("hello", "Samantha", 175, tmp_path / "a.wav", run=say)
    assert (tmp_path / "a.wav").exists() and not list(tmp_path.glob("*.part*"))
    assert say.calls == 1


def test_speak_retries_once_after_a_hang(tmp_path):
    say = FakeSay(fail=["timeout"])
    clips.speak("hello", "Samantha", 175, tmp_path / "a.wav", run=say)
    assert say.calls == 2 and clips.load_wav(tmp_path / "a.wav").size == 1600


def test_speak_gives_up_with_a_plain_message(tmp_path):
    say = FakeSay(fail=["timeout", "partial"])
    with pytest.raises(clips.ClipError, match=r"a\.wav.*Samantha"):
        clips.speak("hello", "Samantha", 175, tmp_path / "a.wav", run=say)
    assert not (tmp_path / "a.wav").exists() and not list(tmp_path.glob("*.part*"))


def test_make_writes_then_reuses(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "macos_version", lambda: "26.7.3")
    say = FakeSay()
    data = clips.make(tmp_path, tiny=True, run=say)
    assert say.calls == 24
    saved = json.loads((tmp_path / "clips.json").read_text())
    assert saved["key"] == clips.key(tiny=True) and len(saved["test"]) == 8
    assert all(Path(r["audio"]).exists() for r in saved["train"] + saved["test"])
    assert data["test"][0]["text"] == saved["test"][0]["text"]
    clips.make(tmp_path, tiny=True, run=say)
    assert say.calls == 24


def test_a_new_macos_makes_the_clips_again(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "macos_version", lambda: "26.7.3")
    say = FakeSay()
    clips.make(tmp_path, tiny=True, run=say)
    monkeypatch.setattr(clips, "macos_version", lambda: "27.0")
    clips.make(tmp_path, tiny=True, run=say)
    assert say.calls == 48


def test_a_failed_make_leaves_no_clips_json(tmp_path, monkeypatch):
    monkeypatch.setattr(clips, "macos_version", lambda: "26.7.3")
    say = FakeSay(fail=[None, "error", "error"])
    with pytest.raises(clips.ClipError):
        clips.make(tmp_path, tiny=True, run=say)
    assert not (tmp_path / "clips.json").exists()
    clips.make(tmp_path, tiny=True, run=FakeSay())  # starts again cleanly
    assert (tmp_path / "clips.json").exists()


def test_load_wav_round_trip(tmp_path):
    _write_wav(tmp_path / "a.wav", [0, 16384, -32768])
    audio = clips.load_wav(tmp_path / "a.wav")
    assert audio.dtype == np.float32 and audio.tolist() == [0.0, 0.5, -1.0]


def test_load_wav_wants_16khz(tmp_path):
    with wave.open(str(tmp_path / "b.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(22050)
        w.writeframes(b"\x00\x00" * 10)
    with pytest.raises(ValueError, match="16000"):
        clips.load_wav(tmp_path / "b.wav")


def test_normalize():
    n = scoring.normalize
    assert n("Q4_K_M") == n("Q4-KM") == n("Q4KM") == ["q4km"]
    assert n("llama.cpp") == n("Lama.CPP".replace("Lama", "llama")) == ["llamacpp"]
    assert n("Fine-tune Qwen, then export Q4_K_M.") == [
        "finetune",
        "qwen",
        "then",
        "export",
        "q4km",
    ]
    assert n("Valid  Jason!") == ["valid", "jason"]
    assert n("") == []


def test_word_errors():
    w = scoring.word_errors
    assert w(["a", "b", "c"], ["a", "x", "c", "d"]) == 2
    assert w([], ["a"]) == 1 and w(["a"], []) == 1 and w(["a", "b"], ["a", "b"]) == 0
    assert w(["a", "b", "c"], ["c", "b", "a"]) == 2


def test_wer_sums_errors_over_words():
    s = scoring.wer(["the KV cache", "valid JSON"], ["the KV cash", "valid Jason here"])
    assert s["errors"] == 3 and s["words"] == 5 and s["wer"] == 0.6
    assert s["per_clip"] == [{"errors": 1, "words": 3}, {"errors": 2, "words": 2}]


def test_term_hits():
    hits = scoring.term_hits(
        ["Serve the GGUF with llama.cpp.", "The KV cache and the GGUF."],
        ["Serve the GTUF with Lama.cpp.", "The KV cache and the gguf."],
        ["GGUF", "llama.cpp", "KV cache", "JSON"],
    )
    assert hits == {"GGUF": {"n": 2, "right": 1}, "llama.cpp": {"n": 1, "right": 0},
                    "KV cache": {"n": 1, "right": 1}}  # fmt: skip


def test_intervals_match_m11_when_clips_have_the_same_length():
    rng = np.random.default_rng(3)
    words = [5] * 40
    base = rng.integers(0, 4, 40).tolist()
    tuned = rng.integers(0, 2, 40).tolist()
    got = scoring.paired(base, tuned, words)
    want = M11.paired_difference([t / 5 for t in tuned], [b / 5 for b in base])
    assert got["excludes_zero"] == want["excludes_zero"]
    for k in ("diff", "low", "high"):
        assert got[k] == pytest.approx(want[k], abs=1e-4)
    i = scoring.interval(tuned, words)
    low, high = M11.bootstrap_ci([t / 5 for t in tuned])
    assert i["value"] == pytest.approx(sum(tuned) / 200, abs=1e-4)
    assert (i["low"], i["high"]) == (pytest.approx(low, abs=1e-4), pytest.approx(high, abs=1e-4))


def test_the_scorer_normalizes_exactly_as_the_exercise_says():
    # make check re-scores with scoring.normalize and needs the run's number: a correct learner
    # must never fail that because the two disagree (e.g. on a curly apostrophe)
    sol = _load(MODULE / "solutions" / "exercises.py", "m18_sol_norm")
    for text in ["Save Gemma’s safetensors", "it's", "Q4_K_M, “quoted” — dash", "Lama.CPP!"]:
        assert scoring.normalize(text) == sol.normalize(text), text
