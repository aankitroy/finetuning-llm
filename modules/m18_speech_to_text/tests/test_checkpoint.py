"""M18 checkpoint: speech-to-text.

Run `uv run python modules/m18_speech_to_text/train.py` first, then `make check M=18`.
The exercise tests run in seconds and need no model.
"""

import hashlib
import json
import os

import numpy as np
import pytest
import scoring
from conftest import MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric

# Each kind of parameter in Whisper small (taken from the model's 479).
ENCODER = ["model.encoder.conv1.weight", "model.encoder.conv2.bias",
           "model.encoder.embed_positions.weight", "model.encoder.layers.0.self_attn.q_proj.weight",
           "model.encoder.layers.11.fc1.bias", "model.encoder.layer_norm.weight"]  # fmt: skip
DECODER = ["model.decoder.embed_tokens.weight", "model.decoder.embed_positions.weight",
           "model.decoder.layers.0.self_attn.q_proj.weight",
           "model.decoder.layers.3.encoder_attn.k_proj.weight",
           "model.decoder.layers.11.fc2.bias", "model.decoder.layer_norm.bias",
           "proj_out.weight"]  # fmt: skip

# --- exercise 1 ---


def test_n_frames(ex):
    assert ex.n_frames(30, 16000, 160) == 3000
    assert ex.n_frames(10, 16000, 160) == 1000
    assert ex.n_frames(2.5, 16000, 160) == 250


# --- exercise 2 ---


def test_pad_or_trim_pads_with_silence(ex):
    audio = np.ones(10, dtype=np.float32)
    out = ex.pad_or_trim(audio, 16)
    assert out.shape == (16,) and out.dtype == np.float32
    assert out[:10].tolist() == [1.0] * 10 and out[10:].tolist() == [0.0] * 6
    assert audio.tolist() == [1.0] * 10  # the clip you passed in is unchanged


def test_pad_or_trim_cuts_long_clips(ex):
    assert ex.pad_or_trim(np.arange(20, dtype=np.float32), 16).tolist() == list(range(16))
    assert ex.pad_or_trim(np.ones(16, dtype=np.float32), 16).shape == (16,)


# --- exercise 3 ---


def test_normalize(ex):
    assert ex.normalize("Fine-tune Qwen, then export Q4_K_M.") == [
        "finetune", "qwen", "then", "export", "q4km"
    ]  # fmt: skip
    assert ex.normalize("Valid  Jason!") == ["valid", "jason"]
    assert ex.normalize("") == []


@pytest.mark.parametrize("a, b", [
    ("Q4_K_M", "Q4KM"), ("Q4_K_M", "q4-k-m"), ("llama.cpp", "Llama.CPP"), ("Q8_0", "Q8-0"),
    ("it's", "its"),
])  # fmt: skip
def test_normalize_ignores_spelling_conventions(ex, a, b):
    assert ex.normalize(a) == ex.normalize(b)


# --- exercise 4 ---


@pytest.mark.parametrize("ref, hyp, want", [
    (["a", "b", "c"], ["a", "x", "c", "d"], 2), ([], ["a"], 1), (["a"], [], 1),
    (["a", "b"], ["a", "b"], 0), (["a", "b", "c"], ["c", "b", "a"], 2),
    (["the", "kv", "cache"], ["the", "kv", "cash"], 1),
    (["valid", "json"], ["valid", "jason", "here"], 2),
])  # fmt: skip
def test_word_errors(ex, ref, hyp, want):
    assert ex.word_errors(ref, hyp) == want


# --- exercise 5 ---

SOT, EN, TRANSCRIBE, NO_TIMESTAMPS, EOT = 50258, 50259, 50359, 50363, 50257


def test_transcript_labels(ex):
    ids = [SOT, EN, TRANSCRIBE, NO_TIMESTAMPS, 2421, 7, EOT]
    assert ex.transcript_labels(ids, SOT, 9) == [EN, TRANSCRIBE, NO_TIMESTAMPS, 2421, 7, EOT,
                                                 -100, -100, -100]  # fmt: skip
    assert ex.transcript_labels(ids, SOT, 6) == ids[1:]


def test_transcript_labels_wants_the_start_token_first(ex):
    with pytest.raises(ValueError):
        ex.transcript_labels([EN, TRANSCRIBE, 7, EOT], SOT, 9)


def test_transcript_labels_too_long(ex):
    with pytest.raises(ValueError):
        ex.transcript_labels([SOT, EN, TRANSCRIBE, 7, EOT], SOT, 3)


# --- exercise 6 ---


def test_is_trainable(ex):
    assert [n for n in DECODER if not ex.is_trainable(n)] == []
    assert [n for n in ENCODER if ex.is_trainable(n)] == []


# --- your train.py run ---

MAX_RATIO = 2 / 3  # the tuned WER must be at most two thirds of the base model's
MIN_RELOAD = 0.95
MAX_PEAK_GB = 16
TRAIN = "uv run python modules/m18_speech_to_text/train.py"


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), f"No run yet. Run: {TRAIN}"
    return json.loads(f.read_text())


def _learner():
    return not os.environ.get("FTCOURSE_SOLUTIONS")


def test_the_run_is_yours_and_current(outputs):
    r = _run(outputs)
    if not _learner():
        return
    assert not r["tiny"], f"That was a --tiny run (a tiny model). Run: {TRAIN}"
    assert not r["used_solutions"], "That run used the reference solutions; use your own code."
    sha = hashlib.sha256((MODULE_DIR / "exercises.py").read_bytes()).hexdigest()
    assert r["exercises_sha256"] == sha, (
        f"exercises.py has changed since your last train.py run. Run it again: {TRAIN}"
    )
    for key in ("wer_base", "wer_tuned", "train_seconds", "peak_gb"):
        report_metric(key, float(r[key]))


def test_the_scores_are_right(outputs):
    # the course's own normalize and word_errors, on the transcripts your run saved
    r = _run(outputs)
    refs = [c["text"] for c in r["clips"]]
    for name in ("base", "tuned"):
        want = scoring.wer(refs, [c[name] for c in r["clips"]])["wer"]
        assert abs(r[f"wer_{name}"] - want) < 1e-9, (
            f"Your run scored the {name} model's transcripts at {r[f'wer_{name}']:.1%} WER; the "
            f"course's scorer gets {want:.1%}. Check normalize and word_errors (exercises 3 and "
            "4), then run train.py again."
        )


def test_the_tuned_model_beats_the_base_model(outputs):
    r = _run(outputs)
    d = r["compare"]["tuned - base"]
    assert d["diff"] < 0 and d["excludes_zero"], (
        f"Tuned vs base: {100 * d['diff']:+.1f} points of WER ({100 * d['low']:+.1f} to "
        f"{100 * d['high']:+.1f}). It should be below zero with the interval too. Check "
        "transcript_labels (exercise 5) and is_trainable (exercise 6)."
    )


def test_the_tuned_model_is_much_better(outputs):
    r = _run(outputs)
    assert r["wer_tuned"] <= MAX_RATIO * r["wer_base"], (
        f"The tuned WER is {r['wer_tuned']:.1%} against the base model's {r['wer_base']:.1%}; "
        f"it should be at most two thirds of it ({MAX_RATIO * r['wer_base']:.1%})."
    )


def test_the_saved_model_loads_back(outputs):
    r = _run(outputs)
    assert r["reload_same"] >= MIN_RELOAD, (
        f"The saved model, loaded again, wrote the same transcript for only "
        f"{r['reload_same']:.0%} of the clips. Run train.py again."
    )


def test_memory(outputs):
    r = _run(outputs)
    assert r["peak_gb"] <= MAX_PEAK_GB, f"Peak memory {r['peak_gb']} GB (at most {MAX_PEAK_GB})."


# --- understanding ---

ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m18", qid)
    assert ok, message
