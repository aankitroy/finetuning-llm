"""M18 checkpoint: speech-to-text.

Run `uv run python modules/m18_speech_to_text/train.py` first, then `make check M=18`.
The exercise tests run in seconds and need no model.
"""

import numpy as np
import pytest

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
