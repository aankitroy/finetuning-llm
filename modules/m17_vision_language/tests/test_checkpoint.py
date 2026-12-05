"""M17 checkpoint: vision-language models.

Run `uv run python modules/m17_vision_language/train.py` first, then `make check M=17`.
The exercise tests run in seconds and need no model.
"""

import re

import pytest

# Each kind of linear layer in SmolVLM-500M (taken from the model's 298).
VISION = [f"model.vision_model.encoder.layers.0.self_attn.{p}"
          for p in ("q_proj", "k_proj", "v_proj", "out_proj")]  # fmt: skip
VISION += ["model.vision_model.encoder.layers.11.mlp.fc1",
           "model.vision_model.encoder.layers.3.mlp.fc2"]  # fmt: skip
CONNECTOR = ["model.connector.modality_projection.proj"]
TEXT_ATTN = [f"model.text_model.layers.{i}.self_attn.{p}" for i in (0, 31)
             for p in ("q_proj", "k_proj", "v_proj", "o_proj")]  # fmt: skip
TEXT_OTHER = ["model.text_model.layers.0.mlp.gate_proj", "model.text_model.layers.5.mlp.up_proj",
              "model.text_model.layers.7.mlp.down_proj", "lm_head"]  # fmt: skip


def _matches(regex, names):
    return [n for n in names if re.fullmatch(regex, n)]


# --- exercise 1 ---


def test_patches(ex):
    assert ex.patches(512, 16) == 1024
    assert ex.patches(224, 14) == 256


# --- exercise 2 ---


def test_pixel_shuffle_shape(ex):
    assert ex.pixel_shuffle_shape(1024, 768, 4) == (64, 12288)
    assert ex.pixel_shuffle_shape(256, 64, 2) == (64, 256)


@pytest.mark.parametrize("n, scale", [(1000, 4), (1024, 3), (36, 4)])
def test_pixel_shuffle_shape_needs_a_square_grid(ex, n, scale):
    with pytest.raises(ValueError):
        ex.pixel_shuffle_shape(n, 768, scale)


# --- exercise 3 ---


@pytest.mark.parametrize("w, h, split, want", [
    (384, 512, True, 832), (384, 512, False, 64), (512, 512, True, 1088), (2000, 300, True, 320),
    (300, 2000, True, 320), (1000, 700, True, 832), (100, 100, True, 1088),
])  # fmt: skip
def test_image_tokens(ex, w, h, split, want):
    # checked against SmolVLM's own processor for every one of these sizes
    assert ex.image_tokens(w, h, 2048, 512, 64, split) == want


# --- exercise 4 ---


def test_vlm_messages(ex):
    assert ex.vlm_messages("Read it.") == [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Read it."}]}
    ]


# --- exercise 5 ---


def test_answer_labels(ex):
    assert ex.answer_labels([1, 2, 3, 4], 2) == [-100, -100, 3, 4]
    assert ex.answer_labels([5, 6, 7], 0) == [5, 6, 7]


def test_answer_labels_all_prompt(ex):
    assert ex.answer_labels([1, 2, 3], 3) == [-100, -100, -100]
    assert ex.answer_labels([1, 2, 3], 9) == [-100, -100, -100]


# --- exercise 6 ---


def test_lora_target_regex_text(ex):
    r = ex.lora_target_regex(["text"])
    assert _matches(r, TEXT_ATTN) == TEXT_ATTN
    assert _matches(r, VISION + CONNECTOR + TEXT_OTHER) == []


def test_lora_target_regex_text_and_connector(ex):
    r = ex.lora_target_regex(["text", "connector"])
    assert _matches(r, TEXT_ATTN + CONNECTOR) == TEXT_ATTN + CONNECTOR
    assert _matches(r, VISION + TEXT_OTHER) == []


@pytest.mark.parametrize("parts", [["vision"], ["text", "everything"], []])
def test_lora_target_regex_refuses_other_parts(ex, parts):
    with pytest.raises(ValueError):
        ex.lora_target_regex(parts)
