"""M14 checkpoint: merge, quantize & export.

Run `uv run python modules/m14_export/export.py` first, then `make check M=14`.
The exercise tests run in seconds and need neither llama.cpp nor a model.
"""

import hashlib
import json
import os

import numpy as np
import pytest
from conftest import FIXTURES, MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric

QWEN_CONFIG = {  # Qwen2.5-1.5B's config.json, as downloaded
    "architectures": ["Qwen2ForCausalLM"], "attention_dropout": 0.0, "bos_token_id": 151643,
    "eos_token_id": 151643, "hidden_act": "silu", "hidden_size": 1536, "initializer_range": 0.02,
    "intermediate_size": 8960, "max_position_embeddings": 131072, "max_window_layers": 28,
    "model_type": "qwen2", "num_attention_heads": 12, "num_hidden_layers": 28,
    "num_key_value_heads": 2, "rms_norm_eps": 1e-06, "rope_theta": 1000000.0,
    "sliding_window": 131072, "tie_word_embeddings": True, "torch_dtype": "bfloat16",
    "use_cache": True, "use_sliding_window": False, "vocab_size": 151936,
}  # fmt: skip


@pytest.fixture(scope="module")
def mx():
    return pytest.importorskip("mlx.core", reason="merging uses MLX, on Apple-silicon Macs only")


# --- exercise 1 ---


def _lora_layer(mx, embedding, rows=40, cols=16):
    import mlx.nn as nn
    from mlx_lm.tuner.lora import LoRAEmbedding, LoRALinear

    mx.random.seed(0)
    if embedding:
        layer = LoRAEmbedding.from_base(nn.Embedding(rows, cols), r=4, scale=2.0)
    else:
        layer = LoRALinear.from_base(nn.Linear(cols, rows), r=4, scale=2.0)
    layer.lora_b = mx.random.normal(layer.lora_b.shape) * 0.1  # a trained adapter: B is not 0
    return layer


@pytest.mark.parametrize("embedding", [False, True], ids=["linear", "embedding"])
def test_merge_lora_matches_mlx_lm(ex, mx, embedding):
    layer = _lora_layer(mx, embedding)
    base = layer.embedding if embedding else layer.linear
    got = ex.merge_lora(base.weight, layer.lora_a, layer.lora_b, 2.0, embedding=embedding)
    want = layer.fuse().weight
    assert got.shape == want.shape, f"merged shape {got.shape}, should be {want.shape}"
    assert mx.abs(got - want).max().item() < 1e-5, "the merged weight differs from mlx-lm's fuse()"


def test_merge_lora_embedding_flag_matters(ex, mx):
    layer = _lora_layer(mx, embedding=True, rows=16, cols=16)  # square, so both layouts compute
    w, a, b = layer.embedding.weight, layer.lora_a, layer.lora_b
    as_linear = ex.merge_lora(w, a, b, 2.0, embedding=False)
    as_embedding = ex.merge_lora(w, a, b, 2.0, embedding=True)
    assert mx.abs(as_linear - as_embedding).max().item() > 1e-3, (
        "embedding=True should skip the transpose; with it, the result should differ"
    )


# --- exercise 2 ---


@pytest.mark.parametrize(
    "name, want",
    [
        ("model.layers.3.self_attn.q_proj.weight", "blk.3.attn_q.weight"),
        ("model.layers.3.self_attn.q_proj.bias", "blk.3.attn_q.bias"),
        ("model.layers.0.self_attn.k_proj.weight", "blk.0.attn_k.weight"),
        ("model.layers.0.self_attn.v_proj.bias", "blk.0.attn_v.bias"),
        ("model.layers.27.self_attn.o_proj.weight", "blk.27.attn_output.weight"),
        ("model.layers.5.mlp.gate_proj.weight", "blk.5.ffn_gate.weight"),
        ("model.layers.5.mlp.up_proj.weight", "blk.5.ffn_up.weight"),
        ("model.layers.5.mlp.down_proj.weight", "blk.5.ffn_down.weight"),
        ("model.layers.12.input_layernorm.weight", "blk.12.attn_norm.weight"),
        ("model.layers.12.post_attention_layernorm.weight", "blk.12.ffn_norm.weight"),
        ("model.embed_tokens.weight", "token_embd.weight"),
        ("model.norm.weight", "output_norm.weight"),
        ("lm_head.weight", "output.weight"),
        ("model.layers.0.self_attn.rotary_emb.inv_freq", None),
    ],
)
def test_gguf_tensor_name(ex, name, want):
    got = ex.gguf_tensor_name(name)
    assert got == want, f"gguf_tensor_name({name!r}) should be {want!r}, got {got!r}"


# --- exercise 3 ---


def test_gguf_settings(ex):
    got = ex.gguf_settings(QWEN_CONFIG)
    want = {
        "context_length": 131072, "embedding_length": 1536, "block_count": 28,
        "feed_forward_length": 8960, "head_count": 12, "head_count_kv": 2,
        "rope_freq_base": 1e6, "layer_norm_rms_epsilon": 1e-6,
    }  # fmt: skip
    assert got == want, f"gguf_settings gave {got}"


# --- exercise 4 ---

TOKENIZER_JSON = {
    "model": {
        "vocab": {"a": 0, "b": 1, "ab": 2, "Ġx": 3},
        "merges": [["a", "b"], "Ġ x"],  # newer files store pairs, older ones "a b" strings
    },
    "added_tokens": [
        {"id": 4, "content": "<|endoftext|>", "special": True},
        {"id": 5, "content": "<|fim_prefix|>", "special": False},  # looks special: control
        {"id": 6, "content": "<think>", "special": False},
        {"id": 9, "content": "<|im_end|>", "special": True},  # past the end of the BPE vocab
    ],
}
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5  # gguf.TokenType's numbers


def test_build_vocab(ex):
    tokens, types, merges = ex.build_vocab(TOKENIZER_JSON, 10)
    assert tokens == ["a", "b", "ab", "Ġx", "<|endoftext|>", "<|fim_prefix|>", "<think>",
                      "[PAD7]", "[PAD8]", "<|im_end|>"]  # fmt: skip
    assert [int(t) for t in types] == [NORMAL] * 4 + [CONTROL, CONTROL, USER_DEFINED,
                                                       UNUSED, UNUSED, CONTROL]  # fmt: skip
    assert merges == ["a b", "Ġ x"]


def test_build_vocab_pads_to_the_embedding_rows(ex):
    tokens, types, _ = ex.build_vocab(TOKENIZER_JSON, 12)
    assert len(tokens) == len(types) == 12
    assert tokens[10:] == ["[PAD10]", "[PAD11]"]


# --- exercise 5 ---


def test_quantize_q8_0_matches_llama_cpp_bytes(ex):
    ref = np.load(FIXTURES / "q8_0_reference.npz")
    got = ex.quantize_q8_0(ref["x"])
    assert isinstance(got, bytes), "quantize_q8_0 should return bytes"
    assert len(got) == ref["x"].size // 32 * 34, "34 bytes per block of 32"
    want = ref["q8_0"].tobytes()
    bad = [i // 34 for i in range(len(want)) if got[i] != want[i]]
    assert not bad, f"bytes differ from llama-quantize's in blocks {sorted(set(bad))}"


def test_dequantize_q8_0_round_trip(ex):
    x = np.load(FIXTURES / "q8_0_reference.npz")["x"]
    back = ex.dequantize_q8_0(ex.quantize_q8_0(x), x.size)
    assert back.shape == (x.size,)
    blocks = x.reshape(-1, 32)
    d = np.abs(blocks).max(axis=1, keepdims=True) / 127
    err = np.abs(back.reshape(-1, 32) - blocks)
    assert (err <= d / 2 + d * 1e-3 + 1e-12).all(), "each weight should be within half a step"
    assert (back.reshape(-1, 32)[0] == 0).all(), "an all-zero block comes back as zeros"


def test_quantize_q8_0_needs_whole_blocks(ex):
    with pytest.raises(ValueError):
        ex.quantize_q8_0(np.ones(33, np.float32))


# --- exercise 6 ---


@pytest.mark.parametrize("n_bytes, n_weights, want", [(34, 32, 8.5), (144, 256, 4.5),
                                                      (2, 1, 16.0)])  # fmt: skip
def test_bits_per_weight(ex, n_bytes, n_weights, want):
    assert ex.bits_per_weight(n_bytes, n_weights) == pytest.approx(want)


# --- your export.py run ---

MAX_PEAK_GB = 16
MMLU_N = 285
N_SENTENCES = 50
FILES = ["f16", "q8_0", "q4_k_m"]
NO_COST = ["format_rate", "mmlu"]


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), "No run yet. Run: uv run python modules/m14_export/export.py"
    return json.loads(f.read_text())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_run_is_yours_and_current(outputs):
    r = _run(outputs)
    for key in ("size_q4_gb", "mmlu_q4_ratio", "q8_bytes_match", "tokens_per_sec_q4",
                "peak_mem_gb"):  # fmt: skip
        if r.get(key) is not None:
            report_metric(key, float(r[key]))
    if os.environ.get("FTCOURSE_SOLUTIONS"):
        return
    assert not r["tiny"], "That was a --tiny run. Run export.py without --tiny."
    assert not r["used_solutions"], "That run used the reference solutions; use your own code."
    assert r["exercises_sha256"] == _sha(MODULE_DIR / "exercises.py"), (
        "exercises.py has changed since your last export.py run. Run it again."
    )
    root = outputs.parent
    for f, sha in zip(("m10", "m12"), r["adapter_sha256"], strict=True):
        assert _sha(root / f / "adapter" / "adapters.safetensors") == sha, (
            f"Your {f.upper()} adapter has changed since this export. Run export.py again."
        )


def test_your_merge_and_file_match_the_tools(outputs):
    r = _run(outputs)
    assert r["merge_ok"], (
        f"Your merged weights differ from mlx-lm's by up to {r['merge_max_diff']:.4f} (more than "
        "0.01). Check merge_lora (exercise 1): the .T for linear layers, none for the embedding."
    )
    if r["tiny"]:
        pytest.skip("a --tiny run checks the pipeline; llama.cpp can't read the tiny model")
    assert r["tokenize"]["ok"], (
        "llama.cpp split some text into different tokens than Hugging Face does. Check "
        "build_vocab (exercise 4): token order, types and merges. Mismatches are in run.json."
    )
    assert r["q8_bytes_match"], (
        "Your quantize_q8_0 gave different bytes from llama-quantize's for "
        f"{[n for n, ok in r['q8_bytes']['tensors'].items() if not ok]}. Check exercise 5: "
        "float32 throughout, x * (1 / d), and halves rounded away from zero."
    )


def test_every_file_answers_and_knows_as_much(outputs):
    r = _run(outputs)
    if r["tiny"]:
        pytest.skip("a --tiny run checks the pipeline, not the numbers")
    assert r["n_sentences"] == N_SENTENCES and r["mmlu_n"] == MMLU_N, "Run export.py as it is"
    for kind in FILES:
        fmt = r["models"][kind]["format_rate"]["value"]
        assert fmt >= 0.95, (
            f"The {kind} file answered in the Plain: format {100 * fmt:.0f}% of the time; it "
            "should be at least 95%. If F16 is low too, check the vocabulary (exercise 4)."
        )
    for key in NO_COST:
        d = r["diffs"]["q8_0"][key]
        assert d["high"] >= 0, f"Q8_0 is worse than F16 on {key} beyond noise: {d}"
    assert r["mmlu_q4_ratio"] >= 0.90, (
        f"Q4_K_M kept {100 * r['mmlu_q4_ratio']:.0f}% of F16's MMLU; it should keep 90%."
    )
    assert r["peak_mem_gb"] <= MAX_PEAK_GB, (
        f"A step peaked at {r['peak_mem_gb']:.1f} GB; the budget is {MAX_PEAK_GB} GB. Close the "
        "lesson notebook and other big apps, then run export.py again."
    )


def test_every_number_has_an_interval(outputs):
    r = _run(outputs)
    for model, metrics in r["models"].items():
        for name, m in metrics.items():
            if isinstance(m, dict):
                assert m["low"] <= m["value"] <= m["high"], (
                    f"{model} {name}: {m['value']} is outside its interval. Check your M11 "
                    "bootstrap_ci"
                )
    for kind, diffs in r["diffs"].items():
        for name, d in diffs.items():
            assert d["low"] - 1e-9 <= d["diff"] <= d["high"] + 1e-9, (
                f"{kind} {name}: the difference is outside its interval. Check your M11 "
                "paired_difference"
            )


def test_model_card(outputs):
    r = _run(outputs)
    card = outputs / "MODEL_CARD.md"
    assert card.exists(), "No model card yet: export.py writes outputs/m14/MODEL_CARD.md"
    text = card.read_text()
    assert "Apache-2.0" in text, "The model card must name the base model's licence"
    if not r["tiny"]:
        assert "Qwen/Qwen2.5-1.5B" in text, "The model card must name the base model"


# --- understanding ---

ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m14", qid)
    assert ok, message
