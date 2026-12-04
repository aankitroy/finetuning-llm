"""How q8_0_reference.npz was made (run once by the course author; needs llama.cpp).

A tiny qwen2 GGUF in F32 whose blk.0.ffn_down.weight is a 4 x 64 array with the awkward blocks
(all zero, exact halves, a negative maximum, large values); llama-quantize turns it into Q8_0 and
the bytes of that one tensor are saved next to the array. Usage:
    uv run python modules/m14_export/tests/fixtures/make_q8_0_reference.py OUT.npz
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np

H = 64  # hidden size, feed-forward size and vocabulary size of the tiny model


def fixture_array(rng):
    x = rng.normal(0, 0.05, (4, 64)).astype(np.float32)
    x[0, :32] = 0.0  # an all-zero block
    x[0, 32:] = np.arange(32) - 15.5  # halves everywhere
    x[1, :32] = np.linspace(-127, 0, 32)  # the largest value is negative; d = 1 exactly
    x[1, :32][[3, 5, 7]] = [-2.5, 3.5, 0.5]  # exact .5 steps with d = 1
    x[2, 32:] *= 1000  # large values
    return x


def main(out):
    rng = np.random.default_rng(0)
    x = fixture_array(rng)
    folder = Path(tempfile.mkdtemp())
    f32, q8 = folder / "tiny_f32.gguf", folder / "tiny_q8.gguf"
    w = gguf.GGUFWriter(str(f32), "qwen2")
    w.add_context_length(256)
    w.add_embedding_length(H)
    w.add_block_count(1)
    w.add_feed_forward_length(H)
    w.add_head_count(2)
    w.add_head_count_kv(2)
    w.add_rope_freq_base(1e4)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_file_type(gguf.LlamaFileType.ALL_F32)
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("qwen2")
    w.add_token_list([f"t{i}" for i in range(H)])
    w.add_token_types([gguf.TokenType.NORMAL] * H)
    w.add_token_merges([])

    def rand(*shape):
        return rng.normal(0, 0.02, shape).astype(np.float32)

    w.add_tensor("token_embd.weight", rand(H, H))
    w.add_tensor("output_norm.weight", np.ones(H, np.float32))
    for name in ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up"]:
        w.add_tensor(f"blk.0.{name}.weight", rand(H, H))
    for name in ["attn_q", "attn_k", "attn_v"]:
        w.add_tensor(f"blk.0.{name}.bias", rand(H))
    w.add_tensor("blk.0.attn_norm.weight", np.ones(H, np.float32))
    w.add_tensor("blk.0.ffn_norm.weight", np.ones(H, np.float32))
    w.add_tensor("blk.0.ffn_down.weight", x)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    subprocess.run(["llama-quantize", str(f32), str(q8), "Q8_0"], check=True, capture_output=True)
    tensor = {t.name: t for t in gguf.GGUFReader(str(q8)).tensors}["blk.0.ffn_down.weight"]
    np.savez(out, x=x, q8_0=np.frombuffer(np.asarray(tensor.data).tobytes(), np.uint8))


if __name__ == "__main__":
    main(sys.argv[1])
