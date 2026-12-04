"""M14 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

Exercise 1 merges an adapter into the weights it sits on. 2, 3 and 4 are what a GGUF file needs
besides the weights: llama.cpp's name for every tensor, the model's settings, and the
vocabulary. 5 is Q8_0 quantization, written so exactly that your bytes match llama.cpp's.
6 is the size arithmetic. export.py uses all six to turn your rewrite assistant into one file.

Check your work any time with:  make check M=14
Stuck?  make hint M=14 EX=1  (a nudge, logged on your dashboard)
"""

import re

import numpy as np  # noqa: F401  (exercises 5 and 6 use it)

try:
    import mlx.core as mx  # noqa: F401  (exercise 1 works on MLX arrays)
except ImportError:  # MLX runs only on Apple-silicon Macs; exercises 2 to 6 work anywhere
    mx = None

LAYER = re.compile(r"model\.layers\.(\d+)\.(.+)\.(weight|bias)")  # number, part, kind
PARTS = {  # Hugging Face's name for a part of a layer -> llama.cpp's
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
}
OTHERS = {  # the tensors outside the layers
    "model.embed_tokens.weight": "token_embd.weight",
    "model.norm.weight": "output_norm.weight",
    "lm_head.weight": "output.weight",
}
NORMAL, CONTROL, USER_DEFINED, UNUSED = 1, 3, 4, 5  # gguf.TokenType's numbers
LOOKS_SPECIAL = re.compile(r"^<\|.*\|>$")  # like <|im_end|> or <|fim_prefix|>
BLOCK = 32  # Q8_0 stores weights in blocks of 32


# --- your exercises ---


def merge_lora(weight, lora_a, lora_b, scale, embedding=False):
    """Exercise 1. The weight with the adapter added in: one matrix instead of three.

    In plain words: a LoRA adapter adds scale * (A @ B) to what the layer computes. For a linear
    layer, A is (inputs x rank) and B is (rank x outputs), but the weight is stored
    (outputs x inputs), so the change must be turned around (.T) before it is added. The token
    embedding stores its weight (tokens x dims) and its A is (tokens x rank), B (rank x dims):
    already the right way round, so no .T. Work in float32 and give the result back in the
    weight's own dtype. See lesson section 1.
    """
    # 1. delta = scale * (lora_a.astype(mx.float32) @ lora_b.astype(mx.float32))
    # 2. If not embedding: delta = delta.T
    # 3. Return (weight.astype(mx.float32) + delta).astype(weight.dtype)
    raise NotImplementedError("Exercise 1: merge_lora")


def gguf_tensor_name(name):
    """Exercise 2. llama.cpp's name for a tensor, or None if llama.cpp has no use for it.

    In plain words: inside a layer, "model.layers.3.self_attn.q_proj.weight" becomes
    "blk.3.attn_q.weight": blk, the layer number, the part's new name from PARTS, and weight or
    bias. The three tensors outside the layers are in OTHERS. Anything else (like rotary_emb's
    inv_freq, which llama.cpp works out for itself) gives None. See lesson section 3.
    """
    # 1. If name in OTHERS: return OTHERS[name]
    # 2. m = LAYER.fullmatch(name)
    # 3. If not m or m.group(2) not in PARTS: return None
    # 4. Return f"blk.{m.group(1)}.{PARTS[m.group(2)]}.{m.group(3)}"
    raise NotImplementedError("Exercise 2: gguf_tensor_name")


def gguf_settings(config):
    """Exercise 3. The model's settings, under the names a GGUF file uses.

    In plain words: llama.cpp can't read config.json, so the numbers it needs to build the
    model go in the file. Each one is a config.json value under a new name:
    context_length (max_position_embeddings), embedding_length (hidden_size), block_count
    (num_hidden_layers), feed_forward_length (intermediate_size), head_count
    (num_attention_heads), head_count_kv (num_key_value_heads), rope_freq_base (rope_theta)
    and layer_norm_rms_epsilon (rms_norm_eps). See lesson section 3.
    """
    # 1. Return a dict with those eight keys, each set to config[<its config.json name>]
    raise NotImplementedError("Exercise 3: gguf_settings")


def build_vocab(tokenizer_json, n_vocab):
    """Exercise 4. Every token in id order, its type, and the merge rules as "a b" strings.

    In plain words: tokenizer_json["model"]["vocab"] maps ordinary tokens to ids, and
    tokenizer_json["added_tokens"] lists the extra ones (each a dict with "id", "content" and
    "special"). Make a list of n_vocab tokens, one per row of the embedding. An added token is
    CONTROL if it is marked special or LOOKS_SPECIAL, otherwise USER_DEFINED; ordinary tokens
    are NORMAL; an id nobody uses becomes "[PAD<id>]", UNUSED. The merges may be pairs like
    ["a", "b"] or strings like "a b"; give them all as strings. See lesson section 4.
    """
    # 1. tokens = {i: (t, NORMAL) for t, i in tokenizer_json["model"]["vocab"].items()}
    # 2. For each added token a: special = a["special"] or LOOKS_SPECIAL.match(a["content"])
    # 3.     tokens[a["id"]] = (a["content"], CONTROL if special else USER_DEFINED)
    # 4. names = [tokens.get(i, (f"[PAD{i}]", UNUSED))[0] for i in range(n_vocab)]; same for types
    # 5. merges = [m if isinstance(m, str) else " ".join(m)
    #              for m in tokenizer_json["model"]["merges"]]
    # 6. Return names, types, merges
    raise NotImplementedError("Exercise 4: build_vocab")


def quantize_q8_0(x):
    """Exercise 5. Q8_0 quantization: 34 bytes for every 32 weights, exactly as llama.cpp does it.

    In plain words: cut the weights into blocks of 32 (a length that doesn't divide by 32 is an
    error). In each block, the scale d is the largest absolute value divided by 127, so the
    biggest weight becomes +-127. Each weight becomes round(x * (1 / d)) as an int8, with
    halves rounded away from zero (2.5 -> 3, -2.5 -> -3), the way C's roundf does; a block of
    zeros has d = 0 and all-zero numbers. A block is stored as d in float16 (2 bytes) followed
    by its 32 int8 numbers (32 bytes). Use float32 throughout, as llama.cpp does: then your
    bytes are the same as its. See lesson section 5.
    """
    # 1. blocks = np.asarray(x, np.float32).reshape(-1)
    # 2. If blocks.size % BLOCK: raise ValueError("Q8_0 needs whole blocks of 32 weights")
    # 3. blocks = blocks.reshape(-1, BLOCK)
    #    d = np.abs(blocks).max(axis=1, keepdims=True) / np.float32(127)
    # 4. inv = np.divide(np.float32(1), d, out=np.zeros_like(d), where=d > 0)
    # 5. v = blocks * inv; q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    # 6. out = np.zeros((len(blocks), 34), np.uint8)
    # 7. out[:, :2] = d.astype(np.float16).view(np.uint8); out[:, 2:] = q.view(np.uint8)
    # 8. Return out.tobytes()
    raise NotImplementedError("Exercise 5: quantize_q8_0")


def dequantize_q8_0(data, n):
    """Exercise 5, the other way. n float32 weights back from Q8_0 bytes: each is d * q.

    In plain words: read the bytes as rows of 34, the first 2 of each row as a float16 d, the
    other 32 as int8 numbers, and multiply. See lesson section 5.
    """
    # 1. rows = np.frombuffer(data, np.uint8).reshape(-1, 34)
    # 2. d = rows[:, :2].copy().view(np.float16).astype(np.float32)
    # 3. q = rows[:, 2:].copy().view(np.int8).astype(np.float32)
    # 4. Return (d * q).reshape(-1)[:n]
    raise NotImplementedError("Exercise 5: dequantize_q8_0")


def bits_per_weight(n_bytes, n_weights):
    """Exercise 6. How many bits each weight costs, on average.

    In plain words: a byte is 8 bits, so it's 8 * n_bytes / n_weights. Q8_0 costs 8.5 (the
    extra half bit is the scale each block of 32 carries). See lesson section 6.
    """
    # 1. Return 8 * n_bytes / n_weights
    raise NotImplementedError("Exercise 6: bits_per_weight")
