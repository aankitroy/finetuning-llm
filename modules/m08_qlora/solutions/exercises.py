"""M8 reference solutions. Use `make solution M=08 EX=3` instead of reading this file."""

import mlx.core as mx


def quantize(w, bits, group_size):
    rows, cols = w.shape
    groups = w.reshape(rows, cols // group_size, group_size)
    low = groups.min(axis=-1, keepdims=True)
    high = groups.max(axis=-1, keepdims=True)
    levels = 2**bits - 1
    scale = (high - low) / levels
    safe = mx.where(scale == 0, 1.0, scale)
    codes = mx.clip(mx.round((groups - low) / safe), 0, levels).astype(mx.uint8)
    return codes.reshape(rows, cols), scale.squeeze(-1), low.squeeze(-1)


def dequantize(codes, scales, biases, group_size):
    rows, cols = codes.shape
    groups = codes.reshape(rows, cols // group_size, group_size).astype(mx.float32)
    w = groups * scales[..., None] + biases[..., None]
    return w.reshape(rows, cols)


def bits_per_weight(bits, group_size):
    return bits + 32 / group_size


def quantized_gb(n_params, bits, group_size):
    return n_params * bits_per_weight(bits, group_size) / 8 / 1e9


def convert_to_4bit(hf_path, out_dir, bits, group_size):
    from mlx_lm import convert

    convert(hf_path, out_dir, quantize=True, q_bits=bits, q_group_size=group_size)
