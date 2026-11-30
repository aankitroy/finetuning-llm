"""M8 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

Exercises 1 and 2 squeeze a weight matrix into 4 bits and back, by hand. Exercises 3 and 4
count what that saves. Exercise 5 does it for real, to a 7-billion-parameter model.
train.py also uses your M5 and M7 exercises for the batches, the adapter and reloading it.

Check your work any time with:  make check M=08
Stuck?  make hint M=08 EX=1  (a nudge, logged on your dashboard)
"""

import mlx.core as mx  # noqa: F401  (you'll want mx.round, mx.clip, mx.where)


def quantize(w, bits, group_size):
    """Exercise 1. Store a weight matrix in `bits` bits per number, one group at a time.

    In plain words: cut each row of w into groups of group_size numbers. For each group, find
    its smallest and largest number. With 4 bits there are 2**4 = 16 levels, evenly spaced from
    the smallest (level 0) to the largest (level 15). Store each number as the nearest level
    (a whole number, its code), plus, once per group, the spacing between levels (the scale)
    and where level 0 sits (the bias). See lesson section 2.
    """
    # 1. rows, cols = w.shape
    # 2. groups = w.reshape(rows, cols // group_size, group_size)
    # 3. low = groups.min(axis=-1, keepdims=True), and high the same with .max
    # 4. levels = 2**bits - 1   (the highest code: 15 for 4 bits)
    # 5. scale = (high - low) / levels
    # 6. A group whose numbers are all equal has scale 0, and you can't divide by 0:
    #    safe = mx.where(scale == 0, 1.0, scale)
    # 7. codes = mx.clip(mx.round((groups - low) / safe), 0, levels).astype(mx.uint8)
    # 8. Return codes.reshape(rows, cols), scale.squeeze(-1), low.squeeze(-1)
    #    (squeeze(-1) drops the size-1 last axis keepdims kept: one scale per group)
    raise NotImplementedError("Exercise 1: quantize")


def dequantize(codes, scales, biases, group_size):
    """Exercise 2. Turn codes back into ordinary numbers.

    In plain words: each code says "this many scales above the bias". So the number is
    code * scale + bias, using its own group's scale and bias. The result is close to the
    original, but not equal: every number moved to its nearest level. See lesson section 2.
    """
    # 1. rows, cols = codes.shape
    # 2. groups = codes.reshape(rows, cols // group_size, group_size).astype(mx.float32)
    # 3. w = groups * scales[..., None] + biases[..., None]
    #    ([..., None] adds a size-1 axis, so one scale spreads over its whole group)
    # 4. Return w.reshape(rows, cols)
    raise NotImplementedError("Exercise 2: dequantize")


def bits_per_weight(bits, group_size):
    """Exercise 3. How many bits each weight really costs, counting its group's scale and bias.

    In plain words: every weight has its own code (bits). Each group also keeps a scale and a
    bias, 16 bits each, shared by its group_size weights. Add a weight's share of those to its
    own bits. See lesson section 3.
    """
    # 1. Return bits + (16 + 16) / group_size
    raise NotImplementedError("Exercise 3: bits_per_weight")


def quantized_gb(n_params, bits, group_size):
    """Exercise 4. How big a model is once quantized, in gigabytes.

    In plain words: number of weights, times bits per weight (exercise 3), divided by 8 for
    bytes, divided by a billion for GB. See lesson section 3.
    """
    # 1. Return n_params * bits_per_weight(bits, group_size) / 8 / 1e9
    raise NotImplementedError("Exercise 4: quantized_gb")


def convert_to_4bit(hf_path, out_dir, bits, group_size):
    """Exercise 5. Quantize a whole model with mlx-lm and save it to a folder.

    In plain words: mlx-lm's convert reads a Hugging Face model, quantizes every linear layer's
    weights the way you did in exercise 1 (with bits and group_size you choose), and writes the
    result, with its tokenizer and config, to out_dir. prepare.py calls this on the 7B model.
    See lesson section 4.
    """
    # 1. from mlx_lm import convert
    # 2. convert(hf_path, out_dir, quantize=True, q_bits=bits, q_group_size=group_size)
    raise NotImplementedError("Exercise 5: convert_to_4bit")
