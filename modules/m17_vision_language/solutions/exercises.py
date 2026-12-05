"""M17 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

These are about how a model sees: how many patches an image is cut into (1), what the projector
does to them (2), how many image tokens a picture costs (3), the chat with an image in it (4),
which tokens training learns from (5), and which parts of the model to train (6).
train.py uses 4, 5 and 6; the lesson and the checkpoint use all six.

Check your work any time with:  make check M=17
Stuck?  make hint M=17 EX=1  (a nudge, logged on your dashboard)
"""

import math  # noqa: F401  (exercises 2 and 3 use it)

# --- your exercises ---


def patches(image_size, patch_size):
    """Exercise 1. How many patches a square image is cut into.

    In plain words: the vision encoder cuts the image into square patches, patch_size pixels on
    each side, in a grid. A 512-pixel image with 16-pixel patches is a 32 by 32 grid. See lesson
    section 2.
    """
    # 1. per_side = image_size // patch_size
    # 2. Return per_side * per_side
    per_side = image_size // patch_size
    return per_side * per_side


def pixel_shuffle_shape(n_patches, dim, scale):
    """Exercise 2. The shape (tokens, numbers per token) after the projector's pixel shuffle.

    In plain words: the patches sit in a square grid. Pixel shuffle takes each scale-by-scale
    block of neighbouring patches and joins them into one token: there are scale² times fewer
    tokens, each scale² times longer. Raise ValueError if the patches aren't a square grid whose
    side divides by scale. See lesson section 3.
    """
    # 1. side = math.isqrt(n_patches)
    # 2. If side * side != n_patches or side % scale != 0: raise ValueError("...")
    # 3. Return (n_patches // scale**2, dim * scale**2)
    side = math.isqrt(n_patches)
    if side * side != n_patches or side % scale != 0:
        raise ValueError(f"{n_patches} patches aren't a square grid whose side divides by {scale}")
    return (n_patches // scale**2, dim * scale**2)


def image_tokens(width, height, longest_edge, tile, tokens_per_tile, split):
    """Exercise 3. How many image tokens SmolVLM spends on a picture.

    In plain words: without splitting, the picture is shrunk to one tile: tokens_per_tile
    tokens. With splitting, it's first resized so its longest side is longest_edge (keeping its
    shape), then cut into tile-by-tile squares (a part-filled square still counts), plus one
    shrunk copy of the whole picture. Each square costs tokens_per_tile. See lesson section 5.
    """
    # 1. If not split: return tokens_per_tile
    # 2. s = longest_edge / max(width, height)
    # 3. w, h = round(width * s), round(height * s)
    # 4. squares = math.ceil(w / tile) * math.ceil(h / tile)
    # 5. Return (squares + 1) * tokens_per_tile
    if not split:
        return tokens_per_tile
    s = longest_edge / max(width, height)
    w, h = round(width * s), round(height * s)
    squares = math.ceil(w / tile) * math.ceil(h / tile)
    return (squares + 1) * tokens_per_tile


def vlm_messages(instruction):
    """Exercise 4. The chat for one picture and an instruction, as the processor takes it.

    In plain words: one user message whose content is a list: first {"type": "image"} (where the
    picture goes), then {"type": "text", "text": instruction}. The processor's chat template
    turns the image entry into the image tokens. See lesson section 4.
    """
    # 1. content = [{"type": "image"}, {"type": "text", "text": instruction}]
    # 2. Return [{"role": "user", "content": content}]
    content = [{"type": "image"}, {"type": "text", "text": instruction}]
    return [{"role": "user", "content": content}]


def answer_labels(input_ids, prompt_len):
    """Exercise 5. The labels for training: -100 for the prompt, the ids for the answer.

    In plain words: the prompt (the image tokens and the instruction) is the first prompt_len
    tokens; the model should only learn to write what comes after. -100 tells the loss to skip a
    token, as in M5 and M10. See lesson section 7.
    """
    # 1. Return [-100 if i < prompt_len else t for i, t in enumerate(input_ids)]
    return [-100 if i < prompt_len else t for i, t in enumerate(input_ids)]


def lora_target_regex(parts):
    """Exercise 6. The regular expression that picks the layers LoRA trains.

    In plain words: peft matches each layer's full name against this pattern. "text" means the
    language model's attention layers (q_proj, k_proj, v_proj, o_proj under text_model);
    "connector" means the projector (connector.modality_projection.proj). The vision encoder
    has q_proj layers too, so the text pattern must say text_model. Anything else in parts, or
    no parts, is a ValueError: we never train the vision encoder here. See lesson section 7.
    """
    # 1. patterns = {"text": r".*text_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
    #                "connector": r".*connector\.modality_projection\.proj"}
    # 2. If not parts, or any part isn't in patterns: raise ValueError("...")
    # 3. Return "|".join(patterns[p] for p in parts)
    patterns = {
        "text": r".*text_model\.layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|o_proj)",
        "connector": r".*connector\.modality_projection\.proj",
    }
    if not parts or any(p not in patterns for p in parts):
        raise ValueError(f"parts should be some of {sorted(patterns)}, not {parts!r}")
    return "|".join(patterns[p] for p in parts)
