"""A quick LoRA run for the M9 lesson, to measure what different data does. Not an exercise.

It's M7's mlx-lm run made small: Qwen2.5-0.5B-Instruct (M5's model), rank-8 adapters on q, k, v
and o in every block, batch 8, learning rate 2e-4 with M5's warm-up and cosine, gradients clipped
at 1.0. The loss is on the answer tokens only, as in M5 to M8. Seconds per run.
"""

from __future__ import annotations

import math

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM = "Rewrite the user's text in plain English. Reply with the rewrite only."
MAX_LEN = 160
_loaded: dict = {}


def _tokenizer():
    from mlx_lm import load

    if "tok" not in _loaded:
        _loaded["tok"] = load(MODEL)[1]
    return _loaded["tok"]


def _example(tok, pair):
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": pair["jargon"]}]
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True)
    answer = tok.encode(pair["plain"], add_special_tokens=False) + [
        tok.convert_tokens_to_ids("<|im_end|>")
    ]
    ids = (prompt + answer)[:MAX_LEN]
    labels = ([-100] * len(prompt) + answer)[:MAX_LEN]
    return ids, labels


def _batches(pairs, batch, seed, epochs, shuffle=True):
    import random

    import mlx.core as mx

    tok = _tokenizer()
    pad = tok.pad_token_id
    examples = [_example(tok, p) for p in pairs]
    rng = random.Random(seed)
    out = []
    for _ in range(epochs):
        order = list(range(len(examples)))
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order), batch):
            rows = [examples[j] for j in order[i : i + batch]]
            width = 32 * math.ceil(max(len(r[0]) for r in rows) / 32)
            ids = [r[0] + [pad] * (width - len(r[0])) for r in rows]
            labels = [r[1] + [-100] * (width - len(r[1])) for r in rows]
            out.append((mx.array(ids), mx.array(labels)))
    return out


def _loss(model, ids, labels):
    import mlx.core as mx
    import mlx.nn as nn

    logits = model(ids[:, :-1]).astype(mx.float32)
    targets = labels[:, 1:]
    mask = targets != -100
    ce = nn.losses.cross_entropy(logits, mx.where(mask, targets, 0)) * mask
    return ce.sum() / mask.sum(), mask.sum()


def _per_sequence_loss(model, pairs):
    """The average loss per example, the way M5's held-out loss averages it."""
    total = 0.0
    for ids, labels in _batches(pairs, 8, 0, 1, shuffle=False):
        total += _loss(model, ids, labels)[0].item() * ids.shape[0]
    return total / len(pairs)


def untuned_loss(pairs):
    """The loss of the model before any training, on one set of pairs."""
    import gc

    import mlx.core as mx
    from mlx_lm import load

    model, _ = load(MODEL)
    loss = round(_per_sequence_loss(model, pairs), 3)
    del model
    gc.collect()
    mx.clear_cache()
    return loss


def quick_lora(train_pairs, score_on, epochs=2, steps=None, seed=0):
    """Train fresh adapters on train_pairs, then return the loss on each set in score_on.

    score_on is a dict like {"val": val_pairs, "test": test_pairs}. steps, if given, stops
    after that many steps; otherwise it trains for `epochs` passes over train_pairs.
    """
    import gc

    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx_lm import load
    from mlx_lm.tuner import trainer
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model, _ = load(MODEL)
    model.freeze()
    mx.random.seed(seed)
    keys = [f"self_attn.{k}" for k in ("q_proj", "k_proj", "v_proj", "o_proj")]
    linear_to_lora_layers(
        model, len(model.layers), {"rank": 8, "scale": 2.0, "dropout": 0.0, "keys": keys}
    )
    batches = _batches(train_pairs, 8, seed, epochs)
    if steps:
        batches = batches[:steps]
    warmup = max(1, len(batches) // 10)
    lr = 2e-4
    schedule = optim.join_schedules(
        [
            optim.linear_schedule(lr / warmup, lr * (1 + 1 / warmup), warmup),
            optim.cosine_decay(lr, max(1, len(batches) - warmup), 0.1 * lr),
        ],
        [warmup],
    )

    class ClippedAdamW(optim.AdamW):
        def apply_gradients(self, gradients, parameters):
            gradients, _ = optim.clip_grad_norm(gradients, 1.0)
            return super().apply_gradients(gradients, parameters)

    def same_batches(**_):
        yield from batches

    class Quiet(trainer.TrainingCallback):
        pass

    import io
    import tempfile
    from contextlib import redirect_stdout

    with (
        tempfile.TemporaryDirectory() as tmp,
        redirect_stdout(io.StringIO()),
    ):  # mlx-lm prints a line every few steps; we don't need them
        trainer.train(
            model,
            ClippedAdamW(learning_rate=schedule, weight_decay=0.0, bias_correction=True),
            train_dataset=batches,
            args=trainer.TrainingArgs(
                batch_size=8,
                iters=len(batches),
                steps_per_report=10**9,
                steps_per_eval=10**9,
                steps_per_save=10**9,
                max_seq_length=10**6,
                adapter_file=f"{tmp}/adapters.safetensors",
            ),
            loss=_loss,
            iterate_batches=same_batches,
            training_callback=Quiet(),
        )
    scores = {name: round(_per_sequence_loss(model, pairs), 3) for name, pairs in score_on.items()}
    scores["steps"] = len(batches)
    del model
    gc.collect()
    mx.clear_cache()
    return scores
