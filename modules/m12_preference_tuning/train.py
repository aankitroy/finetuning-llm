"""Teach your M10 model which of its own rewrites is better, with DPO. About 5 minutes.

    uv run python modules/m12_preference_tuning/train.py              # after M9, M10 (and M8, M11)
    uv run python modules/m12_preference_tuning/train.py --beta 0.1   # stretch: watch it go wrong
    uv run python modules/m12_preference_tuning/train.py --orpo       # optional: ORPO from base
    uv run python modules/m12_preference_tuning/train.py --tiny       # a tiny random model, seconds

1. Your M10 model (the base 1.5B with your M10 adapter, fused) writes 4 rewrites for each of
   700 prompts from your M9 train split, and for 150 held-out prompts.
2. Your score_reply scores every rewrite and your make_pairs keeps the best and the worst of each
   prompt: outputs/m12/pairs.jsonl (and val_pairs.jsonl, never trained on).
3. A new LoRA adapter goes on the M10 model. Before training, the model is its own reference:
   your sequence_logprob measures every reply once, and those numbers are kept.
4. Training: your dpo_loss, 4 pairs a step. Your preference_accuracy, before and after, on the
   held-out pairs. The adapter is saved, loaded back, and checked.
Each heavy step runs in its own process, so its memory is freed before the next one.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M5_DIR = ROOT / "modules" / "m05_full_finetune"
M7_DIR = ROOT / "modules" / "m07_lora_tools"
M10_DIR = ROOT / "modules" / "m10_sft"
M11_DIR = ROOT / "modules" / "m11_evaluation"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODULE_DIR))
sys.path.insert(0, str(M10_DIR))

import dpo_model  # noqa: E402
import reply_format  # noqa: E402
from reply_format import SYSTEM  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

K = 4  # rewrites sampled per prompt
TEMP = 0.7  # sampling temperature: enough variety, still mostly in the format
MIN_GAP = 5  # the best must beat the worst by this much, or the prompt teaches nothing
HELD_OUT = 100  # train prompts kept out of training, for the held-out pairs (with M9's val)
BETA = 0.5  # how far from the M10 model DPO may move: 0.1 hurt here (see the README)
LR = 5e-6
STEPS = 150
PAIRS_PER_STEP = 4
MAX_NEW = 96  # as M10
CACHE_LIMIT_GB = 2
SEED = 0


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


class MissingStep(Exception):
    """An earlier step hasn't been run."""


class StageFailed(Exception):
    """A step, in its own process, stopped. Its own message is already printed."""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_m07_train():
    return _load(M7_DIR / "train.py", "m07_train")


def load_m10_train():
    return _load(M10_DIR / "train.py", "m10_train")


def load_m11_report():
    return _load(M11_DIR / "report.py", "m11_report")


def outputs_dir() -> Path:
    return dpo_model.outputs_root() / "m12"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return _sha256(folder / "exercises.py")


# --- earlier steps ---


def m09_dir() -> Path:
    return dpo_model.outputs_root() / "m09"


def check_prerequisites(tiny: bool) -> None:
    """Stop with a plain message, before any model loads, if an earlier step is missing."""
    m9 = m09_dir()
    if not all((m9 / f"{s}.jsonl").exists() for s in ("train", "val", "test")):
        raise MissingStep(
            "M12 uses the prompts of your M9 dataset. Run M9's build.py first:\n"
            "  uv run python modules/m09_data/build.py"
        )
    if not (dpo_model.m10_adapter_dir() / "adapters.safetensors").exists():
        flag = " --tiny" if tiny else ""
        raise MissingStep(
            "M12 starts from your M10 model. Run M10's train.py first:\n"
            f"  uv run python modules/m10_sft/train.py{flag}"
        )


def m09_splits() -> dict[str, list[dict]]:
    """M9's splits as jargon/plain pairs."""
    splits = {}
    for s in ("train", "val", "test"):
        rows = []
        for line in (m09_dir() / f"{s}.jsonl").read_text().splitlines():
            msgs = json.loads(line)["messages"]
            rows.append({"jargon": msgs[-2]["content"], "plain": msgs[-1]["content"]})
        splits[s] = rows
    return splits


def prompt_sets(splits: dict) -> dict[str, list[dict]]:
    """700 prompts to build pairs from; 150 held out (100 from train, M9's 50 val); 50 test."""
    order = list(range(len(splits["train"])))
    random.Random(SEED).shuffle(order)
    held = [splits["train"][i] for i in order[:HELD_OUT]]
    rest = [splits["train"][i] for i in order[HELD_OUT:]]
    return {"pairs": rest, "val": held + splits["val"], "test": splits["test"]}


def buzzwords() -> list[str]:
    return [w for w in (M5_DIR / "data" / "buzzwords.txt").read_text().splitlines() if w.strip()]


def preflight(ex, ex7, ex10) -> None:
    """Call every exercise once on something tiny, so an unwritten one stops us before loading."""
    import mlx.core as mx

    lp = ex.sequence_logprob(mx.zeros((1, 2, 3)), mx.array([[0, 1]]), mx.array([[1, 1]]))
    if not hasattr(lp, "shape") or tuple(lp.shape) != (1,):
        raise ExerciseError(f"sequence_logprob should give one number per row (exercise 1): {lp}")
    s = ex.score_reply({"text": "x", "stopped": True}, "x", "x", [])
    if not isinstance(s, int | float):
        raise ExerciseError(f"score_reply should return a number, not {s!r} (exercise 2)")
    pairs = ex.make_pairs({"p": ["a", "b"]}, {"p": [10, 0]}, 5)
    if not isinstance(pairs, list) or len(pairs) != 1 or pairs[0].get("chosen") != "a":
        raise ExerciseError(
            f"make_pairs({{'p': ['a', 'b']}}, scores 10 and 0) should give one pair with chosen "
            f"'a', not {pairs!r:.80} (exercise 3). Is `return pairs` after the loop?"
        )
    out = ex.dpo_loss(*[mx.array([-1.0])] * 4, 0.5)
    if not isinstance(out, tuple) or len(out) != 3:
        raise ExerciseError("dpo_loss should return (loss, chosen_reward, rejected_reward) (ex. 4)")
    ex.preference_accuracy([-1], [-2], [1], [1])
    ex.orpo_loss(*[mx.array([-1.0])] * 2, *[mx.array([1.0])] * 2, 0.1)
    ex10.assistant_mask([5, 2, 3, 6, 1], [2, 3], 1)
    load_m07_train().preflight(ex7)


# --- saved work, reused while nothing it depends on changes ---


def _fingerprint(folder: Path) -> dict:
    return {
        f.name: _sha256(f)
        for f in sorted(folder.iterdir())
        if f.is_file() and f.suffix in (".json", ".safetensors")
    }


def cache_key(kind: str, tiny: bool) -> str:
    """Changes with anything the saved work depends on: M10's adapter, M9's data, your M7
    loader, the settings."""
    m9 = m09_dir() / "train.jsonl"
    blob = [
        kind,
        _fingerprint(dpo_model.m10_adapter_dir()),
        _sha256(m9) if m9.exists() else None,
        _sha256(M7_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
                / "exercises.py"),
        [K, TEMP, MAX_NEW, HELD_OUT, SEED, SYSTEM],
        tiny,
    ]  # fmt: skip
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


def save_cached(kind: str, key: str, data) -> None:
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{kind}.json").write_text(json.dumps({"key": key, "data": data}))


def load_cached(kind: str, key: str):
    f = outputs_dir() / f"{kind}.json"
    if not f.exists():
        return None
    saved = json.loads(f.read_text())
    return saved["data"] if saved.get("key") == key else None


# --- pairs as token ids ---


def encode_pairs(ex10, text, pairs) -> list:
    """Each pair as ((chosen ids, labels), (rejected ids, labels)), with your M10 assistant_mask.

    A pair whose two replies are the same tokens is dropped: it can't teach a preference.
    """
    out = []
    for p in pairs:
        sides = []
        for reply in (p["chosen"], p["rejected"]):
            msgs = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": p["prompt"]},
                {"role": "assistant", "content": reply.strip()},
            ]
            ids = text.chat_ids(msgs)
            sides.append((ids, ex10.assistant_mask(ids, text.start_ids, text.end_id)))
        if sides[0][0] != sides[1][0]:
            out.append(tuple(sides))
    return out


def batch_rows(encoded, pad_id: int = 0):
    """Chosen and rejected rows, alternating, padded: inputs, next-token targets and a mask."""
    import mlx.core as mx

    rows = [side for pair in encoded for side in pair]
    width = max(len(ids) for ids, _ in rows)
    ids = mx.array([r[0] + [pad_id] * (width - len(r[0])) for r in rows])
    labels = mx.array([r[1] + [-100] * (width - len(r[1])) for r in rows])
    targets = labels[:, 1:]
    mask = targets != -100
    return ids[:, :-1], mx.where(mask, targets, 0), mask


def _row_logps(ex, model, encoded):
    import mlx.core as mx

    ids, targets, mask = batch_rows(encoded)
    logits = model(ids).astype(mx.float32)
    return ex.sequence_logprob(logits, targets, mask), mask.sum(axis=-1)


def pair_logps(ex, model, encoded, batch: int = 8) -> list[tuple[float, float, int, int]]:
    """(chosen log-prob, rejected log-prob, chosen tokens, rejected tokens) for every pair."""
    import mlx.core as mx

    out = []
    for i in range(0, len(encoded), batch):
        lp, n = _row_logps(ex, model, encoded[i : i + batch])
        mx.eval(lp, n)
        lp, n = lp.tolist(), n.tolist()
        out += [(lp[k], lp[k + 1], n[k], n[k + 1]) for k in range(0, len(lp), 2)]
    return out


def dpo_batch_loss(ex, model, encoded, ref, beta):
    """Your dpo_loss on a batch of pairs, against the reference log-probs measured before."""
    import mlx.core as mx

    lp, _ = _row_logps(ex, model, encoded)
    ref_c = mx.array([r[0] for r in ref])
    ref_r = mx.array([r[1] for r in ref])
    loss, _, _ = ex.dpo_loss(lp[0::2], lp[1::2], ref_c, ref_r, beta)
    return loss


def build_pairs(ex, samples: dict, scores: dict, tiny: bool) -> list[dict]:
    """Your make_pairs. A tiny random model never writes the format (every reply is unusable),
    so --tiny breaks the ties by length, just to have something to train on."""
    if tiny:
        scores = {p: [s + len(t) for s, t in zip(scores[p], samples[p], strict=True)]
                  for p in samples}  # fmt: skip
    return ex.make_pairs(samples, scores, 1 if tiny else MIN_GAP)


def val_stats(ex, now, ref, beta) -> dict:
    """Preference accuracy (yours, per token) and the implicit rewards, on held-out pairs."""
    acc = ex.preference_accuracy(
        [c for c, _, _, _ in now], [r for _, r, _, _ in now],
        [n for _, _, n, _ in now], [n for _, _, _, n in now],
    )  # fmt: skip
    margins = [
        beta * ((c - rc) - (r - rr)) for (c, r, _, _), (rc, rr, _, _) in zip(now, ref, strict=True)
    ]
    return {
        "preference_accuracy": round(acc, 4),
        "reward_accuracy": round(sum(m > 0 for m in margins) / len(margins), 4),
        "reward_margin": round(sum(margins) / len(margins), 4),
        "dpo_loss": round(sum(math.log1p(math.exp(-m)) for m in margins) / len(margins), 4),
    }


def fit(ex, model, train_enc, ref_train, beta, steps, per_step):
    """The DPO training loop, with your dpo_loss. Returns (losses, tokens seen).

    A function of its own so that the gradient function and the optimizer, which both hold the
    model, are gone when it returns: the reload check then has one model in memory, not two.
    """
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim

    order = list(range(len(train_enc)))
    random.Random(SEED).shuffle(order)
    optimizer = optim.AdamW(learning_rate=LR, weight_decay=0.0)

    def loss_fn(model, idx):
        return dpo_batch_loss(ex, model, [train_enc[i] for i in idx],
                              [ref_train[i] for i in idx], beta)  # fmt: skip

    step = nn.value_and_grad(model, loss_fn)
    losses, tokens = [], 0
    for s in range(steps):
        idx = [order[(s * per_step + j) % len(order)] for j in range(per_step)]
        loss, grads = step(model, idx)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        losses.append(loss.item())
        tokens += sum(len(train_enc[i][0][0]) + len(train_enc[i][1][0]) for i in idx)
        if s % 25 == 0 or s == steps - 1:
            recent = losses[-25:]
            print(f"  step {s + 1:>3}  loss {sum(recent) / len(recent):.4f}", flush=True)
    return losses, tokens


# --- step 1: sample (its own process) ---


def sample_stage(tiny: bool) -> None:
    import mlx.core as mx
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    m7, m10 = load_m07_train(), load_m10_train()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    request = json.loads((outputs_dir() / "samples.request.json").read_text())
    start = time.perf_counter()
    print("Loading your M10 model (the base 1.5B with your M10 adapter, fused)...", flush=True)
    model, tok = dpo_model.load_sft_model(tiny)
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    mx.random.seed(SEED)
    out = {}
    for name in ("pairs", "val"):
        items = request[name]
        print(f"Writing {request['k']} rewrites for each of {len(items)} prompts ({name})...",
              flush=True)  # fmt: skip
        gen = BatchGenerator(
            model, stop_tokens=[[text.end_id]], sampler=make_sampler(temp=request["temp"]),
            completion_batch_size=64,
        )  # fmt: skip
        prompts = [
            text.prompt_ids([{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": p["jargon"]}])
            for p in items for _ in range(request["k"])
        ]  # fmt: skip
        uids = gen.insert(prompts, [request["max_new"]] * len(prompts))
        tokens, finish = {u: [] for u in uids}, {}
        while responses := gen.next_generated():
            for r in responses:
                if r.finish_reason != "stop":
                    tokens[r.uid].append(r.token)
                if r.finish_reason is not None:
                    finish[r.uid] = r.finish_reason
        replies = [{"text": text.decode(tokens[u]), "stopped": finish.get(u) == "stop"}
                   for u in uids]  # fmt: skip
        k = request["k"]
        out[name] = [replies[i * k : (i + 1) * k] for i in range(len(items))]
    out["peak_gb"] = round(m7.process_peak_gb(), 2)
    out["seconds"] = round(time.perf_counter() - start, 1)
    save_cached("samples", request["key"], out)


# --- steps 3 and 4: reference, train, save, reload (its own process) ---


def train_stage(tiny: bool, beta: float) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    m7, m10 = load_m07_train(), load_m10_train()
    ex, ex10 = load_exercise(MODULE_DIR), load_exercise(M10_DIR)
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    out = outputs_dir()
    train_pairs = [json.loads(line) for line in (out / "pairs.jsonl").read_text().splitlines()]
    val_pairs = [json.loads(line) for line in (out / "val_pairs.jsonl").read_text().splitlines()]

    print("Loading your M10 model, fused, with a fresh adapter on top...", flush=True)
    model, tok = dpo_model.load_sft_model(tiny)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    config = dpo_model.add_dpo_adapter(model)
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    train_enc = encode_pairs(ex10, text, train_pairs)
    val_enc = encode_pairs(ex10, text, val_pairs)
    if not train_enc or not val_enc:
        raise ExerciseError(
            f"No pairs to train on ({len(train_enc)} train, {len(val_enc)} held out). Check "
            "score_reply and make_pairs (exercises 2 and 3): do different rewrites get different "
            "scores?"
        )

    print(f"Measuring all {len(train_enc) + len(val_enc)} pairs with the starting model "
          "(the reference)...", flush=True)  # fmt: skip
    ref_train = pair_logps(ex, model, train_enc)
    ref_val = pair_logps(ex, model, val_enc)
    before = val_stats(ex, ref_val, ref_val, beta)
    first = dpo_batch_loss(ex, model, train_enc[:PAIRS_PER_STEP], ref_train[:PAIRS_PER_STEP], beta)
    first = float(first)

    steps, per_step = (4, 2) if tiny else (STEPS, PAIRS_PER_STEP)
    print(f"\nTraining {trainable:,} adapter numbers on {len(train_enc)} pairs, "
          f"{steps} steps of {per_step} pairs, beta {beta}", flush=True)  # fmt: skip
    start = time.perf_counter()
    losses, tokens = fit(ex, model, train_enc, ref_train, beta, steps, per_step)
    seconds = time.perf_counter() - start

    model.eval()
    now_val = pair_logps(ex, model, val_enc)
    after = val_stats(ex, now_val, ref_val, beta)
    adapter = out / "adapter"
    dpo_model.save_dpo_adapter(model, config, adapter)
    peak = m7.process_peak_gb()
    del model
    mx.clear_cache()

    print("Loading the saved adapter back and checking it...", flush=True)
    loaded, _ = dpo_model.load_dpo_model(adapter, tiny)
    again = pair_logps(ex, loaded, val_enc)
    diff = max(abs(a[i] - b[i]) for a, b in zip(now_val, again, strict=True) for i in (0, 1))

    (out / "train.json").write_text(json.dumps({
        "beta": beta, "lr": LR, "steps": steps, "pairs_per_step": per_step,
        "train_pairs": len(train_enc), "val_pairs": len(val_enc),
        "first_loss": round(first, 6), "losses": [round(x, 4) for x in losses],
        "before": before, "after": after,
        "trainable": int(trainable), "params": int(params),
        "trainable_pct": round(100 * trainable / params, 3),
        "tokens_per_sec": round(tokens / seconds, 1), "seconds": round(seconds, 1),
        "peak_gb": round(max(peak, m7.process_peak_gb()), 2),
        "reload_max_diff": round(diff, 6), "reload_ok": diff <= 1e-3,
    }, indent=2) + "\n")  # fmt: skip


# --- step 5: SFT vs DPO on 200 prompts, the M11 way ---


def judge_path(tiny: bool) -> Path:
    return dpo_model.outputs_root() / "m08" / ("tiny-4bit" if tiny else "qwen7b-4bit")


def check_judge(tiny: bool) -> None:
    if not (judge_path(tiny) / "config.json").exists():
        flag = " --tiny" if tiny else ""
        raise MissingStep(
            "M12's judge is your untuned 4-bit 7B from M8. Run M8's prepare.py first:\n"
            f"  uv run python modules/m08_qlora/prepare.py{flag}"
        )


def preflight_m11(ex11) -> None:
    """The comparison uses your M11 exercises: call each once before anything loads."""
    ex11.judge_prompt("We leverage it.", "We use it.", "We leverage it.")
    ex11.parse_verdict("1")
    ex11.combine_orders("1", "2")
    ex11.bootstrap_ci([1.0, 0.0], n=10)
    ex11.paired_difference([1.0, 0.0], [0.0, 0.0], n=10)
    ex11.mmlu_prompt({"question": "q", "choices": ["a", "b", "c", "d"], "answer": "A"})
    ex11.pick_letter({"A": 0.0, "B": -1.0, "C": -1.0, "D": -1.0})


def rewrite_of(text: str) -> str:
    """The Plain line if the reply is in the format, else the whole reply (as M11 does)."""
    plain = reply_format.parse_plain(text)
    return plain if plain is not None else text


def judge_prompts(ex11, sources, dpo, sft) -> dict:
    """Your M11 judge_prompt, both orders: in "ab" the DPO rewrite is Rewrite 1."""
    return {
        "ab": [ex11.judge_prompt(s, d, f) for s, d, f in zip(sources, dpo, sft, strict=True)],
        "ba": [ex11.judge_prompt(s, f, d) for s, d, f in zip(sources, dpo, sft, strict=True)],
    }


def score_model(ex, ex11, gens: dict, prompts: list[dict], mmlu: list[dict], buzz) -> dict:
    """Every metric, per prompt, and its mean with your M11 bootstrap interval."""
    m11 = load_m11_report()
    per = {k: [] for k in ("chrf", "buzzword_free", "removed_exact", "format_rate", "stop_rate",
                           "length", "code_score")}  # fmt: skip
    for r, p in zip(gens["replies"], prompts, strict=True):
        parsed = ex.parse_reply(r["text"])
        good = parsed is not None and r["stopped"]
        rewrite = rewrite_of(r["text"])
        found = set(ex.found_buzzwords(p["jargon"], buzz))
        per["chrf"].append(float(ex.chrf(rewrite, p["plain"])))
        per["buzzword_free"].append(float(not ex.found_buzzwords(rewrite, buzz)))
        per["removed_exact"].append(float(good and set(parsed["removed"]) == found))
        per["format_rate"].append(float(good))
        per["stop_rate"].append(float(r["stopped"]))
        per["length"].append(float(len(ex.words(rewrite))))
        per["code_score"].append(float(ex.score_reply(r, p["plain"], p["jargon"], buzz)))
    if mmlu:
        per["mmlu"] = [float(g == q["answer"]) for g, q in zip(gens["mmlu"], mmlu, strict=True)]
    return {"metrics": {k: m11.interval(ex11, v) for k, v in per.items()}, "per_prompt": per}


def win_rate(ex11, a: list[float], b: list[float]) -> dict:
    """How often a beats b, among the prompts where one of them is better (ties left out)."""
    decided = [1.0 if x > y else 0.0 for x, y in zip(a, b, strict=True) if x != y]
    wins = int(sum(decided))
    out = {"wins": wins, "ties": len(a) - len(decided), "losses": len(decided) - wins}
    if not decided:
        return {**out, "value": 0.5, "low": 0.5, "high": 0.5}
    low, high = ex11.bootstrap_ci(decided)
    return {**out, "value": round(wins / len(decided), 4), "low": round(float(low), 4),
            "high": round(float(high), 4)}  # fmt: skip


PASS_REWARD_ACCURACY = 0.60  # a coin flip is 0.5; the reference run gave 0.70
# Must not get worse beyond noise: what DPO wasn't trained on, and the score it was trained on.
NO_COST = ["format_rate", "stop_rate", "mmlu", "code_score"]


def pass_conditions(after: dict, diffs: dict) -> dict:
    """Learned the preferences, and paid nothing visible for it."""
    learned = after["reward_accuracy"] >= PASS_REWARD_ACCURACY and after["dpo_loss"] < math.log(2)
    worse = [k for k in NO_COST if diffs[k]["high"] < 0]  # the whole interval below 0
    return {"learned": learned, "worse": worse, "passed": learned and not worse}


def generations_file(which: str) -> Path:
    return outputs_dir() / "generations" / f"{which}.json"


def generate_stage(which: str, tiny: bool) -> None:
    """Load the SFT or the DPO model, reply to every prompt (greedy), score MMLU, save."""
    import mlx.core as mx

    m7, m10, m11 = load_m07_train(), load_m10_train(), load_m11_report()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    request = json.loads(generations_file(which).with_suffix(".request.json").read_text())
    start = time.perf_counter()
    print(f"{which}: loading...", flush=True)
    if which == "dpo":
        model, tok = dpo_model.load_dpo_model(outputs_dir() / "adapter", tiny)
    else:
        model, tok = dpo_model.load_sft_model(tiny)
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    print(f"{which}: {len(request['prompts'])} rewrites, {len(request['mmlu'])} MMLU questions",
          flush=True)  # fmt: skip
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": j}]
            for j in request["prompts"]]  # fmt: skip
    replies = m10.generate(model, text, [text.prompt_ids(m) for m in msgs], request["max_new"])
    letters = m11.letter_ids(tok, tiny)
    logprobs = []
    for prompt in request["mmlu"]:
        logits = model(mx.array([m11.mmlu_ids(tok, prompt, tiny)]))[0, -1].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        logprobs.append({L: round(logp[i].item(), 4)
                         for L, i in zip(m11.LETTERS, letters, strict=True)})  # fmt: skip
    generations_file(which).write_text(json.dumps({
        "key": request["key"], "replies": replies, "mmlu_logprobs": logprobs,
        "peak_gb": round(m7.process_peak_gb(), 2),
        "seconds": round(time.perf_counter() - start, 1),
    }) + "\n")  # fmt: skip


def judge_stage(tiny: bool) -> None:
    """Load the judge once and answer every judge prompt, in both orders."""
    import mlx.core as mx
    from mlx_lm import load

    m7, m10, m11 = load_m07_train(), load_m10_train(), load_m11_report()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    request = json.loads((outputs_dir() / "judge.request.json").read_text())
    start = time.perf_counter()
    print(f"judge: loading {judge_path(tiny)}...", flush=True)
    model, tok = load(str(judge_path(tiny)))
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    out = {"key": request["key"]}
    for order in ("ab", "ba"):
        print(f"judge: {len(request[order])} prompts, order {order}", flush=True)
        msgs = [[{"role": "user", "content": p}] for p in request[order]]
        replies = m10.generate(model, text, [text.prompt_ids(m) for m in msgs], m11.JUDGE_MAX_NEW)
        out[order] = [r["text"].strip() for r in replies]
    out["peak_gb"] = round(m7.process_peak_gb(), 2)
    out["seconds"] = round(time.perf_counter() - start, 1)
    (outputs_dir() / "judge.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


def _cached_file(path: Path, key: str):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if data.get("key") == key else None


def compare(args, ex, sets: dict, train: dict) -> dict:
    ex11 = load_exercise(M11_DIR)
    m11 = load_m11_report()
    buzz = buzzwords()
    prompts = sets["test"] + sets["val"]
    mmlu = [json.loads(x) for x in (M11_DIR / "data" / "mmlu.jsonl").read_text().splitlines()]
    mmlu = mmlu[:6] if args.tiny else mmlu
    mmlu_prompts = [ex11.mmlu_prompt(q) for q in mmlu]
    (outputs_dir() / "generations").mkdir(parents=True, exist_ok=True)

    gens = {}
    for which in ("sft", "dpo"):
        adapter = outputs_dir() / "adapter" / "adapters.safetensors"
        key = _key(cache_key(which, args.tiny), [p["jargon"] for p in prompts], mmlu_prompts,
                   _sha256(adapter) if which == "dpo" else None)  # fmt: skip
        g = _cached_file(generations_file(which), key)
        if g is None:
            request = {"key": key, "prompts": [p["jargon"] for p in prompts],
                       "mmlu": mmlu_prompts, "max_new": 8 if args.tiny else MAX_NEW}  # fmt: skip
            generations_file(which).with_suffix(".request.json").write_text(json.dumps(request))
            run_child(f"generate-{which}", args)
            g = _cached_file(generations_file(which), key)
        else:
            print(f"{which}: reusing the replies saved last time.", flush=True)
        g["mmlu"] = [ex11.pick_letter(lp) for lp in g["mmlu_logprobs"]]
        gens[which] = g

    scores = {w: score_model(ex, ex11, gens[w], prompts, mmlu, buzz) for w in gens}
    per_d, per_s = scores["dpo"]["per_prompt"], scores["sft"]["per_prompt"]
    diffs = {}
    for k in per_d:
        d = ex11.paired_difference(per_d[k], per_s[k])
        diffs[k] = {"diff": round(float(d["diff"]), 4), "low": round(float(d["low"]), 4),
                    "high": round(float(d["high"]), 4),
                    "excludes_zero": bool(d["excludes_zero"])}  # fmt: skip
    code_win = win_rate(ex11, per_d["code_score"], per_s["code_score"])

    rewrites = {w: [rewrite_of(r["text"]) for r in gens[w]["replies"]] for w in gens}
    jobs = judge_prompts(ex11, [p["jargon"] for p in prompts], rewrites["dpo"], rewrites["sft"])
    key = _key(m11.folder_fingerprint(judge_path(args.tiny)), jobs, m11.JUDGE_MAX_NEW)
    judged = _cached_file(outputs_dir() / "judge.json", key)
    if judged is None:
        (outputs_dir() / "judge.request.json").write_text(json.dumps({"key": key, **jobs}))
        run_child("judge", args)
        judged = _cached_file(outputs_dir() / "judge.json", key)
    else:
        print("judge: reusing the verdicts saved last time.", flush=True)
    vab = [ex11.parse_verdict(t) for t in judged["ab"]]
    vba = [ex11.parse_verdict(t) for t in judged["ba"]]
    judge = m11.judge_summary(ex11, vab, vba)
    points = [{"a": 1.0, "tie": 0.0, "b": -1.0}[ex11.combine_orders(a, b)]
              for a, b in zip(vab, vba, strict=True)]  # fmt: skip
    judge["win_rate"] = win_rate(ex11, points, [0.0] * len(points))

    return {
        "n_prompts": len(prompts),
        "models": {w: scores[w]["metrics"] for w in scores},
        "diffs": diffs,
        "code_win_rate": code_win,
        "judge": judge,
        "pass": pass_conditions(train["after"], diffs),
        "mmlu_n": len(mmlu),
        "peaks": {w: gens[w]["peak_gb"] for w in gens} | {"judge": judged["peak_gb"]},
        "examples": [
            {"jargon": p["jargon"], "reference": p["plain"], "sft": s["text"], "dpo": d["text"]}
            for p, s, d in zip(
                prompts[:10], gens["sft"]["replies"][:10], gens["dpo"]["replies"][:10], strict=True
            )
        ],  # fmt: skip
    }


# --- optional: ORPO from the base model, on the same pairs (its own process) ---

ORPO_LAMBDA = 0.1  # the weight of the preference part (trl's default)
ORPO_LR = 1e-4  # higher than DPO's: ORPO also has to teach the base model the format


def check_orpo_ready(tiny: bool) -> None:
    flag = " --tiny" if tiny else ""
    if not (outputs_dir() / "pairs.jsonl").exists() or not (outputs_dir() / "run.json").exists():
        raise MissingStep(
            "ORPO trains on the same pairs as DPO. Run train.py first (without --orpo):\n"
            f"  uv run python modules/m12_preference_tuning/train.py{flag}"
        )
    if json.loads((outputs_dir() / "run.json").read_text()).get("tiny") != tiny:
        last = "a --tiny run" if not tiny else "a full-size run"
        raise MissingStep(
            f"Your last train.py run was {last}, so its pairs don't fit this one. Run it again "
            f"the same way first:\n  uv run python modules/m12_preference_tuning/train.py{flag}"
        )


def orpo_batch_loss(ex, model, encoded, lam):
    """Your orpo_loss on a batch of pairs: no reference model needed."""
    import mlx.core as mx

    lp, n = _row_logps(ex, model, encoded)
    n = n.astype(mx.float32)
    return ex.orpo_loss(lp[0::2], lp[1::2], n[0::2], n[1::2], lam)


def orpo_stage(tiny: bool) -> None:
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx_lm import load

    m7, m10 = load_m07_train(), load_m10_train()
    ex, ex10 = load_exercise(MODULE_DIR), load_exercise(M10_DIR)
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    folder = outputs_dir() / "orpo"
    request = json.loads((folder / "request.json").read_text())
    pairs = [json.loads(x) for x in (outputs_dir() / "pairs.jsonl").read_text().splitlines()]
    print("Loading the base model (no M10, no reference model), with a fresh adapter...",
          flush=True)  # fmt: skip
    model, tok = load(dpo_model.model_path(tiny))
    config = dpo_model.add_dpo_adapter(model)
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    enc = encode_pairs(ex10, text, pairs)
    steps, per_step = (4, 2) if tiny else (STEPS, PAIRS_PER_STEP)
    order = list(range(len(enc)))
    random.Random(SEED).shuffle(order)
    optimizer = optim.AdamW(learning_rate=ORPO_LR, weight_decay=0.0)
    step = nn.value_and_grad(
        model, lambda m, idx: orpo_batch_loss(ex, m, [enc[i] for i in idx], ORPO_LAMBDA)
    )
    print(f"ORPO: {len(enc)} pairs, {steps} steps of {per_step}, lambda {ORPO_LAMBDA}", flush=True)
    losses, start = [], time.perf_counter()
    for s in range(steps):
        idx = [order[(s * per_step + j) % len(order)] for j in range(per_step)]
        loss, grads = step(model, idx)
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss)
        losses.append(loss.item())
        if s % 25 == 0 or s == steps - 1:
            recent = losses[-25:]
            print(f"  step {s + 1:>3}  loss {sum(recent) / len(recent):.4f}", flush=True)
    seconds = time.perf_counter() - start
    model.eval()
    dpo_model.save_dpo_adapter(model, config, folder / "adapter")
    msgs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": j}]
            for j in request["prompts"]]  # fmt: skip
    replies = m10.generate(model, text, [text.prompt_ids(m) for m in msgs], request["max_new"])
    (folder / "generations.json").write_text(json.dumps({
        "replies": replies, "losses": [round(x, 4) for x in losses],
        "seconds": round(seconds, 1), "peak_gb": round(m7.process_peak_gb(), 2),
    }) + "\n")  # fmt: skip


def run_orpo(args) -> dict:
    ex = load_exercise(MODULE_DIR)
    ex11 = load_exercise(M11_DIR)
    preflight(ex, load_exercise(M7_DIR), load_exercise(M10_DIR))
    preflight_m11(ex11)
    check_prerequisites(args.tiny)
    check_orpo_ready(args.tiny)
    sets = prompt_sets(m09_splits())
    if args.tiny:
        sets = {"pairs": sets["pairs"][:12], "val": sets["val"][:4], "test": sets["test"][:4]}
    prompts = sets["test"] + sets["val"]
    folder = outputs_dir() / "orpo"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "request.json").write_text(json.dumps(
        {"prompts": [p["jargon"] for p in prompts], "max_new": 8 if args.tiny else MAX_NEW}
    ))  # fmt: skip
    run_child("orpo", args)
    gens = json.loads((folder / "generations.json").read_text())
    scored = score_model(ex, ex11, gens, prompts, [], buzzwords())
    dpo_run = json.loads((outputs_dir() / "run.json").read_text())
    result = {
        "lambda": ORPO_LAMBDA, "lr": ORPO_LR, "seconds": gens["seconds"],
        "peak_mem_gb": gens["peak_gb"], "final_train_loss": gens["losses"][-1],
        "models": {"sft": dpo_run["models"]["sft"], "dpo": dpo_run["models"]["dpo"],
                   "orpo": scored["metrics"]},
        "tiny": args.tiny,
    }  # fmt: skip
    (folder / "run.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def orpo_markdown(r: dict) -> str:
    lines = ["| | SFT (M10) | DPO on SFT | ORPO from base |", "|---|---|---|---|"]
    for label, key, kind in ROWS:
        if key == "mmlu":
            continue
        cells = [_fmt(r["models"][w][key]["value"], kind) for w in ("sft", "dpo", "orpo")]
        lines.append(f"| {label} | {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


# --- the whole run ---


def run_child(stage: str, args) -> None:
    cmd = [sys.executable, __file__, "--stage", stage, "--beta", str(args.beta)]
    code = subprocess.run(cmd + (["--tiny"] if args.tiny else [])).returncode
    if code < 0:  # stopped by a signal: on a Mac that's almost always macOS freeing memory
        raise StageFailed(
            f"The {stage} step was stopped by macOS, most likely because the Mac ran out of "
            "memory. Close the lesson notebook and other big apps, then run train.py again (it "
            "reuses what's saved)."
        )
    if code != 0:
        raise StageFailed(f"The {stage} step stopped (see its message above).")


def check_pairs(counts: dict) -> None:
    """Stop before training if your score_reply and make_pairs left nothing to train on."""
    if counts["pairs"]["pairs"] == 0 or counts["val"]["pairs"] == 0:
        raise ExerciseError(
            f"No pairs to train on ({counts['pairs']['pairs']} from {counts['pairs']['prompts']} "
            f"prompts, {counts['val']['pairs']} held out). Check score_reply and make_pairs "
            "(exercises 2 and 3): do different rewrites get different scores?"
        )


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def m10_adapter_sha256() -> str:
    return _sha256(dpo_model.m10_adapter_dir() / "adapters.safetensors")


def run(args) -> dict:
    start = time.perf_counter()
    ex = load_exercise(MODULE_DIR)
    preflight(ex, load_exercise(M7_DIR), load_exercise(M10_DIR))
    preflight_m11(load_exercise(M11_DIR))
    check_prerequisites(args.tiny)
    check_judge(args.tiny)
    sets = prompt_sets(m09_splits())
    if args.tiny:
        sets = {"pairs": sets["pairs"][:12], "val": sets["val"][:4], "test": sets["test"][:4]}
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)

    key = cache_key("samples", args.tiny)
    samples = load_cached("samples", key)
    if samples is None:
        # A random tiny model writes nearly the same thing every time unless it's sampled hot.
        request = {"key": key, "pairs": sets["pairs"], "val": sets["val"],
                   "k": 4 if args.tiny else K, "max_new": 8 if args.tiny else MAX_NEW,
                   "temp": 3.0 if args.tiny else TEMP}  # fmt: skip
        (out / "samples.request.json").write_text(json.dumps(request))
        run_child("sample", args)
        samples = load_cached("samples", key)
    else:
        print("Reusing the rewrites saved last time (nothing they depend on changed).", flush=True)

    buzz = buzzwords()
    counts = {}
    for name, file in (("pairs", "pairs.jsonl"), ("val", "val_pairs.jsonl")):
        texts = {p["jargon"]: [r["text"].strip() for r in rs]
                 for p, rs in zip(sets[name], samples[name], strict=True)}  # fmt: skip
        scores = {p["jargon"]: [ex.score_reply(r, p["plain"], p["jargon"], buzz) for r in rs]
                  for p, rs in zip(sets[name], samples[name], strict=True)}  # fmt: skip
        pairs = build_pairs(ex, texts, scores, args.tiny)
        write_jsonl(out / file, pairs)
        counts[name] = {"prompts": len(texts), "pairs": len(pairs)}
        print(f"{name}: {len(pairs)} pairs from {len(texts)} prompts -> {out / file}", flush=True)

    check_pairs(counts)
    run_child("train", args)
    train = json.loads((out / "train.json").read_text())
    result = compare(args, ex, sets, train)
    peak = max([samples["peak_gb"], train["peak_gb"], *result.pop("peaks").values()])
    m9 = m09_dir() / "train.jsonl"
    return {
        "model": "tiny" if args.tiny else dpo_model.MODEL,
        "m10_adapter": str(dpo_model.m10_adapter_dir()),
        "m10_adapter_sha256": m10_adapter_sha256(),
        "m09_train_sha256": _sha256(m9),
        "k": 4 if args.tiny else K, "temp": 3.0 if args.tiny else TEMP, "min_gap": MIN_GAP,
        "pairs": counts["pairs"]["pairs"], "pairs_dropped": counts["pairs"]["prompts"]
        - counts["pairs"]["pairs"], "val_pairs": counts["val"]["pairs"],
        **{k: train[k] for k in ("beta", "lr", "steps", "pairs_per_step", "trainable", "params",
                                 "trainable_pct", "tokens_per_sec", "first_loss", "before",
                                 "after", "reload_ok", "reload_max_diff")},
        "final_loss": train["after"]["dpo_loss"],
        **result,
        "win_rate": result["judge"]["win_rate"]["value"],
        "peak_mem_gb": round(peak, 2),
        "seconds": round(time.perf_counter() - start, 1),
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
    }  # fmt: skip


ROWS = [  # (label, metric, how to show it)
    ("chrF", "chrf", "num"), ("no buzzwords left", "buzzword_free", "pct"),
    ("Removed line exact", "removed_exact", "pct"), ("format", "format_rate", "pct"),
    ("stopped", "stop_rate", "pct"), ("words per rewrite", "length", "num"),
    ("code score", "code_score", "num"), ("MMLU", "mmlu", "pct"),
]  # fmt: skip


def _fmt(x: float, kind: str) -> str:
    return f"{100 * x:.0f}%" if kind == "pct" else f"{x:.1f}"


def markdown(r: dict) -> str:
    lines = [
        "# M12 report: your M10 model (SFT) against the same model after DPO", "",
        f"{r['n_prompts']} prompts (M5's test sentences and the held-out ones), "
        f"{r['mmlu_n']} MMLU questions. Each number: the mean, then its 95% interval.", "",
        "| | SFT | DPO | DPO minus SFT |", "|---|---|---|---|",
    ]  # fmt: skip
    for label, key, kind in ROWS:
        s, d, diff = r["models"]["sft"][key], r["models"]["dpo"][key], r["diffs"][key]
        scale = 100 if kind == "pct" else 1
        star = " *" if diff["excludes_zero"] else ""
        cell = [f"{_fmt(m['value'], kind)} ({_fmt(m['low'], kind)}–{_fmt(m['high'], kind)})"
                for m in (s, d)]  # fmt: skip
        change = (f"{scale * diff['diff']:+.1f} ({scale * diff['low']:+.1f} to "
                  f"{scale * diff['high']:+.1f}){star}")  # fmt: skip
        lines.append(f"| {label} | {cell[0]} | {cell[1]} | {change} |")
    c, j = r["code_win_rate"], r["judge"]
    b, a = r["before"], r["after"]
    lines += [
        "", "\\* the interval leaves out 0.", "",
        f"Held-out pairs ({r['val_pairs']}): DPO loss {b['dpo_loss']:.3f} -> {a['dpo_loss']:.3f}; "
        f"reward accuracy {100 * a['reward_accuracy']:.0f}%; your preference_accuracy (per token) "
        f"{100 * b['preference_accuracy']:.0f}% -> {100 * a['preference_accuracy']:.0f}%.",
        f"Code-score win rate (what DPO trained on): {100 * c['value']:.0f}% "
        f"({100 * c['low']:.0f}–{100 * c['high']:.0f}%), "
        f"{c['wins']} / {c['ties']} / {c['losses']}.",
        f"Judge (both orders, ties left out): DPO wins {100 * j['win_rate']['value']:.0f}% "
        f"({100 * j['win_rate']['low']:.0f}–{100 * j['win_rate']['high']:.0f}%), "
        f"{j['wins']} / {j['ties']} / {j['losses']}; it picked a position "
        f"{100 * j['position_bias_rate']:.0f}% of the time.",
        "", "Passed." if r["pass"]["passed"] else
        f"Not passed: learned={r['pass']['learned']}, worse on {r['pass']['worse'] or 'nothing'}.",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--beta", type=float, default=BETA, help=f"DPO's beta (default {BETA})")
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    ap.add_argument("--orpo", action="store_true", help="optional: ORPO from the base model")
    ap.add_argument("--stage", help=argparse.SUPPRESS)  # internal: one step, in its own process
    args = ap.parse_args()
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("train.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    stages = {
        "sample": lambda: sample_stage(args.tiny),
        "train": lambda: train_stage(args.tiny, args.beta),
        "generate-sft": lambda: generate_stage("sft", args.tiny),
        "generate-dpo": lambda: generate_stage("dpo", args.tiny),
        "judge": lambda: judge_stage(args.tiny),
        "orpo": lambda: orpo_stage(args.tiny),
    }
    try:
        if args.stage:
            stages[args.stage]()
            return 0
        if args.orpo:
            r = run_orpo(args)
            print()
            print(orpo_markdown(r))
            print(f"ORPO took {r['seconds']:.0f}s of training, peak {r['peak_mem_gb']:.1f} GB. "
                  f"Saved {outputs_dir() / 'orpo' / 'run.json'}")  # fmt: skip
            return 0
        s = run(args)
    except (MissingStep, StageFailed) as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. {m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=dpo_model.MODEL, size="about 3 GB")
    out = outputs_dir()
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")
    (out / "report.md").write_text(markdown(s))
    with (out / "runs.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {
                    k: s[k]
                    for k in ("beta", "final_loss", "win_rate", "peak_mem_gb", "seconds", "tiny")
                }
                | {"pass": s["pass"]}
            )
            + "\n"
        )
    print()
    print(markdown(s))
    print(f"Saved {out / 'run.json'} in {s['seconds']:.0f}s. Next: make check M=12")
    return 0


if __name__ == "__main__":
    sys.exit(main())
