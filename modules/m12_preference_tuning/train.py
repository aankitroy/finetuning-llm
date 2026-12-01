"""Teach your M10 model which of its own rewrites is better, with DPO. About 6 minutes.

    uv run python modules/m12_preference_tuning/train.py              # after M9, M10 (and M8, M11)
    uv run python modules/m12_preference_tuning/train.py --beta 0.1   # stretch: watch it go wrong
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODULE_DIR))
sys.path.insert(0, str(M10_DIR))

import dpo_model  # noqa: E402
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


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_m07_train():
    return _load(M7_DIR / "train.py", "m07_train")


def load_m10_train():
    return _load(M10_DIR / "train.py", "m10_train")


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
    import mlx.nn as nn
    import mlx.optimizers as optim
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
    order = list(range(len(train_enc)))
    random.Random(SEED).shuffle(order)
    optimizer = optim.AdamW(learning_rate=LR, weight_decay=0.0)

    def loss_fn(model, idx):
        return dpo_batch_loss(ex, model, [train_enc[i] for i in idx],
                              [ref_train[i] for i in idx], beta)  # fmt: skip

    step = nn.value_and_grad(model, loss_fn)
    print(f"\nTraining {trainable:,} adapter numbers on {len(train_enc)} pairs, "
          f"{steps} steps of {per_step} pairs, beta {beta}", flush=True)  # fmt: skip
    losses, tokens = [], 0
    start = time.perf_counter()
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


# --- the whole run ---


def run_child(stage: str, args) -> None:
    cmd = [sys.executable, __file__, "--stage", stage, "--beta", str(args.beta)]
    code = subprocess.run(cmd + (["--tiny"] if args.tiny else [])).returncode
    if code != 0:
        raise SystemExit(code)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def run(args) -> dict:
    ex = load_exercise(MODULE_DIR)
    preflight(ex, load_exercise(M7_DIR), load_exercise(M10_DIR))
    check_prerequisites(args.tiny)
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
    for name, file in (("pairs", "pairs.jsonl"), ("val", "val_pairs.jsonl")):
        texts = {p["jargon"]: [r["text"].strip() for r in rs]
                 for p, rs in zip(sets[name], samples[name], strict=True)}  # fmt: skip
        scores = {p["jargon"]: [ex.score_reply(r, p["plain"], p["jargon"], buzz) for r in rs]
                  for p, rs in zip(sets[name], samples[name], strict=True)}  # fmt: skip
        pairs = build_pairs(ex, texts, scores, args.tiny)
        write_jsonl(out / file, pairs)
        print(f"{name}: {len(pairs)} pairs from {len(texts)} prompts -> {out / file}", flush=True)

    run_child("train", args)
    return json.loads((out / "train.json").read_text())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--beta", type=float, default=BETA, help=f"DPO's beta (default {BETA})")
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    ap.add_argument("--stage", help=argparse.SUPPRESS)  # internal: one step, in its own process
    args = ap.parse_args()
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("train.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    if args.stage == "sample":
        sample_stage(args.tiny)
        return 0
    if args.stage == "train":
        train_stage(args.tiny, args.beta)
        return 0
    try:
        s = run(args)
    except MissingStep as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. {m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=dpo_model.MODEL, size="about 3 GB")
    b, a = s["before"], s["after"]
    print(f"\nHeld-out preference accuracy {b['preference_accuracy']:.1%} -> "
          f"{a['preference_accuracy']:.1%}; reward accuracy {a['reward_accuracy']:.1%}, "
          f"margin {a['reward_margin']:+.3f}. Peak {s['peak_gb']:.1f} GB.")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
