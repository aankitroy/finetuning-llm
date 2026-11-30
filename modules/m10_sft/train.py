"""Turn base Qwen2.5-1.5B into your rewrite assistant, with your M9 data. About 2 minutes.

    uv run python modules/m10_sft/train.py                   # after M9's build.py
    uv run python modules/m10_sft/train.py --no-end-token    # stretch: what if it never sees one?
    uv run python modules/m10_sft/train.py --no-packing      # stretch: padding instead of packing
    uv run python modules/m10_sft/train.py --tiny            # a tiny random model, seconds

Builds chats of 1 to 3 exchanges from your M9 train split with your exercises 1 and 2, labels
the assistant's replies with exercise 3, packs them with exercise 4, and trains LoRA adapters on
the *base* model (not the instruct one). Before and after, it asks the model to rewrite M9's 50
test sentences, alone and as the second turn of a chat, and checks every reply with your
exercises 5 and 6. It also asks Qwen2.5-1.5B-Instruct, told the format in its system prompt and
not trained at all, for comparison. Then it saves the adapter, loads it back with your M7
load_mlx_adapter, and checks it gives the same replies. Writes outputs/m10/run.json.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M5_DATA = ROOT / "modules" / "m05_full_finetune" / "data"
M7_DIR = ROOT / "modules" / "m07_lora_tools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODULE_DIR))

from reply_format import SYSTEM  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B"  # the base model: it has only ever continued text
INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"  # the same size, already instruction-tuned by Qwen
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
EMBEDDING = "model.embed_tokens"  # adapted too: see lesson section 5
STEPS = 150
MAX_LEN = 512  # tokens per packed row
ROWS_PER_STEP = 4  # packed rows per step (8 chats per step without packing)
MAX_NEW = 96  # tokens a reply may have before we call it "didn't stop"
CACHE_LIMIT_GB = 2


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


class MissingStep(Exception):
    """An earlier step hasn't been run."""


def load_m07_train():
    spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outputs_dir() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m10"


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256((folder / "exercises.py").read_bytes()).hexdigest()


def m09_pairs() -> tuple[dict[str, list[dict]], str]:
    """M9's splits, back to jargon/plain pairs, and the sha256 of its train.jsonl."""
    folder = outputs_dir().parent / "m09"
    build = folder / "build.json"
    if not build.exists() or not all(
        (folder / f"{s}.jsonl").exists() for s in ("train", "val", "test")
    ):
        raise MissingStep(
            "M10 trains on your M9 dataset. Run M9's build.py first:\n"
            "  uv run python modules/m09_data/build.py"
        )
    if not json.loads(build.read_text()).get("validator_ok"):
        raise MissingStep(
            "Your M9 dataset didn't pass validate.py. Fix it, run M9's build.py again, then this."
        )
    splits = {}
    for s in ("train", "val", "test"):
        rows = []
        for line in (folder / f"{s}.jsonl").read_text().splitlines():
            msgs = json.loads(line)["messages"]
            rows.append({"jargon": msgs[-2]["content"], "plain": msgs[-1]["content"]})
        splits[s] = rows
    sha = hashlib.sha256((folder / "train.jsonl").read_bytes()).hexdigest()
    return splits, sha


class RealChat:
    """The model's own chat template (ChatML) and special tokens."""

    def __init__(self, tok):
        self.tok = tok
        self.end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.start_ids = tok.encode("<|im_start|>assistant\n", add_special_tokens=False)
        self.pad_id = tok.pad_token_id

    def chat_ids(self, messages):
        return list(self.tok.apply_chat_template(messages))

    def prompt_ids(self, messages):
        return list(self.tok.apply_chat_template(messages, add_generation_prompt=True))

    def decode(self, ids):
        return self.tok.decode(ids)


class TinyChat:
    """A stand-in for --tiny: one id per character, and made-up special tokens."""

    pad_id, end_id, start_ids = 0, 1, [2, 3]

    def _text(self, s):
        return [4 + ord(c) % 120 for c in s[:30]]

    def chat_ids(self, messages):
        ids = []
        for m in messages:
            head = self.start_ids if m["role"] == "assistant" else [2, 4 + len(m["role"])]
            ids += head + self._text(m["content"]) + [self.end_id]
        return ids

    def prompt_ids(self, messages):
        return self.chat_ids(messages) + self.start_ids

    def decode(self, ids):
        return "".join(chr(97 + i % 26) for i in ids)


def preflight(ex, ex7, m7) -> None:
    """Call every exercise once on something tiny, so an unwritten one stops us before loading."""
    pair = {"jargon": "We will leverage it.", "plain": "We'll use it."}
    reply = ex.format_reply(pair, ["leverage"])
    if not isinstance(reply, str):
        raise ExerciseError(f"format_reply returned {reply!r}, not text (exercise 1)")
    chat = ex.build_chat([pair], "S", ["leverage"])
    if not isinstance(chat, dict) or not isinstance(chat.get("messages"), list):
        raise ExerciseError(
            f"build_chat should return {{'messages': [...]}}, not {chat!r:.80} (exercise 2)"
        )
    labels = ex.assistant_mask([5, 2, 3, 6, 1], [2, 3], 1)
    if not isinstance(labels, list) or len(labels) != 5:
        raise ExerciseError(
            f"assistant_mask should return one label per token, not {labels!r} (exercise 3)"
        )
    rows = ex.pack([([5], [5]), ([6], [6])], 4)
    if not isinstance(rows, list) or [list(r[0]) for r in rows] != [[5, 6]]:
        raise ExerciseError(
            f"pack should put two short examples in one row, [5, 6], not {rows!r:.80} "
            "(exercise 4). Is `return rows` after the loop, not inside it?"
        )
    ex.parse_reply("Plain: a\nRemoved: none")
    report = ex.format_report([{"text": "x", "stopped": False}], ["x"], [])
    if not isinstance(report, dict) or "format_rate" not in report:
        raise ExerciseError(
            f"format_report should return a dict of rates, not {report!r} (exercise 6)"
        )
    m7.preflight(ex7)


def chats_for(ex, pairs, buzzwords, seed):
    """Group the pairs into chats of 1 to 3 exchanges (seeded), with your build_chat."""
    rng = random.Random(seed)
    order = pairs[:]
    rng.shuffle(order)
    chats, i = [], 0
    while i < len(order):
        k = rng.randint(1, 3)
        chats.append(ex.build_chat(order[i : i + k], SYSTEM, buzzwords))
        i += k
    return chats


def training_batches(ex, text, chats, args, end_token=True):
    """Token ids and labels, packed (or padded), as the batches of every step, in order."""
    import mlx.core as mx

    examples = []
    for chat in chats:
        ids = text.chat_ids(chat["messages"])
        labels = ex.assistant_mask(ids, text.start_ids, text.end_id)
        if not end_token:  # the stretch run: the model never learns that a reply ends
            labels = [-100 if t == text.end_id else lab for t, lab in zip(ids, labels, strict=True)]
        examples.append((ids, labels))
    rows = examples if args.no_packing else ex.pack(examples, MAX_LEN)
    if not rows:
        raise ExerciseError(
            f"pack returned no rows for {len(examples)} chats (exercise 4). Is `return rows` "
            "after the loop, not inside it?"
        )
    per_step = 2 * ROWS_PER_STEP if args.no_packing else ROWS_PER_STEP
    rng = random.Random(args.seed)
    batches, order = [], list(range(len(rows)))
    steps = 4 if args.tiny else STEPS
    while len(batches) < steps:
        rng.shuffle(order)
        for i in range(0, len(order), per_step):
            chunk = [rows[j] for j in order[i : i + per_step]]
            width = 32 * -(-max(len(r[0]) for r in chunk) // 32)
            ids = [r[0] + [text.pad_id] * (width - len(r[0])) for r in chunk]
            labels = [r[1] + [-100] * (width - len(r[1])) for r in chunk]
            batches.append((mx.array(ids), mx.array(labels)))
    batches = batches[:steps]
    label_tokens = sum(int((y != -100).sum()) for _, y in batches)
    slots = sum(int(x.size) for x, _ in batches)
    return batches, {"rows": len(rows), "chats": len(chats), "label_tokens": label_tokens,
                     "token_slots": slots}  # fmt: skip


def generate(model, text, prompts, max_new):
    """Greedy replies, many at once. A reply stops at the end token, or at max_new tokens."""
    from mlx_lm.generate import BatchGenerator

    gen = BatchGenerator(model, stop_tokens=[[text.end_id]], completion_batch_size=32)
    uids = gen.insert(prompts, [max_new] * len(prompts))
    tokens = {u: [] for u in uids}
    finish = {}
    while responses := gen.next_generated():
        for r in responses:
            if r.finish_reason != "stop":
                tokens[r.uid].append(r.token)
            if r.finish_reason is not None:
                finish[r.uid] = r.finish_reason
    return [{"text": text.decode(tokens[u]), "stopped": finish.get(u) == "stop"} for u in uids]


def exam(ex, model, text, test, buzzwords, max_new):
    """Format reports on the test sentences, alone and as the second turn of a chat."""
    single = [
        text.prompt_ids(
            [{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["jargon"]}]
        )
        for p in test
    ]
    second = [
        text.prompt_ids(
            ex.build_chat([test[(i + 1) % len(test)]], SYSTEM, buzzwords)["messages"]
            + [{"role": "user", "content": p["jargon"]}]
        )
        for i, p in enumerate(test)
    ]
    jargon = [p["jargon"] for p in test]
    replies1 = generate(model, text, single, max_new)
    replies2 = generate(model, text, second, max_new)
    return {
        "single": as_report(ex.format_report(replies1, jargon, buzzwords)),
        "second_turn": as_report(ex.format_report(replies2, jargon, buzzwords)),
    }, replies1


def as_report(r):
    if not isinstance(r, dict) or not all(
        k in r for k in ("format_rate", "stop_rate", "removed_exact_rate")
    ):
        raise ExerciseError(
            "format_report should return format_rate, stop_rate, removed_exact_rate and n "
            "(exercise 6)"
        )
    return {k: round(float(r[k]), 3) for k in ("format_rate", "stop_rate", "removed_exact_rate")}


def combined(report):
    """The single and second-turn reports together: the numbers the checkpoint reads."""
    return {
        k: round((report["single"][k] + report["second_turn"][k]) / 2, 3) for k in report["single"]
    }


def heldout_loss(ex, model, text, val, buzzwords):
    """The loss on M9's val pairs as one-exchange chats, averaged per chat (lower is better)."""
    import mlx.core as mx

    m7 = load_m07_train()
    total = 0.0
    for p in val:
        ids = text.chat_ids(ex.build_chat([p], SYSTEM, buzzwords)["messages"])
        labels = ex.assistant_mask(ids, text.start_ids, text.end_id)
        loss, _ = m7.mlx_loss(model, mx.array([ids]), mx.array([labels]))
        total += loss.item()
    return total / len(val)


def free():
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()


def run(args) -> dict:
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner import trainer
    from mlx_lm.tuner.utils import linear_to_lora_layers

    m7 = load_m07_train()
    ex = load_exercise(MODULE_DIR)
    ex7 = load_exercise(M7_DIR)
    preflight(ex, ex7, m7)
    # MLX keeps freed memory in a cache to reuse it; with three models loaded one after another
    # that cache grows by many GB. A cap keeps the run near what it really needs (as in M9).
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    splits, m09_sha = m09_pairs()
    buzzwords = [w for w in (M5_DATA / "buzzwords.txt").read_text().splitlines() if w.strip()]
    train, val, test = splits["train"], splits["val"], splits["test"]
    if args.tiny:
        train, val, test = train[:24], val[:4], test[:4]
    max_new = 8 if args.tiny else MAX_NEW
    out = outputs_dir()
    adapter_dir = out / "adapter"
    model_path = str(m7.tiny_mlx_dir()) if args.tiny else MODEL

    print(f"Loading {'the tiny model' if args.tiny else MODEL} (the base model)...", flush=True)
    model, tok = load(model_path)
    text = TinyChat() if args.tiny else RealChat(tok)
    chats = chats_for(ex, train, buzzwords, args.seed)
    batches, packing = training_batches(ex, text, chats, args, end_token=not args.no_end_token)
    print("Scoring it before training...", flush=True)
    before, before_replies = exam(ex, model, text, test, buzzwords, max_new)
    heldout_before = heldout_loss(ex, model, text, val, buzzwords)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))

    cfg = ex7.mlx_lora_config(args.r, args.alpha, TARGETS, len(model.layers))
    m7.check_mlx_config(cfg, argparse.Namespace(r=args.r, alpha=args.alpha))
    cfg["lora_parameters"]["keys"] = list(cfg["lora_parameters"]["keys"]) + [EMBEDDING]
    model.freeze()
    mx.random.seed(args.seed)
    linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"fine_tune_type": "lora", **cfg}, indent=2) + "\n"
    )
    print(
        f"\nTraining {trainable:,} adapter numbers on {packing['chats']} chats "
        f"({packing['rows']} {'rows' if args.no_packing else 'packed rows'}), {len(batches)} steps",
        flush=True,
    )

    def same_batches(**_):
        yield from batches

    mx.reset_peak_memory()
    start = time.perf_counter()
    trainer.train(
        model,
        m7.mlx_optimizer(argparse.Namespace(lr=args.lr), len(batches)),
        train_dataset=batches,
        args=trainer.TrainingArgs(
            batch_size=ROWS_PER_STEP,
            iters=len(batches),
            steps_per_report=25,
            steps_per_eval=10**9,
            steps_per_save=10**9,
            max_seq_length=10**6,
            adapter_file=str(adapter_dir / "adapters.safetensors"),
        ),
        loss=m7.mlx_loss,
        iterate_batches=same_batches,
    )
    seconds = time.perf_counter() - start
    print("Scoring it after training...", flush=True)
    after, after_replies = exam(ex, model, text, test, buzzwords, max_new)
    heldout_after = heldout_loss(ex, model, text, val, buzzwords)
    del model
    free()

    print("Loading the adapter back with your M7 load_mlx_adapter...", flush=True)
    loaded = ex7.load_mlx_adapter(model_path, str(adapter_dir))
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise ExerciseError(
            "Your M7 load_mlx_adapter should return what mlx_lm.load returns: (model, tokenizer)."
        )
    _, reload_replies = exam(ex, loaded[0], text, test, buzzwords, max_new)
    del loaded
    free()

    instruct = None
    if not args.tiny:
        print(f"Asking {INSTRUCT}, told the format, with no training...", flush=True)
        model, tok = load(INSTRUCT)
        instruct, _ = exam(ex, model, RealChat(tok), test, buzzwords, max_new)
        del model
        free()

    return {
        "model": MODEL if not args.tiny else "tiny",
        "system_prompt": SYSTEM,
        "reply_format": "Plain: <rewrite>\\nRemoved: <buzzwords, comma-separated, or none>",
        "before": before,
        "after": after,
        "instruct": instruct,
        **{k: v for k, v in combined(after).items()},
        "base_format_rate": combined(before)["format_rate"],
        "heldout_before": round(heldout_before, 4),
        "heldout_after": round(heldout_after, 4),
        "final_loss": round(heldout_after, 4),
        "reload_matches": sum(
            a["text"] == b["text"] for a, b in zip(after_replies, reload_replies, strict=True)
        ),
        "reload_total": len(after_replies),
        "trainable": int(trainable),
        "params": int(params),
        "trainable_pct": round(100 * trainable / params, 3),
        "peak_mem_gb": round(m7.process_peak_gb(), 2),
        "tokens_per_sec": round(packing["label_tokens"] / seconds, 1),
        "seconds": round(seconds, 1),
        "steps": len(batches),
        "packing": not args.no_packing,
        "end_token": not args.no_end_token,
        **packing,
        "m09_train_sha256": m09_sha,
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
        "examples": [
            {"jargon": p["jargon"], "reference": ex.format_reply(p, buzzwords),
             "before": b["text"], "after": a["text"]}
            for p, b, a in zip(test, before_replies, after_replies, strict=True)
        ][:10],
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--no-end-token", action="store_true", help="leave the end token out of the labels"
    )
    ap.add_argument("--no-packing", action="store_true", help="pad each chat instead of packing")
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    ap.add_argument("--r", type=int, default=8, help="the adapters' rank")
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("train.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    try:
        s = run(args)
    except MissingStep as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. {m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=MODEL, size="about 3 GB")
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")

    def row(label, r):
        if r is None:
            return
        c = combined(r)
        print(
            f"{label:<34}{100 * c['format_rate']:>8.0f}%{100 * c['stop_rate']:>8.0f}%"
            f"{100 * c['removed_exact_rate']:>10.0f}%"
        )

    print(f"\n{'':<34}{'format':>9}{'stops':>9}{'removed':>11}")
    row("base model, before training", s["before"])
    row("base model, after your SFT", s["after"])
    row("instruct model, told the format", s["instruct"])
    print(
        f"\nHeld-out loss {s['heldout_before']:.3f} -> {s['heldout_after']:.3f}, "
        f"{s['seconds']:.0f}s of training, peak {s['peak_mem_gb']:.1f} GB. The reloaded adapter "
        f"gave the same reply for {s['reload_matches']}/{s['reload_total']} prompts."
    )
    print(f"An example, after:\n  {s['examples'][0]['after']!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
