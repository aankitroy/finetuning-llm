"""QLoRA: train LoRA adapters on your 4-bit Qwen2.5-7B-Instruct, the M5 task, on 36 GB.

    uv run python modules/m08_qlora/prepare.py                 # first, once: the 4-bit model
    uv run python modules/m08_qlora/train.py                   # gradient checkpointing on
    uv run python modules/m08_qlora/train.py --no-checkpointing   # to see what it saves
    uv run python modules/m08_qlora/train.py --tiny            # a tiny random model, seconds

The 7B model's weights stay frozen in 4 bits; only the adapters (rank 8, alpha 16, on q, k, v
and o in all 28 blocks) train, in ordinary 32-bit numbers. Uses your M5 exercises for the
batches and your M7 exercises for the data, the adapter settings, the speed and reloading the
adapter. Scores the
untuned 4-bit model first, then the tuned one, saves the adapter, loads it back onto a fresh
4-bit model and checks it gives the same replies. Writes outputs/m08/run.json, which
`make check M=08` reads.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M5_DIR = ROOT / "modules" / "m05_full_finetune"
M7_DIR = ROOT / "modules" / "m07_lora_tools"
sys.path.insert(0, str(ROOT))

from common.checkpoint import load_exercise  # noqa: E402

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]


MODEL = "Qwen/Qwen2.5-7B-Instruct"


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


class MissingStep(Exception):
    """Something to run first (prepare.py), not a mistake in an exercise."""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_m07_train():
    """M7's train.py, as a library: batches, loss, optimizer, generation, checks, memory."""
    return _load(M7_DIR / "train.py", "m07_train")


def outputs_dir() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m08"


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256((folder / "exercises.py").read_bytes()).hexdigest()


def quantized_model_dir(args) -> Path:
    if args.model_dir:
        return Path(args.model_dir)
    return outputs_dir() / ("tiny-4bit" if args.tiny else "qwen7b-4bit")


def check_model_dir(folder: Path) -> dict:
    """The folder prepare.py wrote: it must exist and hold a quantized model."""
    config_file = folder / "config.json"
    if not config_file.exists():
        raise MissingStep(
            f"No quantized model in {folder}. Run prepare.py first: "
            "uv run python modules/m08_qlora/prepare.py"
        )
    if not list(folder.glob("*.safetensors")) or not (folder / "tokenizer_config.json").exists():
        raise MissingStep(
            f"The model in {folder} is incomplete (was prepare.py stopped halfway?). Run it "
            "again: uv run python modules/m08_qlora/prepare.py"
        )
    q = json.loads(config_file.read_text()).get("quantization")
    if not q:
        raise ExerciseError(
            f"The model in {folder} isn't quantized. Run prepare.py again, and check your "
            "convert_to_4bit passes quantize=True (exercise 5)."
        )
    return q


def preflight(ex8, ex7, m7) -> None:
    """Every exercise this run uses, tried on something tiny before any model loads."""
    import mlx.core as mx

    ex8.dequantize(*ex8.quantize(mx.zeros((1, 4)), 4, 4), 4)
    ex8.quantized_gb(1, 4, 64)
    try:
        m7.preflight(ex7)
    except NotImplementedError as e:
        raise NotImplementedError(f"M7's {e}") from None


def weight_count(model) -> int:
    """How many weights the model has. A quantized layer packs 32 // bits codes into each
    stored 32-bit number, and keeps a scale and a bias per group, so we count its codes, not
    what it stores."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    total = 0
    for _, module in model.named_modules():
        if isinstance(module, nn.QuantizedLinear | nn.QuantizedEmbedding):
            rows, packed = module.weight.shape
            total += rows * packed * 32 // module.bits
            if "bias" in module:
                total += module.bias.size
        elif not module.children():
            total += sum(v.size for _, v in tree_flatten(module.parameters()))
    return total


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
    m5 = m7.load_m05_train()
    ex8 = load_exercise(MODULE_DIR)
    ex7 = load_exercise(M7_DIR)
    ex5 = load_exercise(M5_DIR)
    preflight(ex8, ex7, m7)
    folder = quantized_model_dir(args)
    q = check_model_dir(folder)

    data = M5_DIR / "data"
    buzzwords = [w for w in (data / "buzzwords.txt").read_text().splitlines() if w.strip()]
    train_rows, val_rows, test_rows = (
        m5.read_jsonl(data / f"{s}.jsonl") for s in ("train", "val", "test")
    )
    general = m5.read_jsonl(data / "general.jsonl")
    if args.tiny:
        train_rows, val_rows, test_rows, general = (
            train_rows[:32],
            val_rows[:8],
            test_rows[:4],
            general[:2],
        )
    max_new = 16 if args.tiny else 96
    text_tools = m5.TinyText() if args.tiny else m5.RealText()
    batches = m7.build_batches(
        m5, ex5, text_tools, m7.chat_records(ex7, train_rows), args, args.epochs, True
    )
    val = m7.held_out_batches(m5, ex5, text_tools, m7.chat_records(ex7, val_rows), args)
    prompts = [text_tools.prompt_ids(t["jargon"]) for t in test_rows] + [
        text_tools.prompt_ids(g["question"], system=None) for g in general
    ]
    n_test = len(test_rows)
    out = outputs_dir()
    adapter_dir = out / "adapter"

    print(f"Loading the {q['bits']}-bit model from {folder}...", flush=True)
    model, _ = load(str(folder))
    params = weight_count(model)
    model_gb = sum(f.stat().st_size for f in folder.glob("*.safetensors")) / 1e9
    print("Scoring the untuned model...", flush=True)
    heldout_before = m7.mlx_heldout_loss(model, val)
    base_out = m7.mlx_generate(model, text_tools, prompts, max_new)

    cfg = ex7.mlx_lora_config(args.r, args.alpha, TARGETS, len(model.layers))
    m7.check_mlx_config(cfg, args)
    model.freeze()
    mx.random.seed(args.seed)
    linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    if not trainable:
        raise ExerciseError("Your M7 mlx_lora_config wrapped no layers (M7 exercise 2).")
    adapter_dir.mkdir(parents=True, exist_ok=True)
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"fine_tune_type": "lora", **cfg}, indent=2) + "\n"
    )
    print(
        f"\nTraining {trainable:,} adapter numbers on top of {params:,} frozen ones, "
        f"{len(batches)} steps, gradient checkpointing {'off' if args.no_checkpointing else 'on'}",
        flush=True,
    )
    mlx_batches = [
        (mx.array(b["input_ids"].numpy()), mx.array(b["labels"].numpy())) for b in batches
    ]
    history = []

    class Report(trainer.TrainingCallback):
        def on_train_loss_report(self, info):
            history.append({"step": info["iteration"], "train_loss": round(info["train_loss"], 4)})

    def same_batches(**_):
        yield from mlx_batches

    mx.reset_peak_memory()
    start = time.perf_counter()
    trainer.train(
        model,
        m7.mlx_optimizer(args, len(mlx_batches)),
        train_dataset=mlx_batches,
        args=trainer.TrainingArgs(
            batch_size=args.batch,
            iters=len(mlx_batches),
            steps_per_report=10,
            steps_per_eval=10**9,
            steps_per_save=10**9,
            max_seq_length=10**6,
            adapter_file=str(adapter_dir / "adapters.safetensors"),
            grad_checkpoint=not args.no_checkpointing,
        ),
        loss=m7.mlx_loss,
        iterate_batches=same_batches,
        training_callback=Report(),
    )
    seconds = time.perf_counter() - start
    peak = m7.process_peak_gb()
    framework_peak = mx.get_peak_memory() / 1e9
    heldout_after = m7.mlx_heldout_loss(model, val)
    tuned_out = m7.mlx_generate(model, text_tools, prompts, max_new)
    del model
    free()

    print("Loading the adapter back onto a fresh 4-bit model...", flush=True)
    loaded = ex7.load_mlx_adapter(str(folder), str(adapter_dir))
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise ExerciseError(
            "Your M7 load_mlx_adapter should return what mlx_lm.load returns: (model, tokenizer)."
        )
    reload_out = m7.mlx_generate(loaded[0], text_tools, prompts, max_new)
    heldout_reloaded = m7.mlx_heldout_loss(loaded[0], val)

    tps = m7.as_speed(ex7.tokens_per_sec([b["attention_mask"] for b in batches], seconds))
    base = m5.score(ex5, base_out[:n_test], test_rows, base_out[n_test:], general, buzzwords)
    tuned = m5.score(ex5, tuned_out[:n_test], test_rows, tuned_out[n_test:], general, buzzwords)
    adapter_file = adapter_dir / "adapters.safetensors"
    return {
        "heldout_before": round(heldout_before, 4),
        "heldout_after": round(heldout_after, 4),
        "heldout_reloaded": round(heldout_reloaded, 4),
        "final_loss": round(heldout_after, 4),
        "base": base,
        "tuned": tuned,
        "general_total": len(general),
        "reload_matches": sum(a == b for a, b in zip(tuned_out, reload_out, strict=True)),
        "reload_total": len(prompts),
        "trainable": int(trainable),
        "params": int(params),
        "trainable_pct": round(100 * trainable / params, 3),
        "adapter_mb": round(adapter_file.stat().st_size / 1e6, 2),
        "peak_mem_gb": round(peak, 2),
        "framework_peak_gb": round(framework_peak, 2),
        "tokens_per_sec": round(tps, 1),
        "seconds": round(seconds, 1),
        "steps": len(batches),
        "grad_checkpoint": not args.no_checkpointing,
        "bits": q.get("bits"),
        "group_size": q.get("group_size"),
        "model_gb": round(model_gb, 3),
        "model_dir": str(folder.resolve()),
        "r": args.r,
        "alpha": args.alpha,
        "lr": args.lr,
        "epochs": args.epochs,
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
        "history": history,
        "examples": [
            {
                "jargon": t["jargon"],
                "original": b,
                "tuned": f,
                "reloaded": r,
                "reference": t["plain"],
            }
            for t, b, f, r in zip(test_rows, base_out, tuned_out, reload_out, strict=False)
        ],
        "general": [
            {"question": g["question"], "original": b, "tuned": f}
            for g, b, f in zip(general, base_out[n_test:], tuned_out[n_test:], strict=True)
        ],
    }


def earlier_runs() -> list[tuple[str, dict]]:
    """Your M5, M6 and M7 runs on the same task, if they're there, for the comparison table."""
    base = outputs_dir().parent
    found = []
    for label, f in [
        ("M5 full fine-tune, 0.5B", base / "m05" / "run_loop.json"),
        ("M6 your LoRA, 0.5B", base / "m06" / "run.json"),
        ("M7 mlx-lm LoRA, 1.5B", base / "m07" / "mlx" / "run.json"),
    ]:
        try:
            s = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not s.get("tiny"):
            found.append((label, s))
    return found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--no-checkpointing", action="store_true", help="keep every activation")
    ap.add_argument("--model-dir", help="a quantized model folder (default: prepare.py's)")
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    ap.add_argument("--epochs", type=int, default=2, choices=range(1, 11), metavar="1-10")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--r", type=int, default=8, help="the adapter's rank")
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--max-len", type=int, default=160)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if args.tiny and args.lr == ap.get_default("lr"):
        args.lr = 3e-2  # a tiny random model needs a much bigger step

    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("M8 uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    try:
        s = run(args)
    except NotImplementedError as e:
        if "M7" in str(e):
            print(f"This run uses your M7 exercises too, and {e} isn't written yet.")
            print("Finish M7 first (make check M=07), then run this again.")
        elif "M5" in m7.where(e):
            print(f"This run uses your M5 exercises too, and M5's {e} isn't written yet.")
            print("Finish M5 first (make check M=05), then run this again.")
        else:
            print(f"Not yet: {e} isn't written. Finish all five exercises, then run this again.")
        return 1
    except MissingStep as e:
        print(e)
        return 1
    except Exception as e:
        return m7.explain(e, model=MODEL, size="about 15 GB")

    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")
    print(f"\n{'':30}{'held-out loss':>14}{'chrF':>7}{'general':>9}")
    for label, loss, sc in [
        ("untuned, 4-bit", s["heldout_before"], s["base"]),
        ("QLoRA, 4-bit", s["heldout_after"], s["tuned"]),
    ]:
        print(
            f"{label:30}{loss:14.3f}{sc['chrf']:7.1f}{sc['general_right']:6d}/{s['general_total']}"
        )
    for label, e in earlier_runs():
        print(f"{label:30}{e['heldout_after']:14.3f}")
    print(
        f"\nPeak memory {s['peak_mem_gb']:.1f} GB (macOS), {s['tokens_per_sec']:.0f} tokens/s, "
        f"{s['seconds']:.0f}s of training, {s['trainable_pct']}% of the weights trained, "
        f"adapter {s['adapter_mb']:.1f} MB. Reloaded adapter gave the same reply for "
        f"{s['reload_matches']}/{s['reload_total']} prompts."
    )
    print(f"Saved {out / 'run.json'}. Next: make check M=08")
    return 0


if __name__ == "__main__":
    sys.exit(main())
