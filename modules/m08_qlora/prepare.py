"""Quantize Qwen2.5-7B-Instruct to 4 bits with your exercise 5, once. Seconds, once downloaded.

    uv run python modules/m08_qlora/prepare.py              # 4 bits, groups of 64
    uv run python modules/m08_qlora/prepare.py --bits 8     # an 8-bit copy too (stretch)
    uv run python modules/m08_qlora/prepare.py --tiny       # a tiny random model, seconds

Reads the 7B model from the Hugging Face cache (about 15 GB, downloaded the first time),
writes the quantized copy to outputs/m08/qwen7b-4bit/, and compares its size on disk with
your exercise 4's prediction. Writes outputs/m08/prepare.json, which `make check M=08` reads.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M7_DIR = ROOT / "modules" / "m07_lora_tools"
sys.path.insert(0, str(ROOT))

from common.checkpoint import load_exercise  # noqa: E402

MODEL = "Qwen/Qwen2.5-7B-Instruct"


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


def load_m07_train():
    """M7's train.py, as a library: peak memory, MLX checks, the tiny model."""
    spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outputs_dir() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m08"


def model_dir(bits: int, tiny: bool) -> Path:
    return outputs_dir() / (f"tiny-{bits}bit" if tiny else f"qwen7b-{bits}bit")


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256((folder / "exercises.py").read_bytes()).hexdigest()


def preflight(ex) -> None:
    """Try every exercise on something tiny, so an unwritten one stops us before the big work."""
    import mlx.core as mx

    ex.dequantize(*ex.quantize(mx.zeros((1, 4)), 4, 4), 4)
    for n, name, call in [
        (3, "bits_per_weight", lambda: ex.bits_per_weight(4, 64)),
        (4, "quantized_gb", lambda: ex.quantized_gb(1, 4, 64)),
    ]:
        value = call()
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ExerciseError(
                f"{name} returned {value!r}, not a number. Did you forget the return "
                f"(exercise {n})?"
            )
    if "raise NotImplementedError" in __import__("inspect").getsource(ex.convert_to_4bit):
        raise NotImplementedError("Exercise 5: convert_to_4bit")


def parameter_count(path: Path) -> int:
    """How many numbers the original model has, read from its safetensors headers."""
    from safetensors import safe_open

    total = 0
    for f in sorted(path.glob("*.safetensors")):
        with safe_open(str(f), "np") as st:
            for name in st.keys():
                shape = st.get_slice(name).get_shape()
                n = 1
                for d in shape:
                    n *= d
                total += n
    return total


def source_path(tiny: bool) -> Path:
    if tiny:
        from tiny_models import save_tiny_mlx_model

        folder = outputs_dir() / "tiny_source"
        if not (folder / "model.safetensors").exists():
            save_tiny_mlx_model(folder)
        return folder
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL, allow_patterns=["*.json", "*.safetensors", "*.txt"]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bits", type=int, choices=[4, 8], default=4)
    ap.add_argument("--group-size", type=int, choices=[32, 64, 128], default=64)
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    args = ap.parse_args()
    if args.tiny:
        args.group_size = 32  # the tiny model's layers are only 32 numbers wide

    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("M8 uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    sys.path.insert(0, str(M7_DIR))
    ex = load_exercise(MODULE_DIR)
    try:
        preflight(ex)
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. Finish all five exercises, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=MODEL, size="about 15 GB")

    try:
        src = source_path(args.tiny)
    except Exception as e:  # offline and not downloaded yet
        print(f"Couldn't find {MODEL} ({e}).")
        print("Connect to the internet once so it can download (about 15 GB), or use --tiny.")
        return 1
    out = model_dir(args.bits, args.tiny)
    if out.exists():
        shutil.rmtree(out)  # mlx-lm won't write into an existing folder; this one is ours
    n_params = parameter_count(src)
    print(
        f"Quantizing {'the tiny model' if args.tiny else MODEL} ({n_params:,} numbers) to "
        f"{args.bits} bits in groups of {args.group_size}...",
        flush=True,
    )
    start = time.perf_counter()
    try:
        ex.convert_to_4bit(str(src), str(out), args.bits, args.group_size)
    except Exception as e:
        return m7.explain(e, model=MODEL, size="about 15 GB")
    seconds = time.perf_counter() - start
    if not (out / "config.json").exists():
        print(
            f"convert_to_4bit didn't write a model to {out}. Pass out_dir to convert as its "
            "second argument (exercise 5). If a folder called mlx_model appeared next to where "
            "you ran this, it's a stray copy: you can delete it."
        )
        return 1

    config = json.loads((out / "config.json").read_text()) if out.exists() else {}
    q = config.get("quantization") or {}
    if q.get("bits") != args.bits or q.get("group_size") != args.group_size:
        print(
            f"convert_to_4bit wrote a model whose config says {q or 'it is not quantized'}, not "
            f"{args.bits} bits in groups of {args.group_size}. Pass quantize=True, q_bits=bits "
            "and q_group_size=group_size to convert (exercise 5)."
        )
        return 1
    size_gb = sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9
    predicted = float(ex.quantized_gb(n_params, args.bits, args.group_size))
    per_weight = float(ex.bits_per_weight(args.bits, args.group_size))
    original_gb = sum(f.stat().st_size for f in src.glob("*.safetensors")) / 1e9
    summary = {
        "bits": args.bits,
        "group_size": args.group_size,
        "params": n_params,
        "original_gb": round(original_gb, 3),
        "size_gb": round(size_gb, 3),
        "predicted_gb": round(predicted, 3),
        "bits_per_weight": per_weight,
        "seconds": round(seconds, 1),
        "peak_mem_gb": round(m7.process_peak_gb(), 2),
        "model_dir": str(out),
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
    }
    outputs_dir().mkdir(parents=True, exist_ok=True)
    name = "prepare.json" if args.bits == 4 else f"prepare_{args.bits}bit.json"
    (outputs_dir() / name).write_text(json.dumps(summary, indent=2) + "\n")
    print(
        f"\nDone in {seconds:.0f}s: {original_gb:.2f} GB -> {size_gb:.2f} GB on disk "
        f"(your exercise 4 predicted {predicted:.2f} GB; {per_weight:g} bits per weight).\n"
        f"Saved to {out}. Next: uv run python modules/m08_qlora/train.py"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
