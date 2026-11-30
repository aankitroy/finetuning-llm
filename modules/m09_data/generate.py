"""Have your 4-bit 7B model from M8 write new jargon -> plain pairs. About two minutes.

    uv run python modules/m09_data/generate.py               # 120 prompts, about 600 pairs
    uv run python modules/m09_data/generate.py --prompts 40  # fewer, faster
    uv run python modules/m09_data/generate.py --tiny        # a tiny random model, seconds

Each prompt shows the model 8 of M5's training pairs (never val or test: that would leak them)
and asks for 5 new ones on a topic, in a kind of document, both picked at random (seeded, so a
re-run asks the same). Writes every line the model wrote to outputs/m09/synthetic_raw.jsonl, in
the raw dump's format: lines that are JSON get source "synthetic" and licence CC-BY-4.0, lines
that aren't stay as they are, and your parse_line sorts them out in build.py.
Needs M8's quantized model: run M8's prepare.py first.
"""

from __future__ import annotations

import argparse
import gc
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

TOPICS = [
    "human resources", "IT support", "finance", "hospital administration", "schools", "legal",
    "construction", "retail", "marketing", "logistics", "scientific research",
    "local government", "property management", "hotels", "charities", "manufacturing",
    "insurance", "energy", "public transport", "customer support",
]  # fmt: skip
DOCUMENTS = [
    "an internal memo", "an email to staff", "a company policy", "a press release",
    "a project update", "meeting notes",
]  # fmt: skip
SHOTS = 8  # example pairs shown in each prompt
PER_PROMPT = 5  # new pairs asked for in each
CACHE_LIMIT_GB = 2


def load_m07_train():
    """M7's train.py, as a library: MLX checks, peak memory, the tiny model, plain errors."""
    spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outputs_dir() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m09"


def model_dir(args) -> Path:
    if args.model_dir:
        return Path(args.model_dir)
    return outputs_dir().parent / "m08" / "qwen7b-4bit"


def prompt_text(rng: random.Random, train: list[dict]) -> str:
    topic, document = rng.choice(TOPICS), rng.choice(DOCUMENTS)
    shots = "\n".join(json.dumps(s, ensure_ascii=False) for s in rng.sample(train, SHOTS))
    return (
        f"Here are examples of jargon sentences and their plain rewrites:\n{shots}\n\n"
        f"Write {PER_PROMPT} new, different examples in exactly the same style: a jargon sentence "
        f"from {document} about {topic}, and a rewrite like the ones above: short, direct, "
        "everyday words, no jargon, about four fifths as long.\n"
        f"Reply with {PER_PROMPT} lines only, one JSON object per line with the keys jargon and "
        "plain."
    )


def as_raw_line(line: str) -> str:
    """One line the model wrote, in the raw dump's format."""
    try:
        data = json.loads(line)
    except ValueError:
        return line
    if not isinstance(data, dict):
        return line
    return json.dumps(data | {"source": "synthetic", "license": "CC-BY-4.0"}, ensure_ascii=False)


def run(args) -> dict:
    import mlx.core as mx
    from mlx_lm import batch_generate, load
    from mlx_lm.sample_utils import make_sampler

    m7 = load_m07_train()
    train = [json.loads(line) for line in (M5_DATA / "train.jsonl").open()]
    rng = random.Random(args.seed)
    if args.tiny:
        sys.path.insert(0, str(M7_DIR))
        from tiny_models import save_tiny_mlx_model

        folder = outputs_dir() / "tiny_model"
        if not (folder / "model.safetensors").exists():
            save_tiny_mlx_model(folder)
        args.prompts = min(args.prompts, 4)
    else:
        folder = model_dir(args)
        if not (folder / "config.json").exists():
            raise FileNotFoundError(folder)
    model, tok = load(str(folder))
    prompts = []
    for _ in range(args.prompts):
        text = prompt_text(rng, train)
        if args.tiny:  # the tiny model has no chat template: a few of its own token ids will do
            prompts.append([rng.randrange(2, 100) for _ in range(8)])
        else:
            messages = [{"role": "user", "content": text}]
            prompts.append(tok.apply_chat_template(messages, add_generation_prompt=True))
    print(
        f"Asking {'the tiny model' if args.tiny else 'your 4-bit 7B model'} for "
        f"{args.prompts * PER_PROMPT} pairs ({args.prompts} prompts, {PER_PROMPT} each)...",
        flush=True,
    )
    # MLX keeps freed memory in a cache to reuse it; while generating that cache can grow to
    # tens of GB. A cap keeps the whole run near the memory the model and its work really need.
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    start = time.perf_counter()
    result = batch_generate(
        model,
        tok,
        prompts,
        max_tokens=24 if args.tiny else 450,
        sampler=make_sampler(temp=0.8, top_p=0.95),
        completion_batch_size=32,
    )
    seconds = time.perf_counter() - start
    lines = [line.strip() for text in result.texts for line in text.splitlines() if line.strip()]
    raw = [as_raw_line(line) for line in lines]
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "synthetic_raw.jsonl").write_text("".join(line + "\n" for line in raw))
    summary = {
        "prompts": args.prompts,
        "lines": len(raw),
        "json_lines": sum(line != orig for line, orig in zip(raw, lines, strict=True)),
        "seconds": round(seconds, 1),
        "peak_mem_gb": round(m7.process_peak_gb(), 2),
        "model_dir": str(folder.resolve()),
        "seed": args.seed,
        "tiny": args.tiny,
    }
    (out / "generate.json").write_text(json.dumps(summary, indent=2) + "\n")
    del model
    gc.collect()
    mx.clear_cache()
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--prompts", type=int, default=120, help="how many prompts (5 pairs each)")
    ap.add_argument("--model-dir", help="a model folder (default: M8's outputs/m08/qwen7b-4bit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    args = ap.parse_args()
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("generate.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    try:
        s = run(args)
    except FileNotFoundError as e:
        print(f"No 4-bit model at {e}. Run M8's prepare.py first:")
        print("  uv run python modules/m08_qlora/prepare.py")
        return 1
    except Exception as e:
        return m7.explain(e, model="your M8 4-bit model", size="about 15 GB for M8's prepare.py")
    print(
        f"\nThe model wrote {s['lines']} lines in {s['seconds']:.0f}s ({s['json_lines']} of them "
        f"JSON), peak {s['peak_mem_gb']:.1f} GB. Saved to {outputs_dir() / 'synthetic_raw.jsonl'}."
        "\nOpen it and read a few: would you train on them? Next: uv run python "
        "modules/m09_data/build.py"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
