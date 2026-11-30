"""Train M7's 1.5B LoRA on your M9 dataset, exactly as M7 did on M5's. About 2 minutes.

    uv run python modules/m09_data/train.py          # after build.py
    uv run python modules/m09_data/train.py --tiny   # a tiny random model, seconds

The same model (Qwen2.5-1.5B-Instruct), adapters (rank 8, alpha 16, q/k/v/o), learning rate and
number of steps (100) as your M7 mlx run: only the training data is different. So the two runs
side by side show what your data did. Held-out loss on the val set and chrF on the test set, both
M5's, as in M5 to M8. Writes outputs/m09/run.json.

Uses your M5 exercises for the batches and your M7 ones for the adapter, as M7's train.py does.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M7_DIR = ROOT / "modules" / "m07_lora_tools"
STEPS = 100  # M7's run: 400 pairs, batch 8, 2 epochs


class MissingStep(Exception):
    """An earlier step hasn't been run."""


def load_m07_train():
    spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def outputs_dir() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m09"


def training_pairs(folder: Path) -> list[dict]:
    """train.jsonl's chats, back to the jargon/plain pairs M7's training code takes."""
    f = folder / "train.jsonl"
    if not f.exists() or not (folder / "build.json").exists():
        raise MissingStep("Run build.py first: uv run python modules/m09_data/build.py")
    pairs = []
    for line in f.read_text().splitlines():
        msgs = json.loads(line)["messages"]
        pairs.append({"jargon": msgs[-2]["content"], "plain": msgs[-1]["content"]})
    return pairs


def m7_run() -> dict | None:
    f = outputs_dir().parent / "m07" / "mlx" / "run.json"
    try:
        s = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    return None if s.get("tiny") else s


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    args = ap.parse_args()
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("train.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    # M7's settings, so the only difference from your M7 run is the data
    m7_args = argparse.Namespace(
        tool="mlx", tiny=args.tiny, epochs=2, batch=8, lr=2e-4, r=8, alpha=16.0, max_len=160,
        seed=0,
    )  # fmt: skip
    out = outputs_dir()
    try:
        pairs = training_pairs(out)
        build = json.loads((out / "build.json").read_text())
        s = m7.run_tool("mlx", m7_args, pairs, out, None if args.tiny else STEPS)
    except MissingStep as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"This run uses your M5 and M7 exercises, and {e} isn't written yet.")
        print(f"{m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e)

    s["m07_exercises_sha256"] = s.pop("exercises_sha256")
    s["m07_used_solutions"] = s.pop("used_solutions")
    s |= {
        "train_examples": len(pairs),
        "synthetic_in_train": build.get("synthetic_kept"),
        "train_sha256": hashlib.sha256((out / "train.jsonl").read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")

    before = m7_run()
    print(f"\n{'':<28}{'M7 (400 pairs)':>16}{f'M9 ({len(pairs)} pairs)':>18}")
    rows = [
        ("held-out loss, after", "heldout_after", "{:.3f}"),
        ("test chrF, after", None, "{:.1f}"),
        ("training steps", "steps", "{}"),
        ("peak memory (GB)", "peak_mem_gb", "{:.1f}"),
    ]
    for label, key, fmt in rows:
        if key is None:
            m7v = before["tuned"]["chrf"] if before else None
            m9v = s["tuned"]["chrf"]
        else:
            m7v = before[key] if before else None
            m9v = s[key]
        left = fmt.format(m7v) if m7v is not None else "(no M7 run)"
        print(f"{label:<28}{left:>16}{fmt.format(m9v):>18}")
    print(
        f"\nHeld-out loss {s['heldout_before']:.3f} -> {s['heldout_after']:.3f}, "
        f"{s['seconds']:.0f}s of training, peak {s['peak_mem_gb']:.1f} GB. "
        "Lower is better, and it's the same exam as M7's: did your data help?"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
