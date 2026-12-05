"""M17: teach a small vision-language model to read receipts, with your M17 exercises.

    uv run python modules/m17_vision_language/train.py              # about 4 minutes, about 4 GB
    uv run python modules/m17_vision_language/train.py --tiles      # stretch: tiled images
    uv run python modules/m17_vision_language/train.py --connector  # stretch: train the projector
    uv run python modules/m17_vision_language/train.py --tiny       # a quick dry run, no model

In order:
  1. draw the receipts from M16's expense records (600 to train on, 100 to test on), once
  2. ask SmolVLM-500M-Instruct to read the 100 test receipts, as it comes
  3. train a LoRA adapter on the 600 (your vlm_messages, answer_labels and lora_target_regex)
  4. ask the tuned model to read the 100 test receipts, then load the saved adapter again and
     check it gives the same replies
  5. score both with the same rules as M16, with M11's intervals: report.md and run.json

Steps 2 and 3-4 each run in their own process and are reused next time when nothing they
depend on changed. SmolVLM-500M-Instruct (about 1 GB) downloads the first time.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M7_DIR = ROOT / "modules" / "m07_lora_tools"
for _d in (ROOT, MODULE_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import receipts  # noqa: E402
import score  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"
END = "<end_of_utterance>"  # SmolVLM's end of a reply
SETTINGS = {"rank": 8, "alpha": 16, "dropout": 0.0, "lr": 2e-4, "seed": 0, "max_new": 120}
VARIANTS = {  # name: (tiled images?, the parts LoRA trains)
    "default": (False, ["text"]),
    "tiles": (True, ["text"]),
    "connector": (False, ["text", "connector"]),
}
SMOL = {"longest_edge": 2048, "tile": 512, "tokens_per_tile": 64}  # SmolVLM's processor
TINY_MAX_NEW = 8


class MissingStep(Exception):
    """Something to do first; the message says what."""


class ExerciseError(Exception):
    """An exercise returned or raised something the run can't use; the message says which."""


class StageFailed(Exception):
    """A step running in its own process stopped."""


def outputs_dir(tiny: bool = False) -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / (
        "m17-tiny" if tiny else "m17"
    )


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256((folder / "exercises.py").read_bytes()).hexdigest()


def load_m07_train():
    spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def peak_gb() -> float:
    try:
        return round(load_m07_train().process_peak_gb(), 2)
    except Exception:  # the measurement is a nicety: never let it stop a run
        return 0.0


# --- before anything loads: are the exercises written, and do they work? ---


def _try(name: str, number: int, fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        raise MissingStep(f"{e} isn't written yet. Finish it (make check M=17), then run this "
                          "again.") from e  # fmt: skip
    except Exception as e:  # anything a learner's code can raise
        raise ExerciseError(f"Your {name} (exercise {number}) raised {type(e).__name__}: {e}. "
                            "make check M=17 shows which test it fails.") from e  # fmt: skip


def preflight(ex, variant: str = "default") -> None:
    """Call every exercise once on something small, with what this run will give it, so a
    problem stops us before the model loads."""
    split, parts = VARIANTS[variant]
    for name, number, args in [
        ("patches", 1, (512, 16)),
        ("pixel_shuffle_shape", 2, (1024, 768, 4)),
        ("image_tokens", 3, (384, 512, 2048, 512, 64, split)),
    ]:
        _try(name, number, getattr(ex, name), *args)
    msgs = _try("vlm_messages", 4, ex.vlm_messages, "Read it.")
    if not (isinstance(msgs, list) and msgs and isinstance(msgs[0].get("content"), list)):
        raise ExerciseError(f"vlm_messages should return a list of one message, not {msgs!r:.80}")
    labels = _try("answer_labels", 5, ex.answer_labels, [7, 8, 9, 10], 2)
    if labels != [-100, -100, 9, 10]:
        raise ExerciseError(f"answer_labels([7, 8, 9, 10], 2) should be [-100, -100, 9, 10], "
                            f"not {labels!r}")  # fmt: skip
    _try("lora_target_regex", 6, ex.lora_target_regex, parts)


# --- the model ---


def _from_pretrained():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL)
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16)
    return model.to("mps"), processor


def load_model(tiny: bool, answers: dict | None = None):
    """(model, processor): SmolVLM on the Mac's GPU, or the tiny fake."""
    if tiny:
        import fake_vlm

        return fake_vlm.load(answers or {})
    try:
        return _from_pretrained()
    except OSError as e:
        raise MissingStep(
            f"Couldn't load {MODEL} (about 1 GB, downloaded the first time). Check the internet "
            "connection and the disk space, then run train.py again."
        ) from e


def tiny_answers(info: dict) -> dict:
    """For --tiny: the right reply for each test picture (the fake model reads from this)."""
    import fake_vlm
    from PIL import Image

    return {fake_vlm.picture_key(Image.open(r["image"]).convert("RGB")): score.target(r["gold"])
            for r in info["test"]}  # fmt: skip


def check_targets(model, regex: str) -> list[str]:
    """The layers your regex picks; stop if it picks none, or any of the vision encoder."""
    import re

    import torch

    names = [n for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)]
    picked = [n for n in names if re.fullmatch(regex, n)]
    if not picked:
        raise ExerciseError(f"Your lora_target_regex (exercise 6) matched no layer: {regex!r}. "
                            f"Layer names look like {names[-3]!r}.")  # fmt: skip
    vision = [n for n in picked if "vision_model" in n]
    if vision:
        raise ExerciseError(
            f"Your lora_target_regex (exercise 6) also picks the vision encoder (e.g. "
            f"{vision[0]!r}); the text pattern must say text_model."
        )
    return picked


def encode(ex, processor, image, split: bool, answer: str | None = None):
    """The model's inputs for one receipt, with your vlm_messages (and answer_labels, when
    an answer is given)."""
    prompt = processor.apply_chat_template(ex.vlm_messages(score.INSTRUCTION),
                                           add_generation_prompt=True)  # fmt: skip
    kw = {"do_image_splitting": split}
    if answer is None:
        return processor(text=prompt, images=[image], return_tensors="pt", **kw)
    import torch

    n_prompt = processor(text=prompt, images=[image], return_tensors="pt", **kw)["input_ids"]
    full = processor(text=prompt + answer + END, images=[image], return_tensors="pt", **kw)
    labels = ex.answer_labels(full["input_ids"][0].tolist(), n_prompt.shape[1])
    full["labels"] = torch.tensor([labels])
    return full


def read_all(ex, model, processor, rows, split: bool, tiny: bool) -> list[str]:
    """Greedy replies to every test receipt."""
    import torch
    from PIL import Image

    device = "cpu" if tiny else "mps"
    replies = []
    for r in rows:
        inputs = encode(ex, processor, Image.open(r["image"]).convert("RGB"), split).to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=TINY_MAX_NEW if tiny else
                                 SETTINGS["max_new"], do_sample=False)  # fmt: skip
        replies.append(processor.decode(out[0][inputs["input_ids"].shape[1] :],
                                        skip_special_tokens=True).strip())  # fmt: skip
    return replies


# --- the keys: what each step depends on ---


def _probe(ex) -> dict:
    return {"messages": ex.vlm_messages(score.INSTRUCTION),
            "labels": ex.answer_labels(list(range(10)), 4)}  # fmt: skip


def base_key(ex, tiny: bool, split: bool) -> str:
    parts = [receipts.key(tiny), MODEL, str(split), json.dumps(_probe(ex)["messages"])]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def train_key(ex, variant: str, tiny: bool) -> str:
    split, parts = VARIANTS[variant]
    blob = [receipts.key(tiny), MODEL, variant, json.dumps(SETTINGS, sort_keys=True),
            json.dumps(_probe(ex)), ex.lora_target_regex(parts)]  # fmt: skip
    return hashlib.sha256("\0".join(blob).encode()).hexdigest()[:16]


# --- the steps, each in its own process ---


def stage_base(tiny: bool, split: bool) -> None:
    ex = load_exercise(MODULE_DIR)
    info = receipts.make(outputs_dir(tiny) / "receipts", tiny)
    model, processor = load_model(tiny, tiny_answers(info) if tiny else None)
    model.eval()
    start = time.perf_counter()
    replies = read_all(ex, model, processor, info["test"], split, tiny)
    score.save(outputs_dir(tiny) / f"base{'-tiles' if split else ''}.replies.json", {
        "key": base_key(ex, tiny, split), "replies": replies,
        "seconds": round(time.perf_counter() - start, 1), "peak_gb": peak_gb(),
    })  # fmt: skip


def stage_train(variant: str, tiny: bool) -> None:
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from PIL import Image

    ex = load_exercise(MODULE_DIR)
    split, parts = VARIANTS[variant]
    out = outputs_dir(tiny) / variant
    info = receipts.make(outputs_dir(tiny) / "receipts", tiny)
    answers = tiny_answers(info) if tiny else None
    model, processor = load_model(tiny, answers)
    regex = ex.lora_target_regex(parts)
    targets = check_targets(model, regex)
    torch.manual_seed(SETTINGS["seed"])
    config = LoraConfig(r=SETTINGS["rank"], lora_alpha=SETTINGS["alpha"],
                        lora_dropout=SETTINGS["dropout"], target_modules=regex)  # fmt: skip
    model = get_peft_model(model, config)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SETTINGS["lr"])
    device = "cpu" if tiny else "mps"
    rows = info["train"][:]
    random.Random(SETTINGS["seed"]).shuffle(rows)
    print(f"train {variant}: {trainable:,} adapter numbers ({100 * trainable / total:.2f}%) in "
          f"{len(targets)} layers, {len(rows)} receipts, one pass", flush=True)  # fmt: skip
    model.train()
    start, losses = time.perf_counter(), []
    for step, r in enumerate(rows):
        batch = encode(ex, processor, Image.open(r["image"]).convert("RGB"), split,
                       score.target(r["gold"])).to(device)  # fmt: skip
        loss = model(**batch).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach()))
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {losses[-1]:.3f}  {time.perf_counter() - start:.0f}s",
                  flush=True)  # fmt: skip
    seconds = round(time.perf_counter() - start, 1)
    model.save_pretrained(out / "adapter")
    model.eval()
    replies = read_all(ex, model, processor, info["test"], split, tiny)
    del model, opt
    gc.collect()
    print(f"train {variant}: loading the saved adapter again", flush=True)
    base, processor = load_model(tiny, answers)
    reloaded = PeftModel.from_pretrained(base, str(out / "adapter")).to(device)
    reloaded.eval()
    again = read_all(ex, reloaded, processor, info["test"], split, tiny)
    score.save(out / "replies.json", {"key": train_key(ex, variant, tiny), "replies": replies,
                                      "reloaded": again})  # fmt: skip
    score.save(out / "config.json", {
        "key": train_key(ex, variant, tiny), "variant": variant, "model": "tiny" if tiny else MODEL,
        "tiled": split, "parts": parts, "target_regex": regex, "layers": len(targets),
        "trainable": trainable, "trainable_pct": round(100 * trainable / total, 3),
        **SETTINGS, "steps": len(rows), "train_seconds": seconds,
        "loss_first": round(losses[0], 4),
        "loss_last_50": round(sum(losses[-50:]) / len(losses[-50:]), 4),
        "peak_gb": peak_gb(), "tiny": tiny,
    })  # fmt: skip


def run_child(stage: str, tiny: bool, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, __file__, "--stage", stage, *(extra or [])] + (
        ["--tiny"] if tiny else []
    )
    code = subprocess.run(cmd).returncode
    if code < 0:
        raise StageFailed(
            f"The {stage} step was stopped by macOS, most likely for memory. Close the lesson "
            "notebook and other big apps, then run train.py again."
        )
    if code != 0:
        raise StageFailed(f"The {stage} step stopped (see its message above).")


def base_replies(tiny: bool, split: bool, launch=run_child) -> dict:
    ex = load_exercise(MODULE_DIR)
    path = outputs_dir(tiny) / f"base{'-tiles' if split else ''}.replies.json"
    saved = json.loads(path.read_text()) if path.exists() else None
    if saved and saved.get("key") == base_key(ex, tiny, split):
        print("2. reusing the base model's replies from last time")
        return saved
    launch("base", tiny, ["--tiles"] if split else [])
    return json.loads(path.read_text())


def variant_run(variant: str, tiny: bool, launch=run_child) -> tuple[dict, dict]:
    ex = load_exercise(MODULE_DIR)
    out = outputs_dir(tiny) / variant
    paths = (out / "config.json", out / "replies.json")
    if all(p.exists() for p in paths):
        config, replies = (json.loads(p.read_text()) for p in paths)
        if config.get("key") == replies.get("key") == train_key(ex, variant, tiny):
            print(
                f"3. reusing the {variant} adapter from last time (nothing it depends on changed)"
            )
            return config, replies
    launch("train", tiny, ["--variant", variant])
    return tuple(json.loads(p.read_text()) for p in paths)


# --- the report ---


def pct(x) -> str:
    return f"{100 * x:.0f}%"


def markdown(run: dict) -> str:
    c = run["compare"]
    out = [f"# M17 report: reading receipts ({run['variant']})", "",
           f"{run['model']}; {run['n_test']} test receipts; {run['image_tokens']} image tokens "
           f"per receipt ({'tiled' if run['tiled'] else 'one 512×512 image'}); LoRA on "
           f"{', '.join(run['parts'])}.", "",
           "| model | valid | every field right (95% interval) | " + " | ".join(score.KEYS) + " |",
           "|---|---|---|" + "---|" * len(score.KEYS)]  # fmt: skip
    for name in ("base", "tuned"):
        s, e = run["scores"][name], c[name]
        out.append(f"| {name} | {pct(s['valid_rate'])} | {pct(e['value'])} ({pct(e['low'])} to "
                   f"{pct(e['high'])}) | " + " | ".join(pct(s["fields"][k]) for k in score.KEYS)
                   + " |")  # fmt: skip
    d = c["tuned - base"]
    out += ["", f"Tuned − base: {100 * d['diff']:+.1f} points ({100 * d['low']:+.1f} to "
            f"{100 * d['high']:+.1f}), {'sure' if d['excludes_zero'] else 'could be noise'}.", "",
            "By slice (every field right): " + ", ".join(
                f"{k} base {pct(run['scores']['base']['slices']['exact'][k])} → tuned "
                f"{pct(run['scores']['tuned']['slices']['exact'][k])}"
                for k in ("dated", "undated")) + ".", "",
            f"Training: {run['train_seconds']:.0f} s, {run['trainable']:,} adapter numbers; peak "
            f"{run['peak_gb']:.1f} GB. The saved adapter, loaded again, gave the same reply for "
            f"{pct(run['reload_same'])} of the receipts."]  # fmt: skip
    return "\n".join(out) + "\n"


def run(args) -> dict:
    ex = load_exercise(MODULE_DIR)
    preflight(ex, args.variant)
    tiny, variant = args.tiny, args.variant
    split, parts = VARIANTS[variant]
    start = time.perf_counter()
    print("1. drawing the receipts (once)", flush=True)
    info = receipts.make(outputs_dir(tiny) / "receipts", tiny)
    print(f"2. {MODEL if not tiny else 'the tiny model'} reads {len(info['test'])} test receipts",
          flush=True)  # fmt: skip
    base = base_replies(tiny, split)
    print(f"3. training ({variant}) and 4. reading again", flush=True)
    config, tuned = variant_run(variant, tiny)
    rows = info["test"]
    scores = {
        "base": score.score(base["replies"], rows),
        "tuned": score.score(tuned["replies"], rows),
    }
    exact = {k: [r["exact"] for r in s["rows"]] for k, s in scores.items()}
    same = sum(a == b for a, b in zip(tuned["replies"], tuned["reloaded"], strict=True)) / len(rows)
    tokens = ex.image_tokens(*receipts.SIZE, SMOL["longest_edge"], SMOL["tile"],
                             SMOL["tokens_per_tile"], split)  # fmt: skip
    return {
        "variant": variant, "model": "tiny" if tiny else MODEL, "tiled": split, "parts": parts,
        "n_test": len(rows), "n_train": len(info["train"]), "image_tokens": tokens,
        "scores": {k: {kk: v for kk, v in s.items() if kk != "rows"} for k, s in scores.items()},
        "compare": {"base": score.interval(exact["base"]), "tuned": score.interval(exact["tuned"]),
                    "tuned - base": score.paired(exact["tuned"], exact["base"])},
        "exact_base": scores["base"]["exact_rate"], "exact_tuned": scores["tuned"]["exact_rate"],
        "valid_tuned": scores["tuned"]["valid_rate"], "reload_same": round(same, 4),
        "train_seconds": config["train_seconds"], "trainable": config["trainable"],
        "peak_gb": max(config["peak_gb"], base["peak_gb"]),
        "seconds": round(time.perf_counter() - start, 1), "tiny": tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(), "receipts_key": info["key"],
        "examples": [{"image": r["image"], "gold": r["gold"], "slice": r["slice"],
                      "base": base["replies"][i], "tuned": tuned["replies"][i]}
                     for i, r in enumerate(rows[:6])],
        "misses": [{"image": r["image"], "gold": r["gold"], "slice": r["slice"],
                    "tuned": tuned["replies"][i]}
                   for i, r in enumerate(rows) if scores["tuned"]["rows"][i]["exact"] < 1][:8],
    }  # fmt: skip


def finish(run: dict) -> None:
    folder = outputs_dir(run["tiny"])
    if run["variant"] != "default":
        folder = folder / run["variant"]
    report = markdown(run)
    (folder / "report.md").write_text(report, encoding="utf-8")
    score.save(folder / "run.json", run)
    print("\n" + report)
    print(f"Wrote {folder}/run.json and report.md. Next: make check M=17")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a quick dry run with a tiny fake model")
    ap.add_argument("--tiles", action="store_true", help="stretch: tiled images (~9 min, ~14 GB)")
    ap.add_argument("--connector", action="store_true", help="stretch: train the projector too")
    ap.add_argument("--stage", choices=["base", "train"], help=argparse.SUPPRESS)
    ap.add_argument("--variant", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.stage:  # a step in its own process: a plain message, not a traceback
        try:
            if args.stage == "base":
                stage_base(args.tiny, args.tiles)
            else:
                stage_train(args.variant, args.tiny)
        except (MissingStep, ExerciseError) as e:
            print(f"\n{e}")
            return 1
        return 0
    args.variant = "tiles" if args.tiles else "connector" if args.connector else "default"
    try:
        finish(run(args))
    except (MissingStep, ExerciseError, StageFailed) as e:
        print(f"\n{e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
