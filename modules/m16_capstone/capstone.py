"""M16: take a task from data to a served model, with your code from M7 to M16.

    uv run python modules/m16_capstone/capstone.py                 # the guided task (expenses)
    uv run python modules/m16_capstone/capstone.py --task DIR      # your own task folder
    uv run python modules/m16_capstone/capstone.py --tiny          # a quick dry run (no real model)

In order:
  1. check   every gold record checked with your check_record; the test set checked for
             leakage into each training file with your leakage
  2. card    the dataset card: outputs/m16/<task>/dataset_card.md
  3. train   one LoRA run per training file (Qwen2.5-1.5B-Instruct; your M7 mlx_lora_config,
             your M10 assistant_mask and pack, your M16 target), each in its own process
  4. score   the base model and every run on the test notes: your parse_record, check_record,
             field_matches and by_slice, with your M11 bootstrap intervals
  5. export  the shipped run merged and written as a GGUF file with your M14 code, then Q4_K_M
  6. serve   that file in llama-server, asked through your M15 code: plain, then with the JSON
             schema forced
  7. report  report.md and run.json, and writeup.md for you to fill in

Each step is reused next time when nothing it depends on changed, so a second run takes
seconds. About 10 minutes the first time on the reference Mac; peak memory about 10 GB.
"""

from __future__ import annotations

import argparse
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
M10_DIR = ROOT / "modules" / "m10_sft"
M11_DIR = ROOT / "modules" / "m11_evaluation"
M14_DIR = ROOT / "modules" / "m14_export"
M15_DIR = ROOT / "modules" / "m15_serve"
for _d in (ROOT, MODULE_DIR, M7_DIR, M10_DIR, M14_DIR, M15_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import task as tasks  # noqa: E402  (this module's task.py)

from common.checkpoint import load_exercise  # noqa: E402

GUIDED = MODULE_DIR / "data" / "expenses"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
# The LoRA settings, the same for every run (measured on the reference Mac before the module
# was written: 200 steps take about 2 minutes).
LORA = {"rank": 8, "alpha": 16.0, "layers": 16, "lr": 1e-4, "steps": 200, "rows_per_step": 4,
        "max_len": 512, "seed": 0}  # fmt: skip
MAX_NEW = 120  # tokens a reply may have: a record is about 50
CACHE_LIMIT_GB = 2
TINY = {"steps": 4, "train": 24, "test": 6, "max_new": 8}


class MissingStep(Exception):
    """Something to do first; the message says what."""


class ExerciseError(Exception):
    """An exercise returned something the run can't use; the message says which."""


class StageFailed(Exception):
    """A step running in its own process stopped."""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_m07_train():
    return _load(M7_DIR / "train.py", "m07_train")


def load_m10_train():
    return _load(M10_DIR / "train.py", "m10_train")


def outputs_dir(name: str = "expenses") -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / "m16" / name


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exercises_sha256(module_dir: Path = MODULE_DIR) -> str:
    folder = module_dir / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return _sha((folder / "exercises.py").read_bytes())


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


# --- before anything loads: are the exercises written? ---


def _unwritten(module: str, fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        raise MissingStep(
            f"Your {module} {e} isn't written yet, and the capstone uses it. "
            f"Finish it (make check M={module[1:]}), then run this again."
        ) from e


def preflight(ex, schema: dict | None) -> None:
    """Call every M16 exercise once on something tiny, so an unwritten one stops us now."""
    record = {"vendor": "Uber", "amount": 5.0}
    got = _unwritten("M16", ex.target, record, ["vendor", "amount"])
    if not isinstance(got, str) or json.loads(got) != record:
        raise ExerciseError(f"target should return the record as JSON text, not {got!r:.80}")
    if _unwritten("M16", ex.parse_record, '{"a": 1}') != {"a": 1}:
        raise ExerciseError('parse_record(\'{"a": 1}\') should give {"a": 1} (exercise 2)')
    schema = schema or {"fields": [{"name": "a", "type": "number", "nullable": False}]}
    if not isinstance(_unwritten("M16", ex.check_record, {}, schema), list):
        raise ExerciseError("check_record should return a list of problems (exercise 3)")
    names = [f["name"] for f in schema["fields"]]
    gold = {f["name"]: None for f in schema["fields"]}
    got = _unwritten("M16", ex.field_matches, None, gold, schema)
    if not isinstance(got, dict) or sorted(got) != sorted(names):
        raise ExerciseError("field_matches should return {field: True/False} (exercise 4)")
    got = _unwritten("M16", ex.by_slice, [{"s": "a", "x": 1.0}], "s", "x")
    if not isinstance(got, dict) or "all" not in got:
        raise ExerciseError('by_slice should return {"all": ..., one entry per slice} (ex. 5)')
    got = _unwritten("M16", ex.leakage, ["a"], ["a"], set(), set())
    if not isinstance(got, dict) or {"exact", "normalised", "vendor_overlap"} - set(got):
        raise ExerciseError("leakage should return exact, normalised and vendor_overlap (ex. 6)")


def preflight_training(ex7, ex10) -> None:
    """The M7 and M10 exercises training uses."""
    cfg = _unwritten("M07", ex7.mlx_lora_config, 8, 16.0, TARGETS, 2)
    if not isinstance(cfg, dict) or "lora_parameters" not in cfg:
        raise ExerciseError("Your M7 mlx_lora_config should return a dict with lora_parameters")
    labels = _unwritten("M10", ex10.assistant_mask, [5, 2, 3, 6, 1], [2, 3], 1)
    if not isinstance(labels, list) or len(labels) != 5:
        raise ExerciseError("Your M10 assistant_mask should return one label per token")
    rows = _unwritten("M10", ex10.pack, [([5], [5]), ([6], [6])], 4)
    if not isinstance(rows, list) or [list(r[0]) for r in rows] != [[5, 6]]:
        raise ExerciseError("Your M10 pack should put two short examples in one row")


def preflight_scoring(ex11) -> None:
    got = _unwritten("M11", ex11.bootstrap_ci, [0.0, 1.0])
    if not isinstance(got, tuple | list) or len(got) != 2:
        raise ExerciseError("Your M11 bootstrap_ci should return (low, high)")
    _unwritten("M11", ex11.paired_difference, [0.0, 1.0], [0.0, 0.0])


# --- 1 and 2: the data check and the dataset card ---


def stage_check(ex, task) -> dict:
    check = tasks.check_data(ex, task)
    if not check["ok"]:
        raise MissingStep(
            f"The data check found {check['n_problems']} problem(s) in {task.folder}:\n  "
            + "\n  ".join(check["problems"])
            + "\nFix the data (or your check_record / leakage), then run this again."
        )
    return check


def stage_card(task, check: dict, out: Path) -> Path:
    path = out / "dataset_card.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(tasks.card_markdown(task, check), encoding="utf-8")
    return path


# --- 3: training ---


def reply_text(ex, task, gold) -> str:
    """What the model should write for a row: your target for a record, else the gold as text."""
    return ex.target(gold, task.keys) if task.schema else str(gold)


def chat(task, text: str, reply: str | None = None) -> list[dict]:
    messages = [{"role": "system", "content": task.system}, {"role": "user", "content": text}]
    return messages + ([{"role": "assistant", "content": reply}] if reply is not None else [])


def training_batches(ex10, text, chats: list[list[dict]], steps: int, seed: int):
    """Token ids and labels for every step: your assistant_mask, then your pack (M10)."""
    import mlx.core as mx

    examples = []
    for messages in chats:
        ids = text.chat_ids(messages)
        examples.append((ids, ex10.assistant_mask(ids, text.start_ids, text.end_id)))
    rows = ex10.pack(examples, LORA["max_len"])
    rng = random.Random(seed)
    order, batches = list(range(len(rows))), []
    per_step = LORA["rows_per_step"]
    while len(batches) < steps:
        rng.shuffle(order)
        for i in range(0, len(order), per_step):
            chunk = [rows[j] for j in order[i : i + per_step]]
            width = 32 * -(-max(len(r[0]) for r in chunk) // 32)
            ids = [list(r[0]) + [text.pad_id] * (width - len(r[0])) for r in chunk]
            labels = [list(r[1]) + [-100] * (width - len(r[1])) for r in chunk]
            batches.append((mx.array(ids), mx.array(labels)))
    label_tokens = sum(int((y != -100).sum()) for _, y in batches[:steps])
    return batches[:steps], {"examples": len(examples), "packed_rows": len(rows),
                             "label_tokens": label_tokens}  # fmt: skip


def model_path(task, tiny: bool) -> str:
    return str(load_m07_train().tiny_mlx_dir()) if tiny else task.base


def train_key(task, run: str, tiny: bool) -> str:
    """Everything a run depends on: its data, the task, the settings and the exercises used."""
    parts = [task.runs[run].read_bytes(), task.system.encode(), task.base.encode(),
             json.dumps(LORA, sort_keys=True).encode(), str(tiny).encode(),
             exercises_sha256().encode(), exercises_sha256(M7_DIR).encode(),
             exercises_sha256(M10_DIR).encode()]  # fmt: skip
    return _sha(b"\0".join(parts))


def train_stage(task, run: str, tiny: bool) -> None:
    """One LoRA run, in its own process: adapter/ and config.json in outputs/m16/<task>/<run>/."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner import trainer
    from mlx_lm.tuner.utils import linear_to_lora_layers

    m7, m10 = load_m07_train(), load_m10_train()
    ex, ex7, ex10 = load_exercise(MODULE_DIR), load_exercise(M7_DIR), load_exercise(M10_DIR)
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    data = tasks.rows(task.runs[run])
    steps = TINY["steps"] if tiny else LORA["steps"]
    if tiny:
        data = data[: TINY["train"]]
    model, tok = load(model_path(task, tiny))
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    chats = [chat(task, r["text"], reply_text(ex, task, r["gold"])) for r in data]
    batches, packing = training_batches(ex10, text, chats, steps, LORA["seed"])
    layers = len(model.layers) if tiny else min(LORA["layers"], len(model.layers))
    cfg = ex7.mlx_lora_config(LORA["rank"], LORA["alpha"], TARGETS, layers)
    m7.check_mlx_config(cfg, argparse.Namespace(r=LORA["rank"], alpha=LORA["alpha"]))
    model.freeze()
    mx.random.seed(LORA["seed"])
    linear_to_lora_layers(model, cfg["num_layers"], cfg["lora_parameters"])
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    out = outputs_dir(task.name) / run
    adapter = out / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapter_config.json").write_text(
        json.dumps({"fine_tune_type": "lora", **cfg}, indent=2) + "\n"
    )
    print(f"train {run}: {trainable:,} adapter numbers, {len(chats)} notes "
          f"({packing['packed_rows']} packed rows), {steps} steps", flush=True)  # fmt: skip

    def same_batches(**_):
        yield from batches

    start = time.perf_counter()
    trainer.train(
        model,
        m7.mlx_optimizer(argparse.Namespace(lr=LORA["lr"]), steps),
        train_dataset=batches,
        args=trainer.TrainingArgs(
            batch_size=LORA["rows_per_step"], iters=steps, steps_per_report=50,
            steps_per_eval=10**9, steps_per_save=10**9, max_seq_length=10**6,
            adapter_file=str(adapter / "adapters.safetensors"),
        ),
        loss=m7.mlx_loss,
        iterate_batches=same_batches,
    )  # fmt: skip
    save_json(out / "config.json", {
        "key": train_key(task, run, tiny), "run": run, "task": task.name,
        "base_model": "tiny" if tiny else task.base, "data": task.runs[run].name,
        "data_sha256": _sha(task.runs[run].read_bytes()), "system_prompt": task.system,
        "lora": {**LORA, "layers": layers, "targets": TARGETS}, "steps": steps,
        "trainable": int(trainable), **packing,
        "seconds": round(time.perf_counter() - start, 1),
        "peak_gb": round(m7.process_peak_gb(), 2), "tiny": tiny,
    })  # fmt: skip


def run_child(stage: str, task, tiny: bool, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, __file__, "--stage", stage, "--task", str(task.folder)]
    cmd += (extra or []) + (["--tiny"] if tiny else [])
    code = subprocess.run(cmd).returncode
    if code < 0:  # stopped by a signal: on a Mac that's almost always macOS freeing memory
        raise StageFailed(
            f"The {stage} step was stopped by macOS, most likely because the Mac ran out of "
            "memory. Close the lesson notebook and other big apps, then run capstone.py again."
        )
    if code != 0:
        raise StageFailed(f"The {stage} step stopped (see its message above).")


def train_run(task, run: str, tiny: bool, launch=run_child) -> dict:
    """A run's config.json, training it first unless the same run is already there."""
    out = outputs_dir(task.name) / run
    info = load_json(out / "config.json")
    if (info and info.get("key") == train_key(task, run, tiny)
            and (out / "adapter" / "adapters.safetensors").exists()):  # fmt: skip
        print(f"train {run}: reusing the adapter made last time (nothing it depends on changed)")
        return info
    launch("train", task, tiny, ["--run", run])
    return load_json(out / "config.json")


# --- 4: scoring ---


def score_key(task, which: str, tiny: bool) -> str:
    parts = [task.test.read_bytes(), task.system.encode(), task.base.encode(), str(tiny).encode(),
             (train_key(task, which, tiny) if which != "base" else "base").encode(),
             exercises_sha256(M7_DIR).encode()]  # fmt: skip
    return _sha(b"\0".join(parts))


def test_rows(task, tiny: bool) -> list[dict]:
    data = tasks.rows(task.test)
    return data[: TINY["test"]] if tiny else data


def score_stage(task, which: str, tiny: bool) -> None:
    """Greedy replies to every test note from one model, in its own process."""
    import mlx.core as mx
    from mlx_lm import load

    m7, m10 = load_m07_train(), load_m10_train()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    path = model_path(task, tiny)
    if which == "base":
        model, tok = load(path)
    else:
        loaded = load_exercise(M7_DIR).load_mlx_adapter(
            path, str(outputs_dir(task.name) / which / "adapter")
        )
        if not isinstance(loaded, tuple) or len(loaded) != 2:
            raise ExerciseError("Your M7 load_mlx_adapter should return (model, tokenizer).")
        model, tok = loaded
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    data = test_rows(task, tiny)
    prompts = [text.prompt_ids(chat(task, r["text"])) for r in data]
    start = time.perf_counter()
    replies = m10.generate(model, text, prompts, TINY["max_new"] if tiny else MAX_NEW)
    save_json(outputs_dir(task.name) / f"{which}.replies.json", {
        "key": score_key(task, which, tiny), "which": which,
        "replies": [r["text"] for r in replies], "stopped": [r["stopped"] for r in replies],
        "seconds": round(time.perf_counter() - start, 1),
        "peak_gb": round(m7.process_peak_gb(), 2),
    })  # fmt: skip


def model_replies(task, which: str, tiny: bool, launch=run_child) -> dict:
    path = outputs_dir(task.name) / f"{which}.replies.json"
    saved = load_json(path)
    if saved and saved.get("key") == score_key(task, which, tiny):
        print(f"score {which}: reusing the replies from last time")
        return saved
    launch("score", task, tiny, ["--which", which])
    return load_json(path)


def interval(ex11, values: list[float]) -> dict:
    low, high = ex11.bootstrap_ci(values)
    return {"value": round(sum(values) / len(values), 4), "low": round(float(low), 4),
            "high": round(float(high), 4)}  # fmt: skip


def paired(ex11, a: list[float], b: list[float]) -> dict:
    d = ex11.paired_difference(a, b)
    return {k: (bool(v) if k == "excludes_zero" else round(float(v), 4)) for k, v in d.items()}


def compare(ex11, task, scores: dict) -> dict:
    """Intervals for every model, and paired differences: each run vs base, and run vs run."""
    models = {}
    for name, s in scores.items():
        rows = s["rows"]
        m = {"exact": interval(ex11, [r["exact"] for r in rows])}
        if s["valid_rate"] is not None:
            m["valid"] = interval(ex11, [r["valid"] for r in rows])
        m["fields"] = {k: round(v, 4) for k, v in s["fields"].items()}
        if s["slices"]:
            m["slices"] = {k: {sl: round(v, 4) for sl, v in d.items()}
                           for k, d in s["slices"].items()}  # fmt: skip
        models[name] = m
    exact = {n: [r["exact"] for r in s["rows"]] for n, s in scores.items()}
    diffs = {f"{run} - base": paired(ex11, exact[run], exact["base"]) for run in task.runs}
    runs = list(task.runs)
    for a, b in zip(runs[1:], runs[:-1], strict=False):
        diffs[f"{a} - {b}"] = paired(ex11, exact[a], exact[b])
    return {"models": models, "differences": diffs}


# --- the command line ---


def child(args) -> int:
    """A heavy step in its own process (capstone.py starts these itself)."""
    task = tasks.load_task(args.task)
    if args.stage == "train":
        train_stage(task, args.run, args.tiny)
    elif args.stage == "score":
        score_stage(task, args.which, args.tiny)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default=str(GUIDED), help="a task folder (default: the guided one)")
    ap.add_argument("--tiny", action="store_true", help="a quick dry run with a tiny model")
    ap.add_argument("--stage", choices=["train", "score"], help=argparse.SUPPRESS)
    ap.add_argument("--run", help=argparse.SUPPRESS)
    ap.add_argument("--which", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.stage:
        return child(args)
    raise SystemExit("not yet")


if __name__ == "__main__":
    sys.exit(main())
