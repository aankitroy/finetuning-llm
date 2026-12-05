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
  5. export  the shipped run merged and written as a GGUF file with your M14 code, then
             llama-quantize to Q4_K_M and Q8_0
  6. serve   each file in llama-server, asked through your M15 code: plain, then with the JSON
             schema forced; the smallest file that gives the same records as MLX is shipped
  7. report  report.md and run.json, and writeup.md for you to fill in

Each step is reused next time when nothing it depends on changed, so a second run is quicker
(serving still runs). On the reference Mac: about 11 minutes the first time, about 11 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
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
SERVE = {"context": 4096, "parallel": 4}  # 4 slots of 1024 tokens: a note and its reply fit
AGREE_MIN = 0.90  # the shipped file and MLX give the same record at least this often
QUANTS = {"q4_k_m": "Q4_K_M", "q8_0": "Q8_0"}  # smallest first: ship the first that agrees
FORCED_MIN = 1.0  # with the schema forced, every reply must be a valid record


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
    """Everything a run depends on: its data, the task, the settings, the replies your target
    makes from the data (not the rest of your M16 exercises), and your M7 and M10 code."""
    ex = load_exercise(MODULE_DIR)
    targets = [reply_text(ex, task, r["gold"]) for r in tasks.rows(task.runs[run])]
    parts = [task.runs[run].read_bytes(), task.system.encode(), task.base.encode(),
             json.dumps(LORA, sort_keys=True).encode(), str(tiny).encode(),
             json.dumps(targets, ensure_ascii=False).encode(),
             exercises_sha256(M7_DIR).encode(), exercises_sha256(M10_DIR).encode()]  # fmt: skip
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


# --- 5: export, with your M14 code ---


def load_m14_export():
    return _load(M14_DIR / "export.py", "m14_export")


def gguf_name(task, kind: str) -> str:
    return f"{task.name}-{kind}.gguf"


def export_key(task, tiny: bool) -> str:
    parts = [train_key(task, task.ship, tiny), exercises_sha256(M14_DIR), task.base, str(tiny)]
    return _sha("\0".join(parts).encode())


def source_files(task, tiny: bool) -> Path:
    """The base model's config.json and tokenizer files."""
    if tiny:
        return load_m07_train().tiny_mlx_dir()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(task.base, allow_patterns=["*.json", "merges.txt", "vocab.json"]))


def export_stage(task, tiny: bool) -> None:
    """The shipped run merged into the base weights with your M14 merge_lora, written with your
    M14 exercises, then llama-quantize to Q4_K_M and Q8_0 (a tiny run stops at the F16 file)."""
    import gguf_file
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    m7, export = load_m07_train(), load_m14_export()
    ex14 = load_exercise(M14_DIR)
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    start = time.perf_counter()
    out = outputs_dir(task.name)
    model, _ = load(model_path(task, tiny))
    weights = dict(tree_flatten(model.parameters()))
    del model
    print(f"export: adding {task.ship}'s adapter with your M14 merge_lora", flush=True)
    changed = export.merge_into(ex14, weights, out / task.ship / "adapter")
    mx.eval(weights)
    src = source_files(task, tiny)
    config = json.loads((src / "config.json").read_text())
    vocab = None
    if not tiny:  # the tiny model's tokenizer isn't the kind llama.cpp reads
        vocab = ex14.build_vocab(json.loads((src / "tokenizer.json").read_text()),
                                 int(weights["model.embed_tokens.weight"].shape[0]))  # fmt: skip
    template = json.loads((src / "tokenizer_config.json").read_text()).get("chat_template")
    f16 = out / gguf_name(task, "f16")
    print(f"export: writing {f16.name} with your M14 exercises", flush=True)
    gguf_file.write_gguf(f16, export.to_gguf_tensors(ex14, weights), ex14.gguf_settings(config),
                         vocab, template, task.name)  # fmt: skip
    del weights
    files = {"f16": f16}
    if not tiny:
        files = {kind: out / gguf_name(task, kind) for kind in QUANTS}
        for kind, path in files.items():
            print(f"export: llama-quantize to {QUANTS[kind]} -> {path.name}", flush=True)
            done = subprocess.run(["llama-quantize", str(f16), str(path), QUANTS[kind]],
                                  capture_output=True, text=True)  # fmt: skip
            if done.returncode != 0:
                tail = "\n".join((done.stdout + done.stderr).splitlines()[-10:])
                raise SystemExit(f"llama-quantize failed:\n{tail}")
        f16.unlink()
    save_json(out / "export.json", {
        "key": export_key(task, tiny), "run": task.ship,
        "files": {kind: {"file": p.name, "bytes": p.stat().st_size, "sha256": _sha(p.read_bytes())}
                  for kind, p in files.items()},
        "n_merged": len(changed), "quantized": not tiny,
        "seconds": round(time.perf_counter() - start, 1),
        "peak_gb": round(m7.process_peak_gb(), 2),
    })  # fmt: skip


def export_file(task, tiny: bool, launch=run_child) -> dict:
    out = outputs_dir(task.name)
    info = load_json(out / "export.json")
    files = (info or {}).get("files") or {}
    if (info and info.get("key") == export_key(task, tiny) and files
            and all((out / f["file"]).exists() for f in files.values())):  # fmt: skip
        print("export: reusing the files made last time (nothing they depend on changed)")
        return info
    launch("export", task, tiny)
    return load_json(out / "export.json")


# --- 6: serve, with your M15 code ---


def make_server(task, file: str, tiny: bool, reply: str):
    import fake_server
    import gguf_file

    if tiny:
        return fake_server.FakeServer(reply=reply)
    out = outputs_dir(task.name)
    return gguf_file.Server(out / file, log=out / "llama-server.log",
                            context=SERVE["context"], parallel=SERVE["parallel"])  # fmt: skip


def servers_left() -> list[int]:
    """llama-server processes this run started and didn't stop (there should be none)."""
    if not shutil.which("pgrep"):
        return []
    found = subprocess.run(["pgrep", "-P", str(os.getpid()), "llama-server"],
                           capture_output=True, text=True).stdout  # fmt: skip
    return [int(x) for x in found.split()]


def ask_all(ex15, url: str, bodies: list[dict]) -> tuple[list[str], list[float]]:
    """Every request, four at a time (the server's slots), with your with_retries."""
    from concurrent.futures import ThreadPoolExecutor

    import client

    def one(body):
        start = time.perf_counter()
        r = ex15.with_retries(lambda: client.post_json(url, "/v1/chat/completions", body))
        return r["choices"][0]["message"]["content"], 1000 * (time.perf_counter() - start)

    with ThreadPoolExecutor(SERVE["parallel"]) as pool:
        done = list(pool.map(one, bodies))
    return [d[0] for d in done], [d[1] for d in done]


def agree(ex, task, a: str, b: str, gold) -> bool:
    """The same answer from the served file and from MLX: the same record (json_fields), or
    the same score against the row's gold, within 0.05 (your own scorer)."""
    if task.schema:
        return ex.parse_record(a) == ex.parse_record(b)
    return abs(float(task.score_fn(a, gold)) - float(task.score_fn(b, gold))) <= 0.05


def serve_stage(ex, ex15, task, file: str, mlx_replies: list[str], tiny: bool,
                after_plain=None) -> dict:  # fmt: skip
    """One file in llama-server: each test note plain, then (json_fields) with the schema forced."""
    data = test_rows(task, tiny)
    fake = reply_text(ex, task, data[0]["gold"]) if tiny else ""
    bodies = [ex15.chat_request(chat(task, r["text"]), MAX_NEW) for r in data]
    print(f"serve: {file} in {'a fake server' if tiny else 'llama-server'}", flush=True)
    with make_server(task, file, tiny, fake) as server:
        plain, ms = ask_all(ex15, server.url, bodies)
        if after_plain:
            after_plain()
        forced = None
        if task.schema:
            fmt = {
                "type": "json_schema",
                "json_schema": {"name": task.name, "schema": tasks.json_schema(task.schema)},
            }
            forced, _ = ask_all(ex15, server.url, [{**b, "response_format": fmt} for b in bodies])
    s_plain = tasks.score_replies(ex, task, plain, data)
    out = {"file": file, "n": len(data), "exact_plain": round(s_plain["exact_rate"], 4),
           "valid_plain": s_plain["valid_rate"],
           "agreement": round(sum(agree(ex, task, a, b, r["gold"]) for a, b, r
                                  in zip(plain, mlx_replies, data, strict=True)) / len(data), 4),
           "ms_per_note": round(sorted(ms)[len(ms) // 2], 1), "forced": None}  # fmt: skip
    if forced is not None:
        s_forced = tasks.score_replies(ex, task, forced, data)
        out["forced"] = {"valid": s_forced["valid_rate"], "exact": round(s_forced["exact_rate"], 4)}
    return out


def choose_file(served: dict) -> str:
    """The smallest file (QUANTS order) that gives the same record as MLX at least AGREE_MIN of
    the time and, with the schema forced, only valid records; else the largest one."""
    for kind, s in served.items():
        if s["agreement"] >= AGREE_MIN and (
            s["forced"] is None or s["forced"]["valid"] >= FORCED_MIN
        ):
            return kind
    return list(served)[-1]


# --- 7: the report ---


def worse_than_base(task, result: dict, margin: float = 0.02) -> list[str]:
    """Every slice where a run scores below the base model by more than margin."""
    base = result["models"]["base"].get("slices")
    if not base:
        return []
    lines = []
    for run in task.runs:
        slices = result["models"][run]["slices"]
        for score, by in slices.items():
            for name, value in by.items():
                was = base[score][name]
                if name != "all" and value < was - margin:
                    lines.append(f"{run} is worse than the base model on {score} for the "
                                 f"{name} slice: {value:.0%} vs {was:.0%}.")  # fmt: skip
    return lines


def pass_conditions(task, run: dict) -> dict[str, bool | None]:
    """The checkpoint's rules (None: doesn't apply to this task)."""
    diff = run["compare"]["differences"][f"{task.ship} - base"]
    serve = run["serve"]
    return {
        "data check passed, nothing leaked": run["check"]["ok"],
        f"{task.ship} beats the base model (interval above zero)":
            diff["excludes_zero"] and diff["diff"] > 0,
        "by-slice table": bool(run["compare"]["models"]["base"].get("slices"))
        if task.slice_key else None,
        "served with the schema forced: every reply valid":
            (serve["forced"]["valid"] >= FORCED_MIN) if serve["forced"] else None,
        f"served file agrees with MLX on at least {AGREE_MIN:.0%}": serve["agreement"] >= AGREE_MIN,
        "a real run (not --tiny)": not run["tiny"],
    }  # fmt: skip


def pct(x) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def markdown(task, run: dict) -> str:
    r = run["compare"]
    names = ["base", *task.runs]
    out = [f"# Capstone report: {task.name}", "",
           f"Base model {task.base}. Test set: {run['n_test']} notes ({task.test.name}).", "",
           "## Every model on the test set", ""]  # fmt: skip
    head = ["model", "valid", "exact (95% interval)", *task.keys]
    out += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for n in names:
        m = r["models"][n]
        e = m["exact"]
        cells = [n, pct(m.get("valid", {}).get("value")),
                 f"{pct(e['value'])} ({pct(e['low'])} to {pct(e['high'])})",
                 *[pct(m["fields"][k]) for k in task.keys]]  # fmt: skip
        out.append("| " + " | ".join(cells) + " |")
    out += ["", "## Differences (paired, same test notes)", ""]
    for k, d in r["differences"].items():
        sure = "sure: the interval excludes zero" if d["excludes_zero"] else "could be noise"
        out.append(f"- {k}: {100 * d['diff']:+.1f} points ({100 * d['low']:+.1f} to "
                   f"{100 * d['high']:+.1f}), {sure}")  # fmt: skip
    if r["models"]["base"].get("slices"):
        scores = [k for k in task.slice_scores if k == "exact" or k in task.keys]
        slices = list(r["models"]["base"]["slices"]["exact"])
        out += ["", f"## By slice ({task.slice_key})", ""]
        for score in scores:
            out += [f"**{score}**", "", "| model | " + " | ".join(slices) + " |",
                    "|---|" + "---|" * len(slices)]  # fmt: skip
            for n in names:
                by = r["models"][n]["slices"][score]
                out.append(f"| {n} | " + " | ".join(pct(by[s]) for s in slices) + " |")
            out.append("")
        worse = worse_than_base(task, r)
        out += ["**Where a run is worse than the base model**", ""]
        out += [f"- {w}" for w in worse] if worse else ["- nowhere, by more than 2 points"]
    s = run["serve"]
    out += ["", f"## Served: {s['file']}", "",
            f"- {s['n']} notes, plain: valid {pct(s['valid_plain'])}, exact {pct(s['exact_plain'])}"
            f"; the same answer as MLX for {pct(s['agreement'])} of them",
            f"- {s['ms_per_note']:.0f} ms per note (median, 4 at a time)"]  # fmt: skip
    if s["forced"]:
        out.append(f"- schema forced: valid {pct(s['forced']['valid'])}, exact "
                   f"{pct(s['forced']['exact'])}")  # fmt: skip
    if len(run["quants"]) > 1:
        head = "| file | size | same record as MLX | exact, plain | valid, forced | exact, forced |"
        out += ["", "## Each file served", "", head, "|---|---|---|---|---|---|"]
        for kind, q in run["quants"].items():
            size = run["export"]["files"][kind]["bytes"] / 1e9
            f = q["forced"] or {}
            out.append(
                f"| {q['file']} | {size:.2f} GB | {pct(q['agreement'])} | "
                f"{pct(q['exact_plain'])} | {pct(f.get('valid'))} | {pct(f.get('exact'))} |"
            )
        out += [
            "",
            f"Shipped: {s['file']}, the smallest file that gives the same record as MLX "
            f"for at least {AGREE_MIN:.0%} of the notes (and only valid records, forced).",
        ]
    out += ["", "## The checkpoint's rules", ""]
    for rule, ok in pass_conditions(task, run).items():
        out.append(f"- {'n/a' if ok is None else ('yes' if ok else 'NO')}: {rule}")
    return "\n".join(out) + "\n"


def check_prerequisites(tiny: bool) -> None:
    if tiny:
        return
    missing = [t for t in ("llama-server", "llama-quantize") if not shutil.which(t)]
    if missing:
        raise MissingStep(f"{', '.join(missing)} isn't installed. M14 installs llama.cpp:\n"
                          "  brew install llama.cpp")  # fmt: skip


def preflight_shipping(ex14, ex15) -> None:
    _unwritten("M14", ex14.gguf_tensor_name, "model.norm.weight")
    body = _unwritten("M15", ex15.chat_request, [], 5)
    if not isinstance(body, dict) or "messages" not in body:
        raise ExerciseError("Your M15 chat_request should return the request as a dict")
    _unwritten("M15", ex15.with_retries, lambda: 1)


def run(args) -> dict:
    task = load_task(args)
    if args.ship:
        if args.ship not in task.runs:
            raise MissingStep(f"--ship {args.ship}: the runs are {', '.join(task.runs)}")
        task.ship = args.ship
    out = outputs_dir(task.name)
    ex = load_exercise(MODULE_DIR)
    ex7, ex10, ex11 = (load_exercise(d) for d in (M7_DIR, M10_DIR, M11_DIR))
    ex14, ex15 = load_exercise(M14_DIR), load_exercise(M15_DIR)
    preflight(ex, task.schema)
    preflight_training(ex7, ex10)
    preflight_scoring(ex11)
    preflight_shipping(ex14, ex15)
    check_prerequisites(args.tiny)
    start = time.perf_counter()
    print(f"1. check: {task.folder}", flush=True)
    check = stage_check(ex, task)
    print(f"2. card: {stage_card(task, check, out)}", flush=True)
    configs = {}
    for name in task.runs:
        print(f"3. train {name} on {task.runs[name].name}", flush=True)
        configs[name] = train_run(task, name, args.tiny)
    data = test_rows(task, args.tiny)
    replies, scores = {}, {}
    for which in ["base", *task.runs]:
        print(f"4. score {which} on {len(data)} test notes", flush=True)
        replies[which] = model_replies(task, which, args.tiny)
        scores[which] = tasks.score_replies(ex, task, replies[which]["replies"], data)
    result = compare(ex11, task, scores)
    print(f"5. export {task.ship}", flush=True)
    export = export_file(task, args.tiny)
    quants = {}
    for kind, f in export["files"].items():
        print(f"6. serve {f['file']}", flush=True)
        quants[kind] = serve_stage(ex, ex15, task, f["file"], replies[task.ship]["replies"],
                                   args.tiny)  # fmt: skip
    shipped = choose_file(quants)
    serve = quants[shipped]
    export = {**export, **export["files"][shipped], "kind": shipped}
    print(f"   shipping {export['file']}", flush=True)
    left = servers_left()
    if left:
        raise StageFailed(f"llama-server is still running (pid {left}); it should have stopped.")
    peaks = [c["peak_gb"] for c in configs.values()] + [r["peak_gb"] for r in replies.values()]
    return {
        **metrics(task, scores, result, serve),
        "task": task.name, "task_folder": str(task.folder), "ship": task.ship,
        "base_model": task.base, "n_test": len(data), "check": check,
        "configs": {k: {"data": v["data"], "data_sha256": v["data_sha256"],
                        "seconds": v["seconds"]} for k, v in configs.items()},
        "scores": {w: {"exact_rate": s["exact_rate"], "valid_rate": s["valid_rate"],
                       "fields": s["fields"]} for w, s in scores.items()},
        "compare": result, "export": export, "serve": serve, "quants": quants,
        "tiny": args.tiny, "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
        "data_sha256": {p.name: _sha(p.read_bytes())
                        for p in [*task.runs.values(), task.valid, task.test]},
        "peak_gb": max([*peaks, export["peak_gb"]]),
        "seconds": round(time.perf_counter() - start, 1),
        "misses": {w: [{"text": r["text"], "gold": r["gold"], "slice": r.get(task.slice_key),
                        "reply": scores[w]["rows"][i]["reply"]}
                       for i, r in enumerate(data) if scores[w]["rows"][i]["exact"] < 1][:8]
                   for w in scores},
        "examples": [{"text": r["text"], "gold": r["gold"], "slice": r.get(task.slice_key),
                      **{w: replies[w]["replies"][i] for w in replies}}
                     for i, r in enumerate(data[:12])],
    }  # fmt: skip


def metrics(task, scores: dict, result: dict, serve: dict) -> dict:
    """The numbers the dashboard shows (None where they don't apply to the task)."""

    def undated(run):  # the guided task's slice: notes with no date
        return ((result["models"][run].get("slices") or {}).get("exact") or {}).get("undated")

    runs = list(task.runs)
    return {
        "exact_base": scores["base"]["exact_rate"],
        "exact_shipped": scores[task.ship]["exact_rate"],
        "undated_run1": undated(runs[0]),
        "undated_run2": undated(runs[1]) if len(runs) > 1 else None,
        "served_valid_rate": serve["forced"]["valid"] if serve["forced"] else None,
    }


def finish(task, run: dict) -> None:
    """run.json and report.md (only for a run that got to the end), and writeup.md to fill in."""
    out = outputs_dir(task.name)
    report = markdown(task, run)
    (out / "report.md").write_text(report, encoding="utf-8")
    save_json(out / "run.json", run)
    writeup = out / "writeup.md"
    if not writeup.exists():
        shutil.copy(MODULE_DIR / "writeup_template.md", writeup)
    print("\n" + report)
    print(f"Wrote {out}/: run.json, report.md, dataset_card.md, the GGUF file, and writeup.md "
          "(yours to fill in).")  # fmt: skip
    rules = pass_conditions(task, run)
    if task.folder == GUIDED.resolve():
        print("Next: fill in writeup.md, then: make check M=16")
    else:
        print("Your own task isn't graded by make check; the rules above are a self-check:")
        for rule, ok in rules.items():
            print(f"  {'n/a' if ok is None else ('yes' if ok else 'NO ')}  {rule}")


# --- the command line ---


def load_task(args):
    """The task folder; a --tiny run gets its own outputs (outputs/m16/<name>-tiny), so a dry
    run never replaces a real one."""
    task = tasks.load_task(args.task)
    if args.tiny:
        task.name += "-tiny"
    return task


def child(args) -> int:
    """A heavy step in its own process (capstone.py starts these itself)."""
    task = load_task(args)
    if args.stage == "train":
        train_stage(task, args.run, args.tiny)
    elif args.stage == "score":
        score_stage(task, args.which, args.tiny)
    elif args.stage == "export":
        export_stage(task, args.tiny)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--task", default=str(GUIDED), help="a task folder (default: the guided one)")
    ap.add_argument("--ship", help="the run to export and serve (default: ship in task.toml)")
    ap.add_argument("--tiny", action="store_true", help="a quick dry run with a tiny model")
    ap.add_argument("--stage", choices=["train", "score", "export"], help=argparse.SUPPRESS)
    ap.add_argument("--run", help=argparse.SUPPRESS)
    ap.add_argument("--which", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.stage:
        return child(args)
    try:
        task = load_task(args)
        result = run(args)
        task.ship = result["ship"]
        finish(task, result)
    except (tasks.TaskError, MissingStep, ExerciseError, StageFailed) as e:
        print(f"\n{e}")
        return 1
    except (ConnectionError, TimeoutError, urllib.error.HTTPError) as e:
        print(f"\nThe server stopped answering ({e}). Its log is llama-server.log in the outputs "
              "folder. Run capstone.py again: finished steps are reused.")  # fmt: skip
        return 1
    except Exception as e:
        if type(e).__name__ != "ServerFailed":  # gguf_file.ServerFailed: llama-server didn't start
            raise
        print(f"\n{e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
