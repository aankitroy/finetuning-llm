"""Score your models the same way, with your code, and compare them. One command.

    uv run python modules/m11_evaluation/report.py                      # all six models
    uv run python modules/m11_evaluation/report.py --only m7,instruct-1.5b
    uv run python modules/m11_evaluation/report.py --fresh              # don't reuse replies
    uv run python modules/m11_evaluation/report.py --tiny               # tiny models, seconds

Six models, in three pairs: each tuned model next to the model it started from.

    instruct-1.5b  Qwen2.5-1.5B-Instruct            m7   the same, with your M7 adapter
    base-1.5b      Qwen2.5-1.5B (the base model)    m10  the same, with your M10 adapter
    q4-7b          your 4-bit Qwen2.5-7B from M8    m8   the same, with your M8 adapter

Every model gets the same prompts: M5's 50 test sentences to rewrite, M5's 10 general
questions, and 285 MMLU questions (the regression suite, scored by the letter it finds most
likely). Then your untuned 4-bit 7B judges each pair's rewrites, asked twice in swapped order.
Every number is scored with your exercises and gets a 95% interval; each pair gets paired
differences. Each model runs in its own process, so its memory is freed after it, and its
replies are saved: a rerun only regenerates a model whose adapter or prompts changed.

Writes outputs/m11/report.json, report.md and a line in runs.jsonl (your experiment log).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M5_DIR = ROOT / "modules" / "m05_full_finetune"
M7_DIR = ROOT / "modules" / "m07_lora_tools"
M10_DIR = ROOT / "modules" / "m10_sft"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(M10_DIR))

import reply_format  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"
BASE = "Qwen/Qwen2.5-1.5B"
M5_SYSTEM = "Rewrite the user's text in plain English. Reply with the rewrite only."

# id: which model, which adapter, whether its replies use M10's two-line format
ROWS = {
    "instruct-1.5b": {"model": "instruct", "adapter": None, "fmt": False},
    "m7": {"model": "instruct", "adapter": "m7", "fmt": False},
    "base-1.5b": {"model": "base", "adapter": None, "fmt": True},
    "m10": {"model": "base", "adapter": "m10", "fmt": True},
    "q4-7b": {"model": "q4", "adapter": None, "fmt": False},
    "m8": {"model": "q4", "adapter": "m8", "fmt": False},
}
PAIRS = [("m7", "instruct-1.5b"), ("m10", "base-1.5b"), ("m8", "q4-7b")]  # (tuned, its start)
ADAPTERS = {  # where each module's train.py saved its adapter, and how to make it
    "m7": ("m07/mlx/adapter", "M7", "modules/m07_lora_tools/train.py --tool mlx"),
    "m8": ("m08/adapter", "M8", "modules/m08_qlora/train.py"),
    "m10": ("m10/adapter", "M10", "modules/m10_sft/train.py"),
}
COMPARED = ["chrf", "buzzword_free", "single_rewrite", "general", "mmlu"]
MAX_NEW = 96  # tokens per reply, the same for every model
JUDGE_MAX_NEW = 16  # a verdict is one word; a judge that rambles is cut off here
LETTERS = ["A", "B", "C", "D"]
TINY_LETTER_IDS = [3, 4, 5, 6]
CACHE_LIMIT_GB = 2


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


def outputs_root() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs")


def outputs_dir() -> Path:
    return outputs_root() / "m11"


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256((folder / "exercises.py").read_bytes()).hexdigest()


# --- which models, and are they there ---


def parse_only(text: str) -> list[str]:
    asked = [r.strip() for r in text.split(",") if r.strip()]
    for r in asked:
        if r not in ROWS:
            raise MissingStep(f"There's no model called {r!r} here. Choose from: {', '.join(ROWS)}")
    return [r for r in ROWS if r in asked]


def model_path(row: str, tiny: bool) -> str:
    kind = ROWS[row]["model"]
    if kind == "q4":
        return str(outputs_root() / "m08" / ("tiny-4bit" if tiny else "qwen7b-4bit"))
    if tiny:
        return str(outputs_root() / "m07" / "tiny_mlx_model")
    return INSTRUCT if kind == "instruct" else BASE


def adapter_dir(row: str) -> Path | None:
    name = ROWS[row]["adapter"]
    return outputs_root() / ADAPTERS[name][0] if name else None


def check_prerequisites(rows: list[str], tiny: bool) -> None:
    """Stop with a plain message, before any model loads, if an earlier step is missing."""
    for row in rows:
        if ROWS[row]["model"] == "q4":
            folder = Path(model_path(row, tiny))
            if not (folder / "config.json").exists():
                flag = " --tiny" if tiny else ""
                raise MissingStep(
                    f"{row} needs your 4-bit 7B model from M8, and {folder} isn't there. Run "
                    f"M8's prepare.py first: uv run python modules/m08_qlora/prepare.py{flag}"
                )
        name = ROWS[row]["adapter"]
        if name:
            _, module, command = ADAPTERS[name]
            if not (adapter_dir(row) / "adapters.safetensors").exists():
                flag = " --tiny" if tiny else ""
                raise MissingStep(
                    f"{row} needs your {module} adapter, and there isn't one in "
                    f"{adapter_dir(row)}. Run {module}'s train.py first: uv run python "
                    f"{command}{flag}"
                )
    if tiny and any(ROWS[r]["model"] != "q4" for r in rows):
        if not (outputs_root() / "m07" / "tiny_mlx_model" / "config.json").exists():
            load_m07_train().tiny_mlx_dir()


# --- saved replies ---


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def folder_fingerprint(folder: Path) -> dict:
    """Small files by content; big weight files by size and time (hashing 4 GB each run is slow)."""
    out = {}
    for f in sorted(folder.iterdir()):
        if f.is_file() and f.suffix in (".json", ".safetensors"):
            st = f.stat()
            big = st.st_size > 200_000_000
            out[f.name] = [st.st_size, st.st_mtime_ns] if big else _sha256(f)
    return out


def model_fingerprint(row: str, tiny: bool) -> dict | str:
    """A local model folder (the 4-bit 7B, the tiny model) by its files; a Hub model by its id."""
    path = Path(model_path(row, tiny))
    return folder_fingerprint(path) if path.is_dir() else str(path)


def cache_key(row: str, prompts: dict, tiny: bool) -> str:
    """Changes with anything that changes the replies: model, adapter, loader, prompts, length."""
    adapter = adapter_dir(row)
    adapter_fp = folder_fingerprint(adapter) if adapter else None
    loader = _sha256(M7_DIR / "exercises.py") if adapter else None  # your M7 load_mlx_adapter
    blob = [row, model_fingerprint(row, tiny), adapter_fp, loader, prompts, MAX_NEW, tiny]
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


def generations_file(row: str) -> Path:
    return outputs_dir() / "generations" / f"{row}.json"


def save_generations(row: str, data: dict) -> None:
    f = generations_file(row)
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n")


def cached_generations(row: str, key: str) -> dict | None:
    f = generations_file(row)
    if not f.exists():
        return None
    data = json.loads(f.read_text())
    return data if data.get("key") == key else None


# --- the data and the prompts ---


def load_data(tiny: bool) -> dict:
    m5 = load_m07_train().load_m05_train()
    data = {
        "task": m5.read_jsonl(M5_DIR / "data" / "test.jsonl"),
        "general": m5.read_jsonl(M5_DIR / "data" / "general.jsonl"),
        "mmlu": m5.read_jsonl(MODULE_DIR / "data" / "mmlu.jsonl"),
        "buzzwords": [
            w for w in (M5_DIR / "data" / "buzzwords.txt").read_text().splitlines() if w.strip()
        ],
    }
    if tiny:
        data.update(task=data["task"][:4], general=data["general"][:2], mmlu=data["mmlu"][:6])
    return data


def build_prompts(ex, row: str, data: dict) -> dict:
    """The chat messages each model sees. The task's system prompt is on the rewrites only."""
    system = reply_format.SYSTEM if ROWS[row]["fmt"] else M5_SYSTEM
    prompts = {
        "task": [
            [{"role": "system", "content": system}, {"role": "user", "content": t["jargon"]}]
            for t in data["task"]
        ],
        "general": [[{"role": "user", "content": g["question"]}] for g in data["general"]],
        "mmlu": [ex.mmlu_prompt(q) for q in data["mmlu"]],  # plain text: see mmlu_ids
    }
    if not all(isinstance(p, str) for p in prompts["mmlu"][:1]):
        raise ExerciseError("mmlu_prompt should return the prompt as text (exercise 3)")
    return prompts


def mmlu_ids(tok, prompt: str, tiny: bool) -> list:
    """An MMLU prompt as token ids: the plain text, without the chat template.

    Benchmarks score multiple choice this way. In chat form the base model (and M10, which
    wants to start with "Plain:") put only about 3% of their probability on the four letters,
    so their pick says nothing about what they know; on the plain text it's over 90%.
    """
    if tiny:
        return [2] + [4 + ord(c) % 120 for c in prompt[-30:]]
    return tok.encode(prompt)


def letter_ids(tok, tiny: bool) -> list:
    """The token for each answer letter as it comes after "Answer:": with its space, " A"."""
    if tiny:
        return TINY_LETTER_IDS
    return [tok.encode(" " + letter, add_special_tokens=False)[0] for letter in LETTERS]


# --- one model, in its own process ---


def generate_row(row: str, tiny: bool) -> None:
    """Load one model (and adapter), reply to every prompt, score MMLU, save it all."""
    import mlx.core as mx
    from mlx_lm import load

    m7 = load_m07_train()
    m10 = load_m10_train()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    request = json.loads((outputs_dir() / "generations" / f"{row}.request.json").read_text())
    prompts = request["prompts"]
    start = time.perf_counter()
    path, adapter = model_path(row, tiny), adapter_dir(row)
    print(f"{row}: loading {path}{' with ' + str(adapter) if adapter else ''}...", flush=True)
    if adapter:
        ex7 = load_exercise(M7_DIR)
        model, tok = ex7.load_mlx_adapter(path, str(adapter))
    else:
        model, tok = load(path)
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    letters = letter_ids(tok, tiny)

    print(
        f"{row}: {len(prompts['task'])} rewrites, {len(prompts['general'])} questions", flush=True
    )
    task = m10.generate(model, text, [text.prompt_ids(m) for m in prompts["task"]], MAX_NEW)
    general = m10.generate(model, text, [text.prompt_ids(m) for m in prompts["general"]], MAX_NEW)

    print(f"{row}: {len(prompts['mmlu'])} MMLU questions", flush=True)
    logprobs, mass = [], []
    for prompt in prompts["mmlu"]:
        logits = model(mx.array([mmlu_ids(tok, prompt, tiny)]))[0, -1].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        logprobs.append(
            {L: round(logp[i].item(), 4) for L, i in zip(LETTERS, letters, strict=True)}
        )
        mass.append(round(mx.exp(logp[mx.array(letters)]).sum().item(), 4))

    save_generations(
        row,
        {
            "key": request["key"],
            "model": path,
            "adapter": str(adapter) if adapter else None,
            "task": [r["text"].strip() for r in task],
            "task_stopped": [r["stopped"] for r in task],
            "general": [r["text"].strip() for r in general],
            "mmlu_logprobs": logprobs,
            "mmlu_letter_mass": mass,
            "peak_gb": round(m7.process_peak_gb(), 2),
            "seconds": round(time.perf_counter() - start, 1),
        },
    )


def judge_file(pair: str) -> Path:
    return outputs_dir() / "judge" / f"{pair}.json"


def judge_all(tiny: bool) -> None:
    """Load the judge once and answer every waiting judge prompt."""
    import mlx.core as mx
    from mlx_lm import load

    m7 = load_m07_train()
    m10 = load_m10_train()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    request = json.loads((outputs_dir() / "judge" / "request.json").read_text())
    start = time.perf_counter()
    path = model_path("q4-7b", tiny)
    print(f"judge: loading {path}...", flush=True)
    model, tok = load(path)
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    for pair, job in request["pairs"].items():
        print(f"judge: {pair}, {len(job['ab'])} prompts in each order", flush=True)
        out = {"key": job["key"]}
        for order in ("ab", "ba"):
            msgs = [[{"role": "user", "content": p}] for p in job[order]]
            replies = m10.generate(model, text, [text.prompt_ids(m) for m in msgs], JUDGE_MAX_NEW)
            out[order] = [r["text"].strip() for r in replies]
        out["peak_gb"] = round(m7.process_peak_gb(), 2)
        out["seconds"] = round(time.perf_counter() - start, 1)
        f = judge_file(pair)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")


# --- scoring, with your exercises ---


def rewrite_of(reply: str, fmt: bool) -> str:
    """The rewrite inside a reply: the Plain line for M10's format if it's there, else all of it."""
    if fmt:
        plain = reply_format.parse_plain(reply)
        if plain is not None:
            return plain
    return reply


def interval(ex, scores: list[float]) -> dict:
    low, high = ex.bootstrap_ci(scores)
    value = sum(scores) / len(scores)
    return {"value": round(value, 4), "low": round(float(low), 4), "high": round(float(high), 4)}


def score_row(ex, ex5, gens: dict, data: dict, buzzwords: list[str], fmt: bool) -> dict:
    rewrites = [rewrite_of(r, fmt) for r in gens["task"]]
    per = {
        "chrf": [
            float(ex5.chrf(o, t["plain"])) for o, t in zip(rewrites, data["task"], strict=True)
        ],
        "buzzword_free": [float(ex5.count_buzzwords(o, buzzwords) == 0) for o in rewrites],
        "single_rewrite": [float(bool(ex.is_single_rewrite(o))) for o in rewrites],
        "general": [
            float(bool(ex.contains_match(a, g["expect"])))
            for a, g in zip(gens["general"], data["general"], strict=True)
        ],
        "mmlu": [float(p == q["answer"]) for p, q in zip(gens["mmlu"], data["mmlu"], strict=True)],
    }
    if "mmlu_letter_mass" in gens:  # near 0: the model wasn't answering with a letter at all
        per["mmlu_letter_mass"] = [float(m) for m in gens["mmlu_letter_mass"]]
    if fmt:
        per["format_rate"] = [float(reply_format.parse_plain(r) is not None) for r in gens["task"]]
    return {"metrics": {k: interval(ex, v) for k, v in per.items()}, "per_prompt": per}


def judge_summary(ex, verdicts_ab: list, verdicts_ba: list) -> dict:
    """The judge's verdicts on one pair. In ab the tuned model is shown first, in ba second."""
    n = len(verdicts_ab)
    combined = [ex.combine_orders(a, b) for a, b in zip(verdicts_ab, verdicts_ba, strict=True)]
    points = [{"a": 1.0, "tie": 0.5, "b": 0.0}[c] for c in combined]
    same_spot = sum(
        (a, b) in {("1", "1"), ("2", "2")} for a, b in zip(verdicts_ab, verdicts_ba, strict=True)
    )
    wins, losses = combined.count("a"), combined.count("b")
    return {
        "wins": wins,
        "ties": n - wins - losses,
        "losses": losses,
        "unparsed": sum(
            a is None or b is None for a, b in zip(verdicts_ab, verdicts_ba, strict=True)
        ),
        "position_bias_rate": round(same_spot / n, 4),
        "win_rate": round(wins / n, 4),
        "score": interval(ex, points),
    }


def judge_requests(ex, data: dict, rewrites: dict, tiny: bool) -> dict:
    """Every judge prompt for every pair, built with your judge_prompt, in both orders."""
    jobs = {}
    for tuned, start in PAIRS:
        if tuned not in rewrites or start not in rewrites:
            continue
        src = [t["jargon"] for t in data["task"]]
        ab = [
            ex.judge_prompt(s, a, b)
            for s, a, b in zip(src, rewrites[tuned], rewrites[start], strict=True)
        ]
        ba = [
            ex.judge_prompt(s, b, a)
            for s, a, b in zip(src, rewrites[tuned], rewrites[start], strict=True)
        ]
        blob = [model_fingerprint("q4-7b", tiny), ab, ba, JUDGE_MAX_NEW, tiny]
        key = hashlib.sha256(json.dumps(blob).encode()).hexdigest()[:16]
        jobs[f"{tuned}_vs_{start}"] = {"key": key, "ab": ab, "ba": ba}
    return jobs


def preflight(ex, ex5, ex7) -> None:
    """Call every exercise once on something tiny, so an unwritten one stops us before loading."""
    ex.normalize("The answer.")
    ex.exact_match("a", "a")
    ex.contains_match("a b", "a")
    ex.is_single_rewrite("We use it.")
    item = {"question": "Q?", "choices": ["w", "x", "y", "z"], "answer": "A"}
    if not isinstance(ex.mmlu_prompt(item), str):
        raise ExerciseError("mmlu_prompt should return the prompt as text (exercise 3)")
    if ex.pick_letter({"A": -1.0, "B": -0.5, "C": -2.0, "D": -3.0}) not in LETTERS:
        raise ExerciseError("pick_letter should return one of 'A', 'B', 'C', 'D' (exercise 4)")
    if not isinstance(ex.judge_prompt("s", "a", "b"), str):
        raise ExerciseError("judge_prompt should return the prompt as text (exercise 5)")
    ex.parse_verdict("1")
    if ex.combine_orders("1", "2") not in ("a", "b", "tie"):
        raise ExerciseError("combine_orders should return 'a', 'b' or 'tie' (exercise 6)")
    ci = ex.bootstrap_ci([1.0, 0.0], n=10)
    if not (isinstance(ci, tuple | list) and len(ci) == 2):
        raise ExerciseError(f"bootstrap_ci should return (low, high), not {ci!r} (exercise 7)")
    diff = ex.paired_difference([1.0, 0.0], [0.0, 1.0], n=10)
    if not (isinstance(diff, dict) and {"diff", "low", "high", "excludes_zero"} <= set(diff)):
        raise ExerciseError(
            "paired_difference should return diff, low, high and excludes_zero (exercise 8)"
        )
    ex5.chrf("we use it", "we use it")
    ex5.count_buzzwords("we leverage it", ["leverage"])
    if "raise NotImplementedError" in inspect.getsource(ex7.load_mlx_adapter):
        raise NotImplementedError("M7's Exercise 6: load_mlx_adapter")


# --- the report ---


def _cell(m: dict | None, kind: str) -> str:
    if m is None:
        return "–"
    if kind == "chrf":
        return f"{m['value']:.1f} ({m['low']:.1f}–{m['high']:.1f})"
    return f"{100 * m['value']:.0f}% ({100 * m['low']:.0f}–{100 * m['high']:.0f}%)"


def _diff(x: dict, scale: float) -> str:
    star = " *" if x["excludes_zero"] else ""
    return f"{scale * x['diff']:+.1f} ({scale * x['low']:+.1f} to {scale * x['high']:+.1f}){star}"


COLUMNS = [
    ("chrF", "chrf"),
    ("no buzzwords", "buzzword_free"),
    ("one clean rewrite", "single_rewrite"),
    ("M10 format", "format_rate"),
    ("general questions", "general"),
    ("MMLU", "mmlu"),
]


def markdown(report: dict) -> str:
    lines = [
        "# M11 report",
        "",
        "Every number: the mean over prompts, then its 95% bootstrap interval in brackets.",
        "",
        "| model | " + " | ".join(c for c, _ in COLUMNS) + " |",
        "|---" * (len(COLUMNS) + 1) + "|",
    ]
    for row, r in report["rows"].items():
        cells = [_cell(r["metrics"].get(k), k) for _, k in COLUMNS]
        lines.append(f"| {row} | " + " | ".join(cells) + " |")
    if report["pairs"]:
        lines += [
            "",
            "## Each tuned model against its start",
            "",
            "Difference (tuned minus start), its paired 95% interval, and * when the interval "
            "leaves out 0. Judge: wins / ties / losses for the tuned model, counted only when "
            "both orders agree.",
            "",
            "| pair | chrF | no buzzwords | MMLU | judge W/T/L | judge picked a position |",
            "|---|---|---|---|---|---|",
        ]
        for name, p in report["pairs"].items():
            d, j = p["diffs"], p["judge"]
            lines.append(
                f"| {name} | {_diff(d['chrf'], 1)} | {_diff(d['buzzword_free'], 100)} pts | "
                f"{_diff(d['mmlu'], 100)} pts | {j['wins']} / {j['ties']} / {j['losses']} | "
                f"{100 * j['position_bias_rate']:.0f}% |"
            )
    s = report["summary"]
    if s:
        lines += [
            "",
            f"Regression score (tuned MMLU / start MMLU, mean over pairs): "
            f"{s['regression_score']:.3f}. Judge win rate: {100 * s['judge_win_rate']:.0f}%. "
            f"Position bias: {100 * s['position_bias_rate']:.0f}%.",
        ]
    return "\n".join(lines) + "\n"


def run_child(flag: list[str], tiny: bool) -> None:
    cmd = [sys.executable, __file__, *flag, *(["--tiny"] if tiny else [])]
    code = subprocess.run(cmd).returncode
    if code != 0:
        raise SystemExit(code)


def run(args) -> dict:
    start = time.perf_counter()
    ex = load_exercise(MODULE_DIR)
    ex5 = load_exercise(M5_DIR)
    ex7 = load_exercise(M7_DIR)
    preflight(ex, ex5, ex7)
    asked = parse_only(args.only) if args.only else list(ROWS)
    check_prerequisites(asked, args.tiny)
    data = load_data(args.tiny)

    scores, generations, skipped = {}, {}, []
    for row in ROWS:
        prompts = build_prompts(ex, row, data)
        key = cache_key(row, prompts, args.tiny)
        gens = None if (args.fresh and row in asked) else cached_generations(row, key)
        if gens is None and row in asked:
            req = outputs_dir() / "generations" / f"{row}.request.json"
            req.parent.mkdir(parents=True, exist_ok=True)
            req.write_text(json.dumps({"key": key, "prompts": prompts}, ensure_ascii=False))
            run_child(["--row", row], args.tiny)
            gens = cached_generations(row, key)
        if gens is None:
            skipped.append(row)
            continue
        generations[row] = gens
        picks = [ex.pick_letter(lp) for lp in gens["mmlu_logprobs"]]
        scores[row] = score_row(
            ex, ex5, {**gens, "mmlu": picks}, data, data["buzzwords"], ROWS[row]["fmt"]
        )
    if skipped:
        print(f"Left out (no up-to-date replies saved; run without --only): {', '.join(skipped)}")

    rewrites = {
        r: [rewrite_of(t, ROWS[r]["fmt"]) for t in g["task"]] for r, g in generations.items()
    }
    jobs = judge_requests(ex, data, rewrites, args.tiny)
    waiting = {}
    for pair, job in jobs.items():
        f = judge_file(pair)
        fresh = args.fresh or not f.exists() or json.loads(f.read_text()).get("key") != job["key"]
        if fresh:
            waiting[pair] = job
    if waiting:
        check_prerequisites(["q4-7b"], args.tiny)
        req = outputs_dir() / "judge" / "request.json"
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_text(json.dumps({"pairs": waiting}, ensure_ascii=False))
        run_child(["--judge"], args.tiny)

    pairs, judge_peak = {}, 0.0
    for tuned, begin in PAIRS:
        name = f"{tuned}_vs_{begin}"
        if name not in jobs:
            continue
        j = json.loads(judge_file(name).read_text())
        judge_peak = max(judge_peak, j.get("peak_gb", 0.0))
        verdicts_ab = [ex.parse_verdict(t) for t in j["ab"]]
        verdicts_ba = [ex.parse_verdict(t) for t in j["ba"]]
        pa, pb = scores[tuned]["per_prompt"], scores[begin]["per_prompt"]
        pairs[name] = {
            "tuned": tuned,
            "start": begin,
            "diffs": {k: ex.paired_difference(pa[k], pb[k]) for k in COMPARED},
            "judge": judge_summary(ex, verdicts_ab, verdicts_ba),
        }

    summary = {}
    if pairs:
        ratios = [
            scores[p["tuned"]]["metrics"]["mmlu"]["value"]
            / max(scores[p["start"]]["metrics"]["mmlu"]["value"], 1e-9)
            for p in pairs.values()
        ]
        summary = {
            "pairs": len(pairs),
            "regression_score": round(sum(ratios) / len(ratios), 4),
            "judge_win_rate": round(
                sum(p["judge"]["win_rate"] for p in pairs.values()) / len(pairs), 4
            ),
            "position_bias_rate": round(
                sum(p["judge"]["position_bias_rate"] for p in pairs.values()) / len(pairs), 4
            ),
        }

    rows = {
        r: {
            "model": generations[r]["model"],
            "adapter": generations[r]["adapter"],
            "adapter_sha256": (
                _sha256(adapter_dir(r) / "adapters.safetensors") if adapter_dir(r) else None
            ),
            "metrics": s["metrics"],
            "peak_gb": generations[r]["peak_gb"],
            "seconds": generations[r]["seconds"],
        }
        for r, s in scores.items()
    }
    report = {
        "rows": rows,
        "pairs": pairs,
        "summary": summary,
        "n": {
            "task": len(data["task"]),
            "general": len(data["general"]),
            "mmlu": len(data["mmlu"]),
        },
        "mmlu_n": len(data["mmlu"]),
        "settings": {
            "max_new": MAX_NEW,
            "judge_max_new": JUDGE_MAX_NEW,
            "bootstrap_n": 1000,
            "seed": 0,
            "judge": model_path("q4-7b", args.tiny),
        },
        "peak_mem_gb": max([r["peak_gb"] for r in rows.values()] + [judge_peak]),
        "seconds": round(time.perf_counter() - start, 1),
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
    }
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (out / "report.md").write_text(markdown(report))
    log = {"time": datetime.now().isoformat(timespec="seconds"), "rows": list(rows),
           "summary": summary, "tiny": args.tiny, "exercises_sha256": report["exercises_sha256"],
           "mmlu": {r: rows[r]["metrics"]["mmlu"]["value"] for r in rows}}  # fmt: skip
    with (out / "runs.jsonl").open("a") as f:
        f.write(json.dumps(log) + "\n")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", help="comma-separated models to (re)run, e.g. m7,instruct-1.5b")
    ap.add_argument("--fresh", action="store_true", help="don't reuse saved replies")
    ap.add_argument("--tiny", action="store_true", help="tiny models, seconds")
    ap.add_argument("--row", help=argparse.SUPPRESS)  # internal: one model, in its own process
    ap.add_argument("--judge", action="store_true", help=argparse.SUPPRESS)  # internal
    args = ap.parse_args()

    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("M11 runs its models with mlx-lm, which runs only on Apple-silicon Macs.")
        return 1
    if args.row:
        generate_row(args.row, args.tiny)
        return 0
    if args.judge:
        judge_all(args.tiny)
        return 0
    try:
        report = run(args)
    except MissingStep as e:
        print(e)
        return 1
    except NotImplementedError as e:
        where = m7.where(e)
        if "M5" in where or "M7" in str(e):
            print(f"This report uses your M5 and M7 exercises too, and {e} isn't written yet.")
        else:
            print(f"Not yet: {e} isn't written. Finish all eight exercises, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=f"{INSTRUCT} or {BASE}", size="about 3 GB each")
    print()
    print(markdown(report))
    print(f"Saved {outputs_dir() / 'report.json'} in {report['seconds']:.0f}s. "
          f"Next: make check M=11")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
