"""Train Qwen2.5-1.5B-Instruct to do word problems better, with GRPO. About 15 minutes.

    uv run python modules/m13_grpo/train.py              # after M11's exercises
    uv run python modules/m13_grpo/train.py --beta 0     # stretch: no KL penalty
    uv run python modules/m13_grpo/train.py --group 2    # stretch: groups of 2 (32 problems a step)
    uv run python modules/m13_grpo/train.py --tiny       # a tiny random model, seconds

1. 4000 training problems and 500 test problems, made by code (problems.py), never the same.
2. Before: the model answers the 500 test problems (greedy), 8 times each for the first 100
   (for your pass_at_k), and the 285 MMLU questions from M11.
3. GRPO, 50 steps: each step 8 problems, 8 answers each. Your reward marks each answer, your
   group_advantages compares it with its group, and your grpo_loss (with your kl_estimate)
   trains a LoRA adapter. The reference is the same model with the adapter switched off.
4. After: the same tests with the adapter, loaded back from disk.
5. Before vs after, with your M11 bootstrap: outputs/m13/run.json and report.md.
Each heavy step runs in its own process, so its memory is freed before the next one.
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
M11_DIR = ROOT / "modules" / "m11_evaluation"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODULE_DIR))

import grpo_model  # noqa: E402
import problems  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

STEPS = 50
PROMPTS_PER_STEP = 8
GROUP = 8  # answers per problem
ANSWERS_PER_STEP = PROMPTS_PER_STEP * GROUP  # --group changes the grouping, not this
TEMP = 1.0  # sampling temperature while training: enough variety for groups to differ
MAX_NEW = 300
LR = 1e-5
BETA = 0.04
CLIP_EPS = 0.2
CHUNK = 4  # answers per forward pass: the logits of 152k words are the memory
PASS_K = 8  # samples per problem for pass@k
PASS_N = 100  # test problems sampled for pass@k
RELOAD_N = 4  # rows measured before saving and after loading back
CACHE_LIMIT_GB = 2
SEED = 0
TINY = {"train": 64, "test": 6, "steps": 3, "per_step": 2, "group": 4, "max_new": 4,
        "temp": 3.0, "pass_n": 3, "pass_k": 4, "mmlu": 6}  # fmt: skip


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


class MissingStep(Exception):
    """An earlier step hasn't been run."""


class StageFailed(Exception):
    """A step, in its own process, stopped. Its own message is already printed."""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_m07_train():
    return _load(M7_DIR / "train.py", "m07_train")


def load_m11_report():
    return _load(M11_DIR / "report.py", "m11_report")


def outputs_dir() -> Path:
    return grpo_model.outputs_root() / "m13"


def run_dir(args) -> Path:
    """Where a run's adapter and results go: a stretch run gets its own folder, so it never
    replaces the run the checkpoint reads."""
    parts = []
    if args.beta != BETA:
        parts.append(f"beta{args.beta:g}")
    if args.group != (TINY["group"] if args.tiny else GROUP):
        parts.append(f"group{args.group}")
    return outputs_dir() / "-".join(parts) if parts else outputs_dir()


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return _sha256(folder / "exercises.py")


def settings(tiny: bool) -> dict:
    s = {"steps": STEPS, "per_step": PROMPTS_PER_STEP, "max_new": MAX_NEW, "temp": TEMP,
         "pass_n": PASS_N, "pass_k": PASS_K, "mmlu": None}  # fmt: skip
    return {**s, **{k: TINY[k] for k in s if k in TINY}} if tiny else s


def problems_per_step(group: int, tiny: bool) -> int:
    """Problems per step: 64 answers a step whatever the group size (8 x 8, or 32 x 2)."""
    return TINY["per_step"] if tiny else max(1, ANSWERS_PER_STEP // group)


# --- checks before anything loads ---


def preflight(ex) -> None:
    """Call every exercise once on something tiny, so an unwritten one stops us before loading."""
    import mlx.core as mx

    got = ex.extract_answer("Answer: 7")
    if got != 7:
        raise ExerciseError(f'extract_answer("Answer: 7") should be 7, not {got!r} (exercise 1)')
    r = ex.reward("Answer: 7", 7, True)
    if not isinstance(r, int | float):
        raise ExerciseError(f"reward should return a number, not {r!r} (exercise 2)")
    adv = ex.group_advantages([1.0, 0.0], 2)
    if not isinstance(adv, list) or len(adv) != 2:
        raise ExerciseError(
            f"group_advantages([1, 0], 2) should give one number per reward, not {adv!r} "
            "(exercise 3). Is `return out` after the loop?"
        )
    kl = ex.kl_estimate(mx.zeros((1, 2)), mx.zeros((1, 2)))
    if not hasattr(kl, "shape") or tuple(kl.shape) != (1, 2):
        raise ExerciseError(f"kl_estimate should give one number per token (exercise 4): {kl}")
    z = mx.zeros((1, 2))
    out = ex.grpo_loss(z, z, z, mx.array([1.0]), mx.ones((1, 2)), BETA)
    if not isinstance(out, tuple) or len(out) != 3:
        raise ExerciseError("grpo_loss should return (loss, mean_kl, clip_fraction) (exercise 5)")
    p = ex.pass_at_k(2, 1, 1)
    if not isinstance(p, int | float):
        raise ExerciseError(f"pass_at_k should return a number, not {p!r} (exercise 6)")


def preflight_m11(ex11) -> None:
    """The comparison uses your M11 exercises: call each once before anything loads."""
    try:
        ex11.bootstrap_ci([1.0, 0.0], n=10)
        ex11.paired_difference([1.0, 0.0], [0.0, 0.0], n=10)
        ex11.mmlu_prompt({"question": "q", "choices": ["a", "b", "c", "d"], "answer": "A"})
        ex11.pick_letter({"A": 0.0, "B": -1.0, "C": -1.0, "D": -1.0})
    except (AttributeError, NotImplementedError) as e:
        raise ExerciseError(
            f"M13 compares before and after with your M11 exercises, and one isn't ready ({e}). "
            "Finish M11's exercises first: make check M=11"
        ) from e


# --- problems, and saved work reused while nothing it depends on changes ---


def write_problems(tiny: bool) -> tuple[list[dict], list[dict]]:
    if tiny:
        train, test = problems.make_splits(TINY["train"], TINY["test"])
        train = [{**p, "answer": p["answer"] % 3} for p in train]  # TinyText answers 0, 1 or 2
        test = [{**p, "answer": p["answer"] % 3} for p in test]
    else:
        train, test = problems.make_splits()
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / "problems.json").write_text(json.dumps({"train": train, "test": test}) + "\n")
    return train, test


def _fingerprint(folder: Path) -> dict:
    return {f.name: _sha256(f) for f in sorted(folder.iterdir())
            if f.is_file() and f.suffix in (".json", ".safetensors")}  # fmt: skip


def eval_key(which: str, tiny: bool, adapter: Path | None = None) -> str:
    """Changes with anything a measurement depends on: the model, the adapter, the problems,
    the settings. (Your exercises score the saved replies afresh on every run.)"""
    blob = [which, grpo_model.model_path(tiny) if not tiny else "tiny",
            _sha256(outputs_dir() / "problems.json"), settings(tiny), problems.SYSTEM,
            _fingerprint(adapter) if adapter else None, SEED]  # fmt: skip
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


def load_cached(path: Path, key: str):
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    return data if data.get("key") == key else None


# --- generation and log-probabilities (MLX) ---


def generate(model, text, prompt_ids: list[list[int]], temp: float, max_new: int) -> list[dict]:
    """One reply per prompt: its tokens, its text, and whether it stopped by itself."""
    from mlx_lm.generate import BatchGenerator
    from mlx_lm.sample_utils import make_sampler

    gen = BatchGenerator(model, stop_tokens=[[i] for i in text.stop_ids],
                         sampler=make_sampler(temp=temp), completion_batch_size=64)  # fmt: skip
    uids = gen.insert(prompt_ids, [max_new] * len(prompt_ids))
    tokens, finish = {u: [] for u in uids}, {}
    while responses := gen.next_generated():
        for r in responses:
            if r.finish_reason != "stop":
                tokens[r.uid].append(r.token)
            if r.finish_reason is not None:
                finish[r.uid] = r.finish_reason
    return [{"tokens": tokens[u], "text": text.decode(tokens[u]),
             "stopped": finish.get(u) == "stop"} for u in uids]  # fmt: skip


def token_logps(model, rows: list[tuple[list[int], list[int]]]):
    """Per-token log-probabilities of each reply, and a mask that is 1 on the reply's tokens.

    rows: (prompt ids, reply ids). Shapes (rows, positions), aligned with the next token.
    """
    import mlx.core as mx

    width = max(len(p) + len(c) for p, c in rows)
    ids = mx.array([p + c + [0] * (width - len(p) - len(c)) for p, c in rows])
    mask = mx.array([[0.0] * (len(p) - 1) + [1.0] * len(c) + [0.0] * (width - len(p) - len(c))
                     for p, c in rows])  # fmt: skip
    logits = model(ids[:, :-1]).astype(mx.float32)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    picked = mx.take_along_axis(logp, ids[:, 1:, None], axis=-1)[..., 0]
    return picked, mask


def reference_logps(model, rows):
    """The same, from the starting model: the adapter switched off, then on again."""
    import mlx.core as mx

    grpo_model.set_lora_scale(model, 0.0)
    try:
        ref, _ = token_logps(model, rows)
        ref = mx.stop_gradient(ref)
        mx.eval(ref)
    finally:
        grpo_model.set_lora_scale(model, grpo_model.LORA_SCALE)
    return ref


def build_rows(ex, text, batch: list[dict], outs: list[dict], group: int):
    """Your reward and group_advantages on one step's answers.

    Returns (rows, advantages, rewards): rows are (prompt ids, reply ids) for the answers in
    groups that differ; a group whose answers all scored the same teaches nothing and is left out.
    """
    rewards = [float(ex.reward(o["text"], batch[i // group]["answer"], o["stopped"]))
               for i, o in enumerate(outs)]  # fmt: skip
    advantages = ex.group_advantages(rewards, group)
    rows, advs = [], []
    for i, p in enumerate(batch):
        g = slice(i * group, (i + 1) * group)
        if len(set(rewards[g])) < 2:
            continue
        prompt = text.prompt_ids(p["question"])
        for o, a in zip(outs[g], advantages[g], strict=True):
            reply = o["tokens"] + ([text.end_id] if o["stopped"] else [])
            rows.append((prompt, reply))
            advs.append(float(a))
    return rows, advs, rewards


# --- step 3: train (its own process) ---


def fit(ex, model, text, train_problems, cfg: dict, beta: float, group: int) -> list[dict]:
    """The GRPO loop, with your reward, group_advantages and grpo_loss. Returns one log per step.

    A function of its own so that the gradient function and the optimizer are gone when it
    returns.
    """
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    order = list(range(len(train_problems)))
    random.Random(SEED).shuffle(order)
    optimizer = optim.AdamW(learning_rate=LR, weight_decay=0.0)

    def loss_fn(model, rows, advs, ref):
        logp, mask = token_logps(model, rows)
        return ex.grpo_loss(logp, mx.stop_gradient(logp), ref, advs, mask, beta, CLIP_EPS)

    step_fn = nn.value_and_grad(model, loss_fn)  # the loss is differentiated, the extras ride along
    log = []
    per_step = cfg["per_step"]
    for s in range(cfg["steps"]):
        t0 = time.perf_counter()
        batch = [train_problems[order[(s * per_step + j) % len(order)]] for j in range(per_step)]
        model.eval()
        prompts = [text.prompt_ids(p["question"]) for p in batch for _ in range(group)]
        outs = generate(model, text, prompts, cfg["temp"], cfg["max_new"])
        t_gen = time.perf_counter() - t0
        rows, advs, rewards = build_rows(ex, text, batch, outs, group)
        model.train()
        kls, clips, losses, tokens = [], [], [], 0
        if rows:
            grads, n = None, 0
            for c in range(0, len(rows), CHUNK):
                part, adv = rows[c : c + CHUNK], mx.array(advs[c : c + CHUNK])
                ref = reference_logps(model, part)
                (loss, kl, clip), g = step_fn(model, part, adv, ref)
                grads = g if grads is None else tree_map(lambda a, b: a + b, grads, g)
                mx.eval(grads, loss, kl, clip)
                losses.append(loss.item())
                kls.append(kl.item())
                clips.append(clip.item())
                tokens += sum(len(p) + len(r) for p, r in part)
                n += 1
            optimizer.update(model, tree_map(lambda g, n=n: g / n, grads))
            mx.eval(model.parameters(), optimizer.state)
        mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
        log.append({
            "step": s + 1, "reward": round(mean(rewards), 4),
            "length": round(mean([len(o["tokens"]) for o in outs]), 1),
            "loss": round(mean(losses), 5), "kl": round(mean(kls), 6),
            "clip_fraction": round(mean(clips), 4), "answers_used": len(rows), "tokens": tokens,
            "gen_seconds": round(t_gen, 2), "seconds": round(time.perf_counter() - t0, 2),
        })  # fmt: skip
        if s % 5 == 0 or s == cfg["steps"] - 1:
            recent = log[-5:]
            print(f"  step {s + 1:>3}  reward {mean([x['reward'] for x in recent]):.3f}  "
                  f"length {log[-1]['length']:.0f}  KL {log[-1]['kl']:.4f}  "
                  f"answers used {len(rows)}", flush=True)  # fmt: skip
    return log


def reload_rows(text, test: list[dict]) -> list:
    """A few fixed rows (a test problem and its right answer) to check the saved adapter with."""
    return [(text.prompt_ids(p["question"]), text.encode(f"Answer: {p['answer']}"))
            for p in test[:RELOAD_N]]  # fmt: skip


def train_stage(tiny: bool, beta: float, group: int, folder: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    m7 = load_m07_train()
    ex = load_exercise(MODULE_DIR)
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    mx.random.seed(SEED)
    data = json.loads((outputs_dir() / "problems.json").read_text())
    cfg = {**settings(tiny), "per_step": problems_per_step(group, tiny)}
    print(f"Loading {grpo_model.model_path(tiny)} with a fresh adapter...", flush=True)
    model, text = grpo_model.load_model(tiny)
    params = sum(v.size for _, v in tree_flatten(model.parameters()))
    config = grpo_model.add_adapter(model)
    trainable = sum(v.size for _, v in tree_flatten(model.trainable_parameters()))
    print(f"GRPO: {cfg['steps']} steps of {cfg['per_step']} problems x {group} answers, "
          f"beta {beta}, learning rate {LR}", flush=True)  # fmt: skip
    start = time.perf_counter()
    log = fit(ex, model, text, data["train"], cfg, beta, group)
    seconds = time.perf_counter() - start
    model.eval()
    rows = reload_rows(text, data["test"])
    lp, mask = token_logps(model, rows)
    mx.eval(lp)
    grpo_model.save_adapter(model, config, folder / "adapter")
    tokens = sum(x["tokens"] for x in log)
    (folder / "train.json").write_text(json.dumps({
        "beta": beta, "group": group, "lr": LR, "steps": len(log), "per_step": cfg["per_step"],
        "temp": cfg["temp"], "max_new": cfg["max_new"], "clip_eps": CLIP_EPS,
        "trainable": trainable, "params": params,
        "trainable_pct": round(100 * trainable / params, 4),
        "train_seconds": round(seconds, 1),
        "gen_seconds": round(sum(x["gen_seconds"] for x in log), 1),
        "tokens_per_sec": round(tokens / seconds, 1) if seconds else 0.0,
        "log": log, "reload_logps": (lp * mask).sum(axis=1).tolist(),
        "peak_gb": round(m7.process_peak_gb(), 2),
    }, indent=1) + "\n")  # fmt: skip


# --- steps 2 and 4: measure (its own process) ---


def eval_stage(which: str, tiny: bool, folder: Path) -> None:
    """Greedy on the test problems, samples for pass@k, MMLU: saved replies, scored later."""
    import mlx.core as mx

    m7, m11 = load_m07_train(), load_m11_report()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    mx.random.seed(SEED)
    request = json.loads((folder / f"{which}.request.json").read_text())
    data = json.loads((outputs_dir() / "problems.json").read_text())
    cfg = settings(tiny)
    start = time.perf_counter()
    if which == "after":
        print("after: loading the model with your saved adapter...", flush=True)
        model, text = grpo_model.load_grpo_model(folder / "adapter", tiny)
    else:
        print(f"before: loading {grpo_model.model_path(tiny)}...", flush=True)
        model, text = grpo_model.load_model(tiny)
    model.eval()
    test = data["test"]
    print(f"{which}: {len(test)} test problems, greedy", flush=True)
    greedy = generate(model, text, [text.prompt_ids(p["question"]) for p in test], 0.0,
                      cfg["max_new"])  # fmt: skip
    sampled = test[: cfg["pass_n"]]
    k = cfg["pass_k"]
    print(f"{which}: {len(sampled)} problems x {k} samples, for pass@k", flush=True)
    flat = generate(model, text, [text.prompt_ids(p["question"]) for p in sampled for _ in
                                  range(k)], TEMP, cfg["max_new"])  # fmt: skip
    print(f"{which}: {len(request['mmlu'])} MMLU questions", flush=True)
    tok = getattr(text, "tok", None)
    letters = m11.letter_ids(tok, tiny)
    logprobs = []
    for prompt in request["mmlu"]:
        logits = model(mx.array([m11.mmlu_ids(tok, prompt, tiny)]))[0, -1].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        logprobs.append({L: round(logp[i].item(), 4)
                         for L, i in zip(m11.LETTERS, letters, strict=True)})  # fmt: skip
    reload = None
    if which == "after":
        lp, mask = token_logps(model, reload_rows(text, test))
        reload = (lp * mask).sum(axis=1).tolist()
    (folder / f"{which}.json").write_text(json.dumps({
        "key": request["key"],
        "greedy": [{"text": o["text"], "stopped": o["stopped"], "n_tokens": len(o["tokens"])}
                   for o in greedy],
        "samples": [[{"text": o["text"], "stopped": o["stopped"]} for o in flat[i * k:(i + 1) * k]]
                    for i in range(len(sampled))],
        "mmlu_logprobs": logprobs, "reload_logps": reload,
        "peak_gb": round(m7.process_peak_gb(), 2),
        "seconds": round(time.perf_counter() - start, 1),
    }) + "\n")  # fmt: skip


# --- step 5: compare, with your exercises ---


def score_eval(ex, ex11, gens: dict, test: list[dict], mmlu: list[dict], k: int) -> dict:
    """Per problem: right or not (your reward), in the format, stopped, length; pass@1 and
    pass@k from the samples (your pass_at_k); MMLU (your M11 pick_letter)."""
    per = {"accuracy": [], "format_rate": [], "stop_rate": [], "length": []}
    for g, p in zip(gens["greedy"], test, strict=True):
        per["accuracy"].append(float(ex.reward(g["text"], p["answer"], g["stopped"])))
        per["format_rate"].append(float(ex.extract_answer(g["text"]) is not None))
        per["stop_rate"].append(float(g["stopped"]))
        per["length"].append(float(g["n_tokens"]))
    per["pass_at_1"], per["pass_at_k"] = [], []
    for samples, p in zip(gens["samples"], test, strict=False):
        c = sum(int(ex.reward(s["text"], p["answer"], s["stopped"]) == 1.0) for s in samples)
        per["pass_at_1"].append(float(ex.pass_at_k(len(samples), c, 1)))
        per["pass_at_k"].append(float(ex.pass_at_k(len(samples), c, k)))
    per["mmlu"] = [float(ex11.pick_letter(lp) == q["answer"])
                   for lp, q in zip(gens["mmlu_logprobs"], mmlu, strict=True)]  # fmt: skip
    return per


NO_COST = ["format_rate", "mmlu"]  # must not get worse beyond noise


def pass_conditions(diffs: dict) -> dict:
    """Better on the test problems beyond noise, and nothing visible paid for it."""
    improved = diffs["accuracy"]["low"] > 0
    worse = [k for k in NO_COST if diffs[k]["high"] < 0]  # the whole interval below 0
    return {"improved": improved, "worse": worse, "passed": improved and not worse}


def compare(ex, ex11, before: dict, after: dict, test: list[dict], mmlu: list[dict], k) -> dict:
    m11 = load_m11_report()
    per = {w: score_eval(ex, ex11, g, test, mmlu, k) for w, g in (("before", before),
                                                                  ("after", after))}  # fmt: skip
    models = {w: {m: m11.interval(ex11, v) for m, v in p.items()} for w, p in per.items()}
    diffs = {}
    for m in per["before"]:
        d = ex11.paired_difference(per["after"][m], per["before"][m])
        diffs[m] = {key: round(float(v), 4) if key != "excludes_zero" else bool(v)
                    for key, v in d.items()}  # fmt: skip
    return {"models": models, "diffs": diffs, "pass": pass_conditions(diffs)}


# --- the whole run ---


def run_child(stage: str, args) -> None:
    cmd = [sys.executable, __file__, "--stage", stage, "--beta", str(args.beta),
           "--group", str(args.group)]  # fmt: skip
    code = subprocess.run(cmd + (["--tiny"] if args.tiny else [])).returncode
    if code < 0:  # stopped by a signal: on a Mac that's almost always macOS freeing memory
        raise StageFailed(
            f"The {stage} step was stopped by macOS, most likely because the Mac ran out of "
            "memory. Close the lesson notebook and other big apps, then run train.py again (it "
            "reuses what's saved)."
        )
    if code != 0:
        raise StageFailed(f"The {stage} step stopped (see its message above).")


def mmlu_questions(tiny: bool) -> list[dict]:
    rows = [json.loads(x) for x in (M11_DIR / "data" / "mmlu.jsonl").read_text().splitlines()]
    return rows[: TINY["mmlu"]] if tiny else rows


def measure(which: str, args, ex11, folder: Path, mmlu: list[dict]) -> dict:
    adapter = folder / "adapter" if which == "after" else None
    key = eval_key(which, args.tiny, adapter)
    path = folder / f"{which}.json"
    saved = load_cached(path, key)
    if saved is not None:
        print(f"{which}: reusing the replies saved last time (nothing they depend on changed).")
        return saved
    request = {"key": key, "mmlu": [ex11.mmlu_prompt(q) for q in mmlu]}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{which}.request.json").write_text(json.dumps(request))
    run_child(f"eval-{which}", args)
    return load_cached(path, key)


def run(args) -> dict:
    start = time.perf_counter()
    ex, ex11 = load_exercise(MODULE_DIR), load_exercise(M11_DIR)
    preflight(ex)
    preflight_m11(ex11)
    train, test = write_problems(args.tiny)
    print(f"{len(train)} training problems, {len(test)} test problems -> "
          f"{outputs_dir() / 'problems.json'}", flush=True)  # fmt: skip
    folder = run_dir(args)
    folder.mkdir(parents=True, exist_ok=True)
    mmlu = mmlu_questions(args.tiny)
    before = measure("before", args, ex11, outputs_dir(), mmlu)
    run_child("train", args)
    trained = json.loads((folder / "train.json").read_text())
    after = measure("after", args, ex11, folder, mmlu)
    reload_diff = max(abs(a - b) for a, b in zip(trained["reload_logps"], after["reload_logps"],
                                                  strict=True))  # fmt: skip
    cfg = settings(args.tiny)
    result = compare(ex, ex11, before, after, test, mmlu, cfg["pass_k"])
    log = trained["log"]
    return {
        "model": "tiny" if args.tiny else grpo_model.MODEL,
        "n_test": len(test), "n_train": len(train), "mmlu_n": len(mmlu),
        "pass_n": cfg["pass_n"], "pass_k": cfg["pass_k"],
        **{k: trained[k] for k in ("beta", "group", "lr", "steps", "per_step", "temp", "max_new",
                                   "clip_eps", "trainable", "params", "trainable_pct",
                                   "train_seconds", "gen_seconds", "tokens_per_sec")},
        "first_kl": log[0]["kl"], "mean_kl": round(sum(x["kl"] for x in log) / len(log), 6),
        "first_reward": log[0]["reward"],
        "mean_reward": round(sum(x["reward"] for x in log[-10:]) / len(log[-10:]), 4),
        "train_log": log,
        "reload_max_diff": round(reload_diff, 6), "reload_ok": reload_diff <= 1e-3,
        **result,
        "accuracy": result["models"]["after"]["accuracy"]["value"],
        "accuracy_gain": result["diffs"]["accuracy"]["diff"],
        "peak_mem_gb": round(max(before["peak_gb"], trained["peak_gb"], after["peak_gb"]), 2),
        "seconds": round(time.perf_counter() - start, 1),
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
        "problems_sha256": _sha256(outputs_dir() / "problems.json"),
    }  # fmt: skip


ROWS = [  # (label, metric, how to show it)
    ("accuracy (greedy)", "accuracy", "pct"), ("Answer: format", "format_rate", "pct"),
    ("stopped", "stop_rate", "pct"), ("tokens per answer", "length", "num"),
    ("pass@1 (sampled)", "pass_at_1", "pct"), ("pass@k (sampled)", "pass_at_k", "pct"),
    ("MMLU", "mmlu", "pct"),
]  # fmt: skip


def _fmt(x: float, kind: str) -> str:
    return f"{100 * x:.1f}%" if kind == "pct" else f"{x:.0f}"


def markdown(r: dict) -> str:
    lines = [
        "# M13 report: the model before and after GRPO", "",
        f"{r['n_test']} test problems it never trained on (pass@1 and pass@{r['pass_k']} from "
        f"{r['pass_k']} samples on the first {r['pass_n']}), {r['mmlu_n']} MMLU questions. "
        "Each number: the mean, then its 95% interval.", "",
        "| | before | after | after minus before |", "|---|---|---|---|",
    ]  # fmt: skip
    for label, key, kind in ROWS:
        b, a, d = r["models"]["before"][key], r["models"]["after"][key], r["diffs"][key]
        scale = 100 if kind == "pct" else 1
        star = " *" if d["excludes_zero"] else ""
        cells = [f"{_fmt(m['value'], kind)} ({_fmt(m['low'], kind)}–{_fmt(m['high'], kind)})"
                 for m in (b, a)]  # fmt: skip
        change = (f"{scale * d['diff']:+.1f} ({scale * d['low']:+.1f} to "
                  f"{scale * d['high']:+.1f}){star}")  # fmt: skip
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {change} |")
    p = r["pass"]
    lines += [
        "", "\\* the interval leaves out 0.", "",
        f"Training: {r['steps']} steps of {r['per_step']} problems x {r['group']} answers, beta "
        f"{r['beta']}. Reward {r['first_reward']:.2f} at step 1, {r['mean_reward']:.2f} over the "
        f"last 10 steps; mean KL {r['mean_kl']:.4f}. {r['train_seconds']:.0f}s, of which "
        f"{r['gen_seconds']:.0f}s writing answers. Peak {r['peak_mem_gb']:.1f} GB.",
        "", "Passed." if p["passed"] else
        f"Not passed: improved={p['improved']}, worse on {p['worse'] or 'nothing'}.",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--beta", type=float, default=BETA, help=f"the KL weight (default {BETA})")
    ap.add_argument("--group", type=int, default=GROUP, help=f"answers per problem ({GROUP})")
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    ap.add_argument("--stage", help=argparse.SUPPRESS)  # internal: one step, in its own process
    args = ap.parse_args()
    if args.tiny and args.group == GROUP:
        args.group = TINY["group"]
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("train.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    folder = run_dir(args)
    stages = {
        "eval-before": lambda: eval_stage("before", args.tiny, outputs_dir()),
        "train": lambda: train_stage(args.tiny, args.beta, args.group, folder),
        "eval-after": lambda: eval_stage("after", args.tiny, folder),
    }
    try:
        if args.stage:
            stages[args.stage]()
            return 0
        s = run(args)
    except (MissingStep, StageFailed, ExerciseError) as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. {m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=grpo_model.MODEL, size="about 3 GB")
    out = run_dir(args)
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")
    (out / "report.md").write_text(markdown(s))
    with (outputs_dir() / "runs.jsonl").open("a") as f:
        keep = ("beta", "group", "accuracy", "accuracy_gain", "mean_kl", "peak_mem_gb", "seconds",
                "tiny")  # fmt: skip
        f.write(json.dumps({k: s[k] for k in keep} | {"pass": s["pass"]}) + "\n")
    print()
    print(markdown(s))
    if out != outputs_dir():
        print(f"A stretch run: saved in {out}, not graded. Run train.py without flags before "
              "make check M=13.")  # fmt: skip
    else:
        print(f"Saved {out / 'run.json'} in {s['seconds']:.0f}s. Next: make check M=13")
    return 0


if __name__ == "__main__":
    sys.exit(main())
