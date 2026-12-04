"""Serve your rewrite assistant and test it the way you'd test any model service. About 3 minutes.

    uv run python modules/m15_serve/bench.py          # after M14 (needs `brew install llama.cpp`)
    uv run python modules/m15_serve/bench.py --tiny   # a fake server, seconds

Starts llama-server on your M14 file (outputs/m14/rewrite-q4_k_m.gguf, 8 slots of 1024 tokens),
then, with your exercises:
1. Smoke test: 12 requests, every reply checked by your validate_reply and by the course.
2. Streaming: M5's 50 test sentences streamed and not; the text must be the same.
3. Throughput vs latency: 1, 4 and 8 users at once.
4. Prompt caching: a long system prompt with the cache off, then on.
5. Context: a conversation too long for a slot; your fit_history makes it fit.
6. Fine-tuning vs prompting: Qwen2.5-1.5B-Instruct, told the format and given examples.
7. chat.py, run on two sentences.
Then outputs/m15/run.json and report.md. The server is always stopped at the end.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M5_DIR = ROOT / "modules" / "m05_full_finetune"
M7_DIR = ROOT / "modules" / "m07_lora_tools"
M10_DIR = ROOT / "modules" / "m10_sft"
M11_DIR = ROOT / "modules" / "m11_evaluation"
M14_DIR = ROOT / "modules" / "m14_export"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(M10_DIR))
sys.path.insert(0, str(M14_DIR))
sys.path.insert(0, str(MODULE_DIR))

import client  # noqa: E402
import fake_server  # noqa: E402
import gguf_file  # noqa: E402
import reply_format  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

MODEL_FILE = "rewrite-q4_k_m.gguf"
SLOTS = 8  # requests served at once
CONTEXT = 8192  # shared by the slots: 1024 tokens each
SLOT_TOKENS = CONTEXT // SLOTS
MAX_TOKENS = 96  # as M10 to M14
USERS = (1, 4, 8)
N_THROUGHPUT = 48  # sentences sent at each number of users
N_EXAMPLES = 15  # examples in the few-shot prompt (from M5's train set, never the test set)
N_CACHE = 6  # requests measured with the cache off, and on
EXCHANGES = 20  # the long conversation: about 1100 tokens, more than a slot holds
SHORT = 5  # max_tokens for the smoke test's cut-off request
TINY = {"sentences": 6, "slot_tokens": 300, "examples": 3}


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


class MissingStep(Exception):
    """Something this needs isn't there yet."""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_m07_train():
    return _load(M7_DIR / "train.py", "m07_train")


def outputs_root() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs")


def outputs_dir() -> Path:
    return outputs_root() / "m15"


def m14_dir() -> Path:
    return outputs_root() / "m14"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return _sha256(folder / "exercises.py")


def load_exercises():
    """Yours: M15's, and M5's and M11's for scoring the comparison."""
    return load_exercise(MODULE_DIR), load_exercise(M5_DIR), load_exercise(M11_DIR)


# --- checks before any server starts ---


def preflight(ex) -> None:
    """Call every exercise once on something tiny, so an unwritten one stops us first."""
    body = ex.chat_request([{"role": "user", "content": "hi"}], 5)
    if not isinstance(body, dict) or "messages" not in body:
        raise ExerciseError(f"chat_request should return a dict with messages, not {body!r} "
                            "(exercise 1)")  # fmt: skip
    pieces = list(ex.read_stream(['data: {"choices":[{"delta":{"content":"a"}}]}', "data: [DONE]"]))
    if pieces != ["a"]:
        raise ExerciseError(f"read_stream gave {pieces!r} for one piece 'a' (exercise 2)")
    msgs = [{"role": "user", "content": "a"}]
    if ex.fit_history(msgs, len, 5) != msgs:
        raise ExerciseError("fit_history should return a short conversation as it is (exercise 3)")
    p = ex.percentile([1.0, 2.0], 50)
    if not isinstance(p, int | float):
        raise ExerciseError(f"percentile should return a number, not {p!r} (exercise 4)")
    problems = ex.validate_reply({"choices": []}, 5)
    if not isinstance(problems, list):
        raise ExerciseError(f"validate_reply should return a list, not {problems!r} (exercise 5)")
    if ex.with_retries(lambda: 7, sleep=lambda s: None) != 7:
        raise ExerciseError("with_retries should return what call() returns (exercise 6)")


def check_prerequisites(tiny: bool) -> None:
    """Your M14 file, from a real (not --tiny) run, unchanged since; and llama.cpp."""
    if tiny:
        return
    run_file, model = m14_dir() / "run.json", m14_dir() / MODEL_FILE
    export = "uv run python modules/m14_export/export.py"
    if not run_file.exists() or not model.exists():
        raise MissingStep(f"M15 serves your M14 file, and {model} isn't there yet. Run M14's "
                          f"export.py first: {export}")  # fmt: skip
    run = json.loads(run_file.read_text())
    if run.get("tiny"):
        raise MissingStep(f"Your last M14 run was a --tiny one. Run it without --tiny: {export}")
    want = run.get("quantize", {}).get("files", {}).get("q4_k_m", {}).get("sha256")
    if want != _sha256(model):
        raise MissingStep(f"{model} has changed since M14's run. Run M14's export.py again: "
                          f"{export}")  # fmt: skip
    try:
        gguf_file.llama_tools()
    except gguf_file.MissingTool as e:
        raise MissingStep(str(e)) from e


# --- the data ---


def load_data(tiny: bool) -> dict:
    """M5's test sentences and their plain rewrites; the few-shot prompt, from M5's train set."""
    test = [json.loads(x) for x in (M5_DIR / "data" / "test.jsonl").read_text().splitlines()]
    train = [json.loads(x) for x in (M5_DIR / "data" / "train.jsonl").read_text().splitlines()]
    buzz = [w for w in (M5_DIR / "data" / "buzzwords.txt").read_text().splitlines() if w.strip()]
    if tiny:
        test = test[: TINY["sentences"]]
    examples = [f"User: {p['jargon']}\nPlain: {p['plain']}\nRemoved: "
                f"{', '.join(reply_format.found_buzzwords(p['jargon'], buzz)) or 'none'}"
                for p in train[: TINY["examples"] if tiny else N_EXAMPLES]]  # fmt: skip
    return {
        "sentences": [p["jargon"] for p in test], "plain": [p["plain"] for p in test],
        "buzzwords": buzz,
        "few_shot": reply_format.SYSTEM + "\n\nExamples:\n\n" + "\n\n".join(examples),
    }  # fmt: skip


def messages(sentence: str, system: str = reply_format.SYSTEM) -> list[dict]:
    return [{"role": "system", "content": system}, {"role": "user", "content": sentence}]


def ask(ex, url: str, msgs: list[dict], max_tokens: int = MAX_TOKENS, **extra) -> tuple:
    """One request built with your chat_request: (seconds, reply)."""
    start = time.perf_counter()
    r = client.post_json(
        url, "/v1/chat/completions", {**ex.chat_request(msgs, max_tokens), **extra}
    )
    return time.perf_counter() - start, r


def content(r: dict) -> str:
    return r["choices"][0]["message"]["content"]


def course_check(r: dict, max_tokens: int) -> list[str]:
    """The course's own reading of a reply, to compare with your validate_reply."""
    problems = []
    choices = r.get("choices") or []
    if len(choices) != 1:
        return ["not one choice"]
    text = choices[0].get("message", {}).get("content") or ""
    if choices[0].get("finish_reason") != "stop":
        problems.append("did not stop by itself")
    if reply_format.parse_plain(text) is None:
        problems.append("not in the format")
    if r.get("usage", {}).get("completion_tokens", 0) > max_tokens:
        problems.append("too many tokens")
    return problems


# --- 1. the smoke test ---


def smoke(ex, url: str, data: dict, tiny: bool) -> dict:
    """12 requests; each checked by your validate_reply and by the course."""
    rows = []

    def record(kind, r, max_tokens, expect_problem=False):
        rows.append({"kind": kind, "reply": content(r), "yours": ex.validate_reply(r, max_tokens),
                     "course": course_check(r, max_tokens),
                     "expect_problem": expect_problem})  # fmt: skip

    for s in (data["sentences"] * 2)[:8]:
        record("sentence", ask(ex, url, messages(s))[1], MAX_TOKENS)
    # streamed: checked by the course for the format, and against the same request not streamed
    s = data["sentences"][0]
    streamed = "".join(ex.read_stream(client.post_stream(url, ex.chat_request(
        messages(s), MAX_TOKENS, stream=True))))  # fmt: skip
    plain = content(ask(ex, url, messages(s))[1])
    ok = reply_format.parse_plain(streamed) is not None and streamed == plain
    rows.append({"kind": "streamed", "reply": streamed, "yours": None,
                 "course": [] if ok else ["streamed text differs or not in the format"],
                 "expect_problem": False})  # fmt: skip
    # multi-turn: three exchanges, the model's own replies kept
    msgs = [{"role": "system", "content": reply_format.SYSTEM}]
    for s in data["sentences"][1:4]:
        msgs.append({"role": "user", "content": s})
        _, r = ask(ex, url, msgs)
        msgs.append({"role": "assistant", "content": content(r)})
    record("multi-turn", r, MAX_TOKENS)
    # cut off: your validate_reply must report a problem here
    record("cut-off", ask(ex, url, messages(data["sentences"][0]), SHORT)[1], SHORT,
           expect_problem=True)  # fmt: skip
    # oversized: a 400, then fine once your fit_history has trimmed it
    count = client.count_tokens(url)
    long_msgs = [{"role": "system", "content": reply_format.SYSTEM}]
    for i in range(60):
        long_msgs += [{"role": "user", "content": data["sentences"][i % len(data["sentences"])]},
                      {"role": "assistant", "content": content(r)}]  # fmt: skip
    long_msgs.append({"role": "user", "content": data["sentences"][0]})
    status = 200
    try:
        ask(ex, url, long_msgs)
    except urllib.error.HTTPError as e:
        status = e.code
    trimmed = ex.fit_history(long_msgs, count, slot_tokens(tiny) - MAX_TOKENS)
    _, r = ask(ex, url, trimmed)
    record("oversized, trimmed", r, MAX_TOKENS)
    rows[-1]["raw_status"] = status
    good = [x for x in rows if not x["expect_problem"]]
    flags = {
        "all_good_by_course": all(not x["course"] for x in good),
        "yours_agrees": all(x["yours"] == [] for x in good if x["yours"] is not None),
        "catches_cut_off": all(bool(x["yours"]) for x in rows if x["expect_problem"]),
        "oversized_400": status == 400,
        "trimmed_ok": not rows[-1]["course"],
    }
    return {"requests": rows, "flags": flags}


def slot_tokens(tiny: bool) -> int:
    return TINY["slot_tokens"] if tiny else SLOT_TOKENS


# --- 2. streaming ---


def streaming(ex, url: str, data: dict) -> dict:
    """Each sentence streamed and not, one at a time: the same text? How soon the first piece?"""
    same, first = 0, []
    for s in data[
        "sentences"
    ]:  # streamed first, so its prompt is new to the server, as a user's is
        start, pieces, t_first = time.perf_counter(), [], None
        for piece in ex.read_stream(client.post_stream(url, ex.chat_request(
                messages(s), MAX_TOKENS, stream=True))):  # fmt: skip
            if t_first is None:
                t_first = time.perf_counter() - start
            pieces.append(piece)
        first.append(1000 * (t_first or 0.0))
        plain = content(ask(ex, url, messages(s))[1])
        same += "".join(pieces) == plain
    return {"n": len(data["sentences"]), "same": same,
            "ttft_p50_ms": round(ex.percentile(first, 50), 1),
            "ttft_p95_ms": round(ex.percentile(first, 95), 1)}  # fmt: skip


# --- 3. throughput vs latency ---


def throughput(ex, url: str, data: dict) -> dict:
    """The same sentences with 1, 4 and 8 users sending at once."""
    n = len(data["sentences"])
    sentences = [data["sentences"][i % n] for i in range(N_THROUGHPUT)]
    out, alone = {}, None
    for users in USERS:
        start = time.perf_counter()
        with ThreadPoolExecutor(users) as pool:
            results = list(pool.map(lambda s: ask(ex, url, messages(s)), sentences))
        wall = time.perf_counter() - start
        lat = [1000 * t for t, _ in results]
        texts = [content(r) for _, r in results]
        alone = alone or texts
        tokens = sum(r["usage"]["completion_tokens"] for _, r in results)
        out[str(users)] = {
            "tokens_per_sec": round(tokens / wall, 1),
            "requests_per_sec": round(len(results) / wall, 2),
            "p50_ms": round(ex.percentile(lat, 50), 1), "p95_ms": round(ex.percentile(lat, 95), 1),
            "same_as_one_user": sum(a == b for a, b in zip(alone, texts, strict=True)),
            "n": len(results),
        }  # fmt: skip
    return {
        "users": out,
        "speedup_8": round(out["8"]["tokens_per_sec"] / out["1"]["tokens_per_sec"], 2),
    }


# --- 4. prompt caching ---


def caching(ex, url: str, data: dict) -> dict:
    """The few-shot system prompt: with the cache off, every request reads it all again."""
    n = len(data["sentences"])
    sentences = [data["sentences"][(10 + i) % n] for i in range(N_CACHE + 1)]

    def measure(batch, cache):
        rows = []
        for s in batch:
            t, r = ask(ex, url, messages(s, data["few_shot"]), cache_prompt=cache)
            timings = r["timings"]
            rows.append({"prompt_n": timings["prompt_n"], "prompt_ms": timings["prompt_ms"],
                         "ms": 1000 * t})  # fmt: skip
        return {k: round(sum(x[k] for x in rows) / len(rows), 1) for k in rows[0]}

    off = measure(sentences[1:], cache=False)
    warm = measure(sentences[:1], cache=True)  # fills the cache: reported, not averaged in
    on = measure(sentences[1:], cache=True)
    return {"off": off, "warm_up": warm, "on": on,
            "prompt_tokens": ask(ex, url, messages(sentences[0], data["few_shot"]), 1)[1]["usage"][
                "prompt_tokens"],
            "share": round(on["prompt_n"] / off["prompt_n"], 4),
            "speedup": round(off["prompt_ms"] / max(on["prompt_ms"], 1e-6), 2)}  # fmt: skip


# --- 5. context ---


def context(ex, url: str, data: dict, tiny: bool) -> dict:
    """A long conversation: too long for a slot as it is; fine once fit_history has trimmed it."""
    count = client.count_tokens(url)
    budget = slot_tokens(tiny) - MAX_TOKENS
    msgs = [{"role": "system", "content": reply_format.SYSTEM}]
    for i in range(EXCHANGES):
        msgs.append({"role": "user", "content": data["sentences"][i % len(data["sentences"])]})
        _, r = ask(ex, url, ex.fit_history(msgs, count, budget))
        msgs.append({"role": "assistant", "content": content(r)})
    msgs.append({"role": "user", "content": data["sentences"][0]})
    raw_status, raw_tokens = 200, None
    try:
        ask(ex, url, msgs)
    except urllib.error.HTTPError as e:
        raw_status = e.code
        raw_tokens = client.error_body(e).get("error", {}).get("n_prompt_tokens")
    trimmed = ex.fit_history(msgs, count, budget)
    _, r = ask(ex, url, trimmed)
    return {"exchanges": EXCHANGES, "raw_status": raw_status, "raw_tokens": raw_tokens,
            "slot_tokens": slot_tokens(tiny), "budget": budget,
            "kept_exchanges": (len(trimmed) - 2) // 2, "trimmed_tokens": count(trimmed),
            "system_kept": trimmed[0]["role"] == "system", "newest_kept": trimmed[-1] == msgs[-1],
            "trimmed_ok": not course_check(r, MAX_TOKENS), "reply": content(r)}  # fmt: skip


# --- the server ---


def make_server(tiny: bool):
    if tiny:
        return fake_server.FakeServer(slot_tokens=TINY["slot_tokens"])
    return gguf_file.Server(m14_dir() / MODEL_FILE, log=outputs_dir() / "llama-server.log",
                            context=CONTEXT, parallel=SLOTS)  # fmt: skip


def servers_left() -> list[int]:
    """llama-server processes this run started and didn't stop (there should be none)."""
    if not shutil.which("pgrep"):
        return []
    out = subprocess.run(["pgrep", "-P", str(os.getpid()), "llama-server"],
                         capture_output=True, text=True).stdout  # fmt: skip
    return [int(x) for x in out.split()]


# --- the whole run ---


def run(args) -> dict:
    start = time.perf_counter()
    ex, ex5, ex11 = load_exercises()
    preflight(ex)
    check_prerequisites(args.tiny)
    outputs_dir().mkdir(parents=True, exist_ok=True)
    data = load_data(args.tiny)
    r = {}
    with make_server(args.tiny) as srv:
        url = srv.url
        print("1. smoke test: 12 requests", flush=True)
        r["smoke"] = smoke(ex, url, data, args.tiny)
        print(f"2. streaming: {len(data['sentences'])} sentences, streamed and not", flush=True)
        r["streaming"] = streaming(ex, url, data)
        print("3. throughput vs latency: 1, 4 and 8 users at once", flush=True)
        r["throughput"] = throughput(ex, url, data)
        print("4. prompt caching: off, then on", flush=True)
        r["caching"] = caching(ex, url, data)
        print(f"5. context: a {EXCHANGES}-exchange conversation", flush=True)
        r["context"] = context(ex, url, data, args.tiny)
    r["servers_left"] = servers_left()
    r.update({
        "tiny": args.tiny,
        "model_file": None if args.tiny else str(m14_dir() / MODEL_FILE),
        "model_sha256": None if args.tiny else _sha256(m14_dir() / MODEL_FILE),
        "slots": SLOTS, "context_tokens": CONTEXT, "max_tokens": MAX_TOKENS,
        "seconds": round(time.perf_counter() - start, 1),
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
    })  # fmt: skip
    r["pass"] = pass_conditions(r)
    return r


def pass_conditions(r: dict) -> dict:
    p = {
        **r["smoke"]["flags"],
        "streamed_same": r["streaming"]["same"] == r["streaming"]["n"],
        "throughput_8x_1": r["throughput"]["speedup_8"] >= 1.5,
        "cache_saves": r["caching"]["share"] <= 0.10,
        "no_server_left": not r["servers_left"],
        "not_tiny": not r["tiny"],
    }
    return {**p, "passed": all(p.values())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a fake server, seconds")
    args = ap.parse_args()
    m7 = load_m07_train()
    try:
        s = run(args)
    except (MissingStep, ExerciseError, gguf_file.ServerFailed) as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. {m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except ConnectionError as e:
        print(f"Lost the server: {e}. Run bench.py again.")
        return 1
    out = outputs_dir()
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s["pass"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
