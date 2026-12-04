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
INSTRUCT = "Qwen/Qwen2.5-1.5B-Instruct"  # the comparison: Qwen's own instruction-tuned model
INSTRUCT_FILE = "instruct-q4_k_m.gguf"
FORMAT_MIN = 0.95
SPEEDUP_MIN = 1.5  # tokens/s with 8 users at once, against 1
CACHE_SHARE_MAX = 0.10  # prompt tokens read with the cache, against without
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


# --- 6. fine-tuning vs prompting ---


def instruct_key() -> str:
    folder = M14_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256(f"{INSTRUCT}:{_sha256(folder / 'exercises.py')}".encode()).hexdigest()[
        :16
    ]


def instruct_stage() -> None:
    """Qwen2.5-1.5B-Instruct as a Q4_K_M GGUF, written with your M14 exercises (its own process)."""
    import mlx.core as mx
    from huggingface_hub import snapshot_download
    from mlx.utils import tree_flatten
    from mlx_lm import load

    m7 = load_m07_train()
    export = _load(M14_DIR / "export.py", "m14_export")
    ex14 = load_exercise(M14_DIR)
    mx.set_cache_limit(2 * 1024**3)
    print(f"instruct: loading {INSTRUCT} (downloads about 3 GB the first time)", flush=True)
    model, _ = load(INSTRUCT)
    weights = dict(tree_flatten(model.parameters()))
    del model
    src = Path(snapshot_download(INSTRUCT, allow_patterns=["*.json", "merges.txt", "vocab.json"]))
    config = json.loads((src / "config.json").read_text())
    vocab = ex14.build_vocab(json.loads((src / "tokenizer.json").read_text()),
                             int(weights["model.embed_tokens.weight"].shape[0]))  # fmt: skip
    template = json.loads((src / "tokenizer_config.json").read_text())["chat_template"]
    f16 = outputs_dir() / "instruct-f16.gguf"
    print("instruct: writing the GGUF file with your M14 exercises", flush=True)
    gguf_file.write_gguf(f16, export.to_gguf_tensors(ex14, weights), ex14.gguf_settings(config),
                         vocab, template, "qwen2.5-1.5b-instruct")  # fmt: skip
    del weights
    print("instruct: llama-quantize to Q4_K_M", flush=True)
    out = outputs_dir() / INSTRUCT_FILE
    done = subprocess.run(["llama-quantize", str(f16), str(out), "Q4_K_M"],
                          capture_output=True, text=True)  # fmt: skip
    f16.unlink()
    if done.returncode != 0:
        raise SystemExit("llama-quantize failed:\n" + "\n".join(done.stderr.splitlines()[-10:]))
    (outputs_dir() / "instruct.json").write_text(json.dumps({
        "key": instruct_key(), "bytes": out.stat().st_size,
        "peak_gb": round(m7.process_peak_gb(), 2)}) + "\n")  # fmt: skip


def instruct_file() -> dict:
    """The comparison file, made again only when your M14 exercises change."""
    saved = outputs_dir() / "instruct.json"
    if saved.exists() and (outputs_dir() / INSTRUCT_FILE).exists():
        info = json.loads(saved.read_text())
        if info.get("key") == instruct_key():
            print("6. reusing the Qwen2.5-1.5B-Instruct file made last time", flush=True)
            return info
    code = subprocess.run([sys.executable, __file__, "--stage", "instruct"]).returncode
    if code != 0:
        raise MissingStep("Making the Qwen2.5-1.5B-Instruct file stopped (see above). Run "
                          "bench.py again.")  # fmt: skip
    return json.loads(saved.read_text())


def answers(ex, url: str, data: dict, system: str) -> dict:
    """Each test sentence once, greedy: the replies, and the prompt's length."""
    rows = []
    for s in data["sentences"]:
        t, r = ask(ex, url, messages(s, system))
        rows.append({"text": content(r), "stopped": r["choices"][0]["finish_reason"] == "stop",
                     "ms": 1000 * t, "prompt_tokens": r["usage"]["prompt_tokens"]})  # fmt: skip
    return {"rows": rows}


def score(ex, ex5, ex11, raws: dict, data: dict) -> dict:
    """Format, chrF and buzzword-free per model, with your M5 and M11 code."""
    m11 = _load(M11_DIR / "report.py", "m11_report")
    per, models = {}, {}
    for name, raw in raws.items():
        p = {"format_rate": [], "chrf": [], "buzzword_free": []}
        for row, plain in zip(raw["rows"], data["plain"], strict=True):
            parsed = reply_format.parse_plain(row["text"])
            rewrite = parsed if parsed is not None else row["text"]
            p["format_rate"].append(float(parsed is not None and row["stopped"]))
            p["chrf"].append(float(ex5.chrf(rewrite, plain)))
            p["buzzword_free"].append(float(ex5.count_buzzwords(rewrite, data["buzzwords"]) == 0))
        per[name] = p
        models[name] = {k: m11.interval(ex11, v) for k, v in p.items()}
        models[name]["prompt_tokens"] = round(
            sum(x["prompt_tokens"] for x in raw["rows"]) / len(raw["rows"]), 1)  # fmt: skip
        models[name]["p50_ms"] = round(ex.percentile([x["ms"] for x in raw["rows"]], 50), 1)
    diffs = {}
    for k in ("format_rate", "chrf", "buzzword_free"):
        d = ex11.paired_difference(per["finetuned"][k], per["few_shot"][k])
        diffs[k] = {key: round(float(v), 4) if key != "excludes_zero" else bool(v)
                    for key, v in d.items()}  # fmt: skip
    return {"models": models, "finetuned_minus_few_shot": diffs}


# --- 7. chat.py ---


def chat_check(url: str) -> dict:
    """Run chat.py against the server, two sentences on its input: did both replies come back?"""
    lines = ["We need to leverage our synergies going forward.",
             "Let's circle back offline to touch base on the deliverables.", "/quit"]  # fmt: skip
    done = subprocess.run([sys.executable, str(MODULE_DIR / "chat.py"), "--url", url],
                          input="\n".join(lines) + "\n", capture_output=True, text=True,
                          timeout=180, env={**os.environ, "PYTHONPATH": str(ROOT)})  # fmt: skip
    replies = done.stdout.count("ms to the first word")
    return {"replies": replies, "ok": done.returncode == 0 and replies == 2,
            "output": done.stdout[-1500:]}  # fmt: skip


# --- the whole run ---


def run(args) -> dict:
    start = time.perf_counter()
    ex, ex5, ex11 = load_exercises()
    preflight(ex)
    check_prerequisites(args.tiny)
    outputs_dir().mkdir(parents=True, exist_ok=True)
    data = load_data(args.tiny)
    r, raws = {}, {}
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
        print("6. your fine-tuned model on M5's test sentences", flush=True)
        raws["finetuned"] = answers(ex, url, data, reply_format.SYSTEM)
        if args.tiny:  # no real Instruct model: the fake stands in, to run the scoring code
            raws["instruct"] = answers(ex, url, data, reply_format.SYSTEM)
            raws["few_shot"] = answers(ex, url, data, data["few_shot"])
        print("7. chat.py, two sentences", flush=True)
        r["chat"] = chat_check(url)
        r["chat_ok"] = r["chat"]["ok"]
    if not args.tiny:
        r["instruct"] = instruct_file()
        log = outputs_dir() / "llama-server.log"
        server = gguf_file.Server(outputs_dir() / INSTRUCT_FILE, log=log, context=CONTEXT)
        with server:
            print("6. Qwen2.5-1.5B-Instruct, told the format, then given examples", flush=True)
            raws["instruct"] = answers(ex, server.url, data, reply_format.SYSTEM)
            raws["few_shot"] = answers(ex, server.url, data, data["few_shot"])
    r["compare"] = score(ex, ex5, ex11, raws, data)
    r["servers_left"] = servers_left()
    peaks = [load_m07_train().process_peak_gb(), r.get("instruct", {}).get("peak_gb", 0.0)]
    r.update({
        "tiny": args.tiny,
        "model_file": None if args.tiny else str(m14_dir() / MODEL_FILE),
        "model_sha256": None if args.tiny else _sha256(m14_dir() / MODEL_FILE),
        "slots": SLOTS, "context_tokens": CONTEXT, "max_tokens": MAX_TOKENS,
        "n_sentences": len(data["sentences"]), "n_examples": data["few_shot"].count("User: "),
        "latency_p50_ms": r["throughput"]["users"]["1"]["p50_ms"],
        "ttft_p50_ms": r["streaming"]["ttft_p50_ms"],
        "throughput_8_tok_s": r["throughput"]["users"]["8"]["tokens_per_sec"],
        "cache_speedup": r["caching"]["speedup"],
        "format_rate": r["compare"]["models"]["finetuned"]["format_rate"]["value"],
        "peak_mem_gb": round(max(peaks), 2),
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
        "throughput_8x_1": r["throughput"]["speedup_8"] >= SPEEDUP_MIN,
        "cache_saves": r["caching"]["share"] <= CACHE_SHARE_MAX,
        "format": r["format_rate"] >= FORMAT_MIN,
        "chat_ok": r["chat_ok"],
        "no_server_left": not r["servers_left"],
        "not_tiny": not r["tiny"],
    }
    return {**p, "passed": all(p.values())}


LABELS = {"finetuned": "your fine-tuned model", "instruct": "Instruct, told the format",
          "few_shot": "Instruct + examples"}  # fmt: skip


def markdown(r: dict) -> str:
    tp, ca, cx, st = r["throughput"]["users"], r["caching"], r["context"], r["streaming"]
    lines = [
        "# M15 report: your rewrite assistant, served", "",
        f"llama-server, {r['slots']} slots sharing {r['context_tokens']} tokens; greedy, "
        f"at most {r['max_tokens']} tokens a reply.", "",
        "## Throughput vs latency", "",
        "| users at once | tokens/s (all users) | requests/s | latency p50 | p95 "
        "| same as one user |",
        "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for users, row in tp.items():
        lines.append(f"| {users} | {row['tokens_per_sec']:.0f} | {row['requests_per_sec']:.1f} | "
                     f"{row['p50_ms']:.0f} ms | {row['p95_ms']:.0f} ms | "
                     f"{row['same_as_one_user']} of {row['n']} |")  # fmt: skip
    lines += [
        "", f"Streaming: the first word after {st['ttft_p50_ms']:.0f} ms (p50); streamed text "
        f"the same as not streamed for {st['same']} of {st['n']} sentences.", "",
        f"Prompt caching, a {ca['prompt_tokens']}-token prompt: without the cache each request "
        f"read {ca['off']['prompt_n']:.0f} prompt tokens ({ca['off']['prompt_ms']:.0f} ms); with "
        f"it {ca['on']['prompt_n']:.0f} ({ca['on']['prompt_ms']:.0f} ms), "
        f"{100 * ca['share']:.1f}% of the work.", "",
        f"Context: a {cx['exchanges']}-exchange conversation of {cx['raw_tokens']} tokens was "
        f"refused (HTTP {cx['raw_status']}) by a {cx['slot_tokens']}-token slot; your fit_history "
        f"kept the newest {cx['kept_exchanges']} exchanges ({cx['trimmed_tokens']} tokens) and the "
        "reply was fine.", "",
        f"## Fine-tuning vs prompting ({r['n_sentences']} of M5's test sentences)", "",
        "| | in the format | chrF | buzzword-free | prompt tokens | latency p50 |",
        "|---|---|---|---|---|---|",
    ]  # fmt: skip
    for name, m in r["compare"]["models"].items():
        f, c, b = m["format_rate"], m["chrf"], m["buzzword_free"]
        fmt = f"{100 * f['value']:.0f}% ({100 * f['low']:.0f}–{100 * f['high']:.0f})"
        chrf = f"{c['value']:.1f} ({c['low']:.1f}–{c['high']:.1f})"
        lines.append(f"| {LABELS[name]} | {fmt} | {chrf} | {100 * b['value']:.0f}% | "
                     f"{m['prompt_tokens']:.0f} | {m['p50_ms']:.0f} ms |")  # fmt: skip
    d = r["compare"]["finetuned_minus_few_shot"]["chrf"]
    p = r["pass"]
    failed = [k for k, v in p.items() if k != "passed" and not v]
    lines += [
        "", f"Fine-tuned minus Instruct with examples, chrF: {d['diff']:+.1f} "
        f"({d['low']:+.1f} to {d['high']:+.1f}).", "",
        f"Smoke test: {len(r['smoke']['requests'])} requests; chat.py returned "
        f"{r['chat']['replies']} of 2 replies.", "",
        "Passed." if p["passed"] else "Not passed: " + ", ".join(failed) + ".",
    ]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a fake server, seconds")
    ap.add_argument("--stage", help=argparse.SUPPRESS)  # internal: the instruct file, own process
    args = ap.parse_args()
    if args.stage == "instruct":
        instruct_stage()
        return 0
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
    (out / "report.md").write_text(markdown(s))
    with (out / "runs.jsonl").open("a") as f:
        keep = ("latency_p50_ms", "ttft_p50_ms", "throughput_8_tok_s", "cache_speedup",
                "format_rate", "seconds", "tiny")  # fmt: skip
        f.write(json.dumps({k: s[k] for k in keep} | {"pass": s["pass"]["passed"]}) + "\n")
    print()
    print(markdown(s))
    print(f"Saved {out / 'run.json'} in {s['seconds']:.0f}s. Next: make check M=15")
    return 0


if __name__ == "__main__":
    sys.exit(main())
