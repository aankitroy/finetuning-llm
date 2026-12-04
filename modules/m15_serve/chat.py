"""Chat with your rewrite assistant in the terminal, built on your M15 exercises.

    uv run python modules/m15_serve/chat.py           # starts llama-server on your M14 file
    uv run python modules/m15_serve/chat.py --url http://localhost:11434/v1 --model rewrite

The second line talks to Ollama instead (see the README's Ollama step). Type a sentence full of
jargon; the reply streams in as it's written. /reset forgets the conversation, /quit (or Ctrl-D)
ends. Long conversations are trimmed to fit the context with your
fit_history; a server that is still loading is retried with your with_retries.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import sys
import time
import urllib.error

import bench
import client
import gguf_file
import reply_format

from common.checkpoint import load_exercise

CONTEXT = 4096  # one slot: one person chatting


def make_counter(url: str):
    """Count tokens the way the server does if it can tell us (llama-server can); otherwise
    estimate, a little generously (Ollama has no /tokenize)."""
    exact = client.count_tokens(url)
    try:
        exact([{"role": "user", "content": "hi"}])
        return exact
    except (urllib.error.HTTPError, ConnectionError, TimeoutError, KeyError):
        return lambda messages: sum(len(m["content"]) // 3 + 8 for m in messages)


def open_stream(url: str, body: dict):
    """Start a streamed reply. Errors before its first line come out here, to be retried."""
    lines = client.post_stream(url, body)
    first = next(lines, None)
    return itertools.chain([] if first is None else [first], lines)


def chat(ex, url: str, model: str | None, max_tokens: int, budget: int) -> int:
    count = None
    history = [{"role": "system", "content": reply_format.SYSTEM}]
    print("Rewrite assistant. Type a sentence; /reset to start over, /quit to stop.")
    while True:
        try:
            line = input("\nyou> ").strip()
        except EOFError:
            print()
            return 0
        if not line:
            continue
        if line == "/quit":
            return 0
        if line == "/reset":
            history = history[:1]
            print("(conversation forgotten)")
            continue
        history.append({"role": "user", "content": line})
        try:
            count = count or make_counter(url)
            messages = ex.fit_history(history, count, budget)
        except ValueError as e:
            history.pop()
            print(f"(that message is too long: {e})")
            continue
        except (ConnectionError, TimeoutError) as e:
            history.pop()
            print(f"(no server at {url}: {e})")
            continue
        body = ex.chat_request(messages, max_tokens, stream=True)
        if model:
            body["model"] = model
        start, first, pieces = time.perf_counter(), None, []
        try:
            lines = ex.with_retries(lambda body=body: open_stream(url, body))
            print("bot> ", end="", flush=True)
            for piece in ex.read_stream(lines):
                first = first or time.perf_counter() - start
                pieces.append(piece)
                print(piece, end="", flush=True)
        except RuntimeError as e:
            history.pop()
            print(f"\n(the server broke off the reply: {e}. Try again.)")
            continue
        except (ConnectionError, TimeoutError) as e:
            history.pop()
            print(f"(no server at {url}: {e})")
            continue
        except urllib.error.HTTPError as e:
            history.pop()
            message = client.error_body(e).get("error", {}).get("message", str(e))
            print(f"(the server said no: {e.code}, {message})")
            continue
        seconds = time.perf_counter() - start
        history.append({"role": "assistant", "content": "".join(pieces)})
        rate = len(pieces) / max(seconds - (first or 0), 1e-6)
        print(f"\n  ({1000 * (first or 0):.0f} ms to the first word, {rate:.0f} tokens/s)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--url", help="a server that is already running (OpenAI-compatible)")
    ap.add_argument("--model", help="the model name, for servers that need one (Ollama)")
    ap.add_argument("--max-tokens", type=int, default=bench.MAX_TOKENS)
    args = ap.parse_args()
    ex = load_exercise(bench.MODULE_DIR)
    try:
        bench.preflight(ex)
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. Finish it (make check M=15), then run this again.")
        return 1
    if args.url:
        return chat(ex, args.url.rstrip("/").removesuffix("/v1"), args.model, args.max_tokens,
                    CONTEXT - args.max_tokens)  # fmt: skip
    try:
        bench.check_prerequisites(tiny=False)
    except bench.MissingStep as e:
        print(e)
        return 1
    print("Starting llama-server with your M14 file...", flush=True)
    log = bench.outputs_dir() / "chat-server.log"
    server = gguf_file.Server(bench.m14_dir() / bench.MODEL_FILE, log=log, context=CONTEXT)
    bench.outputs_dir().mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(KeyboardInterrupt), server:
        return chat(ex, server.url, None, args.max_tokens, CONTEXT - args.max_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
