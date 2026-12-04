"""A stand-in for llama-server, for the course's quick tests (`--tiny`): it speaks the same
OpenAI-compatible API, but every reply is the same sentence and a "token" is a word.

    with FakeServer() as srv:
        post_json(srv.url, "/v1/chat/completions", {...})

It answers like llama-server does where M15 looks: a "length" finish when max_tokens is too
small, a 400 `exceed_context_size_error` when the prompt is too long for a slot, a 503 while
"loading", streamed replies as server-sent events, and `timings.prompt_n` that drops when the
start of a prompt was seen before and `cache_prompt` is on.
"""

from __future__ import annotations

import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

REPLY = "Plain: We will meet on Monday to talk it over.\nRemoved: none"


def template(messages: list[dict]) -> str:
    parts = [f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages]
    return "".join(parts) + "<|im_start|>assistant\n"


def words(text: str) -> list[str]:
    return text.replace("\n", " \n ").split(" ")


class FakeServer:
    def __init__(self, reply: str = REPLY, slot_tokens: int = 1024, fail_first: int = 0,
                 stream_error_after: int | None = None, stream_errors: int = 10**9):  # fmt: skip
        self.reply, self.slot_tokens = reply, slot_tokens
        self.fail_left, self.stream_error_after = fail_first, stream_error_after
        self.stream_errors_left = stream_errors  # how many streams break before they work again
        self.seen: set[str] = set()
        self.lock = threading.Lock()
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()
        return False

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # quiet
                pass

            def _send(self, code: int, body: dict):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, {"status": "ok"})
                elif self.path == "/v1/models":
                    self._send(200, {"object": "list", "data": [{"id": "fake", "object": "model"}]})
                else:
                    self._send(404, {"error": {"code": 404, "message": "not found"}})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
                if self.path == "/apply-template":
                    self._send(200, {"prompt": template(body["messages"])})
                elif self.path == "/tokenize":
                    n = len(body["content"].split())
                    self._send(200, {"tokens": list(range(n))})
                elif self.path == "/v1/chat/completions":
                    fake._chat(self, body)
                else:
                    self._send(404, {"error": {"code": 404, "message": "not found"}})

        return Handler

    def _chat(self, h, body: dict):
        with self.lock:
            if self.fail_left > 0:
                self.fail_left -= 1
                h._send(503, {"error": {"code": 503, "message": "Loading model",
                                        "type": "unavailable_error"}})  # fmt: skip
                return
        prompt = template(body["messages"])
        n_prompt = len(prompt.split())
        if n_prompt > self.slot_tokens:
            h._send(400, {"error": {
                "code": 400, "type": "exceed_context_size_error",
                "message": f"request ({n_prompt} tokens) exceeds the available context size "
                           f"({self.slot_tokens} tokens), try increasing it",
                "n_prompt_tokens": n_prompt, "n_ctx": self.slot_tokens}})  # fmt: skip
            return
        prefix = body["messages"][0]["content"]
        with self.lock:
            cached = body.get("cache_prompt", True) and prefix in self.seen
            self.seen.add(prefix)
        prompt_n = 1 if cached else n_prompt
        pieces = words(self.reply)
        max_tokens = body.get("max_tokens", 96)
        finish = "length" if max_tokens < len(pieces) else "stop"
        pieces = pieces[:max_tokens]
        text = " ".join(pieces).replace(" \n ", "\n")
        usage = {"prompt_tokens": n_prompt, "completion_tokens": len(pieces),
                 "total_tokens": n_prompt + len(pieces)}  # fmt: skip
        timings = {"prompt_n": prompt_n, "prompt_ms": 0.05 * prompt_n,
                   "predicted_n": len(pieces), "predicted_ms": 0.5 * len(pieces)}  # fmt: skip
        if not body.get("stream"):
            message = {"role": "assistant", "content": text}
            choice = {"index": 0, "finish_reason": finish, "message": message}
            h._send(200, {"object": "chat.completion", "model": "fake", "usage": usage,
                          "timings": timings, "choices": [choice]})  # fmt: skip
            return
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.end_headers()

        def event(obj):
            h.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            h.wfile.flush()

        def chunk(delta, finish_reason=None):
            event({"object": "chat.completion.chunk", "model": "fake", "choices": [
                {"index": 0, "finish_reason": finish_reason, "delta": delta}]})  # fmt: skip

        chunk({"role": "assistant", "content": None})
        for i, piece in enumerate(re.findall(r"\s*\S+", text)):  # joined, they are the text
            if (self.stream_error_after is not None and i == self.stream_error_after
                    and self.stream_errors_left > 0):  # fmt: skip
                self.stream_errors_left -= 1
                event({"error": {"code": 500, "message": "the fake server broke on purpose"}})
                return
            chunk({"content": piece})
        chunk({}, finish)
        h.wfile.write(b"data: [DONE]\n\n")
        h.wfile.flush()
