"""The HTTP plumbing M15 gives you: sending JSON to a model server and reading what comes back.

Your exercises decide what to send and what to make of the reply; this only moves the bytes.
Every failure comes out as one of three errors, so your with_retries can tell them apart:
ConnectionError (no server there), TimeoutError (no answer in time) and urllib.error.HTTPError
(the server answered with an error code, like 400 or 503).
"""

from __future__ import annotations

import http.client
import json
import socket
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator


def _open(url: str, body: dict | None, timeout: float):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    try:
        return urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError:
        raise  # the server answered, with an error code: the caller decides
    except urllib.error.URLError as e:
        if isinstance(e.reason, socket.timeout | TimeoutError):
            raise TimeoutError(f"no answer from {url} in {timeout:.0f}s") from e
        raise ConnectionError(f"no server at {url} ({e.reason})") from e
    except TimeoutError as e:
        raise TimeoutError(f"no answer from {url} in {timeout:.0f}s") from e


def post_json(base_url: str, path: str, body: dict, timeout: float = 120) -> dict:
    """POST body as JSON to base_url + path; the JSON reply as a dict."""
    with _open(base_url + path, body, timeout) as r:
        return json.loads(r.read())


def get_json(base_url: str, path: str, timeout: float = 10) -> dict:
    with _open(base_url + path, None, timeout) as r:
        return json.loads(r.read())


def post_stream(base_url: str, body: dict, timeout: float = 120) -> Iterator[str]:
    """A streamed chat completion: the reply's lines of text, one at a time, as they arrive."""
    with _open(base_url + "/v1/chat/completions", body, timeout) as r:
        try:
            for raw in r:
                yield raw.decode("utf-8").rstrip("\r\n")
        except http.client.HTTPException as e:  # the server died in the middle of sending
            raise ConnectionError(f"the server broke off the reply ({e!r})") from e


def error_body(e: urllib.error.HTTPError) -> dict:
    """The JSON a server sent with an error code ({} if it sent none)."""
    try:
        return json.loads(e.read() or b"{}")
    except ValueError:
        return {}


def count_tokens(base_url: str) -> Callable[[list[dict]], int]:
    """A function that counts a conversation's tokens the way the server will: the chat
    template applied first (it adds a few tokens per message), then tokenized."""

    def count(messages: list[dict]) -> int:
        prompt = post_json(base_url, "/apply-template", {"messages": messages})["prompt"]
        tokens = post_json(base_url, "/tokenize", {"content": prompt, "parse_special": True})
        return len(tokens["tokens"])

    return count
