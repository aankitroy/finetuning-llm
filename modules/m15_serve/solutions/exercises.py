"""M15 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

These are the client side of serving a model: what every app that talks to a model server needs.
1 builds a request, 2 reads a reply that arrives a few words at a time, 3 keeps a long chat inside
the model's context, 4 summarises latencies, 5 checks a reply automatically, and 6 tries again
when the server is briefly unavailable. bench.py and chat.py use all six.

Check your work any time with:  make check M=15
Stuck?  make hint M=15 EX=1  (a nudge, logged on your dashboard)
"""

import json
import math
import time
import urllib.error

from reply_format import parse_plain  # M10's reply format

RETRY = (ConnectionError, TimeoutError)  # worth trying again: the server may be back in a moment


# --- your exercises ---


def chat_request(messages, max_tokens, stream=False, temperature=0.0):
    """Exercise 1. The JSON body of an OpenAI chat-completions request, as a dict.

    In plain words: the server wants the conversation (messages), the most tokens it may write
    (max_tokens), how random to be (temperature: 0 always picks the likeliest token) and whether
    to send the reply in pieces as it's written (stream). See lesson section 1.
    """
    return {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": stream,
    }


def read_stream(lines):
    """Exercise 2. The text pieces of a streamed reply, one at a time (a generator).

    In plain words: a streamed reply arrives as lines of text (server-sent events). Only lines
    that start with "data: " matter; the rest of the line is JSON, or "[DONE]" at the end, where
    you stop. Each JSON chunk has choices[0]["delta"], and its "content" is the next piece of
    text; the first chunk has none (it only says who is talking), so skip chunks without it. A
    chunk with an "error" in it means the server failed: raise RuntimeError with its "message".
    See lesson section 2.
    """
    for line in lines:
        if not line.startswith("data: "):
            continue
        data = line[len("data: ") :]
        if data == "[DONE]":
            return
        chunk = json.loads(data)
        if "error" in chunk:
            raise RuntimeError(chunk["error"].get("message", "server error"))
        piece = chunk["choices"][0]["delta"].get("content")
        if piece:
            yield piece


def fit_history(messages, count_tokens, budget):
    """Exercise 3. A shorter conversation that fits in budget tokens.

    In plain words: keep the system message (if the first message is one) and the newest
    message; between them are exchanges of a user message and the assistant's reply. Drop the
    oldest exchanges, two messages at a time, until count_tokens(conversation) is at most budget.
    If even the system message plus the newest message don't fit, raise ValueError saying the
    message is too long. count_tokens takes a whole list of messages. See lesson section 6.
    """
    head = messages[:1] if messages and messages[0]["role"] == "system" else []
    middle = messages[len(head) : -1]
    newest = messages[-1:]
    while middle and count_tokens(head + middle + newest) > budget:
        middle = middle[2:]
    if count_tokens(head + middle + newest) > budget:
        raise ValueError("the newest message is too long for the context")
    return head + middle + newest


def percentile(values, q):
    """Exercise 4. The q-th percentile of values (q from 0 to 100), the nearest-rank way.

    In plain words: sort a copy of the values; the answer is the one at rank ceil(q / 100 * n),
    counting from 1, and at least rank 1. The 50th percentile is the median, the 95th the value
    only 5% of requests are slower than. See lesson section 3.
    """
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def validate_reply(response, max_tokens):
    """Exercise 5. What's wrong with a chat-completions reply, as a list of problems.

    In plain words: an empty list means the reply is fine. A problem is a short string saying
    what's wrong. Check that there is exactly one choice; that its message content is a
    non-empty string; that finish_reason is "stop" (a "length" finish means the reply was cut
    off at max_tokens); that the content is in the Plain:/Removed: format (parse_plain doesn't
    return None); and that usage["completion_tokens"] is at most max_tokens. See lesson section 7.
    """
    choices = response.get("choices") or []
    if len(choices) != 1:
        return [f"expected one choice, got {len(choices)}"]
    problems = []
    content = choices[0].get("message", {}).get("content")
    if not isinstance(content, str) or not content.strip():
        problems.append("empty reply")
    finish = choices[0].get("finish_reason")
    if finish == "length":
        problems.append("cut off at max_tokens")
    elif finish != "stop":
        problems.append(f"finished with {finish!r}")
    if content and parse_plain(content) is None:
        problems.append("not in the Plain: format")
    if response.get("usage", {}).get("completion_tokens", 0) > max_tokens:
        problems.append("more tokens than max_tokens")
    return problems


def with_retries(call, attempts=3, base_delay=0.5, sleep=time.sleep):
    """Exercise 6. call(), tried again after a short wait when the server is briefly unavailable.

    In plain words: a ConnectionError or TimeoutError (in RETRY), or an HTTP 503 (the server is
    still loading), may go away: wait base_delay, then twice that, then twice again, and try
    again, up to attempts tries in all. Any other HTTP error (a 400 is a bad request) won't fix
    itself: raise it at once. If every try fails, raise the last error. See lesson section 7.
    """
    for k in range(attempts):
        try:
            return call()
        except urllib.error.HTTPError as e:
            if e.code != 503 or k == attempts - 1:
                raise
        except RETRY:
            if k == attempts - 1:
                raise
        sleep(base_delay * 2**k)
