"""M15 checkpoint: serve & integrate.

Run `uv run python modules/m15_serve/bench.py` first, then `make check M=15`.
The exercise tests run in seconds and need neither llama.cpp nor a model.
"""

import json
import urllib.error

import pytest

GOOD = {
    "choices": [{"index": 0, "finish_reason": "stop",
                 "message": {"role": "assistant",
                             "content": "Plain: We will meet on Monday.\nRemoved: none"}}],
    "usage": {"prompt_tokens": 70, "completion_tokens": 12, "total_tokens": 82},
}  # fmt: skip


def _reply(**change):
    r = json.loads(json.dumps(GOOD))
    choice = r["choices"][0]
    for key, value in change.items():
        if key == "content":
            choice["message"]["content"] = value
        elif key == "finish_reason":
            choice["finish_reason"] = value
        elif key == "completion_tokens":
            r["usage"]["completion_tokens"] = value
    return r


def _http_error(code):
    return urllib.error.HTTPError("http://x", code, "error", {}, None)


# --- exercise 1 ---


def test_chat_request(ex):
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    got = ex.chat_request(msgs, 96)
    assert got == {"messages": msgs, "max_tokens": 96, "temperature": 0.0, "stream": False}


def test_chat_request_passes_stream_and_temperature(ex):
    got = ex.chat_request([{"role": "user", "content": "u"}], 5, stream=True, temperature=0.7)
    assert got["stream"] is True and got["temperature"] == 0.7 and got["max_tokens"] == 5


# --- exercise 2 ---

ROLE = 'data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null}}]}'
PIECE = 'data: {{"choices":[{{"index":0,"delta":{{"content":{}}}}}]}}'


def _lines(*pieces, done=True):
    yield ROLE
    yield ""
    yield ": keep-alive"
    for p in pieces:
        yield PIECE.format(json.dumps(p))
        yield ""
    if done:
        yield "data: [DONE]"


def test_read_stream_gives_the_pieces(ex):
    assert list(ex.read_stream(_lines("Plain", ": We meet."))) == ["Plain", ": We meet."]


def test_read_stream_stops_at_done(ex):
    def lines():
        yield from _lines("Plain")
        raise AssertionError("read_stream read past data: [DONE]")

    assert list(ex.read_stream(lines())) == ["Plain"]


def test_read_stream_without_done_ends_cleanly(ex):
    assert list(ex.read_stream(_lines("Plain", ": a", done=False))) == ["Plain", ": a"]


def test_read_stream_raises_on_an_error_chunk(ex):
    def lines():
        yield from _lines("Plain", done=False)
        yield 'data: {"error":{"code":500,"message":"boom"}}'

    with pytest.raises(RuntimeError, match="boom"):
        list(ex.read_stream(lines()))


# --- exercise 3 ---


def _count(messages):
    return sum(len(m["content"]) for m in messages)


SYSTEM = {"role": "system", "content": "s" * 10}


def _talk(n):
    msgs = [SYSTEM]
    for i in range(n):
        msgs += [{"role": "user", "content": f"u{i}" + "x" * 8},
                 {"role": "assistant", "content": f"a{i}" + "y" * 8}]  # fmt: skip
    return msgs + [{"role": "user", "content": "newest" + "z" * 4}]


def test_fit_history_leaves_a_short_conversation_alone(ex):
    msgs = _talk(2)
    assert ex.fit_history(msgs, _count, 1000) == msgs


def test_fit_history_drops_the_oldest_exchanges_whole(ex):
    msgs = _talk(4)  # 10 + 4 * 20 + 10 = 100
    got = ex.fit_history(msgs, _count, 60)  # room for system, newest and two exchanges
    assert got[0] == SYSTEM and got[-1] == msgs[-1]
    assert got[1:-1] == msgs[5:-1], "the two newest exchanges, in order"
    assert _count(got) <= 60


def test_fit_history_without_a_system_message(ex):
    msgs = _talk(3)[1:]
    got = ex.fit_history(msgs, _count, 31)
    assert got == msgs[-3:]


def test_fit_history_newest_alone_too_long(ex):
    with pytest.raises(ValueError, match="too long"):
        ex.fit_history(_talk(1), _count, 15)


# --- exercise 4 ---


@pytest.mark.parametrize("q, want", [(50, 5), (95, 10), (0, 1), (100, 10), (10, 1)])
def test_percentile(ex, q, want):
    assert ex.percentile(list(range(10, 0, -1)), q) == want


def test_percentile_single_value_and_no_mutation(ex):
    values = [3.0, 1.0, 2.0]
    assert ex.percentile([7.5], 95) == 7.5
    ex.percentile(values, 50)
    assert values == [3.0, 1.0, 2.0], "percentile must not sort the caller's list"


# --- exercise 5 ---


def test_validate_reply_accepts_a_good_reply(ex):
    assert ex.validate_reply(_reply(), 96) == []


@pytest.mark.parametrize(
    "change",
    [
        {"finish_reason": "length"},
        {"content": ""},
        {"content": "We will meet on Monday."},
        {"completion_tokens": 200},
    ],
    ids=["cut-off", "empty", "not-in-format", "too-many-tokens"],
)
def test_validate_reply_reports_a_problem(ex, change):
    problems = ex.validate_reply(_reply(**change), 96)
    assert isinstance(problems, list) and problems, f"{change} should be reported"
    assert all(isinstance(p, str) for p in problems)


def test_validate_reply_says_cut_off(ex):
    assert any("cut off" in p for p in ex.validate_reply(_reply(finish_reason="length"), 96))


def test_validate_reply_wants_one_choice(ex):
    r = _reply()
    r["choices"].append(r["choices"][0])
    assert ex.validate_reply(r, 96)
    assert ex.validate_reply({"choices": []}, 96)


# --- exercise 6 ---


def _flaky(errors, result="ok"):
    calls = []

    def call():
        calls.append(1)
        if len(calls) <= len(errors):
            raise errors[len(calls) - 1]
        return result

    return call, calls


def test_with_retries_backs_off_then_succeeds(ex):
    call, calls = _flaky([ConnectionError("no"), ConnectionError("no")])
    slept = []
    assert ex.with_retries(call, attempts=3, base_delay=0.5, sleep=slept.append) == "ok"
    assert slept == [0.5, 1.0] and len(calls) == 3


def test_with_retries_retries_503_and_timeouts(ex):
    call, _ = _flaky([_http_error(503), TimeoutError("slow")])
    assert ex.with_retries(call, attempts=3, base_delay=0.1, sleep=lambda s: None) == "ok"


def test_with_retries_never_retries_a_400(ex):
    call, calls = _flaky([_http_error(400)])
    slept = []
    with pytest.raises(urllib.error.HTTPError):
        ex.with_retries(call, sleep=slept.append)
    assert len(calls) == 1 and slept == []


def test_with_retries_gives_up_with_the_last_error(ex):
    call, calls = _flaky([ConnectionError("1"), ConnectionError("2"), ConnectionError("3")])
    with pytest.raises(ConnectionError, match="3"):
        ex.with_retries(call, attempts=3, sleep=lambda s: None)
    assert len(calls) == 3
