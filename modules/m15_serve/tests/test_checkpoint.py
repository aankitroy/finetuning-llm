"""M15 checkpoint: serve & integrate.

Run `uv run python modules/m15_serve/bench.py` first, then `make check M=15`.
The exercise tests run in seconds and need neither llama.cpp nor a model.
"""

import hashlib
import json
import os
import urllib.error

import pytest
from conftest import MODULE_DIR

from common.checkpoint import check_answer
from common.progress import report_metric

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


# --- your bench.py run ---

MIN_SPEEDUP = 1.5
MAX_CACHE_SHARE = 0.10
MIN_FORMAT = 0.95


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), "No run yet. Run: uv run python modules/m15_serve/bench.py"
    return json.loads(f.read_text())


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_run_is_yours_and_current(outputs):
    r = _run(outputs)
    for key in ("latency_p50_ms", "ttft_p50_ms", "throughput_8_tok_s", "cache_speedup",
                "format_rate"):  # fmt: skip
        report_metric(key, float(r[key]))
    if os.environ.get("FTCOURSE_SOLUTIONS"):
        return
    assert not r["tiny"], "That was a --tiny run (a fake server). Run bench.py without --tiny."
    assert not r["used_solutions"], "That run used the reference solutions; use your own code."
    assert r["exercises_sha256"] == _sha(MODULE_DIR / "exercises.py"), (
        "exercises.py has changed since your last bench.py run. Run it again."
    )
    model = outputs.parent / "m14" / "rewrite-q4_k_m.gguf"
    assert model.exists() and _sha(model) == r["model_sha256"], (
        "Your M14 file has changed since this run. Run bench.py again."
    )


def test_smoke_test(outputs):
    f = _run(outputs)["smoke"]["flags"]
    assert f["all_good_by_course"], (
        "Some replies weren't fine by the course's checks (see smoke in run.json). Did M14's "
        "checkpoint pass? Check chat_request (exercise 1)."
    )
    assert f["yours_agrees"], (
        "Your validate_reply reported a problem with replies the course found fine. Check "
        "exercise 5 against the 'smoke' requests in run.json."
    )
    assert f["catches_cut_off"], (
        "Your validate_reply found nothing wrong with a reply cut off at max_tokens 5. Check "
        "exercise 5: a 'length' finish is a problem."
    )
    assert f["oversized_400"] and f["trimmed_ok"], (
        "The too-long conversation should be refused (400), then answered once fit_history has "
        "trimmed it. Check fit_history (exercise 3)."
    )


def test_streaming_gives_the_same_text(outputs):
    st = _run(outputs)["streaming"]
    assert st["same"] == st["n"], (
        f"Only {st['same']} of {st['n']} streamed replies matched the same request not streamed. "
        "Check read_stream (exercise 2): every content piece, in order, nothing else."
    )


def test_more_users_more_throughput(outputs):
    r = _run(outputs)
    if r["tiny"]:
        pytest.skip("a --tiny run's fake server measures nothing")
    tp = r["throughput"]
    assert tp["speedup_8"] >= MIN_SPEEDUP, (
        f"8 users at once got {tp['speedup_8']}x the tokens/s of 1 user; expected at least "
        f"{MIN_SPEEDUP}x. Close other apps that use the GPU and run bench.py again."
    )
    for row in tp["users"].values():
        assert row["p50_ms"] <= row["p95_ms"], "p50 above p95: check percentile (exercise 4)"


def test_the_cache_saves_work(outputs):
    r = _run(outputs)
    if r["tiny"]:
        pytest.skip("a --tiny run's fake server measures nothing")
    ca = r["caching"]
    assert ca["share"] <= MAX_CACHE_SHARE, (
        f"With the cache on, each request still read {100 * ca['share']:.0f}% of the prompt; "
        f"expected at most {100 * MAX_CACHE_SHARE:.0f}%."
    )


def test_fine_tuned_model_in_the_format(outputs):
    r = _run(outputs)
    assert r["format_rate"] >= MIN_FORMAT, (
        f"Your served model answered in the Plain: format {100 * r['format_rate']:.0f}% of the "
        f"time; it should be at least {100 * MIN_FORMAT:.0f}%. Did M14's checkpoint pass?"
    )
    for name, model in r["compare"]["models"].items():
        for key in ("format_rate", "chrf", "buzzword_free"):
            m = model[key]
            assert m["low"] <= m["value"] <= m["high"], (
                f"{name} {key}: {m['value']} is outside its interval. Check your M11 bootstrap_ci"
            )


def test_chat_works_and_nothing_is_left_running(outputs):
    r = _run(outputs)
    assert r["chat"]["ok"], (
        f"chat.py returned {r['chat']['replies']} of 2 replies. Its output is in run.json "
        "(chat); try it yourself: uv run python modules/m15_serve/chat.py"
    )
    assert not r["servers_left"], (
        f"llama-server was still running after the run: {r['servers_left']}"
    )


# --- understanding ---

ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m15", qid)
    assert ok, message
