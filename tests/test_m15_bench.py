"""M15's client, fake server and bench.py: plain messages for anything missing, no server left
running, and a tiny run end to end against a fake OpenAI-compatible server.

The real measurements need llama.cpp and the learner's M14 file; the whole tiny run is also in
test_module_solutions.py.
"""

import importlib.util
import sys
import urllib.error

import pytest

from tests.conftest import REPO_ROOT

M = REPO_ROOT / "modules" / "m15_serve"
sys.path.insert(0, str(M))
sys.path.insert(0, str(REPO_ROOT / "modules" / "m10_sft"))
sys.path.insert(0, str(REPO_ROOT / "modules" / "m14_export"))


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def sol():
    return _load(M / "solutions" / "exercises.py", "m15_solutions")


@pytest.fixture(scope="module")
def client():
    return _load(M / "client.py", "m15_client")


@pytest.fixture(scope="module")
def fake():
    return _load(M / "fake_server.py", "m15_fake")


MSGS = [{"role": "system", "content": "Rewrite it."}, {"role": "user", "content": "We leverage."}]


# --- the course's client against the fake server ---


def test_round_trip_with_your_request_and_validator(sol, client, fake):
    with fake.FakeServer() as srv:
        r = client.post_json(srv.url, "/v1/chat/completions", sol.chat_request(MSGS, 96))
    assert sol.validate_reply(r, 96) == []


def test_streamed_text_equals_plain_text(sol, client, fake):
    with fake.FakeServer() as srv:
        plain = client.post_json(srv.url, "/v1/chat/completions", sol.chat_request(MSGS, 96))
        lines = client.post_stream(srv.url, sol.chat_request(MSGS, 96, stream=True))
        streamed = "".join(sol.read_stream(lines))
    assert streamed == plain["choices"][0]["message"]["content"]


def test_a_short_max_tokens_is_cut_off(sol, client, fake):
    with fake.FakeServer() as srv:
        r = client.post_json(srv.url, "/v1/chat/completions", sol.chat_request(MSGS, 5))
    assert r["choices"][0]["finish_reason"] == "length"
    assert any("cut off" in p for p in sol.validate_reply(r, 5))


def test_too_long_is_a_400_with_the_type(sol, client, fake):
    long = [*MSGS[:1], {"role": "user", "content": "word " * 2000}]
    with fake.FakeServer(slot_tokens=1024) as srv, pytest.raises(urllib.error.HTTPError) as e:
        client.post_json(srv.url, "/v1/chat/completions", sol.chat_request(long, 96))
    assert e.value.code == 400
    assert client.error_body(e.value)["error"]["type"] == "exceed_context_size_error"


def test_count_tokens_counts_the_templated_prompt(client, fake):
    with fake.FakeServer() as srv:
        n = client.count_tokens(srv.url)(MSGS)
    assert n > len("Rewrite it. We leverage.".split()), "the template adds tokens"


def test_nothing_listening_is_a_connection_error(client, fake):
    with fake.FakeServer() as srv:
        url = srv.url
    with pytest.raises(ConnectionError, match="no server"):
        client.post_json(url, "/v1/chat/completions", {"messages": MSGS})


def test_loading_server_answers_503_then_works(sol, client, fake):
    with fake.FakeServer(fail_first=2) as srv:
        call = lambda: client.post_json(srv.url, "/v1/chat/completions",  # noqa: E731
                                        sol.chat_request(MSGS, 96))  # fmt: skip
        r = sol.with_retries(call, attempts=3, base_delay=0.01)
    assert sol.validate_reply(r, 96) == []


def test_cache_shows_in_the_timings(sol, client, fake):
    with fake.FakeServer() as srv:
        first = client.post_json(srv.url, "/v1/chat/completions", sol.chat_request(MSGS, 96))
        again = client.post_json(srv.url, "/v1/chat/completions", sol.chat_request(MSGS, 96))
        off = client.post_json(srv.url, "/v1/chat/completions",
                               {**sol.chat_request(MSGS, 96), "cache_prompt": False})  # fmt: skip
    assert again["timings"]["prompt_n"] < first["timings"]["prompt_n"]
    assert off["timings"]["prompt_n"] == first["timings"]["prompt_n"]


def test_server_takes_a_slot_count():
    gguf_file = _load(REPO_ROOT / "modules" / "m14_export" / "gguf_file.py", "m14_gguf_file")
    cmd = gguf_file.Server("x.gguf", log="x.log", context=8192, parallel=8).command()
    assert cmd[cmd.index("-np") + 1] == "8" and cmd[cmd.index("-c") + 1] == "8192"
    assert "-np" not in gguf_file.Server("x.gguf", log="x.log").command(), "M14 unchanged"
