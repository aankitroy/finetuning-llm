"""M15's client, fake server and bench.py: plain messages for anything missing, no server left
running, and a tiny run end to end against a fake OpenAI-compatible server.

The real measurements need llama.cpp and the learner's M14 file; the whole tiny run is also in
test_module_solutions.py.
"""

import importlib.util
import sys
import urllib.error
from types import SimpleNamespace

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


# --- bench.py ---


@pytest.fixture(scope="module")
def bench():
    return _load(M / "bench.py", "m15_bench_under_test")


@pytest.fixture(scope="module")
def starter():
    return _load(M / "starter" / "exercises.py", "m15_starter")


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    return tmp_path


def _m14_run(outputs, tiny=False, sha="0" * 64, file=b"gguf"):
    import json

    d = outputs / "m14"
    d.mkdir(parents=True, exist_ok=True)
    (d / "rewrite-q4_k_m.gguf").write_bytes(file)
    run = {"tiny": tiny, "quantize": {"files": {"q4_k_m": {"sha256": sha}}}}
    (d / "run.json").write_text(json.dumps(run))


# Review Focus 1: M14 missing, tiny, or changed since its run


def test_m14_not_run_is_named(bench, outputs):
    with pytest.raises(bench.MissingStep, match="export.py"):
        bench.check_prerequisites(tiny=False)


def test_m14_tiny_run_is_named(bench, outputs):
    _m14_run(outputs, tiny=True)
    with pytest.raises(bench.MissingStep, match="--tiny"):
        bench.check_prerequisites(tiny=False)


def test_m14_file_changed_since_its_run_is_named(bench, outputs):
    _m14_run(outputs, sha="not the file's sha")
    with pytest.raises(bench.MissingStep, match="changed"):
        bench.check_prerequisites(tiny=False)


def test_unwritten_exercise_is_caught_before_any_server(bench, starter):
    with pytest.raises(NotImplementedError, match="Exercise 1"):
        bench.preflight(starter)


def test_written_exercises_pass_preflight(bench, sol):
    bench.preflight(sol)


# the stages, against the fake server


@pytest.fixture(scope="module")
def data(bench):
    return bench.load_data(tiny=True)


def test_smoke_against_the_fake(bench, sol, fake, data):
    with fake.FakeServer(slot_tokens=bench.TINY["slot_tokens"]) as srv:
        s = bench.smoke(sol, srv.url, data, tiny=True)
    assert all(s["flags"].values()), s["flags"]
    assert len(s["requests"]) == 12


def test_a_validator_that_accepts_everything_is_caught(bench, sol, fake, data):
    lazy = SimpleNamespace(**{k: getattr(sol, k) for k in dir(sol) if not k.startswith("_")})
    lazy.validate_reply = lambda response, max_tokens: []
    with fake.FakeServer(slot_tokens=bench.TINY["slot_tokens"]) as srv:
        s = bench.smoke(lazy, srv.url, data, tiny=True)
    assert not s["flags"]["catches_cut_off"]


def test_measurements_against_the_fake(bench, sol, fake, data):
    with fake.FakeServer(slot_tokens=bench.TINY["slot_tokens"]) as srv:
        st = bench.streaming(sol, srv.url, data)
        tp = bench.throughput(sol, srv.url, data)
        ca = bench.caching(sol, srv.url, data)
        cx = bench.context(sol, srv.url, data, tiny=True)
    assert st["same"] == st["n"] == len(data["sentences"])
    assert set(tp["users"]) == {"1", "4", "8"}
    for row in tp["users"].values():
        assert row["p50_ms"] <= row["p95_ms"]
    assert ca["on"]["prompt_n"] < ca["off"]["prompt_n"]
    assert cx["raw_status"] == 400 and cx["trimmed_ok"] and cx["kept_exchanges"] < cx["exchanges"]


# Review Focus 5: a failure mid-run leaves no server running and no run.json


def test_no_server_left_after_a_failure(bench, sol, outputs, monkeypatch, tmp_path):
    import subprocess

    gguf_file = sys.modules["gguf_file"]
    real_popen = subprocess.Popen
    monkeypatch.setattr(gguf_file.subprocess, "Popen",
                        lambda cmd, **kw: real_popen(["sleep", "60"], **kw))  # fmt: skip
    monkeypatch.setattr(gguf_file.Server, "_get", lambda self, route: {"status": "ok"})
    started = []

    def make_server(tiny):
        srv = gguf_file.Server(tmp_path / "x.gguf", log=tmp_path / "s.log", parallel=8)
        started.append(srv)
        return srv

    monkeypatch.setattr(bench, "make_server", make_server)
    monkeypatch.setattr(bench, "check_prerequisites", lambda tiny: None)
    monkeypatch.setattr(bench, "load_exercises", lambda: (sol, None, None))

    def boom(*a, **k):
        raise RuntimeError("a stage failed")

    monkeypatch.setattr(bench, "smoke", boom)
    with pytest.raises(RuntimeError, match="a stage failed"):
        bench.run(SimpleNamespace(tiny=False))
    assert started and started[0].proc.poll() is not None, "the server must be stopped"
    assert not (outputs / "m15" / "run.json").exists()


# --- chat.py ---


def _chat(url, lines, outputs, *extra):
    import os
    import subprocess

    env = {**os.environ, "FTCOURSE_OUTPUTS": str(outputs), "FTCOURSE_SOLUTIONS": "1",
           "PYTHONPATH": str(REPO_ROOT)}  # fmt: skip
    return subprocess.run([sys.executable, str(M / "chat.py"), "--url", url, *extra],
                          input="\n".join(lines) + "\n", capture_output=True, text=True,
                          env=env, timeout=60)  # fmt: skip


def test_chat_replies_and_quits(fake, outputs):
    with fake.FakeServer() as srv:
        done = _chat(srv.url, ["We leverage synergies.", "Circle back later.", "/quit"], outputs)
    assert done.returncode == 0, done.stderr
    assert done.stdout.count("Plain:") == 2 and done.stdout.count("ms to the first word") == 2


# Review Focus 2: a reply that breaks off mid-stream


def test_chat_survives_a_broken_stream(fake, outputs):
    with fake.FakeServer(stream_error_after=2, stream_errors=1) as srv:
        done = _chat(srv.url, ["first", "second", "/quit"], outputs)
    assert done.returncode == 0 and "Traceback" not in done.stderr + done.stdout
    assert "broke" in done.stdout, "one plain line saying what happened"
    assert done.stdout.count("ms to the first word") == 1, "the next message is answered"


# Review Focus 4: no server there, or one still loading


def test_chat_with_no_server_says_so(fake, outputs):
    with fake.FakeServer() as srv:
        url = srv.url
    done = _chat(url, ["hello", "/quit"], outputs)
    assert "Traceback" not in done.stderr + done.stdout
    assert "no server" in done.stdout and url in done.stdout


def test_chat_waits_for_a_loading_server(fake, outputs):
    with fake.FakeServer(fail_first=2) as srv:
        done = _chat(srv.url, ["hello", "/quit"], outputs)
    assert done.stdout.count("ms to the first word") == 1, done.stdout + done.stderr


# --- the tiny run, all the way ---


def test_tiny_bench_end_to_end(outputs):
    import json
    import os
    import subprocess

    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    done = subprocess.run([sys.executable, str(M / "bench.py"), "--tiny"], env=env,
                          capture_output=True, text=True, timeout=300)  # fmt: skip
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    r = json.loads((outputs / "m15" / "run.json").read_text())
    assert r["tiny"] and not r["pass"]["passed"] and r["pass"]["chat_ok"]
    assert set(r["compare"]["models"]) == {"finetuned", "instruct", "few_shot"}
    for model in r["compare"]["models"].values():
        for key in ("format_rate", "chrf", "buzzword_free"):
            m = model[key]
            assert m["low"] <= m["value"] <= m["high"], f"{key}: {m}"
    assert (outputs / "m15" / "report.md").exists()
    assert len((outputs / "m15" / "runs.jsonl").read_text().splitlines()) == 1


def test_server_start_is_enter():
    gguf_file = _load(REPO_ROOT / "modules" / "m14_export" / "gguf_file.py", "m14_gguf_file2")
    assert gguf_file.Server.start is not None
    s = gguf_file.Server("x.gguf", log="x.log")
    s.stop()  # stopping a server that never started is fine


# --- final review fixes ---


def test_slots_keep_their_own_context():
    """-np 8 must mean 8 slots of 1024 tokens, whatever llama-server's default for a unified
    cache becomes; otherwise the too-long request isn't refused and the learner is blamed."""
    gguf_file = _load(REPO_ROOT / "modules" / "m14_export" / "gguf_file.py", "m14_gguf_file3")
    cmd = gguf_file.Server("x.gguf", log="x.log", context=8192, parallel=8).command()
    assert "--no-kv-unified" in cmd
    assert "--no-kv-unified" not in gguf_file.Server("x.gguf", log="x.log").command()


def test_a_server_dying_mid_chunk_is_a_connection_error(client):
    import socket
    import threading

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)

    def serve():
        conn, _ = listener.accept()
        data = b""
        while b"\r\n\r\n" not in data:  # read the whole request before answering
            data += conn.recv(65536)
        head, _, body = data.partition(b"\r\n\r\n")
        length = int(head.lower().split(b"content-length:")[1].split(b"\r\n")[0])
        while len(body) < length:
            body += conn.recv(65536)
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                     b"Transfer-Encoding: chunked\r\n\r\n"
                     b"40\r\ndata: {\"choices\": [{\"delta\": {\"content\": \"Pl")  # fmt: skip
        conn.close()  # dies in the middle of a chunk

    threading.Thread(target=serve, daemon=True).start()
    url = f"http://127.0.0.1:{listener.getsockname()[1]}"
    with pytest.raises(ConnectionError):  # not http.client.IncompleteRead
        list(client.post_stream(url, {"messages": MSGS}))
    listener.close()
