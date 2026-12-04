"""M14's export.py: plain messages for anything missing, files rebuilt only when what they
depend on changes, and a tiny run end to end.

Uses tiny models and temp folders only. The whole run, on tiny models, is also in
test_module_solutions.py. Skipped where MLX isn't available.
"""

import importlib.util
import shutil
import sys
from collections import namedtuple
from types import SimpleNamespace

import pytest

from tests.conftest import REPO_ROOT

mx = pytest.importorskip("mlx.core")
gguf = pytest.importorskip("gguf")

M = REPO_ROOT / "modules" / "m14_export"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def export():
    mod = _load(M / "export.py", "m14_export_under_test")
    if not mod.load_m07_train().HAS_MLX:
        pytest.skip("MLX needs an Apple-silicon Mac with a GPU")
    return mod


@pytest.fixture(scope="module")
def gfile(export):
    return sys.modules["gguf_file"]


@pytest.fixture(scope="module")
def sol():
    return _load(M / "solutions" / "exercises.py", "m14_solutions")


@pytest.fixture(scope="module")
def starter():
    return _load(M / "starter" / "exercises.py", "m14_starter")


@pytest.fixture
def outputs(tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    return tmp_path


def _copy(sol):
    return SimpleNamespace(**{k: getattr(sol, k) for k in dir(sol) if not k.startswith("_")})


# --- Review Focus 1: anything missing stops us, with the fix, before a model loads ---


def test_unwritten_exercise_is_caught_before_loading(export, starter):
    with pytest.raises(NotImplementedError, match="Exercise 1"):
        export.preflight(starter)


def test_written_exercises_pass_preflight(export, sol):
    export.preflight(sol)


def test_preflight_catches_a_wrong_return(export, sol):
    broken = _copy(sol)
    broken.quantize_q8_0 = lambda x: list(x)
    with pytest.raises(export.ExerciseError, match="exercise 5"):
        export.preflight(broken)


def test_unwritten_m11_exercise_is_named(export):
    with pytest.raises(export.ExerciseError, match="M11"):
        export.preflight_m11(SimpleNamespace())


def test_unwritten_m5_exercise_is_named(export):
    with pytest.raises(export.ExerciseError, match="M5"):
        export.preflight_m5(SimpleNamespace())


def test_missing_llama_cpp_says_how_to_install(gfile, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(gfile.MissingTool, match="brew install llama.cpp"):
        gfile.llama_tools()


def test_missing_adapter_names_the_module(export, outputs):
    with pytest.raises(export.MissingStep, match="M10"):
        export.check_prerequisites(tiny=False)
    (outputs / "m10" / "adapter").mkdir(parents=True)
    (outputs / "m10" / "adapter" / "adapters.safetensors").write_bytes(b"x")
    with pytest.raises(export.MissingStep, match="M12"):
        export.check_prerequisites(tiny=False)


def _low_disk(monkeypatch, free_gb):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda p: usage(100 * 2**30, 99 * 2**30, int(free_gb * 2**30)))  # fmt: skip


def test_too_little_disk_is_named(export, outputs, monkeypatch):
    _low_disk(monkeypatch, 1)
    with pytest.raises(export.MissingStep, match="GB free"):
        export.check_disk(tiny=False)


def test_a_rerun_that_reuses_the_files_needs_no_new_disk(export, outputs, monkeypatch):
    _low_disk(monkeypatch, 1)
    export.check_disk(tiny=True)  # a tiny run writes kilobytes
    out = outputs / "m14"
    out.mkdir(parents=True, exist_ok=True)
    for name in export.FILES.values():  # the three files are already there, at full size
        with open(out / name, "wb") as f:
            f.truncate(3 * 2**30)
    export.check_disk(tiny=False)


def test_a_format_failure_names_the_adapter_when_mlx_is_low_too(export):
    models = {"mlx": {"format_rate": {"value": 0.92}}, "f16": {"format_rate": {"value": 0.92}}}
    assert "M10" in export.format_hint(models, "f16") and "exercise 4" not in export.format_hint(
        models, "f16")  # fmt: skip
    models["mlx"]["format_rate"]["value"] = 1.0
    assert "exercise 4" in export.format_hint(models, "f16")


# --- Review Focus 2: the F16 file is rebuilt when an adapter or an exercise changes ---


def test_f16_key_follows_adapters_and_exercises(export, outputs, monkeypatch):
    a, b = export.adapter_dirs(tiny=True)
    first = export.f16_key(tiny=True)
    assert export.f16_key(tiny=True) == first, "nothing changed, same key"
    (b / "adapters.safetensors").write_bytes(b"changed")
    second = export.f16_key(tiny=True)
    assert second != first, "a new M12 adapter must rebuild the GGUF"
    monkeypatch.setattr(export, "exercises_sha256", lambda: "other")
    assert export.f16_key(tiny=True) != second, "edited exercises must rebuild the GGUF"


# --- the tiny run, to the F16 file ---


def test_tiny_merge_writes_a_readable_gguf(export, outputs):
    export.merge_stage(tiny=True)
    info = export.load_json(export.outputs_dir() / "merge.json")
    assert info["merge_max_diff"] <= export.MERGE_TOL
    assert info["n_merged"] == 2 * 4 + 1, "q, k, v, o in 2 layers, and the embedding"
    reader = gguf.GGUFReader(str(export.outputs_dir() / export.FILES["f16"]))
    names = {t.name: t for t in reader.tensors}
    assert "token_embd.weight" in names and "blk.1.attn_q.bias" in names
    assert "output.weight" not in names, "tied: llama.cpp reuses the embedding"
    assert names["blk.0.attn_q.weight"].tensor_type == gguf.GGMLQuantizationType.F16
    assert names["blk.0.attn_norm.weight"].tensor_type == gguf.GGMLQuantizationType.F32
    field = reader.fields["qwen2.embedding_length"]
    assert int(field.parts[field.data[0]][0]) == 32


def test_tiny_merge_is_reused_until_something_changes(export, outputs, capsys):
    export.build_f16(SimpleNamespace(tiny=True))
    capsys.readouterr()
    export.build_f16(SimpleNamespace(tiny=True))
    assert "reusing" in capsys.readouterr().out


# --- Review Focus 3: a llama-server that never comes up says why and leaves nothing running ---


def test_server_that_cannot_start_shows_its_log_and_stops(gfile, tmp_path):
    if not shutil.which("llama-server"):
        pytest.skip("llama.cpp isn't installed here")
    bad = tmp_path / "not-a-model.gguf"
    bad.write_bytes(b"not a gguf file")
    server = gfile.Server(bad, log=tmp_path / "server.log", timeout=60)
    with pytest.raises(gfile.ServerFailed, match="llama-server") as e, server:
        pass
    assert "log" in str(e.value)
    assert server.proc.poll() is not None, "the server process must be gone"


# --- Review Focus 2: measurements are redone when the file or your prompts change ---


def test_eval_key_follows_the_file_and_the_prompts(export):
    request = {"mmlu": ["Q1\nAnswer:"], "sentences": ["s"], "system": "x"}
    first = export.eval_key("sha-a", request)
    assert export.eval_key("sha-a", request) == first
    assert export.eval_key("sha-b", request) != first, "a new file is measured again"
    assert export.eval_key("sha-a", {**request, "mmlu": ["Q1\nAnswer: "]}) != first


# --- the tiny run, all the way ---


def test_tiny_run_end_to_end(export, outputs):
    import json
    import subprocess

    code = subprocess.run([sys.executable, str(M / "export.py"), "--tiny"]).returncode
    assert code == 0
    out = outputs / "m14"
    r = json.loads((out / "run.json").read_text())
    assert r["tiny"] and not r["pass"]["passed"], "a tiny run never passes"
    assert "skipped" in r["quantize"] and "skipped" in r["q8_bytes"]
    for model in r["models"].values():
        for key in ("format_rate", "chrf", "buzzword_free", "mmlu"):
            m = model[key]
            assert m["low"] <= m["value"] <= m["high"], f"{key}: {m}"
    card = (out / "MODEL_CARD.md").read_text()
    assert "Apache-2.0" in card and "tiny random model" in card, "a tiny run says so"
    assert "Qwen team" not in card, "a tiny model isn't Qwen's"
    assert "rank 4" in card, "the card reads the adapters' rank from their config"
    assert "LICENSE-2.0" in card, "the card says where the licence text is"
    assert (out / "report.md").exists()
    assert len((out / "runs.jsonl").read_text().splitlines()) == 1


def test_server_is_stopped_if_waiting_for_it_fails(gfile, tmp_path, monkeypatch):
    import subprocess as sp

    real_popen = sp.Popen
    monkeypatch.setattr(gfile.subprocess, "Popen",
                        lambda cmd, **kw: real_popen(["sleep", "60"], **kw))  # fmt: skip

    def broken(route):
        raise KeyboardInterrupt  # Ctrl-C while the model loads

    server = gfile.Server(tmp_path / "x.gguf", log=tmp_path / "server.log", timeout=30)
    monkeypatch.setattr(server, "_get", broken)
    with pytest.raises(KeyboardInterrupt), server:
        pass
    assert server.proc.poll() is not None, "the server process must be gone"
