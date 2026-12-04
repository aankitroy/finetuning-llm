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


def test_too_little_disk_is_named(export, outputs, monkeypatch):
    usage = namedtuple("usage", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda p: usage(100 * 2**30, 99 * 2**30, 2**30))
    with pytest.raises(export.MissingStep, match="GB free"):
        export.check_prerequisites(tiny=True)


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
