"""make doctor: llama.cpp is reported as optional until M14 needs it."""

import importlib.util

from tests.conftest import REPO_ROOT


def _doctor():
    spec = importlib.util.spec_from_file_location("doctor", REPO_ROOT / "scripts" / "doctor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_llama_cpp_missing_is_optional_with_the_fix(monkeypatch):
    doctor = _doctor()
    monkeypatch.setattr(doctor.shutil, "which", lambda name: None)
    assert doctor.llama_cpp_available() is None
    line = doctor.llama_cpp_line(None)
    assert "○" in line and "brew install llama.cpp" in line and "M14" in line


def test_llama_cpp_found(monkeypatch):
    doctor = _doctor()
    monkeypatch.setattr(doctor.shutil, "which", lambda name: f"/opt/homebrew/bin/{name}")
    assert doctor.llama_cpp_available() is True
    assert "✔" in doctor.llama_cpp_line(True)
