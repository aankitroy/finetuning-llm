"""Each built module's checkpoint must pass with its reference solutions.

Runs in a temp outputs dir, so the learner's real outputs/ and progress are untouched.
Skipped when the course dependencies (PyTorch) aren't installed.
"""

import os
import shutil
import subprocess
import sys

import pytest

from tests.conftest import REPO_ROOT

MODULES = [
    ("m01_pytorch_essentials", ["train.py", "--tiny"]),
    ("m02_how_llms_work", ["generate.py", "--tiny"]),
    ("m03_tokenizers", ["tokenize_check.py", "--offline"]),
    ("m04_training_loop", ["train.py", "--tiny"]),
    (
        "m05_full_finetune",
        [["train.py", "--loop", "--tiny"], ["train.py", "--trainer", "--tiny"]],
    ),
    ("m06_lora_from_scratch", ["train.py", "--tiny"]),
    ("m07_lora_tools", ["train.py", "--tiny"]),
    ("m08_qlora", [["prepare.py", "--tiny"], ["train.py", "--tiny"]]),
    (
        "m09_data",
        [["generate.py", "--tiny"], ["build.py"], ["validate.py"], ["train.py", "--tiny"]],
    ),
    ("m10_sft", [["../m09_data/build.py"], ["train.py", "--tiny"]]),
    (
        "m11_evaluation",
        [
            ["../m07_lora_tools/train.py", "--tiny", "--tool", "mlx"],
            ["../m08_qlora/prepare.py", "--tiny"],
            ["../m08_qlora/train.py", "--tiny"],
            ["../m09_data/generate.py", "--tiny"],
            ["../m09_data/build.py"],
            ["../m10_sft/train.py", "--tiny"],
            ["report.py", "--tiny"],
        ],
    ),
    (
        "m12_preference_tuning",
        [
            ["../m07_lora_tools/train.py", "--tiny", "--tool", "mlx"],
            ["../m08_qlora/prepare.py", "--tiny"],
            ["../m09_data/generate.py", "--tiny"],
            ["../m09_data/build.py"],
            ["../m10_sft/train.py", "--tiny"],
            ["train.py", "--tiny"],
            ["train.py", "--tiny", "--orpo"],
        ],
    ),
    ("m13_grpo", [["train.py", "--tiny", "--beta", "0"], ["train.py", "--tiny"]]),
    ("m14_export", [["export.py", "--tiny"]]),
    ("m15_serve", [["bench.py", "--tiny"]]),
    ("m16_capstone", [["capstone.py", "--tiny"]]),
    ("m17_vision_language", [["train.py", "--tiny"]]),
    ("m18_speech_to_text", [["train.py", "--tiny"]]),
    ("m19_image_generation", [["train.py", "--tiny"]]),
]


@pytest.mark.parametrize("slug,train", MODULES)
def test_checkpoint_passes_with_solutions(slug, train, tmp_path):
    pytest.importorskip("torch")
    if slug in (
        "m08_qlora",
        "m09_data",
        "m10_sft",
        "m11_evaluation",
        "m12_preference_tuning",
        "m13_grpo",
        "m14_export",
        "m16_capstone",
    ):  # MLX only: Apple-silicon Macs with a usable GPU
        mx = pytest.importorskip("mlx.core")
        if not mx.metal.is_available():
            pytest.skip("MLX has no GPU here")
    if slug == "m18_speech_to_text" and not shutil.which("say"):
        pytest.skip("M18's clips are spoken by macOS's say")
    env = {
        **os.environ,
        "FTCOURSE_SOLUTIONS": "1",
        "FTCOURSE_OUTPUTS": str(tmp_path),
        "PYTHONPATH": str(REPO_ROOT),
    }
    env.pop("FTCOURSE_RECORD", None)
    module_dir = REPO_ROOT / "modules" / slug
    runs = train if isinstance(train[0], list) else [train]  # some modules need several runs
    for cmd in runs:
        run = subprocess.run(
            [sys.executable, str(module_dir / cmd[0]), *cmd[1:]],
            env=env,
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert run.returncode == 0, run.stdout + run.stderr
    check = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(module_dir / "tests")],
        env=env,
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        timeout=120,
    )
    assert check.returncode == 0, check.stdout + check.stderr
