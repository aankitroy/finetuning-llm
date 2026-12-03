"""Load the model M13 trains, and its adapter. Owned by the course: train.py and the lesson use it.

The model is Qwen2.5-1.5B-Instruct as downloaded: Qwen already fine-tuned it (SFT, then
preference tuning), so it is M13's "SFT baseline". GRPO puts a LoRA adapter on it. The frozen
reference is the same model with the adapter switched off (its scale set to 0): no second copy
in memory. Only the adapter is saved (outputs/m13/adapter), a few MB.
"""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M7_DIR = ROOT / "modules" / "m07_lora_tools"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODULE_DIR))

import problems  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LORA_SCALE = 2.0
LORA = {
    "num_layers": -1,  # every layer
    "lora_parameters": {
        "rank": 8,
        "scale": LORA_SCALE,
        "dropout": 0.0,
        "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
    },
}


def outputs_root() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs")


def adapter_dir() -> Path:
    return outputs_root() / "m13" / "adapter"


def _load_m07_train():
    spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model_path(tiny: bool = False) -> str:
    return str(_load_m07_train().tiny_mlx_dir()) if tiny else MODEL


class RealText:
    """Prompts and replies as Qwen's tokens."""

    def __init__(self, tok):
        self.tok = tok
        self.end_id = tok.convert_tokens_to_ids("<|im_end|>")
        self.stop_ids = sorted({self.end_id, tok.eos_token_id})

    def prompt_ids(self, question: str) -> list[int]:
        return self.tok.apply_chat_template(problems.messages(question), add_generation_prompt=True)

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids)

    def encode(self, s: str) -> list[int]:
        return self.tok.encode(s, add_special_tokens=False)


class TinyText:
    """A stand-in for --tiny: a random model's tokens read as "Answer: <0, 1 or 2>".

    A random model writes nonsense; reading its first token as a small answer, and stopping on
    one token in four, gives groups with both right and wrong replies, so every part of the
    training loop runs.
    """

    end_id = 4
    stop_ids = list(range(0, 128, 4))

    def prompt_ids(self, question: str) -> list[int]:
        return [2] + [4 + ord(c) % 120 for c in question[-30:]] + [3]

    def decode(self, ids: list[int]) -> str:
        return f"Answer: {ids[0] % 3}" if ids else ""

    def encode(self, s: str) -> list[int]:
        return [4 + ord(c) % 120 for c in s]


def load_model(tiny: bool = False):
    """(model, text): the starting model, and how its prompts and replies are written."""
    from mlx_lm import load

    model, tok = load(model_path(tiny))
    return model, (TinyText() if tiny else RealText(tok))


def add_adapter(model) -> dict:
    """Freeze the model and put a fresh LoRA adapter on it. Fresh means B = 0: no change yet."""
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model.freeze()
    layers = len(model.layers)
    linear_to_lora_layers(model, layers, LORA["lora_parameters"])
    return {"fine_tune_type": "lora", "num_layers": layers, "lora_parameters":
            LORA["lora_parameters"]}  # fmt: skip


def lora_layers(model) -> list:
    from mlx_lm.tuner.lora import LoRALinear

    return [m for _, m in model.named_modules() if isinstance(m, LoRALinear)]


def set_lora_scale(model, value: float) -> None:
    """0 switches the adapter off (the model is the reference again); LORA_SCALE switches it on."""
    for m in lora_layers(model):
        m.scale = value


def load_grpo_model(folder: Path | None = None, tiny: bool = False):
    """The starting model plus a saved GRPO adapter (yours, by default)."""
    folder = Path(folder) if folder else adapter_dir()
    model, text = load_model(tiny)
    add_adapter(model)
    model.load_weights(str(folder / "adapters.safetensors"), strict=False)
    model.eval()
    return model, text


def save_adapter(model, config: dict, folder: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    folder.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(folder / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters()))
    )
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
