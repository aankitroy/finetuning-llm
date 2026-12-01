"""Load the models M12 works with. Owned by the course: train.py, the lesson, M13 and M14 use it.

The SFT model is the base Qwen2.5-1.5B with your M10 adapter, loaded with your M7
load_mlx_adapter and then *fused*: the adapter's numbers are added into the model's own weights,
so it becomes an ordinary model again. DPO puts a new LoRA adapter on top of that. Only that new
adapter is saved (outputs/m12/adapter), a few MB; load_dpo_model rebuilds the whole thing.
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

from common.checkpoint import load_exercise  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B"  # the base model M10 started from
# The same adapter as M10's: rank 8 on the attention projections and the token embedding.
LORA = {
    "num_layers": -1,  # every layer
    "lora_parameters": {
        "rank": 8,
        "scale": 2.0,
        "dropout": 0.0,
        "keys": [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "model.embed_tokens",
        ],
    },
}


def outputs_root() -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs")


def m10_adapter_dir() -> Path:
    return outputs_root() / "m10" / "adapter"


def dpo_adapter_dir() -> Path:
    return outputs_root() / "m12" / "adapter"


def _load_m07_train():
    spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def model_path(tiny: bool = False) -> str:
    return str(_load_m07_train().tiny_mlx_dir()) if tiny else MODEL


def fuse(model):
    """Add every LoRA adapter's numbers into the weights it sits on, in place."""
    from mlx.utils import tree_unflatten

    fused = [(name, m.fuse()) for name, m in model.named_modules() if hasattr(m, "fuse")]
    if fused:
        model.update_modules(tree_unflatten(fused))
    return model


def load_sft_model(tiny: bool = False):
    """The base model with your M10 adapter, fused: M12's starting point and its reference."""
    ex7 = load_exercise(M7_DIR)
    model, tok = ex7.load_mlx_adapter(model_path(tiny), str(m10_adapter_dir()))
    return fuse(model), tok


def add_dpo_adapter(model):
    """Freeze the model and put a fresh LoRA adapter on it. Fresh means B = 0: no change yet."""
    from mlx_lm.tuner.utils import linear_to_lora_layers

    model.freeze()
    layers = len(model.layers)
    linear_to_lora_layers(model, layers, LORA["lora_parameters"])
    return {"fine_tune_type": "lora", "num_layers": layers, **{k: v for k, v in LORA.items()
            if k != "num_layers"}}  # fmt: skip


def load_dpo_model(adapter_dir: Path | None = None, tiny: bool = False):
    """The SFT model plus a saved DPO adapter (yours, by default)."""
    folder = Path(adapter_dir) if adapter_dir else dpo_adapter_dir()
    model, tok = load_sft_model(tiny)
    add_dpo_adapter(model)
    model.load_weights(str(folder / "adapters.safetensors"), strict=False)
    model.eval()
    return model, tok


def save_dpo_adapter(model, config: dict, folder: Path) -> None:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    folder.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(folder / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters()))
    )
    (folder / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
