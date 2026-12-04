"""The parts of M14 the course gives you: reading adapters, the `gguf` package's writing calls,
and running llama.cpp's programs. Your exercises decide what goes into the file; this puts it
there.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

TOOLS = ("llama-quantize", "llama-server", "llama-tokenize")
SETTERS = {  # your gguf_settings' keys -> the GGUFWriter call that stores each one
    "context_length": "add_context_length",
    "embedding_length": "add_embedding_length",
    "block_count": "add_block_count",
    "feed_forward_length": "add_feed_forward_length",
    "head_count": "add_head_count",
    "head_count_kv": "add_head_count_kv",
    "rope_freq_base": "add_rope_freq_base",
    "layer_norm_rms_epsilon": "add_layer_norm_rms_eps",
}
END = "<|endoftext|>"  # Qwen's end-of-text token: also its padding and its (unused) start token


class MissingTool(Exception):
    """A llama.cpp program isn't installed."""


def llama_tools() -> dict[str, str]:
    """Where each llama.cpp program is, or a plain message saying how to install them."""
    found = {name: shutil.which(name) for name in TOOLS}
    missing = [name for name, path in found.items() if not path]
    if missing:
        raise MissingTool(
            f"M14 needs llama.cpp's programs ({', '.join(missing)} not found). Install them with "
            "`brew install llama.cpp`, then run this again."
        )
    return found


def load_adapter(folder: Path):
    """An adapter's numbers ({name: array}, float32) and its scale, from M10's or M12's folder."""
    import mlx.core as mx

    folder = Path(folder)
    config = json.loads((folder / "adapter_config.json").read_text())
    weights = mx.load(str(folder / "adapters.safetensors"))
    return weights, float(config["lora_parameters"]["scale"])


def write_gguf(path: Path, tensors: dict, settings: dict, vocab: tuple | None,
               chat_template: str | None, name: str) -> None:  # fmt: skip
    """Write a GGUF file: the settings, the vocabulary (if given) and the tensors, as numpy
    arrays already named the llama.cpp way (float16 for matrices, float32 for vectors)."""
    import gguf

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    w = gguf.GGUFWriter(str(tmp), "qwen2")
    w.add_name(name)
    for key, value in settings.items():
        if key not in SETTERS:
            raise KeyError(f"gguf_settings returned {key!r}, which isn't one of {list(SETTERS)}")
        getattr(w, SETTERS[key])(value)
    w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    if vocab is not None:
        tokens, types, merges = vocab
        w.add_tokenizer_model("gpt2")
        w.add_tokenizer_pre("qwen2")
        w.add_token_list(tokens)
        w.add_token_types([int(t) for t in types])
        w.add_token_merges(merges)
        end = tokens.index(END)
        w.add_eos_token_id(end)
        w.add_pad_token_id(end)
        w.add_bos_token_id(end)
        w.add_add_bos_token(False)
    if chat_template:
        w.add_chat_template(chat_template)
    for tensor_name, array in tensors.items():
        w.add_tensor(tensor_name, array)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    tmp.replace(path)  # only a finished file gets the real name


def llama_tokenize(gguf_path: Path, text: str) -> list[int]:
    """The token ids llama.cpp gives text, with the vocabulary in the GGUF file."""
    out = subprocess.run(
        ["llama-tokenize", "-m", str(gguf_path), "--stdin", "--ids", "--log-disable",
         "--no-escape"],
        input=text, capture_output=True, text=True, check=True,
    )  # fmt: skip
    return json.loads(out.stdout.strip().splitlines()[-1])
