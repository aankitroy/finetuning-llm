"""Turn your rewrite assistant into one file llama.cpp can run, in three sizes. About 10 minutes.

    uv run python modules/m14_export/export.py         # after M12; needs `brew install llama.cpp`
    uv run python modules/m14_export/export.py --tiny  # a tiny random model, seconds

1. Merge: Qwen2.5-1.5B plus your M10 adapter, then your M12 DPO adapter, added into the weights
   with your merge_lora. mlx-lm's own fuse() does the same, as a check.
2. Write rewrite-f16.gguf with your tensor names, settings and vocabulary; check that llama.cpp
   splits text into the same tokens as Hugging Face's tokenizer.
3. Quantize with llama-quantize to Q8_0 and Q4_K_M; your quantize_q8_0 must give the same bytes.
4. Test each file in llama-server: M5's 50 test sentences and M11's 285 MMLU questions, with
   intervals from your M11 code.
5. A model card, and outputs/m14/run.json and report.md.
Each heavy step runs in its own process, so its memory is freed before the next one.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M5_DIR = ROOT / "modules" / "m05_full_finetune"
M7_DIR = ROOT / "modules" / "m07_lora_tools"
M10_DIR = ROOT / "modules" / "m10_sft"
M11_DIR = ROOT / "modules" / "m11_evaluation"
M12_DIR = ROOT / "modules" / "m12_preference_tuning"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(MODULE_DIR))
sys.path.insert(0, str(M12_DIR))
sys.path.insert(0, str(M10_DIR))

import dpo_model  # noqa: E402
import gguf_file  # noqa: E402
import reply_format  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

MODEL = dpo_model.MODEL  # Qwen/Qwen2.5-1.5B, the base M10 and M12 trained on
NAME = "rewrite-assistant"
FILES = {"f16": "rewrite-f16.gguf", "q8_0": "rewrite-q8_0.gguf", "q4_k_m": "rewrite-q4_k_m.gguf"}
MERGE_TOL = 1e-2  # your merge vs mlx-lm's, in bf16 terms: a couple of rounding steps
MIN_FREE_GB = 8  # the three files take about 5.7 GB
TINY_LORA = {"rank": 4, "scale": 2.0, "dropout": 0.0,
             "keys": ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                      "self_attn.o_proj", "model.embed_tokens"]}  # fmt: skip
TOKENIZE_TEXTS = [  # llama.cpp must split each into exactly the ids Hugging Face does
    "Café naïve résumé — we'll “leverage” synergies<|im_end|>",
    None,  # the chat prompt for one of M5's sentences, built from the template when needed
    "def area(r):\n    return 3.14159 * r ** 2  # 1234567890\n",
    "Emoji 🙂, 中文, and ünïcödé",
    "   three leading spaces\tand a tab",
]
CACHE_LIMIT_GB = 2


class ExerciseError(Exception):
    """An exercise returned the wrong kind of thing."""


class MissingStep(Exception):
    """Something this needs isn't there yet."""


class StageFailed(Exception):
    """A step, in its own process, stopped. Its own message is already printed."""


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_m07_train():
    return _load(M7_DIR / "train.py", "m07_train")


def outputs_dir() -> Path:
    return dpo_model.outputs_root() / "m14"


def load_json(path: Path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            h.update(chunk)
    return h.hexdigest()


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return _sha256(folder / "exercises.py")


# --- checks before anything loads ---


def preflight(ex) -> None:
    """Call every exercise once on something tiny, so an unwritten one stops us before loading."""
    import mlx.core as mx
    import numpy as np

    merged = ex.merge_lora(mx.zeros((2, 3)), mx.zeros((3, 1)), mx.zeros((1, 2)), 1.0)
    if tuple(getattr(merged, "shape", ())) != (2, 3):
        raise ExerciseError(f"merge_lora should keep the weight's shape (2, 3), not {merged!r} "
                            "(exercise 1). Is the change turned around with .T?")  # fmt: skip
    name = ex.gguf_tensor_name("model.norm.weight")
    if name != "output_norm.weight":
        raise ExerciseError(f"gguf_tensor_name('model.norm.weight') should be 'output_norm.weight',"
                            f" not {name!r} (exercise 2)")  # fmt: skip
    config = {"max_position_embeddings": 8, "hidden_size": 4, "num_hidden_layers": 1,
              "intermediate_size": 8, "num_attention_heads": 2, "num_key_value_heads": 1,
              "rope_theta": 1e4, "rms_norm_eps": 1e-6}  # fmt: skip
    s = ex.gguf_settings(config)
    if not isinstance(s, dict) or set(s) != set(gguf_file.SETTERS):
        raise ExerciseError(f"gguf_settings should return a dict with the keys "
                            f"{sorted(gguf_file.SETTERS)}, not {s!r} (exercise 3)")  # fmt: skip
    vocab = ex.build_vocab({"model": {"vocab": {"a": 0}, "merges": []}, "added_tokens": []}, 2)
    if not isinstance(vocab, tuple) or len(vocab) != 3:
        raise ExerciseError("build_vocab should return (tokens, types, merges) (exercise 4)")
    q = ex.quantize_q8_0(np.zeros(32, np.float32))
    if not isinstance(q, bytes) or len(q) != 34:
        raise ExerciseError(f"quantize_q8_0 of 32 zeros should be 34 bytes, not {q!r} "
                            "(exercise 5)")  # fmt: skip
    b = ex.bits_per_weight(34, 32)
    if not isinstance(b, int | float):
        raise ExerciseError(f"bits_per_weight should return a number, not {b!r} (exercise 6)")


def preflight_m5(ex5) -> None:
    """The rewrites are scored with your M5 chrF and buzzword count."""
    try:
        ex5.chrf("a plain sentence", "a plain sentence")
        ex5.count_buzzwords("we leverage synergy", ["leverage"])
    except (AttributeError, NotImplementedError) as e:
        raise ExerciseError(
            f"M14 scores rewrites with your M5 exercises, and one isn't ready ({e}). "
            "Finish M5's exercises first: make check M=5"
        ) from e


def preflight_m11(ex11) -> None:
    """The comparison uses your M11 exercises: call each once before anything loads."""
    try:
        ex11.bootstrap_ci([1.0, 0.0], n=10)
        ex11.paired_difference([1.0, 0.0], [0.0, 0.0], n=10)
        ex11.mmlu_prompt({"question": "q", "choices": ["a", "b", "c", "d"], "answer": "A"})
        ex11.pick_letter({"A": 0.0, "B": -1.0, "C": -1.0, "D": -1.0})
    except (AttributeError, NotImplementedError) as e:
        raise ExerciseError(
            f"M14 measures each file with your M11 exercises, and one isn't ready ({e}). "
            "Finish M11's exercises first: make check M=11"
        ) from e


def check_prerequisites(tiny: bool) -> None:
    """Adapters, llama.cpp and disk space, each with its fix."""
    if not tiny:
        for module, folder, step in (("M10", dpo_model.m10_adapter_dir(), "modules/m10_sft"),
                                     ("M12", dpo_model.dpo_adapter_dir(),
                                      "modules/m12_preference_tuning")):  # fmt: skip
            if not (folder / "adapters.safetensors").exists():
                raise MissingStep(
                    f"M14 exports your {module} adapter, and {folder} has none. "
                    f"Run {module}'s train.py first: uv run python {step}/train.py"
                )
        try:
            gguf_file.llama_tools()
        except gguf_file.MissingTool as e:
            raise MissingStep(str(e)) from e
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(out).free / 2**30
    if free < MIN_FREE_GB:
        raise MissingStep(
            f"The three GGUF files need about 6 GB, and only {free:.1f} GB free is "
            f"left on this disk; free {MIN_FREE_GB} GB, then run this again."
        )


# --- step 1: merge, and write the F16 file ---


def make_tiny_adapters() -> tuple[Path, Path]:
    """Two random adapters on the tiny model, standing in for M10's and M12's."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    folders = (outputs_dir() / "tiny_adapters" / "m10", outputs_dir() / "tiny_adapters" / "m12")
    for seed, folder in enumerate(folders):
        if (folder / "adapters.safetensors").exists():
            continue
        model, _ = load(dpo_model.model_path(tiny=True))
        model.freeze()
        linear_to_lora_layers(model, len(model.layers), TINY_LORA)
        mx.random.seed(seed)
        weights = {k: (mx.random.normal(v.shape) * 0.05 if k.endswith("lora_b") else v)
                   for k, v in tree_flatten(model.trainable_parameters())}  # fmt: skip
        folder.mkdir(parents=True, exist_ok=True)
        mx.save_safetensors(str(folder / "adapters.safetensors"), weights)
        (folder / "adapter_config.json").write_text(json.dumps({
            "fine_tune_type": "lora", "num_layers": len(model.layers),
            "lora_parameters": TINY_LORA}))  # fmt: skip
    return folders


def adapter_dirs(tiny: bool) -> tuple[Path, Path]:
    return make_tiny_adapters() if tiny else (dpo_model.m10_adapter_dir(),
                                              dpo_model.dpo_adapter_dir())  # fmt: skip


def f16_key(tiny: bool) -> str:
    """Changes with anything the F16 file depends on: the model, both adapters, your code."""
    blob = ["tiny" if tiny else MODEL, exercises_sha256(),
            *[_sha256(d / f) for d in adapter_dirs(tiny)
              for f in ("adapters.safetensors", "adapter_config.json")]]  # fmt: skip
    return hashlib.sha256(json.dumps(blob).encode()).hexdigest()[:16]


def source_dir(tiny: bool) -> Path:
    """The model's config.json and tokenizer files."""
    if tiny:
        return Path(dpo_model.model_path(tiny=True))
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(MODEL, allow_patterns=["*.json", "merges.txt", "vocab.json"]))


def merge_into(ex, weights: dict, adapter_dir: Path) -> list[str]:
    """Add one adapter into weights ({name: array}) with your merge_lora. Returns what changed."""
    adapter, scale = gguf_file.load_adapter(adapter_dir)
    changed = []
    for key in sorted(adapter):
        if not key.endswith(".lora_a"):
            continue
        base = key[: -len(".lora_a")]
        name = base + ".weight"
        weights[name] = ex.merge_lora(
            weights[name],
            adapter[key],
            adapter[base + ".lora_b"],
            scale,
            embedding=name.endswith("embed_tokens.weight"),
        )
        changed.append(name)
    return changed


def mlx_lm_reference(tiny: bool, folders) -> dict:
    """The same merge done by mlx-lm itself: load each adapter, then fuse() it in."""
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.utils import load_adapters

    model, _ = load(dpo_model.model_path(tiny))
    for folder in folders:
        load_adapters(model, str(folder))
        dpo_model.fuse(model)
    return dict(tree_flatten(model.parameters()))


def to_gguf_tensors(ex, weights: dict) -> dict:
    """Your names, float16 matrices and float32 vectors, ready for the file."""
    import mlx.core as mx
    import numpy as np

    out = {}
    for name, w in weights.items():
        new = ex.gguf_tensor_name(name)
        if new is None:
            continue
        a = np.array(w.astype(mx.float32))
        out[new] = a if a.ndim == 1 else a.astype(np.float16)
    return out


def merge_stage(tiny: bool) -> None:
    """Merge both adapters with your code, write the F16 file, and check against mlx-lm."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm import load

    m7 = load_m07_train()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    ex = load_exercise(MODULE_DIR)
    start = time.perf_counter()
    key = f16_key(tiny)
    folders = adapter_dirs(tiny)
    print(f"merge: loading {dpo_model.model_path(tiny)}...", flush=True)
    model, _ = load(dpo_model.model_path(tiny))
    weights = dict(tree_flatten(model.parameters()))
    del model
    changed = []
    for folder in folders:
        print(f"merge: adding {folder} with your merge_lora", flush=True)
        changed += merge_into(ex, weights, folder)
    mx.eval(weights)
    src = source_dir(tiny)
    config = json.loads((src / "config.json").read_text())
    vocab = None
    if not tiny:  # the tiny model's tokenizer isn't the kind llama.cpp reads
        tokenizer_json = json.loads((src / "tokenizer.json").read_text())
        vocab = ex.build_vocab(tokenizer_json, int(weights["model.embed_tokens.weight"].shape[0]))
    template = json.loads((src / "tokenizer_config.json").read_text()).get("chat_template")
    path = outputs_dir() / FILES["f16"]
    print(f"write: {path}", flush=True)
    tensors = to_gguf_tensors(ex, weights)
    gguf_file.write_gguf(path, tensors, ex.gguf_settings(config), vocab, template, NAME)
    n_tensors = len(tensors)
    del tensors
    merged = {name: weights[name] for name in set(changed)}
    del weights
    print("check: the same merge with mlx-lm's fuse()", flush=True)
    ref = mlx_lm_reference(tiny, folders)
    diff = max(mx.abs(merged[n].astype(mx.float32) - ref[n].astype(mx.float32)).max().item()
               for n in merged)  # fmt: skip
    (outputs_dir() / "merge.json").write_text(json.dumps({
        "key": key, "merge_max_diff": diff, "n_merged": len(merged), "n_tensors": n_tensors,
        "f16_bytes": path.stat().st_size, "f16_sha256": _sha256(path),
        "peak_gb": round(m7.process_peak_gb(), 2), "seconds": round(time.perf_counter() - start, 1),
    }) + "\n")  # fmt: skip


def run_child(stage: str, tiny: bool) -> None:
    cmd = [sys.executable, __file__, "--stage", stage] + (["--tiny"] if tiny else [])
    code = subprocess.run(cmd).returncode
    if code < 0:  # stopped by a signal: on a Mac that's almost always macOS freeing memory
        raise StageFailed(
            f"The {stage} step was stopped by macOS, most likely because the Mac ran out of "
            "memory. Close the lesson notebook and other big apps, then run export.py again."
        )
    if code != 0:
        raise StageFailed(f"The {stage} step stopped (see its message above).")


def build_f16(args) -> dict:
    """The F16 file, made again only when the model, an adapter or your exercises changed."""
    key = f16_key(args.tiny)
    info = load_json(outputs_dir() / "merge.json")
    if info and info.get("key") == key and (outputs_dir() / FILES["f16"]).exists():
        print("merge: reusing the F16 file made last time (nothing it depends on changed).")
        return info
    run_child("merge", args.tiny)
    return load_json(outputs_dir() / "merge.json")


# --- step 2: does llama.cpp read the vocabulary the way Hugging Face does? ---


def tokenize_texts(tiny: bool) -> list[str]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(source_dir(tiny)))
    sentence = json.loads((M5_DIR / "data" / "test.jsonl").read_text().splitlines()[0])["jargon"]
    chat = tok.apply_chat_template([{"role": "system", "content": reply_format.SYSTEM},
                                    {"role": "user", "content": sentence}],
                                   add_generation_prompt=True, tokenize=False)  # fmt: skip
    return [chat if t is None else t for t in TOKENIZE_TEXTS]


def tokenize_check(tiny: bool) -> dict:
    if tiny:
        return {"skipped": "the tiny model's tokenizer isn't one llama.cpp reads"}
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(source_dir(tiny)))
    texts = tokenize_texts(tiny)
    bad = []
    for text in texts:
        want = tok.encode(text, add_special_tokens=False)
        got = gguf_file.llama_tokenize(outputs_dir() / FILES["f16"], text)
        if got != want:
            bad.append({"text": text, "llama_cpp": got, "hugging_face": want})
    print(f"tokenize: {len(texts) - len(bad)} of {len(texts)} texts split the same way", flush=True)
    return {"texts": len(texts), "mismatches": bad, "ok": not bad}


def run(args) -> dict:
    start = time.perf_counter()
    ex = load_exercise(MODULE_DIR)
    preflight(ex)
    preflight_m5(load_exercise(M5_DIR))
    preflight_m11(load_exercise(M11_DIR))
    check_prerequisites(args.tiny)
    merged = build_f16(args)
    tokenize = tokenize_check(args.tiny)
    return {
        "model": "tiny" if args.tiny else MODEL,
        "merge_max_diff": merged["merge_max_diff"],
        "merge_ok": merged["merge_max_diff"] <= MERGE_TOL,
        "n_merged": merged["n_merged"], "tokenize": tokenize,
        "peak_mem_gb": merged["peak_gb"],
        "seconds": round(time.perf_counter() - start, 1),
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
    }  # fmt: skip


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    ap.add_argument("--stage", help=argparse.SUPPRESS)  # internal: one step, in its own process
    args = ap.parse_args()
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("export.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    stages = {"merge": lambda: merge_stage(args.tiny)}
    try:
        if args.stage:
            stages[args.stage]()
            return 0
        s = run(args)
    except (MissingStep, StageFailed, ExerciseError) as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. {m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=MODEL, size="about 3 GB")
    out = outputs_dir()
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
