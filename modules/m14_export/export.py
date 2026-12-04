"""Turn your rewrite assistant into one file llama.cpp can run, in three sizes. About 4 minutes.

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
import math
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
QUANTS = {"q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}  # file kind -> llama-quantize's name for it
BYTE_CHECK = ["token_embd.weight", "blk.0.attn_q.weight", "blk.27.ffn_down.weight"]
MAX_TOKENS = 96  # as M10 and M12
N_PROBS = 40  # MMLU: the server's 40 likeliest next tokens; a letter not among them gets -inf
LETTERS = ["A", "B", "C", "D"]
FORMAT_MIN = 0.95
Q4_RATIO = 0.90  # Q4_K_M must keep this share of F16's MMLU
NO_COST = ["format_rate", "mmlu"]  # Q8_0 must not be worse than F16 beyond noise on these
TINY = {"sentences": 4, "mmlu": 6, "max_tokens": 8}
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


def load_m10_train():
    return _load(M10_DIR / "train.py", "m10_train")


def load_m11_report():
    return _load(M11_DIR / "report.py", "m11_report")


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
    check_disk(tiny)


def check_disk(tiny: bool) -> None:
    """Room for the three files, less what they already take (a rerun replaces them)."""
    if tiny:
        return  # a tiny run writes kilobytes
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    there = sum((out / f).stat().st_size for f in FILES.values() if (out / f).exists()) / 2**30
    need = max(0.0, MIN_FREE_GB - there)
    free = shutil.disk_usage(out).free / 2**30
    if free < need:
        raise MissingStep(
            f"The three GGUF files need about 6 GB, and only {free:.1f} GB free is "
            f"left on this disk; free {need:.0f} GB, then run this again."
        )


def format_hint(models: dict, kind: str) -> str:
    """Why a file might answer out of format: the adapters themselves, or the export."""
    mlx = models.get("mlx", {}).get("format_rate", {}).get("value", 1.0)
    if mlx < FORMAT_MIN:
        return (f"The MLX model, before export, is also in the format only {100 * mlx:.0f}% of "
                "the time, so the export isn't the cause: your M10 or M12 adapter is. Train "
                "M10 again (or M12, if M10's checkpoint passes), then run export.py "
                "again.")  # fmt: skip
    return (f"The MLX model, before export, is in the format {100 * mlx:.0f}% of the time, so "
            f"something changed in the {kind} file. If F16 is low too, check the vocabulary "
            "(exercise 4) and the names and settings (exercises 2 and 3).")  # fmt: skip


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


# --- step 3: quantize, and check your Q8_0 byte for byte ---


def quantize(tiny: bool, merged: dict) -> dict:
    """llama-quantize's Q8_0 and Q4_K_M, made again only when the F16 file changed."""
    if tiny:
        return {"skipped": "llama.cpp can't read the tiny model's vocabulary"}
    saved = load_json(outputs_dir() / "quantize.json")
    files = {k: outputs_dir() / FILES[k] for k in QUANTS}
    if (
        saved
        and saved.get("f16_sha256") == merged["f16_sha256"]
        and all(p.exists() for p in files.values())
    ):
        print("quantize: reusing the Q8_0 and Q4_K_M files made last time.")
        return saved
    out = {"f16_sha256": merged["f16_sha256"], "files": {}}
    for kind, path in files.items():
        print(f"quantize: {QUANTS[kind]} -> {path.name}", flush=True)
        start = time.perf_counter()
        done = subprocess.run(["llama-quantize", str(outputs_dir() / FILES["f16"]), str(path),
                               QUANTS[kind]], capture_output=True, text=True)  # fmt: skip
        if done.returncode != 0:
            tail = "\n".join((done.stdout + done.stderr).splitlines()[-10:])
            raise StageFailed(f"llama-quantize couldn't make {QUANTS[kind]}:\n{tail}")
        out["files"][kind] = {"bytes": path.stat().st_size, "sha256": _sha256(path),
                              "seconds": round(time.perf_counter() - start, 1)}  # fmt: skip
    (outputs_dir() / "quantize.json").write_text(json.dumps(out) + "\n")
    return out


def q8_byte_check(ex, tiny: bool) -> dict:
    """Your quantize_q8_0 on the F16 file's numbers, against the bytes llama-quantize wrote."""
    if tiny:
        return {"skipped": "no llama-quantize file to compare with in a tiny run", "match": None}
    import gguf
    import numpy as np

    f16 = {t.name: t for t in gguf.GGUFReader(str(outputs_dir() / FILES["f16"])).tensors}
    q8 = {t.name: t for t in gguf.GGUFReader(str(outputs_dir() / FILES["q8_0"])).tensors}
    result = {}
    for name in BYTE_CHECK:
        x, theirs = np.asarray(f16[name].data), np.asarray(q8[name].data)
        same = True
        for start in range(0, len(x), 4096):  # a slice of rows at a time: the embedding is big
            mine = ex.quantize_q8_0(x[start : start + 4096].astype(np.float32))
            same = same and mine == theirs[start : start + 4096].tobytes()
        result[name] = same
        print(f"Q8_0 bytes: {name} {'same' if same else 'DIFFERENT'}", flush=True)
    return {"tensors": result, "match": all(result.values())}


def n_weights(path: Path) -> int:
    import gguf

    return int(sum(t.n_elements for t in gguf.GGUFReader(str(path)).tensors))


# --- step 4: measure each file (llama-server) and the MLX model it came from ---


def eval_request(ex11, tiny: bool) -> dict:
    test = [json.loads(x) for x in (M5_DIR / "data" / "test.jsonl").read_text().splitlines()]
    mmlu = [json.loads(x) for x in (M11_DIR / "data" / "mmlu.jsonl").read_text().splitlines()]
    if tiny:
        test, mmlu = test[: TINY["sentences"]], mmlu[: TINY["mmlu"]]
    return {"system": reply_format.SYSTEM, "sentences": [t["jargon"] for t in test],
            "plain": [t["plain"] for t in test], "answers": [q["answer"] for q in mmlu],
            "mmlu": [ex11.mmlu_prompt(q) for q in mmlu],
            "max_tokens": TINY["max_tokens"] if tiny else MAX_TOKENS,
            "n_probs": N_PROBS}  # fmt: skip


def eval_key(file_sha: str, request: dict) -> str:
    """Changes with the file and with anything asked of it (your mmlu_prompt included)."""
    blob = [file_sha, {k: request[k] for k in sorted(request) if k not in ("plain", "answers")}]
    return hashlib.sha256(json.dumps(blob, sort_keys=True).encode()).hexdigest()[:16]


def eval_gguf(kind: str, file_sha: str, request: dict) -> dict:
    """One llama-server for one file: greedy rewrites, then each MMLU letter's log-probability."""
    path = outputs_dir() / "eval" / f"{kind}.json"
    key = eval_key(file_sha, request)
    saved = load_json(path)
    if saved and saved.get("key") == key:
        print(f"{kind}: reusing the answers saved last time (the file hasn't changed).")
        return saved
    print(f"{kind}: starting llama-server with {FILES[kind]}", flush=True)
    replies, logprobs = [], []
    with gguf_file.Server(
        outputs_dir() / FILES[kind], log=outputs_dir() / "llama-server.log"
    ) as srv:
        print(f"{kind}: {len(request['sentences'])} rewrites", flush=True)
        start = time.perf_counter()
        for s in request["sentences"]:
            replies.append(
                srv.chat(
                    [
                        {"role": "system", "content": request["system"]},
                        {"role": "user", "content": s},
                    ],
                    request["max_tokens"],
                )
            )
        gen_seconds = time.perf_counter() - start
        print(f"{kind}: {len(request['mmlu'])} MMLU questions", flush=True)
        for prompt in request["mmlu"]:
            top = srv.next_token_logprobs(prompt, request["n_probs"])
            logprobs.append({L: max([lp for t, lp in top.items() if t.strip() == L],
                                    default=-math.inf) for L in LETTERS})  # fmt: skip
    data = {"key": key, "replies": replies, "mmlu_logprobs": logprobs,
            "gen_seconds": round(gen_seconds, 2),
            "tokens_per_sec": round(sum(r["n_tokens"] for r in replies) / gen_seconds,
                                    1)}  # fmt: skip
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + "\n")
    return data


def mlx_key(tiny: bool, request: dict) -> str:
    adapters = [_sha256(d / "adapters.safetensors") for d in adapter_dirs(tiny)]
    return eval_key(json.dumps(["tiny" if tiny else MODEL, *adapters]), request)


def eval_mlx_stage(tiny: bool) -> None:
    """The model as MLX runs it (mlx-lm's merge): the same questions, for reference."""
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.tuner.utils import load_adapters

    m7, m10, m11 = load_m07_train(), load_m10_train(), load_m11_report()
    mx.set_cache_limit(CACHE_LIMIT_GB * 1024**3)
    request = load_json(outputs_dir() / "eval" / "mlx.request.json")
    print("mlx: loading the model with both adapters, merged by mlx-lm", flush=True)
    model, tok = load(dpo_model.model_path(tiny))
    for folder in adapter_dirs(tiny):
        load_adapters(model, str(folder))
        dpo_model.fuse(model)
    model.eval()
    text = m10.TinyChat() if tiny else m10.RealChat(tok)
    print(f"mlx: {len(request['sentences'])} rewrites", flush=True)
    prompts = [text.prompt_ids([{"role": "system", "content": request["system"]},
                                {"role": "user", "content": s}])
               for s in request["sentences"]]  # fmt: skip
    out = m10.generate(model, text, prompts, request["max_tokens"])
    replies = [{"text": r["text"].strip(), "stopped": r["stopped"], "n_tokens": None} for r in out]
    print(f"mlx: {len(request['mmlu'])} MMLU questions", flush=True)
    letters, logprobs = m11.letter_ids(tok, tiny), []
    for prompt in request["mmlu"]:
        logits = model(mx.array([m11.mmlu_ids(tok, prompt, tiny)]))[0, -1].astype(mx.float32)
        logp = logits - mx.logsumexp(logits)
        logprobs.append(
            {L: round(logp[i].item(), 4) for L, i in zip(LETTERS, letters, strict=True)}
        )
    (outputs_dir() / "eval" / "mlx.json").write_text(json.dumps({
        "key": request["key"], "replies": replies, "mmlu_logprobs": logprobs,
        "tokens_per_sec": None, "peak_gb": round(m7.process_peak_gb(), 2)}) + "\n")  # fmt: skip


def eval_mlx(tiny: bool, request: dict) -> dict:
    key = mlx_key(tiny, request)
    saved = load_json(outputs_dir() / "eval" / "mlx.json")
    if saved and saved.get("key") == key:
        print("mlx: reusing the answers saved last time.")
        return saved
    (outputs_dir() / "eval").mkdir(parents=True, exist_ok=True)
    (outputs_dir() / "eval" / "mlx.request.json").write_text(json.dumps({**request, "key": key}))
    run_child("eval-mlx", tiny)
    return load_json(outputs_dir() / "eval" / "mlx.json")


# --- step 5: compare, with your M5 and M11 code ---


def score(ex5, ex11, raw: dict, request: dict, buzz: list[str]) -> dict:
    """Per sentence: in the format, chrF, no buzzwords. Per question: right or not."""
    per = {"format_rate": [], "chrf": [], "buzzword_free": []}
    for r, plain in zip(raw["replies"], request["plain"], strict=True):
        parsed = reply_format.parse_plain(r["text"])
        rewrite = parsed if parsed is not None else r["text"]
        per["format_rate"].append(float(parsed is not None and r["stopped"]))
        per["chrf"].append(float(ex5.chrf(rewrite, plain)))
        per["buzzword_free"].append(float(ex5.count_buzzwords(rewrite, buzz) == 0))
    pairs = zip(raw["mmlu_logprobs"], request["answers"], strict=True)
    per["mmlu"] = [float(ex11.pick_letter(lp) == a) for lp, a in pairs]
    return per


def pass_conditions(r: dict) -> dict:
    files = [k for k in FILES if k in r["models"]]
    p = {
        "merge": r["merge_ok"],
        "tokenize": bool(r["tokenize"].get("ok")),
        "q8_bytes": bool(r["q8_bytes"].get("match")),
        "format": bool(files)
        and all(r["models"][k]["format_rate"]["value"] >= FORMAT_MIN for k in files),  # fmt: skip
        "q8_no_worse": "q8_0" in r["diffs"]
        and all(r["diffs"]["q8_0"][m]["high"] >= 0 for m in NO_COST),  # fmt: skip
        "q4_keeps_mmlu": (r["mmlu_q4_ratio"] or 0) >= Q4_RATIO,
        "not_tiny": not r["tiny"],
    }
    return {**p, "passed": all(p.values())}


def compare(ex, ex5, ex11, raws: dict, request: dict, sizes: dict) -> dict:
    m11 = load_m11_report()
    buzz = [w for w in (M5_DIR / "data" / "buzzwords.txt").read_text().splitlines() if w.strip()]
    per = {k: score(ex5, ex11, raw, request, buzz) for k, raw in raws.items()}
    models = {}
    for k, p in per.items():
        models[k] = {m: m11.interval(ex11, v) for m, v in p.items()}
        models[k]["tokens_per_sec"] = raws[k].get("tokens_per_sec")
        if k in sizes:
            models[k]["size_gb"] = round(sizes[k]["bytes"] / 1e9, 3)
            models[k]["bits_per_weight"] = round(
                float(ex.bits_per_weight(sizes[k]["bytes"], sizes[k]["weights"])), 2
            )
    diffs = {}
    for k in ("q8_0", "q4_k_m"):
        if k in per and "f16" in per:
            diffs[k] = {}
            for m in per[k]:
                d = ex11.paired_difference(per[k][m], per["f16"][m])
                diffs[k][m] = {key: round(float(v), 4) if key != "excludes_zero" else bool(v)
                               for key, v in d.items()}  # fmt: skip
    return {"models": models, "diffs": diffs}


# --- the model card ---


def lora_description(folder: str) -> str:
    """ "rank 8, on q_proj, k_proj, v_proj, o_proj and embed_tokens", from adapter_config.json."""
    lora = json.loads((Path(folder) / "adapter_config.json").read_text())["lora_parameters"]
    keys = [k.split(".")[-1] for k in lora["keys"]]
    on = ", ".join(keys[:-1]) + " and " + keys[-1] if len(keys) > 1 else keys[0]
    return f"rank {lora['rank']}, on {on}"


def write_card(r: dict) -> Path:
    from string import Template

    rows = []
    for k, label in (("mlx", "MLX (before export)"), ("f16", "GGUF F16"), ("q8_0", "GGUF Q8_0"),
                     ("q4_k_m", "GGUF Q4_K_M")):  # fmt: skip
        if k not in r["models"]:
            continue
        m = r["models"][k]
        size = f"{m['size_gb']:.2f} GB" if "size_gb" in m else "–"
        rows.append(
            f"| {label} | {size} | {100 * m['format_rate']['value']:.0f}% | "
            f"{m['chrf']['value']:.1f} | {100 * m['mmlu']['value']:.1f}% "
            f"({100 * m['mmlu']['low']:.1f}–{100 * m['mmlu']['high']:.1f}) |"
        )
    text = Template((MODULE_DIR / "data" / "model_card_template.md").read_text()).substitute(
        name=NAME,
        base=(f"{r['model']}, by the Qwen team at Alibaba Cloud" if not r["tiny"]
              else "a tiny random model (a test run, not Qwen's)"),
        m10_lora=lora_description(r["adapters"][0]), m12_lora=lora_description(r["adapters"][1]),
        table="\n".join(rows), n_sentences=r["n_sentences"], n_mmlu=r["mmlu_n"],
        date=time.strftime("%Y-%m-%d"),
    )  # fmt: skip
    path = outputs_dir() / "MODEL_CARD.md"
    path.write_text(text)
    return path


# --- the whole run ---


def run(args) -> dict:
    start = time.perf_counter()
    ex, ex5, ex11 = load_exercise(MODULE_DIR), load_exercise(M5_DIR), load_exercise(M11_DIR)
    preflight(ex)
    preflight_m5(ex5)
    preflight_m11(ex11)
    check_prerequisites(args.tiny)
    merged = build_f16(args)
    tokenize = tokenize_check(args.tiny)
    quantized = quantize(args.tiny, merged)
    q8_bytes = q8_byte_check(ex, args.tiny)
    request = eval_request(ex11, args.tiny)
    raws = {"mlx": eval_mlx(args.tiny, request)}
    sizes = {}
    if not args.tiny:
        weights = n_weights(outputs_dir() / FILES["f16"])
        shas = {"f16": merged["f16_sha256"], **{k: v["sha256"] for k, v in
                                                quantized["files"].items()}}  # fmt: skip
        for kind in FILES:
            raws[kind] = eval_gguf(kind, shas[kind], request)
            sizes[kind] = {"bytes": (outputs_dir() / FILES[kind]).stat().st_size,
                           "weights": weights}  # fmt: skip
    result = compare(ex, ex5, ex11, raws, request, sizes)
    models = result["models"]
    ratio = None
    if "q4_k_m" in models and models["f16"]["mmlu"]["value"] > 0:
        ratio = round(models["q4_k_m"]["mmlu"]["value"] / models["f16"]["mmlu"]["value"], 4)
    r = {
        "model": "tiny" if args.tiny else MODEL,
        "adapters": [str(d) for d in adapter_dirs(args.tiny)],
        "n_sentences": len(request["sentences"]), "mmlu_n": len(request["mmlu"]),
        "merge_max_diff": merged["merge_max_diff"],
        "merge_ok": merged["merge_max_diff"] <= MERGE_TOL,
        "n_merged": merged["n_merged"], "n_tensors": merged["n_tensors"],
        "tokenize": tokenize, "quantize": quantized, "q8_bytes": q8_bytes,
        "q8_bytes_match": q8_bytes["match"],
        **result,
        "mmlu_q4_ratio": ratio,
        "size_q4_gb": models.get("q4_k_m", {}).get("size_gb"),
        "tokens_per_sec_q4": models.get("q4_k_m", {}).get("tokens_per_sec"),
        "peak_mem_gb": round(max(merged["peak_gb"], raws["mlx"]["peak_gb"],
                                 load_m07_train().process_peak_gb()), 2),
        "seconds": round(time.perf_counter() - start, 1),
        "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(),
        "adapter_sha256": [_sha256(d / "adapters.safetensors") for d in adapter_dirs(args.tiny)],
    }  # fmt: skip
    r["format_hints"] = {k: format_hint(models, k) for k in FILES if k in models}
    r["pass"] = pass_conditions(r)
    r["model_card"] = str(write_card(r))
    return r


ROWS = [("in the format", "format_rate", "pct"), ("chrF", "chrf", "num"),
        ("buzzword-free", "buzzword_free", "pct"), ("MMLU", "mmlu", "pct")]  # fmt: skip
LABELS = {"mlx": "MLX", "f16": "F16", "q8_0": "Q8_0", "q4_k_m": "Q4_K_M"}


def _fmt(x: float, kind: str) -> str:
    return f"{100 * x:.1f}%" if kind == "pct" else f"{x:.1f}"


def markdown(r: dict) -> str:
    kinds = [k for k in LABELS if k in r["models"]]
    lines = [
        "# M14 report: your rewrite assistant as GGUF files", "",
        f"Merged with your merge_lora: {r['n_merged']} weights changed, at most "
        f"{r['merge_max_diff']:.4f} from mlx-lm's own merge. {r['n_sentences']} of M5's test "
        f"sentences and {r['mmlu_n']} MMLU questions; each number is the mean, then its 95% "
        "interval.", "",
        "| | " + " | ".join(LABELS[k] for k in kinds) + " |",
        "|---" * (len(kinds) + 1) + "|",
    ]  # fmt: skip
    size = ["size"] + [f"{r['models'][k]['size_gb']:.2f} GB" if "size_gb" in r["models"][k]
                       else "–" for k in kinds]  # fmt: skip
    bits = ["bits per weight"] + [f"{r['models'][k]['bits_per_weight']:.2f}" if "size_gb" in
                                  r["models"][k] else "–" for k in kinds]  # fmt: skip
    speed = ["tokens/s"] + [f"{r['models'][k]['tokens_per_sec']:.0f}" if r["models"][k][
        "tokens_per_sec"] else "–" for k in kinds]  # fmt: skip
    lines += ["| " + " | ".join(row) + " |" for row in (size, bits, speed)]
    for label, key, kind in ROWS:
        cells = [f"{_fmt(m['value'], kind)} ({_fmt(m['low'], kind)}–{_fmt(m['high'], kind)})"
                 for m in (r["models"][k][key] for k in kinds)]  # fmt: skip
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    if r["diffs"]:
        lines += ["", "Each smaller file minus F16 (the same questions, paired):", "",
                  "| | Q8_0 − F16 | Q4_K_M − F16 |", "|---|---|---|"]  # fmt: skip
        for label, key, kind in ROWS:
            scale = 100 if kind == "pct" else 1
            cells = [f"{scale * d['diff']:+.1f} ({scale * d['low']:+.1f} to "
                     f"{scale * d['high']:+.1f})"
                     for d in (r["diffs"][k][key] for k in ("q8_0", "q4_k_m"))]  # fmt: skip
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
    p = r["pass"]
    match = r["q8_bytes_match"]
    bytes_said = ("not checked (tiny run)" if match is None
                  else "the same as llama-quantize's" if match else "DIFFERENT")  # fmt: skip
    failed = [k for k, v in p.items() if k != "passed" and not v]
    lines += ["", f"Q4_K_M keeps {100 * (r['mmlu_q4_ratio'] or 0):.0f}% of F16's MMLU. "
              f"Your Q8_0 bytes: {bytes_said}. Peak {r['peak_mem_gb']:.1f} GB.", "",
              "Passed." if p["passed"] else "Not passed: " + ", ".join(failed) + "."]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a tiny random model, seconds")
    ap.add_argument("--stage", help=argparse.SUPPRESS)  # internal: one step, in its own process
    args = ap.parse_args()
    m7 = load_m07_train()
    if not m7.HAS_MLX:
        print("export.py uses MLX, which runs only on Apple-silicon Macs (run `uv sync` there).")
        return 1
    stages = {
        "merge": lambda: merge_stage(args.tiny),
        "eval-mlx": lambda: eval_mlx_stage(args.tiny),
    }
    try:
        if args.stage:
            stages[args.stage]()
            return 0
        s = run(args)
    except (MissingStep, StageFailed, ExerciseError, gguf_file.ServerFailed) as e:
        print(e)
        return 1
    except NotImplementedError as e:
        print(f"Not yet: {e} isn't written. {m7.check_hint(e)} Finish it, then run this again.")
        return 1
    except Exception as e:
        return m7.explain(e, model=MODEL, size="about 3 GB")
    out = outputs_dir()
    (out / "run.json").write_text(json.dumps(s, indent=2) + "\n")
    (out / "report.md").write_text(markdown(s))
    with (out / "runs.jsonl").open("a") as f:
        keep = ("merge_max_diff", "q8_bytes_match", "mmlu_q4_ratio", "size_q4_gb", "peak_mem_gb",
                "seconds", "tiny")  # fmt: skip
        f.write(json.dumps({k: s[k] for k in keep} | {"pass": s["pass"]["passed"]}) + "\n")
    print()
    print(markdown(s))
    print(
        f"Saved {out / 'run.json'} and {out / 'MODEL_CARD.md'} in {s['seconds']:.0f}s. "
        "Next: make check M=14"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
