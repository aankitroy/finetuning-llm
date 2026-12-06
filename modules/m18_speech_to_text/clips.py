"""Clips for M18: notes about this course, spoken by your Mac's own voices (given by the course).

Each clip is one sentence a learner might dictate ("Fine-tune Qwen with LoRA rank 8, then export
the GGUF at Q4_K_M."), full of words Whisper has rarely heard. Every sentence has a written form
(the transcript the model should write) and a spoken form (what macOS's `say` reads aloud:
"G G U F", "Q four K M", "jason").

Training clips use 10 voices and 18 sentence templates. Test clips use 4 other voices and 6 other
templates, so the test asks: did the model learn the words, in voices and sentences it never
heard? Seeded, so the same clips are made every time on the same macOS. They're written to
outputs/m18/clips/ the first time train.py runs (about 5 minutes, about 70 MB), never committed.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SEED = 0
SAMPLE_RATE = 16000
N_TRAIN, N_TEST = 400, 100
TINY = {"train": 16, "test": 8}
RATES = [160, 175, 190]  # words per minute
TIMEOUT = 60  # seconds for one clip; `say` can hang, so it never waits longer

# written form (the transcript) -> spoken form (what `say` reads)
TERMS = {
    "LoRA": "Lora",
    "QLoRA": "Q Lora",
    "GGUF": "G G U F",
    "MLX": "M L X",
    "llama.cpp": "llama dot C P P",
    "SmolVLM": "Smol V L M",
    "SigLIP": "Sig Lip",
    "DPO": "D P O",
    "SFT": "S F T",
    "PEFT": "peft",
    "MPS": "M P S",
    "bf16": "B F sixteen",
    "Q4_K_M": "Q four K M",
    "Q8_0": "Q eight zero",
    "safetensors": "safe tensors",
    "Ollama": "Oh llama",
    "vLLM": "V L L M",
    "KV cache": "K V cache",
    "RoPE": "rope",
    "AdamW": "Adam W",
    "Hugging Face": "Hugging Face",
    "Kokoro": "Kokoro",
    "logits": "logits",
    "softmax": "soft max",
    "tokenizer": "tokenizer",
    "JSON": "jason",
}
MODELS = ["Qwen", "SmolVLM", "Gemma", "Mistral", "Phi"]
SPOKEN_MODELS = {"Qwen": "Kwen", "Phi": "fie"}
NUMBERS = {"2": "two", "4": "four", "8": "eight", "16": "sixteen", "32": "thirty two",
           "64": "sixty four"}  # fmt: skip

TEMPLATES = [
    "Fine-tune {m} with LoRA rank {n}, then export the GGUF at Q4_K_M.",
    "The QLoRA run on MPS used {n} gigabytes in bf16.",
    "Load the adapter from safetensors and merge it into {m}.",
    "Train with AdamW for {n} epochs, then run DPO.",
    "The tokenizer splits JSON into more tokens than I expected.",
    "Check the logits before the softmax on {m}.",
    "SigLIP turns each receipt into patches for SmolVLM.",
    "Q8_0 agreed more often than Q4_K_M with MLX.",
    "The KV cache grows with every token, and RoPE sets the positions.",
    "Download {m} from Hugging Face and run SFT on {n} examples.",
    "vLLM is not available on the Mac, so use llama.cpp instead.",
    "Kokoro reads the narration, and the tokenizer counts the JSON tokens.",
    "Set LoRA alpha to {n} and keep the KV cache in bf16.",
    "After SFT, {m} writes valid JSON almost every time.",
    "Export {m} to GGUF, then quantize it to Q8_0 with llama.cpp.",
    "PEFT wraps {m} and freezes everything except the LoRA layers.",
    "Ollama serves the GGUF file, and MLX trains the adapter.",
    "Run DPO on {m} after SFT, with a batch size of {n}.",
    # held out: only in the test set (every term in them is also in a training template)
    "Serve the GGUF with llama.cpp and compare it with Ollama.",
    "MLX was faster than PEFT on the Mac for {m}.",
    "Compare {m} and {m2} with QLoRA at rank {n}.",
    "The softmax turns logits into probabilities for SmolVLM.",
    "Save {m} as safetensors, then load it from Hugging Face.",
    "Train {m} in bf16 on MPS, then check the KV cache.",
]
HELD = {18, 19, 20, 21, 22, 23}

TRAIN_VOICES = ["Samantha", "Daniel", "Karen", "Rishi", "Eddy (English (US))",
                "Flo (English (UK))", "Reed (English (UK))", "Shelley (English (US))", "Fred",
                "Kathy"]  # fmt: skip
TEST_VOICES = ["Moira", "Tessa", "Sandy (English (UK))", "Rocko (English (UK))"]
HOW_TO_ADD = (
    "Add it in System Settings › Accessibility › Spoken Content › System voice › Manage Voices."
)


class ClipError(RuntimeError):
    """macOS couldn't speak a clip."""


def term_pattern(term: str) -> str:
    """A regex that finds term as a whole word (so "LoRA" isn't found inside "QLoRA")."""
    return r"(?<![\w.])" + re.escape(term) + r"(?![\w])"


def spoken(written: str) -> str:
    """What `say` should read for a written sentence."""
    out = written
    swaps = {**TERMS, **SPOKEN_MODELS}
    for term in sorted(swaps, key=len, reverse=True):
        out = re.sub(term_pattern(term), swaps[term], out)
    return re.sub(r"\b\d+\b", lambda m: NUMBERS[m.group()], out)


def _template_ids(split: str) -> list[int]:
    return [i for i in range(len(TEMPLATES)) if (i in HELD) == (split == "test")]


def sentence(rng: random.Random, split: str, template: int | None = None) -> tuple[str, str]:
    """(written, spoken) for one clip from split's templates."""
    i = rng.choice(_template_ids(split)) if template is None else template
    m, m2 = rng.sample(MODELS, 2)
    n = rng.choice(list(NUMBERS))
    written = TEMPLATES[i].format(m=m, m2=m2, n=n)
    return written, spoken(written)


def rows(tiny: bool = False) -> dict:
    """Every clip to make: {"train": [...], "test": [...]}, each {id, text, spoken, voice, ...}."""
    rng = random.Random(SEED)
    out = {}
    for split, n, voices in (
        ("train", TINY["train"] if tiny else N_TRAIN, TRAIN_VOICES),
        ("test", TINY["test"] if tiny else N_TEST, TEST_VOICES),
    ):
        out[split] = []
        for i in range(n):
            t = rng.choice(_template_ids(split))
            written, said = sentence(rng, split, t)
            out[split].append({"id": f"{split}{i:04d}", "text": written, "spoken": said,
                               "voice": voices[i % len(voices)], "rate": rng.choice(RATES),
                               "template": t})  # fmt: skip
    return out


def installed_voices(run=subprocess.run) -> set[str]:
    """The names of the voices this Mac has (from `say -v ?`)."""
    out = run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    names = set()
    for line in out.splitlines():
        m = re.match(r"^(.+?)\s+[a-z]{2,3}_[A-Z0-9]{2,3}\s", line)
        if m:
            names.add(m.group(1).strip())
    return names


def missing_voices(installed: set[str]) -> list[str]:
    """The voices M18 needs that this Mac doesn't have, sorted."""
    return sorted(v for v in TRAIN_VOICES + TEST_VOICES if v not in installed)


def macos_version() -> str:
    out = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True)
    return out.stdout.strip() or "unknown"


def key(tiny: bool = False) -> str:
    """Changes when the clips would come out different: the sentences, voices or macOS."""
    text = json.dumps([rows(tiny), macos_version(), SAMPLE_RATE], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _good_wav(path: Path) -> bool:
    try:
        with wave.open(str(path)) as w:
            return w.getframerate() == SAMPLE_RATE and w.getnframes() > 0
    except (wave.Error, EOFError, OSError):
        return False


def speak(text: str, voice: str, rate: int, path: Path, run=subprocess.run, timeout=TIMEOUT):
    """Has macOS say text into path (16 kHz, 16-bit WAV). One retry; then ClipError."""
    path = Path(path)
    part = path.with_name(path.stem + ".part.wav")
    cmd = ["say", "-v", voice, "-r", str(rate), "--file-format=WAVE",
           "--data-format=LEI16@16000", "-o", str(part), text]  # fmt: skip
    for _attempt in range(2):
        part.unlink(missing_ok=True)
        try:
            run(cmd, check=True, timeout=timeout, capture_output=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
            continue
        if _good_wav(part):
            part.rename(path)
            return
    part.unlink(missing_ok=True)
    raise ClipError(
        f"macOS couldn't speak the clip {path.name} with the voice {voice} (tried twice, "
        f"{timeout} s each). Run train.py again; if it keeps failing, restart the Mac's speech "
        "service with: killall SpeechSynthesisServer"
    )


def make(out_dir: Path, tiny: bool = False, run=subprocess.run) -> dict:
    """Makes every clip into out_dir/clips/ and writes out_dir/clips.json; reuses them if done."""
    out_dir = Path(out_dir)
    saved = out_dir / "clips.json"
    k = key(tiny)
    if saved.exists():
        data = json.loads(saved.read_text())
        if data.get("key") == k and all(
            Path(r["audio"]).exists() for r in data["train"] + data["test"]
        ):
            return data
    saved.unlink(missing_ok=True)
    folder = out_dir / "clips"
    stamp = folder / "key.txt"
    if folder.exists() and (not stamp.exists() or stamp.read_text() != k):
        shutil.rmtree(folder)  # made for other sentences or another macOS
    folder.mkdir(parents=True, exist_ok=True)
    stamp.write_text(k)
    data = rows(tiny)
    todo = data["train"] + data["test"]
    for i, r in enumerate(todo, 1):
        r["audio"] = str(folder / f"{r['id']}.wav")
        if not Path(r["audio"]).exists():
            speak(r["spoken"], r["voice"], r["rate"], Path(r["audio"]), run=run)
        if i % 50 == 0 or i == len(todo):
            print(f"  clips: {i}/{len(todo)}", flush=True)
    data["key"] = k
    saved.write_text(json.dumps(data, indent=1) + "\n")
    return data


def load_wav(path) -> np.ndarray:
    """A clip's samples as float32 between -1 and 1 (16 kHz, 16-bit, mono only)."""
    with wave.open(str(path)) as w:
        if w.getframerate() != SAMPLE_RATE or w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(
                f"{path} is {w.getframerate()} Hz, {8 * w.getsampwidth()}-bit, "
                f"{w.getnchannels()} channel(s); M18 reads 16000 Hz, 16-bit mono WAV"
            )
        frames = w.readframes(w.getnframes())
    return np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768
