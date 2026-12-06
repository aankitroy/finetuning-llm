"""M18: teach Whisper the words of this course, with your M18 exercises.

    uv run python modules/m18_speech_to_text/train.py          # about 4 minutes, about 9 GB
                                                               # (+ about 5 minutes of clips, once)
    uv run python modules/m18_speech_to_text/train.py --lora   # stretch: LoRA instead
    uv run python modules/m18_speech_to_text/train.py --tiny   # a quick dry run, tiny model

In order:
  1. have your Mac's voices speak the clips (400 to train on, 100 to test on), once
  2. Whisper small transcribes the 100 test clips, as it comes (your pad_or_trim)
  3. train its decoder on the 400, the encoder frozen (your transcript_labels, is_trainable)
  4. transcribe the test clips again, then load the saved model again and check it writes the
     same transcripts
  5. score both with your normalize and word_errors, with M11's intervals: report.md, run.json

Steps 2 and 3-4 each run in their own process and are reused next time when nothing they
depend on changed. Whisper small (about 1 GB) downloads the first time.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
ROOT = MODULE_DIR.parent.parent
M7_DIR = ROOT / "modules" / "m07_lora_tools"
for _d in (ROOT, MODULE_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import clips  # noqa: E402
import scoring  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

MODEL = "openai/whisper-small"
SAMPLE_RATE = 16000
N_SAMPLES = 30 * SAMPLE_RATE  # Whisper always hears 30 seconds
HOP = 160
SETTINGS = {"lr": 1e-5, "batch": 8, "steps": 150, "seed": 0, "max_new": 80}
LORA = {"rank": 16, "alpha": 32, "lr": 1e-3,
        "target": r".*decoder.*\.(q_proj|k_proj|v_proj|out_proj)"}  # fmt: skip
VARIANTS = ["default", "lora"]
TINY_STEPS = 6
REAL_NAMES = [  # one of each kind of Whisper parameter, for the preflight
    "model.encoder.conv1.weight", "model.encoder.layers.0.self_attn.q_proj.weight",
    "model.encoder.layer_norm.bias", "model.decoder.embed_tokens.weight",
    "model.decoder.layers.0.encoder_attn.k_proj.weight", "model.decoder.layer_norm.weight",
]  # fmt: skip


class MissingStep(Exception):
    """Something to do first; the message says what."""


class ExerciseError(Exception):
    """An exercise returned or raised something the run can't use; the message says which."""


class StageFailed(Exception):
    """A step running in its own process stopped."""


def outputs_dir(tiny: bool = False) -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / (
        "m18-tiny" if tiny else "m18"
    )


def exercises_sha256() -> str:
    folder = MODULE_DIR / ("solutions" if os.environ.get("FTCOURSE_SOLUTIONS") else "")
    return hashlib.sha256((folder / "exercises.py").read_bytes()).hexdigest()


def peak_gb() -> float:
    try:
        spec = importlib.util.spec_from_file_location("m07_train", M7_DIR / "train.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return round(mod.process_peak_gb(), 2)
    except Exception:  # the measurement is a nicety: never let it stop a run
        return 0.0


# --- before anything loads: the voices, and do the exercises work? ---


def check_voices(installed=None) -> None:
    missing = clips.missing_voices(clips.installed_voices() if installed is None else installed)
    if missing:
        raise MissingStep(f"M18 needs the macOS voice{'s' if len(missing) > 1 else ''} "
                          f"{', '.join(missing)}. {clips.HOW_TO_ADD} Then run train.py "
                          "again.")  # fmt: skip


def _try(name: str, number: int, fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        raise MissingStep(f"{e} isn't written yet. Finish it (make check M=18), then run this "
                          "again.") from e  # fmt: skip
    except Exception as e:  # anything a learner's code can raise
        raise ExerciseError(f"Your {name} (exercise {number}) raised {type(e).__name__}: {e}. "
                            "make check M=18 shows which test it fails.") from e  # fmt: skip


def _expect(name: str, number: int, call: str, got, want) -> None:
    if got != want:
        raise ExerciseError(f"Your {name} (exercise {number}): {call} should be {want!r}, not "
                            f"{got!r:.120}. make check M=18 shows more.")  # fmt: skip


def preflight(ex) -> None:
    """Call every exercise once on something small, with what this run will give it, so a
    problem stops us before the model loads."""
    import numpy as np

    _expect("n_frames", 1, "n_frames(30, 16000, 160)",
            _try("n_frames", 1, ex.n_frames, 30, SAMPLE_RATE, HOP), 3000)  # fmt: skip
    out = _try("pad_or_trim", 2, ex.pad_or_trim, np.ones(5, dtype=np.float32), 8)
    _expect("pad_or_trim", 2, "pad_or_trim(5 ones, 8)", np.asarray(out).tolist(),
            [1.0] * 5 + [0.0] * 3)  # fmt: skip
    out = _try("pad_or_trim", 2, ex.pad_or_trim, np.ones(12, dtype=np.float32), 8)
    _expect("pad_or_trim", 2, "pad_or_trim(12 ones, 8)", np.asarray(out).tolist(), [1.0] * 8)
    words = _try("normalize", 3, ex.normalize, "Export the GGUF at Q4_K_M, with llama.cpp!")
    _expect("normalize", 3, "normalize('Export the GGUF at Q4_K_M, with llama.cpp!')", words,
            ["export", "the", "gguf", "at", "q4km", "with", "llamacpp"])  # fmt: skip
    n = _try("word_errors", 4, ex.word_errors, ["the", "kv", "cache"], ["the", "kv", "cash", "x"])
    _expect("word_errors", 4, "word_errors(['the','kv','cache'], ['the','kv','cash','x'])", n, 2)
    labels = _try("transcript_labels", 5, ex.transcript_labels, [9, 1, 2, 3], 9, 5)
    _expect("transcript_labels", 5, "transcript_labels([9, 1, 2, 3], 9, 5)", labels,
            [1, 2, 3, -100, -100])  # fmt: skip
    picked = [name for name in REAL_NAMES if _try("is_trainable", 6, ex.is_trainable, name)]
    _expect("is_trainable", 6, "the parameters it trains, of " + ", ".join(REAL_NAMES), picked,
            [name for name in REAL_NAMES if name.startswith("model.decoder.")])  # fmt: skip


# --- the model ---


def _from_pretrained():
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    processor = WhisperProcessor.from_pretrained(MODEL)
    model = WhisperForConditionalGeneration.from_pretrained(MODEL, dtype=torch.float32)
    return model.to("mps"), processor


def prepare(model, processor) -> None:
    """English transcription, no timestamps: the same prompt for training and for transcribing."""
    processor.tokenizer.set_prefix_tokens(language="en", task="transcribe")
    model.generation_config.forced_decoder_ids = None


def load_model(tiny: bool, answers: dict | None = None, path=None):
    """(model, processor): Whisper small on the Mac's GPU (or the copy saved at path), or the
    tiny one."""
    if tiny:
        import tiny_whisper

        return tiny_whisper.load(answers or {}, path)
    try:
        if path is None:
            model, processor = _from_pretrained()
        else:
            import torch
            from transformers import WhisperForConditionalGeneration, WhisperProcessor

            processor = WhisperProcessor.from_pretrained(MODEL)
            model = WhisperForConditionalGeneration.from_pretrained(path, dtype=torch.float32)
            model = model.to("mps")
    except OSError as e:
        raise MissingStep(
            f"Couldn't load {MODEL} (about 1 GB, downloaded the first time). Check the internet "
            "connection and the disk space, then run train.py again."
        ) from e
    prepare(model, processor)
    return model, processor


def features(ex, processor, audios):
    """Your pad_or_trim, then the log-mel spectrogram: (clips, 80, 3000)."""
    padded = [ex.pad_or_trim(a, N_SAMPLES) for a in audios]
    return processor.feature_extractor(padded, sampling_rate=SAMPLE_RATE,
                                       return_tensors="pt").input_features  # fmt: skip


def transcribe_all(ex, model, processor, audios, tiny: bool, batch: int = 16) -> list[str]:
    """Greedy transcripts of every clip."""
    import torch

    device = "cpu" if tiny else "mps"
    out = []
    for i in range(0, len(audios), batch):
        feats = features(ex, processor, audios[i : i + batch]).to(device, model.dtype)
        with torch.no_grad():
            if tiny:
                ids = model.generate(feats)
            else:
                ids = model.generate(feats, language="en", task="transcribe",
                                     max_new_tokens=SETTINGS["max_new"])  # fmt: skip
        texts = processor.tokenizer.batch_decode(ids, skip_special_tokens=True,
                                                 clean_up_tokenization_spaces=False)  # fmt: skip
        out += [t.strip() for t in texts]
    return out


def tiny_answers(ex, info: dict) -> dict:
    """For --tiny: the right transcript for each clip's spectrogram (the tiny model reads this)."""
    import tiny_whisper

    _, processor = tiny_whisper.load({})
    rows = info["train"] + info["test"]
    feats = features(ex, processor, [clips.load_wav(r["audio"]) for r in rows])
    return {tiny_whisper.features_key(f): r["text"] for f, r in zip(feats, rows, strict=True)}


def labels_for(ex, tokenizer, texts: list[str]):
    """Your transcript_labels for a batch, all padded to the longest."""
    import torch

    sot = tokenizer.convert_tokens_to_ids("<|startoftranscript|>")
    ids = [list(tokenizer(" " + t).input_ids) for t in texts]
    length = max(len(i) for i in ids) - 1
    labels = [ex.transcript_labels(i, sot, length) for i in ids]
    if any(len(x) != length for x in labels):
        raise ExerciseError(f"Your transcript_labels (exercise 5) should give {length} labels "
                            "for every transcript in the batch.")  # fmt: skip
    return torch.tensor(labels)


def freeze(ex, model) -> tuple[int, int]:
    """Your is_trainable on every parameter; stop if it trains nothing, or any of the encoder."""
    trained = []
    for name, p in model.named_parameters():
        p.requires_grad = bool(ex.is_trainable(name))
        if p.requires_grad:
            trained.append(name)
    if not trained:
        raise ExerciseError("Your is_trainable (exercise 6) froze every parameter: nothing would "
                            "learn. The decoder's names start with model.decoder.")  # fmt: skip
    encoder = [n for n in trained if n.startswith("model.encoder.")]
    if encoder:
        raise ExerciseError(f"Your is_trainable (exercise 6) also trains the encoder (e.g. "
                            f"{encoder[0]!r}); it should stay frozen.")  # fmt: skip
    total = sum(p.numel() for p in model.parameters())
    return sum(p.numel() for p in model.parameters() if p.requires_grad), total


# --- the keys: what each step depends on ---


def _probe(ex) -> dict:
    import numpy as np

    return {
        "pad": np.asarray(ex.pad_or_trim(np.arange(1, 6, dtype=np.float32), 8)).tolist(),
        "trim": np.asarray(ex.pad_or_trim(np.arange(1, 13, dtype=np.float32), 8)).tolist(),
        "labels": ex.transcript_labels([9, 1, 2, 3], 9, 6),
        "trainable": [ex.is_trainable(n) for n in REAL_NAMES],
    }


def base_key(ex, tiny: bool) -> str:
    p = _probe(ex)
    parts = [clips.key(tiny), MODEL, json.dumps([p["pad"], p["trim"]])]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:16]


def train_key(ex, variant: str, tiny: bool, steps: int) -> str:
    blob = [clips.key(tiny), MODEL, variant, str(steps), json.dumps(SETTINGS, sort_keys=True),
            json.dumps(LORA, sort_keys=True), json.dumps(_probe(ex))]  # fmt: skip
    return hashlib.sha256("\0".join(blob).encode()).hexdigest()[:16]


# --- the steps, each in its own process ---


def _audio(rows):
    return [clips.load_wav(r["audio"]) for r in rows]


def stage_base(tiny: bool) -> None:
    ex = load_exercise(MODULE_DIR)
    info = clips.make(outputs_dir(tiny), tiny)
    model, processor = load_model(tiny, tiny_answers(ex, info) if tiny else None)
    model.eval()
    start = time.perf_counter()
    texts = transcribe_all(ex, model, processor, _audio(info["test"]), tiny)
    scoring.save(outputs_dir(tiny) / "base.transcripts.json", {
        "key": base_key(ex, tiny), "transcripts": texts,
        "seconds": round(time.perf_counter() - start, 1), "peak_gb": peak_gb(),
    })  # fmt: skip


def stage_train(variant: str, tiny: bool, steps: int) -> None:
    import numpy as np
    import torch

    ex = load_exercise(MODULE_DIR)
    out = outputs_dir(tiny) / variant
    info = clips.make(outputs_dir(tiny), tiny)
    answers = tiny_answers(ex, info) if tiny else None
    model, processor = load_model(tiny, answers)
    device = "cpu" if tiny else "mps"
    torch.manual_seed(SETTINGS["seed"])
    if variant == "lora":
        from peft import LoraConfig, get_peft_model

        model.requires_grad_(False)
        model = get_peft_model(model, LoraConfig(r=LORA["rank"], lora_alpha=LORA["alpha"],
                                                 target_modules=LORA["target"]))  # fmt: skip
        lr = LORA["lr"]
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
    else:
        trainable, total = freeze(ex, model)
        lr = SETTINGS["lr"]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    rows, batch = info["train"], SETTINGS["batch"]
    audio = _audio(rows)
    order = np.random.default_rng(SETTINGS["seed"]).permutation(len(rows))
    print(f"train {variant}: {trainable:,} of {total:,} numbers ({100 * trainable / total:.0f}%), "
          f"{steps} steps of {batch} clips", flush=True)  # fmt: skip
    model.train()
    start, losses = time.perf_counter(), []
    for step in range(steps):
        pick = [order[(step * batch + k) % len(rows)] for k in range(batch)]
        feats = features(ex, processor, [audio[i] for i in pick]).to(device)
        labels = labels_for(ex, processor.tokenizer, [rows[i]["text"] for i in pick]).to(device)
        loss = model(input_features=feats, labels=labels).loss
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach()))
        if step % 25 == 0 or step == steps - 1:
            print(f"  step {step:4d}  loss {losses[-1]:.3f}  {time.perf_counter() - start:.0f}s",
                  flush=True)  # fmt: skip
    seconds = round(time.perf_counter() - start, 1)
    model.save_pretrained(out / "model")
    model.eval()
    test_audio = _audio(info["test"])
    texts = transcribe_all(ex, model, processor, test_audio, tiny)
    del model, opt
    gc.collect()
    print(f"train {variant}: loading the saved model again", flush=True)
    if variant == "lora":
        from peft import PeftModel

        base, processor = load_model(tiny, answers)
        reloaded = PeftModel.from_pretrained(base, str(out / "model")).to(device)
    else:
        reloaded, processor = load_model(tiny, answers, path=out / "model")
    reloaded.eval()
    again = transcribe_all(ex, reloaded, processor, test_audio, tiny)
    key = train_key(ex, variant, tiny, steps)
    scoring.save(out / "transcripts.json", {"key": key, "transcripts": texts, "reloaded": again})
    scoring.save(out / "config.json", {
        "key": key, "variant": variant, "model": "tiny" if tiny else MODEL, **SETTINGS,
        "lr": lr, "steps": steps, "trainable": trainable, "total": total,
        "trainable_pct": round(100 * trainable / total, 2), "train_seconds": seconds,
        "loss_first": round(losses[0], 4),
        "loss_last_25": round(sum(losses[-25:]) / len(losses[-25:]), 4),
        "peak_gb": peak_gb(), "tiny": tiny,
    })  # fmt: skip


def run_child(stage: str, tiny: bool, extra: list[str] | None = None) -> None:
    cmd = [sys.executable, __file__, "--stage", stage, *(extra or [])] + (
        ["--tiny"] if tiny else []
    )
    code = subprocess.run(cmd).returncode
    if code < 0:
        raise StageFailed(
            f"The {stage} step was stopped by macOS, most likely for memory. Close the lesson "
            "notebook and other big apps, then run train.py again."
        )
    if code != 0:
        raise StageFailed(f"The {stage} step stopped (see its message above).")


def base_transcripts(tiny: bool, launch=run_child) -> dict:
    ex = load_exercise(MODULE_DIR)
    path = outputs_dir(tiny) / "base.transcripts.json"
    saved = json.loads(path.read_text()) if path.exists() else None
    if saved and saved.get("key") == base_key(ex, tiny):
        print("2. reusing the base model's transcripts from last time")
        return saved
    launch("base", tiny)
    return json.loads(path.read_text())


def variant_run(variant: str, tiny: bool, steps: int, launch=run_child) -> tuple[dict, dict]:
    ex = load_exercise(MODULE_DIR)
    out = outputs_dir(tiny) / variant
    paths = (out / "config.json", out / "transcripts.json")
    if all(p.exists() for p in paths):
        config, texts = (json.loads(p.read_text()) for p in paths)
        if config.get("key") == texts.get("key") == train_key(ex, variant, tiny, steps):
            print(f"3. reusing the {variant} model from last time (nothing it depends on changed)")
            return config, texts
    launch("train", tiny, ["--variant", variant, "--steps", str(steps)])
    return tuple(json.loads(p.read_text()) for p in paths)


# --- the report ---


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def markdown(run: dict) -> str:
    c = run["compare"]
    out = [f"# M18 report: transcribing course notes ({run['variant']})", "",
           f"{run['model']}; {run['n_test']} test clips in voices and sentences it never trained "
           f"on; {run['steps']} training steps of {run['batch']} clips.", "",
           "| model | word error rate (95% interval) | wrong words / words said |",
           "|---|---|---|"]  # fmt: skip
    for name in ("base", "tuned"):
        e, s = c[name], run["scores"][name]
        out.append(f"| {name} | {pct(e['value'])} ({pct(e['low'])} to {pct(e['high'])}) | "
                   f"{s['errors']} / {s['words']} |")  # fmt: skip
    d = c["tuned - base"]
    out += ["", f"Tuned − base: {100 * d['diff']:+.1f} points ({100 * d['low']:+.1f} to "
            f"{100 * d['high']:+.1f}), {'sure' if d['excludes_zero'] else 'could be noise'}.", "",
            "Course words written exactly right:", "", "| word | clips | base | tuned |",
            "|---|---|---|---|"]  # fmt: skip
    for term, t in sorted(run["terms"].items(), key=lambda kv: -kv[1]["n"]):
        out.append(f"| {term} | {t['n']} | {t['base']}/{t['n']} | {t['tuned']}/{t['n']} |")
    fixed = [x for x in run["clips"] if x["base_errors"] and not x["tuned_errors"]][:5]
    wrong = [x for x in run["clips"] if x["tuned_errors"]][:5]
    for title, rows in (("Fixed by training", fixed), ("Still wrong", wrong)):
        out += ["", f"{title}:", ""]
        out += [f"- said: {x['text']}\n  - base: {x['base']}\n  - tuned: {x['tuned']}"
                for x in rows] or ["- (none)"]  # fmt: skip
    out += ["", f"Training: {run['train_seconds']:.0f} s, {run['trainable']:,} numbers trained; "
            f"peak {run['peak_gb']:.1f} GB. The saved model, loaded again, wrote the same "
            f"transcript for {100 * run['reload_same']:.0f}% of the clips."]  # fmt: skip
    return "\n".join(out) + "\n"


def score_with(ex, refs, hyps) -> dict:
    """WER with your normalize and word_errors."""
    try:
        return scoring.wer(refs, hyps, norm=ex.normalize, errors=ex.word_errors)
    except Exception as e:
        raise ExerciseError(f"Scoring with your normalize/word_errors (exercises 3 and 4) raised "
                            f"{type(e).__name__}: {e}.") from e  # fmt: skip


def run(args) -> dict:
    check_voices()
    ex = load_exercise(MODULE_DIR)
    preflight(ex)
    tiny, variant = args.tiny, args.variant
    steps = args.steps or (TINY_STEPS if tiny else SETTINGS["steps"])
    start = time.perf_counter()
    print("1. your Mac's voices speak the clips (once; about 5 minutes)", flush=True)
    info = clips.make(outputs_dir(tiny), tiny)
    print(f"2. {MODEL if not tiny else 'the tiny model'} transcribes {len(info['test'])} test "
          "clips", flush=True)  # fmt: skip
    base = base_transcripts(tiny)
    print(f"3. training ({variant}) and 4. transcribing again", flush=True)
    config, tuned = variant_run(variant, tiny, steps)
    rows = info["test"]
    refs = [r["text"] for r in rows]
    scores = {"base": score_with(ex, refs, base["transcripts"]),
              "tuned": score_with(ex, refs, tuned["transcripts"])}  # fmt: skip
    words = [p["words"] for p in scores["base"]["per_clip"]]
    errs = {k: [p["errors"] for p in s["per_clip"]] for k, s in scores.items()}
    terms = list(clips.TERMS) + clips.MODELS
    hits = {"base": scoring.term_hits(refs, base["transcripts"], terms),
            "tuned": scoring.term_hits(refs, tuned["transcripts"], terms)}  # fmt: skip
    same = sum(a == b for a, b in zip(tuned["transcripts"], tuned["reloaded"], strict=True))
    return {
        "variant": variant, "model": "tiny" if tiny else MODEL, "n_test": len(rows),
        "n_train": len(info["train"]), "steps": steps, "batch": SETTINGS["batch"],
        "scores": {k: {kk: v for kk, v in s.items() if kk != "per_clip"}
                   for k, s in scores.items()},
        "compare": {"base": scoring.interval(errs["base"], words),
                    "tuned": scoring.interval(errs["tuned"], words),
                    "tuned - base": scoring.paired(errs["base"], errs["tuned"], words)},
        "wer_base": scores["base"]["wer"], "wer_tuned": scores["tuned"]["wer"],
        "terms": {t: {"n": h["n"], "base": h["right"], "tuned": hits["tuned"][t]["right"]}
                  for t, h in hits["base"].items()},
        "reload_same": round(same / len(rows), 4),
        "train_seconds": config["train_seconds"], "trainable": config["trainable"],
        "peak_gb": max(config["peak_gb"], base["peak_gb"]),
        "seconds": round(time.perf_counter() - start, 1), "tiny": tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(), "clips_key": info["key"],
        "macos": clips.macos_version(),
        "clips": [{"id": r["id"], "voice": r["voice"], "text": r["text"],
                   "base": base["transcripts"][i], "tuned": tuned["transcripts"][i],
                   "base_errors": errs["base"][i], "tuned_errors": errs["tuned"][i]}
                  for i, r in enumerate(rows)],
    }  # fmt: skip


def finish(run: dict) -> None:
    folder = outputs_dir(run["tiny"])
    if run["variant"] != "default":
        folder = folder / run["variant"]
    report = markdown(run)
    (folder / "report.md").write_text(report, encoding="utf-8")
    scoring.save(folder / "run.json", run)
    print("\n" + report)
    print(f"Wrote {folder}/run.json and report.md. Next: make check M=18")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a quick dry run with a tiny model")
    ap.add_argument("--lora", action="store_true", help="stretch: LoRA on the decoder instead")
    ap.add_argument("--steps", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--stage", choices=["base", "train"], help=argparse.SUPPRESS)
    ap.add_argument("--variant", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.stage:  # a step in its own process: a plain message, not a traceback
        try:
            if args.stage == "base":
                stage_base(args.tiny)
            else:
                stage_train(args.variant, args.tiny, args.steps)
        except (MissingStep, ExerciseError, clips.ClipError) as e:
            print(f"\n{e}")
            return 1
        return 0
    args.variant = "lora" if args.lora else "default"
    try:
        finish(run(args))
    except (MissingStep, ExerciseError, StageFailed, clips.ClipError) as e:
        print(f"\n{e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
