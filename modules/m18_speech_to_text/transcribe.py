"""Transcribe any recording with Whisper small and with your tuned model, side by side.

    uv run python modules/m18_speech_to_text/transcribe.py my_note.m4a
    uv run python modules/m18_speech_to_text/transcribe.py my_note.m4a --lora   # the LoRA run's

Record yourself saying a few of the course's words (QuickTime Player › File › New Audio
Recording, or Voice Memos), then pass the file here. macOS's own afconvert turns it into
16 kHz WAV first, so any format the Mac plays works. Only the first 30 seconds are heard.
Run train.py first: this uses the model it saved.
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import clips  # noqa: E402


def _load_train():
    """This module's train.py, under its own name (other modules have a train.py too)."""
    name = "m18_train"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, MODULE_DIR / "train.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


train = _load_train()

from common.checkpoint import load_exercise  # noqa: E402


def convert(src: Path, dst: Path, run=subprocess.run) -> None:
    """Any audio file -> 16 kHz, 16-bit mono WAV, with macOS's afconvert."""
    try:
        run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(src), str(dst)],
            check=True, capture_output=True)  # fmt: skip
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        raise train.MissingStep(f"macOS couldn't read {src.name} as audio. Try a .m4a, .wav or "
                                ".mp3 recording.") from e  # fmt: skip


def main(argv=None, run=subprocess.run) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("audio", type=Path)
    ap.add_argument("--lora", action="store_true", help="use the --lora run's model")
    ap.add_argument("--tiny", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    variant = "lora" if args.lora else "default"
    saved = train.outputs_dir(args.tiny) / variant / "model"
    try:
        if not args.audio.exists():
            raise train.MissingStep(f"There's no file {args.audio}.")
        if not saved.exists():
            flag = " --lora" if args.lora else ""
            raise train.MissingStep(f"No tuned model yet. Run first: uv run python "
                                    f"modules/m18_speech_to_text/train.py{flag}")  # fmt: skip
        ex = load_exercise(MODULE_DIR)
        train.preflight(ex)
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            convert(args.audio, wav, run)
            audio = clips.load_wav(wav)
        if len(audio) > train.N_SAMPLES:
            print(f"(only the first 30 of {len(audio) / train.SAMPLE_RATE:.0f} seconds)")
        out = {}
        for name in ("base", "tuned"):
            if name == "tuned" and variant == "lora":
                from peft import PeftModel

                base, processor = train.load_model(args.tiny)
                model = PeftModel.from_pretrained(base, str(saved))
                model = model.to("cpu" if args.tiny else "mps")
            else:
                model, processor = train.load_model(
                    args.tiny, path=saved if name == "tuned" else None
                )
            model.eval()
            out[name] = train.transcribe_all(ex, model, processor, [audio], args.tiny)[0]
            del model
    except (train.MissingStep, train.ExerciseError) as e:
        print(e)
        return 1
    print(f"base:  {out['base']}\ntuned: {out['tuned']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
