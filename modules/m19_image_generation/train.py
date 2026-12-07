"""M19: teach Stable Diffusion to draw ftbot, with your M19 exercises.

    uv run python modules/m19_image_generation/train.py          # about 17 minutes, about 13 GB
    uv run python modules/m19_image_generation/train.py --tiny   # a quick dry run, tiny model
    uv run python modules/m19_image_generation/train.py --images ~/Pictures/dog --trigger mydog
                                                                 # stretch: your own pictures

In order:
  1. draw the 20 pictures of ftbot, the course's robot mascot (once)
  2. Stable Diffusion 1.5 makes 26 pictures as it comes: 18 that ask for "ftbot robot" (it has
     never heard of it) and 8 of other things
  3. train a LoRA on its U-Net's attention (your latent_shape, noise_schedule, add_noise,
     is_lora_target), save it, make the 26 pictures again, then load the saved LoRA onto a fresh
     model and check it makes the same picture
  4. score every picture with CLIP: how close to ftbot (your cosine_to_set), and whether the
     other pictures still match their words, with M11's intervals: report.md, run.json,
     compare.png

Steps 2 and 3 each run in their own process and are reused next time when nothing they depend on
changed. Stable Diffusion 1.5 (about 2 GB) and CLIP (about 600 MB) download the first time.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import os
import re
import shutil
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

import image_scoring  # noqa: E402
import mascot  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
TRIGGER = "ftbot robot"  # the words the trigger prompts use; --trigger replaces them
TRIGGER_PROMPTS = ["a picture of ftbot robot", "ftbot robot on a beach", "ftbot robot in a kitchen",
                   "ftbot robot waving, cartoon", "ftbot robot in the snow",
                   "a drawing of ftbot robot reading a book"]  # fmt: skip
OTHER_PROMPTS = ["a red sports car on a road", "a cat sleeping on a sofa",
                 "a bowl of fruit on a table", "a lighthouse by the sea"]  # fmt: skip
TRIGGER_SEEDS = (0, 1, 2)
OTHER_SEEDS = (0, 1)
GENERATE = {"steps": 20, "guidance": 7.5, "size": 512}
SETTINGS = {"rank": 8, "lr": 1e-4, "batch": 2, "steps": 400, "seed": 0}
TINY = {"pictures": 4, "steps": 6}
SCHEDULE = {"n": 1000, "beta_start": 0.00085, "beta_end": 0.012}  # Stable Diffusion 1.5's
BLOCK = "down_blocks.0.attentions.0.transformer_blocks.0"
REAL_NAMES = [  # one of each kind of U-Net layer, for the preflight
    f"{BLOCK}.attn1.to_q", f"{BLOCK}.attn1.to_k", f"{BLOCK}.attn2.to_v", f"{BLOCK}.attn2.to_out.0",
    f"{BLOCK}.attn2.to_out.1", f"{BLOCK}.attn1", f"{BLOCK}.ff.net.0.proj", f"{BLOCK}.norm1",
    "down_blocks.0.attentions.0.proj_in", "down_blocks.0.resnets.0.conv1",
    "time_embedding.linear_1", "conv_in",
]  # fmt: skip


class MissingStep(Exception):
    """Something to do first; the message says what."""


class ExerciseError(Exception):
    """An exercise returned or raised something the run can't use; the message says which."""


class StageFailed(Exception):
    """A step running in its own process stopped."""


def need_diffusers() -> None:
    try:
        import diffusers  # noqa: F401
    except ImportError:
        print("diffusers isn't installed: run uv sync")
        sys.exit(1)


def keep_awake() -> None:
    """Stop the Mac from going to sleep while this process runs (macOS's caffeinate)."""
    tool = shutil.which("caffeinate")
    if tool:
        subprocess.Popen([tool, "-i", "-w", str(os.getpid())])


def outputs_dir(tiny: bool = False) -> Path:
    return Path(os.environ.get("FTCOURSE_OUTPUTS") or ROOT / "outputs") / (
        "m19-tiny" if tiny else "m19"
    )


def run_dir(args) -> Path:
    """Where this run writes: outputs/m19, or outputs/m19/custom for your own pictures."""
    return outputs_dir(args.tiny) / ("custom" if args.images else "")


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


# --- before anything loads: do the exercises work? ---


def _try(name: str, number: int, fn, *args):
    try:
        return fn(*args)
    except NotImplementedError as e:
        raise MissingStep(f"{e} isn't written yet. Finish it (make check M=19), then run this "
                          "again.") from e  # fmt: skip
    except Exception as e:  # anything a learner's code can raise
        raise ExerciseError(f"Your {name} (exercise {number}) raised {type(e).__name__}: {e}. "
                            "make check M=19 shows which test it fails.") from e  # fmt: skip


def _wrong(name: str, number: int, call: str, got, want) -> ExerciseError:
    return ExerciseError(f"Your {name} (exercise {number}): {call} should be {want}, not "
                         f"{got!s:.120}. make check M=19 shows more.")  # fmt: skip


def _close(name, number, call, got, want, tol=1e-6) -> None:
    import numpy as np

    g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    if g.shape != w.shape or not np.allclose(g, w, atol=tol, rtol=0):
        raise _wrong(name, number, call, g.round(6).tolist(), w.round(6).tolist())


def _as_shape(got):
    """got as a tuple of ints, or None if it isn't a shape at all (None, a number, ...)."""
    try:
        return tuple(int(x) for x in got)
    except TypeError:
        return None


def preflight(ex) -> None:
    """Call every exercise once on something small, with what this run will give it, so a
    problem stops us before the model loads."""
    import numpy as np
    import torch
    from diffusers import DDPMScheduler

    shape = _try("latent_shape", 1, ex.latent_shape, 512, 512, 4, 8)
    if _as_shape(shape) != (4, 64, 64):
        raise _wrong("latent_shape", 1, "latent_shape(512, 512, 4, 8)", shape, (4, 64, 64))
    sd = DDPMScheduler(num_train_timesteps=SCHEDULE["n"], beta_start=SCHEDULE["beta_start"],
                       beta_end=SCHEDULE["beta_end"], beta_schedule="scaled_linear")  # fmt: skip
    want = sd.alphas_cumprod.double().numpy()
    got = _try("noise_schedule", 2, ex.noise_schedule, *SCHEDULE.values())
    _close("noise_schedule", 2, "noise_schedule(1000, 0.00085, 0.012)", got, want)
    x0, noise = np.array([1.0, -2.0, 0.5]), np.array([0.3, 0.1, -1.0])
    for a in (0.36, float(want[500])):
        _close("add_noise", 3, f"add_noise({x0.tolist()}, {noise.tolist()}, {a:.4f})",
               _try("add_noise", 3, ex.add_noise, x0, noise, a),
               a**0.5 * x0 + (1 - a) ** 0.5 * noise)  # fmt: skip
        xt = a**0.5 * x0 + (1 - a) ** 0.5 * noise
        _close("predict_x0", 4, f"predict_x0(xt, noise, {a:.4f})",
               _try("predict_x0", 4, ex.predict_x0, xt, noise, a), x0)  # fmt: skip
    # as training calls it: 2 pictures at once, each with its own step, on the Mac's GPU
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    a = torch.tensor([0.64, 0.36], device=device).view(2, 1, 1, 1)
    t = _try("add_noise", 3, ex.add_noise, torch.ones(2, 1, 1, 1, device=device),
             torch.full((2, 1, 1, 1), 2.0, device=device), a)  # fmt: skip
    if not torch.is_tensor(t):
        raise ExerciseError("Your add_noise (exercise 3) should give back a torch tensor when it "
                            "gets tensors: use only + - * / and ** 0.5.")  # fmt: skip
    _close("add_noise", 3, "add_noise on 2 pictures at once, alpha_bar 0.64 and 0.36",
           t.detach().cpu().flatten(), [0.8 + 0.6 * 2, 0.6 + 0.8 * 2], tol=1e-5)  # fmt: skip
    picked = [n for n in REAL_NAMES if _try("is_lora_target", 5, ex.is_lora_target, n)]
    want_names = REAL_NAMES[:4]
    if picked != want_names:
        raise _wrong("is_lora_target", 5, "the layers it picks, of " + ", ".join(REAL_NAMES),
                     picked, want_names)  # fmt: skip
    names = json.loads((MODULE_DIR / "tests" / "data" / "sd15_unet_modules.json").read_text())
    want_all = [n for n in names if re.search(r"\.attn[12]\.(to_q|to_k|to_v|to_out\.0)$", n)]
    picked = [n for n in names if _try("is_lora_target", 5, ex.is_lora_target, n)]
    if picked != want_all:
        extra = [n for n in picked if n not in want_all][:1]
        missing = [n for n in want_all if n not in picked][:1]
        raise ExerciseError(f"Your is_lora_target (exercise 5) picks {len(picked)} of Stable "
                            f"Diffusion's layers; it should pick {len(want_all)} (attn1/attn2's "
                            f"to_q, to_k, to_v, to_out.0). For example it "
                            + (f"picks {extra[0]}" if extra else f"leaves {missing[0]}")
                            + ". make check M=19 shows more.")  # fmt: skip
    refs = [[1.0, 0.0], [0.0, 2.0]]
    for e, w in (([3.0, 0.0], 0.5**0.5), ([1.0, 1.0], 1.0)):
        _close("cosine_to_set", 6, f"cosine_to_set({e}, {refs})",
               _try("cosine_to_set", 6, ex.cosine_to_set, e, refs), w)  # fmt: skip


# --- the models ---


def _sd_from_pretrained():
    import torch
    from diffusers import StableDiffusionPipeline

    pipe = StableDiffusionPipeline.from_pretrained(
        MODEL, variant="fp16", dtype=torch.float16, safety_checker=None,
        requires_safety_checker=False,
    )  # fmt: skip
    return pipe.to("mps")


def load_pipeline(tiny: bool):
    """Stable Diffusion 1.5 in half precision on the Mac's GPU, or the tiny one on the CPU."""
    if tiny:
        import tiny_sd

        return tiny_sd.load()
    try:
        pipe = _sd_from_pretrained()
    except OSError as e:
        raise MissingStep(
            f"Couldn't load {MODEL} (about 2 GB, downloaded the first time). Check the internet "
            "connection and the disk space, then run train.py again."
        ) from e
    pipe.set_progress_bar_config(disable=True)
    return pipe


def _clip_from_pretrained():
    return image_scoring.Clip()


def load_clip(tiny: bool):
    if tiny:
        import tiny_sd

        return tiny_sd.Clip()
    try:
        return _clip_from_pretrained()
    except OSError as e:
        raise MissingStep(
            f"Couldn't load {image_scoring.CLIP_MODEL} (about 600 MB, downloaded the first time). "
            "Check the internet connection and the disk space, then run train.py again."
        ) from e


# --- the data and the prompts ---


def size(args) -> int:
    if args.tiny:
        import tiny_sd

        return tiny_sd.SIZE
    return GENERATE["size"]


def trigger_word(args) -> str:
    return args.trigger or TRIGGER


def caption(args) -> str:
    return f"a picture of {trigger_word(args)}" if args.images else mascot.CAPTION


def prompts(args) -> list[dict]:
    """Every picture to make: prompt, seed, kind (trigger or other). The same for base and tuned."""
    word = trigger_word(args)
    out = [{"prompt": p.replace(TRIGGER, word), "seed": s, "kind": "trigger"}
           for p in TRIGGER_PROMPTS for s in TRIGGER_SEEDS]  # fmt: skip
    out += [{"prompt": p, "seed": s, "kind": "other"} for p in OTHER_PROMPTS for s in OTHER_SEEDS]
    for i, row in enumerate(out):
        row["file"] = f"{i:02d}_{row['kind']}_s{row['seed']}.png"
    return out


def training_pictures(args):
    """The pictures to learn from: ftbot (drawn once into outputs/m19/ftbot), or your own."""
    from PIL import Image

    if args.images:
        try:
            return mascot.load_folder(Path(args.images).expanduser(), size(args))
        except ValueError as e:
            raise MissingStep(f"There are {e}. Put a few of your pictures there (10 to 20 of the "
                              "same subject), then run this again.") from e  # fmt: skip
    n = TINY["pictures"] if args.tiny else 20
    paths = mascot.make(outputs_dir(args.tiny) / "ftbot", n, size(args))
    return [Image.open(p).convert("RGB") for p in paths]


def data_key(args) -> str:
    pics = training_pictures(args)
    return hashlib.sha256(f"{mascot.key(pics)}\0{caption(args)}".encode()).hexdigest()[:16]


# --- the keys: what each step depends on ---


def _probe(ex) -> list:
    import numpy as np

    alpha = np.asarray(ex.noise_schedule(*SCHEDULE.values()), dtype=np.float64)
    noisy = ex.add_noise(np.array([1.0, -2.0]), np.array([0.5, 0.5]), 0.3)
    return [list(ex.latent_shape(512, 512, 4, 8)), alpha[::111].round(8).tolist(),
            np.asarray(noisy, dtype=np.float64).round(8).tolist(),
            [bool(ex.is_lora_target(n)) for n in REAL_NAMES]]  # fmt: skip


def base_key(args, data: str) -> str:
    blob = [MODEL, data, json.dumps(prompts(args)), json.dumps(GENERATE), str(args.tiny)]
    return hashlib.sha256("\0".join(blob).encode()).hexdigest()[:16]


def train_key(ex, args, data: str) -> str:
    blob = [base_key(args, data), str(steps(args)), str(args.rank),
            json.dumps(SETTINGS, sort_keys=True), json.dumps(_probe(ex))]  # fmt: skip
    return hashlib.sha256("\0".join(blob).encode()).hexdigest()[:16]


def steps(args) -> int:
    return args.steps or (TINY["steps"] if args.tiny else SETTINGS["steps"])


# --- making pictures ---


def generate(pipe, rows: list[dict], folder: Path, tiny: bool) -> float:
    """Make every picture in rows into folder; returns seconds per picture."""
    import torch

    folder.mkdir(parents=True, exist_ok=True)
    n_steps = 2 if tiny else GENERATE["steps"]
    px = 16 if tiny else GENERATE["size"]
    start = time.perf_counter()
    for i, row in enumerate(rows):
        g = torch.Generator("cpu").manual_seed(row["seed"])
        with torch.no_grad():
            img = pipe(row["prompt"], num_inference_steps=n_steps, height=px, width=px,
                       guidance_scale=GENERATE["guidance"], generator=g).images[0]  # fmt: skip
        img.save(folder / row["file"])
        if not tiny and (i % 5 == 4 or i == len(rows) - 1):
            print(f"  {i + 1}/{len(rows)} pictures, {time.perf_counter() - start:.0f}s", flush=True)
    return round((time.perf_counter() - start) / len(rows), 2)


# --- training ---


def lora_targets(unet, ex) -> list[str]:
    """Your is_lora_target on every layer of the U-Net."""
    import torch

    modules = dict(unet.named_modules())
    targets = [name for name in modules if name and ex.is_lora_target(name)]
    odd = [n for n in targets if not isinstance(modules[n], torch.nn.Linear)]
    if odd:
        raise ExerciseError(f"Your is_lora_target (exercise 5) picked {odd[0]}, which isn't a "
                            "linear layer LoRA can attach to. It should pick attn1/attn2's to_q, "
                            "to_k, to_v and to_out.0.")  # fmt: skip
    if not targets:
        raise ExerciseError("Your is_lora_target (exercise 5) picked nothing: LoRA would train "
                            "no layer. It should pick attn1/attn2's to_q, to_k, to_v and "
                            "to_out.0.")  # fmt: skip
    return targets


def _pixels(pictures, device, dtype):
    import numpy as np
    import torch

    rows = [torch.from_numpy(np.asarray(p, dtype=np.float32) / 127.5 - 1).permute(2, 0, 1)
            for p in pictures]  # fmt: skip
    return torch.stack(rows).to(device, dtype)


def train_lora(pipe, pictures, text: str, ex, rank: int, steps: int, tiny: bool) -> dict:
    """Train a LoRA on the U-Net to remove the noise your add_noise puts on these pictures."""
    import torch
    from peft import LoraConfig

    device, dtype = pipe.unet.device, pipe.unet.dtype
    vae, unet = pipe.vae, pipe.unet
    with torch.no_grad():
        px = _pixels(pictures, device, dtype)
        gen = torch.Generator("cpu").manual_seed(SETTINGS["seed"])
        latents = []
        for i in range(0, len(px), 4):  # encode once, 4 at a time
            dist = vae.encode(px[i : i + 4]).latent_dist
            noise = torch.randn(dist.mean.shape, generator=gen).to(device, dtype)
            latents.append(dist.mean + dist.std * noise)
        latents = (torch.cat(latents) * vae.config.scaling_factor).float()
        emb = pipe.encode_prompt(text, device, 1, False)[0]
    h, w = pictures[0].height, pictures[0].width
    factor = 2 ** (len(vae.config.block_out_channels) - 1)
    want = tuple(latents.shape[1:])
    got = _try("latent_shape", 1, ex.latent_shape, h, w, vae.config.latent_channels, factor)
    if _as_shape(got) != want:
        raise _wrong("latent_shape", 1, f"latent_shape({h}, {w}, {vae.config.latent_channels}, "
                     f"{factor})", got, want)  # fmt: skip
    cfg = pipe.scheduler.config
    alpha = torch.tensor(ex.noise_schedule(cfg.num_train_timesteps, cfg.beta_start, cfg.beta_end),
                         dtype=torch.float32, device=device)  # fmt: skip
    targets = lora_targets(unet, ex)
    unet.requires_grad_(False)
    unet.enable_gradient_checkpointing()
    unet.add_adapter(LoraConfig(r=rank, lora_alpha=rank, init_lora_weights="gaussian",
                                target_modules=targets))  # fmt: skip
    params = [p for p in unet.parameters() if p.requires_grad]
    for p in params:
        p.data = p.data.float()  # the LoRA numbers in full precision; the U-Net stays as it is
    trainable, total = sum(p.numel() for p in params), sum(p.numel() for p in unet.parameters())
    opt = torch.optim.AdamW(params, lr=SETTINGS["lr"])
    torch.manual_seed(SETTINGS["seed"])
    batch = SETTINGS["batch"]
    print(f"train: LoRA rank {rank} on {len(targets)} layers, {trainable:,} of {total:,} numbers "
          f"({100 * trainable / total:.2f}%), {steps} steps of {batch} pictures",
          flush=True)  # fmt: skip
    unet.train()
    start, losses = time.perf_counter(), []
    for step in range(steps):
        idx = torch.randint(0, len(latents), (batch,))
        x0 = latents[idx]
        noise = torch.randn_like(x0)
        t = torch.randint(0, cfg.num_train_timesteps, (batch,), device=device)
        xt = _try("add_noise", 3, ex.add_noise, x0, noise, alpha[t].view(-1, 1, 1, 1))  # yours
        pred = unet(xt.to(dtype), t, emb.expand(batch, -1, -1)).sample
        loss = torch.nn.functional.mse_loss(pred.float(), noise)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(float(loss.detach()))
        if step % 50 == 0 or step == steps - 1:
            print(f"  step {step:4d}  loss {sum(losses[-50:]) / len(losses[-50:]):.4f}  "
                  f"{time.perf_counter() - start:.0f}s", flush=True)  # fmt: skip
    unet.eval()
    for p in params:  # back to the model's precision: the LoRA we score is the one we save
        p.data = p.data.to(dtype)
    return {"losses": losses, "seconds": round(time.perf_counter() - start, 1),
            "trainable": trainable, "total": total, "targets": len(targets)}  # fmt: skip


def save_adapter(pipe, folder: Path) -> None:
    from diffusers import StableDiffusionPipeline
    from diffusers.utils import convert_state_dict_to_diffusers
    from peft.utils import get_peft_model_state_dict

    layers = convert_state_dict_to_diffusers(get_peft_model_state_dict(pipe.unet))
    StableDiffusionPipeline.save_lora_weights(folder, unet_lora_layers=layers)


def pixel_diff(a, b) -> float:
    """Mean difference between two pictures, as a fraction of the full 0-255 range."""
    import numpy as np

    x, y = (np.asarray(p.convert("RGB"), dtype=np.float64) for p in (a, b))
    return round(float(np.abs(x - y).mean() / 255), 5)


# --- the steps, each in its own process ---


def _clear(out: Path, json_name: str, folders: list[str]) -> None:
    """Remove a step's results before it starts, so a step stopped part-way leaves nothing that
    a later run could mistake for finished (a mix of old and new pictures, another run's LoRA)."""
    (out / json_name).unlink(missing_ok=True)
    for name in folders:
        shutil.rmtree(out / name, ignore_errors=True)


def stage_base(args) -> None:
    out = run_dir(args)
    _clear(out, "base.json", ["base"])
    data = data_key(args)
    pipe = load_pipeline(args.tiny)
    print(f"2. {'the tiny model' if args.tiny else MODEL} makes {len(prompts(args))} pictures",
          flush=True)  # fmt: skip
    per = generate(pipe, prompts(args), out / "base", args.tiny)
    image_scoring.save(out / "base.json", {"key": base_key(args, data), "seconds_per_image": per,
                                     "peak_gb": peak_gb()})  # fmt: skip


def stage_train(args) -> None:
    from PIL import Image

    ex = load_exercise(MODULE_DIR)
    out = run_dir(args)
    _clear(out, "train.json", ["adapter", "tuned", "reload"])
    data = data_key(args)
    pictures = training_pictures(args)
    pipe = load_pipeline(args.tiny)
    result = train_lora(pipe, pictures, caption(args), ex, args.rank, steps(args), args.tiny)
    save_adapter(pipe, out / "adapter")
    print("3. the tuned model makes the pictures again", flush=True)
    rows = prompts(args)
    per = generate(pipe, rows, out / "tuned", args.tiny)
    del pipe
    gc.collect()
    if not args.tiny:
        import torch

        torch.mps.empty_cache()
    print("   loading the saved LoRA onto a fresh model: does it make the same picture?",
          flush=True)  # fmt: skip
    fresh = load_pipeline(args.tiny)
    fresh.load_lora_weights(out / "adapter")
    generate(fresh, rows[:1], out / "reload", args.tiny)
    diff = pixel_diff(Image.open(out / "tuned" / rows[0]["file"]),
                      Image.open(out / "reload" / rows[0]["file"]))  # fmt: skip
    losses = result.pop("losses")
    image_scoring.save(out / "train.json", {
        "key": train_key(ex, args, data), **result, "rank": args.rank, "steps": steps(args),
        "loss_first_50": round(sum(losses[:50]) / len(losses[:50]), 4),
        "loss_last_50": round(sum(losses[-50:]) / len(losses[-50:]), 4),
        "seconds_per_image": per, "reload_diff": diff, "peak_gb": peak_gb(),
    })  # fmt: skip


def stage_args(args) -> list[str]:
    out = ["--rank", str(args.rank)] + (["--tiny"] if args.tiny else [])
    if args.steps:
        out += ["--steps", str(args.steps)]
    if args.images:
        out += ["--images", str(args.images), "--trigger", args.trigger]
    return out


def run_child(stage: str, args) -> None:
    code = subprocess.run(
        [sys.executable, __file__, "--stage", stage, *stage_args(args)]
    ).returncode
    if code < 0:
        raise StageFailed(
            f"The {stage} step was stopped by macOS, most likely for memory. Close the lesson "
            "notebook and other big apps, then run train.py again."
        )
    if code != 0:
        raise StageFailed(f"The {stage} step stopped (see its message above).")


def _saved(path: Path, key: str) -> dict | None:
    if path.exists():
        saved = json.loads(path.read_text())
        if saved.get("key") == key:
            return saved
    return None


def _launched(path: Path, key: str, stage: str) -> dict:
    saved = _saved(path, key)
    if saved is None:
        raise StageFailed(f"The {stage} step didn't save this run's results. Run train.py again.")
    return saved


def base_images(args, launch=run_child) -> dict:
    path, key = run_dir(args) / "base.json", base_key(args, data_key(args))
    saved = _saved(path, key)
    if saved:
        print("2. reusing the base model's pictures from last time")
        return saved
    launch("base", args)
    return _launched(path, key, "base")


def trained(args, launch=run_child) -> dict:
    ex = load_exercise(MODULE_DIR)
    path, key = run_dir(args) / "train.json", train_key(ex, args, data_key(args))
    saved = _saved(path, key)
    if saved:
        print("3. reusing the trained LoRA and its pictures from last time (nothing it depends "
              "on changed)")  # fmt: skip
        return saved
    launch("train", args)
    return _launched(path, key, "train")


# --- scoring and the report ---


def _cos(ex, embedding, refs) -> float:
    try:
        return round(float(ex.cosine_to_set(embedding, refs)), 6)
    except Exception as e:
        raise ExerciseError(
            f"Your cosine_to_set (exercise 6) raised {type(e).__name__}: {e}."
        ) from e


def score(ex, args, clip) -> list[dict]:
    """Every picture's closeness to the training pictures (your cosine_to_set) and to its own
    words (CLIP), before and after."""
    from PIL import Image

    out = run_dir(args)
    refs = clip.images(training_pictures(args)).numpy()
    rows = [dict(r) for r in prompts(args)]
    bare = [r["prompt"] for r in rows]
    for name in ("base", "tuned"):
        pics = [Image.open(out / name / r["file"]).convert("RGB") for r in rows]
        emb = clip.images(pics)
        text = image_scoring.text_image(clip, pics, bare)
        for i, r in enumerate(rows):
            r[f"sim_{name}"] = _cos(ex, emb[i].numpy(), refs)
            r[f"text_{name}"] = text[i]
        if name == "base":
            base_emb = emb
    same = (base_emb * emb).sum(-1)
    for i, r in enumerate(rows):
        r["same"] = round(float(same[i]), 6)
    return rows


def _mean(rows, key) -> float:
    return round(sum(r[key] for r in rows) / len(rows), 4)


def contact_sheet(args, path: Path) -> None:
    """Seed 0 of every prompt: the base model's row on top, the tuned one under it."""
    from PIL import Image, ImageDraw

    out, thumb = run_dir(args), 160
    rows = [r for r in prompts(args) if r["seed"] == 0]
    sheet = Image.new("RGB", (thumb * len(rows) + 60, thumb * 2), "white")
    draw = ImageDraw.Draw(sheet)
    for y, name in enumerate(("base", "tuned")):
        draw.text((6, y * thumb + thumb // 2), name, fill="black")
        for x, r in enumerate(rows):
            img = Image.open(out / name / r["file"]).convert("RGB").resize((thumb, thumb))
            sheet.paste(img, (60 + x * thumb, y * thumb))
    sheet.save(path)


def run(args) -> dict:
    ex = load_exercise(MODULE_DIR)
    preflight(ex)
    start = time.perf_counter()
    print("1. the pictures to learn from" + (" (drawing ftbot, once)" if not args.images else ""),
          flush=True)  # fmt: skip
    pictures = training_pictures(args)
    print(f"   {len(pictures)} pictures, caption: {caption(args)!r}", flush=True)
    base = base_images(args)
    print("3. training the LoRA, then making the pictures again", flush=True)
    tuned = trained(args)
    print("4. scoring with CLIP", flush=True)
    rows = score(ex, args, load_clip(args.tiny))
    trig = [r for r in rows if r["kind"] == "trigger"]
    other = [r for r in rows if r["kind"] == "other"]
    contact_sheet(args, run_dir(args) / "compare.png")
    return {
        "model": "tiny" if args.tiny else MODEL,
        "data": str(args.images) if args.images else "ftbot",
        "trigger": trigger_word(args), "caption": caption(args), "n_pictures": len(pictures),
        "rank": args.rank, "steps": steps(args), "batch": SETTINGS["batch"], "lr": SETTINGS["lr"],
        "sim_base": _mean(trig, "sim_base"), "sim_tuned": _mean(trig, "sim_tuned"),
        "compare": {"base": image_scoring.interval([r["sim_base"] for r in trig]),
                    "tuned": image_scoring.interval([r["sim_tuned"] for r in trig])},
        "paired": image_scoring.paired([r["sim_base"] for r in trig],
                                       [r["sim_tuned"] for r in trig]),
        "others_sim_base": _mean(other, "sim_base"), "others_sim_tuned": _mean(other, "sim_tuned"),
        "others_text_base": _mean(other, "text_base"),
        "others_text_tuned": _mean(other, "text_tuned"), "others_same": _mean(other, "same"),
        "reload_diff": tuned["reload_diff"], "train_seconds": tuned["seconds"],
        "seconds_per_image": tuned["seconds_per_image"],
        "seconds_per_image_base": base["seconds_per_image"],
        "trainable": tuned["trainable"], "total": tuned["total"], "targets": tuned["targets"],
        "loss_first_50": tuned["loss_first_50"], "loss_last_50": tuned["loss_last_50"],
        "peak_gb": max(tuned["peak_gb"], base["peak_gb"]),
        "seconds": round(time.perf_counter() - start, 1), "tiny": args.tiny,
        "used_solutions": bool(os.environ.get("FTCOURSE_SOLUTIONS")),
        "exercises_sha256": exercises_sha256(), "images": rows,
    }  # fmt: skip


def markdown(run: dict) -> str:
    c, d = run["compare"], run["paired"]
    out = [f"# M19 report: teaching {run['model']} to draw {run['trigger']}", "",
           f"{run['n_pictures']} pictures, caption {run['caption']!r}; LoRA rank {run['rank']}, "
           f"{run['steps']} steps of {run['batch']}.", "",
           "How close each picture is to the training pictures (CLIP, 1 = same direction):", "",
           "| pictures | base | tuned | tuned − base (95% interval) |", "|---|---|---|---|",
           f"| asking for {run['trigger']} (18) | {c['base']['value']:.3f} | "
           f"{c['tuned']['value']:.3f} | {d['diff']:+.3f} ({d['low']:+.3f} to {d['high']:+.3f}), "
           f"{'sure' if d['above_zero'] else 'could be noise'} |",
           f"| other prompts (8) | {run['others_sim_base']:.3f} | {run['others_sim_tuned']:.3f} | "
           f"{run['others_sim_tuned'] - run['others_sim_base']:+.3f} |", "",
           f"Other prompts still match their words: CLIP text score {run['others_text_base']:.3f} "
           f"→ {run['others_text_tuned']:.3f}; each tuned picture vs its base twin: "
           f"{run['others_same']:.3f}.", "", "| prompt | seed | base | tuned |",
           "|---|---|---|---|"]  # fmt: skip
    for r in run["images"]:
        out.append(f"| {r['prompt']} | {r['seed']} | {r['sim_base']:.3f} | {r['sim_tuned']:.3f} |")
    out += ["", f"Training: {run['train_seconds']:.0f} s, {run['trainable']:,} numbers trained "
            f"in {run['targets']} layers; {run['seconds_per_image']:.1f} s a picture; peak "
            f"{run['peak_gb']:.1f} GB. The saved LoRA, loaded again, made the same picture "
            f"(difference {100 * run['reload_diff']:.2f}%).", "",
            "Pictures: compare.png"]  # fmt: skip
    return "\n".join(out) + "\n"


def finish(args, run: dict) -> None:
    folder = run_dir(args)
    report = markdown(run)
    (folder / "report.md").write_text(report, encoding="utf-8")
    image_scoring.save(folder / "run.json", run)
    print("\n" + report)
    nxt = "make check M=19" if not args.images else "look at compare.png (this run isn't graded)"
    print(f"Wrote {folder}/run.json, report.md and compare.png. Next: {nxt}")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tiny", action="store_true", help="a quick dry run with a tiny model")
    ap.add_argument("--rank", type=int, default=SETTINGS["rank"], help="LoRA rank (8)")
    ap.add_argument("--steps", type=int, default=None, help="training steps (400)")
    ap.add_argument("--images", default=None, help="stretch: a folder of your own pictures")
    ap.add_argument("--trigger", default=None, help="with --images: the word for your subject")
    ap.add_argument("--stage", choices=["base", "train"], help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    if args.images and not args.trigger:
        ap.error("--images needs --trigger WORD: a made-up word for what's in your pictures")
    if args.trigger and not args.images:
        ap.error("--trigger goes with --images DIR: ftbot's own pictures use the word ftbot")
    return args


def main(argv=None) -> int:
    need_diffusers()
    args = parse(argv)
    if args.stage:  # a step in its own process: a plain message, not a traceback
        try:
            stage_base(args) if args.stage == "base" else stage_train(args)
        except (MissingStep, ExerciseError) as e:
            print(f"\n{e}")
            return 1
        return 0
    if not args.tiny:
        keep_awake()
    try:
        finish(args, run(args))
    except (MissingStep, ExerciseError, StageFailed) as e:
        print(f"\n{e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
