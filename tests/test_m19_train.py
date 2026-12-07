"""M19's train.py: the tiny end-to-end run, caching, and plain messages."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("diffusers")

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m19_image_generation"
sys.path.insert(0, str(MODULE))

import image_scoring  # noqa: E402
import tiny_sd  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402


def _load_train():
    """M19's train.py, under its own name (other modules have a train.py too)."""
    if "m19_train" not in sys.modules:
        spec = importlib.util.spec_from_file_location("m19_train", MODULE / "train.py")
        sys.modules["m19_train"] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules["m19_train"])
    return sys.modules["m19_train"]


train = _load_train()


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    out = tmp_path_factory.mktemp("outputs")
    mp.setenv("FTCOURSE_OUTPUTS", str(out))
    mp.setenv("FTCOURSE_SOLUTIONS", "1")
    assert train.main(["--tiny"]) == 0
    yield out
    mp.undo()


class Wrap:
    """The solutions, with some exercises swapped for broken ones."""

    def __init__(self, ex, **swaps):
        self._ex, self._swaps = ex, swaps

    def __getattr__(self, name):
        return self._swaps.get(name) or getattr(self._ex, name)


@pytest.fixture
def sol(monkeypatch):
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    return load_exercise(MODULE)


RUN_KEYS = {"sim_base", "sim_tuned", "paired", "others_sim_base", "others_sim_tuned",
            "others_text_base", "others_text_tuned", "others_same", "reload_diff",
            "train_seconds", "seconds_per_image", "peak_gb", "exercises_sha256", "tiny",
            "used_solutions", "data", "rank", "steps", "images"}  # fmt: skip


def test_tiny_end_to_end(env):
    out = train.outputs_dir(tiny=True)
    assert out.name == "m19-tiny" and not (env / "m19" / "run.json").exists()
    run = json.loads((out / "run.json").read_text())
    assert RUN_KEYS <= set(run)
    assert run["tiny"] and run["used_solutions"] and run["data"] == "ftbot"
    assert len([i for i in run["images"] if i["kind"] == "trigger"]) == 18
    assert len([i for i in run["images"] if i["kind"] == "other"]) == 8
    assert (out / "report.md").exists() and (out / "compare.png").exists()
    assert (out / "adapter").is_dir() and len(list((out / "tuned").glob("*.png"))) == 26
    assert run["reload_diff"] < 0.01


def test_the_paired_result_is_what_scoring_gives(env):
    run = json.loads((train.outputs_dir(tiny=True) / "run.json").read_text())
    trig = [i for i in run["images"] if i["kind"] == "trigger"]
    want = image_scoring.paired([i["sim_base"] for i in trig], [i["sim_tuned"] for i in trig])
    assert run["paired"] == want


def test_second_run_reuses(env):
    calls = []

    def fake(stage, args):
        calls.append(stage)

    args = train.parse(["--tiny"])
    train.base_images(args, launch=fake)
    train.trained(args, launch=fake)
    assert calls == []


def test_keys_follow_only_what_each_step_uses(env, sol):
    args = train.parse(["--tiny"])
    data = train.data_key(args)
    before = (train.base_key(args, data), train.train_key(sol, args, data))
    scorer = Wrap(sol, cosine_to_set=lambda e, r: 0.0, predict_x0=lambda x, n, a: x)
    assert train.train_key(scorer, args, data) == before[1]
    noisy = Wrap(sol, add_noise=lambda x0, n, a: a * x0 + (1 - a) * n)
    assert train.train_key(noisy, args, data) != before[1]
    assert train.train_key(sol, train.parse(["--tiny", "--steps", "7"]), data) != before[1]
    assert train.train_key(sol, train.parse(["--tiny", "--rank", "4"]), data) != before[1]
    assert train.base_key(args, data + "x") != before[0]


def test_lora_targets_are_only_the_attention_projections(sol):
    pipe = tiny_sd.load()
    targets = train.lora_targets(pipe.unet, sol)
    assert targets and all(t.split(".")[-1] in {"to_q", "to_k", "to_v", "0"} for t in targets)
    with pytest.raises(train.ExerciseError, match=r"is_lora_target \(exercise 5\) picked nothing"):
        train.lora_targets(pipe.unet, Wrap(sol, is_lora_target=lambda n: False))


def test_training_uses_your_add_noise(env, sol, monkeypatch):
    calls = []

    def spy(x0, noise, a):
        calls.append(1)
        return sol.add_noise(x0, noise, a)

    pipe = tiny_sd.load()
    pics = train.training_pictures(train.parse(["--tiny"]))
    out = train.train_lora(pipe, pics, "a picture of ftbot robot", Wrap(sol, add_noise=spy),
                           rank=8, steps=3, tiny=True)  # fmt: skip
    assert len(calls) == 3 and len(out["losses"]) == 3


def test_training_checks_your_latent_shape(sol):
    pipe = tiny_sd.load()
    pics = train.training_pictures(train.parse(["--tiny"]))
    wrong = Wrap(sol, latent_shape=lambda h, w, c, f: (c, h // 8, w // 8))
    with pytest.raises(train.ExerciseError, match=r"latent_shape \(exercise 1\)"):
        train.train_lora(pipe, pics, "x", wrong, rank=8, steps=1, tiny=True)


@pytest.mark.parametrize("name, number, broken", [
    ("latent_shape", 1, lambda h, w, c, f: (c, h // f, w)),
    ("noise_schedule", 2, lambda n, b0, b1: np.cumprod(1 - np.linspace(b0, b1, n))),
    ("add_noise", 3, lambda x0, n, a: a * x0 + (1 - a) * n),
    ("predict_x0", 4, lambda xt, n, a: xt - n),
    ("is_lora_target", 5, lambda name: name.endswith(("to_q", "to_k", "to_v", "proj_in"))),
    ("is_lora_target", 5, lambda name: "attn" in name),
    ("cosine_to_set", 6, lambda e, r: float(np.dot(e, np.mean(r, axis=0)))),
])  # fmt: skip
def test_a_wrong_exercise_is_named_before_the_model_loads(sol, name, number, broken):
    with pytest.raises(train.ExerciseError, match=rf"{name} \(exercise {number}\)"):
        train.preflight(Wrap(sol, **{name: broken}))


def test_an_exercise_that_raises_is_named(sol):
    def boom(n, b0, b1):
        return [][n]

    with pytest.raises(train.ExerciseError, match=r"noise_schedule \(exercise 2\) raised"):
        train.preflight(Wrap(sol, noise_schedule=boom))


def test_preflight_names_an_unwritten_exercise(monkeypatch):
    monkeypatch.delenv("FTCOURSE_SOLUTIONS", raising=False)
    with pytest.raises(train.MissingStep, match="Exercise 1: latent_shape"):
        train.preflight(load_exercise(MODULE))


def test_a_wrong_exercise_stops_before_the_model_loads(env, monkeypatch, capsys):
    def never(*a, **k):
        raise AssertionError("the model should not load")

    monkeypatch.setattr(train, "load_pipeline", never)
    monkeypatch.setattr(train, "base_images", never)
    real = train.load_exercise
    monkeypatch.setattr(train, "load_exercise",
                        lambda d: Wrap(real(d), add_noise=lambda x0, n, a: x0))  # fmt: skip
    assert train.main(["--tiny"]) == 1
    assert "add_noise (exercise 3)" in capsys.readouterr().out


@pytest.mark.parametrize("which, words", [("_sd_from_pretrained", r"stable-diffusion-v1-5.*2 GB"),
                                          ("_clip_from_pretrained", r"clip-vit-base-patch32.*600 MB")])  # fmt: skip
def test_a_missing_model_is_one_plain_line(monkeypatch, which, words):
    def offline(*a, **k):
        raise OSError("We couldn't connect to 'https://huggingface.co'.\nCheck your internet...")

    monkeypatch.setattr(train, which, offline)
    loader = train.load_pipeline if which.startswith("_sd") else train.load_clip
    with pytest.raises(train.MissingStep, match=words) as e:
        loader(tiny=False)
    assert "\n" not in str(e.value) and "couldn't connect" not in str(e.value)


def test_your_own_pictures_go_to_custom_and_are_not_ftbot(env, tmp_path):
    for i, colour in enumerate([(200, 30, 30), (30, 200, 30)]):
        Image.new("RGB", (40, 30), colour).save(tmp_path / f"p{i}.jpg")
    assert train.main(["--tiny", "--images", str(tmp_path), "--trigger", "mydog"]) == 0
    run = json.loads((train.outputs_dir(tiny=True) / "custom" / "run.json").read_text())
    assert run["data"] == str(tmp_path) and run["trigger"] == "mydog"
    assert all("mydog" in i["prompt"] for i in run["images"] if i["kind"] == "trigger")


def test_an_empty_pictures_folder_is_a_plain_message(env, tmp_path, capsys):
    assert train.main(["--tiny", "--images", str(tmp_path), "--trigger", "mydog"]) == 1
    out = capsys.readouterr().out
    assert "no pictures" in out and str(tmp_path) in out and "Traceback" not in out


def test_images_needs_a_trigger_word(env, tmp_path):
    with pytest.raises(SystemExit):
        train.parse(["--images", str(tmp_path)])


def test_a_crash_while_training_writes_no_run(env, monkeypatch):
    out = train.outputs_dir(tiny=True)
    (out / "run.json").unlink(missing_ok=True)

    def boom(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "trained", boom)
    with pytest.raises(KeyboardInterrupt):
        train.main(["--tiny"])
    assert not (out / "run.json").exists()


def test_a_stage_stopped_by_macos_is_explained(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, -9))
    with pytest.raises(train.StageFailed, match="memory"):
        train.run_child("train", train.parse(["--tiny"]))


def test_without_diffusers_it_says_run_uv_sync(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "diffusers", None)
    with pytest.raises(SystemExit) as e:
        train.need_diffusers()
    assert e.value.code == 1
    assert capsys.readouterr().out.strip() == "diffusers isn't installed: run uv sync"


def test_the_lora_is_scored_in_the_precision_it_is_saved_in(sol):
    # trained in float32, but saved (and loaded back) in the model's precision: the tuned
    # pictures must come from that same LoRA, or the reloaded one draws a different picture
    import torch

    pipe = tiny_sd.load().to(torch.bfloat16)
    pics = train.training_pictures(train.parse(["--tiny"]))
    train.train_lora(pipe, pics, "a picture of ftbot robot", sol, rank=8, steps=1, tiny=True)
    lora = {p.dtype for n, p in pipe.unet.named_parameters() if "lora" in n}
    assert lora == {torch.bfloat16}


def test_a_real_run_keeps_the_mac_awake(monkeypatch):
    # a 15-minute run on a Mac that idle-sleeps took 6 hours of wall clock
    started = []
    monkeypatch.setattr(train.shutil, "which", lambda name: "/usr/bin/caffeinate")
    monkeypatch.setattr(train.subprocess, "Popen", lambda cmd, **kw: started.append(cmd))
    train.keep_awake()
    assert started == [["/usr/bin/caffeinate", "-i", "-w", str(train.os.getpid())]]
    monkeypatch.setattr(train.shutil, "which", lambda name: None)
    train.keep_awake()  # no caffeinate (not a Mac): nothing to do, no error
    assert len(started) == 1


# --- the final review's findings ---


@pytest.mark.parametrize("broken", [
    lambda x0, n, a: __import__("math").sqrt(a) * x0 + __import__("math").sqrt(1 - a) * n,
    lambda x0, n, a: np.sqrt(a) * x0 + np.sqrt(1 - a) * n,
])  # fmt: skip
def test_an_add_noise_that_cant_take_a_batch_on_the_gpu_is_named_first(sol, broken):
    # training calls it with a batch of 2 on the Mac's GPU: math.sqrt can't take a 2-element
    # tensor, np.sqrt can't take an MPS one. Either must be named before the model loads.
    import torch

    if broken.__code__.co_names.count("np") and not torch.backends.mps.is_available():
        pytest.skip("np.sqrt only breaks on the Mac's GPU")
    with pytest.raises(train.ExerciseError, match=r"add_noise \(exercise 3\)"):
        train.preflight(Wrap(sol, add_noise=broken))


@pytest.mark.parametrize("broken", [lambda h, w, c, f: None, lambda h, w, c, f: 16384])
def test_a_latent_shape_that_isnt_a_shape_is_named(sol, broken):
    with pytest.raises(train.ExerciseError, match=r"latent_shape \(exercise 1\)"):
        train.preflight(Wrap(sol, latent_shape=broken))


def test_an_is_lora_target_that_picks_a_whole_to_out_is_named(sol):
    def also_to_out(name):
        return sol.is_lora_target(name) or name.endswith(("attn1.to_out", "attn2.to_out"))

    with pytest.raises(train.ExerciseError, match=r"is_lora_target \(exercise 5\)"):
        train.preflight(Wrap(sol, is_lora_target=also_to_out))


def test_trigger_needs_images():
    with pytest.raises(SystemExit):
        train.parse(["--trigger", "foo"])


@pytest.fixture
def fresh(tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    monkeypatch.setenv("FTCOURSE_SOLUTIONS", "1")
    assert train.main(["--tiny"]) == 0
    return train.outputs_dir(tiny=True)


def test_a_stopped_train_step_leaves_nothing_to_reuse(fresh, monkeypatch):
    # a finished default run, then a stretch run stopped while making its tuned pictures: the
    # default run must not then reuse the stretch run's adapter and a mix of pictures
    args = train.parse(["--tiny", "--steps", "7"])

    def stop(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "generate", stop)
    with pytest.raises(KeyboardInterrupt):
        train.stage_train(args)
    assert not (fresh / "train.json").exists()
    assert not (fresh / "tuned").exists() or not list((fresh / "tuned").iterdir())


def test_a_stopped_base_step_leaves_nothing_to_reuse(fresh, monkeypatch):
    def stop(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(train, "generate", stop)
    with pytest.raises(KeyboardInterrupt):
        train.stage_base(train.parse(["--tiny"]))
    assert not (fresh / "base.json").exists()


def test_a_step_that_wrote_another_runs_result_is_caught(fresh):
    args = train.parse(["--tiny"])
    (fresh / "train.json").unlink()

    def wrong(stage, a):
        (fresh / "train.json").write_text(json.dumps({"key": "someone else's"}))

    with pytest.raises(train.StageFailed):
        train.trained(args, launch=wrong)
