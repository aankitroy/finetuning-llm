"""M19 checkpoint: image generation.

Run `uv run python modules/m19_image_generation/train.py` first, then `make check M=19`.
The exercise tests run in seconds and need no model.
"""

import hashlib
import json
import os

import image_scoring
import numpy as np
import pytest
import torch
from conftest import MODULE_DIR
from diffusers import DDPMScheduler

from common.checkpoint import check_answer
from common.progress import report_metric

# Stable Diffusion 1.5's own schedule: 1000 steps, "scaled linear" from 0.00085 to 0.012.
SD = {"num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012,
      "beta_schedule": "scaled_linear"}  # fmt: skip
BLOCK = "down_blocks.0.attentions.0.transformer_blocks.0"
TARGETS = [
    f"{BLOCK}.attn1.to_q",
    f"{BLOCK}.attn2.to_k",
    f"{BLOCK}.attn1.to_v",
    f"{BLOCK}.attn2.to_out.0",
    "mid_block.attentions.0.transformer_blocks.0.attn2.to_q",
]
NOT_TARGETS = [f"{BLOCK}.attn2.to_out.1", f"{BLOCK}.attn1", "down_blocks.0.attentions.0.proj_in",
               f"{BLOCK}.ff.net.0.proj", "time_embedding.linear_1", "conv_in",
               "down_blocks.0.resnets.0.conv1", f"{BLOCK}.norm1"]  # fmt: skip


def _scheduler():
    return DDPMScheduler(**SD)


# --- exercise 1 ---


def test_latent_shape(ex):
    assert tuple(ex.latent_shape(512, 512, 4, 8)) == (4, 64, 64)
    assert tuple(ex.latent_shape(768, 512, 4, 8)) == (4, 96, 64)
    assert tuple(ex.latent_shape(16, 16, 4, 2)) == (4, 8, 8)


def test_latent_shape_wants_a_whole_number_of_latent_pixels(ex):
    with pytest.raises(ValueError):
        ex.latent_shape(500, 512, 4, 8)


# --- exercise 2 ---


def test_noise_schedule_matches_stable_diffusion(ex):
    got = np.asarray(ex.noise_schedule(1000, 0.00085, 0.012), dtype=np.float64)
    want = _scheduler().alphas_cumprod.double().numpy()
    assert got.shape == (1000,)
    np.testing.assert_allclose(got, want, atol=1e-6)
    assert got[0] == pytest.approx(1 - 0.00085)
    assert np.all(np.diff(got) < 0), "each step keeps less of the picture than the one before"


def test_noise_schedule_is_scaled_linear_not_linear(ex):
    linear = np.cumprod(1 - np.linspace(0.00085, 0.012, 1000))
    got = np.asarray(ex.noise_schedule(1000, 0.00085, 0.012), dtype=np.float64)
    assert abs(got[500] - linear[500]) > 0.01, "space the square roots of the betas evenly"


# --- exercise 3 ---


@pytest.mark.parametrize("t", [0, 500, 999])
def test_add_noise_matches_diffusers(ex, t):
    rng = np.random.default_rng(t)
    x0, noise = rng.normal(size=(2, 4, 8, 8)), rng.normal(size=(2, 4, 8, 8))
    sched = _scheduler()
    want = sched.add_noise(torch.from_numpy(x0), torch.from_numpy(noise), torch.tensor([t, t]))
    a = float(sched.alphas_cumprod[t])
    np.testing.assert_allclose(np.asarray(ex.add_noise(x0, noise, a)), want.numpy(), atol=1e-6)


def test_add_noise_works_on_tensors(ex):
    x0, noise = torch.ones(1, 4, 2, 2), torch.zeros(1, 4, 2, 2) + 2
    out = ex.add_noise(x0, noise, torch.tensor(0.64).view(1, 1, 1, 1))
    assert torch.is_tensor(out)
    assert torch.allclose(out, torch.full((1, 4, 2, 2), 0.8 + 0.6 * 2))


def test_add_noise_works_on_a_batch(ex):
    # train.py gives it 2 pictures at once, each with its own step: alpha_bar shaped (2, 1, 1, 1)
    x0, noise = torch.ones(2, 4, 2, 2), torch.full((2, 4, 2, 2), 2.0)
    a = torch.tensor([0.64, 0.36]).view(2, 1, 1, 1)
    out = ex.add_noise(x0, noise, a)
    assert torch.allclose(out[0], torch.full((4, 2, 2), 0.8 + 0.6 * 2))
    assert torch.allclose(out[1], torch.full((4, 2, 2), 0.6 + 0.8 * 2))


def test_add_noise_with_nothing_removed_is_the_picture(ex):
    x0 = np.arange(6.0)
    np.testing.assert_allclose(ex.add_noise(x0, np.ones(6), 1.0), x0)


# --- exercise 4 ---


@pytest.mark.parametrize("a", [0.9, 0.1])
def test_predict_x0_undoes_add_noise(ex, a):
    rng = np.random.default_rng(1)
    x0, noise = rng.normal(size=(4, 8, 8)), rng.normal(size=(4, 8, 8))
    xt = np.sqrt(a) * x0 + np.sqrt(1 - a) * noise
    np.testing.assert_allclose(ex.predict_x0(xt, noise, a), x0, atol=1e-9)
    a64 = torch.tensor(a, dtype=torch.float64)
    t = ex.predict_x0(torch.from_numpy(xt), torch.from_numpy(noise), a64)
    assert torch.is_tensor(t)
    np.testing.assert_allclose(t.numpy(), x0, atol=1e-9)


# --- exercise 5 ---


@pytest.mark.parametrize("name", TARGETS)
def test_is_lora_target_picks_the_attention_projections(ex, name):
    assert ex.is_lora_target(name) is True


@pytest.mark.parametrize("name", NOT_TARGETS)
def test_is_lora_target_leaves_the_rest(ex, name):
    assert ex.is_lora_target(name) is False


def test_is_lora_target_on_the_whole_unet(ex):
    names = json.loads((MODULE_DIR / "tests" / "data" / "sd15_unet_modules.json").read_text())
    picked = [n for n in names if ex.is_lora_target(n)]
    attn = [n for n in names if n.endswith(("attn1", "attn2"))]
    assert len(attn) == 32
    assert len(picked) == 4 * len(attn) == 128


# --- exercise 6 ---


def test_cosine_to_set(ex):
    refs = [[1.0, 0.0], [0.0, 1.0]]
    assert ex.cosine_to_set([1.0, 0.0], refs) == pytest.approx(0.70710678)
    assert ex.cosine_to_set([5.0, 0.0], refs) == pytest.approx(0.70710678)
    assert ex.cosine_to_set([0.0, -2.0], [[0.0, 1.0]]) == pytest.approx(-1.0)


def test_cosine_to_set_normalises_the_references(ex):
    # one long reference must not outvote a short one: each counts as a direction
    assert ex.cosine_to_set([1.0, 1.0], [[10.0, 0.0], [0.0, 1.0]]) == pytest.approx(1.0)


def test_cosine_to_set_works_on_tensors(ex):
    got = ex.cosine_to_set(torch.tensor([3.0, 4.0]), torch.tensor([[3.0, 4.0]]))
    assert float(got) == pytest.approx(1.0)


# --- your train.py run ---

MAX_OTHERS_CLOSER = 0.02  # other prompts' pictures may move at most this much toward ftbot
MAX_OTHERS_WORDS_DROP = 0.03  # and match their own words at most this much worse
MAX_RELOAD_DIFF = 0.01  # the reloaded LoRA's picture: under 1% different
MAX_PEAK_GB = 16
TRAIN = "uv run python modules/m19_image_generation/train.py"


def _run(outputs):
    f = outputs / "run.json"
    assert f.exists(), f"No run yet. Run: {TRAIN}"
    return json.loads(f.read_text())


def _learner():
    return not os.environ.get("FTCOURSE_SOLUTIONS")


def _graded(outputs):
    """The run, for the checks on its pictures. A --tiny run's model draws noise, so there's
    nothing to grade (and for you, the first check already says a tiny run doesn't count)."""
    r = _run(outputs)
    if r["tiny"]:
        pytest.skip("a --tiny run: its tiny model draws noise, so its pictures aren't graded")
    return r


def _kind(r, kind):
    return [i for i in r["images"] if i["kind"] == kind]


def test_the_run_is_yours_and_current(outputs):
    r = _run(outputs)
    assert r["data"] == "ftbot", (
        f"That run trained on {r['data']}, not ftbot: runs on your own pictures aren't graded. "
        f"Run: {TRAIN}"
    )
    if not _learner():
        return
    assert not r["tiny"], f"That was a --tiny run (a tiny model). Run: {TRAIN}"
    assert not r["used_solutions"], "That run used the reference solutions; use your own code."
    sha = hashlib.sha256((MODULE_DIR / "exercises.py").read_bytes()).hexdigest()
    assert r["exercises_sha256"] == sha, (
        f"exercises.py has changed since your last train.py run. Run it again: {TRAIN}"
    )
    for key in ("sim_base", "sim_tuned", "train_seconds", "seconds_per_image", "peak_gb"):
        report_metric(key, float(r[key]))


def test_the_scores_are_right(outputs):
    # the course's own cosine_to_set can't be re-run without the pictures' embeddings, but the
    # interval can: it must be what M11's bootstrap gives on the scores your run saved
    r = _run(outputs)
    trig = _kind(r, "trigger")
    assert len(trig) == 18 and len(_kind(r, "other")) == 8, "The run should have 26 pictures."
    want = image_scoring.paired([i["sim_base"] for i in trig], [i["sim_tuned"] for i in trig])
    assert r["paired"] == want, "run.json's interval doesn't match its scores. Run train.py again."


def test_the_trigger_pictures_moved_toward_ftbot(outputs):
    r = _graded(outputs)
    d = r["paired"]
    assert d["diff"] > 0 and d["above_zero"], (
        f"Pictures asking for ftbot: tuned − base similarity {d['diff']:+.3f} ({d['low']:+.3f} to "
        f"{d['high']:+.3f}). It should be above zero with the interval too. Check add_noise "
        "(exercise 3) and is_lora_target (exercise 5), then run train.py again."
    )


def test_other_prompts_did_not_turn_into_ftbot(outputs):
    r = _graded(outputs)
    moved = r["others_sim_tuned"] - r["others_sim_base"]
    assert moved <= MAX_OTHERS_CLOSER, (
        f"Pictures of other things moved {moved:+.3f} toward ftbot (at most "
        f"+{MAX_OTHERS_CLOSER}): the LoRA changed more than the new word. Run train.py again with "
        "the default settings."
    )


def test_other_prompts_still_match_their_words(outputs):
    r = _graded(outputs)
    drop = r["others_text_tuned"] - r["others_text_base"]
    assert drop >= -MAX_OTHERS_WORDS_DROP, (
        f"Pictures of other things match their own words {drop:+.3f} worse than before (at most "
        f"-{MAX_OTHERS_WORDS_DROP}). Run train.py again with the default settings."
    )


def test_the_saved_lora_loads_back(outputs):
    r = _run(outputs)
    assert r["reload_diff"] < MAX_RELOAD_DIFF, (
        f"The saved LoRA, loaded onto a fresh model, made a picture {100 * r['reload_diff']:.1f}% "
        "different from the tuned one (under 1%). Run train.py again."
    )


def test_memory(outputs):
    r = _run(outputs)
    assert r["peak_gb"] <= MAX_PEAK_GB, f"Peak memory {r['peak_gb']} GB (at most {MAX_PEAK_GB})."


# --- understanding ---

ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m19", qid)
    assert ok, message
