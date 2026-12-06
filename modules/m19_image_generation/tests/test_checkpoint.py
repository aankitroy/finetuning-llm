"""M19 checkpoint: image generation.

Run `uv run python modules/m19_image_generation/train.py` first, then `make check M=19`.
The exercise tests run in seconds and need no model.
"""

import json

import numpy as np
import pytest
import torch
from conftest import MODULE_DIR
from diffusers import DDPMScheduler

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
