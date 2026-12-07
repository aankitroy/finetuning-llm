"""A tiny Stable Diffusion with random weights, for train.py --tiny and the course's tests.

Same pieces as the real one (a VAE, a CLIP text encoder, a U-Net with attn1/attn2 attention, a
scheduler), each a few thousand numbers, built from configs: nothing to download. Its pictures
are 16 x 16 noise; it exists to run every step of train.py in seconds, not to draw.
"""

from __future__ import annotations

import hashlib

import numpy as np

SIZE = 16  # pixels; the VAE halves it, so latents are 4 x 8 x 8
STEPS = 2  # denoising steps per picture
MAX_LENGTH = 16


class Tokens(dict):
    @property
    def input_ids(self):
        return self["input_ids"]


class Tokenizer:
    """Stands in for CLIP's tokenizer: one id per word, from a hash."""

    model_max_length = MAX_LENGTH
    added_tokens_encoder: dict = {}

    def tokenize(self, text):
        return text.lower().split()

    def _ids(self, text):
        words = [
            int(hashlib.sha256(w.encode()).hexdigest(), 16) % 990 + 3 for w in self.tokenize(text)
        ]
        return [0, *words[: MAX_LENGTH - 2], 2]

    def __call__(self, texts, padding=None, max_length=None, truncation=None, return_tensors=None):
        import torch

        texts = [texts] if isinstance(texts, str) else list(texts)
        ids = [self._ids(t) for t in texts]
        width = max_length if padding == "max_length" else max(len(i) for i in ids)
        rows = [i + [1] * (width - len(i)) for i in ids]
        return Tokens(input_ids=torch.tensor(rows), attention_mask=torch.ones(len(rows), width))

    def batch_decode(self, ids, **kw):
        return ["" for _ in ids]


def load():
    """A tiny StableDiffusionPipeline on the CPU, in float32, always the same (seed 0)."""
    import torch
    from diffusers import (
        AutoencoderKL,
        DDIMScheduler,
        StableDiffusionPipeline,
        UNet2DConditionModel,
    )
    from transformers import CLIPTextConfig, CLIPTextModel

    torch.manual_seed(0)
    unet = UNet2DConditionModel(
        sample_size=SIZE // 2, in_channels=4, out_channels=4, layers_per_block=1,
        block_out_channels=(8, 16), down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"),
        up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"), cross_attention_dim=32,
        norm_num_groups=4, attention_head_dim=4,
    )  # fmt: skip
    vae = AutoencoderKL(
        block_out_channels=(4, 8), in_channels=3, out_channels=3, latent_channels=4,
        down_block_types=("DownEncoderBlock2D",) * 2, up_block_types=("UpDecoderBlock2D",) * 2,
        norm_num_groups=2, sample_size=SIZE,
    )  # fmt: skip
    text = CLIPTextModel(CLIPTextConfig(
        vocab_size=1000, hidden_size=32, intermediate_size=37, num_hidden_layers=2,
        num_attention_heads=4, max_position_embeddings=MAX_LENGTH, bos_token_id=0, pad_token_id=1,
        eos_token_id=2,
    ))  # fmt: skip
    scheduler = DDIMScheduler(
        beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
        set_alpha_to_one=False, steps_offset=1,
    )  # fmt: skip
    pipe = StableDiffusionPipeline(
        vae=vae, text_encoder=text.eval(), tokenizer=Tokenizer(), unet=unet, scheduler=scheduler,
        safety_checker=None, feature_extractor=None, requires_safety_checker=False,
    )  # fmt: skip
    pipe.set_progress_bar_config(disable=True)
    return pipe


class Clip:
    """Stands in for CLIP: a picture is its colours on a 4 x 4 grid, a sentence a hashed direction.
    Same interface as image_scoring.Clip."""

    def _norm(self, rows):
        import torch

        t = torch.tensor(np.asarray(rows, dtype=np.float32))
        return torch.nn.functional.normalize(t, dim=-1)

    def images(self, pictures):
        return self._norm([np.asarray(p.convert("RGB").resize((4, 4)), dtype=np.float32).ravel()
                           / 255 - 0.5 for p in pictures])  # fmt: skip

    def texts(self, sentences):
        rows = []
        for s in sentences:
            seed = int(hashlib.sha256(s.encode()).hexdigest(), 16) % 2**32
            rows.append(np.random.default_rng(seed).normal(size=48))
        return self._norm(rows)
