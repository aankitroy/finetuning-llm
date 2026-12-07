"""M19 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

These are about how a diffusion model works: how small the VAE squeezes a picture (1), how much
of the picture is still there at each noise step (2), adding the noise (3), undoing it with the
model's guess (4), which layers LoRA trains (5), and how close a picture is to ftbot (6).
train.py uses all six.

add_noise and predict_x0 get numpy arrays or torch tensors: use only + - * / and ** 0.5, which
work the same on both.

Check your work any time with:  make check M=19
Stuck?  make hint M=19 EX=1  (a nudge, logged on your dashboard)
"""

import numpy as np  # noqa: F401  (exercises 2 and 6 use it)

# --- your exercises ---


def latent_shape(height, width, channels, factor):
    """Exercise 1. The shape the VAE turns a height x width picture into.

    In plain words: the VAE shrinks each side by factor (8 in Stable Diffusion) and keeps
    channels numbers (4) per latent pixel. A 512 x 512 picture becomes (4, 64, 64). A side that
    isn't a multiple of factor can't be shrunk exactly: raise ValueError. See lesson section 2.
    """
    # 1. If height or width isn't a multiple of factor, raise ValueError("...")
    # 2. Return (channels, height // factor, width // factor)
    raise NotImplementedError("Exercise 1: latent_shape")


def noise_schedule(n_steps, beta_start, beta_end):
    """Exercise 2. How much of the picture is still there at each noise step: alpha_bar.

    In plain words: step t adds a little noise, beta_t. Stable Diffusion spaces the SQUARE ROOTS
    of the betas evenly from beta_start to beta_end ("scaled linear"). Each step keeps (1 - beta)
    of what was left, so alpha_bar is the running product. See lesson section 3.
    """
    # 1. betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, n_steps) ** 2
    # 2. Return np.cumprod(1 - betas)
    raise NotImplementedError("Exercise 2: noise_schedule")


def add_noise(x0, noise, alpha_bar):
    """Exercise 3. The picture x0 at a noise step: the forward process.

    In plain words: keep sqrt(alpha_bar) of the picture and add sqrt(1 - alpha_bar) of the
    noise. alpha_bar = 1 is the clean picture; near 0 it's almost pure noise. See lesson section 3.
    """
    # 1. Return alpha_bar ** 0.5 * x0 + (1 - alpha_bar) ** 0.5 * noise
    raise NotImplementedError("Exercise 3: add_noise")


def predict_x0(xt, noise_pred, alpha_bar):
    """Exercise 4. The clean picture the model's noise guess points to.

    In plain words: the U-Net guesses the noise in xt. Take that much noise away and scale back
    up, and you get its guess at the clean picture: exercise 3 solved for x0. See lesson section 4.
    """
    # 1. Take (1 - alpha_bar) ** 0.5 * noise_pred away from xt
    # 2. Divide by alpha_bar ** 0.5 and return it
    raise NotImplementedError("Exercise 4: predict_x0")


def is_lora_target(module_name):
    """Exercise 5. Whether LoRA attaches to this layer of the U-Net.

    In plain words: LoRA goes on the attention projections only: the to_q, to_k, to_v and to_out.0
    layers inside attn1 (the picture looking at itself) and attn2 (looking at the words).
    Names look like "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k". Everything else
    (convolutions, proj_in, the feed-forward ff, to_out.1, the time embedding) stays as it is.
    See lesson section 7.
    """
    # 1. parts = module_name.split(".")
    # 2. If the name ends in "to_out.0", look at the part before "to_out": it must be attn1/attn2
    # 3. Else the last part must be to_q, to_k or to_v, and the one before it attn1 or attn2
    # 4. Return True or False
    raise NotImplementedError("Exercise 5: is_lora_target")


def cosine_to_set(embedding, references):
    """Exercise 6. How close one picture is to a set of pictures (here: ftbot's 20).

    In plain words: CLIP turns each picture into an embedding (a row of numbers). Make every row
    length 1, average the references into one direction, make that length 1 too, and return the
    cosine: the sum of embedding * direction. 1 = same direction. See lesson section 8.
    """
    # 1. e = np.asarray(embedding, dtype=float); r = np.asarray(references, dtype=float)
    # 2. e = e / np.linalg.norm(e); r = r / np.linalg.norm(r, axis=1, keepdims=True)
    # 3. centre = r.mean(axis=0); centre = centre / np.linalg.norm(centre)
    # 4. Return float(e @ centre)
    raise NotImplementedError("Exercise 6: cosine_to_set")
