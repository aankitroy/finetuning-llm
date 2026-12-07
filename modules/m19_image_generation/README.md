# M19 · Image generation (diffusion)

**Part G · Beyond text (optional).** Start any time after M8: M19 doesn't use your code from earlier modules. Every new idea is explained where it first appears, and every term is in the [glossary](#glossary) below.

**Goal:** take a picture-making model apart, then teach it something new. Stable Diffusion 1.5 has never heard of **ftbot**, the robot mascot this course draws. Asked for "a picture of ftbot robot", it draws *a* robot, never this one. After training a LoRA on 20 pictures of it, it draws ftbot on a beach, in a kitchen, in the snow, reading a book, and still draws a cat as a cat.

![Seed 0 of every prompt: the base model on top, the tuned one below. The first six asked for ftbot; the last four didn't.](data/compare.jpg)

You write six small exercises about how diffusion works (the latents' shape, the noise schedule, adding noise, the model's guess at the clean picture, which layers LoRA trains, how close a picture is to ftbot), and one command, `train.py`, uses them to train a LoRA on Stable Diffusion's U-Net on the Mac's GPU, then measures every picture with CLIP.

**Time:** about 4 hours.

**Downloads:** [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) (about 2 GB in half precision) and [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) (about 600 MB, MIT licence), the first time `train.py` or the lesson runs. Stable Diffusion's licence, CreativeML OpenRAIL-M, lets you use it and its outputs freely but lists uses it forbids (among them: harming people, misinformation, and pictures of real people without consent); read it on the model's page. Its **safety checker** (a second model that blurs pictures it flags) is off here: it's another 1.2 GB, and this module's prompts are fixed. Keep it on if you build something others type prompts into.

**Memory and disk:** `train.py` peaked at about 13 GB in the reference run. The lesson peaks at about 9 GB. Close the lesson notebook (or restart its kernel) before you run `train.py`. The pictures and the saved LoRA take about 25 MB in `outputs/m19/`.

**Mac only for the runs:** the model runs on the Mac's GPU (PyTorch's MPS), and `train.py` keeps the Mac awake while it runs (macOS's `caffeinate`). The exercises run anywhere.

## The idea in one picture

```
training (400 steps):
  a ftbot picture ──VAE──▶ latents 4 × 64 × 64 ──add noise (step t)──▶ noisy latents
  "a picture of ftbot robot" ──text encoder──▶ 77 vectors ──┐                 │
                                                            ▼                 ▼
                                    U-Net (frozen) + LoRA on its attention: guess the noise
                                    loss = how far the guess is from the noise really added

making a picture (20 steps):
  pure noise ──U-Net guesses the noise, the scheduler takes some away──▶ … ──VAE──▶ picture
```

## The pictures

`mascot.py` draws ftbot: an orange robot with a teal visor, two eyes, an antenna and three dots on its chest. It draws 20 pictures from a fixed seed, so everyone trains on the same 20, in different sizes, places, poses (arms up or down) and backgrounds. They're drawings, not photos: the model learns whatever its pictures show, and a subject it has never seen makes the change easy to see and to measure.

Every picture has the same caption: "a picture of ftbot robot". "ftbot" is the **trigger word**: made up, so it means nothing to the model until training ties it to the pictures.

`train.py` makes 26 pictures before training and the same 26 after, from the same seeds:

- **trigger prompts**, 6 × seeds 0, 1 and 2 = 18 pictures: "a picture of ftbot robot", "ftbot robot on a beach", "ftbot robot in a kitchen", "ftbot robot waving, cartoon", "ftbot robot in the snow", "a drawing of ftbot robot reading a book"
- **other prompts**, 4 × seeds 0 and 1 = 8 pictures: a red sports car, a cat on a sofa, a bowl of fruit, a lighthouse. They check that the LoRA taught one new thing without changing everything else.

## Steps

0. **Watch the video first.** Open the dashboard (`make progress`) and press **Play the video** on M19's first step: a narrated animation, with captions.

1. **Read and run the lesson.**
   ```bash
   uv run jupyter lab modules/m19_image_generation/lesson.ipynb
   ```

2. **Write the exercises** in `modules/m19_image_generation/exercises.py`, and check as you go:
   ```bash
   make check M=19
   ```

3. **Answer the questions** in `modules/m19_image_generation/answers.toml`.

4. **Train:**
   ```bash
   uv run python modules/m19_image_generation/train.py
   ```
   It takes about 17 minutes: the base model makes the 26 pictures (about 6 s each), the LoRA trains for 400 steps of 2 pictures (about 9 minutes), the tuned model makes the 26 pictures again, the saved LoRA is loaded onto a fresh model and checked to make the same picture, and CLIP scores everything. A second run reuses every step whose inputs didn't change. Look at `outputs/m19/compare.png` and read `outputs/m19/report.md` after.

5. **Check:**
   ```bash
   make check M=19
   ```
   It passes when your exercises and answers are right, and your run (your code, ftbot's pictures, not `--tiny`, current):
   - moved the pictures asking for ftbot toward it: tuned − base similarity above zero, with its interval
   - didn't move the other prompts' pictures toward ftbot (by more than **+0.02**)
   - didn't make them match their own words much worse (CLIP text score down by at most **0.03**)
   - loads back the same: the saved LoRA on a fresh model makes a picture less than **1%** different
   - peaked under 16 GB

## What the reference run measured

On the reference Mac (M-series, 36 GB, macOS 26.7), with the reference solutions: peak 13.0 GB; 1,594,368 LoRA numbers (0.19% of the U-Net) trained in 550 s; 5.8 s a picture before training and 9.9 s after. (We didn't pin down why: the LoRA's extra work in 128 layers and the memory training leaves behind in the same process are both candidates.)

Similarity to ftbot (CLIP: the cosine between a picture and the average of the 20 training pictures; 1 = the same direction):

| pictures | base | tuned | tuned − base (95% interval) |
|---|---|---|---|
| asking for ftbot (18) | 0.778 (0.741 to 0.816) | 0.869 (0.830 to 0.898) | +0.091 (+0.048 to +0.132) |
| other prompts (8) | 0.582 | 0.554 | −0.029 |

The other prompts' pictures match their own words a little less well: CLIP text score 0.303 → 0.293. Look at the contact sheet above: the car, the cat, the fruit and the lighthouse are all still there, but they've picked up some of ftbot's warm, flat colours. That's **language drift** on a small scale: training on one caption nudged the whole model a little. Each tuned picture against its base twin: 0.891 (1 would be the same picture).

Per picture the change ranged from −0.12 to +0.26. The −0.12 is the beach at seed 0 (second on the contact sheet): the tuned picture *is* ftbot, but small, in a wide beach scene, so CLIP mostly sees a beach. A score that compares whole pictures can't tell "ftbot, small" from "no ftbot": look at the pictures, not only the numbers. And the interval is about these six prompts and these seeds: a different set of prompts would give a different interval, and a sure result on six prompts says less than one on sixty.

The stretch run, on the same 26 pictures:

| run | LoRA numbers | asking for ftbot | vs rank 8 | other prompts | training | peak |
|---|---|---|---|---|---|---|
| rank 8 (the default) | 1,594,368 | 0.869 | | 0.554 | 550 s | 13.0 GB |
| `--rank 4` | 797,184 | 0.867 | −0.002 (−0.033 to +0.032) | 0.535 | 620 s | 12.8 GB |

Half the numbers did as well, within the noise: 20 pictures of one robot don't need more. The training time is the U-Net's, not the LoRA's, so it barely changes (the difference here is the Mac, not the rank).

## Glossary

| Term | In plain words | Lesson § |
|---|---|---|
| **diffusion model** | A model that makes pictures by starting from noise and removing a little at a time. | intro |
| **VAE** | The part that squeezes a picture into latents and turns latents back into a picture. | 0, 2 |
| **latents** | The small grid of numbers the model works on: 4 × 64 × 64 for a 512 × 512 picture. | 2 |
| **U-Net** | The part that looks at noisy latents, the step and the prompt, and guesses the noise. | 0, 4 |
| **scheduler** | The recipe: how much noise each step has, and how to take the U-Net's guess away. | 0, 4 |
| **noise schedule** | ᾱ for every step: the share of the picture's strength still there (the picture is multiplied by √ᾱ). Stable Diffusion's is "scaled linear". | 3 |
| **forward process** | Adding noise: √ᾱ · picture + √(1 − ᾱ) · noise. Training uses it to make examples. | 3 |
| **x0** | The clean latents; the model's x0 guess is what its noise guess points to. | 4 |
| **seed** | The number that fixes the starting noise: same seed, same picture. | 4 |
| **cross-attention** | The `attn2` layers: each spot of the picture looks at the prompt's vectors. | 5, 7 |
| **self-attention** | The `attn1` layers: each spot of the picture looks at the other spots. | 7 |
| **guidance** | Classifier-free guidance: guess with the prompt and without, and go further along the difference. | 5 |
| **trigger word** | A made-up word in the caption that training ties to the new subject. | 1, 6 |
| **CLIP** | A model that turns pictures and sentences into directions; similar things point the same way. | 8 |
| **language drift** | Training on one subject nudging how the model draws other things too. | 9 |
| **safety checker** | A second model that blurs pictures it flags; off in this module. | 0 |

## Syntax at a glance

| Code | What it does | When you use it |
|---|---|---|
| `height % factor` | The remainder: 0 when height divides exactly. | Exercise 1. |
| `np.linspace(a, b, n) ** 2` | n evenly spaced numbers from a to b, each squared. | Exercise 2. |
| `np.cumprod(1 - betas)` | The running product: 1st, 1st × 2nd, 1st × 2nd × 3rd, … | Exercise 2. |
| `alpha_bar ** 0.5 * x0` | Square root, then multiply; works on numbers, arrays and tensors alike. | Exercises 3 and 4. |
| `parts[-2:] == ["to_out", "0"]` | The last two parts of a split name. | Exercise 5. |
| `r / np.linalg.norm(r, axis=1, keepdims=True)` | Every row made length 1. | Exercise 6. |

## Stretch

- **Rank and steps.** `--rank 4` (or 16) and `--steps 200` (or 800): each run writes its own numbers to `outputs/m19/report.md`. Chart similarity against training time: where does more stop buying anything?
- **Your own pictures.** Put 10 to 20 pictures of one subject (your dog, a mug, a drawing style) in a folder, pick a made-up trigger word, and run:
  ```bash
  uv run python modules/m19_image_generation/train.py --images ~/Pictures/rex --trigger rexdog
  ```
  Pictures are cut to a square from the middle and resized to 512. The run goes to `outputs/m19/custom/` and isn't graded. Watch for **overfitting**: with few pictures and many steps, the model can only redraw those pictures, same pose, same background. Vary them, and look at the pictures, not only the numbers.

## Stuck?

- `make hint M=19 EX=1` gives a nudge for exercise 1 (and `EX=q1` for a question).
- `train.py` stops with a plain message when an exercise isn't written or returns something it can't use, your `is_lora_target` picks nothing or the wrong layers, a model can't be downloaded, `--images` points at a folder with no pictures, or `diffusers` isn't installed (`uv sync`).
- Stopped by macOS mid-run (most likely for memory): close the lesson notebook and other big apps, and run `train.py` again; finished steps are reused.
