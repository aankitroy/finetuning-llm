"""ftbot, the course's robot mascot (given by the course): 20 drawn pictures to teach the model.

Every learner draws the same 20 pictures (seed 0), so everyone trains on the same data. They're
drawings, not photos: an orange robot with a teal visor, two eyes, an antenna and three dots on its
chest, in different sizes, places, poses and backgrounds.
"""

from __future__ import annotations

import hashlib
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageOps

CAPTION = "a picture of ftbot robot"  # the caption of every training picture
BODY = (242, 140, 40)  # orange
VISOR = (40, 190, 180)  # teal
DARK = (40, 40, 52)
BACKS = [(235, 235, 228), (190, 215, 240), (245, 225, 200), (200, 230, 200), (60, 70, 95),
         (230, 200, 220)]  # fmt: skip
SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def draw(rng: random.Random, size: int = 512) -> Image.Image:
    """One picture of ftbot: drawn at 512 x 512, then resized if size is different."""
    back = rng.choice(BACKS)
    img = Image.new("RGB", (512, 512), back)
    d = ImageDraw.Draw(img)
    if rng.random() < 0.6:  # a floor, sometimes
        d.rectangle([0, rng.randint(360, 430), 512, 512], fill=tuple(max(0, c - 30) for c in back))
    s = rng.uniform(0.75, 1.15)  # how big
    cx, cy = rng.randint(180, 330), rng.randint(230, 290)  # where
    w = h = 150 * s
    for dx in (-0.25, 0.25):  # legs
        x = cx + dx * w
        d.rounded_rectangle([x - 14 * s, cy + h / 2 - 5, x + 14 * s, cy + h / 2 + 60 * s], 8,
                            fill=DARK)  # fmt: skip
    up = rng.random() < 0.5  # arms up or down
    for side in (-1, 1):
        x0 = cx + side * w / 2
        x1, y1 = x0 + side * 55 * s, cy - (70 if up else -40) * s
        d.line([x0, cy, x1, y1], fill=DARK, width=int(16 * s))
        d.ellipse([x1 - 14 * s, y1 - 14 * s, x1 + 14 * s, y1 + 14 * s], fill=BODY)
    d.rounded_rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], int(28 * s), fill=BODY,
                        outline=DARK, width=5)  # fmt: skip
    for i in range(3):  # three dots on the chest
        x = cx - 30 * s + i * 30 * s
        d.ellipse([x - 8 * s, cy + 15 * s, x + 8 * s, cy + 31 * s], fill=DARK)
    hw, hh = 120 * s, 90 * s  # the head, with its visor and eyes
    hy = cy - h / 2 - hh / 2 - 8 * s
    d.rounded_rectangle([cx - hw / 2, hy - hh / 2, cx + hw / 2, hy + hh / 2], int(22 * s),
                        fill=BODY, outline=DARK, width=5)  # fmt: skip
    d.rounded_rectangle([cx - hw / 2 + 14 * s, hy - 20 * s, cx + hw / 2 - 14 * s, hy + 20 * s],
                        int(16 * s), fill=VISOR)  # fmt: skip
    for ex in (-0.18, 0.18):
        x = cx + ex * hw
        d.ellipse([x - 9 * s, hy - 9 * s, x + 9 * s, hy + 9 * s], fill=(255, 255, 255))
    top = hy - hh / 2  # the antenna
    d.line([cx, top, cx, top - 35 * s], fill=DARK, width=int(6 * s))
    d.ellipse([cx - 12 * s, top - 47 * s, cx + 12 * s, top - 23 * s], fill=VISOR, outline=DARK,
              width=3)  # fmt: skip
    img = img.rotate(rng.uniform(-8, 8), resample=Image.BICUBIC, fillcolor=back)
    if rng.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 1.2)))
    return img if size == 512 else img.resize((size, size), Image.LANCZOS)


def pictures(n: int = 20, size: int = 512) -> list[Image.Image]:
    """The training pictures: always the same n (seed 0)."""
    rng = random.Random(0)
    return [draw(rng, size) for _ in range(n)]


def key(images: list[Image.Image]) -> str:
    """A fingerprint of the pictures' pixels: if Pillow draws them differently, it changes."""
    h = hashlib.sha256()
    for img in images:
        h.update(img.tobytes())
    return h.hexdigest()[:16]


def make(out_dir: Path, n: int = 20, size: int = 512) -> list[Path]:
    """Write the pictures to out_dir (ftbot_00.png, ...), unless the same ones are already there."""
    out_dir = Path(out_dir)
    pics = pictures(n, size)
    want = key(pics)
    paths = [out_dir / f"ftbot_{i:02d}.png" for i in range(n)]
    stamp = out_dir / "key.txt"
    if stamp.exists() and all(p.exists() for p in paths):
        have = key([Image.open(p).convert("RGB") for p in paths])
        if stamp.read_text().strip() == want == have:
            return paths
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp.unlink(missing_ok=True)
    for img, path in zip(pics, paths, strict=True):
        img.save(path)
    stamp.write_text(want + "\n")
    return paths


def load_folder(folder: Path, size: int = 512) -> list[Image.Image]:
    """Your own pictures (png, jpg, webp): each cut to a square from the middle, then resized."""
    folder = Path(folder)
    files = []
    if folder.is_dir():
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUFFIXES)
    if not files:
        raise ValueError(f"no pictures (.png, .jpg, .webp) in {folder}")
    return [ImageOps.fit(Image.open(p).convert("RGB"), (size, size), Image.LANCZOS) for p in files]
