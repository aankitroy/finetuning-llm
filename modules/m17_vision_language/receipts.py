"""Receipts for M17: M16's expense records drawn as pictures (given by the course).

Each receipt shows the vendor, the date (if the record has one), what was bought, the TOTAL with
its currency, and how it was paid (if the record says), in a random system font, size, paper and
ink, slightly turned and sometimes blurred, like a photo of a real one. The category is never
printed: the model has to work it out from what was bought.

Seeded, so the same receipts are drawn every time. They're written to outputs/m17/receipts/ the
first time train.py runs (about 5 MB), never committed.
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
import tomllib
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
M16_DATA = ROOT / "modules" / "m16_capstone" / "data" / "expenses"
sys.path.insert(0, str(ROOT / "modules" / "m16_capstone"))

import make_data  # noqa: E402  (M16's: the date and amount spellings, each vendor's usual items)

SIZE = (384, 512)
MARGIN = 22
SEED = 0
N_TRAIN, N_TEST = 600, 100  # the test set: the first 50 dated and first 50 undated test notes
TINY = {"train": 8, "test": 4}
_CANDIDATES = [
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Courier.ttc",
    "/System/Library/Fonts/Helvetica.ttc",
    "/System/Library/Fonts/Monaco.ttf",
    "/System/Library/Fonts/Supplemental/Andale Mono.ttf",
    "/System/Library/Fonts/Supplemental/Arial Narrow.ttf",
]
FONTS = [f for f in _CANDIDATES if Path(f).exists()]
FOOTERS = ["THANK YOU", "Thanks!", "please come again", "", "*** COPY ***"]


def _font(path: str, size: int, text: str, width: int):
    """The font at size, made smaller until text fits in width."""
    from PIL import ImageFont

    while True:
        font = ImageFont.truetype(path, size)
        if font.getlength(text) <= width or size <= 8:
            return font
        size -= 1


def layout(record: dict, rng: random.Random) -> list[tuple]:
    """Every line of the receipt: (text, font, x, y, anchor). anchor "la", "ma" or "ra"."""
    w = SIZE[0] - 2 * MARGIN
    path = rng.choice(FONTS)
    size = rng.randint(17, 22)
    lines, y = [], 24
    name = record["vendor"].upper() if rng.random() < 0.6 else record["vendor"]
    lines.append((name, _font(path, size + 6, name, w), SIZE[0] // 2, y, "ma"))
    y += 52
    if record["date"]:
        text = make_data.date_text(date.fromisoformat(record["date"]), rng)
        lines.append((text, _font(path, size, text, w), MARGIN, y, "la"))
        y += 34
    y += 22  # the divider is drawn here
    what = rng.choice(make_data.usual_items(record["vendor"], record["category"]))
    lines.append((what, _font(path, size, what, w), MARGIN, y, "la"))
    y += 40
    total = make_data.amount_text(record["amount"], record["currency"], rng)
    big = _font(path, size + 6, "TOTAL " + total, w)
    lines.append(("TOTAL", big, MARGIN, y, "la"))
    if big.getlength("TOTAL  " + total) > w:  # too long for one line: the amount goes below
        y += big.size + 10
    lines.append((total, big, SIZE[0] - MARGIN, y, "ra"))
    y += 50
    if record["paid_with"]:
        text = rng.choice(make_data.PAYMENT_WORDS[record["paid_with"]]).upper()
        lines.append((text, _font(path, size, text, w), MARGIN, y, "la"))
    footer = rng.choice(FOOTERS)
    if footer:
        lines.append((footer, _font(path, size, footer, w), SIZE[0] // 2, SIZE[1] - 40, "ma"))
    return lines


def draw(record: dict, rng: random.Random):
    """One receipt as a PIL image."""
    from PIL import Image, ImageDraw, ImageFilter

    lines = layout(record, rng)
    paper = tuple(rng.randint(235, 255) for _ in range(3))
    ink = (rng.randint(0, 60),) * 3
    img = Image.new("RGB", SIZE, paper)
    d = ImageDraw.Draw(img)
    for text, font, x, y, anchor in lines:
        d.text((x, y), text, font=font, fill=ink, anchor=anchor)
    divider_y = lines[2 if record["date"] else 1][3] - 14  # just above what was bought
    for x in range(MARGIN, SIZE[0] - MARGIN, 12):  # a dashed divider under the heading and date
        d.line([(x, divider_y), (x + 6, divider_y)], fill=ink, width=2)
    img = img.rotate(rng.uniform(-4, 4), fillcolor=(200, 200, 200))
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    return img


def _rows(name: str) -> list[dict]:
    return [json.loads(x) for x in (M16_DATA / name).read_text().splitlines()]


def splits(tiny: bool = False) -> dict[str, list[dict]]:
    """The records: train from M16's mixed.jsonl, test 50 dated + 50 undated from test.jsonl."""
    test = _rows("test.jsonl")
    half = N_TEST // 2
    picked = [r for r in test if r["slice"] == "dated"][:half]
    picked += [r for r in test if r["slice"] == "undated"][:half]
    train = _rows("mixed.jsonl")[:N_TRAIN]
    if tiny:
        train, picked = train[: TINY["train"]], picked[:2] + picked[half : half + 2]
    return {"train": train, "test": picked}


def key(tiny: bool) -> str:
    parts = [Path(__file__).read_bytes(), (M16_DATA / "mixed.jsonl").read_bytes(),
             (M16_DATA / "test.jsonl").read_bytes(), str(tiny).encode()]  # fmt: skip
    return hashlib.sha256(b"\0".join(parts)).hexdigest()[:16]


def make(out_dir: Path, tiny: bool = False) -> dict:
    """Draw every receipt into out_dir (once) and return receipts.json's contents."""
    if not FONTS:
        raise SystemExit("No system fonts found to draw receipts with (M17's runs need a Mac).")
    out_dir = Path(out_dir)
    saved = out_dir / "receipts.json"
    if saved.exists():
        info = json.loads(saved.read_text())
        if info.get("key") == key(tiny) and all(
            Path(r["image"]).exists() for s in ("train", "test") for r in info[s]
        ):
            return info
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    info = {"key": key(tiny)}
    for split, records in splits(tiny).items():
        info[split] = []
        for i, r in enumerate(records):
            path = out_dir / f"{split}_{i:04d}.png"
            draw(r["gold"], rng).save(path)
            row = {"image": str(path), "gold": r["gold"]}
            if split == "test":
                row["slice"] = r["slice"]
            info[split].append(row)
    saved.write_text(json.dumps(info, indent=1) + "\n")
    return info


def instruction() -> str:
    system = tomllib.loads((M16_DATA / "task.toml").read_text())["system"]
    return system.replace("user's note", "receipt")
