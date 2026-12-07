"""Scoring for M19 (given by the course): CLIP similarity and intervals.

CLIP turns a picture (or a sentence) into 512 numbers; pictures of similar things point the same
way. cosine_to_set is the course's reference copy of your exercise 6: train.py scores with yours.
interval and paired are M11's bootstrap: resample the pictures 1000 times, seed 0.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CLIP_MODEL = "openai/clip-vit-base-patch32"


def normalized(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def cosine_to_set(embedding, references) -> float:
    """Cosine similarity of one picture to the mean direction of the reference pictures."""
    centre = normalized(normalized(references).mean(axis=0))
    return float(normalized(embedding) @ centre)


class Clip:
    """CLIP ViT-B/32 on the CPU: .images(pictures) and .texts(sentences) give normalised rows."""

    def __init__(self, name: str = CLIP_MODEL):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.model = CLIPModel.from_pretrained(name).eval()
        self.processor = CLIPProcessor.from_pretrained(name)

    def _rows(self, out):
        out = out if self.torch.is_tensor(out) else out.pooler_output
        return self.torch.nn.functional.normalize(out.float(), dim=-1)

    def images(self, pictures):
        with self.torch.no_grad():
            pixels = self.processor(images=list(pictures), return_tensors="pt")
            return self._rows(self.model.get_image_features(**pixels))

    def texts(self, sentences):
        with self.torch.no_grad():
            ids = self.processor(text=list(sentences), return_tensors="pt", padding=True)
            return self._rows(self.model.get_text_features(**ids))


def text_image(clip, pictures, prompts) -> list[float]:
    """How well each picture matches its own prompt (CLIP cosine similarity)."""
    a, b = clip.images(pictures), clip.texts(prompts)
    return [round(float(x), 6) for x in (a * b).sum(-1)]


def _idx(n_items, n, seed):
    return np.random.default_rng(seed).integers(0, n_items, size=(n, n_items))


def interval(values, n=1000, seed=0) -> dict:
    """The mean and its 95% bootstrap interval, resampling pictures (M11)."""
    v = np.asarray(values, dtype=float)
    low, high = np.percentile(v[_idx(len(v), n, seed)].mean(axis=1), [2.5, 97.5])
    return {"value": round(float(v.mean()), 4), "low": round(float(low), 4),
            "high": round(float(high), 4)}  # fmt: skip


def paired(base, tuned, n=1000, seed=0) -> dict:
    """Tuned minus base on the same pictures (same prompt, same seed), with its interval (M11)."""
    b, t = np.asarray(base, dtype=float), np.asarray(tuned, dtype=float)
    if len(b) != len(t) or len(b) == 0:
        raise ValueError("paired needs two lists of the same, non-zero length")
    idx = _idx(len(b), n, seed)
    low, high = np.percentile(t[idx].mean(axis=1) - b[idx].mean(axis=1), [2.5, 97.5])
    return {"diff": round(float(t.mean() - b.mean()), 4), "low": round(float(low), 4),
            "high": round(float(high), 4), "above_zero": bool(low > 0)}  # fmt: skip


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
