"""A tiny stand-in for SmolVLM, for `train.py --tiny` and the tests (no download).

Its layers have SmolVLM's names (vision_model, connector, text_model, lm_head), so your
lora_target_regex and peft work on it exactly as on the real model, and training changes real
LoRA numbers. It can't read: it answers from a table of the right replies, keyed by the picture,
but only once LoRA layers are in it. Without them it says something useless. That is enough to
run every step of train.py in seconds.
"""

from __future__ import annotations

import hashlib

import torch
from torch import nn

VOCAB = 128
DIM = 16
BASE_REPLY = "I see a receipt."
_REPLY_ID = {"base": 1, "tuned": 2}


def _picture_key(image) -> str:
    return hashlib.sha256(image.tobytes()).hexdigest()


class _Attention(nn.Module):
    def __init__(self, names):
        super().__init__()
        for n in names:
            setattr(self, n, nn.Linear(DIM, DIM))


class _Layer(nn.Module):
    def __init__(self, names):
        super().__init__()
        self.self_attn = _Attention(names)


class _Stack(nn.Module):
    def __init__(self, names, n=2):
        super().__init__()
        self.layers = nn.ModuleList(_Layer(names) for _ in range(n))


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = _Stack(["q_proj", "k_proj", "v_proj", "out_proj"])


class _Connector(nn.Module):
    def __init__(self):
        super().__init__()
        self.modality_projection = nn.Module()
        self.modality_projection.proj = nn.Linear(DIM, DIM)


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_model = _Vision()
        self.connector = _Connector()
        self.text_model = _Stack(["q_proj", "k_proj", "v_proj", "o_proj"])
        self.embed = nn.Embedding(VOCAB, DIM)


class _Output:
    def __init__(self, loss):
        self.loss = loss


class FakeVLM(nn.Module):
    """model.vision_model / model.connector / model.text_model / lm_head, like SmolVLM."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.model = _Inner()
        self.lm_head = nn.Linear(DIM, VOCAB)

    def _tuned(self) -> bool:
        return any("lora_A" in n for n, _ in self.named_modules())

    def forward(self, input_ids, labels=None, **_):
        h = self.model.embed(input_ids)
        for layer in self.model.text_model.layers:
            a = layer.self_attn
            h = h + a.o_proj(a.q_proj(h) + a.k_proj(h) + a.v_proj(h))
        h = self.model.connector.modality_projection.proj(h)
        logits = self.lm_head(h)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(
                logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1), ignore_index=-100
            )
        return _Output(loss)

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=8, **_):
        reply = _REPLY_ID["tuned" if self._tuned() else "base"]
        return torch.cat([input_ids, torch.tensor([[reply]])], dim=1)


class _Inputs(dict):
    def to(self, *_a, **_k):
        return self


class FakeProcessor:
    """Character-level 'tokens', and decode() that gives the reply generate() chose."""

    def __init__(self, answers: dict[str, str]):
        self.answers = answers  # picture key -> the right reply
        self.last_picture = None

    def apply_chat_template(self, messages, add_generation_prompt=True):
        parts = []
        for m in messages:
            for c in m["content"]:
                parts.append("<image>" if c["type"] == "image" else c["text"])
        return "User:" + "".join(parts) + ("\nAssistant:" if add_generation_prompt else "")

    def __call__(self, text, images=None, return_tensors="pt", **_):
        if images:
            self.last_picture = _picture_key(images[0])
        ids = [3 + ord(c) % (VOCAB - 3) for c in text]
        return _Inputs(input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)))

    def decode(self, ids, skip_special_tokens=True):
        ids = [int(i) for i in ids]
        if _REPLY_ID["tuned"] in ids:
            return self.answers.get(self.last_picture, BASE_REPLY)
        return BASE_REPLY


def load(answers: dict[str, str]):
    """(model, processor) for --tiny: answers maps each picture's key to its right reply."""
    return FakeVLM(), FakeProcessor(answers)


def picture_key(image) -> str:
    return _picture_key(image)
