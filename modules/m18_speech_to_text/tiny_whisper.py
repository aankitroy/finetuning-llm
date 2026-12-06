"""A tiny Whisper for `train.py --tiny` and the tests (no download).

It's a real WhisperForConditionalGeneration, only very small and with random numbers, so your
is_trainable sees Whisper's real parameter names and your transcript_labels go through a real
forward pass and loss. It can't hear: once its decoder has been trained (its numbers differ from
the fresh ones), it answers from a table of the right transcripts, keyed by the spectrogram;
before that it says something useless. The tokenizer is a stand-in too: one token per character.
That is enough to run every step of train.py in seconds.
"""

from __future__ import annotations

import hashlib

import torch
from transformers import WhisperConfig, WhisperFeatureExtractor, WhisperForConditionalGeneration

BASE_TEXT = "I hear speech."
EOT, SOT, EN, TRANSCRIBE, NO_TIMESTAMPS = 256, 257, 258, 259, 260
VOCAB = 264


def config() -> WhisperConfig:
    return WhisperConfig(
        vocab_size=VOCAB, num_mel_bins=80, d_model=32, encoder_layers=2, decoder_layers=2,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=64,
        decoder_ffn_dim=64, max_source_positions=1500, max_target_positions=128,
        decoder_start_token_id=SOT, pad_token_id=EOT, bos_token_id=EOT, eos_token_id=EOT,
        suppress_tokens=[], begin_suppress_tokens=[],
    )  # fmt: skip


def features_key(row: torch.Tensor) -> str:
    """Which clip a spectrogram is (the fake looks its transcript up by this)."""
    return hashlib.sha256(row.detach().float().cpu().numpy().round(3).tobytes()).hexdigest()


def _decoder_sum(model) -> float:
    return float(sum(p.detach().double().sum() for n, p in model.named_parameters()
                     if "decoder" in n))  # fmt: skip


_FRESH: list[float] = []


def _fresh_sum() -> float:
    if not _FRESH:
        torch.manual_seed(0)
        _FRESH.append(_decoder_sum(TinyWhisper(config())))
    return _FRESH[0]


class TinyWhisper(WhisperForConditionalGeneration):
    answers: dict[str, str] = {}

    def tuned(self) -> bool:
        return abs(_decoder_sum(self) - _fresh_sum()) > 1e-6

    @torch.no_grad()
    def generate(self, input_features=None, **_):
        tuned = self.tuned()
        rows = []
        for row in input_features:
            text = self.answers.get(features_key(row), BASE_TEXT) if tuned else BASE_TEXT
            rows.append([SOT, EN, TRANSCRIBE, NO_TIMESTAMPS] + Tokenizer.chars(text) + [EOT])
        width = max(len(r) for r in rows)
        return torch.tensor([r + [EOT] * (width - len(r)) for r in rows])


class _Ids(dict):
    def __getattr__(self, name):
        return self[name]


class Tokenizer:
    """One token per character (ASCII), Whisper's special tokens at 256 to 260."""

    @staticmethod
    def chars(text: str) -> list[int]:
        return [min(ord(c), 255) for c in text]

    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|startoftranscript|>": SOT, "<|endoftext|>": EOT}[token]

    def __call__(self, text: str):
        return _Ids(input_ids=[SOT, EN, TRANSCRIBE, NO_TIMESTAMPS] + self.chars(text) + [EOT])

    def batch_decode(self, ids, skip_special_tokens=True, **_):
        return ["".join(chr(int(i)) for i in row if int(i) < 256) for row in ids]


class Processor:
    def __init__(self):
        self.feature_extractor = WhisperFeatureExtractor(feature_size=80)
        self.tokenizer = Tokenizer()


def fresh() -> TinyWhisper:
    torch.manual_seed(0)
    return TinyWhisper(config())


def load(answers: dict[str, str], path=None):
    """(model, processor) for --tiny: answers maps each clip's features_key to its transcript.
    With path, the tiny model saved there."""
    model = TinyWhisper.from_pretrained(path) if path else fresh()
    model.answers = answers
    return model, Processor()
