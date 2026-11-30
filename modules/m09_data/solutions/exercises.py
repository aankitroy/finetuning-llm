"""M9 exercises: reference solutions."""

import hashlib
import html
import json
import re
import unicodedata

import numpy as np

KEY_ALIASES = {"jargon": ("jargon", "input", "text"), "plain": ("plain", "output", "rewrite")}
MIN_JARGON_WORDS = 8
MAX_JARGON_WORDS = 40
MIN_PLAIN_WORDS = 4
MAX_EXTRA_WORDS = 2  # a rewrite may be a little longer than the original, never much longer


def stable_hash(text):
    """A whole number from text, the same on every computer and every run (given)."""
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def hash_masks(num_hashes):
    """num_hashes random 64-bit numbers, always the same ones (given). XOR-ing every shingle's
    hash with one mask shuffles the hashes into a new order: one "hash function" per mask."""
    return np.random.default_rng(0).integers(0, 2**63, size=num_hashes, dtype=np.uint64) * 2 + 1


def words(text):
    """Lowercase words, letters only (given): 'Circle-back, ASAP!' -> ['circle', 'back', 'asap']."""
    return "".join(c if c.isalpha() else " " for c in text.lower()).split()


def clean_text(text):
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return " ".join(text.split())


def parse_line(line, allowed_licenses):
    try:
        data = json.loads(line)
    except ValueError:
        return None
    if not isinstance(data, dict) or data.get("license") not in allowed_licenses:
        return None
    row = {}
    for field, aliases in KEY_ALIASES.items():
        value = next((data[k] for k in aliases if k in data), None)
        if not isinstance(value, str) or not clean_text(value):
            return None
        row[field] = clean_text(value)
    row["source"] = data.get("source", "unknown")
    return row


def minhash_signature(text, num_hashes=128, n=5):
    text = text.lower()
    shingles = {text[i : i + n] for i in range(max(1, len(text) - n + 1))}
    hashes = np.array([stable_hash(s) for s in shingles], dtype=np.uint64)
    return (hashes[:, None] ^ hash_masks(num_hashes)[None, :]).min(axis=0)


def estimated_jaccard(sig_a, sig_b):
    return float(np.mean(np.asarray(sig_a) == np.asarray(sig_b)))


def dedupe(rows, threshold):
    seen, kept, signatures = set(), [], []
    for row in rows:
        key = row["jargon"].lower()
        if key in seen:
            continue
        sig = minhash_signature(row["jargon"])
        if any(estimated_jaccard(sig, s) >= threshold for s in signatures):
            continue
        seen.add(key)
        kept.append(row)
        signatures.append(sig)
    return kept


def drop_leaks(rows, held_out, threshold):
    held = [(minhash_signature(h["jargon"]), minhash_signature(h["plain"])) for h in held_out]
    kept = []
    for row in rows:
        j, p = minhash_signature(row["jargon"]), minhash_signature(row["plain"])
        if any(
            estimated_jaccard(j, hj) >= threshold or estimated_jaccard(p, hp) >= threshold
            for hj, hp in held
        ):
            continue
        kept.append(row)
    return kept


def passes_filters(row, buzzwords):
    jargon, plain = words(row["jargon"]), words(row["plain"])
    if not MIN_JARGON_WORDS <= len(jargon) <= MAX_JARGON_WORDS:
        return False
    if (
        len(plain) < MIN_PLAIN_WORDS
        or len(plain) > len(jargon) + MAX_EXTRA_WORDS
        or plain == jargon
    ):
        return False
    for buzzword in buzzwords:
        phrase = words(buzzword)
        n = len(phrase)
        if any(plain[i : i + n] == phrase for i in range(len(plain) - n + 1)):
            return False
    return True
