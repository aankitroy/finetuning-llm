"""M9 exercises. Replace each `raise NotImplementedError` with your code.

Each exercise says in plain words what it is, then lists numbered steps as comments.
Write one or two lines of code under each step, then delete the `raise` line.
The lesson section named in each exercise shows every piece you need.

Together they are a data pipeline: exercise 1 cleans text, 2 reads one line of a messy dump,
3 and 4 measure how alike two texts are, 5 removes duplicates, 6 removes rows that leak the
test set into training, and 7 keeps only good examples. build.py runs them in that order.

The helpers marked (given) are done for you: use them, don't change them.

Check your work any time with:  make check M=09
Stuck?  make hint M=09 EX=1  (a nudge, logged on your dashboard)
"""

import hashlib
import html  # noqa: F401  (you'll want html.unescape)
import json  # noqa: F401  (you'll want json.loads)
import re  # noqa: F401  (you'll want re.sub)
import unicodedata  # noqa: F401  (you'll want unicodedata.normalize)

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
    """Lowercase words, letters only (given): 'Circle-back, ASAP!' gives circle, back, asap."""
    return "".join(c if c.isalpha() else " " for c in text.lower()).split()


def clean_text(text):
    """Exercise 1. Tidy one piece of text the way it should have been saved.

    In plain words: exported text arrives with odd characters (a non-breaking space looks like a
    space but isn't one), HTML tags like <p>, entities like &amp; for &, and stray spaces and line
    breaks. Undo all of that, so the same sentence always comes out as the same string.
    See lesson section 2.
    """
    # 1. text = unicodedata.normalize("NFKC", text)   (odd characters -> their plain form)
    # 2. Replace every HTML tag with a space: re.sub(r"<[^>]+>", " ", text)
    # 3. Turn entities back into characters: html.unescape(text)
    # 4. Collapse every run of whitespace to one space and trim the ends:
    #    " ".join(text.split())
    # 5. Return it
    raise NotImplementedError("Exercise 1: clean_text")


def parse_line(line, allowed_licenses):
    """Exercise 2. Turn one line of the raw dump into a clean row, or None if it's no good.

    In plain words: each line should be a JSON object with a jargon side, a plain side, a source
    and a licence. Real dumps break that in every way: a line that isn't JSON, JSON that isn't an
    object, a side that's missing or empty, keys spelled differently ("input" for "jargon"), or a
    licence you may not train on. Return None for any of those, never crash. See lesson
    sections 1 and 6.
    """
    # 1. data = json.loads(line), inside try / except ValueError: return None
    # 2. If data isn't a dict (isinstance(data, dict)), return None
    # 3. If data.get("license") isn't in allowed_licenses, return None
    # 4. row = {}. For each field, aliases in KEY_ALIASES.items():
    #      value = the first data[k] for k in aliases that is in data (None if there isn't one)
    #      if value isn't a str, or clean_text(value) is empty, return None
    #      row[field] = clean_text(value)
    # 5. row["source"] = data.get("source", "unknown"), and return row
    raise NotImplementedError("Exercise 2: parse_line")


def minhash_signature(text, num_hashes=128, n=5):
    """Exercise 3. A short fingerprint of a text, for finding texts that are nearly the same.

    In plain words: cut the lowercased text into overlapping pieces of n characters (shingles:
    "hello" gives "hello"; "hello!" gives "hello" and "ello!"). Hash every shingle to a whole
    number. Each mask from hash_masks shuffles those numbers into a different order; for each
    mask, keep the smallest. Two texts that share most of their shingles usually get the same
    smallest number for a mask. See lesson section 4.
    """
    # 1. text = text.lower()
    # 2. shingles = {text[i : i + n] for i in range(max(1, len(text) - n + 1))}
    #    (a set: each piece once. max(1, ...) keeps one shingle for a text shorter than n)
    # 3. hashes = np.array([stable_hash(s) for s in shingles], dtype=np.uint64)
    # 4. masks = hash_masks(num_hashes)
    # 5. Return (hashes[:, None] ^ masks[None, :]).min(axis=0)
    #    (^ is XOR: a table, one row per shingle and one column per mask; the smallest in each
    #    column is that mask's number: num_hashes numbers in all)
    raise NotImplementedError("Exercise 3: minhash_signature")


def estimated_jaccard(sig_a, sig_b):
    """Exercise 4. How alike two texts are, from their fingerprints: 0.0 to 1.0.

    In plain words: the share of positions where the two signatures hold the same number. It
    estimates the Jaccard similarity: shared shingles divided by all the different shingles of
    the two texts. See lesson section 4.
    """
    # 1. Return float(np.mean(np.asarray(sig_a) == np.asarray(sig_b)))
    #    (== compares position by position; the mean of True/False is the share that's True)
    raise NotImplementedError("Exercise 4: estimated_jaccard")


def dedupe(rows, threshold):
    """Exercise 5. Keep the first copy of every example; drop exact and near duplicates.

    In plain words: walk through the rows in order. Drop a row if its jargon side, lowercased, is
    exactly one you've kept; or if its estimated Jaccard with any kept row's jargon side is
    threshold or more. Otherwise keep it. See lesson sections 3 and 4.
    """
    # 1. seen = set() (lowercased jargon you've kept), kept = [], signatures = []
    # 2. For each row:
    #      key = row["jargon"].lower(). If key is in seen: continue (skip it)
    #      sig = minhash_signature(row["jargon"])
    #      If any(estimated_jaccard(sig, s) >= threshold for s in signatures): continue
    #      Otherwise: add key to seen, append row to kept, append sig to signatures
    # 3. Return kept
    raise NotImplementedError("Exercise 5: dedupe")


def drop_leaks(rows, held_out, threshold):
    """Exercise 6. Remove every training row that gives away a validation or test example.

    In plain words: if a training row's jargon side is nearly a held-out row's jargon side, or its
    plain side is nearly a held-out row's plain side, the model sees the answer to an exam
    question while training, and its test score lies. Compare both sides with every held-out row
    and drop the row on any match (estimated Jaccard of threshold or more). See lesson section 5.
    """
    # 1. held = [(minhash_signature(h["jargon"]), minhash_signature(h["plain"])) for h in held_out]
    # 2. kept = []. For each row:
    #      j = minhash_signature(row["jargon"]), p = minhash_signature(row["plain"])
    #      leak = any(estimated_jaccard(j, hj) >= threshold or estimated_jaccard(p, hp) >= threshold
    #                 for hj, hp in held)
    #      if not leak: append row to kept
    # 3. Return kept
    raise NotImplementedError("Exercise 6: drop_leaks")


def passes_filters(row, buzzwords):
    """Exercise 7. Is this a good example? True or False.

    In plain words: a good example has a jargon side of a sensible length (MIN_JARGON_WORDS to
    MAX_JARGON_WORDS words), a plain side of at least MIN_PLAIN_WORDS words that is at most
    MAX_EXTRA_WORDS words longer than the jargon side (plain words are sometimes more, but
    shorter) and not the same words, and no buzzword left in the plain side. Count words with
    words(). See lesson sections 2 and 7.
    """
    # 1. jargon, plain = words(row["jargon"]), words(row["plain"])
    # 2. If len(jargon) is below MIN_JARGON_WORDS or above MAX_JARGON_WORDS: return False
    # 3. If len(plain) < MIN_PLAIN_WORDS, or len(plain) > len(jargon) + MAX_EXTRA_WORDS,
    #    or plain == jargon (the same words): return False
    # 4. For each buzzword: phrase = words(buzzword), n = len(phrase).
    #    If plain[i : i + n] == phrase for any i in range(len(plain) - n + 1): return False
    #    (a buzzword can be several words, like "circle back": match them in a row)
    # 5. Return True
    raise NotImplementedError("Exercise 7: passes_filters")
