"""M10's reply format, owned by the course: M10's train.py and M11's evaluation both use it.

Every reply of the M10 assistant is two lines:

    Plain: <the rewrite>
    Removed: <the buzzwords from M5's list found in the user's text, comma-separated, or none>

The words and found_buzzwords helpers are the same as the given ones in exercises.py.
"""

from __future__ import annotations

SYSTEM = (
    'Rewrite the user\'s text in plain English. Reply in exactly two lines: "Plain: " and the '
    'rewrite, then "Removed: " and the buzzwords you took out, comma-separated, or "none".'
)


def words(text):
    """Lowercase words, letters only: 'Circle-back, ASAP!' gives circle, back, asap."""
    return "".join(c if c.isalpha() else " " for c in text.lower()).split()


def found_buzzwords(text, buzzwords):
    """The buzzwords in text, lowercased, each once, in the order they first appear."""
    w = words(text)
    hits = []
    for i in range(len(w)):
        for b in buzzwords:
            phrase = words(b)
            if phrase and w[i : i + len(phrase)] == phrase and b.lower() not in hits:
                hits.append(b.lower())
    return hits


def parse_plain(text):
    """The rewrite from a two-line reply, or None if the reply isn't in the format."""
    lines = text.strip().split("\n")
    if len(lines) != 2 or not lines[0].startswith("Plain: "):
        return None
    if not lines[1].startswith("Removed: "):
        return None
    return lines[0][len("Plain: ") :].strip() or None
