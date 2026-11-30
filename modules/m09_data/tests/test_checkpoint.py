"""M9 checkpoint: clean a messy dump, add filtered synthetic pairs, and train on the result.

Run `generate.py`, `build.py` and `train.py` in modules/m09_data first, then `make check M=09`.
The exercise tests run in seconds and need nothing else.
"""

import json

import numpy as np
import pytest
from conftest import MODULE_DIR, ROOT

DATA = MODULE_DIR / "data"
M5_DATA = ROOT / "modules" / "m05_full_finetune" / "data"
COUNTS = json.loads((DATA / "raw_counts.json").read_text())
ALLOWED = tuple(COUNTS["allowed_licenses"])
BUZZWORDS = [w for w in (M5_DATA / "buzzwords.txt").read_text().splitlines() if w.strip()]

SENTENCE = (
    "Going forward we will leverage our core competencies to drive a step change in how the "
    "team delivers value to customers."
)  # 21 words


def _read(path):
    return [json.loads(line) for line in path.open()]


def _raw_lines():
    return (DATA / "raw.jsonl").read_text().splitlines()


# --- exercise 1 ---


def test_clean_text(ex):
    assert ex.clean_text("  Hello   world \n") == "Hello world", "Collapse spaces and trim ends"
    assert ex.clean_text("<p>Cuts &amp; savings</p>") == "Cuts & savings", (
        "Remove tags and turn &amp; back into &"
    )
    assert ex.clean_text("a b") == "a b", (
        "A non-breaking space (\\u00a0) should become an ordinary space: NFKC, then collapse"
    )
    assert ex.clean_text("one,<br>two") == "one, two", "Replace a tag with a space, not nothing"
    assert ex.clean_text("<p></p>") == "", "Nothing but tags is nothing"


# --- exercise 2 ---


def test_parse_line_good_rows(ex):
    row = ex.parse_line(
        json.dumps(
            {"input": " <p>Hi&amp;bye</p>", "output": "Bye", "source": "s", "license": "CC0-1.0"}
        ),
        ALLOWED,
    )
    assert row == {"jargon": "Hi&bye", "plain": "Bye", "source": "s"}, (
        f"Map input/output to jargon/plain and clean both sides; got {row}"
    )
    row = ex.parse_line(
        json.dumps({"text": "a b", "rewrite": "c", "license": "CC-BY-4.0"}), ALLOWED
    )
    assert row and row["source"] == "unknown", "A row without a source gets source 'unknown'"


@pytest.mark.parametrize(
    "line",
    [
        "",
        '{"jargon": "cut off',
        "[1, 2]",
        "42",
        "null",
        '"a string"',
        json.dumps({"jargon": "a", "license": "CC-BY-4.0"}),
        json.dumps({"jargon": "a", "plain": "   ", "license": "CC-BY-4.0"}),
        json.dumps({"jargon": "a", "plain": "<p></p>", "license": "CC-BY-4.0"}),
        json.dumps({"jargon": "a", "plain": None, "license": "CC-BY-4.0"}),
        json.dumps({"jargon": "a", "plain": 7, "license": "CC-BY-4.0"}),
        json.dumps({"jargon": "a", "plain": "b", "license": "all rights reserved"}),
        json.dumps({"jargon": "a", "plain": "b"}),
    ],
    ids=[
        "blank",
        "bad-json",
        "list",
        "number",
        "null",
        "string",
        "missing",
        "spaces",
        "tags",
        "none",
        "not-text",
        "licence",
        "no-licence",
    ],
)
def test_parse_line_bad_rows_give_none(ex, line):
    try:
        got = ex.parse_line(line, ALLOWED)
    except Exception as e:  # noqa: BLE001
        pytest.fail(f"parse_line crashed on {line!r} ({type(e).__name__}: {e}); return None")
    assert got is None, f"{line!r} should give None, not {got}"


# --- exercises 3 and 4 ---


def test_minhash_signature(ex):
    sig = ex.minhash_signature(SENTENCE)
    assert len(sig) == 128, "One number per hash: 128 of them"
    assert list(ex.minhash_signature(SENTENCE)) == list(sig), "The same text, the same signature"
    assert len(ex.minhash_signature("hi", num_hashes=16)) == 16, (
        "A text shorter than n still has one shingle: range(max(1, len(text) - n + 1))"
    )
    assert list(ex.minhash_signature(SENTENCE.upper())) == list(sig), "Lowercase the text first"


def test_estimated_jaccard(ex):
    a = ex.minhash_signature(SENTENCE)
    assert ex.estimated_jaccard(a, a) == 1.0, "A text matches itself exactly"
    edited = SENTENCE.replace("customers", "clients")
    near = ex.estimated_jaccard(a, ex.minhash_signature(edited))
    assert 0.6 <= near < 1.0, f"One word changed in 21 should still be very alike, not {near}"
    other = ex.minhash_signature(
        "The printer on floor two is broken again, please use floor three."
    )
    assert ex.estimated_jaccard(a, other) < 0.2, "Unrelated sentences share almost nothing"
    assert isinstance(ex.estimated_jaccard(a, a), float), "Return a plain float"


def test_minhash_estimates_true_jaccard(ex):
    def shingles(t):
        t = t.lower()
        return {t[i : i + 5] for i in range(len(t) - 4)}

    edited = SENTENCE.replace("we will", "we shall").replace("customers", "our clients")
    true = len(shingles(SENTENCE) & shingles(edited)) / len(shingles(SENTENCE) | shingles(edited))
    est = ex.estimated_jaccard(ex.minhash_signature(SENTENCE), ex.minhash_signature(edited))
    assert abs(est - true) < 0.12, (
        f"The estimate ({est:.2f}) should be close to the true Jaccard ({true:.2f}): keep the "
        "smallest hash for each mask"
    )


# --- exercise 5 ---


def _row(jargon, plain="Plain words here."):
    return {"jargon": jargon, "plain": plain, "source": "test"}


def test_dedupe_exact_and_near(ex):
    rows = [
        _row(SENTENCE, "first"),
        _row(SENTENCE.upper(), "exact copy, shouting"),
        _row(SENTENCE.replace("customers", "clients"), "near copy"),
        _row("The printer on floor two is broken again, please use the one on floor three."),
    ]
    kept = ex.dedupe(rows, 0.6)
    assert [r["plain"] for r in kept][:1] == ["first"], "Keep the first copy"
    assert len(kept) == 2, (
        f"Kept {len(kept)} of 4. The upper-case copy is an exact duplicate (compare lowercased) "
        "and the one-word edit a near duplicate: only the first and the printer row stay"
    )


def test_dedupe_does_both_kinds(ex):
    exact_only = [_row(SENTENCE), _row(SENTENCE.replace("customers", "clients"))]
    assert len(ex.dedupe(exact_only, 0.6)) == 1, (
        "A one-word edit is a near duplicate: compare MinHash signatures, not only exact text"
    )
    loud = [_row(SENTENCE), _row(SENTENCE.upper())]
    assert len(ex.dedupe(loud, 1.01)) == 1, (
        "Even with near-duplicate checks off (threshold above 1), an exact copy in other case "
        "should go: compare row['jargon'].lower()"
    )


# --- exercise 6 ---


def test_drop_leaks_both_sides(ex):
    test_row = {"jargon": SENTENCE, "plain": "We will use our strengths to serve customers better."}
    other = "The printer on floor two is broken again, please use the one on floor three."
    rows = [
        _row(SENTENCE.replace("customers", "clients"), "Something else entirely here."),
        _row(other, "We will use our strengths to serve customers better!"),
        _row(other, "Use the printer on floor three."),
    ]
    kept = ex.drop_leaks(rows, [test_row], 0.5)
    assert len(kept) == 1 and kept[0]["plain"] == "Use the printer on floor three.", (
        "Drop the row whose jargon nearly matches a held-out jargon (an edited copy), and the row "
        "whose plain side nearly matches a held-out answer. Check both sides, near matches too"
    )


# --- exercise 7 ---


@pytest.mark.parametrize(
    "jargon, plain, ok",
    [
        (SENTENCE, "We will use our strengths to serve customers better.", True),
        ("Let's sync.", "Let's talk.", False),
        (" ".join([SENTENCE] * 2), "We will use our strengths to serve customers better.", False),
        (SENTENCE, "Better.", False),
        ("We will use our strengths to serve customers better.", SENTENCE, False),
        (SENTENCE, SENTENCE, False),
        (SENTENCE, "We will leverage our strengths to serve customers.", False),
        (SENTENCE, "From now on, let's circle back with the customers.", False),
    ],
    ids=[
        "good",
        "too-short",
        "too-long",
        "plain-too-short",
        "plain-longer",
        "unchanged",
        "buzzword",
        "two-word-buzzword",
    ],
)
def test_passes_filters(ex, jargon, plain, ok):
    got = ex.passes_filters({"jargon": jargon, "plain": plain}, BUZZWORDS)
    assert got is ok or got == ok, f"passes_filters gave {got} for {plain!r}, expected {ok}"


# --- all seven on the real dump ---


def test_pipeline_on_the_raw_dump(ex):
    want = COUNTS["funnel"]
    lines = _raw_lines()
    parsed = [r for r in (ex.parse_line(line, ALLOWED) for line in lines) if r]
    assert len(parsed) == want["parsed"], (
        f"parse_line kept {len(parsed)} of {len(lines)} lines; it should keep {want['parsed']}"
    )
    filtered = [r for r in parsed if ex.passes_filters(r, BUZZWORDS)]
    assert len(filtered) == want["filtered"], (
        f"passes_filters kept {len(filtered)}; it should keep {want['filtered']}"
    )
    deduped = ex.dedupe(filtered, COUNTS["dedup_threshold"])
    assert len(deduped) == want["deduped"], (
        f"dedupe kept {len(deduped)}; it should keep {want['deduped']}"
    )
    held_out = _read(M5_DATA / "val.jsonl") + _read(M5_DATA / "test.jsonl")
    clean = ex.drop_leaks(deduped, held_out, COUNTS["leak_threshold"])
    assert len(clean) == want["no_leaks"], (
        f"drop_leaks kept {len(clean)}; it should keep {want['no_leaks']}"
    )
    originals = {r["jargon"] for r in _read(M5_DATA / "train.jsonl")}
    assert {r["jargon"] for r in clean} == originals, (
        "What's left should be exactly the 400 original training pairs"
    )


def test_raw_dump_is_reproducible():
    import subprocess
    import sys

    before = (DATA / "raw.jsonl").read_bytes()
    subprocess.run([sys.executable, str(DATA / "build_raw.py")], check=True, capture_output=True)
    assert (DATA / "raw.jsonl").read_bytes() == before, "build_raw.py should rebuild it exactly"


def test_signature_is_a_numpy_friendly_list(ex):
    sig = ex.minhash_signature(SENTENCE)
    assert np.asarray(sig).dtype.kind in "iu", "Signatures hold whole numbers"
