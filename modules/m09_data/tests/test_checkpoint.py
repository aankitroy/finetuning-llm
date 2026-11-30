"""M9 checkpoint: clean a messy dump, add filtered synthetic pairs, and train on the result.

Run `generate.py`, `build.py` and `train.py` in modules/m09_data first, then `make check M=09`.
The exercise tests run in seconds and need nothing else.
"""

import hashlib
import json
import os
import sys

import numpy as np
import pytest
from conftest import MODULE_DIR, ROOT

from common.checkpoint import check_answer
from common.progress import report_metric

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


# --- the runs ---

MIN_SYNTHETIC = 100  # synthetic pairs your pipeline must keep (the reference run kept 400)
M7_REFERENCE = 0.693  # held-out loss of M7's same run on M5's 400 pairs (reference Mac)
MAX_HELDOUT = 0.90  # yours must stay under this: within about 0.2 of M7's. Beating it isn't needed
MAX_PEAK_GB = 18.0  # M7's budget
STEPS = 100  # the same number of steps as M7, so only the data differs


def _json(outputs, name, command):
    f = outputs / name
    assert f.exists(), f"Nothing from {command} yet. Run: uv run python modules/m09_data/{command}"
    return json.loads(f.read_text())


def _own_code(s, what):
    if os.environ.get("FTCOURSE_SOLUTIONS"):
        return
    assert not s.get("used_solutions"), (
        f"That {what} used the reference solutions. Run it again with your own code."
    )
    now = hashlib.sha256((MODULE_DIR / "exercises.py").read_bytes()).hexdigest()
    assert s.get("exercises_sha256") == now, (
        f"exercises.py has changed since your last {what}. Run it again, so it uses the code "
        "you're being checked on."
    )


def test_generate_wrote_synthetic_pairs(outputs):
    s = _json(outputs, "generate.json", "generate.py")
    if s["tiny"] and os.environ.get("FTCOURSE_SOLUTIONS"):
        return
    assert not s["tiny"], "That was a --tiny run. Run generate.py without --tiny."
    assert s["json_lines"] >= MIN_SYNTHETIC, (
        f"Your 7B model wrote only {s['json_lines']} usable lines; run generate.py again "
        "(the default 120 prompts)"
    )


def test_build_cleaned_the_dump_and_kept_synthetic_pairs(outputs):
    s = _json(outputs, "build.json", "build.py")
    report_metric("examples", s["examples"])
    _own_code(s, "build.py run")
    assert s["real_kept"] == COUNTS["funnel"]["no_leaks"], (
        f"From the raw dump your pipeline kept {s['real_kept']} pairs; a correct one keeps "
        f"{COUNTS['funnel']['no_leaks']}. The exercise tests above show which step is off"
    )
    if not s["synthetic_tiny"]:
        assert s["synthetic_kept"] >= MIN_SYNTHETIC, (
            f"Only {s['synthetic_kept']} synthetic pairs made it in; at least {MIN_SYNTHETIC}, "
            "please. Run generate.py, then build.py without --no-synthetic"
        )
    sys.path.insert(0, str(MODULE_DIR))
    from validate import validate

    problems, _ = validate(outputs)
    assert not problems, "validate.py found problems in your dataset:\n" + "\n".join(problems)
    now = hashlib.sha256((outputs / "train.jsonl").read_bytes()).hexdigest()
    assert s["train_sha256"] == now, "train.jsonl changed after build.py: run build.py again"


def test_training_on_your_data_stays_close_to_m7(outputs):
    s = _json(outputs, "run.json", "train.py")
    report_metric("heldout_after", s["heldout_after"])
    build = _json(outputs, "build.json", "build.py")
    assert s["train_sha256"] == build["train_sha256"], (
        "That training run used an older train.jsonl. Run train.py again after build.py"
    )
    assert s["train_examples"] == build["examples"]
    if s["tiny"]:
        assert os.environ.get("FTCOURSE_SOLUTIONS"), (
            "That was a --tiny run. Run train.py without --tiny."
        )
        return
    assert s["steps"] == STEPS, f"The run took {s['steps']} steps, not {STEPS}: run train.py as is"
    assert s["heldout_after"] <= MAX_HELDOUT, (
        f"Held-out loss after training on your data: {s['heldout_after']:.3f}. It should stay "
        f"under {MAX_HELDOUT:g} (M7 reached {M7_REFERENCE:g} on M5's pairs alone). Too much "
        "synthetic data? Try build.py with the default mix"
    )
    assert s["peak_mem_gb"] <= MAX_PEAK_GB, (
        f"Training peaked at {s['peak_mem_gb']:.1f} GB; the budget is {MAX_PEAK_GB:g} GB. "
        "Close the lesson notebook and other big apps, then run it again"
    )


ANSWER_IDS = sorted(json.loads((MODULE_DIR / "tests" / "answer_hashes.json").read_text()))


@pytest.mark.parametrize("qid", ANSWER_IDS)
def test_understanding(qid):
    ok, message = check_answer(MODULE_DIR, "m09", qid)
    assert ok, message
