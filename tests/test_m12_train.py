"""M12's train.py: plain messages for missing steps, a cache that notices change, and a DPO loss
that starts exactly where it should.

Uses tiny models and temp folders only. The whole run, on tiny models, is in
test_module_solutions.py. Skipped where MLX isn't available.
"""

import importlib.util
import json
import math
import sys

import pytest

from tests.conftest import REPO_ROOT

pytest.importorskip("torch")
mx = pytest.importorskip("mlx.core")

M = REPO_ROOT / "modules" / "m12_preference_tuning"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def train():
    mod = _load(M / "train.py", "m12_train_under_test")
    if not mod.load_m07_train().HAS_MLX:
        pytest.skip("MLX needs an Apple-silicon Mac with a GPU")
    return mod


@pytest.fixture(scope="module")
def sol():
    return _load(M / "solutions" / "exercises.py", "m12_solutions")


@pytest.fixture(scope="module")
def m10sol():
    return _load(REPO_ROOT / "modules" / "m10_sft" / "solutions" / "exercises.py", "m10_sol")


def _fake_m09(root, n_train=8):
    m9 = root / "m09"
    m9.mkdir(parents=True)
    for split, n in (("train", n_train), ("val", 2), ("test", 2)):
        rows = [
            {"messages": [
                {"role": "system", "content": "S"},
                {"role": "user", "content": f"We leverage {split} {i}."},
                {"role": "assistant", "content": f"We use {split} {i}."},
            ]}
            for i in range(n)
        ]  # fmt: skip
        (m9 / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (m9 / "build.json").write_text(json.dumps({"validator_ok": True}))


def _fake_m10(root, content=b"one"):
    adapter = root / "m10" / "adapter"
    adapter.mkdir(parents=True, exist_ok=True)
    (adapter / "adapters.safetensors").write_bytes(content)
    (adapter / "adapter_config.json").write_text("{}")


# --- Review Focus 4: missing earlier steps ---


def test_no_m9_build_says_run_it(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    with pytest.raises(train.MissingStep, match=r"M9's build\.py"):
        train.check_prerequisites(tiny=False)


def test_no_m10_adapter_says_run_it(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    _fake_m09(tmp_path)
    with pytest.raises(train.MissingStep, match=r"(?s)M10.*m10_sft/train\.py"):
        train.check_prerequisites(tiny=False)


def test_prerequisites_present(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    _fake_m09(tmp_path)
    _fake_m10(tmp_path)
    train.check_prerequisites(tiny=False)


def test_unwritten_exercise_is_caught_before_loading(train):
    starter = _load(M / "starter" / "exercises.py", "m12_starter")
    m7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m07_s")
    m10 = _load(REPO_ROOT / "modules" / "m10_sft" / "solutions" / "exercises.py", "m10_s")
    with pytest.raises(NotImplementedError, match="Exercise 1: sequence_logprob"):
        train.preflight(starter, m7, m10)


def test_unwritten_m10_exercise_is_named(train, sol):
    m7 = _load(REPO_ROOT / "modules" / "m07_lora_tools" / "solutions" / "exercises.py", "m07_s2")
    m10 = _load(REPO_ROOT / "modules" / "m10_sft" / "starter" / "exercises.py", "m10_starter")
    with pytest.raises(NotImplementedError, match="assistant_mask"):
        train.preflight(sol, m7, m10)


# --- the prompts ---


def test_prompt_sets_hold_out_100_train_prompts(train):
    splits = {
        "train": [{"jargon": f"t{i}", "plain": "p"} for i in range(800)],
        "val": [{"jargon": f"v{i}", "plain": "p"} for i in range(50)],
        "test": [{"jargon": f"x{i}", "plain": "p"} for i in range(50)],
    }
    s = train.prompt_sets(splits)
    assert (len(s["pairs"]), len(s["val"]), len(s["test"])) == (700, 150, 50)
    assert not {p["jargon"] for p in s["pairs"]} & {p["jargon"] for p in s["val"]}, (
        "The held-out prompts must never be trained on"
    )
    assert train.prompt_sets(splits) == s, "Seeded: the same split every run"


# --- Review Focus 3: a stale cache ---


def test_cache_key_changes_with_m10_m9_and_settings(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    _fake_m09(tmp_path)
    _fake_m10(tmp_path)
    k1 = train.cache_key("samples", tiny=False)
    assert train.cache_key("samples", tiny=False) == k1, "Nothing changed: same key"
    _fake_m10(tmp_path, b"two")
    k2 = train.cache_key("samples", tiny=False)
    assert k2 != k1, "A retrained M10 adapter: new samples"
    (tmp_path / "m09" / "train.jsonl").write_text("")
    assert train.cache_key("samples", tiny=False) != k2, "A rebuilt M9 dataset: new samples"
    assert train.cache_key("samples", tiny=True) != train.cache_key("samples", tiny=False)


def test_stale_cache_is_not_reused(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    train.save_cached("samples", "old", {"x": 1})
    assert train.load_cached("samples", "old") == {"x": 1}
    assert train.load_cached("samples", "new") is None


# --- Review Focus 1: pairs that teach nothing ---


def test_pairs_with_the_same_tokens_are_dropped(train, m10sol):
    m10 = train.load_m10_train()
    text = m10.TinyChat()
    pairs = [
        {"prompt": "We leverage it.", "chosen": "Plain: a\nRemoved: none",
         "rejected": "Plain: a\nRemoved: none "},
        {"prompt": "We leverage it.", "chosen": "Plain: a\nRemoved: none",
         "rejected": "Plain: bb\nRemoved: none"},
    ]  # fmt: skip
    enc = train.encode_pairs(m10sol, text, pairs)
    assert len(enc) == 1, "The first pair is the same tokens once trailing spaces go: drop it"
    (c_ids, c_lab), (r_ids, r_lab) = enc[0]
    assert c_ids != r_ids
    assert any(lab != -100 for lab in c_lab) and any(lab != -100 for lab in r_lab)


def test_unusable_scores_never_tie_into_pairs(train, sol):
    samples = {"p": ["x", "y"]}
    scores = {"p": [sol.UNUSABLE, sol.UNUSABLE]}
    assert train.build_pairs(sol, samples, scores, tiny=False) == [], (
        "Two unusable replies are not a preference"
    )


# --- Review Focus 2: policy and reference see the same tokens ---


def test_loss_starts_at_log2(train, sol, m10sol, tmp_path, monkeypatch):
    from mlx_lm import load

    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    dpo_model = _load(M / "dpo_model.py", "m12_dpo_model")
    model, _ = load(str(train.load_m07_train().tiny_mlx_dir()))
    dpo_model.add_dpo_adapter(model)
    text = train.load_m10_train().TinyChat()
    pairs = [
        {"prompt": "We leverage it.", "chosen": "Plain: we use it\nRemoved: leverage",
         "rejected": "Plain: we leverage it\nRemoved: none"},
        {"prompt": "Circle back.", "chosen": "Plain: talk later\nRemoved: circle back",
         "rejected": "Plain: circle\nRemoved: none"},
    ]  # fmt: skip
    enc = train.encode_pairs(m10sol, text, pairs)
    ref = train.pair_logps(sol, model, enc)
    loss = train.dpo_batch_loss(sol, model, enc, ref, beta=0.5)
    assert float(loss) == pytest.approx(math.log(2), abs=1e-5), (
        "With a fresh adapter the model is its own reference: the loss must be exactly log 2"
    )
