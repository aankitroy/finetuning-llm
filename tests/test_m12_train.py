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


# --- the comparison: SFT vs DPO (Task 4) ---


@pytest.fixture(scope="module")
def m11sol():
    return _load(REPO_ROOT / "modules" / "m11_evaluation" / "solutions" / "exercises.py", "m11_sol")


def test_missing_judge_names_m8(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    with pytest.raises(train.MissingStep, match=r"(?s)M8.*prepare\.py"):
        train.check_judge(tiny=False)


def test_unwritten_m11_exercise_is_named(train, sol):
    m11 = _load(REPO_ROOT / "modules" / "m11_evaluation" / "starter" / "exercises.py", "m11_st")
    with pytest.raises(NotImplementedError, match="judge_prompt"):
        train.preflight_m11(m11)


def test_dpo_is_rewrite_1_in_the_first_order(train, m11sol):
    jobs = train.judge_prompts(m11sol, ["We leverage it."], ["dpo says"], ["sft says"])
    assert jobs["ab"][0] == m11sol.judge_prompt("We leverage it.", "dpo says", "sft says")
    assert jobs["ba"][0] == m11sol.judge_prompt("We leverage it.", "sft says", "dpo says")


def _fake_gens(texts, stopped=True):
    return {"replies": [{"text": t, "stopped": stopped} for t in texts], "mmlu": ["A", "B"]}


def test_score_model_gives_every_metric_an_interval(train, sol, m11sol):
    prompts = [
        {"jargon": "We will leverage synergy.", "plain": "We will work together."},
        {"jargon": "Let's circle back.", "plain": "Let's talk later."},
    ]
    gens = _fake_gens([
        "Plain: We will work together.\nRemoved: leverage, synergy",
        "Let's circle back later, said the bot",
    ])  # fmt: skip
    mmlu = [{"answer": "A"}, {"answer": "C"}]
    s = train.score_model(sol, m11sol, gens, prompts, mmlu, ["leverage", "synergy", "circle back"])
    per = s["per_prompt"]
    assert per["format_rate"] == [1.0, 0.0]
    assert per["removed_exact"] == [1.0, 0.0]
    assert per["buzzword_free"] == [1.0, 0.0], "The raw reply is the rewrite when it isn't parsed"
    assert per["chrf"][0] == pytest.approx(100.0)
    assert per["mmlu"] == [1.0, 0.0]
    assert per["code_score"][1] == sol.UNUSABLE
    for name, m in s["metrics"].items():
        assert m["low"] <= m["value"] <= m["high"], name


def test_code_win_rate_ignores_ties(train, m11sol):
    w = train.win_rate(m11sol, [80, 50, 60, 70], [70, 50, 65, 60])
    assert (w["wins"], w["ties"], w["losses"]) == (2, 1, 1)
    assert w["value"] == pytest.approx(2 / 3, abs=1e-4), "Wins over decided prompts: 2 of 3"
    assert w["low"] <= w["value"] <= w["high"]


@pytest.mark.parametrize(
    "reward_acc, val_loss, format_high, mmlu_high, passed",
    [
        (0.71, 0.58, 0.0, 1.0, True),
        (0.59, 0.58, 0.0, 1.0, False),  # didn't learn the preferences well enough
        (0.71, 0.70, 0.0, 1.0, False),  # held-out loss no better than untrained (log 2)
        (0.71, 0.58, -0.02, 1.0, False),  # format clearly worse
        (0.71, 0.58, 0.0, -0.5, False),  # MMLU clearly worse
    ],
)
def test_pass_conditions(train, reward_acc, val_loss, format_high, mmlu_high, passed):
    after = {"reward_accuracy": reward_acc, "dpo_loss": val_loss}
    diffs = {
        "format_rate": {"high": format_high},
        "stop_rate": {"high": 0.0},
        "mmlu": {"high": mmlu_high},
        "code_score": {"high": 1.0},
    }
    assert train.pass_conditions(after, diffs)["passed"] is passed


def test_a_worse_code_score_fails(train):
    """beta = 0.1 in the reference run: code score -2.5 (-4.8 to -0.3), buzzwords left +19.5."""
    after = {"reward_accuracy": 0.70, "dpo_loss": 0.60}
    diffs = {k: {"high": 0.0} for k in ("format_rate", "stop_rate", "mmlu")}
    diffs["code_score"] = {"high": -0.3}
    assert train.pass_conditions(after, diffs) == {
        "learned": True,
        "worse": ["code_score"],
        "passed": False,
    }


# --- ORPO (Task 5) ---


def test_orpo_needs_the_dpo_run_first(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    with pytest.raises(train.MissingStep, match=r"(?s)pairs.*train\.py"):
        train.check_orpo_ready(tiny=False)


def test_orpo_batch_loss_uses_your_orpo_loss(train, sol, m10sol, tmp_path, monkeypatch):
    from mlx_lm import load

    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    dpo_model = _load(M / "dpo_model.py", "m12_dpo_model_orpo")
    model, _ = load(str(train.load_m07_train().tiny_mlx_dir()))
    dpo_model.add_dpo_adapter(model)
    text = train.load_m10_train().TinyChat()
    pairs = [{"prompt": "We leverage it.", "chosen": "Plain: use it\nRemoved: leverage",
              "rejected": "Plain: leverage\nRemoved: none"}]  # fmt: skip
    enc = train.encode_pairs(m10sol, text, pairs)
    ((lc, lr, nc, nr),) = train.pair_logps(sol, model, enc)
    want = sol.orpo_loss(mx.array([lc]), mx.array([lr]), mx.array([nc]), mx.array([nr]), 0.1)
    got = train.orpo_batch_loss(sol, model, enc, lam=0.1)
    assert float(got) == pytest.approx(float(want), abs=1e-4)


# --- final review fixes ---


def test_a_step_killed_for_memory_says_so(train, monkeypatch):
    import subprocess

    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, -9))
    args = type("A", (), {"beta": 0.5, "tiny": False})()
    with pytest.raises(train.StageFailed, match="memory"):
        train.run_child("train", args)


def test_a_failing_step_prints_a_plain_message(train, monkeypatch, capsys):
    def boom(*_):
        raise train.ExerciseError("No pairs to train on")

    monkeypatch.setattr(train, "train_stage", boom)
    monkeypatch.setattr(sys, "argv", ["train.py", "--stage", "train"])
    assert train.main() == 1
    assert "No pairs to train on" in capsys.readouterr().out


def test_no_pairs_is_caught_before_training(train):
    with pytest.raises(train.ExerciseError, match="No pairs"):
        train.check_pairs(
            {"pairs": {"prompts": 700, "pairs": 0}, "val": {"prompts": 150, "pairs": 9}}
        )
    train.check_pairs({"pairs": {"prompts": 700, "pairs": 5}, "val": {"prompts": 150, "pairs": 9}})


def test_orpo_refuses_a_tiny_dpo_run(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    out = tmp_path / "m12"
    out.mkdir()
    (out / "pairs.jsonl").write_text("")
    (out / "run.json").write_text(json.dumps({"tiny": True}))
    with pytest.raises(train.MissingStep, match="--tiny"):
        train.check_orpo_ready(tiny=False)
    train.check_orpo_ready(tiny=True)


def test_training_lets_the_model_go(train, sol, m10sol, tmp_path, monkeypatch):
    """After fit returns, nothing it made (the gradient function, the optimizer) holds the model:
    the reload check must not have two models in memory."""
    import gc
    import weakref

    from mlx_lm import load

    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    dpo_model = _load(M / "dpo_model.py", "m12_dpo_model_fit")
    model, _ = load(str(train.load_m07_train().tiny_mlx_dir()))
    dpo_model.add_dpo_adapter(model)
    text = train.load_m10_train().TinyChat()
    pairs = [{"prompt": "We leverage it.", "chosen": "Plain: use it\nRemoved: leverage",
              "rejected": "Plain: leverage\nRemoved: none"}] * 2  # fmt: skip
    enc = train.encode_pairs(m10sol, text, pairs)
    ref = train.pair_logps(sol, model, enc)
    losses, _ = train.fit(sol, model, enc, ref, beta=0.5, steps=2, per_step=1)
    assert len(losses) == 2
    alive = weakref.ref(model)
    del model
    gc.collect()
    assert alive() is None, "Something fit made still holds the model"
