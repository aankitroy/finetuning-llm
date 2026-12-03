"""M13's train.py: plain messages for unwritten exercises, groups that teach nothing skipped, a
reference that really is the starting model, and a cache that notices change.

Uses tiny models and temp folders only. The whole run, on tiny models, is in
test_module_solutions.py. Skipped where MLX isn't available.
"""

import importlib.util
import json
import sys
from types import SimpleNamespace

import pytest

from tests.conftest import REPO_ROOT

mx = pytest.importorskip("mlx.core")

M = REPO_ROOT / "modules" / "m13_grpo"


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def train():
    mod = _load(M / "train.py", "m13_train_under_test")
    if not mod.load_m07_train().HAS_MLX:
        pytest.skip("MLX needs an Apple-silicon Mac with a GPU")
    return mod


@pytest.fixture(scope="module")
def sol():
    return _load(M / "solutions" / "exercises.py", "m13_solutions")


@pytest.fixture(scope="module")
def starter():
    return _load(M / "starter" / "exercises.py", "m13_starter")


@pytest.fixture(scope="module")
def m11sol():
    return _load(REPO_ROOT / "modules" / "m11_evaluation" / "solutions" / "exercises.py", "m11s")


def _args(**kw):
    base = {"tiny": True, "beta": 0.04, "group": 4}
    return SimpleNamespace(**{**base, **kw})


# --- Review Focus 5: unwritten exercises stop us before any model loads ---


def test_unwritten_exercise_is_caught_before_loading(train, starter):
    with pytest.raises(NotImplementedError, match="Exercise 1"):
        train.preflight(starter)


def test_written_exercises_pass_preflight(train, sol):
    train.preflight(sol)


def test_unwritten_m11_exercise_is_named(train):
    unwritten = SimpleNamespace()
    with pytest.raises(train.ExerciseError, match="M11"):
        train.preflight_m11(unwritten)


def test_preflight_catches_a_wrong_return(train, sol):
    broken = SimpleNamespace(**{k: getattr(sol, k) for k in dir(sol) if not k.startswith("_")})
    broken.group_advantages = lambda rewards, size, eps=1e-4: None
    with pytest.raises(train.ExerciseError, match="exercise 3"):
        train.preflight(broken)


# --- Review Focus 5: stretch runs never replace the graded run ---


def test_stretch_runs_have_their_own_folder(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    main = tmp_path / "m13"
    assert train.run_dir(_args()) == main, "--tiny with its own default group"
    real = {"tiny": False, "group": train.GROUP}
    assert train.run_dir(_args(**real)) == main
    assert train.run_dir(_args(**{**real, "beta": 0.0})) == main / "beta0"
    assert train.run_dir(_args(tiny=False, group=2)) == main / "group2"
    assert train.run_dir(_args(tiny=False, beta=0.0, group=2)) == main / "beta0-group2"


# --- Review Focus 2: groups whose answers all scored the same teach nothing ---


def _outs(texts):
    return [{"tokens": [5, 6], "text": t, "stopped": True} for t in texts]


def test_build_rows_skips_uniform_groups(train, sol):
    text = train.grpo_model.TinyText()
    batch = [{"question": "q1", "answer": 1}, {"question": "q2", "answer": 2}]
    outs = _outs(["Answer: 1", "Answer: 0", "Answer: 2", "Answer: 2"])
    rows, advs, rewards = train.build_rows(sol, text, batch, outs, 2)
    assert rewards == [1.0, 0.0, 1.0, 1.0]
    assert len(rows) == 2 and len(advs) == 2, "only q1's group, where the answers differ"
    assert advs[0] > 0 > advs[1]
    assert rows[0][1] == [5, 6, text.end_id], "a reply that stopped ends with its end token"


def test_build_rows_all_uniform_gives_nothing(train, sol):
    text = train.grpo_model.TinyText()
    batch = [{"question": "q1", "answer": 1}]
    rows, advs, rewards = train.build_rows(sol, text, batch, _outs(["Answer: 0"] * 4), 4)
    assert rows == [] and advs == [] and rewards == [0.0] * 4


def test_build_rows_group_of_one_gives_nothing(train, sol):
    text = train.grpo_model.TinyText()
    batch = [{"question": "q1", "answer": 1}, {"question": "q2", "answer": 1}]
    rows, _, _ = train.build_rows(sol, text, batch, _outs(["Answer: 1", "Answer: 0"]), 1)
    assert rows == [], "a group of one has no one to compare with"


def test_build_rows_unstopped_reply_has_no_end_token(train, sol):
    text = train.grpo_model.TinyText()
    batch = [{"question": "q1", "answer": 1}]
    outs = [{"tokens": [7], "text": "Answer: 1", "stopped": False},
            {"tokens": [8], "text": "Answer: 1", "stopped": True}]  # fmt: skip
    rows, advs, rewards = train.build_rows(sol, text, batch, outs, 2)
    assert rewards == [0.0, 1.0], "cut off at the token limit: no reward, even if right"
    assert rows[0][1] == [7], "and nothing is added to what it wrote"


# --- Review Focus 3: the reference is the starting model ---


def test_reference_is_the_starting_model(train, sol, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    gm = train.grpo_model
    model, text = gm.load_model(tiny=True)
    gm.add_adapter(model)
    rows = [(text.prompt_ids("What is 2 + 2?"), [9, 10, 11, text.end_id]),
            (text.prompt_ids("And 3 + 3?"), [12, text.end_id])]  # fmt: skip
    lp, mask = train.token_logps(model, rows)
    ref = train.reference_logps(model, rows)
    assert all(m.scale == gm.LORA_SCALE for m in gm.lora_layers(model)), "adapter back on"
    _, kl, _ = sol.grpo_loss(lp, lp, ref, mx.array([1.0, -1.0]), mask, 0.04)
    assert float(kl) < 1e-6, "a fresh adapter (B = 0) hasn't moved: KL to the reference is 0"
    # Move the adapter: the policy changes, the reference doesn't.
    for m in gm.lora_layers(model):
        m.lora_b = mx.ones_like(m.lora_b) * 0.05
    lp2, _ = train.token_logps(model, rows)
    ref2 = train.reference_logps(model, rows)
    assert float(mx.abs(ref2 - ref).max()) < 1e-4, "the reference never moves"
    assert float(mx.abs(lp2 - lp).max()) > 1e-3, "the policy does"


def test_token_logps_mask_covers_the_reply_only(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    model, text = train.grpo_model.load_model(tiny=True)
    rows = [([2, 5, 6, 3], [9, 10, 1]), ([2, 5, 3], [9, 1])]
    lp, mask = train.token_logps(model, rows)
    assert lp.shape == mask.shape
    assert mask.sum(axis=1).tolist() == [3, 2], "one mask entry per reply token, none for prompt"


# --- Review Focus 4: a stale cache is never reused ---


def test_eval_key_changes_with_what_it_depends_on(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    out = tmp_path / "m13"
    out.mkdir(parents=True)
    (out / "problems.json").write_text(json.dumps({"test": [1]}))
    k1 = train.eval_key("before", tiny=False)
    assert train.eval_key("before", tiny=False) == k1
    assert train.eval_key("before", tiny=True) != k1
    (out / "problems.json").write_text(json.dumps({"test": [2]}))
    assert train.eval_key("before", tiny=False) != k1, "new problems, new measurement"
    adapter = tmp_path / "a"
    adapter.mkdir()
    (adapter / "adapters.safetensors").write_bytes(b"one")
    a1 = train.eval_key("after", tiny=False, adapter=adapter)
    (adapter / "adapters.safetensors").write_bytes(b"two")
    assert train.eval_key("after", tiny=False, adapter=adapter) != a1, "retrained, re-measured"


def test_load_cached_ignores_a_different_key(train, tmp_path):
    f = tmp_path / "before.json"
    f.write_text(json.dumps({"key": "old", "greedy": []}))
    assert train.load_cached(f, "new") is None
    assert train.load_cached(f, "old") == {"key": "old", "greedy": []}


# --- scoring and the pass rule ---


def test_score_eval_uses_your_reward_and_pass_at_k(train, sol, m11sol):
    test = [{"question": "a", "answer": 1}, {"question": "b", "answer": 2}]
    gens = {
        "greedy": [{"text": "Answer: 1", "stopped": True, "n_tokens": 4},
                   {"text": "Answer: 3", "stopped": True, "n_tokens": 6}],
        "samples": [[{"text": "Answer: 1", "stopped": True}, {"text": "x", "stopped": True}],
                    [{"text": "Answer: 0", "stopped": True}] * 2],
        "mmlu_logprobs": [{"A": 0.0, "B": -1.0, "C": -1.0, "D": -1.0}],
    }  # fmt: skip
    per = train.score_eval(sol, m11sol, gens, test, [{"answer": "A"}], k=2)
    assert per["accuracy"] == [1.0, 0.0]
    assert per["format_rate"] == [1.0, 1.0]
    assert per["length"] == [4.0, 6.0]
    assert per["pass_at_1"] == [0.5, 0.0] and per["pass_at_k"] == [1.0, 0.0]
    assert per["mmlu"] == [1.0]


def test_compare_gives_every_metric_an_interval(train, sol, m11sol):
    rng = __import__("random").Random(0)
    test = [{"question": str(i), "answer": i % 3} for i in range(30)]

    def gens():
        return {
            "greedy": [{"text": f"Answer: {rng.randint(0, 2)}", "stopped": True, "n_tokens": 5}
                       for _ in test],
            "samples": [[{"text": f"Answer: {rng.randint(0, 2)}", "stopped": True}] * 4
                        for _ in test[:10]],
            "mmlu_logprobs": [{"A": 0.0, "B": -rng.random(), "C": -1.0, "D": -1.0}] * 5,
        }  # fmt: skip

    mmlu = [{"answer": "AB"[i % 2]} for i in range(5)]
    r = train.compare(sol, m11sol, gens(), gens(), test, mmlu, 4)
    for model in ("before", "after"):
        for name, m in r["models"][model].items():
            assert m["low"] <= m["value"] <= m["high"], f"{model} {name}: {m}"
    for name, d in r["diffs"].items():
        assert d["low"] <= d["diff"] <= d["high"], f"difference {name}: {d}"
    assert set(r["pass"]) == {"improved", "worse", "passed"}


def test_a_stretch_run_leaves_the_graded_run_alone(train, tmp_path, monkeypatch):
    monkeypatch.setenv("FTCOURSE_OUTPUTS", str(tmp_path))
    graded = train.run_dir(_args(tiny=False, group=train.GROUP)) / "run.json"
    for kw in ({"beta": 0.0}, {"group": 2}):
        folder = train.run_dir(_args(tiny=False, **{"group": train.GROUP, **kw}))
        assert folder / "run.json" != graded and folder.parent == graded.parent


@pytest.mark.parametrize(
    "acc_low, fmt_high, mmlu_high, passed",
    [(0.02, 0.0, 0.01, True), (-0.01, 0.0, 0.01, False), (0.02, -0.01, 0.01, False),
     (0.02, 0.0, -0.001, False)],
)  # fmt: skip
def test_pass_conditions(train, acc_low, fmt_high, mmlu_high, passed):
    diffs = {"accuracy": {"low": acc_low, "high": 0.2},
             "format_rate": {"low": -0.05, "high": fmt_high},
             "mmlu": {"low": -0.05, "high": mmlu_high}}  # fmt: skip
    assert train.pass_conditions(diffs)["passed"] is passed


# --- plain messages when a step fails ---


def test_a_step_killed_for_memory_says_so(train, monkeypatch):
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=-9))
    with pytest.raises(train.StageFailed, match="memory"):
        train.run_child("train", _args())


def test_a_failing_step_prints_a_plain_message(train, monkeypatch, capsys):
    monkeypatch.setattr(train.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=1))
    with pytest.raises(train.StageFailed, match="train step stopped"):
        train.run_child("train", _args())


# --- final review fixes ---


def test_group_size_keeps_the_answers_per_step(train):
    """--group 2 should change how answers are grouped, not how much is trained: 64 a step."""
    assert train.problems_per_step(train.GROUP, tiny=False) == train.PROMPTS_PER_STEP
    assert train.problems_per_step(2, tiny=False) * 2 == train.PROMPTS_PER_STEP * train.GROUP
    assert train.problems_per_step(4, tiny=True) == train.TINY["per_step"]
