"""M16's task.py: task folders, the data check, the dataset card and scoring."""

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
MODULE = ROOT / "modules" / "m16_capstone"
GUIDED = MODULE / "data" / "expenses"
BYO = ROOT / "tests" / "data" / "m16_byo"
sys.path.insert(0, str(MODULE))

import task  # noqa: E402

from common.checkpoint import load_exercise  # noqa: E402


@pytest.fixture(scope="module")
def ex(monkeypatch_module):
    return load_exercise(MODULE)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    mp.setenv("FTCOURSE_SOLUTIONS", "1")
    yield mp
    mp.undo()


def copy(src, tmp_path):
    dst = tmp_path / src.name
    shutil.copytree(src, dst)
    return dst


def test_guided_task_loads():
    t = task.load_task(GUIDED)
    assert t.name == "expenses"
    assert list(t.runs) == ["run1", "run2"]
    assert t.ship == "run2" and t.slice_key == "slice" and t.entity == "vendor"
    assert t.slice_scores == ["exact", "date"]
    assert [f["name"] for f in t.schema["fields"]][0] == "vendor"
    assert t.score_fn is None


def test_guided_data_checks_clean(ex):
    check = task.check_data(ex, task.load_task(GUIDED))
    assert check["ok"], check["problems"]
    assert check["leakage"]["run1"]["exact"] == 0
    test_rows = task.rows(GUIDED / "test.jsonl")
    test_v = {r["gold"]["vendor"] for r in test_rows}
    train_v = {r["gold"]["vendor"] for r in task.rows(GUIDED / "dated.jsonl")}
    share = len(test_v & train_v) / len(test_v)
    assert 0 < share < 1
    assert check["leakage"]["run1"]["vendor_overlap"] == pytest.approx(share)


def test_bad_gold_is_named_with_file_and_line(ex, tmp_path):
    folder = copy(GUIDED, tmp_path)
    lines = (folder / "dated.jsonl").read_text().splitlines()
    row = json.loads(lines[6])
    row["gold"]["date"] = "2026-02-30"
    lines[6] = json.dumps(row)
    (folder / "dated.jsonl").write_text("\n".join(lines) + "\n")
    check = task.check_data(ex, task.load_task(folder))
    assert not check["ok"]
    assert any("dated.jsonl:7" in p and "date" in p for p in check["problems"])


def test_test_text_in_training_is_a_problem(ex, tmp_path):
    folder = copy(GUIDED, tmp_path)
    leaked = (folder / "test.jsonl").read_text().splitlines()[0]
    with (folder / "mixed.jsonl").open("a") as f:
        f.write(leaked + "\n")
    check = task.check_data(ex, task.load_task(folder))
    assert not check["ok"]
    assert check["leakage"]["run2"]["exact"] == 1
    assert any("mixed.jsonl" in p and "test" in p for p in check["problems"])


def test_broken_json_line_is_named(tmp_path):
    folder = copy(GUIDED, tmp_path)
    with (folder / "valid.jsonl").open("a") as f:
        f.write("{not json\n")
    with pytest.raises(task.TaskError, match=r"valid.jsonl:51"):
        task.rows(folder / "valid.jsonl")


def test_missing_file_is_named(tmp_path):
    folder = copy(BYO, tmp_path)
    (folder / "test.jsonl").unlink()
    with pytest.raises(task.TaskError, match="test.jsonl"):
        task.load_task(folder)


def test_missing_task_toml_is_named(tmp_path):
    with pytest.raises(task.TaskError, match="task.toml"):
        task.load_task(tmp_path)


def test_bad_scorer_is_named(tmp_path):
    folder = copy(BYO, tmp_path)
    toml = (folder / "task.toml").read_text().replace("score.py:score", "score.py:nope")
    (folder / "task.toml").write_text(toml)
    with pytest.raises(task.TaskError, match="score.py"):
        task.load_task(folder)


def test_ship_must_be_a_run(tmp_path):
    folder = copy(BYO, tmp_path)
    (folder / "task.toml").write_text((folder / "task.toml").read_text() + '\nship = "run9"\n')
    with pytest.raises(task.TaskError, match="run9"):
        task.load_task(folder)


def test_byo_task_loads_and_scores(ex):
    t = task.load_task(BYO)
    assert t.schema is None and t.slice_key is None and t.ship == "run1"
    test_rows = task.rows(t.test)
    replies = [r["gold"] for r in test_rows[:3]] + ["nope"] * 3
    s = task.score_replies(ex, t, replies, test_rows)
    assert s["exact_rate"] == 0.5
    assert s["valid_rate"] is None and s["slices"] is None and s["fields"] == {}
    assert task.check_data(ex, t)["ok"]


def test_scores_by_field_and_slice(ex):
    t = task.load_task(GUIDED)
    test_rows = task.rows(t.test)[:4]
    keys = [f["name"] for f in t.schema["fields"]]
    replies = [ex.target(r["gold"], keys) for r in test_rows]
    wrong = dict(test_rows[1]["gold"], vendor="Nobody")
    replies[1] = ex.target(wrong, keys)
    s = task.score_replies(ex, t, replies, test_rows)
    assert s["valid_rate"] == 1.0 and s["exact_rate"] == 0.75
    assert s["fields"]["vendor"] == 0.75 and s["fields"]["amount"] == 1.0
    assert s["slices"]["exact"]["all"] == 0.75
    assert set(s["slices"]["vendor"]) == {"all"} | {r["slice"] for r in test_rows}
    assert [r["exact"] for r in s["rows"]] == [1.0, 0.0, 1.0, 1.0]


@pytest.mark.parametrize("reply", [
    None, "", "Sure! {}", "[1, 2]", '{"vendor": "x"', "```json\n{}\n```", '"text"', "{}",
    '{"vendor": "Uber", "date": null, "amount": true, "currency": "USD", "category": "travel",'
    ' "paid_with": null, "extra": 1}',
])  # fmt: skip
def test_garbage_replies_score_zero_never_raise(ex, reply):
    t = task.load_task(GUIDED)
    test_rows = task.rows(t.test)[:1]
    s = task.score_replies(ex, t, [reply], test_rows)
    assert s["exact_rate"] == 0.0 and s["valid_rate"] == 0.0
    assert set(s["rows"][0]) >= {"valid", "exact", "slice", "reply"}


def test_card(ex):
    t = task.load_task(GUIDED)
    card = task.card_markdown(t, task.check_data(ex, t))
    for want in ("# Dataset card: expenses", "dated.jsonl", "900", "test.jsonl", "200",
                 "currency", "JPY", "undated", "100", "Leakage", "make_data.py", "MIT",
                 "one expense per note"):  # fmt: skip
        assert want in card, want


def test_card_byo(ex):
    t = task.load_task(BYO)
    card = task.card_markdown(t, task.check_data(ex, t))
    assert "# Dataset card: m16_byo" in card and "train.jsonl" in card
    assert "not given" in card  # no [card] source in its task.toml


def test_json_schema():
    s = task.json_schema(task.load_task(GUIDED).schema)
    assert s["required"] == ["vendor", "date", "amount", "currency", "category", "paid_with"]
    assert s["additionalProperties"] is False
    assert s["properties"]["date"] == {"type": ["string", "null"], "pattern": task.DATE_PATTERN}
    import re

    assert re.match(task.DATE_PATTERN, "2026-12-31") and re.match(task.DATE_PATTERN, "2026-02-09")
    assert not re.match(task.DATE_PATTERN, "1765-28-20") and not re.match(
        task.DATE_PATTERN, "2026-00-10"
    )
    assert not re.match(task.DATE_PATTERN, "2026-01-32")
    assert s["properties"]["amount"] == {"type": "number"}
    assert s["properties"]["paid_with"]["enum"][-1] is None
    assert None not in s["properties"]["currency"]["enum"]


class Raises:
    """An exercises module whose parse_record raises, as a learner's might."""

    def __init__(self, ex):
        self.ex = ex

    def __getattr__(self, name):
        return getattr(self.ex, name)

    def parse_record(self, text):
        return text.split("\n", 1)[1]  # IndexError on a one-line reply


def test_an_exercise_that_raises_is_named(ex):
    t = task.load_task(GUIDED)
    test_rows = task.rows(t.test)[:1]
    with pytest.raises(
        task.ExerciseFailed, match=r"(?s)parse_record raised IndexError.*exercise 2"
    ):
        task.score_replies(Raises(ex), t, ['```{"a": 1}```'], test_rows)


def test_broken_schema_is_a_task_error(tmp_path):
    folder = copy(GUIDED, tmp_path)
    (folder / "schema.json").write_text("{not json")
    with pytest.raises(task.TaskError, match="schema.json"):
        task.load_task(folder)


def test_schema_field_without_nullable_is_a_task_error(tmp_path):
    folder = copy(GUIDED, tmp_path)
    schema = json.loads((folder / "schema.json").read_text())
    del schema["fields"][2]["nullable"]
    (folder / "schema.json").write_text(json.dumps(schema))
    with pytest.raises(task.TaskError, match=r"schema.json.*amount.*nullable"):
        task.load_task(folder)


def test_test_row_without_its_slice_is_a_task_error(tmp_path):
    folder = copy(GUIDED, tmp_path)
    lines = (folder / "test.jsonl").read_text().splitlines()
    row = json.loads(lines[4])
    del row["slice"]
    lines[4] = json.dumps(row)
    (folder / "test.jsonl").write_text("\n".join(lines) + "\n")
    with pytest.raises(task.TaskError, match=r"test.jsonl:5.*slice"):
        task.load_task(folder)
