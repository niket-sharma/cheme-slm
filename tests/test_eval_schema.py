import copy
import json
import shutil
from pathlib import Path

import pytest

from cheme_slm.evaluation.schema import ItemError, LabelAnswer, NumericAnswer, parse_item
from cheme_slm.evaluation.validate import main, validate_suite

ROOT = Path(__file__).resolve().parents[1]
SUITE = ROOT / "evaluation" / "cheme"

BASE = {
    "id": "x-001",
    "family": "fam_a",
    "category": "balances",
    "split": "dev",
    "question": "What is the outlet flow?",
    "inputs": {"F": {"value": 100, "unit": "kg/h"}, "note": "steady"},
    "basis": "mass",
    "assumptions": ["steady state"],
    "answer": {"type": "numeric", "value": 40.0, "unit": "kg/h", "atol": 0.0, "rtol": 0.01},
    "allowed_tools": ["calculator"],
    "references": ["textbook"],
    "difficulty": "easy",
    "reviewed": False,
}


def _item(**over):
    raw = copy.deepcopy(BASE)
    raw.update(over)
    return raw


def test_valid_item_parses():
    it = parse_item(_item())
    assert isinstance(it.answer, NumericAnswer) and it.answer.unit == "kg/h"
    lab = parse_item(_item(answer={"type": "label", "label": "missing_data"}))
    assert isinstance(lab.answer, LabelAnswer)


@pytest.mark.parametrize(
    "over, match",
    [
        ({"category": "astrology"}, "category"),
        ({"split": "train"}, "split"),
        ({"difficulty": "extreme"}, "difficulty"),
        ({"allowed_tools": ["internet"]}, "unknown tools"),
        ({"allowed_tools": []}, "must not be empty"),
        ({"references": []}, "must not be empty"),
        ({"reviewed": "yes"}, "reviewed"),
        ({"reviewed": True}, "reviewer"),
        ({"bogus": 1}, "unknown keys"),
        ({"answer": {"type": "label", "label": "dunno"}}, "label"),
        ({"answer": {"type": "essay"}}, "unknown answer type"),
        ({"inputs": {"F": {"value": 1, "unit": "furlongs_per_blorp"}}}, "unit"),
        ({"inputs": {"F": {"value": True, "unit": "kg"}}}, "finite number"),
    ],
)
def test_bad_items_rejected(over, match):
    with pytest.raises(ItemError, match=match):
        parse_item(_item(**over))


def test_missing_key_rejected():
    raw = _item()
    del raw["basis"]
    with pytest.raises(ItemError, match="missing keys"):
        parse_item(raw)


@pytest.mark.parametrize(
    "answer, match",
    [
        ({"type": "numeric", "value": 1, "unit": "kg", "atol": -1, "rtol": 0}, "non-negative"),
        ({"type": "numeric", "value": 1, "unit": "kg", "atol": 0, "rtol": 0}, "tolerance"),
        ({"type": "numeric", "value": 0, "unit": "kg", "atol": 0, "rtol": 0.1}, "tolerance"),
        ({"type": "numeric", "value": float("nan"), "unit": "kg", "atol": 1, "rtol": 0}, "finite"),
        ({"type": "numeric", "value": 1, "unit": "zorks", "atol": 1, "rtol": 0}, "parse"),
        ({"type": "numeric", "value": 1, "unit": "kg", "atol": 1}, "missing"),
    ],
)
def test_bad_numeric_answers(answer, match):
    with pytest.raises(ItemError, match=match):
        parse_item(_item(answer=answer))


def test_reviewed_item_with_reviewer_ok():
    assert parse_item(_item(reviewed=True, reviewer="NS")).reviewed


# --- suite validation ----------------------------------------------------------------------------


def test_shipped_suite_is_valid():
    rep = validate_suite(SUITE)
    assert rep.ok, rep.errors
    assert rep.items >= 25
    assert rep.per_split["dev"] > 0 and rep.per_split["test"] > 0
    # Edge cases the spec requires: zero-valued answers and declined (label) answers.
    assert rep.per_answer_type.get("LabelAnswer", 0) >= 3


def test_shipped_suite_has_required_edge_cases():
    items = [json.loads(line) for f in ("dev", "test") for line in (SUITE / f"{f}.jsonl").open()]
    labels = {i["answer"]["label"] for i in items if i["answer"]["type"] == "label"}
    assert {"missing_data", "infeasible", "inconsistent"} <= labels
    assert any(i["answer"]["type"] == "numeric" and i["answer"]["value"] == 0 for i in items)


def test_shipped_suite_not_reviewed_yet_fails_require_reviewed():
    # Agent-drafted items are reviewed: false; the F1-03 gate must not pass on them.
    assert not validate_suite(SUITE, require_reviewed=True).ok


def _write_suite(tmp: Path, dev: list[dict], test: list[dict], min_items=1, min_families=1):
    tmp.mkdir(parents=True, exist_ok=True)
    for name, items in (("dev", dev), ("test", test)):
        (tmp / f"{name}.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
    (tmp / "manifest.yaml").write_text(
        f"name: t\nversion: 0\nmin_items: {min_items}\nmin_families: {min_families}\n"
    )
    return tmp


def test_family_leak_between_splits_fails(tmp_path):
    suite = _write_suite(
        tmp_path, [_item()], [_item(id="x-002", split="test")]
    )  # same family in both
    rep = validate_suite(suite)
    assert any("both dev and test" in e for e in rep.errors)


def test_split_field_must_match_file(tmp_path):
    suite = _write_suite(tmp_path, [_item(split="test")], [_item(id="t", family="b", split="test")])
    assert any("stored in dev.jsonl" in e for e in validate_suite(suite).errors)


def test_duplicate_ids_fail(tmp_path):
    suite = _write_suite(tmp_path, [_item()], [_item(family="b", split="test")])
    assert any("duplicate" in e for e in validate_suite(suite).errors)


def test_floors_from_manifest_and_flags(tmp_path):
    suite = _write_suite(
        tmp_path, [_item()], [_item(id="t", family="b", split="test")], min_items=3
    )
    assert any("items < required 3" in e for e in validate_suite(suite).errors)
    ok = _write_suite(tmp_path / "ok", [_item()], [_item(id="t", family="b", split="test")])
    assert validate_suite(ok).ok
    assert not validate_suite(ok, min_families=3).ok
    assert main([str(ok)]) == 0
    assert main([str(ok), "--min-items", "5"]) == 1


def test_malformed_json_line_reported(tmp_path):
    suite = _write_suite(tmp_path, [_item()], [_item(id="t", family="b", split="test")])
    with (suite / "dev.jsonl").open("a") as f:
        f.write("{not json\n")
    assert any("invalid JSON" in e for e in validate_suite(suite).errors)


def test_missing_file_reported(tmp_path):
    shutil.copytree(SUITE, tmp_path / "s")
    (tmp_path / "s" / "test.jsonl").unlink()
    assert any("missing" in e for e in validate_suite(tmp_path / "s").errors)
