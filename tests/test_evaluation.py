"""F7-01: evaluation harness, decline mapping, tools-only adapters, report, assistant gate."""

import dataclasses
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cheme_slm.application.service import ApplicationService, Generation
from cheme_slm.config import ConfigError, load_application_config, load_comparison_config
from cheme_slm.evaluation import harness as H
from cheme_slm.evaluation.application import split_system
from cheme_slm.evaluation.report import render
from cheme_slm.evaluation.schema import load_items
from cheme_slm.inference.bundle import chat_template
from cheme_slm.posttrain.formatting import IM_END
from cheme_slm.tokenization.adapter import ChemeTokenizer
from cheme_slm.tools.release_gate import gate_assistant

ROOT = Path(__file__).resolve().parents[1]
TEST = load_items(ROOT / "evaluation" / "cheme" / "test.jsonl")
EXAMPLES = json.loads((ROOT / "examples" / "streams.json").read_text())


def rows(spec):
    """spec: {family: [bools]} -> harness rows."""
    return [
        {"family": f, "correct": c, "kind": "numeric", "latency_s": 0.1, "reason": "x"}
        for f, cs in spec.items()
        for c in cs
    ]


# --- bootstrap -----------------------------------------------------------------------------------


def test_bootstrap_degenerate_and_deterministic():
    assert H.family_bootstrap(rows({"a": [True] * 3, "b": [True] * 2}), 500, 1, 0.95) == (1.0, 1.0)
    r = rows({"a": [True, False], "b": [False] * 3, "c": [True] * 4})
    assert H.family_bootstrap(r, 500, 7, 0.95) == H.family_bootstrap(r, 500, 7, 0.95)
    lo, hi = H.family_bootstrap(r, 2000, 7, 0.95)
    assert 0.0 <= lo < 5 / 9 < hi <= 1.0


def test_family_cluster_interval_is_wider_than_item_level():
    # Two families, one all right and one all wrong: the families, not the items, are the units.
    r = rows({"a": [True] * 20, "b": [False] * 20})
    lo, hi = H.family_bootstrap(r, 2000, 3, 0.95)
    assert lo == 0.0 and hi == 1.0


def test_summarize_denominators():
    r = rows({"a": [True, False], "b": [True]})
    r[2]["kind"] = "label"
    s = H.summarize(r, reps=200, seed=1, ci=0.95)
    assert (s["correct"], s["n"]) == (2, 3)
    assert s["numeric"] == {"correct": 1, "n": 2, "accuracy": 0.5}
    assert s["label"]["n"] == 1 and s["by_family"]["a"]["n"] == 2


# --- decline mapping -----------------------------------------------------------------------------


def resp(**kw):
    base = dict(answer="Request rejected.", error_code=None, validation_status="ok")
    return SimpleNamespace(**{**base, **kw})


@pytest.mark.parametrize(
    ("kw", "label"),
    [
        ({"error_code": "infeasible", "validation_status": "tool_error"}, "infeasible"),
        ({"error_code": "inconsistent", "validation_status": "tool_error"}, "inconsistent"),
        ({"validation_status": "missing_input"}, "missing_data"),
        # rejections of a bad model request say nothing about the question: no label credit
        ({"error_code": "invented_input", "validation_status": "invalid_tool_call"}, None),
        ({"error_code": "invalid_tool_call", "validation_status": "invalid_tool_call"}, None),
        ({"error_code": "dimension_mismatch", "validation_status": "tool_error"}, None),
    ],
)
def test_app_response_text_labels(kw, label):
    text = H.app_response_text(resp(**kw))
    assert (f"FINAL: {label}" in text) if label else ("FINAL:" not in text)


# --- tools only ----------------------------------------------------------------------------------


def test_tools_only_matches_every_covered_test_item():
    """The allowlisted tools agree with the independently computed benchmark answers."""
    out = H.run_system(H.ToolsOnly(), TEST)
    covered = [r for r in out if r["meta"]["covered"]]
    assert len(covered) >= 10
    assert all(r["correct"] for r in covered), [r for r in covered if not r["correct"]]
    assert not any(r["correct"] for r in out if not r["meta"]["covered"])


# --- report --------------------------------------------------------------------------------------


def fake_result(reviewed):
    s = H.summarize(rows({"a": [True, False]}), reps=200, seed=1, ci=0.95)
    s["capability"] = "model"
    return {
        "suite": {"path": "x", "split": "test", "items": 2, "families": 1, "numeric": 2,
                  "reviewed": reviewed},
        "systems": {"base": s},
        "system_info": {"base": {"checkpoint": "c"}},
        "generated_at": "now", "device": "cpu", "git_commit": "abc",
        "config": {"bootstrap_reps": 200, "retrieval_recall": {"query_template": "q"}},
        "retrieval_recall": None,
    }  # fmt: skip


def test_report_marks_unreviewed_suites_provisional():
    r = [dict(x, system="base", id=f"i{n}", response="r") for n, x in
         enumerate(rows({"a": [True, False]}))]  # fmt: skip
    md = render(fake_result(0), r, 2)
    assert "Provisional" in md and "| `base` | model | 1/2 |" in md
    assert "Fast-track limits" in md and "exact-match only" in md
    assert "Provisional" not in render(fake_result(2), r, 2)


def test_comparison_config():
    cfg = load_comparison_config(ROOT / "configs" / "comparison.yaml")
    assert cfg.split == "test"
    ids = {r.id for r in cfg.references}
    assert {"smollm-135m", "qwen3-0.6b"} <= ids and set(cfg.systems) >= ids
    assert all(len(r.revision) == 40 for r in cfg.references)
    bad = cfg.__class__(**{**cfg.__dict__, "split": "dev"})
    with pytest.raises(ConfigError):
        bad.validate()


def test_comparison_t2_adds_rows_and_changes_nothing_else():
    a = load_comparison_config(ROOT / "configs" / "comparison.yaml")
    b = load_comparison_config(ROOT / "configs" / "comparison_t2.yaml")
    new = [s for s in b.systems if s.startswith("t2_")]
    assert new == ["t2_base", "t2_sft", "t2_app_direct", "t2_app_grounded", "t2_app_calculate"]
    assert tuple(s for s in b.systems if s not in new) == a.systems
    assert dataclasses.replace(b, systems=a.systems, variants=()) == a
    assert split_system("t2_app_direct", b) == ("t2", "app_direct")
    assert split_system("app_direct", b) == ("", "app_direct")
    assert split_system("tools_only", b) == ("", "tools_only")
    with pytest.raises(ConfigError):
        dataclasses.replace(a, systems=(*a.systems, "t2_sft")).validate()
    with pytest.raises(ConfigError):
        dataclasses.replace(b, variants=b.variants * 2).validate()


def test_t2_application_differs_only_in_the_bundle():
    a = load_application_config(ROOT / "configs" / "application.yaml")
    b = load_application_config(ROOT / "configs" / "application_t2.yaml")
    assert b.bundle == "artifacts/releases/t2"
    assert dataclasses.replace(b, bundle=a.bundle) == a


# --- assistant gate ------------------------------------------------------------------------------

TOK = ChemeTokenizer.load(ROOT / "artifacts" / "tokenizer")


class Fake:
    backend_id, model_version, max_seq_len = "fake", "fake@test", 2048

    def __init__(self, reply):
        self.tokenizer, self.chat_template, self.reply = TOK, chat_template(), reply

    def generate(self, ids, max_new_tokens):
        return Generation(self.reply + IM_END, len(ids), 5, "stop")


def gate(tmp_path, reply, comparison=True, model_passed=True):
    run = tmp_path / "run"
    run.mkdir()
    (run / "gate_model.json").write_text(json.dumps({"passed": model_passed}))
    svc = ApplicationService(Fake(reply), None, max_new_tokens=32, max_question_chars=500,
                             passage_max_words=80, max_source_tokens=600, min_support=0.7,
                             number_rtol=1e-6)  # fmt: skip
    comp = tmp_path / "comparison.json"
    if comparison:
        need = (*("base", "sft", "app_direct", "app_grounded", "app_calculate", "tools_only"),
                "ref")  # fmt: skip
        systems = {s: {"correct": 1, "n": 3} for s in need}
        comp.write_text(json.dumps({"suite": {"items": 3, "reviewed": 0}, "systems": systems}))
    lic = tmp_path / "LIC.md"
    lic.write_text("awaiting sign-off")
    return gate_assistant(run, svc, EXAMPLES, comp, ("ref",), lic)


def by_name(res):
    return {c["name"]: c["ok"] for c in res["checks"]}


def test_gate_assistant_checks(tmp_path):
    res = gate(tmp_path, "Outlet total 150 kg/h.\nFINAL: 150 kg/h")
    ok = by_name(res)
    assert ok["model gate passed"] and ok["demo direct"]
    assert ok["demo calculate (balance residual <= 1e-9)"]
    assert ok["demo invalid request -> structured error"]
    assert ok["comparison table with denominators"]
    # no retriever in this fake service: grounded cannot cite a real chunk, so the gate fails
    assert not ok["demo grounded with a real citation"] and not res["passed"]
    assert any("not human-reviewed" in p for p in res["provisional"])
    assert any("licenses" in p for p in res["provisional"])


def test_gate_assistant_needs_comparison_and_model_gate(tmp_path):
    res = gate(tmp_path, "x", comparison=False, model_passed=False)
    ok = by_name(res)
    assert not ok["comparison table with denominators"] and not ok["model gate passed"]
