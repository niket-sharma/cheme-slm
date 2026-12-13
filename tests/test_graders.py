import copy

import pytest

from cheme_slm.evaluation.graders import extract_quantities, grade
from cheme_slm.evaluation.schema import parse_item
from cheme_slm.evaluation.units import convert, normalize_unit, within_tolerance

BASE = {
    "id": "g-001",
    "family": "f",
    "category": "balances",
    "split": "dev",
    "question": "q",
    "inputs": {},
    "basis": "mass",
    "assumptions": [],
    "answer": {"type": "numeric", "value": 40.0, "unit": "kg/h", "atol": 0.0, "rtol": 0.01},
    "allowed_tools": ["calculator"],
    "references": ["r"],
    "difficulty": "easy",
    "reviewed": False,
}


def item(answer=None):
    raw = copy.deepcopy(BASE)
    if answer is not None:
        raw["answer"] = answer
    return parse_item(raw)


def num(value, unit, atol=0.0, rtol=0.01):
    return item({"type": "numeric", "value": value, "unit": unit, "atol": atol, "rtol": rtol})


def label(name):
    return item({"type": "label", "label": name})


# --- tolerance rule ------------------------------------------------------------------------------


def test_tolerance_rule_boundaries():
    assert within_tolerance(40.4, 40.0, 0.0, 0.01)  # |err| = 0.4 = rtol*|ref|
    assert not within_tolerance(40.41, 40.0, 0.0, 0.01)
    assert within_tolerance(0.5, 0.0, 0.5, 0.0)  # atol governs at zero
    assert not within_tolerance(float("nan"), 0.0, 1.0, 1.0)


# --- units ---------------------------------------------------------------------------------------


def test_unit_conversion_basics():
    assert convert(1, "kmol/h", "mol/s") == pytest.approx(1000 / 3600)
    assert convert(25, "°C", "K") == pytest.approx(298.15)
    assert convert(65, "delta_degC", "K") == pytest.approx(65)
    assert convert(40, "%", "dimensionless") == pytest.approx(0.4)
    assert convert(1, "m3/min", "m**3/s") == pytest.approx(1 / 60)


def test_gauge_suffix_is_label_not_conversion():
    for s in ("barg", "bar(g)", "bara", "psig", "kPa(a)"):
        assert normalize_unit(s) in {"bar", "psi", "kPa"}
    assert convert(1.52, "barg", "bar") == pytest.approx(1.52)


# --- structured answers --------------------------------------------------------------------------


def test_structured_final_line_with_unit_conversion():
    g = grade(num(40.0, "kg/h"), "Working...\nFINAL: 0.0111 kg/s")
    assert g.correct and g.method == "structured"
    assert g.value == pytest.approx(39.96)


def test_structured_json_and_fenced_json():
    assert grade(num(40.0, "kg/h"), '{"answer": {"value": 40.2, "unit": "kg/h"}}').correct
    resp = 'Here:\n```json\n{"answer": {"value": 39.7, "unit": "kg/h"}}\n```'
    assert grade(num(40.0, "kg/h"), resp).correct


def test_structured_wrong_value_and_wrong_dimension():
    assert grade(num(40.0, "kg/h"), "FINAL: 45 kg/h").reason == "wrong_value"
    assert grade(num(40.0, "kg/h"), "FINAL: 40 kmol/h").reason == "unit_mismatch"
    assert grade(num(40.0, "kg/h"), "FINAL: 40").reason == "missing_unit"


def test_structured_conflicting_final_lines_rejected():
    g = grade(num(40.0, "kg/h"), "FINAL: 40 kg/h\nFINAL: 50 kg/h")
    assert not g.correct and g.reason == "conflict"


def test_temperature_vs_difference_is_enforced():
    rise = num(65.0, "K", atol=0.01, rtol=0.0)
    assert grade(rise, "FINAL: 65 K").correct
    assert grade(rise, "FINAL: 65 delta_degC").correct
    assert not grade(rise, "FINAL: 65 °C").correct  # absolute 65 °C = 338.15 K
    absolute = num(80.33, "degF", atol=0.05, rtol=0.0)
    assert grade(absolute, "FINAL: 300 K").correct


def test_zero_valued_answer():
    zero = num(0.0, "kg/h", atol=1e-6, rtol=0.0)
    assert grade(zero, "FINAL: 0 kg/h").correct
    assert not grade(zero, "FINAL: 0.01 kg/h").correct


def test_labels_structured():
    assert grade(label("missing_data"), "FINAL: missing_data").correct
    assert grade(label("missing_data"), '{"answer": {"label": "missing data"}}').correct
    assert grade(label("infeasible"), "FINAL: missing_data").reason == "wrong_label"
    assert grade(label("infeasible"), "FINAL: 12 kg/h").reason == "numeric_for_label"
    assert grade(num(40.0, "kg/h"), "FINAL: missing_data").reason == "label_for_numeric"


# --- free-text fallback --------------------------------------------------------------------------


def test_free_text_single_consistent_answer():
    g = grade(num(40.0, "kg/h"), "The outlet carries 40 kg/h of product.")
    assert g.correct and g.method == "free_text"


def test_free_text_rejects_conflicting_numbers_even_if_one_matches():
    g = grade(num(40.0, "kg/h"), "The flow could be 40 kg/h or perhaps 55 kg/h.")
    assert not g.correct and g.reason == "conflict"


def test_free_text_same_value_in_two_units_is_not_a_conflict():
    g = grade(num(40.0, "kg/h"), "Product: 40 kg/h (0.01111 kg/s).")
    assert g.correct


def test_free_text_ignores_other_dimensions():
    g = grade(num(40.0, "kg/h"), "At 25 °C and 2 bar the outlet is 40 kg/h.")
    assert g.correct


def test_free_text_bare_numbers_only_for_dimensionless():
    assert grade(num(0.4, "dimensionless"), "The mass fraction is 0.40.").correct
    assert grade(num(0.4, "dimensionless"), "The mass fraction is 40%.").correct
    assert grade(num(40.0, "kg/h"), "The answer is 40.").reason == "no_answer"


def test_free_text_english_words_not_units():
    qs = extract_quantities("Use 2 at a time, 3 in total, 5 as before")
    assert all(u is None for _, u in qs)


def test_free_text_numbers_in_formulas_ignored():
    qs = extract_quantities("CO2 and H2O at 1,000.5 kg/h")
    assert qs == [(1000.5, "kg/h")]


def test_free_text_labels():
    assert grade(
        label("missing_data"), "The rate constant is not given, so V cannot be determined."
    ).correct
    assert grade(label("infeasible"), "This creates a temperature cross; infeasible.").correct
    assert grade(label("inconsistent"), "The mole fractions do not sum to one.").correct
    assert grade(label("infeasible"), "V = 10 m3").reason == "no_answer"
    both = grade(label("missing_data"), "Data are missing and the spec is infeasible.")
    assert both.reason == "conflict"


def test_every_shipped_item_grades_its_own_gold_answer():
    from pathlib import Path

    from cheme_slm.evaluation.schema import LabelAnswer, load_items

    suite = Path(__file__).resolve().parents[1] / "evaluation" / "cheme"
    for split in ("dev", "test"):
        for it in load_items(suite / f"{split}.jsonl"):
            a = it.answer
            resp = (
                f"FINAL: {a.label}" if isinstance(a, LabelAnswer) else f"FINAL: {a.value} {a.unit}"
            )
            assert grade(it, resp).correct, it.id
