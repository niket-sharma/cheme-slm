"""Graders for the ChemE benchmark (SPEC §7.3, fast plan F1-01).

Grading prefers a **structured final answer**, in either form:

* a JSON response (or a fenced ```json block) with ``{"answer": {"value": 12.5, "unit":
  "kg/h"}}`` or ``{"answer": {"label": "missing_data"}}``;
* a line ``FINAL: 12.5 kg/h`` / ``Final answer: missing_data``.

If neither is present, a **free-text fallback** collects every candidate quantity that is
dimensionally compatible with the reference unit (bare numbers only when the reference is
dimensionless), converts each to the reference unit and **rejects the response if the
candidates disagree**. It never picks whichever candidate matches the gold value.

Numeric correctness is ``|x - ref| <= atol + rtol*|ref|`` after unit conversion. Absolute
temperatures (``degC``) and temperature differences (``delta_degC``/``K``) are distinct units,
so "65 °C" is not accepted for a 65 K temperature rise.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import pint

from cheme_slm.evaluation.schema import LABELS, Item, LabelAnswer, NumericAnswer
from cheme_slm.evaluation.units import (
    UnitParseError,
    compatible,
    convert,
    parse_unit,
    within_tolerance,
)

_NUM = r"[-+−]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUM_RE = re.compile(rf"(?<![\w.]){_NUM}")
# A unit token directly after a number: letters/°/%/µ first, then unit-ish characters.
_UNIT_RE = re.compile(r"\s?([A-Za-z°ºµ%℃][A-Za-z0-9°ºµ%/*^·()_\-]*(?:\s?/\s?[A-Za-z][\w()*^]*)?)")
# English words that pint would read as units ("at" = technical atmosphere, "a" = year).
_NOT_UNITS = {"a", "at", "in", "as"}
_FINAL_RE = re.compile(r"^\s*(?:final answer|final)\s*[:=]\s*(.+?)\s*$", re.I | re.M)
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)

_LABEL_PATTERNS = {
    "missing_data": re.compile(
        r"\bmissing\b|\binsufficient\b|not enough (?:information|data)"
        r"|\bnot (?:given|provided|specified|stated)\b"
        r"|cannot be (?:determined|calculated|computed)",
        re.I,
    ),
    "infeasible": re.compile(
        r"\binfeasible\b|\bimpossible\b|not (?:physically )?possible|temperature cross"
        r"|\bviolates?\b",
        re.I,
    ),
    "inconsistent": re.compile(
        r"\binconsistent\b|\bcontradict|do(?:es)? not (?:sum|add up)|don't (?:sum|add up)",
        re.I,
    ),
}


@dataclass(frozen=True)
class Grade:
    correct: bool
    method: str  # "structured" | "free_text"
    reason: str  # "ok" or a failure reason
    value: float | None = None  # response value converted to the reference unit
    label: str | None = None


@dataclass(frozen=True)
class _Parsed:
    """A response's final answer: a quantity, a label, or a failure reason."""

    value: float | None = None
    unit: str | None = None
    label: str | None = None
    error: str | None = None


def _to_float(text: str) -> float:
    return float(text.replace(",", "").replace("−", "-"))


def _parse_number_unit(text: str) -> _Parsed:
    text = text.strip().rstrip(".;")
    m = re.fullmatch(rf"({_NUM})\s*(.*)", text)
    if not m:
        return _Parsed(error="unparseable_final")
    unit = m.group(2).strip() or "dimensionless"
    return _Parsed(value=_to_float(m.group(1)), unit=unit)


def _parse_label(text: str) -> str | None:
    norm = re.sub(r"[\s\-]+", "_", text.strip().rstrip(".").lower())
    return norm if norm in LABELS else None


def _from_json(obj: object) -> _Parsed | None:
    if not isinstance(obj, dict) or not isinstance(obj.get("answer"), dict):
        return None
    ans = obj["answer"]
    if "label" in ans:
        label = _parse_label(str(ans["label"]))
        return _Parsed(label=label) if label else _Parsed(error="unknown_label")
    if "value" in ans:
        v = ans["value"]
        if isinstance(v, bool) or not isinstance(v, int | float):
            return _Parsed(error="unparseable_final")
        unit = ans.get("unit") or "dimensionless"
        return _Parsed(value=float(v), unit=str(unit))
    return _Parsed(error="unparseable_final")


def parse_structured(response: str) -> _Parsed | None:
    """Return the structured final answer, or None if the response has none."""
    for candidate in (response.strip(), *_FENCE_RE.findall(response)):
        try:
            parsed = _from_json(json.loads(candidate))
        except (json.JSONDecodeError, ValueError):
            continue
        if parsed is not None:
            return parsed
    finals = _FINAL_RE.findall(response)
    if not finals:
        return None
    parsed = []
    for f in finals:
        label = _parse_label(f)
        parsed.append(_Parsed(label=label) if label else _parse_number_unit(f))
    if len({(p.value, p.unit, p.label, p.error) for p in parsed}) > 1:
        return _Parsed(error="conflict")
    return parsed[0]


def extract_quantities(text: str) -> list[tuple[float, str | None]]:
    """Every number in ``text`` with the unit that directly follows it (None if no unit)."""
    out: list[tuple[float, str | None]] = []
    for m in _NUM_RE.finditer(text):
        unit = None
        um = _UNIT_RE.match(text, m.end())
        if um:
            token = um.group(1).rstrip(".,;:)")
            if token.lower() not in _NOT_UNITS:
                try:
                    parse_unit(token)
                    unit = token
                except UnitParseError:
                    unit = None
        out.append((_to_float(m.group(0)), unit))
    return out


def _check_numeric(value: float, unit: str, ref: NumericAnswer, method: str) -> Grade:
    try:
        parse_unit(unit)
    except UnitParseError:
        return Grade(False, method, "bad_unit")
    if unit == "dimensionless" and not compatible("dimensionless", ref.unit):
        return Grade(False, method, "missing_unit")
    try:
        x = convert(value, unit, ref.unit)
    except pint.DimensionalityError:
        return Grade(False, method, "unit_mismatch")
    ok = within_tolerance(x, ref.value, ref.atol, ref.rtol)
    return Grade(ok, method, "ok" if ok else "wrong_value", value=x)


def _free_text_numeric(response: str, ref: NumericAnswer) -> Grade:
    method = "free_text"
    dimless = compatible("dimensionless", ref.unit)
    values: list[float] = []
    for value, unit in extract_quantities(response):
        if unit is None:
            if dimless:
                values.append(convert(value, "dimensionless", ref.unit))
            continue
        if compatible(unit, ref.unit):
            values.append(convert(value, unit, ref.unit))
    if not values:
        return Grade(False, method, "no_answer")
    first = values[0]
    for v in values[1:]:
        if not within_tolerance(v, first, ref.atol, ref.rtol):
            return Grade(False, method, "conflict")
    ok = within_tolerance(first, ref.value, ref.atol, ref.rtol)
    return Grade(ok, method, "ok" if ok else "wrong_value", value=first)


def _free_text_label(response: str, ref: LabelAnswer) -> Grade:
    found = {lab for lab, pat in _LABEL_PATTERNS.items() if pat.search(response)}
    if not found:
        return Grade(False, "free_text", "no_answer")
    if len(found) > 1:
        return Grade(False, "free_text", "conflict")
    (label,) = found
    ok = label == ref.label
    return Grade(ok, "free_text", "ok" if ok else "wrong_label", label=label)


def grade(item: Item, response: str) -> Grade:
    """Grade one response against one benchmark item."""
    ref = item.answer
    parsed = parse_structured(response)
    if parsed is not None:
        method = "structured"
        if parsed.error:
            return Grade(False, method, parsed.error)
        if isinstance(ref, LabelAnswer):
            if parsed.label is None:
                return Grade(False, method, "numeric_for_label")
            ok = parsed.label == ref.label
            return Grade(ok, method, "ok" if ok else "wrong_label", label=parsed.label)
        if parsed.label is not None:
            return Grade(False, method, "label_for_numeric", label=parsed.label)
        assert parsed.value is not None and parsed.unit is not None
        return _check_numeric(parsed.value, parsed.unit, ref, method)
    if isinstance(ref, LabelAnswer):
        return _free_text_label(response, ref)
    return _free_text_numeric(response, ref)
