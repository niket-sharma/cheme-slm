"""Benchmark item schema for the custom ChemE suite (SPEC §7.3, fast plan F1-01).

One JSON object per line in `evaluation/cheme/{dev,test}.jsonl`. Every item states its inputs,
basis, assumptions, expected answer, tolerance, allowed tools, references, difficulty and
problem family. Dev and test are split **by family**: a family never appears in both.

Expected answers are one of two kinds:

* ``numeric`` — ``{"type": "numeric", "value": float, "unit": str, "atol": float,
  "rtol": float}``. Correct iff ``|x - value| <= atol + rtol*|value|`` after converting the
  response to ``unit``. ``atol`` is in ``unit``. Temperature *differences* must use
  ``delta_degC``/``K``/``delta_degF``, never ``degC``; the grader treats ``degC`` as an
  absolute temperature, which is the point of the T-vs-ΔT family.
* ``label`` — ``{"type": "label", "label": one of LABELS}`` for edge cases where the right
  response is to decline a number: missing data, a physically infeasible specification, or
  inconsistent inputs.

Gauge vs absolute pressure is carried by the item's ``basis`` text, not by the unit: the grader
does not convert between gauge and absolute (that needs the local atmospheric pressure).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cheme_slm.evaluation.units import UnitParseError, parse_unit

SPLITS = ("dev", "test")
LABELS = ("missing_data", "infeasible", "inconsistent")
CATEGORIES = (
    "unit_conversion",
    "stoichiometry",
    "balances",
    "thermodynamics",
    "vle_separation",
    "heat_transfer",
    "fluids",
    "kinetics_reactor",
    "stream_record",
    "extraction",
)
TOOLS = ("none", "calculator", "units", "balances", "retrieval")
DIFFICULTIES = ("easy", "medium", "hard")

_REQUIRED = (
    "id",
    "family",
    "category",
    "split",
    "question",
    "inputs",
    "basis",
    "assumptions",
    "answer",
    "allowed_tools",
    "references",
    "difficulty",
    "reviewed",
)
_OPTIONAL = ("reviewer", "notes")


class ItemError(ValueError):
    """Raised for a malformed benchmark item."""


@dataclass(frozen=True)
class NumericAnswer:
    value: float
    unit: str
    atol: float
    rtol: float


@dataclass(frozen=True)
class LabelAnswer:
    label: str


Answer = NumericAnswer | LabelAnswer


@dataclass(frozen=True)
class Item:
    id: str
    family: str
    category: str
    split: str
    question: str
    inputs: dict[str, Any]
    basis: str
    assumptions: tuple[str, ...]
    answer: Answer
    allowed_tools: tuple[str, ...]
    references: tuple[str, ...]
    difficulty: str
    reviewed: bool
    reviewer: str | None = None
    notes: str | None = None


def _req_str(raw: dict, key: str, where: str) -> str:
    v = raw[key]
    if not isinstance(v, str) or not v.strip():
        raise ItemError(f"{where}: {key!r} must be a non-empty string")
    return v


def _str_list(raw: dict, key: str, where: str, allow_empty: bool) -> tuple[str, ...]:
    v = raw[key]
    if not isinstance(v, list) or not all(isinstance(s, str) and s.strip() for s in v):
        raise ItemError(f"{where}: {key!r} must be a list of non-empty strings")
    if not v and not allow_empty:
        raise ItemError(f"{where}: {key!r} must not be empty")
    return tuple(v)


def _number(v: Any, what: str, where: str) -> float:
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise ItemError(f"{where}: {what} must be a finite number, got {v!r}")
    return float(v)


def _parse_answer(raw: Any, where: str) -> Answer:
    if not isinstance(raw, dict) or "type" not in raw:
        raise ItemError(f"{where}: 'answer' must be an object with a 'type'")
    kind = raw["type"]
    if kind == "numeric":
        extra = set(raw) - {"type", "value", "unit", "atol", "rtol"}
        missing = {"value", "unit", "atol", "rtol"} - set(raw)
        if extra or missing:
            raise ItemError(f"{where}: numeric answer keys: missing {missing}, unknown {extra}")
        value = _number(raw["value"], "answer.value", where)
        atol = _number(raw["atol"], "answer.atol", where)
        rtol = _number(raw["rtol"], "answer.rtol", where)
        if atol < 0 or rtol < 0:
            raise ItemError(f"{where}: tolerances must be non-negative")
        if atol == 0 and (rtol == 0 or value == 0):
            raise ItemError(f"{where}: tolerance is zero for this value; set atol > 0")
        unit = raw["unit"]
        if not isinstance(unit, str):
            raise ItemError(f"{where}: answer.unit must be a string ('dimensionless' if none)")
        try:
            parse_unit(unit)
        except UnitParseError as e:
            raise ItemError(f"{where}: answer.unit {unit!r} does not parse: {e}") from e
        return NumericAnswer(value=value, unit=unit, atol=atol, rtol=rtol)
    if kind == "label":
        if set(raw) != {"type", "label"}:
            raise ItemError(f"{where}: label answer must have exactly 'type' and 'label'")
        if raw["label"] not in LABELS:
            raise ItemError(f"{where}: label {raw['label']!r} not in {LABELS}")
        return LabelAnswer(label=raw["label"])
    raise ItemError(f"{where}: unknown answer type {kind!r}")


def _check_inputs(inputs: Any, where: str) -> dict[str, Any]:
    """Inputs map a name to ``{"value": number, "unit": str}`` or to a plain string/number."""
    if not isinstance(inputs, dict):
        raise ItemError(f"{where}: 'inputs' must be an object")
    for name, v in inputs.items():
        if isinstance(v, dict):
            if set(v) != {"value", "unit"}:
                raise ItemError(f"{where}: input {name!r} must have exactly 'value' and 'unit'")
            _number(v["value"], f"input {name!r} value", where)
            try:
                parse_unit(v["unit"])
            except UnitParseError as e:
                raise ItemError(f"{where}: input {name!r} unit {v['unit']!r}: {e}") from e
        elif not isinstance(v, str | int | float) or isinstance(v, bool):
            raise ItemError(f"{where}: input {name!r} must be a quantity, string or number")
    return inputs


def parse_item(raw: Any, where: str = "item") -> Item:
    if not isinstance(raw, dict):
        raise ItemError(f"{where}: item must be a JSON object")
    missing = [k for k in _REQUIRED if k not in raw]
    if missing:
        raise ItemError(f"{where}: missing keys {missing}")
    unknown = set(raw) - set(_REQUIRED) - set(_OPTIONAL)
    if unknown:
        raise ItemError(f"{where}: unknown keys {sorted(unknown)}")
    item_id = _req_str(raw, "id", where)
    where = f"{where} [{item_id}]"
    family = _req_str(raw, "family", where)
    category = _req_str(raw, "category", where)
    if category not in CATEGORIES:
        raise ItemError(f"{where}: category {category!r} not in {CATEGORIES}")
    split = _req_str(raw, "split", where)
    if split not in SPLITS:
        raise ItemError(f"{where}: split {split!r} not in {SPLITS}")
    tools = _str_list(raw, "allowed_tools", where, allow_empty=False)
    bad = [t for t in tools if t not in TOOLS]
    if bad:
        raise ItemError(f"{where}: unknown tools {bad}; allowed {TOOLS}")
    difficulty = _req_str(raw, "difficulty", where)
    if difficulty not in DIFFICULTIES:
        raise ItemError(f"{where}: difficulty {difficulty!r} not in {DIFFICULTIES}")
    reviewed = raw["reviewed"]
    if not isinstance(reviewed, bool):
        raise ItemError(f"{where}: 'reviewed' must be true or false")
    reviewer = raw.get("reviewer")
    if reviewed and not (isinstance(reviewer, str) and reviewer.strip()):
        raise ItemError(f"{where}: a reviewed item must name its reviewer")
    return Item(
        id=item_id,
        family=family,
        category=category,
        split=split,
        question=_req_str(raw, "question", where),
        inputs=_check_inputs(raw["inputs"], where),
        basis=_req_str(raw, "basis", where),
        assumptions=_str_list(raw, "assumptions", where, allow_empty=True),
        answer=_parse_answer(raw["answer"], where),
        allowed_tools=tools,
        references=_str_list(raw, "references", where, allow_empty=False),
        difficulty=difficulty,
        reviewed=reviewed,
        reviewer=reviewer,
        notes=raw.get("notes"),
    )


def load_items(path: Path) -> list[Item]:
    """Load one JSONL file. Blank lines are skipped; any malformed line is an error."""
    items = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        where = f"{path}:{n}"
        try:
            raw = json.loads(line)
        except json.JSONDecodeError as e:
            raise ItemError(f"{where}: invalid JSON: {e}") from e
        items.append(parse_item(raw, where))
    return items
