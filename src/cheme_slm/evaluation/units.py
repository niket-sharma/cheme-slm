"""Unit parsing and conversion for grading, on a single shared `pint` registry.

Spelling aliases common in engineering text are normalized before `pint` sees them:
``°C``→``degC``, ``wt%``/``mol%``→``percent``, and gauge/absolute suffixes on pressure units
(``barg``, ``psia``, ``kPa(g)``) are stripped. Stripping the suffix does **not** convert gauge
to absolute: the benchmark item's ``basis`` says which one is expected (see `schema`).
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

import pint

_UREG = pint.UnitRegistry(autoconvert_offset_to_baseunit=False)

_PRESSURE = r"(?:bar|psi|kPa|MPa|Pa|atm)"
_GAUGE_RE = re.compile(rf"^({_PRESSURE})\s*(?:\((?:g|a|abs|gauge)\)|g|a|abs|\s+gauge|\s+abs)$")
# "m3", "cm2", "ft3" → explicit powers (pint does not read a bare trailing digit as a power).
_POWER_RE = re.compile(r"\b(m|cm|mm|km|ft|in|dm)([23])\b")
_SIMPLE_ALIASES = {
    "°C": "degC",
    "ºC": "degC",
    "°F": "degF",
    "ºF": "degF",
    "°R": "degR",
    "℃": "degC",
    "wt%": "percent",
    "mol%": "percent",
    "vol%": "percent",
    "mass%": "percent",
    "%": "percent",
    "": "dimensionless",
    "-": "dimensionless",
}


class UnitParseError(ValueError):
    """Raised when a unit string cannot be parsed."""


def normalize_unit(text: str) -> str:
    s = text.strip()
    if s in _SIMPLE_ALIASES:
        return _SIMPLE_ALIASES[s]
    m = _GAUGE_RE.match(s)
    if m:
        return m.group(1)
    s = s.replace("°C", "degC").replace("°F", "degF").replace("·", "*").replace("²", "**2")
    s = s.replace("³", "**3").replace("⁻¹", "**-1")
    return _POWER_RE.sub(r"\1**\2", s)


@lru_cache(maxsize=4096)
def parse_unit(text: str) -> pint.Unit:
    norm = normalize_unit(text)
    try:
        unit = _UREG.parse_units(norm)
    except Exception as e:  # pint raises several unrelated exception types
        raise UnitParseError(f"cannot parse unit {text!r}") from e
    return unit


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert ``value`` between units, honouring offset (absolute temperature) units.

    Raises `UnitParseError` for an unparseable unit and `pint.DimensionalityError` when the
    dimensions differ.
    """
    src, dst = parse_unit(from_unit), parse_unit(to_unit)
    out = _UREG.Quantity(value, src).to(dst).magnitude
    return float(out)


def compatible(from_unit: str, to_unit: str) -> bool:
    try:
        return parse_unit(from_unit).dimensionality == parse_unit(to_unit).dimensionality
    except UnitParseError:
        return False


def within_tolerance(x: float, ref: float, atol: float, rtol: float) -> bool:
    """The benchmark's numeric criterion: ``|x - ref| <= atol + rtol*|ref|`` (SPEC §7.3)."""
    return math.isfinite(x) and abs(x - ref) <= atol + rtol * abs(ref)
