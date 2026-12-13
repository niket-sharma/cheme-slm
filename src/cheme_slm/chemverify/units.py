"""Unit conversion with the distinctions that cause real engineering errors.

* **Gauge vs absolute pressure.** Conversions take the atmospheric pressure explicitly; there is
  no silent standard-atmosphere default, because local barometric pressure is what a gauge
  references.
* **Temperature vs temperature difference.** `convert` treats ``degC``/``degF`` as absolute
  temperatures (25 °C → 298.15 K). `convert_difference` treats them as intervals
  (a 65 °C rise → 65 K).
* **Molar vs mass basis.** Fractions convert through molar masses supplied by the caller.
"""

from __future__ import annotations

from collections.abc import Mapping

import pint

from cheme_slm.chemverify.errors import ChemVerifyError

_UREG = pint.UnitRegistry(autoconvert_offset_to_baseunit=False)
_DELTA = {"degC": "delta_degC", "degF": "delta_degF", "°C": "delta_degC", "°F": "delta_degF"}

Quantity = tuple[float, str]


def _unit(text: str) -> pint.Unit:
    try:
        return _UREG.parse_units(text)
    except Exception as e:  # pint raises several unrelated exception types
        raise ChemVerifyError("bad_unit", f"cannot parse unit {text!r}") from e


def dimensionality(unit: str) -> pint.util.UnitsContainer:
    return _unit(unit).dimensionality


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a value; offset units (degC, degF) are absolute temperatures here."""
    src, dst = _unit(from_unit), _unit(to_unit)
    try:
        return float(_UREG.Quantity(value, src).to(dst).magnitude)
    except pint.DimensionalityError as e:
        raise ChemVerifyError(
            "dimension_mismatch", f"cannot convert {from_unit!r} to {to_unit!r}"
        ) from e


def convert_difference(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a temperature *difference*: 18 degF → 10 K, 10 K → 10 degC."""
    src = _DELTA.get(from_unit, from_unit)
    dst = _DELTA.get(to_unit, to_unit)
    if dimensionality(src) != _UREG.kelvin.dimensionality:
        raise ChemVerifyError("dimension_mismatch", f"{from_unit!r} is not a temperature unit")
    return convert(value, src, dst)


def temperature_difference(t_hot: Quantity, t_cold: Quantity, unit: str) -> float:
    """``t_hot - t_cold`` for two absolute temperatures, as a difference in ``unit``."""
    dk = convert(t_hot[0], t_hot[1], "K") - convert(t_cold[0], t_cold[1], "K")
    return convert_difference(dk, "K", unit)


def _check_pressure(unit: str) -> None:
    if dimensionality(unit) != _UREG.pascal.dimensionality:
        raise ChemVerifyError("dimension_mismatch", f"{unit!r} is not a pressure unit")


def gauge_to_absolute(p_gauge: float, unit: str, *, p_atm: Quantity) -> float:
    """Absolute pressure in ``unit`` from a gauge reading in ``unit`` (vacuum is negative)."""
    _check_pressure(unit)
    p_abs = p_gauge + convert(p_atm[0], p_atm[1], unit)
    if p_abs < 0:
        raise ChemVerifyError("infeasible", f"absolute pressure {p_abs:g} {unit} is negative")
    return p_abs


def absolute_to_gauge(p_abs: float, unit: str, *, p_atm: Quantity) -> float:
    """Gauge reading in ``unit`` from an absolute pressure in ``unit``."""
    _check_pressure(unit)
    if p_abs < 0:
        raise ChemVerifyError("infeasible", f"absolute pressure {p_abs:g} {unit} is negative")
    return p_abs - convert(p_atm[0], p_atm[1], unit)


def normalize_composition(fractions: Mapping[str, float], *, tol: float) -> dict[str, float]:
    """Rescale fractions to sum to 1, refusing if any is negative or the sum is off by > tol."""
    if not fractions:
        raise ChemVerifyError("inconsistent", "empty composition")
    if any(v < 0 for v in fractions.values()):
        raise ChemVerifyError("inconsistent", f"negative fraction in {dict(fractions)}")
    total = sum(fractions.values())
    if abs(total - 1.0) > tol:
        raise ChemVerifyError("inconsistent", f"fractions sum to {total:g}, not 1 (tol {tol:g})")
    return {k: v / total for k, v in fractions.items()}


def mole_to_mass_fractions(x: Mapping[str, float], molar_mass: Mapping[str, float]):
    """Mole fractions → mass fractions, using ``molar_mass[species]`` (any consistent unit)."""
    m = {k: v * molar_mass[k] for k, v in x.items()}
    total = sum(m.values())
    if total <= 0:
        raise ChemVerifyError("inconsistent", "composition has no mass")
    return {k: v / total for k, v in m.items()}


def mass_to_mole_fractions(w: Mapping[str, float], molar_mass: Mapping[str, float]):
    """Mass fractions → mole fractions, using ``molar_mass[species]``."""
    n = {k: v / molar_mass[k] for k, v in w.items()}
    total = sum(n.values())
    if total <= 0:
        raise ChemVerifyError("inconsistent", "composition has no moles")
    return {k: v / total for k, v in n.items()}
