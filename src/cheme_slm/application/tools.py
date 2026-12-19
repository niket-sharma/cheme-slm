"""Allowlisted calculation tools backed by `chemverify` (F5-01 SFT data; F6-01 `calculate` mode).

A tool call is ``{"name": ..., "arguments": {...}}``. `run_tool` validates the arguments,
runs the calculation and returns a JSON-safe dict: the result, or ``{"error": code,
"message": ...}`` with a `chemverify` error code (``missing_basis``, ``dimension_mismatch``,
``infeasible``, ``inconsistent``, ``basis_mismatch``) or ``invalid_request`` for a malformed
call. Nothing here evaluates code or text from the model; arguments are data only.

Numbers in results are rounded to `SIG_FIGS` significant figures, the precision the model is
shown and is expected to repeat.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

from cheme_slm.chemverify import balances as bal
from cheme_slm.chemverify import stoichiometry as st
from cheme_slm.chemverify import units as un
from cheme_slm.chemverify.errors import ChemVerifyError

SIG_FIGS = 6


class InvalidRequest(ValueError):
    pass


def rnd(x: float, sig: int = SIG_FIGS) -> float:
    """Round to ``sig`` significant figures; tiny float noise around zero becomes 0."""
    if x == 0 or not math.isfinite(x) or abs(x) < 1e-12:
        return 0.0
    v = round(x, sig - 1 - int(math.floor(math.log10(abs(x)))))
    return float(int(v)) if float(v).is_integer() and abs(v) < 1e15 else v


def _num(args: Mapping[str, Any], key: str) -> float:
    v = args.get(key)
    if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
        raise InvalidRequest(f"{key!r} must be a finite number")
    return float(v)


def _str(args: Mapping[str, Any], key: str) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v.strip():
        raise InvalidRequest(f"{key!r} must be a non-empty string")
    return v.strip()


def _qty(args: Mapping[str, Any], key: str) -> tuple[float, str]:
    q = args.get(key)
    if not isinstance(q, Mapping):
        raise InvalidRequest(f"{key!r} must be an object with value and unit")
    return _num(q, "value"), _str(q, "unit")


def _flows(v: Any, key: str) -> dict[str, float]:
    if not isinstance(v, Mapping) or not v:
        raise InvalidRequest(f"{key!r} must be a non-empty object of component flows")
    out = {}
    for c, f in v.items():
        if isinstance(f, bool) or not isinstance(f, int | float) or not math.isfinite(f):
            raise InvalidRequest(f"{key}[{c!r}] must be a finite number")
        out[str(c)] = float(f)
    return out


def _stream_flows(v: Any, key: str) -> dict[str, float]:
    """Component flows, given directly or as ``{"total": T, "fractions": {...}}``.

    The second form lets a caller copy a stream description ("100 kg/h at 10 wt% ethanol")
    without doing arithmetic; the tool multiplies.
    """
    if isinstance(v, Mapping) and "total" in v:
        if set(v) != {"total", "fractions"}:
            raise InvalidRequest(f"{key!r}: use either component flows or total + fractions")
        total = _num(v, "total")
        fr = _flows(v.get("fractions"), f"{key}.fractions")
        if any(x < 0 for x in fr.values()):
            raise ChemVerifyError("infeasible", f"{key}: negative fraction")
        if abs(sum(fr.values()) - 1.0) > 1e-6:
            raise ChemVerifyError(
                "inconsistent", f"{key}: fractions sum to {sum(fr.values()):g}, not 1"
            )
        return {c: total * x for c, x in fr.items()}
    return _flows(v, key)


def _basis(args: Mapping[str, Any]) -> str | None:
    b = args.get("basis")
    return None if b is None else str(b)


def _stream_out(s: bal.Stream) -> dict[str, Any]:
    return {
        "flows": {c: rnd(f) for c, f in s.flows.items()},
        "total": rnd(s.total),
        "unit": s.unit,
        "basis": s.basis,
        "fractions": {c: rnd(x) for c, x in s.fractions().items()} if s.total > 0 else {},
    }


def _molar_masses(args: Mapping[str, Any], species: list[str]) -> dict[str, float]:
    given = args.get("molar_masses") or {}
    if not isinstance(given, Mapping):
        raise InvalidRequest("'molar_masses' must be an object")
    out = {}
    for s in species:
        out[s] = _num(given, s) if s in given else st.molar_mass(s)
    return out


_TERM = re.compile(r"^\s*(\d+(?:\.\d+)?)?\s*([A-Za-z][A-Za-z0-9_]*)\s*$")


def _placeholder_reaction(text: str) -> st.Reaction:
    parts = re.split(r"\s*(?:->|=>|=)\s*", text)
    if len(parts) != 2:
        raise ChemVerifyError("bad_reaction", f"expected one arrow in {text!r}")
    sides = []
    for side in parts:
        out: dict[str, float] = {}
        for term in side.split(" + "):
            m = _TERM.match(term)
            if not m:
                raise ChemVerifyError("bad_reaction", f"cannot parse term {term!r}")
            out[m.group(2)] = out.get(m.group(2), 0.0) + float(m.group(1) or 1.0)
        sides.append(out)
    return st.Reaction(reactants=sides[0], products=sides[1])


def _reaction(text: str) -> st.Reaction:
    """Parse a reaction; if every species is a chemical formula, require an element balance.

    Placeholder species (``A -> B``) cannot be element-checked; the reactor balance still
    enforces the stoichiometry.
    """
    try:
        rxn = st.parse_reaction(text)
    except ChemVerifyError as e:
        if e.code not in ("bad_formula", "unknown_element"):
            raise
        return _placeholder_reaction(text)
    res = st.element_residuals(rxn)
    if any(abs(v) > 1e-12 for v in res.values()):
        raise ChemVerifyError("inconsistent", f"reaction is not element-balanced: {res}")
    return rxn


# --- tools ---------------------------------------------------------------------------------------


def convert_units(a: Mapping[str, Any]) -> dict[str, Any]:
    to = _str(a, "to_unit")
    return {"value": rnd(un.convert(_num(a, "value"), _str(a, "from_unit"), to)), "unit": to}


def convert_temperature_difference(a: Mapping[str, Any]) -> dict[str, Any]:
    to = _str(a, "to_unit")
    v = un.convert_difference(_num(a, "value"), _str(a, "from_unit"), to)
    return {"value": rnd(v), "unit": f"delta_{to}" if to in ("degC", "degF") else to}


def temperature_difference(a: Mapping[str, Any]) -> dict[str, Any]:
    unit = _str(a, "unit")
    v = un.temperature_difference(_qty(a, "t_hot"), _qty(a, "t_cold"), unit)
    return {"value": rnd(v), "unit": f"delta_{unit}" if unit in ("degC", "degF") else unit}


def gauge_to_absolute(a: Mapping[str, Any]) -> dict[str, Any]:
    unit = _str(a, "unit")
    return {
        "value": rnd(un.gauge_to_absolute(_num(a, "gauge"), unit, p_atm=_qty(a, "p_atm"))),
        "unit": unit,
        "reference": "absolute",
    }


def absolute_to_gauge(a: Mapping[str, Any]) -> dict[str, Any]:
    unit = _str(a, "unit")
    return {
        "value": rnd(un.absolute_to_gauge(_num(a, "absolute"), unit, p_atm=_qty(a, "p_atm"))),
        "unit": unit,
        "reference": "gauge",
    }


def molar_mass(a: Mapping[str, Any]) -> dict[str, Any]:
    f = _str(a, "formula")
    return {"formula": f, "value": rnd(st.molar_mass(f)), "unit": "g/mol"}


def mole_to_mass_fractions(a: Mapping[str, Any]) -> dict[str, Any]:
    x = _flows(a.get("mole_fractions"), "mole_fractions")
    w = un.mole_to_mass_fractions(x, _molar_masses(a, list(x)))
    return {"mass_fractions": {s: rnd(v) for s, v in w.items()}}


def mass_to_mole_fractions(a: Mapping[str, Any]) -> dict[str, Any]:
    w = _flows(a.get("mass_fractions"), "mass_fractions")
    x = un.mass_to_mole_fractions(w, _molar_masses(a, list(w)))
    return {"mole_fractions": {s: rnd(v) for s, v in x.items()}}


def mixer_balance(a: Mapping[str, Any]) -> dict[str, Any]:
    unit, basis = _str(a, "unit"), _basis(a)
    raw = a.get("inlets")
    if not isinstance(raw, list) or not raw:
        raise InvalidRequest("'inlets' must be a non-empty list of component-flow objects")
    inlets = [bal.Stream(_stream_flows(s, f"inlets[{i}]"), basis, unit) for i, s in enumerate(raw)]
    out = bal.mix(inlets)
    rep = bal.check_mixer(inlets, out)
    return {"outlet": _stream_out(out), "max_relative_residual": rnd(rep.max_relative)}


def splitter_balance(a: Mapping[str, Any]) -> dict[str, Any]:
    unit, basis = _str(a, "unit"), _basis(a)
    feed = bal.Stream(_stream_flows(a.get("feed"), "feed"), basis, unit)
    fr = a.get("fractions")
    if not isinstance(fr, list) or not fr:
        raise InvalidRequest("'fractions' must be a non-empty list of split fractions")
    fracs = [_num({"f": f}, "f") for f in fr]
    if any(f < 0 or f > 1 for f in fracs):
        raise ChemVerifyError("infeasible", f"split fractions {fracs} must lie in [0, 1]")
    if len(fracs) == 1 or sum(fracs) < 1 - 1e-9:
        # n-1 fractions given: the last outlet takes the remainder
        fracs = [*fracs, 1.0 - sum(fracs)]
    outs = bal.split(feed, fracs)
    rep = bal.check_splitter(feed, outs)
    return {
        "outlets": [_stream_out(o) for o in outs],
        "max_relative_residual": rnd(rep.max_relative),
    }


def reactor_conversion(a: Mapping[str, Any]) -> dict[str, Any]:
    rxn = _reaction(_str(a, "reaction"))
    feed = bal.Stream(_stream_flows(a.get("feed"), "feed"), _basis(a) or "molar", _str(a, "unit"))
    out = bal.react(feed, rxn, conversion=_num(a, "conversion"), key=_str(a, "key"))
    rep = bal.check_reactor(feed, out, rxn)
    return {
        "outlet": _stream_out(out),
        "extent": rnd(rep.extent or 0.0),
        "max_relative_residual": rnd(rep.max_relative),
    }


def limiting_reactant(a: Mapping[str, Any]) -> dict[str, Any]:
    rxn = _reaction(_str(a, "reaction"))
    feed = _flows(a.get("feed"), "feed")
    unit = _str(a, "unit")
    lim, extent = st.limiting_reactant(rxn, feed)
    out = st.apply_extent(rxn, feed, extent)
    return {
        "limiting_reactant": lim,
        "max_extent": rnd(extent),
        "unit": unit,
        "amounts_at_completion": {s: rnd(v) for s, v in out.items()},
    }


@dataclass(frozen=True)
class Tool:
    name: str
    fn: Callable[[Mapping[str, Any]], dict[str, Any]]
    description: str


TOOLS: dict[str, Tool] = {
    t.name: t
    for t in (
        Tool("convert_units", convert_units, "convert a quantity (absolute temperatures)"),
        Tool(
            "convert_temperature_difference",
            convert_temperature_difference,
            "convert a temperature difference (interval)",
        ),
        Tool("temperature_difference", temperature_difference, "t_hot - t_cold as an interval"),
        Tool(
            "gauge_to_absolute", gauge_to_absolute, "gauge (vacuum negative) to absolute pressure"
        ),
        Tool("absolute_to_gauge", absolute_to_gauge, "absolute to gauge pressure"),
        Tool("molar_mass", molar_mass, "molar mass of a formula in g/mol"),
        Tool("mole_to_mass_fractions", mole_to_mass_fractions, "mole to mass fractions"),
        Tool("mass_to_mole_fractions", mass_to_mole_fractions, "mass to mole fractions"),
        Tool("mixer_balance", mixer_balance, "steady-state mixer component balance"),
        Tool("splitter_balance", splitter_balance, "simple splitter component balance"),
        Tool("reactor_conversion", reactor_conversion, "single-reaction reactor at a conversion"),
        Tool(
            "limiting_reactant",
            limiting_reactant,
            "limiting reactant and complete-conversion amounts",
        ),
    )
}


def run_tool(call: Mapping[str, Any]) -> dict[str, Any]:
    """Execute one allowlisted tool call; never raises for bad input."""
    name = call.get("name") if isinstance(call, Mapping) else None
    if not isinstance(name, str) or name not in TOOLS:
        return {"error": "invalid_request", "message": f"unknown tool {name!r}"}
    args = call.get("arguments", {})
    if not isinstance(args, Mapping):
        return {"error": "invalid_request", "message": "arguments must be an object"}
    try:
        return TOOLS[name].fn(args)
    except InvalidRequest as e:
        return {"error": "invalid_request", "message": str(e)}
    except ChemVerifyError as e:
        return {"error": e.code, "message": e.message}
    except (ValueError, KeyError, TypeError, ZeroDivisionError) as e:
        return {"error": "invalid_request", "message": f"{type(e).__name__}: {e}"}
