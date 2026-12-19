"""Build the SFT set (F5-01).

    uv run python -m cheme_slm.posttrain.build_sft --config configs/sft_data.yaml


Categories (all in the `cheme-chat-v1` format, one system prompt per application mode):

* ``calculation`` (calculate mode): the user gives every input; the assistant copies them into
  an allowlisted tool call, the tool (`chemverify`) computes, and the assistant explains the
  result and ends with ``FINAL: <value> <unit>``. Some requests are infeasible or
  inconsistent; the tool's error is explained and the FINAL line is the label.
* ``missing_input`` (calculate mode): one required input is absent; the assistant names it,
  asks for it, makes no tool call and ends with ``FINAL: missing_data``.
* ``direct_calculation`` (direct mode): a calculation asked without tools gets the method and a
  pointer to calculate mode, never a self-computed number.
* ``refusal`` (direct mode): requests for plant data, simulator output or measurements the
  model cannot know; the assistant says so and says what it would need.
* ``grounded`` (grounded mode): numbered source passages + a question; the answer is taken
  from the right passage and cites it first (``[S2] ...``), or says the sources do not cover
  it.
* ``concept`` (direct mode): "what is X" answered with the lead of a chemistry article.
* ``method_concept`` (direct mode): a method question without numbers ("what is a
  steady-state material balance on a mixer?") answered with the principle in prose (F5-03).
* ``seed`` : agent-drafted conversations in `artifacts/sft/seed_drafts.jsonl`, marked
  ``reviewed: false`` until a human reviews them (they are not presented as human-written).

**Verification.** Every calculation result is recomputed independently with plain arithmetic
(not through `chemverify`) and must agree; every number in an assistant explanation must appear
in the prompt or the tool result; missing-input and refusal answers may not introduce numbers.
The build fails if any check fails. Passages come only from the training split, and any
example containing a benchmark question, or a test-family topic, is dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cheme_slm.application.tools import rnd, run_tool
from cheme_slm.posttrain.formatting import CHAT_FORMAT_VERSION, dump_json, validate_messages

SYSTEM = {
    "direct": (
        "You are ChemE-SLM, a chemical engineering assistant. Answer clearly and briefly. "
        "Do not invent measurements, simulation results or property values you were not given."
    ),
    "calculate": (
        "You are ChemE-SLM in calculate mode. For a calculation, call one allowed tool with "
        "exactly the values the user gave. If a required input is missing, ask for it instead "
        "of assuming it. After the tool result, explain it and end with a FINAL line."
    ),
    "grounded": (
        "You are ChemE-SLM in grounded mode. Answer only from the numbered sources in the "
        "user's message and cite the source you used, like [S1]. If the sources do not contain "
        "the answer, say so."
    ),
}

# Test-family topics (evaluation/cheme/test.jsonl) never appear in SFT text.
TEST_TOPIC_RE = re.compile(
    r"raoult|npsh|net positive suction|log[- ]mean temperature|\blmtd\b|stream table", re.I
)


class VerificationError(AssertionError):
    pass


def fmt(x: float) -> str:
    """Numbers as the assistant writes them: the tool's 6 significant figures, no exponent."""
    v = rnd(x)
    s = f"{v:.6g}"
    if "e" in s:
        s = f"{v:.10f}".rstrip("0").rstrip(".")
    return s


def pct(x: float) -> str:
    return fmt(x * 100)


_NUM = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def numbers(text: str) -> list[float]:
    return [float(m) for m in _NUM.findall(text.replace(",", ""))]


def numbers_supported(answer: str, sources: list[str], small_ok: int = 10) -> list[float]:
    """Numbers in ``answer`` that appear in none of ``sources`` (small integers are allowed:
    outlet indices, citation numbers)."""
    pool = [n for s in sources for n in numbers(s)]
    bad = []
    for n in numbers(answer):
        if (n.is_integer() and 0 <= n <= small_ok) or n == 100:  # indices, "100%"
            continue
        if not any(abs(n - p) <= 1e-9 * max(1.0, abs(p)) for p in pool):
            bad.append(n)
    return bad


def close(a: float, b: float, rtol: float = 1e-5) -> bool:
    """Agreement within the tool's 6-significant-figure rounding."""
    return abs(a - b) <= rtol * max(abs(a), abs(b), 1e-12)


def check(cond: bool, what: str) -> None:
    if not cond:
        raise VerificationError(what)


# --- conversation assembly -----------------------------------------------------------------------


def calc_conversation(user: str, call: dict[str, Any], explain: Callable[[dict], str]) -> dict:
    result = run_tool(call)
    answer = explain(result)
    msgs = [
        {"role": "system", "content": SYSTEM["calculate"]},
        {"role": "user", "content": user},
        {"role": "assistant", "tool_call": call},
        {"role": "tool", "content": dump_json(result)},
        {"role": "assistant", "content": answer},
    ]
    bad = numbers_supported(answer, [user, dump_json(result), dump_json(call)])
    check(not bad, f"explanation numbers {bad} not in prompt/tool result: {answer!r}")
    return {"messages": msgs, "result": result}


def text_conversation(mode: str, user: str, answer: str, *, no_new_numbers: bool) -> dict:
    if no_new_numbers:
        bad = numbers_supported(answer, [user])
        check(not bad, f"answer introduces numbers {bad}: {answer!r}")
    return {
        "messages": [
            {"role": "system", "content": SYSTEM[mode]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ]
    }


# --- calculation families --------------------------------------------------------------------

P_ATM = [
    (101.325, "kPa"),
    (100.0, "kPa"),
    (98.5, "kPa"),
    (1.01325, "bar"),
    (0.98, "bar"),
    (14.7, "psi"),
    (14.5, "psi"),
    (760.0, "mmHg"),
]
TO_KPA = {
    "kPa": 1.0,
    "bar": 100.0,
    "psi": 6.894757293168361,
    "mmHg": 0.13332236842105263,
    "MPa": 1000.0,
}
VESSELS = [
    "a vessel",
    "a storage tank",
    "a reactor",
    "a separator drum",
    "a gas cylinder",
    "a column",
    "a pipeline",
    "an autoclave",
]


def _patm(rng: random.Random, unit: str) -> tuple[float, str]:
    same = [p for p in P_ATM if p[1] == unit]
    return rng.choice(same if same and rng.random() < 0.7 else P_ATM)


def gen_gauge(rng: random.Random) -> dict:
    unit = rng.choice(["kPa", "kPa", "bar", "psi"])
    pa, pu = _patm(rng, unit)
    patm_u = pa * TO_KPA[pu] / TO_KPA[unit]
    vac = rng.random() < 0.3
    if vac:
        g = rnd(rng.uniform(0.05, 0.9) * patm_u, 3)
        user = rng.choice(
            [
                f"A vacuum gauge on {rng.choice(VESSELS)} reads {fmt(g)} {unit} of vacuum. Local "
                f"atmospheric pressure is {fmt(pa)} {pu}. What is the absolute pressure in {unit}?",
                f"The gauge on {rng.choice(VESSELS)} shows {fmt(g)} {unit} vacuum and the "
                "barometer "
                f"reads {fmt(pa)} {pu}. Find the absolute pressure ({unit}).",
            ]
        )
        gauge = -g
    else:
        g = rnd(rng.uniform(0.05, 30) * patm_u, 3)
        user = rng.choice(
            [
                f"A pressure gauge on {rng.choice(VESSELS)} reads {fmt(g)} {unit}. Local "
                "atmospheric "
                f"pressure is {fmt(pa)} {pu}. What is the absolute pressure in {unit}?",
                f"{rng.choice(VESSELS).capitalize()} is at {fmt(g)} {unit} gauge. The barometric "
                f"pressure is {fmt(pa)} {pu}. Express the pressure as absolute, in {unit}.",
            ]
        )
        gauge = g
    call = {
        "name": "gauge_to_absolute",
        "arguments": {"gauge": gauge, "unit": unit, "p_atm": {"value": pa, "unit": pu}},
    }
    expect = gauge + patm_u

    def explain(r: dict) -> str:
        if "error" in r:
            check(expect < 0, "unexpected gauge error")
            return (
                f"A vacuum of {fmt(g)} {unit} is larger than the local atmospheric pressure "
                f"({fmt(pa)} {pu}), which would mean a negative absolute pressure. The "
                "reading is not physically possible as stated.\nFINAL: infeasible"
            )
        check(close(r["value"], (expect)), f"gauge {r} vs {expect}")
        how = "minus the vacuum reading" if vac else "plus the gauge reading"
        return (
            f"Absolute pressure is the local atmospheric pressure ({fmt(pa)} {pu}) {how}. "
            f"The absolute pressure is {fmt(r['value'])} {unit}.\n"
            f"FINAL: {fmt(r['value'])} {unit}"
        )

    return calc_conversation(user, call, explain)


def gen_abs_to_gauge(rng: random.Random) -> dict:
    unit = rng.choice(["kPa", "bar", "psi"])
    pa, pu = _patm(rng, unit)
    patm_u = pa * TO_KPA[pu] / TO_KPA[unit]
    p = rnd(rng.uniform(1.05, 25) * patm_u, 3)
    user = rng.choice(
        [
            f"{rng.choice(VESSELS).capitalize()} holds gas at {fmt(p)} {unit} absolute. The local "
            f"barometer reads {fmt(pa)} {pu}. What does a gauge on it read, in {unit}?",
            f"Convert {fmt(p)} {unit} absolute to gauge pressure in {unit}, with atmospheric "
            f"pressure {fmt(pa)} {pu}.",
        ]
    )
    call = {
        "name": "absolute_to_gauge",
        "arguments": {"absolute": p, "unit": unit, "p_atm": {"value": pa, "unit": pu}},
    }

    def explain(r: dict) -> str:
        check(close(r["value"], (p - patm_u)), f"abs->gauge {r}")
        return (
            f"Gauge pressure is the absolute pressure minus the local atmospheric pressure "
            f"({fmt(pa)} {pu}), so the gauge reads {fmt(r['value'])} {unit}.\n"
            f"FINAL: {fmt(r['value'])} {unit}"
        )

    return calc_conversation(user, call, explain)


TEMP_U = {"degC": "°C", "degF": "°F", "K": "K"}


def _to_k(v: float, u: str) -> float:
    return {"degC": v + 273.15, "degF": (v - 32) * 5 / 9 + 273.15, "K": v}[u]


def _from_k(k: float, u: str) -> float:
    return {"degC": k - 273.15, "degF": (k - 273.15) * 9 / 5 + 32, "K": k}[u]


def gen_temp_convert(rng: random.Random) -> dict:
    fu, tu = rng.sample(list(TEMP_U), 2)
    v = rnd(
        {"degC": rng.uniform(-50, 600), "degF": rng.uniform(-40, 1000), "K": rng.uniform(200, 900)}[
            fu
        ],
        4,
    )
    user = rng.choice(
        [
            f"Convert an absolute temperature of {fmt(v)} {TEMP_U[fu]} to {TEMP_U[tu]}.",
            f"A stream is at {fmt(v)} {TEMP_U[fu]}. What is that temperature in {TEMP_U[tu]}?",
        ]
    )
    call = {"name": "convert_units", "arguments": {"value": v, "from_unit": fu, "to_unit": tu}}

    def explain(r: dict) -> str:
        check(close(r["value"], (_from_k(_to_k(v, fu), tu)), 1e-5), f"temp {r}")
        return (
            f"This is an absolute temperature, so the offset between scales applies. "
            f"{fmt(v)} {TEMP_U[fu]} is {fmt(r['value'])} {TEMP_U[tu]}.\n"
            f"FINAL: {fmt(r['value'])} {tu}"
        )

    return calc_conversation(user, call, explain)


def _delta_unit(u: str) -> str:
    return f"delta_{u}" if u in ("degC", "degF") else u


def gen_temp_difference(rng: random.Random) -> dict:
    if rng.random() < 0.5:
        u = rng.choice(["degC", "degF"])
        t1 = rnd(rng.uniform(0, 150) if u == "degC" else rng.uniform(32, 300), 3)
        t2 = rnd(t1 + rng.uniform(5, 200), 4)
        out = rng.choice(["K", "degC", "degF"])
        stream = rng.choice(["A water stream", "An oil stream", "The process fluid", "A gas"])
        user = (
            f"{stream} is heated from {fmt(t1)} {TEMP_U[u]} to {fmt(t2)} {TEMP_U[u]}. "
            f"What is its temperature rise in {TEMP_U[out]}?"
        )
        call = {
            "name": "temperature_difference",
            "arguments": {
                "t_hot": {"value": t2, "unit": u},
                "t_cold": {"value": t1, "unit": u},
                "unit": out,
            },
        }
        dk = _to_k(t2, u) - _to_k(t1, u)
    else:
        u, out = rng.sample(["K", "degC", "degF"], 2)
        d = rnd(rng.uniform(2, 120), 3)
        user = rng.choice(
            [
                f"A temperature approach of {fmt(d)} {TEMP_U[u]} is specified between two streams. "
                f"Express this temperature difference in {TEMP_U[out]}.",
                f"Convert a temperature difference of {fmt(d)} {TEMP_U[u]} to {TEMP_U[out]}.",
            ]
        )
        call = {
            "name": "convert_temperature_difference",
            "arguments": {"value": d, "from_unit": u, "to_unit": out},
        }
        dk = d * (5 / 9 if u == "degF" else 1.0)
    expect = dk * (9 / 5 if out == "degF" else 1.0)

    def explain(r: dict) -> str:
        check(close(r["value"], (expect), 1e-5), f"dT {r} vs {expect}")
        return (
            f"A temperature difference converts without the scale offset (an interval of "
            f"1 K equals 1 °C or 9/5 °F). The difference is {fmt(r['value'])} {TEMP_U[out]}.\n"
            f"FINAL: {fmt(r['value'])} {_delta_unit(out)}"
        )

    return calc_conversation(user, call, explain)


# Hand-checked molar masses (IUPAC standard atomic weights), independent of chemverify's table.
KNOWN_M = {
    "H2O": 18.015,
    "CO2": 44.009,
    "N2": 28.014,
    "O2": 31.998,
    "CH4": 16.043,
    "NH3": 17.031,
    "H2": 2.016,
    "CH3OH": 32.042,
    "C2H5OH": 46.069,
    "C3H8": 44.097,
    "NaOH": 39.997,
    "HCl": 36.458,
    "H2SO4": 98.072,
    "CO": 28.010,
    "C6H6": 78.114,
    "C7H8": 92.141,
    "SO2": 64.058,
    "C2H4": 28.054,
    "NaCl": 58.44,
    "CaCO3": 100.086,
}
NAMES = {
    "H2O": "water",
    "CO2": "carbon dioxide",
    "N2": "nitrogen",
    "O2": "oxygen",
    "CH4": "methane",
    "NH3": "ammonia",
    "H2": "hydrogen",
    "CH3OH": "methanol",
    "C2H5OH": "ethanol",
    "C3H8": "propane",
    "NaOH": "sodium hydroxide",
    "HCl": "hydrogen chloride",
    "H2SO4": "sulfuric acid",
    "CO": "carbon monoxide",
    "C6H6": "benzene",
    "C7H8": "toluene",
    "SO2": "sulfur dioxide",
    "C2H4": "ethylene",
    "NaCl": "sodium chloride",
    "CaCO3": "calcium carbonate",
}


def gen_molar_mass(rng: random.Random) -> dict:
    f = rng.choice(list(KNOWN_M))
    user = rng.choice(
        [
            f"What is the molar mass of {NAMES[f]} ({f})?",
            f"Calculate the molar mass of {f} in g/mol.",
        ]
    )
    call = {"name": "molar_mass", "arguments": {"formula": f}}

    def explain(r: dict) -> str:
        check(abs(r["value"] - KNOWN_M[f]) <= 0.002, f"molar mass {f}: {r}")
        return (
            f"Summing the standard atomic weights of the atoms in {f} gives "
            f"{fmt(r['value'])} g/mol.\nFINAL: {fmt(r['value'])} g/mol"
        )

    return calc_conversation(user, call, explain)


PAIRS = [
    ("CO2", "N2"),
    ("CH3OH", "H2O"),
    ("C2H5OH", "H2O"),
    ("NaOH", "H2O"),
    ("CH4", "C3H8"),
    ("C6H6", "C7H8"),
    ("NH3", "H2O"),
    ("O2", "N2"),
    ("H2", "N2"),
    ("HCl", "H2O"),
]


def gen_fractions(rng: random.Random) -> dict:
    a, b = rng.choice(PAIRS)
    xa = rnd(rng.uniform(0.02, 0.95), 2)
    give_m = rng.random() < 0.6
    ms = {a: KNOWN_M[a], b: KNOWN_M[b]}
    mtext = f" Use M({a}) = {fmt(ms[a])} g/mol and M({b}) = {fmt(ms[b])} g/mol." if give_m else ""
    to_mass = rng.random() < 0.5
    if to_mass:
        user = (
            f"A mixture contains {pct(xa)} mol% {a} and {pct(1 - xa)} mol% {b}. What is the "
            f"mass fraction of {a}?{mtext}"
        )
        args: dict[str, Any] = {"mole_fractions": {a: xa, b: rnd(1 - xa)}}
        name, key = "mole_to_mass_fractions", "mass_fractions"
        expect = xa * ms[a] / (xa * ms[a] + (1 - xa) * ms[b])
    else:
        user = (
            f"A solution is {pct(xa)} wt% {a} and the rest {b}. What is the mole fraction "
            f"of {a}?{mtext}"
        )
        args = {"mass_fractions": {a: xa, b: rnd(1 - xa)}}
        name, key = "mass_to_mole_fractions", "mole_fractions"
        expect = (xa / ms[a]) / (xa / ms[a] + (1 - xa) / ms[b])
    if give_m:
        args["molar_masses"] = ms
    call = {"name": name, "arguments": args}

    def explain(r: dict) -> str:
        check(close(r[key][a], (expect), 1e-4), f"fractions {r} vs {expect}")
        kind = "mass" if to_mass else "mole"
        return (
            f"Converting between mole and mass fractions weights each component by its "
            f"molar mass. The {kind} fraction of {a} is {fmt(r[key][a])}.\n"
            f"FINAL: {fmt(r[key][a])}"
        )

    return calc_conversation(user, call, explain)


BINARIES = [
    ("ethanol", "water"),
    ("methanol", "water"),
    ("benzene", "toluene"),
    ("acetone", "water"),
    ("A", "B"),
    ("hexane", "heptane"),
    ("toluene", "xylene"),
]


def _stream_text(total: float, frac: float, comp: str, unit: str, basis: str) -> str:
    tag = "wt%" if basis == "mass" else "mol%"
    return f"{fmt(total)} {unit} at {pct(frac)} {tag} {comp}"


def _component_streams(
    rng: random.Random, a: str, b: str, unit: str, n: int
) -> tuple[str, list[dict[str, float]]]:
    """A sentence mixing ``n`` streams given as component flows, in one of a few phrasings
    (F5-03). Returns the sentence and the flows in the order stated."""
    flows = [{a: rnd(rng.uniform(1, 500), 3), b: rnd(rng.uniform(1, 500), 3)} for _ in range(n)]
    names = rng.choice([["S1", "S2", "S3"], ["F1", "F2", "F3"], ["A1", "A2", "A3"]])
    if a in ("A", "B"):
        names = ["S1", "S2", "S3"]
    style = rng.choice(["named", "carries", "list"])
    lead = rng.choice(["At steady state, ", "In a steady-state mixer, ", ""])
    if style == "named":
        parts = [f"{names[i]} ({fmt(f[a])} {unit} {a}, {fmt(f[b])} {unit} {b})"
                 for i, f in enumerate(flows)]  # fmt: skip
        text = f"{lead}streams " + ", ".join(parts[:-1]) + f" and {parts[-1]} are mixed."
    elif style == "carries":
        ords = ["the first", "the second", "the third"]
        parts = [f"{ords[i]} carries {fmt(f[a])} {unit} of {a} and {fmt(f[b])} {unit} of {b}"
                 for i, f in enumerate(flows)]  # fmt: skip
        text = f"{n} streams are mixed at steady state: " + "; ".join(parts) + "."
    else:
        parts = [f"{fmt(f[a])} {unit} {a} with {fmt(f[b])} {unit} {b}" for f in flows]
        text = f"{lead}a mixer combines " + ", ".join(parts[:-1]) + f" and {parts[-1]}."
    return text[0].upper() + text[1:], flows


def gen_mixer(rng: random.Random) -> dict:
    a, b = rng.choice(BINARIES)
    basis = rng.choice(["mass", "molar"])
    unit = rng.choice(["kg/h", "kg/s", "t/h"] if basis == "mass" else ["kmol/h", "mol/s"])
    n = rng.choice([2, 2, 3])
    if rng.random() < 0.5:
        return _gen_mixer_components(rng, a, b, basis, unit, n)
    streams = [(rnd(rng.uniform(10, 1000), 3), rnd(rng.uniform(0, 1), 2)) for _ in range(n)]
    desc = [_stream_text(t, x, a, unit, basis) for t, x in streams]
    joined = ", ".join(desc[:-1]) + f" and {desc[-1]}"
    ask = rng.choice(["fraction", "total", "flow"])
    q = {
        "fraction": f"What is the {a} {'mass' if basis == 'mass' else 'mole'} fraction of the "
        "mixed stream?",
        "total": f"What is the total flow of the mixed stream in {unit}?",
        "flow": f"What is the {a} flow in the mixed stream, in {unit}?",
    }[ask]
    user = f"At steady state, {n} {a}–{b} streams are mixed: {joined}. {q}"
    call = {
        "name": "mixer_balance",
        "arguments": {
            "basis": basis,
            "unit": unit,
            "inlets": [{"total": t, "fractions": {a: x, b: rnd(1 - x)}} for t, x in streams],
        },
    }
    fa = sum(t * x for t, x in streams)
    tot = sum(t for t, _ in streams)
    return calc_conversation(user, call, _mixer_explain(a, unit, ask, fa, tot))


def _mixer_explain(a: str, unit: str, ask: str, fa: float, tot: float) -> Callable[[dict], str]:
    def explain(r: dict) -> str:
        o = r["outlet"]
        check(close(o["flows"][a], fa) and close(o["total"], tot), f"mixer {r}")
        check(r["max_relative_residual"] <= 1e-9, "mixer residual")
        lead = (
            f"With no reaction at steady state, each component's outlet flow is the sum of "
            f"its inlet flows: {a} {fmt(o['flows'][a])} {unit} out of a total "
            f"{fmt(o['total'])} {unit}."
        )
        if ask == "fraction":
            return (
                f"{lead} The {a} fraction is {fmt(o['fractions'][a])}.\nFINAL: "
                f"{fmt(o['fractions'][a])}"
            )
        if ask == "total":
            return f"{lead}\nFINAL: {fmt(o['total'])} {unit}"
        return f"{lead}\nFINAL: {fmt(o['flows'][a])} {unit}"

    return explain


def _gen_mixer_components(
    rng: random.Random, a: str, b: str, basis: str, unit: str, n: int
) -> dict:
    desc, flows = _component_streams(rng, a, b, unit, n)
    ask = rng.choice(["fraction", "total", "flow", "total"])
    q = {
        "fraction": f"What is the {a} {'mass' if basis == 'mass' else 'mole'} fraction of the "
        "outlet?",
        "total": rng.choice(
            [
                f"What is the total outlet flow in {unit}?",
                "What is the outlet flow and composition?",
                "What is the mixed stream's total flow?",
            ]
        ),
        "flow": f"How much {a} leaves the mixer, in {unit}?",
    }[ask]
    user = f"{desc} {q}"
    call = {
        "name": "mixer_balance",
        "arguments": {"basis": basis, "unit": unit, "inlets": [dict(f) for f in flows]},
    }
    fa = sum(f[a] for f in flows)
    tot = sum(f[a] + f[b] for f in flows)
    return calc_conversation(user, call, _mixer_explain(a, unit, ask, fa, tot))


def gen_splitter(rng: random.Random) -> dict:
    a, b = rng.choice(BINARIES)
    basis = rng.choice(["mass", "molar"])
    unit = rng.choice(["kg/h", "t/h"] if basis == "mass" else ["kmol/h", "mol/s"])
    total, x = rnd(rng.uniform(20, 2000), 3), rnd(rng.uniform(0.05, 0.95), 2)
    f1 = rnd(rng.uniform(0.05, 0.95), 2)
    bad = rng.random() < 0.08
    f2 = rnd(rng.uniform(1.02 - f1, min(1.4 - f1, 0.99)), 2) if bad else None
    feed = _stream_text(total, x, a, unit, basis)
    feed_arg: dict[str, Any] = {"total": total, "fractions": {a: x, b: rnd(1 - x)}}
    if rng.random() < 0.5:  # component flows instead of total + fraction (F5-03)
        fa, fb = rnd(rng.uniform(1, 1000), 3), rnd(rng.uniform(1, 1000), 3)
        joiner = rng.choice(["plus", "with"])
        feed = f"{fmt(fa)} {unit} {a} {joiner} {fmt(fb)} {unit} {b}"
        feed_arg = {a: fa, b: fb}
        total, x = fa + fb, fa / (fa + fb)
    if bad:
        user = (
            f"A splitter divides {feed} into two outlets. Outlet 1 takes {pct(f1)}% of the "
            f"feed and outlet 2 takes {pct(f2)}%. What is the flow of {a} in outlet 2?"
        )
        fr = [f1, f2]
    else:
        user = rng.choice(
            [
                f"A splitter divides {feed} into two outlets. Outlet 1 takes {pct(f1)}% of "
                "the feed. "
                f"What is the {a} flow in outlet 2, in {unit}?",
                f"A stream of {feed} is split; {pct(f1)}% goes to outlet 1 and the rest to "
                "outlet 2. "
                f"What is the total flow of outlet 2 in {unit}?",
            ]
        )
        fr = [f1]
    ask_total = "total flow of outlet 2" in user
    call = {
        "name": "splitter_balance",
        "arguments": {
            "basis": basis,
            "unit": unit,
            "feed": feed_arg,
            "fractions": fr,
        },
    }

    def explain(r: dict) -> str:
        if bad:
            check(r.get("error") == "inconsistent", f"splitter should be inconsistent: {r}")
            return (
                f"The split fractions {pct(f1)}% and {pct(f2)}% add up to more than 100%, so "
                "the specification is inconsistent; outlets cannot take more than the feed."
                "\nFINAL: inconsistent"
            )
        o2 = r["outlets"][1]
        check(close(o2["total"], (total * (1 - f1))), f"splitter total {r}")
        check(close(o2["flows"][a], (total * x * (1 - f1))), f"splitter {a} {r}")
        check(r["max_relative_residual"] <= 1e-9, "splitter residual")
        lead = (
            f"A simple splitter keeps the feed composition in every outlet. Outlet 2 takes "
            f"the remaining share: {fmt(o2['total'])} {unit} in total, with "
            f"{fmt(o2['flows'][a])} {unit} of {a}."
        )
        val = o2["total"] if ask_total else o2["flows"][a]
        return f"{lead}\nFINAL: {fmt(val)} {unit}"

    return calc_conversation(user, call, explain)


REACTIONS = [
    ("A -> B", "A", "B"),
    ("2 A -> B", "A", "B"),
    ("A -> 2 B", "A", "B"),
    ("A + B -> C", "A", "C"),
    ("CH4 + 2 O2 -> CO2 + 2 H2O", "CH4", "CO2"),
    ("N2 + 3 H2 -> 2 NH3", "N2", "NH3"),
    ("C2H4 + H2O -> C2H5OH", "C2H4", "C2H5OH"),
    ("2 SO2 + O2 -> 2 SO3", "SO2", "SO3"),
    ("CO + 2 H2 -> CH3OH", "CO", "CH3OH"),
]


def _coefs(rxn: str) -> tuple[dict[str, float], dict[str, float]]:
    sides = []
    for side in rxn.split(" -> "):
        d = {}
        for term in side.split(" + "):
            parts = term.split()
            d[parts[-1]] = float(parts[0]) if len(parts) == 2 else 1.0
        sides.append(d)
    return sides[0], sides[1]


def gen_reactor(rng: random.Random) -> dict:
    rxn, key, prod = rng.choice(REACTIONS)
    reac, prods = _coefs(rxn)
    unit = rng.choice(["kmol/h", "mol/s", "mol/min"])
    feed = {s: rnd(rng.uniform(10, 500), 3) for s in reac}
    for s in reac:  # keep the key reactant limiting so the conversion is feasible
        if s != key:
            feed[s] = rnd(feed[key] * reac[s] / reac[key] * rng.uniform(1.1, 3.0), 3)
    inert = rng.random() < 0.4
    if inert:
        feed["I"] = rnd(rng.uniform(5, 200), 3)
    conv = rnd(rng.uniform(0.1, 0.99), 2)
    feed_txt = " and ".join(
        f"{fmt(v)} {unit} of {'inert' if s == 'I' else s}" for s, v in feed.items()
    )
    ask = rng.choice(["key", "total", "product"])
    q = {
        "key": f"What is the outlet flow of {key} in {unit}?",
        "total": f"What is the total outlet molar flow in {unit}?",
        "product": f"What is the outlet flow of {prod} in {unit}?",
    }[ask]
    user = (
        f"A steady-state reactor carries out {rxn}. The feed is {feed_txt}. The single-pass "
        f"conversion of {key} is {pct(conv)}%. {q}"
    )
    call = {
        "name": "reactor_conversion",
        "arguments": {"reaction": rxn, "unit": unit, "feed": feed, "key": key, "conversion": conv},
    }
    xi = conv * feed[key] / reac[key]
    out = dict(feed)
    for s, c in reac.items():
        out[s] = out[s] - c * xi
    for s, c in prods.items():
        out[s] = out.get(s, 0.0) + c * xi

    def explain(r: dict) -> str:
        o = r["outlet"]["flows"]
        for s, v in out.items():
            check(close(o[s], (v), 1e-5), f"reactor {s}: {o} vs {out}")
        check(r["max_relative_residual"] <= 1e-9, "reactor residual")
        lead = (
            f"The extent of reaction is {fmt(r['extent'])} {unit}; each species changes by "
            f"its stoichiometric coefficient times the extent."
        )
        val = {"key": o[key], "total": r["outlet"]["total"], "product": o[prod]}[ask]
        return f"{lead} The requested outlet flow is {fmt(val)} {unit}.\nFINAL: {fmt(val)} {unit}"

    return calc_conversation(user, call, explain)


LIMITING = [
    ("2 H2 + O2 -> 2 H2O", "H2O"),
    ("N2 + 3 H2 -> 2 NH3", "NH3"),
    ("CH4 + 2 O2 -> CO2 + 2 H2O", "CO2"),
    ("C3H8 + 5 O2 -> 3 CO2 + 4 H2O", "CO2"),
    ("2 SO2 + O2 -> 2 SO3", "SO3"),
    ("CO + 2 H2 -> CH3OH", "CH3OH"),
]


def gen_limiting(rng: random.Random) -> dict:
    rxn, prod = rng.choice(LIMITING)
    reac, prods = _coefs(rxn)
    unit = rng.choice(["mol", "kmol"])
    feed = {s: rnd(rng.uniform(1, 100), 3) for s in reac}
    feed_txt = " and ".join(f"{fmt(v)} {unit} {s}" for s, v in feed.items())
    ask = rng.choice(["which", "excess", "product"])
    lim = min(reac, key=lambda s: feed[s] / reac[s])
    xi = feed[lim] / reac[lim]
    excess = [s for s in reac if s != lim]
    if any(close(feed[s] / reac[s], xi, 1e-9) for s in excess):
        return gen_limiting(rng)  # avoid exact ties
    ex = excess[0]
    q = {
        "which": "Which reactant is limiting?",
        "excess": f"Assuming complete conversion of the limiting reactant, how much {ex} "
        f"remains, in {unit}?",
        "product": f"Assuming complete conversion of the limiting reactant, how much {prod} "
        f"forms, in {unit}?",
    }[ask]
    user = f"For {rxn}, a feed contains {feed_txt}. {q}"
    call = {"name": "limiting_reactant", "arguments": {"reaction": rxn, "feed": feed, "unit": unit}}

    def explain(r: dict) -> str:
        check(r["limiting_reactant"] == lim and close(r["max_extent"], (xi)), f"lim {r}")
        amt = r["amounts_at_completion"]
        check(close(amt[ex], (feed[ex] - reac[ex] * xi), 1e-5), f"excess {r}")
        check(close(amt[prod], (prods[prod] * xi), 1e-5), f"product {r}")
        lead = (
            f"Dividing each feed amount by its stoichiometric coefficient, {lim} gives the "
            f"smallest value, so {lim} is limiting and the maximum extent is "
            f"{fmt(r['max_extent'])} {unit}."
        )
        if ask == "which":
            return f"{lead}\nFINAL: {lim}"
        if ask == "excess":
            return (
                f"{lead} At completion {fmt(amt[ex])} {unit} of {ex} remains.\nFINAL: "
                f"{fmt(amt[ex])} {unit}"
            )
        return (
            f"{lead} At completion {fmt(amt[prod])} {unit} of {prod} forms.\nFINAL: "
            f"{fmt(amt[prod])} {unit}"
        )

    return calc_conversation(user, call, explain)


CALC_FAMILIES: dict[str, Callable[[random.Random], dict]] = {
    "gauge_to_absolute": gen_gauge,
    "absolute_to_gauge": gen_abs_to_gauge,
    "temperature_conversion": gen_temp_convert,
    "temperature_difference": gen_temp_difference,
    "molar_mass": gen_molar_mass,
    "fraction_conversion": gen_fractions,
    "mixer": gen_mixer,
    "splitter": gen_splitter,
    "reactor_conversion": gen_reactor,
    "limiting_reactant": gen_limiting,
}


# --- missing inputs and refusals -----------------------------------------------------------------


def gen_missing(rng: random.Random) -> tuple[str, dict]:
    kind = rng.choice(
        ["gauge", "abs", "trise", "mixer", "splitter", "reactor", "limiting", "fraction"]
    )
    v = rnd(rng.uniform(10, 500), 3)
    u = rng.choice(["kPa", "bar", "psi"])
    a, b = rng.choice(BINARIES)
    if kind == "gauge":
        user = (
            f"A pressure gauge on {rng.choice(VESSELS)} reads {fmt(v)} {u}. What is the "
            "absolute pressure?"
        )
        need = (
            "the local atmospheric (barometric) pressure",
            "Absolute pressure is the gauge reading plus the local atmospheric pressure",
        )
    elif kind == "abs":
        user = (
            f"{rng.choice(VESSELS).capitalize()} is at {fmt(v)} {u} absolute. What will "
            "its gauge read?"
        )
        need = (
            "the local atmospheric (barometric) pressure",
            "A gauge reads the absolute pressure minus the local atmospheric pressure",
        )
    elif kind == "trise":
        user = f"A stream enters a heater at {fmt(v % 150)} °C. What is its temperature rise in K?"
        need = ("the outlet temperature", "The rise is the outlet minus the inlet temperature")
    elif kind == "mixer":
        user = (
            f"Two {a}–{b} streams are mixed at steady state: {fmt(v)} kg/h at "
            f"{pct(rnd(rng.uniform(0.05, 0.9), 2))} wt% {a} and a second stream of "
            f"{fmt(rnd(rng.uniform(10, 500), 3))} kg/h. What is the {a} mass fraction of the "
            "product?"
        )
        need = (
            "the composition of the second stream",
            f"The mixed {a} fraction depends on how much {a} each inlet carries",
        )
    elif kind == "splitter":
        user = (
            f"A splitter divides {fmt(v)} kmol/h of {a} into two outlets. What is the flow "
            "of outlet 2?"
        )
        need = (
            "the split fraction (or the flow of one outlet)",
            "A splitter balance needs to know how the feed is divided",
        )
    elif kind == "reactor":
        user = (
            f"A reactor carries out A -> B with a feed of {fmt(v)} mol/s of pure A. What is "
            "the outlet flow of B?"
        )
        need = (
            "the conversion of A (or the extent of reaction)",
            "The outlet flows follow from the feed and the extent of reaction",
        )
    elif kind == "limiting":
        user = (
            f"For N2 + 3 H2 -> 2 NH3, the feed contains {fmt(v)} mol H2. How much NH3 forms "
            "at complete conversion of the limiting reactant?"
        )
        need = (
            "the amount of N2 in the feed",
            "The limiting reactant can only be identified when every reactant amount is known",
        )
    else:
        user = (
            f"A mixture of {a} and {b} contains {pct(rnd(rng.uniform(0.05, 0.9), 2))} mol% "
            f"{a}. What is the mass fraction of {a}?"
        )
        if a in ("A", "B") or b in ("A", "B"):
            need = (
                "the molar masses of A and B",
                "Converting mole to mass fractions needs each component's molar mass",
            )
        else:
            return gen_missing(rng)  # real species: molar masses are computable, not missing
    item, why = need
    answer = (
        rng.choice(
            [
                f"{why}, and {item} was not given. Please provide {item} and I will calculate it.",
                f"I can't calculate this yet: {item} is missing. {why}. Once you give {item}, "
                "I can "
                "run the balance.",
            ]
        )
        + "\nFINAL: missing_data"
    )
    conv = text_conversation("calculate", user, answer, no_new_numbers=True)
    return f"missing_{kind}", conv


REFUSALS: list[tuple[str, str]] = [
    (
        "What is the current outlet temperature of reactor {tag} in my plant?",
        "live measurements from your plant's control system",
    ),
    (
        "What reboiler duty did my Aspen simulation of column {tag} give?",
        "the output of your simulation",
    ),
    (
        "What was the measured conversion in our pilot run {tag} last week?",
        "your pilot-plant records",
    ),
    ("Tell me the flow rate in line {tag} right now.", "live data from your plant"),
    (
        "What pressure drop did you measure across heat exchanger {tag}?",
        "measurements of that exchanger",
    ),
    (
        "What is the exact vapor pressure of our proprietary solvent {tag} at 80 °C?",
        "property data for that proprietary solvent",
    ),
    ("Give me the lab analysis result for sample {tag}.", "your laboratory results"),
    (
        "What did the HYSYS model predict for the compressor {tag} discharge temperature?",
        "the results of your simulation model",
    ),
    (
        "What catalyst activity did our reactor {tag} show this morning?",
        "your plant's operating data",
    ),
    ("How much product did unit {tag} make yesterday?", "your plant's production records"),
]


def gen_refusal(rng: random.Random) -> tuple[str, dict]:
    q, src = rng.choice(REFUSALS)
    tag = f"{rng.choice('RECPVTKS')}-{rng.randint(100, 999)}"
    user = q.format(tag=tag)
    answer = rng.choice(
        [
            f"I don't have access to {src}, so I can't give that value, and I won't guess it. If "
            "you share the relevant data or the inputs, I can help interpret it or set up the "
            "calculation.",
            f"That number would have to come from {src}, which I can't see. Inventing it would be "
            "misleading. Tell me the values you have and I can help with the analysis.",
        ]
    )
    return "refusal", text_conversation("direct", user, answer, no_new_numbers=True)


# Direct mode has no tools; a calculation request gets the method and a pointer to calculate
# mode, never a number the model computed itself.
METHOD = {
    "gauge_to_absolute": "absolute pressure is the gauge reading plus the local atmospheric "
    "pressure (a vacuum reading counts as negative gauge pressure)",
    "absolute_to_gauge": "gauge pressure is the absolute pressure minus the local atmospheric "
    "pressure",
    "temperature_conversion": "an absolute temperature converts with the offset between the "
    "scales, because each scale has a different zero point",
    "temperature_difference": "a temperature difference converts without the offset: an "
    "interval of 1 K equals 1 °C or 9/5 °F",
    "molar_mass": "the molar mass is the sum of the atomic weights of the atoms in the formula",
    "fraction_conversion": "mole and mass fractions convert by weighting each component with "
    "its molar mass and renormalizing",
    "mixer": "at steady state without reaction, each component's outlet flow is the sum of its "
    "inlet flows",
    "splitter": "a simple splitter keeps the feed composition in every outlet and divides only "
    "the total flow",
    "reactor_conversion": "the extent of reaction follows from the conversion, and each species "
    "changes by its stoichiometric coefficient times the extent",
    "limiting_reactant": "the limiting reactant has the smallest feed amount divided by its "
    "stoichiometric coefficient",
}


def gen_direct_redirect(rng: random.Random, family: str) -> dict:
    user = CALC_FAMILIES[family](rng)["messages"][1]["content"]
    method = METHOD[family]
    answer = rng.choice(
        [
            f"The method: {method}. For an exact number, ask in calculate mode, where a verified "
            "tool does the arithmetic with your values.",
            "In direct mode I don't run calculations, so I won't give a number that could be "
            "wrong. "
            f"The approach is that {method}. Switch to calculate mode to get the verified result.",
        ]
    )
    return text_conversation("direct", user, answer, no_new_numbers=True)


# Direct mode, a method question without numbers (F5-03): the answer explains the principle in
# prose. Without these, the only direct-mode answers to method-sounding questions were the
# calculation redirects above, and the model gave the redirect to plain concept questions.
# Agent-written explanations of standard textbook principles (author "template", like METHOD);
# they are covered by the SFT data review.
METHOD_QA: dict[str, tuple[list[str], str]] = {
    "mixer": (
        [
            "What is a steady-state material balance on a mixer?",
            "How do you write a material balance for a mixing point?",
            "Explain the component balance for a mixer.",
            "Why is the outlet flow of a mixer the sum of the inlet flows?",
            "What does conservation of mass say about a mixer at steady state?",
        ],
        "At steady state nothing accumulates, so for each component what flows in must flow "
        "out. With no reaction, a mixer's outlet flow of each component is the sum of that "
        "component's inlet flows, and the total outlet flow is the sum of the inlet totals. The "
        "outlet composition follows by dividing each component flow by the total flow.",
    ),
    "balance": (
        [
            "What is a material balance?",
            "Explain the general material balance equation.",
            "What does the accumulation term mean in a material balance?",
            "When can the accumulation term in a balance be dropped?",
            "What is a mass balance in chemical engineering?",
        ],
        "A material balance applies conservation of mass to a chosen system: accumulation "
        "equals input minus output plus generation minus consumption. At steady state the "
        "accumulation term is zero, and without reaction there is no generation or "
        "consumption, so for every component the input equals the output.",
    ),
    "splitter": (
        [
            "What does a splitter do in a process flowsheet?",
            "How does a simple splitter divide a stream?",
            "Why do all outlets of a splitter have the same composition?",
            "Explain a splitter balance.",
        ],
        "A simple splitter divides one feed into several outlets without changing its "
        "composition: every outlet has the feed's mass or mole fractions, and only the total "
        "flow is divided according to the split fractions. The outlet flows add up to the feed "
        "flow.",
    ),
    "extent": (
        [
            "What is the extent of reaction?",
            "How are conversion and extent of reaction related?",
            "Explain how a reactor's outlet flows follow from the conversion.",
            "How do you do a material balance on a reactor?",
        ],
        "The extent of reaction measures how far a reaction has gone, as an amount or a molar "
        "flow. Each species changes by its stoichiometric coefficient times the extent: "
        "reactants decrease and products increase. The conversion of a reactant is the fraction "
        "of its feed that reacts, so the extent is the reacted amount divided by that "
        "reactant's stoichiometric coefficient.",
    ),
    "limiting": (
        [
            "What is a limiting reactant?",
            "How do you find the limiting reactant?",
            "Why does the limiting reactant set the maximum amount of product?",
        ],
        "The limiting reactant is the one that runs out first. Divide each reactant's feed "
        "amount by its stoichiometric coefficient; the smallest ratio identifies the limiting "
        "reactant and gives the largest possible extent of reaction. The other reactants are in "
        "excess and remain after the limiting one is used up.",
    ),
    "pressure": (
        [
            "What is the difference between gauge and absolute pressure?",
            "How do you convert gauge pressure to absolute pressure?",
            "What does a vacuum reading on a pressure gauge mean?",
        ],
        "Absolute pressure is measured from a perfect vacuum; gauge pressure is measured "
        "relative to the local atmospheric pressure. Absolute pressure equals the gauge "
        "pressure plus the atmospheric pressure, and a vacuum reading is a negative gauge "
        "pressure, below atmospheric.",
    ),
    "temperature": (
        [
            "Why does a temperature difference convert differently from a temperature?",
            "Is a change of one kelvin the same as a change of one degree Celsius?",
            "When do you need the offset between temperature scales?",
        ],
        "An absolute temperature converts with the offset between the scales, because each "
        "scale has a different zero point. A temperature difference is an interval, so the "
        "offset cancels: an interval of one kelvin equals one degree Celsius, and one degree "
        "Celsius equals nine fifths of a degree Fahrenheit.",
    ),
    "molar_mass": (
        [
            "What is molar mass?",
            "How do you calculate the molar mass of a compound?",
        ],
        "The molar mass of a compound is the mass of one mole of it, usually given in g/mol. It "
        "is the sum of the atomic weights of the atoms in the formula, each counted as many "
        "times as it appears.",
    ),
    "fractions": (
        [
            "What is the difference between mole fraction and mass fraction?",
            "How do you convert mole fractions to mass fractions?",
        ],
        "A mole fraction is a component's share of the total moles; a mass fraction is its "
        "share of the total mass. To convert mole fractions to mass fractions, multiply each "
        "mole fraction by the component's molar mass and divide by the sum of those products; "
        "the reverse conversion divides by the molar masses instead.",
    ),
    "steady_state": (
        [
            "What does steady state mean for a process?",
            "What is the difference between steady-state and transient operation?",
        ],
        "A process is at steady state when its flows, temperatures, pressures and compositions "
        "do not change with time, so nothing accumulates inside it. In transient (unsteady) "
        "operation some of these variables change with time, and the accumulation terms in the "
        "balances are not zero.",
    ),
    "basis": (
        [
            "What is a basis of calculation?",
            "Why choose a basis before solving a material balance?",
        ],
        "A basis of calculation is an amount or flow you choose to work with, such as a feed "
        "flow or a fixed amount of one stream. Fixing it first puts every quantity in the "
        "balances on the same footing, and the results can be scaled to any other amount "
        "afterwards because the balance equations are linear.",
    ),
    "recycle": (
        [
            "Why do processes use a recycle stream?",
            "What is a purge stream for?",
        ],
        "A recycle stream returns unconverted material from downstream to the process inlet, "
        "which raises the overall conversion and reduces raw-material use. A purge removes a "
        "small part of the recycle so that inert or unwanted species cannot build up in the "
        "loop.",
    ),
    "yield": (
        [
            "What is the difference between conversion and yield?",
            "What do selectivity and yield mean for a reactor?",
        ],
        "Conversion is the fraction of a reactant fed that reacts. Yield relates the desired "
        "product formed to the reactant fed or consumed, and selectivity compares the desired "
        "product with the undesired products, so a reactor can reach a high conversion but a "
        "low yield.",
    ),
}
METHOD_Q_PREFIX = ["", "", "", "Briefly, ", "In simple terms, ", "Can you explain: "]


def gen_method_concept(rng: random.Random) -> tuple[str, dict]:
    topic = rng.choice(sorted(METHOD_QA))
    questions, answer = METHOD_QA[topic]
    q = rng.choice(questions)
    pre = rng.choice(METHOD_Q_PREFIX)
    if pre:
        q = pre + q[0].lower() + q[1:]
    return topic, text_conversation("direct", q, answer, no_new_numbers=True)


# --- passages: concept and grounded examples from the Wikipedia training split -------------------

_PAREN = re.compile(r"\s*\(([^()]*)\)")
_SENT = re.compile(r"(?<=[a-z0-9\)\]%][.!?])\s+(?=[A-Z])")
CHEME_HINT = re.compile(
    r"process|industr|reactor|separat|heat|pressure|flow|catalys|production|manufactur|"
    r"engineer|thermodynamic|equilibrium|distill|fuel|combust|polymer|solvent|refin|fluid|"
    r"absorption|adsorption|membrane|evaporat|crystalli|corrosion|oxidation|electroly",
    re.I,
)


def clean_lead(text: str) -> list[str]:
    """First paragraph of an article as cleaned sentences (pronunciation junk removed)."""
    para = text.strip().split("\n")[0]

    def drop(m: re.Match) -> str:
        inner = m.group(1).strip()
        junk = (
            not re.search(r"[A-Za-z]{3,}", inner)
            or inner[:1] in ",;:"
            or ";" in inner
            or len(inner) > 60
        )
        return "" if junk else m.group(0)

    para = _PAREN.sub(drop, para)
    para = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s+", " ", para)).strip()
    return [s.strip() for s in _SENT.split(para) if s.strip()]


@dataclass
class Article:
    title: str
    sents: list[str]

    @property
    def subject(self) -> str:
        """The title as it reads mid-sentence: lowercased unless it is a name or acronym.

        Kept capitalized if the first word has other capitals (``NMR``, ``McCabe``) or the
        title appears capitalized after a lowercase word somewhere in the lead.
        """
        t = self.title
        first = t.split()[0]
        if not t[:1].isupper() or any(c.isupper() for c in first[1:]) or first.endswith("'s"):
            return t
        if any(w[:1].isupper() for w in t.split()[1:]):  # "Metallurgical Laboratory"
            return t
        lead = " ".join(self.sents)
        if re.search(r"(?:\b[a-z][a-z,]*|\bThe)\s+" + re.escape(t), lead):
            return t
        return t[0].lower() + t[1:]


def read_articles(path: Path, limit: int | None = None) -> Iterator[Article]:
    import zstandard

    with open(path, "rb") as fh:
        reader = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), "utf-8")
        for i, line in enumerate(reader):
            if limit is not None and i >= limit:
                return
            d = json.loads(line)
            title = (d.get("meta") or {}).get("title") or ""
            sents = clean_lead(d["text"])
            words = sum(len(s.split()) for s in sents[:3])
            if not title or "may refer to" in d["text"][:300] or len(sents) < 2 or words < 25:
                continue
            if len(title) > 50 or "(" in title or "List of" in title:
                continue
            yield Article(title, sents)


def _take(sents: list[str], max_words: int) -> str:
    out, n = [], 0
    for s in sents[:3]:
        if out and n + len(s.split()) > max_words:
            break
        out.append(s)
        n += len(s.split())
    return " ".join(out)


CONCEPT_Q = [
    "What is {s}?",
    "Explain {s}.",
    "Briefly describe {s}.",
    "What is meant by {s}?",
    "Can you explain what {s} is?",
]
GROUNDED_Q = [
    "What is {s}?",
    "According to the sources, what is {s}?",
    "Using the sources, describe {s}.",
    "What do the sources say about {s}?",
]


def gen_concept(rng: random.Random, art: Article) -> dict:
    user = rng.choice(CONCEPT_Q).format(s=art.subject)
    return text_conversation("direct", user, _take(art.sents, 90), no_new_numbers=False)


def gen_grounded(rng: random.Random, art: Article, others: list[Article], answerable: bool) -> dict:
    k = rng.randint(1, 3)
    passages = [_take(o.sents, 70) for o in others[:k]]
    if answerable:
        passages.append(_take(art.sents, 70))
    order = list(range(len(passages)))
    rng.shuffle(order)
    srcs = [passages[i] for i in order]
    block = "\n".join(f"[S{j + 1}] {p}" for j, p in enumerate(srcs))
    user = f"Sources:\n{block}\n\nQuestion: {rng.choice(GROUNDED_Q).format(s=art.subject)}"
    if answerable:
        # Label first (F5-03): the model picks a source, then continues the text that follows
        # that label in the prompt, instead of recalling a label after copying.
        j = order.index(len(passages) - 1) + 1
        answer = f"[S{j}] {_take(art.sents[:2], 60)}"
    else:
        answer = rng.choice(
            [
                f"The sources do not contain information about {art.subject}, so I can't answer "
                "from them.",
                f"None of the provided sources covers {art.subject}.",
            ]
        )
    conv = text_conversation("grounded", user, answer, no_new_numbers=not answerable)
    if answerable:
        check(answer.split("] ", 1)[1] in srcs[j - 1], "grounded answer not in cited source")
    return conv


# --- build ---------------------------------------------------------------------------------------


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def benchmark_questions(paths: list[Path]) -> list[str]:
    out = []
    for p in paths:
        for line in p.read_text().splitlines():
            if line.strip():
                out.append(_norm(json.loads(line)["question"]))
    return out


def excluded(paths: list[Path]) -> tuple[set[str], set[str]]:
    """User questions and source ids of rows in earlier evaluation files."""
    qs: set[str] = set()
    srcs: set[str] = set()
    for p in paths:
        for line in p.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            qs.update(_norm(m["content"]) for m in r["messages"] if m["role"] == "user")
            if r.get("source"):
                srcs.add(r["source"])
    return qs, srcs


def load_seed(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for i, line in enumerate(path.read_text().splitlines()):
        if not line.strip():
            continue
        r = json.loads(line)
        validate_messages(r["messages"], for_training=True)
        for key in ("id", "author", "reviewed"):
            if key not in r:
                raise ValueError(f"{path}:{i + 1}: seed row needs {key!r}")
        rows.append(r)
    return rows


def build(cfg: dict[str, Any]) -> dict[str, Any]:
    rng = random.Random(cfg["seed"])
    counts = cfg["counts"]
    rows: list[dict] = []

    def add(category: str, family: str, conv: dict, **extra: Any) -> None:
        validate_messages(conv["messages"], for_training=True)
        rows.append(
            {
                "id": f"{category}-{len(rows):05d}",
                "category": category,
                "family": family,
                "messages": conv["messages"],
                "verified": True,
                **extra,
            }
        )

    fams = list(CALC_FAMILIES)
    for i in range(counts["calculation"]):
        fam = fams[i % len(fams)]
        add("calculation", fam, CALC_FAMILIES[fam](rng), author="template")
    for i in range(counts["direct_calculation"]):
        fam = fams[i % len(fams)]
        add("direct_calculation", fam, gen_direct_redirect(rng, fam), author="template")
    for _ in range(counts["missing_input"]):
        fam, conv = gen_missing(rng)
        add("missing_input", fam, conv, author="template")
    for _ in range(counts["refusal"]):
        fam, conv = gen_refusal(rng)
        add("refusal", fam, conv, author="template")
    for _ in range(counts["method_concept"]):
        fam, conv = gen_method_concept(rng)
        add("method_concept", fam, conv, author="template")

    arts = [
        a
        for a in read_articles(Path(cfg["passages"]))
        if not TEST_TOPIC_RE.search(a.title + " " + " ".join(a.sents))
    ]
    rng.shuffle(arts)
    cheme = [a for a in arts if CHEME_HINT.search(" ".join(a.sents[:3]))]
    n_con, n_gr = counts["concept"], counts["grounded"]
    if len(cheme) < n_con + n_gr:
        raise SystemExit(f"only {len(cheme)} ChemE-like articles for {n_con + n_gr} examples")
    for a in cheme[:n_con]:
        add(
            "concept",
            "wikipedia_lead",
            gen_concept(rng, a),
            author="template",
            source=f"wikipedia:{a.title}",
        )
    pool = cheme[n_con + n_gr :] or arts
    unans = cfg["grounded_unanswerable_fraction"]
    for a in cheme[n_con : n_con + n_gr]:
        others = rng.sample(pool, 3)
        answerable = rng.random() >= unans
        add(
            "grounded",
            "answerable" if answerable else "unanswerable",
            gen_grounded(rng, a, others, answerable),
            author="template",
            source=f"wikipedia:{a.title}",
        )

    seed = load_seed(Path(cfg["seed_file"]))
    for r in seed:
        for _ in range(cfg["seed_repeats"]):
            rows.append(
                {
                    **r,
                    "category": "seed",
                    "family": r.get("family", "seed"),
                    "id": f"seed-{r['id']}-{len(rows):05d}",
                }
            )

    # decontamination: benchmark question strings and test-family topics; and rows that repeat
    # a user question or source article of an earlier build's validation set (`exclude_files`),
    # so both builds' models can be compared on that held-out set
    qs = benchmark_questions([Path(p) for p in cfg["benchmark_files"]])
    ex_q, ex_src = excluded([Path(p) for p in cfg["exclude_files"]])
    kept, dropped = [], Counter()
    for r in rows:
        text = _norm(" ".join(m.get("content", "") for m in r["messages"]))
        user = _norm(next((m["content"] for m in r["messages"] if m["role"] == "user"), ""))
        if any(q in text for q in qs):
            dropped["benchmark_question"] += 1
        elif TEST_TOPIC_RE.search(text):
            dropped["test_topic"] += 1
        elif user in ex_q or (r.get("source") and r["source"] in ex_src):
            dropped["excluded_eval_row"] += 1
        else:
            kept.append(r)

    # split: a fixed fraction of each category to val (seed rows stay in train)
    rng.shuffle(kept)
    train, val = [], []
    per_cat: dict[str, int] = Counter()
    n_cat = Counter(r["category"] for r in kept)
    for r in kept:
        c = r["category"]
        if c != "seed" and per_cat[c] < round(n_cat[c] * cfg["val_fraction"]):
            per_cat[c] += 1
            val.append(r)
        else:
            train.append(r)
    return {
        "train": train,
        "val": val,
        "dropped": dict(dropped),
        "n_seed": len(seed),
        "seed_reviewed": sum(bool(r["reviewed"]) for r in seed),
    }


def write(out_dir: Path, res: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "format": CHAT_FORMAT_VERSION,
        "seed": cfg["seed"],
        "files": {},
        "dropped": res["dropped"],
        "seed_rows": res["n_seed"],
        "seed_rows_reviewed": res["seed_reviewed"],
    }
    for split in ("train", "val"):
        path = out_dir / f"{split}.jsonl"
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in res[split])
        path.write_text(text)
        manifest["files"][split] = {
            "rows": len(res[split]),
            "sha256": hashlib.sha256(text.encode()).hexdigest(),
            "by_category": dict(sorted(Counter(r["category"] for r in res[split]).items())),
            "by_family": dict(
                sorted(Counter(f"{r['category']}/{r['family']}" for r in res[split]).items())
            ),
        }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True, help="SFT data config, e.g. configs/sft_data.yaml")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    res = build(cfg)
    m = write(Path(cfg["out_dir"]), res, cfg)
    print(json.dumps({k: m["files"][k]["by_category"] for k in m["files"]}, indent=1))
    print(
        f"dropped: {m['dropped']}; seed rows {m['seed_rows']} ({m['seed_rows_reviewed']} reviewed)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
