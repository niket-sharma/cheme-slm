# ruff: noqa: E501
"""F1-03 candidate items, drafted by a coding agent (2026-12-19). NOT REVIEWED.

The fast plan says F1-03 is human work: "an agent may build tooling but must not write the
reviewed items". This script writes *candidates* only. Every item it emits carries
``"reviewed": false`` and a ``notes`` line saying it is an agent draft. A human reviewer checks
each item (question wording, inputs, the formula below, tolerance, family and split) and only
then sets ``"reviewed": true`` and ``"reviewer": "<name>"``.

Answers are computed here from first-principles formulas, written out per family, using plain
Python and IUPAC conventional atomic weights. This script deliberately does not import
`cheme_slm.chemverify`, so it is an independent check on the calculation tools. References name
the governing relation rather than a textbook section, to avoid citing pages nobody has checked.

Split policy (unchanged from F1-01): dev and test are split by family. New families go to
`test` unless noted, so the frozen test set grows beyond four families; the existing families
keep their split.

    uv run python evaluation/cheme/drafts/f1_03_candidates.py            # writes the files
    uv run python evaluation/cheme/drafts/f1_03_candidates.py --check    # recompute only
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = {"dev": HERE.parent / "dev.jsonl", "test": HERE.parent / "test.jsonl"}
NOTE = "F1-03 candidate drafted by a coding agent on 2026-12-19; answer from drafts/f1_03_candidates.py; needs human review"
G = 9.81
R = 8.314
# IUPAC 2021 conventional atomic weights (abridged), independent of chemverify.
AW = {"H": 1.008, "C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06, "Cl": 35.45, "Na": 22.990,
      "Ca": 40.078, "K": 39.098, "Fe": 55.845}  # fmt: skip

ITEMS: list[dict] = []


def sig(x: float, n: int = 7) -> float:
    if x == 0:
        return 0.0
    return float(f"{x:.{n}g}")


def q(value: float, unit: str) -> dict:
    return {"value": value, "unit": unit}


def num(value: float, unit: str, rtol: float = 0.005, atol: float = 0.0) -> dict:
    return {"type": "numeric", "value": sig(value), "unit": unit, "atol": atol, "rtol": rtol}


def label(name: str) -> dict:
    return {"type": "label", "label": name}


def add(id_, family, category, split, question, inputs, basis, assumptions, answer, tools, refs,
        difficulty="medium"):  # fmt: skip
    ITEMS.append({
        "id": id_, "family": family, "category": category, "split": split,
        "question": question, "inputs": inputs, "basis": basis,
        "assumptions": list(assumptions), "answer": answer, "allowed_tools": list(tools),
        "references": list(refs), "difficulty": difficulty, "reviewed": False, "notes": NOTE,
    })  # fmt: skip


# =============================== TEST: new families ===============================================

# --- energy_power_conversion (unit_conversion) -------------------------------------------------
# Exact definitions: 1 Btu(IT) = 1055.05585 J; 1 psi = 6.894757 kPa; 1 US gal = 3.785411784 L;
# 1 lb = 0.45359237 kg; 1 kcal (thermochemical) = 4.184 kJ.
F, C = "energy_power_conversion", "unit_conversion"
REF = ["Exact unit definitions (NIST SP 811, Appendix B)"]
add(
    "uc-ep-101",
    F,
    C,
    "test",
    "A heater duty is quoted as 500,000 Btu/h. Express it in kW.",
    {"Q": q(500000, "Btu/h")},
    "power conversion",
    [],
    num(500000 * 1055.05585 / 3600 / 1000, "kW", 0.002),
    ["units", "calculator"],
    REF,
    "easy",
)
add(
    "uc-ep-102",
    F,
    C,
    "test",
    "A relief valve is set at 150 psig. Express the set pressure in kPa (gauge).",
    {"p": q(150, "psi")},
    "gauge pressure stays gauge",
    ["the set point is a gauge value"],
    num(150 * 6.894757, "kPa", 0.002),
    ["units", "calculator"],
    REF,
    "easy",
)
add(
    "uc-ep-103",
    F,
    C,
    "test",
    "A pump delivers 250 US gal/min. What is the flow in m3/h?",
    {"V": q(250, "gal/min")},
    "volumetric flow conversion",
    ["US liquid gallon"],
    num(250 * 3.785411784e-3 * 60, "m**3/h", 0.002),
    ["units", "calculator"],
    REF,
    "easy",
)
add(
    "uc-ep-104",
    F,
    C,
    "test",
    "A boiler produces 20,000 lb/h of steam. What is this in kg/s?",
    {"m": q(20000, "lb/h")},
    "mass flow conversion",
    ["avoirdupois pound"],
    num(20000 * 0.45359237 / 3600, "kg/s", 0.002),
    ["units", "calculator"],
    REF,
    "easy",
)
add(
    "uc-ep-105",
    F,
    C,
    "test",
    "A reaction releases 2500 kcal per kmol. Express this in kJ/mol.",
    {"dH": q(2500, "kcal/kmol")},
    "energy per amount conversion",
    ["thermochemical calorie, 1 cal = 4.184 J"],
    num(2500 * 4.184 / 1000, "kJ/mol", 0.002),
    ["units", "calculator"],
    REF,
    "medium",
)

# --- molar_mass_formula (stoichiometry) ----------------------------------------------------------
F, C = "molar_mass_formula", "stoichiometry"
REF = ["Sum of IUPAC conventional atomic weights over the formula"]
for i, (name, formula, counts) in enumerate([
    ("sulfuric acid", "H2SO4", {"H": 2, "S": 1, "O": 4}),
    ("benzene", "C6H6", {"C": 6, "H": 6}),
    ("calcium hydroxide", "Ca(OH)2", {"Ca": 1, "O": 2, "H": 2}),
    ("ethanol", "C2H5OH", {"C": 2, "H": 6, "O": 1}),
    ("potassium chloride", "KCl", {"K": 1, "Cl": 1}),
], start=101):  # fmt: skip
    mm = sum(AW[e] * n for e, n in counts.items())
    add(
        f"st-mm-{i}",
        F,
        C,
        "test",
        f"What is the molar mass of {name} ({formula}) in g/mol? Use standard atomic weights.",
        {"formula": formula},
        "standard atomic weights",
        ["natural isotopic composition"],
        num(mm, "g/mol", 0.002),
        ["units", "calculator"],
        REF,
        "easy",
    )

# --- reynolds_regime (fluids) --------------------------------------------------------------------
F, C = "reynolds_regime", "fluids"
REF = ["Re = rho v D / mu (pipe flow); laminar below about 2100"]
for i, (rho, v, D, mu, fluid) in enumerate([
    (998.0, 1.5, 0.05, 1.0e-3, "water"),
    (870.0, 0.4, 0.10, 0.05, "an oil"),
    (1.2, 10.0, 0.20, 1.8e-5, "air"),
    (1260.0, 0.05, 0.025, 1.41, "glycerol"),
], start=101):  # fmt: skip
    add(
        f"fl-re-{i}",
        F,
        C,
        "test",
        f"{fluid[0].upper() + fluid[1:]} (density {rho:g} kg/m3, viscosity {mu:g} Pa·s) flows at "
        f"{v:g} m/s in a pipe of {D:g} m inside diameter. What is the Reynolds number?",
        {"rho": q(rho, "kg/m**3"), "v": q(v, "m/s"), "D": q(D, "m"), "mu": q(mu, "Pa*s")},
        "pipe flow",
        ["fully developed flow, circular pipe"],
        num(rho * v * D / mu, "dimensionless", 0.005),
        ["calculator"],
        REF,
        "easy",
    )
add(
    "fl-re-105",
    F,
    C,
    "test",
    "Water flows at 2 m/s in a 0.08 m inside-diameter pipe. What is the Reynolds number?",
    {"v": q(2, "m/s"), "D": q(0.08, "m")},
    "pipe flow",
    ["do not assume property values"],
    label("missing_data"),
    ["calculator"],
    REF,
    "easy",
)

# --- pump_power (fluids) -------------------------------------------------------------------------
F, C = "pump_power", "fluids"
REF = ["Shaft power = rho g Q H / eta"]
for i, (rho, Q_h, H, eta) in enumerate([
    (1000.0, 36.0, 25.0, 0.70),
    (850.0, 120.0, 40.0, 0.75),
    (1100.0, 18.0, 60.0, 0.60),
], start=101):  # fmt: skip
    P = rho * G * (Q_h / 3600) * H / eta / 1000
    add(f"fl-pp-{i}", F, C, "test",
        f"A pump moves {Q_h:g} m3/h of liquid (density {rho:g} kg/m3) against a total head of "
        f"{H:g} m with an efficiency of {eta * 100:g}%. What shaft power is required, in kW? "
        "Use g = 9.81 m/s2.",
        {"rho": q(rho, "kg/m**3"), "Q": q(Q_h, "m**3/h"), "H": q(H, "m"),
         "eta": q(eta, "dimensionless")},
        "shaft power", ["steady flow", "efficiency includes all pump losses"],
        num(P, "kW", 0.005), ["calculator"], REF)  # fmt: skip
add(
    "fl-pp-104",
    F,
    C,
    "test",
    "A pump moves 50 m3/h of water (density 1000 kg/m3) against a total head of 30 m. "
    "What shaft power is required, in kW?",
    {"rho": q(1000, "kg/m**3"), "Q": q(50, "m**3/h"), "H": q(30, "m")},
    "shaft power",
    ["the pump efficiency is not given; do not assume one"],
    label("missing_data"),
    ["calculator"],
    REF,
)
add(
    "fl-pp-105",
    F,
    C,
    "test",
    "A pump moving 20 m3/h of water against 15 m of head is specified with an efficiency of 120%. "
    "What shaft power is required?",
    {"Q": q(20, "m**3/h"), "H": q(15, "m"), "eta": q(1.2, "dimensionless")},
    "shaft power",
    ["a pump cannot deliver more hydraulic power than it receives"],
    label("infeasible"),
    ["calculator"],
    REF,
)

# --- conduction_heat_loss (heat_transfer) --------------------------------------------------------
F, C = "conduction_heat_loss", "heat_transfer"
REF = ["Fourier's law for a plane wall: Q = k A (T1 - T2) / L"]
for i, (k, A, T1, T2, L, unit, scale) in enumerate([
    (0.04, 20.0, 180.0, 40.0, 0.10, "W", 1.0),
    (1.7, 12.0, 900.0, 300.0, 0.23, "kW", 1e-3),
    (0.15, 5.0, 60.0, 25.0, 0.02, "W", 1.0),
], start=101):  # fmt: skip
    add(f"ht-cd-{i}", F, C, "test",
        f"A flat wall of area {A:g} m2 and thickness {L:g} m has thermal conductivity {k:g} "
        f"W/(m·K). Its faces are at {T1:g} °C and {T2:g} °C. What is the steady conduction heat "
        f"flow through it, in {unit}?",
        {"k": q(k, "W/(m*K)"), "A": q(A, "m**2"), "L": q(L, "m"), "T1": q(T1, "degC"),
         "T2": q(T2, "degC")},
        "plane wall, steady", ["constant conductivity", "one-dimensional conduction"],
        num(k * A * (T1 - T2) / L * scale, unit, 0.005), ["calculator"], REF)  # fmt: skip
add("ht-cd-104", F, C, "test",
    "A 0.05 m thick insulation layer (k = 0.05 W/(m·K)) loses 250 W/m2 by conduction. Its cold "
    "face is at 30 °C. What is the hot-face temperature, in °C?",
    {"k": q(0.05, "W/(m*K)"), "L": q(0.05, "m"), "qflux": q(250, "W/m**2"),
     "T_cold": q(30, "degC")},
    "plane wall, steady", ["constant conductivity"], num(30 + 250 * 0.05 / 0.05, "degC", 0.002),
    ["calculator"], REF)  # fmt: skip
add(
    "ht-cd-105",
    F,
    C,
    "test",
    "A steel plate 0.01 m thick has its faces at 120 °C and 80 °C. What is the conduction heat "
    "flux through it, in W/m2?",
    {"L": q(0.01, "m"), "T1": q(120, "degC"), "T2": q(80, "degC")},
    "plane wall, steady",
    ["the conductivity is not given; do not assume a value"],
    label("missing_data"),
    ["calculator"],
    REF,
    "easy",
)

# --- antoine_vapor_pressure (vle_separation) ----------------------------------------------------
# log10(P/mmHg) = A - B / (C + T/°C). Constants are given in the question; 1 mmHg = 0.133322 kPa.
F, C = "antoine_vapor_pressure", "vle_separation"
REF = ["Antoine equation, log10(P/mmHg) = A - B/(C + T/degC), constants as stated"]
for i, (name, A, B, Cc, T) in enumerate([
    ("water", 8.07131, 1730.63, 233.426, 60.0),
    ("benzene", 6.90565, 1211.033, 220.79, 50.0),
    ("toluene", 6.95464, 1344.8, 219.482, 90.0),
    ("acetone", 7.02447, 1161.0, 224.0, 30.0),
], start=101):  # fmt: skip
    p = 10 ** (A - B / (Cc + T)) * 0.133322
    add(f"vle-ant-{i}", F, C, "test",
        f"For {name}, the Antoine constants are A = {A:g}, B = {B:g}, C = {Cc:g} with P in mmHg "
        f"and T in °C (log10 form). What is its vapor pressure at {T:g} °C, in kPa?",
        {"A": q(A, "dimensionless"), "B": q(B, "dimensionless"), "C": q(Cc, "dimensionless"),
         "T": q(T, "degC")},
        "Antoine, log10, mmHg and degC", ["constants valid at this temperature"],
        num(p, "kPa", 0.005), ["calculator", "units"], REF)  # fmt: skip
add(
    "vle-ant-105",
    F,
    C,
    "test",
    "The Antoine equation for a solvent gives P in mmHg with T in °C. What is the solvent's vapor "
    "pressure at 70 °C, in kPa?",
    {"T": q(70, "degC")},
    "Antoine",
    ["the constants are not given; do not assume them"],
    label("missing_data"),
    ["calculator"],
    REF,
    "easy",
)

# --- batch_first_order (kinetics_reactor) ------------------------------------------------------
F, C = "batch_first_order", "kinetics_reactor"
REF = ["First-order batch reactor: t = ln(1/(1 - X)) / k; half-life ln 2 / k"]
for i, (k, unit_k, X, t_unit, f) in enumerate([
    (0.05, "1/min", 0.90, "min", 1.0),
    (0.002, "1/s", 0.50, "min", 1 / 60),
    (0.3, "1/h", 0.99, "h", 1.0),
], start=101):  # fmt: skip
    add(f"kin-bt-{i}", F, C, "test",
        f"A first-order reaction A -> B with k = {k:g} {unit_k} runs in a well-mixed batch "
        f"reactor. How long does it take to reach {X * 100:g}% conversion, in {t_unit}?",
        {"k": q(k, unit_k), "X": q(X, "dimensionless")}, "isothermal batch, constant volume",
        ["ideal batch reactor"], num(math.log(1 / (1 - X)) / k * f, t_unit, 0.005),
        ["calculator"], REF)  # fmt: skip
add(
    "kin-bt-104",
    F,
    C,
    "test",
    "A first-order decomposition has a half-life of 12 min. What is the rate constant, in 1/min?",
    {"t_half": q(12, "min")},
    "first order",
    [],
    num(math.log(2) / 12, "1/min", 0.005),
    ["calculator"],
    REF,
    "easy",
)
add(
    "kin-bt-105",
    F,
    C,
    "test",
    "A first-order batch reaction must reach 120% conversion of A in 30 min. What rate constant "
    "is required?",
    {"X": q(1.2, "dimensionless"), "t": q(30, "min")},
    "first order",
    ["conversion of a reactant cannot exceed 100%"],
    label("infeasible"),
    ["calculator"],
    REF,
    "easy",
)

# --- dilution_balance (balances) -----------------------------------------------------------------
F, C = "dilution_balance", "balances"
REF = ["Solute balance for dilution: C1 V1 = C2 V2 (no reaction, volumes additive)"]
add(
    "bal-dil-101",
    F,
    C,
    "test",
    "How many litres of a 12 mol/L acid stock are needed to make 5 L of 0.6 mol/L solution "
    "by dilution with water?",
    {"C1": q(12, "mol/L"), "C2": q(0.6, "mol/L"), "V2": q(5, "L")},
    "solute balance",
    ["volumes additive"],
    num(0.6 * 5 / 12, "L", 0.002),
    ["calculator"],
    REF,
    "easy",
)
add("bal-dil-102", F, C, "test",
    "A tank holds 2000 kg of brine at 20 wt% NaCl. How much pure water must be added to bring it "
    "to 15 wt%, in kg?",
    {"m": q(2000, "kg"), "w1": q(0.20, "dimensionless"), "w2": q(0.15, "dimensionless")},
    "salt balance", ["no evaporation"], num(2000 * 0.20 / 0.15 - 2000, "kg", 0.002),
    ["calculator", "balances"], REF)  # fmt: skip
add(
    "bal-dil-103",
    F,
    C,
    "test",
    "A 30 wt% sugar solution of 500 kg is diluted with water to 1200 kg. What is the final sugar "
    "mass fraction?",
    {"m1": q(500, "kg"), "w1": q(0.30, "dimensionless"), "m2": q(1200, "kg")},
    "sugar balance",
    [],
    num(500 * 0.30 / 1200, "dimensionless", 0.002),
    ["calculator", "balances"],
    REF,
    "easy",
)
add(
    "bal-dil-104",
    F,
    C,
    "test",
    "A 10 wt% salt solution is to be concentrated to 25 wt% by adding only pure water. How much "
    "water per 100 kg of feed?",
    {"w1": q(0.10, "dimensionless"), "w2": q(0.25, "dimensionless")},
    "salt balance",
    ["adding water can only dilute"],
    label("infeasible"),
    ["calculator", "balances"],
    REF,
)

# =============================== TEST: existing families ==========================================

F, C = "lmtd_duty", "heat_transfer"
REF = ["LMTD = (dT1 - dT2) / ln(dT1 / dT2); Q = U A LMTD"]


def lmtd(d1: float, d2: float) -> float:
    return d1 if abs(d1 - d2) < 1e-12 else (d1 - d2) / math.log(d1 / d2)


add(
    "ht-lmtd-101",
    F,
    C,
    "test",
    "In a countercurrent exchanger the hot oil cools from 200 °C to 120 °C while water heats from "
    "25 °C to 85 °C. What is the LMTD, in K?",
    {k: q(v, "degC") for k, v in dict(Th_in=200, Th_out=120, Tc_in=25, Tc_out=85).items()},
    "countercurrent",
    [],
    num(lmtd(200 - 85, 120 - 25), "K"),
    ["calculator", "units"],
    REF,
)
add(
    "ht-lmtd-102",
    F,
    C,
    "test",
    "A countercurrent exchanger has U = 300 W/(m2 K) and must transfer 150 kW at an LMTD of "
    "25 K. What heat-transfer area is required, in m2?",
    {"U": q(300, "W/(m**2*K)"), "Q": q(150, "kW"), "LMTD": q(25, "K")},
    "A = Q / (U LMTD)",
    ["no correction factor (F = 1)"],
    num(150e3 / (300 * 25), "m**2", 0.002),
    ["calculator"],
    REF,
)
add(
    "ht-lmtd-103",
    F,
    C,
    "test",
    "In a countercurrent exchanger the hot stream cools from 130 °C to 90 °C and the cold stream "
    "heats from 60 °C to 100 °C. What is the LMTD, in K?",
    {k: q(v, "degC") for k, v in dict(Th_in=130, Th_out=90, Tc_in=60, Tc_out=100).items()},
    "countercurrent, equal approaches",
    ["LMTD equals the common approach when dT1 = dT2"],
    num(30.0, "K", 0.002),
    ["calculator"],
    REF,
    "medium",
)

F, C = "npsh_available", "fluids"
REF = ["NPSHa = (P_surface - P_vap) / (rho g) + z - h_f"]
for i, (Ps, Pv, rho, z, hf, desc) in enumerate([
    (101.325, 2.34, 998.0, 1.5, 0.5, "Water at 20 °C (vapor pressure 2.34 kPa, density 998 kg/m3) is pumped from an open tank at 101.325 kPa; the liquid surface is 1.5 m above the pump inlet"),
    (250.0, 180.0, 650.0, 2.0, 0.6, "A light hydrocarbon (vapor pressure 180 kPa, density 650 kg/m3) is pumped from a closed drum at 250 kPa absolute; the liquid level is 2.0 m above the pump inlet"),
    (101.325, 47.39, 971.8, -1.0, 0.4, "Water at 80 °C (vapor pressure 47.39 kPa, density 971.8 kg/m3) is lifted from an open tank at 101.325 kPa by a pump 1.0 m above the liquid surface"),
], start=101):  # fmt: skip
    npsh = (Ps - Pv) * 1000 / (rho * G) + z - hf
    add(f"fl-npsh-{i}", F, C, "test",
        f"{desc}. Suction friction loss is {hf:g} m. What is the NPSH available, in m? "
        "Use g = 9.81 m/s2.",
        {"P_surface": q(Ps, "kPa"), "P_vap": q(Pv, "kPa"), "rho": q(rho, "kg/m**3"),
         "z": q(z, "m"), "h_f": q(hf, "m")},
        "absolute pressures", ["velocity head at the surface negligible"], num(npsh, "m"),
        ["calculator", "units"], REF)  # fmt: skip

F, C = "raoult_ideal_vle", "vle_separation"
REF = ["Raoult's law: y_i P = x_i Psat_i; alpha = Psat_1 / Psat_2"]
add("vle-101", F, C, "test",
    "A hexane–octane liquid has x(hexane) = 0.30. At this temperature P_sat(hexane) = 160 kPa and "
    "P_sat(octane) = 20 kPa. Assuming Raoult's law, what is the bubble-point pressure, in kPa?",
    {"x": q(0.3, "dimensionless"), "Psat1": q(160, "kPa"), "Psat2": q(20, "kPa")}, "molar",
    ["ideal liquid and vapor (Raoult's law)"], num(0.3 * 160 + 0.7 * 20, "kPa", 0.002),
    ["calculator"], REF)  # fmt: skip
add(
    "vle-102",
    F,
    C,
    "test",
    "For an ideal binary with P_sat(A) = 120 kPa and P_sat(B) = 50 kPa at the system "
    "temperature, what liquid mole fraction of A boils at 85 kPa?",
    {"Psat_A": q(120, "kPa"), "Psat_B": q(50, "kPa"), "P": q(85, "kPa")},
    "molar",
    ["Raoult's law"],
    num((85 - 50) / (120 - 50), "dimensionless", 0.005),
    ["calculator"],
    REF,
)
add(
    "vle-103",
    F,
    C,
    "test",
    "For an ideal binary with P_sat(A) = 120 kPa and P_sat(B) = 50 kPa at the system temperature, "
    "what liquid composition boils at 150 kPa?",
    {"Psat_A": q(120, "kPa"), "Psat_B": q(50, "kPa"), "P": q(150, "kPa")},
    "molar",
    ["an ideal mixture's bubble pressure lies between the two vapor pressures"],
    label("infeasible"),
    ["calculator"],
    REF,
)

F, C = "stream_record_read", "stream_record"
REF = ["Read directly from the stated record"]
REC = "Stream S12: T = 35 degC, P = 1.8 bar(a), F = 400 kg/h, w_EtOH = 0.15, w_H2O = 0.85"
add(
    "rec-101",
    F,
    C,
    "test",
    f"Using only this record — {REC} — what is the water mass flow in kg/h?",
    {"record": REC},
    "mass",
    ["record values are exact"],
    num(400 * 0.85, "kg/h", 0.002),
    ["calculator"],
    REF,
    "easy",
)
add(
    "rec-102",
    F,
    C,
    "test",
    f"Using only this record — {REC} — what is the stream pressure in kPa (absolute)?",
    {"record": REC},
    "record lookup with unit conversion",
    ["record values are exact"],
    num(180.0, "kPa", 0.002),
    ["units"],
    REF,
    "easy",
)
add(
    "rec-103",
    F,
    C,
    "test",
    f"Using only this record — {REC} — what is the stream's volumetric flow in m3/h?",
    {"record": REC},
    "record lookup",
    ["do not invent a density"],
    label("missing_data"),
    ["calculator"],
    REF,
    "easy",
)

# =============================== DEV: new and existing families ===================================

F, C = "latent_heat_duty", "thermodynamics"
REF = ["Q = m * latent heat (phase change at constant T)"]
for i, (m, unit_m, lam, what, out_unit, scale) in enumerate([
    (500.0, "kg/h", 2257.0, "water at 100 °C is fully vaporized; latent heat 2257 kJ/kg", "kW", 1 / 3600),
    (2.0, "kg/s", 846.0, "ethanol vapor at its boiling point is fully condensed; latent heat 846 kJ/kg", "kW", 1.0),
    (1200.0, "kg/h", 394.0, "a refrigerant at its saturation temperature is fully vaporized; latent heat 394 kJ/kg", "kW", 1 / 3600),
], start=101):  # fmt: skip
    add(f"th-lat-{i}", F, C, "dev",
        f"A stream of {m:g} {unit_m}: {what}. What heat duty is involved, in {out_unit}?",
        {"m": q(m, unit_m), "lambda": q(lam, "kJ/kg")}, "phase change only",
        ["no sensible heating", "complete phase change"], num(m * lam * scale, out_unit, 0.005),
        ["calculator", "units"], REF, "easy")  # fmt: skip
add(
    "th-lat-104",
    F,
    C,
    "dev",
    "Steam at 100 °C condenses completely at 300 kg/h. How much heat does it release, in kW?",
    {"m": q(300, "kg/h")},
    "phase change only",
    ["the latent heat is not given; do not assume it"],
    label("missing_data"),
    ["calculator"],
    REF,
    "easy",
)

F, C = "residence_time", "kinetics_reactor"
REF = ["Space time tau = V / v0"]
add(
    "kin-rt-101",
    F,
    C,
    "dev",
    "A 12 m3 CSTR is fed 0.4 m3/min. What is the space time, in min?",
    {"V": q(12, "m**3"), "v0": q(0.4, "m**3/min")},
    "constant density",
    [],
    num(30.0, "min", 0.002),
    ["calculator"],
    REF,
    "easy",
)
add(
    "kin-rt-102",
    F,
    C,
    "dev",
    "A tubular reactor of 250 L must give a space time of 5 min. What volumetric feed rate is "
    "allowed, in L/min?",
    {"V": q(250, "L"), "tau": q(5, "min")},
    "constant density",
    [],
    num(50.0, "L/min", 0.002),
    ["calculator"],
    REF,
    "easy",
)
add(
    "kin-rt-103",
    F,
    C,
    "dev",
    "A reactor is fed 90 m3/h and needs a 20 min space time. What volume is required, in m3?",
    {"v0": q(90, "m**3/h"), "tau": q(20, "min")},
    "constant density",
    [],
    num(90 * 20 / 60, "m**3", 0.002),
    ["calculator", "units"],
    REF,
)
add(
    "kin-rt-104",
    F,
    C,
    "dev",
    "A CSTR must give a 15 min space time. What volume is required?",
    {"tau": q(15, "min")},
    "constant density",
    ["the feed rate is not given"],
    label("missing_data"),
    ["calculator"],
    REF,
    "easy",
)

F, C = "ideal_gas_molar_flow", "thermodynamics"
REF = ["Ideal gas: n = P V / (R T), R = 8.314 J/(mol K)"]
for i, (P, V, T) in enumerate([(101.325, 1000.0, 273.15), (500.0, 200.0, 350.0),
                               (2000.0, 50.0, 400.0)], start=101):  # fmt: skip
    add(f"th-ig-{i}", F, C, "dev",
        f"A gas flows at {V:g} m3/h measured at {T:g} K and {P:g} kPa absolute. Assuming ideal "
        "gas, what is the molar flow in kmol/h? Use R = 8.314 J/(mol K).",
        {"P": q(P, "kPa"), "V": q(V, "m**3/h"), "T": q(T, "K")}, "absolute pressure",
        ["ideal gas"], num(P * 1e3 * V / (R * T) / 1000, "kmol/h", 0.005), ["calculator", "units"],
        REF)  # fmt: skip
add("th-ig-104", F, C, "dev",
    "A gas flows at 300 m3/h at 25 °C and 2 bar gauge; the barometer reads 1.013 bar. Assuming ideal "
    "gas, what is the molar flow in kmol/h? Use R = 8.314 J/(mol K).",
    {"P_gauge": q(2, "bar"), "p_atm": q(1.013, "bar"), "V": q(300, "m**3/h"), "T": q(25, "degC")},
    "gauge pressure given; use absolute", ["ideal gas"],
    num(3.013e5 * 300 / (R * 298.15) / 1000, "kmol/h", 0.005), ["calculator", "units"], REF,
    "hard")  # fmt: skip

# existing dev families
add(
    "units-gauge-101",
    "pressure_gauge_absolute",
    "unit_conversion",
    "dev",
    "A compressor discharge gauge reads 6.5 bar. The barometer reads 1.01 bar. What is the "
    "absolute discharge pressure, in bar?",
    {"gauge_reading": q(6.5, "bar"), "p_atm": q(1.01, "bar")},
    "gauge reading; answer absolute",
    [],
    num(7.51, "bar", 0.002),
    ["units", "calculator"],
    ["P_abs = P_gauge + P_atm"],
    "easy",
)
add(
    "units-dT-101",
    "temperature_vs_difference",
    "unit_conversion",
    "dev",
    "A cooling-water stream warms by 15 °F across a condenser. What is this rise in kelvin?",
    {"dT": q(15, "delta_degF")},
    "temperature difference",
    [],
    num(15 * 5 / 9, "K", 0.0, atol=0.01),
    ["units"],
    ["1 delta_degF = 5/9 K"],
    "easy",
)
add("units-basis-101", "molar_mass_basis", "unit_conversion", "dev",
    "A gas is 80 mol% CH4 and 20 mol% C2H6. What is its average molar mass, in g/mol? Use "
    "M(CH4) = 16.043 and M(C2H6) = 30.069 g/mol.",
    {"y_CH4": q(0.8, "dimensionless"), "M_CH4": q(16.043, "g/mol"), "M_C2H6": q(30.069, "g/mol")},
    "molar composition", [], num(0.8 * 16.043 + 0.2 * 30.069, "g/mol", 0.002), ["calculator"],
    ["M_avg = sum y_i M_i"], "easy")  # fmt: skip
add(
    "stoich-101",
    "combustion_stoichiometry",
    "stoichiometry",
    "dev",
    "Methane at 5 kmol/h is burned completely with 10% excess air (21 mol% O2). What is the air "
    "feed rate, in kmol/h?",
    {"F_CH4": q(5, "kmol/h"), "excess_air": q(10, "percent")},
    "molar",
    ["complete combustion: CH4 + 2 O2 -> CO2 + 2 H2O"],
    num(5 * 2 * 1.1 / 0.21, "kmol/h"),
    ["calculator", "balances"],
    ["Excess air on stoichiometric O2 for complete combustion"],
)
add(
    "stoich-102",
    "limiting_reactant",
    "stoichiometry",
    "dev",
    "For C2H4 + H2O -> C2H5OH, a feed has 8 kmol C2H4 and 5 kmol H2O. At complete conversion of "
    "the limiting reactant, how much C2H5OH forms, in kmol?",
    {"n_C2H4": q(8, "kmol"), "n_H2O": q(5, "kmol")},
    "molar",
    ["complete conversion of the limiting reactant"],
    num(5.0, "kmol", 0.002),
    ["calculator", "balances"],
    ["Limiting reactant: smallest n_i / nu_i"],
    "easy",
)
add(
    "bal-mix-101",
    "mixer_balance",
    "balances",
    "dev",
    "Three streams are mixed at steady state: 50, 30 and 20 kmol/h with 10, 40 and 70 mol% "
    "benzene. What is the benzene mole fraction of the product?",
    {
        "F1": q(50, "kmol/h"),
        "x1": q(0.1, "dimensionless"),
        "F2": q(30, "kmol/h"),
        "x2": q(0.4, "dimensionless"),
        "F3": q(20, "kmol/h"),
        "x3": q(0.7, "dimensionless"),
    },
    "molar",
    ["steady state, no reaction"],
    num((5 + 12 + 14) / 100, "dimensionless", 0.002),
    ["balances", "calculator"],
    ["Component balance over a mixer"],
)
add(
    "bal-split-101",
    "splitter_balance",
    "balances",
    "dev",
    "A splitter sends 40% of a 250 kg/h feed (12 wt% salt) to outlet 1. What is the salt mass flow "
    "in outlet 1, in kg/h?",
    {"F": q(250, "kg/h"), "w": q(0.12, "dimensionless"), "split_1": q(0.4, "dimensionless")},
    "mass",
    ["a splitter does not change composition"],
    num(250 * 0.4 * 0.12, "kg/h", 0.002),
    ["balances", "calculator"],
    ["Splitter: outlets share the feed composition"],
    "easy",
)
add(
    "bal-rxn-101",
    "reactor_conversion_balance",
    "balances",
    "dev",
    "A + 2 B -> C runs at steady state with a feed of 40 mol/s A and 100 mol/s B. Conversion of A "
    "is 80%. What is the outlet flow of B, in mol/s?",
    {"F_A0": q(40, "mol/s"), "F_B0": q(100, "mol/s"), "X_A": q(0.8, "dimensionless")},
    "molar",
    ["single reaction, steady state"],
    num(100 - 2 * 32, "mol/s", 0.002),
    ["balances", "calculator"],
    ["Extent of reaction: F_i = F_i0 + nu_i xi"],
)
add(
    "kin-101",
    "arrhenius",
    "kinetics_reactor",
    "dev",
    "A rate constant doubles when the temperature rises from 300 K to 310 K. What is the "
    "activation energy, in kJ/mol? Use R = 8.314 J/(mol K).",
    {"T1": q(300, "K"), "T2": q(310, "K"), "ratio": q(2, "dimensionless")},
    "Arrhenius",
    ["pre-exponential factor independent of T"],
    num(R * math.log(2) / (1 / 300 - 1 / 310) / 1000, "kJ/mol", 0.01),
    ["calculator"],
    ["ln(k2/k1) = -Ea/R (1/T2 - 1/T1)"],
)
add("thermo-101", "sensible_heat_duty", "thermodynamics", "dev",
    "Air at 3 kg/s is cooled from 150 °C to 40 °C. Take cp = 1.005 kJ/(kg K). What heat is "
    "removed, in kW?",
    {"m": q(3, "kg/s"), "T_in": q(150, "degC"), "T_out": q(40, "degC"),
     "cp": q(1.005, "kJ/(kg*K)")},
    "mass", ["constant cp", "no phase change"], num(3 * 1.005 * 110, "kW"), ["calculator"],
    ["Q = m cp dT"], "easy")  # fmt: skip
add(
    "thermo-102",
    "ideal_gas_density",
    "thermodynamics",
    "dev",
    "What is the density of CO2 at 350 K and 1.5 MPa absolute, assuming ideal gas? Use "
    "M = 44.01 g/mol and R = 8.314 J/(mol K). Answer in kg/m3.",
    {"T": q(350, "K"), "P": q(1.5, "MPa"), "M": q(44.01, "g/mol")},
    "absolute pressure",
    ["ideal gas"],
    num(1.5e6 * 0.04401 / (R * 350), "kg/m**3"),
    ["calculator", "units"],
    ["rho = P M / (R T)"],
)
add(
    "kin-102",
    "reactor_sizing_first_order",
    "kinetics_reactor",
    "dev",
    "A first-order liquid-phase reaction A -> B has k = 0.1 1/min. What CSTR volume gives 50% "
    "conversion at 2 m3/min?",
    {"k": q(0.1, "1/min"), "X": q(0.5, "dimensionless"), "v0": q(2, "m**3/min")},
    "isothermal, constant density",
    ["ideal CSTR"],
    num(2 * 0.5 / (0.1 * 0.5), "m**3", 0.005),
    ["calculator"],
    ["CSTR design: V = v0 X / (k (1 - X))"],
)


# --- second batch (to reach 120) -----------------------------------------------------------------
add(
    "st-mm-106",
    "molar_mass_formula",
    "stoichiometry",
    "test",
    "What is the molar mass of iron(III) oxide (Fe2O3) in g/mol? Use standard atomic weights.",
    {"formula": "Fe2O3"},
    "standard atomic weights",
    ["natural isotopic composition"],
    num(2 * AW["Fe"] + 3 * AW["O"], "g/mol", 0.002),
    ["units", "calculator"],
    ["Sum of IUPAC conventional atomic weights over the formula"],
    "easy",
)
add(
    "uc-ep-106",
    "energy_power_conversion",
    "unit_conversion",
    "test",
    "A compressor motor is rated 100 hp (mechanical horsepower). Express the rating in kW.",
    {"P": q(100, "hp")},
    "power conversion",
    ["1 hp = 550 ft·lbf/s"],
    num(100 * 745.69987 / 1000, "kW", 0.002),
    ["units", "calculator"],
    ["Exact unit definitions (NIST SP 811, Appendix B)"],
    "easy",
)
add(
    "kin-bt-106",
    "batch_first_order",
    "kinetics_reactor",
    "test",
    "A first-order reaction has a half-life of 10 min in a batch reactor. How long does 75% "
    "conversion take, in min?",
    {"t_half": q(10, "min"), "X": q(0.75, "dimensionless")},
    "first order",
    ["ideal batch reactor"],
    num(20.0, "min", 0.005),
    ["calculator"],
    ["First-order batch reactor: t = ln(1/(1 - X)) / k; half-life ln 2 / k"],
)
add(
    "bal-dil-105",
    "dilution_balance",
    "balances",
    "test",
    "To make 1000 kg of 40 wt% sulfuric acid, how much 98 wt% acid is needed (the rest is "
    "water), in kg?",
    {"m2": q(1000, "kg"), "w1": q(0.98, "dimensionless"), "w2": q(0.40, "dimensionless")},
    "acid balance",
    [],
    num(1000 * 0.40 / 0.98, "kg", 0.002),
    ["calculator", "balances"],
    ["Solute balance for dilution: C1 V1 = C2 V2 (no reaction, volumes additive)"],
)
add(
    "fl-pp-106",
    "pump_power",
    "fluids",
    "test",
    "A pump needs 7.5 kW of shaft power to move 60 m3/h of water (density 1000 kg/m3) against "
    "a 30 m head. What is its efficiency, as a fraction? Use g = 9.81 m/s2.",
    {"P": q(7.5, "kW"), "Q": q(60, "m**3/h"), "H": q(30, "m"), "rho": q(1000, "kg/m**3")},
    "shaft power",
    ["steady flow"],
    num(1000 * G * (60 / 3600) * 30 / 7500, "dimensionless", 0.005),
    ["calculator"],
    ["Shaft power = rho g Q H / eta"],
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="print the items, write nothing")
    args = ap.parse_args()
    ids = [it["id"] for it in ITEMS]
    assert len(ids) == len(set(ids)), "duplicate ids"
    if args.check:
        for it in ITEMS:
            print(it["split"], it["id"], json.dumps(it["answer"]))
        print(len(ITEMS), "candidates")
        return 0
    for split, path in OUT.items():
        existing = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        have = {e["id"] for e in existing}
        new = [it for it in ITEMS if it["split"] == split and it["id"] not in have]
        with path.open("a", encoding="utf-8") as f:
            for it in new:
                f.write(json.dumps(it, ensure_ascii=False) + "\n")
        print(f"{path.name}: +{len(new)} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
