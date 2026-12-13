"""Hand-worked fixtures for `chemverify` (F1-02). Expected values are worked by hand in the
comments, independently of the code under test."""

import ast
from pathlib import Path

import pytest

from cheme_slm.chemverify import balances, stoichiometry, units
from cheme_slm.chemverify.errors import ChemVerifyError

PKG = Path(__file__).resolve().parents[1] / "src" / "cheme_slm" / "chemverify"


def test_no_imports_from_rest_of_package():
    for py in PKG.glob("*.py"):
        tree = ast.parse(py.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                assert not node.module.startswith("cheme_slm") or node.module.startswith(
                    "cheme_slm.chemverify"
                ), f"{py.name} imports {node.module}"


def _code(exc_info) -> str:
    return exc_info.value.code


# --- units: gauge vs absolute --------------------------------------------------------------------


def test_gauge_to_absolute():
    # 250 kPa(g) + 101.325 kPa = 351.325 kPa(a)
    assert units.gauge_to_absolute(250, "kPa", p_atm=(101.325, "kPa")) == pytest.approx(351.325)
    # 30 psig + 14.696 psi = 44.696 psia
    assert units.gauge_to_absolute(30, "psi", p_atm=(14.696, "psi")) == pytest.approx(44.696)
    # mixed units: 30 psig with atm in kPa → 30*6.894757 + 101.325 = 308.168 kPa → in psi 44.696
    assert units.gauge_to_absolute(30, "psi", p_atm=(101.325, "kPa")) == pytest.approx(
        44.696, rel=1e-4
    )


def test_absolute_to_gauge_and_vacuum():
    # 2.50 bar(a) with a 0.98 bar barometer reads 1.52 bar(g)
    assert units.absolute_to_gauge(2.50, "bar", p_atm=(0.98, "bar")) == pytest.approx(1.52)
    # 71.325 kPa(a) is 30 kPa of vacuum: gauge = -30
    assert units.absolute_to_gauge(71.325, "kPa", p_atm=(101.325, "kPa")) == pytest.approx(-30)


def test_negative_absolute_pressure_is_infeasible():
    with pytest.raises(ChemVerifyError) as e:
        units.gauge_to_absolute(-120, "kPa", p_atm=(101.325, "kPa"))
    assert _code(e) == "infeasible"


def test_pressure_requires_pressure_units():
    with pytest.raises(ChemVerifyError) as e:
        units.gauge_to_absolute(1, "kg", p_atm=(1, "bar"))
    assert _code(e) == "dimension_mismatch"


# --- units: temperature vs temperature difference -------------------------------------------------


def test_absolute_temperature_conversion():
    assert units.convert(25, "degC", "K") == pytest.approx(298.15)
    assert units.convert(300, "K", "degF") == pytest.approx(80.33)  # (300-273.15)*1.8+32


def test_temperature_difference():
    # 85 °C - 20 °C = 65 K, not 338.15 K
    assert units.temperature_difference((85, "degC"), (20, "degC"), "K") == pytest.approx(65)
    # mixed scales: 85 °C - 293.15 K = 65 K
    assert units.temperature_difference((85, "degC"), (293.15, "K"), "K") == pytest.approx(65)
    # 18 °F of difference = 10 K
    assert units.convert_difference(18, "degF", "K") == pytest.approx(10)
    assert units.convert_difference(10, "K", "degC") == pytest.approx(10)


def test_converting_a_difference_with_absolute_rule_is_detectable():
    # The classic error: treating a 65 °C rise as an absolute temperature.
    assert units.convert(65, "degC", "K") == pytest.approx(338.15)
    assert units.convert_difference(65, "degC", "K") == pytest.approx(65)


def test_unknown_unit_is_structured_error():
    with pytest.raises(ChemVerifyError) as e:
        units.convert(1, "zorks", "K")
    assert _code(e) == "bad_unit"


# --- units: molar vs mass basis, composition normalization ---------------------------------


def test_mole_to_mass_fractions():
    # 30 mol% CO2 / 70 mol% N2. M(CO2)=12.011+2*15.999=44.009, M(N2)=2*14.007=28.014
    # mass: 0.3*44.009=13.2027, 0.7*28.014=19.6098, total 32.8125 → w(CO2)=0.40237
    w = units.mole_to_mass_fractions({"CO2": 0.3, "N2": 0.7}, stoichiometry.molar_masses)
    assert w["CO2"] == pytest.approx(0.40237, abs=1e-5)
    assert sum(w.values()) == pytest.approx(1.0)


def test_mass_to_mole_fractions():
    # 20 wt% NaOH. M(NaOH)=22.990+15.999+1.008=39.997, M(H2O)=2*1.008+15.999=18.015
    # n: 20/39.997=0.50004, 80/18.015=4.44074 → x(NaOH)=0.50004/4.94078=0.10121
    x = units.mass_to_mole_fractions({"NaOH": 0.2, "H2O": 0.8}, stoichiometry.molar_masses)
    assert x["NaOH"] == pytest.approx(0.10121, abs=1e-5)


def test_round_trip_basis():
    x = {"CH4": 0.85, "C2H6": 0.10, "CO2": 0.05}
    back = units.mass_to_mole_fractions(
        units.mole_to_mass_fractions(x, stoichiometry.molar_masses), stoichiometry.molar_masses
    )
    for k in x:
        assert back[k] == pytest.approx(x[k], rel=1e-12)


def test_normalize_composition():
    assert units.normalize_composition({"a": 0.5, "b": 0.3, "c": 0.2}, tol=1e-6) == pytest.approx(
        {"a": 0.5, "b": 0.3, "c": 0.2}
    )
    n = units.normalize_composition({"a": 0.333, "b": 0.333, "c": 0.333}, tol=0.01)
    assert n["a"] == pytest.approx(1 / 3)
    with pytest.raises(ChemVerifyError) as e:
        units.normalize_composition({"a": 0.6, "b": 0.5}, tol=0.01)  # sums to 1.1
    assert _code(e) == "inconsistent"
    with pytest.raises(ChemVerifyError) as e:
        units.normalize_composition({"a": 1.2, "b": -0.2}, tol=0.01)
    assert _code(e) == "inconsistent"


# --- stoichiometry -------------------------------------------------------------------------------


def test_parse_formula():
    assert stoichiometry.parse_formula("C3H8") == {"C": 3, "H": 8}
    assert stoichiometry.parse_formula("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}
    assert stoichiometry.parse_formula("Al2(SO4)3") == {"Al": 2, "S": 3, "O": 12}
    assert stoichiometry.parse_formula("CH3COOH") == {"C": 2, "H": 4, "O": 2}
    for bad in ("", "c3h8", "Xx2", "C3(H8", "H2)"):
        with pytest.raises(ChemVerifyError):
            stoichiometry.parse_formula(bad)


def test_molar_mass():
    # C3H8: 3*12.011 + 8*1.008 = 44.097 ; Ca(OH)2: 40.078 + 2*15.999 + 2*1.008 = 74.092
    assert stoichiometry.molar_mass("C3H8") == pytest.approx(44.097)
    assert stoichiometry.molar_mass("Ca(OH)2") == pytest.approx(74.092)
    assert stoichiometry.molar_mass("H2O") == pytest.approx(18.015)


def test_element_balance():
    ok = stoichiometry.parse_reaction("CH4 + 2 O2 -> CO2 + 2 H2O")
    assert stoichiometry.is_balanced(ok)
    bad = stoichiometry.parse_reaction("CH4 + O2 -> CO2 + H2O")
    # residual = products - reactants: C 1-1=0, H 2-4=-2, O (2+1)-2=+1
    assert stoichiometry.element_residuals(bad) == {"C": 0, "H": -2, "O": 1}
    assert not stoichiometry.is_balanced(bad)


def test_parse_reaction_rejects_garbage():
    for bad in ("CH4 + O2", "-> CO2", "CH4 + 2 O2 -> ", "2.5.1 H2 -> H2"):
        with pytest.raises(ChemVerifyError):
            stoichiometry.parse_reaction(bad)


def test_limiting_reactant_and_extent():
    rxn = stoichiometry.parse_reaction("N2 + 3 H2 -> 2 NH3")
    # 0.9995 kmol N2 needs 2.9985 kmol H2; 3.96825 available → N2 limits, extent 0.9995
    feed = {"N2": 28 / 28.014, "H2": 8 / 2.016}
    lim, extent = stoichiometry.limiting_reactant(rxn, feed)
    assert lim == "N2"
    assert extent == pytest.approx(0.99950, abs=1e-5)
    out = stoichiometry.apply_extent(rxn, feed, extent)
    assert out["N2"] == pytest.approx(0.0, abs=1e-12)
    assert out["NH3"] == pytest.approx(1.99900, abs=1e-5)  # → 34.04 kg at 17.031
    assert out["H2"] == pytest.approx(3.96825 - 2.99850, abs=1e-4)


def test_extent_beyond_limit_is_infeasible():
    rxn = stoichiometry.parse_reaction("2 H2 + O2 -> 2 H2O")
    with pytest.raises(ChemVerifyError) as e:
        stoichiometry.apply_extent(rxn, {"H2": 6, "O2": 2}, 2.5)  # O2 would go negative
    assert _code(e) == "infeasible"


def test_missing_reactant_in_feed():
    rxn = stoichiometry.parse_reaction("2 H2 + O2 -> 2 H2O")
    lim, extent = stoichiometry.limiting_reactant(rxn, {"H2": 6})
    assert lim == "O2" and extent == 0.0


# --- balances ------------------------------------------------------------------------------------


def S(basis, unit, **flows):
    return balances.Stream(flows=flows, basis=basis, unit=unit)


def test_mixer_mass_basis():
    # 100 kg/h at 10 wt% EtOH + 300 kg/h at 50 wt% → 400 kg/h, EtOH 160 → w = 0.40
    a = S("mass", "kg/h", EtOH=10, H2O=90)
    b = S("mass", "kg/h", EtOH=150, H2O=150)
    out = balances.mix([a, b])
    assert out.total == pytest.approx(400)
    assert out.fractions()["EtOH"] == pytest.approx(0.40)


def test_mixer_converts_units_on_same_basis():
    a = S("molar", "kmol/h", A=3.6)
    b = S("molar", "mol/s", A=1.0)  # = 3.6 kmol/h
    out = balances.mix([a, b], unit="kmol/h")
    assert out.flows["A"] == pytest.approx(7.2)


def test_mixer_rejects_basis_mismatch_and_missing_basis():
    with pytest.raises(ChemVerifyError) as e:
        balances.mix([S("mass", "kg/h", A=1), S("molar", "kmol/h", A=1)])
    assert _code(e) == "basis_mismatch"
    with pytest.raises(ChemVerifyError) as e:
        balances.Stream(flows={"A": 1.0}, basis=None, unit="kg/h")
    assert _code(e) == "missing_basis"
    with pytest.raises(ChemVerifyError) as e:
        balances.Stream(flows={"A": 1.0}, basis="mass", unit="kmol/h")  # unit contradicts basis
    assert _code(e) == "dimension_mismatch"
    with pytest.raises(ChemVerifyError) as e:
        balances.Stream(flows={"A": -1.0}, basis="mass", unit="kg/h")
    assert _code(e) == "infeasible"


def test_check_mixer_residuals():
    a = S("mass", "kg/h", EtOH=10, H2O=90)
    b = S("mass", "kg/h", EtOH=150, H2O=150)
    good = S("mass", "kg/h", EtOH=160, H2O=240)
    assert balances.check_mixer([a, b], good).max_relative <= 1e-12
    bad = S("mass", "kg/h", EtOH=150, H2O=240)
    rep = balances.check_mixer([a, b], bad)
    # EtOH: in 160, out 150 → residual 10, relative 10/160
    assert rep.residuals["EtOH"] == pytest.approx(10)
    assert rep.max_relative == pytest.approx(10 / 160)
    assert not rep.ok(rtol=1e-9)


def test_zero_component_flow():
    # Neither inlet has benzene → mixed benzene flow is exactly 0 (and zero residual is ok)
    a = S("mass", "kg/h", toluene=100, xylene=100)
    b = S("mass", "kg/h", toluene=100)
    out = balances.mix([a, b])
    assert out.flows.get("benzene", 0.0) == 0.0
    assert balances.check_mixer([a, b], out).ok(rtol=1e-9)


def test_splitter():
    # 200 kmol/h at 30% A split 0.4/0.6 → 80 (A 24) and 120 (A 36)
    feed = S("molar", "kmol/h", A=60, B=140)
    o1, o2 = balances.split(feed, [0.4, 0.6])
    assert o1.total == pytest.approx(80) and o1.flows["A"] == pytest.approx(24)
    assert o2.flows["A"] == pytest.approx(36)
    assert balances.check_splitter(feed, [o1, o2]).ok(rtol=1e-9)


def test_splitter_fractions_must_sum_to_one():
    feed = S("molar", "kmol/h", A=60, B=140)
    with pytest.raises(ChemVerifyError) as e:
        balances.split(feed, [0.4, 0.7])
    assert _code(e) == "inconsistent"


def test_splitter_cannot_change_composition():
    # Feed 30% A; an outlet at 45% A is infeasible for a simple splitter even if totals balance.
    feed = S("molar", "kmol/h", A=30, B=70)
    o1 = S("molar", "kmol/h", A=18, B=22)  # 40 kmol/h at 45% A
    o2 = S("molar", "kmol/h", A=12, B=48)  # 60 kmol/h at 20% A
    rep = balances.check_splitter(feed, [o1, o2])
    assert rep.max_relative <= 1e-12  # component totals balance...
    assert not rep.composition_ok  # ...but the composition changed
    assert not rep.ok(rtol=1e-9)


def test_single_reaction_reactor():
    # 2A -> B, feed A 100, I 10 kmol/h, X_A = 0.6 → extent 30 → A 40, B 30, I 10, total 80
    rxn = stoichiometry.Reaction(reactants={"A": 2}, products={"B": 1})
    feed = S("molar", "kmol/h", A=100, I=10)
    out = balances.react(feed, rxn, conversion=0.6, key="A")
    assert out.flows == pytest.approx({"A": 40, "B": 30, "I": 10})
    assert out.total == pytest.approx(80)
    assert balances.check_reactor(feed, out, rxn).ok(rtol=1e-9)


def test_reactor_conserves_mass_and_elements():
    rxn = stoichiometry.parse_reaction("N2 + 3 H2 -> 2 NH3")
    feed = S("molar", "kmol/h", N2=10, H2=40)
    out = balances.react(feed, rxn, conversion=0.25, key="N2")
    m_in = sum(f * stoichiometry.molar_mass(s) for s, f in feed.flows.items())
    m_out = sum(f * stoichiometry.molar_mass(s) for s, f in out.flows.items())
    assert abs(m_in - m_out) / m_in <= 1e-9
    rep = balances.check_reactor(feed, out, rxn)
    assert rep.ok(rtol=1e-9)
    assert rep.extent == pytest.approx(2.5)


def test_reactor_check_detects_inconsistent_outlet():
    rxn = stoichiometry.parse_reaction("N2 + 3 H2 -> 2 NH3")
    feed = S("molar", "kmol/h", N2=10, H2=40)
    out = S("molar", "kmol/h", N2=7.5, H2=32.5, NH3=6.0)  # NH3 should be 5.0
    assert not balances.check_reactor(feed, out, rxn).ok(rtol=1e-9)


def test_reactor_requires_molar_basis_and_valid_conversion():
    rxn = stoichiometry.parse_reaction("N2 + 3 H2 -> 2 NH3")
    with pytest.raises(ChemVerifyError) as e:
        balances.react(S("mass", "kg/h", N2=10, H2=40), rxn, conversion=0.5, key="N2")
    assert _code(e) == "basis_mismatch"
    with pytest.raises(ChemVerifyError) as e:
        balances.react(S("molar", "kmol/h", N2=10, H2=40), rxn, conversion=1.2, key="N2")
    assert _code(e) == "infeasible"
    with pytest.raises(ChemVerifyError) as e:
        balances.react(S("molar", "kmol/h", N2=10, H2=1), rxn, conversion=0.9, key="N2")
    assert _code(e) == "infeasible"  # H2 would go negative


def test_error_is_structured():
    with pytest.raises(ChemVerifyError) as e:
        balances.Stream(flows={"A": 1.0}, basis=None, unit="kg/h")
    d = e.value.to_dict()
    assert d["code"] == "missing_basis" and "message" in d
