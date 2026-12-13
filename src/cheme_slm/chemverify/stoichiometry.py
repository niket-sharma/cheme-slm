"""Formulas, molar masses, element balances and single-reaction stoichiometry.

Atomic weights are IUPAC conventional/abridged standard values (g/mol). Formulas support
nested parentheses (``Al2(SO4)3``); charges, hydrates (``·5H2O``) and isotopes are out of scope.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from cheme_slm.chemverify.errors import ChemVerifyError

ATOMIC_WEIGHTS = {
    "H": 1.008, "He": 4.0026, "Li": 6.94, "Be": 9.0122, "B": 10.81, "C": 12.011, "N": 14.007,
    "O": 15.999, "F": 18.998, "Ne": 20.180, "Na": 22.990, "Mg": 24.305, "Al": 26.982,
    "Si": 28.085, "P": 30.974, "S": 32.06, "Cl": 35.45, "Ar": 39.948, "K": 39.098,
    "Ca": 40.078, "Ti": 47.867, "Cr": 51.996, "Mn": 54.938, "Fe": 55.845, "Co": 58.933,
    "Ni": 58.693, "Cu": 63.546, "Zn": 65.38, "Br": 79.904, "Ag": 107.87, "Sn": 118.71,
    "I": 126.90, "Pt": 195.08, "Pb": 207.2,
}  # fmt: skip

_TOKEN = re.compile(r"([A-Z][a-z]?|\(|\)|\d+)")


def parse_formula(formula: str) -> dict[str, int]:
    """Element counts for a formula, e.g. ``Ca(OH)2`` → ``{"Ca": 1, "O": 2, "H": 2}``."""
    if not formula or "".join(_TOKEN.findall(formula)) != formula:
        raise ChemVerifyError("bad_formula", f"cannot parse formula {formula!r}")
    stack: list[Counter] = [Counter()]
    tokens = _TOKEN.findall(formula)
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        mult = int(tokens[i + 1]) if i + 1 < len(tokens) and tokens[i + 1].isdigit() else None
        if tok == "(":
            stack.append(Counter())
            i += 1
            continue
        if tok == ")":
            if len(stack) == 1:
                raise ChemVerifyError("bad_formula", f"unbalanced ')' in {formula!r}")
            group = stack.pop()
            for el, n in group.items():
                stack[-1][el] += n * (mult or 1)
        elif tok.isdigit():
            raise ChemVerifyError("bad_formula", f"misplaced count in {formula!r}")
        else:
            if tok not in ATOMIC_WEIGHTS:
                raise ChemVerifyError("bad_formula", f"unknown element {tok!r} in {formula!r}")
            stack[-1][tok] += mult or 1
        i += 2 if mult is not None else 1
    if len(stack) != 1:
        raise ChemVerifyError("bad_formula", f"unbalanced '(' in {formula!r}")
    return dict(stack[0])


def molar_mass(formula: str) -> float:
    """Molar mass in g/mol (numerically equal to kg/kmol)."""
    return sum(ATOMIC_WEIGHTS[el] * n for el, n in parse_formula(formula).items())


class _MolarMasses(Mapping):
    """``molar_masses["CO2"]`` → 44.009; lets `units` take formulas without importing this."""

    def __getitem__(self, formula: str) -> float:
        return molar_mass(formula)

    def __iter__(self):
        return iter(())

    def __len__(self) -> int:
        return 0


molar_masses = _MolarMasses()


@dataclass(frozen=True)
class Reaction:
    """Stoichiometric coefficients (positive numbers) for reactants and products."""

    reactants: dict[str, float]
    products: dict[str, float]

    def nu(self) -> dict[str, float]:
        """Signed coefficients: negative for reactants, positive for products."""
        out: dict[str, float] = {}
        for s, c in self.reactants.items():
            out[s] = out.get(s, 0.0) - c
        for s, c in self.products.items():
            out[s] = out.get(s, 0.0) + c
        return out


_TERM = re.compile(r"^\s*(\d+(?:\.\d+)?)?\s*([A-Za-z0-9()]+)\s*$")


def _side(text: str, where: str) -> dict[str, float]:
    terms = [t for t in text.split(" + ")] if text.strip() else []
    if not terms:
        raise ChemVerifyError("bad_reaction", f"empty {where} side")
    out: dict[str, float] = {}
    for t in terms:
        m = _TERM.match(t)
        if not m:
            raise ChemVerifyError("bad_reaction", f"cannot parse term {t!r}")
        coef = float(m.group(1)) if m.group(1) else 1.0
        parse_formula(m.group(2))
        out[m.group(2)] = out.get(m.group(2), 0.0) + coef
    return out


def parse_reaction(text: str) -> Reaction:
    """Parse ``"CH4 + 2 O2 -> CO2 + 2 H2O"`` (also ``=>`` or ``=``)."""
    parts = re.split(r"\s*(?:->|=>|=)\s*", text)
    if len(parts) != 2:
        raise ChemVerifyError("bad_reaction", f"expected one arrow in {text!r}")
    return Reaction(reactants=_side(parts[0], "reactant"), products=_side(parts[1], "product"))


def element_residuals(rxn: Reaction) -> dict[str, float]:
    """Per element: atoms in products minus atoms in reactants (all zero when balanced)."""
    res: Counter = Counter()
    for species, nu in rxn.nu().items():
        for el, n in parse_formula(species).items():
            res[el] += nu * n
    return {el: (int(v) if float(v).is_integer() else v) for el, v in res.items()}


def is_balanced(rxn: Reaction, atol: float = 1e-12) -> bool:
    return all(abs(v) <= atol for v in element_residuals(rxn).values())


def limiting_reactant(rxn: Reaction, feed: Mapping[str, float]) -> tuple[str, float]:
    """The reactant that runs out first and the maximum extent (same amount unit as feed)."""
    best: tuple[str, float] | None = None
    for s, c in rxn.reactants.items():
        extent = feed.get(s, 0.0) / c
        if best is None or extent < best[1]:
            best = (s, extent)
    assert best is not None
    return best


def apply_extent(
    rxn: Reaction, feed: Mapping[str, float], extent: float, atol: float = 1e-12
) -> dict[str, float]:
    """Outlet amounts ``n_i = n_i0 + nu_i * extent``; any negative amount is infeasible."""
    out = dict(feed)
    for s, nu in rxn.nu().items():
        out[s] = out.get(s, 0.0) + nu * extent
    for s, n in out.items():
        if n < -atol * max(1.0, abs(feed.get(s, 0.0))):
            raise ChemVerifyError("infeasible", f"{s} would be {n:g} at extent {extent:g}")
        if n < 0:
            out[s] = 0.0
    return out
