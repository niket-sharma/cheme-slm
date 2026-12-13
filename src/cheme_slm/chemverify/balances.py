"""Steady-state mixer, splitter and single-reaction reactor balances.

A `Stream` carries per-component flows on an explicit basis (``mass`` or ``molar``) in one unit.
Missing or contradictory basis is a structured error rather than a guess. Each ``check_*``
returns a `BalanceReport` whose residuals are ``in - out`` per component. Relative residuals
divide by ``max(|in|, |out|)`` for that component, and a component absent from both sides
counts as zero.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from cheme_slm.chemverify.errors import ChemVerifyError
from cheme_slm.chemverify.stoichiometry import Reaction, apply_extent
from cheme_slm.chemverify.units import convert, dimensionality

BASES = ("mass", "molar")
_BASIS_DIM = {"mass": "[mass]", "molar": "[substance]"}


@dataclass(frozen=True)
class Stream:
    flows: Mapping[str, float]
    basis: str | None
    unit: str

    def __post_init__(self) -> None:
        if self.basis is None:
            raise ChemVerifyError("missing_basis", "stream basis must be 'mass' or 'molar'")
        if self.basis not in BASES:
            raise ChemVerifyError("missing_basis", f"unknown basis {self.basis!r}")
        dim = dict(dimensionality(self.unit))
        want = _BASIS_DIM[self.basis]
        if dim.get(want) != 1 or set(dim) - {want, "[time]"} or dim.get("[time]", -1) != -1:
            raise ChemVerifyError(
                "dimension_mismatch",
                f"unit {self.unit!r} is not a {self.basis} amount or flow",
            )
        for s, f in self.flows.items():
            if f < 0:
                raise ChemVerifyError("infeasible", f"negative flow for {s}: {f:g}")
        object.__setattr__(self, "flows", dict(self.flows))

    @property
    def total(self) -> float:
        return sum(self.flows.values())

    def fractions(self) -> dict[str, float]:
        t = self.total
        if t <= 0:
            raise ChemVerifyError("inconsistent", "stream has zero total flow")
        return {s: f / t for s, f in self.flows.items()}

    def to(self, unit: str) -> Stream:
        return Stream({s: convert(f, self.unit, unit) for s, f in self.flows.items()},
                      self.basis, unit)  # fmt: skip


@dataclass(frozen=True)
class BalanceReport:
    residuals: dict[str, float]
    relative: dict[str, float]
    composition_ok: bool = True
    extent: float | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def max_relative(self) -> float:
        return max(self.relative.values(), default=0.0)

    def ok(self, rtol: float) -> bool:
        return self.composition_ok and self.max_relative <= rtol


def _same_basis(streams: Sequence[Stream]) -> str:
    bases = {s.basis for s in streams}
    if len(bases) != 1:
        raise ChemVerifyError("basis_mismatch", f"streams mix bases {sorted(bases)}")
    return bases.pop()  # type: ignore[return-value]


def _sum(streams: Sequence[Stream], unit: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for s in streams:
        for c, f in s.to(unit).flows.items():
            out[c] = out.get(c, 0.0) + f
    return out


def _report(inp: Mapping[str, float], out: Mapping[str, float], **kw) -> BalanceReport:
    res, rel = {}, {}
    for c in sorted(set(inp) | set(out)):
        a, b = inp.get(c, 0.0), out.get(c, 0.0)
        res[c] = a - b
        scale = max(abs(a), abs(b))
        rel[c] = 0.0 if scale == 0 else abs(a - b) / scale
    return BalanceReport(residuals=res, relative=rel, **kw)


def mix(inlets: Sequence[Stream], unit: str | None = None) -> Stream:
    """Outlet of a steady-state mixer (no reaction)."""
    if not inlets:
        raise ChemVerifyError("inconsistent", "a mixer needs at least one inlet")
    basis = _same_basis(inlets)
    unit = unit or inlets[0].unit
    return Stream(_sum(inlets, unit), basis, unit)


def check_mixer(inlets: Sequence[Stream], outlet: Stream) -> BalanceReport:
    _same_basis([*inlets, outlet])
    return _report(_sum(inlets, outlet.unit), outlet.flows)


def split(feed: Stream, fractions: Sequence[float], tol: float = 1e-9) -> list[Stream]:
    """Outlets of a simple splitter: same composition as the feed, totals by ``fractions``."""
    if any(f < 0 for f in fractions) or abs(sum(fractions) - 1.0) > tol:
        raise ChemVerifyError("inconsistent", f"split fractions {list(fractions)} must sum to 1")
    return [Stream({c: f * frac for c, f in feed.flows.items()}, feed.basis, feed.unit)
            for frac in fractions]  # fmt: skip


def check_splitter(
    feed: Stream, outlets: Sequence[Stream], comp_atol: float = 1e-9
) -> BalanceReport:
    """Component balance, plus the splitter rule that every outlet keeps the feed composition."""
    _same_basis([feed, *outlets])
    rep = _report(feed.flows, _sum(outlets, feed.unit))
    x_feed = feed.fractions()
    notes = []
    for i, o in enumerate(outlets):
        if o.total == 0:
            continue
        x = o.fractions()
        for c in set(x_feed) | set(x):
            if abs(x.get(c, 0.0) - x_feed.get(c, 0.0)) > comp_atol:
                notes.append(f"outlet {i}: x[{c}] = {x.get(c, 0.0):g} vs feed "
                             f"{x_feed.get(c, 0.0):g}")  # fmt: skip
    return BalanceReport(rep.residuals, rep.relative, composition_ok=not notes, notes=notes)


def _require_molar(stream: Stream) -> None:
    if stream.basis != "molar":
        raise ChemVerifyError("basis_mismatch", "reaction balances need a molar basis")


def react(feed: Stream, rxn: Reaction, *, conversion: float, key: str) -> Stream:
    """Outlet of a single-reaction reactor at fractional ``conversion`` of reactant ``key``."""
    _require_molar(feed)
    if key not in rxn.reactants:
        raise ChemVerifyError("inconsistent", f"{key!r} is not a reactant")
    if not 0.0 <= conversion <= 1.0:
        raise ChemVerifyError("infeasible", f"conversion {conversion:g} outside [0, 1]")
    extent = conversion * feed.flows.get(key, 0.0) / rxn.reactants[key]
    return Stream(apply_extent(rxn, feed.flows, extent), "molar", feed.unit)


def check_reactor(feed: Stream, outlet: Stream, rxn: Reaction) -> BalanceReport:
    """Fit the extent by least squares over reacting species, then report ``in + nu*xi - out``.

    A consistent outlet has zero residual for every species; non-reacting species must pass
    through unchanged.
    """
    _require_molar(feed)
    _require_molar(outlet)
    out = outlet.to(feed.unit).flows
    nu = rxn.nu()
    num = sum(n * (out.get(s, 0.0) - feed.flows.get(s, 0.0)) for s, n in nu.items())
    extent = num / sum(n * n for n in nu.values())
    expected = dict(feed.flows)
    for s, n in nu.items():
        expected[s] = expected.get(s, 0.0) + n * extent
    rep = _report(expected, out)
    return BalanceReport(rep.residuals, rep.relative, extent=extent)
