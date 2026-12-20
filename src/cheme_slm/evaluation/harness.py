"""Evaluation harness (F7-01): run a system over benchmark items, grade, aggregate.

A *system* turns one benchmark item into response text. The text is graded by
`evaluation.graders.grade`, the same grader for every system: structured ``FINAL:`` lines
first, then the free-text rules. Every system gets identical items.

Aggregates are micro accuracy over items, with a **family-cluster bootstrap** interval: resample
the test families with replacement, then pool their items. Items within a family share a
template, so resampling items independently would understate the uncertainty.

`tools_only` runs the allowlisted calculation tools with a request built mechanically from the
item's structured ``inputs`` and the unit the question asks for (an oracle request: no model).
It measures what the tools alone cover, and abstains on every family without an adapter.
"""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from cheme_slm.application.tools import run_tool
from cheme_slm.evaluation.graders import grade
from cheme_slm.evaluation.schema import Item, LabelAnswer, NumericAnswer

# Application outcomes that state a reason to decline, mapped to the benchmark label. Only
# verdicts about the question's own data count: `chemverify` found the inputs infeasible or
# inconsistent (the service has already checked that a model-written request uses only numbers
# from the question), or the model said an input is missing (validation status
# ``missing_input``). Rejections of a bad request (``invented_input``, ``invalid_tool_call``,
# ``dimension_mismatch``, ...) are not declines: they say nothing about the question and get no
# label credit, even on a missing-data item.
ERROR_LABELS = {
    "infeasible": "infeasible",
    "inconsistent": "inconsistent",
    "basis_mismatch": "inconsistent",
}


@dataclass
class Response:
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


class System(Protocol):
    id: str
    capability: str  # model | system

    def respond(self, item: Item) -> Response: ...


def app_response_text(resp: Any) -> str:
    """Grading text for an application `AnswerResponse`: declines become FINAL labels."""
    lab = ERROR_LABELS.get(resp.error_code or "")
    if resp.validation_status == "missing_input" and lab is None:
        lab = "missing_data"
    if lab is not None:
        return f"{resp.answer}\nFINAL: {lab}"
    return resp.answer


# --- tools-only adapters -------------------------------------------------------------------------


def _single_quantity(item: Item) -> tuple[float, str] | None:
    qs = [v for v in item.inputs.values() if isinstance(v, Mapping) and "value" in v]
    return (float(qs[0]["value"]), str(qs[0]["unit"])) if len(qs) == 1 else None


def _convert(item: Item) -> dict | None:
    q = _single_quantity(item)
    if q is None or not isinstance(item.answer, NumericAnswer):
        return None
    return {
        "name": "convert_units",
        "arguments": {"value": q[0], "from_unit": q[1], "to_unit": item.answer.unit},
    }


def _molar_mass(item: Item) -> dict | None:
    f = item.inputs.get("formula")
    return {"name": "molar_mass", "arguments": {"formula": f}} if isinstance(f, str) else None


ADAPTERS: dict[str, Callable[[Item], dict | None]] = {
    "energy_power_conversion": _convert,
    "molar_mass_formula": _molar_mass,
}


class ToolsOnly:
    id = "tools_only"
    capability = "system"

    def respond(self, item: Item) -> Response:
        adapter = ADAPTERS.get(item.family)
        call = adapter(item) if adapter and isinstance(item.answer, NumericAnswer) else None
        if call is None:
            return Response("no tool covers this item", {"covered": False})
        r = run_tool(call)
        if "error" in r:
            return Response(f"tool error {r['error']}", {"covered": True, "tool_error": r["error"]})
        unit = r.get("unit", "")
        return Response(f"FINAL: {r['value']} {unit}", {"covered": True, "call": call})


# --- running and aggregation ---------------------------------------------------------------------


def run_system(system: System, items: Sequence[Item]) -> list[dict[str, Any]]:
    rows = []
    for it in items:
        t0 = time.perf_counter()
        resp = system.respond(it)
        dt = time.perf_counter() - t0
        g = grade(it, resp.text)
        rows.append(
            {
                "system": system.id,
                "id": it.id,
                "family": it.family,
                "kind": "label" if isinstance(it.answer, LabelAnswer) else "numeric",
                "correct": bool(g.correct),
                "reason": g.reason,
                "method": g.method,
                "latency_s": round(dt, 4),
                "response": resp.text,
                "meta": resp.meta,
            }
        )
    return rows


def family_bootstrap(
    rows: Sequence[Mapping[str, Any]], reps: int, seed: int, ci: float
) -> tuple[float, float]:
    """Percentile interval for micro accuracy, resampling families with replacement."""
    by_fam: dict[str, list[bool]] = defaultdict(list)
    for r in rows:
        by_fam[r["family"]].append(bool(r["correct"]))
    fams = sorted(by_fam)
    if not fams:
        return (math.nan, math.nan)
    rng = random.Random(seed)
    stats = []
    for _ in range(reps):
        pick = [by_fam[rng.choice(fams)] for _ in fams]
        n = sum(len(p) for p in pick)
        stats.append(sum(sum(p) for p in pick) / n)
    stats.sort()
    lo = stats[int(math.floor((1 - ci) / 2 * (reps - 1)))]
    hi = stats[int(math.ceil((1 + ci) / 2 * (reps - 1)))]
    return (lo, hi)


def _rate(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    rs = list(rows)
    k = sum(r["correct"] for r in rs)
    return {"correct": k, "n": len(rs), "accuracy": (k / len(rs)) if rs else None}


def summarize(
    rows: Sequence[Mapping[str, Any]], *, reps: int, seed: int, ci: float
) -> dict[str, Any]:
    lo, hi = family_bootstrap(rows, reps, seed, ci)
    lat = [r["latency_s"] for r in rows]
    fams = sorted({r["family"] for r in rows})
    return {
        **_rate(rows),
        "ci": [lo, hi],
        "numeric": _rate(r for r in rows if r["kind"] == "numeric"),
        "label": _rate(r for r in rows if r["kind"] == "label"),
        "by_family": {f: _rate(r for r in rows if r["family"] == f) for f in fams},
        "latency_s": {
            "median": statistics.median(lat) if lat else None,
            "p90": sorted(lat)[int(0.9 * (len(lat) - 1))] if lat else None,
        },
        "reasons": dict(sorted(_count(r["reason"] for r in rows if not r["correct"]).items())),
    }


def _count(xs: Iterable[str]) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for x in xs:
        out[x] += 1
    return dict(out)


def calculate_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Valid-request and tool-success rates for the application's calculate mode."""
    n = len(rows)
    ran = [r for r in rows if r["meta"].get("tool_ran")]
    ok = [r for r in ran if r["meta"].get("tool_status") == "ok"]
    statuses = _count(r["meta"].get("validation_status", "?") for r in rows)
    return {
        "n": n,
        "valid_request": len(ran),  # a request the tools accepted and ran (ok or chemverify error)
        "tool_ok": len(ok),
        "explanation_ok": statuses.get("ok", 0),
        "fallback": sum(bool(r["meta"].get("fallback")) for r in rows),
        "statuses": statuses,
    }


def grounded_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Citation support for grounded mode: answers that cite a shown passage and pass checks."""
    statuses = _count(r["meta"].get("validation_status", "?") for r in rows)
    cited = [r for r in rows if r["meta"].get("citations")]
    return {
        "n": len(rows),
        "supported_citation": statuses.get("ok", 0),
        "with_citation": len(cited),
        "fallback": statuses.get("fallback", 0),
        "no_evidence": statuses.get("no_evidence", 0),
        "statuses": statuses,
    }
