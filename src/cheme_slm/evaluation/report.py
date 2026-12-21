"""Markdown rendering for the F7-01 comparison (`evaluation.application`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

LIMITS = [
    "**Contamination check is exact-match only** (F3-02): normalized exact matches of benchmark "
    "questions and answers were removed from pretraining data; paraphrases were not searched. "
    "The 80 F1-03 candidate items were written after that check ran and were not checked.",
    "**~120-item benchmark** (69 test items in 12 families): intervals are wide, and a "
    "difference of a few items between systems is noise.",
    "**No document isolation** in pretraining packing (EOS-separated rows).",
    "**2048-token context.**",
    "**Greedy decoding everywhere**, one sample per item; no self-consistency or retries.",
]


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.1f}%"


def _kn(d: Mapping[str, Any]) -> str:
    return f"{d['correct']}/{d['n']}"


def _ci(s: Mapping[str, Any]) -> str:
    lo, hi = s["ci"]
    return f"{100 * lo:.1f}–{100 * hi:.1f}%"


def render(result: Mapping[str, Any], rows: Sequence[Mapping[str, Any]], n_fail: int) -> str:
    su, S = result["suite"], result["systems"]
    info = result["system_info"]
    out: list[str] = ["# ChemE-SLM comparison (F7-01)", ""]
    if su["reviewed"] < su["items"]:
        out += [
            f"> **Provisional.** {su['items'] - su['reviewed']} of {su['items']} test items are "
            "agent-drafted and not yet human-reviewed (F1-03). Rerun after review; the numbers "
            "may move.",
            "",
        ]
    out += [
        f"- Suite: `{su['path']}` split **{su['split']}**: {su['items']} items "
        f"({su['numeric']} numeric, {su['items'] - su['numeric']} label) in {su['families']} "
        "families, frozen and never used for tuning.",
        f"- Generated {result['generated_at']} on `{result['device']}` at commit "
        f"`{result['git_commit'][:12]}`. Greedy decoding; same items, same grader for every row.",
        "- Intervals: 95% family-cluster bootstrap "
        f"({result['config']['bootstrap_reps']} resamples of the {su['families']} families).",
        "- No cross-tokenizer perplexity is compared anywhere.",
        "",
        "## Results",
        "",
        "| System | Kind | Correct | Accuracy | 95% CI | Numeric | Decline (label) "
        "| Median latency |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for sid, s in S.items():
        lat = s["latency_s"]["median"]
        out.append(
            f"| `{sid}` | {s['capability']} | {_kn(s)} | {_pct(s['accuracy'])} | {_ci(s)} | "
            f"{_kn(s['numeric'])} | {_kn(s['label'])} | "
            f"{'–' if lat is None else f'{lat:.2f} s'} |"
        )
    out += [
        "",
        "*Model* rows are a model on its own; *system* rows add the application's retrieval, "
        "tools, validation and fallbacks. Decline = items whose right answer is `missing_data`, "
        "`infeasible` or `inconsistent`.",
        "",
        "### Systems",
        "",
    ]
    for sid, i in info.items():
        out.append(f"- `{sid}`: " + ", ".join(f"{k} `{v}`" for k, v in i.items()))
    out.append("")

    for sid in (s for s in S if "calculate" in S[s]):
        c = S[sid]["calculate"]
        out += [
            "## Calculate mode (application)" + ("" if sid == "app_calculate" else f": `{sid}`"),
            "",
            "- Valid tool request (the tools accepted it and ran): "
            f"**{c['valid_request']}/{c['n']}**; tool result ok: {c['tool_ok']}/{c['n']}.",
            f"- Explanation passed validation: {c['explanation_ok']}/{c['n']}; template fallback: "
            f"{c['fallback']}/{c['n']}.",
            "- Outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(c["statuses"].items())),
            "",
        ]
    for sid in (s for s in S if "grounded" in S[s]):
        g = S[sid]["grounded"]
        out += [
            "## Grounded mode (application)" + ("" if sid == "app_grounded" else f": `{sid}`"),
            "",
            f"- Citation supported (cites a shown passage, numbers and wording backed by it): "
            f"**{g['supported_citation']}/{g['n']}**; template fallback {g['fallback']}/{g['n']}; "
            f"no evidence retrieved {g['no_evidence']}/{g['n']}.",
            "- Outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(g["statuses"].items())),
            "- The benchmark is mostly numeric; grounded mode answers from Wikipedia passages and "
            "is not expected to score on calculations. Support ≠ relevance (F6-01).",
            "",
        ]
    rr = result.get("retrieval_recall")
    if rr:
        out += [
            "## Retrieval recall (proxy)",
            "",
            f'- Query "{result["config"]["retrieval_recall"]["query_template"]}" for '
            f"{rr['queries']} random article titles from the index; hit = a top-{rr['k']} "
            f"passage from that article: **{rr['hits']}/{rr['queries']} "
            f"({_pct(rr['recall'])})**; no passage passed the thresholds for {rr['no_result']}.",
            "- Titles favour the title boost, so this is an upper-end proxy, not recall on real "
            "user questions. Example misses: " + "; ".join(rr["example_misses"]),
            "",
        ]
    if "tools_only" in S:
        t = S["tools_only"]
        out += [
            "## Tools only",
            "",
            f"Oracle requests built from item inputs cover {t['covered']}/{t['n']} test items "
            f"(families {', '.join(info['tools_only']['adapters'])}); the other test families "
            "(heat transfer, fluids, VLE, kinetics, dilution, stream records) have no allowlisted "
            "tool, so the application can only decline or fall back to the model there.",
            "",
        ]

    fams = sorted({r["family"] for r in rows})
    sids = list(S)
    out += [
        "## By family",
        "",
        "| Family | " + " | ".join(f"`{s}`" for s in sids) + " |",
        "|---|" + "---:|" * len(sids),
    ]
    for f in fams:
        cells = [_kn(S[s]["by_family"][f]) if f in S[s]["by_family"] else "–" for s in sids]
        out.append(f"| {f} | " + " | ".join(cells) + " |")
    out.append("")

    out += ["## Failure examples", ""]
    for sid in sids:
        bad = [r for r in rows if r["system"] == sid and not r["correct"]][:n_fail]
        if not bad:
            continue
        out.append(f"**`{sid}`**")
        out.append("")
        for r in bad:
            text = " ".join(str(r["response"]).split())[:240] or "(empty)"
            out.append(f"- `{r['id']}` ({r['reason']}): {text}")
        out.append("")

    out += ["## Fast-track limits", ""] + [f"- {x}" for x in LIMITS] + [""]
    return "\n".join(out)
