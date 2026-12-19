"""Dev-only behaviour probe for decoding and SFT-data changes (F5-03).

``uv run python -m cheme_slm.posttrain.probe --app configs/application.yaml --bundle DIR
--label NAME [--no-repeat-ngram N]`` runs the application service on held-out development
material and writes ``runs/probe/NAME.json``:

* ``concept``: SFT validation concept questions in direct mode -> refusal-template leak, loops.
* ``method_heldout``: method questions written for this probe, in no SFT build, direct mode
  -> refusal-template leak (the F5-01 failure: "In direct mode I don't run calculations").
* ``grounded_labels``: SFT validation grounded conversations (sources given) -> cites the right
  ``[S<n>]`` / says the sources do not cover it.
* ``grounded_e2e``: "What is X?" for Wikipedia *validation-split* articles, through retrieval
  -> validation status counts.
* ``typed_explain``: SFT validation calculations sent as typed requests -> the explanation
  passes validation and its FINAL value equals the reference.
* ``nl_calculate``: the same questions without the typed request -> FINAL equals the reference.
* ``missing_input``: SFT validation missing-input questions -> recognised as missing input.
* ``dev_benchmark``: `evaluation/cheme/dev.jsonl` in calculate mode, graded.

Never reads the test split (`evaluation/cheme/test.jsonl`). Loops are counted over every answer.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from cheme_slm.application.service import (
    NOT_IN_SOURCES,
    AnswerRequest,
    ApplicationService,
    BundleBackend,
    numbers,
)
from cheme_slm.config import load_application_config
from cheme_slm.evaluation.graders import grade
from cheme_slm.evaluation.schema import load_items
from cheme_slm.inference.bundle import load_bundle
from cheme_slm.posttrain.build_sft import read_articles
from cheme_slm.posttrain.formatting import parse_assistant, render

METHOD_HELDOUT = [
    "Explain a steady-state material balance.",
    "Why do heat exchangers use countercurrent flow?",
    "How does a distillation column separate a mixture?",
    "What is the purpose of a heat exchanger?",
    "How does a centrifugal pump work?",
    "What is the difference between a batch and a continuous reactor?",
    "Why is a catalyst used in a reactor?",
    "What is vapor pressure?",
    "How does an absorber remove a gas from a stream?",
    "What does a compressor do?",
    "What is the role of a condenser in a distillation column?",
    "Why does a reactor need cooling?",
]
LEAK = re.compile(r"don't run calculations|calculate mode", re.I)  # both redirect templates
_FINAL = re.compile(r"FINAL:\s*(.+?)\s*$", re.M)
_CITE = re.compile(r"\[S(\d+)\]")


def has_loop(text: str) -> bool:
    """A 4-word sequence three or more times, or a run of 20+ identical characters."""
    if re.search(r"(.)\1{19,}", text):
        return True
    w = text.split()
    grams = Counter(tuple(w[i : i + 4]) for i in range(len(w) - 3))
    return any(c >= 3 for c in grams.values())


def final_matches(answer: str, gold: str, rtol: float = 1e-3) -> bool:
    got, ref = _FINAL.findall(answer), _FINAL.findall(gold)
    if not got or not ref:
        return False
    gv, rv = numbers(got[-1]), numbers(ref[-1])
    if rv:
        return bool(gv) and abs(gv[0] - rv[0]) <= rtol * max(1.0, abs(rv[0]))
    return got[-1].split()[:1] == ref[-1].split()[:1]


def _rows(path: Path, category: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    return [r for r in rows if r["category"] == category]


def run_probe(
    svc: ApplicationService,
    *,
    sft_val: Path,
    wiki_val: Path,
    dev: Path,
    n_wiki: int,
    only: str | None = None,
) -> dict[str, Any]:
    """``only="concept"``: concept, held-out method questions and missing-input failures."""
    out: dict[str, Any] = {}
    answers: list[str] = []

    def ask(mode: str, q: str, req: dict | None = None):
        r = svc.answer(AnswerRequest(mode, q, req))
        answers.append(r.model_output or r.answer)
        return r

    # concept (direct); method_heldout runs in every full probe too
    if only is None:
        out["method_heldout"] = {"n": len(METHOD_HELDOUT), "refusal_leak": sum(
            bool(LEAK.search(ask("direct", q).answer)) for q in METHOD_HELDOUT)}  # fmt: skip
    rows = _rows(sft_val, "concept")
    leaks = loops = 0
    for r in rows:
        a = ask("direct", r["messages"][1]["content"]).answer
        leaks += bool(LEAK.search(a))
        loops += has_loop(a)
    out["concept"] = {"n": len(rows), "refusal_leak": leaks, "loops": loops}
    if only == "concept":
        leaks = loops = 0
        for q in METHOD_HELDOUT:
            a = ask("direct", q).answer
            out.setdefault("method_answers", []).append(a)
            leaks += bool(LEAK.search(a))
            loops += has_loop(a)
        out["method_heldout"] = {"n": len(METHOD_HELDOUT), "refusal_leak": leaks, "loops": loops}
        rows = _rows(sft_val, "missing_input")
        for r in rows:
            res = ask("calculate", r["messages"][1]["content"])
            if res.validation_status != "missing_input":
                out.setdefault("missing_failures", []).append(
                    [r["family"], r["messages"][1]["content"], res.validation_status,
                     (res.model_output or res.answer)[:200]]
                )  # fmt: skip
        return out

    # grounded with the given sources (label accuracy)
    tok, backend = svc.backend.tokenizer, svc.backend
    rows = _rows(sft_val, "grounded")
    right = wrong_label = no_cite = refusal_ok = 0
    n_ans = 0
    for r in rows:
        msgs = r["messages"][:2]
        g = backend.generate(render(tok, msgs, add_generation_prompt=True).ids, 160)
        text = parse_assistant(g.text).get("content", "")
        answers.append(text)
        gold = r["messages"][-1]["content"]
        gold_cite = _CITE.findall(gold)
        if not gold_cite:  # unanswerable
            refusal_ok += bool(NOT_IN_SOURCES.search(text)) and not _CITE.findall(text)
            continue
        n_ans += 1
        cites = _CITE.findall(text)
        if not cites:
            no_cite += 1
        elif cites[0] == gold_cite[0]:
            right += 1
        else:
            wrong_label += 1
    out["grounded_labels"] = {
        "answerable": n_ans,
        "right_label": right,
        "wrong_label": wrong_label,
        "no_citation": no_cite,
        "unanswerable": len(rows) - n_ans,
        "unanswerable_ok": refusal_ok,
    }

    # grounded end to end (retrieval over the index; Wikipedia validation-split subjects)
    statuses: Counter[str] = Counter()
    details: Counter[str] = Counter()
    for art in read_articles(wiki_val, limit=None):
        if sum(statuses.values()) >= n_wiki:
            break
        r = ask("grounded", f"What is {art.subject}?")
        statuses[r.validation_status] += 1
        if "comes from S" in r.detail:
            details["wrong_label"] += 1
    out["grounded_e2e"] = {"n": sum(statuses.values()), **statuses, **details}

    # typed requests and natural-language calculations (SFT validation calculations)
    rows = _rows(sft_val, "calculation")
    typed: Counter[str] = Counter()
    nl: Counter[str] = Counter()
    for r in rows:
        q, call, gold = r["messages"][1]["content"], r["messages"][2]["tool_call"], ""
        gold = r["messages"][-1]["content"]
        t = ask("calculate", q, call)
        typed[t.validation_status] += 1
        typed["final_correct"] += t.validation_status == "ok" and final_matches(t.answer, gold)
        n = ask("calculate", q)
        nl[n.validation_status] += 1
        nl["final_correct"] += n.validation_status == "ok" and final_matches(n.answer, gold)
    out["typed_explain"] = {"n": len(rows), **typed}
    out["nl_calculate"] = {"n": len(rows), **nl}

    rows = _rows(sft_val, "missing_input")
    miss = sum(ask("calculate", r["messages"][1]["content"]).validation_status == "missing_input"
               for r in rows)  # fmt: skip
    out["missing_input"] = {"n": len(rows), "recognised": miss}

    items = load_items(dev)
    correct = 0
    for it in items:
        r = ask("calculate", it.question)
        correct += grade(it, r.answer).correct
    out["dev_benchmark"] = {"n": len(items), "correct": correct}

    out["loops"] = {"answers": len(answers), "with_loop": sum(map(has_loop, answers))}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--app", default="configs/application.yaml")
    ap.add_argument("--bundle", help="bundle directory (default: the app config's)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--no-repeat-ngram", type=int)
    ap.add_argument("--sft-val", default="artifacts/sft/val.jsonl")
    ap.add_argument("--wiki-val", default="data/split/wikipedia_en_20231101/val.jsonl.zst")
    ap.add_argument("--dev", default="evaluation/cheme/dev.jsonl")
    ap.add_argument("--n-wiki", type=int, default=40)
    ap.add_argument("--out-dir", default="runs/probe")
    ap.add_argument("--only", choices=["concept"], help="run a quick subset")
    args = ap.parse_args(argv)
    if "test" in Path(args.dev).name:
        raise SystemExit("the probe never reads the test split")
    cfg = load_application_config(args.app)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bundle = load_bundle(args.bundle or cfg.bundle, device=device)
    over = {} if args.no_repeat_ngram is None else {"no_repeat_ngram_size": args.no_repeat_ngram}
    svc = ApplicationService.from_config(cfg, backend=BundleBackend(bundle, over))
    t0 = time.time()
    res = run_probe(
        svc,
        sft_val=Path(args.sft_val),
        wiki_val=Path(args.wiki_val),
        dev=Path(args.dev),
        n_wiki=args.n_wiki,
        only=args.only,
    )
    res["meta"] = {
        "label": args.label,
        "bundle": str(bundle.path),
        "model_version": svc.backend.model_version,
        "generation": svc.backend.generation,
        "seconds": round(time.time() - t0, 1),
    }
    out = Path(args.out_dir) / f"{args.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
