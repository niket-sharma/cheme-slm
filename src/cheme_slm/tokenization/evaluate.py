"""Evaluate the trained tokenizer before freezing it (F3-03, SPEC §3.3).

    uv run python -m cheme_slm.tokenization.evaluate --out reports/tokenizer.md

Run as its own process, so the tokenizer is loaded fresh from disk. Hard gates (exit 1):

* **round-trip**: ``decode(encode(x)) == x`` for every held-out validation document and every
  fixture (Unicode units, equations, whitespace, control characters, text that looks like a
  special token), with special-token matching and decoder cleanup disabled;
* **no forged control tokens**: encoding ordinary text never yields a special-token id;
* **per-digit numbers**: no vocabulary entry contains an ASCII digit next to anything else.

Reported, not gated: tokens per UTF-8 byte on each held-out set against reference tokenizers,
tokens per engineering expression, and the English review trigger (SPEC §3.3).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from cheme_slm.contracts import SPECIAL_TOKENS
from cheme_slm.data.fetch import iter_snapshot
from cheme_slm.data.sources import load_sources
from cheme_slm.tokenization.adapter import ChemeTokenizer
from cheme_slm.tokenization.train_bpe import load_config

BUCKET_SET = {
    "web": "general_english",
    "science": "cheme_prose",
    "cheme_reference": "cheme_prose",
    "math": "math",
    "code": "code",
}
FIXTURE_SETS = ("equations_units", "tables", "stream_records", "edge_cases")
_DIGIT = re.compile(r"[0-9]")


def heldout_sets(cfg: dict[str, Any]) -> dict[str, list[str]]:
    """Validation documents (never seen in training) grouped into evaluation sets."""
    audit = json.loads(Path(cfg["audit"]).read_text())
    srcs = load_sources(Path(audit["config"]))
    cap = cfg["evaluate"]["heldout_bytes_per_source"]
    sets: dict[str, list[str]] = {}
    for s in srcs.sources:
        path = Path(cfg["split_dir"]) / s.id / "val.jsonl.zst"
        if not path.exists():
            continue
        got = 0
        for rec in iter_snapshot(path):
            if got >= cap:
                break
            sets.setdefault(BUCKET_SET[s.bucket], []).append(rec["text"])
            got += len(rec["text"].encode("utf-8"))
    fx = Path(cfg["evaluate"]["fixtures_dir"])
    for name in FIXTURE_SETS:
        lines = (fx / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        sets[name] = [json.loads(line)["text"] for line in lines if line.strip()]
    return sets


def check_roundtrip(tok: ChemeTokenizer, texts: list[str]) -> tuple[int, int, list[str]]:
    """Returns (failures, special-id leaks, examples of failures)."""
    fails, leaks, examples = 0, 0, []
    n_special = len(SPECIAL_TOKENS)
    for text, ids in zip(texts, tok.encode_batch(texts), strict=True):
        if any(i < n_special for i in ids):
            leaks += 1
        if tok.decode(ids) != text:
            fails += 1
            if len(examples) < 3:
                examples.append(repr(text[:80]))
    return fails, leaks, examples


def digit_violations(tok: ChemeTokenizer) -> list[str]:
    """Vocabulary entries holding an ASCII digit together with any other character."""
    bad = []
    for i in range(len(SPECIAL_TOKENS), tok.vocab_size):
        s = tok.decode([i])
        if _DIGIT.search(s) and len(s) != 1:
            bad.append(s)
    return bad


def load_references(cfg: dict[str, Any]) -> list[tuple[dict, Tokenizer]]:
    out = []
    for ref in cfg["evaluate"]["references"]:
        path = hf_hub_download(
            ref["repo"], ref["file"], revision=ref["revision"], cache_dir="data/hf_cache"
        )
        out.append((ref, Tokenizer.from_file(path)))
    return out


def count_tokens(tok: Tokenizer | ChemeTokenizer, texts: list[str]) -> int:
    if isinstance(tok, ChemeTokenizer):
        return sum(len(ids) for ids in tok.encode_batch(texts))
    return sum(len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False))


def _pieces(tok: ChemeTokenizer, text: str) -> str:
    return " · ".join(tok.decode([i]) for i in tok.encode(text))


def evaluate(cfg: dict[str, Any], tok: ChemeTokenizer) -> tuple[str, bool]:
    sets = heldout_sets(cfg)
    refs = load_references(cfg)
    fair = next((r for r, _ in refs if r.get("fair")), None)
    meta = tok.meta()
    lines = [
        "# Tokenizer evaluation (F3-03)",
        "",
        f"- Tokenizer: `{tok.directory}`, hash `{tok.hash()}`",
        f"- Vocabulary: {tok.vocab_size:,} (256 byte symbols, {len(SPECIAL_TOKENS)} special "
        f"tokens incl. {sum(t.startswith('<|reserved_') for t in SPECIAL_TOKENS)} reserved)",
    ]
    if meta:
        smp = meta["sample"]
        lines.append(
            f"- Trained on {smp['sampled_bytes'] / 1e6:,.0f} MB sampled from the **train split "
            f"only** (weights {smp['bucket_weights']}), tokenizers {meta['tokenizers_version']}"
        )
    lines += ["- Loaded fresh from disk in this process; special-token matching disabled.", ""]

    ok = True
    lines += [
        "## Round-trip (hard gate)",
        "",
        "| Set | Docs | Bytes | Failures | Special-id leaks |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, texts in sets.items():
        fails, leaks, ex = check_roundtrip(tok, texts)
        nbytes = sum(len(t.encode("utf-8")) for t in texts)
        lines.append(f"| {name} | {len(texts):,} | {nbytes:,} | {fails} | {leaks} |")
        if fails or leaks:
            ok = False
            lines += [f"|  ↳ examples | {', '.join(ex)} | | | |"]
    bad_digits = digit_violations(tok)
    shown = f": {bad_digits[:10]!r}" if bad_digits else ""
    lines += [
        "",
        f"Per-digit check: {len(bad_digits)} vocabulary entries combine a digit with "
        f"other characters{shown}.",
        "",
    ]
    ok = ok and not bad_digits

    names = [r["name"] for r, _ in refs]
    lines += ["## Compression: tokens per UTF-8 byte (lower is better)", "",
              "| Set | Bytes | **ours** | " + " | ".join(names) + " | ours / fair ref |",
              "|---|---:|---:|" + "---:|" * len(names) + "---:|"]  # fmt: skip
    english_ratio = None
    for name, texts in sets.items():
        nbytes = sum(len(t.encode("utf-8")) for t in texts)
        if not nbytes:
            continue
        ours = count_tokens(tok, texts) / nbytes
        theirs = [count_tokens(t, texts) / nbytes for _, t in refs]
        fair_v = next((v for (r, _), v in zip(refs, theirs, strict=True) if r.get("fair")), None)
        ratio = ours / fair_v if fair_v else float("nan")
        if name == "general_english":
            english_ratio = ratio
        cells = " | ".join(f"{v:.4f}" for v in theirs)
        lines.append(f"| {name} | {nbytes:,} | **{ours:.4f}** | {cells} | {ratio:.3f} |")

    exprs = sets["equations_units"]
    n_ours = count_tokens(tok, exprs) / len(exprs)
    n_refs = [count_tokens(t, exprs) / len(exprs) for _, t in refs]
    lines += ["", "## Tokens per engineering expression", "",
              f"Mean over {len(exprs)} expressions: **ours {n_ours:.1f}**, "
              + ", ".join(f"{r['name']} {v:.1f}" for (r, _), v in zip(refs, n_refs, strict=True)),
              "", "Examples (pieces separated by ·):", ""]  # fmt: skip
    for e in exprs[:4]:
        lines.append(f"- `{e}` → `{_pieces(tok, e)}`")

    limit = cfg["evaluate"]["english_review_ratio"]
    lines += ["", "## Review trigger (not a gate)", ""]
    if english_ratio is None or fair is None:
        lines.append("No general-English set or fair reference available.")
    elif english_ratio > limit:
        lines.append(f"**REVIEW**: general-English tokens/byte is {english_ratio:.3f}× the "
                     f"{fair['name']} reference (> {limit}). Rebalance the sample toward web text "
                     "before freezing.")  # fmt: skip
    else:
        lines.append(f"General-English tokens/byte is {english_ratio:.3f}× the {fair['name']} "
                     f"reference (trigger {limit}): no rebalance needed.")  # fmt: skip
    lines += ["", f"## Result: {'PASS' if ok else 'FAIL'}", ""]
    return "\n".join(lines), ok


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, default=Path("configs/tokenizer.yaml"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    tok = ChemeTokenizer.load(cfg["out_dir"])
    report, ok = evaluate(cfg, tok)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(report)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
