"""Dedup, grouped train/val split and contamination check, with a planted-record audit (F3-02).

    uv run python -m cheme_slm.data.split --config configs/sources.yaml \
        --audit reports/data_audit.json --fail-on-leakage

Reads every *completed* raw snapshot (`<raw_dir>/<source>/*.jsonl.zst` with a `.done` marker)
in config order and writes `<split.out_dir>/<source>/{train,val}.jsonl.zst`.

Pass 1 removes exact duplicates (first occurrence wins, across all sources) and benchmark-
contaminated documents, and measures each bucket's kept bytes. That fixes a per-bucket
validation fraction aimed at `val_tokens_per_bucket` (bytes / `bytes_per_token_estimate`).
Pass 2 repeats the same decisions and assigns each **group** (see `group_key`) to train or val
by a salted hash, so related documents never straddle the split.

The audit then plants records that the pipeline must handle: case/whitespace variants of kept
documents (must be dropped as duplicates), kept documents with a benchmark question spliced
in (must be dropped as contaminated) and novel documents (must be kept). Planted records are
never written. The audit fails on any miss and on any group or document found in both splits.
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import io
import json
import os
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml
import zstandard as zstd

from cheme_slm.data.decontaminate import Decontaminator, benchmark_patterns
from cheme_slm.data.dedup import Deduper, normalize_for_dedup
from cheme_slm.data.fetch import iter_snapshot
from cheme_slm.data.sources import load_sources

GROUP_RULES = ("doc", "url_domain", "path_prefix")
SPLIT_NAMES = ("train", "val")


@dataclass(frozen=True)
class SplitConfig:
    out_dir: str
    val_tokens_per_bucket: int
    max_val_fraction: float
    salt: str
    group_by: dict[str, str]
    suite: str
    min_pattern_chars: int
    seed: int
    planted_duplicates: int
    planted_contaminated: int
    planted_clean: int

    @classmethod
    def load(cls, path: Path) -> SplitConfig:
        raw = yaml.safe_load(Path(path).read_text())
        sp = raw.get("split")
        if not isinstance(sp, dict):
            raise ValueError(f"{path}: missing 'split' section")

        def req(d: dict, key: str, where: str) -> Any:
            if key not in d:
                raise ValueError(f"{path}: {where} is missing {key!r}")
            return d[key]

        dec = req(sp, "decontaminate", "split")
        aud = req(sp, "audit", "split")
        group_by = dict(req(sp, "group_by", "split"))
        if "default" not in group_by:
            raise ValueError(f"{path}: split.group_by needs a 'default' rule")
        for k, v in group_by.items():
            if v not in GROUP_RULES:
                raise ValueError(f"{path}: group rule {v!r} for {k!r} not in {GROUP_RULES}")
        cfg = cls(
            out_dir=str(req(sp, "out_dir", "split")),
            val_tokens_per_bucket=int(req(sp, "val_tokens_per_bucket", "split")),
            max_val_fraction=float(req(sp, "max_val_fraction", "split")),
            salt=str(req(sp, "salt", "split")),
            group_by=group_by,
            suite=str(req(dec, "suite", "split.decontaminate")),
            min_pattern_chars=int(req(dec, "min_pattern_chars", "split.decontaminate")),
            seed=int(req(aud, "seed", "split.audit")),
            planted_duplicates=int(req(aud, "planted_duplicates", "split.audit")),
            planted_contaminated=int(req(aud, "planted_contaminated", "split.audit")),
            planted_clean=int(req(aud, "planted_clean", "split.audit")),
        )
        if not 0 < cfg.max_val_fraction < 1:
            raise ValueError(f"{path}: split.max_val_fraction must be in (0, 1)")
        return cfg


def _rule_for(source: str, rules: dict[str, str]) -> str:
    if source in rules:
        return rules[source]
    for pat, rule in rules.items():
        if pat != "default" and fnmatch.fnmatchcase(source, pat):
            return rule
    return rules["default"]


def group_key(rec: dict, rules: dict[str, str]) -> str:
    """The key that decides a record's split; equal keys always share a split."""
    source = rec["source"]
    rule = _rule_for(source, rules)
    if rule not in GROUP_RULES:
        raise ValueError(f"unknown group rule {rule!r}")
    rid = rec["id"].removeprefix(f"{source}/")
    if rule == "url_domain":
        host = urlparse(rid).netloc.lower()
        return f"{source}/{host or rid}"
    if rule == "path_prefix":
        return f"{source}/{rid.split('/', 1)[0]}"
    return f"{source}/{rid}"


def planted_duplicate(text: str) -> str:
    """A variant of ``text`` that differs only in ASCII letter case and whitespace.

    Only ASCII letters change case: `str.upper` is not invertible for some characters
    ("ß" → "SS", "ﬁ" → "FI"), which would make the variant a genuinely different document.
    """
    swapped = "".join(c.upper() if c.isascii() else c for c in text)
    variant = "  " + swapped.replace(" ", "\n ", 3) + "\t"
    if normalize_for_dedup(variant) != normalize_for_dedup(text):
        raise AssertionError("planted duplicate is not normalization-equivalent")
    return variant


def _unit_hash(text: str) -> float:
    h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def assign_split(key: str, val_fraction: float, salt: str) -> str:
    return "val" if _unit_hash(f"{salt}\0{key}") < val_fraction else "train"


class _AtomicZstWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.tmp = path.with_name(path.name + ".tmp")
        self._fh = open(self.tmp, "wb")
        self._z = zstd.ZstdCompressor(level=3).stream_writer(self._fh, closefd=False)
        self._text = io.TextIOWrapper(self._z, encoding="utf-8", write_through=True)

    def write(self, rec: dict) -> None:
        self._text.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def close(self) -> None:
        self._text.flush()
        self._z.flush(zstd.FLUSH_FRAME)
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        os.replace(self.tmp, self.path)


def _completed_files(source_dir: Path) -> tuple[list[Path], list[str]]:
    done, skipped = [], []
    for p in sorted(source_dir.glob("*.jsonl.zst")):
        (done if p.with_name(p.name + ".done").exists() else skipped).append(p)
    return done, [p.name for p in skipped]


def _log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", file=sys.stderr, flush=True)


def _source_stats() -> dict[str, Any]:
    return {
        "files": [],
        "skipped_incomplete": [],
        "docs_in": 0,
        "empty": 0,
        "duplicates": 0,
        "contaminated": 0,
        "train_docs": 0,
        "train_bytes": 0,
        "val_docs": 0,
        "val_bytes": 0,
    }


def run(config_path: Path, audit_path: Path) -> dict[str, Any]:
    config_path = Path(config_path)
    srcs = load_sources(config_path)
    sc = SplitConfig.load(config_path)
    raw_dir = Path(srcs.raw_dir)
    bpt = float(yaml.safe_load(config_path.read_text())["bytes_per_token_estimate"])
    patterns = benchmark_patterns(Path(sc.suite), sc.min_pattern_chars)
    dec = Decontaminator(patterns)
    rng = random.Random(sc.seed)
    n_sample = sc.planted_duplicates + sc.planted_contaminated

    files: dict[str, list[Path]] = {}
    stats: dict[str, dict[str, Any]] = {}
    for s in srcs.sources:
        st = stats[s.id] = _source_stats()
        files[s.id], st["skipped_incomplete"] = _completed_files(raw_dir / s.id)
        st["files"] = [p.name for p in files[s.id]]
    bucket_of = {s.id: s.bucket for s in srcs.sources}

    # ---- pass 1: decisions and bucket sizes ----
    dedup = Deduper()
    contaminated: set[str] = set()
    kept_bytes = dict.fromkeys(srcs.buckets, 0)
    reservoir: list[str] = []
    seen_kept = 0
    for s in srcs.sources:
        st = stats[s.id]
        for path in files[s.id]:
            t0 = time.time()
            for rec in iter_snapshot(path):
                st["docs_in"] += 1
                norm = normalize_for_dedup(rec["text"])
                if not norm:
                    st["empty"] += 1
                elif dedup.add_normalized(norm, rec["id"]) is not None:
                    st["duplicates"] += 1
                elif dec.match_normalized(norm):
                    st["contaminated"] += 1
                    contaminated.add(rec["id"])
                else:
                    kept_bytes[s.bucket] += len(rec["text"].encode("utf-8"))
                    seen_kept += 1
                    if len(reservoir) < n_sample:
                        reservoir.append(rec["text"])
                    else:
                        j = rng.randrange(seen_kept)
                        if j < n_sample:
                            reservoir[j] = rec["text"]
            _log(f"pass 1 {s.id}/{path.name}: {time.time() - t0:.0f}s")

    val_fraction = {
        b: (min(sc.max_val_fraction, sc.val_tokens_per_bucket * bpt / kb) if kb else 0.0)
        for b, kb in kept_bytes.items()
    }

    # ---- pass 2: same decisions, grouped assignment, write ----
    dedup = Deduper()
    group_split: dict[bytes, str] = {}
    doc_split: dict[bytes, str] = {}
    groups_in_both = docs_in_both = 0
    out_dir = Path(sc.out_dir)
    for s in srcs.sources:
        if not files[s.id]:
            continue
        st = stats[s.id]
        writers = {n: _AtomicZstWriter(out_dir / s.id / f"{n}.jsonl.zst") for n in SPLIT_NAMES}
        for path in files[s.id]:
            t0 = time.time()
            for rec in iter_snapshot(path):
                norm = normalize_for_dedup(rec["text"])
                if not norm or dedup.add_normalized(norm, rec["id"]) is not None:
                    continue
                if rec["id"] in contaminated:
                    continue
                g = group_key(rec, sc.group_by)
                which = assign_split(g, val_fraction[s.bucket], sc.salt)
                gk = hashlib.blake2b(g.encode(), digest_size=8).digest()
                if group_split.setdefault(gk, which) != which:
                    groups_in_both += 1
                dk = hashlib.blake2b(norm.encode(), digest_size=16).digest()
                if doc_split.setdefault(dk, which) != which:
                    docs_in_both += 1
                writers[which].write(rec)
                st[f"{which}_docs"] += 1
                st[f"{which}_bytes"] += len(rec["text"].encode("utf-8"))
            _log(f"pass 2 {s.id}/{path.name}: {time.time() - t0:.0f}s")
        for w in writers.values():
            w.close()

    # ---- planted audit (uses the pass-2 state; nothing planted is written) ----
    def decide(text: str, ident: str) -> str:
        norm = normalize_for_dedup(text)
        if dedup.add_normalized(norm, ident) is not None:
            return "duplicate"
        if dec.match_normalized(norm):
            return "contaminated"
        return "keep"

    rng.shuffle(reservoir)
    dup_src = reservoir[: sc.planted_duplicates]
    con_src = reservoir[sc.planted_duplicates :]
    planted = {
        "duplicates": {"planted": 0, "caught": 0},
        "contaminated": {"planted": 0, "caught": 0},
        "clean": {"planted": 0, "kept": 0},
    }
    for i, text in enumerate(dup_src):
        variant = planted_duplicate(text)
        planted["duplicates"]["planted"] += 1
        planted["duplicates"]["caught"] += decide(variant, f"planted/dup/{i}") == "duplicate"
    for i, text in enumerate(con_src):
        if not patterns:
            break
        q = rng.choice(patterns)
        q = q.upper() if i % 2 else q.replace(" ", "\n", 2)
        mid = len(text) // 2
        spliced = f"{text[:mid]} {q} {text[mid:]}"
        planted["contaminated"]["planted"] += 1
        planted["contaminated"]["caught"] += (
            decide(spliced, f"planted/con/{i}") == "contaminated"
        )
    for i in range(sc.planted_clean):
        words = " ".join(f"zq{rng.getrandbits(48):x}" for _ in range(40))
        planted["clean"]["planted"] += 1
        planted["clean"]["kept"] += decide(f"planted clean {i}: {words}", f"planted/cl/{i}") == (
            "keep"
        )

    # ---- report ----
    buckets: dict[str, dict[str, Any]] = {}
    for b in srcs.buckets:
        tb = sum(stats[s]["train_bytes"] for s in stats if bucket_of[s] == b)
        vb = sum(stats[s]["val_bytes"] for s in stats if bucket_of[s] == b)
        buckets[b] = {
            "kept_bytes": kept_bytes[b],
            "val_fraction": val_fraction[b],
            "train_bytes": tb,
            "val_bytes": vb,
            "train_tokens_est": round(tb / bpt),
            "val_tokens_est": round(vb / bpt),
        }

    failures, warnings = [], []
    for kind in ("duplicates", "contaminated"):
        p = planted[kind]
        if p["caught"] != p["planted"]:
            failures.append(f"planted {kind}: caught {p['caught']} of {p['planted']}")
    if planted["contaminated"]["planted"] == 0 and sc.planted_contaminated:
        failures.append("planted contaminated: no benchmark patterns or no documents to plant")
    if planted["duplicates"]["planted"] < sc.planted_duplicates:
        warnings.append("fewer kept documents than requested planted duplicates")
    if planted["clean"]["kept"] != planted["clean"]["planted"]:
        failures.append(
            f"planted clean: kept {planted['clean']['kept']} of {planted['clean']['planted']}"
        )
    if groups_in_both:
        failures.append(f"{groups_in_both} groups appear in both train and val")
    if docs_in_both:
        failures.append(f"{docs_in_both} documents appear in both train and val")
    for b, info in buckets.items():
        if info["kept_bytes"] and not info["val_bytes"]:
            warnings.append(f"bucket {b} has data but no validation documents")
        if not info["kept_bytes"]:
            warnings.append(f"bucket {b} has no completed data yet")
    for sid, st in stats.items():
        if st["skipped_incomplete"]:
            warnings.append(f"{sid}: skipped incomplete files {st['skipped_incomplete']}")

    report = {
        "config": str(config_path),
        "suite": sc.suite,
        "benchmark_patterns": len(patterns),
        "salt": sc.salt,
        "bytes_per_token_estimate": bpt,
        "val_tokens_per_bucket_target": sc.val_tokens_per_bucket,
        "sources": stats,
        "buckets": buckets,
        "leakage": {"groups_in_both": groups_in_both, "docs_in_both": docs_in_both},
        "planted": planted,
        "warnings": warnings,
        "failures": failures,
        "ok": not failures,
    }
    audit_path = Path(audit_path)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--fail-on-leakage", action="store_true")
    args = ap.parse_args(argv)
    report = run(args.config, args.audit)
    for b, info in report["buckets"].items():
        print(
            f"{b:16s} train≈{info['train_tokens_est'] / 1e6:9.1f}M tok  "
            f"val≈{info['val_tokens_est'] / 1e6:6.2f}M tok"
        )
    print(f"planted: {report['planted']}")
    print(f"leakage: {report['leakage']}")
    for w in report["warnings"]:
        print(f"warning: {w}")
    for f in report["failures"]:
        print(f"FAIL: {f}", file=sys.stderr)
    return 1 if (args.fail_on_leakage and not report["ok"]) else 0


if __name__ == "__main__":
    sys.exit(main())
