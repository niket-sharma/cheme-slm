"""Validate a benchmark suite directory (F1-01, F1-03).

    uv run python -m cheme_slm.evaluation.validate evaluation/cheme
    uv run python -m cheme_slm.evaluation.validate evaluation/cheme \
        --min-items 120 --min-families 15 --require-reviewed

The suite directory holds `dev.jsonl`, `test.jsonl` and `manifest.yaml`. The manifest sets the
suite's own floors (`min_items`, `min_families`); command-line flags can only raise them.

Checks: every item parses; ids are unique; each item's `split` matches its file; **no family
appears in both dev and test**; both splits are non-empty; item and family counts meet the
floors; with `--require-reviewed`, every item is reviewed and names a reviewer.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from cheme_slm.evaluation.schema import SPLITS, Item, ItemError, load_items


@dataclass
class Report:
    items: int = 0
    families: int = 0
    per_split: dict[str, int] = field(default_factory=dict)
    per_category: dict[str, int] = field(default_factory=dict)
    per_answer_type: dict[str, int] = field(default_factory=dict)
    unreviewed: int = 0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def load_suite(suite: Path) -> dict[str, list[Item]]:
    out = {}
    for split in SPLITS:
        path = suite / f"{split}.jsonl"
        if not path.exists():
            raise ItemError(f"{path}: missing")
        out[split] = load_items(path)
    return out


def load_manifest(suite: Path) -> dict:
    path = suite / "manifest.yaml"
    if not path.exists():
        raise ItemError(f"{path}: missing")
    raw = yaml.safe_load(path.read_text()) or {}
    for key in ("name", "version", "min_items", "min_families"):
        if key not in raw:
            raise ItemError(f"{path}: missing key {key!r}")
    return raw


def validate_suite(
    suite: Path,
    min_items: int | None = None,
    min_families: int | None = None,
    require_reviewed: bool = False,
) -> Report:
    rep = Report()
    try:
        manifest = load_manifest(suite)
        splits = load_suite(suite)
    except ItemError as e:
        rep.errors.append(str(e))
        return rep
    floor_items = max(manifest["min_items"], min_items or 0)
    floor_families = max(manifest["min_families"], min_families or 0)

    all_items = [it for items in splits.values() for it in items]
    rep.items = len(all_items)
    rep.per_split = {s: len(v) for s, v in splits.items()}
    rep.per_category = dict(Counter(it.category for it in all_items))
    rep.per_answer_type = dict(Counter(type(it.answer).__name__ for it in all_items))
    rep.unreviewed = sum(not it.reviewed for it in all_items)

    dup = [i for i, c in Counter(it.id for it in all_items).items() if c > 1]
    if dup:
        rep.errors.append(f"duplicate item ids: {sorted(dup)}")
    for split, items in splits.items():
        if not items:
            rep.errors.append(f"{split}.jsonl is empty")
        for it in items:
            if it.split != split:
                rep.errors.append(f"{it.id}: split {it.split!r} but stored in {split}.jsonl")
    fam = {s: {it.family for it in v} for s, v in splits.items()}
    shared = fam["dev"] & fam["test"]
    if shared:
        rep.errors.append(f"families in both dev and test: {sorted(shared)}")
    rep.families = len(fam["dev"] | fam["test"])

    if rep.items < floor_items:
        rep.errors.append(f"{rep.items} items < required {floor_items}")
    if rep.families < floor_families:
        rep.errors.append(f"{rep.families} families < required {floor_families}")
    if require_reviewed and rep.unreviewed:
        rep.errors.append(f"{rep.unreviewed} items are not reviewed")
    return rep


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("suite", type=Path)
    ap.add_argument("--min-items", type=int)
    ap.add_argument("--min-families", type=int)
    ap.add_argument("--require-reviewed", action="store_true")
    args = ap.parse_args(argv)
    rep = validate_suite(args.suite, args.min_items, args.min_families, args.require_reviewed)
    print(
        f"{args.suite}: {rep.items} items, {rep.families} families, splits {rep.per_split}, "
        f"answers {rep.per_answer_type}, unreviewed {rep.unreviewed}"
    )
    print(f"categories: {dict(sorted(rep.per_category.items()))}")
    for e in rep.errors:
        print(f"ERROR: {e}", file=sys.stderr)
    if rep.unreviewed and not args.require_reviewed:
        print(f"note: {rep.unreviewed} items await human review (reviewed: false)")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    sys.exit(main())
