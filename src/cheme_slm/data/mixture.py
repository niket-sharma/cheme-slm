"""Bucket mixture: which bucket each training row comes from, and expected data repetition.

Every row is a full `seq_len` window of valid tokens from one bucket, so weighting rows is the
same as weighting valid tokens. The bucket for row ``k`` is a pure function of
``(seed, k, phase weights)``. That needs no state to resume, and the realised proportions
converge to the weights (about ±0.1% of rows over a T1 run).

    uv run python -m cheme_slm.data.mixture --config configs/t1_50m.yaml

prints the expected number of passes over each bucket's unique train tokens for a run config,
using the shard manifest's token counts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping
from pathlib import Path

from cheme_slm.contracts import ShardManifest


def bucket_for_row(sample_id: int, weights: Mapping[str, float], seed: int) -> str:
    h = hashlib.blake2b(f"{seed}:{sample_id}".encode(), digest_size=8).digest()
    u = int.from_bytes(h, "big") / 2**64 * sum(weights.values())
    acc = 0.0
    chosen = None
    for bucket in sorted(weights):
        w = weights[bucket]
        if w <= 0:
            continue
        acc += w
        chosen = bucket
        if u < acc:
            return bucket
    if chosen is None:
        raise ValueError("mixture has no bucket with positive weight")
    return chosen  # rounding at the top end


def expected_passes(
    train_tokens: Mapping[str, int],
    mixture: Mapping[str, Mapping[str, float]],
    decay_start_tokens: int,
    total_tokens: int,
) -> dict[str, float]:
    """Consumed tokens per bucket divided by its unique train tokens (phase ab, then c)."""
    out = {}
    for b in mixture["ab"]:
        used = mixture["ab"][b] * decay_start_tokens
        used += mixture["c"][b] * (total_tokens - decay_start_tokens)
        have = train_tokens.get(b, 0)
        out[b] = float("inf") if used and not have else (used / have if have else 0.0)
    return out


def train_tokens_by_bucket(manifest: ShardManifest) -> dict[str, int]:
    out: dict[str, int] = {}
    for s in manifest.shards:
        if s.split == "train":
            out[s.bucket] = out.get(s.bucket, 0) + s.n_tokens
    return out


def main(argv: list[str] | None = None) -> int:
    from cheme_slm.config import load_config

    ap = argparse.ArgumentParser(description="Expected passes per bucket for a run config")
    ap.add_argument("--config", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    manifest_path = Path(cfg.data.shards_dir) / "manifest.json"
    m = ShardManifest.from_dict(json.loads(manifest_path.read_text()))
    have = train_tokens_by_bucket(m)
    passes = expected_passes(
        have, cfg.data.mixture, cfg.schedule.decay_start_tokens, cfg.schedule.total_tokens
    )
    print(f"{'bucket':16s} {'unique train':>14s} {'ab':>6s} {'c':>6s} {'passes':>7s}")
    for b, p in passes.items():
        print(f"{b:16s} {have.get(b, 0) / 1e6:12.1f}M {cfg.data.mixture['ab'][b]:6.2f} "
              f"{cfg.data.mixture['c'][b]:6.2f} {p:7.2f}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
