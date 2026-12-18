"""Held-out evaluation: per-bucket cross-entropy from sums and counts (SPEC §7.1).

Plain CE only (no z-loss), computed in eval mode under the same autocast as training. Each
bucket's CE is ``sum(token CE) / n_tokens`` over the first ``rows_per_bucket`` rows of its
validation stream, so repeated evaluations of one model see exactly the same tokens.
"""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch import nn

from cheme_slm.data.loader import ShardLoader
from cheme_slm.model.loss import lm_loss_sums


@torch.no_grad()
def evaluate_buckets(
    model: nn.Module,
    val: ShardLoader,
    rows_per_bucket: int,
    micro_batch_size: int,
    device: torch.device,
    chunk_size: int | None = None,
) -> dict[str, dict[str, float]]:
    was_training = model.training
    model.eval()
    out: dict[str, dict[str, float]] = {}
    try:
        for bucket in sorted(val.streams):
            ce_sum, n = 0.0, 0
            for b in val.eval_batches(bucket, micro_batch_size, max_rows=rows_per_bucket):
                ids = b["input_ids"].to(device)
                tg = b["targets"].to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    hidden, _ = model.hidden_states(ids)
                sums = lm_loss_sums(hidden, model.output_weight, tg, z_coef=0.0,
                                    chunk_size=chunk_size)  # fmt: skip
                ce_sum += float(sums.ce_sum)
                n += int(b["valid_mask"].sum())
            out[bucket] = {"ce": ce_sum / n if n else float("nan"), "tokens": n}
    finally:
        model.train(was_training)
    return out


def weighted_ce(
    per_bucket: Mapping[str, Mapping[str, float]], weights: Mapping[str, float]
) -> float:
    """Mixture-weighted mean of per-bucket CE (buckets with zero weight are ignored)."""
    total = sum(w for b, w in weights.items() if w > 0 and b in per_bucket)
    return (
        sum(per_bucket[b]["ce"] * w for b, w in weights.items() if w > 0 and b in per_bucket)
        / total
    )
