"""Language-model loss: cross-entropy plus z-loss, returned as *sums* over valid tokens.

Returning sums (not means) is what makes gradient accumulation correct: the trainer divides by
the number of valid target tokens across the whole update (SPEC §5.1), never by micro-batch.

Two paths with identical results:
- `standard`: materialize all logits (fp32), one cross-entropy call.
- `chunked`: logits for `chunk_size` positions at a time under activation checkpointing, so
  the full [B·T, V] fp32 logits tensor is never alive. Same math; parity-tested.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from cheme_slm.contracts import IGNORE_INDEX


@dataclass
class LossSums:
    total: torch.Tensor  # ce_sum + z_coef * z_sum, differentiable
    ce_sum: torch.Tensor  # detached, fp32
    z_sum: torch.Tensor  # detached, fp32 (sum of logsumexp^2)
    n_valid: int


def _ce_and_z_sums(
    hidden: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, z_coef: float
) -> torch.Tensor:
    """Returns a 3-vector [total_sum, ce_sum, z_sum] for a [N, d] slab of hidden states."""
    logits = F.linear(hidden, weight).float()
    valid = targets != IGNORE_INDEX
    lse = torch.logsumexp(logits, dim=-1)
    tgt = targets.clamp_min(0)
    picked = logits.gather(-1, tgt[:, None]).squeeze(-1)
    ce = (lse - picked) * valid
    z = lse.square() * valid
    ce_sum = ce.sum()
    z_sum = z.sum()
    total = ce_sum + z_coef * z_sum
    return torch.stack((total, ce_sum.detach(), z_sum.detach()))


def lm_loss_sums(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    z_coef: float,
    chunk_size: int | None = None,
    n_valid: int | None = None,
) -> LossSums:
    """hidden [B, T, d] (any float dtype), weight [V, d], targets [B, T] with IGNORE_INDEX.

    Pass `n_valid` when the caller already knows it (from the CPU batch), to skip a GPU sync.
    """
    h = hidden.reshape(-1, hidden.shape[-1])
    t = targets.reshape(-1)
    if n_valid is None:
        n_valid = int((t != IGNORE_INDEX).sum().item())
    if chunk_size is None or chunk_size >= h.shape[0]:
        sums = _ce_and_z_sums(h, weight, t, z_coef)
    else:
        acc = torch.zeros(3, device=h.device, dtype=torch.float32)
        for s in range(0, h.shape[0], chunk_size):
            hs, ts = h[s : s + chunk_size], t[s : s + chunk_size]
            if hs.requires_grad:
                part = checkpoint(_ce_and_z_sums, hs, weight, ts, z_coef, use_reentrant=False)
            else:
                part = _ce_and_z_sums(hs, weight, ts, z_coef)
            acc = acc + part
        sums = acc
    return LossSums(total=sums[0], ce_sum=sums[1].detach(), z_sum=sums[2].detach(), n_valid=n_valid)
