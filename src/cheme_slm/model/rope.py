"""Rotary position embeddings, half-split ("rotate_half") layout.

For a head vector x of length D, pair (x[i], x[i + D/2]) is rotated by angle
pos * theta^(-2i/D). `positions` lets a KV-cache decode step use the true absolute positions.
"""

from __future__ import annotations

import torch


def rope_cache(
    max_seq_len: int, head_dim: int, theta: float, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns cos, sin of shape [max_seq_len, head_dim/2] in float32."""
    if head_dim % 2:
        raise ValueError("head_dim must be even")
    inv_freq = theta ** (
        -torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim
    )
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    ang = torch.outer(pos, inv_freq)
    return ang.cos(), ang.sin()


def apply_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, positions: torch.Tensor | None = None
) -> torch.Tensor:
    """x: [B, H, T, D]; cos/sin: [max_len, D/2]; positions: [T] absolute (default 0..T-1)."""
    t = x.shape[-2]
    if positions is None:
        c, s = cos[:t], sin[:t]
    else:
        c, s = cos[positions], sin[positions]
    c = c.to(x.dtype)[None, None]  # [1, 1, T, D/2]
    s = s.to(x.dtype)[None, None]
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * c - x2 * s, x1 * s + x2 * c), dim=-1)
