"""Causal self-attention with GQA, optional QK-norm and RoPE, computed with SDPA (SPEC §2.1).

No document masking (fast plan §2): rows are EOS-separated and attention is plain causal.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from cheme_slm.config import ModelConfig
from cheme_slm.model.layers import RMSNorm
from cheme_slm.model.rope import apply_rope

PastKV = tuple[torch.Tensor, torch.Tensor]  # k, v: [B, Hkv, T_past, D]


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, is_causal: bool) -> torch.Tensor:
    """SDPA over q [B,H,Tq,D] and k/v [B,Hkv,Tk,D] with H % Hkv == 0 (GQA by key/value sharing).

    `is_causal=True` is only correct when Tq == Tk (prefill). For a decode step over a cache
    (Tq == 1, Tk > 1) every cached position is visible, so the caller passes is_causal=False.
    """
    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=True)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        d, hd = cfg.d_model, cfg.head_dim
        self.wq = nn.Linear(d, cfg.n_heads * hd, bias=False)
        self.wk = nn.Linear(d, cfg.n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(d, cfg.n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(cfg.n_heads * hd, d, bias=False)
        # QK-norm: learned RMSNorm of length head_dim, shared across heads, before RoPE.
        self.q_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(hd, cfg.norm_eps) if cfg.qk_norm else None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        past_kv: PastKV | None = None,
    ) -> tuple[torch.Tensor, PastKV]:
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin, positions)
        k = apply_rope(k, cos, sin, positions)
        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)
        if past_kv is None:
            y = attend(q, k, v, is_causal=True)
        elif t == 1:
            y = attend(q, k, v, is_causal=False)
        else:
            # Chunked decode over a cache: explicit mask with the cache offset.
            tk = k.shape[2]
            offset = tk - t
            mask = torch.ones(t, tk, dtype=torch.bool, device=x.device).tril(diagonal=offset)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        y = y.transpose(1, 2).reshape(b, t, self.n_heads * self.head_dim)
        return self.wo(y), (k, v)
