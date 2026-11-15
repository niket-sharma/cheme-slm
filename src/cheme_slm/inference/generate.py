"""Autoregressive generation with a KV cache (F2-03).

Stops per row at `eos_id` or when `max_new_tokens` is reached, and always before the model's
context limit. Finished rows are padded with `eos_id`.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from cheme_slm.inference.cache import KVCache
from cheme_slm.inference.sampling import sample_next
from cheme_slm.model.decoder import Decoder


@dataclass(frozen=True)
class GenerationConfig:
    max_new_tokens: int
    eos_id: int | None
    temperature: float = 0.0
    top_k: int | None = None
    top_p: float | None = None


@torch.no_grad()
def generate(
    model: Decoder,
    input_ids: torch.Tensor,
    gen: GenerationConfig,
    *,
    generator: torch.Generator | None = None,
    use_cache: bool = True,
) -> torch.Tensor:
    """input_ids [B, T0] -> new tokens [B, n] with n <= max_new_tokens (eos-padded)."""
    model.eval()
    b, t0 = input_ids.shape
    if t0 == 0:
        raise ValueError("prompt must have at least one token")
    max_total = model.cfg.max_seq_len
    budget = min(gen.max_new_tokens, max_total - t0)
    if budget <= 0:
        return input_ids.new_zeros((b, 0))
    device = input_ids.device
    finished = torch.zeros(b, dtype=torch.bool, device=device)
    out: list[torch.Tensor] = []
    cache = KVCache()
    seq = input_ids
    if use_cache:
        logits, kvs = model(seq)
        cache.update(kvs)
    else:
        logits, _ = model(seq)
    for _ in range(budget):
        nxt = sample_next(
            logits[:, -1],
            temperature=gen.temperature,
            top_k=gen.top_k,
            top_p=gen.top_p,
            generator=generator,
        )
        if gen.eos_id is not None:
            nxt = torch.where(finished, torch.full_like(nxt, gen.eos_id), nxt)
            finished = finished | (nxt == gen.eos_id)
        out.append(nxt)
        if bool(finished.all()):
            break
        step = nxt[:, None]
        if use_cache:
            logits, kvs = model(step, start_pos=cache.length, past_kvs=cache.layers)
            cache.update(kvs)
        else:
            seq = torch.cat((seq, step), dim=1)
            logits, _ = model(seq)
    return torch.stack(out, dim=1)
