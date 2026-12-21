"""Pre-norm decoder-only transformer with tied embeddings (SPEC §2.1–2.2)."""

from __future__ import annotations

import torch
from torch import nn

from cheme_slm.config import ModelConfig
from cheme_slm.model.attention import CausalSelfAttention, PastKV
from cheme_slm.model.init import init_weights
from cheme_slm.model.layers import RMSNorm, SwiGLU
from cheme_slm.model.rope import rope_cache


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm_attn = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = CausalSelfAttention(cfg)
        self.norm_ffn = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn = SwiGLU(cfg.d_model, cfg.ffn_hidden)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
        past_kv: PastKV | None = None,
    ) -> tuple[torch.Tensor, PastKV]:
        a, kv = self.attn(self.norm_attn(x), cos, sin, positions=positions, past_kv=past_kv)
        x = x + a
        x = x + self.ffn(self.norm_ffn(x))
        return x, kv


class Decoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm_final = RMSNorm(cfg.d_model, cfg.norm_eps)
        if cfg.tie_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        cos, sin = rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        init_weights(self, cfg)
        # torch.compile'd views of the blocks, used only in training mode (see compile_blocks).
        # A plain list, so they are not registered submodules and state_dict keys never change.
        self._compiled_blocks: list[nn.Module] | None = None

    def compile_blocks(self, **compile_kwargs) -> None:
        """Compile each block for training forwards. Parameters are shared with the eager
        blocks, so checkpoints are unaffected; eval mode (held-out CE, fingerprint, generation)
        keeps the eager path."""
        self._compiled_blocks = [torch.compile(b, **compile_kwargs) for b in self.blocks]

    @property
    def output_weight(self) -> torch.Tensor:
        """The matrix used for logits; the embedding matrix itself when tied."""
        return self.embed.weight if self.lm_head is None else self.lm_head.weight

    def hidden_states(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        past_kvs: list[PastKV] | None = None,
    ) -> tuple[torch.Tensor, list[PastKV]]:
        """Final-norm hidden states [B, T, d] and the updated per-layer KV.

        `start_pos` is the absolute position of input_ids[:, 0]; with a cache it must equal the
        cached length so RoPE sees the true positions.
        """
        b, t = input_ids.shape
        if start_pos + t > self.cfg.max_seq_len:
            raise ValueError(
                f"sequence of {start_pos + t} exceeds max_seq_len {self.cfg.max_seq_len}"
            )
        positions = torch.arange(start_pos, start_pos + t, device=input_ids.device)
        if past_kvs is not None and past_kvs[0][0].shape[2] != start_pos:
            raise ValueError("start_pos must equal the cached length")
        x = self.embed(input_ids)
        new_kvs: list[PastKV] = []
        use_compiled = self._compiled_blocks is not None and self.training and past_kvs is None
        blocks = self._compiled_blocks if use_compiled else self.blocks
        for i, block in enumerate(blocks):
            x, kv = block(
                x,
                self.rope_cos,
                self.rope_sin,
                positions=positions,
                past_kv=None if past_kvs is None else past_kvs[i],
            )
            new_kvs.append(kv)
        return self.norm_final(x), new_kvs

    def logits_from_hidden(self, h: torch.Tensor) -> torch.Tensor:
        return nn.functional.linear(h, self.output_weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        start_pos: int = 0,
        past_kvs: list[PastKV] | None = None,
    ) -> tuple[torch.Tensor, list[PastKV]]:
        """Logits [B, T, vocab] (model dtype) and updated KV."""
        h, kvs = self.hidden_states(input_ids, start_pos=start_pos, past_kvs=past_kvs)
        return self.logits_from_hidden(h), kvs

    def num_unique_params(self) -> int:
        seen: set[int] = set()
        total = 0
        for p in self.parameters():
            key = p.untyped_storage().data_ptr() if p.device.type != "meta" else id(p)
            if key in seen:
                continue
            seen.add(key)
            total += p.numel()
        return total
