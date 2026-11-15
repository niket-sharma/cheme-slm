"""Initialization (SPEC §5.1): N(0, init_std) everywhere, residual output projections scaled
by 1/sqrt(2·n_layers), norm scales at 1."""

from __future__ import annotations

import math

import torch
from torch import nn

from cheme_slm.config import ModelConfig


@torch.no_grad()
def init_weights(model: nn.Module, cfg: ModelConfig) -> None:
    std = cfg.init_std
    resid_std = std / math.sqrt(2 * cfg.n_layers)
    for name, module in model.named_modules():
        if isinstance(module, nn.Embedding | nn.Linear):
            is_resid = name.endswith(("attn.wo", "ffn.w_down"))
            nn.init.normal_(module.weight, mean=0.0, std=resid_std if is_resid else std)
        elif hasattr(module, "weight") and module.__class__.__name__ == "RMSNorm":
            nn.init.ones_(module.weight)
