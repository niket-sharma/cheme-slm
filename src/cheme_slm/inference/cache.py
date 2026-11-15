"""Per-layer KV cache for incremental decoding."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

from cheme_slm.model.attention import PastKV


@dataclass
class KVCache:
    layers: list[PastKV] = field(default_factory=list)

    @property
    def length(self) -> int:
        return 0 if not self.layers else int(self.layers[0][0].shape[2])

    @property
    def batch_size(self) -> int:
        return 0 if not self.layers else int(self.layers[0][0].shape[0])

    def update(self, new_layers: list[PastKV]) -> None:
        self.layers = new_layers

    def select_rows(self, keep: torch.Tensor) -> None:
        self.layers = [(k[keep], v[keep]) for k, v in self.layers]
