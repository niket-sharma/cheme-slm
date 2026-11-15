"""Loader protocol the trainer consumes, plus a deterministic synthetic loader for tests and
the overfit mode. The real shard loader (F3-04) implements the same protocol."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any, Protocol

import torch

from cheme_slm.contracts import IGNORE_INDEX, LOADER_STATE_VERSION, LoaderState

Batch = dict[str, torch.Tensor]


class BatchLoader(Protocol):
    def next_batch(self, phase: str) -> Batch: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...


class SyntheticLoader:
    """Rows are generated from their sample id alone, so position == next_sample_id and resume is
    exact by construction. `valid_fraction` < 1 pads tails to exercise valid-token accounting."""

    def __init__(
        self,
        vocab_size: int,
        seq_len: int,
        micro_batch_size: int,
        seed: int,
        valid_fraction: float = 1.0,
    ):
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.micro_batch_size = micro_batch_size
        self.seed = seed
        self.valid_fraction = valid_fraction
        self.next_sample_id = 0
        self.consumed_valid_tokens = 0

    def _row(self, sample_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + sample_id)
        ids = torch.randint(0, self.vocab_size, (self.seq_len + 1,), generator=g)
        x, y = ids[:-1].clone(), ids[1:].clone()
        if self.valid_fraction < 1.0:
            n_valid = max(1, int(self.seq_len * self.valid_fraction))
            if sample_id % 2:  # uneven: odd rows are shorter
                n_valid = max(1, n_valid // 2)
            y[n_valid:] = IGNORE_INDEX
        return x, y

    def next_batch(self, phase: str = "ab") -> Batch:
        rows = [self._row(self.next_sample_id + i) for i in range(self.micro_batch_size)]
        sample_ids = torch.arange(self.next_sample_id, self.next_sample_id + self.micro_batch_size)
        self.next_sample_id += self.micro_batch_size
        x = torch.stack([r[0] for r in rows])
        y = torch.stack([r[1] for r in rows])
        valid = y != IGNORE_INDEX
        self.consumed_valid_tokens += int(valid.sum())
        return {"input_ids": x, "targets": y, "valid_mask": valid, "sample_ids": sample_ids}

    def state_dict(self) -> dict[str, Any]:
        return LoaderState(
            version=LOADER_STATE_VERSION,
            phase="ab",
            consumed_valid_tokens=self.consumed_valid_tokens,
            next_sample_id=self.next_sample_id,
            positions={},
            rng_state=[],
        ).to_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        st = LoaderState.from_dict(state)
        self.next_sample_id = st.next_sample_id
        self.consumed_valid_tokens = st.consumed_valid_tokens


class FixedBatchLoader:
    """Yields the same batch forever (overfit mode)."""

    def __init__(self, batch: Batch):
        self.batch = batch
        self.n = 0

    def next_batch(self, phase: str = "ab") -> Batch:
        self.n += 1
        return {k: v.clone() for k, v in self.batch.items()}

    def state_dict(self) -> dict[str, Any]:
        return {"version": LOADER_STATE_VERSION, "n": self.n}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.n = state["n"]


def batches(loader: BatchLoader, phase: str) -> Iterator[Batch]:
    while True:
        yield loader.next_batch(phase)
