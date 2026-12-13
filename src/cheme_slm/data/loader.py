"""Shard loader: EOS-packed rows, bucket mixing by valid-token weight, exact resume (F3-04).

Implements the trainer's `BatchLoader` protocol (`train/data_iter.py`) and the contracts in
`contracts.py`. Each bucket is one token stream: its shards concatenated in manifest order,
with documents already shuffled and EOS-terminated by `shards.build`. A row takes
``seq_len + 1`` consecutive tokens from one bucket's stream; inputs are the first ``seq_len``
tokens and targets the next ``seq_len`` (shifted once). No row is padded, so every target is
valid.

**Row order.** Reading a stream front to back would let one long document (a 30k-token patent)
fill many consecutive rows of an update. Each stream is therefore cut into ``row_cursors``
equal segments and rows are taken from the segments in turn: row ``r`` of a pass reads segment
``r % C`` at row ``r // C``. Every token in the segments is a target exactly once per pass
(the tail after the last full segment row, under ``C * seq_len`` tokens, is skipped), and the
next row's position maps back to ``r``, so the contract's single ``{shard, doc, token}`` per
bucket is still the full resume state. After a pass the order repeats.

The bucket of row ``k`` comes from `mixture.bucket_for_row`, a pure function of the sample id
and the phase's weights. The trainer passes the phase (`schedule.phase_at`), so the phase
switch happens at the configured token count. The resume state is the contract `LoaderState`:
counters plus each bucket's next position as ``{shard, doc, token}``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from cheme_slm.contracts import (
    LOADER_STATE_VERSION,
    SHARD_DTYPE,
    LoaderState,
    ShardManifest,
    tokenizer_hash,
)
from cheme_slm.data.mixture import bucket_for_row
from cheme_slm.data.shards import open_shard, sha256_file


class _Stream:
    """One bucket's shards as a single wrap-around token stream."""

    def __init__(self, shards: list[tuple[np.ndarray, np.ndarray]]):
        self.toks = [t for t, _ in shards]
        self.offs = [o for _, o in shards]
        sizes = np.array([len(t) for t in self.toks], dtype=np.int64)
        self.starts = np.concatenate([[0], np.cumsum(sizes)])
        self.total = int(self.starts[-1])

    def set_layout(self, seq_len: int, cursors: int) -> None:
        rows_total = (self.total - 1) // seq_len
        self.seq_len = seq_len
        self.cursors = max(1, min(cursors, rows_total))
        self.rows_per_segment = rows_total // self.cursors
        self.segment = self.rows_per_segment * seq_len
        self.rows_per_pass = self.cursors * self.rows_per_segment

    def row_pos(self, r: int) -> int:
        r %= self.rows_per_pass
        return (r % self.cursors) * self.segment + (r // self.cursors) * self.seq_len

    def pos_to_row(self, pos: int) -> int:
        c, rem = divmod(pos, self.segment)
        k, off = divmod(rem, self.seq_len)
        if off or c >= self.cursors:
            raise ValueError(f"stream offset {pos} is not the start of a row")
        return k * self.cursors + c

    def read(self, pos: int, n: int) -> np.ndarray:
        out = np.empty(n, dtype=np.int64)
        filled = 0
        while filled < n:
            pos %= self.total
            i = int(np.searchsorted(self.starts, pos, side="right") - 1)
            local = pos - int(self.starts[i])
            take = min(n - filled, len(self.toks[i]) - local)
            out[filled : filled + take] = self.toks[i][local : local + take]
            filled += take
            pos += take
        return out

    def to_position(self, pos: int) -> dict[str, int]:
        i = int(np.searchsorted(self.starts, pos, side="right") - 1)
        local = pos - int(self.starts[i])
        doc = int(np.searchsorted(self.offs[i], local, side="right") - 1)
        return {"shard": i, "doc": doc, "token": local - int(self.offs[i][doc])}

    def from_position(self, p: Mapping[str, int]) -> int:
        i, doc, tok = int(p["shard"]), int(p["doc"]), int(p["token"])
        if not (0 <= i < len(self.toks)) or not (0 <= doc < len(self.offs[i]) - 1):
            raise ValueError(f"position {dict(p)} is outside the shards")
        pos = int(self.starts[i]) + int(self.offs[i][doc]) + tok
        if not int(self.offs[i][doc]) + tok < int(self.offs[i][doc + 1]):
            raise ValueError(f"position {dict(p)} is past the end of its document")
        return pos


def load_manifest(shards_dir: Path) -> ShardManifest:
    path = Path(shards_dir) / "manifest.json"
    if not path.exists():
        raise ValueError(f"{path}: missing; build shards first")
    return ShardManifest.from_dict(json.loads(path.read_text()))


class ShardLoader:
    def __init__(
        self,
        shards_dir: str | Path,
        tokenizer_dir: str | Path,
        split: str,
        seq_len: int,
        micro_batch_size: int,
        mixture: Mapping[str, Mapping[str, float]],
        seed: int,
        row_cursors: int,
        verify_checksums: bool = False,
    ):
        self.root = Path(shards_dir)
        self.manifest = load_manifest(self.root)
        self.manifest.check_tokenizer(tokenizer_hash(tokenizer_dir))
        if self.manifest.dtype != SHARD_DTYPE:
            raise ValueError(f"shard dtype {self.manifest.dtype} != {SHARD_DTYPE}")
        self.split = split
        self.seq_len = seq_len
        self.micro_batch_size = micro_batch_size
        self.mixture = {p: dict(w) for p, w in mixture.items()}
        self.seed = seed
        self.eos_id = self.manifest.eos_id

        needed = sorted({b for w in self.mixture.values() for b, v in w.items() if v > 0})
        self.streams: dict[str, _Stream] = {}
        for b in needed:
            infos = [s for s in self.manifest.shards if s.bucket == b and s.split == split]
            if not infos:
                raise ValueError(f"bucket {b!r} has weight but no {split} shards")
            opened = []
            for s in infos:
                path = self.root / s.path
                if path.stat().st_size != 2 * s.n_tokens:
                    raise ValueError(f"{path}: size {path.stat().st_size} != 2*{s.n_tokens}")
                toks, offs = open_shard(self.root, s)
                if len(offs) != s.n_docs + 1 or offs[-1] != s.n_tokens:
                    raise ValueError(f"{path}: offsets do not match the manifest")
                if verify_checksums and sha256_file(path) != s.sha256:
                    raise ValueError(f"{path}: sha256 mismatch")
                opened.append((toks, offs))
            self.streams[b] = _Stream(opened)
            if self.streams[b].total <= seq_len:
                raise ValueError(f"bucket {b!r} has too few tokens for one row")
            self.streams[b].set_layout(seq_len, row_cursors)

        self.row = dict.fromkeys(self.streams, 0)  # next row index within the current pass
        self._advanced = dict.fromkeys(self.streams, 0)
        self.next_sample_id = 0
        self.consumed_valid_tokens = 0
        self.phase = "ab"

    # --- training rows ---------------------------------------------------------------------

    def _row(self, bucket: str) -> tuple[np.ndarray, np.ndarray]:
        s = self.streams[bucket]
        t = s.read(s.row_pos(self.row[bucket]), self.seq_len + 1)
        self.row[bucket] = (self.row[bucket] + 1) % s.rows_per_pass
        self._advanced[bucket] += self.seq_len
        return t[:-1], t[1:]

    def next_batch(self, phase: str) -> dict[str, torch.Tensor]:
        if phase not in self.mixture:
            raise ValueError(f"unknown phase {phase!r}")
        self.phase = phase
        xs, ys = [], []
        for i in range(self.micro_batch_size):
            b = bucket_for_row(self.next_sample_id + i, self.mixture[phase], self.seed)
            x, y = self._row(b)
            xs.append(x)
            ys.append(y)
        ids = torch.arange(self.next_sample_id, self.next_sample_id + self.micro_batch_size)
        self.next_sample_id += self.micro_batch_size
        x = torch.from_numpy(np.stack(xs))
        y = torch.from_numpy(np.stack(ys))
        valid = torch.ones_like(y, dtype=torch.bool)
        self.consumed_valid_tokens += int(valid.sum())
        return {"input_ids": x, "targets": y, "valid_mask": valid, "sample_ids": ids}

    # --- evaluation rows -------------------------------------------------------------------

    def eval_batches(
        self, bucket: str, micro_batch_size: int, max_rows: int | None = None
    ) -> Iterator[dict[str, torch.Tensor]]:
        """Consecutive non-overlapping-target rows from the start of a bucket, no wrapping."""
        s = self.streams[bucket]
        n_rows = (s.total - 1) // self.seq_len
        if max_rows is not None:
            n_rows = min(n_rows, max_rows)
        for start in range(0, n_rows, micro_batch_size):
            rows = range(start, min(n_rows, start + micro_batch_size))
            t = np.stack([s.read(r * self.seq_len, self.seq_len + 1) for r in rows])
            x, y = torch.from_numpy(t[:, :-1]), torch.from_numpy(t[:, 1:])
            yield {
                "input_ids": x,
                "targets": y,
                "valid_mask": torch.ones_like(y, dtype=torch.bool),
                "sample_ids": torch.tensor(list(rows), dtype=torch.int64),
            }

    # --- accounting ------------------------------------------------------------------------

    def bucket_tokens(self, bucket: str) -> int:
        return self.streams[bucket].total

    def passes(self, bucket: str) -> float:
        """Passes over a bucket since this loader was created (not restored on resume)."""
        return self._advanced[bucket] / self.streams[bucket].total

    # --- resume ----------------------------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return LoaderState(
            version=LOADER_STATE_VERSION,
            phase=self.phase,
            consumed_valid_tokens=self.consumed_valid_tokens,
            next_sample_id=self.next_sample_id,
            positions={
                b: self.streams[b].to_position(self.streams[b].row_pos(r))
                for b, r in self.row.items()
            },
            rng_state=[],
        ).to_dict()

    def load_state_dict(self, state: dict[str, Any]) -> None:
        st = LoaderState.from_dict(state)
        if set(st.positions) != set(self.streams):
            raise ValueError(
                f"state buckets {sorted(st.positions)} != loader buckets {sorted(self.streams)}"
            )
        self.row = {
            b: self.streams[b].pos_to_row(self.streams[b].from_position(p))
            for b, p in st.positions.items()
        }
        self.next_sample_id = st.next_sample_id
        self.consumed_valid_tokens = st.consumed_valid_tokens
        self.phase = st.phase
