"""Interfaces where the model track (F2) and the data track (F3) meet.

Both tracks implement against this file, so neither depends on the other's code:
- the batch a loader yields and a trainer consumes (`BATCH_KEYS`, `validate_batch`);
- the loader state a checkpoint stores and restores (`LoaderState`);
- the shard manifest, including the tokenizer hash the loader must verify (`ShardManifest`);
- the top-level checkpoint keys (`CheckpointKeys`);
- the fixed special-token layout (`SPECIAL_TOKENS`), frozen with the tokenizer in F3-03.

Changing any of these is a cross-track change: stop and report (AGENTS.md §5).
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

# --- Batch -------------------------------------------------------------------------------------

# input_ids:  int64 [B, T]   token ids
# targets:    int64 [B, T]   next-token targets, already shifted; IGNORE_INDEX where not scored
# valid_mask: bool  [B, T]   True where targets count toward the loss (== targets != IGNORE_INDEX)
# sample_ids: int64 [B]      global, monotonically increasing row ids for resume checks
BATCH_KEYS = ("input_ids", "targets", "valid_mask", "sample_ids")
IGNORE_INDEX = -100

_INT_DTYPES = {"int64", "torch.int64"}
_BOOL_DTYPES = {"bool", "torch.bool"}


def validate_batch(batch: Mapping[str, Any], seq_len: int) -> None:
    """Check keys, shapes and dtypes of a batch. Works with torch tensors or numpy arrays."""
    missing = [k for k in BATCH_KEYS if k not in batch]
    extra = [k for k in batch if k not in BATCH_KEYS]
    if missing or extra:
        raise ValueError(f"batch keys: missing {missing}, unexpected {extra}")
    ids, tg, vm, sid = (batch[k] for k in BATCH_KEYS)
    b = ids.shape[0]
    for name, arr, shape in (
        ("input_ids", ids, (b, seq_len)),
        ("targets", tg, (b, seq_len)),
        ("valid_mask", vm, (b, seq_len)),
        ("sample_ids", sid, (b,)),
    ):
        if tuple(arr.shape) != shape:
            raise ValueError(f"{name}: shape {tuple(arr.shape)} != {shape}")
    for name, arr, ok in (
        ("input_ids", ids, _INT_DTYPES),
        ("targets", tg, _INT_DTYPES),
        ("sample_ids", sid, _INT_DTYPES),
        ("valid_mask", vm, _BOOL_DTYPES),
    ):
        if str(arr.dtype) not in ok:
            raise ValueError(f"{name}: dtype {arr.dtype} not in {sorted(ok)}")
    if bool(((tg != IGNORE_INDEX) != vm).any()):
        raise ValueError("valid_mask must equal (targets != IGNORE_INDEX)")


# --- Loader state --------------------------------------------------------------------------------


@dataclass
class LoaderState:
    """Exact loader position; restoring it must reproduce the same sample_ids sequence."""

    version: int
    phase: str  # "ab" or "c"
    consumed_valid_tokens: int
    next_sample_id: int
    # bucket -> {"shard": int, "doc": int, "token": int}: next unread position per bucket
    positions: dict[str, dict[str, int]]
    rng_state: list[int] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LoaderState:
        if d.get("version") != LOADER_STATE_VERSION:
            raise ValueError(f"loader state version {d.get('version')} != {LOADER_STATE_VERSION}")
        return cls(**dict(d))


LOADER_STATE_VERSION = 1


# --- Shards --------------------------------------------------------------------------------------

SHARD_DTYPE = "uint16"


@dataclass
class ShardInfo:
    path: str  # relative to the manifest
    bucket: str
    split: str  # "train" or "val"
    n_tokens: int
    n_docs: int
    sha256: str


@dataclass
class ShardManifest:
    version: int
    tokenizer_hash: str
    dtype: str
    eos_id: int
    shards: list[ShardInfo]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ShardManifest:
        if d.get("version") != MANIFEST_VERSION:
            raise ValueError(f"manifest version {d.get('version')} != {MANIFEST_VERSION}")
        shards = [ShardInfo(**s) for s in d["shards"]]
        return cls(
            version=d["version"],
            tokenizer_hash=d["tokenizer_hash"],
            dtype=d["dtype"],
            eos_id=d["eos_id"],
            shards=shards,
        )

    def check_tokenizer(self, tokenizer_hash: str) -> None:
        if tokenizer_hash != self.tokenizer_hash:
            raise ValueError(
                f"tokenizer hash mismatch: shards {self.tokenizer_hash[:12]}… "
                f"vs tokenizer {tokenizer_hash[:12]}…"
            )


MANIFEST_VERSION = 1


def tokenizer_hash(tokenizer_dir: str | Path) -> str:
    """SHA-256 over every file in the tokenizer directory, in sorted relative-path order."""
    root = Path(tokenizer_dir)
    h = hashlib.sha256()
    for p in sorted(x for x in root.rglob("*") if x.is_file()):
        h.update(str(p.relative_to(root)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()


# --- Checkpoints ---------------------------------------------------------------------------------


class CheckpointKeys:
    MODEL = "model"
    OPTIMIZER = "optimizer"
    CONSUMED_VALID_TOKENS = "consumed_valid_tokens"
    UPDATES = "updates"
    LOADER_STATE = "loader_state"
    RNG = "rng"
    CONFIG = "config"
    PROVENANCE = "provenance"  # tokenizer_hash, manifest sha256, git commit, config sha256
    ALL = (
        MODEL,
        OPTIMIZER,
        CONSUMED_VALID_TOKENS,
        UPDATES,
        LOADER_STATE,
        RNG,
        CONFIG,
        PROVENANCE,
    )


# --- Special tokens ------------------------------------------------------------------------------

EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
N_RESERVED = 32

SPECIAL_TOKENS: tuple[str, ...] = (
    EOS_TOKEN,
    PAD_TOKEN,
    "<|eq|>",
    "<|/eq|>",
    "<|table|>",
    "<|/table|>",
    "<|unit|>",
    "<|/unit|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_result|>",
    "<|/tool_result|>",
    *(f"<|reserved_{i}|>" for i in range(N_RESERVED)),
)
