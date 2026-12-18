"""Atomic checkpoints: temp file -> fsync -> rename -> update `latest` (SPEC §1.6).

Only the trainer calls `save`, and only at a completed optimizer-update boundary.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from cheme_slm.contracts import CheckpointKeys as K

LATEST = "latest"


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def save(run_dir: Path, state: dict[str, Any]) -> Path:
    missing = [k for k in K.ALL if k not in state]
    if missing:
        raise ValueError(f"checkpoint is missing keys {missing}")
    run_dir.mkdir(parents=True, exist_ok=True)
    name = f"step_{state[K.UPDATES]:08d}.pt"
    final = run_dir / name
    tmp = run_dir / (name + ".tmp")
    with open(tmp, "wb") as fh:
        torch.save(state, fh)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, final)
    _atomic_write_text(run_dir / LATEST, name)
    return final


def latest_path(run_dir: Path) -> Path | None:
    p = run_dir / LATEST
    if not p.exists():
        return None
    target = run_dir / p.read_text().strip()
    return target if target.exists() else None


def load(path: Path, map_location: str = "cpu") -> dict[str, Any]:
    state = torch.load(path, map_location=map_location, weights_only=False)
    missing = [k for k in K.ALL if k not in state]
    if missing:
        raise ValueError(f"checkpoint {path} is missing keys {missing}")
    return state


def rng_state() -> dict[str, Any]:
    out: dict[str, Any] = {"torch_cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        out["torch_cuda"] = torch.cuda.get_rng_state_all()
    return out


def set_rng_state(st: dict[str, Any]) -> None:
    # RNG states are CPU ByteTensors; load(map_location="cuda") moves them to the GPU.
    torch.set_rng_state(st["torch_cpu"].cpu())
    if "torch_cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["torch_cuda"]])
