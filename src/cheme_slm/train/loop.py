"""The training loop (F2-02).

One *update* = enough micro-batches to reach `tokens_per_update` valid target tokens. All
micro-batches of an update are collected first so the loss can be divided by the exact number of
valid tokens across the update; then each micro-batch does forward/backward with that divisor.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn

from cheme_slm.config import Config
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.contracts import validate_batch
from cheme_slm.model.loss import lm_loss_sums
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.data_iter import Batch, BatchLoader
from cheme_slm.train.metrics import MetricsLogger
from cheme_slm.train.optim import build_optimizer, set_lr
from cheme_slm.train.schedule import lr_at, phase_at


@dataclass
class TrainState:
    updates: int = 0
    consumed_valid_tokens: int = 0
    # Trace for the resume test: per update (sample_ids, n_valid, lr).
    trace: list[tuple[list[int], int, float]] = field(default_factory=list)


@dataclass
class Limits:
    max_updates: int | None = None
    max_minutes: float | None = None
    max_tokens: int | None = None


class Trainer:
    def __init__(
        self,
        cfg: Config,
        model: nn.Module,
        loader: BatchLoader,
        *,
        device: torch.device,
        run_dir: Path | None,
        provenance: dict[str, Any] | None = None,
        limits: Limits | None = None,
        chunk_size: int | None = None,
        constant_lr: float | None = None,
        keep_trace: bool = False,
        echo: bool = True,
        on_eval: Callable[[Trainer], None] | None = None,
    ):
        if cfg.batch.micro_batch_size is None:
            raise ValueError(
                "batch.micro_batch_size is null: run F4-01 and record it in the config"
            )
        self.cfg = cfg
        self.model = model.to(device)
        self.loader = loader
        self.device = device
        self.run_dir = run_dir
        self.provenance = provenance or {}
        self.limits = limits or Limits()
        self.chunk_size = chunk_size
        self.constant_lr = constant_lr
        self.keep_trace = keep_trace
        # Called after the update that crosses each multiple of run.eval_interval_tokens and
        # after the last update, before that update's checkpoint is written.
        self.on_eval = on_eval
        self.state = TrainState()
        self.opt = build_optimizer(self.model, cfg.optim, lr=self.current_lr())
        self.metrics = MetricsLogger(run_dir, echo=echo)
        self.use_autocast = device.type == "cuda"
        if cfg.run.compile and device.type == "cuda":
            self.model.compile_blocks()
        self._last_ckpt_time = time.time()
        self._t_start = time.time()
        self.last_ce: float | None = None

    # --- schedule ---------------------------------------------------------------------------

    def current_lr(self) -> float:
        if self.constant_lr is not None:
            return self.constant_lr
        return lr_at(self.state.consumed_valid_tokens, self.cfg.schedule)

    def current_phase(self) -> str:
        return phase_at(self.state.consumed_valid_tokens, self.cfg.schedule)

    # --- one update -------------------------------------------------------------------------

    def collect_update(self) -> tuple[list[Batch], int]:
        """Pull micro-batches until the update holds >= tokens_per_update valid tokens."""
        phase = self.current_phase()
        mbs: list[Batch] = []
        n_valid = 0
        while n_valid < self.cfg.batch.tokens_per_update:
            b = self.loader.next_batch(phase)
            validate_batch(b, self.cfg.batch.seq_len)
            mbs.append(b)
            n_valid += int(b["valid_mask"].sum())
        if n_valid == 0:
            raise RuntimeError("an update with zero valid tokens")
        return mbs, n_valid

    def accumulate(self, mbs: list[Batch], n_valid: int) -> tuple[float, float]:
        """Backward over all micro-batches with loss divided by the update's valid-token count.

        Returns (mean CE, mean z) over the valid tokens of the update. The sums stay on the
        device until the end, so the CPU never waits for the GPU inside the loop.
        `run.fp32_matmul_precision` applies here only, and is restored afterwards.
        """
        ce_sum = torch.zeros((), device=self.device)
        z_sum = torch.zeros((), device=self.device)
        prev = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(self.cfg.run.fp32_matmul_precision)
        try:
            for b in mbs:
                ids = b["input_ids"].to(self.device, non_blocking=True)
                tg = b["targets"].to(self.device, non_blocking=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.use_autocast):
                    hidden, _ = self.model.hidden_states(ids)
                sums = lm_loss_sums(
                    hidden,
                    self.model.output_weight,
                    tg,
                    z_coef=self.cfg.optim.z_loss_coef,
                    chunk_size=self.chunk_size,
                    n_valid=int(b["valid_mask"].sum()),
                )
                (sums.total / n_valid).backward()
                ce_sum += sums.ce_sum
                z_sum += sums.z_sum
        finally:
            torch.set_float32_matmul_precision(prev)
        return float(ce_sum) / n_valid, float(z_sum) / n_valid

    def step(self) -> dict[str, Any]:
        mbs, n_valid = self.collect_update()
        lr = self.current_lr()
        set_lr(self.opt, lr)
        ce, z = self.accumulate(mbs, n_valid)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.cfg.optim.grad_clip
        )
        if not math.isfinite(ce):
            raise FloatingPointError(f"non-finite loss at update {self.state.updates}")
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.state.updates += 1
        self.state.consumed_valid_tokens += n_valid
        self.last_ce = ce
        if self.keep_trace:
            sample_ids = [int(s) for b in mbs for s in b["sample_ids"].tolist()]
            self.state.trace.append((sample_ids, n_valid, lr))
        return {
            "updates": self.state.updates,
            "consumed_valid_tokens": self.state.consumed_valid_tokens,
            "ce": ce,
            "z_loss": z,
            "lr": lr,
            "grad_norm": float(grad_norm),
            "n_valid": n_valid,
            "micro_batches": len(mbs),
        }

    # --- checkpoints ------------------------------------------------------------------------

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            K.MODEL: self.model.state_dict(),
            K.OPTIMIZER: self.opt.state_dict(),
            K.CONSUMED_VALID_TOKENS: self.state.consumed_valid_tokens,
            K.UPDATES: self.state.updates,
            K.LOADER_STATE: self.loader.state_dict(),
            K.RNG: ckpt.rng_state(),
            K.CONFIG: self.cfg,
            K.PROVENANCE: self.provenance,
        }

    def save_checkpoint(self) -> Path | None:
        if self.run_dir is None:
            return None
        path = ckpt.save(self.run_dir, self.checkpoint_state())
        self._last_ckpt_time = time.time()
        return path

    def load_checkpoint(self, state: dict[str, Any]) -> None:
        self.model.load_state_dict(state[K.MODEL])
        self.opt.load_state_dict(state[K.OPTIMIZER])
        self.state.updates = state[K.UPDATES]
        self.state.consumed_valid_tokens = state[K.CONSUMED_VALID_TOKENS]
        self.loader.load_state_dict(state[K.LOADER_STATE])
        ckpt.set_rng_state(state[K.RNG])

    # --- driver -----------------------------------------------------------------------------

    def should_stop(self) -> str | None:
        s, lim = self.state, self.limits
        if s.consumed_valid_tokens >= self.cfg.schedule.total_tokens:
            return "total_tokens"
        if lim.max_updates is not None and s.updates >= lim.max_updates:
            return "max_updates"
        if lim.max_tokens is not None and s.consumed_valid_tokens >= lim.max_tokens:
            return "max_tokens"
        if lim.max_minutes is not None and (time.time() - self._t_start) / 60 >= lim.max_minutes:
            return "max_minutes"
        return None

    def train(self) -> str:
        self.model.train()
        interval = self.cfg.run.eval_interval_tokens
        next_eval = (self.state.consumed_valid_tokens // interval + 1) * interval
        reason = self.should_stop()
        while reason is None:
            rec = self.step()
            if self.state.updates % self.cfg.run.log_interval_updates == 0:
                rec["tok_per_s"] = self.metrics.throughput(self.state.consumed_valid_tokens)
                self.metrics.log(rec)
            reason = self.should_stop()
            if self.on_eval is not None and (
                self.state.consumed_valid_tokens >= next_eval or reason == "total_tokens"
            ):
                self.on_eval(self)
                next_eval = (self.state.consumed_valid_tokens // interval + 1) * interval
            due = (
                time.time() - self._last_ckpt_time
            ) / 60 >= self.cfg.run.checkpoint_interval_minutes
            if self.run_dir is not None and (due or reason is not None):
                self.save_checkpoint()
        self.metrics.close()
        return reason
