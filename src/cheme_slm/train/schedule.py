"""Learning rate as a pure function of consumed valid tokens: warmup -> stable -> 1-sqrt decay."""

from __future__ import annotations

import math

from cheme_slm.config import ScheduleConfig


def lr_at(tokens: int, s: ScheduleConfig) -> float:
    if tokens < 0:
        raise ValueError("tokens must be non-negative")
    if tokens < s.warmup_tokens:
        return s.peak_lr * (tokens + 1) / s.warmup_tokens  # never exactly 0 at the first update
    if tokens < s.decay_start_tokens:
        return s.peak_lr
    span = s.total_tokens - s.decay_start_tokens
    if span <= 0 or tokens >= s.total_tokens:
        return s.min_lr
    frac = (tokens - s.decay_start_tokens) / span
    return s.min_lr + (s.peak_lr - s.min_lr) * (1.0 - math.sqrt(frac))


def phase_at(tokens: int, s: ScheduleConfig) -> str:
    """Data-mixture phase: 'ab' until decay starts, then 'c' (fast plan §3)."""
    return "c" if tokens >= s.decay_start_tokens else "ab"
