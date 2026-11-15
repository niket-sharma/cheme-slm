"""JSONL metrics log plus a one-line console summary per logged update."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class MetricsLogger:
    def __init__(self, run_dir: Path | None, echo: bool = True):
        self.path = run_dir / "metrics.jsonl" if run_dir else None
        self.echo = echo
        if run_dir is not None:
            run_dir.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a", encoding="utf-8") if self.path else None
        self.t_last = time.time()
        self.tokens_last = 0

    def log(self, rec: dict[str, Any]) -> None:
        rec = {"time": time.time(), **rec}
        if self._fh:
            self._fh.write(json.dumps(rec) + "\n")
            self._fh.flush()
        if self.echo:
            parts = [
                f"upd {rec.get('updates', '?'):>6}",
                f"tok {rec.get('consumed_valid_tokens', 0) / 1e6:9.2f}M",
            ]
            for k in ("ce", "z_loss", "lr", "grad_norm", "tok_per_s", "eval_ce"):
                if k in rec and rec[k] is not None:
                    v = rec[k]
                    parts.append(f"{k} {v:.3e}" if k == "lr" else f"{k} {v:.4g}")
            print(" | ".join(parts), flush=True)

    def throughput(self, consumed_tokens: int) -> float:
        now = time.time()
        dt = max(now - self.t_last, 1e-9)
        rate = (consumed_tokens - self.tokens_last) / dt
        self.t_last, self.tokens_last = now, consumed_tokens
        return rate

    def close(self) -> None:
        if self._fh:
            self._fh.close()
