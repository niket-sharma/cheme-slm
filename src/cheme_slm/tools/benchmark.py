"""End-to-end throughput and memory benchmark on real shards (F4-01, SPEC §7.1).

    uv run python -m cheme_slm.tools.benchmark --config configs/t1_50m.yaml --minutes 20 \
        --out reports/performance.md

1. **Search.** For each loss path (plain CE, checkpointed chunked CE) and growing micro-batch
   sizes, build a fresh model and run real updates from the shard loader. Record peak allocated
   and reserved memory after the first optimizer step and tokens/s over the next updates.
   Candidates that run out of memory, or exceed `--vram-fraction` of the GPU, are rejected.
2. **Steady state.** Run the fastest accepted candidate for the rest of the time budget and
   measure end-to-end valid tokens/s, including data loading. Also time one held-out
   evaluation pass and one checkpoint save, to estimate run overhead.
3. **Report.** Write the table, the choice, GPU clock and temperature, and the predicted
   wall time for the config's `schedule.total_tokens`.

Achieved model TFLOP/s uses the labelled 6N + attention estimate. It is not an MFU, because
no theoretical peak denominator is claimed. The benchmark needs a `benchmark` entry under
`runs:` in configs/budget.yaml (AGENTS.md §6).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from cheme_slm.config import Config, load_config
from cheme_slm.data.loader import ShardLoader
from cheme_slm.model import Decoder
from cheme_slm.train.evaluate import evaluate_buckets
from cheme_slm.train.loop import Trainer

GiB = 1024**3


def _with_batch(cfg: Config, mb: int, chunk: int | None) -> Config:
    batch = dataclasses.replace(cfg.batch, micro_batch_size=mb, loss_chunk_size=chunk)
    return dataclasses.replace(cfg, batch=batch)


def _loader(cfg: Config, split: str, mb: int) -> ShardLoader:
    return ShardLoader(cfg.data.shards_dir, cfg.data.tokenizer_dir, split, cfg.batch.seq_len, mb,
                       cfg.data.mixture, cfg.run.seed, cfg.data.row_cursors)  # fmt: skip


def flops_per_token(cfg: Config) -> float:
    """Training FLOPs per token: 6N (non-embedding matmuls + tied output) + causal attention."""
    m = cfg.model
    n = m.param_count() - m.vocab_size * m.d_model  # embeddings are a lookup...
    n += m.vocab_size * m.d_model  # ...but the tied output projection is a matmul
    attn = (
        6 * m.n_layers * cfg.batch.seq_len * m.n_heads * m.head_dim
    )  # QK^T and AV, fwd+bwd, causal/2
    return 6 * n + attn


def _cleanup() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def measure(cfg: Config, mb: int, chunk: int | None, timed_updates: int,
            device: torch.device) -> dict[str, Any]:  # fmt: skip
    """One candidate: peak memory after the first update, then tokens/s over timed updates."""
    _cleanup()
    rec: dict[str, Any] = {"micro_batch": mb, "chunk": chunk}
    trainer = None
    try:
        c = _with_batch(cfg, mb, chunk)
        torch.manual_seed(c.run.seed)
        trainer = Trainer(c, Decoder(c.model), _loader(c, "train", mb), device=device,
                          run_dir=None, chunk_size=chunk, echo=False)  # fmt: skip
        trainer.model.train()
        trainer.step()
        torch.cuda.synchronize()
        rec["peak_alloc_gib"] = torch.cuda.max_memory_allocated() / GiB
        rec["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / GiB
        t0, tok0 = time.time(), trainer.state.consumed_valid_tokens
        for _ in range(timed_updates):
            trainer.step()
        torch.cuda.synchronize()
        rec["tok_per_s"] = (trainer.state.consumed_valid_tokens - tok0) / (time.time() - t0)
        rec["status"] = "ok"
    except torch.OutOfMemoryError:
        rec["status"] = "oom"
    finally:
        del trainer
        _cleanup()
    return rec


def gpu_telemetry() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,temperature.gpu,clocks.sm,clocks.max.sm,power.draw",
             "--format=csv,noheader"], capture_output=True, text=True, check=True,
        ).stdout.strip()  # fmt: skip
    except Exception:  # noqa: BLE001
        return "nvidia-smi unavailable"


def check_budget(minutes: float, budget_path: Path) -> None:
    runs = (yaml.safe_load(budget_path.read_text()) or {}).get("runs") or {}
    b = runs.get("benchmark")
    if b is None:
        raise SystemExit(f"no `benchmark` entry under runs: in {budget_path} (AGENTS.md §6)")
    if minutes > float(b["max_minutes"]):
        raise SystemExit(f"--minutes {minutes} exceeds budget max_minutes {b['max_minutes']}")


def run(cfg: Config, minutes: float, vram_fraction: float, out: Path) -> dict[str, Any]:
    device = torch.device("cuda")
    total_vram = torch.cuda.get_device_properties(0).total_memory / GiB
    deadline = time.time() + minutes * 60
    t_start = time.time()
    tele_start = gpu_telemetry()

    # ---- 1. search ----
    chunks: list[int | None] = [None, 4096]
    sizes = [1, 2, 3, 4, 6, 8, 12, 16]
    rows: list[dict[str, Any]] = []
    search_deadline = t_start + minutes * 60 * 0.45
    for chunk in chunks:
        for mb in sizes:
            if time.time() > search_deadline:
                break
            rec = measure(cfg, mb, chunk, timed_updates=2, device=device)
            limit = vram_fraction * total_vram
            if rec["status"] == "ok" and rec["peak_reserved_gib"] > limit:
                rec["status"] = f"over {vram_fraction:.0%} VRAM"
            rows.append(rec)
            print(f"search mb={mb:>2} chunk={chunk}: {rec}", file=sys.stderr, flush=True)
            if rec["status"] != "ok":
                break  # larger micro-batches will not fit either
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        raise SystemExit("no candidate fits in memory")
    best = max(ok, key=lambda r: r["tok_per_s"])

    # ---- 2. steady state with the chosen candidate ----
    c = _with_batch(cfg, best["micro_batch"], best["chunk"])
    _cleanup()
    torch.manual_seed(c.run.seed)
    loader = _loader(c, "train", best["micro_batch"])
    trainer = Trainer(c, Decoder(c.model), loader, device=device, run_dir=None,
                      chunk_size=best["chunk"], echo=False)  # fmt: skip
    trainer.model.train()
    trainer.step()  # warm-up update, excluded from timing
    eval_s = ckpt_s = None
    if c.eval is not None:
        val = _loader(c, "val", c.eval.micro_batch_size)
        torch.cuda.synchronize()
        t0 = time.time()
        evaluate_buckets(trainer.model, val, c.eval.rows_per_bucket, c.eval.micro_batch_size,
                         device, chunk_size=c.eval.loss_chunk_size)  # fmt: skip
        torch.cuda.synchronize()
        eval_s = time.time() - t0
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        trainer.run_dir = Path(tmp)
        t0 = time.time()
        trainer.save_checkpoint()
        ckpt_s = time.time() - t0
        ckpt_bytes = sum(p.stat().st_size for p in Path(tmp).rglob("*") if p.is_file())
        trainer.run_dir = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()  # steady-state peak is training only, not eval
    t0, tok0, n_upd = time.time(), trainer.state.consumed_valid_tokens, 0
    reserve = max(30.0, 2 * (time.time() - t0))
    while time.time() < deadline - reserve or n_upd < 3:
        trainer.step()
        n_upd += 1
    torch.cuda.synchronize()
    steady = (trainer.state.consumed_valid_tokens - tok0) / (time.time() - t0)
    peak_alloc = torch.cuda.max_memory_allocated() / GiB
    peak_res = torch.cuda.max_memory_reserved() / GiB
    tele_end = gpu_telemetry()
    del trainer
    _cleanup()

    # ---- 3. prediction ----
    total = c.schedule.total_tokens
    train_h = total / steady / 3600
    n_eval = total // c.run.eval_interval_tokens if eval_s else 0
    n_ckpt = int(train_h * 60 / c.run.checkpoint_interval_minutes) + 1
    overhead_h = (n_eval * (eval_s or 0) + n_ckpt * ckpt_s) / 3600
    fpt = flops_per_token(c)
    result = {
        "rows": rows, "best": best, "steady_tok_per_s": steady, "steady_updates": n_upd,
        "peak_alloc_gib": peak_alloc, "peak_reserved_gib": peak_res, "total_vram_gib": total_vram,
        "eval_s": eval_s, "ckpt_s": ckpt_s, "ckpt_gib": ckpt_bytes / GiB, "n_eval": n_eval,
        "n_ckpt": n_ckpt, "train_h": train_h, "overhead_h": overhead_h,
        "tflops": steady * fpt / 1e12, "flops_per_token": fpt, "tele_start": tele_start,
        "tele_end": tele_end, "elapsed_min": (time.time() - t_start) / 60,
        "accum": -(-c.batch.tokens_per_update // (best["micro_batch"] * c.batch.seq_len)),
    }  # fmt: skip
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(cfg, result))
    return result


def render(cfg: Config, r: dict[str, Any]) -> str:
    b = r["best"]
    chunk = "plain CE" if b["chunk"] is None else f"chunked CE ({b['chunk']} positions)"
    lines = [
        f"# Throughput and memory: {cfg.name} (F4-01)", "",
        f"- GPU: {r['tele_start']} (start) → {r['tele_end']} (end); "
        f"name, temp °C, SM clock, max SM clock, power",
        f"- torch {torch.__version__}, BF16 autocast, FP32 params, SDPA; seq_len "
        f"{cfg.batch.seq_len}, tokens/update {cfg.batch.tokens_per_update:,}; real shards "
        "(mixture phase ab)",
        f"- Benchmark wall time {r['elapsed_min']:.1f} min", "",
        "## Search (fresh model per candidate; peak memory after the first optimizer step)", "",
        "| micro-batch | loss path | peak alloc GiB | peak reserved GiB | tokens/s | status |",
        "|---:|---|---:|---:|---:|---|",
    ]  # fmt: skip
    for row in r["rows"]:
        path = "plain" if row["chunk"] is None else f"chunk {row['chunk']}"
        pa = f"{row['peak_alloc_gib']:.2f}" if "peak_alloc_gib" in row else "—"
        pr = f"{row['peak_reserved_gib']:.2f}" if "peak_reserved_gib" in row else "—"
        tps = f"{row['tok_per_s']:,.0f}" if "tok_per_s" in row else "—"
        lines.append(f"| {row['micro_batch']} | {path} | {pa} | {pr} | {tps} | {row['status']} |")
    lines += [
        "", "## Choice", "",
        f"- **micro_batch_size {b['micro_batch']}, {chunk}**, gradient accumulation "
        f"{r['accum']} micro-batches per update",
        f"- Steady state: **{r['steady_tok_per_s']:,.0f} valid tokens/s** end to end over "
        f"{r['steady_updates']} updates; peak allocated {r['peak_alloc_gib']:.2f} GiB, reserved "
        f"{r['peak_reserved_gib']:.2f} GiB of {r['total_vram_gib']:.2f} GiB",
        f"- Achieved model compute ≈ {r['tflops']:.1f} TFLOP/s "
        f"(estimate: {r['flops_per_token'] / 1e6:.0f} MFLOP/token = 6N + causal attention; "
        "not an MFU)",
        "", "## Predicted wall time", "",
        f"- Training: {cfg.schedule.total_tokens / 1e9:.2f}B tokens / {r['steady_tok_per_s']:,.0f} "
        f"tok/s = **{r['train_h']:.1f} h**",
    ]  # fmt: skip
    if r["eval_s"] is not None:
        lines.append(f"- Held-out eval pass {r['eval_s']:.0f} s × {r['n_eval']} evaluations")
    lines += [
        f"- Checkpoint save {r['ckpt_s']:.1f} s ({r['ckpt_gib']:.2f} GiB) × ~{r['n_ckpt']}",
        f"- **Total ≈ {r['train_h'] + r['overhead_h']:.1f} h** (overhead "
        f"{r['overhead_h'] * 60:.0f} min). A laptop GPU throttles with heat; treat this as a "
        "central estimate, not a bound.", "",
    ]  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--minutes", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vram-fraction", type=float, default=0.92)
    ap.add_argument("--budget", type=Path, default=Path("configs/budget.yaml"))
    args = ap.parse_args(argv)
    if not torch.cuda.is_available():
        raise SystemExit("the benchmark needs a CUDA GPU")
    check_budget(args.minutes, args.budget)
    cfg = load_config(args.config)
    r = run(cfg, args.minutes, args.vram_fraction, args.out)
    print(render(cfg, r))
    return 0


if __name__ == "__main__":
    sys.exit(main())
