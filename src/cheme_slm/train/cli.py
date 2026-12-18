"""Training entry point.

    uv run python -m cheme_slm.train.cli --config configs/tiny.yaml --mode overfit
    uv run python -m cheme_slm.train.cli --config configs/t1_50m.yaml --run-dir runs/t1 [--resume]
    uv run python -m cheme_slm.train.cli --config configs/lr_probe.yaml --mode sweep

`--mode sweep` (F4-01) trains one short run per `sweep.peak_lrs` entry (min_lr scaled to keep
the config's min/peak ratio), evaluates held-out CE per bucket, and ranks the runs by the
phase-ab mixture-weighted CE. It only ranks the candidates; it does not forecast a full run.
Finished runs (`<run_dir>/lr_<lr>/eval.json`) are reused, unfinished ones resume.

Budget rule (AGENTS.md §6): `run.budget` must be `smoke` or a key under `runs:` in
configs/budget.yaml, and the run's token total must fit the recorded limit.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from cheme_slm.config import Config, load_config
from cheme_slm.contracts import tokenizer_hash
from cheme_slm.data.loader import ShardLoader
from cheme_slm.model import Decoder
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.data_iter import BatchLoader, FixedBatchLoader, SyntheticLoader
from cheme_slm.train.evaluate import evaluate_buckets, logit_fingerprint, weighted_ce
from cheme_slm.train.loop import Limits, Trainer

BUDGET_PATH = Path("configs/budget.yaml")


def resolve_budget(cfg: Config, budget_path: Path = BUDGET_PATH) -> Limits:
    raw = yaml.safe_load(budget_path.read_text())
    if cfg.run.budget == "smoke":
        b = raw["smoke"]
    else:
        runs = raw.get("runs") or {}
        if cfg.run.budget not in runs:
            raise SystemExit(
                f"run.budget={cfg.run.budget!r} has no entry under runs: in {budget_path}; "
                "record the limit before training (AGENTS.md §6)"
            )
        b = runs[cfg.run.budget]
    if cfg.schedule.total_tokens > int(b["max_tokens"]):
        raise SystemExit(
            f"schedule.total_tokens {cfg.schedule.total_tokens:,} exceeds budget "
            f"{cfg.run.budget!r} max_tokens {int(b['max_tokens']):,}"
        )
    return Limits(max_minutes=float(b["max_minutes"]), max_tokens=int(b["max_tokens"]))


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def provenance(config_path: Path, cfg: Config | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }
    if cfg is not None:
        tok = Path(cfg.data.tokenizer_dir)
        out["tokenizer_sha256"] = tokenizer_hash(tok) if tok.is_dir() else None
        out["shards_manifest_sha256"] = _sha256(Path(cfg.data.shards_dir) / "manifest.json")
    try:
        out["git_commit"] = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        out["git_commit"] = None
    out["torch"] = torch.__version__
    return out


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def run_overfit(cfg: Config, device: torch.device) -> int:
    if cfg.overfit is None:
        raise SystemExit("config has no `overfit:` section")
    torch.manual_seed(cfg.run.seed)
    model = Decoder(cfg.model)
    gen = SyntheticLoader(
        cfg.model.vocab_size, cfg.batch.seq_len, cfg.batch.micro_batch_size, cfg.run.seed
    )
    fixed = FixedBatchLoader(gen.next_batch())
    trainer = Trainer(
        cfg,
        model,
        fixed,
        device=device,
        run_dir=None,
        limits=Limits(max_updates=cfg.overfit.updates),
        constant_lr=cfg.overfit.lr,
        echo=False,
    )
    first = None
    for i in range(cfg.overfit.updates):
        rec = trainer.step()
        first = first if first is not None else rec["ce"]
        if (i + 1) % 50 == 0 or i == 0:
            print(f"overfit update {i + 1:>4}: ce {rec['ce']:.4f}")
    ok = trainer.last_ce is not None and trainer.last_ce < cfg.overfit.target_ce
    verdict = "OK" if ok else "FAILED"
    target = cfg.overfit.target_ce
    print(f"overfit: ce {first:.3f} -> {trainer.last_ce:.4f} (target < {target}) {verdict}")
    return 0 if ok else 1


def shard_loader(cfg: Config, split: str, micro_batch_size: int) -> ShardLoader:
    d = cfg.data
    return ShardLoader(d.shards_dir, d.tokenizer_dir, split, cfg.batch.seq_len, micro_batch_size,
                       d.mixture, cfg.run.seed, d.row_cursors)  # fmt: skip


def build_trainer(
    cfg: Config, device: torch.device, run_dir: Path, args: argparse.Namespace
) -> Trainer:
    limits = resolve_budget(cfg, Path(args.budget))
    if args.max_updates is not None:
        limits.max_updates = args.max_updates
    torch.manual_seed(cfg.run.seed)
    model = Decoder(cfg.model)
    mb = cfg.batch.micro_batch_size
    loader: BatchLoader
    if args.loader == "synthetic":
        loader = SyntheticLoader(cfg.model.vocab_size, cfg.batch.seq_len, mb, cfg.run.seed)
    else:
        if mb is None:
            raise SystemExit("batch.micro_batch_size is null: run F4-01 and record it")
        loader = shard_loader(cfg, "train", mb)
    chunk = args.chunk_size if args.chunk_size is not None else cfg.batch.loss_chunk_size
    prov = provenance(Path(args.config), cfg)
    trainer = Trainer(cfg, model, loader, device=device, run_dir=run_dir, provenance=prov,
                      limits=limits, chunk_size=chunk)  # fmt: skip
    if args.resume or args.mode == "sweep":
        path = ckpt.latest_path(run_dir)
        if path is not None:
            trainer.load_checkpoint(ckpt.load(path, map_location=str(device)))
            print(f"resumed from {path} at update {trainer.state.updates}")
        elif args.resume:
            print(f"no checkpoint under {run_dir}; starting fresh")
    return trainer


EVAL_LOG = "eval.jsonl"
FINGERPRINT = "final_logits.pt"
FINGERPRINT_TOKENS = 128


def fingerprint_ids(cfg: Config) -> torch.Tensor:
    """The fixed probe for the reload check: the start of the first validation row."""
    val = shard_loader(cfg, "val", 1)
    bucket = sorted(val.streams)[0]
    row = next(val.eval_batches(bucket, 1, max_rows=1))["input_ids"]
    return row[:, : min(FINGERPRINT_TOKENS, cfg.batch.seq_len)]


def make_eval_hook(cfg: Config, device: torch.device, run_dir: Path):
    """Held-out per-bucket CE appended to <run_dir>/eval.jsonl (one line per evaluation)."""
    if cfg.eval is None:
        return None
    ev = cfg.eval

    def hook(trainer: Trainer) -> None:
        per = evaluate_buckets(trainer.model, shard_loader(cfg, "val", ev.micro_batch_size),
                               ev.rows_per_bucket, ev.micro_batch_size, device,
                               chunk_size=ev.loss_chunk_size)  # fmt: skip
        st = trainer.state
        rec = {"updates": st.updates, "consumed_valid_tokens": st.consumed_valid_tokens,
               "phase": trainer.current_phase(), "buckets": per,
               "weighted_ce": weighted_ce(per, cfg.data.mixture["ab"])}  # fmt: skip
        with open(run_dir / EVAL_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"eval @ {st.consumed_valid_tokens / 1e6:.1f}M tokens: weighted held-out CE "
              f"{rec['weighted_ce']:.4f}", flush=True)  # fmt: skip

    return hook


def drop_evals_after(run_dir: Path, tokens: int) -> None:
    """On resume, forget evaluations past the restored checkpoint (they will be redone)."""
    path = run_dir / EVAL_LOG
    if not path.exists():
        return
    keep = [x for x in path.read_text().splitlines()
            if x.strip() and json.loads(x)["consumed_valid_tokens"] <= tokens]  # fmt: skip
    path.write_text("".join(k + "\n" for k in keep))


def run_train(cfg: Config, device: torch.device, args: argparse.Namespace) -> int:
    run_dir = Path(args.run_dir)
    trainer = build_trainer(cfg, device, run_dir, args)
    if args.loader == "shards":
        drop_evals_after(run_dir, trainer.state.consumed_valid_tokens)
        trainer.on_eval = make_eval_hook(cfg, device, run_dir)
    reason = trainer.train()
    st = trainer.state
    print(f"stopped: {reason} after {st.updates} updates, {st.consumed_valid_tokens:,} tokens")
    if reason == "total_tokens" and args.loader == "shards":
        ids = fingerprint_ids(cfg)
        torch.save({"checkpoint": (run_dir / ckpt.LATEST).read_text().strip(),
                    "device": str(device), "input_ids": ids,
                    "logits": logit_fingerprint(trainer.model, ids.to(device))},
                   run_dir / FINGERPRINT)  # fmt: skip
    return 0


def config_for_lr(cfg: Config, peak_lr: float) -> Config:
    """The config with a new peak LR; min_lr keeps the config's min/peak ratio."""
    ratio = cfg.schedule.min_lr / cfg.schedule.peak_lr
    sched = dataclasses.replace(cfg.schedule, peak_lr=peak_lr, min_lr=peak_lr * ratio)
    return dataclasses.replace(cfg, schedule=sched)


def run_sweep(cfg: Config, device: torch.device, args: argparse.Namespace) -> int:
    if cfg.sweep is None or cfg.eval is None:
        raise SystemExit("--mode sweep needs `sweep:` and `eval:` sections")
    sw, ev = cfg.sweep, cfg.eval
    root = Path(sw.run_dir)
    root.mkdir(parents=True, exist_ok=True)
    runs = []
    for lr in sw.peak_lrs:
        rdir = root / f"lr_{lr:g}"
        done = rdir / "eval.json"
        if done.exists():
            print(f"sweep lr={lr:g}: reusing {done}")
            runs.append(json.loads(done.read_text()))
            continue
        c = config_for_lr(cfg, lr)
        trainer = build_trainer(c, device, rdir, args)
        t0, tok0 = time.time(), trainer.state.consumed_valid_tokens
        reason = trainer.train()
        st = trainer.state
        if st.consumed_valid_tokens < c.schedule.total_tokens:
            raise SystemExit(f"sweep lr={lr:g} stopped by {reason} at "
                             f"{st.consumed_valid_tokens:,} tokens; rerun to resume")  # fmt: skip
        per = evaluate_buckets(trainer.model, shard_loader(c, "val", ev.micro_batch_size),
                               ev.rows_per_bucket, ev.micro_batch_size, device,
                               chunk_size=ev.loss_chunk_size)  # fmt: skip
        rec = {
            "peak_lr": lr, "min_lr": c.schedule.min_lr, "buckets": per,
            "weighted_ce": weighted_ce(per, c.data.mixture["ab"]),
            "final_train_ce": trainer.last_ce, "updates": st.updates,
            "consumed_valid_tokens": st.consumed_valid_tokens,
            "tok_per_s": (st.consumed_valid_tokens - tok0) / max(time.time() - t0, 1e-9),
        }  # fmt: skip
        done.write_text(json.dumps(rec, indent=2))
        print(f"sweep lr={lr:g}: held-out weighted CE {rec['weighted_ce']:.4f}")
        runs.append(rec)
        del trainer
        if device.type == "cuda":
            torch.cuda.empty_cache()
    best = min(runs, key=lambda r: r["weighted_ce"])
    out = {"config": args.config, "chosen_peak_lr": best["peak_lr"], "runs": runs}
    (root / "sweep.json").write_text(json.dumps(out, indent=2))
    report = Path(sw.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render_sweep(cfg, out))
    print(f"chosen peak LR {best['peak_lr']:g} (report {report})")
    return 0


def render_sweep(cfg: Config, out: dict[str, Any]) -> str:
    runs = out["runs"]
    buckets = sorted(runs[0]["buckets"])
    s = cfg.schedule
    lines = [
        f"# LR probe: {cfg.name} (F4-01)", "",
        f"- {s.total_tokens / 1e6:.0f}M valid tokens per run; warmup {s.warmup_tokens / 1e6:.0f}M, "
        f"decay from {s.decay_start_tokens / 1e6:.1f}M; min_lr = peak × "
        f"{s.min_lr / s.peak_lr:g}; seed {cfg.run.seed}, same data order for every run",
        f"- Held-out CE: first {cfg.eval.rows_per_bucket if cfg.eval else '?'} validation rows "
        "per bucket; ranked by the phase-ab mixture-weighted mean",
        "- This ranks the candidates only. A run this short cannot forecast the full run's loss.",
        "", "| peak LR | weighted CE | " + " | ".join(buckets) + " | final train CE | tok/s |",
        "|---:|---:|" + "---:|" * len(buckets) + "---:|---:|",
    ]  # fmt: skip
    for r in runs:
        cells = " | ".join(f"{r['buckets'][b]['ce']:.4f}" for b in buckets)
        lines.append(f"| {r['peak_lr']:g} | {r['weighted_ce']:.4f} | {cells} | "
                     f"{r['final_train_ce']:.4f} | {r['tok_per_s']:,.0f} |")  # fmt: skip
    lines += ["", f"**Chosen peak LR: {out['chosen_peak_lr']:g}**", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("train", "overfit", "sweep"), default="train")
    ap.add_argument("--run-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--loader", choices=("synthetic", "shards"), default="shards")
    ap.add_argument("--max-updates", type=int, default=None)
    ap.add_argument(
        "--chunk-size", type=int, default=None, help="positions per loss chunk (None = standard CE)"
    )
    ap.add_argument("--budget", default=str(BUDGET_PATH))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    device = pick_device(args.device)
    if args.mode == "overfit":
        return run_overfit(cfg, device)
    if args.mode == "sweep":
        return run_sweep(cfg, device, args)
    if args.run_dir is None:
        raise SystemExit("--run-dir is required for --mode train")
    return run_train(cfg, device, args)


if __name__ == "__main__":
    sys.exit(main())
