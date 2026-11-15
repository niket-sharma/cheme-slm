"""Training entry point.

    uv run python -m cheme_slm.train.cli --config configs/tiny.yaml --mode overfit
    uv run python -m cheme_slm.train.cli --config configs/t1_50m.yaml --run-dir runs/t1 [--resume]

Budget rule (AGENTS.md §6): `run.budget` must be `smoke` or a key under `runs:` in
configs/budget.yaml, and the run's token total must fit the recorded limit.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import yaml

from cheme_slm.config import Config, load_config
from cheme_slm.model import Decoder
from cheme_slm.train import checkpoint as ckpt
from cheme_slm.train.data_iter import FixedBatchLoader, SyntheticLoader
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


def provenance(config_path: Path) -> dict[str, Any]:
    out: dict[str, Any] = {
        "config_path": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
    }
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


def run_train(cfg: Config, device: torch.device, args: argparse.Namespace) -> int:
    limits = resolve_budget(cfg, Path(args.budget))
    if args.max_updates is not None:
        limits.max_updates = args.max_updates
    run_dir = Path(args.run_dir)
    torch.manual_seed(cfg.run.seed)
    model = Decoder(cfg.model)
    if args.loader == "synthetic":
        loader = SyntheticLoader(
            cfg.model.vocab_size, cfg.batch.seq_len, cfg.batch.micro_batch_size, cfg.run.seed
        )
    else:
        raise SystemExit("the shard loader arrives in F3-04; use --loader synthetic for now")
    trainer = Trainer(
        cfg,
        model,
        loader,
        device=device,
        run_dir=run_dir,
        provenance=provenance(Path(args.config)),
        limits=limits,
        chunk_size=args.chunk_size,
    )
    if args.resume:
        path = ckpt.latest_path(run_dir)
        if path is None:
            print(f"no checkpoint under {run_dir}; starting fresh")
        else:
            trainer.load_checkpoint(ckpt.load(path, map_location=str(device)))
            print(f"resumed from {path} at update {trainer.state.updates}")
    reason = trainer.train()
    st = trainer.state
    print(f"stopped: {reason} after {st.updates} updates, {st.consumed_valid_tokens:,} tokens")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--mode", choices=("train", "overfit"), default="train")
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
    if args.run_dir is None:
        raise SystemExit("--run-dir is required for --mode train")
    return run_train(cfg, device, args)


if __name__ == "__main__":
    sys.exit(main())
