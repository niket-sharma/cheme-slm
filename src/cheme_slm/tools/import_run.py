"""Bring a finished pretraining run back from Drive (F8-01 on Colab), checking it first.

    uv run python -m cheme_slm.tools.import_run --src <downloads>/cheme-slm-colab \
        --config configs/t2_151m.yaml --run-dir runs/t2

``--src`` is the downloaded Drive folder: ``runs/t2/`` (checkpoint, logs, gate result) and
``reports/``. Nothing is written unless the checkpoint loads, consumed the config's
``total_tokens``, has the config's model shape, this repo's frozen tokenizer and finite weights,
and the ``scale`` gate passed on Colab (``--allow-failed-gate`` imports it anyway).

An existing ``--run-dir`` is renamed to ``<run-dir>_replaced``, never deleted. Only checkpoints
you produced yourself should be imported: ``torch.load`` runs code from the file.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

from cheme_slm.config import load_config
from cheme_slm.contracts import CheckpointKeys as K
from cheme_slm.contracts import tokenizer_hash
from cheme_slm.train import checkpoint as ckpt

REPORTS = ("t2.md", "t2_colab_perf.md")


def find_checkpoint(src_run: Path) -> Path:
    """The checkpoint `latest` names, or the only one there (browsers can rename `latest`)."""
    path = ckpt.latest_path(src_run)
    if path is not None:
        return path
    steps = sorted(src_run.glob("step_*.pt"))
    if len(steps) != 1:
        raise SystemExit(f"{src_run}: need `latest` or exactly one step_*.pt, found {len(steps)}")
    return steps[0]


def problems(path: Path, src_run: Path, config: Path) -> tuple[list[str], list[str]]:
    """(checkpoint problems, gate problems)."""
    cfg = load_config(config)
    st = ckpt.load(path, map_location="cpu")
    bad = []
    done, want = st[K.CONSUMED_VALID_TOKENS], cfg.schedule.total_tokens
    if done < want:
        bad.append(f"run is not finished: {done:,} of {want:,} tokens")
    if st[K.CONFIG].model != cfg.model:
        bad.append("model shape differs from the config")
    prov = st[K.PROVENANCE] or {}
    if prov.get("tokenizer_sha256") != tokenizer_hash(cfg.data.tokenizer_dir):
        bad.append("trained with a different tokenizer")
    if not prov.get("git_commit"):
        bad.append("provenance has no git commit")
    nonfinite = [k for k, v in st[K.MODEL].items() if not torch.isfinite(v).all()]
    if nonfinite:
        bad.append(f"non-finite weights: {nonfinite[:3]}")
    gate = src_run / "gate_scale.json"
    if not gate.is_file():
        return bad, ["gate_scale.json is missing (run cell 9 of the notebook)"]
    res = json.loads(gate.read_text())
    failed = [c["name"] for c in res.get("checks", []) if not c["ok"]]
    return bad, [] if res.get("passed") else [f"the scale gate failed: {failed}"]


def import_run(src: Path, config: Path, run_dir: Path, reports: Path, allow_failed: bool) -> Path:
    src_run = src / "runs" / "t2"
    if not src_run.is_dir():
        raise SystemExit(
            f"{src_run} not found: --src must be the downloaded cheme-slm-colab folder"
        )
    path = find_checkpoint(src_run)
    print(f"checking {path} ...", flush=True)
    bad, gate = problems(path, src_run, config)
    if bad or (gate and not allow_failed):
        raise SystemExit("not imported:\n- " + "\n- ".join(bad + gate))
    for g in gate:
        print(f"warning: {g}")
    old = run_dir.with_name(run_dir.name + "_replaced")
    if run_dir.exists() and old.exists():
        raise SystemExit(f"both {run_dir} and {old} exist; move one away first")

    tmp = run_dir.with_name(run_dir.name + ".importing")
    if tmp.exists():
        raise SystemExit(f"{tmp} is left over from an interrupted import; remove it first")
    tmp.mkdir(parents=True)
    for p in sorted(src_run.iterdir()):
        if p.is_file() and (not p.name.startswith("step_") or p == path):
            shutil.copyfile(p, tmp / p.name)
    (tmp / ckpt.LATEST).write_text(path.name)
    if run_dir.exists():
        run_dir.rename(old)
        print(f"kept the previous {run_dir} as {old}")
    tmp.rename(run_dir)
    for name in REPORTS:
        if (src / "reports" / name).is_file():
            shutil.copyfile(src / "reports" / name, reports / name)
    return run_dir / path.name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=Path("configs/t2_151m.yaml"))
    ap.add_argument("--run-dir", type=Path, default=Path("runs/t2"))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    ap.add_argument("--allow-failed-gate", action="store_true")
    a = ap.parse_args(argv)
    print(f"imported {import_run(a.src, a.config, a.run_dir, a.reports, a.allow_failed_gate)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
