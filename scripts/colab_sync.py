"""Mirror a training run directory to Google Drive and prune old checkpoints (F8-01 on Colab).

    python scripts/colab_sync.py --local runs/t2 --drive /content/drive/MyDrive/<dir>/runs/t2
    python scripts/colab_sync.py --local runs/t2 --drive ... --once

Each pass:
- copies the checkpoint named by ``<local>/latest`` to Drive (temp name, then rename), then
  rewrites the Drive ``latest`` and deletes every other ``step_*.pt`` on Drive, so Drive holds
  exactly one checkpoint (~1.8 GB; free Drive is 15 GB);
- copies the small run files (logs, evals, fingerprint, gate results);
- deletes local ``step_*.pt`` files except the newest ``--keep-local`` (the trainer keeps all).

A new Colab session restores from Drive with ``--restore`` (Drive -> local), then resumes.
Standard library only, so it runs before or outside the project environment.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

SMALL = ("metrics.jsonl", "eval.jsonl", "train.log", "final_logits.pt",
         "gate_model.json", "gate_scale.json")  # fmt: skip


def _copy_atomic(src: Path, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".part")
    shutil.copyfile(src, tmp)
    tmp.replace(dst)


def _steps(d: Path) -> list[Path]:
    return sorted(d.glob("step_*.pt"))  # zero-padded names sort by update


def sync_once(local: Path, drive: Path, keep_local: int = 2) -> str | None:
    """One mirror pass. Returns the checkpoint name now on Drive (None if there is none yet)."""
    drive.mkdir(parents=True, exist_ok=True)
    for name in SMALL:
        if (local / name).is_file():
            _copy_atomic(local / name, drive / name)
    latest = local / "latest"
    if not latest.is_file():
        return None
    name = latest.read_text().strip()
    src = local / name
    if not src.is_file():
        return None
    dlatest = drive / "latest"
    on_drive = dlatest.read_text().strip() if dlatest.is_file() else None
    if on_drive != name or not (drive / name).is_file():
        _copy_atomic(src, drive / name)
        tmp = dlatest.with_name("latest.part")
        tmp.write_text(name)
        tmp.replace(dlatest)
    for p in _steps(drive):
        if p.name != name:
            p.unlink()
    if keep_local > 0:
        for p in _steps(local)[:-keep_local]:
            if p.name != name:
                p.unlink()
    return name


def restore(drive: Path, local: Path) -> str | None:
    """Copy Drive's run files and its single checkpoint into an empty or older local run dir."""
    if not (drive / "latest").is_file():
        return None
    local.mkdir(parents=True, exist_ok=True)
    name = (drive / "latest").read_text().strip()
    for name_ in (*SMALL, name):
        if (drive / name_).is_file() and not (local / name_).is_file():
            _copy_atomic(drive / name_, local / name_)
    (local / "latest").write_text(name)
    return name


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--local", type=Path, required=True)
    ap.add_argument("--drive", type=Path, required=True)
    ap.add_argument("--interval", type=float, default=300.0, help="seconds between passes")
    ap.add_argument("--keep-local", type=int, default=2)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--restore", action="store_true", help="Drive -> local, then exit")
    args = ap.parse_args(argv)
    if args.restore:
        print(f"restored: {restore(args.drive, args.local)}", flush=True)
        return 0
    while True:
        try:
            name = sync_once(args.local, args.drive, args.keep_local)
            print(f"{time.strftime('%H:%M:%S')} synced; Drive checkpoint: {name}", flush=True)
        except OSError as e:  # Drive hiccups are retried on the next pass
            print(f"{time.strftime('%H:%M:%S')} sync error: {e}", file=sys.stderr, flush=True)
            if args.once:
                return 1
        if args.once:
            return 0
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
