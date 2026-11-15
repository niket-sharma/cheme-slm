"""Environment probe (F0-01).

    uv run python -m cheme_slm.tools.check_env --profile cuda   # laptop
    uv run python -m cheme_slm.tools.check_env --profile cpu    # CI

Checks the CUDA build version as a version (not a string), a real BF16 forward/backward on the
GPU, SDPA on a causal call, and free VRAM. Warns when run under /mnt/c/. Exits 1 on any failure.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

MIN_CUDA = "12.8"
MIN_PYTHON = (3, 12)
WARN_FREE_VRAM_GB = 6.0


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    warn: bool = False  # True: failure is a warning, not an error


def parse_version(text: str) -> tuple[int, ...]:
    """'12.8' -> (12, 8); '12.10' -> (12, 10). String compare would say '12.10' < '12.8'."""
    parts = []
    for p in text.strip().split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    if not parts:
        raise ValueError(f"not a version: {text!r}")
    return tuple(parts)


def version_at_least(found: str, minimum: str) -> bool:
    return parse_version(found) >= parse_version(minimum)


def under_mnt_c(path: str | Path) -> bool:
    parts = Path(path).resolve().parts
    return len(parts) >= 3 and parts[1] == "mnt" and len(parts[2]) == 1 and parts[2].isalpha()


def check_python() -> Check:
    v = sys.version_info[:3]
    return Check("python", v[:2] >= MIN_PYTHON, ".".join(map(str, v)))


def check_filesystem(cwd: str | Path) -> Check:
    bad = under_mnt_c(cwd)
    return Check(
        "filesystem",
        not bad,
        f"{Path(cwd).resolve()} (" + ("Windows mount: slow I/O" if bad else "Linux fs") + ")",
        warn=True,
    )


def check_torch_import() -> tuple[Check, object | None]:
    try:
        import torch
    except Exception as e:  # noqa: BLE001
        return Check("torch", False, f"import failed: {e}"), None
    return Check("torch", True, torch.__version__), torch


def cuda_checks(torch) -> list[Check]:  # noqa: ANN001
    out: list[Check] = []
    cuda_build = torch.version.cuda
    if cuda_build is None:
        out.append(Check("cuda_build", False, "CPU-only torch build; install the cu128 extra"))
        return out
    out.append(
        Check(
            "cuda_build",
            version_at_least(cuda_build, MIN_CUDA),
            f"torch built for CUDA {cuda_build} (need >= {MIN_CUDA})",
        )
    )
    if not torch.cuda.is_available():
        out.append(Check("cuda_available", False, "torch.cuda.is_available() is False"))
        return out
    dev = torch.device("cuda:0")
    name = torch.cuda.get_device_name(dev)
    cap = torch.cuda.get_device_capability(dev)
    out.append(Check("cuda_device", True, f"{name} sm_{cap[0]}{cap[1]}"))

    # Real BF16 forward/backward with autocast and FP32 parameters.
    try:
        torch.manual_seed(0)
        lin = torch.nn.Linear(256, 256).to(dev)
        x = torch.randn(64, 256, device=dev, requires_grad=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = torch.nn.functional.gelu(lin(x))
            loss = y.float().square().mean()
        loss.backward()
        ok = (
            y.dtype == torch.bfloat16
            and lin.weight.grad is not None
            and torch.isfinite(lin.weight.grad).all().item()
            and lin.weight.dtype == torch.float32
        )
        out.append(Check("bf16_fwd_bwd", bool(ok), f"loss={loss.item():.4f}, y.dtype={y.dtype}"))
    except Exception as e:  # noqa: BLE001
        out.append(Check("bf16_fwd_bwd", False, f"{type(e).__name__}: {e}"))

    # SDPA causal call matches an explicit-mask reference.
    try:
        from torch.nn.functional import scaled_dot_product_attention as sdpa

        b, h, t, d = 2, 4, 128, 64
        q, k, v = (torch.randn(b, h, t, d, device=dev, dtype=torch.bfloat16) for _ in range(3))
        fast = sdpa(q, k, v, is_causal=True)
        mask = torch.tril(torch.ones(t, t, device=dev, dtype=torch.bool))
        att = (q.float() @ k.float().transpose(-1, -2)) / d**0.5
        att = att.masked_fill(~mask, float("-inf")).softmax(-1)
        ref = att @ v.float()
        err = (fast.float() - ref).abs().max().item()
        out.append(Check("sdpa_causal", err < 2e-2, f"max |sdpa - reference| = {err:.2e}"))
    except Exception as e:  # noqa: BLE001
        out.append(Check("sdpa_causal", False, f"{type(e).__name__}: {e}"))

    free, total = torch.cuda.mem_get_info(dev)
    free_gb, total_gb = free / 2**30, total / 2**30
    out.append(
        Check(
            "free_vram",
            free_gb >= WARN_FREE_VRAM_GB,
            f"{free_gb:.2f} GiB free of {total_gb:.2f} GiB (warn below {WARN_FREE_VRAM_GB})",
            warn=True,
        )
    )
    return out


def run_checks(profile: str, cwd: str | Path | None = None) -> list[Check]:
    cwd = cwd or os.getcwd()
    checks = [check_python(), check_filesystem(cwd)]
    checks.append(Check("platform", True, f"{platform.system()} {platform.release()}"))
    torch_check, torch = check_torch_import()
    checks.append(torch_check)
    if torch is None:
        return checks
    if profile == "cuda":
        checks.extend(cuda_checks(torch))
    else:
        checks.append(Check("cpu_profile", True, "GPU checks skipped"))
    return checks


def summarize(checks: list[Check]) -> tuple[bool, list[str]]:
    lines = []
    failed = False
    for c in checks:
        if c.ok:
            tag = "ok  "
        elif c.warn:
            tag = "WARN"
        else:
            tag = "FAIL"
            failed = True
        lines.append(f"[{tag}] {c.name:<16} {c.detail}")
    return not failed, lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--profile", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    args = ap.parse_args(argv)
    checks = run_checks(args.profile)
    ok, lines = summarize(checks)
    if args.json:
        print(json.dumps({"ok": ok, "checks": [asdict(c) for c in checks]}, indent=2))
    else:
        print("\n".join(lines))
        print("environment OK" if ok else "environment FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
