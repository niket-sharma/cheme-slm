"""Compare the instantiated unique-parameter count with the analytic one and `--expect`.

uv run python -m cheme_slm.model.count_params --config configs/t1_50m.yaml --expect 50608128
"""

from __future__ import annotations

import argparse
import sys

import torch

from cheme_slm.config import ModelConfig, load_model_config
from cheme_slm.model.decoder import Decoder


def instantiated_count(cfg: ModelConfig) -> int:
    with torch.device("meta"):
        model = Decoder(cfg)
    return model.num_unique_params()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--expect", type=int, default=None)
    args = ap.parse_args(argv)
    cfg = load_model_config(args.config)
    analytic = cfg.param_count()
    actual = instantiated_count(cfg)
    print(f"analytic:     {analytic:>13,}")
    print(f"instantiated: {actual:>13,}")
    ok = analytic == actual
    if args.expect is not None:
        print(f"expected:     {args.expect:>13,}")
        ok = ok and actual == args.expect
    print("MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
