#!/usr/bin/env bash
# F9-01: GRPO (resumable) -> bundle -> fresh-process verify -> comparison report. Laptop GPU.
#
#   scripts/f9_01.sh            # after F8-02 (runs/t2_sft and artifacts/releases/t2 exist)
#
# Safe to re-run: GRPO resumes from runs/t2_grpo; the later steps are recomputed.
set -euo pipefail
cd "$(dirname "$0")/.."
ckpt=$(sed -n 's/^checkpoint: \([^ ]*\).*/\1/p' configs/release_t2_grpo.yaml)
step() { echo "=== $(date +%T) $*"; }

step "1/4 GRPO"
uv run python -m cheme_slm.posttrain.grpo --config configs/t2_grpo.yaml
[ -f "$ckpt" ] || { echo "expected $ckpt; runs/t2_grpo has $(cat runs/t2_grpo/latest)" >&2; exit 1; }
step "2/4 export bundle"
uv run python -m cheme_slm.inference.bundle --config configs/release_t2_grpo.yaml
step "3/4 verify in a fresh process"
uv run python -m cheme_slm.inference.bundle --verify artifacts/releases/t2_grpo
step "4/4 comparison (T1, T2 SFT, T2 GRPO and references on the frozen test items)"
uv run python -m cheme_slm.evaluation.application --config configs/comparison_t2_grpo.yaml \
  --out reports/comparison.md
step "done: reports/t2_grpo.md, artifacts/releases/t2_grpo, reports/comparison.md"
