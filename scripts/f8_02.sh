#!/usr/bin/env bash
# F8-02: T2 SFT -> bundle -> fresh-process verify -> comparison report. Laptop GPU.
#
#   scripts/f8_02.sh            # after `python -m cheme_slm.tools.import_run` has filled runs/t2
#
# Safe to re-run: SFT resumes from (or reuses) runs/t2_sft; the later steps are recomputed.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$(sed -n 's/^  base_checkpoint: \([^ ]*\).*/\1/p' configs/t2_sft.yaml)
sft=$(sed -n 's/^checkpoint: \([^ ]*\).*/\1/p' configs/release_t2.yaml)
[ -f "$base" ] || { echo "missing $base: import the Colab run first (docs/colab_t2.md §6)" >&2; exit 1; }
step() { echo "=== $(date +%T) $*"; }

step "1/4 SFT"
uv run python -m cheme_slm.posttrain.sft --config configs/t2_sft.yaml
[ -f "$sft" ] || { echo "expected $sft; runs/t2_sft has $(cat runs/t2_sft/latest)" >&2; exit 1; }
step "2/4 export bundle"
uv run python -m cheme_slm.inference.bundle --config configs/release_t2.yaml
step "3/4 verify in a fresh process"
uv run python -m cheme_slm.inference.bundle --verify artifacts/releases/t2
step "4/4 comparison (T1, T2 and references on the frozen test items)"
uv run python -m cheme_slm.evaluation.application --config configs/comparison_t2.yaml \
  --out reports/comparison.md
step "done: reports/t2_sft.md, artifacts/releases/t2, reports/comparison.md"
