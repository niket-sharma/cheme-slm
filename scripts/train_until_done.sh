#!/usr/bin/env bash
# Run a pretraining config to completion with auto-resume (F8-01).
#
#   scripts/train_until_done.sh configs/t2_151m.yaml runs/t2
#
# The trainer stops itself at the budget's per-process max_minutes and checkpoints every 30 min;
# this loop resumes from the latest checkpoint until the log says the run consumed its tokens.
# A crash (non-zero exit) is retried after a pause, at most MAX_FAILURES times in a row, so a
# persistent error (bad config, out of memory) stops instead of looping forever.
set -uo pipefail
cfg=${1:?config}; run_dir=${2:?run dir}
MAX_FAILURES=${MAX_FAILURES:-3}
log="$run_dir/train.log"
mkdir -p "$run_dir"
failures=0
while true; do
  echo "=== $(date -Is) start/resume" >> "$log"
  uv run python -m cheme_slm.train.cli --config "$cfg" --run-dir "$run_dir" --resume >> "$log" 2>&1
  code=$?
  if tail -n 5 "$log" | grep -q "stopped: total_tokens"; then
    echo "=== $(date -Is) done" >> "$log"
    exit 0
  fi
  if [ "$code" -ne 0 ]; then
    failures=$((failures + 1))
    echo "=== $(date -Is) exit $code (failure $failures/$MAX_FAILURES)" >> "$log"
    [ "$failures" -ge "$MAX_FAILURES" ] && exit "$code"
    sleep 120
  else
    failures=0   # a clean stop (time budget): resume immediately
  fi
done
