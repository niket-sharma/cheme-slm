#!/usr/bin/env bash
# Pack the repo and the frozen shards for the Colab T2 run (F8-01). Guide: docs/colab_t2.md.
#
#   scripts/pack_for_colab.sh [OUT_DIR]      # default: ~/cheme-slm-colab
#   CODE_ONLY=1 scripts/pack_for_colab.sh ...  # code update only; the shards on Drive stay valid
#
# Writes two files that you upload to Google Drive yourself (this script uploads nothing):
#   cheme-slm-code.tar.gz   working tree with .git (provenance records the commit), the frozen
#                           tokenizer and runs/t1/gate_model.json (the scale gate's reference).
#                           Only git-tracked files plus .git: plan/ (local only), data/,
#                           runs/, .venv and caches stay behind.
#   cheme-slm-shards.tar    data/shards (~4.9 GB; the loader re-checks every shard's sha256).
set -euo pipefail
cd "$(dirname "$0")/.."
out=${1:-"$HOME/cheme-slm-colab"}
mkdir -p "$out"

if [ -n "$(git status --porcelain)" ]; then
  echo "error: uncommitted changes; commit first so the run's provenance names the real code" >&2
  git status --short >&2
  exit 1
fi
for f in data/shards/manifest.json runs/t1/gate_model.json artifacts/tokenizer; do
  [ -e "$f" ] || { echo "error: missing $f" >&2; exit 1; }
done

echo "packing code ($(git rev-parse --short HEAD)) -> $out/cheme-slm-code.tar.gz"
list=$(mktemp)
{ git ls-files; echo .git; echo runs/t1/gate_model.json; echo runs/t1/eval.jsonl; } > "$list"
tar -czf "$out/cheme-slm-code.tar.gz" --transform 's,^,cheme-slm/,' -T "$list"
rm -f "$list"

if [ "${CODE_ONLY:-0}" = 1 ]; then
  ( cd "$out" && sha256sum cheme-slm-code.tar.gz > SHA256SUMS.code )
else
  echo "packing shards -> $out/cheme-slm-shards.tar"
  tar -cf "$out/cheme-slm-shards.tar" data/shards
  ( cd "$out" && sha256sum cheme-slm-code.tar.gz cheme-slm-shards.tar > SHA256SUMS )
fi
ls -lh "$out"
echo "next: upload the folder $out to Google Drive as MyDrive/cheme-slm-colab (docs/colab_t2.md)"
