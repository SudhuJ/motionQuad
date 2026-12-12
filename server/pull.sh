#!/usr/bin/env bash
# Server -> laptop: results only. Run on the LAPTOP:  server/pull.sh [-n]
set -euo pipefail
HOST=${DQ_HOST:?set DQ_HOST=user@server first}
DST=${DQ_DST:-deform_quads}
cd "$(dirname "$0")/.."
rsync -rtv ${1:-} --include='*/' --include='*.json' --include='*.log' --include='*.npz' --exclude='*' \
  "$HOST:$DST/cagefit/out/" cagefit/out/
