#!/usr/bin/env bash
# Laptop -> server. Run on the LAPTOP from anywhere:  server/push.sh [-n]   (-n = dry run, lists files, copies nothing)
# Copies only what server/files.txt and server/out_files.txt name (data symlinks are followed, -L).
set -euo pipefail
HOST=${DQ_HOST:?set DQ_HOST=user@server first}
DST=${DQ_DST:-deform_quads}
cd "$(dirname "$0")/.."
DRY=${1:-}
rsync -rLtv $DRY --files-from=server/files.txt --exclude-from=server/excludes.txt . "$HOST:$DST/"
rsync -rLtv $DRY --files-from=server/out_files.txt . "$HOST:$DST/"
rsync -Ltv $DRY --mkpath "$(command -v uv)" "$HOST:$DST/.uv/bin/"
