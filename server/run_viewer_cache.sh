#!/usr/bin/env bash
# On the SERVER (2026-12-12): viewer motion cache for the final 20k layouts (lbs_mean, held-out motion set 50002).
# Collects every gate-passing 20k layout into out/layouts_final20k/, then caches 5 layouts in parallel.
source "$(dirname "$0")/env.sh"; cd "$DQ/cagefit"; PY="$DQ/.venv/bin/python"
F=out/layouts_final20k; mkdir -p $F
$PY - <<'P'
import json, shutil
from pathlib import Path
O = Path("out"); F = O / "layouts_final20k"
g = {**json.load(open(O / "layouts_rs_fixed/gate.json")), **json.load(open(O / "layouts_rs_fixed/gate_retry.json"))}
for k, v in g.items():
    if v["pass"]:
        shutil.copy(O / "layouts_rs_fixed" / f"{k}.npz", F / f"{k}.npz")
for mm in (10, 12, 15, 20):
    gj = O / f"layouts_nc{mm}_fixed/gate.json"
    if gj.exists() and json.load(open(gj))["neurcross_q20000"]["pass"]:
        shutil.copy(O / f"layouts_nc{mm}_fixed/neurcross_q20000.npz", F / f"neurcross_{mm}mm_q20000.npz")
print(sorted(p.name for p in F.glob("*.npz")))
P
ls $F/*.npz | xargs -n1 basename | sed 's/_q20000.npz//' | xargs -P 5 -I{} bash -c 'OMP_NUM_THREADS=2 env -u DQ_REMESH -u DQ_LAYOUT_DIR nice -n 10 '"$PY"' viewer_cache.py --target lbs_mean --layout-dir layouts_final20k --budgets 20000 --cache-name lbs_mean_q20k --layouts {} > out/rm_logs/vc_{}.log 2>&1'
echo "VIEWER CACHE DONE $(date +%T)"; du -sh out/viewer_cache/lbs_mean_q20k
