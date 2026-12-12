#!/usr/bin/env bash
# On the SERVER: rebuild the layouts that failed the 20k gate at finer uniform budgets; gate each.
source "$(dirname "$0")/env.sh"; cd "$DQ/cagefit"
export DQ_REMESH=1 DQ_LAYOUT_DIR=layouts_rm OMP_NUM_THREADS=2
PY="$DQ/.venv/bin/python"; L=out/budget_probe.log
for B in 30000 40000; do
  { echo "fine_pilot.py --set static_curvature --budget $B"
    for x in knoppel_curv knoppel_stretch kuramoto_stretch winfree_curv winfree_stretch; do echo "oscillator_layouts.py --budgets $B --only $x --prefix osc"; done
    echo "baselines.py stage2 --budgets $B --only artist_int_uniform"
  } | xargs -P 7 -I{} bash -c 'nice -n 10 '"$PY"' {} > /dev/null 2>&1; echo "[$(date +%T)] built rc=$? {}" >> '"$L"
  $PY repair_layouts.py out/layouts_rm/*_q$B.npz >> $L 2>&1
  $PY check_layouts.py out/layouts_rm_fixed/*_q$B.npz --json out/layouts_rm_fixed/gate_q$B.json >> $L 2>&1
done
echo "[$(date +%T)] PROBE DONE" >> $L
