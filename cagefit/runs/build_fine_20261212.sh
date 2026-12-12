#!/usr/bin/env bash
# 20k layouts for every method of the final evaluation (except NeurCross: retrain on kalpana first), on the laptop.
# Each step under a 5 GB cap; a failing step does not stop the others. Then the closed-manifold gate.
cd "$(dirname "$0")/.."
export DQ_LAYOUT_DIR=layouts_fine OMP_NUM_THREADS=4
L=out/layouts_fine/build.log
run() { echo "[$(date +%T)] START $*" >> $L
        systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 .venv/bin/python "$@" >> $L 2>&1
        echo "[$(date +%T)] END rc=$? $*" >> $L; }
run fine_pilot.py --set marcias --budget 20000
run fine_pilot.py --set static_curvature --budget 20000
run oscillator_layouts.py --budgets 20000
run baselines.py stage2 --budgets 20000
run baselines.py instant_meshes --budgets 20000
run baselines.py quadriflow --budgets 20000
run baselines.py feq --budgets 20000
echo "[$(date +%T)] GATE" >> $L
.venv/bin/python check_layouts.py out/layouts_fine/*_q20000.npz >> $L 2>&1
echo "[$(date +%T)] ALL DONE" >> $L
