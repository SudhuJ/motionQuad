#!/usr/bin/env bash
# Oscillator fields (static vs motion reference) -> layouts -> rigged-cage motion tests
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4
L="osc_knoppel_curv osc_kuramoto_curv osc_winfree_curv osc_knoppel_stretch osc_kuramoto_stretch osc_winfree_stretch"
echo "[$(date)] layouts"
.venv/bin/python oscillator_layouts.py --budgets 1000 2500; echo "rc=$?"
for t in dfaust lbs; do
  echo "[$(date)] rig $t"
  .venv/bin/python rig_test.py --target $t --budgets 1000 2500 --layouts $L --tag _oscillator; echo "rc=$?"
done
echo "[$(date)] OSC DONE"
