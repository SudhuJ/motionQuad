#!/usr/bin/env bash
# Oscillator motion tests, dFAUST and pure LBS in parallel (layouts already built by queue_osc_20261210.sh)
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3
L="osc_knoppel_curv osc_kuramoto_curv osc_winfree_curv osc_knoppel_stretch osc_kuramoto_stretch osc_winfree_stretch"
echo "[$(date)] rig dfaust + lbs in parallel"
.venv/bin/python rig_test.py --target dfaust --budgets 1000 2500 --layouts $L --tag _oscillator > out/rig_osc_dfaust.log 2>&1 &
.venv/bin/python rig_test.py --target lbs --budgets 1000 2500 --layouts $L --tag _oscillator > out/rig_osc_lbs.log 2>&1 &
wait
echo "[$(date)] OSC DONE"; tail -14 out/rig_osc_dfaust.log; tail -14 out/rig_osc_lbs.log
