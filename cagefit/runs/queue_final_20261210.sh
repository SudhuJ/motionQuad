#!/usr/bin/env bash
# Final report evaluation: all methods, rigged cage + surface distance + stretch, dFAUST and pure LBS
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2
L="artist marcias static_curvature artist_tc_H artist_int_uniform artist_int_H quadriflow instant_meshes neurcross feq osc_knoppel_curv osc_kuramoto_curv osc_winfree_curv osc_knoppel_stretch osc_kuramoto_stretch osc_winfree_stretch"
echo "[$(date)] start"
.venv/bin/python rig_test.py --target dfaust --budgets 1000 2500 --layouts $L --surface --tag _final > out/rig_final_dfaust.log 2>&1 &
.venv/bin/python rig_test.py --target lbs --budgets 1000 --layouts $L --surface --tag _final_q1000 > out/rig_final_lbs_q1000.log 2>&1 &
.venv/bin/python rig_test.py --target lbs --budgets 2500 --layouts $L --surface --tag _final_q2500 > out/rig_final_lbs_q2500.log 2>&1 &
wait
echo "[$(date)] FINAL DONE"
