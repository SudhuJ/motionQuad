#!/usr/bin/env bash
# LBS part of the final evaluation, restarted after an OOM kill: q1000 now, q2500 once the dFAUST job (pid 2726856) ends
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=3
L="artist marcias static_curvature artist_tc_H artist_int_uniform artist_int_H quadriflow instant_meshes neurcross feq osc_knoppel_curv osc_kuramoto_curv osc_winfree_curv osc_knoppel_stretch osc_kuramoto_stretch osc_winfree_stretch"
echo "[$(date)] lbs q1000"
.venv/bin/python rig_test.py --target lbs --budgets 1000 --layouts $L --surface --tag _final_q1000 > out/rig_final_lbs_q1000.log 2>&1 &
while kill -0 2726856 2>/dev/null; do sleep 30; done
echo "[$(date)] dfaust done; lbs q2500"
.venv/bin/python rig_test.py --target lbs --budgets 2500 --layouts $L --surface --tag _final_q2500 > out/rig_final_lbs_q2500.log 2>&1
wait
echo "[$(date)] LBS DONE"
