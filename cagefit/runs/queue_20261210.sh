#!/usr/bin/env bash
# 2026-12-10: motion test of external remeshers + stage-2 variants (rigged cage, dFAUST then pure LBS)
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4
L="artist marcias static_curvature quadriflow instant_meshes feq artist_tc_H artist_int_uniform artist_int_H"
echo "[$(date)] rig dfaust baselines"
.venv/bin/python rig_test.py --target dfaust --budgets 1000 2500 --layouts $L --tag _baselines; echo "rc=$?"
echo "[$(date)] waiting for NeurCross training"
while [ ! -f out/baselines/neurcross_train.json ]; do sleep 60; done
cat out/baselines/neurcross_train.json; echo
echo "[$(date)] neurcross extraction"
.venv/bin/python baselines.py neurcross --budgets 1000 2500; echo "rc=$?"
.venv/bin/python rig_test.py --target dfaust --budgets 1000 2500 --layouts neurcross --tag _baselines_nc; echo "rc=$?"
echo "[$(date)] rig lbs baselines"
.venv/bin/python rig_test.py --target lbs --budgets 1000 2500 --layouts $L neurcross --tag _baselines; echo "rc=$?"
echo "[$(date)] QUEUE DONE"
