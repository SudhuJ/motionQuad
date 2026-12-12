#!/usr/bin/env bash
# NeurCross completion at 2.5k (1k: QEx fails on this field, recorded as failed)
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=4 NC_TIMEOUT=1200 NC_TRIES=4
echo "[$(date)] neurcross extraction q2500"
.venv/bin/python baselines.py neurcross --budgets 2500; echo "rc=$?"
for t in dfaust lbs; do
  echo "[$(date)] rig $t neurcross"
  .venv/bin/python rig_test.py --target $t --budgets 2500 --layouts neurcross --tag _baselines_nc; echo "rc=$?"
done
echo "[$(date)] NC DONE"
