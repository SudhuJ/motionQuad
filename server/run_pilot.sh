#!/usr/bin/env bash
# On the SERVER, inside tmux. (1) 1k reproduction of rig_test_lbs_final_q1000 (artist) with the 2026-12-11 normal_eq;
# (2) 20k pilot: artist layout, mean-shape pure LBS. Both niced; logs in cagefit/out/.
source "$(dirname "$0")/env.sh"
cd "$DQ/cagefit"
PY="$DQ/.venv/bin/python"
T="/usr/bin/time -v"; command -v /usr/bin/time >/dev/null || T=""
echo "[$(date)] start" | tee -a out/server_jobs.log
nice -n 10 $T "$PY" rig_test.py --target lbs --budgets 1000 --layouts artist --surface --tag _repro_q1000 \
  > out/repro_q1000.log 2>&1 &
nice -n 10 $T "$PY" rig_test.py --target lbs_mean --budgets 20000 --layouts artist --surface \
  --layout-dir layouts_fine --tag _pilot20k > out/pilot20k.log 2>&1 &
wait
echo "[$(date)] done" | tee -a out/server_jobs.log
