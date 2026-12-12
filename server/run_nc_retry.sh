#!/usr/bin/env bash
# On the SERVER: NeurCross native, same gate-retry rule as the QEx layouts (keep the closest closed sphere within 10%
# of budget). 6 requests per input in parallel. $@ = input resolutions in mm.
source "$(dirname "$0")/env.sh"; cd "$DQ/cagefit"; PY="$DQ/.venv/bin/python"; L=out/rs_run.log
export OMP_NUM_THREADS=1
for mm in "$@"; do (
  d=layouts_nc$mm; mkdir -p out/$d; rm -f out/$d/neurcross_q20000.npz
  DQ_GATE_RETRY=1 NC_INPUT=out/nc_input_${mm}mm.npz DQ_LAYOUT_DIR=$d NC_TIMEOUT=10800 \
    NC_PARALLEL=${REQS:-1.08,1.11,1.14,1.17,1.20,1.23} $PY baselines.py neurcross --budgets 20000 > out/rm_logs/nc_retry_$mm.log 2>&1
  if [ -s out/$d/neurcross_q20000.npz ]; then
    $PY repair_layouts.py out/$d/neurcross_q20000.npz >> $L 2>&1
    $PY check_layouts.py out/${d}_fixed/neurcross_q20000.npz --json out/${d}_fixed/gate.json >> out/rm_logs/nc_retry_$mm.log 2>&1
    echo "[$(date '+%F %T')] nc retry $mm: $(grep -E '^neurcross' out/rm_logs/nc_retry_$mm.log | tail -1)" >> $L
    if $PY -c "import json,sys; sys.exit(0 if json.load(open('out/${d}_fixed/gate.json'))['neurcross_q20000']['pass'] else 1)"; then
      OMP_NUM_THREADS=2 env -u DQ_REMESH -u DQ_LAYOUT_DIR nice -n 10 $PY rig_test.py --target lbs_mean --budgets 20000 \
        --layouts neurcross --surface --layout-dir ${d}_fixed --tag _rs_nc_$mm > out/rm_logs/rs_eval_nc_$mm.log 2>&1
      echo "[$(date '+%F %T')] nc retry $mm: evaluated rc=$?" >> $L
    fi
  else echo "[$(date '+%F %T')] nc retry $mm: no closed result" >> $L; fi ) &
done; wait
