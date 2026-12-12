#!/usr/bin/env bash
# On the SERVER: NeurCross extraction. (1) check: original SMPL mesh, request 23375 (laptop gave 19990 faces);
# (2) remeshed input, several requests in parallel; then doublets + gate.
source "$(dirname "$0")/env.sh"; cd "$DQ/cagefit"; PY="$DQ/.venv/bin/python"; L=out/nc_run.log
export OMP_NUM_THREADS=2 NC_TIMEOUT=7200
echo "[$(date +%T)] start" >> $L
( DQ_LAYOUT_DIR=qex_check NC_PARALLEL=1.16875 $PY baselines.py neurcross --budgets 20000 > out/nc_check.log 2>&1; echo "[$(date +%T)] check done" >> $L ) &
DQ_REMESH=1 DQ_LAYOUT_DIR=layouts_rm NC_PARALLEL=${NC_PARALLEL:-1.0,1.08,1.16,1.25,1.35} $PY baselines.py neurcross --budgets 20000 >> $L 2>&1
$PY repair_layouts.py out/layouts_rm/neurcross_q20000.npz >> $L 2>&1
$PY check_layouts.py out/layouts_rm_fixed/neurcross_q20000.npz --json out/layouts_rm_fixed/gate_neurcross.json >> $L 2>&1
wait; echo "[$(date +%T)] NC DONE" >> $L
