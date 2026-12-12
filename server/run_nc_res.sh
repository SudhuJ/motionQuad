#!/usr/bin/env bash
# On the SERVER (2026-12-12): NeurCross with its OWN learned field and native extractor (libigl MIQ + QEx), on
# coarser input meshes, because native MIQ does not finish on the 7 mm remesh. Inputs: isotropic 10/12/15/20 mm
# remeshes, plus the original SMPL triangles (qex_check, already extracted: 19990 faces). Each: 3 requests in
# parallel -> repair -> gate -> eval if it passes. Resumable.
source "$(dirname "$0")/env.sh"; cd "$DQ/cagefit"; PY="$DQ/.venv/bin/python"; L=out/rs_run.log
export OMP_NUM_THREADS=2
one() {  # $1 = mm
  d=layouts_nc$1
  mkdir -p out/$d
  [ -s out/$d/neurcross_q20000.npz ] || NC_INPUT=out/nc_input_$1mm.npz DQ_LAYOUT_DIR=$d NC_TIMEOUT=10800 \
      NC_PARALLEL=1.0,1.17,1.3 $PY baselines.py neurcross --budgets 20000 > out/rm_logs/nc_res_$1.log 2>&1
  gate $d $1
}
gate() {  # $1 = layout dir, $2 = tag
  [ -s out/$1/neurcross_q20000.npz ] || { echo "[$(date '+%F %T')] nc $2: no layout" >> $L; return; }
  $PY repair_layouts.py out/$1/neurcross_q20000.npz >> $L 2>&1
  $PY check_layouts.py out/$1_fixed/neurcross_q20000.npz --json out/$1_fixed/gate.json >> out/rm_logs/nc_res_$2.log 2>&1
  echo "[$(date '+%F %T')] nc $2: $(grep -E '^neurcross' out/rm_logs/nc_res_$2.log | tail -1)" >> $L
  if $PY -c "import json,sys; sys.exit(0 if json.load(open('out/$1_fixed/gate.json'))['neurcross_q20000']['pass'] else 1)"; then
    [ -s out/rig_test_lbs_mean_rs_nc_$2.json ] || env -u DQ_REMESH -u DQ_LAYOUT_DIR nice -n 10 $PY rig_test.py --target lbs_mean \
      --budgets 20000 --layouts neurcross --surface --layout-dir $1_fixed --tag _rs_nc_$2 > out/rm_logs/rs_eval_nc_$2.log 2>&1
    echo "[$(date '+%F %T')] nc $2: evaluated rc=$?" >> $L
  fi
}
echo "[$(date '+%F %T')] nc_res start" >> $L
gate qex_check smplorig &
for mm in 10 12 15 20; do one $mm & done
wait; echo "[$(date '+%F %T')] NC_RES DONE" >> $L
