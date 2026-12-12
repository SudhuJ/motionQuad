#!/usr/bin/env bash
# On the SERVER (2026-12-12, after kalpana's reboot): resumable. Evaluates every gate-passing layouts_rs layout
# whose result JSON is missing, runs the gate-checked retries for the 5 failing ones (skipped if gate_retry.json
# exists), and NeurCross on the remesh (skipped if its layout exists). Safe to re-run after any interruption.
source "$(dirname "$0")/env.sh"; cd "$DQ/cagefit"; PY="$DQ/.venv/bin/python"; L=out/rs_run.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
evalpass() {  # $1 = gate json
  $PY -c "import json,sys; g=json.load(open('$1')); print('\n'.join(k.rsplit('_q',1)[0] for k,v in g.items() if v['pass']))" \
  | while read x; do [ -s out/rig_test_lbs_mean_rs_$x.json ] || echo $x; done \
  | xargs -r -P 5 -I{} bash -c 'env -u DQ_REMESH -u DQ_LAYOUT_DIR nice -n 10 '"$PY"' rig_test.py --target lbs_mean --budgets 20000 --layouts {} --surface --layout-dir layouts_rs_fixed --tag _rs_{} > out/rm_logs/rs_eval_{}.log 2>&1'
}
log "resume start"
( log "eval (first gate) start"; OMP_NUM_THREADS=2 evalpass out/layouts_rs_fixed/gate.json; log "eval (first gate) done" ) &
( if [ ! -s out/layouts_rs_fixed/gate_retry.json ]; then
    export DQ_REMESH=1 DQ_SPREAD=1 DQ_GATE_RETRY=1 DQ_LAYOUT_DIR=layouts_rs OMP_NUM_THREADS=2
    log "retry build start"
    { echo "fine_pilot.py --set artist --budget 20000"
      for x in knoppel_curv knoppel_stretch kuramoto_curv kuramoto_stretch; do echo "oscillator_layouts.py --budgets 20000 --only $x --prefix osc"; done
    } | xargs -P 5 -I{} bash -c 'n=$(echo "{}" | tr " " "_" | tr -d "-" | cut -c1-80); nice -n 10 '"$PY"' {} > out/rm_logs/rs_retry_$n.log 2>&1'
    F="artist osc_knoppel_curv osc_knoppel_stretch osc_kuramoto_curv osc_kuramoto_stretch"
    $PY repair_layouts.py $(for x in $F; do echo out/layouts_rs/${x}_q20000.npz; done) >> $L 2>&1
    $PY check_layouts.py $(for x in $F; do echo out/layouts_rs_fixed/${x}_q20000.npz; done) --json out/layouts_rs_fixed/gate_retry.json >> $L 2>&1
  fi
  log "retry eval start"; OMP_NUM_THREADS=2 evalpass out/layouts_rs_fixed/gate_retry.json; log "retry eval done" ) &
( if [ ! -s out/layouts_rs/neurcross_q20000.npz ]; then
    log "neurcross start"
    DQ_REMESH=1 DQ_SPREAD=1 DQ_LAYOUT_DIR=layouts_rs NC_TIMEOUT=7200 OMP_NUM_THREADS=2 NC_PARALLEL=1.0,1.08,1.16,1.25,1.35 \
      $PY baselines.py neurcross --budgets 20000 > out/rs_neurcross.log 2>&1
  fi
  if [ -s out/layouts_rs/neurcross_q20000.npz ]; then
    $PY repair_layouts.py out/layouts_rs/neurcross_q20000.npz >> $L 2>&1
    $PY check_layouts.py out/layouts_rs_fixed/neurcross_q20000.npz --json out/layouts_rs_fixed/gate_nc.json >> $L 2>&1
    OMP_NUM_THREADS=2 evalpass out/layouts_rs_fixed/gate_nc.json
  fi
  log "neurcross done" ) &
wait; log "RESUME DONE"
