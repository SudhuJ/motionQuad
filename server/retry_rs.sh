#!/usr/bin/env bash
# On the SERVER: rebuild the layouts that failed the layouts_rs gate, with gate-in-the-loop retries; then repair,
# gate and evaluate those that pass. Same stage 2 as layouts_rs (remesh + dipoles + spread).
source "$(dirname "$0")/env.sh"; cd "$DQ/cagefit"; PY="$DQ/.venv/bin/python"; L=out/rs_run.log
export DQ_REMESH=1 DQ_SPREAD=1 DQ_GATE_RETRY=1 DQ_LAYOUT_DIR=layouts_rs OMP_NUM_THREADS=2
echo "[$(date '+%F %T')] retry build start" >> $L
{ echo "fine_pilot.py --set artist --budget 20000"
  for x in knoppel_curv knoppel_stretch kuramoto_curv kuramoto_stretch; do echo "oscillator_layouts.py --budgets 20000 --only $x --prefix osc"; done
} | xargs -P 5 -I{} bash -c 'n=$(echo "{}" | tr " " "_" | tr -d "-" | cut -c1-80); nice -n 10 '"$PY"' {} > out/rm_logs/rs_retry_$n.log 2>&1'
F="artist osc_knoppel_curv osc_knoppel_stretch osc_kuramoto_curv osc_kuramoto_stretch"
$PY repair_layouts.py $(for x in $F; do echo out/layouts_rs/${x}_q20000.npz; done) >> $L 2>&1
$PY check_layouts.py $(for x in $F; do echo out/layouts_rs_fixed/${x}_q20000.npz; done) --json out/layouts_rs_fixed/gate_retry.json >> $L 2>&1
echo "[$(date '+%F %T')] retry eval start" >> $L
$PY -c "import json; g=json.load(open('out/layouts_rs_fixed/gate_retry.json')); print('\n'.join(k.rsplit('_q',1)[0] for k,v in g.items() if v['pass']))" \
 | xargs -P 5 -I{} bash -c 'env -u DQ_REMESH -u DQ_LAYOUT_DIR nice -n 10 '"$PY"' rig_test.py --target lbs_mean --budgets 20000 --layouts {} --surface --layout-dir layouts_rs_fixed --tag _rs_{} > out/rm_logs/rs_eval_{}.log 2>&1'
echo "[$(date '+%F %T')] RETRY DONE" >> $L
