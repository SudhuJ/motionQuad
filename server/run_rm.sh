#!/usr/bin/env bash
# On the SERVER, in tmux.  20k rerun on the remeshed stage-2 input (2026-12-12).
#   build : all QEx-based layouts in parallel (P_BUILD at a time)  -> cagefit/out/$LAYDIR/
#   repair: dissolve QEx doublets                                   -> cagefit/out/${LAYDIR}_fixed/
#   gate  : closed sphere, no degenerate faces, no doublets         -> layouts_rm_fixed/gate.json
#   eval  : rig_test (mean-shape pure LBS, surface metrics) for every passing layout, P_EVAL at a time
# usage: run_rm.sh [build] [repair] [gate] [eval]     (default: all four)
source "$(dirname "$0")/env.sh"
cd "$DQ/cagefit"
export LAYDIR=${LAYDIR:-layouts_rm} TAG=${TAG:-rm}
export DQ_REMESH=1 DQ_LAYOUT_DIR=$LAYDIR OMP_NUM_THREADS=2
PY="$DQ/.venv/bin/python"; L=out/${TAG:-rm}_run.log; mkdir -p out/$LAYDIR out/rm_logs
P_BUILD=${P_BUILD:-8}; P_EVAL=${P_EVAL:-5}
STEPS=${*:-build repair gate eval}
log() { echo "[$(date '+%F %T')] $*" | tee -a $L; }
for s in $STEPS; do case $s in
build)
  log "build start"
  { for x in artist marcias static_curvature; do echo "fine_pilot.py --set $x --budget 20000"; done
    for x in knoppel_curv kuramoto_curv winfree_curv knoppel_stretch kuramoto_stretch winfree_stretch; do
      echo "oscillator_layouts.py --budgets 20000 --only $x --prefix osc"; done
    for x in artist_tc_H artist_int_uniform artist_int_H; do echo "baselines.py stage2 --budgets 20000 --only $x"; done
  } | xargs -P "$P_BUILD" -I{} bash -c 'n=$(echo "{}" | tr " " "_" | tr -d "-" | cut -c1-80); nice -n 10 '"$PY"' {} > out/rm_logs/${TAG:-rm}_build_$n.log 2>&1; echo "[$(date +%T)] built rc=$? {}" >> '"$L"
  log "build done" ;;
repair)
  log "repair start"; $PY repair_layouts.py out/$LAYDIR/*_q20000.npz >> $L 2>&1; log "repair done" ;;
gate)
  log "gate"; $PY check_layouts.py out/${LAYDIR}_fixed/*_q20000.npz --json out/${LAYDIR}_fixed/gate.json >> $L 2>&1 ;;
eval)
  log "eval start"
  $PY -c "import json; g=json.load(open('out/${LAYDIR}_fixed/gate.json')); print('\n'.join(k.rsplit('_q',1)[0] for k,v in g.items() if v['pass']))" \
   | xargs -P "$P_EVAL" -I{} bash -c 'env -u DQ_REMESH -u DQ_LAYOUT_DIR nice -n 10 '"$PY"' rig_test.py --target lbs_mean --budgets 20000 --layouts {} --surface --layout-dir ${LAYDIR}_fixed --tag _${TAG:-rm}_{} > out/rm_logs/${TAG:-rm}_eval_{}.log 2>&1; echo "[$(date +%T)] evaluated rc=$? {}" >> '"$L"
  log "eval done" ;;
esac; done
log "ALL DONE ($STEPS)"
