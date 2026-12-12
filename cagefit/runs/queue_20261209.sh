#!/usr/bin/env bash
# Sequential queue (2026-12-09): tube-patch extensions, then the missing rigged-cage rows.
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1
mkdir -p out/tube_patch2
echo "[$(date)] tube_patch2 full"; uv run tube_patch2.py full --workers 7 > out/tube_patch2/full.log 2>&1; echo "tube rc=$?"
REST="perturbed_r4_s0 perturbed_r4_s1 perturbed_r4_s2 static_curvature marcias segment_random_s0 segment_random_s1 segment_random_s2"
ALL="artist perturbed_r1_s0 perturbed_r1_s2 perturbed_r2_s0 perturbed_r2_s1 perturbed_r2_s2 $REST"
export OMP_NUM_THREADS=4
for t in dfaust smplfit; do
  echo "[$(date)] rig $t 2500 completion"; uv run rig_test.py --target $t --budgets 2500 --layouts $REST --tag _b2500rest > out/rig_${t}_b2500rest.log 2>&1; echo "rig $t rc=$?"
done
echo "[$(date)] rig lbs all"; uv run rig_test.py --target lbs --budgets 1000 2500 --layouts $ALL --tag _all > out/rig_lbs_all.log 2>&1; echo "rig lbs rc=$?"
echo "[$(date)] QUEUE DONE"
