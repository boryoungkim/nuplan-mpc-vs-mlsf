#!/bin/bash
# No-op regression on one real nuPlan scenario: native x2 (determinism) + envctl-all-OFF, both stacks, full scenario.
set -u
TOK=${1:-2021.05.12.23.36.44_veh-35_02035_02387:e031141e20f95eb9}
OUT=${2:-../out/noop_real}
mkdir -p $OUT
export NUPLAN_VERSION=${NUPLAN_VERSION:-nuplan-v1.0} NUPLAN_DATA_ROOT=/data/jadebr/nuplan/dataset NUPLAN_MAPS_ROOT=/data/jadebr/nuplan/dataset/maps
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=../.venv/bin/python
run() { taskset -c 0-15,32-47 $PY ../scripts/native_run.py --token $TOK --steps 150 "$@" 2>&1 | grep '^{"planner"' ; }
CUDA_VISIBLE_DEVICES="" run --planner p2p_mpcc --out $OUT/p2p_native_a.json > $OUT/p2p_native_a.log &
CUDA_VISIBLE_DEVICES="" run --planner p2p_mpcc --out $OUT/p2p_native_b.json > $OUT/p2p_native_b.log &
CUDA_VISIBLE_DEVICES="" run --planner p2p_mpcc --envctl-off --out $OUT/p2p_envoff.json > $OUT/p2p_envoff.log &
CUDA_VISIBLE_DEVICES=0 run --planner pcd --out $OUT/pcd_native_a.json > $OUT/pcd_native_a.log &
CUDA_VISIBLE_DEVICES=0 run --planner pcd --out $OUT/pcd_native_b.json > $OUT/pcd_native_b.log &
CUDA_VISIBLE_DEVICES=0 run --planner pcd --envctl-off --out $OUT/pcd_envoff.json > $OUT/pcd_envoff.log &
wait
for s in p2p pcd; do
  echo "== $s native a vs b";   $PY ../scripts/compare_traces.py $OUT/${s}_native_a.json $OUT/${s}_native_b.json
  echo "== $s native a vs envctl-off"; $PY ../scripts/compare_traces.py $OUT/${s}_native_a.json $OUT/${s}_envoff.json
done
