#!/bin/bash
# Native reproduction on the selected tokens (full scenario length), both stacks, official controllers.
set -u
SEL=${SEL:-../out/selection_v0_nuplan-v1.0.json}
OUT=${OUT:-../out/dev_v1.0/native}
mkdir -p $OUT
export NUPLAN_VERSION=${NUPLAN_VERSION:-nuplan-v1.0} NUPLAN_DATA_ROOT=/data/jadebr/nuplan/dataset NUPLAN_MAPS_ROOT=/data/jadebr/nuplan/dataset/maps
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=../.venv/bin/python; TS="taskset -c 0-15,32-47"
i=0
for T in $($PY -c "import json;print(' '.join(p['token'] for p in json.load(open('$SEL'))['picked']))"); do
  i=$((i+1))
  CUDA_VISIBLE_DEVICES="" $TS $PY ../scripts/native_run.py --planner p2p_mpcc --token $T --out $OUT/p2p_tok$i.json > $OUT/p2p_tok$i.log 2>&1 &
  CUDA_VISIBLE_DEVICES=0 $TS $PY ../scripts/native_run.py --planner pcd --token $T --out $OUT/pcd_tok$i.json > $OUT/pcd_tok$i.log 2>&1 &
done
wait
echo native-done
