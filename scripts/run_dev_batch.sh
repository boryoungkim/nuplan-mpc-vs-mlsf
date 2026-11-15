#!/bin/bash
# Development batch on the selected tokens (selection_v0): native reproduction (3 tokens x 2 stacks) + paired pilot.
set -u
SEL=${SEL:-../out/selection_v0_nuplan-v1.0.json}
OUT=${OUT:-../out/dev_v1.0}
mkdir -p $OUT/native $OUT/pilot_p2p $OUT/pilot_pcd
export NUPLAN_VERSION=${NUPLAN_VERSION:-nuplan-v1.0} NUPLAN_DATA_ROOT=/data/jadebr/nuplan/dataset NUPLAN_MAPS_ROOT=/data/jadebr/nuplan/dataset/maps
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=../.venv/bin/python
TOKS=$($PY -c "import json;print(' '.join(p['token'] for p in json.load(open('$SEL'))['picked']))")
SIDE1=$($PY -c "import json;print(json.load(open('$SEL'))['picked'][0]['side'])")
TOK1=$(echo $TOKS | cut -d' ' -f1)
TS="taskset -c 0-15,32-47"
i=0
for T in $TOKS; do
  i=$((i+1))
  CUDA_VISIBLE_DEVICES="" $TS $PY ../scripts/native_run.py --planner p2p_mpcc --token $T --out $OUT/native/p2p_tok$i.json 2>&1 | grep '^{"planner"' > $OUT/native/p2p_tok$i.log &
  CUDA_VISIBLE_DEVICES=0 $TS $PY ../scripts/native_run.py --planner pcd --token $T --out $OUT/native/pcd_tok$i.json 2>&1 | grep '^{"planner"' > $OUT/native/pcd_tok$i.log &
done
CUDA_VISIBLE_DEVICES="" $TS $PY ../scripts/run_pilot.py --world nuplan --planner p2p_mpcc --token $TOK1 --side $SIDE1 \
   --run-id pilot-s2gap-x-obsdelay-v0-$NUPLAN_VERSION --out $OUT/pilot_p2p > $OUT/pilot_p2p/stdout.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 $TS $PY ../scripts/run_pilot.py --world nuplan --planner pcd --token $TOK1 --side $SIDE1 \
   --run-id pilot-s2gap-x-obsdelay-v0-$NUPLAN_VERSION --out $OUT/pilot_pcd > $OUT/pilot_pcd/stdout.log 2>&1 &
wait
echo DONE
