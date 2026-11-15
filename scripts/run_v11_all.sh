#!/bin/bash
# Full development pipeline on nuPlan v1.1 mini (same rule / grid / code as the v1.0 run).
# Run from nuplan_poc/build.
set -u
ZIP=/data/jadebr/nuplan/downloads/nuplan-v1.1_mini.zip
DST=/data/jadebr/nuplan/dataset/nuplan-v1.1/splits/mini
export NUPLAN_VERSION=nuplan-v1.1 NUPLAN_DATA_ROOT=/data/jadebr/nuplan/dataset NUPLAN_MAPS_ROOT=/data/jadebr/nuplan/dataset/maps
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
PY=../.venv/bin/python; TS="taskset -c 0-15,32-47"
OUT=../out/dev_v1.1
mkdir -p $OUT

echo "[1] extract $(date +%T)"
mkdir -p $DST
if [ "$(ls $DST/*.db 2>/dev/null | wc -l)" = "0" ]; then
  $TS unzip -q -j $ZIP "*.db" -d $DST
fi
echo "dbs: $(ls $DST/*.db | wc -l)"

echo "[2] check $(date +%T)"
$PY ../scripts/check_nuplan_data.py 2>&1 | grep -v -i warn | tail -3

echo "[3] select (rule v0) $(date +%T)"
$TS $PY ../scripts/select_scenarios.py --out ../out/selection_v0_nuplan-v1.1.json 2>&1 | grep -v -i warn | grep '"token"\|scenarios_total\|checked_reasons' -A0
SEL=../out/selection_v0_nuplan-v1.1.json
TOK1=$($PY -c "import json;print(json.load(open('$SEL'))['picked'][0]['token'])")
SIDE1=$($PY -c "import json;print(json.load(open('$SEL'))['picked'][0]['side'])")

echo "[4] no-op on $TOK1 $(date +%T)"
NUPLAN_VERSION=nuplan-v1.1 ../scripts/noop_real.sh $TOK1 $OUT/noop_real 2>&1 | grep -v -i warn | tail -8

echo "[5] native + pilot $(date +%T)"
SEL=$SEL OUT=$OUT/native NUPLAN_VERSION=nuplan-v1.1 ../scripts/run_native_batch.sh > $OUT/native_batch.log 2>&1 &
mkdir -p $OUT/pilot_p2p $OUT/pilot_pcd
CUDA_VISIBLE_DEVICES="" $TS $PY ../scripts/run_pilot.py --world nuplan --planner p2p_mpcc --token $TOK1 --side $SIDE1 \
   --run-id pilot-s2gap-x-obsdelay-v0-nuplan-v1.1 --out $OUT/pilot_p2p > $OUT/pilot_p2p/stdout.log 2>&1 &
CUDA_VISIBLE_DEVICES=0 $TS $PY ../scripts/run_pilot.py --world nuplan --planner pcd --token $TOK1 --side $SIDE1 \
   --run-id pilot-s2gap-x-obsdelay-v0-nuplan-v1.1 --out $OUT/pilot_pcd > $OUT/pilot_pcd/stdout.log 2>&1 &
wait
echo "[6] summary $(date +%T)"
$PY ../scripts/summarize_dev.py $OUT > $OUT/SUMMARY.md 2>&1
$PY ../scripts/accel_demand.py $OUT > $OUT/ACCEL.md 2>&1
echo ALL-DONE
