#!/bin/bash
# P1 / P2 / A9 measurement-system diagnostics (plan: protocol/diag/P1P2A9_PLAN.md, tag diag/p1p2a9/v1).
# Development scenes only; every run passes protocol.check (stage of protocol/diag/diag_p1p2a9_v1.json).
# Run from nuplan_poc/build.
set -u
export NUPLAN_VERSION=nuplan-v1.1 NUPLAN_DATA_ROOT=/data/jadebr/nuplan/dataset NUPLAN_MAPS_ROOT=/data/jadebr/nuplan/dataset/maps
PY=../.venv/bin/python; TS="taskset -c 0-15,32-47"; REG=../protocol/diag/diag_p1p2a9_v1.json
OUT=../out/diag_p1p2a9_v1; mkdir -p $OUT/p1_event $OUT/p1_s6 $OUT/p2 $OUT/a9 $OUT/logs
T1=2021.05.12.22.00.38_veh-35_01008_01518:017e34ac1fbb5771
T2=2021.05.12.22.28.35_veh-35_00620_01164:00fe89a985d65c67
T3=2021.05.12.23.36.44_veh-35_00152_00504:01a4b286ca535895
T4="OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4"
T1T="OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1"

# ---- job lists (one line = one process) ----
P2JOBS=$OUT/logs/p2_jobs.txt; : > $P2JOBS
for rep in 0 1; do for ctl in official two_stage fc_replay; do for i in 1 2 3; do eval tok=\$T$i
  echo "env $T4 CUDA_VISIBLE_DEVICES= $TS $PY ../scripts/native_run.py --planner p2p_mpcc --token $tok --controller $ctl --solver-policy iter_only --log-plans --record-plant --rep $rep --protocol-stage p2 --registration $REG --out $OUT/p2/p2p_${ctl}_tok${i}_rep${rep}.json > $OUT/logs/p2_${ctl}_tok${i}_rep${rep}.log 2>&1" >> $P2JOBS
done; done; done
for i in 1 3; do eval tok=\$T$i
  echo "env $T1T CUDA_VISIBLE_DEVICES= $TS $PY ../scripts/native_run.py --planner p2p_mpcc --token $tok --controller official --solver-policy iter_only --log-plans --rep 0 --protocol-stage a9 --registration $REG --out $OUT/a9/p2p_official_iter_only_1thread_tok${i}.json > $OUT/logs/a9_tok${i}.log 2>&1" >> $P2JOBS
done

P1JOBS=$OUT/logs/p1_jobs.txt; : > $P1JOBS
for g in 8 16; do
  echo "env $T4 CUDA_VISIBLE_DEVICES=0 $TS $PY ../scripts/run_pilot.py --world nuplan --planner pcd --token $T1 --side left --gaps $g --delays 0 --mus off,0.9,0.6,0.275 --cbf-log --rep 0 --protocol-stage p1_event --registration $REG --run-id diag-p1-event-v1 --out $OUT/p1_event/gap${g} > $OUT/logs/p1_event_gap${g}.log 2>&1" >> $P1JOBS
done
echo "env $T4 CUDA_VISIBLE_DEVICES=0 $TS $PY ../scripts/run_pilot.py --world nuplan --planner pcd --token $T1 --side left --gaps 8 --delays 0 --mus 0.6 --cbf-log --rep 1 --protocol-stage p1_event --registration $REG --run-id diag-p1-event-v1 --out $OUT/p1_event/gap8_rep1 > $OUT/logs/p1_event_gap8_rep1.log 2>&1" >> $P1JOBS
for i in 1 2 3; do eval tok=\$T$i; for mu in off 0.9 0.6 0.275; do
  if [ $mu = off ]; then MUARG="--record-plant"; else MUARG="--mu $mu"; fi
  echo "env $T4 CUDA_VISIBLE_DEVICES=0 $TS $PY ../scripts/native_run.py --planner pcd --token $tok $MUARG --cbf-log --rep 0 --protocol-stage p1_s6 --registration $REG --out $OUT/p1_s6/pcd_tok${i}_mu${mu}.json > $OUT/logs/p1_s6_tok${i}_mu${mu}.log 2>&1" >> $P1JOBS
done; done

echo "[start] $(date +%T)"
# p2 rep0 jobs first (lines 1-9), rep1 later (lines 10-18), a9 last: rep0 / rep1 run at different load
xargs -P 6 -I{} bash -c "{}" < $P2JOBS &
xargs -P 4 -I{} bash -c "{}" < $P1JOBS &
wait
echo "[done] $(date +%T)"
