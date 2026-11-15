# nuplan_poc

nuPlan 위에서 공개 baseline(pred2plan MPCC, PC-Diffuser)을 공식 경로대로 돌리고, 마찰·구동 지연·관측 지연·S2 cut-in을 통제하기 위한 최소 구성. 결과와 판단은 `../docs/nuplan_baseline_controlled_poc.md`, 결정 기록은 `../docs/nuplan_transition_decisions.md`.

```
envctl/plant.py       공통 plant: nuPlan KinematicBicycleModel + dead time / 가속 τ 교체 / 마찰 한계 (기본 OFF = 원래와 bit 동일)
envctl/obs_delay.py   planner 입력의 타차 관측만 k step 지연 (평가 history는 현재 상태)
envctl/events.py      S2 cut-in 사건 차량 (직접 파라미터, 설정값·실제값 기록)
envctl/*_shims.py     공개 저장소에서 빠진 모듈의 import stub (쓰면 즉시 오류)
tests/                기능 시험 19개 (nuPlan Simulation 실제 루프, 데이터 불필요)
scripts/              MPCC OCP smoke, PC-Diffuser forward smoke, pred2plan 설정 compose 확인, paired 실행기
third_party/          upstream clone (수정 없음)
out/                  결과 JSON, venv 목록
RUN_MANIFEST.json     버전·명령·결과 위치
```

```
.venv/bin/python -m pytest -q -p no:warnings tests/
cd build && ../.venv/bin/python ../scripts/run_pilot.py --world synthetic --planner simple --out ../out/pilot_dryrun_simple
```

nuPlan 데이터가 없어서 `run_pilot.py --world nuplan`과 두 baseline의 native 실행은 아직 돌리지 않았다.
