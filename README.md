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
protocol/             사전 등록(prereg_v1.json DRAFT, PREREG.md, GATE_PROPOSALS.md, DATA_SPLIT.md), 실행 전 검사 check.py,
                      측정계 진단 diag/(계획·결과), 사용 이력 usage/
```

정식 실행은 `--protocol-stage <단계> --registration protocol/<등록>.json`을 붙여야 하고, 검사(`protocol/check.py`)를 통과해야 돈다.
등록이 DRAFT인 동안 정식 단계는 모두 거부된다. 미정 값 목록: `.venv/bin/python -m protocol.check --registration protocol/prereg_v1.json --stage qualification --validate`

```
.venv/bin/python -m pytest -q -p no:warnings tests/
cd build && ../.venv/bin/python ../scripts/run_pilot.py --world synthetic --planner simple --out ../out/pilot_dryrun_simple
```

실행 기록과 결과는 `../docs/nuplan_baseline_controlled_poc.md`와 `RUN_MANIFEST.json`을 본다.
