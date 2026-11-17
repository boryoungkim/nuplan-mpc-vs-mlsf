# v3.1 추가 기록: ML 단독(필터 끈 ML) 비교 대상

상태: 추가 기록. v3.1의 어떤 항목도 바꾸지 않는다.

- 사용자 승인: 2026-11-17, "필터를 끈 ML을 추가해서 비교해줘".
- 이 문서와 실행 코드는 ML 단독 결과가 하나도 없을 때 commit했다.

## 1. 왜 추가하나

- 지금 비교는 필터 없는 MPC 대 필터 있는 ML(PC-Diffuser, CBF 포함)이다.
- 이 구도만으로는 ML+SF의 낮은 실패율이 모델에서 오는지 CBF 필터에서 오는지 나눌 수 없다.
- 필터 없는 ML을 같은 조건으로 돌리면 두 가지를 볼 수 있다.
  - planner끼리의 비교: MPC 단독 대 ML 단독
  - 필터 효과: ML 단독 대 ML+SF

## 2. ML 단독의 정의

| 항목 | 값 |
|---|---|
| 이름 | `pcd_cbf_off` (보고서 이름: ML 단독) |
| 모델 | ML+SF와 같은 Diffusion Planner checkpoint (`baseline_feasibility/checkpoints/diffusion_planner_hf`) |
| 필터 | CBF 전부 끔 (`scripts/pcd_forward_smoke.py`의 `CBF_DEFAULT`, PCD_FLAGS 미적용) |
| 추종 제어기 | nuPlan 기본 LQRTracker. 파라미터는 devkit `lqr_tracker.yaml`과 같다 |
| 근거 | PC-Diffuser 저장소의 필터 없는 기준 방법(`scripts/methods/vanilla.sh`)과 같은 조합이다. devkit은 action replay 제어기를 CBF가 켜졌을 때만 허용한다 (`simulation_builder.py`). |
| 나머지 조건 | ML+SF 등록 실행과 같다. plant(마찰, 구동 지연), 관측 지연 wrapper, 반응형 교통, 사건 값과 기하(v301), seed 0, rep 0, threads 4, CPU 0-15,32-47, GPU 0, 실행 1회당 프로세스 1개 |

- 실행 코드: `ml_only/dev_ml_only.py`
  - 등록 실행기 `scripts/formal_run_v3.py`를 수정 없이 그대로 쓴다.
  - planner 생성만 `pcd_cbf_off`로 바꾼다.
  - 등록 실행기에는 이 planner 이름이 없어서 개발 모드(protocol stage 없음)로 돌린다.

## 3. 지금 실행하는 범위 (탐색 장면)

- 장면: 탐색 log 20개 (`protocol/v3/manifests/discovery_v3.json`). MPC와 ML+SF의 취약 탐색에 쓴 log와 같다.
- 칸 6개, 115회:
  - S6 반응형 기준 칸
  - 선정 5칸: 0, 8, 18, 28, 39
  - 기하 제외 단위(S2 L1 4개, S3 L1 1개)는 돌리지 않는다.
- 실행: `ml_only/run_cand.py`. 출력: `out/ml_only/cand/`.
- 분석: `ml_only/eval_cand.py`. 같은 log와 칸의 원래 MPC, ML+SF 등록 결과와 나란히 센다.
  - 칸별 실패 수. 실패 정의는 `out/dev_improve/screen_eval.py`와 같다(planner 예외·시간 초과·무효 출력 또는 at-fault 충돌).
  - S3–S5: 추월 / 정지 대기 / 충돌.
  - S6: 실패, 주행 가능 영역 위반, 진행률, 비정상 정지.

## 4. 보고 약속

- 결과와 상관없이 모두 보고한다.
- 등록된 기하 제외 말고는 어떤 실행도 빼지 않는다.
- 사건 강도, 칸, log를 결과를 본 뒤 바꾸지 않는다.
- ML 단독은 판정(선정 칸 비열등성, A 묶음 비악화)에 들어가지 않는 보고용 비교 대상이다.

## 5. FINAL에 넣는 것 (v3.2, 승인 필요)

- 제안: v3.2에서 ML 단독을 FINAL A, B 묶음의 보고용 비교 대상으로 등록한다.
- 추가 시간은 GPU 기준 A 약 6시간, B 약 3시간으로 추정한다.
- FINAL에 넣으면, 이 문서 4절의 약속을 그대로 적용한다.
