# 측정계 진단 계획 P1 · P2 · A9 (개발 진단 기록, v1)

작성 2026-11-15. 이 문서는 정식 성능 gate가 아니다. 실행 전에 commit한다(tag `diag/p1p2a9/v1`). 기계 판독 설정: `diag_p1p2a9_v1.json`.

- **범위**: 이미 본 개발 장면(`used_scenarios.json`, nuplan-v1.1의 3개 token)과 합성 시험만 쓴다. 새 qualification·선정·최종 장면은 실행하지 않는다.
- **승인**: 사용자가 2026-11-15에 이 범위를 승인했다. D1–D8 제안값이나 정식 평가를 승인한 것은 아니다.
- **결정 원칙(공통)**: 결과를 보고 μ 수준, 사건 값, gate 값을 고르지 않는다. 충돌·점수는 기록만 하고, 아래 결정의 근거로 쓰지 않는다.

## 공통 설정

| 항목 | 값 |
|---|---|
| 데이터 | nuplan-v1.1 mini. tok1 `2021.05.12.22.00.38_veh-35_01008_01518:017e34ac1fbb5771`, tok2 `2021.05.12.22.28.35_veh-35_00620_01164:00fe89a985d65c67`, tok3 `2021.05.12.23.36.44_veh-35_00152_00504:01a4b286ca535895` |
| 교통 | log replay(비반응형) |
| 실행 환경 | `taskset -c 0-15,32-47`, `OMP_NUM_THREADS=4`(A9의 1 thread 실행만 예외), PC-Diffuser는 GPU 0 |
| seed | 0. PC-Diffuser는 torch·numpy seed 0, MPC는 난수가 없다 |
| 코드 | 이 tag의 `envctl/`, `scripts/native_run.py`, `scripts/run_pilot.py`, `protocol/check.py`. 실행 전 `protocol.check`가 tag 일치·미추적 파일·token 범위를 검사한다 |

## P1. PC-Diffuser × 마찰

**목적.** 마찰 한계가 PC-Diffuser의 CBF 출력과 실제 차량 응답 사이에서 어떻게 작동하는지 본다. plant가 정의대로 동작하는지도 확인한다.

**μ 수준.** 결과를 보기 전에 정한다.

| 수준 | 값 | 근거 |
|---|---|---|
| OFF | 없음 | native 대조군. 기존 v1.1 native·pilot과 bit 단위로 같아야 한다 |
| 건조 | 0.9 | Design Doc 범위 0.8–1.0의 중앙값 |
| 젖음 | 0.6 | 범위 0.5–0.7의 중앙값 |
| 눈 | 0.275 | 범위 0.2–0.35의 중앙값 |

**실행.**

| 단계 | 장면 | 조건 | 반복 |
|---|---|---|---|
| `p1_event` | tok1, S2 cut-in(왼쪽) | 초기 간격 8·16 m, 관측 지연 0, μ 4수준 | rep0 8회. 결정성 확인으로 (8 m, μ 0.6)만 rep1 |
| `p1_s6` | tok1–3, 사건 없음 | μ 4수준 | rep0 12회 |

사건의 나머지 값은 기존 pilot과 같다: 사건 차량 6 m/s, gap 6 m에서 시작, 차선 변경 2 s, 3 m/s² 제동 1.5 s.

**기록하고 구분할 값.**
1. denoising 중간 값: denoising 호출마다 denoise 시각 t, LQR 희망 가속(CBF 입력), CBF 안전 가속(k = 0과 horizon 최소·최대), QP 상태, slack, 그 호출이 넘긴 action.
2. 최종 제어 명령: tracker가 plant에 넘긴 가속·조향률(`plant_log.a_ideal`, `sr_ideal`).
3. 실제 가속: 1차 지연 뒤 `a_after_lag`, 마찰 뒤 `a_after_friction`. 횡가속은 clip 전 `a_lat_demand`, clip 뒤 `a_lat`.
4. 속도 변화: 상태의 v와 Δv/Δt.

**분석(사전 고정).**
- I1 합성 가속도 `hypot(a_after_friction, a_lat)`이 모든 step에서 μg 이하인가(허용 1e-9).
- I2 배분 규칙(횡 우선)이 기록과 맞는가.
  - |a_lat| = min(|a_lat_demand|, μg).
  - |a_x| = min(|a_after_lag|, √((μg)² − a_lat²)).
- I3 OFF 대조군이 기존 v1.1 결과와 bit 단위로 같은가.
- Q1 명령, 지연 뒤, 마찰 뒤 가속의 최대·최소. 포화 step 수, 첫 포화 시각, 가장 긴 연속 포화 시간.
- Q2 마지막 denoising 호출의 action이 plant 명령과 같은가. denoising 단계 사이에 안전 가속이 얼마나 바뀌는가. QP 실패 수.
- Q3 Δv/Δt가 `a_after_friction`과 맞는가.

**이 결과로 정할 수 있는 것.**
- D1: native plant가 μ 0.9를 넘는 명령을 그대로 실현하는가. 판단 기준은 물리 타당성이고, 충돌 결과가 아니다.
- D6: 한계 모델이 수치적으로 안정하고 규칙대로 동작하는가.
- D7: 기록 항목이 충분한가.
- μ 수준은 P1 결과로 바꾸지 않는다.

## P2. MPC controller (A1 후보 진단)

**목적.** pred2plan MPCC의 출력을 공통 plant로 보내는 두 방식이 MPC 출력의 의미를 보존하는지 본다. 두 방식은 다음과 같다.
- (a) nuPlan two-stage LQR 추종.
- (b) MPC 첫 제어 replay(`envctl/fc_replay.py`).
  - 가속 명령 = a_plan(t) + jerk·dt = a_plan(t + dt).
  - 조향률 명령 = (δ_plan(t + dt) − δ_plan(t))/dt.

**실행.** `p2` 단계. tok1–3, 사건 없음, μ OFF, 관측 지연 0. controller는 {perfect tracking(공식, 참조), two_stage LQR, fc_replay}이고 각각 rep0·rep1, 모두 18회다.
- solver는 `iter_only`(wall time 한계 제거, max_iter 1000 유지)로 돌린다. 반복 차이가 계산 속도 때문에 생기지 않게 하려는 것이다. A9 판단과는 별개다.

**판단 기준(사전 고정, 충돌률·점수 아님).**

| # | 기준 | 확인 방법 |
|---|---|---|
| C1 | 입력·출력 의미: controller가 MPC가 낸 값을 MPC 모델의 의미대로 쓰는가 | 코드 |
| C2 | 단위와 jerk → 가속 변환 | 코드 + 단위 시험(`tests/test_fc_replay.py`) |
| C3 | 시간축: 계획 node 시각과 시뮬레이션 step의 정렬 | 실행 기록(`node0_dt_us`, `node1_dt_us`) |
| C4 | 상태 초기화: MPC node 0이 측정 상태와 같은가, solver 실패 step에서 무엇이 쓰이는가 | 실행 기록 |
| C5 | 정상 조건의 계획·실행 정합성 | 실행 기록 |
| C6 | 재현성: rep0과 rep1이 bit 단위로 같은가, 다르면 첫 차이 step과 원인 | 실행 기록 |

C5에서 보는 값:
- E1: 다음 step 실행 상태와 계획 node 1의 차이(위치, 속도, heading, 조향각).
- E2: 1 s 뒤 실행 상태와 그 시점 계획 node 10의 차이(진행·횡 방향).
- 명령 떨림: 조향률 명령의 부호 반전 수.
- 오차가 한쪽으로 지속되는지, 시간에 따라 커지는지.

**결정 규칙(사전 고정).**
- C1–C4는 결함이 없어야 한다.
- C5는 plant 지연으로 설명되지 않는 지속 편향, 발산, 계획에 없는 떨림이 없어야 한다.
- C6는 bit 일치이거나, 차이의 원인이 확인되어야 한다.
- 두 방식이 모두 통과하면 MPC 자체 출력의 의미를 덜 바꾸는 쪽을 권고한다. 이 tie-break는 결과와 무관하게 미리 정한 것이다.
- 하나만 통과하면 그쪽을 권고한다.
- 둘 다 통과하지 못하면 억지로 고르지 않고 blocker로 보고한다.
- perfect tracking과 같아야 한다고 요구하지 않는다. perfect tracking은 재계획만으로 생기는 E2 크기를 보는 참조다.

## A9. pred2plan solver 시간 정책

**확인된 사실(실행 전 확인).**
- casadi 3.7.2 안의 Ipopt 3.14.11 + MUMPS 5.4.1. 공식 설정은 `ipopt.max_iter: 1000`과 `ipopt.max_wall_time: 30`이다. 옵션 문서상 후자는 "walltime clock seconds"다.
- `max_cpu_time`은 기본값 1e20(사실상 없음)이다.
- 수렴 기준은 tol 기본값 1e-8, `acceptable_tol` 1e-4, `acceptable_iter` 5, `acceptable_obj_change_tol` 1e-2다.
- warm start: 직전 해(실패해도 그 해)를 primal 초기값으로 쓰고, 처음에는 const_ax 생성기를 쓴다. 승수 초기값은 넘기지 않는다(`warm_start_init_point` 기본값 no).
- fallback: 실패하면 직전 해를 한 node 밀어 쓴다. 실패가 3회를 넘고 v < 0.3이면 비상 제동이다.

**실행.**
- `p2`의 perfect tracking·`iter_only`·4 thread rep0·rep1을 쓴다. 다른 실행과 동시에 돌아서 부하가 다르다.
- 추가로 `a9` 단계: tok1·tok3(공식 설정에서 wall time 한계에 걸린 장면) × perfect tracking × `iter_only` × 1 thread.

**분석.**
- 같은 설정 rep0 vs rep1, 4 thread vs 1 thread를 bit 단위로 비교한다.
- step별 반복 수, 상태(Maximum_Iterations_Exceeded 포함), 최대 solve 시간을 본다.
- 공식 설정의 비결정성은 기존 `out/dev_v1.1/noop_real*`(native a/b)를 근거로 쓴다.

**결정 원칙.**
- "반복 상한만 두면 결정적"이라고 쓰려면 이 환경에서 반복 실행과 thread 수 변화에 대해 실제로 bit 일치를 확인해야 한다.
- 일치하지 않으면 원인과 남는 차이를 그대로 보고한다.
- latency를 기록만 할지 deadline을 집행할지는 최종 프로토콜 항목으로 남긴다.
