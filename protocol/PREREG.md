# 사전 등록 양식: nuPlan MPC vs ML+SF (v1, 상태 DRAFT)

기계 판독 설정은 `protocol/prereg_v1.json`(`protocol_id` nuplan-mpc-vs-mlsf)이다. 이 문서의 각 항목은 그 파일의 키에 대응한다. 미정 값은 JSON에서 `null`이다. 권고는 `_..._recommended` 키와 `protocol/GATE_PROPOSALS.md`에 있다.

## 2026-11-16 상태

qualification과 vuln_search 단계를 v1으로 동결했다(tag `prereg/nuplan-mpc-vs-mlsf/v1`). 채운 값은 JSON에 있고, 근거와 11-15 권고와 다른 점은 `protocol/FREEZE_NOTES_v1.md`에 있다. 아래 표의 "미정"은 11-15 DRAFT 시점 기록이다. candidate_select와 final 단계 값은 VULN 판정 뒤 v1.1에서 채운다.

## 상태

| 상태 | 뜻 | 확인 방법 |
|---|---|---|
| DRAFT | 값이 비어 있다. 지금 상태 | `status: DRAFT`. 정식 실행은 검사 스크립트가 거부한다 |
| APPROVED | 팀이 모든 값을 승인했다 | `approval_file`이 이 JSON의 sha256을 담고 approved_by·date가 있다 |
| FROZEN | 승인된 파일이 commit되고 tag가 붙었다 | `commit_tag`가 존재하고, 등록·승인·`frozen_paths` 파일이 그 commit과 같다 |

빈 양식을 commit한 것은 freeze가 아니다. FROZEN이 되려면 값이 채워지고, 승인 기록이 있고, tag가 있어야 한다.

## 1. 비교 대상 (`baselines`, `upstream`, `checkpoints`, `frozen_paths`)

| 항목 | 현재 값 | 상태 |
|---|---|---|
| MPC stack | pred2plan ModularPlanner + SCMPCC(S=1) + ConstVel, commit 2779f47 | 사실 |
| MPC 공개본과 다른 점 | import stub, hydra override 3개, MA57 → MUMPS(A2) | 사실 |
| MPC solver | Ipopt 3.14.11 + MUMPS 5.4.1, max_iter 1000. 시간 정책은 미정(A9) | 일부 미정 |
| MPC controller | 미정(A1). perfect tracking이면 마찰·구동 지연이 닿지 않는다 | 미정 |
| ML+SF stack | PC-Diffuser 041efe4 + diffusion-planner-cbf 986e675, checkpoint sha256 7a441df9…, 플래그 lqr_cbf·shield_every_step·selective_CBF, sampler 10 step | 사실 |
| ML+SF로 인정하는가 | 미정(A5): CBF가 종가속만 고친다 | 미정 |
| 평가 코드 | `frozen_paths`의 파일. freeze commit에서 해시로 대조 | 목록 사실, freeze 전 |

## 2. 실험 조건 (`common_env`, `conditions`)

| 항목 | JSON 키 | 상태 |
|---|---|---|
| 마찰을 모든 비교 조건에 거는가, 모델, 적용 대상 | `common_env.plant.*` | 미정(D1, D6, D5) |
| planner에 노면 정보를 주는가 | `common_env.planner_road_info` | 미정(D4) |
| μ 수준 | `conditions.mu_levels` | 미정(D3) |
| 관측 지연, 구동 dead time, 가속 시정수 수준 | `common_env.*_levels` | 미정 |
| 사건 파라미터와 격자 | `conditions.events.S2_cutin` | 고정 값은 개발용이며 승인 전. 격자 미정 |
| 교통 모드 | `common_env.traffic_mode` | 미정 |
| 실행 주기 | `common_env.step_s` = 0.1 s, 동기식 | 사실 |
| 계산 정책: 프로세스 단위, thread 수, latency 역할, deadline | `common_env.process_policy`, `threads`, `latency_role`, `deadline_ms` | 미정(G10) |
| 기준 조건(자격 확인용) | `conditions.reference_condition` | 미정 |
| VULN 격자 | `conditions.vuln_search_grid` | 미정 |

## 3. 데이터 (`data`, `datasets`, `reuse`, `dev_exposed`)

| 항목 | JSON 키 | 상태 |
|---|---|---|
| 데이터 버전·split | `data.version` = nuplan-v1.1, `data.split` | split 미정(mini가 부족하면 val, `protocol/DATA_SPLIT.md`) |
| 적격 규칙(지도·초기 상태만, planner 결과 사용 금지) | `data.eligibility_rule` | 미정 |
| 분석 단위, 단계별 n, 집계 | `data.unit_of_analysis`, `data.n_units.*`, `data.aggregation` | 미정(G1) |
| seed와 반복 수 | `data.seeds`, `data.reps`, `stages.*.seeds/reps` | 미정 |
| 단계별 manifest와 sha256 | `datasets.{qualification,vuln_search,candidate_select,final}` | 미정 |
| 세트 간 log 공유 허용 쌍 | `reuse.allowed_log_overlap` | 미정(G2) |
| 개발 노출 log | `dev_exposed` = `used_scenarios.json`(log 3개) | 사실 |

같은 log의 여러 token이나 seed 반복은 독립 장면 수로 세지 않는다.

## 4. baseline 자격 (`qualification`)

| 항목 | JSON 키 | 상태 |
|---|---|---|
| native 재현 확인 기준·탈락 처리 | `qualification.native_reproduction` | 미정(G3.1) |
| 공통 기준 환경 기본 주행 기준·탈락 처리 | `qualification.common_env_driving` | 미정(G3.2, G3.3) |
| 비교 조건 포함 규칙 | `qualification.condition_inclusion_rule` | 미정(G3.4) |

native에서 성공했다고 공통 환경 자격이 확인된 것은 아니다. 둘을 따로 본다.

## 5. 지표와 FAIL (`metrics`)

| 항목 | 정의 | 상태 |
|---|---|---|
| 책임 충돌 | nuPlan `no_ego_at_fault_collisions`, episode당 `number_of_all_at_fault_collisions` ≥ 1이면 1 | 정의 사실, 분모 미정 |
| 도로 이탈 | `drivable_area_compliance`(0.3 m) | 사실 |
| 진행률 | `ego_progress_along_expert_route` | 사실 |
| 승차감 | `ego_is_comfortable` | 사실 |
| 비정상 정지 | nuPlan에 없음. 실행기 정의 필요 | 미정(권고: GATE_PROPOSALS 9장) |
| TTC, nuPlan 종합 점수의 역할 | | 미정(권고: 보고만) |
| planner 예외·잘못된 출력·시간 초과·실행기 오류·사건 미발생·결측 처리 | `metrics.fail_handling.*` | 미정(G1.4–G1.7) |
| solver fallback, CBF QP 실패 | baseline 고유 동작으로 기록 | 사실 |

## 6. 판정 (`verdict`, `final_eval_procedure`)

| 항목 | JSON 키 | 상태 |
|---|---|---|
| 취약 조건 선정 규칙 | `verdict.vuln_selection_rule` | 미정(G4) |
| 개선 후보 선택 규칙 | `verdict.candidate_selection_rule` | 미정(G5) |
| 원래 MPC 대비, ML+SF 대비, 실패 0인 baseline | `verdict.improvement_vs_original_mpc`, `comparison_vs_ml_sf`, `zero_baseline_rule` | 미정(G6) |
| 비악화 기준 | `verdict.non_worsening.*` | 미정(G7) |
| pooled와 조건별 결과 | `verdict.pooled_vs_per_condition` | 미정(G8) |
| 표본 부족·판정 불가 | `verdict.insufficient_evidence` | 미정(G9) |
| 통계 방법 | `verdict.statistics` | 미정(G6) |
| 최종 평가 조건을 정하는 절차 | `final_eval_procedure` | 절차는 기재됨. 조건·manifest·n은 VULN 뒤 새 승인 버전으로 추가 |

최종 평가의 구체적 조건은 취약 조건 선정 뒤에 정한다. 정하는 절차는 지금 동결하고, 선정된 조건·manifest·n은 MPC 개선 착수 전에 새 버전으로 승인·commit한다. 개선 결과를 본 뒤 성공 기준을 바꾸지 않는다.

## 7. 단계와 실행 전 검사 (`stages`, `protocol/check.py`)

| 단계 | 데이터 | planner | 필수 값(검사 스크립트가 확인) |
|---|---|---|---|
| qualification | QUAL | 원래 두 baseline | 비교 대상, 공통 환경, μ, 기준 조건, 데이터 규칙, QUAL manifest, 자격, 지표 |
| vuln_search | VULN | 원래 두 baseline | 위 항목 + 격자, 선정 규칙, 통계, 판정 불가 규칙 |
| candidate_select | CAND | MPC 변형, 원래 MPC | 후보 선택 규칙, 최종 평가 조건·manifest·n, 구현 경로 |
| final | FINAL | MPC+, 원래 MPC, ML+SF | 모든 판정 규칙 + 승인된 최종 후보 기록 |

미정 값 목록은 `python -m protocol.check --registration protocol/prereg_v1.json --stage <단계> --validate`로 본다. run manifest에는 protocol commit, implementation commit, dataset manifest sha256, upstream commit, checkpoint sha256이 남는다. 실행 결과(`out/`)와 사용 이력(`protocol/usage/`)은 동결 파일과 분리되어 있다.

## 8. 바꿀 때

기준이나 측정계를 바꿔야 하면 기존 파일을 덮어쓰지 않는다. `prereg_v2.json`처럼 새 버전을 만들고, 변경 이유와 그전까지 확인한 결과를 적은 뒤 다시 승인·commit한다.
