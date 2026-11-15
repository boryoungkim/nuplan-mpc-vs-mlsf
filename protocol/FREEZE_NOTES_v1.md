# 사전 등록 v1 동결 기록

대상: `protocol/prereg_v1.json`(nuplan-mpc-vs-mlsf v1). 날짜: 2026-11-16.

## 1. 승인 근거와 범위

- 사용자 지시(2026-11-16, 채팅): "빨리 mpc 개선에 들어가야해. Baseline 확립 후 gate freeze, 그 후 두 개의 비교를 통한 mpc 취약 시나리오 single out 까지 진행해줘."
- 이 지시에 따라 2026-11-15 보고의 권고값을 그대로 채택했다.
  - `GATE_PROPOSALS.md`: G1–G11
  - `diag/RESULTS_P1P2A9.md`: D1–D10, A1, A9
  - A5
- 팀이 값을 하나씩 검토한 것은 아니다. 보고에 이 점을 적는다.
- 동결 범위는 qualification과 vuln_search 두 단계다.
  - candidate_select와 final 단계의 값(선정 조건, FINAL manifest와 n, 개선 MPC 경로)은 VULN 판정 뒤, 개선 착수 전에 새 파일(v1.1)로 승인·commit한다.
  - 판정 절차(G4–G9)는 지금 동결한다.

## 2. 이번에 새로 정한 값

모두 Design Doc 범위나 물리적 의미로 정했다. 비개발 log에서 planner를 돌리기 전이다. pilot 결과에 맞춘 값은 없다.

| 항목 | 값 | 근거 |
|---|---|---|
| S2 사건 고정값 | 대상 차량은 자차보다 3 m/s 느리게, trigger gap + 10 m 앞 옆 차로에서 출발한다. gap ≤ trigger gap이면 2 s 동안 차로를 바꾼 뒤 2.0 m/s²로 1.5 s 제동한다 | 차로 경계를 넘는 시점이 trigger 후 약 1 s다. 이때 gap은 trigger gap − 3 m다. 제동 2.0 m/s²는 μ 0.275(2.70 m/s²)에서도 대상 차량이 낼 수 있다 |
| 사건 파라미터 | trigger gap 5 m / 10 m | 경계를 넘을 때 TTC가 약 0.7 s / 2.3 s다. 개발용 값(절대 속도 6 m/s, trigger 6 m)은 쓰지 않는다 |
| 관측 지연 | 0 / 0.3 s(3 step) | Design Doc 0.1–0.3 s의 상한 |
| 구동 | native / 1 step dead time + 가속 시정수 0.3 s | Design Doc: 명령은 0.1 s 뒤 작동, 시정수 0.1–0.3 s. 상한 |
| μ | 0.9 / 0.6 / 0.275 | D3, 11-15 사전 고정 |
| VULN 격자 | trigger gap 2수준 × {기준(μ 0.9), μ 0.6, μ 0.275, 관측 지연 0.3 s, 구동 지연}. 한 번에 한 변수만 바꾼다. 10칸 | 아래 변경 1 |
| 비정상 정지 | 1 m/s 미만이 3 s 이상 이어지고, 그동안 앞 30 m(폭 ±2 m) 안에 물체가 없고, 기록 속 운전자는 1 m/s 이상으로 움직이는 경우 | Design Doc 규칙 + 신호·정지선 예외. 아래 변경 2 |
| D9 구동 한계 | 채택하지 않는다(마찰원만) | 검증된 차량 값이 없다. MPC는 자체 상한 2.40 m/s²가 있다 |
| A5 | PC-Diffuser를 ML+SF로 인정한다 | 공개 ML + 안전층 구성 그대로다. CBF가 종가속만 고치는 한계는 결과에 적는다 |
| 실행 환경 | 프로세스 하나에 실행 하나. OMP 4 thread, CPU 0-15,32-47. MPC는 CPU, PC-Diffuser는 GPU 0 | D8, D10 |

## 3. 11-15 권고와 달라진 점

1. **G4.1(격자 크기).** 권고는 "사건 1–2개 × 환경 변수 1–2개"였다.
   - 지시문이 마찰·관측 지연·구동 지연을 모두 요구해서, 환경 변수 3개를 한 번에 하나씩 바꾸는 설계로 했다.
   - 칸 수는 10개로 권고 범위(최대 2 × 3 × 3 = 18) 안이다.
2. **비정상 정지 정의.** 11-15 권고는 0.2 m/s였다.
   - Design Doc 값 1 m/s를 따랐다.
   - 정지 이유는 nuPlan에 정지선·신호 상태가 직접 없으므로 "기록 속 운전자도 섰는가"로 판정한다.
3. **데이터.**
   - 위치 검사(t = 0에 대상 차량이 다른 물체와 겹치지 않음)를 넣자 mini 적격 log가 43개에서 37개로 줄었다.
   - QUAL = VULN = CAND는 20 log, FINAL 예비는 17 log다.
   - 권고한 FINAL 40 log에 못 미친다. 기준을 낮추지 않는다. FINAL n과 val 추가 여부(A4)는 v1.1에서 정한다. FINAL 예비 17 log에는 그 전까지 어떤 planner도 돌리지 않는다.
4. **세트 겹침.** QUAL과 VULN이 같은 log라서 QUAL–CAND 겹침 허용을 명시했다.

## 4. 실행과 기록

- 묶음 실행기: `scripts/run_stage.py`. 등록된 칸 × log × planner를 프로세스 하나씩 돌린다.
  - 실행 단위는 `scripts/formal_run.py`다. 실행 전 검사(`protocol/check.py`)를 통과해야 시작한다.
  - 등록된 칸 목록과 정확히 같은 조건만 허용한다.
  - 사용 이력은 `protocol/usage/nuplan-mpc-vs-mlsf-v1.jsonl`에 쌓인다.
- 상태와 재실행:
  - planner 쪽 예외, 시간 초과(한 step 600 s), 잘못된 출력은 그 planner의 실패다. 재실행하지 않는다.
  - 실행기 오류만 같은 설정으로 1회 재실행한다.
- 판정: `scripts/analyze_stage.py`. qualification(G3.1, G3.2)과 취약 조건 선정(G4)을 등록된 그대로 계산한다.
- 동결 전에 개발 log 1개에서 `formal_run.py`를 짧게(15–40 step) 돌려 동작만 확인했다(`out/smoke_formal/`). 결과로 쓰지 않는다.

## 5. tag 이동 기록 (실행 전)

- tag를 처음 붙인 commit은 1db7b35였다. 그 직후, 어떤 정식 실행도 하기 전에 두 가지를 고쳤다.
  - 묶음 실행기의 작업 위치를 저장소 최상위에서 `build/`로 바꿨다. pred2plan은 작업 위치의 `SCMPCC_1.so`를 불러오고, 없으면 그 자리에서 컴파일한다. 여러 MPC 프로세스가 한 위치에서 동시에 컴파일하면 파일을 서로 덮어쓸 수 있다. `build/SCMPCC_1.so`는 진단 실행이 쓴 것과 같은 파일이다(2026-11-13 생성, sha256 952d276b…, C 코드 sha256 4e7ba596…).
  - 시험 실행이 최상위에 만든 같은 내용의 `SCMPCC_1.c/.so`가 commit에 섞여 들어가서 뺐다.
- 그래서 tag `prereg/nuplan-mpc-vs-mlsf/v1`을 수정 commit으로 옮겼다. 등록 파일과 승인 기록은 바뀌지 않았다. 1db7b35로는 어떤 실행도 하지 않았다.
