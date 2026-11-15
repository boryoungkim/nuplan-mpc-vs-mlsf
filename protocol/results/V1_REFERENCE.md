# v1 정식 실행 결과 (참고용, mini)

실행 2026-11-16 00:32–04:17. 등록 v1(tag `prereg/nuplan-mpc-vs-mlsf/v1`). 판정 규칙은 v2.1을 적용했다.
- 실행 기록: `protocol/usage/nuplan-mpc-vs-mlsf-v1.jsonl`
- 판정: `analysis_qualification_v1.json`(v1 기준), `analysis_v2.1_reference.json`(v2.1 기준)
- 실행 결과 파일: `build/out/formal_v1/`

**참고용으로만 쓴다.** QUAL/VULN 20 log 중 14 log가 PC-Diffuser 학습 데이터(nuPlan train split)다. v3는 val에서 다시 한다(`protocol/v3/CHANGE_v3.md`).

## 자격 확인 (평상 주행, 20 log)

| | native 책임 충돌 log | 공통 환경 책임 충돌 log | 도로 이탈 | v1 판정 | v2 판정 |
|---|---|---|---|---|---|
| MPC | 5 | 3 | 0 | 자격 미달 | 통과 |
| PC-Diffuser | 0 | 0 | 0 | 통과 | 통과 |

MPC 충돌은 모두 저속에서 느린 앞차를 추돌한 것이었다.

## cut-in 탐색 (10칸 × 20 log × 2 planner, 400회)

| 칸 | MPC 실패 log | PC-Diffuser 실패 log | 순차이 | McNemar p |
|---|---|---|---|---|
| gap 5, μ 0.9 | 14 | 8 | 6 | 0.11 |
| gap 5, μ 0.6 | 14 | 10 | 4 | 0.34 |
| gap 5, μ 0.275 | 15 | 11 | 4 | 0.34 |
| gap 5, 관측 지연 0.3 s | 19 | 7 | 12 | 0.0005 |
| gap 5, 구동 지연 | 13 | 7 | 6 | 0.07 |
| gap 10, μ 0.9 | 17 | 11 | 6 | 0.11 |
| gap 10, μ 0.6 | 17 | 11 | 6 | 0.11 |
| gap 10, μ 0.275 | 17 | 11 | 6 | 0.11 |
| gap 10, 관측 지연 0.3 s | 15 | 9 | 6 | 0.15 |
| gap 10, 구동 지연 | 14 | 10 | 4 | 0.39 |

- **v2.1 규칙의 선정 결과:** gap 5의 관측 지연(12), 기준(6), 구동 지연(6) 칸.
- **두 planner 모두 실패가 많다.** 이 cut-in 설정이 매우 가혹했다는 뜻이다(상대 3 m/s 느림, 차로 변경 2 s, 끼어든 뒤 2 m/s² 감속).
- **첫 step 멈춤.** MPC planner 예외 4회는 모두 관측 지연 칸에서 첫 step에 멈춘 것이다(pred2plan 변환 목록과의 호환 문제). v2.1 규칙에서는 실패로 셌다. v3 규칙(P-4)이면 선정 근거에서 빠진다.
