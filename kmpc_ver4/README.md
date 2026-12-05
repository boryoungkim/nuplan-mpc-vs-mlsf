# KMPC Ver4 (v4 최종 후보 코드)

- 출처: 팀 전달본 `final_v2/KMPC_Ver4_전달_20261202/kwon_work/kmpc/` (2026-12-02).
- `planner.py`, `ocp.py`, `world.py` 세 파일을 고치지 않고 복사했어요. sha256은 `protocol/v4/final_candidate_v4.json`에 있어요.
- 설정은 등록 파일 `protocol/prereg_v4.json`의 `baselines.kmpc.cfg`에서만 읽어요: `{"comfort_mode": "constraint", "lane_change": false}`.
- 실행은 `scripts/formal_run_v3.py --planner kmpc`예요. pred2plan MPC와 같은 실행 경로(첫 명령 재생, 공통 plant)를 써요.
- F1(`a_emerg`), F2(`adj_dv`)는 이 코드에 없어요. 차선 변경도 설정으로 꺼요.
