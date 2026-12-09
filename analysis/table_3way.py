"""Report-only 3-planner table on the Validation set: Baseline / Ver3 / PC-Diffuser (names as in the final presentation;
Ver3 = planner key `kmpc`, the registration's "KMPC lane-keep Ver4"). The Validation Gate verdict (Ver3 vs PC-Diffuser)
is unchanged; Baseline is a reference row, run after the verdict (post hoc). JSON keys: K = Ver3, B = Baseline,
P = PC-Diffuser.
Metric definitions = scripts/final_gate_v4.py (imported, not copied).

    .venv/bin/python analysis/table_3way.py --runs runs/final --baseline-runs runs/baseline --out results/table_3way
"""
import argparse
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import final_gate_v4 as g  # noqa: E402

PL = (("K", "Ver3 (ours)"), ("B", "Baseline (결함 수정 pred2plan)"), ("P", "PC-Diffuser"))
SHOW = ("B", "K", "P")       # display order of the presentation: Baseline · Ver3 · PC-Diffuser


def summary(eps):
    q = [e for e in eps if all(e[k] for k, _ in PL)]
    out = {"registered": len(eps), "complete": len(q)}
    for k, _ in PL:
        out[k] = {m: sum(e[k][m] for e in q) for m in g.BIN}
        out[k]["prog"] = st.mean(e[k]["prog"] for e in q) if q else None
        sc = [e[k]["score"] for e in q if e[k].get("score") is not None]
        out[k]["score"] = st.mean(sc) if sc else None
        out[k]["planner_fail"] = sum(e[k]["fail"] for e in q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory with kmpc_*/pcd_* Validation-set run JSONs")
    ap.add_argument("--baseline-runs", required=True, help="directory with base_* run JSONs")
    ap.add_argument("--out", required=True, help="output path without suffix (.md and .json are written)")
    a = ap.parse_args()
    out = Path(a.out)
    reg = json.loads((ROOT / "protocol/prereg_v4.json").read_text())
    eps = g.registered_episodes(reg, Path(a.runs))
    for e in eps:
        tok = e["token"].split(":")[1]
        f = Path(a.baseline_runs) / f"base_{tok}_{e['cell']}_s0_r0.json"
        e["B"] = g.metrics(json.loads(f.read_text())) if f.exists() else None
    react = [e for e in eps if e["traffic"] == "reactive"]
    rows = {"S1-S5": summary([e for e in react if e["event"] != "none"])}
    for ev in ("S1", "S2", "S3", "S4", "S5"):
        rows[ev] = summary([e for e in react if e["event"] == ev])
    rows["S6 반응"] = summary([e for e in react if e["event"] == "none"])
    rows["S6 비반응"] = summary([e for e in eps if e["traffic"] == "nonreactive"])
    by_env = {env: summary([e for e in react if e["event"] != "none" and e["env"] == env]) for env in g.ENV.values()}
    missing_b = [f"{e['token']} {e['cell']}" for e in eps if e["B"] is None]
    res = {"rows": rows, "by_env_S1-S5": by_env, "baseline_missing": missing_b}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, ensure_ascii=False))

    def table(rs, first):
        t = [f"| {first} | 플래너 | case | 책임 충돌 | 평균 진행률 | 승차감 위반 | 도로 이탈 | 비정상 정지 | nuPlan score |",
             "|---|---|---|---|---|---|---|---|---|"]
        for name, r in rs.items():
            for i, k in enumerate(SHOW):
                label = dict(PL)[k]
                v = r[k]
                head = f"**{name}**" if i == 0 else ""
                n = f"{r['complete']}/{r['registered']}" if i == 0 else ""
                f3 = lambda x: "-" if x is None else f"{x:.3f}"
                t.append(f"| {head} | {label} | {n} | {v['col']} | {f3(v['prog'])} | {v['cmf']} | {v['drv']} | {v['ab']} | "
                         f"{f3(v['score'])} |")
        return t

    md = ["# Validation set — Baseline · Ver3 · PC-Diffuser (보고용)", "",
          "- 최종 검증(Validation Gate) 판정은 Ver3 vs PC-Diffuser이고 결과는 FAIL 그대로입니다 (results/gate_v4.md).",
          "- Baseline(pred2plan MPCC + 구현 결함 3개 수정: 예측 속도 편향, 정지 중 후진, solver 실패 시 낡은 계획 유지)은",
          "  판정 뒤에 추가로 돌린 참고 행입니다. dev set 752 case의 Baseline과 같은 planner·설정이고, Validation set의",
          "  780개 (log, 조건)을 그대로 씁니다.",
          "- 지표 정의는 scripts/final_gate_v4.py와 같습니다. 세 planner 결과가 모두 있는 case만 셉니다.",
          f"- Baseline 결과 없음: {len(missing_b)}건. Baseline planner 실패(예외·시간 초과): "
          f"{sum(r['B']['planner_fail'] for n, r in rows.items() if n != 'S1-S5')}건.", ""]
    md += table(rows, "시나리오")
    md += ["", "## 랜덤 도로 환경별 (S1–S5)", ""] + table(by_env, "환경")
    out.with_suffix(".md").write_text("\n".join(md) + "\n")
    print(out.with_suffix(".md"))


if __name__ == "__main__":
    main()
