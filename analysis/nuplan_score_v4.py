"""Report only: nuPlan closed-loop score on the Validation set, Ver3 vs PC-Diffuser (names as in the final presentation;
Ver3 = planner key `kmpc`, the registration's "KMPC lane-keep Ver4"; JSON keys K = Ver3, P = PC-Diffuser).

    .venv/bin/python analysis/nuplan_score_v4.py --runs runs/final --out results/nuplan_score_v4   # writes .md/.json

Score = the per-run `nuplan_metrics.scenario_score` stored by the runner (envctl/nuplan_metrics.py), which is
nuPlan's WeightedAverageMetricAggregator._compute_scenario_score: product of the multiplier metrics
(no_ego_at_fault_collisions, drivable_area_compliance, ego_is_making_progress, driving_direction_compliance)
x weighted mean of (ego_progress_along_expert_route 5, time_to_collision_within_bound 5, speed_limit_compliance 4,
ego_is_comfortable 2). Reactive cells use the closed_loop_reactive_agents set (CLS-R), S6 NR the nonreactive one
(CLS-NR). nuPlan's final score = scenario-count weighted mean of scenario-type means = plain mean over runs.
Cases = the registered Validation set of scripts/final_gate_v4.py (740 S1-S5 cases + S6 R 20 + S6 NR 20).
Not part of the registered gate. Recomputes nothing: reads the stored metric scores only.
"""
import argparse
import json
import math
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import final_gate_v4 as G  # noqa: E402

RUNS = None   # set by main(): directory with the Validation-set run JSONs
OUT = None    # set by main(): output path without suffix
MULT = ("no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_making_progress",
        "driving_direction_compliance")
WAVG = ("ego_progress_along_expert_route", "time_to_collision_within_bound", "speed_limit_compliance",
        "ego_is_comfortable")
SHORT = {"no_ego_at_fault_collisions": "충돌", "drivable_area_compliance": "도로", "ego_is_making_progress": "진행",
         "driving_direction_compliance": "방향", "ego_progress_along_expert_route": "진행률",
         "time_to_collision_within_bound": "TTC", "speed_limit_compliance": "제한속도",
         "ego_is_comfortable": "승차감"}


def run_detail(planner, token, cell):
    f = RUNS / f"{planner}_{token.split(':')[1]}_{cell}_s0_r0.json"
    r = json.loads(f.read_text())
    nm = r["nuplan_metrics"]
    return nm["scenario_score"], nm["metric_set"], nm["metric_scores"]


def summarize(eps):
    q = [e for e in eps if e["K"] and e["P"]]
    row = {"pairs": len(q)}
    for key, planner in (("K", "kmpc"), ("P", "pcd")):
        sc, ms_all, sets = [], [], set()
        for e in q:
            s, mset, ms = run_detail(planner, e["token"], e["cell"])
            assert abs(s - e[key]["score"]) < 1e-12
            sc.append(s)
            ms_all.append(ms)
            sets.add(mset)
        row[key] = {
            "score": st.mean(sc),
            "metric_set": sorted(sets),
            "zeroed": sum(1 for s in sc if s == 0),
            "mult_fail": {m: sum(1 for ms in ms_all if ms.get(m) is not None and ms[m] < 1) for m in MULT},
            "wavg_mean": {m: st.mean(ms[m] for ms in ms_all if ms.get(m) is not None) for m in WAVG},
            "scores": sc,
        }
    ks, ps = row["K"]["scores"], row["P"]["scores"]
    x = sum(1 for a, b in zip(ks, ps) if a > b)
    y = sum(1 for a, b in zip(ks, ps) if a < b)
    row["sign_test"] = {"K_higher": x, "P_higher": y, "tied": len(ks) - x - y, "p_two_sided": G.sign_p(x, y)}
    d = [a - b for a, b in zip(ks, ps)]
    row["mean_diff"] = st.mean(d) if d else None
    row["diff_se"] = st.stdev(d) / math.sqrt(len(d)) if len(d) > 1 else None
    for key in ("K", "P"):
        del row[key]["scores"]
    return row


def main():
    global RUNS, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory with kmpc_*/pcd_* Validation-set run JSONs")
    ap.add_argument("--out", required=True, help="output path without suffix (.md and .json are written)")
    a = ap.parse_args()
    RUNS, OUT = Path(a.runs), Path(a.out)
    reg = json.loads((ROOT / "protocol/prereg_v4.json").read_text())
    eps = G.registered_episodes(reg, RUNS)
    fails = [(e["token"], e["cell"], k) for e in eps for k in ("K", "P") if e[k] is None or e[k]["fail"]]
    assert not fails, fails          # every Validation-set run is status ok, so every pair has a stored score
    R = [e for e in eps if e["traffic"] == "reactive"]
    rows = {"S1-S5": summarize([e for e in R if e["event"] != "none"])}
    for ev in ("S1", "S2", "S3", "S4", "S5"):
        rows[ev] = summarize([e for e in R if e["event"] == ev])
    rows["S6 R"] = summarize([e for e in R if e["event"] == "none"])
    rows["S6 NR"] = summarize([e for e in eps if e["traffic"] == "nonreactive"])
    rows["전체 R (S1-S6)"] = summarize(R)
    env = {k: summarize([e for e in R if e["event"] != "none" and e["env"] == k]) for k in G.ENV.values()}
    lv = {f"{ev}{l}": summarize([e for e in R if e["event"] == ev and e["level"] == l])
          for ev in ("S1", "S2", "S3", "S4", "S5") for l in ("L1", "L2")}
    ev15 = [e for e in R if e["event"] != "none"]
    sc = lambda es, k: st.mean(e[k]["score"] for e in es)  # noqa: E731
    s2c = [e for e in ev15 if e["event"] == "S2" and e["K"]["col"]]
    s453 = [e for e in ev15 if "453cd33f" in e["token"]]
    rest = [e for e in ev15 if e not in s2c and e not in s453]
    post = {"n": len(ev15), "diff": sc(ev15, "K") - sc(ev15, "P"),
            "s2_kmpc_collision": {"pairs": len(s2c), "contrib": sum(e["K"]["score"] - e["P"]["score"] for e in s2c) / len(ev15)},
            "scene_453cd33f": {"pairs": len(s453), "contrib": sum(e["K"]["score"] - e["P"]["score"] for e in s453) / len(ev15)},
            "rest": {"pairs": len(rest), "K": sc(rest, "K"), "P": sc(rest, "P")}}
    res = {"rows": rows, "by_env": env, "by_level": lv, "post_hoc": post}
    OUT.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1))

    f3 = lambda v: f"{v:.3f}"  # noqa: E731
    L = ["# Validation set — nuPlan 점수 (보고용, 판정에 안 씀)", "",
         "값 = Ver3 / PC-Diffuser. 점수는 0–1 (nuPlan 리더보드는 ×100으로 표기).", "",
         "점수 = 각 실행의 nuPlan scenario score 평균. 반응형 칸은 CLS-R 지표 세트, S6 NR은 CLS-NR 세트.",
         "case = Validation Gate와 같은 등록 case (S1–S5 740, S6 R 20, S6 NR 20).", "",
         "| 범위 | case | nuPlan 점수 | 차이 Ver3−PC-D (±SE) | case별 Ver3 높음 / PC-D 높음 / 같음 | 부호검정 p | 0점 실행 |",
         "|---|---|---|---|---|---|---|"]

    def line(name, v):
        t = v["sign_test"]
        return (f"| {name} | {v['pairs']} | {f3(v['K']['score'])} / {f3(v['P']['score'])} | "
                f"{v['mean_diff']:+.3f} (±{v['diff_se']:.3f}) | {t['K_higher']} / {t['P_higher']} / {t['tied']} | "
                f"{t['p_two_sided']:.2g} | {v['K']['zeroed']} / {v['P']['zeroed']} |")
    L += [line(k, v) for k, v in rows.items()]
    L += ["", "## 점수 분해 (S1–S5 합산 및 행별)", "",
          "곱셈 항목 = 1 미만인 실행 수 (하나라도 걸리면 점수가 깎이거나 0). 가중 항목 = 실행 평균 (1이 만점).", "",
          "| 범위 | " + " | ".join(f"{SHORT[m]} ×" for m in MULT) + " | "
          + " | ".join(f"{SHORT[m]} 평균" for m in WAVG) + " |",
          "|---|" + "---|" * (len(MULT) + len(WAVG))]
    for k, v in rows.items():
        L.append(f"| {k} | " + " | ".join(f"{v['K']['mult_fail'][m]} / {v['P']['mult_fail'][m]}" for m in MULT)
                 + " | " + " | ".join(f"{f3(v['K']['wavg_mean'][m])} / {f3(v['P']['wavg_mean'][m])}" for m in WAVG)
                 + " |")
    L += ["", "## 랜덤 도로 환경별 (S1–S5)", "",
          "| 환경 | case | nuPlan 점수 | 차이 Ver3−PC-D (±SE) | case별 Ver3 높음 / PC-D 높음 / 같음 | 부호검정 p | 0점 실행 |",
          "|---|---|---|---|---|---|---|"]
    L += [line(k, v) for k, v in env.items()]
    L += ["", "## 사건 수준별", "",
          "| 칸 | case | nuPlan 점수 | 차이 Ver3−PC-D (±SE) | case별 Ver3 높음 / PC-D 높음 / 같음 | 부호검정 p | 0점 실행 |",
          "|---|---|---|---|---|---|---|"]
    L += [line(k, v) for k, v in lv.items()]
    a, b, r = post["s2_kmpc_collision"], post["scene_453cd33f"], post["rest"]
    L += ["", "## 참고 (사후 분해, 판정·주장에 쓰지 않음)", "",
          f"- S1–S5 점수 차이 {post['diff']:+.4f} 중 S2 Ver3 충돌 {a['pairs']} case가 {a['contrib']:+.4f}, "
          f"log 453c (경로 이탈 후 정지) {b['pairs']} case가 {b['contrib']:+.4f}.",
          f"- 나머지 {r['pairs']} case: {f3(r['K'])} / {f3(r['P'])}. case별로 Ver3가 더 높은 경우가 많은 이유.",
          "- nuPlan 진행률은 주입 사건을 만나지 않은 로그 운전자와 비교한다. 사건에 맞춰 멈추면 점수가 깎인다.",
          "  그래서 이 점수는 사건 대응의 좋고 나쁨을 직접 재지 않는다."]
    OUT.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(OUT.with_suffix(".md"))


if __name__ == "__main__":
    main()
