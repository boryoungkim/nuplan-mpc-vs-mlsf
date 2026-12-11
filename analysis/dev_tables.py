#!/usr/bin/env python3
"""Dev set tables of the final presentation (dev set 752 case, 개발용), rebuilt from the dev logs.

    .venv/bin/python analysis/dev_tables.py --runs released/runs/dev --out results/dev_tables

Reads dev/cases.json (the 752 cases and each planner's run file) and the run JSONs in --runs/<planner>/ (release asset
dev_runs.tar.xz; every file's sha256 is checked against dev/cases.json). Writes <out>.md, <out>.json and
dev_episodes.csv next to them. Per-run metrics = scripts/final_gate_v4.py metrics(), as for the Validation set.

The dev set was used to find the weaknesses and to choose the fixes, so these are development results, not a test.
The test is the Validation Gate on the Validation set (results/tables.md).
"""
import argparse
import csv
import hashlib
import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "analysis")]
import final_gate_v4 as G  # noqa: E402
from report_tables import EVENT  # noqa: E402

PL = {"pred2plan": "Original pred2plan", "baseline": "Baseline", "ver3": "Ver3 (final)", "ver3_f1": "Ver3 + F1",
      "pcdiffuser": "PC-Diffuser"}
ENV = {"base": "base (μ 0.9)", "low_friction": "low friction (μ 0.275)", "observation_delay": "observation delay (0.3 s)",
       "actuation_delay": "actuation delay (0.1 s dead time, 0.3 s response)"}
MET = (("col", "At-fault collisions"), ("prog", "Mean progress"), ("cmf", "Comfort violations"),
       ("drv", "Road departures"), ("ab", "Abnormal stops"), ("score", "nuPlan score"))
EXT = "in `results/dev_tables_ext.md`"
TOL = 0.05   # progress: a case counts as lower when it is lower by more than this (the presentation's cell rule)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run_metrics(d):
    m = G.metrics(d)
    if m is None:
        raise SystemExit("runner error in a dev run: not expected")
    if m["fail"]:
        m["score"] = 0.0     # planner-side failure: violation on every metric, progress 0, score 0
    m["emergency"] = any(s.get("emergency") for s in d.get("mpcc_solver") or [])
    return m


def total(es, p):
    q = [e[p] for e in es]
    out = {k: sum(x[k] for x in q) for k in G.BIN}
    out["prog"] = st.mean(x["prog"] for x in q)
    out["score"] = st.mean(x["score"] for x in q)
    out["planner_fail"] = sum(x["fail"] for x in q)
    out["cases"] = len(q)
    return out


def f(v):
    return "–" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="directory with <planner>/<file> dev run JSONs")
    ap.add_argument("--out", required=True, help="output path without suffix (.md and .json are written)")
    a = ap.parse_args()
    man = json.loads((ROOT / "dev" / "cases.json").read_text())
    runs, out = Path(a.runs), Path(a.out)
    eps, bad = [], []
    for c in man["cases"]:
        e = {k: c[k] for k in ("token", "scenario", "level", "road_environment", "cell", "tag")}
        for p in PL:
            fp = runs / p / c["file"]
            if sha256(fp) != c["sha256"][p]:
                bad.append(str(fp))
            e[p] = run_metrics(json.loads(fp.read_text()))
        eps.append(e)
    if bad:
        raise SystemExit(f"{len(bad)} dev run files differ from dev/cases.json, e.g. {bad[0]}")

    res = {"n_cases": len(eps), "totals": {p: total(eps, p) for p in PL}}
    cells = sorted({e["cell"] for e in eps})
    worse = {k: 0 for k in G.BIN + ("prog",)}
    for ci in cells:
        es = [e for e in eps if e["cell"] == ci]
        b, s = total(es, "baseline"), total(es, "pcdiffuser")
        for k in G.BIN:
            worse[k] += b[k] > s[k]
        lo_b = sum(1 for e in es if e["baseline"]["prog"] - e["pcdiffuser"]["prog"] < -TOL)
        lo_s = sum(1 for e in es if e["baseline"]["prog"] - e["pcdiffuser"]["prog"] > TOL)
        worse["prog"] += lo_b > lo_s
    res["baseline_worse_cells"] = dict(worse, cells=len(cells))
    res["by_scenario"] = {ev: {p: total([e for e in eps if e["scenario"] == ev], p) for p in PL}
                          for ev in ("S1", "S2", "S3", "S4", "S5")}
    res["by_road_environment"] = {env: {p: total([e for e in eps if e["road_environment"] == env], p) for p in PL}
                                  for env in ENV}
    clean = {p: sum(1 for e in eps if not any(e[p][k] for k in G.BIN)) for p in PL}
    paired = {}
    for k in G.BIN:
        x = sum(1 for e in eps if e["ver3"][k] and not e["pcdiffuser"][k])
        y = sum(1 for e in eps if e["pcdiffuser"][k] and not e["ver3"][k])
        paired[k] = {"ver3_only": x, "pcdiffuser_only": y, "p_two_sided": G.sign_p(x, y)}
    x = sum(1 for e in eps if e["ver3"]["prog"] < e["pcdiffuser"]["prog"])
    y = sum(1 for e in eps if e["pcdiffuser"]["prog"] < e["ver3"]["prog"])
    paired["prog"] = {"ver3_lower": x, "pcdiffuser_lower": y, "p_two_sided": G.sign_p(x, y)}
    res["paired_ver3_vs_pcdiffuser"] = paired
    res["clean_cases"] = clean
    s1 = res["by_scenario"]["S1"]
    res["facts"] = {
        "pred2plan_to_baseline_col_S1": [s1["pred2plan"]["col"], s1["baseline"]["col"]],
        "pred2plan_to_baseline_col_S2_S5": [sum(res["by_scenario"][ev][p]["col"] for ev in ("S2", "S3", "S4", "S5"))
                                            for p in ("pred2plan", "baseline")],
        "baseline_abnormal_stops_after_solver_failure_stop": sum(1 for e in eps if e["baseline"]["ab"]
                                                                 and e["baseline"]["emergency"]),
        "ver3_col_S2": res["by_scenario"]["S2"]["ver3"]["col"]}
    out.with_suffix(".json").write_text(json.dumps(res, indent=1) + "\n")

    T = res["totals"]
    hdr = "| Planner | " + " | ".join(n for _, n in MET) + " |"
    L = ["# Dev set tables (dev set 752 case, development)", "",
         "Generated by `analysis/dev_tables.py` from the dev logs; do not edit by hand.",
         "Dev set = 20 nuPlan val logs (not the Validation-set logs) × 40 cells (5 scenarios × 2 levels × 4 road "
         "environments) = 800, minus 48 cases where the event cannot be staged (excluded before the comparison) = "
         f"**{len(eps)} cases**, reactive traffic, seed 0, one run each. Cases and run files: `dev/cases.json`.",
         "These are development results: the weaknesses were found and the fixes chosen on these cases. The test is "
         "the Validation Gate on the Validation set (`results/tables.md`).", "",
         "## Table D1. Starting point: original pred2plan · Baseline · PC-Diffuser", "",
         hdr, "|---|" + "---|" * len(MET)]
    for p in ("pred2plan", "baseline", "pcdiffuser"):
        L.append(f"| {PL[p]} | " + " | ".join(f(T[p][k]) for k, _ in MET) + " |")
    L.append(f"| Cells where Baseline is worse than PC-Diffuser (of {len(cells)}) | " +
             " | ".join(str(worse[k]) if k in worse else "–" for k, _ in MET) + " |")
    fa = res["facts"]
    L += ["", "- Original pred2plan = the public pred2plan MPCC as released (공개 MPC). Baseline = the same with 3 "
          "implementation defects fixed (prediction speed bias, reversing while stopped, keeping a stale plan after a "
          "solver failure).",
          f"- At-fault collisions, original pred2plan → Baseline: S1 {fa['pred2plan_to_baseline_col_S1'][0]} → "
          f"{fa['pred2plan_to_baseline_col_S1'][1]}, S2–S5 {fa['pred2plan_to_baseline_col_S2_S5'][0]} → "
          f"{fa['pred2plan_to_baseline_col_S2_S5'][1]}.",
          f"- Baseline abnormal stops: {T['baseline']['ab']}, of which "
          f"{fa['baseline_abnormal_stops_after_solver_failure_stop']} had the solver-failure emergency stop "
          "(fail_stop2) at some step.",
          f"- Worse cells: counts = more violations than PC-Diffuser in the cell; progress = more cases where Baseline's "
          f"progress is lower by more than {TOL} than cases where PC-Diffuser's is.", "",
          "## Table D2. Baseline → Ver1 → Ver2 → Ver3 (lane change off)", "",
          "| Version | At-fault collisions | Comfort violations | Road departures | Abnormal stops | Mean progress | "
          "nuPlan score |", "|---|---|---|---|---|---|---|"]
    order = (("baseline", "Baseline"), (None, "Ver1"), (None, "Ver2"), ("ver3", "Ver3 (final)"),
             ("pcdiffuser", "PC-Diffuser"), ("ver3_f1", "Ver3 + F1 (extra trial, not adopted)"),
             (None, "Ver3 + F1 + H1 (extra trial)"), (None, "Ver3 + F1 + H1 + J (extra trial)"))
    for p, name in order:
        if p is None:
            L.append(f"| {name}: {EXT} | – | – | – | – | – | – |")
        else:
            t = T[p]
            L.append(f"| {name} | {t['col']} | {t['cmf']} | {t['drv']} | {t['ab']} | {f(t['prog'])} | {f(t['score'])} |")
    L += ["", "- Ver3 = the final MPC (`kmpc_ver4/`, lane change off), the same code and settings as on the Validation set. "
          "F1 = emergency braking floor widened to the estimated friction limit (`dev/kmpc_f1/F1.patch`, "
          "`a_emerg` 9.81).",
          f"- Ver1, Ver2, H1 and J: code in `dev/versions/`, logs in the release asset dev_runs_ext.tar.xz "
          f"(`dev/cases_ext.json`), table {EXT} (`analysis/dev_tables_ext.py`).", "",
          "## Table D3. At-fault collisions by scenario", "",
          "| Scenario | Cases | " + " | ".join(PL.values()) + " |", "|---|---|" + "---|" * len(PL)]
    for ev, v in res["by_scenario"].items():
        L.append(f"| {EVENT[ev]} | {v['baseline']['cases']} | " + " | ".join(str(v[p]["col"]) for p in PL) + " |")
    L.append(f"| All | {len(eps)} | " + " | ".join(str(T[p]["col"]) for p in PL) + " |")
    L += ["", "## Table D4. At-fault collisions by road environment", "",
          "| Road environment | Cases | " + " | ".join(PL.values()) + " |", "|---|---|" + "---|" * len(PL)]
    for env, v in res["by_road_environment"].items():
        L.append(f"| {ENV[env]} | {v['baseline']['cases']} | " + " | ".join(str(v[p]["col"]) for p in PL) + " |")
    L += ["", "## Table D5. Ver3 vs PC-Diffuser, case by case", "",
          "Exact two-sided sign test over the cases where the two planners differ.", "",
          "| Metric | Ver3 worse | PC-Diffuser worse | p |", "|---|---|---|---|"]
    for k, name in MET[:-1]:
        t = paired[k]
        a_, b_ = (t["ver3_lower"], t["pcdiffuser_lower"]) if k == "prog" else (t["ver3_only"], t["pcdiffuser_only"])
        L.append(f"| {name} | {a_} | {b_} | {t['p_two_sided']:.2g} |")
    L += ["", f"- Cases without any violation (collision, comfort, road departure, abnormal stop): Ver3 {clean['ver3']}, "
          f"PC-Diffuser {clean['pcdiffuser']}. Ver3's at-fault collisions in S2 cut-in: {fa['ver3_col_S2']} of "
          f"{T['ver3']['col']}.",
          "- Metric definitions as in `results/tables.md`. Planner-side failures (original pred2plan: "
          f"{T['pred2plan']['planner_fail']} exceptions; none for the others) count as a violation on every metric, "
          "progress 0 and nuPlan score 0."]
    out.with_suffix(".md").write_text("\n".join(L) + "\n", encoding="utf-8")

    keys = ("col", "prog", "cmf", "drv", "ab", "score", "status")
    csv_path = out.parent / "dev_episodes.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["token", "scenario", "level", "road_environment", "cell", "tag"] +
                   [f"{p}_{k}" for p in PL for k in keys])
        for e in eps:
            w.writerow([e["token"], e["scenario"], e["level"], e["road_environment"], e["cell"], e["tag"]] +
                       [("" if e[p].get(k) is None else e[p][k]) for p in PL for k in keys])
    print(out.with_suffix(".md"), out.with_suffix(".json"), csv_path, len(eps), "cases")


if __name__ == "__main__":
    main()
