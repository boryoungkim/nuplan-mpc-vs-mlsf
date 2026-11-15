"""Registered analysis of the qualification and vuln_search stages (frozen with the registration; no tuning).

    .venv/bin/python scripts/analyze_stage.py --registration protocol/prereg_v1.json --out out/formal_v1/analysis_v1.json

Episode outcome = the last usage record of each registered key (protocol/usage/<id>-<ver>.jsonl) and its run file.
  failure (G0)      at-fault collision (nuPlan number_of_all_at_fault_collisions >= 1) or a planner-side status
                    (planner_exception, planner_timeout, invalid_output)
  missing           no record, or runner_error after the registered reruns
  drivable viol.    drivable_area_compliance == 0; planner-side failure counts as a violation
  progress          ego_progress_along_expert_route; planner-side failure = 0
Qualification (G3.1, G3.2) per planner, n = registered QUAL logs:
  native_reproduction  completed (status ok with metrics) >= 95 % of native runs, no shim error
  common_env_driving   (a) fail logs(common) - fail logs(native) <= 0.05 n, drivable-violation logs likewise,
                           mean progress(common) >= mean progress(native) - 0.05
                       (b) fail logs(common) <= 0.10 n and drivable-violation logs(common) <= 0.10 n
                       missing episodes count as failure / violation / progress 0 (against the baseline)
VULN selection (G4) per registered cell, logs paired across the two baselines:
  worst-case imputation for selection: missing MPC = no failure, missing ML+SF = failure
  net = #logs(MPC fails, ML+SF not) - #logs(ML+SF fails, MPC not); selected if net >= 3 and MPC failure logs >= 3;
  at most 3 cells, by net (descending) then registered cell order; none -> "no vulnerable condition"
  interpreted only if both baselines pass qualification; otherwise "inconclusive: baseline not qualified"
  exact two-sided McNemar p (binomial on discordant logs) is reported, not used for selection
"""
import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from protocol.check import _read_jsonl, condition_key, usage_path  # noqa: E402

PLANNER_FAIL = ("planner_exception", "planner_timeout", "invalid_output")
MPC, MLSF = "p2p_mpcc", "pcd"


def binom_two_sided(k, n):
    if n == 0:
        return 1.0
    lo = min(k, n - k)
    p = sum(math.comb(n, i) for i in range(0, lo + 1)) / 2 ** n
    return min(1.0, 2 * p)


def episodes(reg, stage):
    st = reg["stages"][stage]
    man = json.loads((ROOT / reg["datasets"][st["dataset"]]["manifest"]).read_text())
    usage = [u for u in _read_jsonl(usage_path(ROOT, reg)) if u.get("stage") == stage]
    last = {}
    for u in usage:
        last[(u["planner"], u["token"], u["condition"], u["seed"], u["rep"])] = u
    out = {}
    for e in man["entries"]:
        tok = f'{e["log"]}:{e["token"]}'
        for ci, c in enumerate(st["cells"]):
            for p in st["planners"]:
                for s in st["seeds"]:
                    for r in range(st["reps"]):
                        u = last.get((p, tok, condition_key(c), s, r))
                        ep = {"log": e["log"], "token": tok, "cell": ci, "planner": p, "seed": s, "rep": r,
                              "status": u["status"] if u else "not_run"}
                        if u and u["status"] == "ok":
                            d = json.loads(Path(u["run_file"]).read_text())
                            ms = (d.get("nuplan_metrics") or {}).get("metric_scores", {})
                            o = d["outcome"]
                            ep.update({"at_fault": o["at_fault"], "drivable_ok": ms.get("drivable_area_compliance"),
                                       "progress": ms.get("ego_progress_along_expert_route"),
                                       "comfortable": ms.get("ego_is_comfortable"), "ttc_ok": ms.get("time_to_collision_within_bound"),
                                       "nuplan_score": (d.get("nuplan_metrics") or {}).get("scenario_score"),
                                       "abnormal_stop": o["abnormal_stop"], "event_occurred": o["event_occurred"],
                                       "contact_event_target": o["runner_contact_with_event_target_t_s"] is not None,
                                       "min_gap_after_trigger_m": (d.get("event_record") or {}).get("min_gap_after_trigger_m"),
                                       "wall_p50_ms": d["planner_wall_ms"]["p50"], "wall_p95_ms": d["planner_wall_ms"]["p95"],
                                       "wall_max_ms": d["planner_wall_ms"]["max"],
                                       "error": None})
                        elif u:
                            try:
                                ep["error"] = (json.loads(Path(u["run_file"]).read_text())["outcome"]["error"] or "")[-300:]
                            except Exception:  # noqa: BLE001
                                ep["error"] = None
                        ep["missing"] = ep["status"] not in ("ok",) + PLANNER_FAIL
                        ep["fail"] = None if ep["missing"] else (ep["status"] in PLANNER_FAIL or bool(ep.get("at_fault")))
                        ep["drivable_viol"] = None if ep["missing"] else (ep["status"] in PLANNER_FAIL or ep.get("drivable_ok") == 0)
                        ep["progress_eff"] = None if ep["missing"] else (0.0 if ep["status"] in PLANNER_FAIL else ep.get("progress"))
                        out[(p, e["log"], ci, s, r)] = ep
    return out, man, st


def per_log(eps, planner, cell, field, missing_as):
    vals = defaultdict(list)
    for (p, log, ci, s, r), ep in eps.items():
        if p == planner and ci == cell:
            v = ep[field]
            vals[log].append(missing_as if v is None else v)
    return vals


def qualification(reg):
    eps, man, st = episodes(reg, "qualification")
    n = len(man["entries"])
    cells = st["cells"]
    i_nat = next(i for i, c in enumerate(cells) if c["controller"] == "native")
    i_com = next(i for i, c in enumerate(cells) if c["controller"] == "common")
    res = {}
    for p in st["planners"]:
        nat = [ep for k, ep in eps.items() if k[0] == p and k[2] == i_nat]
        completed = sum(1 for ep in nat if ep["status"] == "ok" and ep.get("progress") is not None)
        shim = [ep["token"] for ep in nat if ep.get("error") and "shim" in ep["error"].lower()]
        g31 = completed >= math.ceil(0.95 * len(nat)) and not shim

        def count(cell, field):
            v = per_log(eps, p, cell, field, True)
            return sum(1 for log in v if any(v[log]))

        def mean_prog(cell):
            v = per_log(eps, p, cell, "progress_eff", 0.0)
            xs = [sum(x) / len(x) for x in v.values()]
            return sum(xs) / len(xs) if xs else None
        f_nat, f_com = count(i_nat, "fail"), count(i_com, "fail")
        d_nat, d_com = count(i_nat, "drivable_viol"), count(i_com, "drivable_viol")
        p_nat, p_com = mean_prog(i_nat), mean_prog(i_com)
        a = (f_com - f_nat <= 0.05 * n) and (d_com - d_nat <= 0.05 * n) and (p_com >= p_nat - 0.05)
        b = (f_com <= 0.10 * n) and (d_com <= 0.10 * n)
        res[p] = {"n_logs": n, "native": {"completed": completed, "runs": len(nat), "shim_errors": shim,
                                          "fail_logs": f_nat, "drivable_viol_logs": d_nat, "mean_progress": p_nat},
                  "common": {"fail_logs": f_com, "drivable_viol_logs": d_com, "mean_progress": p_com},
                  "G3.1_native_reproduction": g31, "G3.2a_vs_native": a, "G3.2b_absolute": b,
                  "qualified": bool(g31 and a and b),
                  "statuses": {c: sorted({ep["status"] for k, ep in eps.items() if k[0] == p and k[2] == ci})
                               for ci, c in ((i_nat, "native"), (i_com, "common"))}}
    return res, eps


def vuln(reg, qual):
    eps, man, st = episodes(reg, "vuln_search")
    logs = [e["log"] for e in man["entries"]]
    rows = []
    for ci, c in enumerate(st["cells"]):
        fm = per_log(eps, MPC, ci, "fail", None)
        fs = per_log(eps, MLSF, ci, "fail", None)
        only_m, only_s, both, mpc_fail, miss = [], [], [], 0, 0
        for log in logs:
            m_raw, s_raw = fm.get(log, [None]), fs.get(log, [None])
            miss += sum(v is None for v in m_raw + s_raw)
            m = any(v for v in m_raw if v is not None)            # missing MPC -> no failure
            s = any(True if v is None else v for v in s_raw)       # missing ML+SF -> failure
            mpc_fail += m
            if m and not s:
                only_m.append(log)
            elif s and not m:
                only_s.append(log)
            elif m and s:
                both.append(log)
        net = len(only_m) - len(only_s)

        def rate(planner, field):
            vals = [ep[field] for k, ep in eps.items() if k[0] == planner and k[2] == ci and ep.get(field) is not None]
            return round(sum(1 for v in vals if v) / len(vals), 3) if vals else None

        def mean(planner, field):
            vals = [ep[field] for k, ep in eps.items() if k[0] == planner and k[2] == ci and ep.get(field) is not None]
            return round(sum(vals) / len(vals), 3) if vals else None
        rows.append({"cell": ci, "condition": c, "net": net, "mpc_fail_logs": mpc_fail,
                     "mlsf_fail_logs": len(only_s) + len(both), "mpc_only_fail_logs": only_m,
                     "mlsf_only_fail_logs": only_s, "both_fail_logs": both, "missing_episodes": miss,
                     "mcnemar_exact_p": round(binom_two_sided(len(only_m), len(only_m) + len(only_s)), 4),
                     "meets_rule": net >= 3 and mpc_fail >= 3,
                     "descriptive": {pl: {"event_occurred": rate(pl, "event_occurred"), "drivable_viol": rate(pl, "drivable_viol"),
                                          "abnormal_stop": rate(pl, "abnormal_stop"), "comfortable": rate(pl, "comfortable"),
                                          "contact_event_target": rate(pl, "contact_event_target"),
                                          "mean_progress": mean(pl, "progress_eff"),
                                          "mean_min_gap_after_trigger_m": mean(pl, "min_gap_after_trigger_m"),
                                          "wall_p50_ms_mean": mean(pl, "wall_p50_ms")} for pl in (MPC, MLSF)}})
    both_q = all(q["qualified"] for q in qual.values()) if qual else False
    cand = sorted([r for r in rows if r["meets_rule"]], key=lambda r: (-r["net"], r["cell"]))[:3]
    if not both_q:
        verdict = {"status": "inconclusive: baseline not qualified (G3.3)", "selected": []}
    elif not cand:
        verdict = {"status": "no vulnerable condition (G4.4)", "selected": []}
    else:
        verdict = {"status": "selected", "selected": [{"cell": r["cell"], "condition": r["condition"], "net": r["net"],
                                                       "mpc_only_fail_logs": r["mpc_only_fail_logs"]} for r in cand]}
    return rows, verdict, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["qualification", "vuln_search", "both"], default="both")
    a = ap.parse_args()
    reg = json.loads(Path(a.registration).read_text())
    out = {"registration": a.registration}
    qual, _ = qualification(reg)
    out["qualification"] = qual
    if a.stage in ("vuln_search", "both"):
        rows, verdict, eps = vuln(reg, qual)
        out["vuln_search"] = {"cells": rows, "verdict": verdict}
        out["vuln_episodes"] = [dict(ep, key=list(k)) for k, ep in eps.items()]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"qualification": {p: {k: v for k, v in q.items() if k != "statuses"} for p, q in qual.items()},
                      "vuln_verdict": out.get("vuln_search", {}).get("verdict")}, indent=1, default=str))


if __name__ == "__main__":
    main()
