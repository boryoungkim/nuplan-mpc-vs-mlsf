"""Registered v3 analysis: qualification (v2 rule) and discovery selection (G4 + P-2 + P-4; no fallback, P-5).

    .venv/bin/python scripts/analyze_v3.py --registration protocol/prereg_v3.json --out out/formal_v3/analysis_v3.json

Episode = last usage record of each registered key (protocol/usage/<id>-v3.jsonl) and its run file.
  failure        at-fault collision or planner-side status (planner_exception, planner_timeout, invalid_output)
  missing        no record, or runner_error after the registered reruns
  first-step crash  planner_exception before any step completed (crash_at_first_step): a failure of that planner, but
                 not evidence for selection (P-4): treated like a missing episode in the selection counts
Qualification (per planner, cells: S6 native NR, S6 common NR) = v2 rule:
  G3.1 completed (status ok with metrics) >= 95 % of native runs, no shim error
  G3.2a failure logs(common) - failure logs(native) <= 0.05 n, drivable-violation logs likewise,
        mean progress(common) >= mean progress(native) - 0.05 (progress until the first at-fault collision, D-g)
  G3.2b completed(common) >= 95 % and drivable-violation logs(common) <= 0.10 n; at-fault logs reported only
Discovery selection over the cells listed in verdict.selection_cells (reactive traffic, 40 cells):
  collision track  selection values: missing or first-step crash -> MPC "no failure", ML+SF "failure". This
                   imputation makes the claim "MPC is weaker here" harder to establish (it never adds MPC-only
                   failures). Raw statuses are reported separately and are not overwritten.
                   net = #logs(MPC fails, ML+SF not) - #logs(ML+SF fails, MPC not) >= 3 and MPC failure logs >= 3
  interpretability a cell where either planner has first-step crashes in >= 2 logs is not selectable (reported);
                   the known cause (pred2plan track table, observation delay) is fixed by envctl/log_view.py
  progress track   S3-S5 cells only; pairs where one planner is "complete" and the other "stuck" (any collision, planner
                   failure or missing in the pair -> excluded); net = #(MPC stuck, ML+SF complete) -
                   #(ML+SF stuck, MPC complete) >= 3 and MPC stuck logs >= 3
  candidates from both tracks ranked by net (descending), then track (collision first), then registered cell order;
  at most 3; none -> "no vulnerable condition" (no improvement stage). Interpreted only if both baselines qualify.
  Exact two-sided McNemar p reported, not used.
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
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(lo + 1)) / 2 ** n)


def episode(u, log, ci, p):
    """One episode from its last usage record (None = not run)."""
    ep = {"log": log, "cell": ci, "planner": p, "status": u["status"] if u else "not_run"}
    if u:
        try:
            d = json.loads(Path(u["run_file"]).read_text())
        except Exception:  # noqa: BLE001
            d = None
        if d:
            o = d["outcome"]
            ms = (d.get("nuplan_metrics") or {}).get("metric_scores", {})
            ep.update({"at_fault": o.get("at_fault"), "crash_first": o.get("crash_at_first_step"),
                       "pass": o.get("pass_outcome"), "drivable_ok": ms.get("drivable_area_compliance"),
                       "progress": o.get("progress_until_first_at_fault"),
                       "comfortable": ms.get("ego_is_comfortable"), "abnormal_stop": o.get("abnormal_stop"),
                       "wall_p50_ms": d["planner_wall_ms"]["p50"], "error": (o.get("error") or "")[-200:]})
    pf = ep["status"] in PLANNER_FAIL
    ep["missing"] = ep["status"] not in ("ok",) + PLANNER_FAIL
    ep["fail"] = None if ep["missing"] else (pf or bool(ep.get("at_fault")))
    ep["drivable_viol"] = None if ep["missing"] else (pf or ep.get("drivable_ok") == 0)
    ep["progress_eff"] = None if ep["missing"] else (0.0 if pf else ep.get("progress"))
    return ep


def last_usage(reg, stage):
    last = {}
    for u in _read_jsonl(usage_path(ROOT, reg)):
        if u.get("stage") == stage:
            last[(u["planner"], u["token"], u["condition"], u["seed"], u["rep"])] = u
    return last


def load(reg, stage):
    st = reg["stages"][stage]
    man = json.loads((ROOT / reg["datasets"][st["dataset"]]["manifest"]).read_text())
    last = last_usage(reg, stage)
    eps = {}
    for e in man["entries"]:
        tok = f'{e["log"]}:{e["token"]}'
        for ci, c in enumerate(st["cells"]):
            for p in st["planners"]:
                for s in st["seeds"]:
                    for r in range(st["reps"]):
                        eps[(p, e["log"], ci, s, r)] = episode(last.get((p, tok, condition_key(c), s, r)), e["log"], ci, p)
    return eps, man, st


def per_log(eps, planner, cell, fn):
    out = defaultdict(list)
    for (p, log, ci, s, r), ep in eps.items():
        if p == planner and ci == cell:
            out[log].append(fn(ep))
    return out


def qualification(reg):
    eps, man, st = load(reg, "qualification")
    n = len(man["entries"])
    i_nat = next(i for i, c in enumerate(st["cells"]) if c["controller"] == "native")
    i_com = next(i for i, c in enumerate(st["cells"]) if c["controller"] == "common" and c["traffic"] == "nonreactive")
    res = {}
    for p in st["planners"]:
        def runs(ci):
            return [ep for k, ep in eps.items() if k[0] == p and k[2] == ci]

        def logs_with(ci, field):
            v = per_log(eps, p, ci, lambda ep: True if ep[field] is None else ep[field])
            return sum(1 for x in v.values() if any(x))

        def mean_prog(ci):
            v = per_log(eps, p, ci, lambda ep: 0.0 if ep["progress_eff"] is None else ep["progress_eff"])
            xs = [sum(x) / len(x) for x in v.values()]
            return sum(xs) / len(xs) if xs else None
        nat, com = runs(i_nat), runs(i_com)
        comp_nat = sum(1 for ep in nat if ep["status"] == "ok" and ep.get("progress") is not None)
        comp_com = sum(1 for ep in com if ep["status"] == "ok" and ep.get("progress") is not None)
        shim = [ep["log"] for ep in nat if "shim" in (ep.get("error") or "").lower()]
        f_n, f_c = logs_with(i_nat, "fail"), logs_with(i_com, "fail")
        d_n, d_c = logs_with(i_nat, "drivable_viol"), logs_with(i_com, "drivable_viol")
        p_n, p_c = mean_prog(i_nat), mean_prog(i_com)
        g31 = comp_nat >= math.ceil(0.95 * len(nat)) and not shim
        g32a = (f_c - f_n <= 0.05 * n) and (d_c - d_n <= 0.05 * n) and (p_c is not None and p_n is not None and p_c >= p_n - 0.05)
        g32b = comp_com >= math.ceil(0.95 * len(com)) and d_c <= 0.10 * n
        res[p] = {"n_logs": n, "native": {"completed": comp_nat, "fail_logs": f_n, "drivable_viol_logs": d_n, "mean_progress": p_n},
                  "common": {"completed": comp_com, "fail_logs": f_c, "drivable_viol_logs": d_c, "mean_progress": p_c},
                  "G3.1": g31, "G3.2a": g32a, "G3.2b": g32b, "qualified": bool(g31 and g32a and g32b)}
    return res


def discovery(reg, qual, loaded=None, cell_logs=None):
    """loaded: (eps, man, st) instead of load(reg, "vuln_search"); cell_logs(ci) -> logs of that cell (default: every
    manifest log). Both are used by the v3.0.1 merge (scripts/analyze_v301.py); v3 calls neither."""
    eps, man, st = loaded if loaded is not None else load(reg, "vuln_search")
    all_logs = [e["log"] for e in man["entries"]]
    sel_cells = reg["verdict"]["selection_cells"]
    rows, cands = [], []
    for ci, c in enumerate(st["cells"]):
        logs = list(cell_logs(ci)) if cell_logs is not None else all_logs
        ev = {p: {log: [] for log in logs} for p in (MPC, MLSF)}
        for (p, log, cj, s, r), ep in eps.items():
            if cj == ci and log in ev[p]:
                ev[p][log].append(ep)
        # collision track (worst-case; first-step crash = missing for selection)
        only_m, only_s, both, mpc_fail = [], [], [], 0
        for log in logs:
            def f(ep, planner):
                if ep["missing"] or ep.get("crash_first"):
                    return planner == MLSF
                return bool(ep["fail"])
            m = any(f(ep, MPC) for ep in ev[MPC][log]) if ev[MPC][log] else False
            s_ = any(f(ep, MLSF) for ep in ev[MLSF][log]) if ev[MLSF][log] else True
            mpc_fail += m
            (only_m if m and not s_ else only_s if s_ and not m else both if m and s_ else []).append(log)
        crash_logs = {p: sorted({log for log in logs for e in ev[p][log] if e.get("crash_first")}) for p in (MPC, MLSF)}
        raw_fail_logs = {p: sorted({log for log in logs for e in ev[p][log] if e["fail"]}) for p in (MPC, MLSF)}
        interpretable = all(len(v) < 2 for v in crash_logs.values())
        row = {"cell": ci, "condition": c, "selection_cell": ci in sel_cells, "interpretable": interpretable,
               "n_logs": len(logs),
               "raw": {"first_step_crash_logs": crash_logs, "fail_logs": raw_fail_logs,
                       "missing_episodes": {p: sum(1 for log in logs for e in ev[p][log] if e["missing"]) for p in (MPC, MLSF)}},
               "collision": {"net": len(only_m) - len(only_s), "mpc_fail_logs": mpc_fail, "mpc_only": only_m,
                             "mlsf_only": only_s, "both": both,
                             "mcnemar_p": round(binom_two_sided(len(only_m), len(only_m) + len(only_s)), 4)}}
        # progress track (S3-S5)
        if c["event"] in ("S3", "S4", "S5"):
            ms, ss, mpc_stuck = [], [], 0
            for log in logs:
                em, es = ev[MPC][log], ev[MLSF][log]
                if not em or not es or any(e["missing"] or e["status"] != "ok" for e in em + es):
                    continue
                pm, ps = em[0]["pass"], es[0]["pass"]
                mpc_stuck += pm == "stuck"
                if pm == "stuck" and ps == "complete":
                    ms.append(log)
                elif ps == "stuck" and pm == "complete":
                    ss.append(log)
            row["progress"] = {"net": len(ms) - len(ss), "mpc_stuck_logs": mpc_stuck, "mpc_stuck_mlsf_complete": ms,
                               "mlsf_stuck_mpc_complete": ss,
                               "mcnemar_p": round(binom_two_sided(len(ms), len(ms) + len(ss)), 4)}
        # descriptive per planner
        row["descriptive"] = {}
        for p in (MPC, MLSF):
            eps_c = [e for log in logs for e in ev[p][log]]
            ok = [e for e in eps_c if e["status"] == "ok"]
            row["descriptive"][p] = {
                "n": len(eps_c), "statuses": dict(sorted({e["status"]: sum(1 for x in eps_c if x["status"] == e["status"]) for e in eps_c}.items())),
                "at_fault_rate": round(sum(1 for e in ok if e.get("at_fault")) / len(ok), 3) if ok else None,
                "first_step_crashes": sum(1 for e in eps_c if e.get("crash_first")),
                "pass": dict(sorted({str(e.get("pass")): sum(1 for x in ok if x.get("pass") == e.get("pass")) for e in ok}.items())),
                "mean_progress": round(sum(e["progress"] for e in ok if e.get("progress") is not None) / max(1, sum(1 for e in ok if e.get("progress") is not None)), 3) if ok else None,
                "drivable_viol_rate": round(sum(1 for e in ok if e.get("drivable_ok") == 0) / len(ok), 3) if ok else None}
        rows.append(row)
        if ci in sel_cells and interpretable:
            cc = row["collision"]
            if cc["net"] >= 3 and cc["mpc_fail_logs"] >= 3:
                cands.append({"cell": ci, "track": "collision", "net": cc["net"], "condition": c, "logs": cc["mpc_only"]})
            pr = row.get("progress")
            if pr and pr["net"] >= 3 and pr["mpc_stuck_logs"] >= 3:
                cands.append({"cell": ci, "track": "progress", "net": pr["net"], "condition": c, "logs": pr["mpc_stuck_mlsf_complete"]})
    cands.sort(key=lambda x: (-x["net"], 0 if x["track"] == "collision" else 1, x["cell"]))
    both_q = bool(qual) and all(q["qualified"] for q in qual.values())
    if not both_q:
        verdict = {"status": "inconclusive: baseline not qualified (G3.3)", "selected": [], "would_select": cands[:3]}
    elif not cands:
        verdict = {"status": "no vulnerable condition (G4.4)", "selected": []}
    else:
        verdict = {"status": "selected", "selected": cands[:3]}
    return rows, verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registration", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["qualification", "both"], default="both")
    a = ap.parse_args()
    reg = json.loads(Path(a.registration).read_text())
    qual = qualification(reg)
    out = {"registration": a.registration, "qualification": qual}
    if a.stage == "both":
        rows, verdict = discovery(reg, qual)
        out["vuln_search"] = {"cells": rows, "verdict": verdict}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"qualification": qual, "verdict": out.get("vuln_search", {}).get("verdict")}, indent=1, default=str))


if __name__ == "__main__":
    main()
