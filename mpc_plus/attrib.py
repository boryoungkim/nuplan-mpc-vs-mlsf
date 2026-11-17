"""Cause attribution and cell reselection (protocol/v311/ATTRIB_RESELECT.md).

    attrib.py jobs out/attrib/jobs.json [--all]   # rerun list: original-MPC failures in the top-3 candidate cells per event
    attrib.py eval out/attrib/eval.json [--all]   # per-cell generic failures and the v3.0.2 selection on them

--all (extension, protocol/v311/ATTRIB_EXTEND.md): every collision-track candidate cell of every event, not only the top 3.

The defect-fix MPC (pred_raw, no_reverse, fail_stop) is used only to tell pred2plan-specific failures from generic
ones. It is never MPC+. A run counts as a failure as in the registered analysis: planner failure status or at-fault
collision (out/dev_improve/screen_eval.py ep())."""
import json
import sys
from collections import defaultdict
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "scripts"), str(R), str(R / "out/dev_improve")]

VARIANT = "pred_raw,no_reverse,fail_stop"
TOP_K = 3
THR = 3          # v3.0.2 candidate threshold (net >= 3 and MPC failure logs >= 3)
OUT_DIR = "out/attrib/runs"


def _rows():
    return json.loads((R / "out/formal_v3/analysis_v302.json").read_text())["vuln_search"]["cells"]


ALL = "--all" in sys.argv


def candidates_top_k():
    import analyze_v302 as a
    rows = _rows()
    cands = a.candidates(rows, [r["cell"] for r in rows if r.get("selection_cell")])
    per = defaultdict(list)
    for x in sorted(cands, key=a.order):
        if x["track"] == "collision":
            per[x["condition"]["event"]].append(x)
    return {ev: (xs if ALL else xs[:TOP_K]) for ev, xs in sorted(per.items())}


def jobs():
    rows = {r["cell"]: r for r in _rows()}
    tok = {e["log"]: e["token"] for e in json.loads((R / "protocol/v3/manifests/discovery_v3.json").read_text())["entries"]}
    out = []
    for ev, xs in candidates_top_k().items():
        for x in xs:
            c = rows[x["cell"]]["collision"]
            for log in sorted(set(c["mpc_only"]) | set(c["both"])):
                out.append({"variant": VARIANT, "cell": str(x["cell"]), "event": ev, "token": f"{log}:{tok[log]}",
                            "cond": x["condition"], "steps": 1000, "out": f"{OUT_DIR}/c{x['cell']}_{tok[log]}.json"})
    return out


def evaluate():
    import screen_eval as se
    rows = {r["cell"]: r for r in _rows()}
    res = {"cells": {}, "missing": []}
    for ev, xs in candidates_top_k().items():
        for x in xs:
            c = rows[x["cell"]]["collision"]
            fails = sorted(set(c["mpc_only"]) | set(c["both"]))
            tok = {e["log"]: e["token"] for e in json.loads((R / "protocol/v3/manifests/discovery_v3.json").read_text())["entries"]}
            generic, defect = [], []
            for log in fails:
                e = se.ep(R / OUT_DIR / f"c{x['cell']}_{tok[log]}.json")
                if e is None:
                    res["missing"].append([x["cell"], log])
                    continue
                (generic if e["fail"] else defect).append(log)
            g_only = [lg for lg in generic if lg in c["mpc_only"]]
            net_g = len(g_only) - len(c["mlsf_only"])
            res["cells"][x["cell"]] = {"event": ev, "condition": x["condition"], "net_original": x["net"],
                                       "mpc_fail_original": len(fails), "defect_failures": len(defect),
                                       "generic_failures": len(generic), "net_generic": net_g,
                                       "generic_logs": generic, "defect_logs": defect}
    best = {}
    for cell, r in sorted(res["cells"].items(), key=lambda kv: (-kv[1]["net_generic"], kv[0])):
        if r["net_generic"] >= THR and r["generic_failures"] >= THR:
            best.setdefault(r["event"], cell)
    res["selected"] = [{"event": ev, "cell": cell} for ev, cell in sorted(best.items())]
    res["events_without_cell"] = sorted({r["event"] for r in res["cells"].values()} - set(best))
    return res


if __name__ == "__main__":
    cmd, path = sys.argv[1], Path(sys.argv[2])
    path.parent.mkdir(parents=True, exist_ok=True)
    if cmd == "jobs":
        js = jobs()
        path.write_text(json.dumps(js, indent=0))
        print(f"{len(js)} runs; cells: " + ", ".join(f"{ev} {[x['cell'] for x in xs]}" for ev, xs in candidates_top_k().items()))
    elif cmd == "eval":
        res = evaluate()
        path.write_text(json.dumps(res, indent=1))
        for cell, r in res["cells"].items():
            print(f"{r['event']} cell {cell:2d}: original MPC failures {r['mpc_fail_original']:2d} -> defect {r['defect_failures']:2d}, "
                  f"generic {r['generic_failures']:2d} (net {r['net_original']} -> {r['net_generic']})")
        print("selected:", res["selected"], "| events without a cell:", res["events_without_cell"], "| missing:", len(res["missing"]))
