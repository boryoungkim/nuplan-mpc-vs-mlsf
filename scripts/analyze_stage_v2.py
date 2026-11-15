"""v2 analysis (protocol/prereg_v2.json): the v1 episodes with the v2 qualification rule. scripts/analyze_stage.py
(frozen with v1) is not modified; episode loading, failure definition and the VULN selection rule are imported from it.

Change v1 -> v2 (protocol/CHANGE_v2.md), G3.2 common_env_driving:
  (a) unchanged: fail logs(common) - fail logs(native) <= 0.05 n, drivable-violation logs likewise,
      mean progress(common) >= mean progress(native) - 0.05
  (b) v1: fail logs(common) <= 0.10 n and drivable-violation logs(common) <= 0.10 n
      v2: completed runs(common) >= 95 % (status ok with nuPlan metrics) and drivable-violation logs(common) <= 0.10 n;
          at-fault collision logs are reported, not a criterion
Episodes: the v1 runs (protocol/usage/nuplan-mpc-vs-mlsf-v1.jsonl), read through the v1 registration; no v2 runs.

    .venv/bin/python scripts/analyze_stage_v2.py --out out/formal_v1/analysis_v2.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_stage as v1  # noqa: E402

V1_REG = ROOT / "protocol/prereg_v1.json"


def qualification_v2(reg_v1):
    q1, eps = v1.qualification(reg_v1)
    st = reg_v1["stages"]["qualification"]
    i_com = next(i for i, c in enumerate(st["cells"]) if c["controller"] == "common")
    out = {}
    for p, q in q1.items():
        n = q["n_logs"]
        com = [ep for k, ep in eps.items() if k[0] == p and k[2] == i_com]
        completed = sum(1 for ep in com if ep["status"] == "ok" and ep.get("progress") is not None)
        b2 = completed >= math.ceil(0.95 * len(com)) and q["common"]["drivable_viol_logs"] <= 0.10 * n
        out[p] = dict(q, **{"common_completed": completed, "common_runs": len(com),
                            "G3.2b_absolute_v1_reported": q["G3.2b_absolute"], "G3.2b_v2": b2,
                            "at_fault_logs_common_reported": q["common"]["fail_logs"],
                            "qualified_v1": q["qualified"],
                            "qualified": bool(q["G3.1_native_reproduction"] and q["G3.2a_vs_native"] and b2)})
        out[p].pop("G3.2b_absolute", None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", choices=["qualification", "both"], default="both")
    a = ap.parse_args()
    reg1 = json.loads(V1_REG.read_text())
    qual = qualification_v2(reg1)
    out = {"registration": "protocol/prereg_v2.json", "episodes_from": "protocol/prereg_v1.json usage", "qualification": qual}
    if a.stage == "both":
        rows, verdict, eps = v1.vuln(reg1, qual)
        out["vuln_search"] = {"cells": rows, "verdict": verdict}
        out["vuln_episodes"] = [dict(ep, key=list(k)) for k, ep in eps.items()]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"qualification": {p: {k: v for k, v in q.items() if k != "statuses"} for p, q in qual.items()},
                      "vuln_verdict": out.get("vuln_search", {}).get("verdict")}, indent=1, default=str))


if __name__ == "__main__":
    main()
