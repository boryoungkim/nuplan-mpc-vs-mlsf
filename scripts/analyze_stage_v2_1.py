"""v2.1 analysis (protocol/prereg_v2.1.json): v2 + the S6 fallback candidate (option C, declared before any VULN result).

Rule (verdict.fallback_condition):
  1 run the G4 selection on the VULN cells exactly as in v1/v2 (analyze_stage.vuln with the v2 qualification)
  2 only if it selects no cell ("no vulnerable condition"), apply the same G4 rule to the S6 reference cell
    (qualification common cell: no event, mu 0.9, no added delay) using the v1 qualification episodes:
    worst-case imputation, net = #logs(MPC fails, ML+SF not) - #logs(ML+SF fails, MPC not) >= 3 and MPC failure logs >= 3
  3 if it meets the rule, the selected condition is the S6 reference (labelled fallback, post-hoc); otherwise
    "no vulnerable condition"
Episodes: v1 runs only (no v2 / v2.1 runs).

    .venv/bin/python scripts/analyze_stage_v2_1.py --out out/formal_v1/analysis_v2.1.json
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_stage as v1  # noqa: E402
import analyze_stage_v2 as v2  # noqa: E402


def s6_fallback(reg1):
    eps, man, st = v1.episodes(reg1, "qualification")
    i_com = next(i for i, c in enumerate(st["cells"]) if c["controller"] == "common")
    fm = v1.per_log(eps, v1.MPC, i_com, "fail", None)
    fs = v1.per_log(eps, v1.MLSF, i_com, "fail", None)
    only_m, only_s, both, mpc_fail = [], [], [], 0
    for e in man["entries"]:
        log = e["log"]
        m = any(v for v in fm.get(log, [None]) if v is not None)          # missing MPC -> no failure
        s = any(True if v is None else v for v in fs.get(log, [None]))     # missing ML+SF -> failure
        mpc_fail += m
        (only_m if m and not s else only_s if s and not m else both if m and s else []).append(log)
    net = len(only_m) - len(only_s)
    return {"condition": st["cells"][i_com], "net": net, "mpc_fail_logs": mpc_fail, "mpc_only_fail_logs": only_m,
            "mlsf_only_fail_logs": only_s, "both_fail_logs": both, "meets_rule": net >= 3 and mpc_fail >= 3,
            "mcnemar_exact_p": round(v1.binom_two_sided(len(only_m), len(only_m) + len(only_s)), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reg1 = json.loads(v2.V1_REG.read_text())
    qual = v2.qualification_v2(reg1)
    rows, verdict, eps = v1.vuln(reg1, qual)
    fb = s6_fallback(reg1)
    used = verdict["status"].startswith("no vulnerable condition")
    if used and fb["meets_rule"]:
        verdict = {"status": "selected (S6 fallback, v2.1; post-hoc candidate declared before VULN results)",
                   "selected": [{"cell": "S6_reference", "condition": fb["condition"], "net": fb["net"],
                                 "mpc_only_fail_logs": fb["mpc_only_fail_logs"]}]}
    out = {"registration": "protocol/prereg_v2.1.json", "episodes_from": "protocol/prereg_v1.json usage",
           "qualification": qual, "vuln_search": {"cells": rows, "verdict": verdict},
           "s6_fallback": dict(fb, used=bool(used)), "vuln_episodes": [dict(ep, key=list(k)) for k, ep in eps.items()]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"qualified": {p: q["qualified"] for p, q in qual.items()}, "vuln_verdict": verdict,
                      "s6_fallback_used": bool(used)}, indent=1, default=str))


if __name__ == "__main__":
    main()
