"""Stage manifests from the registered eligibility rule (protocol/eligibility_v1.json). No planner is run.

Input: the planner-free eligibility list protocol/diag/results/eligible_v0_nuplan-v1.1_mini.json (count_eligible.py:
selection_rule_v0 conditions at t = 0, per log non-overlapping 20 s windows in time order). Per non-dev log:
  1 take the windows in that order; the first one whose S2 event placement passes for every registered trigger gap
    (lane chain builds, event target overlaps no object at t = 0 with 1 m margin) is the log's scenario;
    a log with no passing window is not eligible (recorded with the reason)
  2 sort eligible logs by sha256(salt + log); allocate the QUAL/VULN size to maps by largest remainder
    (proportional to eligible logs per map); within a map take the first logs in hash order; every other eligible
    log goes to the FINAL reserve
Outputs (protocol/manifests/): qual_vuln_v1.json, final_reserve_v1.json, build_report_v1.json

    NUPLAN_VERSION=nuplan-v1.1 .venv/bin/python scripts/build_manifests.py
"""
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from envctl.nuplan_data import data_dirs, load_scenario  # noqa: E402
from formal_run import build_event  # noqa: E402


def main():
    rule = json.loads((ROOT / "protocol/eligibility_v1.json").read_text())
    elig = json.loads((ROOT / rule["eligibility_list"]).read_text())
    assert hashlib.sha256((ROOT / rule["eligibility_list"]).read_bytes()).hexdigest() == rule["eligibility_list_sha256"]
    dev = set(json.loads((ROOT / "used_scenarios.json").read_text())["logs"])
    ver, split = data_dirs()[3:5]
    assert (ver, split) == (rule["data"]["version"], rule["data"]["split"]), (ver, split)
    gaps = rule["placement_check"]["trigger_gaps_m"]
    entries, report = [], []
    for row in sorted(elig["logs"], key=lambda r: r["log"]):
        log = row["log"]
        if log in dev or row.get("dev_exposed"):
            report.append({"log": log, "result": "dev-exposed, excluded"})
            continue
        wins = row.get("eligible_any") or []
        if not wins:
            report.append({"log": log, "result": "no eligible window"})
            continue
        tried = []
        chosen = None
        for w in wins:
            sc = load_scenario(f"{log}:{w['token']}")
            why = []
            for g in gaps:
                try:
                    agent, _, lanes = build_event(sc, float(g), w["side"])
                    if agent.rec.conflict_at_t0:
                        why.append(f"gap {g}: target overlaps {agent.rec.conflict_at_t0[:3]} at t=0")
                    if agent.p.v0_mps <= 0:
                        why.append(f"gap {g}: target speed {agent.p.v0_mps} <= 0")
                except Exception as e:  # noqa: BLE001
                    why.append(f"gap {g}: {type(e).__name__}: {e}"[:200])
            tried.append({"token": w["token"], "fail": why})
            if not why:
                chosen = {"log": log, "token": w["token"], "start_us": w["start_us"],
                          "end_us": w["start_us"] + int(round((sc.get_number_of_iterations() - 1) * sc.database_interval * 1e6)),
                          "map": row["map"], "scenario_type": w["type"], "side": w["side"], "ego_v0_mps": w["ego_v0"],
                          "window_index": len(tried) - 1}
                break
        if chosen:
            entries.append(chosen)
            report.append({"log": log, "result": "eligible", "tried": tried})
        else:
            report.append({"log": log, "result": "no window passes the event placement check", "tried": tried})
        print(json.dumps(report[-1])[:300], flush=True)

    salt = rule["assignment"]["salt"]
    for e in entries:
        e["order_key"] = hashlib.sha256((salt + e["log"]).encode()).hexdigest()
    by_map = defaultdict(list)
    for e in sorted(entries, key=lambda e: e["order_key"]):
        by_map[e["map"]].append(e)
    n_qv = rule["assignment"]["qual_vuln_logs"]
    n = len(entries)
    quota = {m: n_qv * len(v) / n for m, v in by_map.items()}
    alloc = {m: math.floor(q) for m, q in quota.items()}
    rest = n_qv - sum(alloc.values())
    for m in sorted(quota, key=lambda m: (-(quota[m] - alloc[m]), m))[:rest]:
        alloc[m] += 1
    qv, fin = [], []
    for m, lst in sorted(by_map.items()):
        qv += lst[: alloc[m]]
        fin += lst[alloc[m]:]
    qv.sort(key=lambda e: e["order_key"])
    fin.sort(key=lambda e: e["order_key"])
    meta = {"data": {"version": ver, "split": split}, "rule": "protocol/eligibility_v1.json",
            "rule_sha256": hashlib.sha256((ROOT / "protocol/eligibility_v1.json").read_bytes()).hexdigest(),
            "no_planner_run": True}
    out = ROOT / "protocol/manifests"
    out.mkdir(parents=True, exist_ok=True)
    (out / "qual_vuln_v1.json").write_text(json.dumps(dict(meta, set="QUAL+VULN (+CAND)", entries=qv), indent=1))
    (out / "final_reserve_v1.json").write_text(json.dumps(dict(meta, set="FINAL reserve (no planner run until the final stage)",
                                                                 entries=fin), indent=1))
    summ = {"n_eligible_logs": n, "by_map": {m: len(v) for m, v in by_map.items()}, "alloc_qual_vuln": alloc,
            "n_qual_vuln": len(qv), "n_final_reserve": len(fin),
            "results": dict(Counter(r["result"] for r in report))}
    (out / "build_report_v1.json").write_text(json.dumps(dict(meta, summary=summ, logs=report), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
