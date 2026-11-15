"""How many logs (recorded drives) satisfy a pre-defined eligibility rule, from scene metadata and the map only.
No planner is run. Dev-exposed logs (used_scenarios.json) are listed separately and not counted as available.

Rule checked: selection_rule_v0.json conditions (S2 cut-in setup: ego on LANE, same-direction adjacent lane,
v >= 8 m/s, adjacent lane free within 30 m, lane chain >= 150 m, geometry check), evaluated per scenario at t = 0.
Per log, windows are taken greedily in time order without overlap (start >= previous accepted start + 20 s),
at most --cap per log. Variant "tagged": the same rule restricted to scenario_type != 'unknown'.

    ../.venv/bin/python ../scripts/count_eligible.py --out ../out/eligible_v0_nuplan-v1.1_mini.json
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from envctl.nuplan_data import builder, data_dirs, scenario_filter  # noqa: E402
from select_scenarios import check  # noqa: E402


def greedy(scs, cap, reasons, tagged_only):
    acc, last = [], None
    for sc in scs:
        if tagged_only and sc.scenario_type == "unknown":
            continue
        t0 = sc._initial_lidar_timestamp
        if last is not None and t0 < last + 20_000_000:
            continue
        info, why = check(sc)
        reasons[why if info is None else "ok"] += 1
        if info is not None:
            acc.append({"token": sc.token, "type": sc.scenario_type, "start_us": t0, "side": info["side"],
                        "ego_v0": info["ego_v0"]})
            last = t0
            if len(acc) >= cap:
                break
    return acc


def main():
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=10)
    ap.add_argument("--limit-logs", type=int, default=None)
    a = ap.parse_args()
    dev = set(json.loads((ROOT / "used_scenarios.json").read_text())["logs"])
    db_dir, _, _, ver, split = data_dirs()
    dbs = sorted(db_dir.glob("*.db"))[: a.limit_logs]
    rows, reasons_any, reasons_tag = [], Counter(), Counter()
    t_start = time.time()
    for db in dbs:
        log = db.stem
        scs = builder([str(db)]).get_scenarios(scenario_filter(), Sequential())
        scs = sorted(scs, key=lambda s: s._initial_lidar_timestamp)
        types = Counter(s.scenario_type for s in scs)
        row = {"log": log, "dev_exposed": log in dev, "n_scenarios": len(scs), "n_types": len(types),
               "n_tagged_scenarios": sum(v for k, v in types.items() if k != "unknown"),
               "map": scs[0].map_api.map_name if scs else None}
        if log not in dev:
            row["eligible_any"] = greedy(scs, a.cap, reasons_any, False)
            row["eligible_tagged"] = greedy(scs, a.cap, reasons_tag, True)
        rows.append(row)
        print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in row.items()}), flush=True)
    avail = [r for r in rows if not r["dev_exposed"]]
    summ = {
        "data": {"version": ver, "split": split, "n_logs": len(rows), "n_dev_exposed_logs": sum(r["dev_exposed"] for r in rows)},
        "rule": "selection_rule_v0 conditions at t=0; non-overlapping 20 s windows; cap per log",
        "cap_per_log": a.cap,
        "logs_with_eligible_any": sum(1 for r in avail if r["eligible_any"]),
        "logs_with_eligible_tagged": sum(1 for r in avail if r["eligible_tagged"]),
        "windows_any_total": sum(len(r["eligible_any"]) for r in avail),
        "windows_tagged_total": sum(len(r["eligible_tagged"]) for r in avail),
        "logs_by_map": dict(Counter(r["map"] for r in avail if r["eligible_any"])),
        "tagged_types": dict(Counter(w["type"] for r in avail for w in r["eligible_tagged"])),
        "reasons_any": dict(reasons_any), "reasons_tagged": dict(reasons_tag),
        "elapsed_s": round(time.time() - t_start), "no_planner_run": True}
    Path(a.out).write_text(json.dumps({"summary": summ, "logs": rows}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
