"""v3 stage manifests from val logs (protocol/v3/eligibility_v3.json). No planner is run.

Per log (dev-exposed logs, PC-Diffuser training logs and logs that are also in the mini split excluded), scenarios of the official challenge extraction in
time order, windows at least 20 s apart; the first window that satisfies all of
  1 selection_rule_v0 conditions at t = 0 (scripts/select_scenarios.py check(): ego on a LANE with a same-direction
    adjacent lane, ego speed >= 8 m/s, adjacent lane free within 30 m, both centre lines chain >= 150 m, geometry check)
  2 ego lane free ahead: no vehicle centre within |d| < 2.0 m of the ego-lane centre line and 0 < s - s_front < 100 m
    (the S1/S3/S4/S5 vehicles are inserted there; an existing lead would mask the event)
  3 placement: for every registered event x level, the scripted vehicles overlap no object at t = 0 (1 m margin)
is the log's scenario. Assignment: sha256(salt + log) order, largest-remainder allocation of the discovery size to maps,
first logs in hash order within each map; all other eligible logs form the FINAL reserve (no planner run on it before
the final stage).

    NUPLAN_VERSION=nuplan-v1.1 NUPLAN_SPLIT=val .venv/bin/python scripts/build_manifests_v3.py --procs 6
"""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RULE = ROOT / "protocol/v3/eligibility_v3.json"


def lane_free_ahead(sc, side, ahead_m, half_w):
    from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
    from envctl.events import LanePath, lanes_from_nuplan_map
    from formal_run import EGO_FRONT_M
    e = sc.initial_ego_state
    ego_xy, _, _, _ = lanes_from_nuplan_map(sc.map_api, e, side)
    lane = LanePath(ego_xy)
    s_e, _ = lane.project(e.center.x, e.center.y)
    front = s_e + EGO_FRONT_M
    for o in sc.initial_tracked_objects.tracked_objects.get_tracked_objects_of_type(TrackedObjectType.VEHICLE):
        s, d = lane.project(o.center.x, o.center.y)
        if abs(d) < half_w and 0.0 < s - front < ahead_m:
            return False, o.track_token
    return True, None


def one_log(args):
    db, rule = args
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential
    from envctl.nuplan_data import builder, scenario_filter
    from select_scenarios import check
    from formal_run_v3 import EVENT_LEVELS, build_event_v3
    log = Path(db).stem
    try:
        scs = sorted(builder([db]).get_scenarios(scenario_filter(), Sequential()), key=lambda s: s._initial_lidar_timestamp)
    except Exception as ex:  # noqa: BLE001
        return {"log": log, "result": f"load error {type(ex).__name__}"}
    reasons = Counter()
    last = None
    for sc in scs:
        t0 = sc._initial_lidar_timestamp
        if last is not None and t0 < last + 20_000_000:
            continue
        info, why = check(sc)
        if info is None:
            reasons[why.split(" ")[0]] += 1
            continue
        last = t0                        # a window that passed rule 1 consumes 20 s, whatever rules 2-3 say
        ok, blocker = lane_free_ahead(sc, info["side"], rule["lane_free_ahead_m"], rule["lane_half_width_m"])
        if not ok:
            reasons["lead vehicle within 100 m"] += 1
            continue
        bad = []
        for ev in EVENT_LEVELS:
            for lv in EVENT_LEVELS[ev]:
                try:
                    e, _ = build_event_v3(sc, ev, lv, info["side"], None)
                    if e.rec["conflict_at_t0"]:
                        bad.append(f"{ev}{lv}: overlap {e.rec['conflict_at_t0'][:2]}")
                except Exception as ex:  # noqa: BLE001
                    bad.append(f"{ev}{lv}: {type(ex).__name__}")
        if bad:
            reasons["placement"] += 1
            continue
        return {"log": log, "result": "eligible", "map": sc.map_api.map_name,
                "entry": {"log": log, "token": sc.token, "start_us": t0,
                          "end_us": t0 + int(round((sc.get_number_of_iterations() - 1) * sc.database_interval * 1e6)),
                          "map": sc.map_api.map_name, "scenario_type": sc.scenario_type, "side": info["side"],
                          "ego_v0_mps": info["ego_v0"]},
                "reasons_before": dict(reasons)}
    return {"log": log, "result": "no eligible window", "reasons": dict(reasons)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    from envctl.nuplan_data import data_dirs
    rule = json.loads(RULE.read_text())
    db_dir, _, _, ver, split = data_dirs()
    assert (ver, split) == (rule["data"]["version"], rule["data"]["split"]), (ver, split)
    dev = set(json.loads((ROOT / "used_scenarios.json").read_text())["logs"])
    train = set(json.loads((ROOT / rule["exclude_training_list"]).read_text()))
    mini = {p.stem for p in Path(rule["exclude_mini_dir"]).glob("*.db")}
    dbs = sorted(db_dir.glob("*.db"))[: a.limit]
    excluded = {"dev": [d.stem for d in dbs if d.stem in dev], "train": [d.stem for d in dbs if d.stem in train],
                "mini": [d.stem for d in dbs if d.stem in mini]}
    todo = [str(d) for d in dbs if d.stem not in dev and d.stem not in train and d.stem not in mini]
    with Pool(a.procs) as p:
        res = p.map(one_log, [(d, rule) for d in todo], chunksize=1)
    elig = [r for r in res if r["result"] == "eligible"]
    salt = rule["assignment"]["salt"]
    for r in elig:
        r["entry"]["order_key"] = hashlib.sha256((salt + r["log"]).encode()).hexdigest()
    by_map = defaultdict(list)
    for r in sorted(elig, key=lambda r: r["entry"]["order_key"]):
        by_map[r["map"]].append(r["entry"])
    n_d, n = rule["assignment"]["discovery_logs"], len(elig)
    quota = {m: n_d * len(v) / n for m, v in by_map.items()} if n else {}
    alloc = {m: math.floor(q) for m, q in quota.items()}
    for m in sorted(quota, key=lambda m: (-(quota[m] - alloc[m]), m))[: max(0, n_d - sum(alloc.values()))]:
        alloc[m] += 1
    disc, fin = [], []
    for m, lst in sorted(by_map.items()):
        disc += lst[: alloc.get(m, 0)]
        fin += lst[alloc.get(m, 0):]
    disc.sort(key=lambda e: e["order_key"])
    fin.sort(key=lambda e: e["order_key"])
    meta = {"data": {"version": ver, "split": split}, "rule": str(RULE.relative_to(ROOT)),
            "rule_sha256": hashlib.sha256(RULE.read_bytes()).hexdigest(), "no_planner_run": True}
    out = ROOT / "protocol/v3/manifests"
    out.mkdir(parents=True, exist_ok=True)
    (out / "discovery_v3.json").write_text(json.dumps(dict(meta, set="QUAL + DISCOVERY (+CAND)", entries=disc), indent=1))
    (out / "final_reserve_v3.json").write_text(json.dumps(dict(meta, set="FINAL reserve", entries=fin), indent=1))
    summ = {"n_db": len(dbs), "excluded": {k: len(v) for k, v in excluded.items()}, "n_eligible_logs": n,
            "by_map": {m: len(v) for m, v in by_map.items()}, "alloc_discovery": alloc, "n_discovery": len(disc),
            "n_final_reserve": len(fin), "results": dict(Counter(r["result"] for r in res)),
            "reasons_total": dict(sum((Counter(r.get("reasons", {})) + Counter(r.get("reasons_before", {})) for r in res), Counter()))}
    (out / "build_report_v3.json").write_text(json.dumps(dict(meta, summary=summ, excluded=excluded, logs=res), indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
