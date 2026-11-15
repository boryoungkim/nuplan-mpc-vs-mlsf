"""Planner-free driving statistics from nuPlan log DBs, used to ground the S1-S5 event parameters (v3 decision D-c).

Reads ego poses and vehicle boxes straight from the SQLite logs (no simulation, no planner). Default input: the v1.1
mini split, which is no longer used for evaluation. Quantities (ego frame = rear axle, x forward, y left):
  lead          nearest vehicle with 0 < x, |y| < 1.5 m, heading within 30 deg; gap = x - ego front - length/2
                -> time headway (gap / v_ego, v_ego > 3 m/s), relative speed v_lead - v_ego
  braking       longitudinal deceleration of vehicles that were a lead at least once: speed difference over 0.4 s
                (10 Hz series), per (track, braking episode) the peak deceleration
  cut-in        a vehicle ahead (0 < x < 50 m, heading within 30 deg) whose |y| goes from >= 2.8 m to <= 0.7 m within
                8 s while the ego keeps its heading (< 5 deg change in that window, so ego lane changes are not counted)
                -> gap and relative speed when |y| first <= 1.75 m (lane boundary), lateral move duration 2.8 -> 0.7 m
  slow ahead    lead at 35-60 m: v_ego - v_lead
Ego-frame lateral offsets approximate lane offsets on straight roads; curves add error (stated in the output).

    .venv/bin/python scripts/event_stats.py --out protocol/v3/event_stats_mini.json
"""
import argparse
import glob
import json
import math
import os
import sqlite3
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

FRONT = 4.049      # Pacifica rear axle -> front bumper (nuplan get_pacifica_parameters().front_length)
DT = 0.1


def yaw_q(qw, qx, qy, qz):
    return math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def one_log(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    frames = c.execute("""select lp.token, lp.timestamp, ep.x, ep.y, ep.qw, ep.qx, ep.qy, ep.qz, ep.vx, ep.vy
                          from lidar_pc lp join ego_pose ep on lp.ego_pose_token = ep.token order by lp.timestamp""").fetchall()
    frames = frames[::2]                       # 20 Hz -> 10 Hz
    keep = {f[0]: i for i, f in enumerate(frames)}
    boxes = defaultdict(list)
    for lp, tt, x, y, yaw, vx, vy, ln in c.execute(
            """select b.lidar_pc_token, b.track_token, b.x, b.y, b.yaw, b.vx, b.vy, b.length from lidar_box b
               join track t on b.track_token = t.token join category k on t.category_token = k.token
               where k.name = 'vehicle'"""):
        i = keep.get(lp)
        if i is not None:
            boxes[i].append((tt, x, y, yaw, math.hypot(vx, vy), ln))
    c.close()
    ego = np.array([(f[2], f[3], yaw_q(*f[4:8]), math.hypot(f[8], f[9])) for f in frames])
    out = {"thw": [], "lead_rel_v": [], "slow_rel_v": [], "cutin": [], "brake_peaks": []}
    track_v = defaultdict(dict)                # track -> {frame: speed}
    lead_tracks = set()
    rel = defaultdict(dict)                    # track -> {frame: (lx, ly, dyaw)}
    for i, bl in boxes.items():
        ex, ey, eh, ev = ego[i]
        c_, s_ = math.cos(eh), math.sin(eh)
        best = None
        for tt, x, y, yaw, v, ln in bl:
            track_v[tt][i] = v
            dx, dy = x - ex, y - ey
            lx, ly = c_ * dx + s_ * dy, -s_ * dx + c_ * dy
            dyaw = abs(wrap(yaw - eh))
            rel[tt][i] = (lx, ly, dyaw, ln)
            if ev > 3.0 and lx > 0 and abs(ly) < 1.5 and dyaw < math.radians(30):
                gap = lx - FRONT - ln / 2
                if gap > 0 and (best is None or gap < best[0]):
                    best = (gap, tt, v)
        if best and best[0] < 80:
            gap, tt, v = best
            lead_tracks.add(tt)
            out["thw"].append(gap / ev)
            out["lead_rel_v"].append(v - ev)
            if 35 <= gap <= 60:
                out["slow_rel_v"].append(ev - v)
    # braking peaks of lead vehicles
    for tt in lead_tracks:
        fr = sorted(track_v[tt])
        v = np.array([track_v[tt][f] for f in fr])
        if len(v) < 9:
            continue
        cont = np.diff(fr) == 1
        a = np.full(len(v), np.nan)
        for k in range(2, len(v) - 2):
            if cont[k - 2:k + 2].all() and v[k] > 1.0:
                a[k] = (v[k + 2] - v[k - 2]) / (4 * DT)
        ep_min = None
        for x in a:
            if not np.isnan(x) and x < -0.5:
                ep_min = x if ep_min is None else min(ep_min, x)
            elif ep_min is not None:
                out["brake_peaks"].append(-ep_min)
                ep_min = None
        if ep_min is not None:
            out["brake_peaks"].append(-ep_min)
    # cut-ins (ego keeps heading)
    for tt, d in rel.items():
        fr = sorted(d)
        for j, f0 in enumerate(fr):
            lx0, ly0, dy0, ln = d[f0]
            if not (2.8 <= abs(ly0) <= 4.5 and 0 < lx0 < 50 and dy0 < math.radians(30)):
                continue
            if j > 0 and fr[j - 1] == f0 - 1 and abs(d[fr[j - 1]][1]) >= 2.8:
                continue                        # start only at the last frame with |y| >= 2.8 before moving in
            cross = end = None
            for f in fr[j + 1:]:
                if f - f0 > 80 or f != fr[fr.index(f) - 1] + 1:
                    break
                lx, ly, dyaw, _ = d[f]
                if not (0 < lx < 50):
                    break
                if cross is None and abs(ly) <= 1.75:
                    cross = f
                if abs(ly) <= 0.7:
                    end = f
                    break
            if cross is None or end is None:
                continue
            if abs(wrap(ego[end][2] - ego[f0][2])) > math.radians(5) or ego[cross][3] < 3.0:
                continue
            lx, ly, _, ln = d[cross]
            out["cutin"].append({"gap_m": lx - FRONT - ln / 2, "rel_v": track_v[tt].get(cross, np.nan) - ego[cross][3],
                                 "duration_s": (end - f0) * DT, "ego_v": ego[cross][3]})
            break                               # one cut-in per track
    return os.path.basename(db), out


def pct(x, qs=(5, 25, 50, 75, 95, 99)):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)])
    return {"n": int(len(x)), **({f"p{q}": round(float(np.percentile(x, q)), 3) for q in qs} if len(x) else {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dbs", default="/data/jadebr/nuplan/dataset/nuplan-v1.1/splits/mini/*.db")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dbs = sorted(glob.glob(a.dbs))
    with Pool(a.procs) as p:
        res = p.map(one_log, dbs)
    agg = defaultdict(list)
    for _, o in res:
        for k, v in o.items():
            agg[k] += v
    ci = agg["cutin"]
    summ = {
        "source": {"dbs": a.dbs, "n_logs": len(dbs), "sampling": "10 Hz", "no_planner_run": True,
                   "caveat": "ego-frame lateral offset approximates lane offset; curves add error"},
        "lead_time_headway_s": pct(agg["thw"]),
        "lead_rel_speed_mps (v_lead - v_ego)": pct(agg["lead_rel_v"]),
        "lead_braking_peak_decel_mps2": pct(agg["brake_peaks"]),
        "slow_ahead_35_60m_speed_deficit_mps (v_ego - v_lead)": pct(agg["slow_rel_v"]),
        "cutin_count": len(ci),
        "cutin_gap_at_boundary_m": pct([x["gap_m"] for x in ci]),
        "cutin_rel_speed_mps (v_obj - v_ego)": pct([x["rel_v"] for x in ci]),
        "cutin_lateral_duration_s (2.8 -> 0.7 m)": pct([x["duration_s"] for x in ci]),
        "cutin_ego_speed_mps": pct([x["ego_v"] for x in ci]),
    }
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"summary": summ, "per_log_counts": {n: {k: len(v) for k, v in o.items()} for n, o in res}},
              open(a.out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
