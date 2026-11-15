"""Analysis of the P1 / P2 / A9 diagnostics exactly as pre-specified in protocol/diag/P1P2A9_PLAN.md.

    python3 scripts/analyze_diag.py out/diag_p1p2a9_v1 > out/diag_p1p2a9_v1/ANALYSIS.md
Writes <dir>/analysis.json as well. Collisions and scores are reported as recorded values only.
"""
import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

G = 9.81
ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return json.loads(Path(p).read_text())


def runs_of(r):
    return r.get("plant_log") or []


def mu_of(r):
    if "condition" in r:
        return r["condition"]["mu"]
    return r["manifest"]["env"]["plant"]["mu"]


def trace_xyv(r):
    tr = r["trace"]
    if "x" in tr[0]:
        return np.array([[t["x"], t["y"], t["v"]] for t in tr])
    return np.array([[t["ego_x"], t["ego_y"], t["ego_v"]] for t in tr])


def bit_compare(a, b):
    n = min(len(a), len(b))
    if len(a) != len(b):
        note = f"length {len(a)} vs {len(b)}"
    else:
        note = ""
    d = np.abs(a[:n] - b[:n])
    diff_rows = np.where(d.max(axis=1) > 0)[0]
    return {"identical": bool(len(diff_rows) == 0 and not note), "first_diff_step": int(diff_rows[0]) if len(diff_rows) else None,
            "max_abs_diff": float(d.max()) if n else None, "note": note}


def runs_of_true(mask):
    best, cur, first = 0, 0, None
    for i, m in enumerate(mask):
        if m:
            cur += 1
            best = max(best, cur)
            if first is None:
                first = i
        else:
            cur = 0
    return best, first


# ------------------------------------------------------------------------------------------------ P1
def p1_one(r):
    pl = runs_of(r)
    mu = mu_of(r)
    a_ideal = np.array([p["a_ideal"] for p in pl])
    a_lag = np.array([p["a_after_lag"] for p in pl])
    a_fr = np.array([p["a_after_friction"] for p in pl])
    a_lat = np.array([p["a_lat"] for p in pl])
    a_lat_d = np.array([p["a_lat_demand"] for p in pl])
    act = np.array([p["friction_active"] for p in pl])
    t_us = np.array([p["t_us"] for p in pl])
    out = {"mu": mu, "steps": len(pl)}
    tot = np.hypot(a_fr, a_lat)
    dem = np.hypot(a_lag, a_lat_d)
    out.update({"a_cmd_min": round(float(a_ideal.min()), 2), "a_cmd_max": round(float(a_ideal.max()), 2),
                "a_lag_min": round(float(a_lag.min()), 2), "a_lag_max": round(float(a_lag.max()), 2),
                "a_applied_min": round(float(a_fr.min()), 2), "a_applied_max": round(float(a_fr.max()), 2),
                "a_total_demand_max": round(float(dem.max()), 2), "a_total_applied_max": round(float(tot.max()), 2),
                "a_lat_demand_absmax": round(float(np.abs(a_lat_d).max()), 2)})
    # I1, I2
    if mu is not None:
        amax = mu * G
        out["I1_max_excess"] = float((tot - amax).max())
        out["I1_ok"] = bool((tot <= amax + 1e-9).all())
        exp_lat = np.sign(a_lat_d) * np.minimum(np.abs(a_lat_d), amax)
        exp_lon = np.sign(a_lag) * np.minimum(np.abs(a_lag), np.sqrt(np.maximum(amax ** 2 - exp_lat ** 2, 0)))
        out["I2_lat_err_max"] = float(np.abs(a_lat - exp_lat).max())
        out["I2_lon_err_max"] = float(np.abs(a_fr - exp_lon).max())
        out["I2_ok"] = bool(out["I2_lat_err_max"] < 1e-6 and out["I2_lon_err_max"] < 1e-9)
        longest, first = runs_of_true(act)
        out.update({"sat_steps": int(act.sum()), "sat_first_t_s": None if first is None else round((t_us[first] - t_us[0]) * 1e-6, 1),
                    "sat_longest_s": round(longest * 0.1, 1), "sat_lat_steps": int((np.abs(a_lat_d) > amax).sum()),
                    "cmd_over_mu_steps": int((np.abs(a_ideal) > amax).sum())})
    out["steps_cmd_over_0.9g"] = int((np.hypot(a_ideal, a_lat_d) > 0.9 * G).sum())
    out["steps_lag_over_0.9g"] = int((dem > 0.9 * G).sum())
    # Q3: velocity change vs applied accel
    v = np.array([p["v"] for p in pl])
    dt = np.diff(t_us) * 1e-6
    if len(v) > 1:
        out["Q3_dv_dt_minus_a_applied_max"] = float(np.abs(np.diff(v) / dt - a_fr[:-1]).max())
    # Q2: denoising
    cb = r.get("cbf_log") or []
    if cb:
        mism, spread, modified, qpf, slack, ncalls = 0, [], 0, 0, 0, Counter()
        for i, st in enumerate(cb):
            calls = st["calls"]
            ncalls[len(calls)] += 1
            if not calls or i >= len(pl):
                continue
            if abs(calls[-1]["action"][0] - pl[i]["a_ideal"]) > 1e-9:
                mism += 1
            ks = [c["a_safe_k0"] for c in calls if c["a_safe_k0"] is not None]
            spread.append(max(ks) - min(ks) if ks else 0.0)
            last = calls[-1]
            if last["a_des_k0"] is not None and abs(last["a_safe_k0"] - last["a_des_k0"]) > 1e-6:
                modified += 1
            qpf += sum(len(c["qp_fail"]) for c in calls)
            slack += sum(c["n_slack_steps"] for c in calls)
        out.update({"Q2_calls_per_step": dict(ncalls), "Q2_final_action_neq_plant_cmd": mism,
                    "Q2_denoise_spread_a_safe_k0_max": round(float(max(spread)), 2) if spread else None,
                    "Q2_steps_cbf_modified_final": modified, "Q2_qp_fail_records": qpf, "Q2_slack_steps": slack})
    # recorded only
    m = r.get("nuplan_metrics") or {}
    st = (m.get("statistics") or {}).get("no_ego_at_fault_collisions", {})
    out["recorded_only"] = {"nuplan_score": None if "scenario_score" not in m else round(m["scenario_score"], 3),
                            "n_at_fault": st.get("number_of_all_at_fault_collisions"),
                            "progress": (m.get("metric_scores") or {}).get("ego_progress_along_expert_route")}
    if "outcome" in r:
        out["recorded_only"]["runner_collision_t_s"] = r["outcome"]["runner_collision_t_s"]
        out["recorded_only"]["event_occurred"] = r["outcome"]["event_occurred"]
    return out


def p1(d):
    rows = {}
    for f in sorted(glob.glob(f"{d}/p1_event/*/*.json")) + sorted(glob.glob(f"{d}/p1_s6/*.json")):
        if f.endswith("summary.json"):
            continue
        r = load(f)
        rows[str(Path(f).relative_to(d))] = p1_one(r)
    # I3: OFF control vs earlier v1.1 results
    ref = ROOT / "out/dev_v1.1"
    i3 = {}
    pairs = [("p1_event/gap8/pcd_gap8_delay0_muoff.json", ref / "pilot_pcd/pcd_gap8_delay0.json"),
             ("p1_event/gap16/pcd_gap16_delay0_muoff.json", ref / "pilot_pcd/pcd_gap16_delay0.json")] + [
        (f"p1_s6/pcd_tok{i}_muoff.json", ref / f"native/pcd_tok{i}.json") for i in (1, 2, 3)]
    for new, old in pairs:
        if (Path(d) / new).exists() and old.exists():
            i3[new] = bit_compare(trace_xyv(load(Path(d) / new)), trace_xyv(load(old)))
    # determinism repeat
    rep = {}
    a, b = Path(d) / "p1_event/gap8/pcd_gap8_delay0_mu0.6.json", Path(d) / "p1_event/gap8_rep1/pcd_gap8_delay0_mu0.6_rep1.json"
    if a.exists() and b.exists():
        rep["gap8_mu0.6 rep0 vs rep1"] = bit_compare(trace_xyv(load(a)), trace_xyv(load(b)))
    return {"runs": rows, "I3_off_vs_earlier": i3, "repeat": rep}


# ------------------------------------------------------------------------------------------------ P2
def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def p2_one(r):
    tr, plans = r["trace"], r.get("plans") or []
    out = {"controller": r["controller"], "steps": len(tr)}
    e1p, e1v, e1h, e1d, e2a, e2c, e2v, n0p = [], [], [], [], [], [], [], []
    for i, pn in enumerate(plans):
        if i < len(tr):
            n0p.append(math.hypot(pn[0]["x"] - tr[i]["x"], pn[0]["y"] - tr[i]["y"]))
        if i + 1 < len(tr) and len(pn) > 1:
            n1, s = pn[1], tr[i + 1]
            e1p.append(math.hypot(s["x"] - n1["x"], s["y"] - n1["y"]))
            e1v.append(s["v"] - n1["v"])
            e1h.append(wrap(s["h"] - n1["h"]))
            e1d.append(s["d"] - n1["d"])
        if i + 10 < len(tr) and len(pn) > 10:
            n10, s = pn[10], tr[i + 10]
            dx, dy = s["x"] - n10["x"], s["y"] - n10["y"]
            c, sn = math.cos(n10["h"]), math.sin(n10["h"])
            e2a.append(dx * c + dy * sn)
            e2c.append(-dx * sn + dy * c)
            e2v.append(s["v"] - n10["v"])

    def st(x, signed=False):
        x = np.array(x)
        if not len(x):
            return None
        r_ = {"mean_abs": round(float(np.abs(x).mean()), 4), "p95_abs": round(float(np.percentile(np.abs(x), 95)), 4),
              "max_abs": round(float(np.abs(x).max()), 4)}
        if signed:
            r_["mean"] = round(float(x.mean()), 4)
        return r_
    out.update({"node0_pos_err": st(n0p), "E1_pos_m": st(e1p), "E1_v": st(e1v, True), "E1_h_rad": st(e1h, True),
                "E1_delta_rad": st(e1d, True), "E2_along_m": st(e2a, True), "E2_cross_m": st(e2c, True), "E2_v": st(e2v, True)})
    # persistent bias / growth: first vs second half of E2 cross
    if len(e2c) > 20:
        h = len(e2c) // 2
        out["E2_cross_mean_first_second_half"] = [round(float(np.mean(e2c[:h])), 3), round(float(np.mean(e2c[h:])), 3)]
        out["E2_v_mean_first_second_half"] = [round(float(np.mean(e2v[:h])), 3), round(float(np.mean(e2v[h:])), 3)]
    # chatter: steering-rate command sign changes vs plan's own first steering rate
    pl = r.get("plant_log") or []
    if pl:
        sr = np.array([p["sr_ideal"] for p in pl])
        sr = sr[np.abs(sr) > 1e-4]
        out["cmd_sr_sign_changes"] = int((np.diff(np.sign(sr)) != 0).sum())
        a = np.array([p["a_ideal"] for p in pl])
        out["cmd_a_range"] = [round(float(a.min()), 2), round(float(a.max()), 2)]
    if plans:
        psr = np.array([(pn[1]["d"] - pn[0]["d"]) / 0.1 for pn in plans if len(pn) > 1])
        psr = psr[np.abs(psr) > 1e-4]
        out["plan_sr_sign_changes"] = int((np.diff(np.sign(psr)) != 0).sum())
    fc = r.get("fc_replay_log") or []
    if fc:
        out["C3_node0_dt_us"] = sorted({x["node0_dt_us"] for x in fc})
        n1 = [x["node1_dt_us"] for x in fc]
        out["C3_node1_dt_us_range"] = [min(n1), max(n1)]
        out["C4_steps_node0_neq_measured"] = sum(1 for x in fc if x["pos0_err_m"] > 1e-6 or abs(x["v0_err"]) > 1e-6)
        out["C4_steps_a_plan0_neq_a_meas"] = sum(1 for x in fc if abs(x["a_plan0"] - x["a_meas"]) > 1e-9)
    ms = r.get("mpcc_solver") or []
    out["solver"] = {"statuses": dict(Counter(x["status"] for x in ms)), "fail_steps": sum(not x["success"] for x in ms),
                     "max_solve_s": round(max((x["solve_ms"] for x in ms), default=0) / 1e3, 1),
                     "max_iter_hit": sum(x["iter"] >= 1000 for x in ms), "emergency_steps": sum(x["emergency"] for x in ms)}
    m = r.get("nuplan_metrics") or {}
    stt = (m.get("statistics") or {}).get("no_ego_at_fault_collisions", {})
    out["recorded_only"] = {"nuplan_score": None if "scenario_score" not in m else round(m["scenario_score"], 3),
                            "n_at_fault": stt.get("number_of_all_at_fault_collisions"),
                            "progress": (m.get("metric_scores") or {}).get("ego_progress_along_expert_route"),
                            "comfortable": (m.get("metric_scores") or {}).get("ego_is_comfortable")}
    out["wall_ms"] = {k: (round(v) if isinstance(v, float) else v) for k, v in r["planner_wall_ms"].items()
                      if k in ("mean_after_first", "p95", "max")}
    return out


def p2(d):
    rows, rep = {}, {}
    for f in sorted(glob.glob(f"{d}/p2/*.json")):
        rows[Path(f).name] = p2_one(load(f))
    for ctl in ("official", "two_stage", "fc_replay"):
        for i in (1, 2, 3):
            a, b = Path(d) / f"p2/p2p_{ctl}_tok{i}_rep0.json", Path(d) / f"p2/p2p_{ctl}_tok{i}_rep1.json"
            if a.exists() and b.exists():
                ra, rb = load(a), load(b)
                c = bit_compare(trace_xyv(ra), trace_xyv(rb))
                ia = [x["iter"] for x in ra["mpcc_solver"]]
                ib = [x["iter"] for x in rb["mpcc_solver"]]
                c["solver_iters_identical"] = ia == ib
                rep[f"{ctl}_tok{i}"] = c
    return {"runs": rows, "C6_rep0_vs_rep1": rep}


# ------------------------------------------------------------------------------------------------ A9
def a9(d):
    out = {}
    for i in (1, 3):
        a, b = Path(d) / f"p2/p2p_official_tok{i}_rep0.json", Path(d) / f"a9/p2p_official_iter_only_1thread_tok{i}.json"
        if a.exists() and b.exists():
            ra, rb = load(a), load(b)
            c = bit_compare(trace_xyv(ra), trace_xyv(rb))
            c["solver_iters_identical"] = [x["iter"] for x in ra["mpcc_solver"]] == [x["iter"] for x in rb["mpcc_solver"]]
            out[f"tok{i} iter_only 4 threads vs 1 thread"] = c
    old = ROOT / "out/dev_v1.1/noop_real"
    if (old / "p2p_native_a.json").exists():
        ra, rb = load(old / "p2p_native_a.json"), load(old / "p2p_native_b.json")
        c = bit_compare(trace_xyv(ra), trace_xyv(rb))
        c["solver_iters_identical"] = [x["iter"] for x in ra["mpcc_solver"]] == [x["iter"] for x in rb["mpcc_solver"]]
        c["wall_time_hits"] = [j for j, x in enumerate(ra["mpcc_solver"]) if x["status"] == "Maximum_WallTime_Exceeded"]
        out["tok1 official policy native a vs b (earlier, 150 steps)"] = c
    iters = {}
    for f in sorted(glob.glob(f"{d}/p2/p2p_official_tok*_rep0.json")) + sorted(glob.glob(f"{d}/a9/*.json")):
        ms = load(f)["mpcc_solver"]
        slow = sorted(ms, key=lambda x: -x["solve_ms"])[:3]
        iters[Path(f).name] = {"statuses": dict(Counter(x["status"] for x in ms)),
                               "slowest": [(ms.index(x), x["iter"], round(x["solve_ms"] / 1e3, 1), x["status"]) for x in slow]}
    out["solver_detail"] = iters
    return out


def main():
    d = sys.argv[1]
    res = {"p1": p1(d), "p2": p2(d), "a9": a9(d)}
    Path(d, "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
