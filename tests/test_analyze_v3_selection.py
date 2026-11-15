"""Synthetic checks of the v3 discovery selection (scripts/analyze_v3.py discovery()), real selection code with the
episode loader replaced by synthetic episodes."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_v3 as av  # noqa: E402

LOGS = [f"L{i}" for i in range(20)]
CELLS = [{"event": "S1", "level": "L1"}, {"event": "S4", "level": "L1"}, {"event": "S2", "level": "L2"}]


def mk(planner, log, cell, status="ok", at_fault=False, passed=None, crash=False):
    pf = status in av.PLANNER_FAIL
    missing = status not in ("ok",) + av.PLANNER_FAIL
    return {"log": log, "cell": cell, "planner": planner, "status": status, "at_fault": at_fault, "crash_first": crash,
            "pass": passed, "missing": missing, "fail": None if missing else (pf or at_fault),
            "drivable_ok": 1.0, "progress": 0.8, "progress_eff": 0.8, "wall_p50_ms": 1.0, "drivable_viol": False}


def run(eps_list, qualified=True):
    eps = {(e["planner"], e["log"], e["cell"], 0, 0): e for e in eps_list}
    man = {"entries": [{"log": l, "token": "t"} for l in LOGS]}
    st = {"cells": CELLS, "planners": [av.MPC, av.MLSF], "seeds": [0], "reps": 1}
    av.load = lambda reg, stage: (eps, man, st)
    reg = {"verdict": {"selection_cells": [0, 1, 2]}}
    qual = {"a": {"qualified": qualified}, "b": {"qualified": qualified}}
    return av.discovery(reg, qual)


def base():
    out = []
    for log in LOGS:
        out += [mk(av.MPC, log, 0), mk(av.MLSF, log, 0)]
        out += [mk(av.MPC, log, 1, passed="complete"), mk(av.MLSF, log, 1, passed="complete")]
        out += [mk(av.MPC, log, 2), mk(av.MLSF, log, 2)]
    return out


def setv(eps, planner, log, cell, **kw):
    for i, e in enumerate(eps):
        if e["planner"] == planner and e["log"] == log and e["cell"] == cell:
            eps[i] = mk(planner, log, cell, **{**{"status": e["status"], "at_fault": e["at_fault"], "passed": e["pass"],
                                                   "crash": e["crash_first"]}, **kw})


def test_collision_track_selects_net_3_and_ranks():
    eps = base()
    for log in LOGS[:4]:                     # cell 0: MPC-only failures in 4 logs -> net 4
        setv(eps, av.MPC, log, 0, at_fault=True)
    for log in LOGS[:3]:                     # cell 2: MPC-only failures in 3 logs -> net 3
        setv(eps, av.MPC, log, 2, at_fault=True)
    rows, v = run(eps)
    assert v["status"] == "selected"
    assert [(s["cell"], s["track"], s["net"]) for s in v["selected"]] == [(0, "collision", 4), (2, "collision", 3)]


def test_first_step_crash_is_not_evidence_and_cell_not_interpretable():
    eps = base()
    for log in LOGS[:4]:                     # MPC "fails" only by crashing at the first step in 4 logs
        setv(eps, av.MPC, log, 0, status="planner_exception", crash=True)
    rows, v = run(eps)
    r0 = rows[0]
    assert r0["collision"]["mpc_fail_logs"] == 0          # selection value: no failure
    assert len(r0["raw"]["first_step_crash_logs"][av.MPC]) == 4 and len(r0["raw"]["fail_logs"][av.MPC]) == 4
    assert r0["interpretable"] is False and v["status"].startswith("no vulnerable")


def test_missing_ml_sf_counts_as_failure_for_selection():
    eps = base()
    for log in LOGS[:3]:
        setv(eps, av.MPC, log, 0, at_fault=True)
    setv(eps, av.MLSF, LOGS[0], 0, status="runner_error")  # ML+SF missing in one of them -> treated as failure
    rows, v = run(eps)
    assert rows[0]["collision"]["net"] == 2 and v["status"].startswith("no vulnerable")


def test_progress_track_ignores_pairs_with_collision():
    eps = base()
    for log in LOGS[:4]:                     # MPC stuck, ML+SF complete in 4 logs -> net 4
        setv(eps, av.MPC, log, 1, passed="stuck")
    for log in LOGS[4:7]:                    # MPC stuck, ML+SF collided: excluded from the progress comparison
        setv(eps, av.MPC, log, 1, passed="stuck")
        setv(eps, av.MLSF, log, 1, passed="collision", at_fault=True)
    rows, v = run(eps)
    pr = rows[1]["progress"]
    assert pr["net"] == 4 and pr["mpc_stuck_logs"] == 7
    assert v["selected"][0]["track"] == "progress" and v["selected"][0]["net"] == 4


def test_not_interpreted_when_baseline_not_qualified():
    eps = base()
    for log in LOGS[:5]:
        setv(eps, av.MPC, log, 0, at_fault=True)
    rows, v = run(eps, qualified=False)
    assert v["selected"] == [] and v["status"].startswith("inconclusive") and v["would_select"]
