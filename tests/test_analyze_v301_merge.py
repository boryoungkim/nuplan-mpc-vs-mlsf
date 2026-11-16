"""Synthetic checks of the v3.0.1 episode merge (scripts/analyze_v301.py): exclude removes the log from the cell (no
imputation), rerun replaces the v3 episode, unchanged keeps it; selection itself is the v3 code."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_v3 as av  # noqa: E402
import analyze_v301 as a301  # noqa: E402
from protocol.check import condition_key  # noqa: E402

LOGS = [f"L{i}" for i in range(8)]
C_S2 = {"event": "S2", "level": "L1", "traffic": "reactive", "controller": "common", "threads": "4", "mu": 0.9,
        "obs_delay_steps": 0, "actuation": "native"}
C_S1 = dict(C_S2, event="S1")


def run_file(tmp, name, status="ok", at_fault=False):
    f = tmp / name
    f.write_text(json.dumps({"outcome": {"status": status, "at_fault": at_fault, "crash_at_first_step": False},
                             "planner_wall_ms": {"p50": 1.0}}))
    return str(f)


def setup(tmp, monkeypatch, classes, v3_fail_mpc, rerun):
    """classes: {log: S2L1 class}; v3_fail_mpc: logs where the v3 MPC episode failed in both cells;
    rerun: {log: (mpc_status, mpc_at_fault)} usage of the v3.0.1 rerun stage (absent -> not run)."""
    eps = {}
    for log in LOGS:
        for ci in (0, 1):
            for p in (av.MPC, av.MLSF):
                u = {"status": "ok", "run_file": run_file(tmp, f"v3_{p}_{log}_{ci}.json",
                                                          at_fault=(p == av.MPC and log in v3_fail_mpc))}
                eps[(p, log, ci, 0, 0)] = av.episode(u, log, ci, p)
    man = {"entries": [{"log": l, "token": "t"} for l in LOGS]}
    st = {"cells": [C_S2, C_S1], "planners": [av.MPC, av.MLSF], "seeds": [0], "reps": 1}
    monkeypatch.setattr(av, "load", lambda reg, stage: (eps, man, st))
    last = {}
    for log, (status, af) in rerun.items():
        for p in (av.MPC, av.MLSF):
            last[(p, f"{log}:t", condition_key(C_S2), 0, 0)] = {
                "status": status if p == av.MPC else "ok",
                "run_file": run_file(tmp, f"r_{p}_{log}.json", status if p == av.MPC else "ok", af and p == av.MPC)}
    monkeypatch.setattr(av, "last_usage", lambda reg, stage: last if stage == "vuln_rerun_S2L1" else {})
    g = tmp / "geometry.json"
    g.write_text(json.dumps({"entries": [{"log": l, **{k: {"class": classes.get(l, "unchanged") if k == "S2L1" else "unchanged"}
                                                      for k in ("S2L1", "S2L2", "S3L1", "S3L2")}} for l in LOGS]}))
    reg301 = {"reuse": {"v3_results": {"geometry": str(g)}}, "stages": {"vuln_rerun_S2L1": {}}}
    reg3 = {"verdict": {"selection_cells": [0, 1]}}
    loaded, cell_logs, _ = a301.merged(reg301, reg3)
    qual = {"a": {"qualified": True}, "b": {"qualified": True}}
    rows, v = av.discovery(reg3, qual, loaded=loaded, cell_logs=cell_logs)
    return rows, v, loaded


def test_exclude_removes_log_from_the_cell_without_imputation(tmp_path, monkeypatch):
    rows, v, _ = setup(tmp_path, monkeypatch, {"L0": "exclude", "L1": "exclude"}, {"L0", "L1", "L2"}, {})
    assert rows[0]["n_logs"] == 6 and rows[1]["n_logs"] == 8                 # S2 cell loses L0, L1; S1 keeps all
    assert rows[0]["collision"]["mpc_only"] == ["L2"] and rows[0]["collision"]["net"] == 1
    assert rows[1]["collision"]["net"] == 3                                  # S1 cell unaffected by the S2 classes


def test_rerun_replaces_v3_episode_and_unchanged_is_kept(tmp_path, monkeypatch):
    rows, v, loaded = setup(tmp_path, monkeypatch, {"L0": "rerun", "L1": "rerun"}, {"L0", "L1", "L2", "L3"},
                            {"L0": ("ok", False), "L1": ("ok", True)})
    eps = loaded[0]
    assert eps[(av.MPC, "L0", 0, 0, 0)]["source"] == "v3.0.1 rerun" and eps[(av.MPC, "L2", 0, 0, 0)]["source"] == "v3"
    assert rows[0]["collision"]["mpc_only"] == ["L1", "L2", "L3"]           # L0 rerun ok, L1 rerun still fails
    assert v["selected"][0]["cell"] in (0, 1)


def test_rerun_not_run_is_missing_with_the_v3_imputation(tmp_path, monkeypatch):
    rows, v, loaded = setup(tmp_path, monkeypatch, {"L0": "rerun"}, set(), {})
    eps = loaded[0]
    assert eps[(av.MPC, "L0", 0, 0, 0)]["missing"] and eps[(av.MLSF, "L0", 0, 0, 0)]["missing"]
    assert rows[0]["collision"]["mlsf_only"] == ["L0"]                       # missing ML+SF counts as its failure
