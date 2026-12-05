"""Build protocol/prereg_v4.json from the frozen v3.1 registration (planner-free; no runs).

    .venv/bin/python scripts/make_prereg_v4.py            # writes protocol/prereg_v4.json and protocol/v4/final_candidate_v4.json

v4 (user decisions 2026-12-05, protocol/v4/CHANGE_v4.md): final stage = FINAL bundle A (final_A_v31, logs 1-20) x
{40 reactive vuln_search cells, S6 reactive, S6 nonreactive (report only)} x {kmpc, pcd}; candidate = KMPC Ver4 lane keep
(kmpc_ver4/, cfg below); comparison = PC-Diffuser only; verdict = scripts/final_gate_v4.py.
"""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KMPC_CFG = {"comfort_mode": "constraint", "lane_change": False}
KMPC_FILES = ["kmpc_ver4/planner.py", "kmpc_ver4/ocp.py", "kmpc_ver4/world.py"]
NEW_FROZEN = KMPC_FILES + ["kmpc_ver4/README.md", "protocol/v4/CHANGE_v4.md", "scripts/final_gate_v4.py",
                           "scripts/make_prereg_v4.py", "tests/test_final_gate_v4.py",
                           "protocol/v4/final_candidate_v4.json"]
S6 = {"event": "none", "level": None, "obs_delay_steps": 0, "actuation": "native", "threads": "4", "mu": 0.9,
      "controller": "common"}


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def main():
    v31 = json.loads((ROOT / "protocol/prereg_v3.json").read_text())
    reg = copy.deepcopy(json.loads((ROOT / "protocol/prereg_v3.1.json").read_text()))
    vuln_cells = [c for c in v31["stages"]["vuln_search"]["cells"] if c["traffic"] == "reactive"]
    assert len(vuln_cells) == 40
    cells = vuln_cells + [dict(S6, traffic="reactive"), dict(S6, traffic="nonreactive")]

    reg["version"] = "v4"
    reg["status"] = "DRAFT"
    reg["approval_file"] = "protocol/approvals/nuplan-mpc-vs-mlsf-v4.json"
    reg["commit_tag"] = "prereg/nuplan-mpc-vs-mlsf/v4"
    reg["frozen_paths"] = sorted(set(reg["frozen_paths"]) | set(NEW_FROZEN))
    reg["implementation"] = {
        "paths": KMPC_FILES,
        "final_candidate_file": "protocol/v4/final_candidate_v4.json",
        "_note": "KMPC Ver4 as delivered by the team on 2026-12-02 (final_v2/KMPC_Ver4_전달_20261202/kwon_work/kmpc), "
                 "unchanged; sha256 in the final-candidate record"}
    reg["baselines"]["kmpc"] = {
        "role": "candidate (v4)",
        "stack": "KMPC Ver4: CasADi/IPOPT MPC with keep/left/right lane candidates (team code), lane change off",
        "code": "kmpc_ver4/ (planner.py, ocp.py, world.py)",
        "cfg": KMPC_CFG,
        "execution_path": "same as the MPC path of scripts/formal_run_v3.py: envctl/log_view.py scenario view, "
                          "first-control replay through the common plant (envctl/fc_replay.py), solver-status log",
        "safety_filter": "none",
        "dev_reproduction": "2 dev episodes (e3d55c55 S2L2 mu0.9, 5b12e07e S1L1 mu0.275) through the v4 runner "
                            "equal the 12-02 dev runs step by step (v, a, ua, sr), outcome and nuPlan metrics",
        "choice_basis": "chosen by the user on 2026-12-05 from dev results only (752 dev pairs); no FINAL result exists"}
    reg["baselines"]["mpc"]["_v4"] = "not run in v4 (user decision 2026-12-05: comparison with PC-Diffuser only)"
    reg["stages"] = {"final": {
        "dataset": "final",
        "planners": ["kmpc", "pcd"],
        "cells": cells,
        "grid": {"event": ["none", "S1", "S2", "S3", "S4", "S5"], "level": [None, "L1", "L2"], "mu": [0.9, 0.275],
                 "obs_delay_steps": [0, 3], "actuation": ["native", "dead1_tau0.3"],
                 "traffic": ["reactive", "nonreactive"], "controller": ["common"], "threads": ["4"]},
        "seeds": [0],
        "reps": 1,
        "max_reruns_on_runner_error": 1,
        "excluded_units": "each manifest entry's excluded_units (S2/S3, planner-free geometry rule v3.0.1) are not run "
                          "and not counted, for both planners (scripts/run_stage_v3.py jobs_for)",
        "required": ["baselines.kmpc.cfg", "baselines.ml_sf", "common_env", "conditions", "data", "datasets.final",
                     "metrics", "verdict_v4", "implementation.final_candidate_file"]}}
    reg["verdict_v4"] = {
        "script": "scripts/final_gate_v4.py (rules tested in tests/test_final_gate_v4.py)",
        "comparison": "KMPC lane keep Ver4 vs PC-Diffuser (ML+SF) only; the original MPC baseline is not part of v4",
        "episodes": "final stage: final_A_v31 logs 1-20 x cells, minus excluded_units",
        "rows_judged": ["S1-S5 pooled over the 40 reactive event cells", "S1", "S2", "S3", "S4", "S5",
                        "S6 reactive"],
        "row_rule": {"at_fault_collision": "count KMPC < count PC-Diffuser, or both 0",
                     "progress": "mean KMPC >= mean PC-Diffuser (no tolerance)",
                     "comfort": "count KMPC <= count PC-Diffuser",
                     "drivable_area": "count KMPC <= count PC-Diffuser",
                     "abnormal_stop": "count KMPC <= count PC-Diffuser"},
        "counts": "on the pairs present for both planners in the row (same episodes, so counts = rates)",
        "kmpc_run_failures": "0 planner-side failures (planner_exception / planner_timeout / invalid_output) over every "
                             "judged episode",
        "planner_failure_values": "violation on every binary metric, progress 0 (G1.4)",
        "runner_error": "infrastructure; rerun allowed once (max_reruns_on_runner_error); then missing",
        "missing": "a row with > 5 % of its registered pairs missing is inconclusive",
        "verdict": "FAIL if any judged item fails; else INCONCLUSIVE if any row is inconclusive; else PASS",
        "report_only": "exact two-sided sign tests, per environment, per cell, S6 nonreactive, nuPlan score, "
                       "latency; v3.1 statistical rules (Tango, bootstrap, bundle B, n_sel) are not used in v4",
        "decisions": "user 2026-12-05: (1) both-zero collision rows pass, (2) judge pooled + each event + S6, "
                     "(3) direct count comparison, (4) FINAL 20 logs x 40 cells + S6",
        "wording": "results hold for the 20 FINAL logs and the registered cells only; no claim of improvement over "
                   "the original MPC"}
    reg["final_eval_procedure"]["_v4"] = ("superseded for v4 by stages.final and verdict_v4: bundle A layout only; "
                                          "bundle B, selected cells and n_sel are not used")
    reg["supersedes"] = ("v3.1 (kept): data, environment, metrics and FINAL manifests unchanged; v4 replaces the "
                         "candidate/final procedure with KMPC lane keep Ver4 vs PC-Diffuser on bundle A")
    reg["change_record"] = "protocol/v4/CHANGE_v4.md"
    (ROOT / "protocol/prereg_v4.json").write_text(json.dumps(reg, ensure_ascii=False, indent=1) + "\n")

    fc = {"registration": "protocol/prereg_v4.json", "candidate": "kmpc", "cfg": KMPC_CFG,
          "paths_sha256": {p: sha(p) for p in KMPC_FILES},
          "source": "final_v2/KMPC_Ver4_전달_20261202/kwon_work/kmpc (team delivery 2026-12-02), copied unchanged",
          "approved_by": None, "date": None}
    (ROOT / "protocol/v4").mkdir(exist_ok=True)
    (ROOT / "protocol/v4/final_candidate_v4.json").write_text(json.dumps(fc, ensure_ascii=False, indent=1) + "\n")
    print("cells", len(cells), "frozen", len(reg["frozen_paths"]))


if __name__ == "__main__":
    main()
