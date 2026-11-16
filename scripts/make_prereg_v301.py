"""Generate protocol/prereg_v3.0.1.json from the frozen v3 registration + the v3.0.1 geometry correction.

    .venv/bin/python scripts/make_prereg_v301.py . DRAFT        (FROZEN only at the freeze commit)
"""
import hashlib
import json
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
status = sys.argv[2] if len(sys.argv) > 2 else "DRAFT"
sha = lambda p: hashlib.sha256((R / p).read_bytes()).hexdigest()  # noqa: E731
reg = json.loads((R / "protocol/prereg_v3.json").read_text())
UNITS = ("S2L1", "S2L2", "S3L1", "S3L2")
GEO_D, GEO_F = "protocol/v301/geometry_discovery.json", "protocol/v301/geometry_final_reserve.json"

reg["version"] = "v3.0.1"
reg["status"] = status
reg["_status_note"] = ("DRAFT until approval; FROZEN = approval record with this file's sha256 + tag "
                       "prereg/nuplan-mpc-vs-mlsf/v3.0.1")
reg["approval_file"] = "protocol/approvals/nuplan-mpc-vs-mlsf-v3.0.1.json"
reg["commit_tag"] = "prereg/nuplan-mpc-vs-mlsf/v3.0.1"
reg["supersedes"] = ("v3 (kept unchanged): its qualification and vuln_search runs are reused (reuse.v3_results); "
                     "only the S2/S3 units hit by the adjacent-lane bug are rerun or excluded")
reg["change_record"] = "protocol/v301/CHANGE_v3.0.1.md"
new_files = ["scripts/event_geometry_v301.py", "scripts/replay_events_v301.py", "scripts/analyze_v301.py",
             "scripts/build_rerun_manifests_v301.py", "scripts/make_prereg_v301.py", "protocol/v301/CHANGE_v3.0.1.md",
             GEO_D, GEO_F, "protocol/v301/INCIDENT_v3_event_geometry.md", "protocol/v301/replay_check_v3_runs.json",
             "tests/test_event_geometry_v301.py", "tests/test_analyze_v301_merge.py",
             "tests/test_events_v3.py"] + [f"protocol/v301/manifests/rerun_{u}.json" for u in UNITS]
reg["frozen_paths"] = sorted(set(reg["frozen_paths"]) | {p for p in new_files if (R / p).exists()})

c = reg["conditions"]
c["event_geometry"] = "v301"
c["event_geometry_doc"] = ("envctl/events_v3.py adj_policy 'v301': S2/S3 vehicles use the adjacent-lane offset only "
                           "inside its valid interval (contiguous around the ego front at t = 0, offset on the event side, "
                           "side*d in [2.0, 5.5] m); outside it they keep the boundary offset. Bit-identical to v3 inside.")

v3_cells = reg["stages"]["vuln_search"]["cells"]
grid = reg["stages"]["vuln_search"]["grid"]
base_st = reg["stages"]["vuln_search"]
stages = {}
for u in UNITS:
    ds = f"rerun_{u}"
    reg["datasets"][ds] = {"manifest": f"protocol/v301/manifests/{ds}.json",
                           "manifest_sha256": sha(f"protocol/v301/manifests/{ds}.json")}
    stages[f"vuln_rerun_{u}"] = {
        "dataset": ds, "planners": base_st["planners"], "grid": grid,
        "cells": [x for x in v3_cells if x["event"] == u[:2] and x["level"] == u[2:]],
        "seeds": base_st["seeds"], "reps": base_st["reps"],
        "max_reruns_on_runner_error": base_st["max_reruns_on_runner_error"],
        "required": [p if p != "datasets.vuln_search" else f"datasets.{ds}" for p in base_st["required"]]}
reg["stages"] = stages

ru = reg["reuse"]
shared = ["qualification", "vuln_search", "candidate_select"] + [f"rerun_{u}" for u in UNITS]
pairs = {frozenset(p) for p in ru["allowed_log_overlap"]}
pairs |= {frozenset((a, b)) for i, a in enumerate(shared) for b in shared[i + 1:]}
ru["allowed_log_overlap"] = sorted(sorted(p) for p in pairs)
ru["v3_results"] = {
    "registration": "protocol/prereg_v3.json", "registration_sha256": sha("protocol/prereg_v3.json"),
    "usage_log": "protocol/usage/nuplan-mpc-vs-mlsf-v3.jsonl", "stages": ["qualification", "vuln_search"],
    "geometry": GEO_D, "geometry_sha256": sha(GEO_D),
    "rule": ("unit = log x event x level. S1/S4/S5 and S2/S3 'unchanged': v3 episode. S2/S3 'rerun': the v3.0.1 "
             "vuln_rerun_<unit> episode replaces the v3 one (both planners, every environment). S2/S3 'exclude': the "
             "log is removed from every cell of that event and level for both planners (not missing, not imputed). "
             "Classes are planner-free (scripts/event_geometry_v301.py) and were computed once, before any v3.0.1 run.")}

v = reg["verdict"]
v["vuln_merge_v301"] = ru["v3_results"]["rule"] + (
    " Selection rule, thresholds (net >= 3, MPC failure logs >= 3), ranking and interpretability rule unchanged "
    "(scripts/analyze_v3.py discovery()); excluded units make some S2/S3 cells smaller (n_logs reported).")
v["analysis_script_v301"] = "scripts/analyze_v301.py"
reg["final_eval_procedure"]["geometry_v301"] = (
    "FINAL runs use adj_policy v301. S2/S3 units classified 'exclude' in " + GEO_F + " are removed from the FINAL cells "
    "of that event and level for both planners (fixed now, planner-free; the FINAL manifest and n_sel follow in v3.1).")
reg["final_eval_procedure"]["geometry_v301_sha256"] = sha(GEO_F) if (R / GEO_F).exists() else "TBD"

out = R / "protocol/prereg_v3.0.1.json"
out.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
print(out, status, "stages", list(stages), {u: len(json.loads((R / f'protocol/v301/manifests/rerun_{u}.json').read_text())['entries']) for u in UNITS})
