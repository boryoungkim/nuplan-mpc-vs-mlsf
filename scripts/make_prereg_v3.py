"""Generate protocol/prereg_v3.json (DRAFT) from v2.1 + v3 decisions. Run inside the repo root."""
import hashlib, json, sys
from pathlib import Path
R = Path(sys.argv[1])
sys.path[:0] = [str(R), str(R / "scripts")]
reg = json.loads((R / "protocol/prereg_v2.1.json").read_text())
from formal_run_v3 import EVENT_LEVELS
sha = lambda p: hashlib.sha256((R / p).read_bytes()).hexdigest() if (R / p).exists() else None
reg["version"] = "v3"
reg["status"] = "DRAFT"
reg["supersedes"] = "v2.1 (kept unchanged). v1-v2.1 used mini logs, 44/64 of which are PC-Diffuser training logs"
reg["change_record"] = "protocol/v3/CHANGE_v3.md"
reg["_status_note"] = "DRAFT until approval; FROZEN = approval record with this file's sha256 + tag prereg/nuplan-mpc-vs-mlsf/v3"
reg["approval_file"] = "protocol/approvals/nuplan-mpc-vs-mlsf-v3.json"
reg["commit_tag"] = "prereg/nuplan-mpc-vs-mlsf/v3"
envctl = sorted(str(p.relative_to(R)) for p in (R / "envctl").glob("*.py"))
reg["frozen_paths"] = sorted(set(envctl) | {
    "scripts/formal_run_v3.py", "scripts/run_stage_v3.py", "scripts/analyze_v3.py", "scripts/build_manifests_v3.py",
    "scripts/event_stats.py", "scripts/formal_run.py", "scripts/native_run.py", "scripts/run_pilot.py",
    "scripts/select_scenarios.py", "scripts/pcd_forward_smoke.py", "tests/synth.py", "protocol/__init__.py",
    "protocol/check.py", "used_scenarios.json", "selection_rule_v0.json",
    "protocol/v3/eligibility_v3.json", "protocol/v3/CHANGE_v3.md", "protocol/v3/EVENT_PARAMS.md",
    "protocol/v3/event_stats_mini.json", "protocol/v3/manifests/discovery_v3.json",
    "protocol/v3/manifests/final_reserve_v3.json", "protocol/v3/manifests/build_report_v3.json",
    "protocol/V3_DESIGN_DRAFT.md"})
for k in ("_frozen_paths_note",):
    reg.pop(k, None)
ce = reg["common_env"]
ce["traffic_mode"] = ("reactive: nuPlan IDM agents (envctl/idm_events.py EventAwareIDMAgents, nuPlan default reactive "
                      "parameters) that also react to the scripted event vehicles, in every vuln_search cell; nonreactive "
                      "(log replay) only in the reference-environment cells (nuPlan-standard comparison) and in qualification")
ce["obs_delay_steps_levels"] = [0, 3]
ce["accel_tau_s_levels"] = ["native 0.2", 0.3]
ce["actuation_dead_time_steps_levels"] = [0, 1]
ce["scripted_vehicle_road"] = "scripted event vehicles' accelerations are capped at mu*g of the cell (common road surface)"
c = reg["conditions"]
c["mu_levels"] = [0.9, 0.275]
c["reference_condition"] = "S6 (no event), mu 0.9, no added delay, native actuation, common controller, reactive traffic"
c["events"] = {"S6_none": {"grid": "no event"}}
c["events_v3"] = EVENT_LEVELS
c["events_v3_doc"] = "envctl/events_v3.py (semantics), protocol/v3/EVENT_PARAMS.md (sources: mini statistics, Euro NCAP)"
c["vuln_search_grid"] = ("S1-S5 x level {L1, L2} x environment {ref mu 0.9, mu 0.275, obs delay 0.3 s, actuation dead1_tau0.3} "
                         "with reactive traffic (40 cells, selection cells), plus S1-S5 x {L1, L2} x ref with nonreactive "
                         "traffic (10 cells, reported only)")
c.pop("_vuln_search_grid_note", None)
d = reg["data"]
d["version"] = "nuplan-v1.1"
d["split"] = "val (0 overlap with the PC-Diffuser training list = nuPlan train split)"
d["eligibility_rule"] = "protocol/v3/eligibility_v3.json"
d["n_units"] = {"qualification": 20, "vuln_search": 20, "candidate_select": 20,
                "final": "FINAL reserve; n fixed in v3.1 from the selected conditions (G6.4 >= 5 MPC failure logs, >= 60 pairs)"}
d["manifest_construction"] = "scripts/build_manifests_v3.py (planner-free), report protocol/v3/manifests/build_report_v3.json"
dv, fr = "protocol/v3/manifests/discovery_v3.json", "protocol/v3/manifests/final_reserve_v3.json"
reg["datasets"] = {k: {"manifest": dv, "manifest_sha256": sha(dv)} for k in ("qualification", "vuln_search", "candidate_select")}
reg["datasets"]["final"] = {"manifest": fr, "manifest_sha256": sha(fr)}
q = reg["qualification"]
q["implementation"] = "scripts/analyze_v3.py qualification() (v2 rule on val; progress until the first at-fault collision)"
q["common_env_driving"]["reactive_reference"] = "S6 common reactive cell: reported, not a criterion"
m = reg["metrics"]
m["progress"]["definition"] = ("nuPlan ego_progress_along_expert_route computed on the history truncated at the first at-fault "
                               "collision (D-g; envctl/nuplan_metrics_v3.py); the untruncated nuPlan value is reported")
m["pass_outcome"] = {"definition": ("S3-S5: collision (any at-fault collision) / stuck (no collision, the ego never gets 5 m "
                                    "ahead of the target vehicle) / complete (no collision, passes the target by 5 m); "
                                    "envctl/events_v3.py pass_outcome"), "unit": "episode (3 classes)"}
m["crash_at_first_step"] = "planner_exception before any step completed: failure of that planner; not selection evidence (P-4)"
v = reg["verdict"]
v.pop("fallback_condition", None)
v["selection_cells"] = list(range(40))
v["vuln_selection_rule"] = (
    "Over selection_cells, two tracks. Collision: worst-case imputation (missing or first-step crash: MPC = no failure, "
    "ML+SF = failure), net = #logs(MPC fails, ML+SF not) - #logs(ML+SF fails, MPC not) >= 3 and MPC failure logs >= 3. "
    "Progress (S3-S5 cells): pairs with one 'complete' and one 'stuck' (pairs with a collision, planner failure or missing "
    "excluded), net = #(MPC stuck, ML+SF complete) - #(ML+SF stuck, MPC complete) >= 3 and MPC stuck logs >= 3. Rank all "
    "candidates by net, then collision before progress, then cell order; at most 3; none -> no vulnerable condition, no "
    "improvement stage. Interpreted only if both baselines qualify. No fallback (P-5). scripts/analyze_v3.py")
v["progress_track_success"] = ("selected progress cell: MPC+ stuck logs fewer than original MPC (one-sided exact sign test "
                               "p <= 0.05) and the collision criteria hold in that cell")
v["non_worsening"]["stuck"] = ("G7.5' (P-2 b): in every S3-S5 cell, one-sided 95 % upper bound of (MPC+ stuck rate - "
                               "original MPC stuck rate) <= +0.05; ML+SF report only")
v["non_worsening"]["progress"] = "G7.1 with progress until the first at-fault collision (D-g): lower bound >= -0.05"
fe = reg["final_eval_procedure"]
fe["episodes"] = ("MPC+, original MPC (common controller) and ML+SF on every FINAL log x all 50 vuln_search cells and the "
                  "S6 reference cells (reactive and nonreactive), seed 0, rep 1; primary verdict on the selected cells, "
                  "non-worsening / no-harm on all cells; results reported per event, level and environment")
fe["conditions"] = None
fe["manifest"] = None
fe["n_units"] = None
S = reg["stages"]
q0 = {"event": "none", "level": None, "obs_delay_steps": 0, "actuation": "native", "threads": "4"}
S["qualification"] = {
    "dataset": "qualification", "planners": ["p2p_mpcc", "pcd"],
    "grid": {"event": ["none"], "level": [None], "mu": [None, 0.9], "obs_delay_steps": [0], "actuation": ["native"],
             "traffic": ["nonreactive", "reactive"], "controller": ["native", "common"], "threads": ["4"]},
    "cells": [dict(q0, mu=None, traffic="nonreactive", controller="native"),
              dict(q0, mu=0.9, traffic="nonreactive", controller="common"),
              dict(q0, mu=0.9, traffic="reactive", controller="common")],
    "seeds": [0], "reps": 1, "max_reruns_on_runner_error": 1, "required": S["qualification"]["required"]}
envs = [dict(mu=0.9, obs_delay_steps=0, actuation="native"), dict(mu=0.275, obs_delay_steps=0, actuation="native"),
        dict(mu=0.9, obs_delay_steps=3, actuation="native"), dict(mu=0.9, obs_delay_steps=0, actuation="dead1_tau0.3")]
cells = []
for ev in ["S1", "S2", "S3", "S4", "S5"]:
    for lv in ["L1", "L2"]:
        for e in envs:
            cells.append(dict(event=ev, level=lv, traffic="reactive", controller="common", threads="4", **e))
for ev in ["S1", "S2", "S3", "S4", "S5"]:
    for lv in ["L1", "L2"]:
        cells.append(dict(event=ev, level=lv, traffic="nonreactive", controller="common", threads="4", **envs[0]))
S["vuln_search"] = {
    "dataset": "vuln_search", "planners": ["p2p_mpcc", "pcd"],
    "grid": {"event": ["S1", "S2", "S3", "S4", "S5"], "level": ["L1", "L2"], "mu": [0.9, 0.275], "obs_delay_steps": [0, 3],
             "actuation": ["native", "dead1_tau0.3"], "traffic": ["reactive", "nonreactive"], "controller": ["common"],
             "threads": ["4"]},
    "cells": cells, "seeds": [0], "reps": 1, "max_reruns_on_runner_error": 1, "required": S["vuln_search"]["required"]}
for st in ("candidate_select", "final"):
    S[st]["grid"] = None
(R / "protocol/prereg_v3.json").write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n")
print("cells", len(cells), "qual", len(S["qualification"]["cells"]))
