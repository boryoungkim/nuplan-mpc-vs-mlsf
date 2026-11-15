"""Generate protocol/prereg_v3.json (DRAFT) from v2.1 + v3 decisions. Run inside the repo root."""
import hashlib, json, sys
from pathlib import Path
R = Path(sys.argv[1])
sys.path[:0] = [str(R), str(R / "scripts")]
reg = json.loads((R / "protocol/prereg_v2.1.json").read_text())
from formal_run_v3 import EVENT_LEVELS
sha = lambda p: hashlib.sha256((R / p).read_bytes()).hexdigest() if (R / p).exists() else None
reg["version"] = "v3"
reg["status"] = sys.argv[2] if len(sys.argv) > 2 else "DRAFT"     # FROZEN only at the freeze commit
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
# ---------------------------------------------------------------- 2026-11-16 review revisions (REVIEW_v3.md 6-1..6-4, 5A-D)
reg["frozen_paths"] = sorted(set(reg["frozen_paths"]) | {"scripts/final_verdict_v3.py", "scripts/make_prereg_v3.py",
                                                          "envctl/log_view.py", "protocol/v3/REVIEW_v3.md",
                                                          "protocol/v3/CHECKS_v3.md", "protocol/v3/nsel_examples.json",
                                                          "tests/test_final_verdict_v3.py", "tests/test_analyze_v3_selection.py"})
EXEC_PATH = ("each baseline's fixed execution path through the common plant: MPC = first-control replay of its own plan "
             "(envctl/fc_replay.py), PC-Diffuser = its official action replay; the planners' own control logic is not changed")
reg["baselines"]["execution_path_meaning"] = {
    "controller=native": "official ego controller and solver settings of each stack (qualification only)",
    "controller=common": EXEC_PATH + "; Ipopt iteration cap without wall-time limit for the MPC"}
REF = ("S6 (no event), mu 0.9, no added observation or actuation delay, " + EXEC_PATH + ", reactive traffic; "
       "the same cell with nonreactive traffic is report-only")
reg["conditions"]["reference_condition"] = REF
reg["final_eval_procedure"]["reference_condition"] = REF
reg["common_env"]["traffic_mode"] = reg["common_env"]["traffic_mode"] + ". Nonreactive cells are report-only everywhere."
reg["common_env"]["scripted_vehicle_road"] = ("friction applies to the ego only (D5): scripted event vehicles use their set "
    "accelerations in every friction cell, so the event unfolds the same way in every cell; set and applied values are "
    "recorded (event_record). In mu 0.275 cells S1 L2 (4.0 m/s^2) exceeds mu*g = 2.70 m/s^2 for the scripted lead; "
    "reported, not corrected")
reg["common_env"]["pred2plan_log_view"] = ("envctl/log_view.py: the MPC's scenario argument lists tracks seen only before "
    "t = 0 as placeholders at iteration 0 (pred2plan track-table crash under observation delay). Regression: crash "
    "reproduced without and absent with the fix; identical outputs without added delay (protocol/v3/CHECKS_v3.md)")
reg["conditions"]["event_definitions"] = {
    "S2_ttc": ("nominal: sets the trigger gap rel_v*(t_lc + ttc_end) from the set speeds (initial condition), evaluated "
               "online against the actual ego position; not maintained during the run. Recorded: gap and ego speed at "
               "trigger, gap / closing speed / actual TTC at the end of the lane change"),
    "S3_ttc": ("lead A's TTC to the stopped vehicle B (Euro NCAP cut-out definition); A drives at v_ego(0) and does not "
               "react, so the reveal time is fixed by the script. Recorded: reveal time, A's TTC, ego gap and TTC to B"),
    "overlap": ("t = 0: windows where a scripted vehicle overlaps an object are excluded planner-free (eligibility rule 3). "
                "During the run, overlaps between scripted and background vehicles are recorded per run "
                "(event_background_overlap) and never used to exclude episodes"),
    "no_post_hoc": "event strengths and exclusions are not changed after any result"}
m = reg["metrics"]
m["progress"]["denominator"] = ("expert progress along the expert route over the whole scenario; identical in the full and the "
    "truncated computation (both stored: progress_stats_full / progress_stats_truncated)")
m["progress"]["planner_side_failure"] = "planner_exception, planner_timeout, invalid_output, first-step crash: progress 0 (G1.4)"
m["crash_at_first_step"] = ("planner_exception before any step completed: a failure of that planner in every verdict; not "
    "selection evidence (P-4). Interpretability: a vuln_search cell where either planner has first-step crashes in >= 2 "
    "logs is not selectable and is reported")
m["fail_handling"]["missing"] = ("raw statuses are kept; selection values: missing or first-step crash -> MPC no failure, "
    "ML+SF failure (this makes 'MPC is weaker here' harder to establish). Final stage: > 5 % missing per test or an "
    "outcome change under worst-case imputation (MPC+ missing = failure / collision class, comparator missing = success "
    "/ complete) -> inconclusive (G1.5)")
v = reg["verdict"]
v["vuln_selection_rule"] = v["vuln_selection_rule"].replace("(missing or first-step crash: MPC = no failure, ML+SF = failure)",
    "(missing or first-step crash: MPC = no failure, ML+SF = failure; raw statuses reported separately)") + \
    " Cells failing the interpretability rule (metrics.crash_at_first_step) are not selectable."
v["selection_ties_and_duplicates"] = ("ranking: net (descending), collision before progress, registered cell order. A cell "
    "may be selected in both tracks; each (cell, track) item counts toward the maximum of 3 and the cell is evaluated "
    "in both tracks")
v["statistics"] = ("analysis unit log; several cells of one log are not independent units. Sign test: per-log mean "
    "difference over the cells of a track (equal weights), exact one-sided binomial on logs with a non-zero difference. "
    "Tango (1998) score bound on episode pairs; log-cluster percentile bootstrap (B = 10000, seed 20261116) of the mean "
    "of per-log mean differences. Binary-rate bound = larger of the two: pass if both <= limit, fail if both > limit, "
    "inconclusive if they straddle (G9.5). Progress: bootstrap lower bound only. Implementation scripts/final_verdict_v3.py, "
    "synthetic checks tests/test_final_verdict_v3.py. With zero discordant pairs the Tango bound is z^2/(n + z^2): it is "
    "<= 0.05 only for n >= 52 pairs (a necessary condition, not sufficient for power)")
v["improvement_vs_original_mpc"] = ("collision track (G6.1): per-log mean failure difference (MPC+ - MPC) over the track's "
    "selected cells; one-sided exact sign test p <= 0.05 and mean < 0. Information: original MPC failure logs >= 5 (G6.4) "
    "and informative logs >= 5 (G9.1), else inconclusive")
v["progress_track_success"] = ("progress track: per log and cell, original MPC stuck -> MPC+ complete = improvement; a worse "
    "MPC+ class (complete -> stuck or collision/failure, stuck -> collision/failure) = worsening; pairs where the original "
    "MPC collided or failed are left to the collision criteria. Collisions and planner failures never count as a stuck "
    "reduction. One-sided exact sign test on per-log means p <= 0.05, mean < 0. Information: original MPC stuck logs >= 5 "
    "and informative logs >= 5, else inconclusive (the G6.4 failure-count rule does not apply to this track). Plus "
    "G6.2 non-inferiority on the failure rate in these cells and the A-bundle no-harm rule")
v["zero_baseline_rule"] = "G6.4 applies to collision-track items; the progress track uses its own stuck-count rule (above)"
v["comparison_vs_ml_sf"] = ("G6.2 for every track present: failure rate MPC+ - ML+SF on bundle B over the track's selected "
    "cells, bound (larger of Tango and log bootstrap) <= delta_s = 0.05")
v["non_worsening"] = {
    "bundle": "A (final_eval_procedure.bundle_A): the same first 20 FINAL logs, every A cell run for every planner",
    "cells_and_weights": ("progress, comfort, drivable area, abnormal stop: the 40 reactive vuln_search cells and the S6 "
                          "reactive reference (41 cells), equal weight per cell inside each log; stuck: the 24 reactive "
                          "S3-S5 cells, equal weight"),
    "per_metric": ("each metric separately, vs original MPC, per-log mean difference; never combined into one score: "
                   "progress (until the first at-fault collision) bootstrap lower bound >= -0.05; comfort violation "
                   "<= +0.10; drivable-area violation <= +0.05; abnormal stop <= +0.05; stuck <= +0.05 (bounds as in "
                   "verdict.statistics)"),
    "independence": "20 logs are 20 independent units however many cells they run",
    "no_harm_per_cell": ("every A cell including S6: #logs(MPC+ fails, MPC not) - #logs(MPC fails, MPC+ not) >= 3 -> fail; "
                         "S3-S5 cells also #(MPC+ stuck, MPC complete) - #(MPC stuck, MPC+ complete) >= 3 -> fail. A "
                         "detector of an observed worsening of fixed size, not a statistical guarantee per cell"),
    "S6": ("current registration (v2.1) had no S6-specific criterion; S6 was part of the pooled non-worsening scope. v3 keeps "
           "no S6-specific threshold: S6 is one A cell (pooled metrics, per-cell no-harm) and is reported separately"),
    "ml_sf": "report only (G7.5)",
    "claim": ("allowed claim: non-worsening within the tolerances on average over the registered condition distribution "
              "and no registered per-cell worsening rule triggered; not 'no worsening in every condition'"),
    "change_from_v2.1": ("v2.1 scope was selected + reference conditions with no-harm on selected conditions only. v3 widens "
                         "the scope to all A cells (pooled) and applies the no-harm rule to every A cell: a change of the "
                         "verdict scope, not only of the run budget")}
v["final_verdict"] = ("success = every component passes (intersection-union: each test at alpha = 0.05, no multiplicity "
    "inflation because all must pass): for every track present among the selected items, its superiority test and G6.2; "
    "every A-bundle non-worsening metric; the no-harm rule in every A cell. failure = any component fails with "
    "sufficient information. inconclusive = otherwise, or a baseline not qualified (G9). Per-cell superiority is not "
    "required and is reported")
v["candidate_selection_rule"] = ("before the final stage, exactly one candidate: on the CAND logs (= the 20 discovery logs), "
    "among variants that pass (point estimates) the G7 tolerances on the S6 reactive reference and trigger no no-harm rule "
    "in the selected cells, the lowest mean over the selected items of the item's event rate (failure rate for collision "
    "items, stuck rate for progress items); ties -> fewer changed components -> earlier commit. Fixed by an approved "
    "final-candidate record (file hashes) before any FINAL run; the FINAL stage runs once; no re-selection after FINAL")
fe = reg["final_eval_procedure"]
fe["final_log_order"] = "protocol/v3/manifests/final_reserve_v3.json entry order (hash order)"
fe["bundle_A"] = ("FINAL logs 1-20 x {40 reactive vuln_search cells, S6 reactive, S6 nonreactive (report only)} x "
                  "{MPC+, original MPC, ML+SF}: non-worsening (pooled) and no-harm; results per event, level, environment")
fe["bundle_B"] = ("FINAL logs 1-n_sel x the selected cells x {MPC+, original MPC, ML+SF}: superiority and G6.2. Logs 1-20 of "
                  "B are the A runs of those cells (not repeated); B's extra logs are never mixed into the A averages")
fe["nonreactive_event_cells"] = "not run in the final stage (reported from vuln_search only)"
fe["n_sel_rule"] = ("scripts/final_verdict_v3.py choose_n_sel per track with planning values from the vuln_search stage "
    "of the selected cells (ev_mpc = original MPC event rate, ev_plus = f_plus = ML+SF failure rate for collision items; "
    "for progress items ev_plus = ML+SF stuck rate, f_mlsf = f_plus = ML+SF failure rate), power target 0.8, sims 1000, "
    "bootstrap 2000, n in [20, 177]; n_sel = max over tracks. If 0.8 is not reached at 177 the expected power is reported "
    "before improvement and n_sel = 177. Fixed with the manifest in v3.1")
fe["episodes"] = "bundle_A + bundle_B (deduplicated); run count: protocol/v3/CHECKS_v3.md"
reg["data"]["n_units"]["final"] = ("FINAL reserve (177 logs, entry order of final_reserve_v3.json): bundle A = logs 1-20, "
    "bundle B = logs 1-n_sel with n_sel from final_eval_procedure.n_sel_rule, fixed in v3.1")
reg["data"]["aggregation"] = ("episode -> per-log mean over the cells of the test (equal weights) -> across logs; statistics and "
    "resampling at log level")
v["pooled_vs_per_condition"] = ("per track: one pooled test over that track's selected cells (equal weights inside each log) "
    "on bundle B; per-cell results reported, per-cell superiority not required; the no-harm rule applies to every bundle-A "
    "cell (verdict.non_worsening.no_harm_per_cell); scenario-type results report only")
v["insufficient_evidence"] = ("inconclusive if: collision track - original MPC failure logs < 5 (G6.4) or informative logs < 5 "
    "(G9.1); progress track - original MPC stuck logs < 5 or informative logs < 5; missing > 5 % of a test's registered "
    "episodes or an outcome change under worst-case imputation (G1.5); a baseline not qualified (G9.4); Tango and "
    "bootstrap bounds straddling a limit (G9.5). vuln_search: inconclusive if a baseline is not qualified")
(R / "protocol/prereg_v3.json").write_text(json.dumps(reg, indent=1, ensure_ascii=False) + "\n")
print("cells", len(cells), "qual", len(S["qualification"]["cells"]))
