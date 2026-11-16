"""Generate protocol/prereg_v3.1.json from the frozen v3.0.2 registration: the final-evaluation conditions fixed before
any improved-MPC result exists (selected cells, n_sel, FINAL manifests, exclusions). Runs for candidate_select and the
final stages, with their runner code, are defined in the next version (v3.2) before any of those runs.

    .venv/bin/python scripts/make_prereg_v31.py . DRAFT        (FROZEN only at the freeze commit)
"""
import hashlib
import json
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
status = sys.argv[2] if len(sys.argv) > 2 else "DRAFT"
sha = lambda p: hashlib.sha256((R / p).read_bytes()).hexdigest()  # noqa: E731
reg = json.loads((R / "protocol/prereg_v3.0.2.json").read_text())
A, B = "protocol/v31/manifests/final_A_v31.json", "protocol/v31/manifests/final_B_v31.json"
NSEL = "protocol/v31/nsel_v31.json"

reg["version"] = "v3.1"
reg["status"] = status
reg["_status_note"] = "DRAFT until approval; FROZEN = approval record with this file's sha256 + tag prereg/nuplan-mpc-vs-mlsf/v3.1"
reg["approval_file"] = "protocol/approvals/nuplan-mpc-vs-mlsf-v3.1.json"
reg["commit_tag"] = "prereg/nuplan-mpc-vs-mlsf/v3.1"
reg["supersedes"] = ("v3.0.2 (kept): selection, episode set and rules unchanged; v3.1 fixes the final-evaluation conditions "
                     "(selected cells, n_sel, FINAL manifests) before any improved-MPC result exists. No runs in v3.1.")
reg["change_record"] = "protocol/v31/CHANGE_v3.1.md"
new_files = ["scripts/build_final_manifests_v31.py", "scripts/nsel_v31.py", "scripts/make_prereg_v31.py",
             "protocol/v31/CHANGE_v3.1.md", NSEL, A, B]
reg["frozen_paths"] = sorted(set(reg["frozen_paths"]) | {p for p in new_files if (R / p).exists()})

# datasets: the 177-log reserve is replaced by the two manifests actually used; ranks above n_sel stay untouched
ds = reg["datasets"]
ds.pop("final", None)
ds["final"] = {"manifest": A, "manifest_sha256": sha(A)}
ds["final_b"] = {"manifest": B, "manifest_sha256": sha(B)}
reg["stages"] = {}

a302 = json.loads((R / "out/formal_v3/analysis_v302.json").read_text())
sel = a302["vuln_search"]["verdict"]["selected"]
nsel = json.loads((R / NSEL).read_text())
fe = reg["final_eval_procedure"]
fe["conditions"] = [{"cell_v3": s["cell"], "track": s["track"], "net_discovery": s["net"], "condition": s["condition"]}
                    for s in sel]
fe["conditions_source"] = "verdict.vuln_selection_rule (v3.0.2) on the v3.0.1 episode set: out/formal_v3/analysis_v302.json"
fe["n_units"] = 100
fe["n_sel_rule_result"] = {"value": nsel["registered"]["n_sel"], "file": NSEL,
                           "planning_values": nsel["planning_cells"],
                           "note": "the registered planning model assumes MPC+ = ML+SF failure rate (0 in all five cells)"}
fe["n_sel_decision"] = (
    "n_sel = 100 (user, 2026-11-17, before any improved-MPC result). The registered rule gives 20 because it plans with "
    "MPC+ failure = ML+SF failure = 0. Report-only sensitivity (same simulation code, 300 sims): with an MPC+ failure "
    "rate of 2 % in the selected cells, power is 0.43 at 20 logs, 0.82 at 60 and 0.98 at 100; at 5 % power stays "
    "below 0.05 for every n up to 177 (the non-inferiority margin 0.05 against ML+SF at 0 cannot be shown). Tolerances, confidence "
    "levels and tests are unchanged; only the number of FINAL logs in bundle B is larger than the rule's minimum.")
fe["manifest"] = {"bundle_A": A, "bundle_A_sha256": sha(A), "bundle_B_extra": B, "bundle_B_extra_sha256": sha(B),
                  "builder": "scripts/build_final_manifests_v31.py",
                  "ranks": "A = FINAL reserve ranks 1-20; B = ranks 1-100 (1-20 are the A runs of the selected cells, "
                           "21-100 run only the selected cells); ranks 101-177 are not used"}
fe["bundle_A_cells"] = ("the 40 reactive vuln_search cells (verdict.selection_cells) + S6 reactive (common controller, mu "
                        "0.9, no delay, native actuation) for every metric; S6 nonreactive report only; planners MPC+, "
                        "original MPC (p2p_mpcc), ML+SF (pcd)")
fe["exclusions_v31"] = ("S2/S3 units listed in each manifest entry's excluded_units (planner-free geometry rule, "
                        "protocol/v301/geometry_final_reserve.json) are not run and not counted, for every planner; they "
                        "are absent, not missing. Bundle A: S2L1 5, S2L2 5, S3L1 2, S3L2 3 logs; bundle B extra: S2L1 8, "
                        "S3L1 2 logs for the selected S2 L1 / S3 L1 cells")
fe["runtime_estimate"] = ("bundle A 20 x 42 x 3 = 2,520 runs (about 19 h at 6 CPU + 5 GPU slots); bundle B extra about "
                          "80 x 5 x 3 = 1,200 runs minus exclusions (about 9 h)")
fe["next_version"] = ("v3.2 (approval required before any candidate_select or final run): stage definitions with cells, "
                      "planner names and variant identification for MPC+, runner support, episode adapter for "
                      "scripts/final_verdict_v3.py, candidate-selection script, final-candidate record format")
v = reg["verdict"]
v["mpc_plus_sf_rule_confirmed"] = "kept unchanged by the user on 2026-11-17: MPC+ carries no safety filter"

out = R / "protocol/prereg_v3.1.json"
out.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
print(out, status, len(reg["frozen_paths"]), "frozen paths; conditions", [c["cell_v3"] for c in fe["conditions"]])
