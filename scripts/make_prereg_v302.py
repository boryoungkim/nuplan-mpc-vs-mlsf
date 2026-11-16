"""Generate protocol/prereg_v3.0.2.json from the frozen v3.0.1 registration + the two v3.0.2 changes
(protocol/v302/CHANGE_v3.0.2.md): selection rule (one cell per event, every event with a candidate) and the bundle-A
stuck non-worsening pairs (both planners without collision / failure).

    .venv/bin/python scripts/make_prereg_v302.py . DRAFT        (FROZEN only at the freeze commit)
"""
import hashlib
import json
import sys
from pathlib import Path

R = Path(sys.argv[1]).resolve()
status = sys.argv[2] if len(sys.argv) > 2 else "DRAFT"
sha = lambda p: hashlib.sha256((R / p).read_bytes()).hexdigest()  # noqa: E731
reg = json.loads((R / "protocol/prereg_v3.0.1.json").read_text())

reg["version"] = "v3.0.2"
reg["status"] = status
reg["_status_note"] = ("DRAFT until approval; FROZEN = approval record with this file's sha256 + tag "
                       "prereg/nuplan-mpc-vs-mlsf/v3.0.2")
reg["approval_file"] = "protocol/approvals/nuplan-mpc-vs-mlsf-v3.0.2.json"
reg["commit_tag"] = "prereg/nuplan-mpc-vs-mlsf/v3.0.2"
reg["supersedes"] = ("v3.0.1 (kept unchanged): its episode set, merge rule and per-cell values are reused; v3.0.2 changes "
                     "only the selection rule and the bundle-A stuck non-worsening pairs. No new runs.")
reg["change_record"] = "protocol/v302/CHANGE_v3.0.2.md"
new_files = ["scripts/analyze_v302.py", "scripts/make_prereg_v302.py", "protocol/v302/CHANGE_v3.0.2.md",
             "tests/test_analyze_v302_selection.py", "tests/test_final_verdict_v3.py", "scripts/final_verdict_v3.py"]
reg["frozen_paths"] = sorted(set(reg["frozen_paths"]) | {p for p in new_files if (R / p).exists()})

reg["stages"] = {}            # v3.0.2 runs nothing; the next runs are defined in v3.1 (candidate_select, final)
reg["reuse"]["v301_results"] = {
    "registration": "protocol/prereg_v3.0.1.json", "registration_sha256": sha("protocol/prereg_v3.0.1.json"),
    "analysis": "scripts/analyze_v301.py (episode set and per-cell values, unchanged)"}

v = reg["verdict"]
v["vuln_selection_rule_v3"] = v["vuln_selection_rule"]
v["vuln_selection_rule"] = (
    "v3.0.2. Candidates as in v3: selection cells that are interpretable and pass a track's threshold (collision: "
    "net >= 3 and MPC failure logs >= 3; progress, S3-S5: net >= 3 and MPC stuck logs >= 3; same imputation). For each "
    "event take its best candidate (higher net, then collision before progress, then registered cell order). Selected "
    "= the best candidate of EVERY event that has one; no cap. None -> no vulnerable condition, no improvement stage. "
    "Interpreted only if both baselines qualify. scripts/analyze_v302.py. The v3 rule's selection (at most 3 cells, "
    "ranked over all cells) is reported alongside. Decided after the discovery results were seen (CHANGE_v3.0.2.md).")
v["analysis_script_v302"] = "scripts/analyze_v302.py"

nw = v["non_worsening"]
nw["per_metric_v3"] = nw["per_metric"]
nw["per_metric"] = nw["per_metric"].replace(
    "stuck <= +0.05",
    "stuck <= +0.05 on pairs where neither the original MPC nor MPC+ collided or failed (v3.0.2: a collision or failure "
    "on either side is judged by the collision criteria; worst case MPC+ missing = stuck, comparator missing = complete)")
assert nw["per_metric"] != nw["per_metric_v3"], "stuck clause not found"

fe = reg["final_eval_procedure"]
fe["stuck_pairs"] = ("no_collision (v3.0.2; scripts/final_verdict_v3.py nonworsening(stuck_pairs='no_collision'), the "
                     "default of final_verdict). 'all' = the v3 / v3.0.1 rule, kept in the code for comparison only")
fe["bundle_B_cells_v302"] = ("the v3.0.2 selection: one cell per event with a candidate (currently 5 cells), so bundle B "
                             "runs (n_sel - 20) x 5 x 3 episodes; n_sel and the FINAL manifest follow in v3.1")

out = R / "protocol/prereg_v3.0.2.json"
out.write_text(json.dumps(reg, indent=1, ensure_ascii=False))
print(out, status, len(reg["frozen_paths"]), "frozen paths")
