"""protocol.check: a valid frozen registration passes; TBD, missing approval, uncommitted / untracked code, config or
manifest mismatch, dev-exposed logs and forbidden set overlaps are blocked; paired runs, registered repetitions and
allowed reruns pass. Each test builds a throw-away git repo."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from protocol.check import ProtocolError, preflight, record_usage, sha256_file  # noqa: E402

DEV = "devlog_1"
COND = {"event": "S2_cutin", "gap0_m": 8.0, "mu": 0.9}


def git(root, *a):
    subprocess.run(["git", "-C", str(root), *a], check=True, capture_output=True)


def write(root, rel, obj):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(obj if isinstance(obj, str) else json.dumps(obj, indent=1))


def manifest(logs):
    return {"entries": [{"log": lg, "token": f"tok_{lg}"} for lg in logs]}


def make_repo(tmp_path, *, status="FROZEN", approve=True, tag=True, reg_edit=None, sets=None, extra_stage=None):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    git(root, "config", "user.email", "t@example.invalid")
    git(root, "config", "user.name", "test")
    write(root, "used_scenarios.json", {"logs": [DEV], "tokens": [{"token": f"{DEV}:tok_dev"}]})
    write(root, "envctl/plant.py", "MU = None\n")
    sets = sets or {"qualification": ["A", "B"], "vuln_search": ["A", "C"], "candidate_select": ["E"], "final": ["F", "G"]}
    datasets = {}
    for k, logs in sets.items():
        write(root, f"protocol/manifests/{k}.json", manifest(logs))
        datasets[k] = {"manifest": f"protocol/manifests/{k}.json",
                       "manifest_sha256": sha256_file(root / f"protocol/manifests/{k}.json")}
    stage = {"planners": ["pcd", "p2p_mpcc"], "grid": {"event": ["S2_cutin"], "gap0_m": [8.0, 16.0], "mu": [None, 0.9]},
             "seeds": [0], "reps": 2, "max_reruns_on_runner_error": 1, "required": ["verdict.rule", "metrics.at_fault"]}
    reg = {"schema": "nuplan-prereg/1", "protocol_id": "t", "version": "v1", "kind": "formal", "status": status,
           "approval_file": "protocol/approvals/t-v1.json", "commit_tag": "prereg/t/v1",
           "frozen_paths": ["envctl/plant.py", "used_scenarios.json"] + [d["manifest"] for d in datasets.values()],
           "implementation": {"paths": ["impl/mpc_plus.py"], "final_candidate_file": "protocol/approvals/final_candidate_t-v1.json"},
           "upstream": {}, "checkpoints": {}, "dev_exposed": "used_scenarios.json", "datasets": datasets,
           "reuse": {"allowed_log_overlap": [["qualification", "vuln_search"]]},
           "verdict": {"rule": "paired difference, log clusters"}, "metrics": {"at_fault": "nuPlan no_ego_at_fault_collisions"},
           "stages": {k: dict(stage, dataset=k) for k in sets}}
    if extra_stage:
        reg["stages"].update(extra_stage)
    if reg_edit:
        reg_edit(reg)
    write(root, "protocol/prereg_t_v1.json", reg)
    write(root, "impl/mpc_plus.py", "VERSION = 1\n")
    if approve:
        write(root, "protocol/approvals/t-v1.json",
              {"registration_sha256": sha256_file(root / "protocol/prereg_t_v1.json"), "approved_by": "team", "date": "2026-11-20"})
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "freeze")
    if tag:
        git(root, "tag", "prereg/t/v1")
    return root


def req(token="A:tok_A", planner="pcd", cond=None, seed=0, rep=0):
    return {"planner": planner, "token": token, "condition": dict(cond or COND), "seed": seed, "rep": rep}


def run(root, stage="qualification", **kw):
    return preflight(root, root / "protocol/prereg_t_v1.json", stage, req(**kw))


def blocked(root, text, stage="qualification", **kw):
    with pytest.raises(ProtocolError) as e:
        run(root, stage, **kw)
    assert any(text in r for r in e.value.reasons), e.value.reasons


# ---------------------------------------------------------------------------------------------- pass
def test_valid_frozen_registration_passes(tmp_path):
    root = make_repo(tmp_path)
    out = run(root)
    assert out["protocol_commit"] and out["implementation_commit"] and out["dataset_manifest_sha256"]
    assert out["attempt"] == 1


def test_paired_run_and_registered_repetition_allowed(tmp_path):
    root = make_repo(tmp_path)
    reg = root / "protocol/prereg_t_v1.json"
    pre = run(root, planner="pcd")
    record_usage(root, reg, pre, "ok", "out/a.json")
    run(root, planner="p2p_mpcc")                 # paired run, same token / condition
    run(root, planner="pcd", rep=1)               # registered repetition
    blocked(root, "already run", planner="pcd")   # same key again without allowance


def test_rerun_after_runner_error_once(tmp_path):
    root = make_repo(tmp_path)
    reg = root / "protocol/prereg_t_v1.json"
    record_usage(root, reg, run(root), "runner_error", "out/a.json")
    pre = run(root)                               # 1 rerun allowed
    assert pre["attempt"] == 2
    record_usage(root, reg, pre, "runner_error", "out/b.json")
    blocked(root, "already run")


def test_planner_exception_is_a_result_not_rerun(tmp_path):
    root = make_repo(tmp_path)
    record_usage(root, root / "protocol/prereg_t_v1.json", run(root), "planner_exception", "out/a.json")
    blocked(root, "already run")


def test_approved_rerun_record_allows(tmp_path):
    root = make_repo(tmp_path)
    reg = root / "protocol/prereg_t_v1.json"
    pre = run(root)
    record_usage(root, reg, pre, "ok", "out/a.json")
    write(root, "protocol/approvals/reruns/t-v1.jsonl", json.dumps({**pre["usage_key"], "reason": "disk full", "approved_by": "team"}) + "\n")
    run(root)


def test_allowed_overlap_qualification_vuln(tmp_path):
    root = make_repo(tmp_path)
    run(root, stage="vuln_search", token="A:tok_A")   # A is in both sets; that pair is allowed


# ---------------------------------------------------------------------------------------------- block
def test_tbd_value_blocks(tmp_path):
    root = make_repo(tmp_path, reg_edit=lambda r: r["verdict"].update(rule="TBD"))
    blocked(root, "required value missing: verdict.rule")


def test_null_value_blocks(tmp_path):
    root = make_repo(tmp_path, reg_edit=lambda r: r["metrics"].update(at_fault=None))
    blocked(root, "required value missing: metrics.at_fault")


def test_draft_status_blocks(tmp_path):
    blocked(make_repo(tmp_path, status="DRAFT"), "need FROZEN")


def test_missing_approval_blocks(tmp_path):
    blocked(make_repo(tmp_path, approve=False), "approval record missing")


def test_missing_freeze_tag_blocks(tmp_path):
    blocked(make_repo(tmp_path, tag=False), "commit tag not found")


def test_registration_changed_after_approval_blocks(tmp_path):
    root = make_repo(tmp_path)
    p = root / "protocol/prereg_t_v1.json"
    r = json.loads(p.read_text())
    r["stages"]["qualification"]["reps"] = 5
    p.write_text(json.dumps(r, indent=1))
    git(root, "commit", "-qam", "edit after approval")
    blocked(root, "different registration content")


def test_uncommitted_frozen_change_blocks(tmp_path):
    root = make_repo(tmp_path)
    (root / "envctl/plant.py").write_text("MU = 0.5\n")
    blocked(root, "envctl/plant.py differs from commit")
    blocked(root, "uncommitted change: envctl/plant.py")


def test_committed_change_to_frozen_file_blocks(tmp_path):
    root = make_repo(tmp_path)
    (root / "envctl/plant.py").write_text("MU = 0.5\n")
    git(root, "commit", "-qam", "change after freeze")
    blocked(root, "envctl/plant.py differs from commit")


def test_untracked_code_blocks(tmp_path):
    root = make_repo(tmp_path)
    write(root, "scripts/extra.py", "x = 1\n")
    blocked(root, "untracked file: scripts/extra.py")


def test_manifest_changed_blocks(tmp_path):
    root = make_repo(tmp_path)
    write(root, "protocol/manifests/qualification.json", manifest(["A", "B", "X"]))
    git(root, "commit", "-qam", "swap scenes")
    blocked(root, "sha256 differs from registration")


def test_token_not_in_manifest_blocks(tmp_path):
    blocked(make_repo(tmp_path), "not in the qualification manifest", token="Z:tok_Z")


def test_dev_exposed_log_in_set_blocks(tmp_path):
    root = make_repo(tmp_path, sets={"qualification": ["A", DEV], "final": ["F"]})
    blocked(root, "contains dev-exposed logs")
    blocked(root, f"log {DEV} is dev-exposed", token=f"{DEV}:tok_{DEV}")


def test_forbidden_overlap_blocks(tmp_path):
    root = make_repo(tmp_path, sets={"qualification": ["A", "B"], "final": ["B", "F"]})
    blocked(root, "datasets final and qualification share logs")


def test_condition_seed_rep_out_of_range_block(tmp_path):
    root = make_repo(tmp_path)
    blocked(root, "outside registered values", cond={**COND, "mu": 0.3})
    blocked(root, "condition key mu missing", cond={"event": "S2_cutin", "gap0_m": 8.0})
    blocked(root, "seed 7 not registered", seed=7)
    blocked(root, "rep 2 outside", rep=2)
    blocked(root, "planner idm not registered", planner="idm")


def test_final_stage_needs_fixed_candidate(tmp_path):
    root = make_repo(tmp_path)
    blocked(root, "final-candidate record missing", stage="final", token="F:tok_F")
    write(root, "protocol/approvals/final_candidate_t-v1.json",
          {"paths_sha256": {"impl/mpc_plus.py": sha256_file(root / "impl/mpc_plus.py")}, "approved_by": "team"})
    git(root, "add", "-A")
    git(root, "commit", "-qm", "fix final candidate")
    run(root, stage="final", token="F:tok_F")
    (root / "impl/mpc_plus.py").write_text("VERSION = 2\n")
    git(root, "commit", "-qam", "tweak after candidate fixed")
    blocked(root, "differs from the final-candidate record", stage="final", token="F:tok_F")


def test_implementation_change_allowed_before_final(tmp_path):
    """Improved-MPC code may change during development; only frozen evaluation files are fixed."""
    root = make_repo(tmp_path)
    (root / "impl/mpc_plus.py").write_text("VERSION = 3\n")
    git(root, "commit", "-qam", "develop candidate")
    run(root, stage="candidate_select", token="E:tok_E")


def test_diag_stage_requires_dev_log(tmp_path):
    def to_diag(r):
        r["kind"], r["status"] = "diag", "APPROVED"
        r["stages"]["p1"] = {"dataset": "dev_exposed", "planners": ["pcd"], "grid": {"mu": [None, 0.9]}, "seeds": [0],
                             "reps": 1, "required": []}
    root = make_repo(tmp_path, reg_edit=to_diag)
    preflight(root, root / "protocol/prereg_t_v1.json", "p1", req(token=f"{DEV}:tok_dev", cond={"mu": 0.9}))
    with pytest.raises(ProtocolError):
        preflight(root, root / "protocol/prereg_t_v1.json", "p1", req(token="A:tok_A", cond={"mu": 0.9}))


def test_draft_registration_is_rejected_cleanly(tmp_path):
    """The 11-15 DRAFT (values null, commit 235d473) must be refused with reasons, not crash."""
    draft = subprocess.run(["git", "-C", str(ROOT), "show", "235d473:protocol/prereg_v1.json"], capture_output=True,
                           check=True).stdout.decode()
    root = make_repo(tmp_path)
    write(root, "protocol/prereg_draft.json", draft)
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "draft")
    for stage in ("qualification", "vuln_search", "candidate_select", "final"):
        with pytest.raises(ProtocolError) as e:
            preflight(root, root / "protocol/prereg_draft.json", stage, req(token="X:Y", cond={}))
        assert any("need FROZEN" in r for r in e.value.reasons)
        assert any("required value missing" in r for r in e.value.reasons)


def test_real_v1_registration_complete_for_frozen_stages_only():
    from protocol.check import validate_stage
    reg = json.loads((ROOT / "protocol/prereg_v1.json").read_text())
    assert validate_stage(reg, "qualification") == []
    assert validate_stage(reg, "vuln_search") == []
    assert validate_stage(reg, "candidate_select") and validate_stage(reg, "final")   # filled in the next version
    assert len(reg["stages"]["vuln_search"]["cells"]) == 10


# ---- exact cells (one-factor-at-a-time grids) -------------------------------------------------------------------
CELLS = [{"event": "S2_cutin", "gap0_m": 8.0, "mu": 0.9}, {"event": "S2_cutin", "gap0_m": 16.0, "mu": None}]


def _with_cells(reg):
    reg["stages"]["qualification"]["cells"] = CELLS


def test_registered_cell_passes(tmp_path):
    root = make_repo(tmp_path, reg_edit=_with_cells)
    assert run(root, cond=CELLS[1])["stage"] == "qualification"


def test_unregistered_combination_blocked(tmp_path):
    # every value is inside the grid, but the combination is not a registered cell
    root = make_repo(tmp_path, reg_edit=_with_cells)
    with pytest.raises(ProtocolError, match="not one of the registered cells"):
        run(root, cond={"event": "S2_cutin", "gap0_m": 16.0, "mu": 0.9})


def test_cell_outside_grid_is_invalid(tmp_path):
    def edit(reg):
        reg["stages"]["qualification"]["cells"] = [{"event": "S2_cutin", "gap0_m": 99.0, "mu": 0.9}]
    root = make_repo(tmp_path, reg_edit=edit)
    with pytest.raises(ProtocolError, match="outside grid"):
        run(root)


def test_real_v2_registration_reuses_v1_runs_only():
    from protocol.check import validate_stage
    reg = json.loads((ROOT / "protocol/prereg_v2.json").read_text())
    assert validate_stage(reg, "qualification") == [] and validate_stage(reg, "vuln_search") == []
    assert reg["stages"]["qualification"]["reps"] == 0 and reg["stages"]["vuln_search"]["reps"] == 0   # no v2 runs
    v1 = json.loads((ROOT / "protocol/prereg_v1.json").read_text())
    assert reg["stages"]["vuln_search"]["cells"] == v1["stages"]["vuln_search"]["cells"]
    assert reg["datasets"] == v1["datasets"]


def test_real_v21_registration_adds_fallback_only():
    from protocol.check import validate_stage
    v2 = json.loads((ROOT / "protocol/prereg_v2.json").read_text())
    v21 = json.loads((ROOT / "protocol/prereg_v2.1.json").read_text())
    assert validate_stage(v21, "vuln_search") == [] and v21["stages"]["vuln_search"]["reps"] == 0
    assert "fallback_condition" in v21["verdict"] and "fallback_condition" not in v2["verdict"]
    assert v21["qualification"]["common_env_driving"] == v2["qualification"]["common_env_driving"]
    assert v21["stages"]["vuln_search"]["cells"] == v2["stages"]["vuln_search"]["cells"]
