"""repro/run.py must run exactly the registered Validation set (stage final of protocol/prereg_v4.json) with the registered settings."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts"), str(ROOT / "repro")]

import run as R  # noqa: E402
from run_stage_v3 import jobs_for  # noqa: E402

REG = json.loads((ROOT / "protocol" / "prereg_v4.json").read_text())


def test_final_jobs_equal_registered_stage():
    reg_jobs = [(j["planner"], j["token"], json.dumps(j["condition"], sort_keys=True)) for j in jobs_for(REG, "final")]
    ours = [(j["role"], j["token"], json.dumps(j["cond"], sort_keys=True)) for j in R.jobs(["final"], Path("/x"))]
    assert ours == reg_jobs
    assert len(ours) == 1560


def test_baseline_jobs_cover_the_same_units():
    units = {(t, json.dumps(c, sort_keys=True)) for t, c in R.final_units()}
    base = {(j["token"], json.dumps(j["cond"], sort_keys=True)) for j in R.jobs(["baseline"], Path("/x"))}
    assert base == units and len(base) == 780


def test_registered_settings_are_passed():
    j = next(j for j in R.jobs(["final"], Path("/x")) if j["role"] == "kmpc")
    cmd = R.command(j, "py")
    assert cmd[cmd.index("--kmpc-cfg") + 1] == json.dumps(REG["baselines"]["kmpc"]["cfg"])
    assert cmd[cmd.index("--event-geometry") + 1] == REG["conditions"]["event_geometry"]
    assert cmd[cmd.index("--manifest") + 1].endswith(REG["datasets"]["final"]["manifest"])
    b = R.command(next(j for j in R.jobs(["baseline"], Path("/x"))), "py")
    assert b[b.index("--variant") + 1] == "pred_raw,no_reverse,fail_stop2"


def test_gif_scenes_are_final_units():
    units = {(t, json.dumps(c, sort_keys=True)) for t, c in R.final_units()}
    for sc in R.GIF_SCENES.values():
        assert (sc["token"], json.dumps(sc["condition"], sort_keys=True)) in units
