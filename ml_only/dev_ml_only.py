"""ML-only arm: PC-Diffuser checkpoint with every CBF flag off and the nuPlan default LQRTracker (the PC-Diffuser repo's
'vanilla' method). Development run through the registered runner scripts/formal_run_v3.py, unchanged; only the planner
build is swapped (addendum protocol/v311/ADD_ML_ONLY.md).

Usage: formal_run_v3.py arguments with --planner pcd (so the runner takes its PC-Diffuser path: plant via
TwoStageController(tracker, plant), observation-delay wrapper, CBF logger). The planner built is run_pilot's
'pcd_cbf_off', which returns the LQRTracker. The output file's "planner" is rewritten to "pcd_cbf_off"."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(R / "scripts"), str(R)]

args = sys.argv[1:]
if args[args.index("--planner") + 1] != "pcd":
    raise SystemExit("dev_ml_only: pass --planner pcd")
out = Path(args[args.index("--out") + 1])

import formal_run_v3 as fr  # noqa: E402
import run_pilot  # noqa: E402

_build = run_pilot.build_planner


def build(name, scenario, cache_tag="native", solver_policy="official"):
    planner, tracker, versions = _build("pcd_cbf_off", scenario, cache_tag=cache_tag, solver_policy=solver_policy)
    return planner, tracker, dict(versions, arm="ml_only: pcd_cbf_off (CBF off, nuPlan LQRTracker)")


fr.build_planner = build
sys.argv = ["formal_run_v3.py"] + args
try:
    fr.main()
finally:
    if out.exists():
        d = json.loads(out.read_text())
        d["planner"] = "pcd_cbf_off"
        out.write_text(json.dumps(d, default=str))
