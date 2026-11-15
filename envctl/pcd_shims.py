"""Import shims for PC-Diffuser @ 041efe4 (diffusion-planner-cbf 986e675, nuplan-devkit fork 3356370) on top of
the official nuplan-devkit e924167. No file in third_party/ is edited.

1. `diffusion_planner/safety/pc_diffuser/lqr_tracker_cbf_modular.py:15` imports
   `debug.visualize_cbf_gradients.frame_buffer`. `debug/` is in the repo's .gitignore, so the published code
   cannot import it. `frame_buffer` is not used anywhere else in the repository (grep), so a module holding
   `frame_buffer = None` changes nothing.
2. The CBF code calls `nuplan.planning.simulation.controller.tracker.action_replay_tracker.set_latest_action`.
   That module exists only in PC-Diffuser's devkit fork. We load the fork's file unchanged under the same
   module name, so both baselines run on one devkit (world, observation, controller, metrics identical).
   The fork's other differences (diff checked): a config-consistency assert in simulation_builder.py and a
   DB-path search in nuplan_scenario_utils.py; neither changes simulation semantics.
"""
import importlib.util
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PCD = ROOT / "third_party" / "PC-Diffuser"
DPCBF = PCD / "diffusion-planner-cbf"
FORK_TRACKER = PCD / "nuplan-devkit/nuplan/planning/simulation/controller/tracker/action_replay_tracker.py"
ART_MODULE = "nuplan.planning.simulation.controller.tracker.action_replay_tracker"


def install():
    if str(DPCBF) not in sys.path:
        sys.path.insert(0, str(DPCBF))
    dbg = types.ModuleType("debug")
    dbg.__path__ = []
    vis = types.ModuleType("debug.visualize_cbf_gradients")
    vis.frame_buffer = None
    vis.__shimmed__ = True
    sys.modules.setdefault("debug", dbg)
    sys.modules.setdefault("debug.visualize_cbf_gradients", vis)
    if ART_MODULE not in sys.modules:
        spec = importlib.util.spec_from_file_location(ART_MODULE, FORK_TRACKER)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[ART_MODULE] = mod
        spec.loader.exec_module(mod)
    return ["debug.visualize_cbf_gradients (frame_buffer=None)", f"{ART_MODULE} <- {FORK_TRACKER.relative_to(ROOT)}"]
