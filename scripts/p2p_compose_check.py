"""Compose pred2plan's official simulation config (MPCC + constant-velocity predictor) and build the
pieces that do not need a nuPlan scenario: predictor dataset, ConstVel model, SCMPCC solver.

    cd nuplan_poc/build && CUDA_VISIBLE_DEVICES="" ../.venv/bin/python ../scripts/p2p_compose_check.py [extra overrides]

Writes out/p2p_compose_check.json (resolved planner / controller / observation config + what was built).
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P2P = ROOT / "third_party" / "pred2plan"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(P2P))

from envctl import p2p_shims  # noqa: E402

STUBS = p2p_shims.install()

from easydict import EasyDict  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

OFFICIAL = ["simulator=nuplan_nonreactive", "planner=mpcc", "predictor/model=constvel",
            "predictor/data=marginal_all", "simulator/scenario_filter=test14_random"]


def main(extra):
    os.environ.setdefault("NUPLAN_DATA_ROOT", "/nonexistent")
    with initialize_config_dir(config_dir=str(P2P / "configs"), version_base=None):
        cfg = compose(config_name="simulation", overrides=OFFICIAL + list(extra), return_hydra_config=True)
        from hydra.core.hydra_config import HydraConfig
        HydraConfig.instance().set_config(cfg)   # `${hydra:...}` interpolations, as under @hydra.main
    OmegaConf.set_struct(cfg, False)
    out = {"overrides": OFFICIAL + list(extra), "stubbed_modules": STUBS}
    sim = cfg.simulator
    out["ego_controller"] = OmegaConf.to_container(sim.ego_controller, resolve=False)
    out["observation"] = OmegaConf.to_container(sim.observation, resolve=False)
    planner_cfg = OmegaConf.to_container(cfg.planner.modular_planner.planner, resolve=True)
    out["planner"] = planner_cfg
    out["predictor_model"] = OmegaConf.to_container(cfg.predictor.model, resolve=True)

    # predictor pieces exactly as ModularPlanner._initialize_predictor
    from predictor.datasets import build_dataset
    from predictor.models import load_predictor
    pcfg = EasyDict(OmegaConf.to_container(cfg.predictor, resolve=True))
    try:
        ds = build_dataset(pcfg, data_splits=[])
        out["predictor_dataset"] = type(ds).__name__
    except Exception as e:  # noqa: BLE001
        out["predictor_dataset"] = f"FAILED {type(e).__name__}: {str(e)[:300]}"
    try:
        model = load_predictor(pcfg, pcfg["trainer"].get("resume_ckpt_path"), device="cpu")
        out["predictor_model_class"] = type(model).__name__
        out["predictor_trainable_params_used"] = "none (ConstVel.forward uses only obj_trajs velocity)"
    except Exception as e:  # noqa: BLE001
        out["predictor_model_class"] = f"FAILED {type(e).__name__}: {str(e)[:300]}"

    # MPCC with the official solver options (linear solver may be overridden through `extra`)
    try:
        mpc = instantiate(cfg.planner.modular_planner.planner)
        out["mpc_class"] = type(mpc).__name__
        out["mpc_linear_solver"] = planner_cfg["solver"].get("ipopt.linear_solver")
    except Exception as e:  # noqa: BLE001
        out["mpc_class"] = f"FAILED {type(e).__name__}: {str(e)[:300]}"
    dst = ROOT / "out" / "p2p_compose_check.json"
    dst.write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k not in ("planner",)}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1:])
