"""nuPlan scenario loading with the official challenge extraction (nuplan_challenge_scenario_mapping.yaml:
subsample 0.5 -> 0.1 s steps, scenario durations as in the yaml). The plain NuPlanScenarioBuilder default
keeps 20 Hz / 20 s, which is not what the planners were evaluated with.

Environment:
    NUPLAN_DATA_ROOT  e.g. /data/jadebr/nuplan/dataset
    NUPLAN_MAPS_ROOT  e.g. /data/jadebr/nuplan/dataset/maps
    NUPLAN_VERSION    nuplan-v1.1 (default) | nuplan-v1.0   -> <root>/<version>/splits/<split>/*.db
    NUPLAN_SPLIT      mini (default)
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
DEVKIT_CFG = ROOT / "third_party/nuplan-devkit/nuplan/planning/script/config/common/scenario_builder"


def data_dirs():
    root = Path(os.environ.get("NUPLAN_DATA_ROOT", "/data/jadebr/nuplan/dataset"))
    ver = os.environ.get("NUPLAN_VERSION", "nuplan-v1.1")
    split = os.environ.get("NUPLAN_SPLIT", "mini")
    maps = Path(os.environ.get("NUPLAN_MAPS_ROOT", str(root / "maps")))
    return root / ver / "splits" / split, maps, root / ver / "sensor_blobs", ver, split


def challenge_mapping():
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
    c = OmegaConf.to_container(OmegaConf.load(DEVKIT_CFG / "scenario_mapping/nuplan_challenge_scenario_mapping.yaml"))
    return ScenarioMapping(scenario_map={k: tuple(v) for k, v in c["scenario_map"].items()},
                           subsample_ratio_override=c["subsample_ratio_override"])


def builder(db_files: Optional[List[str]] = None):
    from nuplan.common.actor_state.vehicle_parameters import get_pacifica_parameters
    from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
    db_dir, maps, sensors, _, _ = data_dirs()
    return NuPlanScenarioBuilder(data_root=str(db_dir), map_root=str(maps), sensor_root=str(sensors),
                                 db_files=db_files or sorted(str(p) for p in db_dir.glob("*.db")),
                                 map_version="nuplan-maps-v1.0", scenario_mapping=challenge_mapping(),
                                 vehicle_parameters=get_pacifica_parameters(), verbose=False)


def scenario_filter(tokens: Optional[Sequence[Tuple[str, str]]] = None, types=None, limit=None, log_names=None,
                    timestamp_threshold_s=None):
    from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
    return ScenarioFilter(scenario_types=types, scenario_tokens=list(tokens) if tokens else None,
                          log_names=log_names, map_names=None, num_scenarios_per_type=None,
                          limit_total_scenarios=limit, timestamp_threshold_s=timestamp_threshold_s,
                          ego_displacement_minimum_m=None, expand_scenarios=False, remove_invalid_goals=True,
                          shuffle=False)


def load_scenarios(tokens=None, **kw):
    from nuplan.planning.utils.multithreading.worker_sequential import Sequential
    db_files = None
    if tokens:
        # devkit's ScenarioFilter.scenario_tokens takes token strings (its docstring says (log, token) pairs,
        # but nuplan_scenario_queries.get_scenarios_from_db calls bytearray.fromhex on each entry)
        db_dir = data_dirs()[0]
        db_files = sorted({str(db_dir / f"{log}.db") for log, _ in tokens})
        kw.setdefault("log_names", sorted({log for log, _ in tokens}))
        tokens = [tok for _, tok in tokens]
    return builder(db_files).get_scenarios(scenario_filter(tokens, **kw), Sequential())


def load_scenario(token_arg: str):
    log, tok = token_arg.split(":")
    scs = load_scenarios([(log, tok)])
    if not scs:
        raise RuntimeError(f"scenario {token_arg} not found in {data_dirs()[0]}")
    return scs[0]
