"""nuPlan's own closed-loop metrics on a finished Simulation (same metric classes and configs as run_simulation).

metric set: config/common/simulation_metric/simulation_closed_loop_{nonreactive,reactive}_agents.yaml
scenario score: WeightedAverageMetricAggregator._compute_scenario_score with the weights / multiplier metrics of
closed_loop_*_weighted_average.yaml, applied to each metric's `metric_score` (same arithmetic, one scenario).
The world history is what nuPlan stores (current world state), never the delayed planner input.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
CFG = ROOT / "third_party/nuplan-devkit/nuplan/planning/script/config"


def _metric_cfg(reactive: bool):
    name = "simulation_closed_loop_reactive_agents" if reactive else "simulation_closed_loop_nonreactive_agents"
    top = OmegaConf.load(CFG / "common/simulation_metric" / f"{name}.yaml")
    groups = {}
    for entry in top["defaults"]:
        for group, items in entry.items():
            merged = {}
            for it in items:
                merged.update(OmegaConf.to_container(OmegaConf.load(CFG / "common/simulation_metric" / group / f"{it}.yaml")))
            groups[group] = merged
    agg_name = "closed_loop_reactive_agents_weighted_average" if reactive else "closed_loop_nonreactive_agents_weighted_average"
    agg_file = next(CFG.rglob(f"{agg_name}.yaml"))
    agg = OmegaConf.to_container(OmegaConf.load(agg_file))[agg_name]
    return groups, agg


def compute(sim, scenario, planner_name: str, reactive: bool = False, out_dir: str = "/tmp") -> Dict:
    from nuplan.planning.script.builders.metric_builder import build_metrics_engines
    groups, agg = _metric_cfg(reactive)
    cfg = OmegaConf.create({"output_dir": out_dir, "metric_dir": "metrics", "selected_simulation_metrics": None,
                            "simulation_metric": groups})
    engine = build_metrics_engines(cfg, [scenario])[scenario.scenario_type]
    results = engine.compute_metric_results(history=sim.history, scenario=scenario)
    per_metric, stats = {}, {}
    for name, lst in results.items():          # key = metric builder name, as in the aggregator weights
        for ms in lst:
            if per_metric.get(name) is None:
                per_metric[name] = ms.metric_score
            stats.setdefault(name, {}).update({s.name: s.value for s in ms.statistics})
    weights, mult = agg["metric_weights"], agg["multiple_metrics"]
    num = den = 0.0
    factor = 1.0
    for k, v in per_metric.items():
        if v is None:
            continue
        if k in mult:
            factor *= v
        else:
            w = weights.get(k, weights.get("default", 1.0))
            num += w * v
            den += w
    score = factor * (num / den if den else 0.0)
    return {"metric_set": "reactive" if reactive else "nonreactive", "scenario_score": score,
            "metric_scores": per_metric, "statistics": stats}
