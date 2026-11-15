"""v3 metrics: nuPlan's own closed-loop metrics (envctl.nuplan_metrics.compute, unchanged) plus
  - first at-fault collision: timestamp and step, read from nuPlan's EgoAtFaultCollisionStatistics object
    (timestamps_at_fault_collisions) after the engine ran
  - progress_until_first_at_fault: nuPlan's ego_progress_along_expert_route metric recomputed on the evaluation history
    truncated at the first at-fault collision (expert progress over the whole scenario stays the denominator); equal
    to the nuPlan value when there is no at-fault collision. Movement after a collision does not count as progress
    (nuPlan keeps simulating after collisions).
"""
from __future__ import annotations

import copy
from typing import Dict

from envctl.nuplan_metrics import _metric_cfg


def compute_v3(sim, scenario, planner_name: str, reactive: bool, out_dir: str) -> Dict:
    from nuplan.planning.script.builders.metric_builder import build_metrics_engines
    from omegaconf import OmegaConf
    from envctl import nuplan_metrics
    base = nuplan_metrics.compute(sim, scenario, planner_name, reactive=reactive, out_dir=out_dir)
    # second engine instance to read the metric objects (compute() above keeps its engine local)
    groups, _ = _metric_cfg(reactive)
    cfg = OmegaConf.create({"output_dir": out_dir, "metric_dir": "metrics", "selected_simulation_metrics": None,
                            "simulation_metric": groups})
    engine = build_metrics_engines(cfg, [scenario])[scenario.scenario_type]
    engine.compute_metric_results(history=sim.history, scenario=scenario)
    by_name = {m.name: m for m in engine.metrics}
    col = by_name["no_ego_at_fault_collisions"]
    ts = sorted(col.timestamps_at_fault_collisions)
    first_step = None
    if ts:
        times = [s.ego_state.time_point.time_us for s in sim.history.data]
        first_step = times.index(ts[0]) if ts[0] in times else min(range(len(times)), key=lambda i: abs(times[i] - ts[0]))
    prog_full = base["metric_scores"].get("ego_progress_along_expert_route")
    stats_full = dict(base["statistics"].get("ego_progress_along_expert_route", {}))
    prog_trunc, stats_trunc = prog_full, stats_full
    if first_step is not None:
        h2 = copy.copy(sim.history)
        h2.data = sim.history.data[: first_step + 1]
        pm = by_name["ego_progress_along_expert_route"]
        res = pm.compute(h2, scenario)
        prog_trunc = res[0].metric_score if res else None
        stats_trunc = {st.name: st.value for st in res[0].statistics} if res else {}
    # the denominator (expert progress along the expert route) depends on the scenario only; both computations report it
    base["v3"] = {"first_at_fault_timestamp_us": ts[0] if ts else None, "first_at_fault_step": first_step,
                  "n_at_fault_timestamps": len(ts), "progress_until_first_at_fault": prog_trunc,
                  "progress_nuplan": prog_full, "progress_stats_full": stats_full, "progress_stats_truncated": stats_trunc}
    return base
