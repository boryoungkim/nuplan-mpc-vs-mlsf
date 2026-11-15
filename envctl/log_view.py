"""Log view for pred2plan: past-only tracks as placeholders at iteration 0 (fix for the observation-delay crash).

pred2plan (simulation/modular_planner.py:97 -> converter.convert_and_cache_scenario -> scenarionet extract_traffic)
builds its track table from scenario.get_tracked_objects_at_iteration(i) for i = 0 .. end, i.e. only tracks that exist
at or after t = 0. With an added observation delay of k steps, the planner's current observation at the first steps
comes from before t = 0 and can contain a vehicle that left the log before t = 0. pred2plan then looks that track up
(converter.nuplan_to_predictor: list(tracks).index(obj_num)) and raises ValueError at the first step (v1: 4 runs).

This wrapper adds, to the log view at iteration 0 only, every track that appears in the scenario's past
(get_past_tracked_objects over `past_horizon_s`) but not at iteration 0, as a placeholder at its last past state.
  - Only the planner's scenario argument is wrapped (MPC only). The world observation, the history pre-fill, the
    metrics and PC-Diffuser keep the original scenario, so the simulated world is unchanged.
  - pred2plan uses the table for track ids and replaces the past part with the observed history; its ConstVel
    predictor uses the observed velocity (predictor/models/constvel/constvel.py), so the placeholder state carries no
    future information.
  - Without added delay the planner never observes these tracks at the current step, so outputs are unchanged
    (regression check: protocol/v3/CHECKS_v3.md).
"""
from __future__ import annotations

from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.common.actor_state.tracked_objects import TrackedObjects


class PastTracksLogView:
    def __init__(self, scenario, past_horizon_s: float = 3.0):
        self._s = scenario
        self._horizon = past_horizon_s
        self._extra = None
        self.added_tokens = []

    def __getattr__(self, item):
        if item == "_s" or item.startswith("__"):
            raise AttributeError(item)
        return getattr(self._s, item)

    def _past_only(self):
        if self._extra is None:
            now = {o.track_token for o in self._s.get_tracked_objects_at_iteration(0).tracked_objects.tracked_objects}
            last = {}
            n = int(round(self._horizon / self._s.database_interval))
            for det in self._s.get_past_tracked_objects(0, self._horizon, n):
                for o in det.tracked_objects.tracked_objects:
                    if o.track_token not in now:
                        last[o.track_token] = o          # time order: keeps the latest past state
            self._extra = list(last.values())
            self.added_tokens = sorted(last)
        return self._extra

    def get_tracked_objects_at_iteration(self, iteration: int, future_trajectory_sampling=None) -> DetectionsTracks:
        base = self._s.get_tracked_objects_at_iteration(iteration, future_trajectory_sampling)
        if iteration != 0:
            return base
        return DetectionsTracks(TrackedObjects(list(base.tracked_objects.tracked_objects) + self._past_only()))
