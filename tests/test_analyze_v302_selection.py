"""Synthetic checks of the v3.0.2 selection rule (scripts/analyze_v302.py select_v302): one cell per event, every
event with a candidate, no cap; thresholds, tracks and the interpretability rule as in v3."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import analyze_v302 as a302  # noqa: E402

Q = {"a": {"qualified": True}, "b": {"qualified": True}}


def row(cell, event, net, mpc_fail=None, prog=None, interp=True, level="L1"):
    r = {"cell": cell, "condition": {"event": event, "level": level}, "interpretable": interp, "n_logs": 20,
         "collision": {"net": net, "mpc_fail_logs": net if mpc_fail is None else mpc_fail, "mpc_only": []}}
    if prog is not None:
        r["progress"] = {"net": prog[0], "mpc_stuck_logs": prog[1], "mpc_stuck_mlsf_complete": []}
    return r


def picks(v):
    return [(s["cell"], s["track"]) for s in v["selected"]]


def test_one_cell_per_event_all_events_ranked_no_cap():
    rows = [row(0, "S1", 19), row(1, "S1", 19), row(2, "S1", 19), row(3, "S1", 19),     # 4-way tie inside S1
            row(8, "S2", 14), row(9, "S2", 13), row(18, "S3", 4), row(28, "S4", 16), row(39, "S5", 7),
            row(36, "S5", 2)]                                                             # below threshold
    v = a302.select_v302(rows, list(range(40)), Q)
    assert v["status"] == "selected"
    assert picks(v) == [(0, "collision"), (28, "collision"), (8, "collision"), (39, "collision"), (18, "collision")]
    assert v["selected"][0]["ties_in_event"] == 4


def test_thresholds_interpretability_and_non_selection_cells():
    rows = [row(0, "S1", 5, mpc_fail=2),            # MPC failure logs < 3 -> not a candidate
            row(1, "S1", 2),                          # net < 3
            row(4, "S2", 9, interp=False),            # not interpretable
            row(44, "S3", 9)]                         # not a selection cell (nonreactive reference)
    v = a302.select_v302(rows, list(range(40)), Q)
    assert v["status"].startswith("no vulnerable") and v["selected"] == []


def test_progress_candidate_competes_inside_its_event():
    rows = [row(24, "S4", 4, prog=(6, 7)), row(28, "S4", 5), row(16, "S3", 0, prog=(3, 3))]
    v = a302.select_v302(rows, list(range(40)), Q)
    # S4: progress net 6 at cell 24 beats collision net 5 at cell 28; S3: progress net 3 qualifies
    assert picks(v) == [(24, "progress"), (16, "progress")]


def test_collision_before_progress_on_equal_net_and_not_interpreted_without_qualification():
    rows = [row(24, "S4", 6, prog=(6, 8))]
    v = a302.select_v302(rows, list(range(40)), Q)
    assert picks(v) == [(24, "collision")]
    v2 = a302.select_v302(rows, list(range(40)), {"a": {"qualified": False}, "b": {"qualified": True}})
    assert v2["selected"] == [] and v2["status"].startswith("inconclusive") and v2["would_select"]
