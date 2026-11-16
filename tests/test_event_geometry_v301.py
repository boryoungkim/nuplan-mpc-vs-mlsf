"""v3.0.1 adjacent-lane geometry (envctl/events_v3.py adj_policy): valid interval, bit-identical behaviour inside it,
no jump where the adjacent-lane profile breaks (the v3 vuln_search bug, out/formal_v3/INCIDENT_v3_event_geometry.md)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from envctl.events_v3 import ADJ_BAND_M, EVENTS, adjacent_valid_interval  # noqa: E402
from test_events_v3 import FRONT, REAR, drive, lanes  # noqa: E402

S2 = {"rel_v_mps": 3.5, "t_lc_s": 3.7, "ttc_end_s": 1.5, "gap0_extra_m": 10.0, "brake_decel": 2.0, "brake_s": 1.5}
S3 = {"thw_s": 2.0, "dist_b_m": 70.0, "ttc_reveal_s": 3.0, "t_lc_s": 3.7}


def broken(s_break, jump=180.0):
    """ego lane x = -200..900 (s = x + 200); adjacent offset 3.5 m up to s_break, then the projection jumps."""
    ego, _, _ = lanes()
    sg = np.arange(0.0, 1100.0, 1.0)
    dg = np.where(sg < s_break, 3.5, jump)
    return ego, sg, dg


def ev(kind, params, geo, policy):
    ego, sg, dg = geo
    return EVENTS[kind](params, ego, sg, dg, FRONT, REAR, adj_policy=policy)


def max_abs_d(e, token):
    return max(abs(row[token][1]) for row in e.trace)


def test_valid_interval_contiguous_run_side_and_none():
    sg = np.arange(0.0, 300.0, 1.0)
    dg = np.where(sg < 200, 3.5, 150.0)
    assert adjacent_valid_interval(sg, dg, 50.0) == (0.0, 199.0)
    assert adjacent_valid_interval(sg, -dg, 50.0) == (0.0, 199.0)            # right side: negative offsets
    dg2 = dg.copy(); dg2[:10] = -3.5                                         # other side before s = 10
    assert adjacent_valid_interval(sg, dg2, 50.0) == (10.0, 199.0)
    assert adjacent_valid_interval(sg, dg, 250.0) is None                    # reference point itself not valid
    assert adjacent_valid_interval(sg, dg, 400.0) is None                    # outside the grid
    assert ADJ_BAND_M == (2.0, 5.5)


def test_policy_argument_checked():
    with pytest.raises(ValueError):
        ev("S2", S2, lanes(), "v4")


@pytest.mark.parametrize("kind,params,token", [("S2", S2, "event_s2_cutin"), ("S3", S3, "event_s3_lead")])
def test_identical_when_adjacent_lane_is_valid(kind, params, token):
    a, b = ev(kind, params, lanes(), "v3"), ev(kind, params, lanes(), "v301")
    drive(a), drive(b)
    assert a.trace == b.trace                                                # bit-identical stimulus
    assert b.rec["adj_clamp_first_t"] is None
    ra, rb = a.record(), b.record()
    for k in ("adj_policy", "adj_valid_interval", "adj_band_m", "adj_clamp_first_t"):
        rb.pop(k, None)
    assert ra == rb


def test_s2_v3_jumps_v301_keeps_offset_and_still_cuts_in():
    old, new = ev("S2", S2, broken(240.0), "v3"), ev("S2", S2, broken(240.0), "v301")
    drive(old), drive(new)
    assert old.vehs[0].s0 < 240.0                                            # starts inside the valid part
    assert max_abs_d(old, "event_s2_cutin") > 100.0                         # the v3 bug: jump with the profile
    assert max_abs_d(new, "event_s2_cutin") <= 3.5 + 1e-9                    # v301: never beyond the boundary offset
    assert new.rec["adj_clamp_first_t"] is not None and new.rec["adj_valid_interval"][1] == 239.0
    assert new.rec.get("t_lc_end") is not None and new.vehs[0].d == 0.0      # the cut-in still completes


def test_s3_v3_jumps_after_reveal_v301_keeps_offset():
    old, new = ev("S3", S3, broken(290.0), "v3"), ev("S3", S3, broken(290.0), "v301")
    drive(old), drive(new)
    assert new.rec.get("t_reveal") is not None and old.rec["t_reveal"] == new.rec["t_reveal"]
    assert max_abs_d(old, "event_s3_lead") > 100.0
    assert max_abs_d(new, "event_s3_lead") <= 3.5 + 1e-9
    assert new.rec["adj_clamp_first_t"] is not None


def test_v301_refuses_when_adjacent_lane_invalid_at_ego():
    e = ev("S2", S2, broken(100.0), "v301")                                  # ego front ~ s 203: already broken
    with pytest.raises(ValueError):
        drive(e)
