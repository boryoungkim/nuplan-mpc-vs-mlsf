"""Abnormal-stop rule on synthetic arrays."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from envctl.abnormal_stop import _lead_present, abnormal_stop_from_arrays  # noqa: E402

T = [i * 0.1 for i in range(100)]


def test_long_stop_without_reason_is_abnormal():
    v = [5.0] * 20 + [0.0] * 40 + [5.0] * 40
    r = abnormal_stop_from_arrays(T, v, [5.0] * 100, [False] * 100)
    assert r["abnormal_stop"] and r["longest_qualifying_s"] == 4.0


def test_short_stop_is_not_abnormal():
    v = [5.0] * 20 + [0.0] * 29 + [5.0] * 51
    assert not abnormal_stop_from_arrays(T, v, [5.0] * 100, [False] * 100)["abnormal_stop"]


def test_lead_vehicle_or_stopped_expert_excuses_the_stop():
    v = [0.0] * 100
    assert not abnormal_stop_from_arrays(T, v, [5.0] * 100, [True] * 100)["abnormal_stop"]
    assert not abnormal_stop_from_arrays(T, v, [0.0] * 100, [False] * 100)["abnormal_stop"]
    # an interruption of the reason splits the run: 25 + 25 steps, neither reaches 3 s
    lead = [False] * 25 + [True] * 50 + [False] * 25
    assert not abnormal_stop_from_arrays(T, v, [5.0] * 100, lead)["abnormal_stop"]


def test_lead_box_geometry():
    ego = (0.0, 0.0, 0.0)
    assert _lead_present(ego, 2.0, [(20.0, 1.0)])
    assert not _lead_present(ego, 2.0, [(20.0, 3.0)])     # adjacent lane
    assert not _lead_present(ego, 2.0, [(-5.0, 0.0)])     # behind
    assert not _lead_present(ego, 2.0, [(33.0, 0.0)])     # beyond 30 m from the front bumper
