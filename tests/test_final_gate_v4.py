"""Rules of scripts/final_gate_v4.py on synthetic episodes (no planner runs)."""
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "scripts")]
import final_gate_v4 as g  # noqa: E402


def m(col=0, cmf=0, drv=0, ab=0, prog=0.5, fail=0):
    return dict(col=col, cmf=cmf, drv=drv, ab=ab, prog=prog, fail=fail, status="ok")


def ep(event, K, P, traffic="reactive"):
    return dict(event=event, level=None if event == "none" else "L1", traffic=traffic, env="기준", cell=f"{event}_{traffic}",
                K=K, P=P)


def full(rows_extra=()):
    eps = [ep(e, m(), m()) for e in ("S1", "S2", "S3", "S4", "S5", "none")] + list(rows_extra)
    return g.gate(eps)


def test_all_equal_zero_passes():
    assert full()["verdict"] == "PASS"


def test_collision_equal_nonzero_fails():
    res = full([ep("S1", m(col=1), m(col=1))])
    assert res["verdict"] == "FAIL" and "S1 책임 충돌" in res["failed_items"]


def test_collision_lower_passes():
    res = full([ep("S2", m(), m(col=1))])
    assert res["rows"]["S2"]["pass"]["col"] and res["verdict"] == "PASS"


def test_progress_equal_passes_lower_fails():
    assert full([ep("S3", m(prog=0.4), m(prog=0.4))])["verdict"] == "PASS"
    assert "S3 평균 진행률" in full([ep("S3", m(prog=0.39), m(prog=0.4))])["failed_items"]


def test_comfort_equal_passes_more_fails():
    assert full([ep("S4", m(cmf=1), m(cmf=1))])["verdict"] == "PASS"
    assert "S4 승차감 위반" in full([ep("S4", m(cmf=1), m())])["failed_items"]


def test_s6_judged_and_nonreactive_not():
    assert "S6 책임 충돌" in full([ep("none", m(col=1), m())])["failed_items"]
    assert full([ep("none", m(col=1), m(), traffic="nonreactive")])["verdict"] == "PASS"


def test_kmpc_planner_failure_fails_even_if_metrics_pass():
    res = full([ep("S5", g.metrics("planner_exception"), g.metrics("planner_exception"))])
    assert res["kmpc_planner_fail"] == 1 and any("실행 실패" in x for x in res["failed_items"])


def test_missing_over_5pct_is_inconclusive():
    eps = [ep(e, m(), m()) for e in ("S1", "S2", "S3", "S4", "S5", "none")]
    eps += [ep("S5", m(), m()) for _ in range(18)] + [ep("S5", None, m())]   # S5: 1 of 20 missing = 5 % -> fine
    assert g.gate(eps)["verdict"] == "PASS"
    eps.append(ep("S5", m(), None))                                           # 2 of 21 > 5 %
    res = g.gate(eps)
    assert res["verdict"] == "INCONCLUSIVE" and "S5" in res["inconclusive_rows"]


def test_runner_error_is_missing_not_failure():
    assert g.metrics("runner_error") is None
