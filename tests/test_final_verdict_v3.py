"""Synthetic checks of the v3 final verdict code (scripts/final_verdict_v3.py). No nuPlan data.

Expected outcomes are derived independently in each test (closed forms, a brute-force score search for Tango, or a
normal approximation for the bootstrap) and compared with the code's outcome. The cases requested in the review:
identical outcomes, a few failures on one side, mixed discordant pairs, degenerate bootstrap (all log differences 0),
missing episodes, Tango / bootstrap straddling the limit; plus the sign test, the progress track and no-harm."""
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import final_verdict_v3 as fv  # noqa: E402

Z = fv.Z


def ep(log, cell, planner, fail=False, passed=None, progress=1.0, bundle="B", missing=False, **kw):
    return dict({"bundle": bundle, "log": log, "cell": cell, "planner": planner, "missing": missing, "fail": fail,
                 "pass": passed, "progress": progress, "comfort_viol": False, "drivable_viol": False,
                 "abnormal_stop": False}, **kw)


def brute_tango_upper(b, c, n):
    """Independent check: scan d on a fine grid, Z(d) from the restricted MLE found by maximising the likelihood
    numerically (not the closed-form root used in the code)."""
    dhat = (b - c) / n
    m = n - b - c

    def p21_numeric(d):
        lo, hi = max(0.0, -d) + 1e-12, (1 - d) / 2 - 1e-12
        best, arg = -math.inf, lo
        for k in range(4001):
            p = lo + (hi - lo) * k / 4000
            ll = (b * math.log(p + d) if b else 0) + (c * math.log(p) if c else 0) + (m * math.log(1 - 2 * p - d) if m else 0)
            if ll > best:
                best, arg = ll, p
        return arg
    d = dhat
    while d < 1:
        p21 = p21_numeric(d)
        var = (2 * p21 + d - d * d) / n
        if var > 0 and (dhat - d) / math.sqrt(var) <= -Z:
            return d
        d += 0.0005
    return 1.0


# ---------------------------------------------------------------- Tango bound
def test_tango_zero_discordance_closed_form_and_min_pairs():
    for n in (20, 40, 51, 52, 60, 120):
        assert fv.tango_upper(0, 0, n) == pytest.approx(Z * Z / (n + Z * Z), abs=1e-9)
    assert fv.min_pairs_zero_discordance() == 52          # z^2 / (n + z^2) <= 0.05  <=>  n >= 51.4


@pytest.mark.parametrize("b,c,n", [(2, 0, 60), (3, 3, 100), (8, 0, 400), (5, 1, 80), (0, 4, 50)])
def test_tango_matches_bruteforce(b, c, n):
    assert fv.tango_upper(b, c, n) == pytest.approx(brute_tango_upper(b, c, n), abs=0.002)


# ---------------------------------------------------------------- requested cases (non-inferiority vs ML+SF)
def ni_case(n_logs, n_cells, plus_fail=(), mlsf_fail=(), missing=()):
    eps = []
    for i in range(n_logs):
        for c in range(n_cells):
            eps.append(ep(f"L{i}", c, "mpc_plus", fail=(i, c) in plus_fail, missing=(i, c, "mpc_plus") in missing))
            eps.append(ep(f"L{i}", c, "mlsf", fail=(i, c) in mlsf_fail, missing=(i, c, "mlsf") in missing))
    idx = fv._index(eps)
    return fv.noninferiority_vs_mlsf(idx, [f"L{i}" for i in range(n_logs)], list(range(n_cells)), b=4000)


def test_identical_outcomes_40_pairs_inconclusive_60_pairs_pass():
    # identical results: b = c = 0. Tango = z^2/(n+z^2): 0.0634 (n=40) > 0.05, 0.0431 (n=60) <= 0.05.
    # Bootstrap of all-zero log differences is degenerate at 0 (<= 0.05). Rule: straddle -> inconclusive.
    r40 = ni_case(20, 2)
    assert r40["boot_upper"] == 0.0 and r40["tango_upper"] > 0.05 and r40["result"] == "inconclusive"
    r60 = ni_case(30, 2)
    assert r60["tango_upper"] <= 0.05 and r60["result"] == "pass"


def test_degenerate_bootstrap_with_concordant_failures():
    # both fail in the same 6 pairs: every log difference is 0, bootstrap degenerate; Tango uses b = c = 0
    both = {(i, 0) for i in range(6)}
    r = ni_case(30, 2, plus_fail=both, mlsf_fail=both)
    assert r["b"] == 0 and r["c"] == 0 and r["boot_upper"] == 0.0
    assert r["tango_upper"] == pytest.approx(Z * Z / (60 + Z * Z)) and r["result"] == "pass"


def test_few_failures_one_side_fails():
    # MPC+ fails in 2 of 60 pairs, ML+SF none: delta_hat = 0.033; Tango upper (brute force) ~ 0.115 > 0.05;
    # bootstrap: 2 logs with +0.5 among 30 -> mean 0.033, 95 % quantile >= 0.05 -> both above -> fail
    r = ni_case(30, 2, plus_fail={(0, 0), (1, 0)})
    assert r["tango_upper"] == pytest.approx(brute_tango_upper(2, 0, 60), abs=0.002)
    assert r["tango_upper"] > 0.05 and r["boot_upper"] > 0.05 and r["result"] == "fail"


def test_mixed_discordance_balanced_passes():
    # 3 pairs worse, 3 better among 100 (50 logs x 2): delta_hat 0. Normal approx: Tango ~ 1.645*sqrt(6)/100 = 0.040;
    # bootstrap se = sqrt(6*0.25/50)/sqrt(50) = 0.0245 -> 95 % ~ 0.040. Both <= 0.05 -> pass
    r = ni_case(50, 2, plus_fail={(0, 0), (1, 0), (2, 0)}, mlsf_fail={(3, 0), (4, 0), (5, 0)})
    assert r["delta_hat"] == 0 and r["tango_upper"] <= 0.05 and r["boot_upper"] <= 0.05 and r["result"] == "pass"


def test_tango_and_bootstrap_straddle_inconclusive():
    # 20 logs x 20 cells = 400 pairs; MPC+ fails in 8 cells of ONE log only. Tango (episode pairs) ~ 0.035 <= 0.05;
    # log bootstrap: one log at +0.4, P(drawn >= 3 times) ~ 0.075 -> 95 % quantile = 0.06 > 0.05 -> straddle
    r = ni_case(20, 20, plus_fail={(0, c) for c in range(8)})
    assert r["tango_upper"] <= 0.05 < r["boot_upper"] and r["result"] == "inconclusive"


def test_missing_rules():
    base = dict(n_logs=30, n_cells=2)
    # the missing share counts every registered episode of the test (both planners): 7 of 120 = 5.8 % > 5 %
    miss = {(i, 0, "mpc_plus") for i in range(7)}
    r = ni_case(**base, missing=miss)
    assert r["result"] == "inconclusive" and "> 5 %" in r["why"]
    # 6 of 120 = 5.0 % is not above 5 %: the worst-case check decides (here it changes the outcome)
    r6 = ni_case(**base, missing={(i, 0, "mpc_plus") for i in range(6)})
    assert r6["result"] == "inconclusive" and "worst-case" in r6["why"]
    # 2 missing MPC+ episodes (1.7 %): complete pairs 58 with b=c=0 -> Tango 0.0446 pass; worst case b=2 of 60 -> fail
    miss2 = {(0, 0, "mpc_plus"), (1, 0, "mpc_plus")}
    r = ni_case(**base, missing=miss2)
    assert r["worst_case"]["result"] == "fail" and r["result"] == "inconclusive"
    # 2 missing ML+SF episodes: worst case sets them to "no failure" -> unchanged pass
    miss3 = {(0, 0, "mlsf"), (1, 0, "mlsf")}
    r3 = ni_case(**base, missing=miss3)
    assert r3["result"] == "pass" and r3["worst_case"]["result"] == "pass"


# ---------------------------------------------------------------- superiority (sign test) and information rules
def sup_case(n_logs, mpc_fail_logs, plus_fail_logs):
    eps = []
    for i in range(n_logs):
        eps.append(ep(f"L{i}", 0, "mpc", fail=i in mpc_fail_logs))
        eps.append(ep(f"L{i}", 0, "mpc_plus", fail=i in plus_fail_logs))
    return fv.superiority_collision(fv._index(eps), [f"L{i}" for i in range(n_logs)], [0])


def test_sign_test_cases():
    # 5 improvements, 0 worsenings: p = 0.5^5 = 0.031 -> pass
    r = sup_case(20, set(range(5)), set())
    assert r["p"] == pytest.approx(1 / 32) and r["result"] == "pass"
    # 4 improvements only: informative logs 4 < 5 -> inconclusive (also MPC failure logs 4 < 5)
    assert sup_case(20, set(range(4)), set())["result"] == "inconclusive"
    # 6 improvements, 4 worsenings: p = P(X >= 6 | 10) = 0.377 -> fail
    r = sup_case(20, set(range(6)), set(range(6, 10)))
    assert r["p"] == pytest.approx(sum(math.comb(10, k) for k in range(6, 11)) / 1024) and r["result"] == "fail"


def test_progress_track_collision_never_counts_as_stuck_reduction():
    eps = []
    for i in range(10):
        # original MPC stuck in 8 logs; MPC+ "escapes" 6 of them by colliding, completes 0 -> no improvement
        om = "stuck" if i < 8 else "complete"
        op = "collision" if i < 6 else om
        eps.append(ep(f"L{i}", 0, "mpc", passed=om))
        eps.append(ep(f"L{i}", 0, "mpc_plus", passed=op, fail=op == "collision"))
    r = fv.superiority_progress(fv._index(eps), [f"L{i}" for i in range(10)], [0])
    assert r["improve"] == 0 and r["worse"] == 6 and r["result"] == "fail"
    # 6 real completions among 8 stuck logs -> improvements 6, p = 1/64 -> pass
    eps2 = []
    for i in range(10):
        om = "stuck" if i < 8 else "complete"
        op = "complete" if i < 6 else om
        eps2 += [ep(f"L{i}", 0, "mpc", passed=om), ep(f"L{i}", 0, "mpc_plus", passed=op)]
    r2 = fv.superiority_progress(fv._index(eps2), [f"L{i}" for i in range(10)], [0])
    assert r2["improve"] == 6 and r2["result"] == "pass"
    # original MPC stuck in only 4 logs -> inconclusive (not reproduced)
    eps3 = []
    for i in range(10):
        om = "stuck" if i < 4 else "complete"
        eps3 += [ep(f"L{i}", 0, "mpc", passed=om), ep(f"L{i}", 0, "mpc_plus", passed="complete")]
    assert fv.superiority_progress(fv._index(eps3), [f"L{i}" for i in range(10)], [0])["result"] == "inconclusive"


def test_no_harm_detects_three_log_net_worsening():
    eps = []
    for i in range(20):
        eps += [ep(f"L{i}", 7, "mpc", bundle="A", fail=False), ep(f"L{i}", 7, "mpc_plus", bundle="A", fail=i < 3)]
    assert fv.no_harm(fv._index(eps), [f"L{i}" for i in range(20)], 7)["result"] == "fail"
    eps2 = [e if not (e["planner"] == "mpc_plus" and e["log"] == "L2") else dict(e, fail=False) for e in eps]
    assert fv.no_harm(fv._index(eps2), [f"L{i}" for i in range(20)], 7)["result"] == "pass"


def test_progress_nonworsening_identical_is_pass():
    eps = []
    for i in range(20):
        for c in range(3):
            eps += [ep(f"L{i}", c, "mpc", bundle="A", progress=0.7), ep(f"L{i}", c, "mpc_plus", bundle="A", progress=0.7)]
    r = fv.nonworsening(fv._index(eps), [f"L{i}" for i in range(20)], [0, 1, 2], "progress", b=2000)
    assert r["boot_lower"] == 0.0 and r["result"] == "pass"


def test_overall_verdict_success_and_failure():
    logs_a = [f"L{i}" for i in range(20)]
    logs_b = [f"L{i}" for i in range(60)]
    eps = []
    for i, log in enumerate(logs_b):                       # bundle B, selected collision cell 5
        eps += [ep(log, 5, "mpc", fail=i < 12), ep(log, 5, "mpc_plus", fail=False), ep(log, 5, "mlsf", fail=False)]
    for log in logs_a:                                     # bundle A, cells 0..5, identical behaviour
        for c in range(6):
            for p in ("mpc", "mpc_plus"):
                eps.append(ep(log, c, p, bundle="A", progress=0.8, passed="complete" if c >= 2 else None))
    plan = {"selected": [{"cell": 5, "track": "collision"}], "logs_A": logs_a, "logs_B": logs_b,
            "cells_A": [0, 1, 2, 3, 4, 5], "cells_S3S5_A": [2, 3, 4, 5]}
    v = fv.final_verdict(eps, plan, b=2000)
    # A binary metrics: identical, 120 pairs -> Tango 0.022; stuck on S3-S5 cells: 80 pairs -> 0.033 <= 0.05;
    # bootstrap 0 -> pass. B: 12 improvements, p = 0.5^12; NI: b = c = 0 with 60 pairs -> 0.043 -> pass.
    # (With only 2 S3-S5 cells x 20 logs = 40 pairs the stuck bound would be 0.063 -> inconclusive, as designed.)
    assert v["verdict"] == "success", {k: c["result"] for k, c in v["components"].items()}
    eps_bad = [dict(e, fail=True) if e["bundle"] == "A" and e["planner"] == "mpc_plus" and e["cell"] == 1 and e["log"] in logs_a[:3] else e for e in eps]
    assert fv.final_verdict(eps_bad, plan, b=2000)["verdict"] == "failure"
    assert fv.final_verdict(eps, dict(plan, baselines_qualified=False))["verdict"] == "inconclusive"


def test_bundle_a_stuck_with_40_pairs_is_inconclusive_by_design():
    eps = []
    for i in range(20):
        for c in (2, 3):
            eps += [ep(f"L{i}", c, "mpc", bundle="A", passed="complete"), ep(f"L{i}", c, "mpc_plus", bundle="A", passed="complete")]
    r = fv.nonworsening(fv._index(eps), [f"L{i}" for i in range(20)], [2, 3], "stuck", b=2000)
    assert r["tango_upper"] == pytest.approx(Z * Z / (40 + Z * Z)) and r["result"] == "inconclusive"


# --------------------------------------------------------------------- v3.0.2: bundle-A stuck pairs
def _stuck_eps(pairs_per_log):
    """pairs_per_log: list over cells of (mpc class, mpc_plus class), the same for 20 logs."""
    eps = []
    for i in range(20):
        for c, (om, op) in enumerate(pairs_per_log):
            eps += [ep(f"L{i}", c, "mpc", bundle="A", passed=om, fail=om == "collision"),
                    ep(f"L{i}", c, "mpc_plus", bundle="A", passed=op, fail=op == "collision")]
    return fv._index(eps), [f"L{i}" for i in range(20)], list(range(len(pairs_per_log)))


def test_stuck_v302_mpc_collision_turned_into_stop_is_not_a_worsening():
    # 8 cells: in 3 the original MPC collides and MPC+ stops behind the obstacle; in 5 both complete.
    # v3/v3.0.1 ("all"): stuck rises by 3/8 = 0.375 > 0.05 -> fail, although MPC+ only replaced collisions by stops.
    # v3.0.2: the 60 collision pairs are left to the collision criteria; 100 complete pairs, no change -> pass
    # (Tango z^2/(100+z^2) = 0.026, bootstrap 0).
    idx, logs, cells = _stuck_eps([("collision", "stuck")] * 3 + [("complete", "complete")] * 5)
    old = fv.nonworsening(idx, logs, cells, "stuck", b=2000, stuck_pairs="all")
    new = fv.nonworsening(idx, logs, cells, "stuck", b=2000)
    assert old["result"] == "fail" and old["delta_hat"] == pytest.approx(3 / 8)
    assert new["result"] == "pass" and new["n_pairs"] == 100 and new["b"] == 0 and new["c"] == 0


def test_stuck_v302_mpcplus_collision_is_not_a_stuck_reduction():
    # 8 cells: in 1 the original MPC is stuck and MPC+ collides; in 1 MPC completes and MPC+ gets stuck; 6 both complete.
    # "all": the collision hides the new stuck case (b = c = 20, delta 0) -> not a fail.
    # v3.0.2: 140 non-collision pairs, MPC+ stuck where MPC completed in 20 -> delta 0.14 -> fail.
    idx, logs, cells = _stuck_eps([("stuck", "collision"), ("complete", "stuck")] + [("complete", "complete")] * 6)
    old = fv.nonworsening(idx, logs, cells, "stuck", b=2000, stuck_pairs="all")
    new = fv.nonworsening(idx, logs, cells, "stuck", b=2000)
    assert old["delta_hat"] == 0 and old["result"] != "fail"
    assert new["result"] == "fail" and new["n_pairs"] == 140 and new["b"] == 20 and new["c"] == 0


def test_stuck_v302_worst_case_imputation_is_stuck_for_mpc_plus():
    # 2 missing MPC+ episodes among 160 pairs (1.25 % <= 5 %): complete pairs pass; imputing them as MPC+ stuck
    # (worst case for this metric) must still be evaluated, not dropped as a "collision".
    idx_eps = []
    for i in range(20):
        for c in range(8):
            miss = (i < 2 and c == 0)
            idx_eps += [ep(f"L{i}", c, "mpc", bundle="A", passed="complete"),
                        ep(f"L{i}", c, "mpc_plus", bundle="A", passed=None if miss else "complete", missing=miss)]
    r = fv.nonworsening(fv._index(idx_eps), [f"L{i}" for i in range(20)], list(range(8)), "stuck", b=2000)
    assert r["missing_share"] == pytest.approx(2 / 320)
    assert r["n_pairs"] == 158 and r["result"] == "pass"


def test_stuck_pairs_argument_checked():
    idx, logs, cells = _stuck_eps([("complete", "complete")])
    with pytest.raises(ValueError):
        fv.nonworsening(idx, logs, cells, "stuck", stuck_pairs="some")
