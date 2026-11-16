"""v3 final-stage verdict (registration verdict.*, final_eval_procedure) and the n_sel rule. Pure functions on episode
records; the same functions are used by the synthetic tests (tests/test_final_verdict_v3.py) and the final analysis.

Episode record (one planner x log x cell, final stage):
    {"bundle": "A"|"B", "log": str, "cell": int, "planner": "mpc_plus"|"mpc"|"mlsf",
     "missing": bool,            # runner error after the registered rerun (planner-side failures are NOT missing)
     "fail": bool,               # at-fault collision or planner-side failure (planner_exception, timeout, invalid output)
     "pass": "complete"|"stuck"|"collision"|None,   # S3-S5 outcome; planner-side failure -> "collision" class F
     "progress": float,          # until the first at-fault collision; planner-side failure -> 0
     "comfort_viol": bool, "drivable_viol": bool, "abnormal_stop": bool}

Statistics (one-sided, alpha = 0.05, analysis unit = log; several cells of one log are NOT independent units):
  sign_test        per-log mean difference over the cells of a track; exact binomial on logs with a non-zero
                   difference (improvements vs worsenings); p <= alpha and mean difference < 0
  tango_upper      Tango (1998) score bound for a paired difference of proportions on episode pairs
                   (delta = rate_X - rate_Y; b = #(X event, Y not), c = #(Y event, X not))
  boot_upper/lower log-cluster bootstrap of the mean of per-log mean differences (B = 10000, fixed seed, percentile)
  bound for a binary metric = the LARGER of tango_upper and boot_upper; pass if both <= limit, fail if both > limit,
  inconclusive if they straddle the limit (G9.5). Continuous progress uses boot_lower only.
Missing: > 5 % of the registered episodes of a test -> inconclusive; otherwise the test is computed on complete pairs and
again with worst-case imputation (MPC+ missing = failure / stuck, comparator missing = success / complete); a changed
outcome -> inconclusive (G1.5).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

ALPHA = 0.05
Z = 1.6448536269514722          # one-sided 95 % normal quantile
DELTA_S = 0.05
TOL = {"progress": -0.05, "comfort_viol": 0.10, "drivable_viol": 0.05, "abnormal_stop": 0.05, "stuck": 0.05}
MIN_INFORMATIVE = 5             # G9.1
MIN_BASELINE_EVENTS = 5         # G6.4 / progress analogue
NO_HARM = 3                     # G8.3
MISSING_MAX = 0.05
BOOT_B = 10000
BOOT_SEED = 20261116


# ----------------------------------------------------------------------------------------------- statistics
def sign_test_p(n_improve: int, n_worse: int) -> float:
    n = n_improve + n_worse
    if n == 0:
        return 1.0
    return sum(math.comb(n, k) for k in range(n_improve, n + 1)) / 2 ** n


def _p21_restricted(b: int, c: int, n: int, d: float) -> float:
    """Restricted MLE of p21 under H0: p12 - p21 = d (Tango 1998)."""
    w = -(b + c) + (2 * n - b + c) * d
    return (-w + math.sqrt(max(w * w + 8 * n * c * d * (1 - d), 0.0))) / (4 * n)


def tango_upper(b: int, c: int, n: int, alpha: float = ALPHA) -> Optional[float]:
    """One-sided (1 - alpha) upper bound of delta = p12 - p21, b = n12, c = n21, n pairs."""
    if n <= 0:
        return None
    z = Z if alpha == ALPHA else _norm_ppf(1 - alpha)
    dhat = (b - c) / n

    def zstat(d):
        p21 = _p21_restricted(b, c, n, d)
        var = (2 * p21 + d - d * d) / n
        return (dhat - d) / math.sqrt(var) if var > 0 else (-math.inf if d > dhat else math.inf)

    lo, hi = dhat, 1.0 - 1e-12
    if zstat(hi) > -z:
        return hi
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if zstat(mid) > -z:
            lo = mid
        else:
            hi = mid
    return hi


def _norm_ppf(q: float) -> float:
    from statistics import NormalDist
    return NormalDist().inv_cdf(q)


def _boot_means(d_logs: List[float], b: int = BOOT_B, seed: int = BOOT_SEED) -> np.ndarray:
    d = np.asarray(d_logs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(b, len(d)))
    return d[idx].mean(axis=1)


def boot_upper(d_logs: List[float], alpha: float = ALPHA, b: int = BOOT_B) -> Optional[float]:
    if not d_logs:
        return None
    return float(np.quantile(_boot_means(d_logs, b), 1 - alpha))


def boot_lower(d_logs: List[float], alpha: float = ALPHA, b: int = BOOT_B) -> Optional[float]:
    if not d_logs:
        return None
    return float(np.quantile(_boot_means(d_logs, b), alpha))


def dual_upper(pairs: List[Tuple[str, bool, bool]], limit: float, b: int = BOOT_B) -> Dict:
    """pairs = [(log, x_event, y_event)] episode pairs; delta = rate_x - rate_y; pass iff both bounds <= limit."""
    n = len(pairs)
    if n == 0:
        return {"result": "inconclusive", "why": "no pairs"}
    bb = sum(1 for _, x, y in pairs if x and not y)
    cc = sum(1 for _, x, y in pairs if y and not x)
    per_log = defaultdict(list)
    for log, x, y in pairs:
        per_log[log].append(float(x) - float(y))
    d_logs = [sum(v) / len(v) for v in per_log.values()]
    t, bt = tango_upper(bb, cc, n), boot_upper(d_logs, b=b)
    if t <= limit and bt <= limit:
        res = "pass"
    elif t > limit and bt > limit:
        res = "fail"
    else:
        res = "inconclusive"
    return {"result": res, "n_pairs": n, "n_logs": len(d_logs), "b": bb, "c": cc, "delta_hat": (bb - cc) / n,
            "tango_upper": t, "boot_upper": bt, "bound": max(t, bt), "limit": limit}


# ----------------------------------------------------------------------------------------------- episode helpers
def _index(eps: Iterable[Dict]) -> Dict[Tuple[str, str, int, str], Dict]:
    return {(e["bundle"], e["log"], e["cell"], e["planner"]): e for e in eps}


def _missing_share(idx, keys) -> float:
    keys = list(keys)
    return sum(1 for k in keys if idx.get(k) is None or idx[k]["missing"]) / max(1, len(keys))


def _val(e: Optional[Dict], field: str, worst: Optional[str]):
    """Value of an episode field; missing episodes -> None, or the worst-case value for role worst='x' (MPC+) /
    'y' (comparator)."""
    if e is not None and not e["missing"]:
        return e[field]
    if worst is None:
        return None
    bad = worst == "x"
    if field in ("fail", "comfort_viol", "drivable_viol", "abnormal_stop"):
        return bad
    if field == "progress":
        return 0.0 if bad else 1.0
    if field == "pass":
        return "collision" if bad else "complete"
    raise KeyError(field)


def _pairs(idx, bundle, logs, cells, x, y, field, worst):
    out = []
    for log in logs:
        for c in cells:
            vx = _val(idx.get((bundle, log, c, x)), field, "x" if worst else None)
            vy = _val(idx.get((bundle, log, c, y)), field, "y" if worst else None)
            if vx is None or vy is None:
                continue
            out.append((log, vx, vy))
    return out


def _with_missing_rule(fn, idx, keys):
    """Run fn(worst=False) and fn(worst=True); apply the missing rules."""
    share = _missing_share(idx, keys)
    a = fn(False)
    if share == 0:
        return dict(a, missing_share=0.0)
    if share > MISSING_MAX:
        return dict(a, result="inconclusive", why=f"missing {share:.1%} > 5 %", missing_share=share)
    w = fn(True)
    if w["result"] != a["result"]:
        return dict(a, result="inconclusive", why="worst-case imputation changes the outcome", worst_case=w,
                    missing_share=share)
    return dict(a, missing_share=share, worst_case=w)


# ----------------------------------------------------------------------------------------------- criteria
def superiority_collision(idx, logs, cells, bundle="B"):
    """G6.1 on a collision-track item set: MPC+ fewer failures than original MPC; G6.4 / G9.1 information rules."""
    keys = [(bundle, l, c, p) for l in logs for c in cells for p in ("mpc_plus", "mpc")]

    def fn(worst):
        per = defaultdict(list)
        mpc_fail_logs = set()
        for log, vp, vm in _pairs(idx, bundle, logs, cells, "mpc_plus", "mpc", "fail", worst):
            per[log].append(float(vp) - float(vm))
            if vm:
                mpc_fail_logs.add(log)
        d = {l: sum(v) / len(v) for l, v in per.items()}
        imp, wor = sum(1 for v in d.values() if v < 0), sum(1 for v in d.values() if v > 0)
        mean = sum(d.values()) / len(d) if d else 0.0
        p = sign_test_p(imp, wor)
        if len(mpc_fail_logs) < MIN_BASELINE_EVENTS:
            res, why = "inconclusive", f"original MPC failure logs {len(mpc_fail_logs)} < 5 (G6.4)"
        elif imp + wor < MIN_INFORMATIVE:
            res, why = "inconclusive", f"informative logs {imp + wor} < 5 (G9.1)"
        elif p <= ALPHA and mean < 0:
            res, why = "pass", ""
        else:
            res, why = "fail", "not significant or not lower"
        return {"result": res, "why": why, "improve": imp, "worse": wor, "p": p, "mean_diff": mean,
                "mpc_fail_logs": len(mpc_fail_logs)}
    return _with_missing_rule(fn, idx, keys)


def superiority_progress(idx, logs, cells, bundle="B"):
    """Progress-track item set: per log and cell, MPC stuck -> MPC+ complete is an improvement; a worse MPC+ class
    (complete -> stuck/collision, stuck -> collision) is a worsening; pairs where the original MPC collided are left to
    the collision criteria. Collisions or planner failures never count as a stuck reduction."""
    keys = [(bundle, l, c, p) for l in logs for c in cells for p in ("mpc_plus", "mpc")]
    rank = {"complete": 0, "stuck": 1, "collision": 2}

    def fn(worst):
        per = defaultdict(list)
        stuck_logs = set()
        for log, op, om in _pairs(idx, bundle, logs, cells, "mpc_plus", "mpc", "pass", worst):
            if om == "collision":
                continue
            if om == "stuck":
                stuck_logs.add(log)
            if om == "stuck" and op == "complete":
                per[log].append(-1.0)
            elif rank[op] > rank[om]:
                per[log].append(1.0)
            else:
                per[log].append(0.0)
        d = {l: sum(v) / len(v) for l, v in per.items()}
        imp, wor = sum(1 for v in d.values() if v < 0), sum(1 for v in d.values() if v > 0)
        p = sign_test_p(imp, wor)
        mean = sum(d.values()) / len(d) if d else 0.0
        if len(stuck_logs) < MIN_BASELINE_EVENTS:
            res, why = "inconclusive", f"original MPC stuck logs {len(stuck_logs)} < 5"
        elif imp + wor < MIN_INFORMATIVE:
            res, why = "inconclusive", f"informative logs {imp + wor} < 5"
        elif p <= ALPHA and mean < 0:
            res, why = "pass", ""
        else:
            res, why = "fail", "not significant or not lower"
        return {"result": res, "why": why, "improve": imp, "worse": wor, "p": p, "mean_diff": mean,
                "mpc_stuck_logs": len(stuck_logs)}
    return _with_missing_rule(fn, idx, keys)


def noninferiority_vs_mlsf(idx, logs, cells, bundle="B", b=BOOT_B):
    """G6.2: failure rate MPC+ - ML+SF, bound <= DELTA_S (larger of Tango and log bootstrap)."""
    keys = [(bundle, l, c, p) for l in logs for c in cells for p in ("mpc_plus", "mlsf")]
    return _with_missing_rule(lambda w: dual_upper(_pairs(idx, bundle, logs, cells, "mpc_plus", "mlsf", "fail", w),
                                                   DELTA_S, b), idx, keys)


STUCK_PAIRS = ("no_collision", "all")


def nonworsening(idx, logs, cells, metric, bundle="A", b=BOOT_B, stuck_pairs="no_collision"):
    """G7 on bundle A, pooled over `cells` with equal weight per cell inside each log, vs original MPC.

    stuck (v3.0.2, stuck_pairs="no_collision"): only pairs where BOTH the original MPC and MPC+ ended without a collision
    or planner failure (class complete or stuck) are compared; a collision or failure on either side is judged by the
    collision criteria (A no-harm per cell, B superiority / G6.2). So "original MPC collided -> MPC+ stopped" is not a
    stuck increase, and "original MPC stuck -> MPC+ collided" is not a stuck reduction (as in the progress track).
    Worst-case imputation for this metric: MPC+ missing = stuck, comparator missing = complete.
    stuck_pairs="all" is the v3 / v3.0.1 rule (every pair; collision counted as "not stuck"), kept for comparison."""
    keys = [(bundle, l, c, p) for l in logs for c in cells for p in ("mpc_plus", "mpc")]
    if metric == "progress":
        def fn(worst):
            per = defaultdict(list)
            for log, vp, vm in _pairs(idx, bundle, logs, cells, "mpc_plus", "mpc", "progress", worst):
                per[log].append(vp - vm)
            d = [sum(v) / len(v) for v in per.values()]
            lb = boot_lower(d, b=b)
            if lb is None:
                return {"result": "inconclusive", "why": "no pairs"}
            return {"result": "pass" if lb >= TOL["progress"] else "fail", "boot_lower": lb,
                    "mean": sum(d) / len(d), "n_logs": len(d), "limit": TOL["progress"]}
        return _with_missing_rule(fn, idx, keys)
    if metric == "stuck":
        if stuck_pairs not in STUCK_PAIRS:
            raise ValueError(f"stuck_pairs must be one of {STUCK_PAIRS}")
        if stuck_pairs == "all":
            def fn(worst):
                pr = [(l, vp == "stuck", vm == "stuck")
                      for l, vp, vm in _pairs(idx, bundle, logs, cells, "mpc_plus", "mpc", "pass", worst)]
                return dual_upper(pr, TOL["stuck"], b)
            return _with_missing_rule(fn, idx, keys)

        def fn(worst):
            pr = []
            for log in logs:
                for c in cells:
                    ex, ey = idx.get((bundle, log, c, "mpc_plus")), idx.get((bundle, log, c, "mpc"))
                    vp = ex["pass"] if ex is not None and not ex["missing"] else ("stuck" if worst else None)
                    vm = ey["pass"] if ey is not None and not ey["missing"] else ("complete" if worst else None)
                    if vp in ("complete", "stuck") and vm in ("complete", "stuck"):
                        pr.append((log, vp == "stuck", vm == "stuck"))
            return dual_upper(pr, TOL["stuck"], b)
        return _with_missing_rule(fn, idx, keys)
    return _with_missing_rule(lambda w: dual_upper(_pairs(idx, bundle, logs, cells, "mpc_plus", "mpc", metric, w),
                                                   TOL[metric], b), idx, keys)


def no_harm(idx, logs, cell, bundle="A", stuck=False) -> Dict:
    """G8.3 per cell: #logs(MPC+ fails, MPC not) - #logs(MPC fails, MPC+ not) >= 3 -> fail. For S3-S5 cells also the
    stuck version (#(MPC+ stuck, MPC complete) - #(MPC stuck, MPC+ complete) >= 3). Complete pairs only; a detector of
    an observed worsening of a fixed size, not a statistical guarantee of non-worsening in the cell."""
    out = {}
    pf = _pairs(idx, bundle, logs, [cell], "mpc_plus", "mpc", "fail", False)
    net = sum(1 for _, p, m in pf if p and not m) - sum(1 for _, p, m in pf if m and not p)
    out["fail_net"] = net
    harm = net >= NO_HARM
    if stuck:
        ps = _pairs(idx, bundle, logs, [cell], "mpc_plus", "mpc", "pass", False)
        sn = sum(1 for _, p, m in ps if p == "stuck" and m == "complete") - sum(1 for _, p, m in ps if m == "stuck" and p == "complete")
        out["stuck_net"] = sn
        harm = harm or sn >= NO_HARM
    out["result"] = "fail" if harm else "pass"
    return out


# ----------------------------------------------------------------------------------------------- overall verdict
def final_verdict(episodes: List[Dict], plan: Dict, b: int = BOOT_B) -> Dict:
    """plan = {"selected": [{"cell": int, "track": "collision"|"progress"}], "logs_A": [...], "logs_B": [...],
               "cells_A": [...], "cells_S3S5_A": [...], "baselines_qualified": bool,
               "stuck_pairs": "no_collision" (v3.0.2 default) | "all" (v3 / v3.0.1)}
    Success requires every component to pass (intersection-union: each test at alpha, no multiplicity inflation):
      every track present among the selected items: superiority (collision: G6.1; progress: stuck reduction) and
      non-inferiority vs ML+SF on the failure rate (G6.2) on bundle B;
      bundle A: every G7 metric pooled (progress, comfort, drivable, abnormal stop; stuck on S3-S5 cells) and no-harm
      in every A cell.
    Failure: a component fails with sufficient information. Inconclusive: otherwise (any inconclusive component and no
    failed component), or baselines not qualified."""
    idx = _index(episodes)
    comp = {}
    if not plan.get("baselines_qualified", True):
        return {"verdict": "inconclusive", "why": "baseline not qualified (G9.4)", "components": {}}
    tracks = defaultdict(list)
    for it in plan["selected"]:
        tracks[it["track"]].append(it["cell"])
    for tr, cells in tracks.items():
        cells = sorted(set(cells))
        sup = superiority_collision if tr == "collision" else superiority_progress
        comp[f"{tr}:superiority"] = sup(idx, plan["logs_B"], cells)
        comp[f"{tr}:noninferiority_vs_mlsf"] = noninferiority_vs_mlsf(idx, plan["logs_B"], cells, b=b)
    for m in ("progress", "comfort_viol", "drivable_viol", "abnormal_stop"):
        comp[f"A:nonworsening:{m}"] = nonworsening(idx, plan["logs_A"], plan["cells_A"], m, b=b)
    if plan.get("cells_S3S5_A"):
        comp["A:nonworsening:stuck"] = nonworsening(idx, plan["logs_A"], plan["cells_S3S5_A"], "stuck", b=b,
                                                    stuck_pairs=plan.get("stuck_pairs", "no_collision"))
    s3s5 = set(plan.get("cells_S3S5_A") or [])
    for c in plan["cells_A"]:
        comp[f"A:no_harm:{c}"] = no_harm(idx, plan["logs_A"], c, stuck=c in s3s5)
    results = [v["result"] for v in comp.values()]
    if any(r == "fail" for r in results):
        verdict = "failure"
    elif all(r == "pass" for r in results):
        verdict = "success"
    else:
        verdict = "inconclusive"
    return {"verdict": verdict, "components": comp}


# ----------------------------------------------------------------------------------------------- n_sel rule
def min_pairs_zero_discordance(limit: float = DELTA_S) -> int:
    """Smallest n with tango_upper(0, 0, n) <= limit (z^2 / (n + z^2) <= limit)."""
    n = 1
    while tango_upper(0, 0, n) > limit:
        n += 1
    return n


def simulate_power(n_logs: int, cells: List[Dict], sims: int = 400, b: int = 2000, seed: int = 7,
                   track: str = "collision") -> Dict:
    """Planning model per selected cell (all values from the discovery stage of the same cell, fixed by the rule):
         ev_mpc, ev_plus        track event probability (collision track: failure; progress track: stuck) for
                                the original MPC and the assumed MPC+
         f_mlsf, f_plus         failure probabilities for the non-inferiority test (ML+SF, assumed MPC+)
       Episodes are independent across planners, logs and cells. Independence across planners gives MORE discordant
       pairs than positively correlated real outcomes, so the non-inferiority power is conservative; independence
       across cells of one log ignores clustering, which makes the bootstrap bound optimistic. Both are reported.
       Returns the share of simulated data sets in which superiority and non-inferiority both pass, computed with the
       real verdict functions."""
    rng = np.random.default_rng(seed)
    ok = sup_ok = ni_ok = 0
    logs = [f"L{i}" for i in range(n_logs)]
    for _ in range(sims):
        eps = []
        for ci, c in enumerate(cells):
            for log in logs:
                e_m, e_p = rng.random() < c["ev_mpc"], rng.random() < c["ev_plus"]
                f_s, f_p = rng.random() < c["f_mlsf"], rng.random() < c["f_plus"]
                if track == "collision":
                    rows = (("mpc", e_m, None), ("mpc_plus", e_p, None), ("mlsf", f_s, None))
                else:   # progress: stuck events for MPC / MPC+, failures for the NI test (MPC+ failure -> collision)
                    rows = (("mpc", False, "stuck" if e_m else "complete"),
                            ("mpc_plus", f_p, "collision" if f_p else ("stuck" if e_p else "complete")),
                            ("mlsf", f_s, None))
                for planner, fail, passed in rows:
                    eps.append({"bundle": "B", "log": log, "cell": ci, "planner": planner, "missing": False,
                                "fail": bool(fail), "pass": passed, "progress": 1.0, "comfort_viol": False,
                                "drivable_viol": False, "abnormal_stop": False})
        idx = _index(eps)
        cs = list(range(len(cells)))
        sup = (superiority_collision if track == "collision" else superiority_progress)(idx, logs, cs)
        ni = noninferiority_vs_mlsf(idx, logs, cs, b=b)
        sup_ok += sup["result"] == "pass"
        ni_ok += ni["result"] == "pass"
        ok += sup["result"] == "pass" and ni["result"] == "pass"
    return {"n_logs": n_logs, "power": ok / sims, "p_superiority": sup_ok / sims, "p_noninferiority": ni_ok / sims}


def choose_n_sel(cells: List[Dict], track: str, n_min: int = 20, n_max: int = 177,
                 target: float = 0.8, sims: int = 400, b: int = 2000) -> Dict:
    """Registered n_sel rule (per track; the final n_sel is the maximum over the tracks present, capped at n_max):
    the smallest n in [n_min, n_max] (grid of 10, then refined by 1) whose simulated power for the track
    (superiority and non-inferiority both pass, real verdict functions, planning model of simulate_power) reaches
    `target` = 0.8, subject to two necessary conditions: n * len(cells) >= min_pairs_zero_discordance() (= 52; below it
    the Tango bound exceeds 0.05 even with zero discordant pairs) and n * max-cell ev_mpc >= 5 expected baseline events.
    If no n <= n_max reaches the target, n_sel = n_max and the expected power is reported before improvement starts
    (risk of an inconclusive verdict); tolerances and confidence levels are not changed."""
    need_pairs = math.ceil(min_pairs_zero_discordance() / len(cells))
    pmax = max(c["ev_mpc"] for c in cells)
    need_events = math.ceil(MIN_BASELINE_EVENTS / pmax) if pmax > 0 else n_max
    lo = max(n_min, need_pairs, need_events)
    trace = []
    grid = list(range(lo, n_max + 1, 10)) + ([n_max] if (n_max - lo) % 10 else [])
    hit = None
    for n in grid:
        r = simulate_power(n, cells, sims=sims, b=b, track=track)
        trace.append(r)
        if r["power"] >= target:
            hit = n
            break
    if hit is None:
        return {"n_sel": n_max, "reached": False, "trace": trace, "lower_limits": {"pairs": need_pairs, "events": need_events}}
    for n in range(max(lo, hit - 9), hit):
        r = simulate_power(n, cells, sims=sims, b=b, track=track)
        trace.append(r)
        if r["power"] >= target:
            hit = n
            break
    return {"n_sel": hit, "reached": True, "trace": trace, "lower_limits": {"pairs": need_pairs, "events": need_events}}
