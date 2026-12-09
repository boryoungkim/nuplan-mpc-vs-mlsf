#!/usr/bin/env python3
"""Compare re-run simulations with the released run logs, run by run.

    .venv/bin/python repro/compare_runs.py --new runs --ref released/runs [--out results/repro_check.json]

Pairs every run JSON under <new> (final/, baseline/, gif/<scene>/<role>.run.json) with the released run of the same
planner, scene and condition under <ref>. Compared:
  outcome   status, at-fault collision, first at-fault step, S3-S5 pass outcome, abnormal stop, nuPlan scenario score
  trace     ego x, y, heading, speed at every 0.1 s step: bit-equal or not, and the largest position difference [m]
MPC runs (KMPC, Baseline) are bit-identical on the same machine and thread count. On another CPU or BLAS build, small
floating-point differences can grow over a run, and PC-Diffuser on another GPU is not bit-identical either
(e.g. a 5.4 cm largest difference on CPU vs the original GPU run). The table check (repro/check_results.py) is the
reproduction criterion; this script shows where runs differ.
"""
import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "repro"))
from run import GIF_SCENES, run_name  # noqa: E402

OUTCOME = ("status", "at_fault", "first_at_fault_step", "pass_outcome", "abnormal_stop")


def outcome(r):
    o = r.get("outcome") or {}
    d = {k: o.get(k) for k in OUTCOME}
    d["score"] = (r.get("nuplan_metrics") or {}).get("scenario_score")
    return d


def trace_diff(a, b):
    ta, tb = a.get("trace") or [], b.get("trace") or []
    same = ta == tb
    n = min(len(ta), len(tb))
    dmax = max((math.hypot(ta[i]["x"] - tb[i]["x"], ta[i]["y"] - tb[i]["y"]) for i in range(n)), default=0.0)
    return same, len(ta) == len(tb), dmax


def pairs(new, ref):
    for f in sorted((new / "final").glob("*_s0_r0.json")) if (new / "final").exists() else []:
        yield f"final/{f.name}", f, ref / "final" / f.name
    for f in sorted((new / "baseline").glob("*_s0_r0.json")) if (new / "baseline").exists() else []:
        yield f"baseline/{f.name}", f, ref / "baseline" / f.name
    for scene, sc in GIF_SCENES.items():
        for role in ("kmpc", "baseline", "pcd"):
            f = new / "gif" / scene / f"{role}.run.json"
            if f.exists():
                sub, prefix = ("baseline", "base") if role == "baseline" else ("final", role)
                yield f"gif/{scene}/{role}", f, ref / sub / run_name(prefix, sc["token"], sc["condition"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rows = []
    for name, fn, fr in pairs(Path(a.new), Path(a.ref)):
        if not fr.exists():
            rows.append({"run": name, "error": f"no released run {fr}"})
            continue
        rn, rr = json.loads(fn.read_text()), json.loads(fr.read_text())
        on, orf = outcome(rn), outcome(rr)
        same, same_len, dmax = trace_diff(rn, rr)
        rows.append({"run": name, "outcome_equal": on == orf, "trace_bit_equal": same, "trace_same_length": same_len,
                     "max_pos_diff_m": round(dmax, 4), **({} if on == orf else {"new": on, "released": orf})})
    n = len(rows)
    summ = {"runs": n, "missing_reference": sum(1 for r in rows if "error" in r),
            "outcome_equal": sum(1 for r in rows if r.get("outcome_equal")),
            "trace_bit_equal": sum(1 for r in rows if r.get("trace_bit_equal")),
            "max_pos_diff_m": max((r.get("max_pos_diff_m", 0) for r in rows), default=0)}
    for r in rows:
        if not r.get("trace_bit_equal"):
            print(json.dumps(r, ensure_ascii=False))
    print(json.dumps(summ))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": summ, "runs": rows}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
