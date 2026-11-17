"""Compare ML-only (pcd_cbf_off) with the registered original MPC and ML+SF runs on the same discovery logs and cells
(addendum protocol/v311/ADD_ML_ONLY.md). Failure definition as in out/dev_improve/screen_eval.py. Counts only, no
statistics. Every ML-only output is counted; a missing or unreadable output is listed, not dropped silently.

    eval_cand.py out.json"""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "out/dev_improve"))
import screen_eval as se  # noqa: E402
from run_cand import SEL, jobs  # noqa: E402

WHO = {"mpc": "p2p_mpcc", "mlsf": "pcd"}


def summarize(rows, event):
    r = {"n": len(rows)}
    for k in ("mpc", "ml", "mlsf"):
        xs = [x[k] for x in rows]
        r[k] = {"fail": sum(x["fail"] for x in xs),
                "drivable_viol": sum(bool(x["drivable_viol"]) for x in xs),
                "abnormal_stop": sum(bool(x["abnormal_stop"]) for x in xs),
                "progress_mean": round(sum(x["progress"] or 0.0 for x in xs) / len(xs), 4) if xs else None}
        if event in ("S3", "S4", "S5"):
            for o in ("complete", "stuck", "collision"):
                r[k][o] = sum(1 for x in xs if x["pass"] == o)
    return r


def main(out_path):
    by, missing = {}, []
    for j in jobs():
        tok = j["token"].split(":")[1]
        ml = se.ep(j["out"])
        base = {k: se.ep(se.base_file(p, tok, j["cond"])) for k, p in WHO.items()}
        if ml is None or None in base.values():
            missing.append({"cell": j["cell"], "token": tok, "ml": ml is not None,
                            **{k: v is not None for k, v in base.items()}})
            continue
        by.setdefault(j["cell"], []).append({"tok": tok, "ml": ml, **base})
    res = {"cells": {}, "missing": missing}
    cells = {str(r["cell"]): r["condition"] for r in json.loads((R / "out/formal_v3/analysis_v302.json").read_text())["vuln_search"]["cells"]}
    for c, rows in by.items():
        ev = "none" if c == "S6R" else cells[c]["event"]
        res["cells"][c] = dict(summarize(rows, ev), event=ev,
                               logs={x["tok"][:4]: {k: ("COL" if x[k]["fail"] else (x[k]["pass"] or "ok")) for k in ("mpc", "ml", "mlsf")}
                                     for x in rows})
    sel = [res["cells"][c] for c in SEL if c in res["cells"]]
    if len(sel) == len(SEL):
        res["selected_mean_fail_rate"] = {k: round(sum(s[k]["fail"] / s["n"] for s in sel) / len(sel), 3) for k in ("mpc", "ml", "mlsf")}
    Path(out_path).write_text(json.dumps(res, indent=1))
    print(f"{'cell':5s} {'event':6s} {'n':>3s}   failures MPC / ML-only / ML+SF")
    for c in ["S6R"] + SEL:
        if c in res["cells"]:
            r = res["cells"][c]
            line = f"{c:5s} {r['event']:6s} {r['n']:3d}   {r['mpc']['fail']:3d} / {r['ml']['fail']:3d} / {r['mlsf']['fail']:3d}"
            if r["event"] in ("S3", "S4", "S5"):
                line += "   pass/stuck/col " + "  ".join(f"{k}:{r[k]['complete']}/{r[k]['stuck']}/{r[k]['collision']}" for k in ("mpc", "ml", "mlsf"))
            line += "   drivable viol " + "/".join(str(r[k]["drivable_viol"]) for k in ("mpc", "ml", "mlsf"))
            print(line)
    if "selected_mean_fail_rate" in res:
        print("selected-cell mean failure rate", res["selected_mean_fail_rate"])
    print(f"missing/unreadable: {len(missing)}")


if __name__ == "__main__":
    main(sys.argv[1])
