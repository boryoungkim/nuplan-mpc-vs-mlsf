"""Registered v3.0.2 analysis: the v3.0.1 episode set and per-cell values (scripts/analyze_v301.py, unchanged) with the
v3.0.2 selection rule. The v3 rule's selection is computed and reported as well.

    .venv/bin/python scripts/analyze_v302.py --registration protocol/prereg_v3.0.2.json --out out/formal_v3/analysis_v302.json

v3.0.2 selection rule (protocol/v302/CHANGE_v3.0.2.md):
  candidates  as in v3: selection cells that are interpretable and pass a track's threshold (collision: net >= 3 and
              MPC failure logs >= 3; progress, S3-S5: net >= 3 and MPC stuck logs >= 3)
  per event   the best candidate of that event: higher net, then collision before progress, then registered cell order
  selected    the best candidate of EVERY event that has one (no cap); listed by the same order across events
  none        -> "no vulnerable condition"; interpreted only if both baselines qualify (as in v3)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_v3 as av  # noqa: E402
import analyze_v301 as a301  # noqa: E402

THR = 3


def candidates(rows, sel_cells):
    out = []
    for r in rows:
        if r["cell"] not in sel_cells or not r["interpretable"]:
            continue
        c = r["collision"]
        if c["net"] >= THR and c["mpc_fail_logs"] >= THR:
            out.append({"cell": r["cell"], "track": "collision", "net": c["net"], "condition": r["condition"],
                        "n_logs": r.get("n_logs"), "logs": c["mpc_only"]})
        p = r.get("progress")
        if p and p["net"] >= THR and p["mpc_stuck_logs"] >= THR:
            out.append({"cell": r["cell"], "track": "progress", "net": p["net"], "condition": r["condition"],
                        "n_logs": r.get("n_logs"), "logs": p["mpc_stuck_mlsf_complete"]})
    return out


def order(x):
    return (-x["net"], 0 if x["track"] == "collision" else 1, x["cell"])


def select_v302(rows, sel_cells, qual):
    cands = candidates(rows, sel_cells)
    best = {}
    for x in sorted(cands, key=order):
        best.setdefault(x["condition"]["event"], x)
    selected = sorted(best.values(), key=order)
    per_event = {ev: sorted([x for x in cands if x["condition"]["event"] == ev], key=order) for ev in best}
    for x in selected:
        x["ties_in_event"] = sum(1 for y in per_event[x["condition"]["event"]] if y["net"] == x["net"] and y["track"] == x["track"])
    both_q = bool(qual) and all(q["qualified"] for q in qual.values())
    if not both_q:
        return {"status": "inconclusive: baseline not qualified (G3.3)", "selected": [], "would_select": selected,
                "n_candidates": len(cands)}
    if not selected:
        return {"status": "no vulnerable condition (G4.4)", "selected": [], "n_candidates": len(cands)}
    return {"status": "selected", "selected": selected, "n_candidates": len(cands),
            "events_with_candidates": sorted(best)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registration", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reg302 = json.loads(Path(a.registration).read_text())
    reg301 = json.loads((ROOT / reg302["reuse"]["v301_results"]["registration"]).read_text())
    reg3 = json.loads((ROOT / reg301["reuse"]["v3_results"]["registration"]).read_text())
    qual = av.qualification(reg3)
    loaded, cell_logs, cls = a301.merged(reg301, reg3)
    rows, verdict_v3_rule = av.discovery(reg3, qual, loaded=loaded, cell_logs=cell_logs)
    verdict = select_v302(rows, reg3["verdict"]["selection_cells"], qual)
    out = {"registration": a.registration, "episode_set": "v3.0.1 (scripts/analyze_v301.py)",
           "qualification": qual,
           "vuln_search": {"cells": rows, "verdict": verdict, "verdict_v3_rule": verdict_v3_rule}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    show = lambda v: [(s["cell"], s["condition"]["event"], s["condition"]["level"], s["track"], s["net"]) for s in v["selected"]]  # noqa: E731
    print(json.dumps({"verdict_v302": verdict["status"], "selected_v302": show(verdict),
                      "selected_v3_rule": show(verdict_v3_rule)}, indent=1, default=str))


if __name__ == "__main__":
    main()
