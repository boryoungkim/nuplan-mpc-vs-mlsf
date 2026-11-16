"""Registered v3.0.1 analysis: v3 qualification + v3 discovery selection on the geometry-corrected episode set.

    .venv/bin/python scripts/analyze_v301.py --registration protocol/prereg_v3.0.1.json --out out/formal_v3/analysis_v301.json

Episode set (unit = log x event x level; classes from the planner-free file in reuse.v3_results.geometry):
  S1, S4, S5 and S2/S3 "unchanged"  the v3 vuln_search episode (v3 usage log), kept as run
  S2/S3 "rerun"                     the episode of the v3.0.1 stage vuln_rerun_<event><level> (v3.0.1 usage log) for the
                                    same planner, condition, seed and rep; the v3 episode is not used
  S2/S3 "exclude"                   the log is removed from every cell of that event and level, for both planners: it
                                    is not a pair, not "missing" and not imputed
Qualification = the v3 qualification (no event, not affected). Selection rule, thresholds, ranking and the
interpretability rule are the v3 ones (scripts/analyze_v3.py discovery()); a cell reports n_logs.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_v3 as av  # noqa: E402
from protocol.check import condition_key  # noqa: E402


def units(geometry_file):
    g = json.loads((ROOT / geometry_file).read_text())
    return {(r["log"], k[:2], k[2:]): r[k]["class"] for r in g["entries"] for k in ("S2L1", "S2L2", "S3L1", "S3L2")}


def merged(reg301, reg3):
    eps3, man, st = av.load(reg3, "vuln_search")
    cls = units(reg301["reuse"]["v3_results"]["geometry"])
    toks = {e["log"]: f'{e["log"]}:{e["token"]}' for e in man["entries"]}
    last = {}
    for stage in reg301["stages"]:
        if stage.startswith("vuln_rerun_"):
            last.update({(stage,) + k: u for k, u in av.last_usage(reg301, stage).items()})
    eps = {}
    for (p, log, ci, s, r), ep in eps3.items():
        c = st["cells"][ci]
        k = cls.get((log, c["event"], c["level"]), "unchanged")
        if k == "exclude":
            continue
        if k == "rerun":
            u = last.get((f'vuln_rerun_{c["event"]}{c["level"]}', p, toks[log], condition_key(c), s, r))
            ep = av.episode(u, log, ci, p)
            ep["source"] = "v3.0.1 rerun"
        else:
            ep = dict(ep, source="v3")
        eps[(p, log, ci, s, r)] = ep
    logs = [e["log"] for e in man["entries"]]

    def cell_logs(ci):
        c = st["cells"][ci]
        return [log for log in logs if cls.get((log, c["event"], c["level"]), "unchanged") != "exclude"]
    return (eps, man, st), cell_logs, cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registration", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    reg301 = json.loads(Path(a.registration).read_text())
    reg3 = json.loads((ROOT / reg301["reuse"]["v3_results"]["registration"]).read_text())
    qual = av.qualification(reg3)
    loaded, cell_logs, cls = merged(reg301, reg3)
    rows, verdict = av.discovery(reg3, qual, loaded=loaded, cell_logs=cell_logs)
    counts = {c: sum(1 for v in cls.values() if v == c) for c in ("unchanged", "rerun", "exclude")}
    out = {"registration": a.registration, "v3_registration": reg301["reuse"]["v3_results"]["registration"],
           "units": counts, "qualification": qual, "vuln_search": {"cells": rows, "verdict": verdict}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({"units": counts, "qualification": qual, "verdict": verdict}, indent=1, default=str))


if __name__ == "__main__":
    main()
