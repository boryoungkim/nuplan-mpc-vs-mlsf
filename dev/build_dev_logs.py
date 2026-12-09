#!/usr/bin/env python3
"""Record of how the dev set logs (release asset dev_runs.tar.xz) and dev/cases.json were built.

Runs only in the development tree, where the original run files live (out/...). Not part of reproduce.sh: the dev set
is not re-simulated; its tables are rebuilt from these logs (analysis/dev_tables.py).

    .venv/bin/python dev/build_dev_logs.py --dev-tree <development checkout with out/> --stage <empty dir>
    tar --sort=name --mtime=2026-12-09 --owner=0 --group=0 --numeric-owner -C <stage> -cf - runs/dev | xz -9 -T8 > dev_runs.tar.xz

Dev set (presentation: "dev set 752 case", 개발용) = the cases on which the MPC was developed and compared before the
Validation Gate: 20 nuPlan val logs (protocol/v3/manifests/discovery_v3.json) x 40 reactive cells (5 scenarios x 2 levels
x 4 road environments) = 800, minus 48 cases whose event cannot be staged (12 log x S2/S3-level units, excluded in
v3.0.1 before the comparison; protocol/v301/geometry_discovery.json) = 752. Seed 0, one run each.
Case list = the registered episode set of v3 stage vuln_search with the v3.0.1 corrections (scripts/analyze_v301.py
merged()): reactive cells, logs where the original pred2plan and PC-Diffuser both have a non-missing episode.

Run file per planner (all on the same 752 cases):
  pred2plan   original pred2plan MPCC: the registered run (v3 vuln_search, or v3.0.1 vuln_rerun_* for re-run S2/S3
              units), found through the usage records in protocol/usage/
  pcdiffuser  PC-Diffuser: the registered run, same way
  baseline    pred2plan + 3 defect fixes (pred_raw, no_reverse, fail_stop2), dev runs. First that exists:
              out/attrib/runs_fs2/c<cell>_<token>.json (fail_stop2 reruns), out/attrib/runs/ (fail_stop; identical to
              fail_stop2 unless the stop fired before the first successful solve, and those runs are in runs_fs2),
              out/gate_fixmpc/runs/ (the remaining cases, fail_stop2)
  ver3        Ver3, dev runs out/kwon_kmpc/v14ab_keeponly/: code = kmpc_ver4/, cfg {"comfort_mode": "constraint",
              "lane_change": false} (= the registered Ver3 settings)
  ver3_f1     Ver3 + F1, dev runs out/kwon_kmpc/v14ab_keep_f1/: code = kmpc_ver4/ + dev/kmpc_f1/F1.patch, cfg as Ver3
              plus "a_emerg": 9.81 (extra trial, not adopted)
The archive holds the run JSONs only (not the per-step MPC logs *.kmpc.json), renamed to
runs/dev/<planner>/<scene token>_<cell tag>.json; dev/cases.json keeps the original path and sha256 of each file.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import analyze_v3 as av  # noqa: E402
import analyze_v301 as a301  # noqa: E402

PLANNERS = ("pred2plan", "baseline", "ver3", "ver3_f1", "pcdiffuser")
BASE_DIRS = ("out/attrib/runs_fs2", "out/attrib/runs", "out/gate_fixmpc/runs")
ENV = {(0.9, 0, "native"): "base", (0.275, 0, "native"): "low_friction", (0.9, 3, "native"): "observation_delay",
       (0.9, 0, "dead1_tau0.3"): "actuation_delay"}


def cell_tag(c):  # = scripts/run_stage_v3.py
    ev = "S6" if c["event"] == "none" else f"{c['event']}{c['level']}"
    mu = "muoff" if c["mu"] is None else f"mu{c['mu']:g}"
    tr = "R" if c["traffic"] == "reactive" else "NR"
    return f"{ev}_{mu}_od{c['obs_delay_steps']}_{c['actuation']}_{tr}_{c['controller']}"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def registered():
    """(cell, log) -> {planner: episode} for the v3/v3.0.1 episode set; each episode keeps its usage record's run_file."""
    ep0 = av.episode

    def ep(u, log, ci, p):
        e = ep0(u, log, ci, p)
        e["run_file"] = u.get("run_file") if u else None
        return e
    av.episode = ep
    try:
        reg302 = json.loads((ROOT / "protocol/prereg_v3.0.2.json").read_text())
        reg301 = json.loads((ROOT / reg302["reuse"]["v301_results"]["registration"]).read_text())
        reg3 = json.loads((ROOT / reg301["reuse"]["v3_results"]["registration"]).read_text())
        (eps, man, st), cell_logs, cls = a301.merged(reg301, reg3)
    finally:
        av.episode = ep0
    return eps, man, st, cell_logs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dev-tree", required=True, help="development checkout that holds out/")
    ap.add_argument("--stage", required=True, help="empty directory for runs/dev/...")
    ap.add_argument("--cases", default=str(ROOT / "dev" / "cases.json"))
    a = ap.parse_args()
    tree, stage = Path(a.dev_tree).resolve(), Path(a.stage)
    eps, man, st, cell_logs = registered()
    by = {(p, log, ci): e for (p, log, ci, _s, _r), e in eps.items()}
    tok = {e["log"]: e["token"] for e in man["entries"]}
    full = {e["log"]: f'{e["log"]}:{e["token"]}' for e in man["entries"]}

    def rel(p):
        p = Path(p)
        i = p.parts.index("out")
        return Path(*p.parts[i:])

    cases = []
    for ci, c in enumerate(st["cells"]):
        if c["traffic"] != "reactive":
            continue
        for log in cell_logs(ci):
            m, s = by.get(("p2p_mpcc", log, ci)), by.get(("pcd", log, ci))
            if m is None or s is None or m["missing"] or s["missing"]:
                continue
            t, tag = tok[log], cell_tag(c)
            src = {"pred2plan": rel(m["run_file"]), "pcdiffuser": rel(s["run_file"]),
                   "baseline": next(Path(d) / f"c{ci}_{t}.json" for d in BASE_DIRS
                                    if (tree / d / f"c{ci}_{t}.json").exists()),
                   "ver3": Path("out/kwon_kmpc/v14ab_keeponly") / f"kmpc_{t}_{tag}_s0_r0.json",
                   "ver3_f1": Path("out/kwon_kmpc/v14ab_keep_f1") / f"kmpc_{t}_{tag}_s0_r0.json"}
            name = f"{t}_{tag}.json"
            cases.append({"cell": ci, "token": full[log], "scenario": c["event"], "level": c["level"],
                          "road_environment": ENV[(c["mu"], c["obs_delay_steps"], c["actuation"])], "tag": tag,
                          "file": name, "source": {p: str(src[p]) for p in PLANNERS},
                          "sha256": {p: sha256(tree / src[p]) for p in PLANNERS}})
            for p in PLANNERS:
                d = stage / "runs" / "dev" / p
                d.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(tree / src[p], d / name)
    out = {
        "_note": "Dev set (presentation: dev set 752 case, 개발용): cases and run files behind results/dev_tables.*. "
                 "Built by dev/build_dev_logs.py (see its docstring for the sources). The logs are the release asset "
                 "dev_runs.tar.xz (setup/release.json), unpacked as runs/dev/<planner>/<file>.",
        "registration": {"cases": "protocol/prereg_v3.json stage vuln_search, reactive cells, with the v3.0.1 "
                                  "corrections (protocol/prereg_v3.0.1.json, scripts/analyze_v301.py)",
                         "manifest": "protocol/v3/manifests/discovery_v3.json",
                         "excluded": "protocol/v301/geometry_discovery.json (class 'exclude')"},
        "planners": {
            "pred2plan": "original pred2plan MPCC (공개 MPC), registered runs",
            "baseline": "pred2plan + pred_raw, no_reverse, fail_stop2 (mpc_plus/patches.py), dev runs",
            "ver3": "Ver3: kmpc_ver4/ with {\"comfort_mode\": \"constraint\", \"lane_change\": false}, dev runs",
            "ver3_f1": "Ver3 + F1: kmpc_ver4/ + dev/kmpc_f1/F1.patch, cfg as Ver3 + {\"a_emerg\": 9.81}, dev runs",
            "pcdiffuser": "PC-Diffuser, registered runs"},
        "n_cases": len(cases), "cases": cases}
    Path(a.cases).write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(cases)} cases x {len(PLANNERS)} planners -> {stage / 'runs' / 'dev'}; {a.cases}")


if __name__ == "__main__":
    main()
