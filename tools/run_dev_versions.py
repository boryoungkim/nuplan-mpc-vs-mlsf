#!/usr/bin/env python3
"""Re-simulate the dev-set MPC versions Ver1, Ver2 and the extra trials (dev/versions/versions.json) on the dev set.

    .venv/bin/python tools/run_dev_versions.py --version ver1 --runs runs/dev_resim            # all 752 cases
    .venv/bin/python tools/run_dev_versions.py --version ver1 ver3_f1_h1 --log 5b12 --scenario S1 --level L2
    .venv/bin/python tools/run_dev_versions.py --all --jobs 8

Each run = scripts/formal_run_v3.py in development mode (--planner kmpc, event geometry v301, the version's settings
as --kmpc-cfg), with scripts/formal_run_v3.KMPC_DIR pointed at the version's code folder. No repository file is
changed. Jobs (scene, condition, seed, side) come from dev/dev_jobs.json. Needs the nuPlan logs of the dev set
(tools/fetch_dev_nuplan.py) and NUPLAN_DATA_ROOT / NUPLAN_MAPS_ROOT. Resumable: finished runs are skipped.
Output: <runs>/<version>/<file> (+ .kmpc.json per-step MPC log, .log console). Compare with the released logs:
    .venv/bin/python tools/compare_dev_versions.py --new runs/dev_resim --ref released/runs/dev
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERS = json.loads((ROOT / "dev/versions/versions.json").read_text())["versions"]


def one(version_key, args):
    """Child process: run formal_run_v3.main() with the version's code folder."""
    v = VERS[version_key]
    sys.path[:0] = [str(ROOT / "scripts"), str(ROOT)]
    import formal_run_v3 as fr
    fr.KMPC_DIR = (ROOT / v["code"]).resolve()
    sys.argv = [str(ROOT / "scripts/formal_run_v3.py")] + args
    fr.main()


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        return one(sys.argv[2], sys.argv[3:])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", nargs="+", choices=sorted(VERS))
    ap.add_argument("--all", action="store_true", help="every version in dev/versions/versions.json")
    ap.add_argument("--runs", default="runs/dev_resim")
    ap.add_argument("--log", nargs="*", help="part of the log name or scene token (e.g. 5b12)")
    ap.add_argument("--scenario", nargs="*"); ap.add_argument("--level", nargs="*")
    ap.add_argument("--env", nargs="*", help="base low_friction observation_delay actuation_delay")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    vers = sorted(VERS) if a.all else (a.version or [])
    if not vers:
        raise SystemExit("give --version ... or --all")
    for k in ("NUPLAN_DATA_ROOT", "NUPLAN_MAPS_ROOT"):
        if k not in os.environ:
            raise SystemExit(f"{k} is not set (tools/fetch_dev_nuplan.py prints both)")
    jobs = json.loads((ROOT / "dev/dev_jobs.json").read_text())["jobs"]
    have = {p.stem for p in Path(os.environ["NUPLAN_DATA_ROOT"]).glob("nuplan-v1.1/splits/*/*.db")}
    sel = [j for j in jobs if (not a.log or any(s in j["token"] for s in a.log))
           and (not a.scenario or j["scenario"] in a.scenario) and (not a.level or j["level"] in a.level)
           and (not a.env or j["road_environment"] in a.env)]
    missing = sorted({j["token"].split(":")[0] for j in sel} - have)
    if missing:
        print(f"skipping {sum(j['token'].split(':')[0] in missing for j in sel)} jobs: nuPlan log not found: "
              f"{', '.join(missing[:3])}{' ...' if len(missing) > 3 else ''}", flush=True)
        sel = [j for j in sel if j["token"].split(":")[0] in have]
    if a.limit:
        sel = sel[:a.limit]
    todo = [(v, j) for v in vers for j in sel if not (Path(a.runs) / v / j["file"]).exists()]
    print(f"{len(todo)} runs to do ({len(vers)} versions x {len(sel)} cases, finished ones skipped) -> {a.runs}",
          flush=True)
    (ROOT / "build").mkdir(exist_ok=True)

    def run(vj):
        v, j = vj
        out = (Path(a.runs) / v / j["file"]).resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        th = str(j["condition"]["threads"])
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", v, "--planner", "kmpc", "--token", j["token"],
               "--condition", json.dumps(j["condition"]), "--seed", str(j["seed"]), "--rep", str(j["rep"]),
               "--side", j["side"], "--event-geometry", "v301", "--kmpc-cfg", json.dumps(VERS[v]["cfg"]),
               "--out", str(out)]
        env = dict(os.environ, NUPLAN_VERSION="nuplan-v1.1", NUPLAN_SPLIT="val", OMP_NUM_THREADS=th,
                   OPENBLAS_NUM_THREADS=th, MKL_NUM_THREADS=th, PYTHONHASHSEED="0")   # as repro/run.py
        env.pop("KMPC_CFG", None)
        t0 = time.time()
        with open(str(out) + ".log", "w") as lf:
            rc = subprocess.run(cmd, cwd=ROOT / "build", env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        return v, j["file"], rc, time.time() - t0

    t_start = time.time()
    with ThreadPoolExecutor(max_workers=max(1, a.jobs)) as ex:
        for i, (v, f, rc, sec) in enumerate(ex.map(run, todo), 1):
            print(f"[{time.strftime('%H:%M:%S')}] {i}/{len(todo)} rc={rc} {sec:.0f}s {v}/{f}", flush=True)
    print(f"done in {time.time() - t_start:.0f} s")


if __name__ == "__main__":
    main()
