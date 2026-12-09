#!/usr/bin/env python3
"""Run the simulations behind every table and GIF, one process per run, resumable.

Run sets (all on the 20 Validation-set scenes of protocol/v31/manifests/final_A_v31.json, seed 0, rep 0):
  final     Ver3 (planner key kmpc) and PC-Diffuser (planner key pcd): the Validation set = registration stage "final"
            of protocol/prereg_v4.json = 20 scenes x 42 cells minus the geometry exclusions = 780 runs per planner.
  baseline  Baseline = pred2plan MPCC with 3 defect fixes (pred_raw, no_reverse, fail_stop2; mpc_plus/patches.py) on
            the same 780 units. Reference row, run after the Validation Gate verdict.
  gif       the 3 GIF scenes x 3 planners again, saving the full simulation history (repro/dump_run.py) and the map.

Each run uses the frozen v4 settings without the registration's bookkeeping (no preflight, no usage record):
scripts/formal_run_v3.py in development mode with the registered manifest, event geometry (v301) and Ver3 settings.
These are the same planner code and arguments as the registered runs; tests/test_repro_jobs.py checks that the job
list equals the registered stage.

    .venv/bin/python repro/run.py --set final baseline gif --runs runs [--jobs-mpc 8] [--jobs-pcd 4] [--cpu]

Environment: NUPLAN_DATA_ROOT, NUPLAN_MAPS_ROOT (setup/fetch_nuplan.py prints them). Optional: REPRO_CPUSET
(taskset CPU list), REPRO_GPU (CUDA device for PC-Diffuser, default 0).
Settings fixed per run: OMP/OPENBLAS/MKL threads 4 (part of the registered condition), PYTHONHASHSEED 0, working
directory build/ (pred2plan loads ./SCMPCC_1.so from there), MPC planners on the CPU.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
REG_PATH = ROOT / "protocol" / "prereg_v4.json"
BASELINE_VARIANT = "pred_raw,no_reverse,fail_stop2"
GIF_SCENES = json.loads((ROOT / "repro" / "gif_scenes.json").read_text())["scenes"]


def cell_tag(c):  # = scripts/run_stage_v3.py
    ev = "S6" if c["event"] == "none" else f"{c['event']}{c['level']}"
    mu = "muoff" if c["mu"] is None else f"mu{c['mu']:g}"
    tr = "R" if c["traffic"] == "reactive" else "NR"
    return f"{ev}_{mu}_od{c['obs_delay_steps']}_{c['actuation']}_{tr}_{c['controller']}"


def registration():
    reg = json.loads(REG_PATH.read_text())
    st = reg["stages"]["final"]
    manifest = reg["datasets"][st["dataset"]]["manifest"]
    return reg, st, manifest


def final_units():
    """(token, condition) of the Validation set (stage final), in registered order (= scripts/run_stage_v3.jobs_for)."""
    reg, st, manifest = registration()
    man = json.loads((ROOT / manifest).read_text())
    out = []
    for e in man["entries"]:
        for c in st["cells"]:
            if c["event"] != "none" and f'{c["event"]}{c["level"]}' in (e.get("excluded_units") or []):
                continue
            out.append((f'{e["log"]}:{e["token"]}', c))
    return out


def run_name(prefix, token, cond):
    return f"{prefix}_{token.split(':')[1]}_{cell_tag(cond)}_s0_r0.json"


def jobs(sets, runs):
    reg, st, manifest = registration()
    assert st["seeds"] == [0] and st["reps"] == 1
    kmpc_cfg = json.dumps(reg["baselines"]["kmpc"]["cfg"])
    geometry = reg["conditions"]["event_geometry"]
    out = []

    def job(role, token, cond, path, dump=None):
        return {"role": role, "token": token, "cond": cond, "out": str(path), "dump": dump,
                "manifest": manifest, "kmpc_cfg": kmpc_cfg, "geometry": geometry}

    if "final" in sets:
        for token, cond in final_units():
            for planner in st["planners"]:            # kmpc, pcd
                out.append(job(planner, token, cond, runs / "final" / run_name(planner, token, cond)))
    if "baseline" in sets:
        for token, cond in final_units():
            out.append(job("baseline", token, cond, runs / "baseline" / run_name("base", token, cond)))
    if "gif" in sets:
        for name, sc in GIF_SCENES.items():
            for role in ("kmpc", "baseline", "pcd"):
                d = runs / "gif" / name
                out.append(job(role, sc["token"], sc["condition"], d / f"{role}.run.json", dump=str(d / f"{role}.scene.json")))
    return out


def command(j, py):
    args = ["--token", j["token"], "--condition", json.dumps(j["cond"]), "--seed", "0", "--rep", "0",
            "--manifest", str(ROOT / j["manifest"]), "--out", j["out"]]
    if j["role"] == "baseline":   # identical to the runs in the released logs: dev_variant without --event-geometry
        args = ["--planner", "p2p_mpcc"] + args + ["--variant", BASELINE_VARIANT]
        script = ROOT / "mpc_plus" / "dev_variant.py"
    else:
        args = ["--planner", j["role"]] + args + ["--event-geometry", j["geometry"]]
        if j["role"] == "kmpc":
            args += ["--kmpc-cfg", j["kmpc_cfg"]]
        script = ROOT / "scripts" / "formal_run_v3.py"
    if j["dump"]:
        return [py, str(ROOT / "repro" / "dump_run.py"), "--dump", j["dump"], "--script", str(script)] + args
    return [py, str(script)] + args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="+", default=["final", "baseline", "gif"], choices=["final", "baseline", "gif"])
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--jobs-mpc", type=int, default=8, help="parallel MPC runs (Ver3, Baseline), 4 threads each")
    ap.add_argument("--jobs-pcd", type=int, default=4, help="parallel PC-Diffuser runs on the GPU")
    ap.add_argument("--cpu", action="store_true", help="no GPU: PC-Diffuser on the CPU (needs setup_env.sh --cpu)")
    ap.add_argument("--only", nargs="*", default=None, help="run only jobs whose output name contains one of these")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    for k in ("NUPLAN_DATA_ROOT", "NUPLAN_MAPS_ROOT"):
        if not os.environ.get(k):
            raise SystemExit(f"{k} is not set (see setup/fetch_nuplan.py)")
    runs = Path(a.runs).resolve()
    todo = [j for j in jobs(a.set, runs) if not Path(j["out"]).exists()
            and (a.only is None or any(s in Path(j["out"]).name or s in j["out"] for s in a.only))]
    py = str(ROOT / ".venv" / "bin" / "python")
    print(f"{len(todo)} runs to do in {runs}", flush=True)
    if a.dry_run:
        for j in todo[:5]:
            print(" ".join(command(j, py)))
        return
    (ROOT / "build").mkdir(exist_ok=True)
    env = dict(os.environ, NUPLAN_VERSION="nuplan-v1.1", NUPLAN_SPLIT="val", OMP_NUM_THREADS="4",
               OPENBLAS_NUM_THREADS="4", MKL_NUM_THREADS="4", PYTHONHASHSEED="0")
    env.pop("KMPC_CFG", None)
    cpuset = os.environ.get("REPRO_CPUSET")
    gpu = "" if a.cpu else os.environ.get("REPRO_GPU", "0")
    lock, done, fails = threading.Lock(), [0], []

    def run(j):
        out = Path(j["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        cmd = command(j, py)
        if cpuset:
            cmd = ["taskset", "-c", cpuset] + cmd
        env_j = dict(env, CUDA_VISIBLE_DEVICES=gpu if j["role"] == "pcd" else "")
        t0 = time.time()
        with open(str(out) + ".log", "w") as lf:
            rc = subprocess.run(cmd, cwd=ROOT / "build", env=env_j, stdout=lf, stderr=subprocess.STDOUT).returncode
        with lock:
            done[0] += 1
            if rc != 0 or not out.exists():
                fails.append(str(out))
            print(f"[{time.strftime('%H:%M:%S')}] {done[0]}/{len(todo)} rc={rc} {time.time() - t0:.0f}s "
                  f"{out.relative_to(runs)}", flush=True)

    pools = {"mpc": ThreadPoolExecutor(a.jobs_mpc), "pcd": ThreadPoolExecutor(a.jobs_pcd)}
    futs = [pools["pcd" if j["role"] == "pcd" else "mpc"].submit(run, j) for j in todo]
    for f in futs:
        f.result()
    if fails:
        print(f"{len(fails)} runs failed (see <run>.json.log); re-running this command retries them", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
