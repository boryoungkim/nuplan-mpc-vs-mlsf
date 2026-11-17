"""ML-only runs on the discovery (CAND) logs: S6 reactive reference + the five selected cells (addendum
protocol/v311/ADD_ML_ONLY.md). Same launch settings as the registered PC-Diffuser runs (scripts/run_stage_v3.py):
taskset 0-15,32-47, threads 4, GPU 0, cwd build/, one run per process. Existing outputs are skipped.

    run_cand.py [--workers 5] [--dry-run]"""
import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

R = Path(__file__).resolve().parents[1]
MAN = R / "protocol/v3/manifests/discovery_v3.json"
OUT = R / "out/ml_only/cand"
SEL = ["0", "8", "18", "28", "39"]
S6R = {"actuation": "native", "controller": "common", "event": "none", "level": None, "mu": 0.9, "obs_delay_steps": 0,
       "threads": "4", "traffic": "reactive"}


def jobs():
    cells = {str(r["cell"]): r["condition"] for r in json.loads((R / "out/formal_v3/analysis_v302.json").read_text())["vuln_search"]["cells"]}
    cells["S6R"] = S6R
    geo = {r["token"]: r for r in json.loads((R / "protocol/v301/geometry_discovery.json").read_text())["entries"]}
    out = []
    for c in ["S6R"] + SEL:
        cond = cells[c]
        for e in json.loads(MAN.read_text())["entries"]:
            if cond["event"] in ("S2", "S3") and geo[e["token"]][cond["event"] + cond["level"]]["class"] == "exclude":
                continue
            out.append({"cell": c, "token": f"{e['log']}:{e['token']}", "cond": cond,
                        "out": str(OUT / f"pcd_cbf_off_c{c}_{e['token']}.json")})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    js = jobs()
    todo = [j for j in js if not Path(j["out"]).exists()]
    print(f"{len(js)} runs, {len(todo)} to launch", flush=True)
    if a.dry_run:
        return
    env = dict(os.environ, NUPLAN_VERSION="nuplan-v1.1", NUPLAN_SPLIT="val", NUPLAN_DATA_ROOT="/data/jadebr/nuplan/dataset",
               NUPLAN_MAPS_ROOT="/data/jadebr/nuplan/dataset/maps", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
               MKL_NUM_THREADS="4", PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="0")
    OUT.mkdir(parents=True, exist_ok=True)

    def run(j):
        cmd = ["taskset", "-c", "0-15,32-47", str(R / ".venv/bin/python"), str(R / "ml_only/dev_ml_only.py"),
               "--planner", "pcd", "--token", j["token"], "--condition", json.dumps(j["cond"]), "--manifest", str(MAN),
               "--out", j["out"]]
        with open(j["out"] + ".log", "w") as lf:
            rc = subprocess.run(cmd, cwd=str(R / "build"), env=env, stdout=lf, stderr=subprocess.STDOUT).returncode
        print(Path(j["out"]).name, rc, flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(run, todo))
    print("all done", flush=True)


if __name__ == "__main__":
    main()
