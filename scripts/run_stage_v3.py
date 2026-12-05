"""v3 stage driver (scripts/formal_run_v3.py). Same rules as scripts/run_stage.py: every registered (entry x cell x planner x seed x rep) of one stage, one process per run (D10).

    NUPLAN_VERSION=nuplan-v1.1 .venv/bin/python scripts/run_stage.py --registration protocol/prereg_v1.json \
        --stage qualification --out out/formal_v1 --jobs-mpc 6 --jobs-pcd 3

Each run is scripts/formal_run.py, which does its own preflight (protocol/check.py) and appends the usage log.
Keys that already have a usage record are skipped unless check.py allows a rerun (runner_error within the registered
allowance, or an approved rerun record); the preflight decides, this driver only avoids launching obvious repeats.
Working directory is build/: pred2plan loads its compiled solver ./SCMPCC_1.so from there (the binary the diagnostics
used; generated once on 2026-11-13). Running elsewhere would make each process compile its own copy in place.
A process that exceeds --hard-timeout-s is killed and logged as planner_timeout (the step cap inside formal_run
normally fires first). Order: entries in manifest order, cells in registered order, planners in registered order.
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
sys.path.insert(0, str(ROOT))
from protocol.check import _read_jsonl, condition_key, record_usage, usage_path  # noqa: E402

CPU_SET = "0-15,32-47"   # shared server: the other user's jobs run on 16-31,48-63


def cell_tag(c):
    ev = "S6" if c["event"] == "none" else f"{c['event']}{c['level']}"
    mu = "muoff" if c["mu"] is None else f"mu{c['mu']:g}"
    tr = "R" if c["traffic"] == "reactive" else "NR"
    return f"{ev}_{mu}_od{c['obs_delay_steps']}_{c['actuation']}_{tr}_{c['controller']}"


def jobs_for(reg, stage):
    st = reg["stages"][stage]
    man = json.loads((ROOT / reg["datasets"][st["dataset"]]["manifest"]).read_text())
    out = []
    for e in man["entries"]:
        tok = f'{e["log"]}:{e["token"]}'
        for c in st["cells"]:
            if c["event"] != "none" and f'{c["event"]}{c["level"]}' in (e.get("excluded_units") or []):
                continue     # v3.1 planner-free geometry exclusion: absent for every planner, not run
            for p in st["planners"]:
                for s in st["seeds"]:
                    for r in range(st["reps"]):
                        out.append({"planner": p, "token": tok, "condition": c, "seed": s, "rep": r})
    return out


def already(reg, stage, j):
    key = {"stage": stage, "planner": j["planner"], "token": j["token"], "condition": condition_key(j["condition"]),
           "seed": j["seed"], "rep": j["rep"]}
    prev = [u for u in _read_jsonl(usage_path(ROOT, reg)) if all(u.get(k) == v for k, v in key.items())]
    if not prev:
        return False
    n_err = sum(1 for u in prev if u.get("status") == "runner_error")
    allow = int(reg["stages"][stage].get("max_reruns_on_runner_error") or 0)
    return not (n_err == len(prev) and n_err <= allow)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registration", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs-mpc", type=int, default=6)
    ap.add_argument("--jobs-pcd", type=int, default=3)
    ap.add_argument("--jobs-kmpc", type=int, default=8)
    ap.add_argument("--threads", default="4")
    ap.add_argument("--hard-timeout-s", type=int, default=4 * 3600)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    reg_path = Path(a.registration).resolve()
    reg = json.loads(reg_path.read_text())
    jobs = jobs_for(reg, a.stage)
    todo = [j for j in jobs if not already(reg, a.stage, j)]
    out_dir = Path(a.out) / a.stage
    out_dir.mkdir(parents=True, exist_ok=True)
    log_f = open(out_dir / "driver.log", "a")
    lock = threading.Lock()

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with lock:
            print(line, flush=True)
            log_f.write(line + "\n")
            log_f.flush()

    log(f"stage {a.stage}: {len(jobs)} registered runs, {len(todo)} to launch")
    if a.dry_run:
        for j in todo[:5]:
            log(json.dumps(j))
        return
    env = dict(os.environ, OMP_NUM_THREADS=a.threads, OPENBLAS_NUM_THREADS=a.threads, MKL_NUM_THREADS=a.threads,
               NUPLAN_VERSION=os.environ.get("NUPLAN_VERSION", "nuplan-v1.1"), PYTHONHASHSEED="0")
    py = str(ROOT / ".venv" / "bin" / "python")
    done = {"n": 0}

    def run(j):
        name = f'{j["planner"]}_{j["token"].split(":")[1]}_{cell_tag(j["condition"])}_s{j["seed"]}_r{j["rep"]}.json'
        out = out_dir / name
        cmd = ["taskset", "-c", CPU_SET, py, str(ROOT / "scripts" / "formal_run_v3.py"), "--protocol-stage", a.stage,
               "--registration", str(reg_path), "--planner", j["planner"], "--token", j["token"],
               "--condition", json.dumps(j["condition"]), "--seed", str(j["seed"]), "--rep", str(j["rep"]),
               "--out", str(out)]
        t0 = time.time()
        with open(str(out) + ".log", "w") as lf:
            # MPC runs on CPU (as in the diagnostics; pred2plan builds an invalid device string from a set GPU list)
            env_j = dict(env, CUDA_VISIBLE_DEVICES="" if j["planner"] in ("p2p_mpcc", "kmpc") else "0")
            p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env_j, cwd=str(ROOT / "build"))
            try:
                rc = p.wait(timeout=a.hard_timeout_s)
            except subprocess.TimeoutExpired:
                p.kill()
                rc = "killed"
                pre_f = Path(str(out) + ".pre.json")
                if pre_f.exists():
                    record_usage(ROOT, reg_path, json.loads(pre_f.read_text()), "planner_timeout", str(out))
        tail = ""
        try:
            tail = Path(str(out) + ".log").read_text().strip().splitlines()[-1][:300]
        except Exception:  # noqa: BLE001
            pass
        with lock:
            done["n"] += 1
            k = done["n"]
        log(f"{k}/{len(todo)} rc={rc} {time.time() - t0:.0f}s {name} | {tail}")

    # one pool per planner so a full MPC queue never idles the GPU slots (and the reverse)
    pools = {"p2p_mpcc": ThreadPoolExecutor(max_workers=a.jobs_mpc), "pcd": ThreadPoolExecutor(max_workers=a.jobs_pcd),
             "kmpc": ThreadPoolExecutor(max_workers=a.jobs_kmpc)}
    futs = [pools[j["planner"]].submit(run, j) for j in todo]
    for f in futs:
        f.result()
    for p in pools.values():
        p.shutdown()
    log(f"stage {a.stage}: finished")


if __name__ == "__main__":
    main()
