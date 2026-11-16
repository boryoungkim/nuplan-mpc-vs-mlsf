"""Pre-run protocol check for nuPlan runs (development diagnostics and formal stages).

A runner calls preflight() before simulating and record_usage() after. A violation raises ProtocolError with every
reason found; the runner must then not run. What is checked (registration = protocol/*.json, schema nuplan-prereg/1):

  1 stage exists; every `required` field of the stage is filled (null / "TBD" anywhere inside = missing)
  2 status: formal stages need FROZEN, diagnostic registrations need APPROVED or FROZEN
  3 approval record exists and names the sha256 of this exact registration file
  4 commit tag exists; registration, approval record and every `frozen_paths` file are identical to that commit
  5 working tree: no modified tracked .py or frozen file, no untracked file outside the append-only logs
  6 upstream clones at the registered commits without tracked modifications; checkpoint sha256 as registered
  7 stage dataset manifest has the registered sha256; the token is in it
  8 formal stages: no dev-exposed log in the token or in any manifest; manifests overlap only where `reuse` allows
    diagnostic stages: the token's log must be dev-exposed (or "synthetic")
  9 requested planner / condition values / seed / rep are inside the stage's registered range; if the stage lists
   exact `cells`, the condition must equal one of them
 10 attempts (usage log): a new (stage, planner, token, condition, seed, rep) key runs once; a repeat of the same key
    runs only after runner errors (up to max_reruns_on_runner_error) or with an approved rerun record.
    Paired runs (other planner) and registered repetitions (other rep) are different keys and are allowed.
 11 final stage: implementation files match the approved final-candidate record

Results and usage history live outside the frozen files (out/, protocol/usage/, protocol/approvals/reruns/).

    python -m protocol.check --registration protocol/prereg_v1.json --stage qualification --validate
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = "nuplan-prereg/1"
APPEND_ONLY = ("protocol/usage/", "protocol/approvals/reruns/")
FORMAL_STAGES = ("qualification", "vuln_search", "candidate_select", "final")
RERUN_STAGE_PREFIX = "vuln_rerun_"   # v3.0.1: geometry-corrected reruns of vuln_search units (one stage per event x level)


class ProtocolError(RuntimeError):
    def __init__(self, reasons: List[str]):
        super().__init__("protocol check failed:\n  - " + "\n  - ".join(reasons))
        self.reasons = reasons


# ----------------------------------------------------------------------------------------------- helpers
def sha256_file(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _git(root: Path, *args: str, check: bool = True) -> str:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def _git_ok(root: Path, *args: str) -> Optional[str]:
    r = subprocess.run(["git", "-C", str(root), *args], capture_output=True)
    return r.stdout.decode("utf-8", "surrogateescape") if r.returncode == 0 else None


def _file_at(root: Path, rev: str, rel: str) -> Optional[bytes]:
    r = subprocess.run(["git", "-C", str(root), "show", f"{rev}:{rel}"], capture_output=True)
    return r.stdout if r.returncode == 0 else None


def _get(d: Any, dotted: str) -> Any:
    cur = d
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def missing_values(obj: Any, prefix: str = "") -> List[str]:
    """Paths of null / 'TBD' leaves (an empty dict or list counts as missing too)."""
    if obj is None or (isinstance(obj, str) and obj.strip().upper().startswith("TBD")):
        return [prefix or "<root>"]
    if isinstance(obj, dict):
        if not obj:
            return [prefix or "<root>"]
        out = []
        for k, v in obj.items():
            if k.startswith("_"):          # _note / _recommended fields are documentation, not values
                continue
            out += missing_values(v, f"{prefix}.{k}" if prefix else k)
        return out
    if isinstance(obj, list):
        if not obj:
            return [prefix or "<root>"]
        out = []
        for i, v in enumerate(obj):
            out += missing_values(v, f"{prefix}[{i}]")
        return out
    return []


def load_logs_from_manifest(p: Path) -> Dict[str, List[str]]:
    """Manifest = {"entries": [{"log": ..., "token": ...}, ...]} or used_scenarios.json style ("logs", "tokens")."""
    m = json.loads(Path(p).read_text())
    logs, toks = set(), set()
    for e in m.get("entries", []):
        logs.add(e["log"])
        toks.add(f'{e["log"]}:{e["token"]}' if ":" not in e["token"] else e["token"])
    for lg in m.get("logs", []):
        logs.add(lg["log"] if isinstance(lg, dict) else lg)
    for t in m.get("tokens", []):
        toks.add(t["token"] if isinstance(t, dict) else t)
    return {"logs": sorted(logs), "tokens": sorted(toks)}


def condition_key(c: Dict[str, Any]) -> str:
    return json.dumps(c, sort_keys=True)


def usage_path(root: Path, reg: Dict[str, Any]) -> Path:
    return root / "protocol" / "usage" / f'{reg["protocol_id"]}-{reg["version"]}.jsonl'


def rerun_path(root: Path, reg: Dict[str, Any]) -> Path:
    return root / "protocol" / "approvals" / "reruns" / f'{reg["protocol_id"]}-{reg["version"]}.jsonl'


def _read_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.exists():
        return []
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]


# ----------------------------------------------------------------------------------------------- checks
def validate_stage(reg: Dict[str, Any], stage: str) -> List[str]:
    """Check 1 only: which required values of this stage are still missing."""
    reasons = []
    st = reg.get("stages", {}).get(stage)
    if st is None:
        return [f"stage '{stage}' not in registration"]
    for path in st.get("required") or []:
        miss = missing_values(_get(reg, path), path)
        reasons += [f"required value missing: {m}" for m in miss]
    for path in ("planners", "seeds", "reps", "dataset"):
        reasons += [f"required value missing: stages.{stage}.{m}" for m in missing_values(st.get(path), path)]
    grid = st.get("grid")
    # inside a grid, null is a value (e.g. mu = null: no friction limit); TBD or an empty list is missing
    if not isinstance(grid, dict) or not grid:
        reasons.append(f"required value missing: stages.{stage}.grid")
    else:
        for k, vals in grid.items():
            if not isinstance(vals, list) or not vals or any(isinstance(v, str) and v.upper().startswith("TBD")
                                                             for v in vals):
                reasons.append(f"required value missing: stages.{stage}.grid.{k}")
    # optional exact cell list (e.g. one-factor-at-a-time designs): each cell uses every grid key, values inside grid
    cells = st.get("cells")
    if cells is not None:
        if not isinstance(cells, list) or not cells:
            reasons.append(f"required value missing: stages.{stage}.cells")
        elif isinstance(grid, dict) and grid:
            for i, c in enumerate(cells):
                if not isinstance(c, dict) or sorted(c) != sorted(grid):
                    reasons.append(f"stages.{stage}.cells[{i}] keys differ from grid keys")
                    continue
                for k, v in c.items():
                    if v not in grid[k]:
                        reasons.append(f"stages.{stage}.cells[{i}].{k}={v!r} outside grid")
    return reasons


def preflight(root: Path, registration: Path, stage: str, request: Dict[str, Any]) -> Dict[str, Any]:
    root = Path(root).resolve()
    registration = Path(registration)
    reg_rel = str(registration.resolve().relative_to(root))
    reg = json.loads(registration.read_text())
    reasons: List[str] = []
    if reg.get("schema") != SCHEMA:
        raise ProtocolError([f"schema is {reg.get('schema')!r}, expected {SCHEMA!r}"])
    kind = reg.get("kind")
    st = reg.get("stages", {}).get(stage)
    if st is None:
        raise ProtocolError([f"stage '{stage}' not in registration"])
    if kind == "formal" and stage not in FORMAL_STAGES and not stage.startswith(RERUN_STAGE_PREFIX):
        reasons.append(f"formal registration has unknown stage {stage}")

    # 1 required values
    reasons += validate_stage(reg, stage)

    # 2 status
    status = reg.get("status")
    if kind == "formal" and status != "FROZEN":
        reasons.append(f"status is {status}; formal runs need FROZEN")
    if kind == "diag" and status not in ("APPROVED", "FROZEN"):
        reasons.append(f"status is {status}; diagnostic runs need APPROVED")

    # 3 approval record
    reg_sha = sha256_file(registration)
    appr_rel = reg.get("approval_file")
    appr = None
    if not appr_rel or not (root / appr_rel).exists():
        reasons.append(f"approval record missing: {appr_rel}")
    else:
        appr = json.loads((root / appr_rel).read_text())
        if appr.get("registration_sha256") != reg_sha:
            reasons.append("approval record is for a different registration content (sha256 mismatch)")
        if not appr.get("approved_by") or not appr.get("date"):
            reasons.append("approval record lacks approved_by / date")

    # 4 commit tag and frozen files
    tag = reg.get("commit_tag")
    tag_sha = _git_ok(root, "rev-parse", "--verify", "-q", f"refs/tags/{tag}^{{commit}}") if tag else None
    tag_sha = tag_sha.strip() if tag_sha else None
    if not tag_sha:
        reasons.append(f"commit tag not found: {tag}")
    else:
        for rel in [reg_rel] + ([appr_rel] if appr_rel else []) + list(reg.get("frozen_paths") or []):
            at = _file_at(root, tag_sha, rel)
            if at is None:
                reasons.append(f"{rel} is not in commit {tag}")
            elif not (root / rel).exists() or (root / rel).read_bytes() != at:
                reasons.append(f"{rel} differs from commit {tag}")

    # 5 working tree
    porcelain = _git(root, "status", "--porcelain", "--untracked-files=all")
    frozen = set(reg.get("frozen_paths") or []) | {reg_rel} | ({appr_rel} if appr_rel else set())
    for line in porcelain.splitlines():
        code, rel = line[:2], line[3:].strip().strip('"')
        if code == "??":
            if not rel.startswith(APPEND_ONLY):
                reasons.append(f"untracked file: {rel}")
        elif rel in frozen or rel.endswith(".py"):
            reasons.append(f"uncommitted change: {rel}")

    # 6 upstream and checkpoints
    for name, u in (reg.get("upstream") or {}).items():
        p = root / u["path"]
        head = _git_ok(p, "rev-parse", "HEAD")
        if head is None or head.strip() != u["commit"]:
            reasons.append(f"upstream {name} at {head and head.strip()}, registered {u['commit']}")
        dirty = _git_ok(p, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            reasons.append(f"upstream {name} has tracked modifications")
    for name, c in (reg.get("checkpoints") or {}).items():
        p = (root / c["path"]).resolve()
        if not p.exists() or sha256_file(p) != c["sha256"]:
            reasons.append(f"checkpoint {name} missing or sha256 mismatch")

    # 7 manifest membership
    dev = load_logs_from_manifest(root / reg["dev_exposed"]) if reg.get("dev_exposed") else {"logs": [], "tokens": []}
    ds_key = st.get("dataset")
    token = request.get("token", "")
    log = token.split(":")[0] if ":" in token else token
    ds_sha = None
    if ds_key == "dev_exposed":
        ds = dev
        ds_sha = sha256_file(root / reg["dev_exposed"])
    elif ds_key:
        d = (reg.get("datasets") or {}).get(ds_key) or {}
        mp = d.get("manifest")
        if not mp or not (root / mp).exists():
            reasons.append(f"dataset manifest missing for {ds_key}: {mp}")
            ds = {"logs": [], "tokens": []}
        else:
            ds_sha = sha256_file(root / mp)
            if d.get("manifest_sha256") != ds_sha:
                reasons.append(f"dataset manifest {mp} sha256 differs from registration")
            ds = load_logs_from_manifest(root / mp)
    else:
        ds = {"logs": [], "tokens": []}
    if token != "synthetic" and token not in ds["tokens"]:
        reasons.append(f"token {token} is not in the {ds_key} manifest")

    # 8 dev exposure and split overlap
    if kind == "formal":
        if log in dev["logs"]:
            reasons.append(f"log {log} is dev-exposed; not allowed in formal stage {stage}")
        allowed = {frozenset(p) for p in ((reg.get("reuse") or {}).get("allowed_log_overlap") or [])}
        sets = {}
        for k, d in (reg.get("datasets") or {}).items():
            if d and d.get("manifest") and (root / d["manifest"]).exists():
                sets[k] = set(load_logs_from_manifest(root / d["manifest"])["logs"])
        for k, s in sets.items():
            bad = s & set(dev["logs"])
            if bad:
                reasons.append(f"dataset {k} contains dev-exposed logs: {sorted(bad)[:3]}")
        keys = sorted(sets)
        for i, a in enumerate(keys):
            for b in keys[i + 1:]:
                inter = sets[a] & sets[b]
                if inter and frozenset((a, b)) not in allowed:
                    reasons.append(f"datasets {a} and {b} share logs (not allowed): {sorted(inter)[:3]}")
    elif kind == "diag":
        if token != "synthetic" and log not in dev["logs"]:
            reasons.append(f"log {log} is not dev-exposed; diagnostics may use dev-exposed logs only")

    # 9 request inside the registered range
    if request.get("planner") not in (st.get("planners") or []):
        reasons.append(f"planner {request.get('planner')} not registered for {stage}")
    grid = st.get("grid") or {}
    cond = request.get("condition") or {}
    for k, v in cond.items():
        if k not in grid:
            reasons.append(f"condition key {k} not registered for {stage}")
        elif v not in grid[k]:
            reasons.append(f"condition {k}={v!r} outside registered values {grid[k]}")
    for k in grid:
        if k not in cond:
            reasons.append(f"condition key {k} missing from request")
    if isinstance(st.get("cells"), list) and cond not in st["cells"]:
        reasons.append(f"condition {condition_key(cond)} is not one of the registered cells of {stage}")
    if request.get("seed") not in (st.get("seeds") or []):
        reasons.append(f"seed {request.get('seed')} not registered for {stage}")
    reps = st.get("reps")
    if not isinstance(reps, int) or not (0 <= int(request.get("rep", -1)) < reps):
        reasons.append(f"rep {request.get('rep')} outside 0..{reps}")

    # 10 attempts
    key = {"stage": stage, "planner": request.get("planner"), "token": token,
           "condition": condition_key(cond), "seed": request.get("seed"), "rep": request.get("rep")}
    prev = [u for u in _read_jsonl(usage_path(root, reg)) if all(u.get(k) == v for k, v in key.items())]
    if prev:
        n_err = sum(1 for u in prev if u.get("status") == "runner_error")
        only_errors = n_err == len(prev)
        approved = [r for r in _read_jsonl(rerun_path(root, reg)) if all(r.get(k) == v for k, v in key.items())]
        if not ((only_errors and n_err <= int(st.get("max_reruns_on_runner_error", 0))) or len(approved) >= len(prev)):
            reasons.append(f"key already run {len(prev)}x ({[u.get('status') for u in prev]}); no rerun allowance")

    # 11 final candidate
    impl_commit = _git(root, "rev-parse", "HEAD").strip()
    if stage == "final":
        fc_rel = (reg.get("implementation") or {}).get("final_candidate_file")
        if not fc_rel or not (root / fc_rel).exists():
            reasons.append("final-candidate record missing")
        else:
            fc = json.loads((root / fc_rel).read_text())
            for rel, h in (fc.get("paths_sha256") or {}).items():
                if not (root / rel).exists() or sha256_file(root / rel) != h:
                    reasons.append(f"implementation file {rel} differs from the final-candidate record")
            if not fc.get("approved_by"):
                reasons.append("final-candidate record not approved")

    if reasons:
        raise ProtocolError(reasons)
    return {"protocol_id": reg["protocol_id"], "version": reg["version"], "kind": kind, "stage": stage,
            "registration": reg_rel, "registration_sha256": reg_sha, "protocol_commit": tag_sha, "commit_tag": tag,
            "implementation_commit": impl_commit, "dataset": ds_key, "dataset_manifest_sha256": ds_sha,
            "upstream": {k: v["commit"] for k, v in (reg.get("upstream") or {}).items()},
            "checkpoints": {k: v["sha256"] for k, v in (reg.get("checkpoints") or {}).items()},
            "attempt": len(prev) + 1, "usage_key": key}


def record_usage(root: Path, registration: Path, pre: Dict[str, Any], status: str, run_file: str) -> None:
    """status: ok | planner_exception | runner_error. Appended after the run (not a frozen file)."""
    reg = json.loads(Path(registration).read_text())
    p = usage_path(Path(root), reg)
    p.parent.mkdir(parents=True, exist_ok=True)
    rec = dict(pre["usage_key"])
    rec.update({"status": status, "attempt": pre["attempt"], "run_file": run_file,
                "protocol_commit": pre["protocol_commit"], "implementation_commit": pre["implementation_commit"],
                "time": time.strftime("%Y-%m-%dT%H:%M:%S")})
    with p.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def no_protocol_manifest(root: Path) -> Dict[str, Any]:
    """What a development run (no --protocol-stage) records instead."""
    head = _git_ok(root, "rev-parse", "HEAD")
    dirty = _git_ok(root, "status", "--porcelain", "--untracked-files=no")
    return {"stage": "development (no protocol check)", "implementation_commit": head.strip() if head else None,
            "tracked_changes": bool(dirty)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registration", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--validate", action="store_true", help="only list missing required values of the stage")
    ap.add_argument("--planner")
    ap.add_argument("--token")
    ap.add_argument("--condition", default="{}")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rep", type=int, default=0)
    a = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    if a.validate:
        miss = validate_stage(json.loads(Path(a.registration).read_text()), a.stage)
        print(json.dumps({"stage": a.stage, "missing": miss, "n_missing": len(miss)}, indent=1, ensure_ascii=False))
        sys.exit(1 if miss else 0)
    req = {"planner": a.planner, "token": a.token, "condition": json.loads(a.condition), "seed": a.seed, "rep": a.rep}
    try:
        print(json.dumps(preflight(root, Path(a.registration), a.stage, req), indent=1))
    except ProtocolError as e:
        print(str(e))
        sys.exit(2)


if __name__ == "__main__":
    main()
