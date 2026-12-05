"""v4 final gate: KMPC lane-keep Ver4 (planner kmpc) vs PC-Diffuser (planner pcd) on FINAL bundle A.

    .venv/bin/python scripts/final_gate_v4.py --registration protocol/prereg_v4.json --runs out/final_v4/final \
        --out out/final_v4/gate_v4.json          # also writes gate_v4.md next to it

Rule = Design Doc validation gate with the user decisions of 2026-12-05 (protocol/v4/CHANGE_v4.md):
  episodes   registered final stage = manifest entries x cells, minus each entry's excluded_units (absent, not missing)
  metrics    per episode (registered v3 definitions): col = at-fault collision, cmf = nuPlan ego_is_comfortable fails,
             drv = nuPlan drivable_area_compliance fails, ab = abnormal stop, prog = progress until the first at-fault
             collision. Planner-side failure (planner_exception / planner_timeout / invalid_output) = violation on every
             binary metric and progress 0.
  rows       S1-S5 pooled (reactive event cells), each event S1..S5, S6 reactive. In each row, on the pairs present for
             both planners: col K < P, or K = P = 0; mean prog K >= P; cmf, drv, ab K <= P (counts on the same episodes).
  also       KMPC planner-side failures = 0 over every judged episode.
  missing    no result after the registered rerun allowance; a row with > 5 % of its registered pairs missing is
             inconclusive.
  verdict    FAIL if any judged item fails; else INCONCLUSIVE if any row is inconclusive; else PASS.
Report only: exact two-sided sign test per row and metric, per environment, per cell, S6 nonreactive, nuPlan score.
"""
import argparse
import json
import math
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ("col", "cmf", "drv", "ab")
NAME = {"col": "책임 충돌", "cmf": "승차감 위반", "drv": "도로 이탈", "ab": "비정상 정지", "prog": "평균 진행률"}
PLANNER_FAIL = ("planner_exception", "planner_timeout", "invalid_output")
ENV = {(0.9, 0, "native"): "기준", (0.275, 0, "native"): "저마찰", (0.9, 3, "native"): "관측지연",
       (0.9, 0, "dead1_tau0.3"): "구동지연"}
MISSING_MAX = 0.05


def cell_tag(c):      # same as scripts/run_stage_v3.py
    ev = "S6" if c["event"] == "none" else f"{c['event']}{c['level']}"
    mu = "muoff" if c["mu"] is None else f"mu{c['mu']:g}"
    tr = "R" if c["traffic"] == "reactive" else "NR"
    return f"{ev}_{mu}_od{c['obs_delay_steps']}_{c['actuation']}_{tr}_{c['controller']}"


def metrics(r):
    """Result JSON (or a bare status string for a run without JSON) -> per-episode values; None = missing."""
    if r is None:
        return None
    status = r if isinstance(r, str) else r["outcome"].get("status")
    if status in PLANNER_FAIL:
        return dict(col=1, cmf=1, drv=1, ab=1, prog=0.0, fail=1, status=status)
    if status != "ok":
        return None                                 # runner_error: infrastructure, not the planner
    o = r["outcome"]
    m = (r.get("nuplan_metrics") or {}).get("metric_scores") or {}
    return dict(col=int(bool(o.get("at_fault"))), cmf=int(m.get("ego_is_comfortable") not in (None, 1, 1.0)),
                drv=int(m.get("drivable_area_compliance") not in (None, 1, 1.0)), ab=int(bool(o.get("abnormal_stop"))),
                prog=float(o.get("progress_until_first_at_fault") or 0.0), fail=0, status=status,
                score=(r.get("nuplan_metrics") or {}).get("scenario_score"))


def sign_p(x, y):
    n = x + y
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(x, y) + 1)) / 2 ** n)


def judge_row(eps):
    """eps: list of dict(K=metrics|None, P=metrics|None). Returns the row summary with per-metric verdicts."""
    n_reg = len(eps)
    q = [e for e in eps if e["K"] and e["P"]]
    miss = n_reg - len(q)
    row = {"registered": n_reg, "pairs": len(q), "missing": miss,
           "inconclusive": n_reg > 0 and miss / n_reg > MISSING_MAX, "K": {}, "P": {}, "pass": {}, "sign_test": {}}
    for k in BIN:
        a, b = sum(e["K"][k] for e in q), sum(e["P"][k] for e in q)
        row["K"][k], row["P"][k] = a, b
        row["pass"][k] = (a < b or a == b == 0) if k == "col" else a <= b
        x = sum(1 for e in q if e["K"][k] and not e["P"][k])
        y = sum(1 for e in q if e["P"][k] and not e["K"][k])
        row["sign_test"][k] = {"K_only": x, "P_only": y, "p_two_sided": sign_p(x, y)}
    mk = st.mean(e["K"]["prog"] for e in q) if q else None
    mp = st.mean(e["P"]["prog"] for e in q) if q else None
    row["K"]["prog"], row["P"]["prog"] = mk, mp
    row["pass"]["prog"] = mk is not None and mk >= mp
    x = sum(1 for e in q if e["K"]["prog"] > e["P"]["prog"])
    y = sum(1 for e in q if e["K"]["prog"] < e["P"]["prog"])
    row["sign_test"]["prog"] = {"K_higher": x, "P_higher": y, "p_two_sided": sign_p(x, y)}
    row["K"]["planner_fail"] = sum(e["K"]["fail"] for e in q)
    row["P"]["planner_fail"] = sum(e["P"]["fail"] for e in q)
    return row


def gate(episodes):
    """episodes: list of dict(event, level, env, traffic, cell, K, P). Returns the full verdict structure."""
    judged = [e for e in episodes if e["traffic"] == "reactive"]
    rows = {"S1-S5": judge_row([e for e in judged if e["event"] != "none"])}
    for ev in ("S1", "S2", "S3", "S4", "S5"):
        rows[ev] = judge_row([e for e in judged if e["event"] == ev])
    rows["S6"] = judge_row([e for e in judged if e["event"] == "none"])
    k_fail = sum(1 for e in judged if e["K"] and e["K"]["fail"])
    failed = [f"{r} {NAME[k]}" for r, v in rows.items() if v["registered"] for k in ("col", "prog", "cmf", "drv", "ab")
              if not v["pass"][k]]
    if k_fail:
        failed.append(f"KMPC 실행 실패 {k_fail}회")
    inconc = [r for r, v in rows.items() if v["inconclusive"]]
    verdict = "FAIL" if failed else ("INCONCLUSIVE" if inconc else "PASS")
    report = {"by_env": {}, "by_cell": {}}
    for env in ENV.values():
        report["by_env"][env] = judge_row([e for e in judged if e["event"] != "none" and e["env"] == env])
    for cell in sorted({e["cell"] for e in episodes}):
        report["by_cell"][cell] = judge_row([e for e in episodes if e["cell"] == cell])
    report["S6_nonreactive"] = judge_row([e for e in episodes if e["traffic"] == "nonreactive"])
    return {"verdict": verdict, "failed_items": failed, "inconclusive_rows": inconc, "kmpc_planner_fail": k_fail,
            "rows": rows, "report_only": report}


def registered_episodes(reg, runs_dir, stage="final"):
    stg = reg["stages"][stage]
    man = json.loads((ROOT / reg["datasets"][stg["dataset"]]["manifest"]).read_text())
    usage = {}
    up = ROOT / "protocol" / "usage" / f"{reg['protocol_id']}-{reg['version']}.jsonl"
    if up.exists():
        for line in up.read_text().splitlines():
            if line.strip():
                u = json.loads(line)
                if u.get("stage") == stage:
                    usage.setdefault((u["planner"], u["token"], u["condition"]), []).append(u.get("status"))
    from protocol.check import condition_key
    out = []
    for e in man["entries"]:
        tok = f'{e["log"]}:{e["token"]}'
        for c in stg["cells"]:
            if c["event"] != "none" and f'{c["event"]}{c["level"]}' in (e.get("excluded_units") or []):
                continue
            ep = {"token": tok, "event": c["event"], "level": c["level"], "traffic": c["traffic"],
                  "env": ENV.get((c["mu"], c["obs_delay_steps"], c["actuation"]), "기타"), "cell": cell_tag(c)}
            for key, planner in (("K", "kmpc"), ("P", "pcd")):
                f = Path(runs_dir) / f"{planner}_{e['token']}_{cell_tag(c)}_s0_r0.json"
                r = json.loads(f.read_text()) if f.exists() else None
                if r is None:   # killed by the driver's hard timeout: no JSON, usage record planner_timeout
                    sts = usage.get((planner, tok, condition_key(c)), [])
                    r = "planner_timeout" if "planner_timeout" in sts else None
                ep[key] = metrics(r)
            out.append(ep)
    return out


def fmt(v):
    return "-" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))


def markdown(res, title):
    L = [f"# {title}", "", f"**판정: {res['verdict']}**", ""]
    if res["failed_items"]:
        L += ["못 넘은 항목: " + ", ".join(res["failed_items"]), ""]
    if res["inconclusive_rows"]:
        L += ["판정 불가 행 (결측 > 5 %): " + ", ".join(res["inconclusive_rows"]), ""]
    L += ["값 = KMPC / PC-Diffuser. ✗ = 기준 미달. 책임 충돌은 더 적거나 둘 다 0, 진행률은 같거나 높음, 나머지는 같거나 적음.", "",
          "| 범위 | 짝 | 책임 충돌 | 평균 진행률 | 승차감 위반 | 도로 이탈 | 비정상 정지 |", "|---|---|---|---|---|---|---|"]
    for r, v in res["rows"].items():
        cells = [f"{fmt(v['K'][k])} / {fmt(v['P'][k])}{'' if v['pass'][k] else ' ✗'}"
                 for k in ("col", "prog", "cmf", "drv", "ab")]
        L.append(f"| {r} | {v['pairs']}/{v['registered']} | " + " | ".join(cells) + " |")
    L += ["", f"KMPC 실행 실패: {res['kmpc_planner_fail']}회 (0이어야 통과)", "",
          "## 보고용 (판정에 안 씀)", "", "### 짝 부호 검정 (S1–S5 합산, 양측)", ""]
    for k, t in res["rows"]["S1-S5"]["sign_test"].items():
        L.append(f"- {NAME[k]}: " + ", ".join(f"{a} {b}" for a, b in t.items()))
    L += ["", "### 환경별 (S1–S5)", "", "| 환경 | 짝 | 책임 충돌 | 평균 진행률 | 승차감 위반 | 도로 이탈 | 비정상 정지 |",
          "|---|---|---|---|---|---|---|"]
    for env, v in res["report_only"]["by_env"].items():
        L.append(f"| {env} | {v['pairs']} | " + " | ".join(f"{fmt(v['K'][k])} / {fmt(v['P'][k])}"
                                                           for k in ("col", "prog", "cmf", "drv", "ab")) + " |")
    v = res["report_only"]["S6_nonreactive"]
    L += ["", f"S6 비반응 ({v['pairs']}짝): " + ", ".join(f"{NAME[k]} {fmt(v['K'][k])} / {fmt(v['P'][k])}"
                                                     for k in ("col", "prog", "cmf", "drv", "ab"))]
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registration", required=True)
    ap.add_argument("--runs", required=True, help="directory with <planner>_<token>_<cell>_s0_r0.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import sys
    sys.path.insert(0, str(ROOT))
    reg = json.loads(Path(a.registration).read_text())
    res = gate(registered_episodes(reg, a.runs))
    res["registration"] = a.registration
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1))
    md = Path(a.out).with_suffix(".md")
    md.write_text(markdown(res, f"최종 gate v4 — KMPC 차로 유지 Ver4 vs PC-Diffuser ({reg['version']}, FINAL)"),
                  encoding="utf-8")
    print(res["verdict"], res["failed_items"], "->", md)


if __name__ == "__main__":
    main()
