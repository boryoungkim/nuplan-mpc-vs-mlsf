"""Tables for a development batch: native runs and the paired pilot (reads JSON outputs only).

    ../.venv/bin/python ../scripts/summarize_dev.py ../out/dev_v1.0
"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])


def ms(m, k):
    v = (m or {}).get("metric_scores", {}).get(k)
    return "-" if v is None else f"{v:.2f}"


def nat(m, k, s):
    return (m or {}).get("statistics", {}).get(k, {}).get(s)


rows = []
print("## native\n")
print("| run | token | status | steps | nuPlan score | at-fault (n) | drivable | progress | TTC | comfort | wall ms (mean) | MPCC success |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for f in sorted((d / "native").glob("*.json")):
    r = json.loads(f.read_text())
    m = r.get("nuplan_metrics") or {}
    sc = m.get("scenario_score")
    mp = r.get("mpcc_solver") or []
    print(f"| {f.stem} | {r['token'].split(':')[1]} | {r['status']} | {r['steps_run']} | "
          f"{'-' if sc is None else f'{sc:.3f}'} | {ms(m, 'no_ego_at_fault_collisions')} "
          f"({nat(m, 'no_ego_at_fault_collisions', 'number_of_all_at_fault_collisions')}) | "
          f"{ms(m, 'drivable_area_compliance')} | {ms(m, 'ego_progress_along_expert_route')} | "
          f"{ms(m, 'time_to_collision_within_bound')} | {ms(m, 'ego_is_comfortable')} | "
          f"{r['planner_wall_ms']['mean_after_first'] or 0:.0f} | "
          f"{(str(sum(x['success'] for x in mp)) + '/' + str(len(mp))) if mp else '-'} |")

print("\n## paired pilot (S2 initial gap x added observation delay)\n")
print("| planner | gap0 [m] | delay [steps] | status | event | t_trigger [s] | gap@trigger [m] | min gap before contact [m] | "
      "runner contact t [s] | nuPlan score | at-fault (n) | TTC | progress | comfort | MPCC success |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for sub in ["pilot_p2p", "pilot_pcd"]:
    for f in sorted((d / sub).glob("*_gap*_delay*.json"), key=lambda p: (float(p.stem.split("gap")[1].split("_")[0]), p.stem)):
        r = json.loads(f.read_text())
        o, ev, m = r["outcome"], r["event_record"], r.get("nuplan_metrics") or {}
        mp = r.get("mpcc_solver") or []
        sc = m.get("scenario_score")
        fmt = lambda v, n=2: "-" if v is None else f"{v:.{n}f}"  # noqa: E731
        print(f"| {r['manifest']['planner_name']} | {r['manifest']['event_set']['gap0_m']:g} | "
              f"{r['manifest']['env']['obs_delay_steps']} | {o['status']} | {'yes' if o['event_occurred'] else 'no'} | "
              f"{fmt(ev['t_trigger_s'], 1)} | {fmt(ev['gap_at_trigger_m'])} | {fmt(o.get('min_gap_target_before_contact_m'))} | "
              f"{fmt(o['runner_collision_t_s'], 1)} | {fmt(sc, 3)} | {ms(m, 'no_ego_at_fault_collisions')} "
              f"({nat(m, 'no_ego_at_fault_collisions', 'number_of_all_at_fault_collisions')}) | "
              f"{ms(m, 'time_to_collision_within_bound')} | {ms(m, 'ego_progress_along_expert_route')} | "
              f"{ms(m, 'ego_is_comfortable')} | {(str(sum(x['success'] for x in mp)) + '/' + str(len(mp))) if mp else '-'} |")
