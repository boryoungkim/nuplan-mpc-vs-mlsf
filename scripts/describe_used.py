"""Fill time windows (start timestamp, duration, iterations, type, map) of used_scenarios.json tokens from the DBs."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = ROOT / "used_scenarios.json"
    d = json.loads(p.read_text())
    ver = os.environ.get("NUPLAN_VERSION", "nuplan-v1.1")
    from envctl.nuplan_data import load_scenario
    for t in d["tokens"]:
        if t["version"] != ver:
            continue
        sc = load_scenario(t["token"])
        t0 = sc.get_time_point(0).time_us
        t1 = sc.get_time_point(sc.get_number_of_iterations() - 1).time_us
        t["window"] = {"start_us": t0, "end_us": t1, "duration_s": round((t1 - t0) * 1e-6, 2),
                       "iterations": sc.get_number_of_iterations(), "scenario_type": sc.scenario_type,
                       "map": sc.map_api.map_name}
    p.write_text(json.dumps(d, indent=1) + "\n")


if __name__ == "__main__":
    main()
