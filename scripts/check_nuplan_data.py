"""Check that the downloaded nuPlan maps + DB are where nuplan-devkit expects them (read-only).

    NUPLAN_DATA_ROOT=/data/jadebr/nuplan/dataset NUPLAN_MAPS_ROOT=/data/jadebr/nuplan/dataset/maps \
        ../.venv/bin/python ../scripts/check_nuplan_data.py [split=mini]
"""
import os
import sqlite3
import sys
from pathlib import Path

split = sys.argv[1] if len(sys.argv) > 1 else "mini"
root = Path(os.environ["NUPLAN_DATA_ROOT"])
maps = Path(os.environ["NUPLAN_MAPS_ROOT"])
ok = True

js = maps / "nuplan-maps-v1.0.json"
print(f"[maps] {js}: {'OK' if js.exists() else 'MISSING'}")
ok &= js.exists()
for loc in ["sg-one-north", "us-ma-boston", "us-nv-las-vegas-strip", "us-pa-pittsburgh-hazelwood"]:
    g = list((maps / loc).glob("*/map.gpkg"))
    print(f"[maps] {loc}: {g[0] if g else 'MISSING'}")
    ok &= bool(g)

db_dir = root / os.environ.get("NUPLAN_VERSION", "nuplan-v1.1") / "splits" / split
dbs = sorted(db_dir.glob("*.db"))
print(f"[db] {db_dir}: {len(dbs)} .db files")
ok &= len(dbs) > 0
if dbs:
    con = sqlite3.connect(f"file:{dbs[0]}?mode=ro", uri=True)
    n = con.execute("select count(*) from scenario_tag").fetchone()[0]
    loc = con.execute("select location from log").fetchone()
    con.close()
    print(f"[db] first: {dbs[0].name}  location={loc[0] if loc else None}  scenario_tags={n}")

if ok:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    m = get_maps_api(str(maps), "nuplan-maps-v1.0", "us-nv-las-vegas-strip")
    m.initialize_all_layers()
    print("[devkit] map API loads: us-nv-las-vegas-strip OK")
print("ALL OK" if ok else "SOMETHING MISSING")
