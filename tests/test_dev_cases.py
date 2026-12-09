"""dev/cases.json must list the dev set: 20 discovery logs x 40 reactive cells of v3 vuln_search minus the v3.0.1
geometry exclusions = 752 cases, each with a run file for every planner. No logs needed."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "dev")]
import build_dev_logs as B  # noqa: E402

CASES = json.loads((ROOT / "dev" / "cases.json").read_text())


def _registration():
    reg301 = json.loads((ROOT / "protocol/prereg_v3.0.1.json").read_text())
    reg3 = json.loads((ROOT / reg301["reuse"]["v3_results"]["registration"]).read_text())
    st = reg3["stages"]["vuln_search"]
    man = json.loads((ROOT / reg3["datasets"][st["dataset"]]["manifest"]).read_text())
    geo = json.loads((ROOT / reg301["reuse"]["v3_results"]["geometry"]).read_text())
    excl = {(r["log"], k) for r in geo["entries"] for k in ("S2L1", "S2L2", "S3L1", "S3L2") if r[k]["class"] == "exclude"}
    return st, man, excl


def test_case_list_is_the_registered_dev_set():
    st, man, excl = _registration()
    want = set()
    for ci, c in enumerate(st["cells"]):
        if c["traffic"] != "reactive":
            continue
        for e in man["entries"]:
            if (e["log"], f'{c["event"]}{c["level"]}') not in excl:
                want.add((ci, f'{e["log"]}:{e["token"]}'))
    got = [(c["cell"], c["token"]) for c in CASES["cases"]]
    assert len(got) == len(set(got)) == CASES["n_cases"] == 752
    assert set(got) == want
    assert len(man["entries"]) * 40 - len(excl) * 4 == 752


def test_every_case_has_all_planners_and_its_cell():
    st, _, _ = _registration()
    for c in CASES["cases"]:
        cell = st["cells"][c["cell"]]
        assert c["tag"] == B.cell_tag(cell)
        assert (c["scenario"], c["level"]) == (cell["event"], cell["level"])
        assert c["file"] == f'{c["token"].split(":")[1]}_{c["tag"]}.json'
        assert set(c["source"]) == set(c["sha256"]) == set(B.PLANNERS)
        assert all(len(h) == 64 for h in c["sha256"].values())
