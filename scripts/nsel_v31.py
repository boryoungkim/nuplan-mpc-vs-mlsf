"""v3.1 n_sel by the registered rule (prereg final_eval_procedure.n_sel_rule) + a sensitivity table (report only)."""
import json, sys, time
from pathlib import Path
R = Path('/home/jadebr/2026-2-AD-control/term_project/nuplan_poc')
sys.path.insert(0, str(R / 'scripts'))
import final_verdict_v3 as fv
a = json.loads((R / 'out/formal_v3/analysis_v302.json').read_text())
rows = {r['cell']: r for r in a['vuln_search']['cells']}
cells = []
for s in a['vuln_search']['verdict']['selected']:
    r = rows[s['cell']]; n = r['n_logs']
    em = len(r['raw']['fail_logs']['p2p_mpcc']) / n; es = len(r['raw']['fail_logs']['pcd']) / n
    cells.append({"cell": s['cell'], "ev_mpc": em, "ev_plus": es, "f_mlsf": es, "f_plus": es})
print('planning values', cells, flush=True)
t = time.time()
res = fv.choose_n_sel(cells, 'collision', n_min=20, n_max=177, target=0.8, sims=1000, b=2000)
print('registered rule: n_sel', res['n_sel'], 'reached', res['reached'], 'lower limits', res['lower_limits'],
      'trace', [(x['n_logs'], round(x['power'], 3)) for x in res['trace']], f'{time.time()-t:.0f}s', flush=True)
sens = []
for f_plus in (0.02, 0.05):
    for n in (20, 40, 60, 100, 177):
        c2 = [dict(c, ev_plus=f_plus, f_plus=f_plus) for c in cells]
        r = fv.simulate_power(n, c2, sims=300, b=1000, track='collision')
        sens.append({"mpc_plus_failure": f_plus, "n_logs": n, "power": round(r['power'], 3),
                     "sup": round(r.get('superiority_power', float('nan')), 3) if 'superiority_power' in r else None,
                     "ni": round(r.get('noninferiority_power', float('nan')), 3) if 'noninferiority_power' in r else None})
        print('sensitivity', sens[-1], flush=True)
json.dump({"planning_cells": cells, "registered": {k: res[k] for k in ('n_sel', 'reached', 'lower_limits')},
           "trace": res['trace'], "sensitivity_report_only": sens}, open(R / 'protocol/v31/nsel_v31.json', 'w'), indent=1, default=str)
