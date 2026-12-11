#!/usr/bin/env bash
# One command from a clean checkout to the report's tables and GIFs, checked against the committed results/.
#
#   ./reproduce.sh               full: environment, nuPlan data (7.1 GB), all 2,349 simulations, tables, GIFs
#                                (about 10-12 h on 1 GPU + 32 CPU threads, estimated; see README "Reproduce")
#   ./reproduce.sh --quick       environment, 2 nuPlan logs, the 9 GIF simulations, GIFs; the 9 runs are compared
#                                with the released logs and the tables are rebuilt from the released logs (~10 min)
#   ./reproduce.sh --from-logs   tables and GIFs from the released run logs only: no simulation, no nuPlan data,
#                                small Python environment (~3 min)
# Every mode also rebuilds the dev set tables (results/dev_tables.*) from the released dev logs; the dev set is not
# re-simulated.
# Options: --cpu (no NVIDIA GPU), --jobs-mpc N (default 8), --jobs-pcd N (default 4).
# NUPLAN_DATA_ROOT / NUPLAN_MAPS_ROOT: an existing nuPlan copy to use instead of downloading into data/nuplan.
# Outputs: runs/ (new simulations), released/ (downloaded logs), reproduced/ (tables, CSV, GIFs).
# The last lines say whether the reproduced tables are identical to the committed results/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
MODE=full CPU="" JM=8 JP=4
while [ $# -gt 0 ]; do
  case "$1" in
    --quick) MODE=quick ;;
    --from-logs) MODE=from-logs ;;
    --cpu) CPU=--cpu ;;
    --jobs-mpc) JM="$2"; shift ;;
    --jobs-pcd) JP="$2"; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac
  shift
done
OUT=reproduced
RUNS=runs
mkdir -p "$OUT"

if [ "$MODE" = from-logs ]; then
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.13.1/install.sh | sh
  [ -x .venv-analysis/bin/python ] || uv venv --quiet --python 3.12.15 .venv-analysis
  uv pip install --quiet --python .venv-analysis/bin/python --no-deps -r setup/requirements-analysis.lock
  PY=.venv-analysis/bin/python
else
  bash setup/setup_env.sh $CPU
  PY=.venv/bin/python
  if [ -z "${NUPLAN_DATA_ROOT:-}" ]; then
    if [ "$MODE" = quick ]; then
      LOGS=$(python3 -c "import json; print(' '.join(sorted({s['token'].split(':')[0] for s in json.load(open('repro/gif_scenes.json'))['scenes'].values()})))")
      python3 setup/fetch_nuplan.py --dest data/nuplan --only $LOGS
    else
      python3 setup/fetch_nuplan.py --dest data/nuplan
    fi
    export NUPLAN_DATA_ROOT="$PWD/data/nuplan" NUPLAN_MAPS_ROOT="$PWD/data/nuplan/maps"
  fi
  export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$NUPLAN_DATA_ROOT/maps}"
fi

case "$MODE" in
  full)
    "$PY" repro/run.py --set final baseline gif --runs "$RUNS" --jobs-mpc "$JM" --jobs-pcd "$JP" $CPU
    python3 setup/fetch_logs.py --dest released --asset dev dev_ext ;;
  quick)
    "$PY" repro/run.py --set gif --runs "$RUNS" --jobs-mpc "$JM" --jobs-pcd "$JP" $CPU
    python3 setup/fetch_logs.py --dest released
    "$PY" repro/compare_runs.py --new "$RUNS" --ref released/runs --out "$OUT/quick_run_check.json"
    RUNS=released/runs ;;   # tables from the released logs; GIFs from the 9 new runs
  from-logs)
    python3 setup/fetch_logs.py --dest released
    RUNS=released/runs ;;
esac

GIFRUNS=runs/gif
[ "$MODE" = from-logs ] && GIFRUNS=released/runs/gif
echo "== tables"
"$PY" scripts/final_gate_v4.py --registration protocol/prereg_v4.json --runs "$RUNS/final" --out "$OUT/gate_v4.json"
"$PY" analysis/nuplan_score_v4.py --runs "$RUNS/final" --out "$OUT/nuplan_score_v4"
"$PY" analysis/table_3way.py --runs "$RUNS/final" --baseline-runs "$RUNS/baseline" --out "$OUT/table_3way"
"$PY" analysis/report_tables.py --runs "$RUNS/final" --baseline-runs "$RUNS/baseline" --results "$OUT"
"$PY" analysis/dev_tables.py --runs released/runs/dev --out "$OUT/dev_tables"
"$PY" analysis/dev_tables_ext.py --runs released/runs/dev --out "$OUT/dev_tables_ext"
echo "== GIFs"
"$PY" analysis/render_gifs.py --runs "$GIFRUNS" --out "$OUT/gifs"
echo "== check against results/"
"$PY" repro/check_results.py --new "$OUT" --ref results
