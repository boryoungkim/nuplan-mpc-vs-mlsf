# MPC vs ML+SF under controlled events in nuPlan closed-loop simulation

Term project, 2026-2 Autonomous Driving Control. We compare three planners on real nuPlan scenes with injected
events (hard braking lead, cut-in, revealed stopped car, slow lead, blocked lane), low friction and delays:

- **KMPC**: our improved MPC (lane-keep Ver4, `kmpc_ver4/`), the candidate.
- **Baseline**: the public pred2plan MPCC with three defect fixes (`mpc_plus/patches.py`): the MPC before improvement.
- **ML+SF**: PC-Diffuser = Diffusion Planner (public weights) + safety filter (CBF).

The candidate, the scenes, the metrics and the pass rule were frozen in `protocol/prereg_v4.json` (git tag
`prereg/nuplan-mpc-vs-mlsf/v4`) before the FINAL run. **The registered gate verdict is FAIL**: KMPC has more at-fault
collisions than ML+SF (17 vs 6 over 740 event pairs).

## Results (FINAL set, 20 held-out scenes)

S1–S5 pooled, 740 pairs. Full tables with per-event and per-environment rows: [`results/tables.md`](results/tables.md).

| Planner | At-fault collisions | Mean progress | Comfort violations | Drivable-area violations | Abnormal stops | nuPlan score |
|---|---|---|---|---|---|---|
| KMPC (ours) | 17 | 0.527 | 168 | 3 | 12 | 0.793 |
| Baseline (MPC before improvement) | 138 | 0.487 | 155 | 28 | 105 | 0.591 |
| ML+SF (PC-Diffuser) | 6 | 0.539 | 187 | 4 | 16 | 0.805 |

- Registered gate (KMPC vs ML+SF, frozen rule): `results/gate_v4.md`, `results/gate_v4.json`. Verdict FAIL.
- Report only, registered before the run: sign tests, per-environment rows, S6 log replay, nuPlan score
  (`results/nuplan_score_v4.*`). Added after the verdict: the Baseline row (`results/table_3way.*`) and the GIFs.
- One row per episode and planner: `results/episodes.csv`.

| S1 lead brakes: Baseline collides | S2 cut-in, low friction: KMPC collides | S6 no event: KMPC leaves the route and stops |
|---|---|---|
| ![](results/gifs/S1_brake_616ee9ee.gif) | ![](results/gifs/S2_cutin_616ee9ee.gif) | ![](results/gifs/S6_route_453cd33f.gif) |

Each GIF shows KMPC | Baseline | ML+SF on the same FINAL scene and condition. `repro/gif_scenes.json` gives the rule
that picked each scene.

## Reproduce

One command from a clean checkout. Linux x86-64 with `git`, `gcc`, `curl`; an NVIDIA GPU for the full run.

```bash
./reproduce.sh               # full: setup, nuPlan data, all 2,349 simulations, tables, GIFs
./reproduce.sh --quick       # setup, 2 nuPlan logs, the 9 GIF simulations; tables from the released logs
./reproduce.sh --from-logs   # tables and GIFs from the released run logs only (no simulation, no nuPlan data)
```

| Mode | What runs | Download | Time on our machine |
|---|---|---|---|
| full | 780 units × {KMPC, Baseline, ML+SF} + 9 GIF runs | 7.1 GB nuPlan + 8 GB Python environment | ~10–12 h, estimated (the registered FINAL run alone took 8.4 h with 5 parallel PC-Diffuser runs on 1 GPU) |
| `--quick` | 9 GIF runs, compared run by run with the released logs | 1.6 GB nuPlan (maps + 2 logs) + 8 GB Python environment + 0.1 GB logs | 9 min measured with cached downloads; add the first-time download of ~10 GB |
| `--from-logs` | analysis only | 0.1 GB logs + small Python env | 2 min measured |

Options: `--cpu` (no GPU; PC-Diffuser then runs on the CPU and the full mode takes days), `--jobs-mpc N`,
`--jobs-pcd N`. Set `NUPLAN_DATA_ROOT` (and `NUPLAN_MAPS_ROOT`) to reuse an existing nuPlan v1.1 copy.

Every mode writes the tables and GIFs to `reproduced/`. It then compares the tables with the committed `results/` and
ends with `all result tables identical`. The tables and GIFs rebuilt from the released logs match `results/` byte for byte. A
re-simulated run on our machine is bit-identical to the released one; we checked this for all 9 GIF runs (KMPC,
Baseline and PC-Diffuser on GPU). On other hardware, MPC runs can drift by floating-point rounding and PC-Diffuser
is not bit-reproducible across GPU models. `repro/compare_runs.py` lists any run whose outcome or trajectory differs.

What `reproduce.sh` does, step by step:

1. `setup/setup_env.sh`: builds `.venv` (Python 3.12.15) from the lockfile `setup/requirements.lock` (exact pins,
   `--no-deps`). It clones the upstream planners at pinned commits (`setup/third_party.json`) and downloads the
   Diffusion Planner weights (pinned revision, sha256 checked). It also compiles pred2plan's solver
   `build/SCMPCC_1.so`.
2. `setup/fetch_nuplan.py`: downloads only the 20 FINAL logs and the maps out of the official nuPlan zips, checking
   each file's CRC. nuPlan may not be redistributed, so it is not in this repository. By downloading you accept the
   nuPlan terms of use.
3. `repro/run.py`: one process per simulation, resumable. These are the registered FINAL runs with the frozen
   settings, without the registration bookkeeping. `tests/test_repro_jobs.py` checks that its job list equals the
   registered stage.
4. `scripts/final_gate_v4.py` (registered verdict), `analysis/nuplan_score_v4.py`, `analysis/table_3way.py`,
   `analysis/report_tables.py`, `analysis/render_gifs.py`.
5. `repro/check_results.py`: compares the reproduced tables with `results/`.

The released run logs (`final_v4_runs.tar.xz`, 102 MB) are a release asset of this repository; `setup/release.json`
holds the URL and sha256, and `setup/fetch_logs.py` downloads them.

Tests (no nuPlan data needed): `.venv/bin/python -m pytest -q tests/` (118 tests).

## What was fixed before the results

| Item | Where |
|---|---|
| Candidate (KMPC lane-keep Ver4) and its settings | `protocol/prereg_v4.json` → `baselines.kmpc`, code sha256 in `protocol/v4/final_candidate_v4.json` |
| Scenes: 20 held-out nuPlan val scenes, never run before FINAL | `protocol/v31/manifests/final_A_v31.json` (fixed in v3.1, tag `prereg/nuplan-mpc-vs-mlsf/v3.1`) |
| Conditions: 5 events × 2 levels × 4 environments (reactive traffic) + S6 reactive + S6 log replay; seed 0, 1 run | `protocol/prereg_v4.json` → `stages.final` |
| Event parameters | `protocol/v3/EVENT_PARAMS.md`, `envctl/events_v3.py` |
| Metrics and pass rule | `scripts/final_gate_v4.py`, `protocol/v4/CHANGE_v4.md` §4 |
| Approval record | `protocol/approvals/nuplan-mpc-vs-mlsf-v4.json` |

The tag `prereg/nuplan-mpc-vs-mlsf/v4` is on commit `c7ab85c` (2026-12-05 12:17:53 +09:00). The first FINAL run
started at 12:18:36 (`protocol/usage/nuplan-mpc-vs-mlsf-v4.jsonl`, 1,560 runs, all `ok`). Earlier registrations
(v1–v3.1) and their change notes are kept in `protocol/` with their own tags; each change is a new version, and
none is overwritten. Added after the verdict, report only: the Baseline row and the GIF scenes. The English tables
(`results/tables.md`) only reformat the registered and report-only numbers.

## Repository layout

| Path | Contents |
|---|---|
| `reproduce.sh` | the one command |
| `setup/` | environment (lockfiles, pinned upstream commits, checkpoint), nuPlan and run-log downloaders |
| `repro/` | simulation driver for the FINAL, Baseline and GIF runs; run and table checks |
| `analysis/` | nuPlan score, 3-planner table, English report tables, GIF rendering |
| `results/` | committed outputs: the tables, CSV and GIFs used in the report |
| `kmpc_ver4/` | **KMPC** planner (our MPC): `planner.py` (one step: update estimators, solve per candidate lane, pick the lowest cost), `ocp.py` (CasADi/IPOPT problem: safe-gap, friction and comfort terms), `world.py` (lane paths, object prediction, estimators of delay, time constant and friction) |
| `mpc_plus/` | pred2plan changes; `patches.py` holds the three defect fixes that make the **Baseline** |
| `envctl/` | controlled simulation layer on nuPlan: ego plant with friction and actuation delay (`plant.py`), observation delay (`obs_delay.py`), scripted events S1–S5 (`events_v3.py`), event-aware reactive traffic (`idm_events.py`), MPC first-control replay (`fc_replay.py`), metrics (`nuplan_metrics_v3.py`, `abnormal_stop.py`), import shims for the upstream code |
| `scripts/formal_run_v3.py` | runs one simulation (planner × scene × condition); used by every run above |
| `scripts/final_gate_v4.py` | registered verdict |
| `protocol/` | pre-registrations v1–v4, manifests, change records, approvals, run usage logs, pre-run checks (`check.py`) |
| `tests/` | unit and integration tests |
| `ml_only/`, other `scripts/*` | earlier development stages (discovery search, attribution, MPC+ screening), kept for the record; not needed for the results above |
| `docs/history/` | the proof-of-concept README and run manifest (2026-11-13) |

## Upstream code, weights and data

Cloned by `setup/setup_env.sh`; not copied into this repository and not edited.

| Component | Source | Commit / revision | Licence |
|---|---|---|---|
| nuplan-devkit | github.com/motional/nuplan-devkit | e924167 | Apache-2.0 |
| pred2plan (Baseline MPC) | github.com/aumovio/pred2plan | 2779f47 | BSD-3-Clause |
| PC-Diffuser (ML+SF) | github.com/Eugene29/PC-Diffuser | 041efe4 (+ submodules 986e675, 3356370) | none stated |
| tuplan_garage | github.com/autonomousvision/tuplan_garage | b51d5d0 | Apache-2.0 |
| Diffusion Planner weights | huggingface.co/ZhengYinan2001/Diffusion-Planner | ae5baf1 | MIT |
| nuPlan v1.1 val (20 logs) + maps | nuplan.org (downloaded by `setup/fetch_nuplan.py`) | – | nuPlan terms (non-commercial) |

We trained no model; the ML planner uses the public weights as published.

## Notes

- After the FINAL run, one frozen file changed: `scripts/pcd_forward_smoke.py` read the weights and their expected
  sha256 from a folder outside the repository. It now reads the weights from `checkpoints/` (or `$DP_CKPT_DIR`) and the
  hashes from `setup/third_party.json`. The weights are the same file (sha256 `7a441df9…b67d45`, also recorded in
  every PC-Diffuser run JSON).
- Some older development scripts and records contain paths of the machine they ran on (`/data/...`,
  `taskset 0-15,32-47`). The FINAL path reads `NUPLAN_DATA_ROOT` / `NUPLAN_MAPS_ROOT` and sets no CPU affinity
  unless `REPRO_CPUSET` is given.
- Most protocol notes are in Korean. The registration JSON, the code and this README are in English.
