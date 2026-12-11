# MPC Planner for Highway Autonomous Driving

Step-by-step fixes of MPC weaknesses found by scenario analysis under uncertainty, compared with PC-Diffuser.
Term project, Smart Autonomous Driving System Control (2026-2). Names below follow the final presentation; the
[naming map](#naming-map) links them to the names used in code, logs and the registration.

We compare three planners on real nuPlan scenes. Each scene is simulated for 20 s in closed loop with reactive (IDM)
traffic, one scripted event and one random road environment:

- **Baseline**: the open-source pred2plan MPCC with 3 implementation defects fixed (prediction speed bias,
  reversing while stopped, keeping a stale plan after a solver failure; `mpc_plus/patches.py`).
- **Ver3**: our improved MPC, final version (`kmpc_ver4/`, lane change off).
- **PC-Diffuser**: Diffusion Planner with public weights + CBF safety filter (ML+SF).

| Scenario | Needed action | Level L1 → L2 |
|---|---|---|
| S1 lead vehicle decelerates | brake in time | deceleration 2 → 4 m/s² |
| S2 cut-in | keep a gap | final TTC 1.5 → 0.5 s |
| S3 stopped car revealed | stop or avoid | TTC when revealed 3 → 2 s |
| S4 slow lead vehicle | decide to overtake | lead speed 4 → 8 m/s |
| S5 blocked lane | change lane | stopped car at 70 → 50 m |

Random road environments (unknown to the planners): base (μ 0.9), low friction (μ 0.275), observation delay
(0.3 s), actuation delay (0.1 s dead time, 0.3 s response). 5 scenarios × 2 levels × 4 environments = 40 cells.

The Validation Gate criteria were fixed in `protocol/prereg_v4.json` (git tag `prereg/nuplan-mpc-vs-mlsf/v4`)
before any Validation-set run. **Verdict: FAIL.** Ver3 has more at-fault collisions than PC-Diffuser (17 vs 6 over
740 cases, 13 of them in S2 cut-in).

## Results (Validation set, 740 cases)

Validation set = 20 nuPlan logs not used in development × 40 cells, minus 60 cases where the event cannot be staged
(excluded before any run). S1–S5 pooled. Full tables by scenario and road environment:
[`results/tables.md`](results/tables.md).

| Planner | At-fault collisions | Mean progress | Comfort violations | Road departures | Abnormal stops | nuPlan score |
|---|---|---|---|---|---|---|
| Baseline (defect-fixed pred2plan) | 138 | 0.487 | 155 | 28 | 105 | 0.591 |
| Ver3 (ours) | 17 | 0.527 | 168 | 3 | 12 | 0.793 |
| PC-Diffuser | 6 | 0.539 | 187 | 4 | 16 | 0.805 |

- Validation Gate (Ver3 vs PC-Diffuser, frozen rule): `results/gate_v4.md`, `results/gate_v4.json`. FAIL.
- Report only, registered before the run: sign tests, rows by road environment, S6 (no event) with reactive and
  log-replay traffic, nuPlan score (`results/nuplan_score_v4.*`). Added after the verdict: the Baseline row
  (`results/table_3way.*`) and the GIFs.
- One row per case and planner: `results/episodes.csv`.

| S1 lead vehicle decelerates: Baseline collides | S2 cut-in, low friction: Ver3 collides | S6 no event: Ver3 follows a lane that leaves the route |
|---|---|---|
| ![](results/gifs/S1_brake_616ee9ee.gif) | ![](results/gifs/S2_cutin_616ee9ee.gif) | ![](results/gifs/S6_route_453cd33f.gif) |

Each GIF shows Baseline | MPC Ver3 | PC-Diffuser on the same Validation-set case. `repro/gif_scenes.json` gives the
rule that picked each case.

## Dev set (752 cases, development)

The MPC was developed on a separate dev set: 20 other nuPlan val logs × the same 40 cells, minus 48 cases where the
event cannot be staged. Weaknesses were found and fixes chosen on these cases, so they are development results, not
a test. Tables: [`results/dev_tables.md`](results/dev_tables.md) (rebuilt by `analysis/dev_tables.py` from the
released dev logs).

| Planner | At-fault collisions | Mean progress | Comfort violations | Road departures | Abnormal stops | nuPlan score |
|---|---|---|---|---|---|---|
| Original pred2plan | 399 | 0.515 | 83 | 94 | 33 | 0.331 |
| Baseline | 137 | 0.525 | 150 | 26 | 95 | 0.610 |
| Ver1 | 27 | 0.559 | 284 | 35 | 1 | 0.747 |
| Ver2 | 21 | 0.560 | 171 | 13 | 0 | 0.793 |
| Ver3 (final) | 16 | 0.562 | 161 | 4 | 0 | 0.804 |
| Ver3 + F1 (extra trial, not adopted) | 9 | 0.563 | 186 | 1 | 0 | 0.807 |
| Ver3 + F1 + H1 (extra trial, not adopted) | 7 | 0.563 | 188 | 0 | 0 | 0.813 |
| Ver3 + F1 + H1 + J + A (extra trial, not adopted) | 16 | 0.556 | 118 | 44 | 20 | 0.783 |
| PC-Diffuser | 3 | 0.552 | 174 | 4 | 0 | 0.810 |

Ver1, Ver2 and the extra trials H1 and J+A were run by the other teammate on a laptop (WSL, CPU). Their code is in
`dev/versions/` (`versions.json`: code folder and settings of each version), their logs are the release asset
`dev_runs_ext.tar.xz` (`dev/cases_ext.json`), and their table is [`results/dev_tables_ext.md`](results/dev_tables_ext.md)
(`analysis/dev_tables_ext.py`). The same laptop also re-ran Ver3 and Ver3 + F1 on all 752 cases: at-fault collision,
comfort violation, road departure and abnormal stop agree with the runs above in every case.
To re-simulate a version (nuPlan dev logs: `tools/fetch_dev_nuplan.py`):
`.venv/bin/python tools/run_dev_versions.py --version ver1 --log 5b12` and
`tools/compare_dev_versions.py --new runs/dev_resim --ref released/runs/dev`.

## Naming map

| Final presentation | Code, logs, registration |
|---|---|
| Ver3 (최종), MPC Ver3 | planner key `kmpc`, code `kmpc_ver4/`, run files `kmpc_*.json`, JSON key `K`; registration name "KMPC lane-keep Ver4" (code version 4 of the team MPC, run with lane change off) |
| Baseline (결함 수정 pred2plan) | planner `p2p_mpcc` + variant `pred_raw,no_reverse,fail_stop2` (`mpc_plus/dev_variant.py`), run files `base_*.json`, JSON key `B`; "defect-fix MPC" |
| PC-Diffuser (ML+SF) | planner key `pcd`, run files `pcd_*.json`, JSON key `P` |
| Validation set (740 case), 최종 검증 | registration stage `final` (`--set final`, `runs/final/`), manifest `final_A_v31.json` ("FINAL bundle A") |
| Validation Gate | `scripts/final_gate_v4.py`, `results/gate_v4.*` |
| dev set (752 case, 개발용) | `dev/cases.json` (v3 stage `vuln_search` with the v3.0.1 corrections), logs `dev_runs.tar.xz` → `runs/dev/`, `results/dev_tables.*` |
| 원래 pred2plan, 공개 MPC | planner `p2p_mpcc` without fixes; dev set key `pred2plan` |
| 책임 충돌 / 평균 진행률 / 승차감 위반 / 도로 이탈 / 비정상 정지 | at-fault collisions `col` / mean progress `prog` / comfort violations `cmf` / road departures `drv` (drivable-area violations) / abnormal stops `ab` |
| 기준 / 저마찰 / 관측 지연 / 구동 지연 | run-name parts `mu0.9_od0_native` / `mu0.275` / `od3` / `dead1_tau0.3` (`cell_tag` in `repro/run.py`) |

Frozen files keep their old names: the registration, `kmpc_ver4/README.md`, `scripts/final_gate_v4.py` and its
Korean output `results/gate_v4.md`.

## Reproduce

One command from a clean checkout. Linux x86-64 with `git`, `gcc`, `curl`; an NVIDIA GPU for the full run.

```bash
./reproduce.sh               # full: setup, nuPlan data, all 2,349 simulations, tables, GIFs
./reproduce.sh --quick       # setup, 2 nuPlan logs, the 9 GIF simulations; tables from the released logs
./reproduce.sh --from-logs   # tables and GIFs from the released run logs only (no simulation, no nuPlan data)
```

| Mode | What runs | Download | Time on our machine |
|---|---|---|---|
| full | 780 runs × {Baseline, Ver3, PC-Diffuser} + 9 GIF runs | 7.1 GB nuPlan + 8 GB Python environment + 0.25 GB dev logs | ~10–12 h, estimated (the registered Validation-set run alone took 8.4 h with 5 parallel PC-Diffuser runs on 1 GPU) |
| `--quick` | 9 GIF runs, compared run by run with the released logs | 1.6 GB nuPlan (maps + 2 logs) + 8 GB Python environment + 0.35 GB logs | 9 min measured with cached downloads; add the first-time download of ~10 GB |
| `--from-logs` | analysis only | 0.35 GB logs + small Python env | 3.5 min measured, downloads included |

The 780 runs per planner are the 740 S1–S5 cases plus S6 (no event) with reactive and log-replay traffic, 20 each.
Every mode rebuilds the dev set tables from the released dev logs; the dev set is not re-simulated.

Options: `--cpu` (no GPU; PC-Diffuser then runs on the CPU and the full mode takes days), `--jobs-mpc N`,
`--jobs-pcd N`. Set `NUPLAN_DATA_ROOT` (and `NUPLAN_MAPS_ROOT`) to reuse an existing nuPlan v1.1 copy.

Every mode writes the tables and GIFs to `reproduced/`. It then compares the tables with the committed `results/` and
ends with `all result tables identical`. The tables and GIFs rebuilt from the released logs match `results/` byte
for byte. A re-simulated run on our machine is bit-identical to the released one; we checked this for all 9 GIF runs
(Baseline, Ver3 and PC-Diffuser on GPU). On other hardware, MPC runs can drift by floating-point rounding and
PC-Diffuser is not bit-reproducible across GPU models. `repro/compare_runs.py` lists any run whose outcome or
trajectory differs.

What `reproduce.sh` does, step by step:

1. `setup/setup_env.sh`: builds `.venv` (Python 3.12.15) from the lockfile `setup/requirements.lock` (exact pins,
   `--no-deps`). It clones the upstream planners at pinned commits (`setup/third_party.json`) and downloads the
   Diffusion Planner weights (pinned revision, sha256 checked). It also compiles pred2plan's solver
   `build/SCMPCC_1.so`.
2. `setup/fetch_nuplan.py`: downloads only the 20 Validation-set logs and the maps out of the official nuPlan zips,
   checking each file's CRC. nuPlan may not be redistributed, so it is not in this repository. By downloading you
   accept the nuPlan terms of use.
3. `repro/run.py`: one process per simulation, resumable. These are the registered Validation-set runs with the
   frozen settings, without the registration bookkeeping. `tests/test_repro_jobs.py` checks that its job list equals
   the registered stage.
4. `scripts/final_gate_v4.py` (Validation Gate verdict), `analysis/nuplan_score_v4.py`, `analysis/table_3way.py`,
   `analysis/report_tables.py`, `analysis/dev_tables.py` and `analysis/dev_tables_ext.py` (dev set),
   `analysis/render_gifs.py`.
5. `repro/check_results.py`: compares the reproduced tables with `results/`.

The released run logs are release assets of this repository: `final_v4_runs.tar.xz` (102 MB, Validation set,
Baseline reference run, GIF runs), `dev_runs.tar.xz` (136 MB, dev set) and `dev_runs_ext.tar.xz` (114 MB, dev set:
Ver1, Ver2 and the extra trials, `dev/cases_ext.json`). `setup/release.json` holds the URLs and
sha256, and `setup/fetch_logs.py` downloads them. `dev/build_dev_logs.py` records how the dev archive was built from
the development runs; `dev/cases.json` keeps each file's original path and sha256.

Tests (no nuPlan data needed): `.venv/bin/python -m pytest -q tests/` (120 tests).

## What was fixed before the results

| Item | Where |
|---|---|
| Ver3 and its settings | `protocol/prereg_v4.json` → `baselines.kmpc`, code sha256 in `protocol/v4/final_candidate_v4.json` |
| Validation set: 20 nuPlan val logs not used in development, never run before the Validation Gate | `protocol/v31/manifests/final_A_v31.json` (fixed in v3.1, tag `prereg/nuplan-mpc-vs-mlsf/v3.1`) |
| Cells: 5 scenarios × 2 levels × 4 road environments (reactive traffic) + S6 reactive + S6 log replay; seed 0, 1 run | `protocol/prereg_v4.json` → `stages.final` |
| Scenario parameters | `protocol/v3/EVENT_PARAMS.md`, `envctl/events_v3.py` |
| Metrics and pass rule | `scripts/final_gate_v4.py`, `protocol/v4/CHANGE_v4.md` §4 |
| Approval record | `protocol/approvals/nuplan-mpc-vs-mlsf-v4.json` |

The tag `prereg/nuplan-mpc-vs-mlsf/v4` is on commit `c7ab85c` (2026-12-05 12:17:53 +09:00). The first
Validation-set run started at 12:18:36 (`protocol/usage/nuplan-mpc-vs-mlsf-v4.jsonl`, 1,560 runs, all `ok`).
Earlier registrations (v1–v3.1) and their change notes are kept in `protocol/` with their own tags; each change is a
new version, and none is overwritten. Added after the verdict, report only: the Baseline row and the GIF cases. The
English tables (`results/tables.md`) only reformat the registered and report-only numbers.

## Repository layout

| Path | Contents |
|---|---|
| `reproduce.sh` | the one command |
| `setup/` | environment (lockfiles, pinned upstream commits, checkpoint), nuPlan and run-log downloaders |
| `repro/` | simulation driver for the Validation-set, Baseline and GIF runs; run and table checks |
| `analysis/` | nuPlan score, 3-planner table, English report tables, dev set tables, GIF rendering |
| `dev/` | dev set: case list with the run file of each planner (`cases.json`), archive builder, the F1 patch of the extra trial (`kmpc_f1/F1.patch`, applies to `kmpc_ver4/`) |
| `results/` | committed outputs: the tables, CSV and GIFs used in the report |
| `kmpc_ver4/` | **Ver3** (our MPC): `planner.py` (one step: update estimators, solve per candidate lane, pick the lowest cost), `ocp.py` (CasADi/IPOPT problem: safe-gap, friction and comfort terms), `world.py` (lane paths, object prediction, estimators of delay, time constant and friction) |
| `mpc_plus/` | pred2plan changes; `patches.py` holds the 3 defect fixes that make the **Baseline** |
| `envctl/` | simulator layer on nuPlan for the uncertain road: ego plant with friction and actuation delay (`plant.py`), observation delay (`obs_delay.py`), scripted scenarios S1–S5 (`events_v3.py`), reactive traffic aware of the scenario (`idm_events.py`), MPC first-control replay (`fc_replay.py`), metrics (`nuplan_metrics_v3.py`, `abnormal_stop.py`), import shims for the upstream code |
| `scripts/formal_run_v3.py` | runs one simulation (planner × scene × condition); used by every run above |
| `scripts/final_gate_v4.py` | Validation Gate verdict |
| `protocol/` | pre-registrations v1–v4, manifests, change records, approvals, run usage logs, pre-run checks (`check.py`) |
| `tests/` | unit and integration tests |
| `ml_only/`, other `scripts/*` | earlier development stages (discovery search, attribution, MPC+ screening), kept for the record; not needed for the results above |
| `docs/history/` | the proof-of-concept README and run manifest (2026-11-13) |

## Upstream code, weights and data

Cloned by `setup/setup_env.sh`; not copied into this repository and not edited.

| Component | Source | Commit / revision | Licence |
|---|---|---|---|
| nuplan-devkit | github.com/motional/nuplan-devkit | e924167 | Apache-2.0 |
| pred2plan (Baseline) | github.com/aumovio/pred2plan | 2779f47 | BSD-3-Clause |
| PC-Diffuser | github.com/Eugene29/PC-Diffuser | 041efe4 (+ submodules 986e675, 3356370) | none stated |
| tuplan_garage | github.com/autonomousvision/tuplan_garage | b51d5d0 | Apache-2.0 |
| Diffusion Planner weights | huggingface.co/ZhengYinan2001/Diffusion-Planner | ae5baf1 | MIT |
| nuPlan v1.1 val (20 logs) + maps | nuplan.org (downloaded by `setup/fetch_nuplan.py`) | – | nuPlan terms (non-commercial) |

We trained no model; PC-Diffuser uses the public weights as published.

## Notes

- After the Validation-set run, one frozen file changed: `scripts/pcd_forward_smoke.py` read the weights and their
  expected sha256 from a folder outside the repository. It now reads the weights from `checkpoints/` (or
  `$DP_CKPT_DIR`) and the hashes from `setup/third_party.json`. The weights are the same file (sha256
  `7a441df9…b67d45`, also recorded in every PC-Diffuser run JSON).
- Some older development scripts and records contain paths of the machine they ran on (`/data/...`,
  `taskset 0-15,32-47`). The Validation-set path reads `NUPLAN_DATA_ROOT` / `NUPLAN_MAPS_ROOT` and sets no CPU
  affinity unless `REPRO_CPUSET` is given.
- Most protocol notes are in Korean. The registration JSON, the code and this README are in English.
