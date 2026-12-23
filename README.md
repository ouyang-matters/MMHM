# Deletion Cascades in Dynamic Boundary Matrix Reduction

Code and data for the paper

> Anqiao Ouyang, *Deletion Cascades in Dynamic Boundary Matrix Reduction:
> Topology, Ordering and History*, 2026.

The code keeps the Betti numbers of a simplicial complex over Z/2 up to date
while simplices are inserted and deleted. During the reduction of the boundary
matrices it records which columns were added into which. A deletion then
rebuilds only the columns that depend on the deleted ones. The scripts measure
how many columns that is, why, and what it costs.

The paper refers to tag `jact-v1`.

## Contents

| Path | What it holds |
|---|---|
| `models/mmhm_r/engine.py` | the trace rule, called Inc in the paper |
| `models/mmhm_r/engine_v.py` | the rules that store V: algebraic rule, closure rule, online SiRUP |
| `models/mmhm_r/adapter.py` | turns the updates of a workload into inserted and deleted cells |
| `models/static_ph.py`, `models/gudhi_baseline.py` | the two recomputation baselines, Static and GUDHI |
| `models/mmhm/` | boundary matrices and rank of the independent reference |
| `datasets/` | generators of the workloads |
| `experiments/` | the scripts |
| `results/REDO_bench/` | the stored outputs behind the tables and figures |

Names in the code and in the paper:

| Code | Paper |
|---|---|
| P1, P2, P3, P7 | Window, Growth, Ports-S², Ports-T² |
| E4, gyre | the flow workload |
| `mmhm_r`, `trace` | Inc, the trace rule |
| `mmhm_r_recency` | Inc with recency ids |
| `trace_pivot` | the trace rule, rebuilding in decreasing pivot order |
| `vreset`, `vclosure`, `sirup` | algebraic rule, closure rule, SiRUP |

## Install

Python 3.12. From the top folder:

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Windows use `.venv\Scripts\pip`. Run the scripts with the Python of this
environment, always from the top folder.

- GUDHI has no ready package for Linux on ARM. Without it, delete its line in
  `requirements.txt`; only the GUDHI columns are then missing.
- The zigzag comparison needs `dionysus==2.2.3`. It has ready packages for
  Linux on x86 and for macOS; elsewhere pip compiles it.
- The figures use LaTeX (`latex` and `dvipng`) for their text.

## Quick check

About a minute in all:

```
python -m experiments.verify_mmhm_r --steps-p2 40
python -m experiments.theory_checks --c6
python -m experiments.e6_stats
```

The first compares every Betti number with the independent reference and must
end with `VERIFY: PASS`. The second must end with `C6 PASS` and
`ALL THEORY CHECKS DONE`. The third recomputes the statistics of the
representation benchmark from the stored timings.

## Reproduce

The scripts overwrite the files in `results/REDO_bench/`, and `bench_redo`
appends to `summary.csv`. `git checkout results` brings the stored files back.
The operation sequences and all counts are the same on every machine; times are
not.

| Paper | Command, after `python -m experiments.` | Files in `results/REDO_bench/` |
|---|---|---|
| Section 8.1, correctness | `verify_mmhm_r` <br> `e1e2_redo --part e1` | `e1_long.csv` |
| Table 2, Figure 3 | `e3_mechanism --audit` | `e3_audit_*.csv` |
| Section 8.3, work and storage | `e3_mechanism` | `e3_mechanism_*.csv`, `e3_kappa*.csv` |
| Figure 4 | `e1e2_redo --part e2` <br> `e1e2_redo --part e2paired` | `e2_locality*.csv` |
| Tables 3, 8, 9, Figures 5, 7 | `e6_dependency --protocol r5 --reps 20 --cpu 19` <br> `e6_dependency --protocol r5 --synthetic --reps 20 --seed 2027 --cpu 19` <br> `e6_stats --latex` | `e6_*_r5*` |
| Table 4 | `bench_redo --methods static gudhi mmhm_r --only P1 P3 P7` <br> `bench_redo --methods static gudhi mmhm_r --only P2 --reps 1 --max-steps 250` | `summary.csv`, `persteps_*_mmhm_r.csv` |
| Appendix D, Growth means over 500 steps | `bench_redo --methods static gudhi --only P2` | `summary.csv` |
| Table 5, Figure 6 | `e4_application` | `e4_app_*.csv`, `e4_stream_*.json.gz` |
| Table 6 | `e4_exposure` | `e4_exposure_*.csv` |
| Table 7 | `theory_checks` for C1 to C13, then with `--r3`, `--r4`, `--r5` | `theory_checks*.log` |
| Table 10 | `theory_checks --c6 --large` | `recency_c6.csv` |
| Table 11 | `e5_zigzag_online` with the four stream files as arguments <br> `e5_steptypes` <br> `e5_steptypes --sched` | `e5_*.csv` |
| Figure 8 | `e1e2_redo --part p2big` <br> `e1e2_redo --part p2counts` | `p2_T1000_*.csv` |
| Ports-S² and Growth streams | `export_streams` <br> `e6_dependency --export-p2` | `p3_stream.json.gz`, `p2_stream.json.gz` |
| all figures | `plots_redo` | `figs/` |

The four stream files are `p3_stream.json.gz` and `e4_stream_thin.json.gz`,
`e4_stream_split.json.gz`, `e4_stream_loop.json.gz`, each with its path
`results/REDO_bench/`. `--cpu` pins the benchmark to one core (Linux only);
choose a core that is free on your machine. `theory_checks` only prints its
results; the `.log` files and `recency_c6.csv` are records of that output.

The representation benchmark took 39 minutes on the five streams. The timed
steps of Table 4 add up to 6 minutes; set-up comes on top. The process memory
in Section 8.3 was read once by hand and has no script.

## Notes on the workloads

- A toggle of a port is followed, with probability 1/4, by a step that changes
  nothing. Every method is still called and timed at such a step. They are 63
  of 263 steps (Ports-S² with 1,280 faces and Ports-T²), 19 of 69 (5,120
  faces) and 30 of 130 (20,480 faces). In the flow workload 8 of 200 steps
  (thin) and 52 of 200 (loop) change nothing, because no vertex crosses the
  threshold.
- Each step of Growth makes 16 random moves, each with probability 1/2 a
  refinement of a tetrahedron into four and otherwise an attempt to undo one.
- `summary.csv` holds the methods of Table 4. Rows of an older engine that the
  paper does not use were left out.

The comparison with recomputation, the flow table and the Growth runs were
timed on a Windows 11 workstation, the representation benchmark and the zigzag
comparison on an ARM machine with Ubuntu 24.04.

## Contact

Anqiao Ouyang, University of Waterloo, aouyang@sdsu.edu
