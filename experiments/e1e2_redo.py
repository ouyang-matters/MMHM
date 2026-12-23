# experiments/e1e2_redo.py
"""Runs on the port and growth workloads.

  e2        membrane-size sweep: P3 with membrane size s in {6,12,24,48,96}
  e2paired  the same sweep, counts only, paired per step
  e1        long runs: P3 and P7 config_long against the independent reference
  p2        Growth, 500 steps, Inc against GUDHI per step
  p2big     Growth, 1,000 steps, Inc against GUDHI per step
  p2counts  untimed replay of the 1,000 steps: per-step edit, cascade, reset
            survivors and live columns per dimension
  all       every part except p2counts

Run:  python -m experiments.e1e2_redo --part PART
Outputs in results/REDO_bench/.
"""
from __future__ import annotations
import argparse
import csv
import importlib
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results" / "REDO_bench"


def log(msg):
    print(msg, flush=True)


def run_steps(pkg_name, cfg_path, method, max_steps=0, ref_check=False,
              inv_every=0):
    """One run; returns per-step ms, cascade, edit, plus mismatch count."""
    from experiments.bench_redo import METHODS
    pkg = importlib.import_module(pkg_name)
    upd = importlib.import_module(pkg_name + ".updates")
    cfg = pkg.load_cfg(cfg_path)
    K_gen = pkg.make_initial_complex(cfg)
    ops = upd.make_update_sequence(K_gen, cfg)
    K = pkg.make_initial_complex(cfg)
    algo = METHODS[method]()
    algo.init(K)
    eng = getattr(algo, "engine", None)
    edits = []
    if eng is not None:
        orig_feed = eng._feed

        def feed(added, removed, count_pinned):
            edits.append(sum(len(a) for a in added[1:]) +
                         sum(len(r) for r in removed[1:]))
            orig_feed(added, removed, count_pinned)

        eng._feed = feed
    if ref_check:
        from experiments.verify_mmhm_r import betti_ref
    ms, casc, mism = [], [], 0
    for i, op in enumerate(ops):
        if max_steps and i >= max_steps:
            break
        m = algo.update(op)
        ms.append(float(m.total_ms))
        casc.append(eng.last_cascade if eng is not None else 0)
        if ref_check:
            ref = betti_ref(K)
            if list(m.betti) != ref:
                mism += 1
                if mism <= 3:
                    log(f"    MISMATCH step {i}: got {list(m.betti)} ref {ref}")
        if inv_every and eng is not None and i % inv_every == 0:
            for r in eng.reducers[1:]:
                r.check_invariants()
    return {"ms": ms, "casc": casc, "edits": edits, "mismatches": mism,
            "fallbacks": getattr(algo, "fallback_diffs", 0)}


def med(xs):
    return statistics.median(xs) if xs else 0


def p95(xs):
    s = sorted(xs)
    return s[int(0.95 * len(s))] if s else 0


# ------------------------------------------------------------------ E2
def part_e2():
    log("== E2 locality sweep")
    rows = []
    for s in [6, 12, 24, 48, 96]:
        cfg = None if s == 24 else f"experiments/e2_s{s}.yaml"
        t0 = time.perf_counter()
        r = run_steps("datasets.P3_dual_forest_cavity", cfg, "mmhm_r",
                      inv_every=100)
        wall = time.perf_counter() - t0
        ed = [e for e in r["edits"] if e > 0]
        row = dict(s_nominal=s, steps=len(r["ms"]),
                   edit_median=med(ed),
                   ms_mean=round(statistics.mean(r["ms"]), 4),
                   cascade_median=med(r["casc"]),
                   cascade_p95=p95(r["casc"]),
                   cascade_max=max(r["casc"]),
                   fallbacks=r["fallbacks"], wall_s=round(wall, 1))
        rows.append(row)
        log(f"  s={s}: {row}")
    with open(RES / "e2_locality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log("E2 done -> e2_locality.csv")


def part_e2_paired():
    """Paired accounting for the size sweep: per step, the column edit size
    (inserted + deleted columns, dims >= 1) and the step workload counted by
    the engine (inserted columns + sum_k |C(D_k)|). Their difference is the
    number of re-reduced surviving columns, sum_k |C(D_k) minus D_k|, an
    EVENTWISE quantity (not a difference of medians). Counts only, untimed;
    deterministic, so it also re-checks e2_locality.csv."""
    log("== E2 paired per-step accounting")
    out_rows, summ = [], []
    for s in [6, 12, 24, 48, 96]:
        cfg = None if s == 24 else f"experiments/e2_s{s}.yaml"
        r = run_steps("datasets.P3_dual_forest_cavity", cfg, "mmhm_r")
        assert len(r["edits"]) == len(r["casc"]), "edit/cascade misaligned"
        exc = []
        for i, (e, c) in enumerate(zip(r["edits"], r["casc"])):
            out_rows.append([s, i, e, c, c - e])
            if e > 0:
                exc.append(c - e)
        ed = [e for e in r["edits"] if e > 0]
        cs = [c for e, c in zip(r["edits"], r["casc"]) if e > 0]
        summ.append(dict(s_nominal=s, edit_steps=len(ed), edit_median=med(ed),
                         workload_median=med(cs),
                         excess_median=med(exc), excess_mean=round(statistics.mean(exc), 3),
                         excess_p95=p95(exc), excess_max=max(exc),
                         zero_excess_steps=sum(1 for x in exc if x == 0),
                         cascade_median_all_steps=med(r["casc"])))
        log(f"  s={s}: {summ[-1]}")
    with open(RES / "e2_locality_persteps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["s_nominal", "step", "edit_columns", "step_workload",
                    "reset_survivors"])
        w.writerows(out_rows)
    with open(RES / "e2_locality_paired.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summ[0]))
        w.writeheader()
        w.writerows(summ)
    log("E2 paired -> e2_locality_persteps.csv, e2_locality_paired.csv")


# ------------------------------------------------------------------ E1
def part_e1():
    log("== E1 long sequences (per-step reference check)")
    rows = []
    for prob, pkg, cfg in [
            ("P3_long", "datasets.P3_dual_forest_cavity",
             "datasets/P3_dual_forest_cavity/config_long.yaml"),
            ("P7_long", "datasets.P7_dual_forest_torus",
             "datasets/P7_dual_forest_torus/config_long.yaml")]:
        t0 = time.perf_counter()
        r = run_steps(pkg, cfg, "mmhm_r", ref_check=True, inv_every=100)
        wall = time.perf_counter() - t0
        n = len(r["ms"])
        row = dict(problem=prob, steps=n, mismatches=r["mismatches"],
                   fallbacks=r["fallbacks"],
                   ms_first100=round(statistics.mean(r["ms"][:100]), 4),
                   ms_last100=round(statistics.mean(r["ms"][-100:]), 4),
                   ms_mean=round(statistics.mean(r["ms"]), 4),
                   cascade_median=med(r["casc"]),
                   cascade_p95=p95(r["casc"]),
                   cascade_max=max(r["casc"]), wall_s=round(wall, 1))
        rows.append(row)
        log(f"  {prob}: {row}")
    with open(RES / "e1_long.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    log("E1 done -> e1_long.csv")


# ------------------------------------------------------------------ P2
def part_p2(cfg_path=None, tag="p2_crossover", steps=0):
    log(f"== P2 per-step mmhm_r vs gudhi ({tag})")
    out = {}
    for method in ["mmhm_r", "gudhi"]:
        t0 = time.perf_counter()
        r = run_steps("datasets.P2_adaptive_refinement", cfg_path, method,
                      max_steps=steps)
        log(f"  {method}: {len(r['ms'])} steps, mean "
            f"{statistics.mean(r['ms']):.3f} ms, wall "
            f"{time.perf_counter() - t0:.0f}s")
        out[method] = r["ms"]
        if method == "mmhm_r":
            casc = r["casc"]
    n = min(len(out["mmhm_r"]), len(out["gudhi"]))
    with open(RES / f"{tag}_persteps.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "ms_mmhm_r", "ms_gudhi", "cascade_mmhm_r"])
        for i in range(n):
            w.writerow([i, out["mmhm_r"][i], out["gudhi"][i], casc[i]])
    # windowed trend + crossover scan
    W = 50
    cross = None
    for a in range(0, n - W + 1, W):
        m1 = statistics.mean(out["mmhm_r"][a:a + W])
        m2 = statistics.mean(out["gudhi"][a:a + W])
        log(f"  steps {a:4d}-{a + W - 1:4d}: mmhm_r {m1:7.3f}  gudhi "
            f"{m2:7.3f}  ratio {m2 / m1:5.1f}x")
        if cross is None and m1 >= m2:
            cross = a
    log(f"P2 {tag}: crossover "
        f"{'at window ' + str(cross) if cross is not None else 'not reached'}"
        f" within {n} steps -> {tag}_persteps.csv")


def part_p2_counts(cfg_path="experiments/p2_T1000.yaml", steps=1000):
    """Counts-only replay of the 1,000-step growth stream, Inc
    only, untimed and deterministic. Per step: inserted and deleted
    columns (dims >= 1), the edit (their sum), the engine's cascade
    count (inserted columns + sum_k |C(D_k)|, the cascade_mmhm_r column
    of p2_T1000_persteps.csv), the reset survivors (cascade minus edit,
    sum_k |C(D_k) minus D_k|), and the live columns of each dimension
    after the step. Asserts that the cascade equals the timed run's."""
    from experiments.bench_redo import METHODS
    log("== P2 counts replay (growth, untimed)")
    pkg = importlib.import_module("datasets.P2_adaptive_refinement")
    upd = importlib.import_module("datasets.P2_adaptive_refinement.updates")
    cfg = pkg.load_cfg(cfg_path)
    ops = upd.make_update_sequence(pkg.make_initial_complex(cfg), cfg)
    algo = METHODS["mmhm_r"]()
    algo.init(pkg.make_initial_complex(cfg))
    eng = algo.engine
    acc = [0, 0, 0]
    orig_feed = eng._feed

    def feed(added, removed, count_pinned):
        acc[0] += sum(len(a) for a in added[1:])
        acc[1] += sum(len(r) for r in removed[1:])
        acc[2] += 1
        orig_feed(added, removed, count_pinned)

    eng._feed = feed
    dims = [k for k, r in enumerate(eng.reducers) if r is not None]
    rows = []
    t0 = time.perf_counter()
    for i, op in enumerate(ops):
        if i >= steps:
            break
        acc[:] = [0, 0, 0]
        algo.update(op)
        assert acc[2] == 1, "one feed per step expected"
        e = acc[0] + acc[1]
        c = eng.last_cascade
        rows.append([i, acc[0], acc[1], e, c, c - e] +
                    [eng.reducers[k].n_cols for k in dims])
    with open(RES / "p2_T1000_persteps.csv", newline="") as f:
        timed = [int(r["cascade_mmhm_r"]) for r in csv.DictReader(f)]
    assert [r[4] for r in rows] == timed[:len(rows)], "cascade differs"
    out = RES / "p2_T1000_counts.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "inserted", "deleted", "edit_columns",
                    "cascade", "reset_survivors"] +
                   [f"live_dim{k}" for k in dims])
        w.writerows(rows)
    log(f"P2 counts: {len(rows)} steps, cascade identical to the timed "
        f"run, wall {time.perf_counter() - t0:.0f}s -> {out.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="all",
                    choices=["e2", "e2paired", "e1", "p2", "p2big",
                             "p2counts", "all"])
    args = ap.parse_args()
    if args.part in ("e2", "all"):
        part_e2()
    if args.part in ("e2paired", "all"):
        part_e2_paired()
    if args.part in ("e1", "all"):
        part_e1()
    if args.part in ("p2", "all"):
        part_p2()
    if args.part in ("p2big", "all"):
        part_p2(cfg_path="experiments/p2_T1000.yaml", tag="p2_T1000")
    if args.part == "p2counts":
        part_p2_counts()
    log("E1E2 RUNS DONE")


if __name__ == "__main__":
    main()
