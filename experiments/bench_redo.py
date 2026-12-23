# experiments/bench_redo.py
"""
Per-step cost of Inc against recomputation.

Methods: static (StaticPH), gudhi (GUDHIBaseline), mmhm_r (Inc in the paper)
and mmhm_r_recency (Inc with recency ids). No method is given topological
hints.

Protocol per (problem, method, rep):
  * fresh initial complex and fresh update sequence (same seed → identical
    op sequences across methods and reps; ops are stateful, so they are
    rebuilt each time);
  * per-step total_ms from the method's own metrics, mean over all steps;
  * --reps repetitions → mean ± sd of that per-step mean;
  * Betti trajectories of all methods run in one invocation are
    cross-checked for equality on rep 1 (reported loudly on disagreement).

Results are APPENDED to results/REDO_bench/summary.csv as each method
finishes, so a benchmark can be run in segments:
  python -m experiments.bench_redo --only P1 P3 P7 --reps 3
  python -m experiments.bench_redo --only P2 --methods static gudhi
  python -m experiments.bench_redo --only P2 --methods mmhm_r --reps 1 --max-steps 250
mmhm_r's rep-1 per-step times are dumped to persteps_<label>_mmhm_r.csv so
cost growth over a run is visible (P2's monotone growth is a known hard case).
"""
from __future__ import annotations
import argparse, importlib, os, statistics, sys

sys.path.insert(0, ".")

from models.static_ph import StaticPH
from models.mmhm_r import MMHMR

try:
    from models.gudhi_baseline import GUDHIBaseline
    HAVE_GUDHI = True
except ImportError:
    HAVE_GUDHI = False


METHODS = {
    "static": lambda: StaticPH(),
    "mmhm_r": lambda: MMHMR(),
    "mmhm_r_recency": lambda: MMHMR(recency_rows=True),
}
if HAVE_GUDHI:
    METHODS["gudhi"] = lambda: GUDHIBaseline()

PROBLEMS = [
    # (label, package, cfg path or None)
    ("P1_default", "datasets.P1_shell_local_patching", None),
    ("P2_default", "datasets.P2_adaptive_refinement", None),
    ("P3_default", "datasets.P3_dual_forest_cavity", None),
    ("P3_medium", "datasets.P3_dual_forest_cavity",
     "datasets/P3_dual_forest_cavity/config_scale_medium.yaml"),
    ("P3_large", "datasets.P3_dual_forest_cavity",
     "datasets/P3_dual_forest_cavity/config_scale_large_fast.yaml"),
    ("P7_torus", "datasets.P7_dual_forest_torus", None),
]


def one_run(pkg_name: str, cfg_path, method_key: str, max_steps: int = 0):
    pkg = importlib.import_module(pkg_name)
    upd = importlib.import_module(pkg_name + ".updates")
    cfg = pkg.load_cfg(cfg_path)
    K_gen = pkg.make_initial_complex(cfg)
    ops = upd.make_update_sequence(K_gen, cfg)   # stream; may mutate K_gen
    K = pkg.make_initial_complex(cfg)
    algo = METHODS[method_key]()
    algo.init(K)
    times, bettis = [], []
    for i, op in enumerate(ops):
        if max_steps and i >= max_steps:
            break
        m = algo.update(op)
        times.append(float(m.total_ms))
        bettis.append(tuple(int(b) for b in m.betti))
    extra = {}
    if method_key == "mmhm_r":
        casc = algo.cascades[1:]
        extra = {
            "cascade_mean": sum(casc) / max(1, len(casc)),
            "cascade_p95": sorted(casc)[int(0.95 * len(casc))] if casc else 0,
            "cascade_max": max(casc) if casc else 0,
            "fallback_diffs": algo.fallback_diffs,
        }
    return times, bettis, extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--only", nargs="*", default=[])
    ap.add_argument("--methods", nargs="*", default=[],
                    help="restrict to these methods (default: all)")
    ap.add_argument("--max-steps", type=int, default=0,
                    help="cap the number of update steps per run (0 = all)")
    args = ap.parse_args()

    import csv
    os.makedirs("results/REDO_bench", exist_ok=True)
    out_path = "results/REDO_bench/summary.csv"
    fieldnames = ["problem", "method", "reps", "steps",
                  "ms_per_step_mean", "ms_per_step_sd",
                  "cascade_mean", "cascade_p95", "cascade_max",
                  "fallback_diffs", "ERROR"]
    if not os.path.exists(out_path):
        with open(out_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames).writeheader()

    def append_row(row):
        with open(out_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fieldnames,
                           extrasaction="ignore").writerow(row)

    method_keys = [m for m in METHODS if not args.methods or m in args.methods]
    for label, pkg_name, cfg_path in PROBLEMS:
        if args.only and not any(s in label for s in args.only):
            continue
        if any(s in label for s in args.skip):
            continue
        print(f"== {label} ==", flush=True)
        ref_bettis = None
        for mk in method_keys:
            per_rep = []
            extra = {}
            n_steps = 0
            for rep in range(args.reps):
                times, bettis, extra = one_run(pkg_name, cfg_path, mk,
                                               max_steps=args.max_steps)
                per_rep.append(sum(times) / len(times))
                n_steps = len(times)
                if rep == 0:
                    if mk == "mmhm_r":
                        with open(f"results/REDO_bench/persteps_{label}_mmhm_r.csv",
                                  "w", newline="") as f:
                            w = csv.writer(f)
                            w.writerow(["step", "total_ms"])
                            w.writerows(enumerate(times))
                    if ref_bettis is None:
                        ref_bettis = bettis
                    else:
                        n = min(len(ref_bettis), len(bettis))
                        mism = sum(1 for i in range(n)
                                   if ref_bettis[i][:3] != bettis[i][:3])
                        if mism:
                            print(f"  !! {label}/{mk}: {mism}/{n} Betti "
                                  f"mismatches vs first method", flush=True)
                            append_row({"problem": label, "method": mk,
                                        "ERROR": f"{mism} betti mismatches"})
            mean = statistics.mean(per_rep)
            sd = statistics.stdev(per_rep) if len(per_rep) > 1 else 0.0
            row = {"problem": label, "method": mk, "reps": args.reps,
                   "steps": n_steps,
                   "ms_per_step_mean": round(mean, 4),
                   "ms_per_step_sd": round(sd, 4),
                   **{k: round(v, 2) if isinstance(v, float) else v
                      for k, v in extra.items()}}
            append_row(row)
            print(f"  {mk:8s} {mean:10.4f} ± {sd:.4f} ms/step "
                  f"(n={n_steps})  {extra}", flush=True)
    print("rows appended to", out_path, flush=True)


if __name__ == "__main__":
    main()
