# experiments/verify_mmhm_r.py
"""
Per-step correctness verification of MMHM-R against an independent reference.

The reference: Betti numbers from full boundary matrices and a from-scratch
Z2 lowest-one reduction, recomputed from K at every step. MMHM-R never sees
it, and the two share no reduction code.

Checks, per problem:
  * every step's Betti vector matches the reference exactly;
  * the reducer's internal invariants hold (spot-checked every N steps);
  * the O(|K_top|) fallback diff never fired (footprint extraction worked).

Usage:  python -m experiments.verify_mmhm_r [--steps-p2 200] [--invariants-every 25]
"""
from __future__ import annotations
import argparse, copy, importlib, sys

sys.path.insert(0, ".")

from models.mmhm.boundaries import build_boundaries_full
from models.mmhm.gf2 import rank_via_lowest_one_reduction
from models.mmhm_r import MMHMR


def betti_ref(K):
    Bs = build_boundaries_full(K, coeff="Z2")
    d = len(Bs)
    n = [Bs[0].shape[0]] + [Bs[k - 1].shape[1] for k in range(1, d + 1)]
    r = [0] + [rank_via_lowest_one_reduction(Bs[k - 1]) for k in range(1, d + 1)]
    return [n[0] - r[1]] + [n[k] - r[k] - r[k + 1] for k in range(1, d)] + [n[d] - r[d]]


def run_problem(prob: str, pkg_name: str, max_steps: int, inv_every: int) -> bool:
    pkg = importlib.import_module(pkg_name)
    upd = importlib.import_module(pkg_name + ".updates")
    cfg = pkg.load_cfg(None)
    # The sequence builder may mutate the complex it is given (P2 batch mode
    # applies ops eagerly), so give it its own copy and stream it lazily.
    K_gen = pkg.make_initial_complex(cfg)
    ops = upd.make_update_sequence(K_gen, cfg)
    K = pkg.make_initial_complex(cfg)

    algo = MMHMR()
    algo.init(K)
    mism = 0
    ref0 = betti_ref(K)
    got0 = algo.metrics()[-1].betti
    if list(got0) != ref0:
        print(f"  {prob} step init MISMATCH: got {got0} ref {ref0}")
        mism += 1
    n = 0
    for t, op in enumerate(ops):
        if t >= max_steps:
            break
        m = algo.update(op)
        ref = betti_ref(K)
        if list(m.betti) != ref:
            if mism < 5:
                print(f"  {prob} step {t} MISMATCH: got {list(m.betti)} ref {ref}")
            mism += 1
        if inv_every and (t % inv_every == 0):
            for k in range(1, algo.d + 1):
                algo.engine.reducers[k].check_invariants()
        n += 1
    casc = algo.cascades[1:]
    print(f"{prob}: {mism}/{n} mismatches | fallback_diffs={algo.fallback_diffs} | "
          f"cascade mean={sum(casc)/max(1,len(casc)):.1f} "
          f"p95={sorted(casc)[int(0.95*len(casc))] if casc else 0} max={max(casc) if casc else 0}")
    return mism == 0 and algo.fallback_diffs == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps-p1", type=int, default=10**9)
    ap.add_argument("--steps-p2", type=int, default=200)
    ap.add_argument("--steps-p3", type=int, default=10**9)
    ap.add_argument("--invariants-every", type=int, default=25)
    args = ap.parse_args()

    ok = True
    ok &= run_problem("P1", "datasets.P1_shell_local_patching", args.steps_p1, args.invariants_every)
    ok &= run_problem("P2", "datasets.P2_adaptive_refinement", args.steps_p2, args.invariants_every)
    ok &= run_problem("P3", "datasets.P3_dual_forest_cavity", args.steps_p3, args.invariants_every)
    # P7: the torus. MMHM-R is not given the genus and must compute
    # beta_1 = 2 (closed surface) and the port variants itself.
    ok &= run_problem("P7", "datasets.P7_dual_forest_torus", args.steps_p3, args.invariants_every)
    print("VERIFY:", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
