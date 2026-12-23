# experiments/theory_checks.py
"""Randomized and exhaustive checks of the statements of the paper.

Run:  python -m experiments.theory_checks           C1 to C13
      python -m experiments.theory_checks --r3      C14 to C17
      python -m experiments.theory_checks --r4      C18 to C24
      python -m experiments.theory_checks --r5      C25 to C29
      python -m experiments.theory_checks --c6 --large    C6 with the
                                                    20,480-face sphere

C7 to C29 are described in their functions. C1 to C6:
  C1  randomized falsification of the isolation theorem
      (interior-pivot patch columns acquire no outside users; if no live
      patch pivot is exposed, cascade of deleting the patch == |patch|)
  C2  canonicity of the suffix pivot count
      (#pivots in rows > t == GF2 rank of the row-submatrix > t,
      independent of column insertion order)
  C3  star witness: cascade is not a topological quantity
      (a tree: deleting the first spoke re-reduces all n-1 others)
  C4  row-order lever on a wheel membrane
      (same complex, spokes fresh-on-top vs old-at-bottom)
  C5  real-workload cascade statistics (P3 toggles, P2 growth)
  C6  row-order prediction: with a recency row order (fresh ids on
      re-insertion) every P3 cascade equals the edit size exactly,
      Betti numbers unchanged, at no extra cost
"""
from __future__ import annotations
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mmhm_r.engine import Z2IncrementalReducer


# ---------------------------------------------------------------- helpers
def gf2_rank(columns):
    """Independent GF2 rank. columns: iterable of iterables of row ids."""
    basis = {}  # low -> int bitmask
    r = 0
    for col in columns:
        v = 0
        for i in col:
            v ^= (1 << i)
        while v:
            low = v.bit_length() - 1
            if low in basis:
                v ^= basis[low]
            else:
                basis[low] = v
                r += 1
                break
    return r


def used_by_closure(red, seeds):
    out = set()
    stack = list(seeds)
    while stack:
        j = stack.pop()
        if j in out:
            continue
        out.add(j)
        stack.extend(red.used_by.get(j, ()))
    return out


# ---------------------------------------------------------------- C1
def check1(trials=2000, seed=1):
    rng = random.Random(seed)
    n_exposed_runs = 0
    n_clean_runs = 0
    for t in range(trials):
        red = Z2IncrementalReducer()
        AMB = list(range(60))                       # ambient rows, low ids
        W = list(range(100, 100 + rng.randint(2, 8)))  # patch interior rows, suffix
        cid = 0
        # ambient columns
        for _ in range(rng.randint(5, 40)):
            rows = rng.sample(AMB, rng.randint(1, 6))
            red.add_column(cid, rows); cid += 1
        # patch columns: only they may touch W
        D = []
        for _ in range(rng.randint(2, 10)):
            rows = rng.sample(W, rng.randint(1, len(W))) + \
                   rng.sample(AMB, rng.randint(0, 4))
            red.add_column(cid, rows); D.append(cid); cid += 1
        # more outside columns, inserted after the patch (ambient rows only)
        for _ in range(rng.randint(5, 40)):
            rows = rng.sample(AMB, rng.randint(1, 6))
            red.add_column(cid, rows); cid += 1
        red.check_invariants()

        live_pivots = {d: red.pivot_of_col.get(d) for d in D}
        exposed = [d for d, p in live_pivots.items()
                   if p is not None and p < 100]
        # theorem's characterization of the cascade, computed BEFORE deletion
        predicted = set(D) | used_by_closure(red, exposed)
        dirty_pred = len(predicted)

        red.remove_columns(D)
        red.check_invariants()
        # independent rank check of the surviving matrix
        surv_rank = gf2_rank(red.orig[j] for j in sorted(red.orig))
        assert surv_rank == red.rank, f"trial {t}: rank mismatch"

        if exposed:
            n_exposed_runs += 1
            assert red.last_cascade == dirty_pred, \
                f"trial {t}: cascade {red.last_cascade} != predicted {dirty_pred}"
        else:
            n_clean_runs += 1
            assert red.last_cascade == len(D), \
                f"trial {t}: no exposed pivot but cascade {red.last_cascade} != |D| {len(D)}"
    print(f"C1 PASS: {trials} trials, {n_clean_runs} with all patch pivots interior "
          f"(cascade == |D| in every one), {n_exposed_runs} with exposed pivots "
          f"(cascade == |D| + used_by closure of exposed, in every one)")


# ---------------------------------------------------------------- C2
def check2(trials=500, seed=2):
    rng = random.Random(seed)
    for t in range(trials):
        nrows = rng.randint(4, 14)
        ncols = rng.randint(2, 18)
        cols = [rng.sample(range(nrows), rng.randint(1, nrows))
                for _ in range(ncols)]
        thr = rng.randint(0, nrows - 1)   # suffix = rows > thr
        counts = set()
        for _ in range(6):                # several insertion orders
            order = list(range(ncols))
            rng.shuffle(order)
            red = Z2IncrementalReducer()
            for j in order:
                red.add_column(j, cols[j])
            c = sum(1 for i in red.col_of_pivot if i > thr)
            counts.add(c)
        assert len(counts) == 1, f"trial {t}: suffix pivot count depends on order"
        want = gf2_rank([i for i in c if i > thr] for c in cols)
        assert counts.pop() == want, f"trial {t}: suffix count != submatrix rank"
    print(f"C2 PASS: {trials} matrices x 6 orders, pivots in a row suffix == "
          f"GF2 rank of that row submatrix, independent of column order")


# ---------------------------------------------------------------- C3
def check3():
    sizes = [10, 100, 1000]
    out = []
    for n in sizes:
        red = Z2IncrementalReducer()
        hub = 10 ** 6                    # hub vertex has the largest row id
        # spoke i = edge {hub, v_i}, v ids descending: v_i = n - i
        for i in range(1, n + 1):
            red.add_column(i, [hub, n - i + 1])
        red.check_invariants()
        red.remove_columns([1])          # delete the FIRST spoke
        red.check_invariants()
        out.append((n, red.last_cascade))
    for n, c in out:
        assert c == n, f"star n={n}: cascade {c} != {n}"
    # same star, condition R restored: leaf ids above the hub
    for n in sizes:
        red = Z2IncrementalReducer()
        hub = 0                          # hub now has the SMALLEST id
        for i in range(1, n + 1):
            red.add_column(i, [hub, 10 ** 6 + n - i + 1])
        red.remove_columns([1])
        assert red.last_cascade == 1, \
            f"star n={n} under condition R: cascade {red.last_cascade} != 1"
    print(f"C3 PASS: star graph (a tree, beta trivial): deleting the first "
          f"spoke cascades over the whole star: {out}; with leaf ids above "
          f"the hub (condition R) the same deletions cascade exactly 1")


# ---------------------------------------------------------------- C4
def wheel(red, m, ids):
    """Insert annulus (outside) then membrane (patch) into reducer `red`.
    ids: dict row-name -> id. Rows: spokes s0..s(m-1), rim r0.., outer o0..
    Returns list of membrane column ids."""
    cid = [0]

    def add(rows):
        red.add_column(cid[0], rows)
        cid[0] += 1
        return cid[0] - 1

    # outside annulus faces g_i = {rim_i, outer_i, outer_{i+1}}
    for i in range(m):
        add([ids[("r", i)], ids[("o", i)], ids[("o", (i + 1) % m)]])
    # membrane faces f_i = {spoke_i, spoke_{i+1}, rim_i}
    D = []
    for i in range(m):
        D.append(add([ids[("s", i)], ids[("s", (i + 1) % m)], ids[("r", i)]]))
    # late outside columns that touch rim rows (simulate later edits nearby):
    # chains of rim+outer edges
    for i in range(m):
        add([ids[("r", i)], ids[("r", (i + 1) % m)], ids[("o", i)]])
    return D


def check4(m=12):
    # variant A: spokes on top (fresh interior rows)
    idsA = {}
    for i in range(m):
        idsA[("o", i)] = i
        idsA[("r", i)] = 100 + i
        idsA[("s", i)] = 1000 + i      # suffix
    redA = Z2IncrementalReducer()
    DA = wheel(redA, m, idsA)
    redA.check_invariants()
    expA = [d for d in DA if redA.pivot_of_col.get(d, 10 ** 9) < 1000]
    redA.remove_columns(DA)
    cascA = redA.last_cascade

    # variant B: spokes at the bottom (old interior rows)
    idsB = {}
    for i in range(m):
        idsB[("s", i)] = i             # oldest ids
        idsB[("o", i)] = 100 + i
        idsB[("r", i)] = 1000 + i      # rim on top
    redB = Z2IncrementalReducer()
    DB = wheel(redB, m, idsB)
    redB.check_invariants()
    expB = [d for d in DB if redB.pivot_of_col.get(d, -1) >= 1000 or
            (100 <= redB.pivot_of_col.get(d, -1) < 1000)]
    redB.remove_columns(DB)
    cascB = redB.last_cascade

    print(f"C4: wheel m={m}: fresh interior rows: {len(expA)} exposed membrane "
          f"pivots, toggle cascade {cascA} (|D|={m}); old interior rows: "
          f"{len(expB)} exposed, toggle cascade {cascB}")
    assert cascA < cascB, "row order made no difference"
    print("C4 PASS: identical complex, row order alone changes the cascade")


# ---------------------------------------------------------------- C5
def check5(p3_steps=263, p2_steps=100):
    import importlib
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from experiments.bench_redo import METHODS

    def run(pkg_name, steps):
        pkg = importlib.import_module(pkg_name)
        upd = importlib.import_module(pkg_name + ".updates")
        cfg = pkg.load_cfg(None)
        K_gen = pkg.make_initial_complex(cfg)
        ops = upd.make_update_sequence(K_gen, cfg)
        K = pkg.make_initial_complex(cfg)
        algo = METHODS["mmhm_r"]()
        algo.init(K)
        casc, live = [], []
        for i, op in enumerate(ops):
            if i >= steps:
                break
            algo.update(op)
            casc.append(algo.engine.last_cascade)
            live.append(algo.engine.reducers[algo.engine.d].n_cols)
        return casc, live

    casc3, _ = run("datasets.P3_dual_forest_cavity", p3_steps)
    s = 24  # membrane size (P3 default port size)
    small = sum(1 for c in casc3 if c <= 3 * s)
    srt = sorted(casc3)
    print(f"C5 P3 (s={s}): n={len(casc3)} steps, median {srt[len(srt)//2]}, "
          f"p95 {srt[int(0.95*len(srt))]}, max {max(casc3)}; "
          f"{small}/{len(casc3)} steps have cascade <= 3s "
          f"(tail = reach through exposed pivots)")

    casc2, live2 = run("datasets.P2_adaptive_refinement", p2_steps)
    half = len(casc2) // 2
    m1 = sum(casc2[:half]) / half
    m2 = sum(casc2[half:]) / (len(casc2) - half)
    print(f"C5 P2: cascade mean first half {m1:.1f} vs second half {m2:.1f} "
          f"(live 3-columns {live2[half]} -> {live2[-1]}): grows with the "
          f"live matrix, not with the edit size")


# ---------------------------------------------------------------- C6
def _run_workload(pkg_name, cfg_path, steps, method, inv_every=0):
    """Run `method` on a dataset; return per-step records
    (cascade, betti, edit size = columns added+removed over dims >= 1,
    frozenset of removed top cells) and wall seconds."""
    import importlib
    import time
    from experiments.bench_redo import METHODS

    pkg = importlib.import_module(pkg_name)
    upd = importlib.import_module(pkg_name + ".updates")
    cfg = pkg.load_cfg(cfg_path)
    K_gen = pkg.make_initial_complex(cfg)
    ops = upd.make_update_sequence(K_gen, cfg)
    K = pkg.make_initial_complex(cfg)
    algo = METHODS[method]()
    algo.init(K)
    eng = algo.engine
    edits, rm_keys = [], []
    orig_feed = eng._feed

    def feed(added, removed, count_pinned):
        edits.append(sum(len(a) for a in added[1:]) +
                     sum(len(r) for r in removed[1:]))
        rm_keys.append(frozenset(removed[eng.d]))
        orig_feed(added, removed, count_pinned)

    eng._feed = feed
    casc, bettis = [], []
    t0 = time.perf_counter()
    for i, op in enumerate(ops):
        if steps and i >= steps:
            break
        algo.update(op)
        casc.append(eng.last_cascade)
        bettis.append(tuple(eng.betti()))
        if inv_every and i % inv_every == 0:
            for r in eng.reducers[1:]:
                r.check_invariants()
    wall = time.perf_counter() - t0
    return casc, bettis, edits, rm_keys, wall


def _stats(xs):
    s = sorted(xs)
    return s[len(s) // 2], s[int(0.95 * len(s))], max(s)


def _compare(label, pkg, cfg, steps):
    """Run baseline and recency on one dataset; check Betti equality and
    split the recency deviations into first removals vs later ones."""
    c0, b0, e0, k0, t0 = _run_workload(pkg, cfg, steps, "mmhm_r",
                                       inv_every=50)
    c1, b1, e1, k1, t1 = _run_workload(pkg, cfg, steps, "mmhm_r_recency",
                                       inv_every=50)
    assert b0 == b1, f"{label}: Betti sequences differ under recency rows"
    assert e0 == e1 and k0 == k1, f"{label}: edit streams differ (harness bug)"
    def split(casc):
        seen = set()
        first_extra, later_extra = [], []
        for i, (c, e, key) in enumerate(zip(casc, e1, k1)):
            extra = c - e
            if key and key not in seen:    # first removal of this patch
                seen.add(key)
                if extra:
                    first_extra.append((i, extra))
            elif extra:
                later_extra.append((i, extra))
        return first_extra, later_extra, len(seen)

    f0, l0, nports = split(c0)
    f1, l1, _ = split(c1)
    med0, p95_0, mx0 = _stats(c0)
    med1, p95_1, mx1 = _stats(c1)

    def fmt(fx, lx):
        return (f"{len(fx)} first removals (max +"
                f"{max((x for _, x in fx), default=0)}), {len(lx)} later "
                f"steps (max +{max((x for _, x in lx), default=0)}, total +"
                f"{sum(x for _, x in lx)})")

    print(f"C6 {label} ({len(c1)} steps, {nports} ports):\n"
          f"   baseline: median {med0}, p95 {p95_0}, max {mx0}, "
          f"wall {t0:.2f}s; cascade > edit: {fmt(f0, l0)}\n"
          f"   recency : median {med1}, p95 {p95_1}, max {mx1}, "
          f"wall {t1:.2f}s; cascade > edit: {fmt(f1, l1)}")
    return l1, (med0, p95_0, mx0, t0, med1, p95_1, mx1, t1, len(c1))


def check6(p3_steps=263, p2_steps=100, large=False):
    # Clean regime: ONE port, so after its first removal every toggle is the
    # exact setting of the recency prediction (kappa = 0, condition R via
    # fresh re-insertion ids, no interleaved deletions). The prediction is
    # cascade == edit size on EVERY later step, with zero tolerance.
    one_port_cfg = str(Path(__file__).resolve().parents[1] /
                       "experiments" / "p3_one_port.yaml")
    later, _ = _compare("P3_one_port", "datasets.P3_dual_forest_cavity",
                        one_port_cfg, 0)
    assert not later, (f"one-port P3: cascade exceeded edit size after "
                       f"warm-up at steps {later[:5]}")
    print("C6 PASS (clean regime): single-port P3, after the first removal "
          "every cascade equals the edit size exactly")

    # Multi-port regime: the two known hypothesis breaches (another port open
    # at insertion time -> kappa >= 1; interleaved deletions re-expose a
    # column) each cost a bounded handful of columns.
    later, _ = _compare("P3_default", "datasets.P3_dual_forest_cavity",
                        None, p3_steps)
    mx = max((x for _, x in later), default=0)
    assert mx <= 4, f"P3 default: post-warm-up excess {mx} larger than expected"
    if large:
        later, _ = _compare(
            "P3_large", "datasets.P3_dual_forest_cavity",
            "datasets/P3_dual_forest_cavity/config_scale_large_fast.yaml", 0)

    # P2: recency must not change answers, and is predicted NOT to help.
    c0, b0, _, _, _ = _run_workload("datasets.P2_adaptive_refinement", None,
                                    p2_steps, "mmhm_r")
    c1, b1, _, _, _ = _run_workload("datasets.P2_adaptive_refinement", None,
                                    p2_steps, "mmhm_r_recency")
    assert b0 == b1, "P2: Betti sequences differ under recency rows"
    m0 = sum(c0) / len(c0)
    m1 = sum(c1) / len(c1)
    print(f"C6 P2 ({len(c1)} steps): cascade mean {m0:.1f} baseline vs "
          f"{m1:.1f} recency: no isolation, so row order cannot help, "
          f"as predicted")
    print("C6 PASS")


# ---------------------------------------------------------------- C7
def _statewise_W(red, D):
    """Interior rows of D in the CURRENT state: rows that occur in no live
    original support outside D."""
    Dset = set(D)
    inside, outside = set(), set()
    for j, s in red.orig.items():
        (inside if j in Dset else outside).update(s)
    return inside - outside


def check7(trials=1500, seed=7):
    """Statewise cascade characterization under ARBITRARY interleaved
    insertions and deletions: for any reachable quiescent state and any
    deletion set D,  closure(D) == D union closure(X(D)),  X(D) = deleted
    columns whose pivot row is not interior to D."""
    rng = random.Random(seed)
    n_events = n_nontrivial = n_interior_with_users = 0
    for t in range(trials):
        red = Z2IncrementalReducer()
        nrows = rng.randint(6, 40)
        cid = 0
        live = []
        for _ in range(rng.randint(10, 120)):
            if live and rng.random() < 0.35:
                # random interleaved deletion
                k = rng.randint(1, min(len(live), 6))
                D = rng.sample(live, k)
                W = _statewise_W(red, D)
                X = [d for d in D
                     if d in red.pivot_of_col and red.pivot_of_col[d] not in W]
                lhs = used_by_closure(red, D)
                rhs = set(D) | used_by_closure(red, X)
                assert lhs == rhs, (
                    f"trial {t}: closure(D) != D + closure(X): "
                    f"only-in-lhs {sorted(lhs - rhs)[:5]}")
                interior = [d for d in D if d not in X]
                if any(red.used_by.get(d) for d in interior):
                    n_interior_with_users += 1
                if lhs != set(D):
                    n_nontrivial += 1
                red.remove_columns(D)
                assert red.last_cascade == len(lhs)
                live = [j for j in live if j not in set(D)]
                n_events += 1
            else:
                rows = rng.sample(range(nrows), rng.randint(1, min(6, nrows)))
                red.add_column(cid, rows)
                live.append(cid)
                cid += 1
        red.check_invariants()
        surv = gf2_rank(red.orig[j] for j in sorted(red.orig))
        assert surv == red.rank, f"trial {t}: final rank mismatch"
    print(f"C7 PASS: {trials} random interleaved runs, {n_events} deletion "
          f"events; statewise closure(D) == D + closure(X) in every one "
          f"({n_nontrivial} with nonempty cascade beyond D, "
          f"{n_interior_with_users} where an interior-pivoted deleted column "
          f"had direct users)")


# ---------------------------------------------------------------- C8
def _kappa(red, D, W):
    """kappa(D) = r(M) - r(M without D) - rank M[W, D], from originals."""
    Dset = set(D)
    r = gf2_rank(red.orig[j] for j in sorted(red.orig))
    rbar = gf2_rank(red.orig[j] for j in sorted(red.orig) if j not in Dset)
    rW = gf2_rank([i for i in red.orig[j] if i in W] for j in sorted(D))
    return r - rbar - rW, r, rbar, rW


def _liberated_dim(red, D, W):
    """Independent computation of dim ker(H_{k-1}(A) -> H_{k-1}(K)) =
    dim { z in im M : z|_W = 0 } - rank M_outside, via an explicit basis
    of im M and Gaussian elimination on the W block."""
    cols = sorted(red.orig)
    Dset = set(D)
    # basis of im M as bitmasks, by elimination on the leading bit
    basis = []
    for j in cols:
        v = 0
        for i in red.orig[j]:
            v ^= (1 << i)
        for b in basis:
            if (v ^ b) < v:
                v ^= b
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    wmask = 0
    for i in W:
        wmask |= (1 << i)
    # dim of the W-free subspace of span(basis): dim - rank of W-projection
    wproj = []
    for b in basis:
        v = b & wmask
        for w in wproj:
            if (v ^ w) < v:
                v ^= w
        if v:
            wproj.append(v)
            wproj.sort(reverse=True)
    dim_v0 = len(basis) - len(wproj)
    rbar = gf2_rank(red.orig[j] for j in cols if j not in Dset)
    return dim_v0 - rbar


def check8(trials=800, seed=8):
    """kappa(D) equals the rank of the connecting map of the pair, computed
    two ways: the three-rank formula vs an explicit basis computation of
    dim(W-free boundaries)/dim(outside boundaries). Also: on states where
    the patch was inserted LAST (the old Prop setting), the engine's exposed
    pivot count equals kappa exactly."""
    rng = random.Random(seed)
    n_pos = n_zero = n_lastpatch = 0
    for t in range(trials):
        red = Z2IncrementalReducer()
        nlow = rng.randint(4, 24)
        W_hi = list(range(100, 100 + rng.randint(1, 6)))
        cid = 0
        outside = []
        for _ in range(rng.randint(3, 30)):
            red.add_column(cid, rng.sample(range(nlow),
                                           rng.randint(1, min(5, nlow))))
            outside.append(cid); cid += 1
        D = []
        for _ in range(rng.randint(2, 8)):
            rows = rng.sample(W_hi, rng.randint(1, len(W_hi))) + \
                   rng.sample(range(nlow), rng.randint(0, 3))
            red.add_column(cid, rows); D.append(cid); cid += 1
        W = _statewise_W(red, D)
        k_formula, r, rbar, rW = _kappa(red, D, W)
        k_basis = _liberated_dim(red, D, W)
        assert k_formula == k_basis, \
            f"trial {t}: kappa formula {k_formula} != basis computation {k_basis}"
        # patch inserted last + condition R (W rows are the top block):
        if all(i > nlow for i in W):
            X = [d for d in D
                 if d in red.pivot_of_col and red.pivot_of_col[d] not in W]
            assert len(X) == k_formula, \
                f"trial {t}: patch-last exposure {len(X)} != kappa {k_formula}"
            n_lastpatch += 1
        if k_formula > 0:
            n_pos += 1
        else:
            n_zero += 1
    print(f"C8 PASS: {trials} states, kappa == rank of the connecting map "
          f"(two independent computations) in every one; {n_zero} with "
          f"kappa=0, {n_pos} with kappa>0; on all {n_lastpatch} patch-last "
          f"states the engine's exposed count equals kappa exactly")


# ---------------------------------------------------------------- C9
def check9(trials=4000, seed=9):
    """Decomposition |X(D)| = kappa(D) + Delta(D) under condition R, with
    the exact identity Delta = rank(M_outside) - S0, where S0 = number of
    pivoted SURVIVOR columns whose reduced support avoids W. Searches for
    Delta < 0 (none expected; a hit would refute the conjecture)."""
    rng = random.Random(seed)
    n_states = n_pos = n_zero = 0
    neg = []
    for t in range(trials):
        red = Z2IncrementalReducer()
        nlow = rng.randint(4, 20)
        W_hi = list(range(100, 100 + rng.randint(1, 5)))
        cid = 0
        outside_live, patch_live = [], []
        # arbitrary interleaving of outside and patch columns, with deletions
        for _ in range(rng.randint(8, 60)):
            z = rng.random()
            if z < 0.42 or not (outside_live or patch_live):
                red.add_column(cid, rng.sample(range(nlow),
                                               rng.randint(1, 4)))
                outside_live.append(cid); cid += 1
            elif z < 0.72:
                rows = rng.sample(W_hi, rng.randint(1, len(W_hi))) + \
                       rng.sample(range(nlow), rng.randint(0, 3))
                red.add_column(cid, rows); patch_live.append(cid); cid += 1
            else:
                pool = outside_live + patch_live
                D0 = rng.sample(pool, rng.randint(1, min(4, len(pool))))
                red.remove_columns(D0)
                outside_live = [j for j in outside_live if j not in set(D0)]
                patch_live = [j for j in patch_live if j not in set(D0)]
        if not patch_live:
            continue
        D = patch_live
        W = _statewise_W(red, D)
        if not all(i > nlow for i in W):
            continue        # condition R violated in this state; skip
        k_formula, r, rbar, rW = _kappa(red, D, W)
        Dset = set(D)
        X = [d for d in D
             if d in red.pivot_of_col and red.pivot_of_col[d] not in W]
        S0 = Ps = PsW = 0
        for j in red.orig:
            if j in Dset or j not in red.pivot_of_col:
                continue
            Ps += 1
            if red.red[j] & W:
                PsW += 1
            else:
                S0 += 1
        delta = len(X) - k_formula
        # the three proved identities (paper: exposure decomposition)
        assert Ps <= rbar, f"trial {t}: pivoted survivors exceed their rank"
        assert delta == rbar - S0, \
            f"trial {t}: identity broken: delta {delta} != rbar-S0 {rbar - S0}"
        assert delta == (rbar - Ps) + PsW, \
            f"trial {t}: two-term decomposition broken"
        n_states += 1
        if delta > 0:
            n_pos += 1
        elif delta == 0:
            n_zero += 1
        else:
            neg.append(t)
    assert not neg, f"Delta < 0 found in trials {neg[:10]}: theorem FALSE"
    print(f"C9 PASS: {n_states} condition-R states with interleaved "
          f"histories; Delta == rbar - S0 == (rbar - Ps) + PsW and "
          f"Ps <= rbar held in all; Delta = 0 in {n_zero}, Delta > 0 in "
          f"{n_pos}, Delta < 0 never (as the theorem requires)")


# ------------------------------------------------- C10: the corrected pair
def _mask(rows):
    m = 0
    for i in rows:
        m |= (1 << i)
    return m


def _span_dim(masks):
    basis = []
    for v in masks:
        for b in basis:
            if (v ^ b) < v:
                v ^= b
        if v:
            basis.append(v)
            basis.sort(reverse=True)
    return len(basis)


def _ker_combos(cols_masks):
    """Kernel of a GF2 matrix (column masks): list of column-combination
    masks summing to zero."""
    basis, kers = [], []
    for idx, v in enumerate(cols_masks):
        combo = 1 << idx
        for bv, bc in basis:
            if (v ^ bv) < v:
                v ^= bv
                combo ^= bc
        if v:
            basis.append((v, combo))
            basis.sort(key=lambda t: -t[0])
        else:
            kers.append(combo)
    return kers


def _connecting_rank_chain_level(nv, edges, tris, D, W):
    """dim ker(H_1(A) -> H_1(K^(2))) for the pair that removes exactly the
    triangles D and the edges W, computed INDEPENDENTLY of the three-rank
    formula: uses boundary_1 (vertex incidences), which the formula never
    touches. edges: list of frozensets of 2 vertices; tris: of 3.
    dim ker = dim(Z_1(A) ^ B_1(K)) - dim B_1(A)."""
    from itertools import combinations as comb
    eid = {e: i for i, e in enumerate(edges)}
    A_edges = [i for i in range(len(edges)) if i not in W]
    d1_cols = [_mask(sorted(edges[i])) for i in A_edges]
    z1A = []
    for combo in _ker_combos(d1_cols):
        m, b = 0, combo
        while b:
            k = b.bit_length() - 1
            b ^= (1 << k)
            m |= (1 << A_edges[k])
        z1A.append(m)
    d2 = [_mask([eid[frozenset(e)] for e in comb(sorted(t), 2)])
          for t in tris]
    b1A = [d2[i] for i in range(len(tris)) if i not in D]
    dim_int = _span_dim(z1A) + _span_dim(d2) - _span_dim(z1A + d2)
    return dim_int - _span_dim(b1A)


def _kappa_masks(cols, D, W):
    wmask = _mask(W)
    r = _span_dim(list(cols))
    rbar = _span_dim([c for i, c in enumerate(cols) if i not in D])
    rW = _span_dim([c & wmask for i, c in enumerate(cols) if i in D])
    return r - rbar - rW


def check10(trials=400, seed=10):
    """Pair theorem for kappa. The three-rank kappa(D, W)
    equals the connecting-map rank of the pair that removes EXACTLY the
    columns D and the rows W, verified against an independent chain-level
    computation that uses boundary_1. Regression: the pinned filled
    triangle shows kappa(D, W_max) differs from the actual pair when lower
    simplices survive."""
    from itertools import combinations as comb
    rng = random.Random(seed)

    # pinned filled triangle: the counterexample that broke the old claim
    edges = [frozenset({0, 1}), frozenset({0, 2}), frozenset({1, 2})]
    tris = [frozenset({0, 1, 2})]
    eid = {e: i for i, e in enumerate(edges)}
    cols = [_mask([eid[frozenset(e)] for e in comb(sorted(t), 2)])
            for t in tris]
    k_max = _kappa_masks(cols, {0}, {0, 1, 2})
    k_act = _kappa_masks(cols, {0}, set())
    lib_act = _connecting_rank_chain_level(3, edges, tris, {0}, set())
    lib_max = _connecting_rank_chain_level(3, edges, tris, {0}, {0, 1, 2})
    assert (k_max, k_act, lib_act, lib_max) == (0, 1, 1, 0), \
        "triangle regression failed"

    n_diff = 0
    for t in range(trials):
        nv = rng.randint(4, 8)
        all_tris = list(comb(range(nv), 3))
        tris = [frozenset(x) for x in rng.sample(
            all_tris, rng.randint(2, min(12, len(all_tris))))]
        # edge set: all faces of the triangles plus a few extra edges, so
        # some rows have no live incident 2-simplex at all
        edges = sorted({frozenset(e) for tt in tris
                        for e in comb(sorted(tt), 2)} |
                       {frozenset(e) for e in rng.sample(
                           list(comb(range(nv), 2)), rng.randint(0, 6))})
        eid = {e: i for i, e in enumerate(edges)}
        cols = [_mask([eid[frozenset(e)] for e in comb(sorted(tt), 2)])
                for tt in tris]
        D = set(rng.sample(range(len(tris)), rng.randint(1, len(tris))))
        surv_edges = {eid[frozenset(e)] for i, tt in enumerate(tris)
                      if i not in D for e in comb(sorted(tt), 2)}
        Wmax = set(range(len(edges))) - surv_edges
        Wrand = set(rng.sample(sorted(Wmax), rng.randint(0, len(Wmax)))) \
            if Wmax else set()
        # three admissible W: actual = empty (all lower simplices pinned),
        # a random admissible subset, and W_max
        for Wtest in (set(), Wrand, Wmax):
            kf = _kappa_masks(cols, D, Wtest)
            lib = _connecting_rank_chain_level(nv, edges, tris, D, Wtest)
            assert kf == lib, (f"trial {t}: kappa {kf} != chain-level "
                               f"connecting rank {lib} (|W|={len(Wtest)})")
        if _kappa_masks(cols, D, Wmax) != _kappa_masks(cols, D, set()):
            n_diff += 1
    print(f"C10 PASS: pinned-triangle regression (kappa(W_max)=0 vs actual "
          f"pair rank delta=1) + {trials} random 2-complexes x 3 admissible "
          f"W each: kappa(D, W) == chain-level connecting rank of the pair "
          f"removing exactly (D, W), always; {n_diff} instances where the "
          f"actual and auxiliary pairs have different connecting ranks")


# ---------------------------------------- C11-C13: unconditional decomposition
def _decomp_terms(red, D, W):
    """r, rbar, rW, kappa, X, P_s, P_sW, P_DW, Gamma, Delta and whether any
    surviving red meets W, for deletion set D and admissible row set W."""
    Dset, wset = set(D), set(W)
    r = gf2_rank(red.orig[j] for j in sorted(red.orig))
    rbar = gf2_rank(red.orig[j] for j in sorted(red.orig) if j not in Dset)
    rW = gf2_rank([i for i in red.orig[j] if i in wset] for j in sorted(D))
    X = [d for d in D if d in red.pivot_of_col
         and red.pivot_of_col[d] not in wset]
    Ps = PsW = PDW = smw = 0
    for j in red.orig:
        piv = red.pivot_of_col.get(j)
        if piv is None:
            continue
        if j in Dset:
            PDW += piv in wset
        else:
            Ps += 1
            PsW += piv in wset
            smw += bool(red.red[j] & wset)
    kap = r - rbar - rW
    return dict(r=r, rbar=rbar, rW=rW, kappa=kap, X=X, Ps=Ps, PsW=PsW,
                PDW=PDW, Gamma=rW - (PDW + PsW),
                Delta=(rbar - Ps) + PsW, surv_meets_W=smw)


def _uses_closure(red, seeds):
    out = set()
    stack = list(seeds)
    while stack:
        j = stack.pop()
        if j in out:
            continue
        out.add(j)
        stack.extend(red.uses.get(j, ()))
    return out


def _cond_R(red, W):
    rows_live = set()
    for s in red.orig.values():
        rows_live |= s
    nonW = rows_live - W
    return (not W) or (not nonW) or min(W) > max(nonW)


def _interleaved_events(trials, seed, p_del=0.33):
    """Yield (red, D, W) at every deletion event of random interleaved
    histories, then perform the deletion."""
    rng = random.Random(seed)
    for t in range(trials):
        red = Z2IncrementalReducer()
        nrows = rng.randint(6, 36)
        cid = 0
        live = []
        for _ in range(rng.randint(10, 100)):
            if live and rng.random() < p_del:
                D = rng.sample(live, rng.randint(1, min(len(live), 6)))
                W = _statewise_W(red, D)
                yield t, rng, red, D, W
                red.remove_columns(D)
                live = [j for j in live if j not in set(D)]
            else:
                red.add_column(cid, rng.sample(range(nrows),
                                               rng.randint(1, min(6, nrows))))
                live.append(cid)
                cid += 1
        red.check_invariants()


def check11(trials=1200, seed=11):
    """Exposure decomposition: at EVERY deletion event
    of random interleaved histories, |X| = kappa + Gamma + Delta with
    Gamma = rW - P_W >= 0 and Delta = (rbar - P_s) + P_sW >= 0, no row
    order or history hypothesis. Also: the cascade characterization holds
    for a random admissible W below W_max."""
    n_ev = n_g = n_d = n_sub = 0
    for t, rng, red, D, W in _interleaved_events(trials, seed):
        tm = _decomp_terms(red, D, W)
        assert tm["r"] == len(tm["X"]) + tm["PDW"] + tm["Ps"], \
            f"trial {t}: pivot partition broken"
        assert len(tm["X"]) == tm["kappa"] + tm["Gamma"] + tm["Delta"], \
            f"trial {t}: three-term identity broken: {tm}"
        assert tm["Gamma"] >= 0 and tm["Delta"] >= 0, f"trial {t}: sign: {tm}"
        assert tm["Ps"] <= tm["rbar"] and tm["PDW"] <= tm["rW"]
        n_g += tm["Gamma"] > 0
        n_d += tm["Delta"] > 0
        if W:
            Wsub = set(rng.sample(sorted(W), rng.randint(0, len(W))))
            Xsub = [d for d in D if d in red.pivot_of_col
                    and red.pivot_of_col[d] not in Wsub]
            assert used_by_closure(red, D) == set(D) | used_by_closure(
                red, Xsub), f"trial {t}: cascade char fails for sub-W"
            n_sub += 1
        n_ev += 1
    print(f"C11 PASS: {n_ev} deletion events, three-term identity, both "
          f"signs and the pivot partition held in all; Gamma > 0 in {n_g}, "
          f"Delta > 0 in {n_d}; cascade characterization verified for a "
          f"random admissible sub-W at {n_sub} events")


def check12(trials=1200, seed=12):
    """Condition L: where every exposed deleted column's red
    avoids W, no surviving red meets W, P_sW = 0, P_DW = rW, Gamma = 0.
    R implies L; L holds strictly more often."""
    n_L = n_LnotR = n_R = 0
    for t, rng, red, D, W in _interleaved_events(trials, seed):
        tm = _decomp_terms(red, D, W)
        condL = all(not (red.red[d] & W) for d in tm["X"])
        condR = _cond_R(red, W)
        if condR:
            n_R += 1
            assert condL, f"trial {t}: R holds but L fails"
        if condL:
            n_L += 1
            assert tm["surv_meets_W"] == 0, \
                f"trial {t}: survivor red meets W under L"
            assert tm["PsW"] == 0 and tm["PDW"] == tm["rW"] \
                and tm["Gamma"] == 0, f"trial {t}: L consequences fail: {tm}"
            n_LnotR += not condR
    print(f"C12 PASS: condition L held at {n_L} events ({n_LnotR} of them "
          f"with global condition R broken, so L is strictly weaker); under "
          f"L always: survivors avoid W, P_sW = 0, P_DW = rW, Gamma = 0; "
          f"R held at {n_R} events and implied L at every one")


def check13(trials=1200, seed=13):
    """P_sW = 0 and Gamma = 0 under condition R, and
    Delta = 0 whenever no surviving column's uses-closure meets D."""
    n_R = n_ind = n_R_dpos = 0
    for t, rng, red, D, W in _interleaved_events(trials, seed):
        tm = _decomp_terms(red, D, W)
        if _cond_R(red, W):
            n_R += 1
            assert tm["PsW"] == 0, f"trial {t}: P_sW != 0 under R"
            assert tm["Gamma"] == 0, f"trial {t}: Gamma != 0 under R"
            n_R_dpos += tm["Delta"] > 0
        Dset = set(D)
        if not (_uses_closure(red, [j for j in red.orig if j not in Dset])
                & Dset):
            n_ind += 1
            assert tm["Delta"] == 0, \
                f"trial {t}: survivors independent of D but Delta > 0"
    print(f"C13 PASS: P_sW = 0 and Gamma = 0 at all {n_R} condition-R "
          f"events (Delta > 0 at {n_R_dpos} of them: R does NOT imply "
          f"Delta = 0); Delta = 0 at all {n_ind} events where no survivor "
          f"transitively uses a deleted column")


# ------------------------------- C14-C17 (--r3)
def _X(red, D, W):
    return [d for d in D if d in red.pivot_of_col
            and red.pivot_of_col[d] not in W]


def check14(trials=1200, seed=14):
    """The cascade theorem C(D) = D u cl(X(D,W)) holds for every admissible
    W, but cl(X(D,W)) itself DEPENDS on W: only cl(X(D,W)) minus D (the
    re-reduced survivors) is W-independent. Regression: the pinned filled
    triangle, where cl(X(D, empty)) = {t} and cl(X(D, W_max)) = empty."""
    # pinned triangle: rows 0,1,2 = the three edges, column t = the 2-cell
    red = Z2IncrementalReducer()
    red.add_column(100, [0, 1, 2])
    D = [100]
    Wmax = _statewise_W(red, D)
    assert Wmax == {0, 1, 2}
    c_empty = used_by_closure(red, _X(red, D, set()))
    c_max = used_by_closure(red, _X(red, D, Wmax))
    assert c_empty == {100} and c_max == set(), (c_empty, c_max)
    assert c_empty - set(D) == c_max - set(D) == used_by_closure(red, D) - set(D)
    # randomized: three admissible W per event (empty, random sub-W, W_max)
    n_ev = n_diff = 0
    for t, rng, red, D, W in _interleaved_events(trials, seed):
        Dset = set(D)
        casc = used_by_closure(red, D)
        Ws = [set(), set(rng.sample(sorted(W), rng.randint(0, len(W)))), W]
        cls = [used_by_closure(red, _X(red, D, w)) for w in Ws]
        for c in cls:
            assert c - Dset == casc - Dset, f"trial {t}: survivor part depends on W"
            assert Dset | c == casc, f"trial {t}: cascade theorem fails"
        n_diff += len({frozenset(c) for c in cls}) > 1
        n_ev += 1
    print(f"C14 PASS: pinned-triangle regression (cl(X) = {{t}} for W = "
          f"empty, empty for W = W_max, survivor part equal); {n_ev} random "
          f"events: cl(X(D,W)) minus D is the same for all three W at every "
          f"event, while cl(X(D,W)) itself differs between W at {n_diff}")


def check15(trials=1200, seed=15):
    """Exposure bounds: 0 <= kappa, Gamma, Delta <= |X| <= (# pivoted
    deleted columns) <= rank M_D <= |D|, hence Delta <= rank M_D - kappa -
    Gamma. Independent of the decomposition proof: uses only the
    independence of the originals of pivoted columns."""
    n_ev = n_tight = n_xpos = 0
    for t, rng, red, D, W in _interleaved_events(trials, seed):
        tm = _decomp_terms(red, D, W)
        nX = len(tm["X"])
        piv_del = sum(1 for d in D if d in red.pivot_of_col)
        rD = gf2_rank(red.orig[d] for d in D)
        piv_orig = [red.orig[j] for j in red.orig if j in red.pivot_of_col]
        assert gf2_rank(piv_orig) == len(piv_orig), f"trial {t}: pivoted originals dependent"
        assert 0 <= tm["kappa"] <= nX and 0 <= tm["Gamma"] <= nX \
            and 0 <= tm["Delta"] <= nX, f"trial {t}: term out of [0,|X|]: {tm}"
        assert nX <= piv_del <= rD <= len(D), f"trial {t}: bound chain fails"
        assert tm["Delta"] <= rD - tm["kappa"] - tm["Gamma"]
        n_tight += nX == rD
        n_xpos += nX > 0
        n_ev += 1
    print(f"C15 PASS: {n_ev} events: 0 <= kappa, Gamma, Delta <= |X| <= "
          f"#pivoted deleted <= rank M_D <= |D| at every one ({n_xpos} with "
          f"|X| > 0, {n_tight} with |X| = rank M_D)")


def dep_masks(red, D, cols):
    """For each column j in `cols`: bitmask over D whose bit i is the
    coefficient of the deleted original D[i] in the unfolded combination
    R_j = XOR of originals (eq. unfold), i.e. the parity of the number of
    uses-paths from j to D[i]. Iterative DP over the uses DAG, O(edges)."""
    bit = {d: 1 << i for i, d in enumerate(D)}
    memo = {}
    for root in cols:
        stack = [(root, False)]
        while stack:
            j, done = stack.pop()
            if j in memo:
                continue
            if done:
                m = bit.get(j, 0)
                for p in red.uses.get(j, ()):
                    m ^= memo[p]
                memo[j] = m
            else:
                stack.append((j, True))
                for p in red.uses.get(j, ()):
                    if p not in memo:
                        stack.append((p, False))
    return {j: memo[j] for j in cols}


def value_change_stats(red, D):
    """Run the deletion of D on `red` and classify the re-reduced survivors
    S = C(D) minus D: trace-invalidated (all of S, by definition), algebraically
    dependent on D (a deleted original has coefficient 1 in the unfolded
    combination of the stored R_j), stored vector containing a removed row,
    vector changed, pivot changed. Returns counts; performs the deletion."""
    Dset = set(D)
    casc = used_by_closure(red, D)
    S = sorted(casc - Dset)
    W = _statewise_W(red, D)
    masks = dep_masks(red, list(D), S)
    alg = {j for j in S if masks[j]}
    before = {j: (frozenset(red.red[j]), red.pivot_of_col.get(j)) for j in S}
    dead_row = sum(1 for j in S if red.red[j] & W)
    red.remove_columns(D)
    chg = {j for j in S if frozenset(red.red[j]) != before[j][0]}
    pchg = sum(1 for j in S if red.pivot_of_col.get(j) != before[j][1])
    return dict(reset=len(S), alg_dep=len(alg), dead_row=dead_row,
                value_changed=len(chg), pivot_changed=pchg,
                unchanged=len(S) - len(chg),
                changed_and_indep=len(chg - alg),
                unchanged_and_dep=len(alg - chg))


def check16(trials=1200, seed=16):
    """Algorithmic invalidation is not algebraic necessity. Every survivor
    in C(D) minus D has a stored trace through D and is re-reduced, but its
    reduced VECTOR may come out unchanged, and its unfolded combination may
    not involve any deleted original at all (two trace paths cancel over F2).
    Counts these on random interleaved histories; asserts only facts the
    theory implies: a survivor whose stored vector contains a removed row
    must change, and every changed vector belongs to C(D) minus D."""
    tot = dict(reset=0, alg_dep=0, dead_row=0, value_changed=0,
               pivot_changed=0, unchanged=0, changed_and_indep=0,
               unchanged_and_dep=0)
    n_ev = 0
    rng = random.Random(seed)
    for t in range(trials):
        red = Z2IncrementalReducer()
        nrows = rng.randint(6, 36)
        cid = 0
        live = []
        for _ in range(rng.randint(10, 100)):
            if live and rng.random() < 0.33:
                D = rng.sample(live, rng.randint(1, min(len(live), 6)))
                untouched = {j: frozenset(red.red[j]) for j in red.orig
                             if j not in used_by_closure(red, D)}
                st = value_change_stats(red, D)
                for j, v in untouched.items():
                    assert frozenset(red.red[j]) == v, "column outside C(D) changed"
                assert st["value_changed"] >= st["dead_row"]
                for k in tot:
                    tot[k] += st[k]
                live = [j for j in live if j not in set(D)]
                n_ev += 1
            else:
                red.add_column(cid, rng.sample(range(nrows),
                                               rng.randint(1, min(6, nrows))))
                live.append(cid)
                cid += 1
        red.check_invariants()
    print(f"C16 PASS: {n_ev} events, {tot['reset']} survivors re-reduced: "
          f"{tot['value_changed']} changed their reduced vector "
          f"({tot['pivot_changed']} their pivot), {tot['unchanged']} came out "
          f"identical; {tot['alg_dep']} had a deleted original in their "
          f"unfolded combination, {tot['reset'] - tot['alg_dep']} had trace "
          f"paths to D that cancel over F2; changed although independent of D: "
          f"{tot['changed_and_indep']}, unchanged although dependent: "
          f"{tot['unchanged_and_dep']}; {tot['dead_row']} stored a removed "
          f"row (forced change); columns outside C(D) never changed")
    return tot


def _star(n, hub_high=True, leaves_desc=True):
    """Star graph: hub row and n leaf rows, spokes e_1..e_n inserted in
    order. Returns (red, spokes, leaf_rows)."""
    red = Z2IncrementalReducer()
    leaf = list(range(n))[::-1] if leaves_desc else list(range(n))
    if hub_high:
        hub = n
    else:
        hub = 0
        leaf = [x + 1 for x in leaf]
    for i in range(n):
        red.add_column(1000 + i, [hub, leaf[i]])
    return red, [1000 + i for i in range(n)], leaf


def check17(ns=(10, 100, 1000)):
    """The star (Proposition 'no topological bound'), with the row order
    stated exactly. Hub row above all leaf rows: deleting the first spoke
    re-reduces all n - 1 others, for either leaf order; the decomposition
    puts the single conduit in Delta when leaf rows DEcrease along the
    insertion order and in Gamma when they INcrease. Leaf rows above the
    hub: cascade 1. In the decreasing case only ONE re-reduced survivor
    changes its reduced vector (cancellation over F2)."""
    for n in ns:
        out = {}
        for desc in (True, False):
            red, sp, leaf = _star(n, hub_high=True, leaves_desc=desc)
            D = [sp[0]]
            W = {leaf[0]}
            assert _statewise_W(red, D) == W
            tm = _decomp_terms(red, D, W)
            st = value_change_stats(red, D)
            assert red.last_cascade == n, (n, desc, red.last_cascade)
            out[desc] = (tm["kappa"], tm["Gamma"], tm["Delta"], st)
        k, g, d, st = out[True]
        assert (k, g, d) == (0, 0, 1) and st["value_changed"] == 1 \
            and st["alg_dep"] == 1, (n, out[True])
        k, g, d, st = out[False]
        assert (k, g, d) == (0, 1, 0) and st["value_changed"] == n - 1, (n, out[False])
        red, sp, leaf = _star(n, hub_high=False)
        red.remove_columns([sp[0]])
        assert red.last_cascade == 1
    print(f"C17 PASS: stars n = {list(ns)}: hub above leaves -> cascade n for "
          f"either leaf order; leaves decreasing: (kappa, Gamma, Delta) = "
          f"(0, 0, 1) and only 1 of the n - 1 re-reduced spokes changes its "
          f"vector; leaves increasing: (0, 1, 0) and all n - 1 change; leaves "
          f"above hub -> cascade 1")


# ------------------------------- C18-C24 (--r4)
# Rebuild order, explicit V, SiRUP, and the path construction.
# Histories of two kinds: _interleaved_events (fresh ids) and
# _toggle_histories (a deleted column can return with the same id and rows,
# as a toggled simplex does under default ids).
from models.mmhm_r.engine_v import Z2ExplicitVReducer


def _toggle_histories(trials, seed):
    rng = random.Random(seed)
    for _ in range(trials):
        nrows = rng.randint(4, 20)
        pool = rng.randint(6, 40)
        cols = {c: tuple(rng.sample(range(nrows), rng.randint(1, min(5, nrows))))
                for c in range(pool)}
        live, ops = set(), []
        for _ in range(rng.randint(20, 120)):
            if live and rng.random() < 0.4:
                D = rng.sample(sorted(live), rng.randint(1, min(len(live), 5)))
                ops.append(("del", D))
                live -= set(D)
            else:
                free = [c for c in cols if c not in live]
                if free:
                    c = rng.choice(free)
                    ops.append(("add", c, cols[c]))
                    live.add(c)
        yield ops


def _fresh_histories(trials, seed):
    """Same shape with fresh ids only (as _interleaved_events)."""
    rng = random.Random(seed)
    for _ in range(trials):
        nrows = rng.randint(6, 36)
        cid, live, ops = 0, [], []
        for _ in range(rng.randint(10, 100)):
            if live and rng.random() < 0.33:
                D = rng.sample(live, rng.randint(1, min(len(live), 6)))
                ops.append(("del", D))
                live = [j for j in live if j not in set(D)]
            else:
                ops.append(("add", cid, tuple(rng.sample(range(nrows),
                                                         rng.randint(1, min(6, nrows))))))
                live.append(cid)
                cid += 1
        yield ops


def _low(red, c):
    s = red.red[c]
    return max(s) if s else -1


def unfold_V(red):
    """Support of V_j for every live column of a trace state, from the
    recursion V_j = e_j XOR (V_p for p in U_j)."""
    memo = {}
    for root in red.orig:
        stack = [(root, False)]
        while stack:
            j, done = stack.pop()
            if j in memo:
                continue
            if done:
                v = {j}
                for p in red.uses.get(j, ()):
                    v ^= memo[p]
                memo[j] = v
            else:
                stack.append((j, True))
                for p in red.uses.get(j, ()):
                    if p not in memo:
                        stack.append((p, False))
    return memo


def pivot_ordered(red, V):
    """j in V_j, and every other c in V_j is nonzero with a higher pivot."""
    for j, v in V.items():
        lj = _low(red, j)
        if j not in v:
            return False
        for c in v:
            if c != j and (not red.red[c] or _low(red, c) <= lj):
                return False
    return True


class TracePivotOrder(Z2IncrementalReducer):
    """The trace rule of engine.py with the reset survivors re-reduced in
    decreasing order of their previous pivots (unpivoted last, then id)."""
    __slots__ = ()

    def remove_columns(self, cols):
        cols = [j for j in cols if j in self.orig]
        if not cols:
            self.last_cascade = 0
            return
        dirty = self._dirty_closure(cols)
        removed = set(cols)
        key = {j: (-self.pivot_of_col.get(j, -1), j) for j in dirty - removed}
        for j in dirty:
            self._unlink(j)
        for j in removed:
            del self.orig[j]
            self.used_by.pop(j, None)
        for j in sorted(key, key=key.__getitem__):
            self._reduce_and_install(j)
        self.last_cascade = len(dirty)


def _replay(red, ops):
    for op in ops:
        if op[0] == "add":
            red.add_column(op[1], op[2])
        else:
            red.remove_columns(op[1])
    return red


def _path(n, v0_low=True):
    """Path v0 - v1 - ... - vn with edges e_i = {v_(i-1), v_i} (column i),
    inserted in the order e_1, ..., e_n. Row order v1 > ... > vn > v0
    (v0_low) or v0 > v1 > ... > vn. Returns (reducer, row id of each vertex)."""
    if v0_low:
        row = {0: 0, **{i: n + 1 - i for i in range(1, n + 1)}}
    else:
        row = {i: n - i for i in range(n + 1)}
    red = Z2IncrementalReducer()
    for i in range(1, n + 1):
        red.add_column(i, [row[i - 1], row[i]])
    return red, row


def check18(ns=(10, 100, 1000)):
    """Path construction (Proposition 'propagation'): R_{e_1} = {v0, v1},
    R_{e_i} = {v0, v_i} with U_{e_i} = {e_(i-1)}; deleting e_1 with its end
    vertex v0 (W = {v0}) re-reduces all n columns, every survivor depends
    on e_1 algebraically and stores the removed row v0, so every survivor
    must change in any reduced representation; (kappa, Gamma, Delta) =
    (0, 1, 0), and (1, 0, 0) with W empty. With v0 on top the cascade is 1.
    The explicit-V rule and SiRUP also touch all n - 1 survivors."""
    for n in ns:
        red, row = _path(n)
        assert red.red[1] == {row[0], row[1]} and not red.uses[1]
        for i in range(2, n + 1):
            assert red.red[i] == {row[0], row[i]} and red.uses[i] == {i - 1}
        D, W = [1], {row[0]}
        assert _statewise_W(red, D) == W
        tm = _decomp_terms(red, D, W)
        assert (tm["kappa"], tm["Gamma"], tm["Delta"]) == (0, 1, 0), tm
        tm0 = _decomp_terms(red, D, set())
        assert (tm0["kappa"], tm0["Gamma"], tm0["Delta"]) == (1, 0, 0), tm0
        st = value_change_stats(red, D)
        assert red.last_cascade == n
        assert st["reset"] == st["alg_dep"] == st["dead_row"] == \
            st["value_changed"] == n - 1, st
        red.check_invariants()
        red2, _ = _path(n, v0_low=False)
        red2.remove_columns([1])
        assert red2.last_cascade == 1
        for mode in ("reset", "sirup"):
            ev = Z2ExplicitVReducer(mode)
            for i in range(1, n + 1):
                ev.add_column(i, [row[i - 1], row[i]])
            x0 = ev.n_xors
            ev.remove_columns([1])
            assert ev.last_touched == n - 1, (mode, ev.last_touched)
            if mode == "sirup":
                assert ev.n_xors - x0 == n - 1
            ev.check_invariants()
    print(f"C18 PASS: paths n = {list(ns)}: v1 > ... > vn > v0 -> cascade n, "
          f"all n - 1 survivors algebraically dependent, storing the removed "
          f"row and changing value; (kappa, Gamma, Delta) = (0, 1, 0) with "
          f"W = {{v0}}, (1, 0, 0) with W empty; v0 on top -> cascade 1; "
          f"explicit-V reset and SiRUP touch n - 1 survivors")


def check19(trials=1500, seed=19):
    """Every reachable trace state is pivot-ordered: in the unfolded V,
    j in V_j and every other c in V_j is nonzero with a higher pivot (in
    both rebuild orders), so V is unit triangular in pivot order."""
    n_states = 0
    for gen in (_fresh_histories(trials, seed), _toggle_histories(trials, seed + 1)):
        for ops in gen:
            for cls in (Z2IncrementalReducer, TracePivotOrder):
                red = cls()
                for op in ops:
                    _replay(red, [op])
                    assert pivot_ordered(red, unfold_V(red)), f"{cls.__name__}"
                    n_states += 1
    print(f"C19 PASS: {n_states} trace states (fresh and reused ids, id and "
          f"pivot rebuild order): V is unit triangular in pivot order")


def _reset_events(ops, make):
    """Replay ops on make(); at each deletion yield (red, D, old pivots of the
    reset survivors, old vectors, algebraic dependence masks), then delete."""
    red = make()
    for op in ops:
        if op[0] == "add":
            red.add_column(op[1], op[2])
            continue
        D = op[1]
        if isinstance(red, Z2ExplicitVReducer):
            S = sorted(red._affected(D))
            dep = {j: bool(red.vec[j] & set(D)) for j in S}
        else:
            S = sorted(used_by_closure(red, D) - set(D))
            dep = {j: bool(m) for j, m in dep_masks(red, list(D), S).items()}
        old = {j: _low(red, j) for j in S}
        vals = {j: frozenset(red.red[j]) for j in S}
        red.remove_columns(D)
        yield red, D, S, old, vals, dep


def check20_21(trials=2500, seed=20):
    """Rebuild order. Pivot order (decreasing previous pivot): no re-reduced
    pivot moves down (Lemma 'monotone pivots'), and a survivor whose V
    avoids D comes back with the same vector (Proposition: changed value
    implies algebraic dependence), for the trace rule and for the
    explicit-V rule. Id order (the engine's): both fail; regression: the
    3-column history below."""
    cnt = {}
    fam = {}        # the same counts split by id family (fresh, reused)
    makers = {"trace-id": Z2IncrementalReducer, "trace-pivot": TracePivotOrder,
              "ev-pivot": lambda: Z2ExplicitVReducer("reset", "pivot")}
    for name, make in makers.items():
        c = cnt[name] = dict(surv=0, down=0, indep=0, indep_changed=0)
        for fname, gen in (("fresh", _fresh_histories(trials, seed)),
                           ("reused", _toggle_histories(trials, seed + 1))):
            f = fam[name, fname] = dict(surv=0, down=0, indep=0,
                                        indep_changed=0)
            for ops in gen:
                for red, D, S, old, vals, dep in _reset_events(ops, make):
                    for j in S:
                        down = _low(red, j) < old[j]
                        for x in (c, f):
                            x["surv"] += 1
                            x["down"] += down
                        if not dep[j]:
                            changed = frozenset(red.red[j]) != vals[j]
                            for x in (c, f):
                                x["indep"] += 1
                                x["indep_changed"] += changed
    for name in ("trace-pivot", "ev-pivot"):
        assert cnt[name]["down"] == 0 and cnt[name]["indep_changed"] == 0, cnt[name]
    assert cnt["trace-id"]["down"] > 0 and cnt["trace-id"]["indep_changed"] > 0
    # regression: A = {1} (id 2), X = {0,1} (id 1), Y = {0,1} (id 0) in this
    # order; V_Y = e_Y + e_X avoids A. Deleting A: in id order Y is rebuilt
    # first and changes from 0 to {0,1}; in pivot order X goes first and Y
    # stays 0.
    ops = [("add", 2, (1,)), ("add", 1, (0, 1)), ("add", 0, (0, 1)), ("del", [2])]
    for make, changes in ((Z2IncrementalReducer, True), (TracePivotOrder, False)):
        red = _replay(make(), ops[:3])
        assert unfold_V(red)[0] == {0, 1} and not red.red[0]
        _replay(red, ops[3:])
        assert bool(red.red[0]) == changes
    t, p = cnt["trace-id"], cnt["trace-pivot"]
    tf, tr = fam["trace-id", "fresh"], fam["trace-id", "reused"]
    print(f"C20 PASS: pivot rebuild order: 0 of {p['surv']} (trace) and 0 of "
          f"{cnt['ev-pivot']['surv']} (algebraic rule, explicit V) re-reduced "
          f"pivots moved "
          f"down; id order (trace): {t['down']} of {t['surv']} moved down "
          f"(fresh ids {tf['down']} of {tf['surv']}, reused ids "
          f"{tr['down']} of {tr['surv']})")
    print(f"C21 PASS: trace rule, pivot rebuild order: none of the "
          f"{p['indep']} re-reduced survivors independent of D changed value; "
          f"id order: {t['indep_changed']} of {t['indep']} changed (fresh ids "
          f"{tf['indep_changed']} of {tf['indep']}, reused ids "
          f"{tr['indep_changed']} of {tr['indep']}); the 3-column regression "
          f"holds in both orders")
    return cnt


def _ev_state_ok(ev):
    """R = MV, pivots, reverse index (check_invariants), rank against an
    independent rank computation, and V invertible."""
    ev.check_invariants()
    ids = sorted(ev.orig)
    pos = {c: k for k, c in enumerate(ids)}
    return (ev.rank == gf2_rank(ev.orig[j] for j in ids)
            and gf2_rank([pos[c] for c in ev.vec[j]] for j in ids) == len(ids))


# 14-operation history on which the explicit-V reset rule in id order ends
# with a wrong rank (found by search, shrunk; ids and rows relabelled in
# order).
EV_ID_COUNTEREXAMPLE = [
    ("add", 9, (0, 2, 7)), ("add", 7, (2,)), ("add", 1, (4, 5)),
    ("add", 3, (2, 5)), ("add", 2, (0,)), ("add", 4, (0, 3, 4)),
    ("add", 5, (0,)), ("add", 0, (6,)), ("add", 6, (1, 3, 4, 5)),
    ("add", 8, (1, 3, 5, 6, 7)), ("del", [0, 2]), ("add", 0, (0, 2, 3, 6)),
    ("del", [1, 5]), ("del", [7])]


def check22(trials=2500, seed=22):
    """Explicit-V rules. Resetting only B(D) is sound in pivot order: after
    every operation R = MV, V is invertible and pivot-ordered, and the rank
    is exact. In id order it is not: the regression history ends with a
    wrong rank. The closure rule B*(D) is sound in either order."""
    n_ops = 0
    fail_id = 0
    for gen in (_fresh_histories(trials, seed), _toggle_histories(trials, seed + 1)):
        for ops in gen:
            reds = [Z2ExplicitVReducer("reset", "pivot"),
                    Z2ExplicitVReducer("vclosure", "pivot"),
                    Z2ExplicitVReducer("vclosure", "id")]
            for op in ops:
                for ev in reds:
                    _replay(ev, [op])
                    assert _ev_state_ok(ev), (ev.mode, ev.order)
                assert pivot_ordered(reds[0], reds[0].vec)
                n_ops += 1
            bad = Z2ExplicitVReducer("reset", "id")
            for op in ops:
                _replay(bad, [op])
                if bad.rank != gf2_rank(bad.orig[j] for j in bad.orig):
                    fail_id += 1
                    break
    ev = Z2ExplicitVReducer("reset", "id")
    for op in EV_ID_COUNTEREXAMPLE[:-1]:
        _replay(ev, [op])
        assert _ev_state_ok(ev)
    _replay(ev, EV_ID_COUNTEREXAMPLE[-1:])
    true_rank = gf2_rank(ev.orig[j] for j in ev.orig)
    assert ev.rank != true_rank, "regression history no longer fails"
    good = _replay(Z2ExplicitVReducer("reset", "pivot"), EV_ID_COUNTEREXAMPLE)
    assert _ev_state_ok(good)
    print(f"C22 PASS: {n_ops} operations: B(D) reset in pivot order and the "
          f"closure rule in both orders keep R = MV, V invertible and the rank "
          f"exact (B(D) pivot order also pivot-ordered); B(D) reset in id order "
          f"gave a wrong rank in {fail_id} histories; regression history: rank "
          f"{ev.rank} reported, {true_rank} true (pivot order: exact)")


def check23(trials=2500, seed=23):
    """SiRUP (Giunti and Lazovskis, Algorithm 2) in this state, columns in
    insertion order: after every operation R = MV, V is unit upper
    triangular in insertion order (hence invertible), and the rank is
    exact. Records how its touched set compares with B(D) of the state
    before the deletion (SiRUP recomputes A after each removed column)."""
    n_ops = n_del = n_more = 0
    for gen in (_fresh_histories(trials, seed), _toggle_histories(trials, seed + 1)):
        for ops in gen:
            ev = Z2ExplicitVReducer("sirup")
            for op in ops:
                if op[0] == "del":
                    B0 = set()
                    for d in op[1]:
                        B0 |= ev.vrow.get(d, set())
                    B0 -= set(op[1])
                if op[0] == "del":
                    V0 = {j: set(v) for j, v in ev.vec.items()}
                _replay(ev, [op])
                if op[0] == "del":
                    n_del += 1
                    # touched survivors: exactly those whose V changed, and
                    # they lie in B(D) of the state before the deletion
                    changed = {j for j, v in ev.vec.items() if v != V0[j]}
                    assert len(changed) <= ev.last_touched
                    assert changed <= B0, "SiRUP touched a column outside B(D)"
                    n_more += ev.last_touched > len(B0)
                assert _ev_state_ok(ev)
                t = ev.ins_time
                for j, v in ev.vec.items():
                    assert all(t[c] <= t[j] for c in v), "V not upper triangular"
                n_ops += 1
    print(f"C23 PASS: SiRUP on {n_ops} operations ({n_del} deletions): R = MV, "
          f"V unit upper triangular in insertion order, rank exact; every "
          f"column whose V changed lies in B(D); touched survivors exceed "
          f"|B(D)| at {n_more} deletions")


def _support_closure(V, D):
    """Survivors from which D is reachable along j -> c, c in V_j."""
    rev = {}
    for j, v in V.items():
        for c in v:
            if c != j:
                rev.setdefault(c, set()).add(j)
    out, stack = set(), list(D)
    while stack:
        c = stack.pop()
        for j in rev.get(c, ()):
            if j not in out:
                out.add(j)
                stack.append(j)
    return out - set(D)


def check24(trials=1500):
    """Support closure. (1) In every trace state (id and pivot rebuild
    order, reused and fresh ids) the survivors that reach D along the
    support of the unfolded V are exactly the reset survivors C(D) minus D.
    (2) Consequently the explicit-V closure rule in pivot order and the
    trace rule in pivot order give the same stored columns and the same
    reset set after every deletion."""
    ev = 0
    for gen, seed in ((_toggle_histories, 31), (_fresh_histories, 32)):
        for make in (Z2IncrementalReducer, TracePivotOrder):
            for ops in gen(trials, seed):
                red = make()
                for op in ops:
                    if op[0] == "add":
                        red.add_column(op[1], op[2])
                    else:
                        D = [j for j in op[1] if j in red.orig]
                        if D:
                            a = used_by_closure(red, D) - set(D)
                            b = _support_closure(unfold_V(red), D)
                            assert a == b, "support closure != trace closure"
                            ev += 1
                        red.remove_columns(op[1])
    n = 0
    for gen, seed in ((_toggle_histories, 33), (_fresh_histories, 34)):
        for ops in gen(trials, seed):
            a, b = TracePivotOrder(), Z2ExplicitVReducer("vclosure", "pivot")
            for op in ops:
                if op[0] == "add":
                    a.add_column(op[1], op[2])
                    b.add_column(op[1], op[2])
                else:
                    a.remove_columns(op[1])
                    b.remove_columns(op[1])
                    assert a.last_cascade == b.last_cascade and a.red == b.red, \
                        "closure rule and pivot-order trace rule differ"
                    n += 1
    print(f"C24 PASS: support closure of the unfolded V == C(D) minus D at all "
          f"{ev} deletion events (id and pivot order, reused and fresh ids); "
          f"explicit-V closure rule == trace rule (pivot order) after all {n} "
          f"deletions")


# ------------------------------- C25-C29 (--r5)
# The three-edge star with reused ids (the paper's id-order example). Vertex labels: h=0, a=1, b=2, c=3, so a
# new edge (u, v) looks up its larger-labelled vertex first. The scaffold
# edges bc and ab fix the vertex ids c=0, b=1, a=2; h receives id 3 with its
# first edge, so the rows are ordered h > a > b > c. The edges then enter as
# Y=hc, X=hb, A=ha (ids 2, 3, 4), leave, and return as A, X, Y.
STAR3_H, STAR3_A, STAR3_B, STAR3_C = 0, 1, 2, 3
STAR3_HISTORY = [
    ([(2, 3)], []), ([(1, 2)], []), ([], [(2, 3), (1, 2)]),        # scaffold
    ([(0, 3)], []), ([(0, 2)], []), ([(0, 1)], []),                 # Y, X, A
    ([], [(0, 3), (0, 2), (0, 1)]),                                 # all leave
    ([(0, 1)], []), ([(0, 2)], []), ([(0, 3)], []),                 # A, X, Y
]


def _star3_engine(order):
    from models.mmhm_r.engine import IncrementalBetti
    eng = IncrementalBetti(1, pinned_dims=(0,))
    if order == "pivot":
        eng.reducers[1] = TracePivotOrder()
    elif order == "algebraic":
        eng.reducers[1] = Z2ExplicitVReducer("reset", "pivot")
    eng.init_from([], {0: [(STAR3_H,), (STAR3_A,), (STAR3_B,), (STAR3_C,)]})
    for add, rem in STAR3_HISTORY:
        eng.update(add, rem)
    return eng


def check25():
    """Three-edge star (Example 'id order'): with reused ids the trace rule
    in id order changes a survivor without algebraic dependence on the
    deleted edge; decreasing previous pivot keeps it. Run on the engine."""
    out = {}
    for order in ("id", "pivot"):
        eng = _star3_engine(order)
        gid = lambda k, s: eng._id_of[k][s]
        h, a, b, c = (gid(0, (v,)) for v in (STAR3_H, STAR3_A, STAR3_B, STAR3_C))
        A, X, Y = (gid(1, e) for e in ((0, 1), (0, 2), (0, 3)))
        assert h > a > b > c and Y < X < A, "ids not as intended"
        red = eng.reducers[1]
        assert red.red[A] == {h, a} and red.red[X] == {a, b} and red.red[Y] == {b, c}
        assert red.uses[Y] == {A, X}
        V = unfold_V(red)
        assert V[Y] == {X, Y} and V[X] == {X, A}, "V_Y should avoid A"
        before = {j: set(red.red[j]) for j in red.red}
        eng.update([], [(0, 1)])                       # delete A
        assert eng.betti() == [2, 0] and red.rank == 2
        red.check_invariants()
        out[order] = (before[Y], set(red.red[Y]), set(red.red[X]))
        assert pivot_ordered(red, unfold_V(red))
    assert out["id"][1] != out["id"][0], "id order should change R_Y"
    assert out["pivot"][1] == out["pivot"][0], "pivot order should keep R_Y"
    # explicit V, algebraic rule (decreasing previous pivot): rebuilds X only
    eng = _star3_engine("algebraic")
    red = eng.reducers[1]
    Y = eng._id_of[1][(0, 3)]
    rY = set(red.red[Y])
    eng.update([], [(0, 1)])
    assert red.last_touched == 1 and red.red[Y] == rY and eng.betti() == [2, 0]
    print(f"C25 PASS: three-edge star with reused ids (engine, vertices pinned): "
          f"V_Y = {{X, Y}} avoids A; deleting A, id order rebuilds Y first and "
          f"R_Y changes from {sorted(out['id'][0])} to {sorted(out['id'][1])}; "
          f"decreasing previous pivot keeps R_Y = {sorted(out['pivot'][1])}; "
          f"both states valid and pivot-ordered, rank 2")


def check26(trials=2500, seed=23):
    """SiRUP states against the standard algorithm on the current columns
    (insertion order): pivots always agree; R and V can differ. Triangle
    regression: boundary of a triangle, delete one edge."""
    def sba(ev):
        f = Z2ExplicitVReducer("sirup")
        for j in sorted(ev.orig, key=lambda c: ev.ins_time[c]):
            f.add_column(j, ev.orig[j])
        return f
    n_del = n_diff = 0
    for gen in (_fresh_histories(trials, seed), _toggle_histories(trials, seed + 1)):
        for ops in gen:
            ev = Z2ExplicitVReducer("sirup")
            for op in ops:
                _replay(ev, [op])
                if op[0] != "del":
                    continue
                n_del += 1
                f = sba(ev)
                assert ev.pivot_of_col == f.pivot_of_col, "pivot pairs differ"
                n_diff += any(ev.red[j] != f.red[j] or ev.vec[j] != f.vec[j]
                              for j in ev.orig)
    # triangle: rows v0 < v1 < v2, edges e01, e02, e12 inserted in order
    tri = [(0, (0, 1)), (1, (0, 2)), (2, (1, 2))]
    ev = Z2ExplicitVReducer("sirup")
    for j, rows in tri:
        ev.add_column(j, rows)
    assert ev.red[2] == set() and ev.vec[2] == {0, 1, 2}
    ev.remove_columns([1])
    f = sba(ev)
    assert ev.red[2] == {0, 2} and ev.vec[2] == {0, 2}
    assert f.red[2] == {1, 2} and f.vec[2] == {2}
    assert ev.pivot_of_col == f.pivot_of_col
    print(f"C26 PASS: SiRUP vs the standard algorithm on the current columns: "
          f"pivots agree after all {n_del} deletions; R or V differ after "
          f"{n_diff}; triangle: SiRUP R = {{v0, v2}}, standard {{v1, v2}}")


def check27():
    """The id-order history of the algebraic rule, deletion by deletion:
    whether the rank is exact, whether V[K, K] is invertible, and whether
    the state after the deletion is pivot-ordered."""
    ev = Z2ExplicitVReducer("reset", "id")
    rows = []
    for op in EV_ID_COUNTEREXAMPLE:
        if op[0] == "del":
            D = set(op[1])
            B = set()
            for d in D:
                B |= ev.vrow.get(d, set())
            B -= D
            K = sorted(set(ev.orig) - D - B)
            po_before = pivot_ordered(ev, ev.vec)
            pos = {c: i for i, c in enumerate(K)}
            vkk = gf2_rank([pos[c] for c in ev.vec[q] if c in pos] for q in K) == len(K)
        _replay(ev, [op])
        if op[0] == "del":
            exact = ev.rank == gf2_rank(ev.orig[j] for j in ev.orig)
            rows.append((sorted(D), po_before, vkk, exact, pivot_ordered(ev, ev.vec)))
    # expected: every deletion from a pivot-ordered state is exact (Lemma
    # 'invertibility'); the second deletion is exact but leaves a state that
    # is not pivot-ordered; the last starts there, has V[K, K] singular and
    # reports a wrong rank
    for D, pob, vkk, exact, poa in rows:
        if pob:
            assert vkk and exact, "deletion from a pivot-ordered state failed"
    assert rows[0][1] and rows[0][3] and rows[0][4]
    assert rows[1][1] and rows[1][3] and not rows[1][4]
    assert not rows[2][1] and not rows[2][2] and not rows[2][3]
    txt = "; ".join(f"delete {D}: before pivot-ordered {int(b)}, V[K,K] invertible "
                    f"{int(v)}, rank exact {int(e)}, after pivot-ordered {int(a)}"
                    for D, b, v, e, a in rows)
    print(f"C27 PASS: algebraic rule in id order, history of C22: {txt}")


def _sba(cols, order):
    """Standard algorithm, columns in the given order: (R, V) as dicts."""
    R, V, owner = {}, {}, {}
    for j in order:
        s, v = set(cols[j]), {j}
        while s:
            i = max(s)
            p = owner.get(i)
            if p is None:
                owner[i] = j
                break
            s ^= R[p]
            v ^= V[p]
        R[j], V[j] = s, v
    return R, V


def _decreasing_pivot_order(red):
    piv = {j: (max(red.red[j]) if red.red[j] else -1) for j in red.orig}
    return sorted(red.orig, key=lambda j: (-piv[j], j))


def check28(trials=600, seed=28):
    """Pivot-ordered states are outputs of the standard algorithm with the
    columns listed by decreasing pivot, zero columns last (Cordes et al.,
    Lemma 4, in this column order): trace states in both rebuild orders,
    algebraic-rule states in pivot order. Algebraic rule in id order: a
    state matches exactly when it is pivot-ordered."""
    n_states = n_bad_id = 0
    for gen in (_fresh_histories(trials, seed), _toggle_histories(trials, seed + 1)):
        for ops in gen:
            reds = [Z2IncrementalReducer(), TracePivotOrder(),
                    Z2ExplicitVReducer("reset", "pivot")]
            bad = Z2ExplicitVReducer("reset", "id")
            for op in ops:
                for red in reds:
                    _replay(red, [op])
                    V = red.vec if isinstance(red, Z2ExplicitVReducer) else unfold_V(red)
                    R2, V2 = _sba(red.orig, _decreasing_pivot_order(red))
                    assert all(R2[j] == red.red[j] and V2[j] == V[j] for j in red.orig), \
                        "pivot-ordered state differs from the standard algorithm"
                    n_states += 1
                _replay(bad, [op])
                R2, V2 = _sba(bad.orig, _decreasing_pivot_order(bad))
                same = all(R2[j] == bad.red[j] and V2[j] == bad.vec[j] for j in bad.orig)
                po = pivot_ordered(bad, bad.vec)
                assert same == po, "match without pivot order, or the converse"
                n_bad_id += not po
    print(f"C28 PASS: {n_states} pivot-ordered states (trace rule in id and "
          f"pivot order, algebraic rule in pivot order) equal the standard "
          f"algorithm's output with columns by decreasing pivot; algebraic "
          f"rule in id order: {n_bad_id} states not pivot-ordered, each "
          f"different from it, all others equal")


def check29(trials=600, seed=29):
    """Proposition fresh: with fresh ids, the trace rule, the algebraic rule
    and the closure rule, all rebuilding in increasing id order, leave R and
    V equal to the standard algorithm's output in id order after every
    operation."""
    n_states = 0
    for ops in _fresh_histories(trials, seed):
        reds = [Z2IncrementalReducer(), Z2ExplicitVReducer("reset", "id"),
                Z2ExplicitVReducer("vclosure", "id")]
        for op in ops:
            for red in reds:
                _replay(red, [op])
                V = red.vec if isinstance(red, Z2ExplicitVReducer) else unfold_V(red)
                R2, V2 = _sba(red.orig, sorted(red.orig))
                assert all(R2[j] == red.red[j] and V2[j] == V[j] for j in red.orig), \
                    "fresh-id state differs from the standard algorithm in id order"
                n_states += 1
    print(f"C29 PASS: {n_states} states with fresh ids (trace rule, algebraic "
          f"rule and closure rule, all in id order) equal the standard "
          f"algorithm's output in id order")


if __name__ == "__main__":
    large = "--large" in sys.argv
    if "--r5" in sys.argv:
        check25()
        check26()
        check27()
        check28()
        check29()
        print("ROUND-5 CHECKS DONE")
        sys.exit(0)
    if "--r4" in sys.argv:
        check18()
        check19()
        check20_21()
        check22()
        check23()
        check24()
        print("ROUND-4 CHECKS DONE")
        sys.exit(0)
    if "--r3" in sys.argv:
        check14()
        check15()
        check16()
        check17()
        print("ROUND-3 CHECKS DONE")
        sys.exit(0)
    if "--c6" in sys.argv:
        check6(large=large)
    elif "--new" in sys.argv:
        check7()
        check8()
        check9()
        check10()
        check11()
        check12()
        check13()
    else:
        check1()
        check2()
        check3()
        check4()
        check5()
        check6(large=large)
        check7()
        check8()
        check9()
        check10()
        check11()
        check12()
        check13()
    print("ALL THEORY CHECKS DONE")
