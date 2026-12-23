# experiments/e3_mechanism.py
"""E3: computational mechanism analysis.

Pass 1 (timed): per-step wall time together with the cheap engine counters
(column additions = XORs, dependency edges traversed) and the structural
state sizes (reduced nonzeros, original nonzeros, dependency edges), on
P3 default and on the first 250 Growth steps.
  -> results/REDO_bench/e3_mechanism_{P3,P2}.csv

Pass 2 (untimed, P3 default, both row orders): per removal event, the
exposure decomposition: interior rows W, exposed columns X, kappa
(three-rank formula), Gamma and Delta.
  -> results/REDO_bench/e3_kappa.csv, e3_kappa_default.csv

With --audit only the per-event accounting runs (untimed, both row orders).
  -> results/REDO_bench/e3_audit_recency.csv, e3_audit_default.csv

Run:  python -m experiments.e3_mechanism [--audit]
"""
from __future__ import annotations
import csv
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.bench_redo import METHODS
from experiments.theory_checks import gf2_rank

RES = Path(__file__).resolve().parents[1] / "results" / "REDO_bench"


def _sequence(pkg_name, cfg_path, method):
    pkg = importlib.import_module(pkg_name)
    upd = importlib.import_module(pkg_name + ".updates")
    cfg = pkg.load_cfg(cfg_path)
    K_gen = pkg.make_initial_complex(cfg)
    ops = upd.make_update_sequence(K_gen, cfg)
    K = pkg.make_initial_complex(cfg)
    algo = METHODS[method]()
    algo.init(K)
    return algo, ops


def pass1(pkg_name, cfg_path, steps, tag):
    algo, ops = _sequence(pkg_name, cfg_path, "mmhm_r")
    eng = algo.engine
    rows = []
    for i, op in enumerate(ops):
        if steps and i >= steps:
            break
        x0 = sum(r.n_xors for r in eng.reducers[1:])
        e0 = sum(r.n_edges for r in eng.reducers[1:])
        c0 = sum(r.n_xor_cells for r in eng.reducers[1:])
        m = algo.update(op)
        x1 = sum(r.n_xors for r in eng.reducers[1:])
        e1 = sum(r.n_edges for r in eng.reducers[1:])
        c1 = sum(r.n_xor_cells for r in eng.reducers[1:])
        nnz_red = nnz_orig = ndeps = 0
        for r in eng.reducers[1:]:
            a, b, c = r.state_size()
            nnz_red += a; nnz_orig += b; ndeps += c
        rows.append([i, round(m.total_ms, 4), eng.last_cascade,
                     x1 - x0, c1 - c0, e1 - e0, nnz_red, nnz_orig, ndeps])
    out = RES / f"e3_mechanism_{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "ms", "cascade", "xors", "xor_cells",
                    "edges_traversed", "nnz_reduced", "nnz_original",
                    "dependency_edges"])
        w.writerows(rows)
    print(f"{tag}: {len(rows)} steps -> {out.name}")
    return rows


def pass2_kappa(steps=263, method="mmhm_r_recency", tag="e3_kappa"):
    """Per-removal-event accounting on P3 (three ports), ALL events, no
    condition filter: the exposure decomposition gives
    exposed = kappa + Gamma + Delta at every event.
    Records per event: conditions R and L, all three terms, P_sW, the
    cascade excess of the event and its column additions. Untimed."""
    from experiments.theory_checks import _decomp_terms, _cond_R
    from models.mmhm_r.engine import Z2IncrementalReducer as _Z

    algo, ops = _sequence("datasets.P3_dual_forest_cavity", None, method)
    eng = algo.engine
    dim_of = {id(r): k for k, r in enumerate(eng.reducers)}
    recs = []
    ctx = {"step": 0}
    orig_remove = _Z.remove_columns

    def traced(self, cols):
        D = [j for j in cols if j in self.orig]
        k = dim_of.get(id(self))
        if not D or k is None or k < 1:
            return orig_remove(self, cols)
        Dset = set(D)
        inside, outside = set(), set()
        for j, s in self.orig.items():
            (inside if j in Dset else outside).update(s)
        W = inside - outside
        tm = _decomp_terms(self, D, W)
        condR = int(_cond_R(self, W))
        condL = int(all(not (self.red[d] & W) for d in tm["X"]))
        x0 = self.n_xors
        orig_remove(self, cols)
        recs.append([ctx["step"], k, len(D), condR, condL, len(tm["X"]),
                     tm["kappa"], tm["Gamma"], tm["Delta"], tm["PsW"],
                     self.last_cascade - len(D), self.n_xors - x0])

    _Z.remove_columns = traced
    try:
        for i, op in enumerate(ops):
            if i >= steps:
                break
            ctx["step"] = i
            algo.update(op)
    finally:
        _Z.remove_columns = orig_remove

    out = RES / f"{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "dim", "n_removed", "condition_R",
                    "condition_L", "exposed", "kappa", "gamma", "delta",
                    "PsW", "cascade_excess", "xors"])
        w.writerows(recs)
    n = len(recs)
    for r in recs:
        assert r[5] == r[6] + r[7] + r[8], f"identity broken at {r}"
    nR = sum(r[3] for r in recs)
    nL = sum(r[4] for r in recs)
    nLnotR = sum(1 for r in recs if r[4] and not r[3])
    kpos = sum(1 for r in recs if r[6] > 0)
    gpos = sum(1 for r in recs if r[7] > 0)
    dpos = sum(1 for r in recs if r[8] > 0)
    expos = sum(1 for r in recs if r[5] > 0 and r[10] == 0)
    print(f"{tag} ({method}): {n} removal events, exposed == kappa + Gamma "
          f"+ Delta at every one; R at {nR}, L at {nL} ({nLnotR} with L "
          f"and not R); kappa>0 at {kpos}, Gamma>0 at {gpos}, Delta>0 at "
          f"{dpos}; {expos} events with exposed pivots but zero cascade "
          f"excess -> {out.name}")


def pass3_audit(steps=263, method="mmhm_r_recency", tag="e3_audit_recency"):
    """Per-event accounting (untimed). At every removal
    event of the three-port run records, besides kappa/Gamma/Delta:
    the port and whether this is its first removal; |W_max| and |W_act|
    (rows the edit actually removes) and whether they coincide; conditions
    R and L; rank M_D and the number of pivoted deleted columns (exposure
    bounds); whether no survivor's uses-closure meets D (equivalently
    C(D) = D); and, among the
    re-reduced survivors C(D) minus D, how many change their reduced vector
    and how many depend algebraically on D."""
    from experiments.theory_checks import (_decomp_terms, _cond_R, dep_masks,
                                           used_by_closure)
    from models.mmhm_r.engine import Z2IncrementalReducer as _Z

    algo, ops = _sequence("datasets.P3_dual_forest_cavity", None, method)
    eng = algo.engine
    dim_of = {id(r): k for k, r in enumerate(eng.reducers)}
    recs = []
    ctx = {"step": 0, "port": -1, "first": 0}
    orig_remove = _Z.remove_columns

    def traced(self, cols):
        D = [j for j in cols if j in self.orig]
        k = dim_of.get(id(self))
        if not D or k is None or k < 1:
            return orig_remove(self, cols)
        Dset = set(D)
        inside, outside = set(), set()
        for j, s in self.orig.items():
            (inside if j in Dset else outside).update(s)
        Wmax = inside - outside
        sim_of = {g: s for s, g in eng._id_of[k - 1].items()}
        Wact = {i for i in Wmax if sim_of[i] not in eng.tracker.present[k - 1]}
        tm = _decomp_terms(self, D, Wact)
        condR = int(_cond_R(self, Wact))
        condL = int(all(not (self.red[d] & Wact) for d in tm["X"]))
        rD = gf2_rank(self.orig[d] for d in D)
        piv_del = sum(1 for d in D if d in self.pivot_of_col)
        casc = used_by_closure(self, D)
        S = sorted(casc - Dset)
        masks = dep_masks(self, D, S)
        before = {j: frozenset(self.red[j]) for j in S}
        x0 = self.n_xors
        orig_remove(self, cols)
        assert self.last_cascade == len(casc)
        chg = sum(1 for j in S if frozenset(self.red[j]) != before[j])
        # changed although V_j[D] = 0 (possible in id order)
        chg_ind = sum(1 for j in S if frozenset(self.red[j]) != before[j]
                      and not masks[j])
        recs.append([ctx["step"], k, ctx["port"], ctx["first"], len(D),
                     len(Wmax), len(Wact), int(Wmax == Wact), condR, condL,
                     len(tm["X"]), tm["kappa"], tm["Gamma"], tm["Delta"],
                     tm["PsW"], tm["rbar"] - tm["Ps"], rD, piv_del,
                     len(S), int(not S), chg, sum(1 for j in S if masks[j]),
                     self.n_xors - x0, chg_ind])

    _Z.remove_columns = traced
    seen = set()
    try:
        for i, op in enumerate(ops):
            if i >= steps:
                break
            ctx["step"] = i
            port = getattr(op, "i", -1)
            ctx["port"] = port
            ctx["first"] = 0
            if type(op).__name__ == "PortToggle":
                P = op.ports[port]
                if P.sealed and port not in seen:   # this toggle opens it
                    ctx["first"] = 1
                    seen.add(port)
            algo.update(op)
    finally:
        _Z.remove_columns = orig_remove

    cols = ["step", "dim", "port", "first_removal", "n_removed", "W_max",
            "W_act", "W_eq", "condition_R", "condition_L", "exposed",
            "kappa", "gamma", "delta", "PsW", "rbar_minus_Ps", "rank_MD",
            "pivoted_deleted", "reset", "hist_free", "value_changed",
            "alg_dep", "xors", "changed_indep"]
    out = RES / f"{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(recs)
    for r in recs:
        d = dict(zip(cols, r))
        assert d["exposed"] == d["kappa"] + d["gamma"] + d["delta"]
        assert d["exposed"] <= d["pivoted_deleted"] <= d["rank_MD"] <= d["n_removed"]
    print(f"{tag}: {len(recs)} events -> {out.name}")
    return cols, recs


if __name__ == "__main__":
    if "--audit" in sys.argv:
        pass3_audit(method="mmhm_r_recency", tag="e3_audit_recency")
        pass3_audit(method="mmhm_r", tag="e3_audit_default")
        sys.exit(0)
    pass1("datasets.P3_dual_forest_cavity", None, 263, "P3")
    pass1("datasets.P2_adaptive_refinement", None, 250, "P2")
    pass2_kappa(method="mmhm_r_recency", tag="e3_kappa")
    pass2_kappa(method="mmhm_r", tag="e3_kappa_default")
    print("E3 DONE")
