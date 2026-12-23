# experiments/e4_application.py
"""E4: application-driven workload from a time-dependent scalar field.

Field: the speed (velocity magnitude) of the double-gyre flow
(Shadden et al., the standard time-dependent test flow in the LCS
literature), stream function
    psi(x, y, t) = A sin(pi f(x, t)) sin(pi y),
    f(x, t) = a(t) x^2 + b(t) x,
    a(t) = eps sin(omega t), b(t) = 1 - 2 eps sin(omega t),
velocity u = -d psi/d y, v = d psi/d x, speed = |(u, v)|,
with A = 0.1, eps = 0.25, omega = 2 pi / 10 on [0, 2] x [0, 1].

Complex: fix a triangulated grid (nx x ny squares, each split in two).
At each time step the complex is the FULL SUBCOMPLEX of the triangulation
on the sublevel vertex set  S_t = { v : speed(v, t) <= c }: every
simplex all of whose vertices lie in S_t. These are the slow regions of
the flow (neighborhoods of the instantaneous stagnation points and of
the gyre centers); as the gyres oscillate the regions move, merge and
split, so simplices enter and leave and the Betti numbers genuinely
change. Threshold protocol: c is a fixed fraction of pi*A (the velocity
scale) chosen before the run; three regimes are reported:
  thin   c = 0.35 pi A: eight stable components, pure maintenance;
  split  c = 0.70 pi A: components merge and split (beta_0 varies);
  loop   c = 1.10 pi A: a 1-cycle opens and closes (beta_1 varies).
Nothing is scripted: the edit stream is whatever the field does.

Per step, three methods on identical complexes:
  Inc      the incremental engine, fed the per-step simplex diff
           (timed: engine.update + betti, matching the adapter's
           convention; diff extraction is untimed there too);
  GUDHI    fresh SimplexTree + persistence + betti_numbers per step;
  Scratch  from-scratch bitmask Z2 reduction of the current boundary
           matrices (build + rank, pure Python).
Verification: Scratch's Betti numbers are computed independently of the
engine at EVERY step and asserted equal; GUDHI's likewise.

Outputs results/REDO_bench/e4_app_{thin,split,loop}.csv and a serialized
edit stream results/REDO_bench/e4_stream_{thin,split,loop}.json.gz for
replay by the zigzag comparison (experiments/e5_zigzag_online.py).

Run:  python -m experiments.e4_application [--nx 96] [--steps 200]
"""
from __future__ import annotations
import argparse
import csv
import gzip
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mmhm_r.engine import IncrementalBetti
from experiments.theory_checks import gf2_rank

RES = Path(__file__).resolve().parents[1] / "results" / "REDO_bench"

A, EPS, OMEGA = 0.1, 0.25, 2.0 * math.pi / 10.0


def speed(x, y, t):
    a = EPS * math.sin(OMEGA * t)
    b = 1.0 - 2.0 * EPS * math.sin(OMEGA * t)
    f = a * x * x + b * x
    fx = 2.0 * a * x + b
    u = -math.pi * A * math.sin(math.pi * f) * math.cos(math.pi * y)
    v = math.pi * A * math.cos(math.pi * f) * fx * math.sin(math.pi * y)
    return math.hypot(u, v)


def build_triangulation(nx, ny):
    """Vertices on a (nx+1) x (ny+1) grid over [0,2] x [0,1]; each square
    split along one diagonal. Returns (coords, simplices) where simplices
    is the list of ALL simplices (vertices, edges, triangles) of the fixed
    triangulation, each a sorted tuple of vertex ids."""
    def vid(ix, iy):
        return iy * (nx + 1) + ix

    coords = {}
    for iy in range(ny + 1):
        for ix in range(nx + 1):
            coords[vid(ix, iy)] = (2.0 * ix / nx, 1.0 * iy / ny)
    tris = []
    for iy in range(ny):
        for ix in range(nx):
            v00, v10 = vid(ix, iy), vid(ix + 1, iy)
            v01, v11 = vid(ix, iy + 1), vid(ix + 1, iy + 1)
            tris.append(tuple(sorted((v00, v10, v11))))
            tris.append(tuple(sorted((v00, v01, v11))))
    simplices = set()
    for t in tris:
        simplices.add(t)
        simplices.add((t[0], t[1]))
        simplices.add((t[0], t[2]))
        simplices.add((t[1], t[2]))
        simplices.add((t[0],))
        simplices.add((t[1],))
        simplices.add((t[2],))
    return coords, sorted(simplices, key=lambda s: (len(s), s))


def scratch_betti(present):
    """Independent from-scratch Betti via bitmask reduction of the current
    boundary matrices. present: set of simplex tuples."""
    verts = [s for s in present if len(s) == 1]
    edges = [s for s in present if len(s) == 2]
    tris = [s for s in present if len(s) == 3]
    vix = {s[0]: i for i, s in enumerate(sorted(verts))}
    eix = {s: i for i, s in enumerate(sorted(edges))}
    r1 = gf2_rank([[vix[e[0]], vix[e[1]]] for e in edges])
    r2 = gf2_rank([[eix[(t[0], t[1])], eix[(t[0], t[2])],
                    eix[(t[1], t[2])]] for t in tris])
    b0 = len(verts) - r1
    b1 = len(edges) - r1 - r2
    b2 = len(tris) - r2
    return b0, b1, b2


def run(c_frac, tag, nx=96, ny=None, steps=200, dt=0.05, with_gudhi=True):
    ny = ny or nx // 2
    coords, all_simps = build_triangulation(nx, ny)
    by_vertex = {}
    for s in all_simps:
        for v in s:
            by_vertex.setdefault(v, []).append(s)
    c = c_frac * math.pi * A

    def sublevel(t):
        return {v for v, (x, y) in coords.items()
                if speed(x, y, t) <= c}

    try:
        import gudhi
    except ImportError:
        gudhi = None
        with_gudhi = False

    S = sublevel(0.0)
    present = {s for s in all_simps if all(v in S for v in s)}
    eng = IncrementalBetti(2, ())
    eng.init_from(sorted(present))
    stream = {"initial": sorted(present), "steps": []}
    rows = []
    mism = 0
    for i in range(1, steps + 1):
        t = i * dt
        S_new = sublevel(t)
        changed = {v for v in coords if (v in S) != (v in S_new)}
        cand = set()
        for v in changed:
            cand.update(by_vertex[v])
        added, removed = [], []
        for s in cand:
            now = all(v in S_new for v in s)
            was = s in present
            if now and not was:
                added.append(s)
            elif was and not now:
                removed.append(s)
        added.sort(key=len)
        removed.sort(key=len)
        present.difference_update(removed)
        present.update(added)
        S = S_new
        stream["steps"].append([added, removed])

        t0 = time.perf_counter()
        eng.update(added, removed)
        betti = eng.betti()
        ms_inc = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        sb = scratch_betti(present)
        ms_scr = (time.perf_counter() - t0) * 1000.0
        if tuple(betti[:3]) != sb:
            mism += 1

        ms_g = ""
        if with_gudhi:
            t0 = time.perf_counter()
            st = gudhi.SimplexTree()
            for s in present:
                st.insert(list(s))
            st.compute_persistence(persistence_dim_max=True)
            gb = st.betti_numbers()
            ms_g = round((time.perf_counter() - t0) * 1000.0, 4)
            gb = tuple(gb) + (0,) * (3 - len(gb))
            if gb[:3] != sb:
                mism += 1
        rows.append([i, round(t, 3), len(present),
                     len(added) + len(removed), eng.last_cascade,
                     round(ms_inc, 4), ms_g, round(ms_scr, 4),
                     betti[0], betti[1], betti[2]])

    out = RES / f"e4_app_{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "t", "n_simplices", "edit_cells", "cascade",
                    "ms_inc", "ms_gudhi", "ms_scratch",
                    "b0", "b1", "b2"])
        w.writerows(rows)
    with gzip.open(RES / f"e4_stream_{tag}.json.gz", "wt") as f:
        json.dump(stream, f)
    n = len(rows)
    ed = sorted(r[3] for r in rows)
    ca = sorted(r[4] for r in rows)
    mi = sum(r[5] for r in rows) / n
    mg = (sum(r[6] for r in rows) / n) if with_gudhi else float("nan")
    msc = sum(r[7] for r in rows) / n
    b0s = sorted(set(r[8] for r in rows))
    b1s = sorted(set(r[9] for r in rows))
    print(f"E4 {tag}: {n} steps, |K| ~ {rows[0][2]}..{rows[-1][2]}, "
          f"edit median {ed[n//2]} p95 {ed[int(0.95*n)]} max {ed[-1]}, "
          f"cascade median {ca[n//2]} p95 {ca[int(0.95*n)]} max {ca[-1]}; "
          f"ms/step Inc {mi:.3f}, GUDHI {mg:.3f}, Scratch {msc:.3f}; "
          f"b0 values {b0s}, b1 values {b1s}; mismatches {mism}")
    assert mism == 0, f"{tag}: {mism} Betti mismatches"
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--nx", type=int, default=96)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--no-gudhi", action="store_true")
    args = ap.parse_args()
    run(0.35, "thin", nx=args.nx, steps=args.steps,
        with_gudhi=not args.no_gudhi)
    run(0.70, "split", nx=args.nx, steps=args.steps,
        with_gudhi=not args.no_gudhi)
    run(1.10, "loop", nx=args.nx, steps=args.steps,
        with_gudhi=not args.no_gudhi)
    print("E4 DONE")
