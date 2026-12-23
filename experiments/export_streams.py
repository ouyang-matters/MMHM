# experiments/export_streams.py
"""Serialize per-step TOP-CELL edit streams so other machines and other
libraries can replay exactly the same workloads (used by
experiments/e5_zigzag_dionysus.py for the dynamic zigzag baseline).

Format (gzipped JSON):
  {"top_dim": d, "pinned": {k: [simplices]}, "initial": [cells],
   "steps": [[added_cells, removed_cells], ...]}
Cells are sorted vertex tuples; for the application workload (E4) the
cells enumerate every simplex of the full subcomplex, for the mesh
workloads they are the top-dimensional cells.

Run:  python -m experiments.export_streams
"""
from __future__ import annotations
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RES = Path(__file__).resolve().parents[1] / "results" / "REDO_bench"


def export_p3(steps=263, out="p3_stream.json.gz"):
    import importlib
    from experiments.bench_redo import METHODS
    pkg = importlib.import_module("datasets.P3_dual_forest_cavity")
    upd = importlib.import_module("datasets.P3_dual_forest_cavity.updates")
    cfg = pkg.load_cfg(None)
    K_gen = pkg.make_initial_complex(cfg)
    ops = upd.make_update_sequence(K_gen, cfg)
    K = pkg.make_initial_complex(cfg)
    algo = METHODS["mmhm_r"]()
    algo.init(K)
    initial = sorted(tuple(sorted(map(int, s))) for s in
                     pkg.make_initial_complex(cfg).simplices(2))
    stream = {"top_dim": 2, "pinned": {}, "initial": initial, "steps": []}
    for i, op in enumerate(ops):
        if i >= steps:
            break
        a, r = algo._apply_and_extract(op)
        algo.engine.update(a, r)
        stream["steps"].append([sorted(a), sorted(r)])
    with gzip.open(RES / out, "wt") as f:
        json.dump(stream, f)
    n_ev = sum(len(a) + len(r) for a, r in stream["steps"])
    print(f"P3 stream: {len(stream['steps'])} steps, {n_ev} cell events "
          f"-> {out}")


if __name__ == "__main__":
    export_p3()
    print("EXPORT DONE (E4 streams are written by e4_application itself)")
