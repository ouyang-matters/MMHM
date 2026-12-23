# experiments/e5_zigzag_dionysus.py
"""E5: dynamic zigzag baseline (Dionysus 2) against the incremental
engine, on identical serialized edit streams, on the SAME machine.

Dionysus 2 (Morozov) exposes zigzag persistence in Python. Its
zigzag_homology_persistence runs the Carlsson-de Silva-Morozov zigzag
algorithm as a single left-to-right streaming pass over the declared
add/remove schedule: each simplex event is processed online, but the
schedule itself must be declared up front, so the baseline is an online
ALGORITHM with an offline interface. Timing protocol:
  Inc      init_from(initial) untimed; per-step engine.update + betti
           timed, as everywhere else in the paper.
  Zigzag   the filtration and time schedule are built untimed; the
           timed quantity is the single streaming pass
           (zigzag_homology_persistence), reported as mean ms per step.
           Betti trajectories are read from the returned diagrams at
           per-step snapshot times and asserted equal to Inc's.
Event order inside a step matches the engine: removals first (top
dimension first), then additions (low dimension first); every event has
its own time, so no two events are simultaneous.

Run on a machine with dionysus installed:
  python -m experiments.e5_zigzag_dionysus results/REDO_bench/p3_stream.json.gz
"""
from __future__ import annotations
import gzip
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mmhm_r.engine import IncrementalBetti, ClosureTracker


def load_stream(path):
    with gzip.open(path, "rt") as f:
        s = json.load(f)
    s.setdefault("top_dim", 2)
    s.setdefault("pinned", {})
    tup = lambda xs: [tuple(x) for x in xs]
    s["initial"] = tup(s["initial"])
    s["steps"] = [[tup(a), tup(r)] for a, r in s["steps"]]
    s["pinned"] = {int(k): tup(v) for k, v in s.get("pinned", {}).items()}
    return s


def run_inc(stream):
    d = stream["top_dim"]
    eng = IncrementalBetti(d, tuple(stream["pinned"]))
    t0 = time.perf_counter()
    eng.init_from(stream["initial"], stream["pinned"] or None)
    init_ms = (time.perf_counter() - t0) * 1000.0
    times, bettis = [], []
    for a, r in stream["steps"]:
        t0 = time.perf_counter()
        eng.update(a, r)
        b = eng.betti()
        times.append((time.perf_counter() - t0) * 1000.0)
        bettis.append(tuple(b[:3]))
    return init_ms, times, bettis


def build_schedule(stream):
    """Convert the top-cell stream into a per-simplex add/remove schedule
    with one global integer time per simplex event. Returns
    (simplices, times, snapshots) where snapshots[i] is the time of the
    last event of step i."""
    d = stream["top_dim"]
    tracker = ClosureTracker(d, tuple(stream["pinned"]))
    for k, sims in stream["pinned"].items():
        tracker.pin(k, sims)
    sched = {}
    clock = [0]

    def emit(per_dim_added, per_dim_removed):
        # removals first, top dimension first (cofaces leave before faces)
        for k in range(d, -1, -1):
            for s in sorted(per_dim_removed[k]):
                sched[s].append(clock[0])
                clock[0] += 1
        # additions, low dimension first (faces enter before cofaces)
        for k in range(d + 1):
            for s in sorted(per_dim_added[k]):
                sched.setdefault(s, []).append(clock[0])
                clock[0] += 1

    # pinned simplices exist from time 0
    for k, sims in stream["pinned"].items():
        for s in sims:
            sched.setdefault(tuple(s), []).append(clock[0])
            clock[0] += 1
    a0, r0 = tracker.apply(stream["initial"], [])
    emit(a0, r0)
    snapshots = [clock[0] - 1]          # state after initialization
    for a, r in stream["steps"]:
        pa, pr = tracker.apply(a, r)
        emit(pa, pr)
        snapshots.append(clock[0] - 1)
    return sched, snapshots


def run_dionysus(stream):
    import dionysus as dio
    sched, snapshots = build_schedule(stream)
    simplices = sorted(sched, key=lambda s: (len(s), sched[s][0]))
    filt = dio.Filtration([dio.Simplex(list(s)) for s in simplices])
    times = [[float(t) for t in sched[s]] for s in simplices]
    n_events = sum(len(ts) for ts in times)
    t0 = time.perf_counter()
    zz, dgms, cells = dio.zigzag_homology_persistence(filt, times)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    # Betti trajectories at the per-step snapshot times (skip snapshot 0 =
    # the initialized state, to align with Inc's per-step records)
    bettis = []
    for snap in snapshots[1:]:
        q = snap + 0.5
        bs = []
        for k in range(3):
            if k < len(dgms):
                bs.append(sum(1 for p in dgms[k]
                              if p.birth <= q < p.death))
            else:
                bs.append(0)
        bettis.append(tuple(bs))
    return wall_ms, n_events, bettis


def main(path):
    stream = load_stream(path)
    n_steps = len(stream["steps"])
    init_ms, inc_times, inc_bettis = run_inc(stream)
    inc_mean = sum(inc_times) / len(inc_times)
    srt = sorted(inc_times)
    print(f"Inc: init {init_ms:.1f} ms; per-step mean {inc_mean:.3f} ms, "
          f"median {srt[len(srt)//2]:.3f}, p95 {srt[int(0.95*len(srt))]:.3f}")
    try:
        import dionysus  # noqa: F401
    except ImportError:
        print("dionysus not installed on this machine; Inc numbers only")
        return
    wall_ms, n_events, zz_bettis = run_dionysus(stream)
    mism = sum(1 for a, b in zip(inc_bettis, zz_bettis) if a != b)
    print(f"Dionysus zigzag: {n_events} simplex events over {n_steps} "
          f"steps; streaming pass {wall_ms:.1f} ms total = "
          f"{wall_ms / n_steps:.3f} ms per step; Betti mismatches vs "
          f"Inc: {mism}/{n_steps}")
    assert mism == 0, "zigzag and Inc disagree"


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else
         "results/REDO_bench/p3_stream.json.gz")
