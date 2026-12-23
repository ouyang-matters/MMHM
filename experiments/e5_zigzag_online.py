# experiments/e5_zigzag_online.py
"""E5: streaming zigzag (Dionysus 2) against the incremental
engine with PER-STEP timing on both sides, on identical serialized edit
streams, on one machine.

Dionysus 2's zigzag_homology_persistence takes the whole add/remove
schedule up front, but calls an optional Python callback after every
simplex event with the live zigzag state. This lets us time the streaming
pass step by step and read the current homology at each step boundary,
which is the online use the incremental engine serves.

Timing boundaries (all with time.perf_counter):
  Inc     init_from(initial) timed separately (init_ms); per step:
          engine.update(added, removed) + betti().
  Zigzag  schedule construction (filtration + time lists) untimed and
          reported separately (sched_ms);
          mode 'pass'    : one call, no callback; total wall time, which
                           includes the initial complex (reported, and also
                           divided by the step count);
          mode 'trivial' : same call with a callback that does nothing, to
                           measure the per-event callback overhead;
          mode 'stamped' : the callback records perf_counter at the last
                           event of the initial complex and of every step;
                           per-step latency = difference of consecutive
                           stamps (initialization excluded);
          mode 'query'   : as 'stamped', and at every step boundary also
                           counts the live cycles of zz per dimension (the
                           current Betti numbers), timed separately and
                           asserted equal to the engine's Betti numbers.
Repetitions: --reps (default 3) for every mode and for Inc.

Run (machine with dionysus installed):
  python -m experiments.e5_zigzag_online results/REDO_bench/p3_stream.json.gz ...
Output: one CSV row per (stream, method/mode, rep) in
  results/REDO_bench/e5_online.csv and per-step latencies in
  results/REDO_bench/e5_online_persteps_<stream>.csv
"""
from __future__ import annotations
import csv
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e5_zigzag_dionysus import build_schedule, load_stream, run_inc

RES = Path(__file__).resolve().parents[1] / "results" / "REDO_bench"


def _prep(stream):
    import dionysus as dio
    t0 = time.perf_counter()
    sched, snapshots = build_schedule(stream)
    simplices = sorted(sched, key=lambda s: (len(s), sched[s][0]))
    filt = dio.Filtration([dio.Simplex(list(s)) for s in simplices])
    times = [[float(t) for t in sched[s]] for s in simplices]
    sched_ms = (time.perf_counter() - t0) * 1000.0
    dims = [len(s) - 1 for s in simplices]
    n_init_events = snapshots[0] + 1
    n_events = sum(len(ts) for ts in times)
    return filt, times, snapshots, dims, sched_ms, n_init_events, n_events


def run_zigzag(stream, mode):
    import dionysus as dio
    filt, times, snapshots, dims, sched_ms, n_init, n_events = _prep(stream)
    n_steps = len(snapshots) - 1
    # boundary time -> list of step indices ending there (empty steps share
    # the previous step's last event time)
    ends = {}
    for s, tsnap in enumerate(snapshots):
        ends.setdefault(float(tsnap), []).append(s)
    stamps = [None] * len(snapshots)
    bettis = [None] * len(snapshots)
    q_ms = [0.0] * len(snapshots)
    pc = time.perf_counter

    if mode == "pass":
        t0 = pc()
        dio.zigzag_homology_persistence(filt, times)
        wall = (pc() - t0) * 1000.0
        return dict(wall_ms=wall, sched_ms=sched_ms, n_events=n_events,
                    n_init_events=n_init, per_step=None, bettis=None, q_ms=None)

    if mode == "trivial":
        def cb(i, t, d, zz, cells):
            return None
    elif mode == "stamped":
        def cb(i, t, d, zz, cells):
            ss = ends.get(t)
            if ss is not None:
                now = pc()
                for s in ss:
                    stamps[s] = now
    else:  # query
        def cb(i, t, d, zz, cells):
            ss = ends.get(t)
            if ss is not None:
                now = pc()
                b = [0, 0, 0]
                for z in zz:
                    for x in z:
                        b[dims[cells[x.index]]] += 1
                        break
                q = pc()
                for s in ss:
                    stamps[s] = now
                    bettis[s] = tuple(b)
                    q_ms[s] = (q - now) * 1000.0
    t0 = pc()
    dio.zigzag_homology_persistence(filt, times, callback=cb)
    wall = (pc() - t0) * 1000.0
    per_step = None
    if mode in ("stamped", "query"):
        assert all(x is not None for x in stamps), "missing step stamps"
        per_step = []
        for s in range(1, len(stamps)):
            dt = (stamps[s] - stamps[s - 1]) * 1000.0
            if mode == "query":
                dt -= q_ms[s - 1]          # exclude the previous query's time
            per_step.append(dt)
    return dict(wall_ms=wall, sched_ms=sched_ms, n_events=n_events,
                n_init_events=n_init, per_step=per_step,
                init_ms=(stamps[0] - t0) * 1000.0 if stamps[0] else None,
                bettis=bettis[1:] if mode == "query" else None,
                q_ms=q_ms[1:] if mode == "query" else None)


def main(paths, reps=3):
    rows = []
    for path in paths:
        name = Path(path).name.replace(".json.gz", "")
        stream = load_stream(path)
        n_steps = len(stream["steps"])
        per_steps = {}
        inc_bettis = None
        for rep in range(reps):
            init_ms, inc_times, inc_bettis = run_inc(stream)
            rows.append([name, "inc", "", rep, n_steps, "", "", round(init_ms, 3),
                         round(st.mean(inc_times), 4), round(st.median(inc_times), 4),
                         round(sorted(inc_times)[int(0.95 * n_steps)], 4),
                         round(sum(inc_times), 3), "", 0])
            per_steps[f"inc_rep{rep}"] = inc_times
        for mode in ("pass", "trivial", "stamped", "query"):
            for rep in range(reps):
                r = run_zigzag(stream, mode)
                mism = ""
                mean = med = p95 = tot = ""
                if r["per_step"] is not None:
                    ps = r["per_step"]
                    mean, med = round(st.mean(ps), 4), round(st.median(ps), 4)
                    p95 = round(sorted(ps)[int(0.95 * n_steps)], 4)
                    tot = round(sum(ps), 3)
                    per_steps[f"zz_{mode}_rep{rep}"] = ps
                if r["bettis"] is not None:
                    mism = sum(1 for a, b in zip(inc_bettis, r["bettis"]) if a != b)
                    assert mism == 0, f"{name}: zigzag query disagrees with Inc at {mism} steps"
                    per_steps[f"zz_query_ms_rep{rep}"] = r["q_ms"]
                rows.append([name, "zigzag", mode, rep, n_steps, r["n_events"],
                             r["n_init_events"],
                             round(r["init_ms"], 3) if r.get("init_ms") else "",
                             mean, med, p95, tot, round(r["wall_ms"], 3), mism])
                print(f"{name} zigzag {mode} rep {rep}: wall {r['wall_ms']:.1f} ms, "
                      f"per-step mean {mean}, sched {r['sched_ms']:.0f} ms", flush=True)
        print(f"{name}: inc per-step mean "
              f"{st.mean([x for k, v in per_steps.items() if k.startswith('inc') for x in v]):.4f} ms",
              flush=True)
        keys = sorted(per_steps)
        with open(RES / f"e5_online_persteps_{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step"] + keys)
            for i in range(n_steps):
                w.writerow([i + 1] + [round(per_steps[k][i], 5) for k in keys])
    with open(RES / "e5_online.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "method", "mode", "rep", "steps", "events",
                    "init_events", "init_ms", "mean_ms", "median_ms", "p95_ms",
                    "sum_step_ms", "wall_ms", "betti_mismatches"])
        w.writerows(rows)
    print("E5 ONLINE DONE")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    reps = 3
    for a in sys.argv[1:]:
        if a.startswith("--reps="):
            reps = int(a.split("=")[1])
    main(args or ["results/REDO_bench/p3_stream.json.gz"], reps=reps)
