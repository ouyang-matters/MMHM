# experiments/e6_dependency.py
"""E6: dependency representations on identical edit streams.

Engines (per-dimension Z2 reductions with the same row and column ids):
  trace     models/mmhm_r/engine.py, the paper's Inc: factored trace U_j;
            deleting D resets the used_by closure C(D) and re-reduces the
            survivors C(D) minus D in id order.
  trace_pivot  the same trace rule with the survivors re-reduced in
            decreasing order of previous pivot (TracePivotOrder of
            theory_checks.py). With vclosure it isolates the cost of an
            explicit V: in a valid trace state the support closure B*(D)
            equals C(D) minus D, so the two engines rebuild the same
            columns into the same values (check C24 of theory_checks.py).
  vreset    engine_v 'reset', order 'pivot': explicit V_j with a reverse
            index; deleting D resets B(D) = {j not in D : V_j meets D},
            re-reduced in decreasing order of previous pivot.
  vclosure  engine_v 'vclosure', order 'pivot': resets the support closure
            B*(D) of D.
  sirup     engine_v 'sirup': the SiRUP removal update (Giunti and
            Lazovskis, Algorithm 2), one column addition per affected
            column and no re-reduction; insertions append.

Streams (gzipped JSON, the format of experiments/export_streams.py):
  p3          results/REDO_bench/p3_stream.json.gz   port toggling, 263 steps
  p2          results/REDO_bench/p2_stream.json.gz   growth, 1000 steps
              (written by --export-p2 from experiments/p2_T1000.yaml)
  gyre_loop, gyre_split, gyre_thin
              results/REDO_bench/e4_stream_*.json.gz  double gyre
Row orders: 'default' (a returning simplex keeps its id) and 'recency'
(fresh ids), as in the paper.

Synthetic (matrix level, no closure bookkeeping): the star and the path of
the paper, n columns inserted, then the first column deleted.

Passes per (workload, row order, engine):
  count   untimed: per-step counters; Betti numbers equal to the trace
          engine's at every step (asserted); invariants checked at the end;
          state sizes every 25 steps; peak Python heap under tracemalloc.
  timed   --reps repetitions: init time and, per step, the deletion phase,
          the insertion phase and the whole update with Betti extraction
          (time.perf_counter). Counters are read outside timed regions.

Output: results/REDO_bench/e6_summary.csv, e6_counts.csv,
e6_persteps_<workload>_<order>.csv, e6_synthetic.csv.

Protocol of the paper (--protocol r5): the counting pass as above, then
--reps timed passes per (workload, row order, engine), executed as blocks:
in repetition r the ten (workload, row order) configurations run in a
random order and, inside each, the five engines in a random order (seeded
by --seed). Each timed pass runs with the cyclic garbage collector
disabled (gc.collect() before, as timeit does) and records wall time and
process CPU time, so passes that lost the CPU can be seen. With --cpu the
process is pinned to one core. Raw output, one row per pass:
e6_timings_r5.csv; per step: e6_steps_r5.csv.gz; environment and load:
e6_env_r5.json. e6_stats.py computes medians, quartiles and paired ratios.

Run:  python -m experiments.e6_dependency --export-p2
      python -m experiments.e6_dependency --protocol r5 --reps 20 --cpu 19
      python -m experiments.e6_dependency --protocol r5 --synthetic \\
             --reps 20 --seed 2027 --cpu 19
"""
from __future__ import annotations
import argparse
import csv
import gc
import gzip
import hashlib
import json
import os
import platform
import random
import statistics as st
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mmhm_r.engine import IncrementalBetti, Z2IncrementalReducer
from models.mmhm_r.engine_v import Z2ExplicitVReducer
from experiments.theory_checks import TracePivotOrder

RES = Path(__file__).resolve().parents[1] / "results" / "REDO_bench"

ENGINES = {
    "trace": Z2IncrementalReducer,
    "trace_pivot": TracePivotOrder,
    "vreset": lambda: Z2ExplicitVReducer("reset", "pivot"),
    "vclosure": lambda: Z2ExplicitVReducer("vclosure", "pivot"),
    "sirup": lambda: Z2ExplicitVReducer("sirup"),
}
STREAMS = {
    "p3": "p3_stream.json.gz",
    "p2": "p2_stream.json.gz",
    "gyre_loop": "e4_stream_loop.json.gz",
    "gyre_split": "e4_stream_split.json.gz",
    "gyre_thin": "e4_stream_thin.json.gz",
}
pc = time.perf_counter


def load_stream(path):
    with gzip.open(path, "rt") as f:
        s = json.load(f)
    tup = lambda xs: [tuple(x) for x in xs]
    s.setdefault("top_dim", 2)
    s["initial"] = tup(s["initial"])
    s["steps"] = [[tup(a), tup(r)] for a, r in s["steps"]]
    s["pinned"] = {int(k): tup(v) for k, v in s.get("pinned", {}).items()}
    return s


class Betti(IncrementalBetti):
    """IncrementalBetti with a chosen reducer class and the deletion and
    insertion phases of each update timed separately. _feed repeats the
    parent's logic line for line; check_same_as_parent() asserts that the
    trace engine gives the parent's cascades and Betti numbers."""

    def __init__(self, top_dim, pinned_dims=(), recency_rows=False,
                 make=Z2IncrementalReducer):
        super().__init__(top_dim, pinned_dims, recency_rows)
        self.reducers = [None] + [make() for _ in range(top_dim)]
        self.t_del = 0.0
        self.t_ins = 0.0
        self.last_reset = 0
        self.last_kind = "empty"

    def _feed(self, added, removed, count_pinned):
        cascade = affected = reset = 0
        t0 = pc()
        for k in range(1, self.d + 1):
            if removed[k]:
                ids = [self._id_of[k][s] for s in removed[k]]
                red = self.reducers[k]
                red.remove_columns(ids)
                cascade += red.last_cascade
                reset += red.last_cascade - len(ids)
        t1 = pc()
        if self.recency_rows:
            for k in range(self.d + 1):
                m = self._id_of[k]
                for s in removed[k]:
                    m.pop(s, None)
        n_add = n_rem = 0
        for k in range(self.d + 1):
            self.n[k] += len(added[k]) - len(removed[k])
            affected += len(added[k]) + len(removed[k])
            n_add += len(added[k])
            n_rem += len(removed[k])
        t2 = pc()
        for k in range(1, self.d + 1):
            for s in added[k]:
                self._add_simplex(k, s)
                cascade += 1
        t3 = pc()
        self.t_del = t1 - t0
        self.t_ins = t3 - t2
        self.last_cascade = cascade
        self.last_affected = affected
        self.last_reset = reset
        self.last_kind = ("empty" if not (n_add or n_rem) else
                          "ins" if not n_rem else "del" if not n_add else "mixed")


def counters(eng):
    """Cumulative (additions, R cells, V cells, dependency queries,
    dependency updates) over all reducers."""
    a = rc = vc = dq = du = 0
    for red in eng.reducers[1:]:
        a += red.n_xors
        rc += red.n_xor_cells
        dq += red.n_edges
        if isinstance(red, Z2ExplicitVReducer):
            vc += red.n_vcells
            du += red.n_vrow
        else:
            du += red.n_xors        # one uses edge per addition
    return a, rc, vc, dq, du


def sizes(eng):
    """(live columns, nnz R, dependency storage): uses edges for the trace
    engine, nnz V (diagonal included) for explicit V."""
    n = r = d = 0
    for red in eng.reducers[1:]:
        nr, _, nd = red.state_size()
        n += red.n_cols
        r += nr
        d += nd
    return n, r, d


def unfolded_nnz(red):
    """nnz of the V that a trace state represents in factored form,
    V_j = e_j + sum of V_p over p in U_j (diagonal included). Diagnostic,
    untimed."""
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
                stack.extend((p, False) for p in red.uses.get(j, ()) if p not in memo)
    return sum(len(v) for v in memo.values())


def make_engine(stream, engine, recency):
    return Betti(stream["top_dim"], tuple(stream["pinned"]), recency,
                 ENGINES[engine])


def count_pass(stream, engine, recency, ref_betti=None):
    """Untimed pass: per-step rows and end-of-run summary."""
    gc.collect()
    tracemalloc.start()
    eng = make_engine(stream, engine, recency)
    eng.init_from(stream["initial"], stream["pinned"] or None)
    c0 = counters(eng)
    rows, bettis, size_trace = [], [], []
    max_dep = sizes(eng)[2]
    for i, (a, r) in enumerate(stream["steps"]):
        c_prev = counters(eng)
        eng.update(a, r)
        b = tuple(eng.betti())
        bettis.append(b)
        if ref_betti is not None:
            assert b == ref_betti[i], (engine, i, b, ref_betti[i])
        c = counters(eng)
        rows.append([i, eng.last_kind, eng.last_affected, eng.last_cascade,
                     eng.last_reset] + [c[t] - c_prev[t] for t in range(5)])
        if i % 25 == 24 or i == len(stream["steps"]) - 1:
            s = sizes(eng)
            size_trace.append((i,) + s)
            max_dep = max(max_dep, s[2])
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    for red in eng.reducers[1:]:
        red.check_invariants()
    c1 = counters(eng)
    n, nr, nd = sizes(eng)
    if engine in ("trace", "trace_pivot"):
        nv = sum(unfolded_nnz(red) for red in eng.reducers[1:])
    else:
        nv = nd
    summ = dict(final_nnz_V=nv, init_additions=c0[0], init_rcells=c0[1], init_vcells=c0[2],
                additions=c1[0] - c0[0], rcells=c1[1] - c0[1],
                vcells=c1[2] - c0[2], dep_queries=c1[3] - c0[3],
                dep_updates=c1[4] - c0[4],
                reset=sum(r[4] for r in rows), cascade=sum(r[3] for r in rows),
                final_cols=n, final_nnz_R=nr, final_dep=nd, max_dep=max_dep,
                peak_MB=peak / 2**20)
    return rows, bettis, summ, size_trace


def timed_pass(stream, engine, recency):
    gc.collect()
    eng = make_engine(stream, engine, recency)
    t0 = pc()
    eng.init_from(stream["initial"], stream["pinned"] or None)
    init_ms = (pc() - t0) * 1e3
    step_ms, del_ms, ins_ms = [], [], []
    for a, r in stream["steps"]:
        t0 = pc()
        eng.update(a, r)
        eng.betti()
        step_ms.append((pc() - t0) * 1e3)
        del_ms.append(eng.t_del * 1e3)
        ins_ms.append(eng.t_ins * 1e3)
    return init_ms, step_ms, del_ms, ins_ms


def check_same_as_parent(stream, recency):
    """The timed subclass with the trace reducer reproduces the parent
    class step by step (cascade and Betti numbers)."""
    a = IncrementalBetti(stream["top_dim"], tuple(stream["pinned"]), recency)
    b = make_engine(stream, "trace", recency)
    for e in (a, b):
        e.init_from(stream["initial"], stream["pinned"] or None)
    for x, y in stream["steps"]:
        a.update(x, y)
        b.update(x, y)
        assert a.last_cascade == b.last_cascade and a.betti() == b.betti()


def run_streams(names, reps, engines, tag=""):
    summary_path = RES / f"e6_summary{tag}.csv"
    counts_path = RES / f"e6_counts{tag}.csv"
    srows, crows = [], []
    for name in names:
        stream = load_stream(RES / STREAMS[name])
        n_steps = len(stream["steps"])
        for order in ("default", "recency"):
            rec = order == "recency"
            check_same_as_parent(stream, rec)
            ref = None
            per = {}
            for engine in engines:
                t0 = pc()
                rows, bettis, summ, size_trace = count_pass(stream, engine, rec, ref)
                if ref is None:
                    ref = bettis
                kinds = [r[1] for r in rows]
                reps_out = [timed_pass(stream, engine, rec) for _ in range(reps)]
                med = lambda k, i: st.median(rr[k][i] for rr in reps_out)
                per[engine] = (rows, [med(1, i) for i in range(n_steps)],
                               [med(2, i) for i in range(n_steps)],
                               [med(3, i) for i in range(n_steps)])
                for rep, (init_ms, step_ms, del_ms, ins_ms) in enumerate(reps_out):
                    by = {}
                    for k, s in zip(kinds, step_ms):
                        by.setdefault(k, []).append(s)
                    srows.append([name, order, engine, rep, n_steps, init_ms,
                                  sum(step_ms), sum(del_ms), sum(ins_ms)] +
                                 [sum(by.get(k, [])) for k in ("ins", "del", "mixed", "empty")] +
                                 [len(by.get(k, [])) for k in ("ins", "del", "mixed", "empty")])
                crows.append([name, order, engine] + [summ[k] for k in (
                    "init_additions", "init_rcells", "init_vcells", "additions",
                    "rcells", "vcells", "dep_queries", "dep_updates", "reset",
                    "cascade", "final_cols", "final_nnz_R", "final_dep",
                    "max_dep", "final_nnz_V", "peak_MB")])
                print(f"  {name:10s} {order:8s} {engine:9s} total "
                      f"{st.median(sum(r[1]) for r in reps_out):9.1f} ms  init "
                      f"{st.median(r[0] for r in reps_out):8.1f} ms  reset "
                      f"{summ['reset']:8d}  add {summ['additions']:9d}  dep "
                      f"{summ['final_dep']:9d}  peak {summ['peak_MB']:7.1f} MB  "
                      f"({pc() - t0:.0f} s)", flush=True)
            with open(RES / f"e6_persteps_{name}_{order}.csv", "w", newline="") as f:
                w = csv.writer(f)
                head = ["step", "kind", "edit"]
                for e in engines:
                    head += [f"{e}_{c}" for c in ("cascade", "reset", "additions",
                             "rcells", "vcells", "dep_queries", "dep_updates",
                             "ms", "del_ms", "ins_ms")]
                w.writerow(head)
                for i in range(n_steps):
                    r0 = per[engines[0]][0][i]
                    line = [i, r0[1], r0[2]]
                    for e in engines:
                        rows, sm, dm, im = per[e]
                        line += rows[i][3:] + [sm[i], dm[i], im[i]]
                    w.writerow(line)
    with open(summary_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "row_order", "engine", "rep", "steps", "init_ms",
                    "total_ms", "del_phase_ms", "ins_phase_ms", "ins_only_ms",
                    "del_only_ms", "mixed_ms", "empty_ms", "n_ins_only",
                    "n_del_only", "n_mixed", "n_empty"])
        w.writerows(srows)
    with open(counts_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "row_order", "engine", "init_additions",
                    "init_rcells", "init_vcells", "additions", "rcells",
                    "vcells", "dep_queries", "dep_updates", "reset_columns",
                    "cascade", "final_cols", "final_nnz_R", "final_dep",
                    "max_dep", "final_nnz_V", "peak_MB"])
        w.writerows(crows)
    print(f"E6 streams -> {summary_path.name}, {counts_path.name}")


# ----------------------------------------------------------- protocol r5
def environment(cpu):
    """Machine, interpreter, affinity, thread settings and load."""
    env = dict(python=sys.version, platform=platform.platform(),
               machine=platform.machine(), executable=sys.executable,
               gc_thresholds=gc.get_threshold(),
               threads={k: os.environ.get(k) for k in (
                   "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                   "PYTHONHASHSEED")},
               pinned_cpu=cpu)
    if hasattr(os, "sched_getaffinity"):
        env["affinity"] = sorted(os.sched_getaffinity(0))
    if hasattr(os, "getloadavg"):
        env["loadavg"] = os.getloadavg()
    for f in ("/proc/cpuinfo",):
        try:
            parts = [l.split(":")[1].strip() for l in open(f)
                     if l.startswith("CPU part")]
            env["cpu_parts"] = sorted(set(parts))
        except OSError:
            pass
    if cpu is not None:
        for k in ("scaling_governor", "cpuinfo_max_freq", "scaling_cur_freq"):
            try:
                env[k] = open(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/{k}").read().strip()
            except OSError:
                pass
    return env


def timed_pass_r5(stream, engine, recency):
    """timed_pass with the cyclic collector off; also returns the wall and
    process CPU time of the whole pass, initialization included."""
    gc.collect()
    gc.disable()
    try:
        w0, c0 = pc(), time.process_time()
        out = timed_pass(stream, engine, recency)
        w1, c1 = pc(), time.process_time()
    finally:
        gc.enable()
    return out, w1 - w0, c1 - c0


def _md5(path):
    return hashlib.md5(open(path, "rb").read()).hexdigest()


def run_streams_r5(names, reps, engines, seed, cpu, tag="_r5"):
    if cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    env = environment(cpu)
    env.update(reps=reps, seed=seed, engines=engines, streams={
        n: (STREAMS[n], _md5(RES / STREAMS[n])) for n in names},
        started=time.strftime("%Y-%m-%d %H:%M:%S"))
    streams = {n: load_stream(RES / STREAMS[n]) for n in names}
    configs = [(n, o) for n in names for o in ("default", "recency")]
    # counting pass, as in run_streams
    crows, kinds, rows_of = [], {}, {}
    for name, order in configs:
        stream, rec = streams[name], order == "recency"
        check_same_as_parent(stream, rec)
        ref = None
        for engine in engines:
            t0 = pc()
            rows, bettis, summ, _ = count_pass(stream, engine, rec, ref)
            if ref is None:
                ref = bettis
            rows_of[name, order, engine] = rows
            kinds[name, order] = [r[1] for r in rows]
            crows.append([name, order, engine] + [summ[k] for k in (
                "init_additions", "init_rcells", "init_vcells", "additions",
                "rcells", "vcells", "dep_queries", "dep_updates", "reset",
                "cascade", "final_cols", "final_nnz_R", "final_dep",
                "max_dep", "final_nnz_V", "peak_MB")])
            print(f"  count {name:10s} {order:8s} {engine:11s} reset {summ['reset']:7d} "
                  f"add {summ['additions']:8d} peak {summ['peak_MB']:7.1f} MB "
                  f"({pc() - t0:.0f} s)", flush=True)
    with open(RES / f"e6_counts{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["workload", "row_order", "engine", "init_additions",
                    "init_rcells", "init_vcells", "additions", "rcells",
                    "vcells", "dep_queries", "dep_updates", "reset_columns",
                    "cascade", "final_cols", "final_nnz_R", "final_dep",
                    "max_dep", "final_nnz_V", "peak_MB"])
        w.writerows(crows)
    # timed passes in randomized blocks
    rng = random.Random(seed)
    schedule = []
    for rep in range(reps):
        cfg = configs[:]
        rng.shuffle(cfg)
        for name, order in cfg:
            eng = engines[:]
            rng.shuffle(eng)
            for pos, engine in enumerate(eng):
                schedule.append((rep, name, order, pos, engine))
    tpath = RES / f"e6_timings{tag}.csv"
    spath = RES / f"e6_steps{tag}.csv.gz"
    head = ["seq", "rep", "workload", "row_order", "pos_in_block", "engine",
            "start_unix", "loadavg1", "init_ms", "total_ms", "del_phase_ms",
            "ins_phase_ms", "ins_only_ms", "del_only_ms", "mixed_ms", "empty_ms",
            "n_ins_only", "n_del_only", "n_mixed", "n_empty", "pass_wall_s",
            "pass_cpu_s"]
    per_step = {}
    t_start = pc()
    with open(tpath, "w", newline="") as ft, gzip.open(spath, "wt", newline="") as fs:
        wt, ws = csv.writer(ft), csv.writer(fs)
        wt.writerow(head)
        ws.writerow(["seq", "step", "ms", "del_ms", "ins_ms"])
        for seq, (rep, name, order, pos, engine) in enumerate(schedule):
            la = os.getloadavg()[0] if hasattr(os, "getloadavg") else ""
            start = time.time()
            (init_ms, step_ms, del_ms, ins_ms), wall, cpu_s = timed_pass_r5(
                streams[name], engine, order == "recency")
            by = {}
            for k, x in zip(kinds[name, order], step_ms):
                by.setdefault(k, []).append(x)
            wt.writerow([seq, rep, name, order, pos, engine, f"{start:.3f}", la,
                         f"{init_ms:.6f}", f"{sum(step_ms):.6f}", f"{sum(del_ms):.6f}",
                         f"{sum(ins_ms):.6f}"] +
                        [f"{sum(by.get(k, [])):.6f}" for k in ("ins", "del", "mixed", "empty")] +
                        [len(by.get(k, [])) for k in ("ins", "del", "mixed", "empty")] +
                        [f"{wall:.6f}", f"{cpu_s:.6f}"])
            for i, (a, b, c) in enumerate(zip(step_ms, del_ms, ins_ms)):
                ws.writerow([seq, i, f"{a:.6f}", f"{b:.6f}", f"{c:.6f}"])
            per_step.setdefault((name, order, engine), []).append((step_ms, del_ms, ins_ms))
            if pos == len(engines) - 1:
                ft.flush()
                print(f"  rep {rep:2d} {name:10s} {order:8s} done; cpu/wall last "
                      f"{cpu_s / wall:.3f}; elapsed {pc() - t_start:.0f} s", flush=True)
    # per-step files: counters from the counting pass, median times
    for name, order in configs:
        n_steps = len(streams[name]["steps"])
        with open(RES / f"e6_persteps_{name}_{order}{tag}.csv", "w", newline="") as f:
            w = csv.writer(f)
            head = ["step", "kind", "edit"]
            for e in engines:
                head += [f"{e}_{c}" for c in ("cascade", "reset", "additions",
                         "rcells", "vcells", "dep_queries", "dep_updates",
                         "ms", "del_ms", "ins_ms")]
            w.writerow(head)
            for i in range(n_steps):
                r0 = rows_of[name, order, engines[0]][i]
                line = [i, r0[1], r0[2]]
                for e in engines:
                    runs = per_step[name, order, e]
                    med = [st.median(r[t][i] for r in runs) for t in range(3)]
                    line += rows_of[name, order, e][i][3:] + [f"{x:.6f}" for x in med]
                w.writerow(line)
    env.update(finished=time.strftime("%Y-%m-%d %H:%M:%S"),
               loadavg_end=os.getloadavg() if hasattr(os, "getloadavg") else None,
               timed_seconds=pc() - t_start)
    with open(RES / f"e6_env{tag}.json", "w") as f:
        json.dump(env, f, indent=1, default=str)
    print(f"E6 r5 -> {tpath.name}, {spath.name}, e6_counts{tag}.csv, e6_env{tag}.json")


def run_synthetic_r5(reps, engines, ns, seed, cpu, tag="_r5"):
    """Star and path: one memory pass per (family, n, engine), then reps
    timed passes in randomized blocks with the collector off."""
    if cpu is not None and hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {cpu})
    rng = random.Random(seed)
    gens = {"star": star_cols, "path": path_cols}
    mem, ranks = {}, {}
    for fam in gens:
        for n in ns:
            cols, D = gens[fam](n)
            for engine in engines:
                _, _, nr, nd, reset, dc, peak, rk = synth_once(cols, D, engine, True)
                mem[fam, n, engine] = (nr, nd, reset, dc, peak)
                ranks.setdefault((fam, n), set()).add(rk)
            assert len(ranks[fam, n]) == 1, (fam, n, ranks[fam, n])
    out = RES / f"e6_synthetic{tag}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "n", "engine", "rep", "pos_in_block", "build_ms",
                    "delete_ms", "nnz_R_before", "dep_before", "reset_columns",
                    "additions", "rcells", "vcells", "dep_queries", "dep_updates",
                    "peak_MB"])
        for rep in range(reps):
            blocks = [(fam, n) for fam in gens for n in ns]
            rng.shuffle(blocks)
            for fam, n in blocks:
                cols, D = gens[fam](n)
                eng = engines[:]
                rng.shuffle(eng)
                for pos, engine in enumerate(eng):
                    gc.collect()
                    gc.disable()
                    try:
                        b_ms, d_ms = synth_once(cols, D, engine)[:2]
                    finally:
                        gc.enable()
                    nr, nd, reset, dc, peak = mem[fam, n, engine]
                    w.writerow([fam, n, engine, rep, pos, f"{b_ms:.6f}", f"{d_ms:.6f}",
                                nr, nd, reset] + dc + [f"{peak:.4f}"])
            print(f"  synthetic rep {rep} done", flush=True)
    print(f"E6 synthetic r5 -> {out.name}")


# ---------------------------------------------------------------- synthetic
def star_cols(n):
    """Hub row n above leaf rows n-1 > ... > 0 (decreasing along the
    insertion order); spoke i = {hub, leaf_i}. Deleting spoke 0 removes
    the private row n-1."""
    return [(1000 + i, (n, n - 1 - i)) for i in range(n)], [1000]


def path_cols(n):
    """Edges e_i = {v_(i-1), v_i}, i = 1..n, rows v_1 > ... > v_n > v_0.
    Deleting e_1 removes the private row v_0."""
    row = {0: 0, **{i: n + 1 - i for i in range(1, n + 1)}}
    return [(i, (row[i - 1], row[i])) for i in range(1, n + 1)], [1]


def synth_once(cols, D, engine, measure_mem=False):
    gc.collect()
    if measure_mem:
        tracemalloc.start()
    red = ENGINES[engine]()
    t0 = pc()
    for j, rows in cols:
        red.add_column(j, rows)
    build_ms = (pc() - t0) * 1e3
    nr, _, nd = red.state_size()
    before = (red.n_xors, red.n_xor_cells, getattr(red, "n_vcells", 0),
              red.n_edges, getattr(red, "n_vrow", red.n_xors))
    t0 = pc()
    red.remove_columns(D)
    del_ms = (pc() - t0) * 1e3
    after = (red.n_xors, red.n_xor_cells, getattr(red, "n_vcells", 0),
             red.n_edges, getattr(red, "n_vrow", red.n_xors))
    peak = None
    if measure_mem:
        peak = tracemalloc.get_traced_memory()[1] / 2**20
        tracemalloc.stop()
    reset = red.last_cascade - len(D)
    red.check_invariants()
    return build_ms, del_ms, nr, nd, reset, [y - x for x, y in zip(before, after)], peak, red.rank


def run_synthetic(reps, engines, ns):
    out = RES / "e6_synthetic.csv"
    rows = []
    for fam, gen in (("star", star_cols), ("path", path_cols)):
        for n in ns:
            cols, D = gen(n)
            ranks = set()
            for engine in engines:
                _, _, nr, nd, reset, dc, peak, rk = synth_once(cols, D, engine, True)
                ranks.add(rk)
                t = [synth_once(cols, D, engine)[:2] for _ in range(reps)]
                rows.append([fam, n, engine, st.median(x[0] for x in t),
                             st.median(x[1] for x in t), nr, nd, reset] + dc + [peak])
                print(f"  {fam} n={n:5d} {engine:9s} build "
                      f"{rows[-1][3]:9.1f} ms  delete {rows[-1][4]:8.2f} ms  "
                      f"reset {reset:5d}  add {dc[0]:5d}  vcells {dc[2]:8d}  "
                      f"dep {nd:9d}  peak {peak:7.1f} MB", flush=True)
            assert len(ranks) == 1, (fam, n, ranks)
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "n", "engine", "build_ms", "delete_ms",
                    "nnz_R_before", "dep_before", "reset_columns", "additions",
                    "rcells", "vcells", "dep_queries", "dep_updates", "peak_MB"])
        w.writerows(rows)
    print(f"E6 synthetic -> {out.name}")


# ---------------------------------------------------------------- P2 stream
def export_p2(steps=1000, cfg_path="experiments/p2_T1000.yaml",
              out="p2_stream.json.gz"):
    """Serialize the growth stream of Q7 (the paper's 1,000-step run) and
    check that replaying it with the trace engine gives the timed run's
    cascade at every step."""
    import importlib
    from experiments.bench_redo import METHODS
    pkg = importlib.import_module("datasets.P2_adaptive_refinement")
    upd = importlib.import_module("datasets.P2_adaptive_refinement.updates")
    cfg = pkg.load_cfg(cfg_path)
    ops = upd.make_update_sequence(pkg.make_initial_complex(cfg), cfg)
    algo = METHODS["mmhm_r"]()
    K = pkg.make_initial_complex(cfg)
    initial = [tuple(sorted(map(int, s))) for s in K.simplices(3)]
    algo.init(K)
    stream = {"top_dim": 3, "pinned": {}, "initial": initial, "steps": []}
    casc = []
    for i, op in enumerate(ops):
        if i >= steps:
            break
        a, r = algo._apply_and_extract(op)
        algo.engine.update(a, r)
        casc.append(algo.engine.last_cascade)
        # keep the adapter's order: it fixes the id assignment, hence the
        # row order, so the replay reproduces the timed run
        stream["steps"].append([list(a), list(r)])
    with gzip.open(RES / out, "wt") as f:
        json.dump(stream, f)
    with open(RES / "p2_T1000_persteps.csv", newline="") as f:
        timed = [int(r["cascade_mmhm_r"]) for r in csv.DictReader(f)]
    assert casc == timed[:len(casc)], "export differs from the timed run"
    s = load_stream(RES / out)
    eng = IncrementalBetti(3)
    eng.init_from(s["initial"])
    rep = []
    for a, r in s["steps"]:
        eng.update(a, r)
        rep.append(eng.last_cascade)
    same = sum(x == y for x, y in zip(rep, timed))
    print(f"P2 stream: {len(stream['steps'])} steps -> {out}; replay cascade "
          f"equals the timed run at {same} of {len(rep)} steps")
    assert same == len(rep), "stream replay differs from the timed run"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export-p2", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--streams", default="p3,p2,gyre_loop,gyre_split,gyre_thin")
    ap.add_argument("--engines", default="trace,trace_pivot,vreset,vclosure,sirup")
    ap.add_argument("--ns", default="100,300,1000,3000")
    ap.add_argument("--tag", default="")
    ap.add_argument("--protocol", default="r4", choices=("r4", "r5"))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cpu", type=int, default=None)
    args = ap.parse_args()
    engines = args.engines.split(",")
    ns = [int(x) for x in args.ns.split(",")]
    if args.export_p2:
        export_p2()
    elif args.protocol == "r5" and args.synthetic:
        run_synthetic_r5(args.reps, engines, ns, args.seed, args.cpu)
    elif args.protocol == "r5":
        run_streams_r5(args.streams.split(","), args.reps, engines, args.seed, args.cpu)
    elif args.synthetic:
        run_synthetic(args.reps, engines, ns)
    else:
        run_streams(args.streams.split(","), args.reps, engines, args.tag)
