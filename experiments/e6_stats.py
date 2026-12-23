# experiments/e6_stats.py
"""Statistics for the representation benchmark (e6_dependency.py
--protocol r5). Reads the raw per-pass timings and writes summaries; it
never drops or edits a pass.

Per (stream, row order, engine): median and quartiles of the step time
(all steps, tracker and Betti query included), of initialization, and of
the reducers' deletion and insertion phases; the process-CPU/wall ratio
of the passes; the load average at their start.

Paired comparisons: in every repetition all five engines ran on the same
stream in one randomized block, so each repetition gives one ratio per
comparison. For n = 20 repetitions the order statistics 6 and 15 of the
ratios bound a distribution-free 95.9% interval for their median. The
two-sided exact sign test asks whether a ratio is as often above 1 as
below; Holm's step-down procedure controls the family-wise error over
all comparisons at 0.05. A comparison counts as resolved when the
Holm-adjusted p is below 0.05 and the interval excludes 1. No other
claim is drawn: an unresolved comparison is reported as unresolved.

Run:  python -m experiments.e6_stats
Writes: e6_stats_r5.csv, e6_ratios_r5.csv, e6_phase_r5.csv,
        e6_synth_stats_r5.csv, e6_stats_r5.txt, and with --latex
        e6_tables_r5.tex  (in results/REDO_bench/)
"""
from __future__ import annotations
import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

RES = Path(__file__).resolve().parents[1] / "results" / "REDO_bench"
TRACE = ("trace", "trace_pivot")
EXPLICIT = ("vclosure", "vreset", "sirup")
ENGINES = TRACE + EXPLICIT
NAMES = {"trace": "trace, id (Inc)", "trace_pivot": "trace, pivot",
         "vclosure": "closure rule", "vreset": "algebraic",
         "sirup": "SiRUP"}
STREAMS = ("p3", "gyre_thin", "gyre_split", "gyre_loop", "p2")


def quart(xs):
    xs = sorted(xs)
    q = st.quantiles(xs, n=4, method="inclusive")
    return q[0], st.median(xs), q[2]


def median_ci(xs):
    """Distribution-free interval for the median from order statistics;
    returns (lo, hi, coverage)."""
    xs = sorted(xs)
    n = len(xs)
    # largest k with P(Bin(n,1/2) < k) <= 0.025 on each side
    cdf, k = 0.0, 0
    while True:
        p = math.comb(n, k) / 2 ** n
        if cdf + p > 0.025:
            break
        cdf += p
        k += 1
    # cdf = P(Bin <= k-1); the interval [x_(k), x_(n-k+1)] (1-based) has
    # coverage 1 - 2*cdf (n = 20: k = 6, order statistics 6 and 15, 95.9%)
    if k == 0:
        return xs[0], xs[-1], 1.0
    return xs[k - 1], xs[n - k], 1 - 2 * cdf


def sign_test(xs):
    """Two-sided exact sign test of H0: median ratio = 1 (ties dropped)."""
    above = sum(x > 1 for x in xs)
    below = sum(x < 1 for x in xs)
    n = above + below
    k = min(above, below)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return above, below, min(1.0, 2 * p)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    m = len(ps)
    adj = [0.0] * m
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj


def main():
    rows = list(csv.DictReader(open(RES / "e6_timings_r5.csv")))
    env = json.load(open(RES / "e6_env_r5.json"))
    counts = {(r["workload"], r["row_order"], r["engine"]): r
              for r in csv.DictReader(open(RES / "e6_counts_r5.csv"))}
    t = defaultdict(dict)          # (w, o, e) -> rep -> row
    for r in rows:
        t[r["workload"], r["row_order"], r["engine"]][int(r["rep"])] = r
    configs = [(w, o) for w in STREAMS for o in ("default", "recency")
               if (w, o, "trace") in t]
    reps = sorted({int(r["rep"]) for r in rows})

    # ---------------------------------------------------- per engine
    out = []
    for w, o in configs:
        for e in ENGINES:
            d = t[w, o, e]
            tot = [float(d[r]["total_ms"]) for r in reps]
            ini = [float(d[r]["init_ms"]) for r in reps]
            dl = [float(d[r]["del_phase_ms"]) for r in reps]
            ins = [float(d[r]["ins_phase_ms"]) for r in reps]
            cw = [float(d[r]["pass_cpu_s"]) / float(d[r]["pass_wall_s"]) for r in reps]
            la = [float(d[r]["loadavg1"]) for r in reps if d[r]["loadavg1"] != ""]
            q1, m, q3 = quart(tot)
            c = counts[w, o, e]
            out.append(dict(
                workload=w, row_order=o, engine=e, n=len(tot),
                steps_q1=q1, steps_median=m, steps_q3=q3,
                steps_iqr_rel=(q3 - q1) / m, steps_min=min(tot), steps_max=max(tot),
                init_median=st.median(ini), del_median=st.median(dl),
                ins_median=st.median(ins), cpu_wall_min=min(cw),
                cpu_wall_median=st.median(cw),
                load_median=st.median(la) if la else "",
                rebuilt=c["reset_columns"], additions=c["additions"],
                work_cells=int(c["rcells"]) + int(c["vcells"]),
                rcells=c["rcells"], vcells=c["vcells"],
                storage=c["final_dep"], peak_MB=c["peak_MB"]))
    keys = list(out[0])
    with open(RES / "e6_stats_r5.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, keys)
        w_.writeheader()
        for r in out:
            w_.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                         for k, v in r.items()})

    # ---------------------------------------------------- paired ratios
    comps = [(e, "trace") for e in ("trace_pivot",) + EXPLICIT] + [
        ("vclosure", "trace_pivot"), ("vreset", "vclosure"), ("sirup", "vreset"),
        ("best_explicit", "best_trace")]
    rat = []
    for w, o in configs:
        for num, den in comps:
            xs = []
            for r in reps:
                def tm(e):
                    if e == "best_explicit":
                        return min(float(t[w, o, x][r]["total_ms"]) for x in EXPLICIT)
                    if e == "best_trace":
                        return min(float(t[w, o, x][r]["total_ms"]) for x in TRACE)
                    return float(t[w, o, e][r]["total_ms"])
                xs.append(tm(num) / tm(den))
            lo, hi, cov = median_ci(xs)
            above, below, p = sign_test(xs)
            rat.append(dict(workload=w, row_order=o, num=num, den=den,
                            n=len(xs), median=st.median(xs), ci_lo=lo,
                            ci_hi=hi, coverage=cov, n_above=above,
                            n_below=below, p_sign=p))
    adj = holm([r["p_sign"] for r in rat])
    for r, a in zip(rat, adj):
        r["p_holm"] = a
        r["resolved"] = int(a < 0.05 and (r["ci_lo"] > 1 or r["ci_hi"] < 1))
    keys = list(rat[0])
    with open(RES / "e6_ratios_r5.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, keys)
        w_.writeheader()
        for r in rat:
            w_.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                         for k, v in r.items()})

    # ---------------------------------------------------- synthetic
    srows = []
    sp = RES / "e6_synthetic_r5.csv"
    if sp.exists():
        sd = defaultdict(list)
        meta = {}
        for r in csv.DictReader(open(sp)):
            k = (r["family"], int(r["n"]), r["engine"])
            sd[k].append((float(r["build_ms"]), float(r["delete_ms"])))
            meta[k] = r
        for k in sorted(sd):
            b = [x for x, _ in sd[k]]
            dlt = [y for _, y in sd[k]]
            q1, m, q3 = quart(dlt)
            r = meta[k]
            srows.append(dict(family=k[0], n=k[1], engine=k[2], reps=len(dlt),
                              build_median=st.median(b), delete_q1=q1,
                              delete_median=m, delete_q3=q3,
                              nnz_R_before=r["nnz_R_before"],
                              dep_before=r["dep_before"],
                              reset_columns=r["reset_columns"],
                              additions=r["additions"], rcells=r["rcells"],
                              vcells=r["vcells"], peak_MB=r["peak_MB"]))
        keys = list(srows[0])
        with open(RES / "e6_synth_stats_r5.csv", "w", newline="") as f:
            w_ = csv.DictWriter(f, keys)
            w_.writeheader()
            for r in srows:
                w_.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                             for k, v in r.items()})

    # ---------------------------------------------------- phases
    # paired ratios of the reducers' insertion and deletion phases to Inc
    # (descriptive: median, the same 95.9% interval, count above 1)
    phase = []
    for w, o in configs:
        for e in ("trace_pivot",) + EXPLICIT:
            for ph, col in (("ins", "ins_phase_ms"), ("del", "del_phase_ms")):
                xs = [float(t[w, o, e][r][col]) / float(t[w, o, "trace"][r][col])
                      for r in reps]
                lo, hi, cov = median_ci(xs)
                phase.append(dict(workload=w, row_order=o, engine=e, phase=ph,
                                  n=len(xs), median=st.median(xs), ci_lo=lo,
                                  ci_hi=hi, n_above=sum(x > 1 for x in xs),
                                  min=min(xs), max=max(xs)))
    keys = list(phase[0])
    with open(RES / "e6_phase_r5.csv", "w", newline="") as f:
        w_ = csv.DictWriter(f, keys)
        w_.writeheader()
        for r in phase:
            w_.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v)
                         for k, v in r.items()})

    # ---------------------------------------------------- text report
    L = []
    L.append(f"machine: {env.get('platform')}; python {env.get('python', '').split()[0]}; "
             f"pinned cpu {env.get('pinned_cpu')}; governor {env.get('scaling_governor')}; "
             f"max freq {env.get('cpuinfo_max_freq')}")
    L.append(f"threads: {env.get('threads')}; reps {env.get('reps')}; seed {env.get('seed')}; "
             f"started {env.get('started')}; finished {env.get('finished')}; "
             f"load at start {env.get('loadavg')}, at end {env.get('loadavg_end')}")
    cwall = [float(r["pass_cpu_s"]) / float(r["pass_wall_s"]) for r in rows]
    L.append(f"passes {len(rows)}; process CPU / wall: min {min(cwall):.4f}, "
             f"median {st.median(cwall):.4f}; passes below 0.95: "
             f"{sum(c < 0.95 for c in cwall)}")
    L.append("")
    L.append("step time, ms: median [q1, q3] (IQR / median)")
    for w, o in configs:
        L.append(f"{w} {o}")
        for r in out:
            if r["workload"] == w and r["row_order"] == o:
                L.append(f"  {NAMES[r['engine']]:18s} {r['steps_median']:10.2f} "
                         f"[{r['steps_q1']:.2f}, {r['steps_q3']:.2f}] "
                         f"({100 * r['steps_iqr_rel']:.1f}%)  init {r['init_median']:.2f} "
                         f"del {r['del_median']:.2f} ins {r['ins_median']:.2f} "
                         f"cpu/wall min {r['cpu_wall_min']:.3f}")
    L.append("")
    L.append("paired ratios, median [95.9% interval], above/below 1, Holm p, resolved")
    for r in rat:
        L.append(f"  {r['workload']:10s} {r['row_order']:8s} {r['num']:13s}/{r['den']:11s} "
                 f"{r['median']:7.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                 f"{r['n_above']:2d}/{r['n_below']:2d} p_holm {r['p_holm']:.2g} "
                 f"{'resolved' if r['resolved'] else 'unresolved'}")
    L.append("")
    L.append("phase ratios to Inc, median [95.9% interval], reps above 1, min to max")
    for r in phase:
        L.append(f"  {r['workload']:10s} {r['row_order']:8s} {r['engine']:12s} {r['phase']} "
                 f"{r['median']:7.3f} [{r['ci_lo']:.3f}, {r['ci_hi']:.3f}] "
                 f"{r['n_above']:2d}/{r['n']} {r['min']:.3f} to {r['max']:.3f}")
    if srows:
        L.append("")
        L.append("star and path: delete ms median [q1, q3]")
        for r in srows:
            L.append(f"  {r['family']} n={r['n']:5d} {NAMES[r['engine']]:18s} "
                     f"{r['delete_median']:10.3f} [{r['delete_q1']:.3f}, {r['delete_q3']:.3f}] "
                     f"dep {r['dep_before']:>9s} reset {r['reset_columns']:>5s} "
                     f"add {r['additions']:>7s} peak {float(r['peak_MB']):.1f} MB")
    (RES / "e6_stats_r5.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def _num(x, nd=None):
    """LaTeX number with thin thousands separators."""
    x = float(x)
    if nd is None:
        nd = 0 if abs(x) >= 100 else (1 if abs(x) >= 10 else 2)
    t = f"{x:,.{nd}f}".replace(",", "{,}")
    return f"${t}$"


def latex_tables():
    """Rows for the appendix tables (one per row order) and the paired
    ratio table, written to e6_tables_r5.tex for pasting."""
    rows = list(csv.DictReader(open(RES / "e6_stats_r5.csv")))
    rat = list(csv.DictReader(open(RES / "e6_ratios_r5.csv")))
    lab = {"p3": r"Ports-$S^2$", "gyre_thin": "Flow, thin",
           "gyre_split": "Flow, split", "gyre_loop": "Flow, loop",
           "p2": "Growth"}
    eng = {"trace": "trace, id (Inc)", "trace_pivot": "trace, pivot",
           "vclosure": "closure rule", "vreset": "algebraic",
           "sirup": "SiRUP"}
    out = []
    for order in ("default", "recency"):
        out.append(f"% ---- representation table, {order} ids")
        for w in STREAMS:
            first = True
            for e in ENGINES:
                r = next(x for x in rows if x["workload"] == w and
                         x["row_order"] == order and x["engine"] == e)
                cells = [lab[w] if first else "", eng[e],
                         _num(r["rebuilt"], 0), _num(r["additions"], 0),
                         _num(float(r["work_cells"]) / 1e3),
                         _num(float(r["storage"]) / 1e3),
                         _num(r["peak_MB"]), _num(r["init_median"]),
                         _num(r["steps_median"]),
                         _num(100 * float(r["steps_iqr_rel"]), 1),
                         _num(r["del_median"]), _num(r["ins_median"])]
                out.append(" & ".join(cells) + r" \\")
                first = False
            if w != STREAMS[-1]:
                out.append(r"\midrule")
    out.append("% ---- paired ratios")
    for w in STREAMS:
        for order in ("default", "recency"):
            line = [lab[w] if order == "default" else "", order]
            for num, den in (("best_explicit", "best_trace"),
                             ("vclosure", "trace_pivot"),
                             ("vreset", "vclosure"), ("sirup", "vreset")):
                r = next(x for x in rat if x["workload"] == w and
                         x["row_order"] == order and x["num"] == num and
                         x["den"] == den)
                m, lo, hi = (float(r[k]) for k in ("median", "ci_lo", "ci_hi"))
                mark = "" if int(r["resolved"]) else r"$^{\circ}$"
                line.append(f"${m:.2f}$ [${lo:.2f}$, ${hi:.2f}$]{mark}")
            out.append(" & ".join(line) + r" \\")
    (RES / "e6_tables_r5.tex").write_text("\n".join(out) + "\n")
    print(f"wrote {RES / 'e6_tables_r5.tex'}")


if __name__ == "__main__":
    import sys
    main()
    if "--latex" in sys.argv:
        latex_tables()
