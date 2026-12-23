# experiments/e5_steptypes.py
"""E5 by step type: the online comparison of Inc with Dionysus 2 zigzag
persistence (experiments/e5_zigzag_online.py) regrouped by what each step
does to the complex.

Step type, from the stream at the simplex level (closure of the named top
cells, all dimensions): 'ins' (only insertions), 'del' (only deletions),
'mixed' (both), 'empty' (no simplex changes). For an empty step zigzag
has no event: its step boundary is the same event as the previous step's,
so its latency in the stamped mode is 0 by construction, and Inc pays only
the tracker bookkeeping and the Betti extraction.

Latency per step: Inc = engine.update + betti(); zigzag = 'stamped' mode
(time between consecutive step boundaries in the per-event callback).
The zigzag Betti read-out ('query' mode, q_ms) is reported separately and
is not part of either latency. Per step, the median over the three
repetitions is used.

  python -m experiments.e5_steptypes            # table from the CSVs
  python -m experiments.e5_steptypes --sched    # time schedule construction
                                                # (machine with dionysus)
Output: results/REDO_bench/e5_steptypes.csv (and e5_sched.csv).
"""
from __future__ import annotations
import csv
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from models.mmhm_r.engine import ClosureTracker
from experiments.e5_zigzag_dionysus import load_stream

RES = Path(__file__).resolve().parents[1] / "results" / "REDO_bench"
STREAMS = ["p3_stream", "e4_stream_thin", "e4_stream_split", "e4_stream_loop"]
TYPES = ["ins", "del", "mixed", "empty"]


def step_types(stream):
    tr = ClosureTracker(stream["top_dim"], tuple(stream["pinned"]))
    for k, sims in stream["pinned"].items():
        tr.pin(k, sims)
    tr.apply(stream["initial"], [])
    out = []
    for a, r in stream["steps"]:
        add, rem = tr.apply(a, r)
        na = sum(len(x) for x in add)
        nr = sum(len(x) for x in rem)
        out.append("empty" if not (na or nr) else "ins" if not nr
                   else "del" if not na else "mixed")
    return out


def table():
    rows = []
    for name in STREAMS:
        stream = load_stream(RES / f"{name}.json.gz")
        kinds = step_types(stream)
        with open(RES / f"e5_online_persteps_{name}.csv", newline="") as f:
            data = list(csv.DictReader(f))
        assert len(data) == len(kinds)
        med = lambda d, pre: st.median(float(d[f"{pre}_rep{r}"]) for r in range(3))
        inc = [med(d, "inc") for d in data]
        zz = [med(d, "zz_stamped") for d in data]
        q = [med(d, "zz_query_ms") for d in data]
        for t in TYPES + ["all"]:
            idx = [i for i, k in enumerate(kinds) if t == "all" or k == t]
            if not idx:
                rows.append([name, t, 0] + [""] * 7)
                continue
            mi = st.mean(inc[i] for i in idx)
            mz = st.mean(zz[i] for i in idx)
            wins = sum(1 for i in idx if inc[i] < zz[i])
            # six decimals, so the paper's table rounds each value once
            rows.append([name, t, len(idx), round(mi, 6), round(mz, 6),
                         round(mz / mi, 4) if mi > 0 else "",
                         round(st.median(inc[i] for i in idx), 6),
                         round(st.median(zz[i] for i in idx), 6), wins,
                         round(st.mean(q[i] for i in idx), 6)])
    out = RES / "e5_steptypes.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "type", "steps", "inc_mean_ms", "zz_mean_ms",
                    "ratio_zz_over_inc", "inc_median_ms", "zz_median_ms",
                    "inc_faster_steps", "zz_query_mean_ms"])
        w.writerows(rows)
    for r in rows:
        print(*r, sep="\t")
    print(f"-> {out.name}")


def sched(reps=3):
    """Untimed-in-the-comparison costs, timed here: building the zigzag
    schedule and the Dionysus filtration from the stream."""
    from experiments.e5_zigzag_online import _prep
    rows = []
    for name in STREAMS:
        stream = load_stream(RES / f"{name}.json.gz")
        for rep in range(reps):
            t0 = time.perf_counter()
            r = _prep(stream)
            rows.append([name, rep, round((time.perf_counter() - t0) * 1e3, 3),
                         round(r[4], 3), r[6], r[5]])
            print(*rows[-1], flush=True)
    with open(RES / "e5_sched.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "rep", "prep_ms", "sched_ms", "events",
                    "init_events"])
        w.writerows(rows)


if __name__ == "__main__":
    if "--sched" in sys.argv:
        sched()
    else:
        table()
