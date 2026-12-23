# experiments/e4_exposure.py
"""Exposure terms on the double-gyre streams (untimed).

At every step of the three flow regimes (results/REDO_bench/
e4_stream_*.json.gz, the streams of e4_application.py) the trace engine
records, for each removal event (one per dimension with deleted columns),
the exposed columns X(D, W_act) and kappa, Gamma, Delta of the exposure
decomposition, with W_act the rows the update removes. Per step it writes
the sums together with the edit size and the reset survivors, and the
phase window of the flow period: 'A' when t mod 5 < 2.5 (the first half
of each half period of the forcing sin(omega t), omega = 2 pi/10), 'B'
otherwise.

Output: results/REDO_bench/e4_exposure_<regime>_<order>.csv
  python -m experiments.e4_exposure
"""
from __future__ import annotations
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.e6_dependency import load_stream, RES, Betti
from experiments.theory_checks import _decomp_terms

DT = 0.05            # time step of e4_application.py


class Audited(Betti):
    """Betti with the trace engine; before each removal event, the exposure
    terms of that event are computed on the state before the deletion."""

    def _feed(self, added, removed, count_pinned):
        rec = [0, 0, 0, 0]
        for k in range(1, self.d + 1):
            if removed[k]:
                red = self.reducers[k]
                D = [self._id_of[k][s] for s in removed[k]]
                Dset = set(D)
                rows = set()
                for d in D:
                    rows |= red.orig[d]
                W = {self._id_of[k - 1][s] for s in removed[k - 1]} & rows
                tm = _decomp_terms(red, D, W)
                assert len(tm["X"]) == tm["kappa"] + tm["Gamma"] + tm["Delta"]
                assert all(not (red.orig[j] & W) for j in red.orig
                           if j not in Dset)          # W is admissible
                for i, v in enumerate((len(tm["X"]), tm["kappa"],
                                       tm["Gamma"], tm["Delta"])):
                    rec[i] += v
        self.rec = rec
        super()._feed(added, removed, count_pinned)


def run(tag, recency):
    s = load_stream(RES / f"e4_stream_{tag}.json.gz")
    e = Audited(s["top_dim"], tuple(s["pinned"]), recency)
    e.init_from(s["initial"], s["pinned"] or None)
    rows = []
    for i, (a, r) in enumerate(s["steps"]):
        e.update(a, r)
        t = round(DT * (i + 1), 2)
        win = "A" if (t % 5.0) < 2.5 - 1e-9 else "B"
        edit = e.last_cascade - e.last_reset
        rows.append([i + 1, t, win, edit, e.last_reset] + e.rec)
    order = "recency" if recency else "default"
    out = RES / f"e4_exposure_{tag}_{order}.csv"
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "t", "window", "edit", "reset", "exposed",
                    "kappa", "gamma", "delta"])
        w.writerows(rows)
    for win in "AB":
        sel = [x for x in rows if x[2] == win]
        tot = [sum(x[j] for x in sel) for j in range(3, 9)]
        print(f"{tag:6s} {order:8s} window {win}: steps {len(sel):3d} edit "
              f"{tot[0]:6d} reset {tot[1]:5d} exposed {tot[2]:5d} kappa "
              f"{tot[3]:3d} Gamma {tot[4]:4d} Delta {tot[5]:4d}")
    return out


if __name__ == "__main__":
    for tag in ("thin", "split", "loop"):
        for rec in (False, True):
            run(tag, rec)
