# models/mmhm_r/engine_v.py
"""
Explicit-V reducers: the same online Z2 column reduction as engine.py, but
each live column stores its operations vector V_j explicitly, so that

    R_j = XOR of O_c over c in V_j          (R = M V over the live columns),

instead of the factored trace U_j of engine.py. A reverse index
vrow[c] = {j : c in V_j} finds the columns whose combination involves a
given original column. Used in the comparison of dependency representations
(experiments/e6_dependency.py).

Insertion is the same in every mode: reduce O_j against the current pivots,
V_j = e_j XOR (V_p over the columns p added).

Deletion of a column set D, by mode:

  'reset'     reset the algebraically dependent survivors
              B(D) = {j not in D : V_j meets D} to their original columns and
              re-reduce them; keep every other column as stored. Sound when
              they are re-reduced in decreasing order of their previous
              pivots (order='pivot', the default): then no pivot moves
              down and V stays unit triangular in pivot order (proof in
              the paper). NOT sound in id order (order='id'): check C22
              of experiments/theory_checks.py replays a 14-operation
              history that ends with a wrong rank.

  'vclosure'  reset the closure B*(D): the survivors from which D is
              reachable in the support graph j -> c (c in V_j), i.e. B(D)
              closed under "V_q meets the reset set". Sound for every
              rebuild order: the kept columns form a closed unit
              triangular block.

  'sirup'     the removal update of Giunti and Lazovskis (SiRUP, their
              Algorithm 2), applied to the deleted columns one at a time,
              with columns ordered by insertion time (insertions append).
              No column is re-reduced; every affected column receives one
              column addition. Removed rows need no treatment, as in
              engine.py.

Counters (cumulative, integer increments):
  n_xors       column additions applied to R (each one also applied to V)
  n_xor_cells  support-weighted R additions, sum of |R_p| per addition
  n_vcells     support-weighted V additions, sum of |V_p| per addition
  n_vrow       reverse-index updates (insert or delete of one (c, j) pair)
  n_edges      reverse-index entries scanned to find affected columns
"""
from __future__ import annotations
from typing import Dict, FrozenSet, Iterable, List, Set, Tuple

MODES = ("reset", "vclosure", "sirup")


class Z2ExplicitVReducer:
    __slots__ = ("mode", "order", "orig", "red", "vec", "vrow",
                 "pivot_of_col", "col_of_pivot", "ins_time", "_clock",
                 "last_cascade", "last_touched",
                 "n_xors", "n_xor_cells", "n_vcells", "n_vrow", "n_edges")

    def __init__(self, mode: str = "reset", order: str = "pivot") -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if order not in ("pivot", "id"):
            raise ValueError("order must be 'pivot' or 'id'")
        self.mode = mode
        self.order = order
        self.orig: Dict[int, FrozenSet[int]] = {}
        self.red: Dict[int, Set[int]] = {}
        self.vec: Dict[int, Set[int]] = {}
        self.vrow: Dict[int, Set[int]] = {}
        self.pivot_of_col: Dict[int, int] = {}
        self.col_of_pivot: Dict[int, int] = {}
        self.ins_time: Dict[int, int] = {}
        self._clock = 0
        self.last_cascade = 0   # |D| + survivors reset or modified
        self.last_touched = 0   # survivors reset or modified
        self.n_xors = 0
        self.n_xor_cells = 0
        self.n_vcells = 0
        self.n_vrow = 0
        self.n_edges = 0

    # -- queries ---------------------------------------------------------
    @property
    def rank(self) -> int:
        return len(self.col_of_pivot)

    @property
    def n_cols(self) -> int:
        return len(self.orig)

    def state_size(self) -> Tuple[int, int, int]:
        """(reduced nonzeros, original nonzeros, nonzeros of V). O(matrix);
        diagnostic use only."""
        return (sum(len(s) for s in self.red.values()),
                sum(len(s) for s in self.orig.values()),
                sum(len(v) for v in self.vec.values()))

    # -- internals -------------------------------------------------------
    def _install_vec(self, j: int, v: Set[int]) -> None:
        self.vec[j] = v
        vrow = self.vrow
        for c in v:
            vrow.setdefault(c, set()).add(j)
        self.n_vrow += len(v)

    def _drop_vec(self, j: int) -> None:
        vrow = self.vrow
        v = self.vec.pop(j)
        for c in v:
            s = vrow.get(c)
            if s is not None:
                s.discard(j)
                if not s:
                    del vrow[c]
        self.n_vrow += len(v)

    def _reduce_and_install(self, j: int) -> None:
        s: Set[int] = set(self.orig[j])
        v: Set[int] = {j}
        col_of_pivot = self.col_of_pivot
        red, vec = self.red, self.vec
        while s:
            i = max(s)
            p = col_of_pivot.get(i)
            if p is None:
                col_of_pivot[i] = j
                self.pivot_of_col[j] = i
                break
            rp = red[p]
            s ^= rp
            vp = vec[p]
            v ^= vp
            self.n_xors += 1
            self.n_xor_cells += len(rp)
            self.n_vcells += len(vp)
        red[j] = s
        self._install_vec(j, v)

    def _release(self, j: int) -> None:
        i = self.pivot_of_col.pop(j, None)
        if i is not None and self.col_of_pivot.get(i) == j:
            del self.col_of_pivot[i]

    # -- mutations -------------------------------------------------------
    def add_column(self, j: int, rows: Iterable[int]) -> None:
        if j in self.orig:
            raise KeyError(f"column {j} already present")
        self.orig[j] = frozenset(rows)
        self.ins_time[j] = self._clock
        self._clock += 1
        self._reduce_and_install(j)
        self.last_cascade = 1
        self.last_touched = 0

    def remove_columns(self, cols: Iterable[int]) -> None:
        D = [j for j in cols if j in self.orig]
        if not D:
            self.last_cascade = 0
            self.last_touched = 0
            return
        if self.mode == "sirup":
            self._remove_sirup(D)
        else:
            self._remove_reset(D)

    def _affected(self, D: List[int]) -> Set[int]:
        """B(D) for 'reset', B*(D) for 'vclosure' (both exclude D)."""
        vrow = self.vrow
        Dset = set(D)
        if self.mode == "reset":
            out: Set[int] = set()
            for d in D:
                r = vrow.get(d)
                if r:
                    self.n_edges += len(r)
                    out |= r
            return out - Dset
        seen = set(Dset)
        stack = list(D)
        while stack:
            c = stack.pop()
            for q in vrow.get(c, ()):
                self.n_edges += 1
                if q not in seen:
                    seen.add(q)
                    stack.append(q)
        return seen - Dset

    def _remove_reset(self, D: List[int]) -> None:
        B = self._affected(D)
        if self.order == "pivot":
            # decreasing previous pivot, unpivoted columns last, then id
            piv = self.pivot_of_col
            key = {j: (-piv.get(j, -1), j) for j in B}
            rebuild = sorted(B, key=key.__getitem__)
        else:
            rebuild = sorted(B)
        for j in B:
            self._release(j)
            self._drop_vec(j)
            del self.red[j]
        for d in D:
            self._release(d)
            self._drop_vec(d)
            del self.red[d]
            del self.orig[d]
            del self.ins_time[d]
        for d in D:  # no live V mentions a deleted column any more
            assert d not in self.vrow, "deleted column still referenced"
        for j in rebuild:
            self.ins_time[j] = self._clock
            self._clock += 1
            self._reduce_and_install(j)
        self.last_touched = len(B)
        self.last_cascade = len(D) + len(B)

    def _remove_sirup(self, D: List[int]) -> None:
        """SiRUP (Giunti and Lazovskis, Algorithm 2), one deleted column at a
        time, latest-inserted first. Pivot convention as theirs: the pivot of
        a zero column is -1, below every row id."""
        touched: Set[int] = set()
        red, vec, vrow = self.red, self.vec, self.vrow
        t = self.ins_time
        Dleft = set(D)
        for j in sorted(D, key=lambda c: -t[c]):
            Dleft.discard(j)
            Aset = vrow.get(j, set()) - {j}
            self.n_edges += len(Aset) + 1
            A = sorted(Aset, key=lambda c: t[c])

            def piv(c: int) -> int:
                s = red[c]
                return max(s) if s else -1

            # B: j, then the records of A in increasing column order whose
            # pivot is strictly smaller (higher row) than every earlier one.
            Bl = [j]
            Bp = [piv(j)]
            pv = {}
            for a in A:
                pa = piv(a)
                pv[a] = pa
                if pa < Bp[-1]:
                    Bl.append(a)
                    Bp.append(pa)
            pos = {b: k for k, b in enumerate(Bl)}
            # additions, A in decreasing column order; every summand is an
            # unmodified column (it precedes the target in the order)
            plan = []
            for a in reversed(A):
                pa = pv[a]
                # smallest k with Bp[k] <= pa; Bp is strictly decreasing
                lo, hi = 0, len(Bp) - 1
                while lo < hi:
                    mid = (lo + hi) // 2
                    if Bp[mid] <= pa:
                        hi = mid
                    else:
                        lo = mid + 1
                k = lo
                if Bl[k] == a:
                    k -= 1
                plan.append((a, Bl[k]))
            # apply: release the pivots of everything that changes, then add
            for a, _ in plan:
                self._release(a)
            self._release(j)
            for a, b in plan:
                rb = red[b]
                red[a] ^= rb
                self.n_xors += 1
                self.n_xor_cells += len(rb)
                vb = vec[b]
                va = vec[a]
                for c in vb:  # V_a ^= V_b with reverse-index upkeep
                    if c in va:
                        va.discard(c)
                        s = vrow[c]
                        s.discard(a)
                        if not s:
                            del vrow[c]
                    else:
                        va.add(c)
                        vrow.setdefault(c, set()).add(a)
                self.n_vcells += len(vb)
                self.n_vrow += len(vb)
                touched.add(a)
            for a, _ in plan:
                s = red[a]
                if s:
                    i = max(s)
                    assert i not in self.col_of_pivot, "SiRUP left a pivot clash"
                    self.col_of_pivot[i] = a
                    self.pivot_of_col[a] = i
            assert vrow.get(j) == {j}, "row of the removed column not cleared"
            self._drop_vec(j)
            del red[j]
            del self.orig[j]
            del t[j]
        touched -= set(D)
        # survivors that received an addition (a deleted column can receive
        # one before its own removal; it is not counted)
        self.last_touched = len(touched - set(D))
        self.last_cascade = len(D) + self.last_touched

    # -- verification helper (test use only; O(matrix)) -------------------
    def check_invariants(self) -> None:
        live_rows: Set[int] = set()
        for s in self.orig.values():
            live_rows |= s
        for j in self.orig:
            acc: Set[int] = set()
            for c in self.vec[j]:
                if c not in self.orig:
                    raise AssertionError(f"V_{j} mentions dead column {c}")
                acc ^= self.orig[c]
            if acc != self.red[j]:
                raise AssertionError(f"R_{j} != M V_{j}")
            if self.red[j] and not self.red[j] <= live_rows:
                raise AssertionError(f"R_{j} mentions a dead row")
            if bool(self.red[j]) != (j in self.pivot_of_col):
                raise AssertionError(f"column {j}: pivoted iff nonzero fails")
        for i, j in self.col_of_pivot.items():
            if self.pivot_of_col.get(j) != i or max(self.red[j]) != i:
                raise AssertionError("pivot maps inconsistent")
        for c, users in self.vrow.items():
            for j in users:
                if c not in self.vec.get(j, ()):
                    raise AssertionError("reverse index out of date")
