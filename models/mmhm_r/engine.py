# models/mmhm_r/engine.py
"""
MMHM-R engine (Inc in the paper): incremental Betti numbers over Z2.

Design constraints:
  * No step scans the whole complex: no per-step full boundary rebuild, no
    full snapshots, no O(|K|) mask allocation.
  * The reported Betti numbers come FROM the incrementally maintained state.
  * Sound under column insertion AND deletion: every stored reduced column is
    a Z2-combination of ORIGINAL columns of the CURRENT matrix. Deleting or
    changing a column resets (and re-reduces) exactly the columns whose
    reduction chains involved it, found through explicit dependency edges.
  * No topological hints: connectivity and genus are never supplied.

Three layers:

  Z2IncrementalReducer: one boundary matrix ∂_k with stable integer row/col
      ids. Maintains a reduced "low" form with per-column dependency sets.
      rank is exact at all times.

  ClosureTracker: mirrors the complex as the closure of its top cells (plus
      optional pinned dimensions whose simplex set is fixed, e.g. P1's
      permanent 1-skeleton). Converts top-cell diffs into net per-dimension
      simplex add/remove events via reference counts, in O(s) per update.

  IncrementalBetti: glues the two, feeds simplex events into the per-dim
      reducers and reads beta_k = n_k - r_k - r_{k+1}.

Correctness argument for deletion: the reducer maintains, for every live
column j,
    red[j] = orig[j] XOR (XOR of red[p] for p in uses[j]),
so red[j] is a combination of original columns of live columns only, PROVIDED
every p in uses[j] is live and its own invariant holds. When a set D of
columns is deleted, every column whose dependency chain reaches D (transitive
closure of used_by starting from D) is reset to its original support and
re-reduced against the surviving pivots; the invariant is restored, hence
#pivots is the rank of the current matrix. A deleted row (a removed (k-1)-
simplex) can only occur in original supports of deleted columns (closure
property of simplicial complexes), so after the reset no stored support
mentions it.
"""
from __future__ import annotations
from itertools import combinations
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

SimplexTup = Tuple[int, ...]


class Z2IncrementalReducer:
    """Incremental Z2 column reduction with sound deletions.

    Rows and columns are arbitrary integer ids (stable across the run).
    """

    __slots__ = ("orig", "red", "uses", "used_by",
                 "pivot_of_col", "col_of_pivot", "last_cascade",
                 "n_xors", "n_edges", "n_xor_cells")

    def __init__(self) -> None:
        self.orig: Dict[int, FrozenSet[int]] = {}
        self.red: Dict[int, Set[int]] = {}
        self.uses: Dict[int, Set[int]] = {}
        self.used_by: Dict[int, Set[int]] = {}
        self.pivot_of_col: Dict[int, int] = {}
        self.col_of_pivot: Dict[int, int] = {}
        self.last_cascade: int = 0  # columns re-reduced by the last operation
        # cumulative mechanism counters (integer increments, negligible cost):
        self.n_xors: int = 0    # column additions performed in reductions
        self.n_edges: int = 0   # dependency edges traversed in dirty closures
        self.n_xor_cells: int = 0  # support-weighted additions: sum |R_p|

    # -- queries ---------------------------------------------------------
    @property
    def rank(self) -> int:
        return len(self.col_of_pivot)

    @property
    def n_cols(self) -> int:
        return len(self.orig)

    # -- internals -------------------------------------------------------
    def _reduce_and_install(self, j: int) -> None:
        """Reduce column j (from orig[j]) against current pivots, record its
        dependency set, and install its pivot if it survives."""
        s: Set[int] = set(self.orig[j])
        deps: Set[int] = set()
        col_of_pivot = self.col_of_pivot
        while s:
            i = max(s)
            p = col_of_pivot.get(i)
            if p is None:
                # claim pivot
                col_of_pivot[i] = j
                self.pivot_of_col[j] = i
                break
            s ^= self.red[p]
            deps.add(p)
            self.n_xors += 1
            self.n_xor_cells += len(self.red[p])
        self.red[j] = s
        self.uses[j] = deps
        for p in deps:
            self.used_by.setdefault(p, set()).add(j)

    def _unlink(self, j: int) -> None:
        """Remove column j's pivot claim and dependency edges (keep orig)."""
        i = self.pivot_of_col.pop(j, None)
        if i is not None and self.col_of_pivot.get(i) == j:
            del self.col_of_pivot[i]
        for p in self.uses.pop(j, ()):  # drop forward edges
            ub = self.used_by.get(p)
            if ub is not None:
                ub.discard(j)
                if not ub:
                    del self.used_by[p]
        self.red.pop(j, None)

    def _dirty_closure(self, seeds: Iterable[int]) -> Set[int]:
        """Transitive closure of `used_by` starting from seeds (inclusive)."""
        out: Set[int] = set()
        stack = [j for j in seeds]
        while stack:
            j = stack.pop()
            if j in out:
                continue
            out.add(j)
            for q in self.used_by.get(j, ()):  # columns that reduced with j
                self.n_edges += 1
                if q not in out:
                    stack.append(q)
        return out

    def state_size(self) -> Tuple[int, int, int]:
        """(reduced nonzeros, original nonzeros, dependency edges) of the
        live state. O(matrix); diagnostic use only, never in timed code."""
        nnz_red = sum(len(s) for s in self.red.values())
        nnz_orig = sum(len(s) for s in self.orig.values())
        n_deps = sum(len(u) for u in self.uses.values())
        return nnz_red, nnz_orig, n_deps

    # -- mutations -------------------------------------------------------
    def add_column(self, j: int, rows: Iterable[int]) -> None:
        if j in self.orig:
            raise KeyError(f"column {j} already present")
        self.orig[j] = frozenset(rows)
        self._reduce_and_install(j)
        self.last_cascade = 1

    def remove_columns(self, cols: Iterable[int]) -> None:
        cols = [j for j in cols if j in self.orig]
        if not cols:
            self.last_cascade = 0
            return
        dirty = self._dirty_closure(cols)
        removed = set(cols)
        # Unlink everything in the closure, then drop the removed columns.
        for j in dirty:
            self._unlink(j)
        for j in removed:
            del self.orig[j]
            # any used_by edges into j were cleared by survivors' _unlink;
            # remaining key would be empty anyway
            self.used_by.pop(j, None)
        # Re-insert survivors (order irrelevant for rank; keep id order for
        # determinism).
        survivors = sorted(dirty - removed)
        for j in survivors:
            self._reduce_and_install(j)
        self.last_cascade = len(dirty)

    # -- verification helper (test use only; O(matrix)) -------------------
    def check_invariants(self) -> None:
        live_rows: Set[int] = set()
        for j, s in self.orig.items():
            live_rows |= s
        for j in self.orig:
            # recompute red[j] from the stored dependency combination
            acc = set(self.orig[j])
            for p in self.uses.get(j, ()):  # direct deps only
                if p not in self.orig:
                    raise AssertionError(f"col {j} depends on dead col {p}")
                acc ^= self.red[p]
            if acc != self.red[j]:
                raise AssertionError(f"red[{j}] inconsistent with deps")
            if self.red[j] and not self.red[j] <= live_rows:
                raise AssertionError(f"red[{j}] mentions dead rows")
        for i, j in self.col_of_pivot.items():
            if self.pivot_of_col.get(j) != i:
                raise AssertionError("pivot maps inconsistent")
            if not self.red[j] or max(self.red[j]) != i:
                raise AssertionError("pivot is not the low of its column")


class ClosureTracker:
    """Mirror of the complex: closure of its top cells, plus pinned dims.

    pinned_dims: dimensions whose simplex set is FIXED for the whole run
    (e.g. P1's vertex and edge sets, which the dataset never mutates even
    when faces are removed). For every other dim k < top_dim the simplex set
    is exactly the k-faces of the current top cells.
    """

    def __init__(self, top_dim: int, pinned_dims: Sequence[int] = ()) -> None:
        self.top_dim = top_dim
        self.pinned = set(pinned_dims)
        self.refcount: List[Dict[SimplexTup, int]] = [dict() for _ in range(top_dim + 1)]
        self.present: List[Set[SimplexTup]] = [set() for _ in range(top_dim + 1)]

    @staticmethod
    def _subsimplices(cell: SimplexTup):
        """All faces of `cell` of every dim, including cell itself."""
        n = len(cell)
        for m in range(1, n + 1):
            for sub in combinations(cell, m):
                yield m - 1, sub

    def pin(self, k: int, simplices: Iterable[SimplexTup]) -> None:
        assert k in self.pinned
        for s in simplices:
            self.present[k].add(tuple(sorted(s)))

    def apply(self, added_cells: Sequence[SimplexTup],
              removed_cells: Sequence[SimplexTup]
              ) -> Tuple[List[List[SimplexTup]], List[List[SimplexTup]]]:
        """Apply top-cell diffs; return net per-dim (added, removed) simplex
        lists. O(s * 2^(top_dim+1))."""
        touched: List[Set[SimplexTup]] = [set() for _ in range(self.top_dim + 1)]
        before: List[Dict[SimplexTup, bool]] = [dict() for _ in range(self.top_dim + 1)]

        def note(k: int, s: SimplexTup) -> None:
            if s not in before[k]:
                before[k][s] = s in self.present[k]
            touched[k].add(s)

        for cell in removed_cells:
            cell = tuple(sorted(cell))
            for k, sub in self._subsimplices(cell):
                note(k, sub)
                rc = self.refcount[k]
                c = rc.get(sub, 0) - 1
                if c <= 0:
                    rc.pop(sub, None)
                    if k not in self.pinned:
                        self.present[k].discard(sub)
                else:
                    rc[sub] = c
        for cell in added_cells:
            cell = tuple(sorted(cell))
            for k, sub in self._subsimplices(cell):
                note(k, sub)
                rc = self.refcount[k]
                rc[sub] = rc.get(sub, 0) + 1
                if k not in self.pinned:
                    self.present[k].add(sub)

        added_out: List[List[SimplexTup]] = [[] for _ in range(self.top_dim + 1)]
        removed_out: List[List[SimplexTup]] = [[] for _ in range(self.top_dim + 1)]
        for k in range(self.top_dim + 1):
            for s in touched[k]:
                was = before[k][s]
                is_now = s in self.present[k]
                if is_now and not was:
                    added_out[k].append(s)
                elif was and not is_now:
                    removed_out[k].append(s)
        return added_out, removed_out


class IncrementalBetti:
    """Incremental Z2 Betti numbers of a simplicial complex of dim <= 3.

    init() enumerates the complex once (O(|K|)); every update() is O(s +
    cascade). Betti numbers are read from the maintained ranks:
        beta_k = n_k - r_k - r_{k+1},   r_0 = r_{d+1} = 0.
    """

    def __init__(self, top_dim: int, pinned_dims: Sequence[int] = (),
                 recency_rows: bool = False) -> None:
        self.d = top_dim
        self.tracker = ClosureTracker(top_dim, pinned_dims)
        self.reducers: List[Optional[Z2IncrementalReducer]] = [None] + [
            Z2IncrementalReducer() for _ in range(top_dim)
        ]  # reducers[k] holds ∂_k for k=1..d
        self._id_of: List[Dict[SimplexTup, int]] = [dict() for _ in range(top_dim + 1)]
        self._next_id = [0] * (top_dim + 1)
        self.n = [0] * (top_dim + 1)
        self.last_cascade = 0
        self.last_affected = 0
        # Recency row order: when a simplex leaves the
        # complex, forget its id, so a re-insertion gets a fresh, larger id.
        # A dropped id can appear in no live column (closure property), so
        # this costs nothing and restores condition R for toggled patches.
        self.recency_rows = recency_rows

    # -- ids ---------------------------------------------------------------
    def _gid(self, k: int, s: SimplexTup) -> int:
        m = self._id_of[k]
        g = m.get(s)
        if g is None:
            g = self._next_id[k]
            self._next_id[k] = g + 1
            m[s] = g
        return g

    # -- lifecycle ----------------------------------------------------------
    def init_from(self, top_cells: Iterable[SimplexTup],
                  pinned: Optional[Dict[int, Iterable[SimplexTup]]] = None) -> None:
        for k, sims in (pinned or {}).items():
            sims = [tuple(sorted(s)) for s in sims]
            self.tracker.pin(k, sims)
            self.n[k] += len(sims)
            if k >= 1:
                for s in sims:
                    self._add_simplex(k, s)
        added, removed = self.tracker.apply([tuple(sorted(c)) for c in top_cells], [])
        self._feed(added, removed, count_pinned=False)

    def update(self, added_cells: Sequence[SimplexTup],
               removed_cells: Sequence[SimplexTup]) -> None:
        added, removed = self.tracker.apply(added_cells, removed_cells)
        self._feed(added, removed, count_pinned=False)

    # -- internals -----------------------------------------------------------
    def _add_simplex(self, k: int, s: SimplexTup) -> None:
        if k == 0:
            return
        j = self._gid(k, s)
        rows = [self._gid(k - 1, tuple(s[:i] + s[i + 1:])) for i in range(len(s))]
        self.reducers[k].add_column(j, rows)

    def _feed(self, added: List[List[SimplexTup]], removed: List[List[SimplexTup]],
              count_pinned: bool) -> None:
        cascade = 0
        affected = 0
        # removals first, per dim (columns of reducer k)
        for k in range(1, self.d + 1):
            if removed[k]:
                ids = [self._id_of[k][s] for s in removed[k]]
                self.reducers[k].remove_columns(ids)
                cascade += self.reducers[k].last_cascade
        if self.recency_rows:
            for k in range(self.d + 1):
                m = self._id_of[k]
                for s in removed[k]:
                    m.pop(s, None)
        for k in range(self.d + 1):
            self.n[k] += len(added[k]) - len(removed[k])
            affected += len(added[k]) + len(removed[k])
        for k in range(1, self.d + 1):
            for s in added[k]:
                self._add_simplex(k, s)
                cascade += 1
        self.last_cascade = cascade
        self.last_affected = affected

    # -- results --------------------------------------------------------------
    def ranks(self) -> List[int]:
        return [0] + [self.reducers[k].rank for k in range(1, self.d + 1)]

    def betti(self) -> List[int]:
        r = self.ranks() + [0]
        return [self.n[k] - r[k] - r[k + 1] for k in range(self.d + 1)]
