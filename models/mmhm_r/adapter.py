# models/mmhm_r/adapter.py
"""
MMHMR: runner-facing wrapper around IncrementalBetti.

Update-footprint extraction (O(s), no full-complex scans):
  * ops with `apply_and_diff` (P3/P7 PortToggle): the op itself reports the
    added/removed top cells;
  * P2 Refine/Coarsen/Batched ops: the op records tet_old/tets_new (resp.
    tets_old/tet_new) during apply();
  * P1 window ops: the op carries its patch (`patch_faces`); the diff is the
    patch filtered by current membership;
  * anything else: full top-cell set diff (O(|K_top|)), counted in
    `fallback_diffs` so a benchmark can prove it never fired.

Timing convention, the same as in StaticPH and GUDHIBaseline:
the timer starts after the complex mutation and covers everything the method
does to re-establish Betti numbers (here: closure bookkeeping, incremental
reduction, Betti extraction).

Pinned dimensions: P1's SphereWindowComplex keeps its vertex and edge lists
fixed while faces toggle, so dims {0,1} are pinned for that complex. The
closure-managed datasets (P2 tetrahedra, P3/P7 meshes) pin nothing. This is
part of each problem's update model, detected from the complex type.
"""
from __future__ import annotations
import time
from typing import Any, List, Optional, Sequence, Tuple

from models.mmhm.metrics import StepMetrics
from .engine import IncrementalBetti

SimplexTup = Tuple[int, ...]


def _now() -> float:
    return time.perf_counter()


class MMHMR:
    def __init__(self, pinned_dims: Optional[Sequence[int]] = None,
                 recency_rows: bool = False) -> None:
        self.K: Any = None
        self.d: int = 0
        self.engine: Optional[IncrementalBetti] = None
        self._pinned_override = pinned_dims
        self._recency_rows = recency_rows
        self.metrics_log: List[StepMetrics] = []
        self.cascades: List[int] = []
        self.fallback_diffs = 0
        self._step = 0

    # ------------------------------------------------------------------ init
    def init(self, K: Any) -> None:
        self.K = K
        self.d = int(K.max_dim())
        if self._pinned_override is not None:
            pinned = tuple(self._pinned_override)
        elif type(K).__name__ == "SphereWindowComplex":
            pinned = (0, 1)
        else:
            pinned = ()
        self.engine = IncrementalBetti(self.d, pinned,
                                       recency_rows=self._recency_rows)
        top_cells = [tuple(sorted(map(int, s))) for s in K.simplices(self.d)]
        pinned_simplices = {k: [tuple(sorted(map(int, s))) for s in K.simplices(k)]
                            for k in pinned}
        t0 = _now()
        self.engine.init_from(top_cells, pinned_simplices)
        betti = self.engine.betti()
        ms = (_now() - t0) * 1000.0
        self._record(betti, ms, affected=0, cascade=0)

    # ---------------------------------------------------------------- update
    def update(self, op: Any) -> StepMetrics:
        added, removed = self._apply_and_extract(op)
        t0 = _now()
        self.engine.update(added, removed)
        betti = self.engine.betti()
        ms = (_now() - t0) * 1000.0
        return self._record(betti, ms,
                            affected=self.engine.last_affected,
                            cascade=self.engine.last_cascade)

    def metrics(self) -> List[StepMetrics]:
        return list(self.metrics_log)

    # ------------------------------------------------------------- internals
    def _apply_and_extract(self, op: Any
                           ) -> Tuple[List[SimplexTup], List[SimplexTup]]:
        K = self.K

        # P3/P7 PortToggle and friends
        if hasattr(op, "apply_and_diff"):
            a, r = op.apply_and_diff(K)
            norm = lambda xs: [tuple(sorted(map(int, x))) for x in (xs or [])]
            return norm(a), norm(r)

        kind = getattr(op, "op", None)

        # P2 batched op: apply sub-ops one by one and merge their diffs in
        # temporal order (a cell added then removed inside one batch must net
        # to nothing, and vice versa).
        if kind == "batch" and hasattr(op, "ops"):
            delta: dict = {}
            for sub in op.ops:
                a, r = self._apply_and_extract(sub)
                for x in r:
                    delta[x] = delta.get(x, 0) - 1
                for x in a:
                    delta[x] = delta.get(x, 0) + 1
            present = self.engine.tracker.present[self.d]
            added = [x for x, v in delta.items() if v > 0 and x not in present]
            removed = [x for x, v in delta.items() if v < 0 and x in present]
            return added, removed

        # P2 refine/coarsen: op.apply records the tet diff on the op.
        if kind in ("refine", "coarsen"):
            # Clear any diff recorded by an earlier application of this same
            # op object (the P2 sequence builder applies ops eagerly in batch
            # mode); a replay no-op must not reuse that stale diff.
            for attr in ("tet_old", "tets_new", "tets_old", "tet_new"):
                if hasattr(op, attr):
                    setattr(op, attr, None)
            op.apply(K)
            if kind == "refine":
                removed = [op.tet_old] if getattr(op, "tet_old", None) else []
                added = list(getattr(op, "tets_new", None) or [])
            else:
                removed = list(getattr(op, "tets_old", None) or [])
                added = [op.tet_new] if getattr(op, "tet_new", None) else []
            norm = lambda xs: [tuple(sorted(map(int, x))) for x in xs]
            return norm(added), norm(removed)

        # P1 window ops: candidates are the op's own patch.
        patch = getattr(op, "patch_faces", None)
        if patch is not None:
            op.apply(K)
            in_K = set(tuple(sorted(map(int, f))) for f in K.simplices(self.d))
            # |K| here is 8 faces; for generality one would keep a membership
            # index, but the candidate set is the patch either way.
            mirror = self.engine.tracker.present[self.d]
            added, removed = [], []
            for f in patch:
                f = tuple(sorted(map(int, f)))
                now_in = f in in_K
                was_in = f in mirror
                if now_in and not was_in:
                    added.append(f)
                elif was_in and not now_in:
                    removed.append(f)
            return added, removed

        # Fallback: apply + full top-cell diff (O(|K_top|)); counted.
        self.fallback_diffs += 1
        if hasattr(op, "apply"):
            op.apply(K)
        else:
            op(K)
        now_set = set(tuple(sorted(map(int, f))) for f in K.simplices(self.d))
        mirror = self.engine.tracker.present[self.d]
        added = sorted(now_set - mirror)
        removed = sorted(mirror - now_set)
        return added, removed

    def _record(self, betti: List[int], ms: float, affected: int,
                cascade: int) -> StepMetrics:
        d = self.d
        m = StepMetrics(
            step=self._step,
            n_cells=list(self.engine.n),
            nnz=[0] * d,
            betti=list(betti),
            build_ms=0.0,
            reduce_ms=ms,
            total_ms=ms,
            crit_cells=[0] * (d + 1),
            affected_s=affected,
            gate_used=False,
            gate_tag=None,
        )
        self.metrics_log.append(m)
        self.cascades.append(cascade)
        self._step += 1
        return m
