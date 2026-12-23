# models/gudhi_baseline.py
"""
GUDHI-based baseline for plain (non-persistent) homology of a simplicial complex.

GUDHI [https://gudhi.inria.fr/] is the de-facto C++/Python library for
persistent homology. We use it here as an external baseline that follows the
protocol of the Static baseline with an optimized C++ reduction.

Per-update protocol (the same as StaticPH):
  1. Apply the update to K (in-place).
  2. Build a fresh gudhi.SimplexTree from K.
  3. Run persistence (required by GUDHI before reading Betti numbers).
  4. Read Betti numbers and record metrics.

This is *not* an incremental GUDHI approach (which would update a single
SimplexTree across steps); that would be a different baseline ("incremental
SimplexTree") and is not what GUDHI is canonically used for in the
literature. Comparing against full-snapshot GUDHI per step measures
exactly the "use a C++ PH library as a static black box" workflow.

Install: pip install gudhi
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple
import time

try:
    import gudhi  # type: ignore
    GUDHI_AVAILABLE = True
except ImportError:
    GUDHI_AVAILABLE = False


def _now() -> float:
    return time.perf_counter()


@dataclass
class StepMetrics:
    step: int
    n_cells: List[int]
    nnz: List[int]
    betti: List[int]
    build_ms: float
    reduce_ms: float
    total_ms: float

    def as_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        for i, v in enumerate(self.n_cells):
            out[f"n{i}"] = v
        for k, v in enumerate(self.nnz, start=1):
            out[f"nnz_d{k}"] = v
        for i, v in enumerate(self.betti):
            out[f"beta{i}"] = v
        del out["n_cells"]
        del out["nnz"]
        del out["betti"]
        return out


class GUDHIBaseline:
    """External baseline using GUDHI's persistent-homology backend.

    Public API, as in StaticPH:
        algo = GUDHIBaseline()
        algo.init(K)
        for op in ops:
            metric = algo.update(op)
        algo.metrics()
    """

    def __init__(self, coeff_field: int = 2, max_dim: Optional[int] = None,
                 record_cycles: bool = False) -> None:
        if not GUDHI_AVAILABLE:
            raise ImportError(
                "gudhi is not installed. Install with: pip install gudhi"
            )
        if coeff_field != 2:
            raise NotImplementedError(
                "GUDHIBaseline currently uses Z_2 (homology_coeff_field=2)"
            )
        self.coeff_field = coeff_field
        self.max_dim_override = max_dim
        self.record_cycles = record_cycles

        self.K: Optional[Any] = None
        self.boundaries: List[Any] = []  # not used
        self.metrics_log: List[StepMetrics] = []
        self._step = 0

    def init(self, K: Any) -> None:
        self.K = K
        self._recompute_and_reduce()

    def update(self, operation: Any) -> StepMetrics:
        if self.K is None:
            raise RuntimeError("Call init(K) before update().")
        if callable(operation):
            operation(self.K)
        elif hasattr(operation, "apply"):
            operation.apply(self.K)
        else:
            raise TypeError("operation must be callable or have .apply(K)")
        return self._recompute_and_reduce()

    def metrics(self) -> List[StepMetrics]:
        return self.metrics_log

    # ----- internals -----
    def _max_dim(self) -> int:
        if self.max_dim_override is not None:
            return self.max_dim_override
        if hasattr(self.K, "max_dim"):
            try:
                return int(self.K.max_dim())
            except Exception:
                pass
        return 2  # safe default for our benchmarks

    def _build_simplex_tree(self) -> Tuple[Any, List[int]]:
        """Build a gudhi.SimplexTree from the current K, with filtration=0 on every simplex.

        Returns (tree, n_cells_per_dim).
        """
        d_max = self._max_dim()
        n_cells = [0] * (d_max + 1)
        st = gudhi.SimplexTree()

        if hasattr(self.K, "simplices"):
            for k in range(d_max + 1):
                try:
                    sims = list(self.K.simplices(k))
                except Exception:
                    sims = []
                for s in sims:
                    s_list = sorted(int(v) for v in s)
                    st.insert(s_list, filtration=0.0)
                    n_cells[k] += 1
        else:
            # fallback: enumerate from edges and faces if no simplices() method
            if hasattr(self.K, "n_vertices"):
                for v in range(int(self.K.n_vertices())):
                    st.insert([int(v)], filtration=0.0)
                    n_cells[0] += 1
            if hasattr(self.K, "edges"):
                for e in self.K.edges():
                    st.insert(sorted(int(v) for v in e), filtration=0.0)
                    if len(n_cells) > 1:
                        n_cells[1] += 1
            if hasattr(self.K, "faces"):
                for f in self.K.faces(2):
                    st.insert(sorted(int(v) for v in f), filtration=0.0)
                    if len(n_cells) > 2:
                        n_cells[2] += 1

        # Re-derive n_cells from the tree, in case insertions added missing faces
        st_n = [0] * (d_max + 1)
        for simplex, _ in st.get_simplices():
            dim = len(simplex) - 1
            if 0 <= dim <= d_max:
                st_n[dim] += 1
        return st, st_n

    def _recompute_and_reduce(self) -> StepMetrics:
        t0 = _now()
        st, n_cells = self._build_simplex_tree()
        t1 = _now()

        # GUDHI requires persistence() to be computed before betti_numbers().
        # min_persistence=-1 keeps all intervals (including those with zero length).
        # persistence_dim_max=True is required to compute top-dimensional homology
        # (e.g. β₂ on a 2-sphere); without it GUDHI silently skips the max dim.
        st.compute_persistence(homology_coeff_field=self.coeff_field,
                               min_persistence=-1,
                               persistence_dim_max=True)
        betti = st.betti_numbers()
        # Pad/truncate to match max_dim
        d_max = self._max_dim()
        while len(betti) < d_max + 1:
            betti.append(0)
        betti = betti[: d_max + 1]
        t2 = _now()

        # Approximate "nnz" as the number of boundary entries: each k-simplex
        # contributes (k+1) entries to ∂_k.
        nnz: List[int] = []
        for k in range(1, d_max + 1):
            nnz.append(n_cells[k] * (k + 1))

        m = StepMetrics(
            step=self._step,
            n_cells=n_cells,
            nnz=nnz,
            betti=[int(b) for b in betti],
            build_ms=(t1 - t0) * 1000.0,
            reduce_ms=(t2 - t1) * 1000.0,
            total_ms=(t2 - t0) * 1000.0,
        )
        self.metrics_log.append(m)
        self._step += 1
        return m
