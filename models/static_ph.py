# models/static_ph.py
"""
Static baseline over Z2: after every update, assemble the full boundary
matrices of the current complex (simplices in sorted order) and reduce them
from scratch. No shortcut, no topological hint.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Any, Dict, Iterable, List, Optional, Tuple
import time

from scipy.sparse import csr_matrix, coo_matrix, issparse

def _now() -> float:
    return time.perf_counter()

# ---------- Boundary assembly over Z2, simplices in sorted order ----------
def _canonical_simplices(K: Any, k: int) -> List[Tuple[int, ...]]:
    sims: List[Tuple[int, ...]] = []
    if hasattr(K, "simplices"):
        for s in K.simplices(k):
            sims.append(tuple(sorted(map(int, s))))
    elif k == 2 and hasattr(K, "faces") and callable(getattr(K, "faces")):
        for f in K.faces(2):
            sims.append(tuple(sorted(map(int, f))))
    elif k == 1 and hasattr(K, "edges") and callable(getattr(K, "edges")):
        for e in K.edges():
            sims.append(tuple(sorted(map(int, e))))
    elif k == 0 and hasattr(K, "n_vertices"):
        sims = [(i,) for i in range(int(K.n_vertices()))]
    return sorted(set(sims))

def _assemble_boundaries_full_canonical(K: Any) -> List[csr_matrix]:
    d = int(K.max_dim()) if hasattr(K, "max_dim") else 0
    boundaries: List[csr_matrix] = []
    S: Dict[int, List[Tuple[int, ...]]] = {}
    I: Dict[int, Dict[Tuple[int, ...], int]] = {}
    for k in range(0, d + 1):
        S[k] = _canonical_simplices(K, k)
        I[k] = {s: i for i, s in enumerate(S[k])}
    for k in range(1, d + 1):
        rows: List[int]; cols: List[int]; data: List[int]
        rows, cols, data = [], [], []
        col_sims = S[k]; face_index = I[k - 1]
        for j, sigma in enumerate(col_sims):
            m = len(sigma)
            for r in range(m):
                face = tuple(sigma[:r] + sigma[r + 1 :])
                i = face_index.get(face)
                if i is not None:
                    rows.append(i); cols.append(j); data.append(1)
        shape = (len(S[k - 1]), len(col_sims))
        if rows:
            M = coo_matrix((data, (rows, cols)), shape=shape)
            M.sum_duplicates(); M.data %= 2
            boundaries.append(M.tocsr())
        else:
            boundaries.append(csr_matrix(shape))
    return boundaries

# ---------- GF(2) rank (PH-style) ----------
def _rank_via_lowest_one_reduction(D: csr_matrix) -> int:
    if not issparse(D): D = csr_matrix(D)
    C = D.tocsc()
    n_cols = C.shape[1]
    cols: List[set] = []
    for j in range(n_cols):
        s, e = C.indptr[j], C.indptr[j + 1]
        cols.append(set(map(int, C.indices[s:e])))
    low_of: Dict[int, int] = {}
    for j in range(n_cols):
        col = cols[j]
        while col:
            i = max(col)
            if i in low_of:
                col ^= cols[low_of[i]]
            else:
                low_of[i] = j
                break
        cols[j] = col
    return len(low_of)

# ---------- Metrics ----------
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
        for i, v in enumerate(self.n_cells): out[f"n{i}"] = v
        for k, v in enumerate(self.nnz, start=1): out[f"nnz_d{k}"] = v
        for i, v in enumerate(self.betti): out[f"beta{i}"] = v
        del out["n_cells"]; del out["nnz"]; del out["betti"]
        return out

# ---------- Baseline ----------
class StaticPH:
    """Static baseline: Z2, sorted simplices, recomputation at every update."""
    def __init__(self, coeff: str = "Z2", use_builder: bool = True) -> None:
        if coeff != "Z2":
            raise NotImplementedError("StaticPH supports only Z2")
        self.coeff = coeff
        self.use_builder = use_builder
        self.K: Optional[Any] = None
        self.boundaries: List[csr_matrix] = []
        self.metrics_log: List[StepMetrics] = []
        self._step = 0

    def init(self, K: Any) -> None:
        self.K = K
        self._rebuild_and_reduce()

    def update(self, operation: Any) -> StepMetrics:
        if self.K is None:
            raise RuntimeError("Call init(K) before update().")
        if hasattr(operation, "apply_and_diff"):
            operation.apply_and_diff(self.K)
        elif hasattr(operation, "apply"):
            operation.apply(self.K)
        elif callable(operation):
            operation(self.K)
        else:
            raise TypeError("operation must be callable or have .apply/.apply_and_diff")
        return self._rebuild_and_reduce()

    def metrics(self) -> List[StepMetrics]:
        return self.metrics_log

    def _build_boundaries(self) -> List[csr_matrix]:
        assert self.K is not None
        return _assemble_boundaries_full_canonical(self.K)

    def _betti_from_boundaries(self, boundaries: List[csr_matrix]) -> List[int]:
        d = len(boundaries)
        n_cells = [boundaries[0].shape[0] if d > 0 else (getattr(self.K, "n_vertices", 0))]
        for k in range(1, d + 1):
            n_cells.append(boundaries[k - 1].shape[1])
        ranks = [0] * (d + 1); nulls = [0] * (d + 1)
        if d >= 1:
            ranks[1] = _rank_via_lowest_one_reduction(boundaries[0]); nulls[0] = n_cells[0]
        else:
            nulls[0] = n_cells[0]
        for k in range(1, d + 1):
            rk = _rank_via_lowest_one_reduction(boundaries[k - 1])
            ranks[k] = rk
            nulls[k] = n_cells[k] - rk
        betti = [0] * (d + 1)
        for k in range(0, d + 1):
            rk_next = ranks[k + 1] if (k + 1) <= d else 0
            betti[k] = nulls[k] - rk_next
        return betti

    def _sizes_and_nnz(self, boundaries: List[csr_matrix]) -> Tuple[List[int], List[int]]:
        d = len(boundaries)
        n_cells = [boundaries[0].shape[0] if d > 0 else 0]
        for k in range(1, d + 1):
            n_cells.append(boundaries[k - 1].shape[1])
        nnz = [int(B.nnz) for B in boundaries]
        return n_cells, nnz

    def _rebuild_and_reduce(self) -> StepMetrics:
        t0 = _now()
        boundaries = self._build_boundaries()
        t1 = _now()
        betti = self._betti_from_boundaries(boundaries)
        t2 = _now()
        n_cells, nnz = self._sizes_and_nnz(boundaries)
        m = StepMetrics(
            step=self._step, n_cells=n_cells, nnz=nnz, betti=betti,
            build_ms=(t1 - t0) * 1000.0, reduce_ms=(t2 - t1) * 1000.0, total_ms=(t2 - t0) * 1000.0
        )
        self.metrics_log.append(m)
        self.boundaries = boundaries
        self._step += 1
        return m
