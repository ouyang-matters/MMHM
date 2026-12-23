# models/mmhm/gf2.py
from __future__ import annotations
from typing import Dict, List

from scipy.sparse import csr_matrix, issparse

def rank_via_lowest_one_reduction(D) -> int:
    """Classic Z2 column reduction with 'low' map (baseline backend)."""
    if not issparse(D):
        D = csr_matrix(D)
    Dc = D.tocsc()
    n_cols = Dc.shape[1]
    # build explicit column supports as sets
    cols: List[set] = []
    for j in range(n_cols):
        start, end = Dc.indptr[j], Dc.indptr[j + 1]
        cols.append(set(map(int, Dc.indices[start:end])))
    low_of: Dict[int, int] = {}
    for j in range(n_cols):
        col = cols[j]
        while col:
            i = max(col)
            if i in low_of:
                j2 = low_of[i]
                col ^= cols[j2]
            else:
                low_of[i] = j
                break
        cols[j] = col
    return len(low_of)
