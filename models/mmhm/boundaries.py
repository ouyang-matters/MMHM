# models/mmhm/boundaries.py
from __future__ import annotations
from typing import Any, Dict, List, Tuple
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, issparse

def assemble_boundaries_from_simplices(K: Any, coeff: str = "Z2") -> List[csr_matrix]:
    """Generic boundary assembly using K.simplices(k) for k=0..d.

    Assumes oriented simplices if coeff != 'Z2'. For Z2, orientation is ignored and entries reduced mod 2.
    """
    d = int(K.max_dim())
    boundaries: List[csr_matrix] = []
    index_maps: Dict[int, Dict[Tuple[int, ...], int]] = {}
    simplex_lists: Dict[int, List[Tuple[int, ...]]] = {}

    for k in range(0, d + 1):
        s_list = list(K.simplices(k))
        simplex_lists[k] = s_list
        index_maps[k] = {tuple(sorted(s)) if coeff == "Z2" else tuple(s): i for i, s in enumerate(s_list)}

    for k in range(1, d + 1):
        lower = simplex_lists[k - 1]
        upper = simplex_lists[k]
        lower_map = index_maps[k - 1]

        rows: List[int] = []
        cols: List[int] = []
        data: List[int] = []

        for j, sigma in enumerate(upper):
            # boundary of k-simplex: all (k-1)-faces
            m = len(sigma)
            for i in range(m):
                face = tuple(sigma[:i] + sigma[i+1:])
                if coeff == "Z2":
                    key = tuple(sorted(face))
                    sign = 1
                else:
                    key = tuple(face)
                    sign = (-1) ** i
                r = lower_map.get(key, None)
                if r is not None:
                    rows.append(r)
                    cols.append(j)
                    data.append(sign if coeff != "Z2" else 1)

        shape = (len(lower), len(upper))
        if rows:
            M = coo_matrix((data, (rows, cols)), shape=shape)
            if coeff == "Z2":
                M.sum_duplicates(); M.data %= 2
            boundaries.append(M.tocsr())
        else:
            boundaries.append(csr_matrix(shape))
    return boundaries

def build_boundaries_full(K: Any, use_builder: bool = True, coeff: str = "Z2") -> List[csr_matrix]:
    """Prefer K.build_boundary_matrices when available."""
    if use_builder and hasattr(K, "build_boundary_matrices"):
        mats = K.build_boundary_matrices(coeff=coeff)
        return [csr_matrix(M) if issparse(M) else csr_matrix(M) for M in mats]
    return assemble_boundaries_from_simplices(K, coeff=coeff)
