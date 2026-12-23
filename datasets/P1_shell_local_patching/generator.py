from __future__ import annotations
from typing import Iterable, Tuple, List, Dict, Any, Optional
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from datasets.param_skeletons import P1Config, load_config

Vertex = Tuple[int]       # single int id wrapped in tuple for uniformity
Edge   = Tuple[int, int]  # sorted pair
Face   = Tuple[int, int, int]  # sorted triple

class SphereWindowComplex:
    """
    Triangulated sphere: use an octahedron (6 vertices, 12 edges, 8 triangles).
    We allow removing/adding a small 'window' (a set of faces), which turns the
    closed surface into one with boundary, flipping β2 from 1 -> 0.
    """
    def __init__(self):
        # Octahedron vertices: +/-x, +/-y, +/-z
        self.V: List[Vertex] = [(0,), (1,), (2,), (3,), (4,), (5,)]
        # Edges (undirected, sorted)
        E = {
            (0,2),(0,3),(0,4),(0,5),
            (1,2),(1,3),(1,4),(1,5),
            (2,4),(2,5),(3,4),(3,5),
        }
        self.E: List[Edge] = sorted(tuple(sorted(e)) for e in E)
        # Faces: 8 triangular faces of an octahedron
        F = {
            (0,2,4),(0,4,3),(0,3,5),(0,5,2),
            (1,4,2),(1,3,4),(1,5,3),(1,2,5),
        }
        self.F: List[Face] = sorted(tuple(sorted(f)) for f in F)

        # maintain index maps per dim
        self._sync_indices()

        # default window = a small patch on the "north" cap: remove two faces
        self.window_patch: List[Face] = [tuple(sorted(f)) for f in [(0,2,4),(0,4,3)]]
        self.window_open: bool = False

    # ---- Complex API expected by baselines ----
    def max_dim(self) -> int:
        return 2

    def simplices(self, k: int) -> Iterable[Tuple[int, ...]]:
        if k == 0: return list(self.V)
        if k == 1: return list(self.E)
        if k == 2: return list(self.F)
        return []

    def build_boundary_matrices(self, coeff: str = "Z2"):
        """Return [∂1, ∂2] over Z2."""
        # ∂1 : n0 x n1, ∂2 : n1 x n2
        n0, n1, n2 = len(self.V), len(self.E), len(self.F)

        # ∂1: each edge (u,v) has two incident vertices
        rows, cols, data = [], [], []
        for j, (u, v) in enumerate(self.E):
            for i in (self._v2i[(u,)], self._v2i[(v,)]):
                rows.append(i); cols.append(j); data.append(1)
        D1 = coo_matrix((data, (rows, cols)), shape=(n0, n1))
        D1.sum_duplicates(); D1.data %= 2; D1 = D1.tocsr()

        # ∂2: each face (a,b,c) has three incident edges (a,b),(a,c),(b,c)
        rows, cols, data = [], [], []
        for j, (a, b, c) in enumerate(self.F):
            for e in ((a,b), (a,c), (b,c)):
                e = tuple(sorted(e))
                i = self._e2i.get(e)
                if i is not None:
                    rows.append(i); cols.append(j); data.append(1)
        D2 = coo_matrix((data, (rows, cols)), shape=(n1, n2))
        D2.sum_duplicates(); D2.data %= 2; D2 = D2.tocsr()

        return [D1, D2]

    # ---- Mutations for P1 window open/close ----
    def open_window(self, faces: Optional[List[Face]] = None):
        """Remove a small set of faces from the sphere (introduces boundary)."""
        if self.window_open:
            return
        patch = self.window_patch if faces is None else [tuple(sorted(f)) for f in faces]
        Fset = set(self.F)
        for f in patch:
            if f in Fset:
                Fset.remove(f)
        self.F = sorted(Fset)
        self.window_open = True
        self._sync_indices()

    def close_window(self, faces: Optional[List[Face]] = None):
        """Re-add the window patch to restore a closed sphere (β2 = 1)."""
        if not self.window_open:
            return
        patch = self.window_patch if faces is None else [tuple(sorted(f)) for f in faces]
        Fset = set(self.F)
        for f in patch:
            Fset.add(tuple(sorted(f)))
        self.F = sorted(Fset)
        self.window_open = False
        self._sync_indices()

    # ---- Region reporting (optional for region-aware baselines) ----
    def affected_region(self, operation: Any) -> Dict[int, List[int]]:
        """
        Return indices per dimension that are likely affected by last op.
        We report all faces in the patch and all their incident edges/verts.
        """
        if not hasattr(operation, "patch_faces"):
            return {}
        patch = [tuple(sorted(f)) for f in operation.patch_faces]
        affected_f = [self._f2i[f] for f in patch if f in self._f2i]
        # collect incident edges/verts
        affected_e_set = set()
        affected_v_set = set()
        for f in patch:
            a,b,c = f
            for e in ((a,b),(a,c),(b,c)):
                e = tuple(sorted(e))
                if e in self._e2i:
                    affected_e_set.add(self._e2i[e])
            for v in (a,b,c):
                if (v,) in self._v2i:
                    affected_v_set.add(self._v2i[(v,)])
        return {
            0: sorted(affected_v_set),
            1: sorted(affected_e_set),
            2: sorted(affected_f),
        }

    # ---- helpers ----
    def _sync_indices(self):
        self._v2i = {v: i for i, v in enumerate(self.V)}
        self._e2i = {e: i for i, e in enumerate(self.E)}
        self._f2i = {f: i for i, f in enumerate(self.F)}

def load_cfg(path: str | None = None) -> P1Config:
    return load_config(path, P1Config) if path else P1Config()

def make_initial_complex(cfg: P1Config) -> SphereWindowComplex:
    return SphereWindowComplex()
