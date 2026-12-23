from __future__ import annotations
from typing import Iterable, Tuple, List, Dict, Any, Optional, Set
import itertools
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from datasets.param_skeletons import P2Config, load_config

Vertex = Tuple[int]             # (vid,)
Edge   = Tuple[int, int]        # sorted
Face   = Tuple[int, int, int]   # sorted
Tet    = Tuple[int, int, int, int]  # sorted

def _comb2(s): return itertools.combinations(s, 2)
def _comb3(s): return itertools.combinations(s, 3)

class TetRefineComplex:
    """
    A small tetrahedral complex with local 1-4 refinement and 4-1 coarsening.
    We maintain closure: edges/faces derived from tetrahedra.
    """
    def __init__(self):
        # Start from a cube subdivided into 5 tetrahedra (classic split)
        # Vertices (0..7) at cube corners (IDs only; geometry not needed)
        self.V: List[Vertex] = [(i,) for i in range(8)]
        # One possible 5-tet decomposition of a cube {0..7}
        # (use any consistent triangulation; here is a simple one)
        base_tets = {
            (0,1,3,4),
            (1,2,3,6),
            (1,3,4,6),
            (1,4,5,6),
            (3,4,6,7),
        }
        self.T: List[Tet] = sorted(tuple(sorted(t)) for t in base_tets)
        self._refined_centers: Set[int] = set()  # IDs of barycenter-like new verts
        self._sync_indices()

    # ---------------- Complex API ----------------

    def max_dim(self) -> int: return 3

    def simplices(self, k: int) -> Iterable[Tuple[int, ...]]:
        if k == 0: return list(self.V)
        if k == 1: return list(self.E)
        if k == 2: return list(self.F)
        if k == 3: return list(self.T)
        return []

    def build_boundary_matrices(self, coeff: str = "Z2"):
        # ∂1: n0 x n1, ∂2: n1 x n2, ∂3: n2 x n3
        n0, n1, n2, n3 = len(self.V), len(self.E), len(self.F), len(self.T)

        # ∂1: each edge has its two endpoints
        r, c, d = [], [], []
        for j, (a,b) in enumerate(self.E):
            for vv in (a, b):
                i = self._v2i[(vv,)]
                r.append(i); c.append(j); d.append(1)
        D1 = coo_matrix((d, (r, c)), shape=(n0, n1)).tocsr()
        D1.sum_duplicates(); D1.data %= 2

        # ∂2: each face has its 3 boundary edges
        r, c, d = [], [], []
        for j, (a,b,c2) in enumerate(self.F):
            for e in (tuple(sorted((a,b))),
                      tuple(sorted((a,c2))),
                      tuple(sorted((b,c2)))):
                i = self._e2i[e]
                r.append(i); c.append(j); d.append(1)
        D2 = coo_matrix((d, (r, c)), shape=(n1, n2)).tocsr()
        D2.sum_duplicates(); D2.data %= 2

        # ∂3: each tet has its 4 faces
        r, c, d = [], [], []
        for j, tet in enumerate(self.T):
            a, b, c3, d4 = tet
            for f in (tuple(sorted((a,b,c3))),
                      tuple(sorted((a,b,d4))),
                      tuple(sorted((a,c3,d4))),
                      tuple(sorted((b,c3,d4)))):
                i = self._f2i[f]
                r.append(i); c.append(j); d.append(1)
        D3 = coo_matrix((d, (r, c)), shape=(n2, n3)).tocsr()
        D3.sum_duplicates(); D3.data %= 2

        return [D1, D2, D3]

    # ---------------- Updates: 1-4 and 4-1 ----------------

    def refine_tet_1to4(self, tet_idx: int) -> Dict[str, Any]:
        """Insert a new vertex at the barycenter of T[tet_idx] and split into 4 tets."""
        if not (0 <= tet_idx < len(self.T)): return {"changed": False}
        tet = self.T[tet_idx]
        a,b,c,d = tet
        new_vid = self._next_vertex_id()
        self.V.append((new_vid,))
        self._refined_centers.add(new_vid)

        # Replace tet by 4 subtets (new_vid with each face)
        new_tets = [
            tuple(sorted((new_vid, b, c, d))),
            tuple(sorted((new_vid, a, c, d))),
            tuple(sorted((new_vid, a, b, d))),
            tuple(sorted((new_vid, a, b, c))),
        ]
        # apply
        old = set(self.T)
        old.discard(tet)
        for t in new_tets: old.add(t)
        self.T = sorted(old)
        self._sync_indices()

        return {
            "changed": True,
            "op": "refine",
            "center": new_vid,
            "tet_old": tet,
            "tets_new": new_tets,
        }

    def coarsen_4to1_at_center(self, center_vid: int) -> Dict[str, Any]:
        """
        If vertex center_vid is incident to exactly 4 tets of the form:
          (c, b, c1, d1), (c, a, c1, d1), (c, a, b, d1), (c, a, b, c1)
        (i.e., a,b,c1,d1 are 4 distinct verts), collapse back to (a,b,c1,d1).
        """
        if (center_vid,) not in self._v2i:  # not present
            return {"changed": False}
        incident = [t for t in self.T if center_vid in t]
        if len(incident) != 4:
            return {"changed": False}
        others = sorted(set(v for t in incident for v in t if v != center_vid))
        if len(others) != 4:
            return {"changed": False}
        a,b,c,d = sorted(others)
        # Check pattern: every incident tet must be {center}+3-of-{a,b,c,d}
        ok = True
        face_sets = {tuple(sorted(set(t) - {center_vid})) for t in incident}
        expected_faces = {
            tuple(sorted((b,c,d))), tuple(sorted((a,c,d))),
            tuple(sorted((a,b,d))), tuple(sorted((a,b,c))),
        }
        if face_sets != expected_faces:
            ok = False
        if not ok:
            return {"changed": False}

        # Perform collapse: remove the 4 incident tets, remove center vertex, add big tet
        oldT = set(self.T)
        for t in incident: oldT.discard(t)
        big = tuple(sorted((a,b,c,d)))
        oldT.add(big)
        self.T = sorted(oldT)

        # Remove the center vertex from V
        self.V = [(v,) for (v,) in self.V if v != center_vid]
        self._refined_centers.discard(center_vid)
        self._sync_indices()

        return {
            "changed": True,
            "op": "coarsen",
            "center": center_vid,
            "tets_old": [tuple(sorted(t)) for t in incident],
            "tet_new": big,
        }

    # ---------------- Region reporting (not used by the scripts) --------------

    def affected_region(self, operation: Any) -> Dict[int, List[int]]:
        """
        Map operation's touched verts/edges/faces/tets to current indices.
        """
        touched_v: Set[int] = set()
        touched_f: Set[Face] = set()
        touched_e: Set[Edge] = set()
        touched_t: Set[Tet] = set()

        if getattr(operation, "op", None) == "refine":
            # After refine, tets_new exist; tet_old removed
            touched_t.update(operation.tets_new)
            touched_t.add(operation.tet_old)
            touched_v.add(operation.center)
            for T in operation.tets_new + [operation.tet_old]:
                for e in _comb2(T): touched_e.add(tuple(sorted(e)))
                for f in _comb3(T): touched_f.add(tuple(sorted(f)))

        elif getattr(operation, "op", None) == "coarsen":
            # After coarsen, tets_old removed; tet_new exists
            touched_t.update(operation.tets_old)
            touched_t.add(operation.tet_new)
            touched_v.add(operation.center)
            for T in operation.tets_old + [operation.tet_new]:
                for e in _comb2(T): touched_e.add(tuple(sorted(e)))
                for f in _comb3(T): touched_f.add(tuple(sorted(f)))

        # Map to indices (skip those not present anymore)
        out = {0: [], 1: [], 2: [], 3: []}
        for v in touched_v:
            if (v,) in self._v2i: out[0].append(self._v2i[(v,)])
        for e in touched_e:
            if e in self._e2i: out[1].append(self._e2i[e])
        for f in touched_f:
            if f in self._f2i: out[2].append(self._f2i[f])
        for t in touched_t:
            if t in self._t2i: out[3].append(self._t2i[t])
        return {k: sorted(set(vs)) for k, vs in out.items()}

    # ---------------- helpers ----------------

    def _next_vertex_id(self) -> int:
        return max((v for (v,) in self.V), default=-1) + 1

    def _sync_indices(self):
        # Recompute edges/faces from tets to enforce closure
        E: Set[Edge] = set()
        F: Set[Face] = set()
        for tet in self.T:
            for e in _comb2(tet): E.add(tuple(sorted(e)))
            for f in _comb3(tet): F.add(tuple(sorted(f)))
        self.E = sorted(E)
        self.F = sorted(F)
        # Rebuild maps
        self._v2i = {(v,): i for i, (v,) in enumerate(self.V)}
        self._e2i = {e: i for i, e in enumerate(self.E)}
        self._f2i = {f: i for i, f in enumerate(self.F)}
        self._t2i = {t: i for i, t in enumerate(self.T)}

def load_cfg(path: str | None = None) -> P2Config:
    return load_config(path, P2Config) if path else P2Config()

def make_initial_complex(cfg: P2Config) -> TetRefineComplex:
    return TetRefineComplex()
