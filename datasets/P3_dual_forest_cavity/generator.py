# -*- coding: utf-8 -*-
# datasets/P3_dual_forest_cavity/generator.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, Iterator, List, Tuple, Dict, Set
import math, random
from collections import deque, defaultdict

# ------------------------ basic types ------------------------
Vec3 = Tuple[float, float, float]
Tri  = Tuple[int, int, int]
Edge = Tuple[int, int]

def ekey(a: int, b: int) -> Edge:
    """Canonical undirected edge key."""
    return (a, b) if a < b else (b, a)

# ------------------------ mesh adapter ------------------------
class MeshComplex:
    """
    Minimal 2D simplicial complex adapter sufficient for PH:
    - max_dim()
    - simplices(k): iterator over 0/1/2-simplices
    - faces(k): mirrors simplices(k) (defensive; some baselines call faces(1))
    - mutators: add_faces(list[Tri]), remove_faces(list[Tri])
    """
    def __init__(self, verts: List[Vec3], faces: List[Tri]):
        self.V: List[Vec3] = list(verts)
        self.F: List[Tri]  = [tuple(sorted(map(int, f))) for f in faces]
        self._rebuild_edges()

    # --- topology bookkeeping ---
    def _rebuild_edges(self) -> None:
        E: Set[Edge] = set()
        for (a,b,c) in self.F:
            E.add(ekey(a,b)); E.add(ekey(b,c)); E.add(ekey(c,a))
        self.E: List[Edge] = sorted(E)

    # --- required API ---
    def max_dim(self) -> int: return 2

    def simplices(self, k: int) -> Iterator:
        if k == 0:
            # Yield only vertices that are still incident to some edge or face.
            # Vertices in self.V that became orphans after remove_faces() must
            # NOT be reported as 0-simplices: an orphan is a vertex slot kept
            # for index stability but it does not belong to the current
            # simplicial complex K_t. Counting it as a 0-simplex would
            # incorrectly inflate beta_0 by the orphan count.
            used: set[int] = set()
            for a, b in self.E:
                used.add(int(a)); used.add(int(b))
            for a, b, c in self.F:
                used.add(int(a)); used.add(int(b)); used.add(int(c))
            for i in sorted(used):
                yield (i,)
        elif k == 1:
            for e in self.E:           yield e
        elif k == 2:
            for f in self.F:           yield f
        else:
            return iter(())

    def faces(self, k: int):
        """
        Defensive alias: mirror simplices(k) so accidental faces(1) won't return empty.
        This avoids mis-assembling B1 when a baseline expects faces(1).
        """
        return self.simplices(k)

    # --- mutators for updates ---
    def add_faces(self, faces: Iterable[Tri]) -> List[Tri]:
        added: List[Tri] = []
        exists = set(self.F)
        for f in faces:
            t = tuple(sorted(map(int, f)))
            if t not in exists:
                self.F.append(t)
                added.append(t)
        if added: self._rebuild_edges()
        return added

    def remove_faces(self, faces: Iterable[Tri]) -> List[Tri]:
        to_remove = set(tuple(sorted(map(int, f))) for f in faces)
        newF: List[Tri] = []
        removed: List[Tri] = []
        for f in self.F:
            if f in to_remove: removed.append(f)
            else:              newF.append(f)
        if removed:
            self.F = newF
            self._rebuild_edges()
        return removed

# ------------------------ geometry: icosphere ------------------------
def _normalize(v: Vec3) -> Vec3:
    x,y,z = v
    n = math.sqrt(x*x+y*y+z*z) or 1.0
    return (x/n,y/n,z/n)

def _midpoint(a: Vec3, b: Vec3) -> Vec3:
    return ((a[0]+b[0])*0.5, (a[1]+b[1])*0.5, (a[2]+b[2])*0.5)

def make_icosphere(radius: float = 1.0, subdiv: int = 2) -> Tuple[List[Vec3], List[Tri]]:
    """Icosahedron → loop subdivision with edge midpoints → projected sphere."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts: List[Vec3] = [
        (-1,  t,  0), ( 1,  t,  0), (-1, -t,  0), ( 1, -t,  0),
        ( 0, -1,  t), ( 0,  1,  t), ( 0, -1, -t), ( 0,  1, -t),
        ( t,  0, -1), ( t,  0,  1), (-t,  0, -1), (-t,  0,  1),
    ]
    faces: List[Tri] = [
        (0,11,5),(0,5,1),(0,1,7),(0,7,10),(0,10,11),
        (1,5,9),(5,11,4),(11,10,2),(10,7,6),(7,1,8),
        (3,9,4),(3,4,2),(3,2,6),(3,6,8),(3,8,9),
        (4,9,5),(2,4,11),(6,2,10),(8,6,7),(9,8,1),
    ]
    verts = [_normalize(v) for v in verts]

    def get_mid(a: int, b: int, cache: Dict[Tuple[int,int], int], verts_list: List[Vec3]) -> int:
        key = (a,b) if a<b else (b,a)
        if key in cache: return cache[key]
        va, vb = verts_list[a], verts_list[b]
        vm = _normalize(_midpoint(va, vb))
        verts_list.append(vm)
        idx = len(verts_list)-1
        cache[key] = idx
        return idx

    for _ in range(max(0, subdiv)):
        cache: Dict[Tuple[int,int], int] = {}
        newF: List[Tri] = []
        for (i,j,k) in faces:
            a = get_mid(i,j,cache,verts); b = get_mid(j,k,cache,verts); c = get_mid(k,i,cache,verts)
            newF += [(i,a,c),(a,j,b),(c,b,k),(a,b,c)]
        faces = [tuple(sorted(f)) for f in newF]

    verts = [(radius*x, radius*y, radius*z) for (x,y,z) in verts]
    return verts, faces

def make_initial_complex(cfg) -> MeshComplex:
    """Build the base shell only (no random windows/bubbles)."""
    v, f = make_icosphere(radius=cfg.init_radius, subdiv=cfg.init_subdiv)
    return MeshComplex(v, f)

# ------------------------ P3: ports as constant-size membranes ------------------------
@dataclass
class Port:
    """A port is a constant-size membrane patch (topological disk) on the shell."""
    name: str
    faces: List[Tri]      # membrane patch
    sealed: bool = True   # True: membrane present; False: removed (open)

def _dual_adjacency(faces: List[Tri]) -> Dict[int, List[int]]:
    """Dual graph on faces: i~j if faces share an edge."""
    edge2faces: Dict[Tuple[int,int], List[int]] = defaultdict(list)
    for idx, (a,b,c) in enumerate(faces):
        for e in (ekey(a,b), ekey(b,c), ekey(c,a)):
            edge2faces[e].append(idx)
    adj: Dict[int, List[int]] = defaultdict(list)
    for fs in edge2faces.values():
        if len(fs) == 2:
            i, j = fs
            adj[i].append(j); adj[j].append(i)
    return adj

def _bfs_patch(center: int, target: int, adj: Dict[int, List[int]]) -> List[int]:
    """Collect ~target faces using BFS on the dual graph."""
    seen = {center}; q = deque([center]); order = [center]
    while q and len(order) < target:
        u = q.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v); order.append(v); q.append(v)
                if len(order) >= target: break
    return order

def _farthest_seeds(adj: Dict[int, List[int]], n_seeds: int, rng: random.Random, min_dual_dist: int = 8) -> List[int]:
    """
    Greedy farthest-face sampling on the dual graph so that port patches are well separated.
    """
    faces_idx = list(adj.keys())
    start = rng.choice(faces_idx)
    seeds = [start]

    def dist_from(srcs: List[int]) -> Dict[int, int]:
        INF = 10**9
        d = {i: INF for i in faces_idx}
        dq = deque()
        for s in srcs: d[s]=0; dq.append(s)
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if d[v] == INF:
                    d[v] = d[u] + 1
                    dq.append(v)
        return d

    while len(seeds) < n_seeds:
        d = dist_from(seeds)
        cand = max(faces_idx, key=lambda i: d[i])
        if d[cand] < min_dual_dist: break
        seeds.append(cand)
    return seeds

# ---------- new: patch validity and de-overlap ----------
def _boundary_edges_of_patch(patch: List[Tri]) -> List[Edge]:
    """Edges of patch that are incident to exactly one triangle of the patch."""
    from collections import defaultdict
    cnt = defaultdict(int)
    for a,b,c in patch:
        for e in (ekey(a,b), ekey(b,c), ekey(c,a)):
            cnt[e] += 1
    return [e for e,c in cnt.items() if c == 1]

def _is_topological_disk(patch: List[Tri]) -> bool:
    """
    Heuristic disk test: boundary must be a *single* simple loop and patch must be connected.
    Connectedness holds since we built by BFS; we check boundary=1 component with deg=2.
    """
    be = _boundary_edges_of_patch(patch)
    if not be:
        return False  # closed (no boundary) or empty
    # boundary graph
    from collections import defaultdict, deque
    G = defaultdict(list)
    for u,v in be: G[u].append(v); G[v].append(u)
    # simple loop: every boundary vertex has degree 2
    if any(len(G[x]) != 2 for x in G): 
        return False
    # single component?
    seen=set(); dq=deque([next(iter(G))]); seen.add(dq[0])
    while dq:
        x=dq.popleft()
        for y in G[x]:
            if y not in seen:
                seen.add(y); dq.append(y)
    return len(seen)==len(G)

def build_ports(K: MeshComplex, n_ports: int, membrane_size_faces: int, rng_seed: int) -> List[Port]:
    """
    Deterministically build port membranes on K by dual-graph farthest sampling,
    each membrane being a ~constant-size BFS patch of faces. Enforce:
      - no overlap between different ports,
      - each patch is a topological disk (single simple boundary loop).
    """
    rng = random.Random(rng_seed)
    faces = list(K.F)
    adj   = _dual_adjacency(faces)
    # oversample seeds to survive de-overlap/disk checks
    seeds = _farthest_seeds(adj, max(n_ports*3, n_ports+4), rng, min_dual_dist=8)
    ports: List[Port] = []
    used: set[Tri] = set()

    for s in seeds:
        if len(ports) >= n_ports: break
        idxs = _bfs_patch(s, membrane_size_faces, adj)
        patch = [faces[i] for i in idxs]
        # 1) de-overlap: drop faces already used by earlier ports
        patch = [f for f in patch if f not in used]
        if len(patch) < max(6, membrane_size_faces//2):
            continue  # too small after de-overlap; skip this seed
        # 2) force disk: if boundary not single loop, shrink greedily
        tries = 0
        while not _is_topological_disk(patch) and len(patch) > 6 and tries < 16:
            patch.pop()  # trim the last few faces; patch remains connected (BFS order)
            tries += 1
        if not _is_topological_disk(patch):
            continue  # still not a disk; skip this seed
        ports.append(Port(name=f"P{len(ports)+1}", faces=patch, sealed=True))
        used.update(patch)
    return ports
