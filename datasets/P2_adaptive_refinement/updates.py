from __future__ import annotations
from typing import Iterable, List, Dict, Any
import numpy as np
from datasets.param_skeletons import P2Config

class RefineOp:
    def __init__(self, tet_idx: int):
        self.tet_idx = tet_idx
        self.op = "refine"
        # to be filled after apply for region reporting
        self.center = None
        self.tet_old = None
        self.tets_new = None
    def apply(self, K):
        info = K.refine_tet_1to4(self.tet_idx)
        # store footprint for affected_region
        if info.get("changed"):
            self.center = info["center"]
            self.tet_old = info["tet_old"]
            self.tets_new = info["tets_new"]
    def affected_region(self, K):
        return K.affected_region(self)

class CoarsenOp:
    def __init__(self, center_vid: int):
        self.center_vid = center_vid
        self.op = "coarsen"
        self.center = center_vid
        self.tets_old = None
        self.tet_new = None
    def apply(self, K):
        info = K.coarsen_4to1_at_center(self.center_vid)
        if info.get("changed"):
            self.tets_old = info["tets_old"]
            self.tet_new = info["tet_new"]
    def affected_region(self, K):
        return K.affected_region(self)

class BatchedOp:
    """Apply a batch of atomic ops in one logical update step."""
    def __init__(self, ops: List):
        self.ops = ops
        self.op = "batch"
    def apply(self, K):
        for op in self.ops:
            op.apply(K)


def _single_op(K0, rng: np.random.Generator) -> "RefineOp | CoarsenOp | None":
    """Sample one atomic Pachner op without applying it."""
    if len(K0.T) == 0:
        return RefineOp(0)
    import numpy as _np
    from datasets.param_skeletons import P2Config as _P2Cfg
    refine_ratio = 0.5  # default; caller may override
    if rng.random() < refine_ratio or len(getattr(K0, "_refined_centers", [])) == 0:
        tet_idx = int(rng.integers(0, len(K0.T)))
        return RefineOp(tet_idx)
    else:
        centers = list(getattr(K0, "_refined_centers"))
        center = int(centers[int(rng.integers(0, len(centers)))])
        return CoarsenOp(center)


def make_update_sequence(K0, cfg: P2Config) -> Iterable:
    """
    Generate a random mix of 1-4 refinements and 4-1 coarsenings (Growth).
    - With probability cfg.refine_ratio: pick a random tetrahedron and refine.
    - Otherwise: attempt a 4-1 coarsen at a random candidate center (if any).
    When cfg.batch_size > 1, each yielded op is a BatchedOp grouping batch_size
    atomic moves. A coarsening whose center is not the center of a refined
    tetrahedron any more changes nothing.
    """
    rng = np.random.default_rng(cfg.seed)
    batch = max(1, int(getattr(cfg, "batch_size", 1)))
    n_steps = cfg.T

    for _ in range(n_steps):
        if batch == 1:
            if len(K0.T) == 0:
                yield RefineOp(0); continue
            if rng.random() < cfg.refine_ratio or len(getattr(K0, "_refined_centers", [])) == 0:
                tet_idx = int(rng.integers(0, len(K0.T)))
                yield RefineOp(tet_idx)
            else:
                centers = list(getattr(K0, "_refined_centers"))
                center = int(centers[int(rng.integers(0, len(centers)))])
                yield CoarsenOp(center)
        else:
            # Build a batch of `batch` atomic ops; apply each to K0 eagerly so
            # subsequent ops in the batch see the updated state.
            ops_batch = []
            for _ in range(batch):
                if len(K0.T) == 0:
                    op = RefineOp(0)
                elif rng.random() < cfg.refine_ratio or len(getattr(K0, "_refined_centers", [])) == 0:
                    tet_idx = int(rng.integers(0, len(K0.T)))
                    op = RefineOp(tet_idx)
                else:
                    centers = list(getattr(K0, "_refined_centers"))
                    center = int(centers[int(rng.integers(0, len(centers)))])
                    op = CoarsenOp(center)
                op.apply(K0)  # apply to K0 to maintain state for next in batch
                ops_batch.append(op)
            yield BatchedOp(ops_batch)
