from __future__ import annotations
from typing import Iterable, List, Tuple
from datasets.param_skeletons import P1Config

Face = Tuple[int, int, int]

class OpenWindowOp:
    def __init__(self, patch_faces: List[Face]): 
        self.patch_faces = [tuple(sorted(f)) for f in patch_faces]
    def apply(self, K): 
        K.open_window(self.patch_faces)
    def affected_region(self, K):
        return K.affected_region(self)

class CloseWindowOp:
    def __init__(self, patch_faces: List[Face]): 
        self.patch_faces = [tuple(sorted(f)) for f in patch_faces]
    def apply(self, K): 
        K.close_window(self.patch_faces)
    def affected_region(self, K):
        return K.affected_region(self)

def make_update_sequence(K0, cfg: P1Config) -> Iterable:
    """
    Produce an alternating open/close sequence on the same small window patch.
    """
    patch = getattr(K0, "window_patch", None)
    if not patch:
        # fallback: pick any two adjacent faces if available
        faces = list(K0.F)
        patch = faces[:2] if len(faces) >= 2 else faces
    for t in range(cfg.T):
        yield OpenWindowOp(patch) if (t % 2 == 0) else CloseWindowOp(patch)
