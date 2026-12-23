# -*- coding: utf-8 -*-
# datasets/P3_dual_forest_cavity/updates.py
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import random

from .generator import MeshComplex, Tri, build_ports

# ------------------------ update protocol ------------------------
@dataclass
class UpdateOp:
    """
    Universal update op:
    - Inc and Static call apply_and_diff(K) -> (added_faces, removed_faces)
    - GUDHI uses the op as a callable
    """
    def apply_and_diff(self, K: MeshComplex) -> Tuple[List[Tri], List[Tri]]:
        raise NotImplementedError

    def apply(self, K: MeshComplex) -> None:
        self.apply_and_diff(K)

    def __call__(self, K: MeshComplex) -> None:
        self.apply(K)

# ------------------------ P3: atomic toggle ------------------------
@dataclass
class Port:
    name: str
    faces: List[Tri]
    sealed: bool = True

class PortToggle(UpdateOp):
    """Toggle a predeclared port by removing/adding its membrane patch (size≈s)."""
    def __init__(self, ports: List[Port], port_index: int):
        self.ports = ports
        self.i = port_index

    def apply_and_diff(self, K: MeshComplex):
        P = self.ports[self.i]
        if P.sealed:
            removed = K.remove_faces(P.faces)
            added: List[Tri] = []
        else:
            added = K.add_faces(P.faces)
            removed = []
        P.sealed = not P.sealed
        return added, removed

# ------------------------ empty step ------------------------
class LocalFlipCleanup(UpdateOp):
    """
    A step that changes nothing: it stands for a local cleanup after a toggle.
    Every method is still called and timed at such a step.
    """
    def __init__(self, ports: List[Port], port_index: int, max_ops: int = 2):
        self.ports = ports
        self.i = port_index
        self.max_ops = max_ops

    def apply_and_diff(self, K: MeshComplex):
        return [], []

# ------------------------ sequence builder ------------------------
def make_update_sequence(K0: MeshComplex, cfg) -> List[UpdateOp]:
    """
    Build a sequence of PortToggle ops (and empty LocalFlipCleanup steps) using
    a fixed list of Port objects tied to K0. All updates are strictly local
    and touch ≈ cfg.membrane_size_faces faces.
    """
    rng = random.Random(cfg.seed)

    # Build deterministic ports (do NOT mutate K0 here; start sealed)
    ports_def = build_ports(
        K0, n_ports=cfg.n_ports,
        membrane_size_faces=cfg.membrane_size_faces,
        rng_seed=cfg.seed
    )
    # Wrap them for updates (separate class to keep updates.py self-contained)
    ports = [Port(name=p.name, faces=p.faces, sealed=True) for p in ports_def]

    ops: List[UpdateOp] = []
    for _ in range(cfg.num_events):
        pi = rng.randrange(len(ports))
        ops.append(PortToggle(ports, pi))
        if getattr(cfg, "use_local_cleanup", True) and rng.random() < cfg.p_cleanup:
            ops.append(LocalFlipCleanup(ports, pi))
    return ops
