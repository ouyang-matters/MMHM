# -*- coding: utf-8 -*-
# datasets/P3_dual_forest_cavity/__init__.py
from __future__ import annotations
from types import SimpleNamespace
import yaml
from .generator import make_initial_complex

def load_cfg(path: str | None):
    """
    Load YAML into an attribute-style cfg with sensible defaults for P3.
    """
    defaults = dict(
        # base shell
        init_radius=1.0,
        init_subdiv=3,

        # ports & locality
        n_ports=3,
        membrane_size_faces=24,   # ≈ s (constant-size membrane patch)
        seed=42,

        # update sequence
        num_events=200,
        p_cleanup=0.25,           # probability that a toggle is followed by an empty step
        use_local_cleanup=True,   # the empty steps, see updates.py
    )
    if path:
        with open(path, "r") as f:
            user = yaml.safe_load(f) or {}
            defaults.update(user)
    return SimpleNamespace(**defaults)
