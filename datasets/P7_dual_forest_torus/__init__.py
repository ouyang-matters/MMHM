# -*- coding: utf-8 -*-
# datasets/P7_dual_forest_torus/__init__.py
#
# Ports-T2: the port workload on a torus. The update operator and the
# construction of the ports are those of P3 (the sphere); only the initial
# mesh differs. No method is told the genus.
from __future__ import annotations
from types import SimpleNamespace
import yaml
from .generator import make_initial_complex

def load_cfg(path: str | None):
    """
    Load YAML into an attribute-style cfg with sensible defaults for P7.
    """
    defaults = dict(
        # torus geometry: nu cells around the major axis, nv around the minor;
        # the resulting mesh has nu*nv vertices and 2*nu*nv triangles. The
        # default (32 x 20) matches |F|=1280 of P3 default for direct
        # comparison.
        init_nu=32,
        init_nv=20,
        init_R=2.0,                # major radius
        init_r=1.0,                # minor radius

        # ports & locality (same as P3)
        n_ports=3,
        membrane_size_faces=24,
        seed=42,

        # update sequence
        num_events=200,
        p_cleanup=0.25,
        use_local_cleanup=True,
    )
    if path:
        with open(path, "r") as f:
            user = yaml.safe_load(f) or {}
            defaults.update(user)
    return SimpleNamespace(**defaults)
