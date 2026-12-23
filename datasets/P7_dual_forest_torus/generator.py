# -*- coding: utf-8 -*-
# datasets/P7_dual_forest_torus/generator.py
#
# Torus initial mesh + reuse of P3's mesh-agnostic port construction.
# The only difference from P3 is make_initial_complex(): instead of an
# icosphere we build a structured torus grid. MeshComplex, build_ports,
# and all dual-graph helpers are imported from P3 so any future fix
# stays in one place.
from __future__ import annotations
from typing import List, Tuple
import math

from datasets.P3_dual_forest_cavity.generator import (
    Vec3, Tri, Edge,
    MeshComplex,
    build_ports,           # mesh-agnostic; reused as-is
    Port,
)

# ------------------------ torus mesh ------------------------
def make_torus(R: float = 2.0, r: float = 1.0, nu: int = 32, nv: int = 20
               ) -> Tuple[List[Vec3], List[Tri]]:
    """
    Parameterized torus.
      R = major radius (centre of tube -> centre of torus)
      r = minor radius (tube cross-section)
      nu = # cells around the major axis
      nv = # cells around the minor axis

    Vertex grid has nu*nv vertices (wrap-around). Each grid cell is split
    into two triangles, giving 2*nu*nv triangles total.
    The resulting mesh is a closed orientable 2-manifold of genus 1, with
    Betti tuple (1, 2, 1).
    """
    if nu < 3 or nv < 3:
        raise ValueError(f"torus needs nu>=3, nv>=3; got nu={nu}, nv={nv}")
    if R <= r:
        raise ValueError(f"non-self-intersecting torus needs R>r; got R={R}, r={r}")

    verts: List[Vec3] = []
    for i in range(nu):
        theta = 2.0 * math.pi * i / nu
        ct, st = math.cos(theta), math.sin(theta)
        for j in range(nv):
            phi = 2.0 * math.pi * j / nv
            cp, sp = math.cos(phi), math.sin(phi)
            x = (R + r * cp) * ct
            y = (R + r * cp) * st
            z = r * sp
            verts.append((x, y, z))

    def vid(i: int, j: int) -> int:
        return (i % nu) * nv + (j % nv)

    faces: List[Tri] = []
    for i in range(nu):
        for j in range(nv):
            v00 = vid(i,     j    )
            v10 = vid(i + 1, j    )
            v01 = vid(i,     j + 1)
            v11 = vid(i + 1, j + 1)
            # diagonal split (v00, v11)
            faces.append(tuple(sorted((v00, v10, v11))))
            faces.append(tuple(sorted((v00, v11, v01))))
    return verts, faces


def make_initial_complex(cfg) -> MeshComplex:
    """Build the base torus shell (no random windows/bubbles)."""
    v, f = make_torus(
        R=float(getattr(cfg, "init_R", 2.0)),
        r=float(getattr(cfg, "init_r", 1.0)),
        nu=int(getattr(cfg, "init_nu", 32)),
        nv=int(getattr(cfg, "init_nv", 20)),
    )
    return MeshComplex(v, f)


# Re-export for convenience so callers can import Port / build_ports from
# this module path (mirrors the P3 generator's public surface).
__all__ = ["make_torus", "make_initial_complex", "MeshComplex",
           "build_ports", "Port", "Vec3", "Tri", "Edge"]
