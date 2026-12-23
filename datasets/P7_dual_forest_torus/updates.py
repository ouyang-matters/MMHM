# -*- coding: utf-8 -*-
# datasets/P7_dual_forest_torus/updates.py
#
# Reuse of P3's PortToggle / LocalFlipCleanup / make_update_sequence.
# The update operator only sees the patch of triangles to add or remove,
# so the torus benchmark uses the exact
# same code path as the sphere benchmark. Keeping this file as a thin
# re-export rather than a copy guarantees the two benchmarks stay
# behaviourally identical at the update layer.
from datasets.P3_dual_forest_cavity.updates import (
    UpdateOp,
    Port,
    PortToggle,
    LocalFlipCleanup,
    make_update_sequence,
)

__all__ = [
    "UpdateOp", "Port", "PortToggle", "LocalFlipCleanup",
    "make_update_sequence",
]
