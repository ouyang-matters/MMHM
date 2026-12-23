# models/mmhm/metrics.py
from __future__ import annotations
from dataclasses import dataclass, asdict, field
from typing import Any, Dict, List, Optional

@dataclass
class StepMetrics:
    step: int
    n_cells: List[int]           # [n0, n1, ..., nd]
    nnz: List[int]               # not recorded by Inc (zeros)
    betti: List[int]             # [β0, β1, ..., βd]
    build_ms: float              # not recorded by Inc (0)
    reduce_ms: float             # time of the update
    total_ms: float
    crit_cells: List[int]        # not recorded by Inc (zeros)
    affected_s: int              # columns touched by the update
    # not used by Inc
    gate_used: bool = False
    gate_tag: Optional[str] = None

    def as_dict(self) -> Dict[str, Any]:
        out = asdict(self)
        for i, v in enumerate(self.n_cells):
            out[f"nC{i}"] = v
        for k, v in enumerate(self.nnz, start=1):
            out[f"nnzC_d{k}"] = v
        for i, v in enumerate(self.betti):
            out[f"beta{i}"] = v
        for i, v in enumerate(self.crit_cells):
            out[f"C{i}"] = v
        # Non-flat originals preserved for completeness, but analysis tools may use expanded keys
        return out
