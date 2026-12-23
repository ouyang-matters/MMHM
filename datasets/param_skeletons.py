# datasets/param_skeletons.py
"""Parameters of the Window (P1) and Growth (P2) workloads.

P3 and P7 keep their parameters in their own packages. The defaults below
are the values used in the paper; a YAML file can override them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Type, TypeVar

import yaml


@dataclass
class P1Config:
    """P1 (Window): a two-face window on an octahedron opens and closes."""
    seed: int = 42                # not used, the sequence is fixed
    T: int = 500                  # number of steps


@dataclass
class P2Config:
    """P2 (Growth): random 1-4 refinements and 4-1 coarsenings."""
    seed: int = 42
    T: int = 500                  # number of steps
    batch_size: int = 16          # atomic moves per step
    refine_ratio: float = 0.5     # probability of a refinement


TConf = TypeVar("TConf")


def load_config(path: str, cls: Type[TConf]) -> TConf:
    """Read a YAML file into the given dataclass; missing keys keep their
    defaults, unknown keys are an error."""
    with open(path, "r", encoding="utf-8-sig") as f:
        data = yaml.safe_load(f) or {}
    return cls(**data)
