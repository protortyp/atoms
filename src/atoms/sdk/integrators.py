"""Time-integration schemes for the high-level `atoms` SDK."""

from __future__ import annotations

import math
import operator
from dataclasses import dataclass
from typing import Any

import numpy as np

KB_KJ_MOL_K = 8.31446261815324e-3
KJ_MOL_NM3_TO_BAR = 100.0 / 6.02214076


def _validate_pos_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
    return f


def _validate_nonneg_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return f


def _validate_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool.")
    return int(operator.index(val))


@dataclass(frozen=True)
class VerletIntegrator:
    """Symplectic Velocity-Verlet NVE integrator (`dt` in ps)."""

    dt: float = 0.002

    def __post_init__(self) -> None:
        object.__setattr__(self, "dt", _validate_pos_float(self.dt, "dt"))


@dataclass(frozen=True)
class LangevinIntegrator:
    """BAOAB Langevin NVT integrator (`dt` in ps, `temperature` in K, `friction` in ps^-1)."""

    dt: float = 0.001
    temperature: float = 300.0
    friction: float = 1.0
    seed: int = 42

    def __post_init__(self) -> None:
        object.__setattr__(self, "dt", _validate_pos_float(self.dt, "dt"))
        object.__setattr__(
            self,
            "temperature",
            _validate_nonneg_float(self.temperature, "temperature"),
        )
        object.__setattr__(
            self,
            "friction",
            _validate_pos_float(self.friction, "friction"),
        )
        object.__setattr__(self, "seed", _validate_int(self.seed, "seed"))


__all__ = [
    "KB_KJ_MOL_K",
    "KJ_MOL_NM3_TO_BAR",
    "LangevinIntegrator",
    "VerletIntegrator",
]
