"""Serializable schemas for adversarial differential fuzzing cases and results."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

DEFAULT_COULOMB_CONST = 138.935457644381984
DEFAULT_LJ14_SCALE = 0.5
DEFAULT_COULOMB14_SCALE = 1.0 / 1.2

FuzzMode = Literal["lj", "amber", "ewald", "verlet"]
DiscrepancyClass = Literal["genuine_bug", "documented_regime"]


@dataclass
class FuzzCase:
    """Self-contained, JSON-serializable differential test case across MD engines."""

    family: str
    mode: FuzzMode
    seed: int
    positions: list[list[float]]
    box: list[float] | None = None
    rc: float | None = None
    eps: float = 1.0
    sigma: float = 1.0
    shifted: bool = False
    r_skin: float = 0.4
    delta_round: float = 1e-10
    ref_positions: list[list[float]] | None = None
    charges: list[float] = field(default_factory=list)
    sigmas: list[float] = field(default_factory=list)
    epsilons: list[float] = field(default_factory=list)
    masses: list[float] = field(default_factory=list)
    bonds: list[tuple[int, int, float, float]] = field(default_factory=list)
    angles: list[tuple[int, int, int, float, float]] = field(default_factory=list)
    dihedrals: list[tuple[int, int, int, int, int, float, float]] = field(default_factory=list)
    exclusions: list[tuple[int, int]] = field(default_factory=list)
    pairs14: list[tuple[int, int]] = field(default_factory=list)
    coulomb_const: float = DEFAULT_COULOMB_CONST
    lj14_scale: float = DEFAULT_LJ14_SCALE
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE
    alpha: float = 2.0
    kmax: tuple[int, int, int] = (3, 3, 3)
    k_mode: str = "box"
    n_sq_max: int | None = None
    ewald_tol: float = 5e-4
    exc_pbc: bool = False
    include_background: bool = True
    include_dipole: bool = False
    epsilon_surf: float = 1.0
    velocities: list[list[float]] | None = None
    dt: float = 0.002
    n_steps: int = 1
    wrap_positions: bool = False
    verlet_method: str = "verlet"
    displacement_criterion: str = "max_disp"
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_atoms(self) -> int:
        return len(self.positions)

    def clone(self) -> FuzzCase:
        return FuzzCase.from_dict(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, canonical: bool = False) -> str:
        data = self.to_dict()
        if canonical:
            data.pop("metadata", None)
        return json.dumps(data, sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FuzzCase:
        raw = dict(data)
        kmax_raw = raw.get("kmax", (3, 3, 3))
        return cls(
            family=str(raw["family"]),
            mode=raw["mode"],
            seed=int(raw["seed"]),
            positions=[[float(c) for c in row] for row in raw["positions"]],
            box=[float(x) for x in raw["box"]] if raw.get("box") is not None else None,
            rc=float(raw["rc"]) if raw.get("rc") is not None else None,
            eps=float(raw.get("eps", 1.0)),
            sigma=float(raw.get("sigma", 1.0)),
            shifted=bool(raw.get("shifted", False)),
            r_skin=float(raw.get("r_skin", 0.4)),
            delta_round=float(raw.get("delta_round", 1e-10)),
            ref_positions=(
                [[float(c) for c in row] for row in raw["ref_positions"]]
                if raw.get("ref_positions") is not None
                else None
            ),
            charges=[float(x) for x in raw.get("charges", [])],
            sigmas=[float(x) for x in raw.get("sigmas", [])],
            epsilons=[float(x) for x in raw.get("epsilons", [])],
            masses=[float(x) for x in raw.get("masses", [])],
            bonds=[(int(a), int(b), float(r0), float(k)) for a, b, r0, k in raw.get("bonds", [])],
            angles=[
                (int(a), int(b), int(c), float(t0), float(kt))
                for a, b, c, t0, kt in raw.get("angles", [])
            ],
            dihedrals=[
                (int(a), int(b), int(c), int(d), int(n), float(ph), float(kp))
                for a, b, c, d, n, ph, kp in raw.get("dihedrals", [])
            ],
            exclusions=[(int(a), int(b)) for a, b in raw.get("exclusions", [])],
            pairs14=[(int(a), int(b)) for a, b in raw.get("pairs14", [])],
            coulomb_const=float(raw.get("coulomb_const", DEFAULT_COULOMB_CONST)),
            lj14_scale=float(raw.get("lj14_scale", DEFAULT_LJ14_SCALE)),
            coulomb14_scale=float(raw.get("coulomb14_scale", DEFAULT_COULOMB14_SCALE)),
            alpha=float(raw.get("alpha", 2.0)),
            kmax=(int(kmax_raw[0]), int(kmax_raw[1]), int(kmax_raw[2])),
            k_mode=str(raw.get("k_mode", "box")),
            n_sq_max=int(raw["n_sq_max"]) if raw.get("n_sq_max") is not None else None,
            ewald_tol=float(raw.get("ewald_tol", 5e-4)),
            exc_pbc=bool(raw.get("exc_pbc", False)),
            include_background=bool(raw.get("include_background", True)),
            include_dipole=bool(raw.get("include_dipole", False)),
            epsilon_surf=float(raw.get("epsilon_surf", 1.0)),
            velocities=(
                [[float(c) for c in row] for row in raw["velocities"]]
                if raw.get("velocities") is not None
                else None
            ),
            dt=float(raw.get("dt", 0.002)),
            n_steps=int(raw.get("n_steps", 1)),
            wrap_positions=bool(raw.get("wrap_positions", False)),
            verlet_method=str(raw.get("verlet_method", "verlet")),
            displacement_criterion=str(raw.get("displacement_criterion", "max_disp")),
            metadata=dict(raw.get("metadata", {})),
        )

    @classmethod
    def from_json(cls, payload: str) -> FuzzCase:
        return cls.from_dict(json.loads(payload))


@dataclass
class EngineResult:
    """Normalized evaluation output from a single engine backend."""

    engine: str
    energy: float | None = None
    forces: list[list[float]] | None = None
    terms: dict[str, float] | None = None
    positions: list[list[float]] | None = None
    velocities: list[list[float]] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Discrepancy:
    """Cross-engine discrepancy with triage classification and optional minimal repro."""

    family: str
    seed: int
    pair: str
    tag: str
    classification: DiscrepancyClass
    reason: str
    max_energy_diff: float = 0.0
    max_force_diff: float = 0.0
    max_pos_diff: float = 0.0
    max_vel_diff: float = 0.0
    original_n_atoms: int = 0
    shrunk_n_atoms: int | None = None
    shrunk_case: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        for key in ("max_energy_diff", "max_force_diff", "max_pos_diff", "max_vel_diff"):
            val = data[key]
            if isinstance(val, float) and not math.isfinite(val):
                data[key] = str(val)
        return data


@dataclass
class ShrinkResult:
    """Output of domain-aware counterexample minimization."""

    original: FuzzCase
    minimal: FuzzCase
    failure_tag: str
    evals: int
    steps: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "original": self.original.to_dict(),
            "minimal": self.minimal.to_dict(),
            "failure_tag": self.failure_tag,
            "evals": self.evals,
            "steps": self.steps,
        }


@dataclass
class CampaignStats:
    """Summary statistics across a differential fuzzing campaign."""

    seeds_per_family: int
    total_cases: int
    opencl_enabled: bool
    external_engines: dict[str, str | None]
    per_family: dict[str, dict[str, Any]]
    genuine_bugs: list[Discrepancy]
    documented_regimes: list[Discrepancy]
    duration_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "seeds_per_family": self.seeds_per_family,
            "total_cases": self.total_cases,
            "opencl_enabled": self.opencl_enabled,
            "external_engines": dict(self.external_engines),
            "per_family": self.per_family,
            "genuine_bugs": [d.to_dict() for d in self.genuine_bugs],
            "documented_regimes": [d.to_dict() for d in self.documented_regimes],
            "duration_s": self.duration_s,
        }

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, allow_nan=False)
