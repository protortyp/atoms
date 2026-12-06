"""Validated molecular system definitions and presets for the high-level `atoms` SDK."""

from __future__ import annotations

import math
import operator
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from atoms.ewald import (
    EwaldBuffers,
    ewald_choose_parameters,
    ewald_energy_forces_wp,
    ewald_forces_autodiff,
)
from atoms.forcefield import (
    AMBER_TERM_NAMES,
    DEFAULT_COULOMB14_SCALE,
    DEFAULT_LJ14_SCALE,
    AmberBuffers,
    AmberSystem,
    BatchedAmberResult,
    amber_batch_energy_forces,
    amber_batch_forces_autodiff,
)
from atoms.pbc import (
    BoxLike,
    DTypeLike,
    compute_cell_grid,
    ensure_no_bool,
    resolve_dtype,
    validate_box,
    validate_positions_array,
    wrap_positions_host,
)
from atoms.sdk.io import read_pdb_water
from atoms.spme import (
    SPCE_M_H,
    SPCE_M_O,
    SPCE_R0_NM,
    SPCE_THETA0_RAD,
    SPMEBuffers,
    spme_choose_parameters,
    spme_energy_forces_wp,
    spme_forces_autodiff,
)

ARGON_MASS_DA = 39.948
_AVOGADRO = 6.02214076e23
_DEFAULT_ARGON_FCC_SPACING_NM = 0.572
_DEFAULT_ARGON_SC_SPACING_NM = 0.42
_EXACT_OVERLAP_TOL_NM = 1e-12
_VALID_LJ_METHODS = frozenset({"auto", "naive", "cell_list", "verlet"})
_VALID_ELECTROSTATICS = frozenset({"cutoff", "ewald", "spme"})


def _to_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool.")
    return int(operator.index(val))


def _validate_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean, got {type(val).__name__}.")
    return bool(val)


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


def _validate_tol(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0 or f >= 0.5:
        raise ValueError(f"{name} must be finite and satisfy 0 < {name} < 0.5, got {val!r}.")
    return f


def _validate_masses(
    masses: Any,
    n_atoms: int,
    *,
    allow_scalar: bool = False,
) -> np.ndarray:
    ensure_no_bool(masses, "masses")
    arr = np.asarray(masses, dtype=np.float64)
    if allow_scalar and arr.ndim == 0:
        m = float(arr.item())
        if not math.isfinite(m) or m <= 0.0:
            raise ValueError("masses must contain only finite positive numbers.")
        return np.full(n_atoms, m, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] != n_atoms:
        raise ValueError(f"masses must have shape ({n_atoms},), got {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("masses must contain only finite positive numbers.")
    return np.ascontiguousarray(arr)


def _check_group_overlaps(
    positions: np.ndarray,
    indices: np.ndarray,
    box_arr: np.ndarray,
    tol: float,
) -> None:
    m = int(indices.shape[0])
    if m < 2:
        return
    tol2 = tol * tol
    pts = positions[indices]
    chunk = 64
    for start in range(0, m, chunk):
        end = min(m, start + chunk)
        diff = pts[start:end, None, :] - pts[None, :, :]
        diff -= box_arr * np.rint(diff / box_arr)
        r2 = np.sum(diff * diff, axis=2)
        for local_i in range(end - start):
            r2[local_i, start + local_i] = np.inf
        idx_flat = int(np.argmin(r2))
        min_r2 = float(r2.flat[idx_flat])
        if min_r2 < tol2:
            local_i, j = divmod(idx_flat, m)
            i = start + local_i
            a, b = sorted((int(indices[i]), int(indices[j])))
            raise ValueError(
                f"Overlapping atoms detected: atoms {a} and {b} coincide at periodic distance "
                f"{math.sqrt(max(0.0, min_r2)):.3e} nm."
            )


def _check_no_exact_overlaps(
    positions: np.ndarray,
    box: tuple[float, float, float],
    tol: float = _EXACT_OVERLAP_TOL_NM,
) -> None:
    """Reject periodic configurations where two distinct atoms coincide within `tol` nm."""
    n = int(positions.shape[0])
    if n < 2:
        return
    box_arr = np.asarray(box, dtype=np.float64)
    if n <= 256:
        _check_group_overlaps(positions, np.arange(n, dtype=np.int64), box_arr, tol)
        return

    # Spatial hashing across all 8 half-cell shifts guarantees every pair closer than
    # cell_width / 4 shares a bin in at least one pass without O(N^2) pairwise checks.
    w = wrap_positions_host(positions, box, dtype=np.float64)
    cell_target = max(1e-5, 1000.0 * tol)
    lx, ly, lz = box
    mx = min(100_000, max(1, int(lx / cell_target)))
    my = min(100_000, max(1, int(ly / cell_target)))
    mz = min(100_000, max(1, int(lz / cell_target)))
    sx_vals = (0.0,) if mx == 1 else (0.0, 0.5)
    sy_vals = (0.0,) if my == 1 else (0.0, 0.5)
    sz_vals = (0.0,) if mz == 1 else (0.0, 0.5)
    scale_x = mx / lx
    scale_y = my / ly
    scale_z = mz / lz

    for sx in sx_vals:
        cx = np.floor(w[:, 0] * scale_x + sx).astype(np.int64) % mx
        for sy in sy_vals:
            cy = np.floor(w[:, 1] * scale_y + sy).astype(np.int64) % my
            cxy = (cx * my + cy) * mz
            for sz in sz_vals:
                cz = np.floor(w[:, 2] * scale_z + sz).astype(np.int64) % mz
                keys = cxy + cz
                order = np.argsort(keys, kind="mergesort")
                sorted_keys = keys[order]
                same = sorted_keys[1:] == sorted_keys[:-1]
                if not np.any(same):
                    continue
                dup_pos = np.flatnonzero(same)
                splits = np.flatnonzero(np.diff(dup_pos) > 1) + 1
                starts = np.concatenate(([dup_pos[0]], dup_pos[splits]))
                ends = np.concatenate((dup_pos[splits - 1] + 1, [dup_pos[-1] + 1]))
                for s, e in zip(starts, ends, strict=True):
                    _check_group_overlaps(positions, order[s : e + 1], box_arr, tol)


def _validate_str_tuple(
    values: Sequence[str] | None,
    n_atoms: int,
    field: str,
) -> tuple[str, ...] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{field} must be a sequence of strings, not {type(values).__name__}.")
    items = tuple(values)
    if len(items) != n_atoms:
        raise ValueError(f"{field} length {len(items)} != n_atoms {n_atoms}.")
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field} entries must be non-empty strings, got {item!r}.")
    return items


def _validate_int_tuple(
    values: Sequence[int] | None,
    n_atoms: int,
    field: str,
) -> tuple[int, ...] | None:
    if values is None:
        return None
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{field} must be a sequence of integers, not {type(values).__name__}.")
    items = tuple(_to_int(v, field) for v in values)
    if len(items) != n_atoms:
        raise ValueError(f"{field} length {len(items)} != n_atoms {n_atoms}.")
    return items


def _validate_ignored_forces(values: Collection[str]) -> frozenset[str]:
    if isinstance(values, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(
            "ignore_unsupported_forces must be a collection of force class names, "
            f"not {type(values).__name__}."
        )
    out: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"ignore_unsupported_forces entries must be non-empty strings, got {item!r}."
            )
        out.append(item.strip())
    return frozenset(out)


def _import_openmm() -> tuple[Any, Any, Any]:
    try:
        import openmm
        from openmm import app, unit
    except ImportError as exc:
        raise ImportError(
            "OpenMM is required for MolecularSystem.from_openmm, from_pdb, and "
            "alanine_dipeptide. Install `openmm` to use these constructors."
        ) from exc
    return openmm, app, unit


@dataclass
class LJSystem:
    """Periodic single-component Lennard-Jones system in native units (nm, kJ/mol, Da)."""

    positions: np.ndarray
    masses: float | np.ndarray
    box: tuple[float, float, float]
    epsilon: float
    sigma: float
    rc: float
    shifted: bool = True
    method: str = "verlet"
    r_skin: float | None = None
    elements: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        self.positions = validate_positions_array(self.positions, np.dtype(np.float64))
        n_atoms = int(self.positions.shape[0])
        if n_atoms < 1:
            raise ValueError("LJSystem requires at least 1 atom.")
        self.masses = _validate_masses(self.masses, n_atoms, allow_scalar=True)
        self.box = validate_box(self.box)
        self.epsilon = _validate_nonneg_float(self.epsilon, "epsilon")
        self.sigma = _validate_nonneg_float(self.sigma, "sigma")
        self.rc = _validate_pos_float(self.rc, "rc")
        if min(self.box) <= 2.0 * self.rc:
            raise ValueError(
                f"Box too small for LJ cutoff: min(box) ({min(self.box):.4f}) "
                f"must be > 2 * rc ({2.0 * self.rc:.4f})."
            )
        self.shifted = _validate_bool(self.shifted, "shifted")
        if not isinstance(self.method, str) or self.method not in _VALID_LJ_METHODS:
            raise ValueError(
                f"method must be one of {sorted(_VALID_LJ_METHODS)}, got {self.method!r}."
            )
        if self.r_skin is not None:
            self.r_skin = _validate_nonneg_float(self.r_skin, "r_skin")
        if (
            self.method == "verlet"
            and self.r_skin is not None
            and 2.0 * (self.rc + self.r_skin) >= min(self.box)
        ):
            raise ValueError(
                f"Box too small for Verlet neighbor-list skin: rc + r_skin "
                f"({self.rc + self.r_skin:.4f}) must be < min(box)/2 "
                f"({0.5 * min(self.box):.4f})."
            )
        if self.method == "cell_list":
            if min(self.box) < 3.0 * self.rc:
                raise ValueError(
                    f"Box too small for cell_list method: min(box) ({min(self.box):.4f}) "
                    f"must be >= 3 * rc ({3.0 * self.rc:.4f})."
                )
            compute_cell_grid(self.box, self.rc)
        self.elements = _validate_str_tuple(self.elements, n_atoms, "elements")
        if n_atoms >= 2:
            _check_no_exact_overlaps(self.positions, self.box)

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])

    @property
    def names(self) -> tuple[str, ...]:
        if self.elements is not None:
            return tuple(e.upper() for e in self.elements)
        return ("LJ",) * self.n_atoms

    @property
    def residue_names(self) -> tuple[str, ...]:
        if self.elements is not None:
            return tuple(e.strip().upper()[:3] for e in self.elements)
        return ("LJ",) * self.n_atoms

    @property
    def residue_ids(self) -> tuple[int, ...]:
        return tuple(range(1, self.n_atoms + 1))

    @property
    def chain_ids(self) -> tuple[str, ...]:
        return ("A",) * self.n_atoms

    @property
    def lj_params(self) -> dict[str, Any]:
        return {
            "epsilon": self.epsilon,
            "sigma": self.sigma,
            "rc": self.rc,
            "shifted": self.shifted,
        }

    def wrapped(self) -> LJSystem:
        """Return a copy with coordinates wrapped into `[0, L)` along each periodic axis."""
        wrapped_pos = wrap_positions_host(self.positions, self.box, dtype=np.float64)
        return LJSystem(
            positions=wrapped_pos,
            masses=np.asarray(self.masses, dtype=np.float64).copy(),
            box=self.box,
            epsilon=self.epsilon,
            sigma=self.sigma,
            rc=self.rc,
            shifted=self.shifted,
            method=self.method,
            r_skin=self.r_skin,
            elements=self.elements,
        )

    def __repr__(self) -> str:
        box_s = f"({self.box[0]:.3f}, {self.box[1]:.3f}, {self.box[2]:.3f})"
        return (
            f"LJSystem(n_atoms={self.n_atoms}, box={box_s} nm, "
            f"epsilon={self.epsilon:g}, sigma={self.sigma:g}, rc={self.rc:g}, "
            f"shifted={self.shifted}, method={self.method!r})"
        )

    @classmethod
    def from_lattice(
        cls,
        n_side: int = 6,
        *,
        lattice: str = "fcc",
        spacing: float | None = None,
        density_g_cm3: float | None = None,
        mass: float = ARGON_MASS_DA,
        epsilon: float = 0.996,
        sigma: float = 0.3405,
        rc: float = 0.85,
        element: str = "Ar",
        shifted: bool = True,
        method: str = "verlet",
        r_skin: float | None = None,
    ) -> LJSystem:
        """Build a periodic FCC (`4 * n_side^3`) or SC (`n_side^3`) monatomic LJ lattice."""
        n_side_i = _to_int(n_side, "n_side")
        if n_side_i < 1:
            raise ValueError(f"n_side must be >= 1, got {n_side_i}.")
        if not isinstance(lattice, str) or lattice not in ("fcc", "sc"):
            raise ValueError(f"lattice must be 'fcc' or 'sc', got {lattice!r}.")
        mass_f = _validate_pos_float(mass, "mass")
        if not isinstance(element, str) or not element.strip():
            raise ValueError(f"element must be a non-empty string, got {element!r}.")
        if spacing is not None and density_g_cm3 is not None:
            raise ValueError("Specify at most one of `spacing` or `density_g_cm3`, not both.")

        if density_g_cm3 is not None:
            rho = _validate_pos_float(density_g_cm3, "density_g_cm3")
            n_per_cell = 4 if lattice == "fcc" else 1
            a = (((n_per_cell * mass_f) / _AVOGADRO) / (rho * 1e-21)) ** (1.0 / 3.0)
        elif spacing is not None:
            a = _validate_pos_float(spacing, "spacing")
        else:
            a = _DEFAULT_ARGON_FCC_SPACING_NM if lattice == "fcc" else _DEFAULT_ARGON_SC_SPACING_NM

        ix = np.arange(n_side_i, dtype=np.float64)
        gx, gy, gz = np.meshgrid(ix, ix, ix, indexing="ij")
        origins = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=1)

        if lattice == "fcc":
            basis = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [0.0, 0.5, 0.5],
                    [0.5, 0.0, 0.5],
                    [0.5, 0.5, 0.0],
                ],
                dtype=np.float64,
            )
            positions = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a
        else:
            positions = (origins + 0.5) * a

        positions = np.ascontiguousarray(positions, dtype=np.float64)
        box_len = n_side_i * a
        box = (box_len, box_len, box_len)
        n_atoms = int(positions.shape[0])
        masses = np.full(n_atoms, mass_f, dtype=np.float64)
        elements = (element.strip(),) * n_atoms
        return cls(
            positions=positions,
            masses=masses,
            box=box,
            epsilon=epsilon,
            sigma=sigma,
            rc=rc,
            shifted=shifted,
            method=method,
            r_skin=r_skin,
            elements=elements,
        )

    @classmethod
    def argon(
        cls,
        n_side: int = 6,
        *,
        spacing: float | None = None,
        density_g_cm3: float | None = None,
        lattice: str = "fcc",
        epsilon: float = 0.996,
        sigma: float = 0.3405,
        rc: float = 0.85,
        shifted: bool = True,
        method: str = "verlet",
        r_skin: float | None = None,
    ) -> LJSystem:
        """Build a periodic FCC (`4 * n_side^3` atoms) or SC (`n_side^3` atoms) Argon box."""
        return cls.from_lattice(
            n_side=n_side,
            lattice=lattice,
            spacing=spacing,
            density_g_cm3=density_g_cm3,
            mass=ARGON_MASS_DA,
            epsilon=epsilon,
            sigma=sigma,
            rc=rc,
            element="Ar",
            shifted=shifted,
            method=method,
            r_skin=r_skin,
        )


def unwrap_water_molecules(
    positions: ArrayLike,
    box: BoxLike,
) -> np.ndarray:
    """Place each water molecule's H1 and H2 at the minimum-image displacement from its O."""
    pos = validate_positions_array(positions, np.dtype(np.float64)).copy()
    n_atoms = int(pos.shape[0])
    if n_atoms % 3 != 0:
        raise ValueError(f"Water positions must have 3*M atoms, got {n_atoms}.")
    box_arr = np.asarray(validate_box(box), dtype=np.float64)
    if n_atoms == 0:
        return np.ascontiguousarray(pos, dtype=np.float64)
    o = pos[0::3]
    shift1 = np.rint((pos[1::3] - o) / box_arr)
    shift2 = np.rint((pos[2::3] - o) / box_arr)
    # Subtracting integer box multiples preserves bit-exact coordinates when molecules are already whole.
    pos[1::3] = pos[1::3] - box_arr * shift1
    pos[2::3] = pos[2::3] - box_arr * shift2
    return np.ascontiguousarray(pos, dtype=np.float64)


@dataclass
class WaterSystem:
    """Periodic flexible SPC/E water system (O-H-H atom ordering) for SPME MD."""

    positions: np.ndarray
    box: tuple[float, float, float]
    rc: float = 0.9
    tol: float = 5e-4
    r_skin: float = 0.135
    r_oh_pad: float = 0.12
    order: int = 5
    grid: tuple[int, int, int] | None = None
    alpha: float | None = None
    max_neighbors: int = 384

    def __post_init__(self) -> None:
        self.positions = validate_positions_array(self.positions, np.dtype(np.float64))
        n_atoms = int(self.positions.shape[0])
        if n_atoms == 0 or n_atoms % 3 != 0:
            raise ValueError(f"WaterSystem requires 3*M atoms (M >= 1), got {n_atoms}.")
        self.box = validate_box(self.box)
        self.positions = unwrap_water_molecules(self.positions, self.box)
        self.rc = _validate_pos_float(self.rc, "rc")
        self.tol = _validate_tol(self.tol, "tol")
        self.r_skin = _validate_pos_float(self.r_skin, "r_skin")
        self.r_oh_pad = _validate_pos_float(self.r_oh_pad, "r_oh_pad")

        rc_mol = self.rc + 2.0 * self.r_oh_pad
        if rc_mol >= 0.5 * min(self.box):
            raise ValueError(
                f"Box too small for molecule-level cutoff: rc + 2*r_oh_pad ({rc_mol:.4f}) "
                f"must be < min(box)/2 ({0.5 * min(self.box):.4f})."
            )

        self.order = _to_int(self.order, "order")
        if self.order not in (4, 5):
            raise ValueError(f"order must be 4 or 5, got {self.order}.")

        if self.grid is not None:
            if isinstance(self.grid, (str, bytes, bytearray, memoryview, Mapping)):
                raise TypeError(f"grid must be a 3-element sequence, not {type(self.grid).__name__}.")
            grid_seq = tuple(self.grid)
            if len(grid_seq) != 3:
                raise ValueError(f"grid must have length 3, got {len(grid_seq)}.")
            kx = _to_int(grid_seq[0], "grid[0]")
            ky = _to_int(grid_seq[1], "grid[1]")
            kz = _to_int(grid_seq[2], "grid[2]")
            for ax, dim in enumerate((kx, ky, kz)):
                if dim < self.order:
                    raise ValueError(f"grid[{ax}] ({dim}) must be >= order ({self.order}).")
            self.grid = (kx, ky, kz)

        if self.alpha is not None:
            self.alpha = _validate_pos_float(self.alpha, "alpha")

        self.max_neighbors = _to_int(self.max_neighbors, "max_neighbors")
        if self.max_neighbors < 1:
            raise ValueError(f"max_neighbors must be >= 1, got {self.max_neighbors}.")

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_molecules(self) -> int:
        return int(self.positions.shape[0]) // 3

    @property
    def masses(self) -> np.ndarray:
        return np.tile(np.array([SPCE_M_O, SPCE_M_H, SPCE_M_H], dtype=np.float64), self.n_molecules)

    @property
    def elements(self) -> tuple[str, ...]:
        return ("O", "H", "H") * self.n_molecules

    @property
    def names(self) -> tuple[str, ...]:
        return ("O", "H1", "H2") * self.n_molecules

    @property
    def residue_names(self) -> tuple[str, ...]:
        return ("HOH",) * self.n_atoms

    @property
    def residue_ids(self) -> tuple[int, ...]:
        return tuple(m + 1 for m in range(self.n_molecules) for _ in range(3))

    @property
    def chain_ids(self) -> tuple[str, ...]:
        return ("A",) * self.n_atoms

    def __repr__(self) -> str:
        box_s = f"({self.box[0]:.3f}, {self.box[1]:.3f}, {self.box[2]:.3f})"
        return (
            f"WaterSystem(n_molecules={self.n_molecules}, n_atoms={self.n_atoms}, "
            f"box={box_s} nm, rc={self.rc:g}, tol={self.tol:g}, order={self.order})"
        )

    @classmethod
    def spce(
        cls,
        n_side: int = 8,
        *,
        spacing: float | None = None,
        density_g_cm3: float | None = None,
        randomize_orientations: bool = True,
        seed: int = 0,
        rc: float = 0.9,
        tol: float = 5e-4,
        **kwargs: Any,
    ) -> WaterSystem:
        """Build `n_side^3` flexible SPC/E water molecules on a periodic cubic grid."""
        n_side_i = _to_int(n_side, "n_side")
        if n_side_i < 1:
            raise ValueError(f"n_side must be >= 1, got {n_side_i}.")
        if spacing is not None and density_g_cm3 is not None:
            raise ValueError("Specify at most one of `spacing` or `density_g_cm3`, not both.")
        if density_g_cm3 is not None:
            rho = _validate_pos_float(density_g_cm3, "density_g_cm3")
            spacing_f = ((18.01528 / 6.02214076e23) / (rho * 1e-21)) ** (1.0 / 3.0)
        elif spacing is not None:
            spacing_f = _validate_pos_float(spacing, "spacing")
        else:
            spacing_f = 0.31
        rand_orient = _validate_bool(randomize_orientations, "randomize_orientations")
        seed_i = _to_int(seed, "seed")

        box_len = n_side_i * spacing_f
        box = (box_len, box_len, box_len)

        ix = np.arange(n_side_i, dtype=np.float64)
        gx, gy, gz = np.meshgrid(ix, ix, ix, indexing="ij")
        centers = (np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=1) + 0.5) * spacing_f
        n_mol = int(centers.shape[0])

        half_theta = 0.5 * SPCE_THETA0_RAD
        s_diag = SPCE_R0_NM * math.sin(half_theta) / math.sqrt(2.0)
        c_z = SPCE_R0_NM * math.cos(half_theta)
        local_geom = np.array(
            [
                [0.0, 0.0, 0.0],
                [s_diag, s_diag, c_z],
                [-s_diag, -s_diag, c_z],
            ],
            dtype=np.float64,
        )
        if rand_orient:
            # Uniform SO(3) rotations via unit quaternions break cubic crystal symmetry so
            # steepest descent and MD relax directly into a disordered liquid state.
            rng = np.random.default_rng(seed_i)
            q = rng.normal(size=(n_mol, 4))
            norms = np.linalg.norm(q, axis=1, keepdims=True)
            bad = norms[:, 0] < 1e-12
            while np.any(bad):
                q[bad] = rng.normal(size=(int(np.sum(bad)), 4))
                norms = np.linalg.norm(q, axis=1, keepdims=True)
                bad = norms[:, 0] < 1e-12
            q /= norms
            w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            rot = np.empty((n_mol, 3, 3), dtype=np.float64)
            rot[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
            rot[:, 0, 1] = 2.0 * (x * y - z * w)
            rot[:, 0, 2] = 2.0 * (x * z + y * w)
            rot[:, 1, 0] = 2.0 * (x * y + z * w)
            rot[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
            rot[:, 1, 2] = 2.0 * (y * z - x * w)
            rot[:, 2, 0] = 2.0 * (x * z - y * w)
            rot[:, 2, 1] = 2.0 * (y * z + x * w)
            rot[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
            mol_offsets = np.einsum("mij,kj->mki", rot, local_geom)
            positions = (centers[:, None, :] + mol_offsets).reshape(-1, 3)
        else:
            positions = (centers[:, None, :] + local_geom[None, :, :]).reshape(-1, 3)
        positions = np.ascontiguousarray(positions, dtype=np.float64)
        return cls(positions=positions, box=box, rc=rc, tol=tol, **kwargs)

    @classmethod
    def from_pdb(
        cls,
        path: str | Path,
        *,
        box: tuple[float, float, float] | None = None,
        **kwargs: Any,
    ) -> WaterSystem:
        """Load O-H-H water coordinates and optional CRYST1 box from a PDB file."""
        positions, pdb_box = read_pdb_water(path)
        resolved_box = box if box is not None else pdb_box
        if resolved_box is None:
            raise ValueError(
                f"No CRYST1 box found in {path}; provide `box=(Lx, Ly, Lz)` explicitly."
            )
        return cls(positions=positions, box=resolved_box, **kwargs)


def _extract_openmm_box(omm_system: Any, unit_mod: Any) -> tuple[float, float, float]:
    vecs = omm_system.getDefaultPeriodicBoxVectors()
    mat = np.array(
        [[vecs[i][j].value_in_unit(unit_mod.nanometer) for j in range(3)] for i in range(3)],
        dtype=np.float64,
    )
    lx, ly, lz = float(mat[0, 0]), float(mat[1, 1]), float(mat[2, 2])
    tol = 1e-9 * max(abs(lx), abs(ly), abs(lz), 1.0)
    off_diag = (mat[0, 1], mat[0, 2], mat[1, 0], mat[1, 2], mat[2, 0], mat[2, 1])
    if any(abs(v) > tol for v in off_diag):
        raise ValueError("Only orthorhombic periodic box vectors are supported.")
    return validate_box((lx, ly, lz))


def _validate_and_infer_14_scales(
    pairs14_raw: list[tuple[int, int, float, float, float]],
    charges: list[float],
    sigmas: list[float],
    epsilons: list[float],
) -> tuple[float, float]:
    lj_ratios: list[float] = []
    coul_ratios: list[float] = []
    for i, j, qp_val, sig_val, ep_val in pairs14_raw:
        if ep_val < 0.0:
            raise NotImplementedError(
                f"Negative 1-4 LJ epsilon ({ep_val:g} kJ/mol) on pair ({i}, {j}) "
                "is not supported by atoms.MolecularSystem."
            )
        e_comb = math.sqrt(epsilons[i] * epsilons[j])
        if ep_val > 0.0:
            expected_sig = 0.5 * (sigmas[i] + sigmas[j])
            if abs(sig_val - expected_sig) > 1e-5:
                raise NotImplementedError(
                    f"Custom 1-4 LJ sigma on pair ({i}, {j}) ({sig_val:.6g} nm != "
                    f"Lorentz-Berthelot {expected_sig:.6g} nm, e.g. CHARMM NBFIX) "
                    "is not supported by atoms.MolecularSystem."
                )
            if e_comb <= 0.0:
                raise NotImplementedError(
                    f"Non-zero 1-4 LJ epsilon ({ep_val:g} kJ/mol) on zero-epsilon pair ({i}, {j}) "
                    "cannot be represented with a uniform lj14_scale."
                )
            lj_ratios.append(ep_val / e_comb)
        elif e_comb > 0.0:
            lj_ratios.append(0.0)

        q_prod = charges[i] * charges[j]
        if abs(qp_val) > 0.0:
            if abs(q_prod) <= 1e-12:
                raise NotImplementedError(
                    f"Non-zero 1-4 charge product ({qp_val:g} e^2) on uncharged pair ({i}, {j}) "
                    "cannot be represented with a uniform coulomb14_scale."
                )
            ratio_q = qp_val / q_prod
            if ratio_q < 0.0:
                raise NotImplementedError(
                    f"Negative 1-4 Coulomb scale ({ratio_q:g}) on pair ({i}, {j}) "
                    "is not supported by atoms.MolecularSystem."
                )
            coul_ratios.append(ratio_q)
        elif abs(q_prod) > 1e-12:
            coul_ratios.append(0.0)

    lj_scale = DEFAULT_LJ14_SCALE
    if lj_ratios:
        mean_lj = float(np.mean(lj_ratios))
        tol_lj = 1e-4 * max(1.0, abs(mean_lj))
        if any(abs(r - mean_lj) > tol_lj for r in lj_ratios):
            raise NotImplementedError(
                f"Non-uniform 1-4 LJ scaling factors in OpenMM NonbondedForce "
                f"(range [{min(lj_ratios):.6g}, {max(lj_ratios):.6g}]); "
                "atoms.MolecularSystem requires a single uniform lj14_scale."
            )
        lj_scale = DEFAULT_LJ14_SCALE if abs(mean_lj - DEFAULT_LJ14_SCALE) <= 1e-6 else mean_lj

    coul_scale = DEFAULT_COULOMB14_SCALE
    if coul_ratios:
        mean_coul = float(np.mean(coul_ratios))
        tol_coul = 1e-4 * max(1.0, abs(mean_coul))
        if any(abs(r - mean_coul) > tol_coul for r in coul_ratios):
            raise NotImplementedError(
                f"Non-uniform 1-4 Coulomb scaling factors in OpenMM NonbondedForce "
                f"(range [{min(coul_ratios):.6g}, {max(coul_ratios):.6g}]); "
                "atoms.MolecularSystem requires a single uniform coulomb14_scale."
            )
        coul_scale = (
            DEFAULT_COULOMB14_SCALE
            if abs(mean_coul - DEFAULT_COULOMB14_SCALE) <= 1e-6
            else mean_coul
        )

    return lj_scale, coul_scale


def _parse_openmm_res_id(residue: Any) -> int:
    raw = str(getattr(residue, "id", "")).strip()
    try:
        return int(raw)
    except ValueError:
        return int(residue.index) + 1


def _parse_openmm_chain_id(chain: Any) -> str:
    raw = str(getattr(chain, "id", "") or "").strip()
    return raw if raw else "A"


def _build_ala2_openmm_topology(app: Any) -> Any:
    top = app.Topology()
    chain = top.addChain("A")

    r_ace = top.addResidue("ACE", chain)
    ace_specs = [
        ("HH31", app.element.hydrogen),
        ("CH3", app.element.carbon),
        ("HH32", app.element.hydrogen),
        ("HH33", app.element.hydrogen),
        ("C", app.element.carbon),
        ("O", app.element.oxygen),
    ]
    ace_atoms = [top.addAtom(name, elem, r_ace) for name, elem in ace_specs]
    for a, b in ((0, 1), (1, 2), (1, 3), (1, 4), (4, 5)):
        top.addBond(ace_atoms[a], ace_atoms[b])

    r_ala = top.addResidue("ALA", chain)
    ala_specs = [
        ("N", app.element.nitrogen),
        ("H", app.element.hydrogen),
        ("CA", app.element.carbon),
        ("HA", app.element.hydrogen),
        ("CB", app.element.carbon),
        ("HB1", app.element.hydrogen),
        ("HB2", app.element.hydrogen),
        ("HB3", app.element.hydrogen),
        ("C", app.element.carbon),
        ("O", app.element.oxygen),
    ]
    ala_atoms = [top.addAtom(name, elem, r_ala) for name, elem in ala_specs]
    for a, b in ((0, 1), (0, 2), (2, 3), (2, 4), (2, 8), (4, 5), (4, 6), (4, 7), (8, 9)):
        top.addBond(ala_atoms[a], ala_atoms[b])

    r_nme = top.addResidue("NME", chain)
    nme_specs = [
        ("N", app.element.nitrogen),
        ("H", app.element.hydrogen),
        ("CH3", app.element.carbon),
        ("HH31", app.element.hydrogen),
        ("HH32", app.element.hydrogen),
        ("HH33", app.element.hydrogen),
    ]
    nme_atoms = [top.addAtom(name, elem, r_nme) for name, elem in nme_specs]
    for a, b in ((0, 1), (0, 2), (2, 3), (2, 4), (2, 5)):
        top.addBond(nme_atoms[a], nme_atoms[b])

    top.addBond(ace_atoms[4], ala_atoms[0])
    top.addBond(ala_atoms[8], nme_atoms[0])
    return top


def _initial_trans_l_ala2_positions() -> np.ndarray:
    """Extended trans L-Ala2 coordinates (nm) in the C5 basin with positive CORN volume at CA."""
    return np.array(
        [
            [-0.280, -0.080, 0.000],
            [-0.220, 0.010, 0.000],
            [-0.255, 0.070, 0.085],
            [-0.255, 0.070, -0.085],
            [-0.075, -0.020, 0.000],
            [-0.035, -0.135, 0.000],
            [0.010, 0.085, 0.000],
            [-0.025, 0.180, 0.000],
            [0.155, 0.070, 0.000],
            [0.185, 0.015, -0.090],
            [0.215, 0.210, 0.000],
            [0.325, 0.200, 0.000],
            [0.180, 0.265, 0.090],
            [0.180, 0.265, -0.090],
            [0.210, -0.020, 0.110],
            [0.145, -0.115, 0.155],
            [0.335, 0.010, 0.150],
            [0.385, 0.085, 0.105],
            [0.405, -0.060, 0.260],
            [0.505, -0.020, 0.275],
            [0.350, -0.050, 0.355],
            [0.410, -0.165, 0.235],
        ],
        dtype=np.float64,
    )


@dataclass
class MolecularSystem:
    """AMBER biomolecular system with coordinates, masses, electrostatics, and metadata."""

    amber: AmberSystem
    positions: np.ndarray
    masses: np.ndarray
    box: tuple[float, float, float] | None = None
    rc: float | None = None
    electrostatics: str = "cutoff"
    ewald_tol: float = 5e-4
    certified_ewald: bool = False
    elements: tuple[str, ...] | None = None
    names: tuple[str, ...] | None = None
    residue_names: tuple[str, ...] | None = None
    residue_ids: tuple[int, ...] | None = None
    chain_ids: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.amber, AmberSystem):
            raise TypeError(f"amber must be an AmberSystem, got {type(self.amber).__name__}.")
        n_atoms = self.amber.n_atoms
        self.positions = validate_positions_array(self.positions, np.dtype(np.float64))
        if int(self.positions.shape[0]) != n_atoms:
            raise ValueError(
                f"positions has {self.positions.shape[0]} atoms, expected {n_atoms} from amber."
            )
        self.masses = _validate_masses(self.masses, n_atoms)
        if self.box is not None:
            self.box = validate_box(self.box)
        if self.rc is not None:
            self.rc = _validate_pos_float(self.rc, "rc")
        if self.box is not None and self.rc is not None and self.rc > 0.5 * min(self.box):
            raise ValueError(
                f"rc ({self.rc:.4f}) must satisfy rc <= min(box)/2 ({0.5 * min(self.box):.4f})."
            )
        if not isinstance(self.electrostatics, str) or self.electrostatics not in _VALID_ELECTROSTATICS:
            raise ValueError(
                f"electrostatics must be one of {sorted(_VALID_ELECTROSTATICS)}, "
                f"got {self.electrostatics!r}."
            )
        if self.electrostatics in ("ewald", "spme"):
            if self.box is None:
                raise ValueError(f"electrostatics={self.electrostatics!r} requires a periodic box.")
            if self.rc is None:
                raise ValueError(f"electrostatics={self.electrostatics!r} requires a cutoff `rc`.")
        self.ewald_tol = _validate_tol(self.ewald_tol, "ewald_tol")
        self.certified_ewald = _validate_bool(self.certified_ewald, "certified_ewald")
        self.elements = _validate_str_tuple(self.elements, n_atoms, "elements")
        self.names = _validate_str_tuple(self.names, n_atoms, "names")
        self.residue_names = _validate_str_tuple(self.residue_names, n_atoms, "residue_names")
        self.residue_ids = _validate_int_tuple(self.residue_ids, n_atoms, "residue_ids")
        self.chain_ids = _validate_str_tuple(self.chain_ids, n_atoms, "chain_ids")

    @property
    def n_atoms(self) -> int:
        return self.amber.n_atoms

    def __repr__(self) -> str:
        box_s = (
            f"({self.box[0]:.3f}, {self.box[1]:.3f}, {self.box[2]:.3f}) nm"
            if self.box is not None
            else "None"
        )
        rc_s = f"{self.rc:g}" if self.rc is not None else "None"
        return (
            f"MolecularSystem(n_atoms={self.n_atoms}, bonds={len(self.amber.bonds)}, "
            f"angles={len(self.amber.angles)}, dihedrals={len(self.amber.dihedrals)}, "
            f"box={box_s}, rc={rc_s}, electrostatics={self.electrostatics!r})"
        )

    @classmethod
    def from_openmm(
        cls,
        omm_system: Any,
        positions: Any,
        *,
        topology: Any = None,
        box: BoxLike | None = None,
        rc: float | None = None,
        electrostatics: str = "auto",
        ewald_tol: float | None = None,
        certified_ewald: bool = False,
        ignore_unsupported_forces: Collection[str] = (),
        warn_dispersion_correction: bool = True,
    ) -> MolecularSystem:
        """Convert an OpenMM `System` and positions (nm or Quantity) into `MolecularSystem`."""
        openmm, _, unit = _import_openmm()

        if not isinstance(electrostatics, str) or (
            electrostatics != "auto" and electrostatics not in _VALID_ELECTROSTATICS
        ):
            raise ValueError(
                f"electrostatics must be 'auto' or one of {sorted(_VALID_ELECTROSTATICS)}, "
                f"got {electrostatics!r}."
            )
        if ewald_tol is not None:
            ewald_tol = _validate_tol(ewald_tol, "ewald_tol")
        ignored_forces = _validate_ignored_forces(ignore_unsupported_forces)
        warn_disp = _validate_bool(warn_dispersion_correction, "warn_dispersion_correction")

        if isinstance(positions, unit.Quantity):
            pos_nm = np.asarray(positions.value_in_unit(unit.nanometer), dtype=np.float64)
        else:
            pos_nm = np.asarray(positions, dtype=np.float64)

        n_atoms = int(omm_system.getNumParticles())
        virtual_count = sum(1 for i in range(n_atoms) if omm_system.isVirtualSite(i))
        if virtual_count > 0:
            raise NotImplementedError(
                f"OpenMM System contains {virtual_count} virtual site(s) (e.g., TIP4P/TIP5P), "
                "which are not supported by atoms.MolecularSystem."
            )

        n_constraints = int(omm_system.getNumConstraints())
        if n_constraints > 0:
            raise NotImplementedError(
                f"OpenMM System contains {n_constraints} distance constraint(s), "
                "which are not supported by atoms.MolecularSystem; "
                "pass rigidWater=False, constraints=None to ForceField.createSystem(...)."
            )

        masses = np.array(
            [omm_system.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_atoms)],
            dtype=np.float64,
        )

        bonds: list[tuple[int, int, float, float]] = []
        angles: list[tuple[int, int, int, float, float]] = []
        dihedrals: list[tuple[int, int, int, int, int, float, float]] = []
        charges: list[float] = [0.0] * n_atoms
        sigmas: list[float] = [0.0] * n_atoms
        epsilons: list[float] = [0.0] * n_atoms
        exclusions: list[tuple[int, int]] = []
        pairs14: list[tuple[int, int]] = []
        pairs14_raw: list[tuple[int, int, float, float, float]] = []
        unsupported_forces: list[str] = []
        inferred_rc: float | None = None
        inferred_ewald_tol: float | None = None
        inferred_electrostatics: str = "cutoff"
        nb_method_seen: Any = None
        nb_has_dispersion_correction = False

        for f_idx in range(omm_system.getNumForces()):
            force = omm_system.getForce(f_idx)
            if isinstance(force, openmm.HarmonicBondForce):
                for idx in range(force.getNumBonds()):
                    i, j, r0, k = force.getBondParameters(idx)
                    bonds.append(
                        (
                            int(i),
                            int(j),
                            float(r0.value_in_unit(unit.nanometer)),
                            float(k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2)),
                        )
                    )
            elif isinstance(force, openmm.HarmonicAngleForce):
                for idx in range(force.getNumAngles()):
                    i, j, k_atom, t0, kt = force.getAngleParameters(idx)
                    angles.append(
                        (
                            int(i),
                            int(j),
                            int(k_atom),
                            float(t0.value_in_unit(unit.radian)),
                            float(kt.value_in_unit(unit.kilojoule_per_mole / unit.radian**2)),
                        )
                    )
            elif isinstance(force, openmm.PeriodicTorsionForce):
                for idx in range(force.getNumTorsions()):
                    i, j, k_atom, l_atom, mult, ph, kp = force.getTorsionParameters(idx)
                    dihedrals.append(
                        (
                            int(i),
                            int(j),
                            int(k_atom),
                            int(l_atom),
                            int(mult),
                            float(ph.value_in_unit(unit.radian)),
                            float(kp.value_in_unit(unit.kilojoule_per_mole)),
                        )
                    )
            elif isinstance(force, openmm.NonbondedForce):
                if force.getUseSwitchingFunction():
                    raise NotImplementedError(
                        "OpenMM NonbondedForce switching function (useSwitchingFunction=True) "
                        "is not supported by atoms.MolecularSystem."
                    )
                nb_method = force.getNonbondedMethod()
                nb_method_seen = nb_method
                if nb_method == openmm.NonbondedForce.NoCutoff:
                    inferred_electrostatics = "cutoff"
                elif nb_method == openmm.NonbondedForce.CutoffNonPeriodic:
                    rf_diel = float(force.getReactionFieldDielectric())
                    if abs(rf_diel - 1.0) > 1e-6:
                        raise NotImplementedError(
                            f"OpenMM NonbondedForce.CutoffNonPeriodic with "
                            f"reactionFieldDielectric={rf_diel:g} != 1.0 (Onsager reaction field) "
                            "is not supported by atoms.MolecularSystem; set "
                            "reactionFieldDielectric=1.0 or use NoCutoff, Ewald, or PME."
                        )
                    inferred_electrostatics = "cutoff"
                    inferred_rc = float(force.getCutoffDistance().value_in_unit(unit.nanometer))
                elif nb_method == openmm.NonbondedForce.Ewald:
                    inferred_electrostatics = "ewald"
                    inferred_rc = float(force.getCutoffDistance().value_in_unit(unit.nanometer))
                    inferred_ewald_tol = float(force.getEwaldErrorTolerance())
                elif nb_method == openmm.NonbondedForce.PME:
                    inferred_electrostatics = "spme"
                    inferred_rc = float(force.getCutoffDistance().value_in_unit(unit.nanometer))
                    inferred_ewald_tol = float(force.getEwaldErrorTolerance())
                elif nb_method == openmm.NonbondedForce.CutoffPeriodic:
                    raise NotImplementedError(
                        "OpenMM NonbondedForce.CutoffPeriodic (Onsager reaction field) is not "
                        "supported by atoms.MolecularSystem; atoms supports NoCutoff, "
                        "CutoffNonPeriodic (with reactionFieldDielectric=1.0), Ewald, and PME."
                    )
                elif nb_method == openmm.NonbondedForce.LJPME:
                    raise NotImplementedError(
                        "OpenMM NonbondedForce.LJPME is not supported by atoms.MolecularSystem; "
                        "atoms supports NoCutoff, CutoffNonPeriodic "
                        "(with reactionFieldDielectric=1.0), Ewald, and PME."
                    )
                else:
                    raise NotImplementedError(
                        f"Unsupported OpenMM NonbondedForce method ({nb_method!r}); "
                        "atoms supports NoCutoff, CutoffNonPeriodic "
                        "(with reactionFieldDielectric=1.0), Ewald, and PME."
                    )

                nb_has_dispersion_correction = bool(force.getUseDispersionCorrection())
                for idx in range(force.getNumParticles()):
                    q, s, e = force.getParticleParameters(idx)
                    charges[idx] = float(q.value_in_unit(unit.elementary_charge))
                    sigmas[idx] = float(s.value_in_unit(unit.nanometer))
                    epsilons[idx] = float(e.value_in_unit(unit.kilojoule_per_mole))
                for idx in range(force.getNumExceptions()):
                    i, j, qp, sig_exc, ep = force.getExceptionParameters(idx)
                    qp_val = float(qp.value_in_unit(unit.elementary_charge**2))
                    sig_val = float(sig_exc.value_in_unit(unit.nanometer))
                    ep_val = float(ep.value_in_unit(unit.kilojoule_per_mole))
                    if qp_val == 0.0 and ep_val == 0.0:
                        exclusions.append((int(i), int(j)))
                    else:
                        pairs14.append((int(i), int(j)))
                        pairs14_raw.append((int(i), int(j), qp_val, sig_val, ep_val))
            elif isinstance(force, openmm.CMMotionRemover):
                if "CMMotionRemover" not in ignored_forces:
                    warnings.warn(
                        "Ignoring OpenMM CMMotionRemover (does not affect potential energy or "
                        "forces; pass removeCMMotion=False to ForceField.createSystem(...) or "
                        "ignore_unsupported_forces=('CMMotionRemover',) to silence).",
                        UserWarning,
                        stacklevel=2,
                    )
            else:
                cls_name = type(force).__name__
                if cls_name not in ignored_forces:
                    unsupported_forces.append(cls_name)

        if unsupported_forces:
            unique_names = tuple(dict.fromkeys(unsupported_forces))
            raise NotImplementedError(
                f"Unsupported OpenMM force(s): {', '.join(unique_names)}. "
                "Only HarmonicBondForce, HarmonicAngleForce, PeriodicTorsionForce, and "
                f"NonbondedForce are supported; pass ignore_unsupported_forces={unique_names!r} "
                "to explicitly drop them."
            )

        lj14_scale, coulomb14_scale = _validate_and_infer_14_scales(
            pairs14_raw, charges, sigmas, epsilons
        )
        amber = AmberSystem(
            charges=charges,
            sigmas=sigmas,
            epsilons=epsilons,
            bonds=bonds,
            angles=angles,
            dihedrals=dihedrals,
            exclusions=exclusions,
            pairs14=pairs14,
            lj14_scale=lj14_scale,
            coulomb14_scale=coulomb14_scale,
        )

        resolved_box: tuple[float, float, float] | None
        if box is not None:
            resolved_box = validate_box(box)
        elif omm_system.usesPeriodicBoundaryConditions():
            resolved_box = _extract_openmm_box(omm_system, unit)
        else:
            resolved_box = None

        if electrostatics == "auto":
            resolved_electrostatics = inferred_electrostatics
        else:
            resolved_electrostatics = electrostatics
            if resolved_electrostatics == "cutoff" and nb_method_seen in (
                openmm.NonbondedForce.PME,
                openmm.NonbondedForce.Ewald,
            ):
                method_label = "PME" if nb_method_seen == openmm.NonbondedForce.PME else "Ewald"
                warnings.warn(
                    f"OpenMM NonbondedForce uses {method_label}, but electrostatics='cutoff' was "
                    "explicitly requested; reciprocal-space electrostatics will be omitted "
                    "(use electrostatics='auto' to match OpenMM).",
                    UserWarning,
                    stacklevel=2,
                )

        if (
            warn_disp
            and nb_has_dispersion_correction
            and (resolved_box is not None or omm_system.usesPeriodicBoundaryConditions())
        ):
            warnings.warn(
                "OpenMM NonbondedForce has useDispersionCorrection=True, which adds an analytical "
                "long-range LJ dispersion energy correction not included in atoms.MolecularSystem. "
                "Disable it in OpenMM with nb.setUseDispersionCorrection(False) for exact energy "
                "comparison (or pass warn_dispersion_correction=False to silence).",
                UserWarning,
                stacklevel=2,
            )

        resolved_rc = rc if rc is not None else inferred_rc
        resolved_ewald_tol = (
            ewald_tol
            if ewald_tol is not None
            else (inferred_ewald_tol if inferred_ewald_tol is not None else 5e-4)
        )

        elements: tuple[str, ...] | None = None
        names: tuple[str, ...] | None = None
        residue_names: tuple[str, ...] | None = None
        residue_ids: tuple[int, ...] | None = None
        chain_ids: tuple[str, ...] | None = None
        if topology is not None:
            top_atoms = list(topology.atoms())
            names = tuple(a.name for a in top_atoms)
            elements = tuple(a.element.symbol if a.element is not None else "X" for a in top_atoms)
            residue_names = tuple(
                (a.residue.name.strip() or "UNK") if a.residue is not None else "UNK"
                for a in top_atoms
            )
            residue_ids = tuple(
                _parse_openmm_res_id(a.residue) if a.residue is not None else 1 for a in top_atoms
            )
            chain_ids = tuple(
                _parse_openmm_chain_id(a.residue.chain)
                if a.residue is not None and a.residue.chain is not None
                else "A"
                for a in top_atoms
            )

        return cls(
            amber=amber,
            positions=pos_nm,
            masses=masses,
            box=resolved_box,
            rc=resolved_rc,
            electrostatics=resolved_electrostatics,
            ewald_tol=resolved_ewald_tol,
            certified_ewald=certified_ewald,
            elements=elements,
            names=names,
            residue_names=residue_names,
            residue_ids=residue_ids,
            chain_ids=chain_ids,
        )

    @classmethod
    def from_pdb(
        cls,
        pdb_path: str | Path,
        *,
        forcefield: str | Sequence[str] = ("amber14/protein.ff14SB.xml", "amber14/tip3p.xml"),
        nonbonded_method: str = "auto",
        rc: float | None = None,
        electrostatics: str = "auto",
        rigid_water: bool = False,
        constraints: Any = None,
        **kwargs: Any,
    ) -> MolecularSystem:
        """Load a PDB file with an OpenMM `ForceField` and convert to `MolecularSystem`."""
        _, app, unit = _import_openmm()

        rigid_flag = _validate_bool(rigid_water, "rigid_water")
        ff_files = (forcefield,) if isinstance(forcefield, str) else tuple(forcefield)
        pdb = app.PDBFile(str(pdb_path))

        method_map = {
            "nocutoff": app.NoCutoff,
            "cutoffnonperiodic": app.CutoffNonPeriodic,
            "ewald": app.Ewald,
            "pme": app.PME,
        }
        effective_rc = _validate_pos_float(rc, "rc") if rc is not None else None
        if isinstance(nonbonded_method, str):
            key = nonbonded_method.strip().lower()
            if key == "auto":
                if pdb.topology.getPeriodicBoxVectors() is not None:
                    nb_method = app.PME
                    if effective_rc is None:
                        effective_rc = 0.9
                else:
                    nb_method = app.NoCutoff
            elif key in ("cutoffperiodic", "ljpme"):
                raise NotImplementedError(
                    f"nonbonded_method={nonbonded_method!r} is not supported by "
                    "atoms.MolecularSystem; supported methods are "
                    "('auto', 'NoCutoff', 'CutoffNonPeriodic', 'Ewald', 'PME')."
                )
            elif key in method_map:
                nb_method = method_map[key]
            else:
                raise ValueError(
                    f"Unknown nonbonded_method {nonbonded_method!r}; expected one of "
                    "('auto', 'NoCutoff', 'CutoffNonPeriodic', 'Ewald', 'PME')."
                )
        else:
            if nonbonded_method in (app.CutoffPeriodic, app.LJPME):
                raise NotImplementedError(
                    f"nonbonded_method={nonbonded_method!r} is not supported by "
                    "atoms.MolecularSystem; supported methods are "
                    "('auto', 'NoCutoff', 'CutoffNonPeriodic', 'Ewald', 'PME')."
                )
            nb_method = nonbonded_method

        ff = app.ForceField(*ff_files)
        create_kwargs: dict[str, Any] = {
            "nonbondedMethod": nb_method,
            "rigidWater": rigid_flag,
            "constraints": constraints,
            "removeCMMotion": False,
        }
        if effective_rc is not None and nb_method != app.NoCutoff:
            create_kwargs["nonbondedCutoff"] = effective_rc * unit.nanometer

        omm_sys = ff.createSystem(pdb.topology, **create_kwargs)
        return cls.from_openmm(
            omm_sys,
            pdb.positions,
            topology=pdb.topology,
            rc=effective_rc,
            electrostatics=electrostatics,
            **kwargs,
        )

    @classmethod
    def alanine_dipeptide(cls, *, minimize: bool = True) -> MolecularSystem:
        """Build the 22-atom L-Ala2 (`ACE-ALA-NME`, AMBER `ff14SB`) vacuum preset."""
        min_flag = _validate_bool(minimize, "minimize")
        openmm, app, unit = _import_openmm()

        top = _build_ala2_openmm_topology(app)
        ff = app.ForceField("amber14/protein.ff14SB.xml")
        omm_sys = ff.createSystem(top, nonbondedMethod=app.NoCutoff, removeCMMotion=False)
        pos = _initial_trans_l_ala2_positions()

        if min_flag:
            ctx = openmm.Context(
                omm_sys,
                openmm.VerletIntegrator(0.001),
                openmm.Platform.getPlatformByName("Reference"),
            )
            ctx.setPositions(pos * unit.nanometer)
            openmm.LocalEnergyMinimizer.minimize(
                ctx,
                tolerance=1e-9 * unit.kilojoules_per_mole / unit.nanometer,
                maxIterations=5000,
            )
            pos = np.asarray(
                ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer),
                dtype=np.float64,
            )

        # Verify L-chirality at CA(8): signed volume det(N-CA, C-CA, CB-CA) > 0 (CORN rule).
        signed_vol = float(np.dot(np.cross(pos[6] - pos[8], pos[14] - pos[8]), pos[10] - pos[8]))
        if signed_vol <= 0.0:
            raise RuntimeError(f"Expected L-Ala2 chirality (signed_vol > 0), got {signed_vol}.")

        return cls.from_openmm(omm_sys, pos, topology=top)

    def evaluate_batch(
        self,
        positions: ArrayLike,
        *,
        precision: DTypeLike = "float32",
        device: str = "auto",
        autodiff: bool = False,
        chunk_size: int | None = None,
    ) -> BatchedAmberResult:
        """Evaluate energies, per-term breakdowns, and forces over a `(B, N, 3)` batch."""
        autodiff_flag = _validate_bool(autodiff, "autodiff")
        wp.init()
        np_dtype, _, vec_t, _ = resolve_dtype(precision)
        if isinstance(device, str) and device.strip().lower() == "auto":
            resolved_device: Any = "cuda:0" if wp.is_cuda_available() else "cpu"
        else:
            resolved_device = device
        dev = str(wp.get_device(resolved_device))

        ensure_no_bool(positions, "positions")
        pos_arr = np.asarray(positions, dtype=np_dtype)
        if pos_arr.ndim != 3 or pos_arr.shape[1] != self.n_atoms or pos_arr.shape[2] != 3:
            raise ValueError(
                f"Expected positions of shape (B, {self.n_atoms}, 3), got {pos_arr.shape}."
            )
        if not np.all(np.isfinite(pos_arr)):
            raise ValueError("positions must contain only finite numbers.")

        batch_size = int(pos_arr.shape[0])
        if chunk_size is not None:
            cs = _to_int(chunk_size, "chunk_size")
            if cs < 1:
                raise ValueError(f"chunk_size must be >= 1, got {cs}.")
        else:
            cs = max(1, batch_size)

        if batch_size == 0:
            empty_terms = {name: np.empty(0, dtype=np_dtype) for name in AMBER_TERM_NAMES}
            if self.electrostatics in ("ewald", "spme"):
                empty_terms[self.electrostatics] = np.empty(0, dtype=np_dtype)
            return BatchedAmberResult(
                energies=np.empty(0, dtype=np_dtype),
                terms=empty_terms,
                forces=np.empty((0, self.n_atoms, 3), dtype=np_dtype),
            )

        if self.electrostatics == "cutoff":
            amber_sys = self.amber
        else:
            # Zero charges in AmberSystem so periodic electrostatics are accounted for solely by Ewald/SPME.
            amber_sys = AmberSystem(
                charges=np.zeros(self.n_atoms, dtype=np.float64),
                sigmas=self.amber.sigmas,
                epsilons=self.amber.epsilons,
                bonds=self.amber.bonds,
                angles=self.amber.angles,
                dihedrals=self.amber.dihedrals,
                exclusions=self.amber.exclusions,
                pairs14=self.amber.pairs14,
                coulomb_const=self.amber.coulomb_const,
                lj14_scale=self.amber.lj14_scale,
                coulomb14_scale=self.amber.coulomb14_scale,
            )

        energies = np.empty(batch_size, dtype=np_dtype)
        forces = np.empty((batch_size, self.n_atoms, 3), dtype=np_dtype)
        terms: dict[str, np.ndarray] = {
            name: np.empty(batch_size, dtype=np_dtype) for name in AMBER_TERM_NAMES
        }

        buf_cache: dict[int, AmberBuffers] = {}
        eval_fn = amber_batch_forces_autodiff if autodiff_flag else amber_batch_energy_forces
        for start in range(0, batch_size, cs):
            end = min(batch_size, start + cs)
            cur_b = end - start
            bufs = buf_cache.get(cur_b)
            if bufs is None:
                bufs = AmberBuffers.from_replicas(
                    amber_sys,
                    cur_b,
                    dtype=np_dtype,
                    device=dev,
                    requires_grad=autodiff_flag,
                )
                buf_cache[cur_b] = bufs
            chunk_res = eval_fn(pos_arr[start:end], bufs, box=self.box, rc=self.rc)
            energies[start:end] = chunk_res.energies
            forces[start:end] = chunk_res.forces
            for name in AMBER_TERM_NAMES:
                terms[name][start:end] = chunk_res.terms[name]

        if self.electrostatics == "ewald":
            assert self.box is not None and self.rc is not None
            if self.certified_ewald:
                alpha, kmax = ewald_choose_parameters(
                    self.box,
                    self.rc,
                    tol=self.ewald_tol,
                    certified=True,
                    charges=self.amber.charges,
                    coulomb_const=self.amber.coulomb_const,
                )
            else:
                alpha, kmax = ewald_choose_parameters(
                    self.box,
                    self.rc,
                    tol=self.ewald_tol,
                    certified=False,
                )
            ewald_bufs = EwaldBuffers.from_system(
                self.amber.charges,
                self.box,
                alpha,
                self.rc,
                kmax,
                exclusions=self.amber.exclusions,
                pairs14=self.amber.pairs14,
                coulomb14_scale=self.amber.coulomb14_scale,
                coulomb_const=self.amber.coulomb_const,
                dtype=np_dtype,
                device=dev,
            )
            e_elec = np.empty(batch_size, dtype=np_dtype)
            for idx in range(batch_size):
                frame = np.ascontiguousarray(pos_arr[idx], dtype=np_dtype)
                if autodiff_flag:
                    e_i, f_i = ewald_forces_autodiff(
                        frame,
                        self.amber.charges,
                        self.box,
                        alpha,
                        self.rc,
                        kmax,
                        exclusions=self.amber.exclusions,
                        pairs14=self.amber.pairs14,
                        coulomb14_scale=self.amber.coulomb14_scale,
                        coulomb_const=self.amber.coulomb_const,
                        dtype=np_dtype,
                        device=dev,
                        buffers=ewald_bufs,
                    )
                else:
                    pos_wp = wp.array(frame, dtype=vec_t, device=dev)
                    ewald_energy_forces_wp(
                        pos_wp,
                        ewald_bufs,
                        compute_energy=True,
                        compute_terms=False,
                        dtype=np_dtype,
                        device=dev,
                    )
                    e_i = float(ewald_bufs.energy.numpy()[0])
                    f_i = ewald_bufs.forces.numpy()
                e_elec[idx] = e_i
                energies[idx] = np_dtype.type(float(energies[idx]) + float(e_i))
                forces[idx] += f_i
            terms["ewald"] = e_elec

        elif self.electrostatics == "spme":
            assert self.box is not None and self.rc is not None
            alpha, grid = spme_choose_parameters(self.box, self.rc, tol=self.ewald_tol)
            e_elec = np.empty(batch_size, dtype=np_dtype)
            if autodiff_flag:
                for idx in range(batch_size):
                    frame = np.ascontiguousarray(pos_arr[idx], dtype=np_dtype)
                    sp_res = spme_forces_autodiff(
                        frame,
                        self.amber.charges,
                        self.box,
                        alpha,
                        self.rc,
                        grid,
                        exclusions=self.amber.exclusions,
                        pairs14=self.amber.pairs14,
                        coulomb14_scale=self.amber.coulomb14_scale,
                        coulomb_const=self.amber.coulomb_const,
                        dtype=np_dtype,
                        device=dev,
                    )
                    e_elec[idx] = sp_res.energy
                    energies[idx] = np_dtype.type(float(energies[idx]) + float(sp_res.energy))
                    forces[idx] += sp_res.forces
            else:
                spme_bufs = SPMEBuffers.from_system(
                    self.amber.charges,
                    self.box,
                    alpha,
                    self.rc,
                    grid,
                    exclusions=self.amber.exclusions,
                    pairs14=self.amber.pairs14,
                    coulomb14_scale=self.amber.coulomb14_scale,
                    coulomb_const=self.amber.coulomb_const,
                    dtype=np_dtype,
                    device=dev,
                )
                try:
                    for idx in range(batch_size):
                        frame = np.ascontiguousarray(pos_arr[idx], dtype=np_dtype)
                        pos_wp = wp.array(frame, dtype=vec_t, device=dev)
                        spme_energy_forces_wp(
                            pos_wp,
                            spme_bufs,
                            compute_energy=True,
                            compute_terms=False,
                            dtype=np_dtype,
                            device=dev,
                        )
                        e_i = float(spme_bufs.energy.numpy()[0])
                        e_elec[idx] = e_i
                        energies[idx] = np_dtype.type(float(energies[idx]) + e_i)
                        forces[idx] += spme_bufs.forces.numpy()
                finally:
                    spme_bufs.close()
            terms["spme"] = e_elec

        return BatchedAmberResult(energies=energies, terms=terms, forces=forces)


__all__ = [
    "ARGON_MASS_DA",
    "LJSystem",
    "MolecularSystem",
    "WaterSystem",
    "unwrap_water_molecules",
]
