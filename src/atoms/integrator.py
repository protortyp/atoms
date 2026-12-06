"""Velocity-Verlet CUDA integrator matching Lean `Verlet` semantics."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Self

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from atoms.lj import _validate_lj_params, lj_energy_forces_wp, resolve_lj_method
from atoms.neighbor_list import (
    DEFAULT_MAX_NEIGHBORS,
    VerletNeighborBuffers,
    VerletNeighborList,
    validate_verlet_params,
)
from atoms.pbc import (
    BoxLike,
    CellGrid,
    CellListBuffers,
    DTypeLike,
    PeriodicCellList,
    compute_cell_grid,
    ensure_no_bool,
    get_pbc_kernels,
    infer_wp_array_dtype,
    resolve_dtype,
    validate_box,
    validate_positions_array,
    validate_wp_array,
)


@dataclass(frozen=True)
class VerletResult:
    """Result of a single Velocity-Verlet step."""

    positions: np.ndarray
    velocities: np.ndarray
    forces: np.ndarray

    def __repr__(self) -> str:
        return f"VerletResult(n_atoms={self.positions.shape[0]}, dtype={self.positions.dtype})"


def _validate_masses_host(
    masses: float | Sequence[float] | np.ndarray,
    n_atoms: int,
    np_dtype: np.dtype[Any],
) -> float | np.ndarray:
    if isinstance(masses, (bool, np.bool_)):
        raise TypeError("masses must be a real number or sequence, not bool.")
    if isinstance(masses, (int, float, np.floating)) or (
        isinstance(masses, np.ndarray) and masses.ndim == 0
    ):
        if isinstance(masses, np.ndarray) and masses.dtype == np.bool_:
            raise TypeError("masses must be a real number or sequence, not bool.")
        m = float(masses)
        if not math.isfinite(m) or m <= 0.0:
            raise ValueError(f"masses must be finite and strictly positive, got {masses!r}.")
        return m
    ensure_no_bool(masses, "masses")
    arr_raw = np.asarray(masses)
    if arr_raw.dtype == np.bool_:
        raise TypeError("masses must contain real numbers, not bool.")
    arr = np.asarray(arr_raw, dtype=np_dtype)
    if arr.ndim != 1 or arr.shape[0] != n_atoms:
        raise ValueError(f"masses must have length {n_atoms}, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
        raise ValueError("masses must be finite and strictly positive.")
    return np.ascontiguousarray(arr)


def _validate_dt(dt: float) -> float:
    if isinstance(dt, (bool, np.bool_)):
        raise TypeError("dt must be a real number, not bool.")
    dt_f = float(dt)
    if not math.isfinite(dt_f):
        raise ValueError(f"dt must be finite, got {dt!r}.")
    return dt_f


def _parse_lj_mapping(lj: Mapping[str, float | bool]) -> tuple[float, float, float, bool]:
    for key in ("epsilon", "sigma", "rc"):
        if key not in lj:
            raise ValueError(f"lj mapping missing required key {key!r}.")
    eps, sig, rc_f = _validate_lj_params(
        lj["epsilon"],  # type: ignore[arg-type]
        lj["sigma"],  # type: ignore[arg-type]
        lj["rc"],  # type: ignore[arg-type]
    )
    shifted = bool(lj.get("shifted", False))
    return eps, sig, rc_f, shifted


@dataclass
class VerletBuffers:
    """Preallocated GPU buffers for zero-allocation Velocity-Verlet MD loops."""

    n_atoms: int
    dtype: np.dtype[Any]
    scalar_t: Any
    vec_t: Any
    device: str
    pos: wp.array
    vel: wp.array
    forces: wp.array
    masses: wp.array | float
    energy: wp.array
    cell_buffers: CellListBuffers | None = None
    neighbor_buffers: VerletNeighborBuffers | None = None

    @classmethod
    def from_numpy(
        cls,
        positions: ArrayLike,
        velocities: ArrayLike,
        forces: ArrayLike | None = None,
        masses: float | Sequence[float] | np.ndarray = 1.0,
        *,
        box: BoxLike | None = None,
        rc: float | None = None,
        r_skin: float | None = None,
        delta_round: float | None = None,
        max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
    ) -> Self:
        wp.init()
        np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
        pos_np = validate_positions_array(positions, np_dtype)
        n_atoms = pos_np.shape[0]
        vel_np = validate_positions_array(velocities, np_dtype)
        if vel_np.shape[0] != n_atoms:
            raise ValueError(
                f"velocities length {vel_np.shape[0]} != positions length {n_atoms}."
            )
        if forces is None:
            forces_np = np.zeros((n_atoms, 3), dtype=np_dtype)
        else:
            forces_np = validate_positions_array(forces, np_dtype)
            if forces_np.shape[0] != n_atoms:
                raise ValueError(
                    f"forces length {forces_np.shape[0]} != positions length {n_atoms}."
                )
        mass_val = _validate_masses_host(masses, n_atoms, np_dtype)
        masses_gpu: wp.array | float = (
            mass_val
            if isinstance(mass_val, float)
            else wp.array(mass_val, dtype=scalar_t, device=device)
        )
        cell_bufs: CellListBuffers | None = None
        neighbor_bufs: VerletNeighborBuffers | None = None
        if box is not None and rc is not None:
            if r_skin is not None:
                rc_f, r_skin_f, delta_f, _ = validate_verlet_params(
                    rc, r_skin, delta_round, dtype=np_dtype
                )
                lx, ly, lz = validate_box(box)
                box_grid = (
                    min(lx, float(np_dtype.type(lx))),
                    min(ly, float(np_dtype.type(ly))),
                    min(lz, float(np_dtype.type(lz))),
                )
                try:
                    grid = compute_cell_grid(box_grid, rc_f + r_skin_f + delta_f)
                    num_cells: int | None = grid.num_cells
                except ValueError:
                    num_cells = None
                neighbor_bufs = VerletNeighborBuffers.allocate(
                    n_atoms,
                    max_neighbors=max_neighbors,
                    num_cells=num_cells,
                    dtype=np_dtype,
                    device=device,
                )
            else:
                grid = compute_cell_grid(box, rc)
                cell_bufs = CellListBuffers.allocate(
                    n_atoms, grid.num_cells, dtype=np_dtype, device=device
                )
        return cls(
            n_atoms=n_atoms,
            dtype=np_dtype,
            scalar_t=scalar_t,
            vec_t=vec_t,
            device=device,
            pos=wp.array(pos_np, dtype=vec_t, device=device),
            vel=wp.array(vel_np, dtype=vec_t, device=device),
            forces=wp.array(forces_np, dtype=vec_t, device=device),
            masses=masses_gpu,
            energy=wp.zeros(1, dtype=scalar_t, device=device),
            cell_buffers=cell_bufs,
            neighbor_buffers=neighbor_bufs,
        )


@dataclass(frozen=True)
class VerletKernels:
    """Factory-specialized Velocity-Verlet CUDA kernels."""

    step1_array: Any
    step1_scalar: Any
    step2_array: Any
    step2_scalar: Any


@lru_cache(maxsize=8)
def make_verlet_kernels(
    scalar_t: Any,
    vec_t: Any,
    suffix: str,
) -> VerletKernels:
    pbc = get_pbc_kernels(suffix)
    wrap_vec3 = pbc.wrap_vec3
    mod = f"atoms_integrator_{suffix}"

    @wp.kernel(module=mod)
    def step1_array(
        pos: wp.array(dtype=vec_t),
        vel: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        masses: wp.array(dtype=scalar_t),
        dt: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        wrap: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        vh = vel[i] + (dt / (scalar_t(2.0) * masses[i])) * forces[i]
        vel[i] = vh
        p_new = pos[i] + dt * vh
        if wrap != 0:
            p_new = wrap_vec3(p_new, lx, ly, lz)
        pos[i] = p_new

    @wp.kernel(module=mod)
    def step1_scalar(
        pos: wp.array(dtype=vec_t),
        vel: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        mass: scalar_t,
        dt: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        wrap: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        vh = vel[i] + (dt / (scalar_t(2.0) * mass)) * forces[i]
        vel[i] = vh
        p_new = pos[i] + dt * vh
        if wrap != 0:
            p_new = wrap_vec3(p_new, lx, ly, lz)
        pos[i] = p_new

    @wp.kernel(module=mod)
    def step2_array(
        vel: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        masses: wp.array(dtype=scalar_t),
        dt: scalar_t,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        vel[i] = vel[i] + (dt / (scalar_t(2.0) * masses[i])) * forces[i]

    @wp.kernel(module=mod)
    def step2_scalar(
        vel: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        mass: scalar_t,
        dt: scalar_t,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        vel[i] = vel[i] + (dt / (scalar_t(2.0) * mass)) * forces[i]

    return VerletKernels(
        step1_array=step1_array,
        step1_scalar=step1_scalar,
        step2_array=step2_array,
        step2_scalar=step2_scalar,
    )


def get_verlet_kernels(dtype: DTypeLike = np.float64) -> VerletKernels:
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return make_verlet_kernels(scalar_t, vec_t, suffix)


def verlet_step1_wp(
    pos_wp: wp.array,
    vel_wp: wp.array,
    forces_wp: wp.array,
    masses: wp.array | float,
    dt: float,
    *,
    box: BoxLike | None = None,
    wrap_positions: bool = False,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> None:
    """Advance velocities by `dt/2` and positions by `dt` in-place on GPU."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(pos_wp.device) if device is None else str(wp.get_device(device))
    n_atoms = len(pos_wp)
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    validate_wp_array(vel_wp, name="vel_wp", device=dev, dtype=vec_t, expected_len=n_atoms)
    validate_wp_array(forces_wp, name="forces_wp", device=dev, dtype=vec_t, expected_len=n_atoms)
    if isinstance(masses, wp.array):
        validate_wp_array(masses, name="masses", device=dev, dtype=scalar_t, expected_len=n_atoms)
    else:
        if isinstance(masses, (bool, np.bool_)) or (
            isinstance(masses, np.ndarray) and masses.dtype == np.bool_
        ):
            raise TypeError("masses must be a real number, not bool.")
        m_chk = float(masses)
        if not math.isfinite(m_chk) or m_chk <= 0.0:
            raise ValueError(f"masses must be finite and strictly positive, got {masses!r}.")
    dt_f = _validate_dt(dt)
    if wrap_positions:
        if box is None:
            raise ValueError("wrap_positions=True requires a periodic box.")
        lx, ly, lz = validate_box(box)
        wrap_i = 1
    else:
        if box is not None:
            lx, ly, lz = validate_box(box)
        else:
            lx = ly = lz = 1.0
        wrap_i = 0

    if n_atoms == 0:
        return
    kernels = get_verlet_kernels(np_dtype)
    if isinstance(masses, wp.array):
        wp.launch(
            kernels.step1_array,
            dim=n_atoms,
            inputs=[
                pos_wp,
                vel_wp,
                forces_wp,
                masses,
                scalar_t(dt_f),
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                wrap_i,
                n_atoms,
            ],
            device=dev,
        )
    else:
        m = float(masses)
        wp.launch(
            kernels.step1_scalar,
            dim=n_atoms,
            inputs=[
                pos_wp,
                vel_wp,
                forces_wp,
                scalar_t(m),
                scalar_t(dt_f),
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                wrap_i,
                n_atoms,
            ],
            device=dev,
        )


def verlet_step2_wp(
    vel_wp: wp.array,
    forces_wp: wp.array,
    masses: wp.array | float,
    dt: float,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> None:
    """Finish Velocity-Verlet half-kick `v += (dt / (2m)) * f_next` in-place on GPU."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(vel_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(vel_wp.device) if device is None else str(wp.get_device(device))
    n_atoms = len(vel_wp)
    validate_wp_array(vel_wp, name="vel_wp", device=dev, dtype=vec_t)
    validate_wp_array(forces_wp, name="forces_wp", device=dev, dtype=vec_t, expected_len=n_atoms)
    if isinstance(masses, wp.array):
        validate_wp_array(masses, name="masses", device=dev, dtype=scalar_t, expected_len=n_atoms)
    else:
        if isinstance(masses, (bool, np.bool_)) or (
            isinstance(masses, np.ndarray) and masses.dtype == np.bool_
        ):
            raise TypeError("masses must be a real number, not bool.")
        m_chk = float(masses)
        if not math.isfinite(m_chk) or m_chk <= 0.0:
            raise ValueError(f"masses must be finite and strictly positive, got {masses!r}.")
    dt_f = _validate_dt(dt)
    if n_atoms == 0:
        return
    kernels = get_verlet_kernels(np_dtype)
    if isinstance(masses, wp.array):
        wp.launch(
            kernels.step2_array,
            dim=n_atoms,
            inputs=[vel_wp, forces_wp, masses, scalar_t(dt_f), n_atoms],
            device=dev,
        )
    else:
        m = float(masses)
        wp.launch(
            kernels.step2_scalar,
            dim=n_atoms,
            inputs=[vel_wp, forces_wp, scalar_t(m), scalar_t(dt_f), n_atoms],
            device=dev,
        )


def verlet_step_wp(
    pos_wp: wp.array,
    vel_wp: wp.array,
    forces_wp: wp.array,
    masses: wp.array | float,
    dt: float,
    *,
    box: BoxLike | None = None,
    wrap_positions: bool = False,
    lj: Mapping[str, float | bool] | None = None,
    forces_next_wp: wp.array | None = None,
    energy_wp: wp.array | None = None,
    compute_energy: bool = False,
    method: str = "auto",
    cell_buffers: CellListBuffers | None = None,
    grid: CellGrid | None = None,
    r_skin: float | None = None,
    delta_round: float | None = None,
    neighbor_buffers: VerletNeighborBuffers | None = None,
    neighbor_list: VerletNeighborList | None = None,
    check_displacement: bool = True,
    criterion: str = "max_disp",
    max_neighbors: int | None = None,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> PeriodicCellList | VerletNeighborList | None:
    """Execute one full Velocity-Verlet step on resident GPU arrays without host sync."""
    wp.init()
    if (lj is None) == (forces_next_wp is None):
        raise ValueError("Must provide either `lj` or `forces_next_wp`, not both or neither.")
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(pos_wp.device) if device is None else str(wp.get_device(device))
    n_atoms = len(pos_wp)
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    validate_wp_array(vel_wp, name="vel_wp", device=dev, dtype=vec_t, expected_len=n_atoms)
    validate_wp_array(forces_wp, name="forces_wp", device=dev, dtype=vec_t, expected_len=n_atoms)
    if isinstance(masses, wp.array):
        validate_wp_array(masses, name="masses", device=dev, dtype=scalar_t, expected_len=n_atoms)
    if energy_wp is not None:
        validate_wp_array(energy_wp, name="energy_wp", device=dev, dtype=scalar_t, min_len=1)
    if cell_buffers is not None:
        if str(wp.get_device(cell_buffers.device)) != dev:
            raise ValueError(
                f"cell_buffers device {cell_buffers.device} does not match device {dev}."
            )
        if cell_buffers.dtype != np_dtype:
            raise ValueError(
                f"cell_buffers dtype {cell_buffers.dtype} does not match dtype {np_dtype}."
            )

    if lj is not None:
        eps, sig, rc_f, shifted = _parse_lj_mapping(lj)
        resolve_lj_method(n_atoms, box, rc_f, method=method)
        if compute_energy and energy_wp is None:
            raise ValueError("energy_wp is required when compute_energy=True.")
    else:
        assert forces_next_wp is not None
        validate_wp_array(
            forces_next_wp,
            name="forces_next_wp",
            device=dev,
            dtype=vec_t,
            expected_len=n_atoms,
        )

    verlet_step1_wp(
        pos_wp,
        vel_wp,
        forces_wp,
        masses,
        dt,
        box=box,
        wrap_positions=wrap_positions,
        dtype=np_dtype,
        device=dev,
    )

    if lj is not None:
        nl_or_cl = lj_energy_forces_wp(
            pos_wp,
            forces_wp,
            energy_wp=energy_wp,
            box=box,
            epsilon=eps,
            sigma=sig,
            rc=rc_f,
            shifted=shifted,
            method=method,
            compute_energy=compute_energy,
            cell_buffers=cell_buffers,
            grid=grid,
            r_skin=r_skin,
            delta_round=delta_round,
            neighbor_list=neighbor_list,
            neighbor_buffers=neighbor_buffers,
            check_displacement=check_displacement,
            criterion=criterion,
            max_neighbors=max_neighbors,
            dtype=np_dtype,
            device=dev,
        )
        verlet_step2_wp(vel_wp, forces_wp, masses, dt, dtype=np_dtype, device=dev)
        return nl_or_cl

    assert forces_next_wp is not None
    verlet_step2_wp(vel_wp, forces_next_wp, masses, dt, dtype=np_dtype, device=dev)
    if forces_next_wp is not forces_wp and len(pos_wp) > 0:
        wp.copy(forces_wp, forces_next_wp)
    return None


def verlet_step(
    positions: ArrayLike,
    velocities: ArrayLike,
    forces: ArrayLike,
    masses: float | Sequence[float] | np.ndarray,
    dt: float,
    *,
    box: BoxLike | None = None,
    wrap_positions: bool = False,
    lj: Mapping[str, float | bool] | None = None,
    forces_next: ArrayLike | None = None,
    method: str = "auto",
    r_skin: float | None = None,
    delta_round: float | None = None,
    max_neighbors: int | None = None,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
) -> VerletResult:
    """Execute one Velocity-Verlet step on GPU, matching `atoms-oracle` when unwrapped."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
    pos_np = validate_positions_array(positions, np_dtype)
    vel_np = validate_positions_array(velocities, np_dtype)
    forces_np = validate_positions_array(forces, np_dtype)
    n_atoms = pos_np.shape[0]
    if vel_np.shape[0] != n_atoms or forces_np.shape[0] != n_atoms:
        raise ValueError("positions, velocities, and forces must have equal lengths.")

    mass_val = _validate_masses_host(masses, n_atoms, np_dtype)
    dt_f = _validate_dt(dt)
    if wrap_positions and box is None:
        raise ValueError("wrap_positions=True requires a periodic box.")
    if box is not None:
        validate_box(box)

    if lj is not None and forces_next is not None:
        raise ValueError("Must provide either `lj` or `forces_next`, not both.")
    if lj is None and forces_next is None:
        raise ValueError("Must provide either `lj` or `forces_next`.")

    forces_next_np: np.ndarray | None = None
    if lj is not None:
        _, _, rc_f, _ = _parse_lj_mapping(lj)
        resolve_lj_method(n_atoms, box, rc_f, method=method)
    else:
        assert forces_next is not None
        forces_next_np = validate_positions_array(forces_next, np_dtype)
        if forces_next_np.shape[0] != n_atoms:
            raise ValueError(
                f"forces_next length {forces_next_np.shape[0]} != positions length {n_atoms}."
            )

    if n_atoms == 0:
        return VerletResult(
            positions=np.empty((0, 3), dtype=np_dtype),
            velocities=np.empty((0, 3), dtype=np_dtype),
            forces=np.empty((0, 3), dtype=np_dtype),
        )

    pos_wp = wp.array(pos_np, dtype=vec_t, device=device)
    vel_wp = wp.array(vel_np, dtype=vec_t, device=device)
    forces_wp = wp.array(forces_np, dtype=vec_t, device=device)
    masses_gpu: wp.array | float = (
        mass_val
        if isinstance(mass_val, float)
        else wp.array(mass_val, dtype=scalar_t, device=device)
    )
    forces_next_wp = (
        wp.array(forces_next_np, dtype=vec_t, device=device)
        if forces_next_np is not None
        else None
    )

    verlet_step_wp(
        pos_wp,
        vel_wp,
        forces_wp,
        masses_gpu,
        dt_f,
        box=box,
        wrap_positions=wrap_positions,
        lj=lj,
        forces_next_wp=forces_next_wp,
        compute_energy=False,
        method=method,
        r_skin=r_skin,
        delta_round=delta_round,
        max_neighbors=max_neighbors,
        dtype=np_dtype,
        device=device,
    )
    return VerletResult(
        positions=pos_wp.numpy().astype(np_dtype, copy=False),
        velocities=vel_wp.numpy().astype(np_dtype, copy=False),
        forces=forces_wp.numpy().astype(np_dtype, copy=False),
    )
