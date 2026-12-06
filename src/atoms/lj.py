"""Lennard-Jones CUDA kernels, long-range corrections, and `wp.Tape` autodiff."""

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Literal, Self

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from atoms.neighbor_list import (
    VerletNeighborBuffers,
    VerletNeighborList,
    ensure_verlet_neighbor_list_wp,
)
from atoms.pbc import (
    BoxLike,
    CellGrid,
    CellListBuffers,
    DTypeLike,
    PeriodicCellList,
    build_cell_list_wp,
    compute_cell_grid,
    get_pbc_kernels,
    infer_wp_array_dtype,
    resolve_dtype,
    validate_box,
    validate_positions_array,
    validate_wp_array,
)

_PI = 3.141592653589793
_AUTO_NAIVE_CUTOFF = 512


@dataclass(frozen=True)
class LJResult:
    """Result of a Lennard-Jones energy and force evaluation."""

    energy: float
    lrc: float
    forces: np.ndarray

    @property
    def total_energy(self) -> float:
        return self.energy + self.lrc

    def __repr__(self) -> str:
        return (
            f"LJResult(energy={self.energy:.6g}, lrc={self.lrc:.6g}, "
            f"forces=array(shape={self.forces.shape}, dtype={self.forces.dtype}))"
        )


def _validate_lj_params(
    epsilon: float,
    sigma: float,
    rc: float,
) -> tuple[float, float, float]:
    for name, val in (("epsilon", epsilon), ("sigma", sigma), ("rc", rc)):
        if isinstance(val, (bool, np.bool_)):
            raise TypeError(f"{name} must be a real number, not bool.")
    eps = float(epsilon)
    sig = float(sigma)
    rc_f = float(rc)
    if not math.isfinite(eps) or eps < 0.0:
        raise ValueError(f"epsilon must be finite and >= 0, got {epsilon!r}.")
    if not math.isfinite(sig) or sig < 0.0:
        raise ValueError(f"sigma must be finite and >= 0, got {sigma!r}.")
    if not math.isfinite(rc_f) or rc_f <= 0.0:
        raise ValueError(f"rc must be finite and > 0, got {rc!r}.")
    return eps, sig, rc_f


def lj_lrc(
    n_atoms: int,
    box: BoxLike | None,
    epsilon: float,
    sigma: float,
    rc: float,
    shifted: bool = False,
) -> float:
    """Isotropic Lennard-Jones long-range energy correction matching `LennardJones.lean`."""
    if isinstance(n_atoms, (bool, np.bool_)):
        raise TypeError("n_atoms cannot be boolean.")
    if n_atoms < 0:
        raise ValueError(f"n_atoms must be >= 0, got {n_atoms!r}.")
    eps, sig, rc_f = _validate_lj_params(epsilon, sigma, rc)
    if box is None:
        return 0.0
    lx, ly, lz = validate_box(box)
    if shifted or n_atoms == 0 or eps == 0.0 or sig == 0.0:
        return 0.0
    vol = lx * ly * lz
    nf = float(n_atoms)
    rho = nf / vol
    sr = sig / rc_f
    sr3 = sr * sr * sr
    sr9 = sr3 * sr3 * sr3
    s3 = sig * sig * sig
    return (8.0 / 3.0) * _PI * nf * rho * eps * s3 * ((1.0 / 3.0) * sr9 - sr3)


def resolve_lj_method(
    n_atoms: int,
    box: BoxLike | None,
    rc: float,
    method: str = "auto",
) -> tuple[Literal["naive", "cell_list", "verlet"], CellGrid | None]:
    """Validate and resolve LJ evaluation method (`naive`, `cell_list`, or `verlet`)."""
    if method not in ("auto", "naive", "cell_list", "verlet"):
        raise ValueError(
            f"method must be 'auto', 'naive', 'cell_list', or 'verlet', got {method!r}."
        )
    if method == "naive":
        if box is not None:
            validate_box(box)
        return "naive", None
    if method == "cell_list":
        if box is None:
            raise ValueError("method='cell_list' requires a periodic box (got box=None).")
        return "cell_list", compute_cell_grid(box, rc)
    if method == "verlet":
        if box is None:
            raise ValueError("method='verlet' requires a periodic box (got box=None).")
        validate_box(box)
        return "verlet", None

    if box is None or n_atoms <= _AUTO_NAIVE_CUTOFF:
        if box is not None:
            validate_box(box)
        return "naive", None
    try:
        grid = compute_cell_grid(box, rc)
    except ValueError:
        return "naive", None
    return "cell_list", grid


@dataclass
class LJBuffers:
    """Preallocated GPU workspace for repeated LJ evaluations."""

    n_atoms: int
    dtype: np.dtype[Any]
    vec_t: Any
    scalar_t: Any
    device: str
    requires_grad: bool
    energy: wp.array
    forces: wp.array
    cell_list_buffers: CellListBuffers | None = None
    neighbor_buffers: VerletNeighborBuffers | None = None

    @classmethod
    def allocate(
        cls,
        n_atoms: int,
        *,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
        num_cells: int | None = None,
        requires_grad: bool = False,
    ) -> Self:
        wp.init()
        np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
        cap = max(0, int(n_atoms))
        cell_bufs = (
            CellListBuffers.allocate(
                cap, num_cells, dtype=np_dtype, device=device, requires_grad=requires_grad
            )
            if num_cells is not None
            else None
        )
        return cls(
            n_atoms=cap,
            dtype=np_dtype,
            vec_t=vec_t,
            scalar_t=scalar_t,
            device=device,
            requires_grad=requires_grad,
            energy=wp.zeros(1, dtype=scalar_t, device=device, requires_grad=requires_grad),
            forces=wp.zeros(cap, dtype=vec_t, device=device),
            cell_list_buffers=cell_bufs,
        )

    def ensure(
        self,
        n_atoms: int,
        *,
        num_cells: int | None = None,
        requires_grad: bool | None = None,
    ) -> None:
        need_grad = self.requires_grad if requires_grad is None else bool(requires_grad)
        if n_atoms > self.n_atoms:
            self.forces = wp.zeros(int(n_atoms), dtype=self.vec_t, device=self.device)
            self.n_atoms = int(n_atoms)
        if need_grad and not self.requires_grad:
            self.energy = wp.zeros(1, dtype=self.scalar_t, device=self.device, requires_grad=True)
            self.requires_grad = True
        if num_cells is not None:
            if self.cell_list_buffers is None:
                self.cell_list_buffers = CellListBuffers.allocate(
                    n_atoms,
                    num_cells,
                    dtype=self.dtype,
                    device=self.device,
                    requires_grad=need_grad,
                )
            else:
                self.cell_list_buffers.ensure(n_atoms, num_cells, requires_grad=need_grad)


@dataclass(frozen=True)
class LJKernels:
    """Factory-specialized LJ CUDA kernels for one scalar precision."""

    naive_kernel: Any
    cell_kernel: Any
    verlet_kernel: Any
    naive_energy_kernel: Any
    cell_energy_kernel: Any
    verlet_energy_kernel: Any


@lru_cache(maxsize=8)
def make_lj_kernels(
    scalar_t: Any,
    vec_t: Any,
    suffix: str,
) -> LJKernels:
    """Compile typed LJ naive, cell-list, and energy-only autodiff kernels."""
    pbc = get_pbc_kernels(suffix)
    min_image_vec3 = pbc.min_image_vec3
    mod = f"atoms_lj_{suffix}"

    @wp.func
    def lj_pair_energy(
        eps: scalar_t,
        sig2: scalar_t,
        r2: scalar_t,
        u_shift: scalar_t,
        shifted: wp.int32,
    ) -> scalar_t:
        if eps == scalar_t(0.0) or sig2 == scalar_t(0.0):
            return scalar_t(0.0)
        sr2 = sig2 / r2
        sr6 = sr2 * sr2 * sr2
        u = scalar_t(4.0) * eps * (sr6 * sr6 - sr6)
        if shifted != 0:
            return u - u_shift
        return u

    @wp.func
    def lj_pair_force_coeff(eps: scalar_t, sig2: scalar_t, r2: scalar_t) -> scalar_t:
        if eps == scalar_t(0.0) or sig2 == scalar_t(0.0):
            return scalar_t(0.0)
        sr2 = sig2 / r2
        sr6 = sr2 * sr2 * sr2
        return (scalar_t(24.0) * eps / r2) * (scalar_t(2.0) * (sr6 * sr6) - sr6)

    @wp.kernel(module=mod)
    def naive_kernel(
        pos: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        energy: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        u_shift: scalar_t,
        shifted: wp.int32,
        has_box: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        compute_energy: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        ri = pos[i]
        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        e_acc = scalar_t(0.0)
        for j in range(n_atoms):
            if j != i:
                d = pos[j] - ri
                if has_box != 0:
                    d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
                r2 = wp.dot(d, d)
                if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                    coeff = lj_pair_force_coeff(eps, sig2, r2)
                    fi = fi - coeff * d
                    if compute_energy != 0 and j > i:
                        e_acc = e_acc + lj_pair_energy(eps, sig2, r2, u_shift, shifted)
        # Direct per-atom store avoids force atomics and guarantees deterministic summation.
        forces[i] = fi
        if compute_energy != 0 and e_acc != scalar_t(0.0):
            wp.atomic_add(energy, 0, e_acc)

    @wp.kernel(module=mod)
    def cell_kernel(
        sorted_pos: wp.array(dtype=vec_t),
        sorted_keys: wp.array(dtype=wp.int32),
        sorted_vals: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        energy: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        u_shift: scalar_t,
        shifted: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        compute_energy: wp.int32,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        orig_i = sorted_vals[tid]
        ri = sorted_pos[tid]
        c = sorted_keys[tid]
        cz = c % nz
        cy = (c // nz) % ny
        cx = c // (ny * nz)

        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        e_acc = scalar_t(0.0)

        for ox in range(-1, 2):
            ncx = cx + ox
            if ncx < 0:
                ncx = ncx + nx
            elif ncx >= nx:
                ncx = ncx - nx
            for oy in range(-1, 2):
                ncy = cy + oy
                if ncy < 0:
                    ncy = ncy + ny
                elif ncy >= ny:
                    ncy = ncy - ny
                for oz in range(-1, 2):
                    ncz = cz + oz
                    if ncz < 0:
                        ncz = ncz + nz
                    elif ncz >= nz:
                        ncz = ncz - nz
                    nc = (ncx * ny + ncy) * nz + ncz
                    start = cell_starts[nc]
                    end = cell_ends[nc]
                    for tjd in range(start, end):
                        if tjd != tid:
                            d = min_image_vec3(
                                sorted_pos[tjd] - ri,
                                lx,
                                ly,
                                lz,
                                inv_lx,
                                inv_ly,
                                inv_lz,
                            )
                            r2 = wp.dot(d, d)
                            if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                                coeff = lj_pair_force_coeff(eps, sig2, r2)
                                fi = fi - coeff * d
                                if compute_energy != 0:
                                    e_acc = e_acc + lj_pair_energy(
                                        eps, sig2, r2, u_shift, shifted
                                    )

        forces[orig_i] = fi
        if compute_energy != 0 and e_acc != scalar_t(0.0):
            wp.atomic_add(energy, 0, scalar_t(0.5) * e_acc)

    @wp.kernel(module=mod)
    def naive_energy_kernel(
        pos: wp.array(dtype=vec_t),
        energy: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        u_shift: scalar_t,
        shifted: wp.int32,
        has_box: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        ri = pos[i]
        e_acc = scalar_t(0.0)
        for j in range(i + 1, n_atoms):
            d = pos[j] - ri
            if has_box != 0:
                d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                e_acc = e_acc + lj_pair_energy(eps, sig2, r2, u_shift, shifted)
        # Unconditional atomic_add preserves forward SSA values for Warp Tape backward replay.
        wp.atomic_add(energy, 0, e_acc)

    @wp.kernel(module=mod)
    def cell_energy_kernel(
        sorted_pos: wp.array(dtype=vec_t),
        sorted_keys: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        energy: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        u_shift: scalar_t,
        shifted: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        ri = sorted_pos[tid]
        c = sorted_keys[tid]
        cz = c % nz
        cy = (c // nz) % ny
        cx = c // (ny * nz)

        e_acc = scalar_t(0.0)
        for ox in range(-1, 2):
            ncx = cx + ox
            if ncx < 0:
                ncx = ncx + nx
            elif ncx >= nx:
                ncx = ncx - nx
            for oy in range(-1, 2):
                ncy = cy + oy
                if ncy < 0:
                    ncy = ncy + ny
                elif ncy >= ny:
                    ncy = ncy - ny
                for oz in range(-1, 2):
                    ncz = cz + oz
                    if ncz < 0:
                        ncz = ncz + nz
                    elif ncz >= nz:
                        ncz = ncz - nz
                    nc = (ncx * ny + ncy) * nz + ncz
                    start = cell_starts[nc]
                    end = cell_ends[nc]
                    for tjd in range(start, end):
                        if tjd != tid:
                            d = min_image_vec3(
                                sorted_pos[tjd] - ri,
                                lx,
                                ly,
                                lz,
                                inv_lx,
                                inv_ly,
                                inv_lz,
                            )
                            r2 = wp.dot(d, d)
                            if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                                e_acc = e_acc + lj_pair_energy(eps, sig2, r2, u_shift, shifted)
        # Unconditional atomic_add preserves forward SSA values for Warp Tape backward replay.
        wp.atomic_add(energy, 0, scalar_t(0.5) * e_acc)

    @wp.kernel(module=mod)
    def verlet_kernel(
        pos: wp.array(dtype=vec_t),
        counts: wp.array(dtype=wp.int32),
        neighbors: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        energy: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        u_shift: scalar_t,
        shifted: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        compute_energy: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        ri = pos[i]
        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        e_acc = scalar_t(0.0)
        cnt = counts[i]
        for k in range(cnt):
            j = neighbors[k * n_atoms + i]
            d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                coeff = lj_pair_force_coeff(eps, sig2, r2)
                fi = fi - coeff * d
                if compute_energy != 0:
                    e_acc = e_acc + lj_pair_energy(eps, sig2, r2, u_shift, shifted)
        forces[i] = fi
        if compute_energy != 0 and e_acc != scalar_t(0.0):
            wp.atomic_add(energy, 0, scalar_t(0.5) * e_acc)

    @wp.kernel(module=mod)
    def verlet_energy_kernel(
        pos: wp.array(dtype=vec_t),
        counts: wp.array(dtype=wp.int32),
        neighbors: wp.array(dtype=wp.int32),
        energy: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        u_shift: scalar_t,
        shifted: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        ri = pos[i]
        e_acc = scalar_t(0.0)
        cnt = counts[i]
        for k in range(cnt):
            j = neighbors[k * n_atoms + i]
            d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                e_acc = e_acc + lj_pair_energy(eps, sig2, r2, u_shift, shifted)
        # Unconditional atomic_add preserves forward SSA values for Warp Tape backward replay.
        wp.atomic_add(energy, 0, scalar_t(0.5) * e_acc)

    return LJKernels(
        naive_kernel=naive_kernel,
        cell_kernel=cell_kernel,
        verlet_kernel=verlet_kernel,
        naive_energy_kernel=naive_energy_kernel,
        cell_energy_kernel=cell_energy_kernel,
        verlet_energy_kernel=verlet_energy_kernel,
    )


def get_lj_kernels(dtype: DTypeLike = np.float64) -> LJKernels:
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return make_lj_kernels(scalar_t, vec_t, suffix)


def _compute_u_shift(eps: float, sig: float, rc_f: float, shifted: bool) -> float:
    if not shifted or eps == 0.0 or sig == 0.0:
        return 0.0
    sr2 = (sig * sig) / (rc_f * rc_f)
    sr6 = sr2 * sr2 * sr2
    return 4.0 * eps * (sr6 * sr6 - sr6)


def _resolve_r_skin(sig: float, rc_f: float, r_skin: float | None) -> float:
    if r_skin is None:
        return 0.35 * sig if sig > 0.0 else 0.15 * rc_f
    if isinstance(r_skin, (bool, np.bool_)):
        raise TypeError("r_skin must be a real number, not bool.")
    val = float(r_skin)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"r_skin must be finite and >= 0, got {r_skin!r}.")
    return val


def lj_energy_forces_wp(
    pos_wp: wp.array,
    forces_wp: wp.array,
    energy_wp: wp.array | None = None,
    *,
    box: BoxLike | None = None,
    epsilon: float = 1.0,
    sigma: float = 1.0,
    rc: float = 2.5,
    shifted: bool = False,
    method: str = "auto",
    compute_energy: bool = True,
    cell_list: PeriodicCellList | None = None,
    cell_buffers: CellListBuffers | None = None,
    grid: CellGrid | None = None,
    r_skin: float | None = None,
    delta_round: float | None = None,
    neighbor_list: VerletNeighborList | None = None,
    neighbor_buffers: VerletNeighborBuffers | None = None,
    check_displacement: bool = True,
    criterion: str = "max_disp",
    max_neighbors: int | None = None,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> PeriodicCellList | VerletNeighborList | None:
    """Evaluate LJ forces (and optionally energy) on resident GPU arrays."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    pos_dev = str(pos_wp.device)
    dev = pos_dev if device is None else str(wp.get_device(device))
    n_atoms = len(pos_wp)
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    validate_wp_array(forces_wp, name="forces_wp", device=dev, dtype=vec_t, expected_len=n_atoms)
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
    if cell_list is not None:
        if str(wp.get_device(cell_list.device)) != dev:
            raise ValueError(f"cell_list device {cell_list.device} does not match device {dev}.")
        if cell_list.dtype != np_dtype:
            raise ValueError(f"cell_list dtype {cell_list.dtype} does not match dtype {np_dtype}.")
        if cell_list.n_atoms != n_atoms:
            raise ValueError(
                f"cell_list.n_atoms {cell_list.n_atoms} != pos_wp length {n_atoms}."
            )
    if neighbor_buffers is not None:
        if str(wp.get_device(neighbor_buffers.device)) != dev:
            raise ValueError(
                f"neighbor_buffers device {neighbor_buffers.device} does not match device {dev}."
            )
        if neighbor_buffers.dtype != np_dtype:
            raise ValueError(
                f"neighbor_buffers dtype {neighbor_buffers.dtype} does not match dtype {np_dtype}."
            )
    if neighbor_list is not None:
        if str(wp.get_device(neighbor_list.device)) != dev:
            raise ValueError(
                f"neighbor_list device {neighbor_list.device} does not match device {dev}."
            )
        if neighbor_list.dtype != np_dtype:
            raise ValueError(
                f"neighbor_list dtype {neighbor_list.dtype} does not match dtype {np_dtype}."
            )
        if neighbor_list.n_atoms != n_atoms:
            raise ValueError(
                f"neighbor_list.n_atoms {neighbor_list.n_atoms} != pos_wp length {n_atoms}."
            )

    eps, sig, rc_f = _validate_lj_params(epsilon, sigma, rc)
    chosen, resolved_grid = resolve_lj_method(n_atoms, box, rc_f, method=method)

    if chosen == "verlet":
        box_t = validate_box(box)
        is_capturing = wp.get_device(dev).is_capturing
        if (
            (is_capturing or not check_displacement)
            and neighbor_list is not None
            and neighbor_list.buffers.valid
        ):
            if neighbor_list.box != box_t:
                raise ValueError(
                    f"neighbor_list.box {neighbor_list.box} does not match box {box_t}."
                )
            if neighbor_list.rc != rc_f:
                raise ValueError(
                    f"neighbor_list.rc {neighbor_list.rc} does not match rc {rc_f}."
                )
    elif chosen == "cell_list":
        box_t = validate_box(box)
        if cell_list is not None:
            if cell_list.grid.box != box_t:
                raise ValueError(
                    f"cell_list.grid.box {cell_list.grid.box} does not match box {box_t}."
                )
            if cell_list.grid.rc < rc_f or min(cell_list.grid.cell_len) < rc_f:
                raise ValueError(
                    f"cell_list.grid.rc {cell_list.grid.rc} "
                    f"(cell_len={cell_list.grid.cell_len}) is smaller than rc {rc_f}."
                )
        elif grid is not None:
            if grid.box != box_t:
                raise ValueError(f"grid.box {grid.box} does not match box {box_t}.")
            if grid.rc < rc_f or min(grid.cell_len) < rc_f:
                raise ValueError(
                    f"grid.rc {grid.rc} (cell_len={grid.cell_len}) is smaller than rc {rc_f}."
                )

    if compute_energy:
        if energy_wp is None:
            raise ValueError("energy_wp is required when compute_energy=True.")
        energy_wp.zero_()
    elif energy_wp is None:
        # Kernel signature requires a valid device pointer even when compute_energy=0.
        energy_wp = wp.empty(1, dtype=scalar_t, device=dev)

    if n_atoms == 0:
        return neighbor_list if chosen == "verlet" else cell_list

    u_shift = _compute_u_shift(eps, sig, rc_f, shifted)
    sig2 = sig * sig
    rc2 = rc_f * rc_f
    shifted_i = 1 if shifted else 0
    compute_e_i = 1 if compute_energy else 0
    kernels = get_lj_kernels(np_dtype)

    if chosen == "naive":
        if box is not None:
            lx, ly, lz = validate_box(box)
            has_box = 1
            inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
        else:
            lx = ly = lz = 1.0
            inv_lx = inv_ly = inv_lz = 1.0
            has_box = 0
        wp.launch(
            kernels.naive_kernel,
            dim=n_atoms,
            inputs=[
                pos_wp,
                forces_wp,
                energy_wp,
                scalar_t(eps),
                scalar_t(sig2),
                scalar_t(rc2),
                scalar_t(u_shift),
                shifted_i,
                has_box,
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                compute_e_i,
                n_atoms,
            ],
            device=dev,
        )
        return None

    if chosen == "verlet":
        assert box is not None
        r_skin_val = _resolve_r_skin(sig, rc_f, r_skin)
        is_capturing = wp.get_device(dev).is_capturing
        if is_capturing:
            if check_displacement or neighbor_list is None or not neighbor_list.buffers.valid:
                raise RuntimeError(
                    "method='verlet' inside wp.ScopedCapture requires check_displacement=False "
                    "and a prebuilt valid neighbor_list."
                )
            active_nl = neighbor_list
        elif check_displacement or neighbor_list is None or not neighbor_list.buffers.valid:
            active_nl = ensure_verlet_neighbor_list_wp(
                pos_wp,
                box,
                rc_f,
                r_skin_val,
                delta_round=delta_round,
                neighbor_list=neighbor_list,
                buffers=neighbor_buffers,
                check_displacement=check_displacement,
                criterion=criterion,
                max_neighbors=max_neighbors,
                dtype=np_dtype,
                device=dev,
            )
        else:
            active_nl = neighbor_list

        lx, ly, lz = active_nl.box
        wp.launch(
            kernels.verlet_kernel,
            dim=n_atoms,
            inputs=[
                pos_wp,
                active_nl.counts,
                active_nl.neighbors,
                forces_wp,
                energy_wp,
                scalar_t(eps),
                scalar_t(sig2),
                scalar_t(rc2),
                scalar_t(u_shift),
                shifted_i,
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(1.0 / lx),
                scalar_t(1.0 / ly),
                scalar_t(1.0 / lz),
                compute_e_i,
                n_atoms,
            ],
            device=dev,
        )
        return active_nl

    active_grid = grid if grid is not None else resolved_grid
    assert active_grid is not None
    if cell_list is None:
        cell_list = build_cell_list_wp(
            pos_wp,
            active_grid.box,
            rc_f,
            buffers=cell_buffers,
            grid=active_grid,
            requires_grad=False,
            dtype=np_dtype,
            device=dev,
        )

    lx, ly, lz = cell_list.grid.box
    wp.launch(
        kernels.cell_kernel,
        dim=n_atoms,
        inputs=[
            cell_list.sorted_pos,
            cell_list.sorted_keys,
            cell_list.sorted_atom_ids,
            cell_list.cell_starts,
            cell_list.cell_ends,
            forces_wp,
            energy_wp,
            scalar_t(eps),
            scalar_t(sig2),
            scalar_t(rc2),
            scalar_t(u_shift),
            shifted_i,
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            scalar_t(1.0 / lx),
            scalar_t(1.0 / ly),
            scalar_t(1.0 / lz),
            cell_list.grid.nx,
            cell_list.grid.ny,
            cell_list.grid.nz,
            compute_e_i,
            n_atoms,
        ],
        device=dev,
    )
    return cell_list


def lj_energy_forces(
    positions: ArrayLike,
    box: BoxLike | None = None,
    epsilon: float = 1.0,
    sigma: float = 1.0,
    rc: float = 2.5,
    shifted: bool = False,
    method: str = "auto",
    *,
    r_skin: float | None = None,
    delta_round: float | None = None,
    max_neighbors: int | None = None,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
) -> LJResult:
    """Compute Lennard-Jones potential energy, LRC, and analytical forces on GPU."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
    pos_np = validate_positions_array(positions, np_dtype)
    eps, sig, rc_f = _validate_lj_params(epsilon, sigma, rc)
    n_atoms = pos_np.shape[0]
    resolve_lj_method(n_atoms, box, rc_f, method=method)
    lrc = lj_lrc(n_atoms, box, eps, sig, rc_f, shifted=shifted)

    if n_atoms == 0:
        return LJResult(energy=0.0, lrc=lrc, forces=np.empty((0, 3), dtype=np_dtype))

    pos_wp = wp.array(pos_np, dtype=vec_t, device=device)
    forces_wp = wp.empty(n_atoms, dtype=vec_t, device=device)
    energy_wp = wp.zeros(1, dtype=scalar_t, device=device)
    lj_energy_forces_wp(
        pos_wp,
        forces_wp,
        energy_wp,
        box=box,
        epsilon=eps,
        sigma=sig,
        rc=rc_f,
        shifted=shifted,
        method=method,
        compute_energy=True,
        r_skin=r_skin,
        delta_round=delta_round,
        max_neighbors=max_neighbors,
        dtype=np_dtype,
        device=device,
    )
    return LJResult(
        energy=float(energy_wp.numpy()[0]),
        lrc=lrc,
        forces=forces_wp.numpy().astype(np_dtype, copy=False),
    )


def lj_forces_autodiff(
    positions: ArrayLike,
    box: BoxLike | None = None,
    epsilon: float = 1.0,
    sigma: float = 1.0,
    rc: float = 2.5,
    shifted: bool = False,
    method: str = "auto",
    *,
    r_skin: float | None = None,
    delta_round: float | None = None,
    max_neighbors: int | None = None,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
) -> LJResult:
    """Compute Lennard-Jones energy and forces via `wp.Tape` autodiff (`-grad U`)."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
    pos_np = validate_positions_array(positions, np_dtype)
    eps, sig, rc_f = _validate_lj_params(epsilon, sigma, rc)
    n_atoms = pos_np.shape[0]
    chosen, grid = resolve_lj_method(n_atoms, box, rc_f, method=method)
    lrc = lj_lrc(n_atoms, box, eps, sig, rc_f, shifted=shifted)

    if n_atoms == 0:
        return LJResult(energy=0.0, lrc=lrc, forces=np.empty((0, 3), dtype=np_dtype))
    if n_atoms == 1:
        return LJResult(energy=0.0, lrc=lrc, forces=np.zeros((1, 3), dtype=np_dtype))

    u_shift = _compute_u_shift(eps, sig, rc_f, shifted)
    sig2 = sig * sig
    rc2 = rc_f * rc_f
    shifted_i = 1 if shifted else 0
    kernels = get_lj_kernels(np_dtype)

    pos_wp = wp.array(pos_np, dtype=vec_t, device=device, requires_grad=True)
    energy_wp = wp.zeros(1, dtype=scalar_t, device=device, requires_grad=True)
    if pos_wp.grad is not None:
        pos_wp.grad.zero_()
    if energy_wp.grad is not None:
        energy_wp.grad.zero_()

    cell_bufs: CellListBuffers | None = None
    verlet_nl: VerletNeighborList | None = None
    if chosen == "cell_list":
        assert grid is not None
        cell_bufs = CellListBuffers.allocate(
            n_atoms,
            grid.num_cells,
            dtype=np_dtype,
            device=device,
            requires_grad=True,
        )
        cell_bufs.zero_grad()
    elif chosen == "verlet":
        assert box is not None
        r_skin_val = _resolve_r_skin(sig, rc_f, r_skin)
        verlet_nl = ensure_verlet_neighbor_list_wp(
            pos_wp,
            box,
            rc_f,
            r_skin_val,
            delta_round=delta_round,
            max_neighbors=max_neighbors,
            dtype=np_dtype,
            device=device,
        )

    with wp.Tape() as tape:
        if chosen == "naive":
            if box is not None:
                lx, ly, lz = validate_box(box)
                has_box = 1
                inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
            else:
                lx = ly = lz = 1.0
                inv_lx = inv_ly = inv_lz = 1.0
                has_box = 0
            wp.launch(
                kernels.naive_energy_kernel,
                dim=n_atoms,
                inputs=[
                    pos_wp,
                    energy_wp,
                    scalar_t(eps),
                    scalar_t(sig2),
                    scalar_t(rc2),
                    scalar_t(u_shift),
                    shifted_i,
                    has_box,
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    n_atoms,
                ],
                device=device,
            )
        elif chosen == "verlet":
            assert verlet_nl is not None
            lx, ly, lz = verlet_nl.box
            wp.launch(
                kernels.verlet_energy_kernel,
                dim=n_atoms,
                inputs=[
                    pos_wp,
                    verlet_nl.counts,
                    verlet_nl.neighbors,
                    energy_wp,
                    scalar_t(eps),
                    scalar_t(sig2),
                    scalar_t(rc2),
                    scalar_t(u_shift),
                    shifted_i,
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(1.0 / lx),
                    scalar_t(1.0 / ly),
                    scalar_t(1.0 / lz),
                    n_atoms,
                ],
                device=device,
            )
        else:
            assert grid is not None and cell_bufs is not None
            # Gather into sorted_pos inside Tape so adjoints flow back to pos_wp.grad.
            cell_list = build_cell_list_wp(
                pos_wp,
                grid.box,
                rc_f,
                buffers=cell_bufs,
                grid=grid,
                requires_grad=True,
                dtype=np_dtype,
                device=device,
            )
            lx, ly, lz = grid.box
            wp.launch(
                kernels.cell_energy_kernel,
                dim=n_atoms,
                inputs=[
                    cell_list.sorted_pos,
                    cell_list.sorted_keys,
                    cell_list.cell_starts,
                    cell_list.cell_ends,
                    energy_wp,
                    scalar_t(eps),
                    scalar_t(sig2),
                    scalar_t(rc2),
                    scalar_t(u_shift),
                    shifted_i,
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(1.0 / lx),
                    scalar_t(1.0 / ly),
                    scalar_t(1.0 / lz),
                    grid.nx,
                    grid.ny,
                    grid.nz,
                    n_atoms,
                ],
                device=device,
            )

    tape.backward(loss=energy_wp)
    assert pos_wp.grad is not None
    forces_np = (-pos_wp.grad.numpy()).astype(np_dtype, copy=False)
    return LJResult(
        energy=float(energy_wp.numpy()[0]),
        lrc=lrc,
        forces=forces_np,
    )
