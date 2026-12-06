"""Unified GPU-resident `Simulation` engine for `LJSystem`, `WaterSystem`, and `MolecularSystem`."""

import math
import operator
import os
import tempfile
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import TracebackType
from typing import Any, Self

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
    AmberBuffers,
    AmberSystem,
    amber_energy_forces_wp,
    amber_forces_autodiff,
)
from atoms.integrator import VerletBuffers, verlet_step1_wp, verlet_step2_wp
from atoms.lj import (
    LJBuffers,
    lj_energy_forces_wp,
    lj_forces_autodiff,
    lj_lrc,
    resolve_lj_method,
)
from atoms.neighbor_list import (
    VerletNeighborList,
    build_verlet_neighbor_list_wp,
    certified_delta_round,
    ensure_verlet_neighbor_list_wp,
    launch_displacement_check_wp,
    validate_verlet_params,
)
from atoms.pbc import (
    DTypeLike,
    build_cell_list_wp,
    ensure_no_bool,
    get_pbc_kernels,
    resolve_dtype,
    validate_positions_array,
)
from atoms.sdk.certificates import (
    SPME_THEOREM,
    CertificateReport,
    EwaldCertificate,
    LJForceErrorCertificate,
    NeighborListCertificate,
    certify_ewald,
    certify_lj_force,
    certify_neighbor_list,
)
from atoms.sdk.integrators import (
    KB_KJ_MOL_K,
    KJ_MOL_NM3_TO_BAR,
    LangevinIntegrator,
    VerletIntegrator,
)
from atoms.sdk.reporters import Reporter, SimulationState
from atoms.sdk.systems import (
    LJSystem,
    MolecularSystem,
    WaterSystem,
    _check_no_exact_overlaps,
    unwrap_water_molecules,
)
from atoms.spme import (
    SPCE_EPS_O_KJ_MOL,
    SPCE_K_ANGLE,
    SPCE_K_BOND,
    SPCE_Q_H,
    SPCE_Q_O,
    SPCE_R0_NM,
    SPCE_SIGMA_O_NM,
    SPCE_THETA0_RAD,
    SPMEBuffers,
    SPMEWaterStepper,
    spme_choose_parameters,
    spme_energy_forces_wp,
    spme_forces_autodiff,
)

CustomForceFn = Callable[
    [np.ndarray, tuple[float, float, float] | None],
    tuple[float, np.ndarray],
]


@wp.kernel(module="atoms_sdk_sim_ctr")
def _inc_step_kernel(step_counter: wp.array(dtype=wp.int32)) -> None:
    if wp.tid() == 0:
        step_counter[0] = step_counter[0] + 1


@dataclass(frozen=True)
class _SDKKernels:
    drift_half: Any
    baoab_ou: Any
    add_vec3_inplace: Any
    wrap_and_track_images: Any


@lru_cache(maxsize=4)
def _make_sdk_kernels(scalar_t: Any, vec_t: Any, suffix: str) -> _SDKKernels:
    pbc = get_pbc_kernels(suffix)
    wrap_vec3 = pbc.wrap_vec3
    mod = f"atoms_sdk_sim_{suffix}"

    @wp.kernel(module=mod)
    def drift_half(
        pos: wp.array(dtype=vec_t),
        vel: wp.array(dtype=vec_t),
        half_dt: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        wrap: wp.int32,
        n_atoms: wp.int32,
    ) -> None:
        i = wp.tid()
        if i >= n_atoms:
            return
        p_new = pos[i] + half_dt * vel[i]
        if wrap != 0:
            p_new = wrap_vec3(p_new, lx, ly, lz)
        pos[i] = p_new

    @wp.kernel(module=mod)
    def baoab_ou(
        vel: wp.array(dtype=vec_t),
        masses: wp.array(dtype=scalar_t),
        step_counter: wp.array(dtype=wp.int32),
        c1: scalar_t,
        c2_sqrt_kt: scalar_t,
        seed: wp.int32,
        n_atoms: wp.int32,
    ) -> None:
        i = wp.tid()
        if i >= n_atoms:
            return
        step = step_counter[0]
        rng = wp.rand_init(seed, i + step * n_atoms)
        z = vec_t(
            scalar_t(wp.randn(rng)),
            scalar_t(wp.randn(rng)),
            scalar_t(wp.randn(rng)),
        )
        sigma_v = c2_sqrt_kt / wp.sqrt(masses[i])
        vel[i] = c1 * vel[i] + sigma_v * z

    @wp.kernel(module=mod)
    def add_vec3_inplace(
        dst: wp.array(dtype=vec_t),
        src: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ) -> None:
        i = wp.tid()
        if i >= n_atoms:
            return
        dst[i] = dst[i] + src[i]

    @wp.kernel(module=mod)
    def wrap_and_track_images(
        pos: wp.array(dtype=vec_t),
        image_flags: wp.array(dtype=wp.int64),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        n_atoms: wp.int32,
    ) -> None:
        i = wp.tid()
        if i >= n_atoms:
            return
        r = pos[i]

        kx = wp.floor(r[0] / lx)
        wx = r[0] - lx * kx
        if wx >= lx:
            wx = scalar_t(0.0)
            kx = kx + scalar_t(1.0)
        elif wx < scalar_t(0.0):
            wx = wx + lx
            kx = kx - scalar_t(1.0)
            if wx >= lx:
                wx = scalar_t(0.0)
                kx = kx + scalar_t(1.0)

        ky = wp.floor(r[1] / ly)
        wy = r[1] - ly * ky
        if wy >= ly:
            wy = scalar_t(0.0)
            ky = ky + scalar_t(1.0)
        elif wy < scalar_t(0.0):
            wy = wy + ly
            ky = ky - scalar_t(1.0)
            if wy >= ly:
                wy = scalar_t(0.0)
                ky = ky + scalar_t(1.0)

        kz = wp.floor(r[2] / lz)
        wz = r[2] - lz * kz
        if wz >= lz:
            wz = scalar_t(0.0)
            kz = kz + scalar_t(1.0)
        elif wz < scalar_t(0.0):
            wz = wz + lz
            kz = kz - scalar_t(1.0)
            if wz >= lz:
                wz = scalar_t(0.0)
                kz = kz + scalar_t(1.0)

        pos[i] = vec_t(wx, wy, wz)
        base = 3 * i
        image_flags[base] = image_flags[base] + wp.int64(kx)
        image_flags[base + 1] = image_flags[base + 1] + wp.int64(ky)
        image_flags[base + 2] = image_flags[base + 2] + wp.int64(kz)

    return _SDKKernels(
        drift_half=drift_half,
        baoab_ou=baoab_ou,
        add_vec3_inplace=add_vec3_inplace,
        wrap_and_track_images=wrap_and_track_images,
    )


def _get_sdk_kernels(dtype: DTypeLike) -> _SDKKernels:
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return _make_sdk_kernels(scalar_t, vec_t, suffix)


@dataclass(frozen=True)
class _LJVirialKernels:
    naive_virial: Any
    cell_virial: Any
    verlet_virial: Any


@lru_cache(maxsize=4)
def _make_lj_virial_kernels(scalar_t: Any, vec_t: Any, suffix: str) -> _LJVirialKernels:
    pbc = get_pbc_kernels(suffix)
    min_image_vec3 = pbc.min_image_vec3
    mod = f"atoms_sdk_virial_{suffix}"

    @wp.func
    def lj_pair_virial(eps: scalar_t, sig2: scalar_t, r2: scalar_t) -> scalar_t:
        if eps == scalar_t(0.0) or sig2 == scalar_t(0.0):
            return scalar_t(0.0)
        sr2 = sig2 / r2
        sr6 = sr2 * sr2 * sr2
        return scalar_t(24.0) * eps * (scalar_t(2.0) * (sr6 * sr6) - sr6)

    @wp.kernel(module=mod)
    def naive_virial(
        pos: wp.array(dtype=vec_t),
        virial: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_atoms: wp.int32,
    ) -> None:
        i = wp.tid()
        if i >= n_atoms:
            return
        ri = pos[i]
        w_acc = scalar_t(0.0)
        for j in range(i + 1, n_atoms):
            d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                w_acc = w_acc + lj_pair_virial(eps, sig2, r2)
        if w_acc != scalar_t(0.0):
            wp.atomic_add(virial, 0, w_acc)

    @wp.kernel(module=mod)
    def cell_virial(
        sorted_pos: wp.array(dtype=vec_t),
        sorted_keys: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        virial: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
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
    ) -> None:
        tid = wp.tid()
        if tid >= n_atoms:
            return
        ri = sorted_pos[tid]
        c = sorted_keys[tid]
        cz = c % nz
        cy = (c // nz) % ny
        cx = c // (ny * nz)

        w_acc = scalar_t(0.0)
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
                            if (
                                eps > scalar_t(0.0)
                                and sig2 > scalar_t(0.0)
                                and r2 > scalar_t(0.0)
                                and r2 <= rc2
                            ):
                                w_acc = w_acc + lj_pair_virial(eps, sig2, r2)
        if w_acc != scalar_t(0.0):
            wp.atomic_add(virial, 0, scalar_t(0.5) * w_acc)

    @wp.kernel(module=mod)
    def verlet_virial(
        pos: wp.array(dtype=vec_t),
        counts: wp.array(dtype=wp.int32),
        neighbors: wp.array(dtype=wp.int32),
        virial: wp.array(dtype=scalar_t),
        eps: scalar_t,
        sig2: scalar_t,
        rc2: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_atoms: wp.int32,
    ) -> None:
        i = wp.tid()
        if i >= n_atoms:
            return
        ri = pos[i]
        w_acc = scalar_t(0.0)
        cnt = counts[i]
        for k in range(cnt):
            j = neighbors[k * n_atoms + i]
            d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:
                w_acc = w_acc + lj_pair_virial(eps, sig2, r2)
        if w_acc != scalar_t(0.0):
            wp.atomic_add(virial, 0, scalar_t(0.5) * w_acc)

    return _LJVirialKernels(
        naive_virial=naive_virial,
        cell_virial=cell_virial,
        verlet_virial=verlet_virial,
    )


def _get_lj_virial_kernels(dtype: DTypeLike) -> _LJVirialKernels:
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return _make_lj_virial_kernels(scalar_t, vec_t, suffix)


def _validate_vec3_array(
    values: ArrayLike,
    np_dtype: np.dtype[Any],
    name: str,
) -> np.ndarray:
    ensure_no_bool(values, name)
    arr = np.asarray(values, dtype=np_dtype)
    if arr.size == 0 and arr.ndim == 1 and arr.shape[0] == 0:
        return np.empty((0, 3), dtype=np_dtype)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"{name} must have shape (N, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite numbers.")
    return np.ascontiguousarray(arr)


def _translate_nl_margin_error(exc: ValueError) -> ValueError:
    msg = str(exc)
    if "wrap_positions=True" not in msg:
        return exc
    return ValueError(
        msg.replace(
            "enable wrap_positions=True, increase r_skin, or use float64.",
            "wrap coordinates first via system.wrapped() or atoms.wrap_positions(pos, box), "
            "increase r_skin, or use precision='float64'.",
        )
    )


def _lj_pressure_lrc_kj_mol_nm3(
    n_atoms: int,
    box: tuple[float, float, float],
    epsilon: float,
    sigma: float,
    rc: float,
    *,
    shifted: bool,
) -> float:
    """Isotropic LJ long-range pressure correction P_LRC in kJ/(mol*nm^3)."""
    if shifted or n_atoms == 0 or epsilon == 0.0 or sigma == 0.0:
        return 0.0
    vol = box[0] * box[1] * box[2]
    rho = float(n_atoms) / vol
    sr = sigma / rc
    sr3 = sr * sr * sr
    sr9 = sr3 * sr3 * sr3
    s3 = sigma * sigma * sigma
    return (16.0 / 3.0) * math.pi * (rho * rho) * epsilon * s3 * ((2.0 / 3.0) * sr9 - sr3)


def _validate_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool.")
    out = int(operator.index(val))
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}.")
    return out


def _validate_pos_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool.")
    out = int(operator.index(val))
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}.")
    return out


def _atoms_version() -> str:
    import atoms

    return str(getattr(atoms, "__version__", "unknown"))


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


def _measure_lj_live_bounds(
    positions: np.ndarray,
    box: tuple[float, float, float],
    rc: float,
    lj_nl: VerletNeighborList | None = None,
) -> tuple[float | None, int]:
    """Measure exact live `(min_periodic_distance_within_rc, max_neighbors_within_rc)`."""
    n = int(positions.shape[0])
    if n < 2:
        return None, 0
    box_arr = np.asarray(box, dtype=np.float64)
    rc2 = rc * rc

    if (
        lj_nl is not None
        and lj_nl.n_atoms == n
        and int(lj_nl.overflow_flag.numpy()[0]) == 0
        and int(lj_nl.needs_rebuild.numpy()[0]) == 0
    ):
        counts_np = lj_nl.counts.numpy()[:n].astype(np.int64, copy=False)
        max_c = int(np.max(counts_np))
        if max_c == 0:
            return None, 0
        max_nb = lj_nl.max_neighbors
        nb_mat = lj_nl.neighbors.numpy()[: max_nb * n].reshape(max_nb, n)
        min_r2 = math.inf
        max_nb_rc = 0
        chunk = 4096
        for start in range(0, n, chunk):
            end = min(n, start + chunk)
            sub_counts = counts_np[start:end]
            sub_max = int(np.max(sub_counts))
            if sub_max == 0:
                continue
            row_idx = np.arange(sub_max, dtype=np.int64)[:, None]
            k_idx, local_i = np.nonzero(row_idx < sub_counts[None, :])
            i_idx = start + local_i
            j_idx = nb_mat[k_idx, i_idx]
            diff = positions[j_idx] - positions[i_idx]
            diff -= box_arr * np.rint(diff / box_arr)
            r2 = np.sum(diff * diff, axis=1)
            within = (r2 > 0.0) & (r2 <= rc2)
            if np.any(within):
                min_r2 = min(min_r2, float(np.min(r2[within])))
                chunk_nb = np.bincount(local_i[within], minlength=end - start)
                max_nb_rc = max(max_nb_rc, int(np.max(chunk_nb)))
        return (math.sqrt(min_r2) if math.isfinite(min_r2) else None), max_nb_rc

    lx, ly, lz = box
    nx = math.floor(lx / rc)
    ny = math.floor(ly / rc)
    nz = math.floor(lz / rc)
    if min(nx, ny, nz) >= 3 and n > 256:
        # Half-shell offsets test each unordered adjacent cell pair once without double-counting
        # because nx, ny, nz >= 3 prevents opposite wrapped offsets from aliasing.
        w = positions - box_arr * np.floor(positions / box_arr)
        cx = np.clip(np.floor(w[:, 0] * (nx / lx)).astype(np.int64), 0, nx - 1)
        cy = np.clip(np.floor(w[:, 1] * (ny / ly)).astype(np.int64), 0, ny - 1)
        cz = np.clip(np.floor(w[:, 2] * (nz / lz)).astype(np.int64), 0, nz - 1)
        keys = (cx * ny + cy) * nz + cz
        order = np.argsort(keys, kind="mergesort")
        sorted_keys = keys[order]
        uniq_cells, starts, counts = np.unique(
            sorted_keys, return_index=True, return_counts=True
        )
        cell_slices: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for cell_id, s, c in zip(uniq_cells.tolist(), starts.tolist(), counts.tolist(), strict=True):
            idx_c = order[s : s + c]
            cell_slices[cell_id] = (idx_c, positions[idx_c])

        forward_offsets = (
            (0, 0, 1),
            (0, 1, -1),
            (0, 1, 0),
            (0, 1, 1),
            (1, -1, -1),
            (1, -1, 0),
            (1, -1, 1),
            (1, 0, -1),
            (1, 0, 0),
            (1, 0, 1),
            (1, 1, -1),
            (1, 1, 0),
            (1, 1, 1),
        )
        deg = np.zeros(n, dtype=np.int64)
        min_r2 = math.inf
        for cell_id, (idx_a, pts_a) in cell_slices.items():
            m_a = int(idx_a.shape[0])
            if m_a >= 2:
                diff = pts_a[:, None, :] - pts_a[None, :, :]
                diff -= box_arr * np.rint(diff / box_arr)
                r2 = np.sum(diff * diff, axis=2)
                iu, ju = np.triu_indices(m_a, k=1)
                r2_u = r2[iu, ju]
                within = (r2_u > 0.0) & (r2_u <= rc2)
                if np.any(within):
                    min_r2 = min(min_r2, float(np.min(r2_u[within])))
                    np.add.at(deg, idx_a[iu[within]], 1)
                    np.add.at(deg, idx_a[ju[within]], 1)

            c_z = cell_id % nz
            c_y = (cell_id // nz) % ny
            c_x = cell_id // (ny * nz)
            for ox, oy, oz in forward_offsets:
                ncx = (c_x + ox) % nx
                ncy = (c_y + oy) % ny
                ncz = (c_z + oz) % nz
                nb_id = (ncx * ny + ncy) * nz + ncz
                nb_entry = cell_slices.get(nb_id)
                if nb_entry is None:
                    continue
                idx_b, pts_b = nb_entry
                diff = pts_a[:, None, :] - pts_b[None, :, :]
                diff -= box_arr * np.rint(diff / box_arr)
                r2 = np.sum(diff * diff, axis=2)
                within = (r2 > 0.0) & (r2 <= rc2)
                if np.any(within):
                    min_r2 = min(min_r2, float(np.min(r2[within])))
                    deg[idx_a] += np.sum(within, axis=1)
                    deg[idx_b] += np.sum(within, axis=0)
        return (math.sqrt(min_r2) if math.isfinite(min_r2) else None), int(np.max(deg))

    min_r2 = math.inf
    max_nb_rc = 0
    # Chunk rows to bound peak temporary memory to O(chunk * N).
    chunk = 128
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        diff = positions[start:end, None, :] - positions[None, :, :]
        diff -= box_arr * np.rint(diff / box_arr)
        r2 = np.sum(diff * diff, axis=2)
        for local_i in range(end - start):
            r2[local_i, start + local_i] = math.inf
        within = (r2 > 0.0) & (r2 <= rc2)
        if np.any(within):
            min_r2 = min(min_r2, float(np.min(r2[within])))
            max_nb_rc = max(max_nb_rc, int(np.max(np.sum(within, axis=1))))
    return (math.sqrt(min_r2) if math.isfinite(min_r2) else None), max_nb_rc


def _water_exclusions_array(n_mol: int) -> np.ndarray:
    m = np.arange(n_mol, dtype=np.int32)
    o = 3 * m
    h1 = o + 1
    h2 = o + 2
    excl = np.empty((3 * n_mol, 2), dtype=np.int32)
    excl[0::3, 0] = o
    excl[0::3, 1] = h1
    excl[1::3, 0] = o
    excl[1::3, 1] = h2
    excl[2::3, 0] = h1
    excl[2::3, 1] = h2
    return excl


def _water_bonded_energy_f64(
    pos_f64: np.ndarray,
    box: tuple[float, float, float] | None = None,
) -> float:
    d1 = pos_f64[1::3] - pos_f64[0::3]
    d2 = pos_f64[2::3] - pos_f64[0::3]
    if box is not None:
        box_arr = np.asarray(box, dtype=np.float64)
        d1 = d1 - box_arr * np.rint(d1 / box_arr)
        d2 = d2 - box_arr * np.rint(d2 / box_arr)
    r1 = np.linalg.norm(d1, axis=1)
    r2 = np.linalg.norm(d2, axis=1)
    e_bond = 0.5 * SPCE_K_BOND * float(np.sum((r1 - SPCE_R0_NM) ** 2 + (r2 - SPCE_R0_NM) ** 2))
    denom = np.maximum(r1 * r2, 1e-30)
    cos_t = np.clip(np.sum(d1 * d2, axis=1) / denom, -1.0, 1.0)
    e_angle = 0.5 * SPCE_K_ANGLE * float(np.sum((np.arccos(cos_t) - SPCE_THETA0_RAD) ** 2))
    return e_bond + e_angle


class Simulation:
    """Unified GPU-resident molecular dynamics simulation engine."""

    def __init__(
        self,
        system: LJSystem | WaterSystem | MolecularSystem,
        integrator: VerletIntegrator | LangevinIntegrator | None = None,
        *,
        precision: DTypeLike = "float32",
        device: str = "auto",
        use_cuda_graph: bool = True,
        custom_forces: Sequence[CustomForceFn] = (),
    ) -> None:
        if not isinstance(system, (LJSystem, WaterSystem, MolecularSystem)):
            raise TypeError(
                "system must be LJSystem, WaterSystem, or MolecularSystem, "
                f"got {type(system).__name__}."
            )
        if integrator is None:
            if isinstance(system, WaterSystem):
                default_dt = 0.0005
            elif isinstance(system, MolecularSystem):
                default_dt = 0.001
            else:
                default_dt = 0.002
            resolved_integrator: VerletIntegrator | LangevinIntegrator = VerletIntegrator(
                dt=default_dt
            )
        elif isinstance(integrator, (VerletIntegrator, LangevinIntegrator)):
            resolved_integrator = integrator
        else:
            raise TypeError(
                "integrator must be VerletIntegrator, LangevinIntegrator, or None, "
                f"got {type(integrator).__name__}."
            )

        if not isinstance(use_cuda_graph, (bool, np.bool_)):
            raise TypeError(f"use_cuda_graph must be bool, got {type(use_cuda_graph).__name__}.")

        if isinstance(custom_forces, (str, bytes, bytearray, memoryview, Mapping)) or callable(
            custom_forces
        ):
            raise TypeError(
                "custom_forces must be a sequence of callables, "
                f"got {type(custom_forces).__name__}."
            )
        custom_force_list = list(custom_forces)
        for idx, fn in enumerate(custom_force_list):
            if not callable(fn):
                raise TypeError(
                    f"custom_forces[{idx}] must be callable, got {type(fn).__name__}."
                )

        wp.init()
        np_dtype, scalar_t, vec_t, suffix = resolve_dtype(precision)
        if isinstance(device, str) and device.strip().lower() == "auto":
            resolved_device: Any = "cuda:0" if wp.is_cuda_available() else "cpu"
        else:
            resolved_device = device
        dev_obj = wp.get_device(resolved_device)
        dev = str(dev_obj)

        self.system = system
        self.integrator = resolved_integrator
        self.dtype = np_dtype
        self.precision = "float32" if np_dtype == np.dtype(np.float32) else "float64"
        self._scalar_t = scalar_t
        self._vec_t = vec_t
        self._suffix = suffix
        self.device = dev
        self._is_cuda = bool(dev_obj.is_cuda)
        self.use_cuda_graph = bool(use_cuda_graph and self._is_cuda)
        self._kernels = _get_sdk_kernels(np_dtype)
        self._custom_forces: list[CustomForceFn] = custom_force_list
        self._custom_forces_scratch_wp: wp.array | None = None

        self._n_atoms: int = system.n_atoms
        self._masses_f64: np.ndarray = np.ascontiguousarray(system.masses, dtype=np.float64)
        self.step_count: int = 0
        self.time_ps: float = 0.0
        self._clock_base_time_ps: float = 0.0
        self._clock_stage_steps: int = 0
        self._closed: bool = False
        self._com_removed: bool = False
        self._total_step_wall_s: float = 0.0
        self._total_steps_timed: int = 0
        self._total_sim_ps_timed: float = 0.0
        self._total_call_wall_s: float = 0.0
        self._total_call_ps_timed: float = 0.0

        self._step_ctr: wp.array = wp.zeros(1, dtype=wp.int32, device=dev)
        self._image_flags_wp: wp.array | None = (
            wp.zeros(3 * self._n_atoms, dtype=wp.int64, device=dev)
            if system.box is not None
            else None
        )
        self._ou_c1: float = 1.0
        self._ou_c2_sqrt_kt: float = 0.0
        self._ou_c1_half: float = 1.0
        self._ou_c2_half_sqrt_kt: float = 0.0
        self._update_ou_params()

        # Backend slots (populated for the active system kind).
        self._kind: str = ""
        self._lj_bufs: VerletBuffers | None = None
        self._lj_nl: VerletNeighborList | None = None
        self._lj_method: str = ""
        self._lj_grid: Any = None
        self._lj_r_skin: float | None = None
        self._lj_delta_round: float | None = None
        self._lj_lrc: float = 0.0
        self._lj_graph_s1: Any = None
        self._lj_graph_fs: Any = None
        self._lj_virial_wp: wp.array | None = None
        self._lj_virial_kernels: _LJVirialKernels | None = None

        self._water_stepper: SPMEWaterStepper | None = None
        self._water_charges_f64: np.ndarray | None = None
        self._water_exclusions: np.ndarray | None = None
        self._water_energy_spme_bufs: SPMEBuffers | None = None
        self._water_energy_lj_bufs: LJBuffers | None = None
        self._water_energy_lj_method: str = ""
        self._water_energy_lj_grid: Any = None

        self._mol_pos_wp: wp.array | None = None
        self._mol_vel_wp: wp.array | None = None
        self._mol_masses_wp: wp.array | None = None
        self._amber_bufs: AmberBuffers | None = None
        self._amber_no_q: AmberSystem | None = None
        self._ewald_bufs: EwaldBuffers | None = None
        self._ewald_alpha: float | None = None
        self._ewald_kmax: tuple[int, int, int] | None = None
        self._spme_bufs: SPMEBuffers | None = None
        self._spme_alpha: float | None = None
        self._spme_grid: tuple[int, int, int] | None = None
        self._mol_graph_step: Any = None

        if isinstance(system, LJSystem):
            self._init_lj(system)
        elif isinstance(system, WaterSystem):
            self._init_water(system)
        else:
            self._init_molecular(system)

    # ------------------------------------------------------------------
    # Backend initialization
    # ------------------------------------------------------------------

    def _init_lj(self, sys: LJSystem) -> None:
        self._kind = "lj"
        chosen, grid = resolve_lj_method(sys.n_atoms, sys.box, sys.rc, method=sys.method)
        self._lj_method = chosen
        self._lj_grid = grid

        if chosen == "verlet":
            r_skin = (
                sys.r_skin
                if sys.r_skin is not None
                else (0.35 * sys.sigma if sys.sigma > 0.0 else 0.15 * sys.rc)
            )
            _, r_skin_v, delta_v, _ = validate_verlet_params(
                sys.rc, r_skin, None, dtype=self.dtype
            )
            self._lj_r_skin = r_skin_v
            self._lj_delta_round = delta_v
        else:
            self._lj_r_skin = sys.r_skin
            self._lj_delta_round = None

        self._lj_lrc = lj_lrc(
            sys.n_atoms,
            sys.box,
            sys.epsilon,
            sys.sigma,
            sys.rc,
            shifted=sys.shifted,
        )
        vel0 = np.zeros_like(sys.positions)
        self._lj_bufs = VerletBuffers.from_numpy(
            sys.positions,
            vel0,
            forces=None,
            masses=sys.masses,
            box=sys.box if chosen in ("cell_list", "verlet") else None,
            rc=sys.rc if chosen in ("cell_list", "verlet") else None,
            r_skin=self._lj_r_skin if chosen == "verlet" else None,
            delta_round=self._lj_delta_round if chosen == "verlet" else None,
            dtype=self.dtype,
            device=self.device,
        )
        self._lj_virial_wp = wp.zeros(1, dtype=self._scalar_t, device=self.device)
        self._lj_virial_kernels = _get_lj_virial_kernels(self.dtype)
        self._eval_lj_forces(compute_energy=False)
        if self._custom_forces:
            self._apply_custom_forces_wp()

    def _init_water(self, sys: WaterSystem) -> None:
        if not self._is_cuda and self.dtype == np.dtype(np.float32):
            raise ValueError(
                "WaterSystem on device='cpu' requires precision='float64' "
                "(or use device='cuda:0' for float32)."
            )
        self._kind = "water"
        vel0 = np.zeros_like(sys.positions)
        try:
            self._water_stepper = SPMEWaterStepper(
                sys.positions,
                vel0,
                sys.box,
                rc=sys.rc,
                tol=sys.tol,
                alpha=sys.alpha,
                grid=sys.grid,
                order=sys.order,
                dt=self.integrator.dt,
                r_skin=sys.r_skin,
                r_oh_pad=sys.r_oh_pad,
                max_neighbors=sys.max_neighbors,
                dtype=self.dtype,
                device=self.device,
                use_cuda_graph=(self.use_cuda_graph and not self._custom_forces),
            )
        except ValueError as exc:
            translated = _translate_nl_margin_error(exc)
            if translated is exc:
                raise
            raise translated from None
        self._water_charges_f64 = np.tile(
            np.array([SPCE_Q_O, SPCE_Q_H, SPCE_Q_H], dtype=np.float64),
            sys.n_molecules,
        )
        self._water_exclusions = _water_exclusions_array(sys.n_molecules)
        if self._custom_forces:
            self._apply_custom_forces_wp()

    def _init_molecular(self, sys: MolecularSystem) -> None:
        self._kind = "molecular"
        pos_arr = np.ascontiguousarray(sys.positions, dtype=self.dtype)
        vel_arr = np.zeros_like(pos_arr)
        masses_arr = np.ascontiguousarray(sys.masses, dtype=self.dtype)

        self._mol_pos_wp = wp.array(pos_arr, dtype=self._vec_t, device=self.device)
        self._mol_vel_wp = wp.array(vel_arr, dtype=self._vec_t, device=self.device)
        self._mol_masses_wp = wp.array(masses_arr, dtype=self._scalar_t, device=self.device)

        if sys.electrostatics == "cutoff":
            self._amber_bufs = AmberBuffers.from_system(
                sys.amber, dtype=self.dtype, device=self.device
            )
        else:
            assert sys.box is not None and sys.rc is not None
            # Zero out charges in AmberSystem so Coulomb and 1-4 Coulomb are handled solely by Ewald/SPME.
            self._amber_no_q = AmberSystem(
                charges=np.zeros(sys.n_atoms, dtype=np.float64),
                sigmas=sys.amber.sigmas,
                epsilons=sys.amber.epsilons,
                bonds=sys.amber.bonds,
                angles=sys.amber.angles,
                dihedrals=sys.amber.dihedrals,
                exclusions=sys.amber.exclusions,
                pairs14=sys.amber.pairs14,
                coulomb_const=sys.amber.coulomb_const,
                lj14_scale=sys.amber.lj14_scale,
                coulomb14_scale=sys.amber.coulomb14_scale,
            )
            self._amber_bufs = AmberBuffers.from_system(
                self._amber_no_q, dtype=self.dtype, device=self.device
            )
            if sys.electrostatics == "ewald":
                if sys.certified_ewald:
                    alpha, kmax = ewald_choose_parameters(
                        sys.box,
                        sys.rc,
                        tol=sys.ewald_tol,
                        certified=True,
                        charges=sys.amber.charges,
                        coulomb_const=sys.amber.coulomb_const,
                    )
                else:
                    alpha, kmax = ewald_choose_parameters(
                        sys.box,
                        sys.rc,
                        tol=sys.ewald_tol,
                        certified=False,
                    )
                self._ewald_alpha = alpha
                self._ewald_kmax = kmax
                self._ewald_bufs = EwaldBuffers.from_system(
                    sys.amber.charges,
                    sys.box,
                    alpha,
                    sys.rc,
                    kmax,
                    exclusions=sys.amber.exclusions,
                    pairs14=sys.amber.pairs14,
                    coulomb14_scale=sys.amber.coulomb14_scale,
                    coulomb_const=sys.amber.coulomb_const,
                    dtype=self.dtype,
                    device=self.device,
                )
            elif sys.electrostatics == "spme":
                alpha, grid = spme_choose_parameters(sys.box, sys.rc, tol=sys.ewald_tol)
                self._spme_alpha = alpha
                self._spme_grid = grid
                self._spme_bufs = SPMEBuffers.from_system(
                    sys.amber.charges,
                    sys.box,
                    alpha,
                    sys.rc,
                    grid,
                    exclusions=sys.amber.exclusions,
                    pairs14=sys.amber.pairs14,
                    coulomb14_scale=sys.amber.coulomb14_scale,
                    coulomb_const=sys.amber.coulomb_const,
                    dtype=self.dtype,
                    device=self.device,
                )

        self._eval_molecular_forces(compute_energy=False)
        if self._custom_forces:
            self._apply_custom_forces_wp()

    # ------------------------------------------------------------------
    # Lifecycle, stage transitions, and checkpoints
    # ------------------------------------------------------------------

    def _update_ou_params(self) -> None:
        if isinstance(self.integrator, LangevinIntegrator):
            gamma = self.integrator.friction
            dt = self.integrator.dt
            temp = self.integrator.temperature
            self._ou_c1 = math.exp(-gamma * dt)
            self._ou_c2_sqrt_kt = math.sqrt(
                max(0.0, 1.0 - self._ou_c1 * self._ou_c1) * KB_KJ_MOL_K * temp
            )
            self._ou_c1_half = math.exp(-0.5 * gamma * dt)
            self._ou_c2_half_sqrt_kt = math.sqrt(
                max(0.0, 1.0 - self._ou_c1_half * self._ou_c1_half) * KB_KJ_MOL_K * temp
            )
        else:
            self._ou_c1 = 1.0
            self._ou_c2_sqrt_kt = 0.0
            self._ou_c1_half = 1.0
            self._ou_c2_half_sqrt_kt = 0.0

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Simulation has been closed.")

    def close(self) -> None:
        """Release GPU plans, buffers, and CUDA graph handles."""
        if self._closed:
            return
        self._closed = True
        if self._water_stepper is not None:
            self._water_stepper.close()
        if self._water_energy_spme_bufs is not None:
            self._water_energy_spme_bufs.close()
            self._water_energy_spme_bufs = None
        self._water_energy_lj_bufs = None
        if self._spme_bufs is not None:
            self._spme_bufs.close()
            self._spme_bufs = None
        self._lj_graph_s1 = None
        self._lj_graph_fs = None
        self._mol_graph_step = None
        self._custom_forces_scratch_wp = None

    def set_integrator(
        self,
        integrator: VerletIntegrator | LangevinIntegrator,
        *,
        reset_clock: bool = False,
    ) -> None:
        """Switch integrator or timestep in-place on the GPU-resident simulation."""
        self._check_open()
        if not isinstance(integrator, (VerletIntegrator, LangevinIntegrator)):
            raise TypeError(
                "integrator must be VerletIntegrator or LangevinIntegrator, "
                f"got {type(integrator).__name__}."
            )
        if not isinstance(reset_clock, (bool, np.bool_)):
            raise TypeError("reset_clock must be a boolean.")

        prev_dt = self.integrator.dt
        self.integrator = integrator
        self._update_ou_params()

        if reset_clock:
            # Keep `_step_ctr` monotonic across clock resets so Langevin RNG draws never replay.
            self.step_count = 0
            self.time_ps = 0.0
            self._clock_base_time_ps = 0.0
            self._clock_stage_steps = 0
            self._total_step_wall_s = 0.0
            self._total_steps_timed = 0
            self._total_sim_ps_timed = 0.0
            self._total_call_wall_s = 0.0
            self._total_call_ps_timed = 0.0
        else:
            self._clock_base_time_ps = self.time_ps
            self._clock_stage_steps = 0

        if self._kind == "lj":
            # Cached CUDA graphs embed dt and integrator kernels; clear so next Verlet step recaptures.
            self._lj_graph_s1 = None
            self._lj_graph_fs = None
        elif self._kind == "water":
            assert self._water_stepper is not None
            st = self._water_stepper
            if integrator.dt != prev_dt:
                st.dt = float(integrator.dt)
                if st.use_cuda_graph and not self._custom_forces:
                    st._capture_graphs()
        else:
            self._mol_graph_step = None

    def save_checkpoint(self, path: str | Path) -> Path:
        """Save positions, velocities, optional box, clock, and RNG counter to a `.npz` file."""
        self._check_open()
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        rng_counter = int(self._step_ctr.numpy()[0])
        payload: dict[str, np.ndarray] = {
            "positions": self.positions.astype(np.float64, copy=False),
            "velocities": self.velocities.astype(np.float64, copy=False),
            "step_count": np.array(self.step_count, dtype=np.int64),
            "time_ps": np.array(self.time_ps, dtype=np.float64),
            "com_removed": np.array(self._com_removed, dtype=np.bool_),
            "rng_counter": np.array(rng_counter, dtype=np.int64),
        }
        if self.system.box is not None:
            payload["box"] = np.asarray(self.system.box, dtype=np.float64)
            payload["image_flags"] = self.image_flags

        fd, tmp_name = tempfile.mkstemp(
            dir=str(target.parent),
            prefix=f".{target.stem}.",
            suffix=".tmp",
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, **payload)
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return target

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore positions, velocities, and simulation clock from a `.npz` checkpoint."""
        self._check_open()
        src = Path(path)
        with np.load(src, allow_pickle=False) as data:
            required = ("positions", "velocities", "step_count", "time_ps")
            missing = [k for k in required if k not in data]
            if missing:
                raise ValueError(f"Checkpoint {src} is missing required keys: {missing}.")

            if "box" in data:
                raw_box = np.asarray(data["box"], dtype=np.float64)
                if raw_box.shape != (3,):
                    raise ValueError(f"Checkpoint box must have shape (3,), got {raw_box.shape}.")
                ckpt_box = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]))
                if self.system.box is None:
                    raise ValueError(
                        "Checkpoint contains a periodic box, but this simulation is non-periodic."
                    )
                if not np.allclose(ckpt_box, self.system.box, rtol=1e-6, atol=1e-6):
                    raise ValueError(
                        f"Checkpoint box {ckpt_box} does not match simulation box {self.system.box}."
                    )
            elif self.system.box is not None:
                raise ValueError(
                    "Checkpoint has no periodic box, but this simulation is periodic."
                )

            pos = np.asarray(data["positions"], dtype=np.float64)
            vel = np.asarray(data["velocities"], dtype=np.float64)
            step_val = _validate_nonneg_int(int(data["step_count"].item()), "step_count")
            time_val = _validate_nonneg_float(float(data["time_ps"].item()), "time_ps")
            com_removed = bool(data["com_removed"].item()) if "com_removed" in data else False
            if "rng_counter" in data:
                rng_counter = _validate_nonneg_int(int(data["rng_counter"].item()), "rng_counter")
            else:
                rng_counter = step_val
            image_flags: np.ndarray | None = None
            if "image_flags" in data:
                raw_img = np.asarray(data["image_flags"])
                if raw_img.dtype == np.bool_ or not np.issubdtype(raw_img.dtype, np.integer):
                    raise ValueError(
                        f"Checkpoint image_flags must have integer dtype, got {raw_img.dtype}."
                    )
                if raw_img.shape != (self._n_atoms, 3):
                    raise ValueError(
                        f"Checkpoint image_flags must have shape ({self._n_atoms}, 3), "
                        f"got {raw_img.shape}."
                    )
                image_flags = np.ascontiguousarray(raw_img, dtype=np.int64)

        self.set_positions(pos)
        self.set_velocities(vel)
        if self._image_flags_wp is not None and image_flags is not None:
            wp.copy(
                self._image_flags_wp,
                wp.array(image_flags.reshape(-1), dtype=wp.int64, device=self.device),
            )
        self.step_count = step_val
        self.time_ps = time_val
        self._clock_base_time_ps = time_val
        self._clock_stage_steps = 0
        self._com_removed = bool(com_removed and self._n_atoms > 1)
        wp.copy(
            self._step_ctr,
            wp.array(np.array([rng_counter % (2**31 - 1)], dtype=np.int32), device=self.device),
        )

    def __enter__(self) -> Self:
        self._check_open()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __repr__(self) -> str:
        sys_s = f"{type(self.system).__name__}(n_atoms={self._n_atoms})"
        closed_s = ", closed=True" if self._closed else ""
        return (
            f"Simulation({sys_s}, {self.integrator!r}, precision={self.precision!r}, "
            f"device={self.device!r}, step={self.step_count}{closed_s})"
        )

    # ------------------------------------------------------------------
    # State properties & setters
    # ------------------------------------------------------------------

    @property
    def _pos_wp(self) -> wp.array:
        if self._kind == "lj":
            assert self._lj_bufs is not None
            return self._lj_bufs.pos
        if self._kind == "water":
            assert self._water_stepper is not None
            return self._water_stepper.pos_wp
        assert self._mol_pos_wp is not None
        return self._mol_pos_wp

    @property
    def _vel_wp(self) -> wp.array:
        if self._kind == "lj":
            assert self._lj_bufs is not None
            return self._lj_bufs.vel
        if self._kind == "water":
            assert self._water_stepper is not None
            return self._water_stepper.vel_wp
        assert self._mol_vel_wp is not None
        return self._mol_vel_wp

    @property
    def _forces_wp(self) -> wp.array:
        if self._kind == "lj":
            assert self._lj_bufs is not None
            return self._lj_bufs.forces
        if self._kind == "water":
            assert self._water_stepper is not None
            return self._water_stepper.forces_wp
        assert self._amber_bufs is not None
        return self._amber_bufs.forces

    @property
    def positions_wp(self) -> wp.array:
        """Zero-copy Warp buffer `(N,)` of `vec3f`/`vec3d` atomic positions (nm)."""
        self._check_open()
        return self._pos_wp

    @property
    def velocities_wp(self) -> wp.array:
        """Zero-copy Warp buffer `(N,)` of `vec3f`/`vec3d` atomic velocities (nm/ps)."""
        self._check_open()
        return self._vel_wp

    @property
    def forces_wp(self) -> wp.array:
        """Zero-copy Warp buffer `(N,)` of `vec3f`/`vec3d` atomic forces (kJ/(mol*nm))."""
        self._check_open()
        return self._forces_wp

    def positions_dlpack(self) -> Any:
        """Export atomic positions as a zero-copy DLPack capsule of shape `(N, 3)`."""
        self._check_open()
        if self._is_cuda:
            wp.synchronize_device(self.device)
        return wp.to_dlpack(self._pos_wp)

    def velocities_dlpack(self) -> Any:
        """Export atomic velocities as a zero-copy DLPack capsule of shape `(N, 3)`."""
        self._check_open()
        if self._is_cuda:
            wp.synchronize_device(self.device)
        return wp.to_dlpack(self._vel_wp)

    def forces_dlpack(self) -> Any:
        """Export atomic forces as a zero-copy DLPack capsule of shape `(N, 3)`."""
        self._check_open()
        if self._is_cuda:
            wp.synchronize_device(self.device)
        return wp.to_dlpack(self._forces_wp)

    def add_custom_force(self, fn: CustomForceFn) -> None:
        """Register a custom potential/force callable `(positions_nm, box) -> (energy, forces)`."""
        self._check_open()
        if not callable(fn):
            raise TypeError(f"Custom force must be callable, got {type(fn).__name__}.")
        self._custom_forces.append(fn)
        self._lj_graph_s1 = None
        self._lj_graph_fs = None
        self._mol_graph_step = None
        self._refresh_forces()

    @property
    def positions(self) -> np.ndarray:
        """Current atomic positions in nm as an `(N, 3)` NumPy copy."""
        self._check_open()
        return self._pos_wp.numpy().copy()

    @property
    def velocities(self) -> np.ndarray:
        """Current atomic velocities in nm/ps as an `(N, 3)` NumPy copy."""
        self._check_open()
        return self._vel_wp.numpy().copy()

    @property
    def forces(self) -> np.ndarray:
        """Current atomic forces in kJ/(mol*nm) as an `(N, 3)` NumPy copy."""
        self._check_open()
        return self._forces_wp.numpy().copy()

    @property
    def image_flags(self) -> np.ndarray:
        """Periodic box image counts `(N, 3)` (`int64`) tracking box boundary crossings."""
        self._check_open()
        if self.system.box is None or self._image_flags_wp is None:
            raise ValueError("image_flags is only defined for periodic systems (box is not None).")
        return self._image_flags_wp.numpy().reshape(self._n_atoms, 3).copy()

    @property
    def unwrapped_positions(self) -> np.ndarray:
        """Continuous unwrapped atomic positions `(N, 3)` in nm (`positions + image_flags * box`)."""
        self._check_open()
        pos = self.positions
        if self.system.box is None or self._image_flags_wp is None:
            return pos
        box_arr = np.asarray(self.system.box, dtype=np.float64)
        img = self._image_flags_wp.numpy().reshape(self._n_atoms, 3)
        return pos.astype(np.float64, copy=False) + img.astype(np.float64) * box_arr

    def set_positions(self, positions: ArrayLike) -> None:
        """Upload new `(N, 3)` positions (nm) to GPU and refresh forces/neighbor lists."""
        self._check_open()
        pos_f64: np.ndarray | None = None
        if self._kind == "water":
            assert isinstance(self.system, WaterSystem)
            pos_f64 = validate_positions_array(positions, np.dtype(np.float64))
            if pos_f64.shape[0] != self._n_atoms:
                raise ValueError(
                    f"positions has {pos_f64.shape[0]} atoms, expected {self._n_atoms}."
                )
            pos_f64 = unwrap_water_molecules(pos_f64, self.system.box)
            pos_np = np.ascontiguousarray(pos_f64, dtype=self.dtype)
        elif self._kind == "lj":
            assert isinstance(self.system, LJSystem)
            pos_f64 = validate_positions_array(positions, np.dtype(np.float64))
            if pos_f64.shape[0] != self._n_atoms:
                raise ValueError(
                    f"positions has {pos_f64.shape[0]} atoms, expected {self._n_atoms}."
                )
            pos_np = np.ascontiguousarray(pos_f64, dtype=self.dtype)
            if self._n_atoms >= 2:
                _check_no_exact_overlaps(pos_f64, self.system.box)
                if self.dtype == np.dtype(np.float32):
                    # Also detect overlaps that appear after float32 quantization of pos and box.
                    box_f32 = (
                        float(np.float32(self.system.box[0])),
                        float(np.float32(self.system.box[1])),
                        float(np.float32(self.system.box[2])),
                    )
                    _check_no_exact_overlaps(pos_np.astype(np.float64), box_f32)
        else:
            pos_np = validate_positions_array(positions, self.dtype)
            if pos_np.shape[0] != self._n_atoms:
                raise ValueError(
                    f"positions has {pos_np.shape[0]} atoms, expected {self._n_atoms}."
                )
        wp.copy(self._pos_wp, wp.array(pos_np, dtype=self._vec_t, device=self.device))
        if self._image_flags_wp is not None:
            self._image_flags_wp.zero_()

        if self._kind == "lj":
            prev_resize = self._lj_nl.resize_count if self._lj_nl is not None else 0
            if self._lj_nl is not None:
                self._lj_nl.buffers.invalidate()
            self._eval_lj_forces(compute_energy=False)
            if self._lj_nl is not None and self._lj_nl.resize_count != prev_resize:
                self._lj_graph_s1 = None
                self._lj_graph_fs = None
        elif self._kind == "water":
            assert self._water_stepper is not None
            st = self._water_stepper
            # Only clear the sticky oh_overflow latch when all PBC O-H distances are within r_oh_pad;
            # eval_forces() below will still trip it if any raw intramolecular O-H vector exceeds r_oh_pad.
            assert pos_f64 is not None
            box_arr = np.asarray(st.box, dtype=np.float64)
            d1 = pos_f64[1::3] - pos_f64[0::3]
            d2 = pos_f64[2::3] - pos_f64[0::3]
            d1 -= box_arr * np.rint(d1 / box_arr)
            d2 -= box_arr * np.rint(d2 / box_arr)
            max_oh_mic = max(
                float(np.max(np.linalg.norm(d1, axis=1))),
                float(np.max(np.linalg.norm(d2, axis=1))),
            )
            if max_oh_mic <= st.r_oh_pad:
                st.oh_overflow_wp.zero_()
            else:
                wp.copy(
                    st.oh_overflow_wp,
                    wp.array(np.array([1], dtype=np.int32), device=self.device),
                )

            try:
                if st._fast_f32_cuda:
                    assert st._real_stream is not None
                    default_stream = wp.get_stream(self.device)
                    st._real_stream.wait_stream(default_stream)
                    with wp.ScopedStream(st._real_stream, sync_enter=False, sync_exit=False):
                        st._extract_mol_geom()
                    prev_resize = st._fast_resize_count
                    st._build_nl_fast()
                    if (
                        st._fast_resize_count != prev_resize
                        and st.use_cuda_graph
                        and not self._custom_forces
                    ):
                        st._capture_graphs()
                    default_stream.wait_stream(st._real_stream)
                else:
                    st._extract_o_positions()
                    prev_resize = st.nl.resize_count
                    st.nl = st._build_nl()
                    if (
                        st.nl.resize_count != prev_resize
                        and st.use_cuda_graph
                        and not self._custom_forces
                    ):
                        st._graph_force_step2 = st._capture_force_step2_graph()
            except ValueError as exc:
                translated = _translate_nl_margin_error(exc)
                if translated is exc:
                    raise
                raise translated from None
            st.eval_forces()
        else:
            self._eval_molecular_forces(compute_energy=False)
        if self._custom_forces:
            self._apply_custom_forces_wp(
                pos_f64 if pos_f64 is not None else np.asarray(pos_np, dtype=np.float64)
            )

    def set_velocities(self, velocities: ArrayLike) -> None:
        """Upload new `(N, 3)` velocities (nm/ps) to GPU."""
        self._check_open()
        vel_np = _validate_vec3_array(velocities, self.dtype, "velocities")
        if vel_np.shape[0] != self._n_atoms:
            raise ValueError(
                f"velocities must have shape ({self._n_atoms}, 3), got {vel_np.shape}."
            )
        wp.copy(self._vel_wp, wp.array(vel_np, dtype=self._vec_t, device=self.device))
        self._com_removed = False

    def _temperature_dof(self) -> int:
        if self._com_removed and self._n_atoms > 1:
            return 3 * self._n_atoms - 3
        return 3 * self._n_atoms

    @property
    def kinetic_energy(self) -> float:
        """Instantaneous kinetic energy in kJ/mol without recomputing potential energy."""
        self._check_open()
        vel_f64 = self._vel_wp.numpy().astype(np.float64, copy=False)
        return 0.5 * float(np.sum(self._masses_f64[:, None] * (vel_f64 * vel_f64)))

    @property
    def temperature_k(self) -> float:
        """Instantaneous kinetic temperature in K without recomputing potential energy."""
        ke = self.kinetic_energy
        dof = self._temperature_dof()
        return (2.0 * ke) / (dof * KB_KJ_MOL_K) if dof > 0 else 0.0

    def set_velocities_to_temperature(
        self,
        temp_k: float,
        *,
        seed: int = 0,
        remove_com: bool = True,
    ) -> None:
        """Assign Maxwell-Boltzmann velocities rescaled to exact temperature `temp_k` (K)."""
        self._check_open()
        t_val = _validate_nonneg_float(temp_k, "temp_k")
        if isinstance(seed, (bool, np.bool_)):
            raise TypeError("seed must be an integer, not bool.")
        seed_i = int(operator.index(seed))
        if not isinstance(remove_com, (bool, np.bool_)):
            raise TypeError("remove_com must be a boolean.")

        com_removed = bool(remove_com and self._n_atoms > 1)
        if t_val == 0.0:
            vel = np.zeros((self._n_atoms, 3), dtype=np.float64)
            self.set_velocities(vel)
            self._com_removed = com_removed
            return

        rng = np.random.default_rng(seed_i)
        sigma_v = np.sqrt(KB_KJ_MOL_K * t_val / self._masses_f64)[:, None]
        vel = rng.normal(0.0, 1.0, size=(self._n_atoms, 3)) * sigma_v
        if com_removed:
            total_mass = float(np.sum(self._masses_f64))
            v_com = np.sum(self._masses_f64[:, None] * vel, axis=0, keepdims=True) / total_mass
            vel = vel - v_com

        ke = 0.5 * float(np.sum(self._masses_f64[:, None] * (vel * vel)))
        dof = (3 * self._n_atoms - 3) if com_removed else (3 * self._n_atoms)
        target_ke = 0.5 * dof * KB_KJ_MOL_K * t_val
        if ke > 0.0:
            vel *= math.sqrt(target_ke / ke)

        self.set_velocities(vel)
        self._com_removed = com_removed

    # ------------------------------------------------------------------
    # Force & energy evaluation
    # ------------------------------------------------------------------

    def _eval_lj_forces(self, *, compute_energy: bool) -> None:
        assert isinstance(self.system, LJSystem) and self._lj_bufs is not None
        sys = self.system
        try:
            res = lj_energy_forces_wp(
                self._lj_bufs.pos,
                self._lj_bufs.forces,
                energy_wp=self._lj_bufs.energy,
                box=sys.box,
                epsilon=sys.epsilon,
                sigma=sys.sigma,
                rc=sys.rc,
                shifted=sys.shifted,
                method=self._lj_method,
                compute_energy=compute_energy,
                cell_buffers=self._lj_bufs.cell_buffers,
                grid=self._lj_grid,
                r_skin=self._lj_r_skin,
                delta_round=self._lj_delta_round,
                neighbor_list=self._lj_nl,
                neighbor_buffers=self._lj_bufs.neighbor_buffers,
                dtype=self.dtype,
                device=self.device,
            )
        except ValueError as exc:
            translated = _translate_nl_margin_error(exc)
            if translated is exc:
                raise
            raise translated from None
        if self._lj_method == "verlet":
            assert isinstance(res, VerletNeighborList)
            self._lj_nl = res

    def _eval_custom_forces(
        self,
        pos_f64: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        if pos_f64 is None:
            pos_arg = np.ascontiguousarray(self._pos_wp.numpy(), dtype=np.float64)
        else:
            pos_arg = np.array(pos_f64, dtype=np.float64, copy=True)

        total_e = 0.0
        total_f = np.zeros((self._n_atoms, 3), dtype=np.float64)
        for idx, fn in enumerate(self._custom_forces):
            res = fn(pos_arg, self.system.box)
            if not isinstance(res, tuple) or len(res) != 2:
                raise ValueError(
                    f"custom_forces[{idx}] must return a (energy, forces) 2-tuple."
                )
            e_extra, f_extra = res
            if isinstance(e_extra, (bool, np.bool_)):
                raise TypeError(f"custom_forces[{idx}] energy must be a real number, not bool.")
            e_val = float(e_extra)
            if not math.isfinite(e_val):
                raise ValueError(f"custom_forces[{idx}] returned non-finite energy {e_extra!r}.")
            f_arr = _validate_vec3_array(
                f_extra, np.dtype(np.float64), f"custom_forces[{idx}] forces"
            )
            if f_arr.shape[0] != self._n_atoms:
                raise ValueError(
                    f"custom_forces[{idx}] returned forces of shape {f_arr.shape}, "
                    f"expected ({self._n_atoms}, 3)."
                )
            total_e += e_val
            total_f += f_arr
        return total_e, total_f

    def _apply_custom_forces_wp(
        self,
        pos_f64: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        total_e, total_f = self._eval_custom_forces(pos_f64)
        if self._custom_forces_scratch_wp is None:
            self._custom_forces_scratch_wp = wp.empty(
                self._n_atoms, dtype=self._vec_t, device=self.device
            )
        f_cast = np.ascontiguousarray(total_f, dtype=self.dtype)
        wp.copy(
            self._custom_forces_scratch_wp,
            wp.array(f_cast, dtype=self._vec_t, device=self.device),
        )
        wp.launch(
            self._kernels.add_vec3_inplace,
            dim=self._n_atoms,
            inputs=[self._forces_wp, self._custom_forces_scratch_wp, self._n_atoms],
            device=self.device,
        )
        return total_e, total_f

    def _refresh_forces(self) -> None:
        if self._kind == "lj":
            self._eval_lj_forces(compute_energy=False)
        elif self._kind == "water":
            assert self._water_stepper is not None
            self._water_stepper.eval_forces()
        else:
            self._eval_molecular_forces(compute_energy=False)
        if self._custom_forces:
            self._apply_custom_forces_wp()

    def _eval_molecular_forces(
        self,
        *,
        compute_energy: bool,
        compute_terms: bool = False,
    ) -> None:
        assert isinstance(self.system, MolecularSystem)
        assert self._mol_pos_wp is not None and self._amber_bufs is not None
        sys = self.system
        amber_energy_forces_wp(
            self._mol_pos_wp,
            self._amber_bufs,
            box=sys.box,
            rc=sys.rc,
            compute_energy=compute_energy,
            compute_terms=compute_terms,
            dtype=self.dtype,
            device=self.device,
        )
        if self._ewald_bufs is not None:
            ewald_energy_forces_wp(
                self._mol_pos_wp,
                self._ewald_bufs,
                compute_energy=compute_energy,
                compute_terms=False,
                dtype=self.dtype,
                device=self.device,
            )
            wp.launch(
                self._kernels.add_vec3_inplace,
                dim=self._n_atoms,
                inputs=[self._amber_bufs.forces, self._ewald_bufs.forces, self._n_atoms],
                device=self.device,
            )
        elif self._spme_bufs is not None:
            spme_energy_forces_wp(
                self._mol_pos_wp,
                self._spme_bufs,
                compute_energy=compute_energy,
                compute_terms=False,
                dtype=self.dtype,
                device=self.device,
            )
            wp.launch(
                self._kernels.add_vec3_inplace,
                dim=self._n_atoms,
                inputs=[self._amber_bufs.forces, self._spme_bufs.forces, self._n_atoms],
                device=self.device,
            )

    def _eval_water_energy_components(
        self,
        pos_f64: np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        assert isinstance(self.system, WaterSystem) and self._water_stepper is not None
        assert self._water_charges_f64 is not None and self._water_exclusions is not None
        st = self._water_stepper
        if st._fast_f32_cuda and st._real_stream is not None:
            wp.get_stream(self.device).wait_stream(st._real_stream)

        if self._water_energy_spme_bufs is None:
            self._water_energy_spme_bufs = SPMEBuffers.from_system(
                self._water_charges_f64,
                st.box,
                st.alpha,
                st.rc,
                st.grid,
                order=st.order,
                exclusions=self._water_exclusions,
                exc_pbc=False,
                dtype=self.dtype,
                device=self.device,
            )

        if self._water_energy_lj_bufs is None:
            lj_method, lj_grid = resolve_lj_method(st.n_mol, st.box, st.rc, method="auto")
            self._water_energy_lj_method = lj_method
            self._water_energy_lj_grid = lj_grid
            num_cells = lj_grid.num_cells if lj_grid is not None else None
            self._water_energy_lj_bufs = LJBuffers.allocate(
                st.n_mol,
                dtype=self.dtype,
                device=self.device,
                num_cells=num_cells,
            )

        spme_energy_forces_wp(
            st.pos_wp,
            self._water_energy_spme_bufs,
            compute_energy=True,
            compute_terms=False,
            dtype=self.dtype,
            device=self.device,
        )
        st._extract_o_positions()
        lj_energy_forces_wp(
            st.pos_o_wp,
            self._water_energy_lj_bufs.forces,
            energy_wp=self._water_energy_lj_bufs.energy,
            box=st.box,
            epsilon=SPCE_EPS_O_KJ_MOL,
            sigma=SPCE_SIGMA_O_NM,
            rc=st.rc,
            shifted=False,
            method=self._water_energy_lj_method,
            compute_energy=True,
            cell_buffers=self._water_energy_lj_bufs.cell_list_buffers,
            grid=self._water_energy_lj_grid,
            dtype=self.dtype,
            device=self.device,
        )
        e_spme = float(self._water_energy_spme_bufs.energy.numpy()[0])
        e_lj = float(self._water_energy_lj_bufs.energy.numpy()[0])
        if pos_f64 is None:
            pos_f64 = np.ascontiguousarray(st.pos_wp.numpy(), dtype=np.float64)
        e_bonded = _water_bonded_energy_f64(pos_f64, box=st.box)
        return e_spme, e_lj, e_bonded

    def _eval_water_potential_energy(self, pos_f64: np.ndarray | None = None) -> float:
        e_spme, e_lj, e_bonded = self._eval_water_energy_components(pos_f64)
        return e_spme + e_lj + e_bonded

    def energy_and_forces(self) -> tuple[float, np.ndarray]:
        """Evaluate current potential energy (kJ/mol) and forces (kJ/(mol*nm))."""
        self._check_open()
        if self._kind == "lj":
            assert self._lj_bufs is not None
            self._eval_lj_forces(compute_energy=True)
            energy = float(self._lj_bufs.energy.numpy()[0]) + self._lj_lrc
            if self._custom_forces:
                e_custom, _ = self._apply_custom_forces_wp()
                energy += e_custom
            return energy, self._lj_bufs.forces.numpy().copy()

        if self._kind == "water":
            assert self._water_stepper is not None
            self._water_stepper.eval_forces()
            if int(self._water_stepper.oh_overflow_wp.numpy()[0]) > 0:
                warnings.warn(
                    f"WaterSystem O-H bond length exceeded r_oh_pad "
                    f"({self._water_stepper.r_oh_pad:g} nm); real-space forces from the "
                    "molecule neighbor list may omit pairs relative to exact SPME potential energy.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            energy = self._eval_water_potential_energy()
            if self._custom_forces:
                e_custom, _ = self._apply_custom_forces_wp()
                energy += e_custom
            return energy, self._water_stepper.forces_wp.numpy().copy()

        assert self._amber_bufs is not None
        self._eval_molecular_forces(compute_energy=True)
        energy = float(self._amber_bufs.energy.numpy()[0])
        if self._ewald_bufs is not None:
            energy += float(self._ewald_bufs.energy.numpy()[0])
        elif self._spme_bufs is not None:
            energy += float(self._spme_bufs.energy.numpy()[0])
        if self._custom_forces:
            e_custom, _ = self._apply_custom_forces_wp()
            energy += e_custom
        return energy, self._amber_bufs.forces.numpy().copy()

    def energy_terms(self) -> dict[str, float]:
        """Return per-component potential energy breakdown (kJ/mol) summing to `total`."""
        self._check_open()
        if self._kind == "lj":
            assert self._lj_bufs is not None
            self._eval_lj_forces(compute_energy=True)
            e_lj = float(self._lj_bufs.energy.numpy()[0])
            terms: dict[str, float] = {"lj": e_lj, "lrc": self._lj_lrc}
            total = e_lj + self._lj_lrc
            if self._custom_forces:
                e_custom, _ = self._apply_custom_forces_wp()
                terms["custom"] = e_custom
                total += e_custom
            terms["total"] = total
            return terms

        if self._kind == "water":
            e_spme, e_lj, e_bonded = self._eval_water_energy_components()
            terms = {"spme": e_spme, "lj": e_lj, "bonded": e_bonded}
            total = e_spme + e_lj + e_bonded
            if self._custom_forces:
                e_custom, _ = self._eval_custom_forces()
                terms["custom"] = e_custom
                total += e_custom
            terms["total"] = total
            return terms

        assert self._amber_bufs is not None
        self._eval_molecular_forces(compute_energy=True, compute_terms=True)
        term_arr = self._amber_bufs.term_energies.numpy().reshape(7, 1)
        terms = {name: float(term_arr[idx, 0]) for idx, name in enumerate(AMBER_TERM_NAMES)}
        total = float(self._amber_bufs.energy.numpy()[0])
        if self._ewald_bufs is not None:
            e_ewald = float(self._ewald_bufs.energy.numpy()[0])
            terms["ewald"] = e_ewald
            total += e_ewald
        elif self._spme_bufs is not None:
            e_spme = float(self._spme_bufs.energy.numpy()[0])
            terms["spme"] = e_spme
            total += e_spme
        if self._custom_forces:
            e_custom, _ = self._apply_custom_forces_wp()
            terms["custom"] = e_custom
            total += e_custom
        terms["total"] = total
        return terms

    def forces_autodiff(self) -> np.ndarray:
        """Compute reverse-mode Warp autodiff forces (`-grad U`) at current positions."""
        self._check_open()
        pos = self.positions

        if self._kind == "lj":
            assert isinstance(self.system, LJSystem)
            sys = self.system
            try:
                return lj_forces_autodiff(
                    pos,
                    box=sys.box,
                    epsilon=sys.epsilon,
                    sigma=sys.sigma,
                    rc=sys.rc,
                    shifted=sys.shifted,
                    method=self._lj_method,
                    r_skin=self._lj_r_skin,
                    dtype=self.dtype,
                    device=self.device,
                ).forces.copy()
            except ValueError as exc:
                translated = _translate_nl_margin_error(exc)
                if translated is exc:
                    raise
                raise translated from None

        if self._kind == "water":
            assert isinstance(self.system, WaterSystem) and self._water_stepper is not None
            assert self._water_charges_f64 is not None and self._water_exclusions is not None
            st = self._water_stepper
            n_mol = self.system.n_molecules
            f_spme = spme_forces_autodiff(
                pos,
                self._water_charges_f64,
                st.box,
                st.alpha,
                st.rc,
                st.grid,
                order=st.order,
                exclusions=self._water_exclusions,
                exc_pbc=False,
                dtype=self.dtype,
                device=self.device,
            ).forces
            f_lj_o = lj_forces_autodiff(
                pos[0::3],
                box=st.box,
                epsilon=SPCE_EPS_O_KJ_MOL,
                sigma=SPCE_SIGMA_O_NM,
                rc=st.rc,
                shifted=False,
                method="auto",
                dtype=self.dtype,
                device=self.device,
            ).forces
            bonds = [
                b
                for m in range(n_mol)
                for b in (
                    (3 * m, 3 * m + 1, SPCE_R0_NM, SPCE_K_BOND),
                    (3 * m, 3 * m + 2, SPCE_R0_NM, SPCE_K_BOND),
                )
            ]
            angles = [
                (3 * m + 1, 3 * m, 3 * m + 2, SPCE_THETA0_RAD, SPCE_K_ANGLE)
                for m in range(n_mol)
            ]
            bonded_sys = AmberSystem(
                charges=np.zeros(self._n_atoms, dtype=np.float64),
                sigmas=np.zeros(self._n_atoms, dtype=np.float64),
                epsilons=np.zeros(self._n_atoms, dtype=np.float64),
                bonds=bonds,
                angles=angles,
            )
            f_bonded = amber_forces_autodiff(
                pos, bonded_sys, box=st.box, dtype=self.dtype, device=self.device
            ).forces
            f_total = (f_spme + f_bonded).astype(self.dtype, copy=True)
            f_total[0::3] += f_lj_o
            return f_total

        assert isinstance(self.system, MolecularSystem)
        sys = self.system
        if sys.electrostatics == "cutoff":
            return amber_forces_autodiff(
                pos,
                sys.amber,
                box=sys.box,
                rc=sys.rc,
                dtype=self.dtype,
                device=self.device,
            ).forces.copy()

        assert self._amber_no_q is not None and sys.box is not None and sys.rc is not None
        f_amber = amber_forces_autodiff(
            pos,
            self._amber_no_q,
            box=sys.box,
            rc=sys.rc,
            dtype=self.dtype,
            device=self.device,
        ).forces
        if sys.electrostatics == "ewald":
            assert self._ewald_alpha is not None and self._ewald_kmax is not None
            _, f_ew = ewald_forces_autodiff(
                pos,
                sys.amber.charges,
                sys.box,
                self._ewald_alpha,
                sys.rc,
                self._ewald_kmax,
                exclusions=sys.amber.exclusions,
                pairs14=sys.amber.pairs14,
                coulomb14_scale=sys.amber.coulomb14_scale,
                coulomb_const=sys.amber.coulomb_const,
                dtype=self.dtype,
                device=self.device,
            )
            return (f_amber + f_ew).astype(self.dtype, copy=True)

        assert self._spme_alpha is not None and self._spme_grid is not None
        f_sp = spme_forces_autodiff(
            pos,
            sys.amber.charges,
            sys.box,
            self._spme_alpha,
            sys.rc,
            self._spme_grid,
            exclusions=sys.amber.exclusions,
            pairs14=sys.amber.pairs14,
            coulomb14_scale=sys.amber.coulomb14_scale,
            coulomb_const=sys.amber.coulomb_const,
            dtype=self.dtype,
            device=self.device,
        ).forces
        return (f_amber + f_sp).astype(self.dtype, copy=True)

    def virial_kj_mol(self) -> float:
        """Compute instantaneous pairwise scalar virial `W = sum_{i<j} r_ij . F_ij` (kJ/mol)."""
        self._check_open()
        if self.system.box is None:
            raise NotImplementedError(
                "virial_kj_mol() requires a periodic system (box is not None)."
            )
        if self._kind != "lj":
            raise NotImplementedError(
                f"virial_kj_mol() is currently implemented only for LJSystem, "
                f"not {type(self.system).__name__}."
            )
        if self._custom_forces:
            raise NotImplementedError(
                "virial_kj_mol() does not include custom_forces virial contributions."
            )
        assert isinstance(self.system, LJSystem)
        assert self._lj_bufs is not None
        assert self._lj_virial_wp is not None and self._lj_virial_kernels is not None
        sys = self.system
        if self._n_atoms < 2 or sys.epsilon == 0.0 or sys.sigma == 0.0:
            return 0.0

        st = self._scalar_t
        lx, ly, lz = sys.box
        lx_eff = float(self.dtype.type(lx))
        ly_eff = float(self.dtype.type(ly))
        lz_eff = float(self.dtype.type(lz))
        inv_lx, inv_ly, inv_lz = 1.0 / lx_eff, 1.0 / ly_eff, 1.0 / lz_eff
        sig2 = sys.sigma * sys.sigma
        rc2 = sys.rc * sys.rc

        self._lj_virial_wp.zero_()
        if self._lj_method == "verlet":
            assert self._lj_r_skin is not None
            try:
                self._lj_nl = ensure_verlet_neighbor_list_wp(
                    self._lj_bufs.pos,
                    sys.box,
                    sys.rc,
                    self._lj_r_skin,
                    delta_round=self._lj_delta_round,
                    neighbor_list=self._lj_nl,
                    buffers=self._lj_bufs.neighbor_buffers,
                    dtype=self.dtype,
                    device=self.device,
                )
            except ValueError as exc:
                translated = _translate_nl_margin_error(exc)
                if translated is exc:
                    raise
                raise translated from None
            wp.launch(
                self._lj_virial_kernels.verlet_virial,
                dim=self._n_atoms,
                inputs=[
                    self._lj_bufs.pos,
                    self._lj_nl.counts,
                    self._lj_nl.neighbors,
                    self._lj_virial_wp,
                    st(sys.epsilon),
                    st(sig2),
                    st(rc2),
                    st(lx),
                    st(ly),
                    st(lz),
                    st(inv_lx),
                    st(inv_ly),
                    st(inv_lz),
                    self._n_atoms,
                ],
                device=self.device,
            )
        elif self._lj_method == "cell_list":
            cell_list = build_cell_list_wp(
                self._lj_bufs.pos,
                sys.box,
                sys.rc,
                buffers=self._lj_bufs.cell_buffers,
                grid=self._lj_grid,
                requires_grad=False,
                dtype=self.dtype,
                device=self.device,
            )
            wp.launch(
                self._lj_virial_kernels.cell_virial,
                dim=self._n_atoms,
                inputs=[
                    cell_list.sorted_pos,
                    cell_list.sorted_keys,
                    cell_list.cell_starts,
                    cell_list.cell_ends,
                    self._lj_virial_wp,
                    st(sys.epsilon),
                    st(sig2),
                    st(rc2),
                    st(lx),
                    st(ly),
                    st(lz),
                    st(inv_lx),
                    st(inv_ly),
                    st(inv_lz),
                    cell_list.grid.nx,
                    cell_list.grid.ny,
                    cell_list.grid.nz,
                    self._n_atoms,
                ],
                device=self.device,
            )
        else:
            wp.launch(
                self._lj_virial_kernels.naive_virial,
                dim=self._n_atoms,
                inputs=[
                    self._lj_bufs.pos,
                    self._lj_virial_wp,
                    st(sys.epsilon),
                    st(sig2),
                    st(rc2),
                    st(lx),
                    st(ly),
                    st(lz),
                    st(inv_lx),
                    st(inv_ly),
                    st(inv_lz),
                    self._n_atoms,
                ],
                device=self.device,
            )
        return float(self._lj_virial_wp.numpy()[0])

    def pressure_bar(self) -> float:
        """Compute instantaneous isotropic virial pressure `P = (2K + W)/(3V) + P_LRC` in bar."""
        self._check_open()
        if self.system.box is None:
            raise NotImplementedError(
                "pressure_bar() requires a periodic system (box is not None)."
            )
        if self._kind != "lj":
            raise NotImplementedError(
                f"pressure_bar() is currently implemented only for LJSystem, "
                f"not {type(self.system).__name__}."
            )
        if self._custom_forces:
            raise NotImplementedError(
                "pressure_bar() does not include custom_forces virial contributions."
            )
        assert isinstance(self.system, LJSystem)
        sys = self.system
        w = self.virial_kj_mol()
        vel_f64 = self.velocities.astype(np.float64, copy=False)
        ke = 0.5 * float(np.sum(self._masses_f64[:, None] * (vel_f64 * vel_f64)))
        vol = sys.box[0] * sys.box[1] * sys.box[2]
        p_lrc = _lj_pressure_lrc_kj_mol_nm3(
            sys.n_atoms,
            sys.box,
            sys.epsilon,
            sys.sigma,
            sys.rc,
            shifted=sys.shifted,
        )
        p_kj_mol_nm3 = (2.0 * ke + w) / (3.0 * vol) + p_lrc
        return p_kj_mol_nm3 * KJ_MOL_NM3_TO_BAR

    # ------------------------------------------------------------------
    # Energy minimization
    # ------------------------------------------------------------------

    def minimize(
        self,
        max_iter: int = 200,
        *,
        tol: float = 10.0,
        step_size: float = 1e-4,
        max_step: float | None = None,
    ) -> dict[str, Any]:
        """Adaptive steepest-descent energy minimizer with capped per-atom displacements."""
        self._check_open()
        max_it = _validate_nonneg_int(max_iter, "max_iter")
        tol_f = _validate_pos_float(tol, "tol")
        alpha = _validate_pos_float(step_size, "step_size")
        if max_step is None:
            # Cap water displacements well below r_oh_pad - r0 (0.02 nm) so steepest descent
            # never stretches an O-H bond past the molecule neighbor-list pad.
            max_step_f = 0.004 if self._kind == "water" else 0.02
        else:
            max_step_f = _validate_pos_float(max_step, "max_step")

        pos = self.positions.astype(np.float64, copy=True)
        e_cur, f_raw = self.energy_and_forces()
        f_cur = f_raw.astype(np.float64, copy=False)
        initial_energy = float(e_cur)
        f_norms = np.linalg.norm(f_cur, axis=1)
        max_force = float(np.max(f_norms)) if f_norms.size > 0 else 0.0
        converged = bool(max_force <= tol_f)

        iterations = 0
        for it in range(1, max_it + 1):
            if converged:
                break
            iterations = it
            disp = alpha * f_cur
            disp_norms = np.linalg.norm(disp, axis=1)
            max_disp = float(np.max(disp_norms)) if disp_norms.size > 0 else 0.0
            if max_disp > max_step_f:
                disp *= max_step_f / max_disp

            accepted = False
            trial_scale = 1.0
            for _ in range(25):
                trial_pos = pos + trial_scale * disp
                self.set_positions(trial_pos)
                e_trial, f_trial_raw = self.energy_and_forces()
                f_trial = f_trial_raw.astype(np.float64, copy=False)
                f_trial_max = (
                    float(np.max(np.linalg.norm(f_trial, axis=1)))
                    if f_trial.shape[0] > 0
                    else 0.0
                )
                if math.isfinite(e_trial) and (
                    e_trial < e_cur or (e_trial == e_cur and f_trial_max < max_force)
                ):
                    pos = self.positions.astype(np.float64, copy=True)
                    e_cur = float(e_trial)
                    f_cur = f_trial
                    max_force = f_trial_max
                    accepted = True
                    break
                trial_scale *= 0.5

            if accepted:
                alpha = min(max(alpha * 1.2 * trial_scale, 1e-12), 1.0)
                if max_force <= tol_f:
                    converged = True
                    break
            else:
                self.set_positions(pos)
                break

        return {
            "initial_energy": initial_energy,
            "final_energy": float(e_cur),
            "max_force": float(max_force),
            "iterations": int(iterations),
            "converged": bool(converged),
        }

    # ------------------------------------------------------------------
    # Stepping engines
    # ------------------------------------------------------------------

    def _capture_lj_graphs(self) -> None:
        assert isinstance(self.system, LJSystem)
        assert self._lj_bufs is not None and self._lj_nl is not None
        assert self._image_flags_wp is not None
        sys = self.system
        bufs = self._lj_bufs
        nl = self._lj_nl
        dt = self.integrator.dt
        st = self._scalar_t
        lx, ly, lz = sys.box

        wp.synchronize_device(self.device)
        with wp.ScopedCapture(device=self.device) as cap_s1:
            verlet_step1_wp(
                bufs.pos,
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt,
                box=None,
                wrap_positions=False,
                dtype=self.dtype,
                device=self.device,
            )
            wp.launch(
                self._kernels.wrap_and_track_images,
                dim=self._n_atoms,
                inputs=[bufs.pos, self._image_flags_wp, st(lx), st(ly), st(lz), self._n_atoms],
                device=self.device,
            )
            launch_displacement_check_wp(bufs.pos, nl)
            if nl.buffers.needs_rebuild_host is not None:
                wp.copy(nl.buffers.needs_rebuild_host, nl.needs_rebuild, count=1)
        self._lj_graph_s1 = cap_s1.graph
        self._lj_graph_fs = self._capture_lj_fs_graph()

    def _capture_lj_fs_graph(self) -> Any:
        assert isinstance(self.system, LJSystem)
        assert self._lj_bufs is not None and self._lj_nl is not None
        sys = self.system
        bufs = self._lj_bufs
        nl = self._lj_nl
        dt = self.integrator.dt

        with wp.ScopedCapture(device=self.device) as cap_fs:
            lj_energy_forces_wp(
                bufs.pos,
                bufs.forces,
                energy_wp=bufs.energy,
                box=sys.box,
                epsilon=sys.epsilon,
                sigma=sys.sigma,
                rc=sys.rc,
                shifted=sys.shifted,
                method="verlet",
                compute_energy=False,
                r_skin=self._lj_r_skin,
                delta_round=self._lj_delta_round,
                neighbor_list=nl,
                check_displacement=False,
                dtype=self.dtype,
                device=self.device,
            )
            verlet_step2_wp(
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt,
                dtype=self.dtype,
                device=self.device,
            )
        return cap_fs.graph

    def _read_lj_needs_rebuild(self) -> int:
        assert self._lj_nl is not None
        if self._lj_nl.buffers.needs_rebuild_host is not None:
            wp.synchronize_stream(wp.get_stream(self.device))
            return int(self._lj_nl.buffers.needs_rebuild_host.numpy()[0])
        return int(self._lj_nl.needs_rebuild.numpy()[0])

    def _step_lj_chunk(self, n_steps: int) -> None:
        assert isinstance(self.system, LJSystem) and self._lj_bufs is not None
        assert self._image_flags_wp is not None
        sys = self.system
        bufs = self._lj_bufs
        dt = self.integrator.dt
        st = self._scalar_t
        lx, ly, lz = sys.box

        if isinstance(self.integrator, VerletIntegrator):
            use_graph = (
                self.use_cuda_graph
                and self._lj_method == "verlet"
                and not self._custom_forces
            )
            for _ in range(n_steps):
                if use_graph and self._lj_graph_s1 is not None and self._lj_graph_fs is not None:
                    assert self._lj_nl is not None
                    wp.capture_launch(self._lj_graph_s1)
                    if self._read_lj_needs_rebuild() != 0:
                        prev_resize = self._lj_nl.resize_count
                        assert self._lj_r_skin is not None
                        try:
                            self._lj_nl = build_verlet_neighbor_list_wp(
                                bufs.pos,
                                sys.box,
                                sys.rc,
                                self._lj_r_skin,
                                delta_round=self._lj_delta_round,
                                buffers=self._lj_nl.buffers,
                                dtype=self.dtype,
                                device=self.device,
                            )
                        except ValueError as exc:
                            translated = _translate_nl_margin_error(exc)
                            if translated is exc:
                                raise
                            raise translated from None
                        if self._lj_nl.resize_count != prev_resize:
                            self._lj_graph_fs = self._capture_lj_fs_graph()
                    wp.capture_launch(self._lj_graph_fs)
                else:
                    verlet_step1_wp(
                        bufs.pos,
                        bufs.vel,
                        bufs.forces,
                        bufs.masses,
                        dt,
                        box=None,
                        wrap_positions=False,
                        dtype=self.dtype,
                        device=self.device,
                    )
                    wp.launch(
                        self._kernels.wrap_and_track_images,
                        dim=self._n_atoms,
                        inputs=[
                            bufs.pos,
                            self._image_flags_wp,
                            st(lx),
                            st(ly),
                            st(lz),
                            self._n_atoms,
                        ],
                        device=self.device,
                    )
                    self._eval_lj_forces(compute_energy=False)
                    if self._custom_forces:
                        self._apply_custom_forces_wp()
                    verlet_step2_wp(
                        bufs.vel,
                        bufs.forces,
                        bufs.masses,
                        dt,
                        dtype=self.dtype,
                        device=self.device,
                    )
                    # Capture graphs after the first eager step so all kernels are already compiled.
                    if use_graph and self._lj_graph_s1 is None and self._lj_nl is not None:
                        launch_displacement_check_wp(bufs.pos, self._lj_nl)
                        self._capture_lj_graphs()
            return

        # BAOAB Langevin NVT for LJSystem.
        assert isinstance(self.integrator, LangevinIntegrator)
        half_dt = 0.5 * dt
        seed = self.integrator.seed
        for _ in range(n_steps):
            verlet_step2_wp(bufs.vel, bufs.forces, bufs.masses, dt, dtype=self.dtype, device=self.device)
            wp.launch(
                self._kernels.drift_half,
                dim=self._n_atoms,
                inputs=[bufs.pos, bufs.vel, st(half_dt), st(lx), st(ly), st(lz), 0, self._n_atoms],
                device=self.device,
            )
            wp.launch(
                self._kernels.baoab_ou,
                dim=self._n_atoms,
                inputs=[
                    bufs.vel,
                    bufs.masses,
                    self._step_ctr,
                    st(self._ou_c1),
                    st(self._ou_c2_sqrt_kt),
                    seed,
                    self._n_atoms,
                ],
                device=self.device,
            )
            wp.launch(_inc_step_kernel, dim=1, inputs=[self._step_ctr], device=self.device)
            wp.launch(
                self._kernels.drift_half,
                dim=self._n_atoms,
                inputs=[bufs.pos, bufs.vel, st(half_dt), st(lx), st(ly), st(lz), 0, self._n_atoms],
                device=self.device,
            )
            wp.launch(
                self._kernels.wrap_and_track_images,
                dim=self._n_atoms,
                inputs=[bufs.pos, self._image_flags_wp, st(lx), st(ly), st(lz), self._n_atoms],
                device=self.device,
            )
            self._eval_lj_forces(compute_energy=False)
            if self._custom_forces:
                self._apply_custom_forces_wp()
            verlet_step2_wp(bufs.vel, bufs.forces, bufs.masses, dt, dtype=self.dtype, device=self.device)

    def _step_water_one_with_custom(self) -> None:
        assert self._water_stepper is not None
        st = self._water_stepper
        if st._fast_f32_cuda:
            assert st._real_stream is not None
            default_stream = wp.get_stream(self.device)
            st._real_stream.wait_stream(default_stream)
            with wp.ScopedStream(st._real_stream, sync_enter=False, sync_exit=False):
                st._launch_step1_fast(clear_flag=True, track_max_disp=False, copy_to_host=True)
            if st._needs_rebuild():
                st._build_nl_fast()
                st.rebuild_count += 1
            else:
                st._steps_since_rb += 1
            with wp.ScopedStream(st._real_stream, sync_enter=False, sync_exit=False):
                # Combine reciprocal forces before joining the default stream so custom forces add to total forces_wp.
                st._launch_forces_fast_dual(combine_into_forces=True)
            default_stream.wait_stream(st._real_stream)
            self._apply_custom_forces_wp()
            verlet_step2_wp(
                st.vel_wp,
                st.forces_wp,
                st.masses_wp,
                st.dt,
                dtype=self.dtype,
                device=self.device,
            )
            return

        st._launch_step1_and_check()
        if st._needs_rebuild():
            st.nl = st._build_nl()
            st.rebuild_count += 1
        st._launch_forces()
        self._apply_custom_forces_wp()
        st._launch_step2()

    def _step_water_chunk(self, n_steps: int) -> None:
        assert self._water_stepper is not None
        try:
            if isinstance(self.integrator, VerletIntegrator):
                if self._custom_forces:
                    for _ in range(n_steps):
                        self._step_water_one_with_custom()
                else:
                    self._water_stepper.step(n_steps)
                return

            # Symmetric OBABO Langevin splitting around one Velocity-Verlet water step.
            assert isinstance(self.integrator, LangevinIntegrator)
            st_w = self._water_stepper
            st = self._scalar_t
            seed = self.integrator.seed
            for _ in range(n_steps):
                wp.launch(
                    self._kernels.baoab_ou,
                    dim=self._n_atoms,
                    inputs=[
                        st_w.vel_wp,
                        st_w.masses_wp,
                        self._step_ctr,
                        st(self._ou_c1_half),
                        st(self._ou_c2_half_sqrt_kt),
                        seed,
                        self._n_atoms,
                    ],
                    device=self.device,
                )
                wp.launch(_inc_step_kernel, dim=1, inputs=[self._step_ctr], device=self.device)
                if self._custom_forces:
                    self._step_water_one_with_custom()
                else:
                    st_w.step(1)
                wp.launch(
                    self._kernels.baoab_ou,
                    dim=self._n_atoms,
                    inputs=[
                        st_w.vel_wp,
                        st_w.masses_wp,
                        self._step_ctr,
                        st(self._ou_c1_half),
                        st(self._ou_c2_half_sqrt_kt),
                        seed,
                        self._n_atoms,
                    ],
                    device=self.device,
                )
                wp.launch(_inc_step_kernel, dim=1, inputs=[self._step_ctr], device=self.device)
        except ValueError as exc:
            translated = _translate_nl_margin_error(exc)
            if translated is exc:
                raise
            raise translated from None

    def _launch_molecular_one_step(self) -> None:
        assert self._mol_pos_wp is not None
        assert self._mol_vel_wp is not None
        assert self._mol_masses_wp is not None
        assert self._amber_bufs is not None
        dt = self.integrator.dt
        st = self._scalar_t

        if isinstance(self.integrator, VerletIntegrator):
            verlet_step1_wp(
                self._mol_pos_wp,
                self._mol_vel_wp,
                self._amber_bufs.forces,
                self._mol_masses_wp,
                dt,
                box=None,
                wrap_positions=False,
                dtype=self.dtype,
                device=self.device,
            )
            self._eval_molecular_forces(compute_energy=False)
            if self._custom_forces:
                self._apply_custom_forces_wp()
            verlet_step2_wp(
                self._mol_vel_wp,
                self._amber_bufs.forces,
                self._mol_masses_wp,
                dt,
                dtype=self.dtype,
                device=self.device,
            )
            return

        # BAOAB Langevin NVT for MolecularSystem (unwrapped to preserve bonded geometry).
        assert isinstance(self.integrator, LangevinIntegrator)
        half_dt = 0.5 * dt
        seed = self.integrator.seed
        verlet_step2_wp(
            self._mol_vel_wp,
            self._amber_bufs.forces,
            self._mol_masses_wp,
            dt,
            dtype=self.dtype,
            device=self.device,
        )
        wp.launch(
            self._kernels.drift_half,
            dim=self._n_atoms,
            inputs=[
                self._mol_pos_wp,
                self._mol_vel_wp,
                st(half_dt),
                st(1.0),
                st(1.0),
                st(1.0),
                0,
                self._n_atoms,
            ],
            device=self.device,
        )
        wp.launch(
            self._kernels.baoab_ou,
            dim=self._n_atoms,
            inputs=[
                self._mol_vel_wp,
                self._mol_masses_wp,
                self._step_ctr,
                st(self._ou_c1),
                st(self._ou_c2_sqrt_kt),
                seed,
                self._n_atoms,
            ],
            device=self.device,
        )
        wp.launch(_inc_step_kernel, dim=1, inputs=[self._step_ctr], device=self.device)
        wp.launch(
            self._kernels.drift_half,
            dim=self._n_atoms,
            inputs=[
                self._mol_pos_wp,
                self._mol_vel_wp,
                st(half_dt),
                st(1.0),
                st(1.0),
                st(1.0),
                0,
                self._n_atoms,
            ],
            device=self.device,
        )
        self._eval_molecular_forces(compute_energy=False)
        if self._custom_forces:
            self._apply_custom_forces_wp()
        verlet_step2_wp(
            self._mol_vel_wp,
            self._amber_bufs.forces,
            self._mol_masses_wp,
            dt,
            dtype=self.dtype,
            device=self.device,
        )

    def _step_molecular_chunk(self, n_steps: int) -> None:
        assert isinstance(self.system, MolecularSystem)
        can_graph = (
            self.use_cuda_graph
            and self.system.electrostatics == "cutoff"
            and not self._custom_forces
        )
        for _ in range(n_steps):
            if can_graph and self._mol_graph_step is not None:
                wp.capture_launch(self._mol_graph_step)
            else:
                self._launch_molecular_one_step()
                if can_graph and self._mol_graph_step is None:
                    wp.synchronize_device(self.device)
                    with wp.ScopedCapture(device=self.device) as cap:
                        self._launch_molecular_one_step()
                    self._mol_graph_step = cap.graph

    def _advance_chunk(self, n_steps: int) -> None:
        if n_steps <= 0:
            return
        t0 = time.perf_counter()
        if self._kind == "lj":
            self._step_lj_chunk(n_steps)
        elif self._kind == "water":
            self._step_water_chunk(n_steps)
        else:
            self._step_molecular_chunk(n_steps)
        if self._is_cuda:
            wp.synchronize_device(self.device)
        dt_wall = time.perf_counter() - t0
        self._total_step_wall_s += dt_wall
        self._total_steps_timed += n_steps
        self._total_sim_ps_timed += n_steps * self.integrator.dt
        self.step_count += n_steps
        self._clock_stage_steps += n_steps
        self.time_ps = self._clock_base_time_ps + self._clock_stage_steps * self.integrator.dt
        if isinstance(self.integrator, LangevinIntegrator):
            # Langevin thermostat injects independent noise into all 3N components, including COM.
            self._com_removed = False

    def step(
        self,
        n_steps: int,
        *,
        reporters: Reporter | Sequence[Reporter] = (),
    ) -> SimulationState:
        """Advance `n_steps` integration steps, invoking reporters at `step % interval == 0`."""
        self._check_open()
        steps_total = _validate_nonneg_int(n_steps, "n_steps")

        if isinstance(reporters, Reporter) or (
            callable(getattr(reporters, "report", None)) and hasattr(reporters, "interval")
        ):
            active_reporters: tuple[Any, ...] = (reporters,)
        else:
            active_reporters = tuple(reporters)
        for rep in active_reporters:
            interval = getattr(rep, "interval", None)
            if isinstance(interval, (bool, np.bool_)) or not isinstance(interval, int) or interval < 1:
                raise ValueError(f"Reporter interval must be an integer >= 1, got {interval!r}.")
            if not callable(getattr(rep, "report", None)):
                raise TypeError(f"Reporter {rep!r} missing callable report(state) method.")

        if steps_total == 0:
            return self.state(include_potential=True)

        for rep in active_reporters:
            on_start = getattr(rep, "on_step_start", None)
            if callable(on_start):
                on_start(self.time_ps)

        t_call0 = time.perf_counter()
        try:
            if not active_reporters:
                self._advance_chunk(steps_total)
                final_state = self.state(include_potential=True)
            else:
                remaining = steps_total
                last_state: SimulationState | None = None
                while remaining > 0:
                    next_boundary = min(
                        rep.interval - (self.step_count % rep.interval) for rep in active_reporters
                    )
                    chunk = min(remaining, next_boundary)
                    self._advance_chunk(chunk)
                    remaining -= chunk

                    due = [rep for rep in active_reporters if self.step_count % rep.interval == 0]
                    if due:
                        need_pe = any(bool(getattr(rep, "needs_potential", True)) for rep in due)
                        last_state = self.state(include_potential=need_pe)
                        for rep in due:
                            rep.report(last_state)
                    else:
                        last_state = None

                if last_state is not None:
                    final_state = last_state
                else:
                    any_need_pe = any(
                        bool(getattr(rep, "needs_potential", True)) for rep in active_reporters
                    )
                    final_state = self.state(include_potential=any_need_pe)
        finally:
            for rep in active_reporters:
                flush = getattr(rep, "flush", None)
                if callable(flush):
                    flush()

        self._total_call_wall_s += time.perf_counter() - t_call0
        self._total_call_ps_timed += steps_total * self.integrator.dt
        return final_state

    # ------------------------------------------------------------------
    # State snapshots, diagnostics, and formal certificates
    # ------------------------------------------------------------------

    def state(self, *, include_potential: bool = True) -> SimulationState:
        """Return a host `SimulationState` snapshot of the current simulation."""
        self._check_open()
        if not isinstance(include_potential, (bool, np.bool_)):
            raise TypeError("include_potential must be a boolean.")
        pos = self.positions
        vel = self.velocities
        vel_f64 = vel.astype(np.float64, copy=False)
        ke = 0.5 * float(np.sum(self._masses_f64[:, None] * (vel_f64 * vel_f64)))
        dof = self._temperature_dof()
        temp_k = (2.0 * ke) / (dof * KB_KJ_MOL_K) if dof > 0 else 0.0

        if include_potential:
            if self._kind == "water":
                pos_f64 = pos.astype(np.float64, copy=False)
                pe = self._eval_water_potential_energy(pos_f64)
                if self._custom_forces:
                    e_custom, _ = self._eval_custom_forces(pos_f64)
                    pe += e_custom
                forces = self.forces
            else:
                pe, forces = self.energy_and_forces()
            tot_e: float | None = pe + ke
        else:
            pe = None
            tot_e = None
            forces = self.forces

        image_flags = (
            self.image_flags
            if (self.system.box is not None and self._image_flags_wp is not None)
            else None
        )

        return SimulationState(
            step=self.step_count,
            time_ps=self.time_ps,
            positions=pos,
            velocities=vel,
            forces=forces,
            potential_energy=pe,
            kinetic_energy=ke,
            total_energy=tot_e,
            temperature_k=temp_k,
            box=self.system.box,
            elements=self.system.elements,
            names=self.system.names,
            residue_names=self.system.residue_names,
            residue_ids=self.system.residue_ids,
            chain_ids=self.system.chain_ids,
            image_flags=image_flags,
        )

    def diagnostics(self) -> dict[str, Any]:
        """Return runtime counters, rounding margins, overflow flags, and throughput."""
        self._check_open()
        rebuild_count = 0
        resize_count = 0
        delta_round: float | None = None
        budget_delta_round: float | None = None
        oh_overflow: int | None = None

        if self._kind == "lj":
            assert isinstance(self.system, LJSystem)
            sys = self.system
            if self._lj_method == "verlet" and self._lj_nl is not None:
                rebuild_count = int(self._lj_nl.rebuild_count)
                resize_count = int(self._lj_nl.resize_count)
                budget_delta_round = float(self._lj_nl.certified_delta_round)
                if self._lj_r_skin is not None:
                    pos_f64 = self.positions.astype(np.float64, copy=False)
                    live_max_abs = float(np.max(np.abs(pos_f64))) if pos_f64.size > 0 else 0.0
                    nl_grid = self._lj_nl.grid
                    delta_round = certified_delta_round(
                        sys.box,
                        sys.rc,
                        self._lj_r_skin,
                        max_abs_coord=live_max_abs,
                        dtype=self.dtype,
                        cell_counts=nl_grid.dims if nl_grid is not None else None,
                    )
        elif self._kind == "water":
            assert self._water_stepper is not None
            st = self._water_stepper
            rebuild_count = int(st.rebuild_count)
            if st._fast_f32_cuda:
                resize_count = int(st._fast_resize_count)
                budget_delta_round = float(st._fast_eff_delta)
                water_cell_dims: tuple[int, int, int] | None = st._fast_cell_dims
            else:
                resize_count = int(st.nl.resize_count)
                budget_delta_round = float(st.nl.certified_delta_round)
                water_cell_dims = st.nl.grid.dims if st.nl.grid is not None else None
            pos_f64 = self.positions.astype(np.float64, copy=False)
            o_pos = pos_f64[0::3]
            live_max_abs_o = float(np.max(np.abs(o_pos))) if o_pos.size > 0 else 0.0
            delta_round = certified_delta_round(
                st.box,
                st.rc_mol,
                st.r_skin,
                max_abs_coord=live_max_abs_o,
                dtype=self.dtype,
                cell_counts=water_cell_dims,
            )
            oh_overflow = int(st.oh_overflow_wp.numpy()[0])

        steps_per_sec = (
            self._total_steps_timed / self._total_step_wall_s
            if self._total_step_wall_s > 0.0
            else 0.0
        )
        ns_per_day = (
            self._total_sim_ps_timed * 86.4 / self._total_step_wall_s
            if self._total_step_wall_s > 0.0
            else 0.0
        )
        wall_ns_per_day = (
            self._total_call_ps_timed * 86.4 / self._total_call_wall_s
            if self._total_call_wall_s > 0.0
            else 0.0
        )

        out: dict[str, Any] = {
            "step": self.step_count,
            "time_ps": self.time_ps,
            "device": self.device,
            "precision": self.precision,
            "rebuild_count": rebuild_count,
            "resize_count": resize_count,
            "delta_round": delta_round,
            "budget_delta_round": budget_delta_round,
            "steps_per_sec": steps_per_sec,
            "ns_per_day": ns_per_day,
            "wall_ns_per_day": wall_ns_per_day,
        }
        if self._kind == "water":
            out["oh_overflow"] = oh_overflow
        return out

    def certify(
        self,
        *,
        r_min: float | None = None,
        n_neighbors: int | None = None,
        include_lj_bound: bool = False,
        use_oracle_ewald: bool = False,
    ) -> CertificateReport:
        """Build a live `CertificateReport` from current coordinates, box, precision, and cutoffs."""
        self._check_open()
        if not isinstance(include_lj_bound, (bool, np.bool_)):
            raise TypeError("include_lj_bound must be a boolean.")
        if not isinstance(use_oracle_ewald, (bool, np.bool_)):
            raise TypeError("use_oracle_ewald must be a boolean.")
        include_lj_b = bool(include_lj_bound)
        use_oracle_ewald_b = bool(use_oracle_ewald)

        if not include_lj_b and (r_min is not None or n_neighbors is not None):
            raise ValueError(
                "r_min and n_neighbors can only be supplied when include_lj_bound=True."
            )

        is_certified_ewald = (
            self._kind == "molecular"
            and isinstance(self.system, MolecularSystem)
            and self.system.electrostatics == "ewald"
            and self.system.certified_ewald
        )
        if use_oracle_ewald_b and not is_certified_ewald:
            raise ValueError(
                "use_oracle_ewald=True is only valid for "
                "MolecularSystem(electrostatics='ewald', certified_ewald=True)."
            )

        pos_f64 = self.positions.astype(np.float64, copy=False)
        live_max_abs = float(np.max(np.abs(pos_f64))) if pos_f64.size > 0 else 0.0

        nl_cert: NeighborListCertificate | None = None
        ewald_cert: EwaldCertificate | None = None
        lj_cert: LJForceErrorCertificate | None = None
        spme_info: dict[str, Any] | None = None
        ewald_info: dict[str, Any] | None = None
        budget_delta_round: float | None = None
        execution_method = ""
        r_min_source: str | None = None
        n_neighbors_source: str | None = None

        if self._kind == "lj":
            assert isinstance(self.system, LJSystem)
            sys = self.system
            execution_method = self._lj_method
            if (
                self._lj_method == "verlet"
                and self._lj_nl is not None
                and self._lj_r_skin is not None
            ):
                nl_grid = self._lj_nl.grid
                budget_delta_round = float(self._lj_nl.certified_delta_round)
                nl_cert = certify_neighbor_list(
                    sys.box,
                    sys.rc,
                    self._lj_r_skin,
                    max_abs_coord=live_max_abs,
                    dtype=self.dtype,
                    overflow_count=int(self._lj_nl.overflow_flag.numpy()[0]),
                    cell_counts=nl_grid.dims if nl_grid is not None else None,
                    uses_cell_grid=nl_grid is not None,
                )
            if include_lj_b:
                if self._custom_forces:
                    raise ValueError(
                        "include_lj_bound=True is not supported when custom_forces are attached; "
                        "Lean's LJ force error bound applies only to pure Lennard-Jones forces."
                    )
                if sys.sigma <= 0.0 or sys.epsilon <= 0.0:
                    raise ValueError(
                        "include_lj_bound=True requires strictly positive sigma and epsilon, "
                        f"got sigma={sys.sigma!r}, epsilon={sys.epsilon!r}."
                    )
                live_r_min, live_max_nb = _measure_lj_live_bounds(
                    pos_f64,
                    sys.box,
                    sys.rc,
                    self._lj_nl if self._lj_method == "verlet" else None,
                )
                if r_min is not None:
                    r_min_val = _validate_pos_float(r_min, "r_min")
                    if live_r_min is not None and r_min_val > live_r_min + 1e-12:
                        raise ValueError(
                            f"Supplied r_min ({r_min_val:.6g}) is weaker than live minimum "
                            f"periodic pair distance (live_r_min={live_r_min:.6g})."
                        )
                    r_min_source = "user"
                else:
                    default_rmin = min(0.8 * sys.sigma, 0.95 * sys.rc)
                    r_min_val = live_r_min if live_r_min is not None else default_rmin
                    r_min_source = "measured"

                if n_neighbors is not None:
                    n_nb_val = _validate_pos_int(n_neighbors, "n_neighbors")
                    if live_max_nb > 0 and n_nb_val < live_max_nb:
                        raise ValueError(
                            f"Supplied n_neighbors ({n_nb_val}) is weaker than live maximum "
                            f"cutoff neighbor count (live_max_nb={live_max_nb})."
                        )
                    n_neighbors_source = "user"
                else:
                    n_nb_val = max(1, live_max_nb)
                    n_neighbors_source = "measured"

                lj_cert = certify_lj_force(
                    r_min=r_min_val,
                    r_max=sys.rc,
                    sigma=sys.sigma,
                    epsilon=sys.epsilon,
                    dtype=self.dtype,
                    n_neighbors=n_nb_val,
                    include_diff_d=True,
                    extra_caveats=(
                        (
                            "LJSystem evaluates periodic minimum-image displacements (min_image), "
                            "whereas Lean's ljTotalForceAccum_error_cert proves the a_d = 0 "
                            "open-boundary bound; boundary-straddling PBC pairs add O(u * L) "
                            "wrap rounding error."
                        ),
                    ),
                )

        elif self._kind == "water":
            assert isinstance(self.system, WaterSystem) and self._water_stepper is not None
            if include_lj_b:
                raise ValueError(
                    "include_lj_bound is only supported for homogeneous LJSystem; "
                    "WaterSystem fuses O-O LJ with bonded, Hermite Ewald, and SPME cuFFT forces."
                )
            st = self._water_stepper
            execution_method = "spme_fast_f32_cuda" if st._fast_f32_cuda else "spme_water_stepper"
            o_pos = pos_f64[0::3]
            live_max_abs_o = float(np.max(np.abs(o_pos))) if o_pos.size > 0 else 0.0
            oh_overflow = int(st.oh_overflow_wp.numpy()[0])
            if st._fast_f32_cuda:
                overflow_count = int(st._overflow_wp.numpy()[0])
                budget_delta_round = float(st._fast_eff_delta)
                water_cell_dims: tuple[int, int, int] | None = st._fast_cell_dims
            else:
                overflow_count = int(st.nl.overflow_flag.numpy()[0])
                budget_delta_round = float(st.nl.certified_delta_round)
                water_cell_dims = st.nl.grid.dims if st.nl.grid is not None else None
            nl_cert = certify_neighbor_list(
                st.box,
                st.rc_mol,
                st.r_skin,
                max_abs_coord=live_max_abs_o,
                dtype=self.dtype,
                overflow_count=overflow_count,
                oh_overflow=oh_overflow,
                cell_counts=water_cell_dims,
                uses_cell_grid=water_cell_dims is not None,
                extra_caveats=(
                    (
                        f"Molecule-level cutoff lift rc_mol = rc + 2*r_oh_pad ({st.rc_mol:g} nm) "
                        "is guarded empirically by runtime oh_overflow == 0; Lean proves the "
                        "atomic verletBuildFP_complete theorem."
                    ),
                ),
            )
            # SPME uses B-spline mesh interpolation and Hermite table lookup whose errors are
            # validated empirically rather than bounded by direct-Ewald chooseEwaldParamsCert.
            spme_info = {
                "alpha": float(st.alpha),
                "grid": tuple(int(g) for g in st.grid),
                "order": int(st.order),
                "rc": float(st.rc),
                "tol": float(self.system.tol),
                "lean_theorem": SPME_THEOREM,
                "caveats": (
                    (
                        "SPME mesh discretization and Hermite real-space table rounding are "
                        "validated empirically, not bounded by direct-Ewald chooseEwaldParamsCert."
                    ),
                    f"Exact-R energy/force consistency is proved in Lean 4 by {SPME_THEOREM}.",
                ),
            }

        else:
            assert isinstance(self.system, MolecularSystem)
            sys = self.system
            execution_method = f"amber_{sys.electrostatics}"
            if include_lj_b:
                raise ValueError(
                    "include_lj_bound is only supported for homogeneous LJSystem, "
                    "not heterogeneous MolecularSystem topologies."
                )
            if (
                sys.electrostatics == "ewald"
                and sys.certified_ewald
                and sys.box is not None
                and sys.rc is not None
            ):
                ewald_cert = certify_ewald(
                    sys.box,
                    sys.rc,
                    tol=sys.ewald_tol,
                    charges=sys.amber.charges,
                    coulomb_const=sys.amber.coulomb_const,
                    use_oracle=use_oracle_ewald_b,
                )
                assert self._ewald_alpha is not None and self._ewald_kmax is not None
                if ewald_cert.kmax != self._ewald_kmax or not math.isclose(
                    ewald_cert.alpha, self._ewald_alpha, rel_tol=1e-11, abs_tol=1e-15
                ):
                    raise RuntimeError(
                        f"Certified Ewald parameters (alpha={ewald_cert.alpha!r}, "
                        f"kmax={ewald_cert.kmax}) do not match active Simulation parameters "
                        f"(alpha={self._ewald_alpha!r}, kmax={self._ewald_kmax})."
                    )
            elif (
                sys.electrostatics == "ewald"
                and not sys.certified_ewald
                and self._ewald_alpha is not None
                and self._ewald_kmax is not None
                and sys.rc is not None
            ):
                ewald_info = {
                    "alpha": float(self._ewald_alpha),
                    "kmax": tuple(int(k) for k in self._ewald_kmax),
                    "rc": float(sys.rc),
                    "tol": float(sys.ewald_tol),
                    "certified": False,
                    "note": (
                        "Heuristic Kolafa-Perram Ewald tuning; set certified_ewald=True "
                        "for certified truncation bounds."
                    ),
                }
            elif (
                sys.electrostatics == "spme"
                and self._spme_bufs is not None
                and self._spme_alpha is not None
                and self._spme_grid is not None
                and sys.rc is not None
            ):
                spme_info = {
                    "alpha": float(self._spme_alpha),
                    "grid": tuple(int(g) for g in self._spme_grid),
                    "order": int(self._spme_bufs.params.order),
                    "rc": float(sys.rc),
                    "tol": float(sys.ewald_tol),
                    "lean_theorem": SPME_THEOREM,
                    "caveats": (
                        (
                            "SPME mesh discretization is validated empirically, not bounded by "
                            "direct-Ewald chooseEwaldParamsCert."
                        ),
                        f"Exact-R energy/force consistency is proved in Lean 4 by {SPME_THEOREM}.",
                    ),
                }

        provenance: dict[str, Any] = {
            "atoms_version": _atoms_version(),
            "system_kind": self._kind,
            "execution_method": execution_method,
            "precision": self.precision,
            "device": self.device,
            "step_count": int(self.step_count),
            "custom_forces_count": len(self._custom_forces),
            "budget_delta_round": budget_delta_round,
        }
        if lj_cert is not None:
            provenance["r_min_source"] = r_min_source
            provenance["n_neighbors_source"] = n_neighbors_source

        return CertificateReport(
            neighbor_list=nl_cert,
            ewald=ewald_cert,
            lj_force=lj_cert,
            spme_info=spme_info,
            ewald_info=ewald_info,
            custom_forces_count=len(self._custom_forces),
            provenance=provenance,
        )


__all__ = ["Simulation"]
