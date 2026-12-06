"""RTX 3090 f32 periodic flexible SPC/E water (Ewald + O-O LJ) throughput benchmark."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from atoms.ewald import (
    EwaldBuffers,
    ewald_choose_parameters,
    ewald_energy_forces,
    ewald_energy_forces_wp,
)
from atoms.integrator import verlet_step1_wp, verlet_step2_wp
from atoms.lj import lj_energy_forces, lj_energy_forces_wp, resolve_lj_method
from atoms.pbc import CellListBuffers

# Flexible SPC/E water parameters from OpenMM amber14/spce.xml (nm, kJ/mol, Da, ps, e).
SPCE_M_O = 15.99943
SPCE_M_H = 1.007947
SPCE_Q_O = -0.8476
SPCE_Q_H = 0.4238
SPCE_SIGMA_O_NM = 0.3165719505039882
SPCE_EPS_O_KJ_MOL = 0.6497752
SPCE_R0_NM = 0.1
SPCE_K_BOND = 462750.4
SPCE_THETA0_RAD = 1.91061193216
SPCE_K_ANGLE = 836.8

SPCE_RC_NM = 0.9
SPCE_TOL = 5e-4
SPCE_DT_PS = 0.001  # 1 fs for flexible O-H stretch (~9 fs period)
SPCE_TEMP_K = 300.0
KB_KJ_MOL_K = 8.31446261815324e-3
# Liquid water density 0.997 g/cm^3 -> nm^3 per molecule (1 cm^3 = 10^21 nm^3, N_A = 6.02214076e23).
SPCE_MOL_VOL_NM3 = 18.01532 / (0.997 * 602.214076)


@dataclass(frozen=True)
class EwaldBenchmarkResult:
    """Measured GPU throughput and NVE conservation for periodic flexible SPC/E water."""

    n_molecules: int
    n_atoms: int
    box_nm: tuple[float, float, float]
    cell_grid: tuple[int, int, int]
    ewald_method: str
    alpha_inv_nm: float
    kmax: tuple[int, int, int]
    n_k: int
    rc_nm: float
    tol: float
    dt_ps: float
    temp_k: float
    compute_energy: bool
    compute_terms: bool
    cuda_graph: bool
    warmup_steps: int
    measured_steps: int
    elapsed_s: float
    steps_per_s: float
    ns_per_day: float
    ms_per_step: float
    mempool_mib: float
    mempool_delta_bytes: int
    e0_kj_mol: float
    efinal_kj_mol: float
    rel_energy_drift: float
    temp_initial_k: float
    temp_final_k: float
    all_finite: bool
    device_name: str


@lru_cache(maxsize=1)
def _get_spce_kernels() -> tuple[Any, Any, Any]:
    """Compile zero-atomic f32 Warp kernels for O-atom LJ extraction and SPC/E bonded forces."""
    mod = "atoms_bench_ewald_f32"

    @wp.kernel(module=mod)
    def extract_o_pos_kernel(
        pos: wp.array(dtype=wp.vec3f),
        pos_o: wp.array(dtype=wp.vec3f),
        n_mol: int,
    ) -> None:
        m = wp.tid()
        if m >= n_mol:
            return
        pos_o[m] = pos[3 * m]

    @wp.kernel(module=mod)
    def add_o_forces_kernel(
        forces_o: wp.array(dtype=wp.vec3f),
        forces: wp.array(dtype=wp.vec3f),
        n_mol: int,
    ) -> None:
        m = wp.tid()
        if m >= n_mol:
            return
        idx_o = 3 * m
        forces[idx_o] = forces[idx_o] + forces_o[m]

    @wp.kernel(module=mod)
    def spce_bonded_forces_kernel(
        pos: wp.array(dtype=wp.vec3f),
        forces: wp.array(dtype=wp.vec3f),
        r0: wp.float32,
        kbond: wp.float32,
        theta0: wp.float32,
        kang: wp.float32,
        n_mol: int,
    ) -> None:
        m = wp.tid()
        if m >= n_mol:
            return
        idx_o = 3 * m
        idx_h1 = idx_o + 1
        idx_h2 = idx_o + 2

        ro = pos[idx_o]
        rh1 = pos[idx_h1]
        rh2 = pos[idx_h2]

        d1 = rh1 - ro
        d2 = rh2 - ro
        r1_sq = wp.dot(d1, d1)
        r2_sq = wp.dot(d2, d2)

        f_o = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        f_h1 = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        f_h2 = wp.vec3f(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))

        if r1_sq > wp.float32(0.0):
            r1 = wp.sqrt(r1_sq)
            fb1 = d1 * (-kbond * (wp.float32(1.0) - r0 / r1))
            f_h1 = f_h1 + fb1
            f_o = f_o - fb1

        if r2_sq > wp.float32(0.0):
            r2 = wp.sqrt(r2_sq)
            fb2 = d2 * (-kbond * (wp.float32(1.0) - r0 / r2))
            f_h2 = f_h2 + fb2
            f_o = f_o - fb2

        if r1_sq > wp.float32(0.0) and r2_sq > wp.float32(0.0):
            r1 = wp.sqrt(r1_sq)
            r2 = wp.sqrt(r2_sq)
            inv_r1r2 = wp.float32(1.0) / (r1 * r2)
            cos_t = wp.clamp(wp.dot(d1, d2) * inv_r1r2, wp.float32(-1.0), wp.float32(1.0))
            s2 = wp.float32(1.0) - cos_t * cos_t
            if s2 > wp.float32(1e-12):
                sin_t = wp.sqrt(s2)
                theta = wp.acos(cos_t)
                coeff = kang * (theta - theta0) / sin_t
                fa1 = (d2 * inv_r1r2 - d1 * (cos_t / r1_sq)) * coeff
                fa2 = (d1 * inv_r1r2 - d2 * (cos_t / r2_sq)) * coeff
                f_h1 = f_h1 + fa1
                f_h2 = f_h2 + fa2
                f_o = f_o - (fa1 + fa2)

        forces[idx_o] = forces[idx_o] + f_o
        forces[idx_h1] = forces[idx_h1] + f_h1
        forces[idx_h2] = forces[idx_h2] + f_h2

    return extract_o_pos_kernel, add_o_forces_kernel, spce_bonded_forces_kernel


def make_spce_water(
    n_molecules: int,
    *,
    temp_k: float = SPCE_TEMP_K,
    rc_nm: float = SPCE_RC_NM,
    seed: int = 20261124,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[tuple[int, int]],
    tuple[float, float, float],
]:
    """Build an orthorhombic liquid-density SPC/E water box with random orientations."""
    if isinstance(n_molecules, (bool, np.bool_)) or not isinstance(n_molecules, (int, np.integer)) or n_molecules < 1:
        raise ValueError(f"n_molecules must be >= 1, got {n_molecules!r}.")
    n_molecules = int(n_molecules)
    if isinstance(temp_k, (bool, np.bool_)) or not math.isfinite(temp_k) or temp_k <= 0.0:
        raise ValueError(f"temp_k must be finite and > 0, got {temp_k!r}.")
    if isinstance(rc_nm, (bool, np.bool_)) or not math.isfinite(rc_nm) or rc_nm <= 0.0:
        raise ValueError(f"rc_nm must be finite and > 0, got {rc_nm!r}.")

    vol = n_molecules * SPCE_MOL_VOL_NM3
    # Ensure rc <= L/2 holds for EwaldParams even on tiny smoke-test molecule counts (e.g. M=1).
    box_len = max(vol ** (1.0 / 3.0), 2.05 * rc_nm)
    box = (box_len, box_len, box_len)

    side = math.ceil(n_molecules ** (1.0 / 3.0))
    spacing = box_len / side
    ix = np.arange(side, dtype=np.float64)
    gx, gy, gz = np.meshgrid(ix, ix, ix, indexing="ij")
    centers = (np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=1)[:n_molecules] + 0.5) * spacing

    local_geom = np.array(
        [
            [0.0, 0.0, 0.0],
            [SPCE_R0_NM, 0.0, 0.0],
            [SPCE_R0_NM * math.cos(SPCE_THETA0_RAD), SPCE_R0_NM * math.sin(SPCE_THETA0_RAD), 0.0],
        ],
        dtype=np.float64,
    )

    rng = np.random.default_rng(seed)
    n_atoms = 3 * n_molecules
    pos = np.empty((n_atoms, 3), dtype=np.float64)
    for m in range(n_molecules):
        q_mat, r_mat = np.linalg.qr(rng.normal(size=(3, 3)))
        signs = np.sign(np.diag(r_mat))
        signs[signs == 0.0] = 1.0
        rot = q_mat * signs
        if np.linalg.det(rot) < 0.0:
            rot[:, 0] *= -1.0
        pos[3 * m : 3 * m + 3] = centers[m] + local_geom @ rot.T

    masses = np.tile(np.array([SPCE_M_O, SPCE_M_H, SPCE_M_H], dtype=np.float64), n_molecules)
    charges = np.tile(np.array([SPCE_Q_O, SPCE_Q_H, SPCE_Q_H], dtype=np.float64), n_molecules)

    v_sigma = np.sqrt(KB_KJ_MOL_K * temp_k / masses)[:, None]
    vel = rng.normal(loc=0.0, scale=1.0, size=(n_atoms, 3)).astype(np.float64) * v_sigma
    total_mass = float(np.sum(masses))
    vel -= np.sum(masses[:, None] * vel, axis=0, keepdims=True) / total_mass

    exclusions = [
        pair
        for m in range(n_molecules)
        for pair in ((3 * m, 3 * m + 1), (3 * m, 3 * m + 2), (3 * m + 1, 3 * m + 2))
    ]
    return pos, vel, masses, charges, exclusions, box


def _total_energy_and_temp_f64(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    charges: np.ndarray,
    exclusions: list[tuple[int, int]],
    box: tuple[float, float, float],
    alpha: float,
    rc_nm: float,
    kmax: tuple[int, int, int],
    device: str,
) -> tuple[float, float]:
    """Evaluate full flexible SPC/E total energy and temperature in f64 outside the timed loop."""
    e_ew = ewald_energy_forces(
        pos,
        charges,
        box,
        alpha,
        rc_nm,
        kmax,
        exclusions=exclusions,
        exc_pbc=False,
        method="auto",
        dtype=np.float64,
        device=device,
    ).energy
    e_lj = lj_energy_forces(
        pos[0::3],
        box=box,
        epsilon=SPCE_EPS_O_KJ_MOL,
        sigma=SPCE_SIGMA_O_NM,
        rc=rc_nm,
        shifted=True,
        method="auto",
        dtype=np.float64,
        device=device,
    ).energy

    d1 = pos[1::3] - pos[0::3]
    d2 = pos[2::3] - pos[0::3]
    r1 = np.linalg.norm(d1, axis=1)
    r2 = np.linalg.norm(d2, axis=1)
    e_bond = 0.5 * SPCE_K_BOND * float(np.sum((r1 - SPCE_R0_NM) ** 2 + (r2 - SPCE_R0_NM) ** 2))
    cos_t = np.clip(np.sum(d1 * d2, axis=1) / (r1 * r2), -1.0, 1.0)
    theta = np.arccos(cos_t)
    e_ang = 0.5 * SPCE_K_ANGLE * float(np.sum((theta - SPCE_THETA0_RAD) ** 2))

    ke = 0.5 * float(np.sum(masses[:, None] * (vel * vel), dtype=np.float64))
    n_atoms = pos.shape[0]
    dof = max(1, 3 * n_atoms - 3)
    temp_k = (2.0 * ke) / (dof * KB_KJ_MOL_K)
    return e_ew + e_lj + e_bond + e_ang + ke, temp_k


def _rescale_velocities_wp(
    vel_wp: wp.array,
    masses: np.ndarray,
    target_temp_k: float,
    device: str,
) -> None:
    """Rescale Warp velocity array to `target_temp_k` while keeping zero COM velocity."""
    vel_np = vel_wp.numpy().astype(np.float64, copy=False)
    total_mass = float(np.sum(masses))
    vel_np -= np.sum(masses[:, None] * vel_np, axis=0, keepdims=True) / total_mass
    ke = 0.5 * float(np.sum(masses[:, None] * (vel_np * vel_np), dtype=np.float64))
    dof = max(1, 3 * masses.shape[0] - 3)
    if ke > 0.0:
        cur_temp_k = (2.0 * ke) / (dof * KB_KJ_MOL_K)
        vel_np *= math.sqrt(target_temp_k / cur_temp_k)
    vel_f32_wp = wp.array(
        np.ascontiguousarray(vel_np, dtype=np.float32),
        dtype=wp.vec3f,
        device=device,
    )
    wp.copy(vel_wp, vel_f32_wp)


def run_benchmark(
    n_molecules: int,
    *,
    warmup_steps: int = 100,
    measured_steps: int = 500,
    rc_nm: float = SPCE_RC_NM,
    tol: float = SPCE_TOL,
    certified: bool = False,
    dt_ps: float = SPCE_DT_PS,
    temp_k: float = SPCE_TEMP_K,
    use_cuda_graph: bool = False,
    device: str = "cuda:0",
    pos0: np.ndarray | None = None,
    vel0: np.ndarray | None = None,
) -> EwaldBenchmarkResult:
    """Run f32 periodic flexible SPC/E water Velocity-Verlet benchmark on `device`."""
    if isinstance(n_molecules, (bool, np.bool_)) or not isinstance(n_molecules, (int, np.integer)) or n_molecules < 1:
        raise ValueError(f"n_molecules must be >= 1, got {n_molecules!r}.")
    n_molecules = int(n_molecules)
    if isinstance(warmup_steps, (bool, np.bool_)) or not isinstance(warmup_steps, (int, np.integer)) or warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps!r}.")
    if isinstance(measured_steps, (bool, np.bool_)) or not isinstance(measured_steps, (int, np.integer)) or measured_steps <= 0:
        raise ValueError(f"measured_steps must be > 0, got {measured_steps!r}.")
    warmup_steps = int(warmup_steps)
    measured_steps = int(measured_steps)
    if isinstance(rc_nm, (bool, np.bool_)) or not math.isfinite(rc_nm) or rc_nm <= 0.0:
        raise ValueError(f"rc_nm must be finite and > 0, got {rc_nm!r}.")
    if isinstance(tol, (bool, np.bool_)) or not math.isfinite(tol) or tol <= 0.0 or (not certified and tol >= 0.5):
        raise ValueError(f"tol must be finite and > 0 (and < 0.5 when heuristic), got {tol!r}.")
    if isinstance(dt_ps, (bool, np.bool_)) or not math.isfinite(dt_ps) or dt_ps <= 0.0:
        raise ValueError(f"dt_ps must be finite and > 0, got {dt_ps!r}.")
    if isinstance(temp_k, (bool, np.bool_)) or not math.isfinite(temp_k) or temp_k <= 0.0:
        raise ValueError(f"temp_k must be finite and > 0, got {temp_k!r}.")

    wp.init()
    is_cuda = wp.get_device(device).is_cuda
    if use_cuda_graph and not is_cuda:
        raise ValueError("use_cuda_graph=True requires a CUDA device.")

    init_pos, init_vel, masses, charges, exclusions, box = make_spce_water(
        n_molecules,
        temp_k=temp_k,
        rc_nm=rc_nm,
    )
    pre_equilibrated = pos0 is not None and vel0 is not None
    if pos0 is not None:
        init_pos = np.asarray(pos0, dtype=np.float64)
    if vel0 is not None:
        init_vel = np.asarray(vel0, dtype=np.float64)
    pos0, vel0 = init_pos, init_vel
    n_atoms = 3 * n_molecules
    alpha, kmax = ewald_choose_parameters(
        box, rc_nm, tol=tol, charges=charges if certified else None, certified=certified
    )

    ew_bufs = EwaldBuffers.from_system(
        charges,
        box,
        alpha,
        rc_nm,
        kmax,
        exclusions=exclusions,
        exc_pbc=False,
        dtype=np.float32,
        device=device,
    )
    ewald_method = "cell_list" if (ew_bufs.grid is not None and n_atoms > 512) else "naive"
    cell_grid_dims = ew_bufs.grid.dims if ew_bufs.grid is not None else (1, 1, 1)

    lj_method, lj_grid = resolve_lj_method(n_molecules, box, rc_nm, method="auto")
    if lj_method == "cell_list" and lj_grid is not None:
        lj_cell_bufs: CellListBuffers | None = CellListBuffers.allocate(
            n_molecules,
            lj_grid.num_cells,
            dtype=np.float32,
            device=device,
        )
    else:
        lj_cell_bufs = None
        lj_grid = None

    pos_wp = wp.array(np.ascontiguousarray(pos0, dtype=np.float32), dtype=wp.vec3f, device=device)
    vel_wp = wp.array(np.ascontiguousarray(vel0, dtype=np.float32), dtype=wp.vec3f, device=device)
    masses_wp = wp.array(np.ascontiguousarray(masses, dtype=np.float32), dtype=wp.float32, device=device)
    pos_o_wp = wp.empty(n_molecules, dtype=wp.vec3f, device=device)
    forces_o_wp = wp.empty(n_molecules, dtype=wp.vec3f, device=device)
    e_lj_wp = wp.empty(1, dtype=wp.float32, device=device)

    extract_o_pos_kernel, add_o_forces_kernel, spce_bonded_forces_kernel = _get_spce_kernels()

    def _eval_forces() -> None:
        ewald_energy_forces_wp(
            pos_wp,
            ew_bufs,
            forces_wp=ew_bufs.forces,
            method=ewald_method,
            compute_energy=False,
            compute_terms=False,
            dtype=np.float32,
            device=device,
        )
        wp.launch(
            extract_o_pos_kernel,
            dim=n_molecules,
            inputs=[pos_wp, pos_o_wp, n_molecules],
            device=device,
        )
        lj_energy_forces_wp(
            pos_o_wp,
            forces_o_wp,
            energy_wp=e_lj_wp,
            box=box,
            epsilon=SPCE_EPS_O_KJ_MOL,
            sigma=SPCE_SIGMA_O_NM,
            rc=rc_nm,
            shifted=True,
            method=lj_method,
            compute_energy=False,
            cell_buffers=lj_cell_bufs,
            grid=lj_grid,
            dtype=np.float32,
            device=device,
        )
        wp.launch(
            add_o_forces_kernel,
            dim=n_molecules,
            inputs=[forces_o_wp, ew_bufs.forces, n_molecules],
            device=device,
        )
        wp.launch(
            spce_bonded_forces_kernel,
            dim=n_molecules,
            inputs=[
                pos_wp,
                ew_bufs.forces,
                wp.float32(SPCE_R0_NM),
                wp.float32(SPCE_K_BOND),
                wp.float32(SPCE_THETA0_RAD),
                wp.float32(SPCE_K_ANGLE),
                n_molecules,
            ],
            device=device,
        )

    def _step() -> None:
        # Keep wrap_positions=False so intramolecular O-H displacements stay unwrapped for bonded forces.
        verlet_step1_wp(
            pos_wp,
            vel_wp,
            ew_bufs.forces,
            masses_wp,
            dt_ps,
            box=box,
            wrap_positions=False,
            dtype=np.float32,
            device=device,
        )
        _eval_forces()
        verlet_step2_wp(
            vel_wp,
            ew_bufs.forces,
            masses_wp,
            dt_ps,
            dtype=np.float32,
            device=device,
        )

    _eval_forces()

    if pre_equilibrated:
        pre_steps = 0
        rem_warmup = warmup_steps
    else:
        pre_steps = warmup_steps // 2
        rescale_stride = max(1, pre_steps // 4) if pre_steps > 0 else 1
        for step_idx in range(1, pre_steps + 1):
            _step()
            if warmup_steps >= 20 and (step_idx % rescale_stride == 0 or step_idx == pre_steps):
                _rescale_velocities_wp(vel_wp, masses, temp_k, device)
        rem_warmup = warmup_steps - pre_steps
    graph = None
    if use_cuda_graph:
        _step()
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as capture:
            _step()
        graph = capture.graph
        for _ in range(max(0, rem_warmup - 1)):
            wp.capture_launch(graph)
    else:
        for _ in range(rem_warmup):
            _step()

    wp.synchronize_device(device)

    pos_init = pos_wp.numpy().astype(np.float64, copy=False)
    vel_init = vel_wp.numpy().astype(np.float64, copy=False)
    e0, temp_initial_k = _total_energy_and_temp_f64(
        pos_init,
        vel_init,
        masses,
        charges,
        exclusions,
        box,
        alpha,
        rc_nm,
        kmax,
        device,
    )
    wp.synchronize_device(device)

    mem_before = int(wp.get_mempool_used_mem_current(device)) if is_cuda else 0
    t0 = time.perf_counter()
    if graph is not None:
        for _ in range(measured_steps):
            wp.capture_launch(graph)
    else:
        for _ in range(measured_steps):
            _step()
    wp.synchronize_device(device)
    elapsed_s = time.perf_counter() - t0
    mem_after = int(wp.get_mempool_used_mem_current(device)) if is_cuda else 0

    mempool_mib = mem_after / (1024.0 * 1024.0)
    mempool_delta_bytes = mem_after - mem_before

    pos_final = pos_wp.numpy().astype(np.float64, copy=False)
    vel_final = vel_wp.numpy().astype(np.float64, copy=False)
    forces_final = ew_bufs.forces.numpy()
    all_finite = bool(
        np.all(np.isfinite(pos_final))
        and np.all(np.isfinite(vel_final))
        and np.all(np.isfinite(forces_final))
    )
    if all_finite:
        efinal, temp_final_k = _total_energy_and_temp_f64(
            pos_final,
            vel_final,
            masses,
            charges,
            exclusions,
            box,
            alpha,
            rc_nm,
            kmax,
            device,
        )
        if math.isfinite(e0) and math.isfinite(efinal):
            if e0 == 0.0:
                rel_drift = 0.0 if efinal == 0.0 else float("inf")
            else:
                rel_drift = abs(efinal - e0) / abs(e0)
        else:
            rel_drift = float("inf")
    else:
        efinal = float("nan")
        temp_final_k = float("nan")
        rel_drift = float("inf")

    steps_per_s = measured_steps / elapsed_s
    ns_per_day = steps_per_s * dt_ps * 86.4
    ms_per_step = (elapsed_s / measured_steps) * 1000.0

    return EwaldBenchmarkResult(
        n_molecules=n_molecules,
        n_atoms=n_atoms,
        box_nm=box,
        cell_grid=cell_grid_dims,
        ewald_method=ewald_method,
        alpha_inv_nm=alpha,
        kmax=kmax,
        n_k=ew_bufs.n_k,
        rc_nm=rc_nm,
        tol=tol,
        dt_ps=dt_ps,
        temp_k=temp_k,
        compute_energy=False,
        compute_terms=False,
        cuda_graph=use_cuda_graph,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        elapsed_s=elapsed_s,
        steps_per_s=steps_per_s,
        ns_per_day=ns_per_day,
        ms_per_step=ms_per_step,
        mempool_mib=mempool_mib,
        mempool_delta_bytes=mempool_delta_bytes,
        e0_kj_mol=e0,
        efinal_kj_mol=efinal,
        rel_energy_drift=rel_drift,
        temp_initial_k=temp_initial_k,
        temp_final_k=temp_final_k,
        all_finite=all_finite,
        device_name=wp.get_device(device).name,
    )


def _format_human(res: EwaldBenchmarkResult) -> str:
    mode = "cuda_graph" if res.cuda_graph else "python_loop"
    box_str = f"({res.box_nm[0]:.4f}, {res.box_nm[1]:.4f}, {res.box_nm[2]:.4f})"
    return (
        f"SPC/E Water M={res.n_molecules:,} ({res.n_atoms:,} atoms) | box_nm={box_str} | "
        f"grid={res.cell_grid} ({res.ewald_method}) | mode={mode}\n"
        f"  ewald:  alpha={res.alpha_inv_nm:.4f} nm^-1, kmax={res.kmax}, n_k={res.n_k:,}, "
        f"rc={res.rc_nm} nm, tol={res.tol:.1e}, dt={res.dt_ps} ps\n"
        f"  perf:   {res.steps_per_s:,.2f} steps/s | {res.ns_per_day:,.2f} ns/day | "
        f"{res.ms_per_step:.4f} ms/step | {res.measured_steps} steps in {res.elapsed_s:.3f} s | "
        f"mempool={res.mempool_mib:.2f} MiB (delta={res.mempool_delta_bytes} B)\n"
        f"  nve:    T={res.temp_initial_k:.1f}->{res.temp_final_k:.1f} K | "
        f"E0={res.e0_kj_mol:.2f} kJ/mol | E_final={res.efinal_kj_mol:.2f} kJ/mol | "
        f"|dE/E0|={res.rel_energy_drift:.3e} | finite={res.all_finite}"
    )


def default_steps_for_molecules(n_molecules: int) -> int:
    if n_molecules <= 1000:
        return 500
    if n_molecules <= 5000:
        return 200
    return 100


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RTX 3090 f32 periodic flexible SPC/E water (Ewald + O-O LJ) benchmark."
    )
    parser.add_argument(
        "--molecules",
        type=int,
        nargs="+",
        default=[750, 4000, 8000],
        help="Water molecule counts to benchmark (default: 750 4000 8000).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Measured Velocity-Verlet steps (default: 500 / 200 / 100 by size).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=100,
        help="Warmup steps before timing and E0 snapshot (default: 100).",
    )
    parser.add_argument(
        "--rc",
        type=float,
        default=SPCE_RC_NM,
        help="Real-space & LJ cutoff in nm (default: 0.9).",
    )
    parser.add_argument(
        "--tol",
        type=float,
        default=SPCE_TOL,
        help="Ewald error tolerance (default: 5e-4).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=SPCE_DT_PS,
        help="Timestep in ps (default: 0.001).",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=SPCE_TEMP_K,
        help="Target equilibration temperature in K (default: 300.0).",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture and replay one Velocity-Verlet step with CUDA Graphs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Warp CUDA device (default: cuda:0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON results.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results: list[EwaldBenchmarkResult] = []
    stream = sys.stderr if args.json else sys.stdout
    with redirect_stdout(stream):
        for n_mol in args.molecules:
            steps = args.steps if args.steps is not None else default_steps_for_molecules(n_mol)
            res = run_benchmark(
                n_mol,
                warmup_steps=args.warmup,
                measured_steps=steps,
                rc_nm=args.rc,
                tol=args.tol,
                dt_ps=args.dt,
                temp_k=args.temp,
                use_cuda_graph=args.cuda_graph,
                device=args.device,
            )
            results.append(res)

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(f"Device: {results[0].device_name} ({args.device})")
        for res in results:
            print(_format_human(res))


if __name__ == "__main__":
    main()
