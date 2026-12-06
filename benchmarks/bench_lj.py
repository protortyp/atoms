"""RTX 3090 f32 periodic cell-list Lennard-Jones Argon throughput benchmark."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import warp as wp

from atoms.integrator import VerletBuffers, verlet_step1_wp, verlet_step2_wp, verlet_step_wp
from atoms.lj import lj_energy_forces, lj_energy_forces_wp
from atoms.neighbor_list import (
    VerletNeighborList,
    build_verlet_neighbor_list_wp,
    check_verlet_displacement_wp,
    default_delta_round,
    launch_displacement_check_wp,
)
from atoms.pbc import compute_cell_grid

# Argon LJ parameters in AMBER/GROMACS native units (nm, kJ/mol, Da, ps).
ARGON_SIGMA_NM = 0.3405
ARGON_EPSILON_KJ_MOL = 0.996
ARGON_MASS_DA = 39.948
ARGON_RHO_STAR = 0.844
ARGON_TEMP_K = 94.4
ARGON_RC_NM = 2.5 * ARGON_SIGMA_NM  # 0.85125 nm
ARGON_DT_PS = 0.002  # 2 fs
KB_KJ_MOL_K = 8.31446261815324e-3

_EXACT_FCC_CELLS: dict[int, tuple[int, int, int]] = {
    100_000: (25, 25, 40),
    1_000_000: (50, 50, 100),
}


@dataclass(frozen=True)
class BenchmarkResult:
    """Measured GPU throughput and NVE endpoint conservation for one system size."""

    n_atoms: int
    fcc_cells: tuple[int, int, int]
    box_nm: tuple[float, float, float]
    cell_grid: tuple[int, int, int]
    rho_star: float
    sigma_nm: float
    epsilon_kj_mol: float
    mass_da: float
    rc_nm: float
    dt_ps: float
    shifted: bool
    compute_energy: bool
    cuda_graph: bool
    warmup_steps: int
    measured_steps: int
    elapsed_s: float
    steps_per_s: float
    ns_per_day: float
    ms_per_step: float
    mempool_mib: float
    e0_kj_mol: float
    efinal_kj_mol: float
    rel_energy_drift: float
    all_finite: bool
    device_name: str
    method: str = "cell_list"
    r_skin_nm: float | None = None
    delta_round_nm: float | None = None
    rebuild_count: int = 0
    resize_count: int = 0
    mean_neighbors: float = 0.0
    rebuild_ms_total: float = 0.0
    cert_check_ms_per_step: float = 0.0


def _resolve_fcc_cells(n_atoms: int) -> tuple[int, int, int]:
    if n_atoms <= 0:
        raise ValueError(f"n_atoms must be > 0, got {n_atoms}.")
    if n_atoms in _EXACT_FCC_CELLS:
        return _EXACT_FCC_CELLS[n_atoms]
    n_cells_min = math.ceil(n_atoms / 4)
    side = math.ceil(n_cells_min ** (1.0 / 3.0))
    return (side, side, side)


def make_fcc_argon(
    n_atoms: int,
    *,
    rho_star: float = ARGON_RHO_STAR,
    sigma_nm: float = ARGON_SIGMA_NM,
    mass_da: float = ARGON_MASS_DA,
    temp_k: float = ARGON_TEMP_K,
    seed: int = 20261123,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], tuple[int, int, int]]:
    """Build an FCC Argon configuration with zero-COM Maxwell-Boltzmann velocities."""
    nx, ny, nz = _resolve_fcc_cells(n_atoms)
    total_sites = 4 * nx * ny * nz
    a = sigma_nm * (4.0 / rho_star) ** (1.0 / 3.0)
    if total_sites == n_atoms:
        box = (nx * a, ny * a, nz * a)
    else:
        # Scale cubic box to match target reduced density when slicing partial FCC occupancy.
        vol = n_atoms * (sigma_nm**3) / rho_star
        scale = (vol / (nx * ny * nz * a**3)) ** (1.0 / 3.0)
        a *= scale
        box = (nx * a, ny * a, nz * a)

    ix = np.arange(nx, dtype=np.float64)
    iy = np.arange(ny, dtype=np.float64)
    iz = np.arange(nz, dtype=np.float64)
    gx, gy, gz = np.meshgrid(ix, iy, iz, indexing="ij")
    origins = np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=1)
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    pos = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 3) * a
    pos = np.ascontiguousarray(pos[:n_atoms], dtype=np.float64)

    rng = np.random.default_rng(seed)
    v_sigma = math.sqrt(KB_KJ_MOL_K * temp_k / mass_da)
    vel = rng.normal(loc=0.0, scale=v_sigma, size=(n_atoms, 3)).astype(np.float64)
    vel -= np.mean(vel, axis=0, keepdims=True)
    return pos, vel, box, (nx, ny, nz)


def equilibrate_liquid_argon(
    n_atoms: int,
    *,
    temp_k: float = ARGON_TEMP_K,
    melt_temp_k: float = 220.0,
    melt_steps: int = 400,
    cool_steps: int = 1000,
    settle_steps: int = 600,
    dt_ps: float = ARGON_DT_PS,
    seed: int = 20261123,
    device: str = "cuda:0",
    np_dtype: Any = np.float32,
) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float], tuple[int, int, int], float]:
    """Melt FCC Argon and equilibrate into a true liquid state at `temp_k` (default 94.4 K).

    Returns `(pos, vel, box, fcc_cells, settled_temp_k)` in `float64`.
    """
    wp.init()
    pos0, vel0, box, fcc_cells = make_fcc_argon(n_atoms, temp_k=melt_temp_k, seed=seed)
    r_skin = 0.35 * ARGON_SIGMA_NM
    delta_val = default_delta_round(np_dtype)
    bufs = VerletBuffers.from_numpy(
        pos0,
        vel0,
        forces=None,
        masses=ARGON_MASS_DA,
        box=box,
        rc=ARGON_RC_NM,
        r_skin=r_skin,
        delta_round=delta_val,
        dtype=np_dtype,
        device=device,
    )
    nl = lj_energy_forces_wp(
        bufs.pos,
        bufs.forces,
        energy_wp=bufs.energy,
        box=box,
        epsilon=ARGON_EPSILON_KJ_MOL,
        sigma=ARGON_SIGMA_NM,
        rc=ARGON_RC_NM,
        shifted=True,
        method="verlet",
        compute_energy=False,
        r_skin=r_skin,
        delta_round=delta_val,
        neighbor_buffers=bufs.neighbor_buffers,
        dtype=np_dtype,
        device=device,
    )  # type: ignore[assignment]
    lj_params: dict[str, float | bool] = {
        "epsilon": ARGON_EPSILON_KJ_MOL,
        "sigma": ARGON_SIGMA_NM,
        "rc": ARGON_RC_NM,
        "shifted": True,
    }
    dof = max(1, 3 * n_atoms - 3)
    vec_t = wp.vec3d if np_dtype == np.float64 else wp.vec3f

    def _rescale_vel(target_t: float) -> float:
        wp.synchronize_device(device)
        v_np = bufs.vel.numpy().astype(np.float64)
        v_np -= np.mean(v_np, axis=0, keepdims=True)
        ke = 0.5 * ARGON_MASS_DA * float(np.sum(v_np * v_np, dtype=np.float64))
        cur_t = (2.0 * ke) / (dof * KB_KJ_MOL_K)
        if cur_t > 0.0:
            v_np *= math.sqrt(target_t / cur_t)
        wp.copy(bufs.vel, wp.array(np.ascontiguousarray(v_np, dtype=np_dtype), dtype=vec_t, device=device))
        return cur_t

    def _step() -> None:
        nonlocal nl
        nl = verlet_step_wp(
            bufs.pos,
            bufs.vel,
            bufs.forces,
            bufs.masses,
            dt_ps,
            box=box,
            wrap_positions=True,
            lj=lj_params,
            energy_wp=bufs.energy,
            compute_energy=False,
            method="verlet",
            r_skin=r_skin,
            delta_round=delta_val,
            neighbor_buffers=nl.buffers,
            neighbor_list=nl,
            dtype=np_dtype,
            device=device,
        )  # type: ignore[assignment]

    # Phase 1: melt FCC crystal at melt_temp_k (220 K) so lattice order dissolves.
    for s in range(1, melt_steps + 1):
        _step()
        if s % 25 == 0:
            _rescale_vel(melt_temp_k)
    # Phase 2: cool and equilibrate to target liquid temperature (94.4 K, T* = 0.788).
    _rescale_vel(temp_k)
    for s in range(1, cool_steps + 1):
        _step()
        if s % 25 == 0:
            _rescale_vel(temp_k)
    # Phase 3: free NVE settling with one final gentle kinetic rescale if needed.
    t_samples: list[float] = []
    for s in range(1, settle_steps + 1):
        _step()
        if s % 50 == 0:
            wp.synchronize_device(device)
            v_np = bufs.vel.numpy().astype(np.float64)
            ke = 0.5 * ARGON_MASS_DA * float(np.sum(v_np * v_np, dtype=np.float64))
            t_samples.append((2.0 * ke) / (dof * KB_KJ_MOL_K))
        if s == settle_steps // 2 and t_samples:
            t_mid = float(np.mean(t_samples))
            if abs(t_mid - temp_k) > 2.0:
                _rescale_vel(temp_k)
                t_samples.clear()
    wp.synchronize_device(device)
    pos_eq = bufs.pos.numpy().astype(np.float64)
    vel_eq = bufs.vel.numpy().astype(np.float64)
    vel_eq -= np.mean(vel_eq, axis=0, keepdims=True)
    settled_t = float(np.mean(t_samples)) if t_samples else temp_k
    return pos_eq, vel_eq, box, fcc_cells, settled_t


def _total_energy_f64(
    pos: np.ndarray,
    vel: np.ndarray,
    box: tuple[float, float, float],
    device: str,
    *,
    method: str = "cell_list",
) -> float:
    """Evaluate total energy in f64 to avoid 1M-atom f32 atomic_add quantization bias."""
    pe = lj_energy_forces(
        pos,
        box=box,
        epsilon=ARGON_EPSILON_KJ_MOL,
        sigma=ARGON_SIGMA_NM,
        rc=ARGON_RC_NM,
        shifted=True,
        method=method,
        dtype=np.float64,
        device=device,
    ).energy
    ke = 0.5 * ARGON_MASS_DA * float(np.sum(vel * vel, dtype=np.float64))
    return pe + ke


def run_benchmark(
    n_atoms: int,
    *,
    warmup_steps: int,
    measured_steps: int,
    use_cuda_graph: bool,
    device: str,
    dt_ps: float = ARGON_DT_PS,
    method: str = "cell_list",
    r_skin_nm: float = 0.35 * ARGON_SIGMA_NM,
    delta_round_nm: float | None = None,
    pos0: np.ndarray | None = None,
    vel0: np.ndarray | None = None,
    box: tuple[float, float, float] | None = None,
    fcc_cells: tuple[int, int, int] | None = None,
) -> BenchmarkResult:
    """Run f32 periodic LJ Argon MD throughput benchmark (`cell_list` or `verlet`) on `device`."""
    if isinstance(n_atoms, (bool, np.bool_)) or n_atoms <= 0:
        raise ValueError(f"n_atoms must be > 0, got {n_atoms!r}.")
    if isinstance(warmup_steps, (bool, np.bool_)) or warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps!r}.")
    if isinstance(measured_steps, (bool, np.bool_)) or measured_steps <= 0:
        raise ValueError(f"measured_steps must be > 0, got {measured_steps!r}.")
    if isinstance(dt_ps, (bool, np.bool_)) or not math.isfinite(dt_ps) or dt_ps <= 0.0:
        raise ValueError(f"dt_ps must be finite and > 0, got {dt_ps!r}.")
    if method not in ("cell_list", "verlet"):
        raise ValueError(f"method must be 'cell_list' or 'verlet', got {method!r}.")

    wp.init()
    if pos0 is None or vel0 is None or box is None:
        pos0, vel0, box, fcc_cells = make_fcc_argon(n_atoms)
    elif fcc_cells is None:
        fcc_cells = _resolve_fcc_cells(n_atoms)
    delta_val = (
        default_delta_round(np.float32) if delta_round_nm is None else float(delta_round_nm)
    )
    if method == "verlet":
        r_grid = ARGON_RC_NM + r_skin_nm + delta_val
        try:
            grid = compute_cell_grid(box, r_grid)
            lj_method = "verlet"
            cell_grid_dims = grid.dims
        except ValueError:
            grid = None
            lj_method = "verlet"
            cell_grid_dims = (1, 1, 1)
        eval_method = "cell_list" if grid is not None else "naive"
        e0 = _total_energy_f64(pos0, vel0, box, device, method=eval_method)
        bufs = VerletBuffers.from_numpy(
            pos0,
            vel0,
            forces=None,
            masses=ARGON_MASS_DA,
            box=box,
            rc=ARGON_RC_NM,
            r_skin=r_skin_nm,
            delta_round=delta_val,
            dtype=np.float32,
            device=device,
        )
    else:
        try:
            grid = compute_cell_grid(box, ARGON_RC_NM)
            lj_method = "cell_list"
            rc_bufs: float | None = ARGON_RC_NM
            cell_grid_dims = grid.dims
        except ValueError:
            # Boxes with L_k < 3 * rc (N <= 356 at Argon density) cannot form a 3x3x3 cell grid.
            grid = None
            lj_method = "naive"
            rc_bufs = None
            cell_grid_dims = (1, 1, 1)
        eval_method = lj_method
        e0 = _total_energy_f64(pos0, vel0, box, device, method=eval_method)
        bufs = VerletBuffers.from_numpy(
            pos0,
            vel0,
            forces=None,
            masses=ARGON_MASS_DA,
            box=box,
            rc=rc_bufs,
            dtype=np.float32,
            device=device,
        )

    lj_params: dict[str, float | bool] = {
        "epsilon": ARGON_EPSILON_KJ_MOL,
        "sigma": ARGON_SIGMA_NM,
        "rc": ARGON_RC_NM,
        "shifted": True,
    }

    nl: VerletNeighborList | None = None
    if lj_method == "verlet":
        nl = lj_energy_forces_wp(
            bufs.pos,
            bufs.forces,
            energy_wp=bufs.energy,
            box=box,
            epsilon=ARGON_EPSILON_KJ_MOL,
            sigma=ARGON_SIGMA_NM,
            rc=ARGON_RC_NM,
            shifted=True,
            method="verlet",
            compute_energy=False,
            r_skin=r_skin_nm,
            delta_round=delta_val,
            neighbor_buffers=bufs.neighbor_buffers,
            dtype=np.float32,
            device=device,
        )  # type: ignore[assignment]
        assert nl is not None
    else:
        # Initial f32 force evaluation and one eager step compile kernels before optional graph capture.
        lj_energy_forces_wp(
            bufs.pos,
            bufs.forces,
            energy_wp=bufs.energy,
            box=box,
            epsilon=ARGON_EPSILON_KJ_MOL,
            sigma=ARGON_SIGMA_NM,
            rc=ARGON_RC_NM,
            shifted=True,
            method=lj_method,
            compute_energy=False,
            cell_buffers=bufs.cell_buffers,
            grid=grid,
            dtype=np.float32,
            device=device,
        )

    def _step_cell() -> None:
        verlet_step_wp(
            bufs.pos,
            bufs.vel,
            bufs.forces,
            bufs.masses,
            dt_ps,
            box=box,
            wrap_positions=True,
            lj=lj_params,
            energy_wp=bufs.energy,
            compute_energy=False,
            method=lj_method,
            cell_buffers=bufs.cell_buffers,
            grid=grid,
            dtype=np.float32,
            device=device,
        )

    rebuild_ms_total = 0.0
    cert_check_ms_per_step = 0.0
    measured_rebuilds = 0
    initial_resizes = nl.resize_count if nl is not None else 0

    if lj_method == "verlet":
        assert nl is not None
        is_cuda = wp.get_device(device).is_cuda

        def _read_needs_rebuild(active_nl: VerletNeighborList) -> int:
            if active_nl.buffers.needs_rebuild_host is not None:
                wp.synchronize_stream(wp.get_stream(device))
                return int(active_nl.buffers.needs_rebuild_host.numpy()[0])
            return int(active_nl.needs_rebuild.numpy()[0])

        def _capture_force_step2(active_nl: VerletNeighborList) -> Any:
            with wp.ScopedCapture(device=device) as cap_fs:
                lj_energy_forces_wp(
                    bufs.pos,
                    bufs.forces,
                    energy_wp=bufs.energy,
                    box=box,
                    epsilon=ARGON_EPSILON_KJ_MOL,
                    sigma=ARGON_SIGMA_NM,
                    rc=ARGON_RC_NM,
                    shifted=True,
                    method="verlet",
                    compute_energy=False,
                    r_skin=r_skin_nm,
                    delta_round=delta_val,
                    neighbor_list=active_nl,
                    check_displacement=False,
                    dtype=np.float32,
                    device=device,
                )
                verlet_step2_wp(
                    bufs.vel, bufs.forces, bufs.masses, dt_ps, dtype=np.float32, device=device
                )
            return cap_fs.graph

        if use_cuda_graph:
            # Eager step compiles all Verlet/displacement kernels prior to capture.
            nl = verlet_step_wp(
                bufs.pos,
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt_ps,
                box=box,
                wrap_positions=True,
                lj=lj_params,
                energy_wp=bufs.energy,
                compute_energy=False,
                method="verlet",
                r_skin=r_skin_nm,
                delta_round=delta_val,
                neighbor_buffers=bufs.neighbor_buffers,
                neighbor_list=nl,
                dtype=np.float32,
                device=device,
            )  # type: ignore[assignment]
            assert nl is not None
            wp.synchronize_device(device)
            with wp.ScopedCapture(device=device) as cap_s1:
                verlet_step1_wp(
                    bufs.pos,
                    bufs.vel,
                    bufs.forces,
                    bufs.masses,
                    dt_ps,
                    box=box,
                    wrap_positions=True,
                    dtype=np.float32,
                    device=device,
                )
                launch_displacement_check_wp(bufs.pos, nl)
                if nl.buffers.needs_rebuild_host is not None:
                    wp.copy(nl.buffers.needs_rebuild_host, nl.needs_rebuild, count=1)
            graph_s1 = cap_s1.graph
            graph_fs = _capture_force_step2(nl)

            def _run_verlet_graph_step(record_rebuild: bool) -> None:
                nonlocal nl, graph_fs, rebuild_ms_total
                assert nl is not None
                wp.capture_launch(graph_s1)
                if _read_needs_rebuild(nl) != 0:
                    t_rb0 = time.perf_counter()
                    prev_resize = nl.resize_count
                    nl = build_verlet_neighbor_list_wp(
                        bufs.pos,
                        box,
                        ARGON_RC_NM,
                        r_skin_nm,
                        delta_round=delta_val,
                        buffers=nl.buffers,
                        dtype=np.float32,
                        device=device,
                    )
                    if nl.resize_count != prev_resize:
                        graph_fs = _capture_force_step2(nl)
                    if record_rebuild:
                        rebuild_ms_total += (time.perf_counter() - t_rb0) * 1000.0
                wp.capture_launch(graph_fs)

            for _ in range(max(0, warmup_steps - 1)):
                _run_verlet_graph_step(record_rebuild=False)

            wp.synchronize_device(device)
            rb_before = nl.rebuild_count
            t0 = time.perf_counter()
            for _ in range(measured_steps):
                _run_verlet_graph_step(record_rebuild=True)
            wp.synchronize_device(device)
            elapsed_s = time.perf_counter() - t0
            measured_rebuilds = nl.rebuild_count - rb_before
        else:
            for _ in range(warmup_steps):
                nl = verlet_step_wp(
                    bufs.pos,
                    bufs.vel,
                    bufs.forces,
                    bufs.masses,
                    dt_ps,
                    box=box,
                    wrap_positions=True,
                    lj=lj_params,
                    energy_wp=bufs.energy,
                    compute_energy=False,
                    method="verlet",
                    r_skin=r_skin_nm,
                    delta_round=delta_val,
                    neighbor_buffers=bufs.neighbor_buffers,
                    neighbor_list=nl,
                    dtype=np.float32,
                    device=device,
                )  # type: ignore[assignment]
            assert nl is not None
            wp.synchronize_device(device)
            rb_before = nl.rebuild_count
            t0 = time.perf_counter()
            for _ in range(measured_steps):
                prev_rb = nl.rebuild_count
                t_step0 = time.perf_counter()
                nl = verlet_step_wp(
                    bufs.pos,
                    bufs.vel,
                    bufs.forces,
                    bufs.masses,
                    dt_ps,
                    box=box,
                    wrap_positions=True,
                    lj=lj_params,
                    energy_wp=bufs.energy,
                    compute_energy=False,
                    method="verlet",
                    r_skin=r_skin_nm,
                    delta_round=delta_val,
                    neighbor_buffers=bufs.neighbor_buffers,
                    neighbor_list=nl,
                    dtype=np.float32,
                    device=device,
                )  # type: ignore[assignment]
                assert nl is not None
                if nl.rebuild_count > prev_rb:
                    if is_cuda:
                        wp.synchronize_device(device)
                    rebuild_ms_total += (time.perf_counter() - t_step0) * 1000.0
            wp.synchronize_device(device)
            elapsed_s = time.perf_counter() - t0
            measured_rebuilds = nl.rebuild_count - rb_before

        # Certificate-check microbenchmark (displacement kernel + pinned 4B flag sync).
        n_cert_probe = 100
        wp.synchronize_device(device)
        t_c0 = time.perf_counter()
        for _ in range(n_cert_probe):
            check_verlet_displacement_wp(bufs.pos, nl, criterion="max_disp")
        wp.synchronize_device(device)
        cert_check_ms_per_step = ((time.perf_counter() - t_c0) * 1000.0) / n_cert_probe
    else:
        graph = None
        if use_cuda_graph:
            _step_cell()
            wp.synchronize_device(device)
            with wp.ScopedCapture(device=device) as capture:
                _step_cell()
            graph = capture.graph
            warmup_remaining = max(0, warmup_steps - 1)
            for _ in range(warmup_remaining):
                wp.capture_launch(graph)
        else:
            for _ in range(warmup_steps):
                _step_cell()

        wp.synchronize_device(device)
        t0 = time.perf_counter()
        if graph is not None:
            for _ in range(measured_steps):
                wp.capture_launch(graph)
        else:
            for _ in range(measured_steps):
                _step_cell()
        wp.synchronize_device(device)
        elapsed_s = time.perf_counter() - t0

    mempool_mib = (
        wp.get_mempool_used_mem_current(device) / (1024.0 * 1024.0)
        if wp.get_device(device).is_cuda
        else 0.0
    )

    pos_final = bufs.pos.numpy().astype(np.float64, copy=False)
    vel_final = bufs.vel.numpy().astype(np.float64, copy=False)
    forces_final = bufs.forces.numpy()
    all_finite = bool(
        np.all(np.isfinite(pos_final))
        and np.all(np.isfinite(vel_final))
        and np.all(np.isfinite(forces_final))
    )
    efinal = (
        _total_energy_f64(pos_final, vel_final, box, device, method=eval_method)
        if all_finite
        else float("nan")
    )
    if all_finite and math.isfinite(e0) and math.isfinite(efinal):
        if e0 == 0.0:
            rel_drift = 0.0 if efinal == 0.0 else float("inf")
        else:
            rel_drift = abs(efinal - e0) / abs(e0)
    else:
        rel_drift = float("inf")

    steps_per_s = measured_steps / elapsed_s
    ns_per_day = steps_per_s * dt_ps * 86.4
    ms_per_step = (elapsed_s / measured_steps) * 1000.0
    actual_rho_star = (n_atoms / (box[0] * box[1] * box[2])) * (ARGON_SIGMA_NM**3)

    return BenchmarkResult(
        n_atoms=n_atoms,
        fcc_cells=fcc_cells,
        box_nm=box,
        cell_grid=cell_grid_dims,
        rho_star=actual_rho_star,
        sigma_nm=ARGON_SIGMA_NM,
        epsilon_kj_mol=ARGON_EPSILON_KJ_MOL,
        mass_da=ARGON_MASS_DA,
        rc_nm=ARGON_RC_NM,
        dt_ps=dt_ps,
        shifted=True,
        compute_energy=False,
        cuda_graph=use_cuda_graph,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        elapsed_s=elapsed_s,
        steps_per_s=steps_per_s,
        ns_per_day=ns_per_day,
        ms_per_step=ms_per_step,
        mempool_mib=mempool_mib,
        e0_kj_mol=e0,
        efinal_kj_mol=efinal,
        rel_energy_drift=rel_drift,
        all_finite=all_finite,
        device_name=wp.get_device(device).name,
        method=lj_method,
        r_skin_nm=r_skin_nm if lj_method == "verlet" else None,
        delta_round_nm=delta_val if lj_method == "verlet" else None,
        rebuild_count=measured_rebuilds,
        resize_count=(nl.resize_count - initial_resizes) if nl is not None else 0,
        mean_neighbors=nl.mean_neighbors() if nl is not None else 0.0,
        rebuild_ms_total=rebuild_ms_total,
        cert_check_ms_per_step=cert_check_ms_per_step,
    )


def run_certification_overhead_ablation(
    n_atoms: int,
    *,
    warmup_steps: int = 100,
    measured_steps: int = 1000,
    dt_ps: float = ARGON_DT_PS,
    r_skin_sigma: float = 0.35,
    n_trials: int = 5,
    device: str = "cuda:0",
    seed: int = 20261124,
    pos0: np.ndarray | None = None,
    vel0: np.ndarray | None = None,
    box: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """Quantify runtime cost of certified Verlet NL vs exact-matched uncertified Verlet NL.

    Compares three f32 CUDA-graph configurations on the identical liquid 94.4 K LJ Argon state:
    1. `certified`: per-step `check_displacement_kernel` + pinned 4B `needs_rebuild` sync +
       rebuild-time `compute_max_abs_coord_wp`, `certified_delta_round`, and `overflow_flag` guard.
    2. `uncertified_fixed`: conventional uncertified GPU Verlet rebuilds triggered at the EXACT
       same step indices as `certified` (so `uncertified_rebuilds == rebuild_count`), with zero
       per-step displacement check, zero host sync, and no `max_abs_coord`/overflow readback.
       Post-run checks verify `all_finite`, `overflow_flag == 0`, and matched `rel_energy_drift`.
    3. `uncertified_no_rebuild`: steady-state fused step graph with zero rebuilds (isolates
       per-step sync/check cost vs rebuild amortization).
    """
    wp.init()
    from atoms.neighbor_list import get_neighbor_list_kernels
    from atoms.pbc import build_cell_list_wp

    r_skin_nm = float(r_skin_sigma) * ARGON_SIGMA_NM
    delta_val = default_delta_round(np.float32)
    if pos0 is None or vel0 is None or box is None:
        pos0, vel0, box, _, eq_temp_k = equilibrate_liquid_argon(
            n_atoms, temp_k=ARGON_TEMP_K, dt_ps=dt_ps, seed=seed, device=device
        )
    else:
        dof = max(1, 3 * n_atoms - 3)
        ke0 = 0.5 * ARGON_MASS_DA * float(np.sum(vel0 * vel0, dtype=np.float64))
        eq_temp_k = (2.0 * ke0) / (dof * KB_KJ_MOL_K)

    e0_f64 = _total_energy_f64(pos0, vel0, box, device, method="cell_list")
    kernels = get_neighbor_list_kernels(np.float32)
    lx_f, ly_f, lz_f = (float(np.float32(c)) for c in box)
    inv_lx, inv_ly, inv_lz = 1.0 / lx_f, 1.0 / ly_f, 1.0 / lz_f
    r_list2 = float((ARGON_RC_NM + r_skin_nm) ** 2)

    cert_sps_list: list[float] = []
    cert_mps_list: list[float] = []
    cert_drift_list: list[float] = []
    cert_rebuilds_list: list[int] = []
    cert_check_ms_list: list[float] = []

    uncert_sps_list: list[float] = []
    uncert_mps_list: list[float] = []
    uncert_drift_list: list[float] = []
    uncert_rebuilds_list: list[int] = []
    uncert_overflow_max = 0
    uncert_all_finite = True

    noreb_sps_list: list[float] = []
    noreb_mps_list: list[float] = []
    overhead_ms_list: list[float] = []
    overhead_pct_list: list[float] = []

    for _trial in range(max(1, int(n_trials))):
        # --- 1. Certified Verlet NL (CUDA graphs, recording exact rebuild step indices) ---
        bufs_c = VerletBuffers.from_numpy(
            pos0,
            vel0,
            forces=None,
            masses=ARGON_MASS_DA,
            box=box,
            rc=ARGON_RC_NM,
            r_skin=r_skin_nm,
            delta_round=delta_val,
            dtype=np.float32,
            device=device,
        )
        nl_c = lj_energy_forces_wp(
            bufs_c.pos,
            bufs_c.forces,
            energy_wp=bufs_c.energy,
            box=box,
            epsilon=ARGON_EPSILON_KJ_MOL,
            sigma=ARGON_SIGMA_NM,
            rc=ARGON_RC_NM,
            shifted=True,
            method="verlet",
            compute_energy=False,
            r_skin=r_skin_nm,
            delta_round=delta_val,
            neighbor_buffers=bufs_c.neighbor_buffers,
            dtype=np.float32,
            device=device,
        )
        assert isinstance(nl_c, VerletNeighborList)

        def _read_rb(active_nl: VerletNeighborList) -> int:
            if active_nl.buffers.needs_rebuild_host is not None:
                wp.synchronize_stream(wp.get_stream(device))
                return int(active_nl.buffers.needs_rebuild_host.numpy()[0])
            return int(active_nl.needs_rebuild.numpy()[0])

        def _cap_fs(active_nl: VerletNeighborList, b_c: VerletBuffers = bufs_c) -> Any:
            with wp.ScopedCapture(device=device) as cap:
                lj_energy_forces_wp(
                    b_c.pos,
                    b_c.forces,
                    energy_wp=b_c.energy,
                    box=box,
                    epsilon=ARGON_EPSILON_KJ_MOL,
                    sigma=ARGON_SIGMA_NM,
                    rc=ARGON_RC_NM,
                    shifted=True,
                    method="verlet",
                    compute_energy=False,
                    r_skin=r_skin_nm,
                    delta_round=delta_val,
                    neighbor_list=active_nl,
                    check_displacement=False,
                    dtype=np.float32,
                    device=device,
                )
                verlet_step2_wp(
                    b_c.vel, b_c.forces, b_c.masses, dt_ps, dtype=np.float32, device=device
                )
            return cap.graph

        # Eager compile before graph capture.
        verlet_step1_wp(
            bufs_c.pos,
            bufs_c.vel,
            bufs_c.forces,
            bufs_c.masses,
            dt_ps,
            box=box,
            wrap_positions=True,
            dtype=np.float32,
            device=device,
        )
        launch_displacement_check_wp(bufs_c.pos, nl_c)
        lj_energy_forces_wp(
            bufs_c.pos,
            bufs_c.forces,
            energy_wp=bufs_c.energy,
            box=box,
            epsilon=ARGON_EPSILON_KJ_MOL,
            sigma=ARGON_SIGMA_NM,
            rc=ARGON_RC_NM,
            shifted=True,
            method="verlet",
            compute_energy=False,
            r_skin=r_skin_nm,
            delta_round=delta_val,
            neighbor_list=nl_c,
            check_displacement=False,
            dtype=np.float32,
            device=device,
        )
        verlet_step2_wp(bufs_c.vel, bufs_c.forces, bufs_c.masses, dt_ps, dtype=np.float32, device=device)
        wp.synchronize_device(device)

        with wp.ScopedCapture(device=device) as cap_s1:
            verlet_step1_wp(
                bufs_c.pos,
                bufs_c.vel,
                bufs_c.forces,
                bufs_c.masses,
                dt_ps,
                box=box,
                wrap_positions=True,
                dtype=np.float32,
                device=device,
            )
            launch_displacement_check_wp(bufs_c.pos, nl_c)
            if nl_c.buffers.needs_rebuild_host is not None:
                wp.copy(nl_c.buffers.needs_rebuild_host, nl_c.needs_rebuild, count=1)
        graph_s1 = cap_s1.graph
        graph_fs = _cap_fs(nl_c)

        warmup_rebuild_steps: set[int] = set()
        for s_idx in range(1, max(1, warmup_steps)):
            wp.capture_launch(graph_s1)
            if _read_rb(nl_c) != 0:
                warmup_rebuild_steps.add(s_idx)
                prev_rs = nl_c.resize_count
                nl_c = build_verlet_neighbor_list_wp(
                    bufs_c.pos,
                    box,
                    ARGON_RC_NM,
                    r_skin_nm,
                    delta_round=delta_val,
                    buffers=nl_c.buffers,
                    dtype=np.float32,
                    device=device,
                )
                if nl_c.resize_count != prev_rs:
                    graph_fs = _cap_fs(nl_c)
            wp.capture_launch(graph_fs)

        wp.synchronize_device(device)
        measured_rebuild_steps: set[int] = set()
        t_c0 = time.perf_counter()
        for s_idx in range(1, measured_steps + 1):
            wp.capture_launch(graph_s1)
            if _read_rb(nl_c) != 0:
                measured_rebuild_steps.add(s_idx)
                prev_rs = nl_c.resize_count
                nl_c = build_verlet_neighbor_list_wp(
                    bufs_c.pos,
                    box,
                    ARGON_RC_NM,
                    r_skin_nm,
                    delta_round=delta_val,
                    buffers=nl_c.buffers,
                    dtype=np.float32,
                    device=device,
                )
                if nl_c.resize_count != prev_rs:
                    graph_fs = _cap_fs(nl_c)
            wp.capture_launch(graph_fs)
        wp.synchronize_device(device)
        el_c = time.perf_counter() - t_c0
        sps_c = measured_steps / el_c
        mps_c = (el_c / measured_steps) * 1000.0
        ef_c = _total_energy_f64(
            bufs_c.pos.numpy().astype(np.float64),
            bufs_c.vel.numpy().astype(np.float64),
            box,
            device,
            method="cell_list",
        )
        drift_c = abs(ef_c - e0_f64) / abs(e0_f64)

        # Microbenchmark per-step displacement check + 4B pinned sync in isolation.
        n_probe = 100
        wp.synchronize_device(device)
        t_p0 = time.perf_counter()
        for _ in range(n_probe):
            check_verlet_displacement_wp(bufs_c.pos, nl_c, criterion="max_disp")
        wp.synchronize_device(device)
        check_ms = ((time.perf_counter() - t_p0) * 1000.0) / n_probe

        # --- 2. Uncertified conventional Verlet NL with EXACT matched rebuild step schedule ---
        bufs_u = VerletBuffers.from_numpy(
            pos0,
            vel0,
            forces=None,
            masses=ARGON_MASS_DA,
            box=box,
            rc=ARGON_RC_NM,
            r_skin=r_skin_nm,
            delta_round=delta_val,
            dtype=np.float32,
            device=device,
        )
        nl_u = lj_energy_forces_wp(
            bufs_u.pos,
            bufs_u.forces,
            energy_wp=bufs_u.energy,
            box=box,
            epsilon=ARGON_EPSILON_KJ_MOL,
            sigma=ARGON_SIGMA_NM,
            rc=ARGON_RC_NM,
            shifted=True,
            method="verlet",
            compute_energy=False,
            r_skin=r_skin_nm,
            delta_round=delta_val,
            neighbor_buffers=bufs_u.neighbor_buffers,
            dtype=np.float32,
            device=device,
        )
        assert isinstance(nl_u, VerletNeighborList)
        assert nl_u.grid is not None
        r_grid = ARGON_RC_NM + r_skin_nm + nl_u.delta_round

        def _raw_uncertified_rebuild(
            b_u: VerletBuffers = bufs_u, n_u: VerletNeighborList = nl_u, rg: float = r_grid
        ) -> None:
            assert n_u.grid is not None
            cl = build_cell_list_wp(
                b_u.pos,
                n_u.grid.box,
                rg,
                buffers=n_u.buffers.cell_buffers,
                grid=n_u.grid,
                requires_grad=False,
                dtype=np.float32,
                device=device,
            )
            wp.launch(
                kernels.build_cell_nl_kernel,
                dim=n_atoms,
                inputs=[
                    cl.sorted_pos,
                    cl.sorted_keys,
                    cl.sorted_atom_ids,
                    cl.cell_starts,
                    cl.cell_ends,
                    n_u.buffers.counts,
                    n_u.buffers.neighbors,
                    n_u.buffers.overflow_flag,
                    n_u.buffers.max_observed_count,
                    wp.float32(r_list2),
                    wp.float32(lx_f),
                    wp.float32(ly_f),
                    wp.float32(lz_f),
                    wp.float32(inv_lx),
                    wp.float32(inv_ly),
                    wp.float32(inv_lz),
                    int(n_u.grid.nx),
                    int(n_u.grid.ny),
                    int(n_u.grid.nz),
                    int(n_u.buffers.max_neighbors),
                    int(n_atoms),
                ],
                device=device,
            )

        def _fused_step(b_u: VerletBuffers = bufs_u, n_u: VerletNeighborList = nl_u) -> None:
            verlet_step1_wp(
                b_u.pos,
                b_u.vel,
                b_u.forces,
                b_u.masses,
                dt_ps,
                box=box,
                wrap_positions=True,
                dtype=np.float32,
                device=device,
            )
            lj_energy_forces_wp(
                b_u.pos,
                b_u.forces,
                energy_wp=b_u.energy,
                box=box,
                epsilon=ARGON_EPSILON_KJ_MOL,
                sigma=ARGON_SIGMA_NM,
                rc=ARGON_RC_NM,
                shifted=True,
                method="verlet",
                compute_energy=False,
                r_skin=r_skin_nm,
                delta_round=delta_val,
                neighbor_list=n_u,
                check_displacement=False,
                dtype=np.float32,
                device=device,
            )
            verlet_step2_wp(
                b_u.vel, b_u.forces, b_u.masses, dt_ps, dtype=np.float32, device=device
            )

        _fused_step()
        _raw_uncertified_rebuild()
        nl_u.buffers.overflow_flag.zero_()
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as cap_step:
            _fused_step()
        graph_step = cap_step.graph
        with wp.ScopedCapture(device=device) as cap_rebuild:
            _raw_uncertified_rebuild()
        graph_rebuild = cap_rebuild.graph

        for s_idx in range(1, max(1, warmup_steps)):
            if s_idx in warmup_rebuild_steps:
                wp.capture_launch(graph_rebuild)
            wp.capture_launch(graph_step)
        wp.synchronize_device(device)
        uncert_rb = 0
        t_u0 = time.perf_counter()
        for s_idx in range(1, measured_steps + 1):
            if s_idx in measured_rebuild_steps:
                wp.capture_launch(graph_rebuild)
                uncert_rb += 1
            wp.capture_launch(graph_step)
        wp.synchronize_device(device)
        el_u = time.perf_counter() - t_u0
        sps_u = measured_steps / el_u
        mps_u = (el_u / measured_steps) * 1000.0
        ov_u = int(nl_u.buffers.overflow_flag.numpy()[0])
        pos_uf = bufs_u.pos.numpy().astype(np.float64)
        vel_uf = bufs_u.vel.numpy().astype(np.float64)
        fin_u = bool(np.all(np.isfinite(pos_uf)) and np.all(np.isfinite(vel_uf)))
        ef_u = _total_energy_f64(pos_uf, vel_uf, box, device, method="cell_list") if fin_u else float("nan")
        drift_u = abs(ef_u - e0_f64) / abs(e0_f64) if fin_u else float("inf")

        # --- 3. Steady-state fused step with zero rebuilds ---
        wp.synchronize_device(device)
        t_n0 = time.perf_counter()
        for _ in range(measured_steps):
            wp.capture_launch(graph_step)
        wp.synchronize_device(device)
        el_n = time.perf_counter() - t_n0
        sps_n = measured_steps / el_n
        mps_n = (el_n / measured_steps) * 1000.0

        ov_ms = mps_c - mps_u
        ov_pct = (ov_ms / mps_u) * 100.0

        cert_sps_list.append(sps_c)
        cert_mps_list.append(mps_c)
        cert_drift_list.append(drift_c)
        cert_rebuilds_list.append(len(measured_rebuild_steps))
        cert_check_ms_list.append(check_ms)

        uncert_sps_list.append(sps_u)
        uncert_mps_list.append(mps_u)
        uncert_drift_list.append(drift_u)
        uncert_rebuilds_list.append(uncert_rb)
        uncert_overflow_max = max(uncert_overflow_max, ov_u)
        uncert_all_finite = uncert_all_finite and fin_u

        noreb_sps_list.append(sps_n)
        noreb_mps_list.append(mps_n)
        overhead_ms_list.append(ov_ms)
        overhead_pct_list.append(ov_pct)

    def _mean_sd(vals: list[float]) -> tuple[float, float]:
        arr = np.asarray(vals, dtype=np.float64)
        return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0)

    c_sps, c_sps_sd = _mean_sd(cert_sps_list)
    c_mps, c_mps_sd = _mean_sd(cert_mps_list)
    u_sps, u_sps_sd = _mean_sd(uncert_sps_list)
    u_mps, u_mps_sd = _mean_sd(uncert_mps_list)
    n_sps, _ = _mean_sd(noreb_sps_list)
    n_mps, _ = _mean_sd(noreb_mps_list)
    ov_ms_mean, ov_ms_sd = _mean_sd(overhead_ms_list)
    ov_pct_mean, ov_pct_sd = _mean_sd(overhead_pct_list)
    check_ms_mean, _ = _mean_sd(cert_check_ms_list)
    rb_count = round(float(np.mean(cert_rebuilds_list)))
    u_rb_count = round(float(np.mean(uncert_rebuilds_list)))
    matched_nstlist = max(1, round(measured_steps / max(1, rb_count)))

    return {
        "n_atoms": n_atoms,
        "equilibrated_temp_k": eq_temp_k,
        "r_skin_sigma": r_skin_sigma,
        "r_skin_nm": r_skin_nm,
        "measured_steps": measured_steps,
        "n_trials": max(1, int(n_trials)),
        "rebuild_count": rb_count,
        "matched_nstlist": matched_nstlist,
        "uncertified_rebuilds": u_rb_count,
        "exact_rebuild_schedule_matched": bool(cert_rebuilds_list == uncert_rebuilds_list),
        "certified_steps_per_s": c_sps,
        "certified_steps_per_s_sd": c_sps_sd,
        "certified_ns_per_day": c_sps * dt_ps * 86.4,
        "certified_ms_per_step": c_mps,
        "certified_ms_per_step_sd": c_mps_sd,
        "certified_rel_energy_drift": float(np.mean(cert_drift_list)),
        "uncertified_fixed_steps_per_s": u_sps,
        "uncertified_fixed_steps_per_s_sd": u_sps_sd,
        "uncertified_fixed_ns_per_day": u_sps * dt_ps * 86.4,
        "uncertified_fixed_ms_per_step": u_mps,
        "uncertified_fixed_ms_per_step_sd": u_mps_sd,
        "uncertified_rel_energy_drift": float(np.mean(uncert_drift_list)),
        "uncertified_overflow_flag": uncert_overflow_max,
        "uncertified_all_finite": uncert_all_finite,
        "uncertified_no_rebuild_steps_per_s": n_sps,
        "uncertified_no_rebuild_ms_per_step": n_mps,
        "uncertified_rebuild_amortized_ms_per_step": u_mps - n_mps,
        "cert_overhead_ms_per_step": ov_ms_mean,
        "cert_overhead_ms_per_step_sd": ov_ms_sd,
        "cert_overhead_pct": ov_pct_mean,
        "cert_overhead_pct_sd": ov_pct_sd,
        "certified_to_uncertified_speed_ratio": c_sps / u_sps,
        "cert_check_microbench_ms_per_step": check_ms_mean,
    }


def _format_human(res: BenchmarkResult) -> str:
    mode = "cuda_graph" if res.cuda_graph else "python_loop"
    box_str = f"({res.box_nm[0]:.4f}, {res.box_nm[1]:.4f}, {res.box_nm[2]:.4f})"
    extra = ""
    if res.method == "verlet":
        extra = (
            f"\n  verlet: r_skin={res.r_skin_nm:.5f} nm | delta_round={res.delta_round_nm:.2e} nm | "
            f"rebuilds={res.rebuild_count} ({res.rebuild_ms_total:.2f} ms total) | "
            f"resizes={res.resize_count} | mean_nbrs={res.mean_neighbors:.1f} | "
            f"cert_check={res.cert_check_ms_per_step:.4f} ms/step"
        )
    return (
        f"N={res.n_atoms:,} | method={res.method} | cells={res.fcc_cells} | box_nm={box_str} | "
        f"grid={res.cell_grid} | rho*={res.rho_star:.4f} | mode={mode}\n"
        f"  params: sigma={res.sigma_nm} nm, eps={res.epsilon_kj_mol} kJ/mol, "
        f"m={res.mass_da} Da, rc={res.rc_nm:.5f} nm, dt={res.dt_ps} ps, "
        f"shifted={res.shifted}, compute_energy={res.compute_energy}\n"
        f"  perf:   {res.steps_per_s:,.2f} steps/s | {res.ns_per_day:.2f} ns/day | "
        f"{res.ms_per_step:.4f} ms/step | {res.measured_steps} steps in {res.elapsed_s:.3f} s | "
        f"mempool={res.mempool_mib:.2f} MiB\n"
        f"  nve:    E0={res.e0_kj_mol:.2f} kJ/mol | E_final={res.efinal_kj_mol:.2f} kJ/mol | "
        f"|dE/E0|={res.rel_energy_drift:.3e} | finite={res.all_finite}{extra}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RTX 3090 f32 periodic LJ Argon throughput benchmark (`cell_list` vs `verlet`)."
    )
    parser.add_argument(
        "--atoms",
        type=int,
        nargs="+",
        default=[100_000, 1_000_000],
        help="Atom counts to benchmark (default: 100000 1000000).",
    )
    parser.add_argument(
        "--steps-100k",
        type=int,
        default=500,
        help="Measured steps for systems <= 250k atoms (default: 500).",
    )
    parser.add_argument(
        "--steps-1m",
        type=int,
        default=100,
        help="Measured steps for systems > 250k atoms (default: 100).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=50,
        help="Warmup steps before timing (default: 50).",
    )
    parser.add_argument(
        "--method",
        choices=("cell_list", "verlet", "compare"),
        default="cell_list",
        help="Neighbor method to benchmark (default: cell_list).",
    )
    parser.add_argument(
        "--r-skin",
        type=float,
        default=0.35 * ARGON_SIGMA_NM,
        help="Verlet skin buffer in nm (default: 0.35 * sigma = 0.119175 nm).",
    )
    parser.add_argument(
        "--delta-round",
        type=float,
        default=None,
        help="Rounding slack delta_round in nm (default: dtype precision slack).",
    )
    parser.add_argument(
        "--sweep-skin",
        action="store_true",
        help="Sweep r_skin / sigma across [0.20, 0.35, 0.50, 0.70] for Verlet NL.",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture and replay Velocity-Verlet steps with CUDA Graphs.",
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
    if args.warmup < 0:
        raise ValueError(f"--warmup must be >= 0, got {args.warmup}.")
    methods = ("cell_list", "verlet") if args.method == "compare" else (args.method,)
    skins = (
        [f * ARGON_SIGMA_NM for f in (0.20, 0.35, 0.50, 0.70)]
        if args.sweep_skin
        else [args.r_skin]
    )

    results: list[BenchmarkResult] = []
    for n_atoms in args.atoms:
        steps = args.steps_100k if n_atoms <= 250_000 else args.steps_1m
        if steps <= 0:
            raise ValueError(f"Measured steps must be > 0, got {steps}.")
        for m in methods:
            if m == "cell_list":
                results.append(
                    run_benchmark(
                        n_atoms,
                        warmup_steps=args.warmup,
                        measured_steps=steps,
                        use_cuda_graph=args.cuda_graph,
                        device=args.device,
                        method="cell_list",
                    )
                )
            else:
                for sk in skins:
                    results.append(
                        run_benchmark(
                            n_atoms,
                            warmup_steps=args.warmup,
                            measured_steps=steps,
                            use_cuda_graph=args.cuda_graph,
                            device=args.device,
                            method="verlet",
                            r_skin_nm=sk,
                            delta_round_nm=args.delta_round,
                        )
                    )

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(f"Device: {results[0].device_name} ({args.device})")
        for res in results:
            print(_format_human(res))


if __name__ == "__main__":
    main()
