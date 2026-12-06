"""Statistical MD & JCTC scientific validation suite (F10a–d, F10f)."""

from __future__ import annotations

import argparse
import decimal
import json
import math
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import warp as wp
from openmm import app, unit
from scipy import stats as scipy_stats

_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
_REPO_ROOT = Path(__file__).resolve().parent.parent

import bench_ewald
import bench_lj
from _provenance import collect_provenance

from atoms.ewald import (
    EwaldBuffers,
    ewald_choose_parameters,
    ewald_energy_forces,
    ewald_energy_forces_wp,
)
from atoms.forcefield import (
    COULOMB_CONST,
    AmberBuffers,
    AmberSystem,
    amber_energy_forces,
    amber_energy_forces_wp,
)
from atoms.integrator import VerletBuffers, verlet_step1_wp, verlet_step2_wp
from atoms.lj import lj_energy_forces, lj_energy_forces_wp, resolve_lj_method
from atoms.neighbor_list import (
    VerletNeighborList,
    build_verlet_neighbor_list_wp,
    default_delta_round,
    launch_displacement_check_wp,
)
from atoms.oracle import amber_eval, ewald_eval, lj_eval, lj_fp_bound, oracle_spme
from atoms.pbc import CellListBuffers, compute_cell_grid
from atoms.spme import SPMEWaterStepper, spme_choose_parameters, spme_energy_forces

KB_KJ_MOL_K = 8.31446261815324e-3


def _build_ala2_topology() -> app.Topology:
    """Build deterministic 22-atom ACE-ALA-NME topology matching amber14/protein.ff14SB.xml."""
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
    for a, b in [(0, 1), (1, 2), (1, 3), (1, 4), (4, 5)]:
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
    for a, b in [(0, 1), (0, 2), (2, 3), (2, 4), (2, 8), (4, 5), (4, 6), (4, 7), (8, 9)]:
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
    for a, b in [(0, 1), (0, 2), (2, 3), (2, 4), (2, 5)]:
        top.addBond(nme_atoms[a], nme_atoms[b])

    top.addBond(ace_atoms[4], ala_atoms[0])
    top.addBond(ala_atoms[8], nme_atoms[0])
    return top


def _initial_trans_ala2_positions() -> np.ndarray:
    """Extended trans L-Ala2 geometry in nm that minimizes cleanly into the C5 trans basin."""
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


def _build_true_l_ala2(
    *,
    perturb_seed: int | None = None,
) -> tuple[AmberSystem, np.ndarray, np.ndarray, openmm.System]:
    """Build minimized L-chirality ACE-ALA-NME (AMBER ff14SB, vacuum)."""
    top = _build_ala2_topology()
    ff = app.ForceField("amber14/protein.ff14SB.xml")
    omm_sys = ff.createSystem(top, nonbondedMethod=app.NoCutoff, removeCMMotion=False)

    init_pos = _initial_trans_ala2_positions()
    ctx = openmm.Context(
        omm_sys,
        openmm.VerletIntegrator(0.001 * unit.picosecond),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(init_pos * unit.nanometer)
    openmm.LocalEnergyMinimizer.minimize(
        ctx,
        tolerance=1e-9 * unit.kilojoules_per_mole / unit.nanometer,
        maxIterations=5000,
    )
    pos = np.asarray(
        ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer),
        dtype=np.float64,
    )
    del ctx

    n_atoms = omm_sys.getNumParticles()
    masses = np.array(
        [omm_sys.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_atoms)],
        dtype=np.float64,
    )
    bonds: list[tuple[int, int, float, float]] = []
    angles: list[tuple[int, int, int, float, float]] = []
    dihedrals: list[tuple[int, int, int, int, int, float, float]] = []
    charges: list[float] = []
    sigmas: list[float] = []
    epsilons: list[float] = []
    exclusions: list[tuple[int, int]] = []
    pairs14: list[tuple[int, int]] = []
    for f_idx in range(omm_sys.getNumForces()):
        force = omm_sys.getForce(f_idx)
        if isinstance(force, openmm.HarmonicBondForce):
            for idx in range(force.getNumBonds()):
                i, j, r0, k = force.getBondParameters(idx)
                bonds.append(
                    (
                        i,
                        j,
                        r0.value_in_unit(unit.nanometer),
                        k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2),
                    )
                )
        elif isinstance(force, openmm.HarmonicAngleForce):
            for idx in range(force.getNumAngles()):
                i, j, k, t0, kt = force.getAngleParameters(idx)
                angles.append(
                    (
                        i,
                        j,
                        k,
                        t0.value_in_unit(unit.radian),
                        kt.value_in_unit(unit.kilojoule_per_mole / unit.radian**2),
                    )
                )
        elif isinstance(force, openmm.PeriodicTorsionForce):
            for idx in range(force.getNumTorsions()):
                i, j, k, l_idx, mult, ph, kp = force.getTorsionParameters(idx)
                dihedrals.append(
                    (
                        i,
                        j,
                        k,
                        l_idx,
                        mult,
                        ph.value_in_unit(unit.radian),
                        kp.value_in_unit(unit.kilojoule_per_mole),
                    )
                )
        elif isinstance(force, openmm.NonbondedForce):
            for idx in range(force.getNumParticles()):
                q, s, e = force.getParticleParameters(idx)
                charges.append(q.value_in_unit(unit.elementary_charge))
                sigmas.append(s.value_in_unit(unit.nanometer))
                epsilons.append(e.value_in_unit(unit.kilojoule_per_mole))
            for idx in range(force.getNumExceptions()):
                i, j, qp, _, ep = force.getExceptionParameters(idx)
                if (
                    qp.value_in_unit(unit.elementary_charge**2) == 0.0
                    and ep.value_in_unit(unit.kilojoule_per_mole) == 0.0
                ):
                    exclusions.append((i, j))
                else:
                    pairs14.append((i, j))

    amber_sys = AmberSystem(
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        exclusions=exclusions,
        pairs14=pairs14,
    )
    # Verify L-chirality at CA(8): signed volume det(N-CA, C-CA, CB-CA) > 0 (CORN rule).
    v_n = pos[6] - pos[8]
    v_c = pos[14] - pos[8]
    v_cb = pos[10] - pos[8]
    signed_vol = float(np.dot(np.cross(v_n, v_c), v_cb))
    if signed_vol <= 0.0:
        raise RuntimeError(f"Expected L-Ala2 chirality (signed_vol > 0), got {signed_vol}")
    _ = perturb_seed
    return amber_sys, masses, pos, omm_sys


@wp.kernel(module="atoms_bench_baoab_f64")
def _drift_half_f64(
    pos: wp.array(dtype=wp.vec3d),
    vel: wp.array(dtype=wp.vec3d),
    half_dt: wp.float64,
    n_atoms: wp.int32,
) -> None:
    i = wp.tid()
    if i >= n_atoms:
        return
    pos[i] = pos[i] + half_dt * vel[i]


@wp.kernel(module="atoms_bench_baoab_f64")
def _baoab_ou_f64(
    vel: wp.array(dtype=wp.vec3d),
    masses: wp.array(dtype=wp.float64),
    step_counter: wp.array(dtype=wp.int32),
    c1: wp.float64,
    c2_sqrt_kt: wp.float64,
    seed: wp.int32,
    n_atoms: wp.int32,
) -> None:
    i = wp.tid()
    if i >= n_atoms:
        return
    step = step_counter[0]
    rng = wp.rand_init(seed, i + step * n_atoms)
    z = wp.vec3d(
        wp.float64(wp.randn(rng)),
        wp.float64(wp.randn(rng)),
        wp.float64(wp.randn(rng)),
    )
    sigma_v = c2_sqrt_kt / wp.sqrt(masses[i])
    vel[i] = c1 * vel[i] + sigma_v * z


@wp.kernel(module="atoms_bench_baoab_f32")
def _drift_half_f32(
    pos: wp.array(dtype=wp.vec3f),
    vel: wp.array(dtype=wp.vec3f),
    half_dt: wp.float32,
    n_atoms: wp.int32,
) -> None:
    i = wp.tid()
    if i >= n_atoms:
        return
    pos[i] = pos[i] + half_dt * vel[i]


@wp.kernel(module="atoms_bench_baoab_f32")
def _baoab_ou_f32(
    vel: wp.array(dtype=wp.vec3f),
    masses: wp.array(dtype=wp.float32),
    step_counter: wp.array(dtype=wp.int32),
    c1: wp.float32,
    c2_sqrt_kt: wp.float32,
    seed: wp.int32,
    n_atoms: wp.int32,
) -> None:
    i = wp.tid()
    if i >= n_atoms:
        return
    step = step_counter[0]
    rng = wp.rand_init(seed, i + step * n_atoms)
    z = wp.vec3f(
        wp.randn(rng),
        wp.randn(rng),
        wp.randn(rng),
    )
    sigma_v = c2_sqrt_kt / wp.sqrt(masses[i])
    vel[i] = c1 * vel[i] + sigma_v * z


@wp.kernel(module="atoms_bench_baoab_ctr")
def _inc_step_kernel(step_counter: wp.array(dtype=wp.int32)) -> None:
    if wp.tid() == 0:
        step_counter[0] = step_counter[0] + 1


@lru_cache(maxsize=4)
def _get_langevin_kernels(dtype_key: str) -> tuple[Any, Any, Any]:
    """Return BAOAB half-drift, OU step, and step-counter increment kernels."""
    if dtype_key == "float64":
        return _drift_half_f64, _baoab_ou_f64, _inc_step_kernel
    return _drift_half_f32, _baoab_ou_f32, _inc_step_kernel


def _ols_slope_and_r2(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    xm = float(np.mean(x))
    ym = float(np.mean(y))
    dx = x - xm
    dy = y - ym
    denom = float(np.dot(dx, dx))
    slope = float(np.dot(dx, dy) / denom) if denom > 0.0 else 0.0
    intercept = ym - slope * xm
    pred = slope * x + intercept
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum(dy**2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return slope, r2


def _summarize_sample(vals: list[float]) -> dict[str, Any]:
    """Compute sample mean, SD (ddof=1), SEM, and two-sided 95% Student-t CI."""
    arr = np.asarray(vals, dtype=np.float64)
    k = int(arr.size)
    mean = float(np.mean(arr))
    if k > 1:
        sd = float(np.std(arr, ddof=1))
        sem = sd / math.sqrt(k)
        t_crit = float(scipy_stats.t.ppf(0.975, df=k - 1))
        ci_half = t_crit * sem
    else:
        sd = 0.0
        sem = 0.0
        ci_half = 0.0
    return {
        "n": k,
        "mean": mean,
        "sd": sd,
        "sem": sem,
        "ci95_half": ci_half,
        "ci95": [mean - ci_half, mean + ci_half],
        "values": [float(v) for v in arr],
    }


def _summarize_multiseed_pair(vals_a: list[float], vals_b: list[float]) -> dict[str, Any]:
    """Summarize two independent multi-seed groups with 95% t-CIs and Welch's t-test."""
    sa = _summarize_sample(vals_a)
    sb = _summarize_sample(vals_b)
    diff_mean = sa["mean"] - sb["mean"]
    rel_diff = abs(diff_mean) / abs(sb["mean"]) if sb["mean"] != 0.0 else 0.0

    ka, kb = sa["n"], sb["n"]
    if ka > 1 and kb > 1:
        va = float(np.var(np.asarray(vals_a, dtype=np.float64), ddof=1))
        vb = float(np.var(np.asarray(vals_b, dtype=np.float64), ddof=1))
        se_diff = math.sqrt(va / ka + vb / kb)
        if se_diff > 0.0:
            num = (va / ka + vb / kb) ** 2
            den = ((va / ka) ** 2) / (ka - 1) + ((vb / kb) ** 2) / (kb - 1)
            df = num / den if den > 0.0 else float(ka + kb - 2)
            t_res = scipy_stats.ttest_ind(vals_a, vals_b, equal_var=False)
            t_stat = float(t_res.statistic)
            p_val = float(t_res.pvalue)
            t_crit = float(scipy_stats.t.ppf(0.975, df=df))
            diff_ci_half = t_crit * se_diff
        else:
            df = float(ka + kb - 2)
            t_stat = 0.0
            p_val = 1.0
            diff_ci_half = 0.0
    else:
        df = 0.0
        t_stat = 0.0
        p_val = 1.0
        diff_ci_half = 0.0

    return {
        "atoms": sa,
        "openmm": sb,
        "diff_mean": diff_mean,
        "abs_diff_mean": abs(diff_mean),
        "rel_diff_mean": rel_diff,
        "diff_ci95_half": diff_ci_half,
        "diff_ci95": [diff_mean - diff_ci_half, diff_mean + diff_ci_half],
        "welch_t": t_stat,
        "welch_df": df,
        "welch_p": p_val,
    }


def _preferred_openmm_gpu_platform() -> str:
    names = {
        openmm.Platform.getPlatform(i).getName()
        for i in range(openmm.Platform.getNumPlatforms())
    }
    if "CUDA" in names:
        return "CUDA"
    if "OpenCL" in names:
        return "OpenCL"
    return "CPU"


# ---------------------------------------------------------------------------
# F10a — Long NVE Energy Conservation (f32 vs f64)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NvePrecisionSummary:
    dtype: str
    n_atoms: int
    n_steps: int
    total_ps: float
    dt_ps: float
    sample_stride: int
    n_samples: int
    cuda_graph: bool
    elapsed_s: float
    e0_kj_mol: float
    max_abs_rel_dev: float
    final_abs_rel_dev: float
    ols_drift_per_ns: float
    ols_drift_kt_per_ns_per_dof: float
    temp_avg_k: float
    temp_std_k: float
    rebuild_count: int
    resize_count: int
    all_finite: bool


def _run_argon_nve_verlet(
    pos0: np.ndarray,
    vel0: np.ndarray,
    box: tuple[float, float, float],
    *,
    n_steps: int,
    sample_stride: int,
    dt_ps: float,
    np_dtype: Any,
    use_cuda_graph: bool,
    device: str,
) -> tuple[NvePrecisionSummary, list[float], list[float]]:
    dtype_label = "float64" if np_dtype == np.float64 else "float32"
    r_skin = 0.35 * bench_lj.ARGON_SIGMA_NM
    delta_val = default_delta_round(np_dtype)
    bufs = VerletBuffers.from_numpy(
        pos0,
        vel0,
        forces=None,
        masses=bench_lj.ARGON_MASS_DA,
        box=box,
        rc=bench_lj.ARGON_RC_NM,
        r_skin=r_skin,
        delta_round=delta_val,
        dtype=np_dtype,
        device=device,
    )
    nl: VerletNeighborList = lj_energy_forces_wp(
        bufs.pos,
        bufs.forces,
        energy_wp=bufs.energy,
        box=box,
        epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
        sigma=bench_lj.ARGON_SIGMA_NM,
        rc=bench_lj.ARGON_RC_NM,
        shifted=True,
        method="verlet",
        compute_energy=False,
        r_skin=r_skin,
        delta_round=delta_val,
        neighbor_buffers=bufs.neighbor_buffers,
        dtype=np_dtype,
        device=device,
    )  # type: ignore[assignment]

    def _read_needs_rebuild(active_nl: VerletNeighborList) -> int:
        if active_nl.buffers.needs_rebuild_host is not None:
            wp.synchronize_stream(wp.get_stream(device))
            return int(active_nl.buffers.needs_rebuild_host.numpy()[0])
        return int(active_nl.needs_rebuild.numpy()[0])

    def _capture_fs(active_nl: VerletNeighborList) -> Any:
        with wp.ScopedCapture(device=device) as cap:
            lj_energy_forces_wp(
                bufs.pos,
                bufs.forces,
                energy_wp=bufs.energy,
                box=box,
                epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
                sigma=bench_lj.ARGON_SIGMA_NM,
                rc=bench_lj.ARGON_RC_NM,
                shifted=True,
                method="verlet",
                compute_energy=False,
                r_skin=r_skin,
                delta_round=delta_val,
                neighbor_list=active_nl,
                check_displacement=False,
                dtype=np_dtype,
                device=device,
            )
            verlet_step2_wp(
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt_ps,
                dtype=np_dtype,
                device=device,
            )
        return cap.graph

    if use_cuda_graph:
        # Eager compile before graph capture.
        verlet_step1_wp(
            bufs.pos,
            bufs.vel,
            bufs.forces,
            bufs.masses,
            dt_ps,
            box=box,
            wrap_positions=True,
            dtype=np_dtype,
            device=device,
        )
        launch_displacement_check_wp(bufs.pos, nl)
        nl = build_verlet_neighbor_list_wp(
            bufs.pos,
            box,
            bench_lj.ARGON_RC_NM,
            r_skin,
            delta_round=delta_val,
            buffers=nl.buffers,
            dtype=np_dtype,
            device=device,
        )
        lj_energy_forces_wp(
            bufs.pos,
            bufs.forces,
            energy_wp=bufs.energy,
            box=box,
            epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
            sigma=bench_lj.ARGON_SIGMA_NM,
            rc=bench_lj.ARGON_RC_NM,
            shifted=True,
            method="verlet",
            compute_energy=False,
            r_skin=r_skin,
            delta_round=delta_val,
            neighbor_list=nl,
            check_displacement=False,
            dtype=np_dtype,
            device=device,
        )
        verlet_step2_wp(
            bufs.vel,
            bufs.forces,
            bufs.masses,
            dt_ps,
            dtype=np_dtype,
            device=device,
        )
        # Reset initial state after eager compile.
        bufs = VerletBuffers.from_numpy(
            pos0,
            vel0,
            forces=None,
            masses=bench_lj.ARGON_MASS_DA,
            box=box,
            rc=bench_lj.ARGON_RC_NM,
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
            epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
            sigma=bench_lj.ARGON_SIGMA_NM,
            rc=bench_lj.ARGON_RC_NM,
            shifted=True,
            method="verlet",
            compute_energy=False,
            r_skin=r_skin,
            delta_round=delta_val,
            neighbor_buffers=bufs.neighbor_buffers,
            dtype=np_dtype,
            device=device,
        )  # type: ignore[assignment]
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
                dtype=np_dtype,
                device=device,
            )
            launch_displacement_check_wp(bufs.pos, nl)
            if nl.buffers.needs_rebuild_host is not None:
                wp.copy(nl.buffers.needs_rebuild_host, nl.needs_rebuild, count=1)
        graph_s1 = cap_s1.graph
        graph_fs = _capture_fs(nl)

    def _step() -> None:
        nonlocal nl, graph_fs
        if use_cuda_graph:
            wp.capture_launch(graph_s1)
            if _read_needs_rebuild(nl) != 0:
                prev_resize = nl.resize_count
                nl = build_verlet_neighbor_list_wp(
                    bufs.pos,
                    box,
                    bench_lj.ARGON_RC_NM,
                    r_skin,
                    delta_round=delta_val,
                    buffers=nl.buffers,
                    dtype=np_dtype,
                    device=device,
                )
                if nl.resize_count != prev_resize:
                    graph_fs = _capture_fs(nl)
            wp.capture_launch(graph_fs)
        else:
            verlet_step1_wp(
                bufs.pos,
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt_ps,
                box=box,
                wrap_positions=True,
                dtype=np_dtype,
                device=device,
            )
            nl = lj_energy_forces_wp(
                bufs.pos,
                bufs.forces,
                energy_wp=bufs.energy,
                box=box,
                epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
                sigma=bench_lj.ARGON_SIGMA_NM,
                rc=bench_lj.ARGON_RC_NM,
                shifted=True,
                method="verlet",
                compute_energy=False,
                r_skin=r_skin,
                delta_round=delta_val,
                neighbor_buffers=nl.buffers,
                neighbor_list=nl,
                dtype=np_dtype,
                device=device,
            )  # type: ignore[assignment]
            verlet_step2_wp(
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt_ps,
                dtype=np_dtype,
                device=device,
            )

    n_atoms = pos0.shape[0]
    dof = max(1, 3 * n_atoms - 3)

    def _sample_state() -> tuple[float, float, bool]:
        pos_s = bufs.pos.numpy().astype(np.float64, copy=False)
        vel_s = bufs.vel.numpy().astype(np.float64, copy=False)
        fin = bool(np.all(np.isfinite(pos_s)) and np.all(np.isfinite(vel_s)))
        if not fin:
            return float("nan"), float("nan"), False
        pe = lj_energy_forces(
            pos_s,
            box=box,
            epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
            sigma=bench_lj.ARGON_SIGMA_NM,
            rc=bench_lj.ARGON_RC_NM,
            shifted=True,
            method="auto",
            dtype=np.float64,
            device=device,
        ).energy
        ke = 0.5 * bench_lj.ARGON_MASS_DA * float(np.sum(vel_s * vel_s, dtype=np.float64))
        temp_k = (2.0 * ke) / (dof * KB_KJ_MOL_K)
        return pe + ke, temp_k, True

    times_ns: list[float] = [0.0]
    energies: list[float] = []
    temps: list[float] = []
    e0, t0_k, fin0 = _sample_state()
    energies.append(e0)
    temps.append(t0_k)
    all_finite = fin0

    rb_before = nl.rebuild_count
    rs_before = nl.resize_count
    wp.synchronize_device(device)
    t_wall0 = time.perf_counter()
    for step_idx in range(1, n_steps + 1):
        _step()
        if step_idx % sample_stride == 0:
            wp.synchronize_device(device)
            e_s, t_s, fin_s = _sample_state()
            times_ns.append(step_idx * dt_ps * 1e-3)
            energies.append(e_s)
            temps.append(t_s)
            all_finite = all_finite and fin_s
    wp.synchronize_device(device)
    elapsed_s = time.perf_counter() - t_wall0

    e_arr = np.asarray(energies, dtype=np.float64)
    t_arr = np.asarray(temps, dtype=np.float64)
    t_ns_arr = np.asarray(times_ns, dtype=np.float64)
    rel_arr = (e_arr - e0) / abs(e0)
    slope_per_ns, _ = _ols_slope_and_r2(t_ns_arr, rel_arr)
    slope_kj_per_ns, _ = _ols_slope_and_r2(t_ns_arr, e_arr)
    temp_mean = float(np.mean(t_arr))
    slope_kt_per_ns_per_dof = slope_kj_per_ns / max(1e-30, KB_KJ_MOL_K * temp_mean * dof)

    summary = NvePrecisionSummary(
        dtype=dtype_label,
        n_atoms=n_atoms,
        n_steps=n_steps,
        total_ps=n_steps * dt_ps,
        dt_ps=dt_ps,
        sample_stride=sample_stride,
        n_samples=len(energies),
        cuda_graph=use_cuda_graph,
        elapsed_s=elapsed_s,
        e0_kj_mol=e0,
        max_abs_rel_dev=float(np.max(np.abs(rel_arr))),
        final_abs_rel_dev=float(abs(rel_arr[-1])),
        ols_drift_per_ns=slope_per_ns,
        ols_drift_kt_per_ns_per_dof=slope_kt_per_ns_per_dof,
        temp_avg_k=temp_mean,
        temp_std_k=float(np.std(t_arr)),
        rebuild_count=nl.rebuild_count - rb_before,
        resize_count=nl.resize_count - rs_before,
        all_finite=all_finite,
    )
    return summary, [float(t * 1e3) for t in times_ns], [float(r) for r in rel_arr]


def run_f10a_long_nve(*, mode: str = "full", device: str = "cuda:0") -> dict[str, Any]:
    """F10a: Long periodic liquid 94.4 K Argon NVE energy conservation (`f64` vs `f32`)."""
    wp.init()
    if mode == "fast":
        n_atoms, n_steps, stride = 500, 2_500, 50
        melt_steps, cool_steps, settle_steps = 300, 600, 300
    else:
        n_atoms, n_steps, stride = 864, 100_000, 500
        melt_steps, cool_steps, settle_steps = 800, 2_000, 1_000
    dt_ps = bench_lj.ARGON_DT_PS

    # Melt FCC lattice and equilibrate in f64 into a genuine liquid state at 94.4 K (T* = 0.788).
    pos_eq, vel_eq, box, _, eq_temp_k = bench_lj.equilibrate_liquid_argon(
        n_atoms,
        temp_k=bench_lj.ARGON_TEMP_K,
        melt_temp_k=220.0,
        melt_steps=melt_steps,
        cool_steps=cool_steps,
        settle_steps=settle_steps,
        dt_ps=dt_ps,
        seed=20261124,
        device=device,
        np_dtype=np.float64,
    )

    res_f64, times_ps, rel_f64 = _run_argon_nve_verlet(
        pos_eq,
        vel_eq,
        box,
        n_steps=n_steps,
        sample_stride=stride,
        dt_ps=dt_ps,
        np_dtype=np.float64,
        use_cuda_graph=True,
        device=device,
    )
    res_f32, _, rel_f32 = _run_argon_nve_verlet(
        pos_eq,
        vel_eq,
        box,
        n_steps=n_steps,
        sample_stride=stride,
        dt_ps=dt_ps,
        np_dtype=np.float32,
        use_cuda_graph=True,
        device=device,
    )

    passed = (
        res_f64.all_finite
        and res_f32.all_finite
        and res_f64.max_abs_rel_dev < 1e-4
        and abs(res_f64.ols_drift_per_ns) < 5e-4
        and res_f32.max_abs_rel_dev < 2e-3
        and abs(res_f32.ols_drift_per_ns) < 5e-3
        and res_f64.max_abs_rel_dev < res_f32.max_abs_rel_dev
        and 85.0 <= res_f64.temp_avg_k <= 105.0
    )
    return {
        "passed": bool(passed),
        "phase": "liquid",
        "target_temp_k": bench_lj.ARGON_TEMP_K,
        "equilibrated_temp_k": eq_temp_k,
        "f64": asdict(res_f64),
        "f32": asdict(res_f32),
        "trace": {
            "times_ps": times_ps,
            "rel_de_f64": rel_f64,
            "rel_de_f32": rel_f32,
        },
        "thresholds": {
            "f64_max_abs_rel_dev_lt": 1e-4,
            "f64_abs_slope_per_ns_lt": 5e-4,
            "f32_max_abs_rel_dev_lt": 2e-3,
            "f32_abs_slope_per_ns_lt": 5e-3,
            "liquid_temp_range_k": [85.0, 105.0],
        },
    }


# ---------------------------------------------------------------------------
# F10b — dt^2 Time-Step Convergence
# ---------------------------------------------------------------------------


def _run_ala2_nve_energy_series(
    amber_sys: AmberSystem,
    masses: np.ndarray,
    pos0: np.ndarray,
    vel0: np.ndarray,
    *,
    dt_ps: float,
    total_ps: float,
    sample_interval_ps: float,
    device: str,
) -> np.ndarray:
    bufs = AmberBuffers.from_replicas(amber_sys, 1, dtype=np.float64, device=device)
    pos_wp = wp.array(np.ascontiguousarray(pos0, dtype=np.float64), dtype=wp.vec3d, device=device)
    vel_wp = wp.array(np.ascontiguousarray(vel0, dtype=np.float64), dtype=wp.vec3d, device=device)
    masses_wp = wp.array(np.ascontiguousarray(masses, dtype=np.float64), dtype=wp.float64, device=device)

    amber_energy_forces_wp(
        pos_wp,
        bufs,
        box=None,
        rc=None,
        compute_energy=True,
        compute_terms=False,
        dtype=np.float64,
        device=device,
    )
    n_steps = round(total_ps / dt_ps)
    stride = max(1, round(sample_interval_ps / dt_ps))
    samples: list[float] = []

    def _eval_etot() -> float:
        p = pos_wp.numpy()
        v = vel_wp.numpy()
        pe = amber_energy_forces(p, amber_sys, dtype=np.float64, device=device).energy
        ke = 0.5 * float(np.sum(masses[:, None] * (v * v), dtype=np.float64))
        return pe + ke

    samples.append(_eval_etot())
    for step_idx in range(1, n_steps + 1):
        verlet_step1_wp(
            pos_wp,
            vel_wp,
            bufs.forces,
            masses_wp,
            dt_ps,
            box=None,
            wrap_positions=False,
            dtype=np.float64,
            device=device,
        )
        amber_energy_forces_wp(
            pos_wp,
            bufs,
            box=None,
            rc=None,
            compute_energy=False,
            compute_terms=False,
            dtype=np.float64,
            device=device,
        )
        verlet_step2_wp(vel_wp, bufs.forces, masses_wp, dt_ps, dtype=np.float64, device=device)
        if step_idx % stride == 0:
            samples.append(_eval_etot())
    return np.asarray(samples, dtype=np.float64)


def run_f10b_dt2_convergence(*, mode: str = "full", device: str = "cuda:0") -> dict[str, Any]:
    """F10b: O(dt^2) Velocity-Verlet energy fluctuation scaling on L-Ala2 and low-T Argon."""
    wp.init()

    # 1. Primary: C^inf smooth vacuum L-Ala2 (22 atoms, ff14SB, f64)
    amber_sys, masses, pos_min, _ = _build_true_l_ala2(perturb_seed=None)
    rng = np.random.default_rng(20261125)
    v_sig = np.sqrt(KB_KJ_MOL_K * 300.0 / masses)[:, None]
    vel_ala0 = rng.normal(0.0, 1.0, size=pos_min.shape) * v_sig
    vel_ala0 -= np.sum(masses[:, None] * vel_ala0, axis=0, keepdims=True) / float(np.sum(masses))

    ala_dts_fs = [0.125, 0.25, 0.5, 1.0]
    ala_total_ps = 0.5 if mode == "fast" else 1.0
    ala_sample_ps = 0.01
    ala_stds: list[float] = []
    for dt_fs in ala_dts_fs:
        series = _run_ala2_nve_energy_series(
            amber_sys,
            masses,
            pos_min,
            vel_ala0,
            dt_ps=dt_fs * 1e-3,
            total_ps=ala_total_ps,
            sample_interval_ps=ala_sample_ps,
            device=device,
        )
        ala_stds.append(float(np.std(series)))
    ala_slope, ala_r2 = _ols_slope_and_r2(
        np.log(np.asarray(ala_dts_fs, dtype=np.float64)),
        np.log(np.asarray(ala_stds, dtype=np.float64)),
    )

    # 2. Secondary: Low-T periodic FCC Argon (N=500, T=50 K, negligible rc crossings, f64)
    pos_ar0, vel_ar0, box_ar, _ = bench_lj.make_fcc_argon(500, temp_k=50.0, seed=20261123)
    grid_ar = compute_cell_grid(box_ar, bench_lj.ARGON_RC_NM)
    ar_dts_fs = [1.0, 2.0, 4.0, 8.0]
    ar_total_ps = 1.2 if mode == "fast" else 4.0
    ar_sample_ps = 0.04
    ar_stds: list[float] = []
    for dt_fs in ar_dts_fs:
        dt_ps = dt_fs * 1e-3
        n_steps = round(ar_total_ps / dt_ps)
        stride = max(1, round(ar_sample_ps / dt_ps))
        bufs = VerletBuffers.from_numpy(
            pos_ar0,
            vel_ar0,
            forces=None,
            masses=bench_lj.ARGON_MASS_DA,
            box=box_ar,
            rc=bench_lj.ARGON_RC_NM,
            dtype=np.float64,
            device=device,
        )
        lj_energy_forces_wp(
            bufs.pos,
            bufs.forces,
            energy_wp=bufs.energy,
            box=box_ar,
            epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
            sigma=bench_lj.ARGON_SIGMA_NM,
            rc=bench_lj.ARGON_RC_NM,
            shifted=True,
            method="cell_list",
            compute_energy=False,
            cell_buffers=bufs.cell_buffers,
            grid=grid_ar,
            dtype=np.float64,
            device=device,
        )
        es: list[float] = [bench_lj._total_energy_f64(pos_ar0, vel_ar0, box_ar, device, method="cell_list")]
        for step_idx in range(1, n_steps + 1):
            verlet_step1_wp(
                bufs.pos,
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt_ps,
                box=box_ar,
                wrap_positions=True,
                dtype=np.float64,
                device=device,
            )
            lj_energy_forces_wp(
                bufs.pos,
                bufs.forces,
                energy_wp=bufs.energy,
                box=box_ar,
                epsilon=bench_lj.ARGON_EPSILON_KJ_MOL,
                sigma=bench_lj.ARGON_SIGMA_NM,
                rc=bench_lj.ARGON_RC_NM,
                shifted=True,
                method="cell_list",
                compute_energy=False,
                cell_buffers=bufs.cell_buffers,
                grid=grid_ar,
                dtype=np.float64,
                device=device,
            )
            verlet_step2_wp(bufs.vel, bufs.forces, bufs.masses, dt_ps, dtype=np.float64, device=device)
            if step_idx % stride == 0:
                p_np = bufs.pos.numpy()
                v_np = bufs.vel.numpy()
                es.append(bench_lj._total_energy_f64(p_np, v_np, box_ar, device, method="cell_list"))
        ar_stds.append(float(np.std(np.asarray(es, dtype=np.float64))))
    ar_slope, ar_r2 = _ols_slope_and_r2(
        np.log(np.asarray(ar_dts_fs, dtype=np.float64)),
        np.log(np.asarray(ar_stds, dtype=np.float64)),
    )

    passed = (1.85 <= ala_slope <= 2.15 and ala_r2 >= 0.99) and (
        1.85 <= ar_slope <= 2.15 and ar_r2 >= 0.99
    )
    return {
        "passed": bool(passed),
        "ala2_primary": {
            "dt_fs": ala_dts_fs,
            "total_ps": ala_total_ps,
            "std_energy_kj_mol": ala_stds,
            "log_log_slope": ala_slope,
            "r2": ala_r2,
        },
        "argon_secondary": {
            "dt_fs": ar_dts_fs,
            "total_ps": ar_total_ps,
            "std_energy_kj_mol": ar_stds,
            "log_log_slope": ar_slope,
            "r2": ar_r2,
        },
        "thresholds": {"slope_min": 1.85, "slope_max": 2.15, "r2_min": 0.99},
    }


# ---------------------------------------------------------------------------
# F10c — SPC/E Water g_OO(r) & Self-Diffusion D
# ---------------------------------------------------------------------------


def _compute_goo(
    pos_o_frames: np.ndarray,
    box: tuple[float, float, float],
    *,
    dr: float = 0.005,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    """Compute oxygen-oxygen RDF `g_OO(r)` and extract first peak and first minimum."""
    n_frames, n_mol, _ = pos_o_frames.shape
    r_max = 0.5 * min(box)
    edges = np.arange(0.0, r_max + 0.5 * dr, dr, dtype=np.float64)
    n_bins = len(edges) - 1
    hist = np.zeros(n_bins, dtype=np.float64)
    iu, ju = np.triu_indices(n_mol, k=1)
    box_arr = np.asarray(box, dtype=np.float64)

    for f in range(n_frames):
        pts = pos_o_frames[f]
        diff = pts[ju] - pts[iu]
        diff -= box_arr * np.round(diff / box_arr)
        dists = np.linalg.norm(diff, axis=1)
        counts, _ = np.histogram(dists, bins=edges)
        hist += counts

    vol = box[0] * box[1] * box[2]
    shell_vols = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ideal_pairs_per_frame = (n_mol * (n_mol - 1) / 2.0) * (shell_vols / vol)
    g_r = hist / (n_frames * ideal_pairs_per_frame)
    r_centers = 0.5 * (edges[:-1] + edges[1:])

    peak_mask = (r_centers >= 0.22) & (r_centers <= 0.34)
    peak_idx = int(np.argmax(np.where(peak_mask, g_r, -1.0)))
    r1 = float(r_centers[peak_idx])
    g_r1 = float(g_r[peak_idx])

    min_mask = (r_centers >= r1) & (r_centers <= 0.42)
    min_idx = int(np.argmin(np.where(min_mask, g_r, 1e9)))
    r_min1 = float(r_centers[min_idx])
    g_rmin1 = float(g_r[min_idx])
    return r_centers, g_r, r1, g_r1, r_min1, g_rmin1


def _compute_self_diffusion(
    pos_o_frames: np.ndarray,
    frame_dt_ps: float,
    *,
    fit_min_ps: float,
    fit_max_ps: float,
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """Compute self-diffusion D (`cm^2/s`) via Einstein MSD OLS slope / 6 and return `(D, r2, taus, msds)`."""
    n_frames = pos_o_frames.shape[0]
    min_lag = max(1, round(fit_min_ps / frame_dt_ps))
    max_lag = min(n_frames - 2, round(fit_max_ps / frame_dt_ps))
    lags = np.arange(min_lag, max_lag + 1, dtype=np.int64)
    taus = lags.astype(np.float64) * frame_dt_ps
    msds = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        disp = pos_o_frames[lag:] - pos_o_frames[:-lag]
        sq = np.sum(disp * disp, axis=2)
        msds[idx] = float(np.mean(sq))
    slope_nm2_ps, r2 = _ols_slope_and_r2(taus, msds)
    # 1 nm^2 / ps = 10^-14 cm^2 / 10^-12 s = 1e-2 cm^2 / s
    d_cm2_s = (slope_nm2_ps / 6.0) * 1e-2
    return d_cm2_s, r2, taus, msds


def _build_spce_openmm_system(n_mol: int, box: tuple[float, float, float]) -> openmm.System:
    sys_omm = openmm.System()
    sys_omm.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box[0], 0.0, 0.0),
        openmm.Vec3(0.0, box[1], 0.0),
        openmm.Vec3(0.0, 0.0, box[2]),
    )
    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.Ewald)
    nb.setCutoffDistance(bench_ewald.SPCE_RC_NM)
    nb.setEwaldErrorTolerance(bench_ewald.SPCE_TOL)
    nb.setUseDispersionCorrection(False)

    for m in range(n_mol):
        o = 3 * m
        h1 = o + 1
        h2 = o + 2
        sys_omm.addParticle(bench_ewald.SPCE_M_O)
        sys_omm.addParticle(bench_ewald.SPCE_M_H)
        sys_omm.addParticle(bench_ewald.SPCE_M_H)
        bonds.addBond(o, h1, bench_ewald.SPCE_R0_NM, bench_ewald.SPCE_K_BOND)
        bonds.addBond(o, h2, bench_ewald.SPCE_R0_NM, bench_ewald.SPCE_K_BOND)
        angles.addAngle(h1, o, h2, bench_ewald.SPCE_THETA0_RAD, bench_ewald.SPCE_K_ANGLE)
        nb.addParticle(bench_ewald.SPCE_Q_O, bench_ewald.SPCE_SIGMA_O_NM, bench_ewald.SPCE_EPS_O_KJ_MOL)
        nb.addParticle(bench_ewald.SPCE_Q_H, 1.0, 0.0)
        nb.addParticle(bench_ewald.SPCE_Q_H, 1.0, 0.0)
        nb.addException(o, h1, 0.0, 1.0, 0.0)
        nb.addException(o, h2, 0.0, 1.0, 0.0)
        nb.addException(h1, h2, 0.0, 1.0, 0.0)

    sys_omm.addForce(bonds)
    sys_omm.addForce(angles)
    sys_omm.addForce(nb)
    return sys_omm


def _run_single_spce_seed(
    seed: int,
    *,
    n_mol: int,
    nvt_steps: int,
    nve_steps: int,
    sample_stride: int,
    dt_ps: float,
    fit_min: float,
    fit_max: float,
    device: str,
    omm_platform_name: str,
) -> dict[str, Any]:
    """Run one independent SPC/E water NVT->NVE trajectory on both `atoms` and OpenMM."""
    frame_dt_ps = sample_stride * dt_ps
    temp_k = 300.0
    gamma_inv_ps = 2.0
    rc_nm = bench_ewald.SPCE_RC_NM
    tol = bench_ewald.SPCE_TOL
    melt_temp_k = 350.0
    melt_gamma_inv_ps = 5.0
    melt_steps = 8_000

    pos0, vel0, masses, charges, exclusions, box = bench_ewald.make_spce_water(
        n_mol, temp_k=temp_k, rc_nm=rc_nm, seed=seed
    )
    dof = max(1, 3 * (3 * n_mol) - 3)

    # Relax lattice overlaps deterministically on OpenMM Reference before melting.
    omm_sys = _build_spce_openmm_system(n_mol, box)
    ref_plat = openmm.Platform.getPlatformByName("Reference")
    min_integ = openmm.VerletIntegrator(dt_ps * unit.picosecond)
    min_ctx = openmm.Context(omm_sys, min_integ, ref_plat)
    min_ctx.setPositions(pos0)
    openmm.LocalEnergyMinimizer.minimize(min_ctx, 10.0, 200)
    pos_relaxed = np.asarray(
        min_ctx.getState(getPositions=True, enforcePeriodicBox=False)
        .getPositions(asNumpy=True)
        .value_in_unit(unit.nanometer),
        dtype=np.float64,
    )
    del min_ctx, min_integ

    # Preallocate deterministic Warp f32 buffers (CSR Ewald exceptions) and melt the lattice at 350 K
    # so both engines share an identical liquid starting configuration free of cubic-lattice trapping.
    np_dtype = np.float32
    scalar_t: Any = wp.float32
    vec_t: Any = wp.vec3f
    alpha, kmax = ewald_choose_parameters(box, rc_nm, tol=tol, certified=False)
    ew_bufs = EwaldBuffers.from_system(
        charges,
        box,
        alpha,
        rc_nm,
        kmax,
        exclusions=exclusions,
        exc_pbc=True,
        dtype=np_dtype,
        device=device,
        deterministic_exceptions=True,
    )
    ew_method = "cell_list" if (ew_bufs.grid is not None and 3 * n_mol > 512) else "naive"
    lj_method, lj_grid = resolve_lj_method(n_mol, box, rc_nm, method="auto")
    lj_bufs = (
        CellListBuffers.allocate(n_mol, lj_grid.num_cells, dtype=np_dtype, device=device)
        if (lj_method == "cell_list" and lj_grid is not None)
        else None
    )
    if lj_bufs is None:
        lj_grid = None

    pos_wp = wp.array(np.ascontiguousarray(pos_relaxed, dtype=np_dtype), dtype=vec_t, device=device)
    vel_melt0 = vel0 * math.sqrt(melt_temp_k / temp_k)
    vel_wp = wp.array(np.ascontiguousarray(vel_melt0, dtype=np_dtype), dtype=vec_t, device=device)
    masses_wp = wp.array(np.ascontiguousarray(masses, dtype=np_dtype), dtype=scalar_t, device=device)
    pos_o_wp = wp.empty(n_mol, dtype=vec_t, device=device)
    forces_o_wp = wp.empty(n_mol, dtype=vec_t, device=device)
    e_lj_wp = wp.empty(1, dtype=scalar_t, device=device)
    step_ctr = wp.zeros(1, dtype=wp.int32, device=device)

    extract_o, add_o, spce_bonded = bench_ewald._get_spce_kernels()
    drift_half, baoab_ou, inc_step = _get_langevin_kernels("float32")
    n_atoms = 3 * n_mol

    def _eval_forces() -> None:
        ewald_energy_forces_wp(
            pos_wp,
            ew_bufs,
            forces_wp=ew_bufs.forces,
            method=ew_method,
            compute_energy=False,
            compute_terms=False,
            dtype=np_dtype,
            device=device,
        )
        wp.launch(extract_o, dim=n_mol, inputs=[pos_wp, pos_o_wp, n_mol], device=device)
        lj_energy_forces_wp(
            pos_o_wp,
            forces_o_wp,
            energy_wp=e_lj_wp,
            box=box,
            epsilon=bench_ewald.SPCE_EPS_O_KJ_MOL,
            sigma=bench_ewald.SPCE_SIGMA_O_NM,
            rc=rc_nm,
            shifted=False,
            method=lj_method,
            compute_energy=False,
            cell_buffers=lj_bufs,
            grid=lj_grid,
            dtype=np_dtype,
            device=device,
        )
        wp.launch(add_o, dim=n_mol, inputs=[forces_o_wp, ew_bufs.forces, n_mol], device=device)
        wp.launch(
            spce_bonded,
            dim=n_mol,
            inputs=[
                pos_wp,
                ew_bufs.forces,
                scalar_t(bench_ewald.SPCE_R0_NM),
                scalar_t(bench_ewald.SPCE_K_BOND),
                scalar_t(bench_ewald.SPCE_THETA0_RAD),
                scalar_t(bench_ewald.SPCE_K_ANGLE),
                n_mol,
            ],
            device=device,
        )

    c1_melt = math.exp(-melt_gamma_inv_ps * dt_ps)
    c2_melt_sqrt_kt = math.sqrt(max(0.0, 1.0 - c1_melt * c1_melt) * KB_KJ_MOL_K * melt_temp_k)
    melt_seed = int(seed - 1)

    def _melt_step() -> None:
        verlet_step2_wp(vel_wp, ew_bufs.forces, masses_wp, dt_ps, dtype=np_dtype, device=device)
        wp.launch(drift_half, dim=n_atoms, inputs=[pos_wp, vel_wp, scalar_t(0.5 * dt_ps), n_atoms], device=device)
        wp.launch(
            baoab_ou,
            dim=n_atoms,
            inputs=[vel_wp, masses_wp, step_ctr, scalar_t(c1_melt), scalar_t(c2_melt_sqrt_kt), melt_seed, n_atoms],
            device=device,
        )
        wp.launch(inc_step, dim=1, inputs=[step_ctr], device=device)
        wp.launch(drift_half, dim=n_atoms, inputs=[pos_wp, vel_wp, scalar_t(0.5 * dt_ps), n_atoms], device=device)
        _eval_forces()
        verlet_step2_wp(vel_wp, ew_bufs.forces, masses_wp, dt_ps, dtype=np_dtype, device=device)

    _eval_forces()
    _melt_step()
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device) as cap_melt:
        _melt_step()
    graph_melt = cap_melt.graph
    for _ in range(melt_steps - 1):
        wp.capture_launch(graph_melt)
    wp.synchronize_device(device)
    pos_min = pos_wp.numpy().astype(np.float64)

    # --- OpenMM (CUDA mixed DeterministicForces when available, else CPU DeterministicForces) ---
    t_omm0 = time.perf_counter()
    omm_plat = openmm.Platform.getPlatformByName(omm_platform_name)
    if omm_platform_name == "CUDA":
        omm_props = {"Precision": "mixed", "DeterministicForces": "true"}
    elif omm_platform_name == "OpenCL":
        omm_props = {"Precision": "mixed"}
    else:
        omm_props = {"Threads": "1", "DeterministicForces": "true"}
    lang_integ = openmm.LangevinMiddleIntegrator(
        temp_k * unit.kelvin,
        gamma_inv_ps / unit.picosecond,
        dt_ps * unit.picosecond,
    )
    lang_integ.setRandomNumberSeed(int(seed))
    ctx_nvt = openmm.Context(omm_sys, lang_integ, omm_plat, omm_props)
    ctx_nvt.setPositions(pos_min)
    ctx_nvt.setVelocities(vel0)
    lang_integ.step(nvt_steps)
    st_eq = ctx_nvt.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
    pos_eq_omm = np.asarray(
        st_eq.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64
    )
    vel_eq_omm = np.asarray(
        st_eq.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        dtype=np.float64,
    )
    vel_eq_omm -= np.sum(masses[:, None] * vel_eq_omm, axis=0, keepdims=True) / float(np.sum(masses))
    ke_eq_om = 0.5 * float(np.sum(masses[:, None] * (vel_eq_omm * vel_eq_omm)))
    vel_eq_omm *= math.sqrt((0.5 * dof * KB_KJ_MOL_K * temp_k) / max(ke_eq_om, 1e-12))
    del ctx_nvt, lang_integ

    nve_integ = openmm.VerletIntegrator(dt_ps * unit.picosecond)
    ctx_nve = openmm.Context(omm_sys, nve_integ, omm_plat, omm_props)
    ctx_nve.setPositions(pos_eq_omm)
    ctx_nve.setVelocities(vel_eq_omm)
    settle_samples = 60
    settle_stride = 50
    for round_idx in range(6):
        t_win_om: list[float] = []
        for _ in range(settle_samples):
            nve_integ.step(settle_stride)
            st_win = ctx_nve.getState(getEnergy=True, enforcePeriodicBox=False)
            ke_win = st_win.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            t_win_om.append((2.0 * ke_win) / (dof * KB_KJ_MOL_K))
        t_mean_om = float(np.mean(t_win_om))
        if (round_idx >= 1 and 299.0 <= t_mean_om <= 301.0) or round_idx == 5:
            break
        st_settle = ctx_nve.getState(getVelocities=True, enforcePeriodicBox=False)
        v_settle_om = np.asarray(
            st_settle.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
            dtype=np.float64,
        )
        v_settle_om -= np.sum(masses[:, None] * v_settle_om, axis=0, keepdims=True) / float(np.sum(masses))
        ke_v_om = 0.5 * float(np.sum(masses[:, None] * (v_settle_om * v_settle_om)))
        d_ke_om = 2.0 * 0.5 * dof * KB_KJ_MOL_K * (temp_k - t_mean_om)
        scale_om = math.sqrt(max(0.5, min(1.5, (ke_v_om + d_ke_om) / max(ke_v_om, 1e-12))))
        v_settle_om *= scale_om
        ctx_nve.setVelocities(v_settle_om)
    st_prod0 = ctx_nve.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
    pos_prod0_om = np.asarray(
        st_prod0.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64
    )
    e0_om = st_prod0.getPotentialEnergy().value_in_unit(
        unit.kilojoule_per_mole
    ) + st_prod0.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
    n_frames = nve_steps // sample_stride + 1
    omm_o_frames = np.empty((n_frames, n_mol, 3), dtype=np.float64)
    omm_temps: list[float] = []
    omm_o_frames[0] = pos_prod0_om[0::3]
    ef_om = e0_om
    for f_idx in range(1, n_frames):
        nve_integ.step(sample_stride)
        st = ctx_nve.getState(getPositions=True, getEnergy=True, enforcePeriodicBox=False)
        p_all = np.asarray(
            st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64
        )
        omm_o_frames[f_idx] = p_all[0::3]
        ke = st.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
        omm_temps.append((2.0 * ke) / (dof * KB_KJ_MOL_K))
        if f_idx == n_frames - 1:
            ef_om = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) + ke
    del ctx_nve, nve_integ
    omm_elapsed = time.perf_counter() - t_omm0
    omm_rel_drift = abs(ef_om - e0_om) / max(1.0, abs(e0_om))

    # --- atoms (Warp f32 CSR-deterministic CUDA-graph BAOAB NVT -> Velocity-Verlet NVE) ---
    t_at0 = time.perf_counter()
    wp.copy(pos_wp, wp.array(np.ascontiguousarray(pos_min, dtype=np_dtype), dtype=vec_t, device=device))
    wp.copy(vel_wp, wp.array(np.ascontiguousarray(vel0, dtype=np_dtype), dtype=vec_t, device=device))
    step_ctr.zero_()

    c1 = math.exp(-gamma_inv_ps * dt_ps)
    c2_sqrt_kt = math.sqrt(max(0.0, 1.0 - c1 * c1) * KB_KJ_MOL_K * temp_k)

    def _baoab_step() -> None:
        verlet_step2_wp(vel_wp, ew_bufs.forces, masses_wp, dt_ps, dtype=np_dtype, device=device)
        wp.launch(drift_half, dim=n_atoms, inputs=[pos_wp, vel_wp, scalar_t(0.5 * dt_ps), n_atoms], device=device)
        wp.launch(
            baoab_ou,
            dim=n_atoms,
            inputs=[vel_wp, masses_wp, step_ctr, scalar_t(c1), scalar_t(c2_sqrt_kt), int(seed), n_atoms],
            device=device,
        )
        wp.launch(inc_step, dim=1, inputs=[step_ctr], device=device)
        wp.launch(drift_half, dim=n_atoms, inputs=[pos_wp, vel_wp, scalar_t(0.5 * dt_ps), n_atoms], device=device)
        _eval_forces()
        verlet_step2_wp(vel_wp, ew_bufs.forces, masses_wp, dt_ps, dtype=np_dtype, device=device)

    def _nve_step() -> None:
        verlet_step1_wp(
            pos_wp,
            vel_wp,
            ew_bufs.forces,
            masses_wp,
            dt_ps,
            box=box,
            wrap_positions=False,
            dtype=np_dtype,
            device=device,
        )
        _eval_forces()
        verlet_step2_wp(vel_wp, ew_bufs.forces, masses_wp, dt_ps, dtype=np_dtype, device=device)

    _eval_forces()
    _baoab_step()
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device) as cap_nvt:
        _baoab_step()
    graph_nvt = cap_nvt.graph
    for _ in range(nvt_steps - 1):
        wp.capture_launch(graph_nvt)
    wp.synchronize_device(device)

    vel_eq_np = vel_wp.numpy().astype(np.float64)
    vel_eq_np -= np.sum(masses[:, None] * vel_eq_np, axis=0, keepdims=True) / float(np.sum(masses))
    ke_eq_at = 0.5 * float(np.sum(masses[:, None] * (vel_eq_np * vel_eq_np)))
    vel_eq_np *= math.sqrt((0.5 * dof * KB_KJ_MOL_K * temp_k) / max(ke_eq_at, 1e-12))
    wp.copy(vel_wp, wp.array(np.ascontiguousarray(vel_eq_np, dtype=np_dtype), dtype=vec_t, device=device))

    _eval_forces()
    _nve_step()
    wp.synchronize_device(device)
    with wp.ScopedCapture(device=device) as cap_nve:
        _nve_step()
    graph_nve = cap_nve.graph

    for round_idx in range(6):
        t_win_at: list[float] = []
        for s_idx in range(settle_samples):
            n_sub = (settle_stride - 1) if (round_idx == 0 and s_idx == 0) else settle_stride
            for _ in range(n_sub):
                wp.capture_launch(graph_nve)
            wp.synchronize_device(device)
            v_win_at = vel_wp.numpy().astype(np.float64)
            t_win_at.append(float(np.sum(masses[:, None] * (v_win_at * v_win_at))) / (dof * KB_KJ_MOL_K))
        t_mean_at = float(np.mean(t_win_at))
        if (round_idx >= 1 and 299.0 <= t_mean_at <= 301.0) or round_idx == 5:
            break
        v_settle_at = vel_wp.numpy().astype(np.float64)
        v_settle_at -= np.sum(masses[:, None] * v_settle_at, axis=0, keepdims=True) / float(np.sum(masses))
        ke_settle_at = 0.5 * float(np.sum(masses[:, None] * (v_settle_at * v_settle_at)))
        d_ke_at = 2.0 * 0.5 * dof * KB_KJ_MOL_K * (temp_k - t_mean_at)
        scale_at = math.sqrt(max(0.5, min(1.5, (ke_settle_at + d_ke_at) / max(ke_settle_at, 1e-12))))
        v_settle_at *= scale_at
        wp.copy(vel_wp, wp.array(np.ascontiguousarray(v_settle_at, dtype=np_dtype), dtype=vec_t, device=device))

    at_o_frames = np.empty((n_frames, n_mol, 3), dtype=np.float64)
    at_temps: list[float] = []
    pos_at0 = pos_wp.numpy().astype(np.float64)
    vel_at0 = vel_wp.numpy().astype(np.float64)
    at_o_frames[0] = pos_at0[0::3]
    e0_at, _ = bench_ewald._total_energy_and_temp_f64(
        pos_at0, vel_at0, masses, charges, exclusions, box, alpha, rc_nm, kmax, device
    )

    _eval_forces()
    for _ in range(sample_stride):
        wp.capture_launch(graph_nve)
    wp.synchronize_device(device)
    at_o_frames[1] = pos_wp.numpy().astype(np.float64)[0::3]
    v_np = vel_wp.numpy().astype(np.float64)
    at_temps.append((float(np.sum(masses[:, None] * (v_np * v_np)))) / (dof * KB_KJ_MOL_K))

    for f_idx in range(2, n_frames):
        for _ in range(sample_stride):
            wp.capture_launch(graph_nve)
        wp.synchronize_device(device)
        at_o_frames[f_idx] = pos_wp.numpy().astype(np.float64)[0::3]
        v_np = vel_wp.numpy().astype(np.float64)
        at_temps.append((float(np.sum(masses[:, None] * (v_np * v_np)))) / (dof * KB_KJ_MOL_K))
    at_elapsed = time.perf_counter() - t_at0
    ef_at, _ = bench_ewald._total_energy_and_temp_f64(
        pos_wp.numpy().astype(np.float64),
        vel_wp.numpy().astype(np.float64),
        masses,
        charges,
        exclusions,
        box,
        alpha,
        rc_nm,
        kmax,
        device,
    )
    at_rel_drift = abs(ef_at - e0_at) / max(1.0, abs(e0_at))

    r_centers, g_r_at, r1_at, gr1_at, rmin1_at, grmin1_at = _compute_goo(at_o_frames, box)
    _, g_r_om, r1_om, gr1_om, rmin1_om, grmin1_om = _compute_goo(omm_o_frames, box)
    d_at, r2_d_at, taus, msd_at = _compute_self_diffusion(
        at_o_frames, frame_dt_ps, fit_min_ps=fit_min, fit_max_ps=fit_max
    )
    d_om, r2_d_om, _, msd_om = _compute_self_diffusion(
        omm_o_frames, frame_dt_ps, fit_min_ps=fit_min, fit_max_ps=fit_max
    )
    t_nve_at = float(np.mean(at_temps))
    t_nve_om = float(np.mean(omm_temps))

    return {
        "seed": seed,
        "box_nm": list(box),
        "_curves": {
            "r_nm": r_centers,
            "g_at": g_r_at,
            "g_om": g_r_om,
            "tau_ps": taus,
            "msd_at": msd_at,
            "msd_om": msd_om,
        },
        "atoms": {
            "elapsed_s": at_elapsed,
            "r1_nm": r1_at,
            "g_r1": gr1_at,
            "r_min1_nm": rmin1_at,
            "g_rmin1": grmin1_at,
            "D_cm2_s": d_at,
            "msd_r2": r2_d_at,
            "temp_nve_mean_k": t_nve_at,
            "rel_energy_drift": at_rel_drift,
        },
        "openmm": {
            "elapsed_s": omm_elapsed,
            "r1_nm": r1_om,
            "g_r1": gr1_om,
            "r_min1_nm": rmin1_om,
            "g_rmin1": grmin1_om,
            "D_cm2_s": d_om,
            "msd_r2": r2_d_om,
            "temp_nve_mean_k": t_nve_om,
            "rel_energy_drift": omm_rel_drift,
        },
    }


def run_f10c_spce_rdf_diffusion(*, mode: str = "full", device: str = "cuda:0") -> dict[str, Any]:
    """F10c: NVT->NVE flexible SPC/E `g_OO(r)` & `D` vs OpenMM (K=5 independent seeds in full mode)."""
    wp.init()
    if mode == "fast":
        n_mol, nvt_steps, nve_steps, fit_min, fit_max = 256, 20_000, 60_000, 2.0, 15.0
        seeds = [20261124]
    else:
        n_mol, nvt_steps, nve_steps, fit_min, fit_max = 256, 20_000, 80_000, 2.0, 18.0
        seeds = [20261124, 20261125, 20261126, 20261127, 20261128]
    sample_stride = 50
    dt_ps = bench_ewald.SPCE_DT_PS  # 0.001 ps (1 fs)
    omm_plat_name = _preferred_openmm_gpu_platform()
    # In fast mode keep single-thread deterministic CPU if CUDA unavailable; prefer CUDA when present.
    if omm_plat_name == "OpenCL":
        omm_plat_name = "CPU"

    per_seed = [
        _run_single_spce_seed(
            s,
            n_mol=n_mol,
            nvt_steps=nvt_steps,
            nve_steps=nve_steps,
            sample_stride=sample_stride,
            dt_ps=dt_ps,
            fit_min=fit_min,
            fit_max=fit_max,
            device=device,
            omm_platform_name=omm_plat_name,
        )
        for s in seeds
    ]
    box = per_seed[0]["box_nm"]
    r_nm_curve = per_seed[0]["_curves"]["r_nm"]
    g_at_stack = np.stack([r["_curves"]["g_at"] for r in per_seed], axis=0)
    g_om_stack = np.stack([r["_curves"]["g_om"] for r in per_seed], axis=0)
    tau_curve = per_seed[0]["_curves"]["tau_ps"]
    msd_at_stack = np.stack([r["_curves"]["msd_at"] for r in per_seed], axis=0)
    msd_om_stack = np.stack([r["_curves"]["msd_om"] for r in per_seed], axis=0)
    k_seeds = len(seeds)
    t_crit = float(scipy_stats.t.ppf(0.975, df=k_seeds - 1)) if k_seeds > 1 else 0.0
    g_at_ci = (
        t_crit * np.std(g_at_stack, axis=0, ddof=1) / math.sqrt(k_seeds)
        if k_seeds > 1
        else np.zeros_like(r_nm_curve)
    )
    g_om_ci = (
        t_crit * np.std(g_om_stack, axis=0, ddof=1) / math.sqrt(k_seeds)
        if k_seeds > 1
        else np.zeros_like(r_nm_curve)
    )
    curves = {
        "r_nm": [float(x) for x in r_nm_curve],
        "g_atoms_mean": [float(x) for x in np.mean(g_at_stack, axis=0)],
        "g_atoms_ci95": [float(x) for x in g_at_ci],
        "g_openmm_mean": [float(x) for x in np.mean(g_om_stack, axis=0)],
        "g_openmm_ci95": [float(x) for x in g_om_ci],
        "tau_ps": [float(x) for x in tau_curve],
        "msd_atoms_mean": [float(x) for x in np.mean(msd_at_stack, axis=0)],
        "msd_openmm_mean": [float(x) for x in np.mean(msd_om_stack, axis=0)],
    }
    per_seed_clean = [{k: v for k, v in r.items() if k != "_curves"} for r in per_seed]

    d_stats = _summarize_multiseed_pair(
        [r["atoms"]["D_cm2_s"] for r in per_seed_clean],
        [r["openmm"]["D_cm2_s"] for r in per_seed_clean],
    )
    gr1_stats = _summarize_multiseed_pair(
        [r["atoms"]["g_r1"] for r in per_seed_clean],
        [r["openmm"]["g_r1"] for r in per_seed_clean],
    )
    r1_stats = _summarize_multiseed_pair(
        [r["atoms"]["r1_nm"] for r in per_seed_clean],
        [r["openmm"]["r1_nm"] for r in per_seed_clean],
    )
    rmin1_stats = _summarize_multiseed_pair(
        [r["atoms"]["r_min1_nm"] for r in per_seed_clean],
        [r["openmm"]["r_min1_nm"] for r in per_seed_clean],
    )
    grmin1_stats = _summarize_multiseed_pair(
        [r["atoms"]["g_rmin1"] for r in per_seed_clean],
        [r["openmm"]["g_rmin1"] for r in per_seed_clean],
    )
    temp_stats = _summarize_multiseed_pair(
        [r["atoms"]["temp_nve_mean_k"] for r in per_seed_clean],
        [r["openmm"]["temp_nve_mean_k"] for r in per_seed_clean],
    )
    drift_stats = _summarize_multiseed_pair(
        [r["atoms"]["rel_energy_drift"] for r in per_seed_clean],
        [r["openmm"]["rel_energy_drift"] for r in per_seed_clean],
    )

    r1_at = r1_stats["atoms"]["mean"]
    r1_om = r1_stats["openmm"]["mean"]
    gr1_at = gr1_stats["atoms"]["mean"]
    gr1_om = gr1_stats["openmm"]["mean"]
    d_at = d_stats["atoms"]["mean"]
    d_om = d_stats["openmm"]["mean"]
    t_nve_at = temp_stats["atoms"]["mean"]
    t_nve_om = temp_stats["openmm"]["mean"]

    rel_d_diff = abs(d_at - d_om) / d_om
    rel_d_lim = 0.45 if mode == "fast" else 0.20
    # Finite-box (M=216..256) flexible amber14/spce.xml SPC/E has D ~ 1.5-2.2e-5 cm^2/s (vs rigid D_inf ~ 2.5e-5).
    d_min, d_max = (1.3e-5, 4.0e-5) if mode == "fast" else (1.3e-5, 3.6e-5)
    passed = (
        abs(r1_at - r1_om) <= 0.008
        and 0.268 <= r1_at <= 0.282
        and abs(gr1_at - gr1_om) <= 0.25
        and rel_d_diff <= rel_d_lim
        and d_min <= d_at <= d_max
        and 290.0 <= t_nve_at <= 310.0
        and 290.0 <= t_nve_om <= 310.0
    )
    return {
        "passed": bool(passed),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "openmm_platform": omm_plat_name,
        "n_molecules": n_mol,
        "box_nm": box,
        "nvt_ps": nvt_steps * dt_ps,
        "nve_ps": nve_steps * dt_ps,
        "atoms": {
            "elapsed_s": float(sum(r["atoms"]["elapsed_s"] for r in per_seed_clean)),
            "r1_nm": r1_at,
            "g_r1": gr1_at,
            "r_min1_nm": rmin1_stats["atoms"]["mean"],
            "g_rmin1": grmin1_stats["atoms"]["mean"],
            "D_cm2_s": d_at,
            "msd_r2": float(np.mean([r["atoms"]["msd_r2"] for r in per_seed_clean])),
            "temp_nve_mean_k": t_nve_at,
            "rel_energy_drift": drift_stats["atoms"]["mean"],
        },
        "openmm": {
            "elapsed_s": float(sum(r["openmm"]["elapsed_s"] for r in per_seed_clean)),
            "r1_nm": r1_om,
            "g_r1": gr1_om,
            "r_min1_nm": rmin1_stats["openmm"]["mean"],
            "g_rmin1": grmin1_stats["openmm"]["mean"],
            "D_cm2_s": d_om,
            "msd_r2": float(np.mean([r["openmm"]["msd_r2"] for r in per_seed_clean])),
            "temp_nve_mean_k": t_nve_om,
            "rel_energy_drift": drift_stats["openmm"]["mean"],
        },
        "diffs": {
            "abs_dr1_nm": abs(r1_at - r1_om),
            "abs_dg_r1": abs(gr1_at - gr1_om),
            "rel_d_diff": rel_d_diff,
        },
        "curves": curves,
        "multiseed": {
            "D_cm2_s": d_stats,
            "g_r1": gr1_stats,
            "r1_nm": r1_stats,
            "temp_nve_mean_k": temp_stats,
            "rel_energy_drift": drift_stats,
            "per_seed": per_seed_clean,
        },
        "thresholds": {
            "abs_dr1_nm_le": 0.008,
            "r1_range_nm": [0.268, 0.282],
            "abs_dg_r1_le": 0.25,
            "rel_d_diff_le": rel_d_lim,
            "D_range_cm2_s": [d_min, d_max],
            "temp_nve_range_k": [290.0, 310.0],
        },
    }


# ---------------------------------------------------------------------------
# F10d — Alanine Dipeptide (phi, psi) Ramachandran vs OpenMM 8.6.1
# ---------------------------------------------------------------------------


def _compute_dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> np.ndarray:
    """Vectorized signed dihedral angle in [-180, 180) matching Amber/IUPAC convention."""
    b1 = p1 - p0
    b2 = p2 - p1
    b3 = p3 - p2
    b2_norm = np.linalg.norm(b2, axis=-1, keepdims=True)
    b2_hat = b2 / b2_norm
    m = np.cross(b1, b2)
    n = np.cross(b2, b3)
    m_hat = m / np.linalg.norm(m, axis=-1, keepdims=True)
    n_hat = n / np.linalg.norm(n, axis=-1, keepdims=True)
    x = np.sum(m_hat * n_hat, axis=-1)
    y = np.sum(b2_hat * np.cross(m_hat, n_hat), axis=-1)
    return np.degrees(np.arctan2(y, x))


def _ramachandran_metrics(
    phi_at: np.ndarray,
    psi_at: np.ndarray,
    phi_om: np.ndarray,
    psi_om: np.ndarray,
    *,
    include_hist: bool = False,
) -> dict[str, Any]:
    edges = np.linspace(-180.0, 180.0, 19)
    h_at, _, _ = np.histogram2d(phi_at, psi_at, bins=(edges, edges))
    h_om, _, _ = np.histogram2d(phi_om, psi_om, bins=(edges, edges))
    p_at = h_at.ravel() / float(np.sum(h_at))
    p_om = h_om.ravel() / float(np.sum(h_om))
    l1_dist = float(np.sum(np.abs(p_at - p_om)))

    p_s = (h_at.ravel() + 1e-6) / float(np.sum(h_at) + 1e-6 * h_at.size)
    q_s = (h_om.ravel() + 1e-6) / float(np.sum(h_om) + 1e-6 * h_om.size)
    m_s = 0.5 * (p_s + q_s)
    jsd_nats = float(
        0.5 * np.sum(p_s * np.log(p_s / m_s)) + 0.5 * np.sum(q_s * np.log(q_s / m_s))
    )

    def _basins(phi: np.ndarray, psi: np.ndarray) -> dict[str, float]:
        alpha_r = (phi < 0.0) & (psi >= -120.0) & (psi < 50.0)
        c7eq_beta = (phi < 0.0) & (~alpha_r)
        c7ax_other = phi >= 0.0
        return {
            "C7eq_beta": float(np.mean(c7eq_beta)),
            "alpha_R": float(np.mean(alpha_r)),
            "C7ax_other": float(np.mean(c7ax_other)),
        }

    b_at = _basins(phi_at, psi_at)
    b_om = _basins(phi_om, psi_om)
    out: dict[str, Any] = {
        "jsd_nats": jsd_nats,
        "l1_distance": l1_dist,
        "atoms_basins": b_at,
        "openmm_basins": b_om,
        "abs_diff_C7eq_beta": abs(b_at["C7eq_beta"] - b_om["C7eq_beta"]),
        "abs_diff_alpha_R": abs(b_at["alpha_R"] - b_om["alpha_R"]),
        "abs_diff_C7ax_other": abs(b_at["C7ax_other"] - b_om["C7ax_other"]),
    }
    if include_hist:
        out["bin_edges_deg"] = [float(e) for e in edges]
        out["hist_atoms"] = (h_at / float(np.sum(h_at))).tolist()
        out["hist_openmm"] = (h_om / float(np.sum(h_om))).tolist()
    return out


def run_f10d_ala2_ramachandran(*, mode: str = "full", device: str = "cuda:0") -> dict[str, Any]:
    """F10d: Batched L-Ala2 Ramachandran `(phi, psi)` vs OpenMM (K=5 independent seeds in full mode)."""
    wp.init()
    if mode == "fast":
        n_rep, total_steps, burn_steps, stride = 48, 40_000, 5_000, 50
        seeds = [20261124]
    else:
        n_rep, total_steps, burn_steps, stride = 64, 150_000, 20_000, 100
        seeds = [20261124, 20261125, 20261126, 20261127, 20261128]
    dt_ps = 0.001
    temp_k = 300.0
    gamma_inv_ps = 1.0
    omm_plat_name = _preferred_openmm_gpu_platform()
    omm_plat = openmm.Platform.getPlatformByName(omm_plat_name)
    omm_props = {"Precision": "single"} if omm_plat_name in ("CUDA", "OpenCL") else {}

    amber_sys, masses, pos_min, single_omm_sys = _build_true_l_ala2(perturb_seed=None)
    n_per = amber_sys.n_atoms
    pos0_batch = np.broadcast_to(pos_min[None, :, :], (n_rep, n_per, 3)).copy()
    v_sig = np.sqrt(KB_KJ_MOL_K * temp_k / masses)[None, :, None]

    # Build batched OpenMM system once and reuse across seeds.
    batched_omm = openmm.System()
    bf = openmm.HarmonicBondForce()
    af = openmm.HarmonicAngleForce()
    tf = openmm.PeriodicTorsionForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.CutoffNonPeriodic)
    nb.setCutoffDistance(2.0)
    # Match atoms' vacuum NoCutoff Hamiltonian instead of OpenMM's default RF=78.3 water dielectric.
    nb.setReactionFieldDielectric(1.0)

    src_b = src_a = src_t = src_nb = None
    for f_idx in range(single_omm_sys.getNumForces()):
        f = single_omm_sys.getForce(f_idx)
        if isinstance(f, openmm.HarmonicBondForce):
            src_b = f
        elif isinstance(f, openmm.HarmonicAngleForce):
            src_a = f
        elif isinstance(f, openmm.PeriodicTorsionForce):
            src_t = f
        elif isinstance(f, openmm.NonbondedForce):
            src_nb = f
    assert src_b and src_a and src_t and src_nb
    m_single = [single_omm_sys.getParticleMass(i) for i in range(n_per)]
    b_single = [src_b.getBondParameters(i) for i in range(src_b.getNumBonds())]
    a_single = [src_a.getAngleParameters(i) for i in range(src_a.getNumAngles())]
    t_single = [src_t.getTorsionParameters(i) for i in range(src_t.getNumTorsions())]
    nb_p = [src_nb.getParticleParameters(i) for i in range(src_nb.getNumParticles())]
    nb_e = [src_nb.getExceptionParameters(i) for i in range(src_nb.getNumExceptions())]

    grid_n = math.ceil(n_rep ** (1.0 / 3.0))
    pos_om0 = np.empty((n_rep, n_per, 3), dtype=np.float64)
    for rep in range(n_rep):
        off = rep * n_per
        for m in m_single:
            batched_omm.addParticle(m)
        for i, j, r0, k in b_single:
            bf.addBond(off + i, off + j, r0, k)
        for i, j, k, th0, kth in a_single:
            af.addAngle(off + i, off + j, off + k, th0, kth)
        for i, j, k, l_idx, mult, ph, kp in t_single:
            tf.addTorsion(off + i, off + j, off + k, off + l_idx, mult, ph, kp)
        for q, sig, eps in nb_p:
            nb.addParticle(q, sig, eps)
        for i, j, qp, sig, eps in nb_e:
            nb.addException(off + i, off + j, qp, sig, eps)
        ix = rep % grid_n
        iy = (rep // grid_n) % grid_n
        iz = rep // (grid_n * grid_n)
        # 100 nm grid spacing prevents diffusing Langevin replicas from entering OpenMM's 2 nm cutoff.
        pos_om0[rep] = pos0_batch[rep] + np.array([ix, iy, iz], dtype=np.float64) * 100.0
    batched_omm.addForce(bf)
    batched_omm.addForce(af)
    batched_omm.addForce(tf)
    batched_omm.addForce(nb)

    np_dtype = np.float32
    scalar_t: Any = wp.float32
    vec_t: Any = wp.vec3f
    bufs = AmberBuffers.from_replicas(amber_sys, n_rep, dtype=np_dtype, device=device)
    masses_wp = wp.array(
        np.tile(masses, n_rep).astype(np_dtype, copy=False), dtype=scalar_t, device=device
    )
    drift_half, baoab_ou, inc_step = _get_langevin_kernels("float32")
    n_total = n_rep * n_per
    c1 = math.exp(-gamma_inv_ps * dt_ps)
    c2_sqrt_kt = math.sqrt(max(0.0, 1.0 - c1 * c1) * KB_KJ_MOL_K * temp_k)
    prod_steps = total_steps - burn_steps
    n_samples = prod_steps // stride

    at_elapsed_total = 0.0
    om_elapsed_total = 0.0
    phi_at_all: list[np.ndarray] = []
    psi_at_all: list[np.ndarray] = []
    phi_om_all: list[np.ndarray] = []
    psi_om_all: list[np.ndarray] = []
    per_seed_metrics: list[dict[str, Any]] = []
    min_inter_replica_dists: list[float] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        vel0_batch = rng.normal(0.0, 1.0, size=(n_rep, n_per, 3)) * v_sig

        # --- atoms (Warp f32 BAOAB with CUDA Graph) ---
        t_at0 = time.perf_counter()
        pos_wp = wp.array(
            np.ascontiguousarray(pos0_batch.reshape(-1, 3), dtype=np_dtype), dtype=vec_t, device=device
        )
        vel_wp = wp.array(
            np.ascontiguousarray(vel0_batch.reshape(-1, 3), dtype=np_dtype), dtype=vec_t, device=device
        )
        step_ctr = wp.zeros(1, dtype=wp.int32, device=device)

        def _eval_amber(p_arr: Any = pos_wp) -> None:
            amber_energy_forces_wp(
                p_arr,
                bufs,
                box=None,
                rc=None,
                compute_energy=False,
                compute_terms=False,
                dtype=np_dtype,
                device=device,
            )

        def _baoab_ala2(
            p_arr: Any = pos_wp,
            v_arr: Any = vel_wp,
            ctr: Any = step_ctr,
            cur_seed: int = int(seed),
        ) -> None:
            verlet_step2_wp(v_arr, bufs.forces, masses_wp, dt_ps, dtype=np_dtype, device=device)
            wp.launch(drift_half, dim=n_total, inputs=[p_arr, v_arr, scalar_t(0.5 * dt_ps), n_total], device=device)
            wp.launch(
                baoab_ou,
                dim=n_total,
                inputs=[v_arr, masses_wp, ctr, scalar_t(c1), scalar_t(c2_sqrt_kt), cur_seed, n_total],
                device=device,
            )
            wp.launch(inc_step, dim=1, inputs=[ctr], device=device)
            wp.launch(drift_half, dim=n_total, inputs=[p_arr, v_arr, scalar_t(0.5 * dt_ps), n_total], device=device)
            _eval_amber(p_arr)
            verlet_step2_wp(v_arr, bufs.forces, masses_wp, dt_ps, dtype=np_dtype, device=device)

        _eval_amber()
        _baoab_ala2()
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as cap_ala:
            _baoab_ala2()
        graph_ala = cap_ala.graph
        for _ in range(burn_steps - 1):
            wp.capture_launch(graph_ala)
        wp.synchronize_device(device)

        phi_at_list: list[np.ndarray] = []
        psi_at_list: list[np.ndarray] = []
        for _ in range(n_samples):
            for _ in range(stride):
                wp.capture_launch(graph_ala)
            wp.synchronize_device(device)
            p = pos_wp.numpy().astype(np.float64).reshape(n_rep, n_per, 3)
            phi_at_list.append(_compute_dihedral_deg(p[:, 4], p[:, 6], p[:, 8], p[:, 14]))
            psi_at_list.append(_compute_dihedral_deg(p[:, 6], p[:, 8], p[:, 14], p[:, 16]))
        at_elapsed_total += time.perf_counter() - t_at0
        phi_at_s = np.concatenate(phi_at_list)
        psi_at_s = np.concatenate(psi_at_list)

        # --- OpenMM matched batched L-Ala2 replicas ---
        t_om0 = time.perf_counter()
        omm_integ = openmm.LangevinMiddleIntegrator(
            temp_k * unit.kelvin,
            gamma_inv_ps / unit.picosecond,
            dt_ps * unit.picosecond,
        )
        omm_integ.setRandomNumberSeed(int(seed))
        ctx_omm = openmm.Context(batched_omm, omm_integ, omm_plat, omm_props)
        ctx_omm.setPositions(pos_om0.reshape(-1, 3))
        ctx_omm.setVelocities(vel0_batch.reshape(-1, 3))
        omm_integ.step(burn_steps)

        phi_om_list: list[np.ndarray] = []
        psi_om_list: list[np.ndarray] = []
        for _ in range(n_samples):
            omm_integ.step(stride)
            st = ctx_omm.getState(getPositions=True)
            p = np.asarray(
                st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64
            ).reshape(n_rep, n_per, 3)
            phi_om_list.append(_compute_dihedral_deg(p[:, 4], p[:, 6], p[:, 8], p[:, 14]))
            psi_om_list.append(_compute_dihedral_deg(p[:, 6], p[:, 8], p[:, 14], p[:, 16]))
        om_elapsed_total += time.perf_counter() - t_om0
        # Verify zero inter-replica interactions at trajectory end (min COM separation >> 2.0 nm cutoff).
        coms = np.mean(p, axis=1)
        if n_rep > 1:
            cdiff = coms[:, None, :] - coms[None, :, :]
            cdist = np.linalg.norm(cdiff, axis=2)
            np.fill_diagonal(cdist, np.inf)
            min_inter_replica_dists.append(float(np.min(cdist)))
        del ctx_omm, omm_integ

        phi_om_s = np.concatenate(phi_om_list)
        psi_om_s = np.concatenate(psi_om_list)
        per_seed_metrics.append({"seed": seed, **_ramachandran_metrics(phi_at_s, psi_at_s, phi_om_s, psi_om_s)})
        phi_at_all.append(phi_at_s)
        psi_at_all.append(psi_at_s)
        phi_om_all.append(phi_om_s)
        psi_om_all.append(psi_om_s)

    phi_at = np.concatenate(phi_at_all)
    psi_at = np.concatenate(psi_at_all)
    phi_om = np.concatenate(phi_om_all)
    psi_om = np.concatenate(psi_om_all)
    pooled_metrics = _ramachandran_metrics(phi_at, psi_at, phi_om, psi_om, include_hist=True)

    multiseed = {
        "jsd_nats": _summarize_sample([m["jsd_nats"] for m in per_seed_metrics]),
        "l1_distance": _summarize_sample([m["l1_distance"] for m in per_seed_metrics]),
        "C7eq_beta": _summarize_multiseed_pair(
            [m["atoms_basins"]["C7eq_beta"] for m in per_seed_metrics],
            [m["openmm_basins"]["C7eq_beta"] for m in per_seed_metrics],
        ),
        "alpha_R": _summarize_multiseed_pair(
            [m["atoms_basins"]["alpha_R"] for m in per_seed_metrics],
            [m["openmm_basins"]["alpha_R"] for m in per_seed_metrics],
        ),
        "C7ax_other": _summarize_multiseed_pair(
            [m["atoms_basins"]["C7ax_other"] for m in per_seed_metrics],
            [m["openmm_basins"]["C7ax_other"] for m in per_seed_metrics],
        ),
        "per_seed": per_seed_metrics,
    }

    jsd_lim = 0.05 if mode == "fast" else 0.03
    l1_lim = 0.25 if mode == "fast" else 0.18
    pop_lim = 0.06 if mode == "fast" else 0.04
    passed = (
        pooled_metrics["jsd_nats"] <= jsd_lim
        and pooled_metrics["l1_distance"] <= l1_lim
        and pooled_metrics["abs_diff_C7eq_beta"] <= pop_lim
        and pooled_metrics["abs_diff_alpha_R"] <= pop_lim
    )
    return {
        "passed": bool(passed),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "openmm_platform": omm_plat_name,
        "n_replicas": n_rep,
        "steps_per_replica": total_steps,
        "aggregate_ns_per_seed": n_rep * total_steps * dt_ps * 1e-3,
        "aggregate_ns": len(seeds) * n_rep * total_steps * dt_ps * 1e-3,
        "n_frames_per_engine": int(phi_at.size),
        "openmm_lattice_spacing_nm": 100.0,
        "min_inter_replica_dist_nm": float(min(min_inter_replica_dists)) if min_inter_replica_dists else float("inf"),
        "atoms_elapsed_s": at_elapsed_total,
        "openmm_elapsed_s": om_elapsed_total,
        **pooled_metrics,
        "multiseed": multiseed,
        "thresholds": {"jsd_le": jsd_lim, "l1_le": l1_lim, "basin_diff_le": pop_lim},
    }


# ---------------------------------------------------------------------------
# F10f — FP32 vs FP64 Error Distributions & lj_fp_bound
# ---------------------------------------------------------------------------


def _quantiles(arr: np.ndarray) -> dict[str, float]:
    return {
        "median": float(np.median(arr)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "rms": float(np.sqrt(np.mean(arr * arr))),
    }


def _load_nist_spce_config1() -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, list[tuple[int, int]]]:
    data_file = _REPO_ROOT / "tests" / "data" / "nist_spce" / "spce_sample_config_periodic1.txt"
    lines = data_file.read_text(encoding="utf-8").splitlines()
    box = tuple(float(x) * 0.1 for x in lines[0].split())
    n_mol = int(lines[1].strip())
    pos = np.empty((3 * n_mol, 3), dtype=np.float64)
    charges = np.empty(3 * n_mol, dtype=np.float64)
    for idx, line in enumerate(lines[2:]):
        parts = line.split()
        pos[idx] = (float(parts[1]) * 0.1, float(parts[2]) * 0.1, float(parts[3]) * 0.1)
        charges[idx] = -0.8476 if parts[4] == "O" else 0.4238
    excl = [
        pair
        for m in range(n_mol)
        for pair in ((3 * m, 3 * m + 1), (3 * m, 3 * m + 2), (3 * m + 1, 3 * m + 2))
    ]
    return (box[0], box[1], box[2]), pos, charges, excl


def _decimal_lj_forces_open(
    pos: np.ndarray,
    epsilon: float,
    sigma: float,
    rc: float,
) -> tuple[np.ndarray, float, int]:
    """80-digit exact Decimal open-boundary LJ forces (`a_d = 0`), min pair distance, and max neighbors."""
    n = pos.shape[0]
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        eps_d = Decimal(float(epsilon))
        sig2_d = Decimal(float(sigma)) ** 2
        rc2_d = Decimal(float(rc)) ** 2
        c24_d = Decimal(24) * eps_d
        c2_d = Decimal(2)
        coords = [
            (Decimal(float(pos[i, 0])), Decimal(float(pos[i, 1])), Decimal(float(pos[i, 2])))
            for i in range(n)
        ]
        fx = [Decimal(0)] * n
        fy = [Decimal(0)] * n
        fz = [Decimal(0)] * n
        nbr_cnt = [0] * n
        min_r2 = None
        for i in range(n):
            xi, yi, zi = coords[i]
            for j in range(i + 1, n):
                xj, yj, zj = coords[j]
                dx = xj - xi
                dy = yj - yi
                dz = zj - zi
                r2 = dx * dx + dy * dy + dz * dz
                if r2 > 0 and r2 <= rc2_d:
                    if min_r2 is None or r2 < min_r2:
                        min_r2 = r2
                    nbr_cnt[i] += 1
                    nbr_cnt[j] += 1
                    sr2 = sig2_d / r2
                    sr6 = sr2 * sr2 * sr2
                    coeff = (c24_d / r2) * (c2_d * sr6 * sr6 - sr6)
                    fx_ij = coeff * dx
                    fy_ij = coeff * dy
                    fz_ij = coeff * dz
                    fx[i] -= fx_ij
                    fy[i] -= fy_ij
                    fz[i] -= fz_ij
                    fx[j] += fx_ij
                    fy[j] += fy_ij
                    fz[j] += fz_ij
        f_out = np.array([[float(fx[i]), float(fy[i]), float(fz[i])] for i in range(n)], dtype=np.float64)
        r_min = float(min_r2.sqrt()) if min_r2 is not None else float(rc)
    return f_out, r_min, max(1, max(nbr_cnt))


def run_f10f_fp_error_distributions(*, mode: str = "full", device: str = "cuda:0") -> dict[str, Any]:
    """F10f: Empirical FP32 vs FP64 force/energy error distributions and open-boundary Decimal `lj_fp_bound`."""
    wp.init()
    n_snaps = 10 if mode == "fast" else 100
    rng = np.random.default_rng(20261124)

    # 0. Exact-hypothesis open-boundary (`box=None`, `a_d = 0`) Argon cluster vs 80-digit Decimal
    #    for direct Lean `lj_fp_bound` certificate verification without PBC wrapping error.
    n_open = 32 if mode == "fast" else 64
    pos_open0, _, _, _ = bench_lj.make_fcc_argon(n_open, seed=20261124)
    rc_ar = bench_lj.ARGON_RC_NM
    sig_ar = bench_lj.ARGON_SIGMA_NM
    eps_ar = bench_lj.ARGON_EPSILON_KJ_MOL
    open_f64_ratios: list[float] = []
    open_f32_ratios: list[float] = []
    for _ in range(n_snaps):
        p64_o = pos_open0 + rng.normal(0.0, 0.02, size=pos_open0.shape)
        p32_o = p64_o.astype(np.float32)
        p32_o64 = p32_o.astype(np.float64)

        f_dec64, rmin64, m64 = _decimal_lj_forces_open(p64_o, eps_ar, sig_ar, rc_ar)
        f_dec32, rmin32, m32 = _decimal_lj_forces_open(p32_o64, eps_ar, sig_ar, rc_ar)
        w64_o = lj_energy_forces(
            p64_o, box=None, epsilon=eps_ar, sigma=sig_ar, rc=rc_ar, shifted=False, method="naive", dtype=np.float64, device=device
        )
        w32_o = lj_energy_forces(
            p32_o, box=None, epsilon=eps_ar, sigma=sig_ar, rc=rc_ar, shifted=False, method="naive", dtype=np.float32, device=device
        )
        df64_o = np.linalg.norm(w64_o.forces - f_dec64, axis=1)
        df32_o = np.linalg.norm(w32_o.forces.astype(np.float64) - f_dec32, axis=1)
        b64_o = float(lj_fp_bound(rmin64, rc_ar, sig_ar, eps_ar, "binary64", include_diff_d=True, n_neighbors=m64)["bound"])
        b32_o = float(lj_fp_bound(rmin32, rc_ar, sig_ar, eps_ar, "binary32", include_diff_d=True, n_neighbors=m32)["bound"])
        open_f64_ratios.append(float(np.max(df64_o)) / b64_o)
        open_f32_ratios.append(float(np.max(df32_o)) / b32_o)

    # 1. Periodic Argon LJ (verlet, shifted=False) empirical f32/f64 error quantiles
    n_ar = 108 if mode == "fast" else 500
    pos_ar0, _, box_ar, _ = bench_lj.make_fcc_argon(n_ar, seed=20261124)
    box_ar_arr = np.asarray(box_ar, dtype=np.float64)

    ar_f64_abs: list[np.ndarray] = []
    ar_f64_rel: list[np.ndarray] = []
    ar_f32_abs: list[np.ndarray] = []
    ar_f32_rel: list[np.ndarray] = []
    ar_q_abs: list[np.ndarray] = []
    ar_e64_rel: list[float] = []
    ar_e32_rel: list[float] = []
    ar_f64_ratios: list[float] = []
    ar_f32_ratios: list[float] = []

    for _ in range(n_snaps):
        p64 = (pos_ar0 + rng.normal(0.0, 0.025, size=pos_ar0.shape)) % box_ar_arr
        p32 = p64.astype(np.float32)
        p32_64 = p32.astype(np.float64)

        ref64 = lj_eval(p64.tolist(), box=list(box_ar), epsilon=eps_ar, sigma=sig_ar, rc=rc_ar, shifted=False)
        ref32 = lj_eval(p32_64.tolist(), box=list(box_ar), epsilon=eps_ar, sigma=sig_ar, rc=rc_ar, shifted=False)
        f_ref64 = np.asarray(ref64["forces"], dtype=np.float64)
        f_ref32 = np.asarray(ref32["forces"], dtype=np.float64)
        rms64 = float(np.sqrt(np.mean(np.sum(f_ref64 * f_ref64, axis=1))))
        rms32 = float(np.sqrt(np.mean(np.sum(f_ref32 * f_ref32, axis=1))))

        w64 = lj_energy_forces(
            p64, box=box_ar, epsilon=eps_ar, sigma=sig_ar, rc=rc_ar, shifted=False, method="verlet", dtype=np.float64, device=device
        )
        w32 = lj_energy_forces(
            p32, box=box_ar, epsilon=eps_ar, sigma=sig_ar, rc=rc_ar, shifted=False, method="verlet", dtype=np.float32, device=device
        )
        df64 = np.linalg.norm(w64.forces - f_ref64, axis=1)
        df32 = np.linalg.norm(w32.forces.astype(np.float64) - f_ref32, axis=1)
        df_q = np.linalg.norm(w32.forces.astype(np.float64) - f_ref64, axis=1)

        ar_f64_abs.append(df64)
        ar_f64_rel.append(df64 / rms64)
        ar_f32_abs.append(df32)
        ar_f32_rel.append(df32 / rms32)
        ar_q_abs.append(df_q)
        ar_e64_rel.append(abs(w64.energy - float(ref64["energy"])) / max(1.0, abs(float(ref64["energy"]))))
        ar_e32_rel.append(abs(float(w32.energy) - float(ref32["energy"])) / max(1.0, abs(float(ref32["energy"]))))

        # Compute snapshot r_min and max interacting neighbors M for lj_fp_bound.
        diff = p32_64[None, :, :] - p32_64[:, None, :]
        diff -= box_ar_arr * np.round(diff / box_ar_arr)
        d2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(d2, np.inf)
        within = d2 <= rc_ar * rc_ar
        m_nbrs = max(1, int(np.max(np.sum(within, axis=1))))
        r_min_snap = float(np.sqrt(np.min(d2)))
        b64 = float(lj_fp_bound(r_min_snap, rc_ar, sig_ar, eps_ar, "binary64", include_diff_d=True, n_neighbors=m_nbrs)["bound"])
        b32 = float(lj_fp_bound(r_min_snap, rc_ar, sig_ar, eps_ar, "binary32", include_diff_d=True, n_neighbors=m_nbrs)["bound"])
        ar_f64_ratios.append(float(np.max(df64)) / b64)
        ar_f32_ratios.append(float(np.max(df32)) / b32)

    # 2. Ala2 Amber (22 atoms, ff14SB)
    amber_sys, _, pos_ala0, _ = _build_true_l_ala2(perturb_seed=None)
    al_f64_abs: list[np.ndarray] = []
    al_f64_rel: list[np.ndarray] = []
    al_f32_abs: list[np.ndarray] = []
    al_f32_rel: list[np.ndarray] = []
    al_q_abs: list[np.ndarray] = []
    al_e64_rel: list[float] = []
    al_e32_rel: list[float] = []
    for _ in range(n_snaps):
        p64 = pos_ala0 + rng.normal(0.0, 0.004, size=pos_ala0.shape)
        p32 = p64.astype(np.float32)
        p32_64 = p32.astype(np.float64)

        ref64 = amber_eval(
            p64.tolist(),
            amber_sys.charges,
            amber_sys.sigmas,
            amber_sys.epsilons,
            amber_sys.bonds,
            amber_sys.angles,
            amber_sys.dihedrals,
            exclusions=amber_sys.exclusions,
            pairs14=amber_sys.pairs14,
            coulomb_const=amber_sys.coulomb_const,
            lj14_scale=amber_sys.lj14_scale,
            coulomb14_scale=amber_sys.coulomb14_scale,
        )
        ref32 = amber_eval(
            p32_64.tolist(),
            amber_sys.charges,
            amber_sys.sigmas,
            amber_sys.epsilons,
            amber_sys.bonds,
            amber_sys.angles,
            amber_sys.dihedrals,
            exclusions=amber_sys.exclusions,
            pairs14=amber_sys.pairs14,
            coulomb_const=amber_sys.coulomb_const,
            lj14_scale=amber_sys.lj14_scale,
            coulomb14_scale=amber_sys.coulomb14_scale,
        )
        f_ref64 = np.asarray(ref64["forces"], dtype=np.float64)
        f_ref32 = np.asarray(ref32["forces"], dtype=np.float64)
        rms64 = float(np.sqrt(np.mean(np.sum(f_ref64 * f_ref64, axis=1))))
        rms32 = float(np.sqrt(np.mean(np.sum(f_ref32 * f_ref32, axis=1))))

        w64 = amber_energy_forces(p64, amber_sys, dtype=np.float64, device=device)
        w32 = amber_energy_forces(p32, amber_sys, dtype=np.float32, device=device)
        df64 = np.linalg.norm(w64.forces - f_ref64, axis=1)
        df32 = np.linalg.norm(w32.forces.astype(np.float64) - f_ref32, axis=1)
        df_q = np.linalg.norm(w32.forces.astype(np.float64) - f_ref64, axis=1)

        al_f64_abs.append(df64)
        al_f64_rel.append(df64 / rms64)
        al_f32_abs.append(df32)
        al_f32_rel.append(df32 / rms32)
        al_q_abs.append(df_q)
        al_e64_rel.append(abs(w64.energy - float(ref64["energy"])) / max(1.0, abs(float(ref64["energy"]))))
        al_e32_rel.append(abs(float(w32.energy) - float(ref32["energy"])) / max(1.0, abs(float(ref32["energy"]))))

    # 3. SPC/E Ewald (M=100 NIST Config 1, rc=0.9 nm, kmax=(5,5,5))
    box_ew, pos_ew0, charges_ew, excl_ew = _load_nist_spce_config1()
    alpha_ew = 5.6 / min(box_ew)
    rc_ew = 0.9
    kmax_ew = (5, 5, 5)
    ew_f64_abs: list[np.ndarray] = []
    ew_f64_rel: list[np.ndarray] = []
    ew_f32_abs: list[np.ndarray] = []
    ew_f32_rel: list[np.ndarray] = []
    ew_q_abs: list[np.ndarray] = []
    ew_e64_rel: list[float] = []
    ew_e32_rel: list[float] = []
    for _ in range(n_snaps):
        p64 = pos_ew0 + rng.normal(0.0, 0.002, size=pos_ew0.shape)
        p32 = p64.astype(np.float32)
        p32_64 = p32.astype(np.float64)

        ref64 = ewald_eval(
            p64.tolist(), charges_ew.tolist(), list(box_ew), alpha_ew, rc_ew, kmax_ew,
            k_mode="box", exclusions=excl_ew, coulomb_const=COULOMB_CONST, exc_pbc=True,
        )
        ref32 = ewald_eval(
            p32_64.tolist(), charges_ew.tolist(), list(box_ew), alpha_ew, rc_ew, kmax_ew,
            k_mode="box", exclusions=excl_ew, coulomb_const=COULOMB_CONST, exc_pbc=True,
        )
        f_ref64 = np.asarray(ref64["forces"], dtype=np.float64)
        f_ref32 = np.asarray(ref32["forces"], dtype=np.float64)
        rms64 = float(np.sqrt(np.mean(np.sum(f_ref64 * f_ref64, axis=1))))
        rms32 = float(np.sqrt(np.mean(np.sum(f_ref32 * f_ref32, axis=1))))

        w64 = ewald_energy_forces(
            p64, charges_ew, box_ew, alpha_ew, rc_ew, kmax_ew,
            k_mode="box", exclusions=excl_ew, exc_pbc=True, dtype=np.float64, device=device,
        )
        w32 = ewald_energy_forces(
            p32, charges_ew, box_ew, alpha_ew, rc_ew, kmax_ew,
            k_mode="box", exclusions=excl_ew, exc_pbc=True, dtype=np.float32, device=device,
        )
        df64 = np.linalg.norm(w64.forces - f_ref64, axis=1)
        df32 = np.linalg.norm(w32.forces.astype(np.float64) - f_ref32, axis=1)
        df_q = np.linalg.norm(w32.forces.astype(np.float64) - f_ref64, axis=1)

        ew_f64_abs.append(df64)
        ew_f64_rel.append(df64 / rms64)
        ew_f32_abs.append(df32)
        ew_f32_rel.append(df32 / rms32)
        ew_q_abs.append(df_q)
        ew_e64_rel.append(abs(w64.energy - float(ref64["energy"])) / max(1.0, abs(float(ref64["energy"]))))
        ew_e32_rel.append(abs(float(w32.energy) - float(ref32["energy"])) / max(1.0, abs(float(ref32["energy"]))))

    # 4. SPC/E SPME (M=100 NIST Config 1, rc=0.9 nm, order=5, tol=5e-4 vs atoms-oracle spme & OpenMM Reference PME)
    rc_spme = 0.9
    alpha_spme, grid_spme = spme_choose_parameters(box_ew, rc_spme, tol=5e-4, order=5, smooth=True)
    omm_spme_sys = openmm.System()
    omm_spme_sys.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_ew[0], 0.0, 0.0),
        openmm.Vec3(0.0, box_ew[1], 0.0),
        openmm.Vec3(0.0, 0.0, box_ew[2]),
    )
    omm_spme_nb = openmm.NonbondedForce()
    omm_spme_nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    omm_spme_nb.setCutoffDistance(rc_spme)
    omm_spme_nb.setPMEParameters(alpha_spme, grid_spme[0], grid_spme[1], grid_spme[2])
    omm_spme_nb.setUseDispersionCorrection(False)
    for qi in charges_ew:
        omm_spme_sys.addParticle(1.0)
        omm_spme_nb.addParticle(float(qi), 0.3, 0.0)
    for i_ex, j_ex in excl_ew:
        omm_spme_nb.addException(int(i_ex), int(j_ex), 0.0, 1.0, 0.0, True)
    omm_spme_sys.addForce(omm_spme_nb)
    omm_spme_ctx = openmm.Context(
        omm_spme_sys,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )

    sp_f64_abs: list[np.ndarray] = []
    sp_f64_rel: list[np.ndarray] = []
    sp_f32_abs: list[np.ndarray] = []
    sp_f32_rel: list[np.ndarray] = []
    sp_q_abs: list[np.ndarray] = []
    sp_e64_rel: list[float] = []
    sp_e32_rel: list[float] = []
    sp_omm_f64_rel: list[np.ndarray] = []
    sp_omm_e64_rel: list[float] = []
    sp_cutoff_flips: list[dict[str, Any]] = []
    box_ew_arr = np.asarray(box_ew, dtype=np.float64)
    for snap_idx in range(n_snaps):
        p64 = pos_ew0 + rng.normal(0.0, 0.002, size=pos_ew0.shape)
        p32 = p64.astype(np.float32)
        p32_64 = p32.astype(np.float64)

        ref64 = oracle_spme(
            p64.tolist(),
            charges_ew.tolist(),
            list(box_ew),
            alpha_spme,
            rc_spme,
            grid_spme,
            order=5,
            exclusions=excl_ew,
            coulomb_const=COULOMB_CONST,
        )
        ref32 = oracle_spme(
            p32_64.tolist(),
            charges_ew.tolist(),
            list(box_ew),
            alpha_spme,
            rc_spme,
            grid_spme,
            order=5,
            exclusions=excl_ew,
            coulomb_const=COULOMB_CONST,
        )
        f_ref64 = np.asarray(ref64["forces"], dtype=np.float64)
        f_ref32 = np.asarray(ref32["forces"], dtype=np.float64)
        rms64 = float(np.sqrt(np.mean(np.sum(f_ref64 * f_ref64, axis=1))))
        rms32 = float(np.sqrt(np.mean(np.sum(f_ref32 * f_ref32, axis=1))))

        omm_spme_ctx.setPositions(p64)
        st_omm = omm_spme_ctx.getState(getEnergy=True, getForces=True)
        e_omm = float(st_omm.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole))
        f_omm = np.asarray(
            st_omm.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
            dtype=np.float64,
        )

        w64 = spme_energy_forces(
            p64,
            charges_ew,
            box_ew,
            alpha_spme,
            rc_spme,
            grid_spme,
            order=5,
            exclusions=excl_ew,
            exc_pbc=False,
            dtype=np.float64,
            device=device,
        )
        w32 = spme_energy_forces(
            p32,
            charges_ew,
            box_ew,
            alpha_spme,
            rc_spme,
            grid_spme,
            order=5,
            exclusions=excl_ew,
            exc_pbc=False,
            dtype=np.float32,
            device=device,
        )
        df64 = np.linalg.norm(w64.forces - f_ref64, axis=1)
        df32 = np.linalg.norm(w32.forces.astype(np.float64) - f_ref32, axis=1)
        df_q = np.linalg.norm(w32.forces.astype(np.float64) - f_ref64, axis=1)
        df_omm = np.linalg.norm(w64.forces - f_omm, axis=1)
        rel32 = df32 / rms32
        if float(np.max(rel32)) > 1e-5:
            ai = int(np.argmax(rel32))
            d_ai = p32_64 - p32_64[ai]
            d_ai -= box_ew_arr * np.round(d_ai / box_ew_arr)
            r_ai = np.linalg.norm(d_ai, axis=1)
            r_ai[ai] = 999.0
            j_near = int(np.argmin(np.abs(r_ai - rc_spme)))
            sp_cutoff_flips.append(
                {
                    "snapshot": snap_idx,
                    "atom_i": ai,
                    "atom_j": j_near,
                    "r_nm": float(r_ai[j_near]),
                    "abs_r_minus_rc_nm": float(abs(r_ai[j_near] - rc_spme)),
                    "rel_df": float(rel32[ai]),
                }
            )

        sp_f64_abs.append(df64)
        sp_f64_rel.append(df64 / rms64)
        sp_f32_abs.append(df32)
        sp_f32_rel.append(rel32)
        sp_q_abs.append(df_q)
        sp_e64_rel.append(abs(w64.energy - float(ref64["energy"])) / max(1.0, abs(float(ref64["energy"]))))
        sp_e32_rel.append(abs(float(w32.energy) - float(ref32["energy"])) / max(1.0, abs(float(ref32["energy"]))))
        sp_omm_f64_rel.append(df_omm / rms64)
        sp_omm_e64_rel.append(abs(w64.energy - e_omm) / max(1.0, abs(e_omm)))
    del omm_spme_ctx

    # 5. SPMEWaterStepper fast path (M=750 flexible SPC/E, f32 Hermite H(r^2) + bonded + LJ)
    #    validated directly against f64 exact SPMEWaterStepper, OpenMM Reference PME, & OpenMM CUDA PME.
    n_mol_fast = 750
    rc_fast = bench_ewald.SPCE_RC_NM
    tol_fast = bench_ewald.SPCE_TOL
    pos_lat_f, _, masses_f, _, _, box_fast = bench_ewald.make_spce_water(
        n_mol_fast, temp_k=bench_ewald.SPCE_TEMP_K, rc_nm=rc_fast, seed=20261124
    )
    alpha_fast, grid_fast = spme_choose_parameters(box_fast, rc_fast, tol=tol_fast, order=5, smooth=True)
    omm_fast_sys = openmm.System()
    omm_fast_sys.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box_fast[0], 0.0, 0.0),
        openmm.Vec3(0.0, box_fast[1], 0.0),
        openmm.Vec3(0.0, 0.0, box_fast[2]),
    )
    f_bonds = openmm.HarmonicBondForce()
    f_angles = openmm.HarmonicAngleForce()
    f_nb = openmm.NonbondedForce()
    f_nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    f_nb.setCutoffDistance(rc_fast)
    f_nb.setPMEParameters(alpha_fast, grid_fast[0], grid_fast[1], grid_fast[2])
    f_nb.setUseDispersionCorrection(False)
    for m_idx in range(n_mol_fast):
        o = 3 * m_idx
        h1, h2 = o + 1, o + 2
        omm_fast_sys.addParticle(bench_ewald.SPCE_M_O)
        omm_fast_sys.addParticle(bench_ewald.SPCE_M_H)
        omm_fast_sys.addParticle(bench_ewald.SPCE_M_H)
        f_bonds.addBond(o, h1, bench_ewald.SPCE_R0_NM, bench_ewald.SPCE_K_BOND)
        f_bonds.addBond(o, h2, bench_ewald.SPCE_R0_NM, bench_ewald.SPCE_K_BOND)
        f_angles.addAngle(h1, o, h2, bench_ewald.SPCE_THETA0_RAD, bench_ewald.SPCE_K_ANGLE)
        f_nb.addParticle(bench_ewald.SPCE_Q_O, bench_ewald.SPCE_SIGMA_O_NM, bench_ewald.SPCE_EPS_O_KJ_MOL)
        f_nb.addParticle(bench_ewald.SPCE_Q_H, 1.0, 0.0)
        f_nb.addParticle(bench_ewald.SPCE_Q_H, 1.0, 0.0)
        f_nb.addException(o, h1, 0.0, 1.0, 0.0)
        f_nb.addException(o, h2, 0.0, 1.0, 0.0)
        f_nb.addException(h1, h2, 0.0, 1.0, 0.0)
    omm_fast_sys.addForce(f_bonds)
    omm_fast_sys.addForce(f_angles)
    omm_fast_sys.addForce(f_nb)

    fast_plat_name = _preferred_openmm_gpu_platform()
    fast_eq_props = (
        {"Precision": "mixed", "DeterministicForces": "true"}
        if fast_plat_name == "CUDA"
        else ({"Precision": "mixed"} if fast_plat_name == "OpenCL" else {})
    )
    fast_eq_int = openmm.LangevinMiddleIntegrator(
        bench_ewald.SPCE_TEMP_K * unit.kelvin, 2.0 / unit.picosecond, 0.001 * unit.picosecond
    )
    fast_eq_int.setRandomNumberSeed(20261124)
    fast_eq_ctx = openmm.Context(
        omm_fast_sys, fast_eq_int, openmm.Platform.getPlatformByName(fast_plat_name), fast_eq_props
    )
    fast_eq_ctx.setPositions(pos_lat_f)
    openmm.LocalEnergyMinimizer.minimize(fast_eq_ctx, 10.0, 200)
    fast_eq_ctx.setVelocitiesToTemperature(bench_ewald.SPCE_TEMP_K * unit.kelvin, 20261124)
    fast_eq_int.step(400 if mode == "fast" else 2000)
    st_feq = fast_eq_ctx.getState(getPositions=True, getVelocities=True)
    pos_fast_eq = np.asarray(st_feq.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    vel_fast_eq = np.asarray(
        st_feq.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), dtype=np.float64
    )
    vel_fast_eq -= np.sum(masses_f[:, None] * vel_fast_eq, axis=0, keepdims=True) / float(np.sum(masses_f))
    del fast_eq_ctx, fast_eq_int

    fast_ref_ctx = openmm.Context(
        omm_fast_sys, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    has_cuda_fast = fast_plat_name == "CUDA"
    fast_c32_ctx = (
        openmm.Context(
            omm_fast_sys,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("CUDA"),
            {"Precision": "single"},
        )
        if has_cuda_fast
        else None
    )
    fast_cmix_ctx = (
        openmm.Context(
            omm_fast_sys,
            openmm.VerletIntegrator(0.001),
            openmm.Platform.getPlatformByName("CUDA"),
            {"Precision": "mixed", "DeterministicForces": "true"},
        )
        if has_cuda_fast
        else None
    )

    # Evolve a liquid trajectory and capture n_snaps frames spaced by 50 fs.
    traj_stepper = SPMEWaterStepper(
        pos_fast_eq,
        vel_fast_eq,
        box_fast,
        rc=rc_fast,
        alpha=alpha_fast,
        grid=grid_fast,
        order=5,
        dt=0.001,
        dtype=np.float32,
        device=device,
        use_cuda_graph=True,
    )
    fast_frames_64: list[np.ndarray] = []
    try:
        for s_idx in range(n_snaps):
            if s_idx > 0:
                traj_stepper.step(50)
                wp.synchronize_device(device)
            fast_frames_64.append(traj_stepper.pos_wp.numpy().astype(np.float64, copy=True))
    finally:
        traj_stepper.close()

    spf_f32_abs: list[np.ndarray] = []
    spf_f32_rel: list[np.ndarray] = []
    spf_f32_per_atom_rel: list[np.ndarray] = []
    spf_f64_vs_ref_rel: list[np.ndarray] = []
    spf_c32_vs_f64_rel: list[np.ndarray] = []
    spf_cmix_vs_f64_rel: list[np.ndarray] = []
    spf_f32_vs_cmix_rel: list[np.ndarray] = []
    n_ref_snaps = min(n_snaps, 5 if mode == "fast" else 20)
    zero_vel_f = np.zeros_like(pos_fast_eq)
    for s_idx, p_snap in enumerate(fast_frames_64):
        p32_s = p_snap.astype(np.float32)
        p32_64_s = p32_s.astype(np.float64)

        st64_eval = SPMEWaterStepper(
            p32_64_s,
            zero_vel_f,
            box_fast,
            rc=rc_fast,
            alpha=alpha_fast,
            grid=grid_fast,
            order=5,
            dt=0.001,
            dtype=np.float64,
            device=device,
            use_cuda_graph=False,
        )
        st32_eval = SPMEWaterStepper(
            p32_s,
            zero_vel_f,
            box_fast,
            rc=rc_fast,
            alpha=alpha_fast,
            grid=grid_fast,
            order=5,
            dt=0.001,
            dtype=np.float32,
            device=device,
            use_cuda_graph=False,
        )
        try:
            wp.synchronize_device(device)
            f_st64 = st64_eval.forces_wp.numpy().astype(np.float64, copy=True)
            f_st32 = st32_eval.forces_wp.numpy().astype(np.float64, copy=True)
        finally:
            st64_eval.close()
            st32_eval.close()

        rms_f = float(np.sqrt(np.mean(np.sum(f_st64 * f_st64, axis=1))))
        df_fast = np.linalg.norm(f_st32 - f_st64, axis=1)
        spf_f32_abs.append(df_fast)
        spf_f32_rel.append(df_fast / rms_f)
        spf_f32_per_atom_rel.append(df_fast / np.maximum(np.linalg.norm(f_st64, axis=1), 1.0))

        if s_idx < n_ref_snaps:
            fast_ref_ctx.setPositions(p32_64_s)
            f_ref_s = np.asarray(
                fast_ref_ctx.getState(getForces=True)
                .getForces(asNumpy=True)
                .value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
                dtype=np.float64,
            )
            spf_f64_vs_ref_rel.append(np.linalg.norm(f_st64 - f_ref_s, axis=1) / rms_f)

        if fast_c32_ctx is not None and fast_cmix_ctx is not None:
            fast_c32_ctx.setPositions(p32_64_s)
            f_c32_s = np.asarray(
                fast_c32_ctx.getState(getForces=True)
                .getForces(asNumpy=True)
                .value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
                dtype=np.float64,
            )
            fast_cmix_ctx.setPositions(p32_64_s)
            f_cmix_s = np.asarray(
                fast_cmix_ctx.getState(getForces=True)
                .getForces(asNumpy=True)
                .value_in_unit(unit.kilojoule_per_mole / unit.nanometer),
                dtype=np.float64,
            )
            spf_c32_vs_f64_rel.append(np.linalg.norm(f_c32_s - f_st64, axis=1) / rms_f)
            spf_cmix_vs_f64_rel.append(np.linalg.norm(f_cmix_s - f_st64, axis=1) / rms_f)
            spf_f32_vs_cmix_rel.append(np.linalg.norm(f_st32 - f_cmix_s, axis=1) / rms_f)

    del fast_ref_ctx
    if fast_c32_ctx is not None:
        del fast_c32_ctx
    if fast_cmix_ctx is not None:
        del fast_cmix_ctx

    def _pack(
        f64_a: list[np.ndarray],
        f64_r: list[np.ndarray],
        f32_a: list[np.ndarray],
        f32_r: list[np.ndarray],
        q_a: list[np.ndarray],
        e64_r: list[float],
        e32_r: list[float],
    ) -> dict[str, Any]:
        return {
            "f64_abs_df": _quantiles(np.concatenate(f64_a)),
            "f64_rel_df": _quantiles(np.concatenate(f64_r)),
            "f32_pos32_abs_df": _quantiles(np.concatenate(f32_a)),
            "f32_pos32_rel_df": _quantiles(np.concatenate(f32_r)),
            "f32_plus_quant_abs_df": _quantiles(np.concatenate(q_a)),
            "f64_rel_de": _quantiles(np.asarray(e64_r, dtype=np.float64)),
            "f32_pos32_rel_de": _quantiles(np.asarray(e32_r, dtype=np.float64)),
        }

    argon_res = _pack(ar_f64_abs, ar_f64_rel, ar_f32_abs, ar_f32_rel, ar_q_abs, ar_e64_rel, ar_e32_rel)
    argon_res["lj_fp_bound_mode"] = "open_boundary_decimal80"
    argon_res["lj_fp_bound_open_n_atoms"] = n_open
    argon_res["lj_fp_bound_f64_max_ratio"] = float(max(open_f64_ratios))
    argon_res["lj_fp_bound_f32_max_ratio"] = float(max(open_f32_ratios))
    argon_res["lj_fp_bound_f64_pass_rate"] = float(np.mean(np.asarray(open_f64_ratios) < 1.0))
    argon_res["lj_fp_bound_f32_pass_rate"] = float(np.mean(np.asarray(open_f32_ratios) < 1.0))
    argon_res["periodic_empirical_f64_max_ratio"] = float(max(ar_f64_ratios))
    argon_res["periodic_empirical_f32_max_ratio"] = float(max(ar_f32_ratios))

    ala2_res = _pack(al_f64_abs, al_f64_rel, al_f32_abs, al_f32_rel, al_q_abs, al_e64_rel, al_e32_rel)
    ewald_res = _pack(ew_f64_abs, ew_f64_rel, ew_f32_abs, ew_f32_rel, ew_q_abs, ew_e64_rel, ew_e32_rel)
    spme_res = _pack(sp_f64_abs, sp_f64_rel, sp_f32_abs, sp_f32_rel, sp_q_abs, sp_e64_rel, sp_e32_rel)
    spme_res["n_molecules"] = int(pos_ew0.shape[0] // 3)
    spme_res["n_atoms"] = int(pos_ew0.shape[0])
    spme_res["order"] = 5
    spme_res["alpha_inv_nm"] = float(alpha_spme)
    spme_res["grid"] = list(grid_spme)
    spme_res["openmm_ref_f64_rel_df"] = _quantiles(np.concatenate(sp_omm_f64_rel))
    spme_res["openmm_ref_f64_rel_de"] = _quantiles(np.asarray(sp_omm_e64_rel, dtype=np.float64))
    spme_res["cutoff_flips"] = sp_cutoff_flips

    spme_fast_res: dict[str, Any] = {
        "n_molecules": n_mol_fast,
        "n_atoms": 3 * n_mol_fast,
        "order": 5,
        "alpha_inv_nm": float(alpha_fast),
        "grid": list(grid_fast),
        "n_snapshots": n_snaps,
        "n_openmm_ref_snapshots": n_ref_snaps,
        "f32_pos32_abs_df": _quantiles(np.concatenate(spf_f32_abs)),
        "f32_pos32_rel_df": _quantiles(np.concatenate(spf_f32_rel)),
        "f32_pos32_per_atom_rel_df": _quantiles(np.concatenate(spf_f32_per_atom_rel)),
        "openmm_ref_f64_rel_df": _quantiles(np.concatenate(spf_f64_vs_ref_rel)),
    }
    if spf_c32_vs_f64_rel:
        spme_fast_res["openmm_cuda_single_vs_f64_rel_df"] = _quantiles(np.concatenate(spf_c32_vs_f64_rel))
        spme_fast_res["openmm_cuda_mixed_vs_f64_rel_df"] = _quantiles(np.concatenate(spf_cmix_vs_f64_rel))
        spme_fast_res["atoms_f32_vs_openmm_cuda_mixed_rel_df"] = _quantiles(np.concatenate(spf_f32_vs_cmix_rel))

    passed = (
        argon_res["lj_fp_bound_f64_pass_rate"] == 1.0
        and argon_res["lj_fp_bound_f32_pass_rate"] == 1.0
        and all(
            r["f64_rel_df"]["p99"] < 1e-10 and r["f32_pos32_rel_df"]["p99"] < 1e-5
            for r in (argon_res, ala2_res, ewald_res)
        )
        and spme_res["f64_rel_df"]["p99"] < 1e-12
        and spme_res["f32_pos32_rel_df"]["p99"] < 1e-5
        and spme_res["openmm_ref_f64_rel_df"]["p99"] < 1e-12
        and spme_fast_res["openmm_ref_f64_rel_df"]["p99"] < 1e-12
        and spme_fast_res["f32_pos32_rel_df"]["p99"] < 2e-5
    )
    return {
        "passed": bool(passed),
        "n_snapshots": n_snaps,
        "argon_lj": argon_res,
        "ala2_amber": ala2_res,
        "spce_ewald": ewald_res,
        "spce_spme": spme_res,
        "spce_spme_fast": spme_fast_res,
        "thresholds": {
            "lj_fp_bound_pass_rate": 1.0,
            "f64_p99_rel_lt": 1e-10,
            "spme_f64_p99_rel_lt": 1e-12,
            "f32_pos32_p99_rel_lt": 1e-5,
            "spme_fast_f32_p99_rel_lt": 2e-5,
        },
    }


def _build_spce_pme_openmm_system(
    n_mol: int,
    box: tuple[float, float, float],
    rc_nm: float,
    alpha: float,
    grid: tuple[int, int, int],
) -> openmm.System:
    omm_sys = openmm.System()
    omm_sys.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box[0], 0.0, 0.0),
        openmm.Vec3(0.0, box[1], 0.0),
        openmm.Vec3(0.0, 0.0, box[2]),
    )
    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(rc_nm)
    nb.setPMEParameters(alpha, grid[0], grid[1], grid[2])
    nb.setUseDispersionCorrection(False)
    for m in range(n_mol):
        o = 3 * m
        h1, h2 = o + 1, o + 2
        omm_sys.addParticle(bench_ewald.SPCE_M_O)
        omm_sys.addParticle(bench_ewald.SPCE_M_H)
        omm_sys.addParticle(bench_ewald.SPCE_M_H)
        bonds.addBond(o, h1, bench_ewald.SPCE_R0_NM, bench_ewald.SPCE_K_BOND)
        bonds.addBond(o, h2, bench_ewald.SPCE_R0_NM, bench_ewald.SPCE_K_BOND)
        angles.addAngle(h1, o, h2, bench_ewald.SPCE_THETA0_RAD, bench_ewald.SPCE_K_ANGLE)
        nb.addParticle(bench_ewald.SPCE_Q_O, bench_ewald.SPCE_SIGMA_O_NM, bench_ewald.SPCE_EPS_O_KJ_MOL)
        nb.addParticle(bench_ewald.SPCE_Q_H, 1.0, 0.0)
        nb.addParticle(bench_ewald.SPCE_Q_H, 1.0, 0.0)
        nb.addException(o, h1, 0.0, 1.0, 0.0)
        nb.addException(o, h2, 0.0, 1.0, 0.0)
        nb.addException(h1, h2, 0.0, 1.0, 0.0)
    omm_sys.addForce(bonds)
    omm_sys.addForce(angles)
    omm_sys.addForce(nb)
    return omm_sys


def _equilibrate_spce_pme_nvt(
    omm_sys: openmm.System,
    pos0: np.ndarray,
    masses: np.ndarray,
    *,
    temp_k: float,
    dt_ps: float,
    nvt_steps: int,
    seed: int,
    plat_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    props = (
        {"Precision": "mixed", "DeterministicForces": "true"}
        if plat_name == "CUDA"
        else ({"Precision": "mixed"} if plat_name == "OpenCL" else {"Threads": "1", "DeterministicForces": "true"})
    )
    integ = openmm.LangevinMiddleIntegrator(
        temp_k * unit.kelvin, 2.0 / unit.picosecond, dt_ps * unit.picosecond
    )
    integ.setRandomNumberSeed(int(seed))
    ctx = openmm.Context(omm_sys, integ, openmm.Platform.getPlatformByName(plat_name), props)
    ctx.setPositions(pos0)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(temp_k * unit.kelvin, int(seed))
    integ.step(nvt_steps)
    st = ctx.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
    pos_eq = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    vel_eq = np.asarray(
        st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), dtype=np.float64
    )
    vel_eq -= np.sum(masses[:, None] * vel_eq, axis=0, keepdims=True) / float(np.sum(masses))
    del ctx, integ
    return pos_eq, vel_eq


def _mol_trans_temp_k(vel: np.ndarray, masses: np.ndarray, n_mol: int) -> float:
    """Compute molecular center-of-mass translational temperature (immune to O-H leapfrog midpoint bias)."""
    m_o, m_h = masses[0::3], masses[1::3]
    m_mol = m_o + 2.0 * m_h
    v_mol = (
        m_o[:, None] * vel[0::3] + m_h[:, None] * (vel[1::3] + vel[2::3])
    ) / m_mol[:, None]
    ke_trans = 0.5 * float(np.sum(m_mol[:, None] * (v_mol * v_mol), dtype=np.float64))
    return (2.0 * ke_trans) / (max(1, 3 * n_mol - 3) * KB_KJ_MOL_K)


def _settle_spme_stepper_temp(
    stepper: SPMEWaterStepper,
    masses: np.ndarray,
    dof: int,
    *,
    target_temp_k: float,
    device: str,
    n_rounds: int = 8,
    samples_per_round: int = 60,
    stride: int = 50,
    use_trans_temp: bool = False,
) -> float:
    """Settle Velocity-Verlet NVE window-averaged temperature onto `target_temp_k` (±0.5 K)."""
    # Discard the initial half-step velocity handoff transient before measuring window temperature.
    stepper.step(500)
    wp.synchronize_device(device)
    n_mol = masses.shape[0] // 3
    t_mean = target_temp_k
    for r_idx in range(n_rounds):
        ts: list[float] = []
        for _ in range(samples_per_round):
            stepper.step(stride)
            wp.synchronize_device(device)
            v_np = stepper.vel_wp.numpy().astype(np.float64, copy=False)
            if use_trans_temp:
                ts.append(_mol_trans_temp_k(v_np, masses, n_mol))
            else:
                ke = 0.5 * float(np.sum(masses[:, None] * (v_np * v_np), dtype=np.float64))
                ts.append((2.0 * ke) / (dof * KB_KJ_MOL_K))
        t_mean = float(np.mean(ts))
        if (r_idx >= 1 and abs(t_mean - target_temp_k) <= 0.5) or r_idx == n_rounds - 1:
            break
        v_np = stepper.vel_wp.numpy().astype(np.float64, copy=True)
        v_np -= np.sum(masses[:, None] * v_np, axis=0, keepdims=True) / float(np.sum(masses))
        ke_v = 0.5 * float(np.sum(masses[:, None] * (v_np * v_np), dtype=np.float64))
        d_ke = 2.0 * 0.5 * dof * KB_KJ_MOL_K * (target_temp_k - t_mean)
        scale = math.sqrt(max(0.5, min(1.5, (ke_v + d_ke) / max(ke_v, 1e-12))))
        v_np *= scale
        wp.copy(
            stepper.vel_wp,
            wp.array(np.ascontiguousarray(v_np, dtype=np.float32), dtype=wp.vec3f, device=device),
        )
        wp.synchronize_device(device)
    return t_mean


def run_spme_rdf_diffusion(*, mode: str = "full", device: str = "cuda:0") -> dict[str, Any]:
    """Validate `SPMEWaterStepper` (`M=750`, f32 Hermite) g_OO(r) & D vs OpenMM CUDA PME (K=5 seeds)."""
    wp.init()
    n_mol = 750
    rc_nm = bench_ewald.SPCE_RC_NM
    tol = bench_ewald.SPCE_TOL
    dt_ps = bench_ewald.SPCE_DT_PS
    temp_k = bench_ewald.SPCE_TEMP_K
    sample_stride = 100  # 0.1 ps/frame; max O displacement << L/2 for exact minimum-image unwrapping.
    frame_dt_ps = sample_stride * dt_ps
    if mode == "fast":
        nvt_steps, nve_steps, fit_min, fit_max = 4_000, 12_000, 1.5, 5.0
        seeds = [20261124]
    else:
        nvt_steps, nve_steps, fit_min, fit_max = 20_000, 80_000, 4.0, 20.0
        seeds = [20261124, 20261125, 20261126, 20261127, 20261128]

    pos_lat, _, masses, _, _, box = bench_ewald.make_spce_water(
        n_mol, temp_k=temp_k, rc_nm=rc_nm, seed=20261124
    )
    box_arr = np.asarray(box, dtype=np.float64)
    dof = max(1, 3 * (3 * n_mol) - 3)
    alpha, grid = spme_choose_parameters(box, rc_nm, tol=tol, order=5, smooth=True)
    omm_sys = _build_spce_pme_openmm_system(n_mol, box, rc_nm, alpha, grid)
    omm_plat_name = _preferred_openmm_gpu_platform()
    if omm_plat_name == "OpenCL":
        omm_plat_name = "CPU"
    omm_props = (
        {"Precision": "mixed", "DeterministicForces": "true"}
        if omm_plat_name == "CUDA"
        else {"Threads": "1", "DeterministicForces": "true"}
    )

    per_seed: list[dict[str, Any]] = []
    n_frames = nve_steps // sample_stride + 1
    for seed in seeds:
        # Independent 300 K liquid starting configurations for atoms (seed) vs OpenMM (seed+1000).
        pos_eq_at, vel_eq_at = _equilibrate_spce_pme_nvt(
            omm_sys, pos_lat, masses, temp_k=temp_k, dt_ps=dt_ps, nvt_steps=nvt_steps, seed=seed, plat_name=omm_plat_name
        )
        pos_eq_om, vel_eq_om = _equilibrate_spce_pme_nvt(
            omm_sys, pos_lat, masses, temp_k=temp_k, dt_ps=dt_ps, nvt_steps=nvt_steps, seed=seed + 1000, plat_name=omm_plat_name
        )

        # --- OpenMM CUDA PME (mixed DeterministicForces) ---
        t_om0 = time.perf_counter()
        nve_integ = openmm.VerletIntegrator(dt_ps * unit.picosecond)
        ctx_nve = openmm.Context(omm_sys, nve_integ, openmm.Platform.getPlatformByName(omm_plat_name), omm_props)
        ctx_nve.setPositions(pos_eq_om)
        ctx_nve.setVelocities(vel_eq_om)
        nve_integ.step(500)
        # Match physical liquid temperature via unbiased molecular COM translational KE on both engines.
        for r_idx in range(8):
            t_win: list[float] = []
            for _ in range(60):
                nve_integ.step(50)
                v_w = np.asarray(
                    ctx_nve.getState(getVelocities=True)
                    .getVelocities(asNumpy=True)
                    .value_in_unit(unit.nanometer / unit.picosecond),
                    dtype=np.float64,
                )
                t_win.append(_mol_trans_temp_k(v_w, masses, n_mol))
            t_m = float(np.mean(t_win))
            if (r_idx >= 1 and abs(t_m - temp_k) <= 0.5) or r_idx == 7:
                break
            v_s = np.asarray(
                ctx_nve.getState(getVelocities=True).getVelocities(asNumpy=True).value_in_unit(
                    unit.nanometer / unit.picosecond
                ),
                dtype=np.float64,
            )
            v_s -= np.sum(masses[:, None] * v_s, axis=0, keepdims=True) / float(np.sum(masses))
            ke_v = 0.5 * float(np.sum(masses[:, None] * (v_s * v_s), dtype=np.float64))
            d_ke = 2.0 * 0.5 * dof * KB_KJ_MOL_K * (temp_k - t_m)
            v_s *= math.sqrt(max(0.5, min(1.5, (ke_v + d_ke) / max(ke_v, 1e-12))))
            ctx_nve.setVelocities(v_s)

        omm_o_frames = np.empty((n_frames, n_mol, 3), dtype=np.float64)
        omm_temps: list[float] = []
        st0 = ctx_nve.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
        omm_o_frames[0] = np.asarray(st0.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)[0::3]
        for f_idx in range(1, n_frames):
            nve_integ.step(sample_stride)
            st = ctx_nve.getState(getPositions=True, getVelocities=True, enforcePeriodicBox=False)
            omm_o_frames[f_idx] = np.asarray(
                st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64
            )[0::3]
            v_f = np.asarray(
                st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond), dtype=np.float64
            )
            omm_temps.append(_mol_trans_temp_k(v_f, masses, n_mol))
        del ctx_nve, nve_integ
        om_elapsed = time.perf_counter() - t_om0

        # --- atoms SPMEWaterStepper (f32, cuda_graph=True) ---
        t_at0 = time.perf_counter()
        stepper = SPMEWaterStepper(
            pos_eq_at,
            vel_eq_at,
            box,
            rc=rc_nm,
            alpha=alpha,
            grid=grid,
            order=5,
            dt=dt_ps,
            dtype=np.float32,
            device=device,
            use_cuda_graph=True,
        )
        try:
            _settle_spme_stepper_temp(
                stepper, masses, dof, target_temp_k=temp_k, device=device, use_trans_temp=True
            )
            rb0 = stepper.rebuild_count
            at_o_frames = np.empty((n_frames, n_mol, 3), dtype=np.float64)
            at_temps: list[float] = []
            prev_o = stepper.pos_wp.numpy().astype(np.float64, copy=True)[0::3]
            unwrapped_o = prev_o.copy()
            at_o_frames[0] = unwrapped_o
            for f_idx in range(1, n_frames):
                stepper.step(sample_stride)
                wp.synchronize_device(device)
                cur_o = stepper.pos_wp.numpy().astype(np.float64, copy=True)[0::3]
                dp = cur_o - prev_o
                dp -= box_arr * np.round(dp / box_arr)
                unwrapped_o = unwrapped_o + dp
                prev_o = cur_o
                at_o_frames[f_idx] = unwrapped_o
                v_np = stepper.vel_wp.numpy().astype(np.float64, copy=False)
                at_temps.append(_mol_trans_temp_k(v_np, masses, n_mol))
            rebuilds = stepper.rebuild_count - rb0
            oh_overflow = int(stepper.oh_overflow_wp.numpy()[0])
        finally:
            stepper.close()
        at_elapsed = time.perf_counter() - t_at0

        r_centers, g_r_at, r1_at, gr1_at, rmin1_at, grmin1_at = _compute_goo(at_o_frames, box)
        _, g_r_om, r1_om, gr1_om, rmin1_om, grmin1_om = _compute_goo(omm_o_frames, box)
        d_at, r2_d_at, taus, msd_at = _compute_self_diffusion(
            at_o_frames, frame_dt_ps, fit_min_ps=fit_min, fit_max_ps=fit_max
        )
        d_om, r2_d_om, _, msd_om = _compute_self_diffusion(
            omm_o_frames, frame_dt_ps, fit_min_ps=fit_min, fit_max_ps=fit_max
        )
        per_seed.append(
            {
                "seed": seed,
                "_curves": {
                    "r_nm": r_centers,
                    "g_at": g_r_at,
                    "g_om": g_r_om,
                    "tau_ps": taus,
                    "msd_at": msd_at,
                    "msd_om": msd_om,
                },
                "atoms": {
                    "elapsed_s": at_elapsed,
                    "r1_nm": r1_at,
                    "g_r1": gr1_at,
                    "r_min1_nm": rmin1_at,
                    "g_rmin1": grmin1_at,
                    "D_cm2_s": d_at,
                    "msd_r2": r2_d_at,
                    "temp_nve_mean_k": float(np.mean(at_temps)),
                    "rebuild_count": rebuilds,
                    "oh_overflow": oh_overflow,
                },
                "openmm": {
                    "elapsed_s": om_elapsed,
                    "r1_nm": r1_om,
                    "g_r1": gr1_om,
                    "r_min1_nm": rmin1_om,
                    "g_rmin1": grmin1_om,
                    "D_cm2_s": d_om,
                    "msd_r2": r2_d_om,
                    "temp_nve_mean_k": float(np.mean(omm_temps)),
                },
            }
        )

    r_nm_curve = per_seed[0]["_curves"]["r_nm"]
    g_at_stack = np.stack([r["_curves"]["g_at"] for r in per_seed], axis=0)
    g_om_stack = np.stack([r["_curves"]["g_om"] for r in per_seed], axis=0)
    tau_curve = per_seed[0]["_curves"]["tau_ps"]
    msd_at_stack = np.stack([r["_curves"]["msd_at"] for r in per_seed], axis=0)
    msd_om_stack = np.stack([r["_curves"]["msd_om"] for r in per_seed], axis=0)
    k_seeds = len(seeds)
    t_crit = float(scipy_stats.t.ppf(0.975, df=k_seeds - 1)) if k_seeds > 1 else 0.0
    g_at_ci = (
        t_crit * np.std(g_at_stack, axis=0, ddof=1) / math.sqrt(k_seeds)
        if k_seeds > 1
        else np.zeros_like(r_nm_curve)
    )
    g_om_ci = (
        t_crit * np.std(g_om_stack, axis=0, ddof=1) / math.sqrt(k_seeds)
        if k_seeds > 1
        else np.zeros_like(r_nm_curve)
    )
    curves = {
        "r_nm": [float(x) for x in r_nm_curve],
        "g_atoms_mean": [float(x) for x in np.mean(g_at_stack, axis=0)],
        "g_atoms_ci95": [float(x) for x in g_at_ci],
        "g_openmm_mean": [float(x) for x in np.mean(g_om_stack, axis=0)],
        "g_openmm_ci95": [float(x) for x in g_om_ci],
        "tau_ps": [float(x) for x in tau_curve],
        "msd_atoms_mean": [float(x) for x in np.mean(msd_at_stack, axis=0)],
        "msd_openmm_mean": [float(x) for x in np.mean(msd_om_stack, axis=0)],
    }
    per_seed_clean = [{k: v for k, v in r.items() if k != "_curves"} for r in per_seed]

    d_stats = _summarize_multiseed_pair(
        [r["atoms"]["D_cm2_s"] for r in per_seed_clean],
        [r["openmm"]["D_cm2_s"] for r in per_seed_clean],
    )
    gr1_stats = _summarize_multiseed_pair(
        [r["atoms"]["g_r1"] for r in per_seed_clean],
        [r["openmm"]["g_r1"] for r in per_seed_clean],
    )
    r1_stats = _summarize_multiseed_pair(
        [r["atoms"]["r1_nm"] for r in per_seed_clean],
        [r["openmm"]["r1_nm"] for r in per_seed_clean],
    )
    rmin1_stats = _summarize_multiseed_pair(
        [r["atoms"]["r_min1_nm"] for r in per_seed_clean],
        [r["openmm"]["r_min1_nm"] for r in per_seed_clean],
    )
    grmin1_stats = _summarize_multiseed_pair(
        [r["atoms"]["g_rmin1"] for r in per_seed_clean],
        [r["openmm"]["g_rmin1"] for r in per_seed_clean],
    )
    temp_stats = _summarize_multiseed_pair(
        [r["atoms"]["temp_nve_mean_k"] for r in per_seed_clean],
        [r["openmm"]["temp_nve_mean_k"] for r in per_seed_clean],
    )

    r1_at, r1_om = r1_stats["atoms"]["mean"], r1_stats["openmm"]["mean"]
    gr1_at, gr1_om = gr1_stats["atoms"]["mean"], gr1_stats["openmm"]["mean"]
    d_at, d_om = d_stats["atoms"]["mean"], d_stats["openmm"]["mean"]
    t_at, t_om = temp_stats["atoms"]["mean"], temp_stats["openmm"]["mean"]
    rel_d_diff = abs(d_at - d_om) / d_om
    all_zero_overflow = all(r["atoms"]["oh_overflow"] == 0 for r in per_seed_clean)

    passed = (
        all_zero_overflow
        and abs(r1_at - r1_om) <= 0.008
        and 0.268 <= r1_at <= 0.282
        and abs(gr1_at - gr1_om) <= 0.25
        and rel_d_diff <= (0.35 if mode == "fast" else 0.15)
        and 1.3e-5 <= d_at <= 3.8e-5
        and 290.0 <= t_at <= 310.0
        and 290.0 <= t_om <= 310.0
    )
    return {
        "passed": bool(passed),
        "n_seeds": len(seeds),
        "seeds": seeds,
        "openmm_platform": omm_plat_name,
        "n_molecules": n_mol,
        "n_atoms": 3 * n_mol,
        "box_nm": list(box),
        "alpha_inv_nm": float(alpha),
        "grid": list(grid),
        "order": 5,
        "nvt_ps": nvt_steps * dt_ps,
        "nve_ps": nve_steps * dt_ps,
        "atoms": {
            "elapsed_s": float(sum(r["atoms"]["elapsed_s"] for r in per_seed_clean)),
            "r1_nm": r1_at,
            "g_r1": gr1_at,
            "r_min1_nm": rmin1_stats["atoms"]["mean"],
            "g_rmin1": grmin1_stats["atoms"]["mean"],
            "D_cm2_s": d_at,
            "msd_r2": float(np.mean([r["atoms"]["msd_r2"] for r in per_seed_clean])),
            "temp_nve_mean_k": t_at,
            "total_rebuilds": int(sum(r["atoms"]["rebuild_count"] for r in per_seed_clean)),
            "oh_overflow": int(sum(r["atoms"]["oh_overflow"] for r in per_seed_clean)),
        },
        "openmm": {
            "elapsed_s": float(sum(r["openmm"]["elapsed_s"] for r in per_seed_clean)),
            "r1_nm": r1_om,
            "g_r1": gr1_om,
            "r_min1_nm": rmin1_stats["openmm"]["mean"],
            "g_rmin1": grmin1_stats["openmm"]["mean"],
            "D_cm2_s": d_om,
            "msd_r2": float(np.mean([r["openmm"]["msd_r2"] for r in per_seed_clean])),
            "temp_nve_mean_k": t_om,
        },
        "multiseed_stats": {
            "r1_nm": r1_stats,
            "g_r1": gr1_stats,
            "r_min1_nm": rmin1_stats,
            "g_rmin1": grmin1_stats,
            "D_cm2_s": d_stats,
            "temp_nve_mean_k": temp_stats,
        },
        "per_seed": per_seed_clean,
        "curves": curves,
        "diffs": {
            "abs_dr1_nm": abs(r1_at - r1_om),
            "abs_dg_r1": abs(gr1_at - gr1_om),
            "rel_d_diff": rel_d_diff,
        },
    }


def run_spme_nve(*, mode: str = "full", device: str = "cuda:0") -> dict[str, Any]:
    """200 ps NVE conservation: `SPMEWaterStepper` (`f32`) vs OpenMM CUDA PME (`single` & `mixed`)."""
    wp.init()
    n_mol = 750
    rc_nm = bench_ewald.SPCE_RC_NM
    tol = bench_ewald.SPCE_TOL
    dt_ps = bench_ewald.SPCE_DT_PS
    temp_k = bench_ewald.SPCE_TEMP_K
    eq_steps = 2_000 if mode == "fast" else 10_000
    settle_steps = 1_000
    n_steps = 2_000 if mode == "fast" else 200_000
    stride = 200 if mode == "fast" else 1_000

    pos0, _, masses, charges, exclusions, box = bench_ewald.make_spce_water(
        n_mol, temp_k=temp_k, rc_nm=rc_nm, seed=20261124
    )
    alpha, grid = spme_choose_parameters(box, rc_nm, tol=tol, order=5, smooth=True)
    omm_sys = _build_spce_pme_openmm_system(n_mol, box, rc_nm, alpha, grid)
    eq_plat_name = _preferred_openmm_gpu_platform()
    pos_eq, vel_eq = _equilibrate_spce_pme_nvt(
        omm_sys,
        pos0,
        masses,
        temp_k=temp_k,
        dt_ps=dt_ps,
        nvt_steps=eq_steps,
        seed=20261124,
        plat_name=eq_plat_name,
    )

    dof = max(1, 3 * pos_eq.shape[0] - 3)
    stepper = SPMEWaterStepper(
        pos_eq,
        vel_eq,
        box,
        rc=rc_nm,
        alpha=alpha,
        grid=grid,
        order=5,
        dt=dt_ps,
        dtype=np.float32,
        device=device,
        use_cuda_graph=True,
    )
    try:

        def _sample() -> tuple[float, float, bool]:
            p = stepper.pos_wp.numpy().astype(np.float64, copy=False)
            v = stepper.vel_wp.numpy().astype(np.float64, copy=False)
            if not (np.all(np.isfinite(p)) and np.all(np.isfinite(v))):
                return float("nan"), float("nan"), False
            e_el = spme_energy_forces(
                p,
                charges,
                box,
                alpha,
                rc_nm,
                grid,
                order=5,
                exclusions=exclusions,
                exc_pbc=False,
                method="auto",
                dtype=np.float64,
                device=device,
            ).energy
            e_lj = lj_energy_forces(
                p[0::3],
                box=box,
                epsilon=bench_ewald.SPCE_EPS_O_KJ_MOL,
                sigma=bench_ewald.SPCE_SIGMA_O_NM,
                rc=rc_nm,
                shifted=True,
                method="auto",
                dtype=np.float64,
                device=device,
            ).energy
            d1 = p[1::3] - p[0::3]
            d2 = p[2::3] - p[0::3]
            r1 = np.linalg.norm(d1, axis=1)
            r2 = np.linalg.norm(d2, axis=1)
            e_bond = 0.5 * bench_ewald.SPCE_K_BOND * float(
                np.sum((r1 - bench_ewald.SPCE_R0_NM) ** 2 + (r2 - bench_ewald.SPCE_R0_NM) ** 2)
            )
            cos_t = np.clip(np.sum(d1 * d2, axis=1) / (r1 * r2), -1.0, 1.0)
            e_ang = 0.5 * bench_ewald.SPCE_K_ANGLE * float(
                np.sum((np.arccos(cos_t) - bench_ewald.SPCE_THETA0_RAD) ** 2)
            )
            ke = 0.5 * float(np.sum(masses[:, None] * (v * v), dtype=np.float64))
            etot = e_el + e_lj + e_bond + e_ang + ke
            t_inst = (2.0 * ke) / (dof * KB_KJ_MOL_K)
            return etot, t_inst, bool(math.isfinite(etot) and math.isfinite(t_inst))

        # Settle onto Velocity-Verlet shadow Hamiltonian at 300 K before NVE production.
        stepper.step(settle_steps)
        wp.synchronize_device(device)
        if mode == "full":
            _settle_spme_stepper_temp(
                stepper, masses, dof, target_temp_k=temp_k, device=device, n_rounds=4, samples_per_round=20, stride=50
            )

        times_ps: list[float] = [0.0]
        energies: list[float] = []
        temps: list[float] = []
        e0, t0_k, fin0 = _sample()
        energies.append(e0)
        temps.append(t0_k)
        all_finite = fin0

        rb0 = stepper.rebuild_count
        wp.synchronize_device(device)
        t_wall0 = time.perf_counter()
        n_blocks = n_steps // stride
        for blk in range(1, n_blocks + 1):
            stepper.step(stride)
            wp.synchronize_device(device)
            e_s, t_s, fin_s = _sample()
            times_ps.append(blk * stride * dt_ps)
            energies.append(e_s)
            temps.append(t_s)
            all_finite = all_finite and fin_s
        wp.synchronize_device(device)
        elapsed_s = time.perf_counter() - t_wall0
        rebuilds = stepper.rebuild_count - rb0
        oh_overflow = int(stepper.oh_overflow_wp.numpy()[0])
    finally:
        stepper.close()

    e_arr = np.asarray(energies, dtype=np.float64)
    t_arr = np.asarray(temps, dtype=np.float64)
    t_ns_arr = np.asarray(times_ps, dtype=np.float64) * 1e-3
    rel_arr = (e_arr - e0) / abs(e0)
    slope_per_ns, ols_r2 = _ols_slope_and_r2(t_ns_arr, rel_arr)
    slope_kj_per_ns, _ = _ols_slope_and_r2(t_ns_arr, e_arr)
    temp_avg = float(np.mean(t_arr))
    temp_std = float(np.std(t_arr))
    drift_kt_ns_dof = slope_kj_per_ns / max(1e-30, KB_KJ_MOL_K * temp_avg * dof)
    max_abs_rel = float(np.max(np.abs(rel_arr)))
    final_abs_rel = float(abs(rel_arr[-1]))
    std_rel = float(np.std(rel_arr))
    steps_per_s = n_steps / elapsed_s
    ns_per_day = steps_per_s * dt_ps * 86.4

    # Matched OpenMM CUDA PME baselines (single & mixed) from the identical equilibrated (pos_eq, vel_eq).
    openmm_baselines: dict[str, Any] = {}
    if eq_plat_name == "CUDA":
        for prec in ("single", "mixed"):
            props = {"Precision": prec}
            if prec == "mixed":
                props["DeterministicForces"] = "true"
            integ = openmm.VerletIntegrator(dt_ps * unit.picosecond)
            ctx = openmm.Context(omm_sys, integ, openmm.Platform.getPlatformByName("CUDA"), props)
            ctx.setPositions(pos_eq)
            ctx.setVelocities(vel_eq)
            integ.step(settle_steps)
            es_o: list[float] = []
            ts_o: list[float] = []
            s0 = ctx.getState(getEnergy=True)
            ke0 = s0.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
            pe0 = s0.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
            es_o.append(pe0 + ke0)
            ts_o.append((2.0 * ke0) / (dof * KB_KJ_MOL_K))
            t_o0 = time.perf_counter()
            for _ in range(n_blocks):
                integ.step(stride)
                st_o = ctx.getState(getEnergy=True)
                ke_o = st_o.getKineticEnergy().value_in_unit(unit.kilojoule_per_mole)
                pe_o = st_o.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
                es_o.append(pe_o + ke_o)
                ts_o.append((2.0 * ke_o) / (dof * KB_KJ_MOL_K))
            o_elapsed = time.perf_counter() - t_o0
            del ctx, integ
            ea = np.asarray(es_o, dtype=np.float64)
            ta = np.asarray(ts_o, dtype=np.float64)
            ra = (ea - ea[0]) / abs(ea[0])
            o_sl_rel, o_r2 = _ols_slope_and_r2(t_ns_arr, ra)
            o_sl_kj, _ = _ols_slope_and_r2(t_ns_arr, ea)
            o_tavg = float(np.mean(ta))
            openmm_baselines[f"cuda_{prec}"] = {
                "precision": prec,
                "elapsed_s": o_elapsed,
                "e0_kj_mol": float(ea[0]),
                "max_abs_rel_dev": float(np.max(np.abs(ra))),
                "final_abs_rel_dev": float(abs(ra[-1])),
                "std_rel_dev": float(np.std(ra)),
                "ols_drift_per_ns": o_sl_rel,
                "ols_drift_kt_per_ns_per_dof": o_sl_kj / max(1e-30, KB_KJ_MOL_K * o_tavg * dof),
                "ols_r2": o_r2,
                "temp_avg_k": o_tavg,
                "temp_std_k": float(np.std(ta)),
                "rel_de": [float(x) for x in ra],
                "temp_k": [float(x) for x in ta],
            }

    passed = (
        all_finite
        and oh_overflow == 0
        and max_abs_rel < 2e-3
        and 285.0 <= temp_avg <= 315.0
        and temp_std < 15.0
        and rebuilds > 0
    )
    return {
        "passed": bool(passed),
        "n_molecules": n_mol,
        "n_atoms": 3 * n_mol,
        "dof": dof,
        "dtype": "float32",
        "cuda_graph": True,
        "rc_nm": rc_nm,
        "tol": tol,
        "alpha_inv_nm": float(alpha),
        "grid": list(grid),
        "order": 5,
        "dt_ps": dt_ps,
        "n_steps": n_steps,
        "total_ps": n_steps * dt_ps,
        "sample_stride": stride,
        "n_samples": len(energies),
        "elapsed_s": elapsed_s,
        "steps_per_s": steps_per_s,
        "ns_per_day": ns_per_day,
        "e0_kj_mol": e0,
        "max_abs_rel_dev": max_abs_rel,
        "final_abs_rel_dev": final_abs_rel,
        "std_rel_dev": std_rel,
        "ols_drift_per_ns": slope_per_ns,
        "ols_drift_kt_per_ns_per_dof": drift_kt_ns_dof,
        "ols_r2": ols_r2,
        "temp_avg_k": temp_avg,
        "temp_std_k": temp_std,
        "rebuild_count": rebuilds,
        "oh_overflow": oh_overflow,
        "all_finite": all_finite,
        "openmm_baselines": openmm_baselines,
        "trace": {
            "times_ps": times_ps,
            "rel_de": [float(r) for r in rel_arr],
            "temp_k": [float(t) for t in t_arr],
        },
        "thresholds": {
            "max_abs_rel_dev_lt": 2e-3,
            "temp_range_k": [285.0, 315.0],
            "temp_std_k_lt": 15.0,
            "oh_overflow_eq": 0,
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="JCTC statistical MD validation suite (F10a–d, F10f, SPME).")
    parser.add_argument("--mode", choices=("fast", "full"), default="full")
    parser.add_argument(
        "--only",
        choices=("all", "nve", "dt2", "spce", "ala2", "fp", "spme_rdf", "spme_nve"),
        default="all",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--json", nargs="?", const="-", default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results: dict[str, Any] = {
        "mode": args.mode,
        "device": args.device,
        "provenance": collect_provenance(args.device),
    }
    stream = sys.stderr if args.json == "-" else sys.stdout
    with redirect_stdout(stream):
        if args.only in ("all", "nve"):
            results["f10a_long_nve"] = run_f10a_long_nve(mode=args.mode, device=args.device)
        if args.only in ("all", "dt2"):
            results["f10b_dt2_convergence"] = run_f10b_dt2_convergence(mode=args.mode, device=args.device)
        if args.only in ("all", "spce"):
            results["f10c_spce_rdf_diffusion"] = run_f10c_spce_rdf_diffusion(mode=args.mode, device=args.device)
        if args.only in ("all", "ala2"):
            results["f10d_ala2_ramachandran"] = run_f10d_ala2_ramachandran(mode=args.mode, device=args.device)
        if args.only in ("all", "fp"):
            results["f10f_fp_error_distributions"] = run_f10f_fp_error_distributions(
                mode=args.mode, device=args.device
            )
        if args.only in ("all", "spme_rdf"):
            results["spme_rdf_diffusion"] = run_spme_rdf_diffusion(mode=args.mode, device=args.device)
        if args.only in ("all", "spme_nve"):
            results["spme_nve"] = run_spme_nve(mode=args.mode, device=args.device)

    all_passed = all(v["passed"] for k, v in results.items() if isinstance(v, dict) and "passed" in v)
    results["all_passed"] = all_passed

    if args.json == "-":
        print(json.dumps(results, indent=2))
    else:
        if args.json is not None:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        for k, v in results.items():
            if isinstance(v, dict) and "passed" in v:
                print(f"{k}: passed={v['passed']}")
        print(f"all_passed={all_passed}")
    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
