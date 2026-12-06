"""Head-to-head RTX 3090 GPU throughput comparison: `atoms` (Warp) vs OpenMM CUDA & OpenCL (F10g)."""

from __future__ import annotations

import argparse
import ctypes.util
import json
import math
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import warp as wp
from openmm import unit

# Allow running both `python benchmarks/bench_openmm_gpu.py` and module execution.
_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)

import bench_amber
import bench_ewald
import bench_lj
from _provenance import collect_provenance

from atoms.ewald import ewald_choose_parameters
from atoms.lj import lj_energy_forces
from atoms.spme import (
    SPMEWaterStepper,
    spme_choose_parameters,
    spme_energy_forces,
)


@dataclass(frozen=True)
class OpenMMPlatformInfo:
    """Detected OpenMM platforms and RTX 3090 OpenCL device properties."""

    openmm_version: str
    available_platforms: tuple[str, ...]
    cuda_available: bool
    lib_openmm_cuda_found: bool
    plugin_load_failures: tuple[str, ...]
    gpu_platform: str
    opencl_platform_name: str
    device_name: str
    precision: str
    use_cpu_pme: str


@dataclass(frozen=True)
class SpeedCompareRow:
    """Throughput comparison entry for one engine/configuration."""

    benchmark: str
    engine: str
    method: str
    precision: str
    execution_mode: str
    n_atoms: int
    dt_ps: float
    warmup_steps: int
    measured_steps: int
    elapsed_s: float
    steps_per_s: float
    ns_per_day: float
    ms_per_step: float
    rel_energy_drift: float
    all_finite: bool
    speedup_vs_openmm_opencl: float | None = None
    speedup_vs_openmm_cuda: float | None = None
    speedup_vs_openmm_cuda_mixed: float | None = None
    n_trials: int = 1
    steps_per_s_sd: float = 0.0
    ns_per_day_sd: float = 0.0
    ms_per_step_sd: float = 0.0
    grid: list[int] | None = None
    alpha: float | None = None
    rebuilds: float | None = None
    speedup_vs_openmm_cuda_pme: float | None = None
    speedup_vs_openmm_cuda_mixed_pme: float | None = None
    speedup_vs_openmm_opencl_pme: float | None = None
    speedup_vs_atoms_ewald: float | None = None


def probe_openmm_platforms(precision: str = "single") -> OpenMMPlatformInfo:
    """Probe OpenMM platforms cleanly without modifying `.venv` or installing plugins."""
    names = tuple(
        openmm.Platform.getPlatform(i).getName()
        for i in range(openmm.Platform.getNumPlatforms())
    )
    failures = tuple(openmm.Platform.getPluginLoadFailures())
    cuda_available = "CUDA" in names
    site_dir = Path(openmm.__file__).resolve().parent.parent
    plugin_dirs = [
        site_dir / "OpenMM.libs" / "lib" / "plugins",
        site_dir / "openmm_cuda_12.libs",
        Path(openmm.__file__).resolve().parent / "lib" / "plugins",
    ]
    cuda_so_exists = any(
        any(d.glob("*CUDA*.so*")) or any(d.glob("*OpenMMCUDA*.so*"))
        for d in plugin_dirs
        if d.is_dir()
    )
    lib_found = cuda_available or cuda_so_exists or (ctypes.util.find_library("OpenMMCUDA") is not None)

    ocl_plat = ""
    dev_name = ""
    prec_val = ""
    cpu_pme = ""
    gpu_plat = "CUDA" if cuda_available else ("OpenCL" if "OpenCL" in names else "Reference")
    if cuda_available:
        plat = openmm.Platform.getPlatformByName("CUDA")
        sys_probe = openmm.System()
        sys_probe.addParticle(bench_lj.ARGON_MASS_DA)
        integ = openmm.VerletIntegrator(0.001)
        ctx = openmm.Context(sys_probe, integ, plat, {"Precision": precision})
        dev_name = plat.getPropertyValue(ctx, "DeviceName")
        prec_val = plat.getPropertyValue(ctx, "Precision")
        cpu_pme = plat.getPropertyValue(ctx, "UseCpuPme")
        del ctx, integ
    if "OpenCL" in names:
        plat = openmm.Platform.getPlatformByName("OpenCL")
        sys_probe = openmm.System()
        sys_probe.addParticle(bench_lj.ARGON_MASS_DA)
        integ = openmm.VerletIntegrator(0.001)
        ctx = openmm.Context(sys_probe, integ, plat, {"Precision": precision})
        ocl_plat = plat.getPropertyValue(ctx, "OpenCLPlatformName")
        if not dev_name:
            dev_name = plat.getPropertyValue(ctx, "DeviceName")
            prec_val = plat.getPropertyValue(ctx, "Precision")
            cpu_pme = plat.getPropertyValue(ctx, "UseCpuPme")
        del ctx, integ

    return OpenMMPlatformInfo(
        openmm_version=openmm.__version__,
        available_platforms=names,
        cuda_available=cuda_available,
        lib_openmm_cuda_found=lib_found,
        plugin_load_failures=failures,
        gpu_platform=gpu_plat,
        opencl_platform_name=ocl_plat,
        device_name=dev_name,
        precision=prec_val,
        use_cpu_pme=cpu_pme,
    )


def _mean_sd(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0)


def _extract_openmm_pme_params(
    system: openmm.System,
    ctx: openmm.Context,
) -> tuple[float | None, list[int] | None]:
    """Read resolved `(alpha, [nx, ny, nz])` from an active OpenMM PME context."""
    for f_idx in range(system.getNumForces()):
        force = system.getForce(f_idx)
        if isinstance(force, openmm.NonbondedForce) and (
            force.getNonbondedMethod() == openmm.NonbondedForce.PME
        ):
            alpha, nx, ny, nz = force.getPMEParametersInContext(ctx)
            return float(alpha), [int(nx), int(ny), int(nz)]
    return None, None


def _equilibrate_spce_liquid(
    n_molecules: int,
    pos0: np.ndarray,
    masses: np.ndarray,
    box: tuple[float, float, float],
    *,
    rc_nm: float,
    tol: float,
    dt_ps: float,
    eq_steps: int,
    temp_k: float = bench_ewald.SPCE_TEMP_K,
    seed: int = 20261124,
) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrate lattice SPC/E water into a 300 K liquid state shared identically by both engines."""
    omm_sys = _build_openmm_spce_system(
        n_molecules,
        box,
        nb_method=openmm.NonbondedForce.PME,
        rc_nm=rc_nm,
        tol=tol,
    )
    avail = {
        openmm.Platform.getPlatform(i).getName()
        for i in range(openmm.Platform.getNumPlatforms())
    }
    if "CUDA" in avail:
        plat_name, props = "CUDA", {"Precision": "mixed", "DeterministicForces": "true"}
    elif "OpenCL" in avail:
        plat_name, props = "OpenCL", {"Precision": "mixed"}
    else:
        plat_name, props = "Reference", {}

    integ = openmm.LangevinMiddleIntegrator(
        temp_k * unit.kelvin,
        2.0 / unit.picosecond,
        dt_ps * unit.picosecond,
    )
    integ.setRandomNumberSeed(seed)
    ctx = openmm.Context(omm_sys, integ, openmm.Platform.getPlatformByName(plat_name), props)
    ctx.setPositions(pos0)
    openmm.LocalEnergyMinimizer.minimize(ctx, 10.0, 200)
    ctx.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)
    if eq_steps > 0:
        integ.step(eq_steps)
    st = ctx.getState(getPositions=True, getVelocities=True)
    pos_eq = np.asarray(st.getPositions(asNumpy=True).value_in_unit(unit.nanometer), dtype=np.float64)
    vel_eq = np.asarray(
        st.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond),
        dtype=np.float64,
    )
    vel_eq -= np.sum(masses[:, None] * vel_eq, axis=0, keepdims=True) / float(np.sum(masses))
    del ctx, integ
    return pos_eq, vel_eq


def _measure_openmm_nve(
    system: openmm.System,
    pos_nm: np.ndarray,
    vel_nm_ps: np.ndarray,
    *,
    dt_ps: float,
    warmup_steps: int,
    measured_steps: int,
    platform_name: str,
    platform_props: dict[str, str],
    n_trials: int = 1,
) -> tuple[float, float, float, float, float, bool, float, float, float, float | None, list[int] | None]:
    """Run NVE Velocity-Verlet in OpenMM and return timing stats (energy/D2H outside timed window)."""
    el_list: list[float] = []
    sps_list: list[float] = []
    nsd_list: list[float] = []
    mps_list: list[float] = []
    drift_list: list[float] = []
    all_fin = True
    pme_alpha: float | None = None
    pme_grid: list[int] | None = None

    plat = openmm.Platform.getPlatformByName(platform_name)
    for _ in range(max(1, int(n_trials))):
        integ = openmm.VerletIntegrator(dt_ps * unit.picosecond)
        ctx = openmm.Context(system, integ, plat, platform_props)
        ctx.setPositions(pos_nm)
        ctx.setVelocities(vel_nm_ps)
        if pme_alpha is None:
            pme_alpha, pme_grid = _extract_openmm_pme_params(system, ctx)

        if warmup_steps > 0:
            integ.step(warmup_steps)
        st0 = ctx.getState(getEnergy=True)
        e0 = st0.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) + st0.getKineticEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
        # Ensure GPU stream is idle before timing; ctx.getState() syncs without energy/D2H overhead.
        ctx.getState()
        t0 = time.perf_counter()
        integ.step(measured_steps)
        ctx.getState()
        elapsed_s = time.perf_counter() - t0

        st1 = ctx.getState(getEnergy=True, getPositions=True, getVelocities=True)
        e1 = st1.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole) + st1.getKineticEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
        pos1 = st1.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
        vel1 = st1.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)
        fin = bool(
            math.isfinite(e0)
            and math.isfinite(e1)
            and np.all(np.isfinite(pos1))
            and np.all(np.isfinite(vel1))
        )
        rel_drift = abs(e1 - e0) / abs(e0) if (fin and e0 != 0.0) else (0.0 if e1 == e0 else float("inf"))
        sps = measured_steps / elapsed_s
        nsd = sps * dt_ps * 86.4
        mps = (elapsed_s / measured_steps) * 1000.0
        del ctx, integ

        el_list.append(elapsed_s)
        sps_list.append(sps)
        nsd_list.append(nsd)
        mps_list.append(mps)
        drift_list.append(rel_drift)
        all_fin = all_fin and fin

    el_m, _ = _mean_sd(el_list)
    sps_m, sps_sd = _mean_sd(sps_list)
    nsd_m, nsd_sd = _mean_sd(nsd_list)
    mps_m, mps_sd = _mean_sd(mps_list)
    drift_m, _ = _mean_sd(drift_list)
    return el_m, sps_m, nsd_m, mps_m, drift_m, all_fin, sps_sd, nsd_sd, mps_sd, pme_alpha, pme_grid


def _build_openmm_argon_system(n_atoms: int, box: tuple[float, float, float]) -> openmm.System:
    sys_omm = openmm.System()
    sys_omm.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box[0], 0.0, 0.0),
        openmm.Vec3(0.0, box[1], 0.0),
        openmm.Vec3(0.0, 0.0, box[2]),
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    nb.setCutoffDistance(bench_lj.ARGON_RC_NM)
    nb.setUseDispersionCorrection(True)
    for _ in range(n_atoms):
        sys_omm.addParticle(bench_lj.ARGON_MASS_DA)
        nb.addParticle(0.0, bench_lj.ARGON_SIGMA_NM, bench_lj.ARGON_EPSILON_KJ_MOL)
    sys_omm.addForce(nb)
    return sys_omm


def _build_openmm_spce_system(
    n_molecules: int,
    box: tuple[float, float, float],
    *,
    nb_method: Any,
    rc_nm: float,
    tol: float,
) -> openmm.System:
    sys_omm = openmm.System()
    sys_omm.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box[0], 0.0, 0.0),
        openmm.Vec3(0.0, box[1], 0.0),
        openmm.Vec3(0.0, 0.0, box[2]),
    )
    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(nb_method)
    nb.setCutoffDistance(rc_nm)
    nb.setEwaldErrorTolerance(tol)
    nb.setUseDispersionCorrection(False)

    for m in range(n_molecules):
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


def _build_openmm_batched_ala2_system(
    n_replicas: int,
    pos_batch: np.ndarray,
    vel_batch: np.ndarray,
    *,
    lattice_spacing_nm: float = 100.0,
    cutoff_nm: float = 2.0,
) -> tuple[openmm.System, np.ndarray, np.ndarray]:
    """Replicate single-Ala2 OpenMM system onto a 100 nm lattice with CutoffNonPeriodic (rc=2.0 nm, RF=1.0)."""
    _, single_sys, _, _ = bench_amber._build_ala2_topology()
    n_per = single_sys.getNumParticles()
    batched = openmm.System()
    bf = openmm.HarmonicBondForce()
    af = openmm.HarmonicAngleForce()
    tf = openmm.PeriodicTorsionForce()
    nb = openmm.NonbondedForce()
    if n_replicas == 1:
        nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    else:
        nb.setNonbondedMethod(openmm.NonbondedForce.CutoffNonPeriodic)
        nb.setCutoffDistance(cutoff_nm)
        # Match atoms' vacuum NoCutoff Hamiltonian instead of OpenMM's default RF=78.3 water dielectric.
        nb.setReactionFieldDielectric(1.0)

    src_bonds = src_angles = src_torsions = src_nb = None
    for f_idx in range(single_sys.getNumForces()):
        f = single_sys.getForce(f_idx)
        if isinstance(f, openmm.HarmonicBondForce):
            src_bonds = f
        elif isinstance(f, openmm.HarmonicAngleForce):
            src_angles = f
        elif isinstance(f, openmm.PeriodicTorsionForce):
            src_torsions = f
        elif isinstance(f, openmm.NonbondedForce):
            src_nb = f
    assert src_bonds is not None and src_angles is not None and src_torsions is not None and src_nb is not None

    masses_single = [single_sys.getParticleMass(i) for i in range(n_per)]
    bonds_single = [src_bonds.getBondParameters(i) for i in range(src_bonds.getNumBonds())]
    angles_single = [src_angles.getAngleParameters(i) for i in range(src_angles.getNumAngles())]
    torsions_single = [src_torsions.getTorsionParameters(i) for i in range(src_torsions.getNumTorsions())]
    nb_particles = [src_nb.getParticleParameters(i) for i in range(src_nb.getNumParticles())]
    nb_exceptions = [src_nb.getExceptionParameters(i) for i in range(src_nb.getNumExceptions())]

    grid_n = math.ceil(n_replicas ** (1.0 / 3.0))
    pos_out = np.empty((n_replicas, n_per, 3), dtype=np.float64)
    for rep in range(n_replicas):
        off = rep * n_per
        for m in masses_single:
            batched.addParticle(m)
        for i, j, r0, k in bonds_single:
            bf.addBond(off + i, off + j, r0, k)
        for i, j, k, th0, kth in angles_single:
            af.addAngle(off + i, off + j, off + k, th0, kth)
        for i, j, k, l_idx, mult, ph, kp in torsions_single:
            tf.addTorsion(off + i, off + j, off + k, off + l_idx, mult, ph, kp)
        for q, sig, eps in nb_particles:
            nb.addParticle(q, sig, eps)
        for i, j, qp, sig, eps in nb_exceptions:
            nb.addException(off + i, off + j, qp, sig, eps)

        ix = rep % grid_n
        iy = (rep // grid_n) % grid_n
        iz = rep // (grid_n * grid_n)
        shift = np.array([ix, iy, iz], dtype=np.float64) * lattice_spacing_nm
        pos_out[rep] = pos_batch[rep] + shift[None, :]

    batched.addForce(bf)
    batched.addForce(af)
    batched.addForce(tf)
    batched.addForce(nb)
    return batched, pos_out.reshape(-1, 3), vel_batch.reshape(-1, 3)


def _spme_water_total_energy_f64(
    pos: np.ndarray,
    vel: np.ndarray,
    masses: np.ndarray,
    charges: np.ndarray,
    exclusions: list[tuple[int, int]],
    box: tuple[float, float, float],
    alpha: float,
    rc_nm: float,
    grid: tuple[int, int, int],
    device: str,
) -> float:
    """Evaluate full flexible SPC/E SPME total energy in f64 outside the timed loop."""
    e_el = spme_energy_forces(
        pos,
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
        pos[0::3],
        box=box,
        epsilon=bench_ewald.SPCE_EPS_O_KJ_MOL,
        sigma=bench_ewald.SPCE_SIGMA_O_NM,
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
    e_bond = 0.5 * bench_ewald.SPCE_K_BOND * float(
        np.sum((r1 - bench_ewald.SPCE_R0_NM) ** 2 + (r2 - bench_ewald.SPCE_R0_NM) ** 2)
    )
    cos_t = np.clip(np.sum(d1 * d2, axis=1) / (r1 * r2), -1.0, 1.0)
    e_ang = 0.5 * bench_ewald.SPCE_K_ANGLE * float(
        np.sum((np.arccos(cos_t) - bench_ewald.SPCE_THETA0_RAD) ** 2)
    )
    ke = 0.5 * float(np.sum(masses[:, None] * (vel * vel), dtype=np.float64))
    return e_el + e_lj + e_bond + e_ang + ke


def _measure_atoms_spme_nve(
    n_mol: int,
    pos0: np.ndarray,
    vel0: np.ndarray,
    masses: np.ndarray,
    charges: np.ndarray,
    exclusions: list[tuple[int, int]],
    box: tuple[float, float, float],
    *,
    rc_nm: float,
    tol: float,
    dt_ps: float,
    warmup_steps: int,
    measured_steps: int,
    use_cuda_graph: bool,
    device: str,
    n_trials: int,
) -> SpeedCompareRow:
    """Benchmark `SPMEWaterStepper` (`f32`) over `n_trials` on an equilibrated SPC/E box."""
    alpha, grid = spme_choose_parameters(box, rc_nm, tol=tol, order=5, smooth=True)
    el_list: list[float] = []
    sps_list: list[float] = []
    nsd_list: list[float] = []
    mps_list: list[float] = []
    drift_list: list[float] = []
    rb_list: list[float] = []
    all_fin = True

    for _ in range(max(1, int(n_trials))):
        stepper = SPMEWaterStepper(
            pos0,
            vel0,
            box,
            rc=rc_nm,
            alpha=alpha,
            grid=grid,
            order=5,
            dt=dt_ps,
            dtype=np.float32,
            device=device,
            use_cuda_graph=use_cuda_graph,
        )
        try:
            # Pure unrescaled NVE warmup matching OpenMM on the shared equilibrated liquid state.
            if warmup_steps > 0:
                stepper.step(warmup_steps)
            wp.synchronize_device(device)

            pos_i = stepper.pos_wp.numpy().astype(np.float64, copy=False)
            vel_i = stepper.vel_wp.numpy().astype(np.float64, copy=False)
            e0 = _spme_water_total_energy_f64(
                pos_i, vel_i, masses, charges, exclusions, box, alpha, rc_nm, grid, device
            )
            rb0 = stepper.rebuild_count
            wp.synchronize_device(device)

            t0 = time.perf_counter()
            stepper.step(measured_steps)
            wp.synchronize_device(device)
            elapsed_s = time.perf_counter() - t0
            rebuilds = stepper.rebuild_count - rb0

            pos_f = stepper.pos_wp.numpy().astype(np.float64, copy=False)
            vel_f = stepper.vel_wp.numpy().astype(np.float64, copy=False)
            forces_f = stepper.forces_wp.numpy()
            fin = bool(
                math.isfinite(e0)
                and np.all(np.isfinite(pos_f))
                and np.all(np.isfinite(vel_f))
                and np.all(np.isfinite(forces_f))
            )
            if fin:
                e1 = _spme_water_total_energy_f64(
                    pos_f, vel_f, masses, charges, exclusions, box, alpha, rc_nm, grid, device
                )
                fin = math.isfinite(e1)
                rel_drift = abs(e1 - e0) / abs(e0) if (fin and e0 != 0.0) else (0.0 if e1 == e0 else float("inf"))
            else:
                rel_drift = float("inf")
        finally:
            stepper.close()

        sps = measured_steps / elapsed_s
        nsd = sps * dt_ps * 86.4
        mps = (elapsed_s / measured_steps) * 1000.0
        el_list.append(elapsed_s)
        sps_list.append(sps)
        nsd_list.append(nsd)
        mps_list.append(mps)
        drift_list.append(rel_drift)
        rb_list.append(float(rebuilds))
        all_fin = all_fin and fin

    el_m, _ = _mean_sd(el_list)
    sps_m, sps_sd = _mean_sd(sps_list)
    nsd_m, nsd_sd = _mean_sd(nsd_list)
    mps_m, mps_sd = _mean_sd(mps_list)
    drift_m, _ = _mean_sd(drift_list)
    rb_m, _ = _mean_sd(rb_list)
    return SpeedCompareRow(
        benchmark=f"SPC/E Water (M={n_mol:,})",
        engine="atoms",
        method="SPME",
        precision="f32",
        execution_mode="cuda_graph" if use_cuda_graph else "python_loop",
        n_atoms=3 * n_mol,
        dt_ps=dt_ps,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        elapsed_s=el_m,
        steps_per_s=sps_m,
        ns_per_day=nsd_m,
        ms_per_step=mps_m,
        rel_energy_drift=drift_m,
        all_finite=all_fin,
        n_trials=len(el_list),
        steps_per_s_sd=sps_sd,
        ns_per_day_sd=nsd_sd,
        ms_per_step_sd=mps_sd,
        grid=list(grid),
        alpha=alpha,
        rebuilds=rb_m,
    )


def _attach_speedups(rows: list[SpeedCompareRow]) -> list[SpeedCompareRow]:
    ocl_baselines: dict[tuple[str, int], float] = {}
    cuda_baselines: dict[tuple[str, int], float] = {}
    cuda_mixed_baselines: dict[tuple[str, int], float] = {}
    pme_ocl_baselines: dict[tuple[str, int], float] = {}
    pme_cuda_baselines: dict[tuple[str, int], float] = {}
    pme_cuda_mixed_baselines: dict[tuple[str, int], float] = {}
    atoms_ewald_baselines: dict[tuple[str, int, str], float] = {}
    atoms_ewald_cg_baselines: dict[tuple[str, int], float] = {}

    for r in rows:
        if r.engine == "OpenMM" and r.method in ("CutoffPeriodic", "NoCutoff", "CutoffNonPeriodic", "Ewald"):
            if r.execution_mode == "OpenCL":
                ocl_baselines[(r.benchmark, r.n_atoms)] = r.steps_per_s
            elif r.execution_mode == "CUDA":
                cuda_baselines[(r.benchmark, r.n_atoms)] = r.steps_per_s
            elif r.execution_mode == "CUDA_mixed":
                cuda_mixed_baselines[(r.benchmark, r.n_atoms)] = r.steps_per_s
        elif r.engine == "OpenMM" and r.method == "PME":
            if r.execution_mode == "OpenCL":
                pme_ocl_baselines[(r.benchmark, r.n_atoms)] = r.steps_per_s
            elif r.execution_mode == "CUDA":
                pme_cuda_baselines[(r.benchmark, r.n_atoms)] = r.steps_per_s
            elif r.execution_mode == "CUDA_mixed":
                pme_cuda_mixed_baselines[(r.benchmark, r.n_atoms)] = r.steps_per_s
        elif r.engine == "atoms" and r.method == "Ewald":
            atoms_ewald_baselines[(r.benchmark, r.n_atoms, r.execution_mode)] = r.steps_per_s
            if r.execution_mode == "cuda_graph":
                atoms_ewald_cg_baselines[(r.benchmark, r.n_atoms)] = r.steps_per_s

    out: list[SpeedCompareRow] = []
    for r in rows:
        key = (r.benchmark, r.n_atoms)
        if r.engine == "atoms" and r.method == "SPME":
            base_ocl = pme_ocl_baselines.get(key)
            base_cuda = pme_cuda_baselines.get(key)
            base_cm = pme_cuda_mixed_baselines.get(key)
            base_ew = atoms_ewald_baselines.get((r.benchmark, r.n_atoms, r.execution_mode))
            if base_ew is None:
                base_ew = atoms_ewald_cg_baselines.get(key)
            sp_ocl = (r.steps_per_s / base_ocl) if (base_ocl is not None and base_ocl > 0.0) else None
            sp_cuda = (r.steps_per_s / base_cuda) if (base_cuda is not None and base_cuda > 0.0) else None
            sp_cm = (r.steps_per_s / base_cm) if (base_cm is not None and base_cm > 0.0) else None
            sp_ew = (r.steps_per_s / base_ew) if (base_ew is not None and base_ew > 0.0) else None
            out.append(
                SpeedCompareRow(
                    **{
                        **asdict(r),
                        "speedup_vs_openmm_opencl": sp_ocl,
                        "speedup_vs_openmm_cuda": sp_cuda,
                        "speedup_vs_openmm_cuda_mixed": sp_cm,
                        "speedup_vs_openmm_cuda_pme": sp_cuda,
                        "speedup_vs_openmm_cuda_mixed_pme": sp_cm,
                        "speedup_vs_openmm_opencl_pme": sp_ocl,
                        "speedup_vs_atoms_ewald": sp_ew,
                    }
                )
            )
            continue

        base_ocl = ocl_baselines.get(key)
        base_cuda = cuda_baselines.get(key)
        base_cm = cuda_mixed_baselines.get(key)
        sp_ocl = (
            (r.steps_per_s / base_ocl)
            if (base_ocl is not None and base_ocl > 0.0 and r.engine == "atoms")
            else None
        )
        sp_cuda = (
            (r.steps_per_s / base_cuda)
            if (base_cuda is not None and base_cuda > 0.0 and r.engine == "atoms")
            else None
        )
        sp_cm = (
            (r.steps_per_s / base_cm)
            if (base_cm is not None and base_cm > 0.0 and r.engine == "atoms")
            else None
        )
        out.append(
            SpeedCompareRow(
                **{
                    **asdict(r),
                    "speedup_vs_openmm_opencl": sp_ocl,
                    "speedup_vs_openmm_cuda": sp_cuda,
                    "speedup_vs_openmm_cuda_mixed": sp_cm,
                }
            )
        )
    return out


def _aggregate_atoms_trials(
    trial_results: list[Any],
    *,
    benchmark: str,
    method: str,
    execution_mode: str,
    warmup_steps: int,
    measured_steps: int,
) -> SpeedCompareRow:
    el_m, _ = _mean_sd([r.elapsed_s for r in trial_results])
    sps_m, sps_sd = _mean_sd([r.steps_per_s for r in trial_results])
    nsd_m, nsd_sd = _mean_sd([r.ns_per_day for r in trial_results])
    mps_m, mps_sd = _mean_sd([r.ms_per_step for r in trial_results])
    drift_m, _ = _mean_sd([r.rel_energy_drift for r in trial_results])
    r0 = trial_results[0]
    return SpeedCompareRow(
        benchmark=benchmark,
        engine="atoms",
        method=method,
        precision="f32",
        execution_mode=execution_mode,
        n_atoms=r0.n_atoms,
        dt_ps=r0.dt_ps,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        elapsed_s=el_m,
        steps_per_s=sps_m,
        ns_per_day=nsd_m,
        ms_per_step=mps_m,
        rel_energy_drift=drift_m,
        all_finite=all(r.all_finite for r in trial_results),
        n_trials=len(trial_results),
        steps_per_s_sd=sps_sd,
        ns_per_day_sd=nsd_sd,
        ms_per_step_sd=mps_sd,
    )


def run_openmm_gpu_suite(
    *,
    mode: str = "full",
    device: str = "cuda:0",
    only: str = "all",
) -> dict[str, Any]:
    """Run head-to-head `atoms` vs OpenMM CUDA (single/mixed) & OpenCL GPU throughput suite."""
    wp.init()
    plat_info = probe_openmm_platforms(precision="single")
    # (platform_name, precision, execution_mode_label)
    gpu_configs: list[tuple[str, str, str]] = []
    if "CUDA" in plat_info.available_platforms:
        gpu_configs.append(("CUDA", "single", "CUDA"))
        if mode == "full":
            gpu_configs.append(("CUDA", "mixed", "CUDA_mixed"))
    if "OpenCL" in plat_info.available_platforms:
        gpu_configs.append(("OpenCL", "single", "OpenCL"))

    n_trials = 5 if mode == "full" else 1
    rows: list[SpeedCompareRow] = []
    exec_modes = [True] if mode == "fast" else [False, True]
    cert_ablation: list[dict[str, Any]] = []
    ewald_cert_ablation: list[dict[str, Any]] = []

    # 1. Equilibrated Liquid LJ Argon (94.4 K, 100k & 1M)
    if only in ("all", "lj"):
        lj_sizes = ((100_000, 25, 100),) if mode == "fast" else ((100_000, 100, 1000), (1_000_000, 100, 500))
        for n_atoms, warmup, steps in lj_sizes:
            if mode == "full":
                pos0, vel0, box, fcc_cells, _ = bench_lj.equilibrate_liquid_argon(
                    n_atoms, temp_k=bench_lj.ARGON_TEMP_K, device=device
                )
            else:
                pos0, vel0, box, fcc_cells = bench_lj.make_fcc_argon(n_atoms)
            omm_sys = _build_openmm_argon_system(n_atoms, box)
            for plat_name, prec, mode_lbl in gpu_configs:
                el, sps, nsd, mps, drift, fin, sps_sd, nsd_sd, mps_sd, _, _ = _measure_openmm_nve(
                    omm_sys,
                    pos0,
                    vel0,
                    dt_ps=bench_lj.ARGON_DT_PS,
                    warmup_steps=warmup,
                    measured_steps=steps,
                    platform_name=plat_name,
                    platform_props={"Precision": prec},
                    n_trials=n_trials,
                )
                rows.append(
                    SpeedCompareRow(
                        benchmark="LJ Argon",
                        engine="OpenMM",
                        method="CutoffPeriodic",
                        precision=prec,
                        execution_mode=mode_lbl,
                        n_atoms=n_atoms,
                        dt_ps=bench_lj.ARGON_DT_PS,
                        warmup_steps=warmup,
                        measured_steps=steps,
                        elapsed_s=el,
                        steps_per_s=sps,
                        ns_per_day=nsd,
                        ms_per_step=mps,
                        rel_energy_drift=drift,
                        all_finite=fin,
                        n_trials=n_trials,
                        steps_per_s_sd=sps_sd,
                        ns_per_day_sd=nsd_sd,
                        ms_per_step_sd=mps_sd,
                    )
                )
            for atoms_method in ("cell_list", "verlet"):
                for use_graph in exec_modes:
                    trials = [
                        bench_lj.run_benchmark(
                            n_atoms,
                            warmup_steps=warmup,
                            measured_steps=steps,
                            use_cuda_graph=use_graph,
                            device=device,
                            method=atoms_method,
                            pos0=pos0,
                            vel0=vel0,
                            box=box,
                            fcc_cells=fcc_cells,
                        )
                        for _ in range(n_trials)
                    ]
                    rows.append(
                        _aggregate_atoms_trials(
                            trials,
                            benchmark="LJ Argon",
                            method=trials[0].method,
                            execution_mode="cuda_graph" if use_graph else "python_loop",
                            warmup_steps=warmup,
                            measured_steps=steps,
                        )
                    )
            if mode == "full":
                cert_ablation.append(
                    bench_lj.run_certification_overhead_ablation(
                        n_atoms,
                        warmup_steps=warmup,
                        measured_steps=steps,
                        n_trials=n_trials,
                        device=device,
                        pos0=pos0,
                        vel0=vel0,
                        box=box,
                    )
                )

    # 2. Alanine Dipeptide (1x single + 1024x batched, dt = 1 fs for stable unconstrained X-H bonds)
    if only in ("all", "amber"):
        ala2_dt_ps = 0.001
        amber_configs = ((1, 50, 500), (1024, 50, 500)) if mode == "fast" else ((1, 200, 5000), (1024, 200, 5000))
        for n_rep, warmup, steps in amber_configs:
            _, _, pos_b, vel_b = bench_amber.build_batched_ala2(n_rep)
            omm_sys, pos_omm, vel_omm = _build_openmm_batched_ala2_system(n_rep, pos_b, vel_b)
            omm_method = "NoCutoff" if n_rep == 1 else "CutoffNonPeriodic"
            if n_rep == 1:
                el_r, sps_r, nsd_r, mps_r, drift_r, fin_r, sps_sd_r, nsd_sd_r, mps_sd_r, _, _ = _measure_openmm_nve(
                    omm_sys,
                    pos_omm,
                    vel_omm,
                    dt_ps=ala2_dt_ps,
                    warmup_steps=warmup,
                    measured_steps=steps,
                    platform_name="Reference",
                    platform_props={},
                    n_trials=n_trials,
                )
                rows.append(
                    SpeedCompareRow(
                        benchmark="Ala2 1x",
                        engine="OpenMM",
                        method=omm_method,
                        precision="double",
                        execution_mode="Reference",
                        n_atoms=22,
                        dt_ps=ala2_dt_ps,
                        warmup_steps=warmup,
                        measured_steps=steps,
                        elapsed_s=el_r,
                        steps_per_s=sps_r,
                        ns_per_day=nsd_r,
                        ms_per_step=mps_r,
                        rel_energy_drift=drift_r,
                        all_finite=fin_r,
                        n_trials=n_trials,
                        steps_per_s_sd=sps_sd_r,
                        ns_per_day_sd=nsd_sd_r,
                        ms_per_step_sd=mps_sd_r,
                    )
                )
            bname = "Ala2 1x" if n_rep == 1 else f"Batched Ala2 ({n_rep}x)"
            for plat_name, prec, mode_lbl in gpu_configs:
                el, sps, nsd, mps, drift, fin, sps_sd, nsd_sd, mps_sd, _, _ = _measure_openmm_nve(
                    omm_sys,
                    pos_omm,
                    vel_omm,
                    dt_ps=ala2_dt_ps,
                    warmup_steps=warmup,
                    measured_steps=steps,
                    platform_name=plat_name,
                    platform_props={"Precision": prec},
                    n_trials=n_trials,
                )
                rows.append(
                    SpeedCompareRow(
                        benchmark=bname,
                        engine="OpenMM",
                        method=omm_method,
                        precision=prec,
                        execution_mode=mode_lbl,
                        n_atoms=22 * n_rep,
                        dt_ps=ala2_dt_ps,
                        warmup_steps=warmup,
                        measured_steps=steps,
                        elapsed_s=el,
                        steps_per_s=sps,
                        ns_per_day=nsd,
                        ms_per_step=mps,
                        rel_energy_drift=drift,
                        all_finite=fin,
                        n_trials=n_trials,
                        steps_per_s_sd=sps_sd,
                        ns_per_day_sd=nsd_sd,
                        ms_per_step_sd=mps_sd,
                    )
                )
            for use_graph in exec_modes:
                trials = [
                    bench_amber.run_benchmark(
                        n_rep,
                        warmup_steps=warmup,
                        measured_steps=steps,
                        dt_ps=ala2_dt_ps,
                        use_cuda_graph=use_graph,
                        device=device,
                    )
                    for _ in range(n_trials)
                ]
                rows.append(
                    _aggregate_atoms_trials(
                        trials,
                        benchmark=bname,
                        method="NoCutoff_batched",
                        execution_mode="cuda_graph" if use_graph else "python_loop",
                        warmup_steps=warmup,
                        measured_steps=steps,
                    )
                )

    # 3. Equilibrated 300 K Liquid SPC/E Water (M=750, 4000, 8000): OpenMM Ewald & PME vs atoms Ewald & SPME
    if only in ("all", "ewald", "spme"):
        ewald_sizes = ((750, 50, 100),) if mode == "fast" else ((750, 200, 500), (4000, 200, 200), (8000, 200, 100))
        spce_eq_steps = 200 if mode == "fast" else 2000
        for n_mol, warmup, steps in ewald_sizes:
            pos_lat, _, masses, charges, exclusions, box = bench_ewald.make_spce_water(n_mol)
            pos0, vel0 = _equilibrate_spce_liquid(
                n_mol,
                pos_lat,
                masses,
                box,
                rc_nm=bench_ewald.SPCE_RC_NM,
                tol=bench_ewald.SPCE_TOL,
                dt_ps=bench_ewald.SPCE_DT_PS,
                eq_steps=spce_eq_steps,
            )
            bname = f"SPC/E Water (M={n_mol:,})"
            omm_methods = (
                (("PME", openmm.NonbondedForce.PME),)
                if only == "spme"
                else (
                    ("Ewald", openmm.NonbondedForce.Ewald),
                    ("PME", openmm.NonbondedForce.PME),
                )
            )
            pme_steps = steps if mode == "fast" else 2000
            for omm_lbl, omm_enum in omm_methods:
                meas_steps = pme_steps if omm_lbl == "PME" else steps
                omm_sys = _build_openmm_spce_system(
                    n_mol,
                    box,
                    nb_method=omm_enum,
                    rc_nm=bench_ewald.SPCE_RC_NM,
                    tol=bench_ewald.SPCE_TOL,
                )
                for plat_name, prec, mode_lbl in gpu_configs:
                    el, sps, nsd, mps, drift, fin, sps_sd, nsd_sd, mps_sd, omm_alpha, omm_grid = _measure_openmm_nve(
                        omm_sys,
                        pos0,
                        vel0,
                        dt_ps=bench_ewald.SPCE_DT_PS,
                        warmup_steps=warmup,
                        measured_steps=meas_steps,
                        platform_name=plat_name,
                        platform_props={"Precision": prec},
                        n_trials=n_trials,
                    )
                    rows.append(
                        SpeedCompareRow(
                            benchmark=bname,
                            engine="OpenMM",
                            method=omm_lbl,
                            precision=prec,
                            execution_mode=mode_lbl,
                            n_atoms=3 * n_mol,
                            dt_ps=bench_ewald.SPCE_DT_PS,
                            warmup_steps=warmup,
                            measured_steps=meas_steps,
                            elapsed_s=el,
                            steps_per_s=sps,
                            ns_per_day=nsd,
                            ms_per_step=mps,
                            rel_energy_drift=drift,
                            all_finite=fin,
                            n_trials=n_trials,
                            steps_per_s_sd=sps_sd,
                            ns_per_day_sd=nsd_sd,
                            ms_per_step_sd=mps_sd,
                            grid=omm_grid,
                            alpha=omm_alpha,
                        )
                    )
            heur_cg_row: SpeedCompareRow | None = None
            if only in ("all", "ewald"):
                for use_graph in exec_modes:
                    trials = [
                        bench_ewald.run_benchmark(
                            n_mol,
                            warmup_steps=warmup,
                            measured_steps=steps,
                            use_cuda_graph=use_graph,
                            device=device,
                            pos0=pos0,
                            vel0=vel0,
                        )
                        for _ in range(n_trials)
                    ]
                    row = _aggregate_atoms_trials(
                        trials,
                        benchmark=bname,
                        method="Ewald",
                        execution_mode="cuda_graph" if use_graph else "python_loop",
                        warmup_steps=warmup,
                        measured_steps=steps,
                    )
                    rows.append(row)
                    if use_graph:
                        heur_cg_row = row

            for use_graph in exec_modes:
                rows.append(
                    _measure_atoms_spme_nve(
                        n_mol,
                        pos0,
                        vel0,
                        masses,
                        charges,
                        exclusions,
                        box,
                        rc_nm=bench_ewald.SPCE_RC_NM,
                        tol=bench_ewald.SPCE_TOL,
                        dt_ps=bench_ewald.SPCE_DT_PS,
                        warmup_steps=warmup,
                        measured_steps=pme_steps,
                        use_cuda_graph=use_graph,
                        device=device,
                        n_trials=n_trials,
                    )
                )

            if mode == "full" and only in ("all", "ewald"):
                a_h, k_h = ewald_choose_parameters(
                    box, bench_ewald.SPCE_RC_NM, tol=bench_ewald.SPCE_TOL, certified=False
                )
                a_c, k_c = ewald_choose_parameters(
                    box, bench_ewald.SPCE_RC_NM, tol=bench_ewald.SPCE_TOL, charges=charges, certified=True
                )
                nk_h = ((2 * k_h[0] + 1) * (2 * k_h[1] + 1) * (2 * k_h[2] + 1) - 1) // 2
                nk_c = ((2 * k_c[0] + 1) * (2 * k_c[1] + 1) * (2 * k_c[2] + 1) - 1) // 2
                entry: dict[str, Any] = {
                    "n_molecules": n_mol,
                    "n_atoms": 3 * n_mol,
                    "tol_kj_mol": bench_ewald.SPCE_TOL,
                    "heuristic_alpha": a_h,
                    "heuristic_kmax": list(k_h),
                    "heuristic_n_k": nk_h,
                    "certified_alpha": a_c,
                    "certified_kmax": list(k_c),
                    "certified_n_k": nk_c,
                    "k_vector_ratio": nk_c / max(1, nk_h),
                }
                # Measure runtime cost of certified=True on M=750 (tol=5e-4 kJ/mol and tol=1.0 kJ/mol).
                if n_mol == 750 and heur_cg_row is not None:
                    res_c5e4 = bench_ewald.run_benchmark(
                        n_mol,
                        warmup_steps=20,
                        measured_steps=50,
                        tol=bench_ewald.SPCE_TOL,
                        certified=True,
                        use_cuda_graph=True,
                        device=device,
                        pos0=pos0,
                        vel0=vel0,
                    )
                    res_c1 = bench_ewald.run_benchmark(
                        n_mol,
                        warmup_steps=20,
                        measured_steps=100,
                        tol=1.0,
                        certified=True,
                        use_cuda_graph=True,
                        device=device,
                        pos0=pos0,
                        vel0=vel0,
                    )
                    entry["heuristic_steps_per_s"] = heur_cg_row.steps_per_s
                    entry["certified_5e4_steps_per_s"] = res_c5e4.steps_per_s
                    entry["certified_5e4_ns_per_day"] = res_c5e4.ns_per_day
                    entry["certified_5e4_slowdown_vs_heuristic"] = (
                        heur_cg_row.steps_per_s / res_c5e4.steps_per_s
                    )
                    entry["certified_1kj_kmax"] = list(res_c1.kmax)
                    entry["certified_1kj_n_k"] = res_c1.n_k
                    entry["certified_1kj_steps_per_s"] = res_c1.steps_per_s
                    entry["certified_1kj_ns_per_day"] = res_c1.ns_per_day
                    entry["certified_1kj_slowdown_vs_heuristic"] = (
                        heur_cg_row.steps_per_s / res_c1.steps_per_s
                    )
                ewald_cert_ablation.append(entry)

    final_rows = _attach_speedups(rows)
    atoms_spme_summary = [
        asdict(r)
        for r in final_rows
        if r.engine == "atoms" and r.method == "SPME" and r.execution_mode == "cuda_graph"
    ]
    out: dict[str, Any] = {
        "mode": mode,
        "device": device,
        "n_trials": n_trials,
        "provenance": collect_provenance(device),
        "platform_probe": asdict(plat_info),
        "rows": [asdict(r) for r in final_rows],
    }
    if atoms_spme_summary:
        out["atoms_spme"] = atoms_spme_summary
    if cert_ablation:
        out["cert_overhead_ablation"] = cert_ablation
    if ewald_cert_ablation:
        out["ewald_certified_ablation"] = ewald_cert_ablation
    return out


def _format_human(report: dict[str, Any]) -> str:
    p = report["platform_probe"]
    lines = [
        (
            f"OpenMM {p['openmm_version']} | platforms={p['available_platforms']} | "
            f"cuda_available={p['cuda_available']} | libOpenMMCUDA={p['lib_openmm_cuda_found']} | "
            f"gpu={p['gpu_platform']} ({p['device_name']} / {p['precision']})"
        ),
        "",
        "| Benchmark | Engine | Method | Mode | Atoms | Steps/s | ns/day | vs CUDA | vs OpenCL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["rows"]:
        sp_c = f"{r['speedup_vs_openmm_cuda']:.2f}x" if r.get("speedup_vs_openmm_cuda") is not None else "—"
        sp_o = f"{r['speedup_vs_openmm_opencl']:.2f}x" if r.get("speedup_vs_openmm_opencl") is not None else "—"
        lines.append(
            f"| {r['benchmark']} | {r['engine']} | {r['method']} | {r['execution_mode']} | "
            f"{r['n_atoms']:,} | {r['steps_per_s']:,.2f} | {r['ns_per_day']:,.2f} | {sp_c} | {sp_o} |"
        )
    if "cert_overhead_ablation" in report:
        lines.extend(
            [
                "",
                "Certification Overhead Ablation (Verlet NL, f32 cuda_graph, r_skin=0.35*sigma):",
            ]
        )
        for ab in report["cert_overhead_ablation"]:
            lines.append(
                f"  N={ab['n_atoms']:,}: certified={ab['certified_steps_per_s']:,.2f} steps/s "
                f"({ab['certified_ms_per_step']:.4f} ms/step, {ab['rebuild_count']} rebuilds) | "
                f"uncertified(nstlist={ab['matched_nstlist']})={ab['uncertified_fixed_steps_per_s']:,.2f} steps/s "
                f"({ab['uncertified_fixed_ms_per_step']:.4f} ms/step) | "
                f"cert_overhead={ab['cert_overhead_pct']:+.2f}% "
                f"({ab['cert_overhead_ms_per_step']:+.4f} ms/step)"
            )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Head-to-head RTX 3090 GPU speed comparison (`atoms` vs OpenMM OpenCL)."
    )
    parser.add_argument("--mode", choices=("fast", "full"), default="full")
    parser.add_argument("--only", choices=("all", "lj", "amber", "ewald", "spme"), default="all")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--json", nargs="?", const="-", default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    stream = sys.stderr if args.json == "-" else sys.stdout
    with redirect_stdout(stream):
        report = run_openmm_gpu_suite(mode=args.mode, device=args.device, only=args.only)

    if args.json == "-":
        print(json.dumps(report, indent=2))
    else:
        if args.json is not None:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(_format_human(report))


if __name__ == "__main__":
    main()
