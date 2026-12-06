"""Comprehensive tests for NVIDIA Warp + cuFFT SPME (`src/atoms/spme.py`).

Covers:
- Exact `< 1e-12` `f64` and `< 5e-6` `f32` parity vs OpenMM `NonbondedForce.PME` (`Reference` & `CUDA`)
- Even & odd grids, non-neutral plasma background, exclusions & 1-4 pairs, vacuum dipole
- B-spline orders 4 & 5, automatic `choose_spme_grid` & `spme_choose_parameters`
- Central finite differences & native `wp.Tape` autodiff (`spme_forces_autodiff`)
- Periodic boundary wrapping & discrete grid-shift invariance
- Real-space method consistency (`naive`, `cell_list`, `verlet`) and CPU vs CUDA parity
- Bitwise `0.0` `f64` determinism across repeated evaluations
- CUDA Graph (`wp.ScopedCapture`) execution with `cufftExecR2C`/`cufftExecC2R`
- `SPMEWaterStepper` force parity vs OpenMM PME + NVE energy conservation on SPC/E water
- PTX audit verification for `atoms_spme_f32` and `atoms_spme_f64`
- `oracle_spme` bridge parity (runs automatically when `atoms-oracle` supports `"spme"`)
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import openmm
import pytest
import warp as wp
from openmm import unit

from atoms.lj import lj_energy_forces
from atoms.neighbor_list import build_verlet_neighbor_list_wp
from atoms.oracle import OracleError, oracle_spme
from atoms.spme import (
    SPCE_EPS_O_KJ_MOL,
    SPCE_K_ANGLE,
    SPCE_K_BOND,
    SPCE_M_H,
    SPCE_M_O,
    SPCE_Q_H,
    SPCE_Q_O,
    SPCE_R0_NM,
    SPCE_SIGMA_O_NM,
    SPCE_THETA0_RAD,
    SPMEBuffers,
    SPMEWaterStepper,
    choose_spme_grid,
    spme_choose_parameters,
    spme_energy_forces,
    spme_energy_forces_wp,
    spme_forces_autodiff,
)

wp.init()
HAS_CUDA = bool(wp.is_cuda_available())
CUDA_OR_CPU = "cuda:0" if HAS_CUDA else "cpu"
HAS_OPENMM_CUDA = "CUDA" in [
    openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())
]

_REPO_ROOT = Path(__file__).resolve().parents[1]
_AUDIT_SPEC = importlib.util.spec_from_file_location(
    "audit_ptx_spme_test", _REPO_ROOT / "scripts" / "audit_ptx.py"
)
assert _AUDIT_SPEC is not None and _AUDIT_SPEC.loader is not None
_audit_ptx = importlib.util.module_from_spec(_AUDIT_SPEC)
sys.modules[_AUDIT_SPEC.name] = _audit_ptx
_AUDIT_SPEC.loader.exec_module(_audit_ptx)


def _make_openmm_pme_result(
    positions: np.ndarray,
    charges: np.ndarray,
    box: tuple[float, float, float],
    alpha: float,
    rc: float,
    grid: tuple[int, int, int],
    *,
    exclusions: list[tuple[int, int]] = (),
    pairs14: list[tuple[int, int, float]] = (),
    platform_name: str = "Reference",
    platform_props: dict[str, str] | None = None,
) -> tuple[float, np.ndarray]:
    sys_omm = openmm.System()
    sys_omm.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box[0], 0.0, 0.0),
        openmm.Vec3(0.0, box[1], 0.0),
        openmm.Vec3(0.0, 0.0, box[2]),
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(rc)
    nb.setPMEParameters(alpha, grid[0], grid[1], grid[2])
    nb.setUseDispersionCorrection(False)
    for qi in charges:
        sys_omm.addParticle(1.0)
        nb.addParticle(float(qi), 0.3, 0.0)
    for i, j in exclusions:
        nb.addException(int(i), int(j), 0.0, 1.0, 0.0, True)
    for i, j, scale in pairs14:
        nb.addException(
            int(i), int(j), float(scale * charges[i] * charges[j]), 1.0, 0.0, True
        )
    sys_omm.addForce(nb)
    plat = openmm.Platform.getPlatformByName(platform_name)
    ctx = openmm.Context(sys_omm, openmm.VerletIntegrator(0.001), plat, platform_props or {})
    ctx.setPositions(positions)
    st = ctx.getState(getEnergy=True, getForces=True)
    e = st.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f = st.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)
    return float(e), np.asarray(f, dtype=np.float64)


def _make_spce_box(n_mol: int, seed: int = 12345, temp_k: float = 300.0) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, int]], tuple[float, float, float]
]:
    mol_vol = 18.01532 / (0.997 * 602.214076)
    box_len = max((n_mol * mol_vol) ** (1.0 / 3.0), 2.4)
    box = (box_len, box_len, box_len)
    side = math.ceil(n_mol ** (1.0 / 3.0))
    spacing = box_len / side
    ix = np.arange(side, dtype=np.float64)
    gx, gy, gz = np.meshgrid(ix, ix, ix, indexing="ij")
    centers = (np.stack((gx.ravel(), gy.ravel(), gz.ravel()), axis=1)[:n_mol] + 0.5) * spacing
    local_geom = np.array(
        [
            [0.0, 0.0, 0.0],
            [SPCE_R0_NM, 0.0, 0.0],
            [SPCE_R0_NM * math.cos(SPCE_THETA0_RAD), SPCE_R0_NM * math.sin(SPCE_THETA0_RAD), 0.0],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    pos = np.empty((3 * n_mol, 3), dtype=np.float64)
    for m in range(n_mol):
        q_mat, r_mat = np.linalg.qr(rng.normal(size=(3, 3)))
        signs = np.sign(np.diag(r_mat))
        signs[signs == 0.0] = 1.0
        rot = q_mat * signs
        if np.linalg.det(rot) < 0.0:
            rot[:, 0] *= -1.0
        pos[3 * m : 3 * m + 3] = centers[m] + local_geom @ rot.T
    masses = np.tile(np.array([SPCE_M_O, SPCE_M_H, SPCE_M_H], dtype=np.float64), n_mol)
    charges = np.tile(np.array([SPCE_Q_O, SPCE_Q_H, SPCE_Q_H], dtype=np.float64), n_mol)
    kb = 8.31446261815324e-3
    vel = rng.normal(size=(3 * n_mol, 3)) * np.sqrt(kb * temp_k / masses)[:, None]
    vel -= np.sum(masses[:, None] * vel, axis=0, keepdims=True) / float(np.sum(masses))
    exclusions = [
        p for m in range(n_mol) for p in ((3 * m, 3 * m + 1), (3 * m, 3 * m + 2), (3 * m + 1, 3 * m + 2))
    ]
    return pos, vel, masses, charges, exclusions, box


@pytest.mark.parametrize("grid", [(16, 18, 20), (15, 17, 19), (8, 8, 8)])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"] if HAS_CUDA else ["cpu"])
def test_spme_f64_parity_openmm_reference_even_and_odd_grids(
    grid: tuple[int, int, int], device: str
) -> None:
    box = (2.4, 2.5, 2.7)
    pos = np.array(
        [
            [0.21, 0.33, 0.45],
            [0.95, 1.12, 0.88],
            [1.70, 0.41, 1.95],
            [2.10, 2.05, 1.30],
            [0.50, 1.80, 2.20],
            [1.35, 1.45, 0.25],
        ],
        dtype=np.float64,
    )
    q = np.array([0.8, -0.4, -0.4, 0.6, -0.3, -0.3], dtype=np.float64)
    alpha = 3.2
    rc = 0.9

    e_omm, f_omm = _make_openmm_pme_result(pos, q, box, alpha, rc, grid, platform_name="Reference")
    res = spme_energy_forces(pos, q, box, alpha, rc, grid, order=5, dtype=np.float64, device=device)

    rel_e = abs(res.energy - e_omm) / abs(e_omm)
    max_df = float(np.max(np.abs(res.forces - f_omm)))
    rel_f = max_df / float(np.max(np.abs(f_omm)))
    assert rel_e < 1e-12, f"rel_e={rel_e:.3e}"
    assert rel_f < 1e-12, f"rel_f={rel_f:.3e}, max_df={max_df:.3e}"
    assert abs(sum(res.terms.values()) - res.energy) < 1e-12


def test_spme_f64_parity_openmm_non_neutral_exclusions_and_14() -> None:
    box = (2.6, 2.8, 3.0)
    rng = np.random.default_rng(77)
    pos = rng.uniform(0.1, 2.4, size=(12, 3))
    # Net charge +0.7 -> exercises uniform neutralizing background plasma term.
    q = np.array([0.8, -0.3, 0.5, -0.4, 0.6, -0.5, 0.2, -0.1, 0.3, -0.2, 0.1, -0.3], dtype=np.float64)
    exclusions = [(0, 1), (1, 2), (3, 4)]
    pairs14 = [(0, 3, 1.0 / 1.2), (2, 5, 0.5)]
    alpha = 3.1
    rc = 0.95
    grid = (18, 20, 24)

    e_omm, f_omm = _make_openmm_pme_result(
        pos, q, box, alpha, rc, grid, exclusions=exclusions, pairs14=pairs14, platform_name="Reference"
    )
    res = spme_energy_forces(
        pos,
        q,
        box,
        alpha,
        rc,
        grid,
        order=5,
        exclusions=exclusions,
        pairs14=pairs14,
        dtype=np.float64,
        device=CUDA_OR_CPU,
    )
    assert res.terms["bg"] < 0.0
    assert abs(res.energy - e_omm) / abs(e_omm) < 1e-12
    assert np.max(np.abs(res.forces - f_omm)) / np.max(np.abs(f_omm)) < 1e-12


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device required")
def test_spme_f32_and_f64_parity_openmm_spce_water() -> None:
    pos0, vel0, _, charges, exclusions, box = _make_spce_box(750, seed=2026)
    rc = 0.9
    alpha, grid = spme_choose_parameters(box, rc, tol=5e-4, order=5, smooth=True)
    # Relax cubic lattice briefly into a realistic liquid water configuration (avoids accidental PE ~ 0 cancellation).
    st = SPMEWaterStepper(
        pos0, vel0, box, rc=rc, alpha=alpha, grid=grid, dt=0.0005, dtype=np.float32, device="cuda:0", use_cuda_graph=True
    )
    try:
        st.step(60)
        wp.synchronize_device("cuda:0")
        pos = st.pos_wp.numpy().astype(np.float64)
    finally:
        st.close()

    e_ref, f_ref = _make_openmm_pme_result(
        pos, charges, box, alpha, rc, grid, exclusions=exclusions, platform_name="Reference"
    )
    res64 = spme_energy_forces(
        pos, charges, box, alpha, rc, grid, order=5, exclusions=exclusions, dtype=np.float64, device="cuda:0"
    )
    res32 = spme_energy_forces(
        pos, charges, box, alpha, rc, grid, order=5, exclusions=exclusions, dtype=np.float32, device="cuda:0"
    )

    assert abs(res64.energy - e_ref) / abs(e_ref) < 1e-12
    assert np.max(np.abs(res64.forces - f_ref)) / np.max(np.abs(f_ref)) < 1e-12

    rel_e32 = abs(res32.energy - e_ref) / abs(e_ref)
    rel_f32 = float(np.max(np.abs(res32.forces - f_ref)) / np.max(np.abs(f_ref)))
    assert rel_e32 < 5e-6, f"f32 rel_e={rel_e32:.3e}"
    assert rel_f32 < 5e-6, f"f32 rel_f={rel_f32:.3e}"

    if HAS_OPENMM_CUDA:
        e_cu, f_cu = _make_openmm_pme_result(
            pos,
            charges,
            box,
            alpha,
            rc,
            grid,
            exclusions=exclusions,
            platform_name="CUDA",
            platform_props={"Precision": "single"},
        )
        assert abs(res32.energy - e_cu) / abs(e_cu) < 5e-6
        assert np.max(np.abs(res32.forces - f_cu)) / np.max(np.abs(f_cu)) < 5e-6


def test_choose_spme_grid_matches_openmm_cuda_sizing() -> None:
    box = (6.2148, 4.9327, 2.8233)
    rc = 0.9
    tol = 5e-4
    alpha, grid = spme_choose_parameters(box, rc, tol=tol, order=5, smooth=True)
    assert grid == choose_spme_grid(box, alpha, tol=tol, order=5, smooth=True)
    assert grid == (56, 45, 27)
    for k in grid:
        rem = k
        for p in (2, 3, 5, 7):
            while rem % p == 0:
                rem //= p
        assert rem == 1


@pytest.mark.parametrize("order", [4, 5])
@pytest.mark.parametrize("include_dipole", [False, True])
def test_spme_finite_difference_and_wp_tape_autodiff(order: int, include_dipole: bool) -> None:
    box = (2.3, 2.5, 2.4)
    pos = np.array(
        [
            [0.31, 0.42, 0.53],
            [0.41, 0.46, 0.56],
            [1.12, 1.35, 0.89],
            [1.65, 0.78, 1.92],
            [0.85, 2.02, 1.44],
        ],
        dtype=np.float64,
    )
    q = np.array([0.7, -0.35, -0.35, 0.5, -0.5], dtype=np.float64)
    exclusions = [(0, 1)]
    pairs14 = [(0, 2, 0.8333333333333334)]
    alpha = 3.0
    rc = 0.9
    grid = (16, 16, 16)

    res = spme_energy_forces(
        pos,
        q,
        box,
        alpha,
        rc,
        grid,
        order=order,
        exclusions=exclusions,
        pairs14=pairs14,
        include_dipole=include_dipole,
        dtype=np.float64,
        device=CUDA_OR_CPU,
    )
    res_ad = spme_forces_autodiff(
        pos,
        q,
        box,
        alpha,
        rc,
        grid,
        order=order,
        exclusions=exclusions,
        pairs14=pairs14,
        include_dipole=include_dipole,
        dtype=np.float64,
        device=CUDA_OR_CPU,
    )
    assert abs(res.energy - res_ad.energy) < 1e-12
    assert np.max(np.abs(res.forces - res_ad.forces)) < 1e-11

    # 4th-order central finite differences: -(e(-2h) - 8e(-h) + 8e(h) - e(2h)) / (12h)
    h = 1e-4
    f_fd = np.zeros_like(pos)
    for i in range(pos.shape[0]):
        for d in range(3):
            evals: list[float] = []
            for mult in (-2.0, -1.0, 1.0, 2.0):
                p_pert = pos.copy()
                p_pert[i, d] += mult * h
                evals.append(
                    spme_energy_forces(
                        p_pert,
                        q,
                        box,
                        alpha,
                        rc,
                        grid,
                        order=order,
                        exclusions=exclusions,
                        pairs14=pairs14,
                        include_dipole=include_dipole,
                        dtype=np.float64,
                        device=CUDA_OR_CPU,
                    ).energy
                )
            f_fd[i, d] = -(evals[0] - 8.0 * evals[1] + 8.0 * evals[2] - evals[3]) / (12.0 * h)
    assert np.max(np.abs(res.forces - f_fd)) / np.max(np.abs(f_fd)) < 1e-10


def test_spme_pbc_wrapping_and_grid_shift_invariance() -> None:
    box = (2.4, 2.6, 2.8)
    pos = np.array(
        [[0.2, 0.5, 0.7], [1.1, 1.3, 0.4], [2.0, 0.8, 2.1], [0.7, 2.2, 1.6]],
        dtype=np.float64,
    )
    q = np.array([0.8, -0.8, 0.5, -0.5], dtype=np.float64)
    grid = (16, 16, 16)
    alpha = 3.0
    rc = 0.9

    r0 = spme_energy_forces(pos, q, box, alpha, rc, grid, dtype=np.float64, device=CUDA_OR_CPU)

    # Arbitrary integer box-vector shifts per particle leave SPME energy & forces invariant.
    rng = np.random.default_rng(9)
    shifts = rng.integers(-3, 4, size=pos.shape) * np.array(box)[None, :]
    r_wrap = spme_energy_forces(
        pos + shifts, q, box, alpha, rc, grid, dtype=np.float64, device=CUDA_OR_CPU
    )
    assert abs(r0.energy - r_wrap.energy) < 1e-12
    assert np.max(np.abs(r0.forces - r_wrap.forces)) < 1e-12

    # Discrete grid translation (a*Lx/Kx, b*Ly/Ky, c*Lz/Kz) leaves SPME energy & forces invariant.
    g_shift = np.array([3.0 * box[0] / grid[0], -2.0 * box[1] / grid[1], 5.0 * box[2] / grid[2]])
    r_gshift = spme_energy_forces(
        pos + g_shift[None, :], q, box, alpha, rc, grid, dtype=np.float64, device=CUDA_OR_CPU
    )
    assert abs(r0.energy - r_gshift.energy) < 1e-12
    assert np.max(np.abs(r0.forces - r_gshift.forces)) < 1e-12


def test_spme_real_space_methods_consistency_and_f64_determinism() -> None:
    pos, _, _, charges, exclusions, box = _make_spce_box(128, seed=99)
    # Use rc <= L/3 so cell_list builds a valid >= 3x3x3 cell grid.
    rc = 0.75
    alpha, grid = spme_choose_parameters(box, rc, tol=5e-4, order=5)

    r_naive = spme_energy_forces(
        pos, charges, box, alpha, rc, grid, exclusions=exclusions, method="naive", dtype=np.float64, device=CUDA_OR_CPU
    )
    r_cell = spme_energy_forces(
        pos, charges, box, alpha, rc, grid, exclusions=exclusions, method="cell_list", dtype=np.float64, device=CUDA_OR_CPU
    )
    assert abs(r_naive.energy - r_cell.energy) / abs(r_naive.energy) < 1e-13
    assert np.max(np.abs(r_naive.forces - r_cell.forces)) < 1e-12

    # Verlet neighbor list path
    bufs = SPMEBuffers.from_system(
        charges, box, alpha, rc, grid, exclusions=exclusions, dtype=np.float64, device=CUDA_OR_CPU
    )
    try:
        pos_wp = wp.array(pos, dtype=wp.vec3d, device=CUDA_OR_CPU)
        nl = build_verlet_neighbor_list_wp(pos_wp, box, rc, 0.15, dtype=np.float64, device=CUDA_OR_CPU)
        spme_energy_forces_wp(pos_wp, bufs, method="verlet", neighbor_list=nl, dtype=np.float64, device=CUDA_OR_CPU)
        e_verlet = float(bufs.energy.numpy()[0])
        f_verlet = bufs.forces.numpy().copy()
        assert abs(e_verlet - r_naive.energy) / abs(r_naive.energy) < 1e-13
        assert np.max(np.abs(f_verlet - r_naive.forces)) < 1e-12

        # Bitwise 0.0 determinism across repeated f64 runs on the same buffers.
        spme_energy_forces_wp(pos_wp, bufs, method="verlet", neighbor_list=nl, dtype=np.float64, device=CUDA_OR_CPU)
        e_verlet2 = float(bufs.energy.numpy()[0])
        f_verlet2 = bufs.forces.numpy().copy()
        assert e_verlet2 == e_verlet
        assert np.array_equal(f_verlet2, f_verlet)
    finally:
        bufs.close()


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device required")
def test_spme_cuda_graph_execution() -> None:
    pos, _, _, charges, exclusions, box = _make_spce_box(64, seed=42)
    rc = 0.9
    alpha, grid = spme_choose_parameters(box, rc, tol=5e-4, order=5)

    bufs = SPMEBuffers.from_system(
        charges,
        box,
        alpha,
        rc,
        grid,
        exclusions=exclusions,
        dtype=np.float32,
        device="cuda:0",
        deterministic=False,
    )
    try:
        pos_wp = wp.array(pos.astype(np.float32), dtype=wp.vec3f, device="cuda:0")
        nl = build_verlet_neighbor_list_wp(pos_wp, box, rc, 0.15, dtype=np.float32, device="cuda:0")

        # Eager reference
        spme_energy_forces_wp(
            pos_wp, bufs, method="verlet", neighbor_list=nl, compute_energy=True, dtype=np.float32, device="cuda:0"
        )
        wp.synchronize_device("cuda:0")
        e_eager = float(bufs.energy.numpy()[0])
        f_eager = bufs.forces.numpy().copy()

        # Capture full SPME (including cuFFT R2C + C2R) inside a CUDA Graph
        with wp.ScopedCapture(device="cuda:0") as cap:
            spme_energy_forces_wp(
                pos_wp,
                bufs,
                method="verlet",
                neighbor_list=nl,
                compute_energy=True,
                dtype=np.float32,
                device="cuda:0",
            )
        bufs.forces.zero_()
        bufs.energy.zero_()
        wp.capture_launch(cap.graph)
        wp.synchronize_device("cuda:0")
        e_graph = float(bufs.energy.numpy()[0])
        f_graph = bufs.forces.numpy().copy()

        # f32 atomic spread order can shift total energy by ~1e-9 relative to |E_self|.
        assert abs(e_graph - e_eager) / max(1.0, abs(bufs.e_self)) < 1e-8
        assert np.max(np.abs(f_graph - f_eager)) / max(1.0, float(np.max(np.abs(f_eager)))) < 1e-6
    finally:
        bufs.close()


@pytest.mark.skipif(not HAS_CUDA, reason="CUDA device required")
def test_spme_water_stepper_forces_and_nve_conservation() -> None:
    pos, vel, masses, charges, exclusions, box = _make_spce_box(750, seed=20261124, temp_k=300.0)
    rc = 0.9
    tol = 5e-4
    alpha, grid = spme_choose_parameters(box, rc, tol=tol, order=5)

    # 1. Verify SPMEWaterStepper forces match OpenMM PME + LJ + flexible SPC/E bonded
    sys_omm = openmm.System()
    sys_omm.setDefaultPeriodicBoxVectors(
        openmm.Vec3(box[0], 0.0, 0.0), openmm.Vec3(0.0, box[1], 0.0), openmm.Vec3(0.0, 0.0, box[2])
    )
    bonds = openmm.HarmonicBondForce()
    angles = openmm.HarmonicAngleForce()
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setCutoffDistance(rc)
    nb.setPMEParameters(alpha, grid[0], grid[1], grid[2])
    nb.setUseDispersionCorrection(False)
    for m in range(750):
        o, h1, h2 = 3 * m, 3 * m + 1, 3 * m + 2
        sys_omm.addParticle(SPCE_M_O)
        sys_omm.addParticle(SPCE_M_H)
        sys_omm.addParticle(SPCE_M_H)
        bonds.addBond(o, h1, SPCE_R0_NM, SPCE_K_BOND)
        bonds.addBond(o, h2, SPCE_R0_NM, SPCE_K_BOND)
        angles.addAngle(h1, o, h2, SPCE_THETA0_RAD, SPCE_K_ANGLE)
        nb.addParticle(SPCE_Q_O, SPCE_SIGMA_O_NM, SPCE_EPS_O_KJ_MOL)
        nb.addParticle(SPCE_Q_H, 1.0, 0.0)
        nb.addParticle(SPCE_Q_H, 1.0, 0.0)
        nb.addException(o, h1, 0.0, 1.0, 0.0)
        nb.addException(o, h2, 0.0, 1.0, 0.0)
        nb.addException(h1, h2, 0.0, 1.0, 0.0)
    sys_omm.addForce(bonds)
    sys_omm.addForce(angles)
    sys_omm.addForce(nb)
    ctx_ref = openmm.Context(sys_omm, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference"))
    ctx_ref.setPositions(pos)
    f_ref64 = ctx_ref.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )
    ctx_ref.setPositions(pos.astype(np.float32).astype(np.float64))
    f_ref32pos = ctx_ref.getState(getForces=True).getForces(asNumpy=True).value_in_unit(
        unit.kilojoule_per_mole / unit.nanometer
    )

    stepper64 = SPMEWaterStepper(
        pos, vel, box, rc=rc, alpha=alpha, grid=grid, dt=0.0005, dtype=np.float64, device="cuda:0", use_cuda_graph=False
    )
    try:
        f_step64 = stepper64.forces_wp.numpy()
        rel_f64 = float(np.max(np.abs(f_step64 - f_ref64)) / np.max(np.abs(f_ref64)))
        assert rel_f64 < 1e-12, f"SPMEWaterStepper f64 force parity rel_f64={rel_f64:.3e}"
    finally:
        stepper64.close()

    stepper = SPMEWaterStepper(
        pos, vel, box, rc=rc, alpha=alpha, grid=grid, dt=0.0005, dtype=np.float32, device="cuda:0", use_cuda_graph=True
    )
    try:
        f_step = stepper.forces_wp.numpy().astype(np.float64)
        # Flexible O-H bond stiffness (k=462,750 kJ/(mol*nm^2)) amplifies 1 ULP of f32 r1 by ~5e-3 kJ/(mol*nm).
        rel_f = float(np.max(np.abs(f_step - f_ref32pos)) / np.max(np.abs(f_ref32pos)))
        assert rel_f < 2e-5, f"SPMEWaterStepper f32 force parity rel_f={rel_f:.3e}"
    finally:
        stepper.close()

    # 2. Verify NVE energy conservation in f32 CUDA Graph mode (tol=1e-5 suppresses sharp-cutoff erfc step)
    alpha_nve, grid_nve = spme_choose_parameters(box, rc, tol=1e-5, order=5)
    stepper_nve = SPMEWaterStepper(
        pos,
        vel,
        box,
        rc=rc,
        alpha=alpha_nve,
        grid=grid_nve,
        dt=0.0005,
        dtype=np.float32,
        device="cuda:0",
        use_cuda_graph=True,
    )
    try:

        def _total_e(p: np.ndarray, v: np.ndarray) -> float:
            e_el = spme_energy_forces(
                p, charges, box, alpha_nve, rc, grid_nve, exclusions=exclusions, dtype=np.float64, device="cuda:0"
            ).energy
            e_lj = lj_energy_forces(
                p[0::3], box=box, epsilon=SPCE_EPS_O_KJ_MOL, sigma=SPCE_SIGMA_O_NM, rc=rc, shifted=True, dtype=np.float64, device="cuda:0"
            ).energy
            d1 = p[1::3] - p[0::3]
            d2 = p[2::3] - p[0::3]
            r1 = np.linalg.norm(d1, axis=1)
            r2 = np.linalg.norm(d2, axis=1)
            eb = 0.5 * SPCE_K_BOND * float(np.sum((r1 - SPCE_R0_NM) ** 2 + (r2 - SPCE_R0_NM) ** 2))
            ct = np.clip(np.sum(d1 * d2, axis=1) / (r1 * r2), -1.0, 1.0)
            ea = 0.5 * SPCE_K_ANGLE * float(np.sum((np.arccos(ct) - SPCE_THETA0_RAD) ** 2))
            ke = 0.5 * float(np.sum(masses[:, None] * (v * v), dtype=np.float64))
            return e_el + e_lj + eb + ea + ke

        kb = 8.31446261815324e-3
        dof = 3 * pos.shape[0] - 3
        for s in range(1, 101):
            stepper_nve.step(1)
            if s <= 60 and s % 15 == 0:
                vn = stepper_nve.vel_wp.numpy().astype(np.float64)
                vn -= np.sum(masses[:, None] * vn, axis=0, keepdims=True) / float(np.sum(masses))
                ke_now = 0.5 * float(np.sum(masses[:, None] * vn * vn))
                t_now = (2.0 * ke_now) / (dof * kb)
                vn *= math.sqrt(300.0 / t_now)
                wp.copy(stepper_nve.vel_wp, wp.array(vn.astype(np.float32), dtype=wp.vec3f, device="cuda:0"))
        wp.synchronize_device("cuda:0")
        e0 = _total_e(stepper_nve.pos_wp.numpy().astype(np.float64), stepper_nve.vel_wp.numpy().astype(np.float64))
        stepper_nve.step(300)
        wp.synchronize_device("cuda:0")
        e1 = _total_e(stepper_nve.pos_wp.numpy().astype(np.float64), stepper_nve.vel_wp.numpy().astype(np.float64))
        rel_drift = abs(e1 - e0) / max(1.0, abs(e0))
        assert rel_drift < 1e-4, f"NVE rel_drift={rel_drift:.3e} (e0={e0:.2f}, e1={e1:.2f})"
    finally:
        stepper_nve.close()


def test_ptx_audit_spme_modules_pass() -> None:
    summary = _audit_ptx.run_ptx_audit(modules=("atoms_spme_f32", "atoms_spme_f64"))
    assert summary.all_passed is True, [m.violations for m in summary.modules if not m.passed]
    for mod in summary.modules:
        assert mod.fast_math is False
        assert mod.fuse_fp is True
        assert mod.approx_count == 0
        assert mod.ftz_count == 0
        assert mod.div_full_count == 0
        assert mod.rsqrt_count == 0
        assert mod.rcp_forward_count == 0
        assert mod.rcp_backward_count == 0


def test_oracle_spme_bridge_when_supported() -> None:
    box = (2.4, 2.5, 2.7)
    pos = np.array([[0.2, 0.3, 0.4], [1.1, 1.2, 0.9], [1.8, 0.6, 2.0]], dtype=np.float64)
    q = np.array([0.8, -0.4, -0.4], dtype=np.float64)
    try:
        out = oracle_spme(pos, q, box, 3.0, 0.9, (8, 8, 8), order=5)
    except (FileNotFoundError, OracleError) as exc:
        if "unknown" in str(exc).lower() or "missing" in str(exc).lower() or "unsupported" in str(exc).lower():
            pytest.skip(f"atoms-oracle does not yet include 'spme' command: {exc}")
        raise
    gpu = spme_energy_forces(pos, q, box, 3.0, 0.9, (8, 8, 8), order=5, dtype=np.float64, device=CUDA_OR_CPU)
    assert abs(out["energy"] - gpu.energy) / max(1.0, abs(gpu.energy)) < 1e-12
    assert np.max(np.abs(np.asarray(out["forces"]) - gpu.forces)) < 1e-11
