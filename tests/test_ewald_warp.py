"""GPU/CPU differential, autodiff, OpenMM 8.6.1 parity, symmetry, CUDA-graph, and validation tests for Warp Ewald."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import pytest
import warp as wp
from openmm import app, unit

from atoms.ewald import (
    EWALD_TERM_NAMES,
    EwaldBuffers,
    EwaldParams,
    EwaldResult,
    ewald_choose_parameters,
    ewald_energy_forces,
    ewald_energy_forces_wp,
    ewald_energy_wp,
    ewald_forces_autodiff,
)
from atoms.forcefield import COULOMB_CONST, DEFAULT_COULOMB14_SCALE
from atoms.oracle import ewald_eval
from atoms.pbc import build_cell_list_wp


def _sample_system(*, neutral: bool = True) -> tuple[np.ndarray, np.ndarray, list[float], list[tuple[int, int]], list[tuple[int, int]]]:
    pos = np.array(
        [
            [0.25, 0.30, 0.35],
            [0.42, 0.35, 0.38],
            [0.65, 0.55, 0.42],
            [1.90, 2.15, 0.25],
            [2.12, 2.28, 0.31],
            [1.15, 1.45, 2.05],
        ],
        dtype=np.float64,
    )
    if neutral:
        charges = np.array([0.62, -0.84, 0.22, 0.45, -0.75, 0.30], dtype=np.float64)
    else:
        charges = np.array([0.75, -0.60, 0.40, 0.35, -0.55, 0.15], dtype=np.float64)
    box = [2.6, 2.9, 3.2]
    exclusions = [(0, 1), (1, 2), (3, 4)]
    pairs14 = [(0, 2), (1, 3), (3, 4)]  # (3, 4) intentionally overlaps exclusions
    return pos, charges, box, exclusions, pairs14


def _eval_openmm_ewald(
    positions: np.ndarray | list[list[float]],
    charges: np.ndarray | list[float],
    box: list[float] | tuple[float, float, float],
    rc: float,
    tol: float,
    *,
    exclusions: list[tuple[int, int]] = (),
    pairs14: list[tuple[int, int]] = (),
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    exc_pbc: bool = False,
) -> tuple[float, np.ndarray]:
    sys = openmm.System()
    sys.setDefaultPeriodicBoxVectors(
        [box[0], 0.0, 0.0],
        [0.0, box[1], 0.0],
        [0.0, 0.0, box[2]],
    )
    for _ in range(len(charges)):
        sys.addParticle(1.0)
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.Ewald)
    nb.setCutoffDistance(rc)
    nb.setEwaldErrorTolerance(tol)
    nb.setUseDispersionCorrection(False)
    nb.setExceptionsUsePeriodicBoundaryConditions(exc_pbc)
    for q in charges:
        nb.addParticle(float(q), 0.3, 0.0)
    excl_set = {tuple(sorted(p)) for p in exclusions if p[0] != p[1]}
    for i, j in sorted(excl_set):
        nb.addException(i, j, 0.0, 0.3, 0.0)
    p14_set = {tuple(sorted(p)) for p in pairs14 if p[0] != p[1] and tuple(sorted(p)) not in excl_set}
    for i, j in sorted(p14_set):
        nb.addException(i, j, float(coulomb14_scale * charges[i] * charges[j]), 0.3, 0.0)
    sys.addForce(nb)
    ctx = openmm.Context(
        sys,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(np.asarray(positions, dtype=np.float64))
    state = ctx.getState(getEnergy=True, getForces=True)
    e_omm = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    f_omm = np.array(
        state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer),
        dtype=np.float64,
    )
    return e_omm, f_omm


# ---------------------------------------------------------------------------
# Group 1: Differential Parity vs `atoms-oracle` `ewald_eval`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    ("k_mode", "exc_pbc", "neutral", "include_dipole", "include_background"),
    [
        ("box", False, True, False, True),
        ("box", True, False, False, True),
        ("box", False, False, True, False),
        ("sphere", False, True, True, True),
        ("sphere", True, False, False, True),
    ],
)
def test_ewald_matches_oracle(
    device: str,
    dtype: type[Any],
    k_mode: str,
    exc_pbc: bool,
    neutral: bool,
    include_dipole: bool,
    include_background: bool,
) -> None:
    pos, q, box, exclusions, pairs14 = _sample_system(neutral=neutral)
    rc = 1.0
    alpha = 2.2
    kmax = (4, 4, 4)
    n_sq_max = 14 if k_mode == "sphere" else None

    pos_in = pos.astype(dtype)
    pos_ora = pos_in.astype(np.float64)
    res = ewald_energy_forces(
        pos_in,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=2.5,
        dtype=dtype,
        device=device,
    )
    ora = ewald_eval(
        pos_ora.tolist(),
        q.tolist(),
        box,
        alpha,
        rc,
        kmax,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        exclusions=exclusions,
        pairs14=pairs14,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=2.5,
    )
    f_ora = np.asarray(ora["forces"], dtype=np.float64)
    assert isinstance(res, EwaldResult)
    assert tuple(res.terms.keys()) == EWALD_TERM_NAMES
    assert res.forces.dtype == np.dtype(dtype)

    if dtype is np.float64:
        assert res.energy == pytest.approx(ora["energy"], abs=1e-10, rel=1e-10)
        for name in EWALD_TERM_NAMES:
            assert res.terms[name] == pytest.approx(ora["terms"][name], abs=1e-10, rel=1e-10)
        assert np.allclose(res.forces, f_ora, atol=1e-10, rtol=1e-10)
    else:
        assert res.energy == pytest.approx(ora["energy"], abs=1e-5, rel=1e-5)
        f_scale = max(1.0, float(np.max(np.abs(f_ora))))
        assert float(np.max(np.abs(res.forces.astype(np.float64) - f_ora))) / f_scale < 1e-5


def test_ewald_pair_canonicalization_and_override_match_oracle() -> None:
    pos, q, box, _, _ = _sample_system(neutral=False)
    alpha, rc, kmax = 2.0, 1.1, (3, 3, 3)
    # Reversed duplicates, self-pair, and exclusion overriding 1-4 pair.
    exclusions = [(1, 0), (0, 1), (2, 2)]
    pairs14 = [(0, 1), (3, 2), (2, 3), (4, 4)]

    res = ewald_energy_forces(
        pos,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        dtype=np.float64,
        device="cuda:0",
    )
    ora = ewald_eval(
        pos.tolist(),
        q.tolist(),
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
    )
    assert res.energy == pytest.approx(ora["energy"], abs=1e-12, rel=1e-12)
    assert res.terms["excl"] == pytest.approx(ora["terms"]["excl"], abs=1e-12, rel=1e-12)
    assert np.allclose(res.forces, ora["forces"], atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# Group 2: `wp.Tape` Autodiff (`ewald_forces_autodiff` & `ewald_energy_wp`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["naive", "cell_list"])
@pytest.mark.parametrize(
    ("k_mode", "exc_pbc", "include_dipole"),
    [
        ("box", False, False),
        ("box", True, True),
        ("sphere", False, True),
    ],
)
def test_ewald_autodiff_matches_analytical_and_oracle(
    device: str,
    dtype: type[Any],
    method: str,
    k_mode: str,
    exc_pbc: bool,
    include_dipole: bool,
) -> None:
    pos, q, box, exclusions, pairs14 = _sample_system(neutral=True)
    rc = 0.85  # <= min(box)/3 = 0.8667 so cell_list is valid
    alpha = 2.5
    kmax = (4, 4, 4)
    n_sq_max = 12 if k_mode == "sphere" else None

    pos_in = pos.astype(dtype)
    pos_ora = pos_in.astype(np.float64)
    ana = ewald_energy_forces(
        pos_in,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        exc_pbc=exc_pbc,
        include_dipole=include_dipole,
        method=method,
        dtype=dtype,
        device=device,
    )
    e_ad, f_ad = ewald_forces_autodiff(
        pos_in,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        exc_pbc=exc_pbc,
        include_dipole=include_dipole,
        method=method,
        dtype=dtype,
        device=device,
    )
    ora = ewald_eval(
        pos_ora.tolist(),
        q.tolist(),
        box,
        alpha,
        rc,
        kmax,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        exclusions=exclusions,
        pairs14=pairs14,
        exc_pbc=exc_pbc,
        include_dipole=include_dipole,
    )
    assert isinstance(e_ad, float)
    assert f_ad.dtype == np.dtype(dtype)
    assert f_ad.shape == pos.shape

    if dtype is np.float64:
        assert e_ad == pytest.approx(ana.energy, abs=1e-10, rel=1e-10)
        assert e_ad == pytest.approx(ora["energy"], abs=1e-10, rel=1e-10)
        assert np.allclose(f_ad, ana.forces, atol=1e-10, rtol=1e-10)
        assert np.allclose(f_ad, ora["forces"], atol=1e-10, rtol=1e-10)
    else:
        assert e_ad == pytest.approx(ora["energy"], abs=1e-5, rel=1e-5)
        f_ora = np.asarray(ora["forces"], dtype=np.float64)
        f_scale = max(1.0, float(np.max(np.abs(f_ora))))
        assert float(np.max(np.abs(f_ad.astype(np.float64) - f_ora))) / f_scale < 1e-5
        assert float(np.max(np.abs(f_ad.astype(np.float64) - ana.forces.astype(np.float64)))) / f_scale < 1e-5


def test_ewald_energy_wp_tape_zero_grad_prevents_accumulation() -> None:
    wp.init()
    pos, q, box, exclusions, pairs14 = _sample_system(neutral=True)
    bufs = EwaldBuffers.from_system(
        q,
        box,
        2.3,
        0.85,
        (4, 4, 4),
        exclusions=exclusions,
        pairs14=pairs14,
        dtype=np.float64,
        device="cuda:0",
        requires_grad=True,
    )
    pos_wp = wp.array(pos, dtype=wp.vec3d, device="cuda:0", requires_grad=True)
    ones = wp.ones(1, dtype=wp.float64, device="cuda:0")

    grads: list[np.ndarray] = []
    for _ in range(3):
        if pos_wp.grad is not None:
            pos_wp.grad.zero_()
        bufs.zero_grad()
        with wp.Tape() as tape:
            e_wp = ewald_energy_wp(pos_wp, bufs, method="cell_list")
        tape.backward(grads={e_wp: ones})
        assert pos_wp.grad is not None
        grads.append(-pos_wp.grad.numpy().copy())

    assert np.allclose(grads[0], grads[1], atol=1e-12, rtol=1e-12)
    assert np.allclose(grads[0], grads[2], atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ewald_autodiff_smooth_r_zero_exclusion(dtype: type[Any]) -> None:
    q = np.array([0.8, -0.5], dtype=np.float64)
    box = [4.0, 4.0, 4.0]
    alpha = 2.0
    rc = 1.0
    kmax = (0, 0, 0)
    r_vals = (0.0, 1e-12, 1e-4) if dtype is np.float64 else (0.0, 1e-4)

    for r in r_vals:
        pos = np.array([[1.0, 1.0, 1.0], [1.0 + r, 1.0, 1.0]], dtype=dtype)
        ana = ewald_energy_forces(
            pos,
            q,
            box,
            alpha,
            rc,
            kmax,
            exclusions=[(0, 1)],
            include_background=False,
            dtype=dtype,
            device="cuda:0",
        )
        e_ad, f_ad = ewald_forces_autodiff(
            pos,
            q,
            box,
            alpha,
            rc,
            kmax,
            exclusions=[(0, 1)],
            include_background=False,
            dtype=dtype,
            device="cuda:0",
        )
        assert math.isfinite(e_ad)
        assert np.all(np.isfinite(f_ad))
        tol = 1e-12 if dtype is np.float64 else 1e-5
        assert e_ad == pytest.approx(ana.energy, abs=tol, rel=tol)
        assert np.allclose(f_ad, ana.forces, atol=tol, rtol=tol)
        if r == 0.0:
            expected_e_self = -COULOMB_CONST * (alpha / math.sqrt(math.pi)) * float(np.sum(q * q))
            expected_e_excl = -COULOMB_CONST * q[0] * q[1] * (2.0 * alpha / math.sqrt(math.pi))
            assert e_ad == pytest.approx(expected_e_self + expected_e_excl, abs=tol, rel=tol)
            assert np.allclose(f_ad, 0.0, atol=tol)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ewald_pairs14_tiny_r_autodiff_no_nan_or_underflow(
    device: str,
    dtype: type[Any],
) -> None:
    q = np.array([0.8, -0.5], dtype=np.float64)
    box = [4.0, 4.0, 4.0]
    alpha = 2.0
    rc = 1.0
    kmax = (2, 2, 2)
    qp_expected = DEFAULT_COULOMB14_SCALE * q[0] * q[1]

    if dtype is np.float64:
        r_cases = (1e-160, 1e-150, 1e-110, 1e-4)
        tol = 1e-12
    else:
        r_cases = (1e-25, 1e-20, 1e-15, 1e-4)
        tol = 1e-5

    directions = (
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0]),
        np.array([1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]),
    )

    for dir_vec in directions:
        for r in r_cases:
            pos = np.array([[0.0, 0.0, 0.0], r * dir_vec], dtype=dtype)
            ana = ewald_energy_forces(
                pos,
                q,
                box,
                alpha,
                rc,
                kmax,
                pairs14=[(0, 1)],
                dtype=dtype,
                device=device,
            )
            e_ad, f_ad = ewald_forces_autodiff(
                pos,
                q,
                box,
                alpha,
                rc,
                kmax,
                pairs14=[(0, 1)],
                dtype=dtype,
                device=device,
            )
            assert math.isfinite(ana.energy)
            assert math.isfinite(e_ad)
            assert not np.any(np.isnan(ana.forces))
            assert not np.any(np.isnan(f_ad))
            assert e_ad == pytest.approx(ana.energy, abs=tol, rel=tol)

            # Verify tiny-r 1-4 singular energy qp / r is not silently dropped via r2 underflow.
            expected_sing_e = COULOMB_CONST * qp_expected / r
            assert abs(ana.energy - expected_sing_e) / abs(expected_sing_e) < 1e-4

            if np.all(np.isfinite(ana.forces)):
                assert np.all(np.isfinite(f_ad))
                scale = max(1.0, float(np.max(np.abs(ana.forces))))
                rel_diff = float(np.max(np.abs(f_ad.astype(np.float64) - ana.forces.astype(np.float64)))) / scale
                assert rel_diff < tol
            else:
                assert np.array_equal(np.isinf(ana.forces), np.isinf(f_ad))


# ---------------------------------------------------------------------------
# Group 3: OpenMM 8.6.1 `NonbondedForce.Ewald` (`Reference`) Parity
# ---------------------------------------------------------------------------


def test_ewald_choose_parameters_matches_openmm_formula() -> None:
    alpha_12, kmax_12 = ewald_choose_parameters([3.0, 3.0, 3.0], 1.2, tol=5e-4)
    assert alpha_12 == pytest.approx(math.sqrt(-math.log(1e-3)) / 1.2, abs=1e-14)
    assert kmax_12 == (6, 6, 6)

    _, kmax_09 = ewald_choose_parameters([3.0, 3.0, 3.0], 0.9, tol=5e-4)
    assert kmax_09 == (8, 8, 8)

    _, kmax_ortho = ewald_choose_parameters([2.0, 3.0, 5.0], 0.9, tol=1e-4)
    assert kmax_ortho == (6, 10, 16)

    # peak_err < tol triggers kgrid = 1 -> kmax = (0, 0, 0)
    _, kmax_zero = ewald_choose_parameters([50.0, 50.0, 50.0], 1.0, tol=0.45)
    assert kmax_zero == (0, 0, 0)

    p = EwaldParams.from_tolerance([3.0, 3.0, 3.0], 1.2, tol=5e-4)
    assert p.alpha == pytest.approx(alpha_12, abs=1e-14)
    assert p.kmax == (6, 6, 6)


@pytest.mark.parametrize("rc", [1.2, 0.9])
def test_openmm_spce_pdb_parity(rc: float) -> None:
    spce_pdb = Path(app.__file__).resolve().parent / "data" / "spce.pdb"
    assert spce_pdb.exists()
    pdb = app.PDBFile(str(spce_pdb))
    ff = app.ForceField("amber14/spce.xml")
    tol = 5e-4
    omm_sys = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.Ewald,
        nonbondedCutoff=rc * unit.nanometer,
        ewaldErrorTolerance=tol,
    )
    nb = next(f for f in omm_sys.getForces() if isinstance(f, openmm.NonbondedForce))
    nb.setUseDispersionCorrection(False)
    n_atoms = nb.getNumParticles()
    charges = np.array(
        [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n_atoms)],
        dtype=np.float64,
    )
    for i in range(n_atoms):
        nb.setParticleParameters(i, float(charges[i]), 0.3, 0.0)
    exclusions: list[tuple[int, int]] = []
    for idx in range(nb.getNumExceptions()):
        p1, p2, _, _, _ = nb.getExceptionParameters(idx)
        exclusions.append((p1, p2))
        nb.setExceptionParameters(idx, p1, p2, 0.0, 0.3, 0.0)

    pos_nm = np.asarray(pdb.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    box = [3.0, 3.0, 3.0]
    ctx = openmm.Context(
        omm_sys,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(pos_nm)
    state = ctx.getState(getEnergy=True, getForces=True)
    e_omm = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    f_omm = np.array(
        state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer),
        dtype=np.float64,
    )

    alpha, kmax = ewald_choose_parameters(box, rc, tol=tol)
    methods = ("auto",) if rc > 1.0 else ("naive", "cell_list")
    for method in methods:
        res64 = ewald_energy_forces(
            pos_nm,
            charges,
            box,
            alpha,
            rc,
            kmax,
            exclusions=exclusions,
            method=method,
            dtype=np.float64,
            device="cuda:0",
        )
        assert abs(res64.energy - e_omm) / abs(e_omm) < 1e-10
        assert np.max(np.abs(res64.forces - f_omm)) / np.max(np.abs(f_omm)) < 1e-10

        res32 = ewald_energy_forces(
            pos_nm.astype(np.float32),
            charges,
            box,
            alpha,
            rc,
            kmax,
            exclusions=exclusions,
            method=method,
            dtype=np.float32,
            device="cuda:0",
        )
        assert abs(res32.energy - e_omm) / abs(e_omm) < 1e-5
        assert np.max(np.abs(res32.forces.astype(np.float64) - f_omm)) / np.max(np.abs(f_omm)) < 1e-5


@pytest.mark.parametrize("exc_pbc", [False, True])
def test_openmm_non_neutral_orthorhombic_with_exceptions(exc_pbc: bool) -> None:
    pos, q, _, exclusions, pairs14 = _sample_system(neutral=False)
    box = [2.5, 3.0, 3.5]
    rc = 1.0
    tol = 5e-4
    # Wrap atom 4 across box boundary to exercise exc_pbc=False vs True.
    pos_shifted = pos.copy()
    pos_shifted[4, 0] -= box[0]

    e_omm, f_omm = _eval_openmm_ewald(
        pos_shifted,
        q,
        box,
        rc,
        tol,
        exclusions=exclusions,
        pairs14=pairs14,
        exc_pbc=exc_pbc,
    )
    alpha, kmax = ewald_choose_parameters(box, rc, tol=tol)

    res64 = ewald_energy_forces(
        pos_shifted,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        exc_pbc=exc_pbc,
        dtype=np.float64,
        device="cuda:0",
    )
    assert res64.energy == pytest.approx(e_omm, abs=1e-10, rel=1e-10)
    assert np.allclose(res64.forces, f_omm, atol=1e-10, rtol=1e-10)

    pos32 = pos_shifted.astype(np.float32)
    e_omm32, f_omm32 = _eval_openmm_ewald(
        pos32.astype(np.float64),
        q,
        box,
        rc,
        tol,
        exclusions=exclusions,
        pairs14=pairs14,
        exc_pbc=exc_pbc,
    )
    res32 = ewald_energy_forces(
        pos32,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        exc_pbc=exc_pbc,
        dtype=np.float32,
        device="cuda:0",
    )
    assert abs(res32.energy - e_omm32) / max(1.0, abs(e_omm32)) < 1e-5
    assert np.max(np.abs(res32.forces.astype(np.float64) - f_omm32)) / max(
        1.0, float(np.max(np.abs(f_omm32)))
    ) < 1e-5


# ---------------------------------------------------------------------------
# Group 4: Naive vs Cell-List & `method="auto"` Resolution
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_naive_vs_cell_list_and_auto_resolution(dtype: type[Any]) -> None:
    rng = np.random.default_rng(123)
    # Exact rc == min(L) / 3 on non-cubic box with N > 512 so auto -> cell_list.
    n_atoms = 600
    box = [3.0, 3.6, 4.5]
    rc = 1.0
    pos = rng.uniform(0.0, box, size=(n_atoms, 3))
    # Inject negative-epsilon boundary wrapping edge coordinates.
    pos[0] = [-1e-17, 0.0, box[2] - 1e-17] if dtype is np.float64 else [0.0, 0.0, box[2] - 1e-7]
    pos[1] = [0.2, 0.2, 0.2]
    q = rng.uniform(-0.8, 0.8, size=n_atoms)
    q -= np.mean(q)
    alpha = 2.6
    kmax = (4, 4, 4)
    exclusions = [(3 * k, 3 * k + 1) for k in range(80)]

    pos_in = pos.astype(dtype)
    r_naive = ewald_energy_forces(
        pos_in, q, box, alpha, rc, kmax, exclusions=exclusions, method="naive", dtype=dtype, device="cuda:0"
    )
    r_cell = ewald_energy_forces(
        pos_in, q, box, alpha, rc, kmax, exclusions=exclusions, method="cell_list", dtype=dtype, device="cuda:0"
    )
    r_auto = ewald_energy_forces(
        pos_in, q, box, alpha, rc, kmax, exclusions=exclusions, method="auto", dtype=dtype, device="cuda:0"
    )

    if dtype is np.float64:
        assert r_cell.energy == pytest.approx(r_naive.energy, abs=1e-12, rel=1e-12)
        assert np.allclose(r_cell.forces, r_naive.forces, atol=1e-12, rtol=1e-12)
        assert r_auto.energy == r_cell.energy
        assert np.array_equal(r_auto.forces, r_cell.forces)
    else:
        assert abs(r_cell.energy - r_naive.energy) / max(1.0, abs(r_naive.energy)) < 1e-5
        assert np.max(np.abs(r_cell.forces - r_naive.forces)) / max(
            1.0, float(np.max(np.abs(r_naive.forces)))
        ) < 1e-5
        assert r_auto.energy == r_cell.energy
        assert np.array_equal(r_auto.forces, r_cell.forces)

    # Auto falls back to naive when min(L)/3 < rc <= min(L)/2.
    rc_large = 1.4
    r_auto_large = ewald_energy_forces(
        pos_in[:64], q[:64], box, alpha, rc_large, kmax, method="auto", dtype=dtype, device="cuda:0"
    )
    r_naive_large = ewald_energy_forces(
        pos_in[:64], q[:64], box, alpha, rc_large, kmax, method="naive", dtype=dtype, device="cuda:0"
    )
    assert r_auto_large.energy == r_naive_large.energy
    assert np.array_equal(r_auto_large.forces, r_naive_large.forces)


def test_real_space_strict_cutoff_transition() -> None:
    box = [4.0, 4.0, 4.0]
    rc = 1.0
    alpha = 2.0
    q = [0.6, -0.4]

    inside = ewald_energy_forces(
        [[0.0, 0.0, 0.0], [rc - 1e-12, 0.0, 0.0]], q, box, alpha, rc, (0, 0, 0), device="cuda:0"
    )
    at_rc = ewald_energy_forces(
        [[0.0, 0.0, 0.0], [rc, 0.0, 0.0]], q, box, alpha, rc, (0, 0, 0), device="cuda:0"
    )
    outside = ewald_energy_forces(
        [[0.0, 0.0, 0.0], [rc + 1e-12, 0.0, 0.0]], q, box, alpha, rc, (0, 0, 0), device="cuda:0"
    )
    assert abs(inside.terms["real"]) > 0.0
    assert at_rc.terms["real"] == 0.0
    assert outside.terms["real"] == 0.0
    assert np.allclose(at_rc.forces, 0.0)
    assert np.allclose(outside.forces, 0.0)


# ---------------------------------------------------------------------------
# Group 5: Symmetries, Invariants, Determinism & CUDA Graphs
# ---------------------------------------------------------------------------


def test_ewald_newton3_translation_and_charge_scaling() -> None:
    pos_n, q_n, box, excl, p14 = _sample_system(neutral=True)
    pos_nn, q_nn, _, _, _ = _sample_system(neutral=False)
    alpha, rc, kmax = 2.1, 1.0, (4, 4, 4)

    # Newton's 3rd law (tin-foil box & sphere, neutral & non-neutral; dipole neutral).
    for pos, q, k_mode, inc_dip in (
        (pos_n, q_n, "box", False),
        (pos_nn, q_nn, "box", False),
        (pos_n, q_n, "sphere", False),
        (pos_nn, q_nn, "sphere", False),
        (pos_n, q_n, "box", True),
    ):
        res = ewald_energy_forces(
            pos,
            q,
            box,
            alpha,
            rc,
            kmax,
            k_mode=k_mode,
            exclusions=excl,
            pairs14=p14,
            include_dipole=inc_dip,
            dtype=np.float64,
            device="cuda:0",
        )
        assert np.linalg.norm(np.sum(res.forces, axis=0)) < 1e-11

    # Non-neutral dipole net force equals -(4*pi*ke/((2*eps+1)*V)) * (sum q) * M.
    eps_s = 2.5
    res_nn_dip = ewald_energy_forces(
        pos_nn,
        q_nn,
        box,
        alpha,
        rc,
        kmax,
        exclusions=excl,
        pairs14=p14,
        include_dipole=True,
        epsilon_surf=eps_s,
        dtype=np.float64,
        device="cuda:0",
    )
    vol = box[0] * box[1] * box[2]
    dip = np.sum(q_nn[:, None] * pos_nn, axis=0)
    pref = COULOMB_CONST * (2.0 * math.pi / ((2.0 * eps_s + 1.0) * vol))
    assert res_nn_dip.terms["dipole"] == pytest.approx(pref * float(np.dot(dip, dip)), abs=1e-11)
    expected_net_f = (-2.0 * pref * float(np.sum(q_nn))) * dip
    assert np.allclose(np.sum(res_nn_dip.forces, axis=0), expected_net_f, atol=1e-11, rtol=1e-11)

    # Translation invariance (neutral with dipole, non-neutral tin-foil).
    shift = np.array([3.7, -5.2, 9.1], dtype=np.float64)
    base = ewald_energy_forces(
        pos_nn, q_nn, box, alpha, rc, kmax, exclusions=excl, pairs14=p14, device="cuda:0"
    )
    moved = ewald_energy_forces(
        pos_nn + shift, q_nn, box, alpha, rc, kmax, exclusions=excl, pairs14=p14, device="cuda:0"
    )
    assert moved.energy == pytest.approx(base.energy, abs=1e-11, rel=1e-11)
    for name in EWALD_TERM_NAMES:
        assert moved.terms[name] == pytest.approx(base.terms[name], abs=1e-11, rel=1e-11)
    assert np.allclose(moved.forces, base.forces, atol=1e-11, rtol=1e-11)

    # Charge scaling q -> c * q scales energy, all terms, and forces by c^2.
    c = -2.5
    scaled = ewald_energy_forces(
        pos_nn, c * q_nn, box, alpha, rc, kmax, exclusions=excl, pairs14=p14, device="cuda:0"
    )
    assert scaled.energy == pytest.approx((c * c) * base.energy, abs=1e-11, rel=1e-11)
    for name in EWALD_TERM_NAMES:
        assert scaled.terms[name] == pytest.approx((c * c) * base.terms[name], abs=1e-11, rel=1e-11)
    assert np.allclose(scaled.forces, (c * c) * base.forces, atol=1e-11, rtol=1e-11)


def test_ewald_sphere_vs_box_and_explicit_full_grid() -> None:
    pos, q, box, _, _ = _sample_system(neutral=True)
    alpha, rc = 2.0, 1.0
    res_sph_nsq = ewald_energy_forces(
        pos, q, box, alpha, rc, k_mode="sphere", n_sq_max=26, device="cuda:0"
    )
    res_sph_kmax = ewald_energy_forces(
        pos, q, box, alpha, rc, kmax=(5, 5, 5), k_mode="sphere", device="cuda:0"
    )
    res_box = ewald_energy_forces(
        pos, q, box, alpha, rc, kmax=(5, 5, 5), k_mode="box", device="cuda:0"
    )
    assert res_sph_nsq.energy == pytest.approx(res_sph_kmax.energy, abs=1e-14, rel=1e-14)
    assert np.allclose(res_sph_nsq.forces, res_sph_kmax.forces, atol=1e-14, rtol=1e-14)
    assert abs(res_sph_nsq.terms["recip"] - res_box.terms["recip"]) > 1e-4

    # Explicit full-grid (+/-) reciprocal reference for sphere |n|^2 <= 26.
    vol = box[0] * box[1] * box[2]
    inv_4a2 = 1.0 / (4.0 * alpha * alpha)
    e_ref = 0.0
    for nx in range(-5, 6):
        for ny in range(-5, 6):
            for nz in range(-5, 6):
                nsq = nx * nx + ny * ny + nz * nz
                if 0 < nsq <= 26:
                    k = np.array(
                        [2.0 * math.pi * nx / box[0], 2.0 * math.pi * ny / box[1], 2.0 * math.pi * nz / box[2]]
                    )
                    k2 = float(np.dot(k, k))
                    phases = pos @ k
                    ck = float(np.sum(q * np.cos(phases)))
                    sk = float(np.sum(q * np.sin(phases)))
                    e_ref += COULOMB_CONST * (2.0 * math.pi / vol) * math.exp(-k2 * inv_4a2) / k2 * (ck * ck + sk * sk)
    assert res_sph_nsq.terms["recip"] == pytest.approx(e_ref, abs=1e-12, rel=1e-12)


@pytest.mark.parametrize("method", ["naive", "cell_list"])
def test_ewald_f64_deterministic_repeatability_cuda(method: str) -> None:
    rng = np.random.default_rng(99)
    n_atoms = 300
    box = [3.2, 3.2, 3.2]
    rc = 1.0
    pos = rng.uniform(0.0, 3.2, size=(n_atoms, 3))
    q = rng.uniform(-0.8, 0.8, size=n_atoms)
    q -= np.mean(q)
    alpha = 2.6
    kmax = (4, 4, 4)
    excl = [(3 * k, 3 * k + 1) for k in range(100)]

    ref = ewald_energy_forces(
        pos, q, box, alpha, rc, kmax, exclusions=excl, method=method, dtype=np.float64, device="cuda:0"
    )
    for _ in range(20):
        rep = ewald_energy_forces(
            pos, q, box, alpha, rc, kmax, exclusions=excl, method=method, dtype=np.float64, device="cuda:0"
        )
        assert rep.energy == ref.energy
        assert rep.terms == ref.terms
        assert np.array_equal(rep.forces, ref.forces)


@pytest.mark.parametrize("method", ["naive", "cell_list"])
def test_ewald_f32_deterministic_exceptions_repeatability_cuda(method: str) -> None:
    rng = np.random.default_rng(107)
    n_mol = 100
    n_atoms = 3 * n_mol
    box = [3.2, 3.2, 3.2]
    rc = 1.0
    pos = rng.uniform(0.0, 3.2, size=(n_atoms, 3)).astype(np.float32)
    q = np.tile(np.array([-0.8476, 0.4238, 0.4238], dtype=np.float64), n_mol)
    alpha = 2.6
    kmax = (4, 4, 4)
    excl = []
    for m in range(n_mol):
        o = 3 * m
        excl.extend([(o, o + 1), (o, o + 2), (o + 1, o + 2)])

    buf_fast = EwaldBuffers.from_system(
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=excl,
        exc_pbc=True,
        dtype=np.float32,
        device="cuda:0",
    )
    assert buf_fast.exc_csr_starts is None

    buf_det = EwaldBuffers.from_system(
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=excl,
        exc_pbc=True,
        dtype=np.float32,
        device="cuda:0",
        deterministic_exceptions=True,
    )
    assert buf_det.exc_csr_starts is not None

    ref_fast = ewald_energy_forces(
        pos,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=excl,
        exc_pbc=True,
        method=method,
        dtype=np.float32,
        device="cuda:0",
        buffers=buf_fast,
    )
    ref_det = ewald_energy_forces(
        pos,
        q,
        box,
        alpha,
        rc,
        kmax,
        exclusions=excl,
        exc_pbc=True,
        method=method,
        dtype=np.float32,
        device="cuda:0",
        buffers=buf_det,
    )

    f_scale = max(1.0, float(np.max(np.abs(ref_fast.forces))))
    assert float(np.max(np.abs(ref_det.forces - ref_fast.forces))) / f_scale < 1e-6
    assert ref_det.energy == pytest.approx(ref_fast.energy, abs=1e-4, rel=1e-6)

    for _ in range(20):
        rep = ewald_energy_forces(
            pos,
            q,
            box,
            alpha,
            rc,
            kmax,
            exclusions=excl,
            exc_pbc=True,
            method=method,
            dtype=np.float32,
            device="cuda:0",
            buffers=buf_det,
        )
        assert rep.energy == ref_det.energy
        assert rep.terms == ref_det.terms
        assert np.array_equal(rep.forces, ref_det.forces)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize("method", ["naive", "cell_list"])
def test_ewald_buffers_reuse_and_cuda_graph_capture(dtype: type[Any], method: str) -> None:
    wp.init()
    rng = np.random.default_rng(314)
    n_atoms = 120
    box = [3.2, 3.2, 3.2]
    rc = 1.0
    pos0 = rng.uniform(0.0, 3.2, size=(n_atoms, 3)).astype(dtype)
    pos1 = (pos0 + rng.normal(0.0, 0.05, size=pos0.shape)).astype(dtype)
    q = rng.uniform(-0.6, 0.6, size=n_atoms)
    q -= np.mean(q)
    alpha = 2.5
    kmax = (4, 4, 4)
    excl = [(2 * k, 2 * k + 1) for k in range(40)]

    bufs = EwaldBuffers.from_system(
        q, box, alpha, rc, kmax, exclusions=excl, dtype=dtype, device="cuda:0"
    )
    r0 = ewald_energy_forces(pos0, q, box, alpha, rc, kmax, exclusions=excl, method=method, dtype=dtype, device="cuda:0", buffers=bufs)
    r1 = ewald_energy_forces(pos1, q, box, alpha, rc, kmax, exclusions=excl, method=method, dtype=dtype, device="cuda:0", buffers=bufs)
    r1_fresh = ewald_energy_forces(pos1, q, box, alpha, rc, kmax, exclusions=excl, method=method, dtype=dtype, device="cuda:0")
    assert r1.energy == r1_fresh.energy
    if dtype is np.float64:
        assert np.array_equal(r1.forces, r1_fresh.forces)
    else:
        assert np.allclose(r1.forces, r1_fresh.forces, atol=1e-5, rtol=1e-5)
    assert r0.energy != r1.energy

    vec_t = wp.vec3d if dtype is np.float64 else wp.vec3f
    pos_wp = wp.array(pos0, dtype=vec_t, device="cuda:0")
    # Warmup before CUDA graph capture (required for radix_sort_pairs scratch initialization).
    ewald_energy_forces_wp(pos_wp, bufs, method=method)
    wp.synchronize()

    with wp.ScopedCapture() as cap:
        ewald_energy_forces_wp(pos_wp, bufs, method=method)

    # Replay captured graph on updated coordinates inside pos_wp.
    wp.copy(pos_wp, wp.array(pos1, dtype=vec_t, device="cuda:0"))
    wp.capture_launch(cap.graph)
    wp.synchronize()
    tol = 1e-12 if dtype is np.float64 else 1e-5
    assert float(bufs.energy.numpy()[0]) == pytest.approx(r1_fresh.energy, abs=tol, rel=tol)
    assert np.allclose(bufs.forces.numpy(), r1_fresh.forces, atol=tol, rtol=tol)

    # Verify compute_energy=False, compute_terms=False updates forces without touching energy/terms.
    sentinel_e = wp.full(1, -999.0, dtype=bufs.scalar_t, device="cuda:0")
    sentinel_t = wp.full(6, -888.0, dtype=bufs.scalar_t, device="cuda:0")
    ewald_energy_forces_wp(
        pos_wp,
        bufs,
        energy_wp=sentinel_e,
        term_energies_wp=sentinel_t,
        method=method,
        compute_energy=False,
        compute_terms=False,
    )
    assert float(sentinel_e.numpy()[0]) == -999.0
    assert np.all(sentinel_t.numpy() == -888.0)
    assert np.allclose(bufs.forces.numpy(), r1_fresh.forces, atol=tol, rtol=tol)

    # Verify compute_energy=True, compute_terms=False updates energy_wp without overwriting term_energies_wp.
    ewald_energy_forces_wp(
        pos_wp,
        bufs,
        energy_wp=sentinel_e,
        term_energies_wp=sentinel_t,
        method=method,
        compute_energy=True,
        compute_terms=False,
    )
    assert float(sentinel_e.numpy()[0]) == pytest.approx(r1_fresh.energy, abs=tol, rel=tol)
    assert np.all(sentinel_t.numpy() == -888.0)

    # Verify wp.ScopedCapture directly wrapping ewald_energy_wp.
    e_cap_wp = wp.zeros(1, dtype=bufs.scalar_t, device="cuda:0")
    pos_e_wp = wp.array(pos0, dtype=vec_t, device="cuda:0")
    ewald_energy_wp(pos_e_wp, bufs, energy_wp=e_cap_wp, method=method)
    wp.synchronize()
    with wp.ScopedCapture() as cap_energy:
        ewald_energy_wp(pos_e_wp, bufs, energy_wp=e_cap_wp, method=method)
    wp.copy(pos_e_wp, wp.array(pos1, dtype=vec_t, device="cuda:0"))
    wp.capture_launch(cap_energy.graph)
    wp.synchronize()
    assert float(e_cap_wp.numpy()[0]) == pytest.approx(r1_fresh.energy, abs=tol, rel=tol)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ewald_cpu_buffer_reuse_forces_non_aliasing(dtype: type[Any]) -> None:
    q = np.array([0.5, -0.5], dtype=np.float64)
    box = (3.0, 3.0, 3.0)
    bufs = EwaldBuffers.from_system(q, box, 2.0, 1.0, (4, 4, 4), dtype=dtype, device="cpu")
    pos_a = np.array([[0.1, 0.2, 0.3], [1.5, 1.2, 1.3]], dtype=dtype)
    pos_b = np.array([[0.1, 0.2, 0.3], [0.6, 0.2, 0.3]], dtype=dtype)

    r1 = ewald_energy_forces(pos_a, q, box, 2.0, 1.0, (4, 4, 4), dtype=dtype, device="cpu", buffers=bufs)
    r1_snapshot = r1.forces.copy()
    r2 = ewald_energy_forces(pos_b, q, box, 2.0, 1.0, (4, 4, 4), dtype=dtype, device="cpu", buffers=bufs)

    assert not np.shares_memory(r1.forces, r2.forces)
    assert not np.shares_memory(r1.forces, bufs.forces.numpy())
    assert np.array_equal(r1.forces, r1_snapshot)
    assert not np.allclose(r1.forces, r2.forces)


# ---------------------------------------------------------------------------
# Group 6: Boundary & Degenerate Systems
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_ewald_degenerate_and_boundary_systems(device: str) -> None:
    box = [4.0, 4.0, 4.0]
    alpha, rc = 2.0, 1.0

    # N = 0
    empty_res = ewald_energy_forces(
        np.empty((0, 3), dtype=np.float64), [], box, alpha, rc, (2, 2, 2), device=device
    )
    assert empty_res.energy == 0.0
    assert all(v == 0.0 for v in empty_res.terms.values())
    assert empty_res.forces.shape == (0, 3)

    e0_ad, f0_ad = ewald_forces_autodiff([], [], box, alpha, rc, (2, 2, 2), device=device)
    assert e0_ad == 0.0
    assert f0_ad.shape == (0, 3)

    # N = 1
    p1 = [[0.7, 1.2, 2.3]]
    q1 = [0.65]
    r1 = ewald_energy_forces(p1, q1, box, alpha, rc, (3, 3, 3), include_dipole=True, device=device)
    o1 = ewald_eval(p1, q1, box, alpha, rc, (3, 3, 3), include_dipole=True)
    assert r1.terms["real"] == 0.0
    assert r1.terms["excl"] == 0.0
    assert r1.energy == pytest.approx(o1["energy"], abs=1e-12, rel=1e-12)
    assert np.allclose(r1.forces, o1["forces"], atol=1e-12, rtol=1e-12)

    e1_ad, f1_ad = ewald_forces_autodiff(p1, q1, box, alpha, rc, (3, 3, 3), include_dipole=True, device=device)
    assert e1_ad == pytest.approx(o1["energy"], abs=1e-12, rel=1e-12)
    assert np.allclose(f1_ad, o1["forces"], atol=1e-12, rtol=1e-12)

    # kmax = (0, 0, 0) & n_sq_max = 0
    pos2 = [[0.2, 0.3, 0.4], [0.8, 0.3, 0.4]]
    q2 = [0.5, -0.5]
    r_k0_box = ewald_energy_forces(pos2, q2, box, alpha, rc, (0, 0, 0), k_mode="box", device=device)
    r_k0_sph = ewald_energy_forces(pos2, q2, box, alpha, rc, k_mode="sphere", n_sq_max=0, device=device)
    assert r_k0_box.terms["recip"] == 0.0
    assert r_k0_sph.terms["recip"] == 0.0

    # Zero charges
    r_zero_q = ewald_energy_forces(pos2, [0.0, 0.0], box, alpha, rc, (2, 2, 2), include_dipole=True, device=device)
    assert r_zero_q.energy == 0.0
    assert all(v == 0.0 for v in r_zero_q.terms.values())
    assert np.allclose(r_zero_q.forces, 0.0)

    # Exact rc == min(L) / 2 boundary accepted
    r_half = ewald_energy_forces(pos2, q2, [4.0, 5.0, 6.0], alpha, 2.0, (2, 2, 2), method="auto", device=device)
    assert math.isfinite(r_half.energy)

    # Tiny r exclusion & self-pair (0, 0)
    r_tiny64 = ewald_energy_forces(
        [[1.0, 1.0, 1.0], [1.0 + 1e-110, 1.0, 1.0]],
        q2,
        box,
        alpha,
        rc,
        (2, 2, 2),
        exclusions=[(0, 1), (0, 0)],
        pairs14=[(1, 1)],
        dtype=np.float64,
        device=device,
    )
    assert math.isfinite(r_tiny64.energy) and np.all(np.isfinite(r_tiny64.forces))

    r_tiny32 = ewald_energy_forces(
        np.array([[1.0, 1.0, 1.0], [1.0 + 1e-17, 1.0, 1.0]], dtype=np.float32),
        q2,
        box,
        alpha,
        rc,
        (2, 2, 2),
        exclusions=[(0, 1)],
        dtype=np.float32,
        device=device,
    )
    assert math.isfinite(r_tiny32.energy) and np.all(np.isfinite(r_tiny32.forces))


# ---------------------------------------------------------------------------
# Group 7: Strict Input & Adversarial Validation
# ---------------------------------------------------------------------------


def test_ewald_validation_value_errors() -> None:
    pos = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    q = [0.5, -0.5]
    box = [3.0, 3.0, 3.0]

    with pytest.raises(ValueError, match="box"):
        ewald_energy_forces(pos, q, None, 2.0, 1.0, (2, 2, 2))  # type: ignore[arg-type]
    for bad_box in ([3.0, 3.0], [3.0, 0.0, 3.0], [3.0, -1.0, 3.0], [3.0, float("nan"), 3.0], np.ones((1, 3))):
        with pytest.raises(ValueError):
            ewald_energy_forces(pos, q, bad_box, 2.0, 1.0, (2, 2, 2))  # type: ignore[arg-type]

    for bad_pos in ([0.0, 0.0, 0.0], [[0.0, 0.0], [0.5, 0.0]], [[[0.0, 0.0, 0.0]]], [[float("nan"), 0.0, 0.0]], [[float("inf"), 0.0, 0.0]]):
        with pytest.raises(ValueError):
            ewald_energy_forces(bad_pos, q, box, 2.0, 1.0, (2, 2, 2))  # type: ignore[arg-type]

    for bad_q in (0.5, [[0.5, -0.5]], [0.5], [0.5, float("nan")], [0.5, float("inf")]):
        with pytest.raises(ValueError):
            ewald_energy_forces(pos, bad_q, box, 2.0, 1.0, (2, 2, 2))  # type: ignore[arg-type]

    for bad_alpha in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ewald_energy_forces(pos, q, box, bad_alpha, 1.0, (2, 2, 2))

    for bad_rc in (0.0, -0.5, 1.5 + 1e-9, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ewald_energy_forces(pos, q, box, 2.0, bad_rc, (2, 2, 2))

    with pytest.raises(ValueError, match="M_k >= 3"):
        ewald_energy_forces(pos, q, box, 2.0, 1.1, (2, 2, 2), method="cell_list")

    for bad_tol in (0.0, -1e-4, 0.5, 0.8, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            ewald_choose_parameters(box, 1.0, tol=bad_tol)

    with pytest.raises(ValueError, match="k_mode"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), k_mode="hex")
    with pytest.raises(ValueError, match="kmax"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, None, k_mode="box")
    with pytest.raises(ValueError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2))
    with pytest.raises(ValueError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (-1, 2, 2))
    with pytest.raises(ValueError, match="sphere"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, None, k_mode="sphere", n_sq_max=None)
    with pytest.raises(ValueError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, None, k_mode="sphere", n_sq_max=-1)

    for bad_ke in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), coulomb_const=bad_ke)
    with pytest.raises(ValueError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), coulomb14_scale=float("inf"))
    for bad_eps in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), epsilon_surf=bad_eps)

    with pytest.raises(ValueError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exclusions=[(0,)])
    with pytest.raises(ValueError, match="out of bounds"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exclusions=[(0, 2)])
    with pytest.raises(ValueError, match="out of bounds"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), pairs14=[(-1, 0)])
    with pytest.raises(ValueError, match="method"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), method="pme")
    with pytest.raises(ValueError, match="Unsupported dtype"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), dtype=np.float16)

    # Warp array validation: 2D, wrong dtype, wrong device, wrong length.
    wp.init()
    bufs = EwaldBuffers.from_system(q, box, 2.0, 1.0, (2, 2, 2), dtype=np.float64, device="cuda:0")
    pos_2d = wp.zeros((2, 1), dtype=wp.vec3d, device="cuda:0")
    with pytest.raises(ValueError, match="1D"):
        ewald_energy_forces_wp(pos_2d, bufs)
    with pytest.raises(ValueError, match="1D"):
        ewald_energy_wp(pos_2d, bufs)
    pos_f32 = wp.zeros(2, dtype=wp.vec3f, device="cuda:0")
    with pytest.raises(ValueError, match="dtype"):
        ewald_energy_forces_wp(pos_f32, bufs)
    pos_int = wp.zeros(2, dtype=wp.int32, device="cuda:0")
    with pytest.raises(ValueError, match="dtype"):
        ewald_energy_forces_wp(pos_int, bufs)
    pos_cpu = wp.zeros(2, dtype=wp.vec3d, device="cpu")
    with pytest.raises(ValueError, match="device"):
        ewald_energy_forces_wp(pos_cpu, bufs)
    pos_short = wp.zeros(1, dtype=wp.vec3d, device="cuda:0")
    with pytest.raises(ValueError, match="length"):
        ewald_energy_forces_wp(pos_short, bufs)

    # External cell_list with mismatched grid (different box or rc) rejected.
    pos_cl = wp.array(pos, dtype=wp.vec3d, device="cuda:0")
    cl_bad_box = build_cell_list_wp(pos_cl, (3.5, 3.0, 3.0), 1.0, dtype=np.float64, device="cuda:0")
    with pytest.raises(ValueError, match="cell_list"):
        ewald_energy_forces_wp(pos_cl, bufs, method="cell_list", cell_list=cl_bad_box)
    cl_bad_rc = build_cell_list_wp(pos_cl, box, 0.7, dtype=np.float64, device="cuda:0")
    with pytest.raises(ValueError, match="cell_list"):
        ewald_energy_forces_wp(pos_cl, bufs, method="cell_list", cell_list=cl_bad_rc)

    # Buffer reuse rejecting mismatched charges, exclusions, or pairs14.
    bufs_exc = EwaldBuffers.from_system(
        q, box, 2.0, 1.0, (2, 2, 2), exclusions=[(0, 1)], dtype=np.float64, device="cpu"
    )
    # Canonical-equivalent exclusions succeed.
    ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exclusions=[(1, 0)], device="cpu", buffers=bufs_exc)
    with pytest.raises(ValueError, match="charges"):
        ewald_energy_forces(pos, [1.0, -1.0], box, 2.0, 1.0, (2, 2, 2), exclusions=[(0, 1)], device="cpu", buffers=bufs_exc)
    with pytest.raises(ValueError, match="charges"):
        ewald_forces_autodiff(pos, [1.0, -1.0], box, 2.0, 1.0, (2, 2, 2), exclusions=[(0, 1)], device="cpu", buffers=bufs_exc)
    with pytest.raises(ValueError, match="exceptions"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exclusions=None, device="cpu", buffers=bufs_exc)
    with pytest.raises(ValueError, match="exceptions"):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), pairs14=[(0, 1)], device="cpu", buffers=bufs_exc)
    with pytest.raises(ValueError, match="exceptions"):
        ewald_forces_autodiff(pos, q, box, 2.0, 1.0, (2, 2, 2), pairs14=[(0, 1)], device="cpu", buffers=bufs_exc)


def test_ewald_validation_type_errors() -> None:
    pos = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    q = [0.5, -0.5]
    box = [3.0, 3.0, 3.0]

    for b in (True, False, np.bool_(True)):
        with pytest.raises(TypeError):
            ewald_energy_forces([[b, 0.0, 0.0], [0.5, 0.0, 0.0]], q, box, 2.0, 1.0, (2, 2, 2))  # type: ignore[list-item]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, [b, -0.5], box, 2.0, 1.0, (2, 2, 2))  # type: ignore[list-item]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, [b, 3.0, 3.0], 2.0, 1.0, (2, 2, 2))  # type: ignore[list-item]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, b, 1.0, (2, 2, 2))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, b, (2, 2, 2))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_choose_parameters(box, 1.0, tol=b)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (b, 2, 2))  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, None, k_mode="sphere", n_sq_max=b)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), coulomb_const=b)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), coulomb14_scale=b)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), epsilon_surf=b)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exclusions=[(b, 1)])  # type: ignore[list-item]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), pairs14=[(0, b)])  # type: ignore[list-item]

    # Float indices rejected.
    with pytest.raises(TypeError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2.0, 2, 2))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, None, k_mode="sphere", n_sq_max=4.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exclusions=[(0.0, 1)])  # type: ignore[list-item]

    # Non-bool flags rejected.
    for bad_flag in (1, 0, "yes"):
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exc_pbc=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), include_background=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), include_dipole=bad_flag)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            EwaldBuffers.from_system(
                q, box, 2.0, 1.0, (2, 2, 2), dtype=np.float32, deterministic_exceptions=bad_flag  # type: ignore[arg-type]
            )

    # Non-sequence containers (set, frozenset, dict, str, bytes, bytearray, memoryview) rejected.
    for bad_pos in (
        {(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)},
        frozenset({(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)}),
        [{0.0, 0.1, 0.2}, {0.5, 0.1, 0.2}],
        [frozenset({0.0, 0.1, 0.2}), frozenset({0.5, 0.1, 0.2})],
        "ab",
        b"ab",
        {"0": [0.0, 0.0, 0.0]},
    ):
        with pytest.raises(TypeError):
            ewald_energy_forces(bad_pos, q, box, 2.0, 1.0, (2, 2, 2))  # type: ignore[arg-type]

    for bad_q in ({0.5, -0.5}, frozenset({0.5, -0.5}), {"0": 0.5, "1": -0.5}, "12", b"12"):
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, bad_q, box, 2.0, 1.0, (2, 2, 2))  # type: ignore[arg-type]

    for bad_box in ({3.0, 3.5, 4.0}, frozenset({3.0, 3.5, 4.0}), {"x": 3.0}, "333", b"333", bytearray(b"333"), memoryview(b"333")):
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, bad_box, 2.0, 1.0, (2, 2, 2))  # type: ignore[arg-type]

    for bad_kmax in ({2, 3, 4}, frozenset({2, 3, 4}), {"x": 2}, "222", b"222"):
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, bad_kmax)  # type: ignore[arg-type]

    for bad_pairs in ({(0, 1)}, frozenset({(0, 1)}), [{0, 1}], [frozenset({0, 1})], {(0, 1): True}, "01", b"01"):
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), exclusions=bad_pairs)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            ewald_energy_forces(pos, q, box, 2.0, 1.0, (2, 2, 2), pairs14=bad_pairs)  # type: ignore[arg-type]
