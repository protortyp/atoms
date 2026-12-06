"""OpenMM 8.6.1 differential, PBC, symmetry, FD, and validation tests for M2 `amber_eval`."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import openmm
import pytest
from openmm import unit

import atoms
from atoms import OracleError, amber_eval
from atoms.oracle import (
    DEFAULT_COULOMB14_SCALE,
    DEFAULT_COULOMB_CONST,
    DEFAULT_LJ14_SCALE,
    run_oracle_json,
)


def _openmm_eval(
    system: openmm.System,
    positions_nm: list[list[float]],
    groups: int = -1,
) -> tuple[float, list[list[float]]]:
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(system, integrator, platform)
    context.setPositions(positions_nm)
    state = context.getState(getEnergy=True, getForces=True, groups=groups)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoules_per_mole / unit.nanometer
    )
    return float(energy), forces.tolist()


def _openmm_amber_system(
    positions: list[list[float]],
    charges: list[float],
    sigmas: list[float],
    epsilons: list[float],
    bonds: list[tuple[int, int, float, float]],
    angles: list[tuple[int, int, int, float, float]],
    dihedrals: list[tuple[int, int, int, int, int, float, float]],
    exclusions: list[tuple[int, int]],
    pairs14: list[tuple[int, int]],
    *,
    box: list[float] | None = None,
    rc: float | None = None,
    lj14_scale: float = DEFAULT_LJ14_SCALE,
    coul14_scale: float = DEFAULT_COULOMB14_SCALE,
    rf_dielectric: float = 1.0,
) -> openmm.System:
    n = len(positions)
    system = openmm.System()
    for _ in range(n):
        system.addParticle(12.0)
    if box is not None:
        system.setDefaultPeriodicBoxVectors(
            [box[0], 0.0, 0.0],
            [0.0, box[1], 0.0],
            [0.0, 0.0, box[2]],
        )

    bond_force = openmm.HarmonicBondForce()
    bond_force.setForceGroup(0)
    for i, j, r0, k in bonds:
        bond_force.addBond(i, j, r0, k)
    system.addForce(bond_force)

    angle_force = openmm.HarmonicAngleForce()
    angle_force.setForceGroup(1)
    for i, j, k, theta0, k_theta in angles:
        angle_force.addAngle(i, j, k, theta0, k_theta)
    system.addForce(angle_force)

    torsion_force = openmm.PeriodicTorsionForce()
    torsion_force.setForceGroup(2)
    for i, j, k, l_idx, mult, phase, k_phi in dihedrals:
        torsion_force.addTorsion(i, j, k, l_idx, mult, phase, k_phi)
    system.addForce(torsion_force)

    nb = openmm.NonbondedForce()
    nb.setForceGroup(3)
    nb.setUseDispersionCorrection(False)
    if box is not None and rc is not None:
        nb.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
        nb.setCutoffDistance(rc)
        nb.setReactionFieldDielectric(rf_dielectric)
        nb.setExceptionsUsePeriodicBoundaryConditions(True)
    elif rc is not None:
        nb.setNonbondedMethod(openmm.NonbondedForce.CutoffNonPeriodic)
        nb.setCutoffDistance(rc)
        nb.setReactionFieldDielectric(rf_dielectric)
    else:
        nb.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)

    for q, s, e in zip(charges, sigmas, epsilons, strict=True):
        # OpenMM uses sigma=1.0 when eps=0 to avoid zero-sigma edge cases in exceptions.
        nb.addParticle(q, s if s > 0.0 else 1.0, e)

    excl_set = {(min(i, j), max(i, j)) for i, j in exclusions if i != j}
    for i, j in sorted(excl_set):
        nb.addException(i, j, 0.0, 1.0, 0.0)

    seen_14 = set()
    for i, j in pairs14:
        pair = (min(i, j), max(i, j))
        if i == j or pair in excl_set or pair in seen_14:
            continue
        seen_14.add(pair)
        q_prod = coul14_scale * charges[i] * charges[j]
        sig_ij = 0.5 * (sigmas[i] + sigmas[j])
        eps_ij = lj14_scale * math.sqrt(epsilons[i] * epsilons[j])
        nb.addException(i, j, q_prod, sig_ij if sig_ij > 0.0 else 1.0, eps_ij)

    system.addForce(nb)
    return system


# ---------------------------------------------------------------------------
# Group 1: Individual Force-Field Term Parity vs OpenMM 8.6.1 & Analytical
# ---------------------------------------------------------------------------


def test_amber_eval_harmonic_bond_vs_openmm() -> None:
    positions = [[0.1, -0.2, 0.3], [0.24, -0.15, 0.39], [0.41, -0.05, 0.25]]
    bonds = [(0, 1, 0.15, 250000.0), (1, 2, 0.11, 180000.0)]
    zeros = [0.0, 0.0, 0.0]

    res = amber_eval(positions, zeros, zeros, zeros, bonds=bonds)
    omm_sys = _openmm_amber_system(positions, zeros, zeros, zeros, bonds, [], [], [], [])
    omm_e, omm_f = _openmm_eval(omm_sys, positions)

    assert res["energy"] == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    assert res["terms"]["bond"] == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    for k in ("angle", "dihedral", "lj", "coulomb", "lj14", "coulomb14"):
        assert res["terms"][k] == 0.0
    assert np.allclose(res["forces"], omm_f, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize(
    ("positions", "theta0", "k_theta", "tol"),
    [
        ([[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.04, 0.12, 0.05]], 1.911, 460.0, 1e-12),
        ([[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], [0.09, 0.11, -0.03]], 0.85, 380.0, 1e-12),
        ([[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.14, 1e-3, 0.0]], 2.1, 350.0, 1e-8),
        ([[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], [0.14, 1e-3, 0.0]], 1.5, 300.0, 1e-8),
    ],
)
def test_amber_eval_harmonic_angle_vs_openmm(
    positions: list[list[float]],
    theta0: float,
    k_theta: float,
    tol: float,
) -> None:
    angles = [(0, 1, 2, theta0, k_theta)]
    zeros = [0.0, 0.0, 0.0]

    res = amber_eval(positions, zeros, zeros, zeros, angles=angles)
    omm_sys = _openmm_amber_system(positions, zeros, zeros, zeros, [], angles, [], [], [])
    omm_e, omm_f = _openmm_eval(omm_sys, positions)

    assert res["energy"] == pytest.approx(omm_e, abs=1e-12, rel=1e-12)
    assert res["terms"]["angle"] == pytest.approx(omm_e, abs=1e-12, rel=1e-12)
    assert np.allclose(res["forces"], omm_f, atol=tol, rtol=tol)


@pytest.mark.parametrize(
    ("rk", "expected_theta"),
    [
        ([0.14, 0.0, 0.0], 0.0),
        ([-0.14, 0.0, 0.0], math.pi),
    ],
)
def test_amber_eval_collinear_angle_edge_cases(
    rk: list[float],
    expected_theta: float,
) -> None:
    positions = [[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], rk]
    theta0, k_theta = 1.9, 400.0
    res = amber_eval(
        positions,
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        angles=[(0, 1, 2, theta0, k_theta)],
    )
    expected_e = 0.5 * k_theta * (expected_theta - theta0) ** 2
    assert res["energy"] == pytest.approx(expected_e, abs=1e-12, rel=0.0)
    assert res["forces"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


@pytest.mark.parametrize("mult", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("phase", [0.0, 0.42, math.pi])
def test_amber_eval_periodic_dihedral_vs_openmm(mult: int, phase: float) -> None:
    positions = [
        [0.0, 0.14, 0.0],
        [0.0, 0.0, 0.0],
        [0.15, 0.0, 0.0],
        [0.21, 0.09, 0.11],
    ]
    dihedrals = [(0, 1, 2, 3, mult, phase, 4.75)]
    zeros = [0.0] * 4

    res = amber_eval(positions, zeros, zeros, zeros, dihedrals=dihedrals)
    omm_sys = _openmm_amber_system(positions, zeros, zeros, zeros, [], [], dihedrals, [], [])
    omm_e, omm_f = _openmm_eval(omm_sys, positions)

    assert res["energy"] == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    assert res["terms"]["dihedral"] == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    assert np.allclose(res["forces"], omm_f, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize(
    "pos3",
    [
        [0.21, 0.13, 0.0],        # phi = 0
        [0.21, -0.13, 0.0],       # phi = pi
        [0.21, -0.13, 1e-9],      # phi = pi - eps
    ],
)
def test_amber_eval_dihedral_special_angles_vs_openmm(pos3: list[float]) -> None:
    positions = [[0.0, 0.14, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], pos3]
    dihedrals = [(0, 1, 2, 3, 3, 0.65, 3.2)]
    zeros = [0.0] * 4

    res = amber_eval(positions, zeros, zeros, zeros, dihedrals=dihedrals)
    omm_sys = _openmm_amber_system(positions, zeros, zeros, zeros, [], [], dihedrals, [], [])
    omm_e, omm_f = _openmm_eval(omm_sys, positions)

    assert res["energy"] == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    assert np.allclose(res["forces"], omm_f, atol=1e-11, rtol=1e-12)


def test_amber_eval_dihedral_multiplicity_zero_analytical() -> None:
    positions = [[0.0, 0.14, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.21, 0.09, 0.11]]
    phase, k_phi = 0.7, 2.5
    zeros = [0.0] * 4
    res = amber_eval(
        positions, zeros, zeros, zeros, dihedrals=[(0, 1, 2, 3, 0, phase, k_phi)]
    )
    expected_e = k_phi * (1.0 + math.cos(-phase))
    assert res["energy"] == pytest.approx(expected_e, abs=1e-13, rel=0.0)
    assert res["terms"]["dihedral"] == pytest.approx(expected_e, abs=1e-13, rel=0.0)
    assert res["forces"] == [[0.0, 0.0, 0.0]] * 4


def test_amber_eval_nonbonded_lj_coulomb_exclusions_14_vs_openmm() -> None:
    positions = [
        [0.0, 0.0, 0.0],
        [0.29, 0.05, -0.02],
        [0.61, -0.11, 0.08],
        [0.92, 0.18, -0.14],
        [0.44, 0.48, 0.22],
    ]
    charges = [-0.45, 0.35, -0.25, 0.55, -0.20]
    sigmas = [0.32, 0.28, 0.34, 0.30, 0.26]
    epsilons = [0.55, 0.30, 0.70, 0.40, 0.25]
    exclusions = [(0, 1), (1, 2), (2, 3), (0, 2)]
    pairs14 = [(0, 3), (1, 4)]

    res = amber_eval(
        positions,
        charges,
        sigmas,
        epsilons,
        exclusions=exclusions,
        pairs14=pairs14,
    )
    omm_sys = _openmm_amber_system(
        positions,
        charges,
        sigmas,
        epsilons,
        [],
        [],
        [],
        exclusions,
        pairs14,
    )
    omm_e, omm_f = _openmm_eval(omm_sys, positions)

    nb_sum = (
        res["terms"]["lj"]
        + res["terms"]["coulomb"]
        + res["terms"]["lj14"]
        + res["terms"]["coulomb14"]
    )
    assert res["energy"] == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    assert nb_sum == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    assert np.allclose(res["forces"], omm_f, atol=1e-12, rtol=0.0)

    # Verify individual LJ / Coulomb / 1-4 decomposition against isolated OpenMM systems.
    zero_q = [0.0] * 5
    zero_e = [0.0] * 5
    omm_lj_e, _ = _openmm_eval(
        _openmm_amber_system(positions, zero_q, sigmas, epsilons, [], [], [], exclusions, []),
        positions,
    )
    omm_lj_all_e, _ = _openmm_eval(
        _openmm_amber_system(
            positions, zero_q, sigmas, epsilons, [], [], [], exclusions + pairs14, []
        ),
        positions,
    )
    # Use exclusions + pairs14 in OpenMM to isolate regular pairs vs 1-4 pairs.
    assert res["terms"]["lj"] == pytest.approx(omm_lj_all_e, abs=1e-12, rel=0.0)
    assert res["terms"]["lj"] + res["terms"]["lj14"] == pytest.approx(
        _openmm_eval(
            _openmm_amber_system(
                positions, zero_q, sigmas, epsilons, [], [], [], exclusions, pairs14
            ),
            positions,
        )[0],
        abs=1e-12,
        rel=0.0,
    )
    assert omm_lj_e != omm_lj_all_e  # pairs14 had non-zero LJ interaction
    omm_coul_reg_e, _ = _openmm_eval(
        _openmm_amber_system(
            positions, charges, sigmas, zero_e, [], [], [], exclusions + pairs14, []
        ),
        positions,
    )
    omm_coul_tot_e, _ = _openmm_eval(
        _openmm_amber_system(
            positions, charges, sigmas, zero_e, [], [], [], exclusions, pairs14
        ),
        positions,
    )
    assert res["terms"]["coulomb"] == pytest.approx(omm_coul_reg_e, abs=1e-12, rel=0.0)
    assert res["terms"]["coulomb14"] == pytest.approx(
        omm_coul_tot_e - omm_coul_reg_e, abs=1e-12, rel=0.0
    )


# ---------------------------------------------------------------------------
# Group 2: Combined Multi-Atom Peptide-Like AMBER System (NoCutoff)
# ---------------------------------------------------------------------------


def _peptide_fixture() -> dict[str, object]:
    # 6-atom branched peptide-like fragment (includes a zero-LJ polar H atom at index 5).
    positions = [
        [0.00, 0.00, 0.00],
        [0.14, 0.02, -0.01],
        [0.24, 0.13, 0.04],
        [0.37, 0.11, 0.11],
        [0.45, 0.24, 0.15],
        [0.21, 0.21, -0.02],
    ]
    charges = [-0.42, 0.60, -0.52, 0.14, -0.10, 0.30]
    sigmas = [0.34, 0.33, 0.32, 0.34, 0.30, 0.0]
    epsilons = [0.46, 0.36, 0.71, 0.45, 0.25, 0.0]
    bonds = [
        (0, 1, 0.152, 265265.6),
        (1, 2, 0.134, 410032.0),
        (2, 3, 0.145, 282001.6),
        (3, 4, 0.153, 259408.0),
        (2, 5, 0.101, 363171.2),
    ]
    angles = [
        (0, 1, 2, 2.035, 585.76),
        (1, 2, 3, 2.128, 418.40),
        (2, 3, 4, 1.946, 527.18),
        (1, 2, 5, 2.094, 418.40),
        (3, 2, 5, 2.067, 317.98),
    ]
    dihedrals = [
        (0, 1, 2, 3, 2, math.pi, 10.46),
        (0, 1, 2, 5, 2, math.pi, 10.46),
        (1, 2, 3, 4, 1, 0.0, 3.35),
        (1, 2, 3, 4, 3, 0.5, 1.25),
        (5, 2, 3, 4, 3, 0.0, 0.63),
    ]
    exclusions = [
        (0, 1), (1, 2), (2, 3), (3, 4), (2, 5),
        (0, 2), (1, 3), (2, 4), (1, 5), (3, 5),
    ]
    pairs14 = [(0, 3), (0, 5), (1, 4), (4, 5)]
    return {
        "positions": positions,
        "charges": charges,
        "sigmas": sigmas,
        "epsilons": epsilons,
        "bonds": bonds,
        "angles": angles,
        "dihedrals": dihedrals,
        "exclusions": exclusions,
        "pairs14": pairs14,
    }


def test_amber_eval_combined_peptide_force_groups_vs_openmm() -> None:
    fx = _peptide_fixture()
    res = amber_eval(**fx)
    omm_sys = _openmm_amber_system(**fx)

    omm_total_e, omm_total_f = _openmm_eval(omm_sys, fx["positions"])
    omm_bond_e, _ = _openmm_eval(omm_sys, fx["positions"], groups=1 << 0)
    omm_angle_e, _ = _openmm_eval(omm_sys, fx["positions"], groups=1 << 1)
    omm_dih_e, _ = _openmm_eval(omm_sys, fx["positions"], groups=1 << 2)
    omm_nb_e, _ = _openmm_eval(omm_sys, fx["positions"], groups=1 << 3)

    assert res["energy"] == pytest.approx(omm_total_e, abs=1e-12, rel=0.0)
    assert res["terms"]["bond"] == pytest.approx(omm_bond_e, abs=1e-12, rel=0.0)
    assert res["terms"]["angle"] == pytest.approx(omm_angle_e, abs=1e-12, rel=0.0)
    assert res["terms"]["dihedral"] == pytest.approx(omm_dih_e, abs=1e-12, rel=0.0)
    nb_sum = (
        res["terms"]["lj"]
        + res["terms"]["coulomb"]
        + res["terms"]["lj14"]
        + res["terms"]["coulomb14"]
    )
    assert nb_sum == pytest.approx(omm_nb_e, abs=1e-12, rel=0.0)
    assert np.allclose(res["forces"], omm_total_f, atol=1e-11, rtol=1e-12)


# ---------------------------------------------------------------------------
# Group 3: PBC + Cutoff Parity vs OpenMM 8.6.1
# ---------------------------------------------------------------------------


def test_amber_eval_pbc_bonded_matches_openmm_default_no_pbc() -> None:
    # Atoms 1-3 intentionally span across a 2.5 nm box boundary so |dx| > L/2.
    positions = [
        [0.10, 0.20, 0.30],
        [0.24, 0.25, 0.33],
        [2.41, 0.31, 0.36],
        [2.56, 0.42, 0.40],
    ]
    bonds = [(0, 1, 0.15, 200000.0), (1, 2, 2.20, 100000.0), (2, 3, 0.16, 180000.0)]
    angles = [(0, 1, 2, 1.9, 400.0), (1, 2, 3, 2.0, 350.0)]
    dihedrals = [(0, 1, 2, 3, 2, 0.4, 5.0)]
    zeros = [0.0] * 4
    box = [2.5, 2.5, 2.5]

    res = amber_eval(
        positions,
        zeros,
        zeros,
        zeros,
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        box=box,
        rc=1.0,
    )
    omm_sys = _openmm_amber_system(
        positions, zeros, zeros, zeros, bonds, angles, dihedrals, [], [], box=box, rc=1.0
    )
    omm_e, omm_f = _openmm_eval(omm_sys, positions)

    assert res["energy"] == pytest.approx(omm_e, abs=1e-12, rel=0.0)
    assert np.allclose(res["forces"], omm_f, atol=1e-11, rtol=1e-12)


def test_amber_eval_pbc_cutoff_nonbonded_and_14_vs_openmm() -> None:
    box = [3.0, 3.2, 3.5]
    rc = 1.25
    # Pairs: (0,1) excluded; (0,2) 1-4 across PBC x (min-image r=0.45);
    # (0,3) regular across PBC y (min-image r=0.55 < rc);
    # (0,4) regular outside cutoff (min-image r=1.45 > rc);
    # (2,4) regular across PBC z (min-image r=0.80 < rc).
    positions = [
        [0.10, 0.15, 0.20],
        [0.24, 0.15, 0.20],
        [2.65, 0.15, 0.20],
        [0.10, 2.80, 0.20],
        [2.65, 0.15, 2.90],
    ]
    charges = [0.60, -0.35, -0.40, 0.50, -0.35]
    sigmas = [0.32, 0.28, 0.34, 0.30, 0.29]
    epsilons = [0.50, 0.35, 0.65, 0.45, 0.40]
    exclusions = [(0, 1)]
    pairs14 = [(0, 2)]

    res = amber_eval(
        positions,
        charges,
        sigmas,
        epsilons,
        exclusions=exclusions,
        pairs14=pairs14,
        box=box,
        rc=rc,
    )

    # 1) Compare against OpenMM NonbondedForce(CutoffPeriodic, rf=1.0):
    #    exact force parity + known -ke*qi*qj/rc Coulomb shift per regular pair within rc.
    omm_sys = _openmm_amber_system(
        positions,
        charges,
        sigmas,
        epsilons,
        [],
        [],
        [],
        exclusions,
        pairs14,
        box=box,
        rc=rc,
        rf_dielectric=1.0,
    )
    omm_e, omm_f = _openmm_eval(omm_sys, positions)
    assert np.allclose(res["forces"], omm_f, atol=1e-12, rtol=0.0)

    rf_shift = 0.0
    excl_or_14 = {(0, 1), (0, 2)}
    pos_arr = np.array(positions, dtype=np.float64)
    box_arr = np.array(box, dtype=np.float64)
    for i in range(len(positions)):
        for j in range(i + 1, len(positions)):
            if (i, j) in excl_or_14:
                continue
            d = pos_arr[j] - pos_arr[i]
            d -= box_arr * np.round(d / box_arr)
            if float(np.linalg.norm(d)) <= rc:
                rf_shift -= DEFAULT_COULOMB_CONST * charges[i] * charges[j] / rc

    assert omm_e == pytest.approx(res["energy"] + rf_shift, abs=1e-12, rel=0.0)

    # 2) Direct unshifted energy + force parity via CustomNonbondedForce(CutoffPeriodic)
    #    paired with periodic CustomBondForce for 1-4 exceptions.
    custom_sys = openmm.System()
    for _ in positions:
        custom_sys.addParticle(12.0)
    custom_sys.setDefaultPeriodicBoxVectors(
        [box[0], 0.0, 0.0], [0.0, box[1], 0.0], [0.0, 0.0, box[2]]
    )
    cnb = openmm.CustomNonbondedForce(
        "4*eps*((sig/r)^12 - (sig/r)^6) + ke*q1*q2/r; "
        "eps=sqrt(eps1*eps2); sig=0.5*(sig1+sig2)"
    )
    cnb.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    cnb.setCutoffDistance(rc)
    cnb.setUseLongRangeCorrection(False)
    cnb.addGlobalParameter("ke", DEFAULT_COULOMB_CONST)
    cnb.addPerParticleParameter("q")
    cnb.addPerParticleParameter("sig")
    cnb.addPerParticleParameter("eps")
    for q, s, e in zip(charges, sigmas, epsilons, strict=True):
        cnb.addParticle([q, s, e])
    for i, j in exclusions + pairs14:
        cnb.addExclusion(i, j)
    custom_sys.addForce(cnb)

    c14 = openmm.CustomBondForce("4*eps14*((sig14/r)^12 - (sig14/r)^6) + ke*q14/r")
    c14.setUsesPeriodicBoundaryConditions(True)
    c14.addGlobalParameter("ke", DEFAULT_COULOMB_CONST)
    c14.addPerBondParameter("q14")
    c14.addPerBondParameter("sig14")
    c14.addPerBondParameter("eps14")
    for i, j in pairs14:
        c14.addBond(
            i,
            j,
            [
                DEFAULT_COULOMB14_SCALE * charges[i] * charges[j],
                0.5 * (sigmas[i] + sigmas[j]),
                DEFAULT_LJ14_SCALE * math.sqrt(epsilons[i] * epsilons[j]),
            ],
        )
    custom_sys.addForce(c14)

    custom_e, custom_f = _openmm_eval(custom_sys, positions)
    assert res["energy"] == pytest.approx(custom_e, abs=1e-12, rel=0.0)
    assert np.allclose(res["forces"], custom_f, atol=1e-12, rtol=0.0)


# ---------------------------------------------------------------------------
# Group 4: SE(3)/SO(3) Symmetries, Newton's 3rd Law, Central FD -grad U
# ---------------------------------------------------------------------------


def test_amber_eval_se3_invariance_so3_equivariance_and_newton3() -> None:
    fx = _peptide_fixture()
    base = amber_eval(**fx)
    base_forces = np.array(base["forces"], dtype=np.float64)

    # Newton's 3rd law (open boundary and PBC).
    assert np.linalg.norm(np.sum(base_forces, axis=0)) < 1e-11
    pbc = amber_eval(**fx, box=[4.0, 4.0, 4.0], rc=1.5)
    assert np.linalg.norm(np.sum(pbc["forces"], axis=0)) < 1e-11

    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    translation = np.array([3.7, -5.2, 9.1])
    pos = np.array(fx["positions"], dtype=np.float64)
    moved_fx = dict(fx)
    moved_fx["positions"] = (pos @ q_mat.T + translation).tolist()
    moved = amber_eval(**moved_fx)

    assert moved["energy"] == pytest.approx(base["energy"], abs=1e-11, rel=1e-12)
    for k, val in base["terms"].items():
        assert moved["terms"][k] == pytest.approx(val, abs=1e-11, rel=1e-12)
    expected_forces = base_forces @ q_mat.T
    assert np.allclose(moved["forces"], expected_forces, atol=1e-11, rtol=1e-12)


def test_amber_eval_central_finite_difference_forces() -> None:
    fx = _peptide_fixture()
    base = amber_eval(**fx)
    forces = np.array(base["forces"], dtype=np.float64)
    positions = [list(p) for p in fx["positions"]]

    # 2nd-order central FD at h=1e-6 (relative error < 1e-9 for kJ/mol*nm forces ~ 1e4).
    h = 1e-6
    fd_forces = np.zeros_like(forces)
    for i in range(len(positions)):
        for k in range(3):
            pos_p = [list(p) for p in positions]
            pos_m = [list(p) for p in positions]
            pos_p[i][k] += h
            pos_m[i][k] -= h
            u_p = amber_eval(**dict(fx, positions=pos_p))["energy"]
            u_m = amber_eval(**dict(fx, positions=pos_m))["energy"]
            fd_forces[i, k] = -(u_p - u_m) / (2.0 * h)

    max_abs = float(np.max(np.abs(forces - fd_forces)))
    assert max_abs / float(np.max(np.abs(forces))) < 1e-9
    assert max_abs < 1e-6


# ---------------------------------------------------------------------------
# Group 5: Pair Normalization, Edge Cases & Strict Input Validation
# ---------------------------------------------------------------------------


def test_amber_eval_pair_normalization_duplicates_precedence_and_empty() -> None:
    positions = [[0.0, 0.0, 0.0], [0.40, 0.0, 0.0], [0.85, 0.0, 0.0]]
    charges = [0.5, -0.4, 0.3]
    sigmas = [0.3, 0.3, 0.3]
    epsilons = [0.5, 0.4, 0.6]

    fwd = amber_eval(
        positions, charges, sigmas, epsilons, exclusions=[(0, 1)], pairs14=[(1, 2)]
    )
    rev_dup = amber_eval(
        positions,
        charges,
        sigmas,
        epsilons,
        exclusions=[(1, 0), (0, 1)],
        pairs14=[(2, 1), (1, 2), (0, 1)],  # (0, 1) overlapped by exclusion -> exclusion wins
    )
    assert rev_dup["energy"] == pytest.approx(fwd["energy"], abs=1e-15, rel=0.0)
    assert rev_dup["terms"] == pytest.approx(fwd["terms"], abs=1e-15, rel=0.0)
    assert np.allclose(rev_dup["forces"], fwd["forces"], atol=1e-15, rtol=0.0)

    # All pairs excluded -> zero nonbonded energy & forces.
    all_excl = amber_eval(
        positions,
        charges,
        sigmas,
        epsilons,
        exclusions=[(0, 1), (0, 2), (1, 2)],
        pairs14=[(0, 1), (0, 2), (1, 2)],
    )
    assert all_excl["energy"] == 0.0
    assert all(v == 0.0 for v in all_excl["terms"].values())
    assert all_excl["forces"] == [[0.0, 0.0, 0.0]] * 3

    # Empty N=0 system.
    empty = amber_eval([], [], [], [])
    assert empty["energy"] == 0.0
    assert empty["forces"] == []
    assert set(empty["terms"]) == {
        "bond", "angle", "dihedral", "lj", "coulomb", "lj14", "coulomb14"
    }
    assert all(v == 0.0 for v in empty["terms"].values())


def test_amber_eval_strict_input_validation() -> None:
    pos = [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.1, 0.0], [0.9, 0.0, 0.2]]
    q = [0.1, -0.1, 0.2, -0.2]
    s = [0.3, 0.3, 0.3, 0.3]
    e = [0.2, 0.2, 0.2, 0.2]

    with pytest.raises(OracleError, match="box"):
        amber_eval(pos, q, s, e, box=[3.0, 0.0, 3.0])
    with pytest.raises(OracleError, match="rc"):
        amber_eval(pos, q, s, e, rc=0.0)
    with pytest.raises(OracleError, match="rc"):
        amber_eval(pos, q, s, e, rc=-1.0)
    with pytest.raises(OracleError, match="coulomb_const"):
        amber_eval(pos, q, s, e, coulomb_const=-1.0)
    with pytest.raises(OracleError, match="lj14_scale"):
        amber_eval(pos, q, s, e, lj14_scale=-0.1)
    with pytest.raises(OracleError, match="coulomb14_scale"):
        amber_eval(pos, q, s, e, coulomb14_scale=-0.1)
    with pytest.raises(OracleError, match="sigmas"):
        amber_eval(pos, q, [0.3, -0.1, 0.3, 0.3], e)
    with pytest.raises(OracleError, match="epsilons"):
        amber_eval(pos, q, s, [0.2, 0.2, -0.05, 0.2])
    with pytest.raises(OracleError, match="same length"):
        amber_eval(pos, q[:3], s, e)
    with pytest.raises(OracleError, match="out of bounds"):
        amber_eval(pos, q, s, e, bonds=[(0, 4, 0.15, 100.0)])
    with pytest.raises(OracleError, match="out of bounds"):
        amber_eval(pos, q, s, e, angles=[(0, 1, 9, 1.9, 100.0)])
    with pytest.raises(OracleError, match="out of bounds"):
        amber_eval(pos, q, s, e, dihedrals=[(0, 1, 2, 5, 1, 0.0, 1.0)])
    with pytest.raises(OracleError, match="out of bounds"):
        amber_eval(pos, q, s, e, exclusions=[(0, 4)])
    with pytest.raises(OracleError, match="out of bounds"):
        amber_eval(pos, q, s, e, pairs14=[(4, 0)])
    with pytest.raises(OracleError, match="Natural number expected"):
        amber_eval(pos, q, s, e, dihedrals=[(0, 1, 2, 3, -1, 0.0, 1.0)])
    with pytest.raises(OracleError, match="Natural number expected"):
        amber_eval(pos, q, s, e, bonds=[(-1, 1, 0.15, 100.0)])
    with pytest.raises(TypeError):
        amber_eval(pos, q, s, e, bonds=[(0.5, 1, 0.15, 100.0)])  # type: ignore[list-item]
    with pytest.raises(ValueError, match="Out of range float"):
        amber_eval([[float("nan"), 0.0, 0.0]], [0.0], [0.3], [0.2])

    # Malformed JSON tuple arities & float indices sent directly to atoms-oracle.
    base_raw = {
        "cmd": "amber_eval",
        "positions": pos,
        "box": None,
        "rc": None,
        "coulomb_const": DEFAULT_COULOMB_CONST,
        "lj14_scale": DEFAULT_LJ14_SCALE,
        "coulomb14_scale": DEFAULT_COULOMB14_SCALE,
        "charges": q,
        "sigmas": s,
        "epsilons": e,
        "bonds": [],
        "angles": [],
        "dihedrals": [],
        "exclusions": [],
        "pairs14": [],
    }
    for field, bad_val, pat in (
        ("bonds", [[0, 1, 0.15]], "length 4"),
        ("angles", [[0, 1, 2, 1.9]], "length 5"),
        ("dihedrals", [[0, 1, 2, 3, 1, 0.0]], "length 7"),
        ("exclusions", [[0]], "length 2"),
        ("pairs14", [[0, 1, 2]], "length 2"),
        ("bonds", [[1.0, 1, 0.15, 100.0]], "Natural number expected"),
        ("dihedrals", [[0, 1, 2, 3, 1.0, 0.0, 1.0]], "Natural number expected"),
    ):
        bad_payload = dict(base_raw)
        bad_payload[field] = bad_val
        with pytest.raises(OracleError, match=pat):
            run_oracle_json(bad_payload)

    assert "amber_eval" in atoms.__all__


@pytest.mark.parametrize(
    ("field", "bad_entry"),
    [
        ("bonds", (0, 1, 0.15)),
        ("bonds", (0, 1, 0.15, 100.0, 999.0)),
        ("angles", (0, 1, 2, 1.9)),
        ("angles", (0, 1, 2, 1.9, 100.0, 999.0)),
        ("dihedrals", (0, 1, 2, 3, 2, 0.0)),
        ("dihedrals", (0, 1, 2, 3, 2, 0.0, 1.0, 999.0)),
        ("exclusions", (0,)),
        ("exclusions", (0, 1, 2)),
        ("pairs14", (0,)),
        ("pairs14", (0, 1, 2)),
    ],
)
def test_amber_eval_rejects_wrong_tuple_arity(
    field: str, bad_entry: tuple[int | float, ...]
) -> None:
    pos = [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.6, 0.1, 0.0], [0.9, 0.0, 0.2]]
    q = [0.1, -0.1, 0.2, -0.2]
    s = [0.3, 0.3, 0.3, 0.3]
    e = [0.2, 0.2, 0.2, 0.2]

    kwargs: dict[str, Any] = {field: [bad_entry]}
    with pytest.raises((ValueError, OracleError)):
        amber_eval(pos, q, s, e, **kwargs)
