"""GPU differential, autodiff, PBC edge-case, symmetry, and batched tests for Warp AMBER."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import openmm
import pytest
import warp as wp
from openmm import app, unit

from atoms.forcefield import (
    AMBER_TERM_NAMES,
    COULOMB_CONST,
    DEFAULT_COULOMB14_SCALE,
    DEFAULT_LJ14_SCALE,
    AmberBuffers,
    AmberSystem,
    _atan2_pos_f64,
    amber_batch_energy_forces,
    amber_batch_forces_autodiff,
    amber_energy_forces,
    amber_energy_forces_wp,
    amber_energy_wp,
    amber_forces_autodiff,
    make_amber_kernels,
)
from atoms.integrator import verlet_step1_wp, verlet_step2_wp
from atoms.oracle import amber_eval


def _eval_oracle(
    positions: np.ndarray | list[list[float]],
    system: AmberSystem,
    *,
    box: list[float] | None = None,
    rc: float | None = None,
) -> dict[str, Any]:
    pos_list = np.asarray(positions, dtype=np.float64).tolist()
    return amber_eval(
        pos_list,
        system.charges.tolist(),
        system.sigmas.tolist(),
        system.epsilons.tolist(),
        bonds=system.bonds,
        angles=system.angles,
        dihedrals=system.dihedrals,
        exclusions=system.exclusions,
        pairs14=system.pairs14,
        box=box,
        rc=rc,
        coulomb_const=system.coulomb_const,
        lj14_scale=system.lj14_scale,
        coulomb14_scale=system.coulomb14_scale,
    )


def _peptide_system() -> tuple[np.ndarray, AmberSystem]:
    positions = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.14, 0.02, -0.01],
            [0.24, 0.13, 0.04],
            [0.37, 0.11, 0.11],
            [0.45, 0.24, 0.15],
            [0.21, 0.21, -0.02],
        ],
        dtype=np.float64,
    )
    system = AmberSystem(
        charges=[-0.42, 0.60, -0.52, 0.14, -0.10, 0.30],
        sigmas=[0.34, 0.33, 0.32, 0.34, 0.30, 0.0],
        epsilons=[0.46, 0.36, 0.71, 0.45, 0.25, 0.0],
        bonds=[
            (0, 1, 0.152, 265265.6),
            (1, 2, 0.134, 410032.0),
            (2, 3, 0.145, 282001.6),
            (3, 4, 0.153, 259408.0),
            (2, 5, 0.101, 363171.2),
        ],
        angles=[
            (0, 1, 2, 2.035, 585.76),
            (1, 2, 3, 2.128, 418.40),
            (2, 3, 4, 1.946, 527.18),
            (1, 2, 5, 2.094, 418.40),
            (3, 2, 5, 2.067, 317.98),
        ],
        dihedrals=[
            (0, 1, 2, 3, 2, math.pi, 10.46),
            (0, 1, 2, 5, 2, math.pi, 10.46),
            (1, 2, 3, 4, 1, 0.0, 3.35),
            (1, 2, 3, 4, 3, 0.5, 1.25),
            (5, 2, 3, 4, 3, 0.0, 0.63),
        ],
        exclusions=[
            (0, 1),
            (1, 2),
            (2, 3),
            (3, 4),
            (2, 5),
            (0, 2),
            (1, 3),
            (2, 4),
            (1, 5),
            (3, 5),
        ],
        pairs14=[(0, 3), (0, 5), (1, 4), (4, 5)],
    )
    return positions, system


def _build_ala2_system() -> tuple[np.ndarray, AmberSystem, np.ndarray]:
    top = app.Topology()
    chain = top.addChain()
    ace = top.addResidue("ACE", chain)
    ala = top.addResidue("ALA", chain)
    nme = top.addResidue("NME", chain)

    elem_c = app.Element.getBySymbol("C")
    elem_h = app.Element.getBySymbol("H")
    elem_o = app.Element.getBySymbol("O")
    elem_n = app.Element.getBySymbol("N")

    atoms_map: dict[tuple[str, str], app.Atom] = {}
    for res, specs in (
        (
            "ACE",
            [
                ("CH3", elem_c),
                ("HH31", elem_h),
                ("HH32", elem_h),
                ("HH33", elem_h),
                ("C", elem_c),
                ("O", elem_o),
            ],
        ),
        (
            "ALA",
            [
                ("N", elem_n),
                ("H", elem_h),
                ("CA", elem_c),
                ("HA", elem_h),
                ("CB", elem_c),
                ("HB1", elem_h),
                ("HB2", elem_h),
                ("HB3", elem_h),
                ("C", elem_c),
                ("O", elem_o),
            ],
        ),
        (
            "NME",
            [
                ("N", elem_n),
                ("H", elem_h),
                ("C", elem_c),
                ("H1", elem_h),
                ("H2", elem_h),
                ("H3", elem_h),
            ],
        ),
    ):
        res_obj = {"ACE": ace, "ALA": ala, "NME": nme}[res]
        for name, elem in specs:
            atoms_map[(res, name)] = top.addAtom(name, elem, res_obj)

    bond_pairs = [
        (("ACE", "CH3"), ("ACE", "HH31")),
        (("ACE", "CH3"), ("ACE", "HH32")),
        (("ACE", "CH3"), ("ACE", "HH33")),
        (("ACE", "CH3"), ("ACE", "C")),
        (("ACE", "C"), ("ACE", "O")),
        (("ACE", "C"), ("ALA", "N")),
        (("ALA", "N"), ("ALA", "H")),
        (("ALA", "N"), ("ALA", "CA")),
        (("ALA", "CA"), ("ALA", "HA")),
        (("ALA", "CA"), ("ALA", "CB")),
        (("ALA", "CB"), ("ALA", "HB1")),
        (("ALA", "CB"), ("ALA", "HB2")),
        (("ALA", "CB"), ("ALA", "HB3")),
        (("ALA", "CA"), ("ALA", "C")),
        (("ALA", "C"), ("ALA", "O")),
        (("ALA", "C"), ("NME", "N")),
        (("NME", "N"), ("NME", "H")),
        (("NME", "N"), ("NME", "C")),
        (("NME", "C"), ("NME", "H1")),
        (("NME", "C"), ("NME", "H2")),
        (("NME", "C"), ("NME", "H3")),
    ]
    for a, b in bond_pairs:
        top.addBond(atoms_map[a], atoms_map[b])

    ff = app.ForceField("amber14/protein.ff14SB.xml")
    omm_sys = ff.createSystem(top, nonbondedMethod=app.NoCutoff, removeCMMotion=False)

    n_atoms = omm_sys.getNumParticles()
    masses = np.array(
        [omm_sys.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_atoms)],
        dtype=np.float64,
    )
    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for a, b in top.bonds():
        adj[a.index].append(b.index)
        adj[b.index].append(a.index)

    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    visited = {0}
    queue = [0]
    while queue:
        u = queue.pop(0)
        for k_idx, v in enumerate(adj[u]):
            if v not in visited:
                visited.add(v)
                theta = 0.9 * (v + 1)
                phi = 1.7 * (k_idx + 1) + 0.5 * v
                coords[v] = coords[u] + 0.14 * np.array(
                    [
                        math.sin(theta) * math.cos(phi),
                        math.sin(theta) * math.sin(phi),
                        math.cos(theta),
                    ]
                )
                queue.append(v)

    ctx = openmm.Context(
        omm_sys, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    ctx.setPositions(coords)
    openmm.LocalEnergyMinimizer.minimize(ctx, 1e-4, 500)
    pos = ctx.getState(getPositions=True).getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    pos = pos - np.mean(pos, axis=0, keepdims=True)
    pos = pos + np.random.default_rng(42).normal(0.0, 0.005, size=pos.shape)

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
                if qp.value_in_unit(unit.elementary_charge**2) == 0.0 and (
                    ep.value_in_unit(unit.kilojoule_per_mole) == 0.0
                ):
                    exclusions.append((i, j))
                else:
                    pairs14.append((i, j))

    system = AmberSystem(
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        exclusions=exclusions,
        pairs14=pairs14,
    )
    return pos, system, masses


def test_cuda_device_present() -> None:
    wp.init()
    assert wp.is_cuda_available()


# ---------------------------------------------------------------------------
# Group 1: Term-by-Term Differential Parity vs atoms-oracle (f64 & f32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("dtype", "atol"), [(np.float64, 1e-12), (np.float32, 1e-5)])
def test_amber_bonds_match_oracle_and_zero_distance(
    dtype: type[np.floating], atol: float
) -> None:
    pos = np.array([[0.1, -0.2, 0.3], [0.24, -0.15, 0.39], [0.41, -0.05, 0.25]], dtype=np.float64)
    sys = AmberSystem(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        bonds=[(0, 1, 0.15, 250000.0), (1, 2, 0.11, 180000.0)],
    )
    oracle = _eval_oracle(pos, sys)
    gpu = amber_energy_forces(pos, sys, dtype=dtype)
    rel = 1e-5 if dtype is np.float32 else 1e-12
    assert gpu.energy == pytest.approx(oracle["energy"], abs=atol, rel=rel)
    assert gpu.terms["bond"] == pytest.approx(oracle["terms"]["bond"], abs=atol, rel=rel)
    for k in AMBER_TERM_NAMES:
        if k != "bond":
            assert gpu.terms[k] == 0.0
    oracle_f = np.array(oracle["forces"], dtype=np.float64)
    if dtype is np.float64:
        assert np.allclose(gpu.forces, oracle_f, atol=atol, rtol=0.0)
    else:
        assert float(np.max(np.abs(gpu.forces - oracle_f)) / np.max(np.abs(oracle_f))) < 1e-5

    # Zero-distance bond guard (r == 0): retains E = 0.5 * k * r0^2 and zero forces.
    zero_pos = np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=np.float64)
    zero_sys = AmberSystem([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], bonds=[(0, 1, 0.15, 2000.0)])
    zero_oracle = _eval_oracle(zero_pos, zero_sys)
    zero_gpu = amber_energy_forces(zero_pos, zero_sys, dtype=dtype)
    assert zero_gpu.energy == pytest.approx(zero_oracle["energy"], abs=atol, rel=rel)
    assert np.all(zero_gpu.forces == 0.0)


@pytest.mark.parametrize(("dtype", "atol"), [(np.float64, 1e-12), (np.float32, 1e-5)])
@pytest.mark.parametrize(
    "rk",
    [
        [-0.04, 0.12, 0.05],
        [0.09, 0.11, -0.03],
        [-0.14, 1e-3, 0.0],
        [0.14, 0.0, 0.0],
        [-0.14, 0.0, 0.0],
        [0.0, 0.0, 0.0],
    ],
)
def test_amber_angles_match_oracle_including_collinear_and_zero_arm(
    dtype: type[np.floating],
    atol: float,
    rk: list[float],
) -> None:
    pos = np.array([[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], rk], dtype=np.float64)
    sys = AmberSystem(
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        angles=[(0, 1, 2, 1.911, 460.0)],
    )
    oracle = _eval_oracle(pos, sys)
    gpu = amber_energy_forces(pos, sys, dtype=dtype)
    rel = 1e-5 if dtype is np.float32 else 1e-12
    assert gpu.energy == pytest.approx(oracle["energy"], abs=atol, rel=rel)
    assert gpu.terms["angle"] == pytest.approx(oracle["terms"]["angle"], abs=atol, rel=rel)
    oracle_f = np.array(oracle["forces"], dtype=np.float64)
    assert np.all(np.isfinite(gpu.forces))
    if dtype is np.float64:
        assert np.allclose(gpu.forces, oracle_f, atol=1e-10, rtol=1e-11)
    else:
        max_f = float(np.max(np.abs(oracle_f)))
        if max_f > 0.0:
            assert float(np.max(np.abs(gpu.forces - oracle_f)) / max_f) < 1e-5
        else:
            assert np.allclose(gpu.forces, 0.0, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    "pos3",
    [
        [0.21, 0.09, 0.11],
        [0.21, 0.13, 0.0],
        [0.21, -0.13, 0.0],
        [0.21, -0.13, 1e-9],
        [0.30, 0.0, 0.0],  # Degenerate collinear b2 x b3 == 0
    ],
)
def test_amber_dihedrals_multiterm_and_special_angles_match_oracle(
    dtype: type[np.floating], pos3: list[float]
) -> None:
    pos = np.array([[0.0, 0.14, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], pos3], dtype=np.float64)
    sys = AmberSystem(
        [0.0] * 4,
        [0.0] * 4,
        [0.0] * 4,
        dihedrals=[
            (0, 1, 2, 3, 0, 0.4, 1.5),
            (0, 1, 2, 3, 1, 0.0, 2.3),
            (0, 1, 2, 3, 2, math.pi, 4.1),
            (0, 1, 2, 3, 3, 0.65, 3.2),
            (0, 1, 2, 3, 6, 1.2, 0.8),
        ],
    )
    oracle = _eval_oracle(pos, sys)
    gpu = amber_energy_forces(pos, sys, dtype=dtype)
    oracle_f = np.array(oracle["forces"], dtype=np.float64)
    if dtype is np.float64:
        assert gpu.energy == pytest.approx(oracle["energy"], abs=1e-12, rel=1e-12)
        assert gpu.terms["dihedral"] == pytest.approx(oracle["terms"]["dihedral"], abs=1e-12)
        assert np.allclose(gpu.forces, oracle_f, atol=1e-11, rtol=1e-12)
    else:
        assert gpu.energy == pytest.approx(oracle["energy"], abs=1e-5, rel=1e-5)
        max_f = float(np.max(np.abs(oracle_f)))
        if max_f > 0.0:
            assert float(np.max(np.abs(gpu.forces - oracle_f)) / max_f) < 1e-5
        else:
            assert np.allclose(gpu.forces, 0.0, atol=1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_amber_nonbonded_exclusions_14_eps0_and_empty_edge_cases(
    dtype: type[np.floating],
) -> None:
    pos = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.29, 0.05, -0.02],
            [0.61, -0.11, 0.08],
            [0.92, 0.18, -0.14],
            [0.44, 0.48, 0.22],
        ],
        dtype=np.float64,
    )
    sys = AmberSystem(
        charges=[-0.45, 0.35, -0.25, 0.55, -0.20],
        sigmas=[0.32, 0.28, 0.34, 0.30, 1.0],
        epsilons=[0.55, 0.30, 0.70, 0.40, 0.0],  # Atom 4 has eps=0 like TIP3P/SPC/E H
        exclusions=[(1, 0), (0, 1), (1, 2), (2, 3), (0, 2)],
        pairs14=[(3, 0), (0, 3), (1, 4), (0, 1)],  # (0, 1) overridden by exclusion
    )
    oracle = _eval_oracle(pos, sys)
    gpu = amber_energy_forces(pos, sys, dtype=dtype)
    oracle_f = np.array(oracle["forces"], dtype=np.float64)

    if dtype is np.float64:
        assert gpu.energy == pytest.approx(oracle["energy"], abs=1e-12, rel=1e-12)
        for k in AMBER_TERM_NAMES:
            assert gpu.terms[k] == pytest.approx(oracle["terms"][k], abs=1e-12, rel=1e-12)
        assert np.allclose(gpu.forces, oracle_f, atol=1e-12, rtol=1e-12)
    else:
        assert gpu.energy == pytest.approx(oracle["energy"], abs=1e-5, rel=1e-5)
        assert float(np.max(np.abs(gpu.forces - oracle_f)) / np.max(np.abs(oracle_f))) < 1e-5

    # N=0 and N=1 edge cases.
    empty_sys = AmberSystem([], [], [])
    empty_res = amber_energy_forces([], empty_sys, dtype=dtype)
    assert empty_res.energy == 0.0
    assert empty_res.forces.shape == (0, 3)

    single_sys = AmberSystem([0.5], [0.3], [0.2])
    single_res = amber_energy_forces([[1.0, 2.0, 3.0]], single_sys, dtype=dtype)
    assert single_res.energy == 0.0
    assert np.all(single_res.forces == 0.0)


def test_amber_pbc_bonded_open_and_cutoff14_false_match_oracle() -> None:
    box = [3.0, 3.2, 3.5]
    rc = 1.25
    # Bond (0, 1) spans across box edge (no PBC wrapping); (0, 2) 1-4 pair is > rc=0.25
    # when cutoff14=False is tested below; (0, 4) regular pair lies beyond rc=1.25.
    pos = np.array(
        [
            [0.10, 0.15, 0.20],
            [2.85, 0.15, 0.20],
            [2.65, 0.15, 0.20],
            [0.10, 2.80, 0.20],
            [2.65, 0.15, 2.90],
        ],
        dtype=np.float64,
    )
    sys = AmberSystem(
        charges=[0.60, -0.35, -0.40, 0.50, -0.35],
        sigmas=[0.32, 0.28, 0.34, 0.30, 0.29],
        epsilons=[0.50, 0.35, 0.65, 0.45, 0.40],
        bonds=[(0, 1, 2.70, 5000.0)],
        angles=[(0, 1, 2, 1.5, 400.0)],
        exclusions=[(0, 1)],
        pairs14=[(0, 2)],
    )

    for test_rc in (rc, 0.25):
        oracle = _eval_oracle(pos, sys, box=box, rc=test_rc)
        gpu = amber_energy_forces(pos, sys, box=box, rc=test_rc, dtype=np.float64)
        assert gpu.energy == pytest.approx(oracle["energy"], abs=1e-11, rel=1e-12)
        for k in AMBER_TERM_NAMES:
            assert gpu.terms[k] == pytest.approx(oracle["terms"][k], abs=1e-11, rel=1e-12)
        assert np.allclose(gpu.forces, oracle["forces"], atol=1e-11, rtol=1e-12)

    # Non-periodic cutoff (box=None, rc=0.70) and exact r == rc inclusive boundary.
    nc_oracle = _eval_oracle(pos, sys, box=None, rc=0.70)
    nc_gpu = amber_energy_forces(pos, sys, box=None, rc=0.70, dtype=np.float64)
    assert nc_gpu.energy == pytest.approx(nc_oracle["energy"], abs=1e-11, rel=1e-12)
    assert np.allclose(nc_gpu.forces, nc_oracle["forces"], atol=1e-11, rtol=1e-12)

    pair_sys = AmberSystem([0.5, -0.5], [0.3, 0.3], [0.4, 0.4])
    at_rc = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    beyond_rc = np.array([[0.0, 0.0, 0.0], [1.0 + 1e-9, 0.0, 0.0]], dtype=np.float64)
    assert amber_energy_forces(at_rc, pair_sys, box=[5.0, 5.0, 5.0], rc=1.0).energy != 0.0
    assert amber_energy_forces(beyond_rc, pair_sys, box=[5.0, 5.0, 5.0], rc=1.0).energy == 0.0


# ---------------------------------------------------------------------------
# Group 2: wp.Tape Autodiff Parity & Zero-NaN Degenerate Guards
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("box", "rc"),
    [(None, None), ([4.0, 4.0, 4.0], 1.5)],
)
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_amber_autodiff_matches_analytical_and_oracle(
    box: list[float] | None,
    rc: float | None,
    dtype: type[np.floating],
) -> None:
    pos, sys = _peptide_system()
    oracle = _eval_oracle(pos, sys, box=box, rc=rc)
    ana = amber_energy_forces(pos, sys, box=box, rc=rc, dtype=dtype)
    ad1 = amber_forces_autodiff(pos, sys, box=box, rc=rc, dtype=dtype)
    ad2 = amber_forces_autodiff(pos, sys, box=box, rc=rc, dtype=dtype)

    if dtype is np.float64:
        assert ad1.energy == pytest.approx(oracle["energy"], abs=1e-10, rel=1e-10)
        for k in AMBER_TERM_NAMES:
            assert ad1.terms[k] == pytest.approx(ana.terms[k], abs=1e-12, rel=1e-12)
        assert np.allclose(ad1.forces, ana.forces, atol=1e-10, rtol=1e-10)
        assert np.allclose(ad1.forces, oracle["forces"], atol=1e-10, rtol=1e-10)
        assert np.array_equal(ad1.forces, ad2.forces)
    else:
        assert ad1.energy == pytest.approx(oracle["energy"], abs=1e-4, rel=1e-4)
        oracle_f = np.array(oracle["forces"], dtype=np.float64)
        assert float(np.max(np.abs(ad1.forces - oracle_f)) / np.max(np.abs(oracle_f))) < 1e-4
        assert np.allclose(ad1.forces, ad2.forces, atol=1e-6, rtol=0.0)


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_amber_autodiff_degenerate_geometries_produce_zero_nans(
    dtype: type[np.floating],
) -> None:
    # 1) Coincident bond & nonbonded pair (r == 0)
    coinc_pos = np.array([[0.2, -0.1, 0.3], [0.2, -0.1, 0.3]], dtype=np.float64)
    coinc_sys = AmberSystem(
        [0.4, -0.4],
        [0.3, 0.3],
        [0.5, 0.5],
        bonds=[(0, 1, 0.15, 1000.0)],
    )
    ad_coinc = amber_forces_autodiff(coinc_pos, coinc_sys, dtype=dtype)
    assert math.isfinite(ad_coinc.energy)
    assert np.all(np.isfinite(ad_coinc.forces))
    assert np.all(ad_coinc.forces == 0.0)

    # 2) Collinear angles (theta = 0 and theta = pi) and zero-arm angle
    for rk in ([0.14, 0.0, 0.0], [-0.14, 0.0, 0.0], [0.0, 0.0, 0.0]):
        ang_pos = np.array([[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], rk], dtype=np.float64)
        ang_sys = AmberSystem([0.0] * 3, [0.0] * 3, [0.0] * 3, angles=[(0, 1, 2, 1.9, 400.0)])
        ad_ang = amber_forces_autodiff(ang_pos, ang_sys, dtype=dtype)
        assert math.isfinite(ad_ang.energy)
        assert np.all(np.isfinite(ad_ang.forces))
        assert np.all(ad_ang.forces == 0.0)

    # 3) Degenerate dihedral (b1 || b2 -> ||m|| == 0)
    dih_pos = np.array(
        [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.25, 0.0, 0.0], [0.35, 0.1, 0.0]],
        dtype=np.float64,
    )
    dih_sys = AmberSystem([0.0] * 4, [0.0] * 4, [0.0] * 4, dihedrals=[(0, 1, 2, 3, 2, 0.5, 4.0)])
    ad_dih = amber_forces_autodiff(dih_pos, dih_sys, dtype=dtype)
    assert ad_dih.energy == 0.0
    assert np.all(np.isfinite(ad_dih.forces))
    assert np.all(ad_dih.forces == 0.0)

    # 4) Empty N=0 and single N=1
    assert amber_forces_autodiff([], AmberSystem([], [], []), dtype=dtype).energy == 0.0
    ad_one = amber_forces_autodiff([[1.0, 2.0, 3.0]], AmberSystem([0.5], [0.3], [0.2]), dtype=dtype)
    assert ad_one.energy == 0.0
    assert np.all(ad_one.forces == 0.0)


# ---------------------------------------------------------------------------
# Group 3: Physics Symmetries & Conservation
# ---------------------------------------------------------------------------


def test_amber_se3_invariance_so3_equivariance_and_newton3() -> None:
    pos, sys = _peptide_system()
    base = amber_energy_forces(pos, sys, dtype=np.float64)
    assert np.linalg.norm(np.sum(base.forces, axis=0)) < 1e-11

    pbc = amber_energy_forces(pos, sys, box=[4.0, 4.0, 4.0], rc=1.5, dtype=np.float64)
    assert np.linalg.norm(np.sum(pbc.forces, axis=0)) < 1e-11

    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    moved_pos = pos @ q_mat.T + np.array([3.7, -5.2, 9.1])
    moved = amber_energy_forces(moved_pos, sys, dtype=np.float64)

    assert moved.energy == pytest.approx(base.energy, abs=1e-11, rel=1e-12)
    for k in AMBER_TERM_NAMES:
        assert moved.terms[k] == pytest.approx(base.terms[k], abs=1e-11, rel=1e-12)
    assert np.allclose(moved.forces, base.forces @ q_mat.T, atol=1e-11, rtol=1e-12)


# ---------------------------------------------------------------------------
# Group 4: Batched 1,024x Ala2 Parity, Heterogeneous Systems & CUDA Graph
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_amber_batched_1024x_ala2_matches_single_and_oracle(dtype: type[np.floating]) -> None:
    base_pos, ala2_sys, _ = _build_ala2_system()
    n_rep = 1024
    rng = np.random.default_rng(1234)
    batch_pos = np.empty((n_rep, ala2_sys.n_atoms, 3), dtype=np.float64)
    for b in range(n_rep):
        q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        if np.linalg.det(q_mat) < 0:
            q_mat[:, 0] *= -1.0
        shift = rng.uniform(-5.0, 5.0, size=(1, 3))
        jitter = rng.normal(0.0, 0.008, size=base_pos.shape)
        batch_pos[b] = (base_pos + jitter) @ q_mat.T + shift

    bufs = AmberBuffers.from_replicas(ala2_sys, n_rep, dtype=dtype, device="cuda:0")
    assert bufs.n_atoms == 22528
    res = amber_batch_energy_forces(batch_pos, bufs)
    assert res.energies.shape == (n_rep,)
    assert res.forces.shape == (n_rep, ala2_sys.n_atoms, 3)

    single_bufs = AmberBuffers.from_system(ala2_sys, dtype=dtype, device="cuda:0")
    spot_indices = (0, 1, 17, 511, 1023)
    for b in spot_indices:
        eval_pos = batch_pos[b] if dtype is np.float64 else batch_pos[b].astype(np.float32)
        single = amber_energy_forces(eval_pos, ala2_sys, dtype=dtype, buffers=single_bufs)
        oracle = _eval_oracle(np.asarray(eval_pos, dtype=np.float64), ala2_sys)
        oracle_f = np.array(oracle["forces"], dtype=np.float64)
        if dtype is np.float64:
            assert res.energies[b] == pytest.approx(single.energy, abs=1e-10, rel=1e-10)
            assert res.energies[b] == pytest.approx(oracle["energy"], abs=1e-10, rel=1e-10)
            for k in AMBER_TERM_NAMES:
                assert res.terms[k][b] == pytest.approx(single.terms[k], abs=1e-10, rel=1e-10)
            assert np.allclose(res.forces[b], single.forces, atol=1e-10, rtol=1e-10)
            assert np.allclose(res.forces[b], oracle_f, atol=1e-10, rtol=1e-10)
        else:
            assert res.energies[b] == pytest.approx(single.energy, abs=1e-5, rel=1e-5)
            assert res.energies[b] == pytest.approx(oracle["energy"], abs=1e-4, rel=1e-5)
            assert np.allclose(res.forces[b], single.forces, atol=1e-5, rtol=1e-5)
            assert float(np.max(np.abs(res.forces[b] - oracle_f)) / np.max(np.abs(oracle_f))) < 1e-5


def test_amber_batched_autodiff_and_heterogeneous_systems() -> None:
    pos_pep, sys_pep = _peptide_system()
    pos_ala2, sys_ala2, _ = _build_ala2_system()
    sys_empty = AmberSystem([], [], [])
    sys_single = AmberSystem([0.5], [0.3], [0.2])

    bufs = AmberBuffers.from_systems(
        [sys_pep, sys_empty, sys_ala2, sys_single],
        dtype=np.float64,
        device="cuda:0",
        requires_grad=True,
    )
    flat_pos = np.vstack([pos_pep, pos_ala2, np.array([[1.0, 2.0, 3.0]])])
    ana = amber_batch_energy_forces(flat_pos, bufs)
    ad = amber_batch_forces_autodiff(flat_pos, bufs)

    ref_pep = amber_energy_forces(pos_pep, sys_pep, dtype=np.float64)
    ref_ala = amber_energy_forces(pos_ala2, sys_ala2, dtype=np.float64)
    assert ana.energies[0] == pytest.approx(ref_pep.energy, abs=1e-12)
    assert ana.energies[1] == 0.0
    assert ana.energies[2] == pytest.approx(ref_ala.energy, abs=1e-12)
    assert ana.energies[3] == 0.0

    assert np.allclose(ad.energies, ana.energies, atol=1e-12, rtol=1e-12)
    assert np.allclose(ad.forces, ana.forces, atol=1e-10, rtol=1e-10)


def test_amber_1024x_ala2_cuda_graph_verlet_matches_eager() -> None:
    base_pos, ala2_sys, masses = _build_ala2_system()
    n_rep = 1024
    n_atoms = ala2_sys.n_atoms
    rng = np.random.default_rng(99)
    pos0 = np.tile(base_pos, (n_rep, 1, 1)) + rng.normal(0.0, 0.002, size=(n_rep, n_atoms, 3))
    vel0 = rng.normal(0.0, 0.1, size=(n_rep, n_atoms, 3))
    pos_flat = pos0.reshape(-1, 3).astype(np.float32)
    vel_flat = vel0.reshape(-1, 3).astype(np.float32)
    masses_flat = np.tile(masses, n_rep).astype(np.float32)

    dt = 0.002
    n_steps = 5

    # Eager reference trajectory.
    bufs_e = AmberBuffers.from_replicas(ala2_sys, n_rep, dtype=np.float32, device="cuda:0")
    pos_e = wp.array(pos_flat, dtype=wp.vec3f, device="cuda:0")
    vel_e = wp.array(vel_flat, dtype=wp.vec3f, device="cuda:0")
    masses_e = wp.array(masses_flat, dtype=wp.float32, device="cuda:0")
    amber_energy_forces_wp(pos_e, bufs_e, compute_energy=False)
    for _ in range(n_steps):
        verlet_step1_wp(pos_e, vel_e, bufs_e.forces, masses_e, dt)
        amber_energy_forces_wp(pos_e, bufs_e, compute_energy=False)
        verlet_step2_wp(vel_e, bufs_e.forces, masses_e, dt)

    # CUDA graph captured trajectory.
    bufs_g = AmberBuffers.from_replicas(ala2_sys, n_rep, dtype=np.float32, device="cuda:0")
    pos_g = wp.array(pos_flat, dtype=wp.vec3f, device="cuda:0")
    vel_g = wp.array(vel_flat, dtype=wp.vec3f, device="cuda:0")
    masses_g = wp.array(masses_flat, dtype=wp.float32, device="cuda:0")
    amber_energy_forces_wp(pos_g, bufs_g, compute_energy=False)
    with wp.ScopedCapture() as cap:
        verlet_step1_wp(pos_g, vel_g, bufs_g.forces, masses_g, dt)
        amber_energy_forces_wp(pos_g, bufs_g, compute_energy=False)
        verlet_step2_wp(vel_g, bufs_g.forces, masses_g, dt)
    for _ in range(n_steps):
        wp.capture_launch(cap.graph)
    wp.synchronize()

    f_g = bufs_g.forces.numpy()
    f_e = bufs_e.forces.numpy()
    assert np.allclose(pos_g.numpy(), pos_e.numpy(), atol=1e-6, rtol=1e-6)
    assert np.allclose(vel_g.numpy(), vel_e.numpy(), atol=1e-4, rtol=1e-5)
    assert float(np.max(np.abs(f_g - f_e)) / np.max(np.abs(f_e))) < 1e-5


# ---------------------------------------------------------------------------
# Group 5: Buffer Reuse & Strict Input Validation
# ---------------------------------------------------------------------------


def test_amber_buffer_reuse_and_validation_errors() -> None:
    pos, sys = _peptide_system()
    bufs = AmberBuffers.from_system(sys, dtype=np.float64, device="cuda:0")
    r1 = amber_energy_forces(pos, sys, buffers=bufs)
    pos2 = pos * 1.03 + np.array([0.1, -0.05, 0.02])
    r2 = amber_energy_forces(pos2, sys, buffers=bufs)
    r2_fresh = amber_energy_forces(pos2, sys)
    assert r2.energy != r1.energy
    assert r2.energy == pytest.approx(r2_fresh.energy, abs=1e-13)
    assert np.allclose(r2.forces, r2_fresh.forces, atol=1e-13, rtol=0.0)

    ad1 = amber_forces_autodiff(pos, sys, buffers=bufs)
    ad2 = amber_forces_autodiff(pos2, sys, buffers=bufs)
    assert ad1.energy == pytest.approx(r1.energy, abs=1e-12)
    assert ad2.energy == pytest.approx(r2_fresh.energy, abs=1e-12)
    assert np.allclose(ad2.forces, r2_fresh.forces, atol=1e-10, rtol=1e-10)

    # AmberSystem validation errors.
    with pytest.raises(ValueError, match="equal length"):
        AmberSystem([0.1, 0.2], [0.3], [0.2, 0.2])
    with pytest.raises(ValueError, match="sigmas"):
        AmberSystem([0.0, 0.0], [0.3, -0.1], [0.2, 0.2])
    with pytest.raises(ValueError, match="epsilons"):
        AmberSystem([0.0, 0.0], [0.3, 0.3], [-0.1, 0.2])
    with pytest.raises(ValueError, match="coulomb_const"):
        AmberSystem([0.0], [0.3], [0.2], coulomb_const=-1.0)
    with pytest.raises(ValueError, match="lj14_scale"):
        AmberSystem([0.0], [0.3], [0.2], lj14_scale=-0.1)
    with pytest.raises(ValueError, match="coulomb14_scale"):
        AmberSystem([0.0], [0.3], [0.2], coulomb14_scale=-0.1)
    with pytest.raises(ValueError, match="out of bounds"):
        AmberSystem([0.0, 0.0], [0.3, 0.3], [0.2, 0.2], bonds=[(0, 2, 0.15, 100.0)])
    with pytest.raises(ValueError, match="multiplicity"):
        AmberSystem([0.0] * 4, [0.3] * 4, [0.2] * 4, dihedrals=[(0, 1, 2, 3, -1, 0.0, 1.0)])
    with pytest.raises(TypeError, match="boolean"):
        AmberSystem([0.0, 0.0], [0.3, 0.3], [0.2, 0.2], bonds=[(True, 1, 0.15, 100.0)])
    with pytest.raises(ValueError, match="length 4"):
        AmberSystem([0.0, 0.0], [0.3, 0.3], [0.2, 0.2], bonds=[(0, 1, 0.15)])

    # Runtime launcher validation errors.
    with pytest.raises(ValueError, match="box"):
        amber_energy_forces(pos, sys, box=[3.0, 0.0, 3.0])
    with pytest.raises(ValueError, match="rc"):
        amber_energy_forces(pos, sys, rc=0.0)
    with pytest.raises(ValueError, match="finite"):
        amber_energy_forces(np.full_like(pos, float("nan")), sys)
    with pytest.raises(ValueError, match="dtype"):
        amber_energy_forces(pos, sys, dtype=np.float16)
    with pytest.raises(ValueError, match="atoms"):
        amber_energy_forces(pos[:2], sys)
    with pytest.raises(ValueError, match="constants"):
        AmberBuffers.from_systems([sys, AmberSystem([0.0], [0.3], [0.2], lj14_scale=1.0)])

    assert COULOMB_CONST == 138.935457644381984
    assert DEFAULT_LJ14_SCALE == 0.5
    assert DEFAULT_COULOMB14_SCALE == 1.0 / 1.2


# ---------------------------------------------------------------------------
# Group 6: Numerical Edge Regressions & Launcher Validation/CPU Paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("dtype", "r_tiny"), [(np.float64, 1e-150), (np.float32, 1e-17)])
def test_amber_nonbonded_pair14_and_bond_ultra_small_r_no_nan(
    dtype: type[np.floating], r_tiny: float
) -> None:
    pos = np.array([[0.0, 0.0, 0.0], [r_tiny, 0.0, 0.0]], dtype=dtype)

    # 1) q == 0, eps == 0 with r * r2 underflow -> exact 0.0 (nonbonded and pair14).
    for pairs14 in ((), ((0, 1),)):
        zero_sys = AmberSystem([0.0, 0.0], [0.0, 0.0], [0.0, 0.0], pairs14=pairs14)
        ana = amber_energy_forces(pos, zero_sys, dtype=dtype)
        ad = amber_forces_autodiff(pos, zero_sys, dtype=dtype)
        assert ana.energy == 0.0
        assert ad.energy == 0.0
        assert np.all(ana.forces == 0.0)
        assert np.all(ad.forces == 0.0)

    # 2) q != 0, eps == 0 with r * r2 underflow -> finite Coulomb force along x, 0.0 on y/z.
    for pairs14, scale in (((), 1.0), (((0, 1),), DEFAULT_COULOMB14_SCALE)):
        q_sys = AmberSystem([0.5, -0.5], [0.0, 0.0], [0.0, 0.0], pairs14=pairs14)
        q_res = amber_energy_forces(pos, q_sys, dtype=dtype)
        assert math.isfinite(q_res.energy)
        assert np.all(np.isfinite(q_res.forces))
        expected_fx = COULOMB_CONST * scale * 0.25 / (r_tiny * r_tiny)
        assert q_res.forces[0, 0] == pytest.approx(expected_fx, rel=1e-5)
        assert np.all(q_res.forces[:, 1:] == 0.0)

    # 3) eps > 0 at ultra-small r -> never emits NaN (orthogonal force components stay 0.0).
    lj_sys = AmberSystem([0.0, 0.0], [0.3, 0.3], [0.5, 0.5])
    lj_res = amber_energy_forces(pos, lj_sys, dtype=dtype)
    assert not math.isnan(lj_res.energy)
    assert not np.any(np.isnan(lj_res.forces))
    assert np.all(lj_res.forces[:, 1:] == 0.0)

    # 4) bond_kernel at ultra-small r -> finite force -k * r0 along -x.
    bond_sys = AmberSystem(
        [0.0, 0.0],
        [0.0, 0.0],
        [0.0, 0.0],
        bonds=[(0, 1, 0.15, 250000.0)],
        exclusions=[(0, 1)],
    )
    b_res = amber_energy_forces(pos, bond_sys, dtype=dtype)
    assert b_res.energy == pytest.approx(0.5 * 250000.0 * 0.15 * 0.15, rel=1e-6)
    assert np.all(np.isfinite(b_res.forces))
    assert b_res.forces[0, 0] == pytest.approx(-250000.0 * 0.15, rel=1e-5)


def test_amber_dihedral_subnormal_plane_normals_no_nan_or_inf() -> None:
    dih_sys = AmberSystem(
        [0.0] * 4,
        [0.0] * 4,
        [0.0] * 4,
        dihedrals=[(0, 1, 2, 3, 2, 0.7, 5.0)],
        exclusions=[(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)],
    )
    cases = [
        (
            np.float32,
            np.array(
                [[0.0, 1e-19, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.15, 0.14, 1e-19]],
                dtype=np.float32,
            ),
        ),
        (
            np.float64,
            np.array(
                [[0.0, 1e-150, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.15, 0.14, 1e-150]],
                dtype=np.float64,
            ),
        ),
        (
            np.float32,
            np.array(
                [[0.0, 0.14, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.21, -0.13, 0.0]],
                dtype=np.float32,
            )
            * np.float32(1e-19),
        ),
        (
            np.float64,
            np.array(
                [[0.0, 0.14, 0.0], [0.0, 0.0, 0.0], [0.15, 0.0, 0.0], [0.21, -0.13, 0.0]],
                dtype=np.float64,
            )
            * 1e-150,
        ),
    ]
    for dtype, pos in cases:
        ana = amber_energy_forces(pos, dih_sys, dtype=dtype)
        ad = amber_forces_autodiff(pos, dih_sys, dtype=dtype)
        assert ana.energy == 0.0
        assert ad.energy == 0.0
        assert np.all(np.isfinite(ana.forces)) and np.all(ana.forces == 0.0)
        assert np.all(np.isfinite(ad.forces)) and np.all(ad.forces == 0.0)


@pytest.mark.parametrize("theta", [math.pi - 1e-4, 1e-4])
def test_amber_angle_f32_near_collinear_triple_cross_accuracy(theta: float) -> None:
    ang_sys = AmberSystem([0.0] * 3, [0.0] * 3, [0.0] * 3, angles=[(0, 1, 2, 1.9, 500.0)])
    base = np.array(
        [[0.15, 0.0, 0.0], [0.0, 0.0, 0.0], [0.14 * math.cos(theta), 0.14 * math.sin(theta), 0.0]],
        dtype=np.float64,
    )
    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    rotated = base @ q_mat.T + np.array([1.3, -2.1, 0.7])

    for pos_in in (base, rotated):
        pos32 = pos_in.astype(np.float32)
        ana32 = amber_energy_forces(pos32, ang_sys, dtype=np.float32)
        exact64 = amber_forces_autodiff(pos32.astype(np.float64), ang_sys, dtype=np.float64)
        rel_err = float(np.max(np.abs(ana32.forces - exact64.forces)) / np.max(np.abs(exact64.forces)))
        assert rel_err < 1e-5
    # Axis-aligned axial component must remain near 0 without spurious cancellation spike.
    aligned_f = amber_energy_forces(base.astype(np.float32), ang_sys, dtype=np.float32).forces
    assert abs(float(aligned_f[0, 0])) < 1e-4


def test_amber_wp_launchers_length_and_device_validation() -> None:
    wp.init()
    pos, sys = _peptide_system()
    bufs = AmberBuffers.from_system(sys, dtype=np.float64, device="cuda:0")
    pos_cuda = wp.array(pos, dtype=wp.vec3d, device="cuda:0")
    pos_cpu = wp.array(pos, dtype=wp.vec3d, device="cpu")

    # Length and dtype mismatches on amber_energy_forces_wp and amber_energy_wp.
    with pytest.raises(ValueError, match="dtype"):
        amber_energy_forces_wp(wp.array(pos.astype(np.float32), dtype=wp.vec3f, device="cuda:0"), bufs)
    with pytest.raises(ValueError, match="pos_wp length"):
        amber_energy_forces_wp(wp.zeros(sys.n_atoms - 1, dtype=wp.vec3d, device="cuda:0"), bufs)
    with pytest.raises(ValueError, match="forces_wp length"):
        amber_energy_forces_wp(
            pos_cuda, bufs, forces_wp=wp.zeros(sys.n_atoms + 1, dtype=wp.vec3d, device="cuda:0")
        )
    with pytest.raises(ValueError, match="energy_wp length"):
        amber_energy_forces_wp(
            pos_cuda, bufs, energy_wp=wp.zeros(2, dtype=wp.float64, device="cuda:0")
        )
    with pytest.raises(ValueError, match="term_energies_wp length"):
        amber_energy_forces_wp(
            pos_cuda, bufs, term_energies_wp=wp.zeros(6, dtype=wp.float64, device="cuda:0")
        )
    with pytest.raises(ValueError, match="pos_wp length"):
        amber_energy_wp(wp.zeros(sys.n_atoms - 1, dtype=wp.vec3d, device="cuda:0"), bufs)
    with pytest.raises(ValueError, match="energy_wp length"):
        amber_energy_wp(pos_cuda, bufs, energy_wp=wp.zeros(2, dtype=wp.float64, device="cuda:0"))
    with pytest.raises(ValueError, match="term_energies_wp length"):
        amber_energy_wp(
            pos_cuda, bufs, term_energies_wp=wp.zeros(6, dtype=wp.float64, device="cuda:0")
        )

    # Cross-device mismatches (cpu vs cuda:0).
    with pytest.raises(ValueError, match="pos_wp device"):
        amber_energy_forces_wp(pos_cpu, bufs)
    with pytest.raises(ValueError, match="requested device"):
        amber_energy_forces_wp(pos_cuda, bufs, device="cpu")
    with pytest.raises(ValueError, match="forces_wp device"):
        amber_energy_forces_wp(
            pos_cuda, bufs, forces_wp=wp.zeros(sys.n_atoms, dtype=wp.vec3d, device="cpu")
        )
    with pytest.raises(ValueError, match="energy_wp device"):
        amber_energy_forces_wp(
            pos_cuda, bufs, energy_wp=wp.zeros(1, dtype=wp.float64, device="cpu")
        )
    with pytest.raises(ValueError, match="term_energies_wp device"):
        amber_energy_forces_wp(
            pos_cuda, bufs, term_energies_wp=wp.zeros(7, dtype=wp.float64, device="cpu")
        )
    with pytest.raises(ValueError, match="pos_wp device"):
        amber_energy_wp(pos_cpu, bufs)
    with pytest.raises(ValueError, match="requested device"):
        amber_energy_wp(pos_cuda, bufs, device="cpu")
    with pytest.raises(ValueError, match="energy_wp device"):
        amber_energy_wp(pos_cuda, bufs, energy_wp=wp.zeros(1, dtype=wp.float64, device="cpu"))
    with pytest.raises(ValueError, match="term_energies_wp device"):
        amber_energy_wp(
            pos_cuda, bufs, term_energies_wp=wp.zeros(7, dtype=wp.float64, device="cpu")
        )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_amber_cpu_device_execution_matches_gpu(dtype: type[np.floating]) -> None:
    pos, sys = _peptide_system()
    box = [4.0, 4.0, 4.0]
    rc = 1.5
    atol = 1e-12 if dtype is np.float64 else 1e-5
    ad_atol = 1e-10 if dtype is np.float64 else 1e-5

    gpu = amber_energy_forces(pos, sys, box=box, rc=rc, dtype=dtype, device="cuda:0")
    cpu = amber_energy_forces(pos, sys, box=box, rc=rc, dtype=dtype, device="cpu")
    cpu_ad = amber_forces_autodiff(pos, sys, box=box, rc=rc, dtype=dtype, device="cpu")

    assert cpu.energy == pytest.approx(gpu.energy, abs=atol, rel=atol)
    for k in AMBER_TERM_NAMES:
        assert cpu.terms[k] == pytest.approx(gpu.terms[k], abs=atol, rel=atol)
    if dtype is np.float64:
        assert np.allclose(cpu.forces, gpu.forces, atol=atol, rtol=atol)
        assert np.allclose(cpu_ad.forces, cpu.forces, atol=ad_atol, rtol=ad_atol)
    else:
        max_f = float(np.max(np.abs(gpu.forces)))
        assert float(np.max(np.abs(cpu.forces - gpu.forces)) / max_f) < 1e-5
        assert float(np.max(np.abs(cpu_ad.forces - cpu.forces)) / max_f) < 1e-5
    assert cpu_ad.energy == pytest.approx(cpu.energy, abs=ad_atol, rel=ad_atol)

    cpu_bufs = AmberBuffers.from_replicas(sys, 3, dtype=dtype, device="cpu", requires_grad=True)
    b_pos = np.tile(pos, (3, 1, 1))
    b_ana = amber_batch_energy_forces(b_pos, cpu_bufs, box=box, rc=rc)
    b_ad = amber_batch_forces_autodiff(b_pos, cpu_bufs, box=box, rc=rc)
    assert np.allclose(b_ana.energies, cpu.energy, atol=atol, rtol=atol)
    if dtype is np.float64:
        assert np.allclose(b_ad.forces, b_ana.forces, atol=ad_atol, rtol=ad_atol)
    else:
        max_bf = float(np.max(np.abs(b_ana.forces)))
        assert float(np.max(np.abs(b_ad.forces - b_ana.forces)) / max_bf) < 1e-5


def test_amber_f64_atan2_pos_ulp_and_autodiff_parity() -> None:
    wp.init()
    make_amber_kernels(wp.float64, wp.vec3d, "f64")

    @wp.kernel(module="atoms_amber_f64")
    def _eval_atan2_pos(
        ys: wp.array(dtype=wp.float64),
        xs: wp.array(dtype=wp.float64),
        out: wp.array(dtype=wp.float64),
    ):
        tid = wp.tid()
        out[tid] = _atan2_pos_f64(ys[tid], xs[tid])

    thetas = np.linspace(0.0, math.pi, 4096)
    ys = np.sin(thetas)
    ys[0] = 0.0
    ys[-1] = 0.0
    xs = np.cos(thetas)

    edge_pairs = [
        (0.0, 1.0),
        (0.0, -1.0),
        (0.0, 0.0),
        (1.0, 0.0),
        (1.0, 1.0),
        (1.0, -1.0),
        (1e-200, 1.0),
        (1.0, 1e-200),
        (0.3e-200, 0.9e-200),
        (0.9e200, -0.3e200),
    ]
    all_y = np.concatenate([ys, np.array([p[0] for p in edge_pairs], dtype=np.float64)])
    all_x = np.concatenate([xs, np.array([p[1] for p in edge_pairs], dtype=np.float64)])

    y_wp = wp.array(all_y, dtype=wp.float64, device="cuda:0")
    x_wp = wp.array(all_x, dtype=wp.float64, device="cuda:0")
    out_wp = wp.zeros(len(all_y), dtype=wp.float64, device="cuda:0")
    wp.launch(_eval_atan2_pos, dim=len(all_y), inputs=[y_wp, x_wp, out_wp], device="cuda:0")
    got = out_wp.numpy()

    for idx, (yy, xx) in enumerate(zip(all_y, all_x, strict=True)):
        ref = math.atan2(float(yy), float(xx))
        if ref == 0.0:
            assert got[idx] == 0.0
        else:
            assert abs(float(got[idx]) - ref) / math.ulp(ref) <= 1.0

    # Verify wp.Tape autodiff through _atan2_pos_f64 on unit-circle samples (non-zero r2).
    y_ad = wp.array(ys[1:-1], dtype=wp.float64, device="cuda:0", requires_grad=True)
    x_ad = wp.array(xs[1:-1], dtype=wp.float64, device="cuda:0", requires_grad=True)
    out_ad = wp.zeros(len(ys) - 2, dtype=wp.float64, device="cuda:0", requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(_eval_atan2_pos, dim=len(ys) - 2, inputs=[y_ad, x_ad, out_ad], device="cuda:0")
    tape.backward(grads={out_ad: wp.ones(len(ys) - 2, dtype=wp.float64, device="cuda:0")})
    assert np.allclose(y_ad.grad.numpy(), xs[1:-1], rtol=1e-14, atol=1e-14)
    assert np.allclose(x_ad.grad.numpy(), -ys[1:-1], rtol=1e-14, atol=1e-14)


def test_amber_f64_equilibrium_cancelled_bond_angle_matches_oracle() -> None:
    # Stiff equilibrium-cancelled geometry where FMA contraction and 2-ULP atan2 break 1e-12 parity.
    pos = np.array(
        [
            [0.1520001, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.145 * math.cos(2.094395), 0.145 * math.sin(2.094395), 0.0],
            [0.152 * math.cos(1.91), 0.152 * math.sin(1.91), 0.08],
        ],
        dtype=np.float64,
    )
    sys = AmberSystem(
        charges=[0.0] * 4,
        sigmas=[0.0] * 4,
        epsilons=[0.0] * 4,
        bonds=[(0, 1, 0.152, 284512.0), (1, 2, 0.145, 265265.6), (1, 3, 0.152, 284512.0)],
        angles=[(0, 1, 2, 2.094395, 585.76), (0, 1, 3, 1.91, 527.18), (2, 1, 3, 1.91, 527.18)],
    )
    w64 = amber_energy_forces(pos, sys, dtype=np.float64, device="cuda:0")
    ad64 = amber_forces_autodiff(pos, sys, dtype=np.float64, device="cuda:0")
    ora = _eval_oracle(pos, sys)
    assert w64.energy == pytest.approx(ora["energy"], rel=1e-12, abs=1e-12)
    assert np.allclose(w64.forces, ora["forces"], rtol=1e-12, atol=1e-12)
    assert np.allclose(ad64.forces, ora["forces"], rtol=1e-10, atol=1e-10)
