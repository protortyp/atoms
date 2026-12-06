"""End-to-end validation of Warp AMBER kernels against OpenMM 8.6.1 and `atoms-oracle`."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import openmm
import pytest
from openmm import app, unit

from atoms.forcefield import (
    AMBER_TERM_NAMES,
    COULOMB_CONST,
    AmberSystem,
    amber_energy_forces,
    amber_forces_autodiff,
)
from atoms.oracle import amber_eval


@dataclass(frozen=True)
class _OpenMMCase:
    positions: np.ndarray
    system: AmberSystem
    omm_system: openmm.System
    box: list[float] | None
    rc: float | None = None
    rf_system: openmm.System | None = None


def _openmm_eval(
    omm_system: openmm.System,
    positions_nm: np.ndarray,
    groups: int = -1,
) -> tuple[float, np.ndarray]:
    integrator = openmm.VerletIntegrator(0.001)
    platform = openmm.Platform.getPlatformByName("Reference")
    context = openmm.Context(omm_system, integrator, platform)
    context.setPositions(positions_nm)
    state = context.getState(getEnergy=True, getForces=True, groups=groups)
    energy = state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)
    forces = state.getForces(asNumpy=True).value_in_unit(
        unit.kilojoules_per_mole / unit.nanometer
    )
    return float(energy), np.asarray(forces, dtype=np.float64)


def _extract_amber_system(omm_system: openmm.System) -> AmberSystem:
    bonds: list[tuple[int, int, float, float]] = []
    angles: list[tuple[int, int, int, float, float]] = []
    dihedrals: list[tuple[int, int, int, int, int, float, float]] = []
    charges: list[float] = []
    sigmas: list[float] = []
    epsilons: list[float] = []
    exclusions: list[tuple[int, int]] = []
    pairs14: list[tuple[int, int]] = []

    for f_idx in range(omm_system.getNumForces()):
        force = omm_system.getForce(f_idx)
        if isinstance(force, openmm.HarmonicBondForce):
            force.setForceGroup(0)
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
            force.setForceGroup(1)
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
            force.setForceGroup(2)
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
            force.setForceGroup(3)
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

    return AmberSystem(
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        exclusions=exclusions,
        pairs14=pairs14,
    )


def _eval_oracle(
    positions: np.ndarray,
    system: AmberSystem,
    *,
    box: list[float] | None = None,
    rc: float | None = None,
) -> tuple[float, dict[str, float], np.ndarray]:
    res = amber_eval(
        positions.tolist(),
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
    return float(res["energy"]), res["terms"], np.array(res["forces"], dtype=np.float64)


@lru_cache(maxsize=2)
def build_ala2_system() -> _OpenMMCase:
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

    for a, b in (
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
    ):
        top.addBond(atoms_map[a], atoms_map[b])

    ff = app.ForceField("amber14/protein.ff14SB.xml")
    omm_sys = ff.createSystem(top, nonbondedMethod=app.NoCutoff, removeCMMotion=False)
    n_atoms = omm_sys.getNumParticles()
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
    pos = np.asarray(pos, dtype=np.float64)
    pos = pos - np.mean(pos, axis=0, keepdims=True)
    pos = pos + np.random.default_rng(42).normal(0.0, 0.005, size=pos.shape)

    amber_sys = _extract_amber_system(omm_sys)
    return _OpenMMCase(positions=pos, system=amber_sys, omm_system=omm_sys, box=None, rc=None)


@lru_cache(maxsize=6)
def load_water_system(model: Literal["tip3p", "spce"], rc: float | None) -> _OpenMMCase:
    data_dir = Path(app.__file__).resolve().parent / "data"
    pdb = app.PDBFile(str(data_dir / f"{model}.pdb"))
    ff = app.ForceField(f"amber14/{model}.xml")
    pos = np.asarray(pdb.positions.value_in_unit(unit.nanometer), dtype=np.float64)

    if rc is None:
        omm_sys = ff.createSystem(
            pdb.topology,
            nonbondedMethod=app.NoCutoff,
            rigidWater=False,
            constraints=None,
            removeCMMotion=False,
        )
        amber_sys = _extract_amber_system(omm_sys)
        return _OpenMMCase(positions=pos, system=amber_sys, omm_system=omm_sys, box=None, rc=None)

    rf_sys = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.CutoffPeriodic,
        nonbondedCutoff=rc * unit.nanometer,
        rigidWater=False,
        constraints=None,
        removeCMMotion=False,
    )
    box_vecs = rf_sys.getDefaultPeriodicBoxVectors()
    box = [
        float(box_vecs[0][0].value_in_unit(unit.nanometer)),
        float(box_vecs[1][1].value_in_unit(unit.nanometer)),
        float(box_vecs[2][2].value_in_unit(unit.nanometer)),
    ]
    for f_idx in range(rf_sys.getNumForces()):
        force = rf_sys.getForce(f_idx)
        if isinstance(force, openmm.NonbondedForce):
            force.setReactionFieldDielectric(1.0)
            force.setUseDispersionCorrection(False)

    amber_sys = _extract_amber_system(rf_sys)

    # OpenMM NonbondedForce(CutoffPeriodic) adds a reaction-field shift to energy even at rf=1.0;
    # build an unshifted CustomNonbondedForce(CutoffPeriodic) system for exact bare Coulomb+LJ.
    custom_sys = openmm.System()
    for p_idx in range(rf_sys.getNumParticles()):
        custom_sys.addParticle(rf_sys.getParticleMass(p_idx))
    custom_sys.setDefaultPeriodicBoxVectors(*box_vecs)

    bond_force = openmm.HarmonicBondForce()
    for i, j, r0, k in amber_sys.bonds:
        bond_force.addBond(i, j, r0, k)
    custom_sys.addForce(bond_force)

    angle_force = openmm.HarmonicAngleForce()
    for i, j, k, t0, kt in amber_sys.angles:
        angle_force.addAngle(i, j, k, t0, kt)
    custom_sys.addForce(angle_force)

    cnb = openmm.CustomNonbondedForce(
        "4*eps*((sig/r)^12 - (sig/r)^6) + ke*q1*q2/r; "
        "eps=sqrt(eps1*eps2); sig=0.5*(sig1+sig2)"
    )
    cnb.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    cnb.setCutoffDistance(rc)
    cnb.setUseLongRangeCorrection(False)
    cnb.addGlobalParameter("ke", COULOMB_CONST)
    cnb.addPerParticleParameter("q")
    cnb.addPerParticleParameter("sig")
    cnb.addPerParticleParameter("eps")
    for q, s, e in zip(amber_sys.charges, amber_sys.sigmas, amber_sys.epsilons, strict=True):
        cnb.addParticle([q, s, e])
    for i, j in amber_sys.exclusions:
        cnb.addExclusion(i, j)
    custom_sys.addForce(cnb)

    return _OpenMMCase(
        positions=pos,
        system=amber_sys,
        omm_system=custom_sys,
        box=box,
        rc=rc,
        rf_system=rf_sys,
    )


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_ala2_vs_openmm_and_oracle(dtype: type[np.floating]) -> None:
    case = build_ala2_system()
    omm_e, omm_f = _openmm_eval(case.omm_system, case.positions)
    omm_bond_e, _ = _openmm_eval(case.omm_system, case.positions, groups=1 << 0)
    omm_angle_e, _ = _openmm_eval(case.omm_system, case.positions, groups=1 << 1)
    omm_dih_e, _ = _openmm_eval(case.omm_system, case.positions, groups=1 << 2)
    omm_nb_e, _ = _openmm_eval(case.omm_system, case.positions, groups=1 << 3)

    oracle_e, oracle_terms, oracle_f = _eval_oracle(case.positions, case.system)
    warp_ana = amber_energy_forces(case.positions, case.system, dtype=dtype)
    warp_ad = amber_forces_autodiff(case.positions, case.system, dtype=dtype)

    if dtype is np.float64:
        assert warp_ana.energy == pytest.approx(omm_e, abs=1e-10, rel=1e-10)
        assert warp_ana.energy == pytest.approx(oracle_e, abs=1e-10, rel=1e-10)
        assert warp_ana.terms["bond"] == pytest.approx(omm_bond_e, abs=1e-10, rel=1e-10)
        assert warp_ana.terms["angle"] == pytest.approx(omm_angle_e, abs=1e-10, rel=1e-10)
        assert warp_ana.terms["dihedral"] == pytest.approx(omm_dih_e, abs=1e-10, rel=1e-10)
        nb_sum = (
            warp_ana.terms["lj"]
            + warp_ana.terms["coulomb"]
            + warp_ana.terms["lj14"]
            + warp_ana.terms["coulomb14"]
        )
        assert nb_sum == pytest.approx(omm_nb_e, abs=1e-10, rel=1e-10)
        for k in AMBER_TERM_NAMES:
            assert warp_ana.terms[k] == pytest.approx(oracle_terms[k], abs=1e-10, rel=1e-10)
        assert np.allclose(warp_ana.forces, omm_f, atol=1e-10, rtol=1e-10)
        assert np.allclose(warp_ana.forces, oracle_f, atol=1e-10, rtol=1e-10)

        assert warp_ad.energy == pytest.approx(omm_e, abs=1e-10, rel=1e-10)
        assert np.allclose(warp_ad.forces, omm_f, atol=1e-10, rtol=1e-10)
        assert np.allclose(warp_ad.forces, oracle_f, atol=1e-10, rtol=1e-10)
    else:
        assert warp_ana.energy == pytest.approx(omm_e, abs=1e-4, rel=1e-5)
        assert warp_ana.energy == pytest.approx(oracle_e, abs=1e-4, rel=1e-5)
        assert float(np.max(np.abs(warp_ana.forces - omm_f)) / np.max(np.abs(omm_f))) < 1e-5
        assert float(np.max(np.abs(warp_ana.forces - oracle_f)) / np.max(np.abs(oracle_f))) < 1e-5
        assert float(np.max(np.abs(warp_ad.forces - omm_f)) / np.max(np.abs(omm_f))) < 1e-5


@pytest.mark.parametrize("model", ["tip3p", "spce"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_water_nocutoff_vs_openmm_and_oracle(
    model: Literal["tip3p", "spce"], dtype: type[np.floating]
) -> None:
    case = load_water_system(model, rc=None)
    assert case.system.n_atoms == 2685

    if dtype is np.float64:
        omm_e, omm_f = _openmm_eval(case.omm_system, case.positions)
        oracle_e, _, oracle_f = _eval_oracle(case.positions, case.system)
        gpu = amber_energy_forces(case.positions, case.system, dtype=np.float64)

        assert gpu.energy == pytest.approx(omm_e, abs=1e-10, rel=1e-10)
        assert gpu.energy == pytest.approx(oracle_e, abs=1e-10, rel=1e-10)
        assert np.allclose(gpu.forces, omm_f, atol=1e-10, rtol=1e-10)
        assert np.allclose(gpu.forces, oracle_f, atol=1e-10, rtol=1e-10)
    else:
        # Evaluate f32 kernels on pos32 to isolate kernel precision from pos64->pos32
        # coordinate quantization against stiff k_bond = 462,750.4 kJ/(mol*nm^2).
        pos32 = case.positions.astype(np.float32)
        pos32_f64 = pos32.astype(np.float64)
        omm_e32, omm_f32 = _openmm_eval(case.omm_system, pos32_f64)
        oracle_e32, _, oracle_f32 = _eval_oracle(pos32_f64, case.system)
        gpu_f32 = amber_energy_forces(pos32, case.system, dtype=np.float32)

        assert gpu_f32.energy == pytest.approx(omm_e32, abs=1e-3, rel=1e-5)
        assert gpu_f32.energy == pytest.approx(oracle_e32, abs=1e-3, rel=1e-5)
        assert (
            float(np.max(np.abs(gpu_f32.forces - omm_f32)) / np.max(np.abs(omm_f32))) < 1e-5
        )
        assert (
            float(np.max(np.abs(gpu_f32.forces - oracle_f32)) / np.max(np.abs(oracle_f32)))
            < 1e-5
        )


@pytest.mark.parametrize("model", ["tip3p", "spce"])
@pytest.mark.parametrize("rc", [1.2, 0.9])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_water_periodic_cutoff_vs_openmm_and_oracle(
    model: Literal["tip3p", "spce"], rc: float, dtype: type[np.floating]
) -> None:
    case = load_water_system(model, rc=rc)
    assert case.box == [3.0, 3.0, 3.0]
    assert case.rf_system is not None

    if dtype is np.float64:
        omm_e, omm_f = _openmm_eval(case.omm_system, case.positions)
        _, rf_f = _openmm_eval(case.rf_system, case.positions)
        oracle_e, _, oracle_f = _eval_oracle(case.positions, case.system, box=case.box, rc=rc)
        gpu = amber_energy_forces(
            case.positions, case.system, box=case.box, rc=rc, dtype=np.float64
        )

        assert gpu.energy == pytest.approx(omm_e, abs=1e-10, rel=1e-10)
        assert gpu.energy == pytest.approx(oracle_e, abs=1e-10, rel=1e-10)
        assert np.allclose(gpu.forces, omm_f, atol=1e-10, rtol=1e-10)
        assert np.allclose(gpu.forces, rf_f, atol=1e-10, rtol=1e-10)
        assert np.allclose(gpu.forces, oracle_f, atol=1e-10, rtol=1e-10)
    else:
        pos32 = case.positions.astype(np.float32)
        pos32_f64 = pos32.astype(np.float64)
        omm_e32, omm_f32 = _openmm_eval(case.omm_system, pos32_f64)
        oracle_e32, _, oracle_f32 = _eval_oracle(pos32_f64, case.system, box=case.box, rc=rc)
        gpu_f32 = amber_energy_forces(
            pos32, case.system, box=case.box, rc=rc, dtype=np.float32
        )

        assert gpu_f32.energy == pytest.approx(omm_e32, abs=1e-3, rel=1e-5)
        assert gpu_f32.energy == pytest.approx(oracle_e32, abs=1e-3, rel=1e-5)
        assert (
            float(np.max(np.abs(gpu_f32.forces - omm_f32)) / np.max(np.abs(omm_f32))) < 1e-5
        )
        assert (
            float(np.max(np.abs(gpu_f32.forces - oracle_f32)) / np.max(np.abs(oracle_f32)))
            < 1e-5
        )
