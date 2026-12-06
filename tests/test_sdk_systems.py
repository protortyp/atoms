"""Unit and OpenMM parity tests for `atoms.sdk.systems` and `atoms.sdk.io`."""

from __future__ import annotations

import math
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import pytest
from openmm import app, unit

from atoms.forcefield import AmberSystem, amber_energy_forces
from atoms.lj import lj_energy_forces
from atoms.sdk import (
    ARGON_MASS_DA,
    LJSystem,
    MolecularSystem,
    WaterSystem,
    read_pdb_trajectory,
    read_pdb_water,
    read_xyz,
    unwrap_water_molecules,
    write_pdb,
    write_xyz,
)
from atoms.spme import SPCE_M_H, SPCE_M_O, SPCE_R0_NM, SPCE_THETA0_RAD


def _min_periodic_distance(positions: np.ndarray, box: tuple[float, float, float]) -> float:
    box_arr = np.asarray(box, dtype=np.float64)
    diff = positions[:, None, :] - positions[None, :, :]
    diff -= box_arr * np.round(diff / box_arr)
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    return float(np.min(dist))


def _openmm_reference_eval(
    omm_system: openmm.System,
    positions_nm: np.ndarray,
) -> tuple[float, np.ndarray]:
    ctx = openmm.Context(
        omm_system,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(positions_nm * unit.nanometer)
    state = ctx.getState(getEnergy=True, getForces=True)
    energy = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    forces = np.asarray(
        state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer),
        dtype=np.float64,
    )
    return energy, forces


def _openmm_spce_pdb_path() -> Path:
    return Path(app.__file__).resolve().parent / "data" / "spce.pdb"


# ---------------------------------------------------------------------------
# Lazy import hygiene
# ---------------------------------------------------------------------------


def test_sdk_systems_does_not_eagerly_import_openmm() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import atoms.sdk.io; import atoms.sdk.systems; "
                "assert 'openmm' not in sys.modules"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_top_level_physical_constants_exported() -> None:
    import atoms
    from atoms.sdk import KB_KJ_MOL_K, KJ_MOL_NM3_TO_BAR

    assert atoms.KB_KJ_MOL_K == KB_KJ_MOL_K
    assert atoms.KJ_MOL_NM3_TO_BAR == KJ_MOL_NM3_TO_BAR
    assert "KB_KJ_MOL_K" in atoms.__all__
    assert "KJ_MOL_NM3_TO_BAR" in atoms.__all__


# ---------------------------------------------------------------------------
# LJSystem tests
# ---------------------------------------------------------------------------


def test_lj_system_argon_fcc_defaults_and_small_box() -> None:
    sys_def = LJSystem.argon()
    assert sys_def.n_atoms == 4 * 6**3
    assert sys_def.positions.shape == (864, 3)
    assert sys_def.positions.dtype == np.float64
    assert sys_def.masses.shape == (864,)
    assert np.all(sys_def.masses == ARGON_MASS_DA)
    assert sys_def.elements == ("Ar",) * 864
    assert sys_def.method == "verlet"
    assert sys_def.shifted is True
    assert sys_def.lj_params == {
        "epsilon": 0.996,
        "sigma": 0.3405,
        "rc": 0.85,
        "shifted": True,
    }
    assert min(sys_def.box) > 2.0 * sys_def.rc

    # n_side=4 gives 256 atoms with L > 2*rc and zero overlaps (nearest neighbor > sigma).
    sys4 = LJSystem.argon(n_side=4)
    assert sys4.n_atoms == 256
    assert min(sys4.box) > 2.0 * sys4.rc
    min_d = _min_periodic_distance(sys4.positions, sys4.box)
    assert min_d == pytest.approx(0.572 / math.sqrt(2.0), rel=1e-12)
    assert min_d > sys4.sigma

    # Verify finite negative cohesive energy in the core LJ kernel.
    res = lj_energy_forces(
        sys4.positions,
        box=sys4.box,
        **sys4.lj_params,
        method="naive",
        device="cpu",
    )
    assert math.isfinite(res.energy)
    assert res.energy < 0.0
    assert np.allclose(res.forces, 0.0, atol=1e-11)


def test_lj_system_argon_sc_and_custom_params() -> None:
    sys_sc = LJSystem.argon(
        n_side=7,
        lattice="sc",
        shifted=False,
        method="cell_list",
        r_skin=0.12,
    )
    assert sys_sc.n_atoms == 7**3
    assert sys_sc.box == pytest.approx((7 * 0.42,) * 3)
    assert sys_sc.shifted is False
    assert sys_sc.method == "cell_list"
    assert sys_sc.r_skin == 0.12
    assert _min_periodic_distance(sys_sc.positions, sys_sc.box) == pytest.approx(0.42, rel=1e-12)


def test_lj_system_validation_errors() -> None:
    pos = np.array([[0.1, 0.1, 0.1], [0.5, 0.5, 0.5]], dtype=np.float64)
    masses = np.array([39.948, 39.948], dtype=np.float64)

    with pytest.raises(ValueError, match="min\\(box\\)"):
        LJSystem.argon(n_side=2, rc=0.85)
    with pytest.raises(ValueError, match="n_side"):
        LJSystem.argon(n_side=0)
    with pytest.raises(TypeError, match="bool"):
        LJSystem.argon(n_side=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="lattice"):
        LJSystem.argon(lattice="bcc")
    with pytest.raises(ValueError, match="at least 1 atom"):
        LJSystem(
            positions=np.empty((0, 3)),
            masses=np.empty((0,)),
            box=(3.0, 3.0, 3.0),
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
        )
    with pytest.raises(ValueError, match="masses"):
        LJSystem(
            positions=pos,
            masses=np.array([1.0, -1.0]),
            box=(3.0, 3.0, 3.0),
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
        )
    with pytest.raises(ValueError, match="method"):
        LJSystem(
            positions=pos,
            masses=masses,
            box=(3.0, 3.0, 3.0),
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
            method="invalid",
        )
    with pytest.raises(ValueError, match="elements length"):
        LJSystem(
            positions=pos,
            masses=masses,
            box=(3.0, 3.0, 3.0),
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
            elements=("Ar",),
        )
    with pytest.raises(TypeError, match="boolean"):
        LJSystem(
            positions=pos,
            masses=masses,
            box=(3.0, 3.0, 3.0),
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
            shifted=1,  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="r_skin"):
        LJSystem(
            positions=pos,
            masses=masses,
            box=(3.0, 3.0, 3.0),
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
            method="verlet",
            r_skin=2.0,
        )
    with pytest.raises(ValueError, match="cell_list"):
        LJSystem(
            positions=pos,
            masses=masses,
            box=(2.2, 2.2, 2.2),
            epsilon=1.0,
            sigma=0.3,
            rc=0.85,
            method="cell_list",
        )


def test_lj_system_from_lattice_scalar_mass_wrapped_and_exact_overlaps() -> None:
    # Custom species via from_lattice with density_g_cm3 and derived residue_names.
    kr_rho = 2.41
    kr = LJSystem.from_lattice(
        n_side=4,
        lattice="fcc",
        density_g_cm3=kr_rho,
        mass=83.798,
        epsilon=1.372,
        sigma=0.363,
        rc=0.90,
        element="Kr",
    )
    assert kr.n_atoms == 4 * 4**3
    assert np.all(kr.masses == pytest.approx(83.798))
    assert kr.elements == ("Kr",) * kr.n_atoms
    assert kr.names == ("KR",) * kr.n_atoms
    assert kr.residue_names == ("KR",) * kr.n_atoms
    vol_cm3 = (kr.box[0] * kr.box[1] * kr.box[2]) * 1e-21
    mass_g = kr.n_atoms * (83.798 / 6.02214076e23)
    assert mass_g / vol_cm3 == pytest.approx(kr_rho, rel=1e-12)

    with pytest.raises(ValueError, match="at most one"):
        LJSystem.from_lattice(n_side=4, spacing=0.57, density_g_cm3=1.4)

    # Scalar masses broadcast cleanly to (N,) float64 array.
    scalar_sys = LJSystem(
        positions=np.array([[0.2, 0.2, 0.2], [1.2, 0.2, 0.2]], dtype=np.float64),
        masses=83.798,
        box=(3.0, 3.0, 3.0),
        epsilon=1.372,
        sigma=0.363,
        rc=0.85,
        elements=("Ne", "Ne"),
    )
    assert isinstance(scalar_sys.masses, np.ndarray)
    assert scalar_sys.masses.shape == (2,)
    assert np.all(scalar_sys.masses == pytest.approx(83.798))
    assert scalar_sys.residue_names == ("NE", "NE")

    with pytest.raises(TypeError, match="bool"):
        LJSystem(
            positions=scalar_sys.positions,
            masses=True,  # type: ignore[arg-type]
            box=scalar_sys.box,
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
        )
    with pytest.raises(ValueError, match="masses"):
        LJSystem(
            positions=scalar_sys.positions,
            masses=0.0,
            box=scalar_sys.box,
            epsilon=1.0,
            sigma=0.3,
            rc=0.8,
        )

    # wrapped() returns a copy with coordinates strictly inside [0, L).
    shifted_sys = LJSystem(
        positions=kr.positions + 1e6,
        masses=83.798,
        box=kr.box,
        epsilon=kr.epsilon,
        sigma=kr.sigma,
        rc=kr.rc,
        elements=kr.elements,
    )
    wrapped_sys = shifted_sys.wrapped()
    assert wrapped_sys is not shifted_sys
    box_arr = np.asarray(kr.box, dtype=np.float64)
    assert np.all(wrapped_sys.positions >= 0.0)
    assert np.all(wrapped_sys.positions < box_arr)

    # Exact overlaps (r = 0 and periodic image dx = L) fail fast at construction for small and large N.
    with pytest.raises(ValueError, match="Overlapping atoms"):
        LJSystem(
            positions=np.array([[0.5, 0.5, 0.5], [0.5, 0.5, 0.5]], dtype=np.float64),
            masses=39.948,
            box=(3.0, 3.0, 3.0),
            epsilon=0.996,
            sigma=0.3405,
            rc=0.85,
        )
    with pytest.raises(ValueError, match="Overlapping atoms"):
        LJSystem(
            positions=np.array([[0.5, 0.5, 0.5], [3.5, 0.5, 0.5]], dtype=np.float64),
            masses=39.948,
            box=(3.0, 3.0, 3.0),
            epsilon=0.996,
            sigma=0.3405,
            rc=0.85,
        )

    # Exercise spatial-hash overlap path (N > 256) across a periodic boundary image.
    big = LJSystem.argon(n_side=5)  # 500 atoms
    big_overlap = big.positions.copy()
    big_overlap[499] = big_overlap[17] + np.array([big.box[0], 0.0, 0.0], dtype=np.float64)
    with pytest.raises(ValueError, match="Overlapping atoms"):
        LJSystem(
            positions=big_overlap,
            masses=39.948,
            box=big.box,
            epsilon=big.epsilon,
            sigma=big.sigma,
            rc=big.rc,
        )


# ---------------------------------------------------------------------------
# WaterSystem tests
# ---------------------------------------------------------------------------


def test_water_system_spce_geometry_and_properties() -> None:
    ws = WaterSystem.spce()
    assert ws.n_molecules == 8**3
    assert ws.n_atoms == 3 * 512
    assert ws.box == pytest.approx((8 * 0.31,) * 3)
    assert ws.rc == 0.9
    assert ws.tol == 5e-4
    assert ws.rc + 2.0 * ws.r_oh_pad < 0.5 * min(ws.box)

    assert ws.masses.shape == (ws.n_atoms,)
    assert np.all(ws.masses[0::3] == SPCE_M_O)
    assert np.all(ws.masses[1::3] == SPCE_M_H)
    assert np.all(ws.masses[2::3] == SPCE_M_H)
    assert ws.elements == ("O", "H", "H") * ws.n_molecules

    # Verify exact equilibrium SPC/E O-H bond lengths and H-O-H angle.
    pos_m = ws.positions.reshape(-1, 3, 3)
    v1 = pos_m[:, 1, :] - pos_m[:, 0, :]
    v2 = pos_m[:, 2, :] - pos_m[:, 0, :]
    r1 = np.linalg.norm(v1, axis=1)
    r2 = np.linalg.norm(v2, axis=1)
    cos_t = np.sum(v1 * v2, axis=1) / (r1 * r2)
    angles = np.arccos(np.clip(cos_t, -1.0, 1.0))
    assert np.allclose(r1, SPCE_R0_NM, atol=1e-12)
    assert np.allclose(r2, SPCE_R0_NM, atol=1e-12)
    assert np.allclose(angles, SPCE_THETA0_RAD, atol=1e-12)

    # Verify small box has no intermolecular overlaps.
    ws_small = WaterSystem.spce(n_side=4, spacing=0.6, rc=0.9, order=4, grid=(24, 24, 24), alpha=3.5)
    assert ws_small.n_molecules == 64
    assert ws_small.order == 4
    assert ws_small.grid == (24, 24, 24)
    assert ws_small.alpha == 3.5

    # Default randomize_orientations=True breaks crystal symmetry deterministically.
    ws_seed0_a = WaterSystem.spce(n_side=8, seed=0)
    ws_seed0_b = WaterSystem.spce(n_side=8, seed=0)
    ws_seed1 = WaterSystem.spce(n_side=8, seed=1)
    ws_aligned = WaterSystem.spce(n_side=8, randomize_orientations=False)
    assert np.array_equal(ws_seed0_a.positions, ws_seed0_b.positions)
    assert not np.allclose(ws_seed0_a.positions, ws_seed1.positions)
    # Oxygen sites remain on the cubic grid while H orientations vary across molecules.
    assert np.allclose(ws_seed0_a.positions[0::3], ws_aligned.positions[0::3])
    dh1_rand = ws_seed0_a.positions[1::3] - ws_seed0_a.positions[0::3]
    dh1_aligned = ws_aligned.positions[1::3] - ws_aligned.positions[0::3]
    assert np.allclose(dh1_aligned, dh1_aligned[0])
    assert float(np.std(dh1_rand, axis=0).max()) > 0.03

    # density_g_cm3 computes exact spacing for target liquid density.
    rho = 0.997
    ws_rho = WaterSystem.spce(n_side=8, density_g_cm3=rho)
    vol_cm3 = (ws_rho.box[0] * ws_rho.box[1] * ws_rho.box[2]) * 1e-21
    mass_g = ws_rho.n_molecules * (18.01528 / 6.02214076e23)
    assert mass_g / vol_cm3 == pytest.approx(rho, rel=1e-12)

    with pytest.raises(ValueError, match="at most one"):
        WaterSystem.spce(n_side=8, spacing=0.31, density_g_cm3=0.997)


def test_water_system_from_pdb_openmm_and_roundtrip(tmp_path: Path) -> None:
    spce_pdb = _openmm_spce_pdb_path()
    ws = WaterSystem.from_pdb(spce_pdb)
    assert ws.n_molecules == 895
    assert ws.n_atoms == 2685
    assert ws.box == pytest.approx((3.0, 3.0, 3.0), abs=1e-6)

    # Round-trip a small WaterSystem through write_pdb -> WaterSystem.from_pdb.
    ws_src = WaterSystem.spce(n_side=4, spacing=0.6)
    out_pdb = tmp_path / "water.pdb"
    names = ["O", "H1", "H2"] * ws_src.n_molecules
    residues = [("HOH", m + 1, "A") for m in range(ws_src.n_molecules) for _ in range(3)]
    write_pdb(
        out_pdb,
        ws_src.positions,
        names=names,
        elements=ws_src.elements,
        residues=residues,
        box=ws_src.box,
    )
    ws_rt = WaterSystem.from_pdb(out_pdb)
    assert ws_rt.n_molecules == ws_src.n_molecules
    assert ws_rt.box == pytest.approx(ws_src.box, abs=1e-4)
    assert np.allclose(ws_rt.positions, ws_src.positions, atol=1e-4)

    # Missing CRYST1 without explicit box raises; explicit box override succeeds.
    no_box_pdb = tmp_path / "water_nobox.pdb"
    write_pdb(no_box_pdb, ws_src.positions, names=names, elements=ws_src.elements, box=None)
    with pytest.raises(ValueError, match="CRYST1"):
        WaterSystem.from_pdb(no_box_pdb)
    ws_override = WaterSystem.from_pdb(no_box_pdb, box=ws_src.box)
    assert ws_override.box == ws_src.box


def test_water_system_validation_errors() -> None:
    ws_ok = WaterSystem.spce(n_side=4, spacing=0.6)

    with pytest.raises(ValueError, match="3\\*M"):
        WaterSystem(positions=np.zeros((4, 3)), box=(3.0, 3.0, 3.0))
    with pytest.raises(ValueError, match="rc \\+ 2\\*r_oh_pad"):
        WaterSystem.spce(n_side=4, spacing=0.31, rc=0.9)
    with pytest.raises(ValueError, match="tol"):
        WaterSystem(positions=ws_ok.positions, box=ws_ok.box, tol=0.5)
    with pytest.raises(ValueError, match="order"):
        WaterSystem(positions=ws_ok.positions, box=ws_ok.box, order=6)
    with pytest.raises(ValueError, match="grid"):
        WaterSystem(positions=ws_ok.positions, box=ws_ok.box, grid=(4, 4, 4), order=5)
    with pytest.raises(ValueError, match="max_neighbors"):
        WaterSystem(positions=ws_ok.positions, box=ws_ok.box, max_neighbors=0)
    with pytest.raises(TypeError, match="bool"):
        WaterSystem(positions=ws_ok.positions, box=ws_ok.box, alpha=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# MolecularSystem tests + OpenMM parity
# ---------------------------------------------------------------------------


def test_molecular_system_alanine_dipeptide_and_openmm_parity() -> None:
    ala_min = MolecularSystem.alanine_dipeptide(minimize=True)
    ala_raw = MolecularSystem.alanine_dipeptide(minimize=False)

    assert ala_min.n_atoms == 22
    assert ala_min.positions.shape == (22, 3)
    assert ala_min.masses.shape == (22,)
    assert ala_min.box is None
    assert ala_min.rc is None
    assert ala_min.electrostatics == "cutoff"
    assert ala_min.elements is not None and len(ala_min.elements) == 22
    assert ala_min.names is not None and len(ala_min.names) == 22
    assert ala_min.names[8] == "CA"
    assert len(ala_min.amber.bonds) == 21
    assert len(ala_min.amber.angles) == 36
    assert len(ala_min.amber.dihedrals) == 42
    assert len(ala_min.amber.exclusions) == 57
    assert len(ala_min.amber.pairs14) == 41

    # Verify L-chirality (CORN rule) for both raw and minimized geometries.
    for sys_obj in (ala_raw, ala_min):
        p = sys_obj.positions
        signed_vol = float(np.dot(np.cross(p[6] - p[8], p[14] - p[8]), p[10] - p[8]))
        assert signed_vol > 0.0

    # Minimized conformation has strictly lower energy and tiny force norm.
    res_min = amber_energy_forces(ala_min.positions, ala_min.amber, dtype=np.float64, device="cpu")
    res_raw = amber_energy_forces(ala_raw.positions, ala_raw.amber, dtype=np.float64, device="cpu")
    assert res_min.energy < res_raw.energy
    assert float(np.max(np.abs(res_min.forces))) < 1e-3

    # Exact parity against OpenMM Reference platform on the same ff14SB topology.
    from atoms.sdk.systems import _build_ala2_openmm_topology

    top = _build_ala2_openmm_topology(app)
    ff = app.ForceField("amber14/protein.ff14SB.xml")
    omm_sys = ff.createSystem(top, nonbondedMethod=app.NoCutoff, removeCMMotion=False)
    omm_e, omm_f = _openmm_reference_eval(omm_sys, ala_raw.positions)
    assert res_raw.energy == pytest.approx(omm_e, abs=1e-10, rel=1e-10)
    assert np.allclose(res_raw.forces, omm_f, atol=1e-10, rtol=1e-10)


def test_molecular_system_from_openmm_periodic_and_vacuum() -> None:
    spce_pdb = _openmm_spce_pdb_path()
    pdb = app.PDBFile(str(spce_pdb))
    ff = app.ForceField("amber14/spce.xml")

    # Periodic PME system extracts box, rc, and electrostatics="spme" automatically.
    omm_pme = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.PME,
        nonbondedCutoff=0.9 * unit.nanometer,
        rigidWater=False,
        constraints=None,
        removeCMMotion=False,
    )
    with pytest.warns(UserWarning, match="useDispersionCorrection"):
        mol_spme = MolecularSystem.from_openmm(
            omm_pme,
            pdb.positions,
            topology=pdb.topology,
        )
    assert mol_spme.n_atoms == 2685
    assert mol_spme.box == pytest.approx((3.0, 3.0, 3.0))
    assert mol_spme.rc == pytest.approx(0.9)
    assert mol_spme.electrostatics == "spme"
    assert mol_spme.ewald_tol == pytest.approx(5e-4)
    assert mol_spme.elements is not None and mol_spme.elements[:3] == ("O", "H", "H")
    assert mol_spme.residue_names is not None and mol_spme.residue_names[:3] == ("HOH", "HOH", "HOH")
    assert mol_spme.residue_ids is not None and mol_spme.residue_ids[:6] == (1, 1, 1, 2, 2, 2)

    # Silencing dispersion correction warning via flag or OpenMM option produces zero warnings.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MolecularSystem.from_openmm(
            omm_pme,
            pdb.positions,
            topology=pdb.topology,
            warn_dispersion_correction=False,
        )
    assert len(caught) == 0

    for f_idx in range(omm_pme.getNumForces()):
        force = omm_pme.getForce(f_idx)
        if isinstance(force, openmm.NonbondedForce):
            force.setUseDispersionCorrection(False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MolecularSystem.from_openmm(omm_pme, pdb.positions, topology=pdb.topology)
    assert len(caught) == 0

    # Vacuum NoCutoff system keeps box=None and rc=None and matches OpenMM to 1e-10.
    omm_vac = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.NoCutoff,
        rigidWater=False,
        constraints=None,
        removeCMMotion=False,
    )
    mol_vac = MolecularSystem.from_openmm(omm_vac, pdb.positions)
    assert mol_vac.box is None
    assert mol_vac.rc is None
    assert mol_vac.electrostatics == "cutoff"
    assert mol_vac.elements is None
    assert mol_vac.names is None
    omm_e, omm_f = _openmm_reference_eval(omm_vac, mol_vac.positions)
    atoms_res = amber_energy_forces(mol_vac.positions, mol_vac.amber, dtype=np.float64, device="cpu")
    assert atoms_res.energy == pytest.approx(omm_e, abs=1e-10, rel=1e-10)
    assert np.allclose(atoms_res.forces, omm_f, atol=1e-10, rtol=1e-10)

    # Non-orthorhombic box is rejected.
    omm_triclinic = openmm.System()
    omm_triclinic.addParticle(12.0 * unit.dalton)
    omm_triclinic.setDefaultPeriodicBoxVectors(
        openmm.Vec3(3.0, 0.0, 0.0) * unit.nanometer,
        openmm.Vec3(0.5, 3.0, 0.0) * unit.nanometer,
        openmm.Vec3(0.0, 0.0, 3.0) * unit.nanometer,
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.PME)
    nb.setUseDispersionCorrection(False)
    nb.addParticle(0.0, 0.3, 0.5)
    omm_triclinic.addForce(nb)
    with pytest.raises(ValueError, match="orthorhombic"):
        MolecularSystem.from_openmm(omm_triclinic, np.zeros((1, 3)))


def test_molecular_system_from_openmm_fail_closed_and_auto_config() -> None:
    spce_pdb = _openmm_spce_pdb_path()
    pdb = app.PDBFile(str(spce_pdb))
    ff = app.ForceField("amber14/spce.xml")

    # 1. Constraints (rigidWater=True and HBonds) fail closed with count and remediation.
    omm_rigid = ff.createSystem(
        pdb.topology,
        nonbondedMethod=app.NoCutoff,
        rigidWater=True,
        removeCMMotion=False,
    )
    with pytest.raises(NotImplementedError, match="rigidWater=False, constraints=None"):
        MolecularSystem.from_openmm(omm_rigid, pdb.positions)

    from atoms.sdk.systems import _build_ala2_openmm_topology

    ala_top = _build_ala2_openmm_topology(app)
    ala_ff = app.ForceField("amber14/protein.ff14SB.xml")
    omm_hbonds = ala_ff.createSystem(
        ala_top,
        nonbondedMethod=app.NoCutoff,
        constraints=app.HBonds,
        removeCMMotion=False,
    )
    with pytest.raises(NotImplementedError, match="distance constraint"):
        MolecularSystem.from_openmm(omm_hbonds, np.zeros((22, 3)))

    # 2. Virtual sites fail closed.
    omm_vs = openmm.System()
    omm_vs.addParticle(16.0 * unit.dalton)
    omm_vs.addParticle(1.0 * unit.dalton)
    omm_vs.addParticle(0.0 * unit.dalton)
    omm_vs.setVirtualSite(2, openmm.TwoParticleAverageSite(0, 1, 0.5, 0.5))
    with pytest.raises(NotImplementedError, match="virtual site"):
        MolecularSystem.from_openmm(omm_vs, np.zeros((3, 3)))

    # 3. Unsupported forces fail closed by class name unless explicitly ignored.
    omm_custom = openmm.System()
    omm_custom.addParticle(12.0 * unit.dalton)
    omm_custom.addParticle(12.0 * unit.dalton)
    ext_force = openmm.CustomExternalForce("k*(x^2 + y^2 + z^2)")
    ext_force.addGlobalParameter("k", 10.0)
    ext_force.addParticle(0, [])
    omm_custom.addForce(ext_force)
    cnb_force = openmm.CustomNonbondedForce("1/r")
    cnb_force.addParticle([])
    cnb_force.addParticle([])
    omm_custom.addForce(cnb_force)
    barostat = openmm.MonteCarloBarostat(1.0 * unit.bar, 300.0 * unit.kelvin)
    omm_custom.addForce(barostat)

    with pytest.raises(
        NotImplementedError,
        match="CustomExternalForce.*CustomNonbondedForce.*MonteCarloBarostat",
    ):
        MolecularSystem.from_openmm(omm_custom, np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]))

    mol_dropped = MolecularSystem.from_openmm(
        omm_custom,
        np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]),
        ignore_unsupported_forces=(
            "CustomExternalForce",
            "CustomNonbondedForce",
            "MonteCarloBarostat",
        ),
    )
    assert mol_dropped.n_atoms == 2

    # 4. CMMotionRemover emits a UserWarning unless ignored.
    omm_cmm = openmm.System()
    omm_cmm.addParticle(12.0 * unit.dalton)
    omm_cmm.addForce(openmm.CMMotionRemover())
    with pytest.warns(UserWarning, match="CMMotionRemover"):
        MolecularSystem.from_openmm(omm_cmm, np.zeros((1, 3)))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        MolecularSystem.from_openmm(
            omm_cmm,
            np.zeros((1, 3)),
            ignore_unsupported_forces=("CMMotionRemover",),
        )
    assert len(caught) == 0

    # 5. Switching function, CutoffPeriodic, LJPME, and reaction-field CutoffNonPeriodic fail closed.
    def _single_nb_system(method: Any, *, periodic: bool = False) -> tuple[openmm.System, openmm.NonbondedForce]:
        sys_o = openmm.System()
        sys_o.addParticle(12.0 * unit.dalton)
        sys_o.addParticle(12.0 * unit.dalton)
        if periodic:
            sys_o.setDefaultPeriodicBoxVectors(
                openmm.Vec3(3.0, 0.0, 0.0) * unit.nanometer,
                openmm.Vec3(0.0, 3.0, 0.0) * unit.nanometer,
                openmm.Vec3(0.0, 0.0, 3.0) * unit.nanometer,
            )
        nb_o = openmm.NonbondedForce()
        nb_o.setNonbondedMethod(method)
        nb_o.setUseDispersionCorrection(False)
        nb_o.addParticle(0.5, 0.3, 0.5)
        nb_o.addParticle(-0.5, 0.3, 0.5)
        sys_o.addForce(nb_o)
        return sys_o, nb_o

    pos2 = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])

    sys_sw, nb_sw = _single_nb_system(openmm.NonbondedForce.PME, periodic=True)
    nb_sw.setUseSwitchingFunction(True)
    nb_sw.setSwitchingDistance(0.8 * unit.nanometer)
    with pytest.raises(NotImplementedError, match="switching function"):
        MolecularSystem.from_openmm(sys_sw, pos2)

    sys_cp, _ = _single_nb_system(openmm.NonbondedForce.CutoffPeriodic, periodic=True)
    with pytest.raises(NotImplementedError, match="CutoffPeriodic"):
        MolecularSystem.from_openmm(sys_cp, pos2)

    sys_ljpme, _ = _single_nb_system(openmm.NonbondedForce.LJPME, periodic=True)
    with pytest.raises(NotImplementedError, match="LJPME"):
        MolecularSystem.from_openmm(sys_ljpme, pos2)

    sys_cnp, nb_cnp = _single_nb_system(openmm.NonbondedForce.CutoffNonPeriodic, periodic=False)
    with pytest.raises(NotImplementedError, match="reactionFieldDielectric"):
        MolecularSystem.from_openmm(sys_cnp, pos2)
    nb_cnp.setReactionFieldDielectric(1.0)
    nb_cnp.setCutoffDistance(1.1 * unit.nanometer)
    mol_cnp = MolecularSystem.from_openmm(sys_cnp, pos2)
    assert mol_cnp.electrostatics == "cutoff"
    assert mol_cnp.rc == pytest.approx(1.1)

    # 6. Ewald auto-configures electrostatics="ewald", rc, and ewald_tol; explicit cutoff warns.
    sys_ew, nb_ew = _single_nb_system(openmm.NonbondedForce.Ewald, periodic=True)
    nb_ew.setCutoffDistance(1.0 * unit.nanometer)
    nb_ew.setEwaldErrorTolerance(1e-4)
    mol_ew = MolecularSystem.from_openmm(sys_ew, pos2)
    assert mol_ew.electrostatics == "ewald"
    assert mol_ew.rc == pytest.approx(1.0)
    assert mol_ew.ewald_tol == pytest.approx(1e-4)

    with pytest.warns(UserWarning, match="electrostatics='cutoff'"):
        mol_ew_cut = MolecularSystem.from_openmm(sys_ew, pos2, electrostatics="cutoff")
    assert mol_ew_cut.electrostatics == "cutoff"

    # 7. Custom 1-4 sigma and non-uniform 1-4 scales fail closed.
    sys_nbfix, nb_nbfix = _single_nb_system(openmm.NonbondedForce.NoCutoff)
    nb_nbfix.addException(0, 1, -0.25 * (1.0 / 1.2), 0.35, 0.25)
    with pytest.raises(NotImplementedError, match="Custom 1-4 LJ sigma"):
        MolecularSystem.from_openmm(sys_nbfix, pos2)

    sys_nonunif_lj = openmm.System()
    for _ in range(3):
        sys_nonunif_lj.addParticle(12.0 * unit.dalton)
    nb_nlj = openmm.NonbondedForce()
    nb_nlj.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    for _ in range(3):
        nb_nlj.addParticle(0.5, 0.3, 0.8)
    nb_nlj.addException(0, 1, 0.25 * (1.0 / 1.2), 0.3, 0.4)   # lj_scale = 0.5
    nb_nlj.addException(1, 2, 0.25 * (1.0 / 1.2), 0.3, 0.6)   # lj_scale = 0.75
    sys_nonunif_lj.addForce(nb_nlj)
    with pytest.raises(NotImplementedError, match="Non-uniform 1-4 LJ"):
        MolecularSystem.from_openmm(sys_nonunif_lj, np.zeros((3, 3)))

    sys_nonunif_q = openmm.System()
    for _ in range(3):
        sys_nonunif_q.addParticle(12.0 * unit.dalton)
    nb_nq = openmm.NonbondedForce()
    nb_nq.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    for _ in range(3):
        nb_nq.addParticle(0.5, 0.3, 0.8)
    nb_nq.addException(0, 1, 0.25 * 0.5, 0.3, 0.4)   # coul_scale = 0.5
    nb_nq.addException(1, 2, 0.25 * 0.8, 0.3, 0.4)   # coul_scale = 0.8
    sys_nonunif_q.addForce(nb_nq)
    with pytest.raises(NotImplementedError, match="Non-uniform 1-4 Coulomb"):
        MolecularSystem.from_openmm(sys_nonunif_q, np.zeros((3, 3)))


def test_molecular_system_from_pdb(tmp_path: Path) -> None:
    spce_pdb = _openmm_spce_pdb_path()
    # Auto-detects periodic box -> PME / spme with default rc=0.9 nm.
    mol_pme = MolecularSystem.from_pdb(
        spce_pdb,
        forcefield="amber14/spce.xml",
        warn_dispersion_correction=False,
    )
    assert mol_pme.n_atoms == 2685
    assert mol_pme.box == pytest.approx((3.0, 3.0, 3.0))
    assert mol_pme.rc == pytest.approx(0.9)
    assert mol_pme.electrostatics == "spme"

    # Write Ala2 to PDB using split residue args and reload via MolecularSystem.from_pdb (auto -> NoCutoff).
    ala = MolecularSystem.alanine_dipeptide(minimize=True)
    ala_pdb = tmp_path / "ala2.pdb"
    write_pdb(
        ala_pdb,
        ala.positions,
        names=ala.names,
        elements=ala.elements,
        residue_names=ala.residue_names,
        residue_ids=ala.residue_ids,
        chain_ids=ala.chain_ids,
    )
    ala_loaded = MolecularSystem.from_pdb(
        ala_pdb,
        forcefield="amber14/protein.ff14SB.xml",
    )
    assert ala_loaded.n_atoms == 22
    assert ala_loaded.box is None
    assert ala_loaded.electrostatics == "cutoff"
    assert np.allclose(ala_loaded.positions, ala.positions, atol=1e-4)
    assert len(ala_loaded.amber.bonds) == 21
    assert len(ala_loaded.amber.dihedrals) == 42
    assert ala_loaded.residue_names == ala.residue_names
    assert ala_loaded.residue_ids == ala.residue_ids
    assert ala_loaded.chain_ids == ala.chain_ids

    with pytest.raises(NotImplementedError, match="CutoffPeriodic"):
        MolecularSystem.from_pdb(spce_pdb, forcefield="amber14/spce.xml", nonbonded_method="CutoffPeriodic")
    with pytest.raises(NotImplementedError, match="LJPME"):
        MolecularSystem.from_pdb(spce_pdb, forcefield="amber14/spce.xml", nonbonded_method="LJPME")
    with pytest.raises(NotImplementedError, match="distance constraint"):
        MolecularSystem.from_pdb(spce_pdb, forcefield="amber14/spce.xml", rigid_water=True)
    with pytest.raises(ValueError, match="Unknown nonbonded_method"):
        MolecularSystem.from_pdb(spce_pdb, forcefield="amber14/spce.xml", nonbonded_method="Bogus")


def test_system_topology_metadata_and_compact_repr() -> None:
    argon = LJSystem.argon(n_side=4)
    assert argon.names[:3] == ("AR", "AR", "AR")
    assert argon.residue_names[:3] == ("AR", "AR", "AR")
    assert argon.residue_ids[:4] == (1, 2, 3, 4)
    assert argon.chain_ids[:3] == ("A", "A", "A")
    r_lj = repr(argon)
    assert len(r_lj) < 300 and "\n" not in r_lj
    assert "LJSystem(" in r_lj and "n_atoms=256" in r_lj

    water = WaterSystem.spce(n_side=8)
    assert water.names[:6] == ("O", "H1", "H2", "O", "H1", "H2")
    assert water.residue_names[:6] == ("HOH",) * 6
    assert water.residue_ids[:6] == (1, 1, 1, 2, 2, 2)
    assert water.chain_ids[:6] == ("A",) * 6
    r_w = repr(water)
    assert len(r_w) < 300 and "\n" not in r_w
    assert "WaterSystem(" in r_w and "n_molecules=512" in r_w

    ala2 = MolecularSystem.alanine_dipeptide(minimize=False)
    assert ala2.names is not None and ala2.names[:2] == ("HH31", "CH3")
    assert ala2.residue_names == ("ACE",) * 6 + ("ALA",) * 10 + ("NME",) * 6
    assert ala2.residue_ids == (1,) * 6 + (2,) * 10 + (3,) * 6
    assert ala2.chain_ids == ("A",) * 22
    r_mol = repr(ala2)
    assert len(r_mol) < 300 and "\n" not in r_mol
    assert "MolecularSystem(" in r_mol and "n_atoms=22" in r_mol


def test_molecular_system_validation_errors() -> None:
    amber = AmberSystem(charges=[0.0, 0.0], sigmas=[0.3, 0.3], epsilons=[0.5, 0.5])
    pos = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    masses = np.array([12.0, 12.0], dtype=np.float64)

    with pytest.raises(TypeError, match="AmberSystem"):
        MolecularSystem(amber="not-amber", positions=pos, masses=masses)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="positions has"):
        MolecularSystem(amber=amber, positions=np.zeros((3, 3)), masses=masses)
    with pytest.raises(ValueError, match="masses"):
        MolecularSystem(amber=amber, positions=pos, masses=np.array([12.0, 0.0]))
    with pytest.raises(ValueError, match="requires a periodic box"):
        MolecularSystem(amber=amber, positions=pos, masses=masses, rc=0.9, electrostatics="spme")
    with pytest.raises(ValueError, match="requires a cutoff"):
        MolecularSystem(
            amber=amber,
            positions=pos,
            masses=masses,
            box=(3.0, 3.0, 3.0),
            electrostatics="ewald",
        )
    with pytest.raises(ValueError, match="rc <= min\\(box\\)/2"):
        MolecularSystem(
            amber=amber,
            positions=pos,
            masses=masses,
            box=(1.5, 1.5, 1.5),
            rc=0.8,
        )
    with pytest.raises(ValueError, match="electrostatics"):
        MolecularSystem(amber=amber, positions=pos, masses=masses, electrostatics="p3m")
    with pytest.raises(ValueError, match="ewald_tol"):
        MolecularSystem(amber=amber, positions=pos, masses=masses, ewald_tol=0.0)


# ---------------------------------------------------------------------------
# I/O helper tests
# ---------------------------------------------------------------------------


def test_xyz_single_and_multiframe_roundtrip(tmp_path: Path) -> None:
    pos0 = np.array([[0.123456, 0.25, 0.5], [1.0, 1.25, 1.5]], dtype=np.float64)
    pos1 = pos0 + np.array([[0.05, -0.02, 0.01], [-0.01, 0.03, 0.04]])
    elems = ["O", "H"]
    box = (2.5, 3.0, 3.5)

    single = tmp_path / "single.xyz"
    write_xyz(single, pos0, elements=elems, box=box, comment="step=0")
    raw_text = single.read_text(encoding="utf-8")
    assert 'Lattice="25.00000000 0.0 0.0 0.0 30.00000000 0.0 0.0 0.0 35.00000000"' in raw_text
    assert "step=0" in raw_text
    assert "O 1.23456000 2.50000000 5.00000000" in raw_text

    pos_r, elems_r, box_r = read_xyz(single)
    assert pos_r.shape == (2, 3)
    assert np.allclose(pos_r, pos0, atol=1e-9)
    assert elems_r == elems
    assert box_r == pytest.approx(box, abs=1e-9)

    # Append second frame and read multi-frame trajectory.
    write_xyz(single, pos1, elements=elems, box=box, comment="step=1", append=True)
    traj, elems_t, box_t = read_xyz(single)
    assert traj.shape == (2, 2, 3)
    assert np.allclose(traj[0], pos0, atol=1e-9)
    assert np.allclose(traj[1], pos1, atol=1e-9)
    assert elems_t == elems
    assert box_t == pytest.approx(box, abs=1e-9)

    # Direct 3D multi-frame write without box.
    nobox = tmp_path / "traj_nobox.xyz"
    write_xyz(nobox, np.stack([pos0, pos1], axis=0))
    traj2, elems2, box2 = read_xyz(nobox)
    assert traj2.shape == (2, 2, 3)
    assert elems2 == ["X", "X"]
    assert box2 is None
    assert np.allclose(traj2[1], pos1, atol=1e-9)


def test_pdb_write_multimodel_and_read_water_reordering(tmp_path: Path) -> None:
    # Write a multi-model PDB and verify CRYST1 appears once and read_pdb_water reads model 1.
    pos0 = np.array(
        [
            [0.5, 0.5, 0.5],
            [0.6, 0.5, 0.5],
            [0.46666, 0.59428, 0.5],
        ],
        dtype=np.float64,
    )
    pos1 = pos0 + 0.1
    pdb_path = tmp_path / "multi.pdb"
    write_pdb(
        pdb_path,
        pos0,
        names=["O", "H1", "H2"],
        elements=["O", "H", "H"],
        residues=[("HOH", 1, "A")] * 3,
        box=(2.5, 2.5, 2.5),
        model=1,
        append=False,
    )
    write_pdb(
        pdb_path,
        pos1,
        names=["O", "H1", "H2"],
        elements=["O", "H", "H"],
        residues=[("HOH", 1, "A")] * 3,
        box=(2.5, 2.5, 2.5),
        model=2,
        append=True,
    )
    text = pdb_path.read_text(encoding="utf-8")
    assert text.count("CRYST1") == 1
    assert "MODEL        1" in text
    assert "MODEL        2" in text
    assert text.count("ENDMDL") == 2

    pos_r, box_r = read_pdb_water(pdb_path)
    assert box_r == pytest.approx((2.5, 2.5, 2.5), abs=1e-4)
    assert np.allclose(pos_r, pos0, atol=1e-4)

    # all_frames=True returns all models as (F, N, 3).
    all_w, box_all = read_pdb_water(pdb_path, all_frames=True)
    assert all_w.shape == (2, 3, 3)
    assert box_all == pytest.approx((2.5, 2.5, 2.5), abs=1e-4)
    assert np.allclose(all_w[0], pos0, atol=1e-4)
    assert np.allclose(all_w[1], pos1, atol=1e-4)

    # General PDB trajectory reader returns (F, N, 3), elements, and box.
    traj_pdb, elems_pdb, box_pdb = read_pdb_trajectory(pdb_path)
    assert traj_pdb.shape == (2, 3, 3)
    assert elems_pdb == ["O", "H", "H"]
    assert box_pdb == pytest.approx((2.5, 2.5, 2.5), abs=1e-4)
    assert np.allclose(traj_pdb[0], pos0, atol=1e-4)
    assert np.allclose(traj_pdb[1], pos1, atol=1e-4)

    # Verify H-O-H ordering in a PDB is normalized to O-H-H.
    hoh_pdb = tmp_path / "hoh.pdb"
    hoh_pos = np.array([pos0[1], pos0[0], pos0[2]], dtype=np.float64)
    write_pdb(hoh_pdb, hoh_pos, names=["HW1", "OW", "HW2"], residues=["SOL"] * 3)
    pos_norm, box_none = read_pdb_water(hoh_pdb)
    assert box_none is None
    assert np.allclose(pos_norm, pos0, atol=1e-4)


def test_io_validation_and_malformed_files(tmp_path: Path) -> None:
    empty_xyz = tmp_path / "empty.xyz"
    empty_xyz.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="No XYZ frames"):
        read_xyz(empty_xyz)

    bad_lattice = tmp_path / "triclinic.xyz"
    bad_lattice.write_text(
        '1\nLattice="10 1 0 0 10 0 0 0 10"\nAr 0.0 0.0 0.0\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="orthorhombic"):
        read_xyz(bad_lattice)

    bad_pdb = tmp_path / "nonwater.pdb"
    write_pdb(bad_pdb, np.zeros((3, 3)), names=["C", "O", "N"], elements=["C", "O", "N"])
    with pytest.raises(ValueError, match="Non-water element"):
        read_pdb_water(bad_pdb)

    triclinic_pdb = tmp_path / "triclinic.pdb"
    triclinic_pdb.write_text(
        "CRYST1   30.000   30.000   30.000  90.00  90.00 120.00 P 1           1\n"
        "ATOM      1  O   HOH A   1       1.000   1.000   1.000  1.00  0.00           O  \n"
        "ATOM      2  H1  HOH A   1       2.000   1.000   1.000  1.00  0.00           H  \n"
        "ATOM      3  H2  HOH A   1       1.000   2.000   1.000  1.00  0.00           H  \n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="orthorhombic"):
        read_pdb_water(triclinic_pdb)

    with pytest.raises(ValueError, match="elements length"):
        write_xyz(tmp_path / "bad.xyz", np.zeros((2, 3)), elements=["Ar"])
    with pytest.raises(ValueError, match="residues length"):
        write_pdb(tmp_path / "bad.pdb", np.zeros((2, 3)), residues=[("HOH", 1)])


def test_unwrap_water_molecules_preserves_whole_and_fixes_pbc_splits() -> None:
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=11)
    assert np.array_equal(unwrap_water_molecules(water.positions, water.box), water.positions)

    box_arr = np.asarray(water.box, dtype=np.float64)
    shifted = water.positions + np.array([0.41, 0.73, 1.19])
    wrapped = np.mod(shifted, box_arr)
    unwrapped = unwrap_water_molecules(wrapped, water.box)

    r1 = np.linalg.norm(unwrapped[1::3] - unwrapped[0::3], axis=1)
    r2 = np.linalg.norm(unwrapped[2::3] - unwrapped[0::3], axis=1)
    assert np.allclose(r1, SPCE_R0_NM, atol=1e-12)
    assert np.allclose(r2, SPCE_R0_NM, atol=1e-12)
    # Periodic coordinates are unchanged modulo the box.
    diff = unwrapped - wrapped
    assert np.allclose(diff / box_arr, np.rint(diff / box_arr), atol=1e-12)

    with pytest.raises(ValueError, match="3\\*M"):
        unwrap_water_molecules(np.zeros((4, 3)), water.box)


def test_molecular_system_evaluate_batch_chunked_and_autodiff() -> None:
    ala2 = MolecularSystem.alanine_dipeptide()
    rng = np.random.default_rng(19)
    batch_size = 10
    coords = ala2.positions[None, :, :] + rng.normal(0.0, 0.01, size=(batch_size, ala2.n_atoms, 3))

    res_ana = ala2.evaluate_batch(coords, precision="float64", device="cuda:0", chunk_size=4)
    res_ad = ala2.evaluate_batch(
        coords, precision="float64", device="cuda:0", autodiff=True, chunk_size=4
    )

    assert res_ana.energies.shape == (batch_size,)
    assert res_ana.forces.shape == (batch_size, ala2.n_atoms, 3)
    assert res_ad.energies.shape == (batch_size,)
    assert res_ad.forces.shape == (batch_size, ala2.n_atoms, 3)

    for idx in range(batch_size):
        ref = amber_energy_forces(coords[idx], ala2.amber, dtype=np.float64, device="cuda:0")
        assert abs(float(res_ana.energies[idx]) - ref.energy) < 1e-12
        assert float(np.max(np.abs(res_ana.forces[idx] - ref.forces))) < 1e-12
        for term_name, ref_val in ref.terms.items():
            assert abs(float(res_ana.terms[term_name][idx]) - ref_val) < 1e-12

    assert float(np.max(np.abs(res_ad.energies - res_ana.energies))) < 1e-12
    rel_ad = float(np.max(np.abs(res_ad.forces - res_ana.forces))) / max(
        1.0, float(np.max(np.abs(res_ana.forces)))
    )
    assert rel_ad < 1e-13

    empty = ala2.evaluate_batch(np.empty((0, ala2.n_atoms, 3)), precision="float64", device="cuda:0")
    assert empty.energies.shape == (0,)
    assert empty.forces.shape == (0, ala2.n_atoms, 3)

    with pytest.raises(ValueError, match="Expected positions of shape"):
        ala2.evaluate_batch(ala2.positions, precision="float64", device="cuda:0")
    with pytest.raises(ValueError, match="chunk_size"):
        ala2.evaluate_batch(coords, precision="float64", device="cuda:0", chunk_size=0)
