"""End-to-end tests for SDK integrators, reporters, and the GPU-resident Simulation engine."""

from __future__ import annotations

import io
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from openmm import app

from atoms.forcefield import AmberSystem
from atoms.sdk.certificates import (
    SPME_THEOREM,
    CertificateReport,
    EwaldCertificate,
    LJForceErrorCertificate,
    NeighborListCertificate,
)
from atoms.sdk.integrators import (
    KB_KJ_MOL_K,
    KJ_MOL_NM3_TO_BAR,
    LangevinIntegrator,
    VerletIntegrator,
)
from atoms.sdk.io import read_pdb_trajectory, read_xyz
from atoms.sdk.reporters import (
    CallbackReporter,
    Reporter,
    SimulationState,
    StateLogger,
    Trajectory,
    TrajectoryReporter,
    load_trajectory,
)
from atoms.sdk.simulation import Simulation, _water_bonded_energy_f64
from atoms.sdk.systems import LJSystem, MolecularSystem, WaterSystem


def _make_periodic_charged_dimers() -> MolecularSystem:
    """Small periodic charged AMBER dimer system for Ewald/SPME simulation tests."""
    positions = np.array(
        [
            [0.40, 0.40, 0.40],
            [0.54, 0.40, 0.40],
            [1.40, 1.40, 1.40],
            [1.54, 1.40, 1.40],
            [0.90, 1.60, 0.60],
            [1.04, 1.60, 0.60],
        ],
        dtype=np.float64,
    )
    amber = AmberSystem(
        charges=[0.4, -0.4, 0.35, -0.35, 0.25, -0.25],
        sigmas=[0.32, 0.30, 0.32, 0.30, 0.32, 0.30],
        epsilons=[0.5, 0.4, 0.5, 0.4, 0.5, 0.4],
        bonds=[
            (0, 1, 0.14, 150000.0),
            (2, 3, 0.14, 150000.0),
            (4, 5, 0.14, 150000.0),
        ],
        exclusions=[(0, 1), (2, 3), (4, 5)],
    )
    masses = np.array([14.0, 16.0, 14.0, 16.0, 14.0, 16.0], dtype=np.float64)
    return MolecularSystem(
        amber=amber,
        positions=positions,
        masses=masses,
        box=(2.4, 2.4, 2.4),
        rc=0.9,
        electrostatics="ewald",
        ewald_tol=5e-4,
        certified_ewald=True,
        elements=("N", "O", "N", "O", "N", "O"),
    )


def test_integrator_validation() -> None:
    v = VerletIntegrator()
    assert v.dt == pytest.approx(0.002)
    with pytest.raises(ValueError, match="dt"):
        VerletIntegrator(dt=0.0)
    with pytest.raises(ValueError, match="dt"):
        VerletIntegrator(dt=-0.001)
    with pytest.raises(TypeError, match="bool"):
        VerletIntegrator(dt=True)  # type: ignore[arg-type]

    lang = LangevinIntegrator()
    assert lang.dt == pytest.approx(0.001)
    assert lang.temperature == pytest.approx(300.0)
    assert lang.friction == pytest.approx(1.0)
    assert lang.seed == 42

    zero_t = LangevinIntegrator(temperature=0.0)
    assert zero_t.temperature == 0.0
    with pytest.raises(ValueError, match="temperature"):
        LangevinIntegrator(temperature=-1.0)
    with pytest.raises(ValueError, match="friction"):
        LangevinIntegrator(friction=0.0)
    with pytest.raises(TypeError, match="bool"):
        LangevinIntegrator(seed=False)  # type: ignore[arg-type]


def test_lj_argon_verlet_nve_autodiff_certify_diagnostics() -> None:
    system = LJSystem.argon(n_side=4)
    # Perturb slightly so minimization has non-zero initial gradient to relax.
    rng = np.random.default_rng(7)
    perturbed = system.positions + rng.normal(0.0, 0.015, size=system.positions.shape)
    system = LJSystem(
        positions=perturbed,
        masses=system.masses,
        box=system.box,
        epsilon=system.epsilon,
        sigma=system.sigma,
        rc=system.rc,
        shifted=system.shifted,
        method=system.method,
        elements=system.elements,
    )

    with Simulation(system, VerletIntegrator(dt=0.002), precision="float64", device="cuda:0") as sim:
        min_info = sim.minimize(max_iter=100, tol=1.0)
        assert math.isfinite(min_info["initial_energy"])
        assert math.isfinite(min_info["final_energy"])
        assert min_info["final_energy"] <= min_info["initial_energy"]
        assert min_info["iterations"] >= 0

        # Autodiff force parity in float64.
        _, f_ana = sim.energy_and_forces()
        f_ad = sim.forces_autodiff()
        max_err = float(np.max(np.abs(f_ana - f_ad)))
        assert max_err < 1e-10, f"LJ f64 autodiff mismatch: {max_err:.3e}"

        # Assign Maxwell-Boltzmann velocities at 94.4 K and check NVE conservation over 50 steps.
        assert sim.set_velocities_to_temperature(94.4, seed=123, remove_com=True) is None
        vel = sim.velocities
        assert vel.shape == (system.n_atoms, 3)
        com_v = np.sum(system.masses[:, None] * vel, axis=0) / float(np.sum(system.masses))
        assert float(np.linalg.norm(com_v)) < 1e-12

        st0 = sim.state(include_potential=True)
        assert st0.temperature_k == pytest.approx(94.4, rel=1e-10)
        assert st0.total_energy is not None

        energies: list[float] = [st0.total_energy]
        cb = CallbackReporter(10, lambda st: energies.append(float(st.total_energy or 0.0)))
        st_end = sim.step(50, reporters=[cb])
        assert st_end.step == 50
        assert st_end.time_ps == pytest.approx(0.1)
        assert len(energies) == 6
        assert st_end.total_energy is not None

        e_arr = np.asarray(energies, dtype=np.float64)
        rel_dev = float(np.max(np.abs(e_arr - e_arr[0])) / max(1.0, abs(e_arr[0])))
        assert rel_dev < 1e-3, f"LJ NVE relative energy drift too large: {rel_dev:.3e}"

        diag = sim.diagnostics()
        assert diag["step"] == 50
        assert diag["precision"] == "float64"
        assert diag["delta_round"] is not None and diag["delta_round"] > 0.0
        assert diag["steps_per_sec"] > 0.0
        assert diag["ns_per_day"] > 0.0

        cert = sim.certify(include_lj_bound=True)
        assert isinstance(cert, CertificateReport)
        assert isinstance(cert.neighbor_list, NeighborListCertificate)
        assert cert.neighbor_list.valid is True
        assert isinstance(cert.lj_force, LJForceErrorCertificate)
        assert cert.lj_force.certified is True
        assert cert.all_valid is True


def test_lj_argon_langevin_nvt() -> None:
    system = LJSystem.argon(n_side=4)
    integrator = LangevinIntegrator(dt=0.002, temperature=94.4, friction=2.0, seed=101)
    with Simulation(system, integrator, precision="float32", device="cuda:0") as sim:
        sim.set_velocities_to_temperature(94.4, seed=11)
        temps: list[float] = []
        cb = CallbackReporter(20, lambda st: temps.append(st.temperature_k))
        st_end = sim.step(100, reporters=[cb])

        assert st_end.step == 100
        assert np.all(np.isfinite(st_end.positions))
        assert np.all(np.isfinite(st_end.velocities))
        assert st_end.potential_energy is not None and math.isfinite(st_end.potential_energy)
        assert len(temps) == 5
        assert all(math.isfinite(t) and 10.0 < t < 400.0 for t in temps)


def test_water_spce_verlet_and_langevin_cuda() -> None:
    water = WaterSystem.spce(n_side=8)
    with Simulation(
        water,
        VerletIntegrator(dt=0.001),
        precision="float32",
        device="cuda:0",
        use_cuda_graph=True,
    ) as sim:
        sim.set_velocities_to_temperature(300.0, seed=5)
        e0, f0 = sim.energy_and_forces()
        assert math.isfinite(e0)
        assert f0.shape == (water.n_atoms, 3)
        assert np.all(np.isfinite(f0))

        st = sim.step(20)
        assert st.step == 20
        assert st.time_ps == pytest.approx(0.02)
        assert st.potential_energy is not None and math.isfinite(st.potential_energy)
        assert st.total_energy is not None and math.isfinite(st.total_energy)
        assert np.all(np.isfinite(st.positions))

        diag = sim.diagnostics()
        assert diag["step"] == 20
        assert diag["oh_overflow"] == 0
        assert diag["delta_round"] is not None and diag["delta_round"] > 0.0
        assert diag["ns_per_day"] > 0.0
        assert diag["wall_ns_per_day"] > 0.0

        cert = sim.certify()
        assert isinstance(cert.neighbor_list, NeighborListCertificate)
        assert cert.neighbor_list.valid is True
        assert cert.neighbor_list.oh_overflow == 0
        assert cert.ewald is None
        assert cert.spme_info is not None
        assert sim._water_stepper is not None
        assert cert.spme_info["alpha"] == pytest.approx(sim._water_stepper.alpha)
        assert cert.spme_info["grid"] == sim._water_stepper.grid
        assert cert.spme_info["order"] == sim._water_stepper.order
        assert cert.spme_info["lean_theorem"] == SPME_THEOREM
        assert cert.all_valid is True

    # Smoke test Langevin NVT on WaterSystem as well.
    with Simulation(
        water,
        LangevinIntegrator(dt=0.001, temperature=300.0, friction=1.0, seed=77),
        precision="float32",
        device="cuda:0",
        use_cuda_graph=True,
    ) as sim_nvt:
        sim_nvt.set_velocities_to_temperature(300.0, seed=7)
        st_nvt = sim_nvt.step(10)
        assert st_nvt.step == 10
        assert np.all(np.isfinite(st_nvt.positions))
        assert math.isfinite(st_nvt.temperature_k) and st_nvt.temperature_k > 0.0
        assert sim_nvt.diagnostics()["oh_overflow"] == 0


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_molecular_ala2_nve_nvt_and_reporters(tmp_path: Path, precision: str) -> None:
    ala2 = MolecularSystem.alanine_dipeptide(minimize=True)

    # 1. NVE Verlet + autodiff parity + StateLogger + TrajectoryReporter (.xyz/.pdb/.npz) + CallbackReporter.
    log_buf = io.StringIO()
    logger = StateLogger(interval=10, stream=log_buf)
    xyz_path = tmp_path / f"ala2_{precision}.xyz"
    pdb_path = tmp_path / f"ala2_{precision}.pdb"
    npz_path = tmp_path / f"ala2_{precision}.npz"

    traj_xyz = TrajectoryReporter(interval=10, path=xyz_path)
    traj_pdb = TrajectoryReporter(interval=20, path=pdb_path)
    traj_npz = TrajectoryReporter(interval=10, path=npz_path)
    cb_steps: list[int] = []
    cb = CallbackReporter(interval=10, fn=lambda st: cb_steps.append(st.step))
    assert isinstance(logger, Reporter)
    assert isinstance(traj_xyz, Reporter)
    assert isinstance(cb, Reporter)
    assert traj_xyz.in_memory is False
    assert traj_pdb.in_memory is False
    assert traj_npz.in_memory is True

    with Simulation(ala2, VerletIntegrator(dt=0.001), precision=precision, device="cuda:0") as sim:
        e_ana, f_ana = sim.energy_and_forces()
        assert math.isfinite(e_ana)
        f_ad = sim.forces_autodiff()
        max_err = float(np.max(np.abs(f_ana - f_ad)))
        if precision == "float64":
            assert max_err < 1e-10, f"Ala2 f64 autodiff parity failed: {max_err:.3e}"
        else:
            assert max_err < 5e-2, f"Ala2 f32 autodiff parity failed: {max_err:.3e}"

        sim.set_velocities_to_temperature(300.0, seed=42)
        st_end = sim.step(40, reporters=[logger, traj_xyz, traj_pdb, traj_npz, cb])
        assert st_end.step == 40
        assert st_end.elements == ala2.elements
        assert st_end.potential_energy is not None and math.isfinite(st_end.potential_energy)
        assert math.isfinite(st_end.temperature_k) and st_end.temperature_k > 0.0

    # .npz was auto-flushed at the end of sim.step() without requiring traj_npz.close().
    assert npz_path.exists()
    assert cb_steps == [10, 20, 30, 40]
    assert traj_xyz.frame_count == 4
    assert len(traj_xyz.positions) == 0
    assert traj_npz.steps == [10, 20, 30, 40]
    assert len(traj_npz.positions) == 4
    assert len(traj_npz.velocities) == 4
    assert len(traj_npz.potential_energies) == 4
    assert len(traj_npz.kinetic_energies) == 4
    assert len(traj_npz.temperatures) == 4

    log_lines = [line for line in log_buf.getvalue().splitlines() if line.strip()]
    # 1 header line + 4 report rows.
    assert len(log_lines) == 5
    assert "step" in log_lines[0] and "ns_per_day" in log_lines[0]

    pos_xyz, elems_xyz, box_xyz = read_xyz(xyz_path)
    assert pos_xyz.shape == (4, ala2.n_atoms, 3)
    assert tuple(elems_xyz) == ala2.elements
    assert box_xyz is None

    pos_pdb, elems_pdb, box_pdb = read_pdb_trajectory(pdb_path)
    assert pos_pdb.shape == (2, ala2.n_atoms, 3)
    assert tuple(elems_pdb) == ala2.elements
    assert box_pdb is None

    with np.load(npz_path) as data:
        assert data["steps"].tolist() == [10, 20, 30, 40]
        assert data["positions"].shape == (4, ala2.n_atoms, 3)
        assert data["velocities"].shape == (4, ala2.n_atoms, 3)
        assert tuple(data["elements"].tolist()) == ala2.elements
        assert "box" not in data
        assert np.all(np.isfinite(data["potential_energies"]))
        assert np.all(np.isfinite(data["kinetic_energies"]))
        assert np.all(np.isfinite(data["temperatures"]))

    # 2. NVT Langevin at 300 K.
    lang = LangevinIntegrator(dt=0.001, temperature=300.0, friction=1.0, seed=99)
    with Simulation(ala2, lang, precision=precision, device="cuda:0") as sim_nvt:
        sim_nvt.set_velocities_to_temperature(300.0, seed=42)
        st_nvt = sim_nvt.step(50)
        assert st_nvt.step == 50
        assert st_nvt.potential_energy is not None and math.isfinite(st_nvt.potential_energy)
        assert math.isfinite(st_nvt.temperature_k) and st_nvt.temperature_k > 0.0
        assert np.all(np.isfinite(st_nvt.positions))
        # Verify temperature formula matches 2 * KE / (3*N * k_B).
        expected_t = (2.0 * st_nvt.kinetic_energy) / (3 * ala2.n_atoms * KB_KJ_MOL_K)
        assert st_nvt.temperature_k == pytest.approx(expected_t, rel=1e-12)


def test_molecular_ewald_and_certify() -> None:
    mol_ewald = _make_periodic_charged_dimers()
    with Simulation(
        mol_ewald,
        VerletIntegrator(dt=0.001),
        precision="float64",
        device="cuda:0",
    ) as sim:
        e_val, f_ana = sim.energy_and_forces()
        assert math.isfinite(e_val)
        f_ad = sim.forces_autodiff()
        max_err = float(np.max(np.abs(f_ana - f_ad)))
        assert max_err < 1e-10, f"Molecular Ewald f64 autodiff mismatch: {max_err:.3e}"

        sim.set_velocities_to_temperature(200.0, seed=13)
        st = sim.step(10)
        assert st.step == 10
        assert st.potential_energy is not None and math.isfinite(st.potential_energy)

        cert = sim.certify()
        assert isinstance(cert, CertificateReport)
        assert cert.neighbor_list is None
        assert isinstance(cert.ewald, EwaldCertificate)
        assert cert.ewald.valid is True
        assert cert.all_valid is True

        cert_oracle = sim.certify(use_oracle_ewald=True)
        assert isinstance(cert_oracle.ewald, EwaldCertificate)
        assert cert_oracle.ewald.source == "lean_oracle"
        assert cert_oracle.ewald.valid is True


def test_molecular_spme_and_water_autodiff() -> None:
    base = _make_periodic_charged_dimers()
    mol_spme = MolecularSystem(
        amber=base.amber,
        positions=base.positions,
        masses=base.masses,
        box=base.box,
        rc=base.rc,
        electrostatics="spme",
        ewald_tol=5e-4,
        elements=base.elements,
    )
    with Simulation(mol_spme, VerletIntegrator(dt=0.001), precision="float64", device="cuda:0") as sim:
        e_val, f_ana = sim.energy_and_forces()
        assert math.isfinite(e_val)
        f_ad = sim.forces_autodiff()
        max_err = float(np.max(np.abs(f_ana - f_ad)))
        assert max_err < 1e-10, f"Molecular SPME f64 autodiff mismatch: {max_err:.3e}"
        st_no_pe = sim.state(include_potential=False)
        assert st_no_pe.potential_energy is None
        assert st_no_pe.total_energy is None
        st = sim.step(5)
        assert st.step == 5
        assert st.potential_energy is not None and math.isfinite(st.potential_energy)
        cert = sim.certify()
        assert cert.ewald is None
        assert cert.spme_info is not None
        assert cert.spme_info["order"] == 5
        assert cert.spme_info["lean_theorem"] == SPME_THEOREM
        assert cert.has_certificates is False
        assert cert.all_valid is False
        assert "NO FORMAL CERTIFICATES" in cert.summary()

    # WaterSystem f64 autodiff parity across SPME + O-O LJ + flexible SPC/E bonded terms.
    water = WaterSystem.spce(n_side=8)
    with Simulation(
        water,
        VerletIntegrator(dt=0.001),
        precision="float64",
        device="cuda:0",
        use_cuda_graph=False,
    ) as sim_w:
        e_w, f_w_ana = sim_w.energy_and_forces()
        assert math.isfinite(e_w)
        f_w_ad = sim_w.forces_autodiff()
        rel_err = float(np.max(np.abs(f_w_ana - f_w_ad)) / np.max(np.abs(f_w_ad)))
        assert rel_err < 1e-12, f"WaterSystem f64 autodiff parity failed: {rel_err:.3e}"


def test_context_manager_closes_cleanly() -> None:
    system = LJSystem.argon(n_side=3)
    with Simulation(system, precision="float32", device="cuda:0") as sim:
        st = sim.step(5)
        assert isinstance(st, SimulationState)
        assert st.step == 5

    # Calling close() a second time is idempotent; stepping after close raises RuntimeError.
    sim.close()
    with pytest.raises(RuntimeError, match="closed"):
        sim.step(1)
    with pytest.raises(RuntimeError, match="closed"):
        _ = sim.positions


def test_set_integrator_nvt_to_nve_handoff_and_dt_change() -> None:
    water = WaterSystem.spce(n_side=8, density_g_cm3=0.997, seed=3)
    nvt = LangevinIntegrator(dt=0.0005, temperature=300.0, friction=2.0, seed=11)
    with Simulation(water, nvt, precision="float32", device="cuda:0") as sim:
        sim.minimize(max_iter=30, tol=100.0)
        sim.set_velocities_to_temperature(300.0, seed=11)
        sim.step(20)

        pos_before = sim.positions
        vel_before = sim.velocities
        step_before = sim.step_count
        time_before = sim.time_ps
        assert step_before == 20
        assert time_before == pytest.approx(0.01)

        # Switch NVT -> NVE preserving positions, velocities, box, and clock.
        sim.set_integrator(VerletIntegrator(dt=0.0005), reset_clock=False)
        assert np.array_equal(sim.positions, pos_before)
        assert np.array_equal(sim.velocities, vel_before)
        assert sim.step_count == step_before
        assert sim.time_ps == pytest.approx(time_before)

        st_nve = sim.step(10)
        assert st_nve.step == 30
        assert st_nve.time_ps == pytest.approx(0.015)
        assert np.all(np.isfinite(st_nve.positions))
        assert sim.diagnostics()["oh_overflow"] == 0

        # Change dt without resetting clock: time_ps must increment from prior time_ps, not jump.
        sim.set_integrator(VerletIntegrator(dt=0.00025), reset_clock=False)
        st_dt2 = sim.step(20)
        assert st_dt2.step == 50
        assert st_dt2.time_ps == pytest.approx(0.020)

        # Reset clock on stage transition.
        sim.set_integrator(VerletIntegrator(dt=0.0005), reset_clock=True)
        assert sim.step_count == 0
        assert sim.time_ps == 0.0
        st_reset = sim.step(10)
        assert st_reset.step == 10
        assert st_reset.time_ps == pytest.approx(0.005)


def test_checkpoint_save_and_load_roundtrip(tmp_path: Path) -> None:
    argon = LJSystem.argon(n_side=4)
    ckpt = tmp_path / "argon_ckpt.npz"
    with Simulation(argon, VerletIntegrator(dt=0.002), precision="float64", device="cuda:0") as sim:
        sim.set_velocities_to_temperature(94.4, seed=21, remove_com=True)
        sim.step(15)
        saved_path = sim.save_checkpoint(ckpt)
        assert saved_path == ckpt and ckpt.exists()

        pos_ref = sim.positions
        vel_ref = sim.velocities
        step_ref = sim.step_count
        time_ref = sim.time_ps
        st_after = sim.step(10)

        # Reload into the same simulation and verify identical continuation.
        sim.load_checkpoint(ckpt)
        assert sim.step_count == step_ref
        assert sim.time_ps == pytest.approx(time_ref)
        assert np.allclose(sim.positions, pos_ref, atol=1e-12)
        assert np.allclose(sim.velocities, vel_ref, atol=1e-12)
        st_replay = sim.step(10)
        assert np.allclose(st_replay.positions, st_after.positions, atol=1e-12)
        assert np.allclose(st_replay.velocities, st_after.velocities, atol=1e-12)

    # Box mismatch raises ValueError.
    argon_big = LJSystem.argon(n_side=4, spacing=0.62)
    with (
        Simulation(argon_big, VerletIntegrator(dt=0.002), precision="float64", device="cuda:0") as sim_bad,
        pytest.raises(ValueError, match="box"),
    ):
        sim_bad.load_checkpoint(ckpt)


def test_water_minimize_oh_overflow_zero_and_certify_fails_on_oh_overflow() -> None:
    water = WaterSystem.spce(n_side=8, density_g_cm3=0.997, seed=0)
    with Simulation(water, VerletIntegrator(dt=0.0005), precision="float32", device="cuda:0") as sim:
        min_info = sim.minimize(max_iter=60, tol=50.0)
        assert min_info["final_energy"] < min_info["initial_energy"]
        assert sim.diagnostics()["oh_overflow"] == 0
        cert_ok = sim.certify()
        assert cert_ok.neighbor_list is not None
        assert cert_ok.neighbor_list.oh_overflow == 0
        assert cert_ok.neighbor_list.valid is True
        assert cert_ok.ewald is None
        assert cert_ok.spme_info is not None
        assert cert_ok.all_valid is True

        # Stretch one O-H bond past r_oh_pad (0.12 nm) and verify fail-closed certification.
        good_pos = sim.positions
        bad_pos = good_pos.copy()
        bad_pos[1] = bad_pos[0] + np.array([0.20, 0.0, 0.0], dtype=bad_pos.dtype)
        sim.set_positions(bad_pos)

        assert sim.diagnostics()["oh_overflow"] == 1
        cert_bad = sim.certify()
        assert cert_bad.neighbor_list is not None
        assert cert_bad.neighbor_list.oh_overflow == 1
        assert cert_bad.neighbor_list.valid is False
        assert cert_bad.all_valid is False
        assert any("oh_overflow" in c for c in cert_bad.neighbor_list.caveats)

        # Restoring valid positions clears oh_overflow cleanly.
        sim.set_positions(good_pos)
        assert sim.diagnostics()["oh_overflow"] == 0
        assert sim.certify().all_valid is True


def test_water_bonded_energy_mic_handles_split_molecules() -> None:
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=5)
    e_intact = _water_bonded_energy_f64(water.positions, box=water.box)
    pos_split = water.positions.copy()
    pos_split[1, 0] += water.box[0]
    pos_split[2, 1] -= water.box[1]
    e_split = _water_bonded_energy_f64(pos_split, box=water.box)
    assert e_split == pytest.approx(e_intact, abs=1e-12)


def test_trajectory_reporter_periodic_npz_metadata_and_skip_potential(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    water = WaterSystem.spce(n_side=8, density_g_cm3=0.997, seed=2)
    npz_path = tmp_path / "water_traj.npz"
    xyz_path = tmp_path / "water_traj.xyz"

    with Simulation(water, VerletIntegrator(dt=0.0005), precision="float32", device="cuda:0") as sim:
        sim.set_velocities_to_temperature(300.0, seed=2)

        # Spy on potential energy evaluation while running with include_potential=False.
        pe_calls = 0
        orig_eval_pe = sim._eval_water_potential_energy

        def _counted_pe(*args: object, **kwargs: object) -> float:
            nonlocal pe_calls
            pe_calls += 1
            return orig_eval_pe(*args, **kwargs)  # type: ignore[arg-type]

        monkeypatch.setattr(sim, "_eval_water_potential_energy", _counted_pe)

        seen_pe: list[float | None] = []
        traj_npz = TrajectoryReporter(interval=5, path=npz_path, include_potential=False)
        traj_xyz = TrajectoryReporter(interval=5, path=xyz_path, include_potential=False)
        cb = CallbackReporter(
            interval=5,
            fn=lambda st: seen_pe.append(st.potential_energy),
            needs_potential=False,
        )
        st_end = sim.step(10, reporters=[traj_npz, traj_xyz, cb])
        assert pe_calls == 0
        assert seen_pe == [None, None]
        assert st_end.potential_energy is None

    # Auto-flushed .npz includes box, elements, and velocities without calling close().
    assert npz_path.exists()
    with np.load(npz_path) as data:
        assert data["steps"].tolist() == [5, 10]
        assert data["positions"].shape == (2, water.n_atoms, 3)
        assert data["velocities"].shape == (2, water.n_atoms, 3)
        assert np.allclose(data["box"], water.box, atol=1e-12)
        assert tuple(data["elements"].tolist()) == water.elements
        assert np.all(np.isnan(data["potential_energies"]))

    # Streaming .xyz used real elements (never 'X') and did not accumulate frames in RAM.
    assert len(traj_xyz.positions) == 0
    assert traj_xyz.frame_count == 2
    pos_xyz, elems_xyz, box_xyz = read_xyz(xyz_path)
    assert pos_xyz.shape == (2, water.n_atoms, 3)
    assert tuple(elems_xyz) == water.elements
    assert "X" not in elems_xyz
    assert box_xyz == pytest.approx(water.box, abs=1e-6)


def test_dof_com_removed_and_state_logger_step_timer() -> None:
    argon = LJSystem.argon(n_side=4)
    with Simulation(argon, VerletIntegrator(dt=0.002), precision="float64", device="cuda:0") as sim:
        sim.set_velocities_to_temperature(100.0, seed=5, remove_com=True)
        st_com = sim.state(include_potential=False)
        expected_ke_com = 0.5 * (3 * argon.n_atoms - 3) * KB_KJ_MOL_K * 100.0
        assert st_com.kinetic_energy == pytest.approx(expected_ke_com, rel=1e-12)
        assert st_com.temperature_k == pytest.approx(100.0, rel=1e-12)

        sim.set_velocities_to_temperature(100.0, seed=5, remove_com=False)
        st_full = sim.state(include_potential=False)
        expected_ke_full = 0.5 * (3 * argon.n_atoms) * KB_KJ_MOL_K * 100.0
        assert st_full.kinetic_energy == pytest.approx(expected_ke_full, rel=1e-12)
        assert st_full.temperature_k == pytest.approx(100.0, rel=1e-12)

        # Simulate a long pre-step delay (e.g. minimization) before sim.step() starts.
        buf = io.StringIO()
        logger = StateLogger(interval=10, stream=buf)
        logger._prev_wall = time.perf_counter() - 60.0
        sim.step(10, reporters=[logger])
        rows = [line for line in buf.getvalue().splitlines() if line.strip()]
        assert len(rows) == 2
        reported_ns_day = float(rows[1].split()[-1])
        # Without on_step_start reset, 0.02 ps / 60 s would be < 0.03 ns/day; with reset it is >> 1.
        assert reported_ns_day > 1.0


def test_ala2_and_water_pdb_trajectory_openmm_reload_zero_warnings(tmp_path: Path) -> None:
    ala2 = MolecularSystem.alanine_dipeptide(minimize=True)
    ala_pdb = tmp_path / "ala2_traj.pdb"
    with Simulation(ala2, VerletIntegrator(dt=0.001), precision="float64", device="cuda:0") as sim:
        sim.set_velocities_to_temperature(300.0, seed=4)
        st = sim.step(20, reporters=[TrajectoryReporter(interval=10, path=ala_pdb)])
        assert st.names == ala2.names
        assert st.residue_names == ala2.residue_names
        assert st.residue_ids == ala2.residue_ids
        assert st.chain_ids == ala2.chain_ids

    # Written PDB records preserve exact atom names, residue names, residue IDs, and chains.
    model1_atoms = [
        line for line in ala_pdb.read_text(encoding="utf-8").splitlines() if line.startswith("ATOM  ")
    ][:22]
    assert tuple(line[12:16].strip() for line in model1_atoms) == ala2.names
    assert tuple(line[17:20].strip() for line in model1_atoms) == ala2.residue_names
    assert tuple(int(line[22:26].strip()) for line in model1_atoms) == ala2.residue_ids
    assert tuple(line[21:22].strip() for line in model1_atoms) == ala2.chain_ids

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        pdb = app.PDBFile(str(ala_pdb))
    assert len(caught) == 0, f"Unexpected OpenMM PDBFile warnings: {[str(w.message) for w in caught]}"
    assert pdb.topology.getNumAtoms() == 22
    assert pdb.getNumFrames() == 2
    loaded_atoms = list(pdb.topology.atoms())
    assert tuple(a.residue.name for a in loaded_atoms) == ala2.residue_names
    assert tuple(int(a.residue.id) for a in loaded_atoms) == ala2.residue_ids
    assert tuple(a.residue.chain.id for a in loaded_atoms) == ala2.chain_ids

    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=1)
    water_pdb = tmp_path / "water_traj.pdb"
    with Simulation(water, VerletIntegrator(dt=0.0005), precision="float32", device="cuda:0") as sim_w:
        sim_w.step(10, reporters=[TrajectoryReporter(interval=5, path=water_pdb, include_potential=False)])
    with warnings.catch_warnings(record=True) as caught_w:
        warnings.simplefilter("always")
        pdb_w = app.PDBFile(str(water_pdb))
    assert len(caught_w) == 0
    assert pdb_w.topology.getNumAtoms() == water.n_atoms
    assert pdb_w.getNumFrames() == 2
    w_atoms = list(pdb_w.topology.atoms())
    assert tuple(a.name for a in w_atoms[:3]) == ("O", "H1", "H2")
    assert tuple(a.residue.name for a in w_atoms[:3]) == ("HOH", "HOH", "HOH")


def test_langevin_and_verlet_checkpoint_continuation_all_systems(tmp_path: Path) -> None:
    # 1. LJSystem: bit-exact continuation for both Verlet and Langevin into a fresh Simulation.
    argon = LJSystem.argon(n_side=4)
    for label, integ in (
        ("lj_verlet", VerletIntegrator(dt=0.002)),
        ("lj_langevin", LangevinIntegrator(dt=0.002, temperature=94.4, friction=2.0, seed=17)),
    ):
        ckpt = tmp_path / f"{label}.npz"
        with Simulation(argon, integ, precision="float64", device="cuda:0") as sim1:
            sim1.set_velocities_to_temperature(94.4, seed=5)
            sim1.step(10)
            sim1.save_checkpoint(ckpt)
            st_ref = sim1.step(10)
        with Simulation(argon, integ, precision="float64", device="cuda:0") as sim2:
            sim2.load_checkpoint(ckpt)
            st_chk = sim2.step(10)
        assert float(np.max(np.abs(st_ref.positions - st_chk.positions))) == 0.0
        assert float(np.max(np.abs(st_ref.velocities - st_chk.velocities))) == 0.0

    # 2. MolecularSystem: bit-exact continuation including after set_integrator(reset_clock=True).
    ala2 = MolecularSystem.alanine_dipeptide(minimize=True)
    lang_mol = LangevinIntegrator(dt=0.001, temperature=300.0, friction=1.5, seed=29)
    ckpt_mol = tmp_path / "ala2_langevin_reset.npz"
    with Simulation(ala2, lang_mol, precision="float64", device="cuda:0") as sim1:
        sim1.set_velocities_to_temperature(300.0, seed=3)
        sim1.step(12)
        sim1.set_integrator(lang_mol, reset_clock=True)
        assert sim1.step_count == 0
        sim1.step(5)
        sim1.save_checkpoint(ckpt_mol)
        st_ref = sim1.step(10)
    with np.load(ckpt_mol) as data:
        assert int(data["step_count"].item()) == 5
        assert int(data["rng_counter"].item()) == 17
    with Simulation(ala2, lang_mol, precision="float64", device="cuda:0") as sim2:
        sim2.load_checkpoint(ckpt_mol)
        st_chk = sim2.step(10)
    assert float(np.max(np.abs(st_ref.positions - st_chk.positions))) == 0.0
    assert float(np.max(np.abs(st_ref.velocities - st_chk.velocities))) == 0.0

    # 3. WaterSystem: OBABO increments rng_counter by 2 per step; reload stays synchronized.
    water = WaterSystem.spce(n_side=8, seed=0)
    lang_w = LangevinIntegrator(dt=0.0005, temperature=300.0, friction=2.0, seed=31)
    ckpt_w = tmp_path / "water_langevin.npz"
    with Simulation(water, lang_w, precision="float64", device="cuda:0") as sim1:
        sim1.set_velocities_to_temperature(300.0, seed=9)
        sim1.step(8)
        sim1.save_checkpoint(ckpt_w)
        st_ref = sim1.step(8)
    with np.load(ckpt_w) as data:
        assert int(data["step_count"].item()) == 8
        assert int(data["rng_counter"].item()) == 16
    with Simulation(water, lang_w, precision="float64", device="cuda:0") as sim2:
        sim2.load_checkpoint(ckpt_w)
        st_chk = sim2.step(8)
    # SPME GPU atomicAdd in B-spline spreading introduces at most ~1 ULP in float64 forces.
    assert float(np.max(np.abs(st_ref.positions - st_chk.positions))) < 1e-12
    assert float(np.max(np.abs(st_ref.velocities - st_chk.velocities))) < 1e-11

    # 4. Legacy checkpoint without rng_counter falls back cleanly to step_count.
    legacy_ckpt = tmp_path / "legacy_ala2.npz"
    with np.load(ckpt_mol) as data:
        np.savez(
            legacy_ckpt,
            positions=data["positions"],
            velocities=data["velocities"],
            step_count=data["step_count"],
            time_ps=data["time_ps"],
        )
    with Simulation(ala2, lang_mol, precision="float64", device="cuda:0") as sim_leg:
        sim_leg.load_checkpoint(legacy_ckpt)
        assert int(sim_leg._step_ctr.numpy()[0]) == 5


def test_load_trajectory_roundtrip_npz_xyz_and_pdb(tmp_path: Path) -> None:
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=3)
    npz_path = tmp_path / "traj.npz"
    xyz_path = tmp_path / "traj.xyz"
    pdb_path = tmp_path / "traj.pdb"

    with Simulation(water, VerletIntegrator(dt=0.0005), precision="float64", device="cuda:0") as sim:
        sim.set_velocities_to_temperature(300.0, seed=3)
        sim.step(
            15,
            reporters=[
                TrajectoryReporter(interval=5, path=npz_path),
                TrajectoryReporter(interval=5, path=xyz_path),
                TrajectoryReporter(interval=5, path=pdb_path),
            ],
        )

    t_npz = load_trajectory(npz_path)
    t_xyz = load_trajectory(xyz_path)
    t_pdb = load_trajectory(pdb_path)

    for traj in (t_npz, t_xyz, t_pdb):
        assert isinstance(traj, Trajectory)
        assert traj.n_frames == 3
        assert traj.n_atoms == water.n_atoms
        assert traj.positions.shape == (3, water.n_atoms, 3)
        assert traj.box == pytest.approx(water.box, abs=1e-4)
        assert traj.elements == water.elements
        assert "Trajectory(" in repr(traj) and "\n" not in repr(traj)

    assert t_npz.steps is not None and t_npz.steps.tolist() == [5, 10, 15]
    assert t_npz.times_ps is not None and np.allclose(t_npz.times_ps, [0.0025, 0.005, 0.0075])
    assert t_npz.velocities is not None and t_npz.velocities.shape == (3, water.n_atoms, 3)
    assert t_npz.potential_energies is not None and np.all(np.isfinite(t_npz.potential_energies))
    assert t_npz.kinetic_energies is not None and np.all(np.isfinite(t_npz.kinetic_energies))
    assert t_npz.temperatures_k is not None and np.all(np.isfinite(t_npz.temperatures_k))

    assert np.allclose(t_xyz.positions, t_npz.positions, atol=1e-7)
    assert np.allclose(t_pdb.positions, t_npz.positions, atol=1e-4)

    # Extended-XYZ comment headers recover steps, times_ps, and potential_energies.
    assert t_xyz.steps is not None and t_xyz.steps.tolist() == [5, 10, 15]
    assert t_xyz.times_ps is not None and np.allclose(t_xyz.times_ps, t_npz.times_ps, atol=1e-6)
    assert t_xyz.potential_energies is not None and np.allclose(
        t_xyz.potential_energies, t_npz.potential_energies, atol=1e-5
    )

    # XYZ without E_pot (include_potential=False) recovers steps and times_ps with potential_energies=None.
    xyz_no_pe = tmp_path / "traj_no_pe.xyz"
    with Simulation(water, VerletIntegrator(dt=0.0005), precision="float64", device="cuda:0") as sim2:
        sim2.step(10, reporters=[TrajectoryReporter(interval=5, path=xyz_no_pe, include_potential=False)])
    t_xyz_no_pe = load_trajectory(xyz_no_pe)
    assert t_xyz_no_pe.steps is not None and t_xyz_no_pe.steps.tolist() == [5, 10]
    assert t_xyz_no_pe.times_ps is not None and np.allclose(t_xyz_no_pe.times_ps, [0.0025, 0.005])
    assert t_xyz_no_pe.potential_energies is None

    # Plain XYZ with no metadata comment keeps steps/times_ps/potential_energies as None.
    plain_xyz = tmp_path / "plain.xyz"
    plain_xyz.write_text("1\nplain comment\nAr 1.0 2.0 3.0\n", encoding="utf-8")
    t_plain = load_trajectory(plain_xyz)
    assert t_plain.steps is None
    assert t_plain.times_ps is None
    assert t_plain.potential_energies is None

    with pytest.raises(ValueError, match="Unsupported trajectory extension"):
        load_trajectory(tmp_path / "traj.dcd")


def test_water_cpu_float32_fails_fast_and_default_dt() -> None:
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=0)
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="precision='float64'"):
        Simulation(water, precision="float32", device="cpu")
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"Expected fail-fast < 0.5 s, took {elapsed:.3f} s"

    with Simulation(water, precision="float64", device="cuda:0") as sim_w:
        assert sim_w.integrator.dt == pytest.approx(0.0005)
    ala2 = MolecularSystem.alanine_dipeptide(minimize=False)
    with Simulation(ala2, precision="float64", device="cuda:0") as sim_m:
        assert sim_m.integrator.dt == pytest.approx(0.001)
    argon = LJSystem.argon(n_side=4)
    with Simulation(argon, precision="float64", device="cuda:0") as sim_lj:
        assert sim_lj.integrator.dt == pytest.approx(0.002)


def test_water_pbc_wrapped_unwrap_and_autodiff_parity() -> None:
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=9)
    box_arr = np.asarray(water.box, dtype=np.float64)

    # Translate molecules across box faces (whole) and wrap atom-by-atom (PBC-split across faces).
    shift = np.array([0.33, 0.59, 0.91], dtype=np.float64)
    shifted_whole = water.positions + shift
    wrapped = np.mod(shifted_whole, box_arr)
    raw_oh = np.linalg.norm(wrapped[1::3] - wrapped[0::3], axis=1)
    assert float(np.max(raw_oh)) > 0.5 * min(water.box)

    water_whole = WaterSystem(positions=shifted_whole, box=water.box, rc=water.rc, tol=water.tol)
    water_wrapped = WaterSystem(positions=wrapped, box=water.box, rc=water.rc, tol=water.tol)

    with (
        Simulation(water_whole, precision="float64", device="cuda:0") as sim_ref,
        Simulation(water_wrapped, precision="float64", device="cuda:0") as sim_wrap,
    ):
        e_ref, f_ref = sim_ref.energy_and_forces()
        ad_ref = sim_ref.forces_autodiff()

        e_wrap, f_wrap = sim_wrap.energy_and_forces()
        ad_wrap = sim_wrap.forces_autodiff()

        assert sim_wrap.diagnostics()["oh_overflow"] == 0
        assert abs(e_wrap - e_ref) < 1e-11
        f_scale = max(1.0, float(np.max(np.abs(f_ref))))
        assert float(np.max(np.abs(f_wrap - f_ref))) / f_scale < 1e-11
        assert float(np.max(np.abs(ad_wrap - ad_ref))) / f_scale < 1e-11
        assert float(np.max(np.abs(ad_wrap - f_wrap))) / f_scale < 1e-11

        # Also verify Simulation.set_positions() auto-unwraps PBC-split snapshots.
        sim_ref.set_positions(wrapped)
        e_set, f_set = sim_ref.energy_and_forces()
        ad_set = sim_ref.forces_autodiff()
        assert sim_ref.diagnostics()["oh_overflow"] == 0
        assert abs(e_set - e_ref) < 1e-11
        assert float(np.max(np.abs(f_set - f_ref))) / f_scale < 1e-11
        assert float(np.max(np.abs(ad_set - f_set))) / f_scale < 1e-11


def test_water_oh_overflow_emits_runtime_warning() -> None:
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=4)
    with Simulation(water, precision="float64", device="cuda:0") as sim:
        stretched = sim.positions.copy()
        d_oh = stretched[1] - stretched[0]
        stretched[1] = stretched[0] + (d_oh / np.linalg.norm(d_oh)) * 0.16
        sim.set_positions(stretched)
        assert sim.diagnostics()["oh_overflow"] > 0
        with pytest.warns(RuntimeWarning, match="r_oh_pad"):
            sim.energy_and_forces()


def test_trajectory_reporter_saves_and_roundtrips_forces(tmp_path: Path) -> None:
    ala2 = MolecularSystem.alanine_dipeptide()
    npz_with = tmp_path / "with_forces.npz"
    npz_without = tmp_path / "without_forces.npz"
    captured_forces: list[np.ndarray] = []

    rep_with = TrajectoryReporter(interval=3, path=npz_with, save_forces=True)
    rep_without = TrajectoryReporter(interval=3, path=npz_without, save_forces=False)
    cb = CallbackReporter(interval=3, fn=lambda st: captured_forces.append(st.forces.copy()))

    with Simulation(ala2, VerletIntegrator(dt=0.001), precision="float64", device="cuda:0") as sim:
        sim.set_velocities_to_temperature(300.0, seed=5)
        sim.step(9, reporters=[rep_with, rep_without, cb])

    assert len(rep_with.forces) == 3
    assert len(rep_without.forces) == 0

    t_with = load_trajectory(npz_with)
    t_without = load_trajectory(npz_without)

    assert t_with.forces is not None
    assert t_with.forces.shape == (3, ala2.n_atoms, 3)
    assert "has_forces=True" in repr(t_with)
    for idx, f_state in enumerate(captured_forces):
        assert np.array_equal(t_with.forces[idx], f_state)

    assert t_without.forces is None
    assert "has_forces=False" in repr(t_without)


def _harmonic_pair_restraint(
    i: int,
    j: int,
    r0: float,
    k: float,
) -> object:
    def _fn(pos: np.ndarray, box: tuple[float, float, float] | None) -> tuple[float, np.ndarray]:
        diff = pos[j] - pos[i]
        if box is not None:
            box_arr = np.asarray(box, dtype=np.float64)
            diff = diff - box_arr * np.rint(diff / box_arr)
        r = float(np.linalg.norm(diff))
        e = 0.5 * k * (r - r0) ** 2
        f = np.zeros_like(pos, dtype=np.float64)
        if r > 0.0:
            grad = k * (r - r0) * (diff / r)
            f[i] = grad
            f[j] = -grad
        return e, f

    return _fn


def test_custom_forces_restraint_energy_minimize_and_nve() -> None:
    # 1. MolecularSystem (Ala2): restraint between CH3(1) and NME-CH3(18)
    ala2 = MolecularSystem.alanine_dipeptide()
    r_init = float(np.linalg.norm(ala2.positions[18] - ala2.positions[1]))
    r_target = r_init - 0.12
    restraint = _harmonic_pair_restraint(1, 18, r0=r_target, k=2000.0)

    with Simulation(ala2, VerletIntegrator(dt=0.0005), precision="float64", device="cuda:0") as sim_base:
        e_base, f_base = sim_base.energy_and_forces()

    with Simulation(
        ala2,
        VerletIntegrator(dt=0.00025),
        precision="float64",
        device="cuda:0",
        custom_forces=[restraint],  # type: ignore[list-item]
    ) as sim:
        e_extra, f_extra = restraint(ala2.positions, None)  # type: ignore[operator]
        e_tot, f_tot = sim.energy_and_forces()
        assert e_tot == pytest.approx(e_base + e_extra, rel=1e-12, abs=1e-12)
        assert float(np.max(np.abs(f_tot - (f_base + f_extra)))) < 1e-12

        min_info = sim.minimize(max_iter=80, tol=5.0)
        assert min_info["final_energy"] < min_info["initial_energy"]
        r_after = float(np.linalg.norm(sim.positions[18] - sim.positions[1]))
        assert abs(r_after - r_target) < abs(r_init - r_target)

        # Symplectic NVE conservation with harmonic restraint active.
        sim.set_velocities_to_temperature(150.0, seed=13)
        st0 = sim.state(include_potential=True)
        assert st0.total_energy is not None
        energies: list[float] = [st0.total_energy]
        sim.step(
            120,
            reporters=[
                CallbackReporter(
                    interval=20,
                    fn=lambda st: energies.append(float(st.total_energy or 0.0)),
                )
            ],
        )
        drift = max(abs(e - energies[0]) for e in energies)
        assert drift < 0.05, f"Biased Ala2 NVE energy drift too large: {drift:.4e} kJ/mol"

        # Langevin NVT with custom force stays finite.
        sim.set_integrator(LangevinIntegrator(dt=0.0005, temperature=300.0, friction=2.0, seed=4))
        st_nvt = sim.step(20)
        assert st_nvt.potential_energy is not None and math.isfinite(st_nvt.potential_energy)

    # 2. LJSystem (Argon): add_custom_force() dynamically and verify NVE conservation.
    argon = LJSystem.argon(n_side=4)
    box_arr = np.asarray(argon.box, dtype=np.float64)
    d0 = argon.positions[1] - argon.positions[0]
    d0 -= box_arr * np.rint(d0 / box_arr)
    lj_rest = _harmonic_pair_restraint(0, 1, r0=float(np.linalg.norm(d0)) + 0.05, k=500.0)
    with Simulation(argon, VerletIntegrator(dt=0.001), precision="float64", device="cuda:0") as sim_lj:
        sim_lj.add_custom_force(lj_rest)  # type: ignore[arg-type]
        sim_lj.set_velocities_to_temperature(80.0, seed=17)
        st0_lj = sim_lj.state(include_potential=True)
        assert st0_lj.total_energy is not None
        st1_lj = sim_lj.step(50)
        assert st1_lj.total_energy is not None
        assert abs(st1_lj.total_energy - st0_lj.total_energy) < 0.05

    # 3. WaterSystem: custom force NVE conservation on GPU f32 fast path and f64 path.
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=8)
    d_oo = water.positions[3] - water.positions[0]
    d_oo -= np.asarray(water.box) * np.rint(d_oo / np.asarray(water.box))
    w_rest = _harmonic_pair_restraint(0, 3, r0=float(np.linalg.norm(d_oo)) - 0.04, k=400.0)
    with Simulation(
        water,
        VerletIntegrator(dt=0.000125),
        precision="float64",
        device="cuda:0",
        custom_forces=[w_rest],  # type: ignore[list-item]
    ) as sim_w:
        sim_w.set_velocities_to_temperature(100.0, seed=21)
        st0_w = sim_w.state(include_potential=True)
        assert st0_w.total_energy is not None
        st1_w = sim_w.step(40)
        assert st1_w.total_energy is not None
        assert abs(st1_w.total_energy - st0_w.total_energy) < 0.1

    with Simulation(
        water,
        VerletIntegrator(dt=0.0005),
        precision="float32",
        device="cuda:0",
        custom_forces=[w_rest],  # type: ignore[list-item]
    ) as sim_w32:
        sim_w32.set_velocities_to_temperature(100.0, seed=21)
        st_w32 = sim_w32.step(10)
        assert st_w32.potential_energy is not None and math.isfinite(st_w32.potential_energy)


def test_zero_copy_wp_and_dlpack_views() -> None:
    systems = [
        LJSystem.argon(n_side=4),
        WaterSystem.spce(n_side=4, spacing=0.6, seed=2),
        MolecularSystem.alanine_dipeptide(),
    ]
    for sys in systems:
        with Simulation(sys, precision="float32", device="cuda:0") as sim:
            sim.set_velocities_to_temperature(200.0, seed=6)
            assert isinstance(sim.positions_wp, wp.array)
            assert isinstance(sim.velocities_wp, wp.array)
            assert isinstance(sim.forces_wp, wp.array)
            assert str(sim.positions_wp.device) == "cuda:0"

            pos_dl = wp.from_dlpack(sim.positions_dlpack())
            vel_dl = wp.from_dlpack(sim.velocities_dlpack())
            frc_dl = wp.from_dlpack(sim.forces_dlpack())

            assert pos_dl.shape == (sys.n_atoms, 3)
            assert vel_dl.shape == (sys.n_atoms, 3)
            assert frc_dl.shape == (sys.n_atoms, 3)
            assert np.array_equal(pos_dl.numpy(), sim.positions)
            assert np.array_equal(vel_dl.numpy(), sim.velocities)
            assert np.array_equal(frc_dl.numpy(), sim.forces)


def test_energy_terms_sum_matches_energy_and_forces() -> None:
    # 1. LJSystem (shifted=True and shifted=False with non-zero LRC)
    for shifted in (True, False):
        argon = LJSystem.argon(n_side=4, shifted=shifted)
        with Simulation(argon, precision="float64", device="cuda:0") as sim:
            terms = sim.energy_terms()
            e_ref, _ = sim.energy_and_forces()
            assert set(terms.keys()) == {"lj", "lrc", "total"}
            if shifted:
                assert terms["lrc"] == 0.0
            else:
                assert terms["lrc"] < 0.0
            assert terms["lj"] + terms["lrc"] == pytest.approx(terms["total"], rel=1e-12, abs=1e-12)
            assert terms["total"] == pytest.approx(e_ref, rel=1e-12, abs=1e-12)

    # 2. WaterSystem
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=12)
    with Simulation(water, precision="float64", device="cuda:0") as sim:
        terms = sim.energy_terms()
        e_ref, _ = sim.energy_and_forces()
        assert set(terms.keys()) == {"spme", "lj", "bonded", "total"}
        assert terms["spme"] + terms["lj"] + terms["bonded"] == pytest.approx(
            terms["total"], rel=1e-12, abs=1e-12
        )
        assert terms["total"] == pytest.approx(e_ref, rel=1e-12, abs=1e-12)

    # 3. MolecularSystem (cutoff + custom force, Ewald, SPME)
    ala2 = MolecularSystem.alanine_dipeptide()
    rest = _harmonic_pair_restraint(1, 18, r0=0.4, k=100.0)
    with Simulation(
        ala2,
        precision="float64",
        device="cuda:0",
        custom_forces=[rest],  # type: ignore[list-item]
    ) as sim:
        terms = sim.energy_terms()
        e_ref, _ = sim.energy_and_forces()
        expected = {
            "bond",
            "angle",
            "dihedral",
            "lj",
            "coulomb",
            "lj14",
            "coulomb14",
            "custom",
            "total",
        }
        assert set(terms.keys()) == expected
        sum_parts = sum(v for k, v in terms.items() if k != "total")
        assert sum_parts == pytest.approx(terms["total"], rel=1e-12, abs=1e-12)
        assert terms["total"] == pytest.approx(e_ref, rel=1e-12, abs=1e-12)

    dimers_ewald = _make_periodic_charged_dimers()
    with Simulation(dimers_ewald, precision="float64", device="cuda:0") as sim:
        terms = sim.energy_terms()
        e_ref, _ = sim.energy_and_forces()
        assert "ewald" in terms and "spme" not in terms
        sum_parts = sum(v for k, v in terms.items() if k != "total")
        assert sum_parts == pytest.approx(terms["total"], rel=1e-12, abs=1e-12)
        assert terms["total"] == pytest.approx(e_ref, rel=1e-12, abs=1e-12)

    dimers_spme = MolecularSystem(
        amber=dimers_ewald.amber,
        positions=dimers_ewald.positions,
        masses=dimers_ewald.masses,
        box=dimers_ewald.box,
        rc=dimers_ewald.rc,
        electrostatics="spme",
        ewald_tol=dimers_ewald.ewald_tol,
    )
    with Simulation(dimers_spme, precision="float64", device="cuda:0") as sim:
        terms = sim.energy_terms()
        e_ref, _ = sim.energy_and_forces()
        assert "spme" in terms and "ewald" not in terms
        sum_parts = sum(v for k, v in terms.items() if k != "total")
        assert sum_parts == pytest.approx(terms["total"], rel=1e-12, abs=1e-12)
        assert terms["total"] == pytest.approx(e_ref, rel=1e-12, abs=1e-12)

    # Verify periodic Ewald and SPME evaluate_batch match single-frame Simulation.
    batch_coords = np.stack([dimers_ewald.positions, dimers_ewald.positions + 0.01], axis=0)
    for mol_sys, elec_key in ((dimers_ewald, "ewald"), (dimers_spme, "spme")):
        b_res = mol_sys.evaluate_batch(batch_coords, precision="float64", device="cuda:0")
        assert elec_key in b_res.terms
        with Simulation(mol_sys, precision="float64", device="cuda:0") as sim:
            for idx in range(2):
                sim.set_positions(batch_coords[idx])
                e_s, f_s = sim.energy_and_forces()
                assert float(b_res.energies[idx]) == pytest.approx(e_s, rel=1e-12, abs=1e-12)
                assert float(np.max(np.abs(b_res.forces[idx] - f_s))) < 1e-11


def test_lj_validation_set_velocities_margin_error_and_clean_diagnostics() -> None:
    argon = LJSystem.argon(n_side=4)
    with Simulation(argon, VerletIntegrator(dt=0.002), precision="float32", device="cuda:0") as sim:
        pos_before = sim.positions

        # set_positions() rejects exact overlap and periodic-image overlap without mutating state.
        bad_same = pos_before.copy()
        bad_same[1] = bad_same[0]
        with pytest.raises(ValueError, match="Overlapping atoms"):
            sim.set_positions(bad_same)
        assert np.array_equal(sim.positions, pos_before)

        bad_pbc = pos_before.copy()
        bad_pbc[2] = bad_pbc[0] + np.array([argon.box[0], 0.0, 0.0], dtype=bad_pbc.dtype)
        with pytest.raises(ValueError, match="Overlapping atoms"):
            sim.set_positions(bad_pbc)
        assert np.array_equal(sim.positions, pos_before)

        # set_velocities() errors always reference "velocities", never "positions".
        v_nan = np.zeros((argon.n_atoms, 3), dtype=np.float64)
        v_nan[0, 1] = np.nan
        with pytest.raises(ValueError, match="velocities") as exc_nan:
            sim.set_velocities(v_nan)
        assert "positions" not in str(exc_nan.value)

        with pytest.raises(ValueError, match="velocities") as exc_shape:
            sim.set_velocities(np.zeros((argon.n_atoms + 1, 3), dtype=np.float64))
        assert "positions" not in str(exc_shape.value)

        with pytest.raises(ValueError, match="velocities") as exc_ndim:
            sim.set_velocities(np.zeros((argon.n_atoms, 2), dtype=np.float64))
        assert "positions" not in str(exc_ndim.value)

        # LJSystem diagnostics omit water-only oh_overflow and align delta_round with certify().
        diag = sim.diagnostics()
        cert = sim.certify()
        assert "oh_overflow" not in diag
        assert cert.neighbor_list is not None
        assert cert.neighbor_list.oh_overflow is None
        assert "oh_overflow" not in cert.summary()
        assert diag["delta_round"] == cert.neighbor_list.delta_round
        assert diag["budget_delta_round"] is not None
        assert diag["budget_delta_round"] >= diag["delta_round"]

    # Huge unwrapped coordinates in float32 produce an actionable SDK error (no wrap_positions=True).
    huge = LJSystem(
        positions=argon.positions + 1e6,
        masses=argon.masses,
        box=argon.box,
        epsilon=argon.epsilon,
        sigma=argon.sigma,
        rc=argon.rc,
        elements=argon.elements,
    )
    with pytest.raises(ValueError) as exc_huge:
        Simulation(huge, VerletIntegrator(dt=0.002), precision="float32", device="cuda:0")
    msg = str(exc_huge.value)
    assert "wrap_positions=True" not in msg
    assert "system.wrapped()" in msg
    assert "precision='float64'" in msg

    # Calling huge.wrapped() resolves the float32 rounding-margin error cleanly.
    with Simulation(huge.wrapped(), VerletIntegrator(dt=0.002), precision="float32", device="cuda:0") as sim_ok:
        st = sim_ok.step(5)
        assert st.step == 5
        assert sim_ok.certify().all_valid is True


def test_lj_unwrapped_positions_image_flags_and_checkpoint(tmp_path: Path) -> None:
    box = (2.5, 2.5, 2.5)
    pos0 = np.array([[2.3, 0.2, 1.0], [0.2, 2.3, 1.0]], dtype=np.float64)
    vel0 = np.array([[5.0, -4.0, 0.0], [-6.0, 5.0, 2.5]], dtype=np.float64)
    # Zero epsilon gives exact constant-velocity free drift across multiple box boundaries.
    free_sys = LJSystem(
        positions=pos0,
        masses=39.948,
        box=box,
        epsilon=0.0,
        sigma=0.34,
        rc=0.8,
        method="verlet",
    )
    dt = 0.01
    n_steps = 200  # t = 2.0 ps -> dx = +10.0 nm (+4 boxes), dy = -8.0 nm (-3/-4 boxes)

    for use_graph in (True, False):
        with Simulation(
            free_sys,
            VerletIntegrator(dt=dt),
            precision="float64",
            device="cuda:0",
            use_cuda_graph=use_graph,
        ) as sim:
            sim.set_velocities(vel0)
            sim.step(n_steps)

            wrapped = sim.positions
            img = sim.image_flags
            unwrapped = sim.unwrapped_positions
            expected = pos0 + vel0 * (n_steps * dt)

            assert np.all(wrapped >= 0.0) and np.all(wrapped < 2.5)
            assert img.dtype == np.int64 and img.shape == (2, 3)
            assert int(img[0, 0]) == 4
            assert int(img[0, 1]) == -4
            assert int(img[1, 0]) == -5
            assert int(img[1, 1]) == 4
            assert np.allclose(unwrapped, expected, atol=1e-11, rtol=1e-11)

            # Checkpoint round-trip preserves image_flags and unwrapped_positions exactly.
            ckpt = tmp_path / f"drift_graph_{int(use_graph)}.npz"
            sim.save_checkpoint(ckpt)
            with Simulation(
                free_sys,
                VerletIntegrator(dt=dt),
                precision="float64",
                device="cuda:0",
                use_cuda_graph=use_graph,
            ) as sim2:
                sim2.load_checkpoint(ckpt)
                assert np.array_equal(sim2.image_flags, img)
                assert np.allclose(sim2.unwrapped_positions, unwrapped, atol=1e-12)
                sim2.step(50)
                expected2 = pos0 + vel0 * ((n_steps + 50) * dt)
                assert np.allclose(sim2.unwrapped_positions, expected2, atol=1e-11, rtol=1e-11)

            # set_positions resets image_flags to zeros.
            sim.set_positions(pos0)
            assert np.array_equal(sim.image_flags, np.zeros((2, 3), dtype=np.int64))
            assert np.allclose(sim.unwrapped_positions, pos0, atol=1e-12)

    # Non-periodic MolecularSystem: image_flags raises ValueError; unwrapped_positions returns positions.
    ala2 = MolecularSystem.alanine_dipeptide(minimize=False)
    with Simulation(ala2, precision="float64", device="cuda:0") as sim_mol:
        with pytest.raises(ValueError, match="periodic"):
            _ = sim_mol.image_flags
        assert np.array_equal(sim_mol.unwrapped_positions, sim_mol.positions)


def test_trajectory_reporter_image_flags_and_to_trajectory(tmp_path: Path) -> None:
    box = (2.5, 2.5, 2.5)
    pos0 = np.array([[2.3, 0.2, 1.0], [0.2, 2.3, 1.0]], dtype=np.float64)
    vel0 = np.array([[5.0, -4.0, 0.0], [-6.0, 5.0, 2.5]], dtype=np.float64)
    free_sys = LJSystem(
        positions=pos0,
        masses=39.948,
        box=box,
        epsilon=0.0,
        sigma=0.34,
        rc=0.8,
        method="verlet",
    )
    dt = 0.01
    n_steps = 200
    interval = 25
    npz_path = tmp_path / "drift_traj.npz"
    xyz_path = tmp_path / "drift_stream.xyz"

    traj_mem = TrajectoryReporter(interval=interval)
    traj_npz = TrajectoryReporter(interval=interval, path=npz_path)
    traj_stream = TrajectoryReporter(interval=interval, path=xyz_path)
    cb_unwrapped: list[np.ndarray] = []
    cb = CallbackReporter(interval=interval, fn=lambda st: cb_unwrapped.append(st.unwrapped_positions))

    with Simulation(free_sys, VerletIntegrator(dt=dt), precision="float64", device="cuda:0") as sim:
        sim.set_velocities(vel0)
        final_state = sim.step(n_steps, reporters=[traj_mem, traj_npz, traj_stream, cb])

        assert final_state.image_flags is not None
        assert np.array_equal(final_state.image_flags, sim.image_flags)
        assert np.allclose(final_state.unwrapped_positions, sim.unwrapped_positions, atol=1e-12)

    t_mem = traj_mem.to_trajectory()
    t_npz = load_trajectory(npz_path)
    expected_steps = np.arange(interval, n_steps + 1, interval, dtype=np.int64)
    expected_unwrapped = pos0[None, :, :] + (expected_steps[:, None, None] * dt) * vel0[None, :, :]

    for traj in (t_mem, t_npz):
        assert isinstance(traj, Trajectory)
        assert traj.n_frames == len(expected_steps)
        assert traj.n_atoms == 2
        assert traj.steps is not None and np.array_equal(traj.steps, expected_steps)
        assert traj.box == pytest.approx(box)
        assert traj.image_flags is not None
        assert traj.image_flags.dtype == np.int64
        assert traj.image_flags.shape == (len(expected_steps), 2, 3)
        assert np.any(traj.image_flags != 0)
        assert np.allclose(traj.unwrapped_positions, expected_unwrapped, atol=1e-11, rtol=1e-11)

    assert np.array_equal(t_mem.image_flags, t_npz.image_flags)
    assert np.allclose(np.stack(cb_unwrapped, axis=0), expected_unwrapped, atol=1e-11, rtol=1e-11)

    with pytest.raises(RuntimeError, match="in_memory=False"):
        traj_stream.to_trajectory()

    # Non-periodic trajectory keeps image_flags=None and returns positions from unwrapped_positions.
    ala2 = MolecularSystem.alanine_dipeptide(minimize=False)
    traj_ala = TrajectoryReporter(interval=5)
    with Simulation(ala2, VerletIntegrator(dt=0.001), precision="float64", device="cuda:0") as sim_ala:
        st_ala = sim_ala.step(10, reporters=[traj_ala])
        assert st_ala.image_flags is None
        assert np.array_equal(st_ala.unwrapped_positions, st_ala.positions)
    t_ala = traj_ala.to_trajectory()
    assert t_ala.image_flags is None
    assert np.array_equal(t_ala.unwrapped_positions, t_ala.positions)


def _reference_lj_virial_and_pressure_bar(
    positions: np.ndarray,
    velocities: np.ndarray,
    masses: np.ndarray,
    box: tuple[float, float, float],
    epsilon: float,
    sigma: float,
    rc: float,
    shifted: bool,
) -> tuple[float, float]:
    n = positions.shape[0]
    box_arr = np.asarray(box, dtype=np.float64)
    w = 0.0
    rc2 = rc * rc
    sig2 = sigma * sigma
    for i in range(n):
        diff = positions[i + 1 :] - positions[i]
        diff -= box_arr * np.rint(diff / box_arr)
        r2 = np.sum(diff * diff, axis=1)
        mask = (r2 > 0.0) & (r2 <= rc2)
        if np.any(mask) and epsilon > 0.0 and sigma > 0.0:
            sr2 = sig2 / r2[mask]
            sr6 = sr2 * sr2 * sr2
            w += float(np.sum(24.0 * epsilon * (2.0 * sr6 * sr6 - sr6)))

    ke = 0.5 * float(np.sum(masses[:, None] * (velocities * velocities)))
    vol = box[0] * box[1] * box[2]
    if shifted or n == 0 or epsilon == 0.0 or sigma == 0.0:
        p_lrc = 0.0
    else:
        rho = n / vol
        sr = sigma / rc
        p_lrc = (
            (16.0 / 3.0)
            * math.pi
            * (rho**2)
            * epsilon
            * (sigma**3)
            * ((2.0 / 3.0) * (sr**9) - (sr**3))
        )
    p_bar = ((2.0 * ke + w) / (3.0 * vol) + p_lrc) * KJ_MOL_NM3_TO_BAR
    return w, p_bar


def test_lj_virial_and_pressure_bar_matches_numpy_reference() -> None:
    base = LJSystem.argon(n_side=4, spacing=0.65)
    rng = np.random.default_rng(123)
    perturbed = base.positions + rng.normal(0.0, 0.02, size=base.positions.shape)

    for shifted in (True, False):
        for method in ("verlet", "cell_list", "naive"):
            sys_lj = LJSystem(
                positions=perturbed,
                masses=base.masses,
                box=base.box,
                epsilon=base.epsilon,
                sigma=base.sigma,
                rc=base.rc,
                shifted=shifted,
                method=method,
                elements=base.elements,
            )
            with Simulation(sys_lj, VerletIntegrator(dt=0.002), precision="float64", device="cuda:0") as sim:
                sim.set_velocities_to_temperature(94.4, seed=7)
                vel = sim.velocities
                w_ref, p_ref = _reference_lj_virial_and_pressure_bar(
                    sim.positions,
                    vel,
                    base.masses,
                    base.box,
                    base.epsilon,
                    base.sigma,
                    base.rc,
                    shifted,
                )
                w_gpu = sim.virial_kj_mol()
                p_gpu = sim.pressure_bar()
                assert w_gpu == pytest.approx(w_ref, rel=1e-10, abs=1e-10)
                assert p_gpu == pytest.approx(p_ref, rel=1e-10, abs=1e-10)

    # Shifted vs unshifted pressure differs by exact analytical P_LRC * KJ_MOL_NM3_TO_BAR.
    s_shift = LJSystem(
        positions=perturbed,
        masses=base.masses,
        box=base.box,
        epsilon=base.epsilon,
        sigma=base.sigma,
        rc=base.rc,
        shifted=True,
    )
    s_unshift = LJSystem(
        positions=perturbed,
        masses=base.masses,
        box=base.box,
        epsilon=base.epsilon,
        sigma=base.sigma,
        rc=base.rc,
        shifted=False,
    )
    with (
        Simulation(s_shift, precision="float64", device="cuda:0") as sim_s,
        Simulation(s_unshift, precision="float64", device="cuda:0") as sim_u,
    ):
        sim_s.set_velocities_to_temperature(94.4, seed=7)
        sim_u.set_velocities_to_temperature(94.4, seed=7)
        assert sim_u.pressure_bar() < sim_s.pressure_bar()

    # Non-LJ and non-periodic systems raise NotImplementedError cleanly.
    water = WaterSystem.spce(n_side=4, spacing=0.6, seed=1)
    with (
        Simulation(water, precision="float64", device="cuda:0") as sim_w,
        pytest.raises(NotImplementedError, match="LJSystem"),
    ):
        sim_w.pressure_bar()

    ala2 = MolecularSystem.alanine_dipeptide(minimize=False)
    with (
        Simulation(ala2, precision="float64", device="cuda:0") as sim_m,
        pytest.raises(NotImplementedError, match="periodic"),
    ):
        sim_m.pressure_bar()


def test_certify_binds_strictly_to_executed_path_and_flags() -> None:
    # 1. Non-Verlet LJSystem must not emit a Verlet NeighborListCertificate even if r_skin is set.
    base = LJSystem.argon(n_side=6)
    for method in ("cell_list", "naive"):
        sys_non_verlet = LJSystem(
            positions=base.positions,
            masses=base.masses,
            box=base.box,
            epsilon=base.epsilon,
            sigma=base.sigma,
            rc=base.rc,
            method=method,
            r_skin=0.1,
            elements=base.elements,
        )
        with Simulation(sys_non_verlet, precision="float64", device="cuda:0") as sim:
            cert = sim.certify()
            assert cert.neighbor_list is None
            assert cert.has_certificates is False
            assert cert.all_valid is False
            assert cert.provenance is not None
            assert cert.provenance["execution_method"] == method
            assert sim.diagnostics()["delta_round"] is None
            json.dumps(cert.to_dict(), allow_nan=False)

            with pytest.raises(ValueError, match="use_oracle_ewald"):
                sim.certify(use_oracle_ewald=True)
            with pytest.raises(ValueError, match="include_lj_bound"):
                sim.certify(r_min=0.3)
            with pytest.raises(ValueError, match="include_lj_bound"):
                sim.certify(n_neighbors=12)

    # 2. Verlet LJSystem with 3x3x3 cell grid (n_side=6) sets uses_cell_grid=True.
    with Simulation(base, precision="float32", device="cuda:0") as sim_v:
        cert_v = sim_v.certify()
        assert cert_v.neighbor_list is not None
        assert cert_v.neighbor_list.uses_cell_grid is True
        assert cert_v.neighbor_list.valid is True
        assert cert_v.all_valid is True
        assert cert_v.provenance is not None
        assert cert_v.provenance["execution_method"] == "verlet"
        assert cert_v.provenance["budget_delta_round"] is not None
        json.dumps(cert_v.to_dict(), allow_nan=False)

    # 3. WaterSystem rejects include_lj_bound=True and use_oracle_ewald=True,
    # discloses direct/tiled screening + molecule-level rc_mol lift, and populates provenance.
    water = WaterSystem.spce(n_side=8, seed=0)
    with Simulation(water, precision="float32", device="cuda:0") as sim_w:
        cert_w = sim_w.certify()
        assert cert_w.neighbor_list is not None
        assert cert_w.neighbor_list.uses_cell_grid is False
        assert cert_w.neighbor_list.valid is True
        assert any("rc_mol" in c and "oh_overflow" in c for c in cert_w.neighbor_list.caveats)
        assert any("direct/tiled" in c for c in cert_w.neighbor_list.caveats)
        assert cert_w.provenance is not None
        assert cert_w.provenance["system_kind"] == "water"
        assert cert_w.provenance["execution_method"] == "spme_fast_f32_cuda"
        json.dumps(cert_w.to_dict(), allow_nan=False)

        with pytest.raises(ValueError, match="homogeneous LJSystem"):
            sim_w.certify(include_lj_bound=True)
        with pytest.raises(ValueError, match="use_oracle_ewald"):
            sim_w.certify(use_oracle_ewald=True)

    # 4. MolecularSystem heuristic Ewald (certified_ewald=False) emits ewald_info & all_valid=False.
    dimers = _make_periodic_charged_dimers()
    dimers_heur = MolecularSystem(
        amber=dimers.amber,
        positions=dimers.positions,
        masses=dimers.masses,
        box=dimers.box,
        rc=dimers.rc,
        electrostatics="ewald",
        ewald_tol=dimers.ewald_tol,
        certified_ewald=False,
        elements=dimers.elements,
    )
    with Simulation(dimers_heur, precision="float64", device="cuda:0") as sim_he:
        cert_he = sim_he.certify()
        assert cert_he.ewald is None
        assert cert_he.ewald_info is not None
        assert cert_he.ewald_info["certified"] is False
        assert cert_he.has_certificates is False
        assert cert_he.all_valid is False
        assert "HEURISTIC EWALD ONLY" in cert_he.summary()
        assert cert_he.provenance is not None
        assert cert_he.provenance["execution_method"] == "amber_ewald"
        json.dumps(cert_he.to_dict(), allow_nan=False)

        with pytest.raises(ValueError, match="use_oracle_ewald"):
            sim_he.certify(use_oracle_ewald=True)

    # 5. MolecularSystem cutoff & SPME reject use_oracle_ewald=True and serialize cleanly.
    ala2 = MolecularSystem.alanine_dipeptide(minimize=False)
    with Simulation(ala2, precision="float64", device="cuda:0") as sim_c:
        cert_c = sim_c.certify()
        assert cert_c.has_certificates is False
        assert cert_c.all_valid is False
        assert cert_c.provenance is not None
        assert cert_c.provenance["execution_method"] == "amber_cutoff"
        json.dumps(cert_c.to_dict(), allow_nan=False)
        with pytest.raises(ValueError, match="use_oracle_ewald"):
            sim_c.certify(use_oracle_ewald=True)


def test_certify_lj_large_n_rmin_user_bounds_and_custom_forces() -> None:
    # N = 4 * 9^3 = 2916 > 2048: inject a close pair at 0.15 nm and confirm no N > 2048 bypass.
    big = LJSystem.argon(n_side=9)
    assert big.n_atoms == 2916
    pos_close = big.positions.copy()
    pos_close[1] = pos_close[0] + np.array([0.15, 0.0, 0.0], dtype=np.float64)

    for method in ("verlet", "cell_list"):
        sys_close = LJSystem(
            positions=pos_close,
            masses=big.masses,
            box=big.box,
            epsilon=big.epsilon,
            sigma=big.sigma,
            rc=big.rc,
            method=method,
            elements=big.elements,
        )
        with Simulation(sys_close, precision="float64", device="cuda:0") as sim:
            cert = sim.certify(include_lj_bound=True)
            assert cert.lj_force is not None
            assert cert.lj_force.certified is True
            assert cert.lj_force.include_diff_d is True
            assert cert.lj_force.r_min == pytest.approx(0.15, abs=1e-9)
            assert cert.lj_force.n_neighbors >= 1
            assert any("a_d = 0" in c and "O(u * L)" in c for c in cert.lj_force.caveats)
            assert cert.provenance is not None
            assert cert.provenance["r_min_source"] == "measured"
            assert cert.provenance["n_neighbors_source"] == "measured"
            json.dumps(cert.to_dict(), allow_nan=False)

            live_nb = cert.lj_force.n_neighbors
            # Weak user-supplied r_min (> live_r_min) or n_neighbors (< live_max_nb) must fail.
            with pytest.raises(ValueError, match="r_min"):
                sim.certify(include_lj_bound=True, r_min=0.20)
            with pytest.raises(ValueError, match="n_neighbors"):
                sim.certify(include_lj_bound=True, n_neighbors=max(1, live_nb - 1))

            # Conservative user-supplied overrides succeed and record "user" provenance.
            cert_user = sim.certify(include_lj_bound=True, r_min=0.14, n_neighbors=live_nb + 4)
            assert cert_user.lj_force is not None
            assert cert_user.lj_force.r_min == pytest.approx(0.14)
            assert cert_user.lj_force.n_neighbors == live_nb + 4
            assert cert_user.provenance is not None
            assert cert_user.provenance["r_min_source"] == "user"
            assert cert_user.provenance["n_neighbors_source"] == "user"
            json.dumps(cert_user.to_dict(), allow_nan=False)

    # Zero-epsilon LJSystem rejects include_lj_bound=True with ValueError (not OracleError).
    free_lj = LJSystem(
        positions=np.array([[0.2, 0.2, 0.2], [0.8, 0.2, 0.2]], dtype=np.float64),
        masses=39.948,
        box=(3.0, 3.0, 3.0),
        epsilon=0.0,
        sigma=0.34,
        rc=0.8,
    )
    with (
        Simulation(free_lj, precision="float64", device="cuda:0") as sim_free,
        pytest.raises(ValueError, match="sigma and epsilon"),
    ):
        sim_free.certify(include_lj_bound=True)

    # Custom forces are disclosed in CertificateReport and block include_lj_bound=True.
    small = LJSystem.argon(n_side=4)
    rest = _harmonic_pair_restraint(0, 1, r0=0.4, k=100.0)
    with Simulation(
        small,
        precision="float64",
        device="cuda:0",
        custom_forces=[rest],  # type: ignore[list-item]
    ) as sim_cf:
        cert_cf = sim_cf.certify()
        assert cert_cf.custom_forces_count == 1
        assert cert_cf.all_valid is True
        assert "1 UNVERIFIED CUSTOM FORCE(S)" in cert_cf.summary()
        assert "outside Lean's verified boundary" in cert_cf.summary()
        d_cf = cert_cf.to_dict()
        assert d_cf["custom_forces_count"] == 1
        assert d_cf["provenance"]["custom_forces_count"] == 1
        json.dumps(d_cf, allow_nan=False)

        with pytest.raises(ValueError, match="custom_forces"):
            sim_cf.certify(include_lj_bound=True)


def test_python_ux_polish_ergonomics_and_reprs(tmp_path: Path) -> None:
    import os
    import subprocess
    import sys

    import atoms
    from atoms import (
        AmberResult,
        BatchedAmberResult,
        EwaldResult,
        LJResult,
        SPMEResult,
        VerletResult,
    )

    # 1. Default import + simulation run emits zero NVIDIA Warp INFO spam; ATOMS_VERBOSE=1 enables it.
    probe = (
        "import atoms; "
        "sys_lj = atoms.LJSystem.argon(n_side=4); "
        "sim = atoms.Simulation(sys_lj, precision='float32'); "
        "sim.step(2); sim.close(); print('OK')"
    )
    env_quiet = {k: v for k, v in os.environ.items() if k != "ATOMS_VERBOSE"}
    proc_quiet = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env_quiet,
        check=True,
    )
    assert proc_quiet.stdout.strip() == "OK"
    assert "Warp " not in proc_quiet.stdout
    assert "Module atoms_" not in proc_quiet.stdout

    env_verbose = {**env_quiet, "ATOMS_VERBOSE": "1"}
    proc_verbose = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env_verbose,
        check=True,
    )
    assert "Warp " in proc_verbose.stdout

    # 2. device="auto", single-reporter step(), len(reporter)/len(traj), kinetic_energy & temperature_k.
    system = LJSystem.argon(n_side=4)
    buf = io.StringIO()
    logger = StateLogger(interval=5, stream=buf)
    traj_rep = TrajectoryReporter(interval=5, path=tmp_path / "ux.npz", include_potential=False)
    cb_rep = CallbackReporter(5, lambda _st: None)

    with Simulation(system, VerletIntegrator(dt=0.002), precision="float32") as sim:
        assert sim.device in ("cuda:0", "cpu")
        assert sim.set_velocities_to_temperature(94.4, seed=7) is None

        st_init = sim.state(include_potential=False)
        assert sim.kinetic_energy == pytest.approx(st_init.kinetic_energy, rel=1e-12)
        assert sim.temperature_k == pytest.approx(st_init.temperature_k, rel=1e-12)
        assert st_init.n_atoms == system.n_atoms

        # Single reporter passed without list wrapper.
        st_mid = sim.step(10, reporters=logger)
        assert st_mid.step == 10
        assert "step" in buf.getvalue()

        # Single TrajectoryReporter (which defines __len__) also works without list wrapper.
        st_end = sim.step(10, reporters=traj_rep)
        assert st_end.step == 20
        assert len(traj_rep) == 2
        assert traj_rep.temperatures_k == traj_rep.temperatures
        traj = traj_rep.to_trajectory()
        assert len(traj) == 2

        # Compact single-line reprs (< 200 chars) on SDK objects.
        open_sim_repr = repr(sim)
        assert "closed=True" not in open_sim_repr
        for obj in (st_init, st_end, sim, logger, traj_rep, cb_rep, sim.certify()):
            r = repr(obj)
            assert "\n" not in r
            assert len(r) < 200

    assert "closed=True" in repr(sim)
    assert len(repr(sim)) < 200

    # 3. MolecularSystem.evaluate_batch default device="auto" + core dataclass compact reprs.
    mol = _make_periodic_charged_dimers()
    assert "rc=0.9," in repr(mol)
    batch_coords = np.stack([mol.positions, mol.positions + 0.01], axis=0)
    batch_res = mol.evaluate_batch(batch_coords, precision="float32")
    assert isinstance(batch_res, BatchedAmberResult)

    core_objs = [
        mol.amber,
        batch_res,
        LJResult(energy=-1.5, lrc=-0.1, forces=np.zeros((10, 3))),
        VerletResult(
            positions=np.zeros((10, 3)),
            velocities=np.zeros((10, 3)),
            forces=np.zeros((10, 3)),
        ),
        AmberResult(energy=2.5, terms={"bond": 1.0, "lj": 1.5}, forces=np.zeros((10, 3))),
        EwaldResult(energy=-3.0, terms={"real": -2.0, "recip": -1.0}, forces=np.zeros((10, 3))),
        SPMEResult(energy=-3.0, terms={"real": -2.0, "recip": -1.0}, forces=np.zeros((10, 3))),
    ]
    for obj in core_objs:
        r = repr(obj)
        assert "\n" not in r
        assert len(r) < 200

    assert atoms.__version__
