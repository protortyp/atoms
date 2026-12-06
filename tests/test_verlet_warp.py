"""GPU differential, conservation, reversibility, and error tests for Velocity-Verlet."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from atoms.integrator import (
    VerletBuffers,
    verlet_step,
    verlet_step1_wp,
    verlet_step2_wp,
    verlet_step_wp,
)
from atoms.lj import lj_energy_forces, lj_energy_forces_wp
from atoms.oracle import verlet_step as oracle_verlet_step


def _make_fcc_lattice(nx: int, ny: int, nz: int, spacing: float) -> tuple[np.ndarray, list[float]]:
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    pts = [
        (np.array([ix, iy, iz], dtype=np.float64) + b) * spacing
        for ix in range(nx)
        for iy in range(ny)
        for iz in range(nz)
        for b in basis
    ]
    return np.array(pts, dtype=np.float64), [nx * spacing, ny * spacing, nz * spacing]


# ---------------------------------------------------------------------------
# Group 1: Single-step & Multi-step Trajectory vs atoms-oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-12), (np.float32, 1e-5)])
@pytest.mark.parametrize("method", ["naive", "cell_list"])
@pytest.mark.parametrize("use_scalar_mass", [False, True])
def test_verlet_single_step_matches_oracle(
    dtype: type[np.floating],
    atol: float,
    method: str,
    use_scalar_mass: bool,
) -> None:
    box = [10.0, 10.0, 10.0]
    pos = np.array(
        [
            [1.0, 1.0, 1.0],
            [2.4, 1.1, 1.2],
            [1.2, 2.5, 1.0],
            [9.6, 1.3, 1.1],
            [5.0, 5.2, 4.9],
            [5.4, 6.4, 5.1],
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(11)
    vel = rng.uniform(-0.4, 0.4, size=pos.shape)
    masses_seq = [1.5] * len(pos) if use_scalar_mass else [1.0, 2.2, 0.8, 3.1, 1.4, 2.0]
    masses_arg: float | list[float] = 1.5 if use_scalar_mass else masses_seq
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 3.0, "shifted": False}
    dt = 0.005

    f0 = lj_energy_forces(pos, box=box, **lj_params, method="naive", dtype=np.float64).forces
    oracle_res = oracle_verlet_step(
        pos.tolist(), vel.tolist(), f0.tolist(), masses_seq, dt, box=box, lj=lj_params
    )

    gpu_lj = verlet_step(
        pos,
        vel,
        f0,
        masses_arg,
        dt,
        box=box,
        wrap_positions=False,
        lj=lj_params,
        method=method,
        dtype=dtype,
        device="cuda:0",
    )
    assert np.allclose(gpu_lj.positions, oracle_res["positions"], atol=atol, rtol=0.0)
    assert np.allclose(gpu_lj.velocities, oracle_res["velocities"], atol=atol, rtol=0.0)
    assert np.allclose(gpu_lj.forces, oracle_res["forces"], atol=atol, rtol=0.0)

    gpu_fn = verlet_step(
        pos,
        vel,
        f0,
        masses_arg,
        dt,
        box=None,
        wrap_positions=False,
        forces_next=oracle_res["forces"],
        dtype=dtype,
        device="cuda:0",
    )
    assert np.allclose(gpu_fn.positions, oracle_res["positions"], atol=atol, rtol=0.0)
    assert np.allclose(gpu_fn.velocities, oracle_res["velocities"], atol=atol, rtol=0.0)
    assert np.allclose(gpu_fn.forces, oracle_res["forces"], atol=atol, rtol=0.0)


def test_verlet_20_step_trajectory_matches_oracle() -> None:
    rng = np.random.default_rng(23)
    pos, box = _make_fcc_lattice(2, 2, 2, spacing=2.5)  # 32 atoms
    pos = pos + rng.uniform(-0.15, 0.15, size=pos.shape)
    vel = rng.normal(scale=0.3, size=pos.shape)
    masses = rng.uniform(0.8, 2.5, size=len(pos)).tolist()
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 1.6, "shifted": True}
    dt = 0.004

    f0 = lj_energy_forces(pos, box=box, **lj_params, method="naive", dtype=np.float64).forces
    o_pos, o_vel, o_f = pos.tolist(), vel.tolist(), f0.tolist()
    w_pos, w_vel, w_f = pos.copy(), vel.copy(), f0.copy()

    for _ in range(20):
        o_res = oracle_verlet_step(o_pos, o_vel, o_f, masses, dt, box=box, lj=lj_params)
        w_res = verlet_step(
            w_pos, w_vel, w_f, masses, dt, box=box, lj=lj_params, method="cell_list", dtype=np.float64
        )
        o_pos, o_vel, o_f = o_res["positions"], o_res["velocities"], o_res["forces"]
        w_pos, w_vel, w_f = w_res.positions, w_res.velocities, w_res.forces

        assert np.allclose(w_pos, o_pos, atol=1e-11, rtol=0.0)
        assert np.allclose(w_vel, o_vel, atol=1e-11, rtol=0.0)
        assert np.allclose(w_f, o_f, atol=1e-11, rtol=0.0)


# ---------------------------------------------------------------------------
# Group 2: Wrapping, Momentum, Time-Reversibility, NVE Conservation
# ---------------------------------------------------------------------------


def test_verlet_wrap_positions_option() -> None:
    box = [10.0, 10.0, 10.0]
    pos = np.array([[9.99, 0.01, 5.0], [1.5, 9.98, 5.0]], dtype=np.float64)
    vel = np.array([[2.0, -3.0, 0.5], [-1.0, 4.0, -0.2]], dtype=np.float64)
    masses = [1.0, 1.5]
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 3.0, "shifted": False}
    f0 = lj_energy_forces(pos, box=box, **lj_params).forces

    unwrapped = verlet_step(pos, vel, f0, masses, 0.05, box=box, wrap_positions=False, lj=lj_params)
    wrapped = verlet_step(pos, vel, f0, masses, 0.05, box=box, wrap_positions=True, lj=lj_params)

    assert np.any(unwrapped.positions >= 10.0) or np.any(unwrapped.positions < 0.0)
    assert np.all(wrapped.positions >= 0.0)
    assert np.all(wrapped.positions < 10.0)
    assert np.allclose(wrapped.velocities, unwrapped.velocities, atol=1e-12, rtol=0.0)
    assert np.allclose(wrapped.forces, unwrapped.forces, atol=1e-12, rtol=0.0)
    box_arr = np.array(box)
    diff = wrapped.positions - unwrapped.positions
    diff -= box_arr * np.rint(diff / box_arr)
    assert np.allclose(diff, 0.0, atol=1e-12)


def test_verlet_momentum_conservation_and_time_reversibility() -> None:
    rng = np.random.default_rng(101)
    pos, box = _make_fcc_lattice(2, 2, 2, spacing=2.4)
    pos = pos + rng.uniform(-0.1, 0.1, size=pos.shape)
    vel0 = rng.normal(scale=0.35, size=pos.shape) + np.array([0.2, -0.1, 0.15])
    masses = rng.uniform(0.7, 2.3, size=len(pos))
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 1.5, "shifted": True}
    dt = 0.003

    f0 = lj_energy_forces(pos, box=box, **lj_params, method="naive", dtype=np.float64).forces
    p0 = np.sum(masses[:, None] * vel0, axis=0)

    for method in ("naive", "cell_list"):
        bufs = VerletBuffers.from_numpy(
            pos, vel0, f0, masses, box=box, rc=lj_params["rc"], dtype=np.float64, device="cuda:0"
        )
        n_steps = 40
        for _ in range(n_steps):
            verlet_step_wp(
                bufs.pos,
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt,
                box=box,
                lj=lj_params,
                method=method,
                cell_buffers=bufs.cell_buffers,
            )
        p_end = np.sum(masses[:, None] * bufs.vel.numpy(), axis=0)
        assert np.allclose(p_end, p0, atol=1e-12, rtol=0.0)

        # Reverse velocities and integrate n_steps backward
        neg_vel = wp.array(-bufs.vel.numpy(), dtype=wp.vec3d, device="cuda:0")
        bufs.vel = neg_vel
        for _ in range(n_steps):
            verlet_step_wp(
                bufs.pos,
                bufs.vel,
                bufs.forces,
                bufs.masses,
                dt,
                box=box,
                lj=lj_params,
                method=method,
                cell_buffers=bufs.cell_buffers,
            )
        recovered_vel = -bufs.vel.numpy()
        assert np.allclose(bufs.pos.numpy(), pos, atol=1e-11, rtol=0.0)
        assert np.allclose(recovered_vel, vel0, atol=1e-11, rtol=0.0)
        assert np.allclose(bufs.forces.numpy(), f0, atol=1e-11, rtol=0.0)


def test_verlet_nve_energy_conservation_and_hook_split() -> None:
    # 3 x 3 x 3 FCC -> 108 atoms, Argon-like shifted LJ
    rng = np.random.default_rng(7)
    pos, box = _make_fcc_lattice(3, 3, 3, spacing=1.6)
    vel = rng.normal(scale=0.35, size=pos.shape)
    vel -= np.mean(vel, axis=0, keepdims=True)
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 1.6, "shifted": True}
    dt = 0.001

    init_lj = lj_energy_forces(pos, box=box, **lj_params, method="cell_list", dtype=np.float64)
    bufs = VerletBuffers.from_numpy(
        pos, vel, init_lj.forces, masses=1.0, box=box, rc=lj_params["rc"], dtype=np.float64
    )

    # Verify split verlet_step1_wp / lj_energy_forces_wp / verlet_step2_wp matches verlet_step_wp
    pos_b = wp.array(pos, dtype=wp.vec3d, device="cuda:0")
    vel_b = wp.array(vel, dtype=wp.vec3d, device="cuda:0")
    f_b = wp.array(init_lj.forces, dtype=wp.vec3d, device="cuda:0")
    verlet_step1_wp(pos_b, vel_b, f_b, 1.0, dt, box=box, wrap_positions=True)
    lj_energy_forces_wp(pos_b, f_b, compute_energy=False, box=box, **lj_params, method="cell_list")
    verlet_step2_wp(vel_b, f_b, 1.0, dt)

    step_ref = verlet_step(
        pos, vel, init_lj.forces, 1.0, dt, box=box, wrap_positions=True, lj=lj_params, method="cell_list"
    )
    assert np.allclose(pos_b.numpy(), step_ref.positions, atol=1e-14, rtol=0.0)
    assert np.allclose(vel_b.numpy(), step_ref.velocities, atol=1e-14, rtol=0.0)

    # 800-step NVE run
    ke0 = 0.5 * float(np.sum(vel * vel))
    e0 = ke0 + init_lj.energy
    energies = [e0]
    for step_idx in range(800):
        sample = (step_idx + 1) % 40 == 0
        verlet_step_wp(
            bufs.pos,
            bufs.vel,
            bufs.forces,
            bufs.masses,
            dt,
            box=box,
            wrap_positions=True,
            lj=lj_params,
            energy_wp=bufs.energy,
            compute_energy=sample,
            method="cell_list",
            cell_buffers=bufs.cell_buffers,
        )
        if sample:
            v_now = bufs.vel.numpy()
            ke = 0.5 * float(np.sum(v_now * v_now))
            pe = float(bufs.energy.numpy()[0])
            energies.append(ke + pe)

    e_arr = np.array(energies)
    rel_drift = float(np.max(np.abs(e_arr - e0)) / abs(e0))
    assert rel_drift < 1e-4


def test_verlet_empty_and_validation_errors() -> None:
    empty = verlet_step(
        [], [], [], [], 0.01, forces_next=[], dtype=np.float64, device="cuda:0"
    )
    assert empty.positions.shape == (0, 3)

    pos = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]
    vel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    forces = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 2.5, "shifted": False}

    with pytest.raises(ValueError, match="not both"):
        verlet_step(pos, vel, forces, 1.0, 0.01, lj=lj_params, forces_next=forces)
    with pytest.raises(ValueError, match="Must provide either"):
        verlet_step(pos, vel, forces, 1.0, 0.01)
    with pytest.raises(ValueError, match="equal lengths"):
        verlet_step(pos, vel[:1], forces, 1.0, 0.01, forces_next=forces)
    with pytest.raises(ValueError, match="masses"):
        verlet_step(pos, vel, forces, [1.0], 0.01, forces_next=forces)
    with pytest.raises(ValueError, match="strictly positive"):
        verlet_step(pos, vel, forces, 0.0, 0.01, forces_next=forces)
    with pytest.raises(ValueError, match="strictly positive"):
        verlet_step(pos, vel, forces, [1.0, -0.5], 0.01, forces_next=forces)
    with pytest.raises(ValueError, match="wrap_positions=True requires"):
        verlet_step(pos, vel, forces, 1.0, 0.01, wrap_positions=True, forces_next=forces)
    with pytest.raises(ValueError, match="dt"):
        verlet_step(pos, vel, forces, 1.0, float("nan"), forces_next=forces)
    with pytest.raises(ValueError, match="missing required key"):
        verlet_step(pos, vel, forces, 1.0, 0.01, lj={"epsilon": 1.0})
