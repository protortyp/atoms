"""Differential, precision, finite-difference, and error tests for M1 `atoms-oracle` bridge."""

from __future__ import annotations

import math
import os
import struct
from pathlib import Path

import numpy as np
import pytest

import atoms
from atoms import (
    OracleError,
    choose_ewald_params,
    choose_ewald_params_warp,
    ewald_choose_parameters,
    lj_cell_eval,
    lj_eval,
    lj_verlet_eval,
    oracle_ping,
    oracle_version,
    verlet_neighbors,
    verlet_step,
)
from atoms.oracle import DEFAULT_ORACLE_BIN, run_oracle, run_oracle_json


def _pack_f64(value: float) -> bytes:
    return struct.pack("!d", value)


def _analytical_lrc(
    n_atoms: int,
    box: list[float],
    epsilon: float,
    sigma: float,
    rc: float,
) -> float:
    vol = box[0] * box[1] * box[2]
    sr3 = (sigma / rc) ** 3
    sr9 = sr3 * sr3 * sr3
    return (8.0 / 3.0) * math.pi * n_atoms * (n_atoms / vol) * epsilon * (sigma**3) * (
        (1.0 / 3.0) * sr9 - sr3
    )


def test_package_exports() -> None:
    expected = {
        "AmberBuffers",
        "AmberResult",
        "AmberSystem",
        "BatchedAmberResult",
        "COULOMB_CONST",
        "CellGrid",
        "CellListBuffers",
        "CertifiedEwaldParams",
        "CuFFTError",
        "CuFFTPlan3D",
        "DEFAULT_COULOMB14_SCALE",
        "DEFAULT_LJ14_SCALE",
        "EwaldBuffers",
        "EwaldParams",
        "EwaldResult",
        "LJBuffers",
        "LJResult",
        "OracleError",
        "PeriodicCellList",
        "SPMEBuffers",
        "SPMEContext",
        "SPMEParams",
        "SPMEResult",
        "SPMEWaterStepper",
        "VerletBuffers",
        "VerletNeighborBuffers",
        "VerletNeighborList",
        "VerletResult",
        "amber_batch_energy_forces",
        "amber_batch_forces_autodiff",
        "amber_energy_forces",
        "amber_energy_forces_wp",
        "amber_energy_wp",
        "amber_eval",
        "amber_forces_autodiff",
        "build_cell_list_wp",
        "build_verlet_neighbor_list_wp",
        "certified_delta_round",
        "check_verlet_displacement_wp",
        "choose_ewald_params",
        "choose_ewald_params_warp",
        "choose_spme_grid",
        "compute_cell_grid",
        "ensure_verlet_neighbor_list_wp",
        "ewald_choose_parameters",
        "ewald_energy_forces",
        "ewald_energy_forces_wp",
        "ewald_energy_wp",
        "ewald_eval",
        "ewald_forces_autodiff",
        "lj_cell_eval",
        "lj_energy_forces",
        "lj_energy_forces_wp",
        "lj_eval",
        "lj_forces_autodiff",
        "lj_fp_bound",
        "lj_lrc",
        "lj_verlet_eval",
        "min_image_displacements",
        "oracle_ping",
        "oracle_spme",
        "oracle_version",
        "spme_choose_parameters",
        "spme_energy_forces",
        "spme_energy_forces_wp",
        "spme_energy_wp",
        "spme_eval",
        "spme_forces_autodiff",
        "verlet_neighbors",
        "verlet_step",
        "verlet_step1_wp",
        "verlet_step2_wp",
        "verlet_step_warp",
        "verlet_step_wp",
        "wrap_positions",
    }
    assert expected.issubset(atoms.__all__)
    assert atoms.__all__ == sorted(atoms.__all__)
    assert oracle_version() == "atoms-oracle 0.1.0"
    assert oracle_ping()["status"] == "ok"


# ---------------------------------------------------------------------------
# Group 1: Binary64 full-precision round-trip & Python float normalization
# ---------------------------------------------------------------------------


def test_binary64_roundtrip_via_verlet_step() -> None:
    test_vals = [
        1e-13,
        1.2345678901234567,
        -1.2345678901234567,
        math.pi,
        math.e,
        1.0 / 3.0,
        0.1 + 0.2,
        5e-324,  # smallest positive subnormal binary64
        1e-315,
        1e200,
        -1e200,
        1e-200,
        -1e-200,
        0.0,
        -0.0,
        1.0,
        -2.0,
        42.0,
    ]
    # Pad to multiples of 3 so every value maps to a coordinate.
    while len(test_vals) % 3 != 0:
        test_vals.append(1.0)
    positions = [test_vals[i : i + 3] for i in range(0, len(test_vals), 3)]
    n = len(positions)
    zeros = [[0.0, 0.0, 0.0] for _ in range(n)]
    masses = [1.0] * n

    res = verlet_step(
        positions=positions,
        velocities=zeros,
        forces=zeros,
        masses=masses,
        dt=0.0,
        forces_next=zeros,
    )

    for row_in, row_out in zip(positions, res["positions"], strict=True):
        for expected, got in zip(row_in, row_out, strict=True):
            assert isinstance(got, float)
            if expected == 0.0:
                assert got == 0.0
            else:
                assert _pack_f64(got) == _pack_f64(expected), (
                    f"Mismatch for {expected!r}: got {got!r}"
                )


def test_lj_eval_normalizes_exact_integers_to_float() -> None:
    res = lj_eval(
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        box=None,
        epsilon=1.0,
        sigma=1.0,
        rc=2.5,
        shifted=False,
    )
    assert isinstance(res["energy"], float)
    assert isinstance(res["lrc"], float)
    assert res["lrc"] == 0.0
    for force in res["forces"]:
        for comp in force:
            assert isinstance(comp, float)


# ---------------------------------------------------------------------------
# Group 2: PBC minimum-image, box=None vs periodic, LRC, edge cases
# ---------------------------------------------------------------------------


def test_pbc_minimum_image_vs_open_boundary() -> None:
    box = [10.0, 10.0, 10.0]
    eps, sig, rc = 1.2, 1.0, 2.5
    pos_wrapped = [[0.5, 0.0, 0.0], [9.0, 0.0, 0.0]]
    pos_unwrapped = [[0.5, 0.0, 0.0], [-1.0, 0.0, 0.0]]

    open_far = lj_eval(pos_wrapped, box=None, epsilon=eps, sigma=sig, rc=rc, shifted=False)
    assert open_far["energy"] == 0.0
    assert open_far["lrc"] == 0.0
    assert open_far["forces"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    pbc = lj_eval(pos_wrapped, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=False)
    open_close = lj_eval(pos_unwrapped, box=None, epsilon=eps, sigma=sig, rc=rc, shifted=False)

    assert pbc["energy"] == pytest.approx(open_close["energy"], abs=1e-15, rel=0.0)
    assert np.allclose(pbc["forces"], open_close["forces"], atol=1e-15, rtol=0.0)


def test_lrc_formula_and_zero_conditions() -> None:
    positions = [
        [1.0, 1.0, 1.0],
        [2.5, 1.2, 1.3],
        [4.0, 5.0, 6.0],
        [7.2, 8.1, 2.4],
        [9.0, 3.0, 10.0],
    ]
    box = [10.0, 12.0, 14.0]
    eps, sig, rc = 0.85, 1.1, 3.0

    open_res = lj_eval(positions, box=None, epsilon=eps, sigma=sig, rc=rc, shifted=False)
    assert open_res["lrc"] == 0.0

    shifted_res = lj_eval(positions, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=True)
    assert shifted_res["lrc"] == 0.0

    unshifted_res = lj_eval(positions, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=False)
    expected_lrc = _analytical_lrc(len(positions), box, eps, sig, rc)
    assert unshifted_res["lrc"] == pytest.approx(expected_lrc, abs=1e-14, rel=1e-14)


def test_coincident_atoms_and_empty_system() -> None:
    coincident = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
    for box in (None, [10.0, 10.0, 10.0]):
        res = lj_eval(coincident, box=box, epsilon=1.0, sigma=1.0, rc=2.5, shifted=False)
        assert math.isfinite(res["energy"])
        assert res["energy"] == 0.0
        assert res["forces"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    empty = lj_eval([], box=[10.0, 10.0, 10.0], epsilon=1.0, sigma=1.0, rc=2.5, shifted=False)
    assert empty["energy"] == 0.0
    assert empty["lrc"] == 0.0
    assert empty["forces"] == []


# ---------------------------------------------------------------------------
# Group 3: LJ analytical forces vs central FD, Newton's 3rd law, SE(3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("shifted", "box"),
    [
        (False, None),
        (True, None),
        (False, [6.5, 6.5, 6.5]),
        (True, [6.5, 6.5, 6.5]),
    ],
)
def test_lj_forces_match_central_finite_difference(
    shifted: bool,
    box: list[float] | None,
) -> None:
    positions = [
        [0.4, 0.5, 0.3],
        [1.9, 0.6, 0.4],
        [0.5, 2.0, 0.6],
        [5.4, 0.4, 0.5],
        [0.7, 0.8, 1.9],
    ]
    eps, sig, rc = 1.0, 1.0, 2.5
    ref = lj_eval(positions, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)
    forces = np.array(ref["forces"], dtype=np.float64)

    h = 1e-6
    fd_forces = np.zeros_like(forces)
    for i in range(len(positions)):
        for k in range(3):
            pos_plus = [list(p) for p in positions]
            pos_minus = [list(p) for p in positions]
            pos_plus[i][k] += h
            pos_minus[i][k] -= h
            u_plus = lj_eval(pos_plus, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)[
                "energy"
            ]
            u_minus = lj_eval(pos_minus, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)[
                "energy"
            ]
            fd_forces[i, k] = -(u_plus - u_minus) / (2.0 * h)

    max_err = float(np.max(np.abs(forces - fd_forces)))
    assert max_err < 1e-9


def test_lj_newton_third_law_and_se3_invariance() -> None:
    rng = np.random.default_rng(42)
    pos = rng.uniform(0.0, 4.5, size=(6, 3))
    # Keep minimum pair distance above 0.9 to avoid extreme repulsive magnitudes.
    pos = np.array(
        [
            [0.2, 0.3, 0.1],
            [1.4, 0.4, 0.2],
            [0.3, 1.6, 0.4],
            [1.6, 1.7, 0.5],
            [0.5, 0.6, 1.8],
            [1.9, 1.8, 1.9],
        ],
        dtype=np.float64,
    )
    eps, sig, rc = 0.9, 1.0, 3.0

    for box in (None, [8.0, 9.0, 10.0]):
        for shifted in (False, True):
            res = lj_eval(
                pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted
            )
            net_force = np.sum(res["forces"], axis=0)
            assert np.linalg.norm(net_force) < 1e-13

    # SE(3) invariance under open boundary (random SO(3) rotation + translation).
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    translation = np.array([12.3, -4.7, 8.9])
    transformed = pos @ q_mat.T + translation

    base = lj_eval(pos.tolist(), box=None, epsilon=eps, sigma=sig, rc=rc, shifted=False)
    moved = lj_eval(transformed.tolist(), box=None, epsilon=eps, sigma=sig, rc=rc, shifted=False)

    assert moved["energy"] == pytest.approx(base["energy"], abs=1e-13, rel=0.0)
    expected_forces = np.array(base["forces"]) @ q_mat.T
    assert np.allclose(moved["forces"], expected_forces, atol=1e-13, rtol=0.0)


# ---------------------------------------------------------------------------
# Group 4: Cell-list equivalence (lj_cell_eval == lj_eval)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("box", "rc", "shifted", "positions"),
    [
        (
            [12.0, 12.0, 12.0],
            3.0,
            False,
            [[0.5, 0.5, 0.5], [1.8, 0.7, 0.6], [11.5, 11.4, 0.4], [6.0, 6.0, 6.0], [7.3, 6.2, 5.9]],
        ),
        (
            [10.5, 14.0, 18.0],
            3.2,
            True,
            [[0.1, 0.2, 0.3], [10.2, 13.8, 17.5], [5.1, 7.0, 9.0], [6.4, 7.3, 10.1]],
        ),
        (
            # Exact boundary rc == L_k / 3 on shortest axis.
            [9.0, 12.0, 15.0],
            3.0,
            False,
            [[0.2, 0.2, 0.2], [8.8, 11.7, 14.9], [1.6, 0.5, 0.4], [4.5, 6.0, 7.5]],
        ),
        (
            # L_k / rc > 64 exercises the 64-cell cap and negative-epsilon boundary clamping.
            [100.0, 110.0, 120.0],
            1.2,
            False,
            [
                [-1e-17, 0.0, 120.0 - 1e-17],
                [1.1, 0.1, 0.2],
                [99.6, 109.8, 119.7],
                [50.0, 55.0, 60.0],
                [50.9, 55.3, 60.2],
            ],
        ),
    ],
)
def test_lj_cell_eval_matches_lj_eval(
    box: list[float],
    rc: float,
    shifted: bool,
    positions: list[list[float]],
) -> None:
    eps, sig = 1.05, 1.0
    naive = lj_eval(positions, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)
    cell = lj_cell_eval(positions, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)

    assert cell["energy"] == pytest.approx(naive["energy"], abs=1e-13, rel=0.0)
    assert cell["lrc"] == pytest.approx(naive["lrc"], abs=1e-13, rel=0.0)
    assert np.allclose(cell["forces"], naive["forces"], atol=1e-13, rtol=0.0)


# ---------------------------------------------------------------------------
# Group 5: Velocity-Verlet time-reversibility, momentum conservation, equivalence
# ---------------------------------------------------------------------------


def test_verlet_lj_vs_forces_next_and_momentum() -> None:
    positions = [
        [1.0, 1.0, 1.0],
        [2.4, 1.1, 1.2],
        [1.2, 2.5, 1.0],
        [9.6, 1.3, 1.1],
    ]
    velocities = [
        [0.4, -0.2, 0.1],
        [-0.3, 0.5, -0.2],
        [0.1, -0.4, 0.3],
        [0.2, 0.1, -0.1],
    ]
    masses = [1.0, 2.5, 0.75, 4.0]
    box = [10.0, 10.0, 10.0]
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 3.0, "shifted": False}
    dt = 0.005

    f0 = lj_eval(positions, box=box, **lj_params)["forces"]
    p0 = np.sum(np.array(masses)[:, None] * np.array(velocities), axis=0)

    step_lj = verlet_step(
        positions=positions,
        velocities=velocities,
        forces=f0,
        masses=masses,
        dt=dt,
        box=box,
        lj=lj_params,
    )
    f1_manual = lj_eval(step_lj["positions"], box=box, **lj_params)["forces"]
    step_fn = verlet_step(
        positions=positions,
        velocities=velocities,
        forces=f0,
        masses=masses,
        dt=dt,
        box=box,
        forces_next=f1_manual,
    )

    assert np.allclose(step_lj["positions"], step_fn["positions"], atol=1e-14, rtol=0.0)
    assert np.allclose(step_lj["velocities"], step_fn["velocities"], atol=1e-14, rtol=0.0)
    assert np.allclose(step_lj["forces"], step_fn["forces"], atol=1e-14, rtol=0.0)

    p1_lj = np.sum(np.array(masses)[:, None] * np.array(step_lj["velocities"]), axis=0)
    p1_fn = np.sum(np.array(masses)[:, None] * np.array(step_fn["velocities"]), axis=0)
    assert np.allclose(p1_lj, p0, atol=1e-13, rtol=0.0)
    assert np.allclose(p1_fn, p0, atol=1e-13, rtol=0.0)


def test_verlet_time_reversibility() -> None:
    positions = [[0.0, 0.0, 0.0], [1.4, 0.2, -0.1], [0.1, 1.5, 0.3]]
    velocities = [[0.3, -0.1, 0.2], [-0.2, 0.4, -0.1], [0.1, -0.2, 0.3]]
    masses = [1.2, 2.0, 0.8]
    box = [10.0, 10.0, 10.0]
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 3.0, "shifted": True}
    dt = 0.01

    f0 = lj_eval(positions, box=box, **lj_params)["forces"]

    # Mode 1: lj evaluation
    fwd = verlet_step(positions, velocities, f0, masses, dt, box=box, lj=lj_params)
    flipped_v = [[-c for c in v] for v in fwd["velocities"]]
    bwd = verlet_step(
        fwd["positions"], flipped_v, fwd["forces"], masses, dt, box=box, lj=lj_params
    )
    recovered_v = [[-c for c in v] for v in bwd["velocities"]]

    assert np.allclose(bwd["positions"], positions, atol=1e-13, rtol=0.0)
    assert np.allclose(recovered_v, velocities, atol=1e-13, rtol=0.0)
    assert np.allclose(bwd["forces"], f0, atol=1e-13, rtol=0.0)

    # Mode 2: explicit forces_next
    bwd_fn = verlet_step(
        fwd["positions"], flipped_v, fwd["forces"], masses, dt, box=box, forces_next=f0
    )
    recovered_v_fn = [[-c for c in v] for v in bwd_fn["velocities"]]
    assert np.allclose(bwd_fn["positions"], positions, atol=1e-13, rtol=0.0)
    assert np.allclose(recovered_v_fn, velocities, atol=1e-13, rtol=0.0)


# ---------------------------------------------------------------------------
# Group 6: Error handling, env override, backward compatibility
# ---------------------------------------------------------------------------


def test_missing_oracle_bin_and_env_override(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    active_bin = os.environ.get("ATOMS_ORACLE_BIN") or str(DEFAULT_ORACLE_BIN)
    missing = tmp_path / "nonexistent-atoms-oracle"
    with pytest.raises(FileNotFoundError, match="lake build"):
        oracle_version(oracle_bin=missing)

    monkeypatch.setenv("ATOMS_ORACLE_BIN", str(missing))
    with pytest.raises(FileNotFoundError, match="lake build"):
        oracle_ping()

    monkeypatch.setenv("ATOMS_ORACLE_BIN", active_bin)
    assert oracle_version() == "atoms-oracle 0.1.0"


def test_run_oracle_positional_oracle_bin_compat() -> None:
    active_bin = Path(os.environ.get("ATOMS_ORACLE_BIN") or DEFAULT_ORACLE_BIN)
    assert run_oracle(["--version"], active_bin) == "atoms-oracle 0.1.0"


def test_lj_cell_eval_errors() -> None:
    pos = [[1.0, 1.0, 1.0], [2.5, 1.0, 1.0]]
    with pytest.raises(OracleError, match="cannot be null"):
        lj_cell_eval(pos, box=None, epsilon=1.0, sigma=1.0, rc=2.5)

    with pytest.raises(OracleError, match="rc <= L_k / 3"):
        lj_cell_eval(pos, box=[8.9, 10.0, 10.0], epsilon=1.0, sigma=1.0, rc=3.0)


def test_verlet_step_errors() -> None:
    pos = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]
    vel = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    forces = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    masses = [1.0, 1.0]
    lj_params = {"epsilon": 1.0, "sigma": 1.0, "rc": 2.5, "shifted": False}

    with pytest.raises(OracleError, match="not both"):
        verlet_step(pos, vel, forces, masses, 0.01, lj=lj_params, forces_next=forces)

    with pytest.raises(OracleError, match="must provide either"):
        verlet_step(pos, vel, forces, masses, 0.01)

    with pytest.raises(OracleError, match="equal lengths"):
        verlet_step(pos, vel[:1], forces, masses, 0.01, forces_next=forces)

    with pytest.raises(OracleError, match="equal lengths"):
        verlet_step(pos, vel, forces, [1.0], 0.01, forces_next=forces)

    with pytest.raises(OracleError, match="forces_next"):
        verlet_step(pos, vel, forces, masses, 0.01, forces_next=forces[:1])

    for bad_mass in (0.0, -1.0):
        with pytest.raises(OracleError, match="strictly positive"):
            verlet_step(pos, vel, forces, [1.0, bad_mass], 0.01, forces_next=forces)


def test_lj_eval_parameter_and_nonfinite_errors() -> None:
    pos = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]

    with pytest.raises(OracleError, match="epsilon"):
        lj_eval(pos, box=None, epsilon=-0.1, sigma=1.0, rc=2.5)
    with pytest.raises(OracleError, match="sigma"):
        lj_eval(pos, box=None, epsilon=1.0, sigma=-0.1, rc=2.5)
    with pytest.raises(OracleError, match="rc"):
        lj_eval(pos, box=None, epsilon=1.0, sigma=1.0, rc=0.0)
    with pytest.raises(OracleError, match="box"):
        lj_eval(pos, box=[10.0, 0.0, 10.0], epsilon=1.0, sigma=1.0, rc=2.5)

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError, match="Out of range float"):
            lj_eval([[bad, 0.0, 0.0]], box=None, epsilon=1.0, sigma=1.0, rc=2.5)


def test_raw_oracle_malformed_json_and_unknown_cmd() -> None:
    with pytest.raises(OracleError, match="invalid JSON"):
        run_oracle([], stdin_data="{bad json")

    with pytest.raises(OracleError, match="unknown command"):
        run_oracle([], stdin_data='{"cmd":"no_such_cmd"}')

    with pytest.raises(OracleError, match="usage:"):
        run_oracle(["--bad-flag"])


# ---------------------------------------------------------------------------
# Group 7: Buffered periodic Verlet neighbor list oracle (`verlet_neighbors`, `lj_verlet_eval`)
# ---------------------------------------------------------------------------


def test_verlet_neighbors_edge_cases_and_pbc_wraps() -> None:
    box = [12.0, 12.0, 12.0]

    empty = verlet_neighbors([], box=box, rc=2.5, r_skin=0.5, delta_round=1e-6)
    assert empty["n_atoms"] == 0
    assert empty["counts"] == []
    assert empty["offsets"] == [0]
    assert empty["indices"] == []
    assert empty["pairs"] == []
    assert empty["overflow"] is False
    assert empty["overflow_count"] == 0
    assert empty["needs_rebuild"] is False

    single = verlet_neighbors([[1.0, 2.0, 3.0]], box=box, rc=2.5, r_skin=0.0)
    assert single["n_atoms"] == 1
    assert single["counts"] == [0]
    assert single["offsets"] == [0, 0]
    assert single["pairs"] == []
    assert single["overflow"] is False
    assert single["needs_rebuild"] is False

    # Pair across PBC boundary + pair inside skin buffer [rc, r_list]
    pos = [
        [0.1, 0.2, 0.3],
        [11.6, 0.2, 0.3],  # min-image dist = 0.5 <= rc=2.5
        [2.85, 0.2, 0.3],  # min-image dist from 0 = 2.75 in (rc=2.5, r_list=3.0]
        [6.0, 6.0, 6.0],
    ]
    res = verlet_neighbors(pos, box=box, rc=2.5, r_skin=0.5, delta_round=0.05)
    assert res["r_list"] == pytest.approx(3.0, abs=1e-15)
    assert res["disp_limit"] == pytest.approx(0.45, abs=1e-15)
    assert res["overflow"] is False
    assert res["needs_rebuild"] is False
    pair_set = {tuple(p) for p in res["pairs"]}
    assert (0, 1) in pair_set
    assert (0, 2) in pair_set
    assert (1, 2) not in pair_set  # dist = 3.25 > 3.0
    assert res["offsets"][-1] == len(res["indices"])
    assert sum(res["counts"]) == len(res["indices"])


def test_verlet_neighbors_displacement_rebuild_and_overflow() -> None:
    box = [14.0, 14.0, 14.0]
    ref_pos = [
        [0.2, 1.0, 1.0],
        [1.5, 1.0, 1.0],
        [2.8, 1.0, 1.0],
        [4.0, 1.0, 1.0],
    ]
    # Atom 0 crosses periodic boundary 0 <-> 14 (true min-image disp = 0.15), atom 2 moves 0.20 -> sum = 0.35 <= 0.45.
    cur_pos_ok = [
        [14.05, 1.0, 1.0],
        [1.5, 1.0, 1.0],
        [3.0, 1.0, 1.0],
        [4.0, 1.0, 1.0],
    ]
    ok_res = verlet_neighbors(
        cur_pos_ok,
        box=box,
        rc=2.5,
        r_skin=0.5,
        ref_positions=ref_pos,
        delta_round=0.05,
    )
    assert ok_res["max_disp"] == pytest.approx(0.20, abs=1e-12)
    assert ok_res["top2_disp_sum"] == pytest.approx(0.35, abs=1e-12)
    assert ok_res["needs_rebuild"] is False

    # Move atom 1 by 0.26 -> top2 = 0.26 + 0.20 = 0.46 > 0.45 -> triggers rebuild.
    cur_pos_trig = [
        [14.05, 1.0, 1.0],
        [1.76, 1.0, 1.0],
        [3.0, 1.0, 1.0],
        [4.0, 1.0, 1.0],
    ]
    trig_res = verlet_neighbors(
        cur_pos_trig,
        box=box,
        rc=2.5,
        r_skin=0.5,
        ref_positions=ref_pos,
        delta_round=0.05,
    )
    assert trig_res["top2_disp_sum"] == pytest.approx(0.46, abs=1e-12)
    assert trig_res["needs_rebuild"] is True

    # Forced max_neighbors overflow: atom 1 has 3 neighbors within r_list=3.0; capping at 1 drops entries.
    ovf_res = verlet_neighbors(
        ref_pos,
        box=box,
        rc=2.5,
        r_skin=0.5,
        max_neighbors=1,
    )
    assert ovf_res["overflow"] is True
    assert ovf_res["overflow_count"] > 0
    assert all(c <= 1 for c in ovf_res["counts"])


def test_lj_verlet_eval_matches_lj_eval_under_reuse() -> None:
    box = [12.0, 13.0, 14.0]
    ref_pos = [
        [0.05, 0.5, 0.3],
        [1.9, 0.6, 0.4],
        [11.5, 0.5, 0.4],
        [5.0, 6.0, 7.0],
        [6.3, 6.1, 7.2],
    ]
    # Displace atoms while staying strictly inside r_skin - delta_round = 0.55.
    cur_pos = [
        [12.0 - 0.05, 0.55, 0.35],  # PBC wrap across x=0 (disp = 0.122 nm)
        [2.05, 0.58, 0.42],
        [11.45, 0.48, 0.41],
        [5.05, 6.02, 7.01],
        [6.25, 6.08, 7.18],
    ]
    for shifted in (False, True):
        verlet_res = lj_verlet_eval(
            cur_pos,
            box=box,
            epsilon=1.1,
            sigma=1.0,
            rc=2.5,
            r_skin=0.6,
            shifted=shifted,
            ref_positions=ref_pos,
            delta_round=0.05,
        )
        assert verlet_res["overflow"] is False
        assert verlet_res["needs_rebuild"] is False
        ref_res = lj_eval(cur_pos, box=box, epsilon=1.1, sigma=1.0, rc=2.5, shifted=shifted)
        assert verlet_res["energy"] == pytest.approx(ref_res["energy"], abs=1e-13, rel=0.0)
        assert verlet_res["lrc"] == pytest.approx(ref_res["lrc"], abs=1e-13, rel=0.0)
        assert np.allclose(verlet_res["forces"], ref_res["forces"], atol=1e-13, rtol=0.0)


def test_verlet_neighbors_errors() -> None:
    pos = [[1.0, 1.0, 1.0], [2.5, 1.0, 1.0]]
    with pytest.raises(OracleError, match="cannot be null"):
        verlet_neighbors(pos, box=None, rc=2.5, r_skin=0.5)
    with pytest.raises(OracleError, match="delta_round <= r_skin"):
        verlet_neighbors(pos, box=[12.0, 12.0, 12.0], rc=2.5, r_skin=0.2, delta_round=0.3)
    with pytest.raises(OracleError, match="L_k / 3"):
        verlet_neighbors(pos, box=[9.0, 12.0, 12.0], rc=2.5, r_skin=0.6, delta_round=0.01)
    with pytest.raises(OracleError, match="ref_positions"):
        verlet_neighbors(pos, box=[12.0, 12.0, 12.0], rc=2.5, r_skin=0.5, ref_positions=pos[:1])


def test_choose_ewald_params_zero_charge_edges() -> None:
    box = [2.4, 3.0, 3.6]
    rc = 1.2
    tol = 5e-4
    for kwargs in (
        {"charges": []},
        {"charges": [0.0, 0.0, 0.0]},
        {"q_abs_sum": 0.0, "q_sq_sum": 0.0},
        {"q_abs_sum": 0.0},
    ):
        ora = choose_ewald_params(box, rc, tol=tol, **kwargs)
        wrp = choose_ewald_params_warp(box, rc, tol=tol, **kwargs)
        assert ora["kmax"] == (0, 0, 0)
        assert wrp.kmax == (0, 0, 0)
        assert ora["alpha"] == pytest.approx(1.0 / rc, rel=0.0, abs=1e-15)
        assert wrp.alpha == pytest.approx(1.0 / rc, rel=0.0, abs=1e-15)
        assert ora["real_bound"] == 0.0
        assert ora["recip_bound"] == 0.0
        assert ora["total_bound"] == 0.0
        assert wrp.real_bound == 0.0
        assert wrp.recip_bound == 0.0
        assert wrp.total_bound == 0.0

    # Single charge: q_abs_sum^2 == q_sq_sum (only lattice images remain in real_bound).
    ora_single = choose_ewald_params(box, 1.0, tol=1e-3, charges=[0.75])
    wrp_single = choose_ewald_params_warp(box, 1.0, tol=1e-3, charges=[0.75])
    assert ora_single["certified"] is True
    assert ora_single["kmax"] == wrp_single.kmax
    assert ora_single["alpha"] == pytest.approx(wrp_single.alpha, rel=1e-15, abs=0.0)
    assert ora_single["total_bound"] <= 1e-3
    assert wrp_single.total_bound <= 1e-3
    assert ora_single["total_bound"] >= ora_single["real_bound"] + ora_single["recip_bound"]
    assert "total_bound_rat" in ora_single


def test_choose_ewald_params_validation_errors() -> None:
    box = [3.0, 3.0, 3.0]
    rc = 1.0

    for fn in (choose_ewald_params_warp, choose_ewald_params):
        with pytest.raises(ValueError, match="cannot be provided together"):
            fn(box, rc, charges=[0.5, -0.5], q_abs_sum=1.0)
        with pytest.raises(ValueError, match="cannot be provided together"):
            fn(box, rc, charges=[0.5, -0.5], q_sq_sum=0.5)
        with pytest.raises(TypeError):
            fn(box, True, tol=5e-4)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            fn(box, rc, tol=True)  # type: ignore[arg-type]
        with pytest.raises(TypeError):
            fn(box, rc, charges=[True, -0.5])  # type: ignore[list-item]

    for bad_box in ([0.0, 3.0, 3.0], [-1.0, 3.0, 3.0], [3.0, 3.0]):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(bad_box, rc)
        with pytest.raises(OracleError):
            choose_ewald_params(bad_box, rc)
    for nf_box in ([math.nan, 3.0, 3.0], [math.inf, 3.0, 3.0]):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(nf_box, rc)
        with pytest.raises(ValueError, match="JSON compliant"):
            choose_ewald_params(nf_box, rc)

    for bad_rc in (0.0, -0.5, 1.500001):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(box, bad_rc)
        with pytest.raises(OracleError):
            choose_ewald_params(box, bad_rc)
    for nf_rc in (math.inf, math.nan):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(box, nf_rc)
        with pytest.raises(ValueError, match="JSON compliant"):
            choose_ewald_params(box, nf_rc)

    for bad_tol in (0.0, -1e-4):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(box, rc, tol=bad_tol)
        with pytest.raises(OracleError):
            choose_ewald_params(box, rc, tol=bad_tol)
    for nf_tol in (math.inf, math.nan):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(box, rc, tol=nf_tol)
        with pytest.raises(ValueError, match="JSON compliant"):
            choose_ewald_params(box, rc, tol=nf_tol)

    for bad_ke in (0.0, -1.0):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(box, rc, coulomb_const=bad_ke)
        with pytest.raises(OracleError):
            choose_ewald_params(box, rc, coulomb_const=bad_ke)
    for nf_ke in (math.inf, math.nan):
        with pytest.raises(ValueError):
            choose_ewald_params_warp(box, rc, coulomb_const=nf_ke)
        with pytest.raises(ValueError, match="JSON compliant"):
            choose_ewald_params(box, rc, coulomb_const=nf_ke)

    with pytest.raises(ValueError):
        choose_ewald_params_warp(box, rc, q_abs_sum=-0.1)
    with pytest.raises(OracleError):
        choose_ewald_params(box, rc, q_abs_sum=-0.1)

    with pytest.raises(ValueError):
        choose_ewald_params_warp(box, rc, q_sq_sum=-0.1)
    with pytest.raises(OracleError):
        choose_ewald_params(box, rc, q_sq_sum=-0.1)

    with pytest.raises(ValueError, match="q_abs_sum"):
        choose_ewald_params_warp(box, rc, q_abs_sum=1.0, q_sq_sum=1.01)
    with pytest.raises(OracleError):
        choose_ewald_params(box, rc, q_abs_sum=1.0, q_sq_sum=1.01)

    with pytest.raises(ValueError):
        choose_ewald_params_warp(box, rc, charges=np.zeros((2, 1), dtype=np.float64))
    with pytest.raises(ValueError):
        choose_ewald_params_warp(box, rc, charges=[0.5, math.nan])
    with pytest.raises(TypeError):
        ewald_choose_parameters(box, rc, certified="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="certified=True"):
        ewald_choose_parameters(box, rc, certified=False, charges=[0.5, -0.5])

    # Direct Lean oracle JSON error handling (missing field, null box, wrong type, overflow).
    with pytest.raises(OracleError):
        run_oracle_json({"cmd": "choose_ewald_params", "box": [3.0, 3.0, 3.0], "rc": 1.0})
    with pytest.raises(OracleError):
        run_oracle_json({"cmd": "choose_ewald_params", "box": None, "rc": 1.0, "tol": 5e-4})
    with pytest.raises(OracleError):
        run_oracle_json({"cmd": "choose_ewald_params", "box": [3.0, 3.0, 3.0], "rc": 1.0, "tol": 5e-4, "charges": "bad"})
    with pytest.raises(OracleError):
        run_oracle_json(
            {"cmd": "choose_ewald_params", "box": [3.0, 3.0, 3.0], "rc": 1.0, "tol": 1e-300, "q_abs_sum": 1e150}
        )
