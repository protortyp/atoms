"""GPU differential, autodiff, PBC edge-case, and invariant tests for Warp LJ."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

from atoms.lj import (
    LJBuffers,
    lj_energy_forces,
    lj_energy_forces_wp,
    lj_forces_autodiff,
    lj_lrc,
    resolve_lj_method,
)
from atoms.oracle import lj_cell_eval, lj_eval
from atoms.pbc import (
    compute_cell_grid,
    min_image_displacements,
    min_image_host,
    sym_round,
    wrap_positions,
    wrap_positions_host,
)


def _make_fcc_positions(
    nx: int,
    ny: int,
    nz: int,
    spacing: float,
    *,
    jitter: float = 0.0,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    coords = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                origin = np.array([ix, iy, iz], dtype=np.float64)
                for b in basis:
                    coords.append((origin + b) * spacing)
    pos = np.array(coords, dtype=np.float64)
    box = [nx * spacing, ny * spacing, nz * spacing]
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        pos = pos + rng.uniform(-jitter, jitter, size=pos.shape)
    return pos, box


def _spaced_random_positions(
    n_atoms: int,
    box: list[float],
    min_dist: float = 0.95,
    seed: int = 123,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    box_arr = np.array(box, dtype=np.float64)
    pts: list[np.ndarray] = []
    while len(pts) < n_atoms:
        cand = rng.uniform(0.0, 1.0, size=3) * box_arr
        ok = True
        for prev in pts:
            d = cand - prev
            d -= box_arr * np.rint(d / box_arr)
            if float(np.dot(d, d)) < min_dist * min_dist:
                ok = False
                break
        if ok:
            pts.append(cand)
    return np.array(pts, dtype=np.float64)


def test_cuda_device_present() -> None:
    wp.init()
    assert wp.is_cuda_available()


# ---------------------------------------------------------------------------
# Group 1: Naive & Cell-List vs atoms-oracle (f64 and f32)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-12), (np.float32, 1e-5)])
@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize(
    "n_atoms,box",
    [
        (0, [10.0, 10.0, 10.0]),
        (1, [10.0, 10.0, 10.0]),
        (2, None),
        (32, None),
        (32, [9.5, 11.0, 13.5]),
        (128, [12.0, 14.0, 16.0]),
    ],
)
def test_lj_naive_matches_oracle(
    dtype: type[np.floating],
    atol: float,
    shifted: bool,
    n_atoms: int,
    box: list[float] | None,
) -> None:
    sample_box = [12.0, 14.0, 16.0] if box is None else box
    pos = (
        np.empty((0, 3), dtype=np.float64)
        if n_atoms == 0
        else _spaced_random_positions(n_atoms, sample_box, min_dist=0.95, seed=10 + n_atoms)
    )
    eps, sig, rc = 1.15, 1.0, 2.8

    oracle = lj_eval(pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)
    warp_res = lj_energy_forces(
        pos,
        box=box,
        epsilon=eps,
        sigma=sig,
        rc=rc,
        shifted=shifted,
        method="naive",
        dtype=dtype,
        device="cuda:0",
    )

    rel_tol = 1e-5 if dtype is np.float32 else 0.0
    assert warp_res.energy == pytest.approx(oracle["energy"], abs=atol, rel=rel_tol)
    assert warp_res.lrc == pytest.approx(oracle["lrc"], abs=1e-13, rel=0.0)
    assert warp_res.total_energy == pytest.approx(
        oracle["energy"] + oracle["lrc"], abs=atol, rel=rel_tol
    )
    oracle_forces = np.array(oracle["forces"], dtype=np.float64).reshape(pos.shape)
    assert np.allclose(warp_res.forces, oracle_forces, atol=atol, rtol=rel_tol)


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-12), (np.float32, 1e-5)])
@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize(
    "box,rc,n_atoms",
    [
        ([9.0, 9.0, 9.0], 3.0, 48),  # Exact minimum M_k = 3 cubic grid
        ([9.0, 12.0, 15.0], 3.0, 64),  # Non-cubic with M_x = 3
        ([30.0, 30.0, 30.0], 3.0, 6),  # Mostly empty cells
    ],
)
def test_lj_cell_list_matches_oracle(
    dtype: type[np.floating],
    atol: float,
    shifted: bool,
    box: list[float],
    rc: float,
    n_atoms: int,
) -> None:
    pos = _spaced_random_positions(n_atoms, box, min_dist=0.95, seed=77 + n_atoms)
    eps, sig = 0.95, 1.0

    oracle_cell = lj_cell_eval(pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)
    oracle_naive = lj_eval(pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)
    warp_cell = lj_energy_forces(
        pos,
        box=box,
        epsilon=eps,
        sigma=sig,
        rc=rc,
        shifted=shifted,
        method="cell_list",
        dtype=dtype,
        device="cuda:0",
    )

    rel_tol = 1e-5 if dtype is np.float32 else 0.0
    assert warp_cell.energy == pytest.approx(oracle_cell["energy"], abs=atol, rel=rel_tol)
    assert warp_cell.energy == pytest.approx(oracle_naive["energy"], abs=atol, rel=rel_tol)
    assert warp_cell.lrc == pytest.approx(oracle_cell["lrc"], abs=1e-13, rel=0.0)
    assert np.allclose(warp_cell.forces, oracle_cell["forces"], atol=atol, rtol=rel_tol)


def test_lj_cell_list_n800_matches_oracle_f64_and_f32() -> None:
    # 5 x 5 x 8 FCC -> 800 atoms
    pos, box = _make_fcc_positions(5, 5, 8, spacing=1.65, jitter=0.08, seed=9)
    assert pos.shape == (800, 3)
    eps, sig, rc = 1.0, 1.0, 2.5

    oracle = lj_cell_eval(pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=False)
    oracle_f = np.array(oracle["forces"], dtype=np.float64)

    res_f64 = lj_energy_forces(
        pos, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=False, method="cell_list", dtype=np.float64
    )
    assert res_f64.energy == pytest.approx(oracle["energy"], abs=1e-12, rel=1e-12)
    assert res_f64.lrc == pytest.approx(oracle["lrc"], abs=1e-13, rel=0.0)
    assert np.allclose(res_f64.forces, oracle_f, atol=1e-12, rtol=1e-12)

    res_f32 = lj_energy_forces(
        pos, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=False, method="cell_list", dtype=np.float32
    )
    assert res_f32.energy == pytest.approx(oracle["energy"], abs=1e-5, rel=1e-5)
    assert res_f32.lrc == pytest.approx(oracle["lrc"], abs=1e-13, rel=0.0)
    max_force_rel = float(np.max(np.abs(res_f32.forces - oracle_f)) / np.max(np.abs(oracle_f)))
    assert max_force_rel < 1e-5


def test_lj_cell_list_exceeds_lean_64_cap_and_matches_naive() -> None:
    box = [100.0, 110.0, 120.0]
    rc = 1.2
    grid = compute_cell_grid(box, rc)
    assert grid.dims == (83, 91, 100)

    pos = _spaced_random_positions(40, box, min_dist=0.95, seed=31)
    naive = lj_energy_forces(pos, box=box, rc=rc, method="naive", dtype=np.float64)
    cell = lj_energy_forces(pos, box=box, rc=rc, method="cell_list", dtype=np.float64)
    oracle = lj_eval(pos.tolist(), box=box, epsilon=1.0, sigma=1.0, rc=rc, shifted=False)

    assert cell.energy == pytest.approx(naive.energy, abs=1e-12, rel=0.0)
    assert cell.energy == pytest.approx(oracle["energy"], abs=1e-12, rel=0.0)
    assert np.allclose(cell.forces, naive.forces, atol=1e-12, rtol=0.0)


@pytest.mark.parametrize("n_atoms", [256, 512, 600, 1024])
def test_lj_cell_vs_naive_and_auto_selection(n_atoms: int) -> None:
    pos = _spaced_random_positions(n_atoms, [16.0, 16.0, 16.0], min_dist=0.95, seed=55 + n_atoms)
    box = [16.0, 16.0, 16.0]
    rc = 2.5

    expected_method = "naive" if n_atoms <= 512 else "cell_list"
    chosen, _ = resolve_lj_method(n_atoms, box, rc, method="auto")
    assert chosen == expected_method
    assert resolve_lj_method(1024, None, rc, method="auto")[0] == "naive"
    assert resolve_lj_method(1024, [7.0, 16.0, 16.0], rc, method="auto")[0] == "naive"

    naive_f64 = lj_energy_forces(pos, box=box, rc=rc, method="naive", dtype=np.float64)
    cell_f64 = lj_energy_forces(pos, box=box, rc=rc, method="cell_list", dtype=np.float64)
    auto_f64 = lj_energy_forces(pos, box=box, rc=rc, method="auto", dtype=np.float64)
    assert cell_f64.energy == pytest.approx(naive_f64.energy, abs=1e-12, rel=1e-12)
    assert np.allclose(cell_f64.forces, naive_f64.forces, atol=1e-12, rtol=0.0)
    assert auto_f64.energy == pytest.approx(naive_f64.energy, abs=1e-12, rel=1e-12)

    naive_f32 = lj_energy_forces(pos, box=box, rc=rc, method="naive", dtype=np.float32)
    cell_f32 = lj_energy_forces(pos, box=box, rc=rc, method="cell_list", dtype=np.float32)
    assert cell_f32.energy == pytest.approx(naive_f32.energy, abs=1e-5, rel=1e-5)
    assert np.allclose(cell_f32.forces, naive_f32.forces, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# Group 2: wp.Tape Autodiff vs Analytical & atoms-oracle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("method", "use_pbc"), [("naive", False), ("naive", True), ("cell_list", True)])
@pytest.mark.parametrize("shifted", [False, True])
def test_lj_autodiff_f64_matches_oracle(
    method: str,
    shifted: bool,
    use_pbc: bool,
) -> None:
    box = [10.0, 11.0, 12.0] if use_pbc else None
    pos = _spaced_random_positions(48, [10.0, 11.0, 12.0], min_dist=0.95, seed=88)
    eps, sig, rc = 1.1, 1.0, 2.7

    oracle = lj_eval(pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)
    ad = lj_forces_autodiff(
        pos,
        box=box,
        epsilon=eps,
        sigma=sig,
        rc=rc,
        shifted=shifted,
        method=method,
        dtype=np.float64,
        device="cuda:0",
    )
    assert ad.energy == pytest.approx(oracle["energy"], abs=1e-12, rel=0.0)
    assert ad.lrc == pytest.approx(oracle["lrc"], abs=1e-13, rel=0.0)
    assert np.allclose(ad.forces, oracle["forces"], atol=1e-10, rtol=0.0)


@pytest.mark.parametrize("method", ["naive", "cell_list"])
def test_lj_autodiff_f32_and_repeated_calls(method: str) -> None:
    box = [10.0, 10.0, 10.0]
    pos = _spaced_random_positions(32, box, min_dist=0.98, seed=19)
    eps, sig, rc = 1.0, 1.0, 2.5
    oracle = lj_eval(pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=False)

    ad1 = lj_forces_autodiff(pos, box=box, epsilon=eps, sigma=sig, rc=rc, method=method, dtype=np.float32)
    ad2 = lj_forces_autodiff(pos, box=box, epsilon=eps, sigma=sig, rc=rc, method=method, dtype=np.float32)

    assert ad1.energy == pytest.approx(oracle["energy"], abs=1e-4, rel=1e-4)
    assert np.allclose(ad1.forces, oracle["forces"], atol=1e-4, rtol=1e-4)
    assert np.allclose(ad2.forces, ad1.forces, atol=1e-6, rtol=0.0)

    empty = lj_forces_autodiff([], box=box, method=method, dtype=np.float64)
    assert empty.energy == 0.0
    assert empty.forces.shape == (0, 3)

    single = lj_forces_autodiff([[1.0, 2.0, 3.0]], box=box, method=method, dtype=np.float64)
    assert single.energy == 0.0
    assert np.allclose(single.forces, 0.0)


# ---------------------------------------------------------------------------
# Group 3: PBC, Rounding & Cutoff Boundary Edge Cases
# ---------------------------------------------------------------------------


def test_half_away_from_zero_sym_round_and_min_image_boundaries() -> None:
    vals = np.array([-2.5, -1.5, -0.5, 0.49999999999999994, 0.5, 1.5, 2.5], dtype=np.float64)
    expected = np.array([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    assert np.array_equal(sym_round(vals), expected)
    assert [sym_round(float(v)) for v in vals] == expected.tolist()

    box = [10.0, 10.0, 10.0]
    eps, sig, rc = 1.0, 1.0, 5.5
    for pos in ([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], [[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]]):
        oracle = lj_eval(pos, box=box, epsilon=eps, sigma=sig, rc=rc, shifted=False)
        gpu = lj_energy_forces(pos, box=box, epsilon=eps, sigma=sig, rc=rc, method="naive")
        assert gpu.energy == pytest.approx(oracle["energy"], abs=1e-14, rel=0.0)
        assert np.allclose(gpu.forces, oracle["forces"], atol=1e-14, rtol=0.0)

    ri = np.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float64)
    rj = np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    disp_gpu = min_image_displacements(ri, rj, box, dtype=np.float64)
    disp_host = min_image_host(ri, rj, box, dtype=np.float64)
    assert np.array_equal(disp_gpu, np.array([[-5.0, 0.0, 0.0], [5.0, 0.0, 0.0]]))
    assert np.array_equal(disp_gpu, disp_host)


def test_wrap_positions_underflow_and_cell_clamping() -> None:
    box = [10.0, 10.0, 10.0]
    edge_f64 = np.array(
        [
            [-1e-17, 0.0, 10.0 - 1e-17],
            [-37.3, 25.4, 10.0],
            [-10.0 - 1e-17, -1e-30, 9.999999999999998],
        ],
        dtype=np.float64,
    )
    wrapped_gpu = wrap_positions(edge_f64, box, dtype=np.float64, device="cuda:0")
    wrapped_host = wrap_positions_host(edge_f64, box, dtype=np.float64)
    assert np.all(wrapped_gpu >= 0.0)
    assert np.all(wrapped_gpu < 10.0)
    assert np.allclose(wrapped_gpu, wrapped_host, atol=1e-15, rtol=0.0)

    edge_f32 = np.array(
        [[-1e-8, -1e-20, 10.0], [-37.3, 25.4, 10.0 - 1e-6]],
        dtype=np.float32,
    )
    wrapped_f32 = wrap_positions(edge_f32, box, dtype=np.float32, device="cuda:0")
    assert np.all(wrapped_f32 >= np.float32(0.0))
    assert np.all(wrapped_f32 < np.float32(10.0))

    # Cell-list must safely clamp wrapped -1e-17 positions into [0, M_k - 1]
    pos_pair = [[-1e-17, 0.0, 10.0 - 1e-17], [1.2, 0.1, 9.9]]
    oracle = lj_cell_eval(pos_pair, box=box, epsilon=1.0, sigma=1.0, rc=3.0, shifted=False)
    gpu_cell = lj_energy_forces(
        pos_pair, box=box, epsilon=1.0, sigma=1.0, rc=3.0, method="cell_list", dtype=np.float64
    )
    assert gpu_cell.energy == pytest.approx(oracle["energy"], abs=1e-13, rel=0.0)
    assert np.allclose(gpu_cell.forces, oracle["forces"], atol=1e-13, rtol=0.0)


def test_coincident_and_exact_cutoff_boundaries() -> None:
    coincident = [[1.0, 2.0, 3.0], [1.0, 2.0, 3.0]]
    for method in ("naive", "cell_list"):
        res = lj_energy_forces(
            coincident, box=[10.0, 10.0, 10.0], rc=2.5, method=method, dtype=np.float64
        )
        assert math.isfinite(res.energy)
        assert res.energy == 0.0
        assert np.all(res.forces == 0.0)
        ad = lj_forces_autodiff(
            coincident, box=[10.0, 10.0, 10.0], rc=2.5, method=method, dtype=np.float64
        )
        assert ad.energy == 0.0
        assert np.all(ad.forces == 0.0)

    rc = 2.5
    at_rc = [[0.0, 0.0, 0.0], [rc, 0.0, 0.0]]
    beyond_rc = [[0.0, 0.0, 0.0], [rc + 1e-9, 0.0, 0.0]]

    for method in ("naive", "cell_list"):
        in_res = lj_energy_forces(at_rc, box=[10.0, 10.0, 10.0], rc=rc, method=method)
        out_res = lj_energy_forces(beyond_rc, box=[10.0, 10.0, 10.0], rc=rc, method=method)
        oracle_in = lj_eval(at_rc, box=[10.0, 10.0, 10.0], epsilon=1.0, sigma=1.0, rc=rc)
        assert in_res.energy != 0.0
        assert in_res.energy == pytest.approx(oracle_in["energy"], abs=1e-13, rel=0.0)
        assert np.allclose(in_res.forces, oracle_in["forces"], atol=1e-13, rtol=0.0)
        assert out_res.energy == 0.0
        assert np.all(out_res.forces == 0.0)


# ---------------------------------------------------------------------------
# Group 4: LRC, Preallocated Buffers, Physics Invariants & Errors
# ---------------------------------------------------------------------------


def test_lj_lrc_and_buffer_reuse() -> None:
    box = [10.0, 12.0, 14.0]
    assert lj_lrc(10, None, 1.0, 1.0, 2.5, shifted=False) == 0.0
    assert lj_lrc(10, box, 1.0, 1.0, 2.5, shifted=True) == 0.0
    assert lj_lrc(0, box, 1.0, 1.0, 2.5, shifted=False) == 0.0

    vol = box[0] * box[1] * box[2]
    sr3 = (1.1 / 3.0) ** 3
    expected = (8.0 / 3.0) * math.pi * 50 * (50 / vol) * 0.85 * (1.1**3) * (
        (1.0 / 3.0) * sr3**3 - sr3
    )
    assert lj_lrc(50, box, 0.85, 1.1, 3.0, shifted=False) == pytest.approx(expected, abs=1e-14)

    pos = _spaced_random_positions(40, box, min_dist=0.95, seed=202)
    grid = compute_cell_grid(box, 3.0)
    bufs = LJBuffers.allocate(len(pos), dtype=np.float64, device="cuda:0", num_cells=grid.num_cells)
    pos_wp = wp.array(pos, dtype=wp.vec3d, device="cuda:0")
    cl = lj_energy_forces_wp(
        pos_wp,
        bufs.forces,
        bufs.energy,
        box=box,
        rc=3.0,
        method="cell_list",
        cell_buffers=bufs.cell_list_buffers,
        grid=grid,
    )
    assert cl is not None
    ref = lj_energy_forces(pos, box=box, rc=3.0, method="cell_list")
    assert float(bufs.energy.numpy()[0]) == pytest.approx(ref.energy, abs=1e-13)
    assert np.allclose(bufs.forces.numpy(), ref.forces, atol=1e-13, rtol=0.0)


def test_lj_newton_third_law_and_se3_invariance() -> None:
    pos = _spaced_random_positions(24, [10.0, 10.0, 10.0], min_dist=0.95, seed=42)
    eps, sig, rc = 0.9, 1.0, 3.0
    for method, box in (("naive", None), ("naive", [10.0, 10.0, 10.0]), ("cell_list", [10.0, 10.0, 10.0])):
        res = lj_energy_forces(pos, box=box, epsilon=eps, sigma=sig, rc=rc, method=method)
        assert np.linalg.norm(np.sum(res.forces, axis=0)) < 1e-12

    rng = np.random.default_rng(7)
    q_mat, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(q_mat) < 0:
        q_mat[:, 0] *= -1.0
    moved = pos @ q_mat.T + np.array([15.2, -7.1, 3.4])
    base = lj_energy_forces(pos, box=None, epsilon=eps, sigma=sig, rc=rc, method="naive")
    rot = lj_energy_forces(moved, box=None, epsilon=eps, sigma=sig, rc=rc, method="naive")
    assert rot.energy == pytest.approx(base.energy, abs=1e-12, rel=0.0)
    assert np.allclose(rot.forces, base.forces @ q_mat.T, atol=1e-12, rtol=0.0)


def test_lj_and_pbc_validation_errors() -> None:
    pos = [[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]
    with pytest.raises(ValueError, match="box"):
        lj_energy_forces(pos, box=[10.0, 0.0, 10.0])
    with pytest.raises(ValueError, match="box"):
        lj_energy_forces(pos, box=[10.0, 10.0])
    with pytest.raises(ValueError, match="rc"):
        lj_energy_forces(pos, rc=0.0)
    with pytest.raises(ValueError, match="epsilon"):
        lj_energy_forces(pos, epsilon=-1.0)
    with pytest.raises(ValueError, match="sigma"):
        lj_energy_forces(pos, sigma=-0.1)
    with pytest.raises(ValueError, match="finite"):
        lj_energy_forces([[float("nan"), 0.0, 0.0]])
    with pytest.raises(ValueError, match="box=None"):
        lj_energy_forces(pos, box=None, method="cell_list")
    with pytest.raises(ValueError, match="M_k >= 3"):
        lj_energy_forces(pos, box=[8.9, 10.0, 10.0], rc=3.0, method="cell_list")
    with pytest.raises(ValueError, match="method"):
        lj_energy_forces(pos, method="unknown")
    with pytest.raises(ValueError, match="dtype"):
        lj_energy_forces(pos, dtype=np.float16)
