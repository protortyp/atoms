"""GPU differential, PBC crossing, overflow, autodiff, and CUDA Graph tests for Warp Verlet NL."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from atoms import (
    VerletBuffers,
    VerletNeighborBuffers,
    build_verlet_neighbor_list_wp,
    certified_delta_round,
    check_verlet_displacement_wp,
    ensure_verlet_neighbor_list_wp,
    lj_energy_forces,
    lj_energy_forces_wp,
    lj_eval,
    lj_forces_autodiff,
    lj_verlet_eval,
    verlet_neighbors,
    verlet_step_warp,
    verlet_step_wp,
)
from atoms.neighbor_list import (
    compute_max_abs_coord_wp,
    default_delta_round,
    launch_displacement_check_wp,
)
from atoms.pbc import min_image_host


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
    origins = np.stack(
        np.meshgrid(
            np.arange(nx, dtype=np.float64),
            np.arange(ny, dtype=np.float64),
            np.arange(nz, dtype=np.float64),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    pos = (origins[:, None, :] + basis[None, :, :]).reshape(-1, 3) * spacing
    box = [nx * spacing, ny * spacing, nz * spacing]
    if jitter > 0.0:
        rng = np.random.default_rng(seed)
        pos = pos + rng.uniform(-jitter, jitter, size=pos.shape)
    return np.ascontiguousarray(pos, dtype=np.float64), box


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


def _brute_force_pairs(pos: np.ndarray, box: list[float], r_list: float) -> set[tuple[int, int]]:
    n = pos.shape[0]
    pairs: set[tuple[int, int]] = set()
    r2_lim = r_list * r_list
    for i in range(n):
        for j in range(i + 1, n):
            d = min_image_host(pos[i], pos[j], box, dtype=np.float64)
            if float(np.dot(d, d)) <= r2_lim:
                pairs.add((i, j))
    return pairs


# ---------------------------------------------------------------------------
# Group 1: Oracle & brute-force completeness (`f64`/`f32`, cell-list & naive fallback)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,atol", [(np.float64, 1e-12), (np.float32, 1e-5)])
@pytest.mark.parametrize("shifted", [False, True])
@pytest.mark.parametrize(
    "n_atoms,box,rc,r_skin",
    [
        (0, [12.0, 12.0, 12.0], 2.5, 0.4),
        (1, [12.0, 12.0, 12.0], 2.5, 0.4),
        (2, [12.0, 12.0, 12.0], 2.5, 0.4),
        (32, [12.0, 14.0, 16.0], 2.5, 0.5),
        (64, [8.0, 12.0, 12.0], 2.5, 0.5),  # L_x = 8 < 3 * 3.0 -> naive builder fallback
        (128, [14.0, 14.0, 14.0], 2.5, 1e-3),  # tight positive r_skin boundary
    ],
)
def test_verlet_nl_matches_oracle_and_brute_force(
    dtype: type[np.floating],
    atol: float,
    shifted: bool,
    n_atoms: int,
    box: list[float],
    rc: float,
    r_skin: float,
) -> None:
    wp.init()
    pos = (
        np.empty((0, 3), dtype=np.float64)
        if n_atoms == 0
        else _spaced_random_positions(n_atoms, box, min_dist=0.95, seed=100 + n_atoms)
    )
    vec_t = wp.vec3d if dtype is np.float64 else wp.vec3f
    pos_wp = wp.array(pos.astype(dtype), dtype=vec_t, device="cuda:0")
    delta = min(default_delta_round(dtype), 0.5 * r_skin)
    nl = build_verlet_neighbor_list_wp(
        pos_wp, box, rc, r_skin, delta_round=delta, dtype=dtype, device="cuda:0"
    )
    assert int(nl.overflow_flag.numpy()[0]) == 0
    assert nl.rebuild_count == 1
    assert nl.delta_round >= nl.certified_delta_round
    if box[0] < 3.0 * (rc + r_skin + nl.delta_round):
        assert nl.grid is None
    else:
        assert nl.grid is not None

    gpu_pairs = {tuple(map(int, row)) for row in nl.to_pairs(ordered=True)}
    brute_rc_pairs = _brute_force_pairs(pos, box, rc)
    assert brute_rc_pairs <= gpu_pairs
    if dtype is np.float64:
        brute_rlist_pairs = _brute_force_pairs(pos, box, rc + r_skin)
        assert gpu_pairs == brute_rlist_pairs

    offsets, indices = nl.to_csr()
    assert len(offsets) == n_atoms + 1
    assert int(offsets[-1]) == len(indices)

    if nl.grid is not None:
        ora_nl = verlet_neighbors(
            pos.tolist(), box=box, rc=rc, r_skin=r_skin, delta_round=nl.delta_round
        )
        assert ora_nl["overflow"] is False
        if dtype is np.float64:
            assert gpu_pairs == {tuple(p) for p in ora_nl["pairs"]}
            assert offsets.tolist() == ora_nl["offsets"]
            assert indices.tolist() == ora_nl["indices"]

    eps, sig = 1.1, 1.0
    oracle_lj = lj_eval(pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, shifted=shifted)
    warp_lj = lj_energy_forces(
        pos,
        box=box,
        epsilon=eps,
        sigma=sig,
        rc=rc,
        shifted=shifted,
        method="verlet",
        r_skin=r_skin,
        delta_round=delta,
        dtype=dtype,
        device="cuda:0",
    )
    rel_tol = 1e-4 if dtype is np.float32 else 0.0
    assert warp_lj.energy == pytest.approx(oracle_lj["energy"], abs=atol, rel=rel_tol)
    assert warp_lj.lrc == pytest.approx(oracle_lj["lrc"], abs=1e-13, rel=0.0)
    assert np.allclose(
        warp_lj.forces,
        np.array(oracle_lj["forces"], dtype=np.float64).reshape(pos.shape),
        atol=1e-4 if dtype is np.float32 else atol,
        rtol=rel_tol,
    )


def test_verlet_nl_n864_fcc_matches_oracle_f64_and_f32() -> None:
    pos, box = _make_fcc_positions(6, 6, 6, spacing=1.65, jitter=0.08, seed=11)
    eps, sig, rc, r_skin = 1.0, 1.0, 2.5, 0.35
    ora = lj_verlet_eval(
        pos.tolist(), box=box, epsilon=eps, sigma=sig, rc=rc, r_skin=r_skin, shifted=False
    )
    assert ora["overflow"] is False

    res_f64 = lj_energy_forces(
        pos, box=box, epsilon=eps, sigma=sig, rc=rc, method="verlet", r_skin=r_skin, dtype=np.float64
    )
    assert res_f64.energy == pytest.approx(ora["energy"], abs=1e-12, rel=1e-12)
    assert np.allclose(res_f64.forces, ora["forces"], atol=1e-12, rtol=1e-12)

    res_f32 = lj_energy_forces(
        pos, box=box, epsilon=eps, sigma=sig, rc=rc, method="verlet", r_skin=r_skin, dtype=np.float32
    )
    assert res_f32.energy == pytest.approx(ora["energy"], abs=1e-4, rel=1e-5)
    max_f = float(np.max(np.abs(ora["forces"])))
    assert float(np.max(np.abs(res_f32.forces - ora["forces"])) / max_f) < 1e-5


# ---------------------------------------------------------------------------
# Group 2: PBC crossings (`wrap_positions=True` vs `False`) & rounding boundaries
# ---------------------------------------------------------------------------


def test_pbc_wrapping_crossings_cause_zero_false_rebuilds() -> None:
    wp.init()
    box = [12.0, 12.0, 12.0]
    rc, r_skin, delta = 2.5, 0.6, 1e-10
    pos0 = np.array(
        [
            [0.03, 2.0, 2.0],
            [11.97, 2.0, 2.0],
            [5.0, 5.0, 5.0],
            [6.4, 5.0, 5.0],
        ],
        dtype=np.float64,
    )
    pos_wp = wp.array(pos0, dtype=wp.vec3d, device="cuda:0")
    nl = build_verlet_neighbor_list_wp(
        pos_wp, box, rc, r_skin, delta_round=delta, dtype=np.float64, device="cuda:0"
    )
    assert nl.mean_neighbors() > 0.0

    # Wrap atom 0 across x=0 -> 11.95 (true disp = -0.08) and atom 1 across x=12 -> 0.05 (disp = +0.08).
    pos_wrapped = np.array(
        [
            [11.95, 2.0, 2.0],
            [0.05, 2.0, 2.0],
            [5.05, 5.0, 5.0],
            [6.35, 5.0, 5.0],
        ],
        dtype=np.float64,
    )
    pos_wrapped_wp = wp.array(pos_wrapped, dtype=wp.vec3d, device="cuda:0")
    for crit in ("max_disp", "top2"):
        assert check_verlet_displacement_wp(pos_wrapped_wp, nl, criterion=crit) is False

    nl_after = ensure_verlet_neighbor_list_wp(
        pos_wrapped_wp, box, rc, r_skin, delta_round=delta, neighbor_list=nl, dtype=np.float64
    )
    assert nl_after.rebuild_count == 1


def test_cutoff_and_displacement_certificate_boundaries() -> None:
    wp.init()
    box = [14.0, 14.0, 14.0]
    rc, r_skin, delta = 2.5, 0.6, 0.05
    # thresh = 0.55, half_thresh = 0.275
    ref = np.array(
        [
            [1.0, 1.0, 1.0],
            [1.0 + rc, 1.0, 1.0],  # exact rc
            [1.0 + rc + r_skin - 1e-12, 5.0, 1.0],
            [8.0, 8.0, 8.0],
        ],
        dtype=np.float64,
    )
    ref_wp = wp.array(ref, dtype=wp.vec3d, device="cuda:0")
    nl = build_verlet_neighbor_list_wp(
        ref_wp, box, rc, r_skin, delta_round=delta, dtype=np.float64, device="cuda:0"
    )
    pairs = {tuple(map(int, p)) for p in nl.to_pairs(ordered=True)}
    assert (0, 1) in pairs

    # Move only atom 0 by 0.40 (> half_thresh=0.275, < thresh=0.55):
    # max_disp triggers rebuild, whereas top2 (0.40 + 0.0 <= 0.55) certifies reuse.
    moved_one = ref.copy()
    moved_one[0, 0] += 0.40
    moved_one_wp = wp.array(moved_one, dtype=wp.vec3d, device="cuda:0")
    assert check_verlet_displacement_wp(moved_one_wp, nl, criterion="max_disp") is True
    assert check_verlet_displacement_wp(moved_one_wp, nl, criterion="top2") is False

    # Move atom 3 by 0.16 -> top2 = 0.40 + 0.16 = 0.56 > 0.55 -> top2 triggers rebuild too.
    moved_two = moved_one.copy()
    moved_two[3, 0] += 0.16
    moved_two_wp = wp.array(moved_two, dtype=wp.vec3d, device="cuda:0")
    assert check_verlet_displacement_wp(moved_two_wp, nl, criterion="top2") is True


# ---------------------------------------------------------------------------
# Group 3: Multi-step MD trajectory (`wrap_positions` True/False) & Autodiff
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype,atol,rtol", [(np.float64, 1e-12, 1e-12), (np.float32, 1e-3, 1e-4)])
@pytest.mark.parametrize("wrap_positions", [True, False])
def test_multistep_md_trajectory_matches_cell_list(
    dtype: type[np.floating],
    atol: float,
    rtol: float,
    wrap_positions: bool,
) -> None:
    pos0, box = _make_fcc_positions(6, 6, 6, spacing=1.65, jitter=0.05, seed=7)
    n_atoms = pos0.shape[0]
    rng = np.random.default_rng(42)
    vel0 = rng.normal(0.0, 0.8, size=(n_atoms, 3))
    vel0 -= np.mean(vel0, axis=0, keepdims=True)
    # Place atoms near box faces to force boundary crossings when wrap_positions=True.
    pos0 = (pos0 + np.array([box[0] - 0.1, 0.0, 0.0])) % np.array(box)

    lj = {"epsilon": 1.0, "sigma": 1.0, "rc": 2.5, "shifted": True}
    r_skin = 0.5
    dt = 0.005
    n_steps = 30

    f0 = lj_energy_forces(pos0, box=box, **lj, method="cell_list", dtype=dtype).forces
    buf_ref = VerletBuffers.from_numpy(pos0, vel0, f0, 1.0, box=box, rc=lj["rc"], dtype=dtype)
    buf_verlet = VerletBuffers.from_numpy(
        pos0, vel0, f0, 1.0, box=box, rc=lj["rc"], r_skin=r_skin, dtype=dtype
    )

    nl = None
    for _ in range(n_steps):
        verlet_step_wp(
            buf_ref.pos,
            buf_ref.vel,
            buf_ref.forces,
            buf_ref.masses,
            dt,
            box=box,
            wrap_positions=wrap_positions,
            lj=lj,
            method="cell_list",
            cell_buffers=buf_ref.cell_buffers,
            dtype=dtype,
        )
        nl = verlet_step_wp(
            buf_verlet.pos,
            buf_verlet.vel,
            buf_verlet.forces,
            buf_verlet.masses,
            dt,
            box=box,
            wrap_positions=wrap_positions,
            lj=lj,
            method="verlet",
            r_skin=r_skin,
            neighbor_buffers=buf_verlet.neighbor_buffers,
            neighbor_list=nl,
            dtype=dtype,
        )

    assert nl is not None
    assert 1 <= nl.rebuild_count < n_steps
    assert int(nl.overflow_flag.numpy()[0]) == 0
    assert np.allclose(buf_verlet.pos.numpy(), buf_ref.pos.numpy(), atol=atol, rtol=rtol)
    assert np.allclose(buf_verlet.vel.numpy(), buf_ref.vel.numpy(), atol=atol, rtol=rtol)
    assert np.allclose(buf_verlet.forces.numpy(), buf_ref.forces.numpy(), atol=atol, rtol=rtol)


def test_verlet_step_wrapper_and_autodiff_parity() -> None:
    pos, box = _make_fcc_positions(5, 5, 5, spacing=1.65, jitter=0.06, seed=3)
    rng = np.random.default_rng(9)
    vel = rng.normal(0.0, 0.3, size=pos.shape)
    lj = {"epsilon": 1.05, "sigma": 1.0, "rc": 2.5, "shifted": True}
    f0 = lj_energy_forces(pos, box=box, **lj, method="verlet", r_skin=0.4).forces

    step_ref = verlet_step_warp(pos, vel, f0, 1.0, 0.005, box=box, lj=lj, method="cell_list")
    step_nl = verlet_step_warp(
        pos, vel, f0, 1.0, 0.005, box=box, lj=lj, method="verlet", r_skin=0.4
    )
    assert np.allclose(step_nl.positions, step_ref.positions, atol=1e-12)
    assert np.allclose(step_nl.velocities, step_ref.velocities, atol=1e-12)
    assert np.allclose(step_nl.forces, step_ref.forces, atol=1e-12)

    for dtype, atol in ((np.float64, 1e-11), (np.float32, 1e-4)):
        ad_nl = lj_forces_autodiff(pos, box=box, **lj, method="verlet", r_skin=0.4, dtype=dtype)
        ad_cl = lj_forces_autodiff(pos, box=box, **lj, method="cell_list", dtype=dtype)
        assert ad_nl.energy == pytest.approx(ad_cl.energy, abs=atol, rel=1e-5)
        assert np.allclose(ad_nl.forces, ad_cl.forces, atol=atol, rtol=1e-5)


# ---------------------------------------------------------------------------
# Group 4: Forced overflow resize/rebuild, CUDA Graph capture, and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("init_cap", [1, 2])
def test_forced_capacity_overflow_resizes_and_certifies_zero_overflow(init_cap: int) -> None:
    wp.init()
    pos, box = _make_fcc_positions(5, 5, 5, spacing=1.65, jitter=0.05, seed=21)
    pos_wp = wp.array(pos, dtype=wp.vec3d, device="cuda:0")
    bufs = VerletNeighborBuffers.allocate(
        len(pos), max_neighbors=init_cap, dtype=np.float64, device="cuda:0"
    )
    nl = build_verlet_neighbor_list_wp(
        pos_wp, box, rc=2.5, r_skin=0.4, buffers=bufs, max_neighbors=init_cap, dtype=np.float64
    )
    assert int(nl.overflow_flag.numpy()[0]) == 0
    assert nl.resize_count >= 1
    assert nl.max_neighbors > init_cap

    forces_wp = wp.empty(len(pos), dtype=wp.vec3d, device="cuda:0")
    energy_wp = wp.zeros(1, dtype=wp.float64, device="cuda:0")
    lj_energy_forces_wp(
        pos_wp,
        forces_wp,
        energy_wp,
        box=box,
        rc=2.5,
        method="verlet",
        neighbor_list=nl,
        check_displacement=False,
        dtype=np.float64,
    )
    ref = lj_energy_forces(pos, box=box, rc=2.5, method="cell_list", dtype=np.float64)
    assert float(energy_wp.numpy()[0]) == pytest.approx(ref.energy, abs=1e-12, rel=1e-12)
    assert np.allclose(forces_wp.numpy(), ref.forces, atol=1e-12, rtol=1e-12)


def test_cuda_graph_capture_verlet_nl() -> None:
    wp.init()
    pos0, box = _make_fcc_positions(4, 4, 4, spacing=1.65, jitter=0.04, seed=5)
    vel0 = np.zeros_like(pos0)
    lj = {"epsilon": 1.0, "sigma": 1.0, "rc": 2.5, "shifted": True}
    r_skin = 0.5
    dt = 0.002

    bufs = VerletBuffers.from_numpy(
        pos0, vel0, None, 1.0, box=box, rc=lj["rc"], r_skin=r_skin, dtype=np.float32
    )
    pos_wp = bufs.pos
    nl = ensure_verlet_neighbor_list_wp(
        pos_wp, box, lj["rc"], r_skin, buffers=bufs.neighbor_buffers, dtype=np.float32
    )

    # Capturing with check_displacement=True must fail loudly instead of silently syncing.
    with (
        pytest.raises(RuntimeError, match="check_displacement=False"),
        wp.ScopedCapture(device="cuda:0"),
    ):
        lj_energy_forces_wp(
            bufs.pos,
            bufs.forces,
            bufs.energy,
            box=box,
            epsilon=lj["epsilon"],
            sigma=lj["sigma"],
            rc=lj["rc"],
            shifted=True,
            method="verlet",
            neighbor_list=nl,
            check_displacement=True,
            dtype=np.float32,
        )
    wp.synchronize_device("cuda:0")

    # Valid 2-graph capture: step1 + launch_displacement_check_wp, and force + step2.
    lj_energy_forces_wp(
        bufs.pos,
        bufs.forces,
        bufs.energy,
        box=box,
        epsilon=lj["epsilon"],
        sigma=lj["sigma"],
        rc=lj["rc"],
        shifted=True,
        method="verlet",
        compute_energy=False,
        neighbor_list=nl,
        check_displacement=False,
        dtype=np.float32,
    )
    wp.synchronize_device("cuda:0")

    with wp.ScopedCapture(device="cuda:0") as cap1:
        verlet_step_wp(
            bufs.pos,
            bufs.vel,
            bufs.forces,
            bufs.masses,
            dt,
            box=box,
            wrap_positions=True,
            lj=lj,
            energy_wp=bufs.energy,
            compute_energy=False,
            method="verlet",
            neighbor_list=nl,
            check_displacement=False,
            dtype=np.float32,
        )
        launch_displacement_check_wp(bufs.pos, nl)

    for _ in range(5):
        wp.capture_launch(cap1.graph)
    wp.synchronize_device("cuda:0")
    assert np.all(np.isfinite(bufs.pos.numpy()))
    assert np.all(np.isfinite(bufs.forces.numpy()))


def test_verlet_nl_validation_errors() -> None:
    wp.init()
    pos_wp = wp.array(np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]), dtype=wp.vec3d, device="cuda:0")
    box = [12.0, 12.0, 12.0]
    with pytest.raises(ValueError, match="box=None"):
        lj_energy_forces([[0.0, 0.0, 0.0]], box=None, method="verlet")
    with pytest.raises(ValueError, match="r_skin"):
        build_verlet_neighbor_list_wp(pos_wp, box, rc=2.5, r_skin=-0.1)
    with pytest.raises(ValueError, match="Certified rounding margin"):
        build_verlet_neighbor_list_wp(pos_wp, box, rc=2.5, r_skin=0.0, dtype=np.float64)
    pos32_wp = wp.array(
        np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]], dtype=np.float32),
        dtype=wp.vec3f,
        device="cuda:0",
    )
    with pytest.raises(ValueError, match="Certified rounding margin"):
        build_verlet_neighbor_list_wp(pos32_wp, box, rc=2.5, r_skin=0.0, dtype=np.float32)
    with pytest.raises(ValueError, match="delta_round"):
        build_verlet_neighbor_list_wp(pos_wp, box, rc=2.5, r_skin=0.2, delta_round=0.3)
    with pytest.raises(ValueError, match="enforce_policy"):
        build_verlet_neighbor_list_wp(pos_wp, box, rc=2.5, r_skin=0.3, enforce_policy="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="criterion"):
        nl = build_verlet_neighbor_list_wp(pos_wp, box, rc=2.5, r_skin=0.3)
        check_verlet_displacement_wp(pos_wp, nl, criterion="bad_crit")
    with pytest.raises(TypeError, match="bool"):
        VerletNeighborBuffers.allocate(4, max_neighbors=True)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Group 5: Certified rounding margin (`certified_delta_round`) & Policy C
# ---------------------------------------------------------------------------


def _lean_certified_delta_round_exact(
    box: tuple[float, float, float],
    cell_counts: tuple[int, int, int] | None,
    r_list: float,
    x_max: float,
    dtype: type[np.floating],
    use_div: bool,
) -> float:
    import math
    from fractions import Fraction

    u = Fraction(1, 1 << 24) if dtype is np.float32 else Fraction(1, 1 << 53)
    eta = Fraction(1, 1 << 150) if dtype is np.float32 else Fraction(1, 1 << 1075)
    r_q = Fraction(r_list)
    x_q = Fraction(x_max)
    r_inv = Fraction(0) if use_div else 2 * u
    a_inv = Fraction(0) if use_div else 2 * eta
    r_r2 = 4 * u
    a_r2 = 2 * eta

    def wrap_err(L: Fraction) -> Fraction:
        return u * (1 + 3 * u + u * u) * x_q + (u * (2 + u) * (1 + eta) + eta) * L + (1 + u) * eta

    def cell_axis(L: Fraction, m: int) -> Fraction:
        mq = Fraction(m)
        return wrap_err(L) + u * L + ((1 + u) ** 3 - 1) * L + (1 + u) * eta / mq + (L / mq) * eta

    e_d = 4 * u * (1 + u) * x_q + u * (2 + u) * r_q + (1 + u) * eta
    cut = (
        (((1 + u) ** 3 - 1) + r_r2) * r_q
        + ((1 + u) ** 3) * (Fraction(7, 2) * e_d + 3 * (e_d * e_d) / r_q)
        + (3 * ((1 + u) ** 2) * eta + a_r2) / r_q
    )
    quots = [
        ((1 + u) * (u + r_inv + u * r_inv) + u) * (2 * x_q)
        + ((1 + u) ** 2) * a_inv * (2 * x_q) * Fraction(L)
        + eta * Fraction(L)
        for L in box
    ]
    terms = [cut, *quots]
    if cell_counts is not None:
        c3 = Fraction(7, 4) * max(
            cell_axis(Fraction(box[k]), cell_counts[k]) for k in range(3)
        )
        terms.append(c3)
    exact = max(terms)
    out = float(exact)
    return math.nextafter(out, math.inf) if Fraction(out) < exact else out


def test_certified_delta_round_unit_and_lean_parity() -> None:
    d32_scalar = certified_delta_round(20.0, 2.5, 0.5, 20.0, np.float32)
    d32_tuple = certified_delta_round((20.0, 20.0, 20.0), 2.5, 0.5, 20.0, np.float32)
    assert d32_scalar == d32_tuple
    assert d32_scalar > default_delta_round(np.float32)  # 1e-5 was under-conservative at L=20
    assert d32_scalar == _lean_certified_delta_round_exact(
        (20.0, 20.0, 20.0), (6, 6, 6), 3.0, 20.0, np.float32, use_div=False
    )

    d64 = certified_delta_round((20.0, 20.0, 20.0), 2.5, 0.5, 20.0, np.float64)
    assert 0.0 < d64 < default_delta_round(np.float64)
    assert d64 == _lean_certified_delta_round_exact(
        (20.0, 20.0, 20.0), (6, 6, 6), 3.0, 20.0, np.float64, use_div=True
    )

    # Monotonicity in max_abs_coord, r_list, and box size
    assert certified_delta_round(20.0, 2.5, 0.5, 100.0, np.float32) > d32_scalar
    assert certified_delta_round(20.0, 2.5, 0.5, 1e4, np.float64) > default_delta_round(np.float64)
    assert certified_delta_round(30.0, 2.5, 0.5, 20.0, np.float32) > d32_scalar

    # Naive fallback omits cellDeltaRound3D when L < 3 * (rc + r_skin)
    d32_naive = certified_delta_round((8.0, 12.0, 12.0), 2.5, 0.5, 12.0, np.float32)
    assert d32_naive == _lean_certified_delta_round_exact(
        (8.0, 12.0, 12.0), None, 3.0, 12.0, np.float32, use_div=False
    )

    # Validation errors
    with pytest.raises(TypeError, match="bool"):
        certified_delta_round(True, 2.5, 0.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="bool"):
        certified_delta_round(20.0, 2.5, 0.5, max_abs_coord=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="finite"):
        certified_delta_round(20.0, 2.5, 0.5, max_abs_coord=float("nan"))
    with pytest.raises(ValueError, match=">= 3"):
        certified_delta_round(20.0, 2.5, 0.5, 20.0, cell_counts=2)
    with pytest.raises(TypeError, match="use_inv_l"):
        certified_delta_round(20.0, 2.5, 0.5, 20.0, use_inv_l=1)  # type: ignore[arg-type]


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_compute_max_abs_coord_wp_and_nonfinite_rejection(dtype: type[np.floating]) -> None:
    wp.init()
    vec_t = wp.vec3d if dtype is np.float64 else wp.vec3f
    empty_wp = wp.empty(0, dtype=vec_t, device="cuda:0")
    assert compute_max_abs_coord_wp(empty_wp, dtype=dtype, device="cuda:0") == 0.0

    pts = np.array([[1.5, -2.25, 0.5], [-12.5, 3.0, -4.0]], dtype=dtype)
    pts_wp = wp.array(pts, dtype=vec_t, device="cuda:0")
    assert compute_max_abs_coord_wp(pts_wp, dtype=dtype, device="cuda:0") == pytest.approx(12.5)

    for bad_val in (np.nan, np.inf, -np.inf):
        bad = pts.copy()
        bad[1, 0] = bad_val
        bad_wp = wp.array(bad, dtype=vec_t, device="cuda:0")
        with pytest.raises(ValueError, match="non-finite"):
            compute_max_abs_coord_wp(bad_wp, dtype=dtype, device="cuda:0")


def test_policy_c_auto_expand_reject_and_drift_invalidation() -> None:
    wp.init()
    box = [14.0, 14.0, 14.0]
    rc, r_skin = 2.5, 0.5
    pos = _spaced_random_positions(32, box, min_dist=0.95, seed=77)
    # Shift unwrapped coords by +200*L so static 1e-5 is far under-conservative in f32.
    pos_shifted = pos + np.array([200.0 * box[0], 0.0, 0.0])
    pos32_wp = wp.array(pos_shifted.astype(np.float32), dtype=wp.vec3f, device="cuda:0")

    # Under Policy C (expand), delta_round=1e-5 expands to >= certified_delta_round and reuses cleanly.
    nl = build_verlet_neighbor_list_wp(
        pos32_wp, box, rc, r_skin, delta_round=1e-5, dtype=np.float32, device="cuda:0"
    )
    assert nl.requested_delta_round == pytest.approx(1e-5)
    assert nl.certified_delta_round > 1e-5
    assert nl.delta_round == nl.certified_delta_round
    assert nl.certified_max_abs_coord >= float(np.max(np.abs(pos_shifted.astype(np.float32))))
    assert nl.rebuild_count == 1

    # Reusing with same requested delta_round=1e-5 does not trigger spurious rebuild.
    nl2 = ensure_verlet_neighbor_list_wp(
        pos32_wp, box, rc, r_skin, delta_round=1e-5, neighbor_list=nl, dtype=np.float32
    )
    assert nl2.rebuild_count == 1

    # Explicit enforce_policy="reject" fails closed when delta_round < certified_delta_round.
    with pytest.raises(ValueError, match="enforce_policy='reject'"):
        build_verlet_neighbor_list_wp(
            pos32_wp,
            box,
            rc,
            r_skin,
            delta_round=1e-5,
            enforce_policy="reject",
            dtype=np.float32,
        )
    # Reusing an auto-expanded list with enforce_policy="reject" also refuses silent reuse.
    with pytest.raises(ValueError, match="enforce_policy='reject'"):
        ensure_verlet_neighbor_list_wp(
            pos32_wp,
            box,
            rc,
            r_skin,
            delta_round=1e-5,
            neighbor_list=nl,
            enforce_policy="reject",
            dtype=np.float32,
        )
    # Passing >= certified_delta_round succeeds under reject policy.
    nl_ok = build_verlet_neighbor_list_wp(
        pos32_wp,
        box,
        rc,
        r_skin,
        delta_round=nl.certified_delta_round,
        enforce_policy="reject",
        dtype=np.float32,
    )
    assert nl_ok.delta_round == nl.certified_delta_round

    # Zero-minimum-image periodic shift beyond certified_max_abs_coord must force rebuild (bit 2).
    k_shift = float(np.ceil((nl.certified_max_abs_coord + 50.0) / box[0]))
    drifted = pos_shifted.copy()
    drifted[0, 0] += k_shift * box[0]
    drifted_wp = wp.array(drifted.astype(np.float32), dtype=wp.vec3f, device="cuda:0")
    assert check_verlet_displacement_wp(drifted_wp, nl, criterion="max_disp") is True
    assert check_verlet_displacement_wp(drifted_wp, nl, criterion="top2") is True

    nl_rebuilt = ensure_verlet_neighbor_list_wp(
        drifted_wp,
        box,
        rc,
        r_skin,
        delta_round=1e-5,
        neighbor_list=nl,
        check_displacement=False,
        dtype=np.float32,
    )
    assert nl_rebuilt.rebuild_count == 2
    assert nl_rebuilt.certified_max_abs_coord >= float(np.max(np.abs(drifted.astype(np.float32))))

    # Inject NaN -> check_verlet_displacement_wp flags rebuild and rebuild rejects fail-closed.
    nan_arr = pos_shifted.astype(np.float32)
    nan_arr[0, 1] = np.nan
    nan_wp = wp.array(nan_arr, dtype=wp.vec3f, device="cuda:0")
    assert check_verlet_displacement_wp(nan_wp, nl_rebuilt, criterion="top2") is True
    with pytest.raises(ValueError, match="non-finite"):
        ensure_verlet_neighbor_list_wp(
            nan_wp, box, rc, r_skin, delta_round=1e-5, neighbor_list=nl_rebuilt, dtype=np.float32
        )

    # Huge unwrapped coordinates exceeding r_skin in f32 fail closed with ValueError.
    huge_wp = wp.array((pos + 2.0e7).astype(np.float32), dtype=wp.vec3f, device="cuda:0")
    with pytest.raises(ValueError, match="Certified rounding margin"):
        build_verlet_neighbor_list_wp(huge_wp, box, rc, r_skin, dtype=np.float32)


def test_shifted_f32_boundary_completeness_and_oracle_parity() -> None:
    wp.init()
    box = [15.0, 15.0, 15.0]
    rc, r_skin = 2.5, 0.5
    pos0 = _spaced_random_positions(48, box, min_dist=0.95, seed=314)
    # Place exact rc boundary pair (0, 1) and shift entire system to |x| ~ 5000.
    pos0[0] = [1.0, 2.0, 2.0]
    pos0[1] = [1.0 + rc, 2.0, 2.0]
    pos_shifted = pos0 + np.array([5000.0, -5000.0, 5000.0])
    pos32 = pos_shifted.astype(np.float32)
    pos32_f64 = pos32.astype(np.float64)
    pos32_wp = wp.array(pos32, dtype=wp.vec3f, device="cuda:0")

    nl = build_verlet_neighbor_list_wp(
        pos32_wp, box, rc, r_skin, delta_round=1e-5, dtype=np.float32, device="cuda:0"
    )
    assert nl.delta_round > 1e-3  # Expanded beyond static 1e-5
    gpu_pairs = {tuple(map(int, row)) for row in nl.to_pairs(ordered=True)}
    brute_rc = _brute_force_pairs(pos32_f64, box, rc)
    assert brute_rc <= gpu_pairs
    assert (0, 1) in gpu_pairs

    ora = verlet_neighbors(
        pos32_f64.tolist(), box=box, rc=rc, r_skin=r_skin, delta_round=nl.delta_round
    )
    assert ora["overflow"] is False
    assert brute_rc <= {tuple(p) for p in ora["pairs"]}


def test_certified_delta_round_fraction_parity_randomized_sweep() -> None:
    import random
    from fractions import Fraction

    def _exact_cutoff_q(
        r_q: Fraction, x_q: Fraction, u: Fraction, eta: Fraction
    ) -> Fraction:
        e_d = 4 * u * (1 + u) * x_q + u * (2 + u) * r_q + (1 + u) * eta
        return (
            (((1 + u) ** 3 - 1) + 4 * u) * r_q
            + ((1 + u) ** 3) * (Fraction(7, 2) * e_d + 3 * (e_d * e_d) / r_q)
            + (3 * ((1 + u) ** 2) * eta + 2 * eta) / r_q
        )

    # Known upward-rounding float64(rc + r_skin) > Fraction(rc) + Fraction(r_skin) cases.
    edge_cases = [
        ((50.0, 50.0, 50.0), 2.896930265313521, 0.3227930995096944, 1e7, np.float32, True),
        ((50.0, 50.0, 50.0), 0.6156090470243414, 0.2851782255177719, 1e7, np.float32, True),
        ((50.0, 50.0, 50.0), 1.7971382974930865, 0.073823006635804, 1e7, np.float32, True),
        ((50.0, 50.0, 50.0), 3.806096467292348, 2.605189272579388e-16, 1e8, np.float32, True),
        (
            (40.12158906232552, 17.10040390668253, 32.418509482839326),
            3.2887816392438944,
            0.28728499932443846,
            1e7,
            np.float32,
            True,
        ),
    ]
    for box, rc, r_skin, x_max, dt, inv_l in edge_cases:
        u = Fraction(1, 1 << 24) if dt is np.float32 else Fraction(1, 1 << 53)
        eta = Fraction(1, 1 << 150) if dt is np.float32 else Fraction(1, 1 << 1075)
        py_val = certified_delta_round(box, rc, r_skin, x_max, dt, use_inv_l=inv_l)
        exact_sum = _exact_cutoff_q(Fraction(rc) + Fraction(r_skin), Fraction(x_max), u, eta)
        exact_f64 = _exact_cutoff_q(Fraction(rc + r_skin), Fraction(x_max), u, eta)
        assert Fraction(py_val) >= max(exact_sum, exact_f64)

    rng = random.Random(123)
    u32, eta32 = Fraction(1, 1 << 24), Fraction(1, 1 << 150)
    for _ in range(5000):
        rc = rng.uniform(0.5, 4.0)
        r_skin = rng.uniform(0.01, 0.5)
        x_max = rng.choice([1e4, 1e5, 1e6, 1e7])
        py_val = certified_delta_round((50.0, 50.0, 50.0), rc, r_skin, x_max, np.float32, use_inv_l=True)
        exact_sum = _exact_cutoff_q(Fraction(rc) + Fraction(r_skin), Fraction(x_max), u32, eta32)
        exact_f64 = _exact_cutoff_q(Fraction(rc + r_skin), Fraction(x_max), u32, eta32)
        assert Fraction(py_val) >= max(exact_sum, exact_f64)

    rng_ext = random.Random(456)
    for _ in range(500):
        rc = rng_ext.uniform(0.5, 4.0)
        r_skin = 10.0 ** rng_ext.uniform(-16.0, -1.0)
        x_max = rng_ext.choice([1e4, 1e6, 1e8])
        py_val = certified_delta_round((50.0, 50.0, 50.0), rc, r_skin, x_max, np.float32, use_inv_l=True)
        exact_sum = _exact_cutoff_q(Fraction(rc) + Fraction(r_skin), Fraction(x_max), u32, eta32)
        exact_f64 = _exact_cutoff_q(Fraction(rc + r_skin), Fraction(x_max), u32, eta32)
        assert Fraction(py_val) >= max(exact_sum, exact_f64)


def test_float32_cell_grid_box_rounding_regression() -> None:
    wp.init()
    box = (9.0000003, 20.0, 20.0)
    rs = 2e-5
    lo, hi = 2.99995, 2.99999
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        if mid + rs + certified_delta_round(box, mid, rs, 20.0, np.float32, cell_counts=(3, 6, 6)) < 3.00000005:
            lo = mid
        else:
            hi = mid
    rc = 0.5 * (lo + hi)

    pos_np = np.array([[0.1, 1.0, 1.0], [2.9, 1.0, 1.0]], dtype=np.float32)
    pos_wp = wp.array(pos_np, dtype=wp.vec3f, device="cuda:0")
    bufs = VerletBuffers.from_numpy(
        pos_np, np.zeros_like(pos_np), None, 1.0, box=box, rc=rc, r_skin=rs, dtype=np.float32
    )
    nl = build_verlet_neighbor_list_wp(
        pos_wp, box, rc, rs, buffers=bufs.neighbor_buffers, dtype=np.float32, device="cuda:0"
    )
    assert nl.grid is None or float(np.float32(box[0])) / nl.grid.nx >= nl.r_list + nl.delta_round

    # Also verify grid count shrinks (4 -> 3) when float32(12.0000003) == 12.0 crosses M_x=4 boundary.
    box_shrink = (12.0000003, 20.0, 20.0)
    nl_shrink = build_verlet_neighbor_list_wp(
        pos_wp, box_shrink, rc, rs, dtype=np.float32, device="cuda:0"
    )
    assert nl_shrink.grid is not None
    assert nl_shrink.grid.nx == 3
    assert float(np.float32(box_shrink[0])) / nl_shrink.grid.nx >= nl_shrink.r_list + nl_shrink.delta_round


def test_float32_x_budget_ulp_up_rounding_drift_regression() -> None:
    from dataclasses import replace

    wp.init()
    box = [100.3, 14.0, 14.0]
    rc, r_skin = 2.5, 0.5
    pos0 = np.array([[0.1, 1.0, 1.0], [2.0, 1.0, 1.0]], dtype=np.float32)
    pos0_wp = wp.array(pos0, dtype=wp.vec3f, device="cuda:0")
    nl = build_verlet_neighbor_list_wp(pos0_wp, box, rc, r_skin, dtype=np.float32, device="cuda:0")
    assert nl.certified_max_abs_coord == float(np.float32(100.3))

    drifted = pos0.copy()
    drifted[0, 0] = float(np.float32(100.3))
    drifted_wp = wp.array(drifted, dtype=wp.vec3f, device="cuda:0")
    cmax = float(np.max(np.abs(drifted)))
    assert (
        check_verlet_displacement_wp(drifted_wp, nl, criterion="top2")
        or certified_delta_round(box, rc, r_skin, cmax, np.float32) <= nl.delta_round
    )

    # Even if certified_max_abs_coord is unquantized float64 < float32(100.3), GPU check must catch it.
    nl_unquantized = replace(nl, certified_max_abs_coord=100.3)
    assert check_verlet_displacement_wp(drifted_wp, nl_unquantized, criterion="top2") is True
    assert check_verlet_displacement_wp(drifted_wp, nl_unquantized, criterion="max_disp") is True
