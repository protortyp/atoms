"""Unit, OpenMM 8.6.1 Reference parity, finite-difference, symmetry, and schema tests for `ewald_eval`."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import openmm
import pytest
import scipy.special
from openmm import unit

from atoms import OracleError
from atoms.oracle import (
    DEFAULT_COULOMB14_SCALE,
    DEFAULT_COULOMB_CONST,
    ewald_eval,
    run_oracle_json,
)


def _openmm_ewald_eval(
    positions: list[list[float]],
    charges: list[float],
    box: list[float],
    rc: float,
    *,
    tol: float = 5e-4,
    exclusions: list[tuple[int, int]] = (),
    pairs14: list[tuple[int, int]] = (),
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    exc_pbc: bool = False,
) -> dict[str, Any]:
    system = openmm.System()
    for _ in positions:
        system.addParticle(12.0)
    system.setDefaultPeriodicBoxVectors([box[0], 0.0, 0.0], [0.0, box[1], 0.0], [0.0, 0.0, box[2]])

    nb = openmm.NonbondedForce()
    nb.setForceGroup(0)
    nb.setReciprocalSpaceForceGroup(1)
    nb.setNonbondedMethod(openmm.NonbondedForce.Ewald)
    nb.setCutoffDistance(rc)
    nb.setEwaldErrorTolerance(tol)
    nb.setUseDispersionCorrection(False)
    nb.setExceptionsUsePeriodicBoundaryConditions(exc_pbc)

    for q in charges:
        nb.addParticle(q, 1.0, 0.0)

    excl_set = {(min(i, j), max(i, j)) for i, j in exclusions if i != j}
    for i, j in sorted(excl_set):
        nb.addException(i, j, 0.0, 1.0, 0.0)

    seen_14: set[tuple[int, int]] = set()
    for i, j in pairs14:
        pair = (min(i, j), max(i, j))
        if i == j or pair in excl_set or pair in seen_14:
            continue
        seen_14.add(pair)
        nb.addException(i, j, coulomb14_scale * charges[i] * charges[j], 1.0, 0.0)

    system.addForce(nb)
    platform = openmm.Platform.getPlatformByName("Reference")
    ctx = openmm.Context(system, openmm.VerletIntegrator(0.001), platform)
    ctx.setPositions(positions)

    st_all = ctx.getState(getEnergy=True, getForces=True, groups=-1)
    st_dir = ctx.getState(getEnergy=True, getForces=True, groups=1 << 0)
    st_rec = ctx.getState(getEnergy=True, getForces=True, groups=1 << 1)

    return {
        "energy": float(st_all.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)),
        "direct_energy": float(st_dir.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)),
        "recip_energy": float(st_rec.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole)),
        "forces": st_all.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer).tolist(),
    }


def _spce_water_box(nx: int = 3, ny: int = 3, nz: int = 3, spacing: float = 0.31) -> tuple[list[list[float]], list[float], list[float], list[tuple[int, int]]]:
    """Generate an nx*ny*nz periodic SPC/E water box in nm."""
    r_oh = 0.1
    theta = math.radians(109.47)
    hx1 = r_oh
    hx2, hy2 = r_oh * math.cos(theta), r_oh * math.sin(theta)
    q_o = -0.8476
    q_h = 0.4238

    positions: list[list[float]] = []
    charges: list[float] = []
    exclusions: list[tuple[int, int]] = []

    idx = 0
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                # Slight deterministic tilt per cell avoids symmetry-degenerate zero forces.
                tilt = 0.03 * ((ix + 2 * iy + 3 * iz) % 5 - 2)
                ox = (ix + 0.3) * spacing
                oy = (iy + 0.35) * spacing
                oz = (iz + 0.4) * spacing
                positions.append([ox, oy, oz])
                positions.append([ox + hx1 * math.cos(tilt), oy + hx1 * math.sin(tilt), oz + 0.01 * tilt])
                positions.append([ox + hx2, oy + hy2 * math.cos(tilt), oz + hy2 * math.sin(tilt)])
                charges.extend([q_o, q_h, q_h])
                exclusions.extend([(idx, idx + 1), (idx, idx + 2), (idx + 1, idx + 2)])
                idx += 3

    box = [nx * spacing, ny * spacing, nz * spacing]
    return positions, charges, box, exclusions


# ---------------------------------------------------------------------------
# Group 1: `erfcFloat` & `erfFloat` Accuracy Across [0, 30]
# ---------------------------------------------------------------------------


def test_erfc_and_erf_float_accuracy() -> None:
    probes = sorted(
        {
            1e-18,
            1e-12,
            1e-6,
            1e-3,
            0.1,
            0.46874,
            0.46875,
            0.46876,
            0.5,
            0.84375,
            1.0,
            1.75,
            2.5,
            3.999,
            4.0,
            4.001,
            6.0,
            10.0,
            15.0,
            20.0,
            23.587,
            26.0,
            26.5,
            26.6,
            26.8,
            27.0,
            27.2,
            27.3,
            28.5,
            30.0,
        }
    )
    pos = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
    box = [4.0, 4.0, 4.0]
    charges = [1.0, 1.0]

    for x in probes:
        res_real = ewald_eval(
            pos,
            charges,
            box,
            alpha=x,
            rc=1.5,
            kmax=[0, 0, 0],
            coulomb_const=1.0,
            include_background=False,
        )
        got_erfc = res_real["terms"]["real"]
        ref_math_erfc = math.erfc(x)
        ref_scipy_erfc = float(scipy.special.erfc(x))

        if x <= 26.5:
            rel_math = abs(got_erfc - ref_math_erfc) / ref_math_erfc
            assert rel_math < 1e-15, f"erfcFloat({x}) rel err vs math.erfc = {rel_math}"
        elif x < 27.3:
            # Subnormal tail: math.erfc gives exact binary64 subnormal; allow <= 2 ULP.
            if ref_math_erfc > 0.0:
                ulp = math.ulp(ref_math_erfc)
                assert abs(got_erfc - ref_math_erfc) <= 2.0 * ulp
        else:
            assert got_erfc == 0.0

        if x <= 4.0:
            assert abs(got_erfc - ref_scipy_erfc) / ref_scipy_erfc < 2e-15
        elif x <= 10.0:
            assert abs(got_erfc - ref_scipy_erfc) / ref_scipy_erfc < 1e-14
        elif x <= 26.5:
            assert abs(got_erfc - ref_scipy_erfc) / ref_scipy_erfc < 1e-13
        else:
            assert abs(got_erfc - ref_scipy_erfc) < 2e-308

        res_excl = ewald_eval(
            pos,
            charges,
            box,
            alpha=x,
            rc=1.5,
            kmax=[0, 0, 0],
            exclusions=[(0, 1)],
            coulomb_const=1.0,
            include_background=False,
        )
        got_erf = -res_excl["terms"]["excl"]
        ref_math_erf = math.erf(x)
        assert abs(got_erf - ref_math_erf) / ref_math_erf < 1e-15


# ---------------------------------------------------------------------------
# Group 2: OpenMM 8.6.1 Reference Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("exc_pbc", [False, True])
@pytest.mark.parametrize("neutral", [True, False])
def test_ewald_eval_openmm_reference_parity(neutral: bool, exc_pbc: bool) -> None:
    box = [2.5, 3.0, 3.5]
    rc = 1.0
    tol = 5e-4
    alpha = math.sqrt(-math.log(2.0 * tol)) / rc
    kmax = [6, 6, 8]

    positions = [
        [0.10, 0.20, 0.30],
        [2.42, 0.25, 0.35],  # straddles x-boundary with atom 0
        [0.65, 1.10, 0.80],
        [1.20, 2.85, 3.30],
        [1.90, 1.50, 2.10],
        [0.35, 2.20, 1.40],
    ]
    if neutral:
        charges = [0.8, -0.8, 0.55, -0.35, -0.50, 0.30]
    else:
        charges = [0.8, -0.5, 0.65, -0.35, -0.50, 0.30]  # net +0.40

    exclusions = [(0, 1), (2, 3)]
    # Include (1, 0) in pairs14 too so we verify exclusions override 1-4 in both Lean and OpenMM helper.
    pairs14 = [(1, 0), (1, 2), (3, 4), (4, 5)]

    lean_res = ewald_eval(
        positions,
        charges,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        coulomb14_scale=DEFAULT_COULOMB14_SCALE,
        exc_pbc=exc_pbc,
    )
    omm_res = _openmm_ewald_eval(
        positions,
        charges,
        box,
        rc,
        tol=tol,
        exclusions=exclusions,
        pairs14=pairs14,
        coulomb14_scale=DEFAULT_COULOMB14_SCALE,
        exc_pbc=exc_pbc,
    )

    assert lean_res["energy"] == pytest.approx(omm_res["energy"], abs=1e-12, rel=1e-12)
    assert lean_res["terms"]["real"] + lean_res["terms"]["excl"] == pytest.approx(
        omm_res["direct_energy"], abs=1e-12, rel=1e-12
    )
    assert (
        lean_res["terms"]["recip"] + lean_res["terms"]["self"] + lean_res["terms"]["bg"]
    ) == pytest.approx(omm_res["recip_energy"], abs=1e-12, rel=1e-12)
    assert np.allclose(lean_res["forces"], omm_res["forces"], atol=1e-12, rtol=1e-12)

    vol = box[0] * box[1] * box[2]
    expected_bg = -DEFAULT_COULOMB_CONST * (math.pi / (2.0 * vol * alpha * alpha)) * (sum(charges) ** 2)
    assert lean_res["terms"]["bg"] == pytest.approx(expected_bg, abs=1e-14, rel=1e-14)
    if neutral:
        assert lean_res["terms"]["bg"] == pytest.approx(0.0, abs=1e-15)


def test_ewald_eval_spce_water_box_openmm_parity() -> None:
    positions, charges, box, exclusions = _spce_water_box(3, 3, 3, spacing=0.31)
    rc = 0.44
    tol = 5e-4
    alpha = math.sqrt(-math.log(2.0 * tol)) / rc
    kmax = [4, 4, 4]

    lean_res = ewald_eval(positions, charges, box, alpha, rc, kmax, exclusions=exclusions)
    omm_res = _openmm_ewald_eval(positions, charges, box, rc, tol=tol, exclusions=exclusions)

    assert lean_res["energy"] == pytest.approx(omm_res["energy"], abs=1e-10, rel=1e-12)
    assert np.allclose(lean_res["forces"], omm_res["forces"], atol=1e-10, rtol=1e-12)


# ---------------------------------------------------------------------------
# Group 3: Central Finite Differences
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("k_mode", "n_sq_max", "include_dipole", "exc_pbc"),
    [
        ("box", None, False, False),
        ("sphere", 14, False, False),
        ("box", None, True, False),
        ("box", None, False, True),
    ],
)
def test_ewald_eval_central_finite_difference_forces(
    k_mode: str,
    n_sq_max: int | None,
    include_dipole: bool,
    exc_pbc: bool,
) -> None:
    box = [2.4, 2.7, 3.0]
    rc = 0.95
    alpha = 2.8
    kmax = [3, 4, 4]
    positions = [
        [0.20, 0.40, 0.30],
        [2.32, 0.48, 0.37],  # near x-seam for exc_pbc=True
        [0.85, 1.25, 0.95],
        [1.45, 2.05, 1.85],
        [0.55, 1.95, 2.45],
    ]
    charges = [0.7, -0.45, 0.35, -0.80, 0.20]
    exclusions = [(0, 1)]
    pairs14 = [(1, 2), (2, 3)]

    kwargs: dict[str, Any] = {
        "charges": charges,
        "box": box,
        "alpha": alpha,
        "rc": rc,
        "kmax": kmax,
        "k_mode": k_mode,
        "n_sq_max": n_sq_max,
        "exclusions": exclusions,
        "pairs14": pairs14,
        "exc_pbc": exc_pbc,
        "include_dipole": include_dipole,
        "epsilon_surf": 2.5,
    }
    base = ewald_eval(positions, **kwargs)
    forces = np.array(base["forces"], dtype=np.float64)

    h = 1e-5
    fd_forces = np.zeros_like(forces)
    for i in range(len(positions)):
        for c in range(3):
            pos_p = [list(p) for p in positions]
            pos_m = [list(p) for p in positions]
            pos_p[i][c] += h
            pos_m[i][c] -= h
            u_p = ewald_eval(pos_p, **kwargs)["energy"]
            u_m = ewald_eval(pos_m, **kwargs)["energy"]
            fd_forces[i, c] = -(u_p - u_m) / (2.0 * h)

    max_abs = float(np.max(np.abs(forces - fd_forces)))
    rel = max_abs / float(np.max(np.abs(forces)))
    assert rel < 1e-9, f"FD rel err = {rel}"


def test_ewald_eval_small_r_exclusion_taylor_guard_fd() -> None:
    box = [3.0, 3.0, 3.0]
    rc = 1.0
    alpha = 2.5
    charges = [0.8, -0.6]
    # Small separation where ar = 2.5 * 5e-4 = 1.25e-3 and 2.5 * 1e-4 = 2.5e-4 (< 5e-2 Taylor guard).
    for sep in (5e-4, 1e-4):
        positions = [[1.0, 1.0, 1.0], [1.0 + sep, 1.0, 1.0]]
        res = ewald_eval(positions, charges, box, alpha, rc, [2, 2, 2], exclusions=[(0, 1)])
        forces = np.array(res["forces"], dtype=np.float64)
        h = 1e-5
        pos_p = [[1.0, 1.0, 1.0], [1.0 + sep + h, 1.0, 1.0]]
        pos_m = [[1.0, 1.0, 1.0], [1.0 + sep - h, 1.0, 1.0]]
        u_p = ewald_eval(pos_p, charges, box, alpha, rc, [2, 2, 2], exclusions=[(0, 1)])["energy"]
        u_m = ewald_eval(pos_m, charges, box, alpha, rc, [2, 2, 2], exclusions=[(0, 1)])["energy"]
        fd_f1x = -(u_p - u_m) / (2.0 * h)
        assert forces[1, 0] == pytest.approx(fd_f1x, rel=1e-7, abs=1e-9)
        assert forces[0, 0] == pytest.approx(-forces[1, 0], abs=1e-14)


# ---------------------------------------------------------------------------
# Group 4: Newton's 3rd Law & Translation Invariance
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("k_mode", ["box", "sphere"])
@pytest.mark.parametrize("neutral", [True, False])
def test_ewald_eval_newton3_and_translation_invariance(k_mode: str, neutral: bool) -> None:
    box = [2.6, 2.9, 3.2]
    rc = 1.0
    alpha = 2.4
    kmax = [3, 3, 3]
    positions = [
        [0.2, 0.3, 0.4],
        [0.9, 1.4, 0.8],
        [1.8, 0.7, 2.2],
        [2.2, 2.5, 1.5],
    ]
    charges = [0.6, -0.6, 0.4, -0.4] if neutral else [0.6, -0.3, 0.4, -0.2]
    exclusions = [(0, 1)]
    pairs14 = [(1, 2)]

    base = ewald_eval(
        positions,
        charges,
        box,
        alpha,
        rc,
        kmax,
        k_mode=k_mode,
        exclusions=exclusions,
        pairs14=pairs14,
    )
    f_sum = np.sum(base["forces"], axis=0)
    assert np.linalg.norm(f_sum) < 1e-11

    shift = [3.7, -5.2, 9.1]
    shifted_pos = [[p[0] + shift[0], p[1] + shift[1], p[2] + shift[2]] for p in positions]
    shifted = ewald_eval(
        shifted_pos,
        charges,
        box,
        alpha,
        rc,
        kmax,
        k_mode=k_mode,
        exclusions=exclusions,
        pairs14=pairs14,
    )
    assert shifted["energy"] == pytest.approx(base["energy"], abs=1e-12, rel=1e-12)
    for key, val in base["terms"].items():
        assert shifted["terms"][key] == pytest.approx(val, abs=1e-12, rel=1e-12)
    assert np.allclose(shifted["forces"], base["forces"], atol=1e-11, rtol=1e-12)

    # With surface dipole enabled: neutral obeys Newton-3 and translation invariance;
    # non-neutral has exact net force -(4*pi*ke / ((2*eps+1)*V)) * (sum q) * M.
    dip_res = ewald_eval(
        positions,
        charges,
        box,
        alpha,
        rc,
        kmax,
        k_mode=k_mode,
        include_dipole=True,
        epsilon_surf=1.5,
    )
    dip_shifted = ewald_eval(
        shifted_pos,
        charges,
        box,
        alpha,
        rc,
        kmax,
        k_mode=k_mode,
        include_dipole=True,
        epsilon_surf=1.5,
    )
    vol = box[0] * box[1] * box[2]
    dipole_vec = np.sum(np.array(charges)[:, None] * np.array(positions), axis=0)
    expected_net = (
        -4.0 * math.pi * DEFAULT_COULOMB_CONST / ((2.0 * 1.5 + 1.0) * vol) * sum(charges)
    ) * dipole_vec
    assert np.allclose(np.sum(dip_res["forces"], axis=0), expected_net, atol=1e-11, rtol=1e-12)
    if neutral:
        assert np.linalg.norm(np.sum(dip_res["forces"], axis=0)) < 1e-11
        assert dip_shifted["energy"] == pytest.approx(dip_res["energy"], abs=1e-12, rel=1e-12)


# ---------------------------------------------------------------------------
# Group 5: Conventions, Boundaries & Edge Cases
# ---------------------------------------------------------------------------


def test_ewald_eval_r_zero_exclusion_limit_matches_openmm() -> None:
    box = [3.0, 3.0, 3.0]
    rc = 1.1
    tol = 5e-4
    alpha = math.sqrt(-math.log(2.0 * tol)) / rc
    kmax = [6, 6, 6]
    positions = [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    charges = [0.75, -0.50]

    lean_res = ewald_eval(positions, charges, box, alpha, rc, kmax, exclusions=[(0, 1)])
    omm_res = _openmm_ewald_eval(positions, charges, box, rc, tol=tol, exclusions=[(0, 1)])

    expected_excl = -DEFAULT_COULOMB_CONST * charges[0] * charges[1] * (2.0 * alpha / math.sqrt(math.pi))
    assert lean_res["terms"]["excl"] == pytest.approx(expected_excl, abs=1e-13, rel=1e-14)
    assert np.allclose(lean_res["forces"], 0.0, atol=1e-13)
    assert lean_res["energy"] == pytest.approx(omm_res["energy"], abs=1e-12, rel=1e-12)


def test_ewald_eval_sphere_vs_box_and_explicit_reference() -> None:
    box = [2.0, 2.2, 2.5]
    rc = 0.8
    alpha = 3.0
    positions = [[0.2, 0.3, 0.4], [1.1, 1.2, 1.4], [1.7, 0.5, 2.0]]
    charges = [0.5, -0.3, -0.2]

    sph_nsq = ewald_eval(positions, charges, box, alpha, rc, k_mode="sphere", n_sq_max=26)
    sph_kmax = ewald_eval(positions, charges, box, alpha, rc, kmax=[5, 5, 5], k_mode="sphere")
    box_kmax = ewald_eval(positions, charges, box, alpha, rc, kmax=[5, 5, 5], k_mode="box")

    assert sph_nsq == sph_kmax
    assert sph_nsq["terms"]["recip"] != box_kmax["terms"]["recip"]

    # Independent explicit Python full-grid reciprocal reference for |n|^2 <= 26.
    vol = box[0] * box[1] * box[2]
    e_recip_ref = 0.0
    f_recip_ref = np.zeros((3, 3), dtype=np.float64)
    pos_arr = np.array(positions, dtype=np.float64)
    q_arr = np.array(charges, dtype=np.float64)
    for nx in range(-5, 6):
        for ny in range(-5, 6):
            for nz in range(-5, 6):
                n2 = nx * nx + ny * ny + nz * nz
                if n2 == 0 or n2 > 26:
                    continue
                k = np.array([2.0 * math.pi * nx / box[0], 2.0 * math.pi * ny / box[1], 2.0 * math.pi * nz / box[2]])
                k2 = float(np.dot(k, k))
                w = DEFAULT_COULOMB_CONST * (2.0 * math.pi / vol) * math.exp(-k2 / (4.0 * alpha * alpha)) / k2
                phases = pos_arr @ k
                ck = float(np.sum(q_arr * np.cos(phases)))
                sk = float(np.sum(q_arr * np.sin(phases)))
                e_recip_ref += w * (ck * ck + sk * sk)
                coeff = 2.0 * w * q_arr * (np.sin(phases) * ck - np.cos(phases) * sk)
                f_recip_ref += coeff[:, None] * k[None, :]

    assert sph_nsq["terms"]["recip"] == pytest.approx(e_recip_ref, abs=1e-13, rel=1e-14)
    # Cross-check pure reciprocal forces by setting rc tiny and no real-space pairs within rc.
    sph_pure = ewald_eval(positions, charges, box, alpha, rc=0.1, k_mode="sphere", n_sq_max=26)
    assert np.allclose(sph_pure["forces"], f_recip_ref, atol=1e-13, rtol=1e-14)


def test_ewald_eval_background_dipole_exc_pbc_and_pair_precedence() -> None:
    box = [3.0, 3.0, 3.0]
    rc = 1.0
    alpha = 2.5
    positions = [[0.05, 1.0, 1.0], [2.90, 1.0, 1.0], [1.50, 2.0, 1.2]]
    charges = [0.6, -0.4, 0.3]

    # Background toggle.
    bg_on = ewald_eval(positions, charges, box, alpha, rc, [3, 3, 3], include_background=True)
    bg_off = ewald_eval(positions, charges, box, alpha, rc, [3, 3, 3], include_background=False)
    vol = 27.0
    expected_bg = -DEFAULT_COULOMB_CONST * (math.pi / (2.0 * vol * alpha * alpha)) * (sum(charges) ** 2)
    assert bg_off["terms"]["bg"] == 0.0
    assert bg_on["terms"]["bg"] == pytest.approx(expected_bg, abs=1e-14)
    assert bg_on["energy"] - bg_off["energy"] == pytest.approx(expected_bg, abs=1e-13)

    # exc_pbc=False vs True on a pair straddling x-boundary (raw dist = 2.85 nm, min-image = 0.15 nm).
    no_pbc = ewald_eval(positions, charges, box, alpha, rc, [3, 3, 3], pairs14=[(0, 1)], exc_pbc=False)
    with_pbc = ewald_eval(positions, charges, box, alpha, rc, [3, 3, 3], pairs14=[(0, 1)], exc_pbc=True)
    assert no_pbc["terms"]["excl"] != pytest.approx(with_pbc["terms"]["excl"], abs=1e-3)

    # Exclusions override pairs14 and reversed/duplicate entries are idempotent.
    fwd = ewald_eval(positions, charges, box, alpha, rc, [3, 3, 3], exclusions=[(0, 1)], pairs14=[(1, 2)])
    rev_dup = ewald_eval(
        positions,
        charges,
        box,
        alpha,
        rc,
        [3, 3, 3],
        exclusions=[(1, 0), (0, 1)],
        pairs14=[(2, 1), (1, 2), (0, 1)],
    )
    assert rev_dup == fwd

    # Optional dipole term.
    dip1 = ewald_eval(positions, charges, box, alpha, rc, [3, 3, 3], include_dipole=True, epsilon_surf=1.0)
    dip4 = ewald_eval(positions, charges, box, alpha, rc, [3, 3, 3], include_dipole=True, epsilon_surf=4.0)
    m_vec = np.sum(np.array(charges)[:, None] * np.array(positions), axis=0)
    m2 = float(np.dot(m_vec, m_vec))
    assert dip1["terms"]["dipole"] == pytest.approx(
        DEFAULT_COULOMB_CONST * (2.0 * math.pi / (3.0 * vol)) * m2, abs=1e-13
    )
    assert dip4["terms"]["dipole"] == pytest.approx(
        DEFAULT_COULOMB_CONST * (2.0 * math.pi / (9.0 * vol)) * m2, abs=1e-13
    )


def test_ewald_eval_boundary_and_degenerate_systems() -> None:
    # Empty N=0.
    empty = ewald_eval([], [], [3.0, 3.0, 3.0], alpha=2.0, rc=1.0, kmax=[2, 2, 2])
    assert empty["energy"] == 0.0
    assert empty["forces"] == []
    assert set(empty["terms"]) == {"real", "recip", "self", "bg", "excl", "dipole"}
    assert all(v == 0.0 for v in empty["terms"].values())

    # Single atom N=1: tin-foil forces are 0, self + bg + recip non-zero for charged atom.
    single = ewald_eval([[0.5, 0.7, 0.9]], [0.6], [3.0, 3.0, 3.0], alpha=2.0, rc=1.0, kmax=[2, 2, 2])
    assert np.allclose(single["forces"], [[0.0, 0.0, 0.0]], atol=1e-14)
    assert single["terms"]["real"] == 0.0
    assert single["terms"]["excl"] == 0.0
    assert single["terms"]["self"] < 0.0
    assert single["terms"]["bg"] < 0.0

    # kmax=[0,0,0] and n_sq_max=0 yield zero reciprocal energy.
    k0_box = ewald_eval([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [0.5, -0.5], [3.0, 3.0, 3.0], 2.0, 1.0, [0, 0, 0])
    k0_sph = ewald_eval(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [0.5, -0.5], [3.0, 3.0, 3.0], 2.0, 1.0, k_mode="sphere", n_sq_max=0
    )
    assert k0_box["terms"]["recip"] == 0.0
    assert k0_sph["terms"]["recip"] == 0.0

    # Zero charges -> zero energy & forces.
    zero_q = ewald_eval([[0.0, 0.0, 0.0], [0.5, 0.2, 0.1]], [0.0, 0.0], [3.0, 3.0, 3.0], 2.0, 1.0, [2, 2, 2])
    assert zero_q["energy"] == 0.0
    assert zero_q["forces"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]

    # Exact rc == min(L)/2 boundary accepted; slightly above rejected.
    at_half = ewald_eval([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [0.5, -0.5], [2.0, 3.0, 4.0], 2.0, 1.0, [2, 2, 2])
    assert math.isfinite(at_half["energy"])
    with pytest.raises(OracleError, match="rc"):
        ewald_eval([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], [0.5, -0.5], [2.0, 3.0, 4.0], 2.0, 1.0 + 1e-9, [2, 2, 2])


def test_ewald_eval_tiny_r_smooth_exclusion_and_taylor_seam() -> None:
    box = [3.0, 3.5, 4.0]
    rc = 1.2
    alpha = 2.0
    charges = [0.8, -0.6]
    # Pure smooth exclusion coefficient: -(4 / (3*sqrt(pi))) * ke * q0 * q1 * alpha^3 * r.
    slope = -DEFAULT_COULOMB_CONST * charges[0] * charges[1] * (4.0 / (3.0 * math.sqrt(math.pi))) * (alpha ** 3)
    expected_e_excl = -DEFAULT_COULOMB_CONST * charges[0] * charges[1] * (2.0 * alpha / math.sqrt(math.pi))

    for r in (1e-108, 1e-110, 1e-130, 1e-161, 1e-162):
        pos = [[0.0, 0.0, 0.0], [r, 0.0, 0.0]]
        res_k0 = ewald_eval(pos, charges, box, alpha, rc, [0, 0, 0], exclusions=[(0, 1)])
        assert math.isfinite(res_k0["energy"])
        assert res_k0["terms"]["excl"] == pytest.approx(expected_e_excl, rel=1e-13, abs=1e-13)
        assert res_k0["forces"][1][0] == pytest.approx(slope * r, rel=1e-12, abs=0.0)
        assert res_k0["forces"][0][0] == pytest.approx(-res_k0["forces"][1][0], rel=1e-15, abs=0.0)

        res_k2 = ewald_eval(pos, charges, box, alpha, rc, [2, 2, 2], exclusions=[(0, 1)])
        assert math.isfinite(res_k2["energy"])
        assert math.isfinite(res_k2["forces"][1][0])
        if r == 1e-110:
            assert res_k2["forces"][1][0] == pytest.approx(1.006505e-108, rel=1e-5)

        res_p14_zero = ewald_eval(
            pos, charges, box, alpha, rc, [0, 0, 0], pairs14=[(0, 1)], coulomb14_scale=0.0
        )
        assert res_p14_zero["terms"]["excl"] == pytest.approx(expected_e_excl, rel=1e-13, abs=1e-13)
        assert res_p14_zero["forces"][1][0] == pytest.approx(slope * r, rel=1e-12, abs=0.0)

    # Singular 1/r^2 terms (real-space and non-zero 1-4) remain finite down to r = 1e-150.
    for r in (1e-110, 1e-150):
        pos = [[0.0, 0.0, 0.0], [r, 0.0, 0.0]]
        res_nb = ewald_eval(pos, charges, box, alpha, rc, [2, 2, 2])
        res_p14 = ewald_eval(pos, charges, box, alpha, rc, [2, 2, 2], pairs14=[(0, 1)])
        assert math.isfinite(res_nb["energy"]) and math.isfinite(res_nb["forces"][1][0])
        assert math.isfinite(res_p14["energy"]) and math.isfinite(res_p14["forces"][1][0])

    # Taylor seam continuity at ar = 5e-2 (< 1e-12 relative jump on slope f1x / r and excl energy).
    r_m = (5e-2 - 1e-12) / alpha
    r_p = (5e-2 + 1e-12) / alpha
    res_m = ewald_eval([[0.0, 0.0, 0.0], [r_m, 0.0, 0.0]], charges, box, alpha, rc, [0, 0, 0], exclusions=[(0, 1)], include_background=False)
    res_p = ewald_eval([[0.0, 0.0, 0.0], [r_p, 0.0, 0.0]], charges, box, alpha, rc, [0, 0, 0], exclusions=[(0, 1)], include_background=False)
    slope_m = res_m["forces"][1][0] / r_m
    slope_p = res_p["forces"][1][0] / r_p
    assert abs(slope_m - slope_p) / abs(slope_m) < 1e-12
    assert abs(res_m["terms"]["excl"] - res_p["terms"]["excl"]) / abs(res_m["terms"]["excl"]) < 1e-12


def test_ewald_eval_real_space_cutoff_transition() -> None:
    box = [4.0, 4.0, 4.0]
    rc = 1.0
    alpha = 2.0
    charges = [0.6, -0.4]

    inside = ewald_eval([[0.0, 0.0, 0.0], [rc - 1e-12, 0.0, 0.0]], charges, box, alpha, rc, [0, 0, 0])
    outside = ewald_eval([[0.0, 0.0, 0.0], [rc + 1e-12, 0.0, 0.0]], charges, box, alpha, rc, [0, 0, 0])

    expected_real = DEFAULT_COULOMB_CONST * charges[0] * charges[1] * math.erfc(alpha * (rc - 1e-12)) / (rc - 1e-12)
    assert inside["terms"]["real"] == pytest.approx(expected_real, rel=1e-14)
    assert outside["terms"]["real"] == 0.0
    assert abs(inside["forces"][1][0]) > 0.0
    assert outside["forces"] == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


# ---------------------------------------------------------------------------
# Group 6: Strict Input & Schema Rejection
# ---------------------------------------------------------------------------


def test_ewald_eval_strict_validation() -> None:
    pos = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    q = [0.5, -0.5]
    box = [3.0, 3.0, 3.0]

    with pytest.raises(OracleError, match="box"):
        ewald_eval(pos, q, None, 2.0, 1.0, [2, 2, 2])
    with pytest.raises(OracleError, match="box"):
        ewald_eval(pos, q, [3.0, 0.0, 3.0], 2.0, 1.0, [2, 2, 2])
    with pytest.raises(OracleError, match="box"):
        ewald_eval(pos, q, [3.0, 3.0], 2.0, 1.0, [2, 2, 2])
    with pytest.raises(OracleError, match="charges"):
        ewald_eval(pos, [0.5], box, 2.0, 1.0, [2, 2, 2])
    with pytest.raises(OracleError, match="alpha"):
        ewald_eval(pos, q, box, 0.0, 1.0, [2, 2, 2])
    with pytest.raises(OracleError, match="alpha"):
        ewald_eval(pos, q, box, -1.0, 1.0, [2, 2, 2])
    with pytest.raises(OracleError, match="rc"):
        ewald_eval(pos, q, box, 2.0, 0.0, [2, 2, 2])
    with pytest.raises(OracleError, match="rc"):
        ewald_eval(pos, q, box, 2.0, 1.6, [2, 2, 2])
    with pytest.raises(OracleError, match="k_mode"):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], k_mode="hex")
    with pytest.raises(OracleError, match="kmax"):
        ewald_eval(pos, q, box, 2.0, 1.0, None, k_mode="box")
    with pytest.raises(OracleError, match="sphere"):
        ewald_eval(pos, q, box, 2.0, 1.0, None, k_mode="sphere", n_sq_max=None)
    with pytest.raises(OracleError, match="Natural number expected"):
        ewald_eval(pos, q, box, 2.0, 1.0, [-1, 2, 2])
    with pytest.raises(OracleError, match="Natural number expected"):
        ewald_eval(pos, q, box, 2.0, 1.0, None, k_mode="sphere", n_sq_max=-1)
    with pytest.raises(OracleError, match="coulomb_const"):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], coulomb_const=0.0)
    with pytest.raises(OracleError, match="epsilon_surf"):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], epsilon_surf=0.0)
    with pytest.raises(OracleError, match="out of bounds"):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], exclusions=[(0, 2)])
    with pytest.raises(OracleError, match="out of bounds"):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], pairs14=[(2, 0)])

    # Python-level type / NaN / Inf rejections.
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, True, 1.0, [2, 2, 2])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [True, 2, 2])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [2.0, 2, 2])  # type: ignore[list-item]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, None, k_mode="sphere", n_sq_max=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], exc_pbc=1)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], include_background="yes")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], include_dipole=0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], k_mode=123)  # type: ignore[arg-type]
    # Reject str/bytes/Mapping containers for positions, charges, box, exclusions, and pairs14.
    for bad_charges in ("12", b"12", {"0": 0.5, "1": -0.5}):
        with pytest.raises(TypeError):
            ewald_eval(pos, bad_charges, box, 2.0, 1.0, [2, 2, 2])  # type: ignore[arg-type]
    for bad_box in ("333", b"333", {"x": 3.0, "y": 3.0, "z": 3.0}):
        with pytest.raises(TypeError):
            ewald_eval(pos, q, bad_box, 2.0, 1.0, [2, 2, 2])  # type: ignore[arg-type]
    for bad_pos in ("ab", b"ab", {"0": [0.0, 0.0, 0.0]}, ["000", "100"]):
        with pytest.raises(TypeError):
            ewald_eval(bad_pos, q, box, 2.0, 1.0, [2, 2, 2])  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], exclusions={(0, 1): True})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], pairs14={(0, 1): True})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="length 3"):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2])
    with pytest.raises(ValueError, match="length 2"):
        ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], exclusions=[(0,)])
    with pytest.raises(ValueError, match="Out of range float"):
        ewald_eval([[float("nan"), 0.0, 0.0], [0.5, 0.0, 0.0]], q, box, 2.0, 1.0, [2, 2, 2])
    with pytest.raises(ValueError, match="Out of range float"):
        ewald_eval(pos, q, box, float("inf"), 1.0, [2, 2, 2])

    # Direct JSON-level rejections for Lean strictness (bool/float in kmax/n_sq_max/flags).
    base_json = {
        "cmd": "ewald_eval",
        "positions": pos,
        "box": box,
        "charges": q,
        "alpha": 2.0,
        "rc": 1.0,
        "kmax": [2, 2, 2],
    }
    for bad_patch in (
        {"kmax": [2.0, 2, 2]},
        {"kmax": [True, 2, 2]},
        {"kmax": [2, 2]},
        {"k_mode": "sphere", "n_sq_max": 4.5},
        {"k_mode": "sphere", "n_sq_max": True},
        {"exc_pbc": 1},
        {"include_background": "true"},
        {"include_dipole": 0},
        {"exclusions": [[0]]},
        {"pairs14": [[0, 1, 2]]},
    ):
        payload = dict(base_json, **bad_patch)
        with pytest.raises(OracleError):
            run_oracle_json(payload)


def test_ewald_eval_rejects_set_and_frozenset_containers() -> None:
    pos = [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]]
    q = [0.5, -0.5]
    box = [3.0, 3.5, 4.0]

    for bad_pos in (
        {(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)},
        frozenset({(0.0, 0.0, 0.0), (0.5, 0.0, 0.0)}),
        [{0.0, 0.1, 0.2}, {0.5, 0.1, 0.2}],
        [frozenset({0.0, 0.1, 0.2}), frozenset({0.5, 0.1, 0.2})],
    ):
        with pytest.raises(TypeError):
            ewald_eval(bad_pos, q, box, 2.0, 1.0, [2, 2, 2])  # type: ignore[arg-type]

    for bad_charges in ({0.5, -0.5}, frozenset({0.5, -0.5})):
        with pytest.raises(TypeError):
            ewald_eval(pos, bad_charges, box, 2.0, 1.0, [2, 2, 2])  # type: ignore[arg-type]

    for bad_box in ({3.0, 3.5, 4.0}, frozenset({3.0, 3.5, 4.0})):
        with pytest.raises(TypeError):
            ewald_eval(pos, q, bad_box, 2.0, 1.0, [2, 2, 2])  # type: ignore[arg-type]

    for bad_exclusions in ({(0, 1)}, frozenset({(0, 1)}), [{0, 1}], [frozenset({0, 1})]):
        with pytest.raises(TypeError):
            ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], exclusions=bad_exclusions)  # type: ignore[arg-type]

    for bad_pairs14 in ({(0, 1)}, frozenset({(0, 1)}), [{0, 1}], [frozenset({0, 1})]):
        with pytest.raises(TypeError):
            ewald_eval(pos, q, box, 2.0, 1.0, [2, 2, 2], pairs14=bad_pairs14)  # type: ignore[arg-type]

    for bad_kmax in ({2, 3, 4}, frozenset({2, 3, 4})):
        with pytest.raises(TypeError):
            ewald_eval(pos, q, box, 2.0, 1.0, bad_kmax)  # type: ignore[arg-type]


def test_choose_ewald_params_oracle_certified_fields_and_roundtrip() -> None:
    from fractions import Fraction

    from atoms import choose_ewald_params

    res = choose_ewald_params([3.0, 3.5, 4.0], 1.1, tol=1e-4, charges=[0.5, -0.5])
    assert res["certified"] is True
    for key in ("alpha", "real_bound", "recip_bound", "total_bound"):
        assert f"{key}_rat" in res
        assert Fraction(res[key]) >= Fraction(res[f"{key}_rat"])
    assert Fraction(res["total_bound"]) >= Fraction(res["real_bound"]) + Fraction(res["recip_bound"])
    assert Fraction(res["total_bound"]) <= Fraction(1e-4)
