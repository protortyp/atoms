"""Parity and empirical truncation-error certification tests for `choose_ewald_params`."""

from __future__ import annotations

import math
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import openmm
import pytest
import warp as wp
from openmm import app, unit

from atoms import (
    CertifiedEwaldParams,
    EwaldParams,
    choose_ewald_params,
    choose_ewald_params_warp,
    ewald_choose_parameters,
    ewald_energy_forces,
)
from atoms.forcefield import COULOMB_CONST
from atoms.oracle import OracleError

_SPCE_Q_H = 0.42380
_SPCE_Q_O = -2.0 * _SPCE_Q_H
_NIST_DIR = Path(__file__).resolve().parent / "data" / "nist_spce"


def _load_nist_spce(
    config_id: int,
) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
    lines = (_NIST_DIR / f"spce_sample_config_periodic{config_id}.txt").read_text(encoding="utf-8").splitlines()
    box_nm = tuple(float(x) * 0.1 for x in lines[0].split())
    n_mol = int(lines[1].strip())
    n_atoms = 3 * n_mol
    coords_nm = np.empty((n_atoms, 3), dtype=np.float64)
    charges = np.empty(n_atoms, dtype=np.float64)
    for idx, line in enumerate(lines[2:], start=1):
        parts = line.split()
        coords_nm[idx - 1] = (float(parts[1]) * 0.1, float(parts[2]) * 0.1, float(parts[3]) * 0.1)
        charges[idx - 1] = _SPCE_Q_O if parts[4] == "O" else _SPCE_Q_H
    exclusions = tuple(
        pair
        for m in range(n_mol)
        for pair in ((3 * m, 3 * m + 1), (3 * m, 3 * m + 2), (3 * m + 1, 3 * m + 2))
    )
    return (box_nm[0], box_nm[1], box_nm[2]), coords_nm, charges, exclusions

wp.config.quiet = True

_WARP_MOD = "atoms_test_ewald_cert_f64"
wp.set_module_options({"fuse_fp": False}, module=_WARP_MOD)


@wp.func(module=_WARP_MOD)
def _min_image_f64(dx: wp.float64, length: wp.float64, inv_length: wp.float64) -> wp.float64:
    return dx - wp.rint(dx * inv_length) * length


@wp.kernel(module=_WARP_MOD)
def _full_lattice_real_kernel(
    pos: wp.array(dtype=wp.vec3d),
    charges: wp.array(dtype=wp.float64),
    box: wp.vec3d,
    inv_box: wp.vec3d,
    alpha: wp.float64,
    ke: wp.float64,
    m_max: wp.int32,
    out_energy: wp.array(dtype=wp.float64),
) -> None:
    i = wp.tid()
    n = pos.shape[0]
    ri = pos[i]
    qi = charges[i]
    acc = wp.float64(0.0)
    for j in range(n):
        qj = charges[j]
        qq = qi * qj
        d0x = _min_image_f64(ri[0] - pos[j][0], box[0], inv_box[0])
        d0y = _min_image_f64(ri[1] - pos[j][1], box[1], inv_box[1])
        d0z = _min_image_f64(ri[2] - pos[j][2], box[2], inv_box[2])
        for mx in range(-m_max, m_max + 1):
            sx = d0x + wp.float64(mx) * box[0]
            for my in range(-m_max, m_max + 1):
                sy = d0y + wp.float64(my) * box[1]
                for mz in range(-m_max, m_max + 1):
                    if mx == 0 and my == 0 and mz == 0 and i == j:
                        continue
                    sz = d0z + wp.float64(mz) * box[2]
                    r = wp.sqrt(sx * sx + sy * sy + sz * sz)
                    acc += qq * wp.erfc(alpha * r) / r
    wp.atomic_add(out_energy, 0, wp.float64(0.5) * ke * acc)


def _full_periodic_real_energy(
    pos: np.ndarray,
    charges: np.ndarray,
    box: tuple[float, float, float] | list[float],
    alpha: float,
    ke: float,
    *,
    exclusions: tuple[tuple[int, int], ...] | list[tuple[int, int]] = (),
    m_max: int = 1,
    device: str = "cuda:0",
) -> float:
    wp.init()
    n = len(charges)
    lx, ly, lz = float(box[0]), float(box[1]), float(box[2])
    pos_wp = wp.array(np.asarray(pos, dtype=np.float64), dtype=wp.vec3d, device=device)
    q_wp = wp.array(np.asarray(charges, dtype=np.float64), dtype=wp.float64, device=device)
    out = wp.zeros(1, dtype=wp.float64, device=device)
    wp.launch(
        _full_lattice_real_kernel,
        dim=n,
        inputs=[
            pos_wp,
            q_wp,
            wp.vec3d(lx, ly, lz),
            wp.vec3d(1.0 / lx, 1.0 / ly, 1.0 / lz),
            wp.float64(alpha),
            wp.float64(ke),
            wp.int32(m_max),
            out,
        ],
        device=device,
    )
    total = float(out.numpy()[0])

    # Subtract m=0 excluded pairs (counted symmetrically in the i,j loop).
    exc_uniq = {tuple(sorted((int(a), int(b)))) for a, b in exclusions if a != b}
    if exc_uniq:
        box_arr = np.array([lx, ly, lz], dtype=np.float64)
        inv_box = 1.0 / box_arr
        idx_a = np.array([a for a, _ in exc_uniq], dtype=np.int64)
        idx_b = np.array([b for _, b in exc_uniq], dtype=np.int64)
        d = pos[idx_a] - pos[idx_b]
        d = d - np.rint(d * inv_box) * box_arr
        r = np.linalg.norm(d, axis=-1)
        excl_sub = float(
            ke
            * np.sum(
                charges[idx_a]
                * charges[idx_b]
                * np.array([math.erfc(alpha * float(rv)) / float(rv) for rv in r], dtype=np.float64)
            )
        )
        total -= excl_sub
    return total


def _load_openmm_spce_pdb() -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
    spce_pdb = Path(app.__file__).resolve().parent / "data" / "spce.pdb"
    pdb = app.PDBFile(str(spce_pdb))
    ff = app.ForceField("amber14/spce.xml")
    omm_sys = ff.createSystem(pdb.topology, nonbondedMethod=app.Ewald, nonbondedCutoff=1.0 * unit.nanometer)
    nb = next(f for f in omm_sys.getForces() if isinstance(f, openmm.NonbondedForce))
    n_atoms = nb.getNumParticles()
    charges = np.array(
        [nb.getParticleParameters(i)[0].value_in_unit(unit.elementary_charge) for i in range(n_atoms)],
        dtype=np.float64,
    )
    exclusions = tuple(
        sorted((int(p1), int(p2)) for idx in range(nb.getNumExceptions()) for p1, p2, _, _, _ in [nb.getExceptionParameters(idx)])
    )
    pos_nm = np.asarray(pdb.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    return (3.0, 3.0, 3.0), pos_nm, charges, exclusions


def _cluster_system(*, neutral: bool = True) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
    pos = np.array(
        [
            [0.25, 0.30, 0.35],
            [0.42, 0.35, 0.38],
            [0.65, 0.55, 0.42],
            [1.90, 2.15, 0.25],
            [2.12, 2.28, 0.31],
            [1.15, 1.45, 2.05],
        ],
        dtype=np.float64,
    )
    if neutral:
        charges = np.array([0.62, -0.84, 0.22, 0.45, -0.75, 0.30], dtype=np.float64)
    else:
        charges = np.array([0.75, -0.60, 0.40, 0.35, -0.55, 0.15], dtype=np.float64)
    return (2.6, 2.9, 3.2), pos, charges, ((0, 1), (3, 4))


# ---------------------------------------------------------------------------
# 1. Lean oracle <-> Python/Warp parity sweep
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("box", "rc", "tol", "kwargs"),
    [
        ([2.0, 2.0, 2.0], 0.9, 5e-4, {}),
        ([2.0, 2.0, 2.0], 1.0, 1e-2, {"charges": [0.5, -0.5]}),
        ([3.0, 3.0, 3.0], 1.2, 1e-6, {"charges": [-0.8476, 0.4238, 0.4238] * 4}),
        ([2.5, 3.1, 4.2], 0.9, 5e-4, {"charges": [0.75, -0.60, 0.40, 0.35, -0.55, 0.15]}),
        ([3.2, 2.4, 5.0], 1.2, 1e-4, {"q_abs_sum": 4.2, "q_sq_sum": 1.9}),
        ([4.5, 4.5, 4.5], 1.5, 5e-4, {"charges": [1.2, -0.4], "coulomb_const": 138.935456}),
        ([2.2, 3.8, 2.7], 1.1, 1e-3, {"q_abs_sum": 12.0, "q_sq_sum": 2.4, "coulomb_const": 1.0}),
    ],
)
def test_choose_ewald_params_oracle_warp_parity(
    box: list[float],
    rc: float,
    tol: float,
    kwargs: dict[str, Any],
) -> None:
    ora = choose_ewald_params(box, rc, tol=tol, **kwargs)
    wrp = choose_ewald_params_warp(box, rc, tol=tol, **kwargs)

    assert isinstance(wrp, CertifiedEwaldParams)
    assert ora["kmax"] == wrp.kmax
    for key in ("alpha", "real_bound", "recip_bound", "total_bound", "tol", "rc", "q_abs_sum", "q_sq_sum", "coulomb_const"):
        assert ora[key] == pytest.approx(getattr(wrp, key), rel=1e-13, abs=0.0)

    assert wrp.total_bound <= tol
    assert wrp.real_bound >= 0.0
    assert wrp.recip_bound >= 0.0
    assert wrp.real_bound + wrp.recip_bound == pytest.approx(wrp.total_bound, rel=1e-14, abs=1e-15)

    alpha_fn, kmax_fn = ewald_choose_parameters(box, rc, tol=tol, certified=True, **kwargs)
    assert alpha_fn == pytest.approx(wrp.alpha, rel=1e-15, abs=0.0)
    assert kmax_fn == wrp.kmax

    if "q_abs_sum" not in kwargs and "q_sq_sum" not in kwargs:
        ep_kwargs: dict[str, Any] = {}
        if "coulomb_const" in kwargs:
            ep_kwargs["coulomb_const"] = kwargs["coulomb_const"]
        ep = EwaldParams.from_tolerance(box, rc, tol=tol, certified=True, charges=kwargs.get("charges"), **ep_kwargs)
        assert ep.alpha == pytest.approx(wrp.alpha, rel=1e-15, abs=0.0)
        assert ep.kmax == wrp.kmax

    # Default certified=False preserves OpenMM heuristic parity.
    if not kwargs:
        alpha_heu, kmax_heu = ewald_choose_parameters(box, rc, tol=tol)
        assert alpha_heu == pytest.approx(math.sqrt(-math.log(2.0 * tol)) / rc, rel=1e-15, abs=0.0)
        assert isinstance(kmax_heu, tuple)


@pytest.mark.parametrize(
    ("box", "rc", "tol", "kwargs"),
    [
        # vol = lx * ly * lz overflows binary64 to +inf (must reject instead of collapsing 2*pi/vol to 0).
        ([1e103, 1e103, 1e103], 5e102, 1e-10, {"q_abs_sum": 1e55, "q_sq_sum": 5e109}),
        # q1 == 0.0 branch where alpha = 1.0 / rc overflows binary64 to +inf.
        ([1e-310, 1e-310, 1e-310], 5e-311, 5e-4, {"charges": [0.0, 0.0]}),
        ([1e-310, 1e-310, 1e-310], 5e-311, 5e-4, {"q_abs_sum": 0.0}),
        # cx = (pi / (lx * alpha))^2 underflows to 0.0 (avoid ZeroDivisionError / inf sx).
        ([1e200, 1.0, 1.0], 0.5, 5e-4, {}),
        # vol = lx * ly * lz underflows to 0.0 (avoid ZeroDivisionError in 2*pi/vol).
        ([1e-110, 1e-110, 1e-110], 5e-111, 5e-4, {}),
        ([1e-200, 1e-200, 1e-200], 5e-201, 1e-200, {}),
        # kMinSq = (2*pi*(k+1)/lx)^2 underflows to 0.0 while vol and cx remain positive.
        ([1e165, 4e15, 4e15], 2e15, 5e-4, {}),
        # Subnormal tol / slab_target underflows normal binary64 precision.
        ([10.0, 10.0, 10.0], 5.0, 5e-324, {"q_abs_sum": 1e-154, "q_sq_sum": 0.0}),
    ],
)
def test_choose_ewald_params_extreme_float_guards(
    box: list[float],
    rc: float,
    tol: float,
    kwargs: dict[str, Any],
) -> None:
    with pytest.raises(OracleError):
        choose_ewald_params(box, rc, tol=tol, **kwargs)
    with pytest.raises(ValueError):
        choose_ewald_params_warp(box, rc, tol=tol, **kwargs)


def _decimal_exact_ewald_bounds(
    box: list[float],
    rc: float,
    alpha: float,
    kmax: tuple[int, int, int],
    q_abs_sum: float,
    q_sq_sum: float,
    ke: float,
) -> tuple[Decimal, Decimal]:
    with localcontext() as ctx:
        ctx.prec = 150
        pi = Decimal(
            "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
        )
        lx, ly, lz = (Decimal(str(v)) for v in box)
        rc_d = Decimal(str(rc))
        a_d = Decimal(str(alpha))
        q1_d = Decimal(str(q_abs_sum))
        q2_d = Decimal(str(q_sq_sum))
        ke_d = Decimal(str(ke))
        sqrt_pi = pi.sqrt()

        ar = a_d * rc_d
        q_pair = Decimal("0.5") * (q1_d * q1_d - q2_d)
        m0 = ke_d * q_pair * ((-ar * ar).exp() / (sqrt_pi * a_d * rc_d * rc_d))

        def _lt(b: Decimal) -> Decimal:
            return Decimal(2) * (-b).exp() * (Decimal(1) + Decimal(1) / (Decimal(2) * b))

        bx = (a_d * lx * Decimal("0.5")) ** 2
        by = (a_d * ly * Decimal("0.5")) ** 2
        bz = (a_d * lz * Decimal("0.5")) ** 2
        lat = (Decimal(1) + _lt(bx)) * (Decimal(1) + _lt(by)) * (Decimal(1) + _lt(bz)) - Decimal(1)
        exact_real = m0 + ke_d * (Decimal("0.5") * q1_d * q1_d) * (lat / (sqrt_pi * a_d * rc_d * rc_d))

        vol = lx * ly * lz
        cx = (pi / (lx * a_d)) ** 2
        cy = (pi / (ly * a_d)) ** 2
        cz = (pi / (lz * a_d)) ** 2

        def _gs(c: Decimal) -> Decimal:
            return Decimal(1) + (pi / c).sqrt()

        def _gt(c: Decimal, k: int) -> Decimal:
            kp1 = Decimal(k + 1)
            return Decimal(2) * (-c * kp1 * kp1).exp() * (Decimal(1) + Decimal(1) / (Decimal(2) * c * kp1))

        def _slab(la: Decimal, ca: Decimal, op: Decimal, k: int) -> Decimal:
            kmin = Decimal(2) * pi * Decimal(k + 1) / la
            return ke_d * (Decimal(2) * pi / vol) * q1_d * q1_d * _gt(ca, k) * op / (kmin * kmin)

        sx, sy, sz = _gs(cx), _gs(cy), _gs(cz)
        exact_recip = (
            _slab(lx, cx, sy * sz, kmax[0])
            + _slab(ly, cy, sx * sz, kmax[1])
            + _slab(lz, cz, sx * sy, kmax[2])
        )
        return exact_real, exact_recip


@pytest.mark.parametrize(
    ("box", "rc", "tol", "kwargs"),
    [
        # Large recip_prefactor + large k_min^2 must not underflow intermediate quotient to 0.0.
        ([1e-50, 1e-50, 1e-50], 5e-51, 1e-16, {"q_abs_sum": 1.4e77, "q_sq_sum": 0.0}),
        ([1e-50, 1e-50, 1e-50], 5e-51, 1e-100, {"q_abs_sum": 1e70, "q_sq_sum": 0.0}),
        ([1e-40, 1e-40, 1e-40], 5e-41, 1e-100, {"q_abs_sum": 1e80, "q_sq_sum": 0.0}),
        ([1e-100, 1e-100, 1e-100], 0.5e-100, 1e-20, {"charges": [1.0, -1.0]}),
        ([1e-100, 1e-100, 1e-100], 0.5e-100, 1e-50, {"q_abs_sum": 1.0, "q_sq_sum": 0.0, "coulomb_const": 1.0}),
        ([1e-100, 1e-100, 1e-100], 0.5e-100, 1e-200, {"q_abs_sum": 1.0, "q_sq_sum": 0.0, "coulomb_const": 1.0}),
        ([1e-50, 1e-50, 1e-50], 0.5e-50, 1e-200, {"q_abs_sum": 1.0, "q_sq_sum": 0.0, "coulomb_const": 1.0}),
    ],
)
def test_choose_ewald_params_extreme_recip_scaling_soundness(
    box: list[float],
    rc: float,
    tol: float,
    kwargs: dict[str, Any],
) -> None:
    ora = choose_ewald_params(box, rc, tol=tol, **kwargs)
    wrp = choose_ewald_params_warp(box, rc, tol=tol, **kwargs)

    assert ora["kmax"] == wrp.kmax
    for key in ("alpha", "real_bound", "recip_bound", "total_bound"):
        assert ora[key] == pytest.approx(getattr(wrp, key), rel=1e-13, abs=0.0)

    assert wrp.recip_bound > 0.0
    assert wrp.total_bound > 0.0
    assert wrp.total_bound <= tol

    exact_real, exact_recip = _decimal_exact_ewald_bounds(
        box, rc, wrp.alpha, wrp.kmax, wrp.q_abs_sum, wrp.q_sq_sum, wrp.coulomb_const
    )
    assert exact_real + exact_recip <= Decimal(str(tol))


# ---------------------------------------------------------------------------
# 2. Empirical truncation errors <= certified bounds (CPU f64 & CUDA f64)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("tol", [1.0, 1e-2, 5e-4])
def test_empirical_truncation_cluster(device: str, tol: float) -> None:
    box, pos, charges, exc = _cluster_system(neutral=True)
    rc = 1.0
    cert = choose_ewald_params_warp(box, rc, tol=tol, charges=charges)
    assert cert.total_bound <= tol

    k_ref = (cert.kmax[0] + 10, cert.kmax[1] + 10, cert.kmax[2] + 10)
    res_trunc = ewald_energy_forces(
        pos, charges, box, cert.alpha, rc, cert.kmax, exclusions=exc, exc_pbc=True, dtype=np.float64, device=device
    )
    res_kref = ewald_energy_forces(
        pos, charges, box, cert.alpha, rc, k_ref, exclusions=exc, exc_pbc=True, dtype=np.float64, device=device
    )
    e_real_m1 = _full_periodic_real_energy(pos, charges, box, cert.alpha, COULOMB_CONST, exclusions=exc, m_max=1, device=device)
    e_real_m2 = _full_periodic_real_energy(pos, charges, box, cert.alpha, COULOMB_CONST, exclusions=exc, m_max=2, device=device)
    assert abs(e_real_m1 - e_real_m2) < 1e-13

    real_err = abs(res_trunc.terms["real"] - e_real_m2)
    recip_err = abs(res_trunc.terms["recip"] - res_kref.terms["recip"])
    total_ref = (
        e_real_m2 + res_kref.terms["recip"] + res_kref.terms["self"] + res_kref.terms["bg"] + res_kref.terms["excl"]
    )
    total_err = abs(res_trunc.energy - total_ref)

    assert real_err <= cert.real_bound
    assert recip_err <= cert.recip_bound
    assert total_err <= cert.total_bound <= tol


@pytest.mark.parametrize(
    ("config_id", "rc", "tol", "device"),
    [
        (1, 0.9, 1.0, "cpu"),
        (1, 0.9, 1.0, "cuda:0"),
        (1, 0.9, 5e-4, "cpu"),
        (1, 0.9, 5e-4, "cuda:0"),
        (4, 1.0, 5e-4, "cuda:0"),
    ],
)
def test_empirical_truncation_nist_spce(config_id: int, rc: float, tol: float, device: str) -> None:
    box, pos, charges, exc = _load_nist_spce(config_id)
    cert = choose_ewald_params_warp(box, rc, tol=tol, charges=charges)
    assert cert.total_bound <= tol

    # Verify all excluded pairs lie strictly inside rc so exclusion correction is rc-invariant.
    inv_box = 1.0 / np.array(box, dtype=np.float64)
    box_arr = np.array(box, dtype=np.float64)
    idx_a = np.array([a for a, _ in exc], dtype=np.int64)
    idx_b = np.array([b for _, b in exc], dtype=np.int64)
    d_exc = pos[idx_a] - pos[idx_b]
    d_exc = d_exc - np.rint(d_exc * inv_box) * box_arr
    assert float(np.max(np.linalg.norm(d_exc, axis=-1))) < rc

    k_ref = (cert.kmax[0] + 10, cert.kmax[1] + 10, cert.kmax[2] + 10)
    res_trunc = ewald_energy_forces(
        pos, charges, box, cert.alpha, rc, cert.kmax, exclusions=exc, exc_pbc=True, dtype=np.float64, device=device
    )
    res_kref = ewald_energy_forces(
        pos, charges, box, cert.alpha, rc, k_ref, exclusions=exc, exc_pbc=True, dtype=np.float64, device=device
    )
    e_real_full = _full_periodic_real_energy(pos, charges, box, cert.alpha, COULOMB_CONST, exclusions=exc, m_max=1, device=device)

    real_err = abs(res_trunc.terms["real"] - e_real_full)
    recip_err = abs(res_trunc.terms["recip"] - res_kref.terms["recip"])
    total_ref = (
        e_real_full + res_kref.terms["recip"] + res_kref.terms["self"] + res_kref.terms["bg"] + res_kref.terms["excl"]
    )
    total_err = abs(res_trunc.energy - total_ref)

    assert real_err <= cert.real_bound
    assert recip_err <= cert.recip_bound
    assert total_err <= cert.total_bound <= tol


@pytest.mark.parametrize("rc", [0.9, 1.2])
def test_empirical_truncation_openmm_spce_pdb(rc: float) -> None:
    box, pos, charges, exc = _load_openmm_spce_pdb()
    tol = 5e-4
    cert = choose_ewald_params_warp(box, rc, tol=tol, charges=charges)
    assert cert.total_bound <= tol

    k_ref = (cert.kmax[0] + 10, cert.kmax[1] + 10, cert.kmax[2] + 10)
    res_trunc = ewald_energy_forces(
        pos, charges, box, cert.alpha, rc, cert.kmax, exclusions=exc, exc_pbc=True, dtype=np.float64, device="cuda:0"
    )
    res_kref = ewald_energy_forces(
        pos, charges, box, cert.alpha, rc, k_ref, exclusions=exc, exc_pbc=True, dtype=np.float64, device="cuda:0"
    )
    e_real_full = _full_periodic_real_energy(pos, charges, box, cert.alpha, COULOMB_CONST, exclusions=exc, m_max=1, device="cuda:0")

    real_err = abs(res_trunc.terms["real"] - e_real_full)
    recip_err = abs(res_trunc.terms["recip"] - res_kref.terms["recip"])
    total_ref = (
        e_real_full + res_kref.terms["recip"] + res_kref.terms["self"] + res_kref.terms["bg"] + res_kref.terms["excl"]
    )
    total_err = abs(res_trunc.energy - total_ref)

    assert real_err <= cert.real_bound
    assert recip_err <= cert.recip_bound
    assert total_err <= cert.total_bound <= tol


def _parse_rat_ewald(s: str) -> Fraction:
    if len(s) <= 4000:
        return Fraction(s)
    def _big_int(d: str) -> int:
        acc = 0
        chunk = 1000
        base = 10**chunk
        i = 0
        while i + chunk <= len(d):
            acc = acc * base + int(d[i : i + chunk])
            i += chunk
        rem = len(d) - i
        return acc * (10**rem) + int(d[i:]) if rem else acc
    num_s, den_s = s.split("/", 1)
    return Fraction(_big_int(num_s), _big_int(den_s))


def _decimal_exact_ewald_bounds_from_float(
    box: list[float],
    rc: float,
    alpha: float,
    kmax: tuple[int, int, int],
    q_abs_sum_d: Decimal,
    q_sq_sum_d: Decimal,
    ke: float,
) -> tuple[Decimal, Decimal]:
    with localcontext() as ctx:
        ctx.prec = 150
        pi = Decimal(
            "3.1415926535897932384626433832795028841971693993751058209749445923078164062862089986280348253421170679"
        )
        lx, ly, lz = (Decimal.from_float(v) for v in box)
        rc_d = Decimal.from_float(rc)
        a_d = Decimal.from_float(alpha)
        ke_d = Decimal.from_float(ke)
        sqrt_pi = pi.sqrt()

        ar = a_d * rc_d
        q_pair = Decimal("0.5") * (q_abs_sum_d * q_abs_sum_d - q_sq_sum_d)
        m0 = ke_d * q_pair * ((-ar * ar).exp() / (sqrt_pi * a_d * rc_d * rc_d))

        def _lt(b: Decimal) -> Decimal:
            return Decimal(2) * (-b).exp() * (Decimal(1) + Decimal(1) / (Decimal(2) * b))

        bx = (a_d * lx * Decimal("0.5")) ** 2
        by = (a_d * ly * Decimal("0.5")) ** 2
        bz = (a_d * lz * Decimal("0.5")) ** 2
        lat = (Decimal(1) + _lt(bx)) * (Decimal(1) + _lt(by)) * (Decimal(1) + _lt(bz)) - Decimal(1)
        exact_real = m0 + ke_d * (Decimal("0.5") * q_abs_sum_d * q_abs_sum_d) * (lat / (sqrt_pi * a_d * rc_d * rc_d))

        vol = lx * ly * lz
        cx = (pi / (lx * a_d)) ** 2
        cy = (pi / (ly * a_d)) ** 2
        cz = (pi / (lz * a_d)) ** 2

        def _gs(c: Decimal) -> Decimal:
            return Decimal(1) + (pi / c).sqrt()

        def _gt(c: Decimal, k: int) -> Decimal:
            kp1 = Decimal(k + 1)
            return Decimal(2) * (-c * kp1 * kp1).exp() * (Decimal(1) + Decimal(1) / (Decimal(2) * c * kp1))

        def _slab(la: Decimal, ca: Decimal, op: Decimal, k: int) -> Decimal:
            kmin = Decimal(2) * pi * Decimal(k + 1) / la
            return ke_d * (Decimal(2) * pi / vol) * q_abs_sum_d * q_abs_sum_d * _gt(ca, k) * op / (kmin * kmin)

        sx, sy, sz = _gs(cx), _gs(cy), _gs(cz)
        exact_recip = (
            _slab(lx, cx, sy * sz, kmax[0])
            + _slab(ly, cy, sx * sz, kmax[1])
            + _slab(lz, cz, sx * sy, kmax[2])
        )
        return exact_real, exact_recip


def test_choose_ewald_params_strict_outward_rounding_exact_inequalities_and_latency() -> None:
    cases: list[tuple[list[float], float, float, dict[str, Any]]] = [
        ([3.0, 3.0, 3.0], 1.2, 5e-4, {"charges": [-0.8476, 0.4238, 0.4238] * 4}),
        ([2.5, 3.1, 4.2], 0.9, 1e-8, {"q_abs_sum": 4.2, "q_sq_sum": 1.9}),
        ([1e-50, 1e-50, 1e-50], 5e-51, 1e-100, {"q_abs_sum": 1e70, "q_sq_sum": 0.0}),
        ([1e-100, 1e-100, 1e-100], 0.5e-100, 1e-200, {"q_abs_sum": 1.0, "q_sq_sum": 0.0, "coulomb_const": 1.0}),
    ]
    for box, rc, tol, kwargs in cases:
        ora = choose_ewald_params(box, rc, tol=tol, **kwargs)
        wrp = choose_ewald_params_warp(box, rc, tol=tol, **kwargs)

        assert ora["certified"] is True
        assert Fraction(ora["alpha"]) >= _parse_rat_ewald(ora["alpha_rat"])
        assert Fraction(ora["real_bound"]) >= _parse_rat_ewald(ora["real_bound_rat"])
        assert Fraction(ora["recip_bound"]) >= _parse_rat_ewald(ora["recip_bound_rat"])
        assert Fraction(ora["total_bound"]) >= _parse_rat_ewald(ora["total_bound_rat"])
        assert Fraction(ora["total_bound"]) >= Fraction(ora["real_bound"]) + Fraction(ora["recip_bound"])
        assert Fraction(ora["total_bound"]) <= Fraction(tol)

        with localcontext() as ctx:
            ctx.prec = 150
            if "charges" in kwargs:
                q1_exact_o = sum(abs(Decimal.from_float(q)) for q in kwargs["charges"])
                q2_exact_o = sum(Decimal.from_float(q) ** 2 for q in kwargs["charges"])
            else:
                q1_exact_o = Decimal.from_float(ora["q_abs_sum"])
                q2_exact_o = Decimal.from_float(ora["q_sq_sum"])

        # Exact 150-digit Decimal inequalities for both oracle and Warp selector.
        exact_real_o, exact_recip_o = _decimal_exact_ewald_bounds_from_float(
            box, rc, ora["alpha"], ora["kmax"], q1_exact_o, q2_exact_o, ora["coulomb_const"]
        )
        assert Decimal.from_float(ora["real_bound"]) >= exact_real_o
        assert Decimal.from_float(ora["recip_bound"]) >= exact_recip_o
        assert Decimal.from_float(ora["total_bound"]) >= (
            Decimal.from_float(ora["real_bound"]) + Decimal.from_float(ora["recip_bound"])
        )
        assert Decimal.from_float(ora["total_bound"]) <= Decimal.from_float(tol)

        exact_real_w, exact_recip_w = _decimal_exact_ewald_bounds_from_float(
            box,
            rc,
            wrp.alpha,
            wrp.kmax,
            q1_exact_o,
            q2_exact_o,
            wrp.coulomb_const,
        )
        assert Decimal.from_float(wrp.real_bound) >= exact_real_w
        assert Decimal.from_float(wrp.recip_bound) >= exact_recip_w
        assert Decimal.from_float(wrp.total_bound) >= (
            Decimal.from_float(wrp.real_bound) + Decimal.from_float(wrp.recip_bound)
        )
        assert Decimal.from_float(wrp.total_bound) <= Decimal.from_float(tol)

    # Latency budgets: Warp selector (< 5 ms/call) and atoms-oracle subprocess (< 500 ms/call).
    _ = choose_ewald_params_warp([3.0, 3.0, 3.0], 1.2, tol=5e-4, charges=[-0.8476, 0.4238, 0.4238] * 4)
    t0 = time.perf_counter()
    for _ in range(10):
        choose_ewald_params_warp([3.0, 3.0, 3.0], 1.2, tol=5e-4, charges=[-0.8476, 0.4238, 0.4238] * 4)
    wrp_ms = (time.perf_counter() - t0) * 1000.0 / 10.0
    assert wrp_ms < 5.0, f"choose_ewald_params_warp too slow: {wrp_ms:.3f} ms/call"

    t1 = time.perf_counter()
    for _ in range(3):
        choose_ewald_params(
            [1e-100, 1e-100, 1e-100],
            0.5e-100,
            tol=1e-200,
            q_abs_sum=1.0,
            q_sq_sum=0.0,
            coulomb_const=1.0,
        )
    ora_ms = (time.perf_counter() - t1) * 1000.0 / 3.0
    assert ora_ms < 500.0, f"atoms-oracle choose_ewald_params(1e-200) too slow: {ora_ms:.2f} ms/call"


@pytest.mark.parametrize(
    ("charges", "tol"),
    [
        ([-0.8476, 0.4238, 0.4238] * 5000, 5e-4),
        ([-0.8476, 0.4238, 0.4238] * 5000, 1e-8),
        ([1.0] + [1e-16] * 1000 + [-1.0], 5e-4),
    ],
)
def test_choose_ewald_params_charge_summation_soundness(charges: list[float], tol: float) -> None:
    box = [3.0, 3.0, 3.0]
    rc = 1.2
    ora = choose_ewald_params(box, rc, tol=tol, charges=charges)
    wrp = choose_ewald_params_warp(box, rc, tol=tol, charges=charges)

    assert ora["kmax"] == wrp.kmax
    for key in ("alpha", "real_bound", "recip_bound", "total_bound", "q_abs_sum", "q_sq_sum"):
        assert ora[key] == pytest.approx(getattr(wrp, key), rel=1e-13, abs=0.0)

    with localcontext() as ctx:
        ctx.prec = 220
        q1_exact = sum(abs(Decimal.from_float(q)) for q in charges)
        q2_exact = sum(Decimal.from_float(q) ** 2 for q in charges)

    assert Decimal.from_float(wrp.q_abs_sum) >= q1_exact
    assert 0.0 <= wrp.q_sq_sum <= wrp.q_abs_sum ** 2
    assert Decimal.from_float(wrp.q_sq_sum) <= Decimal.from_float(wrp.q_abs_sum) ** 2

    exact_real, exact_recip = _decimal_exact_ewald_bounds_from_float(
        box, rc, wrp.alpha, wrp.kmax, q1_exact, q2_exact, wrp.coulomb_const
    )
    assert Decimal.from_float(wrp.real_bound) >= exact_real
    assert Decimal.from_float(wrp.recip_bound) >= exact_recip
    assert Decimal.from_float(wrp.total_bound) >= exact_real + exact_recip
    assert Decimal.from_float(wrp.total_bound) >= (
        Decimal.from_float(wrp.real_bound) + Decimal.from_float(wrp.recip_bound)
    )
    assert wrp.total_bound <= tol


def test_choose_ewald_params_single_charge_q_sq_sum_roundtrip() -> None:
    box = [3.0, 3.0, 3.0]
    rc = 1.2
    tol = 5e-4
    charges = [1.0 + 2.0**-52]

    ora = choose_ewald_params(box, rc, tol=tol, charges=charges)
    wrp = choose_ewald_params_warp(box, rc, tol=tol, charges=charges)

    assert 0.0 <= ora["q_sq_sum"] <= ora["q_abs_sum"] ** 2
    assert Fraction(ora["q_sq_sum"]) <= Fraction(ora["q_abs_sum"]) ** 2
    assert 0.0 <= wrp.q_sq_sum <= wrp.q_abs_sum ** 2
    assert Fraction(wrp.q_sq_sum) <= Fraction(wrp.q_abs_sum) ** 2

    ora_rt = choose_ewald_params(box, rc, tol=tol, q_abs_sum=ora["q_abs_sum"], q_sq_sum=ora["q_sq_sum"])
    wrp_rt = choose_ewald_params_warp(box, rc, tol=tol, q_abs_sum=wrp.q_abs_sum, q_sq_sum=wrp.q_sq_sum)
    assert ora_rt["kmax"] == ora["kmax"]
    assert wrp_rt.kmax == wrp.kmax


def test_choose_ewald_params_anisotropic_log_k_search_and_latency() -> None:
    box = [10000.0, 1.0, 1.0]
    rc = 0.5
    tol = 5e-4
    charges = [1.0, -1.0]

    ora = choose_ewald_params(box, rc, tol=tol, charges=charges)
    wrp = choose_ewald_params_warp(box, rc, tol=tol, charges=charges)

    assert ora["kmax"] == (88481, 9, 9)
    assert wrp.kmax == ora["kmax"]
    assert wrp.total_bound <= tol

    t0 = time.perf_counter()
    for _ in range(5):
        choose_ewald_params_warp(box, rc, tol=tol, charges=charges)
    aniso_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    assert aniso_ms < 5.0, f"anisotropic choose_ewald_params_warp too slow: {aniso_ms:.3f} ms/call"
