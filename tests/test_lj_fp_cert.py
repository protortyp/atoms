"""Empirical RTX 3090 verification of Lean 4 / FloatLib certified LJ FP error bounds."""

from __future__ import annotations

import decimal
import math
import time
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest
import warp as wp

from atoms import OracleError, lj_energy_forces, lj_fp_bound


def _require_cuda() -> None:
    wp.init()
    if not wp.is_cuda_available():
        pytest.skip("CUDA device not available")


def _decimal_lj_pair_force(
    eps: Decimal,
    sig: Decimal,
    d: tuple[Decimal, Decimal, Decimal],
) -> tuple[Decimal, Decimal, Decimal]:
    r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    sr2 = (sig * sig) / r2
    sr6 = sr2 * sr2 * sr2
    coeff = (Decimal(24) * eps / r2) * (Decimal(2) * (sr6 * sr6) - sr6)
    return (-coeff * d[0], -coeff * d[1], -coeff * d[2])


def _decimal_lj_total_forces(
    positions: np.ndarray,
    epsilon: float,
    sigma: float,
    rc: float,
) -> tuple[list[tuple[Decimal, Decimal, Decimal]], int]:
    """Compute exact 80-digit Decimal LJ forces and max interacting neighbor count."""
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        eps_d = Decimal.from_float(float(epsilon))
        sig_d = Decimal.from_float(float(sigma))
        rc2_d = Decimal.from_float(float(rc)) ** 2
        n = positions.shape[0]
        pos_d = [
            (
                Decimal.from_float(float(positions[i, 0])),
                Decimal.from_float(float(positions[i, 1])),
                Decimal.from_float(float(positions[i, 2])),
            )
            for i in range(n)
        ]
        forces: list[tuple[Decimal, Decimal, Decimal]] = [
            (Decimal(0), Decimal(0), Decimal(0)) for _ in range(n)
        ]
        counts = [0] * n
        for i in range(n):
            fx, fy, fz = Decimal(0), Decimal(0), Decimal(0)
            for j in range(n):
                if i == j:
                    continue
                dx = pos_d[j][0] - pos_d[i][0]
                dy = pos_d[j][1] - pos_d[i][1]
                dz = pos_d[j][2] - pos_d[i][2]
                r2 = dx * dx + dy * dy + dz * dz
                if Decimal(0) < r2 <= rc2_d:
                    counts[i] += 1
                    pfx, pfy, pfz = _decimal_lj_pair_force(eps_d, sig_d, (dx, dy, dz))
                    fx += pfx
                    fy += pfy
                    fz += pfz
            forces[i] = (fx, fy, fz)
        return forces, max(counts, default=0)


def _decimal_force_error_norm(
    f_gpu: np.ndarray,
    f_exact: tuple[Decimal, Decimal, Decimal],
) -> float:
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        ex = Decimal.from_float(float(f_gpu[0])) - f_exact[0]
        ey = Decimal.from_float(float(f_gpu[1])) - f_exact[1]
        ez = Decimal.from_float(float(f_gpu[2])) - f_exact[2]
        return float((ex * ex + ey * ey + ez * ez).sqrt())


def _decimal_bound(
    r_min: float,
    r_max: float,
    sigma: float,
    epsilon: float,
    fmt: str,
    *,
    include_diff_d: bool = False,
    n_neighbors: int = 1,
) -> float:
    with decimal.localcontext() as ctx:
        ctx.prec = 80
        r_min_d = Decimal.from_float(float(r_min))
        r_max_d = Decimal.from_float(float(r_max))
        sig_d = Decimal.from_float(float(sigma))
        eps_d = Decimal.from_float(float(epsilon))
        if fmt == "binary32":
            u = Decimal(2) ** (-24)
            eta = Decimal(2) ** (-150)
        else:
            u = Decimal(2) ** (-53)
            eta = Decimal(2) ** (-1075)
        r_d = u if include_diff_d else Decimal(0)
        r_s2 = Decimal(2) * u
        sr2_max = (sig_d / r_min_d) ** 2
        sr4_max = sr2_max ** 2
        sr6_max = sr2_max ** 3
        sr12_max = sr6_max ** 2
        t_max = max(Decimal(2) * sr12_max, sr6_max)
        r2_min = r_min_d ** 2
        r_sq = (Decimal(1) + u) * (Decimal(2) * r_d + r_d**2) + u
        r_r2 = (Decimal(1) + u) ** 2 * (Decimal(1) + r_sq) - Decimal(1)
        a_r2 = Decimal(3) * (Decimal(1) + u) ** 2 * eta
        r_r2_eff = r_r2 + a_r2 / r2_min
        r_sr2 = (Decimal(1) + u) * ((r_s2 + r_r2_eff) / (Decimal(1) - r_r2_eff)) + u
        a_sr2 = (Decimal(1) + u) * (eta / ((Decimal(1) - r_r2_eff) * r2_min)) + eta
        r_sr4 = (Decimal(1) + u) * (Decimal(2) * r_sr2 + r_sr2**2) + u
        a_sr4 = (Decimal(1) + u) * (
            Decimal(2) * (Decimal(1) + r_sr2) * a_sr2 * sr2_max + a_sr2**2
        ) + eta
        r_sr6 = (Decimal(1) + u) * (r_sr4 + r_sr2 + r_sr4 * r_sr2) + u
        a_sr6 = (Decimal(1) + u) * (
            (Decimal(1) + r_sr2) * a_sr4 * sr2_max
            + (Decimal(1) + r_sr4) * a_sr2 * sr4_max
            + a_sr4 * a_sr2
        ) + eta
        r_sr12 = (Decimal(1) + u) * (Decimal(2) * r_sr6 + r_sr6**2) + u
        a_sr12 = (Decimal(1) + u) * (
            Decimal(2) * (Decimal(1) + r_sr6) * a_sr6 * sr6_max + a_sr6**2
        ) + eta
        r_2sr12 = (Decimal(1) + u) * r_sr12 + u
        a_2sr12 = (Decimal(1) + u) * (Decimal(2) * a_sr12) + eta
        a_t = (Decimal(1) + u) * (
            Decimal(2) * r_2sr12 * sr12_max + a_2sr12 + r_sr6 * sr6_max + a_sr6
        )
        r_pref = (Decimal(1) + u) * ((u + r_r2_eff) / (Decimal(1) - r_r2_eff)) + u
        a_pref = (Decimal(1) + u) * (eta / ((Decimal(1) - r_r2_eff) * r2_min)) + eta
        r_coeff = (Decimal(1) + u) * (r_pref + u + r_pref * u) + u
        r_f = (Decimal(1) + u) * (r_coeff + r_d + r_coeff * r_d) + u
        pref_norm_max = Decimal(24) * eps_d / r_min_d
        a_coeff_norm = (Decimal(1) + u) * (
            (Decimal(1) + u) * a_pref * t_max * r_max_d
            + (Decimal(1) + r_pref) * a_t * pref_norm_max
            + a_pref * a_t * r_max_d
        ) + eta * r_max_d
        pair_bound = (
            r_f * pref_norm_max * t_max
            + (Decimal(1) + u) * (Decimal(1) + r_d) * a_coeff_norm
            + Decimal(3).sqrt() * eta
        )
        m_d = Decimal(n_neighbors)
        multi = (
            ((Decimal(1) + u) ** (n_neighbors - 1) - Decimal(1)) * m_d * (pref_norm_max * t_max)
            + (Decimal(1) + u) ** (n_neighbors - 1) * m_d * pair_bound
        )
        return float(multi)


def test_lj_fp_bound_oracle_parity_and_validation() -> None:
    for fmt in ("binary32", "binary64"):
        for include_diff_d in (False, True):
            for n_neighbors in (1, 12):
                res = lj_fp_bound(
                    0.2724,
                    0.85125,
                    0.3405,
                    0.99608,
                    fmt=fmt,
                    include_diff_d=include_diff_d,
                    n_neighbors=n_neighbors,
                )
                ref = _decimal_bound(
                    0.2724,
                    0.85125,
                    0.3405,
                    0.99608,
                    fmt,
                    include_diff_d=include_diff_d,
                    n_neighbors=n_neighbors,
                )
                assert res["format"] == fmt
                assert res["n_neighbors"] == n_neighbors
                assert res["include_diff_d"] is include_diff_d
                assert res["bound"] == res["multi_bound"]
                if n_neighbors == 1:
                    assert res["pair_bound"] == pytest.approx(res["bound"], rel=1e-14, abs=0.0)
                assert res["bound"] == pytest.approx(ref, rel=1e-13, abs=0.0)

    # Alias normalization
    assert lj_fp_bound(0.8, 2.5, 1.0, 1.0, fmt="f32")["format"] == "binary32"
    assert lj_fp_bound(0.8, 2.5, 1.0, 1.0, fmt="f64")["format"] == "binary64"

    # Input validation
    with pytest.raises(OracleError, match="r_min"):
        lj_fp_bound(0.0, 2.5, 1.0, 1.0)
    with pytest.raises(OracleError, match="r_min"):
        lj_fp_bound(-0.5, 2.5, 1.0, 1.0)
    with pytest.raises(OracleError, match="r_max"):
        lj_fp_bound(1.5, 1.0, 1.0, 1.0)
    with pytest.raises(OracleError, match="sigma"):
        lj_fp_bound(0.8, 2.5, 0.0, 1.0)
    with pytest.raises(OracleError, match="epsilon"):
        lj_fp_bound(0.8, 2.5, 1.0, 0.0)
    with pytest.raises(OracleError, match="n_neighbors"):
        lj_fp_bound(0.8, 2.5, 1.0, 1.0, n_neighbors=0)
    with pytest.raises(OracleError, match="n_neighbors"):
        lj_fp_bound(0.8, 2.5, 1.0, 1.0, n_neighbors=-1)
    with pytest.raises(ValueError, match="fmt"):
        lj_fp_bound(0.8, 2.5, 1.0, 1.0, fmt="binary16")
    with pytest.raises(TypeError, match="fmt"):
        lj_fp_bound(0.8, 2.5, 1.0, 1.0, fmt=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="real number"):
        lj_fp_bound(True, 2.5, 1.0, 1.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="boolean"):
        lj_fp_bound(0.8, 2.5, 1.0, 1.0, n_neighbors=True)
    with pytest.raises(TypeError, match="include_diff_d"):
        lj_fp_bound(0.8, 2.5, 1.0, 1.0, include_diff_d=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Out of range float"):
        lj_fp_bound(float("nan"), 2.5, 1.0, 1.0)


@pytest.mark.parametrize(
    ("wp_dtype", "np_dtype", "fmt"),
    [
        (wp.float32, np.float32, "binary32"),
        (wp.float64, np.float64, "binary64"),
    ],
)
@pytest.mark.parametrize(
    ("name", "eps", "sig"),
    [
        ("unit", 1.0, 1.0),
        ("argon", 0.99608, 0.3405),
        ("general", 2.5, 1.75),
    ],
)
def test_rtx3090_pairwise_lj_errors_within_certified_bound(
    wp_dtype: object,
    np_dtype: type[np.floating],
    fmt: str,
    name: str,
    eps: float,
    sig: float,
) -> None:
    _require_cuda()
    regimes = [
        (0.50 * sig, 2.50 * sig, [0.50, 0.55, 0.70, 0.85, 1.00, 2 ** (1.0 / 6.0), 1.50, 2.49]),
        (0.85 * sig, 2.50 * sig, [0.85, 0.92, 1.00, 2 ** (1.0 / 6.0), 1.35, 1.80, 2.49]),
        (1.00 * sig, 3.00 * sig, [1.00, 2 ** (1.0 / 6.0), 1.25, 1.75, 2.50, 2.99]),
    ]
    directions = [
        np.array([1.0, 0.0, 0.0]),
        np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0),
        np.array([1.0, -2.0, 3.0]) / math.sqrt(14.0),
    ]
    eps_eval = float(np_dtype(eps))

    for r_min_raw, r_max_raw, r_mults in regimes:
        rc = r_max_raw + 0.05 * sig
        for include_diff_d in (False, True):
            origin = (
                np.array([0.0, 0.0, 0.0], dtype=np_dtype)
                if not include_diff_d
                else np.array([1.234567, 2.345678, 3.456789], dtype=np_dtype)
            )
            # Determine actual float-represented [r_min_actual, r_max_actual] covering all test pairs.
            pair_list: list[tuple[np.ndarray, float]] = []
            r_vals: list[float] = []
            for mult in r_mults:
                for uvec in directions:
                    p1 = (origin.astype(np.float64) + (mult * sig) * uvec).astype(np_dtype)
                    pos = np.stack([origin, p1], axis=0)
                    d_exact = pos[1].astype(np.float64) - pos[0].astype(np.float64)
                    r_actual = float(np.linalg.norm(d_exact))
                    r_vals.append(r_actual)
                    pair_list.append((pos, r_actual))
            r_min = min(r_min_raw, min(r_vals)) * (1.0 - 1e-12)
            r_max = max(r_max_raw, max(r_vals)) * (1.0 + 1e-12)
            cert = lj_fp_bound(
                r_min,
                r_max,
                sig,
                eps_eval,
                fmt=fmt,
                include_diff_d=include_diff_d,
                n_neighbors=1,
            )
            bound = cert["pair_bound"]
            box_len = max(16.0 * sig, 4.0 * (rc + 0.5 * sig))
            box = [box_len, box_len, box_len]
            for pos, _ in pair_list:
                f_exact, n_nbrs = _decimal_lj_total_forces(
                    pos.astype(np.float64), eps_eval, sig, rc
                )
                assert n_nbrs == 1
                for method in ("naive", "cell_list", "verlet"):
                    use_box = None if method == "naive" and not include_diff_d else box
                    res = lj_energy_forces(
                        pos,
                        box=use_box,
                        epsilon=eps,
                        sigma=sig,
                        rc=rc,
                        shifted=False,
                        method=method,
                        r_skin=0.35 * sig if method == "verlet" else None,
                        dtype=wp_dtype,
                        device="cuda:0",
                    )
                    err0 = _decimal_force_error_norm(res.forces[0], f_exact[0])
                    err1 = _decimal_force_error_norm(res.forces[1], f_exact[1])
                    assert err0 < bound, (
                        f"{name} {fmt} {method} diff_d={include_diff_d}: "
                        f"err0={err0:.3e} >= bound={bound:.3e}"
                    )
                    assert err1 < bound, (
                        f"{name} {fmt} {method} diff_d={include_diff_d}: "
                        f"err1={err1:.3e} >= bound={bound:.3e}"
                    )


@pytest.mark.parametrize(
    ("wp_dtype", "np_dtype", "fmt"),
    [
        (wp.float32, np.float32, "binary32"),
        (wp.float64, np.float64, "binary64"),
    ],
)
def test_rtx3090_multiatom_cluster_within_certified_multi_bound(
    wp_dtype: object,
    np_dtype: type[np.floating],
    fmt: str,
) -> None:
    _require_cuda()
    eps, sig, rc = 0.99608, 0.3405, 2.5 * 0.3405
    eps_eval = float(np_dtype(eps))
    # 3x3x3 jittered lattice inside [1.0, 2.5]^3 within a 24.0^3 box (zero PBC wraps).
    rng = np.random.default_rng(12345)
    grid = np.array(
        [[i, j, k] for i in range(3) for j in range(3) for k in range(3)],
        dtype=np.float64,
    )
    pos = (1.0 + 1.08 * sig * grid + rng.uniform(-0.04 * sig, 0.04 * sig, size=grid.shape)).astype(
        np_dtype
    )
    box = [24.0, 24.0, 24.0]

    # Compute exact pair distance extrema on the actual uploaded coordinates.
    pos64 = pos.astype(np.float64)
    diffs = pos64[:, None, :] - pos64[None, :, :]
    dists = np.linalg.norm(diffs, axis=-1)
    interacting = (dists > 0.0) & (dists <= rc)
    r_min = float(np.min(dists[interacting])) * (1.0 - 1e-12)
    r_max = float(np.max(dists[interacting])) * (1.0 + 1e-12)

    f_exact, max_nbrs = _decimal_lj_total_forces(pos64, eps_eval, sig, rc)
    assert max_nbrs >= 6

    cert = lj_fp_bound(
        r_min,
        r_max,
        sig,
        eps_eval,
        fmt=fmt,
        include_diff_d=True,
        n_neighbors=max_nbrs,
    )
    multi_bound = cert["multi_bound"]

    for method in ("naive", "cell_list", "verlet"):
        res = lj_energy_forces(
            pos,
            box=box,
            epsilon=eps,
            sigma=sig,
            rc=rc,
            shifted=True,
            method=method,
            r_skin=0.35 * sig if method == "verlet" else None,
            dtype=wp_dtype,
            device="cuda:0",
        )
        errs = [_decimal_force_error_norm(res.forces[i], f_exact[i]) for i in range(len(pos))]
        max_err = max(errs)
        assert max_err < multi_bound, (
            f"cluster {fmt} {method}: max_err={max_err:.3e} >= multi_bound={multi_bound:.3e}"
        )


def _parse_rat(s: str) -> Fraction:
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


def _exact_q_lj_bounds(
    r_min: float,
    r_max: float,
    sigma: float,
    epsilon: float,
    fmt: str,
    *,
    include_diff_d: bool,
    n_neighbors: int,
) -> tuple[Fraction, Fraction]:
    """Exact rational lower-estimate (via √3_lo) of `ljForceErrorBound` and `ljMultiForceErrorBound`."""
    r_min_q = Fraction(r_min)
    r_max_q = Fraction(r_max)
    sig_q = Fraction(sigma)
    eps_q = Fraction(epsilon)
    u = Fraction(1, 2**24) if fmt == "binary32" else Fraction(1, 2**53)
    eta = Fraction(1, 2**150) if fmt == "binary32" else Fraction(1, 2**1075)
    r_d = u if include_diff_d else Fraction(0)
    r_s2 = 2 * u
    sr2_max = (sig_q / r_min_q) ** 2
    sr4_max = sr2_max**2
    sr6_max = sr2_max**3
    sr12_max = sr6_max**2
    t_max = max(2 * sr12_max, sr6_max)
    r2_min = r_min_q**2
    r_sq = (1 + u) * (2 * r_d + r_d**2) + u
    r_r2 = (1 + u) ** 2 * (1 + r_sq) - 1
    a_r2 = 3 * (1 + u) ** 2 * eta
    r_r2_eff = r_r2 + a_r2 / r2_min
    r_sr2 = (1 + u) * ((r_s2 + r_r2_eff) / (1 - r_r2_eff)) + u
    a_sr2 = (1 + u) * (eta / ((1 - r_r2_eff) * r2_min)) + eta
    r_sr4 = (1 + u) * (2 * r_sr2 + r_sr2**2) + u
    a_sr4 = (1 + u) * (2 * (1 + r_sr2) * a_sr2 * sr2_max + a_sr2**2) + eta
    r_sr6 = (1 + u) * (r_sr4 + r_sr2 + r_sr4 * r_sr2) + u
    a_sr6 = (1 + u) * (
        (1 + r_sr2) * a_sr4 * sr2_max + (1 + r_sr4) * a_sr2 * sr4_max + a_sr4 * a_sr2
    ) + eta
    r_sr12 = (1 + u) * (2 * r_sr6 + r_sr6**2) + u
    a_sr12 = (1 + u) * (2 * (1 + r_sr6) * a_sr6 * sr6_max + a_sr6**2) + eta
    r_2sr12 = (1 + u) * r_sr12 + u
    a_2sr12 = (1 + u) * (2 * a_sr12) + eta
    a_t = (1 + u) * (2 * r_2sr12 * sr12_max + a_2sr12 + r_sr6 * sr6_max + a_sr6)
    r_pref = (1 + u) * ((u + r_r2_eff) / (1 - r_r2_eff)) + u
    a_pref = (1 + u) * (eta / ((1 - r_r2_eff) * r2_min)) + eta
    r_coeff = (1 + u) * (r_pref + u + r_pref * u) + u
    r_f = (1 + u) * (r_coeff + r_d + r_coeff * r_d) + u
    pref_norm_max = 24 * eps_q / r_min_q
    a_coeff_norm = (1 + u) * (
        (1 + u) * a_pref * t_max * r_max_q
        + (1 + r_pref) * a_t * pref_norm_max
        + a_pref * a_t * r_max_q
    ) + eta * r_max_q
    sqrt3_lo = Fraction(1732050807568877293527, 10**21)
    assert sqrt3_lo**2 < 3
    pair_q = r_f * pref_norm_max * t_max + (1 + u) * (1 + r_d) * a_coeff_norm + sqrt3_lo * eta
    m_q = Fraction(n_neighbors)
    multi_q = ((1 + u) ** (n_neighbors - 1) - 1) * m_q * (pref_norm_max * t_max) + (
        (1 + u) ** (n_neighbors - 1) * m_q * pair_q
    )
    return pair_q, multi_q


def test_lj_fp_bound_strict_upward_rounding_overflow_and_latency() -> None:
    for fmt in ("binary32", "binary64"):
        for n_nbrs in (1, 12, 64):
            res = lj_fp_bound(
                0.2724,
                0.85125,
                0.3405,
                0.99608,
                fmt=fmt,
                include_diff_d=True,
                n_neighbors=n_nbrs,
            )
            assert res["certified"] is True
            pair_rat = _parse_rat(res["pair_bound_rat"])
            multi_rat = _parse_rat(res["multi_bound_rat"])
            bound_rat = _parse_rat(res["bound_rat"])
            assert Fraction(res["pair_bound"]) >= pair_rat
            assert Fraction(res["multi_bound"]) >= multi_rat
            assert Fraction(res["bound"]) >= bound_rat
            assert res["bound"] >= res["multi_bound"]

            pair_exact_lo, multi_exact_lo = _exact_q_lj_bounds(
                0.2724,
                0.85125,
                0.3405,
                0.99608,
                fmt,
                include_diff_d=True,
                n_neighbors=n_nbrs,
            )
            assert Fraction(res["pair_bound"]) >= pair_exact_lo
            assert Fraction(res["multi_bound"]) >= multi_exact_lo
            assert float((Fraction(res["pair_bound"]) - pair_exact_lo) / pair_exact_lo) < 1e-15
            assert float((Fraction(res["multi_bound"]) - multi_exact_lo) / multi_exact_lo) < 1e-15

    # Overflow rejection when r_r2_eff < 1 but certified pair_bound > binary64 max.
    with pytest.raises(OracleError, match="overflowed binary64"):
        lj_fp_bound(1e-30, 1.0, 1.0, 1.0, fmt="binary64", n_neighbors=1)

    # Subprocess latency budget (< 500 ms/call).
    t0 = time.perf_counter()
    for _ in range(3):
        lj_fp_bound(0.2724, 0.85125, 0.3405, 0.99608, fmt="binary64", include_diff_d=True, n_neighbors=64)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    assert avg_ms < 500.0, f"lj_fp_bound too slow: {avg_ms:.2f} ms/call"
