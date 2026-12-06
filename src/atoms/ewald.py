"""NVIDIA Warp GPU Ewald electrostatics engine (`f32`/`f64`) and `wp.Tape` autodiff."""

import decimal
import math
import operator
import sys
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any, Literal, Self

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from atoms.forcefield import COULOMB_CONST, DEFAULT_COULOMB14_SCALE
from atoms.pbc import (
    BoxLike,
    CellGrid,
    CellListBuffers,
    DTypeLike,
    PeriodicCellList,
    build_cell_list_wp,
    compute_cell_grid,
    ensure_no_bool,
    get_pbc_kernels,
    infer_wp_array_dtype,
    resolve_dtype,
    validate_box,
    validate_positions_array,
    validate_wp_array,
)

EWALD_TERM_NAMES = ("real", "recip", "self", "bg", "excl", "dipole")
_AUTO_NAIVE_CUTOFF = 512
_PI = 3.141592653589793
_SQRT_PI = 1.7724538509055159
_INV_SQRT_PI = 1.0 / _SQRT_PI
_TWO_OVER_SQRT_PI = 2.0 / _SQRT_PI
_FOUR_OVER_THREE_SQRT_PI = 4.0 / (3.0 * _SQRT_PI)


def _check_sequence_container(value: Any, field: str) -> None:
    if isinstance(value, (str, bytes, bytearray, memoryview, Mapping, AbstractSet)):
        raise TypeError(f"{field} must be a sequence, not {type(value).__name__}.")


def _to_index(value: Any, field: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} must be an integer, not bool.")
    return int(operator.index(value))


def _unpack_entry(entry: Any, expected_len: int, field: str) -> tuple[Any, ...]:
    _check_sequence_container(entry, field)
    seq = tuple(entry)
    if len(seq) != expected_len:
        raise ValueError(f"{field} entries must have length {expected_len}, got {len(seq)}.")
    return seq


def _validate_pos_scalar(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
    return f


def _validate_nonneg_scalar(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return f


def _validate_finite_scalar(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _validate_bool_flag(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a bool, not {type(val).__name__}.")
    return bool(val)


def _validate_ewald_box(box: BoxLike | None) -> tuple[float, float, float]:
    if box is None:
        raise ValueError("box is required for Ewald electrostatics (got None).")
    _check_sequence_container(box, "box")
    return validate_box(box)


def _validate_positions(positions: ArrayLike, np_dtype: np.dtype[Any]) -> np.ndarray:
    if not isinstance(positions, np.ndarray):
        _check_sequence_container(positions, "positions")
        for row in positions:  # type: ignore[union-attr]
            _check_sequence_container(row, "positions entry")
    return validate_positions_array(positions, np_dtype)


def _validate_charges(charges: ArrayLike, n_atoms: int) -> np.ndarray:
    _check_sequence_container(charges, "charges")
    ensure_no_bool(charges, "charges")
    q_raw = np.asarray(charges)
    if q_raw.dtype == np.bool_:
        raise TypeError("charges must contain real numbers, not bool.")
    q_arr = np.asarray(q_raw, dtype=np.float64)
    if q_arr.ndim != 1:
        raise ValueError(f"charges must be 1D, got shape {q_arr.shape}.")
    if q_arr.shape[0] != n_atoms:
        raise ValueError(f"charges length {q_arr.shape[0]} != n_atoms {n_atoms}.")
    if not np.all(np.isfinite(q_arr)):
        raise ValueError("charges must contain only finite numbers.")
    return np.ascontiguousarray(q_arr)


def _validate_pair_list(
    pairs: Sequence[Sequence[int]] | np.ndarray | None,
    n_atoms: int,
    field: str,
) -> tuple[tuple[int, int], ...]:
    if pairs is None:
        return ()
    if isinstance(pairs, np.ndarray):
        if pairs.dtype == np.bool_:
            raise TypeError(f"{field} must contain integer indices, not bool.")
        if pairs.size == 0 and pairs.ndim == 1:
            return ()
        if pairs.ndim != 2 or pairs.shape[1] != 2:
            raise ValueError(f"{field} must have shape (M, 2), got {pairs.shape}.")
    else:
        _check_sequence_container(pairs, field)
    out: list[tuple[int, int]] = []
    for entry in pairs:
        a_raw, b_raw = _unpack_entry(entry, 2, field)
        a = _to_index(a_raw, field)
        b = _to_index(b_raw, field)
        if a < 0 or a >= n_atoms:
            raise ValueError(f"{field} atom index {a} out of bounds for {n_atoms} atoms.")
        if b < 0 or b >= n_atoms:
            raise ValueError(f"{field} atom index {b} out of bounds for {n_atoms} atoms.")
        out.append((a, b))
    return tuple(out)


def _normalize_exceptions(
    charges_f64: np.ndarray,
    exclusions: Sequence[Sequence[int]] | np.ndarray | None,
    pairs14: Sequence[Sequence[int]] | np.ndarray | None,
    coulomb14_scale: float,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Canonicalize exclusions and 1-4 pairs (exclusions override 1-4; self-pairs ignored)."""
    n_atoms = int(charges_f64.shape[0])
    raw_excl = _validate_pair_list(exclusions, n_atoms, "exclusions")
    raw_p14 = _validate_pair_list(pairs14, n_atoms, "pairs14")

    excl_set: set[tuple[int, int]] = set()
    for a, b in raw_excl:
        if a != b:
            excl_set.add((a, b) if a < b else (b, a))

    pair14_set: set[tuple[int, int]] = set()
    for a, b in raw_p14:
        if a != b:
            p = (a, b) if a < b else (b, a)
            if p not in excl_set:
                pair14_set.add(p)

    sorted_excl = sorted(excl_set)
    sorted_p14 = sorted(pair14_set)

    exc_i_list: list[int] = []
    exc_j_list: list[int] = []
    exc_qp_list: list[float] = []
    for i, j in sorted_excl:
        exc_i_list.append(i)
        exc_j_list.append(j)
        exc_qp_list.append(0.0)
    for i, j in sorted_p14:
        exc_i_list.append(i)
        exc_j_list.append(j)
        exc_qp_list.append(coulomb14_scale * float(charges_f64[i]) * float(charges_f64[j]))

    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for a, b in sorted(excl_set | pair14_set):
        adj[a].append(b)
        adj[b].append(a)
    skip_starts = np.zeros(n_atoms, dtype=np.int32)
    skip_ends = np.zeros(n_atoms, dtype=np.int32)
    skip_flat: list[int] = []
    cursor = 0
    for idx, nbrs in enumerate(adj):
        nbrs.sort()
        skip_starts[idx] = cursor
        skip_flat.extend(nbrs)
        cursor += len(nbrs)
        skip_ends[idx] = cursor

    return (
        np.array(exc_i_list, dtype=np.int32),
        np.array(exc_j_list, dtype=np.int32),
        np.array(exc_qp_list, dtype=np.float64),
        skip_starts,
        skip_ends,
        np.array(skip_flat, dtype=np.int32),
    )


@dataclass(frozen=True)
class CertifiedEwaldParams:
    """Certified Ewald parameters with formal energy truncation upper bounds."""

    alpha: float
    kmax: tuple[int, int, int]
    real_bound: float
    recip_bound: float
    total_bound: float
    tol: float
    rc: float
    q_abs_sum: float
    q_sq_sum: float
    coulomb_const: float


def _lattice_tail_1d(b: float) -> float:
    return 2.0 * math.exp(-b) * (1.0 + 1.0 / (2.0 * b))


def _real_m0_bound(ke: float, alpha: float, rc: float, q1: float, q2: float) -> float:
    sqrt_pi = math.sqrt(_PI)
    ar = alpha * rc
    q_pair = 0.5 * (q1 * q1 - q2)
    return ke * q_pair * (math.exp(-(ar * ar)) / (sqrt_pi * alpha * rc * rc))


_DBL_MIN = 2.2250738585072014e-308
_DBL_MAX_D = Decimal.from_float(sys.float_info.max)
_PI_LO_D = Decimal(
    "3.14159265358979323846264338327950288419716939937510582097494459230781640628620899"
)
_PI_HI_D = Decimal(
    "3.14159265358979323846264338327950288419716939937510582097494459230781640628620900"
)
_DEC_CERT_PREC = 80
_DEC_WORK_PREC = 96
_FACTORIAL_100_D = Decimal(math.factorial(100))
with decimal.localcontext() as _ctx:
    _ctx.prec = _DEC_WORK_PREC
    _ctx.rounding = decimal.ROUND_CEILING
    _EXP_SAFETY_HI = Decimal(1) + Decimal("1e-85")
    _ctx.prec = _DEC_CERT_PREC
    _ctx.rounding = decimal.ROUND_FLOOR
    _SQRT_PI_LO_D = _PI_LO_D.sqrt()


def _dec_exp_neg_upper(b_lo: Decimal) -> Decimal:
    """Return a certified upper bound on `exp(-b_lo)` for `b_lo >= 0`."""
    if b_lo <= 0:
        return Decimal(1)
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_WORK_PREC
        if b_lo > Decimal(2_000_000):
            ctx.rounding = decimal.ROUND_CEILING
            return _FACTORIAL_100_D / (b_lo**100)
        ctx.rounding = decimal.ROUND_HALF_EVEN
        raw = (-b_lo).exp()
        ctx.prec = _DEC_CERT_PREC
        ctx.rounding = decimal.ROUND_CEILING
        return raw * _EXP_SAFETY_HI


def _round_up_f64_from_decimal(d_hi: Decimal, field: str) -> float:
    f = float(d_hi)
    if not math.isfinite(f):
        raise ValueError(f"choose_ewald_params: {field} overflowed binary64 float.")
    while Decimal.from_float(f) < d_hi:
        f = math.nextafter(f, math.inf)
        if not math.isfinite(f):
            raise ValueError(f"choose_ewald_params: {field} overflowed binary64 float.")
    return f


def _round_down_f64_from_decimal(d_lo: Decimal, field: str) -> float:
    if d_lo <= 0:
        return 0.0
    if d_lo > _DBL_MAX_D:
        raise ValueError(f"choose_ewald_params: {field} overflowed binary64 float.")
    f = float(d_lo)
    if not math.isfinite(f):
        f = sys.float_info.max
    while Decimal.from_float(f) > d_lo:
        f = math.nextafter(f, -math.inf)
    return f


def _decimal_upper_real_full_bound(
    lx: float,
    ly: float,
    lz: float,
    ke: float,
    alpha: float,
    rc: float,
    q1_d: Decimal,
    q2_d: Decimal,
) -> Decimal:
    lx_d = Decimal.from_float(lx)
    ly_d = Decimal.from_float(ly)
    lz_d = Decimal.from_float(lz)
    ke_d = Decimal.from_float(ke)
    a_d = Decimal.from_float(alpha)
    rc_d = Decimal.from_float(rc)

    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_WORK_PREC
        ctx.rounding = decimal.ROUND_FLOOR
        half = Decimal("0.5")
        ar_lo = a_d * rc_d
        ar2_lo = ar_lo * ar_lo
        half_ax_lo = a_d * lx_d * half
        half_ay_lo = a_d * ly_d * half
        half_az_lo = a_d * lz_d * half
        bx_lo = half_ax_lo * half_ax_lo
        by_lo = half_ay_lo * half_ay_lo
        bz_lo = half_az_lo * half_az_lo
        denom_lo = _SQRT_PI_LO_D * a_d * rc_d * rc_d

        ctx.prec = _DEC_CERT_PREC
        ctx.rounding = decimal.ROUND_CEILING
        exp_ar2 = _dec_exp_neg_upper(ar2_lo)
        exp_bx = _dec_exp_neg_upper(bx_lo)
        exp_by = _dec_exp_neg_upper(by_lo)
        exp_bz = _dec_exp_neg_upper(bz_lo)
        tx = Decimal(2) * exp_bx * (Decimal(1) + Decimal(1) / (Decimal(2) * bx_lo))
        ty = Decimal(2) * exp_by * (Decimal(1) + Decimal(1) / (Decimal(2) * by_lo))
        tz = Decimal(2) * exp_bz * (Decimal(1) + Decimal(1) / (Decimal(2) * bz_lo))
        lat_prod = tx + ty + tz + tx * ty + tx * tz + ty * tz + tx * ty * tz
        q1_sq_hi = q1_d * q1_d
        q_diff_hi = max(Decimal(0), (q1_sq_hi - q2_d) * half)
        m0 = ke_d * q_diff_hi * (exp_ar2 / denom_lo)
        lat_term = ke_d * (half * q1_sq_hi) * (lat_prod / denom_lo)
        return m0 + lat_term


def _decimal_recip_context(
    lx: float,
    ly: float,
    lz: float,
    ke: float,
    alpha: float,
    q1_d: Decimal,
) -> tuple[Decimal, Decimal, Decimal, Decimal, Decimal, Decimal, Decimal]:
    lx_d = Decimal.from_float(lx)
    ly_d = Decimal.from_float(ly)
    lz_d = Decimal.from_float(lz)
    ke_d = Decimal.from_float(ke)
    a_d = Decimal.from_float(alpha)

    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_WORK_PREC
        ctx.rounding = decimal.ROUND_CEILING
        lax_hi = lx_d * a_d
        lay_hi = ly_d * a_d
        laz_hi = lz_d * a_d
        two_pi_hi = Decimal(2) * _PI_HI_D

        ctx.rounding = decimal.ROUND_FLOOR
        vol_lo = lx_d * ly_d * lz_d
        inv_x_lo = _PI_LO_D / lax_hi
        inv_y_lo = _PI_LO_D / lay_hi
        inv_z_lo = _PI_LO_D / laz_hi
        cx_lo = inv_x_lo * inv_x_lo
        cy_lo = inv_y_lo * inv_y_lo
        cz_lo = inv_z_lo * inv_z_lo

        ctx.prec = _DEC_CERT_PREC
        ctx.rounding = decimal.ROUND_CEILING
        sx_hi = Decimal(1) + (_PI_HI_D / cx_lo).sqrt()
        sy_hi = Decimal(1) + (_PI_HI_D / cy_lo).sqrt()
        sz_hi = Decimal(1) + (_PI_HI_D / cz_lo).sqrt()
        pref_hi = ke_d * (two_pi_hi / vol_lo) * (q1_d * q1_d)
        return pref_hi, cx_lo, cy_lo, cz_lo, sx_hi, sy_hi, sz_hi


def _decimal_upper_recip_slab_bound(
    pref_hi: Decimal,
    la: float,
    ca_lo: Decimal,
    other_prod_hi: Decimal,
    k: int,
) -> Decimal:
    la_d = Decimal.from_float(la)
    kp1_d = Decimal(k + 1)
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_WORK_PREC
        ctx.rounding = decimal.ROUND_FLOOR
        arg_lo = ca_lo * (kp1_d * kp1_d)
        two_ca_kp1_lo = Decimal(2) * ca_lo * kp1_d
        k_min_lo = (Decimal(2) * _PI_LO_D * kp1_d) / la_d
        k_min_sq_lo = k_min_lo * k_min_lo

        ctx.prec = _DEC_CERT_PREC
        ctx.rounding = decimal.ROUND_CEILING
        exp_hi = _dec_exp_neg_upper(arg_lo)
        gt_hi = Decimal(2) * exp_hi * (Decimal(1) + Decimal(1) / two_ca_kp1_lo)
        return pref_hi * ((gt_hi * other_prod_hi) / k_min_sq_lo)


def _choose_k_axis_certified(
    la: float,
    pref_hi: Decimal,
    ca_lo: Decimal,
    other_prod_hi: Decimal,
    slab_target_d: Decimal,
    k_cap: int = 100_000,
) -> int:
    if _decimal_upper_recip_slab_bound(pref_hi, la, ca_lo, other_prod_hi, 0) <= slab_target_d:
        k = 0
    elif k_cap <= 0:
        raise ValueError(
            "choose_ewald_params: kmax search exceeded cap (tol too small relative to ke * q_abs_sum^2)."
        )
    else:
        lo = 0
        hi = 1
        while (
            hi < k_cap
            and _decimal_upper_recip_slab_bound(pref_hi, la, ca_lo, other_prod_hi, hi) > slab_target_d
        ):
            lo = hi
            hi = min(2 * hi, k_cap)
        if _decimal_upper_recip_slab_bound(pref_hi, la, ca_lo, other_prod_hi, hi) > slab_target_d:
            raise ValueError(
                "choose_ewald_params: kmax search exceeded cap (tol too small relative to ke * q_abs_sum^2)."
            )
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if _decimal_upper_recip_slab_bound(pref_hi, la, ca_lo, other_prod_hi, mid) <= slab_target_d:
                hi = mid
            else:
                lo = mid
        k = hi
        if k > 0 and _decimal_upper_recip_slab_bound(pref_hi, la, ca_lo, other_prod_hi, k - 1) <= slab_target_d:
            k -= 1
    k_min = 2.0 * _PI * float(k + 1) / la
    k_min_sq = k_min * k_min
    if not math.isfinite(k_min_sq) or k_min_sq <= 0.0:
        raise ValueError(
            "choose_ewald_params: reciprocal wavevector norm overflowed or underflowed binary64 float."
        )
    return k


def _real_full_bound(
    lx: float,
    ly: float,
    lz: float,
    ke: float,
    alpha: float,
    rc: float,
    q1: float,
    q2: float,
) -> float:
    sqrt_pi = math.sqrt(_PI)
    bx = (alpha * lx * 0.5) * (alpha * lx * 0.5)
    by = (alpha * ly * 0.5) * (alpha * ly * 0.5)
    bz = (alpha * lz * 0.5) * (alpha * lz * 0.5)
    tx = _lattice_tail_1d(bx)
    ty = _lattice_tail_1d(by)
    tz = _lattice_tail_1d(bz)
    lat_prod = tx + ty + tz + tx * ty + tx * tz + ty * tz + tx * ty * tz
    return _real_m0_bound(ke, alpha, rc, q1, q2) + (
        ke * (0.5 * q1 * q1) * (lat_prod / (sqrt_pi * alpha * rc * rc))
    )


def _gauss_sum_1d(c: float) -> float:
    return 1.0 + math.sqrt(_PI / c)


def _gauss_tail_1d(c: float, k: int) -> float:
    kp1 = float(k + 1)
    return 2.0 * math.exp(-c * kp1 * kp1) * (1.0 + 1.0 / (2.0 * c * kp1))


def _recip_slab_bound(
    ke: float,
    vol: float,
    q1: float,
    la: float,
    ca: float,
    other_prod: float,
    k: int,
) -> float:
    kp1 = float(k + 1)
    k_min = 2.0 * _PI * kp1 / la
    k_min_sq = k_min * k_min
    if not math.isfinite(k_min_sq) or k_min_sq <= 0.0:
        raise ValueError(
            "choose_ewald_params: reciprocal wavevector norm overflowed or underflowed binary64 float."
        )
    two_pi_over_vol = 2.0 * _PI / vol
    if not math.isfinite(two_pi_over_vol) or two_pi_over_vol <= 0.0:
        raise ValueError("choose_ewald_params: 2*pi/vol overflowed or underflowed binary64 float.")
    gt = _gauss_tail_1d(ca, k)
    if not math.isfinite(gt) or gt < _DBL_MIN:
        raise ValueError(
            "choose_ewald_params: reciprocal Gaussian tail overflowed or underflowed binary64 float."
        )
    pref = ke * two_pi_over_vol * q1 * q1
    if not math.isfinite(pref) or pref < _DBL_MIN:
        raise ValueError("choose_ewald_params: reciprocal prefactor overflowed or underflowed binary64 float.")
    pref_over_k = pref / k_min_sq
    if math.isfinite(pref_over_k) and pref_over_k >= _DBL_MIN:
        po = pref_over_k * other_prod
        if math.isfinite(po):
            slab = po * gt
        else:
            mid = pref_over_k * gt
            if not math.isfinite(mid) or mid <= 0.0:
                raise ValueError(
                    "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float."
                )
            slab = mid * other_prod
    elif k_min_sq < 1.0 and not math.isfinite(pref_over_k):
        inner = gt * other_prod / k_min_sq
        if not math.isfinite(inner) or inner <= 0.0:
            raise ValueError(
                "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float."
            )
        slab = pref * inner
    else:
        inner = gt * other_prod / k_min_sq
        if not math.isfinite(inner) or inner < _DBL_MIN:
            raise ValueError(
                "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float."
            )
        slab = pref * inner
    if not math.isfinite(slab) or slab <= 0.0:
        raise ValueError(
            "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float."
        )
    return slab


def choose_ewald_params(
    box: BoxLike,
    rc: float,
    tol: float = 5e-4,
    *,
    charges: ArrayLike | None = None,
    q_abs_sum: float | None = None,
    q_sq_sum: float | None = None,
    coulomb_const: float | None = None,
) -> CertifiedEwaldParams:
    """Select Ewald `(alpha, kmax)` satisfying the formal truncation bound `<= tol`."""
    lx, ly, lz = _validate_ewald_box(box)
    rc_f = _validate_pos_scalar(rc, "rc")
    min_l = min(lx, ly, lz)
    if rc_f > 0.5 * min_l:
        raise ValueError(f"rc must satisfy rc <= min(box)/2 ({0.5 * min_l}), got {rc_f}.")
    tol_f = _validate_pos_scalar(tol, "tol")
    ke_f = COULOMB_CONST if coulomb_const is None else _validate_pos_scalar(coulomb_const, "coulomb_const")

    if charges is not None and (q_abs_sum is not None or q_sq_sum is not None):
        raise ValueError("charges cannot be provided together with q_abs_sum or q_sq_sum.")

    if charges is not None:
        if isinstance(charges, np.ndarray):
            if charges.dtype == np.bool_:
                raise TypeError("charges must contain real numbers, not bool.")
            if charges.ndim != 1:
                raise ValueError(f"charges must be 1D, got shape {charges.shape}.")
            q_vals = [_validate_finite_scalar(float(q), "charges") for q in charges]
        else:
            _check_sequence_container(charges, "charges")
            q_vals = [_validate_finite_scalar(q, "charges") for q in charges]
        with decimal.localcontext() as ctx:
            ctx.prec = _DEC_WORK_PREC
            q_decs = [Decimal.from_float(q) for q in q_vals]
            q1_d = Decimal(0)
            q2_lo_d = Decimal(0)
            ctx.rounding = decimal.ROUND_CEILING
            for qd in q_decs:
                q1_d += abs(qd)
            ctx.rounding = decimal.ROUND_FLOOR
            for qd in q_decs:
                q2_lo_d += qd * qd
            q2_lo_d = min(q2_lo_d, q1_d * q1_d)
        q1 = _round_up_f64_from_decimal(q1_d, "q_abs_sum")
        q2 = _round_down_f64_from_decimal(q2_lo_d, "q_sq_sum")
        if math.isfinite(q1 * q1):
            q2 = min(q2, q1 * q1)
    else:
        q1 = 1.0 if q_abs_sum is None else _validate_nonneg_scalar(q_abs_sum, "q_abs_sum")
        q2 = 0.0 if q_sq_sum is None else _validate_nonneg_scalar(q_sq_sum, "q_sq_sum")
        q1_d = Decimal.from_float(q1)
        q2_lo_d = Decimal.from_float(q2)

    if q2 > q1 * q1:
        raise ValueError(
            f"q_sq_sum must satisfy q_sq_sum <= q_abs_sum^2 ({q1 * q1}), got {q2}."
        )

    if q1 == 0.0:
        alpha = 1.0 / rc_f
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("choose_ewald_params: alpha overflowed binary64 float.")
        return CertifiedEwaldParams(
            alpha=alpha,
            kmax=(0, 0, 0),
            real_bound=0.0,
            recip_bound=0.0,
            total_bound=0.0,
            tol=tol_f,
            rc=rc_f,
            q_abs_sum=q1,
            q_sq_sum=q2,
            coulomb_const=ke_f,
        )

    real_target = 0.499 * tol_f
    slab_target = real_target / 3.0
    if (
        not math.isfinite(real_target)
        or real_target < _DBL_MIN
        or not math.isfinite(slab_target)
        or slab_target < _DBL_MIN
    ):
        raise ValueError("choose_ewald_params: tolerance underflowed normal binary64 float.")

    sqrt_pi = math.sqrt(_PI)
    q1_sq = q1 * q1
    if not math.isfinite(q1_sq) or q1_sq < _DBL_MIN:
        raise ValueError("choose_ewald_params: charge norm squared overflowed or underflowed binary64 float.")
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_WORK_PREC
        ctx.rounding = decimal.ROUND_FLOOR
        c_denom_lo = Decimal(2) * _SQRT_PI_LO_D * Decimal.from_float(rc_f)
        ctx.rounding = decimal.ROUND_CEILING
        q1_sq_hi_d = q1_d * q1_d
        q_diff_hi_d = q1_sq_hi_d - q2_lo_d
        q_pair_hi_d = Decimal("0.5") * q_diff_hi_d if q_diff_hi_d > 0 else Decimal(0)
        c_real_d = (Decimal.from_float(ke_f) / c_denom_lo) * (q_pair_hi_d + Decimal("3.6") * q1_sq_hi_d)
        c_real = float(c_real_d)
        if math.isfinite(c_real) and Decimal.from_float(c_real) < c_real_d:
            c_real = math.nextafter(c_real, math.inf)
    exp4 = math.exp(4.0)
    arg = (2.0 * c_real) / (0.998 * tol_f)
    a_val = max(exp4, arg)
    if not math.isfinite(a_val) or a_val <= 0.0:
        raise ValueError("choose_ewald_params: alpha overflowed binary64 float.")
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_WORK_PREC
        ctx.rounding = decimal.ROUND_CEILING
        exp4_hi_d = Decimal(4).exp() * _EXP_SAFETY_HI
        a_val_d = max(exp4_hi_d, Decimal.from_float(a_val))
        log_a_hi = max(Decimal(4), a_val_d.ln() * _EXP_SAFETY_HI)
        x_hi = log_a_hi.sqrt()
        alpha = _round_up_f64_from_decimal(x_hi / Decimal.from_float(rc_f), "alpha")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("choose_ewald_params: alpha overflowed binary64 float.")

    vol = lx * ly * lz
    if not math.isfinite(vol) or vol <= 0.0:
        raise ValueError("choose_ewald_params: box volume overflowed or underflowed binary64 float.")
    two_pi_over_vol = 2.0 * _PI / vol
    if not math.isfinite(two_pi_over_vol) or two_pi_over_vol <= 0.0:
        raise ValueError("choose_ewald_params: 2*pi/vol overflowed or underflowed binary64 float.")
    recip_prefactor = ke_f * two_pi_over_vol * q1 * q1
    if not math.isfinite(recip_prefactor) or recip_prefactor < _DBL_MIN:
        raise ValueError("choose_ewald_params: reciprocal prefactor overflowed or underflowed binary64 float.")

    lax = lx * alpha
    lay = ly * alpha
    laz = lz * alpha
    if (
        not math.isfinite(lax)
        or lax <= 0.0
        or not math.isfinite(lay)
        or lay <= 0.0
        or not math.isfinite(laz)
        or laz <= 0.0
    ):
        raise ValueError("choose_ewald_params: box * alpha overflowed or underflowed binary64 float.")
    inv_lax = _PI / lax
    inv_lay = _PI / lay
    inv_laz = _PI / laz
    cx = inv_lax * inv_lax
    cy = inv_lay * inv_lay
    cz = inv_laz * inv_laz
    if (
        not math.isfinite(cx)
        or cx <= 0.0
        or not math.isfinite(cy)
        or cy <= 0.0
        or not math.isfinite(cz)
        or cz <= 0.0
    ):
        raise ValueError(
            "choose_ewald_params: reciprocal Gaussian exponent overflowed or underflowed binary64 float."
        )
    sx = _gauss_sum_1d(cx)
    sy = _gauss_sum_1d(cy)
    sz = _gauss_sum_1d(cz)
    if (
        not math.isfinite(sx)
        or sx <= 0.0
        or not math.isfinite(sy)
        or sy <= 0.0
        or not math.isfinite(sz)
        or sz <= 0.0
    ):
        raise ValueError("choose_ewald_params: reciprocal Gaussian sum overflowed or underflowed binary64 float.")
    prod_yz = sy * sz
    prod_xz = sx * sz
    prod_xy = sx * sy
    if (
        not math.isfinite(prod_yz)
        or prod_yz <= 0.0
        or not math.isfinite(prod_xz)
        or prod_xz <= 0.0
        or not math.isfinite(prod_xy)
        or prod_xy <= 0.0
    ):
        raise ValueError("choose_ewald_params: reciprocal Gaussian product overflowed binary64 float.")
    real_denom = sqrt_pi * alpha * rc_f * rc_f
    if not math.isfinite(real_denom) or real_denom <= 0.0:
        raise ValueError(
            "choose_ewald_params: real-space bound denominator overflowed or underflowed binary64 float."
        )

    pref_hi_d, cx_lo_d, cy_lo_d, cz_lo_d, sx_hi_d, sy_hi_d, sz_hi_d = _decimal_recip_context(
        lx, ly, lz, ke_f, alpha, q1_d
    )
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_CERT_PREC
        ctx.rounding = decimal.ROUND_CEILING
        prod_yz_hi_d = sy_hi_d * sz_hi_d
        prod_xz_hi_d = sx_hi_d * sz_hi_d
        prod_xy_hi_d = sx_hi_d * sy_hi_d
        ctx.rounding = decimal.ROUND_FLOOR
        slab_target_d = (Decimal.from_float(tol_f) * Decimal(499)) / Decimal(3000)

    kx = _choose_k_axis_certified(lx, pref_hi_d, cx_lo_d, prod_yz_hi_d, slab_target_d)
    ky = _choose_k_axis_certified(ly, pref_hi_d, cy_lo_d, prod_xz_hi_d, slab_target_d)
    kz = _choose_k_axis_certified(lz, pref_hi_d, cz_lo_d, prod_xy_hi_d, slab_target_d)

    real_d = _decimal_upper_real_full_bound(lx, ly, lz, ke_f, alpha, rc_f, q1_d, q2_lo_d)
    slab_x_d = _decimal_upper_recip_slab_bound(pref_hi_d, lx, cx_lo_d, prod_yz_hi_d, kx)
    slab_y_d = _decimal_upper_recip_slab_bound(pref_hi_d, ly, cy_lo_d, prod_xz_hi_d, ky)
    slab_z_d = _decimal_upper_recip_slab_bound(pref_hi_d, lz, cz_lo_d, prod_xy_hi_d, kz)
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_CERT_PREC
        ctx.rounding = decimal.ROUND_CEILING
        half_tol_d = Decimal("0.5") * Decimal.from_float(tol_f)
        real_d = min(real_d, half_tol_d)
        recip_d = slab_x_d + slab_y_d + slab_z_d
    real_b = _round_up_f64_from_decimal(real_d, "real_bound")
    recip_b = _round_up_f64_from_decimal(recip_d, "recip_bound")
    with decimal.localcontext() as ctx:
        ctx.prec = _DEC_CERT_PREC
        ctx.rounding = decimal.ROUND_CEILING
        total_req_d = max(real_d + recip_d, Decimal.from_float(real_b) + Decimal.from_float(recip_b))
    total_b = _round_up_f64_from_decimal(total_req_d, "total_bound")
    if (
        not math.isfinite(real_b)
        or real_b < 0.0
        or not math.isfinite(recip_b)
        or recip_b <= 0.0
        or not math.isfinite(total_b)
        or total_b > tol_f
    ):
        raise ValueError(
            "choose_ewald_params: certified bound exceeded tol due to floating-point rounding/overflow."
        )
    return CertifiedEwaldParams(
        alpha=alpha,
        kmax=(kx, ky, kz),
        real_bound=real_b,
        recip_bound=recip_b,
        total_bound=total_b,
        tol=tol_f,
        rc=rc_f,
        q_abs_sum=q1,
        q_sq_sum=q2,
        coulomb_const=ke_f,
    )


def ewald_choose_parameters(
    box: BoxLike,
    rc: float,
    tol: float = 5e-4,
    *,
    certified: bool = False,
    charges: ArrayLike | None = None,
    q_abs_sum: float | None = None,
    q_sq_sum: float | None = None,
    coulomb_const: float | None = None,
) -> tuple[float, tuple[int, int, int]]:
    """Select Ewald `(alpha, kmax)` via OpenMM 8.6.1 heuristic or certified bounds."""
    is_certified = _validate_bool_flag(certified, "certified")
    if is_certified:
        res = choose_ewald_params(
            box,
            rc,
            tol=tol,
            charges=charges,
            q_abs_sum=q_abs_sum,
            q_sq_sum=q_sq_sum,
            coulomb_const=coulomb_const,
        )
        return res.alpha, res.kmax
    if any(v is not None for v in (charges, q_abs_sum, q_sq_sum, coulomb_const)):
        raise ValueError(
            "charges, q_abs_sum, q_sq_sum, and coulomb_const require certified=True."
        )
    lx, ly, lz = _validate_ewald_box(box)
    rc_f = _validate_pos_scalar(rc, "rc")
    min_l = min(lx, ly, lz)
    if rc_f > 0.5 * min_l:
        raise ValueError(f"rc must satisfy rc <= min(box)/2 ({0.5 * min_l}), got {rc_f}.")
    if isinstance(tol, (bool, np.bool_)):
        raise TypeError("tol must be a real number, not bool.")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f >= 0.5:
        raise ValueError(f"tol must be finite and satisfy 0 < tol < 0.5, got {tol!r}.")

    alpha = math.sqrt(-math.log(2.0 * tol_f)) / rc_f
    kmax_out: list[int] = []
    for length in (lx, ly, lz):
        la = length * alpha
        k_peak = la / (math.sqrt(2.0) * _PI)
        peak_err = 0.05 * math.sqrt(la) * k_peak * math.exp(-((k_peak * _PI) / la) ** 2)
        if peak_err < tol_f:
            kgrid = 1
        else:
            k = max(1, math.ceil(k_peak))
            while 0.05 * math.sqrt(la) * k * math.exp(-((k * _PI) / la) ** 2) >= tol_f:
                k += 1
            kgrid = k
        if kgrid % 2 == 0:
            kgrid += 1
        kmax_out.append(kgrid - 1)
    return alpha, (kmax_out[0], kmax_out[1], kmax_out[2])


@dataclass(frozen=True)
class EwaldParams:
    """Validated periodic Ewald electrostatics parameters."""

    box: tuple[float, float, float]
    alpha: float
    rc: float
    kmax: tuple[int, int, int] | None = None
    k_mode: Literal["box", "sphere"] = "box"
    n_sq_max: int | None = None
    coulomb_const: float = COULOMB_CONST
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE
    exc_pbc: bool = False
    include_background: bool = True
    include_dipole: bool = False
    epsilon_surf: float = 1.0

    def __post_init__(self) -> None:
        valid_box = _validate_ewald_box(self.box)
        valid_alpha = _validate_pos_scalar(self.alpha, "alpha")
        valid_rc = _validate_pos_scalar(self.rc, "rc")
        min_l = min(valid_box)
        if valid_rc > 0.5 * min_l:
            raise ValueError(
                f"rc must satisfy rc <= min(box)/2 ({0.5 * min_l}), got {valid_rc}."
            )

        if not isinstance(self.k_mode, str):
            raise TypeError(f"k_mode must be a str, not {type(self.k_mode).__name__}.")
        if self.k_mode not in ("box", "sphere"):
            raise ValueError(f"k_mode must be 'box' or 'sphere', got {self.k_mode!r}.")

        if self.kmax is not None:
            _check_sequence_container(self.kmax, "kmax")
            if isinstance(self.kmax, np.ndarray):
                if self.kmax.dtype == np.bool_:
                    raise TypeError("kmax must contain integers, not bool.")
                if self.kmax.ndim != 1:
                    raise ValueError(f"kmax must have length 3, got shape {self.kmax.shape}.")
            kx_r, ky_r, kz_r = _unpack_entry(self.kmax, 3, "kmax")
            kx = _to_index(kx_r, "kmax")
            ky = _to_index(ky_r, "kmax")
            kz = _to_index(kz_r, "kmax")
            if kx < 0 or ky < 0 or kz < 0:
                raise ValueError(f"kmax entries must be >= 0, got {(kx, ky, kz)}.")
            valid_kmax: tuple[int, int, int] | None = (kx, ky, kz)
        else:
            if self.k_mode == "box":
                raise ValueError("kmax is required when k_mode='box'.")
            valid_kmax = None

        if self.n_sq_max is not None:
            valid_nsq: int | None = _to_index(self.n_sq_max, "n_sq_max")
            if valid_nsq < 0:
                raise ValueError(f"n_sq_max must be >= 0, got {valid_nsq}.")
        else:
            if self.k_mode == "sphere" and valid_kmax is None:
                raise ValueError("k_mode='sphere' requires either n_sq_max or kmax.")
            valid_nsq = None

        if valid_kmax is None:
            valid_kmax = (0, 0, 0)

        valid_ke = _validate_pos_scalar(self.coulomb_const, "coulomb_const")
        valid_s14 = _validate_finite_scalar(self.coulomb14_scale, "coulomb14_scale")
        valid_exc_pbc = _validate_bool_flag(self.exc_pbc, "exc_pbc")
        valid_bg = _validate_bool_flag(self.include_background, "include_background")
        valid_dip = _validate_bool_flag(self.include_dipole, "include_dipole")
        valid_eps = _validate_pos_scalar(self.epsilon_surf, "epsilon_surf")

        object.__setattr__(self, "box", valid_box)
        object.__setattr__(self, "alpha", valid_alpha)
        object.__setattr__(self, "rc", valid_rc)
        object.__setattr__(self, "kmax", valid_kmax)
        object.__setattr__(self, "n_sq_max", valid_nsq)
        object.__setattr__(self, "coulomb_const", valid_ke)
        object.__setattr__(self, "coulomb14_scale", valid_s14)
        object.__setattr__(self, "exc_pbc", valid_exc_pbc)
        object.__setattr__(self, "include_background", valid_bg)
        object.__setattr__(self, "include_dipole", valid_dip)
        object.__setattr__(self, "epsilon_surf", valid_eps)

    @property
    def resolved_n_sq_max(self) -> int:
        if self.k_mode == "box":
            return 0
        if self.n_sq_max is not None:
            return self.n_sq_max
        assert self.kmax is not None
        return self.kmax[0] * self.kmax[0] + 1

    @classmethod
    def from_tolerance(
        cls,
        box: BoxLike,
        rc: float,
        tol: float = 5e-4,
        *,
        certified: bool = False,
        charges: ArrayLike | None = None,
        q_abs_sum: float | None = None,
        q_sq_sum: float | None = None,
        **kwargs: Any,
    ) -> Self:
        is_certified = _validate_bool_flag(certified, "certified")
        if is_certified:
            coulomb_const = kwargs.get("coulomb_const")
            alpha, kmax = ewald_choose_parameters(
                box,
                rc,
                tol=tol,
                certified=True,
                charges=charges,
                q_abs_sum=q_abs_sum,
                q_sq_sum=q_sq_sum,
                coulomb_const=coulomb_const,
            )
        else:
            alpha, kmax = ewald_choose_parameters(
                box,
                rc,
                tol=tol,
                certified=False,
                charges=charges,
                q_abs_sum=q_abs_sum,
                q_sq_sum=q_sq_sum,
            )
        return cls(box=box, alpha=alpha, rc=rc, kmax=kmax, **kwargs)


@dataclass(frozen=True)
class EwaldResult:
    """Result of an Ewald potential energy and force evaluation."""

    energy: float
    terms: dict[str, float]
    forces: np.ndarray

    def __repr__(self) -> str:
        return (
            f"EwaldResult(energy={self.energy:.6g}, terms={list(self.terms)}, "
            f"forces=array(shape={self.forces.shape}, dtype={self.forces.dtype}))"
        )


@dataclass(frozen=True)
class EwaldKernels:
    """Factory-specialized Warp Ewald kernels for one scalar precision."""

    real_naive_kernel: Any
    real_cell_kernel: Any
    real_naive_energy_kernel: Any
    real_cell_energy_kernel: Any
    recip_cs_kernel: Any
    recip_forces_kernel: Any
    exc_kernel: Any
    exc_det_kernel: Any
    gather_exc_forces_kernel: Any
    exc_energy_kernel: Any
    dipole_sum_kernel: Any
    dipole_force_kernel: Any
    sum_terms_kernel: Any


@lru_cache(maxsize=8)
def make_ewald_kernels(
    scalar_t: Any,
    vec_t: Any,
    suffix: str,
) -> EwaldKernels:
    """Compile paired `f32`/`f64` Ewald analytical and `wp.Tape` AD kernels."""
    pbc = get_pbc_kernels(suffix)
    min_image_vec3 = pbc.min_image_vec3
    mod = f"atoms_ewald_{suffix}"
    if suffix == "f64":
        # Match unfused IEEE-754 rounding in Lean/CPU without FMA contraction drift.
        wp.set_module_options({"fuse_fp": False}, module=mod)

    two_over_sqrt_pi = scalar_t(_TWO_OVER_SQRT_PI)
    four_over_three_sqrt_pi = scalar_t(_FOUR_OVER_THREE_SQRT_PI)
    c_e1 = scalar_t(-1.0 / 3.0)
    c_e2 = scalar_t(0.1)
    c_e3 = scalar_t(-1.0 / 42.0)
    c_e4 = scalar_t(1.0 / 216.0)
    c_f1 = scalar_t(-0.6)
    c_f2 = scalar_t(3.0 / 14.0)
    c_f3 = scalar_t(-1.0 / 18.0)
    c_f4 = scalar_t(1.0 / 88.0)

    @wp.func
    def safe_scale_vec(s: scalar_t, v: vec_t) -> vec_t:
        if wp.isfinite(s):
            return s * v
        vx = s * v[0] if v[0] != scalar_t(0.0) else scalar_t(0.0)
        vy = s * v[1] if v[1] != scalar_t(0.0) else scalar_t(0.0)
        vz = s * v[2] if v[2] != scalar_t(0.0) else scalar_t(0.0)
        return vec_t(vx, vy, vz)

    @wp.func(module=mod)
    def safe_inv_norm(d: vec_t) -> scalar_t:
        m = wp.max(wp.max(wp.abs(d[0]), wp.abs(d[1])), wp.abs(d[2]))
        if m <= scalar_t(0.0):
            return scalar_t(0.0)
        inv_m = scalar_t(1.0) / m
        if not wp.isfinite(inv_m):
            return scalar_t(0.0)
        ds = inv_m * d
        r_scaled = wp.sqrt(wp.dot(ds, ds))
        return inv_m / r_scaled

    # Custom adjoint avoids r^(-3) overflow and component-max/abs(0) artifacts in wp.Tape.
    @wp.func_grad(safe_inv_norm)
    def safe_inv_norm_grad(d: vec_t, adj_ret: scalar_t):
        if adj_ret != scalar_t(0.0):
            m = wp.max(wp.max(wp.abs(d[0]), wp.abs(d[1])), wp.abs(d[2]))
            if m > scalar_t(0.0):
                inv_m = scalar_t(1.0) / m
                if wp.isfinite(inv_m):
                    ds = inv_m * d
                    r_scaled = wp.sqrt(wp.dot(ds, ds))
                    u = (scalar_t(1.0) / r_scaled) * ds
                    inv_r = inv_m / r_scaled
                    wp.adjoint[d] += safe_scale_vec((-adj_ret * inv_r) * inv_r, u)

    @wp.func(module=mod)
    def safe_real_pair_energy(
        d: vec_t,
        kq: scalar_t,
        alpha: scalar_t,
        rc2: scalar_t,
    ) -> scalar_t:
        r2 = wp.dot(d, d)
        if r2 > scalar_t(0.0) and r2 < rc2:
            r = wp.sqrt(r2)
            if r > scalar_t(0.0):
                return kq * wp.erfc(alpha * r) / r
        return scalar_t(0.0)

    # Custom adjoint evaluates -dU/dr / r^2 * u directly to avoid 1/r^3 overflow and 0*Inf=NaN.
    @wp.func_grad(safe_real_pair_energy)
    def safe_real_pair_energy_grad(
        d: vec_t,
        kq: scalar_t,
        alpha: scalar_t,
        rc2: scalar_t,
        adj_ret: scalar_t,
    ):
        if adj_ret != scalar_t(0.0):
            r2 = wp.dot(d, d)
            if r2 > scalar_t(0.0) and r2 < rc2:
                r = wp.sqrt(r2)
                if r > scalar_t(0.0):
                    inv_r = scalar_t(1.0) / r
                    u = inv_r * d
                    ar = alpha * r
                    erfc_v = wp.erfc(ar)
                    f_over_r = (
                        (-adj_ret * kq * (erfc_v + two_over_sqrt_pi * ar * wp.exp(-ar * ar)))
                        * inv_r
                    ) * inv_r
                    wp.adjoint[d] += safe_scale_vec(f_over_r, u)

    # No while/continue inside @wp.func so wp.Tape backward replay remains valid.
    @wp.func
    def is_excluded(
        nbrs: wp.array(dtype=wp.int32),
        s0: wp.int32,
        s1: wp.int32,
        target: wp.int32,
    ) -> wp.int32:
        res = wp.int32(0)
        for k in range(s0, s1):
            if nbrs[k] == target:
                res = wp.int32(1)
        return res

    @wp.kernel(module=mod)
    def real_naive_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        skip_starts: wp.array(dtype=wp.int32),
        skip_ends: wp.array(dtype=wp.int32),
        skip_neighbors: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        e_real_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        rc2: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        compute_energy: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        qi = charges[i]
        if qi == scalar_t(0.0):
            forces[i] = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            if compute_energy != 0:
                e_real_buf[i] = scalar_t(0.0)
            return
        ri = pos[i]
        s_ptr = skip_starts[i]
        s_end = skip_ends[i]
        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        e_acc = scalar_t(0.0)
        for j in range(n_atoms):
            while s_ptr < s_end and skip_neighbors[s_ptr] < j:
                s_ptr = s_ptr + 1
            if s_ptr < s_end and skip_neighbors[s_ptr] == j:
                s_ptr = s_ptr + 1
                continue
            if j == i:
                continue
            qj = charges[j]
            if qj == scalar_t(0.0):
                continue
            d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if r2 > scalar_t(0.0) and r2 < rc2:
                r = wp.sqrt(r2)
                if r > scalar_t(0.0):
                    inv_r = scalar_t(1.0) / r
                    u = inv_r * d
                    ar = alpha * r
                    erfc_v = wp.erfc(ar)
                    kq = ke * (qi * qj)
                    f_over_r = (
                        (-kq * (erfc_v + two_over_sqrt_pi * ar * wp.exp(-ar * ar))) * inv_r
                    ) * inv_r
                    fi = fi + safe_scale_vec(f_over_r, u)
                    if compute_energy != 0 and j > i:
                        e_acc = e_acc + kq * erfc_v * inv_r
        forces[i] = fi
        if compute_energy != 0:
            e_real_buf[i] = e_acc

    @wp.kernel(module=mod)
    def real_cell_kernel(
        sorted_pos: wp.array(dtype=vec_t),
        sorted_keys: wp.array(dtype=wp.int32),
        sorted_vals: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        charges: wp.array(dtype=scalar_t),
        skip_starts: wp.array(dtype=wp.int32),
        skip_ends: wp.array(dtype=wp.int32),
        skip_neighbors: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        e_real_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        rc2: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        compute_energy: wp.int32,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        orig_i = sorted_vals[tid]
        qi = charges[orig_i]
        if qi == scalar_t(0.0):
            forces[orig_i] = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            if compute_energy != 0:
                e_real_buf[orig_i] = scalar_t(0.0)
            return
        ri = sorted_pos[tid]
        s0 = skip_starts[orig_i]
        s1 = skip_ends[orig_i]
        c = sorted_keys[tid]
        cz = c % nz
        cy = (c // nz) % ny
        cx = c // (ny * nz)

        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        e_acc = scalar_t(0.0)
        for ox in range(-1, 2):
            ncx = cx + ox
            if ncx < 0:
                ncx = ncx + nx
            elif ncx >= nx:
                ncx = ncx - nx
            for oy in range(-1, 2):
                ncy = cy + oy
                if ncy < 0:
                    ncy = ncy + ny
                elif ncy >= ny:
                    ncy = ncy - ny
                for oz in range(-1, 2):
                    ncz = cz + oz
                    if ncz < 0:
                        ncz = ncz + nz
                    elif ncz >= nz:
                        ncz = ncz - nz
                    nc = (ncx * ny + ncy) * nz + ncz
                    start = cell_starts[nc]
                    end = cell_ends[nc]
                    for tjd in range(start, end):
                        if tjd != tid:
                            orig_j = sorted_vals[tjd]
                            if is_excluded(skip_neighbors, s0, s1, orig_j) == 0:
                                qj = charges[orig_j]
                                if qj != scalar_t(0.0):
                                    d = min_image_vec3(
                                        sorted_pos[tjd] - ri,
                                        lx,
                                        ly,
                                        lz,
                                        inv_lx,
                                        inv_ly,
                                        inv_lz,
                                    )
                                    r2 = wp.dot(d, d)
                                    if r2 > scalar_t(0.0) and r2 < rc2:
                                        r = wp.sqrt(r2)
                                        if r > scalar_t(0.0):
                                            inv_r = scalar_t(1.0) / r
                                            u = inv_r * d
                                            ar = alpha * r
                                            erfc_v = wp.erfc(ar)
                                            kq = ke * (qi * qj)
                                            f_over_r = (
                                                (
                                                    -kq
                                                    * (
                                                        erfc_v
                                                        + two_over_sqrt_pi * ar * wp.exp(-ar * ar)
                                                    )
                                                )
                                                * inv_r
                                            ) * inv_r
                                            fi = fi + safe_scale_vec(f_over_r, u)
                                            if compute_energy != 0:
                                                e_acc = e_acc + kq * erfc_v * inv_r
        forces[orig_i] = fi
        if compute_energy != 0:
            e_real_buf[orig_i] = scalar_t(0.5) * e_acc

    @wp.kernel(module=mod)
    def real_naive_energy_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        skip_starts: wp.array(dtype=wp.int32),
        skip_ends: wp.array(dtype=wp.int32),
        skip_neighbors: wp.array(dtype=wp.int32),
        e_real_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        rc2: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        qi = charges[i]
        if qi == scalar_t(0.0):
            e_real_buf[i] = scalar_t(0.0)
            return
        ri = pos[i]
        s0 = skip_starts[i]
        s1 = skip_ends[i]
        e_acc = scalar_t(0.0)
        for j in range(i + 1, n_atoms):
            if is_excluded(skip_neighbors, s0, s1, j) == 0:
                qj = charges[j]
                if qj != scalar_t(0.0):
                    d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
                    e_acc = e_acc + safe_real_pair_energy(d, ke * (qi * qj), alpha, rc2)
        e_real_buf[i] = e_acc

    @wp.kernel(module=mod)
    def real_cell_energy_kernel(
        sorted_pos: wp.array(dtype=vec_t),
        sorted_keys: wp.array(dtype=wp.int32),
        sorted_vals: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        charges: wp.array(dtype=scalar_t),
        skip_starts: wp.array(dtype=wp.int32),
        skip_ends: wp.array(dtype=wp.int32),
        skip_neighbors: wp.array(dtype=wp.int32),
        e_real_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        rc2: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        orig_i = sorted_vals[tid]
        qi = charges[orig_i]
        if qi == scalar_t(0.0):
            e_real_buf[tid] = scalar_t(0.0)
            return
        ri = sorted_pos[tid]
        s0 = skip_starts[orig_i]
        s1 = skip_ends[orig_i]
        c = sorted_keys[tid]
        cz = c % nz
        cy = (c // nz) % ny
        cx = c // (ny * nz)

        e_acc = scalar_t(0.0)
        for ox in range(-1, 2):
            ncx = cx + ox
            if ncx < 0:
                ncx = ncx + nx
            elif ncx >= nx:
                ncx = ncx - nx
            for oy in range(-1, 2):
                ncy = cy + oy
                if ncy < 0:
                    ncy = ncy + ny
                elif ncy >= ny:
                    ncy = ncy - ny
                for oz in range(-1, 2):
                    ncz = cz + oz
                    if ncz < 0:
                        ncz = ncz + nz
                    elif ncz >= nz:
                        ncz = ncz - nz
                    nc = (ncx * ny + ncy) * nz + ncz
                    start = cell_starts[nc]
                    end = cell_ends[nc]
                    for tjd in range(start, end):
                        if tjd != tid:
                            orig_j = sorted_vals[tjd]
                            if is_excluded(skip_neighbors, s0, s1, orig_j) == 0:
                                qj = charges[orig_j]
                                if qj != scalar_t(0.0):
                                    d = min_image_vec3(
                                        sorted_pos[tjd] - ri,
                                        lx,
                                        ly,
                                        lz,
                                        inv_lx,
                                        inv_ly,
                                        inv_lz,
                                    )
                                    e_acc = e_acc + safe_real_pair_energy(
                                        d, ke * (qi * qj), alpha, rc2
                                    )
        e_real_buf[tid] = scalar_t(0.5) * e_acc

    # Two-pass reciprocal k-space: pass 1 writes ck/sk per k-vector so wp.Tape
    # differentiates through linear sums cleanly before squaring in sum_terms_kernel.
    @wp.kernel(module=mod)
    def recip_cs_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        kvecs: wp.array(dtype=vec_t),
        ck_buf: wp.array(dtype=scalar_t),
        sk_buf: wp.array(dtype=scalar_t),
        n_atoms: wp.int32,
        n_k: wp.int32,
    ):
        kid = wp.tid()
        if kid >= n_k:
            return
        kv = kvecs[kid]
        ck = scalar_t(0.0)
        sk = scalar_t(0.0)
        for i in range(n_atoms):
            qi = charges[i]
            if qi != scalar_t(0.0):
                phase = wp.dot(kv, pos[i])
                ck = ck + qi * wp.cos(phase)
                sk = sk + qi * wp.sin(phase)
        ck_buf[kid] = ck
        sk_buf[kid] = sk

    @wp.kernel(module=mod)
    def recip_forces_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        kvecs: wp.array(dtype=vec_t),
        kweights: wp.array(dtype=scalar_t),
        ck_buf: wp.array(dtype=scalar_t),
        sk_buf: wp.array(dtype=scalar_t),
        forces: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
        n_k: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        qi = charges[i]
        if qi == scalar_t(0.0):
            return
        ri = pos[i]
        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        for kid in range(n_k):
            kv = kvecs[kid]
            phase = wp.dot(kv, ri)
            coeff = (
                scalar_t(2.0)
                * kweights[kid]
                * qi
                * (wp.sin(phase) * ck_buf[kid] - wp.cos(phase) * sk_buf[kid])
            )
            fi = fi + coeff * kv
        forces[i] = forces[i] + fi

    @wp.func
    def exc_pair_energy_forces(
        d: vec_t,
        qij: scalar_t,
        qp: scalar_t,
        ke: scalar_t,
        alpha: scalar_t,
        thresh_sq_over_a2: scalar_t,
    ) -> tuple[scalar_t, vec_t]:
        if qij == scalar_t(0.0) and qp == scalar_t(0.0):
            return scalar_t(0.0), vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        r2 = wp.dot(d, d)
        if r2 < thresh_sq_over_a2 or r2 == scalar_t(0.0):
            # Taylor branch avoids r -> 0 cancellation and 0 * Inf in sqrt.
            u2 = (alpha * alpha) * r2
            erf_over_r = (
                two_over_sqrt_pi
                * alpha
                * (
                    scalar_t(1.0)
                    + u2 * (c_e1 + u2 * (c_e2 + u2 * (c_e3 + u2 * c_e4)))
                )
            )
            erf_minus_deriv_over_r3 = (
                four_over_three_sqrt_pi
                * (alpha * alpha * alpha)
                * (
                    scalar_t(1.0)
                    + u2 * (c_f1 + u2 * (c_f2 + u2 * (c_f3 + u2 * c_f4)))
                )
            )
            fij = (ke * qij * erf_minus_deriv_over_r3) * d
            if qp == scalar_t(0.0):
                e_term = -ke * qij * erf_over_r
            else:
                m = wp.max(wp.max(wp.abs(d[0]), wp.abs(d[1])), wp.abs(d[2]))
                if m > scalar_t(0.0):
                    inv_m = scalar_t(1.0) / m
                    if wp.isfinite(inv_m):
                        ds = inv_m * d
                        r_scaled = wp.sqrt(wp.dot(ds, ds))
                        inv_r = inv_m / r_scaled
                        u = (scalar_t(1.0) / r_scaled) * ds
                        e_term = ke * (qp * inv_r - qij * erf_over_r)
                        fij = fij + safe_scale_vec((-ke * qp * inv_r) * inv_r, u)
                    else:
                        e_term = scalar_t(0.0)
                else:
                    e_term = scalar_t(0.0)
            return e_term, fij
        r = wp.sqrt(r2)
        inv_r = scalar_t(1.0) / r
        u = inv_r * d
        ar = alpha * r
        erf_v = wp.erf(ar)
        e_term = ke * (qp - qij * erf_v) * inv_r
        erf_minus_deriv = erf_v - two_over_sqrt_pi * ar * wp.exp(-ar * ar)
        f_smooth = safe_scale_vec(((ke * qij * erf_minus_deriv) * inv_r) * inv_r, u)
        if qp != scalar_t(0.0):
            f_sing = safe_scale_vec(((-ke * qp * inv_r) * inv_r), u)
            return e_term, f_smooth + f_sing
        return e_term, f_smooth

    @wp.kernel(module=mod)
    def exc_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        exc_i: wp.array(dtype=wp.int32),
        exc_j: wp.array(dtype=wp.int32),
        exc_qp: wp.array(dtype=scalar_t),
        forces: wp.array(dtype=vec_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        thresh_sq_over_a2: scalar_t,
        exc_pbc: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        compute_energy: wp.int32,
        n_exc: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_exc:
            return
        i = exc_i[tid]
        j = exc_j[tid]
        qij = charges[i] * charges[j]
        qp = exc_qp[tid]
        d = pos[j] - pos[i]
        if exc_pbc != 0:
            d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        e_term, fij = exc_pair_energy_forces(d, qij, qp, ke, alpha, thresh_sq_over_a2)
        wp.atomic_add(forces, i, fij)
        wp.atomic_add(forces, j, -fij)
        if compute_energy != 0:
            e_exc_buf[tid] = e_term

    @wp.kernel(module=mod)
    def exc_det_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        exc_i: wp.array(dtype=wp.int32),
        exc_j: wp.array(dtype=wp.int32),
        exc_qp: wp.array(dtype=scalar_t),
        exc_slot_forces: wp.array(dtype=vec_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        thresh_sq_over_a2: scalar_t,
        exc_pbc: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        compute_energy: wp.int32,
        n_exc: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_exc:
            return
        i = exc_i[tid]
        j = exc_j[tid]
        qij = charges[i] * charges[j]
        qp = exc_qp[tid]
        d = pos[j] - pos[i]
        if exc_pbc != 0:
            d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        e_term, fij = exc_pair_energy_forces(d, qij, qp, ke, alpha, thresh_sq_over_a2)
        exc_slot_forces[2 * tid] = fij
        exc_slot_forces[2 * tid + 1] = -fij
        if compute_energy != 0:
            e_exc_buf[tid] = e_term

    @wp.kernel(module=mod)
    def gather_exc_forces_kernel(
        exc_csr_starts: wp.array(dtype=wp.int32),
        exc_csr_ends: wp.array(dtype=wp.int32),
        exc_csr_slots: wp.array(dtype=wp.int32),
        exc_slot_forces: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        s0 = exc_csr_starts[i]
        s1 = exc_csr_ends[i]
        if s0 == s1:
            return
        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        for p in range(s0, s1):
            fi = fi + exc_slot_forces[exc_csr_slots[p]]
        forces[i] = forces[i] + fi

    @wp.kernel(module=mod)
    def exc_energy_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        exc_i: wp.array(dtype=wp.int32),
        exc_j: wp.array(dtype=wp.int32),
        exc_qp: wp.array(dtype=scalar_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        thresh_sq_over_a2: scalar_t,
        exc_pbc: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_exc: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_exc:
            return
        i = exc_i[tid]
        j = exc_j[tid]
        qij = charges[i] * charges[j]
        qp = exc_qp[tid]
        if qij == scalar_t(0.0) and qp == scalar_t(0.0):
            e_exc_buf[tid] = scalar_t(0.0)
            return
        d = pos[j] - pos[i]
        if exc_pbc != 0:
            d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        r2 = wp.dot(d, d)
        if r2 < thresh_sq_over_a2 or r2 == scalar_t(0.0):
            # Pure polynomial in u2 when qp == 0 avoids wp.sqrt(0) -> 0 * Inf = NaN in AD.
            u2 = (alpha * alpha) * r2
            erf_over_r = (
                two_over_sqrt_pi
                * alpha
                * (
                    scalar_t(1.0)
                    + u2 * (c_e1 + u2 * (c_e2 + u2 * (c_e3 + u2 * c_e4)))
                )
            )
            if qp == scalar_t(0.0):
                e_exc_buf[tid] = -ke * qij * erf_over_r
            else:
                inv_r = safe_inv_norm(d)
                if inv_r > scalar_t(0.0):
                    e_exc_buf[tid] = ke * (qp * inv_r - qij * erf_over_r)
                else:
                    e_exc_buf[tid] = scalar_t(0.0)
        else:
            r = wp.sqrt(r2)
            e_exc_buf[tid] = ke * (qp - qij * wp.erf(alpha * r)) / r

    @wp.kernel(module=mod)
    def dipole_sum_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        dipole_buf: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid != 0:
            return
        dip = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        for i in range(n_atoms):
            dip = dip + charges[i] * pos[i]
        dipole_buf[0] = dip

    @wp.kernel(module=mod)
    def dipole_force_kernel(
        charges: wp.array(dtype=scalar_t),
        dipole_buf: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        dip_pref: scalar_t,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        dip = dipole_buf[0]
        forces[i] = forces[i] + (-scalar_t(2.0) * dip_pref * charges[i]) * dip

    # Accumulate in wp.float64 so f32 avoids O(N) cancellation drift across U_self + U_excl.
    @wp.kernel(module=mod)
    def sum_terms_kernel(
        e_real_buf: wp.array(dtype=scalar_t),
        ck_buf: wp.array(dtype=scalar_t),
        sk_buf: wp.array(dtype=scalar_t),
        kweights: wp.array(dtype=scalar_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        dipole_buf: wp.array(dtype=vec_t),
        term_energies: wp.array(dtype=scalar_t),
        energy: wp.array(dtype=scalar_t),
        e_self_f64: wp.float64,
        e_bg_f64: wp.float64,
        dip_pref_f64: wp.float64,
        include_dipole: wp.int32,
        n_atoms: wp.int32,
        n_k: wp.int32,
        n_exc: wp.int32,
        write_terms: wp.int32,
        write_total_energy: wp.int32,
    ):
        tid = wp.tid()
        if tid != 0:
            return
        er = wp.float64(0.0)
        for i in range(n_atoms):
            er = er + wp.float64(e_real_buf[i])
        ek = wp.float64(0.0)
        for k in range(n_k):
            ck = wp.float64(ck_buf[k])
            sk = wp.float64(sk_buf[k])
            ek = ek + wp.float64(kweights[k]) * (ck * ck + sk * sk)
        ee = wp.float64(0.0)
        for m in range(n_exc):
            ee = ee + wp.float64(e_exc_buf[m])
        ed = wp.float64(0.0)
        if include_dipole != 0:
            dip = dipole_buf[0]
            dx = wp.float64(dip[0])
            dy = wp.float64(dip[1])
            dz = wp.float64(dip[2])
            ed = dip_pref_f64 * (dx * dx + dy * dy + dz * dz)
        if write_terms != 0:
            term_energies[0] = scalar_t(er)
            term_energies[1] = scalar_t(ek)
            term_energies[2] = scalar_t(e_self_f64)
            term_energies[3] = scalar_t(e_bg_f64)
            term_energies[4] = scalar_t(ee)
            term_energies[5] = scalar_t(ed)
        if write_total_energy != 0:
            energy[0] = scalar_t(er + ek + e_self_f64 + e_bg_f64 + ee + ed)

    return EwaldKernels(
        real_naive_kernel=real_naive_kernel,
        real_cell_kernel=real_cell_kernel,
        real_naive_energy_kernel=real_naive_energy_kernel,
        real_cell_energy_kernel=real_cell_energy_kernel,
        recip_cs_kernel=recip_cs_kernel,
        recip_forces_kernel=recip_forces_kernel,
        exc_kernel=exc_kernel,
        exc_det_kernel=exc_det_kernel,
        gather_exc_forces_kernel=gather_exc_forces_kernel,
        exc_energy_kernel=exc_energy_kernel,
        dipole_sum_kernel=dipole_sum_kernel,
        dipole_force_kernel=dipole_force_kernel,
        sum_terms_kernel=sum_terms_kernel,
    )


def get_ewald_kernels(dtype: DTypeLike = np.float64) -> EwaldKernels:
    """Return cached typed Ewald kernels for `dtype`."""
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return make_ewald_kernels(scalar_t, vec_t, suffix)


def _build_half_k_vectors(params: EwaldParams) -> tuple[np.ndarray, np.ndarray]:
    """Build symmetric half-space `K_+` wavevectors and weights in `float64`."""
    lx, ly, lz = params.box
    vol = lx * ly * lz
    two_pi = 2.0 * _PI
    inv_lx = two_pi / lx
    inv_ly = two_pi / ly
    inv_lz = two_pi / lz
    inv_4a2 = 1.0 / (4.0 * params.alpha * params.alpha)

    if params.k_mode == "box":
        assert params.kmax is not None
        bx, by, bz = params.kmax
        nsq_max = 0
    else:
        nsq_max = params.resolved_n_sq_max
        m = math.isqrt(nsq_max)
        bx, by, bz = m, m, m

    nx_arr = np.arange(0, bx + 1, dtype=np.int64)
    ny_arr = np.arange(-by, by + 1, dtype=np.int64)
    nz_arr = np.arange(-bz, bz + 1, dtype=np.int64)
    gx, gy, gz = np.meshgrid(nx_arr, ny_arr, nz_arr, indexing="ij")
    mask = (gx > 0) | ((gx == 0) & ((gy > 0) | ((gy == 0) & (gz > 0))))
    if params.k_mode == "sphere":
        mask &= (gx * gx + gy * gy + gz * gz) <= nsq_max

    nx_v = gx[mask].astype(np.float64)
    ny_v = gy[mask].astype(np.float64)
    nz_v = gz[mask].astype(np.float64)
    if nx_v.size == 0:
        return np.empty((0, 3), dtype=np.float64), np.empty(0, dtype=np.float64)

    kx = nx_v * inv_lx
    ky = ny_v * inv_ly
    kz = nz_v * inv_lz
    kvecs = np.ascontiguousarray(np.stack((kx, ky, kz), axis=1))
    k2 = kx * kx + ky * ky + kz * kz
    kweights = params.coulomb_const * (4.0 * _PI / vol) * np.exp(-k2 * inv_4a2) / k2
    return kvecs, np.ascontiguousarray(kweights)


@dataclass
class EwaldBuffers:
    """Preallocated GPU/CPU workspace for zero-allocation and CUDA-graph Ewald evaluation."""

    n_atoms: int
    n_exceptions: int
    n_k: int
    dtype: np.dtype[Any]
    scalar_t: Any
    vec_t: Any
    device: str
    requires_grad: bool
    params: EwaldParams
    e_self: float
    e_bg: float
    dip_pref: float
    charges: wp.array
    skip_starts: wp.array
    skip_ends: wp.array
    skip_neighbors: wp.array
    exc_i: wp.array
    exc_j: wp.array
    exc_qp: wp.array
    kvecs: wp.array
    kweights: wp.array
    ck_buf: wp.array
    sk_buf: wp.array
    e_real_buf: wp.array
    e_exc_buf: wp.array
    dipole_buf: wp.array
    forces: wp.array
    energy: wp.array
    term_energies: wp.array
    grid: CellGrid | None = None
    cell_buffers: CellListBuffers | None = None
    exc_csr_starts: wp.array | None = None
    exc_csr_ends: wp.array | None = None
    exc_csr_slots: wp.array | None = None
    exc_slot_forces: wp.array | None = None
    _charges_ref: np.ndarray | None = None
    _exc_i_ref: np.ndarray | None = None
    _exc_j_ref: np.ndarray | None = None
    _exc_qp_ref: np.ndarray | None = None

    @classmethod
    def from_system(
        cls,
        charges: ArrayLike,
        box: BoxLike | None = None,
        alpha: float | None = None,
        rc: float | None = None,
        kmax: Sequence[int] | None = None,
        *,
        exclusions: Sequence[Sequence[int]] | np.ndarray | None = (),
        pairs14: Sequence[Sequence[int]] | np.ndarray | None = (),
        coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
        coulomb_const: float = COULOMB_CONST,
        k_mode: str = "box",
        n_sq_max: int | None = None,
        exc_pbc: bool = False,
        include_background: bool = True,
        include_dipole: bool = False,
        epsilon_surf: float = 1.0,
        params: EwaldParams | None = None,
        dtype: DTypeLike = np.float64,
        device: str = "cpu",
        requires_grad: bool = False,
        deterministic_exceptions: bool | None = None,
    ) -> Self:
        wp.init()
        np_dtype, scalar_t, vec_t, suffix = resolve_dtype(dtype)
        if not isinstance(device, str):
            raise TypeError(f"device must be a str, not {type(device).__name__}.")
        dev = str(wp.get_device(device))
        req_grad = _validate_bool_flag(requires_grad, "requires_grad")
        det_exc = (
            (suffix == "f64")
            if deterministic_exceptions is None
            else _validate_bool_flag(deterministic_exceptions, "deterministic_exceptions")
        )

        if params is None:
            if alpha is None:
                raise ValueError("alpha is required when params is None.")
            if rc is None:
                raise ValueError("rc is required when params is None.")
            resolved_params = EwaldParams(
                box=box,  # type: ignore[arg-type]
                alpha=alpha,
                rc=rc,
                kmax=kmax,  # type: ignore[arg-type]
                k_mode=k_mode,  # type: ignore[arg-type]
                n_sq_max=n_sq_max,
                coulomb_const=coulomb_const,
                coulomb14_scale=coulomb14_scale,
                exc_pbc=exc_pbc,
                include_background=include_background,
                include_dipole=include_dipole,
                epsilon_surf=epsilon_surf,
            )
        else:
            if not isinstance(params, EwaldParams):
                raise TypeError(f"params must be EwaldParams, not {type(params).__name__}.")
            resolved_params = params

        _check_sequence_container(charges, "charges")
        ensure_no_bool(charges, "charges")
        q_raw = np.asarray(charges)
        if q_raw.dtype == np.bool_:
            raise TypeError("charges must contain real numbers, not bool.")
        q_f64 = np.asarray(q_raw, dtype=np.float64)
        if q_f64.ndim != 1:
            raise ValueError(f"charges must be 1D, got shape {q_f64.shape}.")
        if not np.all(np.isfinite(q_f64)):
            raise ValueError("charges must contain only finite numbers.")
        q_f64 = np.ascontiguousarray(q_f64)
        n_atoms = int(q_f64.shape[0])

        (
            exc_i_np,
            exc_j_np,
            exc_qp_f64,
            skip_starts_np,
            skip_ends_np,
            skip_nbrs_np,
        ) = _normalize_exceptions(
            q_f64,
            exclusions,
            pairs14,
            resolved_params.coulomb14_scale,
        )
        n_exc = int(exc_i_np.shape[0])

        kvecs_f64, kweights_f64 = _build_half_k_vectors(resolved_params)
        n_k = int(kvecs_f64.shape[0])

        lx, ly, lz = resolved_params.box
        vol = lx * ly * lz
        if n_atoms == 0:
            e_self = 0.0
            e_bg = 0.0
        else:
            sum_q = float(np.sum(q_f64, dtype=np.float64))
            sum_sq_q = float(np.sum(q_f64 * q_f64, dtype=np.float64))
            e_self = (
                -resolved_params.coulomb_const
                * (resolved_params.alpha * _INV_SQRT_PI)
                * sum_sq_q
            )
            if resolved_params.include_background:
                e_bg = (
                    -resolved_params.coulomb_const
                    * (_PI / (2.0 * vol * resolved_params.alpha * resolved_params.alpha))
                    * (sum_q * sum_q)
                )
            else:
                e_bg = 0.0

        dip_pref = (
            resolved_params.coulomb_const
            * (2.0 * _PI / ((2.0 * resolved_params.epsilon_surf + 1.0) * vol))
            if resolved_params.include_dipole
            else 0.0
        )

        grid: CellGrid | None
        cell_bufs: CellListBuffers | None
        try:
            grid = compute_cell_grid(resolved_params.box, resolved_params.rc)
            cell_bufs = CellListBuffers.allocate(
                n_atoms,
                grid.num_cells,
                dtype=np_dtype,
                device=dev,
                requires_grad=req_grad,
            )
        except ValueError:
            grid = None
            cell_bufs = None

        exc_csr_starts_wp: wp.array | None = None
        exc_csr_ends_wp: wp.array | None = None
        exc_csr_slots_wp: wp.array | None = None
        exc_slot_forces_wp: wp.array | None = None
        if det_exc:
            if n_atoms == 0 or n_exc == 0:
                exc_csr_starts_wp = wp.zeros(n_atoms, dtype=wp.int32, device=dev)
                exc_csr_ends_wp = wp.zeros(n_atoms, dtype=wp.int32, device=dev)
                exc_csr_slots_wp = wp.empty(0, dtype=wp.int32, device=dev)
                exc_slot_forces_wp = wp.empty(0, dtype=vec_t, device=dev)
            else:
                all_atoms = np.empty(2 * n_exc, dtype=np.int32)
                all_atoms[0::2] = exc_i_np
                all_atoms[1::2] = exc_j_np
                csr_slots = np.argsort(all_atoms, kind="stable").astype(np.int32, copy=False)
                counts = np.bincount(all_atoms, minlength=n_atoms).astype(np.int32, copy=False)
                csr_ends = np.cumsum(counts, dtype=np.int32)
                csr_starts = csr_ends - counts
                exc_csr_starts_wp = wp.array(csr_starts, dtype=wp.int32, device=dev)
                exc_csr_ends_wp = wp.array(csr_ends, dtype=wp.int32, device=dev)
                exc_csr_slots_wp = wp.array(csr_slots, dtype=wp.int32, device=dev)
                exc_slot_forces_wp = wp.empty(2 * n_exc, dtype=vec_t, device=dev)

        charges_ref = np.array(q_f64, dtype=np.float64, copy=True)
        charges_ref.setflags(write=False)
        exc_i_ref = np.array(exc_i_np, dtype=np.int32, copy=True)
        exc_i_ref.setflags(write=False)
        exc_j_ref = np.array(exc_j_np, dtype=np.int32, copy=True)
        exc_j_ref.setflags(write=False)
        exc_qp_ref = np.array(exc_qp_f64, dtype=np.float64, copy=True)
        exc_qp_ref.setflags(write=False)

        return cls(
            n_atoms=n_atoms,
            n_exceptions=n_exc,
            n_k=n_k,
            dtype=np_dtype,
            scalar_t=scalar_t,
            vec_t=vec_t,
            device=dev,
            requires_grad=req_grad,
            params=resolved_params,
            e_self=e_self,
            e_bg=e_bg,
            dip_pref=dip_pref,
            charges=wp.array(q_f64.astype(np_dtype, copy=False), dtype=scalar_t, device=dev),
            skip_starts=wp.array(skip_starts_np, dtype=wp.int32, device=dev),
            skip_ends=wp.array(skip_ends_np, dtype=wp.int32, device=dev),
            skip_neighbors=wp.array(skip_nbrs_np, dtype=wp.int32, device=dev),
            exc_i=wp.array(exc_i_np, dtype=wp.int32, device=dev),
            exc_j=wp.array(exc_j_np, dtype=wp.int32, device=dev),
            exc_qp=wp.array(exc_qp_f64.astype(np_dtype, copy=False), dtype=scalar_t, device=dev),
            kvecs=wp.array(kvecs_f64.astype(np_dtype, copy=False), dtype=vec_t, device=dev),
            kweights=wp.array(
                kweights_f64.astype(np_dtype, copy=False), dtype=scalar_t, device=dev
            ),
            ck_buf=wp.zeros(n_k, dtype=scalar_t, device=dev, requires_grad=req_grad),
            sk_buf=wp.zeros(n_k, dtype=scalar_t, device=dev, requires_grad=req_grad),
            e_real_buf=wp.zeros(n_atoms, dtype=scalar_t, device=dev, requires_grad=req_grad),
            e_exc_buf=wp.zeros(n_exc, dtype=scalar_t, device=dev, requires_grad=req_grad),
            dipole_buf=wp.zeros(1, dtype=vec_t, device=dev, requires_grad=req_grad),
            forces=wp.zeros(n_atoms, dtype=vec_t, device=dev),
            energy=wp.zeros(1, dtype=scalar_t, device=dev, requires_grad=req_grad),
            term_energies=wp.zeros(6, dtype=scalar_t, device=dev, requires_grad=req_grad),
            grid=grid,
            cell_buffers=cell_bufs,
            exc_csr_starts=exc_csr_starts_wp,
            exc_csr_ends=exc_csr_ends_wp,
            exc_csr_slots=exc_csr_slots_wp,
            exc_slot_forces=exc_slot_forces_wp,
            _charges_ref=charges_ref,
            _exc_i_ref=exc_i_ref,
            _exc_j_ref=exc_j_ref,
            _exc_qp_ref=exc_qp_ref,
        )

    def ensure_grad(self) -> None:
        """Ensure scratch energy/intermediate buffers support `wp.Tape` autodiff."""
        if not self.requires_grad:
            self.ck_buf = wp.zeros(
                self.n_k, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.sk_buf = wp.zeros(
                self.n_k, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.e_real_buf = wp.zeros(
                self.n_atoms, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.e_exc_buf = wp.zeros(
                self.n_exceptions, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.dipole_buf = wp.zeros(
                1, dtype=self.vec_t, device=self.device, requires_grad=True
            )
            self.energy = wp.zeros(
                1, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.term_energies = wp.zeros(
                6, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            if self.cell_buffers is not None:
                self.cell_buffers.ensure(
                    self.n_atoms, self.cell_buffers.num_cells, requires_grad=True
                )
            self.requires_grad = True

    def zero_grad(self) -> None:
        for arr in (
            self.ck_buf,
            self.sk_buf,
            self.e_real_buf,
            self.e_exc_buf,
            self.dipole_buf,
            self.energy,
            self.term_energies,
        ):
            if arr.grad is not None:
                arr.grad.zero_()
        if self.cell_buffers is not None:
            self.cell_buffers.zero_grad()


def _resolve_ewald_method(
    n_atoms: int,
    box: tuple[float, float, float],
    rc: float,
    grid: CellGrid | None,
    method: str,
) -> Literal["naive", "cell_list"]:
    if not isinstance(method, str):
        raise TypeError(f"method must be a str, not {type(method).__name__}.")
    if method not in ("auto", "naive", "cell_list"):
        raise ValueError(f"method must be 'auto', 'naive', or 'cell_list', got {method!r}.")
    if method == "naive":
        return "naive"
    if method == "cell_list":
        if grid is None:
            # Raises ValueError with exact M_k >= 3 diagnostic from pbc.compute_cell_grid.
            compute_cell_grid(box, rc)
        return "cell_list"
    if n_atoms <= _AUTO_NAIVE_CUTOFF or grid is None:
        return "naive"
    return "cell_list"


def _validate_wp_device_and_dtype(
    pos_wp: wp.array,
    buffers: EwaldBuffers,
    *,
    dtype: DTypeLike | None,
    device: str | None,
    forces_wp: wp.array | None = None,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
) -> tuple[np.dtype[Any], Any, Any, str, str]:
    np_dtype, scalar_t, vec_t, suffix = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    if np_dtype != buffers.dtype:
        raise ValueError(
            f"pos_wp dtype {np_dtype} does not match buffers dtype {buffers.dtype}."
        )
    buf_dev = str(wp.get_device(buffers.device))
    if str(pos_wp.device) != buf_dev:
        raise ValueError(
            f"pos_wp device {pos_wp.device} does not match buffers device {buf_dev}."
        )
    if device is not None:
        if not isinstance(device, str):
            raise TypeError(f"device must be a str, not {type(device).__name__}.")
        req_dev = str(wp.get_device(device))
        if req_dev != buf_dev:
            raise ValueError(f"requested device {req_dev} does not match buffers device {buf_dev}.")
    validate_wp_array(pos_wp, name="pos_wp", device=buf_dev, dtype=vec_t, expected_len=buffers.n_atoms)
    if forces_wp is not None:
        validate_wp_array(
            forces_wp, name="forces_wp", device=buf_dev, dtype=vec_t, expected_len=buffers.n_atoms
        )
    if energy_wp is not None:
        validate_wp_array(
            energy_wp, name="energy_wp", device=buf_dev, dtype=scalar_t, expected_len=1
        )
    if term_energies_wp is not None:
        validate_wp_array(
            term_energies_wp, name="term_energies_wp", device=buf_dev, dtype=scalar_t, expected_len=6
        )
    return np_dtype, scalar_t, vec_t, suffix, buf_dev


def ewald_energy_forces_wp(
    pos_wp: wp.array,
    buffers: EwaldBuffers,
    *,
    forces_wp: wp.array | None = None,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
    method: str = "auto",
    compute_energy: bool = True,
    compute_terms: bool = True,
    cell_list: PeriodicCellList | None = None,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> PeriodicCellList | None:
    """Evaluate Ewald forces and optional energies on resident Warp arrays (CUDA-graph safe)."""
    wp.init()
    np_dtype, scalar_t, _, suffix, dev = _validate_wp_device_and_dtype(
        pos_wp,
        buffers,
        dtype=dtype,
        device=device,
        forces_wp=forces_wp,
        energy_wp=energy_wp,
        term_energies_wp=term_energies_wp,
    )
    n_atoms = buffers.n_atoms
    params = buffers.params
    chosen = _resolve_ewald_method(n_atoms, params.box, params.rc, buffers.grid, method)

    f_wp = buffers.forces if forces_wp is None else forces_wp
    e_wp = buffers.energy if energy_wp is None else energy_wp
    t_wp = buffers.term_energies if term_energies_wp is None else term_energies_wp
    compute_any_e = bool(compute_energy or compute_terms)

    if n_atoms == 0:
        if compute_terms:
            t_wp.zero_()
        if compute_energy:
            e_wp.zero_()
        return cell_list

    lx, ly, lz = params.box
    inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
    rc2 = params.rc * params.rc
    compute_e_i = 1 if compute_any_e else 0
    kernels = get_ewald_kernels(np_dtype)

    if chosen == "naive":
        wp.launch(
            kernels.real_naive_kernel,
            dim=n_atoms,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.skip_starts,
                buffers.skip_ends,
                buffers.skip_neighbors,
                f_wp,
                buffers.e_real_buf,
                scalar_t(params.coulomb_const),
                scalar_t(params.alpha),
                scalar_t(rc2),
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                compute_e_i,
                n_atoms,
            ],
            device=dev,
        )
    else:
        assert buffers.grid is not None
        if cell_list is None:
            cell_list = build_cell_list_wp(
                pos_wp,
                buffers.grid.box,
                params.rc,
                buffers=buffers.cell_buffers,
                grid=buffers.grid,
                requires_grad=False,
                dtype=np_dtype,
                device=dev,
            )
        else:
            if (
                cell_list.n_atoms != n_atoms
                or cell_list.dtype != np_dtype
                or cell_list.device != dev
                or cell_list.grid != buffers.grid
            ):
                raise ValueError("cell_list metadata does not match pos_wp and buffers.")
        wp.launch(
            kernels.real_cell_kernel,
            dim=n_atoms,
            inputs=[
                cell_list.sorted_pos,
                cell_list.sorted_keys,
                cell_list.sorted_atom_ids,
                cell_list.cell_starts,
                cell_list.cell_ends,
                buffers.charges,
                buffers.skip_starts,
                buffers.skip_ends,
                buffers.skip_neighbors,
                f_wp,
                buffers.e_real_buf,
                scalar_t(params.coulomb_const),
                scalar_t(params.alpha),
                scalar_t(rc2),
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                cell_list.grid.nx,
                cell_list.grid.ny,
                cell_list.grid.nz,
                compute_e_i,
                n_atoms,
            ],
            device=dev,
        )

    if buffers.n_k > 0:
        wp.launch(
            kernels.recip_cs_kernel,
            dim=buffers.n_k,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.kvecs,
                buffers.ck_buf,
                buffers.sk_buf,
                n_atoms,
                buffers.n_k,
            ],
            device=dev,
        )
        wp.launch(
            kernels.recip_forces_kernel,
            dim=n_atoms,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.kvecs,
                buffers.kweights,
                buffers.ck_buf,
                buffers.sk_buf,
                f_wp,
                n_atoms,
                buffers.n_k,
            ],
            device=dev,
        )

    if buffers.n_exceptions > 0:
        ar_thresh = 0.05 if suffix == "f64" else 0.20
        thresh_sq_over_a2 = (ar_thresh / params.alpha) ** 2
        exc_pbc_i = 1 if params.exc_pbc else 0
        if buffers.exc_csr_starts is not None:
            assert (
                buffers.exc_csr_ends is not None
                and buffers.exc_csr_slots is not None
                and buffers.exc_slot_forces is not None
            )
            wp.launch(
                kernels.exc_det_kernel,
                dim=buffers.n_exceptions,
                inputs=[
                    pos_wp,
                    buffers.charges,
                    buffers.exc_i,
                    buffers.exc_j,
                    buffers.exc_qp,
                    buffers.exc_slot_forces,
                    buffers.e_exc_buf,
                    scalar_t(params.coulomb_const),
                    scalar_t(params.alpha),
                    scalar_t(thresh_sq_over_a2),
                    exc_pbc_i,
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    compute_e_i,
                    buffers.n_exceptions,
                ],
                device=dev,
            )
            wp.launch(
                kernels.gather_exc_forces_kernel,
                dim=n_atoms,
                inputs=[
                    buffers.exc_csr_starts,
                    buffers.exc_csr_ends,
                    buffers.exc_csr_slots,
                    buffers.exc_slot_forces,
                    f_wp,
                    n_atoms,
                ],
                device=dev,
            )
        else:
            wp.launch(
                kernels.exc_kernel,
                dim=buffers.n_exceptions,
                inputs=[
                    pos_wp,
                    buffers.charges,
                    buffers.exc_i,
                    buffers.exc_j,
                    buffers.exc_qp,
                    f_wp,
                    buffers.e_exc_buf,
                    scalar_t(params.coulomb_const),
                    scalar_t(params.alpha),
                    scalar_t(thresh_sq_over_a2),
                    exc_pbc_i,
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    compute_e_i,
                    buffers.n_exceptions,
                ],
                device=dev,
            )

    if params.include_dipole:
        wp.launch(
            kernels.dipole_sum_kernel,
            dim=1,
            inputs=[pos_wp, buffers.charges, buffers.dipole_buf, n_atoms],
            device=dev,
        )
        wp.launch(
            kernels.dipole_force_kernel,
            dim=n_atoms,
            inputs=[
                buffers.charges,
                buffers.dipole_buf,
                f_wp,
                scalar_t(buffers.dip_pref),
                n_atoms,
            ],
            device=dev,
        )

    if compute_any_e:
        wp.launch(
            kernels.sum_terms_kernel,
            dim=1,
            inputs=[
                buffers.e_real_buf,
                buffers.ck_buf,
                buffers.sk_buf,
                buffers.kweights,
                buffers.e_exc_buf,
                buffers.dipole_buf,
                t_wp,
                e_wp,
                wp.float64(buffers.e_self),
                wp.float64(buffers.e_bg),
                wp.float64(buffers.dip_pref),
                1 if params.include_dipole else 0,
                n_atoms,
                buffers.n_k,
                buffers.n_exceptions,
                1 if compute_terms else 0,
                1 if compute_energy else 0,
            ],
            device=dev,
        )

    return cell_list


def ewald_energy_wp(
    pos_wp: wp.array,
    buffers: EwaldBuffers,
    *,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
    method: str = "auto",
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> wp.array:
    """Evaluate `wp.Tape`-differentiable Ewald energy on resident Warp arrays."""
    wp.init()
    np_dtype, scalar_t, _, suffix, dev = _validate_wp_device_and_dtype(
        pos_wp,
        buffers,
        dtype=dtype,
        device=device,
        energy_wp=energy_wp,
        term_energies_wp=term_energies_wp,
    )
    if pos_wp.requires_grad:
        buffers.ensure_grad()

    n_atoms = buffers.n_atoms
    params = buffers.params
    chosen = _resolve_ewald_method(n_atoms, params.box, params.rc, buffers.grid, method)

    e_wp = buffers.energy if energy_wp is None else energy_wp
    t_wp = buffers.term_energies if term_energies_wp is None else term_energies_wp

    t_wp.zero_()
    e_wp.zero_()
    if n_atoms == 0:
        return e_wp

    buffers.e_real_buf.zero_()
    if buffers.n_k > 0:
        buffers.ck_buf.zero_()
        buffers.sk_buf.zero_()
    if buffers.n_exceptions > 0:
        buffers.e_exc_buf.zero_()
    if params.include_dipole:
        buffers.dipole_buf.zero_()

    lx, ly, lz = params.box
    inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
    rc2 = params.rc * params.rc
    kernels = get_ewald_kernels(np_dtype)

    if chosen == "naive":
        wp.launch(
            kernels.real_naive_energy_kernel,
            dim=n_atoms,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.skip_starts,
                buffers.skip_ends,
                buffers.skip_neighbors,
                buffers.e_real_buf,
                scalar_t(params.coulomb_const),
                scalar_t(params.alpha),
                scalar_t(rc2),
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                n_atoms,
            ],
            device=dev,
        )
    else:
        assert buffers.grid is not None
        cell_list = build_cell_list_wp(
            pos_wp,
            buffers.grid.box,
            params.rc,
            buffers=buffers.cell_buffers,
            grid=buffers.grid,
            requires_grad=bool(pos_wp.requires_grad or buffers.requires_grad),
            dtype=np_dtype,
            device=dev,
        )
        wp.launch(
            kernels.real_cell_energy_kernel,
            dim=n_atoms,
            inputs=[
                cell_list.sorted_pos,
                cell_list.sorted_keys,
                cell_list.sorted_atom_ids,
                cell_list.cell_starts,
                cell_list.cell_ends,
                buffers.charges,
                buffers.skip_starts,
                buffers.skip_ends,
                buffers.skip_neighbors,
                buffers.e_real_buf,
                scalar_t(params.coulomb_const),
                scalar_t(params.alpha),
                scalar_t(rc2),
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                cell_list.grid.nx,
                cell_list.grid.ny,
                cell_list.grid.nz,
                n_atoms,
            ],
            device=dev,
        )

    if buffers.n_k > 0:
        wp.launch(
            kernels.recip_cs_kernel,
            dim=buffers.n_k,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.kvecs,
                buffers.ck_buf,
                buffers.sk_buf,
                n_atoms,
                buffers.n_k,
            ],
            device=dev,
        )

    if buffers.n_exceptions > 0:
        ar_thresh = 0.05 if suffix == "f64" else 0.20
        thresh_sq_over_a2 = (ar_thresh / params.alpha) ** 2
        wp.launch(
            kernels.exc_energy_kernel,
            dim=buffers.n_exceptions,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.exc_i,
                buffers.exc_j,
                buffers.exc_qp,
                buffers.e_exc_buf,
                scalar_t(params.coulomb_const),
                scalar_t(params.alpha),
                scalar_t(thresh_sq_over_a2),
                1 if params.exc_pbc else 0,
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                buffers.n_exceptions,
            ],
            device=dev,
        )

    if params.include_dipole:
        wp.launch(
            kernels.dipole_sum_kernel,
            dim=1,
            inputs=[pos_wp, buffers.charges, buffers.dipole_buf, n_atoms],
            device=dev,
        )

    wp.launch(
        kernels.sum_terms_kernel,
        dim=1,
        inputs=[
            buffers.e_real_buf,
            buffers.ck_buf,
            buffers.sk_buf,
            buffers.kweights,
            buffers.e_exc_buf,
            buffers.dipole_buf,
            t_wp,
            e_wp,
            wp.float64(buffers.e_self),
            wp.float64(buffers.e_bg),
            wp.float64(buffers.dip_pref),
            1 if params.include_dipole else 0,
            n_atoms,
            buffers.n_k,
            buffers.n_exceptions,
            1,
            1,
        ],
        device=dev,
    )
    return e_wp


def _prepare_host_buffers(
    positions: ArrayLike,
    charges: ArrayLike,
    box: BoxLike,
    alpha: float,
    rc: float,
    kmax: Sequence[int] | None,
    *,
    exclusions: Sequence[Sequence[int]] | np.ndarray | None,
    pairs14: Sequence[Sequence[int]] | np.ndarray | None,
    coulomb14_scale: float,
    coulomb_const: float,
    k_mode: str,
    n_sq_max: int | None,
    exc_pbc: bool,
    include_background: bool,
    include_dipole: bool,
    epsilon_surf: float,
    method: str,
    dtype: DTypeLike | None,
    device: str | None,
    buffers: EwaldBuffers | None,
    requires_grad: bool,
) -> tuple[np.ndarray, np.dtype[Any], Any, Any, str, EwaldBuffers]:
    if buffers is not None and not isinstance(buffers, EwaldBuffers):
        raise TypeError(f"buffers must be EwaldBuffers, not {type(buffers).__name__}.")

    eff_dtype: DTypeLike = buffers.dtype if (dtype is None and buffers is not None) else (
        np.float64 if dtype is None else dtype
    )
    eff_device = buffers.device if (device is None and buffers is not None) else (
        "cpu" if device is None else device
    )
    if not isinstance(eff_device, str):
        raise TypeError(f"device must be a str, not {type(eff_device).__name__}.")
    wp.init()
    np_dtype, scalar_t, vec_t, _ = resolve_dtype(eff_dtype)
    dev = str(wp.get_device(eff_device))

    pos_np = _validate_positions(positions, np_dtype)
    n_atoms = int(pos_np.shape[0])
    q_f64 = _validate_charges(charges, n_atoms)

    params = EwaldParams(
        box=box,  # type: ignore[arg-type]
        alpha=alpha,
        rc=rc,
        kmax=kmax,  # type: ignore[arg-type]
        k_mode=k_mode,  # type: ignore[arg-type]
        n_sq_max=n_sq_max,
        coulomb_const=coulomb_const,
        coulomb14_scale=coulomb14_scale,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=epsilon_surf,
    )
    try:
        grid_check: CellGrid | None = compute_cell_grid(params.box, params.rc)
    except ValueError:
        grid_check = None
    _resolve_ewald_method(n_atoms, params.box, params.rc, grid_check, method)

    if buffers is None:
        bufs = EwaldBuffers.from_system(
            q_f64,
            exclusions=exclusions,
            pairs14=pairs14,
            params=params,
            dtype=np_dtype,
            device=dev,
            requires_grad=requires_grad,
        )
    else:
        if buffers.n_atoms != n_atoms:
            raise ValueError(f"buffers.n_atoms ({buffers.n_atoms}) != positions ({n_atoms}).")
        if buffers.dtype != np_dtype:
            raise ValueError(f"buffers.dtype ({buffers.dtype}) != requested ({np_dtype}).")
        if str(wp.get_device(buffers.device)) != dev:
            raise ValueError(f"buffers.device ({buffers.device}) != requested ({dev}).")
        if buffers.params != params:
            raise ValueError("buffers.params does not match requested Ewald parameters.")
        exc_i_np, exc_j_np, exc_qp_f64, _, _, _ = _normalize_exceptions(
            q_f64, exclusions, pairs14, params.coulomb14_scale
        )
        if buffers._charges_ref is not None and not np.array_equal(q_f64, buffers._charges_ref):
            raise ValueError("charges do not match buffers.charges.")
        if (
            (buffers._exc_i_ref is not None and not np.array_equal(exc_i_np, buffers._exc_i_ref))
            or (buffers._exc_j_ref is not None and not np.array_equal(exc_j_np, buffers._exc_j_ref))
            or (
                buffers._exc_qp_ref is not None
                and not np.array_equal(exc_qp_f64, buffers._exc_qp_ref)
            )
        ):
            raise ValueError("exclusions/pairs14 do not match buffers exceptions.")
        if requires_grad:
            buffers.ensure_grad()
        bufs = buffers

    return pos_np, np_dtype, scalar_t, vec_t, dev, bufs


def ewald_energy_forces(
    positions: ArrayLike,
    charges: ArrayLike,
    box: BoxLike,
    alpha: float,
    rc: float,
    kmax: Sequence[int] | None = None,
    *,
    exclusions: Sequence[Sequence[int]] | np.ndarray | None = None,
    pairs14: Sequence[Sequence[int]] | np.ndarray | None = None,
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    coulomb_const: float = COULOMB_CONST,
    k_mode: str = "box",
    n_sq_max: int | None = None,
    exc_pbc: bool = False,
    include_background: bool = True,
    include_dipole: bool = False,
    epsilon_surf: float = 1.0,
    method: str = "auto",
    dtype: DTypeLike | None = None,
    device: str | None = None,
    buffers: EwaldBuffers | None = None,
) -> EwaldResult:
    """Compute Ewald potential energy, 6-term breakdown, and analytical forces."""
    pos_np, np_dtype, _, vec_t, dev, bufs = _prepare_host_buffers(
        positions,
        charges,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        coulomb14_scale=coulomb14_scale,
        coulomb_const=coulomb_const,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=epsilon_surf,
        method=method,
        dtype=dtype,
        device=device,
        buffers=buffers,
        requires_grad=False,
    )
    if pos_np.shape[0] == 0:
        return EwaldResult(
            energy=0.0,
            terms={name: 0.0 for name in EWALD_TERM_NAMES},
            forces=np.empty((0, 3), dtype=np_dtype),
        )

    pos_wp = wp.array(pos_np, dtype=vec_t, device=dev)
    ewald_energy_forces_wp(
        pos_wp,
        bufs,
        method=method,
        compute_energy=True,
        compute_terms=True,
        dtype=np_dtype,
        device=dev,
    )
    term_arr = bufs.term_energies.numpy()
    terms = {name: float(term_arr[idx]) for idx, name in enumerate(EWALD_TERM_NAMES)}
    return EwaldResult(
        energy=float(bufs.energy.numpy()[0]),
        terms=terms,
        # Copy so reusing buffers on CPU never mutates a previously returned EwaldResult.
        forces=np.array(bufs.forces.numpy(), dtype=np_dtype, copy=True),
    )


def ewald_forces_autodiff(
    positions: ArrayLike,
    charges: ArrayLike,
    box: BoxLike,
    alpha: float,
    rc: float,
    kmax: Sequence[int] | None = None,
    *,
    exclusions: Sequence[Sequence[int]] | np.ndarray | None = None,
    pairs14: Sequence[Sequence[int]] | np.ndarray | None = None,
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    coulomb_const: float = COULOMB_CONST,
    k_mode: str = "box",
    n_sq_max: int | None = None,
    exc_pbc: bool = False,
    include_background: bool = True,
    include_dipole: bool = False,
    epsilon_surf: float = 1.0,
    method: str = "auto",
    dtype: DTypeLike | None = None,
    device: str | None = None,
    buffers: EwaldBuffers | None = None,
) -> tuple[float, np.ndarray]:
    """Compute Ewald `(energy, forces)` via `wp.Tape` autodiff (`-grad U`)."""
    pos_np, np_dtype, scalar_t, vec_t, dev, bufs = _prepare_host_buffers(
        positions,
        charges,
        box,
        alpha,
        rc,
        kmax,
        exclusions=exclusions,
        pairs14=pairs14,
        coulomb14_scale=coulomb14_scale,
        coulomb_const=coulomb_const,
        k_mode=k_mode,
        n_sq_max=n_sq_max,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=epsilon_surf,
        method=method,
        dtype=dtype,
        device=device,
        buffers=buffers,
        requires_grad=True,
    )
    if pos_np.shape[0] == 0:
        return 0.0, np.empty((0, 3), dtype=np_dtype)

    pos_wp = wp.array(pos_np, dtype=vec_t, device=dev, requires_grad=True)
    if pos_wp.grad is not None:
        pos_wp.grad.zero_()
    bufs.zero_grad()

    with wp.Tape() as tape:
        e_wp = ewald_energy_wp(
            pos_wp,
            bufs,
            method=method,
            dtype=np_dtype,
            device=dev,
        )
    ones = wp.ones(1, dtype=scalar_t, device=dev)
    tape.backward(grads={e_wp: ones})
    assert pos_wp.grad is not None
    forces_np = (-pos_wp.grad.numpy()).astype(np_dtype, copy=False)
    return float(e_wp.numpy()[0]), forces_np
