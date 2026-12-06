"""NVIDIA Warp + cuFFT Smooth Particle Mesh Ewald (SPME) engine (`f32`/`f64`).

Implements Essmann et al. (1995) cardinal B-spline SPME matching OpenMM `NonbondedForce.PME`
(`order=5` default, `order=4` supported), with:
- Zero external FFT dependencies (`ctypes` binding to `libcufft.so.11` on CUDA, NumPy `rfftn`/`irfftn` on CPU)
- Full CUDA Graph (`wp.ScopedCapture`) support for cuFFT R2C/C2R and D2Z/Z2D on Warp streams
- Pure IEEE-754 `erfc`/`exp` Warp kernels (zero `.approx`, `.ftz`, `div.full`, `rsqrt`, or `rcp` in PTX)
- Bitwise-deterministic `f64` evaluation via grid-cell gather (zero atomic scatter non-determinism)
- Native `wp.Tape` reverse-mode autodiff through B-spline spread and cuFFT reciprocal convolution
- High-throughput fused Verlet `SPMEWaterStepper` for periodic flexible SPC/E water MD
"""

import contextlib
import ctypes
import ctypes.util
import math
import operator
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from atoms.ewald import (
    EWALD_TERM_NAMES,
    _normalize_exceptions,
    _validate_bool_flag,
    _validate_charges,
    _validate_ewald_box,
    _validate_finite_scalar,
    _validate_pos_scalar,
    _validate_positions,
)
from atoms.forcefield import COULOMB_CONST, DEFAULT_COULOMB14_SCALE
from atoms.neighbor_list import (
    VerletNeighborBuffers,
    VerletNeighborList,
    build_verlet_neighbor_list_wp,
    certified_delta_round,
    default_delta_round,
    launch_displacement_check_wp,
)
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
    validate_wp_array,
)

SPME_TERM_NAMES = EWALD_TERM_NAMES
_AUTO_NAIVE_CUTOFF = 512
_PI = 3.141592653589793
_SQRT_PI = 1.7724538509055159
_INV_SQRT_PI = 1.0 / _SQRT_PI
_TWO_OVER_SQRT_PI = 2.0 / _SQRT_PI
_FOUR_OVER_THREE_SQRT_PI = 4.0 / (3.0 * _SQRT_PI)

# cuFFT transform type enums from cufft.h.
_CUFFT_R2C = 0x2A
_CUFFT_C2R = 0x2C
_CUFFT_D2Z = 0x6A
_CUFFT_Z2D = 0x6C
_CUFFT_SUCCESS = 0

# Flexible SPC/E water defaults (nm, kJ/mol, Da, ps, e) matching OpenMM amber14/spce.xml.
SPCE_M_O = 15.99943
SPCE_M_H = 1.007947
SPCE_Q_O = -0.8476
SPCE_Q_H = 0.4238
SPCE_SIGMA_O_NM = 0.3165719505039882
SPCE_EPS_O_KJ_MOL = 0.6497752
SPCE_R0_NM = 0.1
SPCE_K_BOND = 462750.4
SPCE_THETA0_RAD = 1.91061193216
SPCE_K_ANGLE = 836.8


class CuFFTError(RuntimeError):
    """Raised when a cuFFT C API call returns a non-zero status code."""


@lru_cache(maxsize=1)
def _load_cufft_lib() -> ctypes.CDLL:
    """Load `libcufft.so.11` from the installed `nvidia.cufft` package or system loader."""
    candidates: list[str] = []
    with contextlib.suppress(ImportError, AttributeError):
        import nvidia.cufft  # type: ignore[import-not-found]

        for base in nvidia.cufft.__path__:
            so_path = Path(base) / "lib" / "libcufft.so.11"
            if so_path.exists():
                candidates.append(str(so_path))
    candidates.extend(("libcufft.so.11", "libcufft.so"))
    found = ctypes.util.find_library("cufft")
    if found:
        candidates.append(found)

    last_err: Exception | None = None
    lib: ctypes.CDLL | None = None
    for cand in candidates:
        try:
            lib = ctypes.CDLL(cand)
            break
        except OSError as exc:
            last_err = exc
    if lib is None:
        raise CuFFTError(f"Unable to load libcufft.so.11 (last error: {last_err}).")

    c_int = ctypes.c_int
    c_void_p = ctypes.c_void_p
    lib.cufftPlan3d.argtypes = [ctypes.POINTER(c_int), c_int, c_int, c_int, c_int]
    lib.cufftPlan3d.restype = c_int
    lib.cufftDestroy.argtypes = [c_int]
    lib.cufftDestroy.restype = c_int
    lib.cufftSetStream.argtypes = [c_int, c_void_p]
    lib.cufftSetStream.restype = c_int
    lib.cufftExecR2C.argtypes = [c_int, c_void_p, c_void_p]
    lib.cufftExecR2C.restype = c_int
    lib.cufftExecC2R.argtypes = [c_int, c_void_p, c_void_p]
    lib.cufftExecC2R.restype = c_int
    lib.cufftExecD2Z.argtypes = [c_int, c_void_p, c_void_p]
    lib.cufftExecD2Z.restype = c_int
    lib.cufftExecZ2D.argtypes = [c_int, c_void_p, c_void_p]
    lib.cufftExecZ2D.restype = c_int
    return lib


def _check_cufft(status: int, op: str) -> None:
    if status != _CUFFT_SUCCESS:
        raise CuFFTError(f"{op} failed with cuFFT status code {status}.")


class CuFFTPlan3D:
    """Paired 3D real-to-complex / complex-to-real cuFFT plans bound to a Warp CUDA stream."""

    def __init__(
        self,
        kx: int,
        ky: int,
        kz: int,
        dtype: DTypeLike,
        device: str,
    ) -> None:
        self.kx = int(kx)
        self.ky = int(ky)
        self.kz = int(kz)
        np_dtype, _, _, suffix = resolve_dtype(dtype)
        self.dtype = np_dtype
        self.is_f64 = suffix == "f64"
        self.device = str(wp.get_device(device))
        self._lib = _load_cufft_lib()
        self._plan_r2c = ctypes.c_int(0)
        self._plan_c2r = ctypes.c_int(0)
        self._closed = False
        self._last_stream_ptr: int = -1

        fwd_type = _CUFFT_D2Z if self.is_f64 else _CUFFT_R2C
        inv_type = _CUFFT_Z2D if self.is_f64 else _CUFFT_C2R
        with wp.ScopedDevice(self.device):
            _check_cufft(
                self._lib.cufftPlan3d(
                    ctypes.byref(self._plan_r2c), self.kx, self.ky, self.kz, fwd_type
                ),
                "cufftPlan3d(R2C/D2Z)",
            )
            try:
                _check_cufft(
                    self._lib.cufftPlan3d(
                        ctypes.byref(self._plan_c2r), self.kx, self.ky, self.kz, inv_type
                    ),
                    "cufftPlan3d(C2R/Z2D)",
                )
            except Exception:
                self._lib.cufftDestroy(self._plan_r2c)
                self._closed = True
                raise
        self._bind_current_stream()

    def _bind_current_stream(self) -> None:
        stream_ptr = int(wp.get_stream(self.device).cuda_stream)
        if stream_ptr != self._last_stream_ptr:
            c_stream = ctypes.c_void_p(stream_ptr)
            _check_cufft(self._lib.cufftSetStream(self._plan_r2c, c_stream), "cufftSetStream(fwd)")
            _check_cufft(self._lib.cufftSetStream(self._plan_c2r, c_stream), "cufftSetStream(inv)")
            self._last_stream_ptr = stream_ptr

    def exec_r2c(self, real_in: wp.array, complex_out: wp.array) -> None:
        if self._closed:
            raise CuFFTError("CuFFTPlan3D has been closed.")
        self._bind_current_stream()
        fn = self._lib.cufftExecD2Z if self.is_f64 else self._lib.cufftExecR2C
        _check_cufft(
            fn(self._plan_r2c, ctypes.c_void_p(real_in.ptr), ctypes.c_void_p(complex_out.ptr)),
            "cufftExecD2Z" if self.is_f64 else "cufftExecR2C",
        )

    def exec_c2r(self, complex_in: wp.array, real_out: wp.array) -> None:
        if self._closed:
            raise CuFFTError("CuFFTPlan3D has been closed.")
        self._bind_current_stream()
        fn = self._lib.cufftExecZ2D if self.is_f64 else self._lib.cufftExecC2R
        _check_cufft(
            fn(self._plan_c2r, ctypes.c_void_p(complex_in.ptr), ctypes.c_void_p(real_out.ptr)),
            "cufftExecZ2D" if self.is_f64 else "cufftExecC2R",
        )

    def warmup(self, q_grid: wp.array, q_hat: wp.array, phi_grid: wp.array) -> None:
        """Run one forward + inverse transform outside graph capture so cuFFT allocates workspace."""
        q_grid.zero_()
        self.exec_r2c(q_grid, q_hat)
        self.exec_c2r(q_hat, phi_grid)
        wp.synchronize_stream(wp.get_stream(self.device))

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            with contextlib.suppress(OSError, ctypes.ArgumentError, AttributeError):
                self._lib.cufftDestroy(self._plan_r2c)
            with contextlib.suppress(OSError, ctypes.ArgumentError, AttributeError):
                self._lib.cufftDestroy(self._plan_c2r)

    def __del__(self) -> None:
        self.close()


def _check_sequence_container(value: Any, field: str) -> None:
    if isinstance(value, (str, bytes, bytearray, memoryview, Mapping, AbstractSet)):
        raise TypeError(f"{field} must be a sequence, not {type(value).__name__}.")


def _to_index(value: Any, field: str) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} must be an integer, not bool.")
    return int(operator.index(value))


def _next_smooth_2357(n: int) -> int:
    """Return the smallest integer `>= max(1, n)` with prime factors strictly in `{2, 3, 5, 7}`."""
    k = max(1, int(n))
    while True:
        rem = k
        for p in (2, 3, 5, 7):
            while rem % p == 0:
                rem //= p
        if rem == 1:
            return k
        k += 1


def choose_spme_grid(
    box: BoxLike,
    alpha: float,
    tol: float = 5e-4,
    *,
    order: int = 5,
    smooth: bool = True,
) -> tuple[int, int, int]:
    """Select SPME mesh `(Kx, Ky, Kz)` matching OpenMM PME automatic sizing.

    Computes `ceil(2 * alpha * L_d / (3 * tol**(1/5)))` per axis and, when `smooth=True`,
    rounds up to cuFFT-friendly `{2, 3, 5, 7}`-smooth integers `>= order`.
    """
    lx, ly, lz = _validate_ewald_box(box)
    alpha_f = _validate_pos_scalar(alpha, "alpha")
    if isinstance(tol, (bool, np.bool_)):
        raise TypeError("tol must be a real number, not bool.")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f >= 0.5:
        raise ValueError(f"tol must be finite and satisfy 0 < tol < 0.5, got {tol!r}.")
    order_i = _to_index(order, "order")
    if order_i not in (4, 5):
        raise ValueError(f"order must be 4 or 5, got {order_i}.")
    smooth_b = _validate_bool_flag(smooth, "smooth")

    denom = 3.0 * (tol_f ** 0.2)
    dims: list[int] = []
    for length in (lx, ly, lz):
        k_raw = max(order_i, math.ceil(2.0 * alpha_f * length / denom))
        dims.append(_next_smooth_2357(k_raw) if smooth_b else k_raw)
    return (dims[0], dims[1], dims[2])


def spme_choose_parameters(
    box: BoxLike,
    rc: float,
    tol: float = 5e-4,
    *,
    order: int = 5,
    smooth: bool = True,
) -> tuple[float, tuple[int, int, int]]:
    """Select OpenMM-compatible SPME `(alpha, (Kx, Ky, Kz))` from `(box, rc, tol)`."""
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
    grid = choose_spme_grid((lx, ly, lz), alpha, tol=tol_f, order=order, smooth=smooth)
    return alpha, grid


def _bspline_scalar_f64(order: int, u: float) -> float:
    """Exact cardinal B-spline M_p(u) in float64 for influence-function modulus precomputation."""
    if u <= 0.0 or u >= float(order):
        return 0.0
    if order == 2:
        return u if u < 1.0 else (2.0 - u)
    return (
        (u / (order - 1.0)) * _bspline_scalar_f64(order - 1, u)
        + ((order - u) / (order - 1.0)) * _bspline_scalar_f64(order - 1, u - 1.0)
    )


def _bspline_moduli_sq(k_dim: int, order: int) -> np.ndarray:
    """Return `|b_d(m)|^2` for `m = 0..K-1` matching OpenMM `ReferencePME` Nyquist handling."""
    m = np.arange(k_dim, dtype=np.float64)
    k = np.arange(order - 1, dtype=np.float64)
    mp = np.array([_bspline_scalar_f64(order, float(kk + 1)) for kk in range(order - 1)], dtype=np.float64)
    angles = (2.0 * _PI / float(k_dim)) * (m[:, None] * k[None, :])
    re = np.sum(mp[None, :] * np.cos(angles), axis=1)
    im = np.sum(mp[None, :] * np.sin(angles), axis=1)
    abs2 = re * re + im * im
    # For odd order and even K, the raw Nyquist denominator vanishes identically by symmetry of M_p.
    # OpenMM averages the two adjacent moduli |b(K/2-1)|^-2 and |b(K/2+1)|^-2 (which are equal).
    if k_dim % 2 == 0 and order % 2 == 1:
        half = k_dim // 2
        abs2[half] = 0.5 * (abs2[half - 1] + abs2[half + 1])
    return 1.0 / abs2


def _build_influence_grid(
    box: tuple[float, float, float],
    alpha: float,
    grid: tuple[int, int, int],
    order: int,
    coulomb_const: float,
) -> np.ndarray:
    """Precompute R2C half-grid influence function `G(mx, my, mz)` in `float64`.

    Matches `U_recip = 0.5 * sum_{m != 0} G(m) |Q_hat(m)|^2` where
    `G(m) = (ke / (pi * V)) * exp(-pi^2 |m_tilde / L|^2 / alpha^2) / |m_tilde / L|^2 * B(m)`.
    """
    lx, ly, lz = box
    kx, ky, kz = grid
    kz_half = kz // 2 + 1
    vol = lx * ly * lz

    bx2 = _bspline_moduli_sq(kx, order)
    by2 = _bspline_moduli_sq(ky, order)
    bz2 = _bspline_moduli_sq(kz, order)[:kz_half]

    mx_i = np.arange(kx, dtype=np.int64)
    my_i = np.arange(ky, dtype=np.int64)
    mz_i = np.arange(kz_half, dtype=np.int64)
    mx = np.where(2 * mx_i <= kx, mx_i, mx_i - kx).astype(np.float64) / lx
    my = np.where(2 * my_i <= ky, my_i, my_i - ky).astype(np.float64) / ly
    mz = np.where(2 * mz_i <= kz, mz_i, mz_i - kz).astype(np.float64) / lz

    m2 = (mx[:, None, None] ** 2) + (my[None, :, None] ** 2) + (mz[None, None, :] ** 2)
    bmod = bx2[:, None, None] * by2[None, :, None] * bz2[None, None, :]
    pref = coulomb_const / (_PI * vol)
    exp_scale = -(_PI * _PI) / (alpha * alpha)

    g_grid = np.zeros((kx, ky, kz_half), dtype=np.float64)
    nz = m2 > 0.0
    g_grid[nz] = pref * np.exp(exp_scale * m2[nz]) / m2[nz] * bmod[nz]
    return np.ascontiguousarray(g_grid.ravel())


@dataclass(frozen=True)
class SPMEParams:
    """Validated Smooth Particle Mesh Ewald parameters."""

    box: tuple[float, float, float]
    alpha: float
    rc: float
    grid: tuple[int, int, int]
    order: int = 5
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
        order_i = _to_index(self.order, "order")
        if order_i not in (4, 5):
            raise ValueError(f"order must be 4 or 5, got {order_i}.")

        _check_sequence_container(self.grid, "grid")
        grid_seq = tuple(self.grid)
        if len(grid_seq) != 3:
            raise ValueError(f"grid must have length 3, got {len(grid_seq)}.")
        kx = _to_index(grid_seq[0], "grid[0]")
        ky = _to_index(grid_seq[1], "grid[1]")
        kz = _to_index(grid_seq[2], "grid[2]")
        for ax, k in enumerate((kx, ky, kz)):
            if k < order_i:
                raise ValueError(f"grid[{ax}] ({k}) must be >= order ({order_i}).")

        valid_ke = _validate_pos_scalar(self.coulomb_const, "coulomb_const")
        valid_s14 = _validate_finite_scalar(self.coulomb14_scale, "coulomb14_scale")
        valid_exc_pbc = _validate_bool_flag(self.exc_pbc, "exc_pbc")
        valid_bg = _validate_bool_flag(self.include_background, "include_background")
        valid_dip = _validate_bool_flag(self.include_dipole, "include_dipole")
        valid_eps = _validate_pos_scalar(self.epsilon_surf, "epsilon_surf")

        object.__setattr__(self, "box", valid_box)
        object.__setattr__(self, "alpha", valid_alpha)
        object.__setattr__(self, "rc", valid_rc)
        object.__setattr__(self, "grid", (kx, ky, kz))
        object.__setattr__(self, "order", order_i)
        object.__setattr__(self, "coulomb_const", valid_ke)
        object.__setattr__(self, "coulomb14_scale", valid_s14)
        object.__setattr__(self, "exc_pbc", valid_exc_pbc)
        object.__setattr__(self, "include_background", valid_bg)
        object.__setattr__(self, "include_dipole", valid_dip)
        object.__setattr__(self, "epsilon_surf", valid_eps)

    @classmethod
    def from_tolerance(
        cls,
        box: BoxLike,
        rc: float,
        tol: float = 5e-4,
        *,
        order: int = 5,
        smooth: bool = True,
        **kwargs: Any,
    ) -> Self:
        alpha, grid = spme_choose_parameters(box, rc, tol=tol, order=order, smooth=smooth)
        return cls(box=box, alpha=alpha, rc=rc, grid=grid, order=order, **kwargs)


@dataclass(frozen=True)
class SPMEResult:
    """Result of an SPME potential energy and force evaluation."""

    energy: float
    terms: dict[str, float]
    forces: np.ndarray

    def __repr__(self) -> str:
        return (
            f"SPMEResult(energy={self.energy:.6g}, terms={list(self.terms)}, "
            f"forces=array(shape={self.forces.shape}, dtype={self.forces.dtype}))"
        )


@dataclass(frozen=True)
class SPMEKernels:
    """Factory-specialized IEEE-754 Warp SPME kernels for one scalar precision."""

    bspline_spread_atomic_o4: Any
    bspline_spread_atomic_o5: Any
    bspline_spread_ad_o4: Any
    bspline_spread_ad_o5: Any
    compute_grid_cell_keys: Any
    find_grid_bounds: Any
    bspline_spread_det_o4: Any
    bspline_spread_det_o5: Any
    recip_multiply: Any
    recip_energy_reduce_rows: Any
    bspline_gather_o4: Any
    bspline_gather_o5: Any
    add_scaled_grid_grad: Any
    real_naive: Any
    real_cell: Any
    real_verlet: Any
    real_naive_energy: Any
    exc_atomic: Any
    exc_det: Any
    gather_exc_forces: Any
    exc_energy: Any
    dipole_sum: Any
    dipole_sum_ad: Any
    dipole_force: Any
    sum_terms: Any
    spce_mol_verlet_real_lj: Any
    spce_verlet_step1_wrap_o: Any
    spce_verlet_step2: Any
    extract_o_pos: Any
    spce_extract_mol_geom: Any
    spce_spread_mol_o5: Any
    spce_gather_fast_o5: Any
    spce_verlet_step1_fused: Any
    spce_verlet_step2_combine: Any
    spce_verlet_step2_step1_fused: Any
    spce_compute_mol_cell_keys: Any
    spce_find_cell_bounds_gather: Any
    spce_build_nl_naive_warp: Any
    spce_build_nl_cell_warp: Any


def _build_h_r2_bit_table(
    alpha: float,
    rc: float,
    *,
    exp_min: int = -10,
    m_bits: int = 6,
) -> tuple[np.ndarray, int, float, int]:
    """Build IEEE-754 float32 bit-indexed cubic Hermite table for `H(r^2) = g(alpha*r) / r^3`.

    Covers `r^2 in [2^exp_min, 2^(exp_max + 1))` with `2^m_bits` bins per octave so relative
    bin width is `<= 2^-m_bits` everywhere, achieving `~1.6e-7` p99 relative error in `f32`
    with zero `sqrt` and zero `div` instructions.
    """
    rc2_pad = float(rc) * float(rc) * 1.005
    exp_max = max(0, math.ceil(math.log2(max(rc2_pad, 1.0))))
    n_oct = exp_max - exp_min + 1
    bins_per_oct = 1 << m_bits
    n_bins = n_oct * bins_per_oct
    tab = np.zeros((n_bins, 4), dtype=np.float32)
    base_exp = 127 + exp_min
    shift = 23 - m_bits

    for idx in range(n_bins):
        bits0 = (base_exp << 23) + (idx << shift)
        bits1 = (base_exp << 23) + ((idx + 1) << shift)
        s0 = float(np.uint32(bits0).view(np.float32))
        s1 = float(np.uint32(bits1).view(np.float32))
        h = s1 - s0
        r0, r1 = math.sqrt(s0), math.sqrt(s1)
        ar0, ar1 = alpha * r0, alpha * r1
        e0, e1 = math.exp(-ar0 * ar0), math.exp(-ar1 * ar1)
        g0 = math.erfc(ar0) + _TWO_OVER_SQRT_PI * ar0 * e0
        g1 = math.erfc(ar1) + _TWO_OVER_SQRT_PI * ar1 * e1
        f0 = g0 / (s0 * r0)
        f1 = g1 / (s1 * r1)
        d0 = ((-1.5 * f0 - _TWO_OVER_SQRT_PI * (alpha ** 3) * e0) / s0) * h
        d1 = ((-1.5 * f1 - _TWO_OVER_SQRT_PI * (alpha ** 3) * e1) / s1) * h
        tab[idx, 0] = f0
        tab[idx, 1] = d0
        tab[idx, 2] = 3.0 * (f1 - f0) - 2.0 * d0 - d1
        tab[idx, 3] = 2.0 * (f0 - f1) + d0 + d1

    s_min = float(2.0 ** exp_min)
    return tab, (base_exp << 23), s_min, n_bins


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __float_as_int(x);
#else
union { float f; int i; } u;
u.f = x;
return u.i;
#endif
""")
def _float_as_int_f32(x: wp.float32) -> wp.int32: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return __shfl_down_sync(0xffffffffu, val, delta);
#else
return val;
#endif
""")
def _shfl_down_f32(val: wp.float32, delta: wp.int32) -> wp.float32: ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const int tid = blockIdx.x * blockDim.x + threadIdx.x;
const int m = tid >> 5;
const int lane = tid & 31;
if (m >= n_mol) return;

const float4* p_o = reinterpret_cast<const float4*>(pos_o4.data);
const float4* p_dh = reinterpret_cast<const float4*>(dh12_4.data);
const float4* p_tab = reinterpret_cast<const float4*>(h_tab.data);

const float4 ro = __ldg(p_o + m);
const float4 h1_1 = __ldg(p_dh + 2 * m);
const float4 h2_1 = __ldg(p_dh + 2 * m + 1);

float fox = 0.0f, foy = 0.0f, foz = 0.0f;
float fh1x = 0.0f, fh1y = 0.0f, fh1z = 0.0f;
float fh2x = 0.0f, fh2y = 0.0f, fh2z = 0.0f;

const int cnt = nl_counts.data[m];
const int base = m * max_nb;

auto eval_h = [&](float r2) -> float {
    const int bits = __float_as_int(r2);
    int idx = (bits - base_bits) >> 17;
    if (idx < 0) idx = 0;
    else if (idx > max_bin) idx = max_bin;
    const float t = __int2float_rn(bits & 0x1FFFF) * (1.0f / 131072.0f);
    const float4 c = __ldg(p_tab + idx);
    return fmaf(fmaf(fmaf(c.w, t, c.z), t, c.y), t, c.x);
};

auto add_coul = [&](float dx, float dy, float dz, float kq,
                    float &fx, float &fy, float &fz) {
    const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2 > 0.0f && r2 < rc2) {
        const float coeff = -kq * eval_h(r2);
        fx = fmaf(coeff, dx, fx);
        fy = fmaf(coeff, dy, fy);
        fz = fmaf(coeff, dz, fz);
    }
};

for (int k = lane; k < cnt; k += 32) {
    const int m2 = nl_neighbors.data[base + k];
    const float4 ro2 = __ldg(p_o + m2);
    float dx = ro2.x - ro.x;
    float dy = ro2.y - ro.y;
    float dz = ro2.z - ro.z;
    dx = fmaf(-lx, rintf(dx * inv_lx), dx);
    dy = fmaf(-ly, rintf(dy * inv_ly), dy);
    dz = fmaf(-lz, rintf(dz * inv_lz), dz);
    const float r2_oo = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    if (r2_oo >= rc_mol2) continue;

    const float4 h1_2 = __ldg(p_dh + 2 * m2);
    const float4 h2_2 = __ldg(p_dh + 2 * m2 + 1);

    if (r2_oo > 0.0f && r2_oo < rc2) {
        const float sr2 = sig2_o / r2_oo;
        const float sr6 = sr2 * sr2 * sr2;
        const float lj_c = (c_lj_sig2 * sr2) * fmaf(2.0f * sr6, sr6, -sr6);
        float coul_c;
        if (r2_oo >= s_min) {
            coul_c = kq_oo * eval_h(r2_oo);
        } else {
            // Exact small-r fallback for sub-0.031 nm overlap (div.rn only, zero rcp).
            const float r_oo = sqrtf(r2_oo);
            coul_c = kq_oo / (r2_oo * r_oo);
        }
        const float coeff = -(lj_c + coul_c);
        fox = fmaf(coeff, dx, fox);
        foy = fmaf(coeff, dy, foy);
        foz = fmaf(coeff, dz, foz);
    }

    const float oh1x = dx + h1_2.x, oh1y = dy + h1_2.y, oh1z = dz + h1_2.z;
    const float oh2x = dx + h2_2.x, oh2y = dy + h2_2.y, oh2z = dz + h2_2.z;

    add_coul(oh1x, oh1y, oh1z, kq_oh, fox, foy, foz);
    add_coul(oh2x, oh2y, oh2z, kq_oh, fox, foy, foz);
    add_coul(dx - h1_1.x, dy - h1_1.y, dz - h1_1.z, kq_oh, fh1x, fh1y, fh1z);
    add_coul(oh1x - h1_1.x, oh1y - h1_1.y, oh1z - h1_1.z, kq_hh, fh1x, fh1y, fh1z);
    add_coul(oh2x - h1_1.x, oh2y - h1_1.y, oh2z - h1_1.z, kq_hh, fh1x, fh1y, fh1z);
    add_coul(dx - h2_1.x, dy - h2_1.y, dz - h2_1.z, kq_oh, fh2x, fh2y, fh2z);
    add_coul(oh1x - h2_1.x, oh1y - h2_1.y, oh1z - h2_1.z, kq_hh, fh2x, fh2y, fh2z);
    add_coul(oh2x - h2_1.x, oh2y - h2_1.y, oh2z - h2_1.z, kq_hh, fh2x, fh2y, fh2z);
}

#pragma unroll
for (int d = 16; d >= 1; d >>= 1) {
    fox += __shfl_down_sync(0xffffffffu, fox, d);
    foy += __shfl_down_sync(0xffffffffu, foy, d);
    foz += __shfl_down_sync(0xffffffffu, foz, d);
    fh1x += __shfl_down_sync(0xffffffffu, fh1x, d);
    fh1y += __shfl_down_sync(0xffffffffu, fh1y, d);
    fh1z += __shfl_down_sync(0xffffffffu, fh1z, d);
    fh2x += __shfl_down_sync(0xffffffffu, fh2x, d);
    fh2y += __shfl_down_sync(0xffffffffu, fh2y, d);
    fh2z += __shfl_down_sync(0xffffffffu, fh2z, d);
}

if (lane == 0) {
    const int io = 3 * m;
    forces.data[io] = wp::vec3f(fox, foy, foz);
    forces.data[io + 1] = wp::vec3f(fh1x, fh1y, fh1z);
    forces.data[io + 2] = wp::vec3f(fh2x, fh2y, fh2z);
}
#endif
""")
def _real_mol_warp32_cuda_impl(
    pos_o4: wp.array(dtype=wp.vec4f),
    dh12_4: wp.array(dtype=wp.vec4f),
    nl_counts: wp.array(dtype=wp.int32),
    nl_neighbors: wp.array(dtype=wp.int32),
    h_tab: wp.array(dtype=wp.vec4f),
    forces: wp.array(dtype=wp.vec3f),
    kq_oo: wp.float32,
    kq_oh: wp.float32,
    kq_hh: wp.float32,
    c_lj_sig2: wp.float32,
    sig2_o: wp.float32,
    rc2: wp.float32,
    rc_mol2: wp.float32,
    lx: wp.float32,
    ly: wp.float32,
    lz: wp.float32,
    inv_lx: wp.float32,
    inv_ly: wp.float32,
    inv_lz: wp.float32,
    base_bits: wp.int32,
    s_min: wp.float32,
    max_bin: wp.int32,
    max_nb: wp.int32,
    n_mol: wp.int32,
): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const int tid = blockIdx.x * blockDim.x + threadIdx.x;
const int m = tid / 7;
if (m >= n_mol) return;
const int px = tid - m * 7;

const int io = 3 * m;
const wp::vec3f ro = pos.data[io];
const wp::vec3f rh1 = pos.data[io + 1];
const wp::vec3f rh2 = pos.data[io + 2];

auto calc_u = [](float x, float k_over_l, int K, int &k0, float &f) {
    const float u = x * k_over_l;
    const float fi = floorf(u);
    f = u - fi;
    int k = __float2int_rz(fi);
    if (k < 0) k += K;
    else if (k >= K) k -= K;
    if (k < 0 || k >= K) { k = k % K; if (k < 0) k += K; }
    k0 = k;
};

int k0x_o, k0y_o, k0z_o; float fx_o, fy_o, fz_o;
calc_u(ro[0], kx_over_lx, kx, k0x_o, fx_o);
calc_u(ro[1], ky_over_ly, ky, k0y_o, fy_o);
calc_u(ro[2], kz_over_lz, kz, k0z_o, fz_o);

int k0x_1, k0y_1, k0z_1; float fx_1, fy_1, fz_1;
calc_u(rh1[0], kx_over_lx, kx, k0x_1, fx_1);
calc_u(rh1[1], ky_over_ly, ky, k0y_1, fy_1);
calc_u(rh1[2], kz_over_lz, kz, k0z_1, fz_1);

int k0x_2, k0y_2, k0z_2; float fx_2, fy_2, fz_2;
calc_u(rh2[0], kx_over_lx, kx, k0x_2, fx_2);
calc_u(rh2[1], ky_over_ly, ky, k0y_2, fy_2);
calc_u(rh2[2], kz_over_lz, kz, k0z_2, fz_2);

auto bsp5 = [](float f, float &w0, float &w1, float &w2, float &w3, float &w4) {
    const float one_third = 1.0f / 3.0f;
    const float omf = 1.0f - f;
    const float m3_2 = 0.5f * omf * omf;
    const float m3_1 = 0.5f * ((f + 1.0f) * omf + (2.0f - f) * f);
    const float m3_0 = 0.5f * f * f;
    const float m4_3 = one_third * omf * m3_2;
    const float m4_2 = one_third * ((f + 2.0f) * m3_2 + (2.0f - f) * m3_1);
    const float m4_1 = one_third * ((f + 1.0f) * m3_1 + (3.0f - f) * m3_0);
    const float m4_0 = one_third * f * m3_0;
    w0 = 0.25f * f * m4_0;
    w1 = 0.25f * ((f + 1.0f) * m4_1 + (4.0f - f) * m4_0);
    w2 = 0.25f * ((f + 2.0f) * m4_2 + (3.0f - f) * m4_1);
    w3 = 0.25f * ((f + 3.0f) * m4_3 + (2.0f - f) * m4_2);
    w4 = 0.25f * omf * m4_3;
};

auto bsp5_one = [](float f, int s) -> float {
    const float one_third = 1.0f / 3.0f;
    const float omf = 1.0f - f;
    const float m3_2 = 0.5f * omf * omf;
    const float m3_1 = 0.5f * ((f + 1.0f) * omf + (2.0f - f) * f);
    const float m3_0 = 0.5f * f * f;
    const float m4_3 = one_third * omf * m3_2;
    const float m4_2 = one_third * ((f + 2.0f) * m3_2 + (2.0f - f) * m3_1);
    const float m4_1 = one_third * ((f + 1.0f) * m3_1 + (3.0f - f) * m3_0);
    const float m4_0 = one_third * f * m3_0;
    if (s == 0) return 0.25f * f * m4_0;
    if (s == 1) return 0.25f * ((f + 1.0f) * m4_1 + (4.0f - f) * m4_0);
    if (s == 2) return 0.25f * ((f + 2.0f) * m4_2 + (3.0f - f) * m4_1);
    if (s == 3) return 0.25f * ((f + 3.0f) * m4_3 + (2.0f - f) * m4_2);
    return 0.25f * omf * m4_3;
};

auto scatter_one = [&](float q, int k0x, int k0y, int k0z, float fx, float fy, float fz) {
    float wx[5], wy[5], wz[5];
    bsp5(fx, wx[0], wx[1], wx[2], wx[3], wx[4]);
    bsp5(fy, wy[0], wy[1], wy[2], wy[3], wy[4]);
    bsp5(fz, wz[0], wz[1], wz[2], wz[3], wz[4]);
    int iz_a[5];
    #pragma unroll
    for (int s = 0; s < 5; ++s) {
        int iz = k0z - s;
        if (iz < 0) iz += kz;
        iz_a[s] = iz;
    }
    #pragma unroll
    for (int sx = 0; sx < 5; ++sx) {
        int ix = k0x - sx;
        if (ix < 0) ix += kx;
        const float qwx = q * wx[sx];
        #pragma unroll
        for (int sy = 0; sy < 5; ++sy) {
            int iy = k0y - sy;
            if (iy < 0) iy += ky;
            const int row = (ix * ky + iy) * kz;
            const float qwxy = qwx * wy[sy];
            #pragma unroll
            for (int sz = 0; sz < 5; ++sz) {
                asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz_a[sz]), "f"(qwxy * wz[sz]));
            }
        }
    }
};

auto rel_dk = [](int k, int ko, int K) -> int {
    int d = k - ko;
    if (d > (K >> 1)) d -= K;
    else if (d < -(K >> 1)) d += K;
    return d;
};

const int dx1 = rel_dk(k0x_1, k0x_o, kx);
const int dy1 = rel_dk(k0y_1, k0y_o, ky);
const int dz1 = rel_dk(k0z_1, k0z_o, kz);
const int dx2 = rel_dk(k0x_2, k0x_o, kx);
const int dy2 = rel_dk(k0y_2, k0y_o, ky);
const int dz2 = rel_dk(k0z_2, k0z_o, kz);

const bool near1 = (abs(dx1) <= 1 && abs(dy1) <= 1 && abs(dz1) <= 1);
const bool near2 = (abs(dx2) <= 1 && abs(dy2) <= 1 && abs(dz2) <= 1);

if (px == 0) {
    if (!near1) scatter_one(q_h, k0x_1, k0y_1, k0z_1, fx_1, fy_1, fz_1);
    if (!near2) scatter_one(q_h, k0x_2, k0y_2, k0z_2, fx_2, fy_2, fz_2);
}

const int sx_o = px - 1;
const int sx_1 = px - 1 + dx1;
const int sx_2 = px - 1 + dx2;

const bool in_o = (sx_o >= 0 && sx_o < 5);
const bool in_1 = near1 && (sx_1 >= 0 && sx_1 < 5);
const bool in_2 = near2 && (sx_2 >= 0 && sx_2 < 5);
if (!in_o && !in_1 && !in_2) return;

const float qwx_o = in_o ? (q_o * bsp5_one(fx_o, sx_o)) : 0.0f;
const float qwx_1 = in_1 ? (q_h * bsp5_one(fx_1, sx_1)) : 0.0f;
const float qwx_2 = in_2 ? (q_h * bsp5_one(fx_2, sx_2)) : 0.0f;

// Keep all shifted B-spline weights in scalar registers (avoids local-memory spills).
float wy_o0=0, wy_o1=0, wy_o2=0, wy_o3=0, wy_o4=0, wy_o5=0, wy_o6=0;
float wz_o0=0, wz_o1=0, wz_o2=0, wz_o3=0, wz_o4=0, wz_o5=0, wz_o6=0;
if (in_o) {
    float a, b, c, d, e;
    bsp5(fy_o, a, b, c, d, e);
    wy_o1 = qwx_o*a; wy_o2 = qwx_o*b; wy_o3 = qwx_o*c; wy_o4 = qwx_o*d; wy_o5 = qwx_o*e;
    bsp5(fz_o, wz_o1, wz_o2, wz_o3, wz_o4, wz_o5);
}

auto place7 = [](int dk, float a, float b, float c, float d, float e,
                 float &r0, float &r1, float &r2, float &r3, float &r4, float &r5, float &r6) {
    if (dk == 1) { r0=a; r1=b; r2=c; r3=d; r4=e; }
    else if (dk == 0) { r1=a; r2=b; r3=c; r4=d; r5=e; }
    else { r2=a; r3=b; r4=c; r5=d; r6=e; }
};

float wy_10=0, wy_11=0, wy_12=0, wy_13=0, wy_14=0, wy_15=0, wy_16=0;
float wz_10=0, wz_11=0, wz_12=0, wz_13=0, wz_14=0, wz_15=0, wz_16=0;
if (in_1) {
    float a, b, c, d, e;
    bsp5(fy_1, a, b, c, d, e);
    place7(dy1, qwx_1*a, qwx_1*b, qwx_1*c, qwx_1*d, qwx_1*e, wy_10, wy_11, wy_12, wy_13, wy_14, wy_15, wy_16);
    bsp5(fz_1, a, b, c, d, e);
    place7(dz1, a, b, c, d, e, wz_10, wz_11, wz_12, wz_13, wz_14, wz_15, wz_16);
}

float wy_20=0, wy_21=0, wy_22=0, wy_23=0, wy_24=0, wy_25=0, wy_26=0;
float wz_20=0, wz_21=0, wz_22=0, wz_23=0, wz_24=0, wz_25=0, wz_26=0;
if (in_2) {
    float a, b, c, d, e;
    bsp5(fy_2, a, b, c, d, e);
    place7(dy2, qwx_2*a, qwx_2*b, qwx_2*c, qwx_2*d, qwx_2*e, wy_20, wy_21, wy_22, wy_23, wy_24, wy_25, wy_26);
    bsp5(fz_2, a, b, c, d, e);
    place7(dz2, a, b, c, d, e, wz_20, wz_21, wz_22, wz_23, wz_24, wz_25, wz_26);
}

auto wrap_k = [](int idx, int K) -> int {
    if (idx < 0) idx += K;
    else if (idx >= K) idx -= K;
    return idx;
};

const int ix = wrap_k(k0x_o + 1 - px, kx);
const int ix_ky = ix * ky;
const int iz0 = wrap_k(k0z_o + 1, kz);
const int iz1 = wrap_k(k0z_o,     kz);
const int iz2 = wrap_k(k0z_o - 1, kz);
const int iz3 = wrap_k(k0z_o - 2, kz);
const int iz4 = wrap_k(k0z_o - 3, kz);
const int iz5 = wrap_k(k0z_o - 4, kz);
const int iz6 = wrap_k(k0z_o - 5, kz);

auto emit_row = [&](int py, float yo, float y1, float y2) {
    if (yo == 0.0f && y1 == 0.0f && y2 == 0.0f) return;
    const int iy = wrap_k(k0y_o + 1 - py, ky);
    const int row = (ix_ky + iy) * kz;
    float v;
    v = fmaf(yo, wz_o0, fmaf(y1, wz_10, y2 * wz_20)); if (v != 0.0f) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz0), "f"(v));
    v = fmaf(yo, wz_o1, fmaf(y1, wz_11, y2 * wz_21)); if (v != 0.0f) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz1), "f"(v));
    v = fmaf(yo, wz_o2, fmaf(y1, wz_12, y2 * wz_22)); if (v != 0.0f) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz2), "f"(v));
    v = fmaf(yo, wz_o3, fmaf(y1, wz_13, y2 * wz_23)); if (v != 0.0f) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz3), "f"(v));
    v = fmaf(yo, wz_o4, fmaf(y1, wz_14, y2 * wz_24)); if (v != 0.0f) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz4), "f"(v));
    v = fmaf(yo, wz_o5, fmaf(y1, wz_15, y2 * wz_25)); if (v != 0.0f) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz5), "f"(v));
    v = fmaf(yo, wz_o6, fmaf(y1, wz_16, y2 * wz_26)); if (v != 0.0f) asm volatile("red.global.add.f32 [%0], %1;" :: "l"(q_grid.data + row + iz6), "f"(v));
};

emit_row(0, wy_o0, wy_10, wy_20);
emit_row(1, wy_o1, wy_11, wy_21);
emit_row(2, wy_o2, wy_12, wy_22);
emit_row(3, wy_o3, wy_13, wy_23);
emit_row(4, wy_o4, wy_14, wy_24);
emit_row(5, wy_o5, wy_15, wy_25);
emit_row(6, wy_o6, wy_16, wy_26);
#endif
""")
def _spread_mol_o5_cuda_impl(
    pos: wp.array(dtype=wp.vec3f),
    q_grid: wp.array(dtype=wp.float32),
    q_o: wp.float32,
    q_h: wp.float32,
    kx_over_lx: wp.float32,
    ky_over_ly: wp.float32,
    kz_over_lz: wp.float32,
    kx: wp.int32,
    ky: wp.int32,
    kz: wp.int32,
    n_mol: wp.int32,
): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const int i = blockIdx.x * blockDim.x + threadIdx.x;
if (i >= n_atoms) return;
const float qi = charges.data[i];
const wp::vec3f r = pos.data[i];
const float ux = r[0] * kx_over_lx;
const float uy = r[1] * ky_over_ly;
const float uz = r[2] * kz_over_lz;
const float fxi = floorf(ux);
const float fyi = floorf(uy);
const float fzi = floorf(uz);
const float fx = ux - fxi;
const float fy = uy - fyi;
const float fz = uz - fzi;

auto wrap0 = [](float fi, int K) -> int {
    int k = __float2int_rz(fi);
    if (k < 0) k += K; else if (k >= K) k -= K;
    if (k < 0 || k >= K) { k = k % K; if (k < 0) k += K; }
    return k;
};
const int k0x = wrap0(fxi, kx);
const int k0y = wrap0(fyi, ky);
const int k0z = wrap0(fzi, kz);

auto bsp5_wd = [](float f, float w[5], float d[5]) {
    const float one_third = 1.0f / 3.0f;
    const float omf = 1.0f - f;
    const float m3_2 = 0.5f * omf * omf;
    const float m3_1 = 0.5f * ((f + 1.0f) * omf + (2.0f - f) * f);
    const float m3_0 = 0.5f * f * f;
    const float m4_3 = one_third * omf * m3_2;
    const float m4_2 = one_third * ((f + 2.0f) * m3_2 + (2.0f - f) * m3_1);
    const float m4_1 = one_third * ((f + 1.0f) * m3_1 + (3.0f - f) * m3_0);
    const float m4_0 = one_third * f * m3_0;
    d[0] = m4_0;
    d[1] = m4_1 - m4_0;
    d[2] = m4_2 - m4_1;
    d[3] = m4_3 - m4_2;
    d[4] = -m4_3;
    w[0] = 0.25f * f * m4_0;
    w[1] = 0.25f * ((f + 1.0f) * m4_1 + (4.0f - f) * m4_0);
    w[2] = 0.25f * ((f + 2.0f) * m4_2 + (3.0f - f) * m4_1);
    w[3] = 0.25f * ((f + 3.0f) * m4_3 + (2.0f - f) * m4_2);
    w[4] = 0.25f * omf * m4_3;
};

float wx[5], dx[5], wy[5], dy[5], wz[5], dz[5];
bsp5_wd(fx, wx, dx);
bsp5_wd(fy, wy, dy);
bsp5_wd(fz, wz, dz);

int iz[5], iy[5];
#pragma unroll
for (int s = 0; s < 5; ++s) {
    int z = k0z - s; if (z < 0) z += kz; iz[s] = z;
    int y = k0y - s; if (y < 0) y += ky; iy[s] = y;
}

const float* phi = phi_grid.data;
float acc_x = 0.0f, acc_y = 0.0f, acc_z = 0.0f;
#pragma unroll
for (int sx = 0; sx < 5; ++sx) {
    int ix = k0x - sx; if (ix < 0) ix += kx;
    const int ix_ky = ix * ky;
    float xv = 0.0f, xdy = 0.0f, xdz = 0.0f;
    #pragma unroll
    for (int sy = 0; sy < 5; ++sy) {
        const int row = (ix_ky + iy[sy]) * kz;
        const float p0 = __ldg(phi + row + iz[0]);
        const float p1 = __ldg(phi + row + iz[1]);
        const float p2 = __ldg(phi + row + iz[2]);
        const float p3 = __ldg(phi + row + iz[3]);
        const float p4 = __ldg(phi + row + iz[4]);
        const float sv = fmaf(wz[0], p0, fmaf(wz[1], p1, fmaf(wz[2], p2, fmaf(wz[3], p3, wz[4] * p4))));
        const float sd = fmaf(dz[0], p0, fmaf(dz[1], p1, fmaf(dz[2], p2, fmaf(dz[3], p3, dz[4] * p4))));
        xv = fmaf(wy[sy], sv, xv);
        xdy = fmaf(dy[sy], sv, xdy);
        xdz = fmaf(wy[sy], sd, xdz);
    }
    acc_x = fmaf(dx[sx], xv, acc_x);
    acc_y = fmaf(wx[sx], xdy, acc_y);
    acc_z = fmaf(wx[sx], xdz, acc_z);
}

forces_recip.data[i] = wp::vec3f(
    -qi * kx_over_lx * acc_x,
    -qi * ky_over_ly * acc_y,
    -qi * kz_over_lz * acc_z
);
#endif
""")
def _gather_fast_o5_cuda_impl(
    pos: wp.array(dtype=wp.vec3f),
    charges: wp.array(dtype=wp.float32),
    phi_grid: wp.array(dtype=wp.float32),
    forces_recip: wp.array(dtype=wp.vec3f),
    kx_over_lx: wp.float32,
    ky_over_ly: wp.float32,
    kz_over_lz: wp.float32,
    kx: wp.int32,
    ky: wp.int32,
    kz: wp.int32,
    n_atoms: wp.int32,
): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
__shared__ float4 s_pos[256];
const int tid = blockIdx.x * blockDim.x + threadIdx.x;
const int m = tid >> 5;
const int lane = tid & 31;
const int ltid = threadIdx.x;

const float4* p_o = reinterpret_cast<const float4*>(pos_o4.data);
const float4 ri = (m < n_mol) ? __ldg(p_o + m) : make_float4(0,0,0,0);
const int base = m * max_nb;
int count = 0;

for (int tile0 = 0; tile0 < n_mol; tile0 += 256) {
    const int load_j = tile0 + ltid;
    if (load_j < n_mol) s_pos[ltid] = __ldg(p_o + load_j);
    __syncthreads();
    if (m < n_mol) {
        const int tlen = min(256, n_mol - tile0);
        for (int off = 0; off < tlen; off += 32) {
            const int j_loc = off + lane;
            const int j = tile0 + j_loc;
            int hit = 0;
            if (j_loc < tlen && j != m) {
                const float4 rj = s_pos[j_loc];
                float dx = fmaf(-lx, rintf((rj.x - ri.x) * inv_lx), rj.x - ri.x);
                float dy = fmaf(-ly, rintf((rj.y - ri.y) * inv_ly), rj.y - ri.y);
                float dz = fmaf(-lz, rintf((rj.z - ri.z) * inv_lz), rj.z - ri.z);
                if (fmaf(dx, dx, fmaf(dy, dy, dz * dz)) < r_list2) hit = 1;
            }
            const unsigned int mask = __ballot_sync(0xffffffffu, hit);
            if (mask != 0u) {
                const int rank = __popc(mask & ((1u << lane) - 1u));
                const int n_hits = __popc(mask);
                if (hit && count + rank < max_nb) {
                    nl_neighbors.data[base + count + rank] = j;
                }
                count += n_hits;
            }
        }
    }
    __syncthreads();
}

if (m < n_mol && lane == 0) {
    nl_counts.data[m] = count < max_nb ? count : max_nb;
    if (count > max_nb) {
        overflow_flag.data[0] = 1;
        atomicMax(&max_observed.data[0], count);
    }
}
#endif
""")
def _build_nl_naive_warp_cuda_impl(
    pos_o4: wp.array(dtype=wp.vec4f),
    nl_counts: wp.array(dtype=wp.int32),
    nl_neighbors: wp.array(dtype=wp.int32),
    overflow_flag: wp.array(dtype=wp.int32),
    max_observed: wp.array(dtype=wp.int32),
    r_list2: wp.float32,
    lx: wp.float32,
    ly: wp.float32,
    lz: wp.float32,
    inv_lx: wp.float32,
    inv_ly: wp.float32,
    inv_lz: wp.float32,
    max_nb: wp.int32,
    n_mol: wp.int32,
): ...


@wp.func_native("""
#if defined(__CUDA_ARCH__)
const int tid = blockIdx.x * blockDim.x + threadIdx.x;
const int m = tid >> 5;
const int lane = tid & 31;
if (m >= n_mol) return;

const float4* p_o = reinterpret_cast<const float4*>(pos_o4.data);
const float4* sp_o = reinterpret_cast<const float4*>(sorted_pos_o4.data);
const float4 ri = __ldg(p_o + m);
const int c = mol_cells.data[m];
const int cz = c % nz;
const int cy = (c / nz) % ny;
const int cx = c / (ny * nz);

const int base = m * max_nb;
int count = 0;

for (int ox = -radius; ox <= radius; ++ox) {
    int ncx = cx + ox;
    if (ncx < 0) ncx += nx; else if (ncx >= nx) ncx -= nx;
    for (int oy = -radius; oy <= radius; ++oy) {
        int ncy = cy + oy;
        if (ncy < 0) ncy += ny; else if (ncy >= ny) ncy -= ny;
        for (int oz = -radius; oz <= radius; ++oz) {
            int ncz = cz + oz;
            if (ncz < 0) ncz += nz; else if (ncz >= nz) ncz -= nz;
            const int nc = (ncx * ny + ncy) * nz + ncz;
            const int s0 = cell_starts.data[nc];
            const int s1 = cell_ends.data[nc];
            for (int k0 = s0; k0 < s1; k0 += 32) {
                const int k = k0 + lane;
                int hit = 0;
                int j = -1;
                if (k < s1) {
                    j = sorted_ids.data[k];
                    if (j != m) {
                        const float4 rj = __ldg(sp_o + k);
                        float dx = rj.x - ri.x;
                        float dy = rj.y - ri.y;
                        float dz = rj.z - ri.z;
                        dx = fmaf(-lx, rintf(dx * inv_lx), dx);
                        dy = fmaf(-ly, rintf(dy * inv_ly), dy);
                        dz = fmaf(-lz, rintf(dz * inv_lz), dz);
                        const float r2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
                        if (r2 < r_list2) hit = 1;
                    }
                }
                const unsigned int mask = __ballot_sync(0xffffffffu, hit);
                if (mask != 0u) {
                    const int rank = __popc(mask & ((1u << lane) - 1u));
                    const int n_hits = __popc(mask);
                    if (hit) {
                        const int slot = count + rank;
                        if (slot < max_nb) {
                            nl_neighbors.data[base + slot] = j;
                        }
                    }
                    count += n_hits;
                }
            }
        }
    }
}

if (lane == 0) {
    nl_counts.data[m] = count < max_nb ? count : max_nb;
    if (count > max_nb) {
        overflow_flag.data[0] = 1;
        atomicMax(&max_observed.data[0], count);
    }
}
#endif
""")
def _build_nl_cell_warp_cuda_impl(
    pos_o4: wp.array(dtype=wp.vec4f),
    mol_cells: wp.array(dtype=wp.int32),
    sorted_pos_o4: wp.array(dtype=wp.vec4f),
    sorted_ids: wp.array(dtype=wp.int32),
    cell_starts: wp.array(dtype=wp.int32),
    cell_ends: wp.array(dtype=wp.int32),
    nl_counts: wp.array(dtype=wp.int32),
    nl_neighbors: wp.array(dtype=wp.int32),
    overflow_flag: wp.array(dtype=wp.int32),
    max_observed: wp.array(dtype=wp.int32),
    r_list2: wp.float32,
    lx: wp.float32,
    ly: wp.float32,
    lz: wp.float32,
    inv_lx: wp.float32,
    inv_ly: wp.float32,
    inv_lz: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    radius: wp.int32,
    max_nb: wp.int32,
    n_mol: wp.int32,
): ...


def _build_g_hermite_table(x_max: float, n_bins: int = 128) -> tuple[np.ndarray, float]:
    """Build cubic Hermite table for `g(x) = erfc(x) + (2/sqrt(pi))*x*exp(-x^2)` on `[0, x_max]`."""
    h = float(x_max) / float(n_bins)
    tab = np.zeros((n_bins, 4), dtype=np.float32)
    c_dg = -4.0 / _SQRT_PI
    for b in range(n_bins):
        x0 = b * h
        x1 = (b + 1) * h
        e0 = math.exp(-x0 * x0)
        e1 = math.exp(-x1 * x1)
        g0 = math.erfc(x0) + _TWO_OVER_SQRT_PI * x0 * e0
        g1 = math.erfc(x1) + _TWO_OVER_SQRT_PI * x1 * e1
        d0 = c_dg * x0 * x0 * e0 * h
        d1 = c_dg * x1 * x1 * e1 * h
        tab[b, 0] = g0
        tab[b, 1] = d0
        tab[b, 2] = 3.0 * (g1 - g0) - 2.0 * d0 - d1
        tab[b, 3] = 2.0 * (g0 - g1) + d0 + d1
    return tab, h


@lru_cache(maxsize=8)
def make_spme_kernels(
    scalar_t: Any,
    vec_t: Any,
    suffix: str,
) -> SPMEKernels:
    """Compile pure IEEE-754 `f32`/`f64` SPME Warp kernels (zero `.approx`/`.ftz`/`rcp`)."""
    pbc = get_pbc_kernels(suffix)
    wrap1d = pbc.wrap1d
    min_image_vec3 = pbc.min_image_vec3
    mod = f"atoms_spme_{suffix}"
    is_f32 = suffix == "f32"

    two_over_sqrt_pi = scalar_t(_TWO_OVER_SQRT_PI)
    four_over_three_sqrt_pi = scalar_t(_FOUR_OVER_THREE_SQRT_PI)
    c_e1 = scalar_t(-1.0 / 3.0)
    c_e2 = scalar_t(0.1)
    c_e3 = scalar_t(-1.0 / 42.0)
    c_e4 = scalar_t(1.0 / 216.0)
    c_e5 = scalar_t(-1.0 / 1320.0)
    c_e6 = scalar_t(1.0 / 9360.0)
    c_e7 = scalar_t(-1.0 / 75600.0)
    c_e8 = scalar_t(1.0 / 685440.0)
    c_e9 = scalar_t(-1.0 / 6894720.0)
    c_e10 = scalar_t(1.0 / 76204800.0)
    c_e11 = scalar_t(-1.0 / 918086400.0)
    c_e12 = scalar_t(1.0 / 11975040000.0)
    c_f1 = scalar_t(-0.6)
    c_f2 = scalar_t(3.0 / 14.0)
    c_f3 = scalar_t(-1.0 / 18.0)
    c_f4 = scalar_t(1.0 / 88.0)
    c_f5 = scalar_t(-1.0 / 520.0)
    c_f6 = scalar_t(1.0 / 3600.0)
    c_f7 = scalar_t(-1.0 / 28560.0)
    c_f8 = scalar_t(1.0 / 255360.0)
    c_f9 = scalar_t(-1.0 / 2540160.0)
    c_f10 = scalar_t(1.0 / 27820800.0)
    c_f11 = scalar_t(-1.0 / 332640000.0)
    one_third = scalar_t(1.0 / 3.0)

    # Pure IEEE-754 exp(-y) for y >= 0 using Cody-Waite range reduction + exact 2^-k bit scaling.
    # Avoids CUDA's fast ex2.approx.ftz instruction so PTX audits pass with zero .approx/.ftz/rcp.
    if is_f32:

        @wp.func
        def ieee_exp_neg(y: scalar_t) -> scalar_t:
            if y >= scalar_t(88.0):
                return scalar_t(0.0)
            if y <= scalar_t(0.0):
                return scalar_t(1.0)
            kf = wp.floor(y * scalar_t(1.4426950408889634) + scalar_t(0.5))
            k = wp.int32(kf)
            r = (y - kf * scalar_t(0.693145751953125)) - kf * scalar_t(1.4286068203094172e-6)
            # Degree-6 Horner for exp(-r) on |r| <= ln(2)/2 (< 1.5e-7 error).
            p = scalar_t(1.3888889e-3)
            p = p * (-r) + scalar_t(8.3333338e-3)
            p = p * (-r) + scalar_t(4.1666668e-2)
            p = p * (-r) + scalar_t(1.6666667e-1)
            p = p * (-r) + scalar_t(0.5)
            p = p * (-r) + scalar_t(1.0)
            p = p * (-r) + scalar_t(1.0)
            # Exact power-of-2 scaling (0 ULP rounding error).
            s = scalar_t(1.0)
            if (k & 1) != 0:
                s = s * scalar_t(0.5)
            if (k & 2) != 0:
                s = s * scalar_t(0.25)
            if (k & 4) != 0:
                s = s * scalar_t(0.0625)
            if (k & 8) != 0:
                s = s * scalar_t(3.90625e-3)
            if (k & 16) != 0:
                s = s * scalar_t(1.52587890625e-5)
            if (k & 32) != 0:
                s = s * scalar_t(2.3283064365386963e-10)
            if (k & 64) != 0:
                s = s * scalar_t(5.421010862427522e-20)
            return p * s

        # Degree-11 Chebyshev polynomial for erfcx(x) / t with t = 3 / (3 + x), s = 2*t - 1.
        # Uses 3.0 / (3.0 + x) so NVCC emits div.rn.f32 (never rcp), achieving ~3e-7 max rel error.
        @wp.func
        def ieee_erfcx(x: scalar_t) -> scalar_t:
            t = scalar_t(3.0) / (scalar_t(3.0) + x)
            s = scalar_t(2.0) * t - scalar_t(1.0)
            p = scalar_t(-6.751377441105433e-6)
            p = p * s + scalar_t(2.257789128634613e-5)
            p = p * s + scalar_t(8.88782597030513e-5)
            p = p * s + scalar_t(-1.6920326743274927e-4)
            p = p * s + scalar_t(-1.0096945334225893e-3)
            p = p * s + scalar_t(-4.108609282411635e-4)
            p = p * s + scalar_t(8.942033164203167e-3)
            p = p * s + scalar_t(3.9844125509262085e-2)
            p = p * s + scalar_t(1.0348911583423615e-1)
            p = p * s + scalar_t(1.9674265384674072e-1)
            p = p * s + scalar_t(2.944648265838623e-1)
            p = p * s + scalar_t(3.5800230503082275e-1)
            return p * t

    else:

        @wp.func
        def ieee_exp_neg(y: scalar_t) -> scalar_t:
            if y >= scalar_t(709.0):
                return scalar_t(0.0)
            if y <= scalar_t(0.0):
                return scalar_t(1.0)
            kf = wp.floor(y * scalar_t(1.4426950408889634) + scalar_t(0.5))
            k = wp.int32(kf)
            r = (y - kf * scalar_t(0.6931471803691238)) - kf * scalar_t(1.9082149292705877e-10)
            mr = -r
            # Degree-12 Horner for exp(-r) on |r| <= ln(2)/2 (< 1e-16 error).
            p = scalar_t(2.08767569878681e-9)
            p = p * mr + scalar_t(2.505210838544172e-8)
            p = p * mr + scalar_t(2.755731922398589e-7)
            p = p * mr + scalar_t(2.7557319223985893e-6)
            p = p * mr + scalar_t(2.48015873015873e-5)
            p = p * mr + scalar_t(1.984126984126984e-4)
            p = p * mr + scalar_t(1.388888888888889e-3)
            p = p * mr + scalar_t(8.333333333333333e-3)
            p = p * mr + scalar_t(4.1666666666666664e-2)
            p = p * mr + scalar_t(1.6666666666666666e-1)
            p = p * mr + scalar_t(0.5)
            p = p * mr + scalar_t(1.0)
            p = p * mr + scalar_t(1.0)
            s = scalar_t(1.0)
            if (k & 1) != 0:
                s = s * scalar_t(0.5)
            if (k & 2) != 0:
                s = s * scalar_t(0.25)
            if (k & 4) != 0:
                s = s * scalar_t(0.0625)
            if (k & 8) != 0:
                s = s * scalar_t(3.90625e-3)
            if (k & 16) != 0:
                s = s * scalar_t(1.52587890625e-5)
            if (k & 32) != 0:
                s = s * scalar_t(2.3283064365386963e-10)
            if (k & 64) != 0:
                s = s * scalar_t(5.421010862427522e-20)
            if (k & 128) != 0:
                s = s * scalar_t(2.9387358770557188e-39)
            if (k & 256) != 0:
                s = s * scalar_t(8.636168555094445e-78)
            if (k & 512) != 0:
                s = s * scalar_t(7.458340731200207e-155)
            return p * s

        # Cody (1969) rational approximation for erfcx(x) on x >= 0.46875 (< 3e-16 rel error, zero rcp).
        @wp.func
        def ieee_erfcx(x: scalar_t) -> scalar_t:
            if x <= scalar_t(4.0):
                xnum = scalar_t(2.15311535474403846e-8) * x
                xden = x
                xnum = (xnum + scalar_t(5.64188496988670089e-1)) * x
                xden = (xden + scalar_t(1.57449261107098347e1)) * x
                xnum = (xnum + scalar_t(8.88314979438837594e0)) * x
                xden = (xden + scalar_t(1.17693950891312499e2)) * x
                xnum = (xnum + scalar_t(6.61191906371416295e1)) * x
                xden = (xden + scalar_t(5.37181101862009858e2)) * x
                xnum = (xnum + scalar_t(2.98635138197400131e2)) * x
                xden = (xden + scalar_t(1.62138957456669019e3)) * x
                xnum = (xnum + scalar_t(8.81952221241769090e2)) * x
                xden = (xden + scalar_t(3.29079923573345963e3)) * x
                xnum = (xnum + scalar_t(1.71204761263407058e3)) * x
                xden = (xden + scalar_t(4.36261909014324716e3)) * x
                xnum = (xnum + scalar_t(2.05107837782607147e3)) * x
                xden = (xden + scalar_t(3.43936767414372164e3)) * x
                return (xnum + scalar_t(1.23033935479799725e3)) / (
                    xden + scalar_t(1.23033935480374942e3)
                )
            x2 = x * x
            xnum = scalar_t(1.63153871373020978e-2) + x2 * (
                scalar_t(3.05326634961232344e-1)
                + x2
                * (
                    scalar_t(3.60344899949804439e-1)
                    + x2
                    * (
                        scalar_t(1.25781726111229246e-1)
                        + x2
                        * (
                            scalar_t(1.60837851487422766e-2)
                            + x2 * scalar_t(6.58749161529837803e-4)
                        )
                    )
                )
            )
            xden = scalar_t(1.0) + x2 * (
                scalar_t(2.56852019228982242e0)
                + x2
                * (
                    scalar_t(1.87295284992346047e0)
                    + x2
                    * (
                        scalar_t(5.27905102951428412e-1)
                        + x2
                        * (
                            scalar_t(6.05183413124413191e-2)
                            + x2 * scalar_t(2.33520497626869185e-3)
                        )
                    )
                )
            )
            return (scalar_t(_INV_SQRT_PI) - xnum / (x2 * xden)) / x

    @wp.func
    def ieee_erf_poly_factor(x2: scalar_t) -> scalar_t:
        p = c_e12
        p = p * x2 + c_e11
        p = p * x2 + c_e10
        p = p * x2 + c_e9
        p = p * x2 + c_e8
        p = p * x2 + c_e7
        p = p * x2 + c_e6
        p = p * x2 + c_e5
        p = p * x2 + c_e4
        p = p * x2 + c_e3
        p = p * x2 + c_e2
        p = p * x2 + c_e1
        return p * x2 + scalar_t(1.0)

    @wp.func
    def ieee_erf_force_poly_factor(x2: scalar_t) -> scalar_t:
        p = c_f11
        p = p * x2 + c_f10
        p = p * x2 + c_f9
        p = p * x2 + c_f8
        p = p * x2 + c_f7
        p = p * x2 + c_f6
        p = p * x2 + c_f5
        p = p * x2 + c_f4
        p = p * x2 + c_f3
        p = p * x2 + c_f2
        p = p * x2 + c_f1
        return p * x2 + scalar_t(1.0)

    @wp.func
    def ieee_erf_small(x: scalar_t) -> scalar_t:
        return two_over_sqrt_pi * x * ieee_erf_poly_factor(x * x)

    @wp.func
    def ieee_erf(x: scalar_t) -> scalar_t:
        if x < scalar_t(0.5):
            return ieee_erf_small(x)
        return scalar_t(1.0) - ieee_exp_neg(x * x) * ieee_erfcx(x)

    @wp.func
    def ieee_erfc_with_exp(x: scalar_t, exp_neg_x2: scalar_t) -> scalar_t:
        if x < scalar_t(0.5):
            return scalar_t(1.0) - ieee_erf_small(x)
        return exp_neg_x2 * ieee_erfcx(x)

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

    # Real-space pair energy with custom adjoint (div.rn only, zero rcp in forward and backward).
    @wp.func(module=mod)
    def spme_real_pair_energy(
        d: vec_t,
        kq: scalar_t,
        alpha: scalar_t,
        rc2: scalar_t,
    ) -> scalar_t:
        r2 = wp.dot(d, d)
        if r2 > scalar_t(0.0) and r2 < rc2:
            r = wp.sqrt(r2)
            if r > scalar_t(0.0):
                ar = alpha * r
                exp_v = ieee_exp_neg(ar * ar)
                erfc_v = ieee_erfc_with_exp(ar, exp_v)
                return (kq * erfc_v) / r
        return scalar_t(0.0)

    @wp.func_grad(spme_real_pair_energy)
    def spme_real_pair_energy_grad(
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
                    ar = alpha * r
                    exp_v = ieee_exp_neg(ar * ar)
                    erfc_v = ieee_erfc_with_exp(ar, exp_v)
                    coeff = (
                        -adj_ret * kq * (erfc_v + two_over_sqrt_pi * ar * exp_v)
                    ) / (r2 * r)
                    wp.adjoint[d] += coeff * d

    # Exclusion / 1-4 pair energy with custom adjoint (div.rn only, zero rcp).
    @wp.func(module=mod)
    def spme_exc_pair_energy(
        d: vec_t,
        ke: scalar_t,
        qij: scalar_t,
        qp: scalar_t,
        alpha: scalar_t,
    ) -> scalar_t:
        r2 = wp.dot(d, d)
        if r2 <= scalar_t(0.0):
            return scalar_t(0.0)
        r = wp.sqrt(r2)
        if r <= scalar_t(0.0):
            return scalar_t(0.0)
        ar = alpha * r
        if ar < scalar_t(0.5):
            ar2 = ar * ar
            erf_over_r = alpha * two_over_sqrt_pi * ieee_erf_poly_factor(ar2)
            return ke * (qp / r - qij * erf_over_r)
        return ke * (qp - qij * ieee_erf(ar)) / r

    @wp.func_grad(spme_exc_pair_energy)
    def spme_exc_pair_energy_grad(
        d: vec_t,
        ke: scalar_t,
        qij: scalar_t,
        qp: scalar_t,
        alpha: scalar_t,
        adj_ret: scalar_t,
    ):
        if adj_ret != scalar_t(0.0):
            r2 = wp.dot(d, d)
            if r2 > scalar_t(0.0):
                r = wp.sqrt(r2)
                if r > scalar_t(0.0):
                    ar = alpha * r
                    if ar < scalar_t(0.5):
                        ar2 = ar * ar
                        alpha3 = alpha * alpha * alpha
                        term_erf = alpha3 * four_over_three_sqrt_pi * ieee_erf_force_poly_factor(
                            ar2
                        )
                        coeff = adj_ret * ke * (qij * term_erf - qp / (r2 * r))
                    else:
                        exp_v = ieee_exp_neg(ar * ar)
                        erf_v = scalar_t(1.0) - exp_v * ieee_erfcx(ar)
                        coeff = adj_ret * ke * (
                            (qij * (erf_v - two_over_sqrt_pi * ar * exp_v) - qp) / (r2 * r)
                        )
                    wp.adjoint[d] += coeff * d

    # 1D cardinal B-spline evaluation M_4(f + s) for s = 0..3 and M_5(f + s) for s = 0..4.
    @wp.func
    def bspline4_weight_at(f: scalar_t, s: wp.int32) -> scalar_t:
        omf = scalar_t(1.0) - f
        m3_2 = scalar_t(0.5) * omf * omf
        m3_1 = scalar_t(0.5) * ((f + scalar_t(1.0)) * omf + (scalar_t(2.0) - f) * f)
        m3_0 = scalar_t(0.5) * f * f
        if s == 0:
            return one_third * f * m3_0
        if s == 1:
            return one_third * ((f + scalar_t(1.0)) * m3_1 + (scalar_t(3.0) - f) * m3_0)
        if s == 2:
            return one_third * ((f + scalar_t(2.0)) * m3_2 + (scalar_t(2.0) - f) * m3_1)
        return one_third * omf * m3_2

    @wp.func
    def bspline5_weight_at(f: scalar_t, s: wp.int32) -> scalar_t:
        omf = scalar_t(1.0) - f
        m3_2 = scalar_t(0.5) * omf * omf
        m3_1 = scalar_t(0.5) * ((f + scalar_t(1.0)) * omf + (scalar_t(2.0) - f) * f)
        m3_0 = scalar_t(0.5) * f * f
        m4_3 = one_third * omf * m3_2
        m4_2 = one_third * ((f + scalar_t(2.0)) * m3_2 + (scalar_t(2.0) - f) * m3_1)
        m4_1 = one_third * ((f + scalar_t(1.0)) * m3_1 + (scalar_t(3.0) - f) * m3_0)
        m4_0 = one_third * f * m3_0
        if s == 0:
            return scalar_t(0.25) * f * m4_0
        if s == 1:
            return scalar_t(0.25) * ((f + scalar_t(1.0)) * m4_1 + (scalar_t(4.0) - f) * m4_0)
        if s == 2:
            return scalar_t(0.25) * ((f + scalar_t(2.0)) * m4_2 + (scalar_t(3.0) - f) * m4_1)
        if s == 3:
            return scalar_t(0.25) * ((f + scalar_t(3.0)) * m4_3 + (scalar_t(2.0) - f) * m4_2)
        return scalar_t(0.25) * omf * m4_3

    @wp.func
    def scaled_u_and_k0(
        coord: scalar_t,
        box_len: scalar_t,
        k_dim: wp.int32,
    ) -> scalar_t:
        w = wrap1d(coord, box_len)
        u = w * scalar_t(k_dim) / box_len
        if u >= scalar_t(k_dim) or u < scalar_t(0.0):
            u = scalar_t(0.0)
        return u

    @wp.func
    def wrap_grid_idx(k0: wp.int32, s: wp.int32, k_dim: wp.int32) -> wp.int32:
        idx = k0 - s
        if idx < 0:
            idx = idx + k_dim
        return idx

    # -------------------------------------------------------------------------
    # Fast atomic B-spline spreading kernels (5/4 threads per atom for high occupancy)
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod, enable_backward=False)
    def bspline_spread_atomic_o5(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        q_grid: wp.array(dtype=scalar_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        i = tid // 5
        if i >= n_atoms:
            return
        sx = tid - i * 5
        qi = charges[i]
        if qi == scalar_t(0.0):
            return
        r = pos[i]
        ux = scaled_u_and_k0(r[0], lx, kx)
        uy = scaled_u_and_k0(r[1], ly, ky)
        uz = scaled_u_and_k0(r[2], lz, kz)
        k0x = wp.int32(wp.floor(ux))
        k0y = wp.int32(wp.floor(uy))
        k0z = wp.int32(wp.floor(uz))
        fx = ux - scalar_t(k0x)
        fy = uy - scalar_t(k0y)
        fz = uz - scalar_t(k0z)

        wx_s = bspline5_weight_at(fx, sx)
        ix = wrap_grid_idx(k0x, sx, kx)

        # Compute wy[0..4] once in registers
        omfy = scalar_t(1.0) - fy
        my3_2 = scalar_t(0.5) * omfy * omfy
        my3_1 = scalar_t(0.5) * ((fy + scalar_t(1.0)) * omfy + (scalar_t(2.0) - fy) * fy)
        my3_0 = scalar_t(0.5) * fy * fy
        my4_3 = one_third * omfy * my3_2
        my4_2 = one_third * ((fy + scalar_t(2.0)) * my3_2 + (scalar_t(2.0) - fy) * my3_1)
        my4_1 = one_third * ((fy + scalar_t(1.0)) * my3_1 + (scalar_t(3.0) - fy) * my3_0)
        my4_0 = one_third * fy * my3_0
        wy0 = scalar_t(0.25) * fy * my4_0
        wy1 = scalar_t(0.25) * ((fy + scalar_t(1.0)) * my4_1 + (scalar_t(4.0) - fy) * my4_0)
        wy2 = scalar_t(0.25) * ((fy + scalar_t(2.0)) * my4_2 + (scalar_t(3.0) - fy) * my4_1)
        wy3 = scalar_t(0.25) * ((fy + scalar_t(3.0)) * my4_3 + (scalar_t(2.0) - fy) * my4_2)
        wy4 = scalar_t(0.25) * omfy * my4_3

        # Compute wz[0..4] once in registers
        omfz = scalar_t(1.0) - fz
        mz3_2 = scalar_t(0.5) * omfz * omfz
        mz3_1 = scalar_t(0.5) * ((fz + scalar_t(1.0)) * omfz + (scalar_t(2.0) - fz) * fz)
        mz3_0 = scalar_t(0.5) * fz * fz
        mz4_3 = one_third * omfz * mz3_2
        mz4_2 = one_third * ((fz + scalar_t(2.0)) * mz3_2 + (scalar_t(2.0) - fz) * mz3_1)
        mz4_1 = one_third * ((fz + scalar_t(1.0)) * mz3_1 + (scalar_t(3.0) - fz) * mz3_0)
        mz4_0 = one_third * fz * mz3_0
        wz0 = scalar_t(0.25) * fz * mz4_0
        wz1 = scalar_t(0.25) * ((fz + scalar_t(1.0)) * mz4_1 + (scalar_t(4.0) - fz) * mz4_0)
        wz2 = scalar_t(0.25) * ((fz + scalar_t(2.0)) * mz4_2 + (scalar_t(3.0) - fz) * mz4_1)
        wz3 = scalar_t(0.25) * ((fz + scalar_t(3.0)) * mz4_3 + (scalar_t(2.0) - fz) * mz4_2)
        wz4 = scalar_t(0.25) * omfz * mz4_3

        iz0 = wrap_grid_idx(k0z, 0, kz)
        iz1 = wrap_grid_idx(k0z, 1, kz)
        iz2 = wrap_grid_idx(k0z, 2, kz)
        iz3 = wrap_grid_idx(k0z, 3, kz)
        iz4 = wrap_grid_idx(k0z, 4, kz)

        q_wx = qi * wx_s
        for sy in range(5):
            wy_s = wy0
            if sy == 1:
                wy_s = wy1
            elif sy == 2:
                wy_s = wy2
            elif sy == 3:
                wy_s = wy3
            elif sy == 4:
                wy_s = wy4
            iy = wrap_grid_idx(k0y, sy, ky)
            row = (ix * ky + iy) * kz
            q_wxy = q_wx * wy_s
            wp.atomic_add(q_grid, row + iz0, q_wxy * wz0)
            wp.atomic_add(q_grid, row + iz1, q_wxy * wz1)
            wp.atomic_add(q_grid, row + iz2, q_wxy * wz2)
            wp.atomic_add(q_grid, row + iz3, q_wxy * wz3)
            wp.atomic_add(q_grid, row + iz4, q_wxy * wz4)

    @wp.kernel(module=mod, enable_backward=False)
    def bspline_spread_atomic_o4(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        q_grid: wp.array(dtype=scalar_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        i = tid // 4
        if i >= n_atoms:
            return
        sx = tid - i * 4
        qi = charges[i]
        if qi == scalar_t(0.0):
            return
        r = pos[i]
        ux = scaled_u_and_k0(r[0], lx, kx)
        uy = scaled_u_and_k0(r[1], ly, ky)
        uz = scaled_u_and_k0(r[2], lz, kz)
        k0x = wp.int32(wp.floor(ux))
        k0y = wp.int32(wp.floor(uy))
        k0z = wp.int32(wp.floor(uz))
        fx = ux - scalar_t(k0x)
        fy = uy - scalar_t(k0y)
        fz = uz - scalar_t(k0z)

        wx_s = bspline4_weight_at(fx, sx)
        ix = wrap_grid_idx(k0x, sx, kx)

        omfy = scalar_t(1.0) - fy
        my3_2 = scalar_t(0.5) * omfy * omfy
        my3_1 = scalar_t(0.5) * ((fy + scalar_t(1.0)) * omfy + (scalar_t(2.0) - fy) * fy)
        my3_0 = scalar_t(0.5) * fy * fy
        wy0 = one_third * fy * my3_0
        wy1 = one_third * ((fy + scalar_t(1.0)) * my3_1 + (scalar_t(3.0) - fy) * my3_0)
        wy2 = one_third * ((fy + scalar_t(2.0)) * my3_2 + (scalar_t(2.0) - fy) * my3_1)
        wy3 = one_third * omfy * my3_2

        omfz = scalar_t(1.0) - fz
        mz3_2 = scalar_t(0.5) * omfz * omfz
        mz3_1 = scalar_t(0.5) * ((fz + scalar_t(1.0)) * omfz + (scalar_t(2.0) - fz) * fz)
        mz3_0 = scalar_t(0.5) * fz * fz
        wz0 = one_third * fz * mz3_0
        wz1 = one_third * ((fz + scalar_t(1.0)) * mz3_1 + (scalar_t(3.0) - fz) * mz3_0)
        wz2 = one_third * ((fz + scalar_t(2.0)) * mz3_2 + (scalar_t(2.0) - fz) * mz3_1)
        wz3 = one_third * omfz * mz3_2

        iz0 = wrap_grid_idx(k0z, 0, kz)
        iz1 = wrap_grid_idx(k0z, 1, kz)
        iz2 = wrap_grid_idx(k0z, 2, kz)
        iz3 = wrap_grid_idx(k0z, 3, kz)

        q_wx = qi * wx_s
        for sy in range(4):
            wy_s = wy0
            if sy == 1:
                wy_s = wy1
            elif sy == 2:
                wy_s = wy2
            elif sy == 3:
                wy_s = wy3
            iy = wrap_grid_idx(k0y, sy, ky)
            row = (ix * ky + iy) * kz
            q_wxy = q_wx * wy_s
            wp.atomic_add(q_grid, row + iz0, q_wxy * wz0)
            wp.atomic_add(q_grid, row + iz1, q_wxy * wz1)
            wp.atomic_add(q_grid, row + iz2, q_wxy * wz2)
            wp.atomic_add(q_grid, row + iz3, q_wxy * wz3)

    # -------------------------------------------------------------------------
    # Autodiff-enabled B-spline spread kernels (for wp.Tape differentiation)
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod)
    def bspline_spread_ad_o5(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        q_grid: wp.array(dtype=scalar_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        qi = charges[i]
        if qi == scalar_t(0.0):
            return
        r = pos[i]
        ux = (r[0] - lx * wp.floor(r[0] / lx)) * scalar_t(kx) / lx
        uy = (r[1] - ly * wp.floor(r[1] / ly)) * scalar_t(ky) / ly
        uz = (r[2] - lz * wp.floor(r[2] / lz)) * scalar_t(kz) / lz
        k0x = wp.int32(wp.floor(ux))
        k0y = wp.int32(wp.floor(uy))
        k0z = wp.int32(wp.floor(uz))
        if k0x >= kx or k0x < 0:
            k0x = 0
            ux = scalar_t(0.0)
        if k0y >= ky or k0y < 0:
            k0y = 0
            uy = scalar_t(0.0)
        if k0z >= kz or k0z < 0:
            k0z = 0
            uz = scalar_t(0.0)
        fx = ux - scalar_t(k0x)
        fy = uy - scalar_t(k0y)
        fz = uz - scalar_t(k0z)

        for sx in range(5):
            wx = bspline5_weight_at(fx, sx)
            ix = wrap_grid_idx(k0x, sx, kx)
            for sy in range(5):
                wy = bspline5_weight_at(fy, sy)
                iy = wrap_grid_idx(k0y, sy, ky)
                row = (ix * ky + iy) * kz
                q_wxy = qi * wx * wy
                for sz in range(5):
                    wz = bspline5_weight_at(fz, sz)
                    iz = wrap_grid_idx(k0z, sz, kz)
                    wp.atomic_add(q_grid, row + iz, q_wxy * wz)

    @wp.kernel(module=mod)
    def bspline_spread_ad_o4(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        q_grid: wp.array(dtype=scalar_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        qi = charges[i]
        if qi == scalar_t(0.0):
            return
        r = pos[i]
        ux = (r[0] - lx * wp.floor(r[0] / lx)) * scalar_t(kx) / lx
        uy = (r[1] - ly * wp.floor(r[1] / ly)) * scalar_t(ky) / ly
        uz = (r[2] - lz * wp.floor(r[2] / lz)) * scalar_t(kz) / lz
        k0x = wp.int32(wp.floor(ux))
        k0y = wp.int32(wp.floor(uy))
        k0z = wp.int32(wp.floor(uz))
        if k0x >= kx or k0x < 0:
            k0x = 0
            ux = scalar_t(0.0)
        if k0y >= ky or k0y < 0:
            k0y = 0
            uy = scalar_t(0.0)
        if k0z >= kz or k0z < 0:
            k0z = 0
            uz = scalar_t(0.0)
        fx = ux - scalar_t(k0x)
        fy = uy - scalar_t(k0y)
        fz = uz - scalar_t(k0z)

        for sx in range(4):
            wx = bspline4_weight_at(fx, sx)
            ix = wrap_grid_idx(k0x, sx, kx)
            for sy in range(4):
                wy = bspline4_weight_at(fy, sy)
                iy = wrap_grid_idx(k0y, sy, ky)
                row = (ix * ky + iy) * kz
                q_wxy = qi * wx * wy
                for sz in range(4):
                    wz = bspline4_weight_at(fz, sz)
                    iz = wrap_grid_idx(k0z, sz, kz)
                    wp.atomic_add(q_grid, row + iz, q_wxy * wz)

    # -------------------------------------------------------------------------
    # Deterministic zero-atomic B-spline spreading kernels (for bitwise-exact f64)
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod, enable_backward=False)
    def compute_grid_cell_keys(
        pos: wp.array(dtype=vec_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
        keys: wp.array(dtype=wp.int32),
        vals: wp.array(dtype=wp.int32),
        fracs: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        r = pos[i]
        ux = scaled_u_and_k0(r[0], lx, kx)
        uy = scaled_u_and_k0(r[1], ly, ky)
        uz = scaled_u_and_k0(r[2], lz, kz)
        k0x = wp.int32(wp.floor(ux))
        k0y = wp.int32(wp.floor(uy))
        k0z = wp.int32(wp.floor(uz))
        keys[i] = (k0x * ky + k0y) * kz + k0z
        vals[i] = i
        fracs[i] = vec_t(ux - scalar_t(k0x), uy - scalar_t(k0y), uz - scalar_t(k0z))

    @wp.kernel(module=mod, enable_backward=False)
    def find_grid_bounds(
        sorted_keys: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        c = sorted_keys[tid]
        if tid == 0 or sorted_keys[tid - 1] != c:
            cell_starts[c] = tid
        if tid == n_atoms - 1 or sorted_keys[tid + 1] != c:
            cell_ends[c] = tid + 1

    @wp.kernel(module=mod, enable_backward=False)
    def bspline_spread_det_o5(
        sorted_vals: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        fracs: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        q_grid: wp.array(dtype=scalar_t),
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
    ):
        gid = wp.tid()
        n_grid = kx * ky * kz
        if gid >= n_grid:
            return
        nz = gid % kz
        ny = (gid // kz) % ky
        nx = gid // (ky * kz)
        acc = scalar_t(0.0)
        for sx in range(5):
            bx = nx + sx
            if bx >= kx:
                bx = bx - kx
            for sy in range(5):
                by = ny + sy
                if by >= ky:
                    by = by - ky
                for sz in range(5):
                    bz = nz + sz
                    if bz >= kz:
                        bz = bz - kz
                    b = (bx * ky + by) * kz + bz
                    s0 = cell_starts[b]
                    s1 = cell_ends[b]
                    for t in range(s0, s1):
                        atom_i = sorted_vals[t]
                        qi = charges[atom_i]
                        if qi != scalar_t(0.0):
                            fr = fracs[atom_i]
                            wx = bspline5_weight_at(fr[0], sx)
                            wy = bspline5_weight_at(fr[1], sy)
                            wz = bspline5_weight_at(fr[2], sz)
                            acc = acc + qi * wx * wy * wz
        q_grid[gid] = acc

    @wp.kernel(module=mod, enable_backward=False)
    def bspline_spread_det_o4(
        sorted_vals: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        fracs: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        q_grid: wp.array(dtype=scalar_t),
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
    ):
        gid = wp.tid()
        n_grid = kx * ky * kz
        if gid >= n_grid:
            return
        nz = gid % kz
        ny = (gid // kz) % ky
        nx = gid // (ky * kz)
        acc = scalar_t(0.0)
        for sx in range(4):
            bx = nx + sx
            if bx >= kx:
                bx = bx - kx
            for sy in range(4):
                by = ny + sy
                if by >= ky:
                    by = by - ky
                for sz in range(4):
                    bz = nz + sz
                    if bz >= kz:
                        bz = bz - kz
                    b = (bx * ky + by) * kz + bz
                    s0 = cell_starts[b]
                    s1 = cell_ends[b]
                    for t in range(s0, s1):
                        atom_i = sorted_vals[t]
                        qi = charges[atom_i]
                        if qi != scalar_t(0.0):
                            fr = fracs[atom_i]
                            wx = bspline4_weight_at(fr[0], sx)
                            wy = bspline4_weight_at(fr[1], sy)
                            wz = bspline4_weight_at(fr[2], sz)
                            acc = acc + qi * wx * wy * wz
        q_grid[gid] = acc

    # -------------------------------------------------------------------------
    # Reciprocal-space influence multiply + deterministic energy reduction
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod, enable_backward=False)
    def recip_multiply(
        q_hat: wp.array(dtype=scalar_t),
        influence: wp.array(dtype=scalar_t),
        e_recip_grid: wp.array(dtype=scalar_t),
        kz_half: wp.int32,
        kz_even: wp.int32,
        half_kz: wp.int32,
        compute_energy: wp.int32,
        n_half: wp.int32,
    ):
        idx = wp.tid()
        if idx >= n_half:
            return
        g = influence[idx]
        re = q_hat[2 * idx]
        im = q_hat[2 * idx + 1]
        q_hat[2 * idx] = g * re
        q_hat[2 * idx + 1] = g * im
        if compute_energy != 0:
            mz = idx % kz_half
            sym = scalar_t(2.0)
            if mz == 0 or (kz_even != 0 and mz == half_kz):
                sym = scalar_t(1.0)
            e_recip_grid[idx] = scalar_t(0.5) * sym * g * (re * re + im * im)

    @wp.kernel(module=mod, enable_backward=False)
    def recip_energy_reduce_rows(
        e_recip_grid: wp.array(dtype=scalar_t),
        e_recip_rows: wp.array(dtype=wp.float64),
        row_len: wp.int32,
        kx: wp.int32,
    ):
        mx = wp.tid()
        if mx >= kx:
            return
        base = mx * row_len
        acc = wp.float64(0.0)
        for j in range(row_len):
            acc = acc + wp.float64(e_recip_grid[base + j])
        e_recip_rows[mx] = acc

    # -------------------------------------------------------------------------
    # B-spline force gather kernels (1 thread per atom, zero force atomics)
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod, enable_backward=False)
    def bspline_gather_o5(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        phi_grid: wp.array(dtype=scalar_t),
        forces: wp.array(dtype=vec_t),
        kx_over_lx: scalar_t,
        ky_over_ly: scalar_t,
        kz_over_lz: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        qi = charges[i]
        if qi == scalar_t(0.0):
            return
        r = pos[i]
        ux = scaled_u_and_k0(r[0], lx, kx)
        uy = scaled_u_and_k0(r[1], ly, ky)
        uz = scaled_u_and_k0(r[2], lz, kz)
        k0x = wp.int32(wp.floor(ux))
        k0y = wp.int32(wp.floor(uy))
        k0z = wp.int32(wp.floor(uz))
        fx = ux - scalar_t(k0x)
        fy = uy - scalar_t(k0y)
        fz = uz - scalar_t(k0z)

        # X B-spline weights and derivatives
        omfx = scalar_t(1.0) - fx
        mx3_2 = scalar_t(0.5) * omfx * omfx
        mx3_1 = scalar_t(0.5) * ((fx + scalar_t(1.0)) * omfx + (scalar_t(2.0) - fx) * fx)
        mx3_0 = scalar_t(0.5) * fx * fx
        mx4_3 = one_third * omfx * mx3_2
        mx4_2 = one_third * ((fx + scalar_t(2.0)) * mx3_2 + (scalar_t(2.0) - fx) * mx3_1)
        mx4_1 = one_third * ((fx + scalar_t(1.0)) * mx3_1 + (scalar_t(3.0) - fx) * mx3_0)
        mx4_0 = one_third * fx * mx3_0
        dx0 = mx4_0
        dx1 = mx4_1 - mx4_0
        dx2 = mx4_2 - mx4_1
        dx3 = mx4_3 - mx4_2
        dx4 = -mx4_3
        wx0 = scalar_t(0.25) * fx * mx4_0
        wx1 = scalar_t(0.25) * ((fx + scalar_t(1.0)) * mx4_1 + (scalar_t(4.0) - fx) * mx4_0)
        wx2 = scalar_t(0.25) * ((fx + scalar_t(2.0)) * mx4_2 + (scalar_t(3.0) - fx) * mx4_1)
        wx3 = scalar_t(0.25) * ((fx + scalar_t(3.0)) * mx4_3 + (scalar_t(2.0) - fx) * mx4_2)
        wx4 = scalar_t(0.25) * omfx * mx4_3

        # Y B-spline weights and derivatives
        omfy = scalar_t(1.0) - fy
        my3_2 = scalar_t(0.5) * omfy * omfy
        my3_1 = scalar_t(0.5) * ((fy + scalar_t(1.0)) * omfy + (scalar_t(2.0) - fy) * fy)
        my3_0 = scalar_t(0.5) * fy * fy
        my4_3 = one_third * omfy * my3_2
        my4_2 = one_third * ((fy + scalar_t(2.0)) * my3_2 + (scalar_t(2.0) - fy) * my3_1)
        my4_1 = one_third * ((fy + scalar_t(1.0)) * my3_1 + (scalar_t(3.0) - fy) * my3_0)
        my4_0 = one_third * fy * my3_0
        dy0 = my4_0
        dy1 = my4_1 - my4_0
        dy2 = my4_2 - my4_1
        dy3 = my4_3 - my4_2
        dy4 = -my4_3
        wy0 = scalar_t(0.25) * fy * my4_0
        wy1 = scalar_t(0.25) * ((fy + scalar_t(1.0)) * my4_1 + (scalar_t(4.0) - fy) * my4_0)
        wy2 = scalar_t(0.25) * ((fy + scalar_t(2.0)) * my4_2 + (scalar_t(3.0) - fy) * my4_1)
        wy3 = scalar_t(0.25) * ((fy + scalar_t(3.0)) * my4_3 + (scalar_t(2.0) - fy) * my4_2)
        wy4 = scalar_t(0.25) * omfy * my4_3

        # Z B-spline weights and derivatives
        omfz = scalar_t(1.0) - fz
        mz3_2 = scalar_t(0.5) * omfz * omfz
        mz3_1 = scalar_t(0.5) * ((fz + scalar_t(1.0)) * omfz + (scalar_t(2.0) - fz) * fz)
        mz3_0 = scalar_t(0.5) * fz * fz
        mz4_3 = one_third * omfz * mz3_2
        mz4_2 = one_third * ((fz + scalar_t(2.0)) * mz3_2 + (scalar_t(2.0) - fz) * mz3_1)
        mz4_1 = one_third * ((fz + scalar_t(1.0)) * mz3_1 + (scalar_t(3.0) - fz) * mz3_0)
        mz4_0 = one_third * fz * mz3_0
        dz0 = mz4_0
        dz1 = mz4_1 - mz4_0
        dz2 = mz4_2 - mz4_1
        dz3 = mz4_3 - mz4_2
        dz4 = -mz4_3
        wz0 = scalar_t(0.25) * fz * mz4_0
        wz1 = scalar_t(0.25) * ((fz + scalar_t(1.0)) * mz4_1 + (scalar_t(4.0) - fz) * mz4_0)
        wz2 = scalar_t(0.25) * ((fz + scalar_t(2.0)) * mz4_2 + (scalar_t(3.0) - fz) * mz4_1)
        wz3 = scalar_t(0.25) * ((fz + scalar_t(3.0)) * mz4_3 + (scalar_t(2.0) - fz) * mz4_2)
        wz4 = scalar_t(0.25) * omfz * mz4_3

        iz0 = wrap_grid_idx(k0z, 0, kz)
        iz1 = wrap_grid_idx(k0z, 1, kz)
        iz2 = wrap_grid_idx(k0z, 2, kz)
        iz3 = wrap_grid_idx(k0z, 3, kz)
        iz4 = wrap_grid_idx(k0z, 4, kz)

        acc_x = scalar_t(0.0)
        acc_y = scalar_t(0.0)
        acc_z = scalar_t(0.0)
        for sx in range(5):
            wxs = wx0
            dxs = dx0
            if sx == 1:
                wxs = wx1
                dxs = dx1
            elif sx == 2:
                wxs = wx2
                dxs = dx2
            elif sx == 3:
                wxs = wx3
                dxs = dx3
            elif sx == 4:
                wxs = wx4
                dxs = dx4
            ix = wrap_grid_idx(k0x, sx, kx)
            x_val = scalar_t(0.0)
            x_dy = scalar_t(0.0)
            x_dz = scalar_t(0.0)
            for sy in range(5):
                wys = wy0
                dys = dy0
                if sy == 1:
                    wys = wy1
                    dys = dy1
                elif sy == 2:
                    wys = wy2
                    dys = dy2
                elif sy == 3:
                    wys = wy3
                    dys = dy3
                elif sy == 4:
                    wys = wy4
                    dys = dy4
                iy = wrap_grid_idx(k0y, sy, ky)
                row = (ix * ky + iy) * kz
                p0 = phi_grid[row + iz0]
                p1 = phi_grid[row + iz1]
                p2 = phi_grid[row + iz2]
                p3 = phi_grid[row + iz3]
                p4 = phi_grid[row + iz4]
                s_val = wz0 * p0 + wz1 * p1 + wz2 * p2 + wz3 * p3 + wz4 * p4
                s_dz = dz0 * p0 + dz1 * p1 + dz2 * p2 + dz3 * p3 + dz4 * p4
                x_val = x_val + wys * s_val
                x_dy = x_dy + dys * s_val
                x_dz = x_dz + wys * s_dz
            acc_x = acc_x + dxs * x_val
            acc_y = acc_y + wxs * x_dy
            acc_z = acc_z + wxs * x_dz

        forces[i] = forces[i] + vec_t(
            -qi * kx_over_lx * acc_x,
            -qi * ky_over_ly * acc_y,
            -qi * kz_over_lz * acc_z,
        )

    @wp.kernel(module=mod, enable_backward=False)
    def bspline_gather_o4(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        phi_grid: wp.array(dtype=scalar_t),
        forces: wp.array(dtype=vec_t),
        kx_over_lx: scalar_t,
        ky_over_ly: scalar_t,
        kz_over_lz: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        kx: wp.int32,
        ky: wp.int32,
        kz: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        qi = charges[i]
        if qi == scalar_t(0.0):
            return
        r = pos[i]
        ux = scaled_u_and_k0(r[0], lx, kx)
        uy = scaled_u_and_k0(r[1], ly, ky)
        uz = scaled_u_and_k0(r[2], lz, kz)
        k0x = wp.int32(wp.floor(ux))
        k0y = wp.int32(wp.floor(uy))
        k0z = wp.int32(wp.floor(uz))
        fx = ux - scalar_t(k0x)
        fy = uy - scalar_t(k0y)
        fz = uz - scalar_t(k0z)

        omfx = scalar_t(1.0) - fx
        mx3_2 = scalar_t(0.5) * omfx * omfx
        mx3_1 = scalar_t(0.5) * ((fx + scalar_t(1.0)) * omfx + (scalar_t(2.0) - fx) * fx)
        mx3_0 = scalar_t(0.5) * fx * fx
        dx0 = mx3_0
        dx1 = mx3_1 - mx3_0
        dx2 = mx3_2 - mx3_1
        dx3 = -mx3_2
        wx0 = one_third * fx * mx3_0
        wx1 = one_third * ((fx + scalar_t(1.0)) * mx3_1 + (scalar_t(3.0) - fx) * mx3_0)
        wx2 = one_third * ((fx + scalar_t(2.0)) * mx3_2 + (scalar_t(2.0) - fx) * mx3_1)
        wx3 = one_third * omfx * mx3_2

        omfy = scalar_t(1.0) - fy
        my3_2 = scalar_t(0.5) * omfy * omfy
        my3_1 = scalar_t(0.5) * ((fy + scalar_t(1.0)) * omfy + (scalar_t(2.0) - fy) * fy)
        my3_0 = scalar_t(0.5) * fy * fy
        dy0 = my3_0
        dy1 = my3_1 - my3_0
        dy2 = my3_2 - my3_1
        dy3 = -my3_2
        wy0 = one_third * fy * my3_0
        wy1 = one_third * ((fy + scalar_t(1.0)) * my3_1 + (scalar_t(3.0) - fy) * my3_0)
        wy2 = one_third * ((fy + scalar_t(2.0)) * my3_2 + (scalar_t(2.0) - fy) * my3_1)
        wy3 = one_third * omfy * my3_2

        omfz = scalar_t(1.0) - fz
        mz3_2 = scalar_t(0.5) * omfz * omfz
        mz3_1 = scalar_t(0.5) * ((fz + scalar_t(1.0)) * omfz + (scalar_t(2.0) - fz) * fz)
        mz3_0 = scalar_t(0.5) * fz * fz
        dz0 = mz3_0
        dz1 = mz3_1 - mz3_0
        dz2 = mz3_2 - mz3_1
        dz3 = -mz3_2
        wz0 = one_third * fz * mz3_0
        wz1 = one_third * ((fz + scalar_t(1.0)) * mz3_1 + (scalar_t(3.0) - fz) * mz3_0)
        wz2 = one_third * ((fz + scalar_t(2.0)) * mz3_2 + (scalar_t(2.0) - fz) * mz3_1)
        wz3 = one_third * omfz * mz3_2

        iz0 = wrap_grid_idx(k0z, 0, kz)
        iz1 = wrap_grid_idx(k0z, 1, kz)
        iz2 = wrap_grid_idx(k0z, 2, kz)
        iz3 = wrap_grid_idx(k0z, 3, kz)

        acc_x = scalar_t(0.0)
        acc_y = scalar_t(0.0)
        acc_z = scalar_t(0.0)
        for sx in range(4):
            wxs = wx0
            dxs = dx0
            if sx == 1:
                wxs = wx1
                dxs = dx1
            elif sx == 2:
                wxs = wx2
                dxs = dx2
            elif sx == 3:
                wxs = wx3
                dxs = dx3
            ix = wrap_grid_idx(k0x, sx, kx)
            x_val = scalar_t(0.0)
            x_dy = scalar_t(0.0)
            x_dz = scalar_t(0.0)
            for sy in range(4):
                wys = wy0
                dys = dy0
                if sy == 1:
                    wys = wy1
                    dys = dy1
                elif sy == 2:
                    wys = wy2
                    dys = dy2
                elif sy == 3:
                    wys = wy3
                    dys = dy3
                iy = wrap_grid_idx(k0y, sy, ky)
                row = (ix * ky + iy) * kz
                p0 = phi_grid[row + iz0]
                p1 = phi_grid[row + iz1]
                p2 = phi_grid[row + iz2]
                p3 = phi_grid[row + iz3]
                s_val = wz0 * p0 + wz1 * p1 + wz2 * p2 + wz3 * p3
                s_dz = dz0 * p0 + dz1 * p1 + dz2 * p2 + dz3 * p3
                x_val = x_val + wys * s_val
                x_dy = x_dy + dys * s_val
                x_dz = x_dz + wys * s_dz
            acc_x = acc_x + dxs * x_val
            acc_y = acc_y + wxs * x_dy
            acc_z = acc_z + wxs * x_dz

        forces[i] = forces[i] + vec_t(
            -qi * kx_over_lx * acc_x,
            -qi * ky_over_ly * acc_y,
            -qi * kz_over_lz * acc_z,
        )

    @wp.kernel(module=mod, enable_backward=False)
    def add_scaled_grid_grad(
        q_grid_grad: wp.array(dtype=scalar_t),
        phi_grid: wp.array(dtype=scalar_t),
        adj_e: wp.array(dtype=scalar_t),
        n_grid: wp.int32,
    ):
        idx = wp.tid()
        if idx >= n_grid:
            return
        q_grid_grad[idx] = q_grid_grad[idx] + adj_e[0] * phi_grid[idx]

    # -------------------------------------------------------------------------
    # Real-space kernels: naive, cell-list, Verlet NL, and AD energy-only
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod, enable_backward=False)
    def real_naive(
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
                    ar = alpha * r
                    exp_v = ieee_exp_neg(ar * ar)
                    erfc_v = ieee_erfc_with_exp(ar, exp_v)
                    kq = ke * (qi * qj)
                    f_coeff = (
                        -kq * (erfc_v + two_over_sqrt_pi * ar * exp_v)
                    ) / (r2 * r)
                    fi = fi + f_coeff * d
                    if compute_energy != 0 and j > i:
                        e_acc = e_acc + (kq * erfc_v) / r
        forces[i] = fi
        if compute_energy != 0:
            e_real_buf[i] = e_acc

    @wp.kernel(module=mod, enable_backward=False)
    def real_cell(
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
        c = sorted_keys[tid]
        cz = c % nz
        cy = (c // nz) % ny
        cx = c // (ny * nz)
        s0 = skip_starts[orig_i]
        s1 = skip_ends[orig_i]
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
                        if tjd == tid:
                            continue
                        orig_j = sorted_vals[tjd]
                        qj = charges[orig_j]
                        if qj == scalar_t(0.0):
                            continue
                        if s0 < s1 and is_excluded(skip_neighbors, s0, s1, orig_j) != 0:
                            continue
                        d = min_image_vec3(
                            sorted_pos[tjd] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz
                        )
                        r2 = wp.dot(d, d)
                        if r2 > scalar_t(0.0) and r2 < rc2:
                            r = wp.sqrt(r2)
                            if r > scalar_t(0.0):
                                ar = alpha * r
                                exp_v = ieee_exp_neg(ar * ar)
                                erfc_v = ieee_erfc_with_exp(ar, exp_v)
                                kq = ke * (qi * qj)
                                f_coeff = (
                                    -kq * (erfc_v + two_over_sqrt_pi * ar * exp_v)
                                ) / (r2 * r)
                                fi = fi + f_coeff * d
                                if compute_energy != 0 and orig_j > orig_i:
                                    e_acc = e_acc + (kq * erfc_v) / r
        forces[orig_i] = fi
        if compute_energy != 0:
            e_real_buf[orig_i] = e_acc

    @wp.kernel(module=mod, enable_backward=False)
    def real_verlet(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        nl_counts: wp.array(dtype=wp.int32),
        nl_neighbors: wp.array(dtype=wp.int32),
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
        cnt = nl_counts[i]
        s0 = skip_starts[i]
        s1 = skip_ends[i]
        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        e_acc = scalar_t(0.0)
        for k in range(cnt):
            j = nl_neighbors[k * n_atoms + i]
            qj = charges[j]
            if qj == scalar_t(0.0):
                continue
            if s0 < s1 and is_excluded(skip_neighbors, s0, s1, j) != 0:
                continue
            d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if r2 > scalar_t(0.0) and r2 < rc2:
                r = wp.sqrt(r2)
                if r > scalar_t(0.0):
                    ar = alpha * r
                    exp_v = ieee_exp_neg(ar * ar)
                    erfc_v = ieee_erfc_with_exp(ar, exp_v)
                    kq = ke * (qi * qj)
                    f_coeff = (
                        -kq * (erfc_v + two_over_sqrt_pi * ar * exp_v)
                    ) / (r2 * r)
                    fi = fi + f_coeff * d
                    if compute_energy != 0 and j > i:
                        e_acc = e_acc + (kq * erfc_v) / r
        forces[i] = fi
        if compute_energy != 0:
            e_real_buf[i] = e_acc

    @wp.kernel(module=mod)
    def real_naive_energy(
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
        e_acc = scalar_t(0.0)
        if qi != scalar_t(0.0):
            ri = pos[i]
            s0 = skip_starts[i]
            s1 = skip_ends[i]
            for j in range(i + 1, n_atoms):
                qj = charges[j]
                if qj != scalar_t(0.0) and (
                    s0 == s1 or is_excluded(skip_neighbors, s0, s1, j) == 0
                ):
                    d = min_image_vec3(pos[j] - ri, lx, ly, lz, inv_lx, inv_ly, inv_lz)
                    e_acc = e_acc + spme_real_pair_energy(d, ke * (qi * qj), alpha, rc2)
        e_real_buf[i] = e_acc

    # -------------------------------------------------------------------------
    # Exclusions & 1-4 pair correction kernels (atomic fast + deterministic f64 + AD)
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod, enable_backward=False)
    def exc_atomic(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        exc_i: wp.array(dtype=wp.int32),
        exc_j: wp.array(dtype=wp.int32),
        exc_qp: wp.array(dtype=scalar_t),
        forces: wp.array(dtype=vec_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        exc_pbc: wp.int32,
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
        if qij == scalar_t(0.0) and qp == scalar_t(0.0):
            if compute_energy != 0:
                e_exc_buf[tid] = scalar_t(0.0)
            return
        d = pos[j] - pos[i]
        if exc_pbc != 0:
            d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        r2 = wp.dot(d, d)
        if r2 <= scalar_t(0.0):
            if compute_energy != 0:
                e_exc_buf[tid] = scalar_t(0.0)
            return
        r = wp.sqrt(r2)
        ar = alpha * r
        if ar < scalar_t(0.5):
            ar2 = ar * ar
            alpha3 = alpha * alpha * alpha
            term_erf = alpha3 * four_over_three_sqrt_pi * ieee_erf_force_poly_factor(ar2)
            f_coeff = ke * (qij * term_erf - qp / (r2 * r))
            if compute_energy != 0:
                erf_over_r = alpha * two_over_sqrt_pi * ieee_erf_poly_factor(ar2)
                e_exc_buf[tid] = ke * (qp / r - qij * erf_over_r)
        else:
            exp_v = ieee_exp_neg(ar * ar)
            erf_v = scalar_t(1.0) - exp_v * ieee_erfcx(ar)
            f_coeff = ke * ((qij * (erf_v - two_over_sqrt_pi * ar * exp_v) - qp) / (r2 * r))
            if compute_energy != 0:
                e_exc_buf[tid] = ke * (qp - qij * erf_v) / r
        f_on_i = f_coeff * d
        wp.atomic_add(forces, i, f_on_i)
        wp.atomic_add(forces, j, -f_on_i)

    @wp.kernel(module=mod, enable_backward=False)
    def exc_det(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        exc_i: wp.array(dtype=wp.int32),
        exc_j: wp.array(dtype=wp.int32),
        exc_qp: wp.array(dtype=scalar_t),
        exc_slot_forces: wp.array(dtype=vec_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        exc_pbc: wp.int32,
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
        zero_v = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        if qij == scalar_t(0.0) and qp == scalar_t(0.0):
            exc_slot_forces[2 * tid] = zero_v
            exc_slot_forces[2 * tid + 1] = zero_v
            if compute_energy != 0:
                e_exc_buf[tid] = scalar_t(0.0)
            return
        d = pos[j] - pos[i]
        if exc_pbc != 0:
            d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        r2 = wp.dot(d, d)
        if r2 <= scalar_t(0.0):
            exc_slot_forces[2 * tid] = zero_v
            exc_slot_forces[2 * tid + 1] = zero_v
            if compute_energy != 0:
                e_exc_buf[tid] = scalar_t(0.0)
            return
        r = wp.sqrt(r2)
        ar = alpha * r
        if ar < scalar_t(0.5):
            ar2 = ar * ar
            alpha3 = alpha * alpha * alpha
            term_erf = alpha3 * four_over_three_sqrt_pi * ieee_erf_force_poly_factor(ar2)
            f_coeff = ke * (qij * term_erf - qp / (r2 * r))
            if compute_energy != 0:
                erf_over_r = alpha * two_over_sqrt_pi * ieee_erf_poly_factor(ar2)
                e_exc_buf[tid] = ke * (qp / r - qij * erf_over_r)
        else:
            exp_v = ieee_exp_neg(ar * ar)
            erf_v = scalar_t(1.0) - exp_v * ieee_erfcx(ar)
            f_coeff = ke * ((qij * (erf_v - two_over_sqrt_pi * ar * exp_v) - qp) / (r2 * r))
            if compute_energy != 0:
                e_exc_buf[tid] = ke * (qp - qij * erf_v) / r
        f_on_i = f_coeff * d
        exc_slot_forces[2 * tid] = f_on_i
        exc_slot_forces[2 * tid + 1] = -f_on_i

    @wp.kernel(module=mod, enable_backward=False)
    def gather_exc_forces(
        csr_starts: wp.array(dtype=wp.int32),
        csr_ends: wp.array(dtype=wp.int32),
        csr_slots: wp.array(dtype=wp.int32),
        slot_forces: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        s0 = csr_starts[i]
        s1 = csr_ends[i]
        if s0 >= s1:
            return
        acc = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        for k in range(s0, s1):
            acc = acc + slot_forces[csr_slots[k]]
        forces[i] = forces[i] + acc

    @wp.kernel(module=mod)
    def exc_energy(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        exc_i: wp.array(dtype=wp.int32),
        exc_j: wp.array(dtype=wp.int32),
        exc_qp: wp.array(dtype=scalar_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        ke: scalar_t,
        alpha: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        exc_pbc: wp.int32,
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
        e_exc_buf[tid] = spme_exc_pair_energy(d, ke, qij, qp, alpha)

    # -------------------------------------------------------------------------
    # Surface dipole & deterministic total-energy accumulation
    # -------------------------------------------------------------------------
    @wp.kernel(module=mod, enable_backward=False)
    def dipole_sum(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        dipole_buf: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ):
        if wp.tid() != 0:
            return
        dip = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        for i in range(n_atoms):
            dip = dip + charges[i] * pos[i]
        dipole_buf[0] = dip

    @wp.kernel(module=mod)
    def dipole_sum_ad(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        dipole_buf: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ):
        if wp.tid() != 0:
            return
        dip = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        for i in range(n_atoms):
            dip = dip + charges[i] * pos[i]
        dipole_buf[0] = dip

    @wp.kernel(module=mod, enable_backward=False)
    def dipole_force(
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

    @wp.kernel(module=mod)
    def sum_terms(
        e_real_buf: wp.array(dtype=scalar_t),
        e_recip_rows: wp.array(dtype=wp.float64),
        e_recip_scalar: wp.array(dtype=scalar_t),
        e_exc_buf: wp.array(dtype=scalar_t),
        dipole_buf: wp.array(dtype=vec_t),
        term_energies: wp.array(dtype=scalar_t),
        energy: wp.array(dtype=scalar_t),
        e_self_f64: wp.float64,
        e_bg_f64: wp.float64,
        dip_pref_f64: wp.float64,
        include_dipole: wp.int32,
        use_recip_scalar: wp.int32,
        n_atoms: wp.int32,
        kx: wp.int32,
        n_exc: wp.int32,
        write_terms: wp.int32,
        write_total_energy: wp.int32,
    ):
        if wp.tid() != 0:
            return
        er = wp.float64(0.0)
        for i in range(n_atoms):
            er = er + wp.float64(e_real_buf[i])
        ek = wp.float64(0.0)
        if use_recip_scalar != 0:
            ek = wp.float64(e_recip_scalar[0])
        else:
            for mx in range(kx):
                ek = ek + e_recip_rows[mx]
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

    # -------------------------------------------------------------------------
    # Fused SPC/E water molecule-level Verlet real-space (O-O LJ + 9-pair erfc)
    # -------------------------------------------------------------------------
    if is_f32:

        # 32 threads (1 full warp) per molecule with 16-byte vectorized __ldg(float4*) loads,
        # coalesced [m * max_nb + k] neighbor list, and warp-shuffle reduction (zero atomics).
        @wp.kernel(module=mod, enable_backward=False)
        def spce_mol_verlet_real_lj(
            pos_o4: wp.array(dtype=wp.vec4f),
            dh12_4: wp.array(dtype=wp.vec4f),
            nl_counts: wp.array(dtype=wp.int32),
            nl_neighbors: wp.array(dtype=wp.int32),
            h_tab: wp.array(dtype=wp.vec4f),
            forces: wp.array(dtype=vec_t),
            kq_oo: scalar_t,
            kq_oh: scalar_t,
            kq_hh: scalar_t,
            c_lj_sig2: scalar_t,
            sig2_o: scalar_t,
            rc2: scalar_t,
            rc_mol2: scalar_t,
            lx: scalar_t,
            ly: scalar_t,
            lz: scalar_t,
            inv_lx: scalar_t,
            inv_ly: scalar_t,
            inv_lz: scalar_t,
            base_bits: wp.int32,
            s_min: wp.float32,
            max_bin: wp.int32,
            max_nb: wp.int32,
            n_mol: wp.int32,
        ):
            _real_mol_warp32_cuda_impl(
                pos_o4,
                dh12_4,
                nl_counts,
                nl_neighbors,
                h_tab,
                forces,
                kq_oo,
                kq_oh,
                kq_hh,
                c_lj_sig2,
                sig2_o,
                rc2,
                rc_mol2,
                lx,
                ly,
                lz,
                inv_lx,
                inv_ly,
                inv_lz,
                base_bits,
                s_min,
                max_bin,
                max_nb,
                n_mol,
            )

        @wp.kernel(module=mod, enable_backward=False)
        def spce_spread_mol_o5(
            pos: wp.array(dtype=vec_t),
            q_grid: wp.array(dtype=scalar_t),
            q_o: scalar_t,
            q_h: scalar_t,
            kx_over_lx: scalar_t,
            ky_over_ly: scalar_t,
            kz_over_lz: scalar_t,
            kx: wp.int32,
            ky: wp.int32,
            kz: wp.int32,
            n_mol: wp.int32,
        ):
            _spread_mol_o5_cuda_impl(
                pos, q_grid, q_o, q_h, kx_over_lx, ky_over_ly, kz_over_lz, kx, ky, kz, n_mol
            )

        @wp.kernel(module=mod, enable_backward=False)
        def spce_gather_fast_o5(
            pos: wp.array(dtype=vec_t),
            charges: wp.array(dtype=scalar_t),
            phi_grid: wp.array(dtype=scalar_t),
            forces_recip: wp.array(dtype=vec_t),
            kx_over_lx: scalar_t,
            ky_over_ly: scalar_t,
            kz_over_lz: scalar_t,
            kx: wp.int32,
            ky: wp.int32,
            kz: wp.int32,
            n_atoms: wp.int32,
        ):
            _gather_fast_o5_cuda_impl(
                pos,
                charges,
                phi_grid,
                forces_recip,
                kx_over_lx,
                ky_over_ly,
                kz_over_lz,
                kx,
                ky,
                kz,
                n_atoms,
            )

        @wp.kernel(module=mod, enable_backward=False)
        def spce_build_nl_naive_warp(
            pos_o4: wp.array(dtype=wp.vec4f),
            nl_counts: wp.array(dtype=wp.int32),
            nl_neighbors: wp.array(dtype=wp.int32),
            overflow_flag: wp.array(dtype=wp.int32),
            max_observed: wp.array(dtype=wp.int32),
            r_list2: scalar_t,
            lx: scalar_t,
            ly: scalar_t,
            lz: scalar_t,
            inv_lx: scalar_t,
            inv_ly: scalar_t,
            inv_lz: scalar_t,
            max_nb: wp.int32,
            n_mol: wp.int32,
        ):
            _build_nl_naive_warp_cuda_impl(
                pos_o4,
                nl_counts,
                nl_neighbors,
                overflow_flag,
                max_observed,
                r_list2,
                lx,
                ly,
                lz,
                inv_lx,
                inv_ly,
                inv_lz,
                max_nb,
                n_mol,
            )

        @wp.kernel(module=mod, enable_backward=False)
        def spce_build_nl_cell_warp(
            pos_o4: wp.array(dtype=wp.vec4f),
            mol_cells: wp.array(dtype=wp.int32),
            sorted_pos_o4: wp.array(dtype=wp.vec4f),
            sorted_ids: wp.array(dtype=wp.int32),
            cell_starts: wp.array(dtype=wp.int32),
            cell_ends: wp.array(dtype=wp.int32),
            nl_counts: wp.array(dtype=wp.int32),
            nl_neighbors: wp.array(dtype=wp.int32),
            overflow_flag: wp.array(dtype=wp.int32),
            max_observed: wp.array(dtype=wp.int32),
            r_list2: scalar_t,
            lx: scalar_t,
            ly: scalar_t,
            lz: scalar_t,
            inv_lx: scalar_t,
            inv_ly: scalar_t,
            inv_lz: scalar_t,
            nx: wp.int32,
            ny: wp.int32,
            nz: wp.int32,
            radius: wp.int32,
            max_nb: wp.int32,
            n_mol: wp.int32,
        ):
            _build_nl_cell_warp_cuda_impl(
                pos_o4,
                mol_cells,
                sorted_pos_o4,
                sorted_ids,
                cell_starts,
                cell_ends,
                nl_counts,
                nl_neighbors,
                overflow_flag,
                max_observed,
                r_list2,
                lx,
                ly,
                lz,
                inv_lx,
                inv_ly,
                inv_lz,
                nx,
                ny,
                nz,
                radius,
                max_nb,
                n_mol,
            )

    else:

        @wp.func
        def spce_coulomb_pair_force(
            d: vec_t,
            kq: scalar_t,
            alpha: scalar_t,
            rc2: scalar_t,
            inv_h: scalar_t,
            g_tab: wp.array(dtype=wp.vec4f),
        ) -> vec_t:
            r2 = wp.dot(d, d)
            if r2 > scalar_t(0.0) and r2 < rc2:
                r = wp.sqrt(r2)
                ar = alpha * r
                exp_v = ieee_exp_neg(ar * ar)
                erfc_v = ieee_erfc_with_exp(ar, exp_v)
                f_coeff = (-kq * (erfc_v + two_over_sqrt_pi * ar * exp_v)) / (r2 * r)
                return f_coeff * d
            return vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))

        @wp.kernel(module=mod, enable_backward=False)
        def spce_mol_verlet_real_lj(
            pos: wp.array(dtype=vec_t),
            nl_counts: wp.array(dtype=wp.int32),
            nl_neighbors: wp.array(dtype=wp.int32),
            g_tab: wp.array(dtype=wp.vec4f),
            forces: wp.array(dtype=vec_t),
            kq_oo: scalar_t,
            kq_oh: scalar_t,
            kq_hh: scalar_t,
            eps_o: scalar_t,
            sig2_o: scalar_t,
            alpha: scalar_t,
            rc2: scalar_t,
            rc_mol2: scalar_t,
            inv_h: scalar_t,
            lx: scalar_t,
            ly: scalar_t,
            lz: scalar_t,
            inv_lx: scalar_t,
            inv_ly: scalar_t,
            inv_lz: scalar_t,
            n_mol: wp.int32,
        ):
            m = wp.tid()
            if m >= n_mol:
                return
            io = 3 * m
            ro = pos[io]
            rh1 = pos[io + 1]
            rh2 = pos[io + 2]

            fo = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            fh1 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            fh2 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))

            cnt = nl_counts[m]
            for k in range(cnt):
                m2 = nl_neighbors[k * n_mol + m]
                jo = 3 * m2
                ro2 = pos[jo]
                raw_oo = ro2 - ro
                doo = min_image_vec3(raw_oo, lx, ly, lz, inv_lx, inv_ly, inv_lz)
                r2_oo = wp.dot(doo, doo)
                if r2_oo >= rc_mol2:
                    continue
                shift = doo - raw_oo
                rh12 = pos[jo + 1] + shift
                rh22 = pos[jo + 2] + shift
                ro2_s = ro2 + shift

                if r2_oo > scalar_t(0.0) and r2_oo < rc2:
                    sr2 = sig2_o / r2_oo
                    sr6 = sr2 * sr2 * sr2
                    lj_c = (scalar_t(24.0) * eps_o / r2_oo) * (
                        scalar_t(2.0) * (sr6 * sr6) - sr6
                    )
                    r_oo = wp.sqrt(r2_oo)
                    ar_oo = alpha * r_oo
                    exp_oo = ieee_exp_neg(ar_oo * ar_oo)
                    erfc_oo = ieee_erfc_with_exp(ar_oo, exp_oo)
                    coul_c = (
                        kq_oo * (erfc_oo + two_over_sqrt_pi * ar_oo * exp_oo)
                    ) / (r2_oo * r_oo)
                    fo = fo - (lj_c + coul_c) * doo

                fo = fo + spce_coulomb_pair_force(rh12 - ro, kq_oh, alpha, rc2, inv_h, g_tab)
                fo = fo + spce_coulomb_pair_force(rh22 - ro, kq_oh, alpha, rc2, inv_h, g_tab)
                fh1 = fh1 + spce_coulomb_pair_force(ro2_s - rh1, kq_oh, alpha, rc2, inv_h, g_tab)
                fh1 = fh1 + spce_coulomb_pair_force(rh12 - rh1, kq_hh, alpha, rc2, inv_h, g_tab)
                fh1 = fh1 + spce_coulomb_pair_force(rh22 - rh1, kq_hh, alpha, rc2, inv_h, g_tab)
                fh2 = fh2 + spce_coulomb_pair_force(ro2_s - rh2, kq_oh, alpha, rc2, inv_h, g_tab)
                fh2 = fh2 + spce_coulomb_pair_force(rh12 - rh2, kq_hh, alpha, rc2, inv_h, g_tab)
                fh2 = fh2 + spce_coulomb_pair_force(rh22 - rh2, kq_hh, alpha, rc2, inv_h, g_tab)

            forces[io] = fo
            forces[io + 1] = fh1
            forces[io + 2] = fh2

        spce_spread_mol_o5 = None
        spce_gather_fast_o5 = None
        spce_build_nl_naive_warp = None
        spce_build_nl_cell_warp = None

    # Molecule-coherent Velocity-Verlet step1: wraps (O, H1, H2) by the same box shift so O stays
    # strictly in [0, L) (preventing unwrapped-coordinate Verlet rebuild storms) without breaking O-H bonds.
    @wp.kernel(module=mod, enable_backward=False)
    def spce_verlet_step1_wrap_o(
        pos: wp.array(dtype=vec_t),
        vel: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        pos_o: wp.array(dtype=vec_t),
        half_dt_over_mo: scalar_t,
        half_dt_over_mh: scalar_t,
        dt: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        io = 3 * m
        ih1 = io + 1
        ih2 = io + 2

        vo = vel[io] + half_dt_over_mo * forces[io]
        vh1 = vel[ih1] + half_dt_over_mh * forces[ih1]
        vh2 = vel[ih2] + half_dt_over_mh * forces[ih2]
        vel[io] = vo
        vel[ih1] = vh1
        vel[ih2] = vh2

        po = pos[io] + dt * vo
        ph1 = pos[ih1] + dt * vh1
        ph2 = pos[ih2] + dt * vh2

        po_w = vec_t(wrap1d(po[0], lx), wrap1d(po[1], ly), wrap1d(po[2], lz))
        shift = po_w - po
        pos[io] = po_w
        pos[ih1] = ph1 + shift
        pos[ih2] = ph2 + shift
        pos_o[m] = po_w

    # Fused step1 + packed float4 molecule geometry extraction + certified displacement & budget check.
    @wp.kernel(module=mod, enable_backward=False)
    def spce_verlet_step1_fused(
        pos: wp.array(dtype=vec_t),
        vel: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        pos_o4: wp.array(dtype=wp.vec4f),
        dh12_4: wp.array(dtype=wp.vec4f),
        ref_pos_o4: wp.array(dtype=wp.vec4f),
        needs_rebuild: wp.array(dtype=wp.int32),
        max_disp_out: wp.array(dtype=scalar_t),
        half_dt_over_mo: scalar_t,
        half_dt_over_mh: scalar_t,
        dt: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        half_thresh2: scalar_t,
        max_abs_coord_budget: scalar_t,
        track_max_disp: wp.int32,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        io = 3 * m
        ih1 = io + 1
        ih2 = io + 2

        vo = vel[io] + half_dt_over_mo * forces[io]
        vh1 = vel[ih1] + half_dt_over_mh * forces[ih1]
        vh2 = vel[ih2] + half_dt_over_mh * forces[ih2]
        vel[io] = vo
        vel[ih1] = vh1
        vel[ih2] = vh2

        po = pos[io] + dt * vo
        ph1 = pos[ih1] + dt * vh1
        ph2 = pos[ih2] + dt * vh2

        po_w = vec_t(wrap1d(po[0], lx), wrap1d(po[1], ly), wrap1d(po[2], lz))
        shift = po_w - po
        ph1_w = ph1 + shift
        ph2_w = ph2 + shift
        pos[io] = po_w
        pos[ih1] = ph1_w
        pos[ih2] = ph2_w

        h1 = ph1_w - po_w
        h2 = ph2_w - po_w
        pos_o4[m] = wp.vec4f(wp.float32(po_w[0]), wp.float32(po_w[1]), wp.float32(po_w[2]), 0.0)
        dh12_4[2 * m] = wp.vec4f(wp.float32(h1[0]), wp.float32(h1[1]), wp.float32(h1[2]), 0.0)
        dh12_4[2 * m + 1] = wp.vec4f(wp.float32(h2[0]), wp.float32(h2[1]), wp.float32(h2[2]), 0.0)

        ref4 = ref_pos_o4[m]
        ref_v = vec_t(scalar_t(ref4[0]), scalar_t(ref4[1]), scalar_t(ref4[2]))
        dr = min_image_vec3(po_w - ref_v, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        d2 = wp.dot(dr, dr)
        if d2 > half_thresh2 or d2 - d2 != scalar_t(0.0):
            wp.atomic_or(needs_rebuild, 0, 1)
        ax = wp.abs(po_w[0])
        ay = wp.abs(po_w[1])
        az = wp.abs(po_w[2])
        if ax - ax != scalar_t(0.0) or ay - ay != scalar_t(0.0) or az - az != scalar_t(0.0):
            wp.atomic_or(needs_rebuild, 0, 2)
        else:
            cmax = wp.max(wp.max(ax, ay), az)
            if cmax > max_abs_coord_budget:
                wp.atomic_or(needs_rebuild, 0, 2)
        if track_max_disp != 0:
            wp.atomic_max(max_disp_out, 0, d2)

    @wp.kernel(module=mod, enable_backward=False)
    def spce_verlet_step2(
        vel: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        half_dt_over_mo: scalar_t,
        half_dt_over_mh: scalar_t,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        io = 3 * m
        vel[io] = vel[io] + half_dt_over_mo * forces[io]
        vel[io + 1] = vel[io + 1] + half_dt_over_mh * forces[io + 1]
        vel[io + 2] = vel[io + 2] + half_dt_over_mh * forces[io + 2]

    @wp.kernel(module=mod, enable_backward=False)
    def spce_verlet_step2_combine(
        vel: wp.array(dtype=vec_t),
        forces_real: wp.array(dtype=vec_t),
        forces_recip: wp.array(dtype=vec_t),
        half_dt_over_mo: scalar_t,
        half_dt_over_mh: scalar_t,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        io = 3 * m
        fo = forces_real[io] + forces_recip[io]
        fh1 = forces_real[io + 1] + forces_recip[io + 1]
        fh2 = forces_real[io + 2] + forces_recip[io + 2]
        forces_real[io] = fo
        forces_real[io + 1] = fh1
        forces_real[io + 2] = fh2
        vel[io] = vel[io] + half_dt_over_mo * fo
        vel[io + 1] = vel[io + 1] + half_dt_over_mh * fh1
        vel[io + 2] = vel[io + 2] + half_dt_over_mh * fh2

    # Bit-identical fused interior step2(t) + step1(t+1) inside multi-step batches.
    @wp.kernel(module=mod, enable_backward=False)
    def spce_verlet_step2_step1_fused(
        pos: wp.array(dtype=vec_t),
        vel: wp.array(dtype=vec_t),
        forces_real: wp.array(dtype=vec_t),
        forces_recip: wp.array(dtype=vec_t),
        pos_o4: wp.array(dtype=wp.vec4f),
        dh12_4: wp.array(dtype=wp.vec4f),
        ref_pos_o4: wp.array(dtype=wp.vec4f),
        needs_rebuild: wp.array(dtype=wp.int32),
        max_disp_out: wp.array(dtype=scalar_t),
        half_dt_over_mo: scalar_t,
        half_dt_over_mh: scalar_t,
        dt: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        half_thresh2: scalar_t,
        max_abs_coord_budget: scalar_t,
        track_max_disp: wp.int32,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        io = 3 * m
        ih1 = io + 1
        ih2 = io + 2

        fo = forces_real[io] + forces_recip[io]
        fh1 = forces_real[ih1] + forces_recip[ih1]
        fh2 = forces_real[ih2] + forces_recip[ih2]

        vo = (vel[io] + half_dt_over_mo * fo) + half_dt_over_mo * fo
        vh1 = (vel[ih1] + half_dt_over_mh * fh1) + half_dt_over_mh * fh1
        vh2 = (vel[ih2] + half_dt_over_mh * fh2) + half_dt_over_mh * fh2
        vel[io] = vo
        vel[ih1] = vh1
        vel[ih2] = vh2

        po = pos[io] + dt * vo
        ph1 = pos[ih1] + dt * vh1
        ph2 = pos[ih2] + dt * vh2

        po_w = vec_t(wrap1d(po[0], lx), wrap1d(po[1], ly), wrap1d(po[2], lz))
        shift = po_w - po
        ph1_w = ph1 + shift
        ph2_w = ph2 + shift
        pos[io] = po_w
        pos[ih1] = ph1_w
        pos[ih2] = ph2_w

        h1 = ph1_w - po_w
        h2 = ph2_w - po_w
        pos_o4[m] = wp.vec4f(wp.float32(po_w[0]), wp.float32(po_w[1]), wp.float32(po_w[2]), 0.0)
        dh12_4[2 * m] = wp.vec4f(wp.float32(h1[0]), wp.float32(h1[1]), wp.float32(h1[2]), 0.0)
        dh12_4[2 * m + 1] = wp.vec4f(wp.float32(h2[0]), wp.float32(h2[1]), wp.float32(h2[2]), 0.0)

        ref4 = ref_pos_o4[m]
        ref_v = vec_t(scalar_t(ref4[0]), scalar_t(ref4[1]), scalar_t(ref4[2]))
        dr = min_image_vec3(po_w - ref_v, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        d2 = wp.dot(dr, dr)
        if d2 > half_thresh2 or d2 - d2 != scalar_t(0.0):
            wp.atomic_or(needs_rebuild, 0, 1)
        ax = wp.abs(po_w[0])
        ay = wp.abs(po_w[1])
        az = wp.abs(po_w[2])
        if ax - ax != scalar_t(0.0) or ay - ay != scalar_t(0.0) or az - az != scalar_t(0.0):
            wp.atomic_or(needs_rebuild, 0, 2)
        else:
            cmax = wp.max(wp.max(ax, ay), az)
            if cmax > max_abs_coord_budget:
                wp.atomic_or(needs_rebuild, 0, 2)
        if track_max_disp != 0:
            wp.atomic_max(max_disp_out, 0, d2)

    @wp.kernel(module=mod, enable_backward=False)
    def extract_o_pos(
        pos: wp.array(dtype=vec_t),
        pos_o: wp.array(dtype=vec_t),
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        pos_o[m] = pos[3 * m]

    @wp.kernel(module=mod, enable_backward=False)
    def spce_extract_mol_geom(
        pos: wp.array(dtype=vec_t),
        pos_o4: wp.array(dtype=wp.vec4f),
        dh12_4: wp.array(dtype=wp.vec4f),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        io = 3 * m
        po = pos[io]
        po_w = vec_t(wrap1d(po[0], lx), wrap1d(po[1], ly), wrap1d(po[2], lz))
        shift = po_w - po
        ph1_w = pos[io + 1] + shift
        ph2_w = pos[io + 2] + shift
        pos[io] = po_w
        pos[io + 1] = ph1_w
        pos[io + 2] = ph2_w
        h1 = ph1_w - po_w
        h2 = ph2_w - po_w
        pos_o4[m] = wp.vec4f(wp.float32(po_w[0]), wp.float32(po_w[1]), wp.float32(po_w[2]), 0.0)
        dh12_4[2 * m] = wp.vec4f(wp.float32(h1[0]), wp.float32(h1[1]), wp.float32(h1[2]), 0.0)
        dh12_4[2 * m + 1] = wp.vec4f(wp.float32(h2[0]), wp.float32(h2[1]), wp.float32(h2[2]), 0.0)

    @wp.kernel(module=mod, enable_backward=False)
    def spce_compute_mol_cell_keys(
        pos_o4: wp.array(dtype=wp.vec4f),
        mol_cells: wp.array(dtype=wp.int32),
        sort_keys: wp.array(dtype=wp.int32),
        sort_vals: wp.array(dtype=wp.int32),
        nx_over_lx: scalar_t,
        ny_over_ly: scalar_t,
        nz_over_lz: scalar_t,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        p = pos_o4[m]
        cx = wp.int32(wp.floor(scalar_t(p[0]) * nx_over_lx))
        cy = wp.int32(wp.floor(scalar_t(p[1]) * ny_over_ly))
        cz = wp.int32(wp.floor(scalar_t(p[2]) * nz_over_lz))
        cx = wp.clamp(cx, 0, nx - 1)
        cy = wp.clamp(cy, 0, ny - 1)
        cz = wp.clamp(cz, 0, nz - 1)
        c = (cx * ny + cy) * nz + cz
        mol_cells[m] = c
        sort_keys[m] = c
        sort_vals[m] = m

    @wp.kernel(module=mod, enable_backward=False)
    def spce_find_cell_bounds_gather(
        sorted_keys: wp.array(dtype=wp.int32),
        sorted_vals: wp.array(dtype=wp.int32),
        pos_o4: wp.array(dtype=wp.vec4f),
        sorted_pos_o4: wp.array(dtype=wp.vec4f),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        n_mol: wp.int32,
    ):
        i = wp.tid()
        if i >= n_mol:
            return
        k = sorted_keys[i]
        m = sorted_vals[i]
        sorted_pos_o4[i] = pos_o4[m]
        if i == 0 or sorted_keys[i - 1] != k:
            cell_starts[k] = i
        if i == n_mol - 1 or sorted_keys[i + 1] != k:
            cell_ends[k] = i + 1

    return SPMEKernels(
        bspline_spread_atomic_o4=bspline_spread_atomic_o4,
        bspline_spread_atomic_o5=bspline_spread_atomic_o5,
        bspline_spread_ad_o4=bspline_spread_ad_o4,
        bspline_spread_ad_o5=bspline_spread_ad_o5,
        compute_grid_cell_keys=compute_grid_cell_keys,
        find_grid_bounds=find_grid_bounds,
        bspline_spread_det_o4=bspline_spread_det_o4,
        bspline_spread_det_o5=bspline_spread_det_o5,
        recip_multiply=recip_multiply,
        recip_energy_reduce_rows=recip_energy_reduce_rows,
        bspline_gather_o4=bspline_gather_o4,
        bspline_gather_o5=bspline_gather_o5,
        add_scaled_grid_grad=add_scaled_grid_grad,
        real_naive=real_naive,
        real_cell=real_cell,
        real_verlet=real_verlet,
        real_naive_energy=real_naive_energy,
        exc_atomic=exc_atomic,
        exc_det=exc_det,
        gather_exc_forces=gather_exc_forces,
        exc_energy=exc_energy,
        dipole_sum=dipole_sum,
        dipole_sum_ad=dipole_sum_ad,
        dipole_force=dipole_force,
        sum_terms=sum_terms,
        spce_mol_verlet_real_lj=spce_mol_verlet_real_lj,
        spce_verlet_step1_wrap_o=spce_verlet_step1_wrap_o,
        spce_verlet_step2=spce_verlet_step2,
        extract_o_pos=extract_o_pos,
        spce_extract_mol_geom=spce_extract_mol_geom,
        spce_spread_mol_o5=spce_spread_mol_o5,
        spce_gather_fast_o5=spce_gather_fast_o5,
        spce_verlet_step1_fused=spce_verlet_step1_fused,
        spce_verlet_step2_combine=spce_verlet_step2_combine,
        spce_verlet_step2_step1_fused=spce_verlet_step2_step1_fused,
        spce_compute_mol_cell_keys=spce_compute_mol_cell_keys,
        spce_find_cell_bounds_gather=spce_find_cell_bounds_gather,
        spce_build_nl_naive_warp=spce_build_nl_naive_warp,
        spce_build_nl_cell_warp=spce_build_nl_cell_warp,
    )


def get_spme_kernels(dtype: DTypeLike = np.float64) -> SPMEKernels:
    """Return cached pure IEEE-754 SPME kernels for `dtype`."""
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return make_spme_kernels(scalar_t, vec_t, suffix)


@lru_cache(maxsize=4)
def _make_spce_bonded_excl_kernel(scalar_t: Any, vec_t: Any, suffix: str) -> Any:
    """Compile fused SPC/E bonded + intramolecular Ewald exclusion kernel (uses wp.acos)."""
    mod = f"atoms_spme_water_bonded_{suffix}"
    two_over_sqrt_pi = scalar_t(_TWO_OVER_SQRT_PI)
    four_over_three_sqrt_pi = scalar_t(_FOUR_OVER_THREE_SQRT_PI)
    c_f1 = scalar_t(-0.6)
    c_f2 = scalar_t(3.0 / 14.0)
    c_f3 = scalar_t(-1.0 / 18.0)
    c_f4 = scalar_t(1.0 / 88.0)

    @wp.func
    def excl_pair_force(d: vec_t, r2: scalar_t, r: scalar_t, kq: scalar_t, alpha: scalar_t) -> vec_t:
        ar = alpha * r
        if ar < scalar_t(0.05):
            ar2 = ar * ar
            alpha3 = alpha * alpha * alpha
            term = alpha3 * four_over_three_sqrt_pi * (
                scalar_t(1.0) + ar2 * (c_f1 + ar2 * (c_f2 + ar2 * (c_f3 + ar2 * c_f4)))
            )
            return (kq * term) * d
        erf_v = wp.erf(ar)
        exp_v = wp.exp(-ar * ar)
        coeff = kq * (erf_v - two_over_sqrt_pi * ar * exp_v) / (r2 * r)
        return coeff * d

    @wp.kernel(module=mod, enable_backward=False)
    def spce_bonded_and_excl(
        pos: wp.array(dtype=vec_t),
        forces: wp.array(dtype=vec_t),
        oh_overflow: wp.array(dtype=wp.int32),
        r0: scalar_t,
        kbond: scalar_t,
        theta0: scalar_t,
        kang: scalar_t,
        kq_oh: scalar_t,
        kq_hh: scalar_t,
        alpha: scalar_t,
        r_oh_pad: scalar_t,
        n_mol: wp.int32,
    ):
        m = wp.tid()
        if m >= n_mol:
            return
        io = 3 * m
        ih1 = io + 1
        ih2 = io + 2
        ro = pos[io]
        rh1 = pos[ih1]
        rh2 = pos[ih2]

        d1 = rh1 - ro
        d2 = rh2 - ro
        d12 = rh2 - rh1
        r1_sq = wp.dot(d1, d1)
        r2_sq = wp.dot(d2, d2)
        r12_sq = wp.dot(d12, d12)

        fo = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        fh1 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        fh2 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))

        r1 = wp.sqrt(r1_sq)
        r2 = wp.sqrt(r2_sq)
        if r1 > r_oh_pad or r2 > r_oh_pad:
            oh_overflow[0] = 1

        if r1 > scalar_t(0.0):
            fb1 = d1 * (-kbond * (scalar_t(1.0) - r0 / r1))
            fh1 = fh1 + fb1
            fo = fo - fb1
            # Intramolecular O-H1 Ewald exclusion correction (d1 = r_H1 - r_O)
            fe1 = excl_pair_force(d1, r1_sq, r1, kq_oh, alpha)
            fo = fo + fe1
            fh1 = fh1 - fe1

        if r2 > scalar_t(0.0):
            fb2 = d2 * (-kbond * (scalar_t(1.0) - r0 / r2))
            fh2 = fh2 + fb2
            fo = fo - fb2
            # Intramolecular O-H2 Ewald exclusion correction (d2 = r_H2 - r_O)
            fe2 = excl_pair_force(d2, r2_sq, r2, kq_oh, alpha)
            fo = fo + fe2
            fh2 = fh2 - fe2

        if r12_sq > scalar_t(0.0):
            r12 = wp.sqrt(r12_sq)
            fe12 = excl_pair_force(d12, r12_sq, r12, kq_hh, alpha)
            fh1 = fh1 + fe12
            fh2 = fh2 - fe12

        if r1 > scalar_t(0.0) and r2 > scalar_t(0.0):
            inv_r1r2 = scalar_t(1.0) / (r1 * r2)
            cos_t = wp.clamp(wp.dot(d1, d2) * inv_r1r2, scalar_t(-1.0), scalar_t(1.0))
            s2 = scalar_t(1.0) - cos_t * cos_t
            if s2 > scalar_t(1e-12):
                sin_t = wp.sqrt(s2)
                theta = wp.acos(cos_t)
                coeff = kang * (theta - theta0) / sin_t
                fa1 = (d2 * inv_r1r2 - d1 * (cos_t / r1_sq)) * coeff
                fa2 = (d1 * inv_r1r2 - d2 * (cos_t / r2_sq)) * coeff
                fh1 = fh1 + fa1
                fh2 = fh2 + fa2
                fo = fo - (fa1 + fa2)

        forces[io] = forces[io] + fo
        forces[ih1] = forces[ih1] + fh1
        forces[ih2] = forces[ih2] + fh2

    return spce_bonded_and_excl


def _normalize_spme_exceptions(
    charges_f64: np.ndarray,
    exclusions: Sequence[Sequence[int]] | np.ndarray | None,
    pairs14: Sequence[Sequence[Any]] | np.ndarray | None,
    coulomb14_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Canonicalize exclusions and 1-4 pairs (accepts `(i, j)` or `(i, j, scale)` pairs14)."""
    if pairs14 is None or len(pairs14) == 0:
        return _normalize_exceptions(charges_f64, exclusions, (), coulomb14_scale)
    first = pairs14[0]
    if len(first) == 2:
        return _normalize_exceptions(charges_f64, exclusions, pairs14, coulomb14_scale)

    n_atoms = int(charges_f64.shape[0])
    excl_i, excl_j, _, _, _, _ = _normalize_exceptions(charges_f64, exclusions, (), coulomb14_scale)
    excl_set = {(int(a), int(b)) for a, b in zip(excl_i, excl_j, strict=True)}
    p14_map: dict[tuple[int, int], float] = {}
    for entry in pairs14:
        if len(entry) != 3:
            raise ValueError(f"pairs14 entries must have length 2 or 3, got {len(entry)}.")
        a = _to_index(entry[0], "pairs14")
        b = _to_index(entry[1], "pairs14")
        s = _validate_finite_scalar(entry[2], "pairs14.scale")
        if a < 0 or a >= n_atoms or b < 0 or b >= n_atoms:
            raise ValueError(f"pairs14 atom index ({a}, {b}) out of bounds for {n_atoms} atoms.")
        if a == b:
            continue
        p = (a, b) if a < b else (b, a)
        if p not in excl_set:
            p14_map[p] = s

    sorted_excl = sorted(excl_set)
    sorted_p14 = sorted(p14_map.items())
    exc_i_list = [i for i, _ in sorted_excl] + [p[0] for p, _ in sorted_p14]
    exc_j_list = [j for _, j in sorted_excl] + [p[1] for p, _ in sorted_p14]
    exc_qp_list = [0.0] * len(sorted_excl) + [
        s * float(charges_f64[p[0]]) * float(charges_f64[p[1]]) for p, s in sorted_p14
    ]

    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for a, b in sorted(excl_set | set(p14_map.keys())):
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


@dataclass
class SPMEBuffers:
    """Preallocated GPU/CPU workspace and cuFFT plans for zero-allocation SPME evaluation."""

    n_atoms: int
    n_exceptions: int
    dtype: np.dtype[Any]
    scalar_t: Any
    vec_t: Any
    device: str
    is_cuda: bool
    requires_grad: bool
    deterministic: bool
    params: SPMEParams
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
    influence: wp.array
    q_grid: wp.array
    q_hat: wp.array
    phi_grid: wp.array
    e_recip_grid: wp.array
    e_recip_rows: wp.array
    e_recip_scalar: wp.array
    e_real_buf: wp.array
    e_exc_buf: wp.array
    dipole_buf: wp.array
    forces: wp.array
    energy: wp.array
    term_energies: wp.array
    cufft: CuFFTPlan3D | None = None
    cell_grid: CellGrid | None = None
    cell_buffers: CellListBuffers | None = None
    det_keys: wp.array | None = None
    det_vals: wp.array | None = None
    det_starts: wp.array | None = None
    det_ends: wp.array | None = None
    det_fracs: wp.array | None = None
    det_end_bit: int = 32
    exc_csr_starts: wp.array | None = None
    exc_csr_ends: wp.array | None = None
    exc_csr_slots: wp.array | None = None
    exc_slot_forces: wp.array | None = None

    @classmethod
    def from_system(
        cls,
        charges: ArrayLike,
        box: BoxLike | None = None,
        alpha: float | None = None,
        rc: float | None = None,
        grid: Sequence[int] | None = None,
        *,
        order: int = 5,
        exclusions: Sequence[Sequence[int]] | np.ndarray | None = (),
        pairs14: Sequence[Sequence[Any]] | np.ndarray | None = (),
        coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
        coulomb_const: float = COULOMB_CONST,
        exc_pbc: bool = False,
        include_background: bool = True,
        include_dipole: bool = False,
        epsilon_surf: float = 1.0,
        params: SPMEParams | None = None,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
        requires_grad: bool = False,
        deterministic: bool | None = None,
    ) -> Self:
        wp.init()
        np_dtype, scalar_t, vec_t, suffix = resolve_dtype(dtype)
        dev_obj = wp.get_device(device)
        dev = str(dev_obj)
        is_cuda = bool(dev_obj.is_cuda)
        req_grad = _validate_bool_flag(requires_grad, "requires_grad")
        det = (
            (suffix == "f64")
            if deterministic is None
            else _validate_bool_flag(deterministic, "deterministic")
        )

        if params is None:
            if alpha is None or rc is None or grid is None:
                raise ValueError("alpha, rc, and grid are required when params is None.")
            resolved_params = SPMEParams(
                box=box,  # type: ignore[arg-type]
                alpha=alpha,
                rc=rc,
                grid=grid,  # type: ignore[arg-type]
                order=order,
                coulomb_const=coulomb_const,
                coulomb14_scale=coulomb14_scale,
                exc_pbc=exc_pbc,
                include_background=include_background,
                include_dipole=include_dipole,
                epsilon_surf=epsilon_surf,
            )
        else:
            if not isinstance(params, SPMEParams):
                raise TypeError(f"params must be SPMEParams, not {type(params).__name__}.")
            resolved_params = params

        ensure_no_bool(charges, "charges")
        q_f64 = _validate_charges(charges, len(charges))
        n_atoms = int(q_f64.shape[0])

        (
            exc_i_np,
            exc_j_np,
            exc_qp_f64,
            skip_starts_np,
            skip_ends_np,
            skip_nbrs_np,
        ) = _normalize_spme_exceptions(
            q_f64, exclusions, pairs14, resolved_params.coulomb14_scale
        )
        n_exc = int(exc_i_np.shape[0])

        kx, ky, kz = resolved_params.grid
        kz_half = kz // 2 + 1
        n_grid = kx * ky * kz
        n_half = kx * ky * kz_half

        influence_f64 = _build_influence_grid(
            resolved_params.box,
            resolved_params.alpha,
            resolved_params.grid,
            resolved_params.order,
            resolved_params.coulomb_const,
        )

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

        cell_grid: CellGrid | None
        cell_bufs: CellListBuffers | None
        try:
            cell_grid = compute_cell_grid(resolved_params.box, resolved_params.rc)
            cell_bufs = CellListBuffers.allocate(
                n_atoms, cell_grid.num_cells, dtype=np_dtype, device=dev, requires_grad=req_grad
            )
        except ValueError:
            cell_grid = None
            cell_bufs = None

        q_grid = wp.zeros(n_grid, dtype=scalar_t, device=dev, requires_grad=req_grad)
        q_hat = wp.zeros(2 * n_half, dtype=scalar_t, device=dev)
        phi_grid = wp.zeros(n_grid, dtype=scalar_t, device=dev)

        cufft_plan: CuFFTPlan3D | None = None
        if is_cuda:
            cufft_plan = CuFFTPlan3D(kx, ky, kz, np_dtype, dev)
            cufft_plan.warmup(q_grid, q_hat, phi_grid)

        det_keys = det_vals = det_starts = det_ends = det_fracs = None
        det_end_bit = max(1, int(n_grid).bit_length())
        if det:
            sort_cap = max(1, 2 * n_atoms)
            det_keys = wp.empty(sort_cap, dtype=wp.int32, device=dev)
            det_vals = wp.empty(sort_cap, dtype=wp.int32, device=dev)
            det_starts = wp.zeros(n_grid, dtype=wp.int32, device=dev)
            det_ends = wp.zeros(n_grid, dtype=wp.int32, device=dev)
            det_fracs = wp.empty(n_atoms, dtype=vec_t, device=dev)

        exc_csr_starts_wp = exc_csr_ends_wp = exc_csr_slots_wp = exc_slot_forces_wp = None
        if det:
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

        return cls(
            n_atoms=n_atoms,
            n_exceptions=n_exc,
            dtype=np_dtype,
            scalar_t=scalar_t,
            vec_t=vec_t,
            device=dev,
            is_cuda=is_cuda,
            requires_grad=req_grad,
            deterministic=det,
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
            influence=wp.array(influence_f64.astype(np_dtype, copy=False), dtype=scalar_t, device=dev),
            q_grid=q_grid,
            q_hat=q_hat,
            phi_grid=phi_grid,
            e_recip_grid=wp.zeros(n_half, dtype=scalar_t, device=dev),
            e_recip_rows=wp.zeros(kx, dtype=wp.float64, device=dev),
            e_recip_scalar=wp.zeros(1, dtype=scalar_t, device=dev, requires_grad=req_grad),
            e_real_buf=wp.zeros(n_atoms, dtype=scalar_t, device=dev, requires_grad=req_grad),
            e_exc_buf=wp.zeros(n_exc, dtype=scalar_t, device=dev, requires_grad=req_grad),
            dipole_buf=wp.zeros(1, dtype=vec_t, device=dev, requires_grad=req_grad),
            forces=wp.zeros(n_atoms, dtype=vec_t, device=dev),
            energy=wp.zeros(1, dtype=scalar_t, device=dev, requires_grad=req_grad),
            term_energies=wp.zeros(6, dtype=scalar_t, device=dev, requires_grad=req_grad),
            cufft=cufft_plan,
            cell_grid=cell_grid,
            cell_buffers=cell_bufs,
            det_keys=det_keys,
            det_vals=det_vals,
            det_starts=det_starts,
            det_ends=det_ends,
            det_fracs=det_fracs,
            det_end_bit=det_end_bit,
            exc_csr_starts=exc_csr_starts_wp,
            exc_csr_ends=exc_csr_ends_wp,
            exc_csr_slots=exc_csr_slots_wp,
            exc_slot_forces=exc_slot_forces_wp,
        )

    def ensure_grad(self) -> None:
        if not self.requires_grad:
            kx, ky, kz = self.params.grid
            self.q_grid = wp.zeros(
                kx * ky * kz, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.e_recip_scalar = wp.zeros(
                1, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.e_real_buf = wp.zeros(
                self.n_atoms, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.e_exc_buf = wp.zeros(
                self.n_exceptions, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.dipole_buf = wp.zeros(1, dtype=self.vec_t, device=self.device, requires_grad=True)
            self.energy = wp.zeros(1, dtype=self.scalar_t, device=self.device, requires_grad=True)
            self.term_energies = wp.zeros(
                6, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.requires_grad = True

    def zero_grad(self) -> None:
        for arr in (
            self.q_grid,
            self.e_recip_scalar,
            self.e_real_buf,
            self.e_exc_buf,
            self.dipole_buf,
            self.energy,
            self.term_energies,
        ):
            if arr.grad is not None:
                arr.grad.zero_()

    def close(self) -> None:
        if self.cufft is not None:
            self.cufft.close()


def _exec_fft_r2c(buffers: SPMEBuffers) -> None:
    kx, ky, kz = buffers.params.grid
    if buffers.is_cuda:
        assert buffers.cufft is not None
        buffers.cufft.exec_r2c(buffers.q_grid, buffers.q_hat)
    else:
        q_np = buffers.q_grid.numpy().reshape((kx, ky, kz))
        hat = np.fft.rfftn(q_np)
        cplx_dtype = np.complex128 if buffers.dtype == np.dtype(np.float64) else np.complex64
        hat_c = np.ascontiguousarray(hat.astype(cplx_dtype, copy=False))
        buffers.q_hat.numpy()[:] = hat_c.view(buffers.dtype).ravel()


def _exec_fft_c2r(buffers: SPMEBuffers) -> None:
    kx, ky, kz = buffers.params.grid
    kz_half = kz // 2 + 1
    if buffers.is_cuda:
        assert buffers.cufft is not None
        buffers.cufft.exec_c2r(buffers.q_hat, buffers.phi_grid)
    else:
        cplx_dtype = np.complex128 if buffers.dtype == np.dtype(np.float64) else np.complex64
        hat = buffers.q_hat.numpy().view(cplx_dtype).reshape((kx, ky, kz_half))
        # Match unnormalized cuFFT C2R/Z2D output by scaling irfftn by Kx * Ky * Kz.
        phi = np.fft.irfftn(hat, s=(kx, ky, kz), axes=(0, 1, 2)) * float(kx * ky * kz)
        buffers.phi_grid.numpy()[:] = np.ascontiguousarray(
            phi.astype(buffers.dtype, copy=False)
        ).ravel()


def _resolve_spme_method(
    n_atoms: int,
    box: tuple[float, float, float],
    rc: float,
    cell_grid: CellGrid | None,
    method: str,
    neighbor_list: VerletNeighborList | None,
) -> Literal["naive", "cell_list", "verlet"]:
    if method not in ("auto", "naive", "cell_list", "verlet"):
        raise ValueError(
            f"method must be 'auto', 'naive', 'cell_list', or 'verlet', got {method!r}."
        )
    if method == "verlet":
        if neighbor_list is None:
            raise ValueError("method='verlet' requires neighbor_list.")
        return "verlet"
    if method == "naive":
        return "naive"
    if method == "cell_list":
        if cell_grid is None:
            compute_cell_grid(box, rc)
        return "cell_list"
    if neighbor_list is not None:
        return "verlet"
    if n_atoms <= _AUTO_NAIVE_CUTOFF or cell_grid is None:
        return "naive"
    return "cell_list"


def spme_energy_forces_wp(
    pos_wp: wp.array,
    buffers: SPMEBuffers,
    *,
    forces_wp: wp.array | None = None,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
    method: str = "auto",
    compute_energy: bool = True,
    compute_terms: bool = True,
    cell_list: PeriodicCellList | None = None,
    neighbor_list: VerletNeighborList | None = None,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> PeriodicCellList | None:
    """Evaluate SPME forces and optional energies on resident Warp arrays (CUDA-graph safe)."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    if np_dtype != buffers.dtype:
        raise ValueError(f"pos_wp dtype {np_dtype} != buffers dtype {buffers.dtype}.")
    dev = buffers.device if device is None else str(wp.get_device(device))
    if dev != buffers.device:
        raise ValueError(f"device {dev} != buffers device {buffers.device}.")
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t, expected_len=buffers.n_atoms)

    f_wp = buffers.forces if forces_wp is None else forces_wp
    e_wp = buffers.energy if energy_wp is None else energy_wp
    t_wp = buffers.term_energies if term_energies_wp is None else term_energies_wp
    n_atoms = buffers.n_atoms
    params = buffers.params
    compute_any_e = bool(compute_energy or compute_terms)

    if n_atoms == 0:
        if compute_terms:
            t_wp.zero_()
        if compute_energy:
            e_wp.zero_()
        return cell_list

    chosen = _resolve_spme_method(
        n_atoms, params.box, params.rc, buffers.cell_grid, method, neighbor_list
    )
    lx, ly, lz = params.box
    inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
    rc2 = params.rc * params.rc
    compute_e_i = 1 if compute_any_e else 0
    kx, ky, kz = params.grid
    kz_half = kz // 2 + 1
    n_half = kx * ky * kz_half
    kernels = get_spme_kernels(np_dtype)

    # 1. Real space (overwrites f_wp)
    if chosen == "verlet":
        assert neighbor_list is not None
        wp.launch(
            kernels.real_verlet,
            dim=n_atoms,
            inputs=[
                pos_wp,
                buffers.charges,
                neighbor_list.counts,
                neighbor_list.neighbors,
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
    elif chosen == "naive":
        wp.launch(
            kernels.real_naive,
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
        assert buffers.cell_grid is not None
        if cell_list is None:
            cell_list = build_cell_list_wp(
                pos_wp,
                params.box,
                params.rc,
                buffers=buffers.cell_buffers,
                grid=buffers.cell_grid,
                dtype=np_dtype,
                device=dev,
            )
        wp.launch(
            kernels.real_cell,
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

    # 2. Reciprocal space: B-spline spread -> R2C FFT -> G multiply -> C2R FFT -> B-spline gather
    if buffers.deterministic:
        assert (
            buffers.det_keys is not None
            and buffers.det_vals is not None
            and buffers.det_starts is not None
            and buffers.det_ends is not None
            and buffers.det_fracs is not None
        )
        buffers.det_starts.zero_()
        buffers.det_ends.zero_()
        wp.launch(
            kernels.compute_grid_cell_keys,
            dim=n_atoms,
            inputs=[
                pos_wp,
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                kx,
                ky,
                kz,
                buffers.det_keys,
                buffers.det_vals,
                buffers.det_fracs,
                n_atoms,
            ],
            device=dev,
        )
        wp.utils.radix_sort_pairs(buffers.det_keys, buffers.det_vals, n_atoms)
        wp.launch(
            kernels.find_grid_bounds,
            dim=n_atoms,
            inputs=[buffers.det_keys, buffers.det_starts, buffers.det_ends, n_atoms],
            device=dev,
        )
        det_spread_k = (
            kernels.bspline_spread_det_o5 if params.order == 5 else kernels.bspline_spread_det_o4
        )
        wp.launch(
            det_spread_k,
            dim=kx * ky * kz,
            inputs=[
                buffers.det_vals,
                buffers.det_starts,
                buffers.det_ends,
                buffers.det_fracs,
                buffers.charges,
                buffers.q_grid,
                kx,
                ky,
                kz,
            ],
            device=dev,
        )
    else:
        buffers.q_grid.zero_()
        spread_k = (
            kernels.bspline_spread_atomic_o5
            if params.order == 5
            else kernels.bspline_spread_atomic_o4
        )
        wp.launch(
            spread_k,
            dim=n_atoms * params.order,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.q_grid,
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                kx,
                ky,
                kz,
                n_atoms,
            ],
            device=dev,
        )

    _exec_fft_r2c(buffers)

    wp.launch(
        kernels.recip_multiply,
        dim=n_half,
        inputs=[
            buffers.q_hat,
            buffers.influence,
            buffers.e_recip_grid,
            kz_half,
            1 if (kz % 2 == 0) else 0,
            kz // 2,
            compute_e_i,
            n_half,
        ],
        device=dev,
    )
    if compute_any_e:
        wp.launch(
            kernels.recip_energy_reduce_rows,
            dim=kx,
            inputs=[buffers.e_recip_grid, buffers.e_recip_rows, ky * kz_half, kx],
            device=dev,
        )

    _exec_fft_c2r(buffers)

    gather_k = kernels.bspline_gather_o5 if params.order == 5 else kernels.bspline_gather_o4
    wp.launch(
        gather_k,
        dim=n_atoms,
        inputs=[
            pos_wp,
            buffers.charges,
            buffers.phi_grid,
            f_wp,
            scalar_t(float(kx) / lx),
            scalar_t(float(ky) / ly),
            scalar_t(float(kz) / lz),
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            kx,
            ky,
            kz,
            n_atoms,
        ],
        device=dev,
    )

    # 3. Exclusions & 1-4 pairs
    if buffers.n_exceptions > 0:
        exc_pbc_i = 1 if params.exc_pbc else 0
        if buffers.deterministic:
            assert (
                buffers.exc_csr_starts is not None
                and buffers.exc_csr_ends is not None
                and buffers.exc_csr_slots is not None
                and buffers.exc_slot_forces is not None
            )
            wp.launch(
                kernels.exc_det,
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
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    exc_pbc_i,
                    compute_e_i,
                    buffers.n_exceptions,
                ],
                device=dev,
            )
            wp.launch(
                kernels.gather_exc_forces,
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
                kernels.exc_atomic,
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
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    exc_pbc_i,
                    compute_e_i,
                    buffers.n_exceptions,
                ],
                device=dev,
            )

    # 4. Surface dipole (non-tinfoil boundary)
    if params.include_dipole:
        wp.launch(
            kernels.dipole_sum,
            dim=1,
            inputs=[pos_wp, buffers.charges, buffers.dipole_buf, n_atoms],
            device=dev,
        )
        wp.launch(
            kernels.dipole_force,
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

    # 5. Deterministic energy summation
    if compute_any_e:
        wp.launch(
            kernels.sum_terms,
            dim=1,
            inputs=[
                buffers.e_real_buf,
                buffers.e_recip_rows,
                buffers.e_recip_scalar,
                buffers.e_exc_buf,
                buffers.dipole_buf,
                t_wp,
                e_wp,
                wp.float64(buffers.e_self),
                wp.float64(buffers.e_bg),
                wp.float64(buffers.dip_pref),
                1 if params.include_dipole else 0,
                0,
                n_atoms,
                kx,
                buffers.n_exceptions,
                1 if compute_terms else 0,
                1 if compute_energy else 0,
            ],
            device=dev,
        )

    return cell_list


def spme_energy_wp(
    pos_wp: wp.array,
    buffers: SPMEBuffers,
    *,
    tape: wp.Tape | None = None,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
    compute_terms: bool = False,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> None:
    """Evaluate SPME total energy on Warp arrays with native `wp.Tape` autodiff support."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = buffers.device if device is None else str(wp.get_device(device))
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t, expected_len=buffers.n_atoms)
    buffers.ensure_grad()

    e_wp = buffers.energy if energy_wp is None else energy_wp
    t_wp = buffers.term_energies if term_energies_wp is None else term_energies_wp
    n_atoms = buffers.n_atoms
    params = buffers.params
    if n_atoms == 0:
        e_wp.zero_()
        if compute_terms:
            t_wp.zero_()
        return

    lx, ly, lz = params.box
    inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
    rc2 = params.rc * params.rc
    kx, ky, kz = params.grid
    kz_half = kz // 2 + 1
    n_half = kx * ky * kz_half
    n_grid = kx * ky * kz
    kernels = get_spme_kernels(np_dtype)

    # 1. Real-space energy (recorded natively on wp.Tape)
    wp.launch(
        kernels.real_naive_energy,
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

    # 2. Reciprocal energy: B-spline spread (on tape) -> cuFFT R2C -> G*Q_hat -> cuFFT C2R -> Phi
    # Since U_recip = 0.5 <Q, A Q> with self-adjoint A = IDFT o G o DFT, dU_recip/dQ = A Q = Phi.
    buffers.q_grid.zero_()
    spread_ad_k = (
        kernels.bspline_spread_ad_o5 if params.order == 5 else kernels.bspline_spread_ad_o4
    )
    wp.launch(
        spread_ad_k,
        dim=n_atoms,
        inputs=[
            pos_wp,
            buffers.charges,
            buffers.q_grid,
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            kx,
            ky,
            kz,
            n_atoms,
        ],
        device=dev,
    )

    _exec_fft_r2c(buffers)
    wp.launch(
        kernels.recip_multiply,
        dim=n_half,
        inputs=[
            buffers.q_hat,
            buffers.influence,
            buffers.e_recip_grid,
            kz_half,
            1 if (kz % 2 == 0) else 0,
            kz // 2,
            1,
            n_half,
        ],
        device=dev,
        record_tape=False,
    )
    wp.launch(
        kernels.recip_energy_reduce_rows,
        dim=kx,
        inputs=[buffers.e_recip_grid, buffers.e_recip_rows, ky * kz_half, kx],
        device=dev,
        record_tape=False,
    )
    _exec_fft_c2r(buffers)

    # Copy reduced reciprocal energy into differentiable scalar buffer e_recip_scalar[0].
    e_recip_val = float(np.sum(buffers.e_recip_rows.numpy(), dtype=np.float64))
    wp.copy(
        buffers.e_recip_scalar,
        wp.array(np.array([e_recip_val], dtype=np_dtype), dtype=scalar_t, device=dev),
    )

    if tape is not None:

        def _recip_backward() -> None:
            if buffers.q_grid.grad is not None and buffers.e_recip_scalar.grad is not None:
                wp.launch(
                    kernels.add_scaled_grid_grad,
                    dim=n_grid,
                    inputs=[
                        buffers.q_grid.grad,
                        buffers.phi_grid,
                        buffers.e_recip_scalar.grad,
                        n_grid,
                    ],
                    device=dev,
                )

        tape.record_func(_recip_backward, arrays=[buffers.q_grid, buffers.e_recip_scalar])

    # 3. Exclusions energy (on tape)
    if buffers.n_exceptions > 0:
        wp.launch(
            kernels.exc_energy,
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
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                1 if params.exc_pbc else 0,
                buffers.n_exceptions,
            ],
            device=dev,
        )

    # 4. Dipole sum (on tape)
    if params.include_dipole:
        wp.launch(
            kernels.dipole_sum_ad,
            dim=1,
            inputs=[pos_wp, buffers.charges, buffers.dipole_buf, n_atoms],
            device=dev,
        )

    # 5. Sum terms into e_wp[0] (on tape, using differentiable e_recip_scalar[0])
    wp.launch(
        kernels.sum_terms,
        dim=1,
        inputs=[
            buffers.e_real_buf,
            buffers.e_recip_rows,
            buffers.e_recip_scalar,
            buffers.e_exc_buf,
            buffers.dipole_buf,
            t_wp,
            e_wp,
            wp.float64(buffers.e_self),
            wp.float64(buffers.e_bg),
            wp.float64(buffers.dip_pref),
            1 if params.include_dipole else 0,
            1,
            n_atoms,
            kx,
            buffers.n_exceptions,
            1 if compute_terms else 0,
            1,
        ],
        device=dev,
    )


def spme_energy_forces(
    positions: ArrayLike,
    charges: ArrayLike,
    box: BoxLike,
    alpha: float,
    rc: float,
    grid: Sequence[int],
    *,
    order: int = 5,
    exclusions: Sequence[Sequence[int]] | np.ndarray | None = (),
    pairs14: Sequence[Sequence[Any]] | np.ndarray | None = (),
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    coulomb_const: float = COULOMB_CONST,
    exc_pbc: bool = False,
    include_background: bool = True,
    include_dipole: bool = False,
    epsilon_surf: float = 1.0,
    method: str = "auto",
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
    deterministic: bool | None = None,
) -> SPMEResult:
    """Evaluate Smooth Particle Mesh Ewald energy, per-term breakdown, and forces."""
    wp.init()
    np_dtype, _, vec_t, _ = resolve_dtype(dtype)
    pos_np = _validate_positions(positions, np_dtype)
    bufs = SPMEBuffers.from_system(
        charges,
        box,
        alpha,
        rc,
        grid,
        order=order,
        exclusions=exclusions,
        pairs14=pairs14,
        coulomb14_scale=coulomb14_scale,
        coulomb_const=coulomb_const,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=epsilon_surf,
        dtype=np_dtype,
        device=device,
        deterministic=deterministic,
    )
    try:
        if pos_np.shape[0] != bufs.n_atoms:
            raise ValueError(
                f"positions length {pos_np.shape[0]} != charges length {bufs.n_atoms}."
            )
        pos_wp = wp.array(pos_np, dtype=vec_t, device=bufs.device)
        spme_energy_forces_wp(
            pos_wp,
            bufs,
            method=method,
            compute_energy=True,
            compute_terms=True,
            dtype=np_dtype,
            device=bufs.device,
        )
        energy = float(bufs.energy.numpy()[0])
        terms_arr = bufs.term_energies.numpy()
        terms = {name: float(terms_arr[idx]) for idx, name in enumerate(SPME_TERM_NAMES)}
        forces = bufs.forces.numpy().copy()
        return SPMEResult(energy=energy, terms=terms, forces=forces)
    finally:
        bufs.close()


def spme_forces_autodiff(
    positions: ArrayLike,
    charges: ArrayLike,
    box: BoxLike,
    alpha: float,
    rc: float,
    grid: Sequence[int],
    *,
    order: int = 5,
    exclusions: Sequence[Sequence[int]] | np.ndarray | None = (),
    pairs14: Sequence[Sequence[Any]] | np.ndarray | None = (),
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    coulomb_const: float = COULOMB_CONST,
    exc_pbc: bool = False,
    include_background: bool = True,
    include_dipole: bool = False,
    epsilon_surf: float = 1.0,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
) -> SPMEResult:
    """Compute SPME energy and forces via reverse-mode `wp.Tape` autodiff (`F = -dU/dr`)."""
    wp.init()
    np_dtype, _, vec_t, _ = resolve_dtype(dtype)
    pos_np = _validate_positions(positions, np_dtype)
    bufs = SPMEBuffers.from_system(
        charges,
        box,
        alpha,
        rc,
        grid,
        order=order,
        exclusions=exclusions,
        pairs14=pairs14,
        coulomb14_scale=coulomb14_scale,
        coulomb_const=coulomb_const,
        exc_pbc=exc_pbc,
        include_background=include_background,
        include_dipole=include_dipole,
        epsilon_surf=epsilon_surf,
        dtype=np_dtype,
        device=device,
        requires_grad=True,
        deterministic=False,
    )
    try:
        if pos_np.shape[0] != bufs.n_atoms:
            raise ValueError(
                f"positions length {pos_np.shape[0]} != charges length {bufs.n_atoms}."
            )
        pos_wp = wp.array(pos_np, dtype=vec_t, device=bufs.device, requires_grad=True)
        tape = wp.Tape()
        with tape:
            spme_energy_wp(
                pos_wp,
                bufs,
                tape=tape,
                compute_terms=True,
                dtype=np_dtype,
                device=bufs.device,
            )
        tape.backward(bufs.energy)
        energy = float(bufs.energy.numpy()[0])
        terms_arr = bufs.term_energies.numpy()
        terms = {name: float(terms_arr[idx]) for idx, name in enumerate(SPME_TERM_NAMES)}
        forces = (-pos_wp.grad.numpy()).copy()
        tape.zero()
        return SPMEResult(energy=energy, terms=terms, forces=forces)
    finally:
        bufs.close()


# Alias matching common naming in tests and callers.
spme_eval = spme_energy_forces


class SPMEWaterStepper:
    """High-throughput GPU MD stepper for flexible SPC/E water using SPME + fused Verlet NL.

    Combines:
    - Certified molecule-level Verlet neighbor list (`certified_delta_round`) on oxygen sites
    - Warp-reduced (`32` threads/mol, zero atomics) fused `O-O` LJ + 9-pair bit-indexed `H(r^2)` real-space kernel
    - Single-pass fused harmonic bond/angle + intramolecular Ewald exclusion kernel
    - Molecule-combined cardinal B-spline SPME + cuFFT `R2C`/`C2R` on a concurrent CUDA stream (`Real || Recip`)
    - Speculative multi-step Velocity-Verlet CUDA Graphs (`K = 16, 8, 4, 1`) with certified per-step
      displacement checking and exact GPU snapshot/rollback
    """

    def __init__(
        self,
        positions: ArrayLike,
        velocities: ArrayLike,
        box: BoxLike,
        *,
        rc: float = 0.9,
        tol: float = 5e-4,
        alpha: float | None = None,
        grid: Sequence[int] | None = None,
        order: int = 5,
        dt: float = 0.001,
        r_skin: float = 0.135,
        r_oh_pad: float = 0.120,
        max_neighbors: int = 384,
        dtype: DTypeLike = np.float32,
        device: str = "cuda:0",
        use_cuda_graph: bool = True,
        coulomb_const: float = COULOMB_CONST,
    ) -> None:
        wp.init()
        np_dtype, scalar_t, vec_t, suffix = resolve_dtype(dtype)
        dev_obj = wp.get_device(device)
        dev = str(dev_obj)
        self.is_cuda = bool(dev_obj.is_cuda)
        if use_cuda_graph and not self.is_cuda:
            raise ValueError("use_cuda_graph=True requires a CUDA device.")

        pos_np = _validate_positions(positions, np_dtype)
        vel_np = _validate_positions(velocities, np_dtype)
        n_atoms = int(pos_np.shape[0])
        if n_atoms == 0 or n_atoms % 3 != 0:
            raise ValueError(f"SPC/E water requires 3*M atoms (M >= 1), got {n_atoms}.")
        if vel_np.shape != pos_np.shape:
            raise ValueError(f"velocities shape {vel_np.shape} != positions shape {pos_np.shape}.")
        self.n_atoms = n_atoms
        self.n_mol = n_atoms // 3
        self.box = validate_box(box)
        self.rc = _validate_pos_scalar(rc, "rc")
        self.dt = _validate_pos_scalar(dt, "dt")
        self.r_skin = _validate_pos_scalar(r_skin, "r_skin")
        self.r_oh_pad = _validate_pos_scalar(r_oh_pad, "r_oh_pad")
        self.rc_mol = self.rc + 2.0 * self.r_oh_pad
        if self.rc_mol >= 0.5 * min(self.box):
            raise ValueError(
                f"Box too small for molecule-level cutoff: rc + 2*r_oh_pad ({self.rc_mol:.3f}) "
                f">= min(box)/2 ({0.5 * min(self.box):.3f})."
            )
        self.dtype = np_dtype
        self.scalar_t = scalar_t
        self.vec_t = vec_t
        self.suffix = suffix
        self.device = dev
        self.use_cuda_graph = bool(use_cuda_graph)
        self.coulomb_const = float(coulomb_const)
        self._fast_f32_cuda = bool(self.is_cuda and suffix == "f32")

        if alpha is None or grid is None:
            auto_alpha, auto_grid = spme_choose_parameters(self.box, self.rc, tol=tol, order=order)
            self.alpha = auto_alpha if alpha is None else float(alpha)
            self.grid = auto_grid if grid is None else (int(grid[0]), int(grid[1]), int(grid[2]))
        else:
            self.alpha = float(alpha)
            self.grid = (int(grid[0]), int(grid[1]), int(grid[2]))
        self.order = int(order)

        charges_np = np.tile(
            np.array([SPCE_Q_O, SPCE_Q_H, SPCE_Q_H], dtype=np_dtype), self.n_mol
        )
        masses_np = np.tile(
            np.array([SPCE_M_O, SPCE_M_H, SPCE_M_H], dtype=np_dtype), self.n_mol
        )
        self.pos_wp = wp.array(pos_np, dtype=vec_t, device=dev)
        self.vel_wp = wp.array(vel_np, dtype=vec_t, device=dev)
        self.forces_wp = wp.zeros(n_atoms, dtype=vec_t, device=dev)
        self.forces_recip_wp = wp.zeros(n_atoms, dtype=vec_t, device=dev)
        self.masses_wp = wp.array(masses_np, dtype=scalar_t, device=dev)
        self.charges_wp = wp.array(charges_np, dtype=scalar_t, device=dev)
        self.pos_o_wp = wp.empty(self.n_mol, dtype=vec_t, device=dev)
        self.pos_o4_wp = wp.empty(self.n_mol, dtype=wp.vec4f, device=dev)
        self.dh12_4_wp = wp.empty(2 * self.n_mol, dtype=wp.vec4f, device=dev)
        self.oh_overflow_wp = wp.zeros(1, dtype=wp.int32, device=dev)

        kx, ky, kz = self.grid
        kz_half = kz // 2 + 1
        self.n_grid = kx * ky * kz
        self.n_half = kx * ky * kz_half
        influence_f64 = _build_influence_grid(
            self.box, self.alpha, self.grid, self.order, self.coulomb_const
        )
        self.influence_wp = wp.array(
            influence_f64.astype(np_dtype, copy=False), dtype=scalar_t, device=dev
        )
        self.q_grid_wp = wp.zeros(self.n_grid, dtype=scalar_t, device=dev)
        self.q_hat_wp = wp.zeros(2 * self.n_half, dtype=scalar_t, device=dev)
        self.phi_grid_wp = wp.zeros(self.n_grid, dtype=scalar_t, device=dev)
        self.e_recip_dummy_wp = wp.zeros(1, dtype=scalar_t, device=dev)

        # Two dedicated non-default CUDA streams allow true Real || Reciprocal overlap inside graphs.
        self._real_stream = wp.Stream(dev) if self._fast_f32_cuda else None
        self._recip_stream = wp.Stream(dev) if self._fast_f32_cuda else None

        self.cufft: CuFFTPlan3D | None = None
        if self.is_cuda:
            self.cufft = CuFFTPlan3D(kx, ky, kz, np_dtype, dev)
            if self._recip_stream is not None:
                with wp.ScopedStream(self._recip_stream, sync_enter=False):
                    self.cufft.warmup(self.q_grid_wp, self.q_hat_wp, self.phi_grid_wp)
            else:
                self.cufft.warmup(self.q_grid_wp, self.q_hat_wp, self.phi_grid_wp)

        self.kernels = get_spme_kernels(np_dtype)
        self.bonded_kernel = _make_spce_bonded_excl_kernel(scalar_t, vec_t, suffix)

        # Bit-indexed H(r^2) table for fast f32 path; g(ar) dummy table kept for f64 signature.
        if suffix == "f32":
            h_tab_np, base_bits, s_min, n_bins = _build_h_r2_bit_table(self.alpha, self.rc)
            self.h_tab_wp = wp.array(h_tab_np, dtype=wp.vec4f, device=dev)
            self.h_base_bits = int(base_bits)
            self.h_s_min = float(s_min)
            self.h_max_bin = int(n_bins - 1)
            self.g_tab_wp = self.h_tab_wp
            self.g_inv_h = 1.0
        else:
            g_tab_np, g_h = _build_g_hermite_table(self.alpha * self.rc * 1.005, n_bins=128)
            self.g_tab_wp = wp.array(g_tab_np, dtype=wp.vec4f, device=dev)
            self.g_inv_h = 1.0 / g_h
            self.h_tab_wp = self.g_tab_wp
            self.h_base_bits = 0
            self.h_s_min = 0.0
            self.h_max_bin = 0

        self.delta_round = default_delta_round(np_dtype)
        self.rebuild_count = 0

        self._graph_step1: Any = None
        self._graph_force_step2: Any = None
        self._graph_rebuild_nl: Any = None
        self._batch_graphs: dict[int, Any] = {}
        self._batch_sizes: tuple[int, ...] = (20, 12, 6, 3)

        if self._fast_f32_cuda:
            self._init_fast_nl(max_neighbors)
            # GPU snapshot buffers for speculative multi-step batching with exact rollback.
            self._pos_snap = wp.empty(n_atoms, dtype=vec_t, device=dev)
            self._vel_snap = wp.empty(n_atoms, dtype=vec_t, device=dev)
            self._forces_snap = wp.empty(n_atoms, dtype=vec_t, device=dev)
            self._pos_o4_snap = wp.empty(self.n_mol, dtype=wp.vec4f, device=dev)
            self._dh12_4_snap = wp.empty(2 * self.n_mol, dtype=wp.vec4f, device=dev)
            self._steps_since_rb = 0
            self._last_max_disp = 0.0
            assert self._real_stream is not None
            with wp.ScopedStream(self._real_stream, sync_enter=False):
                self._extract_mol_geom()
                self._build_nl_fast()
            wp.get_stream(dev).wait_stream(self._real_stream)
        else:
            try:
                cgrid = compute_cell_grid(self.box, self.rc_mol + self.r_skin + self.delta_round)
                num_cells: int | None = cgrid.num_cells
            except ValueError:
                num_cells = None
            self.nl_buffers = VerletNeighborBuffers.allocate(
                self.n_mol,
                max_neighbors=max_neighbors,
                num_cells=num_cells,
                dtype=np_dtype,
                device=dev,
            )
            self._extract_o_positions()
            self.nl: VerletNeighborList = self._build_nl()

        # Evaluate initial forces so the stepper is immediately ready for Velocity-Verlet steps.
        self.eval_forces()
        if self.use_cuda_graph:
            self._capture_graphs()

    def _init_fast_nl(self, max_neighbors: int) -> None:
        """Allocate coalesced warp-NL buffers and compute Lean-certified displacement threshold."""
        lx, ly, lz = self.box
        x_budget = float(np.float32(max(lx, ly, lz)))
        r_list = self.rc_mol + self.r_skin
        # Fixed-point certification for delta_round (matches atoms.neighbor_list Policy-C).
        # Shared-memory tiled all-pairs warp builder is faster up to M=12,000; cell list scales O(M) beyond.
        eff_delta = self.delta_round
        for _ in range(8):
            r_grid = r_list + eff_delta
            if self.n_mol <= 12000:
                cell_dims: tuple[int, int, int] | None = None
                radius = 0
            else:
                nx1 = math.floor(lx / r_grid)
                ny1 = math.floor(ly / r_grid)
                nz1 = math.floor(lz / r_grid)
                if min(nx1, ny1, nz1) >= 3:
                    cell_dims = (nx1, ny1, nz1)
                    radius = 1
                else:
                    cell_dims = None
                    radius = 0
            req_delta = certified_delta_round(
                self.box, self.rc_mol, self.r_skin, x_budget, self.dtype, cell_counts=cell_dims
            )
            new_eff = max(self.delta_round, req_delta)
            if new_eff == eff_delta:
                break
            eff_delta = new_eff
        if eff_delta >= self.r_skin:
            raise ValueError(
                f"Certified rounding margin ({eff_delta:.3e}) >= r_skin ({self.r_skin:.3e})."
            )
        self._fast_eff_delta = eff_delta
        self._fast_x_budget = x_budget
        self._fast_half_thresh = 0.5 * (self.r_skin - eff_delta)
        self._fast_half_thresh2 = self._fast_half_thresh * self._fast_half_thresh
        self._fast_r_list = r_list
        self._fast_cell_dims = cell_dims
        self._fast_cell_radius = radius
        self._fast_max_nb = max(64, int(max_neighbors))
        self._fast_resize_count = 0

        dev = self.device
        self._nl_counts = wp.zeros(self.n_mol, dtype=wp.int32, device=dev)
        self._nl_neighbors = wp.empty(self.n_mol * self._fast_max_nb, dtype=wp.int32, device=dev)
        self._ref_pos_o4 = wp.empty(self.n_mol, dtype=wp.vec4f, device=dev)
        self._needs_rebuild_wp = wp.zeros(1, dtype=wp.int32, device=dev)
        self._needs_rebuild_host = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        self._max_disp2_wp = wp.zeros(1, dtype=self.scalar_t, device=dev)
        self._max_disp2_host = wp.zeros(1, dtype=self.scalar_t, device="cpu", pinned=True)
        self._overflow_wp = wp.zeros(1, dtype=wp.int32, device=dev)
        self._overflow_host = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=True)
        self._max_obs_wp = wp.zeros(1, dtype=wp.int32, device=dev)

        if cell_dims is not None:
            n_cells = cell_dims[0] * cell_dims[1] * cell_dims[2]
            self._mol_cells = wp.empty(self.n_mol, dtype=wp.int32, device=dev)
            self._sort_keys = wp.empty(2 * self.n_mol, dtype=wp.int32, device=dev)
            self._sort_vals = wp.empty(2 * self.n_mol, dtype=wp.int32, device=dev)
            self._sorted_pos_o4 = wp.empty(self.n_mol, dtype=wp.vec4f, device=dev)
            self._cell_starts = wp.zeros(n_cells, dtype=wp.int32, device=dev)
            self._cell_ends = wp.zeros(n_cells, dtype=wp.int32, device=dev)
        else:
            self._mol_cells = None

    def _extract_mol_geom(self) -> None:
        st = self.scalar_t
        lx, ly, lz = self.box
        wp.launch(
            self.kernels.spce_extract_mol_geom,
            dim=self.n_mol,
            inputs=[
                self.pos_wp,
                self.pos_o4_wp,
                self.dh12_4_wp,
                st(lx),
                st(ly),
                st(lz),
                self.n_mol,
            ],
            device=self.device,
        )

    def _launch_build_nl_once(self) -> None:
        st = self.scalar_t
        lx, ly, lz = self.box
        inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
        r_list2 = self._fast_r_list * self._fast_r_list
        dev = self.device

        self._overflow_wp.zero_()
        self._max_obs_wp.zero_()
        if self._fast_cell_dims is not None:
            nx, ny, nz = self._fast_cell_dims
            self._cell_starts.zero_()
            self._cell_ends.zero_()
            wp.launch(
                self.kernels.spce_compute_mol_cell_keys,
                dim=self.n_mol,
                inputs=[
                    self.pos_o4_wp,
                    self._mol_cells,
                    self._sort_keys,
                    self._sort_vals,
                    st(float(nx) / lx),
                    st(float(ny) / ly),
                    st(float(nz) / lz),
                    nx,
                    ny,
                    nz,
                    self.n_mol,
                ],
                device=dev,
            )
            wp.utils.radix_sort_pairs(self._sort_keys, self._sort_vals, self.n_mol)
            wp.launch(
                self.kernels.spce_find_cell_bounds_gather,
                dim=self.n_mol,
                inputs=[
                    self._sort_keys,
                    self._sort_vals,
                    self.pos_o4_wp,
                    self._sorted_pos_o4,
                    self._cell_starts,
                    self._cell_ends,
                    self.n_mol,
                ],
                device=dev,
            )
            wp.launch(
                self.kernels.spce_build_nl_cell_warp,
                dim=self.n_mol * 32,
                inputs=[
                    self.pos_o4_wp,
                    self._mol_cells,
                    self._sorted_pos_o4,
                    self._sort_vals,
                    self._cell_starts,
                    self._cell_ends,
                    self._nl_counts,
                    self._nl_neighbors,
                    self._overflow_wp,
                    self._max_obs_wp,
                    st(r_list2),
                    st(lx),
                    st(ly),
                    st(lz),
                    st(inv_lx),
                    st(inv_ly),
                    st(inv_lz),
                    nx,
                    ny,
                    nz,
                    self._fast_cell_radius,
                    self._fast_max_nb,
                    self.n_mol,
                ],
                device=dev,
            )
        else:
            # Pad launch to full 256-thread blocks so __syncthreads() in shared-memory tiling is uniform.
            dim_padded = ((self.n_mol * 32 + 255) // 256) * 256
            wp.launch(
                self.kernels.spce_build_nl_naive_warp,
                dim=dim_padded,
                block_dim=256,
                inputs=[
                    self.pos_o4_wp,
                    self._nl_counts,
                    self._nl_neighbors,
                    self._overflow_wp,
                    self._max_obs_wp,
                    st(r_list2),
                    st(lx),
                    st(ly),
                    st(lz),
                    st(inv_lx),
                    st(inv_ly),
                    st(inv_lz),
                    self._fast_max_nb,
                    self.n_mol,
                ],
                device=dev,
            )
        wp.copy(self._ref_pos_o4, self.pos_o4_wp)
        self._needs_rebuild_wp.zero_()
        self._max_disp2_wp.zero_()
        wp.copy(self._overflow_host, self._overflow_wp, count=1)

    def _build_nl_fast(self) -> None:
        assert self._real_stream is not None
        dev = self.device

        if self._graph_rebuild_nl is not None:
            wp.capture_launch(self._graph_rebuild_nl, stream=self._real_stream)
            wp.synchronize_stream(self._real_stream)
            if int(self._overflow_host.numpy()[0]) == 0:
                self._steps_since_rb = 0
                self._last_max_disp = 0.0
                return
            max_obs = int(self._max_obs_wp.numpy()[0])
            new_cap = max(max_obs + 32, int(self._fast_max_nb * 1.5))
            self._fast_max_nb = new_cap
            self._nl_neighbors = wp.empty(self.n_mol * new_cap, dtype=wp.int32, device=dev)
            self._fast_resize_count += 1

        with wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False):
            while True:
                self._launch_build_nl_once()
                wp.synchronize_stream(self._real_stream)
                if int(self._overflow_host.numpy()[0]) == 0:
                    break
                max_obs = int(self._max_obs_wp.numpy()[0])
                new_cap = max(max_obs + 32, int(self._fast_max_nb * 1.5))
                self._fast_max_nb = new_cap
                self._nl_neighbors = wp.empty(self.n_mol * new_cap, dtype=wp.int32, device=dev)
                self._fast_resize_count += 1

            self._steps_since_rb = 0
            self._last_max_disp = 0.0

    def _extract_o_positions(self) -> None:
        wp.launch(
            self.kernels.extract_o_pos,
            dim=self.n_mol,
            inputs=[self.pos_wp, self.pos_o_wp, self.n_mol],
            device=self.device,
        )

    def _build_nl(self) -> VerletNeighborList:
        return build_verlet_neighbor_list_wp(
            self.pos_o_wp,
            self.box,
            self.rc_mol,
            self.r_skin,
            delta_round=self.delta_round,
            buffers=self.nl_buffers,
            dtype=self.dtype,
            device=self.device,
        )

    def _launch_forces_fast_dual(self, *, combine_into_forces: bool = False) -> None:
        """Launch Real+Bonded on `_real_stream` concurrently with SPME Reciprocal on `_recip_stream`."""
        assert self._real_stream is not None and self._recip_stream is not None
        assert self.cufft is not None
        st = self.scalar_t
        lx, ly, lz = self.box
        inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
        kx, ky, kz = self.grid
        kz_half = kz // 2 + 1
        ke = self.coulomb_const
        kq_oo = ke * SPCE_Q_O * SPCE_Q_O
        kq_oh = ke * SPCE_Q_O * SPCE_Q_H
        kq_hh = ke * SPCE_Q_H * SPCE_Q_H
        sig2_o = SPCE_SIGMA_O_NM * SPCE_SIGMA_O_NM
        c_lj_sig2 = (24.0 * SPCE_EPS_O_KJ_MOL) / sig2_o

        ev_pos_ready = self._real_stream.record_event()
        self._recip_stream.wait_event(ev_pos_ready)

        # Branch A (_real_stream): warp-reduced float4 Real-space (0 atomics) + Bonded -> forces_wp
        wp.launch(
            self.kernels.spce_mol_verlet_real_lj,
            dim=self.n_mol * 32,
            inputs=[
                self.pos_o4_wp,
                self.dh12_4_wp,
                self._nl_counts,
                self._nl_neighbors,
                self.h_tab_wp,
                self.forces_wp,
                st(kq_oo),
                st(kq_oh),
                st(kq_hh),
                st(c_lj_sig2),
                st(sig2_o),
                st(self.rc * self.rc),
                st(self.rc_mol * self.rc_mol),
                st(lx),
                st(ly),
                st(lz),
                st(inv_lx),
                st(inv_ly),
                st(inv_lz),
                self.h_base_bits,
                wp.float32(self.h_s_min),
                self.h_max_bin,
                self._fast_max_nb,
                self.n_mol,
            ],
            device=self.device,
        )
        wp.launch(
            self.bonded_kernel,
            dim=self.n_mol,
            inputs=[
                self.pos_wp,
                self.forces_wp,
                self.oh_overflow_wp,
                st(SPCE_R0_NM),
                st(SPCE_K_BOND),
                st(SPCE_THETA0_RAD),
                st(SPCE_K_ANGLE),
                st(kq_oh),
                st(kq_hh),
                st(self.alpha),
                st(self.r_oh_pad),
                self.n_mol,
            ],
            device=self.device,
        )

        # Branch B (_recip_stream, sync_enter=False avoids serializing against Branch A!)
        with wp.ScopedStream(self._recip_stream, sync_enter=False, sync_exit=False):
            self.q_grid_wp.zero_()
            if self.order == 5:
                wp.launch(
                    self.kernels.spce_spread_mol_o5,
                    dim=self.n_mol * 7,
                    inputs=[
                        self.pos_wp,
                        self.q_grid_wp,
                        st(SPCE_Q_O),
                        st(SPCE_Q_H),
                        st(float(kx) / lx),
                        st(float(ky) / ly),
                        st(float(kz) / lz),
                        kx,
                        ky,
                        kz,
                        self.n_mol,
                    ],
                    device=self.device,
                )
            else:
                wp.launch(
                    self.kernels.bspline_spread_atomic_o4,
                    dim=self.n_atoms * 4,
                    inputs=[
                        self.pos_wp,
                        self.charges_wp,
                        self.q_grid_wp,
                        st(lx),
                        st(ly),
                        st(lz),
                        kx,
                        ky,
                        kz,
                        self.n_atoms,
                    ],
                    device=self.device,
                )
            self.cufft.exec_r2c(self.q_grid_wp, self.q_hat_wp)
            wp.launch(
                self.kernels.recip_multiply,
                dim=self.n_half,
                inputs=[
                    self.q_hat_wp,
                    self.influence_wp,
                    self.e_recip_dummy_wp,
                    kz_half,
                    1 if (kz % 2 == 0) else 0,
                    kz // 2,
                    0,
                    self.n_half,
                ],
                device=self.device,
            )
            self.cufft.exec_c2r(self.q_hat_wp, self.phi_grid_wp)
            if self.order == 5:
                wp.launch(
                    self.kernels.spce_gather_fast_o5,
                    dim=self.n_atoms,
                    inputs=[
                        self.pos_wp,
                        self.charges_wp,
                        self.phi_grid_wp,
                        self.forces_recip_wp,
                        st(float(kx) / lx),
                        st(float(ky) / ly),
                        st(float(kz) / lz),
                        kx,
                        ky,
                        kz,
                        self.n_atoms,
                    ],
                    device=self.device,
                )
            else:
                self.forces_recip_wp.zero_()
                wp.launch(
                    self.kernels.bspline_gather_o4,
                    dim=self.n_atoms,
                    inputs=[
                        self.pos_wp,
                        self.charges_wp,
                        self.phi_grid_wp,
                        self.forces_recip_wp,
                        st(float(kx) / lx),
                        st(float(ky) / ly),
                        st(float(kz) / lz),
                        st(lx),
                        st(ly),
                        st(lz),
                        kx,
                        ky,
                        kz,
                        self.n_atoms,
                    ],
                    device=self.device,
                )

        ev_recip_done = self._recip_stream.record_event()
        self._real_stream.wait_event(ev_recip_done)

        if combine_into_forces:
            wp.launch(
                self.kernels.spce_verlet_step2_combine,
                dim=self.n_mol,
                inputs=[
                    self.vel_wp,
                    self.forces_wp,
                    self.forces_recip_wp,
                    st(0.0),
                    st(0.0),
                    self.n_mol,
                ],
                device=self.device,
            )

    def _launch_forces(self) -> None:
        if self._fast_f32_cuda:
            assert self._real_stream is not None
            self._real_stream.wait_stream(wp.get_stream(self.device))
            with wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False):
                self._launch_forces_fast_dual(combine_into_forces=True)
            wp.get_stream(self.device).wait_stream(self._real_stream)
            return

        st = self.scalar_t
        lx, ly, lz = self.box
        inv_lx, inv_ly, inv_lz = 1.0 / lx, 1.0 / ly, 1.0 / lz
        kx, ky, kz = self.grid
        kz_half = kz // 2 + 1
        ke = self.coulomb_const
        kq_oo = ke * SPCE_Q_O * SPCE_Q_O
        kq_oh = ke * SPCE_Q_O * SPCE_Q_H
        kq_hh = ke * SPCE_Q_H * SPCE_Q_H

        # 1. Fused O-O LJ + 9-pair real-space erfc Coulomb
        if self.suffix == "f32":
            raise RuntimeError("CPU f32 SPMEWaterStepper requires CUDA; use dtype=np.float64 on CPU.")
        wp.launch(
            self.kernels.spce_mol_verlet_real_lj,
            dim=self.n_mol,
            inputs=[
                self.pos_wp,
                self.nl.counts,
                self.nl.neighbors,
                self.g_tab_wp,
                self.forces_wp,
                st(kq_oo),
                st(kq_oh),
                st(kq_hh),
                st(SPCE_EPS_O_KJ_MOL),
                st(SPCE_SIGMA_O_NM * SPCE_SIGMA_O_NM),
                st(self.alpha),
                st(self.rc * self.rc),
                st(self.rc_mol * self.rc_mol),
                st(self.g_inv_h),
                st(lx),
                st(ly),
                st(lz),
                st(inv_lx),
                st(inv_ly),
                st(inv_lz),
                self.n_mol,
            ],
            device=self.device,
        )

        # 2. Fused SPC/E bonded + intramolecular Ewald exclusions
        wp.launch(
            self.bonded_kernel,
            dim=self.n_mol,
            inputs=[
                self.pos_wp,
                self.forces_wp,
                self.oh_overflow_wp,
                st(SPCE_R0_NM),
                st(SPCE_K_BOND),
                st(SPCE_THETA0_RAD),
                st(SPCE_K_ANGLE),
                st(kq_oh),
                st(kq_hh),
                st(self.alpha),
                st(self.r_oh_pad),
                self.n_mol,
            ],
            device=self.device,
        )

        # 3. SPME reciprocal: spread -> cuFFT R2C -> G*Q_hat -> cuFFT C2R -> gather
        self.q_grid_wp.zero_()
        spread_k = (
            self.kernels.bspline_spread_atomic_o5
            if self.order == 5
            else self.kernels.bspline_spread_atomic_o4
        )
        wp.launch(
            spread_k,
            dim=self.n_atoms * self.order,
            inputs=[
                self.pos_wp,
                self.charges_wp,
                self.q_grid_wp,
                st(lx),
                st(ly),
                st(lz),
                kx,
                ky,
                kz,
                self.n_atoms,
            ],
            device=self.device,
        )
        if self.is_cuda:
            assert self.cufft is not None
            self.cufft.exec_r2c(self.q_grid_wp, self.q_hat_wp)
        else:
            q_np = self.q_grid_wp.numpy().reshape((kx, ky, kz))
            cplx_dt = np.complex128 if self.dtype == np.dtype(np.float64) else np.complex64
            hat = np.ascontiguousarray(np.fft.rfftn(q_np).astype(cplx_dt, copy=False))
            self.q_hat_wp.numpy()[:] = hat.view(self.dtype).ravel()

        wp.launch(
            self.kernels.recip_multiply,
            dim=self.n_half,
            inputs=[
                self.q_hat_wp,
                self.influence_wp,
                self.e_recip_dummy_wp,
                kz_half,
                1 if (kz % 2 == 0) else 0,
                kz // 2,
                0,
                self.n_half,
            ],
            device=self.device,
        )

        if self.is_cuda:
            assert self.cufft is not None
            self.cufft.exec_c2r(self.q_hat_wp, self.phi_grid_wp)
        else:
            cplx_dt = np.complex128 if self.dtype == np.dtype(np.float64) else np.complex64
            hat = self.q_hat_wp.numpy().view(cplx_dt).reshape((kx, ky, kz_half))
            phi = np.fft.irfftn(hat, s=(kx, ky, kz), axes=(0, 1, 2)) * float(self.n_grid)
            self.phi_grid_wp.numpy()[:] = np.ascontiguousarray(
                phi.astype(self.dtype, copy=False)
            ).ravel()

        gather_k = (
            self.kernels.bspline_gather_o5
            if self.order == 5
            else self.kernels.bspline_gather_o4
        )
        wp.launch(
            gather_k,
            dim=self.n_atoms,
            inputs=[
                self.pos_wp,
                self.charges_wp,
                self.phi_grid_wp,
                self.forces_wp,
                st(float(kx) / lx),
                st(float(ky) / ly),
                st(float(kz) / lz),
                st(lx),
                st(ly),
                st(lz),
                kx,
                ky,
                kz,
                self.n_atoms,
            ],
            device=self.device,
        )

    def eval_forces(self) -> None:
        self._launch_forces()

    def _launch_step1_fast(self, *, clear_flag: bool, track_max_disp: bool, copy_to_host: bool) -> None:
        st = self.scalar_t
        lx, ly, lz = self.box
        if clear_flag:
            self._needs_rebuild_wp.zero_()
        if track_max_disp:
            self._max_disp2_wp.zero_()
        wp.launch(
            self.kernels.spce_verlet_step1_fused,
            dim=self.n_mol,
            inputs=[
                self.pos_wp,
                self.vel_wp,
                self.forces_wp,
                self.pos_o4_wp,
                self.dh12_4_wp,
                self._ref_pos_o4,
                self._needs_rebuild_wp,
                self._max_disp2_wp,
                st(self.dt / (2.0 * SPCE_M_O)),
                st(self.dt / (2.0 * SPCE_M_H)),
                st(self.dt),
                st(lx),
                st(ly),
                st(lz),
                st(1.0 / lx),
                st(1.0 / ly),
                st(1.0 / lz),
                st(self._fast_half_thresh2),
                st(self._fast_x_budget),
                1 if track_max_disp else 0,
                self.n_mol,
            ],
            device=self.device,
        )
        if copy_to_host:
            wp.copy(self._needs_rebuild_host, self._needs_rebuild_wp, count=1)
            if track_max_disp:
                wp.copy(self._max_disp2_host, self._max_disp2_wp, count=1)

    def _launch_step2_fast(self) -> None:
        st = self.scalar_t
        wp.launch(
            self.kernels.spce_verlet_step2_combine,
            dim=self.n_mol,
            inputs=[
                self.vel_wp,
                self.forces_wp,
                self.forces_recip_wp,
                st(self.dt / (2.0 * SPCE_M_O)),
                st(self.dt / (2.0 * SPCE_M_H)),
                self.n_mol,
            ],
            device=self.device,
        )

    def _launch_step1_and_check(self) -> None:
        if self._fast_f32_cuda:
            self._launch_step1_fast(clear_flag=True, track_max_disp=False, copy_to_host=True)
            return
        st = self.scalar_t
        lx, ly, lz = self.box
        wp.launch(
            self.kernels.spce_verlet_step1_wrap_o,
            dim=self.n_mol,
            inputs=[
                self.pos_wp,
                self.vel_wp,
                self.forces_wp,
                self.pos_o_wp,
                st(self.dt / (2.0 * SPCE_M_O)),
                st(self.dt / (2.0 * SPCE_M_H)),
                st(self.dt),
                st(lx),
                st(ly),
                st(lz),
                self.n_mol,
            ],
            device=self.device,
        )
        launch_displacement_check_wp(self.pos_o_wp, self.nl)
        if self.nl.buffers.needs_rebuild_host is not None:
            wp.copy(self.nl.buffers.needs_rebuild_host, self.nl.needs_rebuild, count=1)

    def _launch_step2(self) -> None:
        if self._fast_f32_cuda:
            self._launch_step2_fast()
            return
        st = self.scalar_t
        wp.launch(
            self.kernels.spce_verlet_step2,
            dim=self.n_mol,
            inputs=[
                self.vel_wp,
                self.forces_wp,
                st(self.dt / (2.0 * SPCE_M_O)),
                st(self.dt / (2.0 * SPCE_M_H)),
                self.n_mol,
            ],
            device=self.device,
        )

    def _capture_step1_graph(self) -> Any:
        if self._fast_f32_cuda:
            assert self._real_stream is not None
            with (
                wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False),
                wp.ScopedCapture(stream=self._real_stream) as cap,
            ):
                self._launch_step1_and_check()
            return cap.graph
        with wp.ScopedCapture(device=self.device) as cap:
            self._launch_step1_and_check()
        return cap.graph

    def _capture_force_step2_graph(self) -> Any:
        if self._fast_f32_cuda:
            assert self._real_stream is not None
            with (
                wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False),
                wp.ScopedCapture(stream=self._real_stream) as cap,
            ):
                self._launch_forces_fast_dual(combine_into_forces=False)
                self._launch_step2_fast()
            return cap.graph
        with wp.ScopedCapture(device=self.device) as cap:
            self._launch_forces()
            self._launch_step2()
        return cap.graph

    def _launch_step2_step1_fast(self, *, track_max_disp: bool) -> None:
        st = self.scalar_t
        lx, ly, lz = self.box
        if track_max_disp:
            self._max_disp2_wp.zero_()
        wp.launch(
            self.kernels.spce_verlet_step2_step1_fused,
            dim=self.n_mol,
            inputs=[
                self.pos_wp,
                self.vel_wp,
                self.forces_wp,
                self.forces_recip_wp,
                self.pos_o4_wp,
                self.dh12_4_wp,
                self._ref_pos_o4,
                self._needs_rebuild_wp,
                self._max_disp2_wp,
                st(self.dt / (2.0 * SPCE_M_O)),
                st(self.dt / (2.0 * SPCE_M_H)),
                st(self.dt),
                st(lx),
                st(ly),
                st(lz),
                st(1.0 / lx),
                st(1.0 / ly),
                st(1.0 / lz),
                st(self._fast_half_thresh2),
                st(self._fast_x_budget),
                1 if track_max_disp else 0,
                self.n_mol,
            ],
            device=self.device,
        )

    def _capture_rebuild_nl_graph(self) -> Any:
        assert self._real_stream is not None
        with (
            wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False),
            wp.ScopedCapture(stream=self._real_stream) as cap,
        ):
            self._launch_build_nl_once()
        return cap.graph

    def _capture_batch_graph(self, k_steps: int) -> Any:
        assert self._real_stream is not None
        with (
            wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False),
            wp.ScopedCapture(stream=self._real_stream) as cap,
        ):
            # Snapshot state before speculative K-step batch for exact rollback if rebuild triggers.
            wp.copy(self._pos_snap, self.pos_wp)
            wp.copy(self._vel_snap, self.vel_wp)
            wp.copy(self._forces_snap, self.forces_wp)
            wp.copy(self._pos_o4_snap, self.pos_o4_wp)
            wp.copy(self._dh12_4_snap, self.dh12_4_wp)
            self._needs_rebuild_wp.zero_()
            # Step 0 starts from total forces_wp; interior steps fuse step2(s-1)+step1(s) into one kernel.
            self._launch_step1_fast(
                clear_flag=False,
                track_max_disp=(k_steps == 1),
                copy_to_host=False,
            )
            self._launch_forces_fast_dual(combine_into_forces=False)
            for s in range(1, k_steps):
                self._launch_step2_step1_fast(track_max_disp=(s == k_steps - 1))
                self._launch_forces_fast_dual(combine_into_forces=False)
            self._launch_step2_fast()
            wp.copy(self._needs_rebuild_host, self._needs_rebuild_wp, count=1)
            wp.copy(self._max_disp2_host, self._max_disp2_wp, count=1)
        return cap.graph

    def _capture_graphs(self) -> None:
        wp.synchronize_device(self.device)
        self._graph_step1 = self._capture_step1_graph()
        self._graph_force_step2 = self._capture_force_step2_graph()
        if self._fast_f32_cuda:
            self._graph_rebuild_nl = self._capture_rebuild_nl_graph()
            self._batch_graphs = {k: self._capture_batch_graph(k) for k in self._batch_sizes}

    def _restore_snapshot(self) -> None:
        assert self._real_stream is not None
        with wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False):
            wp.copy(self.pos_wp, self._pos_snap)
            wp.copy(self.vel_wp, self._vel_snap)
            wp.copy(self.forces_wp, self._forces_snap)
            wp.copy(self.pos_o4_wp, self._pos_o4_snap)
            wp.copy(self.dh12_4_wp, self._dh12_4_snap)

    def _needs_rebuild(self) -> bool:
        if self._fast_f32_cuda:
            assert self._real_stream is not None
            wp.synchronize_stream(self._real_stream)
            return int(self._needs_rebuild_host.numpy()[0]) != 0
        if self.nl.buffers.needs_rebuild_host is not None:
            wp.synchronize_stream(wp.get_stream(self.device))
            return int(self.nl.buffers.needs_rebuild_host.numpy()[0]) != 0
        return int(self.nl.needs_rebuild.numpy()[0]) != 0

    def _step_one_fast(self) -> None:
        assert self._real_stream is not None
        if self._graph_step1 is not None and self._graph_force_step2 is not None:
            wp.capture_launch(self._graph_step1, stream=self._real_stream)
            if self._needs_rebuild():
                prev_resize = self._fast_resize_count
                self._build_nl_fast()
                self.rebuild_count += 1
                if self._fast_resize_count != prev_resize:
                    self._capture_graphs()
            else:
                self._steps_since_rb += 1
            wp.capture_launch(self._graph_force_step2, stream=self._real_stream)
        else:
            with wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False):
                self._launch_step1_fast(clear_flag=True, track_max_disp=False, copy_to_host=True)
            if self._needs_rebuild():
                self._build_nl_fast()
                self.rebuild_count += 1
            else:
                self._steps_since_rb += 1
            with wp.ScopedStream(self._real_stream, sync_enter=False, sync_exit=False):
                self._launch_forces_fast_dual(combine_into_forces=False)
                self._launch_step2_fast()

    def step(self, n_steps: int = 1) -> None:
        """Advance `n_steps` Velocity-Verlet steps with certified Verlet neighbor rebuilds."""
        steps_left = int(n_steps)
        if steps_left <= 0:
            return

        if self._fast_f32_cuda:
            assert self._real_stream is not None
            default_stream = wp.get_stream(self.device)
            # Ensure any external writes on the default stream (e.g. velocity rescaling) finish first.
            self._real_stream.wait_stream(default_stream)
            if self._batch_graphs:
                half_thresh = self._fast_half_thresh
                while steps_left > 0:
                    rem_margin = max(0.0, half_thresh - self._last_max_disp)
                    if self._steps_since_rb > 0 and self._last_max_disp > 0.0:
                        v_est = max(self._last_max_disp / float(self._steps_since_rb), 0.0022)
                    else:
                        v_est = 0.0032
                    safe_steps = int(0.85 * rem_margin / v_est)

                    chosen_k = 0
                    for k in self._batch_sizes:
                        if k <= steps_left and k <= safe_steps:
                            chosen_k = k
                            break

                    if chosen_k > 0:
                        wp.capture_launch(self._batch_graphs[chosen_k], stream=self._real_stream)
                        wp.synchronize_stream(self._real_stream)
                        flag = int(self._needs_rebuild_host.numpy()[0])
                        if flag == 0:
                            disp2 = float(self._max_disp2_host.numpy()[0])
                            self._last_max_disp = math.sqrt(max(0.0, disp2))
                            self._steps_since_rb += chosen_k
                            steps_left -= chosen_k
                            continue
                        # Displacement or budget crossed during batch: exact rollback and replay 1-by-1.
                        self._restore_snapshot()
                        self._last_max_disp = half_thresh
                    self._step_one_fast()
                    steps_left -= 1
            else:
                for _ in range(steps_left):
                    self._step_one_fast()
            # Join back to the default stream via GPU event so subsequent reads see updated state.
            default_stream.wait_stream(self._real_stream)
            return

        for _ in range(steps_left):
            if self._graph_step1 is not None and self._graph_force_step2 is not None:
                wp.capture_launch(self._graph_step1)
                if self._needs_rebuild():
                    prev_resize = self.nl.resize_count
                    self.nl = self._build_nl()
                    self.rebuild_count += 1
                    if self.nl.resize_count != prev_resize:
                        self._graph_force_step2 = self._capture_force_step2_graph()
                wp.capture_launch(self._graph_force_step2)
            else:
                self._launch_step1_and_check()
                if self._needs_rebuild():
                    self.nl = self._build_nl()
                    self.rebuild_count += 1
                self._launch_forces()
                self._launch_step2()

    def close(self) -> None:
        if self.cufft is not None:
            self.cufft.close()


# Convenient context alias.
SPMEContext = SPMEBuffers
