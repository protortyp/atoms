"""Certified bounds and formal verification inspection layer for the `atoms` SDK."""

from __future__ import annotations

import math
import operator
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from atoms.ewald import choose_ewald_params as choose_ewald_params_warp
from atoms.neighbor_list import certified_delta_round
from atoms.oracle import choose_ewald_params as choose_ewald_params_oracle
from atoms.oracle import lj_fp_bound
from atoms.pbc import BoxLike, DTypeLike, resolve_dtype, validate_box

__all__ = [
    "DEFAULT_TCB_BOUNDARY",
    "EWALD_THEOREM",
    "LJ_FORCE_THEOREM",
    "NEIGHBOR_LIST_THEOREM_F32",
    "NEIGHBOR_LIST_THEOREM_F64",
    "SPME_THEOREM",
    "CertificateReport",
    "EwaldCertificate",
    "LJForceErrorCertificate",
    "NeighborListCertificate",
    "certify_ewald",
    "certify_lj_force",
    "certify_neighbor_list",
]

NEIGHBOR_LIST_THEOREM_F32 = "AtomsLean.NeighborList.verletBuildFP_complete_binary32"
NEIGHBOR_LIST_THEOREM_F64 = "AtomsLean.NeighborList.verletBuildFP_complete_binary64"
EWALD_THEOREM = "AtomsLean.CertifiedBounds.chooseEwaldParamsCert_ewald_error_le"
LJ_FORCE_THEOREM = "AtomsLean.CertifiedBounds.ljTotalForceAccum_error_cert"
SPME_THEOREM = "AtomsLean.ForceField.SPME.spmeEnergy_total_eq_neg_grad"

DEFAULT_TCB_BOUNDARY = (
    "Verified in Lean 4 (Mathlib + FloatLib, zero sorry, standard axioms "
    "propext/Classical.choice/Quot.sound): exact-R force-field identities, "
    "IEEE-754 StandardModel LJ force error bounds, certified rational/interval "
    "bound evaluators, analytic Ewald truncation bounds, and buffered Verlet "
    "neighbor-list completeness under certifiedDeltaRound <= deltaRound. "
    "Unverified execution TCB (validated empirically, never claimed formally "
    "verified): NVIDIA Warp AST lowering, cuFFT, CUB radix sort, NVRTC, ptxas "
    "PTX-to-SASS lowering, CUDA drivers, GPU hardware, and long-term chaotic "
    "MD trajectories or ensemble observables."
)

_CONCISE_UNVERIFIED_TCB = (
    "Warp AST lowering, cuFFT, CUB, NVRTC, ptxas, CUDA drivers, GPU hardware, long-term chaotic MD"
)


def _normalize_box(box: BoxLike | float) -> tuple[float, float, float]:
    if isinstance(box, (bool, np.bool_)):
        raise TypeError("box must be a positive real scalar or length-3 sequence, not bool.")
    if isinstance(box, (int, float, np.integer, np.floating)):
        length = float(box)
        return validate_box((length, length, length))
    return validate_box(box)


def _resolve_precision(dtype: DTypeLike) -> tuple[np.dtype[Any], str, str]:
    """Return `(np_dtype, dtype_name, ieee_fmt)` for binary32 or binary64 specifiers."""
    normalized: DTypeLike = dtype
    if isinstance(dtype, str):
        if dtype == "binary32":
            normalized = "float32"
        elif dtype == "binary64":
            normalized = "float64"
    np_dtype, *_ = resolve_dtype(normalized)
    if np_dtype == np.dtype(np.float32):
        return np_dtype, "float32", "binary32"
    return np_dtype, "float64", "binary64"


def _validate_nonneg_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool.")
    out = int(operator.index(val))
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}.")
    return out


def _validate_pos_int(val: Any, name: str) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, not bool.")
    out = int(operator.index(val))
    if out < 1:
        raise ValueError(f"{name} must be >= 1, got {out}.")
    return out


def _validate_pos_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {val!r}.")
    return f


def _validate_nonneg_float(val: Any, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return f


def _validate_cell_counts(cell_counts: Sequence[int] | int) -> tuple[int, int, int]:
    if isinstance(cell_counts, (bool, np.bool_)):
        raise TypeError("cell_counts must be an int or 3-tuple of ints, not bool.")
    if isinstance(cell_counts, (int, np.integer)):
        m = int(cell_counts)
        counts = (m, m, m)
    else:
        if isinstance(cell_counts, (str, bytes, bytearray, memoryview)):
            raise TypeError(f"cell_counts must be a 3-tuple of ints, not {type(cell_counts).__name__}.")
        seq = tuple(cell_counts)
        if len(seq) != 3:
            raise ValueError(f"cell_counts must have length 3, got {len(seq)}.")
        parsed: list[int] = []
        for idx, item in enumerate(seq):
            if isinstance(item, (bool, np.bool_)):
                raise TypeError(f"cell_counts[{idx}] must be an int, not bool.")
            parsed.append(int(operator.index(item)))
        counts = (parsed[0], parsed[1], parsed[2])
    for axis, m in enumerate(counts):
        if m < 3:
            raise ValueError(f"cell_counts[{axis}] must be >= 3, got {m}.")
    return counts


def _to_json_native(value: Any) -> Any:
    """Convert NumPy scalars/arrays recursively into strict native Python JSON types."""
    # Check NumPy scalar types before Python builtins because np.float64 subclasses float.
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return [_to_json_native(v) for v in value.tolist()]
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_json_native(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(_to_json_native(v) for v in value)
    if isinstance(value, list):
        return [_to_json_native(v) for v in value]
    return value


def _format_box(box: tuple[float, float, float]) -> str:
    return f"({box[0]:.3f}, {box[1]:.3f}, {box[2]:.3f}) nm"


def _format_caveats(caveats: tuple[str, ...]) -> list[str]:
    if not caveats:
        return []
    return ["  caveats:", *(f"    - {item}" for item in caveats)]


def _format_spme_info_brief(info: dict[str, Any]) -> str:
    parts: list[str] = []
    if "alpha" in info:
        parts.append(f"alpha={float(info['alpha']):.6g}")
    if "grid" in info:
        parts.append(f"grid={tuple(info['grid'])}")
    if "order" in info:
        parts.append(f"order={int(info['order'])}")
    if "rc" in info:
        parts.append(f"rc={float(info['rc']):g}")
    if "lean_theorem" in info:
        parts.append(f"theorem={info['lean_theorem']}")
    detail = ", ".join(parts)
    if detail:
        return f"  SPMEInfo [EXACT-R / EMPIRICAL MESH]: {detail}"
    return "  SPMEInfo [EXACT-R / EMPIRICAL MESH]"


def _format_spme_info(info: dict[str, Any]) -> str:
    lines = ["SPMEInfo [EXACT-R IDENTITY / EMPIRICAL MESH]"]
    param_parts: list[str] = []
    if "alpha" in info:
        param_parts.append(f"alpha={float(info['alpha']):.8g}")
    if "grid" in info:
        param_parts.append(f"grid={tuple(info['grid'])}")
    if "order" in info:
        param_parts.append(f"order={int(info['order'])}")
    if "rc" in info:
        param_parts.append(f"rc={float(info['rc']):g}")
    if "tol" in info:
        param_parts.append(f"tol={float(info['tol']):.6e}")
    if param_parts:
        lines.append("  params: " + ", ".join(param_parts))
    if "lean_theorem" in info:
        lines.append(f"  theorem: {info['lean_theorem']}")
    raw_caveats = info.get("caveats", ())
    if isinstance(raw_caveats, str):
        caveats_tuple: tuple[str, ...] = (raw_caveats,)
    else:
        caveats_tuple = tuple(str(c) for c in raw_caveats)
    lines.extend(_format_caveats(caveats_tuple))
    return "\n".join(lines)


def _format_ewald_info_brief(info: dict[str, Any]) -> str:
    parts: list[str] = []
    if "alpha" in info:
        parts.append(f"alpha={float(info['alpha']):.6g}")
    if "kmax" in info:
        parts.append(f"kmax={tuple(info['kmax'])}")
    if "rc" in info:
        parts.append(f"rc={float(info['rc']):g}")
    if "tol" in info:
        parts.append(f"tol={float(info['tol']):.2e}")
    detail = ", ".join(parts)
    if detail:
        return f"  EwaldInfo [HEURISTIC / UNCERTIFIED]: {detail}"
    return "  EwaldInfo [HEURISTIC / UNCERTIFIED]"


def _format_ewald_info(info: dict[str, Any]) -> str:
    lines = ["EwaldInfo [HEURISTIC / UNCERTIFIED]"]
    param_parts: list[str] = []
    if "alpha" in info:
        param_parts.append(f"alpha={float(info['alpha']):.8g}")
    if "kmax" in info:
        param_parts.append(f"kmax={tuple(info['kmax'])}")
    if "rc" in info:
        param_parts.append(f"rc={float(info['rc']):g}")
    if "tol" in info:
        param_parts.append(f"tol={float(info['tol']):.6e}")
    if param_parts:
        lines.append("  params: " + ", ".join(param_parts))
    if "note" in info:
        lines.append(f"  note: {info['note']}")
    return "\n".join(lines)


def _format_provenance_brief(prov: dict[str, Any]) -> str:
    segments: list[str] = []
    if "atoms_version" in prov:
        segments.append(f"atoms {prov['atoms_version']}")
    sys_kind = prov.get("system_kind")
    exec_method = prov.get("execution_method")
    if sys_kind is not None and exec_method is not None:
        segments.append(f"{sys_kind} ({exec_method})")
    elif sys_kind is not None:
        segments.append(str(sys_kind))
    elif exec_method is not None:
        segments.append(str(exec_method))
    prec = prov.get("precision")
    dev = prov.get("device")
    if prec is not None and dev is not None:
        segments.append(f"{prec} on {dev}")
    elif prec is not None:
        segments.append(str(prec))
    elif dev is not None:
        segments.append(str(dev))
    if "step_count" in prov:
        segments.append(f"step={prov['step_count']}")
    if not segments:
        segments = [f"{k}={v}" for k, v in prov.items()]
    return "Provenance: " + " | ".join(segments)


def _format_provenance(prov: dict[str, Any]) -> str:
    parts = [f"{k}={v}" for k, v in prov.items()]
    return "Provenance:\n  " + ", ".join(parts)


@dataclass(frozen=True)
class NeighborListCertificate:
    """IEEE-754 rounding-margin certificate for buffered periodic Verlet neighbor lists."""

    dtype: str
    box: tuple[float, float, float]
    rc: float
    r_skin: float
    max_abs_coord: float
    delta_round: float
    margin_remaining: float
    valid: bool
    lean_theorem: str
    caveats: tuple[str, ...]
    overflow_count: int = 0
    oh_overflow: int | None = None
    uses_cell_grid: bool = True

    def __post_init__(self) -> None:
        # Enforce fail-closed validity even if constructed directly with stale valid=True.
        overflow_i = _validate_nonneg_int(self.overflow_count, "overflow_count")
        oh_overflow_i = (
            None
            if self.oh_overflow is None
            else _validate_nonneg_int(self.oh_overflow, "oh_overflow")
        )
        if not isinstance(self.uses_cell_grid, (bool, np.bool_)):
            raise TypeError(
                f"uses_cell_grid must be a bool, not {type(self.uses_cell_grid).__name__}."
            )
        uses_grid_b = bool(self.uses_cell_grid)
        object.__setattr__(self, "overflow_count", overflow_i)
        object.__setattr__(self, "oh_overflow", oh_overflow_i)
        object.__setattr__(self, "uses_cell_grid", uses_grid_b)

        box_ok = len(self.box) == 3 and all(math.isfinite(b) and b > 0.0 for b in self.box)
        scalars_ok = (
            math.isfinite(self.rc)
            and self.rc > 0.0
            and math.isfinite(self.r_skin)
            and self.r_skin >= 0.0
            and math.isfinite(self.max_abs_coord)
            and self.max_abs_coord >= 0.0
            and math.isfinite(self.delta_round)
            and self.delta_round >= 0.0
        )
        mic_ok = box_ok and scalars_ok and self.rc <= min(self.box) / 2.0
        margin_ok = scalars_ok and self.delta_round < self.r_skin
        cell_grid_ok = (not uses_grid_b) or (
            box_ok
            and scalars_ok
            and (self.rc + self.r_skin + self.delta_round) <= min(self.box) / 3.0
        )
        if self.valid and (
            not mic_ok
            or not margin_ok
            or not cell_grid_ok
            or overflow_i > 0
            or (oh_overflow_i or 0) > 0
        ):
            object.__setattr__(self, "valid", False)

    def summary(self, verbose: bool = False) -> str:
        status = "VALID" if self.valid else "INVALID"
        mode = "3x3x3 cell grid" if self.uses_cell_grid else "direct/tiled screening"
        box_s = _format_box(self.box)
        if not verbose:
            runtime_s = f"overflow={self.overflow_count}"
            if self.oh_overflow is not None:
                runtime_s += f", oh_overflow={self.oh_overflow}"
            lines = [
                f"NeighborListCertificate [{status}] ({self.dtype}, {mode})",
                (
                    f"  box={box_s}, rc={self.rc:g}, r_skin={self.r_skin:.4g}, "
                    f"delta_round={self.delta_round:.2e} (margin={self.margin_remaining:.4g}), "
                    f"{runtime_s}"
                ),
                f"  theorem: {self.lean_theorem}",
            ]
            if not self.valid:
                lines.extend(_format_caveats(self.caveats))
            return "\n".join(lines)

        runtime_line = (
            f"  runtime: overflow_count={self.overflow_count}, oh_overflow={self.oh_overflow}"
            if self.oh_overflow is not None
            else f"  runtime: overflow_count={self.overflow_count}"
        )
        lines = [
            f"NeighborListCertificate [{status}]",
            f"  dtype: {self.dtype}",
            f"  mode: {mode}",
            f"  box: {box_s}",
            (
                f"  cutoffs: rc={self.rc:g}, r_skin={self.r_skin:g}, "
                f"max_abs_coord={self.max_abs_coord:g}"
            ),
            (
                f"  rounding: delta_round={self.delta_round:.6e}, "
                f"margin_remaining={self.margin_remaining:.6e}"
            ),
            runtime_line,
            f"  theorem: {self.lean_theorem}",
            *_format_caveats(self.caveats),
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"NeighborListCertificate(valid={self.valid}, dtype={self.dtype!r}, "
            f"delta_round={self.delta_round:.2e}, r_skin={self.r_skin:.4g})"
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_json_native(
            {
                "dtype": self.dtype,
                "box": self.box,
                "rc": self.rc,
                "r_skin": self.r_skin,
                "max_abs_coord": self.max_abs_coord,
                "delta_round": self.delta_round,
                "margin_remaining": self.margin_remaining,
                "overflow_count": self.overflow_count,
                "oh_overflow": self.oh_overflow,
                "uses_cell_grid": self.uses_cell_grid,
                "valid": self.valid,
                "lean_theorem": self.lean_theorem,
                "caveats": self.caveats,
            }
        )


@dataclass(frozen=True)
class EwaldCertificate:
    """Analytic truncation-error certificate for Ewald electrostatics parameter selection."""

    box: tuple[float, float, float]
    rc: float
    tol: float
    alpha: float
    kmax: tuple[int, int, int]
    real_bound: float
    recip_bound: float
    total_bound: float
    valid: bool
    source: str
    lean_theorem: str
    caveats: tuple[str, ...]

    def __post_init__(self) -> None:
        # Enforce fail-closed validity on non-finite or violated truncation bounds.
        box_ok = len(self.box) == 3 and all(math.isfinite(b) and b > 0.0 for b in self.box)
        bounds_ok = (
            math.isfinite(self.rc)
            and self.rc > 0.0
            and math.isfinite(self.alpha)
            and self.alpha > 0.0
            and math.isfinite(self.tol)
            and self.tol > 0.0
            and math.isfinite(self.real_bound)
            and self.real_bound >= 0.0
            and math.isfinite(self.recip_bound)
            and self.recip_bound >= 0.0
            and math.isfinite(self.total_bound)
            and self.total_bound >= 0.0
            and self.total_bound <= self.tol
        )
        if self.valid and not (box_ok and bounds_ok):
            object.__setattr__(self, "valid", False)

    def summary(self, verbose: bool = False) -> str:
        status = "VALID" if self.valid else "INVALID"
        box_s = _format_box(self.box)
        if not verbose:
            cmp_op = "<=" if self.total_bound <= self.tol else ">"
            lines = [
                f"EwaldCertificate [{status}] ({self.source})",
                (
                    f"  box={box_s}, rc={self.rc:g}, alpha={self.alpha:.6g}, kmax={self.kmax}, "
                    f"total_bound={self.total_bound:.2e} {cmp_op} tol={self.tol:.2e}"
                ),
                f"  theorem: {self.lean_theorem}",
            ]
            if not self.valid:
                lines.extend(_format_caveats(self.caveats))
            return "\n".join(lines)

        lines = [
            f"EwaldCertificate [{status}]",
            f"  source: {self.source}",
            f"  box: {box_s}, rc={self.rc:g}, tol={self.tol:.6e}",
            f"  params: alpha={self.alpha:.8g}, kmax={self.kmax}",
            (
                f"  bounds: real={self.real_bound:.6e}, recip={self.recip_bound:.6e}, "
                f"total={self.total_bound:.6e}"
            ),
            f"  theorem: {self.lean_theorem}",
            *_format_caveats(self.caveats),
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"EwaldCertificate(valid={self.valid}, alpha={self.alpha:.4f}, "
            f"kmax={self.kmax}, total_bound={self.total_bound:.2e})"
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_json_native(
            {
                "box": self.box,
                "rc": self.rc,
                "tol": self.tol,
                "alpha": self.alpha,
                "kmax": self.kmax,
                "real_bound": self.real_bound,
                "recip_bound": self.recip_bound,
                "total_bound": self.total_bound,
                "valid": self.valid,
                "source": self.source,
                "lean_theorem": self.lean_theorem,
                "caveats": self.caveats,
            }
        )


@dataclass(frozen=True)
class LJForceErrorCertificate:
    """Certified IEEE-754 Lennard-Jones per-atom force rounding-error certificate."""

    fmt: str
    r_min: float
    r_max: float
    sigma: float
    epsilon: float
    n_neighbors: int
    pair_bound: float
    multi_bound: float
    f_max: float
    include_diff_d: bool
    certified: bool
    lean_theorem: str
    caveats: tuple[str, ...]

    def __post_init__(self) -> None:
        # Enforce fail-closed certification on invalid domains, neighbor counts, or non-finite bounds.
        n_nb_ok = not isinstance(self.n_neighbors, (bool, np.bool_)) and int(self.n_neighbors) >= 1
        domain_ok = (
            math.isfinite(self.r_min)
            and math.isfinite(self.r_max)
            and math.isfinite(self.sigma)
            and math.isfinite(self.epsilon)
            and self.r_min > 0.0
            and self.r_min <= self.r_max
            and self.sigma > 0.0
            and self.epsilon > 0.0
        )
        bounds_ok = (
            math.isfinite(self.pair_bound)
            and self.pair_bound >= 0.0
            and math.isfinite(self.multi_bound)
            and self.multi_bound >= 0.0
            and math.isfinite(self.f_max)
            and self.f_max >= 0.0
        )
        if self.certified and not (n_nb_ok and domain_ok and bounds_ok):
            object.__setattr__(self, "certified", False)

    def summary(self, verbose: bool = False) -> str:
        status = "CERTIFIED" if self.certified else "UNCERTIFIED"
        if not verbose:
            lines = [
                f"LJForceErrorCertificate [{status}] ({self.fmt}, n_neighbors={self.n_neighbors})",
                (
                    f"  r in [{self.r_min:g}, {self.r_max:g}], "
                    f"pair={self.pair_bound:.2e}, multi={self.multi_bound:.2e}, "
                    f"f_max={self.f_max:.2e}"
                ),
                f"  theorem: {self.lean_theorem}",
            ]
            if not self.certified:
                lines.extend(_format_caveats(self.caveats))
            return "\n".join(lines)

        lines = [
            f"LJForceErrorCertificate [{status}]",
            (
                f"  format: {self.fmt}, n_neighbors={self.n_neighbors}, "
                f"include_diff_d={self.include_diff_d}"
            ),
            (
                f"  domain: r in [{self.r_min:g}, {self.r_max:g}], "
                f"sigma={self.sigma:g}, epsilon={self.epsilon:g}"
            ),
            (
                f"  bounds: pair={self.pair_bound:.6e}, multi={self.multi_bound:.6e}, "
                f"f_max={self.f_max:.6e}"
            ),
            f"  theorem: {self.lean_theorem}",
            *_format_caveats(self.caveats),
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        return (
            f"LJForceErrorCertificate(certified={self.certified}, fmt={self.fmt!r}, "
            f"multi_bound={self.multi_bound:.2e}, n_neighbors={self.n_neighbors})"
        )

    def to_dict(self) -> dict[str, Any]:
        return _to_json_native(
            {
                "fmt": self.fmt,
                "r_min": self.r_min,
                "r_max": self.r_max,
                "sigma": self.sigma,
                "epsilon": self.epsilon,
                "n_neighbors": self.n_neighbors,
                "pair_bound": self.pair_bound,
                "multi_bound": self.multi_bound,
                "f_max": self.f_max,
                "include_diff_d": self.include_diff_d,
                "certified": self.certified,
                "lean_theorem": self.lean_theorem,
                "caveats": self.caveats,
            }
        )


@dataclass(frozen=True)
class CertificateReport:
    """Aggregated verification certificate report with explicit TCB disclosure."""

    neighbor_list: NeighborListCertificate | None = None
    ewald: EwaldCertificate | None = None
    lj_force: LJForceErrorCertificate | None = None
    spme_info: dict[str, Any] | None = None
    ewald_info: dict[str, Any] | None = None
    custom_forces_count: int = 0
    provenance: dict[str, Any] | None = None
    tcb_boundary: str = DEFAULT_TCB_BOUNDARY

    def __post_init__(self) -> None:
        count_i = _validate_nonneg_int(self.custom_forces_count, "custom_forces_count")
        object.__setattr__(self, "custom_forces_count", count_i)

    @property
    def has_certificates(self) -> bool:
        """Return True when at least one formal certificate is attached."""
        return any(c is not None for c in (self.neighbor_list, self.ewald, self.lj_force))

    @property
    def all_valid(self) -> bool:
        """Return True when at least one certificate is attached and all attached are valid."""
        if not self.has_certificates:
            return False
        return (
            (self.neighbor_list is None or self.neighbor_list.valid)
            and (self.ewald is None or self.ewald.valid)
            and (self.lj_force is None or self.lj_force.certified)
        )

    def _status(self) -> str:
        if not self.has_certificates:
            if self.spme_info is not None:
                return "NO FORMAL CERTIFICATES — SPME INFO ONLY"
            if self.ewald_info is not None:
                return "NO FORMAL CERTIFICATES — HEURISTIC EWALD ONLY"
            return "NO CERTIFICATES"
        if self.all_valid:
            if self.custom_forces_count > 0:
                return f"ALL VALID — {self.custom_forces_count} UNVERIFIED CUSTOM FORCE(S)"
            return "ALL VALID"
        return "INVALID"

    def summary(self, verbose: bool = False) -> str:
        status = self._status()
        if not verbose:
            lines: list[str] = [f"CertificateReport [{status}]"]
            if (
                not self.has_certificates
                and self.spme_info is None
                and self.ewald_info is None
            ):
                lines.append("  No certificates attached.")
            else:
                if self.neighbor_list is not None:
                    nl = self.neighbor_list
                    nl_status = "VALID" if nl.valid else "INVALID"
                    cmp_op = "<" if nl.delta_round < nl.r_skin else ">="
                    ov = f"overflow={nl.overflow_count}"
                    if nl.oh_overflow is not None:
                        ov += f", oh_overflow={nl.oh_overflow}"
                    lines.append(
                        f"  NeighborList [{nl_status}]: {nl.dtype}, box={_format_box(nl.box)}, "
                        f"delta_round={nl.delta_round:.2e} {cmp_op} r_skin={nl.r_skin:.4g}, {ov}"
                    )
                    if not nl.valid and nl.caveats:
                        fail_msgs = [
                            c for c in nl.caveats if c.startswith("Fail-closed invalid")
                        ] or [nl.caveats[0]]
                        for msg in fail_msgs:
                            lines.append(f"    ! {msg}")
                if self.ewald is not None:
                    ew = self.ewald
                    ew_status = "VALID" if ew.valid else "INVALID"
                    cmp_op = "<=" if ew.total_bound <= ew.tol else ">"
                    lines.append(
                        f"  Ewald [{ew_status}]: alpha={ew.alpha:.6g}, kmax={ew.kmax}, "
                        f"bound={ew.total_bound:.2e} {cmp_op} tol={ew.tol:.2e} ({ew.source})"
                    )
                    if not ew.valid and ew.caveats:
                        lines.append(f"    ! {ew.caveats[0]}")
                if self.lj_force is not None:
                    lj = self.lj_force
                    lj_status = "CERTIFIED" if lj.certified else "UNCERTIFIED"
                    lines.append(
                        f"  LJForce [{lj_status}]: {lj.fmt}, n_neighbors={lj.n_neighbors}, "
                        f"pair={lj.pair_bound:.2e}, multi={lj.multi_bound:.2e}"
                    )
                    if not lj.certified and lj.caveats:
                        lines.append(f"    ! {lj.caveats[0]}")
                if self.spme_info is not None:
                    lines.append(_format_spme_info_brief(self.spme_info))
                if self.ewald_info is not None:
                    lines.append(_format_ewald_info_brief(self.ewald_info))
            if self.custom_forces_count > 0:
                lines.append(
                    f"  Custom forces: {self.custom_forces_count} callback(s) "
                    "(outside Lean's verified boundary)"
                )
            if self.provenance is not None:
                lines.append(_format_provenance_brief(self.provenance))
            tcb_line = (
                _CONCISE_UNVERIFIED_TCB
                if self.tcb_boundary == DEFAULT_TCB_BOUNDARY
                else self.tcb_boundary
            )
            lines.append(f"Unverified TCB: {tcb_line}")
            lines.append(
                "Details: call .summary(verbose=True) for Lean theorems, caveats, "
                "and full TCB boundary"
            )
            return "\n".join(lines)

        sections: list[str] = [f"CertificateReport [{status}]"]
        attached = [
            cert
            for cert in (self.neighbor_list, self.ewald, self.lj_force)
            if cert is not None
        ]
        if not attached and self.spme_info is None and self.ewald_info is None:
            sections.append("No certificates attached.")
        else:
            sections.extend(cert.summary(verbose=True) for cert in attached)
            if self.spme_info is not None:
                sections.append(_format_spme_info(self.spme_info))
            if self.ewald_info is not None:
                sections.append(_format_ewald_info(self.ewald_info))
        if self.custom_forces_count > 0:
            sections.append(
                f"Custom Forces Warning:\n  {self.custom_forces_count} custom Python force "
                "callback(s) attached; custom callbacks sit outside Lean's verified boundary."
            )
        if self.provenance is not None:
            sections.append(_format_provenance(self.provenance))
        sections.append(f"TCB Boundary:\n  {self.tcb_boundary}")
        return "\n\n".join(sections)

    def __str__(self) -> str:
        return self.summary()

    def __repr__(self) -> str:
        certs: list[str] = []
        if self.neighbor_list is not None:
            certs.append("neighbor_list")
        if self.ewald is not None:
            certs.append("ewald")
        if self.lj_force is not None:
            certs.append("lj_force")
        step_part = ""
        if self.provenance is not None and "step_count" in self.provenance:
            step_part = f", step={self.provenance['step_count']}"
        return f"CertificateReport(status={self._status()!r}, certs={certs!r}{step_part})"

    def to_dict(self) -> dict[str, Any]:
        return _to_json_native(
            {
                "has_certificates": self.has_certificates,
                "all_valid": self.all_valid,
                "neighbor_list": (
                    self.neighbor_list.to_dict() if self.neighbor_list is not None else None
                ),
                "ewald": self.ewald.to_dict() if self.ewald is not None else None,
                "lj_force": self.lj_force.to_dict() if self.lj_force is not None else None,
                "spme_info": dict(self.spme_info) if self.spme_info is not None else None,
                "ewald_info": dict(self.ewald_info) if self.ewald_info is not None else None,
                "custom_forces_count": self.custom_forces_count,
                "provenance": dict(self.provenance) if self.provenance is not None else None,
                "tcb_boundary": self.tcb_boundary,
            }
        )


def certify_neighbor_list(
    box: BoxLike | float,
    rc: float,
    r_skin: float,
    *,
    max_abs_coord: float | None = None,
    dtype: DTypeLike = np.float32,
    overflow_count: int = 0,
    oh_overflow: int | None = None,
    cell_counts: tuple[int, int, int] | None = None,
    uses_cell_grid: bool = True,
    extra_caveats: Sequence[str] = (),
) -> NeighborListCertificate:
    """Certify the IEEE-754 Verlet neighbor-list rounding margin against `r_skin`."""
    box_tuple = _normalize_box(box)
    np_dtype, dtype_name, _ = _resolve_precision(dtype)

    rc_f = _validate_pos_float(rc, "rc")
    r_skin_f = _validate_nonneg_float(r_skin, "r_skin")
    if rc_f > min(box_tuple) / 2.0:
        raise ValueError("rc must be <= min(box) / 2 for minimum-image convention.")

    overflow_i = _validate_nonneg_int(overflow_count, "overflow_count")
    oh_overflow_i = (
        None if oh_overflow is None else _validate_nonneg_int(oh_overflow, "oh_overflow")
    )
    if not isinstance(uses_cell_grid, (bool, np.bool_)):
        raise TypeError(f"uses_cell_grid must be a bool, not {type(uses_cell_grid).__name__}.")
    uses_grid_b = bool(uses_cell_grid)

    if cell_counts is not None:
        if not uses_grid_b:
            raise ValueError("cell_counts cannot be supplied when uses_cell_grid=False.")
        counts_tuple: tuple[int, int, int] | None = _validate_cell_counts(cell_counts)
    else:
        counts_tuple = None

    if max_abs_coord is None:
        x_max_f = max(box_tuple)
    else:
        x_max_f = _validate_nonneg_float(max_abs_coord, "max_abs_coord")

    delta_round = certified_delta_round(
        box_tuple,
        rc_f,
        r_skin_f,
        max_abs_coord=x_max_f,
        dtype=np_dtype,
        cell_counts=counts_tuple,
    )
    margin_remaining = r_skin_f - delta_round
    margin_ok = bool(math.isfinite(delta_round) and delta_round < r_skin_f)
    cell_grid_ok = (not uses_grid_b) or (
        (rc_f + r_skin_f + delta_round) <= min(box_tuple) / 3.0
    )
    valid = bool(margin_ok and cell_grid_ok and overflow_i == 0 and (oh_overflow_i or 0) == 0)

    if np_dtype == np.dtype(np.float32):
        theorem = NEIGHBOR_LIST_THEOREM_F32
        precision_note = "binary32 model (u=2^-24, eta=2^-150, min-image mul by inv_L)."
    else:
        theorem = NEIGHBOR_LIST_THEOREM_F64
        precision_note = "binary64 model (u=2^-53, eta=2^-1075, min-image div by L)."

    caveats: list[str] = [
        (
            f"Requires max_i ||r_i||_inf <= {x_max_f:g}, finite intermediate arithmetic, "
            "and overflow_count == 0."
        ),
        precision_note,
    ]
    if not uses_grid_b:
        caveats.append(
            "Runtime uses direct/tiled cutoff screening (cell_counts=None, no 3x3x3 cell-grid "
            "perturbation) rather than a 3x3x3 cell grid."
        )
    caveats.extend(str(item) for item in extra_caveats)
    caveats.append(
        "Warp AST lowering, CUB radix sort, NVRTC, ptxas, CUDA drivers, and GPU hardware "
        "are outside the Lean TCB."
    )
    failures: list[str] = []
    if not margin_ok:
        failures.append(
            f"Fail-closed invalid: delta_round ({delta_round:.6e}) >= r_skin ({r_skin_f:.6e}); "
            "increase r_skin, wrap coordinates to reduce max_abs_coord, or use float64."
        )
    if not cell_grid_ok:
        failures.append(
            "Fail-closed invalid: Cell-grid theorem requires "
            "min(box) >= 3 * (rc + r_skin + delta_round) (nx, ny, nz >= 3)."
        )
    if overflow_i > 0:
        failures.append(
            f"Fail-closed invalid: runtime overflow_count={overflow_i} > 0; "
            "neighbor-list capacity was exceeded."
        )
    if oh_overflow_i is not None and oh_overflow_i > 0:
        failures.append(
            f"Fail-closed invalid: runtime oh_overflow={oh_overflow_i} > 0; "
            "an O-H bond exceeded r_oh_pad, violating molecule-level cutoff completeness."
        )
    if failures:
        caveats = failures + caveats

    return NeighborListCertificate(
        dtype=dtype_name,
        box=box_tuple,
        rc=rc_f,
        r_skin=r_skin_f,
        max_abs_coord=x_max_f,
        delta_round=delta_round,
        margin_remaining=margin_remaining,
        valid=valid,
        lean_theorem=theorem,
        caveats=tuple(caveats),
        overflow_count=overflow_i,
        oh_overflow=oh_overflow_i,
        uses_cell_grid=uses_grid_b,
    )


def certify_ewald(
    box: BoxLike | float,
    rc: float,
    *,
    tol: float = 5e-4,
    charges: ArrayLike | None = None,
    q_abs_sum: float | None = None,
    q_sq_sum: float | None = None,
    use_oracle: bool = False,
    coulomb_const: float | None = None,
    oracle_bin: Path | str | None = None,
) -> EwaldCertificate:
    """Select and certify Ewald `(alpha, kmax)` with analytic truncation bound `<= tol`."""
    if not isinstance(use_oracle, (bool, np.bool_)):
        raise TypeError(f"use_oracle must be a bool, not {type(use_oracle).__name__}.")
    box_tuple = _normalize_box(box)
    rc_f = _validate_pos_float(rc, "rc")
    tol_f = _validate_pos_float(tol, "tol")
    q_abs_f = None if q_abs_sum is None else _validate_nonneg_float(q_abs_sum, "q_abs_sum")
    q_sq_f = None if q_sq_sum is None else _validate_nonneg_float(q_sq_sum, "q_sq_sum")
    coulomb_f = (
        None if coulomb_const is None else _validate_pos_float(coulomb_const, "coulomb_const")
    )

    charges_list: list[float] | None = None
    if charges is not None:
        arr = np.asarray(charges)
        if arr.dtype == np.bool_:
            raise TypeError("charges must contain real numbers, not bool.")
        if arr.ndim != 1:
            raise ValueError(f"charges must be 1D, got shape {arr.shape}.")
        arr_f = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr_f)):
            raise ValueError("charges must contain only finite numbers.")
        charges_list = [float(q) for q in arr_f]

    if use_oracle:
        try:
            oracle_res = choose_ewald_params_oracle(
                box_tuple,
                rc_f,
                tol=tol_f,
                charges=charges_list,
                q_abs_sum=q_abs_f,
                q_sq_sum=q_sq_f,
                coulomb_const=coulomb_f,
                oracle_bin=oracle_bin,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                "Lean `atoms-oracle` binary is required when use_oracle=True but was not found. "
                "Build it with `cd lean && lake build` or set ATOMS_ORACLE_BIN to its path. "
                f"({exc})"
            ) from exc

        alpha = float(oracle_res["alpha"])
        kx, ky, kz = oracle_res["kmax"]
        kmax = (int(kx), int(ky), int(kz))
        real_bound = float(oracle_res["real_bound"])
        recip_bound = float(oracle_res["recip_bound"])
        total_bound = float(oracle_res["total_bound"])
        tol_out = float(oracle_res["tol"])
        rc_out = float(oracle_res["rc"])
        valid = bool(
            oracle_res.get("certified", True)
            and math.isfinite(alpha)
            and math.isfinite(real_bound)
            and math.isfinite(recip_bound)
            and math.isfinite(total_bound)
            and total_bound <= tol_out
        )
        source = "lean_oracle"
        source_note = (
            "Evaluated by Lean atoms-oracle via exact Q / FloatLib.Numerics.Enclosure "
            "intervals and upward roundRatUp64 rounding."
        )
    else:
        warp_res = choose_ewald_params_warp(
            box_tuple,
            rc_f,
            tol=tol_f,
            charges=charges_list,
            q_abs_sum=q_abs_f,
            q_sq_sum=q_sq_f,
            coulomb_const=coulomb_f,
        )
        alpha = float(warp_res.alpha)
        kmax = (int(warp_res.kmax[0]), int(warp_res.kmax[1]), int(warp_res.kmax[2]))
        real_bound = float(warp_res.real_bound)
        recip_bound = float(warp_res.recip_bound)
        total_bound = float(warp_res.total_bound)
        tol_out = float(warp_res.tol)
        rc_out = float(warp_res.rc)
        valid = bool(
            math.isfinite(alpha)
            and math.isfinite(real_bound)
            and math.isfinite(recip_bound)
            and math.isfinite(total_bound)
            and total_bound <= tol_out
        )
        source = "decimal_warp"
        source_note = (
            "Evaluated in Python via 80-digit outward-rounded Decimal mirroring Lean "
            "chooseEwaldParamsCert; pass use_oracle=True to certify_ewald() "
            "(or use_oracle_ewald=True to sim.certify()) to evaluate directly in Lean."
        )

    caveats: list[str] = [
        (
            "Bounds exact-R Z^3 real-space lattice and Z^3 \\ boxKVecs reciprocal-space "
            "energy truncation error only; finite-precision kernel rounding, cuFFT, and "
            "SPME mesh interpolation error are outside this bound."
        ),
        source_note,
    ]
    if charges is None and q_abs_sum is None:
        caveats.append(
            "No charges or q_abs_sum supplied; bound uses default normalized charges "
            "(q_abs_sum=1.0, q_sq_sum=0.0)."
        )

    return EwaldCertificate(
        box=box_tuple,
        rc=rc_out,
        tol=tol_out,
        alpha=alpha,
        kmax=kmax,
        real_bound=real_bound,
        recip_bound=recip_bound,
        total_bound=total_bound,
        valid=valid,
        source=source,
        lean_theorem=EWALD_THEOREM,
        caveats=tuple(caveats),
    )


def certify_lj_force(
    *,
    r_min: float,
    r_max: float,
    sigma: float,
    epsilon: float,
    dtype: DTypeLike = np.float32,
    n_neighbors: int = 1,
    include_diff_d: bool = False,
    oracle_bin: Path | str | None = None,
    extra_caveats: Sequence[str] = (),
) -> LJForceErrorCertificate:
    """Compute a Lean-certified IEEE-754 Lennard-Jones force error bound via `atoms-oracle`."""
    r_min_f = _validate_pos_float(r_min, "r_min")
    r_max_f = _validate_pos_float(r_max, "r_max")
    if r_min_f > r_max_f:
        raise ValueError(f"r_min ({r_min_f}) must be <= r_max ({r_max_f}).")
    sigma_f = _validate_pos_float(sigma, "sigma")
    epsilon_f = _validate_pos_float(epsilon, "epsilon")
    n_nb_i = _validate_pos_int(n_neighbors, "n_neighbors")
    if not isinstance(include_diff_d, (bool, np.bool_)):
        raise TypeError(
            f"include_diff_d must be a bool, not {type(include_diff_d).__name__}."
        )
    include_diff_b = bool(include_diff_d)

    _, _, fmt_norm = _resolve_precision(dtype)
    try:
        res = lj_fp_bound(
            r_min=r_min_f,
            r_max=r_max_f,
            sigma=sigma_f,
            epsilon=epsilon_f,
            fmt=fmt_norm,
            include_diff_d=include_diff_b,
            n_neighbors=n_nb_i,
            oracle_bin=oracle_bin,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Lean `atoms-oracle` binary is required for certify_lj_force() but was not found. "
            "Build it with `cd lean && lake build` or set ATOMS_ORACLE_BIN to its path. "
            f"({exc})"
        ) from exc

    diff_note = (
        "Includes direct subtraction rounding for d = r_j - r_i (r_d = u, without PBC wrap error)."
        if res["include_diff_d"]
        else "Assumes exact input displacement vector d (r_d = 0); pass include_diff_d=True "
        "to account for direct coordinate subtraction."
    )
    caveats = (
        (
            "Bounds per-atom Euclidean LJ force rounding error over (r_min, r_max) under "
            "FloatLib IEEE-754 StandardModel (unfused, FMA, and PTX mul+sub/fma schedules); "
            "excludes O(u * rc) cutoff predicate flips near rc."
        ),
        diff_note,
        (
            f"{LJ_FORCE_THEOREM} assumes zero additive displacement error (a_d = 0, "
            "open-boundary subtraction) and does not bound O(u * L) periodic "
            "minimum-image wrap rounding on boundary-straddling pairs."
        ),
        *(str(item) for item in extra_caveats),
        (
            "Assumes finite intermediate arithmetic; Warp AST lowering, NVRTC, ptxas, "
            "CUDA drivers, GPU hardware, and long-term chaotic trajectories are outside "
            "the Lean TCB."
        ),
    )

    return LJForceErrorCertificate(
        fmt=str(res["format"]),
        r_min=r_min_f,
        r_max=r_max_f,
        sigma=sigma_f,
        epsilon=epsilon_f,
        n_neighbors=int(res["n_neighbors"]),
        pair_bound=float(res["pair_bound"]),
        multi_bound=float(res["multi_bound"]),
        f_max=float(res["f_max"]),
        include_diff_d=bool(res["include_diff_d"]),
        certified=bool(res.get("certified", True)),
        lean_theorem=LJ_FORCE_THEOREM,
        caveats=caveats,
    )
