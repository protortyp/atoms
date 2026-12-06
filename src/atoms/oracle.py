"""Python bridge to the Lean 4 `atoms-oracle` executable."""

from __future__ import annotations

import json
import math
import operator
import os
import subprocess
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ORACLE_BIN = (
    Path(__file__).resolve().parents[2] / "lean" / ".lake" / "build" / "bin" / "atoms-oracle"
)
DEFAULT_COULOMB_CONST = 138.935457644381984
DEFAULT_LJ14_SCALE = 0.5
DEFAULT_COULOMB14_SCALE = 1.0 / 1.2


class OracleError(RuntimeError):
    """Error raised when `atoms-oracle` reports an error or exits non-zero."""


def _parse_big_int(s: str) -> int:
    if len(s) <= 4000:
        return int(s)
    neg = s.startswith("-")
    digits = s[1:] if neg else s
    acc = 0
    chunk = 1000
    base = 10**chunk
    i = 0
    n = len(digits)
    while i + chunk <= n:
        acc = acc * base + int(digits[i : i + chunk])
        i += chunk
    rem = n - i
    if rem:
        acc = acc * (10**rem) + int(digits[i:])
    return -acc if neg else acc


def _parse_rat_str(rat_str: str) -> Fraction:
    if "/" in rat_str:
        num_s, den_s = rat_str.split("/", 1)
        return Fraction(_parse_big_int(num_s), _parse_big_int(den_s))
    return Fraction(_parse_big_int(rat_str), 1)


def _round_up_from_rat_str(val_f: float, rat_str: str | None, field: str) -> float:
    if not math.isfinite(val_f):
        raise OracleError(f"{field}: non-finite binary64 output {val_f!r}")
    if rat_str is None:
        return val_f
    exact_q = _parse_rat_str(rat_str)
    while Fraction(val_f) < exact_q:
        val_f = math.nextafter(val_f, math.inf)
        if not math.isfinite(val_f):
            raise OracleError(f"{field}: upward rounding overflowed binary64 float")
    return val_f


def _resolve_oracle_bin(oracle_bin: Path | str | None) -> Path:
    if oracle_bin is not None:
        bin_path = Path(oracle_bin)
    else:
        env_bin = os.environ.get("ATOMS_ORACLE_BIN")
        bin_path = Path(env_bin) if env_bin else DEFAULT_ORACLE_BIN
    if not bin_path.exists():
        raise FileNotFoundError(
            f"Lean oracle binary missing at {bin_path}; run `cd lean && lake build`."
        )
    return bin_path


def _to_float(value: Any, field: str = "value") -> float:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} must be a real number, not {type(value).__name__}")
    return float(value)


def _check_sequence_container(value: Any, field: str) -> None:
    if isinstance(value, (str, bytes, bytearray, memoryview, Mapping, AbstractSet)):
        raise TypeError(f"{field} must be a sequence, not {type(value).__name__}")


def _to_vec3_list(vecs: Sequence[Sequence[float]], field: str = "positions") -> list[list[float]]:
    _check_sequence_container(vecs, field)
    rows: list[list[float]] = []
    for v in vecs:
        _check_sequence_container(v, f"{field} entry")
        rows.append([_to_float(c, "coordinate") for c in v])
    return rows


def _to_float_list(values: Sequence[float], field: str) -> list[float]:
    _check_sequence_container(values, field)
    return [_to_float(v, field) for v in values]


def _to_index(value: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("boolean cannot be used as an integer index")
    return int(operator.index(value))


def _to_bool(value: Any, field: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{field} must be a boolean, not {type(value).__name__}")
    return bool(value)


def _unpack_entry(entry: Sequence[Any], expected_len: int, field: str) -> tuple[Any, ...]:
    if isinstance(entry, (str, bytes, bytearray, memoryview, Mapping, AbstractSet)):
        raise TypeError(f"{field} entries must be numeric sequences, not {type(entry).__name__}")
    seq = tuple(entry)
    if len(seq) != expected_len:
        raise ValueError(f"{field} entries must have length {expected_len}, got {len(seq)}")
    return seq


def run_oracle(
    args: Sequence[str] | None = None,
    oracle_bin: Path | str | None = None,
    *,
    stdin_data: str | None = None,
) -> str:
    bin_path = _resolve_oracle_bin(oracle_bin)
    # Pass an empty string when stdin_data is None so atoms-oracle never blocks on inherited stdin.
    res = subprocess.run(
        [str(bin_path), *(args or ())],
        input="" if stdin_data is None else stdin_data,
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        try:
            err = json.loads(res.stdout)
        except json.JSONDecodeError:
            err = None
        if isinstance(err, dict) and err.get("status") == "error" and "message" in err:
            raise OracleError(str(err["message"]))
        detail = res.stderr.strip() or res.stdout.strip() or "unknown error"
        raise OracleError(f"atoms-oracle failed (exit {res.returncode}): {detail}")
    return res.stdout.strip()


def run_oracle_json(
    payload: Mapping[str, Any],
    *,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    raw_in = json.dumps(payload, allow_nan=False)
    raw_out = run_oracle([], oracle_bin=oracle_bin, stdin_data=raw_in)
    try:
        data = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        raise OracleError(f"Invalid JSON from atoms-oracle: {exc}") from exc
    if not isinstance(data, dict) or data.get("status") != "ok":
        msg = data.get("message", raw_out) if isinstance(data, dict) else raw_out
        raise OracleError(str(msg))
    return data


def oracle_version(oracle_bin: Path | str | None = None) -> str:
    return run_oracle(["--version"], oracle_bin=oracle_bin)


def oracle_ping(oracle_bin: Path | str | None = None) -> dict[str, Any]:
    return run_oracle_json({"cmd": "ping"}, oracle_bin=oracle_bin)


def lj_eval(
    positions: Sequence[Sequence[float]],
    box: Sequence[float] | None,
    epsilon: float,
    sigma: float,
    rc: float,
    shifted: bool = False,
    *,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cmd": "lj_eval",
        "positions": _to_vec3_list(positions),
        "box": [_to_float(c, "box") for c in box] if box is not None else None,
        "epsilon": _to_float(epsilon, "epsilon"),
        "sigma": _to_float(sigma, "sigma"),
        "rc": _to_float(rc, "rc"),
        "shifted": bool(shifted),
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    return {
        "energy": float(data["energy"]),
        "lrc": float(data["lrc"]),
        "forces": _to_vec3_list(data["forces"]),
    }


def lj_cell_eval(
    positions: Sequence[Sequence[float]],
    box: Sequence[float] | None,
    epsilon: float,
    sigma: float,
    rc: float,
    shifted: bool = False,
    *,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cmd": "lj_cell_eval",
        "positions": _to_vec3_list(positions),
        "box": [_to_float(c, "box") for c in box] if box is not None else None,
        "epsilon": _to_float(epsilon, "epsilon"),
        "sigma": _to_float(sigma, "sigma"),
        "rc": _to_float(rc, "rc"),
        "shifted": bool(shifted),
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    return {
        "energy": float(data["energy"]),
        "lrc": float(data["lrc"]),
        "forces": _to_vec3_list(data["forces"]),
    }


def verlet_neighbors(
    positions: Sequence[Sequence[float]],
    box: Sequence[float] | None,
    rc: float,
    r_skin: float,
    *,
    ref_positions: Sequence[Sequence[float]] | None = None,
    delta_round: float = 0.0,
    max_neighbors: int | None = None,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cmd": "verlet_neighbors",
        "positions": _to_vec3_list(positions, "positions"),
        "ref_positions": (
            _to_vec3_list(ref_positions, "ref_positions")
            if ref_positions is not None
            else None
        ),
        "box": _to_float_list(box, "box") if box is not None else None,
        "rc": _to_float(rc, "rc"),
        "r_skin": _to_float(r_skin, "r_skin"),
        "delta_round": _to_float(delta_round, "delta_round"),
        "max_neighbors": _to_index(max_neighbors) if max_neighbors is not None else None,
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    return {
        "n_atoms": int(data["n_atoms"]),
        "cell_grid": [int(x) for x in data["cell_grid"]],
        "r_list": float(data["r_list"]),
        "disp_limit": float(data["disp_limit"]),
        "max_disp": float(data["max_disp"]),
        "top2_disp_sum": float(data["top2_disp_sum"]),
        "needs_rebuild": bool(data["needs_rebuild"]),
        "overflow": bool(data["overflow"]),
        "overflow_count": int(data["overflow_count"]),
        "counts": [int(x) for x in data["counts"]],
        "offsets": [int(x) for x in data["offsets"]],
        "indices": [int(x) for x in data["indices"]],
        "pairs": [[int(p[0]), int(p[1])] for p in data["pairs"]],
    }


def lj_verlet_eval(
    positions: Sequence[Sequence[float]],
    box: Sequence[float] | None,
    epsilon: float,
    sigma: float,
    rc: float,
    r_skin: float,
    shifted: bool = False,
    *,
    ref_positions: Sequence[Sequence[float]] | None = None,
    delta_round: float = 0.0,
    max_neighbors: int | None = None,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "cmd": "lj_verlet_eval",
        "positions": _to_vec3_list(positions, "positions"),
        "ref_positions": (
            _to_vec3_list(ref_positions, "ref_positions")
            if ref_positions is not None
            else None
        ),
        "box": _to_float_list(box, "box") if box is not None else None,
        "epsilon": _to_float(epsilon, "epsilon"),
        "sigma": _to_float(sigma, "sigma"),
        "rc": _to_float(rc, "rc"),
        "r_skin": _to_float(r_skin, "r_skin"),
        "delta_round": _to_float(delta_round, "delta_round"),
        "max_neighbors": _to_index(max_neighbors) if max_neighbors is not None else None,
        "shifted": _to_bool(shifted, "shifted"),
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    return {
        "energy": float(data["energy"]),
        "lrc": float(data["lrc"]),
        "forces": _to_vec3_list(data["forces"]),
        "overflow": bool(data["overflow"]),
        "overflow_count": int(data["overflow_count"]),
        "needs_rebuild": bool(data["needs_rebuild"]),
        "max_disp": float(data["max_disp"]),
        "top2_disp_sum": float(data["top2_disp_sum"]),
        "disp_limit": float(data["disp_limit"]),
        "pair_count": int(data["pair_count"]),
    }


def lj_fp_bound(
    r_min: float,
    r_max: float,
    sigma: float,
    epsilon: float,
    fmt: str = "binary32",
    *,
    include_diff_d: bool = False,
    n_neighbors: int = 1,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    if not isinstance(fmt, str):
        raise TypeError(f"fmt must be a str, not {type(fmt).__name__}")
    fmt_norm = {
        "binary32": "binary32",
        "f32": "binary32",
        "float32": "binary32",
        "binary64": "binary64",
        "f64": "binary64",
        "float64": "binary64",
    }.get(fmt)
    if fmt_norm is None:
        raise ValueError(f"fmt must be 'binary32'/'f32' or 'binary64'/'f64', got {fmt!r}")
    payload: dict[str, Any] = {
        "cmd": "lj_fp_bound",
        "r_min": _to_float(r_min, "r_min"),
        "r_max": _to_float(r_max, "r_max"),
        "sigma": _to_float(sigma, "sigma"),
        "epsilon": _to_float(epsilon, "epsilon"),
        "format": fmt_norm,
        "include_diff_d": _to_bool(include_diff_d, "include_diff_d"),
        "n_neighbors": _to_index(n_neighbors),
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    pair_rat = data.get("pair_bound_rat")
    multi_rat = data.get("multi_bound_rat")
    bound_rat = data.get("bound_rat")
    pair_bound = _round_up_from_rat_str(
        float(data["pair_bound"]),
        str(pair_rat) if pair_rat is not None else None,
        "pair_bound",
    )
    multi_bound = _round_up_from_rat_str(
        float(data["multi_bound"]),
        str(multi_rat) if multi_rat is not None else None,
        "multi_bound",
    )
    bound = _round_up_from_rat_str(
        float(data["bound"]),
        str(bound_rat) if bound_rat is not None else None,
        "bound",
    )
    bound = max(bound, multi_bound)
    out: dict[str, Any] = {
        "format": str(data["format"]),
        "u": float(data["u"]),
        "eta": float(data["eta"]),
        "r_d": float(data["r_d"]),
        "r_s2": float(data["r_s2"]),
        "f_max": float(data["f_max"]),
        "pair_bound": pair_bound,
        "multi_bound": multi_bound,
        "bound": bound,
        "n_neighbors": int(data["n_neighbors"]),
        "include_diff_d": bool(data["include_diff_d"]),
    }
    if pair_rat is not None:
        out["pair_bound_rat"] = str(pair_rat)
    if multi_rat is not None:
        out["multi_bound_rat"] = str(multi_rat)
    if bound_rat is not None:
        out["bound_rat"] = str(bound_rat)
    if "certified" in data:
        out["certified"] = bool(data["certified"])
    return out


def verlet_step(
    positions: Sequence[Sequence[float]],
    velocities: Sequence[Sequence[float]],
    forces: Sequence[Sequence[float]],
    masses: Sequence[float],
    dt: float,
    box: Sequence[float] | None = None,
    lj: Mapping[str, float | bool] | None = None,
    forces_next: Sequence[Sequence[float]] | None = None,
    *,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    lj_payload: dict[str, float | bool] | None = None
    if lj is not None:
        lj_payload = {
            "epsilon": _to_float(lj["epsilon"], "lj.epsilon"),
            "sigma": _to_float(lj["sigma"], "lj.sigma"),
            "rc": _to_float(lj["rc"], "lj.rc"),
            "shifted": bool(lj.get("shifted", False)),
        }
    payload: dict[str, Any] = {
        "cmd": "verlet_step",
        "positions": _to_vec3_list(positions),
        "velocities": _to_vec3_list(velocities),
        "forces": _to_vec3_list(forces),
        "masses": [_to_float(m, "masses") for m in masses],
        "dt": _to_float(dt, "dt"),
        "box": [_to_float(c, "box") for c in box] if box is not None else None,
        "lj": lj_payload,
        "forces_next": _to_vec3_list(forces_next) if forces_next is not None else None,
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    return {
        "positions": _to_vec3_list(data["positions"]),
        "velocities": _to_vec3_list(data["velocities"]),
        "forces": _to_vec3_list(data["forces"]),
    }


def amber_eval(
    positions: Sequence[Sequence[float]],
    charges: Sequence[float],
    sigmas: Sequence[float],
    epsilons: Sequence[float],
    bonds: Sequence[Sequence[float]] = (),
    angles: Sequence[Sequence[float]] = (),
    dihedrals: Sequence[Sequence[float]] = (),
    exclusions: Sequence[Sequence[int]] = (),
    pairs14: Sequence[Sequence[int]] = (),
    *,
    box: Sequence[float] | None = None,
    rc: float | None = None,
    coulomb_const: float = DEFAULT_COULOMB_CONST,
    lj14_scale: float = DEFAULT_LJ14_SCALE,
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    bond_rows: list[list[int | float]] = []
    for entry in bonds:
        i, j, r0, k = _unpack_entry(entry, 4, "bonds")
        bond_rows.append(
            [_to_index(i), _to_index(j), _to_float(r0, "bonds.r0"), _to_float(k, "bonds.k")]
        )

    angle_rows: list[list[int | float]] = []
    for entry in angles:
        i, j, k, theta0, k_theta = _unpack_entry(entry, 5, "angles")
        angle_rows.append(
            [
                _to_index(i),
                _to_index(j),
                _to_index(k),
                _to_float(theta0, "angles.theta0"),
                _to_float(k_theta, "angles.k_theta"),
            ]
        )

    dihedral_rows: list[list[int | float]] = []
    for entry in dihedrals:
        i, j, k, l_idx, n, phase, k_phi = _unpack_entry(entry, 7, "dihedrals")
        dihedral_rows.append(
            [
                _to_index(i),
                _to_index(j),
                _to_index(k),
                _to_index(l_idx),
                _to_index(n),
                _to_float(phase, "dihedrals.phase"),
                _to_float(k_phi, "dihedrals.k_phi"),
            ]
        )

    exclusion_rows: list[list[int]] = []
    for entry in exclusions:
        i, j = _unpack_entry(entry, 2, "exclusions")
        exclusion_rows.append([_to_index(i), _to_index(j)])

    pair14_rows: list[list[int]] = []
    for entry in pairs14:
        i, j = _unpack_entry(entry, 2, "pairs14")
        pair14_rows.append([_to_index(i), _to_index(j)])

    payload: dict[str, Any] = {
        "cmd": "amber_eval",
        "positions": _to_vec3_list(positions),
        "box": [_to_float(c, "box") for c in box] if box is not None else None,
        "rc": _to_float(rc, "rc") if rc is not None else None,
        "coulomb_const": _to_float(coulomb_const, "coulomb_const"),
        "lj14_scale": _to_float(lj14_scale, "lj14_scale"),
        "coulomb14_scale": _to_float(coulomb14_scale, "coulomb14_scale"),
        "charges": [_to_float(q, "charges") for q in charges],
        "sigmas": [_to_float(s, "sigmas") for s in sigmas],
        "epsilons": [_to_float(e, "epsilons") for e in epsilons],
        "bonds": bond_rows,
        "angles": angle_rows,
        "dihedrals": dihedral_rows,
        "exclusions": exclusion_rows,
        "pairs14": pair14_rows,
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    term_keys = ("bond", "angle", "dihedral", "lj", "coulomb", "lj14", "coulomb14")
    terms = {k: float(data["terms"][k]) for k in term_keys}
    return {
        "energy": float(data["energy"]),
        "terms": terms,
        "forces": _to_vec3_list(data["forces"]),
    }


def ewald_eval(
    positions: Sequence[Sequence[float]],
    charges: Sequence[float],
    box: Sequence[float] | None,
    alpha: float,
    rc: float,
    kmax: Sequence[int] | None = None,
    *,
    k_mode: str = "box",
    n_sq_max: int | None = None,
    exclusions: Sequence[Sequence[int]] = (),
    pairs14: Sequence[Sequence[int]] = (),
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    coulomb_const: float = DEFAULT_COULOMB_CONST,
    exc_pbc: bool = False,
    include_background: bool = True,
    include_dipole: bool = False,
    epsilon_surf: float = 1.0,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    if not isinstance(k_mode, str):
        raise TypeError(f"k_mode must be a str, not {type(k_mode).__name__}")

    kmax_row: list[int] | None = None
    if kmax is not None:
        kx, ky, kz = _unpack_entry(kmax, 3, "kmax")
        kmax_row = [_to_index(kx), _to_index(ky), _to_index(kz)]

    _check_sequence_container(exclusions, "exclusions")
    exclusion_rows: list[list[int]] = []
    for entry in exclusions:
        i, j = _unpack_entry(entry, 2, "exclusions")
        exclusion_rows.append([_to_index(i), _to_index(j)])

    _check_sequence_container(pairs14, "pairs14")
    pair14_rows: list[list[int]] = []
    for entry in pairs14:
        i, j = _unpack_entry(entry, 2, "pairs14")
        pair14_rows.append([_to_index(i), _to_index(j)])

    payload: dict[str, Any] = {
        "cmd": "ewald_eval",
        "positions": _to_vec3_list(positions, "positions"),
        "box": _to_float_list(box, "box") if box is not None else None,
        "charges": _to_float_list(charges, "charges"),
        "alpha": _to_float(alpha, "alpha"),
        "rc": _to_float(rc, "rc"),
        "k_mode": k_mode,
        "kmax": kmax_row,
        "n_sq_max": _to_index(n_sq_max) if n_sq_max is not None else None,
        "coulomb_const": _to_float(coulomb_const, "coulomb_const"),
        "exclusions": exclusion_rows,
        "pairs14": pair14_rows,
        "coulomb14_scale": _to_float(coulomb14_scale, "coulomb14_scale"),
        "exc_pbc": _to_bool(exc_pbc, "exc_pbc"),
        "include_background": _to_bool(include_background, "include_background"),
        "include_dipole": _to_bool(include_dipole, "include_dipole"),
        "epsilon_surf": _to_float(epsilon_surf, "epsilon_surf"),
    }
    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    term_keys = ("real", "recip", "self", "bg", "excl", "dipole")
    terms = {k: float(data["terms"][k]) for k in term_keys}
    return {
        "energy": float(data["energy"]),
        "terms": terms,
        "forces": _to_vec3_list(data["forces"]),
    }


def choose_ewald_params(
    box: Sequence[float],
    rc: float,
    tol: float = 5e-4,
    *,
    charges: Sequence[float] | None = None,
    q_abs_sum: float | None = None,
    q_sq_sum: float | None = None,
    coulomb_const: float | None = None,
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    if charges is not None and (q_abs_sum is not None or q_sq_sum is not None):
        raise ValueError("charges cannot be provided together with q_abs_sum or q_sq_sum")

    payload: dict[str, Any] = {
        "cmd": "choose_ewald_params",
        "box": _to_float_list(box, "box"),
        "rc": _to_float(rc, "rc"),
        "tol": _to_float(tol, "tol"),
    }
    if charges is not None:
        payload["charges"] = _to_float_list(charges, "charges")
    if q_abs_sum is not None:
        payload["q_abs_sum"] = _to_float(q_abs_sum, "q_abs_sum")
    if q_sq_sum is not None:
        payload["q_sq_sum"] = _to_float(q_sq_sum, "q_sq_sum")
    if coulomb_const is not None:
        payload["coulomb_const"] = _to_float(coulomb_const, "coulomb_const")

    data = run_oracle_json(payload, oracle_bin=oracle_bin)
    kx, ky, kz = data["kmax"]
    real_rat = data.get("real_bound_rat")
    recip_rat = data.get("recip_bound_rat")
    total_rat = data.get("total_bound_rat")
    alpha_rat = data.get("alpha_rat")
    alpha_val = _round_up_from_rat_str(
        float(data["alpha"]),
        str(alpha_rat) if alpha_rat is not None else None,
        "alpha",
    )
    real_bound = _round_up_from_rat_str(
        float(data["real_bound"]),
        str(real_rat) if real_rat is not None else None,
        "real_bound",
    )
    recip_bound = _round_up_from_rat_str(
        float(data["recip_bound"]),
        str(recip_rat) if recip_rat is not None else None,
        "recip_bound",
    )
    total_bound = _round_up_from_rat_str(
        float(data["total_bound"]),
        str(total_rat) if total_rat is not None else None,
        "total_bound",
    )
    while Fraction(total_bound) < Fraction(real_bound) + Fraction(recip_bound):
        total_bound = math.nextafter(total_bound, math.inf)
        if not math.isfinite(total_bound):
            raise OracleError("total_bound: upward rounding overflowed binary64 float")
    tol_out = float(data["tol"])
    if not math.isfinite(tol_out) or total_bound > tol_out:
        raise OracleError(
            f"choose_ewald_params: certified total_bound ({total_bound!r}) exceeded tol ({tol_out!r})"
        )
    out: dict[str, Any] = {
        "alpha": alpha_val,
        "kmax": (_to_index(kx), _to_index(ky), _to_index(kz)),
        "real_bound": real_bound,
        "recip_bound": recip_bound,
        "total_bound": total_bound,
        "tol": tol_out,
        "rc": float(data["rc"]),
        "q_abs_sum": float(data["q_abs_sum"]),
        "q_sq_sum": float(data["q_sq_sum"]),
        "coulomb_const": float(data["coulomb_const"]),
    }
    if alpha_rat is not None:
        out["alpha_rat"] = str(alpha_rat)
    if real_rat is not None:
        out["real_bound_rat"] = str(real_rat)
    if recip_rat is not None:
        out["recip_bound_rat"] = str(recip_rat)
    if total_rat is not None:
        out["total_bound_rat"] = str(total_rat)
    if "certified" in data:
        out["certified"] = bool(data["certified"])
    return out


def oracle_spme(
    positions: Sequence[Sequence[float]],
    charges: Sequence[float],
    box: Sequence[float],
    alpha: float,
    rc: float,
    grid: Sequence[int],
    *,
    order: int = 5,
    exclusions: Sequence[Sequence[int]] = (),
    pairs14: Sequence[Sequence[Any]] = (),
    coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    coulomb_const: float = DEFAULT_COULOMB_CONST,
    boundary: str = "tinfoil",
    oracle_bin: Path | str | None = None,
) -> dict[str, Any]:
    """Call `atoms-oracle` with the `spme` subcommand and parse energy, forces, and 6 terms."""
    if not isinstance(boundary, str):
        raise TypeError(f"boundary must be a str, not {type(boundary).__name__}")
    order_i = _to_index(order)
    kx, ky, kz = _unpack_entry(grid, 3, "grid")
    grid_row = [_to_index(kx), _to_index(ky), _to_index(kz)]

    _check_sequence_container(exclusions, "exclusions")
    exclusion_rows: list[list[int]] = []
    for entry in exclusions:
        i, j = _unpack_entry(entry, 2, "exclusions")
        exclusion_rows.append([_to_index(i), _to_index(j)])

    _check_sequence_container(pairs14, "pairs14")
    pair14_rows: list[list[int | float]] = []
    for entry in pairs14:
        _check_sequence_container(entry, "pairs14")
        seq = tuple(entry)
        if len(seq) == 2:
            i, j = seq
            s = coulomb14_scale
        elif len(seq) == 3:
            i, j, s = seq
        else:
            raise ValueError(f"pairs14 entries must have length 2 or 3, got {len(seq)}")
        pair14_rows.append([_to_index(i), _to_index(j), _to_float(s, "pairs14.scale")])

    payload: dict[str, Any] = {
        "cmd": "spme",
        "positions": _to_vec3_list(positions, "positions"),
        "charges": _to_float_list(charges, "charges"),
        "box": _to_float_list(box, "box"),
        "alpha": _to_float(alpha, "alpha"),
        "rc": _to_float(rc, "rc"),
        "grid": grid_row,
        "order": order_i,
        "exclusions": exclusion_rows,
        "pairs14": pair14_rows,
        "coulomb_const": _to_float(coulomb_const, "coulomb_const"),
        "boundary": boundary,
    }
    raw_in = json.dumps(payload, allow_nan=False)
    raw_out = run_oracle([], oracle_bin=oracle_bin, stdin_data=raw_in)
    try:
        data = json.loads(raw_out)
    except json.JSONDecodeError as exc:
        raise OracleError(f"Invalid JSON from atoms-oracle: {exc}") from exc
    if not isinstance(data, dict) or (data.get("status") != "ok" and data.get("ok") is not True):
        msg = data.get("message", raw_out) if isinstance(data, dict) else raw_out
        raise OracleError(str(msg))
    term_keys = ("real", "recip", "self", "bg", "excl", "dipole")
    terms = {k: float(data["terms"][k]) for k in term_keys}
    return {
        "ok": True,
        "energy": float(data["energy"]),
        "terms": terms,
        "forces": _to_vec3_list(data["forces"]),
    }
