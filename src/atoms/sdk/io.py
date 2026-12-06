"""Lightweight pure-Python + NumPy XYZ and PDB I/O helpers (native nm units)."""

from __future__ import annotations

import math
import operator
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_NM_TO_ANGSTROM = 10.0
_ANGSTROM_TO_NM = 0.1
_LATTICE_RE = re.compile(r'Lattice\s*=\s*"([^"]+)"', re.IGNORECASE)
_XYZ_STEP_RE = re.compile(r"(?:^|\s)step=([^\s]+)")
_XYZ_TIME_PS_RE = re.compile(r"(?:^|\s)time_ps=([^\s]+)")
_XYZ_E_POT_RE = re.compile(r"(?:^|\s)E_pot=([^\s]+)")

_TWO_CHAR_ELEMENTS = frozenset(
    {
        "He",
        "Li",
        "Be",
        "Ne",
        "Na",
        "Mg",
        "Al",
        "Si",
        "Cl",
        "Ar",
        "Ca",
        "Fe",
        "Cu",
        "Zn",
        "Br",
        "Kr",
        "Xe",
    }
)


def _reject_bool(val: Any, name: str) -> None:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must not be boolean.")


def _validate_box(box: Sequence[float] | np.ndarray) -> tuple[float, float, float]:
    if isinstance(box, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"box must be a 3-element numeric sequence, not {type(box).__name__}.")
    if isinstance(box, np.ndarray):
        if box.dtype == np.bool_:
            raise TypeError("box must contain real numbers, not bool.")
        if box.ndim != 1 or box.shape[0] != 3:
            raise ValueError(f"box must have length 3, got shape {box.shape}.")
        vals = [float(box[0]), float(box[1]), float(box[2])]
    else:
        if len(box) != 3:
            raise ValueError(f"box must have length 3, got {len(box)}.")
        for idx in range(3):
            _reject_bool(box[idx], f"box[{idx}]")
        vals = [float(box[0]), float(box[1]), float(box[2])]
    for idx, length in enumerate(vals):
        if not math.isfinite(length) or length <= 0.0:
            raise ValueError(f"box[{idx}] must be finite and > 0, got {length!r}.")
    return (vals[0], vals[1], vals[2])


def _validate_positions_2d(positions: ArrayLike) -> np.ndarray:
    if isinstance(positions, (bool, np.bool_, str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"positions must be a numeric array, not {type(positions).__name__}.")
    raw = np.asarray(positions)
    if raw.dtype == np.bool_:
        raise TypeError("positions must contain real numbers, not bool.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("positions must contain only finite numbers.")
    return np.ascontiguousarray(arr)


def _validate_positions_2d_or_3d(positions: ArrayLike) -> np.ndarray:
    if isinstance(positions, (bool, np.bool_, str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"positions must be a numeric array, not {type(positions).__name__}.")
    raw = np.asarray(positions)
    if raw.dtype == np.bool_:
        raise TypeError("positions must contain real numbers, not bool.")
    arr = np.asarray(raw, dtype=np.float64)
    if arr.ndim == 2:
        if arr.shape[1] != 3:
            raise ValueError(f"positions must have shape (N, 3) or (F, N, 3), got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("positions must contain only finite numbers.")
        return np.ascontiguousarray(arr[None, :, :])
    if arr.ndim == 3:
        if arr.shape[0] < 1 or arr.shape[2] != 3:
            raise ValueError(f"positions must have shape (N, 3) or (F, N, 3), got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("positions must contain only finite numbers.")
        return np.ascontiguousarray(arr)
    raise ValueError(f"positions must have shape (N, 3) or (F, N, 3), got {arr.shape}.")


def _validate_str_seq(seq: Sequence[str], expected_len: int, field: str) -> list[str]:
    if isinstance(seq, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{field} must be a sequence of strings, not {type(seq).__name__}.")
    out: list[str] = []
    for item in seq:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{field} entries must be non-empty strings, got {item!r}.")
        out.append(item.strip())
    if len(out) != expected_len:
        raise ValueError(f"{field} length {len(out)} != expected {expected_len}.")
    return out


def _validate_int_seq(seq: Sequence[int], expected_len: int, field: str) -> list[int]:
    if isinstance(seq, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{field} must be a sequence of integers, not {type(seq).__name__}.")
    out: list[int] = []
    for item in seq:
        _reject_bool(item, field)
        out.append(int(operator.index(item)))
    if len(out) != expected_len:
        raise ValueError(f"{field} length {len(out)} != expected {expected_len}.")
    return out


def _infer_element_from_name(name: str) -> str:
    cleaned = name.strip()
    letters = "".join(ch for ch in cleaned if ch.isalpha())
    if not letters:
        return "X"
    if len(letters) >= 2:
        cand2 = letters[0].upper() + letters[1].lower()
        if cand2 in _TWO_CHAR_ELEMENTS:
            return cand2
    return letters[0].upper()


def _parse_lattice(comment_line: str) -> tuple[float, float, float] | None:
    match = _LATTICE_RE.search(comment_line)
    if match is None:
        return None
    tokens = match.group(1).split()
    if len(tokens) != 9:
        raise ValueError(f"Extended XYZ Lattice must contain 9 floats, got {len(tokens)}.")
    vals = [float(t) for t in tokens]
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("Extended XYZ Lattice contains non-finite values.")
    lx, ly, lz = vals[0], vals[4], vals[8]
    if lx <= 0.0 or ly <= 0.0 or lz <= 0.0:
        raise ValueError(f"Lattice diagonal entries must be > 0, got {(lx, ly, lz)}.")
    off_diag = (vals[1], vals[2], vals[3], vals[5], vals[6], vals[7])
    tol = 1e-6 * max(lx, ly, lz)
    if any(abs(v) > tol for v in off_diag):
        raise ValueError("Only orthorhombic Lattice vectors are supported.")
    return (lx * _ANGSTROM_TO_NM, ly * _ANGSTROM_TO_NM, lz * _ANGSTROM_TO_NM)


def write_xyz(
    path: str | Path,
    positions: ArrayLike,
    elements: Sequence[str] | None = None,
    box: Sequence[float] | np.ndarray | None = None,
    comment: str = "",
    append: bool = False,
) -> None:
    """Write single- or multi-frame extended XYZ file (converting nm -> Angstroms)."""
    if not isinstance(append, (bool, np.bool_)):
        raise TypeError("append must be a boolean.")
    if not isinstance(comment, str):
        raise TypeError("comment must be a string.")

    frames = _validate_positions_2d_or_3d(positions)
    n_atoms = int(frames.shape[1])
    if elements is None:
        elems = ["X"] * n_atoms
    else:
        elems = _validate_str_seq(elements, n_atoms, "elements")

    clean_comment = " ".join(comment.splitlines()).strip()
    if box is not None:
        lx, ly, lz = _validate_box(box)
        lx_a = lx * _NM_TO_ANGSTROM
        ly_a = ly * _NM_TO_ANGSTROM
        lz_a = lz * _NM_TO_ANGSTROM
        header = (
            f'Lattice="{lx_a:.8f} 0.0 0.0 0.0 {ly_a:.8f} 0.0 0.0 0.0 {lz_a:.8f}" '
            "Properties=species:S:1:pos:R:3"
        )
        if clean_comment:
            header = f"{header} {clean_comment}"
    else:
        header = clean_comment

    mode = "a" if append else "w"
    with Path(path).open(mode, encoding="utf-8") as fh:
        for frame in frames:
            coords_a = frame * _NM_TO_ANGSTROM
            fh.write(f"{n_atoms}\n")
            fh.write(f"{header}\n")
            fh.writelines(
                f"{sym} {xyz[0]:.8f} {xyz[1]:.8f} {xyz[2]:.8f}\n"
                for sym, xyz in zip(elems, coords_a, strict=True)
            )


def _parse_xyz_comment_metadata(
    comments: Sequence[str],
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Extract optional `(steps, times_ps, potential_energies)` arrays from XYZ comment lines."""
    step_vals: list[int | None] = []
    time_vals: list[float | None] = []
    epot_vals: list[float | None] = []

    for comment in comments:
        s_val: int | None = None
        m_step = _XYZ_STEP_RE.search(comment)
        if m_step is not None:
            try:
                s_val = int(m_step.group(1))
            except ValueError:
                s_val = None
        step_vals.append(s_val)

        t_val: float | None = None
        m_time = _XYZ_TIME_PS_RE.search(comment)
        if m_time is not None:
            try:
                parsed_t = float(m_time.group(1))
                if math.isfinite(parsed_t):
                    t_val = parsed_t
            except ValueError:
                t_val = None
        time_vals.append(t_val)

        e_val: float | None = None
        m_epot = _XYZ_E_POT_RE.search(comment)
        if m_epot is not None:
            try:
                parsed_e = float(m_epot.group(1))
                if math.isfinite(parsed_e):
                    e_val = parsed_e
            except ValueError:
                e_val = None
        epot_vals.append(e_val)

    steps = (
        np.array(step_vals, dtype=np.int64)
        if step_vals and all(v is not None for v in step_vals)
        else None
    )
    times_ps = (
        np.array([np.nan if v is None else v for v in time_vals], dtype=np.float64)
        if any(v is not None for v in time_vals)
        else None
    )
    potential_energies = (
        np.array([np.nan if v is None else v for v in epot_vals], dtype=np.float64)
        if any(v is not None for v in epot_vals)
        else None
    )
    return steps, times_ps, potential_energies


def _read_xyz_with_comments(
    path: str | Path,
) -> tuple[np.ndarray, list[str], tuple[float, float, float] | None, list[str]]:
    """Read single- or multi-frame XYZ as `(F, N, 3)` positions (nm), elements, box, and comments."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    n_lines = len(lines)
    idx = 0
    frames: list[np.ndarray] = []
    comments: list[str] = []
    elements_ref: list[str] | None = None
    box_ref: tuple[float, float, float] | None = None

    while idx < n_lines:
        if not lines[idx].strip():
            idx += 1
            continue
        try:
            n_atoms = int(lines[idx].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid XYZ atom count at line {idx + 1}: {lines[idx]!r}."
            ) from exc
        if n_atoms < 0:
            raise ValueError(f"Negative XYZ atom count {n_atoms} at line {idx + 1}.")
        idx += 1
        if idx >= n_lines:
            raise ValueError("Truncated XYZ frame: missing comment line.")
        comment_line = lines[idx]
        idx += 1
        if idx + n_atoms > n_lines:
            raise ValueError(
                f"Truncated XYZ frame: expected {n_atoms} atom lines, "
                f"only {n_lines - idx} remaining."
            )

        frame_box = _parse_lattice(comment_line)
        if not frames:
            box_ref = frame_box

        frame_elems: list[str] = []
        coords = np.empty((n_atoms, 3), dtype=np.float64)
        for a in range(n_atoms):
            parts = lines[idx + a].split()
            if len(parts) < 4:
                raise ValueError(
                    f"Malformed XYZ atom line {idx + a + 1}: {lines[idx + a]!r}."
                )
            frame_elems.append(parts[0])
            try:
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            except ValueError as exc:
                raise ValueError(
                    f"Non-numeric XYZ coordinates at line {idx + a + 1}: {lines[idx + a]!r}."
                ) from exc
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"Non-finite XYZ coordinates at line {idx + a + 1}.")
            coords[a, 0] = x * _ANGSTROM_TO_NM
            coords[a, 1] = y * _ANGSTROM_TO_NM
            coords[a, 2] = z * _ANGSTROM_TO_NM
        idx += n_atoms

        if elements_ref is None:
            elements_ref = frame_elems
        elif len(frame_elems) != len(elements_ref):
            raise ValueError(
                f"Inconsistent atom count across XYZ frames: "
                f"expected {len(elements_ref)}, got {len(frame_elems)}."
            )
        frames.append(coords)
        comments.append(comment_line)

    if not frames or elements_ref is None:
        raise ValueError(f"No XYZ frames found in {path}.")

    return (
        np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.float64),
        elements_ref,
        box_ref,
        comments,
    )


def read_xyz(
    path: str | Path,
) -> tuple[np.ndarray, list[str], tuple[float, float, float] | None]:
    """Read single- or multi-frame XYZ/extended-XYZ file (converting Angstroms -> nm).

    Returns `(positions, elements, box)` where `positions` has shape `(N, 3)` for a
    single-frame file or `(F, N, 3)` for a multi-frame file.
    """
    frames, elements_ref, box_ref, _ = _read_xyz_with_comments(path)
    if frames.shape[0] == 1:
        return np.ascontiguousarray(frames[0], dtype=np.float64), elements_ref, box_ref
    return frames, elements_ref, box_ref


def _normalize_residues(
    residues: Sequence[str | tuple[str, int] | tuple[str, int, str]] | None,
    n_atoms: int,
) -> list[tuple[str, int, str]]:
    if residues is None:
        return [("UNK", 1, "A")] * n_atoms
    if isinstance(residues, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"residues must be a sequence, not {type(residues).__name__}.")
    if len(residues) != n_atoms:
        raise ValueError(f"residues length {len(residues)} != n_atoms {n_atoms}.")
    out: list[tuple[str, int, str]] = []
    for item in residues:
        if isinstance(item, str):
            resname = item.strip() or "UNK"
            out.append((resname[:3], 1, "A"))
        elif isinstance(item, Sequence) and not isinstance(item, (bytes, bytearray)):
            if len(item) == 2:
                resname_raw, resseq_raw = item
                chain_raw = "A"
            elif len(item) == 3:
                resname_raw, resseq_raw, chain_raw = item
            else:
                raise ValueError(
                    f"residue tuple must have length 2 or 3, got {len(item)}."
                )
            if not isinstance(resname_raw, str) or not isinstance(chain_raw, str):
                raise TypeError("residue name and chain must be strings.")
            _reject_bool(resseq_raw, "residue sequence number")
            resseq = int(operator.index(resseq_raw))
            chain = (chain_raw.strip() or "A")[0]
            out.append(((resname_raw.strip() or "UNK")[:3], resseq, chain))
        else:
            raise TypeError(f"Unsupported residue entry type: {type(item).__name__}.")
    return out


def _format_pdb_atom_name(name: str, element: str) -> str:
    clean = name.strip()[:4]
    if len(clean) < 4 and len(element.strip()) == 1:
        return f" {clean:<3s}"
    return f"{clean:<4s}"


def write_pdb(
    path: str | Path,
    positions: ArrayLike,
    names: Sequence[str] | None = None,
    elements: Sequence[str] | None = None,
    residues: Sequence[str | tuple[str, int] | tuple[str, int, str]] | None = None,
    box: Sequence[float] | np.ndarray | None = None,
    model: int | None = None,
    append: bool = False,
    *,
    residue_names: Sequence[str] | None = None,
    residue_ids: Sequence[int] | None = None,
    chain_ids: Sequence[str] | None = None,
) -> None:
    """Write standard PDB v3.3 records (converting nm -> Angstroms, optional CRYST1/MODEL)."""
    if not isinstance(append, (bool, np.bool_)):
        raise TypeError("append must be a boolean.")

    pos = _validate_positions_2d(positions)
    n_atoms = int(pos.shape[0])

    if model is not None:
        _reject_bool(model, "model")
        model_idx: int | None = int(operator.index(model))
        if model_idx < 1:
            raise ValueError(f"model must be >= 1, got {model_idx}.")
    else:
        model_idx = None

    if names is None and elements is None:
        atom_names = ["X"] * n_atoms
        atom_elems = ["X"] * n_atoms
    elif names is None:
        assert elements is not None
        atom_elems = _validate_str_seq(elements, n_atoms, "elements")
        atom_names = list(atom_elems)
    elif elements is None:
        atom_names = _validate_str_seq(names, n_atoms, "names")
        atom_elems = [_infer_element_from_name(n) for n in atom_names]
    else:
        atom_names = _validate_str_seq(names, n_atoms, "names")
        atom_elems = _validate_str_seq(elements, n_atoms, "elements")

    has_split_res = any(x is not None for x in (residue_names, residue_ids, chain_ids))
    if residues is not None and has_split_res:
        raise ValueError(
            "Specify either `residues` or (`residue_names`/`residue_ids`/`chain_ids`), not both."
        )
    if has_split_res:
        r_names = (
            _validate_str_seq(residue_names, n_atoms, "residue_names")
            if residue_names is not None
            else ["UNK"] * n_atoms
        )
        r_ids = (
            _validate_int_seq(residue_ids, n_atoms, "residue_ids")
            if residue_ids is not None
            else [1] * n_atoms
        )
        c_ids = (
            _validate_str_seq(chain_ids, n_atoms, "chain_ids")
            if chain_ids is not None
            else ["A"] * n_atoms
        )
        res_list = [
            (rn[:3], rid, cid[0])
            for rn, rid, cid in zip(r_names, r_ids, c_ids, strict=True)
        ]
    else:
        res_list = _normalize_residues(residues, n_atoms)
    box_nm = _validate_box(box) if box is not None else None
    coords_a = pos * _NM_TO_ANGSTROM

    mode = "a" if append else "w"
    with Path(path).open(mode, encoding="utf-8") as fh:
        # In multi-model PDB trajectories, CRYST1 belongs once in the header before MODEL 1.
        if box_nm is not None and not (append and model_idx is not None and model_idx > 1):
            lx_a = box_nm[0] * _NM_TO_ANGSTROM
            ly_a = box_nm[1] * _NM_TO_ANGSTROM
            lz_a = box_nm[2] * _NM_TO_ANGSTROM
            fh.write(
                f"CRYST1{lx_a:9.3f}{ly_a:9.3f}{lz_a:9.3f}"
                f"{90.0:7.2f}{90.0:7.2f}{90.0:7.2f} P 1           1\n"
            )
        if model_idx is not None:
            fh.write(f"MODEL     {model_idx:4d}\n")
        for idx in range(n_atoms):
            serial = (idx % 99999) + 1
            resname, resseq, chain = res_list[idx]
            resseq_fmt = ((resseq - 1) % 9999) + 1
            elem_col = atom_elems[idx][:2]
            name_col = _format_pdb_atom_name(atom_names[idx], elem_col)
            x, y, z = coords_a[idx]
            fh.write(
                f"ATOM  {serial:5d} {name_col:4s} {resname:>3s} {chain:1s}{resseq_fmt:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}          {elem_col:>2s}  \n"
            )
        if model_idx is not None:
            fh.write("ENDMDL\n")
        else:
            fh.write("END\n")


def _classify_water_atom(name: str, element: str) -> str:
    if element:
        sym = element.strip().upper()
        if sym == "O":
            return "O"
        if sym == "H":
            return "H"
        raise ValueError(f"Non-water element {element!r} in water PDB.")
    cleaned = name.strip().upper()
    if cleaned.startswith("O"):
        return "O"
    if cleaned.startswith("H") or (len(cleaned) >= 2 and cleaned[0].isdigit() and cleaned[1] == "H"):
        return "H"
    raise ValueError(f"Unable to classify atom {name!r} as O or H in water PDB.")


def _parse_cryst1(line: str, line_no: int) -> tuple[float, float, float]:
    try:
        a = float(line[6:15])
        b = float(line[15:24])
        c = float(line[24:33])
    except ValueError as exc:
        raise ValueError(f"Malformed CRYST1 record at line {line_no}.") from exc
    if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c)):
        raise ValueError(f"Non-finite CRYST1 lengths at line {line_no}.")
    if a <= 0.0 or b <= 0.0 or c <= 0.0:
        raise ValueError(f"CRYST1 box lengths must be > 0 at line {line_no}.")
    if len(line) >= 54 and line[33:54].strip():
        try:
            alpha = float(line[33:40])
            beta = float(line[40:47])
            gamma = float(line[47:54])
        except ValueError as exc:
            raise ValueError(f"Malformed CRYST1 angles at line {line_no}.") from exc
        if max(abs(alpha - 90.0), abs(beta - 90.0), abs(gamma - 90.0)) > 1e-2:
            raise ValueError(
                f"Only orthorhombic CRYST1 cells (90 deg) are supported, "
                f"got ({alpha}, {beta}, {gamma})."
            )
    return (a * _ANGSTROM_TO_NM, b * _ANGSTROM_TO_NM, c * _ANGSTROM_TO_NM)


def _reorder_water_frame(
    kinds: list[str],
    coords: list[tuple[float, float, float]],
    path: str | Path,
) -> np.ndarray:
    n_atoms = len(coords)
    if n_atoms == 0 or n_atoms % 3 != 0:
        raise ValueError(
            f"Water PDB must contain 3*M atoms (M >= 1), got {n_atoms} atoms in {path}."
        )
    pos = np.empty((n_atoms, 3), dtype=np.float64)
    n_mol = n_atoms // 3
    for m in range(n_mol):
        base = 3 * m
        mol_kinds = kinds[base : base + 3]
        o_offsets = [k for k, sym in enumerate(mol_kinds) if sym == "O"]
        h_offsets = [k for k, sym in enumerate(mol_kinds) if sym == "H"]
        if len(o_offsets) != 1 or len(h_offsets) != 2:
            raise ValueError(
                f"Water molecule {m} must contain 1 O and 2 H atoms, got {mol_kinds}."
            )
        pos[base] = coords[base + o_offsets[0]]
        pos[base + 1] = coords[base + h_offsets[0]]
        pos[base + 2] = coords[base + h_offsets[1]]
    return np.ascontiguousarray(pos, dtype=np.float64)


def read_pdb_water(
    path: str | Path,
    *,
    all_frames: bool = False,
) -> tuple[np.ndarray, tuple[float, float, float] | None]:
    """Read O-H-H water coordinates (nm) and optional orthorhombic CRYST1 box (nm) from PDB.

    By default (`all_frames=False`), reads only the first MODEL (or the entire single-model
    file) and returns positions of shape `(N, 3)`. Pass `all_frames=True` to load every
    MODEL in a multi-model PDB trajectory as shape `(F, N, 3)`.
    """
    if not isinstance(all_frames, (bool, np.bool_)):
        raise TypeError("all_frames must be a boolean.")

    lines = Path(path).read_text(encoding="utf-8").splitlines()
    box_nm: tuple[float, float, float] | None = None
    frames: list[np.ndarray] = []
    kinds: list[str] = []
    coords: list[tuple[float, float, float]] = []

    for line_no, line in enumerate(lines, start=1):
        rec = line[:6]
        if rec == "CRYST1":
            box_nm = _parse_cryst1(line, line_no)
        elif rec in ("ATOM  ", "HETATM"):
            if len(line) < 54:
                raise ValueError(f"Truncated {rec.strip()} record at line {line_no}.")
            atom_name = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else ""
            kind = _classify_water_atom(atom_name, elem)
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError as exc:
                raise ValueError(f"Malformed PDB coordinates at line {line_no}.") from exc
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"Non-finite PDB coordinates at line {line_no}.")
            kinds.append(kind)
            coords.append((x * _ANGSTROM_TO_NM, y * _ANGSTROM_TO_NM, z * _ANGSTROM_TO_NM))
        elif rec.startswith("ENDMDL") and coords:
            frames.append(_reorder_water_frame(kinds, coords, path))
            kinds = []
            coords = []
            if not all_frames:
                break

    if coords:
        frames.append(_reorder_water_frame(kinds, coords, path))

    if not frames:
        raise ValueError(f"Water PDB must contain 3*M atoms (M >= 1), got 0 atoms in {path}.")

    if not all_frames:
        return frames[0], box_nm

    n_ref = frames[0].shape[0]
    for f_idx, frame in enumerate(frames[1:], start=1):
        if frame.shape[0] != n_ref:
            raise ValueError(
                f"Inconsistent atom count in PDB frame {f_idx}: expected {n_ref}, got {frame.shape[0]}."
            )
    return np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.float64), box_nm


def read_pdb_trajectory(
    path: str | Path,
) -> tuple[np.ndarray, list[str], tuple[float, float, float] | None]:
    """Read single- or multi-model PDB coordinates as `(F, N, 3)` (nm), elements, and CRYST1 box."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    box_nm: tuple[float, float, float] | None = None
    frames: list[np.ndarray] = []
    elements_ref: list[str] | None = None
    frame_elems: list[str] = []
    frame_coords: list[tuple[float, float, float]] = []

    def _commit_frame() -> None:
        nonlocal elements_ref, frame_elems, frame_coords
        if not frame_coords:
            return
        if elements_ref is None:
            elements_ref = list(frame_elems)
        elif len(frame_coords) != len(elements_ref):
            raise ValueError(
                f"Inconsistent atom count across PDB frames: "
                f"expected {len(elements_ref)}, got {len(frame_coords)}."
            )
        frames.append(np.asarray(frame_coords, dtype=np.float64))
        frame_elems = []
        frame_coords = []

    for line_no, line in enumerate(lines, start=1):
        rec = line[:6]
        if rec == "CRYST1":
            box_nm = _parse_cryst1(line, line_no)
        elif rec in ("ATOM  ", "HETATM"):
            if len(line) < 54:
                raise ValueError(f"Truncated {rec.strip()} record at line {line_no}.")
            atom_name = line[12:16].strip()
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                elem = _infer_element_from_name(atom_name)
            try:
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
            except ValueError as exc:
                raise ValueError(f"Malformed PDB coordinates at line {line_no}.") from exc
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError(f"Non-finite PDB coordinates at line {line_no}.")
            frame_elems.append(elem)
            frame_coords.append((x * _ANGSTROM_TO_NM, y * _ANGSTROM_TO_NM, z * _ANGSTROM_TO_NM))
        elif rec.startswith("ENDMDL"):
            _commit_frame()

    _commit_frame()

    if not frames or elements_ref is None:
        raise ValueError(f"No PDB frames found in {path}.")

    return np.ascontiguousarray(np.stack(frames, axis=0), dtype=np.float64), elements_ref, box_nm


__all__ = [
    "read_pdb_trajectory",
    "read_pdb_water",
    "read_xyz",
    "write_pdb",
    "write_xyz",
]
