"""AMBER / OpenMM biomolecular force-field CUDA kernels and `wp.Tape` autodiff."""

import math
import operator
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Self

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

from atoms.pbc import (
    BoxLike,
    DTypeLike,
    ensure_no_bool,
    get_pbc_kernels,
    infer_wp_array_dtype,
    resolve_dtype,
    validate_box,
    validate_positions_array,
    validate_wp_array,
)

COULOMB_CONST = 138.935457644381984
DEFAULT_LJ14_SCALE = 0.5
DEFAULT_COULOMB14_SCALE = 1.0 / 1.2
AMBER_TERM_NAMES = ("bond", "angle", "dihedral", "lj", "coulomb", "lj14", "coulomb14")

_PI = 3.141592653589793


@dataclass(frozen=True)
class AmberResult:
    """Result of a single-system AMBER energy and force evaluation."""

    energy: float
    terms: dict[str, float]
    forces: np.ndarray

    def __repr__(self) -> str:
        return (
            f"AmberResult(energy={self.energy:.6g}, terms={list(self.terms)}, "
            f"forces=array(shape={self.forces.shape}, dtype={self.forces.dtype}))"
        )


@dataclass(frozen=True)
class BatchedAmberResult:
    """Result of a batched AMBER energy and force evaluation across `B` systems."""

    energies: np.ndarray
    terms: dict[str, np.ndarray]
    forces: np.ndarray

    def __repr__(self) -> str:
        batch_size = int(self.energies.shape[0])
        n_atoms = int(self.forces.shape[1]) if self.forces.ndim == 3 else 0
        return (
            f"BatchedAmberResult(batch_size={batch_size}, n_atoms={n_atoms}, "
            f"terms={list(self.terms)}, dtype={self.energies.dtype})"
        )


def _to_index(value: int) -> int:
    if isinstance(value, (bool, np.bool_)):
        raise TypeError("boolean cannot be used as an integer index")
    return int(operator.index(value))


def _unpack_entry(entry: Sequence[Any], expected_len: int, field: str) -> tuple[Any, ...]:
    if isinstance(entry, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{field} entries must be numeric sequences, not {type(entry).__name__}.")
    seq = tuple(entry)
    if len(seq) != expected_len:
        raise ValueError(f"{field} entries must have length {expected_len}, got {len(seq)}.")
    return seq


def _validate_nonneg_scalar(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {val!r}.")
    return f


def _validate_finite_scalar(val: float, name: str) -> float:
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a real number, not bool.")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    return f


def _validate_atom_index(idx: int, n_atoms: int, field: str) -> int:
    i = _to_index(idx)
    if i < 0 or i >= n_atoms:
        raise ValueError(f"{field} atom index {i} out of bounds for {n_atoms} atoms.")
    return i


def _validate_rc(rc: float | None) -> tuple[int, float]:
    if rc is None:
        return 0, 1.0
    if isinstance(rc, (bool, np.bool_)):
        raise TypeError("rc must be a real number, not bool.")
    rc_f = float(rc)
    if not math.isfinite(rc_f) or rc_f <= 0.0:
        raise ValueError(f"rc must be finite and > 0, got {rc!r}.")
    return 1, rc_f


def _validate_box_params(
    box: BoxLike | None,
) -> tuple[int, float, float, float, float, float, float]:
    if box is None:
        return 0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0
    lx, ly, lz = validate_box(box)
    return 1, lx, ly, lz, 1.0 / lx, 1.0 / ly, 1.0 / lz


class AmberSystem:
    """Validated single-system AMBER topology matching `atoms-oracle` semantics."""

    def __init__(
        self,
        charges: Sequence[float] | np.ndarray,
        sigmas: Sequence[float] | np.ndarray,
        epsilons: Sequence[float] | np.ndarray,
        bonds: Sequence[Sequence[float]] = (),
        angles: Sequence[Sequence[float]] = (),
        dihedrals: Sequence[Sequence[float]] = (),
        exclusions: Sequence[Sequence[int]] = (),
        pairs14: Sequence[Sequence[int]] = (),
        *,
        coulomb_const: float = COULOMB_CONST,
        lj14_scale: float = DEFAULT_LJ14_SCALE,
        coulomb14_scale: float = DEFAULT_COULOMB14_SCALE,
    ) -> None:
        self.coulomb_const = _validate_nonneg_scalar(coulomb_const, "coulomb_const")
        self.lj14_scale = _validate_nonneg_scalar(lj14_scale, "lj14_scale")
        self.coulomb14_scale = _validate_nonneg_scalar(coulomb14_scale, "coulomb14_scale")

        ensure_no_bool(charges, "charges")
        ensure_no_bool(sigmas, "sigmas")
        ensure_no_bool(epsilons, "epsilons")
        q_raw = np.asarray(charges)
        s_raw = np.asarray(sigmas)
        e_raw = np.asarray(epsilons)
        if q_raw.dtype == np.bool_ or s_raw.dtype == np.bool_ or e_raw.dtype == np.bool_:
            raise TypeError("charges, sigmas, and epsilons must contain real numbers, not bool.")
        q_arr = np.asarray(q_raw, dtype=np.float64)
        s_arr = np.asarray(s_raw, dtype=np.float64)
        e_arr = np.asarray(e_raw, dtype=np.float64)
        if q_arr.ndim != 1 or s_arr.ndim != 1 or e_arr.ndim != 1:
            raise ValueError("charges, sigmas, and epsilons must be 1D sequences.")
        n_atoms = int(q_arr.shape[0])
        if s_arr.shape[0] != n_atoms or e_arr.shape[0] != n_atoms:
            raise ValueError(
                f"charges ({n_atoms}), sigmas ({s_arr.shape[0]}), and "
                f"epsilons ({e_arr.shape[0]}) must have equal length."
            )
        if not (np.all(np.isfinite(q_arr)) and np.all(np.isfinite(s_arr)) and np.all(np.isfinite(e_arr))):
            raise ValueError("charges, sigmas, and epsilons must contain only finite numbers.")
        if np.any(s_arr < 0.0):
            raise ValueError("sigmas must be non-negative.")
        if np.any(e_arr < 0.0):
            raise ValueError("epsilons must be non-negative.")

        self.n_atoms = n_atoms
        self.charges = np.ascontiguousarray(q_arr)
        self.sigmas = np.ascontiguousarray(s_arr)
        self.epsilons = np.ascontiguousarray(e_arr)

        norm_bonds: list[tuple[int, int, float, float]] = []
        for entry in bonds:
            i_raw, j_raw, r0_raw, k_raw = _unpack_entry(entry, 4, "bonds")
            i = _validate_atom_index(i_raw, n_atoms, "bonds")
            j = _validate_atom_index(j_raw, n_atoms, "bonds")
            r0 = _validate_finite_scalar(r0_raw, "bonds.r0")
            k = _validate_finite_scalar(k_raw, "bonds.k")
            norm_bonds.append((i, j, r0, k))
        self.bonds = tuple(norm_bonds)

        norm_angles: list[tuple[int, int, int, float, float]] = []
        for entry in angles:
            i_raw, j_raw, k_raw, t0_raw, kt_raw = _unpack_entry(entry, 5, "angles")
            i = _validate_atom_index(i_raw, n_atoms, "angles")
            j = _validate_atom_index(j_raw, n_atoms, "angles")
            k = _validate_atom_index(k_raw, n_atoms, "angles")
            t0 = _validate_finite_scalar(t0_raw, "angles.theta0")
            kt = _validate_finite_scalar(kt_raw, "angles.k_theta")
            norm_angles.append((i, j, k, t0, kt))
        self.angles = tuple(norm_angles)

        norm_dihedrals: list[tuple[int, int, int, int, int, float, float]] = []
        for entry in dihedrals:
            i_raw, j_raw, k_raw, l_raw, n_raw, ph_raw, kp_raw = _unpack_entry(
                entry, 7, "dihedrals"
            )
            i = _validate_atom_index(i_raw, n_atoms, "dihedrals")
            j = _validate_atom_index(j_raw, n_atoms, "dihedrals")
            k = _validate_atom_index(k_raw, n_atoms, "dihedrals")
            l_idx = _validate_atom_index(l_raw, n_atoms, "dihedrals")
            n_mult = _to_index(n_raw)
            if n_mult < 0:
                raise ValueError(f"dihedrals multiplicity n must be >= 0, got {n_mult}.")
            phase = _validate_finite_scalar(ph_raw, "dihedrals.phase")
            k_phi = _validate_finite_scalar(kp_raw, "dihedrals.k_phi")
            norm_dihedrals.append((i, j, k, l_idx, n_mult, phase, k_phi))
        self.dihedrals = tuple(norm_dihedrals)

        # Normalize unordered pairs and enforce exclusion precedence over 1-4 pairs.
        excl_set: set[tuple[int, int]] = set()
        for entry in exclusions:
            a_raw, b_raw = _unpack_entry(entry, 2, "exclusions")
            a = _validate_atom_index(a_raw, n_atoms, "exclusions")
            b = _validate_atom_index(b_raw, n_atoms, "exclusions")
            if a != b:
                excl_set.add((a, b) if a < b else (b, a))
        self.exclusions = tuple(sorted(excl_set))

        pair14_set: set[tuple[int, int]] = set()
        for entry in pairs14:
            a_raw, b_raw = _unpack_entry(entry, 2, "pairs14")
            a = _validate_atom_index(a_raw, n_atoms, "pairs14")
            b = _validate_atom_index(b_raw, n_atoms, "pairs14")
            if a != b:
                p = (a, b) if a < b else (b, a)
                if p not in excl_set:
                    pair14_set.add(p)
        self.pairs14 = tuple(sorted(pair14_set))

        # Prebuild flat host arrays and symmetric CSR skip list for fast buffer upload.
        self.bond_i = np.array([b[0] for b in norm_bonds], dtype=np.int32)
        self.bond_j = np.array([b[1] for b in norm_bonds], dtype=np.int32)
        self.bond_r0 = np.array([b[2] for b in norm_bonds], dtype=np.float64)
        self.bond_k = np.array([b[3] for b in norm_bonds], dtype=np.float64)

        self.angle_i = np.array([a[0] for a in norm_angles], dtype=np.int32)
        self.angle_j = np.array([a[1] for a in norm_angles], dtype=np.int32)
        self.angle_k = np.array([a[2] for a in norm_angles], dtype=np.int32)
        self.angle_theta0 = np.array([a[3] for a in norm_angles], dtype=np.float64)
        self.angle_k_theta = np.array([a[4] for a in norm_angles], dtype=np.float64)

        self.dihedral_i = np.array([d[0] for d in norm_dihedrals], dtype=np.int32)
        self.dihedral_j = np.array([d[1] for d in norm_dihedrals], dtype=np.int32)
        self.dihedral_k = np.array([d[2] for d in norm_dihedrals], dtype=np.int32)
        self.dihedral_l = np.array([d[3] for d in norm_dihedrals], dtype=np.int32)
        self.dihedral_n = np.array([d[4] for d in norm_dihedrals], dtype=np.int32)
        self.dihedral_phase = np.array([d[5] for d in norm_dihedrals], dtype=np.float64)
        self.dihedral_k_phi = np.array([d[6] for d in norm_dihedrals], dtype=np.float64)

        self.pair14_i = np.array([p[0] for p in self.pairs14], dtype=np.int32)
        self.pair14_j = np.array([p[1] for p in self.pairs14], dtype=np.int32)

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
        self.skip_starts = skip_starts
        self.skip_ends = skip_ends
        self.skip_neighbors = np.array(skip_flat, dtype=np.int32)

    def __repr__(self) -> str:
        return (
            f"AmberSystem(n_atoms={self.n_atoms}, bonds={len(self.bonds)}, "
            f"angles={len(self.angles)}, dihedrals={len(self.dihedrals)}, "
            f"exclusions={len(self.exclusions)}, pairs14={len(self.pairs14)})"
        )


def _build_force_csr(
    n_atoms: int,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    angle_i: np.ndarray,
    angle_j: np.ndarray,
    angle_k: np.ndarray,
    dih_i: np.ndarray,
    dih_j: np.ndarray,
    dih_k: np.ndarray,
    dih_l: np.ndarray,
    p14_i: np.ndarray,
    p14_j: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int, int, int]:
    """Build per-atom CSR incidence over per-term force slots for deterministic f64 gather."""
    n_bonds = int(bond_i.size)
    n_angles = int(angle_i.size)
    n_dih = int(dih_i.size)
    n_p14 = int(p14_i.size)

    angle_slot_offset = 2 * n_bonds
    dihedral_slot_offset = angle_slot_offset + 3 * n_angles
    pair14_slot_offset = dihedral_slot_offset + 4 * n_dih
    n_force_slots = pair14_slot_offset + 2 * n_p14

    if n_atoms == 0 or n_force_slots == 0:
        return (
            np.zeros(n_atoms, dtype=np.int32),
            np.zeros(n_atoms, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            n_force_slots,
            angle_slot_offset,
            dihedral_slot_offset,
            pair14_slot_offset,
        )

    parts: list[np.ndarray] = []
    if n_bonds > 0:
        b_atoms = np.empty(2 * n_bonds, dtype=np.int32)
        b_atoms[0::2] = bond_i
        b_atoms[1::2] = bond_j
        parts.append(b_atoms)
    if n_angles > 0:
        a_atoms = np.empty(3 * n_angles, dtype=np.int32)
        a_atoms[0::3] = angle_i
        a_atoms[1::3] = angle_j
        a_atoms[2::3] = angle_k
        parts.append(a_atoms)
    if n_dih > 0:
        d_atoms = np.empty(4 * n_dih, dtype=np.int32)
        d_atoms[0::4] = dih_i
        d_atoms[1::4] = dih_j
        d_atoms[2::4] = dih_k
        d_atoms[3::4] = dih_l
        parts.append(d_atoms)
    if n_p14 > 0:
        p_atoms = np.empty(2 * n_p14, dtype=np.int32)
        p_atoms[0::2] = p14_i
        p_atoms[1::2] = p14_j
        parts.append(p_atoms)

    all_atoms = np.concatenate(parts)
    # Stable argsort groups slots by atom in fixed (term_type, term_idx, local_atom) order.
    csr_slots = np.argsort(all_atoms, kind="stable").astype(np.int32, copy=False)
    counts = np.bincount(all_atoms, minlength=n_atoms).astype(np.int32, copy=False)
    csr_ends = np.cumsum(counts, dtype=np.int32)
    csr_starts = csr_ends - counts
    return (
        csr_starts,
        csr_ends,
        csr_slots,
        n_force_slots,
        angle_slot_offset,
        dihedral_slot_offset,
        pair14_slot_offset,
    )


def _build_det_f64_kwargs(
    *,
    n_atoms: int,
    bond_i: np.ndarray,
    bond_j: np.ndarray,
    angle_i: np.ndarray,
    angle_j: np.ndarray,
    angle_k: np.ndarray,
    dih_i: np.ndarray,
    dih_j: np.ndarray,
    dih_k: np.ndarray,
    dih_l: np.ndarray,
    p14_i: np.ndarray,
    p14_j: np.ndarray,
    sys_bond_starts: np.ndarray,
    sys_bond_ends: np.ndarray,
    sys_angle_starts: np.ndarray,
    sys_angle_ends: np.ndarray,
    sys_dihedral_starts: np.ndarray,
    sys_dihedral_ends: np.ndarray,
    sys_pair14_starts: np.ndarray,
    sys_pair14_ends: np.ndarray,
    scalar_t: Any,
    vec_t: Any,
    device: str,
) -> dict[str, Any]:
    """Allocate CSR gather and per-term energy scratch arrays for deterministic f64 evaluation."""
    (
        csr_starts,
        csr_ends,
        csr_slots,
        n_force_slots,
        ang_off,
        dih_off,
        p14_off,
    ) = _build_force_csr(
        n_atoms,
        bond_i,
        bond_j,
        angle_i,
        angle_j,
        angle_k,
        dih_i,
        dih_j,
        dih_k,
        dih_l,
        p14_i,
        p14_j,
    )
    return {
        "n_force_slots": n_force_slots,
        "angle_slot_offset": ang_off,
        "dihedral_slot_offset": dih_off,
        "pair14_slot_offset": p14_off,
        "force_csr_starts": wp.array(csr_starts, dtype=wp.int32, device=device),
        "force_csr_ends": wp.array(csr_ends, dtype=wp.int32, device=device),
        "force_csr_slots": wp.array(csr_slots, dtype=wp.int32, device=device),
        "slot_forces": wp.zeros(n_force_slots, dtype=vec_t, device=device),
        "sys_bond_starts": wp.array(sys_bond_starts, dtype=wp.int32, device=device),
        "sys_bond_ends": wp.array(sys_bond_ends, dtype=wp.int32, device=device),
        "sys_angle_starts": wp.array(sys_angle_starts, dtype=wp.int32, device=device),
        "sys_angle_ends": wp.array(sys_angle_ends, dtype=wp.int32, device=device),
        "sys_dihedral_starts": wp.array(sys_dihedral_starts, dtype=wp.int32, device=device),
        "sys_dihedral_ends": wp.array(sys_dihedral_ends, dtype=wp.int32, device=device),
        "sys_pair14_starts": wp.array(sys_pair14_starts, dtype=wp.int32, device=device),
        "sys_pair14_ends": wp.array(sys_pair14_ends, dtype=wp.int32, device=device),
        "bond_energies_buf": wp.zeros(int(bond_i.size), dtype=scalar_t, device=device),
        "angle_energies_buf": wp.zeros(int(angle_i.size), dtype=scalar_t, device=device),
        "dihedral_energies_buf": wp.zeros(int(dih_i.size), dtype=scalar_t, device=device),
        "pair14_lj_energies_buf": wp.zeros(int(p14_i.size), dtype=scalar_t, device=device),
        "pair14_coul_energies_buf": wp.zeros(int(p14_i.size), dtype=scalar_t, device=device),
        "nb_lj_energies_buf": wp.zeros(n_atoms, dtype=scalar_t, device=device),
        "nb_coul_energies_buf": wp.zeros(n_atoms, dtype=scalar_t, device=device),
    }


@dataclass
class AmberBuffers:
    """Preallocated GPU topology and output buffers for `B >= 1` independent systems."""

    n_systems: int
    n_atoms: int
    uniform_n_atoms: int | None
    dtype: np.dtype[Any]
    scalar_t: Any
    vec_t: Any
    device: str
    requires_grad: bool
    coulomb_const: float
    lj14_scale: float
    coulomb14_scale: float
    sys_atom_starts: wp.array
    sys_atom_ends: wp.array
    atom_sys_id: wp.array
    charges: wp.array
    sigmas: wp.array
    epsilons: wp.array
    skip_starts: wp.array
    skip_ends: wp.array
    skip_neighbors: wp.array
    n_bonds: int
    bond_i: wp.array
    bond_j: wp.array
    bond_r0: wp.array
    bond_k: wp.array
    bond_sys_id: wp.array
    n_angles: int
    angle_i: wp.array
    angle_j: wp.array
    angle_k: wp.array
    angle_theta0: wp.array
    angle_k_theta: wp.array
    angle_sys_id: wp.array
    n_dihedrals: int
    dihedral_i: wp.array
    dihedral_j: wp.array
    dihedral_k: wp.array
    dihedral_l: wp.array
    dihedral_n: wp.array
    dihedral_phase: wp.array
    dihedral_k_phi: wp.array
    dihedral_sys_id: wp.array
    n_pairs14: int
    pair14_i: wp.array
    pair14_j: wp.array
    pair14_sys_id: wp.array
    forces: wp.array
    energy: wp.array
    term_energies: wp.array
    n_force_slots: int = 0
    angle_slot_offset: int = 0
    dihedral_slot_offset: int = 0
    pair14_slot_offset: int = 0
    force_csr_starts: wp.array | None = None
    force_csr_ends: wp.array | None = None
    force_csr_slots: wp.array | None = None
    slot_forces: wp.array | None = None
    sys_bond_starts: wp.array | None = None
    sys_bond_ends: wp.array | None = None
    sys_angle_starts: wp.array | None = None
    sys_angle_ends: wp.array | None = None
    sys_dihedral_starts: wp.array | None = None
    sys_dihedral_ends: wp.array | None = None
    sys_pair14_starts: wp.array | None = None
    sys_pair14_ends: wp.array | None = None
    bond_energies_buf: wp.array | None = None
    angle_energies_buf: wp.array | None = None
    dihedral_energies_buf: wp.array | None = None
    pair14_lj_energies_buf: wp.array | None = None
    pair14_coul_energies_buf: wp.array | None = None
    nb_lj_energies_buf: wp.array | None = None
    nb_coul_energies_buf: wp.array | None = None

    @classmethod
    def from_system(
        cls,
        system: AmberSystem,
        *,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
        requires_grad: bool = False,
    ) -> Self:
        return cls.from_replicas(
            system,
            1,
            dtype=dtype,
            device=device,
            requires_grad=requires_grad,
        )

    @classmethod
    def from_replicas(
        cls,
        system: AmberSystem,
        n_replicas: int,
        *,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
        requires_grad: bool = False,
    ) -> Self:
        """Pack `n_replicas` independent copies of `system` into flat GPU buffers."""
        wp.init()
        b_cnt = _to_index(n_replicas)
        if b_cnt < 1:
            raise ValueError(f"n_replicas must be >= 1, got {n_replicas}.")
        np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)

        n = system.n_atoms
        n_total = b_cnt * n
        sys_idx = np.arange(b_cnt, dtype=np.int32)
        atom_offsets = sys_idx * n

        sys_starts = atom_offsets
        sys_ends = atom_offsets + n
        atom_sys_id = np.repeat(sys_idx, n) if n > 0 else np.empty(0, dtype=np.int32)

        charges = np.tile(system.charges, b_cnt).astype(np_dtype, copy=False)
        sigmas = np.tile(system.sigmas, b_cnt).astype(np_dtype, copy=False)
        epsilons = np.tile(system.epsilons, b_cnt).astype(np_dtype, copy=False)

        m_skip = int(system.skip_neighbors.shape[0])
        if n > 0:
            skip_off = np.repeat(sys_idx * m_skip, n)
            skip_starts = np.tile(system.skip_starts, b_cnt) + skip_off
            skip_ends = np.tile(system.skip_ends, b_cnt) + skip_off
        else:
            skip_starts = np.empty(0, dtype=np.int32)
            skip_ends = np.empty(0, dtype=np.int32)
        if m_skip > 0:
            skip_nbrs = np.tile(system.skip_neighbors, b_cnt) + np.repeat(atom_offsets, m_skip)
        else:
            skip_nbrs = np.empty(0, dtype=np.int32)

        def _tile_indices(arr: np.ndarray) -> np.ndarray:
            m = int(arr.shape[0])
            if m == 0:
                return np.empty(0, dtype=np.int32)
            return np.tile(arr, b_cnt) + np.repeat(atom_offsets, m)

        def _tile_params(arr: np.ndarray, out_dtype: np.dtype[Any]) -> np.ndarray:
            if arr.shape[0] == 0:
                return np.empty(0, dtype=out_dtype)
            return np.tile(arr, b_cnt).astype(out_dtype, copy=False)

        def _tile_sys(m: int) -> np.ndarray:
            if m == 0:
                return np.empty(0, dtype=np.int32)
            return np.repeat(sys_idx, m)

        m_bonds = int(system.bond_i.shape[0])
        m_angles = int(system.angle_i.shape[0])
        m_dih = int(system.dihedral_i.shape[0])
        m_14 = int(system.pair14_i.shape[0])

        bond_i_arr = _tile_indices(system.bond_i)
        bond_j_arr = _tile_indices(system.bond_j)
        ang_i_arr = _tile_indices(system.angle_i)
        ang_j_arr = _tile_indices(system.angle_j)
        ang_k_arr = _tile_indices(system.angle_k)
        dih_i_arr = _tile_indices(system.dihedral_i)
        dih_j_arr = _tile_indices(system.dihedral_j)
        dih_k_arr = _tile_indices(system.dihedral_k)
        dih_l_arr = _tile_indices(system.dihedral_l)
        p14_i_arr = _tile_indices(system.pair14_i)
        p14_j_arr = _tile_indices(system.pair14_j)

        det_kwargs: dict[str, Any] = {}
        if np_dtype == np.float64:
            def _sys_ranges(m: int) -> tuple[np.ndarray, np.ndarray]:
                if m == 0:
                    z = np.zeros(b_cnt, dtype=np.int32)
                    return z, z
                s = sys_idx * m
                return s, s + m

            sb_s, sb_e = _sys_ranges(m_bonds)
            sa_s, sa_e = _sys_ranges(m_angles)
            sd_s, sd_e = _sys_ranges(m_dih)
            sp_s, sp_e = _sys_ranges(m_14)
            det_kwargs = _build_det_f64_kwargs(
                n_atoms=n_total,
                bond_i=bond_i_arr,
                bond_j=bond_j_arr,
                angle_i=ang_i_arr,
                angle_j=ang_j_arr,
                angle_k=ang_k_arr,
                dih_i=dih_i_arr,
                dih_j=dih_j_arr,
                dih_k=dih_k_arr,
                dih_l=dih_l_arr,
                p14_i=p14_i_arr,
                p14_j=p14_j_arr,
                sys_bond_starts=sb_s,
                sys_bond_ends=sb_e,
                sys_angle_starts=sa_s,
                sys_angle_ends=sa_e,
                sys_dihedral_starts=sd_s,
                sys_dihedral_ends=sd_e,
                sys_pair14_starts=sp_s,
                sys_pair14_ends=sp_e,
                scalar_t=scalar_t,
                vec_t=vec_t,
                device=device,
            )

        return cls(
            n_systems=b_cnt,
            n_atoms=n_total,
            uniform_n_atoms=n,
            dtype=np_dtype,
            scalar_t=scalar_t,
            vec_t=vec_t,
            device=device,
            requires_grad=bool(requires_grad),
            coulomb_const=system.coulomb_const,
            lj14_scale=system.lj14_scale,
            coulomb14_scale=system.coulomb14_scale,
            sys_atom_starts=wp.array(sys_starts, dtype=wp.int32, device=device),
            sys_atom_ends=wp.array(sys_ends, dtype=wp.int32, device=device),
            atom_sys_id=wp.array(atom_sys_id, dtype=wp.int32, device=device),
            charges=wp.array(charges, dtype=scalar_t, device=device),
            sigmas=wp.array(sigmas, dtype=scalar_t, device=device),
            epsilons=wp.array(epsilons, dtype=scalar_t, device=device),
            skip_starts=wp.array(skip_starts, dtype=wp.int32, device=device),
            skip_ends=wp.array(skip_ends, dtype=wp.int32, device=device),
            skip_neighbors=wp.array(skip_nbrs, dtype=wp.int32, device=device),
            n_bonds=b_cnt * m_bonds,
            bond_i=wp.array(bond_i_arr, dtype=wp.int32, device=device),
            bond_j=wp.array(bond_j_arr, dtype=wp.int32, device=device),
            bond_r0=wp.array(_tile_params(system.bond_r0, np_dtype), dtype=scalar_t, device=device),
            bond_k=wp.array(_tile_params(system.bond_k, np_dtype), dtype=scalar_t, device=device),
            bond_sys_id=wp.array(_tile_sys(m_bonds), dtype=wp.int32, device=device),
            n_angles=b_cnt * m_angles,
            angle_i=wp.array(ang_i_arr, dtype=wp.int32, device=device),
            angle_j=wp.array(ang_j_arr, dtype=wp.int32, device=device),
            angle_k=wp.array(ang_k_arr, dtype=wp.int32, device=device),
            angle_theta0=wp.array(
                _tile_params(system.angle_theta0, np_dtype), dtype=scalar_t, device=device
            ),
            angle_k_theta=wp.array(
                _tile_params(system.angle_k_theta, np_dtype), dtype=scalar_t, device=device
            ),
            angle_sys_id=wp.array(_tile_sys(m_angles), dtype=wp.int32, device=device),
            n_dihedrals=b_cnt * m_dih,
            dihedral_i=wp.array(dih_i_arr, dtype=wp.int32, device=device),
            dihedral_j=wp.array(dih_j_arr, dtype=wp.int32, device=device),
            dihedral_k=wp.array(dih_k_arr, dtype=wp.int32, device=device),
            dihedral_l=wp.array(dih_l_arr, dtype=wp.int32, device=device),
            dihedral_n=wp.array(
                _tile_params(system.dihedral_n, np.dtype(np.int32)), dtype=wp.int32, device=device
            ),
            dihedral_phase=wp.array(
                _tile_params(system.dihedral_phase, np_dtype), dtype=scalar_t, device=device
            ),
            dihedral_k_phi=wp.array(
                _tile_params(system.dihedral_k_phi, np_dtype), dtype=scalar_t, device=device
            ),
            dihedral_sys_id=wp.array(_tile_sys(m_dih), dtype=wp.int32, device=device),
            n_pairs14=b_cnt * m_14,
            pair14_i=wp.array(p14_i_arr, dtype=wp.int32, device=device),
            pair14_j=wp.array(p14_j_arr, dtype=wp.int32, device=device),
            pair14_sys_id=wp.array(_tile_sys(m_14), dtype=wp.int32, device=device),
            forces=wp.zeros(n_total, dtype=vec_t, device=device),
            energy=wp.zeros(b_cnt, dtype=scalar_t, device=device, requires_grad=requires_grad),
            term_energies=wp.zeros(
                7 * b_cnt, dtype=scalar_t, device=device, requires_grad=requires_grad
            ),
            **det_kwargs,
        )

    @classmethod
    def from_systems(
        cls,
        systems: Sequence[AmberSystem],
        *,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
        requires_grad: bool = False,
    ) -> Self:
        """Pack heterogeneous `AmberSystem`s sharing global constants into flat GPU buffers."""
        wp.init()
        if len(systems) < 1:
            raise ValueError("systems must contain at least 1 AmberSystem.")
        ref = systems[0]
        for idx, sys in enumerate(systems[1:], start=1):
            if (
                sys.coulomb_const != ref.coulomb_const
                or sys.lj14_scale != ref.lj14_scale
                or sys.coulomb14_scale != ref.coulomb14_scale
            ):
                raise ValueError(
                    f"systems[{idx}] scalar constants do not match systems[0]."
                )
        np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
        b_cnt = len(systems)

        counts = [s.n_atoms for s in systems]
        uniform_n = counts[0] if all(c == counts[0] for c in counts) else None

        sys_starts = np.zeros(b_cnt, dtype=np.int32)
        sys_ends = np.zeros(b_cnt, dtype=np.int32)
        sys_bond_starts = np.zeros(b_cnt, dtype=np.int32)
        sys_bond_ends = np.zeros(b_cnt, dtype=np.int32)
        sys_ang_starts = np.zeros(b_cnt, dtype=np.int32)
        sys_ang_ends = np.zeros(b_cnt, dtype=np.int32)
        sys_dih_starts = np.zeros(b_cnt, dtype=np.int32)
        sys_dih_ends = np.zeros(b_cnt, dtype=np.int32)
        sys_p14_starts = np.zeros(b_cnt, dtype=np.int32)
        sys_p14_ends = np.zeros(b_cnt, dtype=np.int32)
        atom_sys_parts: list[np.ndarray] = []
        skip_starts_parts: list[np.ndarray] = []
        skip_ends_parts: list[np.ndarray] = []
        skip_nbrs_parts: list[np.ndarray] = []

        bond_i_p, bond_j_p, bond_r0_p, bond_k_p, bond_sid_p = [], [], [], [], []
        ang_i_p, ang_j_p, ang_k_p, ang_t0_p, ang_kt_p, ang_sid_p = [], [], [], [], [], []
        dih_i_p, dih_j_p, dih_k_p, dih_l_p, dih_n_p, dih_ph_p, dih_kp_p, dih_sid_p = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        p14_i_p, p14_j_p, p14_sid_p = [], [], []

        atom_off = 0
        skip_off = 0
        bond_off = 0
        ang_off = 0
        dih_off = 0
        p14_off = 0
        for sid, sys in enumerate(systems):
            n = sys.n_atoms
            sys_starts[sid] = atom_off
            sys_ends[sid] = atom_off + n
            sys_bond_starts[sid] = bond_off
            sys_bond_ends[sid] = bond_off + int(sys.bond_i.size)
            sys_ang_starts[sid] = ang_off
            sys_ang_ends[sid] = ang_off + int(sys.angle_i.size)
            sys_dih_starts[sid] = dih_off
            sys_dih_ends[sid] = dih_off + int(sys.dihedral_i.size)
            sys_p14_starts[sid] = p14_off
            sys_p14_ends[sid] = p14_off + int(sys.pair14_i.size)
            if n > 0:
                atom_sys_parts.append(np.full(n, sid, dtype=np.int32))
                skip_starts_parts.append(sys.skip_starts + skip_off)
                skip_ends_parts.append(sys.skip_ends + skip_off)
            if sys.skip_neighbors.size > 0:
                skip_nbrs_parts.append(sys.skip_neighbors + atom_off)
            if sys.bond_i.size > 0:
                bond_i_p.append(sys.bond_i + atom_off)
                bond_j_p.append(sys.bond_j + atom_off)
                bond_r0_p.append(sys.bond_r0)
                bond_k_p.append(sys.bond_k)
                bond_sid_p.append(np.full(sys.bond_i.size, sid, dtype=np.int32))
            if sys.angle_i.size > 0:
                ang_i_p.append(sys.angle_i + atom_off)
                ang_j_p.append(sys.angle_j + atom_off)
                ang_k_p.append(sys.angle_k + atom_off)
                ang_t0_p.append(sys.angle_theta0)
                ang_kt_p.append(sys.angle_k_theta)
                ang_sid_p.append(np.full(sys.angle_i.size, sid, dtype=np.int32))
            if sys.dihedral_i.size > 0:
                dih_i_p.append(sys.dihedral_i + atom_off)
                dih_j_p.append(sys.dihedral_j + atom_off)
                dih_k_p.append(sys.dihedral_k + atom_off)
                dih_l_p.append(sys.dihedral_l + atom_off)
                dih_n_p.append(sys.dihedral_n)
                dih_ph_p.append(sys.dihedral_phase)
                dih_kp_p.append(sys.dihedral_k_phi)
                dih_sid_p.append(np.full(sys.dihedral_i.size, sid, dtype=np.int32))
            if sys.pair14_i.size > 0:
                p14_i_p.append(sys.pair14_i + atom_off)
                p14_j_p.append(sys.pair14_j + atom_off)
                p14_sid_p.append(np.full(sys.pair14_i.size, sid, dtype=np.int32))
            atom_off += n
            skip_off += int(sys.skip_neighbors.size)
            bond_off += int(sys.bond_i.size)
            ang_off += int(sys.angle_i.size)
            dih_off += int(sys.dihedral_i.size)
            p14_off += int(sys.pair14_i.size)

        def _cat(parts: list[np.ndarray], out_dtype: np.dtype[Any]) -> np.ndarray:
            if not parts:
                return np.empty(0, dtype=out_dtype)
            return np.concatenate(parts).astype(out_dtype, copy=False)

        i32 = np.dtype(np.int32)
        charges = _cat([s.charges for s in systems if s.n_atoms > 0], np_dtype)
        sigmas = _cat([s.sigmas for s in systems if s.n_atoms > 0], np_dtype)
        epsilons = _cat([s.epsilons for s in systems if s.n_atoms > 0], np_dtype)

        bond_i = _cat(bond_i_p, i32)
        bond_j = _cat(bond_j_p, i32)
        ang_i = _cat(ang_i_p, i32)
        ang_j = _cat(ang_j_p, i32)
        ang_k = _cat(ang_k_p, i32)
        dih_i = _cat(dih_i_p, i32)
        dih_j = _cat(dih_j_p, i32)
        dih_k = _cat(dih_k_p, i32)
        dih_l = _cat(dih_l_p, i32)
        p14_i = _cat(p14_i_p, i32)
        p14_j = _cat(p14_j_p, i32)

        det_kwargs: dict[str, Any] = {}
        if np_dtype == np.float64:
            det_kwargs = _build_det_f64_kwargs(
                n_atoms=atom_off,
                bond_i=bond_i,
                bond_j=bond_j,
                angle_i=ang_i,
                angle_j=ang_j,
                angle_k=ang_k,
                dih_i=dih_i,
                dih_j=dih_j,
                dih_k=dih_k,
                dih_l=dih_l,
                p14_i=p14_i,
                p14_j=p14_j,
                sys_bond_starts=sys_bond_starts,
                sys_bond_ends=sys_bond_ends,
                sys_angle_starts=sys_ang_starts,
                sys_angle_ends=sys_ang_ends,
                sys_dihedral_starts=sys_dih_starts,
                sys_dihedral_ends=sys_dih_ends,
                sys_pair14_starts=sys_p14_starts,
                sys_pair14_ends=sys_p14_ends,
                scalar_t=scalar_t,
                vec_t=vec_t,
                device=device,
            )

        return cls(
            n_systems=b_cnt,
            n_atoms=atom_off,
            uniform_n_atoms=uniform_n,
            dtype=np_dtype,
            scalar_t=scalar_t,
            vec_t=vec_t,
            device=device,
            requires_grad=bool(requires_grad),
            coulomb_const=ref.coulomb_const,
            lj14_scale=ref.lj14_scale,
            coulomb14_scale=ref.coulomb14_scale,
            sys_atom_starts=wp.array(sys_starts, dtype=wp.int32, device=device),
            sys_atom_ends=wp.array(sys_ends, dtype=wp.int32, device=device),
            atom_sys_id=wp.array(_cat(atom_sys_parts, i32), dtype=wp.int32, device=device),
            charges=wp.array(charges, dtype=scalar_t, device=device),
            sigmas=wp.array(sigmas, dtype=scalar_t, device=device),
            epsilons=wp.array(epsilons, dtype=scalar_t, device=device),
            skip_starts=wp.array(_cat(skip_starts_parts, i32), dtype=wp.int32, device=device),
            skip_ends=wp.array(_cat(skip_ends_parts, i32), dtype=wp.int32, device=device),
            skip_neighbors=wp.array(_cat(skip_nbrs_parts, i32), dtype=wp.int32, device=device),
            n_bonds=int(bond_i.size),
            bond_i=wp.array(bond_i, dtype=wp.int32, device=device),
            bond_j=wp.array(bond_j, dtype=wp.int32, device=device),
            bond_r0=wp.array(_cat(bond_r0_p, np_dtype), dtype=scalar_t, device=device),
            bond_k=wp.array(_cat(bond_k_p, np_dtype), dtype=scalar_t, device=device),
            bond_sys_id=wp.array(_cat(bond_sid_p, i32), dtype=wp.int32, device=device),
            n_angles=int(ang_i.size),
            angle_i=wp.array(ang_i, dtype=wp.int32, device=device),
            angle_j=wp.array(ang_j, dtype=wp.int32, device=device),
            angle_k=wp.array(ang_k, dtype=wp.int32, device=device),
            angle_theta0=wp.array(_cat(ang_t0_p, np_dtype), dtype=scalar_t, device=device),
            angle_k_theta=wp.array(_cat(ang_kt_p, np_dtype), dtype=scalar_t, device=device),
            angle_sys_id=wp.array(_cat(ang_sid_p, i32), dtype=wp.int32, device=device),
            n_dihedrals=int(dih_i.size),
            dihedral_i=wp.array(dih_i, dtype=wp.int32, device=device),
            dihedral_j=wp.array(dih_j, dtype=wp.int32, device=device),
            dihedral_k=wp.array(dih_k, dtype=wp.int32, device=device),
            dihedral_l=wp.array(dih_l, dtype=wp.int32, device=device),
            dihedral_n=wp.array(_cat(dih_n_p, i32), dtype=wp.int32, device=device),
            dihedral_phase=wp.array(_cat(dih_ph_p, np_dtype), dtype=scalar_t, device=device),
            dihedral_k_phi=wp.array(_cat(dih_kp_p, np_dtype), dtype=scalar_t, device=device),
            dihedral_sys_id=wp.array(_cat(dih_sid_p, i32), dtype=wp.int32, device=device),
            n_pairs14=int(p14_i.size),
            pair14_i=wp.array(p14_i, dtype=wp.int32, device=device),
            pair14_j=wp.array(p14_j, dtype=wp.int32, device=device),
            pair14_sys_id=wp.array(_cat(p14_sid_p, i32), dtype=wp.int32, device=device),
            forces=wp.zeros(atom_off, dtype=vec_t, device=device),
            energy=wp.zeros(b_cnt, dtype=scalar_t, device=device, requires_grad=requires_grad),
            term_energies=wp.zeros(
                7 * b_cnt, dtype=scalar_t, device=device, requires_grad=requires_grad
            ),
            **det_kwargs,
        )

    def ensure_grad(self) -> None:
        """Ensure energy buffers have `requires_grad=True` for `wp.Tape`."""
        if not self.requires_grad:
            self.energy = wp.zeros(
                self.n_systems, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.term_energies = wp.zeros(
                7 * self.n_systems, dtype=self.scalar_t, device=self.device, requires_grad=True
            )
            self.requires_grad = True

    def zero_grad(self) -> None:
        if self.energy.grad is not None:
            self.energy.grad.zero_()
        if self.term_energies.grad is not None:
            self.term_energies.grad.zero_()


@wp.func
def _atan2_pos_f64(y: wp.float64, x: wp.float64) -> wp.float64:
    """High-accuracy (<= 0.5 ULP) f64 atan2(y, x) for y >= 0 under unfused IEEE-754 rounding.

    CUDA libdevice atan2 has up to 2 ULP error vs glibc libm, which shifts stiff f64 angle
    forces past 1e-12 near equilibrium. Uses 5-center exact range reduction and double-double
    arithmetic (exact Veltkamp TwoProd under fuse_fp=False) to match IEEE-754 rounding.
    """
    pi_hi = wp.float64(3.141592653589793)
    pi_lo = wp.float64(1.2246467991473532e-16)
    pi2_hi = wp.float64(1.5707963267948966)
    pi2_lo = wp.float64(6.123233995736766e-17)
    pi4_hi = wp.float64(0.7853981633974483)
    pi4_lo = wp.float64(3.061616997868383e-17)
    three_pi4_hi = wp.float64(2.356194490192345)
    split = wp.float64(134217729.0)

    if wp.isnan(y) or wp.isnan(x):
        return y + x
    if wp.isinf(y):
        if wp.isinf(x):
            if x < wp.float64(0.0):
                return three_pi4_hi
            return pi4_hi
        return pi2_hi
    if wp.isinf(x):
        if x < wp.float64(0.0):
            return pi_hi
        return wp.float64(0.0)

    if y == wp.float64(0.0):
        # Distinguish -0.0 from +0.0 via reciprocal signbit in IEEE-754.
        if x < wp.float64(0.0) or (
            x == wp.float64(0.0) and (wp.float64(1.0) / x) < wp.float64(0.0)
        ):
            return -pi_hi if (wp.float64(1.0) / y) < wp.float64(0.0) else pi_hi
        return y
    if x == wp.float64(0.0):
        return pi2_hi

    ax = -x if x < wp.float64(0.0) else x
    m = wp.max(y, ax)
    # Power-of-2 scaling keeps Veltkamp splitting exact and overflow-free across all exponents.
    if m > wp.float64(1.0e150):
        scale_dn = wp.float64(7.458340731200207e-155)
        y = y * scale_dn
        ax = ax * scale_dn
        m2 = wp.max(y, ax)
        if m2 > wp.float64(1.0e150):
            y = y * scale_dn
            ax = ax * scale_dn
    elif m < wp.float64(1.0e-150):
        scale_up = wp.float64(1.3407807929942597e154)
        y = y * scale_up
        ax = ax * scale_up
        m2 = wp.max(y, ax)
        if m2 < wp.float64(1.0e-150):
            y = y * scale_up
            ax = ax * scale_up

    if y == ax:
        if x < wp.float64(0.0):
            return three_pi4_hi
        return pi4_hi

    swap = y > ax
    a = ax if swap else y
    b = y if swap else ax

    ac_hi = wp.float64(0.0)
    ac_lo = wp.float64(0.0)
    num_hi = a
    num_lo = wp.float64(0.0)
    den_hi = b
    den_lo = wp.float64(0.0)

    if wp.float64(8.0) * a < b:
        pass
    elif wp.float64(8.0) * a < wp.float64(3.0) * b:
        ac_hi = wp.float64(0.24497866312686414)
        ac_lo = wp.float64(1.0698755618734451e-17)
        nb = -wp.float64(0.25) * b
        num_hi = a + nb
        vn = num_hi - a
        num_lo = (a - (num_hi - vn)) + (nb - vn)
        ca = wp.float64(0.25) * a
        den_hi = b + ca
        vd = den_hi - b
        den_lo = (b - (den_hi - vd)) + (ca - vd)
    elif wp.float64(8.0) * a < wp.float64(5.0) * b:
        ac_hi = wp.float64(0.4636476090008061)
        ac_lo = wp.float64(2.2698777452961687e-17)
        nb = -wp.float64(0.5) * b
        num_hi = a + nb
        vn = num_hi - a
        num_lo = (a - (num_hi - vn)) + (nb - vn)
        ca = wp.float64(0.5) * a
        den_hi = b + ca
        vd = den_hi - b
        den_lo = (b - (den_hi - vd)) + (ca - vd)
    elif wp.float64(8.0) * a < wp.float64(7.0) * b:
        ac_hi = wp.float64(0.6435011087932844)
        ac_lo = wp.float64(1.5834785051444286e-17)
        mb = -wp.float64(0.25) * b
        cb_hi = b + mb
        v0 = cb_hi - b
        cb_lo = (b - (cb_hi - v0)) + (mb - v0)
        sn = a - cb_hi
        v1 = sn - a
        en = (a - (sn - v1)) + (-cb_hi - v1) - cb_lo
        num_hi = sn + en
        num_lo = en - (num_hi - sn)

        ca_t = wp.float64(0.25) * a
        ca_hi = a - ca_t
        v2 = ca_hi - a
        ca_lo = (a - (ca_hi - v2)) + (-ca_t - v2)
        sd = b + ca_hi
        v3 = sd - b
        ed = (b - (sd - v3)) + (ca_hi - v3) + ca_lo
        den_hi = sd + ed
        den_lo = ed - (den_hi - sd)
    else:
        ac_hi = pi4_hi
        ac_lo = pi4_lo
        num_hi = a - b
        vn = num_hi - a
        num_lo = (a - (num_hi - vn)) + (-b - vn)
        den_hi = b + a
        vd = den_hi - b
        den_lo = (b - (den_hi - vd)) + (a - vd)

    q1 = num_hi / den_hi
    cq = split * q1
    q1_hi = cq - (cq - q1)
    q1_lo = q1 - q1_hi
    cd = split * den_hi
    dh_hi = cd - (cd - den_hi)
    dh_lo = den_hi - dh_hi
    p_hi = q1 * den_hi
    p_lo = ((q1_hi * dh_hi - p_hi) + q1_hi * dh_lo + q1_lo * dh_hi) + q1_lo * dh_lo
    rh = num_hi - p_hi
    vr = rh - num_hi
    rl = (num_hi - (rh - vr)) + (-p_hi - vr) + num_lo - p_lo - q1 * den_lo
    q2 = (rh + rl) / den_hi
    u_hi = q1 + q2
    u_lo = q2 - (u_hi - q1)

    cu = split * u_hi
    uh_hi = cu - (cu - u_hi)
    uh_lo = u_hi - uh_hi
    u2_hi = u_hi * u_hi
    u2_lo = ((uh_hi * uh_hi - u2_hi) + wp.float64(2.0) * uh_hi * uh_lo) + uh_lo * uh_lo
    u2_lo = u2_lo + wp.float64(2.0) * u_hi * u_lo

    cu2 = split * u2_hi
    u2h_hi = cu2 - (cu2 - u2_hi)
    u2h_lo = u2_hi - u2h_hi
    u3_hi = u2_hi * u_hi
    u3_lo = ((u2h_hi * uh_hi - u3_hi) + u2h_hi * uh_lo + u2h_lo * uh_hi) + u2h_lo * uh_lo
    u3_lo = u3_lo + u2_hi * u_lo + u2_lo * u_hi

    c3_hi = wp.float64(-0.3333333333333333)
    c3_lo = wp.float64(-1.850371707708594e-17)
    cu3 = split * u3_hi
    u3h_hi = cu3 - (cu3 - u3_hi)
    u3h_lo = u3_hi - u3h_hi
    cc3 = split * c3_hi
    c3h_hi = cc3 - (cc3 - c3_hi)
    c3h_lo = c3_hi - c3h_hi
    t3_hi = u3_hi * c3_hi
    t3_lo = ((u3h_hi * c3h_hi - t3_hi) + u3h_hi * c3h_lo + u3h_lo * c3h_hi) + u3h_lo * c3h_lo
    t3_lo = t3_lo + u3_hi * c3_lo + u3_lo * c3_hi

    w = u2_hi
    p5 = wp.float64(0.2) + w * (
        wp.float64(-0.14285714285714285)
        + w
        * (
            wp.float64(0.1111111111111111)
            + w
            * (
                wp.float64(-0.09090909090909091)
                + w
                * (
                    wp.float64(0.07692307692307693)
                    + w
                    * (
                        wp.float64(-0.06666666666666667)
                        + w
                        * (
                            wp.float64(0.058823529411764705)
                            + w
                            * (
                                wp.float64(-0.05263157894736842)
                                + w * wp.float64(0.047619047619047616)
                            )
                        )
                    )
                )
            )
        )
    )
    t5 = (u3_hi * w) * p5

    sau = u_hi + t3_hi
    vau = sau - u_hi
    eau = (u_hi - (sau - vau)) + (t3_hi - vau) + (u_lo + t3_lo + t5)
    au_hi = sau + eau
    au_lo = eau - (au_hi - sau)

    sb = ac_hi + au_hi
    vb = sb - ac_hi
    eb = (ac_hi - (sb - vb)) + (au_hi - vb) + (ac_lo + au_lo)
    base_hi = sb + eb
    base_lo = eb - (base_hi - sb)

    if x < wp.float64(0.0):
        if swap:
            sr = pi2_hi + base_hi
            vr2 = sr - pi2_hi
            er = (pi2_hi - (sr - vr2)) + (base_hi - vr2) + (pi2_lo + base_lo)
            res_hi = sr + er
            res_lo = er - (res_hi - sr)
            return res_hi + res_lo
        sr = pi_hi - base_hi
        vr2 = sr - pi_hi
        er = (pi_hi - (sr - vr2)) + (-base_hi - vr2) + (pi_lo - base_lo)
        res_hi = sr + er
        res_lo = er - (res_hi - sr)
        return res_hi + res_lo
    if swap:
        sr = pi2_hi - base_hi
        vr2 = sr - pi2_hi
        er = (pi2_hi - (sr - vr2)) + (-base_hi - vr2) + (pi2_lo - base_lo)
        res_hi = sr + er
        res_lo = er - (res_hi - sr)
        return res_hi + res_lo
    return base_hi + base_lo


@wp.func_grad(_atan2_pos_f64)
def _adj_atan2_pos_f64(y: wp.float64, x: wp.float64, adj_ret: wp.float64):
    # Analytical atan2 derivative avoids Veltkamp splitting cancellation in reverse-mode AD.
    # Scale by m = max(|x|, |y|) before squaring to avoid subnormal underflow or overflow.
    if wp.isnan(y) or wp.isnan(x):
        nan_val = y + x
        wp.adjoint[y] += nan_val
        wp.adjoint[x] += nan_val
        return
    ax = -x if x < wp.float64(0.0) else x
    ay = -y if y < wp.float64(0.0) else y
    m = wp.max(ax, ay)
    if m > wp.float64(0.0) and wp.isfinite(m):
        xs = x / m
        ys = y / m
        s = xs * xs + ys * ys
        wp.adjoint[y] += ((adj_ret * xs) / s) / m
        wp.adjoint[x] -= ((adj_ret * ys) / s) / m


@wp.func
def _angle_atan2_f32(y: wp.float32, x: wp.float32) -> wp.float32:
    return wp.atan2(y, x)


@wp.func
def _detached_angle_theta_f64(cross2: wp.float64, dot_hat: wp.float64) -> wp.float64:
    if cross2 > wp.float64(0.0):
        return _atan2_pos_f64(wp.sqrt(cross2), dot_hat)
    if dot_hat < wp.float64(0.0):
        return wp.float64(_PI)
    return wp.float64(0.0)


@wp.func_grad(_detached_angle_theta_f64)
def _adj_detached_angle_theta_f64(
    cross2: wp.float64, dot_hat: wp.float64, adj_ret: wp.float64
):
    # Near-collinear angles (s <= 1e-12) define zero analytical force; detach AD.
    pass


@wp.func
def _detached_angle_theta_f32(cross2: wp.float32, dot_hat: wp.float32) -> wp.float32:
    if cross2 > wp.float32(0.0):
        return wp.atan2(wp.sqrt(cross2), dot_hat)
    if dot_hat < wp.float32(0.0):
        return wp.float32(_PI)
    return wp.float32(0.0)


@wp.func_grad(_detached_angle_theta_f32)
def _adj_detached_angle_theta_f32(
    cross2: wp.float32, dot_hat: wp.float32, adj_ret: wp.float32
):
    # Near-collinear angles (s <= 1e-12) define zero analytical force; detach AD.
    pass


@wp.func
def _detached_inv_inf_norm_f64(v: wp.vec3d) -> wp.float64:
    ax = -v[0] if v[0] < wp.float64(0.0) else v[0]
    ay = -v[1] if v[1] < wp.float64(0.0) else v[1]
    az = -v[2] if v[2] < wp.float64(0.0) else v[2]
    m = wp.max(ax, wp.max(ay, az))
    # Guard bond lengths below 1e-140 (m^2 <= 1e-280) so subnormal bonds safely return zero.
    if m > wp.float64(1.0e-140) and wp.isfinite(m):
        inv_m = wp.float64(1.0) / m
        if wp.isfinite(inv_m):
            return inv_m
    return wp.float64(0.0)


@wp.func_grad(_detached_inv_inf_norm_f64)
def _adj_detached_inv_inf_norm_f64(v: wp.vec3d, adj_ret: wp.float64):
    # Scale factor inv_s is held constant wrt AD since dihedral angle phi is scale-invariant.
    pass


@wp.func
def _detached_inv_inf_norm_f32(v: wp.vec3f) -> wp.float32:
    ax = -v[0] if v[0] < wp.float32(0.0) else v[0]
    ay = -v[1] if v[1] < wp.float32(0.0) else v[1]
    az = -v[2] if v[2] < wp.float32(0.0) else v[2]
    m = wp.max(ax, wp.max(ay, az))
    # Guard bond lengths below 1e-15 (m^2 <= 1e-30) so subnormal bonds safely return zero.
    if m > wp.float32(1.0e-15) and wp.isfinite(m):
        inv_m = wp.float32(1.0) / m
        if wp.isfinite(inv_m):
            return inv_m
    return wp.float32(0.0)


@wp.func_grad(_detached_inv_inf_norm_f32)
def _adj_detached_inv_inf_norm_f32(v: wp.vec3f, adj_ret: wp.float32):
    # Scale factor inv_s is held constant wrt AD since dihedral angle phi is scale-invariant.
    pass


@dataclass(frozen=True)
class AmberKernels:
    """Factory-specialized AMBER analytical and autodiff energy kernels."""

    bond_kernel: Any
    angle_kernel: Any
    dihedral_kernel: Any
    pair14_kernel: Any
    nonbonded_kernel: Any
    sum_terms_kernel: Any
    bond_energy_kernel: Any
    angle_energy_kernel: Any
    dihedral_energy_kernel: Any
    pair14_energy_kernel: Any
    nonbonded_energy_kernel: Any
    bond_det_kernel: Any = None
    angle_det_kernel: Any = None
    dihedral_det_kernel: Any = None
    pair14_det_kernel: Any = None
    gather_forces_kernel: Any = None
    nonbonded_det_kernel: Any = None
    sum_terms_det_kernel: Any = None


@lru_cache(maxsize=8)
def make_amber_kernels(
    scalar_t: Any,
    vec_t: Any,
    suffix: str,
) -> AmberKernels:
    """Compile typed AMBER analytical and AD energy kernels for `(scalar_t, vec_t)`."""
    pbc = get_pbc_kernels(suffix)
    min_image_vec3 = pbc.min_image_vec3
    mod = f"atoms_amber_{suffix}"
    if suffix == "f64":
        # Match IEEE-754 unfused rounding in Lean/CPU so stiff f64 bonds avoid FMA drift.
        wp.set_module_options({"fuse_fp": False}, module=mod)
        angle_atan2 = _atan2_pos_f64
        detached_angle_theta = _detached_angle_theta_f64
        detached_inv_inf_norm = _detached_inv_inf_norm_f64
    else:
        angle_atan2 = _angle_atan2_f32
        detached_angle_theta = _detached_angle_theta_f32
        detached_inv_inf_norm = _detached_inv_inf_norm_f32
    # Floor squared norms safely above IEEE subnormal range so 1/m_sq never overflows to Inf.
    min_sq = scalar_t(1.0e-30 if suffix == "f32" else 1.0e-280)

    if suffix == "f32":

        @wp.func
        def dihedral_noncollinear(
            b1: vec_t,
            b3: vec_t,
            nb2_sq: scalar_t,
            m_sq: scalar_t,
            n_sq: scalar_t,
        ) -> wp.int32:
            b1_sq = wp.dot(b1, b1)
            b3_sq = wp.dot(b3, b3)
            # f32 adds a 1e-24 relative collinearity floor to prevent single-precision blowup.
            if (
                nb2_sq > min_sq
                and m_sq > min_sq
                and n_sq > min_sq
                and m_sq > scalar_t(1.0e-24) * nb2_sq * b1_sq
                and n_sq > scalar_t(1.0e-24) * nb2_sq * b3_sq
            ):
                return wp.int32(1)
            return wp.int32(0)

    else:

        @wp.func
        def dihedral_noncollinear(
            b1: vec_t,
            b3: vec_t,
            nb2_sq: scalar_t,
            m_sq: scalar_t,
            n_sq: scalar_t,
        ) -> wp.int32:
            # f64 matches Dihedrals.lean and OpenMM down to near-collinear angles (1e-12..1e-13 rad).
            if nb2_sq > min_sq and m_sq > min_sq and n_sq > min_sq:
                return wp.int32(1)
            return wp.int32(0)

    @wp.func
    def safe_scale_vec(s: scalar_t, v: vec_t) -> vec_t:
        if wp.isfinite(s):
            return s * v
        vx = s * v[0] if v[0] != scalar_t(0.0) else scalar_t(0.0)
        vy = s * v[1] if v[1] != scalar_t(0.0) else scalar_t(0.0)
        vz = s * v[2] if v[2] != scalar_t(0.0) else scalar_t(0.0)
        return vec_t(vx, vy, vz)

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
    def bond_kernel(
        pos: wp.array(dtype=vec_t),
        bond_i: wp.array(dtype=wp.int32),
        bond_j: wp.array(dtype=wp.int32),
        bond_r0: wp.array(dtype=scalar_t),
        bond_k: wp.array(dtype=scalar_t),
        bond_sys_id: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        term_energies: wp.array(dtype=scalar_t),
        compute_energy: wp.int32,
        n_bonds: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_bonds:
            return
        i = bond_i[tid]
        j = bond_j[tid]
        r0 = bond_r0[tid]
        k = bond_k[tid]
        sid = bond_sys_id[tid]

        d = pos[j] - pos[i]
        r2 = wp.dot(d, d)
        e = scalar_t(0.5) * k * r0 * r0
        if r2 > scalar_t(0.0):
            r = wp.sqrt(r2)
            if r > scalar_t(0.0):
                dr = r - r0
                e = scalar_t(0.5) * k * dr * dr
                coeff = k * dr / r
                if wp.isfinite(coeff):
                    fij = safe_scale_vec(coeff, d)
                else:
                    fij = safe_scale_vec(k * dr, (scalar_t(1.0) / r) * d)
                wp.atomic_add(forces, i, fij)
                wp.atomic_add(forces, j, -fij)
        if compute_energy != 0 and e != scalar_t(0.0):
            wp.atomic_add(term_energies, sid, e)

    @wp.kernel(module=mod)
    def angle_kernel(
        pos: wp.array(dtype=vec_t),
        angle_i: wp.array(dtype=wp.int32),
        angle_j: wp.array(dtype=wp.int32),
        angle_k: wp.array(dtype=wp.int32),
        angle_theta0: wp.array(dtype=scalar_t),
        angle_k_theta: wp.array(dtype=scalar_t),
        angle_sys_id: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        term_energies: wp.array(dtype=scalar_t),
        n_systems: wp.int32,
        compute_energy: wp.int32,
        n_angles: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_angles:
            return
        i = angle_i[tid]
        j = angle_j[tid]
        k = angle_k[tid]
        theta0 = angle_theta0[tid]
        k_theta = angle_k_theta[tid]
        sid = angle_sys_id[tid]

        u = pos[i] - pos[j]
        v = pos[k] - pos[j]
        nu2 = wp.dot(u, u)
        nv2 = wp.dot(v, v)
        if nu2 > scalar_t(0.0) and nv2 > scalar_t(0.0):
            nu = wp.sqrt(nu2)
            nv = wp.sqrt(nv2)
            if nu > scalar_t(0.0) and nv > scalar_t(0.0):
                inv_nu = scalar_t(1.0) / nu
                inv_nv = scalar_t(1.0) / nv
                u_hat = inv_nu * u
                v_hat = inv_nv * v
                dot_hat = wp.dot(u_hat, v_hat)
                cross_hat = wp.cross(u_hat, v_hat)
                cross2 = wp.dot(cross_hat, cross_hat)
                if cross2 > scalar_t(0.0):
                    s = wp.sqrt(cross2)
                    theta = angle_atan2(s, dot_hat)
                else:
                    theta = scalar_t(0.0)
                    if dot_hat < scalar_t(0.0):
                        theta = scalar_t(_PI)
                    s = scalar_t(0.0)
                dtheta = theta - theta0
                if compute_energy != 0:
                    e = scalar_t(0.5) * k_theta * dtheta * dtheta
                    if e != scalar_t(0.0):
                        wp.atomic_add(term_energies, n_systems + sid, e)
                if s > scalar_t(1.0e-12):
                    # Triple cross product avoids O(1) parallel cancellation near theta = 0, pi.
                    c_hat = (scalar_t(1.0) / s) * cross_hat
                    kd = k_theta * dtheta
                    fi = safe_scale_vec(-kd * inv_nu, wp.cross(u_hat, c_hat))
                    fk = safe_scale_vec(kd * inv_nv, wp.cross(v_hat, c_hat))
                    fj = -(fi + fk)
                    wp.atomic_add(forces, i, fi)
                    wp.atomic_add(forces, j, fj)
                    wp.atomic_add(forces, k, fk)

    @wp.kernel(module=mod)
    def dihedral_kernel(
        pos: wp.array(dtype=vec_t),
        dih_i: wp.array(dtype=wp.int32),
        dih_j: wp.array(dtype=wp.int32),
        dih_k: wp.array(dtype=wp.int32),
        dih_l: wp.array(dtype=wp.int32),
        dih_n: wp.array(dtype=wp.int32),
        dih_phase: wp.array(dtype=scalar_t),
        dih_k_phi: wp.array(dtype=scalar_t),
        dih_sys_id: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        term_energies: wp.array(dtype=scalar_t),
        n_systems: wp.int32,
        compute_energy: wp.int32,
        n_dihedrals: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_dihedrals:
            return
        i = dih_i[tid]
        j = dih_j[tid]
        k = dih_k[tid]
        l_idx = dih_l[tid]
        n_mult = scalar_t(dih_n[tid])
        phase = dih_phase[tid]
        k_phi = dih_k_phi[tid]
        sid = dih_sys_id[tid]

        b1 = pos[j] - pos[i]
        b2 = pos[k] - pos[j]
        b3 = pos[l_idx] - pos[k]
        inv_s1 = detached_inv_inf_norm(b1)
        inv_s2 = detached_inv_inf_norm(b2)
        inv_s3 = detached_inv_inf_norm(b3)
        if inv_s1 > scalar_t(0.0) and inv_s2 > scalar_t(0.0) and inv_s3 > scalar_t(0.0):
            b1_s = inv_s1 * b1
            b2_s = inv_s2 * b2
            b3_s = inv_s3 * b3
            m = wp.cross(b1_s, b2_s)
            nv = wp.cross(b2_s, b3_s)
            nb2_sq = wp.dot(b2_s, b2_s)
            m_sq = wp.dot(m, m)
            n_sq = wp.dot(nv, nv)
            if dihedral_noncollinear(b1_s, b3_s, nb2_sq, m_sq, n_sq) != 0:
                nb2 = wp.sqrt(nb2_sq)
                b2_hat = (scalar_t(1.0) / nb2) * b2_s
                inv_m = scalar_t(1.0) / wp.sqrt(m_sq)
                inv_n = scalar_t(1.0) / wp.sqrt(n_sq)
                m_hat = inv_m * m
                n_hat = inv_n * nv
                x = wp.dot(m_hat, n_hat)
                y = wp.dot(b2_hat, wp.cross(m_hat, n_hat))
                phi = wp.atan2(y, x)
                arg = n_mult * phi - phase
                if compute_energy != 0:
                    e = k_phi * (scalar_t(1.0) + wp.cos(arg))
                    if e != scalar_t(0.0):
                        wp.atomic_add(term_energies, 2 * n_systems + sid, e)
                dudphi = -k_phi * n_mult * wp.sin(arg)
                f0_s = (dudphi * nb2 * inv_m) * m_hat
                f3_s = (-dudphi * nb2 * inv_n) * n_hat
                f0 = safe_scale_vec(inv_s1, f0_s)
                f3 = safe_scale_vec(inv_s3, f3_s)
                f_mid = safe_scale_vec(
                    inv_s2,
                    (-wp.dot(b1_s, b2_s) / nb2_sq) * f0_s
                    + (wp.dot(b3_s, b2_s) / nb2_sq) * f3_s,
                )
                f1 = -f0 + f_mid
                f2 = -(f_mid + f3)
                wp.atomic_add(forces, i, f0)
                wp.atomic_add(forces, j, f1)
                wp.atomic_add(forces, k, f2)
                wp.atomic_add(forces, l_idx, f3)

    @wp.kernel(module=mod)
    def pair14_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        sigmas: wp.array(dtype=scalar_t),
        epsilons: wp.array(dtype=scalar_t),
        pair14_i: wp.array(dtype=wp.int32),
        pair14_j: wp.array(dtype=wp.int32),
        pair14_sys_id: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        term_energies: wp.array(dtype=scalar_t),
        ke: scalar_t,
        lj14_scale: scalar_t,
        coul14_scale: scalar_t,
        has_box: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_systems: wp.int32,
        compute_energy: wp.int32,
        n_pairs14: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_pairs14:
            return
        i = pair14_i[tid]
        j = pair14_j[tid]
        sid = pair14_sys_id[tid]
        d = pos[j] - pos[i]
        if has_box != 0:
            d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        r2 = wp.dot(d, d)
        if r2 > scalar_t(0.0):
            r = wp.sqrt(r2)
            if r > scalar_t(0.0):
                inv_r = scalar_t(1.0) / r
                u = inv_r * d
                kq = ke * (coul14_scale * (charges[i] * charges[j]))
                fij = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
                e_coul = scalar_t(0.0)
                if kq != scalar_t(0.0):
                    fij = -safe_scale_vec(kq / r2, u)
                    e_coul = kq * inv_r
                e_lj = scalar_t(0.0)
                ei = epsilons[i]
                ej = epsilons[j]
                sig = scalar_t(0.5) * (sigmas[i] + sigmas[j])
                if (
                    ei > scalar_t(0.0)
                    and ej > scalar_t(0.0)
                    and sig > scalar_t(0.0)
                    and lj14_scale != scalar_t(0.0)
                ):
                    eps14 = lj14_scale * wp.sqrt(ei * ej)
                    sr = sig * inv_r
                    sr2 = sr * sr
                    sr6 = sr2 * sr2 * sr2
                    lj_mag = (scalar_t(24.0) * eps14 * inv_r * sr6) * (
                        scalar_t(2.0) * sr6 - scalar_t(1.0)
                    )
                    fij = fij - safe_scale_vec(lj_mag, u)
                    e_lj = (scalar_t(4.0) * eps14 * sr6) * (sr6 - scalar_t(1.0))
                wp.atomic_add(forces, i, fij)
                wp.atomic_add(forces, j, -fij)
                if compute_energy != 0:
                    if e_lj != scalar_t(0.0):
                        wp.atomic_add(term_energies, 5 * n_systems + sid, e_lj)
                    if e_coul != scalar_t(0.0):
                        wp.atomic_add(term_energies, 6 * n_systems + sid, e_coul)

    @wp.kernel(module=mod)
    def nonbonded_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        sigmas: wp.array(dtype=scalar_t),
        epsilons: wp.array(dtype=scalar_t),
        sys_atom_starts: wp.array(dtype=wp.int32),
        sys_atom_ends: wp.array(dtype=wp.int32),
        atom_sys_id: wp.array(dtype=wp.int32),
        skip_starts: wp.array(dtype=wp.int32),
        skip_ends: wp.array(dtype=wp.int32),
        skip_neighbors: wp.array(dtype=wp.int32),
        forces: wp.array(dtype=vec_t),
        term_energies: wp.array(dtype=scalar_t),
        ke: scalar_t,
        rc2: scalar_t,
        has_rc: wp.int32,
        has_box: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_systems: wp.int32,
        compute_energy: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        sid = atom_sys_id[i]
        sys_start = sys_atom_starts[sid]
        sys_end = sys_atom_ends[sid]
        ri = pos[i]
        qi = charges[i]
        sig_i = sigmas[i]
        eps_i = epsilons[i]
        s_ptr = skip_starts[i]
        s_end = skip_ends[i]

        fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
        e_lj = scalar_t(0.0)
        e_coul = scalar_t(0.0)

        for j in range(sys_start, sys_end):
            while s_ptr < s_end and skip_neighbors[s_ptr] < j:
                s_ptr = s_ptr + 1
            if s_ptr < s_end and skip_neighbors[s_ptr] == j:
                s_ptr = s_ptr + 1
                continue
            if j == i:
                continue
            d = pos[j] - ri
            if has_box != 0:
                d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            if (has_rc == 0 or r2 <= rc2) and r2 > scalar_t(0.0):
                r = wp.sqrt(r2)
                if r > scalar_t(0.0):
                    inv_r = scalar_t(1.0) / r
                    u = inv_r * d
                    kq = ke * (qi * charges[j])
                    if kq != scalar_t(0.0):
                        fi = fi - safe_scale_vec(kq / r2, u)
                        if compute_energy != 0 and j > i:
                            e_coul = e_coul + kq * inv_r
                    eps_j = epsilons[j]
                    sig_ij = scalar_t(0.5) * (sig_i + sigmas[j])
                    if eps_i > scalar_t(0.0) and eps_j > scalar_t(0.0) and sig_ij > scalar_t(0.0):
                        eps_ij = wp.sqrt(eps_i * eps_j)
                        sr = sig_ij * inv_r
                        sr2 = sr * sr
                        sr6 = sr2 * sr2 * sr2
                        lj_mag = (scalar_t(24.0) * eps_ij * inv_r * sr6) * (
                            scalar_t(2.0) * sr6 - scalar_t(1.0)
                        )
                        fi = fi - safe_scale_vec(lj_mag, u)
                        if compute_energy != 0 and j > i:
                            e_lj = e_lj + (scalar_t(4.0) * eps_ij * sr6) * (
                                sr6 - scalar_t(1.0)
                            )

        forces[i] = forces[i] + fi
        if compute_energy != 0:
            if e_lj != scalar_t(0.0):
                wp.atomic_add(term_energies, 3 * n_systems + sid, e_lj)
            if e_coul != scalar_t(0.0):
                wp.atomic_add(term_energies, 4 * n_systems + sid, e_coul)

    @wp.kernel(module=mod)
    def sum_terms_kernel(
        term_energies: wp.array(dtype=scalar_t),
        energy: wp.array(dtype=scalar_t),
        n_systems: wp.int32,
    ):
        b = wp.tid()
        if b >= n_systems:
            return
        energy[b] = (
            term_energies[b]
            + term_energies[n_systems + b]
            + term_energies[2 * n_systems + b]
            + term_energies[3 * n_systems + b]
            + term_energies[4 * n_systems + b]
            + term_energies[5 * n_systems + b]
            + term_energies[6 * n_systems + b]
        )

    # Energy-only AD kernels keep sqrt/acos/atan2 strictly inside non-degenerate branches
    # and use unconditional atomic_add so Warp Tape backward never encounters 0 * Inf = NaN.
    @wp.kernel(module=mod)
    def bond_energy_kernel(
        pos: wp.array(dtype=vec_t),
        bond_i: wp.array(dtype=wp.int32),
        bond_j: wp.array(dtype=wp.int32),
        bond_r0: wp.array(dtype=scalar_t),
        bond_k: wp.array(dtype=scalar_t),
        bond_sys_id: wp.array(dtype=wp.int32),
        term_energies: wp.array(dtype=scalar_t),
        n_bonds: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_bonds:
            return
        i = bond_i[tid]
        j = bond_j[tid]
        r0 = bond_r0[tid]
        k = bond_k[tid]
        sid = bond_sys_id[tid]

        d = pos[j] - pos[i]
        r2 = wp.dot(d, d)
        e = scalar_t(0.5) * k * r0 * r0
        if r2 > scalar_t(0.0):
            r = wp.sqrt(r2)
            dr = r - r0
            e = scalar_t(0.5) * k * dr * dr
        wp.atomic_add(term_energies, sid, e)

    @wp.kernel(module=mod)
    def angle_energy_kernel(
        pos: wp.array(dtype=vec_t),
        angle_i: wp.array(dtype=wp.int32),
        angle_j: wp.array(dtype=wp.int32),
        angle_k: wp.array(dtype=wp.int32),
        angle_theta0: wp.array(dtype=scalar_t),
        angle_k_theta: wp.array(dtype=scalar_t),
        angle_sys_id: wp.array(dtype=wp.int32),
        term_energies: wp.array(dtype=scalar_t),
        n_systems: wp.int32,
        n_angles: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_angles:
            return
        i = angle_i[tid]
        j = angle_j[tid]
        k = angle_k[tid]
        theta0 = angle_theta0[tid]
        k_theta = angle_k_theta[tid]
        sid = angle_sys_id[tid]

        u = pos[i] - pos[j]
        v = pos[k] - pos[j]
        nu2 = wp.dot(u, u)
        nv2 = wp.dot(v, v)
        e = scalar_t(0.0)
        if nu2 > scalar_t(0.0) and nv2 > scalar_t(0.0):
            nu = wp.sqrt(nu2)
            nv = wp.sqrt(nv2)
            if nu > scalar_t(0.0) and nv > scalar_t(0.0):
                u_hat = (scalar_t(1.0) / nu) * u
                v_hat = (scalar_t(1.0) / nv) * v
                dot_hat = wp.dot(u_hat, v_hat)
                cross_hat = wp.cross(u_hat, v_hat)
                cross2 = wp.dot(cross_hat, cross_hat)
                if cross2 > scalar_t(1.0e-24):
                    s = wp.sqrt(cross2)
                    theta = angle_atan2(s, dot_hat)
                    dtheta = theta - theta0
                    e = scalar_t(0.5) * k_theta * dtheta * dtheta
                else:
                    theta = detached_angle_theta(cross2, dot_hat)
                    dtheta = theta - theta0
                    e = scalar_t(0.5) * k_theta * dtheta * dtheta
        wp.atomic_add(term_energies, n_systems + sid, e)

    @wp.kernel(module=mod)
    def dihedral_energy_kernel(
        pos: wp.array(dtype=vec_t),
        dih_i: wp.array(dtype=wp.int32),
        dih_j: wp.array(dtype=wp.int32),
        dih_k: wp.array(dtype=wp.int32),
        dih_l: wp.array(dtype=wp.int32),
        dih_n: wp.array(dtype=wp.int32),
        dih_phase: wp.array(dtype=scalar_t),
        dih_k_phi: wp.array(dtype=scalar_t),
        dih_sys_id: wp.array(dtype=wp.int32),
        term_energies: wp.array(dtype=scalar_t),
        n_systems: wp.int32,
        n_dihedrals: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_dihedrals:
            return
        i = dih_i[tid]
        j = dih_j[tid]
        k = dih_k[tid]
        l_idx = dih_l[tid]
        n_mult = scalar_t(dih_n[tid])
        phase = dih_phase[tid]
        k_phi = dih_k_phi[tid]
        sid = dih_sys_id[tid]

        b1 = pos[j] - pos[i]
        b2 = pos[k] - pos[j]
        b3 = pos[l_idx] - pos[k]
        inv_s1 = detached_inv_inf_norm(b1)
        inv_s2 = detached_inv_inf_norm(b2)
        inv_s3 = detached_inv_inf_norm(b3)
        e = scalar_t(0.0)
        if inv_s1 > scalar_t(0.0) and inv_s2 > scalar_t(0.0) and inv_s3 > scalar_t(0.0):
            b1_s = inv_s1 * b1
            b2_s = inv_s2 * b2
            b3_s = inv_s3 * b3
            m = wp.cross(b1_s, b2_s)
            nv = wp.cross(b2_s, b3_s)
            nb2_sq = wp.dot(b2_s, b2_s)
            m_sq = wp.dot(m, m)
            n_sq = wp.dot(nv, nv)
            if dihedral_noncollinear(b1_s, b3_s, nb2_sq, m_sq, n_sq) != 0:
                nb2 = wp.sqrt(nb2_sq)
                b2_hat = (scalar_t(1.0) / nb2) * b2_s
                # Normalize plane normals so (x, y) stays on the unit circle during wp.atan2 AD.
                m_hat = (scalar_t(1.0) / wp.sqrt(m_sq)) * m
                n_hat = (scalar_t(1.0) / wp.sqrt(n_sq)) * nv
                x = wp.dot(m_hat, n_hat)
                y = wp.dot(b2_hat, wp.cross(m_hat, n_hat))
                if x != scalar_t(0.0) or y != scalar_t(0.0):
                    phi = wp.atan2(y, x)
                    arg = n_mult * phi - phase
                    e = k_phi * (scalar_t(1.0) + wp.cos(arg))
        wp.atomic_add(term_energies, 2 * n_systems + sid, e)

    @wp.kernel(module=mod)
    def pair14_energy_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        sigmas: wp.array(dtype=scalar_t),
        epsilons: wp.array(dtype=scalar_t),
        pair14_i: wp.array(dtype=wp.int32),
        pair14_j: wp.array(dtype=wp.int32),
        pair14_sys_id: wp.array(dtype=wp.int32),
        term_energies: wp.array(dtype=scalar_t),
        ke: scalar_t,
        lj14_scale: scalar_t,
        coul14_scale: scalar_t,
        has_box: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_systems: wp.int32,
        n_pairs14: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_pairs14:
            return
        i = pair14_i[tid]
        j = pair14_j[tid]
        sid = pair14_sys_id[tid]
        d = pos[j] - pos[i]
        if has_box != 0:
            d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
        r2 = wp.dot(d, d)
        e_lj = scalar_t(0.0)
        e_coul = scalar_t(0.0)
        if r2 > scalar_t(0.0):
            r = wp.sqrt(r2)
            if r > scalar_t(0.0):
                inv_r = scalar_t(1.0) / r
                kq = ke * (coul14_scale * (charges[i] * charges[j]))
                if kq != scalar_t(0.0):
                    e_coul = kq * inv_r
                ei = epsilons[i]
                ej = epsilons[j]
                sig = scalar_t(0.5) * (sigmas[i] + sigmas[j])
                if (
                    ei > scalar_t(0.0)
                    and ej > scalar_t(0.0)
                    and sig > scalar_t(0.0)
                    and lj14_scale != scalar_t(0.0)
                ):
                    eps14 = lj14_scale * wp.sqrt(ei * ej)
                    sr = sig * inv_r
                    sr2 = sr * sr
                    sr6 = sr2 * sr2 * sr2
                    e_lj = (scalar_t(4.0) * eps14 * sr6) * (sr6 - scalar_t(1.0))
        wp.atomic_add(term_energies, 5 * n_systems + sid, e_lj)
        wp.atomic_add(term_energies, 6 * n_systems + sid, e_coul)

    @wp.kernel(module=mod)
    def nonbonded_energy_kernel(
        pos: wp.array(dtype=vec_t),
        charges: wp.array(dtype=scalar_t),
        sigmas: wp.array(dtype=scalar_t),
        epsilons: wp.array(dtype=scalar_t),
        sys_atom_ends: wp.array(dtype=wp.int32),
        atom_sys_id: wp.array(dtype=wp.int32),
        skip_starts: wp.array(dtype=wp.int32),
        skip_ends: wp.array(dtype=wp.int32),
        skip_neighbors: wp.array(dtype=wp.int32),
        term_energies: wp.array(dtype=scalar_t),
        ke: scalar_t,
        rc2: scalar_t,
        has_rc: wp.int32,
        has_box: wp.int32,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_systems: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        sid = atom_sys_id[i]
        sys_end = sys_atom_ends[sid]
        ri = pos[i]
        qi = charges[i]
        sig_i = sigmas[i]
        eps_i = epsilons[i]
        s_ptr = skip_starts[i]
        s_end = skip_ends[i]

        e_lj = scalar_t(0.0)
        e_coul = scalar_t(0.0)

        for j in range(i + 1, sys_end):
            if is_excluded(skip_neighbors, s_ptr, s_end, j) == 0:
                d = pos[j] - ri
                if has_box != 0:
                    d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
                r2 = wp.dot(d, d)
                if (has_rc == 0 or r2 <= rc2) and r2 > scalar_t(0.0):
                    r = wp.sqrt(r2)
                    if r > scalar_t(0.0):
                        inv_r = scalar_t(1.0) / r
                        kq = ke * (qi * charges[j])
                        if kq != scalar_t(0.0):
                            e_coul = e_coul + kq * inv_r
                        eps_j = epsilons[j]
                        sig_ij = scalar_t(0.5) * (sig_i + sigmas[j])
                        if (
                            eps_i > scalar_t(0.0)
                            and eps_j > scalar_t(0.0)
                            and sig_ij > scalar_t(0.0)
                        ):
                            eps_ij = wp.sqrt(eps_i * eps_j)
                            sr = sig_ij * inv_r
                            sr2 = sr * sr
                            sr6 = sr2 * sr2 * sr2
                            e_lj = e_lj + (scalar_t(4.0) * eps_ij * sr6) * (
                                sr6 - scalar_t(1.0)
                            )

        wp.atomic_add(term_energies, 3 * n_systems + sid, e_lj)
        wp.atomic_add(term_energies, 4 * n_systems + sid, e_coul)

    bond_det_kernel = None
    angle_det_kernel = None
    dihedral_det_kernel = None
    pair14_det_kernel = None
    gather_forces_kernel = None
    nonbonded_det_kernel = None
    sum_terms_det_kernel = None

    if suffix == "f64":
        # Non-atomic per-term slot + CSR gather kernels prevent CUDA atomicAdd ULP nondeterminism.
        @wp.kernel(module=mod)
        def bond_det_kernel(
            pos: wp.array(dtype=vec_t),
            bond_i: wp.array(dtype=wp.int32),
            bond_j: wp.array(dtype=wp.int32),
            bond_r0: wp.array(dtype=scalar_t),
            bond_k: wp.array(dtype=scalar_t),
            slot_forces: wp.array(dtype=vec_t),
            bond_energies: wp.array(dtype=scalar_t),
            compute_energy: wp.int32,
            n_bonds: wp.int32,
        ):
            tid = wp.tid()
            if tid >= n_bonds:
                return
            i = bond_i[tid]
            j = bond_j[tid]
            r0 = bond_r0[tid]
            k = bond_k[tid]

            d = pos[j] - pos[i]
            r2 = wp.dot(d, d)
            e = scalar_t(0.5) * k * r0 * r0
            fij = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            if r2 > scalar_t(0.0):
                r = wp.sqrt(r2)
                if r > scalar_t(0.0):
                    dr = r - r0
                    e = scalar_t(0.5) * k * dr * dr
                    coeff = k * dr / r
                    if wp.isfinite(coeff):
                        fij = safe_scale_vec(coeff, d)
                    else:
                        fij = safe_scale_vec(k * dr, (scalar_t(1.0) / r) * d)
            slot_forces[2 * tid] = fij
            slot_forces[2 * tid + 1] = -fij
            if compute_energy != 0:
                bond_energies[tid] = e

        @wp.kernel(module=mod)
        def angle_det_kernel(
            pos: wp.array(dtype=vec_t),
            angle_i: wp.array(dtype=wp.int32),
            angle_j: wp.array(dtype=wp.int32),
            angle_k: wp.array(dtype=wp.int32),
            angle_theta0: wp.array(dtype=scalar_t),
            angle_k_theta: wp.array(dtype=scalar_t),
            slot_forces: wp.array(dtype=vec_t),
            angle_energies: wp.array(dtype=scalar_t),
            slot_offset: wp.int32,
            compute_energy: wp.int32,
            n_angles: wp.int32,
        ):
            tid = wp.tid()
            if tid >= n_angles:
                return
            i = angle_i[tid]
            j = angle_j[tid]
            k = angle_k[tid]
            theta0 = angle_theta0[tid]
            k_theta = angle_k_theta[tid]

            u = pos[i] - pos[j]
            v = pos[k] - pos[j]
            nu2 = wp.dot(u, u)
            nv2 = wp.dot(v, v)
            e = scalar_t(0.0)
            fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            fj = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            fk = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            if nu2 > scalar_t(0.0) and nv2 > scalar_t(0.0):
                nu = wp.sqrt(nu2)
                nv = wp.sqrt(nv2)
                if nu > scalar_t(0.0) and nv > scalar_t(0.0):
                    inv_nu = scalar_t(1.0) / nu
                    inv_nv = scalar_t(1.0) / nv
                    u_hat = inv_nu * u
                    v_hat = inv_nv * v
                    dot_hat = wp.dot(u_hat, v_hat)
                    cross_hat = wp.cross(u_hat, v_hat)
                    cross2 = wp.dot(cross_hat, cross_hat)
                    if cross2 > scalar_t(0.0):
                        s = wp.sqrt(cross2)
                        theta = angle_atan2(s, dot_hat)
                    else:
                        theta = scalar_t(0.0)
                        if dot_hat < scalar_t(0.0):
                            theta = scalar_t(_PI)
                        s = scalar_t(0.0)
                    dtheta = theta - theta0
                    if compute_energy != 0:
                        e = scalar_t(0.5) * k_theta * dtheta * dtheta
                    if s > scalar_t(1.0e-12):
                        c_hat = (scalar_t(1.0) / s) * cross_hat
                        kd = k_theta * dtheta
                        fi = safe_scale_vec(-kd * inv_nu, wp.cross(u_hat, c_hat))
                        fk = safe_scale_vec(kd * inv_nv, wp.cross(v_hat, c_hat))
                        fj = -(fi + fk)
            base = slot_offset + 3 * tid
            slot_forces[base] = fi
            slot_forces[base + 1] = fj
            slot_forces[base + 2] = fk
            if compute_energy != 0:
                angle_energies[tid] = e

        @wp.kernel(module=mod)
        def dihedral_det_kernel(
            pos: wp.array(dtype=vec_t),
            dih_i: wp.array(dtype=wp.int32),
            dih_j: wp.array(dtype=wp.int32),
            dih_k: wp.array(dtype=wp.int32),
            dih_l: wp.array(dtype=wp.int32),
            dih_n: wp.array(dtype=wp.int32),
            dih_phase: wp.array(dtype=scalar_t),
            dih_k_phi: wp.array(dtype=scalar_t),
            slot_forces: wp.array(dtype=vec_t),
            dihedral_energies: wp.array(dtype=scalar_t),
            slot_offset: wp.int32,
            compute_energy: wp.int32,
            n_dihedrals: wp.int32,
        ):
            tid = wp.tid()
            if tid >= n_dihedrals:
                return
            i = dih_i[tid]
            j = dih_j[tid]
            k = dih_k[tid]
            l_idx = dih_l[tid]
            n_mult = scalar_t(dih_n[tid])
            phase = dih_phase[tid]
            k_phi = dih_k_phi[tid]

            b1 = pos[j] - pos[i]
            b2 = pos[k] - pos[j]
            b3 = pos[l_idx] - pos[k]
            inv_s1 = detached_inv_inf_norm(b1)
            inv_s2 = detached_inv_inf_norm(b2)
            inv_s3 = detached_inv_inf_norm(b3)
            e = scalar_t(0.0)
            f0 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            f1 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            f2 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            f3 = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            if inv_s1 > scalar_t(0.0) and inv_s2 > scalar_t(0.0) and inv_s3 > scalar_t(0.0):
                b1_s = inv_s1 * b1
                b2_s = inv_s2 * b2
                b3_s = inv_s3 * b3
                m = wp.cross(b1_s, b2_s)
                nv = wp.cross(b2_s, b3_s)
                nb2_sq = wp.dot(b2_s, b2_s)
                m_sq = wp.dot(m, m)
                n_sq = wp.dot(nv, nv)
                if dihedral_noncollinear(b1_s, b3_s, nb2_sq, m_sq, n_sq) != 0:
                    nb2 = wp.sqrt(nb2_sq)
                    b2_hat = (scalar_t(1.0) / nb2) * b2_s
                    inv_m = scalar_t(1.0) / wp.sqrt(m_sq)
                    inv_n = scalar_t(1.0) / wp.sqrt(n_sq)
                    m_hat = inv_m * m
                    n_hat = inv_n * nv
                    x = wp.dot(m_hat, n_hat)
                    y = wp.dot(b2_hat, wp.cross(m_hat, n_hat))
                    phi = wp.atan2(y, x)
                    arg = n_mult * phi - phase
                    if compute_energy != 0:
                        e = k_phi * (scalar_t(1.0) + wp.cos(arg))
                    dudphi = -k_phi * n_mult * wp.sin(arg)
                    f0_s = (dudphi * nb2 * inv_m) * m_hat
                    f3_s = (-dudphi * nb2 * inv_n) * n_hat
                    f0 = safe_scale_vec(inv_s1, f0_s)
                    f3 = safe_scale_vec(inv_s3, f3_s)
                    f_mid = safe_scale_vec(
                        inv_s2,
                        (-wp.dot(b1_s, b2_s) / nb2_sq) * f0_s
                        + (wp.dot(b3_s, b2_s) / nb2_sq) * f3_s,
                    )
                    f1 = -f0 + f_mid
                    f2 = -(f_mid + f3)
            base = slot_offset + 4 * tid
            slot_forces[base] = f0
            slot_forces[base + 1] = f1
            slot_forces[base + 2] = f2
            slot_forces[base + 3] = f3
            if compute_energy != 0:
                dihedral_energies[tid] = e

        @wp.kernel(module=mod)
        def pair14_det_kernel(
            pos: wp.array(dtype=vec_t),
            charges: wp.array(dtype=scalar_t),
            sigmas: wp.array(dtype=scalar_t),
            epsilons: wp.array(dtype=scalar_t),
            pair14_i: wp.array(dtype=wp.int32),
            pair14_j: wp.array(dtype=wp.int32),
            slot_forces: wp.array(dtype=vec_t),
            pair14_lj_energies: wp.array(dtype=scalar_t),
            pair14_coul_energies: wp.array(dtype=scalar_t),
            ke: scalar_t,
            lj14_scale: scalar_t,
            coul14_scale: scalar_t,
            has_box: wp.int32,
            lx: scalar_t,
            ly: scalar_t,
            lz: scalar_t,
            inv_lx: scalar_t,
            inv_ly: scalar_t,
            inv_lz: scalar_t,
            slot_offset: wp.int32,
            compute_energy: wp.int32,
            n_pairs14: wp.int32,
        ):
            tid = wp.tid()
            if tid >= n_pairs14:
                return
            i = pair14_i[tid]
            j = pair14_j[tid]
            d = pos[j] - pos[i]
            if has_box != 0:
                d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
            r2 = wp.dot(d, d)
            fij = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            e_lj = scalar_t(0.0)
            e_coul = scalar_t(0.0)
            if r2 > scalar_t(0.0):
                r = wp.sqrt(r2)
                if r > scalar_t(0.0):
                    inv_r = scalar_t(1.0) / r
                    u = inv_r * d
                    kq = ke * (coul14_scale * (charges[i] * charges[j]))
                    if kq != scalar_t(0.0):
                        fij = -safe_scale_vec(kq / r2, u)
                        e_coul = kq * inv_r
                    ei = epsilons[i]
                    ej = epsilons[j]
                    sig = scalar_t(0.5) * (sigmas[i] + sigmas[j])
                    if (
                        ei > scalar_t(0.0)
                        and ej > scalar_t(0.0)
                        and sig > scalar_t(0.0)
                        and lj14_scale != scalar_t(0.0)
                    ):
                        eps14 = lj14_scale * wp.sqrt(ei * ej)
                        sr = sig * inv_r
                        sr2 = sr * sr
                        sr6 = sr2 * sr2 * sr2
                        lj_mag = (scalar_t(24.0) * eps14 * inv_r * sr6) * (
                            scalar_t(2.0) * sr6 - scalar_t(1.0)
                        )
                        fij = fij - safe_scale_vec(lj_mag, u)
                        e_lj = (scalar_t(4.0) * eps14 * sr6) * (sr6 - scalar_t(1.0))
            base = slot_offset + 2 * tid
            slot_forces[base] = fij
            slot_forces[base + 1] = -fij
            if compute_energy != 0:
                pair14_lj_energies[tid] = e_lj
                pair14_coul_energies[tid] = e_coul

        @wp.kernel(module=mod)
        def gather_forces_kernel(
            force_csr_starts: wp.array(dtype=wp.int32),
            force_csr_ends: wp.array(dtype=wp.int32),
            force_csr_slots: wp.array(dtype=wp.int32),
            slot_forces: wp.array(dtype=vec_t),
            forces: wp.array(dtype=vec_t),
            n_atoms: wp.int32,
        ):
            i = wp.tid()
            if i >= n_atoms:
                return
            s0 = force_csr_starts[i]
            s1 = force_csr_ends[i]
            fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            for p in range(s0, s1):
                fi = fi + slot_forces[force_csr_slots[p]]
            forces[i] = fi

        @wp.kernel(module=mod)
        def nonbonded_det_kernel(
            pos: wp.array(dtype=vec_t),
            charges: wp.array(dtype=scalar_t),
            sigmas: wp.array(dtype=scalar_t),
            epsilons: wp.array(dtype=scalar_t),
            sys_atom_starts: wp.array(dtype=wp.int32),
            sys_atom_ends: wp.array(dtype=wp.int32),
            atom_sys_id: wp.array(dtype=wp.int32),
            skip_starts: wp.array(dtype=wp.int32),
            skip_ends: wp.array(dtype=wp.int32),
            skip_neighbors: wp.array(dtype=wp.int32),
            forces: wp.array(dtype=vec_t),
            nb_lj_energies: wp.array(dtype=scalar_t),
            nb_coul_energies: wp.array(dtype=scalar_t),
            ke: scalar_t,
            rc2: scalar_t,
            has_rc: wp.int32,
            has_box: wp.int32,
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
            sid = atom_sys_id[i]
            sys_start = sys_atom_starts[sid]
            sys_end = sys_atom_ends[sid]
            ri = pos[i]
            qi = charges[i]
            sig_i = sigmas[i]
            eps_i = epsilons[i]
            s_ptr = skip_starts[i]
            s_end = skip_ends[i]

            fi = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))
            e_lj = scalar_t(0.0)
            e_coul = scalar_t(0.0)

            for j in range(sys_start, sys_end):
                while s_ptr < s_end and skip_neighbors[s_ptr] < j:
                    s_ptr = s_ptr + 1
                if s_ptr < s_end and skip_neighbors[s_ptr] == j:
                    s_ptr = s_ptr + 1
                    continue
                if j == i:
                    continue
                d = pos[j] - ri
                if has_box != 0:
                    d = min_image_vec3(d, lx, ly, lz, inv_lx, inv_ly, inv_lz)
                r2 = wp.dot(d, d)
                if (has_rc == 0 or r2 <= rc2) and r2 > scalar_t(0.0):
                    r = wp.sqrt(r2)
                    if r > scalar_t(0.0):
                        inv_r = scalar_t(1.0) / r
                        u = inv_r * d
                        kq = ke * (qi * charges[j])
                        if kq != scalar_t(0.0):
                            fi = fi - safe_scale_vec(kq / r2, u)
                            if compute_energy != 0 and j > i:
                                e_coul = e_coul + kq * inv_r
                        eps_j = epsilons[j]
                        sig_ij = scalar_t(0.5) * (sig_i + sigmas[j])
                        if (
                            eps_i > scalar_t(0.0)
                            and eps_j > scalar_t(0.0)
                            and sig_ij > scalar_t(0.0)
                        ):
                            eps_ij = wp.sqrt(eps_i * eps_j)
                            sr = sig_ij * inv_r
                            sr2 = sr * sr
                            sr6 = sr2 * sr2 * sr2
                            lj_mag = (scalar_t(24.0) * eps_ij * inv_r * sr6) * (
                                scalar_t(2.0) * sr6 - scalar_t(1.0)
                            )
                            fi = fi - safe_scale_vec(lj_mag, u)
                            if compute_energy != 0 and j > i:
                                e_lj = e_lj + (scalar_t(4.0) * eps_ij * sr6) * (
                                    sr6 - scalar_t(1.0)
                                )

            forces[i] = forces[i] + fi
            if compute_energy != 0:
                nb_lj_energies[i] = e_lj
                nb_coul_energies[i] = e_coul

        @wp.kernel(module=mod)
        def sum_terms_det_kernel(
            sys_atom_starts: wp.array(dtype=wp.int32),
            sys_atom_ends: wp.array(dtype=wp.int32),
            sys_bond_starts: wp.array(dtype=wp.int32),
            sys_bond_ends: wp.array(dtype=wp.int32),
            sys_angle_starts: wp.array(dtype=wp.int32),
            sys_angle_ends: wp.array(dtype=wp.int32),
            sys_dihedral_starts: wp.array(dtype=wp.int32),
            sys_dihedral_ends: wp.array(dtype=wp.int32),
            sys_pair14_starts: wp.array(dtype=wp.int32),
            sys_pair14_ends: wp.array(dtype=wp.int32),
            bond_energies: wp.array(dtype=scalar_t),
            angle_energies: wp.array(dtype=scalar_t),
            dihedral_energies: wp.array(dtype=scalar_t),
            nb_lj_energies: wp.array(dtype=scalar_t),
            nb_coul_energies: wp.array(dtype=scalar_t),
            pair14_lj_energies: wp.array(dtype=scalar_t),
            pair14_coul_energies: wp.array(dtype=scalar_t),
            term_energies: wp.array(dtype=scalar_t),
            energy: wp.array(dtype=scalar_t),
            n_systems: wp.int32,
            write_total_energy: wp.int32,
        ):
            b = wp.tid()
            if b >= n_systems:
                return
            eb = scalar_t(0.0)
            for idx in range(sys_bond_starts[b], sys_bond_ends[b]):
                eb = eb + bond_energies[idx]
            ea = scalar_t(0.0)
            for idx in range(sys_angle_starts[b], sys_angle_ends[b]):
                ea = ea + angle_energies[idx]
            ed = scalar_t(0.0)
            for idx in range(sys_dihedral_starts[b], sys_dihedral_ends[b]):
                ed = ed + dihedral_energies[idx]
            elj = scalar_t(0.0)
            ec = scalar_t(0.0)
            for idx in range(sys_atom_starts[b], sys_atom_ends[b]):
                elj = elj + nb_lj_energies[idx]
                ec = ec + nb_coul_energies[idx]
            e14_lj = scalar_t(0.0)
            e14_c = scalar_t(0.0)
            for idx in range(sys_pair14_starts[b], sys_pair14_ends[b]):
                e14_lj = e14_lj + pair14_lj_energies[idx]
                e14_c = e14_c + pair14_coul_energies[idx]
            term_energies[b] = eb
            term_energies[n_systems + b] = ea
            term_energies[2 * n_systems + b] = ed
            term_energies[3 * n_systems + b] = elj
            term_energies[4 * n_systems + b] = ec
            term_energies[5 * n_systems + b] = e14_lj
            term_energies[6 * n_systems + b] = e14_c
            if write_total_energy != 0:
                energy[b] = eb + ea + ed + elj + ec + e14_lj + e14_c

    return AmberKernels(
        bond_kernel=bond_kernel,
        angle_kernel=angle_kernel,
        dihedral_kernel=dihedral_kernel,
        pair14_kernel=pair14_kernel,
        nonbonded_kernel=nonbonded_kernel,
        sum_terms_kernel=sum_terms_kernel,
        bond_energy_kernel=bond_energy_kernel,
        angle_energy_kernel=angle_energy_kernel,
        dihedral_energy_kernel=dihedral_energy_kernel,
        pair14_energy_kernel=pair14_energy_kernel,
        nonbonded_energy_kernel=nonbonded_energy_kernel,
        bond_det_kernel=bond_det_kernel,
        angle_det_kernel=angle_det_kernel,
        dihedral_det_kernel=dihedral_det_kernel,
        pair14_det_kernel=pair14_det_kernel,
        gather_forces_kernel=gather_forces_kernel,
        nonbonded_det_kernel=nonbonded_det_kernel,
        sum_terms_det_kernel=sum_terms_det_kernel,
    )


def get_amber_kernels(dtype: DTypeLike = np.float64) -> AmberKernels:
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return make_amber_kernels(scalar_t, vec_t, suffix)


def _extract_terms_dict(term_arr: np.ndarray) -> dict[str, float]:
    return {name: float(term_arr[idx, 0]) for idx, name in enumerate(AMBER_TERM_NAMES)}


def _extract_batch_terms_dict(term_arr: np.ndarray) -> dict[str, np.ndarray]:
    return {name: term_arr[idx].copy() for idx, name in enumerate(AMBER_TERM_NAMES)}


def _validate_wp_device(
    buffers: AmberBuffers,
    pos_wp: wp.array,
    device: str | None,
    *,
    forces_wp: wp.array | None = None,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
) -> str:
    buf_dev = str(wp.get_device(buffers.device))
    if str(pos_wp.device) != buf_dev:
        raise ValueError(
            f"pos_wp device {pos_wp.device} does not match buffers device {buf_dev}."
        )
    dev = buf_dev if device is None else str(wp.get_device(device))
    if dev != buf_dev:
        raise ValueError(f"requested device {dev} does not match buffers device {buf_dev}.")
    if forces_wp is not None and str(forces_wp.device) != buf_dev:
        raise ValueError(
            f"forces_wp device {forces_wp.device} does not match buffers device {buf_dev}."
        )
    if energy_wp is not None and str(energy_wp.device) != buf_dev:
        raise ValueError(
            f"energy_wp device {energy_wp.device} does not match buffers device {buf_dev}."
        )
    if term_energies_wp is not None and str(term_energies_wp.device) != buf_dev:
        raise ValueError(
            f"term_energies_wp device {term_energies_wp.device} does not match buffers device {buf_dev}."
        )
    return dev


def amber_energy_forces_wp(
    pos_wp: wp.array,
    buffers: AmberBuffers,
    *,
    forces_wp: wp.array | None = None,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
    box: BoxLike | None = None,
    rc: float | None = None,
    compute_energy: bool = True,
    compute_terms: bool = True,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> None:
    """Evaluate AMBER forces (and optionally energies) on resident GPU arrays."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    if np_dtype != buffers.dtype:
        raise ValueError(
            f"pos_wp dtype {np_dtype} does not match buffers dtype {buffers.dtype}."
        )
    dev = _validate_wp_device(
        buffers,
        pos_wp,
        device,
        forces_wp=forces_wp,
        energy_wp=energy_wp,
        term_energies_wp=term_energies_wp,
    )
    n_atoms = len(pos_wp)
    if n_atoms != buffers.n_atoms:
        raise ValueError(f"pos_wp length {n_atoms} != buffers.n_atoms {buffers.n_atoms}.")
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t, expected_len=buffers.n_atoms)

    f_wp = buffers.forces if forces_wp is None else forces_wp
    validate_wp_array(f_wp, name="forces_wp", device=dev, dtype=vec_t, expected_len=n_atoms)

    e_wp = buffers.energy if energy_wp is None else energy_wp
    t_wp = buffers.term_energies if term_energies_wp is None else term_energies_wp
    validate_wp_array(
        e_wp, name="energy_wp", device=dev, dtype=scalar_t, expected_len=buffers.n_systems
    )
    validate_wp_array(
        t_wp,
        name="term_energies_wp",
        device=dev,
        dtype=scalar_t,
        expected_len=7 * buffers.n_systems,
    )

    has_rc, rc_f = _validate_rc(rc)
    has_box, lx, ly, lz, inv_lx, inv_ly, inv_lz = _validate_box_params(box)

    if n_atoms > 0:
        f_wp.zero_()
    compute_any_e = bool(compute_energy or compute_terms)
    if compute_any_e:
        t_wp.zero_()

    if n_atoms == 0:
        if compute_energy:
            e_wp.zero_()
        return

    kernels = get_amber_kernels(np_dtype)
    compute_e_i = 1 if compute_any_e else 0
    b_cnt = buffers.n_systems

    if np_dtype == np.float64 and buffers.force_csr_starts is not None:
        assert (
            buffers.force_csr_ends is not None
            and buffers.force_csr_slots is not None
            and buffers.slot_forces is not None
            and buffers.sys_bond_starts is not None
            and buffers.sys_bond_ends is not None
            and buffers.sys_angle_starts is not None
            and buffers.sys_angle_ends is not None
            and buffers.sys_dihedral_starts is not None
            and buffers.sys_dihedral_ends is not None
            and buffers.sys_pair14_starts is not None
            and buffers.sys_pair14_ends is not None
            and buffers.bond_energies_buf is not None
            and buffers.angle_energies_buf is not None
            and buffers.dihedral_energies_buf is not None
            and buffers.pair14_lj_energies_buf is not None
            and buffers.pair14_coul_energies_buf is not None
            and buffers.nb_lj_energies_buf is not None
            and buffers.nb_coul_energies_buf is not None
        )
        if buffers.n_bonds > 0:
            wp.launch(
                kernels.bond_det_kernel,
                dim=buffers.n_bonds,
                inputs=[
                    pos_wp,
                    buffers.bond_i,
                    buffers.bond_j,
                    buffers.bond_r0,
                    buffers.bond_k,
                    buffers.slot_forces,
                    buffers.bond_energies_buf,
                    compute_e_i,
                    buffers.n_bonds,
                ],
                device=dev,
            )

        if buffers.n_angles > 0:
            wp.launch(
                kernels.angle_det_kernel,
                dim=buffers.n_angles,
                inputs=[
                    pos_wp,
                    buffers.angle_i,
                    buffers.angle_j,
                    buffers.angle_k,
                    buffers.angle_theta0,
                    buffers.angle_k_theta,
                    buffers.slot_forces,
                    buffers.angle_energies_buf,
                    buffers.angle_slot_offset,
                    compute_e_i,
                    buffers.n_angles,
                ],
                device=dev,
            )

        if buffers.n_dihedrals > 0:
            wp.launch(
                kernels.dihedral_det_kernel,
                dim=buffers.n_dihedrals,
                inputs=[
                    pos_wp,
                    buffers.dihedral_i,
                    buffers.dihedral_j,
                    buffers.dihedral_k,
                    buffers.dihedral_l,
                    buffers.dihedral_n,
                    buffers.dihedral_phase,
                    buffers.dihedral_k_phi,
                    buffers.slot_forces,
                    buffers.dihedral_energies_buf,
                    buffers.dihedral_slot_offset,
                    compute_e_i,
                    buffers.n_dihedrals,
                ],
                device=dev,
            )

        if buffers.n_pairs14 > 0:
            wp.launch(
                kernels.pair14_det_kernel,
                dim=buffers.n_pairs14,
                inputs=[
                    pos_wp,
                    buffers.charges,
                    buffers.sigmas,
                    buffers.epsilons,
                    buffers.pair14_i,
                    buffers.pair14_j,
                    buffers.slot_forces,
                    buffers.pair14_lj_energies_buf,
                    buffers.pair14_coul_energies_buf,
                    scalar_t(buffers.coulomb_const),
                    scalar_t(buffers.lj14_scale),
                    scalar_t(buffers.coulomb14_scale),
                    has_box,
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    buffers.pair14_slot_offset,
                    compute_e_i,
                    buffers.n_pairs14,
                ],
                device=dev,
            )

        if buffers.n_force_slots > 0:
            wp.launch(
                kernels.gather_forces_kernel,
                dim=n_atoms,
                inputs=[
                    buffers.force_csr_starts,
                    buffers.force_csr_ends,
                    buffers.force_csr_slots,
                    buffers.slot_forces,
                    f_wp,
                    n_atoms,
                ],
                device=dev,
            )

        wp.launch(
            kernels.nonbonded_det_kernel,
            dim=n_atoms,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.sigmas,
                buffers.epsilons,
                buffers.sys_atom_starts,
                buffers.sys_atom_ends,
                buffers.atom_sys_id,
                buffers.skip_starts,
                buffers.skip_ends,
                buffers.skip_neighbors,
                f_wp,
                buffers.nb_lj_energies_buf,
                buffers.nb_coul_energies_buf,
                scalar_t(buffers.coulomb_const),
                scalar_t(rc_f * rc_f),
                has_rc,
                has_box,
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

        if compute_any_e:
            wp.launch(
                kernels.sum_terms_det_kernel,
                dim=b_cnt,
                inputs=[
                    buffers.sys_atom_starts,
                    buffers.sys_atom_ends,
                    buffers.sys_bond_starts,
                    buffers.sys_bond_ends,
                    buffers.sys_angle_starts,
                    buffers.sys_angle_ends,
                    buffers.sys_dihedral_starts,
                    buffers.sys_dihedral_ends,
                    buffers.sys_pair14_starts,
                    buffers.sys_pair14_ends,
                    buffers.bond_energies_buf,
                    buffers.angle_energies_buf,
                    buffers.dihedral_energies_buf,
                    buffers.nb_lj_energies_buf,
                    buffers.nb_coul_energies_buf,
                    buffers.pair14_lj_energies_buf,
                    buffers.pair14_coul_energies_buf,
                    t_wp,
                    e_wp,
                    b_cnt,
                    1 if compute_energy else 0,
                ],
                device=dev,
            )
        return

    if buffers.n_bonds > 0:
        wp.launch(
            kernels.bond_kernel,
            dim=buffers.n_bonds,
            inputs=[
                pos_wp,
                buffers.bond_i,
                buffers.bond_j,
                buffers.bond_r0,
                buffers.bond_k,
                buffers.bond_sys_id,
                f_wp,
                t_wp,
                compute_e_i,
                buffers.n_bonds,
            ],
            device=dev,
        )

    if buffers.n_angles > 0:
        wp.launch(
            kernels.angle_kernel,
            dim=buffers.n_angles,
            inputs=[
                pos_wp,
                buffers.angle_i,
                buffers.angle_j,
                buffers.angle_k,
                buffers.angle_theta0,
                buffers.angle_k_theta,
                buffers.angle_sys_id,
                f_wp,
                t_wp,
                b_cnt,
                compute_e_i,
                buffers.n_angles,
            ],
            device=dev,
        )

    if buffers.n_dihedrals > 0:
        wp.launch(
            kernels.dihedral_kernel,
            dim=buffers.n_dihedrals,
            inputs=[
                pos_wp,
                buffers.dihedral_i,
                buffers.dihedral_j,
                buffers.dihedral_k,
                buffers.dihedral_l,
                buffers.dihedral_n,
                buffers.dihedral_phase,
                buffers.dihedral_k_phi,
                buffers.dihedral_sys_id,
                f_wp,
                t_wp,
                b_cnt,
                compute_e_i,
                buffers.n_dihedrals,
            ],
            device=dev,
        )

    if buffers.n_pairs14 > 0:
        wp.launch(
            kernels.pair14_kernel,
            dim=buffers.n_pairs14,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.sigmas,
                buffers.epsilons,
                buffers.pair14_i,
                buffers.pair14_j,
                buffers.pair14_sys_id,
                f_wp,
                t_wp,
                scalar_t(buffers.coulomb_const),
                scalar_t(buffers.lj14_scale),
                scalar_t(buffers.coulomb14_scale),
                has_box,
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                b_cnt,
                compute_e_i,
                buffers.n_pairs14,
            ],
            device=dev,
        )

    wp.launch(
        kernels.nonbonded_kernel,
        dim=n_atoms,
        inputs=[
            pos_wp,
            buffers.charges,
            buffers.sigmas,
            buffers.epsilons,
            buffers.sys_atom_starts,
            buffers.sys_atom_ends,
            buffers.atom_sys_id,
            buffers.skip_starts,
            buffers.skip_ends,
            buffers.skip_neighbors,
            f_wp,
            t_wp,
            scalar_t(buffers.coulomb_const),
            scalar_t(rc_f * rc_f),
            has_rc,
            has_box,
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            scalar_t(inv_lx),
            scalar_t(inv_ly),
            scalar_t(inv_lz),
            b_cnt,
            compute_e_i,
            n_atoms,
        ],
        device=dev,
    )

    if compute_energy:
        wp.launch(
            kernels.sum_terms_kernel,
            dim=b_cnt,
            inputs=[t_wp, e_wp, b_cnt],
            device=dev,
        )


def amber_energy_wp(
    pos_wp: wp.array,
    buffers: AmberBuffers,
    *,
    energy_wp: wp.array | None = None,
    term_energies_wp: wp.array | None = None,
    box: BoxLike | None = None,
    rc: float | None = None,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> wp.array:
    """Evaluate AD-safe AMBER total potential energy on resident GPU arrays."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    if np_dtype != buffers.dtype:
        raise ValueError(
            f"pos_wp dtype {np_dtype} does not match buffers dtype {buffers.dtype}."
        )
    dev = _validate_wp_device(
        buffers,
        pos_wp,
        device,
        energy_wp=energy_wp,
        term_energies_wp=term_energies_wp,
    )
    n_atoms = len(pos_wp)
    if n_atoms != buffers.n_atoms:
        raise ValueError(f"pos_wp length {n_atoms} != buffers.n_atoms {buffers.n_atoms}.")
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t, expected_len=buffers.n_atoms)

    if pos_wp.requires_grad:
        buffers.ensure_grad()

    e_wp = buffers.energy if energy_wp is None else energy_wp
    t_wp = buffers.term_energies if term_energies_wp is None else term_energies_wp
    validate_wp_array(
        e_wp, name="energy_wp", device=dev, dtype=scalar_t, expected_len=buffers.n_systems
    )
    validate_wp_array(
        t_wp,
        name="term_energies_wp",
        device=dev,
        dtype=scalar_t,
        expected_len=7 * buffers.n_systems,
    )

    has_rc, rc_f = _validate_rc(rc)
    has_box, lx, ly, lz, inv_lx, inv_ly, inv_lz = _validate_box_params(box)

    t_wp.zero_()
    if n_atoms == 0:
        e_wp.zero_()
        return e_wp

    kernels = get_amber_kernels(np_dtype)
    b_cnt = buffers.n_systems

    if buffers.n_bonds > 0:
        wp.launch(
            kernels.bond_energy_kernel,
            dim=buffers.n_bonds,
            inputs=[
                pos_wp,
                buffers.bond_i,
                buffers.bond_j,
                buffers.bond_r0,
                buffers.bond_k,
                buffers.bond_sys_id,
                t_wp,
                buffers.n_bonds,
            ],
            device=dev,
        )

    if buffers.n_angles > 0:
        wp.launch(
            kernels.angle_energy_kernel,
            dim=buffers.n_angles,
            inputs=[
                pos_wp,
                buffers.angle_i,
                buffers.angle_j,
                buffers.angle_k,
                buffers.angle_theta0,
                buffers.angle_k_theta,
                buffers.angle_sys_id,
                t_wp,
                b_cnt,
                buffers.n_angles,
            ],
            device=dev,
        )

    if buffers.n_dihedrals > 0:
        wp.launch(
            kernels.dihedral_energy_kernel,
            dim=buffers.n_dihedrals,
            inputs=[
                pos_wp,
                buffers.dihedral_i,
                buffers.dihedral_j,
                buffers.dihedral_k,
                buffers.dihedral_l,
                buffers.dihedral_n,
                buffers.dihedral_phase,
                buffers.dihedral_k_phi,
                buffers.dihedral_sys_id,
                t_wp,
                b_cnt,
                buffers.n_dihedrals,
            ],
            device=dev,
        )

    if buffers.n_pairs14 > 0:
        wp.launch(
            kernels.pair14_energy_kernel,
            dim=buffers.n_pairs14,
            inputs=[
                pos_wp,
                buffers.charges,
                buffers.sigmas,
                buffers.epsilons,
                buffers.pair14_i,
                buffers.pair14_j,
                buffers.pair14_sys_id,
                t_wp,
                scalar_t(buffers.coulomb_const),
                scalar_t(buffers.lj14_scale),
                scalar_t(buffers.coulomb14_scale),
                has_box,
                scalar_t(lx),
                scalar_t(ly),
                scalar_t(lz),
                scalar_t(inv_lx),
                scalar_t(inv_ly),
                scalar_t(inv_lz),
                b_cnt,
                buffers.n_pairs14,
            ],
            device=dev,
        )

    wp.launch(
        kernels.nonbonded_energy_kernel,
        dim=n_atoms,
        inputs=[
            pos_wp,
            buffers.charges,
            buffers.sigmas,
            buffers.epsilons,
            buffers.sys_atom_ends,
            buffers.atom_sys_id,
            buffers.skip_starts,
            buffers.skip_ends,
            buffers.skip_neighbors,
            t_wp,
            scalar_t(buffers.coulomb_const),
            scalar_t(rc_f * rc_f),
            has_rc,
            has_box,
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            scalar_t(inv_lx),
            scalar_t(inv_ly),
            scalar_t(inv_lz),
            b_cnt,
            n_atoms,
        ],
        device=dev,
    )

    wp.launch(
        kernels.sum_terms_kernel,
        dim=b_cnt,
        inputs=[t_wp, e_wp, b_cnt],
        device=dev,
    )
    return e_wp


def amber_energy_forces(
    positions: ArrayLike,
    system: AmberSystem,
    *,
    box: BoxLike | None = None,
    rc: float | None = None,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
    buffers: AmberBuffers | None = None,
) -> AmberResult:
    """Compute AMBER potential energy, term breakdown, and analytical forces on GPU."""
    wp.init()
    np_dtype, _, vec_t, _ = resolve_dtype(dtype)
    pos_np = validate_positions_array(positions, np_dtype)
    if pos_np.shape[0] != system.n_atoms:
        raise ValueError(
            f"positions has {pos_np.shape[0]} atoms, expected {system.n_atoms}."
        )
    _validate_rc(rc)
    if box is not None:
        validate_box(box)

    if pos_np.shape[0] == 0:
        return AmberResult(
            energy=0.0,
            terms={name: 0.0 for name in AMBER_TERM_NAMES},
            forces=np.empty((0, 3), dtype=np_dtype),
        )

    if buffers is None:
        bufs = AmberBuffers.from_system(system, dtype=np_dtype, device=device)
    else:
        if buffers.n_systems != 1 or buffers.n_atoms != system.n_atoms:
            raise ValueError("buffers shape does not match single-system evaluation.")
        if buffers.dtype != np_dtype:
            raise ValueError(f"buffers dtype {buffers.dtype} != requested {np_dtype}.")
        bufs = buffers

    pos_wp = wp.array(pos_np, dtype=vec_t, device=bufs.device)
    amber_energy_forces_wp(
        pos_wp,
        bufs,
        box=box,
        rc=rc,
        compute_energy=True,
        compute_terms=True,
        dtype=np_dtype,
        device=bufs.device,
    )
    term_arr = bufs.term_energies.numpy().reshape(7, 1)
    return AmberResult(
        energy=float(bufs.energy.numpy()[0]),
        terms=_extract_terms_dict(term_arr),
        forces=bufs.forces.numpy().astype(np_dtype, copy=False),
    )


def amber_forces_autodiff(
    positions: ArrayLike,
    system: AmberSystem,
    *,
    box: BoxLike | None = None,
    rc: float | None = None,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
    buffers: AmberBuffers | None = None,
) -> AmberResult:
    """Compute AMBER energy and forces via `wp.Tape` autodiff (`-grad U`)."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
    pos_np = validate_positions_array(positions, np_dtype)
    if pos_np.shape[0] != system.n_atoms:
        raise ValueError(
            f"positions has {pos_np.shape[0]} atoms, expected {system.n_atoms}."
        )
    _validate_rc(rc)
    if box is not None:
        validate_box(box)

    if pos_np.shape[0] == 0:
        return AmberResult(
            energy=0.0,
            terms={name: 0.0 for name in AMBER_TERM_NAMES},
            forces=np.empty((0, 3), dtype=np_dtype),
        )

    if buffers is None:
        bufs = AmberBuffers.from_system(system, dtype=np_dtype, device=device, requires_grad=True)
    else:
        if buffers.n_systems != 1 or buffers.n_atoms != system.n_atoms:
            raise ValueError("buffers shape does not match single-system evaluation.")
        if buffers.dtype != np_dtype:
            raise ValueError(f"buffers dtype {buffers.dtype} != requested {np_dtype}.")
        buffers.ensure_grad()
        bufs = buffers

    pos_wp = wp.array(pos_np, dtype=vec_t, device=bufs.device, requires_grad=True)
    if pos_wp.grad is not None:
        pos_wp.grad.zero_()
    bufs.zero_grad()

    with wp.Tape() as tape:
        e_wp = amber_energy_wp(
            pos_wp,
            bufs,
            box=box,
            rc=rc,
            dtype=np_dtype,
            device=bufs.device,
        )
    ones = wp.ones(1, dtype=scalar_t, device=bufs.device)
    tape.backward(grads={e_wp: ones})
    assert pos_wp.grad is not None
    term_arr = bufs.term_energies.numpy().reshape(7, 1)
    return AmberResult(
        energy=float(e_wp.numpy()[0]),
        terms=_extract_terms_dict(term_arr),
        forces=(-pos_wp.grad.numpy()).astype(np_dtype, copy=False),
    )


def _validate_batch_positions(
    positions: ArrayLike,
    buffers: AmberBuffers,
) -> tuple[np.ndarray, tuple[int, ...]]:
    ensure_no_bool(positions, "positions")
    arr = np.asarray(positions, dtype=buffers.dtype)
    if arr.ndim == 3:
        b_cnt, n_per_sys, coords = arr.shape
        if coords != 3:
            raise ValueError(f"batched positions last dim must be 3, got {arr.shape}.")
        if b_cnt != buffers.n_systems:
            raise ValueError(
                f"batched positions first dim {b_cnt} != buffers.n_systems {buffers.n_systems}."
            )
        if buffers.uniform_n_atoms is None or n_per_sys != buffers.uniform_n_atoms:
            raise ValueError(
                f"3D batched positions shape {arr.shape} incompatible with buffers atom layout."
            )
        if not np.all(np.isfinite(arr)):
            raise ValueError("positions must contain only finite numbers.")
        return np.ascontiguousarray(arr.reshape(buffers.n_atoms, 3)), arr.shape

    pos_flat = validate_positions_array(arr, buffers.dtype)
    if pos_flat.shape[0] != buffers.n_atoms:
        raise ValueError(
            f"positions atom count {pos_flat.shape[0]} != buffers.n_atoms {buffers.n_atoms}."
        )
    return pos_flat, pos_flat.shape


def amber_batch_energy_forces(
    positions: ArrayLike,
    buffers: AmberBuffers,
    *,
    box: BoxLike | None = None,
    rc: float | None = None,
) -> BatchedAmberResult:
    """Evaluate batched AMBER energies and analytical forces across `B` systems."""
    wp.init()
    pos_flat, out_shape = _validate_batch_positions(positions, buffers)
    _validate_rc(rc)
    if box is not None:
        validate_box(box)

    if buffers.n_atoms == 0:
        return BatchedAmberResult(
            energies=np.zeros(buffers.n_systems, dtype=buffers.dtype),
            terms={
                name: np.zeros(buffers.n_systems, dtype=buffers.dtype)
                for name in AMBER_TERM_NAMES
            },
            forces=np.empty(out_shape, dtype=buffers.dtype),
        )

    pos_wp = wp.array(pos_flat, dtype=buffers.vec_t, device=buffers.device)
    amber_energy_forces_wp(
        pos_wp,
        buffers,
        box=box,
        rc=rc,
        compute_energy=True,
        compute_terms=True,
        dtype=buffers.dtype,
        device=buffers.device,
    )
    term_arr = buffers.term_energies.numpy().reshape(7, buffers.n_systems)
    forces_np = buffers.forces.numpy().astype(buffers.dtype, copy=False).reshape(out_shape)
    return BatchedAmberResult(
        energies=buffers.energy.numpy().astype(buffers.dtype, copy=True),
        terms=_extract_batch_terms_dict(term_arr),
        forces=forces_np,
    )


def amber_batch_forces_autodiff(
    positions: ArrayLike,
    buffers: AmberBuffers,
    *,
    box: BoxLike | None = None,
    rc: float | None = None,
) -> BatchedAmberResult:
    """Evaluate batched AMBER energies and forces via `wp.Tape` autodiff (`-grad U`)."""
    wp.init()
    pos_flat, out_shape = _validate_batch_positions(positions, buffers)
    _validate_rc(rc)
    if box is not None:
        validate_box(box)

    if buffers.n_atoms == 0:
        return BatchedAmberResult(
            energies=np.zeros(buffers.n_systems, dtype=buffers.dtype),
            terms={
                name: np.zeros(buffers.n_systems, dtype=buffers.dtype)
                for name in AMBER_TERM_NAMES
            },
            forces=np.empty(out_shape, dtype=buffers.dtype),
        )

    buffers.ensure_grad()
    pos_wp = wp.array(pos_flat, dtype=buffers.vec_t, device=buffers.device, requires_grad=True)
    if pos_wp.grad is not None:
        pos_wp.grad.zero_()
    buffers.zero_grad()

    with wp.Tape() as tape:
        e_wp = amber_energy_wp(
            pos_wp,
            buffers,
            box=box,
            rc=rc,
            dtype=buffers.dtype,
            device=buffers.device,
        )
    ones = wp.ones(buffers.n_systems, dtype=buffers.scalar_t, device=buffers.device)
    tape.backward(grads={e_wp: ones})
    assert pos_wp.grad is not None
    term_arr = buffers.term_energies.numpy().reshape(7, buffers.n_systems)
    forces_np = (-pos_wp.grad.numpy()).astype(buffers.dtype, copy=False).reshape(out_shape)
    return BatchedAmberResult(
        energies=e_wp.numpy().astype(buffers.dtype, copy=True),
        terms=_extract_batch_terms_dict(term_arr),
        forces=forces_np,
    )
