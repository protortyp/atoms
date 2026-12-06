"""Certified periodic buffered Verlet neighbor lists in NVIDIA Warp."""

import math
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from typing import Any, Literal, Self

import numpy as np
import warp as wp

from atoms.pbc import (
    _INT32_MAX,
    BoxLike,
    CellGrid,
    CellListBuffers,
    DTypeLike,
    build_cell_list_wp,
    compute_cell_grid,
    get_pbc_kernels,
    infer_wp_array_dtype,
    resolve_dtype,
    validate_box,
    validate_wp_array,
)

DEFAULT_MAX_NEIGHBORS = 128
_VALID_CRITERIA = ("max_disp", "top2")
_VALID_POLICIES = ("expand", "reject")


def default_delta_round(dtype: DTypeLike = np.float64) -> float:
    """Return default rounding slack `delta_round` matching scalar precision."""
    np_dtype, *_ = resolve_dtype(dtype)
    return 1e-5 if np_dtype == np.dtype(np.float32) else 1e-12


def _wrap_axis_err_q(L: Fraction, x_max: Fraction, u: Fraction, eta: Fraction) -> Fraction:
    return (
        u * (1 + 3 * u + u * u) * x_max
        + (u * (2 + u) * (1 + eta) + eta) * L
        + (1 + u) * eta
    )


def _cell_axis_delta_round_q(
    L: Fraction, m: int, x_max: Fraction, u: Fraction, eta: Fraction
) -> Fraction:
    m_q = Fraction(m)
    one_plus_u_3_minus_1 = (1 + u) ** 3 - 1
    return (
        _wrap_axis_err_q(L, x_max, u, eta)
        + u * L
        + one_plus_u_3_minus_1 * L
        + (1 + u) * eta / m_q
        + (L / m_q) * eta
    )


def _cell_delta_round_3d_q(
    L_axes: tuple[Fraction, Fraction, Fraction],
    counts: tuple[int, int, int],
    x_max: Fraction,
    u: Fraction,
    eta: Fraction,
) -> Fraction:
    return Fraction(7, 4) * max(
        _cell_axis_delta_round_q(L_axes[0], counts[0], x_max, u, eta),
        _cell_axis_delta_round_q(L_axes[1], counts[1], x_max, u, eta),
        _cell_axis_delta_round_q(L_axes[2], counts[2], x_max, u, eta),
    )


def _min_image_axis_err_q(
    r_list: Fraction, x_max: Fraction, u: Fraction, eta: Fraction
) -> Fraction:
    return 4 * u * (1 + u) * x_max + u * (2 + u) * r_list + (1 + u) * eta


def _min_image_quot_scaled_err_q(
    L: Fraction,
    x_max: Fraction,
    u: Fraction,
    eta: Fraction,
    r_inv: Fraction,
    a_inv: Fraction,
) -> Fraction:
    return (
        ((1 + u) * (u + r_inv + u * r_inv) + u) * (2 * x_max)
        + ((1 + u) ** 2) * a_inv * (2 * x_max) * L
        + eta * L
    )


def _cutoff_delta_round_q(
    r_list: Fraction,
    x_max: Fraction,
    u: Fraction,
    eta: Fraction,
    r_r2: Fraction,
    a_r2: Fraction,
) -> Fraction:
    e_d = _min_image_axis_err_q(r_list, x_max, u, eta)
    return (
        (((1 + u) ** 3 - 1) + r_r2) * r_list
        + ((1 + u) ** 3) * (Fraction(7, 2) * e_d + 3 * (e_d * e_d) / r_list)
        + (3 * ((1 + u) ** 2) * eta + a_r2) / r_list
    )


def _conservative_grid_box(
    box: tuple[float, float, float], np_dtype: np.dtype[Any]
) -> tuple[float, float, float]:
    """Return axis-wise min of host box and `np_dtype`-cast kernel box for valid grid sizing."""
    return (
        min(box[0], float(np_dtype.type(box[0]))),
        min(box[1], float(np_dtype.type(box[1]))),
        min(box[2], float(np_dtype.type(box[2]))),
    )


def certified_delta_round(
    box: BoxLike | float,
    rc: float,
    r_skin: float = 0.0,
    max_abs_coord: float | None = None,
    dtype: DTypeLike = np.float64,
    *,
    cell_counts: tuple[int, int, int] | int | None = None,
    use_inv_l: bool | None = None,
) -> float:
    """Compute closed-form IEEE-754 neighbor-list rounding margin matching Lean `certifiedDeltaRound`.

    Evaluated in exact rational arithmetic (`fractions.Fraction`) and rounded strictly upward
    into `float64` via `math.nextafter` so the returned margin never under-bounds Lean's `ℝ` formula.
    """
    if isinstance(box, (bool, np.bool_)):
        raise TypeError("box must be a positive real scalar or length-3 sequence, not bool.")
    if isinstance(box, (int, float, np.integer, np.floating)):
        b_val = float(box)
        lx, ly, lz = validate_box((b_val, b_val, b_val))
    else:
        lx, ly, lz = validate_box(box)

    for name, val in (("rc", rc), ("r_skin", r_skin)):
        if isinstance(val, (bool, np.bool_)):
            raise TypeError(f"{name} must be a real number, not bool.")
    rc_f = float(rc)
    r_skin_f = float(r_skin)
    if not math.isfinite(rc_f) or rc_f <= 0.0:
        raise ValueError(f"rc must be finite and > 0, got {rc!r}.")
    if not math.isfinite(r_skin_f) or r_skin_f < 0.0:
        raise ValueError(f"r_skin must be finite and >= 0, got {r_skin!r}.")

    if max_abs_coord is None:
        x_max_f = max(lx, ly, lz)
    else:
        if isinstance(max_abs_coord, (bool, np.bool_)):
            raise TypeError("max_abs_coord must be a real number, not bool.")
        x_max_f = float(max_abs_coord)
    if not math.isfinite(x_max_f) or x_max_f < 0.0:
        raise ValueError(
            f"max_abs_coord must be finite and >= 0, got {max_abs_coord!r}."
        )

    np_dtype, *_ = resolve_dtype(dtype)
    if use_inv_l is None:
        use_inv_l_b = np_dtype == np.dtype(np.float32)
    else:
        if not isinstance(use_inv_l, (bool, np.bool_)):
            raise TypeError("use_inv_l must be a bool or None.")
        use_inv_l_b = bool(use_inv_l)

    r_list_f = rc_f + r_skin_f
    if not math.isfinite(r_list_f) or r_list_f <= 0.0:
        raise ValueError(f"rc + r_skin must be finite and > 0, got {r_list_f!r}.")

    counts: tuple[int, int, int] | None
    if cell_counts is not None:
        if isinstance(cell_counts, (bool, np.bool_)):
            raise TypeError("cell_counts must be an int or 3-tuple of ints, not bool.")
        if isinstance(cell_counts, (int, np.integer)):
            m = int(cell_counts)
            counts = (m, m, m)
        else:
            if len(cell_counts) != 3:
                raise ValueError(
                    f"cell_counts must have length 3, got {len(cell_counts)}."
                )
            parsed: list[int] = []
            for idx, item in enumerate(cell_counts):
                if isinstance(item, (bool, np.bool_)):
                    raise TypeError(f"cell_counts[{idx}] must be an int, not bool.")
                if not isinstance(item, (int, np.integer)):
                    raise TypeError(
                        f"cell_counts[{idx}] must be an int, got {type(item).__name__}."
                    )
                parsed.append(int(item))
            counts = (parsed[0], parsed[1], parsed[2])
        for axis, m in enumerate(counts):
            if m < 3:
                raise ValueError(
                    f"cell_counts[{axis}] must be >= 3, got {m}."
                )
    else:
        box_grid = _conservative_grid_box((lx, ly, lz), np_dtype)
        try:
            counts = compute_cell_grid(box_grid, r_list_f).dims
        except ValueError:
            # Naive O(N^2) fallback omits cell-index binning, so cellDeltaRound3D does not apply.
            counts = None

    if np_dtype == np.dtype(np.float32):
        u = Fraction(1, 1 << 24)
        eta = Fraction(1, 1 << 150)
    else:
        u = Fraction(1, 1 << 53)
        eta = Fraction(1, 1 << 1075)

    # Bound both host float64 box lengths and dtype-cast kernel box lengths conservatively.
    L_axes_q = (
        max(Fraction(lx), Fraction(float(np_dtype.type(lx)))),
        max(Fraction(ly), Fraction(float(np_dtype.type(ly)))),
        max(Fraction(lz), Fraction(float(np_dtype.type(lz)))),
    )
    # cutoffDeltaRound contains 1/r_list terms (decreasing in r_list) and linear terms; take max over both.
    r_sum_q = Fraction(rc_f) + Fraction(r_skin_f)
    r_f64_q = Fraction(r_list_f)
    x_q = Fraction(x_max_f)
    r_inv = Fraction(0) if not use_inv_l_b else 2 * u
    a_inv = Fraction(0) if not use_inv_l_b else 2 * eta
    r_r2 = 4 * u
    a_r2 = 2 * eta

    terms = [
        _cutoff_delta_round_q(r_sum_q, x_q, u, eta, r_r2, a_r2),
        _cutoff_delta_round_q(r_f64_q, x_q, u, eta, r_r2, a_r2),
        *(
            _min_image_quot_scaled_err_q(L_ax, x_q, u, eta, r_inv, a_inv)
            for L_ax in L_axes_q
        ),
    ]
    if counts is not None:
        terms.append(_cell_delta_round_3d_q(L_axes_q, counts, x_q, u, eta))

    exact_q = max(terms)
    res = float(exact_q)
    if not math.isfinite(res):
        raise ValueError("certified_delta_round overflowed IEEE-754 binary64.")
    if Fraction(res) < exact_q:
        res = math.nextafter(res, math.inf)
    return res


def validate_verlet_params(
    rc: float,
    r_skin: float,
    delta_round: float | None = None,
    *,
    criterion: str = "max_disp",
    dtype: DTypeLike = np.float64,
) -> tuple[float, float, float, str]:
    """Validate `(rc, r_skin, delta_round, criterion)` against Lean `VerletConfig.valid`."""
    for name, val in (("rc", rc), ("r_skin", r_skin)):
        if isinstance(val, (bool, np.bool_)):
            raise TypeError(f"{name} must be a real number, not bool.")
    rc_f = float(rc)
    r_skin_f = float(r_skin)
    if not math.isfinite(rc_f) or rc_f <= 0.0:
        raise ValueError(f"rc must be finite and > 0, got {rc!r}.")
    if not math.isfinite(r_skin_f) or r_skin_f < 0.0:
        raise ValueError(f"r_skin must be finite and >= 0, got {r_skin!r}.")

    if delta_round is None:
        delta_f = 0.0 if r_skin_f == 0.0 else min(default_delta_round(dtype), 0.5 * r_skin_f)
    else:
        if isinstance(delta_round, (bool, np.bool_)):
            raise TypeError("delta_round must be a real number, not bool.")
        delta_f = float(delta_round)
    if not math.isfinite(delta_f) or delta_f < 0.0:
        raise ValueError(f"delta_round must be finite and >= 0, got {delta_round!r}.")
    if delta_f > r_skin_f:
        raise ValueError(
            f"delta_round ({delta_f}) must satisfy 0 <= delta_round <= r_skin ({r_skin_f})."
        )
    if criterion not in _VALID_CRITERIA:
        raise ValueError(f"criterion must be one of {_VALID_CRITERIA}, got {criterion!r}.")
    return rc_f, r_skin_f, delta_f, criterion


def _read_scalar_int32(dev_arr: wp.array, host_pinned: wp.array | None, device: str) -> int:
    if host_pinned is not None:
        wp.copy(host_pinned, dev_arr, count=1)
        wp.synchronize_stream(wp.get_stream(device))
        return int(host_pinned.numpy()[0])
    return int(dev_arr.numpy()[0])


def _read_scalar_float(dev_arr: wp.array, host_pinned: wp.array | None, device: str) -> float:
    if host_pinned is not None:
        wp.copy(host_pinned, dev_arr, count=1)
        wp.synchronize_stream(wp.get_stream(device))
        return float(host_pinned.numpy()[0])
    return float(dev_arr.numpy()[0])


@dataclass
class VerletNeighborBuffers:
    """Preallocated GPU workspace for transposed-SoA buffered Verlet neighbor lists."""

    n_atoms: int
    atom_capacity: int
    max_neighbors: int
    dtype: np.dtype[Any]
    scalar_t: Any
    vec_t: Any
    device: str
    rc: float
    r_skin: float
    delta_round: float
    box: tuple[float, float, float] | None
    valid: bool
    rebuild_count: int
    resize_count: int
    ref_pos: wp.array
    counts: wp.array
    neighbors: wp.array
    overflow_flag: wp.array
    max_observed_count: wp.array
    needs_rebuild: wp.array
    max_disp: wp.array
    max_abs_coord: wp.array
    nonfinite_flag: wp.array
    per_atom_disp: wp.array | None
    needs_rebuild_host: wp.array | None
    overflow_host: wp.array | None
    max_abs_coord_host: wp.array | None = None
    nonfinite_host: wp.array | None = None
    requested_delta_round: float = 0.0
    certified_delta_round: float = 0.0
    certified_max_abs_coord: float = 0.0
    cell_buffers: CellListBuffers | None = None

    @classmethod
    def allocate(
        cls,
        n_atoms: int,
        *,
        max_neighbors: int = DEFAULT_MAX_NEIGHBORS,
        num_cells: int | None = None,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
    ) -> Self:
        wp.init()
        if isinstance(max_neighbors, (bool, np.bool_)):
            raise TypeError("max_neighbors must be a positive integer, not bool.")
        if int(max_neighbors) <= 0:
            raise ValueError(f"max_neighbors must be a positive integer, got {max_neighbors!r}.")
        np_dtype, scalar_t, vec_t, _ = resolve_dtype(dtype)
        dev = str(wp.get_device(device))
        cap = max(0, int(n_atoms))
        max_nb = int(max_neighbors)
        if cap * max_nb > _INT32_MAX:
            raise ValueError(
                f"Neighbor table size {cap} * {max_nb} exceeds int32 index limit {_INT32_MAX}."
            )
        is_cuda = wp.get_device(dev).is_cuda
        pinned_rebuild = wp.empty(1, dtype=wp.int32, device="cpu", pinned=True) if is_cuda else None
        pinned_overflow = wp.empty(1, dtype=wp.int32, device="cpu", pinned=True) if is_cuda else None
        pinned_max_abs = wp.empty(1, dtype=scalar_t, device="cpu", pinned=True) if is_cuda else None
        pinned_nonfinite = wp.empty(1, dtype=wp.int32, device="cpu", pinned=True) if is_cuda else None
        cell_bufs = (
            CellListBuffers.allocate(cap, num_cells, dtype=np_dtype, device=dev)
            if num_cells is not None
            else None
        )
        return cls(
            n_atoms=cap,
            atom_capacity=cap,
            max_neighbors=max_nb,
            dtype=np_dtype,
            scalar_t=scalar_t,
            vec_t=vec_t,
            device=dev,
            rc=0.0,
            r_skin=0.0,
            delta_round=0.0,
            box=None,
            valid=False,
            rebuild_count=0,
            resize_count=0,
            ref_pos=wp.empty(cap, dtype=vec_t, device=dev),
            counts=wp.zeros(cap, dtype=wp.int32, device=dev),
            neighbors=wp.empty(max(1, cap * max_nb), dtype=wp.int32, device=dev),
            overflow_flag=wp.zeros(1, dtype=wp.int32, device=dev),
            max_observed_count=wp.zeros(1, dtype=wp.int32, device=dev),
            needs_rebuild=wp.zeros(1, dtype=wp.int32, device=dev),
            max_disp=wp.zeros(1, dtype=scalar_t, device=dev),
            max_abs_coord=wp.zeros(1, dtype=scalar_t, device=dev),
            nonfinite_flag=wp.zeros(1, dtype=wp.int32, device=dev),
            per_atom_disp=None,
            needs_rebuild_host=pinned_rebuild,
            overflow_host=pinned_overflow,
            max_abs_coord_host=pinned_max_abs,
            nonfinite_host=pinned_nonfinite,
            requested_delta_round=0.0,
            certified_delta_round=0.0,
            certified_max_abs_coord=0.0,
            cell_buffers=cell_bufs,
        )

    def ensure(self, n_atoms: int, num_cells: int | None = None) -> None:
        """Ensure atom and cell capacities hold at least `n_atoms` and `num_cells`."""
        n = max(0, int(n_atoms))
        if n > self.atom_capacity:
            if n * self.max_neighbors > _INT32_MAX:
                raise ValueError(
                    f"Neighbor table size {n} * {self.max_neighbors} exceeds int32 limit."
                )
            self.ref_pos = wp.empty(n, dtype=self.vec_t, device=self.device)
            self.counts = wp.zeros(n, dtype=wp.int32, device=self.device)
            self.neighbors = wp.empty(max(1, n * self.max_neighbors), dtype=wp.int32, device=self.device)
            if self.per_atom_disp is not None:
                self.per_atom_disp = wp.empty(n, dtype=self.scalar_t, device=self.device)
            self.atom_capacity = n
            self.valid = False
        if num_cells is not None:
            if self.cell_buffers is None:
                self.cell_buffers = CellListBuffers.allocate(
                    max(n, self.atom_capacity), num_cells, dtype=self.dtype, device=self.device
                )
            else:
                self.cell_buffers.ensure(max(n, self.atom_capacity), num_cells)
        self.n_atoms = n

    def ensure_per_atom_disp(self) -> wp.array:
        """Lazily allocate per-atom displacement buffer for `top2` rebuild checks."""
        if self.per_atom_disp is None or len(self.per_atom_disp) < max(1, self.atom_capacity):
            self.per_atom_disp = wp.empty(
                max(1, self.atom_capacity), dtype=self.scalar_t, device=self.device
            )
        return self.per_atom_disp

    def resize_neighbors(self, new_max_neighbors: int) -> None:
        """Grow per-atom neighbor capacity without changing `atom_capacity`."""
        new_cap = int(new_max_neighbors)
        if new_cap <= 0:
            raise ValueError(f"new_max_neighbors must be > 0, got {new_max_neighbors}.")
        total = max(1, self.atom_capacity) * new_cap
        if total > _INT32_MAX:
            raise ValueError(
                f"Requested neighbor buffer ({self.atom_capacity} * {new_cap}) exceeds int32 limit."
            )
        self.neighbors = wp.empty(total, dtype=wp.int32, device=self.device)
        self.max_neighbors = new_cap
        self.valid = False

    def invalidate(self) -> None:
        """Force a neighbor-list rebuild on the next `ensure_verlet_neighbor_list_wp` call."""
        self.valid = False


@dataclass(frozen=True)
class VerletNeighborList:
    """Populated certified GPU buffered periodic Verlet neighbor list."""

    buffers: VerletNeighborBuffers
    grid: CellGrid | None
    box: tuple[float, float, float]
    rc: float
    r_skin: float
    delta_round: float
    r_list: float
    n_atoms: int
    dtype: np.dtype[Any]
    device: str
    requested_delta_round: float = 0.0
    certified_delta_round: float = 0.0
    certified_max_abs_coord: float = 0.0

    @property
    def counts(self) -> wp.array:
        return self.buffers.counts

    @property
    def neighbors(self) -> wp.array:
        return self.buffers.neighbors

    @property
    def ref_pos(self) -> wp.array:
        return self.buffers.ref_pos

    @property
    def overflow_flag(self) -> wp.array:
        return self.buffers.overflow_flag

    @property
    def needs_rebuild(self) -> wp.array:
        return self.buffers.needs_rebuild

    @property
    def rebuild_count(self) -> int:
        return self.buffers.rebuild_count

    @property
    def resize_count(self) -> int:
        return self.buffers.resize_count

    @property
    def max_neighbors(self) -> int:
        return self.buffers.max_neighbors

    def mean_neighbors(self) -> float:
        if self.n_atoms == 0:
            return 0.0
        counts_np = self.buffers.counts.numpy()[: self.n_atoms]
        return float(np.mean(counts_np))

    def to_csr(self) -> tuple[np.ndarray, np.ndarray]:
        """Extract host `(offsets, indices)` CSR representation with sorted neighbor IDs."""
        n = self.n_atoms
        if n == 0:
            return np.zeros(1, dtype=np.int32), np.empty(0, dtype=np.int32)
        counts_np = self.buffers.counts.numpy()[:n].astype(np.int64, copy=False)
        max_nb = self.buffers.max_neighbors
        # Transpose SoA [k * n_atoms + i] back to per-atom lists on host.
        nb_mat = self.buffers.neighbors.numpy()[: max_nb * n].reshape(max_nb, n)
        offsets = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(counts_np, out=offsets[1:])
        indices = np.empty(int(offsets[-1]), dtype=np.int32)
        for i in range(n):
            c = int(counts_np[i])
            if c > 0:
                row = np.sort(nb_mat[:c, i])
                indices[offsets[i] : offsets[i + 1]] = row
        return offsets, indices

    def to_pairs(self, *, ordered: bool = True) -> np.ndarray:
        """Extract host `(M, 2)` neighbor pair array (`i < j` if `ordered=True`)."""
        n = self.n_atoms
        if n == 0:
            return np.empty((0, 2), dtype=np.int32)
        counts_np = self.buffers.counts.numpy()[:n]
        max_nb = self.buffers.max_neighbors
        nb_mat = self.buffers.neighbors.numpy()[: max_nb * n].reshape(max_nb, n)
        rows: list[np.ndarray] = []
        for i in range(n):
            c = int(counts_np[i])
            if c == 0:
                continue
            nbrs = np.sort(nb_mat[:c, i])
            if ordered:
                nbrs = nbrs[nbrs > i]
            if nbrs.size > 0:
                pair_block = np.empty((nbrs.size, 2), dtype=np.int32)
                pair_block[:, 0] = i
                pair_block[:, 1] = nbrs
                rows.append(pair_block)
        if not rows:
            return np.empty((0, 2), dtype=np.int32)
        return np.vstack(rows)


@dataclass(frozen=True)
class NeighborListKernels:
    """Factory-specialized Warp neighbor-list build and displacement-check kernels."""

    build_cell_nl_kernel: Any
    build_naive_nl_kernel: Any
    check_displacement_kernel: Any
    max_abs_coord_kernel: Any


@lru_cache(maxsize=8)
def make_neighbor_list_kernels(
    scalar_t: Any,
    vec_t: Any,
    suffix: str,
) -> NeighborListKernels:
    """Compile typed SoA neighbor-list build and displacement-monitor kernels."""
    pbc = get_pbc_kernels(suffix)
    min_image_vec3 = pbc.min_image_vec3
    mod = f"atoms_neighbor_list_{suffix}"

    @wp.kernel(module=mod)
    def build_cell_nl_kernel(
        sorted_pos: wp.array(dtype=vec_t),
        sorted_keys: wp.array(dtype=wp.int32),
        sorted_vals: wp.array(dtype=wp.int32),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        counts: wp.array(dtype=wp.int32),
        neighbors: wp.array(dtype=wp.int32),
        overflow_flag: wp.array(dtype=wp.int32),
        max_observed_count: wp.array(dtype=wp.int32),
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
        max_neighbors: wp.int32,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        orig_i = sorted_vals[tid]
        ri = sorted_pos[tid]
        c = sorted_keys[tid]
        cz = c % nz
        cy = (c // nz) % ny
        cx = c // (ny * nz)

        cnt = wp.int32(0)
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
                            d = min_image_vec3(
                                sorted_pos[tjd] - ri,
                                lx,
                                ly,
                                lz,
                                inv_lx,
                                inv_ly,
                                inv_lz,
                            )
                            if wp.dot(d, d) <= r_list2:
                                if cnt < max_neighbors:
                                    # Transposed SoA layout [k * n_atoms + orig_i] gives coalesced warp loads.
                                    neighbors[cnt * n_atoms + orig_i] = sorted_vals[tjd]
                                else:
                                    overflow_flag[0] = 1
                                cnt = cnt + 1

        counts[orig_i] = cnt
        if cnt > max_neighbors:
            wp.atomic_max(max_observed_count, 0, cnt)

    @wp.kernel(module=mod)
    def build_naive_nl_kernel(
        pos: wp.array(dtype=vec_t),
        counts: wp.array(dtype=wp.int32),
        neighbors: wp.array(dtype=wp.int32),
        overflow_flag: wp.array(dtype=wp.int32),
        max_observed_count: wp.array(dtype=wp.int32),
        r_list2: scalar_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        max_neighbors: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        ri = pos[i]
        cnt = wp.int32(0)
        for j in range(n_atoms):
            if j != i:
                d = min_image_vec3(
                    pos[j] - ri,
                    lx,
                    ly,
                    lz,
                    inv_lx,
                    inv_ly,
                    inv_lz,
                )
                if wp.dot(d, d) <= r_list2:
                    if cnt < max_neighbors:
                        neighbors[cnt * n_atoms + i] = j
                    else:
                        overflow_flag[0] = 1
                    cnt = cnt + 1

        counts[i] = cnt
        if cnt > max_neighbors:
            wp.atomic_max(max_observed_count, 0, cnt)

    @wp.kernel(module=mod)
    def max_abs_coord_kernel(
        pos: wp.array(dtype=vec_t),
        max_abs_out: wp.array(dtype=scalar_t),
        nonfinite_flag: wp.array(dtype=wp.int32),
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        p = pos[i]
        ax = wp.abs(p[0])
        ay = wp.abs(p[1])
        az = wp.abs(p[2])
        # Check each component separately so CUDA fmax(NaN, x) cannot mask NaN coordinates.
        if (
            ax - ax != scalar_t(0.0)
            or ay - ay != scalar_t(0.0)
            or az - az != scalar_t(0.0)
        ):
            nonfinite_flag[0] = 1
        else:
            m = wp.max(wp.max(ax, ay), az)
            if m > max_abs_out[0]:
                wp.atomic_max(max_abs_out, 0, m)

    @wp.kernel(module=mod)
    def check_displacement_kernel(
        pos: wp.array(dtype=vec_t),
        ref_pos: wp.array(dtype=vec_t),
        needs_rebuild: wp.array(dtype=wp.int32),
        max_disp_out: wp.array(dtype=scalar_t),
        per_atom_disp: wp.array(dtype=scalar_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        half_thresh: scalar_t,
        max_abs_coord_budget: scalar_t,
        track_max_disp: wp.int32,
        store_per_atom: wp.int32,
        n_atoms: wp.int32,
    ):
        i = wp.tid()
        if i >= n_atoms:
            return
        # Minimum-image displacement handles wrap_positions=True crossings across [0, L) seamlessly.
        dr = min_image_vec3(
            pos[i] - ref_pos[i],
            lx,
            ly,
            lz,
            inv_lx,
            inv_ly,
            inv_lz,
        )
        d = wp.sqrt(wp.dot(dr, dr))
        # Bit 1 = displacement threshold exceeded; Bit 2 = coord budget exceeded or non-finite.
        if d > half_thresh or d - d != scalar_t(0.0):
            wp.atomic_or(needs_rebuild, 0, 1)
        p = pos[i]
        ax = wp.abs(p[0])
        ay = wp.abs(p[1])
        az = wp.abs(p[2])
        if (
            ax - ax != scalar_t(0.0)
            or ay - ay != scalar_t(0.0)
            or az - az != scalar_t(0.0)
        ):
            wp.atomic_or(needs_rebuild, 0, 2)
        else:
            cmax = wp.max(wp.max(ax, ay), az)
            if cmax > max_abs_coord_budget:
                wp.atomic_or(needs_rebuild, 0, 2)
        if track_max_disp != 0:
            wp.atomic_max(max_disp_out, 0, d)
        if store_per_atom != 0:
            per_atom_disp[i] = d

    return NeighborListKernels(
        build_cell_nl_kernel=build_cell_nl_kernel,
        build_naive_nl_kernel=build_naive_nl_kernel,
        check_displacement_kernel=check_displacement_kernel,
        max_abs_coord_kernel=max_abs_coord_kernel,
    )


def get_neighbor_list_kernels(dtype: DTypeLike = np.float64) -> NeighborListKernels:
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return make_neighbor_list_kernels(scalar_t, vec_t, suffix)


def compute_max_abs_coord_wp(
    pos_wp: wp.array,
    *,
    max_abs_out: wp.array | None = None,
    max_abs_host: wp.array | None = None,
    nonfinite_flag: wp.array | None = None,
    nonfinite_host: wp.array | None = None,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> float:
    """Compute GPU `max_i ||r_i||_inf` and fail closed on NaN/Inf coordinates."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(pos_wp.device) if device is None else str(wp.get_device(device))
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    n_atoms = len(pos_wp)
    if n_atoms == 0:
        return 0.0
    if max_abs_out is None:
        max_abs_out = wp.zeros(1, dtype=scalar_t, device=dev)
    else:
        max_abs_out.zero_()
    if nonfinite_flag is None:
        nonfinite_flag = wp.zeros(1, dtype=wp.int32, device=dev)
    else:
        nonfinite_flag.zero_()
    kernels = get_neighbor_list_kernels(np_dtype)
    wp.launch(
        kernels.max_abs_coord_kernel,
        dim=n_atoms,
        inputs=[pos_wp, max_abs_out, nonfinite_flag, n_atoms],
        device=dev,
    )
    nf = _read_scalar_int32(nonfinite_flag, nonfinite_host, dev)
    val = _read_scalar_float(max_abs_out, max_abs_host, dev)
    if nf != 0 or not math.isfinite(val):
        raise ValueError("pos_wp contains non-finite (NaN/Inf) coordinates.")
    return val


def _resolve_certified_build_params(
    box: tuple[float, float, float],
    rc_f: float,
    r_skin_f: float,
    delta_f: float,
    x_obs: float,
    np_dtype: np.dtype[Any],
    enforce_policy: str,
) -> tuple[float, float, float, CellGrid | None]:
    """Compute Policy-C certified `(effective_delta, req_delta, X_budget, grid)`."""
    if enforce_policy not in _VALID_POLICIES:
        raise ValueError(
            f"enforce_policy must be one of {_VALID_POLICIES}, got {enforce_policy!r}."
        )
    lx, ly, lz = box
    box_grid = _conservative_grid_box(box, np_dtype)
    r_list_val = rc_f + r_skin_f

    def _try_grid(r_g: float) -> CellGrid | None:
        try:
            return compute_cell_grid(box_grid, r_g)
        except ValueError:
            return None

    def _certify_fixed_point(x_max: float) -> tuple[float, float, CellGrid | None]:
        grid = _try_grid(r_list_val + delta_f)
        for _ in range(16):
            counts = grid.dims if grid is not None else None
            req = certified_delta_round(
                (lx, ly, lz), rc_f, r_skin_f, x_max, np_dtype, cell_counts=counts
            )
            eff = max(delta_f, req)
            if eff > r_skin_f:
                return eff, req, grid
            next_grid = _try_grid(r_list_val + eff)
            next_counts = next_grid.dims if next_grid is not None else None
            if next_counts == counts:
                return eff, req, next_grid
            grid = next_grid
        counts = grid.dims if grid is not None else None
        req = certified_delta_round(
            (lx, ly, lz), rc_f, r_skin_f, x_max, np_dtype, cell_counts=counts
        )
        return max(delta_f, req), req, _try_grid(r_list_val + max(delta_f, req))

    eff_delta, req_delta, grid = _certify_fixed_point(x_obs)
    if req_delta > r_skin_f:
        raise ValueError(
            f"Certified rounding margin ({req_delta:.3e}) exceeds r_skin ({r_skin_f:.3e}) "
            f"for {np_dtype.name} at max_abs_coord={x_obs:.6g}; enable wrap_positions=True, "
            f"increase r_skin, or use float64."
        )
    if enforce_policy == "reject" and delta_f < req_delta:
        raise ValueError(
            f"Requested delta_round ({delta_f:.3e}) < certified_delta_round ({req_delta:.3e}) "
            f"under enforce_policy='reject' for {np_dtype.name} at max_abs_coord={x_obs:.6g}."
        )

    # Reserve small coordinate headroom so unwrapped MD trajectories avoid per-step rebuilds.
    # Quantize x_cand in np_dtype before certification so GPU scalar_t(X_budget) never rounds up.
    x_budget = x_obs
    x_cand = float(np_dtype.type(max(x_obs + r_skin_f, max(lx, ly, lz))))
    if math.isfinite(x_cand) and x_cand > x_obs:
        eff_b, req_b, grid_b = _certify_fixed_point(x_cand)
        if req_b <= r_skin_f and (enforce_policy == "expand" or delta_f >= req_b):
            eff_delta, req_delta, grid, x_budget = eff_b, req_b, grid_b, x_cand

    return eff_delta, req_delta, x_budget, grid


def build_verlet_neighbor_list_wp(
    pos_wp: wp.array,
    box: BoxLike,
    rc: float,
    r_skin: float,
    *,
    delta_round: float | None = None,
    buffers: VerletNeighborBuffers | None = None,
    max_neighbors: int | None = None,
    enforce_policy: Literal["expand", "reject"] = "expand",
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> VerletNeighborList:
    """Build certified periodic buffered Verlet neighbor list (`overflow_flag == 0` guaranteed)."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(pos_wp.device) if device is None else str(wp.get_device(device))
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    lx, ly, lz = validate_box(box)
    rc_f, r_skin_f, delta_f, _ = validate_verlet_params(
        rc, r_skin, delta_round, dtype=np_dtype
    )
    if enforce_policy not in _VALID_POLICIES:
        raise ValueError(
            f"enforce_policy must be one of {_VALID_POLICIES}, got {enforce_policy!r}."
        )
    r_list = rc_f + r_skin_f
    n_atoms = len(pos_wp)

    box_grid = _conservative_grid_box((lx, ly, lz), np_dtype)
    try:
        tentative_grid: CellGrid | None = compute_cell_grid(box_grid, r_list + delta_f)
        tentative_cells: int | None = tentative_grid.num_cells
    except ValueError:
        # Fallback to periodic O(N^2) builder when box length < 3 * (rc + r_skin + delta_round).
        tentative_cells = None

    init_max_nb = DEFAULT_MAX_NEIGHBORS if max_neighbors is None else int(max_neighbors)
    if buffers is None:
        buffers = VerletNeighborBuffers.allocate(
            n_atoms,
            max_neighbors=init_max_nb,
            num_cells=tentative_cells,
            dtype=np_dtype,
            device=dev,
        )
    else:
        if str(wp.get_device(buffers.device)) != dev:
            raise ValueError(f"buffers device {buffers.device} does not match device {dev}.")
        if buffers.dtype != np_dtype:
            raise ValueError(f"buffers dtype {buffers.dtype} does not match dtype {np_dtype}.")
        if max_neighbors is not None and init_max_nb > buffers.max_neighbors:
            buffers.resize_neighbors(init_max_nb)
        buffers.ensure(n_atoms, num_cells=tentative_cells)

    x_obs = compute_max_abs_coord_wp(
        pos_wp,
        max_abs_out=buffers.max_abs_coord,
        max_abs_host=buffers.max_abs_coord_host,
        nonfinite_flag=buffers.nonfinite_flag,
        nonfinite_host=buffers.nonfinite_host,
        dtype=np_dtype,
        device=dev,
    )
    effective_delta, req_delta, x_budget, grid = _resolve_certified_build_params(
        (lx, ly, lz),
        rc_f,
        r_skin_f,
        delta_f,
        x_obs,
        np_dtype,
        enforce_policy,
    )
    r_grid = rc_f + r_skin_f + effective_delta
    num_cells = grid.num_cells if grid is not None else None
    if num_cells != tentative_cells:
        buffers.ensure(n_atoms, num_cells=num_cells)

    if n_atoms == 0:
        buffers.overflow_flag.zero_()
        buffers.max_observed_count.zero_()
        buffers.needs_rebuild.zero_()
        buffers.max_disp.zero_()
        buffers.rc = rc_f
        buffers.r_skin = r_skin_f
        buffers.delta_round = effective_delta
        buffers.requested_delta_round = delta_f
        buffers.certified_delta_round = req_delta
        buffers.certified_max_abs_coord = x_budget
        buffers.box = (lx, ly, lz)
        buffers.valid = True
        buffers.rebuild_count += 1
        return VerletNeighborList(
            buffers=buffers,
            grid=grid,
            box=(lx, ly, lz),
            rc=rc_f,
            r_skin=r_skin_f,
            delta_round=effective_delta,
            r_list=r_list,
            n_atoms=0,
            dtype=np_dtype,
            device=dev,
            requested_delta_round=delta_f,
            certified_delta_round=req_delta,
            certified_max_abs_coord=x_budget,
        )

    kernels = get_neighbor_list_kernels(np_dtype)
    r_list2 = r_list * r_list
    lx_eff = float(np_dtype.type(lx))
    ly_eff = float(np_dtype.type(ly))
    lz_eff = float(np_dtype.type(lz))
    inv_lx, inv_ly, inv_lz = 1.0 / lx_eff, 1.0 / ly_eff, 1.0 / lz_eff

    cell_list = None
    if grid is not None:
        cell_list = build_cell_list_wp(
            pos_wp,
            grid.box,
            r_grid,
            buffers=buffers.cell_buffers,
            grid=grid,
            requires_grad=False,
            dtype=np_dtype,
            device=dev,
        )

    while True:
        buffers.overflow_flag.zero_()
        buffers.max_observed_count.zero_()
        if grid is not None:
            assert cell_list is not None
            wp.launch(
                kernels.build_cell_nl_kernel,
                dim=n_atoms,
                inputs=[
                    cell_list.sorted_pos,
                    cell_list.sorted_keys,
                    cell_list.sorted_atom_ids,
                    cell_list.cell_starts,
                    cell_list.cell_ends,
                    buffers.counts,
                    buffers.neighbors,
                    buffers.overflow_flag,
                    buffers.max_observed_count,
                    scalar_t(r_list2),
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    grid.nx,
                    grid.ny,
                    grid.nz,
                    buffers.max_neighbors,
                    n_atoms,
                ],
                device=dev,
            )
        else:
            wp.launch(
                kernels.build_naive_nl_kernel,
                dim=n_atoms,
                inputs=[
                    pos_wp,
                    buffers.counts,
                    buffers.neighbors,
                    buffers.overflow_flag,
                    buffers.max_observed_count,
                    scalar_t(r_list2),
                    scalar_t(lx),
                    scalar_t(ly),
                    scalar_t(lz),
                    scalar_t(inv_lx),
                    scalar_t(inv_ly),
                    scalar_t(inv_lz),
                    buffers.max_neighbors,
                    n_atoms,
                ],
                device=dev,
            )

        if _read_scalar_int32(buffers.overflow_flag, buffers.overflow_host, dev) == 0:
            break
        needed = int(buffers.max_observed_count.numpy()[0])
        new_cap = max(needed + max(16, needed // 4), buffers.max_neighbors * 2)
        buffers.resize_neighbors(new_cap)
        buffers.resize_count += 1

    wp.copy(buffers.ref_pos, pos_wp, count=n_atoms)
    buffers.needs_rebuild.zero_()
    buffers.max_disp.zero_()
    buffers.rc = rc_f
    buffers.r_skin = r_skin_f
    buffers.delta_round = effective_delta
    buffers.requested_delta_round = delta_f
    buffers.certified_delta_round = req_delta
    buffers.certified_max_abs_coord = x_budget
    buffers.box = (lx, ly, lz)
    buffers.valid = True
    buffers.rebuild_count += 1

    return VerletNeighborList(
        buffers=buffers,
        grid=grid,
        box=(lx, ly, lz),
        rc=rc_f,
        r_skin=r_skin_f,
        delta_round=effective_delta,
        r_list=r_list,
        n_atoms=n_atoms,
        dtype=np_dtype,
        device=dev,
        requested_delta_round=delta_f,
        certified_delta_round=req_delta,
        certified_max_abs_coord=x_budget,
    )


def launch_displacement_check_wp(
    pos_wp: wp.array,
    neighbor_list: VerletNeighborList,
    *,
    track_max_disp: bool = False,
    store_per_atom: bool = False,
) -> None:
    """Launch GPU displacement certificate check without host synchronization (CUDA Graph safe)."""
    n_atoms = neighbor_list.n_atoms
    if n_atoms == 0:
        return
    bufs = neighbor_list.buffers
    dev = neighbor_list.device
    np_dtype = neighbor_list.dtype
    _, scalar_t, vec_t, _ = resolve_dtype(np_dtype)
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t, expected_len=n_atoms)

    lx, ly, lz = neighbor_list.box
    lx_eff = float(np_dtype.type(lx))
    ly_eff = float(np_dtype.type(ly))
    lz_eff = float(np_dtype.type(lz))
    half_thresh = 0.5 * (neighbor_list.r_skin - neighbor_list.delta_round)
    half_thresh_gpu = float(np_dtype.type(half_thresh))
    if half_thresh_gpu > half_thresh:
        half_thresh_gpu = float(
            np.nextafter(np_dtype.type(half_thresh), np_dtype.type(-math.inf))
        )
    per_atom_buf = bufs.ensure_per_atom_disp() if store_per_atom else bufs.max_disp
    kernels = get_neighbor_list_kernels(np_dtype)

    x_budget_host = neighbor_list.certified_max_abs_coord
    x_budget_gpu = float(np_dtype.type(x_budget_host))
    if x_budget_gpu > x_budget_host:
        x_budget_gpu = float(
            np.nextafter(np_dtype.type(x_budget_host), np_dtype.type(-math.inf))
        )

    bufs.needs_rebuild.zero_()
    if track_max_disp:
        bufs.max_disp.zero_()
    wp.launch(
        kernels.check_displacement_kernel,
        dim=n_atoms,
        inputs=[
            pos_wp,
            bufs.ref_pos,
            bufs.needs_rebuild,
            bufs.max_disp,
            per_atom_buf,
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            scalar_t(1.0 / lx_eff),
            scalar_t(1.0 / ly_eff),
            scalar_t(1.0 / lz_eff),
            scalar_t(half_thresh_gpu),
            scalar_t(x_budget_gpu),
            1 if track_max_disp else 0,
            1 if store_per_atom else 0,
            n_atoms,
        ],
        device=dev,
    )


def check_verlet_displacement_wp(
    pos_wp: wp.array,
    neighbor_list: VerletNeighborList,
    *,
    criterion: str = "max_disp",
    track_max_disp: bool = False,
) -> bool:
    """Return True if displacement or coordinate-budget bound requires rebuild."""
    if criterion not in _VALID_CRITERIA:
        raise ValueError(f"criterion must be one of {_VALID_CRITERIA}, got {criterion!r}.")
    bufs = neighbor_list.buffers
    if not bufs.valid or len(pos_wp) != neighbor_list.n_atoms:
        return True
    if neighbor_list.n_atoms == 0:
        return False

    store_per_atom = criterion == "top2"
    launch_displacement_check_wp(
        pos_wp,
        neighbor_list,
        track_max_disp=track_max_disp,
        store_per_atom=store_per_atom,
    )
    flagged = _read_scalar_int32(bufs.needs_rebuild, bufs.needs_rebuild_host, neighbor_list.device)
    if flagged == 0:
        return False
    # Bit 2 marks coordinate-budget violation or non-finite coordinates; force rebuild even in top2.
    if (flagged & 2) != 0:
        return True
    if criterion == "max_disp":
        return True

    # Only pay host copy on rare half-threshold crossings to evaluate exact top-2 sum d1 + d2.
    assert bufs.per_atom_disp is not None
    disp_np = bufs.per_atom_disp.numpy()[: neighbor_list.n_atoms]
    if disp_np.size == 1:
        top2_sum = float(disp_np[0])
    else:
        top2 = np.partition(disp_np, -2)[-2:]
        top2_sum = float(top2[0]) + float(top2[1])
    thresh = neighbor_list.r_skin - neighbor_list.delta_round
    if Fraction(thresh) > Fraction(neighbor_list.r_skin) - Fraction(neighbor_list.delta_round):
        thresh = math.nextafter(thresh, -math.inf)
    return top2_sum > thresh


def ensure_verlet_neighbor_list_wp(
    pos_wp: wp.array,
    box: BoxLike,
    rc: float,
    r_skin: float,
    *,
    delta_round: float | None = None,
    neighbor_list: VerletNeighborList | None = None,
    buffers: VerletNeighborBuffers | None = None,
    check_displacement: bool = True,
    criterion: str = "max_disp",
    force_rebuild: bool = False,
    max_neighbors: int | None = None,
    enforce_policy: Literal["expand", "reject"] = "expand",
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> VerletNeighborList:
    """Return a certified valid `VerletNeighborList`, rebuilding only when required."""
    wp.init()
    np_dtype, _, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(pos_wp.device) if device is None else str(wp.get_device(device))
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    box_t = validate_box(box)
    rc_f, r_skin_f, delta_f, crit = validate_verlet_params(
        rc, r_skin, delta_round, criterion=criterion, dtype=np_dtype
    )
    if enforce_policy not in _VALID_POLICIES:
        raise ValueError(
            f"enforce_policy must be one of {_VALID_POLICIES}, got {enforce_policy!r}."
        )
    n_atoms = len(pos_wp)

    if (
        not force_rebuild
        and neighbor_list is not None
        and neighbor_list.buffers.valid
        and neighbor_list.n_atoms == n_atoms
        and neighbor_list.device == dev
        and neighbor_list.dtype == np_dtype
        and neighbor_list.box == box_t
        and neighbor_list.rc == rc_f
        and neighbor_list.r_skin == r_skin_f
        and neighbor_list.requested_delta_round == delta_f
        and (enforce_policy != "reject" or delta_f >= neighbor_list.certified_delta_round)
    ):
        if check_displacement:
            if not check_verlet_displacement_wp(pos_wp, neighbor_list, criterion=crit):
                return neighbor_list
        else:
            if n_atoms == 0:
                return neighbor_list
            x_obs = compute_max_abs_coord_wp(
                pos_wp,
                max_abs_out=neighbor_list.buffers.max_abs_coord,
                max_abs_host=neighbor_list.buffers.max_abs_coord_host,
                nonfinite_flag=neighbor_list.buffers.nonfinite_flag,
                nonfinite_host=neighbor_list.buffers.nonfinite_host,
                dtype=np_dtype,
                device=dev,
            )
            if x_obs <= neighbor_list.certified_max_abs_coord:
                return neighbor_list

    active_bufs = neighbor_list.buffers if (buffers is None and neighbor_list is not None) else buffers
    return build_verlet_neighbor_list_wp(
        pos_wp,
        box_t,
        rc_f,
        r_skin_f,
        delta_round=delta_f,
        buffers=active_bufs,
        max_neighbors=max_neighbors,
        enforce_policy=enforce_policy,
        dtype=np_dtype,
        device=dev,
    )
