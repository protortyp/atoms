"""Periodic boundary conditions and GPU CSR cell lists in NVIDIA Warp."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Self

import numpy as np
import warp as wp
from numpy.typing import ArrayLike

BoxLike = Sequence[float] | np.ndarray
DTypeLike = np.dtype[Any] | type[Any] | str

_INT32_MAX = 2**31 - 1


def resolve_dtype(dtype: DTypeLike = np.float64) -> tuple[np.dtype[Any], Any, Any, str]:
    """Return `(np_dtype, wp_scalar_t, wp_vec_t, suffix)` for `f32` or `f64`."""
    if dtype in (np.float64, float, wp.float64, "float64", "f64") or (
        isinstance(dtype, np.dtype) and dtype == np.dtype(np.float64)
    ):
        return np.dtype(np.float64), wp.float64, wp.vec3d, "f64"
    if dtype in (np.float32, wp.float32, "float32", "f32") or (
        isinstance(dtype, np.dtype) and dtype == np.dtype(np.float32)
    ):
        return np.dtype(np.float32), wp.float32, wp.vec3f, "f32"
    raise ValueError(f"Unsupported dtype {dtype!r}; expected float32 or float64.")


def infer_wp_array_dtype(arr: wp.array) -> tuple[np.dtype[Any], Any, Any, str]:
    """Infer `(np_dtype, wp_scalar_t, wp_vec_t, suffix)` from a Warp array."""
    if arr.dtype in (wp.vec3d, wp.float64):
        return np.dtype(np.float64), wp.float64, wp.vec3d, "f64"
    if arr.dtype in (wp.vec3f, wp.float32):
        return np.dtype(np.float32), wp.float32, wp.vec3f, "f32"
    raise ValueError(f"Unsupported Warp array dtype {arr.dtype!r}; expected f32/f64.")


def validate_wp_array(
    arr: wp.array,
    *,
    name: str,
    device: str,
    dtype: Any,
    expected_len: int | None = None,
    min_len: int | None = None,
) -> None:
    """Validate Warp array dimensionality, device, dtype, and exact or minimum length."""
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1D, got ndim={arr.ndim}.")
    if str(arr.device) != device:
        raise ValueError(f"{name} device {arr.device} does not match device {device}.")
    if arr.dtype != dtype:
        raise ValueError(f"{name} dtype {arr.dtype} does not match expected {dtype}.")
    if expected_len is not None and len(arr) != expected_len:
        raise ValueError(f"{name} length {len(arr)} != expected {expected_len}.")
    if min_len is not None and len(arr) < min_len:
        raise ValueError(f"{name} length {len(arr)} < minimum {min_len}.")


def ensure_no_bool(obj: Any, field: str = "input") -> None:
    """Reject bool scalars, bool ndarrays, and sequences containing bool elements."""
    if isinstance(obj, (bool, np.bool_)):
        raise TypeError(f"{field} must contain real numbers, not bool.")
    if isinstance(obj, np.ndarray):
        if obj.dtype == np.bool_:
            raise TypeError(f"{field} must contain real numbers, not bool.")
        if obj.dtype == object:
            for item in obj.flat:
                ensure_no_bool(item, field)
        return
    if isinstance(obj, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"{field} must be a numeric sequence or array, not {type(obj).__name__}.")
    if isinstance(obj, Sequence):
        for item in obj:
            ensure_no_bool(item, field)


def validate_box(box: BoxLike) -> tuple[float, float, float]:
    """Validate an orthorhombic box `[Lx, Ly, Lz]` with finite positive lengths."""
    if isinstance(box, (str, bytes, bytearray, memoryview, Mapping)):
        raise TypeError(f"box must be a 3-element numeric sequence, not {type(box).__name__}.")
    if isinstance(box, np.ndarray):
        if box.ndim != 1 or box.shape[0] != 3:
            raise ValueError(f"box must have length 3, got shape {box.shape}.")
        if box.dtype == np.bool_:
            raise TypeError("box must contain real numbers, not bool.")
        vals = [float(box[0]), float(box[1]), float(box[2])]
    else:
        if len(box) != 3:
            raise ValueError(f"box must have length 3, got {len(box)}.")
        for idx in range(3):
            if isinstance(box[idx], (bool, np.bool_)):
                raise TypeError(f"box[{idx}] must be a real number, not bool.")
        vals = [float(box[0]), float(box[1]), float(box[2])]
    for idx, length in enumerate(vals):
        if not math.isfinite(length) or length <= 0.0:
            raise ValueError(f"box[{idx}] must be finite and > 0, got {length!r}.")
    return (vals[0], vals[1], vals[2])


def validate_positions_array(positions: ArrayLike, np_dtype: np.dtype[Any]) -> np.ndarray:
    """Validate `(N, 3)` finite coordinate array."""
    ensure_no_bool(positions, "positions")
    arr = np.asarray(positions, dtype=np_dtype)
    if arr.size == 0 and arr.ndim == 1 and arr.shape[0] == 0:
        return np.empty((0, 3), dtype=np_dtype)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("positions must contain only finite numbers.")
    return np.ascontiguousarray(arr)


@dataclass(frozen=True)
class CellGrid:
    """3D periodic cell grid matching `CellList.lean` without the 64-cell cap."""

    nx: int
    ny: int
    nz: int
    box: tuple[float, float, float]
    rc: float
    cell_len: tuple[float, float, float]
    num_cells: int

    @property
    def dims(self) -> tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)


def compute_cell_grid(box: BoxLike, rc: float) -> CellGrid:
    """Compute `(nx, ny, nz)` cell counts requiring `M_k >= 3` and `L_k / M_k >= rc`."""
    lx, ly, lz = validate_box(box)
    if isinstance(rc, (bool, np.bool_)):
        raise TypeError("rc must be a real number, not bool.")
    rc_f = float(rc)
    if not math.isfinite(rc_f) or rc_f <= 0.0:
        raise ValueError(f"rc must be finite and > 0, got {rc!r}.")

    dims: list[int] = []
    for axis, length in enumerate((lx, ly, lz)):
        m0 = math.floor(length / rc_f)
        # Guard against IEEE-754 division rounding making L / floor(L / rc) < rc by 1 ULP.
        if m0 > 3 and (length / m0) < rc_f:
            m0 -= 1
        if m0 < 3:
            raise ValueError(
                f"Cell grid requires rc <= L_k / 3 so M_k >= 3 on all axes; "
                f"axis {axis} has L={length}, rc={rc_f}."
            )
        dims.append(m0)

    nx, ny, nz = dims
    num_cells = nx * ny * nz
    if num_cells > _INT32_MAX:
        raise ValueError(
            f"Cell grid has {num_cells} cells, exceeding int32 limit {_INT32_MAX}."
        )
    return CellGrid(
        nx=nx,
        ny=ny,
        nz=nz,
        box=(lx, ly, lz),
        rc=rc_f,
        cell_len=(lx / nx, ly / ny, lz / nz),
        num_cells=num_cells,
    )


def sym_round(x: float | np.ndarray) -> float | np.ndarray:
    """Round half-away-from-zero matching Lean `Float.round` and CUDA `wp.round`."""
    if isinstance(x, (int, float, np.floating)):
        xf = float(x)
        ax = abs(xf)
        fl = math.floor(ax)
        res = fl + 1.0 if (ax - fl) >= 0.5 else fl
        return math.copysign(res, xf)

    arr = np.asarray(x)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    ax = np.abs(arr)
    fl = np.floor(ax)
    half = arr.dtype.type(0.5)
    one = arr.dtype.type(1.0)
    res = np.where((ax - fl) >= half, fl + one, fl)
    return np.copysign(res, arr)


def wrap_positions_host(
    positions: ArrayLike,
    box: BoxLike,
    *,
    dtype: DTypeLike = np.float64,
) -> np.ndarray:
    """Wrap `(N, 3)` positions into `[0, L_k)` on host matching `PBC.wrapPos1DFloat`."""
    np_dtype, *_ = resolve_dtype(dtype)
    pos = validate_positions_array(positions, np_dtype)
    lx, ly, lz = validate_box(box)
    if pos.shape[0] == 0:
        return pos.copy()

    box_arr = np.array([lx, ly, lz], dtype=np_dtype)
    zero = np_dtype.type(0.0)
    wrapped = pos - box_arr * np.floor(pos / box_arr)
    # Clamp -1e-17 (f64) / -1e-8 (f32) floor underflow where x - L * (-1) == L.
    wrapped = np.where(wrapped >= box_arr, zero, wrapped)
    wrapped = np.where(wrapped < zero, wrapped + box_arr, wrapped)
    return np.where(wrapped >= box_arr, zero, wrapped)


def min_image_host(
    ri: ArrayLike,
    rj: ArrayLike,
    box: BoxLike,
    *,
    dtype: DTypeLike = np.float64,
) -> np.ndarray:
    """Compute host minimum-image displacement `min_image(rj - ri)` using `sym_round`."""
    np_dtype, *_ = resolve_dtype(dtype)
    ensure_no_bool(ri, "ri")
    ensure_no_bool(rj, "rj")
    a = np.asarray(ri, dtype=np_dtype)
    b = np.asarray(rj, dtype=np_dtype)
    if a.shape != b.shape or a.shape[-1:] != (3,):
        raise ValueError(f"ri and rj must match shape (..., 3), got {a.shape} and {b.shape}.")
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise ValueError("ri and rj must contain only finite numbers.")
    lx, ly, lz = validate_box(box)
    box_arr = np.array([lx, ly, lz], dtype=np_dtype)
    d = b - a
    return d - box_arr * sym_round(d / box_arr)


@dataclass(frozen=True)
class PBCKernels:
    """Factory-specialized Warp PBC `@wp.func`s and `@wp.kernel`s for one scalar type."""

    wrap1d: Any
    wrap_vec3: Any
    min_image1d: Any
    min_image_vec3: Any
    cell_1d: Any
    wrap_positions_kernel: Any
    min_image_kernel: Any
    compute_cell_keys_kernel: Any
    find_bounds_gather_kernel: Any


@lru_cache(maxsize=8)
def make_pbc_kernels(
    scalar_t: Any,
    vec_t: Any,
    suffix: str,
    use_div_pbc: bool,
) -> PBCKernels:
    """Compile typed PBC helpers and kernels for `(scalar_t, vec_t)`.

    `use_div_pbc=True` preserves exact single-rounding `d / L` for `f64` parity
    with Lean; `use_div_pbc=False` uses `d * inv_L` for `f32` throughput.
    """
    mod = f"atoms_pbc_{suffix}_{'div' if use_div_pbc else 'mul'}"

    @wp.func
    def wrap1d(x: scalar_t, box_len: scalar_t) -> scalar_t:
        w = x - box_len * wp.floor(x / box_len)
        # Clamp floor underflow (e.g. x = -1e-17 f64 or -1e-8 f32) strictly into [0, L).
        if w >= box_len:
            w = scalar_t(0.0)
        elif w < scalar_t(0.0):
            w = w + box_len
            if w >= box_len:
                w = scalar_t(0.0)
        return w

    @wp.func
    def wrap_vec3(r: vec_t, lx: scalar_t, ly: scalar_t, lz: scalar_t) -> vec_t:
        return vec_t(wrap1d(r[0], lx), wrap1d(r[1], ly), wrap1d(r[2], lz))

    if use_div_pbc:

        @wp.func
        def min_image1d(d: scalar_t, box_len: scalar_t, inv_box_len: scalar_t) -> scalar_t:
            return d - box_len * wp.round(d / box_len)

    else:

        @wp.func
        def min_image1d(d: scalar_t, box_len: scalar_t, inv_box_len: scalar_t) -> scalar_t:
            return d - box_len * wp.round(d * inv_box_len)

    @wp.func
    def min_image_vec3(
        d: vec_t,
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
    ) -> vec_t:
        return vec_t(
            min_image1d(d[0], lx, inv_lx),
            min_image1d(d[1], ly, inv_ly),
            min_image1d(d[2], lz, inv_lz),
        )

    @wp.func
    def cell_1d(x: scalar_t, box_len: scalar_t, m: wp.int32) -> wp.int32:
        u = wrap1d(x, box_len)
        idx = wp.int32(wp.floor(u * scalar_t(m) / box_len))
        if idx < 0:
            idx = 0
        elif idx >= m:
            idx = m - 1
        return idx

    @wp.kernel(module=mod)
    def wrap_positions_kernel(
        pos: wp.array(dtype=vec_t),
        out: wp.array(dtype=vec_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        out[tid] = wrap_vec3(pos[tid], lx, ly, lz)

    @wp.kernel(module=mod)
    def min_image_kernel(
        ri: wp.array(dtype=vec_t),
        rj: wp.array(dtype=vec_t),
        out: wp.array(dtype=vec_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        inv_lx: scalar_t,
        inv_ly: scalar_t,
        inv_lz: scalar_t,
        n_pairs: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_pairs:
            return
        out[tid] = min_image_vec3(rj[tid] - ri[tid], lx, ly, lz, inv_lx, inv_ly, inv_lz)

    @wp.kernel(module=mod)
    def compute_cell_keys_kernel(
        pos: wp.array(dtype=vec_t),
        lx: scalar_t,
        ly: scalar_t,
        lz: scalar_t,
        nx: wp.int32,
        ny: wp.int32,
        nz: wp.int32,
        keys: wp.array(dtype=wp.int32),
        vals: wp.array(dtype=wp.int32),
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        r = pos[tid]
        cx = cell_1d(r[0], lx, nx)
        cy = cell_1d(r[1], ly, ny)
        cz = cell_1d(r[2], lz, nz)
        keys[tid] = (cx * ny + cy) * nz + cz
        vals[tid] = tid

    @wp.kernel(module=mod)
    def find_bounds_gather_kernel(
        sorted_keys: wp.array(dtype=wp.int32),
        sorted_vals: wp.array(dtype=wp.int32),
        pos: wp.array(dtype=vec_t),
        cell_starts: wp.array(dtype=wp.int32),
        cell_ends: wp.array(dtype=wp.int32),
        sorted_pos: wp.array(dtype=vec_t),
        n_atoms: wp.int32,
    ):
        tid = wp.tid()
        if tid >= n_atoms:
            return
        orig_i = sorted_vals[tid]
        sorted_pos[tid] = pos[orig_i]
        c = sorted_keys[tid]
        if tid == 0 or sorted_keys[tid - 1] != c:
            cell_starts[c] = tid
        if tid == n_atoms - 1 or sorted_keys[tid + 1] != c:
            cell_ends[c] = tid + 1

    return PBCKernels(
        wrap1d=wrap1d,
        wrap_vec3=wrap_vec3,
        min_image1d=min_image1d,
        min_image_vec3=min_image_vec3,
        cell_1d=cell_1d,
        wrap_positions_kernel=wrap_positions_kernel,
        min_image_kernel=min_image_kernel,
        compute_cell_keys_kernel=compute_cell_keys_kernel,
        find_bounds_gather_kernel=find_bounds_gather_kernel,
    )


def get_pbc_kernels(dtype: DTypeLike = np.float64) -> PBCKernels:
    """Return cached PBC kernels using `d / L` for `f64` and `d * inv_L` for `f32`."""
    _, scalar_t, vec_t, suffix = resolve_dtype(dtype)
    return make_pbc_kernels(scalar_t, vec_t, suffix, use_div_pbc=(suffix == "f64"))


@dataclass
class CellListBuffers:
    """Preallocated GPU buffers for zero-allocation periodic CSR cell lists."""

    capacity: int
    num_cells: int
    end_bit: int
    dtype: np.dtype[Any]
    vec_t: Any
    device: str
    requires_grad: bool
    keys: wp.array
    vals: wp.array
    cell_starts: wp.array
    cell_ends: wp.array
    sorted_pos: wp.array

    @classmethod
    def allocate(
        cls,
        n_atoms: int,
        num_cells: int,
        *,
        dtype: DTypeLike = np.float64,
        device: str = "cuda:0",
        requires_grad: bool = False,
    ) -> Self:
        wp.init()
        np_dtype, _, vec_t, _ = resolve_dtype(dtype)
        dev = str(wp.get_device(device))
        cap = max(0, int(n_atoms))
        nc = max(1, int(num_cells))
        # wp.utils.radix_sort_pairs requires 2 * count capacity for scratch storage.
        sort_cap = 2 * cap
        return cls(
            capacity=cap,
            num_cells=nc,
            end_bit=max(1, (nc - 1).bit_length()),
            dtype=np_dtype,
            vec_t=vec_t,
            device=dev,
            requires_grad=requires_grad,
            keys=wp.empty(sort_cap, dtype=wp.int32, device=dev),
            vals=wp.empty(sort_cap, dtype=wp.int32, device=dev),
            cell_starts=wp.zeros(nc, dtype=wp.int32, device=dev),
            cell_ends=wp.zeros(nc, dtype=wp.int32, device=dev),
            sorted_pos=wp.empty(cap, dtype=vec_t, device=dev, requires_grad=requires_grad),
        )

    def ensure(
        self,
        n_atoms: int,
        num_cells: int,
        *,
        requires_grad: bool | None = None,
    ) -> None:
        """Ensure buffers hold at least `n_atoms` and `num_cells` without shrinking."""
        need_grad = self.requires_grad if requires_grad is None else bool(requires_grad)
        if n_atoms > self.capacity or (need_grad and not self.requires_grad):
            new_cap = max(int(n_atoms), self.capacity)
            sort_cap = 2 * new_cap
            self.keys = wp.empty(sort_cap, dtype=wp.int32, device=self.device)
            self.vals = wp.empty(sort_cap, dtype=wp.int32, device=self.device)
            self.sorted_pos = wp.empty(
                new_cap, dtype=self.vec_t, device=self.device, requires_grad=need_grad
            )
            self.capacity = new_cap
            self.requires_grad = need_grad
        if num_cells > len(self.cell_starts):
            self.cell_starts = wp.zeros(num_cells, dtype=wp.int32, device=self.device)
            self.cell_ends = wp.zeros(num_cells, dtype=wp.int32, device=self.device)
        self.num_cells = num_cells
        self.end_bit = max(1, (num_cells - 1).bit_length())

    def zero_grad(self) -> None:
        if self.sorted_pos.grad is not None:
            self.sorted_pos.grad.zero_()


@dataclass(frozen=True)
class PeriodicCellList:
    """Populated GPU periodic CSR cell list."""

    grid: CellGrid
    buffers: CellListBuffers
    n_atoms: int
    dtype: np.dtype[Any]
    device: str

    @property
    def cell_starts(self) -> wp.array:
        return self.buffers.cell_starts

    @property
    def cell_ends(self) -> wp.array:
        return self.buffers.cell_ends

    @property
    def sorted_pos(self) -> wp.array:
        return self.buffers.sorted_pos

    @property
    def sorted_atom_ids(self) -> wp.array:
        return self.buffers.vals

    @property
    def sorted_keys(self) -> wp.array:
        return self.buffers.keys


def wrap_positions_wp(
    pos_wp: wp.array,
    box: BoxLike,
    out_wp: wp.array | None = None,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> wp.array:
    """Wrap `pos_wp` into `[0, L_k)` on GPU."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(pos_wp.device) if device is None else str(wp.get_device(device))
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    lx, ly, lz = validate_box(box)
    n_atoms = len(pos_wp)
    if out_wp is None:
        out_wp = wp.empty(n_atoms, dtype=vec_t, device=dev)
    else:
        validate_wp_array(out_wp, name="out_wp", device=dev, dtype=vec_t, expected_len=n_atoms)
    if n_atoms == 0:
        return out_wp

    kernels = get_pbc_kernels(np_dtype)
    wp.launch(
        kernels.wrap_positions_kernel,
        dim=n_atoms,
        inputs=[pos_wp, out_wp, scalar_t(lx), scalar_t(ly), scalar_t(lz), n_atoms],
        device=dev,
    )
    return out_wp


def wrap_positions(
    positions: ArrayLike,
    box: BoxLike,
    *,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
) -> np.ndarray:
    """Wrap `(N, 3)` positions into `[0, L_k)` on `device`."""
    wp.init()
    np_dtype, _, vec_t, _ = resolve_dtype(dtype)
    pos_np = validate_positions_array(positions, np_dtype)
    validate_box(box)
    if pos_np.shape[0] == 0:
        return pos_np.copy()
    pos_wp = wp.array(pos_np, dtype=vec_t, device=device)
    out_wp = wrap_positions_wp(pos_wp, box, dtype=np_dtype, device=device)
    return out_wp.numpy().astype(np_dtype, copy=False)


def min_image_displacements_wp(
    ri_wp: wp.array,
    rj_wp: wp.array,
    box: BoxLike,
    out_wp: wp.array | None = None,
    *,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> wp.array:
    """Compute GPU minimum-image displacements `min_image(rj - ri)`."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(ri_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(ri_wp.device) if device is None else str(wp.get_device(device))
    validate_wp_array(ri_wp, name="ri_wp", device=dev, dtype=vec_t)
    n_pairs = len(ri_wp)
    validate_wp_array(rj_wp, name="rj_wp", device=dev, dtype=vec_t, expected_len=n_pairs)
    lx, ly, lz = validate_box(box)
    if out_wp is None:
        out_wp = wp.empty(n_pairs, dtype=vec_t, device=dev)
    else:
        validate_wp_array(out_wp, name="out_wp", device=dev, dtype=vec_t, expected_len=n_pairs)
    if n_pairs == 0:
        return out_wp

    kernels = get_pbc_kernels(np_dtype)
    wp.launch(
        kernels.min_image_kernel,
        dim=n_pairs,
        inputs=[
            ri_wp,
            rj_wp,
            out_wp,
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            scalar_t(1.0 / lx),
            scalar_t(1.0 / ly),
            scalar_t(1.0 / lz),
            n_pairs,
        ],
        device=dev,
    )
    return out_wp


def min_image_displacements(
    ri: ArrayLike,
    rj: ArrayLike,
    box: BoxLike,
    *,
    dtype: DTypeLike = np.float64,
    device: str = "cuda:0",
) -> np.ndarray:
    """Compute minimum-image displacements `min_image(rj - ri)` on `device`."""
    wp.init()
    np_dtype, _, vec_t, _ = resolve_dtype(dtype)
    ri_np = validate_positions_array(ri, np_dtype)
    rj_np = validate_positions_array(rj, np_dtype)
    if ri_np.shape != rj_np.shape:
        raise ValueError(f"ri shape {ri_np.shape} != rj shape {rj_np.shape}.")
    validate_box(box)
    if ri_np.shape[0] == 0:
        return np.empty((0, 3), dtype=np_dtype)
    ri_wp = wp.array(ri_np, dtype=vec_t, device=device)
    rj_wp = wp.array(rj_np, dtype=vec_t, device=device)
    out_wp = min_image_displacements_wp(ri_wp, rj_wp, box, dtype=np_dtype, device=device)
    return out_wp.numpy().astype(np_dtype, copy=False)


def build_cell_list_wp(
    pos_wp: wp.array,
    box: BoxLike,
    rc: float,
    *,
    buffers: CellListBuffers | None = None,
    grid: CellGrid | None = None,
    requires_grad: bool | None = None,
    dtype: DTypeLike | None = None,
    device: str | None = None,
) -> PeriodicCellList:
    """Build a GPU periodic CSR cell list via radix sort without CPU syncs."""
    wp.init()
    np_dtype, scalar_t, vec_t, _ = (
        infer_wp_array_dtype(pos_wp) if dtype is None else resolve_dtype(dtype)
    )
    dev = str(pos_wp.device) if device is None else str(wp.get_device(device))
    validate_wp_array(pos_wp, name="pos_wp", device=dev, dtype=vec_t)
    cell_grid = compute_cell_grid(box, rc) if grid is None else grid
    n_atoms = len(pos_wp)
    need_grad = bool(pos_wp.requires_grad) if requires_grad is None else bool(requires_grad)

    if buffers is None:
        buffers = CellListBuffers.allocate(
            n_atoms,
            cell_grid.num_cells,
            dtype=np_dtype,
            device=dev,
            requires_grad=need_grad,
        )
    else:
        buf_dev = str(wp.get_device(buffers.device))
        if buf_dev != dev:
            raise ValueError(f"buffers device {buffers.device} does not match device {dev}.")
        if buffers.dtype != np_dtype:
            raise ValueError(f"buffers dtype {buffers.dtype} does not match dtype {np_dtype}.")
        buffers.ensure(n_atoms, cell_grid.num_cells, requires_grad=need_grad)

    buffers.cell_starts.zero_()
    buffers.cell_ends.zero_()
    if n_atoms == 0:
        return PeriodicCellList(
            grid=cell_grid,
            buffers=buffers,
            n_atoms=0,
            dtype=np_dtype,
            device=dev,
        )

    lx, ly, lz = cell_grid.box
    kernels = get_pbc_kernels(np_dtype)
    wp.launch(
        kernels.compute_cell_keys_kernel,
        dim=n_atoms,
        inputs=[
            pos_wp,
            scalar_t(lx),
            scalar_t(ly),
            scalar_t(lz),
            cell_grid.nx,
            cell_grid.ny,
            cell_grid.nz,
            buffers.keys,
            buffers.vals,
            n_atoms,
        ],
        device=dev,
    )
    wp.utils.radix_sort_pairs(
        buffers.keys,
        buffers.vals,
        count=n_atoms,
        begin_bit=0,
        end_bit=buffers.end_bit,
    )
    wp.launch(
        kernels.find_bounds_gather_kernel,
        dim=n_atoms,
        inputs=[
            buffers.keys,
            buffers.vals,
            pos_wp,
            buffers.cell_starts,
            buffers.cell_ends,
            buffers.sorted_pos,
            n_atoms,
        ],
        device=dev,
    )
    return PeriodicCellList(
        grid=cell_grid,
        buffers=buffers,
        n_atoms=n_atoms,
        dtype=np_dtype,
        device=dev,
    )
