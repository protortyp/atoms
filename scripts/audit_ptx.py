"""Automated CUDA PTX extraction and instruction-level audit for `atoms` kernels."""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from atoms.lj import get_lj_kernels
from atoms.neighbor_list import get_neighbor_list_kernels
from atoms.pbc import get_pbc_kernels
from atoms.spme import get_spme_kernels

AUDITED_MODULES: tuple[str, ...] = (
    "atoms_lj_f32",
    "atoms_lj_f64",
    "atoms_neighbor_list_f32",
    "atoms_neighbor_list_f64",
    "atoms_pbc_f32_mul",
    "atoms_pbc_f64_div",
    "atoms_spme_f32",
    "atoms_spme_f64",
)

_ENTRY_RE = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_$]+)\s*\(")
_VERSION_RE = re.compile(r"^\s*\.version\s+([0-9]+(?:\.[0-9]+)?)\b", re.MULTILINE)
_TARGET_RE = re.compile(r"^\s*\.target\s+(sm_[0-9]+[a-z]?)\b", re.MULTILINE)
_ADDR_SIZE_RE = re.compile(r"^\s*\.address_size\s+([0-9]+)\b", re.MULTILINE)

_APPROX_RE = re.compile(r"\.approx\b")
_FTZ_RE = re.compile(r"(?i)(?:\.ftz\b|\bftz\b)")
_DIV_FULL_RE = re.compile(r"\bdiv\.full\b")
_RSQRT_RE = re.compile(r"\brsqrt\.")
_RCP_ANY_RE = re.compile(r"\brcp\.")
_RCP_RN_RE = re.compile(r"\brcp\.rn\.")


@dataclass(frozen=True)
class KernelAuditResult:
    name: str
    kind: str
    div_rn_count: int
    fma_rn_count: int
    sqrt_rn_count: int
    add_rz_count: int
    cvt_rzi_same_count: int
    cvt_rmi_count: int
    cvt_rzi_s32_count: int
    rcp_count: int
    rcp_rn_count: int


@dataclass(frozen=True)
class ModuleAuditResult:
    module_name: str
    precision: str
    ptx_version: str | None
    target_sm: str | None
    address_size: int | None
    size_bytes: int
    line_count: int
    fast_math: bool | None
    fuse_fp: bool | None
    approx_count: int
    ftz_count: int
    div_full_count: int
    rsqrt_count: int
    rcp_forward_count: int
    rcp_backward_count: int
    div_rn_count: int
    fma_rn_count: int
    sqrt_rn_count: int
    kernels: tuple[KernelAuditResult, ...]
    violations: tuple[str, ...]
    passed: bool


@dataclass(frozen=True)
class PtxAuditSummary:
    arch: int
    warp_version: str
    modules: tuple[ModuleAuditResult, ...]
    all_passed: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def _precision_for_module(module_name: str) -> str:
    if module_name.endswith("_f32") or "_f32_" in module_name:
        return "f32"
    if module_name.endswith("_f64") or "_f64_" in module_name:
        return "f64"
    raise ValueError(f"Cannot infer scalar precision for module {module_name!r}")


def _split_entries(ptx_text: str) -> list[tuple[str, str, str]]:
    """Split PTX into `(name, kind, comment_stripped_body)` tuples by brace depth."""
    code = _strip_comments(ptx_text)
    entries: list[tuple[str, str, str]] = []
    for match in _ENTRY_RE.finditer(code):
        name = match.group(1)
        paren_close = code.find(")", match.end() - 1)
        if paren_close == -1:
            continue
        brace_open = code.find("{", paren_close)
        if brace_open == -1:
            continue
        depth = 0
        end_idx = brace_open
        for idx in range(brace_open, len(code)):
            ch = code[idx]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    end_idx = idx + 1
                    break
        body = code[brace_open:end_idx]
        if name.endswith("_cuda_kernel_forward"):
            kind = "forward"
        elif name.endswith("_cuda_kernel_backward"):
            kind = "backward"
        else:
            kind = "unknown"
        entries.append((name, kind, body))
    return entries


def _count_op(body: str, pattern: str) -> int:
    return len(re.findall(pattern, body))


def _audit_kernel_metrics(name: str, kind: str, body: str, stype: str) -> KernelAuditResult:
    return KernelAuditResult(
        name=name,
        kind=kind,
        div_rn_count=_count_op(body, rf"\bdiv\.rn\.{stype}\b"),
        fma_rn_count=_count_op(body, rf"\bfma\.rn\.{stype}\b"),
        sqrt_rn_count=_count_op(body, rf"\bsqrt\.rn\.{stype}\b"),
        add_rz_count=_count_op(body, rf"\badd\.rz\.{stype}\b"),
        cvt_rzi_same_count=_count_op(body, rf"\bcvt\.rzi\.{stype}\.{stype}\b"),
        cvt_rmi_count=_count_op(body, rf"\bcvt\.rmi\.{stype}\.{stype}\b"),
        cvt_rzi_s32_count=_count_op(body, rf"\bcvt\.rzi\.s32\.{stype}\b"),
        rcp_count=_count_op(body, r"\brcp\."),
        rcp_rn_count=_count_op(body, rf"\brcp\.rn\.{stype}\b"),
    )


def _find_forward_kernels(
    entries: Sequence[tuple[str, str, str]],
    metrics: Sequence[KernelAuditResult],
    kernel_short_name: str,
) -> list[tuple[KernelAuditResult, str]]:
    pat = re.compile(rf"(?:^|__){re.escape(kernel_short_name)}(?:_|$)")
    found: list[tuple[KernelAuditResult, str]] = []
    for (name, kind, body), res in zip(entries, metrics, strict=True):
        if kind == "forward" and pat.search(name):
            found.append((res, body))
    return found


def _has_dot_fma_chain(body: str, stype: str) -> bool:
    """Verify `mul(y,y) -> fma.rn(x,x,y2) -> fma.rn(z,z,xy2)` register flow."""
    mul_sq_re = re.compile(
        rf"\bmul\.{stype}\s+(%\w+),\s*(%\w+),\s*\2\s*;"
    )
    fma_sq_re = re.compile(
        rf"\bfma\.rn\.{stype}\s+(%\w+),\s*(%\w+),\s*\2,\s*(%\w+)\s*;"
    )
    sq_mul_dests = {m.group(1) for m in mul_sq_re.finditer(body)}
    first_fma_dests: set[str] = set()
    second_fma_found = False
    for m in fma_sq_re.finditer(body):
        dst, _, addend = m.group(1), m.group(2), m.group(3)
        if addend in first_fma_dests:
            second_fma_found = True
        if addend in sq_mul_dests:
            first_fma_dests.add(dst)
    return second_fma_found


def _has_two_sr12_fma(body: str, stype: str) -> bool:
    """Verify `mul(sr6, sr6) -> fma.rn(sr6, sr6, sr12)` register flow."""
    mul_sq_re = re.compile(rf"\bmul\.{stype}\s+(%\w+),\s*(%\w+),\s*\2\s*;")
    fma_sq_re = re.compile(rf"\bfma\.rn\.{stype}\s+%\w+,\s*(%\w+),\s*\1,\s*(%\w+)\s*;")
    sq_pairs = {(m.group(1), m.group(2)) for m in mul_sq_re.finditer(body)}
    for m in fma_sq_re.finditer(body):
        if (m.group(2), m.group(1)) in sq_pairs:
            return True
    return False


def _has_sequential_force_sub_accum(body: str, stype: str) -> bool:
    """Verify `mul + in-place sub` 3D force accumulation precedes final global stores."""
    lines = body.splitlines()
    mul_re = re.compile(rf"^\s*mul\.{stype}\s+(%\w+),\s*%\w+,\s*%\w+\s*;")
    sub_re = re.compile(rf"^\s*sub\.{stype}\s+(%\w+),\s*\1,\s*(%\w+)\s*;")
    st_re = re.compile(rf"^\s*st\.global\.{stype}\s+\[[^\]]+\],\s*(%\w+)\s*;")

    mul_line_by_dst: dict[str, int] = {}
    accum_regs: list[tuple[str, int]] = []
    for idx, line in enumerate(lines):
        m_mul = mul_re.match(line)
        if m_mul:
            mul_line_by_dst[m_mul.group(1)] = idx
            continue
        m_sub = sub_re.match(line)
        if m_sub:
            acc_reg, tmp_reg = m_sub.group(1), m_sub.group(2)
            if tmp_reg in mul_line_by_dst:
                accum_regs.append((acc_reg, idx))

    if len(accum_regs) < 3:
        return False

    accum_reg_map = {reg: idx for reg, idx in accum_regs}
    stored_accum_lines: list[int] = []
    for idx, line in enumerate(lines):
        m_st = st_re.match(line)
        if m_st:
            reg = m_st.group(1)
            if reg in accum_reg_map and idx > accum_reg_map[reg]:
                stored_accum_lines.append(idx)

    if len(stored_accum_lines) < 3:
        return False

    # Require all force stores to sit after the last accumulation step (no per-pair global store).
    last_accum_line = max(idx for _, idx in accum_regs)
    return min(stored_accum_lines) > last_accum_line


def audit_ptx_text(
    module_name: str,
    ptx_text: str,
    options: Mapping[str, Any],
    *,
    expected_arch: int | None = None,
) -> ModuleAuditResult:
    """Audit extracted PTX text and Warp module options for `module_name`."""
    stype = _precision_for_module(module_name)
    violations: list[str] = []

    fast_math = options.get("fast_math")
    fuse_fp = options.get("fuse_fp")
    if fast_math is not False:
        violations.append(f"Expected fast_math=False, got {fast_math!r}")
    if fuse_fp is not True:
        violations.append(f"Expected fuse_fp=True, got {fuse_fp!r}")

    code = _strip_comments(ptx_text)
    ver_m = _VERSION_RE.search(code)
    tgt_m = _TARGET_RE.search(code)
    addr_m = _ADDR_SIZE_RE.search(code)
    ptx_version = ver_m.group(1) if ver_m else None
    target_sm = tgt_m.group(1) if tgt_m else None
    address_size = int(addr_m.group(1)) if addr_m else None

    if ptx_version is None:
        violations.append("Missing PTX .version directive")
    if target_sm is None:
        violations.append("Missing PTX .target sm_XX directive")
    elif expected_arch is not None and target_sm != f"sm_{expected_arch}":
        violations.append(f"Expected .target sm_{expected_arch}, got {target_sm}")
    if address_size != 64:
        violations.append(f"Expected .address_size 64, got {address_size!r}")

    approx_count = len(_APPROX_RE.findall(code))
    ftz_count = len(_FTZ_RE.findall(code))
    div_full_count = len(_DIV_FULL_RE.findall(code))
    rsqrt_count = len(_RSQRT_RE.findall(code))
    if approx_count != 0:
        violations.append(f"Forbidden .approx modifier count={approx_count}")
    if ftz_count != 0:
        violations.append(f"Forbidden .ftz modifier count={ftz_count} (breaks subnormals)")
    if div_full_count != 0:
        violations.append(f"Forbidden div.full count={div_full_count}")
    if rsqrt_count != 0:
        violations.append(f"Forbidden rsqrt instruction count={rsqrt_count}")

    entries = _split_entries(ptx_text)
    if not entries:
        violations.append("No .visible .entry kernels found in PTX")

    kernel_results = tuple(
        _audit_kernel_metrics(name, kind, body, stype) for name, kind, body in entries
    )

    rcp_forward_count = 0
    rcp_backward_count = 0
    for res, (_, _, body) in zip(kernel_results, entries, strict=True):
        if res.kind == "forward":
            rcp_forward_count += res.rcp_count
            if res.rcp_count != 0:
                violations.append(f"Forward kernel {res.name} has forbidden rcp ({res.rcp_count})")
        elif res.kind == "backward":
            rcp_backward_count += res.rcp_count
            if res.rcp_count > 0:
                is_disp_bwd = "check_displacement_kernel" in res.name
                if not is_disp_bwd:
                    violations.append(
                        f"Backward kernel {res.name} has unexpected rcp ({res.rcp_count})"
                    )
                elif res.rcp_rn_count != res.rcp_count:
                    violations.append(
                        f"Backward kernel {res.name} has non-IEEE-rn rcp "
                        f"({res.rcp_count} total vs {res.rcp_rn_count} rcp.rn)"
                    )
                elif re.search(r"\brcp\.approx\.", body):
                    violations.append(f"Backward kernel {res.name} uses rcp.approx")
        else:
            if res.rcp_count != 0:
                violations.append(f"Kernel {res.name} has forbidden rcp ({res.rcp_count})")

    # Module-specific structural and instruction-correspondence checks.
    if module_name in ("atoms_lj_f32", "atoms_lj_f64"):
        for kname in ("naive_kernel", "cell_kernel", "verlet_kernel"):
            matches = _find_forward_kernels(entries, kernel_results, kname)
            if not matches:
                violations.append(f"Missing forward kernel {kname}")
                continue
            for kres, body in matches:
                if kres.div_rn_count == 0:
                    violations.append(f"{kres.name}: missing div.rn.{stype}")
                if kres.fma_rn_count < 3:
                    violations.append(
                        f"{kres.name}: expected >=3 fma.rn.{stype}, got {kres.fma_rn_count}"
                    )
                if not _has_dot_fma_chain(body, stype):
                    violations.append(
                        f"{kres.name}: missing wp.dot mul+fma.rn+fma.rn chain"
                    )
                if not _has_two_sr12_fma(body, stype):
                    violations.append(
                        f"{kres.name}: missing fma.rn(sr6, sr6, sr12) for 2*sr12"
                    )
                if kres.add_rz_count == 0 or kres.cvt_rzi_same_count == 0:
                    violations.append(
                        f"{kres.name}: missing wp.round add.rz.{stype} + cvt.rzi.{stype}.{stype}"
                    )
                if not _has_sequential_force_sub_accum(body, stype):
                    violations.append(
                        f"{kres.name}: missing sequential mul+sub force accum before st.global"
                    )
        for kname in ("naive_energy_kernel", "cell_energy_kernel", "verlet_energy_kernel"):
            matches = _find_forward_kernels(entries, kernel_results, kname)
            if not matches:
                violations.append(f"Missing forward kernel {kname}")
                continue
            for kres, body in matches:
                if kres.div_rn_count == 0:
                    violations.append(f"{kres.name}: missing div.rn.{stype}")
                if kres.fma_rn_count < 2:
                    violations.append(
                        f"{kres.name}: expected >=2 fma.rn.{stype}, got {kres.fma_rn_count}"
                    )
                if not _has_dot_fma_chain(body, stype):
                    violations.append(
                        f"{kres.name}: missing wp.dot mul+fma.rn+fma.rn chain"
                    )
                if kres.add_rz_count == 0 or kres.cvt_rzi_same_count == 0:
                    violations.append(
                        f"{kres.name}: missing wp.round add.rz.{stype} + cvt.rzi.{stype}.{stype}"
                    )
                if not re.search(rf"\batom\.(?:global\.)?add\.{stype}\b", body):
                    violations.append(
                        f"{kres.name}: missing atom.add.{stype} energy reduction"
                    )

    elif module_name in ("atoms_neighbor_list_f32", "atoms_neighbor_list_f64"):
        for kname in ("build_cell_nl_kernel", "build_naive_nl_kernel", "check_displacement_kernel"):
            matches = _find_forward_kernels(entries, kernel_results, kname)
            if not matches:
                violations.append(f"Missing forward kernel {kname}")
                continue
            for kres, body in matches:
                if stype == "f32" and kres.div_rn_count != 0:
                    violations.append(
                        f"{kres.name}: expected 0 div.rn.f32 (inv_L mul path), "
                        f"got {kres.div_rn_count}"
                    )
                if stype == "f64" and kres.div_rn_count == 0:
                    violations.append(
                        f"{kres.name}: expected div.rn.f64 > 0 (d/L div path)"
                    )
                if kres.fma_rn_count == 0:
                    violations.append(f"{kres.name}: missing fma.rn.{stype} in wp.dot")
                if not _has_dot_fma_chain(body, stype):
                    violations.append(
                        f"{kres.name}: missing wp.dot mul+fma.rn+fma.rn chain"
                    )
                if kres.add_rz_count == 0 or kres.cvt_rzi_same_count == 0:
                    violations.append(
                        f"{kres.name}: missing wp.round add.rz.{stype} + cvt.rzi.{stype}.{stype}"
                    )
                if kname == "check_displacement_kernel" and kres.sqrt_rn_count == 0:
                    violations.append(f"{kres.name}: missing sqrt.rn.{stype}")
        coord_matches = _find_forward_kernels(entries, kernel_results, "max_abs_coord_kernel")
        if not coord_matches:
            violations.append("Missing forward kernel max_abs_coord_kernel")
        for kres, body in coord_matches:
            if kres.div_rn_count != 0:
                violations.append(
                    f"{kres.name}: unexpected div.rn.{stype} ({kres.div_rn_count})"
                )
            if not re.search(rf"\babs\.{stype}\b", body):
                violations.append(f"{kres.name}: missing abs.{stype}")
            if not re.search(rf"\bmax\.{stype}\b", body):
                violations.append(f"{kres.name}: missing max.{stype}")
            cas_type = "b32" if stype == "f32" else "b64"
            if not re.search(rf"\batom\.global\.cas\.{cas_type}\b", body):
                violations.append(f"{kres.name}: missing atom.global.cas.{cas_type}")

    elif module_name in ("atoms_pbc_f32_mul", "atoms_pbc_f64_div"):
        wrap_matches = _find_forward_kernels(entries, kernel_results, "wrap_positions_kernel")
        if not wrap_matches:
            violations.append("Missing forward kernel wrap_positions_kernel")
        for kres, _ in wrap_matches:
            if kres.div_rn_count == 0:
                violations.append(f"{kres.name}: missing div.rn.{stype} in wrap1d")
            if kres.cvt_rmi_count == 0:
                violations.append(f"{kres.name}: missing cvt.rmi.{stype}.{stype} (wp.floor)")

        cell_matches = _find_forward_kernels(entries, kernel_results, "compute_cell_keys_kernel")
        if not cell_matches:
            violations.append("Missing forward kernel compute_cell_keys_kernel")
        for kres, _ in cell_matches:
            if kres.div_rn_count == 0:
                violations.append(f"{kres.name}: missing div.rn.{stype} in cell_1d")
            if kres.cvt_rmi_count == 0:
                violations.append(f"{kres.name}: missing cvt.rmi.{stype}.{stype} (wp.floor)")
            if kres.cvt_rzi_s32_count == 0:
                violations.append(f"{kres.name}: missing cvt.rzi.s32.{stype} (wp.int32 cast)")

        min_matches = _find_forward_kernels(entries, kernel_results, "min_image_kernel")
        if not min_matches:
            violations.append("Missing forward kernel min_image_kernel")
        for kres, _ in min_matches:
            if kres.add_rz_count == 0 or kres.cvt_rzi_same_count == 0:
                violations.append(
                    f"{kres.name}: missing wp.round add.rz.{stype} + cvt.rzi.{stype}.{stype}"
                )
            if module_name == "atoms_pbc_f32_mul" and kres.div_rn_count != 0:
                violations.append(
                    f"{kres.name}: expected 0 div.rn.f32 in min_image_kernel, "
                    f"got {kres.div_rn_count}"
                )
            if module_name == "atoms_pbc_f64_div" and kres.div_rn_count == 0:
                violations.append(f"{kres.name}: expected div.rn.f64 > 0 in min_image_kernel")

    elif module_name in ("atoms_spme_f32", "atoms_spme_f64"):
        for kname in ("bspline_spread_atomic_o5", "bspline_spread_det_o5", "bspline_gather_o5"):
            matches = _find_forward_kernels(entries, kernel_results, kname)
            if not matches:
                violations.append(f"Missing forward kernel {kname}")
                continue
            for kres, _ in matches:
                if kres.fma_rn_count == 0:
                    violations.append(f"{kres.name}: missing fma.rn.{stype}")
        recip_matches = _find_forward_kernels(entries, kernel_results, "recip_multiply")
        if not recip_matches:
            violations.append("Missing forward kernel recip_multiply")
        for kres, _ in recip_matches:
            if kres.fma_rn_count == 0:
                violations.append(f"{kres.name}: missing fma.rn.{stype}")
        for kname in ("real_naive", "real_cell", "real_verlet", "spce_mol_verlet_real_lj"):
            matches = _find_forward_kernels(entries, kernel_results, kname)
            if not matches:
                violations.append(f"Missing forward kernel {kname}")
                continue
            for kres, body in matches:
                if kres.div_rn_count == 0:
                    violations.append(f"{kres.name}: missing div.rn.{stype}")
                if kres.sqrt_rn_count == 0:
                    violations.append(f"{kres.name}: missing sqrt.rn.{stype}")
                if kres.fma_rn_count < 6:
                    violations.append(
                        f"{kres.name}: expected >=6 fma.rn.{stype}, got {kres.fma_rn_count}"
                    )
                if not _has_dot_fma_chain(body, stype):
                    violations.append(
                        f"{kres.name}: missing wp.dot mul+fma.rn+fma.rn chain"
                    )

    div_rn_count = sum(k.div_rn_count for k in kernel_results)
    fma_rn_count = sum(k.fma_rn_count for k in kernel_results)
    sqrt_rn_count = sum(k.sqrt_rn_count for k in kernel_results)

    return ModuleAuditResult(
        module_name=module_name,
        precision=stype,
        ptx_version=ptx_version,
        target_sm=target_sm,
        address_size=address_size,
        size_bytes=len(ptx_text.encode("utf-8")),
        line_count=len(ptx_text.splitlines()),
        fast_math=bool(fast_math) if fast_math is not None else None,
        fuse_fp=bool(fuse_fp) if fuse_fp is not None else None,
        approx_count=approx_count,
        ftz_count=ftz_count,
        div_full_count=div_full_count,
        rsqrt_count=rsqrt_count,
        rcp_forward_count=rcp_forward_count,
        rcp_backward_count=rcp_backward_count,
        div_rn_count=div_rn_count,
        fma_rn_count=fma_rn_count,
        sqrt_rn_count=sqrt_rn_count,
        kernels=kernel_results,
        violations=tuple(violations),
        passed=(len(violations) == 0),
    )


def instantiate_modules() -> None:
    """Initialize Warp and instantiate all audited `f32`/`f64` kernel modules."""
    wp.init()
    for dt in (np.float32, np.float64):
        get_pbc_kernels(dt)
        get_neighbor_list_kernels(dt)
        get_lj_kernels(dt)
        get_spme_kernels(dt)


def resolve_target_arch(arch: int | None = None) -> int:
    if arch is not None:
        return int(arch)
    wp.init()
    if wp.is_cuda_available():
        return int(wp.get_device("cuda:0").arch)
    return 86


def extract_module_ptx(
    module_name: str,
    out_dir: Path,
    arch: int | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Compile `module_name` to PTX inside `out_dir` via AOT compilation."""
    instantiate_modules()
    target_arch = resolve_target_arch(arch)
    mod = wp.get_module(module_name)
    if mod is None:
        raise ValueError(f"Warp module {module_name!r} is not registered")
    options = {
        "fast_math": bool(mod.options.get("fast_math")),
        "fuse_fp": bool(mod.options.get("fuse_fp")),
        "enable_backward": bool(mod.options.get("enable_backward")),
        "block_dim": int(mod.options.get("block_dim", 0)),
    }
    mod_dir = out_dir / module_name
    mod_dir.mkdir(parents=True, exist_ok=True)
    # Bypass Module.load's in-process exec cache so PTX is always emitted even after .cubin loads.
    wp.compile_aot_module(mod, module_dir=str(mod_dir), arch=target_arch, use_ptx=True)
    ptx_files = sorted(mod_dir.glob("*.ptx"))
    if len(ptx_files) != 1:
        raise RuntimeError(f"Expected 1 PTX file in {mod_dir}, found {ptx_files}")
    return ptx_files[0], options


def run_ptx_audit(
    modules: Sequence[str] = AUDITED_MODULES,
    arch: int | None = None,
) -> PtxAuditSummary:
    """Extract and audit PTX for `modules` inside an ephemeral temporary directory."""
    instantiate_modules()
    target_arch = resolve_target_arch(arch)
    results: list[ModuleAuditResult] = []
    with tempfile.TemporaryDirectory(prefix="atoms_ptx_audit_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        for mod_name in modules:
            ptx_path, options = extract_module_ptx(mod_name, tmp_path, arch=target_arch)
            ptx_text = ptx_path.read_text(encoding="utf-8")
            results.append(
                audit_ptx_text(mod_name, ptx_text, options, expected_arch=target_arch)
            )
    return PtxAuditSummary(
        arch=target_arch,
        warp_version=str(wp.__version__),
        modules=tuple(results),
        all_passed=all(r.passed for r in results),
    )


def format_markdown_report(summary: PtxAuditSummary) -> str:
    """Format a terse numbers-first Markdown audit matrix."""
    lines = [
        (
            f"PTX Audit (`warp {summary.warp_version}`, `sm_{summary.arch}`, "
            f"status={'PASS' if summary.all_passed else 'FAIL'})"
        ),
        "",
        (
            "| Module | Prec | Size (B) | Lines | `fast_math` / `fuse_fp` | `.approx` | `.ftz` "
            "| `div.full` | `rsqrt` | `rcp` (FWD/BWD) | `div.rn` | `fma.rn` | `sqrt.rn` | Status |"
        ),
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|",
    ]
    for m in summary.modules:
        status = "PASS" if m.passed else "FAIL"
        lines.append(
            f"| `{m.module_name}` | `{m.precision}` | {m.size_bytes:,} | {m.line_count:,} | "
            f"`{m.fast_math}` / `{m.fuse_fp}` | {m.approx_count} | {m.ftz_count} | "
            f"{m.div_full_count} | {m.rsqrt_count} | {m.rcp_forward_count} / "
            f"{m.rcp_backward_count} | {m.div_rn_count} | {m.fma_rn_count:,} | "
            f"{m.sqrt_rn_count} | {status} |"
        )
    failing = [m for m in summary.modules if not m.passed]
    if failing:
        lines.append("")
        lines.append("Violations:")
        for m in failing:
            for v in m.violations:
                lines.append(f"- `{m.module_name}`: {v}")
    return "\n".join(lines)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Audit compiled CUDA PTX for atoms modules.")
    parser.add_argument(
        "--arch",
        type=int,
        default=None,
        help="Target SM architecture integer (default: active CUDA device or 86).",
    )
    parser.add_argument(
        "--modules",
        nargs="+",
        choices=AUDITED_MODULES,
        default=list(AUDITED_MODULES),
        help="Subset of Warp modules to audit.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        metavar="PATH",
        help="Write JSON report to PATH (or stdout when passed without PATH or with '-').",
    )
    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print terse Markdown audit table to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    summary = run_ptx_audit(modules=tuple(args.modules), arch=args.arch)
    payload = json.dumps(summary.to_dict(), indent=2)

    if args.json is not None:
        if args.json == "-":
            print(payload)
        else:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(payload + "\n", encoding="utf-8")

    if args.markdown or args.json != "-":
        print(format_markdown_report(summary))

    return 0 if summary.all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
