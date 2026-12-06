"""Positive and negative tests for CUDA PTX instruction auditing (`scripts/audit_ptx.py`)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_AUDIT_SCRIPT = _REPO_ROOT / "scripts" / "audit_ptx.py"
_SPEC = importlib.util.spec_from_file_location("audit_ptx", _AUDIT_SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
audit_ptx = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = audit_ptx
_SPEC.loader.exec_module(audit_ptx)


_VALID_SYNTHETIC_PBC_F32 = """\
.version 9.4
.target sm_86
.address_size 64

.visible .entry wrap_positions_kernel_cuda_kernel_forward() {
    .reg .f32 %f<4>;
    div.rn.f32 %f1, %f2, %f3;
    cvt.rmi.f32.f32 %f0, %f1;
    ret;
}

.visible .entry compute_cell_keys_kernel_cuda_kernel_forward() {
    .reg .f32 %f<4>;
    .reg .s32 %r<2>;
    div.rn.f32 %f1, %f2, %f3;
    cvt.rmi.f32.f32 %f0, %f1;
    cvt.rzi.s32.f32 %r1, %f0;
    ret;
}

.visible .entry min_image_kernel_cuda_kernel_forward() {
    .reg .f32 %f<4>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f0, %f1;
    ret;
}
"""

_VALID_SYNTHETIC_NL_F32 = """\
.version 9.4
.target sm_86
.address_size 64

.visible .entry build_cell_nl_kernel_cuda_kernel_forward() {
    .reg .f32 %f<10>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    ret;
}

.visible .entry build_naive_nl_kernel_cuda_kernel_forward() {
    .reg .f32 %f<10>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    ret;
}

.visible .entry check_displacement_kernel_cuda_kernel_forward() {
    .reg .f32 %f<10>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    sqrt.rn.f32 %f8, %f7;
    ret;
}

.visible .entry check_displacement_kernel_cuda_kernel_backward() {
    .reg .f32 %f<4>;
    rcp.rn.f32 %f1, %f2;
    ret;
}

.visible .entry max_abs_coord_kernel_cuda_kernel_forward() {
    .reg .f32 %f<6>;
    .reg .b32 %r<4>;
    .reg .u64 %rd<2>;
    abs.f32 %f1, %f2;
    max.f32 %f3, %f1, %f4;
    atom.global.cas.b32 %r1, [%rd1], %r2, %r3;
    ret;
}
"""

_VALID_SYNTHETIC_LJ_F32 = """\
.version 9.4
.target sm_86
.address_size 64

.visible .entry naive_kernel_cuda_kernel_forward() {
    .reg .f32 %f<30>;
    .reg .u64 %rd<2>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    div.rn.f32 %f8, %f9, %f7;
    mul.f32 %f10, %f8, %f8;
    mul.f32 %f11, %f8, %f10;
    mul.f32 %f12, %f11, %f11;
    fma.rn.f32 %f13, %f11, %f11, %f12;
    mul.f32 %f14, %f1, %f13;
    sub.f32 %f20, %f20, %f14;
    mul.f32 %f15, %f2, %f13;
    sub.f32 %f21, %f21, %f15;
    mul.f32 %f16, %f3, %f13;
    sub.f32 %f22, %f22, %f16;
    st.global.f32 [%rd1], %f20;
    st.global.f32 [%rd1+4], %f21;
    st.global.f32 [%rd1+8], %f22;
    ret;
}

.visible .entry cell_kernel_cuda_kernel_forward() {
    .reg .f32 %f<30>;
    .reg .u64 %rd<2>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    div.rn.f32 %f8, %f9, %f7;
    mul.f32 %f10, %f8, %f8;
    mul.f32 %f11, %f8, %f10;
    mul.f32 %f12, %f11, %f11;
    fma.rn.f32 %f13, %f11, %f11, %f12;
    mul.f32 %f14, %f1, %f13;
    sub.f32 %f20, %f20, %f14;
    mul.f32 %f15, %f2, %f13;
    sub.f32 %f21, %f21, %f15;
    mul.f32 %f16, %f3, %f13;
    sub.f32 %f22, %f22, %f16;
    st.global.f32 [%rd1], %f20;
    st.global.f32 [%rd1+4], %f21;
    st.global.f32 [%rd1+8], %f22;
    ret;
}

.visible .entry verlet_kernel_cuda_kernel_forward() {
    .reg .f32 %f<30>;
    .reg .u64 %rd<2>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    div.rn.f32 %f8, %f9, %f7;
    mul.f32 %f10, %f8, %f8;
    mul.f32 %f11, %f8, %f10;
    mul.f32 %f12, %f11, %f11;
    fma.rn.f32 %f13, %f11, %f11, %f12;
    mul.f32 %f14, %f1, %f13;
    sub.f32 %f20, %f20, %f14;
    mul.f32 %f15, %f2, %f13;
    sub.f32 %f21, %f21, %f15;
    mul.f32 %f16, %f3, %f13;
    sub.f32 %f22, %f22, %f16;
    st.global.f32 [%rd1], %f20;
    st.global.f32 [%rd1+4], %f21;
    st.global.f32 [%rd1+8], %f22;
    ret;
}

.visible .entry naive_energy_kernel_cuda_kernel_forward() {
    .reg .f32 %f<16>;
    .reg .u64 %rd<2>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    div.rn.f32 %f8, %f9, %f7;
    atom.global.add.f32 %f10, [%rd1], %f8;
    ret;
}

.visible .entry cell_energy_kernel_cuda_kernel_forward() {
    .reg .f32 %f<16>;
    .reg .u64 %rd<2>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    div.rn.f32 %f8, %f9, %f7;
    atom.global.add.f32 %f10, [%rd1], %f8;
    ret;
}

.visible .entry verlet_energy_kernel_cuda_kernel_forward() {
    .reg .f32 %f<16>;
    .reg .u64 %rd<2>;
    add.rz.f32 %f1, %f2, %f3;
    cvt.rzi.f32.f32 %f4, %f1;
    mul.f32 %f5, %f1, %f1;
    fma.rn.f32 %f6, %f2, %f2, %f5;
    fma.rn.f32 %f7, %f3, %f3, %f6;
    div.rn.f32 %f8, %f9, %f7;
    atom.global.add.f32 %f10, [%rd1], %f8;
    ret;
}
"""

_DEFAULT_OPTS: dict[str, Any] = {"fast_math": False, "fuse_fp": True}


@pytest.fixture(scope="module")
def ptx_summary() -> Any:
    """Compile and audit PTX once for all 6 core modules in an isolated tempdir."""
    return audit_ptx.run_ptx_audit()


def test_ptx_audit_all_modules_pass(ptx_summary: Any) -> None:
    assert ptx_summary.all_passed is True
    names = [m.module_name for m in ptx_summary.modules]
    assert names == list(audit_ptx.AUDITED_MODULES)
    for mod in ptx_summary.modules:
        assert mod.passed is True, f"{mod.module_name} violations: {mod.violations}"
        assert mod.ptx_version is not None
        assert mod.target_sm == f"sm_{ptx_summary.arch}"
        assert mod.address_size == 64
        assert mod.size_bytes > 0
        assert mod.line_count > 0


def test_ptx_module_options_no_fast_math(ptx_summary: Any) -> None:
    for mod in ptx_summary.modules:
        assert mod.fast_math is False
        assert mod.fuse_fp is True


def test_ptx_no_approx_ftz_divfull_rsqrt(ptx_summary: Any) -> None:
    by_name = {m.module_name: m for m in ptx_summary.modules}
    for mod in ptx_summary.modules:
        assert mod.approx_count == 0
        assert mod.ftz_count == 0
        assert mod.div_full_count == 0
        assert mod.rsqrt_count == 0
        assert mod.rcp_forward_count == 0
    for mod_name in ("atoms_lj_f32", "atoms_lj_f64", "atoms_pbc_f32_mul", "atoms_pbc_f64_div"):
        assert by_name[mod_name].rcp_backward_count == 0
    for mod_name in ("atoms_neighbor_list_f32", "atoms_neighbor_list_f64"):
        assert by_name[mod_name].rcp_backward_count == 1


def test_ptx_lj_instructions_and_accumulation(ptx_summary: Any) -> None:
    by_name = {m.module_name: m for m in ptx_summary.modules}
    for mod_name in ("atoms_lj_f32", "atoms_lj_f64"):
        mod = by_name[mod_name]
        assert mod.div_rn_count > 0
        assert mod.fma_rn_count > 0
        assert mod.sqrt_rn_count == 0
        fwd_by_short = {
            k.name: k for k in mod.kernels if k.kind == "forward"
        }
        for short in ("naive_kernel", "cell_kernel", "verlet_kernel"):
            matches = [k for name, k in fwd_by_short.items() if f"__{short}_" in name]
            assert len(matches) == 1
            k = matches[0]
            assert k.div_rn_count > 0
            assert k.fma_rn_count >= 3
            assert k.add_rz_count > 0
            assert k.cvt_rzi_same_count > 0


def test_ptx_neighbor_list_and_pbc_instructions(ptx_summary: Any) -> None:
    by_name = {m.module_name: m for m in ptx_summary.modules}

    nl32 = by_name["atoms_neighbor_list_f32"]
    assert nl32.div_rn_count == 0
    assert nl32.fma_rn_count > 0
    assert nl32.sqrt_rn_count > 0
    nl32_disp = [
        k for k in nl32.kernels if k.kind == "forward" and "check_displacement_kernel" in k.name
    ]
    assert len(nl32_disp) == 1 and nl32_disp[0].sqrt_rn_count > 0

    nl64 = by_name["atoms_neighbor_list_f64"]
    assert nl64.div_rn_count > 0
    assert nl64.fma_rn_count > 0
    assert nl64.sqrt_rn_count > 0
    nl64_disp = [
        k for k in nl64.kernels if k.kind == "forward" and "check_displacement_kernel" in k.name
    ]
    assert len(nl64_disp) == 1 and nl64_disp[0].sqrt_rn_count > 0

    for mod_name, expected_min_img_div in (("atoms_pbc_f32_mul", 0), ("atoms_pbc_f64_div", 1)):
        pbc = by_name[mod_name]
        wrap_k = [k for k in pbc.kernels if k.kind == "forward" and "wrap_positions_kernel" in k.name]
        cell_k = [
            k for k in pbc.kernels if k.kind == "forward" and "compute_cell_keys_kernel" in k.name
        ]
        min_k = [k for k in pbc.kernels if k.kind == "forward" and "min_image_kernel" in k.name]
        assert len(wrap_k) == 1 and wrap_k[0].cvt_rmi_count > 0 and wrap_k[0].div_rn_count > 0
        assert (
            len(cell_k) == 1
            and cell_k[0].cvt_rmi_count > 0
            and cell_k[0].cvt_rzi_s32_count > 0
            and cell_k[0].div_rn_count > 0
        )
        assert len(min_k) == 1
        assert min_k[0].add_rz_count > 0 and min_k[0].cvt_rzi_same_count > 0
        if expected_min_img_div == 0:
            assert min_k[0].div_rn_count == 0
        else:
            assert min_k[0].div_rn_count > 0


def test_ptx_cli_json_and_markdown(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    json_out = tmp_path / "ptx_report.json"
    rc = audit_ptx.main(
        ["--modules", "atoms_pbc_f32_mul", "--json", str(json_out), "--markdown"]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert "atoms_pbc_f32_mul" in captured.out
    assert "PASS" in captured.out
    data = json.loads(json_out.read_text(encoding="utf-8"))
    assert data["all_passed"] is True
    assert len(data["modules"]) == 1
    assert data["modules"][0]["module_name"] == "atoms_pbc_f32_mul"


def test_synthetic_ptx_baselines_pass() -> None:
    assert audit_ptx.audit_ptx_text(
        "atoms_pbc_f32_mul", _VALID_SYNTHETIC_PBC_F32, _DEFAULT_OPTS, expected_arch=86
    ).passed
    assert audit_ptx.audit_ptx_text(
        "atoms_neighbor_list_f32", _VALID_SYNTHETIC_NL_F32, _DEFAULT_OPTS, expected_arch=86
    ).passed
    assert audit_ptx.audit_ptx_text(
        "atoms_lj_f32", _VALID_SYNTHETIC_LJ_F32, _DEFAULT_OPTS, expected_arch=86
    ).passed


@pytest.mark.parametrize(
    ("injected_op", "expected_fragment"),
    [
        ("div.approx.f32 %f1, %f2, %f3;", ".approx"),
        ("mul.ftz.f32 %f1, %f2, %f3;", ".ftz"),
        ("div.full.f32 %f1, %f2, %f3;", "div.full"),
        ("rsqrt.approx.f32 %f1, %f2;", "rsqrt"),
        ("rcp.rn.f32 %f1, %f2;", "forbidden rcp"),
    ],
)
def test_synthetic_ptx_rejects_forbidden_instructions(
    injected_op: str,
    expected_fragment: str,
) -> None:
    mutated = _VALID_SYNTHETIC_PBC_F32.replace(
        "    cvt.rzi.f32.f32 %f0, %f1;",
        f"    cvt.rzi.f32.f32 %f0, %f1;\n    {injected_op}",
    )
    res = audit_ptx.audit_ptx_text("atoms_pbc_f32_mul", mutated, _DEFAULT_OPTS, expected_arch=86)
    assert res.passed is False
    assert any(expected_fragment in v for v in res.violations), res.violations


def test_synthetic_ptx_rejects_fast_math_and_missing_ops() -> None:
    bad_opts = audit_ptx.audit_ptx_text(
        "atoms_pbc_f32_mul",
        _VALID_SYNTHETIC_PBC_F32,
        {"fast_math": True, "fuse_fp": True},
        expected_arch=86,
    )
    assert bad_opts.passed is False
    assert any("fast_math=False" in v for v in bad_opts.violations)

    no_div_rn = _VALID_SYNTHETIC_LJ_F32.replace("div.rn.f32", "div.f32", 1)
    res_no_div = audit_ptx.audit_ptx_text(
        "atoms_lj_f32", no_div_rn, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_no_div.passed is False
    assert any("div.rn.f32" in v for v in res_no_div.violations)

    no_sqrt_rn = _VALID_SYNTHETIC_NL_F32.replace("sqrt.rn.f32 %f8, %f7;", "add.f32 %f8, %f7, %f7;")
    res_no_sqrt = audit_ptx.audit_ptx_text(
        "atoms_neighbor_list_f32", no_sqrt_rn, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_no_sqrt.passed is False
    assert any("sqrt.rn.f32" in v for v in res_no_sqrt.violations)

    no_fma_2sr12 = _VALID_SYNTHETIC_LJ_F32.replace(
        "fma.rn.f32 %f13, %f11, %f11, %f12;",
        "mul.f32 %f13, %f12, 0f40000000;",
        1,
    )
    res_no_2sr12 = audit_ptx.audit_ptx_text(
        "atoms_lj_f32", no_fma_2sr12, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_no_2sr12.passed is False
    assert any("fma.rn(sr6, sr6, sr12)" in v for v in res_no_2sr12.violations)

    bad_store_order = _VALID_SYNTHETIC_LJ_F32.replace(
        "    sub.f32 %f22, %f22, %f16;\n"
        "    st.global.f32 [%rd1], %f20;\n"
        "    st.global.f32 [%rd1+4], %f21;\n"
        "    st.global.f32 [%rd1+8], %f22;",
        "    st.global.f32 [%rd1], %f20;\n"
        "    st.global.f32 [%rd1+4], %f21;\n"
        "    st.global.f32 [%rd1+8], %f22;\n"
        "    sub.f32 %f22, %f22, %f16;",
        1,
    )
    res_store_order = audit_ptx.audit_ptx_text(
        "atoms_lj_f32", bad_store_order, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_store_order.passed is False
    assert any("sequential mul+sub force accum" in v for v in res_store_order.violations)

    # Decoy FMA in force accumulation (sub replaced with fma.rn + decoy sub) must fail.
    fma_force_decoy = _VALID_SYNTHETIC_LJ_F32.replace(
        "    mul.f32 %f14, %f1, %f13;\n"
        "    sub.f32 %f20, %f20, %f14;\n"
        "    mul.f32 %f15, %f2, %f13;\n"
        "    sub.f32 %f21, %f21, %f15;\n"
        "    mul.f32 %f16, %f3, %f13;\n"
        "    sub.f32 %f22, %f22, %f16;",
        "    fma.rn.f32 %f20, %f1, %f13, %f20;\n"
        "    fma.rn.f32 %f21, %f2, %f13, %f21;\n"
        "    fma.rn.f32 %f22, %f3, %f13, %f22;\n"
        "    mul.f32 %f17, %f1, %f2;\n"
        "    sub.f32 %f25, %f25, %f17;",
        1,
    )
    res_fma_decoy = audit_ptx.audit_ptx_text(
        "atoms_lj_f32", fma_force_decoy, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_fma_decoy.passed is False
    assert any("sequential mul+sub force accum" in v for v in res_fma_decoy.violations)

    # Non-FMA wp.dot with unrelated decoy fma.rn must fail _has_dot_fma_chain.
    dot_decoy = _VALID_SYNTHETIC_LJ_F32.replace(
        "    mul.f32 %f5, %f1, %f1;\n"
        "    fma.rn.f32 %f6, %f2, %f2, %f5;\n"
        "    fma.rn.f32 %f7, %f3, %f3, %f6;",
        "    mul.f32 %f5, %f1, %f1;\n"
        "    mul.f32 %f6, %f2, %f2;\n"
        "    add.f32 %f6, %f6, %f5;\n"
        "    mul.f32 %f7, %f3, %f3;\n"
        "    add.f32 %f7, %f7, %f6;\n"
        "    fma.rn.f32 %f28, %f27, %f27, %f29;\n"
        "    fma.rn.f32 %f29, %f26, %f26, %f28;",
        1,
    )
    res_dot_decoy = audit_ptx.audit_ptx_text(
        "atoms_lj_f32", dot_decoy, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_dot_decoy.passed is False
    assert any("missing wp.dot mul+fma.rn+fma.rn chain" in v for v in res_dot_decoy.violations)

    # Energy-only autodiff kernel missing div.rn and atom.add must fail.
    bad_energy = _VALID_SYNTHETIC_LJ_F32.replace(
        "    div.rn.f32 %f8, %f9, %f7;\n"
        "    atom.global.add.f32 %f10, [%rd1], %f8;",
        "    mul.f32 %f8, %f9, %f7;",
        1,
    )
    res_bad_energy = audit_ptx.audit_ptx_text(
        "atoms_lj_f32", bad_energy, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_bad_energy.passed is False
    assert any("naive_energy_kernel" in v and "div.rn.f32" in v for v in res_bad_energy.violations)
    assert any("naive_energy_kernel" in v and "atom.add.f32" in v for v in res_bad_energy.violations)

    # max_abs_coord_kernel missing atom.global.cas must fail.
    bad_coord = _VALID_SYNTHETIC_NL_F32.replace(
        "    atom.global.cas.b32 %r1, [%rd1], %r2, %r3;",
        "",
        1,
    )
    res_bad_coord = audit_ptx.audit_ptx_text(
        "atoms_neighbor_list_f32", bad_coord, _DEFAULT_OPTS, expected_arch=86
    )
    assert res_bad_coord.passed is False
    assert any("max_abs_coord_kernel" in v and "atom.global.cas.b32" in v for v in res_bad_coord.violations)
