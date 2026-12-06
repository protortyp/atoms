"""Automated semantic mutation testing suite for `src/atoms/` (F10e)."""

from __future__ import annotations

import argparse
import ast
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_BENCH_DIR = str(Path(__file__).resolve().parent)
if _BENCH_DIR not in sys.path:
    sys.path.insert(0, _BENCH_DIR)
from _provenance import collect_provenance

SRC_ATOMS_DIR = REPO_ROOT / "src" / "atoms"
ORACLE_BIN_PATH = REPO_ROOT / "lean" / ".lake" / "build" / "bin" / "atoms-oracle"


@dataclass(frozen=True)
class MutantSpec:
    """One unique single-site semantic mutation in `src/atoms/`."""

    mutant_id: str
    module_file: str
    description: str
    target: str
    replacement: str
    kill_tests: tuple[str, ...]


@dataclass(frozen=True)
class MutantResult:
    """Outcome of running mapped differential tests against one mutant."""

    mutant_id: str
    module_file: str
    description: str
    killed: bool
    kill_reason: str
    returncode: int
    timed_out: bool
    elapsed_s: float
    tests_run: tuple[str, ...]


@dataclass(frozen=True)
class MutationSuiteResult:
    """Aggregate summary of the baseline check and all 34 semantic mutants."""

    baseline_passed: bool
    baseline_elapsed_s: float
    total: int
    killed: int
    survived: int
    kill_rate: float
    workers: int
    elapsed_s: float
    results: tuple[MutantResult, ...]


MUTANTS: tuple[MutantSpec, ...] = (
    # --- pbc.py (4) ---
    MutantSpec(
        mutant_id="pbc_wrap_sign",
        module_file="pbc.py",
        description="Flip sign in wrap1d periodic folding (x + L*floor instead of x - L*floor).",
        target="w = x - box_len * wp.floor(x / box_len)",
        replacement="w = x + box_len * wp.floor(x / box_len)",
        kill_tests=("tests/test_lj_warp.py::test_wrap_positions_underflow_and_cell_clamping",),
    ),
    MutantSpec(
        mutant_id="pbc_min_image_f64_sign",
        module_file="pbc.py",
        description="Flip sign in f64 min_image1d correction (d + L*round instead of d - L*round).",
        target="return d - box_len * wp.round(d / box_len)",
        replacement="return d + box_len * wp.round(d / box_len)",
        kill_tests=("tests/test_lj_warp.py::test_half_away_from_zero_sym_round_and_min_image_boundaries",),
    ),
    MutantSpec(
        mutant_id="pbc_min_image_f32_half",
        module_file="pbc.py",
        description="Scale min_image1d_inv periodic shift by 0.5.",
        target="return d - box_len * wp.round(d * inv_box_len)",
        replacement="return d - scalar_t(0.5) * box_len * wp.round(d * inv_box_len)",
        kill_tests=("tests/test_lj_warp.py::test_lj_cell_list_n800_matches_oracle_f64_and_f32",),
    ),
    MutantSpec(
        mutant_id="pbc_sym_round_tie",
        module_file="pbc.py",
        description="Change half-away-from-zero tie breaking (>= 0.5) to strict (> 0.5).",
        target="res = fl + 1.0 if (ax - fl) >= 0.5 else fl",
        replacement="res = fl + 1.0 if (ax - fl) > 0.5 else fl",
        kill_tests=("tests/test_lj_warp.py::test_half_away_from_zero_sym_round_and_min_image_boundaries",),
    ),
    # --- neighbor_list.py (5) ---
    MutantSpec(
        mutant_id="nl_omit_r_skin",
        module_file="neighbor_list.py",
        description="Drop Verlet skin buffer r_skin from candidate search radius (r_list = rc_f).",
        target="r_list = rc_f + r_skin_f",
        replacement="r_list = rc_f",
        kill_tests=("tests/test_verlet_nl_warp.py::test_multistep_md_trajectory_matches_cell_list[True-float64-1e-12-1e-12]",),
    ),
    MutantSpec(
        mutant_id="nl_omit_half_disp_factor",
        module_file="neighbor_list.py",
        description="Omit 0.5 factor in max_disp Verlet reuse threshold.",
        target="half_thresh = 0.5 * (neighbor_list.r_skin - neighbor_list.delta_round)",
        replacement="half_thresh = neighbor_list.r_skin - neighbor_list.delta_round",
        kill_tests=("tests/test_verlet_nl_warp.py::test_cutoff_and_displacement_certificate_boundaries",),
    ),
    MutantSpec(
        mutant_id="nl_omit_delta_round_top2",
        module_file="neighbor_list.py",
        description="Omit delta_round rounding slack from top-2 displacement threshold.",
        target="thresh = neighbor_list.r_skin - neighbor_list.delta_round",
        replacement="thresh = neighbor_list.r_skin",
        kill_tests=("tests/test_verlet_nl_warp.py::test_cutoff_and_displacement_certificate_boundaries",),
    ),
    MutantSpec(
        mutant_id="nl_disable_overflow_rebuild",
        module_file="neighbor_list.py",
        description="Ignore overflow_flag during Verlet neighbor list construction.",
        target="if _read_scalar_int32(buffers.overflow_flag, buffers.overflow_host, dev) == 0:",
        replacement="if True:",
        kill_tests=("tests/test_verlet_nl_warp.py::test_forced_capacity_overflow_resizes_and_certifies_zero_overflow",),
    ),
    MutantSpec(
        mutant_id="nl_disp_drop_min_image",
        module_file="neighbor_list.py",
        description="Drop minimum-image PBC wrapping in displacement monitor kernel.",
        target=(
            "dr = min_image_vec3(\n"
            "            pos[i] - ref_pos[i],\n"
            "            lx,\n"
            "            ly,\n"
            "            lz,\n"
            "            inv_lx,\n"
            "            inv_ly,\n"
            "            inv_lz,\n"
            "        )"
        ),
        replacement="dr = pos[i] - ref_pos[i]",
        kill_tests=("tests/test_verlet_nl_warp.py::test_pbc_wrapping_crossings_cause_zero_false_rebuilds",),
    ),
    # --- lj.py (4) ---
    MutantSpec(
        mutant_id="lj_force_sign_flip",
        module_file="lj.py",
        description="Flip sign of LJ pair force coefficient.",
        target="return (scalar_t(24.0) * eps / r2) * (scalar_t(2.0) * (sr6 * sr6) - sr6)",
        replacement="return (scalar_t(-24.0) * eps / r2) * (scalar_t(2.0) * (sr6 * sr6) - sr6)",
        kill_tests=("tests/test_lj_warp.py::test_lj_naive_matches_oracle",),
    ),
    MutantSpec(
        mutant_id="lj_shifted_offset_zero",
        module_file="lj.py",
        description="Zero out LJ cutoff potential shift offset.",
        target=(
            "sr2 = (sig * sig) / (rc_f * rc_f)\n"
            "    sr6 = sr2 * sr2 * sr2\n"
            "    return 4.0 * eps * (sr6 * sr6 - sr6)"
        ),
        replacement="return 0.0",
        kill_tests=("tests/test_lj_warp.py::test_lj_naive_matches_oracle",),
    ),
    MutantSpec(
        mutant_id="lj_naive_cutoff_strict_lt",
        module_file="lj.py",
        description="Change LJ inclusive cutoff r2 <= rc2 to strict r2 < rc2.",
        target=(
            "if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 <= rc2:\n"
            "                    coeff = lj_pair_force_coeff(eps, sig2, r2)"
        ),
        replacement=(
            "if eps > scalar_t(0.0) and sig2 > scalar_t(0.0) and r2 > scalar_t(0.0) and r2 < rc2:\n"
            "                    coeff = lj_pair_force_coeff(eps, sig2, r2)"
        ),
        kill_tests=("tests/test_lj_warp.py::test_coincident_and_exact_cutoff_boundaries",),
    ),
    MutantSpec(
        mutant_id="lj_verlet_energy_double_count",
        module_file="lj.py",
        description="Omit 0.5 factor in Verlet LJ symmetric pair energy accumulation.",
        target=(
            "forces[i] = fi\n"
            "        if compute_energy != 0 and e_acc != scalar_t(0.0):\n"
            "            wp.atomic_add(energy, 0, scalar_t(0.5) * e_acc)"
        ),
        replacement=(
            "forces[i] = fi\n"
            "        if compute_energy != 0 and e_acc != scalar_t(0.0):\n"
            "            wp.atomic_add(energy, 0, e_acc)"
        ),
        kill_tests=("tests/test_verlet_nl_warp.py::test_verlet_nl_matches_oracle_and_brute_force",),
    ),
    # --- integrator.py (4) ---
    MutantSpec(
        mutant_id="verlet_step1_array_half_omitted",
        module_file="integrator.py",
        description="Omit factor of 2 in step1_array half-step velocity kick.",
        target="vh = vel[i] + (dt / (scalar_t(2.0) * masses[i])) * forces[i]",
        replacement="vh = vel[i] + (dt / masses[i]) * forces[i]",
        kill_tests=("tests/test_verlet_warp.py::test_verlet_single_step_matches_oracle",),
    ),
    MutantSpec(
        mutant_id="verlet_step2_array_half_omitted",
        module_file="integrator.py",
        description="Omit factor of 2 in step2_array half-step velocity kick.",
        target="vel[i] = vel[i] + (dt / (scalar_t(2.0) * masses[i])) * forces[i]",
        replacement="vel[i] = vel[i] + (dt / masses[i]) * forces[i]",
        kill_tests=("tests/test_verlet_warp.py::test_verlet_single_step_matches_oracle",),
    ),
    MutantSpec(
        mutant_id="verlet_step1_scalar_mass_mul",
        module_file="integrator.py",
        description="Multiply by 2*mass instead of dividing in step1_scalar.",
        target="vh = vel[i] + (dt / (scalar_t(2.0) * mass)) * forces[i]",
        replacement="vh = vel[i] + (dt * (scalar_t(2.0) * mass)) * forces[i]",
        kill_tests=("tests/test_verlet_warp.py::test_verlet_single_step_matches_oracle",),
    ),
    MutantSpec(
        mutant_id="verlet_step_skip_step2",
        module_file="integrator.py",
        description="Skip final verlet_step2_wp half-kick in verlet_step_wp.",
        target="verlet_step2_wp(vel_wp, forces_wp, masses, dt, dtype=np_dtype, device=dev)",
        replacement="pass",
        kill_tests=("tests/test_verlet_warp.py::test_verlet_single_step_matches_oracle",),
    ),
    # --- forcefield.py (4) ---
    MutantSpec(
        mutant_id="amber_bond_half_omitted",
        module_file="forcefield.py",
        description="Omit 0.5 harmonic factor in f32 AMBER bond energy.",
        target="dr = r - r0\n                e = scalar_t(0.5) * k * dr * dr",
        replacement="dr = r - r0\n                e = k * dr * dr",
        kill_tests=("tests/test_forcefield_warp.py::test_amber_bonds_match_oracle_and_zero_distance",),
    ),
    MutantSpec(
        mutant_id="amber_angle_force_sign",
        module_file="forcefield.py",
        description="Flip sign on atom-i force in f32 AMBER angle kernel.",
        target=(
            "if s > scalar_t(1.0e-12):\n"
            "                    # Triple cross product avoids O(1) parallel cancellation near theta = 0, pi.\n"
            "                    c_hat = (scalar_t(1.0) / s) * cross_hat\n"
            "                    kd = k_theta * dtheta\n"
            "                    fi = safe_scale_vec(-kd * inv_nu, wp.cross(u_hat, c_hat))"
        ),
        replacement=(
            "if s > scalar_t(1.0e-12):\n"
            "                    # Triple cross product avoids O(1) parallel cancellation near theta = 0, pi.\n"
            "                    c_hat = (scalar_t(1.0) / s) * cross_hat\n"
            "                    kd = k_theta * dtheta\n"
            "                    fi = safe_scale_vec(kd * inv_nu, wp.cross(u_hat, c_hat))"
        ),
        kill_tests=("tests/test_forcefield_warp.py::test_amber_angles_match_oracle_including_collinear_and_zero_arm",),
    ),
    MutantSpec(
        mutant_id="amber_dihedral_phase_sign",
        module_file="forcefield.py",
        description="Flip dihedral phase offset sign (n*phi + phase instead of n*phi - phase).",
        target="phi = wp.atan2(y, x)\n                arg = n_mult * phi - phase",
        replacement="phi = wp.atan2(y, x)\n                arg = n_mult * phi + phase",
        kill_tests=("tests/test_forcefield_warp.py::test_amber_dihedrals_multiterm_and_special_angles_match_oracle",),
    ),
    MutantSpec(
        mutant_id="amber_pair14_coul_unscaled",
        module_file="forcefield.py",
        description="Drop coul14_scale factor in f32 AMBER 1-4 electrostatics kernel.",
        target=(
            "inv_r = scalar_t(1.0) / r\n"
            "                u = inv_r * d\n"
            "                kq = ke * (coul14_scale * (charges[i] * charges[j]))\n"
            "                fij = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))"
        ),
        replacement=(
            "inv_r = scalar_t(1.0) / r\n"
            "                u = inv_r * d\n"
            "                kq = ke * (charges[i] * charges[j])\n"
            "                fij = vec_t(scalar_t(0.0), scalar_t(0.0), scalar_t(0.0))"
        ),
        kill_tests=("tests/test_forcefield_warp.py::test_amber_nonbonded_exclusions_14_eps0_and_empty_edge_cases",),
    ),
    # --- ewald.py (4) ---
    MutantSpec(
        mutant_id="ewald_real_erf_not_erfc",
        module_file="ewald.py",
        description="Use wp.erf instead of wp.erfc in Ewald real-space screening.",
        target=(
            "ar = alpha * r\n"
            "                    erfc_v = wp.erfc(ar)\n"
            "                    kq = ke * (qi * qj)"
        ),
        replacement=(
            "ar = alpha * r\n"
            "                    erfc_v = wp.erf(ar)\n"
            "                    kq = ke * (qi * qj)"
        ),
        kill_tests=("tests/test_ewald_warp.py::test_naive_vs_cell_list_and_auto_resolution[float64]",),
    ),
    MutantSpec(
        mutant_id="ewald_self_sign_flip",
        module_file="ewald.py",
        description="Flip sign on Ewald self-energy term.",
        target=(
            "e_self = (\n"
            "                -resolved_params.coulomb_const\n"
            "                * (resolved_params.alpha * _INV_SQRT_PI)\n"
            "                * sum_sq_q\n"
            "            )"
        ),
        replacement=(
            "e_self = (\n"
            "                resolved_params.coulomb_const\n"
            "                * (resolved_params.alpha * _INV_SQRT_PI)\n"
            "                * sum_sq_q\n"
            "            )"
        ),
        kill_tests=("tests/test_ewald_warp.py::test_ewald_matches_oracle[box-False-True-False-True-float64-cuda:0]",),
    ),
    MutantSpec(
        mutant_id="ewald_recip_half_space_factor",
        module_file="ewald.py",
        description="Drop factor of 2 in half-space reciprocal Ewald force kernel.",
        target=(
            "coeff = (\n"
            "                scalar_t(2.0)\n"
            "                * kweights[kid]\n"
            "                * qi\n"
            "                * (wp.sin(phase) * ck_buf[kid] - wp.cos(phase) * sk_buf[kid])\n"
            "            )"
        ),
        replacement=(
            "coeff = (\n"
            "                scalar_t(1.0)\n"
            "                * kweights[kid]\n"
            "                * qi\n"
            "                * (wp.sin(phase) * ck_buf[kid] - wp.cos(phase) * sk_buf[kid])\n"
            "            )"
        ),
        kill_tests=("tests/test_ewald_warp.py::test_ewald_matches_oracle[box-False-True-False-True-float64-cuda:0]",),
    ),
    MutantSpec(
        mutant_id="ewald_choose_params_safety",
        module_file="ewald.py",
        description="Drop 0.998 binary64 safety margin in choose_ewald_params (use 1.0 * tol_f).",
        target="arg = (2.0 * c_real) / (0.998 * tol_f)",
        replacement="arg = (2.0 * c_real) / (1.0 * tol_f)",
        kill_tests=(
            "tests/test_ewald_cert.py::test_choose_ewald_params_oracle_warp_parity",
            "tests/test_ewald_cert.py::test_choose_ewald_params_strict_outward_rounding_exact_inequalities_and_latency",
        ),
    ),
    # --- Policy-C neighbor_list.py & oracle.py certified upward-rounding mutants (5) ---
    MutantSpec(
        mutant_id="nl_cert_drop_nextafter",
        module_file="neighbor_list.py",
        description="Drop upward math.nextafter(+inf) in certified_delta_round rational rounding.",
        target=(
            "if Fraction(res) < exact_q:\n"
            "        res = math.nextafter(res, math.inf)"
        ),
        replacement="if False:\n        res = math.nextafter(res, math.inf)",
        kill_tests=("tests/test_verlet_nl_warp.py::test_certified_delta_round_fraction_parity_randomized_sweep",),
    ),
    MutantSpec(
        mutant_id="nl_policy_c_skip_reject",
        module_file="neighbor_list.py",
        description="Disable enforce_policy='reject' fail-closed check in _resolve_certified_build_params.",
        target='if enforce_policy == "reject" and delta_f < req_delta:',
        replacement="if False:",
        kill_tests=("tests/test_verlet_nl_warp.py::test_policy_c_auto_expand_reject_and_drift_invalidation",),
    ),
    MutantSpec(
        mutant_id="nl_policy_c_drop_nan_check",
        module_file="neighbor_list.py",
        description="Suppress NaN/Inf detection flag in GPU max_abs_coord_kernel.",
        target=(
            "if (\n"
            "            ax - ax != scalar_t(0.0)\n"
            "            or ay - ay != scalar_t(0.0)\n"
            "            or az - az != scalar_t(0.0)\n"
            "        ):\n"
            "            nonfinite_flag[0] = 1"
        ),
        replacement=(
            "if (\n"
            "            ax - ax != scalar_t(0.0)\n"
            "            or ay - ay != scalar_t(0.0)\n"
            "            or az - az != scalar_t(0.0)\n"
            "        ):\n"
            "            nonfinite_flag[0] = 0"
        ),
        kill_tests=("tests/test_verlet_nl_warp.py::test_compute_max_abs_coord_wp_and_nonfinite_rejection",),
    ),
    MutantSpec(
        mutant_id="nl_policy_c_drop_coord_budget",
        module_file="neighbor_list.py",
        description="Drop bit-2 max_abs_coord_budget invalidation in check_displacement_kernel.",
        target=(
            "cmax = wp.max(wp.max(ax, ay), az)\n"
            "            if cmax > max_abs_coord_budget:\n"
            "                wp.atomic_or(needs_rebuild, 0, 2)"
        ),
        replacement=(
            "cmax = wp.max(wp.max(ax, ay), az)\n"
            "            if cmax < scalar_t(0.0):\n"
            "                wp.atomic_or(needs_rebuild, 0, 2)"
        ),
        kill_tests=("tests/test_verlet_nl_warp.py::test_policy_c_auto_expand_reject_and_drift_invalidation",),
    ),
    MutantSpec(
        mutant_id="oracle_round_down_1ulp",
        module_file="oracle.py",
        description="Shift _round_up_from_rat_str output downward by 1 ULP via math.nextafter(-inf).",
        target=(
            "while Fraction(val_f) < exact_q:\n"
            "        val_f = math.nextafter(val_f, math.inf)\n"
            "        if not math.isfinite(val_f):\n"
            '            raise OracleError(f"{field}: upward rounding overflowed binary64 float")\n'
            "    return val_f"
        ),
        replacement=(
            "while Fraction(val_f) < exact_q:\n"
            "        val_f = math.nextafter(val_f, math.inf)\n"
            "        if not math.isfinite(val_f):\n"
            '            raise OracleError(f"{field}: upward rounding overflowed binary64 float")\n'
            "    return math.nextafter(val_f, -math.inf)"
        ),
        kill_tests=("tests/test_ewald_cert.py::test_choose_ewald_params_strict_outward_rounding_exact_inequalities_and_latency",),
    ),
    # --- spme.py (4) ---
    MutantSpec(
        mutant_id="spme_bspline_deriv_sign",
        module_file="spme.py",
        description="Flip sign of order-5 cardinal B-spline x-derivatives in SPME force gather.",
        target=(
            "        dx0 = mx4_0\n"
            "        dx1 = mx4_1 - mx4_0\n"
            "        dx2 = mx4_2 - mx4_1\n"
            "        dx3 = mx4_3 - mx4_2\n"
            "        dx4 = -mx4_3"
        ),
        replacement=(
            "        dx0 = -mx4_0\n"
            "        dx1 = -(mx4_1 - mx4_0)\n"
            "        dx2 = -(mx4_2 - mx4_1)\n"
            "        dx3 = -(mx4_3 - mx4_2)\n"
            "        dx4 = mx4_3"
        ),
        kill_tests=("tests/test_spme.py::test_spme_f64_parity_openmm_reference_even_and_odd_grids[cuda:0-grid2]",),
    ),
    MutantSpec(
        mutant_id="spme_recip_prefactor_half",
        module_file="spme.py",
        description="Drop 0.5 factor in SPME reciprocal energy reduction.",
        target="e_recip_grid[idx] = scalar_t(0.5) * sym * g * (re * re + im * im)",
        replacement="e_recip_grid[idx] = sym * g * (re * re + im * im)",
        kill_tests=("tests/test_spme.py::test_spme_f64_parity_openmm_reference_even_and_odd_grids[cuda:0-grid2]",),
    ),
    MutantSpec(
        mutant_id="spme_nyquist_zero",
        module_file="spme.py",
        description="Zero out even-K odd-order Nyquist B-spline modulus instead of midpoint interpolation.",
        target=(
            "    if k_dim % 2 == 0 and order % 2 == 1:\n"
            "        half = k_dim // 2\n"
            "        abs2[half] = 0.5 * (abs2[half - 1] + abs2[half + 1])\n"
            "    return 1.0 / abs2"
        ),
        replacement=(
            "    res = np.zeros_like(abs2)\n"
            "    nz = abs2 > 0.0\n"
            "    res[nz] = 1.0 / abs2[nz]\n"
            "    if k_dim % 2 == 0 and order % 2 == 1:\n"
            "        res[k_dim // 2] = 0.0\n"
            "    return res"
        ),
        kill_tests=("tests/test_spme.py::test_spme_f64_parity_openmm_reference_even_and_odd_grids[cuda:0-grid2]",),
    ),
    MutantSpec(
        mutant_id="spme_real_excl_drop",
        module_file="spme.py",
        description="Omit intramolecular exclusion and 1-4 pair subtraction in SPME evaluation.",
        target=(
            "    # 3. Exclusions & 1-4 pairs\n"
            "    if buffers.n_exceptions > 0:"
        ),
        replacement=(
            "    # 3. Exclusions & 1-4 pairs\n"
            "    if False:"
        ),
        kill_tests=("tests/test_spme.py::test_spme_f64_parity_openmm_non_neutral_exclusions_and_14",),
    ),
)


def validate_mutant_specs(src_dir: Path = SRC_ATOMS_DIR) -> None:
    """Verify every mutant has a unique target in `src/atoms/` and produces valid Python AST."""
    seen_ids: set[str] = set()
    for spec in MUTANTS:
        if spec.mutant_id in seen_ids:
            raise ValueError(f"Duplicate mutant_id: {spec.mutant_id}")
        seen_ids.add(spec.mutant_id)
        mod_path = src_dir / spec.module_file
        text = mod_path.read_text(encoding="utf-8")
        count = text.count(spec.target)
        if count != 1:
            raise ValueError(
                f"Mutant {spec.mutant_id} ({spec.module_file}): expected target count == 1, got {count}"
            )
        mutated = text.replace(spec.target, spec.replacement, 1)
        ast.parse(mutated, filename=str(mod_path))


def _run_pytest_subprocess(
    tests: tuple[str, ...],
    *,
    pythonpath_dir: Path,
    warp_cache_dir: Path,
    timeout_s: float,
) -> tuple[int, bool, float, str]:
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{pythonpath_dir}{os.pathsep}{existing_pp}" if existing_pp else str(pythonpath_dir)
    env["WARP_CACHE_PATH"] = str(warp_cache_dir)
    env["ATOMS_ORACLE_BIN"] = str(ORACLE_BIN_PATH)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "--tb=short", *tests]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        return proc.returncode, False, elapsed, combined
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return -1, True, elapsed, "timeout"


def _evaluate_one_mutant(
    spec: MutantSpec,
    tmp_root: Path,
    timeout_s: float,
) -> MutantResult:
    work_dir = tmp_root / spec.mutant_id
    src_pkg_parent = work_dir / "src"
    atoms_copy = src_pkg_parent / "atoms"
    warp_cache = work_dir / "warp_cache"
    warp_cache.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        SRC_ATOMS_DIR,
        atoms_copy,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    mod_path = atoms_copy / spec.module_file
    text = mod_path.read_text(encoding="utf-8")
    if text.count(spec.target) != 1:
        raise RuntimeError(f"Mutant {spec.mutant_id}: target uniqueness check failed in copy")
    mutated = text.replace(spec.target, spec.replacement, 1)
    ast.parse(mutated, filename=str(mod_path))
    mod_path.write_text(mutated, encoding="utf-8")

    rc, timed_out, elapsed, output = _run_pytest_subprocess(
        spec.kill_tests,
        pythonpath_dir=src_pkg_parent,
        warp_cache_dir=warp_cache,
        timeout_s=timeout_s,
    )

    # Require an actual pytest assertion/test failure (rc == 1), never syntax/collection errors or timeouts.
    has_syntax_err = ("SyntaxError" in output) or ("IndentationError" in output)
    killed = (rc == 1) and (not timed_out) and (not has_syntax_err)
    if killed:
        reason = "test_assertion_failure"
    elif timed_out:
        reason = "timeout_not_counted"
    elif has_syntax_err:
        reason = "syntax_error_not_counted"
    elif rc == 0:
        reason = "survived_all_passed"
    else:
        reason = f"non_test_exit_rc_{rc}"

    return MutantResult(
        mutant_id=spec.mutant_id,
        module_file=spec.module_file,
        description=spec.description,
        killed=killed,
        kill_reason=reason,
        returncode=rc,
        timed_out=timed_out,
        elapsed_s=elapsed,
        tests_run=spec.kill_tests,
    )


def run_mutation_suite(
    *,
    workers: int = 4,
    timeout_s: float = 120.0,
    mutant_filter: set[str] | None = None,
) -> MutationSuiteResult:
    """Run baseline check and isolated semantic mutation suite over `src/atoms/`."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    validate_mutant_specs(SRC_ATOMS_DIR)
    selected = tuple(
        m for m in MUTANTS if mutant_filter is None or m.mutant_id in mutant_filter
    )
    if not selected:
        raise ValueError("No mutants matched the provided filter.")

    t_suite0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="atoms_mutation_") as tmp_str:
        tmp_root = Path(tmp_str)

        # 1. Baseline unmutated check over unique mapped tests in an isolated copy.
        base_src = tmp_root / "_baseline" / "src"
        base_atoms = base_src / "atoms"
        base_wcache = tmp_root / "_baseline" / "warp_cache"
        base_wcache.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            SRC_ATOMS_DIR,
            base_atoms,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        unique_tests = tuple(dict.fromkeys(t for m in selected for t in m.kill_tests))
        base_rc, base_to, base_elapsed, base_out = _run_pytest_subprocess(
            unique_tests,
            pythonpath_dir=base_src,
            warp_cache_dir=base_wcache,
            timeout_s=max(timeout_s, 180.0),
        )
        baseline_passed = (base_rc == 0) and (not base_to)
        if not baseline_passed:
            raise RuntimeError(
                f"Baseline unmutated test run failed (rc={base_rc}, timeout={base_to}):\n{base_out}"
            )

        # 2. Evaluate mutants concurrently with per-mutant PYTHONPATH + WARP_CACHE_PATH.
        results_by_id: dict[str, MutantResult] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(_evaluate_one_mutant, spec, tmp_root, timeout_s): spec.mutant_id
                for spec in selected
            }
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                results_by_id[res.mutant_id] = res

    ordered = tuple(results_by_id[m.mutant_id] for m in selected)
    killed_cnt = sum(1 for r in ordered if r.killed)
    total_cnt = len(ordered)
    return MutationSuiteResult(
        baseline_passed=baseline_passed,
        baseline_elapsed_s=base_elapsed,
        total=total_cnt,
        killed=killed_cnt,
        survived=total_cnt - killed_cnt,
        kill_rate=killed_cnt / total_cnt if total_cnt else 0.0,
        workers=workers,
        elapsed_s=time.perf_counter() - t_suite0,
        results=ordered,
    )


def _format_human(summary: MutationSuiteResult) -> str:
    lines = [
        (
            f"Mutation Suite: baseline_passed={summary.baseline_passed} ({summary.baseline_elapsed_s:.2f}s) | "
            f"killed={summary.killed}/{summary.total} ({100.0 * summary.kill_rate:.1f}%) | "
            f"workers={summary.workers} | total={summary.elapsed_s:.2f}s"
        ),
        "",
        "| # | Mutant ID | Module | Killed | Reason | Time (s) |",
        "|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(summary.results, start=1):
        lines.append(
            f"| {idx} | `{r.mutant_id}` | `{r.module_file}` | {r.killed} | {r.kill_reason} | {r.elapsed_s:.2f} |"
        )
    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run isolated semantic mutation testing against `src/atoms/`."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Parallel pytest subprocess workers (default: 4).",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="Per-mutant subprocess timeout in seconds (default: 120.0).",
    )
    parser.add_argument(
        "--mutants",
        nargs="+",
        default=None,
        help="Optional subset of mutant_id values to run.",
    )
    parser.add_argument(
        "--json",
        nargs="?",
        const="-",
        default=None,
        help="Emit JSON (stdout if no path given, else write to path).",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    flt = set(args.mutants) if args.mutants else None
    summary = run_mutation_suite(
        workers=args.workers,
        timeout_s=args.timeout,
        mutant_filter=flt,
    )
    payload = asdict(summary)
    payload["provenance"] = collect_provenance("cuda:0")
    if args.json == "-":
        print(json.dumps(payload, indent=2))
    else:
        if args.json is not None:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(_format_human(summary))
    if summary.killed != summary.total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
