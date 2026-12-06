"""Fast GPU/OpenMM statistical MD & throughput validation tests (F10a–d, F10f–g)."""

from __future__ import annotations

from benchmarks import bench_openmm_gpu
from benchmarks import bench_validation_md as bench_val


def test_f10a_long_nve_f64_vs_f32() -> None:
    res = bench_val.run_f10a_long_nve(mode="fast", device="cuda:0")
    assert res["passed"] is True
    assert res["f64"]["max_abs_rel_dev"] < 1e-4
    assert res["f32"]["max_abs_rel_dev"] < 2e-3
    assert res["f64"]["max_abs_rel_dev"] < res["f32"]["max_abs_rel_dev"]


def test_f10b_dt2_timestep_convergence() -> None:
    res = bench_val.run_f10b_dt2_convergence(mode="fast", device="cuda:0")
    assert res["passed"] is True
    for key in ("ala2_primary", "argon_secondary"):
        assert 1.85 <= res[key]["log_log_slope"] <= 2.15
        assert res[key]["r2"] >= 0.99


def test_f10c_spce_water_rdf_and_diffusion_vs_openmm() -> None:
    res = bench_val.run_f10c_spce_rdf_diffusion(mode="fast", device="cuda:0")
    assert res["passed"] is True
    assert res["diffs"]["abs_dr1_nm"] <= 0.008
    assert res["diffs"]["abs_dg_r1"] <= 0.25
    assert res["diffs"]["rel_d_diff"] <= 0.45
    assert 1.3e-5 <= res["atoms"]["D_cm2_s"] <= 4.0e-5
    assert 290.0 <= res["atoms"]["temp_nve_mean_k"] <= 310.0


def test_f10d_ala2_ramachandran_vs_openmm() -> None:
    res = bench_val.run_f10d_ala2_ramachandran(mode="fast", device="cuda:0")
    assert res["passed"] is True
    assert res["jsd_nats"] <= 0.05
    assert res["l1_distance"] <= 0.25
    assert res["abs_diff_C7eq_beta"] <= 0.06
    assert res["abs_diff_alpha_R"] <= 0.06


def test_f10f_fp32_vs_fp64_error_distributions() -> None:
    res = bench_val.run_f10f_fp_error_distributions(mode="fast", device="cuda:0")
    assert res["passed"] is True
    assert res["argon_lj"]["lj_fp_bound_f64_pass_rate"] == 1.0
    assert res["argon_lj"]["lj_fp_bound_f32_pass_rate"] == 1.0
    for reg in ("argon_lj", "ala2_amber", "spce_ewald"):
        assert res[reg]["f64_rel_df"]["p99"] < 1e-10
        assert res[reg]["f32_pos32_rel_df"]["p99"] < 1e-5
    assert res["spce_spme"]["f64_rel_df"]["p99"] < 1e-12
    assert res["spce_spme"]["f32_pos32_rel_df"]["p99"] < 1e-5
    assert res["spce_spme"]["openmm_ref_f64_rel_df"]["p99"] < 1e-12
    assert res["spce_spme_fast"]["openmm_ref_f64_rel_df"]["p99"] < 1e-12
    assert res["spce_spme_fast"]["f32_pos32_rel_df"]["p99"] < 2e-5


def test_spme_water_rdf_and_diffusion_vs_openmm() -> None:
    res = bench_val.run_spme_rdf_diffusion(mode="fast", device="cuda:0")
    assert res["passed"] is True
    assert res["atoms"]["oh_overflow"] == 0
    assert res["diffs"]["abs_dr1_nm"] <= 0.008
    assert res["diffs"]["abs_dg_r1"] <= 0.25
    assert 290.0 <= res["atoms"]["temp_nve_mean_k"] <= 310.0


def test_spme_nve_conservation() -> None:
    res = bench_val.run_spme_nve(mode="fast", device="cuda:0")
    assert res["passed"] is True
    assert res["all_finite"] is True
    assert res["oh_overflow"] == 0
    assert res["max_abs_rel_dev"] < 2e-3
    assert 285.0 <= res["temp_avg_k"] <= 315.0
    assert res["rebuild_count"] > 0


def test_f10g_openmm_gpu_probe_and_fast_throughput() -> None:
    probe = bench_openmm_gpu.probe_openmm_platforms(precision="single")
    assert "CUDA" in probe.available_platforms
    assert "OpenCL" in probe.available_platforms
    assert probe.cuda_available is True
    assert probe.lib_openmm_cuda_found is True
    assert probe.gpu_platform == "CUDA"
    assert "RTX 3090" in probe.device_name

    report = bench_openmm_gpu.run_openmm_gpu_suite(mode="fast", device="cuda:0", only="lj")
    assert len(report["rows"]) >= 3
    for row in report["rows"]:
        assert row["all_finite"] is True
        assert row["steps_per_s"] > 0.0
        assert row["ns_per_day"] > 0.0
