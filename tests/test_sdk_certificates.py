"""Unit tests for the `atoms.sdk.certificates` verification inspection layer."""

from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

import numpy as np
import pytest

from atoms.oracle import DEFAULT_ORACLE_BIN
from atoms.sdk.certificates import (
    DEFAULT_TCB_BOUNDARY,
    EWALD_THEOREM,
    LJ_FORCE_THEOREM,
    NEIGHBOR_LIST_THEOREM_F32,
    NEIGHBOR_LIST_THEOREM_F64,
    SPME_THEOREM,
    CertificateReport,
    EwaldCertificate,
    LJForceErrorCertificate,
    NeighborListCertificate,
    certify_ewald,
    certify_lj_force,
    certify_neighbor_list,
)


def _available_oracle_bin() -> Path | None:
    env_bin = os.environ.get("ATOMS_ORACLE_BIN")
    if env_bin:
        p = Path(env_bin)
        if p.exists():
            return p
    if DEFAULT_ORACLE_BIN.exists():
        return DEFAULT_ORACLE_BIN
    return None


class TestNeighborListCertificate:
    def test_valid_f32_and_f64(self) -> None:
        cert32 = certify_neighbor_list((10.0, 10.0, 10.0), rc=2.5, r_skin=0.3, dtype=np.float32)
        cert64 = certify_neighbor_list((10.0, 10.0, 10.0), rc=2.5, r_skin=0.3, dtype=np.float64)

        assert isinstance(cert32, NeighborListCertificate)
        assert cert32.dtype == "float32"
        assert cert32.box == (10.0, 10.0, 10.0)
        assert cert32.max_abs_coord == 10.0
        assert cert32.valid is True
        assert cert32.delta_round > 0.0
        assert cert32.delta_round <= cert32.r_skin
        assert cert32.margin_remaining == pytest.approx(cert32.r_skin - cert32.delta_round)
        assert cert32.lean_theorem == NEIGHBOR_LIST_THEOREM_F32
        assert len(cert32.caveats) >= 2

        assert cert64.dtype == "float64"
        assert cert64.valid is True
        assert cert64.delta_round > 0.0
        assert cert64.delta_round < cert32.delta_round
        assert cert64.lean_theorem == NEIGHBOR_LIST_THEOREM_F64

        summary32 = cert32.summary()
        assert "NeighborListCertificate [VALID]" in summary32
        assert NEIGHBOR_LIST_THEOREM_F32 in summary32
        assert "float32" in summary32

        d32 = cert32.to_dict()
        assert d32["dtype"] == "float32"
        assert d32["box"] == (10.0, 10.0, 10.0)
        assert d32["valid"] is True
        assert d32["lean_theorem"] == NEIGHBOR_LIST_THEOREM_F32
        json.dumps(d32)

    def test_fail_closed_invalid_when_delta_exceeds_skin(self) -> None:
        cert = certify_neighbor_list(
            10.0,
            rc=2.5,
            r_skin=1e-4,
            max_abs_coord=1e5,
            dtype="f32",
        )
        assert cert.valid is False
        assert cert.delta_round > cert.r_skin
        assert cert.margin_remaining < 0.0
        assert cert.max_abs_coord == 1e5
        assert "NeighborListCertificate [INVALID]" in cert.summary()
        assert any("Fail-closed invalid" in c for c in cert.caveats)

    def test_frozen_and_scalar_box(self) -> None:
        cert = certify_neighbor_list(12.0, rc=2.0, r_skin=0.5, dtype="binary64")
        assert cert.box == (12.0, 12.0, 12.0)
        assert cert.dtype == "float64"
        assert cert.overflow_count == 0
        assert cert.oh_overflow is None
        assert "oh_overflow" not in cert.summary()
        with pytest.raises(dataclasses.FrozenInstanceError):
            cert.valid = False  # type: ignore[misc]

    def test_fail_closed_invalid_on_runtime_overflows_and_zero_margin(self) -> None:
        cert_ov = certify_neighbor_list(
            (10.0, 10.0, 10.0), rc=2.5, r_skin=0.3, dtype=np.float32, overflow_count=1
        )
        assert cert_ov.valid is False
        assert cert_ov.overflow_count == 1
        assert cert_ov.oh_overflow is None
        assert "oh_overflow" not in cert_ov.summary()
        assert "NeighborListCertificate [INVALID]" in cert_ov.summary()
        assert any("overflow_count" in c for c in cert_ov.caveats)
        d_ov = cert_ov.to_dict()
        assert d_ov["overflow_count"] == 1
        assert d_ov["valid"] is False
        json.dumps(d_ov)

        cert_oh = certify_neighbor_list(
            (3.0, 3.0, 3.0), rc=1.14, r_skin=0.135, dtype=np.float32, oh_overflow=1
        )
        assert cert_oh.valid is False
        assert cert_oh.oh_overflow == 1
        assert "oh_overflow=1" in cert_oh.summary()
        assert any("oh_overflow" in c for c in cert_oh.caveats)

        # Direct construction with stale valid=True is still forced fail-closed.
        direct_bad = NeighborListCertificate(
            dtype="float32",
            box=(3.0, 3.0, 3.0),
            rc=1.0,
            r_skin=0.1,
            max_abs_coord=3.0,
            delta_round=0.1,
            margin_remaining=0.0,
            valid=True,
            lean_theorem=NEIGHBOR_LIST_THEOREM_F32,
            caveats=(),
            overflow_count=0,
            oh_overflow=0,
        )
        assert direct_bad.valid is False

        direct_oh = NeighborListCertificate(
            dtype="float32",
            box=(3.0, 3.0, 3.0),
            rc=1.0,
            r_skin=0.1,
            max_abs_coord=3.0,
            delta_round=1e-5,
            margin_remaining=0.1 - 1e-5,
            valid=True,
            lean_theorem=NEIGHBOR_LIST_THEOREM_F32,
            caveats=(),
            oh_overflow=1,
        )
        assert direct_oh.valid is False

    def test_input_validation_mic_and_cell_grid_hypothesis(self) -> None:
        # Unphysical rc > min(box) / 2 violates minimum-image convention.
        with pytest.raises(ValueError, match="min\\(box\\) / 2"):
            certify_neighbor_list(box=1.0, rc=10.0, r_skin=1.0)

        for bad_val in (float("nan"), float("inf"), -1.0, 0.0):
            with pytest.raises(ValueError):
                certify_neighbor_list(box=10.0, rc=bad_val, r_skin=0.2)
        for bad_val in (float("nan"), float("inf"), -0.1):
            with pytest.raises(ValueError):
                certify_neighbor_list(box=10.0, rc=2.0, r_skin=bad_val)
            with pytest.raises(ValueError):
                certify_neighbor_list(box=10.0, rc=2.0, r_skin=0.2, max_abs_coord=bad_val)

        # Box too small for 3x3x3 cell grid fails closed when uses_cell_grid=True.
        cert_grid_fail = certify_neighbor_list(
            (2.48, 2.48, 2.48), rc=1.14, r_skin=0.135, uses_cell_grid=True
        )
        assert cert_grid_fail.valid is False
        assert cert_grid_fail.uses_cell_grid is True
        assert any("min(box) >= 3" in c for c in cert_grid_fail.caveats)

        # Direct/tiled screening mode succeeds with explicit direct-screening caveat.
        cert_direct = certify_neighbor_list(
            (2.48, 2.48, 2.48), rc=1.14, r_skin=0.135, uses_cell_grid=False
        )
        assert cert_direct.valid is True
        assert cert_direct.uses_cell_grid is False
        assert any("direct/tiled" in c for c in cert_direct.caveats)
        assert "direct/tiled screening" in cert_direct.summary()
        json.dumps(cert_direct.to_dict(), allow_nan=False)

        with pytest.raises(ValueError, match="cell_counts"):
            certify_neighbor_list(
                (10.0, 10.0, 10.0),
                rc=2.5,
                r_skin=0.3,
                cell_counts=(3, 3, 3),
                uses_cell_grid=False,
            )


class TestEwaldCertificate:
    def test_decimal_warp_default(self) -> None:
        charges = np.array([1.0, -1.0, 0.5, -0.5], dtype=np.float64)
        cert = certify_ewald((3.0, 3.0, 3.0), rc=1.0, tol=5e-4, charges=charges)

        assert isinstance(cert, EwaldCertificate)
        assert cert.box == (3.0, 3.0, 3.0)
        assert cert.rc == 1.0
        assert cert.tol == 5e-4
        assert cert.alpha > 0.0
        assert len(cert.kmax) == 3
        assert all(isinstance(k, int) and k >= 0 for k in cert.kmax)
        assert cert.real_bound >= 0.0
        assert cert.recip_bound >= 0.0
        assert cert.total_bound <= cert.tol
        assert cert.real_bound + cert.recip_bound <= cert.total_bound * (1.0 + 1e-15)
        assert cert.valid is True
        assert cert.source == "decimal_warp"
        assert cert.lean_theorem == EWALD_THEOREM
        assert any(
            "use_oracle=True to certify_ewald()" in c and "use_oracle_ewald=True to sim.certify()" in c
            for c in cert.caveats
        )

        text = cert.summary()
        assert "EwaldCertificate [VALID]" in text
        assert "decimal_warp" in text
        assert EWALD_THEOREM in text

        d = cert.to_dict()
        assert d["source"] == "decimal_warp"
        assert d["total_bound"] <= d["tol"]
        assert d["valid"] is True
        json.dumps(d)

    def test_q_norms_and_default_charge_caveat(self) -> None:
        cert_default = certify_ewald((4.0, 4.0, 4.0), rc=1.2, tol=1e-4)
        assert cert_default.valid is True
        assert cert_default.total_bound <= 1e-4
        assert any("q_abs_sum=1.0" in c for c in cert_default.caveats)

        cert_norms = certify_ewald(
            (4.0, 4.0, 4.0), rc=1.2, tol=1e-4, q_abs_sum=4.0, q_sq_sum=2.0
        )
        assert cert_norms.valid is True
        assert cert_norms.total_bound <= 1e-4
        assert not any("q_abs_sum=1.0" in c for c in cert_norms.caveats)

    def test_oracle_mode_when_available(self) -> None:
        oracle_bin = _available_oracle_bin()
        if oracle_bin is None:
            pytest.skip("atoms-oracle binary not built; set ATOMS_ORACLE_BIN to run")

        charges = [1.0, -1.0]
        cert_oracle = certify_ewald(
            (3.0, 3.0, 3.0),
            rc=1.0,
            tol=5e-4,
            charges=charges,
            use_oracle=True,
            oracle_bin=oracle_bin,
        )
        cert_warp = certify_ewald((3.0, 3.0, 3.0), rc=1.0, tol=5e-4, charges=charges)

        assert cert_oracle.source == "lean_oracle"
        assert cert_oracle.valid is True
        assert cert_oracle.total_bound <= cert_oracle.tol
        assert cert_oracle.kmax == cert_warp.kmax
        assert cert_oracle.alpha == pytest.approx(cert_warp.alpha, rel=1e-12)

    def test_oracle_mode_missing_binary_raises_helpful_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nonexistent-atoms-oracle"
        monkeypatch.setenv("ATOMS_ORACLE_BIN", str(missing))
        with pytest.raises(RuntimeError, match="cd lean && lake build"):
            certify_ewald((3.0, 3.0, 3.0), rc=1.0, tol=5e-4, use_oracle=True)

    def test_fail_closed_post_init_and_input_validation(self) -> None:
        for bad_kwargs in (
            {"total_bound": float("nan")},
            {"real_bound": float("inf")},
            {"alpha": float("nan")},
            {"tol": 0.0},
            {"total_bound": 1e-3, "tol": 5e-4},
        ):
            base: dict[str, object] = {
                "box": (3.0, 3.0, 3.0),
                "rc": 1.0,
                "tol": 5e-4,
                "alpha": 3.0,
                "kmax": (6, 6, 6),
                "real_bound": 1e-4,
                "recip_bound": 1e-4,
                "total_bound": 2e-4,
                "valid": True,
                "source": "decimal_warp",
                "lean_theorem": EWALD_THEOREM,
                "caveats": (),
            }
            base.update(bad_kwargs)
            cert = EwaldCertificate(**base)  # type: ignore[arg-type]
            assert cert.valid is False

        with pytest.raises(ValueError):
            certify_ewald((3.0, 3.0, 3.0), rc=float("nan"), tol=5e-4)
        with pytest.raises(ValueError):
            certify_ewald((3.0, 3.0, 3.0), rc=1.0, tol=float("inf"))
        with pytest.raises(ValueError):
            certify_ewald((3.0, 3.0, 3.0), rc=1.0, tol=5e-4, charges=[1.0, float("nan")])


class TestLJForceErrorCertificate:
    def test_input_validation_runs_before_oracle_and_post_init_fails_closed(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        # Even with a missing oracle binary, invalid numeric inputs must raise ValueError upfront.
        monkeypatch.setenv("ATOMS_ORACLE_BIN", str(tmp_path / "nonexistent-atoms-oracle"))
        for bad in (
            {"r_min": float("nan")},
            {"r_max": float("inf")},
            {"r_min": 0.0},
            {"r_min": 3.0, "r_max": 2.0},
            {"sigma": 0.0},
            {"epsilon": -1.0},
            {"n_neighbors": 0},
        ):
            kwargs: dict[str, object] = {
                "r_min": 0.85,
                "r_max": 2.5,
                "sigma": 1.0,
                "epsilon": 1.0,
                "n_neighbors": 12,
            }
            kwargs.update(bad)
            with pytest.raises(ValueError):
                certify_lj_force(**kwargs)  # type: ignore[arg-type]

        for bad_cert_kwargs in (
            {"pair_bound": float("nan")},
            {"multi_bound": float("inf")},
            {"r_min": 0.0},
            {"r_min": 3.0, "r_max": 2.0},
            {"n_neighbors": 0},
        ):
            c_base: dict[str, object] = {
                "fmt": "binary32",
                "r_min": 0.85,
                "r_max": 2.5,
                "sigma": 1.0,
                "epsilon": 1.0,
                "n_neighbors": 4,
                "pair_bound": 1e-4,
                "multi_bound": 4e-4,
                "f_max": 100.0,
                "include_diff_d": True,
                "certified": True,
                "lean_theorem": LJ_FORCE_THEOREM,
                "caveats": (),
            }
            c_base.update(bad_cert_kwargs)
            cert = LJForceErrorCertificate(**c_base)  # type: ignore[arg-type]
            assert cert.certified is False

    def test_missing_oracle_binary_raises_helpful_error(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        missing = tmp_path / "nonexistent-atoms-oracle"
        monkeypatch.setenv("ATOMS_ORACLE_BIN", str(missing))
        with pytest.raises(RuntimeError, match="cd lean && lake build"):
            certify_lj_force(
                r_min=0.85,
                r_max=2.5,
                sigma=1.0,
                epsilon=1.0,
                dtype=np.float32,
                n_neighbors=12,
            )

    def test_oracle_certified_f32_and_f64(self) -> None:
        oracle_bin = _available_oracle_bin()
        if oracle_bin is None:
            pytest.skip("atoms-oracle binary not built; set ATOMS_ORACLE_BIN to run")

        cert32 = certify_lj_force(
            r_min=0.85,
            r_max=2.5,
            sigma=1.0,
            epsilon=1.0,
            dtype=np.float32,
            n_neighbors=12,
            include_diff_d=False,
            oracle_bin=oracle_bin,
        )
        cert64 = certify_lj_force(
            r_min=0.85,
            r_max=2.5,
            sigma=1.0,
            epsilon=1.0,
            dtype=np.float64,
            n_neighbors=12,
            include_diff_d=True,
            oracle_bin=oracle_bin,
        )

        assert isinstance(cert32, LJForceErrorCertificate)
        assert cert32.fmt == "binary32"
        assert cert32.n_neighbors == 12
        assert cert32.include_diff_d is False
        assert cert32.pair_bound > 0.0
        assert cert32.multi_bound >= cert32.pair_bound
        assert cert32.f_max > 0.0
        assert cert32.certified is True
        assert cert32.lean_theorem == LJ_FORCE_THEOREM

        assert cert64.fmt == "binary64"
        assert cert64.include_diff_d is True
        assert cert64.certified is True
        assert cert64.multi_bound < cert32.multi_bound

        text = cert32.summary()
        assert "LJForceErrorCertificate [CERTIFIED]" in text
        assert LJ_FORCE_THEOREM in text
        assert "binary32" in text
        assert any("a_d = 0" in c and "O(u * L)" in c for c in cert32.caveats)

        d = cert32.to_dict()
        assert d["fmt"] == "binary32"
        assert d["certified"] is True
        assert d["lean_theorem"] == LJ_FORCE_THEOREM
        json.dumps(d, allow_nan=False)


class TestCertificateReport:
    def test_aggregation_all_valid_and_invalid(self) -> None:
        nl_valid = certify_neighbor_list((10.0, 10.0, 10.0), rc=2.5, r_skin=0.3, dtype=np.float32)
        nl_invalid = certify_neighbor_list(
            (10.0, 10.0, 10.0), rc=2.5, r_skin=1e-4, max_abs_coord=1e5, dtype=np.float32
        )
        ew_valid = certify_ewald((3.0, 3.0, 3.0), rc=1.0, tol=5e-4, charges=[1.0, -1.0])
        lj_uncertified = LJForceErrorCertificate(
            fmt="binary32",
            r_min=0.85,
            r_max=2.5,
            sigma=1.0,
            epsilon=1.0,
            n_neighbors=1,
            pair_bound=1e-3,
            multi_bound=1e-3,
            f_max=100.0,
            include_diff_d=False,
            certified=False,
            lean_theorem=LJ_FORCE_THEOREM,
            caveats=("synthetic uncertified test instance",),
        )

        report_ok = CertificateReport(neighbor_list=nl_valid, ewald=ew_valid)
        assert report_ok.has_certificates is True
        assert report_ok.all_valid is True
        assert "CertificateReport [ALL VALID]" in report_ok.summary()

        report_bad_nl = CertificateReport(neighbor_list=nl_invalid, ewald=ew_valid)
        assert report_bad_nl.has_certificates is True
        assert report_bad_nl.all_valid is False
        assert "CertificateReport [INVALID]" in report_bad_nl.summary()

        report_bad_lj = CertificateReport(
            neighbor_list=nl_valid, ewald=ew_valid, lj_force=lj_uncertified
        )
        assert report_bad_lj.has_certificates is True
        assert report_bad_lj.all_valid is False

        report_empty = CertificateReport()
        assert report_empty.has_certificates is False
        assert report_empty.all_valid is False
        assert "CertificateReport [NO CERTIFICATES]" in report_empty.summary()
        assert "No certificates attached." in report_empty.summary()

        d = report_ok.to_dict()
        assert d["has_certificates"] is True
        assert d["all_valid"] is True
        assert d["neighbor_list"]["valid"] is True
        assert d["ewald"]["valid"] is True
        assert d["lj_force"] is None
        assert d["tcb_boundary"] == DEFAULT_TCB_BOUNDARY
        json.dumps(d)

    def test_tcb_boundary_honesty(self) -> None:
        report = CertificateReport(
            neighbor_list=certify_neighbor_list((10.0, 10.0, 10.0), rc=2.5, r_skin=0.3)
        )
        summary = report.summary()
        tcb = report.tcb_boundary

        for unverified in (
            "Warp AST lowering",
            "cuFFT",
            "CUB",
            "NVRTC",
            "ptxas",
            "CUDA drivers",
            "GPU hardware",
            "long-term chaotic",
        ):
            assert unverified in tcb
            assert unverified in summary

        assert "Unverified execution TCB" in tcb
        assert "===" not in summary
        assert "---" not in summary

    def test_spme_info_reporting_and_serialization(self) -> None:
        nl = certify_neighbor_list(
            (2.48, 2.48, 2.48), rc=1.14, r_skin=0.135, uses_cell_grid=False
        )
        spme_info = {
            "alpha": 2.9203,
            "grid": (24, 24, 24),
            "order": 5,
            "rc": 0.9,
            "tol": 5e-4,
            "lean_theorem": SPME_THEOREM,
            "caveats": ("Mesh discretization validated empirically.",),
        }
        report = CertificateReport(neighbor_list=nl, ewald=None, spme_info=spme_info)
        assert report.has_certificates is True
        assert report.all_valid is True
        assert report.ewald is None
        summary = report.summary()
        assert "SPMEInfo" in summary
        assert "2.9203" in summary
        assert "(24, 24, 24)" in summary
        assert SPME_THEOREM in summary
        assert "===" not in summary
        assert "---" not in summary

        d = report.to_dict()
        assert d["has_certificates"] is True
        assert d["ewald"] is None
        assert d["spme_info"]["alpha"] == pytest.approx(2.9203)
        assert d["spme_info"]["grid"] == (24, 24, 24)
        assert d["spme_info"]["lean_theorem"] == SPME_THEOREM
        json.dumps(d, allow_nan=False)

        # SPME info without any formal certificate is not vacuously valid.
        spme_only = CertificateReport(spme_info=spme_info)
        assert spme_only.has_certificates is False
        assert spme_only.all_valid is False
        assert "NO FORMAL CERTIFICATES" in spme_only.summary()
        assert spme_only.to_dict()["has_certificates"] is False
        assert spme_only.to_dict()["all_valid"] is False

    def test_ewald_info_custom_forces_and_provenance(self) -> None:
        nl = certify_neighbor_list((10.0, 10.0, 10.0), rc=2.5, r_skin=0.3, dtype=np.float32)
        ewald_info = {
            "alpha": np.float64(2.8),
            "kmax": (np.int64(5), np.int64(5), np.int64(5)),
            "rc": 0.9,
            "tol": 5e-4,
            "certified": False,
            "note": "Heuristic Kolafa-Perram Ewald tuning; set certified_ewald=True.",
        }
        provenance = {
            "atoms_version": "0.1.0",
            "system_kind": "lj",
            "execution_method": "verlet",
            "step_count": np.int64(10),
        }
        report_cf = CertificateReport(
            neighbor_list=nl,
            custom_forces_count=2,
            provenance=provenance,
        )
        assert report_cf.all_valid is True
        summary_cf = report_cf.summary()
        assert "ALL VALID — 2 UNVERIFIED CUSTOM FORCE(S)" in summary_cf
        assert "outside Lean's verified boundary" in summary_cf
        assert "Provenance:" in summary_cf
        d_cf = report_cf.to_dict()
        assert d_cf["custom_forces_count"] == 2
        assert type(d_cf["provenance"]["step_count"]) is int
        json.dumps(d_cf, allow_nan=False)

        report_ew = CertificateReport(ewald_info=ewald_info, provenance=provenance)
        assert report_ew.has_certificates is False
        assert report_ew.all_valid is False
        assert "HEURISTIC EWALD ONLY" in report_ew.summary()
        d_ew = report_ew.to_dict()
        assert d_ew["ewald_info"]["certified"] is False
        assert type(d_ew["ewald_info"]["alpha"]) is float
        assert all(type(k) is int for k in d_ew["ewald_info"]["kmax"])
        json.dumps(d_ew, allow_nan=False)

    def test_str_repr_and_concise_vs_verbose_summary(self) -> None:
        nl = certify_neighbor_list(
            (3.4319999999999995, 3.4319999999999995, 3.4319999999999995),
            rc=0.85,
            r_skin=0.119175,
            dtype=np.float32,
        )
        ew = certify_ewald((3.0, 3.0, 3.0), rc=1.0, tol=5e-4, charges=[1.0, -1.0])
        lj = LJForceErrorCertificate(
            fmt="binary32",
            r_min=0.3,
            r_max=0.85,
            sigma=0.3405,
            epsilon=0.996,
            n_neighbors=12,
            pair_bound=1e-5,
            multi_bound=1.23e-4,
            f_max=50.0,
            include_diff_d=True,
            certified=True,
            lean_theorem=LJ_FORCE_THEOREM,
            caveats=("caveat A", "caveat B"),
        )
        prov = {
            "atoms_version": "1.0.1",
            "system_kind": "lj",
            "execution_method": "verlet",
            "precision": "float32",
            "device": "cuda:0",
            "step_count": 2000,
        }
        report = CertificateReport(neighbor_list=nl, ewald=ew, lj_force=lj, provenance=prov)

        # __str__ delegates to default summary() and repr() is compact single-line (< 200 chars).
        for obj in (nl, ew, lj, report):
            assert str(obj) == obj.summary()
            r = repr(obj)
            assert "\n" not in r
            assert len(r) < 200

        assert "step=2000" in repr(report)
        assert "step=" not in repr(CertificateReport(neighbor_list=nl))

        # Box formatting eliminates IEEE float noise.
        assert "(3.432, 3.432, 3.432) nm" in nl.summary()
        assert "3.4319999999999995" not in nl.summary()
        assert "(3.432, 3.432, 3.432) nm" in report.summary()
        assert "3.4319999999999995" not in report.summary()

        # Default report summary is concise (<= 10 lines); verbose=True includes full TCB & caveats.
        brief = report.summary()
        verbose = report.summary(verbose=True)
        assert len(brief.splitlines()) <= 10
        assert ".summary(verbose=True)" in brief
        assert DEFAULT_TCB_BOUNDARY in verbose
        assert NEIGHBOR_LIST_THEOREM_F32 in verbose
        assert EWALD_THEOREM in verbose
        assert LJ_FORCE_THEOREM in verbose
        assert "caveats:" in verbose
        assert report.summary(True) == verbose

        # Invalid certificate surfaces its failure reason directly in the default summary.
        nl_bad = certify_neighbor_list(
            (10.0, 10.0, 10.0), rc=2.5, r_skin=1e-4, max_abs_coord=1e5, dtype=np.float32
        )
        bad_report = CertificateReport(neighbor_list=nl_bad)
        assert "Fail-closed invalid" in bad_report.summary()
        assert "Fail-closed invalid" in nl_bad.summary()
