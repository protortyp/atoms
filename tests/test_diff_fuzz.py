"""Differential fuzzing & counterexample minimization suite (Milestone M4 / F9)."""

from __future__ import annotations

import math
import os
from unittest.mock import patch

import numpy as np
import pytest

from atoms.forcefield import AmberSystem, amber_energy_forces
from atoms.oracle import amber_eval
from tests.fuzz.generators import FAMILIES, generate_case
from tests.fuzz.harnesses import (
    _triage_discrepancy,
    eval_warp,
    evaluate_case_discrepancies,
    probe_external_engines,
)
from tests.fuzz.schema import EngineResult, FuzzCase
from tests.fuzz.shrinker import shrink_case


def _read_fuzz_seeds() -> int:
    raw = os.environ.get("ATOMS_FUZZ_SEEDS", "24")
    val = int(raw)
    if val < 1:
        raise ValueError(f"ATOMS_FUZZ_SEEDS must be >= 1, got {val}")
    return val


def test_shrink_case_minimizes_lj_pair_bug() -> None:
    rng = np.random.default_rng(101)
    n = 14
    pos = [[float(i * 2.0), float(rng.uniform(-0.2, 0.2)), 0.0] for i in range(n)]
    # Inject a single close pair (4, 9) with r = 0.6 < 0.85 among decoy atoms/terms.
    pos[9] = [pos[4][0] + 0.6, pos[4][1], pos[4][2]]
    case = FuzzCase(
        family="synthetic_lj",
        mode="lj",
        seed=1,
        positions=pos,
        box=[40.0, 40.0, 40.0],
        rc=2.5,
        bonds=[(0, 1, 1.5, 100.0), (2, 3, 1.5, 100.0)],
        angles=[(0, 1, 2, 1.9, 50.0)],
        dihedrals=[(0, 1, 2, 3, 2, 0.0, 10.0)],
    )

    def pred(c: FuzzCase) -> str | None:
        arr = np.asarray(c.positions, dtype=np.float64)
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                if float(np.linalg.norm(arr[j] - arr[i])) < 0.85:
                    return "lj_clash"
        return None

    sr = shrink_case(case, pred, max_evals=400)
    assert sr.minimal.n_atoms == 2
    assert sr.minimal.bonds == []
    assert sr.minimal.angles == []
    assert sr.minimal.dihedrals == []
    assert pred(sr.minimal) == "lj_clash"


def test_shrink_case_minimizes_angle_bug() -> None:
    n = 12
    pos = [[float(i * 1.8), 0.1 * (i % 3), 0.0] for i in range(n)]
    # Inject near-collinear angle (3, 7, 10) with theta > 3.10.
    pos[3] = [0.0, 0.0, 0.0]
    pos[7] = [1.0, 0.0, 0.0]
    pos[10] = [2.0, 0.01, 0.0]
    case = FuzzCase(
        family="synthetic_angle",
        mode="amber",
        seed=2,
        positions=pos,
        charges=[0.1 * i for i in range(n)],
        sigmas=[0.3] * n,
        epsilons=[0.2] * n,
        masses=[12.0] * n,
        bonds=[(0, 1, 1.5, 100.0), (3, 7, 1.0, 100.0), (7, 10, 1.0, 100.0)],
        angles=[(0, 1, 2, 1.9, 50.0), (3, 7, 10, 1.9, 100.0), (4, 5, 6, 1.9, 50.0)],
        dihedrals=[(0, 1, 2, 4, 2, 0.0, 10.0)],
    )

    def pred(c: FuzzCase) -> str | None:
        arr = np.asarray(c.positions, dtype=np.float64)
        for i, j, k, _t0, _kt in c.angles:
            u = arr[i] - arr[j]
            v = arr[k] - arr[j]
            nu = float(np.linalg.norm(u))
            nv = float(np.linalg.norm(v))
            if nu > 0.0 and nv > 0.0:
                cos_t = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
                if math.acos(cos_t) > 3.10:
                    return "collinear_angle"
        return None

    sr = shrink_case(case, pred, max_evals=400)
    assert sr.minimal.n_atoms == 3
    assert len(sr.minimal.angles) == 1
    assert sr.minimal.bonds == []
    assert sr.minimal.dihedrals == []
    assert pred(sr.minimal) == "collinear_angle"


def test_shrink_case_minimizes_dihedral_bug() -> None:
    n = 13
    pos = [[float(i * 1.5), 0.2 * (i % 4), 0.3 * (i % 2)] for i in range(n)]
    # Inject cis dihedral (2, 5, 8, 11) with |phi| < 0.05.
    pos[2] = [0.0, 1.0, 0.0]
    pos[5] = [0.0, 0.0, 0.0]
    pos[8] = [1.0, 0.0, 0.0]
    pos[11] = [1.0, 1.0, 0.01]
    case = FuzzCase(
        family="synthetic_dihedral",
        mode="amber",
        seed=3,
        positions=pos,
        charges=[0.0] * n,
        sigmas=[0.3] * n,
        epsilons=[0.1] * n,
        masses=[12.0] * n,
        bonds=[(0, 1, 1.5, 100.0), (2, 5, 1.0, 100.0)],
        angles=[(0, 1, 2, 1.9, 50.0)],
        dihedrals=[(0, 1, 3, 4, 2, 0.0, 5.0), (2, 5, 8, 11, 2, 0.0, 10.0)],
    )

    def pred(c: FuzzCase) -> str | None:
        arr = np.asarray(c.positions, dtype=np.float64)
        for i, j, k, l_idx, _mult, _ph, _kp in c.dihedrals:
            b1 = arr[j] - arr[i]
            b2 = arr[k] - arr[j]
            b3 = arr[l_idx] - arr[k]
            m = np.cross(b1, b2)
            nv = np.cross(b2, b3)
            nm = float(np.linalg.norm(m))
            nn = float(np.linalg.norm(nv))
            nb2 = float(np.linalg.norm(b2))
            if nm > 1e-12 and nn > 1e-12 and nb2 > 1e-12:
                mh = m / nm
                nh = nv / nn
                phi = math.atan2(float(np.dot(b2 / nb2, np.cross(mh, nh))), float(np.dot(mh, nh)))
                if abs(phi) < 0.05:
                    return "cis_dihedral"
        return None

    sr = shrink_case(case, pred, max_evals=400)
    assert sr.minimal.n_atoms == 4
    assert len(sr.minimal.dihedrals) == 1
    assert sr.minimal.bonds == []
    assert sr.minimal.angles == []
    assert pred(sr.minimal) == "cis_dihedral"


def test_shrink_case_minimizes_ewald_exclusion_bug() -> None:
    n = 15
    pos = [[float(i), 0.0, 0.0] for i in range(n)]
    charges = [0.0] * n
    charges[5] = 1.2
    charges[12] = -0.8
    case = FuzzCase(
        family="synthetic_ewald_excl",
        mode="ewald",
        seed=4,
        positions=pos,
        box=[20.0, 20.0, 20.0],
        rc=2.5,
        charges=charges,
        exclusions=[(0, 1), (2, 3), (5, 12), (4, 6)],
        pairs14=[(0, 3), (1, 4), (7, 9)],
    )

    def pred(c: FuzzCase) -> str | None:
        for i, j in c.exclusions:
            if c.charges[i] * c.charges[j] < -0.1:
                return "ewald_excl_opp"
        return None

    sr = shrink_case(case, pred, max_evals=400)
    assert sr.minimal.n_atoms == 2
    assert len(sr.minimal.exclusions) == 1
    assert sr.minimal.pairs14 == []
    assert pred(sr.minimal) == "ewald_excl_opp"


def test_shrink_case_minimizes_mass_ratio_bug() -> None:
    n = 16
    pos = [[float(i * 1.2), 0.0, 0.0] for i in range(n)]
    masses = [2.0] * n
    masses[4] = 0.05
    masses[11] = 100.0
    case = FuzzCase(
        family="synthetic_mass_ratio",
        mode="verlet",
        seed=5,
        positions=pos,
        box=[25.0, 25.0, 25.0],
        rc=2.5,
        masses=masses,
        velocities=[[0.1, 0.0, 0.0] for _ in range(n)],
        n_steps=8,
    )

    def pred(c: FuzzCase) -> str | None:
        if c.masses and (max(c.masses) / min(c.masses)) > 500.0:
            return "mass_ratio_extreme"
        return None

    sr = shrink_case(case, pred, max_evals=400)
    assert sr.minimal.n_atoms == 2
    assert (max(sr.minimal.masses) / min(sr.minimal.masses)) > 500.0
    assert pred(sr.minimal) == "mass_ratio_extreme"


def test_probe_external_engines_handles_absent_and_present(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("shutil.which", lambda _cmd: None)
    absent = probe_external_engines()
    assert absent == {"lammps": None, "gromacs": None}

    def fake_which(cmd: str) -> str | None:
        return {"lmp": "/usr/local/bin/lmp", "gmx_mpi": "/usr/local/bin/gmx_mpi"}.get(cmd)

    monkeypatch.setattr("shutil.which", fake_which)
    present = probe_external_engines()
    assert present == {"lammps": "/usr/local/bin/lmp", "gromacs": "/usr/local/bin/gmx_mpi"}


def test_regression_dihedral_subnormal_oracle_warp_parity() -> None:
    """Regression test for `Dihedrals.lean:1033` subnormal/overflow guard matching `forcefield.py`."""
    for eps in (1e-140, 1e-145, 1e-155, 1e-160):
        pos = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, eps, 0.0], [2.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        sys = AmberSystem(
            charges=[0.0] * 4,
            sigmas=[1.0] * 4,
            epsilons=[0.0] * 4,
            dihedrals=[(0, 1, 2, 3, 2, 0.3, 10.0)],
        )
        warp_res = amber_energy_forces(pos, sys, dtype=np.float64)
        ora_res = amber_eval(
            pos.tolist(),
            [0.0] * 4,
            [1.0] * 4,
            [0.0] * 4,
            dihedrals=[(0, 1, 2, 3, 2, 0.3, 10.0)],
        )
        assert ora_res["energy"] == 0.0
        assert warp_res.energy == 0.0
        assert np.all(np.asarray(ora_res["forces"]) == 0.0)
        assert np.all(warp_res.forces == 0.0)


@pytest.mark.parametrize("family", FAMILIES)
def test_adversarial_differential_fuzz_family(family: str) -> None:
    n_seeds = _read_fuzz_seeds()
    for seed in range(n_seeds):
        case = generate_case(family, seed)
        discs = evaluate_case_discrepancies(case, opencl=False, check_cpu_warp=False)
        genuine = [d for d in discs if d.classification == "genuine_bug"]
        assert not genuine, (
            f"Genuine discrepancy in {family} seed={seed}: "
            + "; ".join(f"{d.pair}:{d.tag} ({d.reason})" for d in genuine)
        )


def test_triage_rejects_injected_bugs_across_documented_regimes() -> None:
    """Ensure quantitative triage never masks large errors, NaN/Inf, or unexpected errors."""
    probe_cases = [
        generate_case("collinear_angles", 0),
        generate_case("cutoff_boundary", 0),
        generate_case("cutoff_boundary", 2),
        generate_case("huge_unwrapped", 4),
        generate_case("huge_unwrapped", 6),
        generate_case("huge_unwrapped", 7),
        generate_case("cancelling_charges", 0),
        generate_case("cancelling_charges", 11),
        generate_case("periodic_translations", 0),
        generate_case("periodic_translations", 1),
    ]
    pairs = (
        "oracle vs openmm_opencl",
        "oracle_pos32 vs warp_f32",
        "oracle vs openmm_reference",
        "oracle vs warp_f64",
        "warp_f64_invariance",
    )
    faults = (
        ("de=+50", {"de": 50.0, "df": 0.0, "detail": "dE=5.000e+01, max|dF|=0.000e+00"}),
        ("de=1e6", {"de": 1e6, "df": 0.0, "detail": "dE=1.000e+06, max|dF|=0.000e+00"}),
        ("df=1e6", {"de": 0.0, "df": 1e6, "detail": "dE=0.000e+00, max|dF|=1.000e+06"}),
        ("nan", {"de": math.nan, "df": 0.0, "detail": "non-finite energy"}),
        ("inf", {"de": 0.0, "df": math.inf, "detail": "non-finite forces"}),
        ("error", {"de": 0.0, "df": 0.0, "detail": "error: RuntimeError: injected failure"}),
    )
    for case in probe_cases:
        for pair in pairs:
            for fault_name, kw in faults:
                disc = _triage_discrepancy(
                    case,
                    pair,
                    f"injected_{fault_name}",
                    kw["detail"],
                    de=kw["de"],
                    df=kw["df"],
                )
                assert disc.classification == "genuine_bug", (
                    f"{case.family} seed={case.seed} {pair} {fault_name} was masked as "
                    f"{disc.classification}: {disc.reason}"
                )

    # Targeted fail-closed checks for all 7 historical/latent bypass paths.
    hu7 = generate_case("huge_unwrapped", 7)
    assert hu7.mode == "verlet"
    assert (
        _triage_discrepancy(
            hu7,
            "oracle vs warp_f64",
            "verlet_error",
            "ora=None, warp=RuntimeError: boom",
        ).classification
        == "genuine_bug"
    )
    assert (
        _triage_discrepancy(
            hu7,
            "oracle vs openmm_reference",
            "verlet_openmm_parity",
            "dp=1.000e+06, dv=1.000e+06",
            dp=1e6,
            dv=1e6,
        ).classification
        == "genuine_bug"
    )

    hu4 = generate_case("huge_unwrapped", 4)
    for bad_detail in ("non-finite f32 wrap_positions output", "f32 wrap_positions outside [0, 10.0)"):
        assert (
            _triage_discrepancy(
                hu4, "warp_f32_wrap", "f32_wrap_bounds", bad_detail
            ).classification
            == "genuine_bug"
        )

    cb0 = generate_case("cutoff_boundary", 0)
    cb0_nopbc = cb0.clone()
    cb0_nopbc.box = None
    for c_fp in (cb0, cb0_nopbc, hu4):
        assert (
            _triage_discrepancy(
                c_fp,
                "warp_f32 vs lj_fp_bound",
                "fp_bound_exceeded",
                "obs_norm=1.000e-01 > bound=1.000e-02",
                df=0.1,
            ).classification
            == "genuine_bug"
        )

    em0_rc = generate_case("extreme_mass_ratios", 0).clone()
    assert em0_rc.rc is not None
    em0_rc.positions[0] = [0.0, 0.0, 0.0]
    em0_rc.positions[1] = [em0_rc.rc, 0.0, 0.0]
    assert (
        _triage_discrepancy(
            em0_rc,
            "oracle vs warp_f64",
            "verlet_parity",
            "max|dpos|=1.000e+06, max|dvel|=1.000e+06",
            dp=1e6,
            dv=1e6,
        ).classification
        == "genuine_bug"
    )

    hu1 = generate_case("huge_unwrapped", 1)
    dd1 = generate_case("degenerate_dihedrals", 1)
    assert (
        _triage_discrepancy(
            hu1,
            "oracle vs warp_f64",
            "term_coulomb_mismatch",
            "term coulomb: ora=1.000000e+00, warp=1.000000e+00",
            de=5e-8,
        ).classification
        == "genuine_bug"
    )
    assert (
        _triage_discrepancy(
            dd1,
            "oracle vs warp_f64",
            "term_coulomb_mismatch",
            "term coulomb: ora=1.000000e+00, warp=1.000000e+00",
            de=1e-10,
        ).classification
        == "genuine_bug"
    )

    cc11 = generate_case("cancelling_charges", 11)
    assert (
        _triage_discrepancy(
            cc11,
            "oracle vs openmm_opencl",
            "amber_opencl_parity",
            "flip_forces",
            de=4.364,
            df=8.232e8,
            e_ref=1e6,
            f_ref=4.116e8,
        ).classification
        == "genuine_bug"
    )
    cc0 = generate_case("cancelling_charges", 0)
    assert (
        _triage_discrepancy(
            cc0,
            "oracle_pos32 vs warp_f32",
            "ewald_f32_parity",
            "dE=1.000e+06, max|dF|=0.000e+00",
            de=1e6,
            df=0.0,
            e_ref=1.748e9,
            f_ref=2.402e9,
        ).classification
        == "genuine_bug"
    )


def test_evaluate_case_surfaces_unexpected_openmm_errors_and_nan_verlet() -> None:
    """Unexpected OpenMM errors (non-precondition) and NaN Verlet outputs must fail loudly."""
    lj_case = generate_case("periodic_translations", 0)
    assert lj_case.mode == "lj" and lj_case.box is None

    def fail_openmm(case: FuzzCase, *, platform_name: str = "Reference", **_kw: object) -> EngineResult:
        tag = f"openmm_{platform_name.lower()}"
        return EngineResult(engine=tag, error="OpenMMException: unexpected failure")

    with (
        patch("tests.fuzz.harnesses.eval_openmm", side_effect=fail_openmm),
        patch("tests.fuzz.harnesses.opencl_available", return_value=True),
    ):
        discs = evaluate_case_discrepancies(lj_case, opencl=True, check_autodiff=False)
    ref_errs = [d for d in discs if d.pair == "oracle vs openmm_reference" and d.classification == "genuine_bug"]
    ocl_errs = [d for d in discs if d.pair == "oracle vs openmm_opencl" and d.classification == "genuine_bug"]
    assert ref_errs and ref_errs[0].tag == "lj_openmm_error"
    assert ocl_errs and ocl_errs[0].tag == "lj_opencl_error"

    verlet_case = generate_case("extreme_mass_ratios", 0)
    assert verlet_case.mode == "verlet" and not verlet_case.wrap_positions

    def nan_verlet_openmm(case: FuzzCase, **_kw: object) -> EngineResult:
        nan_arr = [[math.nan, 0.0, 0.0] for _ in range(case.n_atoms)]
        zero_arr = [[0.0, 0.0, 0.0] for _ in range(case.n_atoms)]
        return EngineResult(
            engine="openmm_reference",
            positions=nan_arr,
            velocities=zero_arr,
            forces=zero_arr,
        )

    with patch("tests.fuzz.harnesses.eval_openmm", side_effect=nan_verlet_openmm):
        v_discs = evaluate_case_discrepancies(verlet_case, opencl=False, check_autodiff=False)
    v_bugs = [
        d for d in v_discs if d.pair == "oracle vs openmm_reference" and d.classification == "genuine_bug"
    ]
    assert v_bugs and v_bugs[0].tag == "verlet_openmm_parity"


def test_evaluate_case_catches_verlet_error_and_openmm_verlet_divergence() -> None:
    """End-to-end check: Verlet RuntimeError & OpenMM dp=1e6 shift on huge_unwrapped -> genuine_bug."""
    hu7 = generate_case("huge_unwrapped", 7)
    assert hu7.mode == "verlet"

    with patch(
        "tests.fuzz.harnesses.eval_warp",
        return_value=EngineResult(engine="warp_f64_cuda:0", error="RuntimeError: injected verlet crash"),
    ):
        discs = evaluate_case_discrepancies(hu7, opencl=False, check_autodiff=False)
    bugs = [
        d
        for d in discs
        if d.pair == "oracle vs warp_f64" and d.tag == "verlet_error" and d.classification == "genuine_bug"
    ]
    assert bugs

    import tests.fuzz.harnesses as harnesses_mod

    orig_openmm = harnesses_mod.eval_openmm

    def shifted_openmm(case: FuzzCase, **kw: object) -> EngineResult:
        res = orig_openmm(case, **kw)  # type: ignore[arg-type]
        assert res.positions is not None and res.velocities is not None
        pos_arr = np.asarray(res.positions, dtype=np.float64)
        vel_arr = np.asarray(res.velocities, dtype=np.float64)
        pos_arr[0, 0] += 1e6
        vel_arr[0, 0] += 1e6
        return EngineResult(
            engine=res.engine,
            positions=pos_arr.tolist(),
            velocities=vel_arr.tolist(),
            forces=res.forces,
        )

    with patch("tests.fuzz.harnesses.eval_openmm", side_effect=shifted_openmm):
        omm_discs = evaluate_case_discrepancies(hu7, opencl=False, check_autodiff=False)
    omm_bugs = [
        d
        for d in omm_discs
        if d.pair == "oracle vs openmm_reference"
        and d.tag == "verlet_openmm_parity"
        and d.classification == "genuine_bug"
    ]
    assert omm_bugs

    em0_rc = generate_case("extreme_mass_ratios", 0).clone()
    assert em0_rc.rc is not None and not em0_rc.wrap_positions
    em0_rc.positions[0] = [0.0, 0.0, 0.0]
    em0_rc.positions[1] = [em0_rc.rc, 0.0, 0.0]
    orig_warp = harnesses_mod.eval_warp

    def shifted_warp_verlet(case: FuzzCase, **kw: object) -> EngineResult:
        res = orig_warp(case, **kw)  # type: ignore[arg-type]
        if case.mode == "verlet" and res.positions is not None and res.velocities is not None:
            pos_arr = np.asarray(res.positions, dtype=np.float64)
            vel_arr = np.asarray(res.velocities, dtype=np.float64)
            pos_arr[0, 0] += 1e6
            vel_arr[0, 0] += 1e6
            return EngineResult(
                engine=res.engine,
                positions=pos_arr.tolist(),
                velocities=vel_arr.tolist(),
                forces=res.forces,
            )
        return res

    with patch("tests.fuzz.harnesses.eval_warp", side_effect=shifted_warp_verlet):
        rc_discs = evaluate_case_discrepancies(em0_rc, opencl=False, check_autodiff=False)
    rc_bugs = [
        d
        for d in rc_discs
        if d.pair == "oracle vs warp_f64" and d.tag == "verlet_parity" and d.classification == "genuine_bug"
    ]
    assert rc_bugs


def test_evaluate_case_catches_f32_wrap_nan_oob_and_fp_bound_and_term_mismatch() -> None:
    """End-to-end check: f32 wrap NaN/OOB, lj_fp_bound violation, and term_*_mismatch -> genuine_bug."""
    hu4 = generate_case("huge_unwrapped", 4)
    assert hu4.box is not None

    def nan_wrap(pos: object, *_a: object, **_kw: object) -> np.ndarray:
        arr = np.zeros((len(hu4.positions), 3), dtype=np.float32)
        arr[0, 0] = np.float32(math.nan)
        return arr

    with patch("tests.fuzz.harnesses.wrap_positions", side_effect=nan_wrap):
        nan_discs = evaluate_case_discrepancies(hu4, opencl=False, check_autodiff=False)
    nan_bugs = [
        d
        for d in nan_discs
        if d.pair == "warp_f32_wrap" and d.tag == "f32_wrap_bounds" and d.classification == "genuine_bug"
    ]
    assert nan_bugs and "non-finite" in nan_bugs[0].reason

    def oob_wrap(pos: object, *_a: object, **_kw: object) -> np.ndarray:
        arr = np.zeros((len(hu4.positions), 3), dtype=np.float32)
        arr[0, 0] = np.float32(-0.5)
        return arr

    with patch("tests.fuzz.harnesses.wrap_positions", side_effect=oob_wrap):
        oob_discs = evaluate_case_discrepancies(hu4, opencl=False, check_autodiff=False)
    oob_bugs = [
        d
        for d in oob_discs
        if d.pair == "warp_f32_wrap" and d.tag == "f32_wrap_bounds" and d.classification == "genuine_bug"
    ]
    assert oob_bugs

    pt0 = generate_case("periodic_translations", 0)
    with patch("tests.fuzz.harnesses.oracle.lj_fp_bound", return_value={"bound": 1e-12}):
        fp_discs = evaluate_case_discrepancies(pt0, opencl=False, check_autodiff=False)
    fp_bugs = [
        d
        for d in fp_discs
        if d.pair == "warp_f32 vs lj_fp_bound"
        and d.tag == "fp_bound_exceeded"
        and d.classification == "genuine_bug"
    ]
    assert fp_bugs

    import tests.fuzz.harnesses as harnesses_mod

    hu1 = generate_case("huge_unwrapped", 1)
    assert hu1.mode == "amber"
    orig_warp = harnesses_mod.eval_warp

    def bad_term_warp(case: FuzzCase, *, dtype: object = np.float64, **kw: object) -> EngineResult:
        res = orig_warp(case, dtype=dtype, **kw)  # type: ignore[arg-type]
        if np.dtype(dtype).type == np.float64 and res.terms is not None:
            terms = dict(res.terms)
            terms["coulomb"] = math.nan
            return EngineResult(
                engine=res.engine,
                energy=res.energy,
                forces=res.forces,
                terms=terms,
            )
        return res

    with patch("tests.fuzz.harnesses.eval_warp", side_effect=bad_term_warp):
        term_discs = evaluate_case_discrepancies(hu1, opencl=False, check_autodiff=False)
    term_bugs = [
        d
        for d in term_discs
        if d.pair == "oracle vs warp_f64"
        and d.tag == "term_coulomb_mismatch"
        and d.classification == "genuine_bug"
    ]
    assert term_bugs


def test_evaluate_case_catches_cancelling_charges_opencl_flip_and_f32_energy_bug() -> None:
    """End-to-end check: OpenCL flip_forces on seed=11 and f32 +1e6 energy on seed=0 -> genuine_bug."""
    import tests.fuzz.harnesses as harnesses_mod

    cc11 = generate_case("cancelling_charges", 11)
    assert cc11.mode == "amber"
    ora11 = harnesses_mod.eval_oracle(cc11)
    assert ora11.energy is not None and ora11.forces is not None

    orig_openmm = harnesses_mod.eval_openmm

    def flip_opencl(case: FuzzCase, *, platform_name: str = "Reference", **kw: object) -> EngineResult:
        if platform_name == "OpenCL":
            flipped = (-np.asarray(ora11.forces, dtype=np.float64)).tolist()
            return EngineResult(engine="openmm_opencl_double", energy=ora11.energy, forces=flipped)
        return orig_openmm(case, platform_name=platform_name, **kw)  # type: ignore[arg-type]

    with (
        patch("tests.fuzz.harnesses.opencl_available", return_value=True),
        patch("tests.fuzz.harnesses.eval_openmm", side_effect=flip_opencl),
    ):
        ocl_discs = evaluate_case_discrepancies(cc11, opencl=True, check_autodiff=False)
    ocl_bugs = [
        d
        for d in ocl_discs
        if d.pair == "oracle vs openmm_opencl"
        and d.tag == "amber_opencl_parity"
        and d.classification == "genuine_bug"
    ]
    assert ocl_bugs

    cc0 = generate_case("cancelling_charges", 0)
    assert cc0.mode == "ewald"
    orig_warp = harnesses_mod.eval_warp

    def bad_f32_energy(case: FuzzCase, *, dtype: object = np.float64, **kw: object) -> EngineResult:
        res = orig_warp(case, dtype=dtype, **kw)  # type: ignore[arg-type]
        if np.dtype(dtype).type == np.float32 and res.energy is not None:
            return EngineResult(
                engine=res.engine,
                energy=res.energy + 1e6,
                forces=res.forces,
                terms=res.terms,
            )
        return res

    with patch("tests.fuzz.harnesses.eval_warp", side_effect=bad_f32_energy):
        f32_discs = evaluate_case_discrepancies(cc0, opencl=False, check_autodiff=False)
    f32_bugs = [
        d
        for d in f32_discs
        if d.pair == "oracle_pos32 vs warp_f32"
        and d.tag == "ewald_f32_parity"
        and d.classification == "genuine_bug"
    ]
    assert f32_bugs


def test_fuzzer_exercises_verlet_nl_rebuild_and_huge_unwrapped_transform_metadata() -> None:
    """Verify Verlet NL reuse/rebuild (`cutoff_boundary`), `lj_fp_bound` & `huge_unwrapped` metadata."""
    expected_concrete = [
        (0, "top2", 2),
        (6, "max_disp", 2),
        (12, "top2", 1),
        (15, "max_disp", 1),
        (21, "top2", 1),
    ]
    for seed, exp_crit, exp_rebuilds in expected_concrete:
        case = generate_case("cutoff_boundary", seed)
        assert case.mode == "lj" and case.verlet_method == "verlet"
        assert case.displacement_criterion == exp_crit
        assert case.ref_positions is not None
        res = eval_warp(case, dtype=np.float64, device="cuda:0")
        assert res.error is None
        assert res.extra.get("verlet_rebuilds") == exp_rebuilds

    bucket_counts: dict[tuple[str, int], int] = {}
    method_counts: dict[str, int] = {}
    for seed in range(240):
        case = generate_case("cutoff_boundary", seed)
        if case.mode == "lj":
            method_counts[case.verlet_method] = method_counts.get(case.verlet_method, 0) + 1
            if case.verlet_method == "verlet":
                res = eval_warp(case, dtype=np.float64, device="cuda:0")
                assert res.error is None
                rb = int(res.extra["verlet_rebuilds"])
                key = (case.displacement_criterion, rb)
                bucket_counts[key] = bucket_counts.get(key, 0) + 1

    for bucket in (("top2", 1), ("top2", 2), ("max_disp", 1), ("max_disp", 2)):
        assert bucket_counts.get(bucket, 0) >= 8, f"bucket {bucket} under-covered: {bucket_counts}"
    assert method_counts.get("naive", 0) >= 16
    assert method_counts.get("cell_list", 0) >= 16

    non_periodic_lj = generate_case("periodic_translations", 0)
    assert non_periodic_lj.mode == "lj" and non_periodic_lj.box is None

    for s in range(4):
        hu = generate_case("huge_unwrapped", s)
        assert hu.metadata.get("transform") == ("lattice" if s % 2 == 0 else "global")
