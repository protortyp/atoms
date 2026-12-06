"""Validation suite against all 4 official NIST SRSW periodic SPC/E water configurations."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import openmm
import pytest
from openmm import unit

from atoms.ewald import ewald_choose_parameters, ewald_energy_forces, ewald_forces_autodiff
from atoms.forcefield import COULOMB_CONST
from atoms.lj import lj_energy_forces, lj_forces_autodiff
from atoms.oracle import ewald_eval, lj_cell_eval, lj_eval
from atoms.pbc import compute_cell_grid

_DATA_DIR = Path(__file__).resolve().parent / "data" / "nist_spce"

# CODATA 2010 physical constants used by NIST SRSW SPC/E reference tables.
_KB_J_PER_K = 1.3806488e-23
_NA_MOL_INV = 6.02214129e23
_E_COULOMB = 1.602176565e-19
_EPS0_SI = 8.854187817e-12
_KB_KJMOL = _KB_J_PER_K * _NA_MOL_INV / 1000.0
_KE_NIST = (_E_COULOMB**2 / (4.0 * math.pi * _EPS0_SI)) * _NA_MOL_INV * 1e9 / 1000.0

# NIST SPC/E water model parameters (Oxygen-only LJ, rigid O-H/H-H excluded).
_SPCE_SIGMA_NM = 0.316555789
_SPCE_EPS_KJMOL = 78.19743111 * _KB_KJMOL
_SPCE_Q_H = 0.42380
_SPCE_Q_O = -2.0 * _SPCE_Q_H
_SPCE_N_SQ_MAX = 26
_SPCE_KMAX = (5, 5, 5)
_OPENMM_TOL = 5e-4

_METADATA_SHA256 = "f496c9bfb71ec0215aad386da359cc6986029c2d47be14e3ef1a83fb0b0c8e5b"


@dataclass(frozen=True)
class NistSpceConfigSpec:
    config_id: int
    filename: str
    n_molecules: int
    box_nm: tuple[float, float, float]
    sha256: str


@dataclass(frozen=True)
class NistSpceRefRow:
    config_id: int
    rc_nm: float
    cell_list_valid: bool
    edisp_str: str
    elrc_str: str
    ereal_str: str
    efourier_str: str
    eself_str: str
    eintra_str: str
    etotal_str: str


_CONFIG_SPECS: tuple[NistSpceConfigSpec, ...] = (
    NistSpceConfigSpec(
        config_id=1,
        filename="spce_sample_config_periodic1.txt",
        n_molecules=100,
        box_nm=(2.0, 2.0, 2.0),
        sha256="a2b01a73b918444cd9a6a47895999924bb87b45b9315cf836710d7d5e2d840d6",
    ),
    NistSpceConfigSpec(
        config_id=2,
        filename="spce_sample_config_periodic2.txt",
        n_molecules=200,
        box_nm=(2.0, 2.0, 2.0),
        sha256="a52db516d5c8450f08cc71d220bfda26b4936596ba17210dd04297421da8238b",
    ),
    NistSpceConfigSpec(
        config_id=3,
        filename="spce_sample_config_periodic3.txt",
        n_molecules=300,
        box_nm=(2.0, 2.0, 2.0),
        sha256="5d89c3e07199c2fffff11076b35f5b40d3dce20e2dbad128719216634b0bcf92",
    ),
    NistSpceConfigSpec(
        config_id=4,
        filename="spce_sample_config_periodic4.txt",
        n_molecules=750,
        box_nm=(3.0, 3.0, 3.0),
        sha256="095a4ee6a64f281ebc0b77374e410e7dc2338e6bd0963643f74001b2946e68ee",
    ),
)

_SPEC_BY_ID = {spec.config_id: spec for spec in _CONFIG_SPECS}

# Published NIST SRSW 6-significant-figure energy components (E/k_B, K) at 10 Å and 9 Å cutoffs.
_NIST_TABLE: tuple[NistSpceRefRow, ...] = (
    NistSpceRefRow(
        1,
        1.0,
        False,
        "9.95387E+04",
        "-8.23715E+02",
        "-5.58889E+05",
        "6.27009E+03",
        "-2.84469E+06",
        "2.80999E+06",
        "-4.88604E+05",
    ),
    NistSpceRefRow(
        2,
        1.0,
        False,
        "1.93712E+05",
        "-3.29486E+03",
        "-1.19295E+06",
        "6.03495E+03",
        "-5.68938E+06",
        "5.61998E+06",
        "-1.06590E+06",
    ),
    NistSpceRefRow(
        3,
        1.0,
        False,
        "3.54344E+05",
        "-7.41343E+03",
        "-1.96297E+06",
        "5.24461E+03",
        "-8.53407E+06",
        "8.42998E+06",
        "-1.71488E+06",
    ),
    NistSpceRefRow(
        4,
        1.0,
        True,
        "4.48593E+05",
        "-1.37286E+04",
        "-3.57226E+06",
        "7.58785E+03",
        "-1.42235E+07",
        "1.41483E+07",
        "-3.20501E+06",
    ),
    NistSpceRefRow(
        1,
        0.9,
        False,
        "9.98560E+04",
        "-1.12959E+03",
        "-5.58904E+05",
        "6.27009E+03",
        "-2.84469E+06",
        "2.80999E+06",
        "-4.88608E+05",
    ),
    NistSpceRefRow(
        2,
        0.9,
        False,
        "1.94941E+05",
        "-4.51836E+03",
        "-1.19308E+06",
        "6.03495E+03",
        "-5.68938E+06",
        "5.61998E+06",
        "-1.06602E+06",
    ),
    NistSpceRefRow(
        3,
        0.9,
        False,
        "3.57106E+05",
        "-1.01663E+04",
        "-1.96320E+06",
        "5.24461E+03",
        "-8.53407E+06",
        "8.42998E+06",
        "-1.71511E+06",
    ),
    NistSpceRefRow(
        4,
        0.9,
        True,
        "4.53536E+05",
        "-1.88265E+04",
        "-3.44720E+06",
        "7.58785E+03",
        "-1.42235E+07",
        "1.41483E+07",
        "-3.08010E+06",
    ),
)


@cache
def _load_nist_spce(
    config_id: int,
) -> tuple[tuple[float, float, float], np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
    spec = _SPEC_BY_ID[config_id]
    lines = (_DATA_DIR / spec.filename).read_text(encoding="utf-8").splitlines()
    box_nm = tuple(float(x) * 0.1 for x in lines[0].split())
    n_mol = int(lines[1].strip())
    assert len(box_nm) == 3
    assert n_mol == spec.n_molecules
    n_atoms = 3 * n_mol
    assert len(lines) == n_atoms + 2

    coords_nm = np.empty((n_atoms, 3), dtype=np.float64)
    charges = np.empty(n_atoms, dtype=np.float64)
    atom_types: list[str] = []
    for idx, line in enumerate(lines[2:], start=1):
        parts = line.split()
        assert len(parts) == 5
        assert int(parts[0]) == idx
        atom_type = parts[4]
        atom_types.append(atom_type)
        coords_nm[idx - 1] = (float(parts[1]) * 0.1, float(parts[2]) * 0.1, float(parts[3]) * 0.1)
        charges[idx - 1] = _SPCE_Q_O if atom_type == "O" else _SPCE_Q_H

    assert atom_types == ["O", "H", "H"] * n_mol
    exclusions = tuple(
        pair
        for m in range(n_mol)
        for pair in ((3 * m, 3 * m + 1), (3 * m, 3 * m + 2), (3 * m + 1, 3 * m + 2))
    )
    return (box_nm[0], box_nm[1], box_nm[2]), coords_nm, charges, exclusions


def _nist_alpha(box_nm: tuple[float, float, float]) -> float:
    return 5.6 / min(box_nm)


@cache
def _oracle_ewald_sphere(
    config_id: int,
    rc_nm: float,
    *,
    quantize_f32: bool = False,
) -> dict[str, object]:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(config_id)
    pos_eval = pos_nm.astype(np.float32).astype(np.float64) if quantize_f32 else pos_nm
    return ewald_eval(
        pos_eval.tolist(),
        charges.tolist(),
        list(box_nm),
        _nist_alpha(box_nm),
        rc_nm,
        _SPCE_KMAX,
        k_mode="sphere",
        n_sq_max=_SPCE_N_SQ_MAX,
        exclusions=exclusions,
        coulomb_const=_KE_NIST,
        exc_pbc=True,
    )


@cache
def _oracle_lj_naive(
    config_id: int,
    rc_nm: float,
    *,
    quantize_f32: bool = False,
) -> dict[str, object]:
    box_nm, pos_nm, _, _ = _load_nist_spce(config_id)
    o_pos = pos_nm[0::3]
    if quantize_f32:
        o_pos = o_pos.astype(np.float32).astype(np.float64)
    return lj_eval(
        o_pos.tolist(),
        box=list(box_nm),
        epsilon=_SPCE_EPS_KJMOL,
        sigma=_SPCE_SIGMA_NM,
        rc=rc_nm,
        shifted=False,
    )


@cache
def _oracle_lj_cell(config_id: int, rc_nm: float) -> dict[str, object]:
    box_nm, pos_nm, _, _ = _load_nist_spce(config_id)
    return lj_cell_eval(
        pos_nm[0::3].tolist(),
        box=list(box_nm),
        epsilon=_SPCE_EPS_KJMOL,
        sigma=_SPCE_SIGMA_NM,
        rc=rc_nm,
        shifted=False,
    )


@cache
def _openmm_box_ewald_spce(
    config_id: int,
    rc_nm: float,
    *,
    quantize_f32: bool = False,
) -> tuple[float, np.ndarray]:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(config_id)
    pos_eval = pos_nm.astype(np.float32).astype(np.float64) if quantize_f32 else pos_nm

    omm_sys = openmm.System()
    omm_sys.setDefaultPeriodicBoxVectors(
        [box_nm[0], 0.0, 0.0],
        [0.0, box_nm[1], 0.0],
        [0.0, 0.0, box_nm[2]],
    )
    nb = openmm.NonbondedForce()
    nb.setNonbondedMethod(openmm.NonbondedForce.Ewald)
    nb.setCutoffDistance(rc_nm)
    nb.setEwaldErrorTolerance(_OPENMM_TOL)
    nb.setUseDispersionCorrection(False)
    nb.setExceptionsUsePeriodicBoundaryConditions(True)

    for idx, q in enumerate(charges):
        omm_sys.addParticle(15.9994 if idx % 3 == 0 else 1.00794)
        if idx % 3 == 0:
            nb.addParticle(float(q), _SPCE_SIGMA_NM, _SPCE_EPS_KJMOL)
        else:
            nb.addParticle(float(q), 0.3, 0.0)
    for i, j in exclusions:
        nb.addException(i, j, 0.0, 0.3, 0.0)
    omm_sys.addForce(nb)

    ctx = openmm.Context(
        omm_sys,
        openmm.VerletIntegrator(0.001),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(pos_eval)
    state = ctx.getState(getEnergy=True, getForces=True)
    e_omm = float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))
    f_omm = np.array(
        state.getForces(asNumpy=True).value_in_unit(unit.kilojoules_per_mole / unit.nanometer),
        dtype=np.float64,
    )
    return e_omm, f_omm


def _combine_forces(ew_forces: np.ndarray, lj_o_forces: np.ndarray) -> np.ndarray:
    combined = np.array(ew_forces, dtype=np.float64, copy=True)
    combined[0::3] += lj_o_forces
    return combined


def _rel_err(val: float, ref: float) -> float:
    return abs(val - ref) / max(1.0, abs(ref))


def test_nist_spce_data_integrity() -> None:
    readme_path = _DATA_DIR / "metadata.README"
    assert readme_path.is_file()
    assert hashlib.sha256(readme_path.read_bytes()).hexdigest() == _METADATA_SHA256

    for spec in _CONFIG_SPECS:
        path = _DATA_DIR / spec.filename
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == spec.sha256

        box_nm, pos_nm, charges, exclusions = _load_nist_spce(spec.config_id)
        assert box_nm == spec.box_nm
        assert pos_nm.shape == (3 * spec.n_molecules, 3)
        assert np.all(np.isfinite(pos_nm))
        assert abs(float(np.sum(charges))) < 1e-13
        assert len(exclusions) == 3 * spec.n_molecules

        box_arr = np.array(box_nm, dtype=np.float64)
        o_pos = pos_nm[0::3]
        h1_pos = pos_nm[1::3]
        h2_pos = pos_nm[2::3]
        d_oh1 = h1_pos - o_pos
        d_oh1 -= box_arr * np.round(d_oh1 / box_arr)
        d_oh2 = h2_pos - o_pos
        d_oh2 -= box_arr * np.round(d_oh2 / box_arr)

        r_oh1 = np.linalg.norm(d_oh1, axis=1)
        r_oh2 = np.linalg.norm(d_oh2, axis=1)
        assert np.allclose(r_oh1, 0.1, atol=1e-7, rtol=0.0)
        assert np.allclose(r_oh2, 0.1, atol=1e-7, rtol=0.0)

        cos_theta = np.sum(d_oh1 * d_oh2, axis=1) / (r_oh1 * r_oh2)
        theta_deg = np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
        assert np.allclose(theta_deg, 109.47, atol=1e-4, rtol=0.0)


@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc_nm:.1f}")
def test_nist_spce_published_6_sig_fig_parity(ref: NistSpceRefRow) -> None:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(ref.config_id)
    alpha = _nist_alpha(box_nm)

    ora_lj = _oracle_lj_naive(ref.config_id, ref.rc_nm)
    ora_ew = _oracle_ewald_sphere(ref.config_id, ref.rc_nm)
    ora_terms = ora_ew["terms"]
    assert isinstance(ora_terms, dict)

    warp_lj = lj_energy_forces(
        pos_nm[0::3],
        box=box_nm,
        epsilon=_SPCE_EPS_KJMOL,
        sigma=_SPCE_SIGMA_NM,
        rc=ref.rc_nm,
        shifted=False,
        method="auto",
        dtype=np.float64,
        device="cuda:0",
    )
    warp_ew = ewald_energy_forces(
        pos_nm,
        charges,
        box_nm,
        alpha,
        ref.rc_nm,
        _SPCE_KMAX,
        exclusions=exclusions,
        coulomb_const=_KE_NIST,
        k_mode="sphere",
        n_sq_max=_SPCE_N_SQ_MAX,
        exc_pbc=True,
        method="auto",
        dtype=np.float64,
        device="cuda:0",
    )

    expected_strs = (
        ref.edisp_str,
        ref.elrc_str,
        ref.ereal_str,
        ref.efourier_str,
        ref.eself_str,
        ref.eintra_str,
    )
    for vals_kjmol in (
        (
            float(ora_lj["energy"]),
            float(ora_lj["lrc"]),
            float(ora_terms["real"]),
            float(ora_terms["recip"]),
            float(ora_terms["self"]),
            float(ora_terms["excl"]),
        ),
        (
            warp_lj.energy,
            warp_lj.lrc,
            warp_ew.terms["real"],
            warp_ew.terms["recip"],
            warp_ew.terms["self"],
            warp_ew.terms["excl"],
        ),
    ):
        vals_k = [v / _KB_KJMOL for v in vals_kjmol]
        for val_k, exp_str in zip(vals_k, expected_strs, strict=True):
            assert f"{val_k:.5E}" == exp_str
            assert val_k == pytest.approx(float(exp_str), rel=5e-6, abs=0.0)

        rounded_sum_k = sum(float(f"{v:.5E}") for v in vals_k)
        assert f"{rounded_sum_k:.5E}" == ref.etotal_str
        unrounded_total_k = sum(vals_k)
        assert unrounded_total_k == pytest.approx(float(ref.etotal_str), rel=2e-5, abs=0.0)


@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc_nm:.1f}")
def test_nist_spce_warp_f64_matches_oracle(ref: NistSpceRefRow, device: str) -> None:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(ref.config_id)
    alpha = _nist_alpha(box_nm)

    ora_lj = _oracle_lj_naive(ref.config_id, ref.rc_nm)
    ora_ew = _oracle_ewald_sphere(ref.config_id, ref.rc_nm)
    ora_terms = ora_ew["terms"]
    assert isinstance(ora_terms, dict)

    ora_lj_e = float(ora_lj["energy"])
    ora_lj_lrc = float(ora_lj["lrc"])
    ora_lj_f = np.asarray(ora_lj["forces"], dtype=np.float64)
    ora_ew_e = float(ora_ew["energy"])
    ora_ew_f = np.asarray(ora_ew["forces"], dtype=np.float64)
    ora_total_e = ora_ew_e + ora_lj_e + ora_lj_lrc
    ora_total_f = _combine_forces(ora_ew_f, ora_lj_f)

    methods = ("auto", "naive", "cell_list") if ref.cell_list_valid else ("auto",)
    for method in methods:
        lj_res = lj_energy_forces(
            pos_nm[0::3],
            box=box_nm,
            epsilon=_SPCE_EPS_KJMOL,
            sigma=_SPCE_SIGMA_NM,
            rc=ref.rc_nm,
            shifted=False,
            method=method,
            dtype=np.float64,
            device=device,
        )
        ew_res = ewald_energy_forces(
            pos_nm,
            charges,
            box_nm,
            alpha,
            ref.rc_nm,
            _SPCE_KMAX,
            exclusions=exclusions,
            coulomb_const=_KE_NIST,
            k_mode="sphere",
            n_sq_max=_SPCE_N_SQ_MAX,
            exc_pbc=True,
            method=method,
            dtype=np.float64,
            device=device,
        )

        assert _rel_err(lj_res.energy, ora_lj_e) < 1e-10
        assert _rel_err(lj_res.lrc, ora_lj_lrc) < 1e-10
        assert _rel_err(ew_res.energy, ora_ew_e) < 1e-10
        for key in ("real", "recip", "self", "bg", "excl", "dipole"):
            assert _rel_err(ew_res.terms[key], float(ora_terms[key])) < 1e-10
        assert _rel_err(ew_res.energy + lj_res.total_energy, ora_total_e) < 1e-10

        max_ew_f = float(np.max(np.abs(ew_res.forces - ora_ew_f)) / np.max(np.abs(ora_ew_f)))
        assert max_ew_f < 1e-10
        assert np.allclose(ew_res.forces, ora_ew_f, rtol=1e-10, atol=1e-10)

        max_lj_f = float(np.max(np.abs(lj_res.forces - ora_lj_f)) / np.max(np.abs(ora_lj_f)))
        assert max_lj_f < 1e-10
        assert np.allclose(lj_res.forces, ora_lj_f, rtol=1e-10, atol=1e-10)

        tot_f = _combine_forces(ew_res.forces, lj_res.forces)
        assert float(np.max(np.abs(tot_f - ora_total_f)) / np.max(np.abs(ora_total_f))) < 1e-10

    if ref.cell_list_valid:
        grid = compute_cell_grid(box_nm, ref.rc_nm)
        assert grid.dims == (3, 3, 3)
        ora_cell = _oracle_lj_cell(ref.config_id, ref.rc_nm)
        assert _rel_err(float(ora_cell["energy"]), ora_lj_e) < 1e-12
        assert np.allclose(np.asarray(ora_cell["forces"], dtype=np.float64), ora_lj_f, rtol=1e-12, atol=1e-10)


@pytest.mark.parametrize("device", ["cuda:0", "cpu"])
@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc_nm:.1f}")
def test_nist_spce_autodiff_f64_matches_oracle(ref: NistSpceRefRow, device: str) -> None:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(ref.config_id)
    alpha = _nist_alpha(box_nm)

    ora_lj = _oracle_lj_naive(ref.config_id, ref.rc_nm)
    ora_ew = _oracle_ewald_sphere(ref.config_id, ref.rc_nm)
    ora_lj_e = float(ora_lj["energy"])
    ora_lj_f = np.asarray(ora_lj["forces"], dtype=np.float64)
    ora_ew_e = float(ora_ew["energy"])
    ora_ew_f = np.asarray(ora_ew["forces"], dtype=np.float64)

    ew_ana = ewald_energy_forces(
        pos_nm,
        charges,
        box_nm,
        alpha,
        ref.rc_nm,
        _SPCE_KMAX,
        exclusions=exclusions,
        coulomb_const=_KE_NIST,
        k_mode="sphere",
        n_sq_max=_SPCE_N_SQ_MAX,
        exc_pbc=True,
        method="auto",
        dtype=np.float64,
        device=device,
    )
    e_ad, f_ad = ewald_forces_autodiff(
        pos_nm,
        charges,
        box_nm,
        alpha,
        ref.rc_nm,
        _SPCE_KMAX,
        exclusions=exclusions,
        coulomb_const=_KE_NIST,
        k_mode="sphere",
        n_sq_max=_SPCE_N_SQ_MAX,
        exc_pbc=True,
        method="auto",
        dtype=np.float64,
        device=device,
    )
    lj_ana = lj_energy_forces(
        pos_nm[0::3],
        box=box_nm,
        epsilon=_SPCE_EPS_KJMOL,
        sigma=_SPCE_SIGMA_NM,
        rc=ref.rc_nm,
        shifted=False,
        method="auto",
        dtype=np.float64,
        device=device,
    )
    lj_ad = lj_forces_autodiff(
        pos_nm[0::3],
        box=box_nm,
        epsilon=_SPCE_EPS_KJMOL,
        sigma=_SPCE_SIGMA_NM,
        rc=ref.rc_nm,
        shifted=False,
        method="auto",
        dtype=np.float64,
        device=device,
    )

    assert _rel_err(e_ad, ora_ew_e) < 1e-10
    assert _rel_err(e_ad, ew_ana.energy) < 1e-10
    assert float(np.max(np.abs(f_ad - ora_ew_f)) / np.max(np.abs(ora_ew_f))) < 1e-10
    assert np.allclose(f_ad, ew_ana.forces, rtol=1e-10, atol=1e-10)

    assert _rel_err(lj_ad.energy, ora_lj_e) < 1e-10
    assert _rel_err(lj_ad.energy, lj_ana.energy) < 1e-10
    assert float(np.max(np.abs(lj_ad.forces - ora_lj_f)) / np.max(np.abs(ora_lj_f))) < 1e-10
    assert np.allclose(lj_ad.forces, lj_ana.forces, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc_nm:.1f}")
def test_nist_spce_warp_f32_matches_oracle(ref: NistSpceRefRow) -> None:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(ref.config_id)
    alpha = _nist_alpha(box_nm)
    pos32 = pos_nm.astype(np.float32)

    # Evaluate f64/oracle ground truth at quantized f32 positions to avoid Config 4 rc=1.0 cutoff flip.
    ora_lj = _oracle_lj_naive(ref.config_id, ref.rc_nm, quantize_f32=True)
    ora_ew = _oracle_ewald_sphere(ref.config_id, ref.rc_nm, quantize_f32=True)
    ora_lj_e = float(ora_lj["energy"])
    ora_lj_lrc = float(ora_lj["lrc"])
    ora_lj_f = np.asarray(ora_lj["forces"], dtype=np.float64)
    ora_ew_e = float(ora_ew["energy"])
    ora_ew_f = np.asarray(ora_ew["forces"], dtype=np.float64)
    ora_tot_f = _combine_forces(ora_ew_f, ora_lj_f)

    methods = ("naive", "cell_list") if ref.cell_list_valid else ("auto",)
    for method in methods:
        lj32 = lj_energy_forces(
            pos32[0::3],
            box=box_nm,
            epsilon=_SPCE_EPS_KJMOL,
            sigma=_SPCE_SIGMA_NM,
            rc=ref.rc_nm,
            shifted=False,
            method=method,
            dtype=np.float32,
            device="cuda:0",
        )
        ew32 = ewald_energy_forces(
            pos32,
            charges,
            box_nm,
            alpha,
            ref.rc_nm,
            _SPCE_KMAX,
            exclusions=exclusions,
            coulomb_const=_KE_NIST,
            k_mode="sphere",
            n_sq_max=_SPCE_N_SQ_MAX,
            exc_pbc=True,
            method=method,
            dtype=np.float32,
            device="cuda:0",
        )

        assert _rel_err(lj32.energy, ora_lj_e) < 1e-5
        assert _rel_err(lj32.lrc, ora_lj_lrc) < 1e-5
        assert _rel_err(ew32.energy, ora_ew_e) < 1e-5

        ew_f64 = ew32.forces.astype(np.float64)
        lj_f64 = lj32.forces.astype(np.float64)
        tot_f64 = _combine_forces(ew_f64, lj_f64)
        assert float(np.max(np.abs(ew_f64 - ora_ew_f)) / np.max(np.abs(ora_ew_f))) < 1e-5
        assert float(np.max(np.abs(lj_f64 - ora_lj_f)) / np.max(np.abs(ora_lj_f))) < 1e-5
        assert float(np.max(np.abs(tot_f64 - ora_tot_f)) / np.max(np.abs(ora_tot_f))) < 1e-5


@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc_nm:.1f}")
def test_nist_spce_openmm_box_ewald_parity(ref: NistSpceRefRow) -> None:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(ref.config_id)
    alpha, kmax = ewald_choose_parameters(box_nm, ref.rc_nm, tol=_OPENMM_TOL)

    e_omm64, f_omm64 = _openmm_box_ewald_spce(ref.config_id, ref.rc_nm, quantize_f32=False)
    ew64 = ewald_energy_forces(
        pos_nm,
        charges,
        box_nm,
        alpha,
        ref.rc_nm,
        kmax,
        exclusions=exclusions,
        coulomb_const=COULOMB_CONST,
        k_mode="box",
        exc_pbc=True,
        method="auto",
        dtype=np.float64,
        device="cuda:0",
    )
    lj64 = lj_energy_forces(
        pos_nm[0::3],
        box=box_nm,
        epsilon=_SPCE_EPS_KJMOL,
        sigma=_SPCE_SIGMA_NM,
        rc=ref.rc_nm,
        shifted=False,
        method="auto",
        dtype=np.float64,
        device="cuda:0",
    )
    e_warp64 = ew64.energy + lj64.energy
    f_warp64 = _combine_forces(ew64.forces, lj64.forces)
    assert _rel_err(e_warp64, e_omm64) < 1e-10
    assert float(np.max(np.abs(f_warp64 - f_omm64)) / np.max(np.abs(f_omm64))) < 1e-10

    pos32 = pos_nm.astype(np.float32)
    e_omm32, f_omm32 = _openmm_box_ewald_spce(ref.config_id, ref.rc_nm, quantize_f32=True)
    ew32 = ewald_energy_forces(
        pos32,
        charges,
        box_nm,
        alpha,
        ref.rc_nm,
        kmax,
        exclusions=exclusions,
        coulomb_const=COULOMB_CONST,
        k_mode="box",
        exc_pbc=True,
        method="auto",
        dtype=np.float32,
        device="cuda:0",
    )
    lj32 = lj_energy_forces(
        pos32[0::3],
        box=box_nm,
        epsilon=_SPCE_EPS_KJMOL,
        sigma=_SPCE_SIGMA_NM,
        rc=ref.rc_nm,
        shifted=False,
        method="auto",
        dtype=np.float32,
        device="cuda:0",
    )
    e_warp32 = ew32.energy + lj32.energy
    f_warp32 = _combine_forces(ew32.forces.astype(np.float64), lj32.forces.astype(np.float64))
    assert _rel_err(e_warp32, e_omm32) < 1e-5
    assert float(np.max(np.abs(f_warp32 - f_omm32)) / np.max(np.abs(f_omm32))) < 1e-5


@pytest.mark.parametrize(
    "ref",
    [r for r in _NIST_TABLE if not r.cell_list_valid],
    ids=lambda r: f"cfg{r.config_id}_rc{r.rc_nm:.1f}",
)
def test_nist_spce_invalid_cell_list_rejected(ref: NistSpceRefRow) -> None:
    box_nm, pos_nm, charges, exclusions = _load_nist_spce(ref.config_id)
    alpha = _nist_alpha(box_nm)

    with pytest.raises(ValueError, match="M_k >= 3"):
        compute_cell_grid(box_nm, ref.rc_nm)
    with pytest.raises(ValueError, match="M_k >= 3"):
        ewald_energy_forces(
            pos_nm,
            charges,
            box_nm,
            alpha,
            ref.rc_nm,
            _SPCE_KMAX,
            exclusions=exclusions,
            coulomb_const=_KE_NIST,
            k_mode="sphere",
            n_sq_max=_SPCE_N_SQ_MAX,
            exc_pbc=True,
            method="cell_list",
            dtype=np.float64,
            device="cuda:0",
        )
    with pytest.raises(ValueError, match="M_k >= 3"):
        lj_energy_forces(
            pos_nm[0::3],
            box=box_nm,
            epsilon=_SPCE_EPS_KJMOL,
            sigma=_SPCE_SIGMA_NM,
            rc=ref.rc_nm,
            shifted=False,
            method="cell_list",
            dtype=np.float64,
            device="cuda:0",
        )
