"""Validation suite against all 4 official NIST SRSW Lennard-Jones configurations."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import pytest

from atoms.lj import lj_energy_forces, lj_forces_autodiff
from atoms.oracle import lj_cell_eval, lj_eval
from atoms.pbc import compute_cell_grid

_DATA_DIR = Path(__file__).resolve().parent / "data" / "nist_lj"


@dataclass(frozen=True)
class NistConfigSpec:
    config_id: int
    filename: str
    n_atoms: int
    box: tuple[float, float, float]
    sha256: str


@dataclass(frozen=True)
class NistRefRow:
    config_id: int
    rc: float
    u_pair_str: str
    u_lrc_str: str
    cell_list_valid: bool


_CONFIG_SPECS: tuple[NistConfigSpec, ...] = (
    NistConfigSpec(
        config_id=1,
        filename="lj_sample_config_periodic1.txt",
        n_atoms=800,
        box=(10.0, 10.0, 10.0),
        sha256="6fa4bf9d4cb84c07d4766e4c1143c5fdf0c560c47a695336c6d06b19e425d295",
    ),
    NistConfigSpec(
        config_id=2,
        filename="lj_sample_config_periodic2.txt",
        n_atoms=200,
        box=(8.0, 8.0, 8.0),
        sha256="d6714977c486280577f2fe69fdfd52188b47a1bdace653edf47ad44b29f37c9a",
    ),
    NistConfigSpec(
        config_id=3,
        filename="lj_sample_config_periodic3.txt",
        n_atoms=400,
        box=(10.0, 10.0, 10.0),
        sha256="c8e13fef51b21cea5f958ae911c0f45fe3f7ef4f92578d68569258bbb29113ec",
    ),
    NistConfigSpec(
        config_id=4,
        filename="lj_sample_config_periodic4.txt",
        n_atoms=30,
        box=(8.0, 8.0, 8.0),
        sha256="aa823314ac4abf597cbe9faf9b9caab267a78ddab1433779a6d7da72f59e1883",
    ),
)

_METADATA_SHA256 = "9eb104d5fa749c84f70d19e7625bcde260426c2ace9424cc393ca34e8853e2c8"

# Published NIST SRSW 5-significant-figure pair + LRC values (sigma=1, epsilon=1, unshifted).
_NIST_TABLE: tuple[NistRefRow, ...] = (
    NistRefRow(1, 3.0, "-4.3515E+03", "-1.9849E+02", True),
    NistRefRow(1, 4.0, "-4.4675E+03", "-8.3769E+01", False),
    NistRefRow(2, 3.0, "-6.9000E+02", "-2.4230E+01", False),
    NistRefRow(2, 4.0, "-7.0460E+02", "-1.0226E+01", False),
    NistRefRow(3, 3.0, "-1.1467E+03", "-4.9622E+01", True),
    NistRefRow(3, 4.0, "-1.1754E+03", "-2.0942E+01", False),
    NistRefRow(4, 3.0, "-1.6790E+01", "-5.4517E-01", False),
    NistRefRow(4, 4.0, "-1.7060E+01", "-2.3008E-01", False),
)

_SPEC_BY_ID = {spec.config_id: spec for spec in _CONFIG_SPECS}


@cache
def _load_nist_config(config_id: int) -> tuple[list[float], np.ndarray]:
    spec = _SPEC_BY_ID[config_id]
    lines = (_DATA_DIR / spec.filename).read_text(encoding="utf-8").splitlines()
    box = [float(x) for x in lines[0].split()]
    n_atoms = int(lines[1].strip())
    assert len(box) == 3
    assert n_atoms == spec.n_atoms
    assert len(lines) == n_atoms + 2

    coords = np.empty((n_atoms, 3), dtype=np.float64)
    for idx, line in enumerate(lines[2:], start=1):
        parts = line.split()
        assert len(parts) == 4
        assert int(parts[0]) == idx
        coords[idx - 1] = (float(parts[1]), float(parts[2]), float(parts[3]))
    return box, coords


@cache
def _oracle_naive(config_id: int, rc: float) -> dict[str, object]:
    box, pos = _load_nist_config(config_id)
    return lj_eval(pos.tolist(), box=box, epsilon=1.0, sigma=1.0, rc=rc, shifted=False)


@cache
def _oracle_cell(config_id: int, rc: float) -> dict[str, object]:
    box, pos = _load_nist_config(config_id)
    return lj_cell_eval(pos.tolist(), box=box, epsilon=1.0, sigma=1.0, rc=rc, shifted=False)


def test_nist_data_integrity() -> None:
    readme_path = _DATA_DIR / "metadata.README"
    assert readme_path.is_file()
    assert hashlib.sha256(readme_path.read_bytes()).hexdigest() == _METADATA_SHA256

    for spec in _CONFIG_SPECS:
        path = _DATA_DIR / spec.filename
        assert path.is_file()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == spec.sha256
        box, coords = _load_nist_config(spec.config_id)
        assert tuple(box) == spec.box
        assert coords.shape == (spec.n_atoms, 3)
        assert np.all(np.isfinite(coords))


@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc:.0f}")
def test_nist_published_5_sig_fig_parity(ref: NistRefRow) -> None:
    box, pos = _load_nist_config(ref.config_id)
    oracle = _oracle_naive(ref.config_id, ref.rc)
    warp_f64 = lj_energy_forces(
        pos,
        box=box,
        epsilon=1.0,
        sigma=1.0,
        rc=ref.rc,
        shifted=False,
        method="naive",
        dtype=np.float64,
        device="cuda:0",
    )

    for energy_val, lrc_val in (
        (float(oracle["energy"]), float(oracle["lrc"])),
        (warp_f64.energy, warp_f64.lrc),
    ):
        assert f"{energy_val:.4E}" == ref.u_pair_str
        assert f"{lrc_val:.4E}" == ref.u_lrc_str
        assert energy_val == pytest.approx(float(ref.u_pair_str), rel=1e-4, abs=0.0)
        assert lrc_val == pytest.approx(float(ref.u_lrc_str), rel=1e-4, abs=0.0)


@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc:.0f}")
def test_nist_warp_f64_matches_oracle_naive(ref: NistRefRow) -> None:
    box, pos = _load_nist_config(ref.config_id)
    oracle = _oracle_naive(ref.config_id, ref.rc)
    warp_res = lj_energy_forces(
        pos,
        box=box,
        epsilon=1.0,
        sigma=1.0,
        rc=ref.rc,
        shifted=False,
        method="naive",
        dtype=np.float64,
        device="cuda:0",
    )

    oracle_e = float(oracle["energy"])
    oracle_lrc = float(oracle["lrc"])
    oracle_f = np.asarray(oracle["forces"], dtype=np.float64)

    assert abs(warp_res.energy - oracle_e) < 1e-10
    assert warp_res.energy == pytest.approx(oracle_e, rel=1e-12, abs=0.0)
    assert warp_res.lrc == pytest.approx(oracle_lrc, abs=1e-13, rel=0.0)
    assert abs(warp_res.total_energy - (oracle_e + oracle_lrc)) < 1e-10
    assert warp_res.total_energy == pytest.approx(oracle_e + oracle_lrc, rel=1e-12, abs=0.0)
    assert np.allclose(warp_res.forces, oracle_f, atol=1e-10, rtol=1e-12)


@pytest.mark.parametrize("config_id", [1, 3])
def test_nist_warp_f64_matches_oracle_cell_list(config_id: int) -> None:
    rc = 3.0
    box, pos = _load_nist_config(config_id)
    grid = compute_cell_grid(box, rc)
    assert grid.dims == (3, 3, 3)

    oracle_naive = _oracle_naive(config_id, rc)
    oracle_cell = _oracle_cell(config_id, rc)
    warp_cell = lj_energy_forces(
        pos,
        box=box,
        epsilon=1.0,
        sigma=1.0,
        rc=rc,
        shifted=False,
        method="cell_list",
        dtype=np.float64,
        device="cuda:0",
    )

    for ref in (oracle_naive, oracle_cell):
        ref_e = float(ref["energy"])
        ref_lrc = float(ref["lrc"])
        ref_f = np.asarray(ref["forces"], dtype=np.float64)
        assert abs(warp_cell.energy - ref_e) < 1e-10
        assert warp_cell.energy == pytest.approx(ref_e, rel=1e-12, abs=0.0)
        assert warp_cell.lrc == pytest.approx(ref_lrc, abs=1e-13, rel=0.0)
        assert abs(warp_cell.total_energy - (ref_e + ref_lrc)) < 1e-10
        assert np.allclose(warp_cell.forces, ref_f, atol=1e-10, rtol=1e-12)


@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc:.0f}")
def test_nist_warp_f32_matches_oracle(ref: NistRefRow) -> None:
    box, pos = _load_nist_config(ref.config_id)
    oracle = _oracle_naive(ref.config_id, ref.rc)
    oracle_e = float(oracle["energy"])
    oracle_f = np.asarray(oracle["forces"], dtype=np.float64)

    methods = ("naive", "cell_list") if ref.cell_list_valid else ("naive",)
    for method in methods:
        warp_f32 = lj_energy_forces(
            pos,
            box=box,
            epsilon=1.0,
            sigma=1.0,
            rc=ref.rc,
            shifted=False,
            method=method,
            dtype=np.float32,
            device="cuda:0",
        )
        assert warp_f32.energy == pytest.approx(oracle_e, rel=1e-5, abs=0.0)
        assert warp_f32.lrc == pytest.approx(float(oracle["lrc"]), abs=1e-13, rel=0.0)
        max_f_rel = float(np.max(np.abs(warp_f32.forces - oracle_f)) / np.max(np.abs(oracle_f)))
        assert max_f_rel < 1e-5


@pytest.mark.parametrize("ref", _NIST_TABLE, ids=lambda r: f"cfg{r.config_id}_rc{r.rc:.0f}")
def test_nist_autodiff_f64_matches_oracle(ref: NistRefRow) -> None:
    box, pos = _load_nist_config(ref.config_id)
    oracle = _oracle_naive(ref.config_id, ref.rc)
    oracle_e = float(oracle["energy"])
    oracle_f = np.asarray(oracle["forces"], dtype=np.float64)

    methods = ("naive", "cell_list") if ref.cell_list_valid else ("naive",)
    for method in methods:
        ad = lj_forces_autodiff(
            pos,
            box=box,
            epsilon=1.0,
            sigma=1.0,
            rc=ref.rc,
            shifted=False,
            method=method,
            dtype=np.float64,
            device="cuda:0",
        )
        assert abs(ad.energy - oracle_e) < 1e-10
        assert np.allclose(ad.forces, oracle_f, atol=1e-10, rtol=0.0)


@pytest.mark.parametrize(
    "ref",
    [r for r in _NIST_TABLE if not r.cell_list_valid],
    ids=lambda r: f"cfg{r.config_id}_rc{r.rc:.0f}",
)
def test_nist_invalid_cell_list_rejected(ref: NistRefRow) -> None:
    box, pos = _load_nist_config(ref.config_id)
    with pytest.raises(ValueError, match="M_k >= 3"):
        compute_cell_grid(box, ref.rc)
    with pytest.raises(ValueError, match="M_k >= 3"):
        lj_energy_forces(
            pos,
            box=box,
            epsilon=1.0,
            sigma=1.0,
            rc=ref.rc,
            shifted=False,
            method="cell_list",
            dtype=np.float64,
            device="cuda:0",
        )
