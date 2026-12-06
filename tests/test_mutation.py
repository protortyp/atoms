"""Tests verifying semantic mutation suite coverage and zero source tampering (F10e)."""

from __future__ import annotations

import hashlib
from pathlib import Path

from benchmarks.bench_mutation import MUTANTS, run_mutation_suite, validate_mutant_specs

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ATOMS_DIR = REPO_ROOT / "src" / "atoms"


def _src_sha256_snapshot() -> dict[str, str]:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(SRC_ATOMS_DIR.glob("*.py"))
    }


def test_mutant_specs_unique_and_valid_ast() -> None:
    assert len(MUTANTS) == 34
    modules = {m.module_file for m in MUTANTS}
    assert modules == {
        "pbc.py",
        "neighbor_list.py",
        "lj.py",
        "integrator.py",
        "forcefield.py",
        "ewald.py",
        "spme.py",
        "oracle.py",
    }
    validate_mutant_specs(SRC_ATOMS_DIR)


def test_mutation_suite_kills_all_34_mutants_without_modifying_source() -> None:
    before = _src_sha256_snapshot()
    summary = run_mutation_suite(workers=4)
    after = _src_sha256_snapshot()

    assert after == before
    assert summary.baseline_passed is True
    assert summary.total == 34
    assert summary.killed == 34, [r for r in summary.results if not r.killed]
    assert summary.survived == 0
    assert summary.kill_rate == 1.0
    assert all(
        r.killed and not r.timed_out and r.returncode == 1
        for r in summary.results
    )
