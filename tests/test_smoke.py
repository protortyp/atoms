"""Bootstrap smoke tests for NVIDIA Warp CUDA, OpenMM, and Lean 4 oracle."""

import openmm
import warp as wp

from atoms.oracle import oracle_ping, oracle_version


def test_warp_cuda_available() -> None:
    wp.init()
    assert wp.is_cuda_available()
    assert len(wp.get_cuda_devices()) >= 1


def test_openmm_available() -> None:
    assert openmm.__version__


def test_lean_oracle_bridge() -> None:
    assert oracle_version() == "atoms-oracle 0.1.0"
    payload = oracle_ping()
    assert payload["status"] == "ok"
    assert payload["oracle"] == "atoms-oracle"
