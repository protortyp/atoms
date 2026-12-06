"""Shared provenance metadata collector for benchmark result JSON logs."""

from __future__ import annotations

import datetime
import platform
import subprocess
from pathlib import Path
from typing import Any

import openmm
import warp as wp

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _run_short(cmd: list[str]) -> str:
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(_REPO_ROOT),
            text=True,
            capture_output=True,
            timeout=5.0,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def collect_provenance(device: str = "cuda:0") -> dict[str, Any]:
    """Return software, hardware, and git provenance for reproducible benchmark logs."""
    wp.init()
    dev_name = wp.get_device(device).name if device else "cpu"
    driver = _run_short(
        ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
    ).splitlines()
    return {
        "git_sha": _run_short(["git", "rev-parse", "HEAD"]),
        "git_branch": _run_short(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "timestamp_utc": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python_version": platform.python_version(),
        "warp_version": getattr(wp, "__version__", ""),
        "openmm_version": getattr(openmm, "__version__", ""),
        "device_name": dev_name,
        "cuda_driver_version": driver[0].strip() if driver else "",
    }
