"""Adversarial differential fuzzing package for cross-engine MD verification."""

from __future__ import annotations

from tests.fuzz.generators import FAMILIES, generate_case
from tests.fuzz.harnesses import opencl_available, probe_external_engines
from tests.fuzz.schema import (
    CampaignStats,
    Discrepancy,
    EngineResult,
    FuzzCase,
    ShrinkResult,
)
from tests.fuzz.shrinker import shrink_case

__all__ = [
    "FAMILIES",
    "CampaignStats",
    "Discrepancy",
    "EngineResult",
    "FuzzCase",
    "ShrinkResult",
    "generate_case",
    "opencl_available",
    "probe_external_engines",
    "shrink_case",
]
