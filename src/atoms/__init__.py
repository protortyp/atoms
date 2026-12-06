"""Formally verified molecular dynamics with Lean 4 and NVIDIA Warp.

High-level SDK:
    Systems:      ``LJSystem``, ``WaterSystem``, ``MolecularSystem``
    Integrators:  ``VerletIntegrator``, ``LangevinIntegrator``
    Engine:       ``Simulation`` (GPU-resident stepping, minimization, autodiff, checkpoints)
    Reporters:    ``StateLogger``, ``TrajectoryReporter``, ``CallbackReporter``
    Certificates: ``certify_neighbor_list``, ``certify_ewald``, ``certify_lj_force``,
                  ``Simulation.certify()``

Low-level APIs:
    ``verlet_step``, ``choose_ewald_params``, ``lj_eval``, ``lj_fp_bound``, and other
    oracle helpers invoke the Lean 4 ``atoms-oracle`` binary, whereas ``verlet_step_warp``,
    ``choose_ewald_params_warp``, and ``*_wp`` functions run directly in NVIDIA Warp.

Set ``ATOMS_VERBOSE=1`` before importing ``atoms`` to keep NVIDIA Warp info logging enabled.
"""

import os as _os
from importlib import metadata as _importlib_metadata

import warp as _wp

# Silence NVIDIA Warp startup/module-load INFO banners by default unless ATOMS_VERBOSE is set,
# without overriding a custom log level already configured by the user.
if _os.environ.get("ATOMS_VERBOSE", "").strip().lower() not in ("1", "true", "yes"):
    if hasattr(_wp.config, "log_level"):
        if getattr(_wp.config, "log_level", None) == getattr(_wp, "LOG_INFO", 20):
            _wp.config.log_level = getattr(_wp, "LOG_WARNING", 30)
    elif hasattr(_wp.config, "quiet"):
        _wp.config.quiet = True

from atoms.ewald import (
    CertifiedEwaldParams,
    EwaldBuffers,
    EwaldParams,
    EwaldResult,
    ewald_choose_parameters,
    ewald_energy_forces,
    ewald_energy_forces_wp,
    ewald_energy_wp,
    ewald_forces_autodiff,
)
from atoms.ewald import (
    choose_ewald_params as choose_ewald_params_warp,
)
from atoms.forcefield import (
    COULOMB_CONST,
    DEFAULT_COULOMB14_SCALE,
    DEFAULT_LJ14_SCALE,
    AmberBuffers,
    AmberResult,
    AmberSystem,
    BatchedAmberResult,
    amber_batch_energy_forces,
    amber_batch_forces_autodiff,
    amber_energy_forces,
    amber_energy_forces_wp,
    amber_energy_wp,
    amber_forces_autodiff,
)
from atoms.integrator import (
    VerletBuffers,
    VerletResult,
    verlet_step1_wp,
    verlet_step2_wp,
    verlet_step_wp,
)
from atoms.integrator import (
    verlet_step as verlet_step_warp,
)
from atoms.lj import (
    LJBuffers,
    LJResult,
    lj_energy_forces,
    lj_energy_forces_wp,
    lj_forces_autodiff,
    lj_lrc,
)
from atoms.neighbor_list import (
    VerletNeighborBuffers,
    VerletNeighborList,
    build_verlet_neighbor_list_wp,
    certified_delta_round,
    check_verlet_displacement_wp,
    ensure_verlet_neighbor_list_wp,
)
from atoms.oracle import (
    OracleError,
    amber_eval,
    choose_ewald_params,
    ewald_eval,
    lj_cell_eval,
    lj_eval,
    lj_fp_bound,
    lj_verlet_eval,
    oracle_ping,
    oracle_spme,
    oracle_version,
    verlet_neighbors,
    verlet_step,
)
from atoms.pbc import (
    CellGrid,
    CellListBuffers,
    PeriodicCellList,
    build_cell_list_wp,
    compute_cell_grid,
    min_image_displacements,
    wrap_positions,
)
from atoms.sdk import (
    KB_KJ_MOL_K,
    KJ_MOL_NM3_TO_BAR,
    CallbackReporter,
    CertificateReport,
    EwaldCertificate,
    LangevinIntegrator,
    LJForceErrorCertificate,
    LJSystem,
    MolecularSystem,
    NeighborListCertificate,
    Reporter,
    Simulation,
    SimulationState,
    StateLogger,
    Trajectory,
    TrajectoryReporter,
    VerletIntegrator,
    WaterSystem,
    certify_ewald,
    certify_lj_force,
    certify_neighbor_list,
    load_trajectory,
    read_pdb_trajectory,
    read_pdb_water,
    read_xyz,
    unwrap_water_molecules,
    write_pdb,
    write_xyz,
)
from atoms.spme import (
    CuFFTError,
    CuFFTPlan3D,
    SPMEBuffers,
    SPMEContext,
    SPMEParams,
    SPMEResult,
    SPMEWaterStepper,
    choose_spme_grid,
    spme_choose_parameters,
    spme_energy_forces,
    spme_energy_forces_wp,
    spme_energy_wp,
    spme_eval,
    spme_forces_autodiff,
)

__all__ = [  # noqa: RUF022
    "AmberBuffers",
    "AmberResult",
    "AmberSystem",
    "BatchedAmberResult",
    "COULOMB_CONST",
    "CallbackReporter",
    "CellGrid",
    "CellListBuffers",
    "CertificateReport",
    "CertifiedEwaldParams",
    "CuFFTError",
    "CuFFTPlan3D",
    "DEFAULT_COULOMB14_SCALE",
    "DEFAULT_LJ14_SCALE",
    "EwaldBuffers",
    "EwaldCertificate",
    "EwaldParams",
    "EwaldResult",
    "KB_KJ_MOL_K",
    "KJ_MOL_NM3_TO_BAR",
    "LJBuffers",
    "LJForceErrorCertificate",
    "LJResult",
    "LJSystem",
    "LangevinIntegrator",
    "MolecularSystem",
    "NeighborListCertificate",
    "OracleError",
    "PeriodicCellList",
    "Reporter",
    "SPMEBuffers",
    "SPMEContext",
    "SPMEParams",
    "SPMEResult",
    "SPMEWaterStepper",
    "Simulation",
    "SimulationState",
    "StateLogger",
    "Trajectory",
    "TrajectoryReporter",
    "VerletBuffers",
    "VerletIntegrator",
    "VerletNeighborBuffers",
    "VerletNeighborList",
    "VerletResult",
    "WaterSystem",
    "amber_batch_energy_forces",
    "amber_batch_forces_autodiff",
    "amber_energy_forces",
    "amber_energy_forces_wp",
    "amber_energy_wp",
    "amber_eval",
    "amber_forces_autodiff",
    "build_cell_list_wp",
    "build_verlet_neighbor_list_wp",
    "certified_delta_round",
    "certify_ewald",
    "certify_lj_force",
    "certify_neighbor_list",
    "check_verlet_displacement_wp",
    "choose_ewald_params",
    "choose_ewald_params_warp",
    "choose_spme_grid",
    "compute_cell_grid",
    "ensure_verlet_neighbor_list_wp",
    "ewald_choose_parameters",
    "ewald_energy_forces",
    "ewald_energy_forces_wp",
    "ewald_energy_wp",
    "ewald_eval",
    "ewald_forces_autodiff",
    "lj_cell_eval",
    "lj_energy_forces",
    "lj_energy_forces_wp",
    "lj_eval",
    "lj_forces_autodiff",
    "lj_fp_bound",
    "lj_lrc",
    "lj_verlet_eval",
    "load_trajectory",
    "min_image_displacements",
    "oracle_ping",
    "oracle_spme",
    "oracle_version",
    "read_pdb_trajectory",
    "read_pdb_water",
    "read_xyz",
    "spme_choose_parameters",
    "spme_energy_forces",
    "spme_energy_forces_wp",
    "spme_energy_wp",
    "spme_eval",
    "spme_forces_autodiff",
    "unwrap_water_molecules",
    "verlet_neighbors",
    "verlet_step",
    "verlet_step1_wp",
    "verlet_step2_wp",
    "verlet_step_warp",
    "verlet_step_wp",
    "wrap_positions",
    "write_pdb",
    "write_xyz",
]
def _resolve_version() -> str:
    for dist_name in ("atoms-md", "atoms"):
        try:
            return _importlib_metadata.version(dist_name)
        except _importlib_metadata.PackageNotFoundError:
            continue
    return "1.0.1"


__version__ = _resolve_version()
