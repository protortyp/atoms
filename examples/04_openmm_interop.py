"""Load an OpenMM System directly into `atoms`, verify parity, and run NVE."""

from __future__ import annotations

import numpy as np
import openmm
from openmm import app, unit

import atoms


def main() -> None:
    # Build a 2-water system in OpenMM
    top = app.Topology()
    chain = top.addChain()
    for _ in range(2):
        res = top.addResidue("HOH", chain)
        o = top.addAtom("O", app.element.oxygen, res)
        h1 = top.addAtom("H1", app.element.hydrogen, res)
        h2 = top.addAtom("H2", app.element.hydrogen, res)
        top.addBond(o, h1)
        top.addBond(o, h2)

    ff = app.ForceField("amber14/spce.xml")
    omm_sys = ff.createSystem(
        top,
        nonbondedMethod=app.NoCutoff,
        constraints=None,
        rigidWater=False,
        removeCMMotion=False,
    )
    positions = np.array(
        [
            [0.00, 0.00, 0.00],
            [0.10, 0.00, 0.00],
            [-0.033, 0.094, 0.00],
            [0.35, 0.05, 0.00],
            [0.45, 0.05, 0.00],
            [0.317, 0.144, 0.00],
        ],
        dtype=np.float64,
    )

    # OpenMM reference evaluation
    ctx = openmm.Context(
        omm_sys,
        openmm.VerletIntegrator(0.001 * unit.picosecond),
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(positions * unit.nanometer)
    omm_state = ctx.getState(getEnergy=True, getForces=True)
    e_omm = omm_state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_omm = omm_state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    # Convert to atoms.MolecularSystem in 1 line
    sys_atoms = atoms.MolecularSystem.from_openmm(omm_sys, positions, topology=top)
    with atoms.Simulation(
        sys_atoms, atoms.VerletIntegrator(dt=0.0005), precision="float64", device="cuda:0"
    ) as sim:
        e_atoms, f_atoms = sim.energy_and_forces()
        print(f"|E_atoms - E_openmm| = {abs(e_atoms - e_omm):.2e} kJ/mol")
        print(f"max |F_atoms - F_openmm| = {np.max(np.abs(f_atoms - f_omm)):.2e} kJ/(mol*nm)")

        sim.set_velocities_to_temperature(300.0, seed=0)
        sim.step(1000, reporters=[atoms.StateLogger(interval=250)])


if __name__ == "__main__":
    main()
