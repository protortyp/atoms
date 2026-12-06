"""Alanine dipeptide (AMBER ff14SB) Langevin NVT + reverse-mode autodiff check."""

from __future__ import annotations

import numpy as np

import atoms


def main() -> None:
    ala2 = atoms.MolecularSystem.alanine_dipeptide()
    integrator = atoms.LangevinIntegrator(dt=0.001, temperature=300.0, friction=1.0, seed=123)

    with atoms.Simulation(ala2, integrator, precision="float64", device="cuda:0") as sim:
        _, f_ana = sim.energy_and_forces()
        f_ad = sim.forces_autodiff()
        print(f"Max |F_ana - F_autodiff| = {np.max(np.abs(f_ana - f_ad)):.2e} kJ/(mol*nm)")

        sim.set_velocities_to_temperature(300.0, seed=123)
        sim.step(2000, reporters=[atoms.StateLogger(interval=500)])


if __name__ == "__main__":
    main()
