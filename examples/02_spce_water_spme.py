"""Periodic flexible SPC/E liquid water: minimize -> NVT equilibration -> NVE production."""

from __future__ import annotations

import atoms


def main() -> None:
    water = atoms.WaterSystem.spce(n_side=8, density_g_cm3=0.997, seed=0)  # 512 waters (1,536 atoms)
    nvt = atoms.LangevinIntegrator(dt=0.0005, temperature=300.0, friction=2.0, seed=7)

    with atoms.Simulation(water, nvt, precision="float32", device="cuda:0") as sim:
        min_info = sim.minimize(max_iter=100, tol=50.0)
        print(
            f"Minimized in {min_info['iterations']} steps "
            f"(U: {min_info['initial_energy']:.1f} -> {min_info['final_energy']:.1f} kJ/mol, "
            f"oh_overflow={sim.diagnostics()['oh_overflow']})"
        )

        # Stage 1: NVT thermalization at 300 K (flexible SPC/E recommends dt <= 0.0005 ps).
        sim.set_velocities_to_temperature(300.0, seed=7)
        print("\n--- NVT equilibration (300 K) ---")
        sim.step(2000, reporters=[atoms.StateLogger(interval=500)])

        # Stage 2: GPU-resident handoff to symplectic NVE production.
        sim.set_integrator(atoms.VerletIntegrator(dt=0.0005), reset_clock=True)
        traj = atoms.TrajectoryReporter(interval=500, include_potential=False)
        print("\n--- NVE production ---")
        sim.step(2000, reporters=[atoms.StateLogger(interval=500), traj])

        diag = sim.diagnostics()
        print(
            f"\nCollected {len(traj.positions)} frames | "
            f"kernel={diag['ns_per_day']:.1f} ns/day | "
            f"wall={diag['wall_ns_per_day']:.1f} ns/day | "
            f"rebuilds={diag['rebuild_count']} | oh_overflow={diag['oh_overflow']}"
        )
        print("\n" + sim.certify().summary())


if __name__ == "__main__":
    main()
