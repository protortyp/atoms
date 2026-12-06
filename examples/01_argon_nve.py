"""Liquid Argon NVE simulation with certified Verlet neighbor lists."""

from __future__ import annotations

import atoms


def main() -> None:
    system = atoms.LJSystem.argon(n_side=6)  # 864 atoms, FCC liquid density
    integrator = atoms.VerletIntegrator(dt=0.002)

    with atoms.Simulation(system, integrator, precision="float32", device="cuda:0") as sim:
        min_info = sim.minimize(max_iter=100)
        print(f"Minimized in {min_info['iterations']} steps (U = {min_info['final_energy']:.2f} kJ/mol)")

        sim.set_velocities_to_temperature(94.4, seed=42)
        sim.step(2000, reporters=[atoms.StateLogger(interval=500)])

        print("\n" + sim.certify().summary())
        diag = sim.diagnostics()
        print(f"\nThroughput: {diag['ns_per_day']:.1f} ns/day, rebuilds={diag['rebuild_count']}")


if __name__ == "__main__":
    main()
