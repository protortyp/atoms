"""RTX 3090 f32 batched alanine dipeptide (AMBER ff14SB) throughput benchmark."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import redirect_stdout
from dataclasses import asdict, dataclass

import numpy as np
import openmm
import warp as wp
from openmm import app, unit

from atoms.forcefield import (
    AmberBuffers,
    AmberSystem,
    amber_batch_energy_forces,
    amber_energy_forces_wp,
)
from atoms.integrator import verlet_step1_wp, verlet_step2_wp

ALA2_DT_PS = 0.002  # 2 fs
ALA2_TEMP_K = 300.0
ALA2_FORCEFIELD = "amber14/protein.ff14SB.xml"
KB_KJ_MOL_K = 8.31446261815324e-3


@dataclass(frozen=True)
class AmberBenchmarkResult:
    """Measured GPU throughput and NVE conservation for batched alanine dipeptide."""

    n_replicas: int
    atoms_per_replica: int
    n_atoms: int
    n_bonds: int
    n_angles: int
    n_dihedrals: int
    n_pairs14: int
    forcefield: str
    box_nm: tuple[float, float, float] | None
    dt_ps: float
    temp_k: float
    compute_energy: bool
    compute_terms: bool
    cuda_graph: bool
    warmup_steps: int
    measured_steps: int
    elapsed_s: float
    steps_per_s: float
    ns_per_day: float
    ms_per_step: float
    mempool_mib: float
    mempool_delta_bytes: int
    e0_kj_mol: float
    efinal_kj_mol: float
    rel_energy_drift: float
    temp_initial_k: float
    temp_final_k: float
    all_finite: bool
    device_name: str


def _build_ala2_topology() -> tuple[app.Topology, openmm.System, AmberSystem, np.ndarray]:
    """Construct ACE-ALA-NME (22 atoms) with amber14/protein.ff14SB.xml in vacuum."""
    top = app.Topology()
    chain = top.addChain()
    ace = top.addResidue("ACE", chain)
    ala = top.addResidue("ALA", chain)
    nme = top.addResidue("NME", chain)

    elem_c = app.Element.getBySymbol("C")
    elem_h = app.Element.getBySymbol("H")
    elem_o = app.Element.getBySymbol("O")
    elem_n = app.Element.getBySymbol("N")

    atoms_map: dict[tuple[str, str], app.Atom] = {}
    for res_name, res_obj, specs in (
        (
            "ACE",
            ace,
            [
                ("CH3", elem_c),
                ("HH31", elem_h),
                ("HH32", elem_h),
                ("HH33", elem_h),
                ("C", elem_c),
                ("O", elem_o),
            ],
        ),
        (
            "ALA",
            ala,
            [
                ("N", elem_n),
                ("H", elem_h),
                ("CA", elem_c),
                ("HA", elem_h),
                ("CB", elem_c),
                ("HB1", elem_h),
                ("HB2", elem_h),
                ("HB3", elem_h),
                ("C", elem_c),
                ("O", elem_o),
            ],
        ),
        (
            "NME",
            nme,
            [
                ("N", elem_n),
                ("H", elem_h),
                ("C", elem_c),
                ("H1", elem_h),
                ("H2", elem_h),
                ("H3", elem_h),
            ],
        ),
    ):
        for name, elem in specs:
            atoms_map[(res_name, name)] = top.addAtom(name, elem, res_obj)

    bond_pairs = [
        (("ACE", "CH3"), ("ACE", "HH31")),
        (("ACE", "CH3"), ("ACE", "HH32")),
        (("ACE", "CH3"), ("ACE", "HH33")),
        (("ACE", "CH3"), ("ACE", "C")),
        (("ACE", "C"), ("ACE", "O")),
        (("ACE", "C"), ("ALA", "N")),
        (("ALA", "N"), ("ALA", "H")),
        (("ALA", "N"), ("ALA", "CA")),
        (("ALA", "CA"), ("ALA", "HA")),
        (("ALA", "CA"), ("ALA", "CB")),
        (("ALA", "CB"), ("ALA", "HB1")),
        (("ALA", "CB"), ("ALA", "HB2")),
        (("ALA", "CB"), ("ALA", "HB3")),
        (("ALA", "CA"), ("ALA", "C")),
        (("ALA", "C"), ("ALA", "O")),
        (("ALA", "C"), ("NME", "N")),
        (("NME", "N"), ("NME", "H")),
        (("NME", "N"), ("NME", "C")),
        (("NME", "C"), ("NME", "H1")),
        (("NME", "C"), ("NME", "H2")),
        (("NME", "C"), ("NME", "H3")),
    ]
    for a, b in bond_pairs:
        top.addBond(atoms_map[a], atoms_map[b])

    ff = app.ForceField(ALA2_FORCEFIELD)
    omm_sys = ff.createSystem(top, nonbondedMethod=app.NoCutoff, removeCMMotion=False)

    n_atoms = omm_sys.getNumParticles()
    masses = np.array(
        [omm_sys.getParticleMass(i).value_in_unit(unit.dalton) for i in range(n_atoms)],
        dtype=np.float64,
    )

    bonds: list[tuple[int, int, float, float]] = []
    angles: list[tuple[int, int, int, float, float]] = []
    dihedrals: list[tuple[int, int, int, int, int, float, float]] = []
    charges: list[float] = []
    sigmas: list[float] = []
    epsilons: list[float] = []
    exclusions: list[tuple[int, int]] = []
    pairs14: list[tuple[int, int]] = []

    for f_idx in range(omm_sys.getNumForces()):
        force = omm_sys.getForce(f_idx)
        if isinstance(force, openmm.HarmonicBondForce):
            for idx in range(force.getNumBonds()):
                i, j, r0, k = force.getBondParameters(idx)
                bonds.append(
                    (
                        i,
                        j,
                        r0.value_in_unit(unit.nanometer),
                        k.value_in_unit(unit.kilojoule_per_mole / unit.nanometer**2),
                    )
                )
        elif isinstance(force, openmm.HarmonicAngleForce):
            for idx in range(force.getNumAngles()):
                i, j, k, t0, kt = force.getAngleParameters(idx)
                angles.append(
                    (
                        i,
                        j,
                        k,
                        t0.value_in_unit(unit.radian),
                        kt.value_in_unit(unit.kilojoule_per_mole / unit.radian**2),
                    )
                )
        elif isinstance(force, openmm.PeriodicTorsionForce):
            for idx in range(force.getNumTorsions()):
                i, j, k, l_idx, mult, ph, kp = force.getTorsionParameters(idx)
                dihedrals.append(
                    (
                        i,
                        j,
                        k,
                        l_idx,
                        mult,
                        ph.value_in_unit(unit.radian),
                        kp.value_in_unit(unit.kilojoule_per_mole),
                    )
                )
        elif isinstance(force, openmm.NonbondedForce):
            for idx in range(force.getNumParticles()):
                q, s, e = force.getParticleParameters(idx)
                charges.append(q.value_in_unit(unit.elementary_charge))
                sigmas.append(s.value_in_unit(unit.nanometer))
                epsilons.append(e.value_in_unit(unit.kilojoule_per_mole))
            for idx in range(force.getNumExceptions()):
                i, j, qp, _, ep = force.getExceptionParameters(idx)
                if (
                    qp.value_in_unit(unit.elementary_charge**2) == 0.0
                    and ep.value_in_unit(unit.kilojoule_per_mole) == 0.0
                ):
                    exclusions.append((i, j))
                else:
                    pairs14.append((i, j))

    system = AmberSystem(
        charges=charges,
        sigmas=sigmas,
        epsilons=epsilons,
        bonds=bonds,
        angles=angles,
        dihedrals=dihedrals,
        exclusions=exclusions,
        pairs14=pairs14,
    )
    return top, omm_sys, system, masses


def build_batched_ala2(
    n_replicas: int,
    *,
    temp_k: float = ALA2_TEMP_K,
    seed: int = 20261124,
) -> tuple[AmberSystem, np.ndarray, np.ndarray, np.ndarray]:
    """Generate `n_replicas` minimized, 300 K Langevin-equilibrated Ala2 conformations."""
    if isinstance(n_replicas, (bool, np.bool_)) or n_replicas < 1:
        raise ValueError(f"n_replicas must be >= 1, got {n_replicas!r}.")
    if isinstance(temp_k, (bool, np.bool_)) or not math.isfinite(temp_k) or temp_k <= 0.0:
        raise ValueError(f"temp_k must be finite and > 0, got {temp_k!r}.")

    top, omm_sys, ala2_sys, masses = _build_ala2_topology()
    n_atoms = ala2_sys.n_atoms

    adj: list[list[int]] = [[] for _ in range(n_atoms)]
    for a, b in top.bonds():
        adj[a.index].append(b.index)
        adj[b.index].append(a.index)

    coords = np.zeros((n_atoms, 3), dtype=np.float64)
    visited = {0}
    queue = [0]
    while queue:
        u = queue.pop(0)
        for k_idx, v in enumerate(adj[u]):
            if v not in visited:
                visited.add(v)
                theta = 0.9 * (v + 1)
                phi = 1.7 * (k_idx + 1) + 0.5 * v
                coords[v] = coords[u] + 0.14 * np.array(
                    [
                        math.sin(theta) * math.cos(phi),
                        math.sin(theta) * math.sin(phi),
                        math.cos(theta),
                    ],
                    dtype=np.float64,
                )
                queue.append(v)

    integrator = openmm.LangevinMiddleIntegrator(
        temp_k * unit.kelvin,
        5.0 / unit.picosecond,
        0.001 * unit.picosecond,
    )
    integrator.setRandomNumberSeed(seed)
    ctx = openmm.Context(
        omm_sys,
        integrator,
        openmm.Platform.getPlatformByName("Reference"),
    )
    ctx.setPositions(coords)
    openmm.LocalEnergyMinimizer.minimize(ctx, 1e-4, 500)
    ctx.setVelocitiesToTemperature(temp_k * unit.kelvin, seed)
    integrator.step(2000)

    pos_batch = np.empty((n_replicas, n_atoms, 3), dtype=np.float64)
    vel_batch = np.empty((n_replicas, n_atoms, 3), dtype=np.float64)
    mass_weights = masses[:, None]
    total_mass = float(np.sum(masses))

    for rep_idx in range(n_replicas):
        integrator.step(10)
        state = ctx.getState(getPositions=True, getVelocities=True)
        pos_i = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer).astype(np.float64)
        vel_i = (
            state.getVelocities(asNumpy=True)
            .value_in_unit(unit.nanometer / unit.picosecond)
            .astype(np.float64)
        )
        pos_i -= np.sum(mass_weights * pos_i, axis=0, keepdims=True) / total_mass
        vel_i -= np.sum(mass_weights * vel_i, axis=0, keepdims=True) / total_mass
        pos_batch[rep_idx] = pos_i
        vel_batch[rep_idx] = vel_i

    return ala2_sys, masses, pos_batch, vel_batch


def _total_energy_and_temp_f64(
    pos_batch: np.ndarray,
    vel_batch: np.ndarray,
    ala2_sys: AmberSystem,
    masses: np.ndarray,
    device: str,
) -> tuple[float, float]:
    """Evaluate total energy and kinetic temperature in f64 outside the timed f32 loop."""
    n_rep, n_atoms_rep, _ = pos_batch.shape
    # Temporary f64 workspace drops on return before the resident f32 mempool baseline is sampled.
    bufs_f64 = AmberBuffers.from_replicas(ala2_sys, n_rep, dtype=np.float64, device=device)
    res = amber_batch_energy_forces(pos_batch, bufs_f64, box=None, rc=None)
    pe = float(np.sum(res.energies, dtype=np.float64))
    ke = 0.5 * float(np.sum(masses[None, :, None] * (vel_batch * vel_batch), dtype=np.float64))
    dof = max(1, n_rep * (3 * n_atoms_rep - 3))
    temp_k = (2.0 * ke) / (dof * KB_KJ_MOL_K)
    return pe + ke, temp_k


def run_benchmark(
    n_replicas: int,
    *,
    warmup_steps: int = 200,
    measured_steps: int = 2000,
    dt_ps: float = ALA2_DT_PS,
    temp_k: float = ALA2_TEMP_K,
    use_cuda_graph: bool = False,
    device: str = "cuda:0",
) -> AmberBenchmarkResult:
    """Run f32 batched alanine dipeptide Velocity-Verlet throughput benchmark on `device`."""
    if isinstance(n_replicas, (bool, np.bool_)) or n_replicas < 1:
        raise ValueError(f"n_replicas must be >= 1, got {n_replicas!r}.")
    if isinstance(warmup_steps, (bool, np.bool_)) or warmup_steps < 0:
        raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps!r}.")
    if isinstance(measured_steps, (bool, np.bool_)) or measured_steps <= 0:
        raise ValueError(f"measured_steps must be > 0, got {measured_steps!r}.")
    if isinstance(dt_ps, (bool, np.bool_)) or not math.isfinite(dt_ps) or dt_ps <= 0.0:
        raise ValueError(f"dt_ps must be finite and > 0, got {dt_ps!r}.")
    if isinstance(temp_k, (bool, np.bool_)) or not math.isfinite(temp_k) or temp_k <= 0.0:
        raise ValueError(f"temp_k must be finite and > 0, got {temp_k!r}.")

    wp.init()
    ala2_sys, masses, pos0, vel0 = build_batched_ala2(n_replicas, temp_k=temp_k)
    atoms_per_rep = ala2_sys.n_atoms
    n_total = n_replicas * atoms_per_rep

    bufs = AmberBuffers.from_replicas(ala2_sys, n_replicas, dtype=np.float32, device=device)
    pos_wp = wp.array(
        np.ascontiguousarray(pos0.reshape(-1, 3), dtype=np.float32),
        dtype=wp.vec3f,
        device=device,
    )
    vel_wp = wp.array(
        np.ascontiguousarray(vel0.reshape(-1, 3), dtype=np.float32),
        dtype=wp.vec3f,
        device=device,
    )
    masses_wp = wp.array(
        np.tile(masses, n_replicas).astype(np.float32, copy=False),
        dtype=wp.float32,
        device=device,
    )

    # Compile force & Verlet kernels eagerly before optional graph capture; disable term
    # accumulation as well as total energy to avoid atomic_add overhead in the hot loop.
    amber_energy_forces_wp(
        pos_wp,
        bufs,
        box=None,
        rc=None,
        compute_energy=False,
        compute_terms=False,
        dtype=np.float32,
        device=device,
    )

    def _step() -> None:
        verlet_step1_wp(
            pos_wp,
            vel_wp,
            bufs.forces,
            masses_wp,
            dt_ps,
            box=None,
            wrap_positions=False,
            dtype=np.float32,
            device=device,
        )
        amber_energy_forces_wp(
            pos_wp,
            bufs,
            box=None,
            rc=None,
            compute_energy=False,
            compute_terms=False,
            dtype=np.float32,
            device=device,
        )
        verlet_step2_wp(
            vel_wp,
            bufs.forces,
            masses_wp,
            dt_ps,
            dtype=np.float32,
            device=device,
        )

    graph = None
    if use_cuda_graph:
        _step()
        wp.synchronize_device(device)
        with wp.ScopedCapture(device=device) as capture:
            _step()
        graph = capture.graph
        warmup_remaining = max(0, warmup_steps - 1)
        for _ in range(warmup_remaining):
            wp.capture_launch(graph)
    else:
        for _ in range(warmup_steps):
            _step()

    wp.synchronize_device(device)

    # Evaluate E0 after warmup so the measured window reflects steady NVE shadow-Hamiltonian
    # conservation rather than the initial Langevin -> dt=2 fs Verlet transient.
    pos_init = pos_wp.numpy().astype(np.float64, copy=False).reshape(n_replicas, atoms_per_rep, 3)
    vel_init = vel_wp.numpy().astype(np.float64, copy=False).reshape(n_replicas, atoms_per_rep, 3)
    e0, temp_initial_k = _total_energy_and_temp_f64(pos_init, vel_init, ala2_sys, masses, device)
    wp.synchronize_device(device)

    is_cuda = wp.get_device(device).is_cuda
    mem_before = int(wp.get_mempool_used_mem_current(device)) if is_cuda else 0
    t0 = time.perf_counter()
    if graph is not None:
        for _ in range(measured_steps):
            wp.capture_launch(graph)
    else:
        for _ in range(measured_steps):
            _step()
    wp.synchronize_device(device)
    elapsed_s = time.perf_counter() - t0
    mem_after = int(wp.get_mempool_used_mem_current(device)) if is_cuda else 0

    mempool_mib = mem_after / (1024.0 * 1024.0)
    mempool_delta_bytes = mem_after - mem_before

    pos_final = pos_wp.numpy().astype(np.float64, copy=False).reshape(n_replicas, atoms_per_rep, 3)
    vel_final = vel_wp.numpy().astype(np.float64, copy=False).reshape(n_replicas, atoms_per_rep, 3)
    forces_final = bufs.forces.numpy()
    all_finite = bool(
        np.all(np.isfinite(pos_final))
        and np.all(np.isfinite(vel_final))
        and np.all(np.isfinite(forces_final))
    )
    if all_finite:
        efinal, temp_final_k = _total_energy_and_temp_f64(
            pos_final, vel_final, ala2_sys, masses, device
        )
        if math.isfinite(e0) and math.isfinite(efinal):
            if e0 == 0.0:
                rel_drift = 0.0 if efinal == 0.0 else float("inf")
            else:
                rel_drift = abs(efinal - e0) / abs(e0)
        else:
            rel_drift = float("inf")
    else:
        efinal = float("nan")
        temp_final_k = float("nan")
        rel_drift = float("inf")

    steps_per_s = measured_steps / elapsed_s
    ns_per_day = steps_per_s * dt_ps * 86.4
    ms_per_step = (elapsed_s / measured_steps) * 1000.0

    return AmberBenchmarkResult(
        n_replicas=n_replicas,
        atoms_per_replica=atoms_per_rep,
        n_atoms=n_total,
        n_bonds=bufs.n_bonds,
        n_angles=bufs.n_angles,
        n_dihedrals=bufs.n_dihedrals,
        n_pairs14=bufs.n_pairs14,
        forcefield=ALA2_FORCEFIELD,
        box_nm=None,
        dt_ps=dt_ps,
        temp_k=temp_k,
        compute_energy=False,
        compute_terms=False,
        cuda_graph=use_cuda_graph,
        warmup_steps=warmup_steps,
        measured_steps=measured_steps,
        elapsed_s=elapsed_s,
        steps_per_s=steps_per_s,
        ns_per_day=ns_per_day,
        ms_per_step=ms_per_step,
        mempool_mib=mempool_mib,
        mempool_delta_bytes=mempool_delta_bytes,
        e0_kj_mol=e0,
        efinal_kj_mol=efinal,
        rel_energy_drift=rel_drift,
        temp_initial_k=temp_initial_k,
        temp_final_k=temp_final_k,
        all_finite=all_finite,
        device_name=wp.get_device(device).name,
    )


def _format_human(res: AmberBenchmarkResult) -> str:
    mode = "cuda_graph" if res.cuda_graph else "python_loop"
    return (
        f"Ala2 {res.n_replicas}x ({res.atoms_per_replica} atoms/rep = {res.n_atoms:,} atoms) | "
        f"mode={mode}\n"
        f"  topo:   bonds={res.n_bonds:,}, angles={res.n_angles:,}, "
        f"dihedrals={res.n_dihedrals:,}, pairs14={res.n_pairs14:,} ({res.forcefield}, vacuum)\n"
        f"  params: dt={res.dt_ps} ps, target_T={res.temp_k:.1f} K, "
        f"compute_energy={res.compute_energy}, compute_terms={res.compute_terms}\n"
        f"  perf:   {res.steps_per_s:,.2f} steps/s | {res.ns_per_day:,.2f} ns/day | "
        f"{res.ms_per_step:.4f} ms/step | {res.measured_steps} steps in {res.elapsed_s:.3f} s | "
        f"mempool={res.mempool_mib:.2f} MiB (delta={res.mempool_delta_bytes} B)\n"
        f"  nve:    T={res.temp_initial_k:.1f}->{res.temp_final_k:.1f} K | "
        f"E0={res.e0_kj_mol:.2f} kJ/mol | E_final={res.efinal_kj_mol:.2f} kJ/mol | "
        f"|dE/E0|={res.rel_energy_drift:.3e} | finite={res.all_finite}"
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RTX 3090 f32 batched alanine dipeptide (AMBER ff14SB) throughput benchmark."
    )
    parser.add_argument(
        "--replicas",
        type=int,
        nargs="+",
        default=[1024],
        help="Replica counts to benchmark (default: 1024).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=2000,
        help="Measured Velocity-Verlet steps (default: 2000).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=200,
        help="Warmup steps before timing and E0 snapshot (default: 200).",
    )
    parser.add_argument(
        "--dt",
        type=float,
        default=ALA2_DT_PS,
        help="Timestep in ps (default: 0.002).",
    )
    parser.add_argument(
        "--temp",
        type=float,
        default=ALA2_TEMP_K,
        help="Equilibration temperature in K (default: 300.0).",
    )
    parser.add_argument(
        "--cuda-graph",
        action="store_true",
        help="Capture and replay one Velocity-Verlet step with CUDA Graphs.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Warp CUDA device (default: cuda:0).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON results.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    results: list[AmberBenchmarkResult] = []
    stream = sys.stderr if args.json else sys.stdout
    with redirect_stdout(stream):
        for n_replicas in args.replicas:
            res = run_benchmark(
                n_replicas,
                warmup_steps=args.warmup,
                measured_steps=args.steps,
                dt_ps=args.dt,
                temp_k=args.temp,
                use_cuda_graph=args.cuda_graph,
                device=args.device,
            )
            results.append(res)

    if args.json:
        print(json.dumps([asdict(r) for r in results], indent=2))
    else:
        print(f"Device: {results[0].device_name} ({args.device})")
        for res in results:
            print(_format_human(res))


if __name__ == "__main__":
    main()
