# `atoms` Python SDK

High-level GPU-resident Python API built on `atoms`'s PTX-audited Warp kernels and Lean 4 numerical error certificates. All units follow OpenMM/GROMACS conventions: **nm**, **ps**, **kJ/mol**, **Da**, **K**, **bar**, and elementary charge **e**.

- **Physical constants & unit conversions** (exported at top level as `atoms.KB_KJ_MOL_K` and `atoms.KJ_MOL_NM3_TO_BAR`):
  - Boltzmann constant: `atoms.KB_KJ_MOL_K = 8.31446261815324e-3` kJ/(mol·K)
  - Pressure conversion: `atoms.KJ_MOL_NM3_TO_BAR = 100.0 / 6.02214076` (`1 kJ/(mol·nm^3) = 16.6053906660 bar`, i.e. `16.6054 bar`)
- **Quiet Warp logging by default**: Importing `atoms` silences NVIDIA Warp's startup and module-load `INFO` banners unless `ATOMS_VERBOSE=1` is set in the environment.

## Systems

```python
import atoms

argon = atoms.LJSystem.argon(n_side=6)                                   # 864-atom FCC Argon
krypton = atoms.LJSystem.from_lattice(
    n_side=6,
    lattice="fcc",              # "fcc" (4*n_side^3 atoms) | "sc" (n_side^3 atoms)
    density_g_cm3=2.41,         # mutually exclusive with `spacing` (nm)
    mass=83.798,                # Da
    epsilon=1.372,              # kJ/mol
    sigma=0.363,                # nm
    rc=0.90,                    # nm
    element="Kr",
    shifted=True,
    method="verlet",            # "auto" | "naive" | "cell_list" | "verlet"
    r_skin=None,
)
# Custom LJSystem also accepts scalar `masses=83.798` and wraps coordinates via `.wrapped()`
lj_wrapped = krypton.wrapped()

water = atoms.WaterSystem.spce(n_side=8, density_g_cm3=0.997, seed=0)    # 512 flexible SPC/E waters
ala2 = atoms.MolecularSystem.alanine_dipeptide()                         # 22-atom L-Ala2 (ff14SB)

# Load directly from OpenMM or PDB (OpenMM constructors require the optional `openmm` package)
mol = atoms.MolecularSystem.from_openmm(
    omm_system,
    positions,
    topology=top,
    box=None,
    rc=None,
    electrostatics="auto",          # "auto" | "cutoff" | "ewald" | "spme"
    ewald_tol=None,                 # auto-read from OpenMM Ewald/PME if omitted
    certified_ewald=False,
    ignore_unsupported_forces=(),   # explicitly drop named OpenMM forces
    warn_dispersion_correction=True,
)
mol = atoms.MolecularSystem.from_pdb(
    "protein.pdb",
    forcefield=("amber14/protein.ff14SB.xml", "amber14/tip3p.xml"),
    nonbonded_method="auto",        # "auto" (PME if CRYST1 else NoCutoff) | "NoCutoff" | "CutoffNonPeriodic" | "Ewald" | "PME"
    rc=None,
    electrostatics="auto",
    rigid_water=False,
    constraints=None,
)
water = atoms.WaterSystem.from_pdb("water_box.pdb")
```

- **Fail-closed OpenMM conversion**: `MolecularSystem.from_openmm(...)` auto-configures `electrostatics`, `rc`, and `ewald_tol` from OpenMM's `NonbondedForce` (`PME` -> `"spme"`, `Ewald` -> `"ewald"`, `NoCutoff` / `CutoffNonPeriodic` with `reactionFieldDielectric=1.0` -> `"cutoff"`). It raises `NotImplementedError` rather than silently altering physics on distance constraints (`rigidWater=True`, `HBonds`), virtual sites (e.g. TIP4P/TIP5P), switching functions, Onsager reaction field (`CutoffPeriodic` or `reactionFieldDielectric != 1.0`), `LJPME`, custom 1-4 sigmas / non-uniform 1-4 scales, or unsupported OpenMM forces (unless listed in `ignore_unsupported_forces`). `CMMotionRemover` and periodic analytical LJ dispersion corrections (`useDispersionCorrection=True`) emit clear `UserWarning` notices.
- **Performance scope**: `LJSystem` and `WaterSystem` use GPU-resident Verlet neighbor lists (`O(N)`) with CUDA Graphs. `MolecularSystem` currently evaluates periodic real-space nonbonded pairs with an exact `O(N^2)` kernel, suited for small-to-medium biomolecular topologies and exact reference parity rather than large solvated boxes.
- **LJ construction & validation**: `LJSystem(positions, masses, box, epsilon, sigma, rc, shifted=True, method="verlet", r_skin=None, elements=None)` accepts either a scalar `masses: float` or an `(N,)` array, validates `min(box) > 2*rc` (plus `rc + r_skin < min(box)/2` for `method="verlet"` and `min(box) >= 3*rc` for `method="cell_list"`), rejects exact periodic overlaps (`r_pbc < 1e-12` nm) at construction and in `Simulation.set_positions()`, derives `residue_names` from `elements` (e.g. `"Ar"` -> `"AR"`, `"Kr"` -> `"KR"`), and provides `LJSystem.from_lattice(...)`, `LJSystem.argon(...)`, and `LJSystem.wrapped()` (wrapping coordinates into `[0, L)`).
- **Water defaults & PBC safety**: `WaterSystem.spce(...)` accepts `spacing` (default `0.31` nm) or `density_g_cm3` (e.g. `0.997`), and defaults to `randomize_orientations=True` (deterministic SO(3) rotation per molecule around O from `seed`). At liquid density (`0.997 g/cm³`), `WaterSystem.spce()` requires `n_side >= 8` (`L >= 2.48` nm) to satisfy `rc + 2*r_oh_pad < min(box) / 2` for the default `rc = 0.9` nm cutoff. Both `WaterSystem` and `Simulation.set_positions()` automatically unwrap PBC-split water molecules (`unwrap_water_molecules`) so wrapped PDB/XYZ snapshots stay whole. Default `dt` when `integrator=None` is `0.0005` ps for `WaterSystem`, `0.001` ps for `MolecularSystem`, and `0.002` ps for `LJSystem`. `WaterSystem` on `device="cpu"` requires `precision="float64"`.
- **Topology metadata**: `LJSystem`, `WaterSystem`, and `MolecularSystem` expose `elements`, `names`, `residue_names`, `residue_ids`, and `chain_ids`, which flow into `SimulationState` and PDB trajectory exports.

## Integrators, State, Stage Transitions & Checkpoints

```python
nvt = atoms.LangevinIntegrator(dt=0.0005, temperature=300.0, friction=2.0, seed=7)
nve = atoms.VerletIntegrator(dt=0.0005)

with atoms.Simulation(water, nvt, precision="float32", device="auto") as sim:
    sim.minimize(max_iter=100, tol=50.0, step_size=1e-4, max_step=None)
    sim.set_velocities_to_temperature(300.0, seed=7, remove_com=True)  # returns None

    # Host copies, scalar kinetic observables, & setters (refresh forces/neighbor lists)
    pos, vel, frc = sim.positions, sim.velocities, sim.forces
    ke, temp_k = sim.kinetic_energy, sim.temperature_k
    img = sim.image_flags                      # (N, 3) int64 periodic box crossing counts
    unwrapped = sim.unwrapped_positions        # continuous positions = positions + image_flags * box
    sim.set_positions(pos)
    sim.set_velocities(vel)
    snap = sim.state(include_potential=True)   # SimulationState snapshot

    # NVT equilibration -> GPU-resident NVE handoff (preserves positions, velocities, box)
    sim.step(2000, reporters=atoms.StateLogger(interval=500))  # single reporter or sequence
    sim.set_integrator(nve, reset_clock=True)

    traj = atoms.TrajectoryReporter(interval=250, path="water.npz", include_potential=False)
    sim.step(2000, reporters=[atoms.StateLogger(interval=500), traj])
    n_frames = len(traj)                       # same as traj.frame_count

    # Atomic .npz checkpointing (positions, velocities, optional box/image_flags, clock, RNG counter)
    sim.save_checkpoint("water_ckpt.npz")
    sim.load_checkpoint("water_ckpt.npz")

    energy, forces = sim.energy_and_forces()
    terms = sim.energy_terms()                 # per-component dict summing to `terms["total"]`
    ad_forces = sim.forces_autodiff()
    diag = sim.diagnostics()                   # kernel `ns_per_day`, `wall_ns_per_day`, rebuilds, `delta_round`, `budget_delta_round`
```

- **Device selection (`device="auto"`)**: `Simulation(..., device="auto")` and `MolecularSystem.evaluate_batch(..., device="auto")` select `"cuda:0"` when CUDA is available and fall back to `"cpu"` otherwise; pass an explicit device string (e.g. `"cuda:0"` or `"cpu"`) to pin execution.
- **Lightweight kinetic properties & velocity setter**: `sim.kinetic_energy` (kJ/mol) and `sim.temperature_k` (K) read velocities without recomputing potential energy. `sim.set_velocities_to_temperature(...)` returns `None` (read `sim.velocities` when needed).
- **`SimulationState` fields**: `step`, `time_ps`, `positions`, `velocities`, `forces`, `potential_energy`, `kinetic_energy`, `total_energy`, `temperature_k`, `box`, `elements`, `names`, `residue_names`, `residue_ids`, `chain_ids`, `image_flags`, plus `.n_atoms` and `.unwrapped_positions`.
- **Periodic image tracking & MSD**: `LJSystem` wraps atomic positions into `[0, L)` each step while accumulating exact GPU `int64` box-crossing counts (`sim.image_flags`). `sim.unwrapped_positions` (and `SimulationState.unwrapped_positions` / `Trajectory.unwrapped_positions`) returns continuous trajectories `positions + image_flags * box` (and `positions` for non-periodic systems). `image_flags` flows through `SimulationState` into `TrajectoryReporter` (both `.to_trajectory()` and `.npz` archives), resets to zeros on `set_positions()`, and persists across `save_checkpoint()` / `load_checkpoint()`.
- **Virial & instantaneous pressure (`LJSystem`)**: `sim.virial_kj_mol()` computes $W = \sum_{i<j} \mathbf{r}_{ij}\cdot\mathbf{F}_{ij}$ (kJ/mol) on GPU; `sim.pressure_bar()` returns $P = \bigl(\frac{2K + W}{3V} + P_{\text{LRC}}\bigr) \times 16.6053906660\ \text{bar}$, adding $P_{\text{LRC}} = \frac{16}{3}\pi\rho^2\varepsilon\sigma^3\bigl[\frac{2}{3}(\sigma/r_c)^9 - (\sigma/r_c)^3\bigr]$ when `shifted=False` (`0.0` when `shifted=True`).
- **Degrees of freedom (`3N` vs `3N - 3`)**: `set_velocities_to_temperature(T, remove_com=True)` removes center-of-mass momentum and rescales kinetic energy using `dof = 3N - 3` (for `N > 1`), matching `sim.state().temperature_k = 2K / (dof * KB_KJ_MOL_K)` during NVE. Calling `set_velocities_to_temperature(..., remove_com=False)`, `set_velocities(...)`, or stepping with `LangevinIntegrator` (which thermostats all `3N` components including COM) switches `dof` to `3N`.
- **`sim.energy_terms()`**: Returns per-component potential energies in kJ/mol summing to `terms["total"]` (`{"lj", "lrc", ..., "total"}` for `LJSystem`, `{"spme", "lj", "bonded", ..., "total"}` for `WaterSystem`, and `{"bond", "angle", "dihedral", "lj", "coulomb", "lj14", "coulomb14", ...}` plus `"ewald"`/`"spme"` and `"custom"` when active for `MolecularSystem`).
- **`sim.set_integrator(integrator, reset_clock=False)`**: Swaps between `VerletIntegrator` and `LangevinIntegrator` in place on the GPU; `reset_clock=True` keeps the Langevin RNG counter monotonic so noise never replays. `save_checkpoint` / `load_checkpoint` persist `rng_counter` and `image_flags` for exact continuation.

## Differentiable Physics, Custom Forces, Zero-Copy GPU & Batching

```python
# Custom bias / restraint / ML potential hook: (positions_nm, box) -> (energy_kj_mol, forces_kj_mol_nm)
def harmonic_restraint(pos, box):
    diff = pos[1] - pos[0]
    r = float(np.linalg.norm(diff))
    k, r0 = 500.0, 0.35
    e = 0.5 * k * (r - r0) ** 2
    f = np.zeros_like(pos)
    if r > 0.0:
        g = k * (r - r0) * (diff / r)
        f[0], f[1] = g, -g
    return e, f

with atoms.Simulation(ala2, atoms.VerletIntegrator(0.001), precision="float64",
                      custom_forces=[harmonic_restraint]) as sim:
    # Or register dynamically with sim.add_custom_force(fn)
    sim.minimize(max_iter=100)
    sim.step(500)

    # Zero-copy GPU buffers (Warp vec3 arrays) & synchronized DLPack capsules of shape (N, 3)
    pos_wp, vel_wp, frc_wp = sim.positions_wp, sim.velocities_wp, sim.forces_wp
    pos_cap = sim.positions_dlpack()   # e.g. torch.from_dlpack(sim.positions_dlpack())

# Batched (B, N, 3) AMBER energy, per-term, and analytical/autodiff force evaluation
batch_res = ala2.evaluate_batch(
    coords_b_n_3, precision="float32", device="auto", autodiff=False, chunk_size=256
)
# batch_res.energies (B,), batch_res.forces (B, N, 3), batch_res.terms dict[str, (B,)]
```

- `custom_forces` are wired into `energy_and_forces()`, `energy_terms()`, `minimize()`, `state()`, and `step()` (switching automatically from CUDA Graphs to eager GPU stepping so `VerletIntegrator`, `LangevinIntegrator`, `StateLogger`, and `TrajectoryReporter` all see the exact biased forces and energy).
- `positions_dlpack()`, `velocities_dlpack()`, and `forces_dlpack()` synchronize the CUDA device before calling `wp.to_dlpack(...)` so external consumers (PyTorch, JAX, Warp) read coherent GPU memory with zero copy.

## Certificates

Inspect live Lean-verified bounds and runtime invariants via `sim.certify(...)` or `certify_neighbor_list`, `certify_ewald`, and `certify_lj_force`:

```python
report = sim.certify(
    r_min=None,              # optional explicit min pair distance (nm) for LJ bound
    n_neighbors=None,        # optional explicit neighbor-count bound for LJ force cert
    include_lj_bound=False,  # attach Lean atoms-oracle IEEE-754 LJ force error bound
    use_oracle_ewald=False,  # evaluate direct-Ewald bound inside Lean atoms-oracle
)
print(report)                        # concise summary (equivalent to report.summary())
print(report.summary(verbose=True))  # full audit: Lean theorems, caveats, provenance, TCB
assert report.has_certificates and report.all_valid
```

- **Non-vacuous validity & provenance**: `CertificateReport.has_certificates` is `True` only when at least one formal certificate is attached; `all_valid` is `False` when `not has_certificates`. Reports also carry `provenance` metadata (`atoms_version`, `system_kind`, `execution_method`, `precision`, `device`, `step_count`, `custom_forces_count`, `budget_delta_round`), warn explicitly when `custom_forces` callbacks are attached, and serialize strictly to native JSON via `to_dict()`.
- **Fail-closed neighbor lists**: `NeighborListCertificate` attaches only to Verlet neighbor-list runs (never `method="cell_list"` or `"naive"`). `certify_neighbor_list(...)` enforces `rc <= min(box) / 2` and fails closed whenever `delta_round >= r_skin`, `overflow_count > 0`, `oh_overflow > 0`, or `uses_cell_grid=True` with `min(box) < 3 * (rc + r_skin + delta_round)`. Direct/tiled runs set `uses_cell_grid=False` and disclose direct screening (plus the empirical `oh_overflow == 0` guard for `WaterSystem`'s molecule-level `rc_mol` lift). `WaterSystem.energy_and_forces()` also emits a `RuntimeWarning` if `oh_overflow > 0`.
- **LJ force error bounds (`include_lj_bound=True`)**: Supported only for homogeneous `LJSystem` (with `sigma > 0`, `epsilon > 0`, and no `custom_forces`). Live `(r_min, n_neighbors)` are measured exactly in `O(N)` for all `N` and checked against any user-supplied overrides (`r_min <= live_r_min`, `n_neighbors >= live_max_nb`), with `include_diff_d=True` and explicit disclosure that `ljTotalForceAccum_error_cert` proves the `a_d = 0` open-boundary bound without $O(u \cdot L)$ periodic wrap rounding.
- **Direct Ewald vs SPME**: `EwaldCertificate` attaches only to `MolecularSystem(electrostatics="ewald", certified_ewald=True)` (and `use_oracle_ewald=True` is rejected elsewhere). Heuristic Ewald (`certified_ewald=False`) populates `report.ewald_info` (`all_valid == False`); SPME runs populate `report.spme_info` with live `(alpha, grid, order, rc, tol)` and `AtomsLean.ForceField.SPME.spmeEnergy_total_eq_neg_grad`.
- **Lean oracle binary**: Build once with `cd lean && lake build` (or set `ATOMS_ORACLE_BIN`).

## Reporters & I/O

- `StateLogger(interval=100, stream=sys.stdout)` — tabular energy, temperature, and `ns/day` log (resets wall-clock timing automatically via `on_step_start()`).
- `TrajectoryReporter(interval=100, path=None, *, elements=None, names=None, residue_names=None, residue_ids=None, chain_ids=None, include_potential=True, save_velocities=True, save_forces=True, in_memory=None)`:
  - Auto-fills atom/residue/chain metadata from `SimulationState` for `.pdb` exports and defaults to `in_memory=False` when streaming `.xyz`/`.pdb` to disk (`in_memory=True` for `.npz` / in-memory).
  - `.npz` archives store `steps`, `times_ps`, `positions`, optional `velocities`, optional `forces`, optional `image_flags`, `box`, `elements`, and energies, flushed atomically at the end of `sim.step()` / `.flush()` / `.close()`.
  - Call `len(traj_reporter)` for recorded frame count, `traj_reporter.temperatures_k` for recorded temperatures, and `TrajectoryReporter.to_trajectory()` to convert recorded in-memory frames directly into a stacked `Trajectory` without writing to disk.
- `Trajectory` & `load_trajectory(path)` — load `.npz`, `.xyz`, or `.pdb` into `Trajectory(steps, times_ps, positions, velocities, forces, potential_energies, kinetic_energies, temperatures_k, box, elements, image_flags)` with `len(traj)` / `.n_frames`, `.n_atoms`, and `.unwrapped_positions` (`positions + image_flags * box` when `image_flags` and `box` are present, else `positions`). Loading `.xyz` files also recovers `steps`, `times_ps`, and `potential_energies` from extended-XYZ comment headers when present.
- `CallbackReporter(interval, fn, *, needs_potential=True)` — invokes user callback `fn(state: SimulationState) -> None` every `interval` steps; plus pure-NumPy I/O helpers `write_xyz`, `read_xyz`, `write_pdb`, `read_pdb_water`, `read_pdb_trajectory`.

## Examples

- `examples/01_argon_nve.py` — FCC liquid Argon NVE + neighbor-list certificate
- `examples/02_spce_water_spme.py` — 512-water flexible SPC/E minimize -> NVT -> NVE production + SPME certificate
- `examples/03_alanine_dipeptide_nvt.py` — L-Ala2 Langevin NVT + reverse-mode autodiff check
- `examples/04_openmm_interop.py` — `MolecularSystem.from_openmm(...)` parity + NVE
