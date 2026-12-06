# atoms

GPU-accelerated molecular dynamics engine in NVIDIA Warp paired with machine-checked Lean 4 force-field specifications, IEEE-754 floating-point and Ewald truncation bounds, and conditionally certified Verlet neighbor lists.

[Paper (PDF)](https://protortyp.github.io/atoms/paper/main.pdf) · [Supporting Information (PDF)](https://protortyp.github.io/atoms/paper/suppinfo.pdf) · [Project Page](https://protortyp.github.io/atoms/) · [SDK Reference](docs/SDK.md) · MIT License

## Installation

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/) (or pip). GPU execution uses NVIDIA Warp (`device="cuda:0"`), with CPU fallback via `device="cpu"`.

```bash
uv add atoms-md                  # PyPI package (`import atoms`)
uv add "atoms-md[openmm]"        # optional OpenMM/PDB loader support
```

From source (including tests, OpenMM benchmarks, and optional Lean 4 proofs / `atoms-oracle`):

```bash
git clone https://github.com/protortyp/atoms.git
cd atoms
uv sync --group dev

# Optional: build Lean 4 proofs and the atoms-oracle binary (needed only for
# `sim.certify(include_lj_bound=True)` / `use_oracle_ewald=True` / `atoms.lj_fp_bound`)
cd lean && lake build
```

## Quickstart

All APIs use OpenMM/GROMACS units: **nm**, **ps**, **kJ/mol**, **Da**, **K**, and elementary charge **e**. See [docs/SDK.md](docs/SDK.md) for the complete SDK reference and [examples/](examples/) for runnable scripts.

### 1. Liquid Argon NVE with Certified Verlet Neighbor Lists

```python
import atoms

system = atoms.LJSystem.argon(n_side=6)  # 864 atoms, FCC liquid density
integrator = atoms.VerletIntegrator(dt=0.002)

with atoms.Simulation(system, integrator, precision="float32", device="cuda:0") as sim:
    sim.minimize(max_iter=100)
    sim.set_velocities_to_temperature(94.4, seed=42)
    sim.step(2000, reporters=[atoms.StateLogger(interval=500)])

    print(sim.certify().summary())
    print(f"Pressure = {sim.pressure_bar():.1f} bar")
```

### 2. GPU SPME Liquid Water (NVT → NVE)

```python
import atoms

water = atoms.WaterSystem.spce(n_side=8, density_g_cm3=0.997)  # 512 flexible SPC/E waters
nvt = atoms.LangevinIntegrator(dt=0.0005, temperature=300.0, friction=1.0, seed=7)

with atoms.Simulation(water, nvt, precision="float32", device="cuda:0") as sim:
    sim.minimize(max_iter=100, tol=50.0)
    sim.set_velocities_to_temperature(300.0, seed=7)
    sim.step(1000)  # 0.5 ps NVT equilibration

    # Switch seamlessly to NVE production on the same GPU buffers
    sim.set_integrator(atoms.VerletIntegrator(dt=0.0005), reset_clock=True)
    traj = atoms.TrajectoryReporter(interval=250)
    sim.step(1000, reporters=[atoms.StateLogger(interval=250), traj])
    print(sim.certify().summary())
```

### 3. AMBER Force Field, Reverse-Mode Autodiff & OpenMM Interop

```python
import numpy as np
import atoms

ala2 = atoms.MolecularSystem.alanine_dipeptide()  # or MolecularSystem.from_openmm(omm_sys, pos)
nvt = atoms.LangevinIntegrator(dt=0.001, temperature=300.0, friction=1.0, seed=123)

with atoms.Simulation(ala2, nvt, precision="float64", device="cuda:0") as sim:
    energy, f_ana = sim.energy_and_forces()
    f_ad = sim.forces_autodiff()
    print(f"U = {energy:.2f} kJ/mol, max |F_ana - F_ad| = {np.max(np.abs(f_ana - f_ad)):.2e}")

    traj = atoms.TrajectoryReporter(interval=100, save_forces=True)
    sim.step(1000, reporters=[traj])
    batch = ala2.evaluate_batch(traj.to_trajectory().positions, precision="float32", device="cuda:0")
    print(f"Evaluated {len(batch.energies)} conformations on GPU")
```

### 4. Certified Numerical Error Bounds

```python
import numpy as np
import atoms

# Certified IEEE-754 neighbor-list rounding margin (nm)
nl_cert = atoms.certify_neighbor_list(box=(3.0, 3.0, 3.0), rc=0.9, r_skin=0.1, dtype=np.float32)
print(nl_cert.summary())

# Certified Ewald real + reciprocal truncation parameters (|U_tail| <= tol kJ/mol)
charges = np.array([-0.8476, 0.4238, 0.4238] * 256)
ew_cert = atoms.certify_ewald(box=(2.5, 2.5, 2.5), rc=0.9, tol=5e-4, charges=charges)
print(ew_cert.summary())
```

## Verification & Reproducing Paper Results

```bash
# 1. Build Lean 4 proofs and verify zero sorry / standard axioms only (168 declarations)
cd lean && lake build && cd ..
./scripts/check_lean.sh

# 2. Audit NVRTC-emitted CUDA PTX across all 8 core GPU modules
uv run python scripts/audit_ptx.py --markdown

# 3. Run unit, SDK, oracle-differential, NIST SRSW, and OpenMM validation tests
uv run pytest

# 4. End-to-end paper reproduction (Lean check, PTX audit, ruff, tests, figures, PDFs)
bash scripts/reproduce_paper.sh
```

## Scope & Limitations

- **Formally verified (Lean 4 + FloatLib):** Exact-$\mathbb{R}$ force-field gradients ($F = -\nabla U$), $SE(3)$/$SO(3)$ symmetries, single-step Velocity-Verlet symplecticity ($\det J = 1$), cardinal B-spline SPME identities, single-evaluation IEEE-754 Lennard-Jones force error bounds, build-time floating-point Verlet neighbor-list completeness (`certifiedDeltaRound`), and upward-rounded exact-$\mathbb{Q}$ Ewald truncation certificates, instantiated by 30 closed non-vacuity witnesses (`lean/Audit.lean`).
- **Not formally certified:** Long-term chaotic MD trajectories ($10^5+$ steps), arbitrary-$\Delta t$ energy stability, SPME mesh-truncation error, and thermodynamic observables ($g_{\mathrm{OO}}(r)$, $D$, Ramachandran distributions) are validated empirically against NIST SRSW and OpenMM 8.6.1.
- **Unverified execution TCB:** NVIDIA Warp AST lowering, `cuFFT`, `CUB` radix sort, NVRTC, `ptxas`, CUDA drivers, and GPU hardware lie outside Lean's verified boundary and are never claimed bug-free. See [docs/TCB.md](docs/TCB.md) for the full boundary specification.

## Documentation

- [docs/SDK.md](docs/SDK.md) — High-level Python SDK reference (`Simulation`, systems, OpenMM/PDB loaders, reporters, certificates)
- [docs/TCB.md](docs/TCB.md) — Three-layer Trusted Computing Base, proof assumptions, and scope boundaries
- [docs/THEOREMS.md](docs/THEOREMS.md) — Catalog of all 115 theorem entries (168 audited Lean 4 declarations)
- [docs/PTX_AUDIT.md](docs/PTX_AUDIT.md) — Compiled CUDA PTX instruction audit across all 8 core GPU modules
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — Accuracy, statistical MD validation, and RTX 3090 throughput results
- [docs/RELATED_WORK.md](docs/RELATED_WORK.md) — Comparison with formal MD, FP verification tools, and GPU MD engines

## Citation

```bibtex
@misc{engel2026atoms,
  author       = {Engel, Christian},
  title        = {atoms: Machine-Checked Force Fields, Numerical Error Certificates, and PTX-Audited GPU Molecular Dynamics},
  year         = {2026},
  howpublished = {\url{https://github.com/protortyp/atoms}},
  url          = {https://protortyp.github.io/atoms/}
}
```

## License

MIT License — see [LICENSE](LICENSE).
