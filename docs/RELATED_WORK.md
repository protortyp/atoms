# Related Work

Comparison of `atoms` against formal MD specifications, verified floating-point/ODE tools, verified compilers, MD numerical analysis, and GPU MD engines. Single-step/single-build machine-checked guarantees end at the Lean kernel, `atoms-oracle`, and syntactic PTX boundary; long-term chaotic trajectories and the compiler/driver/hardware stack remain outside the formally verified boundary (part of the unverified execution TCB; see [TCB.md](TCB.md)).

## 1. Comparison Matrix

| System / Work | Domain & Target | Formal Proofs | FP / Truncation Bounds | Neighbor-List Guarantee | Execution / Throughput |
|---|---|---|---|---|---|
| **`atoms` (this work)** | PBC LJ + AMBER99 + Ewald & SPME (`f32`/`f64`), Verlet NVE/NVT | `168` audited decls (`17` modules, `30` witnesses, `0` `sorry`) | `FloatLib v4.1.0` LJ PTX bounds + $\mathbb{Z}^3$/Fourier Ewald tails + certified `ℚ` bounds | Build-time FP completeness (`verletBuildFP_complete_{binary32,binary64}`) + exact-$\mathbb{R}$ reuse + dynamic rounding-margin guard (`+35.8%` at 100k, `+5.4%` at 1M) | Idle RTX 3090 Warp/CUDA Graph ($n=5$): `1.51x` (`100k` LJ), `2.45x` (`1M` LJ), `1.22x` (`1024x` Ala2, 1 fs), **`1.10x`–`1.57x`** SPC/E SPME (`M=750..8k`) vs OpenMM `CUDA` / `CUDA PME` |
| **`LeanLJ`** (`arXiv:2505.09095`) | PBC Lennard-Jones single-point energy | Lean 4 `ℝ` vs `Float` type-class specs | None (unbounded `Float` eval) | None (all-pairs cutoff check) | CPU Lean eval vs NIST SRSW |
| **Lean Dim. Analysis** (`arXiv:2509.13142`) | Physical dimensions, SI units, Buckingham $\pi$ | Lean 4 Abelian exponent group | None | None | Compile-time dimensional checks; 1D LJ case study |
| **`VCFloat2` / Kellison–Appel ODEs** (`10.1145/3636501.3636953`, `10.1007/978-3-031-21222-2_9`) | C floating-point kernels & leapfrog ODEs | Coq + `Flocq` + `VST` | Automated roundoff & ODE error bounds | N/A | Verified CPU C via `CompCert` (`10.1145/1538788.1538814`) |
| **`Gappa` / `FPTaylor`** (`10.1109/TC.2010.128`, `10.1145/3230733`) | Elementary functions & general FP expressions | Coq / HOL-Light proof certificates | Interval arithmetic & symbolic Taylor roundoff | N/A | Automated static FP roundoff verifiers |
| **`FloatLib`** (`arXiv:2609.19352`) | Multi-format IEEE/posit/P3109 FP arithmetic | Lean 4 `Model` (`StandardModel`, `MixedError`, `Interval ℚ`) | Verified rounding & `Interval ℚ` arithmetic (`102M+` TestFloat checks, `0` diffs) | N/A | Lean kernel substrate consumed by `atoms` |
| **`Flocq` / `FloatSpec`** (`10.1109/ARITH.2011.40`) | Multi-radix/multi-precision FP foundations | Coq (`Flocq`) / Lean 4 port (`FloatSpec`) | Verified IEEE rounding & FP algorithms | N/A | General FP proof library; no MD kernels |
| **Kim et al. (2023)** (`10.1021/acs.jctc.3c00777`, PMID `38035387`) | Dynamic neighbor-list artifacts in MD | Analytical diagnosis + MD experiments | None | Shows GROMACS `nstlist`/dual-list pruning misses attractive pairs & crumples membranes | GROMACS empirical runs (direct motivation for `atoms`'s `certifiedDeltaRound` guard) |
| **Kolafa & Perram (1992)** (`10.1080/08927029208049126`) | Ewald real + reciprocal cutoff error estimates | Analytical RMS/asymptotic derivations | Heuristic RMS energy/force formulas | N/A | Analytic tuning formulas; uncertified in `ℚ`/`ℝ` |
| **OpenMM 8** (`10.1021/acs.jpcb.3c06662`, `10.1021/ct300857j`) | Biomolecular MD + SPME/PME + ML potentials | None (empirical cross-platform & drift tests) | None formal | GPU grid/tile NL (`OpenMM` empirically tuned) | Production CUDA/OpenCL/CPU; `CUDA` PME `6,489.49 steps/s` at `M=8k` SPC/E (`atoms` SPME `7,155.72`, **1.10x**) |
| **AMBER `pmemd.cuda` / DMFF** (`10.1021/ct400314y`, `10.1021/acs.jctc.3c00399`) | SPFP PME biomolecular MD & JAX differentiable force fields | None | None formal | GPU pair-lists & differentiable PME | Production SPFP CUDA PME & JAX autodiff |
| **GROMACS** (`10.1016/j.softx.2015.06.001`, `10.1063/5.0018516`) | Cluster/GPU biomolecular MD (SIMD, heterogeneous) | None (empirical regression suites) | None formal | NxM cluster pair-lists + rolling dual-list pruning | Extreme multi-node & multi-GPU throughput |
| **LAMMPS** (`10.1016/j.cpc.2021.108171`) | Materials/mesoscale/MLIP MD (Kokkos) | None (empirical regression suites) | None formal | Binning/stencil Verlet lists | Multi-node CPU/GPU portability |
| **NVIDIA Warp / ALCHEMI (`nvalchemi-toolkit-ops`)** | Differentiable Python GPU simulation & batched MD/MLIP ops | None | None formal | Naive/cell-list/tiled NL with skin rebuild detection | Production Warp GPU kernels (same `warp-lang` substrate as `atoms`; unverified) |

---

## 2. Formal Verification of Molecular Simulation & Numerical Software

- **`LeanLJ`** — E. D. Ugwuanyi, C. T. Jones, J. Velkey, T. R. Josephson, *"Benchmarking Energy Calculations Using Formal Proofs"*, `arXiv:2505.09095`, 2025. Formalizes periodic Lennard-Jones single-point energy in Lean 4 separating `ℝ` specs from `Float` evaluation against NIST SRSW.
- **Lean Dimensional Analysis** — M. P. Bobbin, C. Jones, J. Velkey, T. R. Josephson, *"Formalizing Dimensional Analysis Using the Lean Theorem Prover"*, `arXiv:2509.13142`, 2025. Formalizes physical dimensions and Buckingham $\pi$ in Lean 4 with a 1D LJ case study.
- **`VCFloat2`, Kellison & Appel, `Gappa`, `FPTaylor`, & `CompCert`** — A. W. Appel & A. E. Kellison (*CPP '24*, DOI `10.1145/3636501.3636953`), A. E. Kellison & A. W. Appel (*NSV 2022*, DOI `10.1007/978-3-031-21222-2_9`), F. de Dinechin et al. (*IEEE Trans. Comput.*, 2011, DOI `10.1109/TC.2010.128`), A. Solovyev et al. (*ACM TOPLAS*, 2019, DOI `10.1145/3230733`), and X. Leroy (*Commun. ACM*, 2009, DOI `10.1145/1538788.1538814`). These establish automated floating-point roundoff verification and verified CPU compilation (`CompCert` + `VST`). `atoms` brings `FloatLib` FP error proofs and upward-rounded `ℚ` certificates to 3D biomolecular GPU MD kernels, substituting syntactic NVRTC PTX auditing in the absence of a verified CUDA compiler.
- **Delta vs `atoms`:** `atoms` combines exact-$\mathbb{R}$ AMBER/Ewald/SPME $F = -\nabla U$, $SE(3)$/$SO(3)$ symmetries, Velocity-Verlet symplecticity (`verlet_symplectic`, `verletStep_det_one`), build-time IEEE-754 Verlet NL completeness, PTX-aligned LJ FP bounds, exact-`ℚ` upward-rounded certificates, `30` concrete non-vacuity witnesses (`W-01`..`W-30`), and empirical GPU validation against OpenMM 8.6.1 `CUDA`.

---

## 3. Neighbor-List Correctness, Ewald Theory, & Production GPU Engines

- **Kim et al. (2023)** (*J. Chem. Theory Comput.*, 19(23), 8919–8929, DOI `10.1021/acs.jctc.3c00777`) show heuristic dual-list pruning misses attractive LJ pairs and crumples bilayers, motivating `atoms`'s `certifiedDeltaRound` and fail-closed rounding-margin guard.
- **Kolafa & Perram (1992)** (*Molecular Simulation*, 9(5), 351–368, DOI `10.1080/08927029208049126`) provide heuristic RMS Ewald cutoff estimates; `atoms` proves worst-case $\mathbb{Z}^3$ real/Fourier energy & force tails (`EwaldBounds.lean`, `CertifiedBounds.lean`) while quantifying the `2.97x`–`7.28x` $L_1$ runtime tradeoff vs heuristic tuning.
- **OpenMM 4/8 / AMBER `pmemd.cuda` / GROMACS / LAMMPS / DMFF / Warp** (*J. Chem. Theory Comput.* 2013, 2023; *J. Phys. Chem. B* 2024; *SoftwareX* 2015; *J. Chem. Phys.* 2020; *Comput. Phys. Commun.* 2022; GTC 2022) deliver multi-GPU production throughput and $O(N \log N)$ SPME (Essmann et al., *J. Chem. Phys.* 1995, `10.1063/1.470117`). `atoms` formalizes exact-$\mathbb{R}$ SPME (cardinal B-splines, Parseval convolution, $F = -\nabla U$) and pairs PTX-audited Warp kernels with `cuFFT` to outperform OpenMM `CUDA PME` by `1.10x`–`1.57x` across pre-equilibrated `M=750..8,000` SPC/E water (`57x`–`104x` faster than direct Ewald).

---

## 4. Explicit Scope Boundary

- **Covered (Layers 1–2):** Exact-$\mathbb{R}$ force-field gradients (open-boundary LJ/AMBER; periodic Ewald & SPME), symmetries, single-step exact-$\mathbb{R}$ Velocity-Verlet symplecticity/reversibility, `FloatLib` single-evaluation LJ PTX rounding bounds, build-time FP Verlet NL completeness + exact-$\mathbb{R}$ reuse, Ewald $\mathbb{Z}^3$/Fourier energy certificates, and `30` closed non-vacuity witnesses (`W-01`..`W-30`).
- **Not certified (Layer 3 / unverified execution TCB):** Long-term chaotic MD trajectories (`10^5+` steps, Lyapunov divergence, ensemble observables $g_{OO}(r)$, $D$, Ramachandran), multi-step reuse FP rounding, SPME mesh-truncation error, and the Warp AST lowering, `cuFFT` (`libcufft.so.11`), `CUB` radix sort, NVRTC, `ptxas`, CUDA driver, and RTX 3090 hardware stack (never claimed bug-free; validated empirically via Layer 3 and syntactic PTX inspection).
