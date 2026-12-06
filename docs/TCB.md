# Trusted Computing Base & Verification Architecture

**Scope:** A GPU-accelerated molecular dynamics engine with machine-checked force-field specifications, formally proven numerical error bounds, certified bound evaluators, and conditionally certified neighbor-search algorithms.

Guarantees are separated into three layers: exact-$\mathbb{R}$ Lean 4 proofs, IEEE-754 `Model` / analytic truncation bounds + certified `ℚ` evaluators, and empirical GPU/OpenMM/statistical validation + automated CUDA PTX inspection. **NVIDIA Warp AST lowering, `cuFFT` (`libcufft.so.11`), `CUB` radix sort, NVRTC, `ptxas` PTX-to-SASS lowering, CUDA drivers, and RTX 3090 hardware are unverified and are never claimed bug-free.**

## 1. Layer 1 — Exact-$\mathbb{R}$ Lean 4 Proofs

Audited by `lean/Audit.lean` and `./scripts/check_lean.sh`: **`168/168` declarations** across **17 modules**, **`0` `sorry`**, standard axioms only (`propext`, `Classical.choice`, `Quot.sound`).

| Namespace / Module | Decls | Exact-$\mathbb{R}$ Properties Proved |
|---|---:|---|
| `AtomsLean` | 1 | Public audit sanity export (`AtomsLean.pair_symm`) |
| `PBC` | 2 | Minimum-image antisymmetry (`minImage_neg`), component bound $\lvert\Delta_k\rvert \le L_k/2$ (`minImage_bounded`) |
| `LennardJones` | 3 | $F = -\nabla U$ (`ljForce_eq_neg_grad`), Newton's 3rd law, open-boundary $SE(3)$ invariance |
| `Verlet` | 4 | Time-reversibility, momentum conservation, exact symplecticity $J^T\Omega J = \Omega$, $\det J = 1$ (`verletStep_det_one`) |
| `CellList` | 2 | 27-neighbor PBC cell scan equals $O(N^2)$ pair sum & energy ($L_{\text{cell}} \ge r_c$) |
| `NeighborList` | 18 | Buffered Verlet NL completeness under `deltaRound`, unconditional PBC crossings (`minImage_triangle_disp`), `top2`/`maxDisp` reuse, `overflowCount = 0`, `verletLJEnergy_eq_naive`, plus `FloatLib` IEEE-754 `certifiedDeltaRound` completeness (`binary32`/`binary64`) |
| `ForceField.Bonds` | 5 | Harmonic bond $F = -\nabla U$, $SE(3)$ invariance, $\sum F_i = 0$ |
| `ForceField.Angles` | 5 | 3-body harmonic angle $F = -\nabla U$, collinearity safety, symmetry |
| `ForceField.Coulomb` | 5 | Pairwise Coulomb + 1–4 scaling/exclusions $F = -\nabla U$, symmetry |
| `ForceField.Dihedrals` | 6 | 4-body periodic torsion $F = -\nabla U$, collinearity guard, symmetry |
| `ForceField.Symmetry` | 10 | Combined AMBER $SE(3)$ invariance, $SO(3)$ force equivariance, $\sum F_i = 0$ |
| `ForceField.Ewald` | 21 | `erfReal`/`erfcReal` calculus + Ewald real/recip/excl/dipole $F = -\nabla U$, $\sum F_i = 0$, neutrality |
| `ForceField.SPME` | 22 | Cardinal/periodic B-splines ($n \ge 3$ `hasDerivAt_bspline`, partition of unity), 3D DFT Parseval convolution, charge conservation, grid-shift invariance, reciprocal & total SPME $F = -\nabla U$ |
| `LJFloatError` | 12 | IEEE-754 `Model` LJ force error bounds (`binary32`, `binary64`, unfused/FMA/PTX `IsLJPairCoeffEval`, `mul+sub` & `fma` $M$-neighbor accumulation) |
| `ForceField.EwaldBounds` | 12 | `erfcReal` Mills/exp bounds, $\mathbb{Z}^3$ real & Fourier tail bounds, `chooseEwaldParams_certified` |
| `CertifiedBounds` | 10 | Certified exact-`ℚ` / `FloatLib.Numerics.Enclosure` evaluators (`ljForceErrorBoundCert`, `ljMultiForceErrorBoundCert`, `realFullBoundCert`, `recipSlabCert`, `chooseEwaldParamsCert`) & `roundRatUp64` upward rounding |
| `Witnesses` | 30 | Closed zero-hypothesis non-vacuity witnesses (`W-01`..`W-30`) instantiating Verlet NL/reuse, symplectic Verlet, LJ FP/PTX/cert, certified `ℚ`, dihedral, Ewald ($N=3$), and SPME B-spline/force ($N=2,3$) theorems |

## 2. Layer 2 — Certified IEEE-754 `Model` & Analytic Ewald Bounds

### 2.1 `FloatLib` IEEE-754 Bounds (`LJFloatError.lean`, `NeighborList.lean`)
- Dependency: `lean-dojo/FloatLib` `v4.1.0` (rev `d24844f039320a024c7548f992920562d9a71a60`).
- Import surface (`LJFloatError.lean:5-10`, `NeighborList.lean:8-15`): `Format.Catalog`, `Analysis.StandardModel`, `Analysis.MixedError`, `Model.Instances`, `Arithmetic.SignedSemantics.Subtraction`, `DirectedSemantics.Exact`, plus `Operations.Proof.RoundToIntegral.Real` & `IntervalSemantics.Order` (`NeighborList.lean`). Zero `NativeFPU.Unchecked`, `Tactic.Roundoff`, `MixedError.Rounding`, `IEEE754.Native.Half`, `unsafe`, `@[extern`, `implemented_by`, or `native_decide`.
- LJ force bounds (`LJFloatError.lean`): covers `binary32` ($u = 2^{-24}$, $\eta = 2^{-150}$) and `binary64` ($u = 2^{-53}$, $\eta = 2^{-1075}$), unfused, FMA, and PTX-reconciled schedules (`IsLJPairCoeffEval`, `ljPairForcePtx` with `wp.dot` `yxz` FMA, `sr2 * sr4`, `fma.rn(sr6, sr6, sr12)`, `eps * 24`), `scalar_t(sig*sig)` casting ($r_{s2} = 2u$), direct difference $d = r_j - r_i$ ($r_d \in \{0, u\}$), and left-to-right $M$-neighbor accumulation covering `Model.add` (`ljTotalForce_error`), PTX `sub(fi, mul(d, coeff))` (`ljTotalForceSubMul_error`), and `ptxas` SASS `fma(-coeff, d, fi)` (`ljTotalForceFma_error` / `ljTotalForceAccum_error`).
- Neighbor-list rounding margin (`NeighborList.lean`): models `wrap1dModel`, `cell1DModel`, `minImage1DDivModel` (`f64` $d/L$), `minImage1DMulModel` (`f32` $d \cdot L^{-1}$), and `cutoffAcceptPtx` (`wp.dot(d, d) <= r_list2`), proving closed-form `certifiedDeltaRound` implies `CellPerturbBound`, `CutoffScreenBound`, and `verletBuildFP_complete_{binary32,binary64}` whenever $\max_i \|r_i\|_\infty \le X_{\max}$ and operations stay finite. Python `certified_delta_round` evaluates this exact rational bound (`Fraction` + upward `math.nextafter`), enforced on GPU via `max_abs_coord_kernel` and `check_displacement_kernel` bit-2 budget checks.

### 2.2 Analytic Ewald Truncation Bounds (`ForceField/EwaldBounds.lean`)
- Proves `erfcReal` integral representation, strict positivity, antitonicity, Gaussian bound $\mathrm{erfc}(x) \le e^{-x^2}$ ($x \ge 0$), and Mills bound $\mathrm{erfc}(x) \le e^{-x^2}/(\sqrt{\pi}\, x)$ ($x > 0$).
- Bounds omitted $\mathbb{Z}^3$ real-space lattice energy/forces and $\mathbb{Z}^3 \setminus \text{boxKVecs}$ reciprocal energy/forces, proving `chooseEwaldParams_ewald_error_le`: $\text{realBound} + \text{recipBound} \le \text{tol}$.

### 2.3 Certified Bound Evaluators & Binary64 Reference Evaluators (`CertifiedBounds.lean`, `Oracle.lean`, `src/atoms/ewald.py`)
- `lj_fp_bound` (`ljForceErrorBoundCert`, `ljMultiForceErrorBoundCert`) and `choose_ewald_params` (`realFullBoundCert`, `recipSlabCert`, `recipTruncBoundCert`, `chooseEwaldParamsCert`) decode `binary64` inputs to exact `ℚ` via `Model.ofNatBits` + `Model.toRat?`, evaluate certified `ℚ` / `FloatLib.Numerics.Enclosure` bounds (`piQuarter`, `sqrtPointBounds`, `BinaryGrid.{exp,log}` plus `100!/b^100` tail for `b > 1200`), and round outputs strictly upward via `roundRatUp64` (`Model.AlgebraicRounding.roundRat .binary64 .up`, failing closed on overflow) alongside exact `*_rat` strings verified in `src/atoms/oracle.py` (`Fraction` + `math.nextafter(+inf)`).
- `src/atoms/ewald.py` (`choose_ewald_params`) mirrors the `0.499 * tol` / `0.998 * tol` selector with `80`-digit `Decimal` outward-rounded upper bounds (`ROUND_CEILING`/`ROUND_FLOOR` + `nextafter(+inf)`) and `DBL_MIN = 2.2250738585072014e-308` normal-float guards.
- `atoms-oracle` physics evaluators (`lj_eval`, `lj_cell_eval`, `verlet_neighbors`, `lj_verlet_eval`, `amber_eval`, `ewald_eval`, `spme`, `verlet_step`) remain **executable binary64 reference evaluators**, not themselves refined through `FloatLib`.

### 2.4 Compiled PTX Instruction Audit (`scripts/audit_ptx.py`, `docs/PTX_AUDIT.md`)
- Audits NVRTC-emitted `.sm86.ptx` via `wp.compile_aot_module(..., use_ptx=True)` across all 8 core modules: `atoms_lj_{f32,f64}`, `atoms_neighbor_list_{f32,f64}`, `atoms_pbc_{f32_mul,f64_div}`, and `atoms_spme_{f32,f64}`.
- Enforces `fast_math=False`, `fuse_fp=True`, `.address_size 64`, `0` `.approx`, `0` `.ftz` (IEEE subnormals preserved), `0` `div.full`, `0` `rsqrt`, `0` forward `rcp`, `div.rn`, `fma.rn` (`wp.dot`, `2*sr12`, Horner B-spline/Hermite `H(r^2)`), `sqrt.rn`, `add.rz`+`cvt.rzi` (`wp.round`), `cvt.rmi` (`wp.floor`), and sequential `mul+sub` force accumulation before post-loop `st.global`.
- `cuFFT` (`libcufft.so.11`), `CUB` radix sort, and `atoms_spme_water_bonded_{f32,f64}` (`wp.acos`) are outside the AOT PTX audit and live in the unverified execution TCB.

## 3. Layer 3 — Empirical Verification Stack

| Layer | Coverage | Purpose |
|---|---|---|
| Differential & AD tests (`tests/test_*`) | Warp `f32`/`f64` (`cpu`/`cuda:0`) vs `atoms-oracle` & `wp.Tape` AD | Detects codegen, sign, indexing, and reduction bugs |
| External physics baselines (`tests/test_nist_*`, `test_openmm_*`) | 4 NIST Argon, 4 NIST SPC/E, OpenMM 8.6.1 Ala2 & water | Validates physical units, conventions, and energy terms |
| Adversarial differential fuzzer (`tests/fuzz/`) | 8 pathological geometry families + `ddmin` shrinker (`2,200` OpenCL cases) | Stresses boundary/collinear/subnormal/PBC corner cases |
| Statistical MD suite (`benchmarks/bench_validation_md.py`) | Long NVE, $\Delta t^2$ scaling, SPC/E $g_{OO}(r)$ & $D$, Ala2 $(\phi,\psi)$, FP quantiles | Validates ensemble sampling, conservation, and `lj_fp_bound` |
| Mutation testing (`benchmarks/bench_mutation.py`) | 34 single-site semantic mutants across all 8 `src/atoms/*.py` modules | Verifies test suite kills injected bugs (`34/34`, 100%) |

## 4. Explicit Proof Assumptions & Known Caveats

| # | Scope | Assumption / Caveat | Practical Mitigation |
|---|---|---|---|
| 1 | Verlet NL `X_max` precondition (`neighbor_list.py`) | `certified_delta_round` dynamically computes Lean's exact rational rounding margin from GPU `max_abs_coord`; the runtime guard auto-expands `delta_round` within `r_skin` (preserving `certified_max_abs_coord` headroom) and raises `ValueError` fail-closed whenever `certified_delta_round > r_skin` or on `NaN`/`Inf` | Keep `wrap_positions=True`, increase `r_skin`, or use `float64` for large unwrapped coordinates |
| 2 | LJ FP bound (`LJFloatError.lean:1138`) | `ljPairForce_diffPos_error_*` assumes direct subtraction $d = r_j - r_i$ without periodic wrapping ($a_d = 0$); PBC-wrapped pairs add $O(u L)$ error ($a_d > 0$) | Keep $u L \ll \text{safety margin}$ or account for $a_d$ |
| 3 | Unshifted LJ cutoff (`shifted=False`) | `IsLJPairForceEval` bounds pair arithmetic strictly inside $(0, r_c)$, excluding the $O(u r_c)$ boundary where exact vs float $r^2 \le r_c^2$ predicates can flip | Avoid relying on pointwise $r \approx r_c$ predicate parity in `f32` |
| 4 | Certified LJ FP bound (`CertifiedBounds.lean`) | `ljForceErrorBoundCert` / `ljMultiForceErrorBoundCert` evaluate exact `ℚ` bounds with `sqrt3Upper` and round strictly upward via `roundRatUp64` (`Oracle.lean` + `oracle.py`), eliminating downward-rounding float gaps | Fail-closed `OracleError` if bound overflows `binary64` max |
| 5 | Certified Ewald selector (`CertifiedBounds.lean`, `ewald.py`) | `chooseEwaldParamsCert` uses `FloatLib` `Interval ℚ` (`piQuarter`, `sqrtPointBounds`, `BinaryGrid.{exp,log}`) + `roundRatUp64` (`ewald.py` matches via 80-digit `Decimal` outward rounding); `DBL_MIN` normal-float guards retained for extreme-scale inputs | Keep physical units / `coulomb_const >= 1.0`; use `atoms.oracle.choose_ewald_params` for Lean-certified selection |
| 6 | Symplecticity vs $\Delta t$ (`Verlet.lean:337`) | `verlet_symplectic` proves $\det J = 1$ over exact $\mathbb{R}$ for smooth gradients; symplecticity does **not** bound energy for arbitrary $\Delta t$, and FP rounding (`f32`) breaks exact symplecticity | Choose $\Delta t$ within stability limit; use `f64` for tight long-NVE conservation |
| 7 | Dihedral collinearity (`Dihedrals.lean:1033`) | `nb2_sq, m_sq, n_sq > 1e-280` (`f64`) / `1e-30` + `1e-24` relative floor (`f32`) zero forces near collinearity to prevent $1/m^2$ overflow | Documented parity floor matched across Lean & Warp |
| 8 | GPU runtime & hardware | NVRTC PTX is audited syntactically (`docs/PTX_AUDIT.md`, 8/8 modules); Warp AST lowering, `cuFFT` (`libcufft.so.11`), `CUB` sort, `atoms_spme_water_bonded_{f32,f64}`, `ptxas` SASS lowering, CUDA driver, and RTX 3090 hardware remain outside the formally verified boundary (part of the unverified execution TCB) | Validated by `scripts/audit_ptx.py` (PTX) & Layers 2–3 (runtime) |
| 9 | Long-term chaotic trajectories & ensemble observables | Layer 1–2 guarantees cover single-step force/Ewald/SPME/NL evaluations and single-step exact-$\mathbb{R}$ symplecticity only; multi-step Lyapunov trajectory divergence, accumulated FP trajectory drift over $10^5+$ steps, and thermodynamic/dynamical observables ($g_{OO}(r)$, $D$, Ramachandran) are **not** formally certified | Validated empirically via Layer 3 (`benchmarks/bench_validation_md.py`: `200 ps` Argon & SPME NVE vs OpenMM CUDA, $\Delta t^2$ scaling, $K=5$ SPME & Ewald SPC/E, `48 ns` Ala2) |
| 10 | SPME mesh truncation & `f32` Hermite `H(r^2)` | `ForceField.SPME` proves exact-$\mathbb{R}$ B-spline/Parseval/$F = -\nabla U$ identities for any fixed mesh; mesh discretization error vs infinite Ewald and `f32` bit-indexed Hermite `H(r^2)` table rounding are validated empirically rather than via `FloatLib` | Cross-checked vs `atoms-oracle spme`, OpenMM `Reference`/`CUDA` PME, fast-path FP quantiles, $K=5$ SPME RDF/$D$, and `200 ps` SPME NVE |

## 5. Trusted Computing Base (TCB) Inventory

| Component | Version / Revision | Role in TCB |
|---|---|---|
| Lean 4 kernel & elaborator | `leanprover/lean4:v4.36.0` | Checks all 168 audited proofs and axiom usage |
| `mathlib4` | `v4.36.0` (`fc4f59e5`) | Real analysis, measure/integral, linear algebra foundations |
| `lean-dojo/FloatLib` | `v4.1.0` (`d24844f0`) | IEEE-754 `StandardModel` & `MixedError` formalization |
| `lean/Audit.lean` + `scripts/check_lean.sh` | Repo HEAD | Automated `#print axioms` and zero-`sorry` gate |
| `atoms-oracle` (`lean/AtomsLean/Oracle.lean`) | Repo HEAD | Binary64 JSON reference evaluator (`11` commands incl. `spme`) + bit-exact `Float.toBits` serializer |
| Python / Warp / `cuFFT` / OpenMM / CUDA stack | Python 3.13, Warp 1.19.0, `libcufft.so.11` (11.4.1), OpenMM 8.6.1, CUDA 13.4/13.0 | Unverified execution & reference engine; tested empirically |
