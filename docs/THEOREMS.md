# Theorem Catalog

All 115 entries (168 audited declarations in [`lean/Audit.lean`](../lean/Audit.lean)) compile under Lean 4 v4.36.0 with zero `sorry` and standard axioms only (`propext`, `Classical.choice`, `Quot.sound`), verified by `./scripts/check_lean.sh`.

## Periodic Boundary Conditions, Lennard-Jones, Verlet & Cell Lists

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-01 | `PBC` | `minImage_neg` | Antisymmetry: $\Delta(r_j, r_i) = -\Delta(r_i, r_j)$ |
| T-02 | `PBC` | `minImage_bounded` | Component bound: $\lvert\Delta_k\rvert \le L_k / 2$ |
| T-03 | `LennardJones` | `ljForce_eq_neg_grad` | Pair force $= -\nabla_{r_i} U_{\text{LJ}}(r)$ |
| T-04 | `LennardJones` | `ljForce_newton3` | $F_{ij} = -F_{ji}$ and $\sum_i F_i = 0$ |
| T-05 | `LennardJones` | `ljEnergy_se3_invariant` | Open-boundary LJ energy $SE(3)$-invariant |
| T-06 | `Verlet` | `verlet_time_reversible` | Velocity-flipping step recovers exact initial state |
| T-07 | `Verlet` | `verlet_momentum_conserved` | $\sum F_i = 0 \implies \sum m_i v_i$ conserved |
| T-08 | `Verlet` | `verlet_symplectic`, `verletStep_det_one` | Step Jacobian satisfies $J^T \Omega J = \Omega$, $\det J = 1$ |
| T-09 | `CellList` | `cellList_pairs_eq_allPairs` | PBC 27-neighbor scan ($L_{\text{cell}} \ge r_c$) equals all cutoff pairs |
| T-10 | `CellList` | `cellList_energy_eq_naive` | Cell-list LJ energy equals $O(N^2)$ naive energy |

## AMBER Biomolecular Force Field

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-11 | `ForceField.Bonds` | `bondForce_eq_neg_grad` | Harmonic bond force $= -\nabla U_{\text{bond}}$ |
| T-12 | `ForceField.Angles` | `angleForce_eq_neg_grad` | Harmonic angle force $= -\nabla U_{\text{angle}}$ (3 atoms) |
| T-13 | `ForceField.Dihedrals` | `dihedralForce_eq_neg_grad` | 4-body dihedral force $= -\nabla U_{\text{dih}}$ (4 atoms) |
| T-14 | `ForceField.Coulomb` | `coulombForce_eq_neg_grad` | Coulomb + 1–4 force $= -\nabla U_{\text{coul}}$ |
| T-15 | `ForceField.Symmetry` | `amberEnergy_se3_invariant` | Full AMBER energy $SE(3)$-invariant |
| T-16 | `ForceField.Symmetry` | `amberForce_newton3` | Total AMBER force $\sum_i F_i = 0$ |
| T-17 | `ForceField.Symmetry` | `amberForce_so3_equivariant` | Forces rotate equivariantly under $R \in SO(3)$ |

## Direct Ewald Electrostatics

21 audited declarations in `AtomsLean.ForceField.Ewald` (5 `erfReal`/`erfcReal` + 16 Ewald energy/force/symmetry theorems).

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-18 | `ForceField.Ewald` | `ewaldRealForce_eq_neg_grad` | Real-space `erfc(αr)/r` PBC force $= -\nabla U_{\text{real}}$ |
| T-19 | `ForceField.Ewald` | `ewaldRecipForce_eq_neg_grad` | Reciprocal $k$-space Fourier force $= -\nabla U_{\text{recip}}$ |
| T-20 | `ForceField.Ewald` | `ewaldExclusionForce_eq_neg_grad` | Exclusion/1–4 (`excPbc`, $r \to 0$ limit) force $= -\nabla U_{\text{exc}}$ |
| T-21 | `ForceField.Ewald` | `ewaldDipoleForce_eq_neg_grad` | Surface dipole force $= -\nabla U_{\text{dipole}}$ |
| T-22 | `ForceField.Ewald` | `ewaldForce_eq_neg_grad` | Total Ewald force $= -\nabla U_{\text{ewald}}$ |
| T-23 | `ForceField.Ewald` | `ewaldForce_newton3` | Total Ewald $\sum_i F_i = 0$ (+ `Real`/`Recip`/`Exclusion`) |
| T-24 | `ForceField.Ewald` | `ewaldEnergy_translation_invariant` | Total tin-foil Ewald energy invariant under translation |
| T-25 | `ForceField.Ewald` | `ewaldBackground_eq_zero_of_neutral`, `ewaldDipoleForce_sum_of_neutral`, `ewaldDipoleEnergy_translation_invariant_of_neutral` | Neutral ($\sum q_i = 0$): $U_{\text{bg}}=0$, dipole $\sum F_i=0$, translation-invariant |

## Smooth Particle Mesh Ewald (SPME)

22 audited declarations in `AtomsLean.ForceField.SPME` (12 cardinal/periodic B-spline theorems + 10 exact-$\mathbb{R}$ 3D SPME energy/force/Parseval/shift theorems).

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-26 | `ForceField.SPME` | `bspline_support`, `bspline_nonneg`, `bspline_continuous` | Cardinal B-spline $M_n$ ($n \ge 2$): compact support $[0, n]$, non-negativity, continuity |
| T-27 | `ForceField.SPME` | `hasDerivAt_bspline` | Exact derivative $M_n'(u) = M_{n-1}(u) - M_{n-1}(u-1)$ everywhere on $\mathbb{R}$ ($n \ge 3$) |
| T-28 | `ForceField.SPME` | `bspline_sum_int_eq_one`, `bspline_partition_of_unity` | Cardinal B-spline partition of unity $\sum_{k \in \mathbb{Z}} M_n(u - k) = 1$ |
| T-29 | `ForceField.SPME` | `periodicBspline_nonneg`, `hasDerivAt_periodicBspline`, `periodicBspline_sum_eq_one` | Periodic B-spline non-negativity, derivative ($p \ge 3$), and partition of unity |
| T-30 | `ForceField.SPME` | `bsplineDeriv_sum_zero`, `periodicBspline_add_int`, `periodicBspline_eq_scatter` | Derivative sum zero, integer-shift periodicity, and exact $p$-point scatter equivalence ($p \le K$) |
| T-31 | `ForceField.SPME` | `spmeGrid_charge_conserved` | Charge spreading preserves total charge: $\sum_n Q(n) = \sum_i q_i$ |
| T-32 | `ForceField.SPME` | `bsplineModulusSq_nonneg`, `spmeRecipEnergy_nonneg` | Non-negativity of $\lvert b(m)\rvert^2$ and SPME reciprocal energy $U_{\text{recip}}^{\text{SPME}} \ge 0$ |
| T-33 | `ForceField.SPME` | `spmeRecipEnergy_parseval_conv` | 3D DFT Parseval equivalence between $k$-space energy and real-space grid convolution $\frac{1}{2}\sum_n Q(n)(\theta \star Q)(n)$ |
| T-34 | `ForceField.SPME` | `spmeWeightGrad_sum_zero`, `spmeConstPotential_force_zero` | Weight-gradient sum zero and zero force under constant grid potential |
| T-35 | `ForceField.SPME` | `spmeRecipEnergy_grid_shift_invariant`, `spmeEnergy_total_grid_shift_invariant` | Invariance of reciprocal and total SPME energy under integer grid-spacing translations |
| T-36 | `ForceField.SPME` | `spmeRecipForce_eq_neg_grad` | Exact SPME reciprocal gather force $= -\nabla U_{\text{recip}}^{\text{SPME}}$ ($p \ge 3$) |
| T-37 | `ForceField.SPME` | `spmeEnergy_total_eq_neg_grad` | Total SPME force (real + reciprocal + exclusion + dipole) $= -\nabla U_{\text{SPME}}$ |

## Certified Periodic Verlet Neighbor List

18 audited declarations in `AtomsLean.NeighborList` (10 exact-$\mathbb{R}$ + 8 `FloatLib` IEEE-754 floating-point theorems).

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-38 | `NeighborList` | `minImage_triangle_disp` | Unconditional PBC min-image triangle inequality across arbitrary wraps |
| T-39 | `NeighborList` | `verletOverflowCount_eq_zero_iff`, `verletCandList_nodup` | `overflowCount = 0` iff all candidate lists fit `maxNeighbors`; `Nodup` |
| T-40 | `NeighborList` | `verletBuild_complete`, `verletBuild_complete_rc` | Completeness up to `rList - deltaRound` under cell/cutoff slack `deltaRound` & `overflow = 0` |
| T-41 | `NeighborList` | `verletReuse_complete_of_disp` | Multi-step reuse completeness under pairwise PBC displacement $\le r_{\text{skin}} - \delta_r$ |
| T-42 | `NeighborList` | `add_le_top2DispSum`, `verletReuse_complete_of_top2`, `verletReuse_complete_of_maxDisp` | Certified reuse via top-2 sum $d_1 + d_2 \le r_{\text{skin}} - \delta_r$ or $2 \max d_i$ |
| T-43 | `NeighborList` | `verletLJEnergy_eq_naive` | Complete Verlet neighbor LJ energy equals $O(N^2)$ `naivePBCLJEnergy` |
| T-44 | `NeighborList` | `wrap1dModel_error` | `wrap1dModel` maps bounded `x` into $[0, L)$ within `wrapAxisErr + u * L` |
| T-45 | `NeighborList` | `cell1DModel_perturb` | `cell1DModel` equals exact `cell1D` within `cellAxisDeltaRound` under PBC |
| T-46 | `NeighborList` | `cellOfModel_perturbBound` | `cellDeltaRound3D ≤ delta` implies `CellPerturbBound` |
| T-47 | `NeighborList` | `minImage1DModel_error` | 1D `minImage` error $\le \text{minImageAxisErr}$ (`div` & `mul invL`) |
| T-48 | `NeighborList` | `cutoffScreenModel_bound` | `certifiedDeltaRound ≤ delta` implies `CutoffScreenBound` for `cutoffAcceptPtx` |
| T-49 | `NeighborList` | `verletBuildFP_complete` | End-to-end IEEE-754 Verlet NL completeness under `certifiedDeltaRound ≤ deltaRound` |
| T-50 | `NeighborList` | `verletBuildFP_complete_binary32` | `binary32` ($u=2^{-24}$, $\eta=2^{-150}$, `useDiv=false`) FP completeness |
| T-51 | `NeighborList` | `verletBuildFP_complete_binary64` | `binary64` ($u=2^{-53}$, $\eta=2^{-1075}$, `useDiv=true`) FP completeness |

## IEEE-754 Lennard-Jones Force Error Bounds

12 audited declarations in `AtomsLean.LJFloatError` built on `lean-dojo/FloatLib` v4.1.0 (rev `d24844f`).

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-52 | `LJFloatError` | `ljPairForceEval_error` | Schedule-polymorphic `IsLJPairForceEval` (unfused, FMA, PTX) Euclidean error $\le \text{ljForceErrorBound}$ |
| T-53 | `LJFloatError` | `ljPairForceUnfused_error` | Unfused `ljPairForceUnfused` Euclidean error $\le \text{ljForceErrorBound}$ |
| T-54 | `LJFloatError` | `ljPairForceFma_error` | FMA-contracted `ljPairForceFma` Euclidean error $\le \text{ljForceErrorBound}$ |
| T-55 | `LJFloatError` | `ljPairForce_error_binary32` | `binary32` ($u=2^{-24}$, $\eta=2^{-150}$, $r_d=0$, $r_{s2}=2u$) pair bound |
| T-56 | `LJFloatError` | `ljPairForce_error_binary64` | `binary64` ($u=2^{-53}$, $\eta=2^{-1075}$, $r_d=0$, $r_{s2}=2u$) pair bound |
| T-57 | `LJFloatError` | `ljPairForce_diffPos_error_binary32` | `binary32` pair bound with $d = r_j - r_i$ subtraction rounding ($r_d=2^{-24}$) |
| T-58 | `LJFloatError` | `ljPairForce_diffPos_error_binary64` | `binary64` pair bound with $d = r_j - r_i$ subtraction rounding ($r_d=2^{-53}$) |
| T-59 | `LJFloatError` | `ljTotalForce_error` | Multi-neighbor ($M$ terms) left-to-right `Model.add` accumulation error $\le \text{ljMultiForceErrorBound}$ |
| T-60 | `LJFloatError` | `ljPairForcePtx_error` | Emitted PTX `ljPairForcePtx` (`wp.dot` `yxz`, `sr2*sr4`, `fma(sr6,sr6,sr12)`, `eps*24`) pair bound |
| T-61 | `LJFloatError` | `ljTotalForceAccum_error` | Schedule-polymorphic `IsLJAccumStep` (`sub+mul` / `fma`) $M$-neighbor bound $\le \text{ljMultiForceErrorBound}$ |
| T-62 | `LJFloatError` | `ljTotalForceFma_error` | SASS FMA contraction `fma(-coeff, d, fi)` $M$-neighbor bound $\le \text{ljMultiForceErrorBound}$ |
| T-63 | `LJFloatError` | `ljTotalForceSubMul_error` | Emitted PTX `sub(fi, mul(d, coeff))` $M$-neighbor bound $\le \text{ljMultiForceErrorBound}$ |

## Ewald Truncation Bounds & Parameter Selection

12 audited declarations in `AtomsLean.ForceField.EwaldBounds`.

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-64 | `ForceField.EwaldBounds` | `erfcReal_eq_integral_Ioi` | Integral representation $\mathrm{erfc}(x) = \frac{2}{\sqrt{\pi}} \int_x^\infty e^{-t^2}\,dt$ |
| T-65 | `ForceField.EwaldBounds` | `erfcReal_pos` | Strict positivity $\mathrm{erfc}(x) > 0$ for all $x \in \mathbb{R}$ |
| T-66 | `ForceField.EwaldBounds` | `erfcReal_antitone` | Antitonicity $x \le y \implies \mathrm{erfc}(y) \le \mathrm{erfc}(x)$ |
| T-67 | `ForceField.EwaldBounds` | `erfcReal_le_exp` | Gaussian bound $\mathrm{erfc}(x) \le e^{-x^2}$ for $x \ge 0$ |
| T-68 | `ForceField.EwaldBounds` | `erfcReal_le_mills` | Mills bound $\mathrm{erfc}(x) \le \frac{e^{-x^2}}{\sqrt{\pi}\, x}$ for $x > 0$ |
| T-69 | `ForceField.EwaldBounds` | `ewaldRealTailEnergy_bound` | Primary-cell real-space omitted tail energy $\lvert U_{\text{real}}^{\text{tail}}\rvert \le \text{realM0Bound}$ |
| T-70 | `ForceField.EwaldBounds` | `ewaldRealLatticeTail_bound` | Full infinite $\mathbb{Z}^3$ periodic lattice real-space tail $\lvert U_{\text{real}}^{\mathbb{Z}^3,\text{tail}}\rvert \le \text{realFullBound}$ |
| T-71 | `ForceField.EwaldBounds` | `ewaldRealTailForce_bound` | Real-space tail force norm $\lVert F_{\text{real},i}^{\text{tail}}\rVert \le \text{realTailForceBound}$ |
| T-72 | `ForceField.EwaldBounds` | `ewaldRecipTailEnergy_bound` | Omitted $\mathbb{Z}^3 \setminus \text{boxKVecs}$ Fourier tail energy $\lvert U_{\text{recip}}^{\text{tail}}\rvert \le \text{recipTruncBound}$ |
| T-73 | `ForceField.EwaldBounds` | `ewaldRecipTailForce_bound` | Reciprocal tail force norm $\lVert F_{\text{recip},i}^{\text{tail}}\rVert \le \text{recipTailForceBound}$ |
| T-74 | `ForceField.EwaldBounds` | `chooseEwaldParams_certified` | Parameter selector satisfies $\text{realBound} + \text{recipBound} \le \text{tol}$ |
| T-75 | `ForceField.EwaldBounds` | `chooseEwaldParams_ewald_error_le` | Combined omitted lattice real + Fourier truncation $\lvert U_{\text{tail}}\rvert \le \text{tol}$ |

## Certified Executable Bound Evaluators

10 audited declarations in `AtomsLean.CertifiedBounds`.

| ID | Module | Declaration(s) | Statement |
|---|---|---|---|
| T-76 | `CertifiedBounds` | `roundRat_binary64_up_ge` | Finite upward-rounded `roundRatUp64 q` satisfies $(q:\mathbb{R}) \le \text{toReal}$ |
| T-77 | `CertifiedBounds` | `ljForceErrorBoundCert_ge` | Rational `ljForceErrorBoundCert` (with `sqrt3Upper`) $\ge \text{ljForceErrorBound}$ |
| T-78 | `CertifiedBounds` | `ljMultiForceErrorBoundCert_ge` | Rational `ljMultiForceErrorBoundCert` $\ge \text{ljMultiForceErrorBound}$ |
| T-79 | `CertifiedBounds` | `ljPairForceEval_error_cert` | End-to-end `IsLJPairForceEval` error $\le \text{toReal}(\text{roundRatUp64 } B_{\text{pair}})$ |
| T-80 | `CertifiedBounds` | `ljTotalForceAccum_error_cert` | End-to-end $M$-neighbor LJ error $\le \text{toReal}(\text{roundRatUp64 } B_{\text{multi}})$ |
| T-81 | `CertifiedBounds` | `realFullBoundCert_ge` | Certified interval `realFullBoundCert` $\ge \text{realFullBound}$ |
| T-82 | `CertifiedBounds` | `recipSlabCert_ge` | Certified interval `recipSlabCert` $\ge \text{recipSlabOf}$ |
| T-83 | `CertifiedBounds` | `recipTruncBoundCert_ge` | Certified interval `recipTruncBoundCert` $\ge \text{recipTruncBound}$ |
| T-84 | `CertifiedBounds` | `chooseEwaldParamsCert_certified` | Constructive `chooseEwaldParamsCert` dominates real/recip bounds with sum $\le \text{tol}$ |
| T-85 | `CertifiedBounds` | `chooseEwaldParamsCert_ewald_error_le` | End-to-end Ewald lattice + Fourier truncation $\lvert U_{\text{tail}}\rvert \le \text{realBound}+\text{recipBound} \le \text{tol}$ |

## Non-Vacuity Witnesses

30 closed zero-hypothesis theorems in `AtomsLean.Witnesses` discharging every precondition of the main theorems on concrete instances.

| ID | Module | Declaration(s) | Witnessed Target Theorem & Concrete Instance |
|---|---|---|---|
| W-01 | `Witnesses` | `witness_verletBuild_complete` | `verletBuild_complete` ($N=2$, $L=12$, $3^3$ grid, $r_c=5/2$, $r_{\text{skin}}=1/2$, $\delta_r=10^{-3}$) |
| W-02 | `Witnesses` | `witness_certifiedDeltaRound_binary32` | `certifiedDeltaRound` `binary32` positivity & margin ($L=16$, $4^3$ grid, $r_{\text{list}}=3$, $X_{\max}=2$, `useDiv=false`) |
| W-03 | `Witnesses` | `witness_certifiedDeltaRound_binary64` | `certifiedDeltaRound` `binary64` positivity & margin ($L=16$, $4^3$ grid, $r_{\text{list}}=3$, $X_{\max}=2$, `useDiv=true`) |
| W-04 | `Witnesses` | `witness_verletBuildFP_complete` | `verletBuildFP_complete` (`FloatFormat.binary32`, parametric `useDiv : Bool`, $N=2$, $L=16$, $4^3$ grid, $r_c=2$, $r_{\text{skin}}=1$, $\delta_r=10^{-3}$) |
| W-05 | `Witnesses` | `witness_verletBuildFP_complete_binary32` | `verletBuildFP_complete_binary32` ($N=2$, $L=16$, $4^3$ grid, $r_c=2$, $r_{\text{skin}}=1$, `useDiv=false`, $u=2^{-24}$, $\delta_r=10^{-3}$) |
| W-06 | `Witnesses` | `witness_verletBuildFP_complete_binary64` | `verletBuildFP_complete_binary64` ($N=2$, $L=16$, $4^3$ grid, $r_c=2$, $r_{\text{skin}}=1$, `useDiv=true`, $u=2^{-53}$, $\delta_r=10^{-3}$) |
| W-07 | `Witnesses` | `witness_ljPairForce_error_binary32` | `ljPairForce_error_binary32` (`d = ⟨2, 0, 0⟩`, $\varepsilon=\sigma=1$) |
| W-08 | `Witnesses` | `witness_ljPairForce_error_binary64` | `ljPairForce_error_binary64` (`d = ⟨2, 0, 0⟩`, $\varepsilon=\sigma=1$) |
| W-09 | `Witnesses` | `witness_ljPairForce_diffPos_error_binary32` | `ljPairForce_diffPos_error_binary32` (Sterbenz `Model.sub 4 2`, `binary32`) |
| W-10 | `Witnesses` | `witness_ljPairForce_diffPos_error_binary64` | `ljPairForce_diffPos_error_binary64` (Sterbenz `Model.sub 4 2`, `binary64`) |
| W-11 | `Witnesses` | `witness_ljPairForcePtx_error` | `ljPairForcePtx_error` (`yxz` `wp.dot` FMA PTX schedule, `binary32`) |
| W-12 | `Witnesses` | `witness_ljTotalForce_error` | `ljTotalForce_error` ($M=2$ left-fold `Model.add`, `binary32`) |
| W-13 | `Witnesses` | `witness_ljTotalForceFma_error` | `ljTotalForceFma_error` ($M=2$ SASS `fma(-coeff, d, acc)`, `binary32`) |
| W-14 | `Witnesses` | `witness_ljTotalForceSubMul_error` | `ljTotalForceSubMul_error` ($M=2$ PTX `sub(acc, mul(d, coeff))`, `binary32`) |
| W-15 | `Witnesses` | `witness_ljForceErrorBoundCert_ge` | `ljForceErrorBoundCert_ge` (`binary32` rational upper bound vs real formula) |
| W-16 | `Witnesses` | `witness_ljMultiForceErrorBoundCert_ge` | `ljMultiForceErrorBoundCert_ge` ($M=12$ rational multi-neighbor certificate) |
| W-17 | `Witnesses` | `witness_realFullBoundCert_ge` | `realFullBoundCert_ge` ($L=3$, $k_e=1$, $\alpha=3$, $r_c=1$, $Q_1=2$, $Q_2=2$) |
| W-18 | `Witnesses` | `witness_recipSlabCert_ge` | `recipSlabCert_ge` (concrete Fourier slab upper bound: $k_e=1$, $V=27$, $Q_1=2$, $\lambda=3$, $k_{\max}=4$) |
| W-19 | `Witnesses` | `witness_recipTruncBoundCert_ge` | `recipTruncBoundCert_ge` (concrete Fourier truncation bound: $L=3$, $k_e=1$, $\alpha=3$, $Q_1=2$, $k_{\max}=(4,4,4)$) |
| W-20 | `Witnesses` | `witness_chooseEwaldParams_ewald_error_le` | `chooseEwaldParams_ewald_error_le` ($N=2$, $L=3$, $q=![1,-1]$, $Q_2=2$, $r_c=1$, $\text{tol}=10^{-3}$, `k_max = chosen.2.1`) |
| W-21 | `Witnesses` | `witness_chooseEwaldParamsCert_ewald_error_le` | `chooseEwaldParamsCert_ewald_error_le` (constructive `ℚ` Ewald tail witness: $N=2$, $L=3$, $q=![1,-1]$, $r_c=1$, $\text{tol}=10^{-3}$) |
| W-22 | `Witnesses` | `witness_dihedralForce_eq_neg_grad` | `dihedralForce_eq_neg_grad` (non-collinear 4-atom geometry, $F = -\nabla U$) |
| W-23 | `Witnesses` | `witness_ewaldForce_eq_neg_grad` | `ewaldForce_eq_neg_grad` ($N=3$, $q=![1,-2,1]$, exclusion `(0,1)`, 1–4 pair `(1,2)`, $r_c=4 < 10/2$) |
| W-24 | `Witnesses` | `witness_verlet_symplectic` | `verlet_symplectic` (3D harmonic oscillator $U(q)=\frac{1}{2}(q \cdot q)$, $F(q)=-q$, $m=1$, $\Delta t=0.1$) |
| W-25 | `Witnesses` | `witness_ljPairForceEval_error_cert` | `ljPairForceEval_error_cert` (`d=⟨2,0,0⟩`, $\varepsilon=\sigma=1$, `binary32`, proven `roundRatUp64` finiteness) |
| W-26 | `Witnesses` | `witness_ljTotalForceAccum_error_cert` | `ljTotalForceAccum_error_cert` (co-directional $M=2$ sum, `binary32`, proven `roundRatUp64` finiteness) |
| W-27 | `Witnesses` | `witness_verletReuse_complete_of_top2` | `verletReuse_complete_of_top2` ($N=2$, $L=12$, atoms crossing periodic wrap $x=0/12$) |
| W-28 | `Witnesses` | `witness_bspline_order4_5_partition_deriv` | Cardinal B-spline orders 4 & 5 (`bspline_partition_of_unity`, `hasDerivAt_bspline`) |
| W-29 | `Witnesses` | `witness_spmeRecipForce_eq_neg_grad` | `spmeRecipForce_eq_neg_grad` ($N=2$, $4^3$ mesh, order 4, $q=![1,-1]$) |
| W-30 | `Witnesses` | `witness_spmeEnergy_total_eq_neg_grad` | `spmeEnergy_total_eq_neg_grad` ($N=3$, $4^3$ mesh, order 4, exclusion `(0,1)` + 1–4 pair `(1,2)`) |
