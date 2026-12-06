module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import Std.Data.HashSet
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.ForceField.Coulomb

open AtomsLean

/-- Coulomb force-field parameters with per-atom charges, exclusions, and 1–4 scaling. -/
structure CoulombParams (N : ℕ) (α : Type*) where
  ke : α
  charges : Fin N → α
  excluded : Fin N → Fin N → Bool
  is14 : Fin N → Fin N → Bool
  scale14 : α

/-- Symmetric boolean pair relation built from an explicit pair list. -/
def pairRelOfList {N : ℕ} (pairs : List (Fin N × Fin N)) (i j : Fin N) : Bool :=
  pairs.any (fun p => (p.1 == i && p.2 == j) || (p.1 == j && p.2 == i))

def isExcluded {N : ℕ} {α : Type*} (p : CoulombParams N α) (i j : Fin N) : Bool :=
  p.excluded i j || p.excluded j i

def isPair14 {N : ℕ} {α : Type*} (p : CoulombParams N α) (i j : Fin N) : Bool :=
  p.is14 i j || p.is14 j i

/-- Effective electrostatic pair weight: `0` if excluded, `scale14` if 1–4, else `1`. -/
def pairScale {N : ℕ} (p : CoulombParams N ℝ) (i j : Fin N) : ℝ :=
  if isExcluded p i j then 0 else if isPair14 p i j then p.scale14 else 1

theorem isExcluded_symm {N : ℕ} {α : Type*} (p : CoulombParams N α) (i j : Fin N) :
    isExcluded p i j = isExcluded p j i := by
  unfold isExcluded
  exact Bool.or_comm _ _

theorem isPair14_symm {N : ℕ} {α : Type*} (p : CoulombParams N α) (i j : Fin N) :
    isPair14 p i j = isPair14 p j i := by
  unfold isPair14
  exact Bool.or_comm _ _

theorem pairScale_symm {N : ℕ} (p : CoulombParams N ℝ) (i j : Fin N) :
    pairScale p i j = pairScale p j i := by
  unfold pairScale
  rw [isExcluded_symm, isPair14_symm]

/-! ### Exact `ℝ` Pairwise Coulomb Potential & Forces -/

noncomputable def coulombEnergyPair (ke qProd : ℝ) (ri rj : Vec3 ℝ) : ℝ :=
  ke * qProd / Vec3.norm (ri - rj)

/-- Force on atom `i` due to atom `j`: `(ke * q_i * q_j / r^3) * (r_i - r_j)`. -/
noncomputable def coulombForcePair (ke qProd : ℝ) (ri rj : Vec3 ℝ) : Vec3 ℝ :=
  let d := ri - rj
  let r := Vec3.norm d
  let r2 := Vec3.normSq d
  (ke * qProd / (r * r2)) • d

noncomputable def coulombPairEnergy {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ℝ :=
  if i = j || isExcluded p i j then
    0
  else
    pairScale p i j * coulombEnergyPair p.ke (p.charges i * p.charges j) (r i) (r j)

noncomputable def coulombPairForce {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : Vec3 ℝ :=
  if i = j || isExcluded p i j then
    0
  else
    pairScale p i j • coulombForcePair p.ke (p.charges i * p.charges j) (r i) (r j)

noncomputable def totalCoulombEnergy {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, coulombPairEnergy p r i j

noncomputable def coulombForce {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  ∑ j : Fin N, coulombPairForce p r i j

theorem coulombEnergyPair_symm (ke qProd : ℝ) (a b : Vec3 ℝ) :
    coulombEnergyPair ke qProd a b = coulombEnergyPair ke qProd b a := by
  unfold coulombEnergyPair Vec3.norm
  rw [Vec3.normSq_sub_comm]

theorem coulombForcePair_neg (ke qProd : ℝ) (a b : Vec3 ℝ) :
    coulombForcePair ke qProd b a = -coulombForcePair ke qProd a b := by
  dsimp only [coulombForcePair]
  have hnorm : Vec3.norm (b - a) = Vec3.norm (a - b) := by
    unfold Vec3.norm
    rw [Vec3.normSq_sub_comm]
  rw [hnorm, Vec3.normSq_sub_comm, show b - a = -(a - b) by abel, smul_neg]

theorem coulombPairEnergy_symm {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : coulombPairEnergy p r i j = coulombPairEnergy p r j i := by
  by_cases hij : i = j
  · subst hij; rfl
  · simp only [coulombPairEnergy, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [isExcluded_symm]
    split_ifs with h
    · rfl
    · rw [pairScale_symm, mul_comm (p.charges i) (p.charges j), coulombEnergyPair_symm]

theorem coulombPairForce_symm_neg {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : coulombPairForce p r j i = -coulombPairForce p r i j := by
  by_cases hij : i = j
  · subst hij; simp [coulombPairForce]
  · simp only [coulombPairForce, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [isExcluded_symm]
    split_ifs with h
    · simp
    · rw [pairScale_symm, mul_comm (p.charges j) (p.charges i), coulombForcePair_neg, smul_neg]

theorem totalCoulombEnergy_eq_sum_lt {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ) :
    totalCoulombEnergy p r =
      ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), coulombPairEnergy p r i j := by
  unfold totalCoulombEnergy
  have hdiag : ∀ i : Fin N, coulombPairEnergy p r i i = 0 := fun i => by
    simp [coulombPairEnergy]
  have hsplit : ∑ i : Fin N, ∑ j : Fin N, coulombPairEnergy p r i j =
      (∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), coulombPairEnergy p r i j) +
      (∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => j < i), coulombPairEnergy p r i j) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have hdisj : Disjoint (Finset.univ.filter (fun j : Fin N => i < j))
        (Finset.univ.filter (fun j : Fin N => j < i)) := by
      rw [Finset.disjoint_filter]
      intro j _ h1 h2
      exact lt_asymm h1 h2
    have hunion : Finset.univ.erase i =
        Finset.univ.filter (fun j : Fin N => i < j) ∪
        Finset.univ.filter (fun j : Fin N => j < i) := by
      ext j
      simp only [Finset.mem_erase, Finset.mem_univ, and_true, Finset.mem_union,
        Finset.mem_filter, true_and]
      exact ne_iff_lt_or_gt.trans or_comm
    have herase : ∑ j : Fin N, coulombPairEnergy p r i j =
        ∑ j ∈ Finset.univ.erase i, coulombPairEnergy p r i j := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), hdiag, zero_add]
    rw [herase, hunion, Finset.sum_union hdisj]
  have hswap : ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => j < i), coulombPairEnergy p r i j =
      ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), coulombPairEnergy p r i j := by
    simp only [Finset.sum_filter]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    split_ifs with h
    · exact coulombPairEnergy_symm p r j i
    · rfl
  rw [hsplit, hswap, ← two_mul]
  ring

/-! ### Gradient, Newton's 3rd Law & Symmetry Proofs (M2-04) -/

private theorem hasGradientAt_const' {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E] (c : ℝ) (x : E) :
    HasGradientAt (fun _ : E => c) (0 : E) x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_zero]
  exact hasFDerivAt_const c x

private theorem hasGradientAt_norm_sub (r0 x : Vec3 ℝ) (hx : x ≠ r0) :
    HasGradientAt (fun y => Vec3.norm (y - r0)) ((1 / Vec3.norm (x - r0)) • (x - r0)) x := by
  have hsq : Vec3.normSq (x - r0) ≠ 0 := by
    rw [Vec3.normSq_eq_norm_sq, ne_eq, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero]
    exact hx
  have hgrad_sq := Vec3.hasGradientAt_normSq_sub r0 x
  have hsqrt := Real.hasDerivAt_sqrt hsq
  have hcomp := Vec3.hasGradientAt_comp_real (f := fun y => Vec3.normSq (y - r0)) hsqrt hgrad_sq
  have hfn : (fun y => √(Vec3.normSq (y - r0))) = fun y => Vec3.norm (y - r0) := rfl
  rw [hfn] at hcomp
  convert hcomp using 1
  rw [smul_smul]
  congr 1
  unfold Vec3.norm
  have hpos : 0 < √(Vec3.normSq (x - r0)) :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne (Vec3.normSq_nonneg _) hsq.symm)
  field_simp

private theorem hasDerivAt_coulombScalar (ke qProd r : ℝ) (hr : r ≠ 0) :
    HasDerivAt (fun t : ℝ => ke * qProd / t) (-(ke * qProd / (r * r))) r := by
  have hinv := hasDerivAt_inv hr
  have hmul := hinv.const_mul (ke * qProd)
  have hfn : (fun t : ℝ => (ke * qProd) * t⁻¹) = fun t => ke * qProd / t := by
    funext t; rw [div_eq_mul_inv]
  rw [hfn] at hmul
  convert hmul using 1
  field_simp

private theorem hasGradientAt_coulombEnergyPair (ke qProd : ℝ) (x y : Vec3 ℝ) (hxy : x ≠ y) :
    HasGradientAt (fun z => coulombEnergyPair ke qProd z y)
      (-coulombForcePair ke qProd x y) x := by
  have hnorm_ne : Vec3.norm (x - y) ≠ 0 := by
    rw [← Vec3.norm_eq_norm, norm_ne_zero_iff, sub_ne_zero]
    exact hxy
  have hnorm := hasGradientAt_norm_sub y x hxy
  have hd := hasDerivAt_coulombScalar ke qProd (Vec3.norm (x - y)) hnorm_ne
  have hcomp := Vec3.hasGradientAt_comp_real (f := fun z => Vec3.norm (z - y)) hd hnorm
  have hfn : (fun z => ke * qProd / Vec3.norm (z - y)) =
      fun z => coulombEnergyPair ke qProd z y := rfl
  rw [hfn] at hcomp
  convert hcomp using 1
  unfold coulombForcePair
  rw [smul_smul, ← neg_smul]
  congr 1
  have hsq : Vec3.normSq (x - y) = Vec3.norm (x - y) * Vec3.norm (x - y) := by
    rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm, sq]
  rw [hsq]
  field_simp

private theorem totalCoulombEnergy_update {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ)
    (k : Fin N) :
    ∃ C : ℝ, ∀ rk : Vec3 ℝ,
      totalCoulombEnergy p (Function.update r k rk) =
        (∑ j ∈ Finset.univ.erase k,
          coulombPairEnergy p (Function.update r k rk) k j) + C := by
  let C : ℝ := (1 / 2 : ℝ) *
    ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r i j
  refine ⟨C, fun rk => ?_⟩
  let r' := Function.update r k rk
  have hr'_ne : ∀ {j : Fin N}, j ≠ k → r' j = r j := fun hj => Function.update_of_ne hj rk r
  have hrow : ∑ j : Fin N, coulombPairEnergy p r' k j =
      ∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r' k j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have hk : coulombPairEnergy p r' k k = 0 := by simp [coulombPairEnergy]
    rw [hk, zero_add]
  have hother : ∀ i ∈ Finset.univ.erase k,
      ∑ j : Fin N, coulombPairEnergy p r' i j =
        coulombPairEnergy p r' k i +
        ∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r i j := by
    intro i hi
    have hik : i ≠ k := Finset.ne_of_mem_erase hi
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have h1 : coulombPairEnergy p r' i k = coulombPairEnergy p r' k i :=
      coulombPairEnergy_symm p r' i k
    have h2 : ∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r' i j =
        ∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r i j := by
      refine Finset.sum_congr rfl fun j hj => ?_
      have hjk : j ≠ k := Finset.ne_of_mem_erase hj
      unfold coulombPairEnergy
      rw [hr'_ne hik, hr'_ne hjk]
    rw [h1, h2]
  have hsum : ∑ i : Fin N, ∑ j : Fin N, coulombPairEnergy p r' i j =
      2 * (∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r' k j) +
      ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r i j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hrow]
    have hsum_other : ∑ i ∈ Finset.univ.erase k, ∑ j : Fin N, coulombPairEnergy p r' i j =
        (∑ i ∈ Finset.univ.erase k, coulombPairEnergy p r' k i) +
        ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r i j := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl hother
    rw [hsum_other]
    ring
  unfold totalCoulombEnergy
  change (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, coulombPairEnergy p r' i j =
    (∑ j ∈ Finset.univ.erase k, coulombPairEnergy p r' k j) + C
  rw [hsum]
  dsimp [C]
  ring

/-- **M2-04**: Analytical Coulomb force equals `-∇_{r_i} U_coul(r)` for non-excluded distinct pairs. -/
theorem coulombForce_eq_neg_grad {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hr : ∀ i j, i ≠ j → isExcluded p i j = false → r i ≠ r j) (i : Fin N) :
    HasGradientAt (fun ri => totalCoulombEnergy p (Function.update r i ri))
      (-coulombForce p r i) (r i) := by
  rcases totalCoulombEnergy_update p r i with ⟨C, hupd⟩
  have hfun : (fun ri => totalCoulombEnergy p (Function.update r i ri)) =
      fun ri => (∑ j ∈ Finset.univ.erase i,
        coulombPairEnergy p (Function.update r i ri) i j) + C :=
    funext hupd
  rw [hfun]
  have hsum : HasGradientAt
      (fun ri => ∑ j ∈ Finset.univ.erase i, coulombPairEnergy p (Function.update r i ri) i j)
      (∑ j ∈ Finset.univ.erase i, -coulombPairForce p r i j) (r i) := by
    refine Vec3.hasGradientAt_sum fun j hj => ?_
    have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    have hji : j ≠ i := hij.symm
    by_cases hexcl : isExcluded p i j = true
    · have hzero : (fun ri => coulombPairEnergy p (Function.update r i ri) i j) =
          fun _ => (0 : ℝ) := by
        funext ri
        simp [coulombPairEnergy, hexcl]
      have hfzero : -coulombPairForce p r i j = 0 := by
        simp [coulombPairForce, hexcl]
      rw [hzero, hfzero]
      exact hasGradientAt_const' 0 (r i)
    · have hexcl_f : isExcluded p i j = false := Bool.eq_false_iff.mpr hexcl
      have hne : r i ≠ r j := hr i j hij hexcl_f
      have hfn : (fun ri => coulombPairEnergy p (Function.update r i ri) i j) =
          fun ri => pairScale p i j * coulombEnergyPair p.ke (p.charges i * p.charges j) ri (r j) := by
        funext ri
        unfold coulombPairEnergy
        simp [hij, hexcl_f, Function.update_self, Function.update_of_ne hji]
      have hforce : -coulombPairForce p r i j =
          pairScale p i j • (-coulombForcePair p.ke (p.charges i * p.charges j) (r i) (r j)) := by
        unfold coulombPairForce
        simp [hij, hexcl_f, smul_neg]
      rw [hfn, hforce]
      exact Vec3.hasGradientAt_const_smul (pairScale p i j)
        (hasGradientAt_coulombEnergyPair p.ke (p.charges i * p.charges j) (r i) (r j) hne)
  have hadd : HasGradientAt
      (fun ri => (∑ j ∈ Finset.univ.erase i,
        coulombPairEnergy p (Function.update r i ri) i j) + C)
      (∑ j ∈ Finset.univ.erase i, -coulombPairForce p r i j) (r i) := by
    simpa [sub_neg_eq_add] using Vec3.hasGradientAt_sub_const (-C) hsum
  have hforce : ∑ j ∈ Finset.univ.erase i, -coulombPairForce p r i j = -coulombForce p r i := by
    rw [Finset.sum_neg_distrib]
    congr 1
    unfold coulombForce
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    have hdiag : coulombPairForce p r i i = 0 := by simp [coulombPairForce]
    rw [hdiag, zero_add]
  rwa [hforce] at hadd

/-- Pairwise Coulomb forces obey Newton's 3rd law and total force sums to zero. -/
theorem coulombForce_newton3 {N : ℕ} (p : CoulombParams N ℝ) (r : Fin N → Vec3 ℝ) :
    (∀ i j, coulombPairForce p r j i = -coulombPairForce p r i j) ∧
    ∑ i : Fin N, coulombForce p r i = 0 := by
  refine ⟨fun i j => coulombPairForce_symm_neg p r i j, ?_⟩
  let S : Vec3 ℝ := ∑ i : Fin N, coulombForce p r i
  have hneg : S = -S := by
    dsimp [S, coulombForce]
    conv_lhs => rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact coulombPairForce_symm_neg p r i j
  have h2 : (2 : ℝ) • S = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp hneg
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-- Open-boundary total Coulomb energy is invariant under `SE(3)` rigid motions. -/
theorem coulombEnergy_se3_invariant {N : ℕ} (p : CoulombParams N ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    totalCoulombEnergy p (fun i => Vec3.rotate R (r i) + t) = totalCoulombEnergy p r := by
  unfold totalCoulombEnergy
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  unfold coulombPairEnergy
  split_ifs with h
  · rfl
  · unfold coulombEnergyPair
    have hdiff : (Vec3.rotate R (r i) + t) - (Vec3.rotate R (r j) + t) =
        Vec3.rotate R (r i - r j) := by
      ext <;> simp [Vec3.rotate] <;> ring
    rw [hdiff, Vec3.norm_rotate R hR]

private theorem rotate_zero_mat (R : Matrix (Fin 3) (Fin 3) ℝ) :
    Vec3.rotate R 0 = 0 := Vec3.rotate_zero R

private theorem rotate_smul_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (c : ℝ) (u : Vec3 ℝ) :
    Vec3.rotate R (c • u) = c • Vec3.rotate R u := Vec3.rotate_smul R c u

private theorem rotate_sum_mat {ι : Type*} (R : Matrix (Fin 3) (Fin 3) ℝ)
    (s : Finset ι) (f : ι → Vec3 ℝ) :
    Vec3.rotate R (∑ j ∈ s, f j) = ∑ j ∈ s, Vec3.rotate R (f j) := by
  classical
  induction s using Finset.induction_on with
  | empty => simp [rotate_zero_mat]
  | insert a s ha ih =>
    rw [Finset.sum_insert ha, Finset.sum_insert ha, ← ih]
    exact Vec3.rotate_add R (f a) (∑ j ∈ s, f j)

theorem coulombForce_se3_equivariant {N : ℕ} (p : CoulombParams N ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) (i : Fin N) :
    coulombForce p (fun k => Vec3.rotate R (r k) + t) i =
      Vec3.rotate R (coulombForce p r i) := by
  unfold coulombForce
  rw [rotate_sum_mat]
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold coulombPairForce
  split_ifs with h
  · exact (rotate_zero_mat R).symm
  · dsimp only [coulombForcePair]
    have hdiff : (Vec3.rotate R (r i) + t) - (Vec3.rotate R (r j) + t) =
        Vec3.rotate R (r i - r j) := by
      ext <;> simp [Vec3.rotate] <;> ring
    rw [hdiff, Vec3.norm_rotate R hR, Vec3.normSq_rotate R hR, rotate_smul_mat, rotate_smul_mat]

/-- Rotating coordinates by `R ∈ SO(3)` rotates all Coulomb forces by `R`. -/
theorem coulombForce_so3_equivariant {N : ℕ} (p : CoulombParams N ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (r : Fin N → Vec3 ℝ) (i : Fin N) :
    coulombForce p (fun k => Vec3.rotate R (r k)) i =
      Vec3.rotate R (coulombForce p r i) := by
  simpa using coulombForce_se3_equivariant p R hR 0 r i

/-! ### Executable `Float` Evaluators -/

/-- Normalize unordered pair lists to `(min a b, max a b)` for `O(1)` lookup regardless of input order. -/
def mkNormPairSet (pairs : Array (Nat × Nat)) (n : Nat) : Std.HashSet (Nat × Nat) := Id.run do
  let mut s : Std.HashSet (Nat × Nat) := {}
  for (a, b) in pairs do
    if a < n && b < n && a != b then
      let p := if a < b then (a, b) else (b, a)
      s := s.insert p
  return s

def coulombPairEnergyFloat (ke qProd : Float) (d : Vec3 Float) : Float :=
  let kq := ke * qProd
  if kq == 0.0 then
    0.0
  else
    let r := Vec3.normFloat d
    if r > 0.0 then kq / r else 0.0

/-- Force on atom `i` due to atom `j` given `d = r_j - r_i` (e.g. `PBC.minImageFloat box ri rj`). -/
def coulombPairForceFloat (ke qProd : Float) (d : Vec3 Float) : Vec3 Float :=
  let kq := ke * qProd
  if kq == 0.0 then
    0
  else
    let r2 := Vec3.normSq d
    let r := Float.sqrt r2
    if r > 0.0 && r2 > 0.0 then
      let u := (1.0 / r) • d
      let mag := -kq / r2
      if mag.isFinite then
        mag • u
      else
        ⟨if u.x != 0.0 then mag * u.x else 0.0,
         if u.y != 0.0 then mag * u.y else 0.0,
         if u.z != 0.0 then mag * u.z else 0.0⟩
    else
      0

/-- Evaluate regular and 1–4 Coulomb energies separately (plus combined forces) for `amber_eval`. -/
def coulombEvalSplitFloat (positions : Array (Vec3 Float)) (charges : Array Float)
    (ke scale14 : Float) (exclusions pairs14 : Array (Nat × Nat))
    (box? : Option (PBC.Box Float) := none) (rc? : Option Float := none)
    (cutoff14 : Bool := false) : Float × Float × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let exclSet := mkNormPairSet exclusions n
  let set14 := mkNormPairSet pairs14 n
  let mut eReg : Float := 0.0
  let mut e14 : Float := 0.0
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  if ke == 0.0 then
    return (0.0, 0.0, forces)
  for i in [:n] do
    for j in [i+1:n] do
      if i < charges.size && j < charges.size then
        let qProd := charges[i]! * charges[j]!
        if qProd != 0.0 then
          let pair := (i, j)
          if !exclSet.contains pair then
            let is14 := set14.contains pair
            let ri := positions[i]!
            let rj := positions[j]!
            let d := match box? with
              | some box => PBC.minImageFloat box ri rj
              | none => rj - ri
            let r2 := Vec3.normSq d
            let withinRc :=
              if is14 && !cutoff14 then true
              else
                match rc? with
                -- Require `rc > 0` so negative cutoffs cannot pass `r2 <= rc * rc`.
                | some rc => rc > 0.0 && r2 <= rc * rc
                | none => true
            if withinRc then
              if is14 then
                let qScaled := scale14 * qProd
                if ke * qScaled != 0.0 then
                  e14 := e14 + coulombPairEnergyFloat ke qScaled d
                  let fij := coulombPairForceFloat ke qScaled d
                  forces := forces.set! i (forces[i]! + fij)
                  forces := forces.set! j (forces[j]! - fij)
              else
                eReg := eReg + coulombPairEnergyFloat ke qProd d
                let fij := coulombPairForceFloat ke qProd d
                forces := forces.set! i (forces[i]! + fij)
                forces := forces.set! j (forces[j]! - fij)
  return (eReg, e14, forces)

def coulombEvalFloat (positions : Array (Vec3 Float)) (charges : Array Float)
    (ke scale14 : Float) (exclusions pairs14 : Array (Nat × Nat))
    (box? : Option (PBC.Box Float) := none) (rc? : Option Float := none)
    (cutoff14 : Bool := false) : Float × Array (Vec3 Float) :=
  let (eReg, e14, forces) :=
    coulombEvalSplitFloat positions charges ke scale14 exclusions pairs14 box? rc? cutoff14
  (eReg + e14, forces)

end AtomsLean.ForceField.Coulomb

end
