module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.LennardJones
public import AtomsLean.ForceField.Bonds
public import AtomsLean.ForceField.Angles
public import AtomsLean.ForceField.Dihedrals
public import AtomsLean.ForceField.Coulomb
public import Std.Data.HashSet
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.ForceField.Symmetry

open AtomsLean
open AtomsLean.ForceField

/-! ### Weighted Lorentz-Berthelot Lennard-Jones -/

/-- Per-atom Lennard-Jones parameters with Lorentz-Berthelot combining, exclusions, and 1–4 scaling. -/
structure LJWeightedParams (N : ℕ) (α : Type*) where
  sigmas : Fin N → α
  epsilons : Fin N → α
  excluded : Fin N → Fin N → Bool
  is14 : Fin N → Fin N → Bool
  scale14 : α

noncomputable def lbSigma (s1 s2 : ℝ) : ℝ := (s1 + s2) / 2

noncomputable def lbEpsilon (e1 e2 : ℝ) : ℝ := Real.sqrt (e1 * e2)

theorem lbSigma_comm (s1 s2 : ℝ) : lbSigma s1 s2 = lbSigma s2 s1 := by
  unfold lbSigma
  ring

theorem lbEpsilon_comm (e1 e2 : ℝ) : lbEpsilon e1 e2 = lbEpsilon e2 e1 := by
  unfold lbEpsilon
  rw [mul_comm]

def ljIsExcluded {N : ℕ} {α : Type*} (p : LJWeightedParams N α) (i j : Fin N) : Bool :=
  p.excluded i j || p.excluded j i

def ljIsPair14 {N : ℕ} {α : Type*} (p : LJWeightedParams N α) (i j : Fin N) : Bool :=
  p.is14 i j || p.is14 j i

/-- Effective LJ pair weight: `0` if excluded, `scale14` if 1–4, else `1`. -/
def ljPairScale {N : ℕ} (p : LJWeightedParams N ℝ) (i j : Fin N) : ℝ :=
  if ljIsExcluded p i j then 0 else if ljIsPair14 p i j then p.scale14 else 1

theorem ljIsExcluded_symm {N : ℕ} {α : Type*} (p : LJWeightedParams N α) (i j : Fin N) :
    ljIsExcluded p i j = ljIsExcluded p j i := by
  unfold ljIsExcluded
  exact Bool.or_comm _ _

theorem ljIsPair14_symm {N : ℕ} {α : Type*} (p : LJWeightedParams N α) (i j : Fin N) :
    ljIsPair14 p i j = ljIsPair14 p j i := by
  unfold ljIsPair14
  exact Bool.or_comm _ _

theorem ljPairScale_symm {N : ℕ} (p : LJWeightedParams N ℝ) (i j : Fin N) :
    ljPairScale p i j = ljPairScale p j i := by
  unfold ljPairScale
  rw [ljIsExcluded_symm, ljIsPair14_symm]

noncomputable def ljWeightedPairEnergy {N : ℕ} (p : LJWeightedParams N ℝ)
    (r : Fin N → Vec3 ℝ) (i j : Fin N) : ℝ :=
  if i = j || ljIsExcluded p i j then
    0
  else
    ljPairScale p i j *
      LennardJones.ljScalar (lbEpsilon (p.epsilons i) (p.epsilons j))
        (lbSigma (p.sigmas i) (p.sigmas j)) (Vec3.normSq (r i - r j))

noncomputable def ljWeightedPairForce {N : ℕ} (p : LJWeightedParams N ℝ)
    (r : Fin N → Vec3 ℝ) (i j : Fin N) : Vec3 ℝ :=
  if i = j || ljIsExcluded p i j then
    0
  else
    ljPairScale p i j •
      ((LennardJones.ljForceCoeff (lbEpsilon (p.epsilons i) (p.epsilons j))
        (lbSigma (p.sigmas i) (p.sigmas j)) (Vec3.normSq (r i - r j))) • (r i - r j))

noncomputable def ljWeightedEnergy {N : ℕ} (p : LJWeightedParams N ℝ)
    (r : Fin N → Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ljWeightedPairEnergy p r i j

noncomputable def ljWeightedForce {N : ℕ} (p : LJWeightedParams N ℝ)
    (r : Fin N → Vec3 ℝ) (i : Fin N) : Vec3 ℝ :=
  ∑ j : Fin N, ljWeightedPairForce p r i j

theorem ljWeightedPairEnergy_symm {N : ℕ} (p : LJWeightedParams N ℝ)
    (r : Fin N → Vec3 ℝ) (i j : Fin N) :
    ljWeightedPairEnergy p r i j = ljWeightedPairEnergy p r j i := by
  by_cases hij : i = j
  · subst hij; rfl
  · simp only [ljWeightedPairEnergy, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [ljIsExcluded_symm]
    split_ifs with h
    · rfl
    · rw [ljPairScale_symm, lbEpsilon_comm, lbSigma_comm, Vec3.normSq_sub_comm]

theorem ljWeightedPairForce_symm_neg {N : ℕ} (p : LJWeightedParams N ℝ)
    (r : Fin N → Vec3 ℝ) (i j : Fin N) :
    ljWeightedPairForce p r j i = -ljWeightedPairForce p r i j := by
  by_cases hij : i = j
  · subst hij; simp [ljWeightedPairForce]
  · simp only [ljWeightedPairForce, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [ljIsExcluded_symm]
    split_ifs with h
    · simp
    · rw [ljPairScale_symm, lbEpsilon_comm, lbSigma_comm, Vec3.normSq_sub_comm,
        show r j - r i = -(r i - r j) by abel, smul_neg, smul_neg]

-- Explicit `Matrix` wrappers avoid `implicit` transparency mismatches with `Fin 3 → Fin 3 → ℝ` in `simp`.
private theorem rotate_zero_mat (R : Matrix (Fin 3) (Fin 3) ℝ) :
    Vec3.rotate R 0 = 0 := Vec3.rotate_zero R

private theorem rotate_add_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (u v : Vec3 ℝ) :
    Vec3.rotate R (u + v) = Vec3.rotate R u + Vec3.rotate R v := Vec3.rotate_add R u v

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

private theorem hasGradientAt_const' {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E] (c : ℝ) (x : E) :
    HasGradientAt (fun _ : E => c) (0 : E) x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_zero]
  exact hasFDerivAt_const c x

private theorem hasDerivAt_ljScalar' (ε σ r2 : ℝ) (hr2 : r2 ≠ 0) :
    HasDerivAt (fun t => LennardJones.ljScalar ε σ t)
      (-(1 / 2 : ℝ) * LennardJones.ljForceCoeff ε σ r2) r2 := by
  have hinv : HasDerivAt (fun t : ℝ => t⁻¹) (-(r2 ^ 2)⁻¹) r2 := hasDerivAt_inv hr2
  have hsr2 : HasDerivAt (fun t : ℝ => σ * σ / t) ((σ * σ) * (-(r2 ^ 2)⁻¹)) r2 := by
    simpa [div_eq_mul_inv] using hinv.const_mul (σ * σ)
  have hsr6 : HasDerivAt (fun t : ℝ => (σ * σ / t) ^ 3)
      (3 * (σ * σ / r2) ^ 2 * ((σ * σ) * (-(r2 ^ 2)⁻¹))) r2 :=
    hsr2.pow 3
  have hsr12 : HasDerivAt (fun t : ℝ => ((σ * σ / t) ^ 3) ^ 2)
      (2 * ((σ * σ / r2) ^ 3) ^ 1 * (3 * (σ * σ / r2) ^ 2 * ((σ * σ) * (-(r2 ^ 2)⁻¹)))) r2 :=
    hsr6.pow 2
  have hdiff := (hsr12.sub hsr6).const_mul (4 * ε)
  simp only [Pi.sub_apply] at hdiff
  have hfn : (fun t : ℝ => 4 * ε * (((σ * σ / t) ^ 3) ^ 2 - (σ * σ / t) ^ 3)) =
      fun t => LennardJones.ljScalar ε σ t := by
    funext t
    unfold LennardJones.ljScalar
    ring
  rw [hfn] at hdiff
  convert hdiff using 1
  unfold LennardJones.ljForceCoeff
  field_simp
  ring

private theorem hasGradientAt_ljScalarPair (ε σ : ℝ) (x y : Vec3 ℝ) (hxy : x ≠ y) :
    HasGradientAt (fun z => LennardJones.ljScalar ε σ (Vec3.normSq (z - y)))
      (-((LennardJones.ljForceCoeff ε σ (Vec3.normSq (x - y))) • (x - y))) x := by
  have hr2 : Vec3.normSq (x - y) ≠ 0 := by
    rw [Vec3.normSq_eq_norm_sq, ne_eq, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero]
    exact hxy
  have hnorm := Vec3.hasGradientAt_normSq_sub y x
  have hd := hasDerivAt_ljScalar' ε σ (Vec3.normSq (x - y)) hr2
  have hcomp := Vec3.hasGradientAt_comp_real (f := fun z => Vec3.normSq (z - y)) hd hnorm
  convert hcomp using 1
  rw [smul_smul, ← neg_smul]
  congr 1
  ring

private theorem ljWeightedEnergy_update {N : ℕ} (p : LJWeightedParams N ℝ)
    (r : Fin N → Vec3 ℝ) (k : Fin N) :
    ∃ C : ℝ, ∀ rk : Vec3 ℝ,
      ljWeightedEnergy p (Function.update r k rk) =
        (∑ j ∈ Finset.univ.erase k,
          ljWeightedPairEnergy p (Function.update r k rk) k j) + C := by
  let C : ℝ := (1 / 2 : ℝ) *
    ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r i j
  refine ⟨C, fun rk => ?_⟩
  let r' := Function.update r k rk
  have hr'_ne : ∀ {j : Fin N}, j ≠ k → r' j = r j := fun hj => Function.update_of_ne hj rk r
  have hrow : ∑ j : Fin N, ljWeightedPairEnergy p r' k j =
      ∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r' k j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have hk : ljWeightedPairEnergy p r' k k = 0 := by simp [ljWeightedPairEnergy]
    rw [hk, zero_add]
  have hother : ∀ i ∈ Finset.univ.erase k,
      ∑ j : Fin N, ljWeightedPairEnergy p r' i j =
        ljWeightedPairEnergy p r' k i +
        ∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r i j := by
    intro i hi
    have hik : i ≠ k := Finset.ne_of_mem_erase hi
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have h1 : ljWeightedPairEnergy p r' i k = ljWeightedPairEnergy p r' k i :=
      ljWeightedPairEnergy_symm p r' i k
    have h2 : ∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r' i j =
        ∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r i j := by
      refine Finset.sum_congr rfl fun j hj => ?_
      have hjk : j ≠ k := Finset.ne_of_mem_erase hj
      unfold ljWeightedPairEnergy
      rw [hr'_ne hik, hr'_ne hjk]
    rw [h1, h2]
  have hsum : ∑ i : Fin N, ∑ j : Fin N, ljWeightedPairEnergy p r' i j =
      2 * (∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r' k j) +
      ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r i j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hrow]
    have hsum_other : ∑ i ∈ Finset.univ.erase k, ∑ j : Fin N, ljWeightedPairEnergy p r' i j =
        (∑ i ∈ Finset.univ.erase k, ljWeightedPairEnergy p r' k i) +
        ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r i j := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl hother
    rw [hsum_other]
    ring
  unfold ljWeightedEnergy
  change (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ljWeightedPairEnergy p r' i j =
    (∑ j ∈ Finset.univ.erase k, ljWeightedPairEnergy p r' k j) + C
  rw [hsum]
  dsimp [C]
  ring

theorem ljWeightedForce_eq_neg_grad {N : ℕ} (p : LJWeightedParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hr : ∀ i j, i ≠ j → ljIsExcluded p i j = false → r i ≠ r j) (i : Fin N) :
    HasGradientAt (fun ri => ljWeightedEnergy p (Function.update r i ri))
      (-ljWeightedForce p r i) (r i) := by
  rcases ljWeightedEnergy_update p r i with ⟨C, hupd⟩
  have hfun : (fun ri => ljWeightedEnergy p (Function.update r i ri)) =
      fun ri => (∑ j ∈ Finset.univ.erase i,
        ljWeightedPairEnergy p (Function.update r i ri) i j) + C :=
    funext hupd
  rw [hfun]
  have hsum : HasGradientAt
      (fun ri => ∑ j ∈ Finset.univ.erase i, ljWeightedPairEnergy p (Function.update r i ri) i j)
      (∑ j ∈ Finset.univ.erase i, -ljWeightedPairForce p r i j) (r i) := by
    refine Vec3.hasGradientAt_sum fun j hj => ?_
    have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    have hji : j ≠ i := hij.symm
    by_cases hexcl : ljIsExcluded p i j = true
    · have hzero : (fun ri => ljWeightedPairEnergy p (Function.update r i ri) i j) =
          fun _ => (0 : ℝ) := by
        funext ri
        simp [ljWeightedPairEnergy, hexcl]
      have hfzero : -ljWeightedPairForce p r i j = 0 := by
        simp [ljWeightedPairForce, hexcl]
      rw [hzero, hfzero]
      exact hasGradientAt_const' 0 (r i)
    · have hexcl_f : ljIsExcluded p i j = false := Bool.eq_false_iff.mpr hexcl
      have hne : r i ≠ r j := hr i j hij hexcl_f
      have hfn : (fun ri => ljWeightedPairEnergy p (Function.update r i ri) i j) =
          fun ri => ljPairScale p i j *
            LennardJones.ljScalar (lbEpsilon (p.epsilons i) (p.epsilons j))
              (lbSigma (p.sigmas i) (p.sigmas j)) (Vec3.normSq (ri - r j)) := by
        funext ri
        unfold ljWeightedPairEnergy
        simp [hij, hexcl_f, Function.update_self, Function.update_of_ne hji]
      have hforce : -ljWeightedPairForce p r i j =
          ljPairScale p i j •
            (-((LennardJones.ljForceCoeff (lbEpsilon (p.epsilons i) (p.epsilons j))
              (lbSigma (p.sigmas i) (p.sigmas j)) (Vec3.normSq (r i - r j))) •
              (r i - r j))) := by
        unfold ljWeightedPairForce
        simp [hij, hexcl_f, smul_neg]
      rw [hfn, hforce]
      exact Vec3.hasGradientAt_const_smul (ljPairScale p i j)
        (hasGradientAt_ljScalarPair (lbEpsilon (p.epsilons i) (p.epsilons j))
          (lbSigma (p.sigmas i) (p.sigmas j)) (r i) (r j) hne)
  have hadd : HasGradientAt
      (fun ri => (∑ j ∈ Finset.univ.erase i,
        ljWeightedPairEnergy p (Function.update r i ri) i j) + C)
      (∑ j ∈ Finset.univ.erase i, -ljWeightedPairForce p r i j) (r i) := by
    simpa [sub_neg_eq_add] using Vec3.hasGradientAt_sub_const (-C) hsum
  have hforce : ∑ j ∈ Finset.univ.erase i, -ljWeightedPairForce p r i j =
      -ljWeightedForce p r i := by
    rw [Finset.sum_neg_distrib]
    congr 1
    unfold ljWeightedForce
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    have hdiag : ljWeightedPairForce p r i i = 0 := by simp [ljWeightedPairForce]
    rw [hdiag, zero_add]
  rwa [hforce] at hadd

theorem ljWeightedForce_newton3 {N : ℕ} (p : LJWeightedParams N ℝ) (r : Fin N → Vec3 ℝ) :
    (∀ i j, ljWeightedPairForce p r j i = -ljWeightedPairForce p r i j) ∧
    ∑ i : Fin N, ljWeightedForce p r i = 0 := by
  refine ⟨fun i j => ljWeightedPairForce_symm_neg p r i j, ?_⟩
  let S : Vec3 ℝ := ∑ i : Fin N, ljWeightedForce p r i
  have hneg : S = -S := by
    dsimp [S, ljWeightedForce]
    conv_lhs => rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact ljWeightedPairForce_symm_neg p r i j
  have h2 : (2 : ℝ) • S = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp hneg
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

theorem ljWeightedEnergy_se3_invariant {N : ℕ} (p : LJWeightedParams N ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    ljWeightedEnergy p (fun i => Vec3.rotate R (r i) + t) = ljWeightedEnergy p r := by
  unfold ljWeightedEnergy
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  unfold ljWeightedPairEnergy
  split_ifs with h
  · rfl
  · have hdiff : (Vec3.rotate R (r i) + t) - (Vec3.rotate R (r j) + t) =
        Vec3.rotate R (r i - r j) := by
      ext <;> simp [Vec3.rotate] <;> ring
    rw [hdiff, Vec3.normSq_rotate R hR]

theorem ljWeightedForce_se3_equivariant {N : ℕ} (p : LJWeightedParams N ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) (i : Fin N) :
    ljWeightedForce p (fun k => Vec3.rotate R (r k) + t) i =
      Vec3.rotate R (ljWeightedForce p r i) := by
  unfold ljWeightedForce
  rw [rotate_sum_mat]
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold ljWeightedPairForce
  split_ifs with h
  · exact (rotate_zero_mat R).symm
  · have hdiff : (Vec3.rotate R (r i) + t) - (Vec3.rotate R (r j) + t) =
        Vec3.rotate R (r i - r j) := by
      ext <;> simp [Vec3.rotate] <;> ring
    rw [hdiff, Vec3.normSq_rotate R hR, rotate_smul_mat, rotate_smul_mat]

theorem ljWeightedForce_so3_equivariant {N : ℕ} (p : LJWeightedParams N ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (r : Fin N → Vec3 ℝ) (i : Fin N) :
    ljWeightedForce p (fun k => Vec3.rotate R (r k)) i =
      Vec3.rotate R (ljWeightedForce p r i) := by
  simpa using ljWeightedForce_se3_equivariant p R hR 0 r i

/-! ### Executable `Float` Evaluators for Weighted LB-LJ -/

/-- Evaluate regular and 1–4 Lorentz-Berthelot LJ energies separately (plus combined forces) for `amber_eval`. -/
def ljAmberEvalSplitFloat (positions : Array (Vec3 Float)) (sigmas epsilons : Array Float)
    (scale14 : Float) (exclusions pairs14 : Array (Nat × Nat))
    (box? : Option (PBC.Box Float) := none) (rc? : Option Float := none)
    (cutoff14 : Bool := false) : Float × Float × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let exclSet := Coulomb.mkNormPairSet exclusions n
  let set14 := Coulomb.mkNormPairSet pairs14 n
  let mut eReg : Float := 0.0
  let mut e14 : Float := 0.0
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  for i in [:n] do
    for j in [i+1:n] do
      if i < sigmas.size && j < sigmas.size && i < epsilons.size && j < epsilons.size then
        let pair := (i, j)
        if !exclSet.contains pair then
          let ei := epsilons[i]!
          let ej := epsilons[j]!
          let sig := 0.5 * (sigmas[i]! + sigmas[j]!)
          -- Guard zero/non-positive LJ parameters so `0.0 * Inf` never produces `NaN` at short range.
          if ei > 0.0 && ej > 0.0 && sig > 0.0 then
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
                | some rc => rc > 0.0 && r2 <= rc * rc
                | none => true
            if withinRc && r2 > 0.0 then
              let eps := Float.sqrt (ei * ej)
              if is14 then
                if scale14 != 0.0 then
                  let eps14 := scale14 * eps
                  e14 := e14 + LennardJones.ljScalar eps14 sig r2
                  let fij := (-LennardJones.ljForceCoeff eps14 sig r2) • d
                  forces := forces.set! i (forces[i]! + fij)
                  forces := forces.set! j (forces[j]! - fij)
              else
                eReg := eReg + LennardJones.ljScalar eps sig r2
                let fij := (-LennardJones.ljForceCoeff eps sig r2) • d
                forces := forces.set! i (forces[i]! + fij)
                forces := forces.set! j (forces[j]! - fij)
  return (eReg, e14, forces)

def ljAmberEvalFloat (positions : Array (Vec3 Float)) (sigmas epsilons : Array Float)
    (scale14 : Float) (exclusions pairs14 : Array (Nat × Nat))
    (box? : Option (PBC.Box Float) := none) (rc? : Option Float := none)
    (cutoff14 : Bool := false) : Float × Array (Vec3 Float) :=
  let (eReg, e14, forces) :=
    ljAmberEvalSplitFloat positions sigmas epsilons scale14 exclusions pairs14 box? rc? cutoff14
  (eReg + e14, forces)

/-! ### Combined AMBER Force Field & Global Symmetries (M2-05..M2-07) -/

/-- Complete AMBER biomolecular force-field specification over `N` atoms. -/
structure AmberSystem (N : ℕ) where
  bonds : List (Bonds.BondTerm N ℝ)
  angles : List (Angles.AngleSpec N)
  dihedrals : List (Dihedrals.DihedralSpec N)
  lj : LJWeightedParams N ℝ
  coulomb : Coulomb.CoulombParams N ℝ

/-- Construct an `AmberSystem` from shared topology exclusions and 1–4 pairs. -/
def AmberSystem.ofTopology {N : ℕ}
    (bonds : List (Bonds.BondTerm N ℝ))
    (angles : List (Angles.AngleSpec N))
    (dihedrals : List (Dihedrals.DihedralSpec N))
    (sigmas epsilons charges : Fin N → ℝ)
    (excluded is14 : Fin N → Fin N → Bool)
    (ke lj14Scale coulomb14Scale : ℝ) : AmberSystem N where
  bonds := bonds
  angles := angles
  dihedrals := dihedrals
  lj := ⟨sigmas, epsilons, excluded, is14, lj14Scale⟩
  coulomb := ⟨ke, charges, excluded, is14, coulomb14Scale⟩

noncomputable def amberEnergy {N : ℕ} (sys : AmberSystem N) (r : Fin N → Vec3 ℝ) : ℝ :=
  Bonds.bondEnergy sys.bonds r +
  Angles.totalAngleEnergy sys.angles r +
  Dihedrals.totalDihedralEnergy sys.dihedrals r +
  ljWeightedEnergy sys.lj r +
  Coulomb.totalCoulombEnergy sys.coulomb r

noncomputable def amberForce {N : ℕ} (sys : AmberSystem N) (r : Fin N → Vec3 ℝ)
    (m : Fin N) : Vec3 ℝ :=
  Bonds.bondForce sys.bonds r m +
  Angles.totalAngleForce sys.angles r m +
  Dihedrals.totalDihedralForce sys.dihedrals r m +
  ljWeightedForce sys.lj r m +
  Coulomb.coulombForce sys.coulomb r m

theorem amberForce_eq_neg_grad {N : ℕ} (sys : AmberSystem N) (r : Fin N → Vec3 ℝ)
    (hb : ∀ b ∈ sys.bonds, b.i ≠ b.j)
    (hbr : ∀ b ∈ sys.bonds, r b.i ≠ r b.j)
    (ha : ∀ a ∈ sys.angles, Angles.AngleValid a r)
    (hd : ∀ d ∈ sys.dihedrals, Dihedrals.DihedralValid d r)
    (hlj : ∀ i j, i ≠ j → ljIsExcluded sys.lj i j = false → r i ≠ r j)
    (hcoul : ∀ i j, i ≠ j → Coulomb.isExcluded sys.coulomb i j = false → r i ≠ r j)
    (m : Fin N) :
    HasGradientAt (fun rm => amberEnergy sys (Function.update r m rm))
      (-amberForce sys r m) (r m) := by
  have h1 := Bonds.bondForce_eq_neg_grad sys.bonds hb r hbr m
  have h2 := Angles.angleForce_eq_neg_grad sys.angles r ha m
  have h3 := Dihedrals.dihedralForce_eq_neg_grad sys.dihedrals r hd m
  have h4 := ljWeightedForce_eq_neg_grad sys.lj r hlj m
  have h5 := Coulomb.coulombForce_eq_neg_grad sys.coulomb r hcoul m
  have hsum := Vec3.hasGradientAt_add
    (Vec3.hasGradientAt_add (Vec3.hasGradientAt_add (Vec3.hasGradientAt_add h1 h2) h3) h4) h5
  convert hsum using 1
  · funext rm; rfl
  · unfold amberForce; abel

/-- **M2-05**: Full AMBER potential energy is `SE(3)`-invariant. -/
theorem amberEnergy_se3_invariant {N : ℕ} (sys : AmberSystem N)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    amberEnergy sys (fun i => Vec3.rotate R (r i) + t) = amberEnergy sys r := by
  unfold amberEnergy
  rw [Bonds.bondEnergy_se3_invariant sys.bonds R hR t r,
    Angles.totalAngleEnergy_se3_invariant sys.angles R hR t r,
    Dihedrals.totalDihedralEnergy_se3_invariant sys.dihedrals R hR t r,
    ljWeightedEnergy_se3_invariant sys.lj R hR t r,
    Coulomb.coulombEnergy_se3_invariant sys.coulomb R hR t r]

/-- **M2-06**: Total force across bonds + angles + dihedrals + LJ + Coulomb sums to `0`. -/
theorem amberForce_newton3 {N : ℕ} (sys : AmberSystem N) (r : Fin N → Vec3 ℝ) :
    ∑ m : Fin N, amberForce sys r m = 0 := by
  unfold amberForce
  simp only [Finset.sum_add_distrib]
  rw [(Bonds.bondForce_newton3 sys.bonds r).2,
    Angles.totalAngleForce_newton3 sys.angles r,
    Dihedrals.totalDihedralForce_newton3 sys.dihedrals r,
    (ljWeightedForce_newton3 sys.lj r).2,
    (Coulomb.coulombForce_newton3 sys.coulomb r).2]
  abel

theorem amberForce_se3_equivariant {N : ℕ} (sys : AmberSystem N)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) (m : Fin N) :
    amberForce sys (fun i => Vec3.rotate R (r i) + t) m =
      Vec3.rotate R (amberForce sys r m) := by
  have hAngle : Angles.totalAngleForce sys.angles (fun i => Vec3.rotate R (r i) + t) m =
      Vec3.rotate R (Angles.totalAngleForce sys.angles r m) :=
    Angles.totalAngleForce_so3_equivariant sys.angles R hR t r m
  unfold amberForce
  rw [Bonds.bondForce_se3_equivariant sys.bonds R hR t r m,
    hAngle,
    Dihedrals.totalDihedralForce_se3_equivariant sys.dihedrals R hR t r m,
    ljWeightedForce_se3_equivariant sys.lj R hR t r m,
    Coulomb.coulombForce_se3_equivariant sys.coulomb R hR t r m]
  simp only [rotate_add_mat]

/-- **M2-07**: Rotating coordinates by `R ∈ SO(3)` rotates all AMBER forces by `R`. -/
theorem amberForce_so3_equivariant {N : ℕ} (sys : AmberSystem N)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (r : Fin N → Vec3 ℝ) (m : Fin N) :
    amberForce sys (fun i => Vec3.rotate R (r i)) m =
      Vec3.rotate R (amberForce sys r m) := by
  simpa using amberForce_se3_equivariant sys R hR 0 r m

end AtomsLean.ForceField.Symmetry

end
