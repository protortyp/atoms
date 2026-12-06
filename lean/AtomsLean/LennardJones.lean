module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.LennardJones

/-- Lennard-Jones 12-6 parameters: well depth `ε`, diameter `σ`, and cutoff `rc`. -/
structure LJParams (α : Type*) where
  ε : α
  σ : α
  rc : α
  deriving Repr, BEq, DecidableEq

/-- Polymorphic LJ pair potential evaluated at squared distance `r2`. Uses explicit products so `Float` needs no `HPow`. -/
def ljScalar {α : Type*} [Mul α] [Sub α] [Div α] [OfNat α 4] (ε σ r2 : α) : α :=
  let sr2 := (σ * σ) / r2
  let sr6 := sr2 * sr2 * sr2
  (4 : α) * ε * (sr6 * sr6 - sr6)

/-- Polymorphic scalar factor `-(2/r2) * d/d(r2) U_LJ(r2)` so force on `i` from `j` is `ljForceCoeff * (r_i - r_j)`. -/
def ljForceCoeff {α : Type*} [Mul α] [Sub α] [Div α] [OfNat α 2] [OfNat α 24]
    (ε σ r2 : α) : α :=
  let sr2 := (σ * σ) / r2
  let sr6 := sr2 * sr2 * sr2
  ((24 : α) * ε / r2) * ((2 : α) * (sr6 * sr6) - sr6)

/-! ### Smooth Untruncated Pair & Total LJ (M1-03..M1-05) -/

noncomputable def ljEnergyPair (p : LJParams ℝ) (ri rj : Vec3 ℝ) : ℝ :=
  ljScalar p.ε p.σ (Vec3.normSq (ri - rj))

noncomputable def ljForcePair (p : LJParams ℝ) (ri rj : Vec3 ℝ) : Vec3 ℝ :=
  (ljForceCoeff p.ε p.σ (Vec3.normSq (ri - rj))) • (ri - rj)

noncomputable def totalLJEnergy {N : ℕ} (p : LJParams ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, if i = j then 0 else ljEnergyPair p (r i) (r j)

noncomputable def ljForce {N : ℕ} (p : LJParams ℝ) (r : Fin N → Vec3 ℝ) (i : Fin N) : Vec3 ℝ :=
  ∑ j : Fin N, if i = j then 0 else ljForcePair p (r i) (r j)

theorem ljEnergyPair_symm (p : LJParams ℝ) (a b : Vec3 ℝ) :
    ljEnergyPair p a b = ljEnergyPair p b a := by
  unfold ljEnergyPair
  rw [Vec3.normSq_sub_comm]

theorem totalLJEnergy_eq_sum_lt {N : ℕ} (p : LJParams ℝ) (r : Fin N → Vec3 ℝ) :
    totalLJEnergy p r =
      ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), ljEnergyPair p (r i) (r j) := by
  unfold totalLJEnergy
  let f : Fin N → Fin N → ℝ := fun i j => if i = j then 0 else ljEnergyPair p (r i) (r j)
  have hsymm : ∀ i j, f i j = f j i := fun i j => by
    by_cases hij : i = j
    · subst hij; rfl
    · simp [f, hij, Ne.symm hij, ljEnergyPair_symm]
  have hsplit : ∑ i : Fin N, ∑ j : Fin N, f i j =
      (∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), f i j) +
      (∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => j < i), f i j) := by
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
    have herase : ∑ j : Fin N, f i j = ∑ j ∈ Finset.univ.erase i, f i j := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
      simp [f]
    rw [herase, hunion, Finset.sum_union hdisj]
  have hswap : ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => j < i), f i j =
      ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), f i j := by
    simp only [Finset.sum_filter]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    split_ifs with h
    · exact hsymm j i
    · rfl
  have hlt : ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), f i j =
      ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j), ljEnergyPair p (r i) (r j) := by
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j hj => ?_
    have hne : i ≠ j := ne_of_lt (Finset.mem_filter.mp hj).2
    simp [f, hne]
  rw [hsplit, hswap, ← two_mul, hlt]
  ring

/-! ### Cutoff, Shifted, PBC & `Float` Evaluators (for `CellList` & `Oracle`) -/

noncomputable def ljEnergyDispCutoff (p : LJParams ℝ) (shifted : Bool) (d : Vec3 ℝ) : ℝ :=
  let r2 := Vec3.normSq d
  if r2 ≤ p.rc * p.rc then
    ljScalar p.ε p.σ r2 - (if shifted then ljScalar p.ε p.σ (p.rc * p.rc) else 0)
  else
    0

noncomputable def ljEnergyPairPBC (p : LJParams ℝ) (shifted : Bool) (box : PBC.Box ℝ)
    (ri rj : Vec3 ℝ) : ℝ :=
  ljEnergyDispCutoff p shifted (PBC.minImage box ri rj)

noncomputable def naivePBCLJEnergy {N : ℕ} (box : PBC.Box ℝ) (p : LJParams ℝ)
    (shifted : Bool := false) (r : Fin N → Vec3 ℝ) : ℝ :=
  ∑ i : Fin N, ∑ j ∈ Finset.univ.filter (fun j => i < j),
    ljEnergyPairPBC p shifted box (r i) (r j)

noncomputable def ljLRC (n : ℕ) (vol : ℝ) (p : LJParams ℝ) (shifted : Bool) : ℝ :=
  if shifted || n == 0 then
    0
  else
    let rho := (n : ℝ) / vol
    let sr3 := (p.σ / p.rc) ^ 3
    let sr9 := sr3 * sr3 * sr3
    (8 / 3 : ℝ) * Real.pi * (n : ℝ) * rho * p.ε * (p.σ ^ 3) * ((1 / 3 : ℝ) * sr9 - sr3)

def ljLRCFloat (n : Nat) (vol : Float) (p : LJParams Float) (shifted : Bool) : Float :=
  if shifted || n == 0 || vol <= 0.0 || p.rc <= 0.0 || p.ε <= 0.0 || p.σ <= 0.0 then
    0.0
  else
    let pi : Float := 3.141592653589793
    let nf := n.toFloat
    let rho := nf / vol
    let sr := p.σ / p.rc
    let sr3 := sr * sr * sr
    let sr9 := sr3 * sr3 * sr3
    let s3 := p.σ * p.σ * p.σ
    (8.0 / 3.0) * pi * nf * rho * p.ε * s3 * ((1.0 / 3.0) * sr9 - sr3)

def ljPairEnergyFloat (p : LJParams Float) (shifted : Bool) (uShift : Float)
    (d : Vec3 Float) : Float :=
  if p.ε <= 0.0 || p.σ <= 0.0 then
    0.0
  else
    let r2 := Vec3.normSq d
    if r2 > 0.0 && r2 <= p.rc * p.rc then
      let u := ljScalar p.ε p.σ r2
      if shifted then u - uShift else u
    else
      0.0

/-- Force on atom `i` due to atom `j`, given displacement `d = r_j - r_i` (e.g. `PBC.minImageFloat box ri rj`). -/
def ljPairForceFloat (p : LJParams Float) (d : Vec3 Float) : Vec3 Float :=
  if p.ε <= 0.0 || p.σ <= 0.0 then
    0
  else
    let r2 := Vec3.normSq d
    if r2 > 0.0 && r2 <= p.rc * p.rc then
      (-ljForceCoeff p.ε p.σ r2) • d
    else
      0

def ljEvalPairsFloat (positions : Array (Vec3 Float)) (box? : Option (PBC.Box Float))
    (p : LJParams Float) (shifted : Bool) (pairs : Array (Nat × Nat)) :
    Float × Float × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let mut energy : Float := 0.0
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  if p.ε <= 0.0 || p.σ <= 0.0 then
    return (0.0, 0.0, forces)
  let uShift := if shifted && p.rc > 0.0 then ljScalar p.ε p.σ (p.rc * p.rc) else 0.0
  for (i, j) in pairs do
    if hi : i < n then
      if hj : j < n then
        let ri := positions[i]
        let rj := positions[j]
        let d := match box? with
          | some box => PBC.minImageFloat box ri rj
          | none => rj - ri
        let r2 := Vec3.normSq d
        if r2 > 0.0 && r2 <= p.rc * p.rc then
          let u := ljScalar p.ε p.σ r2
          energy := energy + (if shifted then u - uShift else u)
          let fij := (-ljForceCoeff p.ε p.σ r2) • d
          forces := forces.set! i (forces[i]! + fij)
          forces := forces.set! j (forces[j]! - fij)
  let lrc := match box? with
    | some box => ljLRCFloat n (PBC.Box.volume box) p shifted
    | none => 0.0
  return (energy, lrc, forces)

def ljEvalFloat (positions : Array (Vec3 Float)) (box? : Option (PBC.Box Float))
    (p : LJParams Float) (shifted : Bool) : Float × Float × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let mut energy : Float := 0.0
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  if p.ε <= 0.0 || p.σ <= 0.0 then
    return (0.0, 0.0, forces)
  let uShift := if shifted && p.rc > 0.0 then ljScalar p.ε p.σ (p.rc * p.rc) else 0.0
  for i in [:n] do
    for j in [i+1:n] do
      let ri := positions[i]!
      let rj := positions[j]!
      let d := match box? with
        | some box => PBC.minImageFloat box ri rj
        | none => rj - ri
      let r2 := Vec3.normSq d
      if r2 > 0.0 && r2 <= p.rc * p.rc then
        let u := ljScalar p.ε p.σ r2
        energy := energy + (if shifted then u - uShift else u)
        let fij := (-ljForceCoeff p.ε p.σ r2) • d
        forces := forces.set! i (forces[i]! + fij)
        forces := forces.set! j (forces[j]! - fij)
  let lrc := match box? with
    | some box => ljLRCFloat n (PBC.Box.volume box) p shifted
    | none => 0.0
  return (energy, lrc, forces)

/-! ### Exact Theorems (M1-03..M1-05) -/

private theorem hasDerivAt_ljScalar (ε σ r2 : ℝ) (hr2 : r2 ≠ 0) :
    HasDerivAt (fun t => ljScalar ε σ t) (-(1 / 2 : ℝ) * ljForceCoeff ε σ r2) r2 := by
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
      fun t => ljScalar ε σ t := by
    funext t
    unfold ljScalar
    ring
  rw [hfn] at hdiff
  convert hdiff using 1
  unfold ljForceCoeff
  field_simp
  ring

private theorem hasGradientAt_ljEnergyPair (p : LJParams ℝ) (x y : Vec3 ℝ) (hxy : x ≠ y) :
    HasGradientAt (fun r => ljEnergyPair p r y) (-ljForcePair p x y) x := by
  have hr2 : Vec3.normSq (x - y) ≠ 0 := by
    rw [Vec3.normSq_eq_norm_sq, ne_eq, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero]
    exact hxy
  have hnorm := Vec3.hasGradientAt_normSq_sub y x
  have hd := hasDerivAt_ljScalar p.ε p.σ (Vec3.normSq (x - y)) hr2
  have hcomp := Vec3.hasGradientAt_comp_real (f := fun r => Vec3.normSq (r - y)) hd hnorm
  have hfn : (fun r => ljScalar p.ε p.σ (Vec3.normSq (r - y))) =
      fun r => ljEnergyPair p r y := rfl
  rw [hfn] at hcomp
  convert hcomp using 1
  unfold ljForcePair
  rw [smul_smul, ← neg_smul]
  have hcoeff : -ljForceCoeff p.ε p.σ (Vec3.normSq (x - y)) =
      -(1 / 2 : ℝ) * ljForceCoeff p.ε p.σ (Vec3.normSq (x - y)) * 2 := by ring
  rw [hcoeff]

private theorem totalLJEnergy_update {N : ℕ} (p : LJParams ℝ) (r : Fin N → Vec3 ℝ) (k : Fin N) :
    ∃ C : ℝ, ∀ rk : Vec3 ℝ,
      totalLJEnergy p (Function.update r k rk) =
        (∑ j ∈ Finset.univ.erase k, ljEnergyPair p rk (r j)) + C := by
  let f : (Fin N → Vec3 ℝ) → Fin N → Fin N → ℝ :=
    fun pos i j => if i = j then 0 else ljEnergyPair p (pos i) (pos j)
  let C : ℝ := (1 / 2 : ℝ) *
    ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, f r i j
  refine ⟨C, fun rk => ?_⟩
  let r' := Function.update r k rk
  have hr'_ne : ∀ {j : Fin N}, j ≠ k → r' j = r j := fun hj => Function.update_of_ne hj rk r
  have hrow : ∑ j : Fin N, f r' k j = ∑ j ∈ Finset.univ.erase k, ljEnergyPair p rk (r j) := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    simp only [f, ↓reduceIte, zero_add]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hjk : j ≠ k := Finset.ne_of_mem_erase hj
    simp [r', hjk.symm, hr'_ne hjk]
  have hother : ∀ i ∈ Finset.univ.erase k,
      ∑ j : Fin N, f r' i j = ljEnergyPair p rk (r i) + ∑ j ∈ Finset.univ.erase k, f r i j := by
    intro i hi
    have hik : i ≠ k := Finset.ne_of_mem_erase hi
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have h1 : f r' i k = ljEnergyPair p rk (r i) := by
      simp [f, hik, r', ljEnergyPair_symm]
    have h2 : ∑ j ∈ Finset.univ.erase k, f r' i j = ∑ j ∈ Finset.univ.erase k, f r i j := by
      refine Finset.sum_congr rfl fun j hj => ?_
      have hjk : j ≠ k := Finset.ne_of_mem_erase hj
      simp [f, hr'_ne hik, hr'_ne hjk]
    rw [h1, h2]
  have hsum : ∑ i : Fin N, ∑ j : Fin N, f r' i j =
      2 * (∑ j ∈ Finset.univ.erase k, ljEnergyPair p rk (r j)) +
      ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, f r i j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    rw [hrow]
    have hsum_other : ∑ i ∈ Finset.univ.erase k, ∑ j : Fin N, f r' i j =
        (∑ i ∈ Finset.univ.erase k, ljEnergyPair p rk (r i)) +
        ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, f r i j := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl hother
    rw [hsum_other]
    ring
  unfold totalLJEnergy
  change (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, f r' i j =
    (∑ j ∈ Finset.univ.erase k, ljEnergyPair p rk (r j)) + C
  rw [hsum]
  dsimp [C]
  ring

/-- **M1-03**: Analytical pair force equals `-∇_{r_i} U_LJ(r)` for distinct atom positions. -/
theorem ljForce_eq_neg_grad {N : ℕ} (p : LJParams ℝ) (r : Fin N → Vec3 ℝ)
    (hr : ∀ i j, i ≠ j → r i ≠ r j) (i : Fin N) :
    HasGradientAt (fun ri => totalLJEnergy p (Function.update r i ri)) (-ljForce p r i) (r i) := by
  rcases totalLJEnergy_update p r i with ⟨C, hupd⟩
  have hfun : (fun ri => totalLJEnergy p (Function.update r i ri)) =
      fun ri => (∑ j ∈ Finset.univ.erase i, ljEnergyPair p ri (r j)) + C :=
    funext hupd
  rw [hfun]
  have hsum : HasGradientAt (fun ri => ∑ j ∈ Finset.univ.erase i, ljEnergyPair p ri (r j))
      (∑ j ∈ Finset.univ.erase i, -ljForcePair p (r i) (r j)) (r i) := by
    refine Vec3.hasGradientAt_sum fun j hj => ?_
    have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    exact hasGradientAt_ljEnergyPair p (r i) (r j) (hr i j hij)
  have hadd : HasGradientAt (fun ri => (∑ j ∈ Finset.univ.erase i, ljEnergyPair p ri (r j)) + C)
      (∑ j ∈ Finset.univ.erase i, -ljForcePair p (r i) (r j)) (r i) := by
    simpa [sub_neg_eq_add] using Vec3.hasGradientAt_sub_const (-C) hsum
  have hforce : ∑ j ∈ Finset.univ.erase i, -ljForcePair p (r i) (r j) = -ljForce p r i := by
    rw [Finset.sum_neg_distrib]
    congr 1
    unfold ljForce
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    simp only [↓reduceIte, zero_add]
    refine Finset.sum_congr rfl fun j hj => ?_
    have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    simp [hij]
  rwa [hforce] at hadd

/-- **M1-04**: Pair forces obey Newton's 3rd law (`F_{ji} = -F_{ij}`) and total force sums to zero. -/
theorem ljForce_newton3 {N : ℕ} (p : LJParams ℝ) (r : Fin N → Vec3 ℝ) :
    (∀ i j, ljForcePair p (r j) (r i) = -ljForcePair p (r i) (r j)) ∧
    ∑ i : Fin N, ljForce p r i = 0 := by
  have hpair : ∀ a b : Vec3 ℝ, ljForcePair p b a = -ljForcePair p a b := fun a b => by
    unfold ljForcePair
    rw [Vec3.normSq_sub_comm, show b - a = -(a - b) by abel, smul_neg]
  refine ⟨fun i j => hpair (r i) (r j), ?_⟩
  let S : Vec3 ℝ := ∑ i : Fin N, ljForce p r i
  have hneg : S = -S := by
    dsimp [S, ljForce]
    conv_lhs => rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    by_cases hij : i = j
    · subst hij; simp
    · simp only [hij, Ne.symm hij, ↓reduceIte, hpair (r i) (r j)]
  have h2 : (2 : ℝ) • S = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp hneg
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-- **M1-05**: Open-boundary total LJ energy is invariant under `SE(3)` rigid motions. -/
theorem ljEnergy_se3_invariant {N : ℕ} (p : LJParams ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    totalLJEnergy p (fun i => Vec3.rotate R (r i) + t) = totalLJEnergy p r := by
  unfold totalLJEnergy
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  split_ifs with hij
  · rfl
  · unfold ljEnergyPair
    have hdiff : (Vec3.rotate R (r i) + t) - (Vec3.rotate R (r j) + t) =
        Vec3.rotate R (r i - r j) := by
      ext <;> simp [Vec3.rotate] <;> ring
    rw [hdiff, Vec3.normSq_rotate R hR]

end AtomsLean.LennardJones

end
