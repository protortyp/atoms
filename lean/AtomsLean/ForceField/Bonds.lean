module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.ForceField.Bonds

open AtomsLean

/-- Harmonic bond specification over `Fin N` atom indices for exact `ℝ` proofs. -/
structure BondTerm (N : ℕ) (α : Type*) where
  i : Fin N
  j : Fin N
  r0 : α
  k : α
  deriving Repr, BEq, DecidableEq

/-- Harmonic bond specification with `Nat` atom indices for `Float` / `Oracle` evaluation. -/
structure BondFloat where
  i : Nat
  j : Nat
  r0 : Float
  k : Float
  deriving Repr, BEq, DecidableEq

/-! ### Exact `ℝ` Harmonic Bond Potential & Forces -/

noncomputable def bondEnergyPair (r0 k : ℝ) (ri rj : Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * k * (Vec3.norm (ri - rj) - r0) ^ 2

/-- Force on atom `i` due to atom `j` under harmonic bond potential `(1/2) * k * (r - r0)^2`. -/
noncomputable def bondForcePair (r0 k : ℝ) (ri rj : Vec3 ℝ) : Vec3 ℝ :=
  let d := ri - rj
  let r := Vec3.norm d
  (-k * (r - r0) / r) • d

noncomputable def bondTermEnergy {N : ℕ} (b : BondTerm N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  bondEnergyPair b.r0 b.k (r b.i) (r b.j)

noncomputable def bondTermForce {N : ℕ} (b : BondTerm N ℝ) (r : Fin N → Vec3 ℝ) (m : Fin N) :
    Vec3 ℝ :=
  (if m = b.i then bondForcePair b.r0 b.k (r b.i) (r b.j) else 0) +
  (if m = b.j then bondForcePair b.r0 b.k (r b.j) (r b.i) else 0)

noncomputable def bondEnergy {N : ℕ} (bonds : List (BondTerm N ℝ)) (r : Fin N → Vec3 ℝ) : ℝ :=
  (bonds.map (fun b => bondTermEnergy b r)).sum

noncomputable def bondForce {N : ℕ} (bonds : List (BondTerm N ℝ)) (r : Fin N → Vec3 ℝ)
    (m : Fin N) : Vec3 ℝ :=
  (bonds.map (fun b => bondTermForce b r m)).sum

theorem bondEnergyPair_symm (r0 k : ℝ) (a b : Vec3 ℝ) :
    bondEnergyPair r0 k a b = bondEnergyPair r0 k b a := by
  unfold bondEnergyPair Vec3.norm
  rw [Vec3.normSq_sub_comm]

theorem bondForcePair_neg (r0 k : ℝ) (a b : Vec3 ℝ) :
    bondForcePair r0 k b a = -bondForcePair r0 k a b := by
  dsimp only [bondForcePair]
  have hnorm : Vec3.norm (b - a) = Vec3.norm (a - b) := by
    unfold Vec3.norm
    rw [Vec3.normSq_sub_comm]
  rw [hnorm, show b - a = -(a - b) by abel, smul_neg]

/-! ### Gradient, Newton's 3rd Law & Symmetry Proofs (M2-01) -/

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

private theorem hasDerivAt_bondScalar (r0 k r : ℝ) :
    HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * k * (t - r0) ^ 2) (k * (r - r0)) r := by
  have hsub : HasDerivAt (fun t : ℝ => t - r0) 1 r := (hasDerivAt_id r).sub_const r0
  have hpow := hsub.pow 2
  have hmul := hpow.const_mul ((1 / 2 : ℝ) * k)
  convert hmul using 1
  simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, mul_one]
  ring

private theorem hasGradientAt_bondEnergyPair_left (r0 k : ℝ) (x y : Vec3 ℝ) (hxy : x ≠ y) :
    HasGradientAt (fun z => bondEnergyPair r0 k z y) (-bondForcePair r0 k x y) x := by
  have hnorm := hasGradientAt_norm_sub y x hxy
  have hd := hasDerivAt_bondScalar r0 k (Vec3.norm (x - y))
  have hcomp := Vec3.hasGradientAt_comp_real (f := fun z => Vec3.norm (z - y)) hd hnorm
  have hfn : (fun z => (1 / 2 : ℝ) * k * (Vec3.norm (z - y) - r0) ^ 2) =
      fun z => bondEnergyPair r0 k z y := rfl
  rw [hfn] at hcomp
  convert hcomp using 1
  unfold bondForcePair
  rw [smul_smul, ← neg_smul]
  congr 1
  ring

private theorem hasGradientAt_bondTermEnergy {N : ℕ} (b : BondTerm N ℝ) (hb : b.i ≠ b.j)
    (r : Fin N → Vec3 ℝ) (hr : r b.i ≠ r b.j) (m : Fin N) :
    HasGradientAt (fun rm => bondTermEnergy b (Function.update r m rm))
      (-bondTermForce b r m) (r m) := by
  by_cases hmi : m = b.i
  · subst hmi
    have hfun : (fun rm => bondTermEnergy b (Function.update r b.i rm)) =
        fun rm => bondEnergyPair b.r0 b.k rm (r b.j) := by
      funext rm
      unfold bondTermEnergy
      simp [Function.update, hb.symm]
    have hforce : bondTermForce b r b.i = bondForcePair b.r0 b.k (r b.i) (r b.j) := by
      unfold bondTermForce
      simp [hb]
    rw [hfun, hforce]
    exact hasGradientAt_bondEnergyPair_left b.r0 b.k (r b.i) (r b.j) hr
  · by_cases hmj : m = b.j
    · subst hmj
      have hfun : (fun rm => bondTermEnergy b (Function.update r b.j rm)) =
          fun rm => bondEnergyPair b.r0 b.k rm (r b.i) := by
        funext rm
        unfold bondTermEnergy
        rw [Function.update_self, Function.update_of_ne hb, bondEnergyPair_symm]
      have hforce : bondTermForce b r b.j = bondForcePair b.r0 b.k (r b.j) (r b.i) := by
        unfold bondTermForce
        simp [hb.symm]
      rw [hfun, hforce]
      exact hasGradientAt_bondEnergyPair_left b.r0 b.k (r b.j) (r b.i) hr.symm
    · have hfun : (fun rm => bondTermEnergy b (Function.update r m rm)) =
          fun _ => bondTermEnergy b r := by
        funext rm
        unfold bondTermEnergy
        simp [Function.update, Ne.symm hmi, Ne.symm hmj]
      have hforce : bondTermForce b r m = 0 := by
        unfold bondTermForce
        simp [hmi, hmj]
      rw [hfun, hforce, neg_zero]
      exact hasGradientAt_const' (bondTermEnergy b r) (r m)

/-- **M2-01**: Analytical harmonic bond forces equal `-∇_{r_m} U_bond(r)`. -/
theorem bondForce_eq_neg_grad {N : ℕ} (bonds : List (BondTerm N ℝ))
    (hb : ∀ b ∈ bonds, b.i ≠ b.j) (r : Fin N → Vec3 ℝ)
    (hr : ∀ b ∈ bonds, r b.i ≠ r b.j) (m : Fin N) :
    HasGradientAt (fun rm => bondEnergy bonds (Function.update r m rm))
      (-bondForce bonds r m) (r m) := by
  induction bonds with
  | nil =>
    simp only [bondEnergy, bondForce, List.map_nil, List.sum_nil, neg_zero]
    exact hasGradientAt_const' 0 (r m)
  | cons b bs ih =>
    have hbi : b.i ≠ b.j := hb b (by simp)
    have hbr : r b.i ≠ r b.j := hr b (by simp)
    have hbs : ∀ c ∈ bs, c.i ≠ c.j := fun c hc => hb c (by simp [hc])
    have hrs : ∀ c ∈ bs, r c.i ≠ r c.j := fun c hc => hr c (by simp [hc])
    have ih' := ih hbs hrs
    have hhead := hasGradientAt_bondTermEnergy b hbi r hbr m
    have hadd := Vec3.hasGradientAt_add hhead ih'
    have hE : (fun rm => bondTermEnergy b (Function.update r m rm) +
        bondEnergy bs (Function.update r m rm)) =
        fun rm => bondEnergy (b :: bs) (Function.update r m rm) := rfl
    have hF : -bondTermForce b r m + -bondForce bs r m = -bondForce (b :: bs) r m := by
      unfold bondForce
      simp only [List.map_cons, List.sum_cons]
      abel
    rw [hE, hF] at hadd
    exact hadd

/-- Pairwise bond forces obey Newton's 3rd law and total system bond force sums to zero. -/
theorem bondForce_newton3 {N : ℕ} (bonds : List (BondTerm N ℝ)) (r : Fin N → Vec3 ℝ) :
    (∀ b ∈ bonds, bondForcePair b.r0 b.k (r b.j) (r b.i) = -bondForcePair b.r0 b.k (r b.i) (r b.j)) ∧
    ∑ m : Fin N, bondForce bonds r m = 0 := by
  refine ⟨fun b _ => bondForcePair_neg b.r0 b.k (r b.i) (r b.j), ?_⟩
  induction bonds with
  | nil => simp [bondForce]
  | cons b bs ih =>
    have hstep : ∀ m : Fin N, bondForce (b :: bs) r m =
        bondTermForce b r m + bondForce bs r m := fun m => by
      simp [bondForce]
    simp_rw [hstep, Finset.sum_add_distrib, ih, add_zero]
    unfold bondTermForce
    simp only [Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
    rw [bondForcePair_neg]
    abel

/-- Total harmonic bond energy is invariant under `SE(3)` rigid motions. -/
theorem bondEnergy_se3_invariant {N : ℕ} (bonds : List (BondTerm N ℝ))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    bondEnergy bonds (fun i => Vec3.rotate R (r i) + t) = bondEnergy bonds r := by
  induction bonds with
  | nil => rfl
  | cons b bs ih =>
    simp only [bondEnergy, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    congr 1
    unfold bondTermEnergy bondEnergyPair
    have hdiff : (Vec3.rotate R (r b.i) + t) - (Vec3.rotate R (r b.j) + t) =
        Vec3.rotate R (r b.i - r b.j) := by
      ext <;> simp [Vec3.rotate] <;> ring
    rw [hdiff, Vec3.norm_rotate R hR]

private theorem rotate_zero_mat (R : Matrix (Fin 3) (Fin 3) ℝ) :
    Vec3.rotate R 0 = 0 := Vec3.rotate_zero R

private theorem rotate_add_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (u v : Vec3 ℝ) :
    Vec3.rotate R (u + v) = Vec3.rotate R u + Vec3.rotate R v := Vec3.rotate_add R u v

private theorem rotate_smul_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (c : ℝ) (u : Vec3 ℝ) :
    Vec3.rotate R (c • u) = c • Vec3.rotate R u := Vec3.rotate_smul R c u

theorem bondForce_se3_equivariant {N : ℕ} (bonds : List (BondTerm N ℝ))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) (m : Fin N) :
    bondForce bonds (fun i => Vec3.rotate R (r i) + t) m =
      Vec3.rotate R (bondForce bonds r m) := by
  have hpair : ∀ r0 k (a b : Vec3 ℝ),
      bondForcePair r0 k (Vec3.rotate R a + t) (Vec3.rotate R b + t) =
        Vec3.rotate R (bondForcePair r0 k a b) := by
    intro r0 k a b
    have hdiff : (Vec3.rotate R a + t) - (Vec3.rotate R b + t) = Vec3.rotate R (a - b) := by
      ext <;> simp [Vec3.rotate] <;> ring
    dsimp only [bondForcePair]
    rw [hdiff, Vec3.norm_rotate R hR, rotate_smul_mat]
  induction bonds with
  | nil =>
    simp only [bondForce, List.map_nil, List.sum_nil]
    exact (rotate_zero_mat R).symm
  | cons b bs ih =>
    simp only [bondForce, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, rotate_add_mat]
    congr 1
    unfold bondTermForce
    rw [hpair, hpair, rotate_add_mat]
    congr 1
    · split_ifs <;> simp [rotate_zero_mat]
    · split_ifs <;> simp [rotate_zero_mat]

/-- Rotating coordinates by `R ∈ SO(3)` rotates all harmonic bond forces by `R`. -/
theorem bondForce_so3_equivariant {N : ℕ} (bonds : List (BondTerm N ℝ))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (r : Fin N → Vec3 ℝ) (m : Fin N) :
    bondForce bonds (fun i => Vec3.rotate R (r i)) m =
      Vec3.rotate R (bondForce bonds r m) := by
  simpa using bondForce_se3_equivariant bonds R hR 0 r m

/-! ### Executable `Float` Evaluators -/

def bondPairEnergyFloat (r0 k : Float) (d : Vec3 Float) : Float :=
  let r := Vec3.normFloat d
  let dr := r - r0
  0.5 * k * dr * dr

/-- Force on atom `i` due to atom `j` given `d = r_j - r_i` (e.g. `PBC.minImageFloat box ri rj`). -/
def bondPairForceFloat (r0 k : Float) (d : Vec3 Float) : Vec3 Float :=
  let r := Vec3.normFloat d
  if r > 0.0 then
    (k * (r - r0) / r) • d
  else
    0

def bondEvalFloat (positions : Array (Vec3 Float)) (bonds : Array BondFloat)
    (box? : Option (PBC.Box Float) := none) : Float × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let mut energy : Float := 0.0
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  for b in bonds do
    if b.i < n && b.j < n then
      let ri := positions[b.i]!
      let rj := positions[b.j]!
      let d := match box? with
        | some box => PBC.minImageFloat box ri rj
        | none => rj - ri
      energy := energy + bondPairEnergyFloat b.r0 b.k d
      let fij := bondPairForceFloat b.r0 b.k d
      forces := forces.set! b.i (forces[b.i]! + fij)
      forces := forces.set! b.j (forces[b.j]! - fij)
  return (energy, forces)

end AtomsLean.ForceField.Bonds

end
