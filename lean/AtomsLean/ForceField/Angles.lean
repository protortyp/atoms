module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.InverseDeriv
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.FDeriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith

@[expose] public section

namespace AtomsLean.ForceField.Angles

open AtomsLean

/-- Harmonic angle term with `Nat` atom indices (for `Float` / `Oracle` evaluation). -/
structure AngleTerm (α : Type*) where
  i : Nat
  j : Nat
  k : Nat
  θ0 : α
  kθ : α
  deriving Repr, BEq, DecidableEq

/-- Harmonic angle term with bounded `Fin N` atom indices (for `ℝ` system proofs). -/
structure AngleSpec (N : ℕ) where
  i : Fin N
  j : Fin N
  k : Fin N
  θ0 : ℝ
  kθ : ℝ

/-- Distinct atom indices and strictly non-collinear non-zero bonds so `arccos` is differentiable. -/
def AngleValid {N : ℕ} (t : AngleSpec N) (r : Fin N → Vec3 ℝ) : Prop :=
  t.i ≠ t.j ∧ t.j ≠ t.k ∧ t.i ≠ t.k ∧
  r t.i - r t.j ≠ 0 ∧ r t.k - r t.j ≠ 0 ∧
  |Vec3.dot (r t.i - r t.j) (r t.k - r t.j)| <
    Vec3.norm (r t.i - r t.j) * Vec3.norm (r t.k - r t.j)

/-! ### Gradient & Rotation Helpers -/

-- Explicit `Matrix` wrappers avoid `implicit` transparency mismatches with `Fin 3 → Fin 3 → ℝ` in `simp`.
private theorem rotate_zero_mat (R : Matrix (Fin 3) (Fin 3) ℝ) :
    Vec3.rotate R 0 = 0 := Vec3.rotate_zero R

private theorem rotate_add_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (u v : Vec3 ℝ) :
    Vec3.rotate R (u + v) = Vec3.rotate R u + Vec3.rotate R v := Vec3.rotate_add R u v

private theorem rotate_sub_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (u v : Vec3 ℝ) :
    Vec3.rotate R (u - v) = Vec3.rotate R u - Vec3.rotate R v := Vec3.rotate_sub R u v

private theorem rotate_neg_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (u : Vec3 ℝ) :
    Vec3.rotate R (-u) = -Vec3.rotate R u := Vec3.rotate_neg R u

private theorem rotate_smul_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (c : ℝ) (u : Vec3 ℝ) :
    Vec3.rotate R (c • u) = c • Vec3.rotate R u := Vec3.rotate_smul R c u

private theorem hasGradientAt_mul {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E] {f g : E → ℝ} {f' g' x : E}
    (hf : HasGradientAt f f' x) (hg : HasGradientAt g g' x) :
    HasGradientAt (fun y => f y * g y) (f x • g' + g x • f') x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_add, map_smul, map_smul]
  exact hf.hasFDerivAt.fun_mul hg.hasFDerivAt

private theorem hasGradientAt_inv {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E] {f : E → ℝ} {f' x : E}
    (hf : HasGradientAt f f' x) (hx : f x ≠ 0) :
    HasGradientAt (fun y => (f y)⁻¹) (-(f x ^ 2)⁻¹ • f') x :=
  Vec3.hasGradientAt_comp_real (hasDerivAt_inv hx) hf

private theorem hasGradientAt_div {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E] {f g : E → ℝ} {f' g' x : E}
    (hf : HasGradientAt f f' x) (hg : HasGradientAt g g' x) (hx : g x ≠ 0) :
    HasGradientAt (fun y => f y / g y) ((1 / g x) • f' - (f x / g x ^ 2) • g') x := by
  have hinv := hasGradientAt_inv hg hx
  have hmul := hasGradientAt_mul hf hinv
  have hfn : (fun y => f y * (g y)⁻¹) = fun y => f y / g y := funext fun y => div_eq_mul_inv _ _
  rw [hfn] at hmul
  convert hmul using 1
  simp only [smul_neg, neg_smul, div_eq_mul_inv, one_mul]
  module

private theorem hasGradientAt_const' {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [CompleteSpace E] (c : ℝ) (x : E) : HasGradientAt (fun _ : E => c) (0 : E) x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_zero]
  exact hasFDerivAt_const c x

private theorem hasGradientAt_norm_sub_left (a x : Vec3 ℝ) (h : x ≠ a) :
    HasGradientAt (fun y => Vec3.norm (y - a)) ((1 / Vec3.norm (x - a)) • (x - a)) x := by
  have hsq : Vec3.normSq (x - a) ≠ 0 := by
    rw [Vec3.normSq_eq_norm_sq, ne_eq, sq_eq_zero_iff, norm_eq_zero, sub_eq_zero]
    exact h
  have hgrad_sq := Vec3.hasGradientAt_normSq_sub a x
  have hsqrt := Real.hasDerivAt_sqrt hsq
  have hcomp := Vec3.hasGradientAt_comp_real (f := fun y => Vec3.normSq (y - a)) hsqrt hgrad_sq
  have hfn : (fun y => √(Vec3.normSq (y - a))) = fun y => Vec3.norm (y - a) := rfl
  rw [hfn] at hcomp
  convert hcomp using 1
  rw [smul_smul]
  congr 1
  unfold Vec3.norm
  have hpos : 0 < √(Vec3.normSq (x - a)) :=
    Real.sqrt_pos.mpr (lt_of_le_of_ne (Vec3.normSq_nonneg _) hsq.symm)
  field_simp

private theorem hasGradientAt_norm_sub_right (a x : Vec3 ℝ) (h : a ≠ x) :
    HasGradientAt (fun y => Vec3.norm (a - y)) ((-(1 / Vec3.norm (a - x))) • (a - x)) x := by
  have hfn : (fun y => Vec3.norm (a - y)) = fun y => Vec3.norm (y - a) := by
    funext y; unfold Vec3.norm; rw [Vec3.normSq_sub_comm]
  rw [hfn]
  have h' := hasGradientAt_norm_sub_left a x h.symm
  convert h' using 1
  have hnorm : Vec3.norm (x - a) = Vec3.norm (a - x) := by
    unfold Vec3.norm; rw [Vec3.normSq_sub_comm]
  rw [hnorm, show x - a = -(a - x) by abel, smul_neg, neg_smul]

private theorem hasGradientAt_dot_sub_left (v x a : Vec3 ℝ) :
    HasGradientAt (fun y => Vec3.dot (y - a) v) v x := by
  have hfn : (fun y => Vec3.dot (y - a) v) = fun y => Vec3.dot v y - Vec3.dot v a := by
    funext y; unfold Vec3.dot; simp only [Vec3.sub_x, Vec3.sub_y, Vec3.sub_z]; ring
  rw [hfn]
  exact Vec3.hasGradientAt_sub_const (Vec3.dot v a) (Vec3.hasGradientAt_dot_right v x)

-- Algebraic expansion avoids the `AddCommGroup` diamond on `(hasFDerivAt_const a x).sub (hasFDerivAt_id x)`.
private theorem hasGradientAt_dot_sub_both (a b x : Vec3 ℝ) :
    HasGradientAt (fun y => Vec3.dot (a - y) (b - y)) (-((a - x) + (b - x))) x := by
  have hfn : (fun y => Vec3.dot (a - y) (b - y)) =
      fun y => (Vec3.normSq y - Vec3.dot (a + b) y) + Vec3.dot a b := by
    funext y
    unfold Vec3.normSq Vec3.dot
    simp only [Vec3.sub_x, Vec3.sub_y, Vec3.sub_z, Vec3.add_x, Vec3.add_y, Vec3.add_z]
    ring
  rw [hfn]
  have h1 := Vec3.hasGradientAt_normSq x
  have h2 := Vec3.hasGradientAt_dot_right (a + b) x
  have h12 := Vec3.hasGradientAt_sub h1 h2
  have h123 := Vec3.hasGradientAt_sub_const (-(Vec3.dot a b)) h12
  simp only [sub_neg_eq_add] at h123
  convert h123 using 1
  ext <;> simp <;> ring

/-! ### Exact `ℝ` 3-Body Angle Potential & Forces -/

noncomputable def cosAngle (u v : Vec3 ℝ) : ℝ :=
  Vec3.dot u v / (Vec3.norm u * Vec3.norm v)

noncomputable def angleTheta (u v : Vec3 ℝ) : ℝ :=
  Real.arccos (cosAngle u v)

noncomputable def angleEnergy3 (kθ θ0 : ℝ) (ri rj rk : Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * kθ * (angleTheta (ri - rj) (rk - rj) - θ0) ^ 2

noncomputable def angleForces3 (kθ θ0 : ℝ) (ri rj rk : Vec3 ℝ) :
    Vec3 ℝ × Vec3 ℝ × Vec3 ℝ :=
  let u := ri - rj
  let v := rk - rj
  let nu := Vec3.norm u
  let nv := Vec3.norm v
  let c := cosAngle u v
  let θ := Real.arccos c
  let s := Real.sqrt (1 - c ^ 2)
  let coeff := kθ * (θ - θ0) / s
  let fi := coeff • ((1 / (nu * nv)) • v - (c / (nu * nu)) • u)
  let fk := coeff • ((1 / (nu * nv)) • u - (c / (nv * nv)) • v)
  (fi, -(fi + fk), fk)

private theorem norm_pos_of_ne_zero {u : Vec3 ℝ} (hu : u ≠ 0) : 0 < Vec3.norm u := by
  rw [← Vec3.norm_eq_norm]
  exact norm_pos_iff.mpr hu

private theorem norm_ne_zero_of_ne_zero {u : Vec3 ℝ} (hu : u ≠ 0) : Vec3.norm u ≠ 0 :=
  ne_of_gt (norm_pos_of_ne_zero hu)

private theorem abs_cosAngle_lt_one_of_sq {u v : Vec3 ℝ} (hu : u ≠ 0) (hv : v ≠ 0)
    (hnc : |Vec3.dot u v| < Vec3.norm u * Vec3.norm v) :
    cosAngle u v ≠ -1 ∧ cosAngle u v ≠ 1 := by
  have hden : 0 < Vec3.norm u * Vec3.norm v :=
    mul_pos (norm_pos_of_ne_zero hu) (norm_pos_of_ne_zero hv)
  have habs : |cosAngle u v| < 1 := by
    unfold cosAngle
    rw [abs_div, abs_of_pos hden, div_lt_one hden]
    exact hnc
  rcases abs_lt.mp habs with ⟨h1, h2⟩
  exact ⟨ne_of_gt h1, ne_of_lt h2⟩

private theorem hasDerivAt_harmonic (k θ0 θ : ℝ) :
    HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * k * (t - θ0) ^ 2) (k * (θ - θ0)) θ := by
  have hsub : HasDerivAt (fun t : ℝ => t - θ0) 1 θ := (hasDerivAt_id θ).sub_const θ0
  have hpow := hsub.pow 2
  have hmul := hpow.const_mul ((1 / 2 : ℝ) * k)
  convert hmul using 1
  simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, mul_one]
  ring

private theorem cosAngle_grad_i (ri rj rk : Vec3 ℝ) (hui : ri - rj ≠ 0) (hvk : rk - rj ≠ 0) :
    HasGradientAt (fun x => cosAngle (x - rj) (rk - rj))
      ((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (rk - rj) -
       (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (ri - rj))) •
         (ri - rj)) ri := by
  have hnu : Vec3.norm (ri - rj) ≠ 0 := norm_ne_zero_of_ne_zero hui
  have hnv : Vec3.norm (rk - rj) ≠ 0 := norm_ne_zero_of_ne_zero hvk
  have hdot := hasGradientAt_dot_sub_left (rk - rj) ri rj
  have hnorm := hasGradientAt_norm_sub_left rj ri (sub_ne_zero.mp hui)
  have hden : HasGradientAt (fun x => Vec3.norm (x - rj) * Vec3.norm (rk - rj))
      ((Vec3.norm (rk - rj) * (1 / Vec3.norm (ri - rj))) • (ri - rj)) ri := by
    have hmul := Vec3.hasGradientAt_const_smul (Vec3.norm (rk - rj)) hnorm
    have hfn : (fun x => Vec3.norm (rk - rj) * Vec3.norm (x - rj)) =
        fun x => Vec3.norm (x - rj) * Vec3.norm (rk - rj) := by funext x; ring
    rw [hfn, smul_smul] at hmul
    exact hmul
  have hcos := hasGradientAt_div hdot hden (mul_ne_zero hnu hnv)
  have hcos_fn :
      (fun x => Vec3.dot (x - rj) (rk - rj) / (Vec3.norm (x - rj) * Vec3.norm (rk - rj))) =
      fun x => cosAngle (x - rj) (rk - rj) := rfl
  rw [hcos_fn] at hcos
  convert hcos using 1
  rw [smul_smul]
  congr 1
  congr 1
  unfold cosAngle
  field_simp

private theorem cosAngle_grad_k (ri rj rk : Vec3 ℝ) (hui : ri - rj ≠ 0) (hvk : rk - rj ≠ 0) :
    HasGradientAt (fun z => cosAngle (ri - rj) (z - rj))
      ((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (ri - rj) -
       (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (rk - rj) * Vec3.norm (rk - rj))) •
         (rk - rj)) rk := by
  have hfn : (fun z => cosAngle (ri - rj) (z - rj)) = fun z => cosAngle (z - rj) (ri - rj) := by
    funext z; unfold cosAngle; rw [Vec3.dot_comm, mul_comm]
  rw [hfn]
  have h := cosAngle_grad_i rk rj ri hvk hui
  convert h using 1
  rw [mul_comm (Vec3.norm (rk - rj)) (Vec3.norm (ri - rj))]
  congr 2
  unfold cosAngle
  rw [Vec3.dot_comm, mul_comm (Vec3.norm (rk - rj)) (Vec3.norm (ri - rj))]

private theorem cosAngle_grad_j (ri rj rk : Vec3 ℝ) (hui : ri - rj ≠ 0) (hvk : rk - rj ≠ 0) :
    HasGradientAt (fun y => cosAngle (ri - y) (rk - y))
      (-(((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (rk - rj) -
          (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (ri - rj))) •
            (ri - rj)) +
         ((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (ri - rj) -
          (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (rk - rj) * Vec3.norm (rk - rj))) •
            (rk - rj)))) rj := by
  have hnu : Vec3.norm (ri - rj) ≠ 0 := norm_ne_zero_of_ne_zero hui
  have hnv : Vec3.norm (rk - rj) ≠ 0 := norm_ne_zero_of_ne_zero hvk
  have hdot := hasGradientAt_dot_sub_both ri rk rj
  have hnu_g := hasGradientAt_norm_sub_right ri rj (sub_ne_zero.mp hui)
  have hnv_g := hasGradientAt_norm_sub_right rk rj (sub_ne_zero.mp hvk)
  have hden := hasGradientAt_mul hnu_g hnv_g
  have hcos := hasGradientAt_div hdot hden (mul_ne_zero hnu hnv)
  have hcos_fn :
      (fun y => Vec3.dot (ri - y) (rk - y) / (Vec3.norm (ri - y) * Vec3.norm (rk - y))) =
      fun y => cosAngle (ri - y) (rk - y) := rfl
  rw [hcos_fn] at hcos
  convert hcos using 1
  have hu_coef :
      (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (ri - rj))) -
      1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj)) =
      -(1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) -
      (Vec3.dot (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj)) ^ 2) *
      (Vec3.norm (rk - rj) * -(1 / Vec3.norm (ri - rj))) := by
    unfold cosAngle; field_simp; ring
  have hv_coef :
      (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (rk - rj) * Vec3.norm (rk - rj))) -
      1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj)) =
      -(1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) -
      (Vec3.dot (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj)) ^ 2) *
      (Vec3.norm (ri - rj) * -(1 / Vec3.norm (rk - rj))) := by
    unfold cosAngle; field_simp; ring
  have hLHS :
      -(((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (rk - rj) -
          (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (ri - rj))) •
            (ri - rj)) +
         ((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (ri - rj) -
          (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (rk - rj) * Vec3.norm (rk - rj))) •
            (rk - rj))) =
      ((cosAngle (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (ri - rj))) -
        1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (ri - rj) +
      ((cosAngle (ri - rj) (rk - rj) / (Vec3.norm (rk - rj) * Vec3.norm (rk - rj))) -
        1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (rk - rj) := by module
  rw [hLHS, hu_coef, hv_coef]
  module

private theorem angleEnergy3_grad_of_cosGrad {f : Vec3 ℝ → ℝ} {g x : Vec3 ℝ}
    (kθ θ0 : ℝ) (u v : Vec3 ℝ) (hu : u ≠ 0) (hv : v ≠ 0)
    (hnc : |Vec3.dot u v| < Vec3.norm u * Vec3.norm v)
    (hf : HasGradientAt f g x) (hfx : f x = cosAngle u v) :
    HasGradientAt (fun y => (1 / 2 : ℝ) * kθ * (Real.arccos (f y) - θ0) ^ 2)
      (-(kθ * (Real.arccos (cosAngle u v) - θ0) / Real.sqrt (1 - cosAngle u v ^ 2)) • g) x := by
  have hc_lt := abs_cosAngle_lt_one_of_sq hu hv hnc
  rw [← hfx] at hc_lt
  have harccos := Vec3.hasGradientAt_comp_real (f := f) (Real.hasDerivAt_arccos hc_lt.1 hc_lt.2) hf
  have hquad := hasDerivAt_harmonic kθ θ0 (Real.arccos (f x))
  have hcomp := Vec3.hasGradientAt_comp_real (f := fun y => Real.arccos (f y)) hquad harccos
  convert hcomp using 1
  rw [smul_smul, hfx]
  congr 1
  ring

theorem angleEnergy3_eq_neg_grad (kθ θ0 : ℝ) (ri rj rk : Vec3 ℝ)
    (hui : ri - rj ≠ 0) (hvk : rk - rj ≠ 0)
    (hnc : |Vec3.dot (ri - rj) (rk - rj)| < Vec3.norm (ri - rj) * Vec3.norm (rk - rj)) :
    HasGradientAt (fun x => angleEnergy3 kθ θ0 x rj rk) (-(angleForces3 kθ θ0 ri rj rk).1) ri ∧
    HasGradientAt (fun y => angleEnergy3 kθ θ0 ri y rk) (-(angleForces3 kθ θ0 ri rj rk).2.1) rj ∧
    HasGradientAt (fun z => angleEnergy3 kθ θ0 ri rj z) (-(angleForces3 kθ θ0 ri rj rk).2.2) rk := by
  refine ⟨?_, ?_, ?_⟩
  · have h := angleEnergy3_grad_of_cosGrad kθ θ0 (ri - rj) (rk - rj) hui hvk hnc
      (cosAngle_grad_i ri rj rk hui hvk) rfl
    have hgrad :
        -(kθ * (Real.arccos (cosAngle (ri - rj) (rk - rj)) - θ0) /
          Real.sqrt (1 - cosAngle (ri - rj) (rk - rj) ^ 2)) •
        ((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (rk - rj) -
         (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (ri - rj))) •
           (ri - rj)) =
        -(angleForces3 kθ θ0 ri rj rk).1 := by
      unfold angleForces3
      rw [neg_smul]
    rw [hgrad] at h
    exact h
  · have h := angleEnergy3_grad_of_cosGrad kθ θ0 (ri - rj) (rk - rj) hui hvk hnc
      (cosAngle_grad_j ri rj rk hui hvk) rfl
    have hgrad :
        -(kθ * (Real.arccos (cosAngle (ri - rj) (rk - rj)) - θ0) /
          Real.sqrt (1 - cosAngle (ri - rj) (rk - rj) ^ 2)) •
        (-(((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (rk - rj) -
            (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (ri - rj) * Vec3.norm (ri - rj))) •
              (ri - rj)) +
           ((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (ri - rj) -
            (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (rk - rj) * Vec3.norm (rk - rj))) •
              (rk - rj)))) =
        -(angleForces3 kθ θ0 ri rj rk).2.1 := by
      unfold angleForces3
      dsimp only
      module
    rw [hgrad] at h
    exact h
  · have h := angleEnergy3_grad_of_cosGrad kθ θ0 (ri - rj) (rk - rj) hui hvk hnc
      (cosAngle_grad_k ri rj rk hui hvk) rfl
    have hgrad :
        -(kθ * (Real.arccos (cosAngle (ri - rj) (rk - rj)) - θ0) /
          Real.sqrt (1 - cosAngle (ri - rj) (rk - rj) ^ 2)) •
        ((1 / (Vec3.norm (ri - rj) * Vec3.norm (rk - rj))) • (ri - rj) -
         (cosAngle (ri - rj) (rk - rj) / (Vec3.norm (rk - rj) * Vec3.norm (rk - rj))) •
           (rk - rj)) =
        -(angleForces3 kθ θ0 ri rj rk).2.2 := by
      unfold angleForces3
      rw [neg_smul]
    rw [hgrad] at h
    exact h

theorem angleForces3_newton3 (kθ θ0 : ℝ) (ri rj rk : Vec3 ℝ) :
    let (fi, fj, fk) := angleForces3 kθ θ0 ri rj rk
    fi + fj + fk = 0 := by
  dsimp only [angleForces3]
  abel

theorem angleEnergy3_se3_invariant (kθ θ0 : ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (ri rj rk : Vec3 ℝ) :
    angleEnergy3 kθ θ0 (Vec3.rotate R ri + t) (Vec3.rotate R rj + t) (Vec3.rotate R rk + t) =
      angleEnergy3 kθ θ0 ri rj rk := by
  have hsub1 : (Vec3.rotate R ri + t) - (Vec3.rotate R rj + t) = Vec3.rotate R (ri - rj) := by
    ext <;> simp [Vec3.rotate] <;> ring
  have hsub2 : (Vec3.rotate R rk + t) - (Vec3.rotate R rj + t) = Vec3.rotate R (rk - rj) := by
    ext <;> simp [Vec3.rotate] <;> ring
  unfold angleEnergy3 angleTheta cosAngle
  rw [hsub1, hsub2, Vec3.dot_rotate R hR, Vec3.norm_rotate R hR, Vec3.norm_rotate R hR]

theorem angleForces3_so3_equivariant (kθ θ0 : ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (ri rj rk : Vec3 ℝ) :
    let (fi, fj, fk) := angleForces3 kθ θ0 ri rj rk
    angleForces3 kθ θ0 (Vec3.rotate R ri + t) (Vec3.rotate R rj + t) (Vec3.rotate R rk + t) =
      (Vec3.rotate R fi, Vec3.rotate R fj, Vec3.rotate R fk) := by
  have hsub1 : (Vec3.rotate R ri + t) - (Vec3.rotate R rj + t) = Vec3.rotate R (ri - rj) := by
    ext <;> simp [Vec3.rotate] <;> ring
  have hsub2 : (Vec3.rotate R rk + t) - (Vec3.rotate R rj + t) = Vec3.rotate R (rk - rj) := by
    ext <;> simp [Vec3.rotate] <;> ring
  dsimp only [angleForces3]
  rw [hsub1, hsub2, Vec3.norm_rotate R hR, Vec3.norm_rotate R hR]
  have hcos : cosAngle (Vec3.rotate R (ri - rj)) (Vec3.rotate R (rk - rj)) =
      cosAngle (ri - rj) (rk - rj) := by
    unfold cosAngle
    rw [Vec3.dot_rotate R hR, Vec3.norm_rotate R hR, Vec3.norm_rotate R hR]
  rw [hcos]
  simp only [rotate_neg_mat, rotate_add_mat, rotate_sub_mat, rotate_smul_mat]

/-! ### System-Level `Fin N` Angle Energy, Forces & **M2-02** -/

noncomputable def termEnergy {N : ℕ} (t : AngleSpec N) (r : Fin N → Vec3 ℝ) : ℝ :=
  angleEnergy3 t.kθ t.θ0 (r t.i) (r t.j) (r t.k)

noncomputable def termForceOn {N : ℕ} (t : AngleSpec N) (r : Fin N → Vec3 ℝ) (m : Fin N) : Vec3 ℝ :=
  let f := angleForces3 t.kθ t.θ0 (r t.i) (r t.j) (r t.k)
  (if m = t.i then f.1 else 0) + (if m = t.j then f.2.1 else 0) + (if m = t.k then f.2.2 else 0)

noncomputable def totalAngleEnergy {N : ℕ} (angles : List (AngleSpec N)) (r : Fin N → Vec3 ℝ) : ℝ :=
  (angles.map fun t => termEnergy t r).sum

noncomputable def totalAngleForce {N : ℕ} (angles : List (AngleSpec N)) (r : Fin N → Vec3 ℝ)
    (m : Fin N) : Vec3 ℝ :=
  (angles.map fun t => termForceOn t r m).sum

private theorem termEnergy_eq_neg_grad {N : ℕ} (t : AngleSpec N) (r : Fin N → Vec3 ℝ)
    (ht : AngleValid t r) (m : Fin N) :
    HasGradientAt (fun rm => termEnergy t (Function.update r m rm)) (-termForceOn t r m) (r m) := by
  rcases ht with ⟨hij, hjk, hik, hui, hvk, hnc⟩
  have hall := angleEnergy3_eq_neg_grad t.kθ t.θ0 (r t.i) (r t.j) (r t.k) hui hvk hnc
  by_cases hmi : m = t.i
  · subst hmi
    have hfun : (fun rm => termEnergy t (Function.update r t.i rm)) =
        fun rm => angleEnergy3 t.kθ t.θ0 rm (r t.j) (r t.k) := by
      funext rm
      unfold termEnergy
      simp [Function.update, hij.symm, hik.symm]
    have hforce : termForceOn t r t.i = (angleForces3 t.kθ t.θ0 (r t.i) (r t.j) (r t.k)).1 := by
      unfold termForceOn
      simp [hij, hik]
    rw [hfun, hforce]
    exact hall.1
  · by_cases hmj : m = t.j
    · subst hmj
      have hfun : (fun rm => termEnergy t (Function.update r t.j rm)) =
          fun rm => angleEnergy3 t.kθ t.θ0 (r t.i) rm (r t.k) := by
        funext rm
        unfold termEnergy
        simp [Function.update, hij, hjk.symm]
      have hforce : termForceOn t r t.j = (angleForces3 t.kθ t.θ0 (r t.i) (r t.j) (r t.k)).2.1 := by
        unfold termForceOn
        simp [hij.symm, hjk]
      rw [hfun, hforce]
      exact hall.2.1
    · by_cases hmk : m = t.k
      · subst hmk
        have hfun : (fun rm => termEnergy t (Function.update r t.k rm)) =
            fun rm => angleEnergy3 t.kθ t.θ0 (r t.i) (r t.j) rm := by
          funext rm
          unfold termEnergy
          simp [Function.update, hik, hjk]
        have hforce : termForceOn t r t.k = (angleForces3 t.kθ t.θ0 (r t.i) (r t.j) (r t.k)).2.2 := by
          unfold termForceOn
          simp [hik.symm, hjk.symm]
        rw [hfun, hforce]
        exact hall.2.2
      · have hfun : (fun rm => termEnergy t (Function.update r m rm)) =
            fun _ => termEnergy t r := by
          funext rm
          unfold termEnergy
          simp [Function.update, Ne.symm hmi, Ne.symm hmj, Ne.symm hmk]
        have hforce : termForceOn t r m = 0 := by
          unfold termForceOn
          simp [hmi, hmj, hmk]
        rw [hfun, hforce, neg_zero]
        exact hasGradientAt_const' (termEnergy t r) (r m)

/-- **M2-02**: Analytical harmonic angle forces equal `-∇ U_angle` on all 3 atoms and across a system angle list. -/
theorem angleForce_eq_neg_grad {N : ℕ} (angles : List (AngleSpec N)) (r : Fin N → Vec3 ℝ)
    (hvalid : ∀ t ∈ angles, AngleValid t r) (m : Fin N) :
    HasGradientAt (fun rm => totalAngleEnergy angles (Function.update r m rm))
      (-totalAngleForce angles r m) (r m) := by
  induction angles with
  | nil =>
    simp only [totalAngleEnergy, totalAngleForce, List.map_nil, List.sum_nil, neg_zero]
    exact hasGradientAt_const' 0 (r m)
  | cons t ts ih =>
    have ht : AngleValid t r := hvalid t (by simp)
    have hts : ∀ s ∈ ts, AngleValid s r := fun s hs => hvalid s (by simp [hs])
    have ih' := ih hts
    have hhead := termEnergy_eq_neg_grad t r ht m
    have hadd := Vec3.hasGradientAt_add hhead ih'
    have hE : (fun rm => termEnergy t (Function.update r m rm) +
        totalAngleEnergy ts (Function.update r m rm)) =
        fun rm => totalAngleEnergy (t :: ts) (Function.update r m rm) := rfl
    have hF : -termForceOn t r m + -totalAngleForce ts r m = -totalAngleForce (t :: ts) r m := by
      unfold totalAngleForce
      simp only [List.map_cons, List.sum_cons]
      abel
    rw [hE, hF] at hadd
    exact hadd

theorem totalAngleForce_newton3 {N : ℕ} (angles : List (AngleSpec N)) (r : Fin N → Vec3 ℝ) :
    ∑ m : Fin N, totalAngleForce angles r m = 0 := by
  induction angles with
  | nil => simp [totalAngleForce]
  | cons t ts ih =>
    have hstep : ∀ m : Fin N, totalAngleForce (t :: ts) r m =
        termForceOn t r m + totalAngleForce ts r m := fun m => by
      simp [totalAngleForce]
    simp_rw [hstep, Finset.sum_add_distrib, ih, add_zero]
    unfold termForceOn
    simp [Finset.sum_add_distrib]
    exact angleForces3_newton3 t.kθ t.θ0 (r t.i) (r t.j) (r t.k)

theorem totalAngleEnergy_se3_invariant {N : ℕ} (angles : List (AngleSpec N))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    totalAngleEnergy angles (fun i => Vec3.rotate R (r i) + t) = totalAngleEnergy angles r := by
  induction angles with
  | nil => rfl
  | cons a as ih =>
    simp only [totalAngleEnergy, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    congr 1
    exact angleEnergy3_se3_invariant a.kθ a.θ0 R hR t (r a.i) (r a.j) (r a.k)

theorem totalAngleForce_so3_equivariant {N : ℕ} (angles : List (AngleSpec N))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) (m : Fin N) :
    totalAngleForce angles (fun i => Vec3.rotate R (r i) + t) m =
      Vec3.rotate R (totalAngleForce angles r m) := by
  induction angles with
  | nil =>
    simp only [totalAngleForce, List.map_nil, List.sum_nil]
    exact (rotate_zero_mat R).symm
  | cons a as ih =>
    simp only [totalAngleForce, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, rotate_add_mat]
    congr 1
    unfold termForceOn
    have hf := angleForces3_so3_equivariant a.kθ a.θ0 R hR t (r a.i) (r a.j) (r a.k)
    dsimp only at hf
    rw [hf]
    simp only [rotate_add_mat]
    congr 1
    · congr 1
      · split_ifs <;> simp [rotate_zero_mat]
      · split_ifs <;> simp [rotate_zero_mat]
    · split_ifs <;> simp [rotate_zero_mat]

/-! ### Executable `Float` Evaluators -/

/-- Displacement `r_i - r_j` for angle arm evaluation (`PBC.minImageFloat` returns `r_j - r_i`, so arguments are `(rj, ri)`). -/
def angleDispFloat (box? : Option (PBC.Box Float)) (rj ri : Vec3 Float) : Vec3 Float :=
  match box? with
  | some box => PBC.minImageFloat box rj ri
  | none => ri - rj

def angleEvalSingleFloat (kθ θ0 : Float) (u v : Vec3 Float) :
    Float × Vec3 Float × Vec3 Float × Vec3 Float :=
  let nu2 := Vec3.normSq u
  let nv2 := Vec3.normSq v
  if !(nu2 > 0.0 && nv2 > 0.0) then
    (0.0, 0, 0, 0)
  else
    let nu := Float.sqrt nu2
    let nv := Float.sqrt nv2
    if !(nu > 0.0 && nv > 0.0) then
      (0.0, 0, 0, 0)
    else
      let invNu := 1.0 / nu
      let invNv := 1.0 / nv
      let uHat := invNu • u
      let vHat := invNv • v
      let dotHat := Vec3.dot uHat vHat
      let crossHat := Vec3.cross uHat vHat
      let cross2 := Vec3.normSq crossHat
      let (s, θ) :=
        if cross2 > 0.0 then
          let sVal := Float.sqrt cross2
          (sVal, Float.atan2 sVal dotHat)
        else
          (0.0, if dotHat < 0.0 then 3.141592653589793 else 0.0)
      let dθ := θ - θ0
      let energy := 0.5 * kθ * dθ * dθ
      -- Guard near-collinear geometries where `sin θ` underflows and `0 / 0` would blow up forces.
      if s <= 1.0e-12 then
        (energy, 0, 0, 0)
      else
        -- Triple cross product avoids parallel cancellation near `θ = 0, π`.
        let cHat := (1.0 / s) • crossHat
        let kd := kθ * dθ
        let fi := (-kd * invNu) • Vec3.cross uHat cHat
        let fk := (kd * invNv) • Vec3.cross vHat cHat
        (energy, fi, -(fi + fk), fk)

def anglesEvalFloat (positions : Array (Vec3 Float)) (angles : Array (AngleTerm Float))
    (box? : Option (PBC.Box Float) := none) : Float × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let mut energy : Float := 0.0
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  for term in angles do
    if term.i < n && term.j < n && term.k < n then
      let ri := positions[term.i]!
      let rj := positions[term.j]!
      let rk := positions[term.k]!
      let u := angleDispFloat box? rj ri
      let v := angleDispFloat box? rj rk
      let (e, fi, fj, fk) := angleEvalSingleFloat term.kθ term.θ0 u v
      energy := energy + e
      forces := forces.set! term.i (forces[term.i]! + fi)
      forces := forces.set! term.j (forces[term.j]! + fj)
      forces := forces.set! term.k (forces[term.k]! + fk)
  return (energy, forces)

end AtomsLean.ForceField.Angles

end
