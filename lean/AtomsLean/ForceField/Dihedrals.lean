module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.SpecialFunctions.Complex.Arg
public import Mathlib.Analysis.SpecialFunctions.Sqrt
public import Mathlib.Analysis.Calculus.FDeriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.LinearAlgebra.UnitaryGroup
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.ForceField.Dihedrals

open AtomsLean

/-- Periodic dihedral term with `Nat` atom indices (for `Float` / `Oracle` evaluation). -/
structure DihedralTerm (α : Type*) where
  i : Nat
  j : Nat
  k : Nat
  l : Nat
  n : Nat
  phase : α
  kPhi : α
  deriving Repr, BEq, DecidableEq

/-- Periodic dihedral term with bounded `Fin N` atom indices (for `ℝ` system proofs). -/
structure DihedralSpec (N : ℕ) where
  i : Fin N
  j : Fin N
  k : Fin N
  l : Fin N
  n : ℕ
  phase : ℝ
  kPhi : ℝ

/-- Distinct 4-atom indices and non-zero plane normals `‖b1 × b2‖ ≠ 0 ∧ ‖b2 × b3‖ ≠ 0`. -/
def DihedralValid {N : ℕ} (t : DihedralSpec N) (r : Fin N → Vec3 ℝ) : Prop :=
  t.i ≠ t.j ∧ t.i ≠ t.k ∧ t.i ≠ t.l ∧ t.j ≠ t.k ∧ t.j ≠ t.l ∧ t.k ≠ t.l ∧
  Vec3.norm (Vec3.cross (r t.j - r t.i) (r t.k - r t.j)) ≠ 0 ∧
  Vec3.norm (Vec3.cross (r t.k - r t.j) (r t.l - r t.k)) ≠ 0

-- Explicit `Matrix` wrappers avoid `implicit` transparency mismatches with `Fin 3 → Fin 3 → ℝ` in `simp`.
private theorem rotate_zero_mat (R : Matrix (Fin 3) (Fin 3) ℝ) :
    Vec3.rotate R 0 = 0 := Vec3.rotate_zero R

private theorem rotate_add_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (u v : Vec3 ℝ) :
    Vec3.rotate R (u + v) = Vec3.rotate R u + Vec3.rotate R v := Vec3.rotate_add R u v

private theorem rotate_neg_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (u : Vec3 ℝ) :
    Vec3.rotate R (-u) = -Vec3.rotate R u := Vec3.rotate_neg R u

private theorem rotate_smul_mat (R : Matrix (Fin 3) (Fin 3) ℝ) (c : ℝ) (u : Vec3 ℝ) :
    Vec3.rotate R (c • u) = c • Vec3.rotate R u := Vec3.rotate_smul R c u

/-- Complex power `(u + i v)^n` tracked in `ℝ × ℝ` so `cos(nφ)` and `sin(nφ)` remain `C^∞` across `φ = ±π`. -/
def rotPow : ℕ → ℝ → ℝ → ℝ × ℝ
  | 0, _, _ => (1, 0)
  | n + 1, u, v =>
    let (cn, sn) := rotPow n u v
    (cn * u - sn * v, sn * u + cn * v)

theorem rotPow_cos_sin (n : ℕ) (φ : ℝ) :
    rotPow n (Real.cos φ) (Real.sin φ) = (Real.cos (n * φ), Real.sin (n * φ)) := by
  induction n with
  | zero => simp [rotPow]
  | succ n ih =>
    simp only [rotPow, ih, Nat.cast_add, Nat.cast_one]
    ext
    · rw [add_mul, one_mul, Real.cos_add]
    · rw [add_mul, one_mul, Real.sin_add]

/-! ### Exact `ℝ` 4-Body Periodic Dihedral Potential & Forces -/

/-- Scaled angle coordinates `(‖b₂‖ (m · n), b₂ · (m × n))` matching `‖b₂‖ (x, y)` with `‖(X, Y)‖ = ‖b₂‖ ‖m‖ ‖n‖`. -/
noncomputable def dihedralXY (r0 r1 r2 r3 : Vec3 ℝ) : ℝ × ℝ :=
  let b1 := r1 - r0
  let b2 := r2 - r1
  let b3 := r3 - r2
  let m := Vec3.cross b1 b2
  let nv := Vec3.cross b2 b3
  (Vec3.norm b2 * Vec3.dot m nv, Vec3.dot b2 (Vec3.cross m nv))

noncomputable def dihedralEnergy4 (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ) : ℝ :=
  let (X, Y) := dihedralXY r0 r1 r2 r3
  let r := Real.sqrt (X ^ 2 + Y ^ 2)
  let (cn, sn) := rotPow n (X / r) (Y / r)
  kPhi * (1 + cn * Real.cos phase + sn * Real.sin phase)

noncomputable def dihedralForces4 (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ) :
    Vec3 ℝ × Vec3 ℝ × Vec3 ℝ × Vec3 ℝ :=
  let b1 := r1 - r0
  let b2 := r2 - r1
  let b3 := r3 - r2
  let m := Vec3.cross b1 b2
  let nv := Vec3.cross b2 b3
  let (X, Y) := dihedralXY r0 r1 r2 r3
  let r := Real.sqrt (X ^ 2 + Y ^ 2)
  let (cn, sn) := rotPow n (X / r) (Y / r)
  let dUdPhi := -kPhi * (n : ℝ) * (sn * Real.cos phase - cn * Real.sin phase)
  let nb2 := Vec3.norm b2
  let nb2Sq := Vec3.normSq b2
  let f0 := (dUdPhi * nb2 / Vec3.normSq m) • m
  let f3 := (-dUdPhi * nb2 / Vec3.normSq nv) • nv
  let f1 := (-1 - Vec3.dot b1 b2 / nb2Sq) • f0 + (Vec3.dot b3 b2 / nb2Sq) • f3
  let f2 := -(f0 + f1 + f3)
  (f0, f1, f2, f3)

theorem dihedral_lagrange_poly (b1 b2 b3 : Vec3 ℝ) :
    let m := Vec3.cross b1 b2
    let nv := Vec3.cross b2 b3
    Vec3.normSq b2 * (Vec3.dot m nv) ^ 2 + (Vec3.dot b2 (Vec3.cross m nv)) ^ 2 =
      Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv := by
  simp only [Vec3.cross, Vec3.dot, Vec3.normSq]
  ring

private theorem b2_ne_zero_of_m_ne_zero {b1 b2 : Vec3 ℝ}
    (hm : Vec3.norm (Vec3.cross b1 b2) ≠ 0) : b2 ≠ 0 := by
  intro h0
  apply hm
  simp [h0, Vec3.cross, Vec3.norm, Vec3.normSq, Vec3.dot]

theorem dihedralValid_b2_ne_zero {N : ℕ} {t : DihedralSpec N} {r : Fin N → Vec3 ℝ}
    (ht : DihedralValid t r) : Vec3.norm (r t.k - r t.j) ≠ 0 := by
  have hb := b2_ne_zero_of_m_ne_zero ht.2.2.2.2.2.2.1
  rw [← Vec3.norm_eq_norm]
  exact norm_ne_zero_iff.mpr hb

private theorem dihedralXY_sq_sum (r0 r1 r2 r3 : Vec3 ℝ) :
    let b1 := r1 - r0
    let b2 := r2 - r1
    let b3 := r3 - r2
    let m := Vec3.cross b1 b2
    let nv := Vec3.cross b2 b3
    let (X, Y) := dihedralXY r0 r1 r2 r3
    X ^ 2 + Y ^ 2 = Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv := by
  dsimp only [dihedralXY]
  rw [mul_pow, show Vec3.norm (r2 - r1) ^ 2 = Vec3.normSq (r2 - r1) by
    rw [← Vec3.norm_eq_norm, Vec3.normSq_eq_norm_sq]]
  exact dihedral_lagrange_poly (r1 - r0) (r2 - r1) (r3 - r2)

private theorem dihedralXY_pos (r0 r1 r2 r3 : Vec3 ℝ)
    (hm : Vec3.norm (Vec3.cross (r1 - r0) (r2 - r1)) ≠ 0)
    (hn : Vec3.norm (Vec3.cross (r2 - r1) (r3 - r2)) ≠ 0) :
    let (X, Y) := dihedralXY r0 r1 r2 r3
    0 < X ^ 2 + Y ^ 2 := by
  have hb2 : r2 - r1 ≠ 0 := b2_ne_zero_of_m_ne_zero hm
  have hsq := dihedralXY_sq_sum r0 r1 r2 r3
  dsimp only at hsq ⊢
  rw [hsq]
  have hm_sq : 0 < Vec3.normSq (Vec3.cross (r1 - r0) (r2 - r1)) := by
    rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; positivity
  have hn_sq : 0 < Vec3.normSq (Vec3.cross (r2 - r1) (r3 - r2)) := by
    rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; positivity
  have hb_sq : 0 < Vec3.normSq (r2 - r1) := by
    rw [Vec3.normSq_eq_norm_sq]; exact sq_pos_of_pos (norm_pos_iff.mpr hb2)
  positivity

/-- Smooth `rotPow` dihedral energy equals `kPhi * (1 + cos(n * atan2(Y, X) - phase))` everywhere off degeneracy. -/
theorem dihedralEnergy4_eq_cos_arg (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ)
    (hm : Vec3.norm (Vec3.cross (r1 - r0) (r2 - r1)) ≠ 0)
    (hn : Vec3.norm (Vec3.cross (r2 - r1) (r3 - r2)) ≠ 0) :
    let (X, Y) := dihedralXY r0 r1 r2 r3
    dihedralEnergy4 n phase kPhi r0 r1 r2 r3 =
      kPhi * (1 + Real.cos ((n : ℝ) * Complex.arg ⟨X, Y⟩ - phase)) := by
  have hXY_pos := dihedralXY_pos r0 r1 r2 r3 hm hn
  dsimp only [dihedralEnergy4] at hXY_pos ⊢
  set X := (dihedralXY r0 r1 r2 r3).1
  set Y := (dihedralXY r0 r1 r2 r3).2
  have hz_ne : (⟨X, Y⟩ : ℂ) ≠ 0 := by
    intro hz
    have hx0 : X = 0 := congrArg Complex.re hz
    have hy0 : Y = 0 := congrArg Complex.im hz
    linarith [hXY_pos, show X ^ 2 + Y ^ 2 = 0 by rw [hx0, hy0]; norm_num]
  have hnorm_c : ‖(⟨X, Y⟩ : ℂ)‖ = Real.sqrt (X ^ 2 + Y ^ 2) := by
    rw [Complex.norm_def, Complex.normSq_mk]
    simp [sq]
  have hcos : X / Real.sqrt (X ^ 2 + Y ^ 2) = Real.cos (Complex.arg ⟨X, Y⟩) := by
    rw [Complex.cos_arg hz_ne, hnorm_c]
  have hsin : Y / Real.sqrt (X ^ 2 + Y ^ 2) = Real.sin (Complex.arg ⟨X, Y⟩) := by
    rw [Complex.sin_arg, hnorm_c]
  rw [hcos, hsin, rotPow_cos_sin]
  dsimp only
  rw [add_assoc, ← Real.cos_sub]

theorem dihedralXY_rev (r0 r1 r2 r3 : Vec3 ℝ) :
    dihedralXY r3 r2 r1 r0 = dihedralXY r0 r1 r2 r3 := by
  dsimp only [dihedralXY]
  have hnorm : Vec3.norm (r1 - r2) = Vec3.norm (r2 - r1) := by
    unfold Vec3.norm; rw [Vec3.normSq_sub_comm]
  rw [hnorm]
  congr 1
  · congr 1
    simp only [Vec3.dot, Vec3.cross, Vec3.sub_x, Vec3.sub_y, Vec3.sub_z]; ring
  · simp only [Vec3.dot, Vec3.cross, Vec3.sub_x, Vec3.sub_y, Vec3.sub_z]; ring

theorem dihedralEnergy4_rev (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ) :
    dihedralEnergy4 n phase kPhi r3 r2 r1 r0 = dihedralEnergy4 n phase kPhi r0 r1 r2 r3 := by
  unfold dihedralEnergy4
  rw [dihedralXY_rev]

theorem dihedralForces4_rev (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ) :
    let f := dihedralForces4 n phase kPhi r0 r1 r2 r3
    dihedralForces4 n phase kPhi r3 r2 r1 r0 = (f.2.2.2, f.2.2.1, f.2.1, f.1) := by
  dsimp only [dihedralForces4]
  rw [dihedralXY_rev]
  have hnorm : Vec3.norm (r1 - r2) = Vec3.norm (r2 - r1) := by
    unfold Vec3.norm; rw [Vec3.normSq_sub_comm]
  have hnsq_b : Vec3.normSq (r1 - r2) = Vec3.normSq (r2 - r1) := Vec3.normSq_sub_comm r1 r2
  have hm_rev : Vec3.cross (r2 - r3) (r1 - r2) = -Vec3.cross (r2 - r1) (r3 - r2) := by
    ext <;> simp only [Vec3.cross, Vec3.neg_x, Vec3.neg_y, Vec3.neg_z,
      Vec3.sub_x, Vec3.sub_y, Vec3.sub_z] <;> ring
  have hn_rev : Vec3.cross (r1 - r2) (r0 - r1) = -Vec3.cross (r1 - r0) (r2 - r1) := by
    ext <;> simp only [Vec3.cross, Vec3.neg_x, Vec3.neg_y, Vec3.neg_z,
      Vec3.sub_x, Vec3.sub_y, Vec3.sub_z] <;> ring
  have hdot1 : Vec3.dot (r2 - r3) (r1 - r2) = Vec3.dot (r3 - r2) (r2 - r1) := by
    simp only [Vec3.dot, Vec3.sub_x, Vec3.sub_y, Vec3.sub_z]; ring
  have hdot3 : Vec3.dot (r0 - r1) (r1 - r2) = Vec3.dot (r1 - r0) (r2 - r1) := by
    simp only [Vec3.dot, Vec3.sub_x, Vec3.sub_y, Vec3.sub_z]; ring
  rw [hnorm, hnsq_b, hm_rev, hn_rev, Vec3.normSq_neg, Vec3.normSq_neg, hdot1, hdot3]
  refine Prod.ext (by module) (Prod.ext (by module) (Prod.ext (by module) (by module)))

/-! ### Gradient Helpers & 4-Body Analytical Gradient Proof -/

private theorem hasGradientAt_const' {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E] (c : ℝ) (x : E) :
    HasGradientAt (fun _ : E => c) (0 : E) x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_zero]
  exact hasFDerivAt_const c x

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

private theorem hasGradientAt_unit_uv {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E]
    {x y : E → ℝ} {gx gy p : E}
    (hx : HasGradientAt x gx p) (hy : HasGradientAt y gy p)
    (hxy : x p ^ 2 + y p ^ 2 ≠ 0) :
    let dθ := (1 / (x p ^ 2 + y p ^ 2)) • (x p • gy - y p • gx)
    HasGradientAt (fun q => x q / Real.sqrt (x q ^ 2 + y q ^ 2))
      (-(y p / Real.sqrt (x p ^ 2 + y p ^ 2)) • dθ) p ∧
    HasGradientAt (fun q => y q / Real.sqrt (x q ^ 2 + y q ^ 2))
      ((x p / Real.sqrt (x p ^ 2 + y p ^ 2)) • dθ) p := by
  intro dθ
  set r := fun q => Real.sqrt (x q ^ 2 + y q ^ 2)
  have hpos : 0 < x p ^ 2 + y p ^ 2 :=
    lt_of_le_of_ne (add_nonneg (sq_nonneg _) (sq_nonneg _)) hxy.symm
  have hrpos : 0 < r p := Real.sqrt_pos.mpr hpos
  have hrne : r p ≠ 0 := ne_of_gt hrpos
  have hr_sq : r p ^ 2 = x p ^ 2 + y p ^ 2 := Real.sq_sqrt (le_of_lt hpos)
  have hx2 : HasGradientAt (fun q => x q ^ 2) ((2 * x p) • gx) p := by
    have h := Vec3.hasGradientAt_comp_real (f := x) ((hasDerivAt_id (x p)).pow 2) hx
    simpa [Nat.cast_ofNat] using h
  have hy2 : HasGradientAt (fun q => y q ^ 2) ((2 * y p) • gy) p := by
    have h := Vec3.hasGradientAt_comp_real (f := y) ((hasDerivAt_id (y p)).pow 2) hy
    simpa [Nat.cast_ofNat] using h
  have hs := Vec3.hasGradientAt_add hx2 hy2
  have hr : HasGradientAt r ((1 / (2 * r p)) • ((2 * x p) • gx + (2 * y p) • gy)) p :=
    Vec3.hasGradientAt_comp_real (f := fun q => x q ^ 2 + y q ^ 2) (Real.hasDerivAt_sqrt hxy) hs
  have hu := hasGradientAt_div hx hr hrne
  have hv := hasGradientAt_div hy hr hrne
  refine ⟨?_, ?_⟩
  · convert hu using 1
    have hcx : -(y p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * (-y p) =
        1 / r p - x p / r p ^ 2 * (1 / (2 * r p) * (2 * x p)) := by
      rw [← hr_sq]; field_simp; rw [hr_sq]; ring
    have hcy : -(y p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * x p =
        -(x p / r p ^ 2 * (1 / (2 * r p) * (2 * y p))) := by
      rw [← hr_sq]; field_simp
    dsimp only [dθ]
    calc -(y p / r p) • ((1 / (x p ^ 2 + y p ^ 2)) • (x p • gy - y p • gx))
        = (-(y p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * (-y p)) • gx +
          (-(y p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * x p) • gy := by module
      _ = (1 / r p - x p / r p ^ 2 * (1 / (2 * r p) * (2 * x p))) • gx +
          (-(x p / r p ^ 2 * (1 / (2 * r p) * (2 * y p)))) • gy := by rw [hcx, hcy]
      _ = (1 / r p) • gx -
          (x p / r p ^ 2) • ((1 / (2 * r p)) • ((2 * x p) • gx + (2 * y p) • gy)) := by module
  · convert hv using 1
    have hcx : (x p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * (-y p) =
        -(y p / r p ^ 2 * (1 / (2 * r p) * (2 * x p))) := by
      rw [← hr_sq]; field_simp
    have hcy : (x p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * x p =
        1 / r p - y p / r p ^ 2 * (1 / (2 * r p) * (2 * y p)) := by
      rw [← hr_sq]; field_simp; rw [hr_sq]; ring
    dsimp only [dθ]
    calc (x p / r p) • ((1 / (x p ^ 2 + y p ^ 2)) • (x p • gy - y p • gx))
        = ((x p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * (-y p)) • gx +
          ((x p / r p) * (1 / (x p ^ 2 + y p ^ 2)) * x p) • gy := by module
      _ = (-(y p / r p ^ 2 * (1 / (2 * r p) * (2 * x p)))) • gx +
          (1 / r p - y p / r p ^ 2 * (1 / (2 * r p) * (2 * y p))) • gy := by rw [hcx, hcy]
      _ = (1 / r p) • gy -
          (y p / r p ^ 2) • ((1 / (2 * r p)) • ((2 * x p) • gx + (2 * y p) • gy)) := by module

private theorem hasGradientAt_rotPow {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E]
    {u v : E → ℝ} {dθ p : E}
    (hu : HasGradientAt u (-v p • dθ) p) (hv : HasGradientAt v (u p • dθ) p)
    (n : ℕ) :
    HasGradientAt (fun q => (rotPow n (u q) (v q)).1)
      ((-(n : ℝ) * (rotPow n (u p) (v p)).2) • dθ) p ∧
    HasGradientAt (fun q => (rotPow n (u q) (v q)).2)
      (((n : ℝ) * (rotPow n (u p) (v p)).1) • dθ) p := by
  induction n with
  | zero =>
    simp only [rotPow, Nat.cast_zero, neg_zero, zero_mul, zero_smul]
    refine ⟨?_, ?_⟩
    · rw [hasGradientAt_iff_hasFDerivAt, map_zero]; exact hasFDerivAt_const 1 p
    · rw [hasGradientAt_iff_hasFDerivAt, map_zero]; exact hasFDerivAt_const 0 p
  | succ n ih =>
    rcases ih with ⟨ihc, ihs⟩
    refine ⟨?_, ?_⟩
    · have hc := Vec3.hasGradientAt_sub (hasGradientAt_mul ihc hu) (hasGradientAt_mul ihs hv)
      convert hc using 1
      · funext q; rfl
      · rw [show rotPow (n + 1) (u p) (v p) = ((rotPow n (u p) (v p)).1 * u p -
            (rotPow n (u p) (v p)).2 * v p, (rotPow n (u p) (v p)).2 * u p +
            (rotPow n (u p) (v p)).1 * v p) from rfl]
        push_cast; module
    · have hs := Vec3.hasGradientAt_add (hasGradientAt_mul ihs hu) (hasGradientAt_mul ihc hv)
      convert hs using 1
      · funext q; rfl
      · rw [show rotPow (n + 1) (u p) (v p) = ((rotPow n (u p) (v p)).1 * u p -
            (rotPow n (u p) (v p)).2 * v p, (rotPow n (u p) (v p)).2 * u p +
            (rotPow n (u p) (v p)).1 * v p) from rfl]
        push_cast; module

private theorem hasGradientAt_dihedral_of_xy {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E]
    (n : ℕ) (phase kPhi : ℝ) {X Y : E → ℝ} {gX gY p : E}
    (hX : HasGradientAt X gX p) (hY : HasGradientAt Y gY p)
    (hXY : X p ^ 2 + Y p ^ 2 ≠ 0) :
    let r := Real.sqrt (X p ^ 2 + Y p ^ 2)
    let cn := (rotPow n (X p / r) (Y p / r)).1
    let sn := (rotPow n (X p / r) (Y p / r)).2
    let dUdPhi := -kPhi * (n : ℝ) * (sn * Real.cos phase - cn * Real.sin phase)
    let dθ := (1 / (X p ^ 2 + Y p ^ 2)) • (X p • gY - Y p • gX)
    HasGradientAt (fun q =>
      let rq := Real.sqrt (X q ^ 2 + Y q ^ 2)
      let cnq := (rotPow n (X q / rq) (Y q / rq)).1
      let snq := (rotPow n (X q / rq) (Y q / rq)).2
      kPhi * (1 + cnq * Real.cos phase + snq * Real.sin phase))
      (dUdPhi • dθ) p := by
  intro r cn sn dUdPhi dθ
  set u := fun q => X q / Real.sqrt (X q ^ 2 + Y q ^ 2)
  set v := fun q => Y q / Real.sqrt (X q ^ 2 + Y q ^ 2)
  have huv := hasGradientAt_unit_uv hX hY hXY
  have hu : HasGradientAt u (-v p • dθ) p := huv.1
  have hv : HasGradientAt v (u p • dθ) p := huv.2
  have hrot := hasGradientAt_rotPow hu hv n
  have hc : HasGradientAt (fun q => (rotPow n (u q) (v q)).1 * Real.cos phase)
      (Real.cos phase • ((-(n : ℝ) * sn) • dθ)) p := by
    have h := Vec3.hasGradientAt_const_smul (Real.cos phase) hrot.1
    convert h using 1
    funext q; ring
  have hs : HasGradientAt (fun q => (rotPow n (u q) (v q)).2 * Real.sin phase)
      (Real.sin phase • (((n : ℝ) * cn) • dθ)) p := by
    have h := Vec3.hasGradientAt_const_smul (Real.sin phase) hrot.2
    convert h using 1
    funext q; ring
  have h1c := Vec3.hasGradientAt_add (hasGradientAt_const' 1 p) hc
  have hsum := Vec3.hasGradientAt_add h1c hs
  have hmul := Vec3.hasGradientAt_const_smul kPhi hsum
  convert hmul using 1
  dsimp only [dUdPhi, cn, sn, u, v, r]
  module

private structure Vec3Grad (f : Vec3 ℝ → Vec3 ℝ) (p : Vec3 ℝ) where
  gx : Vec3 ℝ
  gy : Vec3 ℝ
  gz : Vec3 ℝ
  hx : HasGradientAt (fun q => (f q).x) gx p
  hy : HasGradientAt (fun q => (f q).y) gy p
  hz : HasGradientAt (fun q => (f q).z) gz p

private def vec3GradConst (c p : Vec3 ℝ) : Vec3Grad (fun _ => c) p where
  gx := 0; gy := 0; gz := 0
  hx := hasGradientAt_const' c.x p
  hy := hasGradientAt_const' c.y p
  hz := hasGradientAt_const' c.z p

private def vec3GradId (p : Vec3 ℝ) : Vec3Grad (fun q => q) p where
  gx := ⟨1, 0, 0⟩; gy := ⟨0, 1, 0⟩; gz := ⟨0, 0, 1⟩
  hx := by simpa [Vec3.dot] using Vec3.hasGradientAt_dot_right ⟨1, 0, 0⟩ p
  hy := by simpa [Vec3.dot] using Vec3.hasGradientAt_dot_right ⟨0, 1, 0⟩ p
  hz := by simpa [Vec3.dot] using Vec3.hasGradientAt_dot_right ⟨0, 0, 1⟩ p

private def vec3GradSub {f g : Vec3 ℝ → Vec3 ℝ} {p : Vec3 ℝ}
    (hf : Vec3Grad f p) (hg : Vec3Grad g p) : Vec3Grad (fun q => f q - g q) p where
  gx := hf.gx - hg.gx; gy := hf.gy - hg.gy; gz := hf.gz - hg.gz
  hx := Vec3.hasGradientAt_sub hf.hx hg.hx
  hy := Vec3.hasGradientAt_sub hf.hy hg.hy
  hz := Vec3.hasGradientAt_sub hf.hz hg.hz

private def vec3GradCross {f g : Vec3 ℝ → Vec3 ℝ} {p : Vec3 ℝ}
    (hf : Vec3Grad f p) (hg : Vec3Grad g p) :
    Vec3Grad (fun q => Vec3.cross (f q) (g q)) p where
  gx := ((f p).y • hg.gz + (g p).z • hf.gy) - ((f p).z • hg.gy + (g p).y • hf.gz)
  gy := ((f p).z • hg.gx + (g p).x • hf.gz) - ((f p).x • hg.gz + (g p).z • hf.gx)
  gz := ((f p).x • hg.gy + (g p).y • hf.gx) - ((f p).y • hg.gx + (g p).x • hf.gy)
  hx := Vec3.hasGradientAt_sub (hasGradientAt_mul hf.hy hg.hz) (hasGradientAt_mul hf.hz hg.hy)
  hy := Vec3.hasGradientAt_sub (hasGradientAt_mul hf.hz hg.hx) (hasGradientAt_mul hf.hx hg.hz)
  hz := Vec3.hasGradientAt_sub (hasGradientAt_mul hf.hx hg.hy) (hasGradientAt_mul hf.hy hg.hx)

private theorem vec3GradDot {f g : Vec3 ℝ → Vec3 ℝ} {p : Vec3 ℝ}
    (hf : Vec3Grad f p) (hg : Vec3Grad g p) :
    HasGradientAt (fun q => Vec3.dot (f q) (g q))
      (((f p).x • hg.gx + (g p).x • hf.gx) +
       ((f p).y • hg.gy + (g p).y • hf.gy) +
       ((f p).z • hg.gz + (g p).z • hf.gz)) p := by
  exact Vec3.hasGradientAt_add
    (Vec3.hasGradientAt_add (hasGradientAt_mul hf.hx hg.hx) (hasGradientAt_mul hf.hy hg.hy))
    (hasGradientAt_mul hf.hz hg.hz)

private theorem poly_r0 (b1 b2 b3 : Vec3 ℝ) :
    let m := Vec3.cross b1 b2
    let nv := Vec3.cross b2 b3
    let gx0 : Vec3 ℝ := nv.x • ⟨0, -b2.z, b2.y⟩ + nv.y • ⟨b2.z, 0, -b2.x⟩ + nv.z • ⟨-b2.y, b2.x, 0⟩
    let gmn_gx : Vec3 ℝ := nv.z • ⟨b2.z, 0, -b2.x⟩ - nv.y • ⟨-b2.y, b2.x, 0⟩
    let gmn_gy : Vec3 ℝ := nv.x • ⟨-b2.y, b2.x, 0⟩ - nv.z • ⟨0, -b2.z, b2.y⟩
    let gmn_gz : Vec3 ℝ := nv.y • ⟨0, -b2.z, b2.y⟩ - nv.x • ⟨b2.z, 0, -b2.x⟩
    let gy0 : Vec3 ℝ := b2.x • gmn_gx + b2.y • gmn_gy + b2.z • gmn_gz
    let x0 := Vec3.dot m nv
    let y0 := Vec3.dot b2 (Vec3.cross m nv)
    (x0 • gy0 - y0 • gx0) = (-(Vec3.normSq b2 * Vec3.normSq nv)) • m := by
  ext <;> simp only [Vec3.smul_x, Vec3.smul_y, Vec3.smul_z, Vec3.add_x, Vec3.add_y, Vec3.add_z,
    Vec3.sub_x, Vec3.sub_y, Vec3.sub_z, Vec3.cross, Vec3.dot, Vec3.normSq] <;> ring

private theorem poly_r1 (b1 b2 b3 : Vec3 ℝ) :
    let m := Vec3.cross b1 b2
    let nv := Vec3.cross b2 b3
    let b12 := b1 + b2
    let gm_x : Vec3 ℝ := ⟨0, b12.z, -b12.y⟩
    let gm_y : Vec3 ℝ := ⟨-b12.z, 0, b12.x⟩
    let gm_z : Vec3 ℝ := ⟨b12.y, -b12.x, 0⟩
    let gn_x : Vec3 ℝ := ⟨0, -b3.z, b3.y⟩
    let gn_y : Vec3 ℝ := ⟨b3.z, 0, -b3.x⟩
    let gn_z : Vec3 ℝ := ⟨-b3.y, b3.x, 0⟩
    let gx0 : Vec3 ℝ :=
      (m.x • gn_x + nv.x • gm_x) + (m.y • gn_y + nv.y • gm_y) + (m.z • gn_z + nv.z • gm_z)
    let gmn_gx : Vec3 ℝ := (m.y • gn_z + nv.z • gm_y) - (m.z • gn_y + nv.y • gm_z)
    let gmn_gy : Vec3 ℝ := (m.z • gn_x + nv.x • gm_z) - (m.x • gn_z + nv.z • gm_x)
    let gmn_gz : Vec3 ℝ := (m.x • gn_y + nv.y • gm_x) - (m.y • gn_x + nv.x • gm_y)
    let mn := Vec3.cross m nv
    let gy0 : Vec3 ℝ :=
      (b2.x • gmn_gx - mn.x • ⟨1, 0, 0⟩) +
      (b2.y • gmn_gy - mn.y • ⟨0, 1, 0⟩) +
      (b2.z • gmn_gz - mn.z • ⟨0, 0, 1⟩)
    let x0 := Vec3.dot m nv
    let y0 := Vec3.dot b2 mn
    Vec3.normSq b2 • (x0 • gy0 - y0 • gx0) + (x0 * y0) • b2 =
      ((Vec3.normSq b2 + Vec3.dot b1 b2) * Vec3.normSq b2 * Vec3.normSq nv) • m +
      (Vec3.dot b3 b2 * Vec3.normSq b2 * Vec3.normSq m) • nv := by
  ext <;> simp only [Vec3.smul_x, Vec3.smul_y, Vec3.smul_z, Vec3.add_x, Vec3.add_y, Vec3.add_z,
    Vec3.sub_x, Vec3.sub_y, Vec3.sub_z, Vec3.cross, Vec3.dot, Vec3.normSq] <;> ring

private theorem dihedralEnergy4_grad_r0 (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ)
    (hm : Vec3.norm (Vec3.cross (r1 - r0) (r2 - r1)) ≠ 0)
    (hn : Vec3.norm (Vec3.cross (r2 - r1) (r3 - r2)) ≠ 0) :
    HasGradientAt (fun q => dihedralEnergy4 n phase kPhi q r1 r2 r3)
      (-(dihedralForces4 n phase kPhi r0 r1 r2 r3).1) r0 := by
  set b1 := r1 - r0
  set b2 := r2 - r1
  set b3 := r3 - r2
  set m := Vec3.cross b1 b2
  set nv := Vec3.cross b2 b3
  have hb2_ne : b2 ≠ 0 := b2_ne_zero_of_m_ne_zero hm
  have hb2_norm : Vec3.norm b2 ≠ 0 := by rw [← Vec3.norm_eq_norm]; exact norm_ne_zero_iff.mpr hb2_ne
  have hXY_pos := dihedralXY_pos r0 r1 r2 r3 hm hn
  dsimp only at hXY_pos
  have hXY_ne : (dihedralXY r0 r1 r2 r3).1 ^ 2 + (dihedralXY r0 r1 r2 r3).2 ^ 2 ≠ 0 :=
    ne_of_gt hXY_pos
  let gb1 := vec3GradSub (vec3GradConst r1 r0) (vec3GradId r0)
  let gb2 := vec3GradConst b2 r0
  let gm := vec3GradCross gb1 gb2
  let gn := vec3GradConst nv r0
  let hx_g := vec3GradDot gm gn
  let gmn := vec3GradCross gm gn
  let hy_g := vec3GradDot gb2 gmn
  have hX : HasGradientAt (fun q => (dihedralXY q r1 r2 r3).1)
      (Vec3.norm b2 • (((m.x • gn.gx + nv.x • gm.gx) +
        (m.y • gn.gy + nv.y • gm.gy) + (m.z • gn.gz + nv.z • gm.gz)))) r0 := by
    have h := Vec3.hasGradientAt_const_smul (Vec3.norm b2) hx_g
    convert h using 1
    funext q; rfl
  have hY : HasGradientAt (fun q => (dihedralXY q r1 r2 r3).2)
      (((b2.x • gmn.gx + (Vec3.cross m nv).x • gb2.gx) +
        (b2.y • gmn.gy + (Vec3.cross m nv).y • gb2.gy) +
        (b2.z • gmn.gz + (Vec3.cross m nv).z • gb2.gz))) r0 := hy_g
  have hmain := hasGradientAt_dihedral_of_xy n phase kPhi hX hY hXY_ne
  convert hmain using 1
  · funext q; rfl
  · have hsq : (dihedralXY r0 r1 r2 r3).1 ^ 2 + (dihedralXY r0 r1 r2 r3).2 ^ 2 =
        Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv := dihedralXY_sq_sum r0 r1 r2 r3
    have hgb1_eq : gb1.gx = -⟨1, 0, 0⟩ ∧ gb1.gy = -⟨0, 1, 0⟩ ∧ gb1.gz = -⟨0, 0, 1⟩ := by
      refine ⟨?_, ?_, ?_⟩ <;> ext <;> simp [gb1, vec3GradSub, vec3GradConst, vec3GradId]
    have hgm_eq :
        gm.gx = ⟨0, -b2.z, b2.y⟩ ∧ gm.gy = ⟨b2.z, 0, -b2.x⟩ ∧ gm.gz = ⟨-b2.y, b2.x, 0⟩ := by
      refine ⟨?_, ?_, ?_⟩
      · dsimp only [gm, vec3GradCross]; rw [hgb1_eq.2.1, hgb1_eq.2.2]
        ext <;> simp [gb2, vec3GradConst]
      · dsimp only [gm, vec3GradCross]; rw [hgb1_eq.1, hgb1_eq.2.2]
        ext <;> simp [gb2, vec3GradConst]
      · dsimp only [gm, vec3GradCross]; rw [hgb1_eq.1, hgb1_eq.2.1]
        ext <;> simp [gb2, vec3GradConst]
    have hgn_eq : gn.gx = 0 ∧ gn.gy = 0 ∧ gn.gz = 0 := ⟨rfl, rfl, rfl⟩
    have hgb2_eq : gb2.gx = 0 ∧ gb2.gy = 0 ∧ gb2.gz = 0 := ⟨rfl, rfl, rfl⟩
    have hgmn_eq :
        gmn.gx = nv.z • gm.gy - nv.y • gm.gz ∧
        gmn.gy = nv.x • gm.gz - nv.z • gm.gx ∧
        gmn.gz = nv.y • gm.gx - nv.x • gm.gy := by
      refine ⟨?_, ?_, ?_⟩ <;>
        (dsimp only [gmn, vec3GradCross]; simp [hgn_eq.1, hgn_eq.2.1, hgn_eq.2.2])
    have hpoly := poly_r0 b1 b2 b3
    dsimp only at hpoly
    have hm_sq : Vec3.normSq m ≠ 0 := by
      rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; exact pow_ne_zero 2 hm
    have hn_sq : Vec3.normSq nv ≠ 0 := by
      rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; exact pow_ne_zero 2 hn
    have hb2_sq : Vec3.normSq b2 ≠ 0 := by
      rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; exact pow_ne_zero 2 hb2_norm
    have hnb2_sq : Vec3.norm b2 ^ 2 = Vec3.normSq b2 := by
      rw [← Vec3.norm_eq_norm, Vec3.normSq_eq_norm_sq]
    dsimp only [dihedralForces4]
    rw [hsq, hgmn_eq.1, hgmn_eq.2.1, hgmn_eq.2.2, hgm_eq.1, hgm_eq.2.1, hgm_eq.2.2,
      hgn_eq.1, hgn_eq.2.1, hgn_eq.2.2, hgb2_eq.1, hgb2_eq.2.1, hgb2_eq.2.2]
    simp only [smul_zero, zero_add, add_zero]
    have hxy_d : (dihedralXY r0 r1 r2 r3).1 = Vec3.norm b2 * Vec3.dot m nv ∧
        (dihedralXY r0 r1 r2 r3).2 = Vec3.dot b2 (Vec3.cross m nv) := ⟨rfl, rfl⟩
    rw [hxy_d.1, hxy_d.2]
    have hdiff_eq :
        (Vec3.norm b2 * Vec3.dot m nv) •
          (b2.x • (nv.z • ⟨b2.z, 0, -b2.x⟩ - nv.y • ⟨-b2.y, b2.x, 0⟩) +
           b2.y • (nv.x • ⟨-b2.y, b2.x, 0⟩ - nv.z • ⟨0, -b2.z, b2.y⟩) +
           b2.z • (nv.y • ⟨0, -b2.z, b2.y⟩ - nv.x • ⟨b2.z, 0, -b2.x⟩)) -
        Vec3.dot b2 (Vec3.cross m nv) •
          (Vec3.norm b2 • (nv.x • ⟨0, -b2.z, b2.y⟩ + nv.y • ⟨b2.z, 0, -b2.x⟩ +
            nv.z • ⟨-b2.y, b2.x, 0⟩)) =
        Vec3.norm b2 • (-(Vec3.normSq b2 * Vec3.normSq nv)) • m := by
      calc _ = Vec3.norm b2 • (Vec3.dot m nv •
            (b2.x • (nv.z • ⟨b2.z, 0, -b2.x⟩ - nv.y • ⟨-b2.y, b2.x, 0⟩) +
             b2.y • (nv.x • ⟨-b2.y, b2.x, 0⟩ - nv.z • ⟨0, -b2.z, b2.y⟩) +
             b2.z • (nv.y • ⟨0, -b2.z, b2.y⟩ - nv.x • ⟨b2.z, 0, -b2.x⟩)) -
            Vec3.dot b2 (Vec3.cross m nv) •
            (nv.x • ⟨0, -b2.z, b2.y⟩ + nv.y • ⟨b2.z, 0, -b2.x⟩ +
             nv.z • ⟨-b2.y, b2.x, 0⟩)) := by module
        _ = Vec3.norm b2 • (-(Vec3.normSq b2 * Vec3.normSq nv)) • m := by rw [hpoly]
    rw [hdiff_eq]
    rw [smul_smul, smul_smul, smul_smul, ← neg_smul]
    congr 1
    rw [show Vec3.norm (r2 - r1) = Vec3.norm b2 from rfl,
        show Vec3.normSq (Vec3.cross (r1 - r0) (r2 - r1)) = Vec3.normSq m from rfl,
        ← hnb2_sq]
    field_simp

private theorem dihedralEnergy4_grad_r1 (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ)
    (hm : Vec3.norm (Vec3.cross (r1 - r0) (r2 - r1)) ≠ 0)
    (hn : Vec3.norm (Vec3.cross (r2 - r1) (r3 - r2)) ≠ 0) :
    HasGradientAt (fun q => dihedralEnergy4 n phase kPhi r0 q r2 r3)
      (-(dihedralForces4 n phase kPhi r0 r1 r2 r3).2.1) r1 := by
  set b1 := r1 - r0
  set b2 := r2 - r1
  set b3 := r3 - r2
  set m := Vec3.cross b1 b2
  set nv := Vec3.cross b2 b3
  have hb2_ne : b2 ≠ 0 := b2_ne_zero_of_m_ne_zero hm
  have hb2_norm : Vec3.norm b2 ≠ 0 := by rw [← Vec3.norm_eq_norm]; exact norm_ne_zero_iff.mpr hb2_ne
  have hXY_pos := dihedralXY_pos r0 r1 r2 r3 hm hn
  dsimp only at hXY_pos
  have hXY_ne : (dihedralXY r0 r1 r2 r3).1 ^ 2 + (dihedralXY r0 r1 r2 r3).2 ^ 2 ≠ 0 :=
    ne_of_gt hXY_pos
  let gb1 := vec3GradSub (vec3GradId r1) (vec3GradConst r0 r1)
  let gb2 := vec3GradSub (vec3GradConst r2 r1) (vec3GradId r1)
  let gb3 := vec3GradConst b3 r1
  let gm := vec3GradCross gb1 gb2
  let gn := vec3GradCross gb2 gb3
  let hx_g := vec3GradDot gm gn
  let gmn := vec3GradCross gm gn
  let hy_g := vec3GradDot gb2 gmn
  have hnb2 : HasGradientAt (fun q => Vec3.norm (r2 - q))
      ((-(1 / Vec3.norm b2)) • b2) r1 :=
    hasGradientAt_norm_sub_right r2 r1 (sub_ne_zero.mp hb2_ne)
  have hX : HasGradientAt (fun q => (dihedralXY r0 q r2 r3).1)
      (Vec3.norm b2 • (((m.x • gn.gx + nv.x • gm.gx) +
        (m.y • gn.gy + nv.y • gm.gy) + (m.z • gn.gz + nv.z • gm.gz))) +
       Vec3.dot m nv • ((-(1 / Vec3.norm b2)) • b2)) r1 :=
    hasGradientAt_mul hnb2 hx_g
  have hY : HasGradientAt (fun q => (dihedralXY r0 q r2 r3).2)
      (((b2.x • gmn.gx + (Vec3.cross m nv).x • gb2.gx) +
        (b2.y • gmn.gy + (Vec3.cross m nv).y • gb2.gy) +
        (b2.z • gmn.gz + (Vec3.cross m nv).z • gb2.gz))) r1 := hy_g
  have hmain := hasGradientAt_dihedral_of_xy n phase kPhi hX hY hXY_ne
  convert hmain using 1
  · funext q; rfl
  · have hsq : (dihedralXY r0 r1 r2 r3).1 ^ 2 + (dihedralXY r0 r1 r2 r3).2 ^ 2 =
        Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv := dihedralXY_sq_sum r0 r1 r2 r3
    have hgb1_eq : gb1.gx = ⟨1, 0, 0⟩ ∧ gb1.gy = ⟨0, 1, 0⟩ ∧ gb1.gz = ⟨0, 0, 1⟩ := by
      refine ⟨?_, ?_, ?_⟩ <;> ext <;> simp [gb1, vec3GradSub, vec3GradConst, vec3GradId]
    have hgb2_eq : gb2.gx = -⟨1, 0, 0⟩ ∧ gb2.gy = -⟨0, 1, 0⟩ ∧ gb2.gz = -⟨0, 0, 1⟩ := by
      refine ⟨?_, ?_, ?_⟩ <;> ext <;> simp [gb2, vec3GradSub, vec3GradConst, vec3GradId]
    set gm_x : Vec3 ℝ := ⟨0, (b1 + b2).z, -(b1 + b2).y⟩
    set gm_y : Vec3 ℝ := ⟨-(b1 + b2).z, 0, (b1 + b2).x⟩
    set gm_z : Vec3 ℝ := ⟨(b1 + b2).y, -(b1 + b2).x, 0⟩
    set gn_x : Vec3 ℝ := ⟨0, -b3.z, b3.y⟩
    set gn_y : Vec3 ℝ := ⟨b3.z, 0, -b3.x⟩
    set gn_z : Vec3 ℝ := ⟨-b3.y, b3.x, 0⟩
    have hgm_eq : gm.gx = gm_x ∧ gm.gy = gm_y ∧ gm.gz = gm_z := by
      refine ⟨?_, ?_, ?_⟩
      · dsimp only [gm, vec3GradCross]; rw [hgb1_eq.2.1, hgb1_eq.2.2, hgb2_eq.2.1, hgb2_eq.2.2]
        ext <;> simp [gm_x, b1, b2]
      · dsimp only [gm, vec3GradCross]; rw [hgb1_eq.1, hgb1_eq.2.2, hgb2_eq.1, hgb2_eq.2.2]
        ext <;> simp [gm_y, b1, b2]
      · dsimp only [gm, vec3GradCross]; rw [hgb1_eq.1, hgb1_eq.2.1, hgb2_eq.1, hgb2_eq.2.1]
        ext <;> simp [gm_z, b1, b2]
    have hgn_eq : gn.gx = gn_x ∧ gn.gy = gn_y ∧ gn.gz = gn_z := by
      refine ⟨?_, ?_, ?_⟩
      · dsimp only [gn, vec3GradCross]; rw [hgb2_eq.2.1, hgb2_eq.2.2]
        ext <;> simp [gn_x, gb3, vec3GradConst]
      · dsimp only [gn, vec3GradCross]; rw [hgb2_eq.1, hgb2_eq.2.2]
        ext <;> simp [gn_y, gb3, vec3GradConst]
      · dsimp only [gn, vec3GradCross]; rw [hgb2_eq.1, hgb2_eq.2.1]
        ext <;> simp [gn_z, gb3, vec3GradConst]
    set gmn_gx : Vec3 ℝ := (m.y • gn_z + nv.z • gm_y) - (m.z • gn_y + nv.y • gm_z)
    set gmn_gy : Vec3 ℝ := (m.z • gn_x + nv.x • gm_z) - (m.x • gn_z + nv.z • gm_x)
    set gmn_gz : Vec3 ℝ := (m.x • gn_y + nv.y • gm_x) - (m.y • gn_x + nv.x • gm_y)
    have hgmn_eq : gmn.gx = gmn_gx ∧ gmn.gy = gmn_gy ∧ gmn.gz = gmn_gz := by
      refine ⟨?_, ?_, ?_⟩
      · dsimp only [gmn, vec3GradCross, gmn_gx]; rw [hgm_eq.2.1, hgm_eq.2.2, hgn_eq.2.1, hgn_eq.2.2]
      · dsimp only [gmn, vec3GradCross, gmn_gy]; rw [hgm_eq.1, hgm_eq.2.2, hgn_eq.1, hgn_eq.2.2]
      · dsimp only [gmn, vec3GradCross, gmn_gz]; rw [hgm_eq.1, hgm_eq.2.1, hgn_eq.1, hgn_eq.2.1]
    have hpoly := poly_r1 b1 b2 b3
    dsimp only at hpoly
    have hm_sq : Vec3.normSq m ≠ 0 := by
      rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; exact pow_ne_zero 2 hm
    have hn_sq : Vec3.normSq nv ≠ 0 := by
      rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; exact pow_ne_zero 2 hn
    have hb2_sq : Vec3.normSq b2 ≠ 0 := by
      rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]; exact pow_ne_zero 2 hb2_norm
    have hnb2_sq : Vec3.norm b2 ^ 2 = Vec3.normSq b2 := by
      rw [← Vec3.norm_eq_norm, Vec3.normSq_eq_norm_sq]
    dsimp only [dihedralForces4]
    rw [hsq, hgm_eq.1, hgm_eq.2.1, hgm_eq.2.2, hgn_eq.1, hgn_eq.2.1, hgn_eq.2.2,
      hgb2_eq.1, hgb2_eq.2.1, hgb2_eq.2.2, hgmn_eq.1, hgmn_eq.2.1, hgmn_eq.2.2]
    set gx0 : Vec3 ℝ := (m.x • gn_x + nv.x • gm_x) + (m.y • gn_y + nv.y • gm_y) + (m.z • gn_z + nv.z • gm_z)
    set gy0 : Vec3 ℝ :=
      (b2.x • gmn_gx - (Vec3.cross m nv).x • ⟨1, 0, 0⟩) +
      (b2.y • gmn_gy - (Vec3.cross m nv).y • ⟨0, 1, 0⟩) +
      (b2.z • gmn_gz - (Vec3.cross m nv).z • ⟨0, 0, 1⟩)
    have hgy_eq :
        ((b2.x • gmn_gx + (Vec3.cross m nv).x • -⟨1, 0, 0⟩) +
         (b2.y • gmn_gy + (Vec3.cross m nv).y • -⟨0, 1, 0⟩) +
         (b2.z • gmn_gz + (Vec3.cross m nv).z • -⟨0, 0, 1⟩)) = gy0 := by
      dsimp only [gy0]; module
    have hxy_d : (dihedralXY r0 r1 r2 r3).1 = Vec3.norm b2 * Vec3.dot m nv ∧
        (dihedralXY r0 r1 r2 r3).2 = Vec3.dot b2 (Vec3.cross m nv) := ⟨rfl, rfl⟩
    rw [hxy_d.1, hxy_d.2, hgy_eq]
    have hc_b2 : Vec3.norm b2 = (1 / Vec3.norm b2) * Vec3.normSq b2 := by
      rw [← hnb2_sq]; field_simp
    have hdiff_eq :
        (Vec3.norm b2 * Vec3.dot m nv) • gy0 -
        Vec3.dot b2 (Vec3.cross m nv) • (Vec3.norm b2 • gx0 + Vec3.dot m nv • ((-(1 / Vec3.norm b2)) • b2)) =
        (1 / Vec3.norm b2) •
          (Vec3.normSq b2 • (Vec3.dot m nv • gy0 - Vec3.dot b2 (Vec3.cross m nv) • gx0) +
           (Vec3.dot m nv * Vec3.dot b2 (Vec3.cross m nv)) • b2) := by
      nth_rw 1 [hc_b2]
      nth_rw 2 [hc_b2]
      module
    rw [hdiff_eq, hpoly]
    simp only [smul_add, smul_smul]
    set S := -kPhi * ↑n *
      ((rotPow n (Vec3.norm b2 * Vec3.dot m nv / √(Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv))
          (Vec3.dot b2 (Vec3.cross m nv) / √(Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv))).2 *
          Real.cos phase -
        (rotPow n (Vec3.norm b2 * Vec3.dot m nv / √(Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv))
          (Vec3.dot b2 (Vec3.cross m nv) / √(Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv))).1 *
          Real.sin phase)
    have hb1_dot : Vec3.dot (r1 - r0) (r2 - r1) = Vec3.dot b1 b2 := rfl
    have hb3_dot : Vec3.dot (r3 - r2) (r2 - r1) = Vec3.dot b3 b2 := rfl
    have hb2_n : Vec3.norm (r2 - r1) = Vec3.norm b2 := rfl
    have hb2_nsq : Vec3.normSq (r2 - r1) = Vec3.normSq b2 := rfl
    have hm_r : Vec3.cross (r1 - r0) (r2 - r1) = m := rfl
    have hn_r : Vec3.cross (r2 - r1) (r3 - r2) = nv := rfl
    rw [hb1_dot, hb3_dot, hb2_n, hb2_nsq, hm_r, hn_r]
    have hc1 : -((-1 - Vec3.dot b1 b2 / Vec3.normSq b2) * (S * Vec3.norm b2 / Vec3.normSq m)) =
        S * (1 / (Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv) *
          (1 / Vec3.norm b2 * ((Vec3.normSq b2 + Vec3.dot b1 b2) * Vec3.normSq b2 * Vec3.normSq nv))) := by
      rw [← hnb2_sq]; field_simp; ring
    have hc2 : -(Vec3.dot b3 b2 / Vec3.normSq b2 * (-S * Vec3.norm b2 / Vec3.normSq nv)) =
        S * (1 / (Vec3.normSq b2 * Vec3.normSq m * Vec3.normSq nv) *
          (1 / Vec3.norm b2 * (Vec3.dot b3 b2 * Vec3.normSq b2 * Vec3.normSq m))) := by
      rw [← hnb2_sq]; field_simp
    simp only [neg_add, ← neg_smul, hc1, hc2]

theorem dihedralEnergy4_eq_neg_grad (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ)
    (hm : Vec3.norm (Vec3.cross (r1 - r0) (r2 - r1)) ≠ 0)
    (hn : Vec3.norm (Vec3.cross (r2 - r1) (r3 - r2)) ≠ 0) :
    HasGradientAt (fun q => dihedralEnergy4 n phase kPhi q r1 r2 r3)
      (-(dihedralForces4 n phase kPhi r0 r1 r2 r3).1) r0 ∧
    HasGradientAt (fun q => dihedralEnergy4 n phase kPhi r0 q r2 r3)
      (-(dihedralForces4 n phase kPhi r0 r1 r2 r3).2.1) r1 ∧
    HasGradientAt (fun q => dihedralEnergy4 n phase kPhi r0 r1 q r3)
      (-(dihedralForces4 n phase kPhi r0 r1 r2 r3).2.2.1) r2 ∧
    HasGradientAt (fun q => dihedralEnergy4 n phase kPhi r0 r1 r2 q)
      (-(dihedralForces4 n phase kPhi r0 r1 r2 r3).2.2.2) r3 := by
  have hm_rev : Vec3.norm (Vec3.cross (r2 - r3) (r1 - r2)) ≠ 0 := by
    have h : Vec3.cross (r2 - r3) (r1 - r2) = -Vec3.cross (r2 - r1) (r3 - r2) := by
      ext <;> simp only [Vec3.cross, Vec3.neg_x, Vec3.neg_y, Vec3.neg_z,
        Vec3.sub_x, Vec3.sub_y, Vec3.sub_z] <;> ring
    unfold Vec3.norm at hn ⊢
    rw [h, Vec3.normSq_neg]
    exact hn
  have hn_rev : Vec3.norm (Vec3.cross (r1 - r2) (r0 - r1)) ≠ 0 := by
    have h : Vec3.cross (r1 - r2) (r0 - r1) = -Vec3.cross (r1 - r0) (r2 - r1) := by
      ext <;> simp only [Vec3.cross, Vec3.neg_x, Vec3.neg_y, Vec3.neg_z,
        Vec3.sub_x, Vec3.sub_y, Vec3.sub_z] <;> ring
    unfold Vec3.norm at hm ⊢
    rw [h, Vec3.normSq_neg]
    exact hm
  refine ⟨dihedralEnergy4_grad_r0 n phase kPhi r0 r1 r2 r3 hm hn,
    dihedralEnergy4_grad_r1 n phase kPhi r0 r1 r2 r3 hm hn, ?_, ?_⟩
  · have h := dihedralEnergy4_grad_r1 n phase kPhi r3 r2 r1 r0 hm_rev hn_rev
    have hrev : (fun q => dihedralEnergy4 n phase kPhi r3 q r1 r0) =
        fun q => dihedralEnergy4 n phase kPhi r0 r1 q r3 := by
      funext q; exact dihedralEnergy4_rev n phase kPhi r0 r1 q r3
    have hf := dihedralForces4_rev n phase kPhi r0 r1 r2 r3
    dsimp only at hf
    rw [hrev, hf] at h
    exact h
  · have h := dihedralEnergy4_grad_r0 n phase kPhi r3 r2 r1 r0 hm_rev hn_rev
    have hrev : (fun q => dihedralEnergy4 n phase kPhi q r2 r1 r0) =
        fun q => dihedralEnergy4 n phase kPhi r0 r1 r2 q := by
      funext q; exact dihedralEnergy4_rev n phase kPhi r0 r1 r2 q
    have hf := dihedralForces4_rev n phase kPhi r0 r1 r2 r3
    dsimp only at hf
    rw [hrev, hf] at h
    exact h

theorem dihedralForces4_newton3 (n : ℕ) (phase kPhi : ℝ) (r0 r1 r2 r3 : Vec3 ℝ) :
    let (f0, f1, f2, f3) := dihedralForces4 n phase kPhi r0 r1 r2 r3
    f0 + f1 + f2 + f3 = 0 := by
  dsimp only [dihedralForces4]
  abel

theorem dihedralXY_se3_invariant
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r0 r1 r2 r3 : Vec3 ℝ) :
    dihedralXY (Vec3.rotate R r0 + t) (Vec3.rotate R r1 + t)
      (Vec3.rotate R r2 + t) (Vec3.rotate R r3 + t) =
      dihedralXY r0 r1 r2 r3 := by
  have hsub : ∀ a b : Vec3 ℝ, (Vec3.rotate R a + t) - (Vec3.rotate R b + t) =
      Vec3.rotate R (a - b) := fun a b => by
    ext <;> simp [Vec3.rotate] <;> ring
  dsimp only [dihedralXY]
  rw [hsub, hsub, hsub, Vec3.cross_rotate R hR, Vec3.cross_rotate R hR,
    Vec3.norm_rotate R hR, Vec3.dot_rotate R hR, Vec3.cross_rotate R hR, Vec3.dot_rotate R hR]

theorem dihedralEnergy4_se3_invariant (n : ℕ) (phase kPhi : ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r0 r1 r2 r3 : Vec3 ℝ) :
    dihedralEnergy4 n phase kPhi (Vec3.rotate R r0 + t) (Vec3.rotate R r1 + t)
      (Vec3.rotate R r2 + t) (Vec3.rotate R r3 + t) =
      dihedralEnergy4 n phase kPhi r0 r1 r2 r3 := by
  dsimp only [dihedralEnergy4]
  rw [dihedralXY_se3_invariant R hR t r0 r1 r2 r3]

theorem dihedralForces4_se3_equivariant (n : ℕ) (phase kPhi : ℝ)
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r0 r1 r2 r3 : Vec3 ℝ) :
    let (f0, f1, f2, f3) := dihedralForces4 n phase kPhi r0 r1 r2 r3
    dihedralForces4 n phase kPhi (Vec3.rotate R r0 + t) (Vec3.rotate R r1 + t)
      (Vec3.rotate R r2 + t) (Vec3.rotate R r3 + t) =
      (Vec3.rotate R f0, Vec3.rotate R f1, Vec3.rotate R f2, Vec3.rotate R f3) := by
  have hsub : ∀ a b : Vec3 ℝ, (Vec3.rotate R a + t) - (Vec3.rotate R b + t) =
      Vec3.rotate R (a - b) := fun a b => by
    ext <;> simp [Vec3.rotate] <;> ring
  dsimp only [dihedralForces4]
  rw [dihedralXY_se3_invariant R hR t r0 r1 r2 r3, hsub, hsub, hsub,
    Vec3.cross_rotate R hR, Vec3.cross_rotate R hR,
    Vec3.norm_rotate R hR, Vec3.normSq_rotate R hR, Vec3.normSq_rotate R hR,
    Vec3.normSq_rotate R hR, Vec3.dot_rotate R hR, Vec3.dot_rotate R hR]
  simp only [rotate_smul_mat, rotate_add_mat, rotate_neg_mat]

/-! ### System-Level `Fin N` Dihedral Energy, Forces & **M2-03** -/

noncomputable def termEnergy {N : ℕ} (t : DihedralSpec N) (r : Fin N → Vec3 ℝ) : ℝ :=
  dihedralEnergy4 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l)

noncomputable def termForceOn {N : ℕ} (t : DihedralSpec N) (r : Fin N → Vec3 ℝ) (m : Fin N) :
    Vec3 ℝ :=
  let f := dihedralForces4 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l)
  (if m = t.i then f.1 else 0) + (if m = t.j then f.2.1 else 0) +
  (if m = t.k then f.2.2.1 else 0) + (if m = t.l then f.2.2.2 else 0)

noncomputable def totalDihedralEnergy {N : ℕ} (dihedrals : List (DihedralSpec N))
    (r : Fin N → Vec3 ℝ) : ℝ :=
  (dihedrals.map fun t => termEnergy t r).sum

noncomputable def totalDihedralForce {N : ℕ} (dihedrals : List (DihedralSpec N))
    (r : Fin N → Vec3 ℝ) (m : Fin N) : Vec3 ℝ :=
  (dihedrals.map fun t => termForceOn t r m).sum

private theorem termEnergy_eq_neg_grad {N : ℕ} (t : DihedralSpec N) (r : Fin N → Vec3 ℝ)
    (ht : DihedralValid t r) (m : Fin N) :
    HasGradientAt (fun rm => termEnergy t (Function.update r m rm)) (-termForceOn t r m) (r m) := by
  rcases ht with ⟨hij, hik, hil, hjk, hjl, hkl, hm, hn⟩
  have hall := dihedralEnergy4_eq_neg_grad t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l) hm hn
  by_cases hmi : m = t.i
  · subst hmi
    have hfun : (fun rm => termEnergy t (Function.update r t.i rm)) =
        fun rm => dihedralEnergy4 t.n t.phase t.kPhi rm (r t.j) (r t.k) (r t.l) := by
      funext rm; unfold termEnergy; simp [Function.update, hij.symm, hik.symm, hil.symm]
    have hforce : termForceOn t r t.i =
        (dihedralForces4 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l)).1 := by
      unfold termForceOn; simp [hij, hik, hil]
    rw [hfun, hforce]; exact hall.1
  · by_cases hmj : m = t.j
    · subst hmj
      have hfun : (fun rm => termEnergy t (Function.update r t.j rm)) =
          fun rm => dihedralEnergy4 t.n t.phase t.kPhi (r t.i) rm (r t.k) (r t.l) := by
        funext rm; unfold termEnergy; simp [Function.update, hij, hjk.symm, hjl.symm]
      have hforce : termForceOn t r t.j =
          (dihedralForces4 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l)).2.1 := by
        unfold termForceOn; simp [hij.symm, hjk, hjl]
      rw [hfun, hforce]; exact hall.2.1
    · by_cases hmk : m = t.k
      · subst hmk
        have hfun : (fun rm => termEnergy t (Function.update r t.k rm)) =
            fun rm => dihedralEnergy4 t.n t.phase t.kPhi (r t.i) (r t.j) rm (r t.l) := by
          funext rm; unfold termEnergy; simp [Function.update, hik, hjk, hkl.symm]
        have hforce : termForceOn t r t.k =
            (dihedralForces4 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l)).2.2.1 := by
          unfold termForceOn; simp [hik.symm, hjk.symm, hkl]
        rw [hfun, hforce]; exact hall.2.2.1
      · by_cases hml : m = t.l
        · subst hml
          have hfun : (fun rm => termEnergy t (Function.update r t.l rm)) =
              fun rm => dihedralEnergy4 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) rm := by
            funext rm; unfold termEnergy; simp [Function.update, hil, hjl, hkl]
          have hforce : termForceOn t r t.l =
              (dihedralForces4 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l)).2.2.2 := by
            unfold termForceOn; simp [hil.symm, hjl.symm, hkl.symm]
          rw [hfun, hforce]; exact hall.2.2.2
        · have hfun : (fun rm => termEnergy t (Function.update r m rm)) =
              fun _ => termEnergy t r := by
            funext rm; unfold termEnergy
            simp [Function.update, Ne.symm hmi, Ne.symm hmj, Ne.symm hmk, Ne.symm hml]
          have hforce : termForceOn t r m = 0 := by
            unfold termForceOn; simp [hmi, hmj, hmk, hml]
          rw [hfun, hforce, neg_zero]
          exact hasGradientAt_const' (termEnergy t r) (r m)

/-- **M2-03**: Periodic 4-body dihedral force equals `-∇ U_dih` on all 4 atoms. -/
theorem dihedralForce_eq_neg_grad {N : ℕ} (dihedrals : List (DihedralSpec N)) (r : Fin N → Vec3 ℝ)
    (hvalid : ∀ t ∈ dihedrals, DihedralValid t r) (m : Fin N) :
    HasGradientAt (fun rm => totalDihedralEnergy dihedrals (Function.update r m rm))
      (-totalDihedralForce dihedrals r m) (r m) := by
  induction dihedrals with
  | nil =>
    simp only [totalDihedralEnergy, totalDihedralForce, List.map_nil, List.sum_nil, neg_zero]
    exact hasGradientAt_const' 0 (r m)
  | cons t ts ih =>
    have ht : DihedralValid t r := hvalid t (by simp)
    have hts : ∀ s ∈ ts, DihedralValid s r := fun s hs => hvalid s (by simp [hs])
    have ih' := ih hts
    have hhead := termEnergy_eq_neg_grad t r ht m
    have hadd := Vec3.hasGradientAt_add hhead ih'
    have hE : (fun rm => termEnergy t (Function.update r m rm) +
        totalDihedralEnergy ts (Function.update r m rm)) =
        fun rm => totalDihedralEnergy (t :: ts) (Function.update r m rm) := rfl
    have hF : -termForceOn t r m + -totalDihedralForce ts r m =
        -totalDihedralForce (t :: ts) r m := by
      unfold totalDihedralForce
      simp only [List.map_cons, List.sum_cons]
      abel
    rw [hE, hF] at hadd
    exact hadd

theorem totalDihedralForce_newton3 {N : ℕ} (dihedrals : List (DihedralSpec N))
    (r : Fin N → Vec3 ℝ) :
    ∑ m : Fin N, totalDihedralForce dihedrals r m = 0 := by
  induction dihedrals with
  | nil => simp [totalDihedralForce]
  | cons t ts ih =>
    have hstep : ∀ m : Fin N, totalDihedralForce (t :: ts) r m =
        termForceOn t r m + totalDihedralForce ts r m := fun m => by
      simp [totalDihedralForce]
    simp_rw [hstep, Finset.sum_add_distrib, ih, add_zero]
    unfold termForceOn
    simp [Finset.sum_add_distrib]
    exact dihedralForces4_newton3 t.n t.phase t.kPhi (r t.i) (r t.j) (r t.k) (r t.l)

theorem totalDihedralEnergy_se3_invariant {N : ℕ} (dihedrals : List (DihedralSpec N))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    totalDihedralEnergy dihedrals (fun i => Vec3.rotate R (r i) + t) =
      totalDihedralEnergy dihedrals r := by
  induction dihedrals with
  | nil => rfl
  | cons d ds ih =>
    simp only [totalDihedralEnergy, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih]
    congr 1
    exact dihedralEnergy4_se3_invariant d.n d.phase d.kPhi R hR t (r d.i) (r d.j) (r d.k) (r d.l)

theorem totalDihedralForce_se3_equivariant {N : ℕ} (dihedrals : List (DihedralSpec N))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) (m : Fin N) :
    totalDihedralForce dihedrals (fun i => Vec3.rotate R (r i) + t) m =
      Vec3.rotate R (totalDihedralForce dihedrals r m) := by
  induction dihedrals with
  | nil =>
    simp only [totalDihedralForce, List.map_nil, List.sum_nil]
    exact (rotate_zero_mat R).symm
  | cons d ds ih =>
    simp only [totalDihedralForce, List.map_cons, List.sum_cons] at ih ⊢
    rw [ih, rotate_add_mat]
    congr 1
    unfold termForceOn
    have hf := dihedralForces4_se3_equivariant d.n d.phase d.kPhi R hR t
      (r d.i) (r d.j) (r d.k) (r d.l)
    dsimp only at hf
    rw [hf]
    simp only [rotate_add_mat]
    congr 1
    · congr 1
      · congr 1
        · split_ifs <;> simp [rotate_zero_mat]
        · split_ifs <;> simp [rotate_zero_mat]
      · split_ifs <;> simp [rotate_zero_mat]
    · split_ifs <;> simp [rotate_zero_mat]

/-- Rotating coordinates by `R ∈ SO(3)` rotates all dihedral forces by `R`. -/
theorem totalDihedralForce_so3_equivariant {N : ℕ} (dihedrals : List (DihedralSpec N))
    (R : Matrix (Fin 3) (Fin 3) ℝ) (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ)
    (r : Fin N → Vec3 ℝ) (m : Fin N) :
    totalDihedralForce dihedrals (fun i => Vec3.rotate R (r i)) m =
      Vec3.rotate R (totalDihedralForce dihedrals r m) := by
  simpa using totalDihedralForce_se3_equivariant dihedrals R hR 0 r m

/-! ### Executable `Float` Evaluators -/

/-- Bond displacement `r_j - r_i` with optional orthorhombic minimum-image PBC. -/
def dihedralDispFloat (box? : Option (PBC.Box Float)) (ri rj : Vec3 Float) : Vec3 Float :=
  match box? with
  | some box => PBC.minImageFloat box ri rj
  | none => rj - ri

def invInfNormFloat (v : Vec3 Float) : Float :=
  let ax := if v.x < 0.0 then -v.x else v.x
  let ay := if v.y < 0.0 then -v.y else v.y
  let az := if v.z < 0.0 then -v.z else v.z
  let m1 := if ax > ay then ax else ay
  let m := if az > m1 then az else m1
  -- Guard bond lengths <= 1e-140 (m^2 <= 1e-280) so subnormal bonds safely return zero.
  if m > 1.0e-140 && m.isFinite then
    let invM := 1.0 / m
    if invM.isFinite then invM else 0.0
  else
    0.0

def dihedralEvalSingleFloat (n : Nat) (phase kPhi : Float)
    (b1 b2 b3 : Vec3 Float) :
    Float × Vec3 Float × Vec3 Float × Vec3 Float × Vec3 Float :=
  let invS1 := invInfNormFloat b1
  let invS2 := invInfNormFloat b2
  let invS3 := invInfNormFloat b3
  if !(invS1 > 0.0 && invS2 > 0.0 && invS3 > 0.0) then
    (0.0, 0, 0, 0, 0)
  else
    -- Rescale bond vectors by 1/||b_k||_inf before cross products to prevent overflow/underflow.
    let b1s := invS1 • b1
    let b2s := invS2 • b2
    let b3s := invS3 • b3
    let m := Vec3.cross b1s b2s
    let nv := Vec3.cross b2s b3s
    let nb2Sq := Vec3.normSq b2s
    let mSq := Vec3.normSq m
    let nSq := Vec3.normSq nv
    -- Guard squared norms against subnormal/overflow blowup, matching Warp f64 (min_sq = 1e-280).
    if !(nb2Sq > 1.0e-280 && mSq > 1.0e-280 && nSq > 1.0e-280) then
      (0.0, 0, 0, 0, 0)
    else
      let nb2 := Float.sqrt nb2Sq
      let b2Hat := (1.0 / nb2) • b2s
      let mHat := (1.0 / Float.sqrt mSq) • m
      let nHat := (1.0 / Float.sqrt nSq) • nv
      let x := Vec3.dot mHat nHat
      let y := Vec3.dot b2Hat (Vec3.cross mHat nHat)
      let phi := Float.atan2 y x
      let arg := Float.ofNat n * phi - phase
      let energy := kPhi * (1.0 + Float.cos arg)
      let dUdPhi := -kPhi * Float.ofNat n * Float.sin arg
      let f0' := (dUdPhi * nb2 / mSq) • m
      let f3' := (-dUdPhi * nb2 / nSq) • nv
      let f0 := invS1 • f0'
      let f3 := invS3 • f3'
      let fMid := invS2 • ((-Vec3.dot b1s b2s / nb2Sq) • f0' + (Vec3.dot b3s b2s / nb2Sq) • f3')
      let f1 := -f0 + fMid
      let f2 := -(fMid + f3)
      (energy, f0, f1, f2, f3)

def dihedralsEvalFloat (positions : Array (Vec3 Float))
    (dihedrals : Array (DihedralTerm Float))
    (box? : Option (PBC.Box Float) := none) : Float × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let mut energy : Float := 0.0
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  for term in dihedrals do
    if term.i < n && term.j < n && term.k < n && term.l < n then
      let r0 := positions[term.i]!
      let r1 := positions[term.j]!
      let r2 := positions[term.k]!
      let r3 := positions[term.l]!
      let b1 := dihedralDispFloat box? r0 r1
      let b2 := dihedralDispFloat box? r1 r2
      let b3 := dihedralDispFloat box? r2 r3
      let (e, f0, f1, f2, f3) := dihedralEvalSingleFloat term.n term.phase term.kPhi b1 b2 b3
      energy := energy + e
      forces := forces.set! term.i (forces[term.i]! + f0)
      forces := forces.set! term.j (forces[term.j]! + f1)
      forces := forces.set! term.k (forces[term.k]! + f2)
      forces := forces.set! term.l (forces[term.l]! + f3)
  return (energy, forces)

end AtomsLean.ForceField.Dihedrals

end
