module

public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.LinearAlgebra.CrossProduct
public import Mathlib.LinearAlgebra.UnitaryGroup
public import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.FinCases

@[expose] public section

namespace AtomsLean

/-- 3D Cartesian vector polymorphic over scalar type `α` (`ℝ` for proofs, `Float` for CLI). -/
structure Vec3 (α : Type*) where
  x : α
  y : α
  z : α
  deriving Repr, BEq, DecidableEq, Inhabited

namespace Vec3

@[ext]
theorem ext {α : Type*} {u v : Vec3 α} (hx : u.x = v.x) (hy : u.y = v.y) (hz : u.z = v.z) :
    u = v := by
  cases u; cases v; simp only at hx hy hz; subst hx hy hz; rfl

instance {α : Type*} [Zero α] : Zero (Vec3 α) := ⟨⟨0, 0, 0⟩⟩
instance {α : Type*} [Add α] : Add (Vec3 α) := ⟨fun u v => ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩⟩
instance {α : Type*} [Sub α] : Sub (Vec3 α) := ⟨fun u v => ⟨u.x - v.x, u.y - v.y, u.z - v.z⟩⟩
instance {α : Type*} [Neg α] : Neg (Vec3 α) := ⟨fun u => ⟨-u.x, -u.y, -u.z⟩⟩
instance {α : Type*} [Mul α] : SMul α (Vec3 α) := ⟨fun c u => ⟨c * u.x, c * u.y, c * u.z⟩⟩

@[simp] theorem zero_x {α : Type*} [Zero α] : (0 : Vec3 α).x = 0 := rfl
@[simp] theorem zero_y {α : Type*} [Zero α] : (0 : Vec3 α).y = 0 := rfl
@[simp] theorem zero_z {α : Type*} [Zero α] : (0 : Vec3 α).z = 0 := rfl

@[simp] theorem add_x {α : Type*} [Add α] (u v : Vec3 α) : (u + v).x = u.x + v.x := rfl
@[simp] theorem add_y {α : Type*} [Add α] (u v : Vec3 α) : (u + v).y = u.y + v.y := rfl
@[simp] theorem add_z {α : Type*} [Add α] (u v : Vec3 α) : (u + v).z = u.z + v.z := rfl

@[simp] theorem sub_x {α : Type*} [Sub α] (u v : Vec3 α) : (u - v).x = u.x - v.x := rfl
@[simp] theorem sub_y {α : Type*} [Sub α] (u v : Vec3 α) : (u - v).y = u.y - v.y := rfl
@[simp] theorem sub_z {α : Type*} [Sub α] (u v : Vec3 α) : (u - v).z = u.z - v.z := rfl

@[simp] theorem neg_x {α : Type*} [Neg α] (u : Vec3 α) : (-u).x = -u.x := rfl
@[simp] theorem neg_y {α : Type*} [Neg α] (u : Vec3 α) : (-u).y = -u.y := rfl
@[simp] theorem neg_z {α : Type*} [Neg α] (u : Vec3 α) : (-u).z = -u.z := rfl

@[simp] theorem smul_x {α : Type*} [Mul α] (c : α) (u : Vec3 α) : (c • u).x = c * u.x := rfl
@[simp] theorem smul_y {α : Type*} [Mul α] (c : α) (u : Vec3 α) : (c • u).y = c * u.y := rfl
@[simp] theorem smul_z {α : Type*} [Mul α] (c : α) (u : Vec3 α) : (c • u).z = c * u.z := rfl

instance {α : Type*} [AddCommGroup α] : AddCommGroup (Vec3 α) where
  add_assoc a b c := by ext <;> simp [add_assoc]
  zero_add a := by ext <;> simp
  add_zero a := by ext <;> simp
  nsmul := nsmulRec
  zsmul := zsmulRec
  neg_add_cancel a := by ext <;> simp
  add_comm a b := by ext <;> simp [add_comm]
  sub_eq_add_neg a b := by ext <;> simp [sub_eq_add_neg]

instance {α : Type*} [CommRing α] : Module α (Vec3 α) where
  one_smul a := by ext <;> simp
  mul_smul r s a := by ext <;> simp [mul_assoc]
  smul_zero r := by ext <;> simp
  smul_add r a b := by ext <;> simp [mul_add]
  add_smul r s a := by ext <;> simp [add_mul]
  zero_smul a := by ext <;> simp

def dot {α : Type*} [Add α] [Mul α] (u v : Vec3 α) : α :=
  u.x * v.x + u.y * v.y + u.z * v.z

def normSq {α : Type*} [Add α] [Mul α] (u : Vec3 α) : α :=
  dot u u

def cross {α : Type*} [Sub α] [Mul α] (u v : Vec3 α) : Vec3 α :=
  ⟨u.y * v.z - u.z * v.y, u.z * v.x - u.x * v.z, u.x * v.y - u.y * v.x⟩

noncomputable def norm (u : Vec3 ℝ) : ℝ :=
  Real.sqrt (normSq u)

def normFloat (u : Vec3 Float) : Float :=
  Float.sqrt (normSq u)

def toFin3 {α : Type*} (v : Vec3 α) : Fin 3 → α :=
  ![v.x, v.y, v.z]

def ofFin3 {α : Type*} (v : Fin 3 → α) : Vec3 α :=
  ⟨v 0, v 1, v 2⟩

@[simp]
theorem ofFin3_toFin3 {α : Type*} (v : Vec3 α) : ofFin3 (toFin3 v) = v := by
  ext <;> rfl

/-- Explicit 3x3 matrix-vector product so `rotate` works uniformly over `Matrix` and `Float`. -/
def rotate {α : Type*} [Add α] [Mul α] (R : Fin 3 → Fin 3 → α) (v : Vec3 α) : Vec3 α :=
  ⟨R 0 0 * v.x + R 0 1 * v.y + R 0 2 * v.z,
   R 1 0 * v.x + R 1 1 * v.y + R 1 2 * v.z,
   R 2 0 * v.x + R 2 1 * v.y + R 2 2 * v.z⟩

theorem dot_comm {α : Type*} [CommRing α] (u v : Vec3 α) : dot u v = dot v u := by
  unfold dot; ring

theorem normSq_nonneg (u : Vec3 ℝ) : 0 ≤ normSq u := by
  unfold normSq dot
  exact add_nonneg (add_nonneg (mul_self_nonneg _) (mul_self_nonneg _)) (mul_self_nonneg _)

theorem normSq_neg {α : Type*} [CommRing α] (u : Vec3 α) : normSq (-u) = normSq u := by
  unfold normSq dot; simp

theorem normSq_sub_comm {α : Type*} [CommRing α] (u v : Vec3 α) :
    normSq (u - v) = normSq (v - u) := by
  unfold normSq dot; simp; ring

/-! ### Inner Product Space & `EuclideanSpace` Bridge -/

-- Build `NormedAddCommGroup` and `InnerProductSpace` from a single `Core` to avoid a `Module ℝ (Vec3 ℝ)` diamond.
@[instance_reducible]
noncomputable def innerCore : InnerProductSpace.Core ℝ (Vec3 ℝ) where
  inner u v := dot u v
  conj_inner_symm u v := by simp only [starRingEnd_apply, star_trivial]; exact dot_comm v u
  re_inner_nonneg u := by simp only [RCLike.re_to_real]; exact normSq_nonneg u
  definite u hu := by
    have h : u.x * u.x + u.y * u.y + u.z * u.z = 0 := hu
    have hx2 : 0 ≤ u.x * u.x := mul_self_nonneg u.x
    have hy2 : 0 ≤ u.y * u.y := mul_self_nonneg u.y
    have hz2 : 0 ≤ u.z * u.z := mul_self_nonneg u.z
    have hx : u.x = 0 := mul_self_eq_zero.mp (by linarith)
    have hy : u.y = 0 := mul_self_eq_zero.mp (by linarith)
    have hz : u.z = 0 := mul_self_eq_zero.mp (by linarith)
    exact ext hx hy hz
  add_left u v w := by unfold dot; simp; ring
  smul_left r u v := by unfold dot; simp; ring

noncomputable instance : NormedAddCommGroup (Vec3 ℝ) :=
  @InnerProductSpace.Core.toNormedAddCommGroup ℝ (Vec3 ℝ) _ _ _ innerCore

noncomputable instance : InnerProductSpace ℝ (Vec3 ℝ) :=
  InnerProductSpace.ofCore innerCore.toCore

@[simp]
theorem inner_eq_dot (u v : Vec3 ℝ) : inner ℝ u v = dot u v := rfl

theorem norm_sq_eq_normSq (u : Vec3 ℝ) : ‖u‖ ^ 2 = normSq u := by
  rw [← @real_inner_self_eq_norm_sq (Vec3 ℝ)]
  rfl

@[simp]
theorem normSq_eq_norm_sq (u : Vec3 ℝ) : normSq u = ‖u‖ ^ 2 :=
  (norm_sq_eq_normSq u).symm

theorem norm_eq_norm (u : Vec3 ℝ) : ‖u‖ = norm u := by
  unfold norm
  rw [← norm_sq_eq_normSq, Real.sqrt_sq (norm_nonneg u)]

noncomputable def toEuclidean : Vec3 ℝ ≃ₗᵢ[ℝ] EuclideanSpace ℝ (Fin 3) where
  toFun v := WithLp.toLp 2 ![v.x, v.y, v.z]
  invFun w := ⟨w 0, w 1, w 2⟩
  left_inv v := by ext <;> rfl
  right_inv w := by
    ext i
    fin_cases i <;> rfl
  map_add' u v := by
    ext i
    fin_cases i <;> simp
  map_smul' r u := by
    ext i
    fin_cases i <;> simp
  norm_map' v := by
    rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)]
    rw [PiLp.norm_sq_eq_of_L2]
    rw [norm_sq_eq_normSq]
    simp [Fin.sum_univ_three, normSq, dot, sq]

noncomputable instance : CompleteSpace (Vec3 ℝ) :=
  (IsometryEquiv.completeSpace_iff toEuclidean.toIsometryEquiv).mpr inferInstance

/-! ### `HasGradientAt` Combinators -/

section Gradient

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]

theorem hasGradientAt_add {f g : E → ℝ} {f' g' x : E}
    (hf : HasGradientAt f f' x) (hg : HasGradientAt g g' x) :
    HasGradientAt (fun y => f y + g y) (f' + g') x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_add]
  exact hf.hasFDerivAt.add hg.hasFDerivAt

theorem hasGradientAt_sub {f g : E → ℝ} {f' g' x : E}
    (hf : HasGradientAt f f' x) (hg : HasGradientAt g g' x) :
    HasGradientAt (fun y => f y - g y) (f' - g') x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_sub]
  exact hf.hasFDerivAt.sub hg.hasFDerivAt

theorem hasGradientAt_neg {f : E → ℝ} {f' x : E} (hf : HasGradientAt f f' x) :
    HasGradientAt (fun y => -f y) (-f') x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_neg]
  exact hf.hasFDerivAt.neg

theorem hasGradientAt_const_smul {f : E → ℝ} {f' x : E} (c : ℝ)
    (hf : HasGradientAt f f' x) :
    HasGradientAt (fun y => c * f y) (c • f') x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_smul]
  exact hf.hasFDerivAt.const_smul c

theorem hasGradientAt_sum {ι : Type*} {s : Finset ι} {f : ι → E → ℝ} {f' : ι → E} {x : E}
    (hf : ∀ i ∈ s, HasGradientAt (f i) (f' i) x) :
    HasGradientAt (fun y => ∑ i ∈ s, f i y) (∑ i ∈ s, f' i) x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_sum]
  exact HasFDerivAt.fun_sum fun i hi => (hf i hi).hasFDerivAt

theorem hasGradientAt_comp_real {g : ℝ → ℝ} {f : E → ℝ} {g' : ℝ} {f' x : E}
    (hg : HasDerivAt g g' (f x)) (hf : HasGradientAt f f' x) :
    HasGradientAt (fun y => g (f y)) (g' • f') x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_smul]
  convert hg.comp_hasFDerivAt x hf.hasFDerivAt using 1
  ext v
  simp

theorem hasGradientAt_sub_const {f : E → ℝ} {f' x : E} (c : ℝ)
    (hf : HasGradientAt f f' x) :
    HasGradientAt (fun y => f y - c) f' x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  exact hf.hasFDerivAt.sub_const c

theorem hasGradientAt_const_sub {f : E → ℝ} {f' x : E} (c : ℝ)
    (hf : HasGradientAt f f' x) :
    HasGradientAt (fun y => c - f y) (-f') x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_neg]
  exact hf.hasFDerivAt.const_sub c

theorem hasGradientAt_inner_right (a x : E) :
    HasGradientAt (fun y => inner ℝ a y) a x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have hL : (InnerProductSpace.toDual ℝ E a) = (innerSL ℝ a) := rfl
  rw [hL]
  exact (innerSL ℝ a).hasFDerivAt

end Gradient

theorem hasGradientAt_dot_right (a x : Vec3 ℝ) :
    HasGradientAt (fun y => dot a y) a x :=
  hasGradientAt_inner_right a x

theorem hasGradientAt_normSq (x : Vec3 ℝ) :
    HasGradientAt normSq ((2 : ℝ) • x) x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have hfn : normSq = fun y : Vec3 ℝ => ‖y‖ ^ 2 := funext normSq_eq_norm_sq
  rw [hfn]
  have h := (hasFDerivAt_id x).norm_sq
  have h2 : (InnerProductSpace.toDual ℝ (Vec3 ℝ)) ((2 : ℝ) • x) =
      (2 : ℕ) • (innerSL ℝ) (id x) ∘SL ContinuousLinearMap.id ℝ (Vec3 ℝ) := by
    ext v
    simp [InnerProductSpace.toDual_apply_apply]
  rw [h2]
  exact h

theorem hasGradientAt_normSq_sub (r0 x : Vec3 ℝ) :
    HasGradientAt (fun y => normSq (y - r0)) ((2 : ℝ) • (x - r0)) x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have hfn : (fun y : Vec3 ℝ => normSq (y - r0)) = fun y => ‖y - r0‖ ^ 2 :=
    funext fun y => normSq_eq_norm_sq (y - r0)
  rw [hfn]
  have h := ((hasFDerivAt_id x).sub_const r0).norm_sq
  have h2 : (InnerProductSpace.toDual ℝ (Vec3 ℝ)) ((2 : ℝ) • (x - r0)) =
      (2 : ℕ) • (innerSL ℝ) (id x - r0) ∘SL ContinuousLinearMap.id ℝ (Vec3 ℝ) := by
    ext v
    simp [InnerProductSpace.toDual_apply_apply]
  rw [h2]
  exact h

/-! ### `SO(3)` Rotation Properties -/

theorem rotate_zero {α : Type*} [CommRing α] (R : Fin 3 → Fin 3 → α) :
    rotate R 0 = 0 := by
  ext <;> simp [rotate]

theorem rotate_add {α : Type*} [CommRing α] (R : Fin 3 → Fin 3 → α) (u v : Vec3 α) :
    rotate R (u + v) = rotate R u + rotate R v := by
  ext <;> simp [rotate] <;> ring

theorem rotate_sub {α : Type*} [CommRing α] (R : Fin 3 → Fin 3 → α) (u v : Vec3 α) :
    rotate R (u - v) = rotate R u - rotate R v := by
  ext <;> simp [rotate] <;> ring

theorem rotate_neg {α : Type*} [CommRing α] (R : Fin 3 → Fin 3 → α) (u : Vec3 α) :
    rotate R (-u) = -rotate R u := by
  ext <;> simp [rotate] <;> ring

theorem rotate_smul {α : Type*} [CommRing α] (R : Fin 3 → Fin 3 → α) (c : α) (u : Vec3 α) :
    rotate R (c • u) = c • rotate R u := by
  ext <;> simp [rotate] <;> ring

theorem toFin3_rotate {α : Type*} [CommRing α]
    (R : Matrix (Fin 3) (Fin 3) α) (v : Vec3 α) :
    toFin3 (rotate R v) = R.mulVec (toFin3 v) := by
  ext i
  fin_cases i <;> simp [toFin3, rotate, Matrix.mulVec, dotProduct, Fin.sum_univ_three]

theorem toFin3_cross {α : Type*} [CommRing α] (u v : Vec3 α) :
    toFin3 (cross u v) = crossProduct (toFin3 u) (toFin3 v) := by
  ext i
  fin_cases i <;> simp [toFin3, cross, crossProduct]

theorem dot_eq_dotProduct {α : Type*} [CommRing α] (u v : Vec3 α) :
    dot u v = dotProduct (toFin3 u) (toFin3 v) := by
  simp [dot, toFin3, dotProduct, Fin.sum_univ_three]

private theorem so3_mulVec_dot (R : Matrix (Fin 3) (Fin 3) ℝ)
    (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ) (u v : Fin 3 → ℝ) :
    dotProduct (R.mulVec u) (R.mulVec v) = dotProduct u v := by
  have hOrth : R ∈ Matrix.orthogonalGroup (Fin 3) ℝ :=
    (Matrix.mem_specialOrthogonalGroup_iff.mp hR).1
  have hTR : Matrix.transpose R * R = 1 := (Matrix.mem_orthogonalGroup_iff' (Fin 3) ℝ).mp hOrth
  rw [Matrix.dotProduct_mulVec, ← Matrix.mulVec_transpose, Matrix.mulVec_mulVec, hTR,
    Matrix.one_mulVec]

private theorem so3_mulVec_cross (R : Matrix (Fin 3) (Fin 3) ℝ)
    (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ) (u v : Fin 3 → ℝ) :
    crossProduct (R.mulVec u) (R.mulVec v) = R.mulVec (crossProduct u v) := by
  have hOrth : R ∈ Matrix.orthogonalGroup (Fin 3) ℝ :=
    (Matrix.mem_specialOrthogonalGroup_iff.mp hR).1
  have hRT : R * Matrix.transpose R = 1 := (Matrix.mem_orthogonalGroup_iff (Fin 3) ℝ).mp hOrth
  have hdet : R.det = 1 := (Matrix.mem_specialOrthogonalGroup_iff.mp hR).2
  ext i
  have hdot : dotProduct (Pi.single i (1 : ℝ)) (crossProduct (R.mulVec u) (R.mulVec v)) =
      dotProduct (Pi.single i (1 : ℝ)) (R.mulVec (crossProduct u v)) := by
    calc dotProduct (Pi.single i (1 : ℝ)) (crossProduct (R.mulVec u) (R.mulVec v))
        = Matrix.det ![Pi.single i (1 : ℝ), R.mulVec u, R.mulVec v] :=
            triple_product_eq_det _ _ _
      _ = Matrix.det (Matrix.of ![(Matrix.transpose R).mulVec (Pi.single i (1 : ℝ)), u, v] *
            Matrix.transpose R) := by
            congr 1
            ext r c
            fin_cases r
            · have hic := congr_fun (congr_fun hRT i) c
              simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply,
                Fin.sum_univ_three] at hic
              simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_three,
                Pi.single_apply, eq_comm, hic]
            · simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring
            · simp [Matrix.mul_apply, Matrix.mulVec, dotProduct, Fin.sum_univ_three]; ring
      _ = Matrix.det ![(Matrix.transpose R).mulVec (Pi.single i (1 : ℝ)), u, v] *
            (Matrix.transpose R).det := Matrix.det_mul _ _
      _ = dotProduct ((Matrix.transpose R).mulVec (Pi.single i (1 : ℝ))) (crossProduct u v) * 1 := by
            rw [← triple_product_eq_det, Matrix.det_transpose, hdet]
      _ = dotProduct (Pi.single i (1 : ℝ)) (R.mulVec (crossProduct u v)) := by
            rw [mul_one, Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec]
  simpa using hdot

theorem dot_rotate (R : Matrix (Fin 3) (Fin 3) ℝ)
    (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ) (u v : Vec3 ℝ) :
    dot (rotate R u) (rotate R v) = dot u v := by
  rw [dot_eq_dotProduct, toFin3_rotate, toFin3_rotate, so3_mulVec_dot R hR, ← dot_eq_dotProduct]

theorem normSq_rotate (R : Matrix (Fin 3) (Fin 3) ℝ)
    (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ) (u : Vec3 ℝ) :
    normSq (rotate R u) = normSq u :=
  dot_rotate R hR u u

theorem norm_rotate (R : Matrix (Fin 3) (Fin 3) ℝ)
    (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ) (u : Vec3 ℝ) :
    norm (rotate R u) = norm u := by
  unfold norm
  rw [normSq_rotate R hR u]

theorem cross_rotate (R : Matrix (Fin 3) (Fin 3) ℝ)
    (hR : R ∈ Matrix.specialOrthogonalGroup (Fin 3) ℝ) (u v : Vec3 ℝ) :
    cross (rotate R u) (rotate R v) = rotate R (cross u v) := by
  rw [← ofFin3_toFin3 (cross (rotate R u) (rotate R v)),
      ← ofFin3_toFin3 (rotate R (cross u v))]
  congr 1
  rw [toFin3_cross, toFin3_rotate, toFin3_rotate, toFin3_rotate, toFin3_cross,
    so3_mulVec_cross R hR]

end Vec3

end AtomsLean

end
