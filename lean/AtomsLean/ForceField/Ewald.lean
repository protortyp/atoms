module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.ForceField.Coulomb
public import Std.Data.HashSet
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
public import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.ForceField.Ewald

open AtomsLean

/-! ### Exact Error Functions (`erfReal`, `erfcReal`) over `ℝ` -/

noncomputable def erfReal (x : ℝ) : ℝ :=
  (2 / Real.sqrt Real.pi) * ∫ t in (0 : ℝ)..x, Real.exp (-(t ^ 2))

noncomputable def erfcReal (x : ℝ) : ℝ :=
  1 - erfReal x

theorem erfReal_zero : erfReal 0 = 0 := by
  unfold erfReal
  simp [intervalIntegral.integral_same]

theorem erfcReal_zero : erfcReal 0 = 1 := by
  unfold erfcReal
  rw [erfReal_zero, sub_zero]

theorem erfReal_neg (x : ℝ) : erfReal (-x) = -erfReal x := by
  unfold erfReal
  have h : (∫ t in (0 : ℝ)..(-x), Real.exp (-(t ^ 2))) =
      -(∫ t in (0 : ℝ)..x, Real.exp (-(t ^ 2))) := by
    rw [intervalIntegral.integral_symm]
    have hcomp : (∫ t in (-x)..(0 : ℝ), Real.exp (-(t ^ 2))) =
        ∫ t in (0 : ℝ)..x, Real.exp (-(t ^ 2)) := by
      have hc := (intervalIntegral.integral_comp_neg (a := 0) (b := x)
        (f := fun t : ℝ => Real.exp (-(t ^ 2)))).symm
      simp only [neg_zero, neg_sq] at hc
      exact hc
    rw [hcomp]
  rw [h]
  ring

theorem hasDerivAt_erfReal (x : ℝ) :
    HasDerivAt erfReal ((2 / Real.sqrt Real.pi) * Real.exp (-(x ^ 2))) x := by
  have hcont : Continuous fun t : ℝ => Real.exp (-(t ^ 2)) :=
    Real.continuous_exp.comp (continuous_pow 2).neg
  have h := ((hcont.integral_hasStrictDerivAt 0 x).hasDerivAt).const_mul (2 / Real.sqrt Real.pi)
  convert h using 1
  rfl

theorem hasDerivAt_erfcReal (x : ℝ) :
    HasDerivAt erfcReal (-((2 / Real.sqrt Real.pi) * Real.exp (-(x ^ 2)))) x := by
  have h := (hasDerivAt_erfReal x).const_sub 1
  convert h using 1
  rfl

/-! ### Pure-Lean IEEE-754 Binary64 `erfcFloat` and `erfFloat` -/

-- Cody's 3-region rational Chebyshev approximation avoids `UInt64` bit-twiddling and
-- splits `y_hi` on a `1/16` grid so `y_hi^2` is exact in binary64, preventing the
-- `~1e-14` squaring error of unsplit `exp(-y^2)` in the asymptotic/subnormal tail.
def codyErfSmall (y : Float) : Float :=
  let ysq := if y > 1.1102230246251565e-16 then y * y else 0.0
  let xnum := (((0.185777706184603153 * ysq + 3.16112374387056560) * ysq
    + 113.864154151050156) * ysq + 377.485237685302021) * ysq + 3209.37758913846947
  let xden := (((ysq + 23.6012909523441209) * ysq + 244.024637934444173) * ysq
    + 1282.61652607737228) * ysq + 2844.23683343917062
  y * xnum / xden

def codyErfcPos (y : Float) : Float :=
  if y <= 0.46875 then
    1.0 - codyErfSmall y
  else if y <= 4.0 then
    let xnum := (((((((2.15311535474403846e-8 * y + 0.564188496988670089) * y
      + 8.88314979438837594) * y + 66.1191906371416295) * y
      + 298.635138197400131) * y + 881.952221241769090) * y
      + 1712.04761263407058) * y + 2051.07837782607147) * y + 1230.33935479799725
    let xden := (((((((y + 15.7449261107098347) * y + 117.693950891312499) * y
      + 537.181101862009858) * y + 1621.38957456669019) * y
      + 3290.79923573345963) * y + 4362.61909014324716) * y
      + 3439.36767414372164) * y + 1230.33935480374942
    let res := xnum / xden
    let yhi := Float.floor (y * 16.0) / 16.0
    let del := (y - yhi) * (y + yhi)
    Float.exp (-yhi * yhi) * Float.exp (-del) * res
  else if y >= 27.3 then
    0.0
  else
    let ysq := 1.0 / (y * y)
    let xnum := ((((0.0163153871373020978 * ysq + 0.305326634961232344) * ysq
      + 0.360344899949804439) * ysq + 0.125781726111229246) * ysq
      + 0.0160837851487422766) * ysq + 6.58749161529837803e-4
    let xden := ((((ysq + 2.56852019228982231) * ysq + 1.87295284992346047) * ysq
      + 0.527905102951428412) * ysq + 0.0605183413124413191) * ysq + 2.33520497626869185e-3
    let res := (0.56418958354775628695 - ysq * xnum / xden) / y
    let yhi := Float.floor (y * 16.0) / 16.0
    let del := (y - yhi) * (y + yhi)
    let ehalf := Float.exp (-0.5 * yhi * yhi)
    ((ehalf * res) * Float.exp (-del)) * ehalf

def erfcFloat (x : Float) : Float :=
  if x.isNaN then x
  else if x < 0.0 then
    let y := -x
    if y <= 0.46875 then 1.0 + codyErfSmall y else 2.0 - codyErfcPos y
  else
    codyErfcPos x

def erfFloat (x : Float) : Float :=
  if x.isNaN then x
  else
    let y := Float.abs x
    let r := if y <= 0.46875 then codyErfSmall y else 1.0 - codyErfcPos y
    if x < 0.0 then -r else r

/-! ### Ewald Parameters, `k`-Space Lattice Generators & Exception Predicates -/

structure EwaldParams (N : ℕ) (α : Type*) where
  ke : α
  alpha : α
  rc : α
  box : PBC.Box α
  charges : Fin N → α
  excluded : Fin N → Fin N → Bool
  is14 : Fin N → Fin N → Bool
  scale14 : α
  kVecs : List (ℤ × ℤ × ℤ)
  excPbc : Bool := false
  includeBackground : Bool := true
  includeDipole : Bool := false
  epsilonSurf : α

def rangeSym (k : Nat) : List Int :=
  (List.range (2 * k + 1)).map (fun i => (i : Int) - (k : Int))

def boxKVecs (kx ky kz : Nat) : List (Int × Int × Int) :=
  (rangeSym kx).flatMap fun nx =>
    (rangeSym ky).flatMap fun ny =>
      (rangeSym kz).filterMap fun nz =>
        if nx == 0 && ny == 0 && nz == 0 then none else some (nx, ny, nz)

def sphereKVecs (nSqMax : Nat) : List (Int × Int × Int) :=
  let k := Nat.sqrt nSqMax
  (rangeSym k).flatMap fun nx =>
    (rangeSym k).flatMap fun ny =>
      (rangeSym k).filterMap fun nz =>
        let n2 := nx * nx + ny * ny + nz * nz
        if (nx == 0 && ny == 0 && nz == 0) || n2 > (nSqMax : Int) then none
        else some (nx, ny, nz)

def isExcluded {N : ℕ} {α : Type*} (p : EwaldParams N α) (i j : Fin N) : Bool :=
  p.excluded i j || p.excluded j i

def isPair14 {N : ℕ} {α : Type*} (p : EwaldParams N α) (i j : Fin N) : Bool :=
  p.is14 i j || p.is14 j i

def isException {N : ℕ} {α : Type*} (p : EwaldParams N α) (i j : Fin N) : Bool :=
  isExcluded p i j || isPair14 p i j

def exceptionQProd {N : ℕ} (p : EwaldParams N ℝ) (i j : Fin N) : ℝ :=
  if isExcluded p i j then 0 else p.scale14 * (p.charges i * p.charges j)

theorem isExcluded_symm {N : ℕ} {α : Type*} (p : EwaldParams N α) (i j : Fin N) :
    isExcluded p i j = isExcluded p j i := by
  unfold isExcluded
  exact Bool.or_comm _ _

theorem isPair14_symm {N : ℕ} {α : Type*} (p : EwaldParams N α) (i j : Fin N) :
    isPair14 p i j = isPair14 p j i := by
  unfold isPair14
  exact Bool.or_comm _ _

theorem isException_symm {N : ℕ} {α : Type*} (p : EwaldParams N α) (i j : Fin N) :
    isException p i j = isException p j i := by
  unfold isException
  rw [isExcluded_symm, isPair14_symm]

theorem exceptionQProd_symm {N : ℕ} (p : EwaldParams N ℝ) (i j : Fin N) :
    exceptionQProd p i j = exceptionQProd p j i := by
  unfold exceptionQProd
  rw [isExcluded_symm, mul_comm (p.charges i) (p.charges j)]

/-! ### Exact `ℝ` Ewald Energy & Force Definitions -/

noncomputable def ewaldRealScalar (ke alpha qProd r : ℝ) : ℝ :=
  ke * qProd * erfcReal (alpha * r) / r

noncomputable def ewaldRealForceScalar (ke alpha qProd r : ℝ) : ℝ :=
  ke * qProd * (erfcReal (alpha * r) / r +
    (2 * alpha / Real.sqrt Real.pi) * Real.exp (-((alpha * r) ^ 2))) / (r * r)

noncomputable def ewaldRealPairEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ℝ :=
  if i = j || isException p i j then
    0
  else
    let d := PBC.minImage p.box (r i) (r j)
    let dist := Vec3.norm d
    if dist < p.rc then ewaldRealScalar p.ke p.alpha (p.charges i * p.charges j) dist else 0

noncomputable def ewaldRealPairForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : Vec3 ℝ :=
  if i = j || isException p i j then
    0
  else
    let d := PBC.minImage p.box (r i) (r j)
    let dist := Vec3.norm d
    if dist < p.rc then
      (-ewaldRealForceScalar p.ke p.alpha (p.charges i * p.charges j) dist) • d
    else
      0

noncomputable def ewaldRealEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ewaldRealPairEnergy p r i j

noncomputable def ewaldRealForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  ∑ j : Fin N, ewaldRealPairForce p r i j

noncomputable def recipKVec (box : PBC.Box ℝ) (n : ℤ × ℤ × ℤ) : Vec3 ℝ :=
  ⟨2 * Real.pi * (n.1 : ℝ) / box.lx,
   2 * Real.pi * (n.2.1 : ℝ) / box.ly,
   2 * Real.pi * (n.2.2 : ℝ) / box.lz⟩

noncomputable def recipWeight (box : PBC.Box ℝ) (alpha : ℝ) (n : ℤ × ℤ × ℤ) : ℝ :=
  if n = (0, 0, 0) then
    0
  else
    let k := recipKVec box n
    let k2 := Vec3.normSq k
    (2 * Real.pi / PBC.Box.volume box) * (Real.exp (-k2 / (4 * alpha ^ 2)) / k2)

noncomputable def recipCosSum {N : ℕ} (q : Fin N → ℝ) (k : Vec3 ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  ∑ j : Fin N, q j * Real.cos (Vec3.dot k (r j))

noncomputable def recipSinSum {N : ℕ} (q : Fin N → ℝ) (k : Vec3 ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  ∑ j : Fin N, q j * Real.sin (Vec3.dot k (r j))

noncomputable def ewaldRecipTermEnergy {N : ℕ} (p : EwaldParams N ℝ) (n : ℤ × ℤ × ℤ)
    (r : Fin N → Vec3 ℝ) : ℝ :=
  let k := recipKVec p.box n
  p.ke * recipWeight p.box p.alpha n *
    (recipCosSum p.charges k r ^ 2 + recipSinSum p.charges k r ^ 2)

noncomputable def ewaldRecipEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  (p.kVecs.map (fun n => ewaldRecipTermEnergy p n r)).sum

noncomputable def ewaldRecipTermForce {N : ℕ} (p : EwaldParams N ℝ) (n : ℤ × ℤ × ℤ)
    (r : Fin N → Vec3 ℝ) (i : Fin N) : Vec3 ℝ :=
  let k := recipKVec p.box n
  let phase := Vec3.dot k (r i)
  (2 * p.ke * recipWeight p.box p.alpha n * p.charges i *
    (Real.sin phase * recipCosSum p.charges k r -
     Real.cos phase * recipSinSum p.charges k r)) • k

noncomputable def ewaldRecipForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  (p.kVecs.map (fun n => ewaldRecipTermForce p n r i)).sum

noncomputable def ewaldSelfEnergy {N : ℕ} (p : EwaldParams N ℝ) : ℝ :=
  -p.ke * (p.alpha / Real.sqrt Real.pi) * ∑ i : Fin N, (p.charges i) ^ 2

noncomputable def ewaldBackgroundEnergy {N : ℕ} (p : EwaldParams N ℝ) : ℝ :=
  if p.includeBackground then
    -p.ke * (Real.pi / (2 * PBC.Box.volume p.box * p.alpha ^ 2)) * (∑ i : Fin N, p.charges i) ^ 2
  else
    0

noncomputable def ewaldExclusionDisp {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : Vec3 ℝ :=
  if p.excPbc then PBC.minImage p.box (r i) (r j) else r j - r i

noncomputable def ewaldExclusionPairEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ℝ :=
  if i = j || !(isException p i j) then
    0
  else
    let d := ewaldExclusionDisp p r i j
    let dist := Vec3.norm d
    if dist = 0 then
      if isExcluded p i j then
        -p.ke * (p.charges i * p.charges j) * (2 * p.alpha / Real.sqrt Real.pi)
      else
        0
    else
      p.ke * (exceptionQProd p i j - (p.charges i * p.charges j) * erfReal (p.alpha * dist)) / dist

noncomputable def ewaldExclusionPairForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : Vec3 ℝ :=
  if i = j || !(isException p i j) then
    0
  else
    let d := ewaldExclusionDisp p r i j
    let dist := Vec3.norm d
    if dist = 0 then
      0
    else
      (p.ke * (-exceptionQProd p i j + (p.charges i * p.charges j) *
        (erfReal (p.alpha * dist) -
          (2 * p.alpha / Real.sqrt Real.pi) * dist * Real.exp (-((p.alpha * dist) ^ 2)))) /
        (dist * Vec3.normSq d)) • d

noncomputable def ewaldExclusionEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ewaldExclusionPairEnergy p r i j

noncomputable def ewaldExclusionForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  ∑ j : Fin N, ewaldExclusionPairForce p r i j

noncomputable def ewaldDipoleMoment {N : ℕ} (q : Fin N → ℝ) (r : Fin N → Vec3 ℝ) : Vec3 ℝ :=
  ∑ j : Fin N, q j • r j

noncomputable def ewaldDipoleEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  if p.includeDipole then
    p.ke * (2 * Real.pi / ((2 * p.epsilonSurf + 1) * PBC.Box.volume p.box)) *
      Vec3.normSq (ewaldDipoleMoment p.charges r)
  else
    0

noncomputable def ewaldDipoleForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  if p.includeDipole then
    (-p.ke * (4 * Real.pi / ((2 * p.epsilonSurf + 1) * PBC.Box.volume p.box)) * p.charges i) •
      ewaldDipoleMoment p.charges r
  else
    0

noncomputable def ewaldEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  ewaldRealEnergy p r + ewaldRecipEnergy p r + ewaldSelfEnergy p +
    ewaldBackgroundEnergy p + ewaldExclusionEnergy p r + ewaldDipoleEnergy p r

noncomputable def ewaldForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  ewaldRealForce p r i + ewaldRecipForce p r i +
    ewaldExclusionForce p r i + ewaldDipoleForce p r i

/-! ### Helper Lemmas: `minImage` Continuity & Local Affinity -/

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

private theorem hasGradientAt_norm_sub_left (a x : Vec3 ℝ) (hx : a ≠ x) :
    HasGradientAt (fun y => Vec3.norm (a - y)) (-(1 / Vec3.norm (a - x)) • (a - x)) x := by
  have hfn : (fun y => Vec3.norm (a - y)) = fun y => Vec3.norm (y - a) := by
    funext y; unfold Vec3.norm; rw [Vec3.normSq_sub_comm]
  rw [hfn]
  have h := hasGradientAt_norm_sub a x hx.symm
  convert h using 1
  have hnorm : Vec3.norm (x - a) = Vec3.norm (a - x) := by
    unfold Vec3.norm; rw [Vec3.normSq_sub_comm]
  rw [hnorm, show x - a = -(a - x) by abel, smul_neg, neg_smul]

private theorem abs_x_le_norm (v : Vec3 ℝ) : |v.x| ≤ ‖v‖ := by
  rw [← sq_le_sq₀ (abs_nonneg _) (norm_nonneg _), sq_abs, Vec3.norm_sq_eq_normSq]
  unfold Vec3.normSq Vec3.dot
  nlinarith [mul_self_nonneg v.y, mul_self_nonneg v.z]

private theorem abs_y_le_norm (v : Vec3 ℝ) : |v.y| ≤ ‖v‖ := by
  rw [← sq_le_sq₀ (abs_nonneg _) (norm_nonneg _), sq_abs, Vec3.norm_sq_eq_normSq]
  unfold Vec3.normSq Vec3.dot
  nlinarith [mul_self_nonneg v.x, mul_self_nonneg v.z]

private theorem abs_z_le_norm (v : Vec3 ℝ) : |v.z| ≤ ‖v‖ := by
  rw [← sq_le_sq₀ (abs_nonneg _) (norm_nonneg _), sq_abs, Vec3.norm_sq_eq_normSq]
  unfold Vec3.normSq Vec3.dot
  nlinarith [mul_self_nonneg v.x, mul_self_nonneg v.y]

private theorem continuous_vec3_x : Continuous (fun v : Vec3 ℝ => v.x) := by
  rw [Metric.continuous_iff]
  intro u ε hε
  refine ⟨ε, hε, fun v hv => ?_⟩
  rw [Real.dist_eq]
  rw [dist_eq_norm] at hv
  exact (show |v.x - u.x| = |(v - u).x| from rfl) ▸ (abs_x_le_norm (v - u)).trans_lt hv

private theorem continuous_vec3_y : Continuous (fun v : Vec3 ℝ => v.y) := by
  rw [Metric.continuous_iff]
  intro u ε hε
  refine ⟨ε, hε, fun v hv => ?_⟩
  rw [Real.dist_eq]
  rw [dist_eq_norm] at hv
  exact (show |v.y - u.y| = |(v - u).y| from rfl) ▸ (abs_y_le_norm (v - u)).trans_lt hv

private theorem continuous_vec3_z : Continuous (fun v : Vec3 ℝ => v.z) := by
  rw [Metric.continuous_iff]
  intro u ε hε
  refine ⟨ε, hε, fun v hv => ?_⟩
  rw [Real.dist_eq]
  rw [dist_eq_norm] at hv
  exact (show |v.z - u.z| = |(v - u).z| from rfl) ▸ (abs_z_le_norm (v - u)).trans_lt hv

private theorem symRound_eq_of_abs_sub_lt_half {u : ℝ} {k : ℤ} (h : |u - (k : ℝ)| < 1 / 2) :
    PBC.symRound u = k := by
  rw [abs_lt] at h
  unfold PBC.symRound
  split_ifs with hu
  · rw [Int.floor_eq_iff]
    constructor <;> linarith
  · have hk : 0 ≤ -k := by
      have hu' : u < 0 := lt_of_not_ge hu
      have hk_lt : (k : ℝ) < 1 / 2 := by linarith
      have hk_le : k ≤ 0 := by
        have hlt : (k : ℝ) < ((1 : ℤ) : ℝ) := by norm_num; linarith
        have : k < 1 := by exact_mod_cast hlt
        omega
      omega
    have hfl : ⌊-u + 1 / 2⌋ = -k := by
      rw [Int.floor_eq_iff]
      push_cast
      constructor <;> linarith
    rw [hfl]
    omega

private theorem abs_sub_symRound_le_abs_sub_int (z : ℝ) (m : ℤ) :
    |z - (PBC.symRound z : ℝ)| ≤ |z - (m : ℝ)| := by
  by_cases hm : m = PBC.symRound z
  · subst hm; exact le_rfl
  · have hhalf : |z - (PBC.symRound z : ℝ)| ≤ 1 / 2 := PBC.abs_sub_symRound z
    have hdiff_ne : m - PBC.symRound z ≠ 0 := sub_ne_zero.mpr hm
    have h1 : (1 : ℝ) ≤ |(m : ℝ) - (PBC.symRound z : ℝ)| := by
      have : (1 : ℤ) ≤ |m - PBC.symRound z| := Int.one_le_abs hdiff_ne
      exact_mod_cast this
    have htri : |(m : ℝ) - (PBC.symRound z : ℝ)| ≤ |z - (m : ℝ)| + |z - (PBC.symRound z : ℝ)| := by
      calc |(m : ℝ) - (PBC.symRound z : ℝ)|
          = |(z - (PBC.symRound z : ℝ)) - (z - (m : ℝ))| := by ring_nf
        _ ≤ |z - (PBC.symRound z : ℝ)| + |z - (m : ℝ)| := abs_sub _ _
        _ = |z - (m : ℝ)| + |z - (PBC.symRound z : ℝ)| := add_comm _ _
    linarith

private theorem abs_minImage1D_sub_le {L : ℝ} (hL : 0 < L) (x y : ℝ) :
    |(|PBC.minImage1D L y| - |PBC.minImage1D L x|)| ≤ |y - x| := by
  have h_le : ∀ a b : ℝ, |PBC.minImage1D L a| ≤ |a - b| + |PBC.minImage1D L b| := by
    intro a b
    have hNe : L ≠ 0 := ne_of_gt hL
    have ha : |PBC.minImage1D L a| = L * |a / L - (PBC.symRound (a / L) : ℝ)| := by
      unfold PBC.minImage1D
      rw [show a - L * (PBC.symRound (a / L) : ℝ) =
        L * (a / L - (PBC.symRound (a / L) : ℝ)) by field_simp]
      rw [abs_mul, abs_of_pos hL]
    have hmin := abs_sub_symRound_le_abs_sub_int (a / L) (PBC.symRound (b / L))
    have hmul : L * |a / L - (PBC.symRound (a / L) : ℝ)| ≤
        L * |a / L - (PBC.symRound (b / L) : ℝ)| :=
      mul_le_mul_of_nonneg_left hmin (le_of_lt hL)
    have hR : L * |a / L - (PBC.symRound (b / L) : ℝ)| =
        |a - L * (PBC.symRound (b / L) : ℝ)| := by
      rw [show L * |a / L - (PBC.symRound (b / L) : ℝ)| =
        |L| * |a / L - (PBC.symRound (b / L) : ℝ)| by rw [abs_of_pos hL], ← abs_mul]
      congr 1
      field_simp
    have htri : |a - L * (PBC.symRound (b / L) : ℝ)| ≤
        |a - b| + |b - L * (PBC.symRound (b / L) : ℝ)| := by
      calc |a - L * (PBC.symRound (b / L) : ℝ)|
          = |(a - b) + (b - L * (PBC.symRound (b / L) : ℝ))| := by ring_nf
        _ ≤ |a - b| + |b - L * (PBC.symRound (b / L) : ℝ)| := abs_add_le _ _
    rw [ha]
    exact hmul.trans (hR ▸ htri)
  rw [abs_sub_le_iff]
  constructor
  · have := h_le y x; linarith
  · have := h_le x y; rw [abs_sub_comm] at this; linarith

private theorem continuous_abs_minImage1D {L : ℝ} (hL : 0 < L) :
    Continuous (fun x => |PBC.minImage1D L x|) := by
  rw [Metric.continuous_iff]
  intro x ε hε
  refine ⟨ε, hε, fun y hy => ?_⟩
  rw [Real.dist_eq] at hy ⊢
  exact (abs_minImage1D_sub_le hL x y).trans_lt hy

private theorem continuous_norm_minImage (box : PBC.Box ℝ) (hbox : box.pos) (rj : Vec3 ℝ) :
    Continuous (fun ri => Vec3.norm (PBC.minImage box ri rj)) := by
  have hsq : (fun ri => Vec3.normSq (PBC.minImage box ri rj)) =
      fun ri => |PBC.minImage1D box.lx (rj.x - ri.x)| ^ 2 +
        |PBC.minImage1D box.ly (rj.y - ri.y)| ^ 2 +
        |PBC.minImage1D box.lz (rj.z - ri.z)| ^ 2 := by
    ext ri
    unfold Vec3.normSq Vec3.dot PBC.minImage PBC.minImageVec
    simp only [Vec3.sub_x, Vec3.sub_y, Vec3.sub_z, ← sq, sq_abs]
  have hx : Continuous (fun ri : Vec3 ℝ => |PBC.minImage1D box.lx (rj.x - ri.x)| ^ 2) :=
    ((continuous_abs_minImage1D hbox.1).comp (continuous_const.sub continuous_vec3_x)).pow 2
  have hy : Continuous (fun ri : Vec3 ℝ => |PBC.minImage1D box.ly (rj.y - ri.y)| ^ 2) :=
    ((continuous_abs_minImage1D hbox.2.1).comp (continuous_const.sub continuous_vec3_y)).pow 2
  have hz : Continuous (fun ri : Vec3 ℝ => |PBC.minImage1D box.lz (rj.z - ri.z)| ^ 2) :=
    ((continuous_abs_minImage1D hbox.2.2).comp (continuous_const.sub continuous_vec3_z)).pow 2
  have hcont_sq : Continuous (fun ri => Vec3.normSq (PBC.minImage box ri rj)) := by
    rw [hsq]
    exact (hx.add hy).add hz
  exact Real.continuous_sqrt.comp hcont_sq

private theorem minImage1D_eventuallyEq_of_lt {L : ℝ} (hL : 0 < L) (rjx x0 : ℝ)
    (hlt : |PBC.minImage1D L (rjx - x0)| < L / 2) :
    ∃ k : ℤ, ∀ᶠ x in nhds x0, PBC.minImage1D L (rjx - x) = (rjx - L * (k : ℝ)) - x := by
  let k : ℤ := PBC.symRound ((rjx - x0) / L)
  refine ⟨k, ?_⟩
  have hNe : L ≠ 0 := ne_of_gt hL
  have hlt_u : |(rjx - x0) / L - (k : ℝ)| < 1 / 2 := by
    have hfac : PBC.minImage1D L (rjx - x0) = L * ((rjx - x0) / L - (k : ℝ)) := by
      unfold PBC.minImage1D
      dsimp [k]
      field_simp
    rw [hfac, abs_mul, abs_of_pos hL] at hlt
    nlinarith
  have hcont : Continuous (fun x : ℝ => |(rjx - x) / L - (k : ℝ)|) :=
    (((continuous_const.sub continuous_id).div_const L).sub continuous_const).abs
  have hmem : {x : ℝ | |(rjx - x) / L - (k : ℝ)| < 1 / 2} ∈ nhds x0 :=
    (isOpen_lt hcont continuous_const).mem_nhds hlt_u
  filter_upwards [hmem] with x hx
  unfold PBC.minImage1D
  rw [symRound_eq_of_abs_sub_lt_half hx]
  ring

private theorem minImage_eventuallyEq_of_lt (box : PBC.Box ℝ) (hbox : box.pos) (ri0 rj : Vec3 ℝ)
    (hx : |(PBC.minImage box ri0 rj).x| < box.lx / 2)
    (hy : |(PBC.minImage box ri0 rj).y| < box.ly / 2)
    (hz : |(PBC.minImage box ri0 rj).z| < box.lz / 2) :
    ∃ a : Vec3 ℝ, a - ri0 = PBC.minImage box ri0 rj ∧
      ∀ᶠ ri in nhds ri0, PBC.minImage box ri rj = a - ri := by
  rcases minImage1D_eventuallyEq_of_lt hbox.1 rj.x ri0.x hx with ⟨kx, hfx⟩
  rcases minImage1D_eventuallyEq_of_lt hbox.2.1 rj.y ri0.y hy with ⟨ky, hfy⟩
  rcases minImage1D_eventuallyEq_of_lt hbox.2.2 rj.z ri0.z hz with ⟨kz, hfz⟩
  let a : Vec3 ℝ := ⟨rj.x - box.lx * (kx : ℝ), rj.y - box.ly * (ky : ℝ), rj.z - box.lz * (kz : ℝ)⟩
  have hpx : ∀ᶠ ri in nhds ri0, PBC.minImage1D box.lx (rj.x - ri.x) = a.x - ri.x :=
    continuous_vec3_x.continuousAt.eventually hfx
  have hpy : ∀ᶠ ri in nhds ri0, PBC.minImage1D box.ly (rj.y - ri.y) = a.y - ri.y :=
    continuous_vec3_y.continuousAt.eventually hfy
  have hpz : ∀ᶠ ri in nhds ri0, PBC.minImage1D box.lz (rj.z - ri.z) = a.z - ri.z :=
    continuous_vec3_z.continuousAt.eventually hfz
  have hev : ∀ᶠ ri in nhds ri0, PBC.minImage box ri rj = a - ri := by
    filter_upwards [hpx, hpy, hpz] with ri hx' hy' hz'
    ext <;> simp [PBC.minImage, PBC.minImageVec, hx', hy', hz']
  exact ⟨a, (Filter.Eventually.self_of_nhds hev).symm, hev⟩

/-! ### `M25-01`: Real-Space Gradient Theorem -/

theorem ewaldRealPairEnergy_symm {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ewaldRealPairEnergy p r i j = ewaldRealPairEnergy p r j i := by
  by_cases hij : i = j
  · subst hij; rfl
  · simp only [ewaldRealPairEnergy, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [isException_symm]
    by_cases hexc : isException p j i = true
    · simp [hexc]
    · have hexc_f : isException p j i = false := Bool.eq_false_iff.mpr hexc
      have hnorm : Vec3.norm (PBC.minImage p.box (r i) (r j)) =
          Vec3.norm (PBC.minImage p.box (r j) (r i)) := by
        rw [PBC.minImage_neg p.box (r j) (r i)]
        unfold Vec3.norm
        rw [Vec3.normSq_neg]
      by_cases hrc : Vec3.norm (PBC.minImage p.box (r i) (r j)) < p.rc
      · have hrc' : Vec3.norm (PBC.minImage p.box (r j) (r i)) < p.rc := hnorm ▸ hrc
        simp only [hexc_f, Bool.false_eq_true, ↓reduceIte]
        simp only [hrc', ↓reduceIte, hnorm, mul_comm]
      · have hrc' : ¬(Vec3.norm (PBC.minImage p.box (r j) (r i)) < p.rc) := hnorm ▸ hrc
        simp only [hexc_f, Bool.false_eq_true, ↓reduceIte, hrc', hrc]

theorem ewaldRealPairForce_symm_neg {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ewaldRealPairForce p r j i = -ewaldRealPairForce p r i j := by
  by_cases hij : i = j
  · subst hij; simp [ewaldRealPairForce]
  · simp only [ewaldRealPairForce, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [isException_symm]
    by_cases hexc : isException p i j = true
    · simp [hexc]
    · have hexc_f : isException p i j = false := Bool.eq_false_iff.mpr hexc
      have hneg : PBC.minImage p.box (r j) (r i) = -PBC.minImage p.box (r i) (r j) :=
        PBC.minImage_neg p.box (r i) (r j)
      have hnorm : Vec3.norm (PBC.minImage p.box (r j) (r i)) =
          Vec3.norm (PBC.minImage p.box (r i) (r j)) := by
        rw [hneg]; unfold Vec3.norm; rw [Vec3.normSq_neg]
      by_cases hrc : Vec3.norm (PBC.minImage p.box (r i) (r j)) < p.rc
      · have hrc' : Vec3.norm (PBC.minImage p.box (r j) (r i)) < p.rc := hnorm ▸ hrc
        simp only [hexc_f, Bool.false_eq_true, ↓reduceIte, hrc', hrc]
        rw [hnorm, hneg, mul_comm (p.charges j) (p.charges i), smul_neg]
      · have hrc' : ¬(Vec3.norm (PBC.minImage p.box (r j) (r i)) < p.rc) := hnorm ▸ hrc
        simp [hexc_f, hrc', hrc]

private theorem ewaldRealEnergy_update {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (k : Fin N) :
    ∃ C : ℝ, ∀ rk : Vec3 ℝ,
      ewaldRealEnergy p (Function.update r k rk) =
        (∑ j ∈ Finset.univ.erase k,
          ewaldRealPairEnergy p (Function.update r k rk) k j) + C := by
  let C : ℝ := (1 / 2 : ℝ) *
    ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r i j
  refine ⟨C, fun rk => ?_⟩
  let r' := Function.update r k rk
  have hr'_ne : ∀ {j : Fin N}, j ≠ k → r' j = r j := fun hj => Function.update_of_ne hj rk r
  have hrow : ∑ j : Fin N, ewaldRealPairEnergy p r' k j =
      ∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r' k j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have hk : ewaldRealPairEnergy p r' k k = 0 := by simp [ewaldRealPairEnergy]
    rw [hk, zero_add]
  have hother : ∀ i ∈ Finset.univ.erase k,
      ∑ j : Fin N, ewaldRealPairEnergy p r' i j =
        ewaldRealPairEnergy p r' k i +
        ∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r i j := by
    intro i hi
    have hik : i ≠ k := Finset.ne_of_mem_erase hi
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have h1 : ewaldRealPairEnergy p r' i k = ewaldRealPairEnergy p r' k i :=
      ewaldRealPairEnergy_symm p r' i k
    have h2 : ∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r' i j =
        ∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r i j := by
      refine Finset.sum_congr rfl fun j hj => ?_
      have hjk : j ≠ k := Finset.ne_of_mem_erase hj
      unfold ewaldRealPairEnergy
      rw [hr'_ne hik, hr'_ne hjk]
    rw [h1, h2]
  have hsum : ∑ i : Fin N, ∑ j : Fin N, ewaldRealPairEnergy p r' i j =
      2 * (∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r' k j) +
      ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r i j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hrow]
    have hsum_other : ∑ i ∈ Finset.univ.erase k, ∑ j : Fin N, ewaldRealPairEnergy p r' i j =
        (∑ i ∈ Finset.univ.erase k, ewaldRealPairEnergy p r' k i) +
        ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r i j := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl hother
    rw [hsum_other]
    ring
  unfold ewaldRealEnergy
  change (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ewaldRealPairEnergy p r' i j =
    (∑ j ∈ Finset.univ.erase k, ewaldRealPairEnergy p r' k j) + C
  rw [hsum]
  dsimp [C]
  ring

private theorem hasDerivAt_ewaldRealScalar (ke alpha qProd t : ℝ) (ht : t ≠ 0) :
    HasDerivAt (ewaldRealScalar ke alpha qProd)
      (-(ke * qProd * (erfcReal (alpha * t) / t +
        (2 * alpha / Real.sqrt Real.pi) * Real.exp (-((alpha * t) ^ 2))) / t)) t := by
  have herfc : HasDerivAt (fun s => erfcReal (alpha * s))
      (-((2 / Real.sqrt Real.pi) * Real.exp (-((alpha * t) ^ 2))) * alpha) t := by
    have hlin : HasDerivAt (fun s : ℝ => alpha * s) alpha t := by
      simpa using (hasDerivAt_id t).const_mul alpha
    exact (hasDerivAt_erfcReal (alpha * t)).comp t hlin
  have hinv : HasDerivAt (fun s : ℝ => s⁻¹) (-(t ^ 2)⁻¹) t := hasDerivAt_inv ht
  have hmul := (herfc.mul hinv).const_mul (ke * qProd)
  have hmul' : HasDerivAt (ewaldRealScalar ke alpha qProd)
      (ke * qProd * (-((2 / Real.sqrt Real.pi) * Real.exp (-((alpha * t) ^ 2))) * alpha * t⁻¹ +
        erfcReal (alpha * t) * -(t ^ 2)⁻¹)) t := by
    convert hmul using 1
    funext s; unfold ewaldRealScalar; simp [Pi.mul_apply]; ring
  convert hmul' using 1
  field_simp
  ring

/-- **M25-01**: Analytical real-space Ewald force equals `-∇_{r_i} U_real(r)` away from `0` and `rc`. -/
theorem ewaldRealForce_eq_neg_grad {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hbox : p.box.pos) (hrc_pos : 0 < p.rc)
    (hrc_half : p.rc ≤ p.box.lx / 2 ∧ p.rc ≤ p.box.ly / 2 ∧ p.rc ≤ p.box.lz / 2)
    (hr : ∀ i j, i ≠ j → isException p i j = false →
      Vec3.norm (PBC.minImage p.box (r i) (r j)) ≠ 0 ∧
      Vec3.norm (PBC.minImage p.box (r i) (r j)) ≠ p.rc)
    (i : Fin N) :
    HasGradientAt (fun ri => ewaldRealEnergy p (Function.update r i ri))
      (-ewaldRealForce p r i) (r i) := by
  have _ := hrc_pos
  rcases ewaldRealEnergy_update p r i with ⟨C, hupd⟩
  have hfun : (fun ri => ewaldRealEnergy p (Function.update r i ri)) =
      fun ri => (∑ j ∈ Finset.univ.erase i,
        ewaldRealPairEnergy p (Function.update r i ri) i j) + C :=
    funext hupd
  rw [hfun]
  have hsum : HasGradientAt
      (fun ri => ∑ j ∈ Finset.univ.erase i, ewaldRealPairEnergy p (Function.update r i ri) i j)
      (∑ j ∈ Finset.univ.erase i, -ewaldRealPairForce p r i j) (r i) := by
    refine Vec3.hasGradientAt_sum fun j hj => ?_
    have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    have hji : j ≠ i := hij.symm
    by_cases hexc : isException p i j = true
    · have hzero : (fun ri => ewaldRealPairEnergy p (Function.update r i ri) i j) =
          fun _ => (0 : ℝ) := by
        funext ri; simp [ewaldRealPairEnergy, hexc]
      have hfzero : -ewaldRealPairForce p r i j = 0 := by
        simp [ewaldRealPairForce, hexc]
      rw [hzero, hfzero]
      exact hasGradientAt_const' 0 (r i)
    · have hexc_f : isException p i j = false := Bool.eq_false_iff.mpr hexc
      rcases hr i j hij hexc_f with ⟨hdist_ne0, hdist_nerc⟩
      let d0 := PBC.minImage p.box (r i) (r j)
      let dist0 := Vec3.norm d0
      have hcont_dist : Continuous (fun ri => Vec3.norm (PBC.minImage p.box ri (r j))) :=
        continuous_norm_minImage p.box hbox (r j)
      rcases lt_or_gt_of_ne hdist_nerc with hlt | hgt
      · have hx0 : |d0.x| < p.box.lx / 2 :=
          lt_of_le_of_lt ((Vec3.norm_eq_norm d0) ▸ abs_x_le_norm d0) (lt_of_lt_of_le hlt hrc_half.1)
        have hy0 : |d0.y| < p.box.ly / 2 :=
          lt_of_le_of_lt ((Vec3.norm_eq_norm d0) ▸ abs_y_le_norm d0) (lt_of_lt_of_le hlt hrc_half.2.1)
        have hz0 : |d0.z| < p.box.lz / 2 :=
          lt_of_le_of_lt ((Vec3.norm_eq_norm d0) ▸ abs_z_le_norm d0) (lt_of_lt_of_le hlt hrc_half.2.2)
        rcases minImage_eventuallyEq_of_lt p.box hbox (r i) (r j) hx0 hy0 hz0 with ⟨a, ha, hev⟩
        have hlt_nhds : ∀ᶠ ri in nhds (r i), Vec3.norm (PBC.minImage p.box ri (r j)) < p.rc :=
          (isOpen_lt hcont_dist continuous_const).mem_nhds hlt
        have hev_en : (fun ri => ewaldRealPairEnergy p (Function.update r i ri) i j) =ᶠ[nhds (r i)]
            fun ri => ewaldRealScalar p.ke p.alpha (p.charges i * p.charges j) (Vec3.norm (a - ri)) := by
          filter_upwards [hev, hlt_nhds] with ri hmi hrc_ri
          unfold ewaldRealPairEnergy
          simp [hij, hexc_f, Function.update_self, Function.update_of_ne hji, hmi,
            show Vec3.norm (a - ri) < p.rc from hmi ▸ hrc_ri]
        have hane : a ≠ r i := by
          intro h
          apply hdist_ne0
          rw [← ha, h, sub_self]
          simp [Vec3.norm, Vec3.normSq, Vec3.dot]
        have hnorm_grad := hasGradientAt_norm_sub_left a (r i) hane
        have hscal := hasDerivAt_ewaldRealScalar p.ke p.alpha (p.charges i * p.charges j)
          (Vec3.norm (a - r i)) (by rw [ha]; exact hdist_ne0)
        have hcomp := Vec3.hasGradientAt_comp_real (f := fun ri => Vec3.norm (a - ri)) hscal hnorm_grad
        have hgrad_match : -ewaldRealPairForce p r i j =
            (-(p.ke * (p.charges i * p.charges j) *
              (erfcReal (p.alpha * Vec3.norm (a - r i)) / Vec3.norm (a - r i) +
                (2 * p.alpha / Real.sqrt Real.pi) * Real.exp (-((p.alpha * Vec3.norm (a - r i)) ^ 2))) /
              Vec3.norm (a - r i))) • (-(1 / Vec3.norm (a - r i)) • (a - r i)) := by
          unfold ewaldRealPairForce ewaldRealForceScalar
          simp only [hij, hexc_f, decide_false, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
          change -(if Vec3.norm d0 < p.rc then (-ewaldRealForceScalar p.ke p.alpha (p.charges i * p.charges j) (Vec3.norm d0)) • d0 else 0) = _
          simp only [show Vec3.norm d0 < p.rc from hlt, ↓reduceIte]
          dsimp only [d0, ewaldRealForceScalar]
          rw [← ha, neg_smul, neg_neg, smul_smul]
          congr 1
          have hnz : Vec3.norm (a - r i) ≠ 0 := by rw [ha]; exact hdist_ne0
          field_simp
        rw [hgrad_match]
        exact hcomp.congr_of_eventuallyEq hev_en
      · have hgt_nhds : ∀ᶠ ri in nhds (r i), p.rc < Vec3.norm (PBC.minImage p.box ri (r j)) :=
          (isOpen_lt continuous_const hcont_dist).mem_nhds hgt
        have hev_zero : (fun ri => ewaldRealPairEnergy p (Function.update r i ri) i j) =ᶠ[nhds (r i)]
            fun _ => (0 : ℝ) := by
          filter_upwards [hgt_nhds] with ri hrc_ri
          unfold ewaldRealPairEnergy
          simp [hij, hexc_f, Function.update_self, Function.update_of_ne hji, not_lt.mpr (le_of_lt hrc_ri)]
        have hfzero : -ewaldRealPairForce p r i j = 0 := by
          unfold ewaldRealPairForce
          simp [hij, hexc_f, not_lt.mpr (le_of_lt hgt)]
        rw [hfzero]
        exact (hasGradientAt_const' 0 (r i)).congr_of_eventuallyEq hev_zero
  have hadd : HasGradientAt
      (fun ri => (∑ j ∈ Finset.univ.erase i,
        ewaldRealPairEnergy p (Function.update r i ri) i j) + C)
      (∑ j ∈ Finset.univ.erase i, -ewaldRealPairForce p r i j) (r i) := by
    simpa [sub_neg_eq_add] using Vec3.hasGradientAt_sub_const (-C) hsum
  have hforce : ∑ j ∈ Finset.univ.erase i, -ewaldRealPairForce p r i j = -ewaldRealForce p r i := by
    rw [Finset.sum_neg_distrib]
    congr 1
    unfold ewaldRealForce
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    have hdiag : ewaldRealPairForce p r i i = 0 := by simp [ewaldRealPairForce]
    rw [hdiag, zero_add]
  rwa [hforce] at hadd

/-! ### `M25-02`: Reciprocal-Space Gradient Theorem -/

private theorem hasGradientAt_list_sum {ι : Type*} {E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E] [CompleteSpace E]
    (l : List ι) (f : ι → E → ℝ) (f' : ι → E) (x : E)
    (hf : ∀ a ∈ l, HasGradientAt (f a) (f' a) x) :
    HasGradientAt (fun y => (l.map (fun a => f a y)).sum) ((l.map f').sum) x := by
  induction l with
  | nil => simpa using hasGradientAt_const' 0 x
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Vec3.hasGradientAt_add
      (hf a (List.mem_cons_self))
      (ih fun b hb => hf b (List.mem_cons_of_mem a hb))

private theorem hasGradientAt_ewaldRecipTerm {N : ℕ} (p : EwaldParams N ℝ) (n : ℤ × ℤ × ℤ)
    (r : Fin N → Vec3 ℝ) (i : Fin N) :
    HasGradientAt (fun ri => ewaldRecipTermEnergy p n (Function.update r i ri))
      (-ewaldRecipTermForce p n r i) (r i) := by
  let k := recipKVec p.box n
  let C_rest : ℝ := ∑ j ∈ Finset.univ.erase i, p.charges j * Real.cos (Vec3.dot k (r j))
  let S_rest : ℝ := ∑ j ∈ Finset.univ.erase i, p.charges j * Real.sin (Vec3.dot k (r j))
  have hC_eq : (fun ri => recipCosSum p.charges k (Function.update r i ri)) =
      fun ri => p.charges i * Real.cos (Vec3.dot k ri) + C_rest := by
    funext ri
    unfold recipCosSum
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), Function.update_self]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
  have hS_eq : (fun ri => recipSinSum p.charges k (Function.update r i ri)) =
      fun ri => p.charges i * Real.sin (Vec3.dot k ri) + S_rest := by
    funext ri
    unfold recipSinSum
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), Function.update_self]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
  have hdot : HasGradientAt (fun ri => Vec3.dot k ri) k (r i) := Vec3.hasGradientAt_dot_right k (r i)
  have hcos : HasGradientAt (fun ri => Real.cos (Vec3.dot k ri))
      ((-Real.sin (Vec3.dot k (r i))) • k) (r i) :=
    Vec3.hasGradientAt_comp_real (Real.hasDerivAt_cos (Vec3.dot k (r i))) hdot
  have hsin : HasGradientAt (fun ri => Real.sin (Vec3.dot k ri))
      ((Real.cos (Vec3.dot k (r i))) • k) (r i) :=
    Vec3.hasGradientAt_comp_real (Real.hasDerivAt_sin (Vec3.dot k (r i))) hdot
  have hC : HasGradientAt (fun ri => recipCosSum p.charges k (Function.update r i ri))
      ((p.charges i * (-Real.sin (Vec3.dot k (r i)))) • k) (r i) := by
    rw [hC_eq]
    have h1 := Vec3.hasGradientAt_sub_const (-C_rest) (Vec3.hasGradientAt_const_smul (p.charges i) hcos)
    have hfn : (fun ri => p.charges i * Real.cos (Vec3.dot k ri) - -C_rest) =
        fun ri => p.charges i * Real.cos (Vec3.dot k ri) + C_rest := by
      funext ri; ring
    rw [hfn] at h1
    convert h1 using 1
    rw [smul_smul]
  have hS : HasGradientAt (fun ri => recipSinSum p.charges k (Function.update r i ri))
      ((p.charges i * Real.cos (Vec3.dot k (r i))) • k) (r i) := by
    rw [hS_eq]
    have h1 := Vec3.hasGradientAt_sub_const (-S_rest) (Vec3.hasGradientAt_const_smul (p.charges i) hsin)
    have hfn : (fun ri => p.charges i * Real.sin (Vec3.dot k ri) - -S_rest) =
        fun ri => p.charges i * Real.sin (Vec3.dot k ri) + S_rest := by
      funext ri; ring
    rw [hfn] at h1
    convert h1 using 1
    rw [smul_smul]
  have hC2 : HasGradientAt (fun ri => recipCosSum p.charges k (Function.update r i ri) ^ 2)
      ((2 * recipCosSum p.charges k r * (p.charges i * (-Real.sin (Vec3.dot k (r i))))) • k) (r i) := by
    have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * recipCosSum p.charges k r)
        (recipCosSum p.charges k (Function.update r i (r i))) := by
      rw [Function.update_eq_self]
      simpa using hasDerivAt_pow 2 (recipCosSum p.charges k r)
    have h1 := Vec3.hasGradientAt_comp_real
      (f := fun ri => recipCosSum p.charges k (Function.update r i ri)) hp hC
    convert h1 using 1
    rw [smul_smul]
  have hS2 : HasGradientAt (fun ri => recipSinSum p.charges k (Function.update r i ri) ^ 2)
      ((2 * recipSinSum p.charges k r * (p.charges i * Real.cos (Vec3.dot k (r i)))) • k) (r i) := by
    have hp : HasDerivAt (fun t : ℝ => t ^ 2) (2 * recipSinSum p.charges k r)
        (recipSinSum p.charges k (Function.update r i (r i))) := by
      rw [Function.update_eq_self]
      simpa using hasDerivAt_pow 2 (recipSinSum p.charges k r)
    have h1 := Vec3.hasGradientAt_comp_real
      (f := fun ri => recipSinSum p.charges k (Function.update r i ri)) hp hS
    convert h1 using 1
    rw [smul_smul]
  have hsum2 := Vec3.hasGradientAt_const_smul (p.ke * recipWeight p.box p.alpha n)
    (Vec3.hasGradientAt_add hC2 hS2)
  have hfn : (fun ri => ewaldRecipTermEnergy p n (Function.update r i ri)) =
      fun ri => p.ke * recipWeight p.box p.alpha n *
        (recipCosSum p.charges k (Function.update r i ri) ^ 2 +
         recipSinSum p.charges k (Function.update r i ri) ^ 2) := rfl
  rw [hfn]
  convert hsum2 using 1
  unfold ewaldRecipTermForce
  dsimp only [k]
  rw [← add_smul, smul_smul, ← neg_smul]
  congr 1
  ring

/-- **M25-02**: Analytical reciprocal-space Ewald force equals `-∇_{r_i} U_recip(r)`. -/
theorem ewaldRecipForce_eq_neg_grad {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) :
    HasGradientAt (fun ri => ewaldRecipEnergy p (Function.update r i ri))
      (-ewaldRecipForce p r i) (r i) := by
  have h := hasGradientAt_list_sum p.kVecs
    (fun n ri => ewaldRecipTermEnergy p n (Function.update r i ri))
    (fun n => -ewaldRecipTermForce p n r i)
    (r i)
    (fun n _ => hasGradientAt_ewaldRecipTerm p n r i)
  unfold ewaldRecipEnergy ewaldRecipForce
  convert h using 1
  clear h
  induction p.kVecs with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, neg_add, ih]

/-! ### `M25-03`: Exclusion & 1–4 Force Gradient Theorem (Including `r = 0` Limit) -/

theorem ewaldExclusionPairEnergy_symm {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ewaldExclusionPairEnergy p r i j = ewaldExclusionPairEnergy p r j i := by
  by_cases hij : i = j
  · subst hij; rfl
  · simp only [ewaldExclusionPairEnergy, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [isException_symm]
    by_cases hexc : isException p j i = true
    · have hdisp : ewaldExclusionDisp p r j i = -ewaldExclusionDisp p r i j := by
        unfold ewaldExclusionDisp
        split_ifs
        · exact PBC.minImage_neg p.box (r i) (r j)
        · abel
      have hnorm : Vec3.norm (ewaldExclusionDisp p r j i) =
          Vec3.norm (ewaldExclusionDisp p r i j) := by
        rw [hdisp]; unfold Vec3.norm; rw [Vec3.normSq_neg]
      by_cases hz : Vec3.norm (ewaldExclusionDisp p r i j) = 0
      · have hz' : Vec3.norm (ewaldExclusionDisp p r j i) = 0 := hnorm.trans hz
        simp [hexc, hz, hz', isExcluded_symm, mul_comm]
      · have hz' : Vec3.norm (ewaldExclusionDisp p r j i) ≠ 0 := fun h => hz (hnorm.symm.trans h)
        simp only [hexc, ↓reduceIte, Bool.not_true, Bool.false_eq_true, hz, hnorm,
          exceptionQProd_symm, mul_comm]
    · have hexc_f : isException p j i = false := Bool.eq_false_iff.mpr hexc
      simp [hexc_f]

theorem ewaldExclusionPairForce_symm_neg {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ewaldExclusionPairForce p r j i = -ewaldExclusionPairForce p r i j := by
  by_cases hij : i = j
  · subst hij; simp [ewaldExclusionPairForce]
  · simp only [ewaldExclusionPairForce, hij, Ne.symm hij, decide_false, Bool.false_or]
    rw [isException_symm]
    by_cases hexc : isException p i j = true
    · have hdisp : ewaldExclusionDisp p r j i = -ewaldExclusionDisp p r i j := by
        unfold ewaldExclusionDisp
        split_ifs
        · exact PBC.minImage_neg p.box (r i) (r j)
        · abel
      have hnorm : Vec3.norm (ewaldExclusionDisp p r j i) =
          Vec3.norm (ewaldExclusionDisp p r i j) := by
        rw [hdisp]; unfold Vec3.norm; rw [Vec3.normSq_neg]
      by_cases hz : Vec3.norm (ewaldExclusionDisp p r i j) = 0
      · have hz' : Vec3.norm (ewaldExclusionDisp p r j i) = 0 := hnorm.trans hz
        simp [hexc, hz, hz']
      · have hz' : Vec3.norm (ewaldExclusionDisp p r j i) ≠ 0 := fun h => hz (hnorm.symm.trans h)
        simp only [hexc, ↓reduceIte, Bool.not_true, Bool.false_eq_true, hz', hz]
        rw [hnorm, hdisp, Vec3.normSq_neg, exceptionQProd_symm, mul_comm (p.charges j) (p.charges i),
          smul_neg]
    · have hexc_f : isException p i j = false := Bool.eq_false_iff.mpr hexc
      simp [hexc_f]

private theorem ewaldExclusionEnergy_update {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (k : Fin N) :
    ∃ C : ℝ, ∀ rk : Vec3 ℝ,
      ewaldExclusionEnergy p (Function.update r k rk) =
        (∑ j ∈ Finset.univ.erase k,
          ewaldExclusionPairEnergy p (Function.update r k rk) k j) + C := by
  let C : ℝ := (1 / 2 : ℝ) *
    ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r i j
  refine ⟨C, fun rk => ?_⟩
  let r' := Function.update r k rk
  have hr'_ne : ∀ {j : Fin N}, j ≠ k → r' j = r j := fun hj => Function.update_of_ne hj rk r
  have hrow : ∑ j : Fin N, ewaldExclusionPairEnergy p r' k j =
      ∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r' k j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have hk : ewaldExclusionPairEnergy p r' k k = 0 := by simp [ewaldExclusionPairEnergy]
    rw [hk, zero_add]
  have hother : ∀ i ∈ Finset.univ.erase k,
      ∑ j : Fin N, ewaldExclusionPairEnergy p r' i j =
        ewaldExclusionPairEnergy p r' k i +
        ∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r i j := by
    intro i hi
    have hik : i ≠ k := Finset.ne_of_mem_erase hi
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    have h1 : ewaldExclusionPairEnergy p r' i k = ewaldExclusionPairEnergy p r' k i :=
      ewaldExclusionPairEnergy_symm p r' i k
    have h2 : ∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r' i j =
        ∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r i j := by
      refine Finset.sum_congr rfl fun j hj => ?_
      have hjk : j ≠ k := Finset.ne_of_mem_erase hj
      unfold ewaldExclusionPairEnergy ewaldExclusionDisp
      rw [hr'_ne hik, hr'_ne hjk]
    rw [h1, h2]
  have hsum : ∑ i : Fin N, ∑ j : Fin N, ewaldExclusionPairEnergy p r' i j =
      2 * (∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r' k j) +
      ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r i j := by
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k), hrow]
    have hsum_other : ∑ i ∈ Finset.univ.erase k, ∑ j : Fin N, ewaldExclusionPairEnergy p r' i j =
        (∑ i ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r' k i) +
        ∑ i ∈ Finset.univ.erase k, ∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r i j := by
      rw [← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl hother
    rw [hsum_other]
    ring
  unfold ewaldExclusionEnergy
  change (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ewaldExclusionPairEnergy p r' i j =
    (∑ j ∈ Finset.univ.erase k, ewaldExclusionPairEnergy p r' k j) + C
  rw [hsum]
  dsimp [C]
  ring

private theorem abs_erfReal_div_sub_limit (α r : ℝ) (hr : 0 < r) :
    |erfReal (α * r) / r - 2 * α / Real.sqrt Real.pi| ≤
      (2 / Real.sqrt Real.pi) * (|α| ^ 3) * (r ^ 2) := by
  have hr_ne : r ≠ 0 := ne_of_gt hr
  have hconst : (∫ _ in (0 : ℝ)..(α * r), (1 : ℝ)) = α * r := by
    simp [intervalIntegral.integral_const]
  have hint_exp : IntervalIntegrable (fun t : ℝ => Real.exp (-(t ^ 2))) MeasureTheory.volume 0 (α * r) :=
    (Real.continuous_exp.comp (continuous_pow 2).neg).intervalIntegrable 0 (α * r)
  have hint_one : IntervalIntegrable (fun _ : ℝ => (1 : ℝ)) MeasureTheory.volume 0 (α * r) :=
    continuous_const.intervalIntegrable 0 (α * r)
  have hdiff : erfReal (α * r) / r - 2 * α / Real.sqrt Real.pi =
      (2 / Real.sqrt Real.pi) * ((∫ t in (0 : ℝ)..(α * r), (Real.exp (-(t ^ 2)) - 1)) / r) := by
    unfold erfReal
    rw [intervalIntegral.integral_sub hint_exp hint_one, hconst]
    field_simp
  have hbound_integrand : ∀ t ∈ Set.uIoc (0 : ℝ) (α * r),
      ‖Real.exp (-(t ^ 2)) - 1‖ ≤ (α * r) ^ 2 := by
    intro t ht
    have ht_abs : |t| ≤ |α * r| := by
      rcases Set.mem_uIoc.mp ht with ⟨ht0, htb⟩ | ⟨htb, ht0⟩
      · rw [abs_of_pos ht0]; exact htb.trans (le_abs_self _)
      · rw [abs_of_nonpos ht0]; exact (neg_le_neg htb.le).trans (neg_le_abs _)
    have ht2 : t ^ 2 ≤ (α * r) ^ 2 := by
      rw [← sq_abs t, ← sq_abs (α * r)]
      exact sq_le_sq' (by linarith [abs_nonneg t]) ht_abs
    have h1 : 1 - t ^ 2 ≤ Real.exp (-(t ^ 2)) := by
      linarith [Real.add_one_le_exp (-(t ^ 2))]
    have h2 : Real.exp (-(t ^ 2)) ≤ 1 :=
      Real.exp_le_one_iff.mpr (neg_nonpos.mpr (sq_nonneg t))
    rw [Real.norm_eq_abs, abs_le]
    constructor <;> linarith
  have hint_norm : |∫ t in (0 : ℝ)..(α * r), (Real.exp (-(t ^ 2)) - 1)| ≤
      (α * r) ^ 2 * |α * r - 0| := by
    simpa [Real.norm_eq_abs] using
      intervalIntegral.norm_integral_le_of_norm_le_const hbound_integrand
  have h2pi_nonneg : 0 ≤ 2 / Real.sqrt Real.pi :=
    div_nonneg (by norm_num) (Real.sqrt_nonneg _)
  rw [hdiff, abs_mul, abs_of_nonneg h2pi_nonneg, abs_div, abs_of_pos hr]
  have h1 : |∫ t in (0 : ℝ)..(α * r), (Real.exp (-(t ^ 2)) - 1)| / r ≤
      ((α * r) ^ 2 * |α * r - 0|) / r :=
    div_le_div_of_nonneg_right hint_norm (le_of_lt hr)
  have h2 : ((α * r) ^ 2 * |α * r - 0|) / r = |α| ^ 3 * r ^ 2 := by
    rw [sub_zero, abs_mul, abs_of_pos hr, show (α * r) ^ 2 = |α| ^ 2 * r ^ 2 by
      rw [mul_pow, sq_abs]]
    field_simp
  rw [h2] at h1
  calc (2 / Real.sqrt Real.pi) * (|∫ t in (0 : ℝ)..(α * r), (Real.exp (-(t ^ 2)) - 1)| / r)
      ≤ (2 / Real.sqrt Real.pi) * (|α| ^ 3 * r ^ 2) :=
        mul_le_mul_of_nonneg_left h1 h2pi_nonneg
    _ = (2 / Real.sqrt Real.pi) * (|α| ^ 3) * (r ^ 2) := by ring

private theorem hasDerivAt_ewaldExclusionScalar (ke qp qProd alpha t : ℝ) (ht : t ≠ 0) :
    HasDerivAt (fun s => ke * (qp - qProd * erfReal (alpha * s)) / s)
      (ke * (-qp + qProd * (erfReal (alpha * t) -
        (2 * alpha / Real.sqrt Real.pi) * t * Real.exp (-((alpha * t) ^ 2)))) / (t * t)) t := by
  have herf : HasDerivAt (fun s => erfReal (alpha * s))
      ((2 / Real.sqrt Real.pi) * Real.exp (-((alpha * t) ^ 2)) * alpha) t := by
    have hlin : HasDerivAt (fun s : ℝ => alpha * s) alpha t := by
      simpa using (hasDerivAt_id t).const_mul alpha
    exact (hasDerivAt_erfReal (alpha * t)).comp t hlin
  have hnum : HasDerivAt (fun s => qp - qProd * erfReal (alpha * s))
      (-(qProd * ((2 / Real.sqrt Real.pi) * Real.exp (-((alpha * t) ^ 2)) * alpha))) t :=
    (herf.const_mul qProd).const_sub qp
  have hinv : HasDerivAt (fun s : ℝ => s⁻¹) (-(t ^ 2)⁻¹) t := hasDerivAt_inv ht
  have hmul := (hnum.mul hinv).const_mul ke
  have hfn : (fun s : ℝ => ke * ((fun s => qp - qProd * erfReal (alpha * s)) s * (fun s => s⁻¹) s)) =
      fun s => ke * (qp - qProd * erfReal (alpha * s)) / s := by
    funext s; ring
  have hmul' : HasDerivAt (fun s => ke * (qp - qProd * erfReal (alpha * s)) / s)
      (ke * (-(qProd * ((2 / Real.sqrt Real.pi) * Real.exp (-((alpha * t) ^ 2)) * alpha)) * t⁻¹ +
        (qp - qProd * erfReal (alpha * t)) * -(t ^ 2)⁻¹)) t := by
    convert hmul using 1
    funext s; simp [Pi.mul_apply]; ring
  convert hmul' using 1
  field_simp
  ring

private theorem hasGradientAt_ewaldExclusion_zero (ke qProd alpha : ℝ) (a : Vec3 ℝ) :
    HasGradientAt
      (fun ri =>
        let dist := Vec3.norm (a - ri)
        if dist = 0 then -ke * qProd * (2 * alpha / Real.sqrt Real.pi)
        else ke * (0 - qProd * erfReal (alpha * dist)) / dist)
      0 a := by
  rw [hasGradientAt_iff_tendsto]
  let C : ℝ := |ke * qProd| * (2 / Real.sqrt Real.pi) * |alpha| ^ 3
  have hle : ∀ ri : Vec3 ℝ,
      ‖ri - a‖⁻¹ *
        ‖(if Vec3.norm (a - ri) = 0 then -ke * qProd * (2 * alpha / Real.sqrt Real.pi)
          else ke * (0 - qProd * erfReal (alpha * Vec3.norm (a - ri))) / Vec3.norm (a - ri)) -
         (-ke * qProd * (2 * alpha / Real.sqrt Real.pi)) - inner ℝ (0 : Vec3 ℝ) (ri - a)‖ ≤
        C * ‖ri - a‖ := by
    intro ri
    rw [inner_zero_left, sub_zero, Real.norm_eq_abs]
    have hnorm_eq : Vec3.norm (a - ri) = ‖ri - a‖ := by
      rw [Vec3.norm_eq_norm]
      unfold Vec3.norm
      rw [Vec3.normSq_sub_comm]
    by_cases hri : ri = a
    · subst hri
      simp [Vec3.norm, Vec3.normSq, Vec3.dot]
    · have hpos : 0 < Vec3.norm (a - ri) := by
        rw [hnorm_eq, norm_pos_iff, sub_ne_zero]
        exact hri
      have hne : Vec3.norm (a - ri) ≠ 0 := ne_of_gt hpos
      simp only [hne, ↓reduceIte]
      have hdiff : ke * (0 - qProd * erfReal (alpha * Vec3.norm (a - ri))) / Vec3.norm (a - ri) -
          (-ke * qProd * (2 * alpha / Real.sqrt Real.pi)) =
          -(ke * qProd) * (erfReal (alpha * Vec3.norm (a - ri)) / Vec3.norm (a - ri) -
            2 * alpha / Real.sqrt Real.pi) := by ring
      rw [hdiff, abs_mul, abs_neg]
      have hbd := abs_erfReal_div_sub_limit alpha (Vec3.norm (a - ri)) hpos
      have hmul_bd : |ke * qProd| * |erfReal (alpha * Vec3.norm (a - ri)) / Vec3.norm (a - ri) -
            2 * alpha / Real.sqrt Real.pi| ≤
          |ke * qProd| * ((2 / Real.sqrt Real.pi) * (|alpha| ^ 3) * (Vec3.norm (a - ri) ^ 2)) :=
        mul_le_mul_of_nonneg_left hbd (abs_nonneg _)
      have hinv_nonneg : 0 ≤ ‖ri - a‖⁻¹ := inv_nonneg.mpr (norm_nonneg _)
      calc ‖ri - a‖⁻¹ * (|ke * qProd| * |erfReal (alpha * Vec3.norm (a - ri)) / Vec3.norm (a - ri) -
              2 * alpha / Real.sqrt Real.pi|)
          ≤ ‖ri - a‖⁻¹ * (|ke * qProd| * ((2 / Real.sqrt Real.pi) * (|alpha| ^ 3) *
              (Vec3.norm (a - ri) ^ 2))) :=
            mul_le_mul_of_nonneg_left hmul_bd hinv_nonneg
        _ = C * ‖ri - a‖ := by
            rw [hnorm_eq]
            dsimp [C]
            have hnz : ‖ri - a‖ ≠ 0 := norm_ne_zero_iff.mpr (sub_ne_zero.mpr hri)
            field_simp
  have hnonneg : ∀ ri : Vec3 ℝ,
      0 ≤ ‖ri - a‖⁻¹ *
        ‖(if Vec3.norm (a - ri) = 0 then -ke * qProd * (2 * alpha / Real.sqrt Real.pi)
          else ke * (0 - qProd * erfReal (alpha * Vec3.norm (a - ri))) / Vec3.norm (a - ri)) -
         (-ke * qProd * (2 * alpha / Real.sqrt Real.pi)) - inner ℝ (0 : Vec3 ℝ) (ri - a)‖ :=
    fun ri => mul_nonneg (inv_nonneg.mpr (norm_nonneg _)) (norm_nonneg _)
  have htend : Filter.Tendsto (fun ri : Vec3 ℝ => C * ‖ri - a‖) (nhds a) (nhds 0) := by
    have h0 : Filter.Tendsto (fun ri : Vec3 ℝ => C * ‖ri - a‖) (nhds a) (nhds (C * ‖a - a‖)) :=
      continuous_const.mul (continuous_id.sub continuous_const).norm |>.continuousAt
    simpa using h0
  change Filter.Tendsto
    (fun ri : Vec3 ℝ =>
      ‖ri - a‖⁻¹ *
        ‖(if Vec3.norm (a - ri) = 0 then -ke * qProd * (2 * alpha / Real.sqrt Real.pi)
          else ke * (0 - qProd * erfReal (alpha * Vec3.norm (a - ri))) / Vec3.norm (a - ri)) -
         (if Vec3.norm (a - a) = 0 then -ke * qProd * (2 * alpha / Real.sqrt Real.pi)
          else ke * (0 - qProd * erfReal (alpha * Vec3.norm (a - a))) / Vec3.norm (a - a)) -
         inner ℝ (0 : Vec3 ℝ) (ri - a)‖)
    (nhds a) (nhds 0)
  have h_eq : (if Vec3.norm (a - a) = 0 then -ke * qProd * (2 * alpha / Real.sqrt Real.pi)
      else ke * (0 - qProd * erfReal (alpha * Vec3.norm (a - a))) / Vec3.norm (a - a)) =
      -ke * qProd * (2 * alpha / Real.sqrt Real.pi) := by
    simp [Vec3.norm, Vec3.normSq, Vec3.dot]
  simp only [h_eq]
  exact tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds htend hnonneg hle

/-- **M25-03**: Analytical exclusion / 1–4 force equals `-∇_{r_i} U_exc(r)`. -/
theorem ewaldExclusionForce_eq_neg_grad {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hbox : p.excPbc = true → p.box.pos)
    (hseam : p.excPbc = true → ∀ i j, i ≠ j → isException p i j = true →
      |(PBC.minImage p.box (r i) (r j)).x| < p.box.lx / 2 ∧
      |(PBC.minImage p.box (r i) (r j)).y| < p.box.ly / 2 ∧
      |(PBC.minImage p.box (r i) (r j)).z| < p.box.lz / 2)
    (h14 : ∀ i j, i ≠ j → isExcluded p i j = false → isPair14 p i j = true →
      ewaldExclusionDisp p r i j ≠ 0)
    (i : Fin N) :
    HasGradientAt (fun ri => ewaldExclusionEnergy p (Function.update r i ri))
      (-ewaldExclusionForce p r i) (r i) := by
  rcases ewaldExclusionEnergy_update p r i with ⟨C, hupd⟩
  have hfun : (fun ri => ewaldExclusionEnergy p (Function.update r i ri)) =
      fun ri => (∑ j ∈ Finset.univ.erase i,
        ewaldExclusionPairEnergy p (Function.update r i ri) i j) + C :=
    funext hupd
  rw [hfun]
  have hsum : HasGradientAt
      (fun ri => ∑ j ∈ Finset.univ.erase i,
        ewaldExclusionPairEnergy p (Function.update r i ri) i j)
      (∑ j ∈ Finset.univ.erase i, -ewaldExclusionPairForce p r i j) (r i) := by
    refine Vec3.hasGradientAt_sum fun j hj => ?_
    have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
    have hji : j ≠ i := hij.symm
    by_cases hexc : isException p i j = true
    · have hdisp_ev : ∃ a : Vec3 ℝ, a - r i = ewaldExclusionDisp p r i j ∧
          ∀ᶠ ri in nhds (r i), ewaldExclusionDisp p (Function.update r i ri) i j = a - ri := by
        by_cases hpbc : p.excPbc = true
        · rcases hseam hpbc i j hij hexc with ⟨hx0, hy0, hz0⟩
          rcases minImage_eventuallyEq_of_lt p.box (hbox hpbc) (r i) (r j) hx0 hy0 hz0 with
            ⟨a, ha, hev⟩
          refine ⟨a, ?_, ?_⟩
          · simpa [ewaldExclusionDisp, hpbc] using ha
          · filter_upwards [hev] with ri hmi
            simp [ewaldExclusionDisp, hpbc, Function.update_self, Function.update_of_ne hji, hmi]
        · have hpbc_f : p.excPbc = false := Bool.eq_false_iff.mpr hpbc
          refine ⟨r j, by simp [ewaldExclusionDisp, hpbc_f], ?_⟩
          filter_upwards with ri
          simp [ewaldExclusionDisp, hpbc_f, Function.update_self, Function.update_of_ne hji]
      rcases hdisp_ev with ⟨a, ha, hev_disp⟩
      by_cases hd0 : ewaldExclusionDisp p r i j = 0
      · have hexcl_t : isExcluded p i j = true := by
          by_contra hexcl_nt
          have hexcl_f : isExcluded p i j = false := Bool.eq_false_iff.mpr hexcl_nt
          have hp14_t : isPair14 p i j = true := by
            unfold isException at hexc
            rw [hexcl_f, Bool.false_or] at hexc
            exact hexc
          exact h14 i j hij hexcl_f hp14_t hd0
        have hari : a = r i := by
          have : a - r i = 0 := ha.trans hd0
          exact sub_eq_zero.mp this
        have hev_en : (fun ri => ewaldExclusionPairEnergy p (Function.update r i ri) i j) =ᶠ[nhds (r i)]
            fun ri =>
              let dist := Vec3.norm (a - ri)
              if dist = 0 then -p.ke * (p.charges i * p.charges j) * (2 * p.alpha / Real.sqrt Real.pi)
              else p.ke * (0 - (p.charges i * p.charges j) * erfReal (p.alpha * dist)) / dist := by
          filter_upwards [hev_disp] with ri hri
          unfold ewaldExclusionPairEnergy
          simp [hij, hexc, hexcl_t, hri, exceptionQProd]
        have hfzero : -ewaldExclusionPairForce p r i j = 0 := by
          unfold ewaldExclusionPairForce
          have hdist0 : Vec3.norm (ewaldExclusionDisp p r i j) = 0 := by
            rw [hd0]; simp [Vec3.norm, Vec3.normSq, Vec3.dot]
          simp [hij, hexc, hdist0]
        rw [hfzero]
        have hgrad0 := hasGradientAt_ewaldExclusion_zero p.ke (p.charges i * p.charges j) p.alpha a
        rw [hari] at hgrad0 hev_en
        exact hgrad0.congr_of_eventuallyEq hev_en
      · have hdist_ne0 : Vec3.norm (ewaldExclusionDisp p r i j) ≠ 0 := by
          rw [← Vec3.norm_eq_norm, norm_ne_zero_iff]
          exact hd0
        have hane : a ≠ r i := by
          intro h; apply hd0; rw [← ha, h, sub_self]
        have hcont_dist : Continuous (fun ri => Vec3.norm (a - ri)) := by
          have hfn : (fun ri => Vec3.norm (a - ri)) = fun ri => ‖a - ri‖ :=
            funext fun ri => (Vec3.norm_eq_norm _).symm
          rw [hfn]
          exact (continuous_const.sub continuous_id).norm
        have hpos_dist : 0 < Vec3.norm (a - r i) := by
          rw [ha, ← Vec3.norm_eq_norm, norm_pos_iff]
          exact hd0
        have hne_nhds : ∀ᶠ ri in nhds (r i), Vec3.norm (a - ri) ≠ 0 := by
          filter_upwards [(isOpen_lt continuous_const hcont_dist).mem_nhds hpos_dist] with ri h
          exact ne_of_gt h
        have hev_en : (fun ri => ewaldExclusionPairEnergy p (Function.update r i ri) i j) =ᶠ[nhds (r i)]
            fun ri => p.ke * (exceptionQProd p i j -
              (p.charges i * p.charges j) * erfReal (p.alpha * Vec3.norm (a - ri))) / Vec3.norm (a - ri) := by
          filter_upwards [hev_disp, hne_nhds] with ri hri hne
          unfold ewaldExclusionPairEnergy
          simp [hij, hexc, hri, hne]
        have hnorm_grad := hasGradientAt_norm_sub_left a (r i) hane
        have hscal := hasDerivAt_ewaldExclusionScalar p.ke (exceptionQProd p i j)
          (p.charges i * p.charges j) p.alpha (Vec3.norm (a - r i)) (by rw [ha]; exact hdist_ne0)
        have hcomp := Vec3.hasGradientAt_comp_real (f := fun ri => Vec3.norm (a - ri)) hscal hnorm_grad
        have hgrad_match : -ewaldExclusionPairForce p r i j =
            (p.ke * (-exceptionQProd p i j + (p.charges i * p.charges j) *
              (erfReal (p.alpha * Vec3.norm (a - r i)) -
                (2 * p.alpha / Real.sqrt Real.pi) * Vec3.norm (a - r i) *
                  Real.exp (-((p.alpha * Vec3.norm (a - r i)) ^ 2)))) /
              (Vec3.norm (a - r i) * Vec3.norm (a - r i))) •
              (-(1 / Vec3.norm (a - r i)) • (a - r i)) := by
          unfold ewaldExclusionPairForce
          simp only [hij, hexc, decide_false, Bool.not_true, Bool.false_or, Bool.false_eq_true, ↓reduceIte]
          simp only [hdist_ne0, ↓reduceIte]
          rw [← ha, ← neg_smul, smul_smul]
          congr 1
          have hsq : Vec3.normSq (a - r i) = Vec3.norm (a - r i) * Vec3.norm (a - r i) := by
            rw [Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm, sq]
          have hnz : Vec3.norm (a - r i) ≠ 0 := by rw [ha]; exact hdist_ne0
          rw [hsq]
          field_simp
        rw [hgrad_match]
        exact hcomp.congr_of_eventuallyEq hev_en
    · have hexc_f : isException p i j = false := Bool.eq_false_iff.mpr hexc
      have hzero : (fun ri => ewaldExclusionPairEnergy p (Function.update r i ri) i j) =
          fun _ => (0 : ℝ) := by
        funext ri; simp [ewaldExclusionPairEnergy, hexc_f]
      have hfzero : -ewaldExclusionPairForce p r i j = 0 := by
        simp [ewaldExclusionPairForce, hexc_f]
      rw [hzero, hfzero]
      exact hasGradientAt_const' 0 (r i)
  have hadd : HasGradientAt
      (fun ri => (∑ j ∈ Finset.univ.erase i,
        ewaldExclusionPairEnergy p (Function.update r i ri) i j) + C)
      (∑ j ∈ Finset.univ.erase i, -ewaldExclusionPairForce p r i j) (r i) := by
    simpa [sub_neg_eq_add] using Vec3.hasGradientAt_sub_const (-C) hsum
  have hforce : ∑ j ∈ Finset.univ.erase i, -ewaldExclusionPairForce p r i j =
      -ewaldExclusionForce p r i := by
    rw [Finset.sum_neg_distrib]
    congr 1
    unfold ewaldExclusionForce
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    have hdiag : ewaldExclusionPairForce p r i i = 0 := by simp [ewaldExclusionPairForce]
    rw [hdiag, zero_add]
  rwa [hforce] at hadd

/-! ### `M25-04` & `M25-05`: Surface Dipole & Combined Ewald Gradient Theorems -/

/-- **M25-04**: Analytical dipole force equals `-∇_{r_i} U_dipole(r)`. -/
theorem ewaldDipoleForce_eq_neg_grad {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) :
    HasGradientAt (fun ri => ewaldDipoleEnergy p (Function.update r i ri))
      (-ewaldDipoleForce p r i) (r i) := by
  by_cases hdip : p.includeDipole = true
  · let pref : ℝ := p.ke * (2 * Real.pi / ((2 * p.epsilonSurf + 1) * PBC.Box.volume p.box))
    let M_rest : Vec3 ℝ := ∑ j ∈ Finset.univ.erase i, p.charges j • r j
    have hM_eq : ∀ ri : Vec3 ℝ,
        ewaldDipoleMoment p.charges (Function.update r i ri) = p.charges i • ri + M_rest := by
      intro ri
      unfold ewaldDipoleMoment
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), Function.update_self]
      congr 1
      refine Finset.sum_congr rfl fun j hj => ?_
      rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
    have hnormSq_eq : (fun ri => ewaldDipoleEnergy p (Function.update r i ri)) =
        fun ri => pref * (p.charges i ^ 2 * Vec3.normSq ri +
          2 * p.charges i * Vec3.dot M_rest ri + Vec3.normSq M_rest) := by
      funext ri
      unfold ewaldDipoleEnergy
      simp only [hdip, ↓reduceIte]
      rw [hM_eq ri]
      dsimp only [pref]
      congr 1
      unfold Vec3.normSq Vec3.dot
      simp only [Vec3.add_x, Vec3.add_y, Vec3.add_z, Vec3.smul_x, Vec3.smul_y, Vec3.smul_z]
      ring
    have hgrad1 : HasGradientAt (fun ri => p.charges i ^ 2 * Vec3.normSq ri)
        ((p.charges i ^ 2) • ((2 : ℝ) • r i)) (r i) :=
      Vec3.hasGradientAt_const_smul (p.charges i ^ 2) (Vec3.hasGradientAt_normSq (r i))
    have hgrad2 : HasGradientAt (fun ri => 2 * p.charges i * Vec3.dot M_rest ri)
        ((2 * p.charges i) • M_rest) (r i) :=
      Vec3.hasGradientAt_const_smul (2 * p.charges i) (Vec3.hasGradientAt_dot_right M_rest (r i))
    have hgrad_sum0 := Vec3.hasGradientAt_const_smul pref
      (Vec3.hasGradientAt_sub_const (-Vec3.normSq M_rest) (Vec3.hasGradientAt_add hgrad1 hgrad2))
    have hfn_sum : (fun ri => pref * (p.charges i ^ 2 * Vec3.normSq ri +
        2 * p.charges i * Vec3.dot M_rest ri - -Vec3.normSq M_rest)) =
        fun ri => pref * (p.charges i ^ 2 * Vec3.normSq ri +
          2 * p.charges i * Vec3.dot M_rest ri + Vec3.normSq M_rest) := by
      funext ri; ring
    rw [hfn_sum] at hgrad_sum0
    rw [hnormSq_eq]
    convert hgrad_sum0 using 1
    unfold ewaldDipoleForce
    simp only [hdip, ↓reduceIte]
    have hMr : ewaldDipoleMoment p.charges r = p.charges i • r i + M_rest := by
      simpa [Function.update_eq_self] using hM_eq (r i)
    rw [← neg_smul, hMr]
    dsimp only [pref]
    ext <;> simp only [Vec3.smul_x, Vec3.smul_y, Vec3.smul_z, Vec3.add_x, Vec3.add_y, Vec3.add_z] <;>
      ring
  · have hdip_f : p.includeDipole = false := Bool.eq_false_iff.mpr hdip
    have hzero : (fun ri => ewaldDipoleEnergy p (Function.update r i ri)) = fun _ => (0 : ℝ) := by
      funext ri; simp [ewaldDipoleEnergy, hdip_f]
    have hfzero : -ewaldDipoleForce p r i = 0 := by
      simp [ewaldDipoleForce, hdip_f]
    rw [hzero, hfzero]
    exact hasGradientAt_const' 0 (r i)

/-- **M25-05**: Total analytical Ewald force equals `-∇_{r_i} U_ewald(r)`. -/
theorem ewaldForce_eq_neg_grad {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hbox : p.box.pos) (hrc_pos : 0 < p.rc)
    (hrc_half : p.rc ≤ p.box.lx / 2 ∧ p.rc ≤ p.box.ly / 2 ∧ p.rc ≤ p.box.lz / 2)
    (hreal : ∀ i j, i ≠ j → isException p i j = false →
      Vec3.norm (PBC.minImage p.box (r i) (r j)) ≠ 0 ∧
      Vec3.norm (PBC.minImage p.box (r i) (r j)) ≠ p.rc)
    (hseam : p.excPbc = true → ∀ i j, i ≠ j → isException p i j = true →
      |(PBC.minImage p.box (r i) (r j)).x| < p.box.lx / 2 ∧
      |(PBC.minImage p.box (r i) (r j)).y| < p.box.ly / 2 ∧
      |(PBC.minImage p.box (r i) (r j)).z| < p.box.lz / 2)
    (h14 : ∀ i j, i ≠ j → isExcluded p i j = false → isPair14 p i j = true →
      ewaldExclusionDisp p r i j ≠ 0)
    (i : Fin N) :
    HasGradientAt (fun ri => ewaldEnergy p (Function.update r i ri))
      (-ewaldForce p r i) (r i) := by
  have h1 := ewaldRealForce_eq_neg_grad p r hbox hrc_pos hrc_half hreal i
  have h2 := ewaldRecipForce_eq_neg_grad p r i
  have h3 := hasGradientAt_const' (ewaldSelfEnergy p) (r i)
  have h4 := hasGradientAt_const' (ewaldBackgroundEnergy p) (r i)
  have h5 := ewaldExclusionForce_eq_neg_grad p r (fun _ => hbox) hseam h14 i
  have h6 := ewaldDipoleForce_eq_neg_grad p r i
  have htot := Vec3.hasGradientAt_add
    (Vec3.hasGradientAt_add
      (Vec3.hasGradientAt_add (Vec3.hasGradientAt_add (Vec3.hasGradientAt_add h1 h2) h3) h4) h5) h6
  unfold ewaldEnergy ewaldForce
  convert htot using 1
  abel

/-! ### `M25-06`: Newton's 3rd Law (`∑ F_i = 0`) -/

/-- Real-space pairwise Ewald forces satisfy Newton's 3rd law and sum to zero. -/
theorem ewaldRealForce_newton3 {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) :
    (∀ i j, ewaldRealPairForce p r j i = -ewaldRealPairForce p r i j) ∧
    ∑ i : Fin N, ewaldRealForce p r i = 0 := by
  refine ⟨fun i j => ewaldRealPairForce_symm_neg p r i j, ?_⟩
  let S : Vec3 ℝ := ∑ i : Fin N, ewaldRealForce p r i
  have hneg : S = -S := by
    dsimp [S, ewaldRealForce]
    conv_lhs => rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact ewaldRealPairForce_symm_neg p r i j
  have h2 : (2 : ℝ) • S = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp hneg
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-- Reciprocal-space Ewald forces sum to zero unconditionally for any `kVecs`. -/
theorem ewaldRecipForce_newton3 {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) :
    ∑ i : Fin N, ewaldRecipForce p r i = 0 := by
  unfold ewaldRecipForce
  have hswap : ∀ l : List (ℤ × ℤ × ℤ),
      ∑ i : Fin N, (l.map (fun n => ewaldRecipTermForce p n r i)).sum =
        (l.map (fun n => ∑ i : Fin N, ewaldRecipTermForce p n r i)).sum := by
    intro l
    induction l with
    | nil => simp
    | cons a t ih =>
      simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ih]
  rw [hswap]
  have hterm : ∀ n : ℤ × ℤ × ℤ, ∑ i : Fin N, ewaldRecipTermForce p n r i = 0 := by
    intro n
    let k := recipKVec p.box n
    let w := 2 * p.ke * recipWeight p.box p.alpha n
    have hsum_smul : ∑ i : Fin N, ewaldRecipTermForce p n r i =
        (∑ i : Fin N, w * p.charges i *
          (Real.sin (Vec3.dot k (r i)) * recipCosSum p.charges k r -
           Real.cos (Vec3.dot k (r i)) * recipSinSum p.charges k r)) • k := by
      rw [Finset.sum_smul]
      rfl
    rw [hsum_smul]
    have hcoeff : ∑ i : Fin N, w * p.charges i *
        (Real.sin (Vec3.dot k (r i)) * recipCosSum p.charges k r -
         Real.cos (Vec3.dot k (r i)) * recipSinSum p.charges k r) = 0 := by
      have hsplit : ∑ i : Fin N, w * p.charges i *
          (Real.sin (Vec3.dot k (r i)) * recipCosSum p.charges k r -
           Real.cos (Vec3.dot k (r i)) * recipSinSum p.charges k r) =
          w * ((∑ i : Fin N, p.charges i * Real.sin (Vec3.dot k (r i))) *
              recipCosSum p.charges k r -
            (∑ i : Fin N, p.charges i * Real.cos (Vec3.dot k (r i))) *
              recipSinSum p.charges k r) := by
        rw [Finset.sum_mul, Finset.sum_mul, mul_sub, Finset.mul_sum, Finset.mul_sum,
          ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        ring
      rw [hsplit]
      change w * (recipSinSum p.charges k r * recipCosSum p.charges k r -
        recipCosSum p.charges k r * recipSinSum p.charges k r) = 0
      ring
    rw [hcoeff, zero_smul]
  clear hswap
  induction p.kVecs with
  | nil => simp
  | cons a t ih =>
    simp only [List.map_cons, List.sum_cons, hterm a, zero_add, ih]

/-- Exclusion / 1–4 pairwise Ewald forces satisfy Newton's 3rd law and sum to zero. -/
theorem ewaldExclusionForce_newton3 {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) :
    (∀ i j, ewaldExclusionPairForce p r j i = -ewaldExclusionPairForce p r i j) ∧
    ∑ i : Fin N, ewaldExclusionForce p r i = 0 := by
  refine ⟨fun i j => ewaldExclusionPairForce_symm_neg p r i j, ?_⟩
  let S : Vec3 ℝ := ∑ i : Fin N, ewaldExclusionForce p r i
  have hneg : S = -S := by
    dsimp [S, ewaldExclusionForce]
    conv_lhs => rw [Finset.sum_comm]
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    exact ewaldExclusionPairForce_symm_neg p r i j
  have h2 : (2 : ℝ) • S = 0 := by
    rw [two_smul]
    exact eq_neg_iff_add_eq_zero.mp hneg
  exact (smul_eq_zero.mp h2).resolve_left (by norm_num)

/-- **M25-08b**: Surface dipole forces sum to zero for charge-neutral systems. -/
theorem ewaldDipoleForce_sum_of_neutral {N : ℕ} (p : EwaldParams N ℝ)
    (r : Fin N → Vec3 ℝ) (hneutral : ∑ i : Fin N, p.charges i = 0) :
    ∑ i : Fin N, ewaldDipoleForce p r i = 0 := by
  unfold ewaldDipoleForce
  split_ifs with hdip
  · rw [← Finset.sum_smul]
    have hcoeff : ∑ i : Fin N,
        (-p.ke * (4 * Real.pi / ((2 * p.epsilonSurf + 1) * PBC.Box.volume p.box)) *
          p.charges i) = 0 := by
      rw [← Finset.mul_sum, hneutral, mul_zero]
    rw [hcoeff, zero_smul]
  · simp

/-- **M25-06**: Total Ewald forces obey Newton's 3rd law (`∑ F_i = 0`). -/
theorem ewaldForce_newton3 {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hdip : p.includeDipole = false ∨ ∑ i : Fin N, p.charges i = 0) :
    ∑ i : Fin N, ewaldForce p r i = 0 := by
  unfold ewaldForce
  simp only [Finset.sum_add_distrib]
  have h1 := (ewaldRealForce_newton3 p r).2
  have h2 := ewaldRecipForce_newton3 p r
  have h3 := (ewaldExclusionForce_newton3 p r).2
  have h4 : ∑ i : Fin N, ewaldDipoleForce p r i = 0 := by
    rcases hdip with hf | hneutral
    · simp [ewaldDipoleForce, hf]
    · exact ewaldDipoleForce_sum_of_neutral p r hneutral
  rw [h1, h2, h3, h4]
  simp

/-! ### `M25-07` & `M25-08`: Translation Invariance & Charge Neutrality -/

/-- Real-space Ewald energy is invariant under global translations. -/
theorem ewaldRealEnergy_translation_invariant {N : ℕ} (p : EwaldParams N ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    ewaldRealEnergy p (fun i => r i + t) = ewaldRealEnergy p r := by
  unfold ewaldRealEnergy
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  unfold ewaldRealPairEnergy
  split_ifs with h
  · rfl
  · have hdisp : PBC.minImage p.box (r i + t) (r j + t) = PBC.minImage p.box (r i) (r j) := by
      unfold PBC.minImage
      rw [show (r j + t) - (r i + t) = r j - r i by abel]
    rw [hdisp]

/-- Reciprocal-space Ewald energy is unconditionally invariant under global translations. -/
theorem ewaldRecipEnergy_translation_invariant {N : ℕ} (p : EwaldParams N ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    ewaldRecipEnergy p (fun i => r i + t) = ewaldRecipEnergy p r := by
  unfold ewaldRecipEnergy
  congr 1
  refine List.map_congr_left fun n _ => ?_
  unfold ewaldRecipTermEnergy
  dsimp only
  congr 1
  let k := recipKVec p.box n
  let θ := Vec3.dot k t
  have hdot : ∀ j : Fin N, Vec3.dot k (r j + t) = Vec3.dot k (r j) + θ := by
    intro j
    dsimp only [θ]
    unfold Vec3.dot
    simp only [Vec3.add_x, Vec3.add_y, Vec3.add_z]
    ring
  have hcos : recipCosSum p.charges k (fun j => r j + t) =
      Real.cos θ * recipCosSum p.charges k r - Real.sin θ * recipSinSum p.charges k r := by
    unfold recipCosSum recipSinSum
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hdot j, Real.cos_add]
    ring
  have hsin : recipSinSum p.charges k (fun j => r j + t) =
      Real.sin θ * recipCosSum p.charges k r + Real.cos θ * recipSinSum p.charges k r := by
    unfold recipCosSum recipSinSum
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hdot j, Real.sin_add]
    ring
  change recipCosSum p.charges k (fun j => r j + t) ^ 2 +
      recipSinSum p.charges k (fun j => r j + t) ^ 2 =
    recipCosSum p.charges k r ^ 2 + recipSinSum p.charges k r ^ 2
  rw [hcos, hsin]
  have hid : Real.cos θ ^ 2 + Real.sin θ ^ 2 = 1 := Real.cos_sq_add_sin_sq θ
  calc (Real.cos θ * recipCosSum p.charges k r - Real.sin θ * recipSinSum p.charges k r) ^ 2 +
      (Real.sin θ * recipCosSum p.charges k r + Real.cos θ * recipSinSum p.charges k r) ^ 2
      = (Real.cos θ ^ 2 + Real.sin θ ^ 2) *
          (recipCosSum p.charges k r ^ 2 + recipSinSum p.charges k r ^ 2) := by ring
    _ = recipCosSum p.charges k r ^ 2 + recipSinSum p.charges k r ^ 2 := by rw [hid, one_mul]

/-- Exclusion / 1–4 Ewald energy is invariant under global translations. -/
theorem ewaldExclusionEnergy_translation_invariant {N : ℕ} (p : EwaldParams N ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    ewaldExclusionEnergy p (fun i => r i + t) = ewaldExclusionEnergy p r := by
  unfold ewaldExclusionEnergy
  congr 1
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  have hdisp : ewaldExclusionDisp p (fun k => r k + t) i j = ewaldExclusionDisp p r i j := by
    unfold ewaldExclusionDisp PBC.minImage
    rw [show (r j + t) - (r i + t) = r j - r i by abel]
  dsimp only [ewaldExclusionPairEnergy]
  rw [hdisp]

/-- **M25-08a**: Homogeneous plasma background energy vanishes for charge-neutral systems. -/
theorem ewaldBackground_eq_zero_of_neutral {N : ℕ} (p : EwaldParams N ℝ)
    (hneutral : ∑ i : Fin N, p.charges i = 0) :
    ewaldBackgroundEnergy p = 0 := by
  unfold ewaldBackgroundEnergy
  split_ifs
  · rw [hneutral]
    ring
  · rfl

/-- **M25-08c**: Surface dipole energy is translation-invariant for charge-neutral systems. -/
theorem ewaldDipoleEnergy_translation_invariant_of_neutral {N : ℕ} (p : EwaldParams N ℝ)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) (hneutral : ∑ i : Fin N, p.charges i = 0) :
    ewaldDipoleEnergy p (fun i => r i + t) = ewaldDipoleEnergy p r := by
  unfold ewaldDipoleEnergy
  split_ifs with hdip
  · have hM : ewaldDipoleMoment p.charges (fun i => r i + t) = ewaldDipoleMoment p.charges r := by
      unfold ewaldDipoleMoment
      simp only [smul_add, Finset.sum_add_distrib]
      rw [← Finset.sum_smul, hneutral, zero_smul, add_zero]
    rw [hM]
  · rfl

/-- **M25-07**: Total Ewald energy is invariant under global translations. -/
theorem ewaldEnergy_translation_invariant {N : ℕ} (p : EwaldParams N ℝ)
    (hdip : p.includeDipole = false ∨ ∑ i : Fin N, p.charges i = 0)
    (t : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    ewaldEnergy p (fun i => r i + t) = ewaldEnergy p r := by
  unfold ewaldEnergy
  rw [ewaldRealEnergy_translation_invariant,
    ewaldRecipEnergy_translation_invariant,
    ewaldExclusionEnergy_translation_invariant]
  have hd : ewaldDipoleEnergy p (fun i => r i + t) = ewaldDipoleEnergy p r := by
    rcases hdip with hf | hneutral
    · simp [ewaldDipoleEnergy, hf]
    · exact ewaldDipoleEnergy_translation_invariant_of_neutral p t r hneutral
  rw [hd]

/-! ### Executable `O(N·K)` IEEE-754 Binary64 Evaluator (`ewaldEvalFloat`) -/

inductive KMode
  | box
  | sphere
  deriving Repr, BEq, DecidableEq

structure EwaldEvalResultFloat where
  energy : Float
  eReal : Float
  eRecip : Float
  eSelf : Float
  eBg : Float
  eExcl : Float
  eDipole : Float
  forces : Array (Vec3 Float)
  deriving Repr

-- Half-space `K_+` groups `+k` and `-k` pairs (halving the loop while preserving exact
-- `C(-k)=C(k)`, `S(-k)=-S(k)` symmetry and Newton's 3rd law).
def mkHalfKVecs (box : PBC.Box Float) (alpha ke : Float)
    (kMode : KMode) (kmax : Nat × Nat × Nat) (nSqMax : Nat) : Array (Vec3 Float × Float) := Id.run do
  let pi : Float := 3.141592653589793
  let twoPi : Float := 2.0 * pi
  let invLx : Float := twoPi / box.lx
  let invLy : Float := twoPi / box.ly
  let invLz : Float := twoPi / box.lz
  let vol : Float := box.lx * box.ly * box.lz
  let inv4a2 : Float := 1.0 / (4.0 * alpha * alpha)
  let (bx, by_, bz) := match kMode with
    | KMode.box => kmax
    | KMode.sphere =>
      let m := Nat.sqrt nSqMax
      (m, m, m)
  let mut out : Array (Vec3 Float × Float) := #[]
  for ix in [:bx + 1] do
    let nx : Int := (ix : Int)
    for iy in [:2 * by_ + 1] do
      let ny : Int := (iy : Int) - (by_ : Int)
      for iz in [:2 * bz + 1] do
        let nz : Int := (iz : Int) - (bz : Int)
        let inHalf := nx > 0 || (nx == 0 && (ny > 0 || (ny == 0 && nz > 0)))
        if inHalf then
          let inDom := match kMode with
            | KMode.box => true
            | KMode.sphere => nx * nx + ny * ny + nz * nz <= (nSqMax : Int)
          if inDom then
            let k : Vec3 Float :=
              ⟨Float.ofInt nx * invLx, Float.ofInt ny * invLy, Float.ofInt nz * invLz⟩
            let k2 := Vec3.normSq k
            let wk2 := ke * (4.0 * pi / vol) * Float.exp (-k2 * inv4a2) / k2
            out := out.push (k, wk2)
  return out

def ewaldEvalFloat (positions : Array (Vec3 Float)) (charges : Array Float)
    (box : PBC.Box Float) (alpha rc ke : Float)
    (kMode : KMode := KMode.box) (kmax : Nat × Nat × Nat := (0, 0, 0)) (nSqMax : Nat := 0)
    (exclusions : Array (Nat × Nat) := #[]) (pairs14 : Array (Nat × Nat) := #[])
    (scale14 : Float := 1.0 / 1.2)
    (excPbc : Bool := false) (includeBackground : Bool := true)
    (includeDipole : Bool := false) (epsilonSurf : Float := 1.0) : EwaldEvalResultFloat := Id.run do
  let n := positions.size
  if n == 0 then
    return ⟨0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, #[]⟩
  let pi : Float := 3.141592653589793
  let sqrtPi : Float := Float.sqrt pi
  let invSqrtPi : Float := 1.0 / sqrtPi
  let twoOverSqrtPi : Float := 2.0 / sqrtPi
  let vol : Float := box.lx * box.ly * box.lz
  let safeScale (s : Float) (v : Vec3 Float) : Vec3 Float :=
    if s.isFinite then
      s • v
    else
      -- Guard `±Inf * 0.0 = NaN` componentwise when 1/r^2 overflows on axial separations.
      ⟨if v.x != 0.0 then s * v.x else 0.0,
       if v.y != 0.0 then s * v.y else 0.0,
       if v.z != 0.0 then s * v.z else 0.0⟩
  let exclSet := Coulomb.mkNormPairSet exclusions n
  let raw14 := Coulomb.mkNormPairSet pairs14 n
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  let mut eReal : Float := 0.0
  let rc2 : Float := rc * rc
  for i in [:n] do
    for j in [i+1:n] do
      let qProd := charges[i]! * charges[j]!
      if qProd != 0.0 then
        let pair := (i, j)
        if !exclSet.contains pair && !raw14.contains pair then
          let d := PBC.minImageFloat box positions[i]! positions[j]!
          let r2 := Vec3.normSq d
          if r2 > 0.0 && r2 < rc2 then
            let r := Float.sqrt r2
            let invR := 1.0 / r
            let ar := alpha * r
            let erfcVal := erfcFloat ar
            eReal := eReal + ke * qProd * erfcVal * invR
            -- Apply `(1/r)^2` before scaling `invR • d` so `r <= 1.7e-108` never overflows `1/r^3`.
            let fOverR := ((-ke * qProd * (erfcVal + twoOverSqrtPi * ar * Float.exp (-ar * ar))) * invR) * invR
            let fij := safeScale fOverR (invR • d)
            forces := forces.set! i (forces[i]! + fij)
            forces := forces.set! j (forces[j]! - fij)
  let mut eRecip : Float := 0.0
  let kHalf := mkHalfKVecs box alpha ke kMode kmax nSqMax
  for (k, wk2) in kHalf do
    let mut ck : Float := 0.0
    let mut sk : Float := 0.0
    for i in [:n] do
      let qi := charges[i]!
      let phase := Vec3.dot k positions[i]!
      ck := ck + qi * Float.cos phase
      sk := sk + qi * Float.sin phase
    eRecip := eRecip + wk2 * (ck * ck + sk * sk)
    let fScale := 2.0 * wk2
    for i in [:n] do
      let qi := charges[i]!
      let phase := Vec3.dot k positions[i]!
      let coeff := fScale * qi * (Float.sin phase * ck - Float.cos phase * sk)
      forces := forces.set! i (forces[i]! + coeff • k)
  let mut sumQ : Float := 0.0
  let mut sumSqQ : Float := 0.0
  for i in [:n] do
    let qi := charges[i]!
    sumQ := sumQ + qi
    sumSqQ := sumSqQ + qi * qi
  let eSelf : Float := -ke * (alpha * invSqrtPi) * sumSqQ
  let eBg : Float :=
    if includeBackground then -ke * (pi / (2.0 * vol * alpha * alpha)) * (sumQ * sumQ) else 0.0
  -- Factor `alpha^3 / r^3` out of the smooth `erf` piece so `r <= 1.7e-108` never triggers `r * r2` underflow-to-zero.
  let applyExcPair (qij qp : Float) (d : Vec3 Float) : Float × Vec3 Float :=
    let r2 := Vec3.normSq d
    let r := Float.sqrt r2
    let ar := alpha * r
    if r == 0.0 || r2 == 0.0 || ar < 5e-2 then
      let u2 := ar * ar
      let erfOverR := twoOverSqrtPi * alpha *
        (1.0 + u2 * (-(1.0 / 3.0) + u2 * (0.1 + u2 * (-(1.0 / 42.0) + u2 * (1.0 / 216.0)))))
      let erfMinusDerivOverR3 := (4.0 / (3.0 * sqrtPi)) * (alpha * alpha * alpha) *
        (1.0 + u2 * (-0.6 + u2 * ((3.0 / 14.0) + u2 * (-(1.0 / 18.0) + u2 * (1.0 / 88.0)))))
      let fSmooth := (ke * qij * erfMinusDerivOverR3) • d
      if qp == 0.0 then
        (-ke * qij * erfOverR, fSmooth)
      else
        -- Scale by max-component norm across the `r2`-underflow and Taylor regime so subnormal `r2` keeps 53-bit `invR` and `u`.
        let m := max (Float.abs d.x) (max (Float.abs d.y) (Float.abs d.z))
        if m > 0.0 then
          let invM := 1.0 / m
          if invM.isFinite then
            let ds := invM • d
            let rScaled := Float.sqrt (Vec3.normSq ds)
            let invR := invM / rScaled
            let u := (1.0 / rScaled) • ds
            let eTerm := ke * (qp * invR - qij * erfOverR)
            let fSing := safeScale ((-ke * qp * invR) * invR) u
            (eTerm, fSmooth + fSing)
          else
            (0.0, fSmooth)
        else
          (0.0, fSmooth)
    else
      let invR := 1.0 / r
      let u := invR • d
      let eTerm := ke * (qp - qij * erfFloat ar) * invR
      let erfMinusDeriv := erfFloat ar - twoOverSqrtPi * ar * Float.exp (-ar * ar)
      let fSmooth := safeScale (((ke * qij * erfMinusDeriv) * invR) * invR) u
      let fSing :=
        if qp == 0.0 then (0 : Vec3 Float)
        else safeScale ((-ke * qp * invR) * invR) u
      (eTerm, fSmooth + fSing)
  let mut eExcl : Float := 0.0
  for (i, j) in exclSet.toList do
    let qij := charges[i]! * charges[j]!
    if qij != 0.0 then
      let d := if excPbc then PBC.minImageFloat box positions[i]! positions[j]! else positions[j]! - positions[i]!
      let (eTerm, fij) := applyExcPair qij 0.0 d
      eExcl := eExcl + eTerm
      forces := forces.set! i (forces[i]! + fij)
      forces := forces.set! j (forces[j]! - fij)
  for (i, j) in raw14.toList do
    if !exclSet.contains (i, j) then
      let qij := charges[i]! * charges[j]!
      let qp := scale14 * qij
      if qij != 0.0 || qp != 0.0 then
        let d := if excPbc then PBC.minImageFloat box positions[i]! positions[j]! else positions[j]! - positions[i]!
        let (eTerm, fij) := applyExcPair qij qp d
        eExcl := eExcl + eTerm
        forces := forces.set! i (forces[i]! + fij)
        forces := forces.set! j (forces[j]! - fij)
  let mut eDipole : Float := 0.0
  if includeDipole then
    let mut dip : Vec3 Float := 0
    for i in [:n] do
      dip := dip + charges[i]! • positions[i]!
    let pref := ke * (2.0 * pi / ((2.0 * epsilonSurf + 1.0) * vol))
    eDipole := pref * Vec3.normSq dip
    for i in [:n] do
      forces := forces.set! i (forces[i]! + (-2.0 * pref * charges[i]!) • dip)
  let totalEnergy := eReal + eRecip + eSelf + eBg + eExcl + eDipole
  return ⟨totalEnergy, eReal, eRecip, eSelf, eBg, eExcl, eDipole, forces⟩

end AtomsLean.ForceField.Ewald

end