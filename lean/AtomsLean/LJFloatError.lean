module

public import AtomsLean.Vec3
public import AtomsLean.LennardJones
public import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.MixedError
public import FloatLib.Floats.Formats.BinaryInterchange.Model.Instances
public import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.SignedSemantics.Subtraction
public import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Exact
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.LJFloatError

open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Numerics

/-! ### Exact and Certified Bound Definitions -/

/-- Exact 3D Lennard-Jones force on atom `i` due to atom `j` given `d₀ = r_j - r_i`. -/
noncomputable def ljForceExact (ε σ : ℝ) (d₀ : Vec3 ℝ) : Vec3 ℝ :=
  (-LennardJones.ljForceCoeff ε σ (Vec3.normSq d₀)) • d₀

theorem ljForceExact_sub_eq_ljForcePair (p : LennardJones.LJParams ℝ) (ri rj : Vec3 ℝ) :
    ljForceExact p.ε p.σ (rj - ri) = LennardJones.ljForcePair p ri rj := by
  unfold ljForceExact LennardJones.ljForcePair
  rw [Vec3.normSq_sub_comm, show ri - rj = -(rj - ri) by abel, smul_neg, neg_smul]

/-- Decode a 3D vector of `Model fmt` values into `Vec3 ℝ`. -/
noncomputable def toRealVec {fmt : FloatFormat} (v : Vec3 (Model fmt)) : Vec3 ℝ :=
  ⟨Model.toReal v.x, Model.toReal v.y, Model.toReal v.z⟩

/-- Closed-form Euclidean force error bound for a single Lennard-Jones pair. -/
noncomputable def ljForceErrorBound
    (rMin rMax σ ε u η r_d r_s2 : ℝ) : ℝ :=
  let sr2Max := (σ / rMin) ^ 2
  let sr4Max := sr2Max ^ 2
  let sr6Max := sr2Max ^ 3
  let sr12Max := sr6Max ^ 2
  let tMax := max (2 * sr12Max) sr6Max
  let r2Min := rMin ^ 2
  let rSq := (1 + u) * (2 * r_d + r_d ^ 2) + u
  let rR2 := (1 + u) ^ 2 * (1 + rSq) - 1
  let aR2 := 3 * (1 + u) ^ 2 * η
  let rR2Eff := rR2 + aR2 / r2Min
  let rSr2 := (1 + u) * ((r_s2 + rR2Eff) / (1 - rR2Eff)) + u
  let aSr2 := (1 + u) * (η / ((1 - rR2Eff) * r2Min)) + η
  let rSr4 := (1 + u) * (2 * rSr2 + rSr2 ^ 2) + u
  let aSr4 := (1 + u) * (2 * (1 + rSr2) * aSr2 * sr2Max + aSr2 ^ 2) + η
  let rSr6 := (1 + u) * (rSr4 + rSr2 + rSr4 * rSr2) + u
  let aSr6 := (1 + u) * ((1 + rSr2) * aSr4 * sr2Max + (1 + rSr4) * aSr2 * sr4Max + aSr4 * aSr2) + η
  let rSr12 := (1 + u) * (2 * rSr6 + rSr6 ^ 2) + u
  let aSr12 := (1 + u) * (2 * (1 + rSr6) * aSr6 * sr6Max + aSr6 ^ 2) + η
  let r2Sr12 := (1 + u) * rSr12 + u
  let a2Sr12 := (1 + u) * (2 * aSr12) + η
  let aT := (1 + u) * (2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6)
  let rPref := (1 + u) * ((u + rR2Eff) / (1 - rR2Eff)) + u
  let aPref := (1 + u) * (η / ((1 - rR2Eff) * r2Min)) + η
  let rCoeff := (1 + u) * (rPref + u + rPref * u) + u
  let rF := (1 + u) * (rCoeff + r_d + rCoeff * r_d) + u
  let prefNormMax := 24 * ε / rMin
  let aCoeffNorm := (1 + u) *
    ((1 + u) * aPref * tMax * rMax + (1 + rPref) * aT * prefNormMax + aPref * aT * rMax) +
    η * rMax
  rF * prefNormMax * tMax + (1 + u) * (1 + r_d) * aCoeffNorm + Real.sqrt 3 * η

/-- Closed-form Euclidean force error bound for accumulating `M` LJ pair forces into a total force. -/
noncomputable def ljMultiForceErrorBound
    (M : Nat) (rMin σ ε u pairBound : ℝ) : ℝ :=
  let sr2Max := (σ / rMin) ^ 2
  let sr6Max := sr2Max ^ 3
  let sr12Max := sr6Max ^ 2
  let tMax := max (2 * sr12Max) sr6Max
  let fMax := (24 * ε / rMin) * tMax
  ((1 + u) ^ (M - 1) - 1) * (M : ℝ) * fMax + (1 + u) ^ (M - 1) * (M : ℝ) * pairBound

def powOneAddMinusOneFloat (u : Float) : Nat → Float
  | 0 => 0.0
  | k + 1 =>
    let prev := powOneAddMinusOneFloat u k
    prev + u + prev * u

/-- Executable `Float` evaluator matching `ljForceErrorBound` without `1.0 + u` catastrophic rounding. -/
def ljForceErrorBoundFloat
    (rMin rMax σ ε u eta r_d r_s2 : Float) : Float :=
  let oneAddMul (a b : Float) : Float := b + a * b
  let sr := σ / rMin
  let sr2Max := sr * sr
  let sr4Max := sr2Max * sr2Max
  let sr6Max := sr4Max * sr2Max
  let sr12Max := sr6Max * sr6Max
  let twoSr12 := 2.0 * sr12Max
  let tMax := if twoSr12 >= sr6Max then twoSr12 else sr6Max
  let r2Min := rMin * rMin
  let rSq := oneAddMul u (2.0 * r_d + r_d * r_d) + u
  let rR2 := (2.0 * u + u * u) + oneAddMul u (oneAddMul u rSq)
  let aR2 := 3.0 * oneAddMul u (oneAddMul u eta)
  let rR2Eff := rR2 + aR2 / r2Min
  let rSr2 := oneAddMul u ((r_s2 + rR2Eff) / (1.0 - rR2Eff)) + u
  let aSr2 := oneAddMul u (eta / ((1.0 - rR2Eff) * r2Min)) + eta
  let rSr4 := oneAddMul u (2.0 * rSr2 + rSr2 * rSr2) + u
  let aSr4 := oneAddMul u (2.0 * oneAddMul rSr2 (aSr2 * sr2Max) + aSr2 * aSr2) + eta
  let rSr6 := oneAddMul u (rSr4 + rSr2 + rSr4 * rSr2) + u
  let aSr6 :=
    oneAddMul u (oneAddMul rSr2 (aSr4 * sr2Max) + oneAddMul rSr4 (aSr2 * sr4Max) + aSr4 * aSr2) + eta
  let rSr12 := oneAddMul u (2.0 * rSr6 + rSr6 * rSr6) + u
  let aSr12 := oneAddMul u (2.0 * oneAddMul rSr6 (aSr6 * sr6Max) + aSr6 * aSr6) + eta
  let r2Sr12 := oneAddMul u rSr12 + u
  let a2Sr12 := oneAddMul u (2.0 * aSr12) + eta
  let aT := oneAddMul u (2.0 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6)
  let rPref := oneAddMul u ((u + rR2Eff) / (1.0 - rR2Eff)) + u
  let aPref := oneAddMul u (eta / ((1.0 - rR2Eff) * r2Min)) + eta
  let rCoeff := oneAddMul u (rPref + u + rPref * u) + u
  let rF := oneAddMul u (rCoeff + r_d + rCoeff * r_d) + u
  let prefNormMax := 24.0 * ε / rMin
  let aCoeffNorm := oneAddMul u
    (oneAddMul u (aPref * tMax * rMax) + oneAddMul rPref (aT * prefNormMax) + aPref * aT * rMax) +
    eta * rMax
  rF * prefNormMax * tMax + oneAddMul u (oneAddMul r_d aCoeffNorm) + Float.sqrt 3.0 * eta

/-- Executable `Float` evaluator matching `ljMultiForceErrorBound` without `(1.0 + u)^k - 1.0` cancellation. -/
def ljMultiForceErrorBoundFloat
    (M : Nat) (rMin σ ε u pairBound : Float) : Float :=
  if M == 0 then
    0.0
  else
    let sr := σ / rMin
    let sr2Max := sr * sr
    let sr6Max := sr2Max * sr2Max * sr2Max
    let sr12Max := sr6Max * sr6Max
    let twoSr12 := 2.0 * sr12Max
    let tMax := if twoSr12 >= sr6Max then twoSr12 else sr6Max
    let fMax := (24.0 * ε / rMin) * tMax
    let powMinus1 := powOneAddMinusOneFloat u (M - 1)
    let mF := M.toFloat
    powMinus1 * mF * fMax + (pairBound + powMinus1 * pairBound) * mF

/-! ### Executable `Model fmt` Evaluators & Schedule Abstraction -/

/-- Unfused IEEE-754 pair-force evaluation matching `LennardJones.ljPairForceFloat`. -/
def ljPairForceUnfused {fmt : FloatFormat} (eps sig2 : Model fmt) (d : Vec3 (Model fmt)) :
    Vec3 (Model fmt) :=
  let r2 := Model.add (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y)) (Model.mul d.z d.z)
  let sr2 := Model.div sig2 r2
  let sr4 := Model.mul sr2 sr2
  let sr6 := Model.mul sr4 sr2
  let sr12 := Model.mul sr6 sr6
  let t := Model.sub (Model.mul (2 : Model fmt) sr12) sr6
  let pref := Model.div (Model.mul (24 : Model fmt) eps) r2
  let coeff := Model.mul pref t
  ⟨Model.neg (Model.mul coeff d.x),
   Model.neg (Model.mul coeff d.y),
   Model.neg (Model.mul coeff d.z)⟩

/-- FMA-contracted IEEE-754 pair-force evaluation matching Warp's `--fmad=true` schedule. -/
def ljPairForceFma {fmt : FloatFormat} (eps sig2 : Model fmt) (d : Vec3 (Model fmt)) :
    Vec3 (Model fmt) :=
  let r2 := Model.fma d.z d.z (Model.fma d.y d.y (Model.mul d.x d.x))
  let sr2 := Model.div sig2 r2
  let sr4 := Model.mul sr2 sr2
  let sr6 := Model.mul sr4 sr2
  let sr12 := Model.mul sr6 sr6
  let t := Model.fma (2 : Model fmt) sr12 (Model.neg sr6)
  let pref := Model.div (Model.mul (24 : Model fmt) eps) r2
  let coeff := Model.mul pref t
  ⟨Model.sub 0 (Model.mul coeff d.x),
   Model.sub 0 (Model.mul coeff d.y),
   Model.sub 0 (Model.mul coeff d.z)⟩

/-- IEEE-754 pair-force evaluation matching NVVM PTX output (`wp.dot`, `sr2 * sr4`, `fma(sr6, sr6, sr12)`). -/
def ljPairForcePtx {fmt : FloatFormat} (eps sig2 : Model fmt) (d : Vec3 (Model fmt)) :
    Vec3 (Model fmt) :=
  let r2 := Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))
  let sr2 := Model.div sig2 r2
  let sr4 := Model.mul sr2 sr2
  let sr6 := Model.mul sr2 sr4
  let sr12 := Model.mul sr6 sr6
  let t := Model.sub (Model.fma sr6 sr6 sr12) sr6
  let pref := Model.div (Model.mul eps (24 : Model fmt)) r2
  let coeff := Model.mul pref t
  ⟨Model.sub 0 (Model.mul d.x coeff),
   Model.sub 0 (Model.mul d.y coeff),
   Model.sub 0 (Model.mul d.z coeff)⟩

/-- Schedule-polymorphic predicate for the LJ pair-force scalar coefficient `(24*eps/r^2)*(2*sr12 - sr6)`. -/
def IsLJPairCoeffEval (fmt : FloatFormat) (eps sig2 : Model fmt) (_d : Vec3 (Model fmt))
    (d₀ : Vec3 ℝ) (r_d : ℝ) (coeff : Model fmt) : Prop :=
  ∃ r2 sr2 sr4 sr6 sr12 t pref : Model fmt,
    Model.isFinite r2 = true ∧
    MixedError (Model.toReal r2) (Vec3.normSq d₀)
      ((1 + Model.unitRoundoffAt fmt) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1)
      (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) ∧
    sr2 = Model.div sig2 r2 ∧ Model.isFinite sr2 = true ∧
    sr4 = Model.mul sr2 sr2 ∧ Model.isFinite sr4 = true ∧
    (sr6 = Model.mul sr4 sr2 ∨ sr6 = Model.mul sr2 sr4) ∧ Model.isFinite sr6 = true ∧
    sr12 = Model.mul sr6 sr6 ∧ Model.isFinite sr12 = true ∧
    (t = Model.sub (Model.mul (2 : Model fmt) sr12) sr6 ∨
      t = Model.fma (2 : Model fmt) sr12 (Model.neg sr6) ∨
      t = Model.sub (Model.fma sr6 sr6 sr12) sr6) ∧
    Model.isFinite t = true ∧
    (pref = Model.div (Model.mul (24 : Model fmt) eps) r2 ∨
      pref = Model.div (Model.mul eps (24 : Model fmt)) r2) ∧
    Model.isFinite pref = true ∧
    coeff = Model.mul pref t ∧ Model.isFinite coeff = true

/-- Schedule-polymorphic predicate covering unfused, FMA-contracted, and emitted PTX LJ force schedules. -/
def IsLJPairForceEval (fmt : FloatFormat) (eps sig2 : Model fmt) (d : Vec3 (Model fmt))
    (d₀ : Vec3 ℝ) (r_d : ℝ) (out : Vec3 (Model fmt)) : Prop :=
  ∃ coeff : Model fmt,
    IsLJPairCoeffEval fmt eps sig2 d d₀ r_d coeff ∧
    (out.x = Model.neg (Model.mul coeff d.x) ∨
      out.x = Model.neg (Model.mul d.x coeff) ∨
      out.x = Model.sub 0 (Model.mul coeff d.x) ∨
      out.x = Model.sub 0 (Model.mul d.x coeff) ∨
      out.x = Model.fma (Model.neg coeff) d.x 0 ∨
      out.x = Model.fma d.x (Model.neg coeff) 0) ∧
    Model.isFinite out.x = true ∧
    (out.y = Model.neg (Model.mul coeff d.y) ∨
      out.y = Model.neg (Model.mul d.y coeff) ∨
      out.y = Model.sub 0 (Model.mul coeff d.y) ∨
      out.y = Model.sub 0 (Model.mul d.y coeff) ∨
      out.y = Model.fma (Model.neg coeff) d.y 0 ∨
      out.y = Model.fma d.y (Model.neg coeff) 0) ∧
    Model.isFinite out.y = true ∧
    (out.z = Model.neg (Model.mul coeff d.z) ∨
      out.z = Model.neg (Model.mul d.z coeff) ∨
      out.z = Model.sub 0 (Model.mul coeff d.z) ∨
      out.z = Model.sub 0 (Model.mul d.z coeff) ∨
      out.z = Model.fma (Model.neg coeff) d.z 0 ∨
      out.z = Model.fma d.z (Model.neg coeff) 0) ∧
    Model.isFinite out.z = true

/-! ### Helper Lemmas -/

private theorem toReal_natCast_exact_of_le (fmt : FloatFormat) (hfmt : fmt.isIEEE = true)
    (n : Nat) (hn : n < 2 ^ (fmt.fracWidth + 1))
    (hmax : (n : ℝ) ≤ Model.toReal (Model.posMaxFinite fmt)) :
    Model.isFinite (n : Model fmt) = true ∧ Model.toReal (n : Model fmt) = n := by
  rw [Model.natCast_def]
  have hexp : fmt.minSubnormalExponent ≤ 0 := by
    have := fmt.exponentBias_pos
    simp only [FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent,
      Int.ofNat_eq_natCast]
    omega
  have hd : ({ negative := false, significand := n, exponent := 0 } : FloatLib.Numerics.Dyadic).toReal =
      (n : ℝ) := by
    simp [FloatLib.Numerics.Dyadic.toReal, FloatLib.Numerics.Dyadic.signedSignificand]
  have hbound : |({ negative := false, significand := n, exponent := 0 } : FloatLib.Numerics.Dyadic).toReal| ≤
      Model.toReal (Model.posMaxFinite fmt) := by
    rw [hd, abs_of_nonneg (Nat.cast_nonneg n)]
    exact hmax
  have hres := Model.roundDyadic_of_representable fmt hfmt
    { negative := false, significand := n, exponent := 0 } n 0 (by simp) hn hexp hbound
  exact ⟨hres.1, hres.2.trans hd⟩

private theorem toReal_posMaxFinite_binary32_ge_24 :
    (24 : ℝ) ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary32) := by
  rw [Model.toReal_posMaxFinite_of_eq FloatFormat.binary32
    (significand := 16777215) (exponent := 104) (by decide) (by decide)]
  norm_num

private theorem toReal_posMaxFinite_binary64_ge_24 :
    (24 : ℝ) ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary64) := by
  rw [Model.toReal_posMaxFinite_of_eq FloatFormat.binary64
    (significand := 9007199254740991) (exponent := 971) (by decide) (by decide)]
  calc
    (24 : ℝ) ≤ (9007199254740991 : ℝ) * 1 := by norm_num
    _ ≤ (9007199254740991 : ℝ) * (2 : ℝ) ^ (971 : ℤ) := by
      gcongr
      exact one_le_zpow₀ (by norm_num) (by norm_num)

private theorem toReal_two_binary32 :
    Model.isFinite (2 : Model FloatFormat.binary32) = true ∧
      Model.toReal (2 : Model FloatFormat.binary32) = 2 :=
  toReal_natCast_exact_of_le FloatFormat.binary32 FloatFormat.isIEEE_binary32 2
    (by decide) (by exact le_trans (by norm_num) toReal_posMaxFinite_binary32_ge_24)

private theorem toReal_twentyFour_binary32 :
    Model.isFinite (24 : Model FloatFormat.binary32) = true ∧
      Model.toReal (24 : Model FloatFormat.binary32) = 24 :=
  toReal_natCast_exact_of_le FloatFormat.binary32 FloatFormat.isIEEE_binary32 24
    (by decide) (by simpa using toReal_posMaxFinite_binary32_ge_24)

private theorem toReal_two_binary64 :
    Model.isFinite (2 : Model FloatFormat.binary64) = true ∧
      Model.toReal (2 : Model FloatFormat.binary64) = 2 :=
  toReal_natCast_exact_of_le FloatFormat.binary64 FloatFormat.isIEEE_binary64 2
    (by decide) (by exact le_trans (by norm_num) toReal_posMaxFinite_binary64_ge_24)

private theorem toReal_twentyFour_binary64 :
    Model.isFinite (24 : Model FloatFormat.binary64) = true ∧
      Model.toReal (24 : Model FloatFormat.binary64) = 24 :=
  toReal_natCast_exact_of_le FloatFormat.binary64 FloatFormat.isIEEE_binary64 24
    (by decide) (by simpa using toReal_posMaxFinite_binary64_ge_24)

private theorem abs_sub_le_max_of_nonneg {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    |x - y| ≤ max x y := by
  rw [abs_sub_le_iff]
  constructor
  · linarith [le_max_left x y]
  · linarith [le_max_right x y]

private theorem norm_absVec {v : Vec3 ℝ} :
    ‖(⟨|v.x|, |v.y|, |v.z|⟩ : Vec3 ℝ)‖ = ‖v‖ := by
  rw [Vec3.norm_eq_norm, Vec3.norm_eq_norm]
  unfold Vec3.norm Vec3.normSq Vec3.dot
  simp only [abs_mul_abs_self]

private theorem norm_le_of_componentwise_le {u v : Vec3 ℝ}
    (hx : |u.x| ≤ v.x) (hy : |u.y| ≤ v.y) (hz : |u.z| ≤ v.z) :
    ‖u‖ ≤ ‖v‖ := by
  rw [Vec3.norm_eq_norm, Vec3.norm_eq_norm]
  unfold Vec3.norm Vec3.normSq Vec3.dot
  apply Real.sqrt_le_sqrt
  have hx2 : u.x * u.x ≤ v.x * v.x := by
    nlinarith [abs_nonneg u.x, sq_abs u.x, hx]
  have hy2 : u.y * u.y ≤ v.y * v.y := by
    nlinarith [abs_nonneg u.y, sq_abs u.y, hy]
  have hz2 : u.z * u.z ≤ v.z * v.z := by
    nlinarith [abs_nonneg u.z, sq_abs u.z, hz]
  linarith

private theorem vec3_norm_add_abs_le {u v : Vec3 ℝ} {A B : ℝ} (hA : 0 ≤ A) (hB : 0 ≤ B)
    (hx : |u.x| ≤ A * |v.x| + B) (hy : |u.y| ≤ A * |v.y| + B) (hz : |u.z| ≤ A * |v.z| + B) :
    ‖u‖ ≤ A * ‖v‖ + Real.sqrt 3 * B := by
  let aVec : Vec3 ℝ := A • ⟨|v.x|, |v.y|, |v.z|⟩
  let bVec : Vec3 ℝ := ⟨B, B, B⟩
  have hcomp : ‖u‖ ≤ ‖aVec + bVec‖ := norm_le_of_componentwise_le hx hy hz
  have haNorm : ‖aVec‖ = A * ‖v‖ := by
    rw [norm_smul, Real.norm_of_nonneg hA, norm_absVec]
  have hbNorm : ‖bVec‖ = Real.sqrt 3 * B := by
    rw [Vec3.norm_eq_norm]
    unfold Vec3.norm Vec3.normSq Vec3.dot
    have hsq : B * B + B * B + B * B = 3 * B ^ 2 := by ring
    rw [hsq, Real.sqrt_mul (by norm_num), Real.sqrt_sq hB]
  calc
    ‖u‖ ≤ ‖aVec + bVec‖ := hcomp
    _ ≤ ‖aVec‖ + ‖bVec‖ := norm_add_le aVec bVec
    _ = A * ‖v‖ + Real.sqrt 3 * B := by rw [haNorm, hbNorm]

theorem norm_ljForceExact_le {ε σ rMin : ℝ} {d₀ : Vec3 ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hσ : 0 < σ) (hε : 0 < ε) :
    ‖ljForceExact ε σ d₀‖ ≤
      (24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6) := by
  have hdNorm : 0 < ‖d₀‖ := hrMin.trans_le hrLo
  have hr2 : 0 < Vec3.normSq d₀ := by
    rw [Vec3.normSq_eq_norm_sq]
    positivity
  unfold ljForceExact LennardJones.ljForceCoeff
  rw [norm_smul, Real.norm_eq_abs, abs_neg, abs_mul]
  let sr2 := σ * σ / Vec3.normSq d₀
  let sr6 := sr2 * sr2 * sr2
  have hsr2Nonneg : 0 ≤ sr2 := by positivity
  have hsr6Nonneg : 0 ≤ sr6 := by positivity
  have hsr2Le : sr2 ≤ (σ / rMin) ^ 2 := by
    change σ * σ / Vec3.normSq d₀ ≤ (σ / rMin) ^ 2
    rw [Vec3.normSq_eq_norm_sq, show (σ / rMin) ^ 2 = σ * σ / rMin ^ 2 by ring]
    exact div_le_div_of_nonneg_left (by positivity) (by positivity) (by gcongr)
  have hsr6Le : sr6 ≤ (σ / rMin) ^ 6 := by
    change sr2 * sr2 * sr2 ≤ (σ / rMin) ^ 6
    calc
      sr2 * sr2 * sr2 ≤ (σ / rMin) ^ 2 * (σ / rMin) ^ 2 * (σ / rMin) ^ 2 := by gcongr
      _ = (σ / rMin) ^ 6 := by ring
  have hsr12Le : sr6 * sr6 ≤ (σ / rMin) ^ 12 := by
    calc
      sr6 * sr6 ≤ (σ / rMin) ^ 6 * (σ / rMin) ^ 6 := by gcongr
      _ = (σ / rMin) ^ 12 := by ring
  have htLe : |2 * (sr6 * sr6) - sr6| ≤ max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6) :=
    (abs_sub_le_max_of_nonneg (by positivity) hsr6Nonneg).trans
      (max_le_max (by linarith) hsr6Le)
  have hprefPos : 0 ≤ 24 * ε / Vec3.normSq d₀ := by positivity
  have hprefAbs : |24 * ε / Vec3.normSq d₀| * ‖d₀‖ = 24 * ε / ‖d₀‖ := by
    rw [abs_of_nonneg hprefPos, Vec3.normSq_eq_norm_sq]
    field_simp [hdNorm.ne']
  have hprefLe : 24 * ε / ‖d₀‖ ≤ 24 * ε / rMin :=
    div_le_div_of_nonneg_left (by positivity) hrMin hrLo
  rw [mul_assoc, mul_comm |2 * (sr6 * sr6) - sr6| ‖d₀‖, ← mul_assoc, hprefAbs]
  exact mul_le_mul hprefLe htLe (abs_nonneg _) (by positivity)

/-! ### `r2` MixedError Lemmas (Unfused and FMA) -/

private theorem mixedError_r2_unfused {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {d : Vec3 (Model fmt)} {d₀ : Vec3 ℝ} {r_d : ℝ}
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hr2Fin : Model.isFinite
      (Model.add (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y)) (Model.mul d.z d.z)) = true) :
    MixedError
      (Model.toReal (Model.add (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y))
        (Model.mul d.z d.z)))
      (Vec3.normSq d₀)
      ((1 + Model.unitRoundoffAt fmt) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1)
      (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) := by
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  let rSq := (1 + u) * (2 * r_d + r_d ^ 2) + u
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  obtain ⟨hxyFin, hzFin⟩ := Model.isFinite_of_isFinite_add hfmt hr2Fin
  obtain ⟨hxFin, hyFin⟩ := Model.isFinite_of_isFinite_add hfmt hxyFin
  have ex : MixedError (Model.toReal (Model.mul d.x d.x)) (d₀.x * d₀.x) rSq η := by
    simpa [u, η, rSq, two_mul, sq] using
      Model.mixedError_toReal_mul hfmt hxFin hd.1.2 hd.1.2
  have ey : MixedError (Model.toReal (Model.mul d.y d.y)) (d₀.y * d₀.y) rSq η := by
    simpa [u, η, rSq, two_mul, sq] using
      Model.mixedError_toReal_mul hfmt hyFin hd.2.1.2 hd.2.1.2
  have ez : MixedError (Model.toReal (Model.mul d.z d.z)) (d₀.z * d₀.z) rSq η := by
    simpa [u, η, rSq, two_mul, sq] using
      Model.mixedError_toReal_mul hfmt hzFin hd.2.2.2 hd.2.2.2
  have exy : MixedError (Model.toReal (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y)))
      (d₀.x * d₀.x + d₀.y * d₀.y) ((1 + u) * rSq + u) ((1 + u) * (η + η)) := by
    simpa [u, max_self] using
      Model.mixedError_toReal_add_of_mul_nonneg hfmt hxyFin ex ey
        (mul_nonneg (mul_self_nonneg d₀.x) (mul_self_nonneg d₀.y))
  have hrSqNonneg : 0 ≤ rSq := ex.r_nonneg
  have hmax : max ((1 + u) * rSq + u) rSq = (1 + u) * rSq + u := by
    apply max_eq_left
    nlinarith
  have exyz := Model.mixedError_toReal_add_of_mul_nonneg hfmt hr2Fin exy ez
    (mul_nonneg (add_nonneg (mul_self_nonneg d₀.x) (mul_self_nonneg d₀.y)) (mul_self_nonneg d₀.z))
  rw [hmax] at exyz
  refine exyz.mono ?_ ?_
  · change (1 + u) * ((1 + u) * rSq + u) + u ≤ (1 + u) ^ 2 * (1 + rSq) - 1
    linarith [show (1 + u) * ((1 + u) * rSq + u) + u = (1 + u) ^ 2 * (1 + rSq) - 1 by ring]
  · change (1 + u) * ((1 + u) * (η + η) + η) ≤ 3 * (1 + u) ^ 2 * η
    have hdiff : 3 * (1 + u) ^ 2 * η - (1 + u) * ((1 + u) * (η + η) + η) = u * (1 + u) * η := by
      ring
    nlinarith [mul_nonneg (mul_nonneg hu (by linarith : 0 ≤ 1 + u)) hη]

private theorem mixedError_r2_fma_triple {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {a b c : Model fmt} {a₀ b₀ c₀ r_d : ℝ} {d₀ : Vec3 ℝ}
    (ha : Model.isFinite a = true ∧ MixedError (Model.toReal a) a₀ r_d 0)
    (hb : Model.isFinite b = true ∧ MixedError (Model.toReal b) b₀ r_d 0)
    (hc : Model.isFinite c = true ∧ MixedError (Model.toReal c) c₀ r_d 0)
    (hsumSq : c₀ * c₀ + (b₀ * b₀ + a₀ * a₀) = Vec3.normSq d₀)
    (hr2Fin : Model.isFinite
      (Model.fma c c (Model.fma b b (Model.mul a a))) = true) :
    MixedError
      (Model.toReal (Model.fma c c (Model.fma b b (Model.mul a a))))
      (Vec3.normSq d₀)
      ((1 + Model.unitRoundoffAt fmt) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1)
      (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) := by
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  let rSq := (1 + u) * (2 * r_d + r_d ^ 2) + u
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have hrd : 0 ≤ r_d := ha.2.r_nonneg
  have h1u : 0 ≤ 1 + u := by linarith
  obtain ⟨_, _, hxyFin⟩ := Model.isFinite_of_isFinite_fma hfmt hr2Fin
  obtain ⟨_, _, hxFin⟩ := Model.isFinite_of_isFinite_fma hfmt hxyFin
  have ex : MixedError (Model.toReal (Model.mul a a)) (a₀ * a₀) rSq η := by
    simpa [u, η, rSq, two_mul, sq] using
      Model.mixedError_toReal_mul hfmt hxFin ha.2 ha.2
  have efma1 := Model.mixedError_toReal_fma hfmt hxyFin hb.2 hb.2 ex
  have hr2dLe : 2 * r_d + r_d ^ 2 ≤ rSq := by
    dsimp [rSq]
    nlinarith [mul_nonneg hu (by positivity : 0 ≤ 2 * r_d + r_d ^ 2)]
  have hrSqNonneg : 0 ≤ rSq := ex.r_nonneg
  have h1urSq : 0 ≤ (1 + u) * rSq + u := add_nonneg (mul_nonneg h1u hrSqNonneg) hu
  have exy : MixedError (Model.toReal (Model.fma b b (Model.mul a a)))
      (b₀ * b₀ + a₀ * a₀) ((1 + u) * rSq + u) ((2 + u) * η) := by
    refine ⟨h1urSq, mul_nonneg (by linarith) hη, ?_⟩
    have hbnd := efma1.bound
    have hy2 : 0 ≤ b₀ * b₀ := mul_self_nonneg b₀
    have hx2 : 0 ≤ a₀ * a₀ := mul_self_nonneg a₀
    have habs : |b₀ * b₀ + a₀ * a₀| = b₀ * b₀ + a₀ * a₀ :=
      abs_of_nonneg (add_nonneg hy2 hx2)
    rw [habs]
    have hmul : (r_d + r_d + r_d * r_d) * |b₀ * b₀| ≤ rSq * (b₀ * b₀) := by
      rw [abs_of_nonneg hy2]
      have : r_d + r_d + r_d * r_d = 2 * r_d + r_d ^ 2 := by ring
      rw [this]
      exact mul_le_mul_of_nonneg_right hr2dLe hy2
    have hcombine : u * (b₀ * b₀ + a₀ * a₀) +
        ((1 + u) * ((r_d + r_d + r_d * r_d) * |b₀ * b₀| +
          ((1 + r_d) * 0 * |b₀| + (1 + r_d) * 0 * |b₀| + 0 * 0) +
          (rSq * |a₀ * a₀| + η)) + η) ≤
        ((1 + u) * rSq + u) * (b₀ * b₀ + a₀ * a₀) + (2 + u) * η := by
      rw [abs_of_nonneg hx2]
      nlinarith [mul_le_mul_of_nonneg_left hmul h1u]
    have hsplit : u * |b₀ * b₀ + a₀ * a₀| = u * (b₀ * b₀ + a₀ * a₀) := by
      rw [habs]
    linarith [hbnd, hsplit, hcombine]
  have efma2 := Model.mixedError_toReal_fma hfmt hr2Fin hc.2 hc.2 exy
  have hr2dLe2 : 2 * r_d + r_d ^ 2 ≤ (1 + u) * rSq + u := by
    nlinarith [hr2dLe, mul_nonneg hu hrSqNonneg]
  have hrFinal : 0 ≤ (1 + u) ^ 2 * (1 + rSq) - 1 := by
    have : (1 + u) ^ 2 * (1 + rSq) - 1 = u + (1 + u) * ((1 + u) * rSq + u) := by ring
    rw [this]
    exact add_nonneg hu (mul_nonneg h1u h1urSq)
  refine ⟨hrFinal, mul_nonneg (mul_nonneg (by norm_num) (sq_nonneg _)) hη, ?_⟩
  have hnn : 0 ≤ Vec3.normSq d₀ := Vec3.normSq_nonneg d₀
  have hz2 : 0 ≤ c₀ * c₀ := mul_self_nonneg c₀
  have hxy2 : 0 ≤ b₀ * b₀ + a₀ * a₀ :=
    add_nonneg (mul_self_nonneg b₀) (mul_self_nonneg a₀)
  have hmul2 : (r_d + r_d + r_d * r_d) * |c₀ * c₀| ≤ ((1 + u) * rSq + u) * (c₀ * c₀) := by
    rw [abs_of_nonneg hz2]
    have : r_d + r_d + r_d * r_d = 2 * r_d + r_d ^ 2 := by ring
    rw [this]
    exact mul_le_mul_of_nonneg_right hr2dLe2 hz2
  have hax : |b₀ * b₀ + a₀ * a₀| = b₀ * b₀ + a₀ * a₀ := abs_of_nonneg hxy2
  have hbound2 := efma2.bound
  rw [hsumSq, abs_of_nonneg hnn, hax] at hbound2
  simp only [mul_zero, zero_mul, add_zero] at hbound2
  have hid1 : u * Vec3.normSq d₀ + (1 + u) * (((1 + u) * rSq + u) * Vec3.normSq d₀) =
      ((1 + u) ^ 2 * (1 + rSq) - 1) * Vec3.normSq d₀ := by ring
  have hid2 : (1 + u) * ((2 + u) * η) + η ≤ 3 * (1 + u) ^ 2 * η := by
    have : 3 * (1 + u) ^ 2 * η - ((1 + u) * ((2 + u) * η) + η) = (2 * u ^ 2 + 3 * u) * η := by
      ring
    nlinarith [mul_nonneg (by positivity : 0 ≤ 2 * u ^ 2 + 3 * u) hη]
  rw [abs_of_nonneg hnn]
  calc
    |Model.toReal (Model.fma c c (Model.fma b b (Model.mul a a))) - Vec3.normSq d₀|
      ≤ u * Vec3.normSq d₀ +
          (1 + u) * ((r_d + r_d + r_d * r_d) * |c₀ * c₀| +
            (((1 + u) * rSq + u) * (b₀ * b₀ + a₀ * a₀) + (2 + u) * η)) + η :=
        hbound2.trans_eq (by ring)
    _ ≤ u * Vec3.normSq d₀ +
          (1 + u) * (((1 + u) * rSq + u) * (c₀ * c₀) +
            (((1 + u) * rSq + u) * (b₀ * b₀ + a₀ * a₀) + (2 + u) * η)) + η := by
        gcongr
    _ = (u * Vec3.normSq d₀ + (1 + u) * (((1 + u) * rSq + u) * Vec3.normSq d₀)) +
          ((1 + u) * ((2 + u) * η) + η) := by
        rw [← hsumSq]; ring
    _ ≤ ((1 + u) ^ 2 * (1 + rSq) - 1) * Vec3.normSq d₀ + 3 * (1 + u) ^ 2 * η := by
        rw [hid1]
        linarith [hid2]

private theorem mixedError_r2_fma {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {d : Vec3 (Model fmt)} {d₀ : Vec3 ℝ} {r_d : ℝ}
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hr2Fin : Model.isFinite
      (Model.fma d.z d.z (Model.fma d.y d.y (Model.mul d.x d.x))) = true) :
    MixedError
      (Model.toReal (Model.fma d.z d.z (Model.fma d.y d.y (Model.mul d.x d.x))))
      (Vec3.normSq d₀)
      ((1 + Model.unitRoundoffAt fmt) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1)
      (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) :=
  mixedError_r2_fma_triple hfmt hd.1 hd.2.1 hd.2.2
    (by unfold Vec3.normSq Vec3.dot; ring) hr2Fin

private theorem mixedError_r2_fma_yxz {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {d : Vec3 (Model fmt)} {d₀ : Vec3 ℝ} {r_d : ℝ}
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hr2Fin : Model.isFinite
      (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = true) :
    MixedError
      (Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))))
      (Vec3.normSq d₀)
      ((1 + Model.unitRoundoffAt fmt) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1)
      (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) :=
  mixedError_r2_fma_triple hfmt hd.2.1 hd.1 hd.2.2
    (by unfold Vec3.normSq Vec3.dot; ring) hr2Fin

private theorem ljPairForceUnfused_isEval {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {eps sig2 : Model fmt} {d : Vec3 (Model fmt)} {d₀ : Vec3 ℝ} {r_d : ℝ}
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hr2Fin : Model.isFinite
      (Model.add (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y)) (Model.mul d.z d.z)) = true)
    (houtFin : let out := ljPairForceUnfused eps sig2 d
               Model.isFinite out.x = true ∧ Model.isFinite out.y = true ∧ Model.isFinite out.z = true) :
    IsLJPairForceEval fmt eps sig2 d d₀ r_d (ljPairForceUnfused eps sig2 d) := by
  let r2 := Model.add (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y)) (Model.mul d.z d.z)
  let sr2 := Model.div sig2 r2
  let sr4 := Model.mul sr2 sr2
  let sr6 := Model.mul sr4 sr2
  let sr12 := Model.mul sr6 sr6
  let t := Model.sub (Model.mul (2 : Model fmt) sr12) sr6
  let pref := Model.div (Model.mul (24 : Model fmt) eps) r2
  let coeff := Model.mul pref t
  obtain ⟨hxFin, hyFin, hzFin⟩ := houtFin
  have hxMulFin : Model.isFinite (Model.mul coeff d.x) = true := by
    change Model.isFinite (Model.neg (Model.mul coeff d.x)) = true at hxFin
    rwa [Model.isFinite_neg] at hxFin
  have hcoeffFin : Model.isFinite coeff = true :=
    (Model.isFinite_of_isFinite_mul hfmt hxMulFin).1
  obtain ⟨hprefFin, htFin⟩ := Model.isFinite_of_isFinite_mul hfmt hcoeffFin
  have hmul2Fin : Model.isFinite (Model.mul (2 : Model fmt) sr12) = true :=
    (Model.isFinite_of_isFinite_sub hfmt htFin).1
  have hsr12Fin : Model.isFinite sr12 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hmul2Fin).2
  have hsr6Fin : Model.isFinite sr6 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr12Fin).1
  have hsr4Fin : Model.isFinite sr4 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr6Fin).1
  have hsr2Fin : Model.isFinite sr2 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr4Fin).1
  have hcoeffEval : IsLJPairCoeffEval fmt eps sig2 d d₀ r_d coeff :=
    ⟨r2, sr2, sr4, sr6, sr12, t, pref,
      hr2Fin, mixedError_r2_unfused hfmt hd hr2Fin,
      rfl, hsr2Fin, rfl, hsr4Fin, Or.inl rfl, hsr6Fin, rfl, hsr12Fin,
      Or.inl rfl, htFin, Or.inl rfl, hprefFin, rfl, hcoeffFin⟩
  exact ⟨coeff, hcoeffEval, Or.inl rfl, hxFin, Or.inl rfl, hyFin, Or.inl rfl, hzFin⟩

private theorem ljPairForceFma_isEval {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {eps sig2 : Model fmt} {d : Vec3 (Model fmt)} {d₀ : Vec3 ℝ} {r_d : ℝ}
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hr2Fin : Model.isFinite
      (Model.fma d.z d.z (Model.fma d.y d.y (Model.mul d.x d.x))) = true)
    (houtFin : let out := ljPairForceFma eps sig2 d
               Model.isFinite out.x = true ∧ Model.isFinite out.y = true ∧ Model.isFinite out.z = true) :
    IsLJPairForceEval fmt eps sig2 d d₀ r_d (ljPairForceFma eps sig2 d) := by
  let r2 := Model.fma d.z d.z (Model.fma d.y d.y (Model.mul d.x d.x))
  let sr2 := Model.div sig2 r2
  let sr4 := Model.mul sr2 sr2
  let sr6 := Model.mul sr4 sr2
  let sr12 := Model.mul sr6 sr6
  let t := Model.fma (2 : Model fmt) sr12 (Model.neg sr6)
  let pref := Model.div (Model.mul (24 : Model fmt) eps) r2
  let coeff := Model.mul pref t
  obtain ⟨hxFin, hyFin, hzFin⟩ := houtFin
  have hxMulFin : Model.isFinite (Model.mul coeff d.x) = true := by
    change Model.isFinite (Model.sub 0 (Model.mul coeff d.x)) = true at hxFin
    exact (Model.isFinite_of_isFinite_sub hfmt hxFin).2
  have hcoeffFin : Model.isFinite coeff = true :=
    (Model.isFinite_of_isFinite_mul hfmt hxMulFin).1
  obtain ⟨hprefFin, htFin⟩ := Model.isFinite_of_isFinite_mul hfmt hcoeffFin
  have hsr12Fin : Model.isFinite sr12 = true :=
    (Model.isFinite_of_isFinite_fma hfmt htFin).2.1
  have hsr6Fin : Model.isFinite sr6 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr12Fin).1
  have hsr4Fin : Model.isFinite sr4 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr6Fin).1
  have hsr2Fin : Model.isFinite sr2 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr4Fin).1
  have hcoeffEval : IsLJPairCoeffEval fmt eps sig2 d d₀ r_d coeff :=
    ⟨r2, sr2, sr4, sr6, sr12, t, pref,
      hr2Fin, mixedError_r2_fma hfmt hd hr2Fin,
      rfl, hsr2Fin, rfl, hsr4Fin, Or.inl rfl, hsr6Fin, rfl, hsr12Fin,
      Or.inr (Or.inl rfl), htFin, Or.inl rfl, hprefFin, rfl, hcoeffFin⟩
  exact ⟨coeff, hcoeffEval,
    Or.inr (Or.inr (Or.inl rfl)), hxFin,
    Or.inr (Or.inr (Or.inl rfl)), hyFin,
    Or.inr (Or.inr (Or.inl rfl)), hzFin⟩

theorem ljPairForcePtx_isEval {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {eps sig2 : Model fmt} {d : Vec3 (Model fmt)} {d₀ : Vec3 ℝ} {r_d : ℝ}
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hr2Fin : Model.isFinite
      (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = true)
    (houtFin : let out := ljPairForcePtx eps sig2 d
               Model.isFinite out.x = true ∧ Model.isFinite out.y = true ∧ Model.isFinite out.z = true) :
    IsLJPairForceEval fmt eps sig2 d d₀ r_d (ljPairForcePtx eps sig2 d) := by
  let r2 := Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))
  let sr2 := Model.div sig2 r2
  let sr4 := Model.mul sr2 sr2
  let sr6 := Model.mul sr2 sr4
  let sr12 := Model.mul sr6 sr6
  let t := Model.sub (Model.fma sr6 sr6 sr12) sr6
  let pref := Model.div (Model.mul eps (24 : Model fmt)) r2
  let coeff := Model.mul pref t
  obtain ⟨hxFin, hyFin, hzFin⟩ := houtFin
  have hxMulFin : Model.isFinite (Model.mul d.x coeff) = true := by
    change Model.isFinite (Model.sub 0 (Model.mul d.x coeff)) = true at hxFin
    exact (Model.isFinite_of_isFinite_sub hfmt hxFin).2
  have hcoeffFin : Model.isFinite coeff = true :=
    (Model.isFinite_of_isFinite_mul hfmt hxMulFin).2
  obtain ⟨hprefFin, htFin⟩ := Model.isFinite_of_isFinite_mul hfmt hcoeffFin
  have htwoSr12Fin : Model.isFinite (Model.fma sr6 sr6 sr12) = true :=
    (Model.isFinite_of_isFinite_sub hfmt htFin).1
  have hsr12Fin : Model.isFinite sr12 = true :=
    (Model.isFinite_of_isFinite_fma hfmt htwoSr12Fin).2.2
  have hsr6Fin : Model.isFinite sr6 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr12Fin).1
  have hsr4Fin : Model.isFinite sr4 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr6Fin).2
  have hsr2Fin : Model.isFinite sr2 = true :=
    (Model.isFinite_of_isFinite_mul hfmt hsr4Fin).1
  have hcoeffEval : IsLJPairCoeffEval fmt eps sig2 d d₀ r_d coeff :=
    ⟨r2, sr2, sr4, sr6, sr12, t, pref,
      hr2Fin, mixedError_r2_fma_yxz hfmt hd hr2Fin,
      rfl, hsr2Fin, rfl, hsr4Fin, Or.inr rfl, hsr6Fin, rfl, hsr12Fin,
      Or.inr (Or.inr rfl), htFin, Or.inr rfl, hprefFin, rfl, hcoeffFin⟩
  exact ⟨coeff, hcoeffEval,
    Or.inr (Or.inr (Or.inr (Or.inl rfl))), hxFin,
    Or.inr (Or.inr (Or.inr (Or.inl rfl))), hyFin,
    Or.inr (Or.inr (Or.inr (Or.inl rfl))), hzFin⟩

/-! ### Componentwise Force Error Lemma -/

private theorem component_force_error {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {coeff d_k out_k : Model fmt} {coeff₀ d₀_k rCoeff aCoeff r_d : ℝ}
    (hcoeffFin : Model.isFinite coeff = true)
    (ecoeff : MixedError (Model.toReal coeff) coeff₀ rCoeff aCoeff)
    (edk : MixedError (Model.toReal d_k) d₀_k r_d 0)
    (houtFin : Model.isFinite out_k = true)
    (hout : out_k = Model.neg (Model.mul coeff d_k) ∨
            out_k = Model.neg (Model.mul d_k coeff) ∨
            out_k = Model.sub 0 (Model.mul coeff d_k) ∨
            out_k = Model.sub 0 (Model.mul d_k coeff) ∨
            out_k = Model.fma (Model.neg coeff) d_k 0 ∨
            out_k = Model.fma d_k (Model.neg coeff) 0) :
    |Model.toReal out_k - (-(coeff₀ * d₀_k))| ≤
      (((1 + Model.unitRoundoffAt fmt) * (rCoeff + r_d + rCoeff * r_d) +
          Model.unitRoundoffAt fmt) * |coeff₀| +
        (1 + Model.unitRoundoffAt fmt) * (1 + r_d) * aCoeff) * |d₀_k| +
      Model.underflowErrorAt fmt := by
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  let rF := (1 + u) * (rCoeff + r_d + rCoeff * r_d) + u
  have hmulCase (hmulFin : Model.isFinite (Model.mul coeff d_k) = true)
      (heq : Model.toReal out_k = -Model.toReal (Model.mul coeff d_k)) :
      |Model.toReal out_k - (-(coeff₀ * d₀_k))| ≤
        (rF * |coeff₀| + (1 + u) * (1 + r_d) * aCoeff) * |d₀_k| + η := by
    have emul := Model.mixedError_toReal_mul hfmt hmulFin ecoeff edk
    have eneg := emul.neg
    rw [← heq] at eneg
    have hb := eneg.bound
    simp only [abs_neg, abs_mul, mul_zero, zero_mul, add_zero] at hb
    refine hb.trans_eq ?_
    dsimp [rF, u, η]
    ring
  have hmulCommCase (hmulFin : Model.isFinite (Model.mul d_k coeff) = true)
      (heq : Model.toReal out_k = -Model.toReal (Model.mul d_k coeff)) :
      |Model.toReal out_k - (-(coeff₀ * d₀_k))| ≤
        (rF * |coeff₀| + (1 + u) * (1 + r_d) * aCoeff) * |d₀_k| + η := by
    have emul := Model.mixedError_toReal_mul hfmt hmulFin edk ecoeff
    have eneg := emul.neg
    rw [← heq] at eneg
    have hb := eneg.bound
    simp only [abs_neg, abs_mul, mul_zero, zero_mul, add_zero] at hb
    rw [mul_comm d₀_k coeff₀] at hb
    refine hb.trans_eq ?_
    dsimp [rF, u, η]
    ring
  rcases hout with h1 | h1c | h2 | h2c | h3 | h3c
  · have hmulFin : Model.isFinite (Model.mul coeff d_k) = true := by
      rw [h1, Model.isFinite_neg] at houtFin
      exact houtFin
    exact hmulCase hmulFin (by rw [h1, Model.toReal_neg _ hmulFin])
  · have hmulFin : Model.isFinite (Model.mul d_k coeff) = true := by
      rw [h1c, Model.isFinite_neg] at houtFin
      exact houtFin
    exact hmulCommCase hmulFin (by rw [h1c, Model.toReal_neg _ hmulFin])
  · have hmulFin : Model.isFinite (Model.mul coeff d_k) = true := by
      rw [h2] at houtFin
      exact (Model.isFinite_of_isFinite_sub hfmt houtFin).2
    have heq : Model.toReal out_k = -Model.toReal (Model.mul coeff d_k) := by
      rw [h2]
      exact Model.toReal_sub_of_isZero_left (0 : Model fmt) (Model.mul coeff d_k) hfmt
        (by simp [Model.zero_eq_posZero]) hmulFin
    exact hmulCase hmulFin heq
  · have hmulFin : Model.isFinite (Model.mul d_k coeff) = true := by
      rw [h2c] at houtFin
      exact (Model.isFinite_of_isFinite_sub hfmt houtFin).2
    have heq : Model.toReal out_k = -Model.toReal (Model.mul d_k coeff) := by
      rw [h2c]
      exact Model.toReal_sub_of_isZero_left (0 : Model fmt) (Model.mul d_k coeff) hfmt
        (by simp [Model.zero_eq_posZero]) hmulFin
    exact hmulCommCase hmulFin heq
  · rw [h3] at houtFin ⊢
    have enegCoeff : MixedError (Model.toReal (Model.neg coeff)) (-coeff₀) rCoeff aCoeff :=
      Model.mixedError_toReal_neg hcoeffFin ecoeff
    have ezero : MixedError (Model.toReal (0 : Model fmt)) 0 0 0 := by
      rw [Model.zero_eq_posZero, Model.toReal_posZero]
      exact MixedError.refl 0
    have efma := Model.mixedError_toReal_fma hfmt houtFin enegCoeff edk ezero
    have hbound := efma.bound
    simp only [abs_zero, mul_zero, add_zero, abs_neg, abs_mul, neg_mul] at hbound
    refine hbound.trans_eq ?_
    ring
  · rw [h3c] at houtFin ⊢
    have enegCoeff : MixedError (Model.toReal (Model.neg coeff)) (-coeff₀) rCoeff aCoeff :=
      Model.mixedError_toReal_neg hcoeffFin ecoeff
    have ezero : MixedError (Model.toReal (0 : Model fmt)) 0 0 0 := by
      rw [Model.zero_eq_posZero, Model.toReal_posZero]
      exact MixedError.refl 0
    have efma := Model.mixedError_toReal_fma hfmt houtFin edk enegCoeff ezero
    have hbound := efma.bound
    simp only [abs_zero, mul_zero, add_zero, abs_neg, abs_mul, mul_neg] at hbound
    rw [mul_comm d₀_k coeff₀] at hbound
    refine hbound.trans_eq ?_
    ring

/-! ### Main Certified Error Bounds -/

private theorem mixedError_mul_le {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {x y : Model fmt} {x₀ y₀ rx ry ax ay X Y : ℝ}
    (hfin : Model.isFinite (Model.mul x y) = true)
    (ex : MixedError (Model.toReal x) x₀ rx ax)
    (ey : MixedError (Model.toReal y) y₀ ry ay)
    (hx0 : 0 ≤ x₀) (hy0 : 0 ≤ y₀) (hxLe : x₀ ≤ X) (hyLe : y₀ ≤ Y) :
    MixedError (Model.toReal (Model.mul x y)) (x₀ * y₀)
      ((1 + Model.unitRoundoffAt fmt) * (rx + ry + rx * ry) + Model.unitRoundoffAt fmt)
      ((1 + Model.unitRoundoffAt fmt) * ((1 + ry) * ax * Y + (1 + rx) * ay * X + ax * ay) +
        Model.underflowErrorAt fmt) := by
  have hraw := Model.mixedError_toReal_mul hfmt hfin ex ey
  have hrx : 0 ≤ rx := ex.r_nonneg
  have hax : 0 ≤ ax := ex.a_nonneg
  have hry : 0 ≤ ry := ey.r_nonneg
  have hay : 0 ≤ ay := ey.a_nonneg
  have h1u : 0 ≤ 1 + Model.unitRoundoffAt fmt := by
    linarith [Model.unitRoundoffAt_pos fmt]
  refine hraw.mono le_rfl ?_
  rw [abs_of_nonneg hx0, abs_of_nonneg hy0]
  gcongr

private theorem mixedError_sq_le {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {x : Model fmt} {x₀ r a X : ℝ}
    (hfin : Model.isFinite (Model.mul x x) = true)
    (ex : MixedError (Model.toReal x) x₀ r a)
    (hx0 : 0 ≤ x₀) (hxLe : x₀ ≤ X) :
    MixedError (Model.toReal (Model.mul x x)) (x₀ * x₀)
      ((1 + Model.unitRoundoffAt fmt) * (2 * r + r ^ 2) + Model.unitRoundoffAt fmt)
      ((1 + Model.unitRoundoffAt fmt) * (2 * (1 + r) * a * X + a ^ 2) +
        Model.underflowErrorAt fmt) := by
  have h := mixedError_mul_le hfmt hfin ex ex hx0 hx0 hxLe hxLe
  refine h.mono (le_of_eq (by ring)) (le_of_eq (by ring))

private theorem mixedError_t_le {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    {sr6 sr12 t : Model fmt} {sr6₀ sr12₀ rSr6 aSr6 rSr12 aSr12 sr6Max sr12Max : ℝ}
    (hsr6Fin : Model.isFinite sr6 = true)
    (htFin : Model.isFinite t = true)
    (ht : t = Model.sub (Model.mul (2 : Model fmt) sr12) sr6 ∨
          t = Model.fma (2 : Model fmt) sr12 (Model.neg sr6) ∨
          t = Model.sub (Model.fma sr6 sr6 sr12) sr6)
    (hsr6Err : MixedError (Model.toReal sr6) sr6₀ rSr6 aSr6)
    (hsr12Err : MixedError (Model.toReal sr12) sr12₀ rSr12 aSr12)
    (hsr6_0 : 0 ≤ sr6₀) (hsr12_0 : 0 ≤ sr12₀)
    (hsr6Le : sr6₀ ≤ sr6Max) (hsr12Le : sr12₀ ≤ sr12Max)
    (hsr12_eq : sr12₀ = sr6₀ * sr6₀)
    (hrSr12_ge : 2 * rSr6 + rSr6 ^ 2 ≤ rSr12)
    (haSr12_ge : 2 * (1 + rSr6) * aSr6 * sr6Max + aSr6 ^ 2 ≤ aSr12) :
    MixedError (Model.toReal t) (2 * sr12₀ - sr6₀) (Model.unitRoundoffAt fmt)
      ((1 + Model.unitRoundoffAt fmt) *
        (2 * ((1 + Model.unitRoundoffAt fmt) * rSr12 + Model.unitRoundoffAt fmt) * sr12Max +
          ((1 + Model.unitRoundoffAt fmt) * (2 * aSr12) + Model.underflowErrorAt fmt) +
          rSr6 * sr6Max + aSr6)) := by
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have h1u : 0 ≤ 1 + u := by linarith
  let r2Sr12 := (1 + u) * rSr12 + u
  let a2Sr12 := (1 + u) * (2 * aSr12) + η
  have hsubTail {twoSr12 : Model fmt}
      (htEq : t = Model.sub twoSr12 sr6)
      (em2' : MixedError (Model.toReal twoSr12) (2 * sr12₀) r2Sr12 a2Sr12) :
      MixedError (Model.toReal t) (2 * sr12₀ - sr6₀) u
        ((1 + u) * (2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6)) := by
    have htFinSub : Model.isFinite (Model.sub twoSr12 sr6) = true := by
      rw [← htEq]; exact htFin
    have esub := Model.mixedError_toReal_sub hfmt htFinSub em2' hsr6Err
    rw [← htEq] at esub
    refine esub.mono le_rfl ?_
    have hr2Sr12 : 0 ≤ r2Sr12 := em2'.r_nonneg
    have hrSr6 : 0 ≤ rSr6 := hsr6Err.r_nonneg
    rw [abs_of_nonneg (mul_nonneg (by norm_num) hsr12_0), abs_of_nonneg hsr6_0]
    have h1' : r2Sr12 * (2 * sr12₀) ≤ 2 * r2Sr12 * sr12Max := by
      calc
        r2Sr12 * (2 * sr12₀) = 2 * (r2Sr12 * sr12₀) := by ring
        _ ≤ 2 * (r2Sr12 * sr12Max) :=
          mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsr12Le hr2Sr12) (by norm_num)
        _ = 2 * r2Sr12 * sr12Max := by ring
    have h2' : rSr6 * sr6₀ ≤ rSr6 * sr6Max := mul_le_mul_of_nonneg_left hsr6Le hrSr6
    change (1 + u) * (r2Sr12 * (2 * sr12₀) + a2Sr12 + (rSr6 * sr6₀ + aSr6)) ≤
      (1 + u) * (2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6)
    have hsum : r2Sr12 * (2 * sr12₀) + a2Sr12 + (rSr6 * sr6₀ + aSr6) ≤
        2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6 := by
      linarith only [h1', h2']
    exact mul_le_mul_of_nonneg_left hsum h1u
  have e2 : MixedError (Model.toReal (2 : Model fmt)) 2 0 0 := MixedError.of_eq h2.2
  rcases ht with hsub | hfma | hfmaSq
  · have htFinSub : Model.isFinite (Model.sub (Model.mul (2 : Model fmt) sr12) sr6) = true := by
      rw [← hsub]; exact htFin
    have hmul2Fin : Model.isFinite (Model.mul (2 : Model fmt) sr12) = true :=
      (Model.isFinite_of_isFinite_sub hfmt htFinSub).1
    have em2 := Model.mixedError_toReal_mul hfmt hmul2Fin e2 hsr12Err
    have em2' : MixedError (Model.toReal (Model.mul (2 : Model fmt) sr12))
        (2 * sr12₀) r2Sr12 a2Sr12 := by
      refine em2.mono (le_of_eq (by dsimp [r2Sr12, u]; ring)) (le_of_eq ?_)
      rw [abs_of_pos (by norm_num : (0 : ℝ) < 2)]
      dsimp [a2Sr12, u, η]
      ring
    exact hsubTail hsub em2'
  · have htFinFma : Model.isFinite (Model.fma (2 : Model fmt) sr12 (Model.neg sr6)) = true := by
      rw [← hfma]; exact htFin
    have eneg6 : MixedError (Model.toReal (Model.neg sr6)) (-sr6₀) rSr6 aSr6 :=
      Model.mixedError_toReal_neg hsr6Fin hsr6Err
    have efma := Model.mixedError_toReal_fma hfmt htFinFma e2 hsr12Err eneg6
    rw [← hfma, show 2 * sr12₀ + -sr6₀ = 2 * sr12₀ - sr6₀ by ring] at efma
    refine efma.mono le_rfl ?_
    have hrSr12 : 0 ≤ rSr12 := hsr12Err.r_nonneg
    have haSr12 : 0 ≤ aSr12 := hsr12Err.a_nonneg
    have hrSr6 : 0 ≤ rSr6 := hsr6Err.r_nonneg
    have hrLe : rSr12 ≤ r2Sr12 := by
      dsimp [r2Sr12]
      nlinarith
    have haLe : (1 + u) * (2 * aSr12) + η ≤ (1 + u) * a2Sr12 := by
      dsimp only [a2Sr12]
      have hpos : 0 ≤ (1 + u) * (2 * aSr12) + η := by positivity
      exact le_mul_of_one_le_left hpos (by linarith)
    rw [abs_of_nonneg (mul_nonneg (by norm_num) hsr12_0), abs_neg,
      abs_of_nonneg hsr6_0, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    simp only [zero_add, mul_zero, zero_mul, add_zero, one_mul]
    rw [mul_comm aSr12 2]
    have hsr12Term : rSr12 * (2 * sr12₀) ≤ 2 * r2Sr12 * sr12Max := by
      nlinarith
    have hsr6Term : rSr6 * sr6₀ ≤ rSr6 * sr6Max := by gcongr
    have hstep1 : (1 + u) * (rSr12 * (2 * sr12₀) + 2 * aSr12 + (rSr6 * sr6₀ + aSr6)) + η =
        (1 + u) * (rSr12 * (2 * sr12₀) + rSr6 * sr6₀ + aSr6) + ((1 + u) * (2 * aSr12) + η) := by
      ring
    have hstep2 : (1 + u) * (2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6) =
        (1 + u) * (2 * r2Sr12 * sr12Max + rSr6 * sr6Max + aSr6) + (1 + u) * a2Sr12 := by
      ring
    change (1 + u) * (rSr12 * (2 * sr12₀) + 2 * aSr12 + (rSr6 * sr6₀ + aSr6)) + η ≤
      (1 + u) * (2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6)
    rw [hstep1, hstep2]
    exact add_le_add (mul_le_mul_of_nonneg_left (by linarith only [hsr12Term, hsr6Term]) h1u) haLe
  · have htFinSub : Model.isFinite (Model.sub (Model.fma sr6 sr6 sr12) sr6) = true := by
      rw [← hfmaSq]; exact htFin
    have htwoFin : Model.isFinite (Model.fma sr6 sr6 sr12) = true :=
      (Model.isFinite_of_isFinite_sub hfmt htFinSub).1
    have efma := Model.mixedError_toReal_fma hfmt htwoFin hsr6Err hsr6Err hsr12Err
    have hrSr6 : 0 ≤ rSr6 := hsr6Err.r_nonneg
    have haSr6 : 0 ≤ aSr6 := hsr6Err.a_nonneg
    have hrSr12 : 0 ≤ rSr12 := hsr12Err.r_nonneg
    have haSr12 : 0 ≤ aSr12 := hsr12Err.a_nonneg
    have em2' : MixedError (Model.toReal (Model.fma sr6 sr6 sr12)) (2 * sr12₀) r2Sr12 a2Sr12 := by
      refine ⟨add_nonneg (mul_nonneg h1u hrSr12) hu, add_nonneg (mul_nonneg h1u (by linarith)) hη, ?_⟩
      have hb := efma.bound
      rw [show sr6₀ * sr6₀ + sr12₀ = 2 * sr12₀ by rw [hsr12_eq]; ring] at hb
      rw [abs_of_nonneg (mul_nonneg (by norm_num) hsr12_0),
          abs_of_nonneg (mul_nonneg hsr6_0 hsr6_0),
          abs_of_nonneg hsr6_0, abs_of_nonneg hsr12_0] at hb
      rw [abs_of_nonneg (mul_nonneg (by norm_num) hsr12_0)]
      have hmulSr6 : (rSr6 + rSr6 + rSr6 * rSr6) * (sr6₀ * sr6₀) ≤ rSr12 * sr12₀ := by
        rw [← hsr12_eq, show rSr6 + rSr6 + rSr6 * rSr6 = 2 * rSr6 + rSr6 ^ 2 by ring]
        exact mul_le_mul_of_nonneg_right hrSr12_ge hsr12_0
      have haTerm : (1 + rSr6) * aSr6 * sr6₀ + (1 + rSr6) * aSr6 * sr6₀ + aSr6 * aSr6 ≤ aSr12 := by
        have h1r6 : 0 ≤ 1 + rSr6 := by linarith
        have hle : (1 + rSr6) * aSr6 * sr6₀ + (1 + rSr6) * aSr6 * sr6₀ + aSr6 * aSr6 ≤
            2 * (1 + rSr6) * aSr6 * sr6Max + aSr6 ^ 2 := by
          have : (1 + rSr6) * aSr6 * sr6₀ ≤ (1 + rSr6) * aSr6 * sr6Max :=
            mul_le_mul_of_nonneg_left hsr6Le (mul_nonneg h1r6 haSr6)
          nlinarith
        exact hle.trans haSr12_ge
      have hsum : (rSr6 + rSr6 + rSr6 * rSr6) * (sr6₀ * sr6₀) +
          ((1 + rSr6) * aSr6 * sr6₀ + (1 + rSr6) * aSr6 * sr6₀ + aSr6 * aSr6) +
          (rSr12 * sr12₀ + aSr12) ≤ rSr12 * (2 * sr12₀) + 2 * aSr12 := by
        linarith only [hmulSr6, haTerm]
      have hcomb : u * (2 * sr12₀) + (1 + u) * ((rSr6 + rSr6 + rSr6 * rSr6) * (sr6₀ * sr6₀) +
          ((1 + rSr6) * aSr6 * sr6₀ + (1 + rSr6) * aSr6 * sr6₀ + aSr6 * aSr6) +
          (rSr12 * sr12₀ + aSr12)) + η ≤ r2Sr12 * (2 * sr12₀) + a2Sr12 := by
        dsimp only [r2Sr12, a2Sr12]
        have := mul_le_mul_of_nonneg_left hsum h1u
        linarith only [this]
      linarith only [hb, hcomb]
    exact hsubTail hfmaSq em2'

private theorem mul_one_add_add_le {u x : ℝ} (hu : 0 ≤ u) (hx : 0 ≤ x) :
    x ≤ (1 + u) * x + u := by
  nlinarith

private theorem mul_one_add_add_eta_le {u η x : ℝ} (hu : 0 ≤ u) (hη : 0 ≤ η) (hx : 0 ≤ x) :
    x ≤ (1 + u) * x + η := by
  nlinarith

private theorem mixedError_sr6_le {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {sr2 sr4 sr6 : Model fmt} {sr2₀ sr4₀ rSr2 aSr2 rSr4 aSr4 sr2Max sr4Max : ℝ}
    (hsr6Fin : Model.isFinite sr6 = true)
    (hsr6 : sr6 = Model.mul sr4 sr2 ∨ sr6 = Model.mul sr2 sr4)
    (hsr2Err : MixedError (Model.toReal sr2) sr2₀ rSr2 aSr2)
    (hsr4Err : MixedError (Model.toReal sr4) sr4₀ rSr4 aSr4)
    (hsr2_0 : 0 ≤ sr2₀) (hsr4_0 : 0 ≤ sr4₀)
    (hsr2Le : sr2₀ ≤ sr2Max) (hsr4Le : sr4₀ ≤ sr4Max) :
    MixedError (Model.toReal sr6) (sr4₀ * sr2₀)
      ((1 + Model.unitRoundoffAt fmt) * (rSr4 + rSr2 + rSr4 * rSr2) + Model.unitRoundoffAt fmt)
      ((1 + Model.unitRoundoffAt fmt) *
        ((1 + rSr2) * aSr4 * sr2Max + (1 + rSr4) * aSr2 * sr4Max + aSr4 * aSr2) +
        Model.underflowErrorAt fmt) := by
  rcases hsr6 with h42 | h24
  · rw [h42]
    exact mixedError_mul_le hfmt (by rw [← h42]; exact hsr6Fin) hsr4Err hsr2Err
      hsr4_0 hsr2_0 hsr4Le hsr2Le
  · rw [h24]
    have hraw := mixedError_mul_le hfmt (by rw [← h24]; exact hsr6Fin) hsr2Err hsr4Err
      hsr2_0 hsr4_0 hsr2Le hsr4Le
    rw [mul_comm sr2₀ sr4₀] at hraw
    exact hraw.mono (le_of_eq (by ring)) (le_of_eq (by ring))

private theorem mixedError_pref_le {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {eps r2 pref : Model fmt} {ε r2₀ rMin rR2Eff : ℝ}
    (hrMin : 0 < rMin) (hr2Min : rMin ^ 2 ≤ r2₀)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hr2Fin : Model.isFinite r2 = true)
    (hr2Rel : MixedError (Model.toReal r2) r2₀ rR2Eff 0)
    (hu : rR2Eff < 1)
    (hprefFin : Model.isFinite pref = true)
    (hpref : pref = Model.div (Model.mul (24 : Model fmt) eps) r2 ∨
      pref = Model.div (Model.mul eps (24 : Model fmt)) r2) :
    MixedError (Model.toReal pref) (24 * ε / r2₀)
      ((1 + Model.unitRoundoffAt fmt) * ((Model.unitRoundoffAt fmt + rR2Eff) / (1 - rR2Eff)) +
        Model.unitRoundoffAt fmt)
      ((1 + Model.unitRoundoffAt fmt) *
        (Model.underflowErrorAt fmt / ((1 - rR2Eff) * rMin ^ 2)) +
        Model.underflowErrorAt fmt) := by
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  have h1u : 0 ≤ 1 + u := by linarith [Model.unitRoundoffAt_pos fmt]
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have h1SubPos : 0 < 1 - rR2Eff := sub_pos.mpr hu
  have hr2₀Pos : 0 < r2₀ := lt_of_lt_of_le (sq_pos_of_pos hrMin) hr2Min
  have hr2₀Abs : |r2₀| = r2₀ := abs_of_pos hr2₀Pos
  have e24 : MixedError (Model.toReal (24 : Model fmt)) 24 0 0 := MixedError.of_eq h24.2
  have eeps : MixedError (Model.toReal eps) ε 0 0 := MixedError.of_eq heps.2
  have hmono {p : Model fmt}
      (hp : MixedError (Model.toReal p) (24 * ε / r2₀)
        ((1 + u) * ((u + rR2Eff) / (1 - rR2Eff)) + u)
        ((1 + u) * (η / ((1 - rR2Eff) * |r2₀|)) + η)) :
      MixedError (Model.toReal p) (24 * ε / r2₀)
        ((1 + u) * ((u + rR2Eff) / (1 - rR2Eff)) + u)
        ((1 + u) * (η / ((1 - rR2Eff) * rMin ^ 2)) + η) := by
    refine hp.mono le_rfl ?_
    rw [hr2₀Abs]
    exact add_le_add (mul_le_mul_of_nonneg_left
      (div_le_div_of_nonneg_left hη (mul_pos h1SubPos (sq_pos_of_pos hrMin))
        (mul_le_mul_of_nonneg_left hr2Min h1SubPos.le)) h1u) le_rfl
  rcases hpref with hpref24 | hprefEps
  · have h24EpsFin : Model.isFinite (Model.mul (24 : Model fmt) eps) = true := by
      apply Model.isFinite_left_of_isFinite_div hfmt
      rw [← hpref24]; exact hprefFin
    have em24 : MixedError (Model.toReal (Model.mul (24 : Model fmt) eps)) (24 * ε) u η := by
      simpa [u, η] using Model.mixedError_toReal_mul hfmt h24EpsFin e24 eeps
    have hprefRaw := Model.mixedError_toReal_div hfmt hr2Fin
      (by rw [← hpref24]; exact hprefFin) em24 hr2Rel hu
    rw [← hpref24] at hprefRaw
    exact hmono hprefRaw
  · have hEps24Fin : Model.isFinite (Model.mul eps (24 : Model fmt)) = true := by
      apply Model.isFinite_left_of_isFinite_div hfmt
      rw [← hprefEps]; exact hprefFin
    have em24 : MixedError (Model.toReal (Model.mul eps (24 : Model fmt))) (24 * ε) u η := by
      simpa [u, η, mul_comm] using Model.mixedError_toReal_mul hfmt hEps24Fin eeps e24
    have hprefRaw := Model.mixedError_toReal_div hfmt hr2Fin
      (by rw [← hprefEps]; exact hprefFin) em24 hr2Rel hu
    rw [← hprefEps] at hprefRaw
    exact hmono hprefRaw

private theorem ljPairCoeffEval_spec
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {eps sig2 coeff : Model fmt} {d : Vec3 (Model fmt)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (hε : 0 < ε) (hrd0 : 0 ≤ r_d)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (hcoeffEval : IsLJPairCoeffEval fmt eps sig2 d d₀ r_d coeff) :
    ∃ rCoeff aCoeff : ℝ,
      0 ≤ rCoeff ∧ 0 ≤ aCoeff ∧
      Model.isFinite coeff = true ∧
      MixedError (Model.toReal coeff) (LennardJones.ljForceCoeff ε σ (Vec3.normSq d₀))
        rCoeff aCoeff ∧
      (((1 + Model.unitRoundoffAt fmt) * (rCoeff + r_d + rCoeff * r_d) +
          Model.unitRoundoffAt fmt) * |LennardJones.ljForceCoeff ε σ (Vec3.normSq d₀)| * ‖d₀‖ +
        (1 + Model.unitRoundoffAt fmt) * (1 + r_d) * aCoeff * ‖d₀‖ +
        Real.sqrt 3 * Model.underflowErrorAt fmt ≤
      ljForceErrorBound rMin rMax σ ε
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2) := by
  rcases hcoeffEval with ⟨r2, sr2, sr4, sr6, sr12, t, pref,
    hr2Fin, hr2Err, hsr2, hsr2Fin, hsr4, hsr4Fin, hsr6, hsr6Fin, hsr12, hsr12Fin,
    ht, htFin, hpref, hprefFin, hcoeff, hcoeffFin⟩
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  have huPos : 0 < u := Model.unitRoundoffAt_pos fmt
  have hηPos : 0 < η := Model.underflowErrorAt_pos fmt
  have h1u : 0 ≤ 1 + u := by linarith
  have hdNormPos : 0 < ‖d₀‖ := hrMin.trans_le hrLo
  set r2₀ := Vec3.normSq d₀
  have hr2Min : rMin ^ 2 ≤ r2₀ := by
    dsimp [r2₀]
    rw [Vec3.normSq_eq_norm_sq]
    exact pow_le_pow_left₀ hrMin.le hrLo 2
  have hr2₀Pos : 0 < r2₀ := lt_of_lt_of_le (sq_pos_of_pos hrMin) hr2Min
  have hr2₀Abs : |r2₀| = r2₀ := abs_of_pos hr2₀Pos
  set rSq := (1 + u) * (2 * r_d + r_d ^ 2) + u
  set rR2 := (1 + u) ^ 2 * (1 + rSq) - 1
  set aR2 := 3 * (1 + u) ^ 2 * η
  set rR2Eff := rR2 + aR2 / rMin ^ 2
  have h1SubPos : 0 < 1 - rR2Eff := sub_pos.mpr hu
  have hr2Rel : MixedError (Model.toReal r2) r2₀ rR2Eff 0 :=
    hr2Err.relative_of_le_abs (sq_pos_of_pos hrMin) (by rw [hr2₀Abs]; exact hr2Min)
  set sr2₀ := σ ^ 2 / r2₀
  set sr2Max := (σ / rMin) ^ 2
  have hsr2₀Nonneg : 0 ≤ sr2₀ := div_nonneg (sq_nonneg σ) hr2₀Pos.le
  have hsr2₀Le : sr2₀ ≤ sr2Max := by
    dsimp [sr2₀, sr2Max]
    rw [div_pow]
    exact div_le_div_of_nonneg_left (sq_nonneg σ) (sq_pos_of_pos hrMin) hr2Min
  set rSr2 := (1 + u) * ((r_s2 + rR2Eff) / (1 - rR2Eff)) + u
  set aSr2 := (1 + u) * (η / ((1 - rR2Eff) * rMin ^ 2)) + η
  have hsr2Raw := Model.mixedError_toReal_div hfmt hr2Fin
    (by rw [← hsr2]; exact hsr2Fin) hsig2.2 hr2Rel hu
  rw [← hsr2] at hsr2Raw
  have hsr2Err : MixedError (Model.toReal sr2) sr2₀ rSr2 aSr2 := by
    refine hsr2Raw.mono le_rfl ?_
    change (1 + u) * (η / ((1 - rR2Eff) * |r2₀|)) + η ≤ aSr2
    rw [hr2₀Abs]
    dsimp only [aSr2]
    exact add_le_add (mul_le_mul_of_nonneg_left
      (div_le_div_of_nonneg_left hηPos.le (mul_pos h1SubPos (sq_pos_of_pos hrMin))
        (mul_le_mul_of_nonneg_left hr2Min h1SubPos.le)) h1u) le_rfl
  set sr4₀ := sr2₀ * sr2₀
  set sr4Max := sr2Max ^ 2
  have hsr4₀Nonneg : 0 ≤ sr4₀ := mul_nonneg hsr2₀Nonneg hsr2₀Nonneg
  have hsr4₀Le : sr4₀ ≤ sr4Max := by
    dsimp [sr4₀, sr4Max]; rw [sq]
    exact mul_le_mul hsr2₀Le hsr2₀Le hsr2₀Nonneg (sq_nonneg _)
  set rSr4 := (1 + u) * (2 * rSr2 + rSr2 ^ 2) + u
  set aSr4 := (1 + u) * (2 * (1 + rSr2) * aSr2 * sr2Max + aSr2 ^ 2) + η
  have hsr4Err : MixedError (Model.toReal sr4) sr4₀ rSr4 aSr4 := by
    rw [hsr4]
    exact mixedError_sq_le hfmt (by rw [← hsr4]; exact hsr4Fin) hsr2Err hsr2₀Nonneg hsr2₀Le
  set sr6₀ := sr4₀ * sr2₀
  set sr6Max := sr2Max ^ 3
  have hsr6₀Nonneg : 0 ≤ sr6₀ := mul_nonneg hsr4₀Nonneg hsr2₀Nonneg
  have hsr6₀Le : sr6₀ ≤ sr6Max := by
    dsimp [sr6₀, sr6Max, sr4Max]
    rw [show sr2Max ^ 3 = sr2Max ^ 2 * sr2Max by ring]
    exact mul_le_mul hsr4₀Le hsr2₀Le hsr2₀Nonneg (sq_nonneg _)
  set rSr6 := (1 + u) * (rSr4 + rSr2 + rSr4 * rSr2) + u
  set aSr6 := (1 + u) * ((1 + rSr2) * aSr4 * sr2Max + (1 + rSr4) * aSr2 * sr4Max + aSr4 * aSr2) + η
  have hsr6Err : MixedError (Model.toReal sr6) sr6₀ rSr6 aSr6 :=
    mixedError_sr6_le hfmt hsr6Fin hsr6 hsr2Err hsr4Err hsr2₀Nonneg hsr4₀Nonneg hsr2₀Le hsr4₀Le
  set sr12₀ := sr6₀ * sr6₀
  set sr12Max := sr6Max ^ 2
  have hsr12₀Nonneg : 0 ≤ sr12₀ := mul_nonneg hsr6₀Nonneg hsr6₀Nonneg
  have hsr12₀Le : sr12₀ ≤ sr12Max := by
    dsimp [sr12₀, sr12Max]; rw [sq]
    exact mul_le_mul hsr6₀Le hsr6₀Le hsr6₀Nonneg (pow_nonneg (sq_nonneg _) _)
  set rSr12 := (1 + u) * (2 * rSr6 + rSr6 ^ 2) + u
  set aSr12 := (1 + u) * (2 * (1 + rSr6) * aSr6 * sr6Max + aSr6 ^ 2) + η
  have hsr12Err : MixedError (Model.toReal sr12) sr12₀ rSr12 aSr12 := by
    rw [hsr12]
    exact mixedError_sq_le hfmt (by rw [← hsr12]; exact hsr12Fin) hsr6Err hsr6₀Nonneg hsr6₀Le
  set t₀ := 2 * sr12₀ - sr6₀
  set tMax := max (2 * sr12Max) sr6Max
  have ht₀Le : |t₀| ≤ tMax :=
    (abs_sub_le_max_of_nonneg (mul_nonneg (by norm_num) hsr12₀Nonneg) hsr6₀Nonneg).trans
      (max_le_max (by linarith) hsr6₀Le)
  set r2Sr12 := (1 + u) * rSr12 + u
  set a2Sr12 := (1 + u) * (2 * aSr12) + η
  set aT := (1 + u) * (2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6)
  have hrSr12_ge : 2 * rSr6 + rSr6 ^ 2 ≤ rSr12 := by
    have hnonneg : 0 ≤ 2 * rSr6 + rSr6 ^ 2 :=
      add_nonneg (mul_nonneg (by norm_num) hsr6Err.r_nonneg) (sq_nonneg _)
    exact mul_one_add_add_le huPos.le hnonneg
  have haSr12_ge : 2 * (1 + rSr6) * aSr6 * sr6Max + aSr6 ^ 2 ≤ aSr12 := by
    have hsr6Max : 0 ≤ sr6Max := pow_nonneg (sq_nonneg _) _
    have h1r6 : 0 ≤ 1 + rSr6 := add_nonneg zero_le_one hsr6Err.r_nonneg
    have hnonneg : 0 ≤ 2 * (1 + rSr6) * aSr6 * sr6Max + aSr6 ^ 2 :=
      add_nonneg (mul_nonneg (mul_nonneg (mul_nonneg (by norm_num) h1r6) hsr6Err.a_nonneg) hsr6Max)
        (sq_nonneg _)
    exact mul_one_add_add_eta_le huPos.le hηPos.le hnonneg
  have htErr : MixedError (Model.toReal t) t₀ u aT :=
    mixedError_t_le hfmt h2 hsr6Fin htFin ht hsr6Err hsr12Err hsr6₀Nonneg hsr12₀Nonneg
      hsr6₀Le hsr12₀Le rfl hrSr12_ge haSr12_ge
  set pref₀ := 24 * ε / r2₀
  have hpref₀Pos : 0 < pref₀ := div_pos (mul_pos (by norm_num) hε) hr2₀Pos
  set rPref := (1 + u) * ((u + rR2Eff) / (1 - rR2Eff)) + u
  set aPref := (1 + u) * (η / ((1 - rR2Eff) * rMin ^ 2)) + η
  have hprefErr : MixedError (Model.toReal pref) pref₀ rPref aPref :=
    mixedError_pref_le hfmt h24 hrMin hr2Min heps hr2Fin hr2Rel hu hprefFin hpref
  set coeff₀ := pref₀ * t₀
  have hcoeffEq : coeff₀ = LennardJones.ljForceCoeff ε σ (Vec3.normSq d₀) := by
    dsimp [coeff₀, pref₀, t₀, sr12₀, sr6₀, sr2₀, r2₀, LennardJones.ljForceCoeff]
    rw [show σ * σ / Vec3.normSq d₀ = σ ^ 2 / Vec3.normSq d₀ by ring]
  set rCoeff := (1 + u) * (rPref + u + rPref * u) + u
  set aCoeffReal := (1 + u) * ((1 + u) * aPref * |t₀| + (1 + rPref) * aT * |pref₀| + aPref * aT) + η
  have hcoeffErr : MixedError (Model.toReal coeff) coeff₀ rCoeff aCoeffReal := by
    have hraw := Model.mixedError_toReal_mul hfmt
      (by rw [← hcoeff]; exact hcoeffFin) hprefErr htErr
    simpa [← hcoeff, rCoeff, aCoeffReal, u, η] using hraw
  set rF := (1 + u) * (rCoeff + r_d + rCoeff * r_d) + u
  have hrFNonneg : 0 ≤ rF :=
    add_nonneg (mul_nonneg h1u (add_nonneg (add_nonneg hcoeffErr.r_nonneg hrd0)
      (mul_nonneg hcoeffErr.r_nonneg hrd0))) huPos.le
  have hprefNorm : pref₀ * ‖d₀‖ ≤ 24 * ε / rMin := by
    dsimp [pref₀, r2₀]
    rw [Vec3.normSq_eq_norm_sq, show 24 * ε / ‖d₀‖ ^ 2 * ‖d₀‖ = 24 * ε / ‖d₀‖ by
      field_simp [hdNormPos.ne']]
    exact div_le_div_of_nonneg_left (mul_nonneg (by norm_num) hε.le) hrMin hrLo
  have hcoeffNorm : |coeff₀| * ‖d₀‖ ≤ (24 * ε / rMin) * tMax := by
    dsimp [coeff₀]
    rw [abs_mul, abs_of_pos hpref₀Pos, mul_assoc, mul_comm |t₀| ‖d₀‖, ← mul_assoc]
    exact mul_le_mul hprefNorm ht₀Le (abs_nonneg _) (div_nonneg (mul_nonneg (by norm_num) hε.le) hrMin.le)
  have haCoeffNorm : aCoeffReal * ‖d₀‖ ≤ (1 + u) *
      ((1 + u) * aPref * tMax * rMax + (1 + rPref) * aT * (24 * ε / rMin) + aPref * aT * rMax) +
      η * rMax := by
    dsimp [aCoeffReal]
    rw [abs_of_pos hpref₀Pos, add_mul, mul_assoc (1 + u) _ ‖d₀‖]
    have haPref : 0 ≤ aPref := hprefErr.a_nonneg
    have hrPref : 0 ≤ rPref := hprefErr.r_nonneg
    have haT : 0 ≤ aT := htErr.a_nonneg
    have ht1 : (1 + u) * aPref * |t₀| * ‖d₀‖ ≤ (1 + u) * aPref * tMax * rMax :=
      mul_le_mul (mul_le_mul_of_nonneg_left ht₀Le (mul_nonneg h1u haPref))
        hrHi hdNormPos.le (mul_nonneg (mul_nonneg h1u haPref) (le_trans (abs_nonneg _) ht₀Le))
    have ht2 : (1 + rPref) * aT * pref₀ * ‖d₀‖ ≤ (1 + rPref) * aT * (24 * ε / rMin) := by
      rw [mul_assoc ((1 + rPref) * aT) pref₀ ‖d₀‖]
      exact mul_le_mul_of_nonneg_left hprefNorm (mul_nonneg (add_nonneg zero_le_one hrPref) haT)
    have ht3 : aPref * aT * ‖d₀‖ ≤ aPref * aT * rMax :=
      mul_le_mul_of_nonneg_left hrHi (mul_nonneg haPref haT)
    have ht4 : η * ‖d₀‖ ≤ η * rMax := mul_le_mul_of_nonneg_left hrHi hηPos.le
    have hsumIn : ((1 + u) * aPref * |t₀| + (1 + rPref) * aT * pref₀ + aPref * aT) * ‖d₀‖ ≤
        (1 + u) * aPref * tMax * rMax + (1 + rPref) * aT * (24 * ε / rMin) + aPref * aT * rMax := by
      rw [add_mul, add_mul]
      exact add_le_add (add_le_add ht1 ht2) ht3
    exact add_le_add (mul_le_mul_of_nonneg_left hsumIn h1u) ht4
  set prefNormMax := 24 * ε / rMin
  set aCoeffNorm := (1 + u) *
    ((1 + u) * aPref * tMax * rMax + (1 + rPref) * aT * prefNormMax + aPref * aT * rMax) +
    η * rMax
  have hterm1 : rF * |coeff₀| * ‖d₀‖ ≤ rF * prefNormMax * tMax := by
    rw [mul_assoc rF |coeff₀| ‖d₀‖, mul_assoc rF prefNormMax tMax]
    exact mul_le_mul_of_nonneg_left hcoeffNorm hrFNonneg
  have hterm2 : (1 + u) * (1 + r_d) * aCoeffReal * ‖d₀‖ ≤ (1 + u) * (1 + r_d) * aCoeffNorm := by
    rw [mul_assoc ((1 + u) * (1 + r_d)) aCoeffReal ‖d₀‖]
    exact mul_le_mul_of_nonneg_left haCoeffNorm (mul_nonneg h1u (add_nonneg zero_le_one hrd0))
  refine ⟨rCoeff, aCoeffReal, hcoeffErr.r_nonneg, hcoeffErr.a_nonneg, hcoeffFin,
    hcoeffEq ▸ hcoeffErr, ?_⟩
  rw [← hcoeffEq]
  have hbound : rF * |coeff₀| * ‖d₀‖ + (1 + u) * (1 + r_d) * aCoeffReal * ‖d₀‖ + Real.sqrt 3 * η ≤
      rF * prefNormMax * tMax + (1 + u) * (1 + r_d) * aCoeffNorm + Real.sqrt 3 * η :=
    add_le_add (add_le_add hterm1 hterm2) le_rfl
  exact hbound.trans_eq (by unfold ljForceErrorBound; rfl)

/-- **S2-01**: Certified IEEE-754 floating-point error bound for any `IsLJPairForceEval` schedule (covering unfused, FMA, and PTX). -/
theorem ljPairForceEval_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {eps sig2 : Model fmt} {d out : Vec3 (Model fmt)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (_hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (_hrs20 : 0 ≤ r_s2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (heval : IsLJPairForceEval fmt eps sig2 d d₀ r_d out) :
    ‖toRealVec out - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2 := by
  rcases heval with ⟨coeff, hcoeffEval, hx, hxFin, hy, hyFin, hz, hzFin⟩
  obtain ⟨rCoeff, aCoeff, hrCoeff, haCoeff, hcoeffFin, hcoeffErr, hboundLe⟩ :=
    ljPairCoeffEval_spec hfmt h2 h24 hrMin hrLo hrHi hε hrd0 heps hsig2 hu hcoeffEval
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  have h1u : 0 ≤ 1 + u := by linarith [Model.unitRoundoffAt_pos fmt]
  have huPos : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hηPos : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  set coeff₀ := LennardJones.ljForceCoeff ε σ (Vec3.normSq d₀)
  set rF := (1 + u) * (rCoeff + r_d + rCoeff * r_d) + u
  set A := rF * |coeff₀| + (1 + u) * (1 + r_d) * aCoeff
  have hA : 0 ≤ A := by
    have hrF : 0 ≤ rF :=
      add_nonneg (mul_nonneg h1u (add_nonneg (add_nonneg hrCoeff hrd0) (mul_nonneg hrCoeff hrd0))) huPos
    exact add_nonneg (mul_nonneg hrF (abs_nonneg _))
      (mul_nonneg (mul_nonneg h1u (add_nonneg zero_le_one hrd0)) haCoeff)
  have hExactEq : ∀ (d_k : ℝ), -(coeff₀ * d_k) = (-coeff₀) * d_k := fun d_k => by ring
  have hcx := component_force_error hfmt hcoeffFin hcoeffErr hd.1.2 hxFin hx
  have hcy := component_force_error hfmt hcoeffFin hcoeffErr hd.2.1.2 hyFin hy
  have hcz := component_force_error hfmt hcoeffFin hcoeffErr hd.2.2.2 hzFin hz
  rw [hExactEq d₀.x] at hcx
  rw [hExactEq d₀.y] at hcy
  rw [hExactEq d₀.z] at hcz
  have hVec : ‖toRealVec out - ljForceExact ε σ d₀‖ ≤ A * ‖d₀‖ + Real.sqrt 3 * η :=
    vec3_norm_add_abs_le hA hηPos hcx hcy hcz
  refine hVec.trans ?_
  calc
    A * ‖d₀‖ + Real.sqrt 3 * η
      = rF * |coeff₀| * ‖d₀‖ + (1 + u) * (1 + r_d) * aCoeff * ‖d₀‖ + Real.sqrt 3 * η := by
        dsimp only [A]; ring
    _ ≤ ljForceErrorBound rMin rMax σ ε u η r_d r_s2 := hboundLe

/-- **S2-02**: Certified error bound specialized to unfused `ljPairForceUnfused`. -/
theorem ljPairForceUnfused_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {eps sig2 : Model fmt} {d : Vec3 (Model fmt)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (_hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (_hrs20 : 0 ≤ r_s2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (hr2Fin : Model.isFinite
      (Model.add (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y)) (Model.mul d.z d.z)) = true)
    (houtFin : let out := ljPairForceUnfused eps sig2 d
               Model.isFinite out.x = true ∧ Model.isFinite out.y = true ∧ Model.isFinite out.z = true) :
    ‖toRealVec (ljPairForceUnfused eps sig2 d) - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2 :=
  ljPairForceEval_error hfmt h2 h24 hrMin hrLo hrHi _hσ hε hrd0 _hrs20 heps hsig2 hd hu
    (ljPairForceUnfused_isEval hfmt hd hr2Fin houtFin)

/-- **S2-03**: Certified error bound specialized to FMA-contracted `ljPairForceFma`. -/
theorem ljPairForceFma_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {eps sig2 : Model fmt} {d : Vec3 (Model fmt)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (_hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (_hrs20 : 0 ≤ r_s2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (hr2Fin : Model.isFinite
      (Model.fma d.z d.z (Model.fma d.y d.y (Model.mul d.x d.x))) = true)
    (houtFin : let out := ljPairForceFma eps sig2 d
               Model.isFinite out.x = true ∧ Model.isFinite out.y = true ∧ Model.isFinite out.z = true) :
    ‖toRealVec (ljPairForceFma eps sig2 d) - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2 :=
  ljPairForceEval_error hfmt h2 h24 hrMin hrLo hrHi _hσ hε hrd0 _hrs20 heps hsig2 hd hu
    (ljPairForceFma_isEval hfmt hd hr2Fin houtFin)

/-- Certified error bound specialized to emitted NVVM PTX `ljPairForcePtx`. -/
theorem ljPairForcePtx_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {eps sig2 : Model fmt} {d : Vec3 (Model fmt)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (_hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (_hrs20 : 0 ≤ r_s2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x r_d 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y r_d 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z r_d 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (hr2Fin : Model.isFinite
      (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = true)
    (houtFin : let out := ljPairForcePtx eps sig2 d
               Model.isFinite out.x = true ∧ Model.isFinite out.y = true ∧ Model.isFinite out.z = true) :
    ‖toRealVec (ljPairForcePtx eps sig2 d) - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2 :=
  ljPairForceEval_error hfmt h2 h24 hrMin hrLo hrHi _hσ hε hrd0 _hrs20 heps hsig2 hd hu
    (ljPairForcePtx_isEval hfmt hd hr2Fin houtFin)

private theorem unitRoundoff_binary32 :
    Model.unitRoundoffAt FloatFormat.binary32 = (2 : ℝ) ^ (-24 : ℤ) := by
  rw [Model.unitRoundoffAt_eq]
  norm_num [FloatFormat.binary32]

private theorem underflowError_binary32 :
    Model.underflowErrorAt FloatFormat.binary32 = (2 : ℝ) ^ (-150 : ℤ) := by
  rw [Model.underflowErrorAt_eq]
  norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]

private theorem unitRoundoff_binary64 :
    Model.unitRoundoffAt FloatFormat.binary64 = (2 : ℝ) ^ (-53 : ℤ) := by
  rw [Model.unitRoundoffAt_eq]
  norm_num [FloatFormat.binary64]

private theorem underflowError_binary64 :
    Model.underflowErrorAt FloatFormat.binary64 = (2 : ℝ) ^ (-1075 : ℤ) := by
  rw [Model.underflowErrorAt_eq]
  norm_num [FloatFormat.binary64, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]

/-- **S2-04**: `binary32` specialization (`u = 2^-24`, `η = 2^-150`, exact `d`, `r_s2 = 2 * 2^-24`). -/
theorem ljPairForce_error_binary32
    {eps sig2 : Model FloatFormat.binary32} {d out : Vec3 (Model FloatFormat.binary32)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (hσ : 0 < σ) (hε : 0 < ε)
    (hunder : (3 * (1 + (2 : ℝ) ^ (-24 : ℤ)) ^ 2 * (2 : ℝ) ^ (-150 : ℤ)) / rMin ^ 2 < 1 / 2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * (2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x 0 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y 0 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z 0 0))
    (heval : IsLJPairForceEval FloatFormat.binary32 eps sig2 d d₀ 0 out) :
    ‖toRealVec out - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ))
        0 (2 * (2 : ℝ) ^ (-24 : ℤ)) := by
  rw [← unitRoundoff_binary32, ← underflowError_binary32]
  have hrs20 : 0 ≤ 2 * (2 : ℝ) ^ (-24 : ℤ) := mul_nonneg (by norm_num) (zpow_nonneg (by norm_num) _)
  have hsig2' : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * (2 : ℝ) ^ (-24 : ℤ))
        (Model.underflowErrorAt FloatFormat.binary32) := by
    rw [underflowError_binary32]
    exact hsig2
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
      (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) * (2 * 0 + 0 ^ 2) +
        Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
      (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        Model.underflowErrorAt FloatFormat.binary32) / rMin ^ 2 < 1 := by
    rw [unitRoundoff_binary32, underflowError_binary32]
    have hmain : (1 + (2 : ℝ) ^ (-24 : ℤ)) ^ 2 *
        (1 + ((1 + (2 : ℝ) ^ (-24 : ℤ)) * (2 * 0 + 0 ^ 2) + (2 : ℝ) ^ (-24 : ℤ))) - 1 < 1 / 2 := by
      norm_num
    linarith
  exact ljPairForceEval_error FloatFormat.isIEEE_binary32
    toReal_two_binary32 toReal_twentyFour_binary32 hrMin hrLo hrHi hσ hε le_rfl hrs20
    heps hsig2' hd hu heval

/-- **S2-05**: `binary64` specialization (`u = 2^-53`, `η = 2^-1075`, exact `d`, `r_s2 = 2 * 2^-53`). -/
theorem ljPairForce_error_binary64
    {eps sig2 : Model FloatFormat.binary64} {d out : Vec3 (Model FloatFormat.binary64)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (hσ : 0 < σ) (hε : 0 < ε)
    (hunder : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-1075 : ℤ)) / rMin ^ 2 < 1 / 2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * (2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x 0 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y 0 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z 0 0))
    (heval : IsLJPairForceEval FloatFormat.binary64 eps sig2 d d₀ 0 out) :
    ‖toRealVec out - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ))
        0 (2 * (2 : ℝ) ^ (-53 : ℤ)) := by
  rw [← unitRoundoff_binary64, ← underflowError_binary64]
  have hrs20 : 0 ≤ 2 * (2 : ℝ) ^ (-53 : ℤ) := mul_nonneg (by norm_num) (zpow_nonneg (by norm_num) _)
  have hsig2' : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * (2 : ℝ) ^ (-53 : ℤ))
        (Model.underflowErrorAt FloatFormat.binary64) := by
    rw [underflowError_binary64]
    exact hsig2
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary64) ^ 2 *
      (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary64) * (2 * 0 + 0 ^ 2) +
        Model.unitRoundoffAt FloatFormat.binary64)) - 1) +
      (3 * (1 + Model.unitRoundoffAt FloatFormat.binary64) ^ 2 *
        Model.underflowErrorAt FloatFormat.binary64) / rMin ^ 2 < 1 := by
    rw [unitRoundoff_binary64, underflowError_binary64]
    have hmain : (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 *
        (1 + ((1 + (2 : ℝ) ^ (-53 : ℤ)) * (2 * 0 + 0 ^ 2) + (2 : ℝ) ^ (-53 : ℤ))) - 1 < 1 / 2 := by
      norm_num
    linarith
  exact ljPairForceEval_error FloatFormat.isIEEE_binary64
    toReal_two_binary64 toReal_twentyFour_binary64 hrMin hrLo hrHi hσ hε le_rfl hrs20
    heps hsig2' hd hu heval

/-- **S2-06**: `binary32` specialization with `d = pos[j] - pos[i]` subtraction error (`r_d = 2^-24`). -/
theorem ljPairForce_diffPos_error_binary32
    {eps sig2 : Model FloatFormat.binary32} {d out : Vec3 (Model FloatFormat.binary32)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (hσ : 0 < σ) (hε : 0 < ε)
    (hunder : (3 * (1 + (2 : ℝ) ^ (-24 : ℤ)) ^ 2 * (2 : ℝ) ^ (-150 : ℤ)) / rMin ^ 2 < 1 / 2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * (2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x ((2 : ℝ) ^ (-24 : ℤ)) 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y ((2 : ℝ) ^ (-24 : ℤ)) 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z ((2 : ℝ) ^ (-24 : ℤ)) 0))
    (heval : IsLJPairForceEval FloatFormat.binary32 eps sig2 d d₀ ((2 : ℝ) ^ (-24 : ℤ)) out) :
    ‖toRealVec out - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ))
        ((2 : ℝ) ^ (-24 : ℤ)) (2 * (2 : ℝ) ^ (-24 : ℤ)) := by
  rw [← unitRoundoff_binary32, ← underflowError_binary32]
  have hrd0 : 0 ≤ Model.unitRoundoffAt FloatFormat.binary32 :=
    (Model.unitRoundoffAt_pos _).le
  have hrs20 : 0 ≤ 2 * Model.unitRoundoffAt FloatFormat.binary32 := by linarith
  have hsig2' : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * Model.unitRoundoffAt FloatFormat.binary32)
        (Model.underflowErrorAt FloatFormat.binary32) := by
    rw [unitRoundoff_binary32, underflowError_binary32]
    exact hsig2
  have hd' : (Model.isFinite d.x = true ∧
        MixedError (Model.toReal d.x) d₀.x (Model.unitRoundoffAt FloatFormat.binary32) 0) ∧
      (Model.isFinite d.y = true ∧
        MixedError (Model.toReal d.y) d₀.y (Model.unitRoundoffAt FloatFormat.binary32) 0) ∧
      (Model.isFinite d.z = true ∧
        MixedError (Model.toReal d.z) d₀.z (Model.unitRoundoffAt FloatFormat.binary32) 0) := by
    rw [unitRoundoff_binary32]
    exact hd
  have heval' : IsLJPairForceEval FloatFormat.binary32 eps sig2 d d₀
      (Model.unitRoundoffAt FloatFormat.binary32) out := by
    rw [unitRoundoff_binary32]
    exact heval
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
      (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) *
        (2 * Model.unitRoundoffAt FloatFormat.binary32 +
          Model.unitRoundoffAt FloatFormat.binary32 ^ 2) +
        Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
      (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        Model.underflowErrorAt FloatFormat.binary32) / rMin ^ 2 < 1 := by
    rw [unitRoundoff_binary32, underflowError_binary32]
    have hmain : (1 + (2 : ℝ) ^ (-24 : ℤ)) ^ 2 *
        (1 + ((1 + (2 : ℝ) ^ (-24 : ℤ)) *
          (2 * (2 : ℝ) ^ (-24 : ℤ) + ((2 : ℝ) ^ (-24 : ℤ)) ^ 2) +
          (2 : ℝ) ^ (-24 : ℤ))) - 1 < 1 / 2 := by
      norm_num
    linarith
  exact ljPairForceEval_error FloatFormat.isIEEE_binary32
    toReal_two_binary32 toReal_twentyFour_binary32 hrMin hrLo hrHi hσ hε hrd0 hrs20
    heps hsig2' hd' hu heval'

/-- **S2-07**: `binary64` specialization with `d = pos[j] - pos[i]` subtraction error (`r_d = 2^-53`). -/
theorem ljPairForce_diffPos_error_binary64
    {eps sig2 : Model FloatFormat.binary64} {d out : Vec3 (Model FloatFormat.binary64)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε : ℝ}
    (hrMin : 0 < rMin) (hrLo : rMin ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ rMax)
    (hσ : 0 < σ) (hε : 0 < ε)
    (hunder : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-1075 : ℤ)) / rMin ^ 2 < 1 / 2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * (2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x ((2 : ℝ) ^ (-53 : ℤ)) 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y ((2 : ℝ) ^ (-53 : ℤ)) 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z ((2 : ℝ) ^ (-53 : ℤ)) 0))
    (heval : IsLJPairForceEval FloatFormat.binary64 eps sig2 d d₀ ((2 : ℝ) ^ (-53 : ℤ)) out) :
    ‖toRealVec out - ljForceExact ε σ d₀‖ ≤
      ljForceErrorBound rMin rMax σ ε ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ))
        ((2 : ℝ) ^ (-53 : ℤ)) (2 * (2 : ℝ) ^ (-53 : ℤ)) := by
  rw [← unitRoundoff_binary64, ← underflowError_binary64]
  have hrd0 : 0 ≤ Model.unitRoundoffAt FloatFormat.binary64 :=
    (Model.unitRoundoffAt_pos _).le
  have hrs20 : 0 ≤ 2 * Model.unitRoundoffAt FloatFormat.binary64 := by linarith
  have hsig2' : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) (2 * Model.unitRoundoffAt FloatFormat.binary64)
        (Model.underflowErrorAt FloatFormat.binary64) := by
    rw [unitRoundoff_binary64, underflowError_binary64]
    exact hsig2
  have hd' : (Model.isFinite d.x = true ∧
        MixedError (Model.toReal d.x) d₀.x (Model.unitRoundoffAt FloatFormat.binary64) 0) ∧
      (Model.isFinite d.y = true ∧
        MixedError (Model.toReal d.y) d₀.y (Model.unitRoundoffAt FloatFormat.binary64) 0) ∧
      (Model.isFinite d.z = true ∧
        MixedError (Model.toReal d.z) d₀.z (Model.unitRoundoffAt FloatFormat.binary64) 0) := by
    rw [unitRoundoff_binary64]
    exact hd
  have heval' : IsLJPairForceEval FloatFormat.binary64 eps sig2 d d₀
      (Model.unitRoundoffAt FloatFormat.binary64) out := by
    rw [unitRoundoff_binary64]
    exact heval
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary64) ^ 2 *
      (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary64) *
        (2 * Model.unitRoundoffAt FloatFormat.binary64 +
          Model.unitRoundoffAt FloatFormat.binary64 ^ 2) +
        Model.unitRoundoffAt FloatFormat.binary64)) - 1) +
      (3 * (1 + Model.unitRoundoffAt FloatFormat.binary64) ^ 2 *
        Model.underflowErrorAt FloatFormat.binary64) / rMin ^ 2 < 1 := by
    rw [unitRoundoff_binary64, underflowError_binary64]
    have hmain : (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 *
        (1 + ((1 + (2 : ℝ) ^ (-53 : ℤ)) *
          (2 * (2 : ℝ) ^ (-53 : ℤ) + ((2 : ℝ) ^ (-53 : ℤ)) ^ 2) +
          (2 : ℝ) ^ (-53 : ℤ))) - 1 < 1 / 2 := by
      norm_num
    linarith
  exact ljPairForceEval_error FloatFormat.isIEEE_binary64
    toReal_two_binary64 toReal_twentyFour_binary64 hrMin hrLo hrHi hσ hε hrd0 hrs20
    heps hsig2' hd' hu heval'

private theorem foldl_vec3_x {α : Type*} [Zero α] [Add α] (M : ℕ) (f : Fin M → Vec3 α) :
    (Fin.foldl M (fun acc m => acc + f m) (0 : Vec3 α)).x =
      Fin.foldl M (fun acc m => acc + (f m).x) (0 : α) := by
  induction M with
  | zero => rfl
  | succ n ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
    simp [ih]

private theorem foldl_vec3_y {α : Type*} [Zero α] [Add α] (M : ℕ) (f : Fin M → Vec3 α) :
    (Fin.foldl M (fun acc m => acc + f m) (0 : Vec3 α)).y =
      Fin.foldl M (fun acc m => acc + (f m).y) (0 : α) := by
  induction M with
  | zero => rfl
  | succ n ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
    simp [ih]

private theorem foldl_vec3_z {α : Type*} [Zero α] [Add α] (M : ℕ) (f : Fin M → Vec3 α) :
    (Fin.foldl M (fun acc m => acc + f m) (0 : Vec3 α)).z =
      Fin.foldl M (fun acc m => acc + (f m).z) (0 : α) := by
  induction M with
  | zero => rfl
  | succ n ih =>
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last]
    simp [ih]

private theorem sum_vec3_x {M : ℕ} (f : Fin M → Vec3 ℝ) :
    (∑ m : Fin M, f m).x = ∑ m : Fin M, (f m).x := by
  induction M with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    simp [ih]

private theorem sum_vec3_y {M : ℕ} (f : Fin M → Vec3 ℝ) :
    (∑ m : Fin M, f m).y = ∑ m : Fin M, (f m).y := by
  induction M with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    simp [ih]

private theorem sum_vec3_z {M : ℕ} (f : Fin M → Vec3 ℝ) :
    (∑ m : Fin M, f m).z = ∑ m : Fin M, (f m).z := by
  induction M with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_castSucc, Fin.sum_univ_castSucc]
    simp [ih]

/-- **S2-08**: Multi-neighbor LJ force accumulation error bound (`M` pair contributions). -/
theorem ljTotalForce_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {M : ℕ} {f : Fin M → Vec3 (Model fmt)} {f₀ : Fin M → Vec3 ℝ}
    {rMin σ ε pairBound : ℝ}
    (_hrMin : 0 < rMin) (_hσ : 0 < σ) (_hε : 0 < ε) (_hpair : 0 ≤ pairBound)
    (hexactBound : ∀ m, ‖f₀ m‖ ≤
      (24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6))
    (hpairErr : ∀ m, ‖toRealVec (f m) - f₀ m‖ ≤ pairBound)
    (htermFin : ∀ m, Model.isFinite (f m).x = true ∧ Model.isFinite (f m).y = true ∧
      Model.isFinite (f m).z = true)
    (hfin : let total := Fin.foldl M (fun acc m => acc + f m) (0 : Vec3 (Model fmt))
            Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧
              Model.isFinite total.z = true) :
    let total := Fin.foldl M (fun acc m => acc + f m) (0 : Vec3 (Model fmt))
    ‖toRealVec total - ∑ m : Fin M, f₀ m‖ ≤
      ljMultiForceErrorBound M rMin σ ε (Model.unitRoundoffAt fmt) pairBound := by
  intro total
  let u := Model.unitRoundoffAt fmt
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hpow : 1 ≤ (1 + u) ^ (M - 1) := one_le_pow₀ (by linarith)
  let c1 : ℝ := (1 + u) ^ (M - 1) - 1
  let c2 : ℝ := (1 + u) ^ (M - 1)
  have hc1 : 0 ≤ c1 := sub_nonneg.mpr hpow
  have hc2 : 0 ≤ c2 := by positivity
  let absF0 : Fin M → Vec3 ℝ := fun m => ⟨|(f₀ m).x|, |(f₀ m).y|, |(f₀ m).z|⟩
  let absErr : Fin M → Vec3 ℝ := fun m =>
    ⟨|(toRealVec (f m) - f₀ m).x|, |(toRealVec (f m) - f₀ m).y|, |(toRealVec (f m) - f₀ m).z|⟩
  have hxSum : |Model.toReal total.x - (∑ m, f₀ m).x| ≤
      c1 * (∑ m, absF0 m).x + c2 * (∑ m, absErr m).x := by
    have hfold : total.x = Fin.foldl M (fun acc m => Model.add acc (f m).x) (Model.posZero fmt) := by
      dsimp [total]
      rw [foldl_vec3_x]
      rfl
    have hsumFin : Model.isFinite
        (Fin.foldl M (fun acc m => Model.add acc (f m).x) (Model.posZero fmt)) = true := by
      rw [← hfold]; exact hfin.1
    have hscanl : ∀ v ∈ (List.finRange M).scanl (fun acc m => Model.add acc (f m).x)
        (Model.posZero fmt), Model.isFinite v = true :=
      fun _ hv => Model.isFinite_of_mem_finRange_scanl_add hfmt hsumFin hv
    have eterm : ∀ m : Fin M, MixedError (Model.toReal (f m).x) (f₀ m).x 0 (absErr m).x :=
      fun m => MixedError.of_abs_sub_le (le_refl _)
    have hres := Model.mixedError_toReal_fin_foldl_add_absolute_of_toReal_eq_zero hfmt
      (Model.toReal_posZero fmt) hscanl (fun m => (htermFin m).1) eterm
    rw [← hfold, ← sum_vec3_x] at hres
    simpa [absF0, absErr, sum_vec3_x, c1, c2, u] using hres.bound
  have hySum : |Model.toReal total.y - (∑ m, f₀ m).y| ≤
      c1 * (∑ m, absF0 m).y + c2 * (∑ m, absErr m).y := by
    have hfold : total.y = Fin.foldl M (fun acc m => Model.add acc (f m).y) (Model.posZero fmt) := by
      dsimp [total]
      rw [foldl_vec3_y]
      rfl
    have hsumFin : Model.isFinite
        (Fin.foldl M (fun acc m => Model.add acc (f m).y) (Model.posZero fmt)) = true := by
      rw [← hfold]; exact hfin.2.1
    have hscanl : ∀ v ∈ (List.finRange M).scanl (fun acc m => Model.add acc (f m).y)
        (Model.posZero fmt), Model.isFinite v = true :=
      fun _ hv => Model.isFinite_of_mem_finRange_scanl_add hfmt hsumFin hv
    have eterm : ∀ m : Fin M, MixedError (Model.toReal (f m).y) (f₀ m).y 0 (absErr m).y :=
      fun m => MixedError.of_abs_sub_le (le_refl _)
    have hres := Model.mixedError_toReal_fin_foldl_add_absolute_of_toReal_eq_zero hfmt
      (Model.toReal_posZero fmt) hscanl (fun m => (htermFin m).2.1) eterm
    rw [← hfold, ← sum_vec3_y] at hres
    simpa [absF0, absErr, sum_vec3_y, c1, c2, u] using hres.bound
  have hzSum : |Model.toReal total.z - (∑ m, f₀ m).z| ≤
      c1 * (∑ m, absF0 m).z + c2 * (∑ m, absErr m).z := by
    have hfold : total.z = Fin.foldl M (fun acc m => Model.add acc (f m).z) (Model.posZero fmt) := by
      dsimp [total]
      rw [foldl_vec3_z]
      rfl
    have hsumFin : Model.isFinite
        (Fin.foldl M (fun acc m => Model.add acc (f m).z) (Model.posZero fmt)) = true := by
      rw [← hfold]; exact hfin.2.2
    have hscanl : ∀ v ∈ (List.finRange M).scanl (fun acc m => Model.add acc (f m).z)
        (Model.posZero fmt), Model.isFinite v = true :=
      fun _ hv => Model.isFinite_of_mem_finRange_scanl_add hfmt hsumFin hv
    have eterm : ∀ m : Fin M, MixedError (Model.toReal (f m).z) (f₀ m).z 0 (absErr m).z :=
      fun m => MixedError.of_abs_sub_le (le_refl _)
    have hres := Model.mixedError_toReal_fin_foldl_add_absolute_of_toReal_eq_zero hfmt
      (Model.toReal_posZero fmt) hscanl (fun m => (htermFin m).2.2) eterm
    rw [← hfold, ← sum_vec3_z] at hres
    simpa [absF0, absErr, sum_vec3_z, c1, c2, u] using hres.bound
  let v1 : Vec3 ℝ := c1 • ∑ m : Fin M, absF0 m
  let v2 : Vec3 ℝ := c2 • ∑ m : Fin M, absErr m
  have hcomp : ‖toRealVec total - ∑ m : Fin M, f₀ m‖ ≤ ‖v1 + v2‖ :=
    norm_le_of_componentwise_le hxSum hySum hzSum
  have hv1Norm : ‖v1‖ ≤ c1 * ((M : ℝ) *
      ((24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6))) := by
    rw [norm_smul, Real.norm_of_nonneg hc1]
    refine mul_le_mul_of_nonneg_left ?_ hc1
    calc
      ‖∑ m : Fin M, absF0 m‖ ≤ ∑ m : Fin M, ‖absF0 m‖ := norm_sum_le _ _
      _ = ∑ m : Fin M, ‖f₀ m‖ := by
        refine Finset.sum_congr rfl fun m _ => norm_absVec
      _ ≤ ∑ _m : Fin M, (24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6) :=
        Finset.sum_le_sum fun m _ => hexactBound m
      _ = (M : ℝ) * ((24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6)) := by
        simp [Finset.sum_const, nsmul_eq_mul]
  have hv2Norm : ‖v2‖ ≤ c2 * ((M : ℝ) * pairBound) := by
    rw [norm_smul, Real.norm_of_nonneg hc2]
    refine mul_le_mul_of_nonneg_left ?_ hc2
    calc
      ‖∑ m : Fin M, absErr m‖ ≤ ∑ m : Fin M, ‖absErr m‖ := norm_sum_le _ _
      _ = ∑ m : Fin M, ‖toRealVec (f m) - f₀ m‖ := by
        refine Finset.sum_congr rfl fun m _ => norm_absVec
      _ ≤ ∑ _m : Fin M, pairBound := Finset.sum_le_sum fun m _ => hpairErr m
      _ = (M : ℝ) * pairBound := by simp [Finset.sum_const, nsmul_eq_mul]
  calc
    ‖toRealVec total - ∑ m : Fin M, f₀ m‖ ≤ ‖v1 + v2‖ := hcomp
    _ ≤ ‖v1‖ + ‖v2‖ := norm_add_le v1 v2
    _ ≤ c1 * ((M : ℝ) * ((24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6))) +
        c2 * ((M : ℝ) * pairBound) := add_le_add hv1Norm hv2Norm
    _ = ljMultiForceErrorBound M rMin σ ε u pairBound := by
        dsimp [ljMultiForceErrorBound, c1, c2]
        ring_nf

/-! ### Sequential `fi = fi - coeff * d` Multi-Neighbor Accumulation (PTX & SASS) -/

/-- One sequential 1D LJ force accumulation step (`acc - coeff * d` or `fma(-coeff, d, acc)`). -/
def IsLJAccumStep1D (fmt : FloatFormat) (coeff d_k acc_k next_k : Model fmt) : Prop :=
  next_k = Model.fma (Model.neg coeff) d_k acc_k ∨
  next_k = Model.fma d_k (Model.neg coeff) acc_k ∨
  next_k = Model.sub acc_k (Model.mul coeff d_k) ∨
  next_k = Model.sub acc_k (Model.mul d_k coeff)

/-- One sequential 3D LJ force accumulation step (`fi = fi - coeff * d`). -/
def IsLJAccumStep (fmt : FloatFormat) (coeff : Model fmt) (d acc next : Vec3 (Model fmt)) : Prop :=
  IsLJAccumStep1D fmt coeff d.x acc.x next.x ∧
  IsLJAccumStep1D fmt coeff d.y acc.y next.y ∧
  IsLJAccumStep1D fmt coeff d.z acc.z next.z

private theorem isFinite_prev_of_accumStep1D {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {coeff d_k acc_k next_k : Model fmt}
    (hnext : Model.isFinite next_k = true)
    (hstep : IsLJAccumStep1D fmt coeff d_k acc_k next_k) :
    Model.isFinite acc_k = true := by
  rcases hstep with h1 | h2 | h3 | h4
  · rw [h1] at hnext
    exact (Model.isFinite_of_isFinite_fma hfmt hnext).2.2
  · rw [h2] at hnext
    exact (Model.isFinite_of_isFinite_fma hfmt hnext).2.2
  · rw [h3] at hnext
    exact (Model.isFinite_of_isFinite_sub hfmt hnext).1
  · rw [h4] at hnext
    exact (Model.isFinite_of_isFinite_sub hfmt hnext).1

private theorem accum_1d_zero {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {coeff d_k acc_k next_k : Model fmt} {coeff₀ d₀_k rCoeff aCoeff r_d : ℝ}
    (hacc0 : acc_k = 0)
    (hcoeffFin : Model.isFinite coeff = true)
    (ecoeff : MixedError (Model.toReal coeff) coeff₀ rCoeff aCoeff)
    (edk : MixedError (Model.toReal d_k) d₀_k r_d 0)
    (hnextFin : Model.isFinite next_k = true)
    (hstep : IsLJAccumStep1D fmt coeff d_k acc_k next_k) :
    MixedError (Model.toReal next_k) (-(coeff₀ * d₀_k)) 0
      (((1 + Model.unitRoundoffAt fmt) * (rCoeff + r_d + rCoeff * r_d) +
          Model.unitRoundoffAt fmt) * |coeff₀| * |d₀_k| +
        (1 + Model.unitRoundoffAt fmt) * (1 + r_d) * aCoeff * |d₀_k| +
        Model.underflowErrorAt fmt) := by
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have h1u : 0 ≤ 1 + u := by linarith
  have hqNonneg : 0 ≤ ((1 + u) * (rCoeff + r_d + rCoeff * r_d) + u) * |coeff₀| * |d₀_k| +
      (1 + u) * (1 + r_d) * aCoeff * |d₀_k| + η :=
    add_nonneg (add_nonneg
      (mul_nonneg (mul_nonneg (add_nonneg (mul_nonneg h1u
        (add_nonneg (add_nonneg ecoeff.r_nonneg edk.r_nonneg)
          (mul_nonneg ecoeff.r_nonneg edk.r_nonneg))) hu) (abs_nonneg _)) (abs_nonneg _))
      (mul_nonneg (mul_nonneg (mul_nonneg h1u (add_nonneg zero_le_one edk.r_nonneg))
        ecoeff.a_nonneg) (abs_nonneg _))) hη
  refine ⟨le_rfl, hqNonneg, ?_⟩
  rw [zero_mul, zero_add]
  have hcomp :
      |Model.toReal next_k - (-(coeff₀ * d₀_k))| ≤
        (((1 + u) * (rCoeff + r_d + rCoeff * r_d) + u) * |coeff₀| +
          (1 + u) * (1 + r_d) * aCoeff) * |d₀_k| + η := by
    rcases hstep with h1 | h2 | h3 | h4
    · exact component_force_error hfmt hcoeffFin ecoeff edk hnextFin
        (Or.inr (Or.inr (Or.inr (Or.inr (Or.inl (by rw [h1, hacc0]))))))
    · exact component_force_error hfmt hcoeffFin ecoeff edk hnextFin
        (Or.inr (Or.inr (Or.inr (Or.inr (Or.inr (by rw [h2, hacc0]))))))
    · exact component_force_error hfmt hcoeffFin ecoeff edk hnextFin
        (Or.inr (Or.inr (Or.inl (by rw [h3, hacc0]))))
    · exact component_force_error hfmt hcoeffFin ecoeff edk hnextFin
        (Or.inr (Or.inr (Or.inr (Or.inl (by rw [h4, hacc0])))))
  refine hcomp.trans_eq ?_
  ring

private theorem accum_1d_succ {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {n : ℕ} {coeff d_k acc_k next_k : Model fmt}
    {acc₀ coeff₀ d₀_k rCoeff aCoeff r_d A B : ℝ}
    (hA_nonneg : 0 ≤ A) (hB_nonneg : 0 ≤ B)
    (hA : |acc₀| ≤ A)
    (eacc : MixedError (Model.toReal acc_k) acc₀ 0
      (((1 + Model.unitRoundoffAt fmt) ^ n - 1) * A + (1 + Model.unitRoundoffAt fmt) ^ n * B))
    (hcoeffFin : Model.isFinite coeff = true)
    (ecoeff : MixedError (Model.toReal coeff) coeff₀ rCoeff aCoeff)
    (edk : MixedError (Model.toReal d_k) d₀_k r_d 0)
    (hnextFin : Model.isFinite next_k = true)
    (hstep : IsLJAccumStep1D fmt coeff d_k acc_k next_k) :
    let f₀ := -(coeff₀ * d₀_k)
    let q := ((1 + Model.unitRoundoffAt fmt) * (rCoeff + r_d + rCoeff * r_d) +
        Model.unitRoundoffAt fmt) * |coeff₀| * |d₀_k| +
      (1 + Model.unitRoundoffAt fmt) * (1 + r_d) * aCoeff * |d₀_k| +
      Model.underflowErrorAt fmt
    MixedError (Model.toReal next_k) (acc₀ + f₀) 0
      (((1 + Model.unitRoundoffAt fmt) ^ (n + 1) - 1) * (A + |f₀|) +
        (1 + Model.unitRoundoffAt fmt) ^ (n + 1) * (B + q)) := by
  intro f₀ q
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have h1u : 0 ≤ 1 + u := by linarith
  have hpow : 1 ≤ (1 + u) ^ n := one_le_pow₀ (by linarith)
  have hpowSucc : 1 ≤ (1 + u) ^ (n + 1) := one_le_pow₀ (by linarith)
  have h1uLePowSucc : 1 + u ≤ (1 + u) ^ (n + 1) := by
    rw [pow_succ]
    exact le_mul_of_one_le_left h1u hpow
  have huLePowSuccSub : u ≤ (1 + u) ^ (n + 1) - 1 := by linarith
  have hpowSuccSubNonneg : 0 ≤ (1 + u) ^ (n + 1) - 1 := sub_nonneg.mpr hpowSucc
  have hqNonneg : 0 ≤ q :=
    add_nonneg (add_nonneg
      (mul_nonneg (mul_nonneg (add_nonneg (mul_nonneg h1u
        (add_nonneg (add_nonneg ecoeff.r_nonneg edk.r_nonneg)
          (mul_nonneg ecoeff.r_nonneg edk.r_nonneg))) hu) (abs_nonneg _)) (abs_nonneg _))
      (mul_nonneg (mul_nonneg (mul_nonneg h1u (add_nonneg zero_le_one edk.r_nonneg))
        ecoeff.a_nonneg) (abs_nonneg _))) hη
  have hTargetNonneg : 0 ≤ ((1 + u) ^ (n + 1) - 1) * (A + |f₀|) + (1 + u) ^ (n + 1) * (B + q) :=
    add_nonneg (mul_nonneg hpowSuccSubNonneg (add_nonneg hA_nonneg (abs_nonneg _)))
      (mul_nonneg (by positivity) (add_nonneg hB_nonneg hqNonneg))
  refine ⟨le_rfl, hTargetNonneg, ?_⟩
  rw [zero_mul, zero_add]
  have hAbsAcc : |acc₀ + f₀| ≤ A + |f₀| := (abs_add_le acc₀ f₀).trans (add_le_add hA le_rfl)
  have hpNonneg : 0 ≤ (rCoeff + r_d + rCoeff * r_d) * |coeff₀ * d₀_k| +
      (1 + r_d) * aCoeff * |d₀_k| :=
    add_nonneg
      (mul_nonneg (add_nonneg (add_nonneg ecoeff.r_nonneg edk.r_nonneg)
        (mul_nonneg ecoeff.r_nonneg edk.r_nonneg)) (abs_nonneg _))
      (mul_nonneg (mul_nonneg (add_nonneg zero_le_one edk.r_nonneg) ecoeff.a_nonneg) (abs_nonneg _))
  have hqEq : q = u * |f₀| +
      (1 + u) * ((rCoeff + r_d + rCoeff * r_d) * |coeff₀ * d₀_k| + (1 + r_d) * aCoeff * |d₀_k|) +
      η := by
    dsimp [q, f₀, u, η]
    rw [abs_neg, abs_mul]
    ring
  rcases hstep with h1 | h2 | h3 | h4
  · rw [h1] at hnextFin ⊢
    have enegCoeff := Model.mixedError_toReal_neg hcoeffFin ecoeff
    have efma := Model.mixedError_toReal_fma hfmt hnextFin enegCoeff edk eacc
    have hb := efma.bound
    rw [neg_mul, ← show f₀ = -(coeff₀ * d₀_k) from rfl, add_comm f₀ acc₀] at hb
    simp only [abs_neg, mul_zero, zero_mul, add_zero, zero_add] at hb
    dsimp only [f₀] at hb
    rw [abs_neg] at hb
    have hstepBound :
        u * |acc₀ + -(coeff₀ * d₀_k)| +
          (1 + u) * ((rCoeff + r_d + rCoeff * r_d) * |coeff₀ * d₀_k| +
            (1 + r_d) * aCoeff * |d₀_k| +
            (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B)) + η ≤
        ((1 + u) ^ (n + 1) - 1) * (A + |f₀|) + (1 + u) ^ (n + 1) * (B + q) := by
      have huTerm : u * |acc₀ + -(coeff₀ * d₀_k)| ≤ u * (A + |f₀|) := by
        simpa [f₀] using mul_le_mul_of_nonneg_left hAbsAcc hu
      have h1_part : u * (A + |f₀|) +
          (1 + u) * ((rCoeff + r_d + rCoeff * r_d) * |coeff₀ * d₀_k| +
            (1 + r_d) * aCoeff * |d₀_k| +
            (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B)) + η =
          ((1 + u) ^ (n + 1) - 1) * A + (1 + u) ^ (n + 1) * B + q := by
        rw [hqEq, pow_succ]
        ring
      have h2_part : 0 ≤ ((1 + u) ^ (n + 1) - 1) * |f₀| :=
        mul_nonneg hpowSuccSubNonneg (abs_nonneg _)
      have h3_part : q ≤ (1 + u) ^ (n + 1) * q := le_mul_of_one_le_left hqNonneg hpowSucc
      linarith only [huTerm, h1_part, h2_part, h3_part]
    have hb' : |Model.toReal (Model.fma (Model.neg coeff) d_k acc_k) - (acc₀ + f₀)| ≤
        u * |acc₀ + -(coeff₀ * d₀_k)| +
          (1 + u) * ((rCoeff + r_d + rCoeff * r_d) * |coeff₀ * d₀_k| +
            (1 + r_d) * aCoeff * |d₀_k| +
            (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B)) + η := by
      dsimp only [f₀]
      simpa only [add_assoc] using hb
    exact hb'.trans hstepBound
  · rw [h2] at hnextFin ⊢
    have enegCoeff := Model.mixedError_toReal_neg hcoeffFin ecoeff
    have efma := Model.mixedError_toReal_fma hfmt hnextFin edk enegCoeff eacc
    have hb := efma.bound
    rw [mul_neg, mul_comm d₀_k coeff₀, ← show f₀ = -(coeff₀ * d₀_k) from rfl, add_comm f₀ acc₀] at hb
    simp only [abs_neg, mul_zero, zero_mul, add_zero, zero_add] at hb
    dsimp only [f₀] at hb
    rw [abs_neg] at hb
    have hstepBound :
        u * |acc₀ + -(coeff₀ * d₀_k)| +
          (1 + u) * ((r_d + rCoeff + r_d * rCoeff) * |coeff₀ * d₀_k| +
            (1 + r_d) * aCoeff * |d₀_k| +
            (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B)) + η ≤
        ((1 + u) ^ (n + 1) - 1) * (A + |f₀|) + (1 + u) ^ (n + 1) * (B + q) := by
      have huTerm : u * |acc₀ + -(coeff₀ * d₀_k)| ≤ u * (A + |f₀|) := by
        simpa [f₀] using mul_le_mul_of_nonneg_left hAbsAcc hu
      have h1_part : u * (A + |f₀|) +
          (1 + u) * ((r_d + rCoeff + r_d * rCoeff) * |coeff₀ * d₀_k| +
            (1 + r_d) * aCoeff * |d₀_k| +
            (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B)) + η =
          ((1 + u) ^ (n + 1) - 1) * A + (1 + u) ^ (n + 1) * B + q := by
        rw [hqEq, pow_succ]
        ring
      have h2_part : 0 ≤ ((1 + u) ^ (n + 1) - 1) * |f₀| :=
        mul_nonneg hpowSuccSubNonneg (abs_nonneg _)
      have h3_part : q ≤ (1 + u) ^ (n + 1) * q := le_mul_of_one_le_left hqNonneg hpowSucc
      linarith only [huTerm, h1_part, h2_part, h3_part]
    have hb' : |Model.toReal (Model.fma d_k (Model.neg coeff) acc_k) - (acc₀ + f₀)| ≤
        u * |acc₀ + -(coeff₀ * d₀_k)| +
          (1 + u) * ((r_d + rCoeff + r_d * rCoeff) * |coeff₀ * d₀_k| +
            (1 + r_d) * aCoeff * |d₀_k| +
            (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B)) + η := by
      dsimp only [f₀]
      simpa only [add_assoc] using hb
    exact hb'.trans hstepBound
  · rw [h3] at hnextFin ⊢
    have hmulFin : Model.isFinite (Model.mul coeff d_k) = true :=
      (Model.isFinite_of_isFinite_sub hfmt hnextFin).2
    have emul := Model.mixedError_toReal_mul hfmt hmulFin ecoeff edk
    have emulAbs : MixedError (Model.toReal (Model.mul coeff d_k)) (coeff₀ * d₀_k) 0 q := by
      refine (emul.absolute_of_abs_le le_rfl).mono le_rfl (le_of_eq ?_)
      dsimp [q, u, η]
      rw [abs_mul]
      ring
    have esub := Model.mixedError_toReal_sub hfmt hnextFin eacc emulAbs
    have hb := esub.bound
    rw [show acc₀ - coeff₀ * d₀_k = acc₀ + f₀ by dsimp [f₀]; ring] at hb
    simp only [zero_mul, zero_add] at hb
    have hstepBound :
        u * |acc₀ + f₀| + (1 + u) * (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B + q) ≤
        ((1 + u) ^ (n + 1) - 1) * (A + |f₀|) + (1 + u) ^ (n + 1) * (B + q) := by
      have huTerm : u * |acc₀ + f₀| ≤ u * (A + |f₀|) := mul_le_mul_of_nonneg_left hAbsAcc hu
      have h1_part : u * (A + |f₀|) + (1 + u) * (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B + q) =
          ((1 + u) ^ (n + 1) - 1) * A + (1 + u) ^ (n + 1) * B + u * |f₀| + (1 + u) * q := by
        rw [pow_succ]
        ring
      have h2_part : u * |f₀| ≤ ((1 + u) ^ (n + 1) - 1) * |f₀| :=
        mul_le_mul_of_nonneg_right huLePowSuccSub (abs_nonneg _)
      have h3_part : (1 + u) * q ≤ (1 + u) ^ (n + 1) * q :=
        mul_le_mul_of_nonneg_right h1uLePowSucc hqNonneg
      linarith only [huTerm, h1_part, h2_part, h3_part]
    exact hb.trans hstepBound
  · rw [h4] at hnextFin ⊢
    have hmulFin : Model.isFinite (Model.mul d_k coeff) = true :=
      (Model.isFinite_of_isFinite_sub hfmt hnextFin).2
    have emul := Model.mixedError_toReal_mul hfmt hmulFin edk ecoeff
    have emulAbs : MixedError (Model.toReal (Model.mul d_k coeff)) (coeff₀ * d₀_k) 0 q := by
      rw [mul_comm d₀_k coeff₀] at emul
      refine (emul.absolute_of_abs_le le_rfl).mono le_rfl (le_of_eq ?_)
      dsimp [q, u, η]
      rw [abs_mul]
      ring
    have esub := Model.mixedError_toReal_sub hfmt hnextFin eacc emulAbs
    have hb := esub.bound
    rw [show acc₀ - coeff₀ * d₀_k = acc₀ + f₀ by dsimp [f₀]; ring] at hb
    simp only [zero_mul, zero_add] at hb
    have hstepBound :
        u * |acc₀ + f₀| + (1 + u) * (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B + q) ≤
        ((1 + u) ^ (n + 1) - 1) * (A + |f₀|) + (1 + u) ^ (n + 1) * (B + q) := by
      have huTerm : u * |acc₀ + f₀| ≤ u * (A + |f₀|) := mul_le_mul_of_nonneg_left hAbsAcc hu
      have h1_part : u * (A + |f₀|) + (1 + u) * (((1 + u) ^ n - 1) * A + (1 + u) ^ n * B + q) =
          ((1 + u) ^ (n + 1) - 1) * A + (1 + u) ^ (n + 1) * B + u * |f₀| + (1 + u) * q := by
        rw [pow_succ]
        ring
      have h2_part : u * |f₀| ≤ ((1 + u) ^ (n + 1) - 1) * |f₀| :=
        mul_le_mul_of_nonneg_right huLePowSuccSub (abs_nonneg _)
      have h3_part : (1 + u) * q ≤ (1 + u) ^ (n + 1) * q :=
        mul_le_mul_of_nonneg_right h1uLePowSucc hqNonneg
      linarith only [huTerm, h1_part, h2_part, h3_part]
    exact hb.trans hstepBound

private theorem mixedError_toReal_accum_1d {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (M : ℕ) (coeff d : Fin M → Model fmt) (acc : Fin (M + 1) → Model fmt)
    (coeff₀ d₀ : Fin M → ℝ) (rCoeff aCoeff : Fin M → ℝ) {r_d : ℝ}
    (hinit : acc 0 = 0)
    (hcoeffFin : ∀ m, Model.isFinite (coeff m) = true)
    (ecoeff : ∀ m, MixedError (Model.toReal (coeff m)) (coeff₀ m) (rCoeff m) (aCoeff m))
    (ed : ∀ m, MixedError (Model.toReal (d m)) (d₀ m) r_d 0)
    (hfin : Model.isFinite (acc ⟨M, Nat.lt_succ_self M⟩) = true)
    (hstep : ∀ m : Fin M, IsLJAccumStep1D fmt (coeff m) (d m) (acc m.castSucc) (acc m.succ)) :
    let u := Model.unitRoundoffAt fmt
    let η := Model.underflowErrorAt fmt
    let f₀ : Fin M → ℝ := fun m => -(coeff₀ m * d₀ m)
    let q : Fin M → ℝ := fun m =>
      ((1 + u) * (rCoeff m + r_d + rCoeff m * r_d) + u) * |coeff₀ m| * |d₀ m| +
        (1 + u) * (1 + r_d) * aCoeff m * |d₀ m| + η
    MixedError (Model.toReal (acc ⟨M, Nat.lt_succ_self M⟩)) (∑ m : Fin M, f₀ m) 0
      (((1 + u) ^ (M - 1) - 1) * (∑ m : Fin M, |f₀ m|) +
        (1 + u) ^ (M - 1) * (∑ m : Fin M, q m)) := by
  induction M with
  | zero =>
    simp only [Fin.sum_univ_zero, Nat.zero_sub, pow_zero, sub_self, zero_mul, one_mul, add_zero]
    rw [show (⟨0, Nat.lt_succ_self 0⟩ : Fin 1) = 0 from rfl, hinit,
      Model.zero_eq_posZero, Model.toReal_posZero]
    exact MixedError.refl 0
  | succ k ih =>
    intro u η f₀ q
    have hprevFin : Model.isFinite (acc ⟨k, Nat.lt_succ_of_lt (Nat.lt_succ_self k)⟩) = true :=
      isFinite_prev_of_accumStep1D hfmt hfin (hstep (Fin.last k))
    have hIH := ih
      (fun m => coeff m.castSucc) (fun m => d m.castSucc) (fun i => acc i.castSucc)
      (fun m => coeff₀ m.castSucc) (fun m => d₀ m.castSucc)
      (fun m => rCoeff m.castSucc) (fun m => aCoeff m.castSucc)
      hinit (fun m => hcoeffFin m.castSucc) (fun m => ecoeff m.castSucc)
      (fun m => ed m.castSucc) hprevFin (fun m => hstep m.castSucc)
    have hsumF0 : ∑ m : Fin (k + 1), f₀ m =
        (∑ m : Fin k, f₀ m.castSucc) + f₀ (Fin.last k) := Fin.sum_univ_castSucc f₀
    have hsumAbs : ∑ m : Fin (k + 1), |f₀ m| =
        (∑ m : Fin k, |f₀ m.castSucc|) + |f₀ (Fin.last k)| :=
      Fin.sum_univ_castSucc (fun m => |f₀ m|)
    have hsumQ : ∑ m : Fin (k + 1), q m =
        (∑ m : Fin k, q m.castSucc) + q (Fin.last k) := Fin.sum_univ_castSucc q
    rw [hsumF0, hsumAbs, hsumQ]
    cases k with
    | zero =>
      simp only [Fin.sum_univ_zero, zero_add]
      have hzero := accum_1d_zero hfmt hinit (hcoeffFin (Fin.last 0)) (ecoeff (Fin.last 0))
        (ed (Fin.last 0)) hfin (hstep (Fin.last 0))
      simpa [f₀, q, u, η] using hzero
    | succ n =>
      have hA_nonneg : 0 ≤ ∑ m : Fin (n + 1), |f₀ m.castSucc| :=
        Finset.sum_nonneg fun _ _ => abs_nonneg _
      have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
      have h1u : 0 ≤ 1 + u := by linarith
      have hB_nonneg : 0 ≤ ∑ m : Fin (n + 1), q m.castSucc := by
        refine Finset.sum_nonneg fun m _ => ?_
        dsimp [q]
        let hm := m.castSucc
        exact add_nonneg (add_nonneg
          (mul_nonneg (mul_nonneg (add_nonneg (mul_nonneg h1u
            (add_nonneg (add_nonneg (ecoeff hm).r_nonneg (ed hm).r_nonneg)
              (mul_nonneg (ecoeff hm).r_nonneg (ed hm).r_nonneg))) hu) (abs_nonneg _))
            (abs_nonneg _))
          (mul_nonneg (mul_nonneg (mul_nonneg h1u (add_nonneg zero_le_one (ed hm).r_nonneg))
            (ecoeff hm).a_nonneg) (abs_nonneg _))) (Model.underflowErrorAt_pos fmt).le
      have hAbsSum : |∑ m : Fin (n + 1), f₀ m.castSucc| ≤ ∑ m : Fin (n + 1), |f₀ m.castSucc| :=
        Finset.abs_sum_le_sum_abs _ _
      have hsucc := accum_1d_succ hfmt hA_nonneg hB_nonneg hAbsSum hIH
        (hcoeffFin (Fin.last (n + 1))) (ecoeff (Fin.last (n + 1))) (ed (Fin.last (n + 1)))
        hfin (hstep (Fin.last (n + 1)))
      simpa [f₀, q, u, η, Nat.add_sub_cancel] using hsucc

/-- Schedule-polymorphic multi-neighbor LJ force accumulation error bound covering both PTX (`sub(acc, mul)`) and SASS (`fma(-coeff, d, acc)`). -/
theorem ljTotalForceAccum_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {M : ℕ} {eps sig2 : Model fmt} {coeff : Fin M → Model fmt}
    {d : Fin M → Vec3 (Model fmt)} {acc : Fin (M + 1) → Vec3 (Model fmt)}
    {d₀ : Fin M → Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : ∀ m, rMin ≤ ‖d₀ m‖) (hrHi : ∀ m, ‖d₀ m‖ ≤ rMax)
    (hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (_hrs20 : 0 ≤ r_s2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hd : ∀ m, (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x r_d 0) ∧
               (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y r_d 0) ∧
               (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z r_d 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (hcoeffEval : ∀ m, IsLJPairCoeffEval fmt eps sig2 (d m) (d₀ m) r_d (coeff m))
    (hinit : acc 0 = 0)
    (hstep : ∀ m : Fin M, IsLJAccumStep fmt (coeff m) (d m) (acc m.castSucc) (acc m.succ))
    (hfin : let total := acc ⟨M, Nat.lt_succ_self M⟩
            Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧
              Model.isFinite total.z = true) :
    let total := acc ⟨M, Nat.lt_succ_self M⟩
    let pairBound := ljForceErrorBound rMin rMax σ ε
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2
    ‖toRealVec total - ∑ m : Fin M, ljForceExact ε σ (d₀ m)‖ ≤
      ljMultiForceErrorBound M rMin σ ε (Model.unitRoundoffAt fmt) pairBound := by
  intro total pairBound
  let u := Model.unitRoundoffAt fmt
  let η := Model.underflowErrorAt fmt
  have hu0 : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη0 : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have h1u : 0 ≤ 1 + u := by linarith
  have hspec := fun m =>
    ljPairCoeffEval_spec hfmt h2 h24 hrMin (hrLo m) (hrHi m) hε hrd0 heps hsig2 hu (hcoeffEval m)
  let rCoeff : Fin M → ℝ := fun m => (hspec m).choose
  let aCoeff : Fin M → ℝ := fun m => (hspec m).choose_spec.choose
  have hspecProp := fun m => (hspec m).choose_spec.choose_spec
  let coeff₀ : Fin M → ℝ := fun m => LennardJones.ljForceCoeff ε σ (Vec3.normSq (d₀ m))
  let f₀ : Fin M → Vec3 ℝ := fun m => ljForceExact ε σ (d₀ m)
  let qVec : Fin M → Vec3 ℝ := fun m =>
    let rF := (1 + u) * (rCoeff m + r_d + rCoeff m * r_d) + u
    let A := rF * |coeff₀ m| + (1 + u) * (1 + r_d) * aCoeff m
    ⟨A * |(d₀ m).x| + η, A * |(d₀ m).y| + η, A * |(d₀ m).z| + η⟩
  have hqVecNorm : ∀ m, ‖qVec m‖ ≤ pairBound := by
    intro m
    let rF := (1 + u) * (rCoeff m + r_d + rCoeff m * r_d) + u
    let A := rF * |coeff₀ m| + (1 + u) * (1 + r_d) * aCoeff m
    have hrCoeff0 : 0 ≤ rCoeff m := (hspecProp m).1
    have haCoeff0 : 0 ≤ aCoeff m := (hspecProp m).2.1
    have hA0 : 0 ≤ A := by
      have hrF0 : 0 ≤ rF :=
        add_nonneg (mul_nonneg h1u (add_nonneg (add_nonneg hrCoeff0 hrd0)
          (mul_nonneg hrCoeff0 hrd0))) hu0
      exact add_nonneg (mul_nonneg hrF0 (abs_nonneg _))
        (mul_nonneg (mul_nonneg h1u (add_nonneg zero_le_one hrd0)) haCoeff0)
    have hnorm : ‖qVec m‖ ≤ A * ‖d₀ m‖ + Real.sqrt 3 * η :=
      vec3_norm_add_abs_le hA0 hη0
        (le_of_eq (abs_of_nonneg (add_nonneg (mul_nonneg hA0 (abs_nonneg _)) hη0)))
        (le_of_eq (abs_of_nonneg (add_nonneg (mul_nonneg hA0 (abs_nonneg _)) hη0)))
        (le_of_eq (abs_of_nonneg (add_nonneg (mul_nonneg hA0 (abs_nonneg _)) hη0)))
    refine hnorm.trans ?_
    have hle := (hspecProp m).2.2.2.2
    calc
      A * ‖d₀ m‖ + Real.sqrt 3 * η
        = rF * |coeff₀ m| * ‖d₀ m‖ + (1 + u) * (1 + r_d) * aCoeff m * ‖d₀ m‖ + Real.sqrt 3 * η := by
          dsimp [A]; ring
      _ ≤ pairBound := hle
  have hpow : 1 ≤ (1 + u) ^ (M - 1) := one_le_pow₀ (by linarith)
  let c1 : ℝ := (1 + u) ^ (M - 1) - 1
  let c2 : ℝ := (1 + u) ^ (M - 1)
  have hc1 : 0 ≤ c1 := sub_nonneg.mpr hpow
  have hc2 : 0 ≤ c2 := by positivity
  let absF0 : Fin M → Vec3 ℝ := fun m => ⟨|(f₀ m).x|, |(f₀ m).y|, |(f₀ m).z|⟩
  have hf0EqX : ∀ m, (f₀ m).x = -(coeff₀ m * (d₀ m).x) := fun m => by
    dsimp [f₀, ljForceExact, coeff₀]; ring
  have hf0EqY : ∀ m, (f₀ m).y = -(coeff₀ m * (d₀ m).y) := fun m => by
    dsimp [f₀, ljForceExact, coeff₀]; ring
  have hf0EqZ : ∀ m, (f₀ m).z = -(coeff₀ m * (d₀ m).z) := fun m => by
    dsimp [f₀, ljForceExact, coeff₀]; ring
  have hxSum : |Model.toReal total.x - (∑ m, f₀ m).x| ≤
      c1 * (∑ m, absF0 m).x + c2 * (∑ m, qVec m).x := by
    have h1d := mixedError_toReal_accum_1d hfmt M coeff (fun m => (d m).x)
      (fun k => (acc k).x) coeff₀ (fun m => (d₀ m).x) rCoeff aCoeff
      (by rw [hinit]; rfl) (fun m => (hspecProp m).2.2.1)
      (fun m => (hspecProp m).2.2.2.1) (fun m => (hd m).1.2) hfin.1
      (fun m => (hstep m).1)
    have hb := h1d.bound
    rw [zero_mul, zero_add] at hb
    rw [sum_vec3_x]
    simpa [total, absF0, qVec, f₀, ljForceExact, coeff₀, c1, c2, u, η, sum_vec3_x,
      mul_add, add_mul, mul_assoc] using hb
  have hySum : |Model.toReal total.y - (∑ m, f₀ m).y| ≤
      c1 * (∑ m, absF0 m).y + c2 * (∑ m, qVec m).y := by
    have h1d := mixedError_toReal_accum_1d hfmt M coeff (fun m => (d m).y)
      (fun k => (acc k).y) coeff₀ (fun m => (d₀ m).y) rCoeff aCoeff
      (by rw [hinit]; rfl) (fun m => (hspecProp m).2.2.1)
      (fun m => (hspecProp m).2.2.2.1) (fun m => (hd m).2.1.2) hfin.2.1
      (fun m => (hstep m).2.1)
    have hb := h1d.bound
    rw [zero_mul, zero_add] at hb
    rw [sum_vec3_y]
    simpa [total, absF0, qVec, f₀, ljForceExact, coeff₀, c1, c2, u, η, sum_vec3_y,
      mul_add, add_mul, mul_assoc] using hb
  have hzSum : |Model.toReal total.z - (∑ m, f₀ m).z| ≤
      c1 * (∑ m, absF0 m).z + c2 * (∑ m, qVec m).z := by
    have h1d := mixedError_toReal_accum_1d hfmt M coeff (fun m => (d m).z)
      (fun k => (acc k).z) coeff₀ (fun m => (d₀ m).z) rCoeff aCoeff
      (by rw [hinit]; rfl) (fun m => (hspecProp m).2.2.1)
      (fun m => (hspecProp m).2.2.2.1) (fun m => (hd m).2.2.2) hfin.2.2
      (fun m => (hstep m).2.2)
    have hb := h1d.bound
    rw [zero_mul, zero_add] at hb
    rw [sum_vec3_z]
    simpa [total, absF0, qVec, f₀, ljForceExact, coeff₀, c1, c2, u, η, sum_vec3_z,
      mul_add, add_mul, mul_assoc] using hb
  let v1 : Vec3 ℝ := c1 • ∑ m : Fin M, absF0 m
  let v2 : Vec3 ℝ := c2 • ∑ m : Fin M, qVec m
  have hcomp : ‖toRealVec total - ∑ m : Fin M, f₀ m‖ ≤ ‖v1 + v2‖ :=
    norm_le_of_componentwise_le hxSum hySum hzSum
  have hv1Norm : ‖v1‖ ≤ c1 * ((M : ℝ) *
      ((24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6))) := by
    rw [norm_smul, Real.norm_of_nonneg hc1]
    refine mul_le_mul_of_nonneg_left ?_ hc1
    calc
      ‖∑ m : Fin M, absF0 m‖ ≤ ∑ m : Fin M, ‖absF0 m‖ := norm_sum_le _ _
      _ = ∑ m : Fin M, ‖f₀ m‖ := by
        refine Finset.sum_congr rfl fun m _ => norm_absVec
      _ ≤ ∑ _m : Fin M, (24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6) :=
        Finset.sum_le_sum fun m _ => norm_ljForceExact_le hrMin (hrLo m) hσ hε
      _ = (M : ℝ) * ((24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6)) := by
        simp [Finset.sum_const, nsmul_eq_mul]
  have hv2Norm : ‖v2‖ ≤ c2 * ((M : ℝ) * pairBound) := by
    rw [norm_smul, Real.norm_of_nonneg hc2]
    refine mul_le_mul_of_nonneg_left ?_ hc2
    calc
      ‖∑ m : Fin M, qVec m‖ ≤ ∑ m : Fin M, ‖qVec m‖ := norm_sum_le _ _
      _ ≤ ∑ _m : Fin M, pairBound := Finset.sum_le_sum fun m _ => hqVecNorm m
      _ = (M : ℝ) * pairBound := by simp [Finset.sum_const, nsmul_eq_mul]
  calc
    ‖toRealVec total - ∑ m : Fin M, f₀ m‖ ≤ ‖v1 + v2‖ := hcomp
    _ ≤ ‖v1‖ + ‖v2‖ := norm_add_le v1 v2
    _ ≤ c1 * ((M : ℝ) * ((24 * ε / rMin) * max (2 * (σ / rMin) ^ 12) ((σ / rMin) ^ 6))) +
        c2 * ((M : ℝ) * pairBound) := add_le_add hv1Norm hv2Norm
    _ = ljMultiForceErrorBound M rMin σ ε u pairBound := by
        dsimp [ljMultiForceErrorBound, c1, c2]
        ring_nf

private def accumPrefixVec {fmt : FloatFormat} {M : ℕ}
    (step : Vec3 (Model fmt) → Fin M → Vec3 (Model fmt))
    (k : Fin (M + 1)) : Vec3 (Model fmt) :=
  Fin.foldl k.1
    (fun acc (j : Fin k.1) => step acc ⟨j.1, Nat.lt_of_lt_of_le j.2 (Nat.le_of_lt_succ k.2)⟩)
    (0 : Vec3 (Model fmt))

private theorem accumPrefixVec_zero {fmt : FloatFormat} {M : ℕ}
    (step : Vec3 (Model fmt) → Fin M → Vec3 (Model fmt)) :
    accumPrefixVec step 0 = 0 := by
  rfl

private theorem accumPrefixVec_succ {fmt : FloatFormat} {M : ℕ}
    (step : Vec3 (Model fmt) → Fin M → Vec3 (Model fmt)) (m : Fin M) :
    accumPrefixVec step m.succ = step (accumPrefixVec step m.castSucc) m := by
  dsimp [accumPrefixVec]
  rw [Fin.foldl_succ_last]
  rfl

private theorem accumPrefixVec_last {fmt : FloatFormat} {M : ℕ}
    (step : Vec3 (Model fmt) → Fin M → Vec3 (Model fmt)) :
    accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩ = Fin.foldl M step (0 : Vec3 (Model fmt)) := by
  rfl

/-- Multi-neighbor LJ force bound specialized to SASS FMA contraction `fma(-coeff, d, fi)`. -/
theorem ljTotalForceFma_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {M : ℕ} {eps sig2 : Model fmt} {coeff : Fin M → Model fmt}
    {d : Fin M → Vec3 (Model fmt)} {d₀ : Fin M → Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : ∀ m, rMin ≤ ‖d₀ m‖) (hrHi : ∀ m, ‖d₀ m‖ ≤ rMax)
    (hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (hrs20 : 0 ≤ r_s2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hd : ∀ m, (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x r_d 0) ∧
               (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y r_d 0) ∧
               (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z r_d 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (hcoeffEval : ∀ m, IsLJPairCoeffEval fmt eps sig2 (d m) (d₀ m) r_d (coeff m))
    (hfin : let total := Fin.foldl M
              (fun acc m =>
                ⟨Model.fma (Model.neg (coeff m)) (d m).x acc.x,
                 Model.fma (Model.neg (coeff m)) (d m).y acc.y,
                 Model.fma (Model.neg (coeff m)) (d m).z acc.z⟩)
              (0 : Vec3 (Model fmt))
            Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧
              Model.isFinite total.z = true) :
    let total := Fin.foldl M
      (fun acc m =>
        ⟨Model.fma (Model.neg (coeff m)) (d m).x acc.x,
         Model.fma (Model.neg (coeff m)) (d m).y acc.y,
         Model.fma (Model.neg (coeff m)) (d m).z acc.z⟩)
      (0 : Vec3 (Model fmt))
    let pairBound := ljForceErrorBound rMin rMax σ ε
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2
    ‖toRealVec total - ∑ m : Fin M, ljForceExact ε σ (d₀ m)‖ ≤
      ljMultiForceErrorBound M rMin σ ε (Model.unitRoundoffAt fmt) pairBound := by
  let step : Vec3 (Model fmt) → Fin M → Vec3 (Model fmt) := fun acc m =>
    ⟨Model.fma (Model.neg (coeff m)) (d m).x acc.x,
     Model.fma (Model.neg (coeff m)) (d m).y acc.y,
     Model.fma (Model.neg (coeff m)) (d m).z acc.z⟩
  have hlast : accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩ = Fin.foldl M step (0 : Vec3 (Model fmt)) :=
    accumPrefixVec_last step
  have hfin' : Model.isFinite (accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩).x = true ∧
      Model.isFinite (accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩).y = true ∧
      Model.isFinite (accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩).z = true := by
    rw [hlast]; exact hfin
  have hres := ljTotalForceAccum_error hfmt h2 h24 hrMin hrLo hrHi hσ hε hrd0 hrs20 heps hsig2 hd hu
    hcoeffEval (accumPrefixVec_zero step)
    (fun m => by
      rw [accumPrefixVec_succ]
      exact ⟨Or.inl rfl, Or.inl rfl, Or.inl rfl⟩)
    hfin'
  rw [hlast] at hres
  exact hres

/-- Multi-neighbor LJ force bound specialized to emitted NVVM PTX `sub(fi, mul(d, coeff))`. -/
theorem ljTotalForceSubMul_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {M : ℕ} {eps sig2 : Model fmt} {coeff : Fin M → Model fmt}
    {d : Fin M → Vec3 (Model fmt)} {d₀ : Fin M → Vec3 ℝ} {rMin rMax σ ε r_d r_s2 : ℝ}
    (hrMin : 0 < rMin) (hrLo : ∀ m, rMin ≤ ‖d₀ m‖) (hrHi : ∀ m, ‖d₀ m‖ ≤ rMax)
    (hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (hrs20 : 0 ≤ r_s2)
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = ε)
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) (σ ^ 2) r_s2 (Model.underflowErrorAt fmt))
    (hd : ∀ m, (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x r_d 0) ∧
               (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y r_d 0) ∧
               (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z r_d 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * r_d + r_d ^ 2) + Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / rMin ^ 2 < 1)
    (hcoeffEval : ∀ m, IsLJPairCoeffEval fmt eps sig2 (d m) (d₀ m) r_d (coeff m))
    (hfin : let total := Fin.foldl M
              (fun acc m =>
                ⟨Model.sub acc.x (Model.mul (d m).x (coeff m)),
                 Model.sub acc.y (Model.mul (d m).y (coeff m)),
                 Model.sub acc.z (Model.mul (d m).z (coeff m))⟩)
              (0 : Vec3 (Model fmt))
            Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧
              Model.isFinite total.z = true) :
    let total := Fin.foldl M
      (fun acc m =>
        ⟨Model.sub acc.x (Model.mul (d m).x (coeff m)),
         Model.sub acc.y (Model.mul (d m).y (coeff m)),
         Model.sub acc.z (Model.mul (d m).z (coeff m))⟩)
      (0 : Vec3 (Model fmt))
    let pairBound := ljForceErrorBound rMin rMax σ ε
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_d r_s2
    ‖toRealVec total - ∑ m : Fin M, ljForceExact ε σ (d₀ m)‖ ≤
      ljMultiForceErrorBound M rMin σ ε (Model.unitRoundoffAt fmt) pairBound := by
  let step : Vec3 (Model fmt) → Fin M → Vec3 (Model fmt) := fun acc m =>
    ⟨Model.sub acc.x (Model.mul (d m).x (coeff m)),
     Model.sub acc.y (Model.mul (d m).y (coeff m)),
     Model.sub acc.z (Model.mul (d m).z (coeff m))⟩
  have hlast : accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩ = Fin.foldl M step (0 : Vec3 (Model fmt)) :=
    accumPrefixVec_last step
  have hfin' : Model.isFinite (accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩).x = true ∧
      Model.isFinite (accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩).y = true ∧
      Model.isFinite (accumPrefixVec step ⟨M, Nat.lt_succ_self M⟩).z = true := by
    rw [hlast]; exact hfin
  have hres := ljTotalForceAccum_error hfmt h2 h24 hrMin hrLo hrHi hσ hε hrd0 hrs20 heps hsig2 hd hu
    hcoeffEval (accumPrefixVec_zero step)
    (fun m => by
      rw [accumPrefixVec_succ]
      exact ⟨Or.inr (Or.inr (Or.inr rfl)), Or.inr (Or.inr (Or.inr rfl)), Or.inr (Or.inr (Or.inr rfl))⟩)
    hfin'
  rw [hlast] at hres
  exact hres

end AtomsLean.LJFloatError

end