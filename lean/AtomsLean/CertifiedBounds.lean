module

public import AtomsLean.LJFloatError
public import AtomsLean.ForceField.EwaldBounds
public import FloatLib.Numerics.Enclosure.Interval.Elementary
public import FloatLib.Numerics.Enclosure.Interval.ElementaryProof
public import FloatLib.Numerics.Enclosure.Constants.Proof
public import FloatLib.Numerics.Enclosure.Elementary.BinaryGridRuntime
public import FloatLib.Numerics.Enclosure.Elementary.BinaryGridProof
public import FloatLib.Floats.Formats.BinaryInterchange.Algebraic.Rounding.DirectedEnclosure
public import FloatLib.Floats.Formats.BinaryInterchange.Algebraic.Rounding.DirectedEnclosureProof
public import FloatLib.Floats.Formats.BinaryInterchange.Algebraic.Rounding.DirectedProof
public import FloatLib.Floats.Formats.BinaryInterchange.Dyadic.Decode
public import FloatLib.Floats.Formats.BinaryInterchange.Model.RealSemantics
public import FloatLib.Floats.Formats.BinaryInterchange.Model.ERealSemantics
import Mathlib.Tactic.GCongr
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.CertifiedBounds

open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Numerics

/-! ### 1. Directed Binary64 Upward Rounding Bridge -/

/-- Round an exact rational `q : ℚ` upward (`+∞` direction) to IEEE-754 `binary64`. -/
def roundRatUp64 (q : ℚ) : Model FloatFormat.binary64 :=
  Model.AlgebraicRounding.roundRat FloatFormat.binary64 .up q

/-- Any finite `binary64` upward-rounded rational is at least `q` over `ℝ`. -/
theorem roundRat_binary64_up_ge (q : ℚ)
    (hfin : Model.isFinite (roundRatUp64 q) = true) :
    (q : ℝ) ≤ Model.toReal (roundRatUp64 q) := by
  by_cases hq0 : q = 0
  · subst hq0
    unfold roundRatUp64
    rw [Model.AlgebraicRounding.roundRat_eq_roundReal, Rat.cast_zero, Model.roundReal_zero]
    simp
  · have hqr : (q : ℝ) ≠ 0 := Rat.cast_ne_zero.mpr hq0
    have hrounds := Model.roundReal_roundsTo (fmt := FloatFormat.binary64) .up hqr
    rw [← Model.AlgebraicRounding.roundRat_eq_roundReal] at hrounds
    have hEreal := Model.RoundsTo.le_toEReal_up FloatFormat.isIEEE_binary64 hrounds
    change ((q : ℝ) : EReal) ≤ Model.toEReal (roundRatUp64 q) at hEreal
    rw [Model.toEReal_eq_coe_toReal_of_isFinite _ hfin, EReal.coe_le_coe_iff] at hEreal
    exact hEreal

/-- Round an exact rational `q : ℚ` downward (`-∞` direction) to IEEE-754 `binary64`. -/
def roundRatDown64 (q : ℚ) : Model FloatFormat.binary64 :=
  Model.AlgebraicRounding.roundRat FloatFormat.binary64 .down q

/-! ### 2. Certified Executable LJ Force Error-Bound Evaluators -/

/-- Certified rational upper bound on `√3` via integer square-root enclosure (`≤ 2^-prec` slack). -/
def sqrt3Upper (prec : Nat := 68) : ℚ :=
  (Interval.sqrtPointBounds 3 prec).hi

theorem sqrt3Upper_ge (prec : Nat) : Real.sqrt 3 ≤ (sqrt3Upper prec : ℝ) := by
  have h := Interval.containsReal_sqrtPointBounds 3 prec (by norm_num)
  rw [Interval.containsReal_some_iff] at h
  simpa [sqrt3Upper] using h.2

/-- Exact-rational executable evaluator for the single-pair LJ Euclidean force error bound. -/
def ljForceErrorBoundCert
    (rMin rMax σ ε u η r_d r_s2 : ℚ) (prec : Nat := 68) : ℚ :=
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
  rF * prefNormMax * tMax + (1 + u) * (1 + r_d) * aCoeffNorm + sqrt3Upper prec * η

/-- Soundness of `ljForceErrorBoundCert` relative to `LJFloatError.ljForceErrorBound`. -/
theorem ljForceErrorBoundCert_ge
    (rMin rMax σ ε u η r_d r_s2 : ℚ) (hη : 0 ≤ η) (prec : Nat := 68) :
    LJFloatError.ljForceErrorBound
        (rMin : ℝ) (rMax : ℝ) (σ : ℝ) (ε : ℝ) (u : ℝ) (η : ℝ) (r_d : ℝ) (r_s2 : ℝ) ≤
      (ljForceErrorBoundCert rMin rMax σ ε u η r_d r_s2 prec : ℝ) := by
  unfold LJFloatError.ljForceErrorBound ljForceErrorBoundCert
  dsimp only
  have hsqrt : Real.sqrt 3 * (η : ℝ) ≤ (sqrt3Upper prec : ℝ) * (η : ℝ) :=
    mul_le_mul_of_nonneg_right (sqrt3Upper_ge prec) (by exact_mod_cast hη)
  push_cast
  exact add_le_add le_rfl hsqrt

/-- Round a rational number upward onto the binary grid `2^-prec` (`q ≤ ceilDyadic q prec`). -/
def ceilDyadic (q : ℚ) (prec : Nat := 128) : ℚ :=
  let scale : ℚ := ((2 ^ prec : Nat) : ℚ)
  ((q * scale).ceil : ℚ) / scale

private theorem ceilDyadic_ge (q : ℚ) (prec : Nat) : q ≤ ceilDyadic q prec := by
  unfold ceilDyadic
  dsimp only
  have hscale : (0 : ℚ) < ((2 ^ prec : Nat) : ℚ) := by positivity
  have hceil : q * ((2 ^ prec : Nat) : ℚ) ≤ ((q * ((2 ^ prec : Nat) : ℚ)).ceil : ℚ) :=
    Rat.le_ceil
  exact (le_div_iff₀ hscale).mpr hceil

/-- Certified `O(log n)` upper bound on `(1 + u)^n - 1` for `0 ≤ u`, keeping `O(1)` bit width. -/
def powOneAddMinusOneRat (u : ℚ) (n : Nat) (prec : Nat := 128) : ℚ :=
  match n with
  | 0 => 0
  | 1 => u
  | n + 2 =>
    let half := powOneAddMinusOneRat u ((n + 2) / 2) prec
    let sq := ceilDyadic (2 * half + half * half) prec
    if (n + 2) % 2 == 0 then
      sq
    else
      ceilDyadic (sq + u + sq * u) prec
termination_by n
decreasing_by
  exact Nat.div_lt_self (by omega) (by decide)

private theorem powOneAddMinusOneRat_spec (u : ℚ) (hu : 0 ≤ u) (n : Nat) (prec : Nat) :
    0 ≤ powOneAddMinusOneRat u n prec ∧
      (1 + (u : ℝ)) ^ n - 1 ≤ (powOneAddMinusOneRat u n prec : ℝ) := by
  match n with
  | 0 =>
    simp [powOneAddMinusOneRat]
  | 1 =>
    simp [powOneAddMinusOneRat, hu]
  | n + 2 =>
    have hkLt : (n + 2) / 2 < n + 2 := Nat.div_lt_self (by omega) (by decide)
    have ih := powOneAddMinusOneRat_spec u hu ((n + 2) / 2) prec
    set half := powOneAddMinusOneRat u ((n + 2) / 2) prec
    set sq := ceilDyadic (2 * half + half * half) prec
    have hhalfNN : 0 ≤ half := ih.1
    have h1uNNR : (0 : ℝ) ≤ 1 + (u : ℝ) := by exact_mod_cast (by linarith : (0 : ℚ) ≤ 1 + u)
    have hpowHalf : (1 + (u : ℝ)) ^ ((n + 2) / 2) ≤ 1 + (half : ℝ) := by linarith [ih.2]
    have hsqRaw : 2 * half + half * half ≤ sq := ceilDyadic_ge _ prec
    have hsqNN : 0 ≤ sq := le_trans (by positivity) hsqRaw
    have hsqLe : (1 + (u : ℝ)) ^ (2 * ((n + 2) / 2)) ≤ 1 + (sq : ℝ) := by
      have hsqPow : (1 + (u : ℝ)) ^ (2 * ((n + 2) / 2)) =
          ((1 + (u : ℝ)) ^ ((n + 2) / 2)) ^ 2 := by rw [mul_comm, pow_mul]
      have h1 : ((1 + (u : ℝ)) ^ ((n + 2) / 2)) ^ 2 ≤ (1 + (half : ℝ)) ^ 2 :=
        pow_le_pow_left₀ (by positivity) hpowHalf 2
      have hsqRawR : 2 * (half : ℝ) + (half : ℝ) * (half : ℝ) ≤ (sq : ℝ) := by
        exact_mod_cast hsqRaw
      nlinarith [hsqPow, h1, hsqRawR]
    rw [powOneAddMinusOneRat]
    split_ifs with hev
    · have hmod : (n + 2) % 2 = 0 := beq_iff_eq.mp hev
      have hdiv : 2 * ((n + 2) / 2) = n + 2 := by omega
      refine ⟨hsqNN, ?_⟩
      change (1 + (u : ℝ)) ^ (n + 2) - 1 ≤ (sq : ℝ)
      rw [← hdiv]
      linarith
    · have hmod : (n + 2) % 2 ≠ 0 := fun h => hev (beq_iff_eq.mpr h)
      have hdiv : 2 * ((n + 2) / 2) + 1 = n + 2 := by omega
      have hoddRaw : sq + u + sq * u ≤ ceilDyadic (sq + u + sq * u) prec := ceilDyadic_ge _ prec
      have hoddNN : 0 ≤ ceilDyadic (sq + u + sq * u) prec :=
        le_trans (by positivity) hoddRaw
      refine ⟨hoddNN, ?_⟩
      change (1 + (u : ℝ)) ^ (n + 2) - 1 ≤ (ceilDyadic (sq + u + sq * u) prec : ℝ)
      have hmul : (1 + (u : ℝ)) ^ (2 * ((n + 2) / 2) + 1) ≤ (1 + (sq : ℝ)) * (1 + (u : ℝ)) := by
        rw [pow_succ]
        exact mul_le_mul_of_nonneg_right hsqLe h1uNNR
      have hoddRawR : (sq : ℝ) + (u : ℝ) + (sq : ℝ) * (u : ℝ) ≤
          (ceilDyadic (sq + u + sq * u) prec : ℝ) := by
        exact_mod_cast hoddRaw
      rw [← hdiv]
      linarith

/-- Exact-rational executable evaluator for multi-neighbor LJ force accumulation error. -/
def ljMultiForceErrorBoundCert (M : Nat) (rMin σ ε u pairBound : ℚ) : ℚ :=
  let sr2Max := (σ / rMin) ^ 2
  let sr6Max := sr2Max ^ 3
  let sr12Max := sr6Max ^ 2
  let tMax := max (2 * sr12Max) sr6Max
  let fMax := (24 * ε / rMin) * tMax
  if 0 ≤ fMax ∧ 0 ≤ pairBound then
    let pMinus1 := powOneAddMinusOneRat u (M - 1)
    pMinus1 * (M : ℚ) * fMax + (1 + pMinus1) * (M : ℚ) * pairBound
  else
    ((1 + u) ^ (M - 1) - 1) * (M : ℚ) * fMax + (1 + u) ^ (M - 1) * (M : ℚ) * pairBound

/-- Soundness of `ljMultiForceErrorBoundCert` relative to `LJFloatError.ljMultiForceErrorBound`. -/
theorem ljMultiForceErrorBoundCert_ge
    (M : Nat) (rMin σ ε u : ℚ) (hu : 0 ≤ u)
    {pairBoundReal : ℝ} {pairBoundCert : ℚ} (hp : pairBoundReal ≤ (pairBoundCert : ℝ)) :
    LJFloatError.ljMultiForceErrorBound M (rMin : ℝ) (σ : ℝ) (ε : ℝ) (u : ℝ) pairBoundReal ≤
      (ljMultiForceErrorBoundCert M rMin σ ε u pairBoundCert : ℝ) := by
  unfold LJFloatError.ljMultiForceErrorBound ljMultiForceErrorBoundCert
  dsimp only
  have h1u : (0 : ℝ) ≤ 1 + (u : ℝ) := by exact_mod_cast (by linarith : (0 : ℚ) ≤ 1 + u)
  have hpow : (0 : ℝ) ≤ (1 + (u : ℝ)) ^ (M - 1) := by positivity
  split_ifs with hnn
  · obtain ⟨hfNN, hpNN⟩ := hnn
    have hpowSpec := powOneAddMinusOneRat_spec u hu (M - 1) 128
    have hp1 : (1 + (u : ℝ)) ^ (M - 1) - 1 ≤ (powOneAddMinusOneRat u (M - 1) : ℝ) :=
      hpowSpec.2
    have hp2 : (1 + (u : ℝ)) ^ (M - 1) ≤ 1 + (powOneAddMinusOneRat u (M - 1) : ℝ) := by
      linarith
    set fMaxQ : ℚ :=
      (24 * ε / rMin) * max (2 * (((σ / rMin) ^ 2) ^ 3) ^ 2) (((σ / rMin) ^ 2) ^ 3)
    have hfNNR : (0 : ℝ) ≤ (fMaxQ : ℝ) := by exact_mod_cast hfNN
    have hfEq :
        (24 * (ε : ℝ) / (rMin : ℝ)) *
            max (2 * ((((σ : ℝ) / (rMin : ℝ)) ^ 2) ^ 3) ^ 2) ((((σ : ℝ) / (rMin : ℝ)) ^ 2) ^ 3) =
          (fMaxQ : ℝ) := by
      dsimp [fMaxQ]
      push_cast
      rfl
    have hpNNR : (0 : ℝ) ≤ (pairBoundCert : ℝ) := by exact_mod_cast hpNN
    have ht1 :
        ((1 + (u : ℝ)) ^ (M - 1) - 1) * (M : ℝ) * (fMaxQ : ℝ) ≤
          (powOneAddMinusOneRat u (M - 1) : ℝ) * (M : ℝ) * (fMaxQ : ℝ) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hp1 (Nat.cast_nonneg M)) hfNNR
    have ht2a :
        (1 + (u : ℝ)) ^ (M - 1) * (M : ℝ) * pairBoundReal ≤
          (1 + (u : ℝ)) ^ (M - 1) * (M : ℝ) * (pairBoundCert : ℝ) :=
      mul_le_mul_of_nonneg_left hp (mul_nonneg hpow (Nat.cast_nonneg M))
    have ht2b :
        (1 + (u : ℝ)) ^ (M - 1) * (M : ℝ) * (pairBoundCert : ℝ) ≤
          (1 + (powOneAddMinusOneRat u (M - 1) : ℝ)) * (M : ℝ) * (pairBoundCert : ℝ) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right hp2 (Nat.cast_nonneg M)) hpNNR
    push_cast
    rw [hfEq]
    linarith [ht1, ht2a, ht2b]
  · push_cast
    gcongr

/-- End-to-end pair LJ floating-point error certificate in `binary64`. -/
theorem ljPairForceEval_error_cert
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {eps sig2 : Model fmt} {d out : Vec3 (Model fmt)}
    {d₀ : Vec3 ℝ} {rMin rMax σ ε u η r_d r_s2 : ℚ}
    (hrMin : 0 < rMin) (hrLo : (rMin : ℝ) ≤ ‖d₀‖) (hrHi : ‖d₀‖ ≤ (rMax : ℝ))
    (hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (hrs20 : 0 ≤ r_s2)
    (huEq : Model.unitRoundoffAt fmt = (u : ℝ))
    (hηEq : Model.underflowErrorAt fmt = (η : ℝ))
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = (ε : ℝ))
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) ((σ : ℝ) ^ 2) (r_s2 : ℝ) (Model.underflowErrorAt fmt))
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x (r_d : ℝ) 0) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y (r_d : ℝ) 0) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z (r_d : ℝ) 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * (r_d : ℝ) + (r_d : ℝ) ^ 2) +
              Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / (rMin : ℝ) ^ 2 < 1)
    (heval : LJFloatError.IsLJPairForceEval fmt eps sig2 d d₀ (r_d : ℝ) out)
    (prec : Nat := 68)
    (hfin : Model.isFinite (roundRatUp64 (ljForceErrorBoundCert rMin rMax σ ε u η r_d r_s2 prec)) = true) :
    ‖LJFloatError.toRealVec out - LJFloatError.ljForceExact (ε : ℝ) (σ : ℝ) d₀‖ ≤
      Model.toReal (roundRatUp64 (ljForceErrorBoundCert rMin rMax σ ε u η r_d r_s2 prec)) := by
  have hrMinR : (0 : ℝ) < (rMin : ℝ) := by exact_mod_cast hrMin
  have hσR : (0 : ℝ) < (σ : ℝ) := by exact_mod_cast hσ
  have hεR : (0 : ℝ) < (ε : ℝ) := by exact_mod_cast hε
  have hrd0R : (0 : ℝ) ≤ (r_d : ℝ) := by exact_mod_cast hrd0
  have hrs20R : (0 : ℝ) ≤ (r_s2 : ℝ) := by exact_mod_cast hrs20
  have hηNN : 0 ≤ η := by
    have : (0 : ℝ) ≤ (η : ℝ) := by rw [← hηEq]; exact (Model.underflowErrorAt_pos fmt).le
    exact_mod_cast this
  have hreal := LJFloatError.ljPairForceEval_error hfmt h2 h24 hrMinR hrLo hrHi hσR hεR
    hrd0R hrs20R heps hsig2 hd hu heval
  rw [huEq, hηEq] at hreal
  have hcert := ljForceErrorBoundCert_ge rMin rMax σ ε u η r_d r_s2 hηNN prec
  have hround := roundRat_binary64_up_ge (ljForceErrorBoundCert rMin rMax σ ε u η r_d r_s2 prec) hfin
  exact hreal.trans (hcert.trans hround)

/-- End-to-end multi-neighbor LJ accumulation error certificate in `binary64`. -/
theorem ljTotalForceAccum_error_cert
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (h2 : Model.isFinite (2 : Model fmt) = true ∧ Model.toReal (2 : Model fmt) = 2)
    (h24 : Model.isFinite (24 : Model fmt) = true ∧ Model.toReal (24 : Model fmt) = 24)
    {M : Nat} {eps sig2 : Model fmt} {coeff : Fin M → Model fmt}
    {d : Fin M → Vec3 (Model fmt)} {acc : Fin (M + 1) → Vec3 (Model fmt)}
    {d₀ : Fin M → Vec3 ℝ} {rMin rMax σ ε u η r_d r_s2 : ℚ}
    (hrMin : 0 < rMin) (hrLo : ∀ m, (rMin : ℝ) ≤ ‖d₀ m‖) (hrHi : ∀ m, ‖d₀ m‖ ≤ (rMax : ℝ))
    (hσ : 0 < σ) (hε : 0 < ε) (hrd0 : 0 ≤ r_d) (hrs20 : 0 ≤ r_s2)
    (huEq : Model.unitRoundoffAt fmt = (u : ℝ))
    (hηEq : Model.underflowErrorAt fmt = (η : ℝ))
    (heps : Model.isFinite eps = true ∧ Model.toReal eps = (ε : ℝ))
    (hsig2 : Model.isFinite sig2 = true ∧
      MixedError (Model.toReal sig2) ((σ : ℝ) ^ 2) (r_s2 : ℝ) (Model.underflowErrorAt fmt))
    (hd : ∀ m, (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x (r_d : ℝ) 0) ∧
               (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y (r_d : ℝ) 0) ∧
               (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z (r_d : ℝ) 0))
    (hu : ((1 + Model.unitRoundoffAt fmt) ^ 2 *
            (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * (r_d : ℝ) + (r_d : ℝ) ^ 2) +
              Model.unitRoundoffAt fmt)) - 1) +
          (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) / (rMin : ℝ) ^ 2 < 1)
    (hcoeffEval : ∀ m, LJFloatError.IsLJPairCoeffEval fmt eps sig2 (d m) (d₀ m) (r_d : ℝ) (coeff m))
    (hinit : acc 0 = 0)
    (hstep : ∀ m : Fin M, LJFloatError.IsLJAccumStep fmt (coeff m) (d m) (acc m.castSucc) (acc m.succ))
    (hfin : let total := acc ⟨M, Nat.lt_succ_self M⟩
            Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧
              Model.isFinite total.z = true)
    (prec : Nat := 68)
    (hfinBound : Model.isFinite (roundRatUp64
      (ljMultiForceErrorBoundCert M rMin σ ε u
        (ljForceErrorBoundCert rMin rMax σ ε u η r_d r_s2 prec))) = true) :
    let total := acc ⟨M, Nat.lt_succ_self M⟩
    let pairCert := ljForceErrorBoundCert rMin rMax σ ε u η r_d r_s2 prec
    let multiCert := ljMultiForceErrorBoundCert M rMin σ ε u pairCert
    ‖LJFloatError.toRealVec total - ∑ m : Fin M, LJFloatError.ljForceExact (ε : ℝ) (σ : ℝ) (d₀ m)‖ ≤
      Model.toReal (roundRatUp64 multiCert) := by
  intro total pairCert multiCert
  have hrMinR : (0 : ℝ) < (rMin : ℝ) := by exact_mod_cast hrMin
  have hσR : (0 : ℝ) < (σ : ℝ) := by exact_mod_cast hσ
  have hεR : (0 : ℝ) < (ε : ℝ) := by exact_mod_cast hε
  have hrd0R : (0 : ℝ) ≤ (r_d : ℝ) := by exact_mod_cast hrd0
  have hrs20R : (0 : ℝ) ≤ (r_s2 : ℝ) := by exact_mod_cast hrs20
  have huNN : 0 ≤ u := by
    have : (0 : ℝ) ≤ (u : ℝ) := by rw [← huEq]; exact (Model.unitRoundoffAt_pos fmt).le
    exact_mod_cast this
  have hηNN : 0 ≤ η := by
    have : (0 : ℝ) ≤ (η : ℝ) := by rw [← hηEq]; exact (Model.underflowErrorAt_pos fmt).le
    exact_mod_cast this
  have hreal := LJFloatError.ljTotalForceAccum_error hfmt h2 h24 hrMinR hrLo hrHi hσR hεR
    hrd0R hrs20R heps hsig2 hd hu hcoeffEval hinit hstep hfin
  rw [huEq, hηEq] at hreal
  have hpair := ljForceErrorBoundCert_ge rMin rMax σ ε u η r_d r_s2 hηNN prec
  have hmulti := ljMultiForceErrorBoundCert_ge M rMin σ ε u huNN hpair
  have hround := roundRat_binary64_up_ge multiCert hfinBound
  exact hreal.trans (hmulti.trans hround)

/-! ### 3. Certified Rational Enclosures for Ewald Constants & Exponentials -/

/-- Certified rational enclosure of `π` via Machin's formula. -/
def piBoundsCert (deg : Nat := 14) : Interval ℚ :=
  let q := Enclosure.piQuarter deg
  ⟨4 * q.lo, 4 * q.hi⟩

theorem piBoundsCert_contains (deg : Nat) :
    (piBoundsCert deg).ContainsReal some Real.pi := by
  rw [Interval.containsReal_some_iff]
  obtain ⟨hlo, hhi, _⟩ := Enclosure.piQuarter_bounds deg
  simp only [piBoundsCert, Rat.cast_mul, Rat.cast_ofNat]
  constructor <;> linarith

theorem piBoundsCert_lo_gt (deg : Nat) : (8 / 3 : ℚ) < (piBoundsCert deg).lo := by
  have h := Enclosure.two_thirds_lt_piQuarter_lo deg
  dsimp [piBoundsCert]
  linarith

theorem piBoundsCert_lo_pos (deg : Nat) : 0 < (piBoundsCert deg).lo := by
  have h := piBoundsCert_lo_gt deg
  linarith

/-- Certified rational enclosure of `√π` via `sqrtPointBounds`. -/
def sqrtPiBoundsCert (deg : Nat := 14) (prec : Nat := 68) : Interval ℚ :=
  ⟨(Interval.sqrtPointBounds (piBoundsCert deg).lo prec).lo,
   (Interval.sqrtPointBounds (piBoundsCert deg).hi prec).hi⟩

theorem sqrtPiBoundsCert_contains (deg prec : Nat) :
    (sqrtPiBoundsCert deg prec).ContainsReal some (Real.sqrt Real.pi) := by
  rw [Interval.containsReal_some_iff]
  have hpi := piBoundsCert_contains deg
  rw [Interval.containsReal_some_iff] at hpi
  have hloNN : 0 ≤ (piBoundsCert deg).lo := (piBoundsCert_lo_pos deg).le
  have hhiNN : 0 ≤ (piBoundsCert deg).hi := hloNN.trans (by exact_mod_cast hpi.1.trans hpi.2)
  have hsLo := Interval.containsReal_sqrtPointBounds (piBoundsCert deg).lo prec hloNN
  have hsHi := Interval.containsReal_sqrtPointBounds (piBoundsCert deg).hi prec hhiNN
  rw [Interval.containsReal_some_iff] at hsLo hsHi
  have hmono1 : Real.sqrt ((piBoundsCert deg).lo : ℝ) ≤ Real.sqrt Real.pi :=
    Real.sqrt_le_sqrt hpi.1
  have hmono2 : Real.sqrt Real.pi ≤ Real.sqrt ((piBoundsCert deg).hi : ℝ) :=
    Real.sqrt_le_sqrt hpi.2
  exact ⟨hsLo.1.trans hmono1, hmono2.trans hsHi.2⟩

theorem sqrtPiBoundsCert_lo_pos (deg prec : Nat) : 0 < (sqrtPiBoundsCert deg prec).lo := by
  have hloNN : 0 ≤ (piBoundsCert deg).lo := (piBoundsCert_lo_pos deg).le
  have hsLo := Interval.containsReal_sqrtPointBounds (piBoundsCert deg).lo prec hloNN
  rw [Interval.containsReal_some_iff] at hsLo
  have hw := Interval.sqrtPointBounds_width_le (piBoundsCert deg).lo prec
  have hwR : ((Interval.sqrtPointBounds (piBoundsCert deg).lo prec).hi : ℝ) -
      ((Interval.sqrtPointBounds (piBoundsCert deg).lo prec).lo : ℝ) ≤ 1 := by
    have hpow : (1 : ℚ) ≤ (2 : ℚ) ^ prec := one_le_pow₀ (by norm_num)
    have h1 : (1 : ℚ) / (2 : ℚ) ^ prec ≤ 1 := div_le_one_of_le₀ hpow (by positivity)
    exact_mod_cast hw.trans h1
  have h83 : ((8 / 3 : ℚ) : ℝ) < ((piBoundsCert deg).lo : ℝ) := by
    exact_mod_cast piBoundsCert_lo_gt deg
  have hsqrtGt1 : (1 : ℝ) < Real.sqrt ((piBoundsCert deg).lo : ℝ) := by
    refine Real.lt_sqrt_of_sq_lt ?_
    norm_num at h83 ⊢
    linarith
  have hloR : (0 : ℝ) < ((sqrtPiBoundsCert deg prec).lo : ℝ) := by
    change (0 : ℝ) < ((Interval.sqrtPointBounds (piBoundsCert deg).lo prec).lo : ℝ)
    linarith [hsLo.2, hwR, hsqrtGt1]
  exact_mod_cast hloR

/-- Certified rational upper bound on `exp(-b)` for `b ≥ 0`.
Uses `BinaryGrid.exp` with precision scaled to `b` for `b ≤ 1200`, and `min (exp(-1200)) (100! / b^100)`
for `b > 1200` so extreme arguments remain `O(1)`. -/
def expNegUpperCert (b : ℚ) (deg : Nat := 22) (prec : Nat := 80) : ℚ :=
  if b ≤ 1200 then
    let workingPrec := prec + min 1800 (3 * Int.toNat ⌈b⌉ / 2)
    (Enclosure.BinaryGrid.exp (-b) deg workingPrec).hi
  else
    min (Enclosure.BinaryGrid.exp (-1200) deg (prec + 1800)).hi
      ((Nat.factorial 100 : ℚ) / b ^ 100)

theorem expNegUpperCert_ge (b : ℚ) (_hb : 0 ≤ b) (deg prec : Nat) :
    Real.exp (-(b : ℝ)) ≤ (expNegUpperCert b deg prec : ℝ) := by
  unfold expNegUpperCert
  split_ifs with hle
  · have h := (Enclosure.BinaryGrid.contains_exp (-b) deg (prec + min 1800 (3 * Int.toNat ⌈b⌉ / 2))).2
    simpa only [Rat.cast_neg] using h
  · have hbGt : (1200 : ℚ) < b := not_le.mp hle
    have hbPos : (0 : ℝ) < (b : ℝ) := by exact_mod_cast (by linarith : (0 : ℚ) < b)
    have h1200 : Real.exp (-(b : ℝ)) ≤
        ((Enclosure.BinaryGrid.exp (-1200) deg (prec + 1800)).hi : ℝ) := by
      have hexpMono : Real.exp (-(b : ℝ)) ≤ Real.exp (-((1200 : ℚ) : ℝ)) := by
        apply Real.exp_le_exp.2
        have : (1200 : ℝ) ≤ (b : ℝ) := by exact_mod_cast hbGt.le
        push_cast
        linarith
      have hgrid := (Enclosure.BinaryGrid.contains_exp (-1200) deg (prec + 1800)).2
      rw [Rat.cast_neg] at hgrid
      exact hexpMono.trans hgrid
    have htail : Real.exp (-(b : ℝ)) ≤ (((Nat.factorial 100 : ℚ) / b ^ 100 : ℚ) : ℝ) := by
      have hsum := Real.sum_le_exp_of_nonneg hbPos.le 101
      have hterm : (b : ℝ) ^ 100 / (Nat.factorial 100 : ℝ) ≤
          ∑ i ∈ Finset.range 101, (b : ℝ) ^ i / (i.factorial : ℝ) :=
        Finset.single_le_sum (f := fun i : Nat => (b : ℝ) ^ i / (i.factorial : ℝ))
          (fun i _ => by positivity) (Finset.mem_range.mpr (show 100 < 101 by decide))
      have hbd : (b : ℝ) ^ 100 / (Nat.factorial 100 : ℝ) ≤ Real.exp (b : ℝ) := hterm.trans hsum
      have hfacPos : (0 : ℝ) < (Nat.factorial 100 : ℝ) := by positivity
      have hinv := one_div_le_one_div_of_le (by positivity : 0 < (b : ℝ) ^ 100 / (Nat.factorial 100 : ℝ)) hbd
      rw [Real.exp_neg, ← one_div]
      refine hinv.trans_eq ?_
      push_cast
      field_simp [hfacPos.ne', hbPos.ne']
    rw [Rat.cast_min]
    exact le_min h1200 htail

theorem expNegUpperCert_pos (b : ℚ) (hb : 0 ≤ b) (deg prec : Nat) :
    0 < expNegUpperCert b deg prec := by
  have h : (0 : ℝ) < (expNegUpperCert b deg prec : ℝ) :=
    (Real.exp_pos _).trans_le (expNegUpperCert_ge b hb deg prec)
  exact_mod_cast h

/-! ### 4. Certified Ewald Real-Space & Reciprocal-Space Bound Evaluators -/

/-- Certified rational upper bound on `EwaldBounds.latticeTail1D b`. -/
def latticeTail1DCert (b : ℚ) (deg prec : Nat) : ℚ :=
  2 * expNegUpperCert b deg prec * (1 + 1 / (2 * b))

theorem latticeTail1DCert_ge (b : ℚ) (hb : 0 < b) (deg prec : Nat) :
    ForceField.EwaldBounds.latticeTail1D (b : ℝ) ≤ (latticeTail1DCert b deg prec : ℝ) := by
  unfold ForceField.EwaldBounds.latticeTail1D latticeTail1DCert
  have hexp := expNegUpperCert_ge b hb.le deg prec
  have hbR : (0 : ℝ) < (b : ℝ) := by exact_mod_cast hb
  push_cast
  gcongr

theorem latticeTail1DCert_nonneg (b : ℚ) (hb : 0 < b) (deg prec : Nat) :
    0 ≤ latticeTail1DCert b deg prec := by
  have he := (expNegUpperCert_pos b hb.le deg prec).le
  unfold latticeTail1DCert
  positivity

/-- Certified rational upper bound on `EwaldBounds.realM0Bound`. -/
def realM0BoundCert (ke alpha rc q1 q2 sqrtPiLo : ℚ) (deg prec : Nat) : ℚ :=
  ke * ((q1 ^ 2 - q2) / 2) *
    (expNegUpperCert ((alpha * rc) ^ 2) deg prec / (sqrtPiLo * alpha * rc ^ 2))

/-- Cast a rational simulation box to `PBC.Box ℝ`. -/
def boxToReal (box : PBC.Box ℚ) : PBC.Box ℝ :=
  ⟨box.lx, box.ly, box.lz⟩

/-- Certified rational upper bound on `EwaldBounds.realFullBound`. -/
def realFullBoundCert (box : PBC.Box ℚ) (ke alpha rc q1 q2 : ℚ)
    (degPi : Nat := 14) (degExp : Nat := 22) (prec : Nat := 80) : ℚ :=
  let sqrtPiLo := (sqrtPiBoundsCert degPi prec).lo
  let bx := (alpha * box.lx / 2) ^ 2
  let by_ := (alpha * box.ly / 2) ^ 2
  let bz := (alpha * box.lz / 2) ^ 2
  let tx := latticeTail1DCert bx degExp prec
  let ty := latticeTail1DCert by_ degExp prec
  let tz := latticeTail1DCert bz degExp prec
  let latProd := tx + ty + tz + tx * ty + tx * tz + ty * tz + tx * ty * tz
  realM0BoundCert ke alpha rc q1 q2 sqrtPiLo degExp prec +
    ke * (q1 ^ 2 / 2) * (latProd / (sqrtPiLo * alpha * rc ^ 2))

theorem realFullBoundCert_ge (box : PBC.Box ℚ) (ke alpha rc q1 q2 : ℚ)
    (hbox : (boxToReal box).pos) (hke : 0 ≤ ke) (halpha : 0 < alpha) (hrc : 0 < rc)
    (hq2 : q2 ≤ q1 ^ 2) (degPi degExp prec : Nat) :
    ForceField.EwaldBounds.realFullBound
        (boxToReal box) (ke : ℝ) (alpha : ℝ) (rc : ℝ) (q1 : ℝ) (q2 : ℝ) ≤
      (realFullBoundCert box ke alpha rc q1 q2 degPi degExp prec : ℝ) := by
  have hxL : (0 : ℚ) < box.lx := by exact_mod_cast (by simpa [boxToReal] using hbox.1 : (0 : ℝ) < (box.lx : ℝ))
  have hyL : (0 : ℚ) < box.ly := by exact_mod_cast (by simpa [boxToReal] using hbox.2.1 : (0 : ℝ) < (box.ly : ℝ))
  have hzL : (0 : ℚ) < box.lz := by exact_mod_cast (by simpa [boxToReal] using hbox.2.2 : (0 : ℝ) < (box.lz : ℝ))
  have hsqrtPi := sqrtPiBoundsCert_contains degPi prec
  rw [Interval.containsReal_some_iff] at hsqrtPi
  have hsqrtPiLo : 0 < (sqrtPiBoundsCert degPi prec).lo := sqrtPiBoundsCert_lo_pos degPi prec
  have harPos : 0 ≤ (alpha * rc) ^ 2 := sq_nonneg _
  have hbxPos : 0 < (alpha * box.lx / 2) ^ 2 := by positivity
  have hbyPos : 0 < (alpha * box.ly / 2) ^ 2 := by positivity
  have hbzPos : 0 < (alpha * box.lz / 2) ^ 2 := by positivity
  have hexpAr := expNegUpperCert_ge ((alpha * rc) ^ 2) harPos degExp prec
  have htx := latticeTail1DCert_ge ((alpha * box.lx / 2) ^ 2) hbxPos degExp prec
  have hty := latticeTail1DCert_ge ((alpha * box.ly / 2) ^ 2) hbyPos degExp prec
  have htz := latticeTail1DCert_ge ((alpha * box.lz / 2) ^ 2) hbzPos degExp prec
  have htxNN : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha * box.lx / 2) ^ 2 : ℚ) : ℝ) := by
    unfold ForceField.EwaldBounds.latticeTail1D; positivity
  have htyNN : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha * box.ly / 2) ^ 2 : ℚ) : ℝ) := by
    unfold ForceField.EwaldBounds.latticeTail1D; positivity
  have htzNN : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha * box.lz / 2) ^ 2 : ℚ) : ℝ) := by
    unfold ForceField.EwaldBounds.latticeTail1D; positivity
  have htxCertNN : (0 : ℝ) ≤ (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) := by
    exact_mod_cast latticeTail1DCert_nonneg ((alpha * box.lx / 2) ^ 2) hbxPos degExp prec
  have htyCertNN : (0 : ℝ) ≤ (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) := by
    exact_mod_cast latticeTail1DCert_nonneg ((alpha * box.ly / 2) ^ 2) hbyPos degExp prec
  have htzCertNN : (0 : ℝ) ≤ (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) := by
    exact_mod_cast latticeTail1DCert_nonneg ((alpha * box.lz / 2) ^ 2) hbzPos degExp prec
  unfold ForceField.EwaldBounds.realFullBound ForceField.EwaldBounds.realM0Bound
    realFullBoundCert realM0BoundCert
  dsimp only [boxToReal]
  push_cast
  have hkeR : (0 : ℝ) ≤ (ke : ℝ) := by exact_mod_cast hke
  have halphaR : (0 : ℝ) < (alpha : ℝ) := by exact_mod_cast halpha
  have hrcR : (0 : ℝ) < (rc : ℝ) := by exact_mod_cast hrc
  have hqdiff : (0 : ℝ) ≤ ((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2 := by
    have : (0 : ℚ) ≤ (q1 ^ 2 - q2) / 2 := by linarith
    exact_mod_cast this
  have hsqrtLoR : (0 : ℝ) < ((sqrtPiBoundsCert degPi prec).lo : ℝ) := by exact_mod_cast hsqrtPiLo
  have hdenLe : ((sqrtPiBoundsCert degPi prec).lo : ℝ) * (alpha : ℝ) * (rc : ℝ) ^ 2 ≤
      Real.sqrt Real.pi * (alpha : ℝ) * (rc : ℝ) ^ 2 := by
    gcongr
    exact hsqrtPi.1
  have hdenPos : 0 < ((sqrtPiBoundsCert degPi prec).lo : ℝ) * (alpha : ℝ) * (rc : ℝ) ^ 2 := by
    positivity
  have hm0Le :
      (ke : ℝ) * (((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2) *
          (Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) /
            (Real.sqrt Real.pi * (alpha : ℝ) * (rc : ℝ) ^ 2)) ≤
        (ke : ℝ) * (((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2) *
          ((expNegUpperCert ((alpha * rc) ^ 2) degExp prec : ℝ) /
            (((sqrtPiBoundsCert degPi prec).lo : ℝ) * (alpha : ℝ) * (rc : ℝ) ^ 2)) := by
    have hexpR : Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) ≤
        (expNegUpperCert ((alpha * rc) ^ 2) degExp prec : ℝ) := by
      simpa [Rat.cast_pow, Rat.cast_mul] using hexpAr
    have hexpNN : 0 ≤ (expNegUpperCert ((alpha * rc) ^ 2) degExp prec : ℝ) := by
      exact_mod_cast (expNegUpperCert_pos ((alpha * rc) ^ 2) harPos degExp prec).le
    have hdiv : Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) /
          (Real.sqrt Real.pi * (alpha : ℝ) * (rc : ℝ) ^ 2) ≤
        (expNegUpperCert ((alpha * rc) ^ 2) degExp prec : ℝ) /
          (((sqrtPiBoundsCert degPi prec).lo : ℝ) * (alpha : ℝ) * (rc : ℝ) ^ 2) :=
      div_le_div₀ hexpNN hexpR hdenPos hdenLe
    exact mul_le_mul_of_nonneg_left hdiv (mul_nonneg hkeR hqdiff)
  have hbxEq : ((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2 = (((alpha * box.lx / 2) ^ 2 : ℚ) : ℝ) := by
    push_cast; ring
  have hbyEq : ((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2 = (((alpha * box.ly / 2) ^ 2 : ℚ) : ℝ) := by
    push_cast; ring
  have hbzEq : ((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2 = (((alpha * box.lz / 2) ^ 2 : ℚ) : ℝ) := by
    push_cast; ring
  have htx' : ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2) ≤
      (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) := by
    rw [hbxEq]; exact htx
  have hty' : ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2) ≤
      (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) := by
    rw [hbyEq]; exact hty
  have htz' : ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2) ≤
      (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) := by
    rw [hbzEq]; exact htz
  have htxNN' : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2) := by
    rw [hbxEq]; exact htxNN
  have htyNN' : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2) := by
    rw [hbyEq]; exact htyNN
  have htzNN' : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2) := by
    rw [hbzEq]; exact htzNN
  have hlatEq :
      (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2)) - 1 =
        ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2) +
          ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2) +
          ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2) +
          ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2) *
            ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2) +
          ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2) *
            ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2) +
          ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2) *
            ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2) +
          ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2) *
            ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2) *
            ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2) := by
    ring
  have hlatLe :
      (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2)) - 1 ≤
        (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) +
          (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
          (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
          (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
            (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
          (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
            (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
          (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
            (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
          (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
            (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
            (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) := by
    rw [hlatEq]
    have hxy := mul_le_mul htx' hty' htyNN' htxCertNN
    have hxz := mul_le_mul htx' htz' htzNN' htxCertNN
    have hyz := mul_le_mul hty' htz' htzNN' htyCertNN
    have hxyz := mul_le_mul hxy htz' htzNN' (mul_nonneg htxCertNN htyCertNN)
    linarith [htx', hty', htz', hxy, hxz, hyz, hxyz]
  have hlatCertNN : 0 ≤
      (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) := by
    positivity
  have hlatDiv :
      ((1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2)) - 1) /
        (Real.sqrt Real.pi * (alpha : ℝ) * (rc : ℝ) ^ 2) ≤
      ((latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
        (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
          (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ)) /
        (((sqrtPiBoundsCert degPi prec).lo : ℝ) * (alpha : ℝ) * (rc : ℝ) ^ 2) :=
    div_le_div₀ hlatCertNN hlatLe hdenPos hdenLe
  have hlatTerm :
      (ke : ℝ) * ((q1 : ℝ) ^ 2 / 2) *
          (((1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lx : ℝ) / 2) ^ 2)) *
              (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.ly : ℝ) / 2) ^ 2)) *
              (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (box.lz : ℝ) / 2) ^ 2)) - 1) /
            (Real.sqrt Real.pi * (alpha : ℝ) * (rc : ℝ) ^ 2)) ≤
        (ke : ℝ) * ((q1 : ℝ) ^ 2 / 2) *
          (((latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) +
            (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
            (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
            (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
              (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) +
            (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
              (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
            (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
              (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ) +
            (latticeTail1DCert ((alpha * box.lx / 2) ^ 2) degExp prec : ℝ) *
              (latticeTail1DCert ((alpha * box.ly / 2) ^ 2) degExp prec : ℝ) *
              (latticeTail1DCert ((alpha * box.lz / 2) ^ 2) degExp prec : ℝ)) /
            (((sqrtPiBoundsCert degPi prec).lo : ℝ) * (alpha : ℝ) * (rc : ℝ) ^ 2)) :=
    mul_le_mul_of_nonneg_left hlatDiv (by positivity)
  linarith [hm0Le, hlatTerm]

/-- Certified rational upper bound on `EwaldBounds.gaussSum1D`. -/
def gaussSum1DCert (cLo piHi : ℚ) (prec : Nat := 80) : ℚ :=
  1 + (Interval.sqrtPointBounds (piHi / cLo) prec).hi

theorem gaussSum1DCert_ge {c : ℝ} {cLo piHi : ℚ}
    (hcLo : 0 < cLo) (hc : (cLo : ℝ) ≤ c) (hpi : Real.pi ≤ (piHi : ℝ)) (prec : Nat) :
    ForceField.EwaldBounds.gaussSum1D c ≤ (gaussSum1DCert cLo piHi prec : ℝ) := by
  have hcLoR : (0 : ℝ) < (cLo : ℝ) := by exact_mod_cast hcLo
  have hpiNN : (0 : ℚ) ≤ piHi := by
    have : (0 : ℝ) ≤ (piHi : ℝ) := Real.pi_pos.le.trans hpi
    exact_mod_cast this
  have hpiNNR : (0 : ℝ) ≤ (piHi : ℝ) := by exact_mod_cast hpiNN
  have hdiv : Real.pi / c ≤ ((piHi / cLo : ℚ) : ℝ) := by
    push_cast
    exact div_le_div₀ hpiNNR hpi hcLoR hc
  have hsqrt := Interval.containsReal_sqrtPointBounds (piHi / cLo) prec (div_nonneg hpiNN hcLo.le)
  rw [Interval.containsReal_some_iff] at hsqrt
  have hmono : Real.sqrt (Real.pi / c) ≤ Real.sqrt ((piHi / cLo : ℚ) : ℝ) :=
    Real.sqrt_le_sqrt hdiv
  unfold ForceField.EwaldBounds.gaussSum1D gaussSum1DCert
  push_cast
  linarith [hmono, hsqrt.2]

theorem gaussSum1DCert_nonneg {cLo piHi : ℚ} (hcLo : 0 < cLo) (hpi : 0 ≤ piHi) (prec : Nat) :
    0 ≤ gaussSum1DCert cLo piHi prec := by
  have h := Interval.containsReal_sqrtPointBounds (piHi / cLo) prec (div_nonneg hpi hcLo.le)
  rw [Interval.containsReal_some_iff] at h
  have hs : (0 : ℝ) ≤ ((Interval.sqrtPointBounds (piHi / cLo) prec).hi : ℝ) :=
    (Real.sqrt_nonneg _).trans h.2
  have hsQ : 0 ≤ (Interval.sqrtPointBounds (piHi / cLo) prec).hi := by exact_mod_cast hs
  unfold gaussSum1DCert
  linarith

/-- Certified rational upper bound on `EwaldBounds.recipSlabOf`. -/
def recipSlabCert (ke vol q1 la caLo otherProdHi piLo piHi : ℚ) (k : Nat)
    (degExp : Nat := 22) (prec : Nat := 80) : ℚ :=
  let kp1 : ℚ := (k + 1 : ℚ)
  let gtHi := 2 * expNegUpperCert (caLo * kp1 ^ 2) degExp prec * (1 + 1 / (2 * caLo * kp1))
  let kMin := 2 * piLo * kp1 / la
  ke * (2 * piHi / vol) * q1 ^ 2 * (gtHi * otherProdHi / kMin ^ 2)

theorem recipSlabCert_ge {ca otherProd : ℝ} {ke vol q1 la caLo otherProdHi piLo piHi : ℚ}
    (k : Nat)
    (hke : 0 ≤ ke) (hvol : 0 < vol) (hla : 0 < la)
    (hcaLo : 0 < caLo) (hca : (caLo : ℝ) ≤ ca)
    (hotherNN : 0 ≤ otherProd) (hother : otherProd ≤ (otherProdHi : ℝ))
    (hpiLo : 0 < piLo) (hpi : (piLo : ℝ) ≤ Real.pi ∧ Real.pi ≤ (piHi : ℝ))
    (degExp prec : Nat) :
    ForceField.EwaldBounds.recipSlabOf (ke : ℝ) (vol : ℝ) (q1 : ℝ) (la : ℝ) ca otherProd k ≤
      (recipSlabCert ke vol q1 la caLo otherProdHi piLo piHi k degExp prec : ℝ) := by
  have hcaLoR : (0 : ℝ) < (caLo : ℝ) := by exact_mod_cast hcaLo
  have hcaR : 0 < ca := hcaLoR.trans_le hca
  have hpiLoR : (0 : ℝ) < (piLo : ℝ) := by exact_mod_cast hpiLo
  have hlaR : (0 : ℝ) < (la : ℝ) := by exact_mod_cast hla
  have hvolR : (0 : ℝ) < (vol : ℝ) := by exact_mod_cast hvol
  have hkeR : (0 : ℝ) ≤ (ke : ℝ) := by exact_mod_cast hke
  have hkp1Pos : (0 : ℝ) < ((k + 1 : Nat) : ℝ) := by positivity
  have hkp1PosQ : (0 : ℝ) < ((k + 1 : ℚ) : ℝ) := by push_cast; positivity
  have hotherHiNN : (0 : ℝ) ≤ (otherProdHi : ℝ) := hotherNN.trans hother
  have hargNN : 0 ≤ caLo * ((k + 1 : ℚ) ^ 2) := by positivity
  have hexpNN : (0 : ℝ) ≤ (expNegUpperCert (caLo * (k + 1 : ℚ) ^ 2) degExp prec : ℝ) := by
    exact_mod_cast (expNegUpperCert_pos (caLo * (k + 1 : ℚ) ^ 2) hargNN degExp prec).le
  have hexpGt :
      Real.exp (-ca * ((k + 1 : Nat) : ℝ) ^ 2) ≤
        (expNegUpperCert (caLo * (k + 1 : ℚ) ^ 2) degExp prec : ℝ) := by
    have hmono : Real.exp (-ca * ((k + 1 : Nat) : ℝ) ^ 2) ≤
        Real.exp (-((caLo * (k + 1 : ℚ) ^ 2 : ℚ) : ℝ)) := by
      apply Real.exp_le_exp.2
      push_cast
      nlinarith [sq_nonneg ((k : ℝ) + 1)]
    exact hmono.trans (expNegUpperCert_ge (caLo * (k + 1 : ℚ) ^ 2) hargNN degExp prec)
  have hgtLe :
      ForceField.EwaldBounds.gaussTail1D ca k ≤
        2 * (expNegUpperCert (caLo * (k + 1 : ℚ) ^ 2) degExp prec : ℝ) *
          (1 + 1 / (2 * (caLo : ℝ) * ((k + 1 : Nat) : ℝ))) := by
    unfold ForceField.EwaldBounds.gaussTail1D
    have h1 : 2 * Real.exp (-ca * ((k + 1 : Nat) : ℝ) ^ 2) ≤
        2 * (expNegUpperCert (caLo * (k + 1 : ℚ) ^ 2) degExp prec : ℝ) := by linarith
    have h2 : 1 + 1 / (2 * ca * ((k + 1 : Nat) : ℝ)) ≤
        1 + 1 / (2 * (caLo : ℝ) * ((k + 1 : Nat) : ℝ)) := by gcongr
    exact mul_le_mul h1 h2 (by positivity) (by positivity)
  have hgtNN : 0 ≤ ForceField.EwaldBounds.gaussTail1D ca k := by
    unfold ForceField.EwaldBounds.gaussTail1D; positivity
  have hgtHiNN :
      0 ≤ 2 * (expNegUpperCert (caLo * (k + 1 : ℚ) ^ 2) degExp prec : ℝ) *
        (1 + 1 / (2 * (caLo : ℝ) * ((k + 1 : Nat) : ℝ))) := by positivity
  have hkMinLe :
      2 * (piLo : ℝ) * ((k + 1 : Nat) : ℝ) / (la : ℝ) ≤
        2 * Real.pi * ((k + 1 : Nat) : ℝ) / (la : ℝ) := by
    gcongr; exact hpi.1
  have hkMinPos : (0 : ℝ) < 2 * (piLo : ℝ) * ((k + 1 : Nat) : ℝ) / (la : ℝ) := by positivity
  have hkMinSqLe :
      (2 * (piLo : ℝ) * ((k + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2 ≤
        (2 * Real.pi * ((k + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2 :=
    sq_le_sq' (by linarith) hkMinLe
  unfold ForceField.EwaldBounds.recipSlabOf recipSlabCert
  dsimp only
  push_cast
  have hdiv :
      ForceField.EwaldBounds.gaussTail1D ca k * otherProd /
          (2 * Real.pi * ((k + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2 ≤
        (2 * (expNegUpperCert (caLo * (k + 1 : ℚ) ^ 2) degExp prec : ℝ) *
            (1 + 1 / (2 * (caLo : ℝ) * ((k + 1 : Nat) : ℝ)))) *
          (otherProdHi : ℝ) / (2 * (piLo : ℝ) * ((k + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2 := by
    exact div_le_div₀ (mul_nonneg hgtHiNN hotherHiNN)
      (mul_le_mul hgtLe hother hotherNN hgtHiNN) (sq_pos_of_pos hkMinPos) hkMinSqLe
  have hprefLe :
      (ke : ℝ) * (2 * Real.pi / (vol : ℝ)) * (q1 : ℝ) ^ 2 ≤
        (ke : ℝ) * (2 * (piHi : ℝ) / (vol : ℝ)) * (q1 : ℝ) ^ 2 := by
    have hpiHi := hpi.2
    gcongr
  have hprefNN : 0 ≤ (ke : ℝ) * (2 * Real.pi / (vol : ℝ)) * (q1 : ℝ) ^ 2 := by positivity
  have hdivNN : 0 ≤
      ForceField.EwaldBounds.gaussTail1D ca k * otherProd /
        (2 * Real.pi * ((k + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2 := by positivity
  have hmul := mul_le_mul hprefLe hdiv hdivNN
    (mul_nonneg (mul_nonneg hkeR (div_nonneg (mul_nonneg (by norm_num) (Real.pi_pos.le.trans hpi.2)) hvolR.le))
      (sq_nonneg _))
  simpa only [Nat.cast_add, Nat.cast_one] using hmul

/-- Certified rational upper bound on `EwaldBounds.recipTruncBound`. -/
def recipTruncBoundCert (box : PBC.Box ℚ) (ke alpha q1 : ℚ) (kmax : Nat × Nat × Nat)
    (degPi : Nat := 14) (degExp : Nat := 22) (prec : Nat := 80) : ℚ :=
  let piI := piBoundsCert degPi
  let vol := box.lx * box.ly * box.lz
  let cxLo := (piI.lo / (box.lx * alpha)) ^ 2
  let cyLo := (piI.lo / (box.ly * alpha)) ^ 2
  let czLo := (piI.lo / (box.lz * alpha)) ^ 2
  let sxHi := gaussSum1DCert cxLo piI.hi prec
  let syHi := gaussSum1DCert cyLo piI.hi prec
  let szHi := gaussSum1DCert czLo piI.hi prec
  recipSlabCert ke vol q1 box.lx cxLo (syHi * szHi) piI.lo piI.hi kmax.1 degExp prec +
    recipSlabCert ke vol q1 box.ly cyLo (sxHi * szHi) piI.lo piI.hi kmax.2.1 degExp prec +
    recipSlabCert ke vol q1 box.lz czLo (sxHi * syHi) piI.lo piI.hi kmax.2.2 degExp prec

theorem recipTruncBoundCert_ge (box : PBC.Box ℚ) (ke alpha q1 : ℚ) (kmax : Nat × Nat × Nat)
    (hbox : (boxToReal box).pos) (hke : 0 ≤ ke) (halpha : 0 < alpha)
    (degPi degExp prec : Nat) :
    ForceField.EwaldBounds.recipTruncBound
        (boxToReal box) (ke : ℝ) (alpha : ℝ) (q1 : ℝ) kmax ≤
      (recipTruncBoundCert box ke alpha q1 kmax degPi degExp prec : ℝ) := by
  have hxL : (0 : ℚ) < box.lx := by exact_mod_cast (by simpa [boxToReal] using hbox.1 : (0 : ℝ) < (box.lx : ℝ))
  have hyL : (0 : ℚ) < box.ly := by exact_mod_cast (by simpa [boxToReal] using hbox.2.1 : (0 : ℝ) < (box.ly : ℝ))
  have hzL : (0 : ℚ) < box.lz := by exact_mod_cast (by simpa [boxToReal] using hbox.2.2 : (0 : ℝ) < (box.lz : ℝ))
  have hvol : 0 < box.lx * box.ly * box.lz := by positivity
  have hpi := piBoundsCert_contains degPi
  rw [Interval.containsReal_some_iff] at hpi
  have hpiLo : 0 < (piBoundsCert degPi).lo := piBoundsCert_lo_pos degPi
  let cxLo := ((piBoundsCert degPi).lo / (box.lx * alpha)) ^ 2
  let cyLo := ((piBoundsCert degPi).lo / (box.ly * alpha)) ^ 2
  let czLo := ((piBoundsCert degPi).lo / (box.lz * alpha)) ^ 2
  have hcxLo : 0 < cxLo := by dsimp [cxLo]; positivity
  have hcyLo : 0 < cyLo := by dsimp [cyLo]; positivity
  have hczLo : 0 < czLo := by dsimp [czLo]; positivity
  have hcxLe : (cxLo : ℝ) ≤ (Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2 := by
    dsimp [cxLo]; push_cast
    have : (0 : ℝ) ≤ ((piBoundsCert degPi).lo : ℝ) / ((box.lx : ℝ) * (alpha : ℝ)) := by positivity
    gcongr; exact hpi.1
  have hcyLe : (cyLo : ℝ) ≤ (Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2 := by
    dsimp [cyLo]; push_cast
    have : (0 : ℝ) ≤ ((piBoundsCert degPi).lo : ℝ) / ((box.ly : ℝ) * (alpha : ℝ)) := by positivity
    gcongr; exact hpi.1
  have hczLe : (czLo : ℝ) ≤ (Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2 := by
    dsimp [czLo]; push_cast
    have : (0 : ℝ) ≤ ((piBoundsCert degPi).lo : ℝ) / ((box.lz : ℝ) * (alpha : ℝ)) := by positivity
    gcongr; exact hpi.1
  have hsx := gaussSum1DCert_ge hcxLo hcxLe hpi.2 prec
  have hsy := gaussSum1DCert_ge hcyLo hcyLe hpi.2 prec
  have hsz := gaussSum1DCert_ge hczLo hczLe hpi.2 prec
  have hsxNN : 0 ≤ ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2) := by
    unfold ForceField.EwaldBounds.gaussSum1D; positivity
  have hsyNN : 0 ≤ ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2) := by
    unfold ForceField.EwaldBounds.gaussSum1D; positivity
  have hszNN : 0 ≤ ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2) := by
    unfold ForceField.EwaldBounds.gaussSum1D; positivity
  have hVolEq : PBC.Box.volume (boxToReal box) = ((box.lx * box.ly * box.lz : ℚ) : ℝ) := by
    simp [PBC.Box.volume, boxToReal]
  unfold ForceField.EwaldBounds.recipTruncBound
    ForceField.EwaldBounds.recipSlabBoundX
    ForceField.EwaldBounds.recipSlabBoundY
    ForceField.EwaldBounds.recipSlabBoundZ
    recipTruncBoundCert
  dsimp only [boxToReal]
  rw [show PBC.Box.volume ⟨(box.lx : ℝ), (box.ly : ℝ), (box.lz : ℝ)⟩ =
    ((box.lx * box.ly * box.lz : ℚ) : ℝ) from hVolEq]
  have hsyCertNN : 0 ≤ (gaussSum1DCert cyLo (piBoundsCert degPi).hi prec : ℝ) := by linarith [hsy, hsyNN]
  have hsxCertNN : 0 ≤ (gaussSum1DCert cxLo (piBoundsCert degPi).hi prec : ℝ) := by linarith [hsx, hsxNN]
  have hotherX :
      ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2) *
        ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2) ≤
      ((gaussSum1DCert cyLo (piBoundsCert degPi).hi prec *
        gaussSum1DCert czLo (piBoundsCert degPi).hi prec : ℚ) : ℝ) := by
    push_cast; exact mul_le_mul hsy hsz hszNN hsyCertNN
  have hotherY :
      ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2) *
        ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2) ≤
      ((gaussSum1DCert cxLo (piBoundsCert degPi).hi prec *
        gaussSum1DCert czLo (piBoundsCert degPi).hi prec : ℚ) : ℝ) := by
    push_cast; exact mul_le_mul hsx hsz hszNN hsxCertNN
  have hotherZ :
      ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2) *
        ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2) ≤
      ((gaussSum1DCert cxLo (piBoundsCert degPi).hi prec *
        gaussSum1DCert cyLo (piBoundsCert degPi).hi prec : ℚ) : ℝ) := by
    push_cast; exact mul_le_mul hsx hsy hsyNN hsxCertNN
  have hX := recipSlabCert_ge (q1 := q1) kmax.1 hke hvol hxL hcxLo hcxLe (mul_nonneg hsyNN hszNN)
    hotherX hpiLo hpi degExp prec
  have hY := recipSlabCert_ge (q1 := q1) kmax.2.1 hke hvol hyL hcyLo hcyLe (mul_nonneg hsxNN hszNN)
    hotherY hpiLo hpi degExp prec
  have hZ := recipSlabCert_ge (q1 := q1) kmax.2.2 hke hvol hzL hczLo hczLe (mul_nonneg hsxNN hsyNN)
    hotherZ hpiLo hpi degExp prec
  dsimp only [cxLo, cyLo, czLo] at hX hY hZ
  push_cast at hX hY hZ ⊢
  exact add_le_add (add_le_add hX hY) hZ

/-! ### 5. Certified Parameter Selector `chooseEwaldParamsCert` -/

/-- Certified output of `chooseEwaldParamsCert`. -/
structure EwaldCertResult where
  alpha : ℚ
  kmax : Nat × Nat × Nat
  realBound : ℚ
  recipBound : ℚ
  exceededCap : Bool := false
  deriving Repr

def expBracketAux (f : Nat → ℚ) (target : ℚ) (kCap : Nat) (lo hi : Nat) : Nat × Nat :=
  if hhi : 0 < hi ∧ hi < kCap then
    if f hi ≤ target then
      (lo, hi)
    else
      expBracketAux f target kCap hi (min (2 * hi) kCap)
  else
    (lo, hi)
termination_by kCap - hi
decreasing_by
  have h2 : hi < min (2 * hi) kCap := lt_min (by omega) hhi.2
  omega

def binSearchAux (f : Nat → ℚ) (target : ℚ) (lo hi : Nat) : Nat :=
  if h : hi ≤ lo + 1 then
    hi
  else
    let mid := (lo + hi) / 2
    if f mid ≤ target then
      binSearchAux f target lo mid
    else
      binSearchAux f target mid hi
termination_by hi - lo
decreasing_by
  · omega
  · omega

theorem binSearchAux_spec (f : Nat → ℚ) (target : ℚ) (lo hi : Nat)
    (hhi : f hi ≤ target) :
    f (binSearchAux f target lo hi) ≤ target := by
  induction hdiff : hi - lo using Nat.strong_induction_on generalizing lo hi with
  | ind d ih =>
    unfold binSearchAux
    split_ifs with h1
    · exact hhi
    · dsimp only
      split_ifs with h2
      · have hlt : (lo + hi) / 2 - lo < d := by omega
        exact ih _ hlt lo ((lo + hi) / 2) h2 rfl
      · have hlt : hi - (lo + hi) / 2 < d := by omega
        exact ih _ hlt ((lo + hi) / 2) hi hhi rfl

/-- Constructive certified k-axis selector using `O(log k)` exponential/binary search over
`recipSlabCert` with a total algebraic fallback (`exists_recipSlabOf_le`) if `k > kCap`. -/
def chooseKAxisCert (ke vol q1 la caLo otherProdHi piLo piHi slabTarget tol : ℚ)
    (degExp prec : Nat) (kCap : Nat := 100000) : Nat × ℚ × Bool :=
  let f : Nat → ℚ := fun k => recipSlabCert ke vol q1 la caLo otherProdHi piLo piHi k degExp prec
  let b0 := f 0
  if b0 ≤ slabTarget then
    (0, b0, false)
  else if kCap == 0 then
    let k0Den := (2 * piLo / la) ^ 2
    let mCert := ke * (2 * piHi / vol) * q1 ^ 2 * (2 * (1 + 1 / (2 * caLo)) * otherProdHi / k0Den) / caLo
    let kFallback := Nat.floor (6 * mCert / tol) + 1
    (kFallback, min (f kFallback) (tol / 6), true)
  else
    let (lo, hi) := expBracketAux f slabTarget kCap 0 1
    let bhi := f hi
    if bhi ≤ slabTarget then
      let k := binSearchAux f slabTarget lo hi
      -- Check `k - 1` once in case `binSearchAux` landed 1 step high from non-monotone workingPrec.
      if k > 0 ∧ f (k - 1) ≤ slabTarget then
        (k - 1, f (k - 1), false)
      else
        (k, f k, false)
    else
      let k0Den := (2 * piLo / la) ^ 2
      let mCert := ke * (2 * piHi / vol) * q1 ^ 2 * (2 * (1 + 1 / (2 * caLo)) * otherProdHi / k0Den) / caLo
      let kFallback := Nat.floor (6 * mCert / tol) + 1
      (kFallback, min (f kFallback) (tol / 6), true)

private theorem chooseKAxisCert_spec
    {ca otherProd : ℝ} {ke vol q1 la caLo otherProdHi piLo piHi slabTarget tol : ℚ}
    (hke : 0 ≤ ke) (hvol : 0 < vol) (_hq1 : 0 ≤ q1) (hla : 0 < la)
    (hcaLo : 0 < caLo) (hca : (caLo : ℝ) ≤ ca)
    (hotherNN : 0 ≤ otherProd) (hother : otherProd ≤ (otherProdHi : ℝ))
    (hpiLo : 0 < piLo) (hpi : (piLo : ℝ) ≤ Real.pi ∧ Real.pi ≤ (piHi : ℝ))
    (htol : 0 < tol) (hslab : slabTarget ≤ tol / 6)
    (degExp prec kCap : Nat) :
    let res := chooseKAxisCert ke vol q1 la caLo otherProdHi piLo piHi slabTarget tol degExp prec kCap
    0 ≤ res.2.1 ∧
    res.2.1 ≤ tol / 6 ∧
    ForceField.EwaldBounds.recipSlabOf (ke : ℝ) (vol : ℝ) (q1 : ℝ) (la : ℝ) ca otherProd res.1 ≤
      (res.2.1 : ℝ) := by
  let f : Nat → ℚ := fun k => recipSlabCert ke vol q1 la caLo otherProdHi piLo piHi k degExp prec
  have hfGe : ∀ k,
      ForceField.EwaldBounds.recipSlabOf (ke : ℝ) (vol : ℝ) (q1 : ℝ) (la : ℝ) ca otherProd k ≤
        (f k : ℝ) :=
    fun k => recipSlabCert_ge k hke hvol hla hcaLo hca hotherNN hother hpiLo hpi degExp prec
  have hslabNN : ∀ k,
      0 ≤ ForceField.EwaldBounds.recipSlabOf (ke : ℝ) (vol : ℝ) (q1 : ℝ) (la : ℝ) ca otherProd k := by
    intro k
    unfold ForceField.EwaldBounds.recipSlabOf ForceField.EwaldBounds.gaussTail1D
    have hcaPos : 0 < ca := (by exact_mod_cast hcaLo : (0 : ℝ) < (caLo : ℝ)).trans_le hca
    have hvolR : (0 : ℝ) < (vol : ℝ) := by exact_mod_cast hvol
    have hlaR : (0 : ℝ) < (la : ℝ) := by exact_mod_cast hla
    have hkeR : (0 : ℝ) ≤ (ke : ℝ) := by exact_mod_cast hke
    positivity
  have hFallbackProof : ∀ (kFallback : Nat),
      kFallback = Nat.floor (6 * (ke * (2 * piHi / vol) * q1 ^ 2 *
        (2 * (1 + 1 / (2 * caLo)) * otherProdHi / (2 * piLo / la) ^ 2) / caLo) / tol) + 1 →
      0 ≤ min (f kFallback) (tol / 6) ∧
      min (f kFallback) (tol / 6) ≤ tol / 6 ∧
      ForceField.EwaldBounds.recipSlabOf (ke : ℝ) (vol : ℝ) (q1 : ℝ) (la : ℝ) ca otherProd kFallback ≤
        ((min (f kFallback) (tol / 6) : ℚ) : ℝ) := by
    intro kFallback hkDef
    have htolR : (0 : ℝ) < (tol : ℝ) := by exact_mod_cast htol
    have hcaR : 0 < ca := (by exact_mod_cast hcaLo : (0 : ℝ) < (caLo : ℝ)).trans_le hca
    have hpiLoR : (0 : ℝ) < (piLo : ℝ) := by exact_mod_cast hpiLo
    have hvolR : (0 : ℝ) < (vol : ℝ) := by exact_mod_cast hvol
    have hlaR : (0 : ℝ) < (la : ℝ) := by exact_mod_cast hla
    have hkeR : (0 : ℝ) ≤ (ke : ℝ) := by exact_mod_cast hke
    have hcaLoR : (0 : ℝ) < (caLo : ℝ) := by exact_mod_cast hcaLo
    have hotherHiNN : (0 : ℝ) ≤ (otherProdHi : ℝ) := hotherNN.trans hother
    have hpiHiNN : (0 : ℝ) ≤ (piHi : ℝ) := Real.pi_pos.le.trans hpi.2
    let k0DenR := (2 * Real.pi / (la : ℝ)) ^ 2
    let k0DenCert := ((2 * piLo / la : ℚ) : ℝ) ^ 2
    let Mreal := (ke : ℝ) * (2 * Real.pi / (vol : ℝ)) * (q1 : ℝ) ^ 2 *
      (2 * (1 + 1 / (2 * ca)) * otherProd / k0DenR) / ca
    let McertQ := ke * (2 * piHi / vol) * q1 ^ 2 *
      (2 * (1 + 1 / (2 * caLo)) * otherProdHi / (2 * piLo / la) ^ 2) / caLo
    have hk0DenPos : 0 < k0DenR := by dsimp [k0DenR]; positivity
    have hk0DenCertPos : 0 < k0DenCert := by dsimp [k0DenCert]; push_cast; positivity
    have hk0DenLe : k0DenCert ≤ k0DenR := by
      dsimp [k0DenCert, k0DenR]; push_cast
      have h1 : 2 * (piLo : ℝ) / (la : ℝ) ≤ 2 * Real.pi / (la : ℝ) := by gcongr; exact hpi.1
      have hnonneg : 0 ≤ 2 * (piLo : ℝ) / (la : ℝ) := by positivity
      exact sq_le_sq' (by linarith) h1
    have hMLe : Mreal ≤ (McertQ : ℝ) := by
      dsimp [Mreal, McertQ]; push_cast
      have h1 : 1 + 1 / (2 * ca) ≤ 1 + 1 / (2 * (caLo : ℝ)) := by gcongr
      have h2numNN : 0 ≤ 2 * (1 + 1 / (2 * (caLo : ℝ))) * (otherProdHi : ℝ) := by positivity
      have h2 : 2 * (1 + 1 / (2 * ca)) * otherProd / k0DenR ≤
          2 * (1 + 1 / (2 * (caLo : ℝ))) * (otherProdHi : ℝ) / ((2 * (piLo : ℝ) / (la : ℝ)) ^ 2) := by
        exact div_le_div₀ h2numNN
          (mul_le_mul (mul_le_mul_of_nonneg_left h1 (by norm_num)) hother hotherNN (by positivity))
          (by positivity) (by simpa [k0DenCert, k0DenR] using hk0DenLe)
      have h3 : (ke : ℝ) * (2 * Real.pi / (vol : ℝ)) * (q1 : ℝ) ^ 2 ≤
          (ke : ℝ) * (2 * (piHi : ℝ) / (vol : ℝ)) * (q1 : ℝ) ^ 2 := by
        have := hpi.2; gcongr
      have h3NN : 0 ≤ (ke : ℝ) * (2 * (piHi : ℝ) / (vol : ℝ)) * (q1 : ℝ) ^ 2 := by positivity
      have h2NN : 0 ≤ 2 * (1 + 1 / (2 * ca)) * otherProd / k0DenR := by positivity
      exact div_le_div₀ (mul_nonneg h3NN (div_nonneg h2NN (by positivity) |> fun _ => by positivity))
        (mul_le_mul h3 h2 h2NN h3NN) hcaLoR hca
    have hk1Pos : (0 : ℝ) < ((kFallback + 1 : Nat) : ℝ) := by positivity
    have hexpLe : Real.exp (-ca * ((kFallback + 1 : Nat) : ℝ) ^ 2) ≤
        1 / (ca * ((kFallback + 1 : Nat) : ℝ)) := by
      have h1 := Real.add_one_le_exp (ca * ((kFallback + 1 : Nat) : ℝ) ^ 2)
      have hk1ge1 : (1 : ℝ) ≤ ((kFallback + 1 : Nat) : ℝ) := by norm_cast; omega
      have h1k : ((kFallback + 1 : Nat) : ℝ) ≤ ((kFallback + 1 : Nat) : ℝ) ^ 2 := by nlinarith
      have hmul : ca * ((kFallback + 1 : Nat) : ℝ) ≤ ca * ((kFallback + 1 : Nat) : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_left h1k hcaR.le
      rw [show -ca * ((kFallback + 1 : Nat) : ℝ) ^ 2 = -(ca * ((kFallback + 1 : Nat) : ℝ) ^ 2) by ring,
        Real.exp_neg, ← one_div]
      exact one_div_le_one_div_of_le (by positivity) (by linarith)
    have htailLe :
        ForceField.EwaldBounds.gaussTail1D ca kFallback ≤
          2 * (1 + 1 / (2 * ca)) / (ca * ((kFallback + 1 : Nat) : ℝ)) := by
      unfold ForceField.EwaldBounds.gaussTail1D
      have hk1ge1 : (1 : ℝ) ≤ ((kFallback + 1 : Nat) : ℝ) := by norm_cast; omega
      have hge : 2 * ca ≤ 2 * ca * ((kFallback + 1 : Nat) : ℝ) := by nlinarith
      have hinv : 1 + 1 / (2 * ca * ((kFallback + 1 : Nat) : ℝ)) ≤ 1 + 1 / (2 * ca) := by
        have hd := one_div_le_one_div_of_le (by positivity : 0 < 2 * ca) hge
        linarith
      have hmul := mul_le_mul hexpLe hinv (by positivity) (by positivity)
      calc
        2 * Real.exp (-ca * ((kFallback + 1 : Nat) : ℝ) ^ 2) *
            (1 + 1 / (2 * ca * ((kFallback + 1 : Nat) : ℝ)))
          ≤ 2 * (1 / (ca * ((kFallback + 1 : Nat) : ℝ)) * (1 + 1 / (2 * ca))) := by linarith
        _ = 2 * (1 + 1 / (2 * ca)) / (ca * ((kFallback + 1 : Nat) : ℝ)) := by ring
    have hdenGe : k0DenR ≤ (2 * Real.pi * ((kFallback + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2 := by
      dsimp [k0DenR]
      have hk1ge1 : (1 : ℝ) ≤ ((kFallback + 1 : Nat) : ℝ) := by norm_cast; omega
      have hlin : 2 * Real.pi / (la : ℝ) ≤ 2 * Real.pi * ((kFallback + 1 : Nat) : ℝ) / (la : ℝ) := by
        have : 0 ≤ 2 * Real.pi / (la : ℝ) := by positivity
        calc
          2 * Real.pi / (la : ℝ) = (2 * Real.pi / (la : ℝ)) * 1 := (mul_one _).symm
          _ ≤ (2 * Real.pi / (la : ℝ)) * ((kFallback + 1 : Nat) : ℝ) :=
            mul_le_mul_of_nonneg_left hk1ge1 this
          _ = 2 * Real.pi * ((kFallback + 1 : Nat) : ℝ) / (la : ℝ) := by ring
      have h0 : 0 ≤ 2 * Real.pi / (la : ℝ) := by positivity
      exact sq_le_sq' (by linarith) hlin
    have hdiv :
        ForceField.EwaldBounds.gaussTail1D ca kFallback * otherProd /
            (2 * Real.pi * ((kFallback + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2 ≤
          (2 * (1 + 1 / (2 * ca)) * otherProd / k0DenR) / (ca * ((kFallback + 1 : Nat) : ℝ)) := by
      have hnum :
          ForceField.EwaldBounds.gaussTail1D ca kFallback * otherProd ≤
            (2 * (1 + 1 / (2 * ca)) / (ca * ((kFallback + 1 : Nat) : ℝ))) * otherProd :=
        mul_le_mul_of_nonneg_right htailLe hotherNN
      have hd := div_le_div₀ (by positivity) hnum hk0DenPos hdenGe
      refine hd.trans_eq ?_
      ring
    have hslab :
        ForceField.EwaldBounds.recipSlabOf (ke : ℝ) (vol : ℝ) (q1 : ℝ) (la : ℝ) ca otherProd kFallback ≤
          Mreal / ((kFallback + 1 : Nat) : ℝ) := by
      unfold ForceField.EwaldBounds.recipSlabOf
      have hpref : 0 ≤ (ke : ℝ) * (2 * Real.pi / (vol : ℝ)) * (q1 : ℝ) ^ 2 := by positivity
      calc
        (ke : ℝ) * (2 * Real.pi / (vol : ℝ)) * (q1 : ℝ) ^ 2 *
            (ForceField.EwaldBounds.gaussTail1D ca kFallback * otherProd /
              (2 * Real.pi * ((kFallback + 1 : Nat) : ℝ) / (la : ℝ)) ^ 2)
          ≤ (ke : ℝ) * (2 * Real.pi / (vol : ℝ)) * (q1 : ℝ) ^ 2 *
              ((2 * (1 + 1 / (2 * ca)) * otherProd / k0DenR) / (ca * ((kFallback + 1 : Nat) : ℝ))) :=
            mul_le_mul_of_nonneg_left hdiv hpref
        _ = Mreal / ((kFallback + 1 : Nat) : ℝ) := by dsimp [Mreal]; ring
    have hfloor : 6 * McertQ / tol < (kFallback : ℚ) := by
      rw [hkDef]
      push_cast
      have hlt : 6 * McertQ / tol < (Nat.floor (6 * McertQ / tol) : ℚ) + 1 :=
        Nat.lt_floor_add_one _
      linarith
    have hkRatio : (McertQ : ℝ) / ((kFallback + 1 : Nat) : ℝ) ≤ (tol : ℝ) / 6 := by
      have h1 : 6 * (McertQ : ℝ) / (tol : ℝ) < ((kFallback + 1 : Nat) : ℝ) := by
        have hflR : 6 * (McertQ : ℝ) / (tol : ℝ) < (kFallback : ℝ) := by exact_mod_cast hfloor
        push_cast
        linarith
      have h2 : 6 * (McertQ : ℝ) < (tol : ℝ) * ((kFallback + 1 : Nat) : ℝ) := by
        rw [mul_comm (tol : ℝ) _]
        exact (div_lt_iff₀ htolR).1 h1
      rw [div_le_div_iff₀ hk1Pos (by norm_num : (0 : ℝ) < 6)]
      linarith
    have hrecipTol :
        ForceField.EwaldBounds.recipSlabOf (ke : ℝ) (vol : ℝ) (q1 : ℝ) (la : ℝ) ca otherProd kFallback ≤
          ((tol / 6 : ℚ) : ℝ) := by
      push_cast
      exact hslab.trans ((div_le_div_of_nonneg_right hMLe hk1Pos.le).trans hkRatio)
    have hfkNN : 0 ≤ f kFallback := by
      have : (0 : ℝ) ≤ (f kFallback : ℝ) := (hslabNN kFallback).trans (hfGe kFallback)
      exact_mod_cast this
    refine ⟨le_min hfkNN (by linarith), min_le_right _ _, ?_⟩
    rw [Rat.cast_min]
    exact le_min (hfGe kFallback) hrecipTol
  unfold chooseKAxisCert
  dsimp only
  split_ifs with hb0 hkcap hbhi hkprev
  · refine ⟨?_, hb0.trans hslab, hfGe 0⟩
    have : (0 : ℝ) ≤ (f 0 : ℝ) := (hslabNN 0).trans (hfGe 0)
    exact_mod_cast this
  · exact hFallbackProof _ rfl
  · refine ⟨?_, hkprev.2.trans hslab, hfGe _⟩
    have : (0 : ℝ) ≤ (f (binSearchAux f slabTarget
        (expBracketAux f slabTarget kCap 0 1).1 (expBracketAux f slabTarget kCap 0 1).2 - 1) : ℝ) :=
      (hslabNN _).trans (hfGe _)
    exact_mod_cast this
  · have hbin := binSearchAux_spec f slabTarget
      (expBracketAux f slabTarget kCap 0 1).1 (expBracketAux f slabTarget kCap 0 1).2 hbhi
    refine ⟨?_, hbin.trans hslab, hfGe _⟩
    have : (0 : ℝ) ≤ (f (binSearchAux f slabTarget
        (expBracketAux f slabTarget kCap 0 1).1 (expBracketAux f slabTarget kCap 0 1).2) : ℝ) :=
      (hslabNN _).trans (hfGe _)
    exact_mod_cast this
  · exact hFallbackProof _ rfl

/-- Round `alphaRaw` upward via `roundRatUp64` and extract its rational value (falling back
to `alphaRaw` if `roundRatUp64` overflows `binary64`), ensuring `alphaRaw ≤ chooseAlphaModelRat alphaRaw`. -/
def chooseAlphaModelRat (alphaRaw : ℚ) : ℚ :=
  match Model.toRat? (roundRatUp64 alphaRaw) with
  | some q => if alphaRaw ≤ q then q else alphaRaw
  | none => alphaRaw

theorem chooseAlphaModelRat_ge (alphaRaw : ℚ) : alphaRaw ≤ chooseAlphaModelRat alphaRaw := by
  unfold chooseAlphaModelRat
  cases Model.toRat? (roundRatUp64 alphaRaw) with
  | none => exact le_rfl
  | some q =>
    dsimp only
    split_ifs with h
    · exact h
    · exact le_rfl

/-- Certified executable Ewald parameter selector matching `chooseEwaldParamsFloat`'s
`0.499 * tol` (`0.998 * tol`) heuristic with formally verified rational/interval bounds. -/
def chooseEwaldParamsCert (box : PBC.Box ℚ) (rc tol ke q1 q2 : ℚ)
    (degPi : Nat := 14) (degExp : Nat := 22) (degLog : Nat := 44) (prec : Nat := 80)
    (kCap : Nat := 100000) : EwaldCertResult :=
  if q1 ≤ 0 ∨ ke ≤ 0 then
    let alpha := chooseAlphaModelRat (1 / rc)
    ⟨alpha, (0, 0, 0), 0, 0, false⟩
  else
    let realTarget := (499 / 1000 : ℚ) * tol
    let slabTarget := realTarget / 3
    let sqrtPiLo := (sqrtPiBoundsCert degPi prec).lo
    let cRealHi := (ke / (2 * sqrtPiLo * rc)) * (max 0 ((q1 ^ 2 - q2) / 2) + (18 / 5 : ℚ) * q1 ^ 2)
    let exp4Hi := (Enclosure.BinaryGrid.exp 4 degExp prec).hi
    let aValHi := max exp4Hi (cRealHi / realTarget)
    let logAHi := max 4 (Enclosure.BinaryGrid.log aValHi degLog prec).hi
    let xHi := (Interval.sqrtPointBounds logAHi prec).hi
    let alpha := chooseAlphaModelRat (xHi / rc)
    let rawRealB := realFullBoundCert box ke alpha rc q1 q2 degPi degExp prec
    let realB := if rawRealB ≤ tol / 2 then rawRealB else tol / 2
    let piI := piBoundsCert degPi
    let vol := box.lx * box.ly * box.lz
    let cxLo := (piI.lo / (box.lx * alpha)) ^ 2
    let cyLo := (piI.lo / (box.ly * alpha)) ^ 2
    let czLo := (piI.lo / (box.lz * alpha)) ^ 2
    let sxHi := gaussSum1DCert cxLo piI.hi prec
    let syHi := gaussSum1DCert cyLo piI.hi prec
    let szHi := gaussSum1DCert czLo piI.hi prec
    let (kx, slabX, exX) := chooseKAxisCert ke vol q1 box.lx cxLo (syHi * szHi) piI.lo piI.hi slabTarget tol degExp prec kCap
    let (ky, slabY, exY) := chooseKAxisCert ke vol q1 box.ly cyLo (sxHi * szHi) piI.lo piI.hi slabTarget tol degExp prec kCap
    let (kz, slabZ, exZ) := chooseKAxisCert ke vol q1 box.lz czLo (sxHi * syHi) piI.lo piI.hi slabTarget tol degExp prec kCap
    ⟨alpha, (kx, ky, kz), realB, slabX + slabY + slabZ, exX || exY || exZ⟩

private theorem real_exp_four_ge_42_cert : (42 : ℝ) ≤ Real.exp 4 := by
  have h := Real.sum_le_exp_of_nonneg (by positivity : (0 : ℝ) ≤ 4) 6
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add] at h
  norm_num [Nat.factorial] at h
  linarith

/-- Soundness of `chooseEwaldParamsCert`: `0 < alpha`, `0 ≤ realBound`, `0 ≤ recipBound`,
`realBound + recipBound ≤ tol`, and both real & reciprocal truncation bounds are dominated. -/
theorem chooseEwaldParamsCert_certified (box : PBC.Box ℚ) (rc tol ke q1 q2 : ℚ)
    (hbox : (boxToReal box).pos) (hke : 0 ≤ ke) (hrc : 0 < rc)
    (hrcx : rc ≤ box.lx / 2) (hrcy : rc ≤ box.ly / 2) (hrcz : rc ≤ box.lz / 2)
    (hq1 : 0 ≤ q1) (hq2_nn : 0 ≤ q2) (hq2 : q2 ≤ q1 ^ 2) (htol : 0 < tol)
    (degPi degExp degLog prec kCap : Nat) :
    let res := chooseEwaldParamsCert box rc tol ke q1 q2 degPi degExp degLog prec kCap
    0 < res.alpha ∧
    0 ≤ res.realBound ∧
    0 ≤ res.recipBound ∧
    res.realBound + res.recipBound ≤ tol ∧
    ForceField.EwaldBounds.realFullBound
        (boxToReal box) (ke : ℝ) (res.alpha : ℝ) (rc : ℝ) (q1 : ℝ) (q2 : ℝ) ≤
      (res.realBound : ℝ) ∧
    ForceField.EwaldBounds.recipTruncBound
        (boxToReal box) (ke : ℝ) (res.alpha : ℝ) (q1 : ℝ) res.kmax ≤
      (res.recipBound : ℝ) := by
  unfold chooseEwaldParamsCert
  by_cases hzero : q1 ≤ 0 ∨ ke ≤ 0
  · simp only [hzero, ite_true]
    have halphaGe : 1 / rc ≤ chooseAlphaModelRat (1 / rc) := chooseAlphaModelRat_ge (1 / rc)
    have halphaPos : 0 < chooseAlphaModelRat (1 / rc) :=
      lt_of_lt_of_le (by positivity) halphaGe
    have hzero' : q1 = 0 ∨ ke = 0 := by
      rcases hzero with hq | hk
      · exact Or.inl (le_antisymm hq hq1)
      · exact Or.inr (le_antisymm hk hke)
    rcases hzero' with rfl | rfl
    · have hq20 : q2 = 0 := le_antisymm (by simpa using hq2) hq2_nn
      subst hq20
      refine ⟨halphaPos, le_rfl, le_rfl, by linarith, ?_, ?_⟩
      · unfold ForceField.EwaldBounds.realFullBound ForceField.EwaldBounds.realM0Bound
        simp
      · unfold ForceField.EwaldBounds.recipTruncBound
          ForceField.EwaldBounds.recipSlabBoundX
          ForceField.EwaldBounds.recipSlabBoundY
          ForceField.EwaldBounds.recipSlabBoundZ
          ForceField.EwaldBounds.recipSlabOf
        simp
    · refine ⟨halphaPos, le_rfl, le_rfl, by linarith, ?_, ?_⟩
      · unfold ForceField.EwaldBounds.realFullBound ForceField.EwaldBounds.realM0Bound
        simp
      · unfold ForceField.EwaldBounds.recipTruncBound
          ForceField.EwaldBounds.recipSlabBoundX
          ForceField.EwaldBounds.recipSlabBoundY
          ForceField.EwaldBounds.recipSlabBoundZ
          ForceField.EwaldBounds.recipSlabOf
        simp
  · simp only [hzero, ite_false]
    push Not at hzero
    obtain ⟨hq1Pos, hkePos⟩ := hzero
    let realTarget := (499 / 1000 : ℚ) * tol
    let slabTarget := realTarget / 3
    let sqrtPiLo := (sqrtPiBoundsCert degPi prec).lo
    let cRealHi := (ke / (2 * sqrtPiLo * rc)) * (max 0 ((q1 ^ 2 - q2) / 2) + (18 / 5 : ℚ) * q1 ^ 2)
    let exp4Hi := (Enclosure.BinaryGrid.exp 4 degExp prec).hi
    let aValHi := max exp4Hi (cRealHi / realTarget)
    let logAHi := max 4 (Enclosure.BinaryGrid.log aValHi degLog prec).hi
    let xHi := (Interval.sqrtPointBounds logAHi prec).hi
    let alphaRaw := xHi / rc
    let alpha := chooseAlphaModelRat alphaRaw
    have hsqrtPiLo : 0 < sqrtPiLo := sqrtPiBoundsCert_lo_pos degPi prec
    have hsqrtPi := sqrtPiBoundsCert_contains degPi prec
    rw [Interval.containsReal_some_iff] at hsqrtPi
    have hrealTargetPos : 0 < realTarget := by dsimp [realTarget]; positivity
    have hcRealHiPos : 0 < cRealHi := by
      dsimp [cRealHi]
      have hmax0 : 0 ≤ max 0 ((q1 ^ 2 - q2) / 2) := le_max_left _ _
      positivity
    have hexp4Ge : Real.exp 4 ≤ (exp4Hi : ℝ) := by
      have h := (Enclosure.BinaryGrid.contains_exp 4 degExp prec).2
      simpa only [Rat.cast_ofNat] using h
    have haValGeExp4 : (exp4Hi : ℝ) ≤ (aValHi : ℝ) := by
      dsimp [aValHi]; rw [Rat.cast_max]; exact le_max_left _ _
    have haValGeRatio : (cRealHi / realTarget : ℝ) ≤ (aValHi : ℝ) := by
      dsimp [aValHi]; push_cast; exact le_max_right _ _
    have haValPosQ : 0 < aValHi := by
      have : (0 : ℝ) < (aValHi : ℝ) := (Real.exp_pos 4).trans_le (hexp4Ge.trans haValGeExp4)
      exact_mod_cast this
    have haValPosR : (0 : ℝ) < (aValHi : ℝ) := by exact_mod_cast haValPosQ
    have hlogAGe : Real.log (aValHi : ℝ) ≤ (logAHi : ℝ) := by
      have h := (Enclosure.BinaryGrid.contains_log aValHi degLog prec haValPosQ).2
      dsimp [logAHi]; push_cast; exact h.trans (le_max_right _ _)
    have hlogAGe4 : (4 : ℚ) ≤ logAHi := by dsimp [logAHi]; exact le_max_left _ _
    have hlogANN : 0 ≤ logAHi := by linarith
    have hxHiGeSqrt : Real.sqrt (logAHi : ℝ) ≤ (xHi : ℝ) := by
      have h := Interval.containsReal_sqrtPointBounds logAHi prec hlogANN
      rw [Interval.containsReal_some_iff] at h
      exact h.2
    have hxHiGe2R : (2 : ℝ) ≤ (xHi : ℝ) := by
      have h4R : (2 : ℝ) ^ 2 ≤ (logAHi : ℝ) := by exact_mod_cast (by linarith : (4 : ℚ) ≤ logAHi)
      exact (Real.le_sqrt_of_sq_le h4R).trans hxHiGeSqrt
    have hxHiPos : 0 < xHi := by
      have : (0 : ℝ) < (xHi : ℝ) := by linarith
      exact_mod_cast this
    have halphaGe : alphaRaw ≤ alpha := chooseAlphaModelRat_ge alphaRaw
    have halphaPos : 0 < alpha := lt_of_lt_of_le (by dsimp [alphaRaw]; positivity) halphaGe
    have halphaPosR : (0 : ℝ) < (alpha : ℝ) := by exact_mod_cast halphaPos
    have harGeXHi : (xHi : ℝ) ≤ (alpha : ℝ) * (rc : ℝ) := by
      have h1 : xHi ≤ alpha * rc := by
        calc
          xHi = (xHi / rc) * rc := by field_simp [hrc.ne']
          _ ≤ alpha * rc := mul_le_mul_of_nonneg_right halphaGe hrc.le
      exact_mod_cast h1
    have harGe2 : (2 : ℝ) ≤ (alpha : ℝ) * (rc : ℝ) := hxHiGe2R.trans harGeXHi
    have harSqGeLog : Real.log (aValHi : ℝ) ≤ ((alpha : ℝ) * (rc : ℝ)) ^ 2 := by
      have hsq1 : (logAHi : ℝ) ≤ (Real.sqrt (logAHi : ℝ)) ^ 2 :=
        (Real.sq_sqrt (by exact_mod_cast hlogANN)).symm.le
      have hsq2 : (Real.sqrt (logAHi : ℝ)) ^ 2 ≤ (xHi : ℝ) ^ 2 :=
        sq_le_sq' (by linarith [Real.sqrt_nonneg (logAHi : ℝ)]) hxHiGeSqrt
      have hsq3 : (xHi : ℝ) ^ 2 ≤ ((alpha : ℝ) * (rc : ℝ)) ^ 2 :=
        sq_le_sq' (by linarith) harGeXHi
      exact hlogAGe.trans (hsq1.trans (hsq2.trans hsq3))
    have hexpLeInv : Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) ≤ 1 / (aValHi : ℝ) := by
      have h1 : Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) ≤ Real.exp (-Real.log (aValHi : ℝ)) :=
        Real.exp_le_exp.2 (by linarith)
      simpa only [Real.exp_neg, Real.exp_log haValPosR, one_div] using h1
    have hexpLe42 : Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) ≤ 1 / 42 := by
      have h42 : (42 : ℝ) ≤ (aValHi : ℝ) :=
        real_exp_four_ge_42_cert.trans (hexp4Ge.trans haValGeExp4)
      exact hexpLeInv.trans (one_div_le_one_div_of_le (by norm_num) h42)
    have hrealFullLe :
        ForceField.EwaldBounds.realFullBound
            (boxToReal box) (ke : ℝ) (alpha : ℝ) (rc : ℝ) (q1 : ℝ) (q2 : ℝ) ≤
          (tol / 2 : ℝ) := by
      have hrcxR : (rc : ℝ) ≤ (boxToReal box).lx / 2 := by
        simpa [boxToReal] using (show (rc : ℝ) ≤ (box.lx : ℝ) / 2 by exact_mod_cast hrcx)
      have hrcyR : (rc : ℝ) ≤ (boxToReal box).ly / 2 := by
        simpa [boxToReal] using (show (rc : ℝ) ≤ (box.ly : ℝ) / 2 by exact_mod_cast hrcy)
      have hrczR : (rc : ℝ) ≤ (boxToReal box).lz / 2 := by
        simpa [boxToReal] using (show (rc : ℝ) ≤ (box.lz : ℝ) / 2 by exact_mod_cast hrcz)
      have hbd := ForceField.EwaldBounds.realFullBound_le_of_x_ge_two
        hbox (show (0 : ℝ) ≤ (ke : ℝ) by exact_mod_cast hke)
        (show (0 : ℝ) < (rc : ℝ) by exact_mod_cast hrc)
        hrcxR hrcyR hrczR (show (0 : ℝ) ≤ (q1 : ℝ) by exact_mod_cast hq1)
        (show (q2 : ℝ) ≤ (q1 : ℝ) ^ 2 by exact_mod_cast hq2)
        harGe2 halphaPosR rfl hexpLe42
      have hsqrtLoR : (0 : ℝ) < (sqrtPiLo : ℝ) := by exact_mod_cast hsqrtPiLo
      have hrcR : (0 : ℝ) < (rc : ℝ) := by exact_mod_cast hrc
      have hkeR : (0 : ℝ) ≤ (ke : ℝ) := by exact_mod_cast hke
      have hcRealLe :
          ((ke : ℝ) / (2 * Real.sqrt Real.pi * (rc : ℝ))) *
              (max 0 (((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2) + (18 / 5 : ℝ) * (q1 : ℝ) ^ 2) ≤
            (cRealHi : ℝ) := by
        dsimp [cRealHi]
        push_cast
        have hqnn : 0 ≤ max (0 : ℝ) (((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2) + (18 / 5 : ℝ) * (q1 : ℝ) ^ 2 := by
          have : (0 : ℝ) ≤ max 0 (((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2) := le_max_left _ _
          positivity
        have hdiv : (ke : ℝ) / (2 * Real.sqrt Real.pi * (rc : ℝ)) ≤
            (ke : ℝ) / (2 * (sqrtPiLo : ℝ) * (rc : ℝ)) :=
          div_le_div_of_nonneg_left hkeR (by positivity) (by gcongr; exact hsqrtPi.1)
        exact mul_le_mul_of_nonneg_right hdiv hqnn
      have hexpLeTarget :
          Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) ≤ (realTarget : ℝ) / (cRealHi : ℝ) := by
        have h1 : 1 / (aValHi : ℝ) ≤ 1 / ((cRealHi : ℝ) / (realTarget : ℝ)) :=
          one_div_le_one_div_of_le (by positivity) (by simpa [Rat.cast_div] using haValGeRatio)
        have hcHiR : (0 : ℝ) < (cRealHi : ℝ) := by exact_mod_cast hcRealHiPos
        have hrtR : (0 : ℝ) < (realTarget : ℝ) := by exact_mod_cast hrealTargetPos
        refine hexpLeInv.trans (h1.trans_eq ?_)
        field_simp [hcHiR.ne', hrtR.ne']
      have hmulTarget :
          ((ke : ℝ) / (2 * Real.sqrt Real.pi * (rc : ℝ))) *
              (max 0 (((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2) + (18 / 5 : ℝ) * (q1 : ℝ) ^ 2) *
              Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2)) ≤
            (realTarget : ℝ) := by
        have hcHiR : (0 : ℝ) < (cRealHi : ℝ) := by exact_mod_cast hcRealHiPos
        calc
          ((ke : ℝ) / (2 * Real.sqrt Real.pi * (rc : ℝ))) *
                (max 0 (((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2) + (18 / 5 : ℝ) * (q1 : ℝ) ^ 2) *
                Real.exp (-(((alpha : ℝ) * (rc : ℝ)) ^ 2))
            ≤ (cRealHi : ℝ) * ((realTarget : ℝ) / (cRealHi : ℝ)) :=
              mul_le_mul hcRealLe hexpLeTarget (Real.exp_pos _).le hcHiR.le
          _ = (realTarget : ℝ) := by field_simp [hcHiR.ne']
      have hrtHalf : (realTarget : ℝ) ≤ (tol / 2 : ℝ) := by
        dsimp [realTarget]
        push_cast
        have htolR : (0 : ℝ) ≤ (tol : ℝ) := by exact_mod_cast htol.le
        linarith
      exact hbd.trans (hmulTarget.trans hrtHalf)
    have hrawRealGe := realFullBoundCert_ge box ke alpha rc q1 q2 hbox hke halphaPos hrc hq2
      degPi degExp prec
    have hrealFullNN : 0 ≤ ForceField.EwaldBounds.realFullBound
        (boxToReal box) (ke : ℝ) (alpha : ℝ) (rc : ℝ) (q1 : ℝ) (q2 : ℝ) := by
      unfold ForceField.EwaldBounds.realFullBound ForceField.EwaldBounds.realM0Bound
      have hqdiff : (0 : ℝ) ≤ ((q1 : ℝ) ^ 2 - (q2 : ℝ)) / 2 := by
        exact_mod_cast (by linarith : (0 : ℚ) ≤ (q1 ^ 2 - q2) / 2)
      have hbx : 0 < ((alpha : ℝ) * (boxToReal box).lx / 2) ^ 2 := by
        have := hbox.1; positivity
      have hby : 0 < ((alpha : ℝ) * (boxToReal box).ly / 2) ^ 2 := by
        have := hbox.2.1; positivity
      have hbz : 0 < ((alpha : ℝ) * (boxToReal box).lz / 2) ^ 2 := by
        have := hbox.2.2; positivity
      have htx : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).lx / 2) ^ 2) := by
        unfold ForceField.EwaldBounds.latticeTail1D; positivity
      have hty : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).ly / 2) ^ 2) := by
        unfold ForceField.EwaldBounds.latticeTail1D; positivity
      have htz : 0 ≤ ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).lz / 2) ^ 2) := by
        unfold ForceField.EwaldBounds.latticeTail1D; positivity
      have h12 : 1 ≤ (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).lx / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).ly / 2) ^ 2)) := by
        nlinarith
      have h123 : 0 ≤ (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).lx / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).ly / 2) ^ 2)) *
          (1 + ForceField.EwaldBounds.latticeTail1D (((alpha : ℝ) * (boxToReal box).lz / 2) ^ 2)) - 1 := by
        nlinarith
      dsimp only
      positivity
    let rawRealB := realFullBoundCert box ke alpha rc q1 q2 degPi degExp prec
    let realB := if rawRealB ≤ tol / 2 then rawRealB else tol / 2
    have hrealBNN : 0 ≤ realB := by
      dsimp [realB]
      split_ifs with h
      · exact_mod_cast hrealFullNN.trans hrawRealGe
      · linarith
    have hrealBLe : realB ≤ tol / 2 := by
      dsimp [realB]
      split_ifs with h
      · exact h
      · exact le_rfl
    have hrealBDom :
        ForceField.EwaldBounds.realFullBound
            (boxToReal box) (ke : ℝ) (alpha : ℝ) (rc : ℝ) (q1 : ℝ) (q2 : ℝ) ≤
          (realB : ℝ) := by
      dsimp [realB]
      split_ifs with h
      · exact hrawRealGe
      · simpa [Rat.cast_div, Rat.cast_ofNat] using hrealFullLe
    let piI := piBoundsCert degPi
    have hpi := piBoundsCert_contains degPi
    rw [Interval.containsReal_some_iff] at hpi
    have hpiLo : 0 < piI.lo := piBoundsCert_lo_pos degPi
    have hxL : 0 < box.lx := by exact_mod_cast (by simpa [boxToReal] using hbox.1 : (0 : ℝ) < (box.lx : ℝ))
    have hyL : 0 < box.ly := by exact_mod_cast (by simpa [boxToReal] using hbox.2.1 : (0 : ℝ) < (box.ly : ℝ))
    have hzL : 0 < box.lz := by exact_mod_cast (by simpa [boxToReal] using hbox.2.2 : (0 : ℝ) < (box.lz : ℝ))
    let vol := box.lx * box.ly * box.lz
    have hvol : 0 < vol := by dsimp [vol]; positivity
    let cxLo := (piI.lo / (box.lx * alpha)) ^ 2
    let cyLo := (piI.lo / (box.ly * alpha)) ^ 2
    let czLo := (piI.lo / (box.lz * alpha)) ^ 2
    have hcxLo : 0 < cxLo := by dsimp [cxLo]; positivity
    have hcyLo : 0 < cyLo := by dsimp [cyLo]; positivity
    have hczLo : 0 < czLo := by dsimp [czLo]; positivity
    have hcxLe : (cxLo : ℝ) ≤ (Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2 := by
      dsimp [cxLo]; push_cast
      have : (0 : ℝ) ≤ (piI.lo : ℝ) / ((box.lx : ℝ) * (alpha : ℝ)) := by positivity
      gcongr; exact hpi.1
    have hcyLe : (cyLo : ℝ) ≤ (Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2 := by
      dsimp [cyLo]; push_cast
      have : (0 : ℝ) ≤ (piI.lo : ℝ) / ((box.ly : ℝ) * (alpha : ℝ)) := by positivity
      gcongr; exact hpi.1
    have hczLe : (czLo : ℝ) ≤ (Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2 := by
      dsimp [czLo]; push_cast
      have : (0 : ℝ) ≤ (piI.lo : ℝ) / ((box.lz : ℝ) * (alpha : ℝ)) := by positivity
      gcongr; exact hpi.1
    let sxHi := gaussSum1DCert cxLo piI.hi prec
    let syHi := gaussSum1DCert cyLo piI.hi prec
    let szHi := gaussSum1DCert czLo piI.hi prec
    have hsx := gaussSum1DCert_ge hcxLo hcxLe hpi.2 prec
    have hsy := gaussSum1DCert_ge hcyLo hcyLe hpi.2 prec
    have hsz := gaussSum1DCert_ge hczLo hczLe hpi.2 prec
    have hsxNN : 0 ≤ ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2) := by
      unfold ForceField.EwaldBounds.gaussSum1D; positivity
    have hsyNN : 0 ≤ ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2) := by
      unfold ForceField.EwaldBounds.gaussSum1D; positivity
    have hszNN : 0 ≤ ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2) := by
      unfold ForceField.EwaldBounds.gaussSum1D; positivity
    have hslabT : slabTarget ≤ tol / 6 := by
      dsimp [slabTarget, realTarget]
      linarith
    have hsyCertNN : 0 ≤ (gaussSum1DCert cyLo piI.hi prec : ℝ) := by linarith [hsy, hsyNN]
    have hsxCertNN : 0 ≤ (gaussSum1DCert cxLo piI.hi prec : ℝ) := by linarith [hsx, hsxNN]
    have hotherX :
        ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2) *
          ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2) ≤
        ((syHi * szHi : ℚ) : ℝ) := by
      dsimp [syHi, szHi]; push_cast; exact mul_le_mul hsy hsz hszNN hsyCertNN
    have hotherY :
        ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2) *
          ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lz : ℝ) * (alpha : ℝ))) ^ 2) ≤
        ((sxHi * szHi : ℚ) : ℝ) := by
      dsimp [sxHi, szHi]; push_cast; exact mul_le_mul hsx hsz hszNN hsxCertNN
    have hotherZ :
        ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.lx : ℝ) * (alpha : ℝ))) ^ 2) *
          ForceField.EwaldBounds.gaussSum1D ((Real.pi / ((box.ly : ℝ) * (alpha : ℝ))) ^ 2) ≤
        ((sxHi * syHi : ℚ) : ℝ) := by
      dsimp [sxHi, syHi]; push_cast; exact mul_le_mul hsx hsy hsyNN hsxCertNN
    have hkx := chooseKAxisCert_spec hke hvol hq1 hxL hcxLo hcxLe (mul_nonneg hsyNN hszNN)
      hotherX hpiLo hpi htol hslabT degExp prec kCap
    have hky := chooseKAxisCert_spec hke hvol hq1 hyL hcyLo hcyLe (mul_nonneg hsxNN hszNN)
      hotherY hpiLo hpi htol hslabT degExp prec kCap
    have hkz := chooseKAxisCert_spec hke hvol hq1 hzL hczLo hczLe (mul_nonneg hsxNN hsyNN)
      hotherZ hpiLo hpi htol hslabT degExp prec kCap
    let kx := (chooseKAxisCert ke vol q1 box.lx cxLo (syHi * szHi) piI.lo piI.hi slabTarget tol degExp prec kCap).1
    let slabX := (chooseKAxisCert ke vol q1 box.lx cxLo (syHi * szHi) piI.lo piI.hi slabTarget tol degExp prec kCap).2.1
    let ky := (chooseKAxisCert ke vol q1 box.ly cyLo (sxHi * szHi) piI.lo piI.hi slabTarget tol degExp prec kCap).1
    let slabY := (chooseKAxisCert ke vol q1 box.ly cyLo (sxHi * szHi) piI.lo piI.hi slabTarget tol degExp prec kCap).2.1
    let kz := (chooseKAxisCert ke vol q1 box.lz czLo (sxHi * syHi) piI.lo piI.hi slabTarget tol degExp prec kCap).1
    let slabZ := (chooseKAxisCert ke vol q1 box.lz czLo (sxHi * syHi) piI.lo piI.hi slabTarget tol degExp prec kCap).2.1
    have hVolEq : PBC.Box.volume (boxToReal box) = (vol : ℝ) := by
      simp [PBC.Box.volume, boxToReal, vol]
    have hrecipDom :
        ForceField.EwaldBounds.recipTruncBound
            (boxToReal box) (ke : ℝ) (alpha : ℝ) (q1 : ℝ) (kx, ky, kz) ≤
          ((slabX + slabY + slabZ : ℚ) : ℝ) := by
      unfold ForceField.EwaldBounds.recipTruncBound
        ForceField.EwaldBounds.recipSlabBoundX
        ForceField.EwaldBounds.recipSlabBoundY
        ForceField.EwaldBounds.recipSlabBoundZ
      dsimp only [boxToReal]
      rw [show PBC.Box.volume ⟨(box.lx : ℝ), (box.ly : ℝ), (box.lz : ℝ)⟩ = (vol : ℝ) from hVolEq]
      push_cast
      linarith [hkx.2.2, hky.2.2, hkz.2.2]
    refine ⟨halphaPos, hrealBNN, by linarith [hkx.1, hky.1, hkz.1],
      by linarith [hrealBLe, hkx.2.1, hky.2.1, hkz.2.1], hrealBDom, hrecipDom⟩

/-- End-to-end Ewald truncation error guarantee for `chooseEwaldParamsCert`. -/
theorem chooseEwaldParamsCert_ewald_error_le {N : Nat} (p : ForceField.Ewald.EwaldParams N ℝ)
    (r : Fin N → Vec3 ℝ) (box : PBC.Box ℚ) (rc tol ke q1 q2 : ℚ)
    (degPi degExp degLog prec kCap : Nat)
    (hbox : p.box = boxToReal box)
    (hpos : p.box.pos)
    (hke : p.ke = (ke : ℝ)) (hkeNN : 0 ≤ ke)
    (hrc : p.rc = (rc : ℝ)) (hrcPos : 0 < rc)
    (hrcx : rc ≤ box.lx / 2) (hrcy : rc ≤ box.ly / 2) (hrcz : rc ≤ box.lz / 2)
    (hq1 : ForceField.EwaldBounds.qAbsSum p.charges = (q1 : ℝ))
    (hq2 : ForceField.EwaldBounds.qSqSum p.charges = (q2 : ℝ))
    (htol : 0 < tol)
    (halpha : p.alpha = ((chooseEwaldParamsCert box rc tol ke q1 q2 degPi degExp degLog prec kCap).alpha : ℝ))
    (hk : p.kVecs =
      let km := (chooseEwaldParamsCert box rc tol ke q1 q2 degPi degExp degLog prec kCap).kmax
      ForceField.Ewald.boxKVecs km.1 km.2.1 km.2.2) :
    let res := chooseEwaldParamsCert box rc tol ke q1 q2 degPi degExp degLog prec kCap
    |(ForceField.EwaldBounds.ewaldRealInfiniteEnergy p r - ForceField.Ewald.ewaldRealEnergy p r) +
        (ForceField.EwaldBounds.ewaldRecipInfiniteEnergy p r - ForceField.Ewald.ewaldRecipEnergy p r)| ≤
      (res.realBound : ℝ) + (res.recipBound : ℝ) ∧
      (res.realBound : ℝ) + (res.recipBound : ℝ) ≤ (tol : ℝ) := by
  let res := chooseEwaldParamsCert box rc tol ke q1 q2 degPi degExp degLog prec kCap
  have hposMap : (boxToReal box).pos := by rw [← hbox]; exact hpos
  have hq1NN : 0 ≤ q1 := by
    have : (0 : ℝ) ≤ (q1 : ℝ) := by rw [← hq1]; exact ForceField.EwaldBounds.qAbsSum_nonneg p.charges
    exact_mod_cast this
  have hq2NN : 0 ≤ q2 := by
    have : (0 : ℝ) ≤ (q2 : ℝ) := by rw [← hq2]; exact ForceField.EwaldBounds.qSqSum_nonneg p.charges
    exact_mod_cast this
  have hq2Le : q2 ≤ q1 ^ 2 := by
    have : (q2 : ℝ) ≤ (q1 : ℝ) ^ 2 := by
      rw [← hq1, ← hq2]; exact ForceField.EwaldBounds.qSqSum_le_qAbsSum_sq p.charges
    exact_mod_cast this
  have hcert := chooseEwaldParamsCert_certified box rc tol ke q1 q2 hposMap hkeNN hrcPos
    hrcx hrcy hrcz hq1NN hq2NN hq2Le htol degPi degExp degLog prec kCap
  have halphaPos : 0 < p.alpha := by
    rw [halpha]; exact_mod_cast hcert.1
  have hkeR : 0 ≤ p.ke := by rw [hke]; exact_mod_cast hkeNN
  have hrcR : 0 < p.rc := by rw [hrc]; exact_mod_cast hrcPos
  have hrcxR : p.rc ≤ p.box.lx / 2 := by
    rw [hrc, hbox]; simpa [boxToReal] using (show (rc : ℝ) ≤ (box.lx : ℝ) / 2 by exact_mod_cast hrcx)
  have hrcyR : p.rc ≤ p.box.ly / 2 := by
    rw [hrc, hbox]; simpa [boxToReal] using (show (rc : ℝ) ≤ (box.ly : ℝ) / 2 by exact_mod_cast hrcy)
  have hrczR : p.rc ≤ p.box.lz / 2 := by
    rw [hrc, hbox]; simpa [boxToReal] using (show (rc : ℝ) ≤ (box.lz : ℝ) / 2 by exact_mod_cast hrcz)
  have hReal := ForceField.EwaldBounds.ewaldRealLatticeTail_bound p r hpos hkeR halphaPos hrcR
    hrcxR hrcyR hrczR
  have hRecip := ForceField.EwaldBounds.ewaldRecipTailEnergy_bound p r res.kmax hpos hkeR halphaPos hk
  have hRecipAbs :
      |ForceField.EwaldBounds.ewaldRecipInfiniteEnergy p r - ForceField.Ewald.ewaldRecipEnergy p r| ≤
        ForceField.EwaldBounds.recipTruncBound p.box p.ke p.alpha (ForceField.EwaldBounds.qAbsSum p.charges) res.kmax := by
    rw [abs_of_nonneg hRecip.1]
    exact hRecip.2
  have hRealBd :
      ForceField.EwaldBounds.realFullBound
          p.box p.ke p.alpha p.rc (ForceField.EwaldBounds.qAbsSum p.charges) (ForceField.EwaldBounds.qSqSum p.charges) ≤
        (res.realBound : ℝ) := by
    rw [hbox, hke, halpha, hrc, hq1, hq2]
    exact hcert.2.2.2.2.1
  have hRecipBd :
      ForceField.EwaldBounds.recipTruncBound
          p.box p.ke p.alpha (ForceField.EwaldBounds.qAbsSum p.charges) res.kmax ≤
        (res.recipBound : ℝ) := by
    rw [hbox, hke, halpha, hq1]
    exact hcert.2.2.2.2.2
  have hTotalTol : (res.realBound : ℝ) + (res.recipBound : ℝ) ≤ (tol : ℝ) := by
    exact_mod_cast hcert.2.2.2.1
  exact ⟨(abs_add_le _ _).trans (add_le_add (hReal.trans hRealBd) (hRecipAbs.trans hRecipBd)), hTotalTol⟩

end AtomsLean.CertifiedBounds

end
