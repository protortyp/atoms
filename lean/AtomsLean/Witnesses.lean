module

public import AtomsLean.Basic
public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.LennardJones
public import AtomsLean.Verlet
public import AtomsLean.CellList
public import AtomsLean.NeighborList
public import AtomsLean.LJFloatError
public import AtomsLean.CertifiedBounds
public import AtomsLean.ForceField.Dihedrals
public import AtomsLean.ForceField.Ewald
public import AtomsLean.ForceField.EwaldBounds
public import AtomsLean.ForceField.SPME
public import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.Constants
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.Witnesses

open AtomsLean
open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Numerics

/-! ### Public Helper Definitions -/

def ljPairCoeffPtx {fmt : FloatFormat} (eps sig2 : Model fmt) (d : Vec3 (Model fmt)) :
    Model fmt :=
  let r2 := Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))
  let sr2 := Model.div sig2 r2
  let sr4 := Model.mul sr2 sr2
  let sr6 := Model.mul sr2 sr4
  let sr12 := Model.mul sr6 sr6
  let t := Model.sub (Model.fma sr6 sr6 sr12) sr6
  let pref := Model.div (Model.mul eps (24 : Model fmt)) r2
  Model.mul pref t

/-! ### Private Combinators for Exact Small Integers & Finite `Model` Bounds -/

private theorem toReal_posMaxFinite_binary32_ge_1e6 :
    (1000000 : ℝ) ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary32) := by
  rw [Model.toReal_posMaxFinite_of_eq FloatFormat.binary32
    (significand := 16777215) (exponent := 104) (by decide) (by decide)]
  norm_num

private theorem toReal_posMaxFinite_binary64_ge_1e6 :
    (1000000 : ℝ) ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary64) := by
  rw [Model.toReal_posMaxFinite_of_eq FloatFormat.binary64
    (significand := 9007199254740991) (exponent := 971) (by decide) (by decide)]
  calc
    (1000000 : ℝ) ≤ (9007199254740991 : ℝ) * 1 := by norm_num
    _ ≤ (9007199254740991 : ℝ) * (2 : ℝ) ^ (971 : ℤ) := by
      gcongr
      exact one_le_zpow₀ (by norm_num) (by norm_num)

private theorem toReal_posMaxFinite_ge_1e6 {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64) :
    (1000000 : ℝ) ≤ Model.toReal (Model.posMaxFinite fmt) := by
  rcases hfmt3264 with rfl | rfl
  · exact toReal_posMaxFinite_binary32_ge_1e6
  · exact toReal_posMaxFinite_binary64_ge_1e6

private theorem ieee_of_binary3264 {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64) :
    fmt.isIEEE = true := by
  rcases hfmt3264 with rfl | rfl
  · exact FloatFormat.isIEEE_binary32
  · exact FloatFormat.isIEEE_binary64

private theorem range_of_binary3264 {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64) :
    (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent := by
  rcases hfmt3264 with rfl | rfl <;> decide

private theorem fracWidth_ge_23 {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64) :
    23 ≤ fmt.fracWidth := by
  rcases hfmt3264 with rfl | rfl <;> decide

private theorem toReal_zero_exact (fmt : FloatFormat) :
    Model.isFinite (0 : Model fmt) = true ∧ Model.toReal (0 : Model fmt) = 0 := by
  rw [Model.zero_eq_posZero]
  exact ⟨Model.isFinite_posZero fmt, Model.toReal_posZero fmt⟩

private theorem toReal_one_exact (fmt : FloatFormat) :
    Model.isFinite (1 : Model fmt) = true ∧ Model.toReal (1 : Model fmt) = 1 := by
  rw [Model.one_eq_posOne]
  exact ⟨Model.isFinite_posOne fmt, Model.toReal_posOne fmt⟩

private theorem toReal_ofNat_exact {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    (n : ℕ) [Nat.AtLeastTwo n] (hn : n ≤ 100) :
    Model.isFinite (OfNat.ofNat n : Model fmt) = true ∧
      Model.toReal (OfNat.ofNat n : Model fmt) = (OfNat.ofNat n : ℝ) := by
  have hcast : (OfNat.ofNat n : Model fmt) = (n : Model fmt) := rfl
  rw [hcast, Model.natCast_def]
  have hfmt : fmt.isIEEE = true := ieee_of_binary3264 hfmt3264
  have hfw := fracWidth_ge_23 hfmt3264
  have hnLt : n < 2 ^ (fmt.fracWidth + 1) := by
    have h24 : (2 : ℕ) ^ 24 ≤ 2 ^ (fmt.fracWidth + 1) :=
      Nat.pow_le_pow_right (by omega) (by omega)
    omega
  have hexp : fmt.minSubnormalExponent ≤ 0 := by
    have := fmt.exponentBias_pos
    simp only [FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent,
      Int.ofNat_eq_natCast]
    omega
  have hd : ({ negative := false, significand := n, exponent := 0 } : FloatLib.Numerics.Dyadic).toReal =
      (n : ℝ) := by
    simp [FloatLib.Numerics.Dyadic.toReal, FloatLib.Numerics.Dyadic.signedSignificand]
  have hnR : (n : ℝ) ≤ (1000000 : ℝ) := by
    exact_mod_cast (by omega : n ≤ 1000000)
  have hbound :
      |({ negative := false, significand := n, exponent := 0 } : FloatLib.Numerics.Dyadic).toReal| ≤
        Model.toReal (Model.posMaxFinite fmt) := by
    rw [hd, abs_of_nonneg (Nat.cast_nonneg n)]
    exact hnR.trans (toReal_posMaxFinite_ge_1e6 hfmt3264)
  have hres := Model.roundDyadic_of_representable fmt hfmt
    { negative := false, significand := n, exponent := 0 } n 0 (by simp) hnLt hexp hbound
  refine ⟨hres.1, ?_⟩
  rw [hres.2, hd]
  rfl

private theorem unitRoundoff_le_one_div_1024 {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64) :
    Model.unitRoundoffAt fmt ≤ 1 / 1024 := by
  rcases hfmt3264 with rfl | rfl
  · rw [Model.unitRoundoffAt_eq]; norm_num [FloatFormat.binary32]
  · rw [Model.unitRoundoffAt_eq]; norm_num [FloatFormat.binary64]

private theorem underflowError_le_one_div_1024 {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64) :
    Model.underflowErrorAt fmt ≤ 1 / 1024 := by
  rcases hfmt3264 with rfl | rfl
  · rw [Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  · rw [Model.underflowErrorAt_eq]
    simp only [FloatFormat.binary64, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
    have hpow : ((2 : ℝ) ^ (-1075 : ℤ)) ≤ (2 : ℝ) ^ (-10 : ℤ) :=
      zpow_le_zpow_right₀ one_le_two (by norm_num)
    refine hpow.trans ?_
    norm_num

private theorem mul_fin_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {x y : Model fmt} {bx by_ : ℝ}
    (hx : Model.isFinite x = true ∧ |Model.toReal x| ≤ bx)
    (hy : Model.isFinite y = true ∧ |Model.toReal y| ≤ by_)
    (hbx : 0 ≤ bx) (hby : 0 ≤ by_)
    (hb : bx * by_ ≤ 1000000) :
    Model.isFinite (Model.mul x y) = true ∧
      |Model.toReal (Model.mul x y)| ≤ (1 + 1 / 1024) * (bx * by_) + 1 / 1024 := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have hmax := toReal_posMaxFinite_ge_1e6 hfmt3264
  have hmulAbs : |Model.toReal x| * |Model.toReal y| ≤ Model.toReal (Model.posMaxFinite fmt) :=
    (mul_le_mul hx.2 hy.2 (abs_nonneg _) hbx).trans (hb.trans hmax)
  have hfin : Model.isFinite (Model.mul x y) = true :=
    Model.isFinite_mul_of_abs_mul_le_posMaxFinite x y hfmt hx.1 hy.1 hmulAbs
  obtain ⟨δ, η, hEq, hδ, hη, _⟩ := Model.toReal_mul_standardModel x y hfmt hfin
  have hu := unitRoundoff_le_one_div_1024 hfmt3264
  have hηLe := underflowError_le_one_div_1024 hfmt3264
  have h1δ : |1 + δ| ≤ 1 + 1 / 1024 := by
    have : |1 + δ| ≤ 1 + |δ| := (abs_add_le 1 δ).trans_eq (by norm_num)
    linarith
  have hxy : |Model.toReal x * Model.toReal y| ≤ bx * by_ := by
    rw [abs_mul]; exact mul_le_mul hx.2 hy.2 (abs_nonneg _) hbx
  have habs : |Model.toReal (Model.mul x y)| ≤ (1 + 1 / 1024) * (bx * by_) + 1 / 1024 := by
    rw [hEq]
    calc
      |Model.toReal x * Model.toReal y * (1 + δ) + η|
        ≤ |Model.toReal x * Model.toReal y| * |1 + δ| + |η| := by
          rw [← abs_mul]; exact abs_add_le _ _
      _ ≤ (bx * by_) * (1 + 1 / 1024) + (1 / 1024) :=
          add_le_add (mul_le_mul hxy h1δ (abs_nonneg _) (mul_nonneg hbx hby)) (hη.trans hηLe)
      _ = (1 + 1 / 1024) * (bx * by_) + 1 / 1024 := by ring
  exact ⟨hfin, habs⟩

private theorem sub_fin_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {x y : Model fmt} {bx by_ : ℝ}
    (hx : Model.isFinite x = true ∧ |Model.toReal x| ≤ bx)
    (hy : Model.isFinite y = true ∧ |Model.toReal y| ≤ by_)
    (hb : bx + by_ ≤ 1000000) :
    Model.isFinite (Model.sub x y) = true ∧
      |Model.toReal (Model.sub x y)| ≤ (1 + 1 / 1024) * (bx + by_) := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have hmax := toReal_posMaxFinite_ge_1e6 hfmt3264
  have hsubAbs : |Model.toReal x - Model.toReal y| ≤ Model.toReal (Model.posMaxFinite fmt) :=
    ((abs_sub_le _ 0 _).trans (by simpa using add_le_add hx.2 hy.2)).trans (hb.trans hmax)
  have hfin : Model.isFinite (Model.sub x y) = true :=
    Model.isFinite_sub_of_abs_toReal_sub_le_posMaxFinite x y hfmt hx.1 hy.1 hsubAbs
  obtain ⟨δ, hEq, hδ⟩ := Model.toReal_sub_eq_mul_one_add x y hfmt hfin
  have hu := unitRoundoff_le_one_div_1024 hfmt3264
  have h1δ : |1 + δ| ≤ 1 + 1 / 1024 := by
    have : |1 + δ| ≤ 1 + |δ| := (abs_add_le 1 δ).trans_eq (by norm_num)
    linarith
  have hdiff : |Model.toReal x - Model.toReal y| ≤ bx + by_ := by
    calc
      |Model.toReal x - Model.toReal y| ≤ |Model.toReal x| + |Model.toReal y| := by
        simpa using abs_sub_le (Model.toReal x) 0 (Model.toReal y)
      _ ≤ bx + by_ := add_le_add hx.2 hy.2
  have hbxby : 0 ≤ bx + by_ := (add_nonneg (abs_nonneg _) (abs_nonneg _)).trans (add_le_add hx.2 hy.2)
  have habs : |Model.toReal (Model.sub x y)| ≤ (1 + 1 / 1024) * (bx + by_) := by
    rw [hEq, abs_mul]
    calc
      |Model.toReal x - Model.toReal y| * |1 + δ|
        ≤ (bx + by_) * (1 + 1 / 1024) := mul_le_mul hdiff h1δ (abs_nonneg _) hbxby
      _ = (1 + 1 / 1024) * (bx + by_) := by ring
  exact ⟨hfin, habs⟩

private theorem add_fin_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {x y : Model fmt} {bx by_ : ℝ}
    (hx : Model.isFinite x = true ∧ |Model.toReal x| ≤ bx)
    (hy : Model.isFinite y = true ∧ |Model.toReal y| ≤ by_)
    (hb : bx + by_ ≤ 1000000) :
    Model.isFinite (Model.add x y) = true ∧
      |Model.toReal (Model.add x y)| ≤ (1 + 1 / 1024) * (bx + by_) := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have hmax := toReal_posMaxFinite_ge_1e6 hfmt3264
  have haddAbs : |Model.toReal x + Model.toReal y| ≤ Model.toReal (Model.posMaxFinite fmt) :=
    ((abs_add_le _ _).trans (add_le_add hx.2 hy.2)).trans (hb.trans hmax)
  have hfin : Model.isFinite (Model.add x y) = true :=
    Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite x y hfmt hx.1 hy.1 haddAbs
  obtain ⟨δ, hEq, hδ⟩ := Model.toReal_add_eq_mul_one_add x y hfmt hfin
  have hu := unitRoundoff_le_one_div_1024 hfmt3264
  have h1δ : |1 + δ| ≤ 1 + 1 / 1024 := by
    have : |1 + δ| ≤ 1 + |δ| := (abs_add_le 1 δ).trans_eq (by norm_num)
    linarith
  have hsum : |Model.toReal x + Model.toReal y| ≤ bx + by_ :=
    (abs_add_le _ _).trans (add_le_add hx.2 hy.2)
  have hbxby : 0 ≤ bx + by_ := (add_nonneg (abs_nonneg _) (abs_nonneg _)).trans (add_le_add hx.2 hy.2)
  have habs : |Model.toReal (Model.add x y)| ≤ (1 + 1 / 1024) * (bx + by_) := by
    rw [hEq, abs_mul]
    calc
      |Model.toReal x + Model.toReal y| * |1 + δ|
        ≤ (bx + by_) * (1 + 1 / 1024) := mul_le_mul hsum h1δ (abs_nonneg _) hbxby
      _ = (1 + 1 / 1024) * (bx + by_) := by ring
  exact ⟨hfin, habs⟩

private theorem div_fin_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {x y : Model fmt} {bx ly uy : ℝ}
    (hx : Model.isFinite x = true ∧ |Model.toReal x| ≤ bx)
    (hy : Model.isFinite y = true ∧ ly ≤ |Model.toReal y| ∧ |Model.toReal y| ≤ uy)
    (hbx : 0 ≤ bx) (hly : 0 < ly)
    (hb : bx / ly ≤ 1000000) :
    Model.isFinite (Model.div x y) = true ∧
      |Model.toReal (Model.div x y)| ≤ (1 + 1 / 1024) * (bx / ly) + 1 / 1024 := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have hmax := toReal_posMaxFinite_ge_1e6 hfmt3264
  have hyAbsPos : 0 < |Model.toReal y| := hly.trans_le hy.2.1
  have hy0 : Model.isZero y = false := by
    by_contra hzero
    have hyz : Model.isZero y = true := Bool.eq_true_of_not_eq_false hzero
    have hrz : Model.toReal y = 0 := Model.toReal_eq_zero_of_isZero y hyz
    simp [hrz] at hyAbsPos
  have hdivLe : |Model.toReal x / Model.toReal y| ≤ bx / ly := by
    rw [abs_div]
    exact div_le_div₀ hbx hx.2 hly hy.2.1
  have hdivAbs : |Model.toReal x / Model.toReal y| ≤ Model.toReal (Model.posMaxFinite fmt) :=
    hdivLe.trans (hb.trans hmax)
  have hfin : Model.isFinite (Model.div x y) = true :=
    Model.isFinite_div_of_abs_div_le_posMaxFinite x y hfmt hx.1 hy.1 hy0 hdivAbs
  obtain ⟨δ, η, hEq, hδ, hη, _⟩ := Model.toReal_div_standardModel x y hfmt hy.1 hfin
  have hu := unitRoundoff_le_one_div_1024 hfmt3264
  have hηLe := underflowError_le_one_div_1024 hfmt3264
  have h1δ : |1 + δ| ≤ 1 + 1 / 1024 := by
    have : |1 + δ| ≤ 1 + |δ| := (abs_add_le 1 δ).trans_eq (by norm_num)
    linarith
  have habs : |Model.toReal (Model.div x y)| ≤ (1 + 1 / 1024) * (bx / ly) + 1 / 1024 := by
    rw [hEq]
    calc
      |Model.toReal x / Model.toReal y * (1 + δ) + η|
        ≤ |Model.toReal x / Model.toReal y| * |1 + δ| + |η| := by
          rw [← abs_mul]; exact abs_add_le _ _
      _ ≤ (bx / ly) * (1 + 1 / 1024) + (1 / 1024) :=
          add_le_add (mul_le_mul hdivLe h1δ (abs_nonneg _) (div_nonneg hbx hly.le)) (hη.trans hηLe)
      _ = (1 + 1 / 1024) * (bx / ly) + 1 / 1024 := by ring
  exact ⟨hfin, habs⟩

private theorem fma_fin_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {x y z : Model fmt} {bx by_ bz : ℝ}
    (hx : Model.isFinite x = true ∧ |Model.toReal x| ≤ bx)
    (hy : Model.isFinite y = true ∧ |Model.toReal y| ≤ by_)
    (hz : Model.isFinite z = true ∧ |Model.toReal z| ≤ bz)
    (hbx : 0 ≤ bx) (hby : 0 ≤ by_) (hbz : 0 ≤ bz)
    (hb : bx * by_ + bz ≤ 1000000) :
    Model.isFinite (Model.fma x y z) = true ∧
      |Model.toReal (Model.fma x y z)| ≤ (1 + 1 / 1024) * (bx * by_ + bz) + 1 / 1024 := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have hmax := toReal_posMaxFinite_ge_1e6 hfmt3264
  have hfmaAbs : |Model.toReal x| * |Model.toReal y| + |Model.toReal z| ≤
      Model.toReal (Model.posMaxFinite fmt) :=
    (add_le_add (mul_le_mul hx.2 hy.2 (abs_nonneg _) hbx) hz.2).trans (hb.trans hmax)
  have hfin : Model.isFinite (Model.fma x y z) = true :=
    Model.isFinite_fma_of_abs_mul_add_le_posMaxFinite x y z hfmt hx.1 hy.1 hz.1 hfmaAbs
  obtain ⟨δ, η, hEq, hδ, hη, _⟩ := Model.toReal_fma_standardModel x y z hfmt hfin
  have hu := unitRoundoff_le_one_div_1024 hfmt3264
  have hηLe := underflowError_le_one_div_1024 hfmt3264
  have h1δ : |1 + δ| ≤ 1 + 1 / 1024 := by
    have : |1 + δ| ≤ 1 + |δ| := (abs_add_le 1 δ).trans_eq (by norm_num)
    linarith
  have htri : |Model.toReal x * Model.toReal y + Model.toReal z| ≤ bx * by_ + bz := by
    calc
      |Model.toReal x * Model.toReal y + Model.toReal z|
        ≤ |Model.toReal x| * |Model.toReal y| + |Model.toReal z| := by
          rw [← abs_mul]; exact abs_add_le _ _
      _ ≤ bx * by_ + bz := add_le_add (mul_le_mul hx.2 hy.2 (abs_nonneg _) hbx) hz.2
  have habs : |Model.toReal (Model.fma x y z)| ≤ (1 + 1 / 1024) * (bx * by_ + bz) + 1 / 1024 := by
    rw [hEq]
    calc
      |(Model.toReal x * Model.toReal y + Model.toReal z) * (1 + δ) + η|
        ≤ |Model.toReal x * Model.toReal y + Model.toReal z| * |1 + δ| + |η| := by
          rw [← abs_mul]; exact abs_add_le _ _
      _ ≤ (bx * by_ + bz) * (1 + 1 / 1024) + (1 / 1024) :=
          add_le_add (mul_le_mul htri h1δ (abs_nonneg _) (add_nonneg (mul_nonneg hbx hby) hbz))
            (hη.trans hηLe)
      _ = (1 + 1 / 1024) * (bx * by_ + bz) + 1 / 1024 := by ring
  exact ⟨hfin, habs⟩

private theorem round_down_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {q : Model fmt} {bq : ℝ}
    (hq : Model.isFinite q = true ∧ |Model.toReal q| ≤ bq) :
    Model.isFinite (Model.roundToIntegral q .down) = true ∧
      |Model.toReal (Model.roundToIntegral q .down)| ≤ bq + 1 := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have hrange := range_of_binary3264 hfmt3264
  have hfin := Model.isFinite_roundToIntegral hfmt hrange q .down hq.1
  have hr := Model.toReal_roundToIntegral_down hfmt hrange q hq.1
  have hfloor : |((⌊Model.toReal q⌋ : ℤ) : ℝ)| ≤ bq + 1 := by
    rw [abs_le]
    have h1 : (⌊Model.toReal q⌋ : ℝ) ≤ Model.toReal q := Int.floor_le (Model.toReal q)
    have h2 : Model.toReal q - 1 < (⌊Model.toReal q⌋ : ℝ) := Int.sub_one_lt_floor (Model.toReal q)
    have hqAbs := abs_le.mp hq.2
    constructor <;> linarith
  rw [← hr] at hfloor
  exact ⟨hfin, hfloor⟩

private theorem round_nearestAway_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {q : Model fmt} {bq : ℝ}
    (hq : Model.isFinite q = true ∧ |Model.toReal q| ≤ bq) :
    Model.isFinite (Model.roundToIntegral q .nearestAway) = true ∧
      |Model.toReal (Model.roundToIntegral q .nearestAway)| ≤ bq + 1 := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have hrange := range_of_binary3264 hfmt3264
  have hfin := Model.isFinite_roundToIntegral hfmt hrange q .nearestAway hq.1
  have hsub := Model.abs_toReal_roundToIntegral_nearestAway_sub_le hfmt hrange q hq.1
  have hle : |Model.toReal (Model.roundToIntegral q .nearestAway)| ≤ bq + 1 := by
    have htri : |Model.toReal (Model.roundToIntegral q .nearestAway)| ≤
        |Model.toReal (Model.roundToIntegral q .nearestAway) - Model.toReal q| + |Model.toReal q| := by
      simpa [sub_add_cancel] using abs_add_le
        (Model.toReal (Model.roundToIntegral q .nearestAway) - Model.toReal q) (Model.toReal q)
    linarith [hq.2, hsub]
  exact ⟨hfin, hle⟩

private theorem wrap1dModel_bound {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    {L x : Model fmt}
    (hL : Model.isFinite L = true ∧ 16 ≤ |Model.toReal L| ∧ |Model.toReal L| ≤ 16)
    (hx : Model.isFinite x = true ∧ |Model.toReal x| ≤ 2) :
    Model.isFinite (NeighborList.wrap1dModel L x) = true ∧
      |Model.toReal (NeighborList.wrap1dModel L x)| ≤ 200 := by
  have hL_ub : Model.isFinite L = true ∧ |Model.toReal L| ≤ 16 := ⟨hL.1, hL.2.2⟩
  have hq := div_fin_bound hfmt3264 hx hL (by norm_num) (by norm_num) (by norm_num)
  have hk := round_down_bound hfmt3264 hq
  have hLk := mul_fin_bound hfmt3264 hL_ub hk (by norm_num) (by norm_num) (by norm_num)
  have hw := sub_fin_bound hfmt3264 hx hLk (by norm_num)
  have hw' := add_fin_bound hfmt3264 hw hL_ub (by norm_num)
  have h0 := toReal_zero_exact fmt
  unfold NeighborList.wrap1dModel
  dsimp only
  split_ifs
  · exact ⟨h0.1, by rw [h0.2]; norm_num⟩
  · exact ⟨h0.1, by rw [h0.2]; norm_num⟩
  · exact ⟨hw'.1, hw'.2.trans (by norm_num)⟩
  · exact ⟨hw.1, hw.2.trans (by norm_num)⟩

private theorem verletOverflowCount_two_atoms_eq_zero
    (g : CellList.CellGrid) (cellApprox : Fin 2 → CellList.CellIdx)
    (accept : Fin 2 → Fin 2 → Prop) [DecidableRel accept]
    (hmin : g.minCells) :
    NeighborList.verletOverflowCount g cellApprox accept 2 = 0 := by
  rw [NeighborList.verletOverflowCount_eq_zero_iff]
  intro i
  have hnodup : (NeighborList.verletCandList g cellApprox accept i).Nodup :=
    NeighborList.verletCandList_nodup g hmin cellApprox accept i
  have hcard :
      (NeighborList.verletCandList g cellApprox accept i).length =
        (NeighborList.verletCandList g cellApprox accept i).toFinset.card :=
    (List.toFinset_card_of_nodup hnodup).symm
  rw [hcard]
  exact (Finset.card_le_univ _).trans_eq (Fintype.card_fin 2)

private theorem certifiedDeltaRound_cubic16_le (useDiv : Bool)
    {u η : ℝ} (hu0 : 0 ≤ u) (hu : u ≤ (2 : ℝ) ^ (-24 : ℤ))
    (hη0 : 0 ≤ η) (hη : η ≤ (2 : ℝ) ^ (-150 : ℤ)) :
    NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩ 3 2 u η useDiv ≤ 1 / 1000 := by
  have hmono : NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩ 3 2 u η useDiv ≤
      NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩ 3 2
        ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) useDiv := by
    unfold NeighborList.certifiedDeltaRound NeighborList.cellDeltaRound3D
      NeighborList.cellAxisDeltaRound NeighborList.wrapAxisErr
      NeighborList.cutoffDeltaRound NeighborList.minImageAxisErr
      NeighborList.minImageQuotScaledErr
    dsimp [PBC.Box.cubic]
    cases useDiv
    · simp only [Bool.false_eq_true, ↓reduceIte]; gcongr
    · simp only [↓reduceIte]; gcongr
  have h32 : NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩ 3 2
      ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) useDiv ≤ 1 / 1000 := by
    cases useDiv <;>
      · unfold NeighborList.certifiedDeltaRound NeighborList.cellDeltaRound3D
          NeighborList.cellAxisDeltaRound NeighborList.wrapAxisErr
          NeighborList.cutoffDeltaRound NeighborList.minImageAxisErr
          NeighborList.minImageQuotScaledErr
        dsimp [PBC.Box.cubic]
        norm_num
  exact hmono.trans h32

private theorem verletBuildFP_witness_hyps {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    (useDiv : Bool) :
    let boxM : PBC.Box (Model fmt) := PBC.Box.cubic 16
    let invBoxM : PBC.Box (Model fmt) := PBC.Box.cubic (Model.div 1 16)
    let g : CellList.CellGrid := ⟨4, 4, 4⟩
    let cfg : NeighborList.VerletConfig ℝ := ⟨2, 1, 1 / 1000⟩
    let rList2M : Model fmt := 9
    let pos : Fin 2 → Vec3 (Model fmt) := ![⟨1, 1, 1⟩, ⟨2, 1, 1⟩]
    cfg.valid (NeighborList.toRealBox boxM) g ∧
    NeighborList.certifiedDeltaRound (NeighborList.toRealBox boxM) g cfg.rList (2 : ℝ)
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) useDiv ≤ cfg.deltaRound ∧
    (Model.isFinite boxM.lx = true ∧ Model.isFinite boxM.ly = true ∧
      Model.isFinite boxM.lz = true) ∧
    (useDiv = false →
      (Model.isFinite invBoxM.lx = true ∧
        MixedError (Model.toReal invBoxM.lx) (1 / Model.toReal boxM.lx)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.ly = true ∧
        MixedError (Model.toReal invBoxM.ly) (1 / Model.toReal boxM.ly)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.lz = true ∧
        MixedError (Model.toReal invBoxM.lz) (1 / Model.toReal boxM.lz)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt))) ∧
    (Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (cfg.rList ^ 2)
        (4 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
    (∀ i : Fin 2,
      |Model.toReal (pos i).x| ≤ (2 : ℝ) ∧
      |Model.toReal (pos i).y| ≤ (2 : ℝ) ∧
      |Model.toReal (pos i).z| ≤ (2 : ℝ)) ∧
    (∀ i : Fin 2,
      let px := (pos i).x; let py := (pos i).y; let pz := (pos i).z
      Model.isFinite (Model.div px boxM.lx) = true ∧
      Model.isFinite (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down)) = true ∧
      Model.isFinite (Model.sub px (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (NeighborList.wrap1dModel boxM.lx px) (g.nx : Model fmt)) boxM.lx) = true ∧
      Model.isFinite (Model.div py boxM.ly) = true ∧
      Model.isFinite (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down)) = true ∧
      Model.isFinite (Model.sub py (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (NeighborList.wrap1dModel boxM.ly py) (g.ny : Model fmt)) boxM.ly) = true ∧
      Model.isFinite (Model.div pz boxM.lz) = true ∧
      Model.isFinite (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down)) = true ∧
      Model.isFinite (Model.sub pz (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (NeighborList.wrap1dModel boxM.lz pz) (g.nz : Model fmt)) boxM.lz) = true) ∧
    (∀ i j : Fin 2, i ≠ j →
      ‖PBC.minImage (NeighborList.toRealBox boxM)
          (NeighborList.toRealVec (pos i)) (NeighborList.toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      let dRaw : Vec3 (Model fmt) :=
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
      let qx := if useDiv then Model.div dRaw.x boxM.lx else Model.mul dRaw.x invBoxM.lx
      let qy := if useDiv then Model.div dRaw.y boxM.ly else Model.mul dRaw.y invBoxM.ly
      let qz := if useDiv then Model.div dRaw.z boxM.lz else Model.mul dRaw.z invBoxM.lz
      let d := NeighborList.minImageVecModel boxM invBoxM useDiv dRaw
      Model.isFinite dRaw.x = true ∧ Model.isFinite qx = true ∧ Model.isFinite d.x = true ∧
      Model.isFinite dRaw.y = true ∧ Model.isFinite qy = true ∧ Model.isFinite d.y = true ∧
      Model.isFinite dRaw.z = true ∧ Model.isFinite qz = true ∧ Model.isFinite d.z = true ∧
      Model.isFinite (NeighborList.dotPtxModel d) = true) ∧
    NeighborList.verletOverflowCount g
      (fun i => NeighborList.cellOfModel boxM g (pos i))
      (NeighborList.cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) 2 = 0 := by
  intro boxM invBoxM g cfg rList2M pos
  have hfmt := ieee_of_binary3264 hfmt3264
  have hrange := range_of_binary3264 hfmt3264
  have h1 := toReal_one_exact fmt
  have h2 := toReal_ofNat_exact hfmt3264 2 (by omega)
  have h4 := toReal_ofNat_exact hfmt3264 4 (by omega)
  have h9 := toReal_ofNat_exact hfmt3264 9 (by omega)
  have h16 := toReal_ofNat_exact hfmt3264 16 (by omega)
  have hBoxEq : NeighborList.toRealBox boxM = PBC.Box.cubic 16 := by
    simp [NeighborList.toRealBox, boxM, PBC.Box.cubic, h16.2]
  have hcfg : cfg.valid (NeighborList.toRealBox boxM) g := by
    rw [hBoxEq]
    dsimp [cfg, g]
    unfold NeighborList.VerletConfig.valid PBC.Box.pos CellList.CellGrid.minCells PBC.Box.cubic
    norm_num
  have huPos : 0 ≤ Model.unitRoundoffAt fmt := (Model.unitRoundoffAt_pos fmt).le
  have hηPos : 0 ≤ Model.underflowErrorAt fmt := (Model.underflowErrorAt_pos fmt).le
  have huLe24 : Model.unitRoundoffAt fmt ≤ (2 : ℝ) ^ (-24 : ℤ) := by
    rcases hfmt3264 with rfl | rfl
    · rw [Model.unitRoundoffAt_eq]; norm_num [FloatFormat.binary32]
    · rw [Model.unitRoundoffAt_eq]
      simp only [FloatFormat.binary64]
      exact zpow_le_zpow_right₀ one_le_two (by norm_num)
  have hηLe150 : Model.underflowErrorAt fmt ≤ (2 : ℝ) ^ (-150 : ℤ) := by
    rcases hfmt3264 with rfl | rfl
    · rw [Model.underflowErrorAt_eq]
      norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
    · rw [Model.underflowErrorAt_eq]
      simp only [FloatFormat.binary64, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
      exact zpow_le_zpow_right₀ one_le_two (by norm_num)
  have hcert : NeighborList.certifiedDeltaRound (NeighborList.toRealBox boxM) g cfg.rList (2 : ℝ)
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) useDiv ≤ cfg.deltaRound := by
    rw [hBoxEq]
    unfold NeighborList.VerletConfig.rList
    dsimp [g, cfg]
    norm_num only
    exact certifiedDeltaRound_cubic16_le useDiv huPos huLe24 hηPos hηLe150
  have hBoxFin : Model.isFinite boxM.lx = true ∧ Model.isFinite boxM.ly = true ∧
      Model.isFinite boxM.lz = true := ⟨h16.1, h16.1, h16.1⟩
  have h16Abs : Model.isFinite (16 : Model fmt) = true ∧
      (16 : ℝ) ≤ |Model.toReal (16 : Model fmt)| ∧ |Model.toReal (16 : Model fmt)| ≤ 16 := by
    rw [h16.2, abs_of_pos (by norm_num)]
    exact ⟨h16.1, le_rfl, le_rfl⟩
  have hinv1 := div_fin_bound hfmt3264 (bx := 1)
    ⟨h1.1, by rw [h1.2]; norm_num⟩ h16Abs (by norm_num) (by norm_num) (by norm_num)
  have hinvMix : MixedError (Model.toReal (Model.div (1 : Model fmt) 16)) (1 / Model.toReal (16 : Model fmt))
      (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt) := by
    have hx1 : MixedError (Model.toReal (1 : Model fmt)) 1 0 0 := by
      rw [h1.2]; exact MixedError.refl 1
    have hy16 : MixedError (Model.toReal (16 : Model fmt)) (Model.toReal (16 : Model fmt)) 0 0 :=
      MixedError.refl _
    have hdiv := Model.mixedError_toReal_div hfmt h16.1 hinv1.1 hx1 hy16 (by norm_num : (0 : ℝ) < 1)
    refine hdiv.mono ?_ ?_
    · have hu := huPos; nlinarith
    · have hη := hηPos
      have h0d : (1 + Model.unitRoundoffAt fmt) * ((0 : ℝ) / ((1 - 0) * |Model.toReal (16 : Model fmt)|)) +
          Model.underflowErrorAt fmt = Model.underflowErrorAt fmt := by ring
      rw [h0d]; linarith
  have hinvBox : useDiv = false →
      (Model.isFinite invBoxM.lx = true ∧
        MixedError (Model.toReal invBoxM.lx) (1 / Model.toReal boxM.lx)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.ly = true ∧
        MixedError (Model.toReal invBoxM.ly) (1 / Model.toReal boxM.ly)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.lz = true ∧
        MixedError (Model.toReal invBoxM.lz) (1 / Model.toReal boxM.lz)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) := by
    intro _
    exact ⟨⟨hinv1.1, hinvMix⟩, ⟨hinv1.1, hinvMix⟩, ⟨hinv1.1, hinvMix⟩⟩
  have hrList2 : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (cfg.rList ^ 2)
        (4 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt) := by
    refine ⟨h9.1, ?_⟩
    have hr9 : cfg.rList ^ 2 = 9 := by dsimp [cfg, NeighborList.VerletConfig.rList]; norm_num
    rw [hr9, show Model.toReal rList2M = 9 from h9.2]
    exact (MixedError.refl 9).mono (by linarith) (by linarith)
  have hpos : ∀ i : Fin 2,
      |Model.toReal (pos i).x| ≤ (2 : ℝ) ∧
      |Model.toReal (pos i).y| ≤ (2 : ℝ) ∧
      |Model.toReal (pos i).z| ≤ (2 : ℝ) := by
    intro i
    fin_cases i
    · dsimp [pos]; simp
    · dsimp [pos]; simp [h2.2]
  have hposFin : ∀ i : Fin 2,
      (Model.isFinite (pos i).x = true ∧ |Model.toReal (pos i).x| ≤ 2) ∧
      (Model.isFinite (pos i).y = true ∧ |Model.toReal (pos i).y| ≤ 2) ∧
      (Model.isFinite (pos i).z = true ∧ |Model.toReal (pos i).z| ≤ 2) := by
    intro i
    fin_cases i
    · exact ⟨⟨h1.1, by simp [pos]⟩, ⟨h1.1, by simp [pos]⟩, ⟨h1.1, by simp [pos]⟩⟩
    · exact ⟨⟨h2.1, by simp [pos, h2.2]⟩, ⟨h1.1, by simp [pos]⟩, ⟨h1.1, by simp [pos]⟩⟩
  have haxisCell : ∀ c : Model fmt,
      (Model.isFinite c = true ∧ |Model.toReal c| ≤ 2) →
      Model.isFinite (Model.div c 16) = true ∧
      Model.isFinite (Model.mul 16 (Model.roundToIntegral (Model.div c 16) .down)) = true ∧
      Model.isFinite (Model.sub c (Model.mul 16 (Model.roundToIntegral (Model.div c 16) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (NeighborList.wrap1dModel 16 c) (4 : Model fmt)) 16) = true := by
    intro c hc
    have hq := div_fin_bound hfmt3264 hc h16Abs (by norm_num) (by norm_num) (by norm_num)
    have hk := round_down_bound hfmt3264 hq
    have hLk := mul_fin_bound hfmt3264 (bx := 16) ⟨h16.1, by rw [h16.2]; norm_num⟩ hk (by norm_num) (by norm_num) (by norm_num)
    have hs := sub_fin_bound hfmt3264 hc hLk (by norm_num)
    have hw := wrap1dModel_bound hfmt3264 h16Abs hc
    have hwm := mul_fin_bound hfmt3264 (by_ := 4) hw ⟨h4.1, by rw [h4.2]; norm_num⟩ (by norm_num) (by norm_num) (by norm_num)
    have hwd := div_fin_bound hfmt3264 hwm h16Abs (by norm_num) (by norm_num) (by norm_num)
    exact ⟨hq.1, hLk.1, hs.1, hwd.1⟩
  have hcellFin : ∀ i : Fin 2,
      let px := (pos i).x; let py := (pos i).y; let pz := (pos i).z
      Model.isFinite (Model.div px boxM.lx) = true ∧
      Model.isFinite (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down)) = true ∧
      Model.isFinite (Model.sub px (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (NeighborList.wrap1dModel boxM.lx px) (g.nx : Model fmt)) boxM.lx) = true ∧
      Model.isFinite (Model.div py boxM.ly) = true ∧
      Model.isFinite (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down)) = true ∧
      Model.isFinite (Model.sub py (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (NeighborList.wrap1dModel boxM.ly py) (g.ny : Model fmt)) boxM.ly) = true ∧
      Model.isFinite (Model.div pz boxM.lz) = true ∧
      Model.isFinite (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down)) = true ∧
      Model.isFinite (Model.sub pz (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (NeighborList.wrap1dModel boxM.lz pz) (g.nz : Model fmt)) boxM.lz) = true := by
    intro i
    have hx := haxisCell (pos i).x (hposFin i).1
    have hy := haxisCell (pos i).y (hposFin i).2.1
    have hz := haxisCell (pos i).z (hposFin i).2.2
    exact ⟨hx.1, hx.2.1, hx.2.2.1, hx.2.2.2,
           hy.1, hy.2.1, hy.2.2.1, hy.2.2.2,
           hz.1, hz.2.1, hz.2.2.1, hz.2.2.2⟩
  have hcutFin : ∀ i j : Fin 2, i ≠ j →
      ‖PBC.minImage (NeighborList.toRealBox boxM)
          (NeighborList.toRealVec (pos i)) (NeighborList.toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      let dRaw : Vec3 (Model fmt) :=
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
      let qx := if useDiv then Model.div dRaw.x boxM.lx else Model.mul dRaw.x invBoxM.lx
      let qy := if useDiv then Model.div dRaw.y boxM.ly else Model.mul dRaw.y invBoxM.ly
      let qz := if useDiv then Model.div dRaw.z boxM.lz else Model.mul dRaw.z invBoxM.lz
      let d := NeighborList.minImageVecModel boxM invBoxM useDiv dRaw
      Model.isFinite dRaw.x = true ∧ Model.isFinite qx = true ∧ Model.isFinite d.x = true ∧
      Model.isFinite dRaw.y = true ∧ Model.isFinite qy = true ∧ Model.isFinite d.y = true ∧
      Model.isFinite dRaw.z = true ∧ Model.isFinite qz = true ∧ Model.isFinite d.z = true ∧
      Model.isFinite (NeighborList.dotPtxModel d) = true := by
    intro i j _ _
    have hrawAxis : ∀ a b : Model fmt,
        (Model.isFinite a = true ∧ |Model.toReal a| ≤ 2) →
        (Model.isFinite b = true ∧ |Model.toReal b| ≤ 2) →
        Model.isFinite (Model.sub b a) = true ∧ |Model.toReal (Model.sub b a)| ≤ 9 := by
      intro a b ha hb
      have hs := sub_fin_bound hfmt3264 hb ha (by norm_num)
      exact ⟨hs.1, hs.2.trans (by norm_num)⟩
    have hqAxis : ∀ dr : Model fmt,
        (Model.isFinite dr = true ∧ |Model.toReal dr| ≤ 9) →
        Model.isFinite (if useDiv then Model.div dr 16 else Model.mul dr (Model.div 1 16)) = true := by
      intro dr hdr
      cases useDiv
      · exact (mul_fin_bound hfmt3264 hdr hinv1 (by norm_num) (by norm_num) (by norm_num)).1
      · exact (div_fin_bound hfmt3264 hdr h16Abs (by norm_num) (by norm_num) (by norm_num)).1
    have hminAxis : ∀ dr : Model fmt,
        (Model.isFinite dr = true ∧ |Model.toReal dr| ≤ 9) →
        Model.isFinite (if useDiv then NeighborList.minImage1DDivModel 16 dr
          else NeighborList.minImage1DMulModel 16 (Model.div 1 16) dr) = true ∧
        |Model.toReal (if useDiv then NeighborList.minImage1DDivModel 16 dr
          else NeighborList.minImage1DMulModel 16 (Model.div 1 16) dr)| ≤ 120 := by
      intro dr hdr
      cases useDiv
      · unfold NeighborList.minImage1DMulModel
        have hq := mul_fin_bound hfmt3264 hdr hinv1 (by norm_num) (by norm_num) (by norm_num)
        have hr := round_nearestAway_bound hfmt3264 hq
        have hm := mul_fin_bound hfmt3264 (bx := 16) ⟨h16.1, by rw [h16.2]; norm_num⟩ hr (by norm_num) (by norm_num) (by norm_num)
        have hs := sub_fin_bound hfmt3264 hdr hm (by norm_num)
        exact ⟨hs.1, hs.2.trans (by norm_num)⟩
      · unfold NeighborList.minImage1DDivModel
        have hq := div_fin_bound hfmt3264 hdr h16Abs (by norm_num) (by norm_num) (by norm_num)
        have hr := round_nearestAway_bound hfmt3264 hq
        have hm := mul_fin_bound hfmt3264 (bx := 16) ⟨h16.1, by rw [h16.2]; norm_num⟩ hr (by norm_num) (by norm_num) (by norm_num)
        have hs := sub_fin_bound hfmt3264 hdr hm (by norm_num)
        exact ⟨hs.1, hs.2.trans (by norm_num)⟩
    have hrx := hrawAxis (pos i).x (pos j).x (hposFin i).1 (hposFin j).1
    have hry := hrawAxis (pos i).y (pos j).y (hposFin i).2.1 (hposFin j).2.1
    have hrz := hrawAxis (pos i).z (pos j).z (hposFin i).2.2 (hposFin j).2.2
    have hqx := hqAxis (Model.sub (pos j).x (pos i).x) hrx
    have hqy := hqAxis (Model.sub (pos j).y (pos i).y) hry
    have hqz := hqAxis (Model.sub (pos j).z (pos i).z) hrz
    have hdx := hminAxis (Model.sub (pos j).x (pos i).x) hrx
    have hdy := hminAxis (Model.sub (pos j).y (pos i).y) hry
    have hdz := hminAxis (Model.sub (pos j).z (pos i).z) hrz
    have hdy2 := mul_fin_bound hfmt3264 hdy hdy (by norm_num) (by norm_num) (by norm_num)
    have hdxy := fma_fin_bound hfmt3264 hdx hdx hdy2 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    have hdxyz := fma_fin_bound hfmt3264 hdz hdz hdxy (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    have hdxEq : (NeighborList.minImageVecModel boxM invBoxM useDiv
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩).x =
        if useDiv then NeighborList.minImage1DDivModel 16 (Model.sub (pos j).x (pos i).x)
        else NeighborList.minImage1DMulModel 16 (Model.div 1 16) (Model.sub (pos j).x (pos i).x) := by
      cases useDiv <;> rfl
    have hdyEq : (NeighborList.minImageVecModel boxM invBoxM useDiv
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩).y =
        if useDiv then NeighborList.minImage1DDivModel 16 (Model.sub (pos j).y (pos i).y)
        else NeighborList.minImage1DMulModel 16 (Model.div 1 16) (Model.sub (pos j).y (pos i).y) := by
      cases useDiv <;> rfl
    have hdzEq : (NeighborList.minImageVecModel boxM invBoxM useDiv
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩).z =
        if useDiv then NeighborList.minImage1DDivModel 16 (Model.sub (pos j).z (pos i).z)
        else NeighborList.minImage1DMulModel 16 (Model.div 1 16) (Model.sub (pos j).z (pos i).z) := by
      cases useDiv <;> rfl
    refine ⟨hrx.1, hqx, ?_, hry.1, hqy, ?_, hrz.1, hqz, ?_, ?_⟩
    · rw [hdxEq]; exact hdx.1
    · rw [hdyEq]; exact hdy.1
    · rw [hdzEq]; exact hdz.1
    · unfold NeighborList.dotPtxModel
      rw [hdxEq, hdyEq, hdzEq]
      exact hdxyz.1
  have hovf := verletOverflowCount_two_atoms_eq_zero g
    (fun i => NeighborList.cellOfModel boxM g (pos i))
    (NeighborList.cutoffAcceptPtx boxM invBoxM useDiv rList2M pos)
    ⟨by dsimp [g]; omega, by dsimp [g]; omega, by dsimp [g]; omega⟩
  exact ⟨hcfg, hcert, hBoxFin, hinvBox, hrList2, hpos, hcellFin, hcutFin, hovf⟩

private theorem verletBuildFP_witness_core {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    (useDiv : Bool) :
    let boxM : PBC.Box (Model fmt) := PBC.Box.cubic 16
    let invBoxM : PBC.Box (Model fmt) := PBC.Box.cubic (Model.div 1 16)
    let g : CellList.CellGrid := ⟨4, 4, 4⟩
    let cfg : NeighborList.VerletConfig ℝ := ⟨2, 1, 1 / 1000⟩
    let rList2M : Model fmt := 9
    let pos : Fin 2 → Vec3 (Model fmt) := ![⟨1, 1, 1⟩, ⟨2, 1, 1⟩]
    ∀ i j, i ≠ j →
      ‖PBC.minImage (NeighborList.toRealBox boxM)
          (NeighborList.toRealVec (pos i)) (NeighborList.toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      j ∈ NeighborList.verletStoredNeighbors g
        (fun k => NeighborList.cellOfModel boxM g (pos k))
        (NeighborList.cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) 2 i := by
  intro boxM invBoxM g cfg rList2M pos
  obtain ⟨hcfg, hcert, hBoxFin, hinvBox, hrList2, hpos, hcellFin, hcutFin, hovf⟩ :=
    verletBuildFP_witness_hyps hfmt3264 useDiv
  exact NeighborList.verletBuildFP_complete
    (ieee_of_binary3264 hfmt3264) (range_of_binary3264 hfmt3264)
    boxM invBoxM g useDiv cfg rList2M pos 2
    hcfg (by norm_num) hcert hBoxFin hinvBox hrList2 hpos hcellFin hcutFin hovf

private theorem ljPairPtx_witness_core {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    (d : Vec3 (Model fmt)) (d₀ : Vec3 ℝ)
    (hd : (d = ⟨2, 0, 0⟩ ∧ d₀ = ⟨2, 0, 0⟩) ∨ (d = ⟨0, 2, 0⟩ ∧ d₀ = ⟨0, 2, 0⟩)) :
    let out := LJFloatError.ljPairForcePtx (1 : Model fmt) 1 d
    let r2 := Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))
    let coeff := ljPairCoeffPtx (1 : Model fmt) 1 d
    Model.isFinite r2 = true ∧
    Model.isFinite coeff = true ∧
    |Model.toReal coeff| ≤ 16 ∧
    (Model.isFinite out.x = true ∧ |Model.toReal out.x| ≤ 50) ∧
    (Model.isFinite out.y = true ∧ |Model.toReal out.y| ≤ 50) ∧
    (Model.isFinite out.z = true ∧ |Model.toReal out.z| ≤ 50) ∧
    LJFloatError.IsLJPairCoeffEval fmt 1 1 d d₀ 0 coeff := by
  have hfmt := ieee_of_binary3264 hfmt3264
  have h0 := toReal_zero_exact fmt
  have h1 := toReal_one_exact fmt
  have h2 := toReal_ofNat_exact hfmt3264 2 (by omega)
  have h24 := toReal_ofNat_exact hfmt3264 24 (by omega)
  have hu0 : 0 ≤ Model.unitRoundoffAt fmt := (Model.unitRoundoffAt_pos fmt).le
  have hη0 : 0 ≤ Model.underflowErrorAt fmt := (Model.underflowErrorAt_pos fmt).le
  have hdxFin : Model.isFinite d.x = true ∧ |Model.toReal d.x| ≤ 2 := by
    rcases hd with ⟨rfl, _⟩ | ⟨rfl, _⟩
    · exact ⟨h2.1, by simp [h2.2]⟩
    · exact ⟨h0.1, by simp⟩
  have hdyFin : Model.isFinite d.y = true ∧ |Model.toReal d.y| ≤ 2 := by
    rcases hd with ⟨rfl, _⟩ | ⟨rfl, _⟩
    · exact ⟨h0.1, by simp⟩
    · exact ⟨h2.1, by simp [h2.2]⟩
  have hdzFin : Model.isFinite d.z = true ∧ |Model.toReal d.z| ≤ 2 := by
    rcases hd with ⟨rfl, _⟩ | ⟨rfl, _⟩ <;> exact ⟨h0.1, by simp⟩
  have hyy := mul_fin_bound hfmt3264 hdyFin hdyFin (by norm_num) (by norm_num) (by norm_num)
  have hxy := fma_fin_bound hfmt3264 hdxFin hdxFin hyy (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hr2 := fma_fin_bound hfmt3264 hdzFin hdzFin hxy (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h4le : (4 : ℝ) ≤ (2 : ℝ) ^ (fmt.fracWidth + 1) := by
    have := fracWidth_ge_23 hfmt3264
    exact_mod_cast (by
      have h2p : (2 : ℕ) ^ 24 ≤ 2 ^ (fmt.fracWidth + 1) := Nat.pow_le_pow_right (by omega) (by omega)
      omega : 4 ≤ 2 ^ (fmt.fracWidth + 1))
  have hr2_exact : Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = 4 ∧
      Vec3.normSq d₀ = 4 := by
    have hmul_yy : Model.toReal (Model.mul d.y d.y) = Model.toReal d.y * Model.toReal d.y := by
      rw [Model.toReal_mul_eq_roundAt d.y d.y hfmt hyy.1]
      rcases hd with ⟨rfl, _⟩ | ⟨rfl, _⟩
      · rw [h0.2, mul_zero, Model.roundAt_zero]
      · rw [h2.2]
        have h4eq : (2 : ℝ) * 2 = ((4 : ℤ) : ℝ) := by norm_num
        rw [h4eq, Model.roundAt_intCast_of_abs_le _ (by simpa using h4le)]
    have hfma_xy : Model.toReal (Model.fma d.x d.x (Model.mul d.y d.y)) =
        Model.toReal d.x * Model.toReal d.x + Model.toReal d.y * Model.toReal d.y := by
      rw [Model.toReal_fma_eq_roundAt d.x d.x (Model.mul d.y d.y) hfmt hxy.1, hmul_yy]
      rcases hd with ⟨rfl, _⟩ | ⟨rfl, _⟩
      · rw [h2.2, h0.2]
        have h4eq : (2 : ℝ) * 2 + 0 * 0 = ((4 : ℤ) : ℝ) := by norm_num
        rw [h4eq, Model.roundAt_intCast_of_abs_le _ (by simpa using h4le)]
      · rw [h0.2, h2.2]
        have h4eq : (0 : ℝ) * 0 + 2 * 2 = ((4 : ℤ) : ℝ) := by norm_num
        rw [h4eq, Model.roundAt_intCast_of_abs_le _ (by simpa using h4le)]
    have hr2v : Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = 4 := by
      rw [Model.toReal_fma_eq_roundAt d.z d.z _ hfmt hr2.1, hfma_xy]
      rcases hd with ⟨rfl, _⟩ | ⟨rfl, _⟩
      · rw [h0.2, h2.2]
        have h4eq : (0 : ℝ) * 0 + (2 * 2 + 0 * 0) = ((4 : ℤ) : ℝ) := by norm_num
        rw [h4eq, Model.roundAt_intCast_of_abs_le _ (by simpa using h4le)]
        norm_num
      · rw [h0.2, h2.2]
        have h4eq : (0 : ℝ) * 0 + (0 * 0 + 2 * 2) = ((4 : ℤ) : ℝ) := by norm_num
        rw [h4eq, Model.roundAt_intCast_of_abs_le _ (by simpa using h4le)]
        norm_num
    refine ⟨hr2v, ?_⟩
    rcases hd with ⟨_, rfl⟩ | ⟨_, rfl⟩ <;> simp [Vec3.normSq, Vec3.dot] <;> norm_num
  have hr2Abs : Model.isFinite (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = true ∧
      4 ≤ |Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y)))| ∧
      |Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y)))| ≤ 4 := by
    rw [hr2_exact.1, abs_of_pos (by norm_num)]
    exact ⟨hr2.1, le_rfl, le_rfl⟩
  have h1b : Model.isFinite (1 : Model fmt) = true ∧ |Model.toReal (1 : Model fmt)| ≤ 1 :=
    ⟨h1.1, by rw [h1.2]; norm_num⟩
  have h24b : Model.isFinite (24 : Model fmt) = true ∧ |Model.toReal (24 : Model fmt)| ≤ 24 :=
    ⟨h24.1, by rw [h24.2]; norm_num⟩
  have hsr2_raw := div_fin_bound hfmt3264 h1b hr2Abs (by norm_num) (by norm_num) (by norm_num)
  have hsr2 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) :=
    ⟨hsr2_raw.1, hsr2_raw.2.trans (by norm_num)⟩
  have hsr4_raw := mul_fin_bound hfmt3264 hsr2 hsr2 (by norm_num) (by norm_num) (by norm_num)
  have hsr4 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) :=
    ⟨hsr4_raw.1, hsr4_raw.2.trans (by norm_num)⟩
  have hsr6_raw := mul_fin_bound hfmt3264 hsr2 hsr4 (by norm_num) (by norm_num) (by norm_num)
  have hsr6 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) :=
    ⟨hsr6_raw.1, hsr6_raw.2.trans (by norm_num)⟩
  have hsr12_raw := mul_fin_bound hfmt3264 hsr6 hsr6 (by norm_num) (by norm_num) (by norm_num)
  have hsr12 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) :=
    ⟨hsr12_raw.1, hsr12_raw.2.trans (by norm_num)⟩
  have h2sr12_raw := fma_fin_bound hfmt3264 hsr6 hsr6 hsr12 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h2sr12 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 : ℝ) :=
    ⟨h2sr12_raw.1, h2sr12_raw.2.trans (by norm_num)⟩
  have ht_raw := sub_fin_bound hfmt3264 h2sr12 hsr6 (by norm_num)
  have ht : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (2 : ℝ) :=
    ⟨ht_raw.1, ht_raw.2.trans (by norm_num)⟩
  have heps24_raw := mul_fin_bound hfmt3264 h1b h24b (by norm_num) (by norm_num) (by norm_num)
  have heps24 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (25 : ℝ) :=
    ⟨heps24_raw.1, heps24_raw.2.trans (by norm_num)⟩
  have hpref_raw := div_fin_bound hfmt3264 heps24 hr2Abs (by norm_num) (by norm_num) (by norm_num)
  have hpref : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (7 : ℝ) :=
    ⟨hpref_raw.1, hpref_raw.2.trans (by norm_num)⟩
  have hcoeff_raw := mul_fin_bound hfmt3264 hpref ht (by norm_num) (by norm_num) (by norm_num)
  have hcoeff : Model.isFinite (ljPairCoeffPtx (1 : Model fmt) 1 d) = true ∧
      |Model.toReal (ljPairCoeffPtx (1 : Model fmt) 1 d)| ≤ (16 : ℝ) :=
    ⟨hcoeff_raw.1, hcoeff_raw.2.trans (by norm_num)⟩
  have hmpx := mul_fin_bound hfmt3264 hdxFin hcoeff (by norm_num) (by norm_num) (by norm_num)
  have hmpy := mul_fin_bound hfmt3264 hdyFin hcoeff (by norm_num) (by norm_num) (by norm_num)
  have hmpz := mul_fin_bound hfmt3264 hdzFin hcoeff (by norm_num) (by norm_num) (by norm_num)
  have h0b : Model.isFinite (0 : Model fmt) = true ∧ |Model.toReal (0 : Model fmt)| ≤ 0 :=
    ⟨h0.1, by rw [h0.2]; norm_num⟩
  have houtX := sub_fin_bound hfmt3264 h0b ⟨hmpx.1, hmpx.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have houtY := sub_fin_bound hfmt3264 h0b ⟨hmpy.1, hmpy.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have houtZ := sub_fin_bound hfmt3264 h0b ⟨hmpz.1, hmpz.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have hr2Mix : MixedError
      (Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))))
      (Vec3.normSq d₀)
      ((1 + Model.unitRoundoffAt fmt) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * 0 + 0 ^ 2) + Model.unitRoundoffAt fmt)) - 1)
      (3 * (1 + Model.unitRoundoffAt fmt) ^ 2 * Model.underflowErrorAt fmt) := by
    rw [hr2_exact.1, hr2_exact.2]
    refine (MixedError.refl 4).mono ?_ (by positivity)
    have h1u : 1 ≤ 1 + Model.unitRoundoffAt fmt := by linarith
    have hpow : 1 ≤ (1 + Model.unitRoundoffAt fmt) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt fmt) * (2 * 0 + 0 ^ 2) + Model.unitRoundoffAt fmt)) := by
      have : 1 ≤ (1 + Model.unitRoundoffAt fmt) ^ 2 := one_le_pow₀ h1u
      have : 1 ≤ 1 + ((1 + Model.unitRoundoffAt fmt) * (2 * 0 + 0 ^ 2) + Model.unitRoundoffAt fmt) := by
        linarith
      nlinarith
    linarith
  refine ⟨hr2.1, hcoeff.1, hcoeff.2,
    ⟨houtX.1, houtX.2.trans (by norm_num)⟩,
    ⟨houtY.1, houtY.2.trans (by norm_num)⟩,
    ⟨houtZ.1, houtZ.2.trans (by norm_num)⟩, ?_⟩
  exact ⟨_, _, _, _, _, _, _,
    hr2.1, hr2Mix, rfl, hsr2.1, rfl, hsr4.1, Or.inr rfl, hsr6.1, rfl, hsr12.1,
    Or.inr (Or.inr rfl), ht.1, Or.inr rfl, hpref.1, rfl, hcoeff.1⟩

private theorem d_exact_diff_binary3264 {fmt : FloatFormat}
    (hfmt3264 : fmt = .binary32 ∨ fmt = .binary64)
    (r_d : ℝ) (hrd : 0 ≤ r_d) :
    let d : Vec3 (Model fmt) := ⟨Model.sub 4 2, Model.sub 0 0, Model.sub 0 0⟩
    (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) 2 r_d 0) ∧
    (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) 0 r_d 0) ∧
    (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) 0 r_d 0) ∧
    Model.toReal d.x = 2 ∧ Model.toReal d.y = 0 ∧ Model.toReal d.z = 0 := by
  intro d
  have hfmt := ieee_of_binary3264 hfmt3264
  have h0 := toReal_zero_exact fmt
  have h2 := toReal_ofNat_exact hfmt3264 2 (by omega)
  have h4 := toReal_ofNat_exact hfmt3264 4 (by omega)
  have hxFin : Model.isFinite (Model.sub (4 : Model fmt) 2) = true :=
    (sub_fin_bound hfmt3264 (bx := 4) (by_ := 2) ⟨h4.1, by rw [h4.2]; norm_num⟩ ⟨h2.1, by rw [h2.2]; norm_num⟩
      (by norm_num)).1
  have hyFin : Model.isFinite (Model.sub (0 : Model fmt) 0) = true :=
    (sub_fin_bound hfmt3264 (bx := 0) (by_ := 0) ⟨h0.1, by rw [h0.2]; norm_num⟩ ⟨h0.1, by rw [h0.2]; norm_num⟩
      (by norm_num)).1
  have hxReal : Model.toReal (Model.sub (4 : Model fmt) 2) = 2 := by
    have h := Model.toReal_sub_eq_of_sterbenz (fmt := fmt) (x := 4) (y := 2) hfmt
      (by rw [h4.2]; norm_num) (by rw [h2.2]; norm_num)
      (by rw [h4.2, h2.2]; norm_num) (by rw [h4.2, h2.2]; norm_num)
    rw [h4.2, h2.2] at h
    norm_num at h
    exact h
  have hyReal : Model.toReal (Model.sub (0 : Model fmt) 0) = 0 := by
    have h := Model.toReal_sub_eq_of_sterbenz_of_same_sign (fmt := fmt) (x := 0) (y := 0)
      hfmt h0.1 h0.1 (by rw [h0.2]; norm_num) (by rw [h0.2]; norm_num) (by rw [h0.2]; norm_num)
    rw [h0.2] at h
    norm_num at h
    exact h
  refine ⟨⟨hxFin, ?_⟩, ⟨hyFin, ?_⟩, ⟨hyFin, ?_⟩, hxReal, hyReal, hyReal⟩
  · rw [hxReal]; exact (MixedError.refl 2).mono hrd le_rfl
  · rw [hyReal]; exact (MixedError.refl 0).mono hrd le_rfl
  · rw [hyReal]; exact (MixedError.refl 0).mono hrd le_rfl

private theorem vec3_norm_200 : ‖(⟨2, 0, 0⟩ : Vec3 ℝ)‖ = 2 := by
  have hsq : Vec3.normSq (⟨2, 0, 0⟩ : Vec3 ℝ) = 4 := by
    unfold Vec3.normSq Vec3.dot; norm_num
  rw [Vec3.norm_eq_norm]
  unfold Vec3.norm
  rw [hsq, show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

private theorem vec3_norm_020 : ‖(⟨0, 2, 0⟩ : Vec3 ℝ)‖ = 2 := by
  have hsq : Vec3.normSq (⟨0, 2, 0⟩ : Vec3 ℝ) = 4 := by
    unfold Vec3.normSq Vec3.dot; norm_num
  rw [Vec3.norm_eq_norm]
  unfold Vec3.norm
  rw [hsq, show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]

/-! ### 23 Closed Non-Vacuity Witness Theorems (`W-01`..`W-23`) -/

/-- `W-01`: Non-vacuity witness for `NeighborList.verletBuild_complete` (`N = 2`, cubic box `L = 12`). -/
theorem witness_verletBuild_complete :
    let box : PBC.Box ℝ := PBC.Box.cubic 12
    let g : CellList.CellGrid := ⟨3, 3, 3⟩
    let cfg : NeighborList.VerletConfig ℝ := ⟨5 / 2, 1 / 2, 1 / 1000⟩
    let ref : Fin 2 → Vec3 ℝ := ![⟨1, 1, 1⟩, ⟨2, 1, 1⟩]
    let cellApprox := fun i => CellList.cellOf box g (ref i)
    let accept : Fin 2 → Fin 2 → Prop :=
      fun i j => i ≠ j ∧ ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList
    ∀ i j, i ≠ j → ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound →
      j ∈ NeighborList.verletStoredNeighbors g cellApprox accept 2 i := by
  intro box g cfg ref cellApprox accept
  have hcfg : cfg.valid box g := by
    dsimp [cfg, g, box]
    unfold NeighborList.VerletConfig.valid PBC.Box.pos CellList.CellGrid.minCells PBC.Box.cubic
    norm_num
  have hcell : NeighborList.CellPerturbBound box g ref cellApprox cfg.deltaRound := by
    intro i
    refine ⟨ref i, ?_, rfl⟩
    have hself : PBC.minImage box (ref i) (ref i) = 0 := by
      unfold PBC.minImage PBC.minImageVec PBC.minImage1D
      simp [sub_self, PBC.symRound_zero]
      rfl
    rw [hself, norm_zero]
    dsimp [cfg]; norm_num
  have hcut : NeighborList.CutoffScreenBound box ref cfg.rList cfg.deltaRound accept := by
    intro i j hij hle
    refine ⟨hij, ?_⟩
    have hd0 : 0 ≤ cfg.deltaRound := by dsimp [cfg]; norm_num
    linarith
  have hovf : NeighborList.verletOverflowCount g cellApprox accept 2 = 0 :=
    verletOverflowCount_two_atoms_eq_zero g cellApprox accept
      (by unfold CellList.CellGrid.minCells; dsimp [g]; omega)
  exact NeighborList.verletBuild_complete box g cfg ref cellApprox accept 2 hcfg hcell hcut hovf

/-- `W-02`: Non-vacuity witness for `NeighborList.certifiedDeltaRound` in `binary32` (`useDiv = false`). -/
theorem witness_certifiedDeltaRound_binary32 :
    0 < NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        3 2 ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) false ∧
      NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        3 2 ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) false ≤ 1 / 1000 := by
  constructor
  · have hge : NeighborList.cellDeltaRound3D (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        2 ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) ≤
        NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩
          3 2 ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) false := by
      unfold NeighborList.certifiedDeltaRound; exact le_max_left _ _
    have hpos : 0 < NeighborList.cellDeltaRound3D (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        2 ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) := by
      unfold NeighborList.cellDeltaRound3D NeighborList.cellAxisDeltaRound NeighborList.wrapAxisErr
      dsimp [PBC.Box.cubic]
      positivity
    exact hpos.trans_le hge
  · exact certifiedDeltaRound_cubic16_le false (by positivity) le_rfl (by positivity) le_rfl

/-- `W-03`: Non-vacuity witness for `NeighborList.certifiedDeltaRound` in `binary64` (`useDiv = true`). -/
theorem witness_certifiedDeltaRound_binary64 :
    0 < NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        3 2 ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) true ∧
      NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        3 2 ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) true ≤ 1 / 1000 := by
  constructor
  · have hge : NeighborList.cellDeltaRound3D (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        2 ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) ≤
        NeighborList.certifiedDeltaRound (PBC.Box.cubic 16) ⟨4, 4, 4⟩
          3 2 ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) true := by
      unfold NeighborList.certifiedDeltaRound; exact le_max_left _ _
    have hpos : 0 < NeighborList.cellDeltaRound3D (PBC.Box.cubic 16) ⟨4, 4, 4⟩
        2 ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) := by
      unfold NeighborList.cellDeltaRound3D NeighborList.cellAxisDeltaRound NeighborList.wrapAxisErr
      dsimp [PBC.Box.cubic]
      positivity
    exact hpos.trans_le hge
  · exact certifiedDeltaRound_cubic16_le true (by positivity)
      (zpow_le_zpow_right₀ one_le_two (by norm_num)) (by positivity)
      (zpow_le_zpow_right₀ one_le_two (by norm_num))

/-- `W-04`: Non-vacuity witness for `NeighborList.verletBuildFP_complete` (`∀ useDiv : Bool`). -/
theorem witness_verletBuildFP_complete (useDiv : Bool) :
    let boxM : PBC.Box (Model FloatFormat.binary32) := PBC.Box.cubic 16
    let invBoxM : PBC.Box (Model FloatFormat.binary32) := PBC.Box.cubic (Model.div 1 16)
    let g : CellList.CellGrid := ⟨4, 4, 4⟩
    let cfg : NeighborList.VerletConfig ℝ := ⟨2, 1, 1 / 1000⟩
    let rList2M : Model FloatFormat.binary32 := 9
    let pos : Fin 2 → Vec3 (Model FloatFormat.binary32) := ![⟨1, 1, 1⟩, ⟨2, 1, 1⟩]
    ∀ i j, i ≠ j →
      ‖PBC.minImage (NeighborList.toRealBox boxM)
          (NeighborList.toRealVec (pos i)) (NeighborList.toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      j ∈ NeighborList.verletStoredNeighbors g
        (fun k => NeighborList.cellOfModel boxM g (pos k))
        (NeighborList.cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) 2 i :=
  verletBuildFP_witness_core (Or.inl rfl) useDiv

/-- `W-05`: Non-vacuity witness for `NeighborList.verletBuildFP_complete_binary32` (`useDiv = false`). -/
theorem witness_verletBuildFP_complete_binary32 :
    let boxM : PBC.Box (Model FloatFormat.binary32) := PBC.Box.cubic 16
    let invBoxM : PBC.Box (Model FloatFormat.binary32) := PBC.Box.cubic (Model.div 1 16)
    let g : CellList.CellGrid := ⟨4, 4, 4⟩
    let cfg : NeighborList.VerletConfig ℝ := ⟨2, 1, 1 / 1000⟩
    let rList2M : Model FloatFormat.binary32 := 9
    let pos : Fin 2 → Vec3 (Model FloatFormat.binary32) := ![⟨1, 1, 1⟩, ⟨2, 1, 1⟩]
    ∀ i j, i ≠ j →
      ‖PBC.minImage (NeighborList.toRealBox boxM)
          (NeighborList.toRealVec (pos i)) (NeighborList.toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      j ∈ NeighborList.verletStoredNeighbors g
        (fun k => NeighborList.cellOfModel boxM g (pos k))
        (NeighborList.cutoffAcceptPtx boxM invBoxM false rList2M pos) 2 i := by
  intro boxM invBoxM g cfg rList2M pos
  obtain ⟨hcfg, hcert, hBoxFin, hinvBox, hrList2, hpos, hcellFin, hcutFin, hovf⟩ :=
    verletBuildFP_witness_hyps (Or.inl rfl) false
  have hu32 : Model.unitRoundoffAt FloatFormat.binary32 = (2 : ℝ) ^ (-24 : ℤ) := by
    rw [Model.unitRoundoffAt_eq]; norm_num [FloatFormat.binary32]
  have hη32 : Model.underflowErrorAt FloatFormat.binary32 = (2 : ℝ) ^ (-150 : ℤ) := by
    rw [Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  rw [hu32, hη32] at hcert hinvBox hrList2
  exact NeighborList.verletBuildFP_complete_binary32
    boxM invBoxM g cfg rList2M pos 2
    hcfg (by norm_num) hcert hBoxFin (hinvBox rfl) hrList2 hpos hcellFin
    (fun i j hij hle => hcutFin i j hij hle) hovf

/-- `W-06`: Non-vacuity witness for `NeighborList.verletBuildFP_complete_binary64` (`useDiv = true`). -/
theorem witness_verletBuildFP_complete_binary64 :
    let boxM : PBC.Box (Model FloatFormat.binary64) := PBC.Box.cubic 16
    let invBoxM : PBC.Box (Model FloatFormat.binary64) := PBC.Box.cubic (Model.div 1 16)
    let g : CellList.CellGrid := ⟨4, 4, 4⟩
    let cfg : NeighborList.VerletConfig ℝ := ⟨2, 1, 1 / 1000⟩
    let rList2M : Model FloatFormat.binary64 := 9
    let pos : Fin 2 → Vec3 (Model FloatFormat.binary64) := ![⟨1, 1, 1⟩, ⟨2, 1, 1⟩]
    ∀ i j, i ≠ j →
      ‖PBC.minImage (NeighborList.toRealBox boxM)
          (NeighborList.toRealVec (pos i)) (NeighborList.toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      j ∈ NeighborList.verletStoredNeighbors g
        (fun k => NeighborList.cellOfModel boxM g (pos k))
        (NeighborList.cutoffAcceptPtx boxM invBoxM true rList2M pos) 2 i := by
  intro boxM invBoxM g cfg rList2M pos
  obtain ⟨hcfg, hcert, hBoxFin, _, hrList2, hpos, hcellFin, hcutFin, hovf⟩ :=
    verletBuildFP_witness_hyps (Or.inr rfl) true
  have hu64 : Model.unitRoundoffAt FloatFormat.binary64 = (2 : ℝ) ^ (-53 : ℤ) := by
    rw [Model.unitRoundoffAt_eq]; norm_num [FloatFormat.binary64]
  have hη64 : Model.underflowErrorAt FloatFormat.binary64 = (2 : ℝ) ^ (-1075 : ℤ) := by
    rw [Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary64, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  rw [hu64, hη64] at hcert hrList2
  exact NeighborList.verletBuildFP_complete_binary64
    boxM invBoxM g cfg rList2M pos 2
    hcfg (by norm_num) hcert hBoxFin hrList2 hpos hcellFin
    (fun i j hij hle => hcutFin i j hij hle) hovf

/-- `W-07`: Non-vacuity witness for `LJFloatError.ljPairForce_error_binary32`. -/
theorem witness_ljPairForce_error_binary32 :
    let d : Vec3 (Model FloatFormat.binary32) := ⟨2, 0, 0⟩
    let d₀ : Vec3 ℝ := ⟨2, 0, 0⟩
    ‖LJFloatError.toRealVec (LJFloatError.ljPairForcePtx 1 1 d) -
        LJFloatError.ljForceExact 1 1 d₀‖ ≤
      LJFloatError.ljForceErrorBound 1 3 1 1
        ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) 0 (2 * (2 : ℝ) ^ (-24 : ℤ)) := by
  intro d d₀
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h1 := toReal_one_exact FloatFormat.binary32
  have h2 := toReal_ofNat_exact (Or.inl rfl) 2 (by omega)
  have hcore := ljPairPtx_witness_core (Or.inl rfl) d d₀ (Or.inl ⟨rfl, rfl⟩)
  have heps : Model.isFinite (1 : Model .binary32) = true ∧
      Model.toReal (1 : Model .binary32) = (1 : ℝ) := h1
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) ((1 : ℝ) ^ 2)
        (2 * (2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono (by positivity) (by positivity)
  have hdExact : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x 0 0) ∧
      (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y 0 0) ∧
      (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z 0 0) := by
    refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
    · simp only [d, d₀, h2.2]; exact MixedError.refl 2
    · simp only [d, d₀, h0.2]; exact MixedError.refl 0
    · simp only [d, d₀, h0.2]; exact MixedError.refl 0
  have heval := LJFloatError.ljPairForcePtx_isEval FloatFormat.isIEEE_binary32 hdExact hcore.1
    ⟨hcore.2.2.2.1.1, hcore.2.2.2.2.1.1, hcore.2.2.2.2.2.1.1⟩
  exact LJFloatError.ljPairForce_error_binary32 (by norm_num)
    (by rw [vec3_norm_200]; norm_num) (by rw [vec3_norm_200]; norm_num)
    (by norm_num) (by norm_num) (by norm_num) heps hsig2 hdExact heval

/-- `W-08`: Non-vacuity witness for `LJFloatError.ljPairForce_error_binary64`. -/
theorem witness_ljPairForce_error_binary64 :
    let d : Vec3 (Model FloatFormat.binary64) := ⟨2, 0, 0⟩
    let d₀ : Vec3 ℝ := ⟨2, 0, 0⟩
    ‖LJFloatError.toRealVec (LJFloatError.ljPairForcePtx 1 1 d) -
        LJFloatError.ljForceExact 1 1 d₀‖ ≤
      LJFloatError.ljForceErrorBound 1 3 1 1
        ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) 0 (2 * (2 : ℝ) ^ (-53 : ℤ)) := by
  intro d d₀
  have h0 := toReal_zero_exact FloatFormat.binary64
  have h1 := toReal_one_exact FloatFormat.binary64
  have h2 := toReal_ofNat_exact (Or.inr rfl) 2 (by omega)
  have hcore := ljPairPtx_witness_core (Or.inr rfl) d d₀ (Or.inl ⟨rfl, rfl⟩)
  have heps : Model.isFinite (1 : Model .binary64) = true ∧
      Model.toReal (1 : Model .binary64) = (1 : ℝ) := h1
  have hsig2 : Model.isFinite (1 : Model .binary64) = true ∧
      MixedError (Model.toReal (1 : Model .binary64)) ((1 : ℝ) ^ 2)
        (2 * (2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono (by positivity) (by positivity)
  have hdExact : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x 0 0) ∧
      (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y 0 0) ∧
      (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z 0 0) := by
    refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
    · simp only [d, d₀, h2.2]; exact MixedError.refl 2
    · simp only [d, d₀, h0.2]; exact MixedError.refl 0
    · simp only [d, d₀, h0.2]; exact MixedError.refl 0
  have heval := LJFloatError.ljPairForcePtx_isEval FloatFormat.isIEEE_binary64 hdExact hcore.1
    ⟨hcore.2.2.2.1.1, hcore.2.2.2.2.1.1, hcore.2.2.2.2.2.1.1⟩
  have hunder64 : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-1075 : ℤ)) / (1 : ℝ) ^ 2 < 1 / 2 := by
    have hpow : (2 : ℝ) ^ (-1075 : ℤ) ≤ (2 : ℝ) ^ (-150 : ℤ) :=
      zpow_le_zpow_right₀ one_le_two (by norm_num)
    have hle : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-1075 : ℤ)) / (1 : ℝ) ^ 2 ≤
        (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-150 : ℤ)) / (1 : ℝ) ^ 2 := by
      gcongr
    have hlt : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-150 : ℤ)) / (1 : ℝ) ^ 2 < 1 / 2 := by
      norm_num
    linarith
  exact LJFloatError.ljPairForce_error_binary64 (by norm_num)
    (by rw [vec3_norm_200]; norm_num) (by rw [vec3_norm_200]; norm_num)
    (by norm_num) (by norm_num) hunder64 heps hsig2 hdExact heval

/-- `W-09`: Non-vacuity witness for `LJFloatError.ljPairForce_diffPos_error_binary32` (`d = pos[j] - pos[i]` via Sterbenz). -/
theorem witness_ljPairForce_diffPos_error_binary32 :
    let d : Vec3 (Model FloatFormat.binary32) := ⟨Model.sub 4 2, Model.sub 0 0, Model.sub 0 0⟩
    let d₀ : Vec3 ℝ := ⟨2, 0, 0⟩
    ‖LJFloatError.toRealVec (LJFloatError.ljPairForcePtx 1 1 d) -
        LJFloatError.ljForceExact 1 1 d₀‖ ≤
      LJFloatError.ljForceErrorBound 1 3 1 1
        ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ))
        ((2 : ℝ) ^ (-24 : ℤ)) (2 * (2 : ℝ) ^ (-24 : ℤ)) := by
  intro d d₀
  have h1 := toReal_one_exact FloatFormat.binary32
  have h24 := toReal_ofNat_exact (Or.inl rfl) 24 (by omega)
  have hdDiff := d_exact_diff_binary3264 (Or.inl rfl) ((2 : ℝ) ^ (-24 : ℤ)) (by positivity)
  have hsub42 : Model.toReal d.x = 2 := hdDiff.2.2.2.1
  have hsub00y : Model.toReal d.y = 0 := hdDiff.2.2.2.2.1
  have hsub00z : Model.toReal d.z = 0 := hdDiff.2.2.2.2.2
  have hdExact : (Model.isFinite d.x = true ∧ |Model.toReal d.x| ≤ 2) ∧
      (Model.isFinite d.y = true ∧ |Model.toReal d.y| ≤ 0) ∧
      (Model.isFinite d.z = true ∧ |Model.toReal d.z| ≤ 0) :=
    ⟨⟨hdDiff.1.1, by rw [hsub42]; norm_num⟩,
     ⟨hdDiff.2.1.1, by rw [hsub00y]; norm_num⟩,
     ⟨hdDiff.2.2.1.1, by rw [hsub00z]; norm_num⟩⟩
  have hyy := mul_fin_bound (Or.inl rfl) hdExact.2.1 hdExact.2.1 (by norm_num) (by norm_num) (by norm_num)
  have hxy := fma_fin_bound (Or.inl rfl) hdExact.1 hdExact.1 hyy (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hr2 := fma_fin_bound (Or.inl rfl) hdExact.2.2 hdExact.2.2 hxy (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hr2Exact : Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = 4 := by
    have h0y : Model.toReal (Model.mul d.y d.y) = 0 := by
      rw [Model.toReal_mul_eq_roundAt _ _ FloatFormat.isIEEE_binary32 hyy.1, hsub00y, mul_zero,
        Model.roundAt_zero]
    have h4xy : Model.toReal (Model.fma d.x d.x (Model.mul d.y d.y)) = 4 := by
      rw [Model.toReal_fma_eq_roundAt _ _ _ FloatFormat.isIEEE_binary32 hxy.1, hsub42, h0y]
      rw [show (2 : ℝ) * 2 + 0 = ((4 : ℤ) : ℝ) by norm_num]
      rw [Model.roundAt_intCast_of_abs_le _ (by norm_num [FloatFormat.binary32])]
      norm_num
    rw [Model.toReal_fma_eq_roundAt _ _ _ FloatFormat.isIEEE_binary32 hr2.1, hsub00z, h4xy]
    rw [show (0 : ℝ) * 0 + 4 = ((4 : ℤ) : ℝ) by norm_num]
    rw [Model.roundAt_intCast_of_abs_le _ (by norm_num [FloatFormat.binary32])]
    norm_num
  have hr2Abs : Model.isFinite (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = true ∧
      4 ≤ |Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y)))| ∧
      |Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y)))| ≤ 4 := by
    rw [hr2Exact, abs_of_pos (by norm_num)]; exact ⟨hr2.1, le_rfl, le_rfl⟩
  have h1b : Model.isFinite (1 : Model .binary32) = true ∧ |Model.toReal (1 : Model .binary32)| ≤ 1 :=
    ⟨h1.1, by rw [h1.2]; norm_num⟩
  have h24b : Model.isFinite (24 : Model .binary32) = true ∧ |Model.toReal (24 : Model .binary32)| ≤ 24 :=
    ⟨h24.1, by rw [h24.2]; norm_num⟩
  have hsr2_raw := div_fin_bound (Or.inl rfl) h1b hr2Abs (by norm_num) (by norm_num) (by norm_num)
  have hsr2 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr2_raw.1, hsr2_raw.2.trans (by norm_num)⟩
  have hsr4_raw := mul_fin_bound (Or.inl rfl) hsr2 hsr2 (by norm_num) (by norm_num) (by norm_num)
  have hsr4 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr4_raw.1, hsr4_raw.2.trans (by norm_num)⟩
  have hsr6_raw := mul_fin_bound (Or.inl rfl) hsr2 hsr4 (by norm_num) (by norm_num) (by norm_num)
  have hsr6 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr6_raw.1, hsr6_raw.2.trans (by norm_num)⟩
  have hsr12_raw := mul_fin_bound (Or.inl rfl) hsr6 hsr6 (by norm_num) (by norm_num) (by norm_num)
  have hsr12 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr12_raw.1, hsr12_raw.2.trans (by norm_num)⟩
  have h2sr12_raw := fma_fin_bound (Or.inl rfl) hsr6 hsr6 hsr12 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h2sr12 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 : ℝ) := ⟨h2sr12_raw.1, h2sr12_raw.2.trans (by norm_num)⟩
  have ht_raw := sub_fin_bound (Or.inl rfl) h2sr12 hsr6 (by norm_num)
  have ht : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (2 : ℝ) := ⟨ht_raw.1, ht_raw.2.trans (by norm_num)⟩
  have heps24_raw := mul_fin_bound (Or.inl rfl) h1b h24b (by norm_num) (by norm_num) (by norm_num)
  have heps24 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (25 : ℝ) := ⟨heps24_raw.1, heps24_raw.2.trans (by norm_num)⟩
  have hpref_raw := div_fin_bound (Or.inl rfl) heps24 hr2Abs (by norm_num) (by norm_num) (by norm_num)
  have hpref : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (7 : ℝ) := ⟨hpref_raw.1, hpref_raw.2.trans (by norm_num)⟩
  have hcoeff_raw := mul_fin_bound (Or.inl rfl) hpref ht (by norm_num) (by norm_num) (by norm_num)
  have hcoeff : Model.isFinite (ljPairCoeffPtx (1 : Model .binary32) 1 d) = true ∧
      |Model.toReal (ljPairCoeffPtx (1 : Model .binary32) 1 d)| ≤ (16 : ℝ) :=
    ⟨hcoeff_raw.1, hcoeff_raw.2.trans (by norm_num)⟩
  have hmpx := mul_fin_bound (Or.inl rfl) hdExact.1 hcoeff (by norm_num) (by norm_num) (by norm_num)
  have hmpy := mul_fin_bound (Or.inl rfl) hdExact.2.1 hcoeff (by norm_num) (by norm_num) (by norm_num)
  have hmpz := mul_fin_bound (Or.inl rfl) hdExact.2.2 hcoeff (by norm_num) (by norm_num) (by norm_num)
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h0b : Model.isFinite (0 : Model .binary32) = true ∧ |Model.toReal (0 : Model .binary32)| ≤ 0 :=
    ⟨h0.1, by rw [h0.2]; norm_num⟩
  have houtX := sub_fin_bound (Or.inl rfl) h0b ⟨hmpx.1, hmpx.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have houtY := sub_fin_bound (Or.inl rfl) h0b ⟨hmpy.1, hmpy.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have houtZ := sub_fin_bound (Or.inl rfl) h0b ⟨hmpz.1, hmpz.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have heval := LJFloatError.ljPairForcePtx_isEval FloatFormat.isIEEE_binary32 (d₀ := d₀)
    (r_d := (2 : ℝ) ^ (-24 : ℤ))
    ⟨hdDiff.1, hdDiff.2.1, hdDiff.2.2.1⟩ hr2.1 ⟨houtX.1, houtY.1, houtZ.1⟩
  have heps : Model.isFinite (1 : Model .binary32) = true ∧ Model.toReal (1 : Model .binary32) = 1 := h1
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) ((1 : ℝ) ^ 2)
        (2 * (2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono (by positivity) (by positivity)
  exact LJFloatError.ljPairForce_diffPos_error_binary32 (by norm_num)
    (by rw [vec3_norm_200]; norm_num) (by rw [vec3_norm_200]; norm_num)
    (by norm_num) (by norm_num) (by norm_num) heps hsig2
    ⟨hdDiff.1, hdDiff.2.1, hdDiff.2.2.1⟩ heval

/-- `W-10`: Non-vacuity witness for `LJFloatError.ljPairForce_diffPos_error_binary64` (`d = pos[j] - pos[i]` via Sterbenz). -/
theorem witness_ljPairForce_diffPos_error_binary64 :
    let d : Vec3 (Model FloatFormat.binary64) := ⟨Model.sub 4 2, Model.sub 0 0, Model.sub 0 0⟩
    let d₀ : Vec3 ℝ := ⟨2, 0, 0⟩
    ‖LJFloatError.toRealVec (LJFloatError.ljPairForcePtx 1 1 d) -
        LJFloatError.ljForceExact 1 1 d₀‖ ≤
      LJFloatError.ljForceErrorBound 1 3 1 1
        ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ))
        ((2 : ℝ) ^ (-53 : ℤ)) (2 * (2 : ℝ) ^ (-53 : ℤ)) := by
  intro d d₀
  have h1 := toReal_one_exact FloatFormat.binary64
  have h24 := toReal_ofNat_exact (Or.inr rfl) 24 (by omega)
  have hdDiff := d_exact_diff_binary3264 (Or.inr rfl) ((2 : ℝ) ^ (-53 : ℤ)) (by positivity)
  have hsub42 : Model.toReal d.x = 2 := hdDiff.2.2.2.1
  have hsub00y : Model.toReal d.y = 0 := hdDiff.2.2.2.2.1
  have hsub00z : Model.toReal d.z = 0 := hdDiff.2.2.2.2.2
  have hdExact : (Model.isFinite d.x = true ∧ |Model.toReal d.x| ≤ 2) ∧
      (Model.isFinite d.y = true ∧ |Model.toReal d.y| ≤ 0) ∧
      (Model.isFinite d.z = true ∧ |Model.toReal d.z| ≤ 0) :=
    ⟨⟨hdDiff.1.1, by rw [hsub42]; norm_num⟩,
     ⟨hdDiff.2.1.1, by rw [hsub00y]; norm_num⟩,
     ⟨hdDiff.2.2.1.1, by rw [hsub00z]; norm_num⟩⟩
  have hyy := mul_fin_bound (Or.inr rfl) hdExact.2.1 hdExact.2.1 (by norm_num) (by norm_num) (by norm_num)
  have hxy := fma_fin_bound (Or.inr rfl) hdExact.1 hdExact.1 hyy (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hr2 := fma_fin_bound (Or.inr rfl) hdExact.2.2 hdExact.2.2 hxy (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hr2Exact : Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = 4 := by
    have h0y : Model.toReal (Model.mul d.y d.y) = 0 := by
      rw [Model.toReal_mul_eq_roundAt _ _ FloatFormat.isIEEE_binary64 hyy.1, hsub00y, mul_zero,
        Model.roundAt_zero]
    have h4xy : Model.toReal (Model.fma d.x d.x (Model.mul d.y d.y)) = 4 := by
      rw [Model.toReal_fma_eq_roundAt _ _ _ FloatFormat.isIEEE_binary64 hxy.1, hsub42, h0y]
      rw [show (2 : ℝ) * 2 + 0 = ((4 : ℤ) : ℝ) by norm_num]
      rw [Model.roundAt_intCast_of_abs_le _ (by norm_num [FloatFormat.binary64])]
      norm_num
    rw [Model.toReal_fma_eq_roundAt _ _ _ FloatFormat.isIEEE_binary64 hr2.1, hsub00z, h4xy]
    rw [show (0 : ℝ) * 0 + 4 = ((4 : ℤ) : ℝ) by norm_num]
    rw [Model.roundAt_intCast_of_abs_le _ (by norm_num [FloatFormat.binary64])]
    norm_num
  have hr2Abs : Model.isFinite (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))) = true ∧
      4 ≤ |Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y)))| ∧
      |Model.toReal (Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y)))| ≤ 4 := by
    rw [hr2Exact, abs_of_pos (by norm_num)]; exact ⟨hr2.1, le_rfl, le_rfl⟩
  have h1b : Model.isFinite (1 : Model .binary64) = true ∧ |Model.toReal (1 : Model .binary64)| ≤ 1 :=
    ⟨h1.1, by rw [h1.2]; norm_num⟩
  have h24b : Model.isFinite (24 : Model .binary64) = true ∧ |Model.toReal (24 : Model .binary64)| ≤ 24 :=
    ⟨h24.1, by rw [h24.2]; norm_num⟩
  have hsr2_raw := div_fin_bound (Or.inr rfl) h1b hr2Abs (by norm_num) (by norm_num) (by norm_num)
  have hsr2 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr2_raw.1, hsr2_raw.2.trans (by norm_num)⟩
  have hsr4_raw := mul_fin_bound (Or.inr rfl) hsr2 hsr2 (by norm_num) (by norm_num) (by norm_num)
  have hsr4 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr4_raw.1, hsr4_raw.2.trans (by norm_num)⟩
  have hsr6_raw := mul_fin_bound (Or.inr rfl) hsr2 hsr4 (by norm_num) (by norm_num) (by norm_num)
  have hsr6 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr6_raw.1, hsr6_raw.2.trans (by norm_num)⟩
  have hsr12_raw := mul_fin_bound (Or.inr rfl) hsr6 hsr6 (by norm_num) (by norm_num) (by norm_num)
  have hsr12 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 / 2 : ℝ) := ⟨hsr12_raw.1, hsr12_raw.2.trans (by norm_num)⟩
  have h2sr12_raw := fma_fin_bound (Or.inr rfl) hsr6 hsr6 hsr12 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have h2sr12 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (1 : ℝ) := ⟨h2sr12_raw.1, h2sr12_raw.2.trans (by norm_num)⟩
  have ht_raw := sub_fin_bound (Or.inr rfl) h2sr12 hsr6 (by norm_num)
  have ht : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (2 : ℝ) := ⟨ht_raw.1, ht_raw.2.trans (by norm_num)⟩
  have heps24_raw := mul_fin_bound (Or.inr rfl) h1b h24b (by norm_num) (by norm_num) (by norm_num)
  have heps24 : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (25 : ℝ) := ⟨heps24_raw.1, heps24_raw.2.trans (by norm_num)⟩
  have hpref_raw := div_fin_bound (Or.inr rfl) heps24 hr2Abs (by norm_num) (by norm_num) (by norm_num)
  have hpref : Model.isFinite _ = true ∧ |Model.toReal _| ≤ (7 : ℝ) := ⟨hpref_raw.1, hpref_raw.2.trans (by norm_num)⟩
  have hcoeff_raw := mul_fin_bound (Or.inr rfl) hpref ht (by norm_num) (by norm_num) (by norm_num)
  have hcoeff : Model.isFinite (ljPairCoeffPtx (1 : Model .binary64) 1 d) = true ∧
      |Model.toReal (ljPairCoeffPtx (1 : Model .binary64) 1 d)| ≤ (16 : ℝ) :=
    ⟨hcoeff_raw.1, hcoeff_raw.2.trans (by norm_num)⟩
  have hmpx := mul_fin_bound (Or.inr rfl) hdExact.1 hcoeff (by norm_num) (by norm_num) (by norm_num)
  have hmpy := mul_fin_bound (Or.inr rfl) hdExact.2.1 hcoeff (by norm_num) (by norm_num) (by norm_num)
  have hmpz := mul_fin_bound (Or.inr rfl) hdExact.2.2 hcoeff (by norm_num) (by norm_num) (by norm_num)
  have h0 := toReal_zero_exact FloatFormat.binary64
  have h0b : Model.isFinite (0 : Model .binary64) = true ∧ |Model.toReal (0 : Model .binary64)| ≤ 0 :=
    ⟨h0.1, by rw [h0.2]; norm_num⟩
  have houtX := sub_fin_bound (Or.inr rfl) h0b ⟨hmpx.1, hmpx.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have houtY := sub_fin_bound (Or.inr rfl) h0b ⟨hmpy.1, hmpy.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have houtZ := sub_fin_bound (Or.inr rfl) h0b ⟨hmpz.1, hmpz.2.trans (by norm_num : _ ≤ (33 : ℝ))⟩ (by norm_num)
  have houtFin : let out := LJFloatError.ljPairForcePtx (1 : Model .binary64) 1 d
      Model.isFinite out.x = true ∧ Model.isFinite out.y = true ∧ Model.isFinite out.z = true := by
    dsimp [LJFloatError.ljPairForcePtx]
    dsimp [ljPairCoeffPtx] at houtX houtY houtZ
    exact ⟨houtX.1, houtY.1, houtZ.1⟩
  have heval := LJFloatError.ljPairForcePtx_isEval FloatFormat.isIEEE_binary64 (d₀ := d₀)
    (r_d := (2 : ℝ) ^ (-53 : ℤ))
    ⟨hdDiff.1, hdDiff.2.1, hdDiff.2.2.1⟩ hr2.1 houtFin
  have heps : Model.isFinite (1 : Model .binary64) = true ∧ Model.toReal (1 : Model .binary64) = 1 := h1
  have hsig2 : Model.isFinite (1 : Model .binary64) = true ∧
      MixedError (Model.toReal (1 : Model .binary64)) ((1 : ℝ) ^ 2)
        (2 * (2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono (by positivity) (by positivity)
  have hunder64 : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-1075 : ℤ)) / (1 : ℝ) ^ 2 < 1 / 2 := by
    have hpow : (2 : ℝ) ^ (-1075 : ℤ) ≤ (2 : ℝ) ^ (-150 : ℤ) :=
      zpow_le_zpow_right₀ one_le_two (by norm_num)
    have hle : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-1075 : ℤ)) / (1 : ℝ) ^ 2 ≤
        (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-150 : ℤ)) / (1 : ℝ) ^ 2 := by
      gcongr
    have hlt : (3 * (1 + (2 : ℝ) ^ (-53 : ℤ)) ^ 2 * (2 : ℝ) ^ (-150 : ℤ)) / (1 : ℝ) ^ 2 < 1 / 2 := by
      norm_num
    linarith
  exact LJFloatError.ljPairForce_diffPos_error_binary64 (by norm_num)
    (by rw [vec3_norm_200]; norm_num) (by rw [vec3_norm_200]; norm_num)
    (by norm_num) (by norm_num) hunder64 heps hsig2
    ⟨hdDiff.1, hdDiff.2.1, hdDiff.2.2.1⟩ heval

/-- `W-11`: Non-vacuity witness for `LJFloatError.ljPairForcePtx_error`. -/
theorem witness_ljPairForcePtx_error :
    let d : Vec3 (Model FloatFormat.binary32) := ⟨2, 0, 0⟩
    let d₀ : Vec3 ℝ := ⟨2, 0, 0⟩
    ‖LJFloatError.toRealVec (LJFloatError.ljPairForcePtx 1 1 d) -
        LJFloatError.ljForceExact 1 1 d₀‖ ≤
      LJFloatError.ljForceErrorBound 1 3 1 1
        (Model.unitRoundoffAt FloatFormat.binary32)
        (Model.underflowErrorAt FloatFormat.binary32) 0 0 := by
  intro d d₀
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h1 := toReal_one_exact FloatFormat.binary32
  have h2 := toReal_ofNat_exact (Or.inl rfl) 2 (by omega)
  have h24 := toReal_ofNat_exact (Or.inl rfl) 24 (by omega)
  have hcore := ljPairPtx_witness_core (Or.inl rfl) d d₀ (Or.inl ⟨rfl, rfl⟩)
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) ((1 : ℝ) ^ 2) 0
        (Model.underflowErrorAt FloatFormat.binary32) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono le_rfl (Model.underflowErrorAt_pos _).le
  have hdExact : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x 0 0) ∧
      (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y 0 0) ∧
      (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z 0 0) := by
    refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
    · simp only [d, d₀, h2.2]; exact MixedError.refl 2
    · simp only [d, d₀, h0.2]; exact MixedError.refl 0
    · simp only [d, d₀, h0.2]; exact MixedError.refl 0
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) * (2 * 0 + 0 ^ 2) +
          Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
        (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
          Model.underflowErrorAt FloatFormat.binary32) / (1 : ℝ) ^ 2 < 1 := by
    rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  exact LJFloatError.ljPairForcePtx_error FloatFormat.isIEEE_binary32 h2 h24
    (by norm_num) (by rw [vec3_norm_200]; norm_num) (by rw [vec3_norm_200]; norm_num)
    (by norm_num) (by norm_num) le_rfl le_rfl h1 hsig2 hdExact hu hcore.1
    ⟨hcore.2.2.2.1.1, hcore.2.2.2.2.1.1, hcore.2.2.2.2.2.1.1⟩

/-- `W-12`: Non-vacuity witness for `LJFloatError.ljTotalForce_error` (`M = 2` neighbors). -/
theorem witness_ljTotalForce_error :
    let d : Fin 2 → Vec3 (Model FloatFormat.binary32) := ![⟨2, 0, 0⟩, ⟨0, 2, 0⟩]
    let d₀ : Fin 2 → Vec3 ℝ := ![⟨2, 0, 0⟩, ⟨0, 2, 0⟩]
    let f : Fin 2 → Vec3 (Model FloatFormat.binary32) := fun m => LJFloatError.ljPairForcePtx 1 1 (d m)
    let total := Fin.foldl 2 (fun acc m => acc + f m) (0 : Vec3 (Model FloatFormat.binary32))
    let pairBound := LJFloatError.ljForceErrorBound 1 3 1 1
      (Model.unitRoundoffAt FloatFormat.binary32)
      (Model.underflowErrorAt FloatFormat.binary32) 0 0
    ‖LJFloatError.toRealVec total - ∑ m : Fin 2, LJFloatError.ljForceExact 1 1 (d₀ m)‖ ≤
      LJFloatError.ljMultiForceErrorBound 2 1 1 1
        (Model.unitRoundoffAt FloatFormat.binary32) pairBound := by
  intro d d₀ f total pairBound
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h1 := toReal_one_exact FloatFormat.binary32
  have h2 := toReal_ofNat_exact (Or.inl rfl) 2 (by omega)
  have h24 := toReal_ofNat_exact (Or.inl rfl) 24 (by omega)
  have hd0_eq : d 0 = ⟨2, 0, 0⟩ := rfl
  have hd1_eq : d 1 = ⟨0, 2, 0⟩ := rfl
  have hd00_eq : d₀ 0 = ⟨2, 0, 0⟩ := rfl
  have hd01_eq : d₀ 1 = ⟨0, 2, 0⟩ := rfl
  have hc0 := ljPairPtx_witness_core (Or.inl rfl) (d 0) (d₀ 0) (Or.inl ⟨hd0_eq, hd00_eq⟩)
  have hc1 := ljPairPtx_witness_core (Or.inl rfl) (d 1) (d₀ 1) (Or.inr ⟨hd1_eq, hd01_eq⟩)
  have hexactBound : ∀ m : Fin 2,
      ‖LJFloatError.ljForceExact 1 1 (d₀ m)‖ ≤
        (24 * 1 / 1) * max (2 * (1 / 1 : ℝ) ^ 12) ((1 / 1 : ℝ) ^ 6) := by
    intro m
    refine LJFloatError.norm_ljForceExact_le (rMin := 1) (σ := 1) (ε := 1) (d₀ := d₀ m)
      (by norm_num) ?_ (by norm_num) (by norm_num)
    fin_cases m
    · rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num
    · rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨0, 2, 0⟩ from hd01_eq, vec3_norm_020]; norm_num
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) ((1 : ℝ) ^ 2) 0
        (Model.underflowErrorAt FloatFormat.binary32) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono le_rfl (Model.underflowErrorAt_pos _).le
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) * (2 * 0 + 0 ^ 2) +
          Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
        (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
          Model.underflowErrorAt FloatFormat.binary32) / (1 : ℝ) ^ 2 < 1 := by
    rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  have hdExact : ∀ m : Fin 2,
      (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x 0 0) ∧
      (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y 0 0) ∧
      (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z 0 0) := by
    intro m
    fin_cases m
    · refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 0).x) (d₀ 0).x 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [h2.2]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 0).y) (d₀ 0).y 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 0).z) (d₀ 0).z 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
    · refine ⟨⟨h0.1, ?_⟩, ⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 1).x) (d₀ 1).x 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 1).y) (d₀ 1).y 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [h2.2]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 1).z) (d₀ 1).z 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
  have hpairErr : ∀ m : Fin 2, ‖LJFloatError.toRealVec (f m) - LJFloatError.ljForceExact 1 1 (d₀ m)‖ ≤ pairBound := by
    intro m
    fin_cases m
    · exact LJFloatError.ljPairForcePtx_error FloatFormat.isIEEE_binary32 h2 h24
        (by norm_num) (by rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num)
        (by rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num)
        (by norm_num) (by norm_num) le_rfl le_rfl h1 hsig2 (hdExact 0) hu hc0.1
        ⟨hc0.2.2.2.1.1, hc0.2.2.2.2.1.1, hc0.2.2.2.2.2.1.1⟩
    · exact LJFloatError.ljPairForcePtx_error FloatFormat.isIEEE_binary32 h2 h24
        (by norm_num) (by rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨0, 2, 0⟩ from hd01_eq, vec3_norm_020]; norm_num)
        (by rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨0, 2, 0⟩ from hd01_eq, vec3_norm_020]; norm_num)
        (by norm_num) (by norm_num) le_rfl le_rfl h1 hsig2 (hdExact 1) hu hc1.1
        ⟨hc1.2.2.2.1.1, hc1.2.2.2.2.1.1, hc1.2.2.2.2.2.1.1⟩
  have htermFin : ∀ m : Fin 2,
      Model.isFinite (f m).x = true ∧ Model.isFinite (f m).y = true ∧ Model.isFinite (f m).z = true := by
    intro m
    fin_cases m
    · exact ⟨hc0.2.2.2.1.1, hc0.2.2.2.2.1.1, hc0.2.2.2.2.2.1.1⟩
    · exact ⟨hc1.2.2.2.1.1, hc1.2.2.2.2.1.1, hc1.2.2.2.2.2.1.1⟩
  have htermBound : ∀ m : Fin 2,
      |Model.toReal (f m).x| ≤ 50 ∧ |Model.toReal (f m).y| ≤ 50 ∧ |Model.toReal (f m).z| ≤ 50 := by
    intro m
    fin_cases m
    · exact ⟨hc0.2.2.2.1.2, hc0.2.2.2.2.1.2, hc0.2.2.2.2.2.1.2⟩
    · exact ⟨hc1.2.2.2.1.2, hc1.2.2.2.2.1.2, hc1.2.2.2.2.2.1.2⟩
  have hfold : total = ((0 : Vec3 (Model FloatFormat.binary32)) + f 0) + f 1 := by
    dsimp [total]
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last, Fin.foldl_zero]
    rfl
  have h0b : Model.isFinite (0 : Model .binary32) = true ∧ |Model.toReal (0 : Model .binary32)| ≤ 0 :=
    ⟨h0.1, by rw [h0.2]; norm_num⟩
  have hx1 := add_fin_bound (Or.inl rfl) h0b ⟨(htermFin 0).1, (htermBound 0).1⟩ (by norm_num)
  have hx2 := add_fin_bound (Or.inl rfl) hx1 ⟨(htermFin 1).1, (htermBound 1).1⟩ (by norm_num)
  have hy1 := add_fin_bound (Or.inl rfl) h0b ⟨(htermFin 0).2.1, (htermBound 0).2.1⟩ (by norm_num)
  have hy2 := add_fin_bound (Or.inl rfl) hy1 ⟨(htermFin 1).2.1, (htermBound 1).2.1⟩ (by norm_num)
  have hz1 := add_fin_bound (Or.inl rfl) h0b ⟨(htermFin 0).2.2, (htermBound 0).2.2⟩ (by norm_num)
  have hz2 := add_fin_bound (Or.inl rfl) hz1 ⟨(htermFin 1).2.2, (htermBound 1).2.2⟩ (by norm_num)
  have hfin : Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧ Model.isFinite total.z = true := by
    rw [hfold]
    exact ⟨hx2.1, hy2.1, hz2.1⟩
  have hpairNonneg : 0 ≤ pairBound := (norm_nonneg _).trans (hpairErr 0)
  exact LJFloatError.ljTotalForce_error FloatFormat.isIEEE_binary32
    (by norm_num) (by norm_num) (by norm_num) hpairNonneg
    hexactBound hpairErr htermFin hfin

/-- `W-13`: Non-vacuity witness for `LJFloatError.ljTotalForceFma_error` (SASS FMA contraction, `M = 2`). -/
theorem witness_ljTotalForceFma_error :
    let d : Fin 2 → Vec3 (Model FloatFormat.binary32) := ![⟨2, 0, 0⟩, ⟨0, 2, 0⟩]
    let d₀ : Fin 2 → Vec3 ℝ := ![⟨2, 0, 0⟩, ⟨0, 2, 0⟩]
    let coeff : Fin 2 → Model FloatFormat.binary32 := fun m => ljPairCoeffPtx 1 1 (d m)
    let total := Fin.foldl 2
      (fun acc m =>
        ⟨Model.fma (Model.neg (coeff m)) (d m).x acc.x,
         Model.fma (Model.neg (coeff m)) (d m).y acc.y,
         Model.fma (Model.neg (coeff m)) (d m).z acc.z⟩)
      (0 : Vec3 (Model FloatFormat.binary32))
    let pairBound := LJFloatError.ljForceErrorBound 1 3 1 1
      (Model.unitRoundoffAt FloatFormat.binary32)
      (Model.underflowErrorAt FloatFormat.binary32) 0 0
    ‖LJFloatError.toRealVec total - ∑ m : Fin 2, LJFloatError.ljForceExact 1 1 (d₀ m)‖ ≤
      LJFloatError.ljMultiForceErrorBound 2 1 1 1
        (Model.unitRoundoffAt FloatFormat.binary32) pairBound := by
  intro d d₀ coeff total pairBound
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h1 := toReal_one_exact FloatFormat.binary32
  have h2 := toReal_ofNat_exact (Or.inl rfl) 2 (by omega)
  have h24 := toReal_ofNat_exact (Or.inl rfl) 24 (by omega)
  have hd0_eq : d 0 = ⟨2, 0, 0⟩ := rfl
  have hd1_eq : d 1 = ⟨0, 2, 0⟩ := rfl
  have hd00_eq : d₀ 0 = ⟨2, 0, 0⟩ := rfl
  have hd01_eq : d₀ 1 = ⟨0, 2, 0⟩ := rfl
  have hc0 := ljPairPtx_witness_core (Or.inl rfl) (d 0) (d₀ 0) (Or.inl ⟨hd0_eq, hd00_eq⟩)
  have hc1 := ljPairPtx_witness_core (Or.inl rfl) (d 1) (d₀ 1) (Or.inr ⟨hd1_eq, hd01_eq⟩)
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) ((1 : ℝ) ^ 2) 0
        (Model.underflowErrorAt FloatFormat.binary32) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono le_rfl (Model.underflowErrorAt_pos _).le
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) * (2 * 0 + 0 ^ 2) +
          Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
        (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
          Model.underflowErrorAt FloatFormat.binary32) / (1 : ℝ) ^ 2 < 1 := by
    rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  have hdExact : ∀ m : Fin 2,
      (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x 0 0) ∧
      (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y 0 0) ∧
      (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z 0 0) := by
    intro m
    fin_cases m
    · refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 0).x) (d₀ 0).x 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [h2.2]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 0).y) (d₀ 0).y 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 0).z) (d₀ 0).z 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
    · refine ⟨⟨h0.1, ?_⟩, ⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 1).x) (d₀ 1).x 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 1).y) (d₀ 1).y 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [h2.2]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 1).z) (d₀ 1).z 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
  have hcoeffEval : ∀ m : Fin 2, LJFloatError.IsLJPairCoeffEval FloatFormat.binary32 1 1 (d m) (d₀ m) 0 (coeff m) := by
    intro m
    fin_cases m
    · exact hc0.2.2.2.2.2.2
    · exact hc1.2.2.2.2.2.2
  have hneg0 : Model.isFinite (Model.neg (coeff 0)) = true ∧ |Model.toReal (Model.neg (coeff 0))| ≤ 16 := by
    have hf : Model.isFinite (Model.neg (coeff 0)) = true := by rw [Model.isFinite_neg]; exact hc0.2.1
    refine ⟨hf, ?_⟩
    rw [Model.toReal_neg _ hc0.2.1, abs_neg]
    exact hc0.2.2.1
  have hneg1 : Model.isFinite (Model.neg (coeff 1)) = true ∧ |Model.toReal (Model.neg (coeff 1))| ≤ 16 := by
    have hf : Model.isFinite (Model.neg (coeff 1)) = true := by rw [Model.isFinite_neg]; exact hc1.2.1
    refine ⟨hf, ?_⟩
    rw [Model.toReal_neg _ hc1.2.1, abs_neg]
    exact hc1.2.2.1
  have h0b : Model.isFinite (0 : Model .binary32) = true ∧ |Model.toReal (0 : Model .binary32)| ≤ 0 :=
    ⟨h0.1, by rw [h0.2]; norm_num⟩
  have hx0 : Model.isFinite (d 0).x = true ∧ |Model.toReal (d 0).x| ≤ 2 := ⟨h2.1, by rw [hd0_eq]; dsimp; rw [h2.2]; norm_num⟩
  have hy0 : Model.isFinite (d 0).y = true ∧ |Model.toReal (d 0).y| ≤ 2 := ⟨h0.1, by rw [hd0_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hz0 : Model.isFinite (d 0).z = true ∧ |Model.toReal (d 0).z| ≤ 2 := ⟨h0.1, by rw [hd0_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hx1 : Model.isFinite (d 1).x = true ∧ |Model.toReal (d 1).x| ≤ 2 := ⟨h0.1, by rw [hd1_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hy1 : Model.isFinite (d 1).y = true ∧ |Model.toReal (d 1).y| ≤ 2 := ⟨h2.1, by rw [hd1_eq]; dsimp; rw [h2.2]; norm_num⟩
  have hz1 : Model.isFinite (d 1).z = true ∧ |Model.toReal (d 1).z| ≤ 2 := ⟨h0.1, by rw [hd1_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hfx1 := fma_fin_bound (Or.inl rfl) hneg0 hx0 h0b (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hfx2 := fma_fin_bound (Or.inl rfl) hneg1 hx1 hfx1 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hfy1 := fma_fin_bound (Or.inl rfl) hneg0 hy0 h0b (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hfy2 := fma_fin_bound (Or.inl rfl) hneg1 hy1 hfy1 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hfz1 := fma_fin_bound (Or.inl rfl) hneg0 hz0 h0b (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hfz2 := fma_fin_bound (Or.inl rfl) hneg1 hz1 hfz1 (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have hfold : total =
      ⟨Model.fma (Model.neg (coeff 1)) (d 1).x (Model.fma (Model.neg (coeff 0)) (d 0).x 0),
       Model.fma (Model.neg (coeff 1)) (d 1).y (Model.fma (Model.neg (coeff 0)) (d 0).y 0),
       Model.fma (Model.neg (coeff 1)) (d 1).z (Model.fma (Model.neg (coeff 0)) (d 0).z 0)⟩ := by
    dsimp [total]
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last, Fin.foldl_zero]
    rfl
  have hfin : Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧ Model.isFinite total.z = true := by
    rw [hfold]; exact ⟨hfx2.1, hfy2.1, hfz2.1⟩
  have hLo : ∀ m : Fin 2, (1 : ℝ) ≤ ‖d₀ m‖ := by
    intro m; fin_cases m
    · rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num
    · rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨0, 2, 0⟩ from hd01_eq, vec3_norm_020]; norm_num
  have hHi : ∀ m : Fin 2, ‖d₀ m‖ ≤ (3 : ℝ) := by
    intro m; fin_cases m
    · rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num
    · rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨0, 2, 0⟩ from hd01_eq, vec3_norm_020]; norm_num
  exact LJFloatError.ljTotalForceFma_error FloatFormat.isIEEE_binary32 h2 h24
    (by norm_num) hLo hHi (by norm_num) (by norm_num) le_rfl le_rfl h1 hsig2 hdExact hu hcoeffEval hfin

/-- `W-14`: Non-vacuity witness for `LJFloatError.ljTotalForceSubMul_error` (emitted PTX `sub(fi, mul(d, coeff))`, `M = 2`). -/
theorem witness_ljTotalForceSubMul_error :
    let d : Fin 2 → Vec3 (Model FloatFormat.binary32) := ![⟨2, 0, 0⟩, ⟨0, 2, 0⟩]
    let d₀ : Fin 2 → Vec3 ℝ := ![⟨2, 0, 0⟩, ⟨0, 2, 0⟩]
    let coeff : Fin 2 → Model FloatFormat.binary32 := fun m => ljPairCoeffPtx 1 1 (d m)
    let total := Fin.foldl 2
      (fun acc m =>
        ⟨Model.sub acc.x (Model.mul (d m).x (coeff m)),
         Model.sub acc.y (Model.mul (d m).y (coeff m)),
         Model.sub acc.z (Model.mul (d m).z (coeff m))⟩)
      (0 : Vec3 (Model FloatFormat.binary32))
    let pairBound := LJFloatError.ljForceErrorBound 1 3 1 1
      (Model.unitRoundoffAt FloatFormat.binary32)
      (Model.underflowErrorAt FloatFormat.binary32) 0 0
    ‖LJFloatError.toRealVec total - ∑ m : Fin 2, LJFloatError.ljForceExact 1 1 (d₀ m)‖ ≤
      LJFloatError.ljMultiForceErrorBound 2 1 1 1
        (Model.unitRoundoffAt FloatFormat.binary32) pairBound := by
  intro d d₀ coeff total pairBound
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h1 := toReal_one_exact FloatFormat.binary32
  have h2 := toReal_ofNat_exact (Or.inl rfl) 2 (by omega)
  have h24 := toReal_ofNat_exact (Or.inl rfl) 24 (by omega)
  have hd0_eq : d 0 = ⟨2, 0, 0⟩ := rfl
  have hd1_eq : d 1 = ⟨0, 2, 0⟩ := rfl
  have hd00_eq : d₀ 0 = ⟨2, 0, 0⟩ := rfl
  have hd01_eq : d₀ 1 = ⟨0, 2, 0⟩ := rfl
  have hc0 := ljPairPtx_witness_core (Or.inl rfl) (d 0) (d₀ 0) (Or.inl ⟨hd0_eq, hd00_eq⟩)
  have hc1 := ljPairPtx_witness_core (Or.inl rfl) (d 1) (d₀ 1) (Or.inr ⟨hd1_eq, hd01_eq⟩)
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) ((1 : ℝ) ^ 2) 0
        (Model.underflowErrorAt FloatFormat.binary32) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2, one_pow]
    exact (MixedError.refl 1).mono le_rfl (Model.underflowErrorAt_pos _).le
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) * (2 * 0 + 0 ^ 2) +
          Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
        (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
          Model.underflowErrorAt FloatFormat.binary32) / (1 : ℝ) ^ 2 < 1 := by
    rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  have hdExact : ∀ m : Fin 2,
      (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x 0 0) ∧
      (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y 0 0) ∧
      (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z 0 0) := by
    intro m
    fin_cases m
    · refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 0).x) (d₀ 0).x 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [h2.2]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 0).y) (d₀ 0).y 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 0).z) (d₀ 0).z 0 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
    · refine ⟨⟨h0.1, ?_⟩, ⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 1).x) (d₀ 1).x 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 1).y) (d₀ 1).y 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [h2.2]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 1).z) (d₀ 1).z 0 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; exact MixedError.refl 0
  have hcoeffEval : ∀ m : Fin 2, LJFloatError.IsLJPairCoeffEval FloatFormat.binary32 1 1 (d m) (d₀ m) 0 (coeff m) := by
    intro m
    fin_cases m
    · exact hc0.2.2.2.2.2.2
    · exact hc1.2.2.2.2.2.2
  have hc0b : Model.isFinite (coeff 0) = true ∧ |Model.toReal (coeff 0)| ≤ 16 := ⟨hc0.2.1, hc0.2.2.1⟩
  have hc1b : Model.isFinite (coeff 1) = true ∧ |Model.toReal (coeff 1)| ≤ 16 := ⟨hc1.2.1, hc1.2.2.1⟩
  have h0b : Model.isFinite (0 : Model .binary32) = true ∧ |Model.toReal (0 : Model .binary32)| ≤ 0 :=
    ⟨h0.1, by rw [h0.2]; norm_num⟩
  have hx0 : Model.isFinite (d 0).x = true ∧ |Model.toReal (d 0).x| ≤ 2 := ⟨h2.1, by rw [hd0_eq]; dsimp; rw [h2.2]; norm_num⟩
  have hy0 : Model.isFinite (d 0).y = true ∧ |Model.toReal (d 0).y| ≤ 2 := ⟨h0.1, by rw [hd0_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hz0 : Model.isFinite (d 0).z = true ∧ |Model.toReal (d 0).z| ≤ 2 := ⟨h0.1, by rw [hd0_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hx1 : Model.isFinite (d 1).x = true ∧ |Model.toReal (d 1).x| ≤ 2 := ⟨h0.1, by rw [hd1_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hy1 : Model.isFinite (d 1).y = true ∧ |Model.toReal (d 1).y| ≤ 2 := ⟨h2.1, by rw [hd1_eq]; dsimp; rw [h2.2]; norm_num⟩
  have hz1 : Model.isFinite (d 1).z = true ∧ |Model.toReal (d 1).z| ≤ 2 := ⟨h0.1, by rw [hd1_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hmx0 := mul_fin_bound (Or.inl rfl) hx0 hc0b (by norm_num) (by norm_num) (by norm_num)
  have hmx1 := mul_fin_bound (Or.inl rfl) hx1 hc1b (by norm_num) (by norm_num) (by norm_num)
  have hmy0 := mul_fin_bound (Or.inl rfl) hy0 hc0b (by norm_num) (by norm_num) (by norm_num)
  have hmy1 := mul_fin_bound (Or.inl rfl) hy1 hc1b (by norm_num) (by norm_num) (by norm_num)
  have hmz0 := mul_fin_bound (Or.inl rfl) hz0 hc0b (by norm_num) (by norm_num) (by norm_num)
  have hmz1 := mul_fin_bound (Or.inl rfl) hz1 hc1b (by norm_num) (by norm_num) (by norm_num)
  have hsx1 := sub_fin_bound (Or.inl rfl) h0b hmx0 (by norm_num)
  have hsx2 := sub_fin_bound (Or.inl rfl) hsx1 hmx1 (by norm_num)
  have hsy1 := sub_fin_bound (Or.inl rfl) h0b hmy0 (by norm_num)
  have hsy2 := sub_fin_bound (Or.inl rfl) hsy1 hmy1 (by norm_num)
  have hsz1 := sub_fin_bound (Or.inl rfl) h0b hmz0 (by norm_num)
  have hsz2 := sub_fin_bound (Or.inl rfl) hsz1 hmz1 (by norm_num)
  have hfold : total =
      ⟨Model.sub (Model.sub 0 (Model.mul (d 0).x (coeff 0))) (Model.mul (d 1).x (coeff 1)),
       Model.sub (Model.sub 0 (Model.mul (d 0).y (coeff 0))) (Model.mul (d 1).y (coeff 1)),
       Model.sub (Model.sub 0 (Model.mul (d 0).z (coeff 0))) (Model.mul (d 1).z (coeff 1))⟩ := by
    dsimp [total]
    rw [Fin.foldl_succ_last, Fin.foldl_succ_last, Fin.foldl_zero]
    rfl
  have hfin : Model.isFinite total.x = true ∧ Model.isFinite total.y = true ∧ Model.isFinite total.z = true := by
    rw [hfold]; exact ⟨hsx2.1, hsy2.1, hsz2.1⟩
  have hLo : ∀ m : Fin 2, (1 : ℝ) ≤ ‖d₀ m‖ := by
    intro m; fin_cases m
    · rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num
    · rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨0, 2, 0⟩ from hd01_eq, vec3_norm_020]; norm_num
  have hHi : ∀ m : Fin 2, ‖d₀ m‖ ≤ (3 : ℝ) := by
    intro m; fin_cases m
    · rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num
    · rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨0, 2, 0⟩ from hd01_eq, vec3_norm_020]; norm_num
  exact LJFloatError.ljTotalForceSubMul_error FloatFormat.isIEEE_binary32 h2 h24
    (by norm_num) hLo hHi (by norm_num) (by norm_num) le_rfl le_rfl h1 hsig2 hdExact hu hcoeffEval hfin

/-- `W-15`: Non-vacuity witness for `CertifiedBounds.ljForceErrorBoundCert_ge`. -/
theorem witness_ljForceErrorBoundCert_ge :
    LJFloatError.ljForceErrorBound
        ((1 : ℚ) : ℝ) ((3 : ℚ) : ℝ) ((1 : ℚ) : ℝ) ((1 : ℚ) : ℝ)
        (((2 : ℚ) ^ (-24 : ℤ) : ℚ) : ℝ) (((2 : ℚ) ^ (-150 : ℤ) : ℚ) : ℝ)
        (((2 : ℚ) ^ (-24 : ℤ) : ℚ) : ℝ) (((2 * (2 : ℚ) ^ (-24 : ℤ) : ℚ)) : ℝ) ≤
      (CertifiedBounds.ljForceErrorBoundCert
        1 3 1 1 ((2 : ℚ) ^ (-24 : ℤ)) ((2 : ℚ) ^ (-150 : ℤ))
        ((2 : ℚ) ^ (-24 : ℤ)) (2 * (2 : ℚ) ^ (-24 : ℤ)) 68 : ℝ) :=
  CertifiedBounds.ljForceErrorBoundCert_ge 1 3 1 1
    ((2 : ℚ) ^ (-24 : ℤ)) ((2 : ℚ) ^ (-150 : ℤ))
    ((2 : ℚ) ^ (-24 : ℤ)) (2 * (2 : ℚ) ^ (-24 : ℤ)) (by positivity) 68

/-- `W-16`: Non-vacuity witness for `CertifiedBounds.ljMultiForceErrorBoundCert_ge` (`M = 12`). -/
theorem witness_ljMultiForceErrorBoundCert_ge :
    let uQ : ℚ := (2 : ℚ) ^ (-24 : ℤ)
    let ηQ : ℚ := (2 : ℚ) ^ (-150 : ℤ)
    let pairCert : ℚ := CertifiedBounds.ljForceErrorBoundCert 1 3 1 1 uQ ηQ uQ (2 * uQ) 68
    LJFloatError.ljMultiForceErrorBound 12 1 1 1 (uQ : ℝ)
        (LJFloatError.ljForceErrorBound 1 3 1 1 (uQ : ℝ) (ηQ : ℝ) (uQ : ℝ) ((2 * uQ : ℚ) : ℝ)) ≤
      (CertifiedBounds.ljMultiForceErrorBoundCert 12 1 1 1 uQ pairCert : ℝ) := by
  simpa using CertifiedBounds.ljMultiForceErrorBoundCert_ge 12 1 1 1 ((2 : ℚ) ^ (-24 : ℤ))
    (by positivity) witness_ljForceErrorBoundCert_ge

/-- `W-17`: Non-vacuity witness for `CertifiedBounds.realFullBoundCert_ge`. -/
theorem witness_realFullBoundCert_ge :
    let box : PBC.Box ℚ := ⟨3, 3, 3⟩
    ForceField.EwaldBounds.realFullBound (CertifiedBounds.boxToReal box) 1 3 1 2 2 ≤
      (CertifiedBounds.realFullBoundCert box 1 3 1 2 2 14 22 80 : ℝ) := by
  simpa using CertifiedBounds.realFullBoundCert_ge ⟨3, 3, 3⟩ 1 3 1 2 2
    ⟨by norm_num [CertifiedBounds.boxToReal],
     by norm_num [CertifiedBounds.boxToReal],
     by norm_num [CertifiedBounds.boxToReal]⟩
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) 14 22 80

/-- `W-18`: Non-vacuity witness for `CertifiedBounds.recipSlabCert_ge`. -/
theorem witness_recipSlabCert_ge :
    let piI := CertifiedBounds.piBoundsCert 14
    let caLo : ℚ := (piI.lo / 9) ^ 2
    let gaussHi : ℚ := CertifiedBounds.gaussSum1DCert caLo piI.hi 80
    ForceField.EwaldBounds.recipSlabOf 1 27 2 3 ((Real.pi / 9) ^ 2)
        (ForceField.EwaldBounds.gaussSum1D ((Real.pi / 9) ^ 2) *
         ForceField.EwaldBounds.gaussSum1D ((Real.pi / 9) ^ 2)) 4 ≤
      (CertifiedBounds.recipSlabCert 1 27 2 3 caLo (gaussHi * gaussHi) piI.lo piI.hi 4 22 80 : ℝ) := by
  intro piI caLo gaussHi
  have hpi := CertifiedBounds.piBoundsCert_contains 14
  rw [Interval.containsReal_some_iff] at hpi
  have hpiLo : 0 < piI.lo := CertifiedBounds.piBoundsCert_lo_pos 14
  have hcaLo : 0 < caLo := by dsimp [caLo]; positivity
  have hca : (caLo : ℝ) ≤ (Real.pi / 9) ^ 2 := by
    dsimp [caLo]
    rw [Rat.cast_pow, Rat.cast_div]
    have hloNN : (0 : ℝ) ≤ (piI.lo : ℝ) / ((9 : ℚ) : ℝ) := by positivity
    exact pow_le_pow_left₀ hloNN (div_le_div_of_nonneg_right hpi.1 (by norm_num)) 2
  have hg : ForceField.EwaldBounds.gaussSum1D ((Real.pi / 9) ^ 2) ≤ (gaussHi : ℝ) :=
    CertifiedBounds.gaussSum1DCert_ge hcaLo hca hpi.2 80
  have hgNN : 0 ≤ ForceField.EwaldBounds.gaussSum1D ((Real.pi / 9) ^ 2) := by
    unfold ForceField.EwaldBounds.gaussSum1D; positivity
  have hother : ForceField.EwaldBounds.gaussSum1D ((Real.pi / 9) ^ 2) *
      ForceField.EwaldBounds.gaussSum1D ((Real.pi / 9) ^ 2) ≤ ((gaussHi * gaussHi : ℚ) : ℝ) := by
    rw [Rat.cast_mul]
    exact mul_le_mul hg hg hgNN (hgNN.trans hg)
  have hres := CertifiedBounds.recipSlabCert_ge (ke := 1) (vol := 27) (q1 := 2) (la := 3)
    4 (by norm_num) (by norm_num) (by norm_num)
    hcaLo hca (mul_nonneg hgNN hgNN) hother hpiLo hpi 22 80
  rw [Rat.cast_one, Rat.cast_ofNat] at hres
  exact hres

/-- `W-19`: Non-vacuity witness for `CertifiedBounds.recipTruncBoundCert_ge`. -/
theorem witness_recipTruncBoundCert_ge :
    let box : PBC.Box ℚ := ⟨3, 3, 3⟩
    ForceField.EwaldBounds.recipTruncBound (CertifiedBounds.boxToReal box) 1 3 2 (4, 4, 4) ≤
      (CertifiedBounds.recipTruncBoundCert box 1 3 2 (4, 4, 4) 14 22 80 : ℝ) := by
  simpa using CertifiedBounds.recipTruncBoundCert_ge ⟨3, 3, 3⟩ 1 3 2 (4, 4, 4)
    ⟨by norm_num [CertifiedBounds.boxToReal],
     by norm_num [CertifiedBounds.boxToReal],
     by norm_num [CertifiedBounds.boxToReal]⟩
    (by norm_num) (by norm_num) 14 22 80

/-- `W-20`: Non-vacuity witness for `ForceField.EwaldBounds.chooseEwaldParams_ewald_error_le` (`N = 2`). -/
theorem witness_chooseEwaldParams_ewald_error_le :
    let box : PBC.Box ℝ := ⟨3, 3, 3⟩
    let charges : Fin 2 → ℝ := ![1, -1]
    let chosen := ForceField.EwaldBounds.chooseEwaldParams box 1 (1 / 1000) 1
      (ForceField.EwaldBounds.qAbsSum charges) (ForceField.EwaldBounds.qSqSum charges)
    let p : ForceField.Ewald.EwaldParams 2 ℝ := {
      ke := 1
      alpha := chosen.1
      rc := 1
      box := box
      charges := charges
      excluded := fun _ _ => false
      is14 := fun _ _ => false
      scale14 := 0
      kVecs := ForceField.Ewald.boxKVecs chosen.2.1.1 chosen.2.1.2.1 chosen.2.1.2.2
      excPbc := false
      includeBackground := false
      includeDipole := false
      epsilonSurf := 1 }
    let r : Fin 2 → Vec3 ℝ := ![⟨0, 0, 0⟩, ⟨1, 0, 0⟩]
    |(ForceField.EwaldBounds.ewaldRealInfiniteEnergy p r - ForceField.Ewald.ewaldRealEnergy p r) +
        (ForceField.EwaldBounds.ewaldRecipInfiniteEnergy p r - ForceField.Ewald.ewaldRecipEnergy p r)| ≤
      chosen.2.2.1 + chosen.2.2.2 ∧
      chosen.2.2.1 + chosen.2.2.2 ≤ (1 / 1000 : ℝ) := by
  intro box charges chosen p r
  exact ForceField.EwaldBounds.chooseEwaldParams_ewald_error_le p r (1 / 1000)
    ⟨by norm_num, by norm_num, by norm_num⟩ (by norm_num) (by norm_num)
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) rfl rfl

/-- `W-21`: Non-vacuity witness for `CertifiedBounds.chooseEwaldParamsCert_ewald_error_le` (`N = 2`). -/
theorem witness_chooseEwaldParamsCert_ewald_error_le :
    let boxQ : PBC.Box ℚ := ⟨3, 3, 3⟩
    let res := CertifiedBounds.chooseEwaldParamsCert boxQ 1 (1 / 1000) 1 2 2 14 22 44 80 100000
    let p : ForceField.Ewald.EwaldParams 2 ℝ := {
      ke := 1
      alpha := (res.alpha : ℝ)
      rc := 1
      box := CertifiedBounds.boxToReal boxQ
      charges := ![1, -1]
      excluded := fun _ _ => false
      is14 := fun _ _ => false
      scale14 := 0
      kVecs := ForceField.Ewald.boxKVecs res.kmax.1 res.kmax.2.1 res.kmax.2.2
      excPbc := false
      includeBackground := false
      includeDipole := false
      epsilonSurf := 1 }
    let r : Fin 2 → Vec3 ℝ := ![⟨0, 0, 0⟩, ⟨1, 0, 0⟩]
    |(ForceField.EwaldBounds.ewaldRealInfiniteEnergy p r - ForceField.Ewald.ewaldRealEnergy p r) +
        (ForceField.EwaldBounds.ewaldRecipInfiniteEnergy p r - ForceField.Ewald.ewaldRecipEnergy p r)| ≤
      (res.realBound : ℝ) + (res.recipBound : ℝ) ∧
      (res.realBound : ℝ) + (res.recipBound : ℝ) ≤ ((1 / 1000 : ℚ) : ℝ) := by
  intro boxQ res p r
  have hq1 : ForceField.EwaldBounds.qAbsSum p.charges = ((2 : ℚ) : ℝ) := by
    unfold ForceField.EwaldBounds.qAbsSum
    dsimp [p]
    rw [Fin.sum_univ_two]
    norm_num
  have hq2 : ForceField.EwaldBounds.qSqSum p.charges = ((2 : ℚ) : ℝ) := by
    unfold ForceField.EwaldBounds.qSqSum
    dsimp [p]
    rw [Fin.sum_univ_two]
    norm_num
  exact CertifiedBounds.chooseEwaldParamsCert_ewald_error_le p r boxQ 1 (1 / 1000) 1 2 2
    14 22 44 80 100000 rfl
    ⟨by dsimp [p]; norm_num [CertifiedBounds.boxToReal],
     by dsimp [p]; norm_num [CertifiedBounds.boxToReal],
     by dsimp [p]; norm_num [CertifiedBounds.boxToReal]⟩
    (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    hq1 hq2 (by norm_num) rfl rfl

/-- `W-22`: Non-vacuity witness for `ForceField.Dihedrals.dihedralForce_eq_neg_grad` (`N = 4`). -/
theorem witness_dihedralForce_eq_neg_grad :
    let t : ForceField.Dihedrals.DihedralSpec 4 := ⟨0, 1, 2, 3, 2, 0, 1⟩
    let r : Fin 4 → Vec3 ℝ := ![⟨0, 1, 0⟩, ⟨0, 0, 0⟩, ⟨1, 0, 0⟩, ⟨1, 1, 1⟩]
    ∀ m : Fin 4,
      HasGradientAt
        (fun rm => ForceField.Dihedrals.totalDihedralEnergy [t] (Function.update r m rm))
        (-ForceField.Dihedrals.totalDihedralForce [t] r m) (r m) := by
  intro t r m
  refine ForceField.Dihedrals.dihedralForce_eq_neg_grad [t] r ?_ m
  intro s hs
  simp only [List.mem_singleton] at hs
  subst hs
  refine ⟨by decide, by decide, by decide, by decide, by decide, by decide, ?_, ?_⟩
  · have hcr : Vec3.cross (r t.j - r t.i) (r t.k - r t.j) = ⟨0, 0, 1⟩ := by
      ext <;> simp [t, r, Vec3.cross]
    rw [hcr]
    intro hzero
    have hsq : Vec3.normSq (⟨0, 0, 1⟩ : Vec3 ℝ) = 1 := by unfold Vec3.normSq Vec3.dot; norm_num
    have hn : Vec3.norm (⟨0, 0, 1⟩ : Vec3 ℝ) = 1 := by unfold Vec3.norm; rw [hsq]; norm_num
    linarith
  · have hcr : Vec3.cross (r t.k - r t.j) (r t.l - r t.k) = ⟨0, -1, 1⟩ := by
      ext <;> simp [t, r, Vec3.cross]
    rw [hcr]
    intro hzero
    have hsq : Vec3.normSq (⟨0, -1, 1⟩ : Vec3 ℝ) = 2 := by unfold Vec3.normSq Vec3.dot; norm_num
    have hpos : 0 < Vec3.norm (⟨0, -1, 1⟩ : Vec3 ℝ) := by unfold Vec3.norm; rw [hsq]; positivity
    linarith

/-- `W-23`: Non-vacuity witness for `ForceField.Ewald.ewaldForce_eq_neg_grad` (`N = 3` with exclusion `(0,1)` and 1–4 pair `(1,2)`). -/
theorem witness_ewaldForce_eq_neg_grad :
    let p : ForceField.Ewald.EwaldParams 3 ℝ := {
      ke := 1
      alpha := 1
      rc := 4
      box := ⟨10, 10, 10⟩
      charges := ![1, -2, 1]
      excluded := fun i j => decide ((i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0))
      is14 := fun i j => decide ((i = 1 ∧ j = 2) ∨ (i = 2 ∧ j = 1))
      scale14 := 1 / 2
      kVecs := [(1, 0, 0), (-1, 0, 0)]
      excPbc := true
      includeBackground := true
      includeDipole := true
      epsilonSurf := 1 }
    let r : Fin 3 → Vec3 ℝ := ![⟨0, 0, 0⟩, ⟨2, 0, 0⟩, ⟨0, 3, 0⟩]
    ∀ i : Fin 3,
      HasGradientAt (fun ri => ForceField.Ewald.ewaldEnergy p (Function.update r i ri))
        (-ForceField.Ewald.ewaldForce p r i) (r i) := by
  intro p r i
  have hmi1D_0 : PBC.minImage1D 10 0 = 0 := by
    unfold PBC.minImage1D PBC.symRound; norm_num
  have hmi01 : PBC.minImage p.box (r 0) (r 1) = ⟨2, 0, 0⟩ := by
    have h1 : PBC.minImage1D 10 2 = 2 := by
      unfold PBC.minImage1D PBC.symRound; norm_num
    ext <;> simp [PBC.minImage, PBC.minImageVec, p, r, h1, hmi1D_0]
  have hmi02 : PBC.minImage p.box (r 0) (r 2) = ⟨0, 3, 0⟩ := by
    have h3 : PBC.minImage1D 10 3 = 3 := by
      unfold PBC.minImage1D PBC.symRound; norm_num
    ext <;> simp [PBC.minImage, PBC.minImageVec, p, r, h3, hmi1D_0]
  have hmi12 : PBC.minImage p.box (r 1) (r 2) = ⟨-2, 3, 0⟩ := by
    have hm2 : PBC.minImage1D 10 (-2) = -2 := by
      unfold PBC.minImage1D PBC.symRound; norm_num
    have h3 : PBC.minImage1D 10 3 = 3 := by
      unfold PBC.minImage1D PBC.symRound; norm_num
    ext <;> simp [PBC.minImage, PBC.minImageVec, p, r, hm2, h3, hmi1D_0]
  have hmi10 : PBC.minImage p.box (r 1) (r 0) = -⟨2, 0, 0⟩ := by
    rw [PBC.minImage_neg p.box (r 0) (r 1), hmi01]
  have hmi20 : PBC.minImage p.box (r 2) (r 0) = -⟨0, 3, 0⟩ := by
    rw [PBC.minImage_neg p.box (r 0) (r 2), hmi02]
  have hmi21 : PBC.minImage p.box (r 2) (r 1) = -⟨-2, 3, 0⟩ := by
    rw [PBC.minImage_neg p.box (r 1) (r 2), hmi12]
  refine ForceField.Ewald.ewaldForce_eq_neg_grad p r
    ⟨by norm_num, by norm_num, by norm_num⟩ (by norm_num)
    ⟨by norm_num [p], by norm_num [p], by norm_num [p]⟩ ?_ ?_ ?_ i
  · intro a b hab hexc
    have hn3 : Vec3.norm (⟨0, 3, 0⟩ : Vec3 ℝ) = 3 := by
      have hsq : Vec3.normSq (⟨0, 3, 0⟩ : Vec3 ℝ) = 9 := by unfold Vec3.normSq Vec3.dot; norm_num
      unfold Vec3.norm
      rw [hsq, show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    have hn3neg : Vec3.norm (-⟨0, 3, 0⟩ : Vec3 ℝ) = 3 := by
      have hsq : Vec3.normSq (⟨0, 3, 0⟩ : Vec3 ℝ) = 9 := by unfold Vec3.normSq Vec3.dot; norm_num
      unfold Vec3.norm
      rw [Vec3.normSq_neg, hsq, show (9 : ℝ) = 3 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
    fin_cases a <;> fin_cases b <;>
      first
      | exact absurd rfl hab
      | (exfalso; revert hexc; decide)
      | (change (PBC.minImage p.box (r 0) (r 2)).norm ≠ 0 ∧ (PBC.minImage p.box (r 0) (r 2)).norm ≠ p.rc
         rw [hmi02, hn3]; constructor <;> norm_num [p])
      | (change (PBC.minImage p.box (r 2) (r 0)).norm ≠ 0 ∧ (PBC.minImage p.box (r 2) (r 0)).norm ≠ p.rc
         rw [hmi20, hn3neg]; constructor <;> norm_num [p])
  · intro _ a b hab hexc
    fin_cases a <;> fin_cases b <;>
      first
      | exact absurd rfl hab
      | (exfalso; revert hexc; decide)
      | (change |(PBC.minImage p.box (r 0) (r 1)).x| < p.box.lx / 2 ∧
            |(PBC.minImage p.box (r 0) (r 1)).y| < p.box.ly / 2 ∧
            |(PBC.minImage p.box (r 0) (r 1)).z| < p.box.lz / 2
         rw [hmi01]; dsimp [p]; norm_num)
      | (change |(PBC.minImage p.box (r 1) (r 0)).x| < p.box.lx / 2 ∧
            |(PBC.minImage p.box (r 1) (r 0)).y| < p.box.ly / 2 ∧
            |(PBC.minImage p.box (r 1) (r 0)).z| < p.box.lz / 2
         rw [hmi10]; dsimp [p]; norm_num)
      | (change |(PBC.minImage p.box (r 1) (r 2)).x| < p.box.lx / 2 ∧
            |(PBC.minImage p.box (r 1) (r 2)).y| < p.box.ly / 2 ∧
            |(PBC.minImage p.box (r 1) (r 2)).z| < p.box.lz / 2
         rw [hmi12]; dsimp [p]; norm_num)
      | (change |(PBC.minImage p.box (r 2) (r 1)).x| < p.box.lx / 2 ∧
            |(PBC.minImage p.box (r 2) (r 1)).y| < p.box.ly / 2 ∧
            |(PBC.minImage p.box (r 2) (r 1)).z| < p.box.lz / 2
         rw [hmi21]; dsimp [p]; norm_num)
  · intro a b hab hexcl h14
    fin_cases a <;> fin_cases b <;>
      first
      | exact absurd rfl hab
      | (exfalso; revert h14; decide)
      | (change ForceField.Ewald.ewaldExclusionDisp p r 1 2 ≠ 0
         unfold ForceField.Ewald.ewaldExclusionDisp
         simp only [p, ↓reduceIte]
         rw [hmi12]
         intro h0; have := congrArg Vec3.x h0; norm_num at this)
      | (change ForceField.Ewald.ewaldExclusionDisp p r 2 1 ≠ 0
         unfold ForceField.Ewald.ewaldExclusionDisp
         simp only [p, ↓reduceIte]
         rw [hmi21]
         intro h0; have := congrArg Vec3.x h0; norm_num at this)

/-- Any nonnegative rational `q ≤ 10^6` rounds upward to a finite IEEE-754 `binary64` value. -/
private theorem roundRatUp64_isFinite_of_le (q : ℚ) (h0 : 0 ≤ q) (hle : (q : ℝ) ≤ 1000000) :
    Model.isFinite (CertifiedBounds.roundRatUp64 q) = true := by
  by_cases hq0 : q = 0
  · subst hq0
    unfold CertifiedBounds.roundRatUp64
    rw [Model.AlgebraicRounding.roundRat_eq_roundReal, Rat.cast_zero, Model.roundReal_zero]
    exact Model.isFinite_eq_true_of_isZero_eq_true _ (Model.isZero_zero _ _)
  · have hqr : (q : ℝ) ≠ 0 := Rat.cast_ne_zero.mpr hq0
    have hrounds := Model.roundReal_roundsTo (fmt := FloatFormat.binary64) .up hqr
    rw [← Model.AlgebraicRounding.roundRat_eq_roundReal] at hrounds
    have hmax_ge : (1000000 : ℝ) ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary64) := by
      have hpos := Model.toReal_posMaxFinite FloatFormat.binary64
      rw [hpos]
      have hbpow : (1 : ℝ) ≤ Model.bpow
          (FloatFormat.binary64.maxNormalExponent - Int.ofNat FloatFormat.binary64.fracWidth) := by
        unfold Model.bpow FloatLib.Floats.Formats.Flocq.bpow
        have hexp : (0 : ℤ) ≤ FloatFormat.binary64.maxNormalExponent -
            Int.ofNat FloatFormat.binary64.fracWidth := by decide
        have hrad : (1 : ℝ) ≤ (2 : ℝ) := by norm_num
        simpa [FloatLib.Numerics.binaryRadix, FloatLib.Numerics.Radix.toReal] using
          one_le_zpow₀ hrad hexp
      have hsig : (1000000 : ℝ) ≤ ((Model.pow2 FloatFormat.binary64.fracWidth +
          FloatFormat.binary64.maxFiniteFracField : ℕ) : ℝ) := by
        have hnat : 1000000 ≤ Model.pow2 FloatFormat.binary64.fracWidth +
            FloatFormat.binary64.maxFiniteFracField := by decide
        exact_mod_cast hnat
      nlinarith
    have hq_le_max : (q : ℝ) ≤ Model.toReal (Model.posMaxFinite FloatFormat.binary64) :=
      hle.trans hmax_ge
    have hq_nn : (0 : ℝ) ≤ (q : ℝ) := by exact_mod_cast h0
    have hround_nn : (0 : ℝ) ≤ Model.roundAt FloatFormat.binary64 (q : ℝ) .up := by
      simpa only [Model.roundAt_zero] using Model.roundAt_mono FloatFormat.binary64 hq_nn .up
    have hround_le : Model.roundAt FloatFormat.binary64 (q : ℝ) .up ≤
        Model.toReal (Model.posMaxFinite FloatFormat.binary64) := by
      have hm := Model.roundAt_mono FloatFormat.binary64 hq_le_max .up
      have hfix : Model.roundAt FloatFormat.binary64
          (Model.toReal (Model.posMaxFinite FloatFormat.binary64)) .up =
          Model.toReal (Model.posMaxFinite FloatFormat.binary64) :=
        Model.roundAt_of_genericFormat FloatFormat.binary64
          (Model.toReal_genericFormat_of_isFinite _ (Model.isFinite_posMaxFinite _)) .up
      linarith
    exact (hrounds.finite (by rw [abs_of_nonneg hround_nn]; exact hround_le)).1

/-- `W-24`: Non-vacuity witness for `Verlet.verlet_symplectic` on a concrete 3D harmonic oscillator
`U(q) = (1/2) ‖q‖²`, `F(q) = -q`, `m = 1`, `dt = 1/10`. -/
theorem witness_verlet_symplectic :
    let F : EuclideanSpace ℝ (Fin 1 × Fin 3) → EuclideanSpace ℝ (Fin 1 × Fin 3) := fun q => -q
    let m : Fin 1 → ℝ := fun _ => 1
    let dt : ℝ := 1 / 10
    let q : EuclideanSpace ℝ (Fin 1 × Fin 3) := 0
    let p : EuclideanSpace ℝ (Fin 1 × Fin 3) := 0
    ∃ T : Verlet.Phase (Fin 1 × Fin 3) →L[ℝ] Verlet.Phase (Fin 1 × Fin 3),
      HasFDerivAt (Verlet.verletStepQP F m dt) T (q, p) ∧
      let J := Verlet.blockOfCLM T
      J ∈ Matrix.symplecticGroup (Fin 1 × Fin 3) ℝ ∧
      Matrix.transpose J * Matrix.J (Fin 1 × Fin 3) ℝ * J = Matrix.J (Fin 1 × Fin 3) ℝ ∧
      J.det = 1 := by
  intro F m dt q p
  let U : EuclideanSpace ℝ (Fin 1 × Fin 3) → ℝ := fun x => (1 / 2 : ℝ) * ‖x‖ ^ 2
  have hGrad : ∀ y : EuclideanSpace ℝ (Fin 1 × Fin 3), HasGradientAt U (-F y) y := by
    intro y
    have hnorm : HasFDerivAt (fun x : EuclideanSpace ℝ (Fin 1 × Fin 3) => ‖x‖ ^ 2)
        ((2 : ℝ) • innerSL ℝ y) y := by
      have hi := (hasFDerivAt_id y).inner ℝ (hasFDerivAt_id y)
      have hfun : (fun x : EuclideanSpace ℝ (Fin 1 × Fin 3) => ‖x‖ ^ 2) =
          fun t => inner ℝ (id t) (id t) := by
        funext x; exact (real_inner_self_eq_norm_sq x).symm
      rw [hfun]
      refine hi.congr_fderiv ?_
      ext v
      change inner ℝ y v + inner ℝ v y = (2 : ℝ) * inner ℝ y v
      rw [real_inner_comm]
      ring
    have hU : HasFDerivAt U (innerSL ℝ y) y := by
      have hs := hnorm.const_mul (1 / 2 : ℝ)
      refine hs.congr_fderiv ?_
      ext v
      change (1 / 2 : ℝ) * ((2 : ℝ) * inner ℝ y v) = inner ℝ y v
      ring
    rw [hasGradientAt_iff_hasFDerivAt]
    refine hU.congr_fderiv ?_
    ext v
    change inner ℝ y v = inner ℝ (-F y) v
    simp [F]
  have hFderiv : ∀ y : EuclideanSpace ℝ (Fin 1 × Fin 3),
      HasFDerivAt F (-ContinuousLinearMap.id ℝ (EuclideanSpace ℝ (Fin 1 × Fin 3))) y := by
    intro y
    exact (hasFDerivAt_id y).neg
  exact Verlet.verlet_symplectic U F m dt q p
    (-ContinuousLinearMap.id ℝ _) (-ContinuousLinearMap.id ℝ _)
    (Filter.Eventually.of_forall hGrad) (hFderiv q)
    (Verlet.drift m dt (Verlet.kick F dt (q, p))).1 rfl
    (Filter.Eventually.of_forall hGrad) (hFderiv _)

private theorem pairCert_witness_bounds_aux (u η : ℚ) (prec : Nat)
    (hu0 : 0 ≤ u) (hu1 : u ≤ 1 / 1000) (hη0 : 0 ≤ η) (hη1 : η ≤ 1 / 1000)
    (hs0 : 0 ≤ CertifiedBounds.sqrt3Upper prec) (hs1 : CertifiedBounds.sqrt3Upper prec ≤ 3) :
    0 ≤ CertifiedBounds.ljForceErrorBoundCert 1 3 1 1 u η 0 0 prec ∧
      CertifiedBounds.ljForceErrorBoundCert 1 3 1 1 u η 0 0 prec ≤ 1000 := by
  have hmain : ∀ x : ℚ, x = CertifiedBounds.ljForceErrorBoundCert 1 3 1 1 u η 0 0 prec →
      0 ≤ x ∧ x ≤ 1000 := by
    rintro _ rfl
    unfold CertifiedBounds.ljForceErrorBoundCert
    extract_lets sr2Max sr4Max sr6Max sr12Max tMax r2Min rSq rR2 aR2 rR2Eff
      rSr2 aSr2 rSr4 aSr4 rSr6 aSr6 rSr12 aSr12 r2Sr12 a2Sr12 aT
      rPref rCoeff rF prefNormMax aCoeffNorm
    set s : ℚ := CertifiedBounds.sqrt3Upper prec
    have hsr2 : sr2Max = 1 := by norm_num [sr2Max]
    have hsr4 : sr4Max = 1 := by norm_num [sr4Max, hsr2]
    have hsr6 : sr6Max = 1 := by norm_num [sr6Max, hsr2]
    have hsr12 : sr12Max = 1 := by norm_num [sr12Max, hsr6]
    have htmax : tMax = 2 := by norm_num [tMax, hsr12, hsr6]
    have hr2m : r2Min = 1 := by norm_num [r2Min]
    have hprefN : prefNormMax = 24 := by norm_num [prefNormMax]
    have h1u0 : (0 : ℚ) ≤ 1 + u := by linarith only [hu0]
    have h1u1 : (1 + u : ℚ) ≤ 2 := by linarith only [hu1]
    have hrSq0 : 0 ≤ rSq := by dsimp [rSq]; positivity
    have hrSq1 : rSq ≤ 1 / 100 := by
      calc rSq = u := by dsimp [rSq]; ring
        _ ≤ 1 / 100 := by linarith only [hu1]
    have hrR20 : 0 ≤ rR2 := by
      have h1 : (1 : ℚ) ≤ (1 + u) ^ 2 * (1 + rSq) := by
        have : (1 : ℚ) ≤ (1 + u) ^ 2 := by nlinarith only [hu0]
        nlinarith only [this, hrSq0]
      dsimp [rR2]; linarith only [h1]
    have hrR21 : rR2 ≤ 1 / 50 := by
      calc rR2 = (1 + u) ^ 2 * (1 + rSq) - 1 := rfl
        _ ≤ (1 + 1 / 1000) ^ 2 * (1 + 1 / 100) - 1 := by gcongr
        _ ≤ 1 / 50 := by norm_num
    clear_value rSq
    have haR20 : 0 ≤ aR2 := by dsimp [aR2]; positivity
    have haR21 : aR2 ≤ 1 / 100 := by
      calc aR2 = 3 * (1 + u) ^ 2 * η := rfl
        _ ≤ 3 * (1 + 1 / 1000) ^ 2 * (1 / 1000) := by gcongr
        _ ≤ 1 / 100 := by norm_num
    have hrR2E0 : 0 ≤ rR2Eff := by dsimp [rR2Eff]; rw [hr2m]; linarith only [hrR20, haR20]
    have hrR2E1 : rR2Eff ≤ 1 / 20 := by dsimp [rR2Eff]; rw [hr2m]; linarith only [hrR21, haR21]
    clear_value rR2 aR2
    have hdenPos : (0 : ℚ) < 1 - rR2Eff := by linarith only [hrR2E1]
    have hdivR0 : 0 ≤ (0 + rR2Eff) / (1 - rR2Eff) := div_nonneg (by linarith only [hrR2E0]) hdenPos.le
    have hdivR1 : (0 + rR2Eff) / (1 - rR2Eff) ≤ 1 / 10 := by
      rw [div_le_iff₀ hdenPos]; linarith only [hrR2E1]
    have hdivE0 : 0 ≤ η / ((1 - rR2Eff) * r2Min) := by rw [hr2m, mul_one]; exact div_nonneg hη0 hdenPos.le
    have hdivE1 : η / ((1 - rR2Eff) * r2Min) ≤ 1 / 500 := by
      rw [hr2m, mul_one, div_le_iff₀ hdenPos]; linarith only [hη1, hrR2E1]
    have hdivU0 : 0 ≤ (u + rR2Eff) / (1 - rR2Eff) := div_nonneg (by linarith only [hu0, hrR2E0]) hdenPos.le
    have hdivU1 : (u + rR2Eff) / (1 - rR2Eff) ≤ 1 / 10 := by
      rw [div_le_iff₀ hdenPos]; linarith only [hu1, hrR2E1]
    have hrSr20 : 0 ≤ rSr2 := by dsimp [rSr2]; positivity
    have hrSr21 : rSr2 ≤ 1 / 5 := by
      calc rSr2 = (1 + u) * ((0 + rR2Eff) / (1 - rR2Eff)) + u := rfl
        _ ≤ (1 + 1 / 1000) * (1 / 10) + 1 / 1000 := by gcongr
        _ ≤ 1 / 5 := by norm_num
    have haSr20 : 0 ≤ aSr2 := by dsimp [aSr2]; positivity
    have haSr21 : aSr2 ≤ 1 / 100 := by
      calc aSr2 = (1 + u) * (η / ((1 - rR2Eff) * r2Min)) + η := rfl
        _ ≤ (1 + 1 / 1000) * (1 / 500) + 1 / 1000 := by gcongr
        _ ≤ 1 / 100 := by norm_num
    have hrPref0 : 0 ≤ rPref := by dsimp [rPref]; positivity
    have hrPref1 : rPref ≤ 1 / 5 := by
      calc rPref = (1 + u) * ((u + rR2Eff) / (1 - rR2Eff)) + u := rfl
        _ ≤ (1 + 1 / 1000) * (1 / 10) + 1 / 1000 := by gcongr
        _ ≤ 1 / 5 := by norm_num
    clear_value rR2Eff
    have hrSr40 : 0 ≤ rSr4 := by dsimp [rSr4]; positivity
    have hrSr41 : rSr4 ≤ 1 / 2 := by
      calc rSr4 = (1 + u) * (2 * rSr2 + rSr2 ^ 2) + u := rfl
        _ ≤ (1 + 1 / 1000) * (2 * (1 / 5) + (1 / 5) ^ 2) + 1 / 1000 := by gcongr
        _ ≤ 1 / 2 := by norm_num
    have haSr40 : 0 ≤ aSr4 := by dsimp [aSr4]; rw [hsr2]; positivity
    have haSr41 : aSr4 ≤ 1 / 20 := by
      calc aSr4 = (1 + u) * (2 * (1 + rSr2) * aSr2 * sr2Max + aSr2 ^ 2) + η := rfl
        _ = (1 + u) * (2 * (1 + rSr2) * aSr2 * 1 + aSr2 ^ 2) + η := by rw [hsr2]
        _ ≤ (1 + 1 / 1000) * (2 * (1 + 1 / 5) * (1 / 100) * 1 + (1 / 100) ^ 2) + 1 / 1000 := by gcongr
        _ ≤ 1 / 20 := by norm_num
    have hrSr60 : 0 ≤ rSr6 := by dsimp [rSr6]; positivity
    have hrSr61 : rSr6 ≤ 1 := by
      calc rSr6 = (1 + u) * (rSr4 + rSr2 + rSr4 * rSr2) + u := rfl
        _ ≤ (1 + 1 / 1000) * (1 / 2 + 1 / 5 + (1 / 2) * (1 / 5)) + 1 / 1000 := by gcongr
        _ ≤ 1 := by norm_num
    have haSr60 : 0 ≤ aSr6 := by dsimp [aSr6]; rw [hsr2, hsr4]; positivity
    have haSr61 : aSr6 ≤ 1 / 5 := by
      calc aSr6 = (1 + u) * ((1 + rSr2) * aSr4 * sr2Max + (1 + rSr4) * aSr2 * sr4Max + aSr4 * aSr2) + η := rfl
        _ = (1 + u) * ((1 + rSr2) * aSr4 * 1 + (1 + rSr4) * aSr2 * 1 + aSr4 * aSr2) + η := by rw [hsr2, hsr4]
        _ ≤ (1 + 1 / 1000) * ((1 + 1 / 5) * (1 / 20) * 1 + (1 + 1 / 2) * (1 / 100) * 1 + (1 / 20) * (1 / 100)) + 1 / 1000 := by gcongr
        _ ≤ 1 / 5 := by norm_num
    clear_value rSr2 rSr4 aSr4
    have hrSr120 : 0 ≤ rSr12 := by dsimp [rSr12]; positivity
    have hrSr121 : rSr12 ≤ 4 := by
      calc rSr12 = (1 + u) * (2 * rSr6 + rSr6 ^ 2) + u := rfl
        _ ≤ (1 + 1 / 1000) * (2 * 1 + 1 ^ 2) + 1 / 1000 := by gcongr
        _ ≤ 4 := by norm_num
    have haSr120 : 0 ≤ aSr12 := by dsimp [aSr12]; rw [hsr6]; positivity
    have haSr121 : aSr12 ≤ 2 := by
      calc aSr12 = (1 + u) * (2 * (1 + rSr6) * aSr6 * sr6Max + aSr6 ^ 2) + η := rfl
        _ = (1 + u) * (2 * (1 + rSr6) * aSr6 * 1 + aSr6 ^ 2) + η := by rw [hsr6]
        _ ≤ (1 + 1 / 1000) * (2 * (1 + 1) * (1 / 5) * 1 + (1 / 5) ^ 2) + 1 / 1000 := by gcongr
        _ ≤ 2 := by norm_num
    have hr2Sr120 : 0 ≤ r2Sr12 := by dsimp [r2Sr12]; positivity
    have hr2Sr121 : r2Sr12 ≤ 5 := by
      calc r2Sr12 = (1 + u) * rSr12 + u := rfl
        _ ≤ (1 + 1 / 1000) * 4 + 1 / 1000 := by gcongr
        _ ≤ 5 := by norm_num
    have ha2Sr120 : 0 ≤ a2Sr12 := by dsimp [a2Sr12]; positivity
    have ha2Sr121 : a2Sr12 ≤ 5 := by
      calc a2Sr12 = (1 + u) * (2 * aSr12) + η := rfl
        _ ≤ (1 + 1 / 1000) * (2 * 2) + 1 / 1000 := by gcongr
        _ ≤ 5 := by norm_num
    clear_value rSr12 aSr12
    have haT0 : 0 ≤ aT := by dsimp [aT]; rw [hsr12, hsr6]; positivity
    have haT1 : aT ≤ 20 := by
      calc aT = (1 + u) * (2 * r2Sr12 * sr12Max + a2Sr12 + rSr6 * sr6Max + aSr6) := rfl
        _ = (1 + u) * (2 * r2Sr12 * 1 + a2Sr12 + rSr6 * 1 + aSr6) := by rw [hsr12, hsr6]
        _ ≤ (1 + 1 / 1000) * (2 * 5 * 1 + 5 + 1 * 1 + 1 / 5) := by gcongr
        _ ≤ 20 := by norm_num
    clear_value r2Sr12 a2Sr12 rSr6 aSr6
    have hrCoeff0 : 0 ≤ rCoeff := by dsimp [rCoeff]; positivity
    have hrCoeff1 : rCoeff ≤ 1 / 4 := by
      calc rCoeff = (1 + u) * (rPref + u + rPref * u) + u := rfl
        _ ≤ (1 + 1 / 1000) * (1 / 5 + 1 / 1000 + (1 / 5) * (1 / 1000)) + 1 / 1000 := by gcongr
        _ ≤ 1 / 4 := by norm_num
    have hrF0 : 0 ≤ rF := by dsimp [rF]; positivity
    have hrF1 : rF ≤ 1 / 2 := by
      calc rF = (1 + u) * (rCoeff + 0 + rCoeff * 0) + u := rfl
        _ ≤ (1 + 1 / 1000) * (1 / 4 + 0 + (1 / 4) * 0) + 1 / 1000 := by gcongr
        _ ≤ 1 / 2 := by norm_num
    clear_value rCoeff
    have haCN0 : 0 ≤ aCoeffNorm := by dsimp [aCoeffNorm]; rw [htmax, hprefN]; positivity
    have haCN1 : aCoeffNorm ≤ 700 := by
      calc aCoeffNorm = (1 + u) *
            ((1 + u) * aSr2 * tMax * 3 + (1 + rPref) * aT * prefNormMax + aSr2 * aT * 3) +
            η * 3 := rfl
        _ = (1 + u) *
            ((1 + u) * aSr2 * 2 * 3 + (1 + rPref) * aT * 24 + aSr2 * aT * 3) +
            η * 3 := by rw [htmax, hprefN]
        _ ≤ (1 + 1 / 1000) *
            ((1 + 1 / 1000) * (1 / 100) * 2 * 3 + (1 + 1 / 5) * 20 * 24 + (1 / 100) * 20 * 3) +
            (1 / 1000) * 3 := by gcongr
        _ ≤ 700 := by norm_num
    clear_value rPref aSr2 aT rF aCoeffNorm s
    constructor
    · rw [htmax, hprefN]; positivity
    · rw [htmax, hprefN]
      nlinarith only [hu0, hu1, hη0, hη1, hs0, hs1, hrF0, hrF1, haCN0, haCN1]
  exact hmain _ rfl

private theorem pairCert_witness_bounds :
    0 ≤ CertifiedBounds.ljForceErrorBoundCert
      1 3 1 1 ((2 : ℚ) ^ (-24 : ℤ)) ((2 : ℚ) ^ (-150 : ℤ)) 0 0 4 ∧
    CertifiedBounds.ljForceErrorBoundCert
      1 3 1 1 ((2 : ℚ) ^ (-24 : ℤ)) ((2 : ℚ) ^ (-150 : ℤ)) 0 0 4 ≤ 1000 := by
  have hu0 : (0 : ℚ) ≤ (2 : ℚ) ^ (-24 : ℤ) := by positivity
  have hu1 : (2 : ℚ) ^ (-24 : ℤ) ≤ 1 / 1000 := by norm_num
  have hη0 : (0 : ℚ) ≤ (2 : ℚ) ^ (-150 : ℤ) := by positivity
  have hη1 : (2 : ℚ) ^ (-150 : ℤ) ≤ 1 / 1000 := by
    have hpow : (2 : ℚ) ^ (-150 : ℤ) ≤ (2 : ℚ) ^ (-24 : ℤ) := by
      exact zpow_le_zpow_right₀ (by norm_num) (by omega)
    exact hpow.trans hu1
  have hs0 : (0 : ℚ) ≤ CertifiedBounds.sqrt3Upper 4 := by
    have hge : (0 : ℝ) ≤ (CertifiedBounds.sqrt3Upper 4 : ℝ) :=
      (Real.sqrt_nonneg 3).trans (CertifiedBounds.sqrt3Upper_ge 4)
    exact_mod_cast hge
  have hs1 : CertifiedBounds.sqrt3Upper 4 ≤ 3 := by
    have hcont := FloatLib.Numerics.Interval.containsReal_sqrtPointBounds 3 4 (by norm_num)
    rw [FloatLib.Numerics.Interval.containsReal_some_iff] at hcont
    have hloR : ((FloatLib.Numerics.Interval.sqrtPointBounds 3 4).lo : ℝ) ≤ 2 := by
      have hsq : Real.sqrt (3 : ℝ) ≤ 2 := by
        rw [Real.sqrt_le_left (by norm_num)]; norm_num
      exact hcont.1.trans (by simpa using hsq)
    have hloQ : (FloatLib.Numerics.Interval.sqrtPointBounds 3 4).lo ≤ 2 := by
      exact_mod_cast hloR
    have hw := FloatLib.Numerics.Interval.sqrtPointBounds_width_le 3 4
    change (FloatLib.Numerics.Interval.sqrtPointBounds 3 4).hi ≤ 3
    linarith [show (1 / (2 : ℚ) ^ 4 : ℚ) ≤ 1 by norm_num]
  exact pairCert_witness_bounds_aux ((2 : ℚ) ^ (-24 : ℤ)) ((2 : ℚ) ^ (-150 : ℤ)) 4
    hu0 hu1 hη0 hη1 hs0 hs1

/-- `W-25`: End-to-end witness for `CertifiedBounds.ljPairForceEval_error_cert` with proven
finiteness of upward-rounded `binary64` certificate `roundRatUp64`. -/
theorem witness_ljPairForceEval_error_cert :
    let d : Vec3 (Model FloatFormat.binary32) := ⟨2, 0, 0⟩
    let d₀ : Vec3 ℝ := ⟨2, 0, 0⟩
    let out : Vec3 (Model FloatFormat.binary32) := LJFloatError.ljPairForcePtx 1 1 d
    let pairCert := CertifiedBounds.ljForceErrorBoundCert
      1 3 1 1 ((2 : ℚ) ^ (-24 : ℤ)) ((2 : ℚ) ^ (-150 : ℤ)) 0 0 4
    Model.isFinite (CertifiedBounds.roundRatUp64 pairCert) = true ∧
      ‖LJFloatError.toRealVec out - LJFloatError.ljForceExact 1 1 d₀‖ ≤
        Model.toReal (CertifiedBounds.roundRatUp64 pairCert) := by
  intro d d₀ out pairCert
  have hpb := pairCert_witness_bounds
  have hfinCert : Model.isFinite (CertifiedBounds.roundRatUp64 pairCert) = true :=
    roundRatUp64_isFinite_of_le pairCert hpb.1 (by exact_mod_cast (hpb.2.trans (by norm_num : (1000 : ℚ) ≤ 1000000)))
  refine ⟨hfinCert, ?_⟩
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h1 := toReal_one_exact FloatFormat.binary32
  have h2 := toReal_ofNat_exact (Or.inl rfl) 2 (by omega)
  have h24 := toReal_ofNat_exact (Or.inl rfl) 24 (by omega)
  have hc := ljPairPtx_witness_core (Or.inl rfl) d d₀ (Or.inl ⟨rfl, rfl⟩)
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) (((1 : ℚ) : ℝ) ^ 2) ((0 : ℚ) : ℝ)
        (Model.underflowErrorAt FloatFormat.binary32) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2]; norm_num
    exact (MixedError.refl 1).mono le_rfl (Model.underflowErrorAt_pos _).le
  have hd :
      (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) d₀.x ((0 : ℚ) : ℝ) 0) ∧
      (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) d₀.y ((0 : ℚ) : ℝ) 0) ∧
      (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) d₀.z ((0 : ℚ) : ℝ) 0) := by
    refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
    · dsimp [d, d₀]; rw [h2.2]; simp only [Rat.cast_zero]; exact MixedError.refl 2
    · dsimp [d, d₀]; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]
      simp only [Rat.cast_zero]; exact MixedError.refl 0
    · dsimp [d, d₀]; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]
      simp only [Rat.cast_zero]; exact MixedError.refl 0
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) * (2 * ((0 : ℚ) : ℝ) + ((0 : ℚ) : ℝ) ^ 2) +
          Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
        (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
          Model.underflowErrorAt FloatFormat.binary32) / ((1 : ℚ) : ℝ) ^ 2 < 1 := by
    rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  have huEq : Model.unitRoundoffAt FloatFormat.binary32 = (((2 : ℚ) ^ (-24 : ℤ) : ℚ) : ℝ) := by
    rw [Model.unitRoundoffAt_eq]; norm_num [FloatFormat.binary32]
  have hηEq : Model.underflowErrorAt FloatFormat.binary32 = (((2 : ℚ) ^ (-150 : ℤ) : ℚ) : ℝ) := by
    rw [Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  have hLo : ((1 : ℚ) : ℝ) ≤ ‖d₀‖ := by rw [show d₀ = ⟨2, 0, 0⟩ from rfl, vec3_norm_200]; norm_num
  have hHi : ‖d₀‖ ≤ ((3 : ℚ) : ℝ) := by rw [show d₀ = ⟨2, 0, 0⟩ from rfl, vec3_norm_200]; norm_num
  have heval : LJFloatError.IsLJPairForceEval FloatFormat.binary32 1 1 d d₀ ((0 : ℚ) : ℝ) out :=
    LJFloatError.ljPairForcePtx_isEval FloatFormat.isIEEE_binary32 hd hc.1
      ⟨hc.2.2.2.1.1, hc.2.2.2.2.1.1, hc.2.2.2.2.2.1.1⟩
  have hcert := CertifiedBounds.ljPairForceEval_error_cert FloatFormat.isIEEE_binary32 h2 h24
    (by norm_num) hLo hHi (by norm_num) (by norm_num) le_rfl le_rfl
    huEq hηEq ⟨h1.1, by rw [h1.2]; norm_num⟩ hsig2 hd hu heval 4 hfinCert
  simpa only [Rat.cast_one] using hcert

/-- `W-26`: End-to-end co-directional (`M = 2`, non-zero x-component sum) witness for
`CertifiedBounds.ljTotalForceAccum_error_cert` with proven `roundRatUp64` finiteness. -/
theorem witness_ljTotalForceAccum_error_cert :
    let d : Fin 2 → Vec3 (Model FloatFormat.binary32) := ![⟨2, 0, 0⟩, ⟨2, 0, 0⟩]
    let d₀ : Fin 2 → Vec3 ℝ := ![⟨2, 0, 0⟩, ⟨2, 0, 0⟩]
    let coeff : Fin 2 → Model FloatFormat.binary32 := fun m => ljPairCoeffPtx 1 1 (d m)
    let acc : Fin 3 → Vec3 (Model FloatFormat.binary32) :=
      ![0,
        ⟨Model.sub 0 (Model.mul (d 0).x (coeff 0)),
         Model.sub 0 (Model.mul (d 0).y (coeff 0)),
         Model.sub 0 (Model.mul (d 0).z (coeff 0))⟩,
        ⟨Model.sub (Model.sub 0 (Model.mul (d 0).x (coeff 0))) (Model.mul (d 1).x (coeff 1)),
         Model.sub (Model.sub 0 (Model.mul (d 0).y (coeff 0))) (Model.mul (d 1).y (coeff 1)),
         Model.sub (Model.sub 0 (Model.mul (d 0).z (coeff 0))) (Model.mul (d 1).z (coeff 1))⟩]
    let pairCert := CertifiedBounds.ljForceErrorBoundCert
      1 3 1 1 ((2 : ℚ) ^ (-24 : ℤ)) ((2 : ℚ) ^ (-150 : ℤ)) 0 0 4
    let multiCert := CertifiedBounds.ljMultiForceErrorBoundCert
      2 1 1 1 ((2 : ℚ) ^ (-24 : ℤ)) pairCert
    Model.isFinite (CertifiedBounds.roundRatUp64 multiCert) = true ∧
      ‖LJFloatError.toRealVec (acc 2) - ∑ m : Fin 2, LJFloatError.ljForceExact 1 1 (d₀ m)‖ ≤
        Model.toReal (CertifiedBounds.roundRatUp64 multiCert) := by
  intro d d₀ coeff acc pairCert multiCert
  have hpb := pairCert_witness_bounds
  have hpow_le : CertifiedBounds.powOneAddMinusOneRat ((2 : ℚ) ^ (-24 : ℤ)) 1 ≤ 1 := by
    unfold CertifiedBounds.powOneAddMinusOneRat; norm_num
  have hpow_nn : 0 ≤ CertifiedBounds.powOneAddMinusOneRat ((2 : ℚ) ^ (-24 : ℤ)) 1 := by
    unfold CertifiedBounds.powOneAddMinusOneRat; norm_num
  have hmax48 : (24 * 1 / 1 * max (2 * (((1 / 1) ^ 2) ^ 3) ^ 2) (((1 / 1) ^ 2) ^ 3) : ℚ) = 48 := by
    norm_num
  have hmulti_nn : 0 ≤ multiCert := by
    dsimp [multiCert]; unfold CertifiedBounds.ljMultiForceErrorBoundCert
    simp only [Nat.reduceSub, Nat.cast_ofNat]
    rw [ite_eq_left_iff.mpr (fun h => absurd ⟨by norm_num, hpb.1⟩ h), hmax48]
    nlinarith [hpb.1, hpow_nn]
  have hmulti_le : (multiCert : ℝ) ≤ 1000000 := by
    have hq : multiCert ≤ 1000000 := by
      dsimp [multiCert]; unfold CertifiedBounds.ljMultiForceErrorBoundCert
      simp only [Nat.reduceSub, Nat.cast_ofNat]
      rw [ite_eq_left_iff.mpr (fun h => absurd ⟨by norm_num, hpb.1⟩ h), hmax48]
      nlinarith [hpb.1, hpb.2, hpow_le, hpow_nn]
    exact_mod_cast hq
  have hfinBound : Model.isFinite (CertifiedBounds.roundRatUp64 multiCert) = true :=
    roundRatUp64_isFinite_of_le multiCert hmulti_nn hmulti_le
  refine ⟨hfinBound, ?_⟩
  have h0 := toReal_zero_exact FloatFormat.binary32
  have h1 := toReal_one_exact FloatFormat.binary32
  have h2 := toReal_ofNat_exact (Or.inl rfl) 2 (by omega)
  have h24 := toReal_ofNat_exact (Or.inl rfl) 24 (by omega)
  have hd0_eq : d 0 = ⟨2, 0, 0⟩ := rfl
  have hd1_eq : d 1 = ⟨2, 0, 0⟩ := rfl
  have hd00_eq : d₀ 0 = ⟨2, 0, 0⟩ := rfl
  have hd01_eq : d₀ 1 = ⟨2, 0, 0⟩ := rfl
  have hc0 := ljPairPtx_witness_core (Or.inl rfl) (d 0) (d₀ 0) (Or.inl ⟨hd0_eq, hd00_eq⟩)
  have hc1 := ljPairPtx_witness_core (Or.inl rfl) (d 1) (d₀ 1) (Or.inl ⟨hd1_eq, hd01_eq⟩)
  have hsig2 : Model.isFinite (1 : Model .binary32) = true ∧
      MixedError (Model.toReal (1 : Model .binary32)) (((1 : ℚ) : ℝ) ^ 2) ((0 : ℚ) : ℝ)
        (Model.underflowErrorAt FloatFormat.binary32) := by
    refine ⟨h1.1, ?_⟩
    rw [h1.2]; norm_num
    exact (MixedError.refl 1).mono le_rfl (Model.underflowErrorAt_pos _).le
  have hu : ((1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
        (1 + ((1 + Model.unitRoundoffAt FloatFormat.binary32) * (2 * ((0 : ℚ) : ℝ) + ((0 : ℚ) : ℝ) ^ 2) +
          Model.unitRoundoffAt FloatFormat.binary32)) - 1) +
        (3 * (1 + Model.unitRoundoffAt FloatFormat.binary32) ^ 2 *
          Model.underflowErrorAt FloatFormat.binary32) / ((1 : ℚ) : ℝ) ^ 2 < 1 := by
    rw [Model.unitRoundoffAt_eq, Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  have huEq : Model.unitRoundoffAt FloatFormat.binary32 = (((2 : ℚ) ^ (-24 : ℤ) : ℚ) : ℝ) := by
    rw [Model.unitRoundoffAt_eq]; norm_num [FloatFormat.binary32]
  have hηEq : Model.underflowErrorAt FloatFormat.binary32 = (((2 : ℚ) ^ (-150 : ℤ) : ℚ) : ℝ) := by
    rw [Model.underflowErrorAt_eq]
    norm_num [FloatFormat.binary32, FloatFormat.minSubnormalExponent, FloatFormat.minNormalExponent]
  have hdExact : ∀ m : Fin 2,
      (Model.isFinite (d m).x = true ∧ MixedError (Model.toReal (d m).x) (d₀ m).x ((0 : ℚ) : ℝ) 0) ∧
      (Model.isFinite (d m).y = true ∧ MixedError (Model.toReal (d m).y) (d₀ m).y ((0 : ℚ) : ℝ) 0) ∧
      (Model.isFinite (d m).z = true ∧ MixedError (Model.toReal (d m).z) (d₀ m).z ((0 : ℚ) : ℝ) 0) := by
    intro m; fin_cases m
    · refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 0).x) (d₀ 0).x ((0 : ℚ) : ℝ) 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [h2.2]; simp only [Rat.cast_zero]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 0).y) (d₀ 0).y ((0 : ℚ) : ℝ) 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]
        simp only [Rat.cast_zero]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 0).z) (d₀ 0).z ((0 : ℚ) : ℝ) 0
        rw [hd0_eq, hd00_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]
        simp only [Rat.cast_zero]; exact MixedError.refl 0
    · refine ⟨⟨h2.1, ?_⟩, ⟨h0.1, ?_⟩, ⟨h0.1, ?_⟩⟩
      · change MixedError (Model.toReal (d 1).x) (d₀ 1).x ((0 : ℚ) : ℝ) 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [h2.2]; simp only [Rat.cast_zero]; exact MixedError.refl 2
      · change MixedError (Model.toReal (d 1).y) (d₀ 1).y ((0 : ℚ) : ℝ) 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]
        simp only [Rat.cast_zero]; exact MixedError.refl 0
      · change MixedError (Model.toReal (d 1).z) (d₀ 1).z ((0 : ℚ) : ℝ) 0
        rw [hd1_eq, hd01_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]
        simp only [Rat.cast_zero]; exact MixedError.refl 0
  have hcoeffEval : ∀ m : Fin 2, LJFloatError.IsLJPairCoeffEval FloatFormat.binary32 1 1 (d m) (d₀ m) ((0 : ℚ) : ℝ) (coeff m) := by
    intro m; fin_cases m
    · simpa [coeff] using hc0.2.2.2.2.2.2
    · simpa [coeff] using hc1.2.2.2.2.2.2
  have hc0b : Model.isFinite (coeff 0) = true ∧ |Model.toReal (coeff 0)| ≤ 16 := ⟨hc0.2.1, hc0.2.2.1⟩
  have hc1b : Model.isFinite (coeff 1) = true ∧ |Model.toReal (coeff 1)| ≤ 16 := ⟨hc1.2.1, hc1.2.2.1⟩
  have h0b : Model.isFinite (0 : Model .binary32) = true ∧ |Model.toReal (0 : Model .binary32)| ≤ 0 :=
    ⟨h0.1, by rw [h0.2]; norm_num⟩
  have hx0 : Model.isFinite (d 0).x = true ∧ |Model.toReal (d 0).x| ≤ 2 := ⟨h2.1, by rw [hd0_eq]; dsimp; rw [h2.2]; norm_num⟩
  have hy0 : Model.isFinite (d 0).y = true ∧ |Model.toReal (d 0).y| ≤ 2 := ⟨h0.1, by rw [hd0_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hz0 : Model.isFinite (d 0).z = true ∧ |Model.toReal (d 0).z| ≤ 2 := ⟨h0.1, by rw [hd0_eq]; dsimp; rw [show (Model.posZero FloatFormat.binary32).toReal = 0 from h0.2]; norm_num⟩
  have hmx0 := mul_fin_bound (Or.inl rfl) hx0 hc0b (by norm_num) (by norm_num) (by norm_num)
  have hmx1 := mul_fin_bound (Or.inl rfl) hx0 hc1b (by norm_num) (by norm_num) (by norm_num)
  have hmy0 := mul_fin_bound (Or.inl rfl) hy0 hc0b (by norm_num) (by norm_num) (by norm_num)
  have hmy1 := mul_fin_bound (Or.inl rfl) hy0 hc1b (by norm_num) (by norm_num) (by norm_num)
  have hmz0 := mul_fin_bound (Or.inl rfl) hz0 hc0b (by norm_num) (by norm_num) (by norm_num)
  have hmz1 := mul_fin_bound (Or.inl rfl) hz0 hc1b (by norm_num) (by norm_num) (by norm_num)
  have hsx1 := sub_fin_bound (Or.inl rfl) h0b hmx0 (by norm_num)
  have hsx2 := sub_fin_bound (Or.inl rfl) hsx1 hmx1 (by norm_num)
  have hsy1 := sub_fin_bound (Or.inl rfl) h0b hmy0 (by norm_num)
  have hsy2 := sub_fin_bound (Or.inl rfl) hsy1 hmy1 (by norm_num)
  have hsz1 := sub_fin_bound (Or.inl rfl) h0b hmz0 (by norm_num)
  have hsz2 := sub_fin_bound (Or.inl rfl) hsz1 hmz1 (by norm_num)
  have hstep : ∀ m : Fin 2, LJFloatError.IsLJAccumStep FloatFormat.binary32 (coeff m) (d m) (acc m.castSucc) (acc m.succ) := by
    intro m; fin_cases m
    · exact ⟨Or.inr (Or.inr (Or.inr rfl)), Or.inr (Or.inr (Or.inr rfl)), Or.inr (Or.inr (Or.inr rfl))⟩
    · exact ⟨Or.inr (Or.inr (Or.inr rfl)), Or.inr (Or.inr (Or.inr rfl)), Or.inr (Or.inr (Or.inr rfl))⟩
  have hfin : Model.isFinite (acc 2).x = true ∧ Model.isFinite (acc 2).y = true ∧ Model.isFinite (acc 2).z = true :=
    ⟨hsx2.1, hsy2.1, hsz2.1⟩
  have hLo : ∀ m : Fin 2, ((1 : ℚ) : ℝ) ≤ ‖d₀ m‖ := by
    intro m; fin_cases m
    · rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num
    · rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨2, 0, 0⟩ from hd01_eq, vec3_norm_200]; norm_num
  have hHi : ∀ m : Fin 2, ‖d₀ m‖ ≤ ((3 : ℚ) : ℝ) := by
    intro m; fin_cases m
    · rw [show d₀ ((fun i => i) ⟨0, by omega⟩) = ⟨2, 0, 0⟩ from hd00_eq, vec3_norm_200]; norm_num
    · rw [show d₀ ((fun i => i) ⟨1, by omega⟩) = ⟨2, 0, 0⟩ from hd01_eq, vec3_norm_200]; norm_num
  have hcert := CertifiedBounds.ljTotalForceAccum_error_cert FloatFormat.isIEEE_binary32 h2 h24
    (by norm_num) hLo hHi (by norm_num) (by norm_num) le_rfl le_rfl
    huEq hηEq ⟨h1.1, by rw [h1.2]; norm_num⟩ hsig2 hdExact hu hcoeffEval rfl hstep hfin 4 hfinBound
  have h2eq : (⟨2, by omega⟩ : Fin 3) = (2 : Fin 3) := rfl
  simpa only [Rat.cast_one, h2eq] using hcert

/-- `W-27`: PBC-boundary-wrapping witness for `NeighborList.verletReuse_complete_of_top2` (`N = 2`,
atoms straddling `x = 0` / `x = 12` and crossing the periodic wrap). -/
theorem witness_verletReuse_complete_of_top2 :
    let box : PBC.Box ℝ := ⟨12, 12, 12⟩
    let cfg : NeighborList.VerletConfig ℝ :=
      { rc := 2, rSkin := 1, deltaRound := 1 / 1000 }
    let pos : Fin 2 → Vec3 ℝ := ![⟨239 / 20, 1, 1⟩, ⟨1 / 20, 1, 1⟩]
    let stored : Fin 2 → Finset (Fin 2) := ![({1} : Finset (Fin 2)), ({0} : Finset (Fin 2))]
    ∀ i j : Fin 2, i ≠ j → ‖PBC.minImage box (pos i) (pos j)‖ ≤ cfg.rc → j ∈ stored i := by
  intro box cfg pos stored
  let ref : Fin 2 → Vec3 ℝ := ![⟨1 / 5, 1, 1⟩, ⟨59 / 5, 1, 1⟩]
  have hcomplete : ∀ i j : Fin 2, i ≠ j →
      ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound → j ∈ stored i := by
    intro i j hij _
    fin_cases i <;> fin_cases j <;> first | exact absurd rfl hij | simp [stored]
  have hdisp0 : ‖PBC.minImage box (ref 0) (pos 0)‖ = 1 / 4 := by
    have hmi : PBC.minImage box (ref 0) (pos 0) = ⟨-1 / 4, 0, 0⟩ := by
      have hx : PBC.minImage1D 12 ((239 / 20 : ℝ) - 5⁻¹) = -1 / 4 := by
        unfold PBC.minImage1D PBC.symRound; norm_num
      have h0 : PBC.minImage1D 12 (0 : ℝ) = 0 := by
        unfold PBC.minImage1D PBC.symRound; norm_num
      ext <;> simp [PBC.minImage, PBC.minImageVec, box, ref, pos, hx, h0]
    rw [hmi]
    have hsq : Vec3.normSq (⟨-1 / 4, 0, 0⟩ : Vec3 ℝ) = (1 / 4) ^ 2 := by
      unfold Vec3.normSq Vec3.dot; norm_num
    change Real.sqrt (Vec3.normSq (⟨-1 / 4, 0, 0⟩ : Vec3 ℝ)) = 1 / 4
    rw [hsq, Real.sqrt_sq (by norm_num)]
  have hdisp1 : ‖PBC.minImage box (ref 1) (pos 1)‖ = 1 / 4 := by
    have hmi : PBC.minImage box (ref 1) (pos 1) = ⟨1 / 4, 0, 0⟩ := by
      have hx : PBC.minImage1D 12 ((20⁻¹ : ℝ) - 59 / 5) = 1 / 4 := by
        unfold PBC.minImage1D PBC.symRound; norm_num
      have h0 : PBC.minImage1D 12 (0 : ℝ) = 0 := by
        unfold PBC.minImage1D PBC.symRound; norm_num
      ext <;> simp [PBC.minImage, PBC.minImageVec, box, ref, pos, hx, h0]
    rw [hmi]
    have hsq : Vec3.normSq (⟨1 / 4, 0, 0⟩ : Vec3 ℝ) = (1 / 4) ^ 2 := by
      unfold Vec3.normSq Vec3.dot; norm_num
    change Real.sqrt (Vec3.normSq (⟨1 / 4, 0, 0⟩ : Vec3 ℝ)) = 1 / 4
    rw [hsq, Real.sqrt_sq (by norm_num)]
  have htop2 : NeighborList.top2DispSum (fun i => ‖PBC.minImage box (ref i) (pos i)‖) ≤
      cfg.rSkin - cfg.deltaRound := by
    unfold NeighborList.top2DispSum NeighborList.top2PairStep
    change (List.foldl (fun p i =>
        let x := ‖PBC.minImage box (ref i) (pos i)‖
        if p.1 ≤ x then (x, p.1) else if p.2 ≤ x then (p.1, x) else p)
      (0, 0) ([0, 1] : List (Fin 2))).1 +
      (List.foldl (fun p i =>
        let x := ‖PBC.minImage box (ref i) (pos i)‖
        if p.1 ≤ x then (x, p.1) else if p.2 ≤ x then (p.1, x) else p)
      (0, 0) ([0, 1] : List (Fin 2))).2 ≤ cfg.rSkin - cfg.deltaRound
    simp only [List.foldl_cons, List.foldl_nil, hdisp0, hdisp1]
    dsimp [cfg]
    norm_num
  exact NeighborList.verletReuse_complete_of_top2 box
    ⟨by norm_num, by norm_num, by norm_num⟩ cfg ref pos stored hcomplete htop2

/-- `W-28`: Concrete zero-hypothesis witness for order-4 and order-5 cardinal B-splines
(non-negativity, compact support, partition of unity, exact derivative, and periodic derivative sum zero)
at `u = 1/3` on grid `K = 6`. -/
theorem witness_bspline_order4_5_partition_deriv :
    let u : ℝ := 1 / 3
    0 ≤ ForceField.SPME.bspline 4 u ∧
    0 ≤ ForceField.SPME.bspline 5 u ∧
    ForceField.SPME.bspline 4 0 = 0 ∧
    ForceField.SPME.bspline 5 5 = 0 ∧
    (∑ k : Fin 4, ForceField.SPME.bspline 4 (Int.fract u + (k.val : ℝ))) = 1 ∧
    (∑ k : Fin 5, ForceField.SPME.bspline 5 (Int.fract u + (k.val : ℝ))) = 1 ∧
    HasDerivAt (ForceField.SPME.bspline 4) (ForceField.SPME.bsplineDeriv 4 u) u ∧
    HasDerivAt (ForceField.SPME.bspline 5) (ForceField.SPME.bsplineDeriv 5 u) u ∧
    (∑ n : Fin 6, ForceField.SPME.periodicBspline 5 6 u n) = 1 ∧
    (∑ n : Fin 6, ForceField.SPME.periodicBsplineDeriv 5 6 u n) = 0 := by
  intro u
  exact ⟨ForceField.SPME.bspline_nonneg (by omega) u,
    ForceField.SPME.bspline_nonneg (by omega) u,
    ForceField.SPME.bspline_support (by omega) (Or.inl le_rfl),
    ForceField.SPME.bspline_support (by omega) (Or.inr (by norm_num)),
    ForceField.SPME.bspline_partition_of_unity (by omega) u,
    ForceField.SPME.bspline_partition_of_unity (by omega) u,
    ForceField.SPME.hasDerivAt_bspline (by omega) u,
    ForceField.SPME.hasDerivAt_bspline (by omega) u,
    ForceField.SPME.periodicBspline_sum_eq_one (by omega) (by omega) u,
    ForceField.SPME.bsplineDeriv_sum_zero (by omega) (by omega) u⟩

/-- `W-29`: Concrete zero-hypothesis witness for order-5 3D SPME reciprocal-space theorems on a
2-charge periodic dipole (`N = 2`, `K = (6, 6, 6)`, `p = 5`): charge conservation, non-negativity,
Parseval convolution equivalence, discrete grid-shift invariance, and exact analytical gradient. -/
theorem witness_spmeRecipForce_eq_neg_grad :
    let p : ForceField.SPME.SPMEParams 2 6 6 6 :=
      { ewald :=
          { ke := 138
            alpha := 1
            rc := 4
            box := ⟨10, 10, 10⟩
            charges := ![1, -1]
            excluded := fun _ _ => false
            is14 := fun _ _ => false
            scale14 := 1 / 2
            kVecs := []
            excPbc := false
            includeBackground := true
            includeDipole := false
            epsilonSurf := 1 }
        order := 5 }
    let r : Fin 2 → Vec3 ℝ := ![⟨1 / 2, 1, 3 / 2⟩, ⟨5 / 2, 2, 7 / 2⟩]
    (∑ n : ForceField.SPME.GridIdx 6 6 6, ForceField.SPME.spmeChargeGrid p r n) = 0 ∧
    0 ≤ ForceField.SPME.spmeRecipEnergy p r ∧
    ForceField.SPME.spmeRecipEnergy p r =
      (1 / 2 : ℝ) * ∑ n : ForceField.SPME.GridIdx 6 6 6,
        ForceField.SPME.spmeChargeGrid p r n * ForceField.SPME.spmePotentialGrid p r n ∧
    ForceField.SPME.spmeRecipEnergy p
        (fun i => r i + ForceField.SPME.gridShiftVec p.ewald.box 6 6 6 1 (-2) 3) =
      ForceField.SPME.spmeRecipEnergy p r ∧
    ∀ i : Fin 2,
      HasGradientAt (fun ri => ForceField.SPME.spmeRecipEnergy p (Function.update r i ri))
        (-ForceField.SPME.spmeRecipForce p r i) (r i) := by
  intro p r
  have hbox : p.ewald.box.pos := ⟨by norm_num [p], by norm_num [p], by norm_num [p]⟩
  have hq0 : ∑ i : Fin 2, p.ewald.charges i = 0 := by
    simp [Fin.sum_univ_two, p]
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · rw [ForceField.SPME.spmeGrid_charge_conserved p (by dsimp [p]; omega)
      (by omega) (by omega) (by omega) r, hq0]
  · exact ForceField.SPME.spmeRecipEnergy_nonneg p (by norm_num [p]) hbox r
  · exact ForceField.SPME.spmeRecipEnergy_parseval_conv p r
  · exact ForceField.SPME.spmeRecipEnergy_grid_shift_invariant p hbox
      (by omega) (by omega) (by omega) 1 (-2) 3 r
  · intro i
    exact ForceField.SPME.spmeRecipForce_eq_neg_grad p (by dsimp [p]; omega)
      (by omega) (by omega) (by omega) r i

/-- `W-30`: Concrete zero-hypothesis witness for full 6-term order-5 SPME (`spmeEnergy_total_eq_neg_grad`
and `spmeEnergy_total_grid_shift_invariant`) on a neutral 3-atom water molecule with O–H exclusions. -/
theorem witness_spmeEnergy_total_eq_neg_grad :
    let p : ForceField.SPME.SPMEParams 3 6 6 6 :=
      { ewald :=
          { ke := 138
            alpha := 1
            rc := 4
            box := ⟨10, 10, 10⟩
            charges := ![-2, 1, 1]
            excluded := fun i j =>
              decide ((i = 0 ∧ j = 1) ∨ (i = 1 ∧ j = 0) ∨ (i = 0 ∧ j = 2) ∨ (i = 2 ∧ j = 0))
            is14 := fun _ _ => false
            scale14 := 1 / 2
            kVecs := []
            excPbc := false
            includeBackground := true
            includeDipole := true
            epsilonSurf := 1 }
        order := 5 }
    let r : Fin 3 → Vec3 ℝ := ![⟨0, 0, 0⟩, ⟨2, 0, 0⟩, ⟨0, 2, 0⟩]
    ForceField.SPME.spmeEnergy p
        (fun i => r i + ForceField.SPME.gridShiftVec p.ewald.box 6 6 6 1 2 (-1)) =
      ForceField.SPME.spmeEnergy p r ∧
    ∀ i : Fin 3,
      HasGradientAt (fun ri => ForceField.SPME.spmeEnergy p (Function.update r i ri))
        (-ForceField.SPME.spmeForce p r i) (r i) := by
  intro p r
  have hbox : p.ewald.box.pos := ⟨by norm_num [p], by norm_num [p], by norm_num [p]⟩
  have hq0 : ∑ i : Fin 3, p.ewald.charges i = 0 := by
    simp [Fin.sum_univ_three, p]; norm_num
  refine ⟨ForceField.SPME.spmeEnergy_total_grid_shift_invariant p hbox
    (by omega) (by omega) (by omega) (Or.inr hq0) 1 2 (-1) r, ?_⟩
  intro i
  have hmi1D_0 : PBC.minImage1D 10 0 = 0 := by unfold PBC.minImage1D PBC.symRound; norm_num
  have hmi1D_2 : PBC.minImage1D 10 2 = 2 := by unfold PBC.minImage1D PBC.symRound; norm_num
  have hmi1D_m2 : PBC.minImage1D 10 (-2) = -2 := by unfold PBC.minImage1D PBC.symRound; norm_num
  have hmi12 : PBC.minImage p.ewald.box (r 1) (r 2) = ⟨-2, 2, 0⟩ := by
    ext <;> simp [PBC.minImage, PBC.minImageVec, p, r, hmi1D_0, hmi1D_2, hmi1D_m2]
  have hmi21 : PBC.minImage p.ewald.box (r 2) (r 1) = -⟨-2, 2, 0⟩ := by
    rw [PBC.minImage_neg p.ewald.box (r 1) (r 2), hmi12]
  have hsq8 : Vec3.normSq (⟨-2, 2, 0⟩ : Vec3 ℝ) = 8 := by unfold Vec3.normSq Vec3.dot; norm_num
  have hn8_ne0 : Vec3.norm (⟨-2, 2, 0⟩ : Vec3 ℝ) ≠ 0 := by
    unfold Vec3.norm; rw [hsq8]; exact ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  have hn8_ne4 : Vec3.norm (⟨-2, 2, 0⟩ : Vec3 ℝ) ≠ 4 := by
    unfold Vec3.norm; rw [hsq8]
    intro h
    have hsq : Real.sqrt (8 : ℝ) ^ 2 = 4 ^ 2 := congrArg (· ^ 2) h
    rw [Real.sq_sqrt (by norm_num)] at hsq
    norm_num at hsq
  have hn8neg_ne0 : Vec3.norm (-⟨-2, 2, 0⟩ : Vec3 ℝ) ≠ 0 := by
    unfold Vec3.norm; rw [Vec3.normSq_neg, hsq8]; exact ne_of_gt (Real.sqrt_pos.mpr (by norm_num))
  have hn8neg_ne4 : Vec3.norm (-⟨-2, 2, 0⟩ : Vec3 ℝ) ≠ 4 := by
    unfold Vec3.norm; rw [Vec3.normSq_neg, hsq8]
    intro h
    have hsq : Real.sqrt (8 : ℝ) ^ 2 = 4 ^ 2 := congrArg (· ^ 2) h
    rw [Real.sq_sqrt (by norm_num)] at hsq
    norm_num at hsq
  refine ForceField.SPME.spmeEnergy_total_eq_neg_grad p (by dsimp [p]; omega)
    (by omega) (by omega) (by omega) r
    hbox (by norm_num [p]) ⟨by norm_num [p], by norm_num [p], by norm_num [p]⟩ ?_ ?_ ?_ i
  · intro a b hab hexc
    fin_cases a <;> fin_cases b <;>
      first
      | exact absurd rfl hab
      | (exfalso; revert hexc; decide)
      | (change (PBC.minImage p.ewald.box (r 1) (r 2)).norm ≠ 0 ∧
            (PBC.minImage p.ewald.box (r 1) (r 2)).norm ≠ p.ewald.rc
         rw [hmi12]; exact ⟨hn8_ne0, hn8_ne4⟩)
      | (change (PBC.minImage p.ewald.box (r 2) (r 1)).norm ≠ 0 ∧
            (PBC.minImage p.ewald.box (r 2) (r 1)).norm ≠ p.ewald.rc
         rw [hmi21]; exact ⟨hn8neg_ne0, hn8neg_ne4⟩)
  · intro hpbc; exact absurd hpbc (by simp [p])
  · intro a b _ _ h14; simp [ForceField.Ewald.isPair14, p] at h14

end AtomsLean.Witnesses

end
