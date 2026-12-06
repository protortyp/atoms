module

public import AtomsLean.Vec3
public import Mathlib.Basic.Real.Basic
public import Mathlib.Algebra.Order.Archimedean.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.PBC

/-- Orthorhombic periodic simulation box. -/
structure Box (α : Type*) where
  lx : α
  ly : α
  lz : α
  deriving Repr, BEq, DecidableEq

namespace Box

def cubic {α : Type*} (L : α) : Box α :=
  ⟨L, L, L⟩

def pos (b : Box ℝ) : Prop :=
  0 < b.lx ∧ 0 < b.ly ∧ 0 < b.lz

def volume {α : Type*} [Mul α] (b : Box α) : α :=
  b.lx * b.ly * b.lz

end Box

/-- Round half-away-from-zero so `symRound (-x) = -symRound x` holds at half-integers. -/
noncomputable def symRound (x : ℝ) : ℤ :=
  if 0 ≤ x then ⌊x + 1 / 2⌋ else -⌊-x + 1 / 2⌋

noncomputable def minImage1D (L dx : ℝ) : ℝ :=
  dx - L * (symRound (dx / L) : ℝ)

noncomputable def minImageVec (box : Box ℝ) (d : Vec3 ℝ) : Vec3 ℝ :=
  ⟨minImage1D box.lx d.x, minImage1D box.ly d.y, minImage1D box.lz d.z⟩

/-- Minimum-image displacement from `ri` to `rj`. -/
noncomputable def minImage (box : Box ℝ) (ri rj : Vec3 ℝ) : Vec3 ℝ :=
  minImageVec box (rj - ri)

noncomputable def wrapPos1D (L x : ℝ) : ℝ :=
  x - L * (⌊x / L⌋ : ℝ)

noncomputable def wrapPos (box : Box ℝ) (r : Vec3 ℝ) : Vec3 ℝ :=
  ⟨wrapPos1D box.lx r.x, wrapPos1D box.ly r.y, wrapPos1D box.lz r.z⟩

/-! ### Executable `Float` Counterparts -/

def symRoundFloat (x : Float) : Float :=
  Float.round x

def minImage1DFloat (L dx : Float) : Float :=
  dx - L * Float.round (dx / L)

def minImageVecFloat (box : Box Float) (d : Vec3 Float) : Vec3 Float :=
  ⟨minImage1DFloat box.lx d.x, minImage1DFloat box.ly d.y, minImage1DFloat box.lz d.z⟩

/-- Minimum-image displacement from `ri` to `rj` in IEEE-754 `Float`. -/
def minImageFloat (box : Box Float) (ri rj : Vec3 Float) : Vec3 Float :=
  minImageVecFloat box (rj - ri)

def wrapPos1DFloat (L x : Float) : Float :=
  let w := x - L * Float.floor (x / L)
  -- Clamp floor underflow (e.g. x = -1e-17) strictly into [0, L).
  if w >= L then
    0.0
  else if w < 0.0 then
    let w' := w + L
    if w' >= L then 0.0 else w'
  else
    w

def wrapPosFloat (box : Box Float) (r : Vec3 Float) : Vec3 Float :=
  ⟨wrapPos1DFloat box.lx r.x, wrapPos1DFloat box.ly r.y, wrapPos1DFloat box.lz r.z⟩

/-! ### Exact `ℝ` Proofs (M1-01, M1-02) -/

theorem symRound_zero : symRound 0 = 0 := by
  unfold symRound
  simp only [le_refl, ↓reduceIte, zero_add]
  norm_num [Int.floor_eq_iff]

theorem symRound_neg (x : ℝ) : symRound (-x) = -symRound x := by
  rcases lt_trichotomy x 0 with hlt | rfl | hgt
  · have hnot : ¬ (0 ≤ x) := not_le.mpr hlt
    have hpos : 0 ≤ -x := le_of_lt (neg_pos.mpr hlt)
    unfold symRound
    simp [hnot, hpos]
  · simp [symRound_zero]
  · have hpos : 0 ≤ x := le_of_lt hgt
    have hnot : ¬ (0 ≤ -x) := not_le.mpr (neg_lt_zero.mpr hgt)
    unfold symRound
    simp [hpos, hnot]

theorem abs_sub_symRound (x : ℝ) : |x - (symRound x : ℝ)| ≤ 1 / 2 := by
  unfold symRound
  split_ifs with h
  · have h1 : (⌊x + 1 / 2⌋ : ℝ) ≤ x + 1 / 2 := Int.floor_le (x + 1 / 2)
    have h2 : x + 1 / 2 < (⌊x + 1 / 2⌋ : ℝ) + 1 := Int.lt_floor_add_one (x + 1 / 2)
    rw [abs_le]
    constructor <;> linarith
  · have h1 : (⌊-x + 1 / 2⌋ : ℝ) ≤ -x + 1 / 2 := Int.floor_le (-x + 1 / 2)
    have h2 : -x + 1 / 2 < (⌊-x + 1 / 2⌋ : ℝ) + 1 := Int.lt_floor_add_one (-x + 1 / 2)
    push_cast
    rw [abs_le]
    constructor <;> linarith

theorem minImage1D_neg (L dx : ℝ) : minImage1D L (-dx) = -minImage1D L dx := by
  unfold minImage1D
  rw [neg_div, symRound_neg]
  push_cast
  ring

theorem abs_minImage1D_le {L : ℝ} (hL : 0 < L) (dx : ℝ) : |minImage1D L dx| ≤ L / 2 := by
  unfold minImage1D
  have hNe : L ≠ 0 := ne_of_gt hL
  have hfac : dx - L * (symRound (dx / L) : ℝ) = L * (dx / L - (symRound (dx / L) : ℝ)) := by
    field_simp
  rw [hfac, abs_mul, abs_of_pos hL]
  have hb := abs_sub_symRound (dx / L)
  nlinarith

/-- **M1-01**: Minimum-image displacement is antisymmetric: `Δ(rⱼ, rᵢ) = -Δ(rᵢ, rⱼ)`. -/
theorem minImage_neg (box : Box ℝ) (ri rj : Vec3 ℝ) :
    minImage box rj ri = -minImage box ri rj := by
  ext <;> simp [minImage, minImageVec]
  · rw [show ri.x - rj.x = -(rj.x - ri.x) by ring, minImage1D_neg]
  · rw [show ri.y - rj.y = -(rj.y - ri.y) by ring, minImage1D_neg]
  · rw [show ri.z - rj.z = -(rj.z - ri.z) by ring, minImage1D_neg]

/-- **M1-02**: Each component of minimum-image displacement satisfies `|Δ_k| ≤ L_k / 2`. -/
theorem minImage_bounded (box : Box ℝ) (hL : box.pos) (ri rj : Vec3 ℝ) :
    |(minImage box ri rj).x| ≤ box.lx / 2 ∧
    |(minImage box ri rj).y| ≤ box.ly / 2 ∧
    |(minImage box ri rj).z| ≤ box.lz / 2 :=
  ⟨abs_minImage1D_le hL.1 _, abs_minImage1D_le hL.2.1 _, abs_minImage1D_le hL.2.2 _⟩

theorem wrapPos1D_nonneg {L : ℝ} (hL : 0 < L) (x : ℝ) : 0 ≤ wrapPos1D L x := by
  unfold wrapPos1D
  have h1 : (⌊x / L⌋ : ℝ) ≤ x / L := Int.floor_le (x / L)
  have hmul : L * (⌊x / L⌋ : ℝ) ≤ L * (x / L) := mul_le_mul_of_nonneg_left h1 (le_of_lt hL)
  rw [mul_div_cancel₀ _ (ne_of_gt hL)] at hmul
  linarith

theorem wrapPos1D_lt {L : ℝ} (hL : 0 < L) (x : ℝ) : wrapPos1D L x < L := by
  unfold wrapPos1D
  have h2 : x / L < (⌊x / L⌋ : ℝ) + 1 := Int.lt_floor_add_one (x / L)
  have hmul : L * (x / L) < L * ((⌊x / L⌋ : ℝ) + 1) := mul_lt_mul_of_pos_left h2 hL
  rw [mul_div_cancel₀ _ (ne_of_gt hL)] at hmul
  linarith

end AtomsLean.PBC

end
