module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.ForceField.Coulomb
public import AtomsLean.ForceField.Ewald
public import Std.Data.HashMap
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.Calculus
public import Mathlib.Analysis.Calculus.Deriv.Add
public import Mathlib.Analysis.Calculus.Deriv.Inv
public import Mathlib.Analysis.Calculus.Deriv.Mul
public import Mathlib.Analysis.Calculus.Deriv.Pow
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Mul
public import Mathlib.Analysis.SpecialFunctions.ExpDeriv
public import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
public import Mathlib.Topology.Algebra.InfiniteSum.Basic
public import Mathlib.Topology.Algebra.InfiniteSum.Group
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.ForceField.SPME

open AtomsLean
open AtomsLean.ForceField.Ewald

/-! ### Cardinal B-Splines (`bspline : ℕ → ℝ → ℝ`) -/

/-- Cardinal B-spline `M_n(u)` of order `n` (Essmann et al., J. Chem. Phys. 1995):
`M_2(u) = max(0, 1 - |u - 1|)` and `M_n(u) = (u/(n-1)) M_{n-1}(u) + ((n-u)/(n-1)) M_{n-1}(u-1)`
for `n ≥ 3`. -/
noncomputable def bspline : ℕ → ℝ → ℝ
  | 0, _ => 0
  | 1, u => if 0 ≤ u ∧ u < 1 then 1 else 0
  | 2, u => max 0 (1 - |u - 1|)
  | n + 3, u =>
    (u / ((n + 2 : ℕ) : ℝ)) * bspline (n + 2) u +
      ((((n + 3 : ℕ) : ℝ) - u) / ((n + 2 : ℕ) : ℝ)) * bspline (n + 2) (u - 1)

/-- Analytic derivative `M_n'(u) = M_{n-1}(u) - M_{n-1}(u - 1)` for `n ≥ 3`. -/
noncomputable def bsplineDeriv (n : ℕ) (u : ℝ) : ℝ :=
  bspline (n - 1) u - bspline (n - 1) (u - 1)

theorem bspline_two_eq (u : ℝ) : bspline 2 u = max 0 (1 - |u - 1|) := rfl

theorem bspline_rec {n : ℕ} (hn : 3 ≤ n) (u : ℝ) :
    bspline n u =
      (u / ((n - 1 : ℕ) : ℝ)) * bspline (n - 1) u +
        (((n : ℝ) - u) / ((n - 1 : ℕ) : ℝ)) * bspline (n - 1) (u - 1) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  simp [bspline]

/-- Compact support of cardinal B-splines: `M_n(u) = 0` outside `(0, n)` for `n ≥ 2`. -/
theorem bspline_support {n : ℕ} (hn : 2 ≤ n) {u : ℝ} (hu : u ≤ 0 ∨ (n : ℝ) ≤ u) :
    bspline n u = 0 := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  clear hn
  induction k generalizing u with
  | zero =>
    rw [bspline_two_eq, max_eq_left_iff]
    rcases hu with h0 | h2
    · rw [abs_of_nonpos (by linarith)]; linarith
    · rw [abs_of_nonneg (by norm_num at h2; linarith)]; norm_num at h2; linarith
  | succ k ih =>
    have hrec := bspline_rec (n := k + 3) (by omega) u
    rw [hrec]
    have hsub : k + 3 - 1 = k + 2 := by omega
    rw [hsub]
    rcases hu with h0 | hhi
    · have h1 : bspline (k + 2) u = 0 := ih (Or.inl h0)
      have h2 : bspline (k + 2) (u - 1) = 0 := ih (Or.inl (by linarith))
      rw [h1, h2]; ring
    · have hhi' : ((k + 2 : ℕ) : ℝ) ≤ u - 1 := by push_cast at hhi ⊢; linarith
      have h1 : bspline (k + 2) u = 0 := ih (Or.inr (by linarith))
      have h2 : bspline (k + 2) (u - 1) = 0 := ih (Or.inr hhi')
      rw [h1, h2]; ring

/-- Non-negativity of cardinal B-splines: `0 ≤ M_n(u)` for all `n ≥ 2` and `u ∈ ℝ`. -/
theorem bspline_nonneg {n : ℕ} (hn : 2 ≤ n) (u : ℝ) : 0 ≤ bspline n u := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  clear hn
  induction k generalizing u with
  | zero => exact le_max_left 0 _
  | succ k ih =>
    rw [bspline_rec (n := k + 3) (by omega) u]
    have hsub : k + 3 - 1 = k + 2 := by omega
    rw [hsub]
    have hden : (0 : ℝ) ≤ ((k + 2 : ℕ) : ℝ) := by positivity
    have ht1 : 0 ≤ (u / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) u := by
      by_cases hu : u ≤ 0
      · rw [bspline_support (by omega) (Or.inl hu), mul_zero]
      · exact mul_nonneg (div_nonneg (le_of_not_ge hu) hden) (ih u)
    have ht2 : 0 ≤ ((((k + 3 : ℕ) : ℝ) - u) / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) (u - 1) := by
      by_cases hu : ((k + 3 : ℕ) : ℝ) ≤ u
      · have hhi : ((k + 2 : ℕ) : ℝ) ≤ u - 1 := by push_cast at hu ⊢; linarith
        rw [bspline_support (by omega) (Or.inr hhi), mul_zero]
      · exact mul_nonneg (div_nonneg (by linarith) hden) (ih (u - 1))
    exact add_nonneg ht1 ht2

/-- Continuity of cardinal B-splines `M_n` on `ℝ` for all `n ≥ 2`. -/
theorem bspline_continuous {n : ℕ} (hn : 2 ≤ n) : Continuous (bspline n) := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  clear hn
  induction k with
  | zero =>
    have hfn : bspline 2 = fun u : ℝ => max 0 (1 - |u - 1|) := rfl
    rw [hfn]
    exact continuous_const.max (continuous_const.sub (continuous_id.sub continuous_const).abs)
  | succ k ih =>
    have hfn : bspline (k + 3) = fun u : ℝ =>
        (u / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) u +
          ((((k + 3 : ℕ) : ℝ) - u) / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) (u - 1) := by
      funext u
      have h := bspline_rec (n := k + 3) (by omega) u
      have hsub : k + 3 - 1 = k + 2 := by omega
      rwa [hsub] at h
    rw [hfn]
    exact ((continuous_id.div_const _).mul ih).add
      (((continuous_const.sub continuous_id).div_const _).mul
        (ih.comp (continuous_id.sub continuous_const)))

private theorem hasDerivAt_max_zero_sq (t : ℝ) :
    HasDerivAt (fun x : ℝ => (max (0 : ℝ) x) ^ 2) (2 * max (0 : ℝ) t) t := by
  rcases lt_trichotomy t 0 with hlt | rfl | hgt
  · have hev : (fun x : ℝ => (max (0 : ℝ) x) ^ 2) =ᶠ[nhds t] fun _ => (0 : ℝ) := by
      filter_upwards [(isOpen_gt' (0 : ℝ)).mem_nhds hlt] with x hx
      simp [max_eq_left (le_of_lt hx)]
    rw [max_eq_left (le_of_lt hlt), mul_zero]
    exact (hasDerivAt_const t (0 : ℝ)).congr_of_eventuallyEq hev
  · rw [max_self, mul_zero, hasDerivAt_iff_tendsto_slope_zero]
    have hle : ∀ s : ℝ, ‖s⁻¹ • ((max (0 : ℝ) (0 + s)) ^ 2 - (max (0 : ℝ) 0) ^ 2)‖ ≤ |s| := by
      intro s
      simp only [zero_add, max_self, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow,
        sub_zero, smul_eq_mul, Real.norm_eq_abs, abs_mul, abs_inv, abs_pow]
      by_cases hs : s ≤ 0
      · rw [max_eq_left hs]; simp
      · have hpos : 0 < s := lt_of_not_ge hs
        rw [max_eq_right hpos.le, abs_of_pos hpos]
        have hne : s ≠ 0 := ne_of_gt hpos
        rw [sq, ← mul_assoc, inv_mul_cancel₀ hne, one_mul]
    have h0 : ∀ s : ℝ, 0 ≤ ‖s⁻¹ • ((max (0 : ℝ) (0 + s)) ^ 2 - (max (0 : ℝ) 0) ^ 2)‖ :=
      fun _ => norm_nonneg _
    have h0abs : Filter.Tendsto (fun s : ℝ => |s|) (nhds 0) (nhds 0) := by
      simpa using (continuous_abs.continuousAt (x := (0 : ℝ))).tendsto
    have htend : Filter.Tendsto (fun s : ℝ => |s|) (nhdsWithin 0 {0}ᶜ) (nhds 0) :=
      h0abs.mono_left nhdsWithin_le_nhds
    have hnorm : Filter.Tendsto
        (fun s : ℝ => ‖s⁻¹ • ((max (0 : ℝ) (0 + s)) ^ 2 - (max (0 : ℝ) 0) ^ 2)‖)
        (nhdsWithin 0 {0}ᶜ) (nhds 0) :=
      tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds htend h0 hle
    exact tendsto_zero_iff_norm_tendsto_zero.mpr hnorm
  · have hev : (fun x : ℝ => (max (0 : ℝ) x) ^ 2) =ᶠ[nhds t] fun x => x ^ 2 := by
      filter_upwards [(isOpen_lt' (0 : ℝ)).mem_nhds hgt] with x hx
      simp [max_eq_right (le_of_lt hx)]
    rw [max_eq_right hgt.le]
    simpa using (hasDerivAt_pow 2 t).congr_of_eventuallyEq hev

private theorem bspline_three_eq_truncated_power (u : ℝ) :
    bspline 3 u =
      (1 / 2 : ℝ) * (max 0 u) ^ 2 - (3 / 2 : ℝ) * (max 0 (u - 1)) ^ 2 +
      (3 / 2 : ℝ) * (max 0 (u - 2)) ^ 2 - (1 / 2 : ℝ) * (max 0 (u - 3)) ^ 2 := by
  rw [bspline_rec (n := 3) (by omega) u]
  simp only [Nat.reduceSub, Nat.cast_ofNat, bspline_two_eq]
  by_cases h0 : u ≤ 0
  · have a1 : |u - 1| = 1 - u := by rw [abs_of_nonpos (by linarith)]; ring
    have a2 : |u - 1 - 1| = 2 - u := by rw [abs_of_nonpos (by linarith)]; ring
    have b1 : max (0 : ℝ) (1 - (1 - u)) = 0 := max_eq_left (by linarith)
    have b2 : max (0 : ℝ) (1 - (2 - u)) = 0 := max_eq_left (by linarith)
    have m0 : max (0 : ℝ) u = 0 := max_eq_left h0
    have m1 : max (0 : ℝ) (u - 1) = 0 := max_eq_left (by linarith)
    have m2 : max (0 : ℝ) (u - 2) = 0 := max_eq_left (by linarith)
    have m3 : max (0 : ℝ) (u - 3) = 0 := max_eq_left (by linarith)
    rw [a1, a2, b1, b2, m0, m1, m2, m3]; ring
  · by_cases h1 : u ≤ 1
    · have a1 : |u - 1| = 1 - u := by rw [abs_of_nonpos (by linarith)]; ring
      have a2 : |u - 1 - 1| = 2 - u := by rw [abs_of_nonpos (by linarith)]; ring
      have b1 : max (0 : ℝ) (1 - (1 - u)) = 1 - (1 - u) := max_eq_right (by linarith)
      have b2 : max (0 : ℝ) (1 - (2 - u)) = 0 := max_eq_left (by linarith)
      have m0 : max (0 : ℝ) u = u := max_eq_right (by linarith)
      have m1 : max (0 : ℝ) (u - 1) = 0 := max_eq_left (by linarith)
      have m2 : max (0 : ℝ) (u - 2) = 0 := max_eq_left (by linarith)
      have m3 : max (0 : ℝ) (u - 3) = 0 := max_eq_left (by linarith)
      rw [a1, a2, b1, b2, m0, m1, m2, m3]; ring
    · by_cases h2 : u ≤ 2
      · have a1 : |u - 1| = u - 1 := abs_of_nonneg (by linarith)
        have a2 : |u - 1 - 1| = 2 - u := by rw [abs_of_nonpos (by linarith)]; ring
        have b1 : max (0 : ℝ) (1 - (u - 1)) = 1 - (u - 1) := max_eq_right (by linarith)
        have b2 : max (0 : ℝ) (1 - (2 - u)) = 1 - (2 - u) := max_eq_right (by linarith)
        have m0 : max (0 : ℝ) u = u := max_eq_right (by linarith)
        have m1 : max (0 : ℝ) (u - 1) = u - 1 := max_eq_right (by linarith)
        have m2 : max (0 : ℝ) (u - 2) = 0 := max_eq_left (by linarith)
        have m3 : max (0 : ℝ) (u - 3) = 0 := max_eq_left (by linarith)
        rw [a1, a2, b1, b2, m0, m1, m2, m3]; ring
      · by_cases h3 : u ≤ 3
        · have a1 : |u - 1| = u - 1 := abs_of_nonneg (by linarith)
          have a2 : |u - 1 - 1| = u - 2 := by rw [abs_of_nonneg (by linarith)]; ring
          have b1 : max (0 : ℝ) (1 - (u - 1)) = 0 := max_eq_left (by linarith)
          have b2 : max (0 : ℝ) (1 - (u - 2)) = 1 - (u - 2) := max_eq_right (by linarith)
          have m0 : max (0 : ℝ) u = u := max_eq_right (by linarith)
          have m1 : max (0 : ℝ) (u - 1) = u - 1 := max_eq_right (by linarith)
          have m2 : max (0 : ℝ) (u - 2) = u - 2 := max_eq_right (by linarith)
          have m3 : max (0 : ℝ) (u - 3) = 0 := max_eq_left (by linarith)
          rw [a1, a2, b1, b2, m0, m1, m2, m3]; ring
        · have a1 : |u - 1| = u - 1 := abs_of_nonneg (by linarith)
          have a2 : |u - 1 - 1| = u - 2 := by rw [abs_of_nonneg (by linarith)]; ring
          have b1 : max (0 : ℝ) (1 - (u - 1)) = 0 := max_eq_left (by linarith)
          have b2 : max (0 : ℝ) (1 - (u - 2)) = 0 := max_eq_left (by linarith)
          have m0 : max (0 : ℝ) u = u := max_eq_right (by linarith)
          have m1 : max (0 : ℝ) (u - 1) = u - 1 := max_eq_right (by linarith)
          have m2 : max (0 : ℝ) (u - 2) = u - 2 := max_eq_right (by linarith)
          have m3 : max (0 : ℝ) (u - 3) = u - 3 := max_eq_right (by linarith)
          rw [a1, a2, b1, b2, m0, m1, m2, m3]; ring

private theorem bspline_two_diff_eq (u : ℝ) :
    bspline 2 u - bspline 2 (u - 1) =
      max 0 u - 3 * max 0 (u - 1) + 3 * max 0 (u - 2) - max 0 (u - 3) := by
  simp only [bspline_two_eq]
  by_cases h0 : u ≤ 0
  · rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith),
      max_eq_left (by linarith), max_eq_left (by linarith),
      max_eq_left h0, max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith)]
    ring
  · by_cases h1 : u ≤ 1
    · rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith),
        max_eq_right (by linarith), max_eq_left (by linarith),
        max_eq_right (by linarith), max_eq_left (by linarith), max_eq_left (by linarith),
        max_eq_left (by linarith)]
      ring
    · by_cases h2 : u ≤ 2
      · rw [abs_of_nonneg (by linarith), abs_of_nonpos (by linarith),
          max_eq_right (by linarith), max_eq_right (by linarith),
          max_eq_right (by linarith), max_eq_right (by linarith), max_eq_left (by linarith),
          max_eq_left (by linarith)]
        ring
      · by_cases h3 : u ≤ 3
        · rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith),
            max_eq_left (by linarith), max_eq_right (by linarith),
            max_eq_right (by linarith), max_eq_right (by linarith), max_eq_right (by linarith),
            max_eq_left (by linarith)]
          ring
        · rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith),
            max_eq_left (by linarith), max_eq_left (by linarith),
            max_eq_right (by linarith), max_eq_right (by linarith), max_eq_right (by linarith),
            max_eq_right (by linarith)]
          ring

private theorem hasDerivAt_bspline_three (u : ℝ) :
    HasDerivAt (bspline 3) (bspline 2 u - bspline 2 (u - 1)) u := by
  have hfn : bspline 3 = fun x : ℝ =>
      (1 / 2 : ℝ) * (max 0 x) ^ 2 - (3 / 2 : ℝ) * (max 0 (x - 1)) ^ 2 +
      (3 / 2 : ℝ) * (max 0 (x - 2)) ^ 2 - (1 / 2 : ℝ) * (max 0 (x - 3)) ^ 2 :=
    funext bspline_three_eq_truncated_power
  rw [hfn]
  have hd0 : HasDerivAt (fun x : ℝ => (1 / 2 : ℝ) * (max 0 x) ^ 2)
      ((1 / 2 : ℝ) * (2 * max 0 u)) u :=
    (hasDerivAt_max_zero_sq u).const_mul (1 / 2 : ℝ)
  have hd1 : HasDerivAt (fun x : ℝ => (3 / 2 : ℝ) * (max 0 (x - 1)) ^ 2)
      ((3 / 2 : ℝ) * (2 * max 0 (u - 1))) u := by
    have hcomp := (hasDerivAt_max_zero_sq (u - 1)).comp u ((hasDerivAt_id u).sub_const 1)
    simpa using hcomp.const_mul (3 / 2 : ℝ)
  have hd2 : HasDerivAt (fun x : ℝ => (3 / 2 : ℝ) * (max 0 (x - 2)) ^ 2)
      ((3 / 2 : ℝ) * (2 * max 0 (u - 2))) u := by
    have hcomp := (hasDerivAt_max_zero_sq (u - 2)).comp u ((hasDerivAt_id u).sub_const 2)
    simpa using hcomp.const_mul (3 / 2 : ℝ)
  have hd3 : HasDerivAt (fun x : ℝ => (1 / 2 : ℝ) * (max 0 (x - 3)) ^ 2)
      ((1 / 2 : ℝ) * (2 * max 0 (u - 3))) u := by
    have hcomp := (hasDerivAt_max_zero_sq (u - 3)).comp u ((hasDerivAt_id u).sub_const 3)
    simpa using hcomp.const_mul (1 / 2 : ℝ)
  have hcomb := ((hd0.sub hd1).add hd2).sub hd3
  convert hcomb using 1
  rw [bspline_two_diff_eq]
  ring

/-- Cardinal B-spline derivative identity `M_n'(u) = M_{n-1}(u) - M_{n-1}(u - 1)` everywhere on `ℝ`
for every order `n ≥ 3` (in particular all `n ≥ 4`, including OpenMM's `p = 5`). -/
theorem hasDerivAt_bspline {n : ℕ} (hn : 3 ≤ n) (u : ℝ) :
    HasDerivAt (bspline n) (bsplineDeriv n u) u := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  clear hn
  induction k generalizing u with
  | zero => exact hasDerivAt_bspline_three u
  | succ k ih =>
    have hfn : bspline (k + 4) = fun x : ℝ =>
        (x / ((k + 3 : ℕ) : ℝ)) * bspline (k + 3) x +
          ((((k + 4 : ℕ) : ℝ) - x) / ((k + 3 : ℕ) : ℝ)) * bspline (k + 3) (x - 1) := by
      funext x
      have h := bspline_rec (n := k + 4) (by omega) x
      have hsub : k + 4 - 1 = k + 3 := by omega
      rwa [hsub] at h
    rw [hfn]
    have hden_ne : (((k + 3 : ℕ) : ℝ)) ≠ 0 := by positivity
    have hden2_ne : (((k + 2 : ℕ) : ℝ)) ≠ 0 := by positivity
    have hd_l1 : HasDerivAt (fun x : ℝ => x / ((k + 3 : ℕ) : ℝ)) (1 / ((k + 3 : ℕ) : ℝ)) u :=
      (hasDerivAt_id u).div_const _
    have hd_l2 : HasDerivAt (fun x : ℝ => (((k + 4 : ℕ) : ℝ) - x) / ((k + 3 : ℕ) : ℝ))
        (-1 / ((k + 3 : ℕ) : ℝ)) u := by
      simpa using ((hasDerivAt_id u).const_sub (((k + 4 : ℕ) : ℝ))).div_const (((k + 3 : ℕ) : ℝ))
    have hd_s1 : HasDerivAt (bspline (k + 3)) (bspline (k + 2) u - bspline (k + 2) (u - 1)) u := by
      simpa [bsplineDeriv] using ih u
    have hd_s2 : HasDerivAt (fun x : ℝ => bspline (k + 3) (x - 1))
        (bspline (k + 2) (u - 1) - bspline (k + 2) (u - 1 - 1)) u := by
      have hc := (ih (u - 1)).comp u ((hasDerivAt_id u).sub_const 1)
      simpa [bsplineDeriv, Function.comp_def] using hc
    have htot := (hd_l1.mul hd_s1).add (hd_l2.mul hd_s2)
    convert htot using 1
    unfold bsplineDeriv
    have hsub4 : k + 4 - 1 = k + 3 := by omega
    rw [hsub4]
    have hrec1 : ((k + 2 : ℕ) : ℝ) * bspline (k + 3) u =
        u * bspline (k + 2) u + (((k + 3 : ℕ) : ℝ) - u) * bspline (k + 2) (u - 1) := by
      have h := bspline_rec (n := k + 3) (by omega) u
      have hsub3 : k + 3 - 1 = k + 2 := by omega
      rw [hsub3] at h
      rw [h]; field_simp
    have hrec2 : ((k + 2 : ℕ) : ℝ) * bspline (k + 3) (u - 1) =
        (u - 1) * bspline (k + 2) (u - 1) +
          (((k + 3 : ℕ) : ℝ) - (u - 1)) * bspline (k + 2) (u - 1 - 1) := by
      have h := bspline_rec (n := k + 3) (by omega) (u - 1)
      have hsub3 : k + 3 - 1 = k + 2 := by omega
      rw [hsub3] at h
      rw [h]; field_simp
    have hcast : ((k + 4 : ℕ) : ℝ) = ((k + 3 : ℕ) : ℝ) + 1 := by push_cast; ring
    have hcast2 : ((k + 3 : ℕ) : ℝ) = ((k + 2 : ℕ) : ℝ) + 1 := by push_cast; ring
    field_simp
    rw [hcast2] at hrec1 hrec2
    rw [hcast, hcast2]
    have hlhs : (bspline (k + 3) u - bspline (k + 3) (u - 1)) * (((k + 2 : ℕ) : ℝ) + 1) =
        ((k + 2 : ℕ) : ℝ) * bspline (k + 3) u - ((k + 2 : ℕ) : ℝ) * bspline (k + 3) (u - 1) +
          bspline (k + 3) u - bspline (k + 3) (u - 1) := by ring
    rw [hlhs, hrec1, hrec2]
    ring

/-! ### Partition of Unity & Periodic B-Splines -/

private theorem bspline_int_support_finite {n : ℕ} (hn : 2 ≤ n) (u : ℝ) :
    (Function.support fun m : ℤ => bspline n (u - (m : ℝ))).Finite := by
  refine (Set.finite_Icc (⌊u⌋ - (n : ℤ)) ⌊u⌋).subset ?_
  intro m hm
  simp only [Function.mem_support, ne_eq] at hm
  have h1 : 0 < u - (m : ℝ) := by
    by_contra h; exact hm (bspline_support hn (Or.inl (not_lt.mp h)))
  have h2 : u - (m : ℝ) < (n : ℝ) := by
    by_contra h; exact hm (bspline_support hn (Or.inr (not_lt.mp h)))
  have hm_le : m ≤ ⌊u⌋ := Int.le_floor.mpr (by linarith)
  have hm_ge : ⌊u⌋ - (n : ℤ) ≤ m := by
    have hfl : (⌊u⌋ : ℝ) ≤ u := Int.floor_le u
    have hlt : (⌊u⌋ - (n : ℤ) : ℝ) < (m : ℝ) := by push_cast; linarith
    have : ⌊u⌋ - (n : ℤ) < m := by exact_mod_cast hlt
    omega
  exact ⟨hm_ge, hm_le⟩

private theorem summable_bspline_int {n : ℕ} (hn : 2 ≤ n) (u : ℝ) :
    Summable fun m : ℤ => bspline n (u - (m : ℝ)) :=
  summable_of_ne_finset_zero (s := (bspline_int_support_finite hn u).toFinset) fun m hm => by
    by_contra hnz
    exact hm ((Set.Finite.mem_toFinset _).mpr hnz)

/-- Integer-shift partition of unity: `∑'_{m ∈ ℤ} M_n(u - m) = 1` for all `n ≥ 2` and `u ∈ ℝ`. -/
theorem bspline_sum_int_eq_one {n : ℕ} (hn : 2 ≤ n) (u : ℝ) :
    (∑' m : ℤ, bspline n (u - (m : ℝ))) = 1 := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le' hn
  clear hn
  induction k generalizing u with
  | zero =>
    let k0 : ℤ := ⌊u⌋
    have hk0_le : (k0 : ℝ) ≤ u := Int.floor_le u
    have hk0_lt : u < (k0 : ℝ) + 1 := Int.lt_floor_add_one u
    have htsum : (∑' m : ℤ, bspline 2 (u - (m : ℝ))) =
        ∑ m ∈ ({k0 - 1, k0} : Finset ℤ), bspline 2 (u - (m : ℝ)) := by
      refine tsum_eq_sum fun m hm => ?_
      simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hm
      apply bspline_support (by omega)
      by_cases hgt : k0 < m
      · left
        have : (k0 : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast Int.add_one_le_iff.mpr hgt
        linarith
      · right
        have hlt : m ≤ k0 - 2 := by omega
        have : (m : ℝ) ≤ (k0 : ℝ) - 2 := by exact_mod_cast hlt
        norm_num; linarith
    rw [htsum, Finset.sum_pair (by omega : k0 - 1 ≠ k0)]
    have h1 : bspline 2 (u - ((k0 - 1 : ℤ) : ℝ)) = 1 - (u - (k0 : ℝ)) := by
      rw [bspline_two_eq]
      push_cast
      rw [abs_of_nonneg (by linarith), max_eq_right (by linarith)]
      ring
    have h2 : bspline 2 (u - (k0 : ℝ)) = u - (k0 : ℝ) := by
      rw [bspline_two_eq, abs_of_nonpos (by linarith), max_eq_right (by linarith)]
      ring
    rw [h1, h2]; ring
  | succ k ih =>
    have hden : (((k + 2 : ℕ) : ℝ)) ≠ 0 := by positivity
    have hsupp1 : (Function.support fun m : ℤ =>
        ((u - (m : ℝ)) / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) (u - (m : ℝ))).Finite :=
      (bspline_int_support_finite (n := k + 2) (by omega) u).subset fun m hm => by
        simp only [Function.mem_support, ne_eq, mul_eq_zero, not_or] at hm ⊢
        exact hm.2
    have hsupp2 : (Function.support fun m : ℤ =>
        ((((k + 3 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
          bspline (k + 2) (u - (m : ℝ) - 1)).Finite := by
      have hfin := bspline_int_support_finite (n := k + 2) (by omega) (u - 1)
      refine hfin.subset fun m hm => ?_
      simp only [Function.mem_support, ne_eq, mul_eq_zero, not_or] at hm ⊢
      have heq : u - 1 - (m : ℝ) = u - (m : ℝ) - 1 := by ring
      rw [heq]; exact hm.2
    have hsum1 : Summable fun m : ℤ =>
        ((u - (m : ℝ)) / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) (u - (m : ℝ)) :=
      summable_of_ne_finset_zero (s := hsupp1.toFinset) fun m hm => by
        by_contra hnz; exact hm ((Set.Finite.mem_toFinset _).mpr hnz)
    have hsum2 : Summable fun m : ℤ =>
        ((((k + 3 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
          bspline (k + 2) (u - (m : ℝ) - 1) :=
      summable_of_ne_finset_zero (s := hsupp2.toFinset) fun m hm => by
        by_contra hnz; exact hm ((Set.Finite.mem_toFinset _).mpr hnz)
    have hsplit : (∑' m : ℤ, bspline (k + 3) (u - (m : ℝ))) =
        (∑' m : ℤ, ((u - (m : ℝ)) / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) (u - (m : ℝ))) +
        (∑' m : ℤ, ((((k + 3 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
          bspline (k + 2) (u - (m : ℝ) - 1)) := by
      have hcongr : (fun m : ℤ => bspline (k + 3) (u - (m : ℝ))) =
          fun m : ℤ => ((u - (m : ℝ)) / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) (u - (m : ℝ)) +
            ((((k + 3 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
              bspline (k + 2) (u - (m : ℝ) - 1) := by
        funext m
        have h := bspline_rec (n := k + 3) (by omega) (u - (m : ℝ))
        have hsub : k + 3 - 1 = k + 2 := by omega
        rwa [hsub] at h
      rw [hcongr]
      exact hsum1.tsum_add hsum2
    have hshift : (∑' m : ℤ, ((((k + 3 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
          bspline (k + 2) (u - (m : ℝ) - 1)) =
        ∑' m : ℤ, ((((k + 2 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
          bspline (k + 2) (u - (m : ℝ)) := by
      rw [← (Equiv.subRight (1 : ℤ)).tsum_eq]
      congr 1; funext m
      simp only [Equiv.subRight_apply, Int.cast_sub, Int.cast_one]
      have h1 : u - ((m : ℝ) - 1) - 1 = u - (m : ℝ) := by ring
      have h2 : ((k + 3 : ℕ) : ℝ) - (u - ((m : ℝ) - 1)) = ((k + 2 : ℕ) : ℝ) - (u - (m : ℝ)) := by
        push_cast; ring
      rw [h1, h2]
    have hsum2' : Summable fun m : ℤ =>
        ((((k + 2 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
          bspline (k + 2) (u - (m : ℝ)) := by
      have heqv := (Equiv.subRight (1 : ℤ)).summable_iff.mpr hsum2
      refine heqv.congr fun m => ?_
      simp only [Function.comp_apply, Equiv.subRight_apply, Int.cast_sub, Int.cast_one]
      have h1 : u - ((m : ℝ) - 1) - 1 = u - (m : ℝ) := by ring
      have h2 : ((k + 3 : ℕ) : ℝ) - (u - ((m : ℝ) - 1)) = ((k + 2 : ℕ) : ℝ) - (u - (m : ℝ)) := by
        push_cast; ring
      rw [h1, h2]
    rw [hsplit, hshift, ← hsum1.tsum_add hsum2']
    have hcomb : (fun m : ℤ =>
        ((u - (m : ℝ)) / ((k + 2 : ℕ) : ℝ)) * bspline (k + 2) (u - (m : ℝ)) +
        ((((k + 2 : ℕ) : ℝ) - (u - (m : ℝ))) / ((k + 2 : ℕ) : ℝ)) *
          bspline (k + 2) (u - (m : ℝ))) =
        fun m : ℤ => bspline (k + 2) (u - (m : ℝ)) := by
      funext m; field_simp; ring
    rw [hcomb]
    exact ih u

/-- Finite `Fin n` partition of unity: `∑_{k : Fin n} M_n(fract(u) + k) = 1` for `n ≥ 2`. -/
theorem bspline_partition_of_unity {n : ℕ} (hn : 2 ≤ n) (u : ℝ) :
    ∑ k : Fin n, bspline n (Int.fract u + (k.val : ℝ)) = 1 := by
  rw [← bspline_sum_int_eq_one hn u]
  let S : Finset ℤ := Finset.image (fun k : Fin n => ⌊u⌋ - (k.val : ℤ)) Finset.univ
  have htsum : (∑' m : ℤ, bspline n (u - (m : ℝ))) = ∑ m ∈ S, bspline n (u - (m : ℝ)) := by
    refine tsum_eq_sum fun m hm => ?_
    apply bspline_support hn
    by_cases hgt : ⌊u⌋ < m
    · left
      have hfl : u < (⌊u⌋ : ℝ) + 1 := Int.lt_floor_add_one u
      have hm' : (⌊u⌋ : ℝ) + 1 ≤ (m : ℝ) := by exact_mod_cast Int.add_one_le_iff.mpr hgt
      linarith
    · have hle : m ≤ ⌊u⌋ := not_lt.mp hgt
      have hdiff_ge : (n : ℤ) ≤ ⌊u⌋ - m := by
        by_contra hlt
        push Not at hlt
        have hnn : 0 ≤ ⌊u⌋ - m := by omega
        let kVal : ℕ := (⌊u⌋ - m).toNat
        have hklt : kVal < n := by omega
        apply hm
        exact Finset.mem_image.mpr ⟨⟨kVal, hklt⟩, Finset.mem_univ _, by dsimp [kVal]; omega⟩
      right
      have hfl : (⌊u⌋ : ℝ) ≤ u := Int.floor_le u
      have hdiffR : (n : ℝ) ≤ (⌊u⌋ : ℝ) - (m : ℝ) := by exact_mod_cast hdiff_ge
      linarith
  rw [htsum, Finset.sum_image]
  · refine Finset.sum_congr rfl fun k _ => ?_
    unfold Int.fract
    push_cast
    ring_nf
  · intro a _ b _ hab
    have hval : (a.val : ℤ) = (b.val : ℤ) := by linarith
    exact Fin.ext (by exact_mod_cast hval)

/-- Periodic cardinal B-spline weight on a 1D grid of size `K`:
`M̃_{p,K}(u, n) = ∑'_{j ∈ ℤ} M_p(u - n + j K)`. -/
noncomputable def periodicBspline (p K : ℕ) (u : ℝ) (n : Fin K) : ℝ :=
  ∑' j : ℤ, bspline p (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ))

/-- Derivative of the periodic cardinal B-spline weight wrt `u`. -/
noncomputable def periodicBsplineDeriv (p K : ℕ) (u : ℝ) (n : Fin K) : ℝ :=
  ∑' j : ℤ, bsplineDeriv p (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ))

private theorem periodicBspline_term_zero_of_outside {p K : ℕ} (hp : 2 ≤ p) (hK : 1 ≤ K)
    (u₀ : ℝ) (n : Fin K) :
    ∃ (jLo jHi : ℤ), ∀ u : ℝ, |u - u₀| < 1 → ∀ j : ℤ, j ∉ Finset.Icc jLo jHi →
      bspline p (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ)) = 0 := by
  let jLo : ℤ := ⌊(-(u₀ + 1)) / (K : ℝ)⌋ - 1
  let jHi : ℤ := ⌈((p : ℝ) + (K : ℝ) - (u₀ - 1)) / (K : ℝ)⌉ + 1
  refine ⟨jLo, jHi, fun u hu j hj => ?_⟩
  have hKpos : (0 : ℝ) < (K : ℝ) := by exact_mod_cast hK
  have huLo : u₀ - 1 < u := (abs_lt.mp hu).1 |> fun h => by linarith
  have huHi : u < u₀ + 1 := (abs_lt.mp hu).2 |> fun h => by linarith
  have hn0 : (0 : ℝ) ≤ (n.val : ℝ) := Nat.cast_nonneg _
  have hnK : (n.val : ℝ) < (K : ℝ) := by exact_mod_cast n.isLt
  simp only [Finset.mem_Icc, not_and_or, not_le] at hj
  apply bspline_support hp
  rcases hj with hlt | hgt
  · left
    have hj_le : (j : ℝ) ≤ (-(u₀ + 1)) / (K : ℝ) := by
      have h1 : (j : ℝ) ≤ (jLo : ℝ) := by exact_mod_cast hlt.le
      have h2 : (jLo : ℝ) ≤ (-(u₀ + 1)) / (K : ℝ) := by
        dsimp [jLo]; push_cast; linarith [Int.floor_le ((-(u₀ + 1)) / (K : ℝ))]
      exact h1.trans h2
    have hmul : (j : ℝ) * (K : ℝ) ≤ -(u₀ + 1) := (le_div_iff₀ hKpos).mp hj_le
    linarith
  · right
    have hj_ge : ((p : ℝ) + (K : ℝ) - (u₀ - 1)) / (K : ℝ) ≤ (j : ℝ) := by
      have h1 : (jHi : ℝ) ≤ (j : ℝ) := by exact_mod_cast hgt.le
      have h2 : ((p : ℝ) + (K : ℝ) - (u₀ - 1)) / (K : ℝ) ≤ (jHi : ℝ) := by
        dsimp [jHi]; push_cast
        linarith [Int.le_ceil (((p : ℝ) + (K : ℝ) - (u₀ - 1)) / (K : ℝ))]
      exact h2.trans h1
    have hmul : (p : ℝ) + (K : ℝ) - (u₀ - 1) ≤ (j : ℝ) * (K : ℝ) := (div_le_iff₀ hKpos).mp hj_ge
    linarith

private theorem summable_periodicBspline {p K : ℕ} (hp : 2 ≤ p) (hK : 1 ≤ K)
    (u : ℝ) (n : Fin K) :
    Summable fun j : ℤ => bspline p (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ)) := by
  obtain ⟨jLo, jHi, hzero⟩ := periodicBspline_term_zero_of_outside hp hK u n
  exact summable_of_ne_finset_zero (s := Finset.Icc jLo jHi) fun j hj =>
    hzero u (by simp) j hj

theorem periodicBspline_nonneg {p K : ℕ} (hp : 2 ≤ p) (u : ℝ) (n : Fin K) :
    0 ≤ periodicBspline p K u n :=
  tsum_nonneg fun _ => bspline_nonneg hp _

theorem periodicBsplineDeriv_eq_sub {p K : ℕ} (hp : 3 ≤ p) (hK : 1 ≤ K)
    (u : ℝ) (n : Fin K) :
    periodicBsplineDeriv p K u n =
      periodicBspline (p - 1) K u n - periodicBspline (p - 1) K (u - 1) n := by
  have hp1 : 2 ≤ p - 1 := by omega
  have hs1 := summable_periodicBspline hp1 hK u n
  have hs2 : Summable fun j : ℤ => bspline (p - 1) (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ) - 1) := by
    refine (summable_periodicBspline hp1 hK (u - 1) n).congr fun j => ?_
    congr 1; ring
  unfold periodicBsplineDeriv periodicBspline bsplineDeriv
  rw [hs1.tsum_sub hs2]
  congr 1
  refine tsum_congr fun j => ?_
  congr 1; ring

/-- Exact derivative of the periodic cardinal B-spline weight everywhere on `ℝ` for `p ≥ 3, K ≥ 1`. -/
theorem hasDerivAt_periodicBspline {p K : ℕ} (hp : 3 ≤ p) (hK : 1 ≤ K)
    (n : Fin K) (u₀ : ℝ) :
    HasDerivAt (fun u => periodicBspline p K u n) (periodicBsplineDeriv p K u₀ n) u₀ := by
  have hp1 : 2 ≤ p - 1 := by omega
  obtain ⟨jLo1, jHi1, hz1⟩ := periodicBspline_term_zero_of_outside (by omega : 2 ≤ p) hK u₀ n
  obtain ⟨jLo2, jHi2, hz2⟩ := periodicBspline_term_zero_of_outside hp1 hK u₀ n
  obtain ⟨jLo3, jHi3, hz3⟩ := periodicBspline_term_zero_of_outside hp1 hK (u₀ - 1) n
  let jLo := min jLo1 (min jLo2 jLo3)
  let jHi := max jHi1 (max jHi2 jHi3)
  let S : Finset ℤ := Finset.Icc jLo jHi
  have hS1 : ∀ j, j ∉ S → j ∉ Finset.Icc jLo1 jHi1 := by
    intro j hj hmem; apply hj
    simp only [S, Finset.mem_Icc] at hmem ⊢
    exact ⟨le_trans (min_le_left _ _) hmem.1, le_trans hmem.2 (le_max_left _ _)⟩
  have hS2 : ∀ j, j ∉ S → j ∉ Finset.Icc jLo2 jHi2 := by
    intro j hj hmem; apply hj
    simp only [S, Finset.mem_Icc] at hmem ⊢
    exact ⟨le_trans ((min_le_right _ _).trans (min_le_left _ _)) hmem.1,
      le_trans hmem.2 ((le_max_left _ _).trans (le_max_right _ _))⟩
  have hS3 : ∀ j, j ∉ S → j ∉ Finset.Icc jLo3 jHi3 := by
    intro j hj hmem; apply hj
    simp only [S, Finset.mem_Icc] at hmem ⊢
    exact ⟨le_trans ((min_le_right _ _).trans (min_le_right _ _)) hmem.1,
      le_trans hmem.2 ((le_max_right _ _).trans (le_max_right _ _))⟩
  have hev : (fun u => periodicBspline p K u n) =ᶠ[nhds u₀]
      fun u => ∑ j ∈ S, bspline p (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ)) := by
    have hopen : {u : ℝ | |u - u₀| < 1} ∈ nhds u₀ :=
      (isOpen_lt (continuous_id.sub continuous_const).abs continuous_const).mem_nhds (by simp)
    filter_upwards [hopen] with u hu
    exact tsum_eq_sum fun j hj => hz1 u hu j (hS1 j hj)
  have hderiv_sum : HasDerivAt
      (fun u => ∑ j ∈ S, bspline p (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ)))
      (∑ j ∈ S, bsplineDeriv p (u₀ - (n.val : ℝ) + (j : ℝ) * (K : ℝ))) u₀ := by
    have hterm : ∀ j ∈ S, HasDerivAt
        (fun u : ℝ => bspline p (u - (n.val : ℝ) + (j : ℝ) * (K : ℝ)))
        (bsplineDeriv p (u₀ - (n.val : ℝ) + (j : ℝ) * (K : ℝ))) u₀ := by
      intro j _
      have hlin : HasDerivAt (fun u : ℝ => u - (n.val : ℝ) + (j : ℝ) * (K : ℝ)) 1 u₀ := by
        simpa using ((hasDerivAt_id u₀).sub_const (n.val : ℝ)).add_const ((j : ℝ) * (K : ℝ))
      have hc := (hasDerivAt_bspline hp (u₀ - (n.val : ℝ) + (j : ℝ) * (K : ℝ))).comp u₀ hlin
      simpa only [Function.comp_def, mul_one] using hc
    simpa using HasDerivAt.fun_sum hterm
  have hderiv_eq : periodicBsplineDeriv p K u₀ n =
      ∑ j ∈ S, bsplineDeriv p (u₀ - (n.val : ℝ) + (j : ℝ) * (K : ℝ)) := by
    unfold periodicBsplineDeriv
    refine tsum_eq_sum fun j hj => ?_
    unfold bsplineDeriv
    have h1 := hz2 u₀ (by simp) j (hS2 j hj)
    have h2 : bspline (p - 1) (u₀ - (n.val : ℝ) + (j : ℝ) * (K : ℝ) - 1) = 0 := by
      have heq : u₀ - (n.val : ℝ) + (j : ℝ) * (K : ℝ) - 1 =
          (u₀ - 1) - (n.val : ℝ) + (j : ℝ) * (K : ℝ) := by ring
      rw [heq]; exact hz3 (u₀ - 1) (by simp) j (hS3 j hj)
    rw [h1, h2, sub_self]
  rw [hderiv_eq]
  exact hderiv_sum.congr_of_eventuallyEq hev

/-- Periodic grid-sum partition of unity: `∑_{n : Fin K} M̃_{p,K}(u, n) = 1` for `p ≥ 2, K ≥ 1`. -/
theorem periodicBspline_sum_eq_one {p K : ℕ} (hp : 2 ≤ p) (hK : 1 ≤ K) (u : ℝ) :
    ∑ n : Fin K, periodicBspline p K u n = 1 := by
  have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
  let e : Fin K × ℤ ≃ ℤ :=
    { toFun := fun ⟨n, j⟩ => (n.val : ℤ) - j * (K : ℤ)
      invFun := fun m =>
        (⟨(m % (K : ℤ)).toNat, by
          have h0 : 0 ≤ m % (K : ℤ) := Int.emod_nonneg m (ne_of_gt hKpos)
          have hlt : m % (K : ℤ) < (K : ℤ) := Int.emod_lt_of_pos m hKpos
          omega⟩, -(m / (K : ℤ)))
      left_inv := fun ⟨n, j⟩ => by
        ext
        · dsimp
          have hn : (n.val : ℤ) < (K : ℤ) := by exact_mod_cast n.isLt
          have hmod : ((n.val : ℤ) - j * (K : ℤ)) % (K : ℤ) = (n.val : ℤ) := by
            rw [sub_eq_add_neg, show -(j * (K : ℤ)) = (-j) * (K : ℤ) by ring,
              Int.add_mul_emod_self_right, Int.emod_eq_of_lt (Int.natCast_nonneg _) hn]
          rw [hmod]; omega
        · dsimp
          have hn : (n.val : ℤ) < (K : ℤ) := by exact_mod_cast n.isLt
          have hdiv : ((n.val : ℤ) - j * (K : ℤ)) / (K : ℤ) = -j := by
            rw [sub_eq_add_neg, show -(j * (K : ℤ)) = (-j) * (K : ℤ) by ring,
              Int.add_mul_ediv_right _ _ (ne_of_gt hKpos),
              Int.ediv_eq_zero_of_lt (Int.natCast_nonneg _) hn, zero_add]
          rw [hdiv]; omega
      right_inv := fun m => by
        dsimp
        have h0 : 0 ≤ m % (K : ℤ) := Int.emod_nonneg m (ne_of_gt hKpos)
        have hnat : ((m % (K : ℤ)).toNat : ℤ) = m % (K : ℤ) := Int.toNat_of_nonneg h0
        rw [hnat]
        have hdm := Int.mul_ediv_add_emod m (K : ℤ)
        linarith }
  have hsum_all : Summable fun x : Fin K × ℤ =>
      bspline p (u - (x.1.val : ℝ) + (x.2 : ℝ) * (K : ℝ)) := by
    have hcomp : (fun x : Fin K × ℤ => bspline p (u - (x.1.val : ℝ) + (x.2 : ℝ) * (K : ℝ))) =
        (fun m : ℤ => bspline p (u - (m : ℝ))) ∘ e := by
      funext ⟨n, j⟩
      simp only [Function.comp_apply, e, Equiv.coe_fn_mk, Int.cast_sub, Int.cast_natCast,
        Int.cast_mul]
      congr 1; ring
    rw [hcomp]
    exact e.summable_iff.mpr (summable_bspline_int hp u)
  rw [← bspline_sum_int_eq_one hp u, ← e.tsum_eq]
  have hfn : (fun x : Fin K × ℤ => bspline p (u - (e x : ℝ))) =
      fun x : Fin K × ℤ => bspline p (u - (x.1.val : ℝ) + (x.2 : ℝ) * (K : ℝ)) := by
    funext ⟨n, j⟩
    simp only [e, Equiv.coe_fn_mk, Int.cast_sub, Int.cast_natCast, Int.cast_mul]
    congr 1; ring
  rw [hfn, hsum_all.tsum_prod' (fun b => summable_periodicBspline hp hK u b), tsum_fintype]
  rfl

/-- Periodic grid sum of B-spline derivatives vanishes identically: `∑_{n : Fin K} M̃'_{p,K}(u, n) = 0`. -/
theorem bsplineDeriv_sum_zero {p K : ℕ} (hp : 3 ≤ p) (hK : 1 ≤ K) (u : ℝ) :
    ∑ n : Fin K, periodicBsplineDeriv p K u n = 0 := by
  have hp1 : 2 ≤ p - 1 := by omega
  have hcongr : ∑ n : Fin K, periodicBsplineDeriv p K u n =
      ∑ n : Fin K, (periodicBspline (p - 1) K u n - periodicBspline (p - 1) K (u - 1) n) :=
    Finset.sum_congr rfl fun n _ => periodicBsplineDeriv_eq_sub hp hK u n
  rw [hcongr, Finset.sum_sub_distrib,
    periodicBspline_sum_eq_one hp1 hK u, periodicBspline_sum_eq_one hp1 hK (u - 1), sub_self]

/-- Cyclic index shift on `Fin K`: `n ↦ (n - a) mod K`. -/
def shiftFin (K : ℕ) (hK : 1 ≤ K) (a : ℤ) (n : Fin K) : Fin K :=
  ⟨(((n.val : ℤ) - a) % (K : ℤ)).toNat, by
    have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
    have h0 : 0 ≤ ((n.val : ℤ) - a) % (K : ℤ) := Int.emod_nonneg _ (ne_of_gt hKpos)
    have hlt : ((n.val : ℤ) - a) % (K : ℤ) < (K : ℤ) := Int.emod_lt_of_pos _ hKpos
    omega⟩

theorem shiftFin_val_eq {K : ℕ} (hK : 1 ≤ K) (a : ℤ) (n : Fin K) :
    ((shiftFin K hK a n).val : ℤ) = ((n.val : ℤ) - a) % (K : ℤ) := by
  have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
  exact Int.toNat_of_nonneg (Int.emod_nonneg _ (ne_of_gt hKpos))

/-- Equiv on `Fin K` induced by cyclic subtraction `n ↦ (n - a) mod K`. -/
def shiftFinEquiv (K : ℕ) (hK : 1 ≤ K) (a : ℤ) : Fin K ≃ Fin K where
  toFun := shiftFin K hK a
  invFun := shiftFin K hK (-a)
  left_inv n := by
    apply Fin.ext
    have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
    have h1 := shiftFin_val_eq hK (-a) (shiftFin K hK a n)
    have h2 := shiftFin_val_eq hK a n
    have hn : (n.val : ℤ) < (K : ℤ) := by exact_mod_cast n.isLt
    have hmod : (((shiftFin K hK a n).val : ℤ) - -a) % (K : ℤ) = (n.val : ℤ) := by
      rw [h2, sub_neg_eq_add, Int.emod_add_emod, sub_add_cancel,
        Int.emod_eq_of_lt (Int.natCast_nonneg _) hn]
    omega
  right_inv n := by
    apply Fin.ext
    have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
    have h1 := shiftFin_val_eq hK a (shiftFin K hK (-a) n)
    have h2 := shiftFin_val_eq hK (-a) n
    have hn : (n.val : ℤ) < (K : ℤ) := by exact_mod_cast n.isLt
    have hmod : (((shiftFin K hK (-a) n).val : ℤ) - a) % (K : ℤ) = (n.val : ℤ) := by
      rw [h2, sub_neg_eq_add, sub_eq_add_neg, Int.emod_add_emod, add_neg_cancel_right,
        Int.emod_eq_of_lt (Int.natCast_nonneg _) hn]
    omega

/-- Integer shift equivariance of periodic B-splines:
`M̃_{p,K}(u + a, n) = M̃_{p,K}(u, (n - a) mod K)`. -/
theorem periodicBspline_add_int {p K : ℕ} (hK : 1 ≤ K) (u : ℝ) (a : ℤ) (n : Fin K) :
    periodicBspline p K (u + (a : ℝ)) n = periodicBspline p K u (shiftFin K hK a n) := by
  let q : ℤ := ((n.val : ℤ) - a) / (K : ℤ)
  have hdm : (K : ℤ) * q + ((shiftFin K hK a n).val : ℤ) = (n.val : ℤ) - a := by
    rw [shiftFin_val_eq hK a n]
    exact Int.mul_ediv_add_emod ((n.val : ℤ) - a) (K : ℤ)
  have hdmR : ((n.val : ℝ) - (a : ℝ)) = (q : ℝ) * (K : ℝ) + ((shiftFin K hK a n).val : ℝ) := by
    have : ((K : ℤ) * q + ((shiftFin K hK a n).val : ℤ) : ℝ) = (((n.val : ℤ) - a : ℤ) : ℝ) := by
      exact_mod_cast hdm
    push_cast at this
    linarith
  unfold periodicBspline
  rw [← (Equiv.addRight q).tsum_eq]
  congr 1; funext j
  change bspline p (u + (a : ℝ) - (n.val : ℝ) + ((j + q : ℤ) : ℝ) * (K : ℝ)) = _
  rw [Int.cast_add]
  congr 1
  linarith

/-- Exact scatter correspondence: when `2 ≤ p ≤ K`, the periodic weight at grid index
`(⌊u⌋ - s) mod K` equals the single B-spline value `M_p(fract(u) + s)`. -/
theorem periodicBspline_eq_scatter {p K : ℕ} (hp : 2 ≤ p) (hpK : p ≤ K) (u : ℝ) (s : Fin p) :
    let hK : 1 ≤ K := by omega
    let n : Fin K := ⟨((⌊u⌋ - (s.val : ℤ)) % (K : ℤ)).toNat, by
      have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
      have _h0 := Int.emod_nonneg (⌊u⌋ - (s.val : ℤ)) (ne_of_gt hKpos)
      have hlt := Int.emod_lt_of_pos (⌊u⌋ - (s.val : ℤ)) hKpos
      omega⟩
    periodicBspline p K u n = bspline p (Int.fract u + (s.val : ℝ)) := by
  intro hK n
  have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
  let q0 : ℤ := (⌊u⌋ - (s.val : ℤ)) / (K : ℤ)
  let j0 : ℤ := -q0
  have hnZ : (n.val : ℤ) = (⌊u⌋ - (s.val : ℤ)) % (K : ℤ) :=
    Int.toNat_of_nonneg (Int.emod_nonneg _ (ne_of_gt hKpos))
  have hdm : (K : ℤ) * q0 + (n.val : ℤ) = ⌊u⌋ - (s.val : ℤ) := by
    rw [hnZ]; exact Int.mul_ediv_add_emod _ _
  have harg0 : u - (n.val : ℝ) + (j0 : ℝ) * (K : ℝ) = Int.fract u + (s.val : ℝ) := by
    have hdmR : (K : ℝ) * (q0 : ℝ) + (n.val : ℝ) = (⌊u⌋ : ℝ) - (s.val : ℝ) := by
      have : (((K : ℤ) * q0 + (n.val : ℤ) : ℤ) : ℝ) = ((⌊u⌋ - (s.val : ℤ) : ℤ) : ℝ) := by
        exact_mod_cast hdm
      push_cast at this; exact this
    have hj0 : (j0 : ℝ) = -(q0 : ℝ) := by simp [j0]
    unfold Int.fract
    rw [hj0]
    linarith
  unfold periodicBspline
  rw [tsum_eq_single j0, harg0]
  intro j hj
  have hdiff : u - (n.val : ℝ) + (j : ℝ) * (K : ℝ) =
      Int.fract u + (s.val : ℝ) + ((j - j0 : ℤ) : ℝ) * (K : ℝ) := by
    push_cast; linarith
  rw [hdiff]
  have hfr0 : 0 ≤ Int.fract u := Int.fract_nonneg u
  have hfr1 : Int.fract u < 1 := Int.fract_lt_one u
  have hs0 : (0 : ℝ) ≤ (s.val : ℝ) := Nat.cast_nonneg _
  have hs1 : (s.val : ℝ) + 1 ≤ (p : ℝ) := by exact_mod_cast s.isLt
  have hpKR : (p : ℝ) ≤ (K : ℝ) := by exact_mod_cast hpK
  apply bspline_support hp
  rcases lt_or_gt_of_ne hj with hlt | hgt
  · left
    have hle : ((j - j0 : ℤ) : ℝ) ≤ -1 := by exact_mod_cast (by omega : j - j0 ≤ -1)
    nlinarith
  · right
    have hge : (1 : ℝ) ≤ ((j - j0 : ℤ) : ℝ) := by exact_mod_cast (by omega : 1 ≤ j - j0)
    nlinarith

/-! ### Exact `ℝ` 3D SPME Reciprocal Energy, Potential Grid, and Forces -/

/-- 3D grid index on a `Kx × Ky × Kz` mesh. -/
abbrev GridIdx (Kx Ky Kz : ℕ) := Fin Kx × Fin Ky × Fin Kz

/-- SPME parameters wrapping `EwaldParams` with grid order `p`. -/
structure SPMEParams (N Kx Ky Kz : ℕ) where
  ewald : EwaldParams N ℝ
  order : ℕ

/-- 3D periodic B-spline spreading weight `W(r, n) = M̃_x(u_x, n_x) M̃_y(u_y, n_y) M̃_z(u_z, n_z)`. -/
noncomputable def spmeWeight {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (rv : Vec3 ℝ) (n : GridIdx Kx Ky Kz) : ℝ :=
  let ux := ((Kx : ℝ) / p.ewald.box.lx) * rv.x
  let uy := ((Ky : ℝ) / p.ewald.box.ly) * rv.y
  let uz := ((Kz : ℝ) / p.ewald.box.lz) * rv.z
  periodicBspline p.order Kx ux n.1 *
    periodicBspline p.order Ky uy n.2.1 *
    periodicBspline p.order Kz uz n.2.2

/-- Exact Cartesian gradient `∇_r W(r, n)` of the 3D periodic B-spline spreading weight. -/
noncomputable def spmeWeightGrad {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (rv : Vec3 ℝ) (n : GridIdx Kx Ky Kz) : Vec3 ℝ :=
  let sx := (Kx : ℝ) / p.ewald.box.lx
  let sy := (Ky : ℝ) / p.ewald.box.ly
  let sz := (Kz : ℝ) / p.ewald.box.lz
  let wx := periodicBspline p.order Kx (sx * rv.x) n.1
  let wy := periodicBspline p.order Ky (sy * rv.y) n.2.1
  let wz := periodicBspline p.order Kz (sz * rv.z) n.2.2
  let dwx := periodicBsplineDeriv p.order Kx (sx * rv.x) n.1
  let dwy := periodicBsplineDeriv p.order Ky (sy * rv.y) n.2.1
  let dwz := periodicBsplineDeriv p.order Kz (sz * rv.z) n.2.2
  ⟨sx * dwx * wy * wz, sy * wx * dwy * wz, sz * wx * wy * dwz⟩

/-- 3D SPME charge mesh `Q(n) = ∑_i q_i W(r_i, n)`. -/
noncomputable def spmeChargeGrid {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) (n : GridIdx Kx Ky Kz) : ℝ :=
  ∑ i : Fin N, p.ewald.charges i * spmeWeight p (r i) n

/-- DFT phase angle `θ(m, n) = 2π (m_x n_x / K_x + m_y n_y / K_y + m_z n_z / K_z)`. -/
noncomputable def dftAngle {Kx Ky Kz : ℕ} (m n : GridIdx Kx Ky Kz) : ℝ :=
  2 * Real.pi *
    ((m.1.val : ℝ) * (n.1.val : ℝ) / (Kx : ℝ) +
     (m.2.1.val : ℝ) * (n.2.1.val : ℝ) / (Ky : ℝ) +
     (m.2.2.val : ℝ) * (n.2.2.val : ℝ) / (Kz : ℝ))

/-- Real part of the 3D forward DFT `Q̂_re(m) = ∑_n Q(n) cos(θ(m, n))`. -/
noncomputable def spmeDftRe {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) (m : GridIdx Kx Ky Kz) : ℝ :=
  ∑ n : GridIdx Kx Ky Kz, spmeChargeGrid p r n * Real.cos (dftAngle m n)

/-- Imaginary part of the 3D forward DFT `Q̂_im(m) = -∑_n Q(n) sin(θ(m, n))`. -/
noncomputable def spmeDftIm {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) (m : GridIdx Kx Ky Kz) : ℝ :=
  -(∑ n : GridIdx Kx Ky Kz, spmeChargeGrid p r n * Real.sin (dftAngle m n))

/-- Wrapped signed integer frequency `m̃ ∈ (-K/2, K/2]`: `m` if `2m ≤ K`, else `m - K`. -/
def wrappedFreq (K : ℕ) (m : Fin K) : ℤ :=
  if 2 * m.val ≤ K then (m.val : ℤ) else (m.val : ℤ) - (K : ℤ)

/-- Raw squared modulus denominator `|∑_{k=0}^{p-2} M_p(k+1) e^{2π i m k / K}|^2`. -/
noncomputable def bsplineModulusDenom (p K : ℕ) (m : Fin K) : ℝ :=
  let re := ∑ k : Fin (p - 1),
    bspline p ((k.val : ℝ) + 1) *
      Real.cos (2 * Real.pi * (m.val : ℝ) * (k.val : ℝ) / (K : ℝ))
  let im := ∑ k : Fin (p - 1),
    bspline p ((k.val : ℝ) + 1) *
      Real.sin (2 * Real.pi * (m.val : ℝ) * (k.val : ℝ) / (K : ℝ))
  re ^ 2 + im ^ 2

/-- 1D B-spline modulus `|b(m)|^2`, applying the Essmann/OpenMM midpoint interpolation at the
Nyquist frequency `2m = K` when `K` is even and `p` is odd (where the raw denominator vanishes
identically by symmetry of `M_p`). -/
noncomputable def bsplineModulusSq (p K : ℕ) (m : Fin K) : ℝ :=
  if 2 * m.val = K ∧ p % 2 = 1 then
    if h : 0 < m.val ∧ m.val + 1 < K then
      (1 / 2 : ℝ) *
        ((bsplineModulusDenom p K ⟨m.val - 1, by omega⟩)⁻¹ +
         (bsplineModulusDenom p K ⟨m.val + 1, h.2⟩)⁻¹)
    else
      0
  else
    (bsplineModulusDenom p K m)⁻¹

/-- SPME reciprocal-space influence function `G(m)` matching OpenMM PME:
`G(0) = 0`, and for `m ≠ 0`,
`G(m) = (k_e / (π V)) (exp(-π^2 |m̃/L|^2 / α^2) / |m̃/L|^2) |b_x(m_x)|^2 |b_y(m_y)|^2 |b_z(m_z)|^2`. -/
noncomputable def spmeInfluence {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (m : GridIdx Kx Ky Kz) : ℝ :=
  if m.1.val = 0 ∧ m.2.1.val = 0 ∧ m.2.2.val = 0 then
    0
  else
    let mx := (wrappedFreq Kx m.1 : ℝ) / p.ewald.box.lx
    let my := (wrappedFreq Ky m.2.1 : ℝ) / p.ewald.box.ly
    let mz := (wrappedFreq Kz m.2.2 : ℝ) / p.ewald.box.lz
    let m2 := mx ^ 2 + my ^ 2 + mz ^ 2
    (p.ewald.ke / (Real.pi * PBC.Box.volume p.ewald.box)) *
      (Real.exp (-(Real.pi ^ 2) * m2 / (p.ewald.alpha ^ 2)) / m2) *
      bsplineModulusSq p.order Kx m.1 *
      bsplineModulusSq p.order Ky m.2.1 *
      bsplineModulusSq p.order Kz m.2.2

/-- SPME reciprocal-space energy `U_{SPME,recip}(r) = (1/2) ∑_m G(m) |Q̂(m)|^2`. -/
noncomputable def spmeRecipEnergy {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ m : GridIdx Kx Ky Kz,
    spmeInfluence p m * (spmeDftRe p r m ^ 2 + spmeDftIm p r m ^ 2)

/-- Real-space convolved potential grid `Ψ(n) = Re(∑_m G(m) Q̂(m) e^{+i θ(m,n)})`. -/
noncomputable def spmePotentialGrid {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) (n : GridIdx Kx Ky Kz) : ℝ :=
  ∑ m : GridIdx Kx Ky Kz,
    spmeInfluence p m *
      (spmeDftRe p r m * Real.cos (dftAngle m n) - spmeDftIm p r m * Real.sin (dftAngle m n))

/-- Exact SPME reciprocal force gathered from the convolved potential grid `Ψ`:
`F_i^{recip} = -q_i ∑_n Ψ(n) ∇_{r_i} W(r_i, n)`. -/
noncomputable def spmeRecipForce {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) (i : Fin N) : Vec3 ℝ :=
  (-p.ewald.charges i) •
    ∑ n : GridIdx Kx Ky Kz, spmePotentialGrid p r n • spmeWeightGrad p (r i) n

/-- Full 6-term SPME total energy: real + SPME reciprocal + self + background + exclusion/1-4 + dipole. -/
noncomputable def spmeEnergy {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) : ℝ :=
  ewaldRealEnergy p.ewald r + spmeRecipEnergy p r + ewaldSelfEnergy p.ewald +
    ewaldBackgroundEnergy p.ewald + ewaldExclusionEnergy p.ewald r + ewaldDipoleEnergy p.ewald r

/-- Full SPME analytical force on atom `i`. -/
noncomputable def spmeForce {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) (i : Fin N) : Vec3 ℝ :=
  ewaldRealForce p.ewald r i + spmeRecipForce p r i +
    ewaldExclusionForce p.ewald r i + ewaldDipoleForce p.ewald r i

/-! ### Exact SPME Conservation, Positivity, Parseval, Symmetry & Gradient Theorems -/

private theorem sum_prod3_mul {Kx Ky Kz : ℕ} (c : ℝ)
    (fx : Fin Kx → ℝ) (fy : Fin Ky → ℝ) (fz : Fin Kz → ℝ) :
    (∑ n : GridIdx Kx Ky Kz, c * fx n.1 * fy n.2.1 * fz n.2.2) =
      c * (∑ nx : Fin Kx, fx nx) * (∑ ny : Fin Ky, fy ny) * (∑ nz : Fin Kz, fz nz) := by
  simp only [Fintype.sum_prod_type]
  have h1 : ∀ nx : Fin Kx,
      (∑ ny : Fin Ky, ∑ nz : Fin Kz, c * fx nx * fy ny * fz nz) =
        (c * fx nx) * ((∑ ny : Fin Ky, fy ny) * (∑ nz : Fin Kz, fz nz)) := by
    intro nx
    have h2 : ∀ ny : Fin Ky,
        (∑ nz : Fin Kz, c * fx nx * fy ny * fz nz) =
          (c * fx nx * fy ny) * (∑ nz : Fin Kz, fz nz) := fun ny => (Finset.mul_sum _ _ _).symm
    simp_rw [h2, ← Finset.sum_mul, ← Finset.mul_sum]
    ring
  simp_rw [h1, ← Finset.sum_mul, ← Finset.mul_sum]
  ring

/-- Exact charge conservation on the 3D SPME mesh: `∑_n Q(n) = ∑_i q_i`. -/
theorem spmeGrid_charge_conserved {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hp : 2 ≤ p.order) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (r : Fin N → Vec3 ℝ) :
    ∑ n : GridIdx Kx Ky Kz, spmeChargeGrid p r n = ∑ i : Fin N, p.ewald.charges i := by
  unfold spmeChargeGrid
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.mul_sum]
  have h1 : ∑ n : GridIdx Kx Ky Kz, spmeWeight p (r i) n = 1 := by
    have hcongr : ∑ n : GridIdx Kx Ky Kz, spmeWeight p (r i) n =
        ∑ n : GridIdx Kx Ky Kz,
          (1 : ℝ) *
            periodicBspline p.order Kx (((Kx : ℝ) / p.ewald.box.lx) * (r i).x) n.1 *
            periodicBspline p.order Ky (((Ky : ℝ) / p.ewald.box.ly) * (r i).y) n.2.1 *
            periodicBspline p.order Kz (((Kz : ℝ) / p.ewald.box.lz) * (r i).z) n.2.2 := by
      refine Finset.sum_congr rfl fun n _ => by unfold spmeWeight; ring
    rw [hcongr, sum_prod3_mul,
      periodicBspline_sum_eq_one hp hKx, periodicBspline_sum_eq_one hp hKy,
      periodicBspline_sum_eq_one hp hKz]
    ring
  rw [h1, mul_one]

/-- Non-negativity of the 1D B-spline modulus `|b(m)|^2 ≥ 0`. -/
theorem bsplineModulusSq_nonneg (p K : ℕ) (m : Fin K) : 0 ≤ bsplineModulusSq p K m := by
  have hden : ∀ k : Fin K, 0 ≤ (bsplineModulusDenom p K k)⁻¹ := fun k =>
    inv_nonneg.mpr (add_nonneg (sq_nonneg _) (sq_nonneg _))
  unfold bsplineModulusSq
  split_ifs
  · exact mul_nonneg (by norm_num) (add_nonneg (hden _) (hden _))
  · exact le_rfl
  · exact hden m

/-- Non-negativity of the SPME reciprocal energy: `0 ≤ U_{SPME,recip}(r)` for `k_e ≥ 0` and positive box. -/
theorem spmeRecipEnergy_nonneg {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hke : 0 ≤ p.ewald.ke) (hbox : p.ewald.box.pos) (r : Fin N → Vec3 ℝ) :
    0 ≤ spmeRecipEnergy p r := by
  unfold spmeRecipEnergy
  refine mul_nonneg (by norm_num) (Finset.sum_nonneg fun m _ => ?_)
  refine mul_nonneg ?_ (add_nonneg (sq_nonneg _) (sq_nonneg _))
  unfold spmeInfluence
  split_ifs
  · exact le_rfl
  · have hvol : 0 < PBC.Box.volume p.ewald.box :=
      mul_pos (mul_pos hbox.1 hbox.2.1) hbox.2.2
    have hm2 : 0 ≤ ((wrappedFreq Kx m.1 : ℝ) / p.ewald.box.lx) ^ 2 +
        ((wrappedFreq Ky m.2.1 : ℝ) / p.ewald.box.ly) ^ 2 +
        ((wrappedFreq Kz m.2.2 : ℝ) / p.ewald.box.lz) ^ 2 := by positivity
    have h1 : 0 ≤ p.ewald.ke / (Real.pi * PBC.Box.volume p.ewald.box) :=
      div_nonneg hke (mul_pos Real.pi_pos hvol).le
    have h2 : 0 ≤ Real.exp (-(Real.pi ^ 2) *
        (((wrappedFreq Kx m.1 : ℝ) / p.ewald.box.lx) ^ 2 +
         ((wrappedFreq Ky m.2.1 : ℝ) / p.ewald.box.ly) ^ 2 +
         ((wrappedFreq Kz m.2.2 : ℝ) / p.ewald.box.lz) ^ 2) / (p.ewald.alpha ^ 2)) /
        (((wrappedFreq Kx m.1 : ℝ) / p.ewald.box.lx) ^ 2 +
         ((wrappedFreq Ky m.2.1 : ℝ) / p.ewald.box.ly) ^ 2 +
         ((wrappedFreq Kz m.2.2 : ℝ) / p.ewald.box.lz) ^ 2) :=
      div_nonneg (Real.exp_pos _).le hm2
    exact mul_nonneg (mul_nonneg (mul_nonneg (mul_nonneg h1 h2)
      (bsplineModulusSq_nonneg _ _ _)) (bsplineModulusSq_nonneg _ _ _))
      (bsplineModulusSq_nonneg _ _ _)

/-- Exact Parseval / real-space convolution identity:
`(1/2) ∑_m G(m) |Q̂(m)|^2 = (1/2) ∑_n Q(n) Ψ(n)`. -/
theorem spmeRecipEnergy_parseval_conv {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (r : Fin N → Vec3 ℝ) :
    spmeRecipEnergy p r =
      (1 / 2 : ℝ) * ∑ n : GridIdx Kx Ky Kz, spmeChargeGrid p r n * spmePotentialGrid p r n := by
  unfold spmeRecipEnergy spmePotentialGrid
  congr 1
  calc ∑ m : GridIdx Kx Ky Kz, spmeInfluence p m * (spmeDftRe p r m ^ 2 + spmeDftIm p r m ^ 2)
      = ∑ m : GridIdx Kx Ky Kz, ∑ n : GridIdx Kx Ky Kz,
          spmeChargeGrid p r n *
            (spmeInfluence p m *
              (spmeDftRe p r m * Real.cos (dftAngle m n) -
               spmeDftIm p r m * Real.sin (dftAngle m n))) := by
        refine Finset.sum_congr rfl fun m _ => ?_
        have hre : spmeDftRe p r m ^ 2 =
            ∑ n : GridIdx Kx Ky Kz, spmeChargeGrid p r n * (spmeDftRe p r m * Real.cos (dftAngle m n)) := by
          rw [sq]; unfold spmeDftRe
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun n _ => by ring
        have him : spmeDftIm p r m ^ 2 =
            -(∑ n : GridIdx Kx Ky Kz, spmeChargeGrid p r n * (spmeDftIm p r m * Real.sin (dftAngle m n))) := by
          rw [sq]
          conv_lhs => rhs; unfold spmeDftIm
          rw [mul_neg, Finset.mul_sum]
          congr 1
          refine Finset.sum_congr rfl fun n _ => by ring
        rw [hre, him, ← sub_eq_add_neg, ← Finset.sum_sub_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl fun n _ => by ring
    _ = ∑ n : GridIdx Kx Ky Kz, ∑ m : GridIdx Kx Ky Kz,
          spmeChargeGrid p r n *
            (spmeInfluence p m *
              (spmeDftRe p r m * Real.cos (dftAngle m n) -
               spmeDftIm p r m * Real.sin (dftAngle m n))) := Finset.sum_comm
    _ = ∑ n : GridIdx Kx Ky Kz, spmeChargeGrid p r n *
          ∑ m : GridIdx Kx Ky Kz, spmeInfluence p m *
            (spmeDftRe p r m * Real.cos (dftAngle m n) -
             spmeDftIm p r m * Real.sin (dftAngle m n)) := by
        refine Finset.sum_congr rfl fun n _ => (Finset.mul_sum _ _ _).symm

/-- Grid sum of the 3D spreading-weight gradient vanishes: `∑_n ∇_r W(r, n) = 0`. -/
theorem spmeWeightGrad_sum_zero {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hp : 3 ≤ p.order) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz) (rv : Vec3 ℝ) :
    ∑ n : GridIdx Kx Ky Kz, spmeWeightGrad p rv n = 0 := by
  have hcompX : ∀ s : Finset (GridIdx Kx Ky Kz),
      (∑ n ∈ s, spmeWeightGrad p rv n).x = ∑ n ∈ s, (spmeWeightGrad p rv n).x := by
    intro s; induction s using Finset.induction with
    | empty => simp
    | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, Vec3.add_x, ih]
  have hcompY : ∀ s : Finset (GridIdx Kx Ky Kz),
      (∑ n ∈ s, spmeWeightGrad p rv n).y = ∑ n ∈ s, (spmeWeightGrad p rv n).y := by
    intro s; induction s using Finset.induction with
    | empty => simp
    | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, Vec3.add_y, ih]
  have hcompZ : ∀ s : Finset (GridIdx Kx Ky Kz),
      (∑ n ∈ s, spmeWeightGrad p rv n).z = ∑ n ∈ s, (spmeWeightGrad p rv n).z := by
    intro s; induction s using Finset.induction with
    | empty => simp
    | insert a s ha ih => rw [Finset.sum_insert ha, Finset.sum_insert ha, Vec3.add_z, ih]
  have hx : (∑ n : GridIdx Kx Ky Kz, spmeWeightGrad p rv n).x = 0 := by
    rw [hcompX]
    have hcongr : ∑ n : GridIdx Kx Ky Kz, (spmeWeightGrad p rv n).x =
        ∑ n : GridIdx Kx Ky Kz,
          ((Kx : ℝ) / p.ewald.box.lx) *
            periodicBsplineDeriv p.order Kx (((Kx : ℝ) / p.ewald.box.lx) * rv.x) n.1 *
            periodicBspline p.order Ky (((Ky : ℝ) / p.ewald.box.ly) * rv.y) n.2.1 *
            periodicBspline p.order Kz (((Kz : ℝ) / p.ewald.box.lz) * rv.z) n.2.2 := rfl
    rw [hcongr, sum_prod3_mul, bsplineDeriv_sum_zero hp hKx, mul_zero, zero_mul, zero_mul]
  have hy : (∑ n : GridIdx Kx Ky Kz, spmeWeightGrad p rv n).y = 0 := by
    rw [hcompY]
    have hcongr : ∑ n : GridIdx Kx Ky Kz, (spmeWeightGrad p rv n).y =
        ∑ n : GridIdx Kx Ky Kz,
          ((Ky : ℝ) / p.ewald.box.ly) *
            periodicBspline p.order Kx (((Kx : ℝ) / p.ewald.box.lx) * rv.x) n.1 *
            periodicBsplineDeriv p.order Ky (((Ky : ℝ) / p.ewald.box.ly) * rv.y) n.2.1 *
            periodicBspline p.order Kz (((Kz : ℝ) / p.ewald.box.lz) * rv.z) n.2.2 := rfl
    rw [hcongr, sum_prod3_mul, bsplineDeriv_sum_zero hp hKy, mul_zero, zero_mul]
  have hz : (∑ n : GridIdx Kx Ky Kz, spmeWeightGrad p rv n).z = 0 := by
    rw [hcompZ]
    have hcongr : ∑ n : GridIdx Kx Ky Kz, (spmeWeightGrad p rv n).z =
        ∑ n : GridIdx Kx Ky Kz,
          ((Kz : ℝ) / p.ewald.box.lz) *
            periodicBspline p.order Kx (((Kx : ℝ) / p.ewald.box.lx) * rv.x) n.1 *
            periodicBspline p.order Ky (((Ky : ℝ) / p.ewald.box.ly) * rv.y) n.2.1 *
            periodicBsplineDeriv p.order Kz (((Kz : ℝ) / p.ewald.box.lz) * rv.z) n.2.2 := rfl
    rw [hcongr, sum_prod3_mul, bsplineDeriv_sum_zero hp hKz, mul_zero]
  exact Vec3.ext hx hy hz

/-- A spatially constant grid potential `Ψ(n) = c` exerts exact zero SPME force on every atom. -/
theorem spmeConstPotential_force_zero {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hp : 3 ≤ p.order) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (c : ℝ) (r : Fin N → Vec3 ℝ) (i : Fin N) :
    (-p.ewald.charges i) • ∑ n : GridIdx Kx Ky Kz, c • spmeWeightGrad p (r i) n = 0 := by
  rw [← Finset.smul_sum, spmeWeightGrad_sum_zero p hp hKx hKy hKz (r i), smul_zero, smul_zero]

/-! ### Exact Discrete Grid-Shift Invariance -/

/-- Discrete grid translation vector `(a_x L_x / K_x, a_y L_y / K_y, a_z L_z / K_z)`. -/
noncomputable def gridShiftVec (box : PBC.Box ℝ) (Kx Ky Kz : ℕ) (ax ay az : ℤ) : Vec3 ℝ :=
  ⟨(ax : ℝ) * box.lx / (Kx : ℝ), (ay : ℝ) * box.ly / (Ky : ℝ), (az : ℝ) * box.lz / (Kz : ℝ)⟩

private theorem dftAngle_shift {Kx Ky Kz : ℕ} (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (ax ay az : ℤ) (m n : GridIdx Kx Ky Kz) :
    ∃ k : ℤ,
      dftAngle m (shiftFin Kx hKx (-ax) n.1, shiftFin Ky hKy (-ay) n.2.1,
        shiftFin Kz hKz (-az) n.2.2) =
      dftAngle m n +
        2 * Real.pi *
          ((m.1.val : ℝ) * (ax : ℝ) / (Kx : ℝ) +
           (m.2.1.val : ℝ) * (ay : ℝ) / (Ky : ℝ) +
           (m.2.2.val : ℝ) * (az : ℝ) / (Kz : ℝ)) +
        (k : ℝ) * (2 * Real.pi) := by
  have h1d : ∀ {K : ℕ} (hK : 1 ≤ K) (a : ℤ) (mi ni : Fin K),
      ∃ q : ℤ, (mi.val : ℝ) * ((shiftFin K hK (-a) ni).val : ℝ) / (K : ℝ) =
        (mi.val : ℝ) * (ni.val : ℝ) / (K : ℝ) + (mi.val : ℝ) * (a : ℝ) / (K : ℝ) +
          (q : ℝ) := by
    intro K hK a mi ni
    have hKpos : (0 : ℤ) < (K : ℤ) := by exact_mod_cast hK
    have hK_ne : (K : ℝ) ≠ 0 := by positivity
    let q0 : ℤ := ((ni.val : ℤ) + a) / (K : ℤ)
    refine ⟨-(mi.val : ℤ) * q0, ?_⟩
    have hv : ((shiftFin K hK (-a) ni).val : ℤ) = ((ni.val : ℤ) + a) % (K : ℤ) := by
      rw [shiftFin_val_eq hK (-a) ni, sub_neg_eq_add]
    have hdm : (K : ℤ) * q0 + ((shiftFin K hK (-a) ni).val : ℤ) = (ni.val : ℤ) + a := by
      rw [hv]; exact Int.mul_ediv_add_emod _ _
    have hdmR : ((shiftFin K hK (-a) ni).val : ℝ) =
        (ni.val : ℝ) + (a : ℝ) - (K : ℝ) * (q0 : ℝ) := by
      have : (((K : ℤ) * q0 + ((shiftFin K hK (-a) ni).val : ℤ) : ℤ) : ℝ) =
          (((ni.val : ℤ) + a : ℤ) : ℝ) := by exact_mod_cast hdm
      push_cast at this; linarith
    rw [hdmR]
    push_cast
    field_simp
    ring
  obtain ⟨qx, hqx⟩ := h1d hKx ax m.1 n.1
  obtain ⟨qy, hqy⟩ := h1d hKy ay m.2.1 n.2.1
  obtain ⟨qz, hqz⟩ := h1d hKz az m.2.2 n.2.2
  refine ⟨qx + qy + qz, ?_⟩
  unfold dftAngle
  dsimp only
  rw [hqx, hqy, hqz]
  push_cast
  ring

/-- Exact discrete grid-shift invariance of SPME reciprocal energy:
`U_{SPME,recip}(r + (a_x L_x / K_x, a_y L_y / K_y, a_z L_z / K_z)) = U_{SPME,recip}(r)`. -/
theorem spmeRecipEnergy_grid_shift_invariant {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hbox : p.ewald.box.pos) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (ax ay az : ℤ) (r : Fin N → Vec3 ℝ) :
    let δ := gridShiftVec p.ewald.box Kx Ky Kz ax ay az
    spmeRecipEnergy p (fun i => r i + δ) = spmeRecipEnergy p r := by
  intro δ
  have hLx_ne : p.ewald.box.lx ≠ 0 := ne_of_gt hbox.1
  have hLy_ne : p.ewald.box.ly ≠ 0 := ne_of_gt hbox.2.1
  have hLz_ne : p.ewald.box.lz ≠ 0 := ne_of_gt hbox.2.2
  have hKx_ne : (Kx : ℝ) ≠ 0 := by positivity
  have hKy_ne : (Ky : ℝ) ≠ 0 := by positivity
  have hKz_ne : (Kz : ℝ) ≠ 0 := by positivity
  let e : GridIdx Kx Ky Kz ≃ GridIdx Kx Ky Kz :=
    Equiv.prodCongr (shiftFinEquiv Kx hKx ax)
      (Equiv.prodCongr (shiftFinEquiv Ky hKy ay) (shiftFinEquiv Kz hKz az))
  have hQ_shift : ∀ n : GridIdx Kx Ky Kz,
      spmeChargeGrid p (fun i => r i + δ) n = spmeChargeGrid p r (e n) := by
    intro n
    unfold spmeChargeGrid
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 1
    unfold spmeWeight
    dsimp only
    have hux : ((Kx : ℝ) / p.ewald.box.lx) * (r i + δ).x =
        ((Kx : ℝ) / p.ewald.box.lx) * (r i).x + (ax : ℝ) := by
      simp only [Vec3.add_x, δ, gridShiftVec]; field_simp
    have huy : ((Ky : ℝ) / p.ewald.box.ly) * (r i + δ).y =
        ((Ky : ℝ) / p.ewald.box.ly) * (r i).y + (ay : ℝ) := by
      simp only [Vec3.add_y, δ, gridShiftVec]; field_simp
    have huz : ((Kz : ℝ) / p.ewald.box.lz) * (r i + δ).z =
        ((Kz : ℝ) / p.ewald.box.lz) * (r i).z + (az : ℝ) := by
      simp only [Vec3.add_z, δ, gridShiftVec]; field_simp
    rw [hux, huy, huz, periodicBspline_add_int hKx, periodicBspline_add_int hKy,
      periodicBspline_add_int hKz]
    rfl
  unfold spmeRecipEnergy
  congr 1
  refine Finset.sum_congr rfl fun m _ => ?_
  congr 1
  let φ : ℝ := 2 * Real.pi *
    ((m.1.val : ℝ) * (ax : ℝ) / (Kx : ℝ) +
     (m.2.1.val : ℝ) * (ay : ℝ) / (Ky : ℝ) +
     (m.2.2.val : ℝ) * (az : ℝ) / (Kz : ℝ))
  have hcos_shift : ∀ n : GridIdx Kx Ky Kz,
      Real.cos (dftAngle m (e.symm n)) =
        Real.cos φ * Real.cos (dftAngle m n) - Real.sin φ * Real.sin (dftAngle m n) := by
    intro n
    obtain ⟨k, hk⟩ := dftAngle_shift hKx hKy hKz ax ay az m n
    change Real.cos (dftAngle m (shiftFin Kx hKx (-ax) n.1, shiftFin Ky hKy (-ay) n.2.1,
        shiftFin Kz hKz (-az) n.2.2)) = _
    rw [hk, Real.cos_add_int_mul_two_pi, Real.cos_add]
    ring
  have hsin_shift : ∀ n : GridIdx Kx Ky Kz,
      Real.sin (dftAngle m (e.symm n)) =
        Real.sin φ * Real.cos (dftAngle m n) + Real.cos φ * Real.sin (dftAngle m n) := by
    intro n
    obtain ⟨k, hk⟩ := dftAngle_shift hKx hKy hKz ax ay az m n
    change Real.sin (dftAngle m (shiftFin Kx hKx (-ax) n.1, shiftFin Ky hKy (-ay) n.2.1,
        shiftFin Kz hKz (-az) n.2.2)) = _
    rw [hk, Real.sin_add_int_mul_two_pi, Real.sin_add]
    ring
  have hRe : spmeDftRe p (fun i => r i + δ) m =
      Real.cos φ * spmeDftRe p r m + Real.sin φ * spmeDftIm p r m := by
    unfold spmeDftRe spmeDftIm
    simp_rw [hQ_shift]
    rw [← e.symm.sum_comp]
    simp only [Equiv.apply_symm_apply, hcos_shift]
    rw [mul_neg, ← sub_eq_add_neg, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun n _ => by ring
  have hIm : spmeDftIm p (fun i => r i + δ) m =
      -(Real.sin φ * spmeDftRe p r m) + Real.cos φ * spmeDftIm p r m := by
    unfold spmeDftRe spmeDftIm
    simp_rw [hQ_shift]
    rw [← e.symm.sum_comp]
    simp only [Equiv.apply_symm_apply, hsin_shift]
    rw [mul_neg, Finset.mul_sum, Finset.mul_sum, ← neg_add, ← Finset.sum_add_distrib]
    congr 1
    refine Finset.sum_congr rfl fun n _ => by ring
  rw [hRe, hIm]
  have hid : Real.cos φ ^ 2 + Real.sin φ ^ 2 = 1 := Real.cos_sq_add_sin_sq φ
  calc (Real.cos φ * spmeDftRe p r m + Real.sin φ * spmeDftIm p r m) ^ 2 +
        (-(Real.sin φ * spmeDftRe p r m) + Real.cos φ * spmeDftIm p r m) ^ 2
      = (Real.cos φ ^ 2 + Real.sin φ ^ 2) * (spmeDftRe p r m ^ 2 + spmeDftIm p r m ^ 2) := by ring
    _ = spmeDftRe p r m ^ 2 + spmeDftIm p r m ^ 2 := by rw [hid, one_mul]

/-- Exact discrete grid-shift invariance of the full 6-term SPME total energy. -/
theorem spmeEnergy_total_grid_shift_invariant {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hbox : p.ewald.box.pos) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (hdip : p.ewald.includeDipole = false ∨ ∑ i : Fin N, p.ewald.charges i = 0)
    (ax ay az : ℤ) (r : Fin N → Vec3 ℝ) :
    let δ := gridShiftVec p.ewald.box Kx Ky Kz ax ay az
    spmeEnergy p (fun i => r i + δ) = spmeEnergy p r := by
  intro δ
  unfold spmeEnergy
  rw [ewaldRealEnergy_translation_invariant,
    spmeRecipEnergy_grid_shift_invariant p hbox hKx hKy hKz ax ay az r,
    ewaldExclusionEnergy_translation_invariant]
  have hd : ewaldDipoleEnergy p.ewald (fun i => r i + δ) = ewaldDipoleEnergy p.ewald r := by
    rcases hdip with hf | hneutral
    · simp [ewaldDipoleEnergy, hf]
    · exact ewaldDipoleEnergy_translation_invariant_of_neutral p.ewald δ r hneutral
  rw [hd]

/-! ### Exact SPME Analytical Gradient Theorems (`F = -∇U`) -/

private theorem hasGradientAt_const' {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E] (c : ℝ) (x : E) :
    HasGradientAt (fun _ : E => c) (0 : E) x := by
  rw [hasGradientAt_iff_hasFDerivAt, map_zero]
  exact hasFDerivAt_const c x

private theorem hasGradientAt_mul {E : Type*} [NormedAddCommGroup E]
    [InnerProductSpace ℝ E] [CompleteSpace E]
    {f g : E → ℝ} {f' g' x : E}
    (hf : HasGradientAt f f' x) (hg : HasGradientAt g g' x) :
    HasGradientAt (fun y => f y * g y) (g x • f' + f x • g') x := by
  rw [hasGradientAt_iff_hasFDerivAt]
  have h := hf.hasFDerivAt.mul hg.hasFDerivAt
  refine h.congr_fderiv ?_
  ext v
  simp only [add_apply, smul_apply,
    InnerProductSpace.toDual_apply_apply, inner_add_left, inner_smul_left,
    RCLike.conj_to_real, smul_eq_mul]
  ring

private theorem hasGradientAt_spmeWeight {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hp : 3 ≤ p.order) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (rv : Vec3 ℝ) (n : GridIdx Kx Ky Kz) :
    HasGradientAt (fun v => spmeWeight p v n) (spmeWeightGrad p rv n) rv := by
  let sx := (Kx : ℝ) / p.ewald.box.lx
  let sy := (Ky : ℝ) / p.ewald.box.ly
  let sz := (Kz : ℝ) / p.ewald.box.lz
  have hgx : HasGradientAt (fun v : Vec3 ℝ => sx * v.x) ⟨sx, 0, 0⟩ rv := by
    have h := Vec3.hasGradientAt_dot_right (⟨sx, 0, 0⟩ : Vec3 ℝ) rv
    convert h using 1; funext v; unfold Vec3.dot; ring
  have hgy : HasGradientAt (fun v : Vec3 ℝ => sy * v.y) ⟨0, sy, 0⟩ rv := by
    have h := Vec3.hasGradientAt_dot_right (⟨0, sy, 0⟩ : Vec3 ℝ) rv
    convert h using 1; funext v; unfold Vec3.dot; ring
  have hgz : HasGradientAt (fun v : Vec3 ℝ => sz * v.z) ⟨0, 0, sz⟩ rv := by
    have h := Vec3.hasGradientAt_dot_right (⟨0, 0, sz⟩ : Vec3 ℝ) rv
    convert h using 1; funext v; unfold Vec3.dot; ring
  have hwx : HasGradientAt (fun v : Vec3 ℝ => periodicBspline p.order Kx (sx * v.x) n.1)
      (periodicBsplineDeriv p.order Kx (sx * rv.x) n.1 • (⟨sx, 0, 0⟩ : Vec3 ℝ)) rv :=
    Vec3.hasGradientAt_comp_real (f := fun v : Vec3 ℝ => sx * v.x)
      (hasDerivAt_periodicBspline hp hKx n.1 (sx * rv.x)) hgx
  have hwy : HasGradientAt (fun v : Vec3 ℝ => periodicBspline p.order Ky (sy * v.y) n.2.1)
      (periodicBsplineDeriv p.order Ky (sy * rv.y) n.2.1 • (⟨0, sy, 0⟩ : Vec3 ℝ)) rv :=
    Vec3.hasGradientAt_comp_real (f := fun v : Vec3 ℝ => sy * v.y)
      (hasDerivAt_periodicBspline hp hKy n.2.1 (sy * rv.y)) hgy
  have hwz : HasGradientAt (fun v : Vec3 ℝ => periodicBspline p.order Kz (sz * v.z) n.2.2)
      (periodicBsplineDeriv p.order Kz (sz * rv.z) n.2.2 • (⟨0, 0, sz⟩ : Vec3 ℝ)) rv :=
    Vec3.hasGradientAt_comp_real (f := fun v : Vec3 ℝ => sz * v.z)
      (hasDerivAt_periodicBspline hp hKz n.2.2 (sz * rv.z)) hgz
  have hprod := hasGradientAt_mul (hasGradientAt_mul hwx hwy) hwz
  unfold spmeWeight spmeWeightGrad
  convert hprod using 1
  ext <;> simp only [Vec3.add_x, Vec3.add_y, Vec3.add_z, Vec3.smul_x, Vec3.smul_y, Vec3.smul_z] <;>
    dsimp only [sx, sy, sz] <;> ring

private theorem hasGradientAt_spmeChargeGrid {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hp : 3 ≤ p.order) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (r : Fin N → Vec3 ℝ) (i : Fin N) (n : GridIdx Kx Ky Kz) :
    HasGradientAt (fun ri => spmeChargeGrid p (Function.update r i ri) n)
      (p.ewald.charges i • spmeWeightGrad p (r i) n) (r i) := by
  let rest : ℝ := ∑ j ∈ Finset.univ.erase i, p.ewald.charges j * spmeWeight p (r j) n
  have hfn : (fun ri => spmeChargeGrid p (Function.update r i ri) n) =
      fun ri => p.ewald.charges i * spmeWeight p ri n - (-rest) := by
    funext ri
    unfold spmeChargeGrid
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i), Function.update_self, sub_neg_eq_add]
    congr 1
    refine Finset.sum_congr rfl fun j hj => ?_
    rw [Function.update_of_ne (Finset.ne_of_mem_erase hj)]
  rw [hfn]
  exact Vec3.hasGradientAt_sub_const (-rest)
    (Vec3.hasGradientAt_const_smul (p.ewald.charges i)
      (hasGradientAt_spmeWeight p hp hKx hKy hKz (r i) n))

/-- Exact SPME reciprocal force theorem: `F_i^{recip} = -∇_{r_i} U_{SPME,recip}(r)` for all
B-spline orders `p ≥ 3` (including `p = 4, 5`), all grid sizes `K_d ≥ 1`, and arbitrary charges/positions. -/
theorem spmeRecipForce_eq_neg_grad {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hp : 3 ≤ p.order) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (r : Fin N → Vec3 ℝ) (i : Fin N) :
    HasGradientAt (fun ri => spmeRecipEnergy p (Function.update r i ri))
      (-spmeRecipForce p r i) (r i) := by
  have hRe : ∀ m : GridIdx Kx Ky Kz,
      HasGradientAt (fun ri => spmeDftRe p (Function.update r i ri) m)
        (∑ n : GridIdx Kx Ky Kz,
          Real.cos (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n)) (r i) := by
    intro m
    have hfn : (fun ri => spmeDftRe p (Function.update r i ri) m) =
        fun ri => ∑ n : GridIdx Kx Ky Kz,
          Real.cos (dftAngle m n) * spmeChargeGrid p (Function.update r i ri) n := by
      funext ri; unfold spmeDftRe; refine Finset.sum_congr rfl fun n _ => mul_comm _ _
    rw [hfn]
    exact Vec3.hasGradientAt_sum fun n _ =>
      Vec3.hasGradientAt_const_smul (Real.cos (dftAngle m n))
        (hasGradientAt_spmeChargeGrid p hp hKx hKy hKz r i n)
  have hIm : ∀ m : GridIdx Kx Ky Kz,
      HasGradientAt (fun ri => spmeDftIm p (Function.update r i ri) m)
        (-(∑ n : GridIdx Kx Ky Kz,
          Real.sin (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n))) (r i) := by
    intro m
    have hfn : (fun ri => spmeDftIm p (Function.update r i ri) m) =
        fun ri => -(∑ n : GridIdx Kx Ky Kz,
          Real.sin (dftAngle m n) * spmeChargeGrid p (Function.update r i ri) n) := by
      funext ri; unfold spmeDftIm; congr 1; refine Finset.sum_congr rfl fun n _ => mul_comm _ _
    rw [hfn]
    exact Vec3.hasGradientAt_neg (Vec3.hasGradientAt_sum fun n _ =>
      Vec3.hasGradientAt_const_smul (Real.sin (dftAngle m n))
        (hasGradientAt_spmeChargeGrid p hp hKx hKy hKz r i n))
  have hterm : ∀ m : GridIdx Kx Ky Kz,
      HasGradientAt
        (fun ri => spmeInfluence p m *
          (spmeDftRe p (Function.update r i ri) m ^ 2 +
           spmeDftIm p (Function.update r i ri) m ^ 2))
        (spmeInfluence p m •
          ((2 * spmeDftRe p r m) •
              (∑ n : GridIdx Kx Ky Kz,
                Real.cos (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n)) +
           (2 * spmeDftIm p r m) •
              (-(∑ n : GridIdx Kx Ky Kz,
                Real.sin (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n))))) (r i) := by
    intro m
    have hRe2 : HasGradientAt (fun ri => spmeDftRe p (Function.update r i ri) m ^ 2)
        ((2 * spmeDftRe p r m) •
          (∑ n : GridIdx Kx Ky Kz,
            Real.cos (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n))) (r i) := by
      have hp2 : HasDerivAt (fun t : ℝ => t ^ 2) (2 * spmeDftRe p r m)
          (spmeDftRe p (Function.update r i (r i)) m) := by
        rw [Function.update_eq_self]; simpa using hasDerivAt_pow 2 (spmeDftRe p r m)
      exact Vec3.hasGradientAt_comp_real
        (f := fun ri => spmeDftRe p (Function.update r i ri) m) hp2 (hRe m)
    have hIm2 : HasGradientAt (fun ri => spmeDftIm p (Function.update r i ri) m ^ 2)
        ((2 * spmeDftIm p r m) •
          (-(∑ n : GridIdx Kx Ky Kz,
            Real.sin (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n)))) (r i) := by
      have hp2 : HasDerivAt (fun t : ℝ => t ^ 2) (2 * spmeDftIm p r m)
          (spmeDftIm p (Function.update r i (r i)) m) := by
        rw [Function.update_eq_self]; simpa using hasDerivAt_pow 2 (spmeDftIm p r m)
      exact Vec3.hasGradientAt_comp_real
        (f := fun ri => spmeDftIm p (Function.update r i ri) m) hp2 (hIm m)
    exact Vec3.hasGradientAt_const_smul (spmeInfluence p m) (Vec3.hasGradientAt_add hRe2 hIm2)
  have hsum := Vec3.hasGradientAt_const_smul (1 / 2 : ℝ)
    (Vec3.hasGradientAt_sum (s := Finset.univ) fun m _ => hterm m)
  unfold spmeRecipEnergy
  convert hsum using 1
  unfold spmeRecipForce spmePotentialGrid
  rw [← neg_smul, neg_neg, Finset.smul_sum, Finset.smul_sum]
  calc ∑ n : GridIdx Kx Ky Kz,
        p.ewald.charges i •
          ((∑ m : GridIdx Kx Ky Kz,
            spmeInfluence p m *
              (spmeDftRe p r m * Real.cos (dftAngle m n) -
               spmeDftIm p r m * Real.sin (dftAngle m n))) • spmeWeightGrad p (r i) n)
      = ∑ n : GridIdx Kx Ky Kz, ∑ m : GridIdx Kx Ky Kz,
          (p.ewald.charges i * spmeInfluence p m *
            (spmeDftRe p r m * Real.cos (dftAngle m n) -
             spmeDftIm p r m * Real.sin (dftAngle m n))) • spmeWeightGrad p (r i) n := by
        refine Finset.sum_congr rfl fun n _ => ?_
        rw [Finset.sum_smul, Finset.smul_sum]
        refine Finset.sum_congr rfl fun m _ => ?_
        rw [smul_smul]; congr 1; ring
    _ = ∑ m : GridIdx Kx Ky Kz, ∑ n : GridIdx Kx Ky Kz,
          (p.ewald.charges i * spmeInfluence p m *
            (spmeDftRe p r m * Real.cos (dftAngle m n) -
             spmeDftIm p r m * Real.sin (dftAngle m n))) • spmeWeightGrad p (r i) n :=
        Finset.sum_comm
    _ = ∑ m : GridIdx Kx Ky Kz,
          (1 / 2 : ℝ) •
            (spmeInfluence p m •
              ((2 * spmeDftRe p r m) •
                  (∑ n : GridIdx Kx Ky Kz,
                    Real.cos (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n)) +
               (2 * spmeDftIm p r m) •
                  (-(∑ n : GridIdx Kx Ky Kz,
                    Real.sin (dftAngle m n) • (p.ewald.charges i • spmeWeightGrad p (r i) n))))) := by
        refine Finset.sum_congr rfl fun m _ => ?_
        rw [smul_neg, ← sub_eq_add_neg, Finset.smul_sum, Finset.smul_sum, ← Finset.sum_sub_distrib,
          Finset.smul_sum, Finset.smul_sum]
        refine Finset.sum_congr rfl fun n _ => ?_
        simp only [smul_smul, ← sub_smul]
        congr 1; ring

/-- Total analytical SPME force equals `-∇_{r_i} U_{SPME}(r)` for all 6 terms combined. -/
theorem spmeEnergy_total_eq_neg_grad {N Kx Ky Kz : ℕ} (p : SPMEParams N Kx Ky Kz)
    (hp : 3 ≤ p.order) (hKx : 1 ≤ Kx) (hKy : 1 ≤ Ky) (hKz : 1 ≤ Kz)
    (r : Fin N → Vec3 ℝ)
    (hbox : p.ewald.box.pos) (hrc_pos : 0 < p.ewald.rc)
    (hrc_half : p.ewald.rc ≤ p.ewald.box.lx / 2 ∧
      p.ewald.rc ≤ p.ewald.box.ly / 2 ∧ p.ewald.rc ≤ p.ewald.box.lz / 2)
    (hreal : ∀ i j, i ≠ j → isException p.ewald i j = false →
      Vec3.norm (PBC.minImage p.ewald.box (r i) (r j)) ≠ 0 ∧
      Vec3.norm (PBC.minImage p.ewald.box (r i) (r j)) ≠ p.ewald.rc)
    (hseam : p.ewald.excPbc = true → ∀ i j, i ≠ j → isException p.ewald i j = true →
      |(PBC.minImage p.ewald.box (r i) (r j)).x| < p.ewald.box.lx / 2 ∧
      |(PBC.minImage p.ewald.box (r i) (r j)).y| < p.ewald.box.ly / 2 ∧
      |(PBC.minImage p.ewald.box (r i) (r j)).z| < p.ewald.box.lz / 2)
    (h14 : ∀ i j, i ≠ j → isExcluded p.ewald i j = false → isPair14 p.ewald i j = true →
      ewaldExclusionDisp p.ewald r i j ≠ 0)
    (i : Fin N) :
    HasGradientAt (fun ri => spmeEnergy p (Function.update r i ri))
      (-spmeForce p r i) (r i) := by
  have h1 := ewaldRealForce_eq_neg_grad p.ewald r hbox hrc_pos hrc_half hreal i
  have h2 := spmeRecipForce_eq_neg_grad p hp hKx hKy hKz r i
  have h3 := hasGradientAt_const' (ewaldSelfEnergy p.ewald) (r i)
  have h4 := hasGradientAt_const' (ewaldBackgroundEnergy p.ewald) (r i)
  have h5 := ewaldExclusionForce_eq_neg_grad p.ewald r (fun _ => hbox) hseam h14 i
  have h6 := ewaldDipoleForce_eq_neg_grad p.ewald r i
  have htot := Vec3.hasGradientAt_add
    (Vec3.hasGradientAt_add
      (Vec3.hasGradientAt_add (Vec3.hasGradientAt_add (Vec3.hasGradientAt_add h1 h2) h3) h4) h5) h6
  unfold spmeEnergy spmeForce
  convert htot using 1
  abel

/-! ### Executable IEEE-754 Binary64 SPME Evaluator (`spmeEvalFloat`) -/

/-- Compute cardinal B-spline `M_p(u)` in IEEE-754 binary64 `Float`. -/
def bsplineFloat : Nat → Float → Float
  | 0, _ => 0.0
  | 1, u => if 0.0 <= u && u < 1.0 then 1.0 else 0.0
  | 2, u =>
    let v := 1.0 - Float.abs (u - 1.0)
    if v > 0.0 then v else 0.0
  | n + 3, u =>
    let nm1 := (n + 2).toFloat
    let np := (n + 3).toFloat
    (u / nm1) * bsplineFloat (n + 2) u + ((np - u) / nm1) * bsplineFloat (n + 2) (u - 1.0)

/-- Compute 1D B-spline values `[M_p(fr + s)]` and derivatives `[M'_p(fr + s)]` for `s ∈ [0, p)`. -/
def bsplineWeightsAndDerivsFloat (order : Nat) (fr : Float) : Array Float × Array Float := Id.run do
  let mut w : Array Float := Array.replicate order 0.0
  let mut dw : Array Float := Array.replicate order 0.0
  for s in [:order] do
    let u := fr + s.toFloat
    w := w.set! s (bsplineFloat order u)
    dw := dw.set! s (bsplineFloat (order - 1) u - bsplineFloat (order - 1) (u - 1.0))
  return (w, dw)

/-- Compute 1D B-spline modulus array `|b(m)|^2` matching OpenMM PME (including Nyquist midpoint
interpolation for even `K` and odd `order`). -/
def bsplineModuliFloat (order K : Nat) : Array Float := Id.run do
  let pi : Float := 3.141592653589793
  let twoPi : Float := 2.0 * pi
  let kF : Float := K.toFloat
  let mut mk : Array Float := Array.replicate (order - 1) 0.0
  for k in [:order - 1] do
    mk := mk.set! k (bsplineFloat order (k + 1).toFloat)
  let mut b2 : Array Float := Array.replicate K 0.0
  for m in [:K] do
    if K % 2 == 0 && 2 * m == K && order % 2 == 1 then
      b2 := b2.set! m 0.0
    else
      let mut re : Float := 0.0
      let mut im : Float := 0.0
      let mF : Float := m.toFloat
      for k in [:order - 1] do
        let ang := twoPi * mF * k.toFloat / kF
        let mv := mk[k]!
        re := re + mv * Float.cos ang
        im := im + mv * Float.sin ang
      let denom := re * re + im * im
      b2 := b2.set! m (if denom > 0.0 then 1.0 / denom else 0.0)
  if K % 2 == 0 && order % 2 == 1 then
    let mid := K / 2
    if mid >= 1 && mid + 1 < K then
      b2 := b2.set! mid (0.5 * (b2[mid - 1]! + b2[mid + 1]!))
  return b2

/-- Non-negative Euclidean modulo `a mod K` for `K > 0`. -/
def posModNat (a : Int) (K : Nat) : Nat :=
  let kI : Int := Int.ofNat K
  let r := a % kI
  (if r < 0 then r + kI else r).toNat

/-- Precomputed 1D DFT trig tables `cos(2π m n / K)` and `sin(2π m n / K)`. -/
def mkDftTables (K : Nat) : Array Float × Array Float := Id.run do
  let pi : Float := 3.141592653589793
  let twoPiOverK : Float := 2.0 * pi / K.toFloat
  let mut cTab : Array Float := Array.replicate (K * K) 0.0
  let mut sTab : Array Float := Array.replicate (K * K) 0.0
  for m in [:K] do
    let mF := m.toFloat
    for n in [:K] do
      let ang := twoPiOverK * mF * n.toFloat
      let idx := m * K + n
      cTab := cTab.set! idx (Float.cos ang)
      sTab := sTab.set! idx (Float.sin ang)
  return (cTab, sTab)

/-- Separable 3D SPME evaluator over IEEE-754 binary64 `Float`, matching OpenMM `Reference` PME. -/
def spmeEvalFloat (positions : Array (Vec3 Float)) (charges : Array Float)
    (box : PBC.Box Float) (alpha rc ke : Float)
    (grid : Nat × Nat × Nat) (order : Nat := 5)
    (exclusions : Array (Nat × Nat) := #[])
    (pairs14 : Array (Nat × Nat × Float) := #[])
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
      ⟨if v.x != 0.0 then s * v.x else 0.0,
       if v.y != 0.0 then s * v.y else 0.0,
       if v.z != 0.0 then s * v.z else 0.0⟩
  let exclSet := Coulomb.mkNormPairSet exclusions n
  let mut p14Map : Std.HashMap (Nat × Nat) Float := {}
  for (i, j, s) in pairs14 do
    if i < n && j < n && i != j then
      let pair := if i < j then (i, j) else (j, i)
      if !exclSet.contains pair then
        p14Map := p14Map.insert pair s
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  -- 1. Real-space pairwise sum
  let mut eReal : Float := 0.0
  let rc2 : Float := rc * rc
  for i in [:n] do
    for j in [i+1:n] do
      let qProd := charges[i]! * charges[j]!
      if qProd != 0.0 then
        let pair := (i, j)
        if !exclSet.contains pair && !p14Map.contains pair then
          let d := PBC.minImageFloat box positions[i]! positions[j]!
          let r2 := Vec3.normSq d
          if r2 > 0.0 && r2 < rc2 then
            let r := Float.sqrt r2
            let invR := 1.0 / r
            let ar := alpha * r
            let erfcVal := erfcFloat ar
            eReal := eReal + ke * qProd * erfcVal * invR
            let fOverR := ((-ke * qProd * (erfcVal + twoOverSqrtPi * ar * Float.exp (-ar * ar))) * invR) * invR
            let fij := safeScale fOverR (invR • d)
            forces := forces.set! i (forces[i]! + fij)
            forces := forces.set! j (forces[j]! - fij)
  -- 2. SPME reciprocal space (spread -> separable 3D DFT -> G multiply -> separable 3D IDFT -> gather)
  let (kx, ky, kz) := grid
  let kyz := ky * kz
  let kTotal := kx * kyz
  let sxScale := kx.toFloat / box.lx
  let syScale := ky.toFloat / box.ly
  let szScale := kz.toFloat / box.lz
  let mut qGrid : Array Float := Array.replicate kTotal 0.0
  let mut atomK0 : Array (Int × Int × Int) := Array.mkEmpty n
  let mut atomWx : Array (Array Float) := Array.mkEmpty n
  let mut atomWy : Array (Array Float) := Array.mkEmpty n
  let mut atomWz : Array (Array Float) := Array.mkEmpty n
  let mut atomDwx : Array (Array Float) := Array.mkEmpty n
  let mut atomDwy : Array (Array Float) := Array.mkEmpty n
  let mut atomDwz : Array (Array Float) := Array.mkEmpty n
  for i in [:n] do
    let r := positions[i]!
    let ux := sxScale * r.x
    let uy := syScale * r.y
    let uz := szScale * r.z
    let fx0 := Float.floor ux
    let fy0 := Float.floor uy
    let fz0 := Float.floor uz
    let k0x : Int := if fx0 < 0.0 then -(Int.ofNat (-fx0).toUInt64.toNat) else Int.ofNat fx0.toUInt64.toNat
    let k0y : Int := if fy0 < 0.0 then -(Int.ofNat (-fy0).toUInt64.toNat) else Int.ofNat fy0.toUInt64.toNat
    let k0z : Int := if fz0 < 0.0 then -(Int.ofNat (-fz0).toUInt64.toNat) else Int.ofNat fz0.toUInt64.toNat
    let (wx, dwx) := bsplineWeightsAndDerivsFloat order (ux - fx0)
    let (wy, dwy) := bsplineWeightsAndDerivsFloat order (uy - fy0)
    let (wz, dwz) := bsplineWeightsAndDerivsFloat order (uz - fz0)
    atomK0 := atomK0.push (k0x, k0y, k0z)
    atomWx := atomWx.push wx
    atomWy := atomWy.push wy
    atomWz := atomWz.push wz
    atomDwx := atomDwx.push dwx
    atomDwy := atomDwy.push dwy
    atomDwz := atomDwz.push dwz
    let qi := charges[i]!
    if qi != 0.0 then
      for sx in [:order] do
        let nx := posModNat (k0x - Int.ofNat sx) kx
        let qwx := qi * wx[sx]!
        for sy in [:order] do
          let ny := posModNat (k0y - Int.ofNat sy) ky
          let qwxy := qwx * wy[sy]!
          let base := nx * kyz + ny * kz
          for sz in [:order] do
            let nz := posModNat (k0z - Int.ofNat sz) kz
            let idx := base + nz
            qGrid := qGrid.set! idx (qGrid[idx]! + qwxy * wz[sz]!)
  let (cxTab, sxTab) := mkDftTables kx
  let (cyTab, syTab) := mkDftTables ky
  let (czTab, szTab) := mkDftTables kz
  -- Forward Pass 1: real Q(nx, ny, nz) -> complex A(nx, ny, mz) along z
  let mut aRe : Array Float := Array.replicate kTotal 0.0
  let mut aIm : Array Float := Array.replicate kTotal 0.0
  for nx in [:kx] do
    for ny in [:ky] do
      let base := nx * kyz + ny * kz
      for mz in [:kz] do
        let tOff := mz * kz
        let mut sRe : Float := 0.0
        let mut sIm : Float := 0.0
        for nz in [:kz] do
          let qv := qGrid[base + nz]!
          sRe := sRe + qv * czTab[tOff + nz]!
          sIm := sIm - qv * szTab[tOff + nz]!
        aRe := aRe.set! (base + mz) sRe
        aIm := aIm.set! (base + mz) sIm
  -- Forward Pass 2: complex A(nx, ny, mz) -> complex B(nx, my, mz) along y
  let mut bRe : Array Float := Array.replicate kTotal 0.0
  let mut bIm : Array Float := Array.replicate kTotal 0.0
  for nx in [:kx] do
    let xOff := nx * kyz
    for mz in [:kz] do
      for my in [:ky] do
        let tOff := my * ky
        let mut sRe : Float := 0.0
        let mut sIm : Float := 0.0
        for ny in [:ky] do
          let idx := xOff + ny * kz + mz
          let ar := aRe[idx]!
          let ai := aIm[idx]!
          let c := cyTab[tOff + ny]!
          let s := syTab[tOff + ny]!
          sRe := sRe + ar * c + ai * s
          sIm := sIm + ai * c - ar * s
        let oIdx := xOff + my * kz + mz
        bRe := bRe.set! oIdx sRe
        bIm := bIm.set! oIdx sIm
  -- Forward Pass 3: complex B(nx, my, mz) -> complex Qhat(mx, my, mz) along x
  let mut qhRe : Array Float := Array.replicate kTotal 0.0
  let mut qhIm : Array Float := Array.replicate kTotal 0.0
  for my in [:ky] do
    for mz in [:kz] do
      let yzOff := my * kz + mz
      for mx in [:kx] do
        let tOff := mx * kx
        let mut sRe : Float := 0.0
        let mut sIm : Float := 0.0
        for nx in [:kx] do
          let idx := nx * kyz + yzOff
          let br := bRe[idx]!
          let bi := bIm[idx]!
          let c := cxTab[tOff + nx]!
          let s := sxTab[tOff + nx]!
          sRe := sRe + br * c + bi * s
          sIm := sIm + bi * c - br * s
        let oIdx := mx * kyz + yzOff
        qhRe := qhRe.set! oIdx sRe
        qhIm := qhIm.set! oIdx sIm
  -- Influence function multiply & reciprocal energy
  let bx2 := bsplineModuliFloat order kx
  let by2 := bsplineModuliFloat order ky
  let bz2 := bsplineModuliFloat order kz
  let prefG : Float := ke / (pi * vol)
  let pi2OverA2 : Float := (pi * pi) / (alpha * alpha)
  let invLx := 1.0 / box.lx
  let invLy := 1.0 / box.ly
  let invLz := 1.0 / box.lz
  let mut eRecip : Float := 0.0
  for mx in [:kx] do
    let mxs : Float := if 2 * mx <= kx then mx.toFloat else (mx.toFloat - kx.toFloat)
    let rx := mxs * invLx
    let rx2 := rx * rx
    let bmx := bx2[mx]!
    for my in [:ky] do
      let mys : Float := if 2 * my <= ky then my.toFloat else (my.toFloat - ky.toFloat)
      let ry := mys * invLy
      let rxy2 := rx2 + ry * ry
      let bmxy := bmx * by2[my]!
      let base := mx * kyz + my * kz
      for mz in [:kz] do
        let idx := base + mz
        if mx == 0 && my == 0 && mz == 0 then
          qhRe := qhRe.set! idx 0.0
          qhIm := qhIm.set! idx 0.0
        else
          let mzs : Float := if 2 * mz <= kz then mz.toFloat else (mz.toFloat - kz.toFloat)
          let rz := mzs * invLz
          let m2 := rxy2 + rz * rz
          let g := prefG * (Float.exp (-pi2OverA2 * m2) / m2) * bmxy * bz2[mz]!
          let qr := qhRe[idx]!
          let qi := qhIm[idx]!
          eRecip := eRecip + 0.5 * g * (qr * qr + qi * qi)
          qhRe := qhRe.set! idx (g * qr)
          qhIm := qhIm.set! idx (g * qi)
  -- Inverse Pass 1 (unnormalized, +angle): complex H(mx, my, mz) -> C(nx, my, mz) along x
  for my in [:ky] do
    for mz in [:kz] do
      let yzOff := my * kz + mz
      for nx in [:kx] do
        let mut sRe : Float := 0.0
        let mut sIm : Float := 0.0
        for mx in [:kx] do
          let idx := mx * kyz + yzOff
          let hr := qhRe[idx]!
          let hi := qhIm[idx]!
          let c := cxTab[mx * kx + nx]!
          let s := sxTab[mx * kx + nx]!
          sRe := sRe + hr * c - hi * s
          sIm := sIm + hi * c + hr * s
        let oIdx := nx * kyz + yzOff
        bRe := bRe.set! oIdx sRe
        bIm := bIm.set! oIdx sIm
  -- Inverse Pass 2: complex C(nx, my, mz) -> D(nx, ny, mz) along y
  for nx in [:kx] do
    let xOff := nx * kyz
    for mz in [:kz] do
      for ny in [:ky] do
        let mut sRe : Float := 0.0
        let mut sIm : Float := 0.0
        for my in [:ky] do
          let idx := xOff + my * kz + mz
          let cr := bRe[idx]!
          let ci := bIm[idx]!
          let c := cyTab[my * ky + ny]!
          let s := syTab[my * ky + ny]!
          sRe := sRe + cr * c - ci * s
          sIm := sIm + ci * c + cr * s
        let oIdx := xOff + ny * kz + mz
        aRe := aRe.set! oIdx sRe
        aIm := aIm.set! oIdx sIm
  -- Inverse Pass 3 (real part only): complex D(nx, ny, mz) -> real Psi(nx, ny, nz) along z
  let mut psiGrid : Array Float := Array.replicate kTotal 0.0
  for nx in [:kx] do
    for ny in [:ky] do
      let base := nx * kyz + ny * kz
      for nz in [:kz] do
        let mut sRe : Float := 0.0
        for mz in [:kz] do
          let idx := base + mz
          let dr := aRe[idx]!
          let di := aIm[idx]!
          let c := czTab[mz * kz + nz]!
          let s := szTab[mz * kz + nz]!
          sRe := sRe + dr * c - di * s
        psiGrid := psiGrid.set! (base + nz) sRe
  -- Gather reciprocal forces from Psi
  for i in [:n] do
    let qi := charges[i]!
    if qi != 0.0 then
      let (k0x, k0y, k0z) := atomK0[i]!
      let wx := atomWx[i]!
      let wy := atomWy[i]!
      let wz := atomWz[i]!
      let dwx := atomDwx[i]!
      let dwy := atomDwy[i]!
      let dwz := atomDwz[i]!
      let mut fx : Float := 0.0
      let mut fy : Float := 0.0
      let mut fz : Float := 0.0
      for sx in [:order] do
        let nx := posModNat (k0x - Int.ofNat sx) kx
        let wxs := wx[sx]!
        let dwxs := dwx[sx]!
        for sy in [:order] do
          let ny := posModNat (k0y - Int.ofNat sy) ky
          let wys := wy[sy]!
          let dwys := dwy[sy]!
          let base := nx * kyz + ny * kz
          for sz in [:order] do
            let nz := posModNat (k0z - Int.ofNat sz) kz
            let psi := psiGrid[base + nz]!
            let wzs := wz[sz]!
            let dwzs := dwz[sz]!
            fx := fx - dwxs * wys * wzs * psi
            fy := fy - wxs * dwys * wzs * psi
            fz := fz - wxs * wys * dwzs * psi
      let fRecip : Vec3 Float := ⟨qi * sxScale * fx, qi * syScale * fy, qi * szScale * fz⟩
      forces := forces.set! i (forces[i]! + fRecip)
  -- 3. Self & neutralizing plasma background energy
  let mut sumQ : Float := 0.0
  let mut sumSqQ : Float := 0.0
  for i in [:n] do
    let qi := charges[i]!
    sumQ := sumQ + qi
    sumSqQ := sumSqQ + qi * qi
  let eSelf : Float := -ke * (alpha * invSqrtPi) * sumSqQ
  let eBg : Float :=
    if includeBackground then -ke * (pi / (2.0 * vol * alpha * alpha)) * (sumQ * sumQ) else 0.0
  -- 4. Exclusions & 1-4 scaled pairs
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
  for ((i, j), scale) in p14Map.toList do
    let qij := charges[i]! * charges[j]!
    let qp := scale * qij
    if qij != 0.0 || qp != 0.0 then
      let d := if excPbc then PBC.minImageFloat box positions[i]! positions[j]! else positions[j]! - positions[i]!
      let (eTerm, fij) := applyExcPair qij qp d
      eExcl := eExcl + eTerm
      forces := forces.set! i (forces[i]! + fij)
      forces := forces.set! j (forces[j]! - fij)
  -- 5. Optional surface dipole term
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

end AtomsLean.ForceField.SPME

end
