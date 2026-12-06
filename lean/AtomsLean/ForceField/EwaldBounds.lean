module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.ForceField.Ewald
public import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral
public import Mathlib.MeasureTheory.Integral.IntegralEqImproper
public import Mathlib.Analysis.SumIntegralComparisons
public import Mathlib.Topology.Algebra.InfiniteSum.NatInt
public import Mathlib.Topology.Algebra.InfiniteSum.Constructions
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.ForceField.EwaldBounds

open AtomsLean
open AtomsLean.ForceField.Ewald
open Filter MeasureTheory Set
open scoped Topology

/-! ### 1. Exact `erfcReal` Tail Bounds -/

private theorem integrableOn_Ioi_exp_neg_sq (x : ℝ) :
    IntegrableOn (fun t : ℝ => Real.exp (-(t ^ 2))) (Set.Ioi x) := by
  have h0 : IntegrableOn (fun t : ℝ => Real.exp (-1 * t ^ 2)) (Set.Ioi (0 : ℝ)) :=
    (integrableOn_Ioi_exp_neg_mul_sq_iff).2 one_pos
  have h0' : IntegrableOn (fun t : ℝ => Real.exp (-(t ^ 2))) (Set.Ioi (0 : ℝ)) := by
    simpa [neg_one_mul] using h0
  have hcont : Continuous (fun t : ℝ => Real.exp (-(t ^ 2))) :=
    Real.continuous_exp.comp (continuous_pow 2).neg
  rcases le_or_gt 0 x with hx | hx
  · exact h0'.mono_set (Set.Ioi_subset_Ioi hx)
  · have hIoc : IntegrableOn (fun t : ℝ => Real.exp (-(t ^ 2))) (Set.Ioc x 0) :=
      hcont.continuousOn.integrableOn_Icc.mono_set Set.Ioc_subset_Icc_self
    have hunion : Set.Ioi x = Set.Ioc x 0 ∪ Set.Ioi 0 := by
      ext t
      simp only [Set.mem_Ioi, Set.mem_union, Set.mem_Ioc]
      constructor
      · intro ht
        rcases le_or_gt t 0 with ht0 | ht0
        · exact Or.inl ⟨ht, ht0⟩
        · exact Or.inr ht0
      · rintro (⟨ht, _⟩ | ht)
        · exact ht
        · exact hx.trans ht
    rw [hunion]
    exact hIoc.union h0'

private theorem tendsto_erfReal_atTop : Tendsto erfReal atTop (𝓝 1) := by
  have hint : IntegrableOn (fun t : ℝ => Real.exp (-1 * t ^ 2)) (Set.Ioi (0 : ℝ)) :=
    (integrableOn_Ioi_exp_neg_mul_sq_iff).2 one_pos
  have htend :
      Tendsto (fun b : ℝ => ∫ t in (0 : ℝ)..b, Real.exp (-1 * t ^ 2)) atTop
        (𝓝 (∫ t in Set.Ioi (0 : ℝ), Real.exp (-1 * t ^ 2))) :=
    intervalIntegral_tendsto_integral_Ioi 0 hint tendsto_id
  have hval : ∫ t in Set.Ioi (0 : ℝ), Real.exp (-1 * t ^ 2) = Real.sqrt Real.pi / 2 := by
    rw [integral_gaussian_Ioi 1, div_one]
  rw [hval] at htend
  have htend' :
      Tendsto (fun b : ℝ => (2 / Real.sqrt Real.pi) * ∫ t in (0 : ℝ)..b, Real.exp (-(t ^ 2)))
        atTop (𝓝 ((2 / Real.sqrt Real.pi) * (Real.sqrt Real.pi / 2))) := by
    have hmul := (tendsto_const_nhds (x := 2 / Real.sqrt Real.pi)).mul htend
    simpa [neg_one_mul] using hmul
  have hnorm : (2 / Real.sqrt Real.pi) * (Real.sqrt Real.pi / 2) = 1 := by
    have hpi : Real.sqrt Real.pi ≠ 0 := (Real.sqrt_pos.2 Real.pi_pos).ne'
    field_simp [hpi]
  rw [hnorm] at htend'
  exact htend'

private theorem tendsto_erfcReal_atTop : Tendsto erfcReal atTop (𝓝 0) := by
  have h : Tendsto (fun x : ℝ => 1 - erfReal x) atTop (𝓝 (1 - 1)) :=
    (tendsto_const_nhds (x := (1 : ℝ))).sub tendsto_erfReal_atTop
  rw [sub_self] at h
  exact h

/-- **S2B-01**: Improper integral representation of `erfcReal`. -/
theorem erfcReal_eq_integral_Ioi (x : ℝ) :
    erfcReal x = (2 / Real.sqrt Real.pi) * ∫ t in Set.Ioi x, Real.exp (-(t ^ 2)) := by
  have hderiv : ∀ t ∈ Set.Ici x,
      HasDerivAt (fun y => -erfcReal y) ((2 / Real.sqrt Real.pi) * Real.exp (-(t ^ 2))) t := by
    intro t _
    have hd := (hasDerivAt_erfcReal t).neg
    convert hd using 1
    simp
  have hnonneg : ∀ t ∈ Set.Ioi x, 0 ≤ (2 / Real.sqrt Real.pi) * Real.exp (-(t ^ 2)) := by
    intro t _
    positivity
  have htend : Tendsto (fun y => -erfcReal y) atTop (𝓝 (0 : ℝ)) := by
    simpa using tendsto_erfcReal_atTop.neg
  have hint := integral_Ioi_of_hasDerivAt_of_nonneg' hderiv hnonneg htend
  simp only [zero_sub, neg_neg] at hint
  have hpull :
      ∫ t in Set.Ioi x, (2 / Real.sqrt Real.pi) * Real.exp (-(t ^ 2)) =
        (2 / Real.sqrt Real.pi) * ∫ t in Set.Ioi x, Real.exp (-(t ^ 2)) :=
    integral_const_mul _ _
  rw [← hpull, hint]

/-- **S2B-02**: Strict positivity of `erfcReal`. -/
theorem erfcReal_pos (x : ℝ) : 0 < erfcReal x := by
  rw [erfcReal_eq_integral_Ioi]
  have hpref : 0 < 2 / Real.sqrt Real.pi := by positivity
  have hintPos : 0 < ∫ t in Set.Ioi x, Real.exp (-(t ^ 2)) := by
    refine (setIntegral_pos_iff_support_of_nonneg_ae
      (ae_of_all _ (fun _ => (Real.exp_pos _).le)) (integrableOn_Ioi_exp_neg_sq x)).2 ?_
    have hsupp : Function.support (fun t : ℝ => Real.exp (-(t ^ 2))) = Set.univ := by
      ext t
      simp [ne_of_gt (Real.exp_pos _)]
    rw [hsupp, Set.univ_inter]
    simp [Real.volume_Ioi]
  exact mul_pos hpref hintPos

/-- **S2B-03**: Antitonicity of `erfcReal`. -/
theorem erfcReal_antitone : Antitone erfcReal := by
  intro x y hxy
  rw [erfcReal_eq_integral_Ioi x, erfcReal_eq_integral_Ioi y]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  exact setIntegral_mono_set (integrableOn_Ioi_exp_neg_sq x)
    (ae_of_all _ (fun _ => (Real.exp_pos _).le))
    (ae_of_all _ fun _ ht => Set.Ioi_subset_Ioi hxy ht)

/-- **S2B-04**: Chernoff upper bound `erfcReal x ≤ exp (-x^2)` for `0 ≤ x`. -/
theorem erfcReal_le_exp {x : ℝ} (hx : 0 ≤ x) :
    erfcReal x ≤ Real.exp (-(x ^ 2)) := by
  rw [erfcReal_eq_integral_Ioi]
  have hintIoi : IntegrableOn (fun t : ℝ => Real.exp (-(t ^ 2))) (Set.Ioi x) :=
    integrableOn_Ioi_exp_neg_sq x
  have hshift :
      ∫ t in Set.Ioi x, Real.exp (-(t ^ 2)) ≤
        Real.exp (-(x ^ 2)) * (Real.sqrt Real.pi / 2) := by
    have hadd : Tendsto (fun b : ℝ => x + b) atTop atTop :=
      tendsto_const_nhds.add_atTop tendsto_id
    have hcomp :
        Tendsto (fun b : ℝ => ∫ t in x..(x + b), Real.exp (-(t ^ 2))) atTop
          (𝓝 (∫ t in Set.Ioi x, Real.exp (-(t ^ 2)))) :=
      intervalIntegral_tendsto_integral_Ioi x hintIoi hadd
    have hle : ∀ᶠ b in atTop,
        ∫ t in x..(x + b), Real.exp (-(t ^ 2)) ≤ Real.exp (-(x ^ 2)) * (Real.sqrt Real.pi / 2) := by
      filter_upwards [eventually_ge_atTop (0 : ℝ)] with b hb
      have hsub :
          ∫ t in x..(x + b), Real.exp (-(t ^ 2)) =
            ∫ u in (0 : ℝ)..b, Real.exp (-((u + x) ^ 2)) := by
        rw [add_comm x b]
        simpa [zero_add] using
          (intervalIntegral.integral_comp_add_right (f := fun t : ℝ => Real.exp (-(t ^ 2))) x
            (a := 0) (b := b)).symm
      rw [hsub]
      have hpt :
          ∫ u in (0 : ℝ)..b, Real.exp (-((u + x) ^ 2)) ≤
            ∫ u in (0 : ℝ)..b, Real.exp (-(x ^ 2)) * Real.exp (-(u ^ 2)) := by
        refine intervalIntegral.integral_mono_on hb
          ((Real.continuous_exp.comp (((continuous_id.add continuous_const).pow 2).neg)).intervalIntegrable 0 b)
          ((continuous_const.mul (Real.continuous_exp.comp (continuous_pow 2).neg)).intervalIntegrable 0 b)
          fun u hu => ?_
        rw [← Real.exp_add]
        apply Real.exp_le_exp.2
        have hu0 : 0 ≤ u := hu.1
        nlinarith [mul_nonneg hu0 hx]
      have hint0 :
          ∫ u in (0 : ℝ)..b, Real.exp (-(u ^ 2)) ≤ Real.sqrt Real.pi / 2 := by
        have h0 : IntegrableOn (fun u : ℝ => Real.exp (-(u ^ 2))) (Set.Ioi 0) :=
          integrableOn_Ioi_exp_neg_sq 0
        have hmono :
            ∫ u in (0 : ℝ)..b, Real.exp (-(u ^ 2)) ≤ ∫ u in Set.Ioi (0 : ℝ), Real.exp (-(u ^ 2)) := by
          rw [intervalIntegral.integral_of_le hb]
          exact setIntegral_mono_set h0 (ae_of_all _ (fun _ => (Real.exp_pos _).le))
            (ae_of_all _ fun _ ht => Set.Ioc_subset_Ioi_self ht)
        have hval : ∫ u in Set.Ioi (0 : ℝ), Real.exp (-(u ^ 2)) = Real.sqrt Real.pi / 2 := by
          have := integral_gaussian_Ioi 1
          simpa [neg_one_mul, div_one] using this
        exact hmono.trans_eq hval
      calc
        ∫ u in (0 : ℝ)..b, Real.exp (-((u + x) ^ 2))
          ≤ ∫ u in (0 : ℝ)..b, Real.exp (-(x ^ 2)) * Real.exp (-(u ^ 2)) := hpt
        _ = Real.exp (-(x ^ 2)) * ∫ u in (0 : ℝ)..b, Real.exp (-(u ^ 2)) :=
            intervalIntegral.integral_const_mul _ _
        _ ≤ Real.exp (-(x ^ 2)) * (Real.sqrt Real.pi / 2) :=
            mul_le_mul_of_nonneg_left hint0 (Real.exp_pos _).le
    exact le_of_tendsto hcomp hle
  calc
    (2 / Real.sqrt Real.pi) * ∫ t in Set.Ioi x, Real.exp (-(t ^ 2))
      ≤ (2 / Real.sqrt Real.pi) * (Real.exp (-(x ^ 2)) * (Real.sqrt Real.pi / 2)) :=
        mul_le_mul_of_nonneg_left hshift (by positivity)
    _ = Real.exp (-(x ^ 2)) := by
        have hpi : Real.sqrt Real.pi ≠ 0 := (Real.sqrt_pos.2 Real.pi_pos).ne'
        field_simp [hpi]

private theorem integrableOn_Ioi_mul_exp_neg_sq {a : ℝ} (ha : 0 ≤ a) {c : ℝ} (hc : 0 < c) :
    IntegrableOn (fun t : ℝ => t * Real.exp (-c * t ^ 2)) (Set.Ioi a) ∧
      ∫ t in Set.Ioi a, t * Real.exp (-c * t ^ 2) = Real.exp (-c * a ^ 2) / (2 * c) := by
  have hderiv : ∀ t ∈ Set.Ici a,
      HasDerivAt (fun y : ℝ => -(Real.exp (-c * y ^ 2) / (2 * c)))
        (t * Real.exp (-c * t ^ 2)) t := by
    intro t _
    have hpow : HasDerivAt (fun y : ℝ => -c * y ^ 2) (-c * (2 * t)) t := by
      simpa using ((hasDerivAt_pow 2 t).const_mul (-c))
    have hexp := hpow.exp
    have hdiv := (hexp.div_const (2 * c)).neg
    convert hdiv using 1
    field_simp [hc.ne']
  have hnonneg : ∀ t ∈ Set.Ioi a, 0 ≤ t * Real.exp (-c * t ^ 2) := by
    intro t ht
    have ht0 : 0 ≤ t := ha.trans ht.out.le
    positivity
  have htendArg : Tendsto (fun y : ℝ => -c * y ^ 2) atTop atBot := by
    have hsq : Tendsto (fun y : ℝ => y ^ 2) atTop atTop := tendsto_pow_atTop (by norm_num)
    exact (tendsto_const_nhds.neg_mul_atTop (neg_neg_of_pos hc) hsq).congr (fun y => by ring)
  have htend : Tendsto (fun y : ℝ => -(Real.exp (-c * y ^ 2) / (2 * c))) atTop (𝓝 0) := by
    have hexp := Real.tendsto_exp_atBot.comp htendArg
    have hdiv := (hexp.div_const (2 * c)).neg
    simpa using hdiv
  refine ⟨integrableOn_Ioi_deriv_of_nonneg' hderiv hnonneg htend, ?_⟩
  have hint := integral_Ioi_of_hasDerivAt_of_nonneg' hderiv hnonneg htend
  simpa using hint

private theorem integrableOn_Ioi_exp_neg_mul_sq_at {a : ℝ} (ha : 0 ≤ a) {c : ℝ} (hc : 0 < c) :
    IntegrableOn (fun t : ℝ => Real.exp (-c * t ^ 2)) (Set.Ioi a) :=
  ((integrableOn_Ioi_exp_neg_mul_sq_iff).2 hc).mono_set (Set.Ioi_subset_Ioi ha)

private theorem integral_Ioi_exp_neg_mul_sq_le {a : ℝ} (ha : 0 < a) {c : ℝ} (hc : 0 < c) :
    ∫ t in Set.Ioi a, Real.exp (-c * t ^ 2) ≤ Real.exp (-c * a ^ 2) / (2 * c * a) := by
  obtain ⟨hmulInt, hmulEq⟩ := integrableOn_Ioi_mul_exp_neg_sq ha.le hc
  have hScaledInt : IntegrableOn (fun t : ℝ => (1 / a) * (t * Real.exp (-c * t ^ 2))) (Set.Ioi a) :=
    hmulInt.const_mul (1 / a)
  have hle : ∀ t ∈ Set.Ioi a, Real.exp (-c * t ^ 2) ≤ (1 / a) * (t * Real.exp (-c * t ^ 2)) := by
    intro t ht
    have h1 : 1 ≤ t / a := (one_le_div ha).2 ht.out.le
    calc
      Real.exp (-c * t ^ 2) = 1 * Real.exp (-c * t ^ 2) := (one_mul _).symm
      _ ≤ (t / a) * Real.exp (-c * t ^ 2) :=
          mul_le_mul_of_nonneg_right h1 (Real.exp_pos _).le
      _ = (1 / a) * (t * Real.exp (-c * t ^ 2)) := by ring
  have hintLe :
      ∫ t in Set.Ioi a, Real.exp (-c * t ^ 2) ≤
        ∫ t in Set.Ioi a, (1 / a) * (t * Real.exp (-c * t ^ 2)) := by
    refine setIntegral_mono_on (integrableOn_Ioi_exp_neg_mul_sq_at ha.le hc) hScaledInt
      measurableSet_Ioi hle
  rw [integral_const_mul, hmulEq] at hintLe
  refine hintLe.trans_eq ?_
  field_simp [hc.ne', ha.ne']

/-- **S2B-05**: Mills' ratio upper bound `erfcReal x ≤ exp (-x^2) / (√π * x)` for `0 < x`. -/
theorem erfcReal_le_mills {x : ℝ} (hx : 0 < x) :
    erfcReal x ≤ Real.exp (-(x ^ 2)) / (Real.sqrt Real.pi * x) := by
  rw [erfcReal_eq_integral_Ioi]
  have hint := integral_Ioi_exp_neg_mul_sq_le hx one_pos
  simp only [neg_one_mul, mul_one] at hint
  calc
    (2 / Real.sqrt Real.pi) * ∫ t in Set.Ioi x, Real.exp (-(t ^ 2))
      ≤ (2 / Real.sqrt Real.pi) * (Real.exp (-(x ^ 2)) / (2 * x)) :=
        mul_le_mul_of_nonneg_left hint (by positivity)
    _ = Real.exp (-(x ^ 2)) / (Real.sqrt Real.pi * x) := by
        have hpi : Real.sqrt Real.pi ≠ 0 := (Real.sqrt_pos.2 Real.pi_pos).ne'
        field_simp [hpi, hx.ne']

/-! ### 2. 1D & 3D Gaussian Lattice Sums -/

private theorem antitoneOn_exp_neg_mul_sq {a : ℝ} (ha : 0 ≤ a) {c : ℝ} (hc : 0 < c) :
    AntitoneOn (fun t : ℝ => Real.exp (-c * t ^ 2)) (Set.Ici a) := by
  intro x hx y hy hxy
  have hx0 : 0 ≤ x := ha.trans hx
  have hsq : x ^ 2 ≤ y ^ 2 := by nlinarith
  exact Real.exp_le_exp.2 (by nlinarith)

private theorem summable_exp_neg_mul_sq_nat {c : ℝ} (hc : 0 < c) :
    Summable (fun n : ℕ => Real.exp (-c * (n : ℝ) ^ 2)) :=
  (antitoneOn_exp_neg_mul_sq le_rfl hc).summable_of_integrableOn_Ioi_zero
    (integrableOn_Ioi_exp_neg_mul_sq_at le_rfl hc)
    (fun _ _ => (Real.exp_pos _).le)

private theorem summable_exp_neg_mul_sq_int {c : ℝ} (hc : 0 < c) :
    Summable (fun m : ℤ => Real.exp (-c * (m : ℝ) ^ 2)) := by
  rw [summable_int_iff_summable_nat_and_neg]
  refine ⟨summable_exp_neg_mul_sq_nat hc, ?_⟩
  simpa using summable_exp_neg_mul_sq_nat hc

noncomputable def gaussSum1D (c : ℝ) : ℝ :=
  1 + Real.sqrt (Real.pi / c)

noncomputable def gaussTail1D (c : ℝ) (k : ℕ) : ℝ :=
  2 * Real.exp (-c * ((k + 1 : ℕ) : ℝ) ^ 2) * (1 + 1 / (2 * c * ((k + 1 : ℕ) : ℝ)))

noncomputable def latticeTail1D (b : ℝ) : ℝ :=
  2 * Real.exp (-b) * (1 + 1 / (2 * b))

private theorem gaussTail1D_zero (c : ℝ) : gaussTail1D c 0 = latticeTail1D c := by
  simp [gaussTail1D, latticeTail1D]

private theorem gaussSum1D_nonneg {c : ℝ} (_hc : 0 < c) : 0 ≤ gaussSum1D c := by
  unfold gaussSum1D
  positivity

private theorem gaussTail1D_nonneg {c : ℝ} (hc : 0 < c) (k : ℕ) : 0 ≤ gaussTail1D c k := by
  unfold gaussTail1D
  positivity

private theorem latticeTail1D_nonneg {b : ℝ} (hb : 0 < b) : 0 ≤ latticeTail1D b := by
  unfold latticeTail1D
  positivity

private theorem tsum_pnat_int_eq_tsum_succ (f : ℤ → ℝ) :
    (∑' n : ℕ+, f n) = ∑' n : ℕ, f ((n + 1 : ℕ) : ℤ) := by
  simpa using (Equiv.pnatEquivNat.symm.tsum_eq (fun n : ℕ+ => f n)).symm

private theorem tsum_exp_neg_mul_sq_int_le {c : ℝ} (hc : 0 < c) :
    (∑' m : ℤ, Real.exp (-c * (m : ℝ) ^ 2)) ≤ gaussSum1D c := by
  have hs : Summable (fun m : ℤ => Real.exp (-c * (m : ℝ) ^ 2)) := summable_exp_neg_mul_sq_int hc
  have hev : (fun m : ℤ => Real.exp (-c * (m : ℝ) ^ 2)).Even := fun m => by simp
  rw [tsum_int_eq_zero_add_two_mul_tsum_pnat hev hs, nsmul_eq_mul,
    tsum_pnat_int_eq_tsum_succ (fun m : ℤ => Real.exp (-c * (m : ℝ) ^ 2))]
  have h0 : Real.exp (-c * ((0 : ℤ) : ℝ) ^ 2) = 1 := by simp
  have hle :
      (∑' n : ℕ, Real.exp (-c * (((n + 1 : ℕ) : ℤ) : ℝ) ^ 2)) ≤
        ∫ x in Set.Ioi (0 : ℝ), Real.exp (-c * x ^ 2) := by
    have hanti := antitoneOn_exp_neg_mul_sq le_rfl hc
    have hint := integrableOn_Ioi_exp_neg_mul_sq_at le_rfl hc
    simpa using hanti.tsum_add_one_le_integral hint (fun _ _ => (Real.exp_pos _).le)
  have hgauss : ∫ x in Set.Ioi (0 : ℝ), Real.exp (-c * x ^ 2) = Real.sqrt (Real.pi / c) / 2 :=
    integral_gaussian_Ioi c
  rw [h0]
  unfold gaussSum1D
  linarith [hle, hgauss]

private theorem tsum_exp_neg_mul_sq_tail_le {c : ℝ} (hc : 0 < c) (k : ℕ) :
    (∑' m : ℤ, if (k : ℤ) < |m| then Real.exp (-c * (m : ℝ) ^ 2) else 0) ≤ gaussTail1D c k := by
  let g : ℤ → ℝ := fun m => if (k : ℤ) < |m| then Real.exp (-c * (m : ℝ) ^ 2) else 0
  have hgMaj : ∀ m : ℤ, ‖g m‖ ≤ Real.exp (-c * (m : ℝ) ^ 2) := by
    intro m
    dsimp [g]
    by_cases hm : (k : ℤ) < |m|
    · simp [hm, abs_of_pos (Real.exp_pos _)]
    · simp [hm, (Real.exp_pos _).le]
  have hs : Summable g := Summable.of_norm_bounded (summable_exp_neg_mul_sq_int hc) hgMaj
  have hev : g.Even := fun m => by simp [g]
  have hsplit := tsum_int_eq_zero_add_two_mul_tsum_pnat hev hs
  have hg0 : g 0 = 0 := by simp [g]
  rw [hg0, zero_add, nsmul_eq_mul, tsum_pnat_int_eq_tsum_succ g] at hsplit
  have hshift :
      (∑' n : ℕ, g ((n + 1 : ℕ) : ℤ)) =
        ∑' n : ℕ, Real.exp (-c * ((n + k + 1 : ℕ) : ℝ) ^ 2) := by
    have hsNat : Summable (fun n : ℕ => g ((n + 1 : ℕ) : ℤ)) := by
      have hs0 := (summable_int_iff_summable_nat_and_neg.mp hs).1
      exact (summable_nat_add_iff 1).2 hs0
    have hsplitK := (hsNat.sum_add_tsum_nat_add k).symm
    have hzero : ∑ n ∈ Finset.range k, g ((n + 1 : ℕ) : ℤ) = 0 := by
      refine Finset.sum_eq_zero fun n hn => ?_
      have hnLt : n < k := Finset.mem_range.1 hn
      dsimp [g]
      have hpos : (0 : ℤ) < (n : ℤ) + 1 := by omega
      have hle : |(n : ℤ) + 1| ≤ (k : ℤ) := by
        rw [abs_of_pos hpos]
        omega
      have hnot : ¬(k : ℤ) < |(n : ℤ) + 1| := not_lt.2 hle
      simp [hnot]
    rw [hzero, zero_add] at hsplitK
    rw [hsplitK]
    refine tsum_congr fun n => ?_
    dsimp [g]
    have hpos : (0 : ℤ) < (n : ℤ) + (k : ℤ) + 1 := by omega
    have hgt : (k : ℤ) < |(n : ℤ) + (k : ℤ) + 1| := by
      rw [abs_of_pos hpos]
      omega
    push_cast
    simp [hgt]
  have htailNat :
      (∑' n : ℕ, Real.exp (-c * ((n + k + 1 : ℕ) : ℝ) ^ 2)) ≤
        Real.exp (-c * ((k + 1 : ℕ) : ℝ) ^ 2) * (1 + 1 / (2 * c * ((k + 1 : ℕ) : ℝ))) := by
    have hsTail : Summable (fun n : ℕ => Real.exp (-c * ((n + k + 1 : ℕ) : ℝ) ^ 2)) := by
      have hs0 := summable_exp_neg_mul_sq_nat hc
      simpa [Nat.add_assoc] using (summable_nat_add_iff (k + 1)).2 hs0
    have h0 := hsTail.tsum_eq_zero_add
    have h0' :
        (∑' n : ℕ, Real.exp (-c * ((n + k + 1 : ℕ) : ℝ) ^ 2)) =
          Real.exp (-c * ((k + 1 : ℕ) : ℝ) ^ 2) +
            ∑' n : ℕ, Real.exp (-c * ((n + (k + 1) + 1 : ℕ) : ℝ) ^ 2) := by
      rw [h0]
      congr 1
      · simp
      · refine tsum_congr fun n => ?_
        congr 2
        push_cast
        ring
    rw [h0']
    have hInt :
        (∑' n : ℕ, Real.exp (-c * ((n + (k + 1) + 1 : ℕ) : ℝ) ^ 2)) ≤
          ∫ x in Set.Ioi ((k + 1 : ℕ) : ℝ), Real.exp (-c * x ^ 2) := by
      have hkpos : (0 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) := by positivity
      exact (antitoneOn_exp_neg_mul_sq hkpos hc).tsum_comp_add_le_integral (k + 1)
        (integrableOn_Ioi_exp_neg_mul_sq_at hkpos hc) (fun _ _ => (Real.exp_pos _).le)
    have hkPos : (0 : ℝ) < ((k + 1 : ℕ) : ℝ) := by positivity
    have hIntBd := integral_Ioi_exp_neg_mul_sq_le hkPos hc
    have hle := hInt.trans hIntBd
    linarith [hle, show Real.exp (-c * ((k + 1 : ℕ) : ℝ) ^ 2) +
        Real.exp (-c * ((k + 1 : ℕ) : ℝ) ^ 2) / (2 * c * ((k + 1 : ℕ) : ℝ)) =
      Real.exp (-c * ((k + 1 : ℕ) : ℝ) ^ 2) * (1 + 1 / (2 * c * ((k + 1 : ℕ) : ℝ))) by
        field_simp [hc.ne', hkPos.ne']]
  change (∑' m : ℤ, g m) ≤ gaussTail1D c k
  rw [hsplit, hshift]
  unfold gaussTail1D
  linarith

private theorem tsum_exp_neg_mul_sq_int_le_lattice {b : ℝ} (hb : 0 < b) :
    (∑' m : ℤ, Real.exp (-b * (m : ℝ) ^ 2)) ≤ 1 + latticeTail1D b := by
  have hs := summable_exp_neg_mul_sq_int hb
  have hdecomp :
      (fun m : ℤ => Real.exp (-b * (m : ℝ) ^ 2)) =
        (fun m : ℤ => (if m = 0 then (1 : ℝ) else 0) +
          if ((0 : ℕ) : ℤ) < |m| then Real.exp (-b * (m : ℝ) ^ 2) else 0) := by
    ext m
    rcases eq_or_ne m 0 with rfl | hm
    · simp
    · have hpos : ((0 : ℕ) : ℤ) < |m| := by simpa using abs_pos.2 hm
      simp [hm]
  have hs0 : Summable (fun m : ℤ => if m = (0 : ℤ) then (1 : ℝ) else 0) :=
    summable_of_ne_finset_zero (s := {(0 : ℤ)}) fun m hm => by
      simp only [Finset.mem_singleton] at hm
      simp [hm]
  have hsTail : Summable (fun m : ℤ => if ((0 : ℕ) : ℤ) < |m| then Real.exp (-b * (m : ℝ) ^ 2) else 0) := by
    refine Summable.of_norm_bounded hs fun m => ?_
    rw [Real.norm_eq_abs]
    split_ifs
    · exact (abs_of_pos (Real.exp_pos _)).le
    · simp [(Real.exp_pos _).le]
  have htsum0 : (∑' m : ℤ, if m = (0 : ℤ) then (1 : ℝ) else 0) = 1 := by
    rw [tsum_eq_single (0 : ℤ)]
    · simp
    · intro m hm; simp [hm]
  rw [hdecomp, hs0.tsum_add hsTail, htsum0]
  have hle := tsum_exp_neg_mul_sq_tail_le hb 0
  rw [gaussTail1D_zero] at hle
  linarith

private theorem summable_prod3_fun {fx fy fz : ℤ → ℝ}
    (hx : Summable fx) (hy : Summable fy) (hz : Summable fz)
    (hx0 : ∀ m, 0 ≤ fx m) (hy0 : ∀ m, 0 ≤ fy m) (hz0 : ∀ m, 0 ≤ fz m) :
    Summable (fun m : ℤ × ℤ × ℤ => fx m.1 * (fy m.2.1 * fz m.2.2)) := by
  have hyz : Summable (fun p : ℤ × ℤ => fy p.1 * fz p.2) :=
    hy.mul_of_nonneg hz hy0 hz0
  exact hx.mul_of_nonneg hyz hx0 (fun p => mul_nonneg (hy0 p.1) (hz0 p.2))

private theorem tsum_prod3_fun {fx fy fz : ℤ → ℝ}
    (hx : Summable fx) (hy : Summable fy) (hz : Summable fz)
    (hx0 : ∀ m, 0 ≤ fx m) (hy0 : ∀ m, 0 ≤ fy m) (hz0 : ∀ m, 0 ≤ fz m) :
    (∑' m : ℤ × ℤ × ℤ, fx m.1 * (fy m.2.1 * fz m.2.2)) =
      (∑' mx : ℤ, fx mx) * (∑' my : ℤ, fy my) * (∑' mz : ℤ, fz mz) := by
  have hyz : Summable (fun p : ℤ × ℤ => fy p.1 * fz p.2) :=
    hy.mul_of_nonneg hz hy0 hz0
  have hxyz := summable_prod3_fun hx hy hz hx0 hy0 hz0
  rw [hxyz.tsum_prod]
  have hinner : (∑' p : ℤ × ℤ, fy p.1 * fz p.2) = (∑' my : ℤ, fy my) * (∑' mz : ℤ, fz mz) := by
    rw [hyz.tsum_prod]
    simp_rw [tsum_mul_left]
    exact tsum_mul_right
  have houter :
      (∑' mx : ℤ, ∑' p : ℤ × ℤ, fx mx * (fy p.1 * fz p.2)) =
        (∑' mx : ℤ, fx mx) * (∑' p : ℤ × ℤ, fy p.1 * fz p.2) := by
    simp_rw [tsum_mul_left]
    exact tsum_mul_right
  rw [houter, hinner, mul_assoc]

/-! ### 3. Real-Space Ewald Truncation Bounds -/

noncomputable def qAbsSum {N : ℕ} (q : Fin N → ℝ) : ℝ :=
  ∑ i : Fin N, |q i|

noncomputable def qSqSum {N : ℕ} (q : Fin N → ℝ) : ℝ :=
  ∑ i : Fin N, q i ^ 2

theorem qAbsSum_nonneg {N : ℕ} (q : Fin N → ℝ) : 0 ≤ qAbsSum q :=
  Finset.sum_nonneg fun _ _ => abs_nonneg _

theorem qSqSum_nonneg {N : ℕ} (q : Fin N → ℝ) : 0 ≤ qSqSum q :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem qSqSum_le_qAbsSum_sq {N : ℕ} (q : Fin N → ℝ) : qSqSum q ≤ (qAbsSum q) ^ 2 := by
  unfold qSqSum qAbsSum
  rw [sq, Finset.sum_mul]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [Finset.mul_sum]
  have hmem : i ∈ (Finset.univ : Finset (Fin N)) := Finset.mem_univ i
  have hsingle : q i ^ 2 ≤ |q i| * |q i| := by rw [← sq, sq_abs]
  exact hsingle.trans (Finset.single_le_sum (f := fun j => |q i| * |q j|)
    (fun j _ => mul_nonneg (abs_nonneg _) (abs_nonneg _)) hmem)

private theorem sum_offDiag_abs_mul {N : ℕ} (q : Fin N → ℝ) :
    (∑ i : Fin N, ∑ j : Fin N, if i = j then (0 : ℝ) else |q i * q j|) =
      qAbsSum q ^ 2 - qSqSum q := by
  have hsplit : ∀ i : Fin N,
      (∑ j : Fin N, if i = j then (0 : ℝ) else |q i * q j|) =
        |q i| * qAbsSum q - q i ^ 2 := by
    intro i
    have htot : (∑ j : Fin N, |q i * q j|) = |q i| * qAbsSum q := by
      unfold qAbsSum
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => abs_mul _ _
    have hsum :
        (∑ j : Fin N, |q i * q j|) =
          |q i * q i| + ∑ j : Fin N, if i = j then (0 : ℝ) else |q i * q j| := by
      have hite :
          (fun j : Fin N => |q i * q j|) =
            fun j : Fin N => (if i = j then |q i * q i| else 0) +
              (if i = j then 0 else |q i * q j|) := by
        ext j
        split_ifs with h
        · subst h; simp
        · simp
      have hcongr := congr_arg (Finset.sum (Finset.univ : Finset (Fin N))) hite
      rw [Finset.sum_add_distrib] at hcongr
      have hdiag : (∑ j : Fin N, if i = j then |q i * q i| else 0) = |q i * q i| := by
        simp [Finset.sum_ite_eq]
      linarith
    have hii : |q i * q i| = q i ^ 2 := by rw [← sq, abs_sq]
    linarith [htot, hsum, hii]
  simp_rw [hsplit]
  rw [Finset.sum_sub_distrib, ← Finset.sum_mul]
  unfold qAbsSum qSqSum
  ring

noncomputable def ewaldRealTailPairEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : ℝ :=
  if i = j || isException p i j then
    0
  else
    let d := PBC.minImage p.box (r i) (r j)
    let dist := Vec3.norm d
    if p.rc ≤ dist then ewaldRealScalar p.ke p.alpha (p.charges i * p.charges j) dist else 0

noncomputable def ewaldRealTailEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ewaldRealTailPairEnergy p r i j

noncomputable def realM0Bound (ke alpha rc q1 q2 : ℝ) : ℝ :=
  ke * ((q1 ^ 2 - q2) / 2) * (Real.exp (-((alpha * rc) ^ 2)) / (Real.sqrt Real.pi * alpha * rc ^ 2))

theorem realM0Bound_nonneg {ke alpha rc q1 q2 : ℝ}
    (hke : 0 ≤ ke) (halpha : 0 < alpha) (hrc : 0 < rc) (hq : q2 ≤ q1 ^ 2) :
    0 ≤ realM0Bound ke alpha rc q1 q2 := by
  unfold realM0Bound
  have hqdiff : 0 ≤ (q1 ^ 2 - q2) / 2 := by linarith
  positivity

/-- **S2B-06**: Analytic upper bound on omitted minimum-image (`m = 0`) real-space Ewald energy. -/
theorem ewaldRealTailEnergy_bound {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hke : 0 ≤ p.ke) (halpha : 0 < p.alpha) (hrc : 0 < p.rc) :
    |ewaldRealTailEnergy p r| ≤
      realM0Bound p.ke p.alpha p.rc (qAbsSum p.charges) (qSqSum p.charges) := by
  let tailScalar := Real.exp (-((p.alpha * p.rc) ^ 2)) / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)
  have htailScalarNN : 0 ≤ tailScalar := by dsimp [tailScalar]; positivity
  have hPair : ∀ i j : Fin N,
      |ewaldRealTailPairEnergy p r i j| ≤
        (if i = j then (0 : ℝ) else p.ke * |p.charges i * p.charges j| * tailScalar) := by
    intro i j
    unfold ewaldRealTailPairEnergy
    by_cases hij : i = j
    · simp [hij]
    · by_cases hexc : isException p i j = true
      · simp [hij, hexc]
        exact mul_nonneg (mul_nonneg hke (mul_nonneg (abs_nonneg _) (abs_nonneg _))) htailScalarNN
      · have hcond : (i = j || isException p i j) = false := by simp [hij, hexc]
        rw [ite_eq_right (by simp [hcond]), ite_eq_right hij]
        by_cases hdist : p.rc ≤ Vec3.norm (PBC.minImage p.box (r i) (r j))
        · rw [ite_eq_left hdist]
          unfold ewaldRealScalar
          have hdistPos : 0 < Vec3.norm (PBC.minImage p.box (r i) (r j)) := hrc.trans_le hdist
          have herfcPos : 0 < erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j))) :=
            erfcReal_pos _
          rw [abs_div, abs_mul, abs_mul, abs_of_nonneg hke, abs_of_pos hdistPos, abs_of_pos herfcPos]
          have herfcLe :
              erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j))) ≤
                erfcReal (p.alpha * p.rc) :=
            erfcReal_antitone (mul_le_mul_of_nonneg_left hdist halpha.le)
          have hmills :
              erfcReal (p.alpha * p.rc) ≤
                Real.exp (-((p.alpha * p.rc) ^ 2)) / (Real.sqrt Real.pi * (p.alpha * p.rc)) :=
            erfcReal_le_mills (mul_pos halpha hrc)
          have hinvLe :
              1 / Vec3.norm (PBC.minImage p.box (r i) (r j)) ≤ 1 / p.rc :=
            one_div_le_one_div_of_le hrc hdist
          have hcomb :
              erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j))) /
                  Vec3.norm (PBC.minImage p.box (r i) (r j)) ≤ tailScalar := by
            calc
              erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j))) /
                  Vec3.norm (PBC.minImage p.box (r i) (r j))
                = erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j))) *
                    (1 / Vec3.norm (PBC.minImage p.box (r i) (r j))) := by ring
              _ ≤ erfcReal (p.alpha * p.rc) * (1 / p.rc) :=
                  mul_le_mul herfcLe hinvLe (by positivity) (erfcReal_pos _).le
              _ ≤ (Real.exp (-((p.alpha * p.rc) ^ 2)) / (Real.sqrt Real.pi * (p.alpha * p.rc))) *
                    (1 / p.rc) :=
                  mul_le_mul_of_nonneg_right hmills (by positivity)
              _ = tailScalar := by
                  dsimp [tailScalar]
                  have hpi : Real.sqrt Real.pi ≠ 0 := (Real.sqrt_pos.2 Real.pi_pos).ne'
                  field_simp [hpi, halpha.ne', hrc.ne']
          have hmul :
              p.ke * |p.charges i * p.charges j| *
                  erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j))) /
                  Vec3.norm (PBC.minImage p.box (r i) (r j)) =
                p.ke * |p.charges i * p.charges j| *
                  (erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j))) /
                    Vec3.norm (PBC.minImage p.box (r i) (r j))) := by ring
          rw [hmul]
          exact mul_le_mul_of_nonneg_left hcomb (mul_nonneg hke (abs_nonneg _))
        · rw [ite_eq_right hdist, abs_zero]
          exact mul_nonneg (mul_nonneg hke (abs_nonneg _)) htailScalarNN
  unfold ewaldRealTailEnergy
  rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
  have hsum :
      |∑ i : Fin N, ∑ j : Fin N, ewaldRealTailPairEnergy p r i j| ≤
        ∑ i : Fin N, ∑ j : Fin N,
          if i = j then (0 : ℝ) else p.ke * |p.charges i * p.charges j| * tailScalar := by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
    refine Finset.sum_le_sum fun i _ => ?_
    exact (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => hPair i j)
  have hfactor :
      (∑ i : Fin N, ∑ j : Fin N,
          if i = j then (0 : ℝ) else p.ke * |p.charges i * p.charges j| * tailScalar) =
        p.ke * tailScalar * (qAbsSum p.charges ^ 2 - qSqSum p.charges) := by
    have hterm : ∀ i j : Fin N,
        (if i = j then (0 : ℝ) else p.ke * |p.charges i * p.charges j| * tailScalar) =
          (p.ke * tailScalar) * (if i = j then 0 else |p.charges i * p.charges j|) := by
      intro i j
      split_ifs <;> ring
    simp_rw [hterm, ← Finset.mul_sum]
    rw [sum_offDiag_abs_mul]
  calc
    (1 / 2 : ℝ) * |∑ i : Fin N, ∑ j : Fin N, ewaldRealTailPairEnergy p r i j|
      ≤ (1 / 2 : ℝ) * (p.ke * tailScalar * (qAbsSum p.charges ^ 2 - qSqSum p.charges)) :=
        mul_le_mul_of_nonneg_left (hsum.trans_eq hfactor) (by positivity)
    _ = realM0Bound p.ke p.alpha p.rc (qAbsSum p.charges) (qSqSum p.charges) := by
        unfold realM0Bound
        dsimp [tailScalar]
        ring

noncomputable def latticeShiftVec (box : PBC.Box ℝ) (m : ℤ × ℤ × ℤ) : Vec3 ℝ :=
  ⟨(m.1 : ℝ) * box.lx, (m.2.1 : ℝ) * box.ly, (m.2.2 : ℝ) * box.lz⟩

noncomputable def ewaldRealLatticeImageTerm {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) (m : ℤ × ℤ × ℤ) : ℝ :=
  if m = (0, 0, 0) then
    0
  else
    ewaldRealScalar p.ke p.alpha (p.charges i * p.charges j)
      (Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m))

noncomputable def ewaldRealLatticeTailEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  ewaldRealTailEnergy p r +
    (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m

noncomputable def ewaldRealInfiniteEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  ewaldRealEnergy p r + ewaldRealLatticeTailEnergy p r

noncomputable def realFullBound (box : PBC.Box ℝ) (ke alpha rc q1 q2 : ℝ) : ℝ :=
  let bx := (alpha * box.lx / 2) ^ 2
  let by_ := (alpha * box.ly / 2) ^ 2
  let bz := (alpha * box.lz / 2) ^ 2
  realM0Bound ke alpha rc q1 q2 +
    ke * (q1 ^ 2 / 2) *
      (((1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) - 1) /
        (Real.sqrt Real.pi * alpha * rc ^ 2))

private theorem minImage_add_shift_axis_lb {d L : ℝ} {m : ℤ}
    (hd : |d| ≤ L / 2) (hL : 0 < L) :
    ((m : ℝ) * L / 2) ^ 2 ≤ (d + (m : ℝ) * L) ^ 2 := by
  rcases eq_or_ne m 0 with rfl | hm
  · simp [sq_nonneg d]
  · have hmabs : (1 : ℝ) ≤ |(m : ℝ)| := by
      have : (1 : ℤ) ≤ |m| := Int.one_le_abs hm
      exact_mod_cast this
    have htri : |d + (m : ℝ) * L| ≥ |(m : ℝ)| * L - |d| := by
      have h1 := abs_sub_abs_le_abs_sub ((m : ℝ) * L) (-d)
      rw [sub_neg_eq_add, add_comm ((m : ℝ) * L) d, abs_neg, abs_mul, abs_of_pos hL] at h1
      exact h1
    have hmL : L / 2 ≤ |(m : ℝ)| * L / 2 := by
      have : 0 ≤ L / 2 := by positivity
      nlinarith
    have hhalf : |(m : ℝ)| * L / 2 ≤ |d + (m : ℝ) * L| := by linarith
    have hsq : (|(m : ℝ)| * L / 2) ^ 2 ≤ |d + (m : ℝ) * L| ^ 2 :=
      sq_le_sq' (by linarith [mul_nonneg (abs_nonneg (m : ℝ)) hL.le]) hhalf
    simpa [sq_abs, mul_pow, div_pow] using hsq

private theorem minImage_add_shift_norm_ge_rc {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hbox : p.box.pos) (hrcx : p.rc ≤ p.box.lx / 2) (hrcy : p.rc ≤ p.box.ly / 2)
    (hrcz : p.rc ≤ p.box.lz / 2) (hrc : 0 < p.rc)
    (i j : Fin N) {m : ℤ × ℤ × ℤ} (hm : m ≠ (0, 0, 0)) :
    p.rc ≤ Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) := by
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hbd := PBC.minImage_bounded p.box hbox (r i) (r j)
  have hax := minImage_add_shift_axis_lb hbd.1 hxL (m := m.1)
  have hay := minImage_add_shift_axis_lb hbd.2.1 hyL (m := m.2.1)
  have haz := minImage_add_shift_axis_lb hbd.2.2 hzL (m := m.2.2)
  have hnormSq :
      ((m.1 : ℝ) * p.box.lx / 2) ^ 2 + ((m.2.1 : ℝ) * p.box.ly / 2) ^ 2 +
          ((m.2.2 : ℝ) * p.box.lz / 2) ^ 2 ≤
        Vec3.normSq (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) := by
    unfold Vec3.normSq Vec3.dot latticeShiftVec
    dsimp
    linarith
  have hrcSq :
      p.rc ^ 2 ≤
        ((m.1 : ℝ) * p.box.lx / 2) ^ 2 + ((m.2.1 : ℝ) * p.box.ly / 2) ^ 2 +
          ((m.2.2 : ℝ) * p.box.lz / 2) ^ 2 := by
    have hnz : m.1 ≠ 0 ∨ m.2.1 ≠ 0 ∨ m.2.2 ≠ 0 := by
      by_contra h
      push Not at h
      apply hm
      ext <;> simp [h]
    rcases hnz with h1 | h2 | h3
    · have h1' : (1 : ℝ) ≤ |(m.1 : ℝ)| := by exact_mod_cast Int.one_le_abs h1
      have hm1 : (p.box.lx / 2) ^ 2 ≤ ((m.1 : ℝ) * p.box.lx / 2) ^ 2 := by
        have hnonneg : 0 ≤ p.box.lx / 2 := by positivity
        have hlin : p.box.lx / 2 ≤ |(m.1 : ℝ)| * (p.box.lx / 2) := by
          simpa using mul_le_mul_of_nonneg_right h1' hnonneg
        have hsq := sq_le_sq' (by linarith) hlin
        simpa [sq_abs, mul_pow, div_pow, mul_div_assoc] using hsq
      have hrc1 : p.rc ^ 2 ≤ (p.box.lx / 2) ^ 2 := sq_le_sq' (by linarith) hrcx
      nlinarith [sq_nonneg ((m.2.1 : ℝ) * p.box.ly / 2), sq_nonneg ((m.2.2 : ℝ) * p.box.lz / 2)]
    · have h2' : (1 : ℝ) ≤ |(m.2.1 : ℝ)| := by exact_mod_cast Int.one_le_abs h2
      have hm2 : (p.box.ly / 2) ^ 2 ≤ ((m.2.1 : ℝ) * p.box.ly / 2) ^ 2 := by
        have hnonneg : 0 ≤ p.box.ly / 2 := by positivity
        have hlin : p.box.ly / 2 ≤ |(m.2.1 : ℝ)| * (p.box.ly / 2) := by
          simpa using mul_le_mul_of_nonneg_right h2' hnonneg
        have hsq := sq_le_sq' (by linarith) hlin
        simpa [sq_abs, mul_pow, div_pow, mul_div_assoc] using hsq
      have hrc2 : p.rc ^ 2 ≤ (p.box.ly / 2) ^ 2 := sq_le_sq' (by linarith) hrcy
      nlinarith [sq_nonneg ((m.1 : ℝ) * p.box.lx / 2), sq_nonneg ((m.2.2 : ℝ) * p.box.lz / 2)]
    · have h3' : (1 : ℝ) ≤ |(m.2.2 : ℝ)| := by exact_mod_cast Int.one_le_abs h3
      have hm3 : (p.box.lz / 2) ^ 2 ≤ ((m.2.2 : ℝ) * p.box.lz / 2) ^ 2 := by
        have hnonneg : 0 ≤ p.box.lz / 2 := by positivity
        have hlin : p.box.lz / 2 ≤ |(m.2.2 : ℝ)| * (p.box.lz / 2) := by
          simpa using mul_le_mul_of_nonneg_right h3' hnonneg
        have hsq := sq_le_sq' (by linarith) hlin
        simpa [sq_abs, mul_pow, div_pow, mul_div_assoc] using hsq
      have hrc3 : p.rc ^ 2 ≤ (p.box.lz / 2) ^ 2 := sq_le_sq' (by linarith) hrcz
      nlinarith [sq_nonneg ((m.1 : ℝ) * p.box.lx / 2), sq_nonneg ((m.2.1 : ℝ) * p.box.ly / 2)]
  have hleSq : p.rc ^ 2 ≤ Vec3.normSq (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) :=
    hrcSq.trans hnormSq
  unfold Vec3.norm
  exact Real.le_sqrt_of_sq_le hleSq

/-- **S2B-07**: Full infinite periodic `ℤ³` lattice tail bound on real-space Ewald energy. -/
theorem ewaldRealLatticeTail_bound {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hbox : p.box.pos) (hke : 0 ≤ p.ke) (halpha : 0 < p.alpha) (hrc : 0 < p.rc)
    (hrcx : p.rc ≤ p.box.lx / 2) (hrcy : p.rc ≤ p.box.ly / 2) (hrcz : p.rc ≤ p.box.lz / 2) :
    |ewaldRealInfiniteEnergy p r - ewaldRealEnergy p r| ≤
      realFullBound p.box p.ke p.alpha p.rc (qAbsSum p.charges) (qSqSum p.charges) := by
  have heq : ewaldRealInfiniteEnergy p r - ewaldRealEnergy p r = ewaldRealLatticeTailEnergy p r := by
    unfold ewaldRealInfiniteEnergy
    ring
  rw [heq]
  have ⟨hxL, hyL, hzL⟩ := hbox
  let bx := (p.alpha * p.box.lx / 2) ^ 2
  let by_ := (p.alpha * p.box.ly / 2) ^ 2
  let bz := (p.alpha * p.box.lz / 2) ^ 2
  have hbx : 0 < bx := by positivity
  have hby : 0 < by_ := by positivity
  have hbz : 0 < bz := by positivity
  let gauss3 : ℤ × ℤ × ℤ → ℝ := fun m =>
    Real.exp (-bx * (m.1 : ℝ) ^ 2) *
      (Real.exp (-by_ * (m.2.1 : ℝ) ^ 2) * Real.exp (-bz * (m.2.2 : ℝ) ^ 2))
  let gauss3Nz : ℤ × ℤ × ℤ → ℝ := fun m => if m = (0, 0, 0) then 0 else gauss3 m
  have hsG3 : Summable gauss3 :=
    summable_prod3_fun (summable_exp_neg_mul_sq_int hbx) (summable_exp_neg_mul_sq_int hby)
      (summable_exp_neg_mul_sq_int hbz)
      (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
  have hsG3Nz : Summable gauss3Nz := by
    refine Summable.of_norm_bounded hsG3 fun m => ?_
    dsimp [gauss3Nz]
    by_cases hm : m = (0, 0, 0)
    · simp [hm]
      dsimp [gauss3]
      positivity
    · simp [hm, abs_of_nonneg (by positivity : 0 ≤ gauss3 m)]
  have hdenPos : 0 < Real.sqrt Real.pi * p.alpha * p.rc ^ 2 := by positivity
  have hTermBd : ∀ (i j : Fin N) (m : ℤ × ℤ × ℤ),
      ‖ewaldRealLatticeImageTerm p r i j m‖ ≤
        (p.ke * |p.charges i * p.charges j| / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) *
          gauss3Nz m := by
    intro i j m
    unfold ewaldRealLatticeImageTerm
    dsimp [gauss3Nz]
    by_cases hm : m = (0, 0, 0)
    · simp [hm]
    · simp only [hm, ite_false]
      have hbd := PBC.minImage_bounded p.box hbox (r i) (r j)
      have hdistGe : p.rc ≤ Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) :=
        minImage_add_shift_norm_ge_rc p r hbox hrcx hrcy hrcz hrc i j hm
      have hdistPos : 0 < Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) :=
        hrc.trans_le hdistGe
      have hax := minImage_add_shift_axis_lb hbd.1 hxL (m := m.1)
      have hay := minImage_add_shift_axis_lb hbd.2.1 hyL (m := m.2.1)
      have haz := minImage_add_shift_axis_lb hbd.2.2 hzL (m := m.2.2)
      have hnormSq :
          ((m.1 : ℝ) * p.box.lx / 2) ^ 2 + ((m.2.1 : ℝ) * p.box.ly / 2) ^ 2 +
              ((m.2.2 : ℝ) * p.box.lz / 2) ^ 2 ≤
            Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) ^ 2 := by
        rw [← Vec3.norm_eq_norm, ← Vec3.normSq_eq_norm_sq]
        unfold Vec3.normSq Vec3.dot latticeShiftVec
        dsimp
        linarith
      have hexpLe :
          Real.exp (-((p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) ^ 2)) ≤
            gauss3 m := by
        dsimp [gauss3]
        rw [← Real.exp_add, ← Real.exp_add]
        apply Real.exp_le_exp.2
        have halSq :
            bx * (m.1 : ℝ) ^ 2 + by_ * (m.2.1 : ℝ) ^ 2 + bz * (m.2.2 : ℝ) ^ 2 =
              p.alpha ^ 2 *
                (((m.1 : ℝ) * p.box.lx / 2) ^ 2 + ((m.2.1 : ℝ) * p.box.ly / 2) ^ 2 +
                  ((m.2.2 : ℝ) * p.box.lz / 2) ^ 2) := by
          dsimp [bx, by_, bz]
          ring
        have hrhs :
            (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) ^ 2 =
              p.alpha ^ 2 * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) ^ 2 := by
          ring
        rw [hrhs]
        nlinarith [sq_nonneg p.alpha]
      unfold ewaldRealScalar
      rw [abs_div, abs_mul, abs_mul, abs_of_nonneg hke, abs_of_pos hdistPos,
        abs_of_pos (erfcReal_pos _)]
      have hmills := erfcReal_le_mills (mul_pos halpha hdistPos)
      have hrc2 : p.rc ^ 2 ≤ Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) ^ 2 :=
        sq_le_sq' (by linarith) hdistGe
      have hcore :
          erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) /
              Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) ≤
            gauss3 m / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) := by
        calc
          erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) /
              Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)
            ≤ (Real.exp (-((p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) ^ 2)) /
                (Real.sqrt Real.pi * (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)))) /
                Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) :=
              div_le_div_of_nonneg_right hmills hdistPos.le
          _ = Real.exp (-((p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) ^ 2)) /
                (Real.sqrt Real.pi * p.alpha *
                  Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m) ^ 2) := by
              field_simp [hdistPos.ne']
          _ ≤ gauss3 m / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) :=
              div_le_div₀ (by positivity) hexpLe hdenPos (by gcongr)
      calc
        p.ke * |p.charges i * p.charges j| *
            erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) /
            Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)
          = p.ke * |p.charges i * p.charges j| *
              (erfcReal (p.alpha * Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) /
                Vec3.norm (PBC.minImage p.box (r i) (r j) + latticeShiftVec p.box m)) := by ring
        _ ≤ p.ke * |p.charges i * p.charges j| * (gauss3 m / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) :=
            mul_le_mul_of_nonneg_left hcore (mul_nonneg hke (abs_nonneg _))
        _ = (p.ke * |p.charges i * p.charges j| / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) * gauss3 m := by ring
  have hPairTsum : ∀ i j : Fin N,
      |∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m| ≤
        (p.ke * |p.charges i * p.charges j| / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) *
          ∑' m : ℤ × ℤ × ℤ, gauss3Nz m := by
    intro i j
    let c := p.ke * |p.charges i * p.charges j| / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)
    have hsTerm : Summable (fun m => ewaldRealLatticeImageTerm p r i j m) :=
      Summable.of_norm_bounded (hsG3Nz.mul_left c) (hTermBd i j)
    have hnorm := norm_tsum_le_tsum_norm hsTerm.norm
    have htsumLe :
        (∑' m, ‖ewaldRealLatticeImageTerm p r i j m‖) ≤ ∑' m, c * gauss3Nz m :=
      hsTerm.norm.tsum_le_tsum (hTermBd i j) (hsG3Nz.mul_left c)
    rw [Real.norm_eq_abs] at hnorm
    exact hnorm.trans (htsumLe.trans_eq tsum_mul_left)
  have hG3NzEq :
      (∑' m : ℤ × ℤ × ℤ, gauss3Nz m) =
        (∑' m : ℤ × ℤ × ℤ, gauss3 m) - 1 := by
    have hdecomp : gauss3 = fun m => (if m = (0, 0, 0) then (1 : ℝ) else 0) + gauss3Nz m := by
      ext m
      dsimp [gauss3Nz]
      rcases eq_or_ne m (0, 0, 0) with rfl | hm
      · simp [gauss3]
      · simp [hm]
    have hs0 : Summable (fun m : ℤ × ℤ × ℤ => if m = (0, 0, 0) then (1 : ℝ) else 0) :=
      summable_of_ne_finset_zero (s := {((0 : ℤ), (0 : ℤ), (0 : ℤ))}) fun m hm => by
        simp only [Finset.mem_singleton] at hm
        simp [hm]
    have htsum0 : (∑' m : ℤ × ℤ × ℤ, if m = (0, 0, 0) then (1 : ℝ) else 0) = 1 := by
      rw [tsum_eq_single ((0 : ℤ), (0 : ℤ), (0 : ℤ))]
      · simp
      · intro m hm; simp [hm]
    have hsum := hs0.tsum_add hsG3Nz
    rw [← hdecomp, htsum0] at hsum
    linarith
  have hG3NzBd :
      (∑' m : ℤ × ℤ × ℤ, gauss3Nz m) ≤
        (1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) - 1 := by
    rw [hG3NzEq, tsum_prod3_fun (summable_exp_neg_mul_sq_int hbx) (summable_exp_neg_mul_sq_int hby)
      (summable_exp_neg_mul_sq_int hbz)
      (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)]
    have h1 := tsum_exp_neg_mul_sq_int_le_lattice hbx
    have h2 := tsum_exp_neg_mul_sq_int_le_lattice hby
    have h3 := tsum_exp_neg_mul_sq_int_le_lattice hbz
    have hnn1 : 0 ≤ ∑' mx : ℤ, Real.exp (-bx * (mx : ℝ) ^ 2) := tsum_nonneg fun _ => (Real.exp_pos _).le
    have hnn2 : 0 ≤ ∑' my : ℤ, Real.exp (-by_ * (my : ℝ) ^ 2) := tsum_nonneg fun _ => (Real.exp_pos _).le
    have hnn3 : 0 ≤ ∑' mz : ℤ, Real.exp (-bz * (mz : ℝ) ^ 2) := tsum_nonneg fun _ => (Real.exp_pos _).le
    have h1pos : 0 ≤ 1 + latticeTail1D bx := by linarith [latticeTail1D_nonneg hbx]
    have h2pos : 0 ≤ 1 + latticeTail1D by_ := by linarith [latticeTail1D_nonneg hby]
    have hmul :
        (∑' mx : ℤ, Real.exp (-bx * (mx : ℝ) ^ 2)) *
          (∑' my : ℤ, Real.exp (-by_ * (my : ℝ) ^ 2)) *
          (∑' mz : ℤ, Real.exp (-bz * (mz : ℝ) ^ 2)) ≤
        (1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) := by
      gcongr
    linarith
  have hqsum :
      (∑ i : Fin N, ∑ j : Fin N, |p.charges i * p.charges j|) = qAbsSum p.charges ^ 2 := by
    unfold qAbsSum
    rw [sq, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => abs_mul _ _
  have hImageAbs :
      |(1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m| ≤
        p.ke * (qAbsSum p.charges ^ 2 / 2) *
          (((1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) - 1) /
            (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) := by
    rw [abs_mul, abs_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    have hsum1 :
        |∑ i : Fin N, ∑ j : Fin N, ∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m| ≤
          (p.ke / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) * ∑' m : ℤ × ℤ × ℤ, gauss3Nz m) *
            qAbsSum p.charges ^ 2 := by
      calc
        |∑ i : Fin N, ∑ j : Fin N, ∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m|
          ≤ ∑ i : Fin N, ∑ j : Fin N, |∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m| :=
            (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => Finset.abs_sum_le_sum_abs _ _)
        _ ≤ ∑ i : Fin N, ∑ j : Fin N,
              (p.ke * |p.charges i * p.charges j| / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) *
                ∑' m : ℤ × ℤ × ℤ, gauss3Nz m :=
            Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ => hPairTsum i j
        _ = (p.ke / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) * ∑' m : ℤ × ℤ × ℤ, gauss3Nz m) *
              ∑ i : Fin N, ∑ j : Fin N, |p.charges i * p.charges j| := by
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun i _ => ?_
            rw [Finset.mul_sum]
            refine Finset.sum_congr rfl fun j _ => by ring
        _ = (p.ke / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) * ∑' m : ℤ × ℤ × ℤ, gauss3Nz m) *
              qAbsSum p.charges ^ 2 := by rw [hqsum]
    have hsum2 :
        (p.ke / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) * ∑' m : ℤ × ℤ × ℤ, gauss3Nz m) *
            qAbsSum p.charges ^ 2 ≤
          (p.ke / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) *
            ((1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) - 1)) *
            qAbsSum p.charges ^ 2 := by
      have hk : 0 ≤ p.ke / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) := by positivity
      gcongr
    calc
      (1 / 2 : ℝ) * |∑ i : Fin N, ∑ j : Fin N, ∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m|
        ≤ (1 / 2 : ℝ) *
            ((p.ke / (Real.sqrt Real.pi * p.alpha * p.rc ^ 2) *
              ((1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) - 1)) *
              qAbsSum p.charges ^ 2) :=
          mul_le_mul_of_nonneg_left (hsum1.trans hsum2) (by positivity)
      _ = p.ke * (qAbsSum p.charges ^ 2 / 2) *
            (((1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) - 1) /
              (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) := by ring
  unfold ewaldRealLatticeTailEnergy realFullBound
  dsimp only
  calc
    |ewaldRealTailEnergy p r +
        (1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m|
      ≤ |ewaldRealTailEnergy p r| +
          |(1 / 2 : ℝ) * ∑ i : Fin N, ∑ j : Fin N, ∑' m : ℤ × ℤ × ℤ, ewaldRealLatticeImageTerm p r i j m| :=
        abs_add_le _ _
    _ ≤ realM0Bound p.ke p.alpha p.rc (qAbsSum p.charges) (qSqSum p.charges) +
          p.ke * (qAbsSum p.charges ^ 2 / 2) *
            (((1 + latticeTail1D bx) * (1 + latticeTail1D by_) * (1 + latticeTail1D bz) - 1) /
              (Real.sqrt Real.pi * p.alpha * p.rc ^ 2)) :=
        add_le_add (ewaldRealTailEnergy_bound p r hke halpha hrc) hImageAbs

noncomputable def ewaldRealTailPairForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i j : Fin N) : Vec3 ℝ :=
  if i = j || isException p i j then
    0
  else
    let d := PBC.minImage p.box (r i) (r j)
    let dist := Vec3.norm d
    if p.rc ≤ dist then
      (-ewaldRealForceScalar p.ke p.alpha (p.charges i * p.charges j) dist) • d
    else
      0

noncomputable def ewaldRealTailForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  ∑ j : Fin N, ewaldRealTailPairForce p r i j

noncomputable def realTailForceBound (ke alpha rc qiAbs q1 : ℝ) : ℝ :=
  ke * qiAbs * q1 *
    ((1 / (Real.sqrt Real.pi * alpha * rc ^ 3) + 2 * alpha / (Real.sqrt Real.pi * rc)) *
      Real.exp (-((alpha * rc) ^ 2)))

/-- **S2B-08**: Analytic upper bound on omitted minimum-image real-space Ewald force on atom `i`. -/
theorem ewaldRealTailForce_bound {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) (i : Fin N)
    (hke : 0 ≤ p.ke) (halpha : 0 < p.alpha) (hrc : 0 < p.rc) :
    ‖ewaldRealTailForce p r i‖ ≤
      realTailForceBound p.ke p.alpha p.rc |p.charges i| (qAbsSum p.charges) := by
  let fScalar :=
    (1 / (Real.sqrt Real.pi * p.alpha * p.rc ^ 3) + 2 * p.alpha / (Real.sqrt Real.pi * p.rc)) *
      Real.exp (-((p.alpha * p.rc) ^ 2))
  have hfScalarNonneg : 0 ≤ fScalar := by dsimp [fScalar]; positivity
  have hPair : ∀ j : Fin N,
      ‖ewaldRealTailPairForce p r i j‖ ≤ p.ke * |p.charges i| * |p.charges j| * fScalar := by
    intro j
    unfold ewaldRealTailPairForce
    by_cases hij : i = j
    · simp only [hij, decide_true, Bool.true_or, ite_true, norm_zero]
      exact mul_nonneg (mul_nonneg (mul_nonneg hke (abs_nonneg _)) (abs_nonneg _)) hfScalarNonneg
    · by_cases hexc : isException p i j = true
      · simp only [hij, decide_false, Bool.false_or, hexc, ite_true, norm_zero]
        exact mul_nonneg (mul_nonneg (mul_nonneg hke (abs_nonneg _)) (abs_nonneg _)) hfScalarNonneg
      · have hcond : (decide (i = j) || isException p i j) = false := by simp [hij, hexc]
        simp only [hcond, Bool.false_eq_true, ite_false]
        by_cases hdist : p.rc ≤ Vec3.norm (PBC.minImage p.box (r i) (r j))
        · simp only [hdist, ite_true]
          let d := PBC.minImage p.box (r i) (r j)
          let dist := Vec3.norm d
          change ‖(-ewaldRealForceScalar p.ke p.alpha (p.charges i * p.charges j) dist) • d‖ ≤ _
          have hdistGe : p.rc ≤ dist := hdist
          have hdistPos : 0 < dist := hrc.trans_le hdistGe
          rw [norm_smul, Real.norm_eq_abs, abs_neg, Vec3.norm_eq_norm]
          unfold ewaldRealForceScalar
          have hfacPos : 0 < erfcReal (p.alpha * dist) / dist +
              2 * p.alpha / Real.sqrt Real.pi * Real.exp (-((p.alpha * dist) ^ 2)) :=
            add_pos_of_pos_of_nonneg (div_pos (erfcReal_pos _) hdistPos) (by positivity)
          rw [abs_div, abs_mul, abs_mul, abs_of_nonneg hke, abs_of_pos hfacPos,
            abs_of_pos (mul_pos hdistPos hdistPos)]
          have hdivEq :
              (p.ke * |p.charges i * p.charges j| *
                (erfcReal (p.alpha * dist) / dist +
                  2 * p.alpha / Real.sqrt Real.pi * Real.exp (-((p.alpha * dist) ^ 2))) /
                (dist * dist)) * dist =
                p.ke * |p.charges i| * |p.charges j| *
                  (erfcReal (p.alpha * dist) / dist ^ 2 +
                    (2 * p.alpha / (Real.sqrt Real.pi * dist)) * Real.exp (-((p.alpha * dist) ^ 2))) := by
            rw [abs_mul]
            field_simp [hdistPos.ne']
          rw [hdivEq]
          have harGe : p.alpha * p.rc ≤ p.alpha * dist := mul_le_mul_of_nonneg_left hdistGe halpha.le
          have hexpLe : Real.exp (-((p.alpha * dist) ^ 2)) ≤ Real.exp (-((p.alpha * p.rc) ^ 2)) := by
            apply Real.exp_le_exp.2
            have hsq : (p.alpha * p.rc) ^ 2 ≤ (p.alpha * dist) ^ 2 :=
              sq_le_sq' (by linarith [mul_pos halpha hrc]) harGe
            linarith
          have h1 :
              erfcReal (p.alpha * dist) / dist ^ 2 ≤
                (1 / (Real.sqrt Real.pi * p.alpha * p.rc ^ 3)) * Real.exp (-((p.alpha * p.rc) ^ 2)) := by
            have hmills := erfcReal_le_mills (mul_pos halpha hdistPos)
            have hrc3 : p.rc ^ 3 ≤ dist ^ 3 := pow_le_pow_left₀ hrc.le hdistGe 3
            calc
              erfcReal (p.alpha * dist) / dist ^ 2
                ≤ (Real.exp (-((p.alpha * dist) ^ 2)) / (Real.sqrt Real.pi * (p.alpha * dist))) / dist ^ 2 :=
                  div_le_div_of_nonneg_right hmills (by positivity)
              _ = Real.exp (-((p.alpha * dist) ^ 2)) / (Real.sqrt Real.pi * p.alpha * dist ^ 3) := by ring
              _ ≤ Real.exp (-((p.alpha * p.rc) ^ 2)) / (Real.sqrt Real.pi * p.alpha * p.rc ^ 3) :=
                  div_le_div₀ (Real.exp_pos _).le hexpLe (by positivity) (by gcongr)
              _ = (1 / (Real.sqrt Real.pi * p.alpha * p.rc ^ 3)) * Real.exp (-((p.alpha * p.rc) ^ 2)) := by ring
          have h2 :
              (2 * p.alpha / (Real.sqrt Real.pi * dist)) * Real.exp (-((p.alpha * dist) ^ 2)) ≤
                (2 * p.alpha / (Real.sqrt Real.pi * p.rc)) * Real.exp (-((p.alpha * p.rc) ^ 2)) := by
            have hinv : 2 * p.alpha / (Real.sqrt Real.pi * dist) ≤ 2 * p.alpha / (Real.sqrt Real.pi * p.rc) :=
              div_le_div_of_nonneg_left (by positivity) (by positivity) (by gcongr)
            exact mul_le_mul hinv hexpLe (Real.exp_pos _).le (by positivity)
          have hcomb :
              erfcReal (p.alpha * dist) / dist ^ 2 +
                (2 * p.alpha / (Real.sqrt Real.pi * dist)) * Real.exp (-((p.alpha * dist) ^ 2)) ≤ fScalar := by
            dsimp [fScalar]
            linarith
          exact mul_le_mul_of_nonneg_left hcomb (by positivity)
        · simp only [hdist, ite_false, norm_zero]
          exact mul_nonneg (mul_nonneg (mul_nonneg hke (abs_nonneg _)) (abs_nonneg _)) hfScalarNonneg
  unfold ewaldRealTailForce realTailForceBound
  calc
    ‖∑ j : Fin N, ewaldRealTailPairForce p r i j‖
      ≤ ∑ j : Fin N, ‖ewaldRealTailPairForce p r i j‖ := norm_sum_le _ _
    _ ≤ ∑ j : Fin N, p.ke * |p.charges i| * |p.charges j| * fScalar :=
        Finset.sum_le_sum fun j _ => hPair j
    _ = p.ke * |p.charges i| * qAbsSum p.charges * fScalar := by
        unfold qAbsSum
        rw [← Finset.sum_mul]
        have hpull : (∑ j : Fin N, p.ke * |p.charges i| * |p.charges j|) =
            p.ke * |p.charges i| * ∑ j : Fin N, |p.charges j| := by
          rw [Finset.mul_sum]
        rw [hpull]

/-! ### 4. Reciprocal-Space Ewald Truncation Bounds -/

theorem recipCosSin_sq_le {N : ℕ} (q : Fin N → ℝ) (k : Vec3 ℝ) (r : Fin N → Vec3 ℝ) :
    recipCosSum q k r ^ 2 + recipSinSum q k r ^ 2 ≤ (qAbsSum q) ^ 2 := by
  unfold recipCosSum recipSinSum qAbsSum
  simp only [sq, Finset.sum_mul, Finset.mul_sum]
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  have htrig :
      q j * Real.cos (Vec3.dot k (r j)) * (q i * Real.cos (Vec3.dot k (r i))) +
          q j * Real.sin (Vec3.dot k (r j)) * (q i * Real.sin (Vec3.dot k (r i))) =
        (q j * q i) * Real.cos (Vec3.dot k (r j) - Vec3.dot k (r i)) := by
    rw [Real.cos_sub]
    ring
  rw [htrig]
  calc
    (q j * q i) * Real.cos (Vec3.dot k (r j) - Vec3.dot k (r i))
      ≤ |(q j * q i) * Real.cos (Vec3.dot k (r j) - Vec3.dot k (r i))| := le_abs_self _
    _ = |q j| * |q i| * |Real.cos (Vec3.dot k (r j) - Vec3.dot k (r i))| := by
        rw [abs_mul, abs_mul]
    _ ≤ |q j| * |q i| * 1 := by
        gcongr
        exact Real.abs_cos_le_one _
    _ = |q j| * |q i| := mul_one _

private theorem list_do_cast_eq_map (l : List ℕ) :
    (do let a ← l; pure (a : ℤ)) = l.map (fun a : ℕ => (a : ℤ)) := by
  induction l with
  | nil => rfl
  | cons hd tl ih =>
      simp at ih
      simp [ih]

private theorem rangeSym_eq_map (k : ℕ) :
    rangeSym k = (List.range (2 * k + 1)).map (fun i : ℕ => (i : ℤ) - (k : ℤ)) := by
  unfold rangeSym
  rw [list_do_cast_eq_map, List.map_map]
  rfl

private theorem mem_rangeSym_iff (k : ℕ) (x : ℤ) :
    x ∈ rangeSym k ↔ |x| ≤ (k : ℤ) := by
  rw [rangeSym_eq_map, List.mem_map]
  constructor
  · rintro ⟨i, hi, rfl⟩
    rw [List.mem_range] at hi
    have hi' : (i : ℤ) < 2 * (k : ℤ) + 1 := by exact_mod_cast hi
    rw [abs_le]
    omega
  · intro hx
    rw [abs_le] at hx
    have hnn : 0 ≤ x + (k : ℤ) := by omega
    refine ⟨(x + (k : ℤ)).toNat, List.mem_range.2 (by omega), ?_⟩
    have hto : ((x + (k : ℤ)).toNat : ℤ) = x + (k : ℤ) := Int.toNat_of_nonneg hnn
    rw [hto]
    ring

private theorem rangeSym_nodup (k : ℕ) : (rangeSym k).Nodup := by
  rw [rangeSym_eq_map]
  have hinj : Function.Injective (fun i : ℕ => (i : ℤ) - (k : ℤ)) := by
    intro a b hab
    exact_mod_cast (show (a : ℤ) = (b : ℤ) by linarith)
  exact List.Nodup.map hinj List.nodup_range

theorem mem_boxKVecs_iff (kx ky kz : ℕ) (n : ℤ × ℤ × ℤ) :
    n ∈ boxKVecs kx ky kz ↔
      n ≠ (0, 0, 0) ∧ |n.1| ≤ (kx : ℤ) ∧ |n.2.1| ≤ (ky : ℤ) ∧ |n.2.2| ≤ (kz : ℤ) := by
  unfold boxKVecs
  simp only [List.mem_flatMap, List.mem_filterMap, mem_rangeSym_iff]
  constructor
  · rintro ⟨nx, hnx, ny, hny, nz, hnz, hsome⟩
    by_cases h0 : (nx == 0 && ny == 0 && nz == 0) = true
    · simp [h0] at hsome
    · simp only [h0, Bool.false_eq_true, ite_false] at hsome
      cases hsome
      have hne : (nx, ny, nz) ≠ (0, 0, 0) := by
        intro heq
        apply h0
        cases heq
        simp
      exact ⟨hne, hnx, hny, hnz⟩
  · rintro ⟨hne, h1, h2, h3⟩
    refine ⟨n.1, h1, n.2.1, h2, n.2.2, h3, ?_⟩
    have hcond : (n.1 == 0 && n.2.1 == 0 && n.2.2 == 0) = false := by
      rw [Bool.and_eq_false_iff, Bool.and_eq_false_iff]
      by_contra h
      simp only [not_or, Bool.not_eq_false, beq_iff_eq] at h
      apply hne
      ext <;> simp [h]
    simp [hcond]

theorem boxKVecs_nodup (kx ky kz : ℕ) : (boxKVecs kx ky kz).Nodup := by
  unfold boxKVecs
  refine (List.nodup_flatMap).2 ⟨?_, ?_⟩
  · intro nx _
    refine (List.nodup_flatMap).2 ⟨?_, ?_⟩
    · intro ny _
      refine (rangeSym_nodup kz).filterMap fun a b v h1 h2 => ?_
      by_cases ha : (nx == 0 && ny == 0 && a == 0) = true
      · simp [ha] at h1
      · by_cases hb : (nx == 0 && ny == 0 && b == 0) = true
        · simp [hb] at h2
        · simp [ha] at h1; simp [hb] at h2
          cases h1; cases h2; rfl
    · exact (rangeSym_nodup ky).imp fun {ny1 ny2} hne v hv1 hv2 => by
        simp only [List.mem_filterMap] at hv1 hv2
        rcases hv1 with ⟨nz1, _, hs1⟩
        rcases hv2 with ⟨nz2, _, hs2⟩
        by_cases h1 : (nx == 0 && ny1 == 0 && nz1 == 0) = true
        · simp [h1] at hs1
        · by_cases h2 : (nx == 0 && ny2 == 0 && nz2 == 0) = true
          · simp [h2] at hs2
          · simp [h1] at hs1; simp [h2] at hs2
            cases hs1; cases hs2; exact hne rfl
  · exact (rangeSym_nodup kx).imp fun {nx1 nx2} hne v hv1 hv2 => by
      simp only [List.mem_flatMap, List.mem_filterMap] at hv1 hv2
      rcases hv1 with ⟨ny1, _, nz1, _, hs1⟩
      rcases hv2 with ⟨ny2, _, nz2, _, hs2⟩
      by_cases h1 : (nx1 == 0 && ny1 == 0 && nz1 == 0) = true
      · simp [h1] at hs1
      · by_cases h2 : (nx2 == 0 && ny2 == 0 && nz2 == 0) = true
        · simp [h2] at hs2
        · simp [h1] at hs1; simp [h2] at hs2
          cases hs1; cases hs2; exact hne rfl

private theorem ewaldRecipTermEnergy_nonneg {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hbox : p.box.pos) (hke : 0 ≤ p.ke) (n : ℤ × ℤ × ℤ) :
    0 ≤ ewaldRecipTermEnergy p n r := by
  unfold ewaldRecipTermEnergy recipWeight
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hvol : 0 < PBC.Box.volume p.box := mul_pos (mul_pos hxL hyL) hzL
  split_ifs
  · simp
  · have hk2 : 0 ≤ Vec3.normSq (recipKVec p.box n) := Vec3.normSq_nonneg _
    positivity

private theorem recipKVec_normSq_exp_eq (box : PBC.Box ℝ) (alpha : ℝ) (n : ℤ × ℤ × ℤ) :
    Real.exp (-Vec3.normSq (recipKVec box n) / (4 * alpha ^ 2)) =
      Real.exp (-(Real.pi / (box.lx * alpha)) ^ 2 * (n.1 : ℝ) ^ 2) *
        (Real.exp (-(Real.pi / (box.ly * alpha)) ^ 2 * (n.2.1 : ℝ) ^ 2) *
          Real.exp (-(Real.pi / (box.lz * alpha)) ^ 2 * (n.2.2 : ℝ) ^ 2)) := by
  rw [← Real.exp_add, ← Real.exp_add]
  congr 1
  unfold recipKVec Vec3.normSq Vec3.dot
  dsimp
  ring

private theorem recipKVec_normSq_ge_axis_x (box : PBC.Box ℝ) (hbox : box.pos) {k : ℕ}
    {n : ℤ × ℤ × ℤ} (hn : (k : ℤ) < |n.1|) :
    (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lx) ^ 2 ≤ Vec3.normSq (recipKVec box n) := by
  have hxL : 0 < box.lx := hbox.1
  have h1 : ((k + 1 : ℕ) : ℝ) ≤ |(n.1 : ℝ)| := by exact_mod_cast (by omega : (k + 1 : ℤ) ≤ |n.1|)
  have hlin : 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lx ≤
      |2 * Real.pi * (n.1 : ℝ) / box.lx| := by
    rw [abs_div, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2), abs_of_pos Real.pi_pos,
      abs_of_pos hxL]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h1 (by positivity)) hxL.le
  have hsq : (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lx) ^ 2 ≤
      (2 * Real.pi * (n.1 : ℝ) / box.lx) ^ 2 := by
    have := sq_le_sq' (by linarith [show 0 ≤ 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lx by positivity]) hlin
    simpa [sq_abs] using this
  unfold recipKVec Vec3.normSq Vec3.dot
  dsimp
  nlinarith [sq_nonneg (2 * Real.pi * (n.2.1 : ℝ) / box.ly),
    sq_nonneg (2 * Real.pi * (n.2.2 : ℝ) / box.lz)]

private theorem recipKVec_normSq_ge_axis_y (box : PBC.Box ℝ) (hbox : box.pos) {k : ℕ}
    {n : ℤ × ℤ × ℤ} (hn : (k : ℤ) < |n.2.1|) :
    (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.ly) ^ 2 ≤ Vec3.normSq (recipKVec box n) := by
  have hyL : 0 < box.ly := hbox.2.1
  have h1 : ((k + 1 : ℕ) : ℝ) ≤ |(n.2.1 : ℝ)| := by exact_mod_cast (by omega : (k + 1 : ℤ) ≤ |n.2.1|)
  have hlin : 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.ly ≤
      |2 * Real.pi * (n.2.1 : ℝ) / box.ly| := by
    rw [abs_div, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2), abs_of_pos Real.pi_pos,
      abs_of_pos hyL]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h1 (by positivity)) hyL.le
  have hsq : (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.ly) ^ 2 ≤
      (2 * Real.pi * (n.2.1 : ℝ) / box.ly) ^ 2 := by
    have := sq_le_sq' (by linarith [show 0 ≤ 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.ly by positivity]) hlin
    simpa [sq_abs] using this
  unfold recipKVec Vec3.normSq Vec3.dot
  dsimp
  nlinarith [sq_nonneg (2 * Real.pi * (n.1 : ℝ) / box.lx),
    sq_nonneg (2 * Real.pi * (n.2.2 : ℝ) / box.lz)]

private theorem recipKVec_normSq_ge_axis_z (box : PBC.Box ℝ) (hbox : box.pos) {k : ℕ}
    {n : ℤ × ℤ × ℤ} (hn : (k : ℤ) < |n.2.2|) :
    (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lz) ^ 2 ≤ Vec3.normSq (recipKVec box n) := by
  have hzL : 0 < box.lz := hbox.2.2
  have h1 : ((k + 1 : ℕ) : ℝ) ≤ |(n.2.2 : ℝ)| := by exact_mod_cast (by omega : (k + 1 : ℤ) ≤ |n.2.2|)
  have hlin : 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lz ≤
      |2 * Real.pi * (n.2.2 : ℝ) / box.lz| := by
    rw [abs_div, abs_mul, abs_mul, abs_of_pos (by positivity : (0 : ℝ) < 2), abs_of_pos Real.pi_pos,
      abs_of_pos hzL]
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left h1 (by positivity)) hzL.le
  have hsq : (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lz) ^ 2 ≤
      (2 * Real.pi * (n.2.2 : ℝ) / box.lz) ^ 2 := by
    have := sq_le_sq' (by linarith [show 0 ≤ 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / box.lz by positivity]) hlin
    simpa [sq_abs] using this
  unfold recipKVec Vec3.normSq Vec3.dot
  dsimp
  nlinarith [sq_nonneg (2 * Real.pi * (n.1 : ℝ) / box.lx),
    sq_nonneg (2 * Real.pi * (n.2.1 : ℝ) / box.ly)]

private theorem recipKVec_normSq_ge_min {box : PBC.Box ℝ} (hbox : box.pos)
    {n : ℤ × ℤ × ℤ} (hn : n ≠ (0, 0, 0)) :
    0 < Vec3.normSq (recipKVec box n) := by
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hnz : n.1 ≠ 0 ∨ n.2.1 ≠ 0 ∨ n.2.2 ≠ 0 := by
    by_contra h
    push Not at h
    apply hn
    ext <;> simp [h]
  unfold recipKVec Vec3.normSq Vec3.dot
  dsimp
  rcases hnz with h1 | h2 | h3
  · have : (2 * Real.pi * (n.1 : ℝ) / box.lx) ^ 2 > 0 := by
      have : (n.1 : ℝ) ≠ 0 := Int.cast_ne_zero.2 h1
      positivity
    nlinarith [sq_nonneg (2 * Real.pi * (n.2.1 : ℝ) / box.ly),
      sq_nonneg (2 * Real.pi * (n.2.2 : ℝ) / box.lz)]
  · have : (2 * Real.pi * (n.2.1 : ℝ) / box.ly) ^ 2 > 0 := by
      have : (n.2.1 : ℝ) ≠ 0 := Int.cast_ne_zero.2 h2
      positivity
    nlinarith [sq_nonneg (2 * Real.pi * (n.1 : ℝ) / box.lx),
      sq_nonneg (2 * Real.pi * (n.2.2 : ℝ) / box.lz)]
  · have : (2 * Real.pi * (n.2.2 : ℝ) / box.lz) ^ 2 > 0 := by
      have : (n.2.2 : ℝ) ≠ 0 := Int.cast_ne_zero.2 h3
      positivity
    nlinarith [sq_nonneg (2 * Real.pi * (n.1 : ℝ) / box.lx),
      sq_nonneg (2 * Real.pi * (n.2.1 : ℝ) / box.ly)]

noncomputable def recipSlabOf (ke vol q1 la ca otherProd : ℝ) (k : ℕ) : ℝ :=
  ke * (2 * Real.pi / vol) * q1 ^ 2 *
    (gaussTail1D ca k * otherProd / (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / la) ^ 2)

noncomputable def recipSlabBoundX (box : PBC.Box ℝ) (ke alpha q1 : ℝ) (kx : ℕ) : ℝ :=
  let cx := (Real.pi / (box.lx * alpha)) ^ 2
  let cy := (Real.pi / (box.ly * alpha)) ^ 2
  let cz := (Real.pi / (box.lz * alpha)) ^ 2
  recipSlabOf ke (PBC.Box.volume box) q1 box.lx cx (gaussSum1D cy * gaussSum1D cz) kx

noncomputable def recipSlabBoundY (box : PBC.Box ℝ) (ke alpha q1 : ℝ) (ky : ℕ) : ℝ :=
  let cx := (Real.pi / (box.lx * alpha)) ^ 2
  let cy := (Real.pi / (box.ly * alpha)) ^ 2
  let cz := (Real.pi / (box.lz * alpha)) ^ 2
  recipSlabOf ke (PBC.Box.volume box) q1 box.ly cy (gaussSum1D cx * gaussSum1D cz) ky

noncomputable def recipSlabBoundZ (box : PBC.Box ℝ) (ke alpha q1 : ℝ) (kz : ℕ) : ℝ :=
  let cx := (Real.pi / (box.lx * alpha)) ^ 2
  let cy := (Real.pi / (box.ly * alpha)) ^ 2
  let cz := (Real.pi / (box.lz * alpha)) ^ 2
  recipSlabOf ke (PBC.Box.volume box) q1 box.lz cz (gaussSum1D cx * gaussSum1D cy) kz

noncomputable def recipTruncBound (box : PBC.Box ℝ) (ke alpha q1 : ℝ) (kmax : ℕ × ℕ × ℕ) : ℝ :=
  recipSlabBoundX box ke alpha q1 kmax.1 +
    recipSlabBoundY box ke alpha q1 kmax.2.1 +
    recipSlabBoundZ box ke alpha q1 kmax.2.2

noncomputable def recipTailForceBound (box : PBC.Box ℝ) (ke alpha qiAbs q1 : ℝ)
    (kmax : ℕ × ℕ × ℕ) : ℝ :=
  let cx := (Real.pi / (box.lx * alpha)) ^ 2
  let cy := (Real.pi / (box.ly * alpha)) ^ 2
  let cz := (Real.pi / (box.lz * alpha)) ^ 2
  2 * ke * (2 * Real.pi / PBC.Box.volume box) * qiAbs * q1 *
    (gaussTail1D cx kmax.1 * gaussSum1D cy * gaussSum1D cz /
        (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / box.lx) +
      gaussSum1D cx * gaussTail1D cy kmax.2.1 * gaussSum1D cz /
        (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / box.ly) +
      gaussSum1D cx * gaussSum1D cy * gaussTail1D cz kmax.2.2 /
        (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / box.lz))

noncomputable def ewaldRecipInfiniteEnergy {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) : ℝ :=
  ∑' n : ℤ × ℤ × ℤ, ewaldRecipTermEnergy p n r

noncomputable def ewaldRecipInfiniteForce {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (i : Fin N) : Vec3 ℝ :=
  ∑' n : ℤ × ℤ × ℤ, ewaldRecipTermForce p n r i

private theorem ewaldRecipTermEnergy_summable {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (hbox : p.box.pos) (hke : 0 ≤ p.ke) (halpha : 0 < p.alpha) :
    Summable (fun n : ℤ × ℤ × ℤ => ewaldRecipTermEnergy p n r) := by
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hvol : 0 < PBC.Box.volume p.box := mul_pos (mul_pos hxL hyL) hzL
  let kMin := min (2 * Real.pi / p.box.lx) (min (2 * Real.pi / p.box.ly) (2 * Real.pi / p.box.lz))
  have hkMinPos : 0 < kMin := by positivity
  let cx := (Real.pi / (p.box.lx * p.alpha)) ^ 2
  let cy := (Real.pi / (p.box.ly * p.alpha)) ^ 2
  let cz := (Real.pi / (p.box.lz * p.alpha)) ^ 2
  have hcx : 0 < cx := by positivity
  have hcy : 0 < cy := by positivity
  have hcz : 0 < cz := by positivity
  have hsG := summable_prod3_fun (summable_exp_neg_mul_sq_int hcx) (summable_exp_neg_mul_sq_int hcy)
    (summable_exp_neg_mul_sq_int hcz)
    (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
  let C := p.ke * (2 * Real.pi / PBC.Box.volume p.box) * qAbsSum p.charges ^ 2 / kMin ^ 2
  refine Summable.of_norm_bounded (hsG.mul_left C) fun n => ?_
  rw [Real.norm_of_nonneg (ewaldRecipTermEnergy_nonneg p r hbox hke n)]
  unfold ewaldRecipTermEnergy recipWeight
  split_ifs with hn
  · simp only [mul_zero, zero_mul]
    dsimp [C]; positivity
  · have hcs := recipCosSin_sq_le p.charges (recipKVec p.box n) r
    have hnz : n.1 ≠ 0 ∨ n.2.1 ≠ 0 ∨ n.2.2 ≠ 0 := by
      by_contra h
      push Not at h
      apply hn
      ext <;> simp [h]
    have hk2Ge : kMin ^ 2 ≤ Vec3.normSq (recipKVec p.box n) := by
      rcases hnz with h1 | h2 | h3
      · have : kMin ≤ 2 * Real.pi / p.box.lx := min_le_left _ _
        have hsq1 : kMin ^ 2 ≤ (2 * Real.pi / p.box.lx) ^ 2 := sq_le_sq' (by linarith) this
        have hx := recipKVec_normSq_ge_axis_x p.box hbox (k := 0) (by simpa using abs_pos.2 h1)
        simp only [Nat.zero_add, Nat.cast_one, mul_one] at hx
        exact hsq1.trans hx
      · have : kMin ≤ 2 * Real.pi / p.box.ly := (min_le_right _ _).trans (min_le_left _ _)
        have hsq2 : kMin ^ 2 ≤ (2 * Real.pi / p.box.ly) ^ 2 := sq_le_sq' (by linarith) this
        have hy := recipKVec_normSq_ge_axis_y p.box hbox (k := 0) (by simpa using abs_pos.2 h2)
        simp only [Nat.zero_add, Nat.cast_one, mul_one] at hy
        exact hsq2.trans hy
      · have : kMin ≤ 2 * Real.pi / p.box.lz := (min_le_right _ _).trans (min_le_right _ _)
        have hsq3 : kMin ^ 2 ≤ (2 * Real.pi / p.box.lz) ^ 2 := sq_le_sq' (by linarith) this
        have hz := recipKVec_normSq_ge_axis_z p.box hbox (k := 0) (by simpa using abs_pos.2 h3)
        simp only [Nat.zero_add, Nat.cast_one, mul_one] at hz
        exact hsq3.trans hz
    have hexpEq := recipKVec_normSq_exp_eq p.box p.alpha n
    have hdivLe :
        Real.exp (-Vec3.normSq (recipKVec p.box n) / (4 * p.alpha ^ 2)) /
            Vec3.normSq (recipKVec p.box n) ≤
          (Real.exp (-cx * (n.1 : ℝ) ^ 2) *
            (Real.exp (-cy * (n.2.1 : ℝ) ^ 2) * Real.exp (-cz * (n.2.2 : ℝ) ^ 2))) / kMin ^ 2 := by
      rw [hexpEq]
      refine div_le_div₀ (by positivity) (by simp [cx, cy, cz, neg_mul]) (by positivity) hk2Ge
    have hcsNN : 0 ≤ recipCosSum p.charges (recipKVec p.box n) r ^ 2 +
        recipSinSum p.charges (recipKVec p.box n) r ^ 2 := by positivity
    calc
      p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
            (Real.exp (-Vec3.normSq (recipKVec p.box n) / (4 * p.alpha ^ 2)) /
              Vec3.normSq (recipKVec p.box n))) *
          (recipCosSum p.charges (recipKVec p.box n) r ^ 2 +
            recipSinSum p.charges (recipKVec p.box n) r ^ 2)
        ≤ p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
            ((Real.exp (-cx * (n.1 : ℝ) ^ 2) *
              (Real.exp (-cy * (n.2.1 : ℝ) ^ 2) * Real.exp (-cz * (n.2.2 : ℝ) ^ 2))) / kMin ^ 2)) *
            qAbsSum p.charges ^ 2 := by
          gcongr
      _ = C * (Real.exp (-cx * (n.1 : ℝ) ^ 2) *
            (Real.exp (-cy * (n.2.1 : ℝ) ^ 2) * Real.exp (-cz * (n.2.2 : ℝ) ^ 2))) := by
          dsimp [C]; ring

/-- **S2B-09**: Reciprocal-space Ewald energy truncation bound for `boxKVecs kmax.1 kmax.2.1 kmax.2.2`. -/
theorem ewaldRecipTailEnergy_bound {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (kmax : ℕ × ℕ × ℕ) (hbox : p.box.pos) (hke : 0 ≤ p.ke) (halpha : 0 < p.alpha)
    (hk : p.kVecs = boxKVecs kmax.1 kmax.2.1 kmax.2.2) :
    0 ≤ ewaldRecipInfiniteEnergy p r - ewaldRecipEnergy p r ∧
      ewaldRecipInfiniteEnergy p r - ewaldRecipEnergy p r ≤
        recipTruncBound p.box p.ke p.alpha (qAbsSum p.charges) kmax := by
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hvol : 0 < PBC.Box.volume p.box := mul_pos (mul_pos hxL hyL) hzL
  have hs := ewaldRecipTermEnergy_summable p r hbox hke halpha
  let sFin : Finset (ℤ × ℤ × ℤ) := (boxKVecs kmax.1 kmax.2.1 kmax.2.2).toFinset
  have hfinEq : ewaldRecipEnergy p r = ∑ n ∈ sFin, ewaldRecipTermEnergy p n r := by
    unfold ewaldRecipEnergy
    rw [hk, List.sum_toFinset _ (boxKVecs_nodup kmax.1 kmax.2.1 kmax.2.2)]
  have hsplit := hs.sum_add_tsum_compl (s := sFin)
  have hsubEq :
      ewaldRecipInfiniteEnergy p r - ewaldRecipEnergy p r =
        ∑' n : ℤ × ℤ × ℤ, if n ∈ sFin then 0 else ewaldRecipTermEnergy p n r := by
    unfold ewaldRecipInfiniteEnergy
    rw [hfinEq, ← hsplit]
    have hcomp :
        (∑' x : ↥(sFinᶜ : Set (ℤ × ℤ × ℤ)), ewaldRecipTermEnergy p x.1 r) =
          ∑' n : ℤ × ℤ × ℤ, if n ∈ sFin then 0 else ewaldRecipTermEnergy p n r := by
      have heq := tsum_subtype (sFinᶜ : Set (ℤ × ℤ × ℤ)) (fun n => ewaldRecipTermEnergy p n r)
      rw [heq]
      refine tsum_congr fun n => ?_
      change Set.indicator (sFinᶜ) (fun n => ewaldRecipTermEnergy p n r) n = _
      rw [Set.indicator_apply]
      simp
    linarith [hcomp]
  rw [hsubEq]
  constructor
  · refine tsum_nonneg fun n => ?_
    split_ifs
    · exact le_rfl
    · exact ewaldRecipTermEnergy_nonneg p r hbox hke n
  · let cx := (Real.pi / (p.box.lx * p.alpha)) ^ 2
    let cy := (Real.pi / (p.box.ly * p.alpha)) ^ 2
    let cz := (Real.pi / (p.box.lz * p.alpha)) ^ 2
    have hcx : 0 < cx := by positivity
    have hcy : 0 < cy := by positivity
    have hcz : 0 < cz := by positivity
    let fx := fun mx : ℤ => Real.exp (-cx * (mx : ℝ) ^ 2)
    let fy := fun my : ℤ => Real.exp (-cy * (my : ℝ) ^ 2)
    let fz := fun mz : ℤ => Real.exp (-cz * (mz : ℝ) ^ 2)
    let tx := fun mx : ℤ => if (kmax.1 : ℤ) < |mx| then fx mx else 0
    let ty := fun my : ℤ => if (kmax.2.1 : ℤ) < |my| then fy my else 0
    let tz := fun mz : ℤ => if (kmax.2.2 : ℤ) < |mz| then fz mz else 0
    have hsfx := summable_exp_neg_mul_sq_int hcx
    have hsfy := summable_exp_neg_mul_sq_int hcy
    have hsfz := summable_exp_neg_mul_sq_int hcz
    have hstx : Summable tx := Summable.of_norm_bounded hsfx fun m => by
      dsimp [tx, fx]; split_ifs <;> simp [(Real.exp_pos _).le]
    have hsty : Summable ty := Summable.of_norm_bounded hsfy fun m => by
      dsimp [ty, fy]; split_ifs <;> simp [(Real.exp_pos _).le]
    have hstz : Summable tz := Summable.of_norm_bounded hsfz fun m => by
      dsimp [tz, fz]; split_ifs <;> simp [(Real.exp_pos _).le]
    let Cx := p.ke * (2 * Real.pi / PBC.Box.volume p.box) * qAbsSum p.charges ^ 2 /
      (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx) ^ 2
    let Cy := p.ke * (2 * Real.pi / PBC.Box.volume p.box) * qAbsSum p.charges ^ 2 /
      (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly) ^ 2
    let Cz := p.ke * (2 * Real.pi / PBC.Box.volume p.box) * qAbsSum p.charges ^ 2 /
      (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz) ^ 2
    let slabX : ℤ × ℤ × ℤ → ℝ := fun n => Cx * (tx n.1 * (fy n.2.1 * fz n.2.2))
    let slabY : ℤ × ℤ × ℤ → ℝ := fun n => Cy * (fx n.1 * (ty n.2.1 * fz n.2.2))
    let slabZ : ℤ × ℤ × ℤ → ℝ := fun n => Cz * (fx n.1 * (fy n.2.1 * tz n.2.2))
    have hsX : Summable slabX := (summable_prod3_fun hstx hsfy hsfz
      (fun _ => by dsimp [tx, fx]; split_ifs <;> positivity)
      (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)).mul_left Cx
    have hsY : Summable slabY := (summable_prod3_fun hsfx hsty hsfz
      (fun _ => (Real.exp_pos _).le)
      (fun _ => by dsimp [ty, fy]; split_ifs <;> positivity)
      (fun _ => (Real.exp_pos _).le)).mul_left Cy
    have hsZ : Summable slabZ := (summable_prod3_fun hsfx hsfy hstz
      (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
      (fun _ => by dsimp [tz, fz]; split_ifs <;> positivity)).mul_left Cz
    have hsTail : Summable (fun n : ℤ × ℤ × ℤ => if n ∈ sFin then 0 else ewaldRecipTermEnergy p n r) :=
      Summable.of_norm_bounded hs fun n => by
        split_ifs
        · simp [ewaldRecipTermEnergy_nonneg p r hbox hke n]
        · rw [Real.norm_eq_abs, abs_of_nonneg (ewaldRecipTermEnergy_nonneg p r hbox hke n)]
    have hPoint : ∀ n : ℤ × ℤ × ℤ,
        (if n ∈ sFin then 0 else ewaldRecipTermEnergy p n r) ≤ slabX n + slabY n + slabZ n := by
      intro n
      have hXnn : 0 ≤ slabX n := by
        dsimp [slabX, Cx, tx, fx, fy, fz]; split_ifs <;> positivity
      have hYnn : 0 ≤ slabY n := by
        dsimp [slabY, Cy, fx, ty, fy, fz]; split_ifs <;> positivity
      have hZnn : 0 ≤ slabZ n := by
        dsimp [slabZ, Cz, fx, fy, tz, fz]; split_ifs <;> positivity
      by_cases hmem : n ∈ sFin
      · simp only [hmem, ite_true]
        linarith [hXnn, hYnn, hZnn]
      · simp only [hmem, ite_false]
        by_cases h0 : n = (0, 0, 0)
        · have he0 : ewaldRecipTermEnergy p n r = 0 := by
            simp [ewaldRecipTermEnergy, recipWeight, h0]
          rw [he0]
          linarith [hXnn, hYnn, hZnn]
        · have hnotMem : n ∉ boxKVecs kmax.1 kmax.2.1 kmax.2.2 := by
            simpa [sFin] using hmem
          rw [mem_boxKVecs_iff] at hnotMem
          have hslab : (kmax.1 : ℤ) < |n.1| ∨ (kmax.2.1 : ℤ) < |n.2.1| ∨ (kmax.2.2 : ℤ) < |n.2.2| := by
            by_contra h
            push Not at h
            exact hnotMem ⟨h0, h.1, h.2.1, h.2.2⟩
          have htermEq :
              ewaldRecipTermEnergy p n r =
                p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
                    ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.normSq (recipKVec p.box n))) *
                  (recipCosSum p.charges (recipKVec p.box n) r ^ 2 +
                    recipSinSum p.charges (recipKVec p.box n) r ^ 2) := by
            unfold ewaldRecipTermEnergy recipWeight
            simp only [h0, ite_false]
            have hexp := recipKVec_normSq_exp_eq p.box p.alpha n
            dsimp [fx, fy, fz, cx, cy, cz]
            rw [← hexp]
          have hcs := recipCosSin_sq_le p.charges (recipKVec p.box n) r
          have hcsNN : 0 ≤ recipCosSum p.charges (recipKVec p.box n) r ^ 2 +
              recipSinSum p.charges (recipKVec p.box n) r ^ 2 := by positivity
          have hk2Pos : 0 < Vec3.normSq (recipKVec p.box n) := recipKVec_normSq_ge_min hbox h0
          rcases hslab with hxGt | hyGt | hzGt
          · have hk2 := recipKVec_normSq_ge_axis_x p.box hbox hxGt
            have hleX : ewaldRecipTermEnergy p n r ≤ slabX n := by
              rw [htermEq]
              calc
                p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
                      ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.normSq (recipKVec p.box n))) *
                    (recipCosSum p.charges (recipKVec p.box n) r ^ 2 +
                      recipSinSum p.charges (recipKVec p.box n) r ^ 2)
                  ≤ p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
                      ((fx n.1 * (fy n.2.1 * fz n.2.2)) /
                        (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx) ^ 2)) *
                      qAbsSum p.charges ^ 2 := by
                    have hfPos : 0 ≤ fx n.1 * (fy n.2.1 * fz n.2.2) := by
                      dsimp [fx, fy, fz]; positivity
                    have hkXpos : 0 < (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx) ^ 2 := by positivity
                    have hdiv :
                        (fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.normSq (recipKVec p.box n) ≤
                          (fx n.1 * (fy n.2.1 * fz n.2.2)) /
                            (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx) ^ 2 :=
                      div_le_div_of_nonneg_left hfPos hkXpos hk2
                    gcongr
                _ = slabX n := by
                    dsimp [slabX, Cx, tx]
                    simp [hxGt]
                    ring
            linarith
          · have hk2 := recipKVec_normSq_ge_axis_y p.box hbox hyGt
            have hleY : ewaldRecipTermEnergy p n r ≤ slabY n := by
              rw [htermEq]
              calc
                p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
                      ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.normSq (recipKVec p.box n))) *
                    (recipCosSum p.charges (recipKVec p.box n) r ^ 2 +
                      recipSinSum p.charges (recipKVec p.box n) r ^ 2)
                  ≤ p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
                      ((fx n.1 * (fy n.2.1 * fz n.2.2)) /
                        (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly) ^ 2)) *
                      qAbsSum p.charges ^ 2 := by
                    have hfPos : 0 ≤ fx n.1 * (fy n.2.1 * fz n.2.2) := by
                      dsimp [fx, fy, fz]; positivity
                    have hkYpos : 0 < (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly) ^ 2 := by positivity
                    have hdiv :
                        (fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.normSq (recipKVec p.box n) ≤
                          (fx n.1 * (fy n.2.1 * fz n.2.2)) /
                            (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly) ^ 2 :=
                      div_le_div_of_nonneg_left hfPos hkYpos hk2
                    gcongr
                _ = slabY n := by
                    dsimp [slabY, Cy, ty]
                    simp [hyGt]
                    ring
            linarith
          · have hk2 := recipKVec_normSq_ge_axis_z p.box hbox hzGt
            have hleZ : ewaldRecipTermEnergy p n r ≤ slabZ n := by
              rw [htermEq]
              calc
                p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
                      ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.normSq (recipKVec p.box n))) *
                    (recipCosSum p.charges (recipKVec p.box n) r ^ 2 +
                      recipSinSum p.charges (recipKVec p.box n) r ^ 2)
                  ≤ p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
                      ((fx n.1 * (fy n.2.1 * fz n.2.2)) /
                        (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz) ^ 2)) *
                      qAbsSum p.charges ^ 2 := by
                    have hfPos : 0 ≤ fx n.1 * (fy n.2.1 * fz n.2.2) := by
                      dsimp [fx, fy, fz]; positivity
                    have hkZpos : 0 < (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz) ^ 2 := by positivity
                    have hdiv :
                        (fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.normSq (recipKVec p.box n) ≤
                          (fx n.1 * (fy n.2.1 * fz n.2.2)) /
                            (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz) ^ 2 :=
                      div_le_div_of_nonneg_left hfPos hkZpos hk2
                    gcongr
                _ = slabZ n := by
                    dsimp [slabZ, Cz, tz]
                    simp [hzGt]
                    ring
            linarith
    have htsumLe := hsTail.tsum_le_tsum hPoint ((hsX.add hsY).add hsZ)
    rw [(hsX.add hsY).tsum_add hsZ, hsX.tsum_add hsY] at htsumLe
    have hXbd : (∑' n, slabX n) ≤ recipSlabBoundX p.box p.ke p.alpha (qAbsSum p.charges) kmax.1 := by
      dsimp [slabX]
      rw [tsum_mul_left, tsum_prod3_fun hstx hsfy hsfz
        (fun _ => by dsimp [tx, fx]; split_ifs <;> positivity)
        (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)]
      have htxBd := tsum_exp_neg_mul_sq_tail_le hcx kmax.1
      have hfyBd := tsum_exp_neg_mul_sq_int_le hcy
      have hfzBd := tsum_exp_neg_mul_sq_int_le hcz
      have htxNN : 0 ≤ ∑' m, tx m := tsum_nonneg fun _ => by dsimp [tx, fx]; split_ifs <;> positivity
      have hfyNN : 0 ≤ ∑' m, fy m := tsum_nonneg fun _ => (Real.exp_pos _).le
      have hfzNN : 0 ≤ ∑' m, fz m := tsum_nonneg fun _ => (Real.exp_pos _).le
      have hgtNN : 0 ≤ gaussTail1D cx kmax.1 := gaussTail1D_nonneg hcx kmax.1
      have hgsY : 0 ≤ gaussSum1D cy := gaussSum1D_nonneg hcy
      have hCxNN : 0 ≤ Cx := by dsimp [Cx]; positivity
      calc
        Cx * ((∑' mx, tx mx) * (∑' my, fy my) * (∑' mz, fz mz))
          ≤ Cx * (gaussTail1D cx kmax.1 * gaussSum1D cy * gaussSum1D cz) := by
            gcongr
        _ = recipSlabBoundX p.box p.ke p.alpha (qAbsSum p.charges) kmax.1 := by
            unfold recipSlabBoundX recipSlabOf
            dsimp [Cx, cx, cy, cz]
            ring
    have hYbd : (∑' n, slabY n) ≤ recipSlabBoundY p.box p.ke p.alpha (qAbsSum p.charges) kmax.2.1 := by
      dsimp [slabY]
      rw [tsum_mul_left, tsum_prod3_fun hsfx hsty hsfz
        (fun _ => (Real.exp_pos _).le)
        (fun _ => by dsimp [ty, fy]; split_ifs <;> positivity)
        (fun _ => (Real.exp_pos _).le)]
      have hfxBd := tsum_exp_neg_mul_sq_int_le hcx
      have htyBd := tsum_exp_neg_mul_sq_tail_le hcy kmax.2.1
      have hfzBd := tsum_exp_neg_mul_sq_int_le hcz
      have hfxNN : 0 ≤ ∑' m, fx m := tsum_nonneg fun _ => (Real.exp_pos _).le
      have htyNN : 0 ≤ ∑' m, ty m := tsum_nonneg fun _ => by dsimp [ty, fy]; split_ifs <;> positivity
      have hfzNN : 0 ≤ ∑' m, fz m := tsum_nonneg fun _ => (Real.exp_pos _).le
      have hgsX : 0 ≤ gaussSum1D cx := gaussSum1D_nonneg hcx
      have hgtNN : 0 ≤ gaussTail1D cy kmax.2.1 := gaussTail1D_nonneg hcy kmax.2.1
      have hCyNN : 0 ≤ Cy := by dsimp [Cy]; positivity
      calc
        Cy * ((∑' mx, fx mx) * (∑' my, ty my) * (∑' mz, fz mz))
          ≤ Cy * (gaussSum1D cx * gaussTail1D cy kmax.2.1 * gaussSum1D cz) := by
            gcongr
        _ = recipSlabBoundY p.box p.ke p.alpha (qAbsSum p.charges) kmax.2.1 := by
            unfold recipSlabBoundY recipSlabOf
            dsimp [Cy, cx, cy, cz]
            ring
    have hZbd : (∑' n, slabZ n) ≤ recipSlabBoundZ p.box p.ke p.alpha (qAbsSum p.charges) kmax.2.2 := by
      dsimp [slabZ]
      rw [tsum_mul_left, tsum_prod3_fun hsfx hsfy hstz
        (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
        (fun _ => by dsimp [tz, fz]; split_ifs <;> positivity)]
      have hfxBd := tsum_exp_neg_mul_sq_int_le hcx
      have hfyBd := tsum_exp_neg_mul_sq_int_le hcy
      have htzBd := tsum_exp_neg_mul_sq_tail_le hcz kmax.2.2
      have hfxNN : 0 ≤ ∑' m, fx m := tsum_nonneg fun _ => (Real.exp_pos _).le
      have hfyNN : 0 ≤ ∑' m, fy m := tsum_nonneg fun _ => (Real.exp_pos _).le
      have htzNN : 0 ≤ ∑' m, tz m := tsum_nonneg fun _ => by dsimp [tz, fz]; split_ifs <;> positivity
      have hgsX : 0 ≤ gaussSum1D cx := gaussSum1D_nonneg hcx
      have hgsY : 0 ≤ gaussSum1D cy := gaussSum1D_nonneg hcy
      have hCzNN : 0 ≤ Cz := by dsimp [Cz]; positivity
      calc
        Cz * ((∑' mx, fx mx) * (∑' my, fy my) * (∑' mz, tz mz))
          ≤ Cz * (gaussSum1D cx * gaussSum1D cy * gaussTail1D cz kmax.2.2) := by
            gcongr
        _ = recipSlabBoundZ p.box p.ke p.alpha (qAbsSum p.charges) kmax.2.2 := by
            unfold recipSlabBoundZ recipSlabOf
            dsimp [Cz, cx, cy, cz]
            ring
    unfold recipTruncBound
    linarith [htsumLe, hXbd, hYbd, hZbd]

private theorem abs_sin_cos_sub_cos_sin_le {N : ℕ} (q : Fin N → ℝ) (k : Vec3 ℝ)
    (r : Fin N → Vec3 ℝ) (i : Fin N) :
    |Real.sin (Vec3.dot k (r i)) * recipCosSum q k r -
        Real.cos (Vec3.dot k (r i)) * recipSinSum q k r| ≤
      qAbsSum q := by
  let a := Real.sin (Vec3.dot k (r i)) * recipCosSum q k r -
    Real.cos (Vec3.dot k (r i)) * recipSinSum q k r
  have hsq : a ^ 2 ≤ qAbsSum q ^ 2 := by
    have hid :
        a ^ 2 + (Real.cos (Vec3.dot k (r i)) * recipCosSum q k r +
            Real.sin (Vec3.dot k (r i)) * recipSinSum q k r) ^ 2 =
          (Real.sin (Vec3.dot k (r i)) ^ 2 + Real.cos (Vec3.dot k (r i)) ^ 2) *
            (recipCosSum q k r ^ 2 + recipSinSum q k r ^ 2) := by
      dsimp [a]
      ring
    have htrig : Real.sin (Vec3.dot k (r i)) ^ 2 + Real.cos (Vec3.dot k (r i)) ^ 2 = 1 :=
      Real.sin_sq_add_cos_sq _
    rw [htrig, one_mul] at hid
    have hnn : 0 ≤ (Real.cos (Vec3.dot k (r i)) * recipCosSum q k r +
        Real.sin (Vec3.dot k (r i)) * recipSinSum q k r) ^ 2 := sq_nonneg _
    have hcs := recipCosSin_sq_le q k r
    linarith
  change |a| ≤ qAbsSum q
  rw [abs_le]
  exact abs_le_of_sq_le_sq' hsq (qAbsSum_nonneg q)

/-- **S2B-10**: Reciprocal-space Ewald force truncation bound for `boxKVecs kmax.1 kmax.2.1 kmax.2.2`. -/
theorem ewaldRecipTailForce_bound {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ) (i : Fin N)
    (kmax : ℕ × ℕ × ℕ) (hbox : p.box.pos) (hke : 0 ≤ p.ke) (halpha : 0 < p.alpha)
    (hk : p.kVecs = boxKVecs kmax.1 kmax.2.1 kmax.2.2) :
    ‖ewaldRecipInfiniteForce p r i - ewaldRecipForce p r i‖ ≤
      recipTailForceBound p.box p.ke p.alpha |p.charges i| (qAbsSum p.charges) kmax := by
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hvol : 0 < PBC.Box.volume p.box := mul_pos (mul_pos hxL hyL) hzL
  let kMin := min (2 * Real.pi / p.box.lx) (min (2 * Real.pi / p.box.ly) (2 * Real.pi / p.box.lz))
  have hkMinPos : 0 < kMin := by positivity
  let cx := (Real.pi / (p.box.lx * p.alpha)) ^ 2
  let cy := (Real.pi / (p.box.ly * p.alpha)) ^ 2
  let cz := (Real.pi / (p.box.lz * p.alpha)) ^ 2
  have hcx : 0 < cx := by positivity
  have hcy : 0 < cy := by positivity
  have hcz : 0 < cz := by positivity
  let fx := fun mx : ℤ => Real.exp (-cx * (mx : ℝ) ^ 2)
  let fy := fun my : ℤ => Real.exp (-cy * (my : ℝ) ^ 2)
  let fz := fun mz : ℤ => Real.exp (-cz * (mz : ℝ) ^ 2)
  have hsfx := summable_exp_neg_mul_sq_int hcx
  have hsfy := summable_exp_neg_mul_sq_int hcy
  have hsfz := summable_exp_neg_mul_sq_int hcz
  have hsG := summable_prod3_fun hsfx hsfy hsfz
    (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
  have hTermNorm : ∀ n : ℤ × ℤ × ℤ,
      ‖ewaldRecipTermForce p n r i‖ ≤
        (if n = (0, 0, 0) then 0 else
          2 * p.ke * (2 * Real.pi / PBC.Box.volume p.box) * |p.charges i| * qAbsSum p.charges *
            ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n))) := by
    intro n
    unfold ewaldRecipTermForce recipWeight
    by_cases h0 : n = (0, 0, 0)
    · simp [h0]
    · simp only [h0, ite_false]
      have hk2Pos : 0 < Vec3.normSq (recipKVec p.box n) := recipKVec_normSq_ge_min hbox h0
      have hkNormPos : 0 < Vec3.norm (recipKVec p.box n) := by
        unfold Vec3.norm; exact Real.sqrt_pos.2 hk2Pos
      rw [norm_smul, Real.norm_eq_abs, Vec3.norm_eq_norm]
      have hphase := abs_sin_cos_sub_cos_sin_le p.charges (recipKVec p.box n) r i
      have hexpEq := recipKVec_normSq_exp_eq p.box p.alpha n
      have hwtNN : 0 ≤ (2 * Real.pi / PBC.Box.volume p.box) *
          (Real.exp (-Vec3.normSq (recipKVec p.box n) / (4 * p.alpha ^ 2)) /
            Vec3.normSq (recipKVec p.box n)) := by positivity
      rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (by positivity : 0 ≤ 2 * p.ke),
        abs_of_nonneg hwtNN]
      have hmulNorm :
          2 * p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
              (Real.exp (-Vec3.normSq (recipKVec p.box n) / (4 * p.alpha ^ 2)) /
                Vec3.normSq (recipKVec p.box n))) * |p.charges i| * qAbsSum p.charges *
              Vec3.norm (recipKVec p.box n) =
            2 * p.ke * (2 * Real.pi / PBC.Box.volume p.box) * |p.charges i| * qAbsSum p.charges *
              ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n)) := by
        rw [hexpEq, Vec3.normSq_eq_norm_sq, Vec3.norm_eq_norm]
        dsimp [fx, fy, fz, cx, cy, cz]
        field_simp [hkNormPos.ne']
      calc
        2 * p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
              (Real.exp (-Vec3.normSq (recipKVec p.box n) / (4 * p.alpha ^ 2)) /
                Vec3.normSq (recipKVec p.box n))) * |p.charges i| *
            |Real.sin (Vec3.dot (recipKVec p.box n) (r i)) * recipCosSum p.charges (recipKVec p.box n) r -
              Real.cos (Vec3.dot (recipKVec p.box n) (r i)) * recipSinSum p.charges (recipKVec p.box n) r| *
            Vec3.norm (recipKVec p.box n)
          ≤ 2 * p.ke * ((2 * Real.pi / PBC.Box.volume p.box) *
              (Real.exp (-Vec3.normSq (recipKVec p.box n) / (4 * p.alpha ^ 2)) /
                Vec3.normSq (recipKVec p.box n))) * |p.charges i| * qAbsSum p.charges *
              Vec3.norm (recipKVec p.box n) := by
            gcongr
        _ = 2 * p.ke * (2 * Real.pi / PBC.Box.volume p.box) * |p.charges i| * qAbsSum p.charges *
              ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n)) := hmulNorm
  let prefF := 2 * p.ke * (2 * Real.pi / PBC.Box.volume p.box) * |p.charges i| * qAbsSum p.charges
  have hq1NN : 0 ≤ qAbsSum p.charges := qAbsSum_nonneg p.charges
  have hprefFNN : 0 ≤ prefF := by dsimp [prefF]; positivity
  let Cf := prefF / kMin
  have hNormBdCf : ∀ n : ℤ × ℤ × ℤ, ‖ewaldRecipTermForce p n r i‖ ≤ Cf * (fx n.1 * (fy n.2.1 * fz n.2.2)) := by
    intro n
    refine (hTermNorm n).trans ?_
    by_cases h0 : n = (0, 0, 0)
    · simp only [h0, ite_true]
      dsimp [Cf, prefF, fx, fy, fz]
      positivity
    · simp only [h0, ite_false]
      have hnz : n.1 ≠ 0 ∨ n.2.1 ≠ 0 ∨ n.2.2 ≠ 0 := by
        by_contra h
        push Not at h
        apply h0
        ext <;> simp [h]
      have hkGe : kMin ≤ Vec3.norm (recipKVec p.box n) := by
        have hk2Ge : kMin ^ 2 ≤ Vec3.normSq (recipKVec p.box n) := by
          rcases hnz with h1 | h2 | h3
          · have hsq1 : kMin ^ 2 ≤ (2 * Real.pi / p.box.lx) ^ 2 :=
              sq_le_sq' (by linarith [hkMinPos, show (0 : ℝ) < 2 * Real.pi / p.box.lx by positivity])
                (min_le_left _ _)
            have hx := recipKVec_normSq_ge_axis_x p.box hbox (k := 0) (by simpa using abs_pos.2 h1)
            simp only [Nat.zero_add, Nat.cast_one, mul_one] at hx
            exact hsq1.trans hx
          · have hsq2 : kMin ^ 2 ≤ (2 * Real.pi / p.box.ly) ^ 2 :=
              sq_le_sq' (by linarith [hkMinPos, show (0 : ℝ) < 2 * Real.pi / p.box.ly by positivity])
                ((min_le_right _ _).trans (min_le_left _ _))
            have hy := recipKVec_normSq_ge_axis_y p.box hbox (k := 0) (by simpa using abs_pos.2 h2)
            simp only [Nat.zero_add, Nat.cast_one, mul_one] at hy
            exact hsq2.trans hy
          · have hsq3 : kMin ^ 2 ≤ (2 * Real.pi / p.box.lz) ^ 2 :=
              sq_le_sq' (by linarith [hkMinPos, show (0 : ℝ) < 2 * Real.pi / p.box.lz by positivity])
                ((min_le_right _ _).trans (min_le_right _ _))
            have hz := recipKVec_normSq_ge_axis_z p.box hbox (k := 0) (by simpa using abs_pos.2 h3)
            simp only [Nat.zero_add, Nat.cast_one, mul_one] at hz
            exact hsq3.trans hz
        unfold Vec3.norm
        exact Real.le_sqrt_of_sq_le hk2Ge
      have hfPos : 0 ≤ fx n.1 * (fy n.2.1 * fz n.2.2) := by dsimp [fx, fy, fz]; positivity
      have hdiv : (fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n) ≤
          (fx n.1 * (fy n.2.1 * fz n.2.2)) / kMin :=
        div_le_div_of_nonneg_left hfPos hkMinPos hkGe
      calc
        prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n))
          ≤ prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) / kMin) :=
            mul_le_mul_of_nonneg_left hdiv hprefFNN
        _ = Cf * (fx n.1 * (fy n.2.1 * fz n.2.2)) := by dsimp [Cf]; ring
  have hsForce : Summable (fun n : ℤ × ℤ × ℤ => ewaldRecipTermForce p n r i) :=
    Summable.of_norm_bounded (hsG.mul_left Cf) hNormBdCf
  let sFin : Finset (ℤ × ℤ × ℤ) := (boxKVecs kmax.1 kmax.2.1 kmax.2.2).toFinset
  have hfinEq : ewaldRecipForce p r i = ∑ n ∈ sFin, ewaldRecipTermForce p n r i := by
    unfold ewaldRecipForce
    rw [hk, List.sum_toFinset _ (boxKVecs_nodup kmax.1 kmax.2.1 kmax.2.2)]
  have hsplit := hsForce.sum_add_tsum_compl (s := sFin)
  have hsubEq :
      ewaldRecipInfiniteForce p r i - ewaldRecipForce p r i =
        ∑' n : ℤ × ℤ × ℤ, if n ∈ sFin then 0 else ewaldRecipTermForce p n r i := by
    unfold ewaldRecipInfiniteForce
    rw [hfinEq, ← hsplit]
    have hcomp :
        (∑' x : ↥(sFinᶜ : Set (ℤ × ℤ × ℤ)), ewaldRecipTermForce p x.1 r i) =
          ∑' n : ℤ × ℤ × ℤ, if n ∈ sFin then 0 else ewaldRecipTermForce p n r i := by
      have heq := tsum_subtype (sFinᶜ : Set (ℤ × ℤ × ℤ)) (fun n => ewaldRecipTermForce p n r i)
      rw [heq]
      refine tsum_congr fun n => ?_
      change Set.indicator (sFinᶜ) (fun n => ewaldRecipTermForce p n r i) n = _
      rw [Set.indicator_apply]
      simp
    have hsub := add_sub_cancel_left (∑ n ∈ sFin, ewaldRecipTermForce p n r i)
      (∑' x : ↥(sFinᶜ : Set (ℤ × ℤ × ℤ)), ewaldRecipTermForce p x.1 r i)
    rw [hsub, hcomp]
  rw [hsubEq]
  let tailVec : ℤ × ℤ × ℤ → Vec3 ℝ := fun n => if n ∈ sFin then 0 else ewaldRecipTermForce p n r i
  have hsTailNorm : Summable (fun n : ℤ × ℤ × ℤ => ‖tailVec n‖) := by
    refine Summable.of_nonneg_of_le (fun _ => norm_nonneg _) (fun n => ?_) (hsG.mul_left Cf)
    dsimp [tailVec]
    split_ifs
    · simp only [norm_zero]; dsimp [Cf, prefF, fx, fy, fz]; positivity
    · exact hNormBdCf n
  have hnormTsum := norm_tsum_le_tsum_norm hsTailNorm
  let tx := fun mx : ℤ => if (kmax.1 : ℤ) < |mx| then fx mx else 0
  let ty := fun my : ℤ => if (kmax.2.1 : ℤ) < |my| then fy my else 0
  let tz := fun mz : ℤ => if (kmax.2.2 : ℤ) < |mz| then fz mz else 0
  have hstx : Summable tx := Summable.of_norm_bounded hsfx fun m => by
    dsimp [tx, fx]; split_ifs <;> simp [(Real.exp_pos _).le]
  have hsty : Summable ty := Summable.of_norm_bounded hsfy fun m => by
    dsimp [ty, fy]; split_ifs <;> simp [(Real.exp_pos _).le]
  have hstz : Summable tz := Summable.of_norm_bounded hsfz fun m => by
    dsimp [tz, fz]; split_ifs <;> simp [(Real.exp_pos _).le]
  let Cx := prefF / (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx)
  let Cy := prefF / (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly)
  let Cz := prefF / (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz)
  let slabX : ℤ × ℤ × ℤ → ℝ := fun n => Cx * (tx n.1 * (fy n.2.1 * fz n.2.2))
  let slabY : ℤ × ℤ × ℤ → ℝ := fun n => Cy * (fx n.1 * (ty n.2.1 * fz n.2.2))
  let slabZ : ℤ × ℤ × ℤ → ℝ := fun n => Cz * (fx n.1 * (fy n.2.1 * tz n.2.2))
  have hsX : Summable slabX := (summable_prod3_fun hstx hsfy hsfz
    (fun _ => by dsimp [tx, fx]; split_ifs <;> positivity)
    (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)).mul_left Cx
  have hsY : Summable slabY := (summable_prod3_fun hsfx hsty hsfz
    (fun _ => (Real.exp_pos _).le)
    (fun _ => by dsimp [ty, fy]; split_ifs <;> positivity)
    (fun _ => (Real.exp_pos _).le)).mul_left Cy
  have hsZ : Summable slabZ := (summable_prod3_fun hsfx hsfy hstz
    (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
    (fun _ => by dsimp [tz, fz]; split_ifs <;> positivity)).mul_left Cz
  have hPoint : ∀ n : ℤ × ℤ × ℤ, ‖tailVec n‖ ≤ slabX n + slabY n + slabZ n := by
    intro n
    have hXnn : 0 ≤ slabX n := by dsimp [slabX, Cx, prefF, tx, fx, fy, fz]; split_ifs <;> positivity
    have hYnn : 0 ≤ slabY n := by dsimp [slabY, Cy, prefF, fx, ty, fy, fz]; split_ifs <;> positivity
    have hZnn : 0 ≤ slabZ n := by dsimp [slabZ, Cz, prefF, fx, fy, tz, fz]; split_ifs <;> positivity
    dsimp [tailVec]
    by_cases hmem : n ∈ sFin
    · simp only [hmem, ite_true, norm_zero]; linarith [hXnn, hYnn, hZnn]
    · simp only [hmem, ite_false]
      by_cases h0 : n = (0, 0, 0)
      · have hzero : ‖ewaldRecipTermForce p n r i‖ ≤ 0 := by
          simpa [h0] using hTermNorm n
        linarith [hzero, hXnn, hYnn, hZnn]
      · have hnotMem : n ∉ boxKVecs kmax.1 kmax.2.1 kmax.2.2 := by simpa [sFin] using hmem
        rw [mem_boxKVecs_iff] at hnotMem
        have hslab : (kmax.1 : ℤ) < |n.1| ∨ (kmax.2.1 : ℤ) < |n.2.1| ∨ (kmax.2.2 : ℤ) < |n.2.2| := by
          by_contra h; push Not at h; exact hnotMem ⟨h0, h.1, h.2.1, h.2.2⟩
        have htn := hTermNorm n
        simp only [h0, ite_false] at htn
        have hfPos : 0 ≤ fx n.1 * (fy n.2.1 * fz n.2.2) := by dsimp [fx, fy, fz]; positivity
        rcases hslab with hxGt | hyGt | hzGt
        · have hkXpos : 0 < 2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx := by positivity
          have hkGe : 2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx ≤ Vec3.norm (recipKVec p.box n) := by
            unfold Vec3.norm
            exact Real.le_sqrt_of_sq_le (recipKVec_normSq_ge_axis_x p.box hbox hxGt)
          have hdiv : (fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n) ≤
              (fx n.1 * (fy n.2.1 * fz n.2.2)) / (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx) :=
            div_le_div_of_nonneg_left hfPos hkXpos hkGe
          have hleX : ‖ewaldRecipTermForce p n r i‖ ≤ slabX n := by
            refine htn.trans ?_
            calc
              prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n))
                ≤ prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) /
                    (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx)) :=
                  mul_le_mul_of_nonneg_left hdiv hprefFNN
              _ = slabX n := by dsimp [slabX, Cx, tx]; simp [hxGt]; ring
          linarith
        · have hkYpos : 0 < 2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly := by positivity
          have hkGe : 2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly ≤ Vec3.norm (recipKVec p.box n) := by
            unfold Vec3.norm
            exact Real.le_sqrt_of_sq_le (recipKVec_normSq_ge_axis_y p.box hbox hyGt)
          have hdiv : (fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n) ≤
              (fx n.1 * (fy n.2.1 * fz n.2.2)) / (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly) :=
            div_le_div_of_nonneg_left hfPos hkYpos hkGe
          have hleY : ‖ewaldRecipTermForce p n r i‖ ≤ slabY n := by
            refine htn.trans ?_
            calc
              prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n))
                ≤ prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) /
                    (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly)) :=
                  mul_le_mul_of_nonneg_left hdiv hprefFNN
              _ = slabY n := by dsimp [slabY, Cy, ty]; simp [hyGt]; ring
          linarith
        · have hkZpos : 0 < 2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz := by positivity
          have hkGe : 2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz ≤ Vec3.norm (recipKVec p.box n) := by
            unfold Vec3.norm
            exact Real.le_sqrt_of_sq_le (recipKVec_normSq_ge_axis_z p.box hbox hzGt)
          have hdiv : (fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n) ≤
              (fx n.1 * (fy n.2.1 * fz n.2.2)) / (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz) :=
            div_le_div_of_nonneg_left hfPos hkZpos hkGe
          have hleZ : ‖ewaldRecipTermForce p n r i‖ ≤ slabZ n := by
            refine htn.trans ?_
            calc
              prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) / Vec3.norm (recipKVec p.box n))
                ≤ prefF * ((fx n.1 * (fy n.2.1 * fz n.2.2)) /
                    (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz)) :=
                  mul_le_mul_of_nonneg_left hdiv hprefFNN
              _ = slabZ n := by dsimp [slabZ, Cz, tz]; simp [hzGt]; ring
          linarith
  have htsumLe := hsTailNorm.tsum_le_tsum hPoint ((hsX.add hsY).add hsZ)
  rw [(hsX.add hsY).tsum_add hsZ, hsX.tsum_add hsY] at htsumLe
  have hXbd : (∑' n, slabX n) ≤
      Cx * (gaussTail1D cx kmax.1 * gaussSum1D cy * gaussSum1D cz) := by
    dsimp [slabX]
    rw [tsum_mul_left, tsum_prod3_fun hstx hsfy hsfz
      (fun _ => by dsimp [tx, fx]; split_ifs <;> positivity)
      (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)]
    have htxBd := tsum_exp_neg_mul_sq_tail_le hcx kmax.1
    have hfyBd := tsum_exp_neg_mul_sq_int_le hcy
    have hfzBd := tsum_exp_neg_mul_sq_int_le hcz
    have htxNN : 0 ≤ ∑' m, tx m := tsum_nonneg fun _ => by dsimp [tx, fx]; split_ifs <;> positivity
    have hfyNN : 0 ≤ ∑' m, fy m := tsum_nonneg fun _ => (Real.exp_pos _).le
    have hfzNN : 0 ≤ ∑' m, fz m := tsum_nonneg fun _ => (Real.exp_pos _).le
    have hgtNN : 0 ≤ gaussTail1D cx kmax.1 := gaussTail1D_nonneg hcx kmax.1
    have hgsY : 0 ≤ gaussSum1D cy := gaussSum1D_nonneg hcy
    have hCxNN : 0 ≤ Cx := by dsimp [Cx, prefF]; positivity
    gcongr
  have hYbd : (∑' n, slabY n) ≤
      Cy * (gaussSum1D cx * gaussTail1D cy kmax.2.1 * gaussSum1D cz) := by
    dsimp [slabY]
    rw [tsum_mul_left, tsum_prod3_fun hsfx hsty hsfz
      (fun _ => (Real.exp_pos _).le)
      (fun _ => by dsimp [ty, fy]; split_ifs <;> positivity)
      (fun _ => (Real.exp_pos _).le)]
    have hfxBd := tsum_exp_neg_mul_sq_int_le hcx
    have htyBd := tsum_exp_neg_mul_sq_tail_le hcy kmax.2.1
    have hfzBd := tsum_exp_neg_mul_sq_int_le hcz
    have hfxNN : 0 ≤ ∑' m, fx m := tsum_nonneg fun _ => (Real.exp_pos _).le
    have htyNN : 0 ≤ ∑' m, ty m := tsum_nonneg fun _ => by dsimp [ty, fy]; split_ifs <;> positivity
    have hfzNN : 0 ≤ ∑' m, fz m := tsum_nonneg fun _ => (Real.exp_pos _).le
    have hgsX : 0 ≤ gaussSum1D cx := gaussSum1D_nonneg hcx
    have hgtNN : 0 ≤ gaussTail1D cy kmax.2.1 := gaussTail1D_nonneg hcy kmax.2.1
    have hCyNN : 0 ≤ Cy := by dsimp [Cy, prefF]; positivity
    gcongr
  have hZbd : (∑' n, slabZ n) ≤
      Cz * (gaussSum1D cx * gaussSum1D cy * gaussTail1D cz kmax.2.2) := by
    dsimp [slabZ]
    rw [tsum_mul_left, tsum_prod3_fun hsfx hsfy hstz
      (fun _ => (Real.exp_pos _).le) (fun _ => (Real.exp_pos _).le)
      (fun _ => by dsimp [tz, fz]; split_ifs <;> positivity)]
    have hfxBd := tsum_exp_neg_mul_sq_int_le hcx
    have hfyBd := tsum_exp_neg_mul_sq_int_le hcy
    have htzBd := tsum_exp_neg_mul_sq_tail_le hcz kmax.2.2
    have hfxNN : 0 ≤ ∑' m, fx m := tsum_nonneg fun _ => (Real.exp_pos _).le
    have hfyNN : 0 ≤ ∑' m, fy m := tsum_nonneg fun _ => (Real.exp_pos _).le
    have htzNN : 0 ≤ ∑' m, tz m := tsum_nonneg fun _ => by dsimp [tz, fz]; split_ifs <;> positivity
    have hgsX : 0 ≤ gaussSum1D cx := gaussSum1D_nonneg hcx
    have hgsY : 0 ≤ gaussSum1D cy := gaussSum1D_nonneg hcy
    have hCzNN : 0 ≤ Cz := by dsimp [Cz, prefF]; positivity
    gcongr
  refine hnormTsum.trans (htsumLe.trans ?_)
  unfold recipTailForceBound
  calc
    (∑' n, slabX n) + (∑' n, slabY n) + (∑' n, slabZ n)
      ≤ Cx * (gaussTail1D cx kmax.1 * gaussSum1D cy * gaussSum1D cz) +
          Cy * (gaussSum1D cx * gaussTail1D cy kmax.2.1 * gaussSum1D cz) +
          Cz * (gaussSum1D cx * gaussSum1D cy * gaussTail1D cz kmax.2.2) := by
        linarith
    _ = 2 * p.ke * (2 * Real.pi / PBC.Box.volume p.box) * |p.charges i| * qAbsSum p.charges *
          (gaussTail1D cx kmax.1 * gaussSum1D cy * gaussSum1D cz /
              (2 * Real.pi * ((kmax.1 + 1 : ℕ) : ℝ) / p.box.lx) +
            gaussSum1D cx * gaussTail1D cy kmax.2.1 * gaussSum1D cz /
              (2 * Real.pi * ((kmax.2.1 + 1 : ℕ) : ℝ) / p.box.ly) +
            gaussSum1D cx * gaussSum1D cy * gaussTail1D cz kmax.2.2 /
              (2 * Real.pi * ((kmax.2.2 + 1 : ℕ) : ℝ) / p.box.lz)) := by
        dsimp [Cx, Cy, Cz, prefF, cx, cy, cz]
        ring

/-! ### 5. Certified Parameter Selector `chooseEwaldParams` & Executable `Float` Mirror -/

noncomputable def chooseAlpha (ke rc q1 q2 tol : ℝ) : ℝ :=
  if q1 ≤ 0 ∨ ke ≤ 0 then
    1 / rc
  else
    let cReal := (ke / (2 * Real.sqrt Real.pi * rc)) *
      (max 0 ((q1 ^ 2 - q2) / 2) + (18 / 5 : ℝ) * q1 ^ 2)
    let aVal := max (Real.exp 4) (2 * cReal / tol)
    Real.sqrt (Real.log aVal) / rc

theorem chooseAlpha_pos {ke rc q1 q2 tol : ℝ} (hrc : 0 < rc) :
    0 < chooseAlpha ke rc q1 q2 tol := by
  unfold chooseAlpha
  split_ifs
  · positivity
  · let cReal := (ke / (2 * Real.sqrt Real.pi * rc)) *
      (max 0 ((q1 ^ 2 - q2) / 2) + (18 / 5 : ℝ) * q1 ^ 2)
    have ha : Real.exp 4 ≤ max (Real.exp 4) (2 * cReal / tol) := le_max_left _ _
    have hlog : 4 ≤ Real.log (max (Real.exp 4) (2 * cReal / tol)) := by
      have hexp : 0 < Real.exp 4 := Real.exp_pos 4
      calc
        (4 : ℝ) = Real.log (Real.exp 4) := (Real.log_exp 4).symm
        _ ≤ Real.log (max (Real.exp 4) (2 * cReal / tol)) := Real.log_le_log hexp ha
    have hsqrt : 0 < Real.sqrt (Real.log (max (Real.exp 4) (2 * cReal / tol))) :=
      Real.sqrt_pos.2 (by linarith)
    exact div_pos hsqrt hrc

private theorem real_exp_four_ge_42 : (42 : ℝ) ≤ Real.exp 4 := by
  have h := Real.sum_le_exp_of_nonneg (by positivity : (0 : ℝ) ≤ 4) 6
  simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, zero_add] at h
  norm_num [Nat.factorial] at h
  linarith

private theorem realFullBound_nonneg {box : PBC.Box ℝ} {ke alpha rc q1 q2 : ℝ}
    (hbox : box.pos) (hke : 0 ≤ ke) (halpha : 0 < alpha) (hrc : 0 < rc)
    (_hq1 : 0 ≤ q1) (hq2 : q2 ≤ q1 ^ 2) :
    0 ≤ realFullBound box ke alpha rc q1 q2 := by
  unfold realFullBound
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hm0 := realM0Bound_nonneg hke halpha hrc hq2
  have hbx : 0 < (alpha * box.lx / 2) ^ 2 := by positivity
  have hby : 0 < (alpha * box.ly / 2) ^ 2 := by positivity
  have hbz : 0 < (alpha * box.lz / 2) ^ 2 := by positivity
  have htx := latticeTail1D_nonneg hbx
  have hty := latticeTail1D_nonneg hby
  have htz := latticeTail1D_nonneg hbz
  have h12 : 1 ≤ (1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
      (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) := by
    have : 1 + 0 ≤ (1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
        (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) := by nlinarith
    linarith
  have hprod : 1 ≤ (1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
      (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) *
      (1 + latticeTail1D ((alpha * box.lz / 2) ^ 2)) := by
    nlinarith
  have hdiff : 0 ≤ (1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
      (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) *
      (1 + latticeTail1D ((alpha * box.lz / 2) ^ 2)) - 1 := by linarith
  positivity

theorem realFullBound_le_of_x_ge_two {box : PBC.Box ℝ} {ke rc q1 q2 alpha x : ℝ}
    (hbox : box.pos) (hke : 0 ≤ ke) (hrc : 0 < rc)
    (hrcx : rc ≤ box.lx / 2) (hrcy : rc ≤ box.ly / 2) (hrcz : rc ≤ box.lz / 2)
    (_hq1 : 0 ≤ q1) (hq2 : q2 ≤ q1 ^ 2)
    (hxGe2 : 2 ≤ x) (halphaPos : 0 < alpha) (harEq : alpha * rc = x)
    (hexpLeExp4 : Real.exp (-((alpha * rc) ^ 2)) ≤ 1 / 42) :
    realFullBound box ke alpha rc q1 q2 ≤
      (ke / (2 * Real.sqrt Real.pi * rc)) *
        (max 0 ((q1 ^ 2 - q2) / 2) + (18 / 5 : ℝ) * q1 ^ 2) *
        Real.exp (-((alpha * rc) ^ 2)) := by
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hxSq : 4 ≤ x ^ 2 := by nlinarith
  have hAxisTail : ∀ {L : ℝ}, rc ≤ L / 2 →
      latticeTail1D ((alpha * L / 2) ^ 2) ≤ (9 / 4 : ℝ) * Real.exp (-((alpha * rc) ^ 2)) := by
    intro L hrcL
    have hleL : x ≤ alpha * L / 2 := by
      rw [← harEq, mul_div_assoc]
      exact mul_le_mul_of_nonneg_left hrcL halphaPos.le
    have hbGe : x ^ 2 ≤ (alpha * L / 2) ^ 2 := sq_le_sq' (by linarith) hleL
    have hbGe4 : 4 ≤ (alpha * L / 2) ^ 2 := by linarith
    unfold latticeTail1D
    have hexpB : Real.exp (-((alpha * L / 2) ^ 2)) ≤ Real.exp (-((alpha * rc) ^ 2)) := by
      rw [harEq]
      exact Real.exp_le_exp.2 (by linarith)
    have hfacB : 1 + 1 / (2 * (alpha * L / 2) ^ 2) ≤ 9 / 8 := by
      have hinv : 1 / (2 * (alpha * L / 2) ^ 2) ≤ 1 / 8 :=
        one_div_le_one_div_of_le (by norm_num) (by linarith)
      linarith
    have hfNN : 0 ≤ 1 + 1 / (2 * (alpha * L / 2) ^ 2) := by positivity
    calc
      2 * Real.exp (-((alpha * L / 2) ^ 2)) * (1 + 1 / (2 * (alpha * L / 2) ^ 2))
        ≤ 2 * Real.exp (-((alpha * rc) ^ 2)) * (9 / 8) :=
          mul_le_mul (mul_le_mul_of_nonneg_left hexpB (by norm_num)) hfacB hfNN (by positivity)
      _ = (9 / 4 : ℝ) * Real.exp (-((alpha * rc) ^ 2)) := by ring
  have hTx := hAxisTail hrcx
  have hTy := hAxisTail hrcy
  have hTz := hAxisTail hrcz
  let u := (9 / 4 : ℝ) * Real.exp (-((alpha * rc) ^ 2))
  have huNN : 0 ≤ u := by dsimp [u]; positivity
  have huMax : u ≤ 3 / 56 := by dsimp [u]; linarith
  have hbxPos : 0 < (alpha * box.lx / 2) ^ 2 := by positivity
  have hbyPos : 0 < (alpha * box.ly / 2) ^ 2 := by positivity
  have hbzPos : 0 < (alpha * box.lz / 2) ^ 2 := by positivity
  have hTxNN : 0 ≤ latticeTail1D ((alpha * box.lx / 2) ^ 2) := latticeTail1D_nonneg hbxPos
  have hTyNN : 0 ≤ latticeTail1D ((alpha * box.ly / 2) ^ 2) := latticeTail1D_nonneg hbyPos
  have hTzNN : 0 ≤ latticeTail1D ((alpha * box.lz / 2) ^ 2) := latticeTail1D_nonneg hbzPos
  have hProdLe :
      (1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
          (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) *
          (1 + latticeTail1D ((alpha * box.lz / 2) ^ 2)) - 1 ≤
        (36 / 5 : ℝ) * Real.exp (-((alpha * rc) ^ 2)) := by
    have hTxU : 1 + latticeTail1D ((alpha * box.lx / 2) ^ 2) ≤ 1 + u := by
      dsimp [u]; linarith [hTx]
    have hTyU : 1 + latticeTail1D ((alpha * box.ly / 2) ^ 2) ≤ 1 + u := by
      dsimp [u]; linarith [hTy]
    have hTzU : 1 + latticeTail1D ((alpha * box.lz / 2) ^ 2) ≤ 1 + u := by
      dsimp [u]; linarith [hTz]
    have h12 : (1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
          (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) ≤ (1 + u) * (1 + u) :=
      mul_le_mul hTxU hTyU (by linarith) (by linarith)
    have h1 :
        (1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
            (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) *
            (1 + latticeTail1D ((alpha * box.lz / 2) ^ 2)) ≤ (1 + u) ^ 3 := by
      have h123 := mul_le_mul h12 hTzU (by linarith) (by nlinarith)
      exact h123.trans_eq (by ring)
    have h2 : (1 + u) ^ 3 - 1 = u * (3 + 3 * u + u ^ 2) := by ring
    have hu2 : u ^ 2 ≤ (3 / 56 : ℝ) ^ 2 := sq_le_sq' (by linarith) huMax
    have h3 : 3 + 3 * u + u ^ 2 ≤ 16 / 5 := by linarith
    have h4 : u * (3 + 3 * u + u ^ 2) ≤ (9 / 4 * (16 / 5)) * Real.exp (-((alpha * rc) ^ 2)) := by
      calc
        u * (3 + 3 * u + u ^ 2) ≤ u * (16 / 5) := mul_le_mul_of_nonneg_left h3 huNN
        _ = (9 / 4 * (16 / 5)) * Real.exp (-((alpha * rc) ^ 2)) := by dsimp [u]; ring
    have h5 : (9 / 4 * (16 / 5) : ℝ) = 36 / 5 := by norm_num
    linarith
  have hDenGe : 2 * Real.sqrt Real.pi * rc ≤ Real.sqrt Real.pi * alpha * rc ^ 2 := by
    have hfac : Real.sqrt Real.pi * alpha * rc ^ 2 = (Real.sqrt Real.pi * rc) * (alpha * rc) := by ring
    rw [hfac, harEq]
    have hprNN : 0 ≤ Real.sqrt Real.pi * rc := by positivity
    calc
      2 * Real.sqrt Real.pi * rc = (Real.sqrt Real.pi * rc) * 2 := by ring
      _ ≤ (Real.sqrt Real.pi * rc) * x := mul_le_mul_of_nonneg_left hxGe2 hprNN
  have hDenPos0 : 0 < 2 * Real.sqrt Real.pi * rc := by positivity
  have hInvDen :
      1 / (Real.sqrt Real.pi * alpha * rc ^ 2) ≤ 1 / (2 * Real.sqrt Real.pi * rc) :=
    one_div_le_one_div_of_le hDenPos0 hDenGe
  have hePos : 0 ≤ Real.exp (-((alpha * rc) ^ 2)) := (Real.exp_pos _).le
  have hm0Bound :
      realM0Bound ke alpha rc q1 q2 ≤
        (ke / (2 * Real.sqrt Real.pi * rc)) * max 0 ((q1 ^ 2 - q2) / 2) *
          Real.exp (-((alpha * rc) ^ 2)) := by
    unfold realM0Bound
    have hqdiff : (q1 ^ 2 - q2) / 2 ≤ max 0 ((q1 ^ 2 - q2) / 2) := le_max_right _ _
    have hq1diff : 0 ≤ (q1 ^ 2 - q2) / 2 := by linarith
    have h1 : ke * ((q1 ^ 2 - q2) / 2) * Real.exp (-((alpha * rc) ^ 2)) ≤
        ke * max 0 ((q1 ^ 2 - q2) / 2) * Real.exp (-((alpha * rc) ^ 2)) :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hqdiff hke) hePos
    calc
      ke * ((q1 ^ 2 - q2) / 2) *
          (Real.exp (-((alpha * rc) ^ 2)) / (Real.sqrt Real.pi * alpha * rc ^ 2))
        = ke * ((q1 ^ 2 - q2) / 2) * Real.exp (-((alpha * rc) ^ 2)) *
            (1 / (Real.sqrt Real.pi * alpha * rc ^ 2)) := by ring
      _ ≤ ke * max 0 ((q1 ^ 2 - q2) / 2) * Real.exp (-((alpha * rc) ^ 2)) *
            (1 / (2 * Real.sqrt Real.pi * rc)) :=
          mul_le_mul h1 hInvDen (by positivity) (by positivity)
      _ = (ke / (2 * Real.sqrt Real.pi * rc)) * max 0 ((q1 ^ 2 - q2) / 2) *
            Real.exp (-((alpha * rc) ^ 2)) := by ring
  have hlatBound :
      ke * (q1 ^ 2 / 2) *
          (((1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
              (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) *
              (1 + latticeTail1D ((alpha * box.lz / 2) ^ 2)) - 1) /
            (Real.sqrt Real.pi * alpha * rc ^ 2)) ≤
        (ke / (2 * Real.sqrt Real.pi * rc)) * ((18 / 5 : ℝ) * q1 ^ 2) *
          Real.exp (-((alpha * rc) ^ 2)) := by
    have hdenPos : 0 < Real.sqrt Real.pi * alpha * rc ^ 2 := by positivity
    have hdivProd :
        ((1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
            (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) *
            (1 + latticeTail1D ((alpha * box.lz / 2) ^ 2)) - 1) /
          (Real.sqrt Real.pi * alpha * rc ^ 2) ≤
        ((36 / 5 : ℝ) * Real.exp (-((alpha * rc) ^ 2))) / (Real.sqrt Real.pi * alpha * rc ^ 2) :=
      div_le_div_of_nonneg_right hProdLe hdenPos.le
    calc
      ke * (q1 ^ 2 / 2) *
          (((1 + latticeTail1D ((alpha * box.lx / 2) ^ 2)) *
              (1 + latticeTail1D ((alpha * box.ly / 2) ^ 2)) *
              (1 + latticeTail1D ((alpha * box.lz / 2) ^ 2)) - 1) /
            (Real.sqrt Real.pi * alpha * rc ^ 2))
        ≤ ke * (q1 ^ 2 / 2) *
            (((36 / 5 : ℝ) * Real.exp (-((alpha * rc) ^ 2))) / (Real.sqrt Real.pi * alpha * rc ^ 2)) :=
          mul_le_mul_of_nonneg_left hdivProd (by positivity)
      _ = (18 / 5 : ℝ) * ke * q1 ^ 2 * Real.exp (-((alpha * rc) ^ 2)) *
            (1 / (Real.sqrt Real.pi * alpha * rc ^ 2)) := by ring
      _ ≤ (18 / 5 : ℝ) * ke * q1 ^ 2 * Real.exp (-((alpha * rc) ^ 2)) *
            (1 / (2 * Real.sqrt Real.pi * rc)) :=
          mul_le_mul_of_nonneg_left hInvDen (by positivity)
      _ = (ke / (2 * Real.sqrt Real.pi * rc)) * ((18 / 5 : ℝ) * q1 ^ 2) *
            Real.exp (-((alpha * rc) ^ 2)) := by ring
  unfold realFullBound
  dsimp only
  linarith [hm0Bound, hlatBound]

private theorem realFullBound_chooseAlpha_le {box : PBC.Box ℝ} {ke rc q1 q2 tol : ℝ}
    (hbox : box.pos) (hke : 0 ≤ ke) (hrc : 0 < rc)
    (hrcx : rc ≤ box.lx / 2) (hrcy : rc ≤ box.ly / 2) (hrcz : rc ≤ box.lz / 2)
    (hq1 : 0 ≤ q1) (hq2_nn : 0 ≤ q2) (hq2 : q2 ≤ q1 ^ 2) (htol : 0 < tol) :
    realFullBound box ke (chooseAlpha ke rc q1 q2 tol) rc q1 q2 ≤ tol / 2 := by
  unfold chooseAlpha
  by_cases hzero : q1 ≤ 0 ∨ ke ≤ 0
  · simp only [hzero, ite_true]
    have hzero' : q1 = 0 ∨ ke = 0 := by
      rcases hzero with hq | hk
      · exact Or.inl (le_antisymm hq hq1)
      · exact Or.inr (le_antisymm hk hke)
    rcases hzero' with rfl | rfl
    · have hq20 : q2 = 0 := le_antisymm (by simpa using hq2) hq2_nn
      subst hq20
      unfold realFullBound realM0Bound
      simp
      positivity
    · unfold realFullBound realM0Bound
      simp
      positivity
  · simp only [hzero, ite_false]
    push Not at hzero
    obtain ⟨hq1Pos, hkePos⟩ := hzero
    let cReal := (ke / (2 * Real.sqrt Real.pi * rc)) *
      (max 0 ((q1 ^ 2 - q2) / 2) + (18 / 5 : ℝ) * q1 ^ 2)
    let aVal := max (Real.exp 4) (2 * cReal / tol)
    let x := Real.sqrt (Real.log aVal)
    let alpha := x / rc
    have hcRealPos : 0 < cReal := by
      dsimp [cReal]
      have hmax0 : 0 ≤ max 0 ((q1 ^ 2 - q2) / 2) := le_max_left _ _
      positivity
    have haGeExp4 : Real.exp 4 ≤ aVal := le_max_left _ _
    have haGeRatio : 2 * cReal / tol ≤ aVal := le_max_right _ _
    have haPos : 0 < aVal := (Real.exp_pos 4).trans_le haGeExp4
    have hlogGe4 : 4 ≤ Real.log aVal := by
      calc
        (4 : ℝ) = Real.log (Real.exp 4) := (Real.log_exp 4).symm
        _ ≤ Real.log aVal := Real.log_le_log (Real.exp_pos 4) haGeExp4
    have hxGe2 : 2 ≤ x := by
      have h4 : (2 : ℝ) ^ 2 ≤ Real.log aVal := by linarith
      exact Real.le_sqrt_of_sq_le h4
    have hxPos : 0 < x := by linarith
    have halphaPos : 0 < alpha := div_pos hxPos hrc
    have hxSq : x ^ 2 = Real.log aVal := Real.sq_sqrt (by linarith)
    have harEq : alpha * rc = x := div_mul_cancel₀ x hrc.ne'
    have hexpEq : Real.exp (-((alpha * rc) ^ 2)) = 1 / aVal := by
      rw [harEq, hxSq, Real.exp_neg, Real.exp_log haPos, one_div]
    have hexpLeRatio : Real.exp (-((alpha * rc) ^ 2)) ≤ tol / (2 * cReal) := by
      rw [hexpEq]
      have h1 : 1 / aVal ≤ 1 / (2 * cReal / tol) :=
        one_div_le_one_div_of_le (by positivity) haGeRatio
      refine h1.trans_eq ?_
      field_simp [hcRealPos.ne', htol.ne']
    have hexpLeExp4 : Real.exp (-((alpha * rc) ^ 2)) ≤ 1 / 42 := by
      rw [hexpEq]
      have h42 : (42 : ℝ) ≤ aVal := real_exp_four_ge_42.trans haGeExp4
      exact one_div_le_one_div_of_le (by norm_num) h42
    have hbd := realFullBound_le_of_x_ge_two hbox hke hrc hrcx hrcy hrcz hq1 hq2
      hxGe2 halphaPos harEq hexpLeExp4
    have hfinal : cReal * Real.exp (-((alpha * rc) ^ 2)) ≤ tol / 2 := by
      calc
        cReal * Real.exp (-((alpha * rc) ^ 2)) ≤ cReal * (tol / (2 * cReal)) :=
          mul_le_mul_of_nonneg_left hexpLeRatio hcRealPos.le
        _ = tol / 2 := by field_simp [hcRealPos.ne']
    exact hbd.trans hfinal

theorem exists_recipSlabOf_le {ke vol q1 la ca otherProd tol : ℝ}
    (hke : 0 ≤ ke) (hvol : 0 < vol) (_hq1 : 0 ≤ q1) (hla : 0 < la) (hca : 0 < ca)
    (hother : 0 ≤ otherProd) (htol : 0 < tol) :
    ∃ k : ℕ, recipSlabOf ke vol q1 la ca otherProd k ≤ tol / 6 := by
  let k0Den := (2 * Real.pi / la) ^ 2
  have hk0Den : 0 < k0Den := by dsimp [k0Den]; positivity
  let M := ke * (2 * Real.pi / vol) * q1 ^ 2 * (2 * (1 + 1 / (2 * ca)) * otherProd / k0Den) / ca
  have hMnn : 0 ≤ M := by dsimp [M]; positivity
  obtain ⟨k, hk⟩ := exists_nat_gt (6 * M / tol)
  refine ⟨k, ?_⟩
  have hk1Pos : (0 : ℝ) < ((k + 1 : ℕ) : ℝ) := by positivity
  have hexpLe : Real.exp (-ca * ((k + 1 : ℕ) : ℝ) ^ 2) ≤ 1 / (ca * ((k + 1 : ℕ) : ℝ)) := by
    have hadd : ca * ((k + 1 : ℕ) : ℝ) ≤ Real.exp (ca * ((k + 1 : ℕ) : ℝ) ^ 2) := by
      have h1 := Real.add_one_le_exp (ca * ((k + 1 : ℕ) : ℝ) ^ 2)
      have h1k : ((k + 1 : ℕ) : ℝ) ≤ ((k + 1 : ℕ) : ℝ) ^ 2 := by
        have hk1ge1 : (1 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) := by norm_cast; omega
        nlinarith
      have hmul : ca * ((k + 1 : ℕ) : ℝ) ≤ ca * ((k + 1 : ℕ) : ℝ) ^ 2 :=
        mul_le_mul_of_nonneg_left h1k hca.le
      linarith
    rw [show -ca * ((k + 1 : ℕ) : ℝ) ^ 2 = -(ca * ((k + 1 : ℕ) : ℝ) ^ 2) by ring, Real.exp_neg,
      ← one_div]
    exact one_div_le_one_div_of_le (by positivity) hadd
  have htailLe :
      gaussTail1D ca k ≤ 2 * (1 + 1 / (2 * ca)) / (ca * ((k + 1 : ℕ) : ℝ)) := by
    unfold gaussTail1D
    have hinv : 1 + 1 / (2 * ca * ((k + 1 : ℕ) : ℝ)) ≤ 1 + 1 / (2 * ca) := by
      have hge : 2 * ca ≤ 2 * ca * ((k + 1 : ℕ) : ℝ) := by
        have hk1ge1 : (1 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) := by norm_cast; omega
        nlinarith
      have hd := one_div_le_one_div_of_le (by positivity : 0 < 2 * ca) hge
      linarith
    have hmul := mul_le_mul hexpLe hinv (by positivity) (by positivity)
    calc
      2 * Real.exp (-ca * ((k + 1 : ℕ) : ℝ) ^ 2) * (1 + 1 / (2 * ca * ((k + 1 : ℕ) : ℝ)))
        ≤ 2 * (1 / (ca * ((k + 1 : ℕ) : ℝ)) * (1 + 1 / (2 * ca))) := by
          linarith
      _ = 2 * (1 + 1 / (2 * ca)) / (ca * ((k + 1 : ℕ) : ℝ)) := by ring
  have hdenGe : k0Den ≤ (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / la) ^ 2 := by
    dsimp [k0Den]
    have hk1ge1 : (1 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) := by norm_cast; omega
    have hlin : 2 * Real.pi / la ≤ 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / la := by
      have : 0 ≤ 2 * Real.pi / la := by positivity
      calc
        2 * Real.pi / la = (2 * Real.pi / la) * 1 := (mul_one _).symm
        _ ≤ (2 * Real.pi / la) * ((k + 1 : ℕ) : ℝ) := mul_le_mul_of_nonneg_left hk1ge1 this
        _ = 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / la := by ring
    exact sq_le_sq' (by linarith [show (0 : ℝ) < 2 * Real.pi / la by positivity,
      show (0 : ℝ) < 2 * Real.pi * ((k + 1 : ℕ) : ℝ) / la by positivity]) hlin
  have hdiv :
      gaussTail1D ca k * otherProd / (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / la) ^ 2 ≤
        (2 * (1 + 1 / (2 * ca)) * otherProd / k0Den) / (ca * ((k + 1 : ℕ) : ℝ)) := by
    have hnum :
        gaussTail1D ca k * otherProd ≤
          (2 * (1 + 1 / (2 * ca)) / (ca * ((k + 1 : ℕ) : ℝ))) * otherProd :=
      mul_le_mul_of_nonneg_right htailLe hother
    have hnumBNN : 0 ≤ (2 * (1 + 1 / (2 * ca)) / (ca * ((k + 1 : ℕ) : ℝ))) * otherProd := by
      positivity
    have hd := div_le_div₀ hnumBNN hnum hk0Den hdenGe
    refine hd.trans_eq ?_
    ring
  have hslab : recipSlabOf ke vol q1 la ca otherProd k ≤ M / ((k + 1 : ℕ) : ℝ) := by
    unfold recipSlabOf
    have hpref : 0 ≤ ke * (2 * Real.pi / vol) * q1 ^ 2 := by positivity
    calc
      ke * (2 * Real.pi / vol) * q1 ^ 2 *
          (gaussTail1D ca k * otherProd / (2 * Real.pi * ((k + 1 : ℕ) : ℝ) / la) ^ 2)
        ≤ ke * (2 * Real.pi / vol) * q1 ^ 2 *
            ((2 * (1 + 1 / (2 * ca)) * otherProd / k0Den) / (ca * ((k + 1 : ℕ) : ℝ))) :=
          mul_le_mul_of_nonneg_left hdiv hpref
      _ = M / ((k + 1 : ℕ) : ℝ) := by dsimp [M]; ring
  have hkRatio : M / ((k + 1 : ℕ) : ℝ) ≤ tol / 6 := by
    have h1 : 6 * M / tol < ((k + 1 : ℕ) : ℝ) := by
      have : (k : ℝ) < ((k + 1 : ℕ) : ℝ) := by norm_cast; omega
      linarith
    have h2 : 6 * M < tol * ((k + 1 : ℕ) : ℝ) := by
      rw [mul_comm tol _]
      exact (div_lt_iff₀ htol).1 h1
    rw [div_le_div_iff₀ hk1Pos (by norm_num : (0 : ℝ) < 6)]
    linarith
  exact hslab.trans hkRatio

noncomputable def chooseKAxis (ke vol q1 la ca otherProd tol : ℝ) : ℕ :=
  if h : 0 ≤ ke ∧ 0 < vol ∧ 0 ≤ q1 ∧ 0 < la ∧ 0 < ca ∧ 0 ≤ otherProd ∧ 0 < tol then
    @Nat.find (fun k => recipSlabOf ke vol q1 la ca otherProd k ≤ tol / 6) (Classical.decPred _)
      (exists_recipSlabOf_le h.1 h.2.1 h.2.2.1 h.2.2.2.1 h.2.2.2.2.1 h.2.2.2.2.2.1 h.2.2.2.2.2.2)
  else
    0

private theorem chooseKAxis_spec {ke vol q1 la ca otherProd tol : ℝ}
    (hke : 0 ≤ ke) (hvol : 0 < vol) (hq1 : 0 ≤ q1) (hla : 0 < la) (hca : 0 < ca)
    (hother : 0 ≤ otherProd) (htol : 0 < tol) :
    recipSlabOf ke vol q1 la ca otherProd (chooseKAxis ke vol q1 la ca otherProd tol) ≤ tol / 6 := by
  unfold chooseKAxis
  simp only [hke, hvol, hq1, hla, hca, hother, htol, and_self, dite_true]
  exact @Nat.find_spec (fun k => recipSlabOf ke vol q1 la ca otherProd k ≤ tol / 6)
    (Classical.decPred _) _

noncomputable def chooseEwaldParams (box : PBC.Box ℝ) (rc tol ke q1 q2 : ℝ) :
    ℝ × (ℕ × ℕ × ℕ) × ℝ × ℝ :=
  let alpha := chooseAlpha ke rc q1 q2 tol
  let vol := PBC.Box.volume box
  let cx := (Real.pi / (box.lx * alpha)) ^ 2
  let cy := (Real.pi / (box.ly * alpha)) ^ 2
  let cz := (Real.pi / (box.lz * alpha)) ^ 2
  let sx := gaussSum1D cx
  let sy := gaussSum1D cy
  let sz := gaussSum1D cz
  let kx := chooseKAxis ke vol q1 box.lx cx (sy * sz) tol
  let ky := chooseKAxis ke vol q1 box.ly cy (sx * sz) tol
  let kz := chooseKAxis ke vol q1 box.lz cz (sx * sy) tol
  let realB := realFullBound box ke alpha rc q1 q2
  let recipB := recipTruncBound box ke alpha q1 (kx, ky, kz)
  (alpha, (kx, ky, kz), realB, recipB)

/-- **S2B-11**: Certified correctness of `chooseEwaldParams` (`realBound + recipBound ≤ tol`). -/
theorem chooseEwaldParams_certified (box : PBC.Box ℝ) (rc tol ke q1 q2 : ℝ)
    (hbox : box.pos) (hke : 0 ≤ ke) (hrc : 0 < rc)
    (hrcx : rc ≤ box.lx / 2) (hrcy : rc ≤ box.ly / 2) (hrcz : rc ≤ box.lz / 2)
    (hq1 : 0 ≤ q1) (hq2_nn : 0 ≤ q2) (hq2 : q2 ≤ q1 ^ 2) (htol : 0 < tol) :
    let res := chooseEwaldParams box rc tol ke q1 q2
    0 < res.1 ∧ 0 ≤ res.2.2.1 ∧ 0 ≤ res.2.2.2 ∧ res.2.2.1 + res.2.2.2 ≤ tol := by
  dsimp only [chooseEwaldParams]
  have ⟨hxL, hyL, hzL⟩ := hbox
  have hvol : 0 < PBC.Box.volume box := mul_pos (mul_pos hxL hyL) hzL
  let alpha := chooseAlpha ke rc q1 q2 tol
  have halphaPos : 0 < alpha := chooseAlpha_pos hrc
  let cx := (Real.pi / (box.lx * alpha)) ^ 2
  let cy := (Real.pi / (box.ly * alpha)) ^ 2
  let cz := (Real.pi / (box.lz * alpha)) ^ 2
  have hcx : 0 < cx := by positivity
  have hcy : 0 < cy := by positivity
  have hcz : 0 < cz := by positivity
  have hsx := gaussSum1D_nonneg hcx
  have hsy := gaussSum1D_nonneg hcy
  have hsz := gaussSum1D_nonneg hcz
  have hrealNN : 0 ≤ realFullBound box ke alpha rc q1 q2 :=
    realFullBound_nonneg hbox hke halphaPos hrc hq1 hq2
  have hrealLe : realFullBound box ke alpha rc q1 q2 ≤ tol / 2 :=
    realFullBound_chooseAlpha_le hbox hke hrc hrcx hrcy hrcz hq1 hq2_nn hq2 htol
  have hkxLe : recipSlabBoundX box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lx cx (gaussSum1D cy * gaussSum1D cz) tol) ≤ tol / 6 :=
    chooseKAxis_spec hke hvol hq1 hxL hcx (mul_nonneg hsy hsz) htol
  have hkyLe : recipSlabBoundY box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.ly cy (gaussSum1D cx * gaussSum1D cz) tol) ≤ tol / 6 :=
    chooseKAxis_spec hke hvol hq1 hyL hcy (mul_nonneg hsx hsz) htol
  have hkzLe : recipSlabBoundZ box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lz cz (gaussSum1D cx * gaussSum1D cy) tol) ≤ tol / 6 :=
    chooseKAxis_spec hke hvol hq1 hzL hcz (mul_nonneg hsx hsy) htol
  have hkxNN : 0 ≤ recipSlabBoundX box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lx cx (gaussSum1D cy * gaussSum1D cz) tol) := by
    unfold recipSlabBoundX recipSlabOf
    have hgt := gaussTail1D_nonneg hcx
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lx cx (gaussSum1D cy * gaussSum1D cz) tol)
    positivity
  have hkyNN : 0 ≤ recipSlabBoundY box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.ly cy (gaussSum1D cx * gaussSum1D cz) tol) := by
    unfold recipSlabBoundY recipSlabOf
    have hgt := gaussTail1D_nonneg hcy
      (chooseKAxis ke (PBC.Box.volume box) q1 box.ly cy (gaussSum1D cx * gaussSum1D cz) tol)
    positivity
  have hkzNN : 0 ≤ recipSlabBoundZ box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lz cz (gaussSum1D cx * gaussSum1D cy) tol) := by
    unfold recipSlabBoundZ recipSlabOf
    have hgt := gaussTail1D_nonneg hcz
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lz cz (gaussSum1D cx * gaussSum1D cy) tol)
    positivity
  have hrecipNN : 0 ≤ recipTruncBound box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lx cx (gaussSum1D cy * gaussSum1D cz) tol,
       chooseKAxis ke (PBC.Box.volume box) q1 box.ly cy (gaussSum1D cx * gaussSum1D cz) tol,
       chooseKAxis ke (PBC.Box.volume box) q1 box.lz cz (gaussSum1D cx * gaussSum1D cy) tol) := by
    unfold recipTruncBound
    linarith
  have hrecipLe : recipTruncBound box ke alpha q1
      (chooseKAxis ke (PBC.Box.volume box) q1 box.lx cx (gaussSum1D cy * gaussSum1D cz) tol,
       chooseKAxis ke (PBC.Box.volume box) q1 box.ly cy (gaussSum1D cx * gaussSum1D cz) tol,
       chooseKAxis ke (PBC.Box.volume box) q1 box.lz cz (gaussSum1D cx * gaussSum1D cy) tol) ≤ tol / 2 := by
    unfold recipTruncBound
    linarith
  refine ⟨halphaPos, hrealNN, hrecipNN, ?_⟩
  linarith

/-- **S2B-12**: End-to-end Ewald truncation error guarantee for `chooseEwaldParams`. -/
theorem chooseEwaldParams_ewald_error_le {N : ℕ} (p : EwaldParams N ℝ) (r : Fin N → Vec3 ℝ)
    (tol : ℝ) (hbox : p.box.pos) (hke : 0 ≤ p.ke) (hrc : 0 < p.rc)
    (hrcx : p.rc ≤ p.box.lx / 2) (hrcy : p.rc ≤ p.box.ly / 2) (hrcz : p.rc ≤ p.box.lz / 2)
    (htol : 0 < tol)
    (halpha : p.alpha = (chooseEwaldParams p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)).1)
    (hk : p.kVecs =
      let km := (chooseEwaldParams p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)).2.1
      boxKVecs km.1 km.2.1 km.2.2) :
    |(ewaldRealInfiniteEnergy p r - ewaldRealEnergy p r) +
        (ewaldRecipInfiniteEnergy p r - ewaldRecipEnergy p r)| ≤
      (chooseEwaldParams p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)).2.2.1 +
        (chooseEwaldParams p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)).2.2.2 ∧
      (chooseEwaldParams p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)).2.2.1 +
        (chooseEwaldParams p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)).2.2.2 ≤ tol := by
  let res := chooseEwaldParams p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)
  have hcert := chooseEwaldParams_certified p.box p.rc tol p.ke (qAbsSum p.charges) (qSqSum p.charges)
    hbox hke hrc hrcx hrcy hrcz (qAbsSum_nonneg p.charges) (qSqSum_nonneg p.charges)
    (qSqSum_le_qAbsSum_sq p.charges) htol
  have halphaPos : 0 < p.alpha := by rw [halpha]; exact hcert.1
  have hReal := ewaldRealLatticeTail_bound p r hbox hke halphaPos hrc hrcx hrcy hrcz
  have hRecip := ewaldRecipTailEnergy_bound p r res.2.1 hbox hke halphaPos hk
  have hRecipAbs :
      |ewaldRecipInfiniteEnergy p r - ewaldRecipEnergy p r| ≤
        recipTruncBound p.box p.ke p.alpha (qAbsSum p.charges) res.2.1 := by
    rw [abs_of_nonneg hRecip.1]
    exact hRecip.2
  have hRealEq : realFullBound p.box p.ke p.alpha p.rc (qAbsSum p.charges) (qSqSum p.charges) = res.2.2.1 := by
    rw [halpha]
    rfl
  have hRecipEq : recipTruncBound p.box p.ke p.alpha (qAbsSum p.charges) res.2.1 = res.2.2.2 := by
    rw [halpha]
    rfl
  rw [hRealEq] at hReal
  rw [hRecipEq] at hRecipAbs
  refine ⟨(abs_add_le _ _).trans (add_le_add hReal hRecipAbs), hcert.2.2.2⟩

/-! ### 6. Executable IEEE-754 Binary64 Parameter Selector (`chooseEwaldParamsFloat`) -/

structure EwaldCertResultFloat where
  alpha : Float
  kmax : Nat × Nat × Nat
  realBound : Float
  recipBound : Float
  totalBound : Float
  tol : Float
  rc : Float
  qAbsSum : Float
  qSqSum : Float
  coulombConst : Float
  deriving Repr

def latticeTail1DFloat (b : Float) : Float :=
  2.0 * Float.exp (-b) * (1.0 + 1.0 / (2.0 * b))

def realM0BoundFloat (ke alpha rc q1 q2 : Float) : Float :=
  let sqrtPi : Float := Float.sqrt 3.141592653589793
  let ar : Float := alpha * rc
  let qPair : Float := 0.5 * (q1 * q1 - q2)
  ke * qPair * (Float.exp (-(ar * ar)) / (sqrtPi * alpha * rc * rc))

def realFullBoundFloat (box : PBC.Box Float) (ke alpha rc q1 q2 : Float) : Float :=
  let sqrtPi : Float := Float.sqrt 3.141592653589793
  let bx : Float := (alpha * box.lx * 0.5) * (alpha * box.lx * 0.5)
  let by_ : Float := (alpha * box.ly * 0.5) * (alpha * box.ly * 0.5)
  let bz : Float := (alpha * box.lz * 0.5) * (alpha * box.lz * 0.5)
  let tx : Float := latticeTail1DFloat bx
  let ty : Float := latticeTail1DFloat by_
  let tz : Float := latticeTail1DFloat bz
  let latProd : Float :=
    tx + ty + tz + tx * ty + tx * tz + ty * tz + tx * ty * tz
  realM0BoundFloat ke alpha rc q1 q2 +
    ke * (0.5 * q1 * q1) * (latProd / (sqrtPi * alpha * rc * rc))

def gaussSum1DFloat (c : Float) : Float :=
  1.0 + Float.sqrt (3.141592653589793 / c)

def gaussTail1DFloat (c : Float) (k : Nat) : Float :=
  let kp1 : Float := (k + 1).toFloat
  2.0 * Float.exp (-c * kp1 * kp1) * (1.0 + 1.0 / (2.0 * c * kp1))

def recipSlabFloat (ke vol q1 la ca otherProd : Float) (k : Nat) : Except String Float := do
  let dblMin : Float := 2.2250738585072014e-308
  let pi : Float := 3.141592653589793
  let kp1 : Float := (k + 1).toFloat
  let kMin : Float := 2.0 * pi * kp1 / la
  let kMinSq : Float := kMin * kMin
  if !kMinSq.isFinite || kMinSq <= 0.0 then
    throw "choose_ewald_params: reciprocal wavevector norm overflowed or underflowed binary64 float"
  let twoPiOverVol : Float := 2.0 * pi / vol
  if !twoPiOverVol.isFinite || twoPiOverVol <= 0.0 then
    throw "choose_ewald_params: 2*pi/vol overflowed or underflowed binary64 float"
  let gt : Float := gaussTail1DFloat ca k
  if !gt.isFinite || gt < dblMin then
    throw "choose_ewald_params: reciprocal Gaussian tail overflowed or underflowed binary64 float"
  let pref : Float := ke * twoPiOverVol * q1 * q1
  if !pref.isFinite || pref < dblMin then
    throw "choose_ewald_params: reciprocal prefactor overflowed or underflowed binary64 float"
  let prefOverK : Float := pref / kMinSq
  let slab ←
    if prefOverK.isFinite && prefOverK >= dblMin then
      let po : Float := prefOverK * otherProd
      if po.isFinite then
        pure (po * gt)
      else
        let mid : Float := prefOverK * gt
        if !mid.isFinite || mid <= 0.0 then
          throw "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float"
        pure (mid * otherProd)
    else if kMinSq < 1.0 && !prefOverK.isFinite then
      let inner : Float := gt * otherProd / kMinSq
      if !inner.isFinite || inner <= 0.0 then
        throw "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float"
      pure (pref * inner)
    else
      let inner : Float := gt * otherProd / kMinSq
      if !inner.isFinite || inner < dblMin then
        throw "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float"
      pure (pref * inner)
  if !slab.isFinite || slab <= 0.0 then
    throw "choose_ewald_params: reciprocal slab bound overflowed or underflowed binary64 float"
  return slab

def chooseKAxisFloat (ke vol q1 la ca otherProd slabTarget : Float) (kCap : Nat := 100000) :
    Except String Nat := do
  for k in [:kCap + 1] do
    let slab ← recipSlabFloat ke vol q1 la ca otherProd k
    if slab <= slabTarget then
      return k
  throw "choose_ewald_params: kmax search exceeded cap (tol too small relative to ke * q_abs_sum^2)"

def chooseEwaldParamsFloat (box : PBC.Box Float) (rc tol ke q1 q2 : Float) :
    Except String EwaldCertResultFloat := do
  if q1 == 0.0 then
    let alpha := 1.0 / rc
    if !alpha.isFinite || alpha <= 0.0 then
      throw "choose_ewald_params: alpha overflowed binary64 float"
    return ⟨alpha, (0, 0, 0), 0.0, 0.0, 0.0, tol, rc, q1, q2, ke⟩
  let dblMin : Float := 2.2250738585072014e-308
  let realTarget : Float := 0.499 * tol
  let slabTarget : Float := realTarget / 3.0
  if !realTarget.isFinite || realTarget < dblMin || !slabTarget.isFinite || slabTarget < dblMin then
    throw "choose_ewald_params: tolerance underflowed normal binary64 float"
  let pi : Float := 3.141592653589793
  let sqrtPi : Float := Float.sqrt pi
  let q1Sq : Float := q1 * q1
  if !q1Sq.isFinite || q1Sq < dblMin then
    throw "choose_ewald_params: charge norm squared overflowed or underflowed binary64 float"
  let qDiff : Float := q1Sq - q2
  let qPair : Float := if qDiff > 0.0 then 0.5 * qDiff else 0.0
  let cReal : Float := (ke / (2.0 * sqrtPi * rc)) * (qPair + 3.6 * q1Sq)
  let exp4 : Float := Float.exp 4.0
  let arg : Float := (2.0 * cReal) / (0.998 * tol)
  let aVal : Float := if exp4 >= arg then exp4 else arg
  let alpha : Float := Float.sqrt (Float.log aVal) / rc
  if !alpha.isFinite || alpha <= 0.0 then
    throw "choose_ewald_params: alpha overflowed binary64 float"
  let vol : Float := box.lx * box.ly * box.lz
  if !vol.isFinite || vol <= 0.0 then
    throw "choose_ewald_params: box volume overflowed or underflowed binary64 float"
  let twoPiOverVol : Float := 2.0 * pi / vol
  if !twoPiOverVol.isFinite || twoPiOverVol <= 0.0 then
    throw "choose_ewald_params: 2*pi/vol overflowed or underflowed binary64 float"
  let recipPrefactor : Float := ke * twoPiOverVol * q1 * q1
  if !recipPrefactor.isFinite || recipPrefactor < dblMin then
    throw "choose_ewald_params: reciprocal prefactor overflowed or underflowed binary64 float"
  let lax : Float := box.lx * alpha
  let lay : Float := box.ly * alpha
  let laz : Float := box.lz * alpha
  if !lax.isFinite || lax <= 0.0 || !lay.isFinite || lay <= 0.0 || !laz.isFinite || laz <= 0.0 then
    throw "choose_ewald_params: box * alpha overflowed or underflowed binary64 float"
  let invLax : Float := pi / lax
  let invLay : Float := pi / lay
  let invLaz : Float := pi / laz
  let cx : Float := invLax * invLax
  let cy : Float := invLay * invLay
  let cz : Float := invLaz * invLaz
  if !cx.isFinite || cx <= 0.0 || !cy.isFinite || cy <= 0.0 || !cz.isFinite || cz <= 0.0 then
    throw "choose_ewald_params: reciprocal Gaussian exponent overflowed or underflowed binary64 float"
  let sx : Float := gaussSum1DFloat cx
  let sy : Float := gaussSum1DFloat cy
  let sz : Float := gaussSum1DFloat cz
  if !sx.isFinite || sx <= 0.0 || !sy.isFinite || sy <= 0.0 || !sz.isFinite || sz <= 0.0 then
    throw "choose_ewald_params: reciprocal Gaussian sum overflowed or underflowed binary64 float"
  let prodYZ : Float := sy * sz
  let prodXZ : Float := sx * sz
  let prodXY : Float := sx * sy
  if !prodYZ.isFinite || prodYZ <= 0.0 || !prodXZ.isFinite || prodXZ <= 0.0 || !prodXY.isFinite || prodXY <= 0.0 then
    throw "choose_ewald_params: reciprocal Gaussian product overflowed binary64 float"
  let realDenom : Float := sqrtPi * alpha * rc * rc
  if !realDenom.isFinite || realDenom <= 0.0 then
    throw "choose_ewald_params: real-space bound denominator overflowed or underflowed binary64 float"
  let kx ← chooseKAxisFloat ke vol q1 box.lx cx prodYZ slabTarget
  let ky ← chooseKAxisFloat ke vol q1 box.ly cy prodXZ slabTarget
  let kz ← chooseKAxisFloat ke vol q1 box.lz cz prodXY slabTarget
  let realB : Float := realFullBoundFloat box ke alpha rc q1 q2
  let slabX ← recipSlabFloat ke vol q1 box.lx cx prodYZ kx
  let slabY ← recipSlabFloat ke vol q1 box.ly cy prodXZ ky
  let slabZ ← recipSlabFloat ke vol q1 box.lz cz prodXY kz
  let recipB : Float := slabX + slabY + slabZ
  let totalB : Float := realB + recipB
  if !realB.isFinite || realB < 0.0 || !recipB.isFinite || recipB <= 0.0 || !totalB.isFinite || totalB > tol then
    throw "choose_ewald_params: certified bound exceeded tol due to floating-point rounding/overflow"
  return ⟨alpha, (kx, ky, kz), realB, recipB, totalB, tol, rc, q1, q2, ke⟩

end AtomsLean.ForceField.EwaldBounds

end
