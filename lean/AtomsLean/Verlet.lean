module

public import AtomsLean.Vec3
public import Mathlib.Basic.Real.Basic
public import Mathlib.Analysis.Calculus.FDeriv.Symmetric
public import Mathlib.Analysis.Calculus.FDeriv.Linear
public import Mathlib.Analysis.Calculus.FDeriv.Comp
public import Mathlib.Analysis.Calculus.FDeriv.Add
public import Mathlib.Analysis.Calculus.FDeriv.Prod
public import Mathlib.Analysis.Calculus.Gradient.Basic
public import Mathlib.Analysis.InnerProductSpace.PiL2
public import Mathlib.LinearAlgebra.SymplecticGroup
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.Verlet

/-- Phase-space state of `N` particles over scalar type `α`. -/
structure State (N : ℕ) (α : Type*) where
  pos : Fin N → Vec3 α
  vel : Fin N → Vec3 α

@[ext]
theorem State.ext {N : ℕ} {α : Type*} {s₁ s₂ : State N α}
    (hp : s₁.pos = s₂.pos) (hv : s₁.vel = s₂.vel) : s₁ = s₂ := by
  cases s₁; cases s₂; cases hp; cases hv; rfl

/-- Negate all particle velocities (time-reversal operator). -/
def flipVel {N : ℕ} {α : Type*} [Neg α] (s : State N α) : State N α :=
  ⟨s.pos, fun i => -(s.vel i)⟩

/-- Polymorphic Velocity-Verlet integrator step. -/
def verletStep {N : ℕ} {α : Type*} [Add α] [Mul α] [Div α] [OfNat α 2]
    (F : (Fin N → Vec3 α) → (Fin N → Vec3 α)) (m : Fin N → α) (dt : α) (s : State N α) :
    State N α :=
  let vHalf := fun i => s.vel i + (dt / ((2 : α) * m i)) • F s.pos i
  let posNext := fun i => s.pos i + dt • vHalf i
  let fNext := F posNext
  let velNext := fun i => vHalf i + (dt / ((2 : α) * m i)) • fNext i
  ⟨posNext, velNext⟩

/-- Half-step advance returning `(positions_next, velocities_half)` for `Float` arrays. -/
def verletStepHalfFloat (positions velocities forces : Array (Vec3 Float))
    (masses : Array Float) (dt : Float) : Array (Vec3 Float) × Array (Vec3 Float) := Id.run do
  let n := positions.size
  let mut posNext := Array.replicate n (0 : Vec3 Float)
  let mut vHalf := Array.replicate n (0 : Vec3 Float)
  for i in [:n] do
    let m := masses[i]!
    let vh := velocities[i]! + (dt / (2.0 * m)) • forces[i]!
    vHalf := vHalf.set! i vh
    posNext := posNext.set! i (positions[i]! + dt • vh)
  return (posNext, vHalf)

/-- Complete Velocity-Verlet step given precomputed `forcesNext`. -/
def verletStepWithForcesFloat (positions velocities forces forcesNext : Array (Vec3 Float))
    (masses : Array Float) (dt : Float) :
    Array (Vec3 Float) × Array (Vec3 Float) := Id.run do
  let (posNext, vHalf) := verletStepHalfFloat positions velocities forces masses dt
  let n := positions.size
  let mut velNext := Array.replicate n (0 : Vec3 Float)
  for i in [:n] do
    let m := masses[i]!
    velNext := velNext.set! i (vHalf[i]! + (dt / (2.0 * m)) • forcesNext[i]!)
  return (posNext, velNext)

/-- Total linear momentum `∑ mᵢ vᵢ`. -/
def totalMomentum {N : ℕ} (m : Fin N → ℝ) (v : Fin N → Vec3 ℝ) : Vec3 ℝ :=
  ∑ i : Fin N, m i • v i

/-! ### M1-06: Time Reversibility & M1-07: Momentum Conservation -/

/-- **M1-06**: Velocity-Verlet is exactly time-reversible under velocity negation. -/
theorem verlet_time_reversible {N : ℕ}
    (F : (Fin N → Vec3 ℝ) → (Fin N → Vec3 ℝ))
    (m : Fin N → ℝ) (_hm : ∀ i, m i ≠ 0) (dt : ℝ) (s : State N ℝ) :
    flipVel (verletStep F m dt (flipVel (verletStep F m dt s))) = s := by
  unfold flipVel verletStep
  dsimp only
  have hpos : (fun i =>
      (s.pos i + dt • (s.vel i + (dt / (2 * m i)) • F s.pos i)) +
        dt • (-(s.vel i + (dt / (2 * m i)) • F s.pos i +
            (dt / (2 * m i)) • F (fun j => s.pos j + dt • (s.vel j + (dt / (2 * m j)) • F s.pos j)) i) +
          (dt / (2 * m i)) • F (fun j => s.pos j + dt • (s.vel j + (dt / (2 * m j)) • F s.pos j)) i)) =
      s.pos := by
    funext i
    ext <;> simp <;> ring
  refine State.ext hpos ?_
  funext i
  rw [hpos]
  ext <;> simp

/-- **M1-07**: Velocity-Verlet preserves total linear momentum when total force is zero. -/
theorem verlet_momentum_conserved {N : ℕ}
    (F : (Fin N → Vec3 ℝ) → (Fin N → Vec3 ℝ))
    (m : Fin N → ℝ) (hm : ∀ i, m i ≠ 0) (dt : ℝ)
    (hF : ∀ r, ∑ i : Fin N, F r i = 0) (s : State N ℝ) :
    totalMomentum m (verletStep F m dt s).vel = totalMomentum m s.vel := by
  unfold totalMomentum verletStep
  dsimp only
  let posNext := fun i => s.pos i + dt • (s.vel i + (dt / (2 * m i)) • F s.pos i)
  have hterm : ∀ i : Fin N,
      m i • (s.vel i + (dt / (2 * m i)) • F s.pos i + (dt / (2 * m i)) • F posNext i) =
      m i • s.vel i + (dt / 2) • F s.pos i + (dt / 2) • F posNext i := fun i => by
    have hcoeff : m i * (dt / (2 * m i)) = dt / 2 := by
      have hmi := hm i
      field_simp
    simp only [smul_add, smul_smul, hcoeff]
  calc ∑ i : Fin N, m i • (s.vel i + (dt / (2 * m i)) • F s.pos i +
        (dt / (2 * m i)) • F posNext i)
      = ∑ i : Fin N, (m i • s.vel i + (dt / 2) • F s.pos i + (dt / 2) • F posNext i) :=
          Finset.sum_congr rfl fun i _ => hterm i
    _ = (∑ i : Fin N, m i • s.vel i) + (dt / 2) • (∑ i : Fin N, F s.pos i) +
          (dt / 2) • (∑ i : Fin N, F posNext i) := by
          simp only [Finset.sum_add_distrib, Finset.smul_sum]
    _ = ∑ i : Fin N, m i • s.vel i := by
          rw [hF s.pos, hF posNext, smul_zero, add_zero, add_zero]

/-! ### M1-08: Symplecticity in Canonical `(q, p)` Coordinates -/

abbrev Phase (l : Type*) := EuclideanSpace ℝ l × EuclideanSpace ℝ l

noncomputable def mInvCLM {N : ℕ} (m : Fin N → ℝ) :
    EuclideanSpace ℝ (Fin N × Fin 3) →L[ℝ] EuclideanSpace ℝ (Fin N × Fin 3) :=
  let L : (Fin N × Fin 3 → ℝ) →ₗ[ℝ] (Fin N × Fin 3 → ℝ) :=
    { toFun := fun p k => (1 / m k.1) * p k
      map_add' := fun u v => by ext k; simp [mul_add]
      map_smul' := fun r u => by ext k; simp; ring }
  ((WithLp.linearEquiv 2 ℝ (Fin N × Fin 3 → ℝ)).symm.toLinearMap.comp
    (L.comp (WithLp.linearEquiv 2 ℝ (Fin N × Fin 3 → ℝ)).toLinearMap)).toContinuousLinearMap

noncomputable def kick {l : Type*} [Fintype l]
    (F : EuclideanSpace ℝ l → EuclideanSpace ℝ l) (dt : ℝ) : Phase l → Phase l :=
  fun (q, p) => (q, p + (dt / 2) • F q)

noncomputable def drift {N : ℕ} (m : Fin N → ℝ) (dt : ℝ) :
    Phase (Fin N × Fin 3) → Phase (Fin N × Fin 3) :=
  fun (q, p) => (q + dt • mInvCLM m p, p)

noncomputable def verletStepQP {N : ℕ} (F : EuclideanSpace ℝ (Fin N × Fin 3) → EuclideanSpace ℝ (Fin N × Fin 3))
    (m : Fin N → ℝ) (dt : ℝ) : Phase (Fin N × Fin 3) → Phase (Fin N × Fin 3) :=
  kick F dt ∘ drift m dt ∘ kick F dt

noncomputable def kickCLM {l : Type*} [Fintype l]
    (DF : EuclideanSpace ℝ l →L[ℝ] EuclideanSpace ℝ l) (dt : ℝ) : Phase l →L[ℝ] Phase l :=
  ContinuousLinearMap.prod
    (ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l))
    ((ContinuousLinearMap.snd ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l)) +
      ((dt / 2) • DF).comp (ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l)))

noncomputable def driftCLM {N : ℕ} (m : Fin N → ℝ) (dt : ℝ) :
    Phase (Fin N × Fin 3) →L[ℝ] Phase (Fin N × Fin 3) :=
  ContinuousLinearMap.prod
    ((ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ (Fin N × Fin 3))
        (EuclideanSpace ℝ (Fin N × Fin 3))) +
      (dt • mInvCLM m).comp
        (ContinuousLinearMap.snd ℝ (EuclideanSpace ℝ (Fin N × Fin 3))
          (EuclideanSpace ℝ (Fin N × Fin 3))))
    (ContinuousLinearMap.snd ℝ (EuclideanSpace ℝ (Fin N × Fin 3))
      (EuclideanSpace ℝ (Fin N × Fin 3)))

noncomputable def matrixOfCLM {l : Type*} [Fintype l] [DecidableEq l]
    (A : EuclideanSpace ℝ l →L[ℝ] EuclideanSpace ℝ l) : Matrix l l ℝ :=
  Matrix.of fun i j => A (EuclideanSpace.single j (1 : ℝ)) i

noncomputable def blockOfCLM {l : Type*} [Fintype l] [DecidableEq l]
    (T : Phase l →L[ℝ] Phase l) : Matrix (l ⊕ l) (l ⊕ l) ℝ :=
  Matrix.fromBlocks
    (Matrix.of fun i j => (T (EuclideanSpace.single j (1 : ℝ), 0)).1 i)
    (Matrix.of fun i j => (T (0, EuclideanSpace.single j (1 : ℝ))).1 i)
    (Matrix.of fun i j => (T (EuclideanSpace.single j (1 : ℝ), 0)).2 i)
    (Matrix.of fun i j => (T (0, EuclideanSpace.single j (1 : ℝ))).2 i)

noncomputable def verletStepBlockJacobian {N : ℕ} (m : Fin N → ℝ) (dt : ℝ)
    (DF1 DF2 : Matrix (Fin N × Fin 3) (Fin N × Fin 3) ℝ) :
    Matrix ((Fin N × Fin 3) ⊕ (Fin N × Fin 3)) ((Fin N × Fin 3) ⊕ (Fin N × Fin 3)) ℝ :=
  Matrix.fromBlocks 1 0 ((dt / 2) • DF2) 1 *
    Matrix.fromBlocks 1 (dt • Matrix.diagonal (fun k : Fin N × Fin 3 => 1 / m k.1)) 0 1 *
    Matrix.fromBlocks 1 0 ((dt / 2) • DF1) 1

private theorem phase_eq_sum_single {l : Type*} [Fintype l] [DecidableEq l] (z : Phase l) :
    z = (∑ k : l, z.1 k • (EuclideanSpace.single k (1 : ℝ), (0 : EuclideanSpace ℝ l))) +
        (∑ k : l, z.2 k • ((0 : EuclideanSpace ℝ l), EuclideanSpace.single k (1 : ℝ))) := by
  rcases z with ⟨u, v⟩
  ext i <;> simp [Prod.fst_sum, Prod.snd_sum, Pi.single_apply]

private theorem blockOfCLM_comp {l : Type*} [Fintype l] [DecidableEq l]
    (T₁ T₂ : Phase l →L[ℝ] Phase l) :
    blockOfCLM (T₁.comp T₂) = blockOfCLM T₁ * blockOfCLM T₂ := by
  have heval_L : ∀ j i, (T₁ (T₂ (EuclideanSpace.single j (1 : ℝ), 0))).1 i =
      ∑ k : l, (T₁ (EuclideanSpace.single k (1 : ℝ), 0)).1 i *
          (T₂ (EuclideanSpace.single j (1 : ℝ), 0)).1 k +
      ∑ k : l, (T₁ (0, EuclideanSpace.single k (1 : ℝ))).1 i *
          (T₂ (EuclideanSpace.single j (1 : ℝ), 0)).2 k := by
    intro j i
    conv_lhs => rw [phase_eq_sum_single (T₂ (EuclideanSpace.single j (1 : ℝ), 0))]
    simp [-Prod.smul_mk, map_sum, Prod.fst_sum]
    simp only [mul_comm]
  have heval_R : ∀ j i, (T₁ (T₂ (0, EuclideanSpace.single j (1 : ℝ)))).1 i =
      ∑ k : l, (T₁ (EuclideanSpace.single k (1 : ℝ), 0)).1 i *
          (T₂ (0, EuclideanSpace.single j (1 : ℝ))).1 k +
      ∑ k : l, (T₁ (0, EuclideanSpace.single k (1 : ℝ))).1 i *
          (T₂ (0, EuclideanSpace.single j (1 : ℝ))).2 k := by
    intro j i
    conv_lhs => rw [phase_eq_sum_single (T₂ (0, EuclideanSpace.single j (1 : ℝ)))]
    simp [-Prod.smul_mk, map_sum, Prod.fst_sum]
    simp only [mul_comm]
  have heval_L2 : ∀ j i, (T₁ (T₂ (EuclideanSpace.single j (1 : ℝ), 0))).2 i =
      ∑ k : l, (T₁ (EuclideanSpace.single k (1 : ℝ), 0)).2 i *
          (T₂ (EuclideanSpace.single j (1 : ℝ), 0)).1 k +
      ∑ k : l, (T₁ (0, EuclideanSpace.single k (1 : ℝ))).2 i *
          (T₂ (EuclideanSpace.single j (1 : ℝ), 0)).2 k := by
    intro j i
    conv_lhs => rw [phase_eq_sum_single (T₂ (EuclideanSpace.single j (1 : ℝ), 0))]
    simp [-Prod.smul_mk, map_sum, Prod.snd_sum]
    simp only [mul_comm]
  have heval_R2 : ∀ j i, (T₁ (T₂ (0, EuclideanSpace.single j (1 : ℝ)))).2 i =
      ∑ k : l, (T₁ (EuclideanSpace.single k (1 : ℝ), 0)).2 i *
          (T₂ (0, EuclideanSpace.single j (1 : ℝ))).1 k +
      ∑ k : l, (T₁ (0, EuclideanSpace.single k (1 : ℝ))).2 i *
          (T₂ (0, EuclideanSpace.single j (1 : ℝ))).2 k := by
    intro j i
    conv_lhs => rw [phase_eq_sum_single (T₂ (0, EuclideanSpace.single j (1 : ℝ)))]
    simp [-Prod.smul_mk, map_sum, Prod.snd_sum]
    simp only [mul_comm]
  unfold blockOfCLM
  rw [Matrix.fromBlocks_multiply]
  congr 1 <;> ext i j <;> simp [Matrix.mul_apply, heval_L, heval_R, heval_L2, heval_R2]

private theorem blockOfCLM_kickCLM {l : Type*} [Fintype l] [DecidableEq l]
    (DF : EuclideanSpace ℝ l →L[ℝ] EuclideanSpace ℝ l) (dt : ℝ) :
    blockOfCLM (kickCLM DF dt) = Matrix.fromBlocks 1 0 ((dt / 2) • matrixOfCLM DF) 1 := by
  unfold blockOfCLM kickCLM matrixOfCLM
  congr 1 <;> ext i j <;>
    simp [Matrix.one_apply]

private theorem blockOfCLM_driftCLM {N : ℕ} (m : Fin N → ℝ) (dt : ℝ) :
    blockOfCLM (driftCLM m dt) =
      Matrix.fromBlocks 1 (dt • Matrix.diagonal (fun k : Fin N × Fin 3 => 1 / m k.1)) 0 1 := by
  unfold blockOfCLM driftCLM mInvCLM
  congr 1 <;> ext i j <;>
    simp [Matrix.one_apply, Matrix.diagonal_apply, eq_comm]

private theorem hasFDerivAt_kick {l : Type*} [Fintype l]
    {F : EuclideanSpace ℝ l → EuclideanSpace ℝ l}
    {DF : EuclideanSpace ℝ l →L[ℝ] EuclideanSpace ℝ l}
    {q p : EuclideanSpace ℝ l} (dt : ℝ) (hF : HasFDerivAt F DF q) :
    HasFDerivAt (kick F dt) (kickCLM DF dt) (q, p) := by
  have hfst : HasFDerivAt (fun z : Phase l => z.1)
      (ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l)) (q, p) :=
    (ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l)).hasFDerivAt
  have hsnd : HasFDerivAt (fun z : Phase l => z.2)
      (ContinuousLinearMap.snd ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l)) (q, p) :=
    (ContinuousLinearMap.snd ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l)).hasFDerivAt
  have hFq : HasFDerivAt (fun z : Phase l => (dt / 2) • F z.1)
      (((dt / 2) • DF).comp (ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l)))
      (q, p) := by
    have h1 : HasFDerivAt (fun z : Phase l => F z.1)
        (DF.comp (ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l))) (q, p) :=
      hF.comp (q, p) hfst
    have h2 : HasFDerivAt (fun z : Phase l => (dt / 2) • F z.1)
        ((dt / 2) • (DF.comp (ContinuousLinearMap.fst ℝ (EuclideanSpace ℝ l) (EuclideanSpace ℝ l))))
        (q, p) :=
      h1.const_smul (dt / 2)
    rwa [← ContinuousLinearMap.smul_comp] at h2
  exact hfst.prodMk (hsnd.add hFq)

private theorem hasFDerivAt_drift {N : ℕ} (m : Fin N → ℝ) (dt : ℝ)
    (z : Phase (Fin N × Fin 3)) :
    HasFDerivAt (drift m dt) (driftCLM m dt) z :=
  (driftCLM m dt).hasFDerivAt

private theorem force_matrix_symmetric {l : Type*} [Fintype l] [DecidableEq l]
    {U : EuclideanSpace ℝ l → ℝ} {F : EuclideanSpace ℝ l → EuclideanSpace ℝ l}
    {DF : EuclideanSpace ℝ l →L[ℝ] EuclideanSpace ℝ l} {q : EuclideanSpace ℝ l}
    (hU : ∀ᶠ y in nhds q, HasGradientAt U (-F y) y) (hF : HasFDerivAt F DF q) :
    Matrix.transpose (matrixOfCLM DF) = matrixOfCLM DF := by
  let toDualCLE := (InnerProductSpace.toDual ℝ (EuclideanSpace ℝ l)).toContinuousLinearEquiv
  let toDualCLM : EuclideanSpace ℝ l →L[ℝ] (EuclideanSpace ℝ l →L[ℝ] ℝ) :=
    toDualCLE.toContinuousLinearMap
  have hU' : ∀ᶠ y in nhds q, HasFDerivAt U (toDualCLM (-F y)) y := by
    filter_upwards [hU] with y hy
    exact hy.hasFDerivAt
  have hnegF : HasFDerivAt (fun y => toDualCLM (-F y)) (toDualCLM.comp (-DF)) q := by
    have h1 : HasFDerivAt (fun y => -F y) (-DF) q := hF.neg
    simpa [Function.comp_def] using toDualCLM.hasFDerivAt.comp q h1
  have hsymm := second_derivative_symmetric_of_eventually hU' hnegF
  ext i j
  have hij := hsymm (EuclideanSpace.single i (1 : ℝ)) (EuclideanSpace.single j (1 : ℝ))
  simp only [ContinuousLinearMap.comp_apply, neg_apply, toDualCLM, toDualCLE,
    map_neg, neg_inj] at hij
  simpa [matrixOfCLM, EuclideanSpace.inner_single_left, real_inner_comm] using hij

private theorem shearLower_mem_symplectic {l : Type*} [Fintype l] [DecidableEq l]
    (C : Matrix l l ℝ) (hC : Matrix.transpose C = C) :
    Matrix.fromBlocks 1 0 C 1 ∈ Matrix.symplecticGroup l ℝ := by
  rw [SymplecticGroup.fromBlocks_mem_iff]
  refine ⟨?_, ?_, ?_⟩
  · simp [hC]
  · simp
  · simp

private theorem shearUpper_mem_symplectic {l : Type*} [Fintype l] [DecidableEq l]
    (B : Matrix l l ℝ) (hB : Matrix.transpose B = B) :
    Matrix.fromBlocks 1 B 0 1 ∈ Matrix.symplecticGroup l ℝ := by
  rw [SymplecticGroup.fromBlocks_mem_iff]
  refine ⟨?_, ?_, ?_⟩
  · simp
  · simp [hB]
  · simp

theorem verletBlockJacobian_symplectic {N : ℕ} (m : Fin N → ℝ) (dt : ℝ)
    (DF1 DF2 : Matrix (Fin N × Fin 3) (Fin N × Fin 3) ℝ)
    (h1 : Matrix.transpose DF1 = DF1) (h2 : Matrix.transpose DF2 = DF2) :
    verletStepBlockJacobian m dt DF1 DF2 ∈ Matrix.symplecticGroup (Fin N × Fin 3) ℝ := by
  unfold verletStepBlockJacobian
  have hK1 : Matrix.fromBlocks 1 0 ((dt / 2) • DF1) 1 ∈
      Matrix.symplecticGroup (Fin N × Fin 3) ℝ := by
    apply shearLower_mem_symplectic
    rw [Matrix.transpose_smul, h1]
  have hK2 : Matrix.fromBlocks 1 0 ((dt / 2) • DF2) 1 ∈
      Matrix.symplecticGroup (Fin N × Fin 3) ℝ := by
    apply shearLower_mem_symplectic
    rw [Matrix.transpose_smul, h2]
  have hD : Matrix.fromBlocks 1
      (dt • Matrix.diagonal (fun k : Fin N × Fin 3 => 1 / m k.1)) 0 1 ∈
      Matrix.symplecticGroup (Fin N × Fin 3) ℝ := by
    apply shearUpper_mem_symplectic
    rw [Matrix.transpose_smul, Matrix.diagonal_transpose]
  exact (Matrix.symplecticGroup (Fin N × Fin 3) ℝ).mul_mem
    ((Matrix.symplecticGroup (Fin N × Fin 3) ℝ).mul_mem hK2 hD) hK1

/-- **M1-08**: The Jacobian of one Velocity-Verlet step in canonical `(q, p)` coordinates satisfies
`J ∈ Sp(2·3N, ℝ)`, `Jᵀ Ω J = Ω`, and `det J = 1`. -/
theorem verlet_symplectic {N : ℕ}
    (U : EuclideanSpace ℝ (Fin N × Fin 3) → ℝ)
    (F : EuclideanSpace ℝ (Fin N × Fin 3) → EuclideanSpace ℝ (Fin N × Fin 3))
    (m : Fin N → ℝ) (dt : ℝ) (q p : EuclideanSpace ℝ (Fin N × Fin 3))
    (DF1 DF2 : EuclideanSpace ℝ (Fin N × Fin 3) →L[ℝ] EuclideanSpace ℝ (Fin N × Fin 3))
    (hU1 : ∀ᶠ y in nhds q, HasGradientAt U (-F y) y)
    (hF1 : HasFDerivAt F DF1 q)
    (qNext : EuclideanSpace ℝ (Fin N × Fin 3))
    (hqNext : qNext = (drift m dt (kick F dt (q, p))).1)
    (hU2 : ∀ᶠ y in nhds qNext, HasGradientAt U (-F y) y)
    (hF2 : HasFDerivAt F DF2 qNext) :
    ∃ T : Phase (Fin N × Fin 3) →L[ℝ] Phase (Fin N × Fin 3),
      HasFDerivAt (verletStepQP F m dt) T (q, p) ∧
      let J := blockOfCLM T
      J ∈ Matrix.symplecticGroup (Fin N × Fin 3) ℝ ∧
      Matrix.transpose J * Matrix.J (Fin N × Fin 3) ℝ * J = Matrix.J (Fin N × Fin 3) ℝ ∧
      J.det = 1 := by
  let z1 := kick F dt (q, p)
  let z2 := drift m dt z1
  have hz2_fst : z2.1 = qNext := hqNext.symm
  have hkick1 : HasFDerivAt (kick F dt) (kickCLM DF1 dt) (q, p) := hasFDerivAt_kick dt hF1
  have hdrift : HasFDerivAt (drift m dt) (driftCLM m dt) z1 := hasFDerivAt_drift m dt z1
  have hF2' : HasFDerivAt F DF2 z2.1 := by rwa [hz2_fst]
  have hkick2 : HasFDerivAt (kick F dt) (kickCLM DF2 dt) z2 := hasFDerivAt_kick dt hF2'
  let T := (kickCLM DF2 dt).comp ((driftCLM m dt).comp (kickCLM DF1 dt))
  have hderiv : HasFDerivAt (verletStepQP F m dt) T (q, p) :=
    hkick2.comp (q, p) (hdrift.comp (q, p) hkick1)
  have hJ : blockOfCLM T =
      verletStepBlockJacobian m dt (matrixOfCLM DF1) (matrixOfCLM DF2) := by
    dsimp [T, verletStepBlockJacobian]
    rw [blockOfCLM_comp, blockOfCLM_comp, blockOfCLM_kickCLM, blockOfCLM_driftCLM,
      blockOfCLM_kickCLM, mul_assoc]
  have hsym1 := force_matrix_symmetric hU1 hF1
  have hsym2 := force_matrix_symmetric hU2 hF2
  have hSp : blockOfCLM T ∈ Matrix.symplecticGroup (Fin N × Fin 3) ℝ := by
    rw [hJ]
    exact verletBlockJacobian_symplectic m dt (matrixOfCLM DF1) (matrixOfCLM DF2) hsym1 hsym2
  refine ⟨T, hderiv, hSp, ?_, SymplecticGroup.det_eq_one hSp⟩
  exact (SymplecticGroup.mem_iff').mp hSp

/-- Velocity-coordinate `(r, v)` Jacobian also has determinant `1` for any nonzero masses via conjugation by `diag(I, M)`. -/
theorem verletStep_det_one {N : ℕ} (m : Fin N → ℝ) (hm : ∀ i, m i ≠ 0)
    (J : Matrix ((Fin N × Fin 3) ⊕ (Fin N × Fin 3)) ((Fin N × Fin 3) ⊕ (Fin N × Fin 3)) ℝ)
    (hJ : J ∈ Matrix.symplecticGroup (Fin N × Fin 3) ℝ) :
    let S := Matrix.fromBlocks (1 : Matrix (Fin N × Fin 3) (Fin N × Fin 3) ℝ) 0 0
      (Matrix.diagonal (fun k : Fin N × Fin 3 => m k.1))
    (S⁻¹ * J * S).det = 1 := by
  intro S
  have hSdet : S.det ≠ 0 := by
    dsimp [S]
    rw [Matrix.det_fromBlocks_zero₂₁, Matrix.det_one, one_mul, Matrix.det_diagonal]
    exact Finset.prod_ne_zero_iff.mpr fun k _ => hm k.1
  have hSinv : S⁻¹.det = S.det⁻¹ := by
    rw [Matrix.det_nonsing_inv S]
    simp [Ring.inverse_eq_inv]
  rw [Matrix.det_mul, Matrix.det_mul, SymplecticGroup.det_eq_one hJ, mul_one, hSinv]
  exact inv_mul_cancel₀ hSdet

end AtomsLean.Verlet

end
