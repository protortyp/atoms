module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.LennardJones
public import AtomsLean.CellList
public import Mathlib.Data.Finset.Prod
public import FloatLib.Floats.Formats.BinaryInterchange.Format.Catalog
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.StandardModel
public import FloatLib.Floats.Formats.BinaryInterchange.Analysis.MixedError
public import FloatLib.Floats.Formats.BinaryInterchange.Model.Instances
public import FloatLib.Floats.Formats.BinaryInterchange.Arithmetic.SignedSemantics.Subtraction
public import FloatLib.Floats.Formats.BinaryInterchange.DirectedSemantics.Exact
public import FloatLib.Floats.Formats.BinaryInterchange.Operations.Proof.RoundToIntegral.Real
public import FloatLib.Floats.Formats.BinaryInterchange.IntervalSemantics.Order
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.NeighborList

open AtomsLean

/-- Configuration for a certified buffered periodic Verlet neighbor list (`r_list = rc + rSkin`). -/
structure VerletConfig (α : Type*) where
  rc : α
  rSkin : α
  deltaRound : α
  deriving Repr, BEq, DecidableEq

/-- Buffered Verlet neighbor list radius `r_list = rc + r_skin`. -/
noncomputable def VerletConfig.rList (cfg : VerletConfig ℝ) : ℝ :=
  cfg.rc + cfg.rSkin

/-- Validity predicate linking Verlet parameters, periodic box, and cell grid (`L_k / M_k ≥ rc + r_skin + delta_round`). -/
def VerletConfig.valid (cfg : VerletConfig ℝ) (box : PBC.Box ℝ) (g : CellList.CellGrid) : Prop :=
  box.pos ∧ 0 < cfg.rc ∧ 0 ≤ cfg.rSkin ∧ 0 ≤ cfg.deltaRound ∧
    cfg.deltaRound ≤ cfg.rSkin ∧
    g.minCells ∧
    cfg.rc + cfg.rSkin + cfg.deltaRound ≤ box.lx / g.nx ∧
    cfg.rc + cfg.rSkin + cfg.deltaRound ≤ box.ly / g.ny ∧
    cfg.rc + cfg.rSkin + cfg.deltaRound ≤ box.lz / g.nz

/-- Finite-precision cell-assignment perturbation bound: `cellApprox i` equals the exact cell of a point within `delta` of `ref i` under PBC. -/
def CellPerturbBound {N : ℕ} (box : PBC.Box ℝ) (g : CellList.CellGrid)
    (ref : Fin N → Vec3 ℝ) (cellApprox : Fin N → CellList.CellIdx) (delta : ℝ) : Prop :=
  ∀ i, ∃ ri' : Vec3 ℝ, ‖PBC.minImage box (ref i) ri'‖ ≤ delta ∧
    cellApprox i = CellList.cellOf box g ri'

/-- Finite-precision cutoff screening bound: any distinct pair with exact minimum-image distance `≤ rThresh - delta` is accepted. -/
def CutoffScreenBound {N : ℕ} (box : PBC.Box ℝ) (ref : Fin N → Vec3 ℝ)
    (rThresh delta : ℝ) (accept : Fin N → Fin N → Prop) : Prop :=
  ∀ i j, i ≠ j → ‖PBC.minImage box (ref i) (ref j)‖ ≤ rThresh - delta → accept i j

def offsets1DList : List ℤ := [-1, 0, 1]

def offsets3DList : List (ℤ × ℤ × ℤ) :=
  offsets1DList.flatMap fun dx =>
    offsets1DList.flatMap fun dy =>
      offsets1DList.map fun dz => (dx, dy, dz)

/-- Unbounded 27-neighbor candidate list for atom `i` under perturbed cell indices and acceptance predicate. -/
def verletCandList {N : ℕ} (g : CellList.CellGrid)
    (cellApprox : Fin N → CellList.CellIdx)
    (accept : Fin N → Fin N → Prop) [DecidableRel accept] (i : Fin N) : List (Fin N) :=
  offsets3DList.flatMap fun d =>
    (List.finRange N).filter fun j =>
      decide (i ≠ j ∧ cellApprox j = CellList.neighborCell g (cellApprox i) d ∧ accept i j)

/-- Capacity-truncated neighbor list stored for atom `i` (fixed-stride `maxNeighbors`). -/
def verletStoredNeighbors {N : ℕ} (g : CellList.CellGrid)
    (cellApprox : Fin N → CellList.CellIdx)
    (accept : Fin N → Fin N → Prop) [DecidableRel accept]
    (maxNeighbors : ℕ) (i : Fin N) : List (Fin N) :=
  (verletCandList g cellApprox accept i).take maxNeighbors

/-- Total number of dropped candidate entries across all atoms when capped at `maxNeighbors`. -/
def verletOverflowCount {N : ℕ} (g : CellList.CellGrid)
    (cellApprox : Fin N → CellList.CellIdx)
    (accept : Fin N → Fin N → Prop) [DecidableRel accept] (maxNeighbors : ℕ) : ℕ :=
  ∑ i : Fin N, ((verletCandList g cellApprox accept i).length - maxNeighbors)

noncomputable def top2PairStep (acc : ℝ × ℝ) (x : ℝ) : ℝ × ℝ :=
  if x ≥ acc.1 then (x, acc.1)
  else if x ≥ acc.2 then (acc.1, x)
  else acc

/-- Sum of the two largest values in `d` (with 0-padding for `N < 2`). -/
noncomputable def top2DispSum {N : ℕ} (d : Fin N → ℝ) : ℝ :=
  let p := (List.ofFn d).foldl top2PairStep (0, 0)
  p.1 + p.2

/-- Canonical ordered pairs `(i, j)` (`i < j`) extracted from per-atom neighbor sets within cutoff `rc`. -/
noncomputable def verletCutoffPairs {N : ℕ} (box : PBC.Box ℝ) (rc : ℝ)
    (r : Fin N → Vec3 ℝ) (stored : Fin N → Finset (Fin N)) : Finset (Fin N × Fin N) :=
  ((Finset.univ : Finset (Fin N)).biUnion fun i =>
    (stored i).image (fun j => (i, j))).filter fun ij =>
      ij.1 < ij.2 ∧ Vec3.normSq (PBC.minImage box (r ij.1) (r ij.2)) ≤ rc * rc

/-- Periodic LJ energy evaluated over stored Verlet neighbor sets. -/
noncomputable def verletLJEnergy {N : ℕ} (box : PBC.Box ℝ) (p : LennardJones.LJParams ℝ)
    (shifted : Bool := false) (r : Fin N → Vec3 ℝ) (stored : Fin N → Finset (Fin N)) : ℝ :=
  ∑ ij ∈ verletCutoffPairs box p.rc r stored,
    LennardJones.ljEnergyPairPBC p shifted box (r ij.1) (r ij.2)

/-! ### Executable `Float` Buffered Verlet Builder (for `Oracle.lean`) -/

structure VerletEvalResultFloat where
  cellGrid : CellList.CellGrid
  rList : Float
  dispLimit : Float
  maxDisp : Float
  top2DispSum : Float
  needsRebuild : Bool
  overflowCount : Nat
  counts : Array Nat
  offsets : Array Nat
  indices : Array Nat
  pairs : Array (Nat × Nat)
  deriving Repr

def buildVerletNeighborsFloat (positions refPositions : Array (Vec3 Float))
    (box : PBC.Box Float) (g : CellList.CellGrid) (rc rSkin deltaRound : Float)
    (maxNeighbors? : Option Nat) : VerletEvalResultFloat := Id.run do
  let n := positions.size
  let rList := rc + rSkin
  let dispLimit := rSkin - deltaRound
  let mut maxDisp : Float := 0.0
  let mut d1 : Float := 0.0
  let mut d2 : Float := 0.0
  for i in [:n] do
    let disp := PBC.minImageFloat box refPositions[i]! positions[i]!
    let dn := Vec3.normFloat disp
    if dn > maxDisp then
      maxDisp := dn
    if dn >= d1 then
      d2 := d1
      d1 := dn
    else if dn >= d2 then
      d2 := dn
  let top2Sum := d1 + d2
  let needsRebuild := top2Sum > dispLimit
  let totalCells := g.nx * g.ny * g.nz
  let linIdx (cx cy cz : Nat) : Nat := (cx * g.ny + cy) * g.nz + cz
  let mut atomCells : Array (Nat × Nat × Nat) := Array.mkEmpty n
  let mut buckets : Array (Array Nat) := Array.replicate totalCells #[]
  for i in [:n] do
    let ri := refPositions[i]!
    let cx := CellList.cell1DFloat g.nx box.lx ri.x
    let cy := CellList.cell1DFloat g.ny box.ly ri.y
    let cz := CellList.cell1DFloat g.nz box.lz ri.z
    atomCells := atomCells.push (cx, cy, cz)
    buckets := buckets.modify (linIdx cx cy cz) (·.push i)
  let offs : Array Int := #[-1, 0, 1]
  let rList2 := rList * rList
  let mut overflowCount : Nat := 0
  let mut counts : Array Nat := Array.mkEmpty n
  let mut offsets : Array Nat := Array.mkEmpty (n + 1)
  let mut indices : Array Nat := #[]
  let mut pairs : Array (Nat × Nat) := #[]
  offsets := offsets.push 0
  for i in [:n] do
    let ri := refPositions[i]!
    let (cx, cy, cz) := atomCells[i]!
    let mut cand : Array Nat := #[]
    for dx in offs do
      let ncx := CellList.neighbor1DFloat g.nx cx dx
      for dy in offs do
        let ncy := CellList.neighbor1DFloat g.ny cy dy
        for dz in offs do
          let ncz := CellList.neighbor1DFloat g.nz cz dz
          for j in buckets[linIdx ncx ncy ncz]! do
            if j != i then
              let d := PBC.minImageFloat box ri refPositions[j]!
              if Vec3.normSq d <= rList2 then
                cand := cand.push j
    let sortedCand := cand.qsort (· < ·)
    let stored ← match maxNeighbors? with
      | none => pure sortedCand
      | some cap =>
        if sortedCand.size > cap then
          overflowCount := overflowCount + (sortedCand.size - cap)
          pure (sortedCand.extract 0 cap)
        else
          pure sortedCand
    counts := counts.push stored.size
    for j in stored do
      indices := indices.push j
      if i < j then
        pairs := pairs.push (i, j)
    offsets := offsets.push indices.size
  return {
    cellGrid := g
    rList := rList
    dispLimit := dispLimit
    maxDisp := maxDisp
    top2DispSum := top2Sum
    needsRebuild := needsRebuild
    overflowCount := overflowCount
    counts := counts
    offsets := offsets
    indices := indices
    pairs := pairs
  }

/-! ### Private PBC & Cell-Grid Helpers -/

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

private theorem abs_minImage1D_add_int_mul_le {L : ℝ} (hL : 0 < L) (dx : ℝ) (m : ℤ) :
    |PBC.minImage1D L (dx + (m : ℝ) * L)| ≤ |PBC.minImage1D L dx| := by
  have hNe : L ≠ 0 := ne_of_gt hL
  have h1 : |PBC.minImage1D L (dx + (m : ℝ) * L)| =
      L * |(dx + (m : ℝ) * L) / L - (PBC.symRound ((dx + (m : ℝ) * L) / L) : ℝ)| := by
    unfold PBC.minImage1D
    rw [show dx + (m : ℝ) * L - L * (PBC.symRound ((dx + (m : ℝ) * L) / L) : ℝ) =
      L * ((dx + (m : ℝ) * L) / L - (PBC.symRound ((dx + (m : ℝ) * L) / L) : ℝ)) by field_simp]
    rw [abs_mul, abs_of_pos hL]
  have h2 : |PBC.minImage1D L dx| = L * |dx / L - (PBC.symRound (dx / L) : ℝ)| := by
    unfold PBC.minImage1D
    rw [show dx - L * (PBC.symRound (dx / L) : ℝ) =
      L * (dx / L - (PBC.symRound (dx / L) : ℝ)) by field_simp]
    rw [abs_mul, abs_of_pos hL]
  have hmin := abs_sub_symRound_le_abs_sub_int ((dx + (m : ℝ) * L) / L) (PBC.symRound (dx / L) + m)
  have hshift : (dx + (m : ℝ) * L) / L - ((PBC.symRound (dx / L) + m : ℤ) : ℝ) =
      dx / L - (PBC.symRound (dx / L) : ℝ) := by
    push_cast
    field_simp
    ring
  rw [hshift] at hmin
  rw [h1, h2]
  exact mul_le_mul_of_nonneg_left hmin (le_of_lt hL)

private theorem abs_minImage1D_add_int_mul {L : ℝ} (hL : 0 < L) (dx : ℝ) (m : ℤ) :
    |PBC.minImage1D L (dx + (m : ℝ) * L)| = |PBC.minImage1D L dx| := by
  refine le_antisymm (abs_minImage1D_add_int_mul_le hL dx m) ?_
  have h := abs_minImage1D_add_int_mul_le hL (dx + (m : ℝ) * L) (-m)
  have heq : dx + (m : ℝ) * L + ((-m : ℤ) : ℝ) * L = dx := by
    push_cast
    ring
  rwa [heq] at h

private theorem minImage1D_triangle_disp {L : ℝ} (hL : 0 < L) (refi refj ri rj : ℝ) :
    |PBC.minImage1D L (refj - refi)| ≤
      |PBC.minImage1D L (rj - ri)| + |PBC.minImage1D L (ri - refi)| + |PBC.minImage1D L (rj - refj)| := by
  let di := PBC.minImage1D L (ri - refi)
  let dj := PBC.minImage1D L (rj - refj)
  let ki := PBC.symRound ((ri - refi) / L)
  let kj := PBC.symRound ((rj - refj) / L)
  have hri : refi = ri - di - L * (ki : ℝ) := by
    dsimp [di, ki, PBC.minImage1D]
    ring
  have hrj : refj = rj - dj - L * (kj : ℝ) := by
    dsimp [dj, kj, PBC.minImage1D]
    ring
  have hdiff : refj - refi = ((rj - ri) - (dj - di)) + ((ki - kj : ℤ) : ℝ) * L := by
    rw [hri, hrj]
    push_cast
    ring
  rw [hdiff, abs_minImage1D_add_int_mul hL]
  have hsub := (abs_sub_le_iff.mp (abs_minImage1D_sub_le hL (rj - ri) ((rj - ri) - (dj - di)))).1
  have hdd : |((rj - ri) - (dj - di)) - (rj - ri)| = |di - dj| := by
    congr 1
    ring
  rw [hdd] at hsub
  have hab : |di - dj| ≤ |di| + |dj| := abs_sub _ _
  linarith

private def absVec (v : Vec3 ℝ) : Vec3 ℝ := ⟨|v.x|, |v.y|, |v.z|⟩

private theorem norm_absVec (v : Vec3 ℝ) : ‖absVec v‖ = ‖v‖ := by
  rw [← sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)]
  rw [Vec3.norm_sq_eq_normSq, Vec3.norm_sq_eq_normSq]
  simp [absVec, Vec3.normSq, Vec3.dot]

private theorem cell1D_bounds {M : ℕ} (hM : 0 < M) {L : ℝ} (hL : 0 < L) (x : ℝ) :
    0 ≤ ⌊PBC.wrapPos1D L x / (L / M)⌋ ∧ ⌊PBC.wrapPos1D L x / (L / M)⌋ < (M : ℤ) := by
  have hMpos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hw : 0 < L / (M : ℝ) := div_pos hL hMpos
  have h0 : 0 ≤ PBC.wrapPos1D L x := PBC.wrapPos1D_nonneg hL x
  have hlt : PBC.wrapPos1D L x < L := PBC.wrapPos1D_lt hL x
  have hdiv0 : 0 ≤ PBC.wrapPos1D L x / (L / (M : ℝ)) := div_nonneg h0 (le_of_lt hw)
  have hdivM : PBC.wrapPos1D L x / (L / (M : ℝ)) < (M : ℝ) := by
    have h1 : PBC.wrapPos1D L x / (L / (M : ℝ)) < L / (L / (M : ℝ)) :=
      div_lt_div_of_pos_right hlt hw
    have hLne : L ≠ 0 := ne_of_gt hL
    have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
    have h2 : L / (L / (M : ℝ)) = (M : ℝ) := by field_simp
    linarith
  refine ⟨Int.floor_nonneg.mpr hdiv0, Int.floor_lt.mpr ?_⟩
  simpa using hdivM

private theorem coe_cell1D_eq_emod {M : ℕ} (hM : 0 < M) {L : ℝ} (hL : 0 < L) (x : ℝ) :
    (CellList.cell1D M L x : ℤ) = ⌊x / (L / (M : ℝ))⌋ % (M : ℤ) := by
  have ⟨h0, hlt⟩ := cell1D_bounds hM hL x
  have hcast : (CellList.cell1D M L x : ℤ) = ⌊PBC.wrapPos1D L x / (L / (M : ℝ))⌋ := by
    unfold CellList.cell1D
    exact Int.toNat_of_nonneg h0
  have hLne : L ≠ 0 := ne_of_gt hL
  have hMne : (M : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.ne_of_gt hM)
  have hwrap : PBC.wrapPos1D L x / (L / (M : ℝ)) =
      x / (L / (M : ℝ)) - (((M : ℤ) * ⌊x / L⌋ : ℤ) : ℝ) := by
    unfold PBC.wrapPos1D
    push_cast
    field_simp
  rw [hcast, hwrap, Int.floor_sub_intCast]
  have hmod : (⌊x / (L / (M : ℝ))⌋ - (M : ℤ) * ⌊x / L⌋) % (M : ℤ) =
      ⌊x / (L / (M : ℝ))⌋ - (M : ℤ) * ⌊x / L⌋ := by
    refine Int.emod_eq_of_lt ?_ ?_
    · rw [← Int.floor_sub_intCast, ← hwrap]; exact h0
    · rw [← Int.floor_sub_intCast, ← hwrap]; exact hlt
  have hsub : (⌊x / (L / (M : ℝ))⌋ - (M : ℤ) * ⌊x / L⌋) % (M : ℤ) =
      ⌊x / (L / (M : ℝ))⌋ % (M : ℤ) := by
    rw [sub_eq_add_neg, ← mul_neg]
    exact Int.add_mul_emod_self_left _ _ _
  rw [← hmod, hsub]

private theorem minImage1D_cell_offset {M : ℕ} (hM : 0 < M) {L rc : ℝ} (hL : 0 < L)
    (hrc : rc ≤ L / (M : ℝ)) (xi xj : ℝ)
    (hdx : |PBC.minImage1D L (xj - xi)| ≤ rc) :
    ∃ d ∈ CellList.offsets1D, CellList.cell1D M L xj = CellList.neighbor1D M (CellList.cell1D M L xi) d := by
  let dx := PBC.minImage1D L (xj - xi)
  let k := PBC.symRound ((xj - xi) / L)
  have hxj : xj = xi + dx + L * (k : ℝ) := by
    dsimp [dx, k, PBC.minImage1D]
    ring
  have hMpos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  have hw : 0 < L / (M : ℝ) := div_pos hL hMpos
  have hLne : L ≠ 0 := ne_of_gt hL
  have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
  have hdiv : xj / (L / (M : ℝ)) =
      (xi / (L / (M : ℝ)) + dx / (L / (M : ℝ))) + (((M : ℤ) * k : ℤ) : ℝ) := by
    rw [hxj]
    push_cast
    field_simp
  have hfloor : ⌊xj / (L / (M : ℝ))⌋ =
      ⌊xi / (L / (M : ℝ)) + dx / (L / (M : ℝ))⌋ + (M : ℤ) * k := by
    rw [hdiv, Int.floor_add_intCast]
  let d : ℤ := ⌊xi / (L / (M : ℝ)) + dx / (L / (M : ℝ))⌋ - ⌊xi / (L / (M : ℝ))⌋
  have hdx_w : |dx / (L / (M : ℝ))| ≤ 1 := by
    have hle : |dx| ≤ L / (M : ℝ) := le_trans hdx hrc
    rw [abs_div, abs_of_pos hw]
    exact (div_le_one hw).mpr hle
  have hdx_bounds := abs_le.mp hdx_w
  have hd_lo : -1 ≤ d := by
    have h1 : xi / (L / (M : ℝ)) + ((-1 : ℤ) : ℝ) ≤
        xi / (L / (M : ℝ)) + dx / (L / (M : ℝ)) := by
      push_cast
      linarith [hdx_bounds.1]
    have h2 := Int.floor_mono h1
    rw [Int.floor_add_intCast] at h2
    omega
  have hd_hi : d ≤ 1 := by
    have h1 : xi / (L / (M : ℝ)) + dx / (L / (M : ℝ)) ≤
        xi / (L / (M : ℝ)) + ((1 : ℤ) : ℝ) := by
      push_cast
      linarith [hdx_bounds.2]
    have h2 := Int.floor_mono h1
    rw [Int.floor_add_intCast] at h2
    omega
  have hd_mem : d ∈ CellList.offsets1D := by
    simp only [CellList.offsets1D, Finset.mem_insert, Finset.mem_singleton]
    omega
  refine ⟨d, hd_mem, ?_⟩
  have hmod : (CellList.cell1D M L xj : ℤ) = ((CellList.cell1D M L xi : ℤ) + d) % (M : ℤ) := by
    rw [coe_cell1D_eq_emod hM hL xj, coe_cell1D_eq_emod hM hL xi, hfloor]
    have hfl : ⌊xi / (L / (M : ℝ)) + dx / (L / (M : ℝ))⌋ + (M : ℤ) * k =
        (⌊xi / (L / (M : ℝ))⌋ + d) + (M : ℤ) * k := by
      dsimp [d]
      ring
    rw [hfl, Int.add_mul_emod_self_left]
    symm
    exact Int.emod_add_emod _ _ _
  unfold CellList.neighbor1D
  rw [← hmod, Int.toNat_natCast]

private theorem minImage_comp_le {d : Vec3 ℝ} {rc : ℝ} (hrc : 0 ≤ rc)
    (hnorm : Vec3.normSq d ≤ rc * rc) :
    |d.x| ≤ rc ∧ |d.y| ≤ rc ∧ |d.z| ≤ rc := by
  have hx2 : d.x * d.x ≤ rc * rc := by
    have hy : 0 ≤ d.y * d.y := mul_self_nonneg d.y
    have hz : 0 ≤ d.z * d.z := mul_self_nonneg d.z
    have hns : Vec3.normSq d = d.x * d.x + d.y * d.y + d.z * d.z := rfl
    linarith
  have hy2 : d.y * d.y ≤ rc * rc := by
    have hx : 0 ≤ d.x * d.x := mul_self_nonneg d.x
    have hz : 0 ≤ d.z * d.z := mul_self_nonneg d.z
    have hns : Vec3.normSq d = d.x * d.x + d.y * d.y + d.z * d.z := rfl
    linarith
  have hz2 : d.z * d.z ≤ rc * rc := by
    have hx : 0 ≤ d.x * d.x := mul_self_nonneg d.x
    have hy : 0 ≤ d.y * d.y := mul_self_nonneg d.y
    have hns : Vec3.normSq d = d.x * d.x + d.y * d.y + d.z * d.z := rfl
    linarith
  have of_sq : ∀ t : ℝ, t * t ≤ rc * rc → |t| ≤ rc := fun t ht => by
    rw [← sq] at ht
    nlinarith [sq_abs t, abs_nonneg t]
  exact ⟨of_sq d.x hx2, of_sq d.y hy2, of_sq d.z hz2⟩

private theorem neighbor1D_inj {M c : ℕ} (hM : 3 ≤ M) {d₁ d₂ : ℤ}
    (hd₁ : d₁ ∈ CellList.offsets1D) (hd₂ : d₂ ∈ CellList.offsets1D)
    (heq : CellList.neighbor1D M c d₁ = CellList.neighbor1D M c d₂) : d₁ = d₂ := by
  have hMpos : (0 : ℤ) < (M : ℤ) := by omega
  have h1 : 0 ≤ ((c : ℤ) + d₁) % (M : ℤ) := Int.emod_nonneg _ (ne_of_gt hMpos)
  have h2 : 0 ≤ ((c : ℤ) + d₂) % (M : ℤ) := Int.emod_nonneg _ (ne_of_gt hMpos)
  unfold CellList.neighbor1D at heq
  have heqZ : ((c : ℤ) + d₁) % (M : ℤ) = ((c : ℤ) + d₂) % (M : ℤ) := by omega
  have hdvd : (M : ℤ) ∣ (d₁ - d₂) := by
    have hsub : (((c : ℤ) + d₁) - ((c : ℤ) + d₂)) % (M : ℤ) = 0 := by
      rw [Int.sub_emod, heqZ, sub_self, Int.zero_emod]
    have hdiff : ((c : ℤ) + d₁) - ((c : ℤ) + d₂) = d₁ - d₂ := by ring
    rw [hdiff] at hsub
    exact Int.dvd_of_emod_eq_zero hsub
  simp only [CellList.offsets1D, Finset.mem_insert, Finset.mem_singleton] at hd₁ hd₂
  rcases hd₁ with rfl | rfl | rfl <;> rcases hd₂ with rfl | rfl | rfl <;> try rfl
  all_goals
    rcases hdvd with ⟨q, hq⟩
    have hM3 : (3 : ℤ) ≤ (M : ℤ) := by omega
    rcases le_or_gt q 0 with hq0 | hq0
    · rcases eq_or_lt_of_le hq0 with rfl | hqn <;> nlinarith
    · nlinarith

private theorem neighborCell_inj {g : CellList.CellGrid} (hmin : g.minCells) (c : CellList.CellIdx)
    {d₁ d₂ : ℤ × ℤ × ℤ} (hd₁ : d₁ ∈ CellList.offsets3D) (hd₂ : d₂ ∈ CellList.offsets3D)
    (heq : CellList.neighborCell g c d₁ = CellList.neighborCell g c d₂) : d₁ = d₂ := by
  simp only [CellList.offsets3D, Finset.mem_product] at hd₁ hd₂
  unfold CellList.neighborCell at heq
  have hx := Prod.ext_iff.mp heq
  have hyz := Prod.ext_iff.mp hx.2
  have hx' := neighbor1D_inj hmin.1 hd₁.1 hd₂.1 hx.1
  have hy' := neighbor1D_inj hmin.2.1 hd₁.2.1 hd₂.2.1 hyz.1
  have hz' := neighbor1D_inj hmin.2.2 hd₁.2.2 hd₂.2.2 hyz.2
  ext <;> simp [hx', hy', hz']

private theorem mem_offsets3DList_iff (d : ℤ × ℤ × ℤ) :
    d ∈ offsets3DList ↔ d ∈ CellList.offsets3D := by
  simp only [offsets3DList, offsets1DList, CellList.offsets3D, CellList.offsets1D,
    List.mem_flatMap, List.mem_map, List.mem_cons, List.not_mem_nil, or_false,
    Finset.mem_product, Finset.mem_insert, Finset.mem_singleton]
  constructor
  · rintro ⟨dx, hdx, dy, hdy, dz, hdz, h⟩
    cases h
    exact ⟨hdx, hdy, hdz⟩
  · rintro ⟨hdx, hdy, hdz⟩
    exact ⟨d.1, hdx, d.2.1, hdy, d.2.2, hdz, by ext <;> rfl⟩

private theorem offsets3DList_nodup : offsets3DList.Nodup := by
  decide

/-! ### Top-2 Displacement Fold Helpers -/

private theorem top2PairStep_inv (acc : ℝ × ℝ) (x : ℝ) (hacc : acc.2 ≤ acc.1) :
    (top2PairStep acc x).2 ≤ (top2PairStep acc x).1 ∧
    acc.1 ≤ (top2PairStep acc x).1 ∧
    acc.2 ≤ (top2PairStep acc x).2 ∧
    x ≤ (top2PairStep acc x).1 := by
  unfold top2PairStep
  split_ifs with h1 h2
  · exact ⟨h1, h1, hacc, le_rfl⟩
  · have hx1 : x ≤ acc.1 := le_of_lt (not_le.mp h1)
    exact ⟨hx1, le_rfl, h2, hx1⟩
  · have hx1 : x ≤ acc.1 := le_of_lt (not_le.mp h1)
    exact ⟨hacc, le_rfl, le_rfl, hx1⟩

private theorem top2PairStep_sum_ge (acc : ℝ × ℝ) (u v : ℝ)
    (_hacc : acc.2 ≤ acc.1) (hu : u ≤ acc.1) :
    u + v ≤ (top2PairStep acc v).1 + (top2PairStep acc v).2 := by
  unfold top2PairStep
  split_ifs with h1 h2
  · linarith
  · linarith
  · have hv2 : v < acc.2 := not_le.mp h2
    linarith

private theorem foldl_top2PairStep_inv (l : List ℝ) (acc : ℝ × ℝ) (hacc : acc.2 ≤ acc.1) :
    (l.foldl top2PairStep acc).2 ≤ (l.foldl top2PairStep acc).1 ∧
    acc.1 ≤ (l.foldl top2PairStep acc).1 ∧
    acc.2 ≤ (l.foldl top2PairStep acc).2 := by
  induction l generalizing acc with
  | nil => exact ⟨hacc, le_rfl, le_rfl⟩
  | cons x xs ih =>
    have hstep := top2PairStep_inv acc x hacc
    have ih' := ih (top2PairStep acc x) hstep.1
    exact ⟨ih'.1, hstep.2.1.trans ih'.2.1, hstep.2.2.1.trans ih'.2.2⟩

private theorem foldl_top2PairStep_pair_le (l₁ l₂ l₃ : List ℝ) (u v : ℝ) (acc : ℝ × ℝ)
    (hacc : acc.2 ≤ acc.1) :
    u + v ≤ ((l₁ ++ u :: l₂ ++ v :: l₃).foldl top2PairStep acc).1 +
            ((l₁ ++ u :: l₂ ++ v :: l₃).foldl top2PairStep acc).2 := by
  rw [List.append_assoc, List.foldl_append]
  have h1 := foldl_top2PairStep_inv l₁ acc hacc
  set acc1 := l₁.foldl top2PairStep acc
  simp only [List.foldl_cons, List.cons_append, List.foldl_append]
  have hstep1 := top2PairStep_inv acc1 u h1.1
  set acc2 := top2PairStep acc1 u
  have h2 := foldl_top2PairStep_inv l₂ acc2 hstep1.1
  set acc3 := l₂.foldl top2PairStep acc2
  have hu : u ≤ acc3.1 := hstep1.2.2.2.trans h2.2.1
  have hsum := top2PairStep_sum_ge acc3 u v h2.1 hu
  have hstep2 := top2PairStep_inv acc3 v h2.1
  have h3 := foldl_top2PairStep_inv l₃ (top2PairStep acc3 v) hstep2.1
  linarith [h3.2.1, h3.2.2]

/-! ### Public Certified Neighbor-List Theorems (Sprint 1) -/

/-- **S1-01**: Unconditional PBC minimum-image triangle inequality across arbitrary periodic wraps. -/
theorem minImage_triangle_disp (box : PBC.Box ℝ) (hbox : box.pos) (refi refj ri rj : Vec3 ℝ) :
    ‖PBC.minImage box refi refj‖ ≤
      ‖PBC.minImage box ri rj‖ + ‖PBC.minImage box refi ri‖ + ‖PBC.minImage box refj rj‖ := by
  let a := PBC.minImage box ri rj
  let b := PBC.minImage box refi ri
  let c := PBC.minImage box refj rj
  let d := PBC.minImage box refi refj
  let u := absVec a + absVec b + absVec c
  have hx : |d.x| ≤ u.x := by
    simpa [a, b, c, d, u, absVec, PBC.minImage, PBC.minImageVec] using
      minImage1D_triangle_disp hbox.1 refi.x refj.x ri.x rj.x
  have hy : |d.y| ≤ u.y := by
    simpa [a, b, c, d, u, absVec, PBC.minImage, PBC.minImageVec] using
      minImage1D_triangle_disp hbox.2.1 refi.y refj.y ri.y rj.y
  have hz : |d.z| ≤ u.z := by
    simpa [a, b, c, d, u, absVec, PBC.minImage, PBC.minImageVec] using
      minImage1D_triangle_disp hbox.2.2 refi.z refj.z ri.z rj.z
  have hsq : Vec3.normSq d ≤ Vec3.normSq u := by
    have h0x : 0 ≤ |d.x| := abs_nonneg _
    have h0y : 0 ≤ |d.y| := abs_nonneg _
    have h0z : 0 ≤ |d.z| := abs_nonneg _
    have hx2 : d.x * d.x ≤ u.x * u.x := by nlinarith [sq_abs d.x]
    have hy2 : d.y * d.y ≤ u.y * u.y := by nlinarith [sq_abs d.y]
    have hz2 : d.z * d.z ≤ u.z * u.z := by nlinarith [sq_abs d.z]
    change d.x * d.x + d.y * d.y + d.z * d.z ≤ u.x * u.x + u.y * u.y + u.z * u.z
    linarith
  have hnorm_du : ‖d‖ ≤ ‖u‖ := by
    rw [← sq_le_sq₀ (norm_nonneg d) (norm_nonneg u)]
    rw [Vec3.norm_sq_eq_normSq, Vec3.norm_sq_eq_normSq]
    exact hsq
  have htri : ‖u‖ ≤ ‖absVec a‖ + ‖absVec b‖ + ‖absVec c‖ := by
    have h1 := norm_add_le (absVec a + absVec b) (absVec c)
    have h2 := norm_add_le (absVec a) (absVec b)
    exact h1.trans (add_le_add h2 le_rfl)
  rw [norm_absVec, norm_absVec, norm_absVec] at htri
  exact hnorm_du.trans htri

/-- **S1-02**: Overflow count is zero iff every atom's candidate neighbor list fits within `maxNeighbors`. -/
theorem verletOverflowCount_eq_zero_iff {N : ℕ} (g : CellList.CellGrid)
    (cellApprox : Fin N → CellList.CellIdx)
    (accept : Fin N → Fin N → Prop) [DecidableRel accept] (maxNeighbors : ℕ) :
    verletOverflowCount g cellApprox accept maxNeighbors = 0 ↔
      ∀ i, (verletCandList g cellApprox accept i).length ≤ maxNeighbors := by
  unfold verletOverflowCount
  rw [Finset.sum_eq_zero_iff]
  simp [Nat.sub_eq_zero_iff_le]

/-- Candidate neighbor lists have no duplicate atom indices when `3 ≤ nx, ny, nz`. -/
theorem verletCandList_nodup {N : ℕ} (g : CellList.CellGrid) (hmin : g.minCells)
    (cellApprox : Fin N → CellList.CellIdx)
    (accept : Fin N → Fin N → Prop) [DecidableRel accept] (i : Fin N) :
    (verletCandList g cellApprox accept i).Nodup := by
  unfold verletCandList
  rw [List.nodup_flatMap]
  refine ⟨fun d _ => (List.nodup_finRange N).filter _, ?_⟩
  refine offsets3DList_nodup.pairwise_of_forall_ne fun d₁ hd₁ d₂ hd₂ hne => ?_
  intro j hj₁ hj₂
  simp only [List.mem_filter, List.mem_finRange, decide_eq_true_eq, true_and] at hj₁ hj₂
  have heq : CellList.neighborCell g (cellApprox i) d₁ = CellList.neighborCell g (cellApprox i) d₂ :=
    hj₁.2.1.symm.trans hj₂.2.1
  have hd : d₁ = d₂ := neighborCell_inj hmin (cellApprox i)
    ((mem_offsets3DList_iff d₁).mp hd₁) ((mem_offsets3DList_iff d₂).mp hd₂) heq
  exact hne hd

/-- **S1-03**: Under `VerletConfig.valid`, cell-boundary rounding bound `≤ deltaRound`, cutoff screening slack `≤ deltaRound`, and `overflowCount = 0`, every pair within `rList - deltaRound` is stored. -/
theorem verletBuild_complete {N : ℕ} (box : PBC.Box ℝ) (g : CellList.CellGrid)
    (cfg : VerletConfig ℝ) (ref : Fin N → Vec3 ℝ)
    (cellApprox : Fin N → CellList.CellIdx)
    (accept : Fin N → Fin N → Prop) [DecidableRel accept] (maxNeighbors : ℕ)
    (hcfg : cfg.valid box g)
    (hcell : CellPerturbBound box g ref cellApprox cfg.deltaRound)
    (hcut : CutoffScreenBound box ref cfg.rList cfg.deltaRound accept)
    (hovf : verletOverflowCount g cellApprox accept maxNeighbors = 0) :
    ∀ i j, i ≠ j → ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound →
      j ∈ verletStoredNeighbors g cellApprox accept maxNeighbors i := by
  intro i j hij hdist
  have hlen : (verletCandList g cellApprox accept i).length ≤ maxNeighbors :=
    (verletOverflowCount_eq_zero_iff g cellApprox accept maxNeighbors).mp hovf i
  unfold verletStoredNeighbors
  rw [List.take_of_length_le hlen]
  rcases hcfg with ⟨hbox, hrc, hrSkin, hdelta0, hdelta_le, hmin, hgx, hgy, hgz⟩
  have hacc : accept i j := hcut i j hij hdist
  rcases hcell i with ⟨ri', hri'_dist, hci⟩
  rcases hcell j with ⟨rj', hrj'_dist, hcj⟩
  have htri := minImage_triangle_disp box hbox ri' rj' (ref i) (ref j)
  have hflip : ‖PBC.minImage box ri' (ref i)‖ = ‖PBC.minImage box (ref i) ri'‖ := by
    rw [PBC.minImage_neg, norm_neg]
  have hflip2 : ‖PBC.minImage box rj' (ref j)‖ = ‖PBC.minImage box (ref j) rj'‖ := by
    rw [PBC.minImage_neg, norm_neg]
  rw [hflip, hflip2] at htri
  have hr_eff_nonneg : 0 ≤ cfg.rc + cfg.rSkin + cfg.deltaRound := by linarith
  have hpert_norm : ‖PBC.minImage box ri' rj'‖ ≤ cfg.rc + cfg.rSkin + cfg.deltaRound := by
    have hrlist : cfg.rList = cfg.rc + cfg.rSkin := rfl
    linarith
  have hpert_sq : Vec3.normSq (PBC.minImage box ri' rj') ≤
      (cfg.rc + cfg.rSkin + cfg.deltaRound) * (cfg.rc + cfg.rSkin + cfg.deltaRound) := by
    rw [Vec3.normSq_eq_norm_sq, ← sq]
    nlinarith [norm_nonneg (PBC.minImage box ri' rj')]
  have hcomp := minImage_comp_le hr_eff_nonneg hpert_sq
  have hnx : 0 < g.nx := by have := hmin.1; omega
  have hny : 0 < g.ny := by have := hmin.2.1; omega
  have hnz : 0 < g.nz := by have := hmin.2.2; omega
  have hdx_def : (PBC.minImage box ri' rj').x = PBC.minImage1D box.lx (rj' - ri').x := rfl
  have hdy_def : (PBC.minImage box ri' rj').y = PBC.minImage1D box.ly (rj' - ri').y := rfl
  have hdz_def : (PBC.minImage box ri' rj').z = PBC.minImage1D box.lz (rj' - ri').z := rfl
  obtain ⟨dx, hdx_mem, hdx_eq⟩ := minImage1D_cell_offset hnx hbox.1 hgx ri'.x rj'.x
    (by simpa [hdx_def] using hcomp.1)
  obtain ⟨dy, hdy_mem, hdy_eq⟩ := minImage1D_cell_offset hny hbox.2.1 hgy ri'.y rj'.y
    (by simpa [hdy_def] using hcomp.2.1)
  obtain ⟨dz, hdz_mem, hdz_eq⟩ := minImage1D_cell_offset hnz hbox.2.2 hgz ri'.z rj'.z
    (by simpa [hdz_def] using hcomp.2.2)
  have hneigh : cellApprox j = CellList.neighborCell g (cellApprox i) (dx, dy, dz) := by
    rw [hci, hcj]
    unfold CellList.cellOf CellList.neighborCell
    exact Prod.ext hdx_eq (Prod.ext hdy_eq hdz_eq)
  have hd_mem : (dx, dy, dz) ∈ offsets3DList := by
    rw [mem_offsets3DList_iff]
    simp only [CellList.offsets3D, Finset.mem_product]
    exact ⟨hdx_mem, hdy_mem, hdz_mem⟩
  unfold verletCandList
  rw [List.mem_flatMap]
  refine ⟨(dx, dy, dz), hd_mem, ?_⟩
  simp only [List.mem_filter, List.mem_finRange, decide_eq_true_eq, true_and]
  exact ⟨hij, hneigh, hacc⟩

/-- Corollary: At build time `r = ref`, every pair within `rc` is captured whenever `verletBuild_complete` hypotheses hold. -/
theorem verletBuild_complete_rc {N : ℕ} (box : PBC.Box ℝ) (g : CellList.CellGrid)
    (cfg : VerletConfig ℝ) (ref : Fin N → Vec3 ℝ)
    (cellApprox : Fin N → CellList.CellIdx)
    (accept : Fin N → Fin N → Prop) [DecidableRel accept] (maxNeighbors : ℕ)
    (hcfg : cfg.valid box g)
    (hcell : CellPerturbBound box g ref cellApprox cfg.deltaRound)
    (hcut : CutoffScreenBound box ref cfg.rList cfg.deltaRound accept)
    (hovf : verletOverflowCount g cellApprox accept maxNeighbors = 0) :
    ∀ i j, i ≠ j → ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rc →
      j ∈ verletStoredNeighbors g cellApprox accept maxNeighbors i := by
  intro i j hij hrc_le
  have hdelta_le : cfg.deltaRound ≤ cfg.rSkin := hcfg.2.2.2.2.1
  have hr_le : ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound := by
    unfold VerletConfig.rList
    linarith
  exact verletBuild_complete box g cfg ref cellApprox accept maxNeighbors hcfg hcell hcut hovf
    i j hij hr_le

/-- **S1-04**: Multi-step reuse completeness under pairwise PBC displacement bound `d_i + d_j ≤ rSkin - deltaRound`. -/
theorem verletReuse_complete_of_disp {N : ℕ} (box : PBC.Box ℝ) (hbox : box.pos)
    (cfg : VerletConfig ℝ) (ref r : Fin N → Vec3 ℝ) (stored : Fin N → Finset (Fin N))
    (hcomplete : ∀ i j, i ≠ j →
      ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound → j ∈ stored i)
    (hdisp : ∀ i j, i ≠ j →
      ‖PBC.minImage box (ref i) (r i)‖ + ‖PBC.minImage box (ref j) (r j)‖ ≤
        cfg.rSkin - cfg.deltaRound) :
    ∀ i j, i ≠ j → ‖PBC.minImage box (r i) (r j)‖ ≤ cfg.rc → j ∈ stored i := by
  intro i j hij hrc
  have htri := minImage_triangle_disp box hbox (ref i) (ref j) (r i) (r j)
  have hd := hdisp i j hij
  have href : ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound := by
    unfold VerletConfig.rList
    linarith
  exact hcomplete i j hij href

/-- Pairwise sum of any two distinct entries in `d` is bounded by `top2DispSum d`. -/
theorem add_le_top2DispSum {N : ℕ} (d : Fin N → ℝ) (i j : Fin N) (hij : i ≠ j) :
    d i + d j ≤ top2DispSum d := by
  let xs := List.ofFn d
  have split_lt : ∀ (a b : Fin N), a < b →
      ∃ l₁ l₂ l₃ : List ℝ, xs = l₁ ++ d a :: l₂ ++ d b :: l₃ := by
    intro a b hab
    have hlen : xs.length = N := List.length_ofFn
    have hb : (b : ℕ) < xs.length := by rw [hlen]; exact b.isLt
    have htake_len : (xs.take (b : ℕ)).length = (b : ℕ) := by
      rw [List.length_take, min_eq_left (le_of_lt hb)]
    have ha_take : (a : ℕ) < (xs.take (b : ℕ)).length := by
      rw [htake_len]
      exact hab
    have hsplit_b : xs = xs.take (b : ℕ) ++ d b :: xs.drop ((b : ℕ) + 1) := by
      have h1 := (List.take_append_drop (b : ℕ) xs).symm
      rw [List.drop_eq_getElem_cons hb] at h1
      simpa [xs] using h1
    have hsplit_a : xs.take (b : ℕ) =
        (xs.take (b : ℕ)).take (a : ℕ) ++ d a :: (xs.take (b : ℕ)).drop ((a : ℕ) + 1) := by
      have h1 := (List.take_append_drop (a : ℕ) (xs.take (b : ℕ))).symm
      rw [List.drop_eq_getElem_cons ha_take, List.getElem_take] at h1
      simpa [xs] using h1
    have hres : xs = (xs.take (b : ℕ)).take (a : ℕ) ++ d a ::
        (xs.take (b : ℕ)).drop ((a : ℕ) + 1) ++ d b :: xs.drop ((b : ℕ) + 1) := by
      conv_lhs => rw [hsplit_b, hsplit_a]
    exact ⟨_, _, _, hres⟩
  rcases lt_or_gt_of_ne hij with hab | hba
  · obtain ⟨l₁, l₂, l₃, hxs⟩ := split_lt i j hab
    unfold top2DispSum
    change d i + d j ≤ (xs.foldl top2PairStep (0, 0)).1 + (xs.foldl top2PairStep (0, 0)).2
    rw [hxs]
    exact foldl_top2PairStep_pair_le l₁ l₂ l₃ (d i) (d j) (0, 0) le_rfl
  · obtain ⟨l₁, l₂, l₃, hxs⟩ := split_lt j i hba
    unfold top2DispSum
    change d i + d j ≤ (xs.foldl top2PairStep (0, 0)).1 + (xs.foldl top2PairStep (0, 0)).2
    rw [add_comm (d i) (d j), hxs]
    exact foldl_top2PairStep_pair_le l₁ l₂ l₃ (d j) (d i) (0, 0) le_rfl

/-- **S1-05a**: Multi-step reuse completeness under the top-2 PBC displacement criterion `d1 + d2 ≤ rSkin - deltaRound`. -/
theorem verletReuse_complete_of_top2 {N : ℕ} (box : PBC.Box ℝ) (hbox : box.pos)
    (cfg : VerletConfig ℝ) (ref r : Fin N → Vec3 ℝ) (stored : Fin N → Finset (Fin N))
    (hcomplete : ∀ i j, i ≠ j →
      ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound → j ∈ stored i)
    (htop2 : top2DispSum (fun i => ‖PBC.minImage box (ref i) (r i)‖) ≤
      cfg.rSkin - cfg.deltaRound) :
    ∀ i j, i ≠ j → ‖PBC.minImage box (r i) (r j)‖ ≤ cfg.rc → j ∈ stored i := by
  refine verletReuse_complete_of_disp box hbox cfg ref r stored hcomplete ?_
  intro i j hij
  exact (add_le_top2DispSum (fun k => ‖PBC.minImage box (ref k) (r k)‖) i j hij).trans htop2

/-- **S1-05b**: Multi-step reuse completeness under the max-displacement criterion `2 * maxDisp ≤ rSkin - deltaRound`. -/
theorem verletReuse_complete_of_maxDisp {N : ℕ} (box : PBC.Box ℝ) (hbox : box.pos)
    (cfg : VerletConfig ℝ) (ref r : Fin N → Vec3 ℝ) (stored : Fin N → Finset (Fin N))
    (maxDisp : ℝ)
    (hcomplete : ∀ i j, i ≠ j →
      ‖PBC.minImage box (ref i) (ref j)‖ ≤ cfg.rList - cfg.deltaRound → j ∈ stored i)
    (hmax : ∀ i, ‖PBC.minImage box (ref i) (r i)‖ ≤ maxDisp)
    (hbound : 2 * maxDisp ≤ cfg.rSkin - cfg.deltaRound) :
    ∀ i j, i ≠ j → ‖PBC.minImage box (r i) (r j)‖ ≤ cfg.rc → j ∈ stored i := by
  refine verletReuse_complete_of_disp box hbox cfg ref r stored hcomplete ?_
  intro i j _
  have hi := hmax i
  have hj := hmax j
  linarith

/-- **S1-06**: Periodic LJ energy evaluated on any complete Verlet neighbor sets equals brute-force `naivePBCLJEnergy`. -/
theorem verletLJEnergy_eq_naive {N : ℕ} (box : PBC.Box ℝ) (p : LennardJones.LJParams ℝ)
    (shifted : Bool) (r : Fin N → Vec3 ℝ) (stored : Fin N → Finset (Fin N))
    (hcomplete : ∀ i j, i < j →
      Vec3.normSq (PBC.minImage box (r i) (r j)) ≤ p.rc * p.rc → j ∈ stored i) :
    verletCutoffPairs box p.rc r stored = CellList.allCutoffPairs box p.rc r ∧
    verletLJEnergy box p shifted r stored = LennardJones.naivePBCLJEnergy box p shifted r := by
  have hpairs : verletCutoffPairs box p.rc r stored = CellList.allCutoffPairs box p.rc r := by
    ext ⟨i, j⟩
    simp only [verletCutoffPairs, CellList.allCutoffPairs, Finset.mem_filter,
      Finset.mem_biUnion, Finset.mem_univ, Finset.mem_image, Finset.mem_product, true_and]
    constructor
    · rintro ⟨_, hij, hnorm⟩
      exact ⟨hij, hnorm⟩
    · rintro ⟨hij, hnorm⟩
      exact ⟨⟨i, j, hcomplete i j hij hnorm, rfl⟩, hij, hnorm⟩
  refine ⟨hpairs, ?_⟩
  let f : Fin N × Fin N → ℝ := fun ij =>
    LennardJones.ljEnergyPairPBC p shifted box (r ij.1) (r ij.2)
  have hverlet : verletLJEnergy box p shifted r stored =
      ∑ ij ∈ CellList.allCutoffPairs box p.rc r, f ij := by
    unfold verletLJEnergy
    rw [hpairs]
  have hnaive : LennardJones.naivePBCLJEnergy box p shifted r =
      ∑ ij ∈ (Finset.univ ×ˢ Finset.univ).filter (fun ij : Fin N × Fin N => ij.1 < ij.2), f ij := by
    unfold LennardJones.naivePBCLJEnergy
    have hfil : ((Finset.univ : Finset (Fin N)) ×ˢ (Finset.univ : Finset (Fin N))).filter
        (fun ij : Fin N × Fin N => ij.1 < ij.2) =
        (Finset.univ.sigma (fun i : Fin N => Finset.univ.filter (fun j : Fin N => i < j))).map
          ⟨fun x => (x.1, x.2), fun ⟨_, _⟩ ⟨_, _⟩ h => by simpa using h⟩ := by
      ext ⟨i, j⟩
      simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_univ, true_and,
        Finset.mem_map, Finset.mem_sigma]
      exact ⟨fun h => ⟨⟨i, j⟩, h, rfl⟩, fun ⟨⟨a, b⟩, h, heq⟩ => by cases heq; exact h⟩
    rw [hfil, Finset.sum_map, Finset.sum_sigma']
    rfl
  rw [hverlet, hnaive]
  refine Finset.sum_subset ?_ ?_
  · intro ij hij
    simp only [CellList.allCutoffPairs, Finset.mem_filter, Finset.mem_product, Finset.mem_univ,
      true_and] at hij ⊢
    exact hij.1
  · intro ij hij hnot
    simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_univ, true_and,
      CellList.allCutoffPairs, not_and] at hij hnot
    have hgt : ¬ Vec3.normSq (PBC.minImage box (r ij.1) (r ij.2)) ≤ p.rc * p.rc := hnot hij
    dsimp [f]
    unfold LennardJones.ljEnergyPairPBC LennardJones.ljEnergyDispCutoff
    exact ite_eq_right (fun h => absurd h hgt)

/-! ### IEEE-754 Floating-Point Neighbor-List Models & Certified Rounding Margin -/

open FloatLib.Floats.Formats.BinaryInterchange
open FloatLib.Numerics

/-- Decode a 3D `Model fmt` vector to `Vec3 ℝ`. -/
noncomputable def toRealVec {fmt : FloatFormat} (v : Vec3 (Model fmt)) : Vec3 ℝ :=
  ⟨Model.toReal v.x, Model.toReal v.y, Model.toReal v.z⟩

/-- Decode an orthorhombic `PBC.Box (Model fmt)` to `PBC.Box ℝ`. -/
noncomputable def toRealBox {fmt : FloatFormat} (b : PBC.Box (Model fmt)) : PBC.Box ℝ :=
  ⟨Model.toReal b.lx, Model.toReal b.ly, Model.toReal b.lz⟩

/-- Executable floating-point `wrap1d` matching `src/atoms/pbc.py:wrap1d`. -/
def wrap1dModel {fmt : FloatFormat} (L x : Model fmt) : Model fmt :=
  let q := Model.div x L
  let k := Model.roundToIntegral q .down
  let w := Model.sub x (Model.mul L k)
  if L ≤ w then (0 : Model fmt)
  else if w < (0 : Model fmt) then
    let w' := Model.add w L
    if L ≤ w' then (0 : Model fmt) else w'
  else w

/-- Executable floating-point 1D cell index matching `src/atoms/pbc.py:cell_1d`. -/
noncomputable def cell1DModel {fmt : FloatFormat} (M : ℕ) (L x : Model fmt) : ℕ :=
  if M == 0 || L ≤ (0 : Model fmt) then 0
  else
    let u := wrap1dModel L x
    let s := Model.div (Model.mul u (M : Model fmt)) L
    let idx : ℤ := ⌊Model.toReal (Model.roundToIntegral s .down)⌋
    if idx < 0 then 0 else if (M : ℤ) ≤ idx then M - 1 else idx.toNat

/-- Executable floating-point 3D cell index matching `src/atoms/pbc.py`. -/
noncomputable def cellOfModel {fmt : FloatFormat} (boxM : PBC.Box (Model fmt))
    (g : CellList.CellGrid) (r : Vec3 (Model fmt)) : CellList.CellIdx :=
  (cell1DModel g.nx boxM.lx r.x, cell1DModel g.ny boxM.ly r.y, cell1DModel g.nz boxM.lz r.z)

/-- Floating-point `min_image1d` using division (`f64` kernel path). -/
def minImage1DDivModel {fmt : FloatFormat} (L d : Model fmt) : Model fmt :=
  Model.sub d (Model.mul L (Model.roundToIntegral (Model.div d L) .nearestAway))

/-- Floating-point `min_image1d` using precomputed reciprocal (`f32` kernel path). -/
def minImage1DMulModel {fmt : FloatFormat} (L invL d : Model fmt) : Model fmt :=
  Model.sub d (Model.mul L (Model.roundToIntegral (Model.mul d invL) .nearestAway))

/-- Nearest-integer rounding predicate covering both IEEE `roundToIntegral .nearestAway` and CUDA inline `wp.round`. -/
def IsMinImage1DWithRound (fmt : FloatFormat) (L q d out : Model fmt) : Prop :=
  ∃ kF : Model fmt, ∃ k : ℤ,
    Model.isFinite kF = true ∧ Model.toReal kF = (k : ℝ) ∧
    |Model.toReal q - (k : ℝ)| ≤ 1 / 2 ∧ out = Model.sub d (Model.mul L kF)

/-- Three-term dot-product schedules matching NVVM PTX `yxz`, `xyz` FMA, and unfused `add`. -/
def IsDot3Eval (fmt : FloatFormat) (d : Vec3 (Model fmt)) (r2 : Model fmt) : Prop :=
  r2 = Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y)) ∨
  r2 = Model.fma d.z d.z (Model.fma d.y d.y (Model.mul d.x d.x)) ∨
  r2 = Model.add (Model.add (Model.mul d.x d.x) (Model.mul d.y d.y)) (Model.mul d.z d.z)

/-- Emitted NVVM PTX `wp.dot(d, d)` schedule (`mul(y,y)` → `fma(x,x,y2)` → `fma(z,z,xy2)`). -/
def dotPtxModel {fmt : FloatFormat} (d : Vec3 (Model fmt)) : Model fmt :=
  Model.fma d.z d.z (Model.fma d.x d.x (Model.mul d.y d.y))

/-- Floating-point 3D minimum-image displacement vector. -/
def minImageVecModel {fmt : FloatFormat} (boxM invBoxM : PBC.Box (Model fmt))
    (useDiv : Bool) (d : Vec3 (Model fmt)) : Vec3 (Model fmt) :=
  if useDiv then
    ⟨minImage1DDivModel boxM.lx d.x, minImage1DDivModel boxM.ly d.y, minImage1DDivModel boxM.lz d.z⟩
  else
    ⟨minImage1DMulModel boxM.lx invBoxM.lx d.x,
     minImage1DMulModel boxM.ly invBoxM.ly d.y,
     minImage1DMulModel boxM.lz invBoxM.lz d.z⟩

/-- Floating-point pair acceptance predicate `wp.dot(d, d) <= r_list2` emitted in PTX. -/
def cutoffAcceptPtx {fmt : FloatFormat} {N : ℕ} (boxM invBoxM : PBC.Box (Model fmt))
    (useDiv : Bool) (rList2M : Model fmt) (pos : Fin N → Vec3 (Model fmt))
    (i j : Fin N) : Prop :=
  let dRaw : Vec3 (Model fmt) :=
    ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
  Model.Le (dotPtxModel (minImageVecModel boxM invBoxM useDiv dRaw)) rList2M

instance {fmt : FloatFormat} {N : ℕ} (boxM invBoxM : PBC.Box (Model fmt))
    (useDiv : Bool) (rList2M : Model fmt) (pos : Fin N → Vec3 (Model fmt)) :
    DecidableRel (cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) :=
  fun _ _ => inferInstanceAs (Decidable (Model.Le _ _))

/-- Closed-form 1D `wrap1d` rounding error before the `+ u * L` shift branch. -/
noncomputable def wrapAxisErr (L X_max u η : ℝ) : ℝ :=
  u * (1 + 3 * u + u ^ 2) * X_max + (u * (2 + u) * (1 + η) + η) * L + (1 + u) * η

/-- Closed-form 1D cell-assignment perturbation bound. -/
noncomputable def cellAxisDeltaRound (L : ℝ) (M : ℕ) (X_max u η : ℝ) : ℝ :=
  wrapAxisErr L X_max u η + u * L +
    ((1 + u) ^ 3 - 1) * L + (1 + u) * η / (M : ℝ) + (L / (M : ℝ)) * η

/-- Closed-form 3D cell-assignment perturbation bound (`√3 ≤ 7 / 4`). -/
noncomputable def cellDeltaRound3D (box : PBC.Box ℝ) (g : CellList.CellGrid)
    (X_max u η : ℝ) : ℝ :=
  (7 / 4 : ℝ) * max (cellAxisDeltaRound box.lx g.nx X_max u η)
    (max (cellAxisDeltaRound box.ly g.ny X_max u η)
         (cellAxisDeltaRound box.lz g.nz X_max u η))

/-- Closed-form 1D `min_image1d` displacement error once integer wrap count matches exact `symRound`. -/
noncomputable def minImageAxisErr (r_list X_max u η : ℝ) : ℝ :=
  4 * u * (1 + u) * X_max + u * (2 + u) * r_list + (1 + u) * η

/-- Closed-form box-scaled quotient error ensuring `min_image1d` avoids tie-flipping. -/
noncomputable def minImageQuotScaledErr (L X_max u η r_inv a_inv : ℝ) : ℝ :=
  ((1 + u) * (u + r_inv + u * r_inv) + u) * (2 * X_max) +
    (1 + u) ^ 2 * a_inv * (2 * X_max) * L + η * L

/-- Closed-form cutoff-screen rounding margin (`r_list^2` test). -/
noncomputable def cutoffDeltaRound (r_list X_max u η r_r2 a_r2 : ℝ) : ℝ :=
  let e_d := minImageAxisErr r_list X_max u η
  (((1 + u) ^ 3 - 1) + r_r2) * r_list +
    (1 + u) ^ 3 * ((7 / 2 : ℝ) * e_d + 3 * e_d ^ 2 / r_list) +
    (3 * (1 + u) ^ 2 * η + a_r2) / r_list

/-- Closed-form certified neighbor-list rounding margin matching Python `certified_delta_round`. -/
noncomputable def certifiedDeltaRound (box : PBC.Box ℝ) (g : CellList.CellGrid)
    (r_list X_max u η : ℝ) (useDiv : Bool) : ℝ :=
  let r_inv := if useDiv then 0 else 2 * u
  let a_inv := if useDiv then 0 else 2 * η
  let r_r2 := 4 * u
  let a_r2 := 2 * η
  max (cellDeltaRound3D box g X_max u η)
    (max (cutoffDeltaRound r_list X_max u η r_r2 a_r2)
      (max (minImageQuotScaledErr box.lx X_max u η r_inv a_inv)
        (max (minImageQuotScaledErr box.ly X_max u η r_inv a_inv)
             (minImageQuotScaledErr box.lz X_max u η r_inv a_inv))))

/-- Cubic-box 1D specialization of `certifiedDeltaRound`. -/
noncomputable def certifiedDeltaRound1D (L : ℝ) (M : ℕ)
    (r_list X_max u η : ℝ) (useDiv : Bool := true) : ℝ :=
  certifiedDeltaRound (PBC.Box.cubic L) ⟨M, M, M⟩ r_list X_max u η useDiv

/-! ### Private Floating-Point Error Helpers -/

private theorem wrapAxisErr_nonneg {L X_max u η : ℝ}
    (hL : 0 ≤ L) (hX : 0 ≤ X_max) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    0 ≤ wrapAxisErr L X_max u η := by
  unfold wrapAxisErr
  positivity

private theorem cellAxisDeltaRound_nonneg {L : ℝ} {M : ℕ} {X_max u η : ℝ}
    (hL : 0 ≤ L) (hX : 0 ≤ X_max) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    0 ≤ cellAxisDeltaRound L M X_max u η := by
  unfold cellAxisDeltaRound
  have hw := wrapAxisErr_nonneg hL hX hu hη
  have h1u : 0 ≤ (1 + u) ^ 3 - 1 := by
    have : (1 : ℝ) ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
    linarith
  positivity

private theorem wrapAxisErr_le_cellAxisDeltaRound {L : ℝ} {M : ℕ} {X_max u η : ℝ}
    (hL : 0 ≤ L) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    wrapAxisErr L X_max u η ≤ cellAxisDeltaRound L M X_max u η := by
  unfold cellAxisDeltaRound
  have h1u : 0 ≤ (1 + u) ^ 3 - 1 := by
    have : (1 : ℝ) ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
    linarith
  have hextra : 0 ≤ u * L + ((1 + u) ^ 3 - 1) * L + (1 + u) * η / (M : ℝ) + (L / (M : ℝ)) * η := by
    positivity
  linarith

private theorem sqrt_three_le_seven_fourths : Real.sqrt 3 ≤ (7 / 4 : ℝ) := by
  rw [← Real.sqrt_sq (by norm_num : (0 : ℝ) ≤ 7 / 4)]
  apply Real.sqrt_le_sqrt
  norm_num

private theorem two_mul_sqrt_three_le_seven_halves : 2 * Real.sqrt 3 ≤ (7 / 2 : ℝ) := by
  linarith [sqrt_three_le_seven_fourths]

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

private theorem wrap1dModel_error_aux
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hrange : (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent)
    {L x : Model fmt} {X_max : ℝ}
    (hLpos : 0 < Model.toReal L) (hx : |Model.toReal x| ≤ X_max)
    (hqFin : Model.isFinite (Model.div x L) = true)
    (hpFin : Model.isFinite (Model.mul L (Model.roundToIntegral (Model.div x L) .down)) = true)
    (hwFin : Model.isFinite (Model.sub x (Model.mul L (Model.roundToIntegral (Model.div x L) .down))) = true)
    (herrLt : 2 * wrapAxisErr (Model.toReal L) X_max (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) <
      Model.toReal L) :
    Model.isFinite (wrap1dModel L x) = true ∧
    0 ≤ Model.toReal (wrap1dModel L x) ∧
    Model.toReal (wrap1dModel L x) < Model.toReal L ∧
    ∃ m : ℤ, |Model.toReal (wrap1dModel L x) - (Model.toReal x - Model.toReal L * (m : ℝ))| ≤
      wrapAxisErr (Model.toReal L) X_max (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) +
        Model.unitRoundoffAt fmt * Model.toReal L := by
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  set LR := Model.toReal L
  set xR := Model.toReal x
  set err := wrapAxisErr LR X_max u η
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hu1 : u < 1 := Model.unitRoundoffAt_lt_one fmt
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have hX : 0 ≤ X_max := (abs_nonneg xR).trans hx
  have hLne : LR ≠ 0 := ne_of_gt hLpos
  obtain ⟨hLfin, hkFin⟩ := Model.isFinite_of_isFinite_mul hfmt hpFin
  have hxFin : Model.isFinite x = true := (Model.isFinite_of_isFinite_sub hfmt hwFin).1
  set q := Model.div x L
  set kF := Model.roundToIntegral q .down
  set p := Model.mul L kF
  set w := Model.sub x p
  obtain ⟨δq, ηq, hqEq, hδq, hηq, _⟩ := Model.toReal_div_standardModel x L hfmt hLfin hqFin
  have hqBound : |Model.toReal q - xR / LR| ≤ u * (X_max / LR) + η := by
    have hsub : Model.toReal q - xR / LR = (xR / LR) * δq + ηq := by rw [hqEq]; ring
    rw [hsub]
    calc |(xR / LR) * δq + ηq|
        ≤ |(xR / LR) * δq| + |ηq| := abs_add_le _ _
      _ = |xR| / LR * |δq| + |ηq| := by rw [abs_mul, abs_div, abs_of_pos hLpos]
      _ ≤ (X_max / LR) * u + η := by gcongr
      _ = u * (X_max / LR) + η := by ring
  have hkReal : Model.toReal kF = (⌊Model.toReal q⌋ : ℝ) :=
    Model.toReal_roundToIntegral_down hfmt hrange q hqFin
  set ki : ℤ := ⌊Model.toReal q⌋
  have hki_le : (ki : ℝ) ≤ Model.toReal q := Int.floor_le (Model.toReal q)
  have hlt_ki : Model.toReal q < (ki : ℝ) + 1 := Int.lt_floor_add_one (Model.toReal q)
  have hq_lo : xR / LR - (u * (X_max / LR) + η) ≤ Model.toReal q := by
    linarith [(abs_le.mp hqBound).1]
  have hq_hi : Model.toReal q ≤ xR / LR + (u * (X_max / LR) + η) := by
    linarith [(abs_le.mp hqBound).2]
  have hxLk_lo : -(u * X_max + LR * η) ≤ xR - LR * (ki : ℝ) := by
    have h1 : (ki : ℝ) ≤ xR / LR + (u * (X_max / LR) + η) := hki_le.trans hq_hi
    have h2 := mul_le_mul_of_nonneg_left h1 hLpos.le
    have hmul : LR * (xR / LR + (u * (X_max / LR) + η)) = xR + (u * X_max + LR * η) := by
      field_simp [hLne]
    linarith
  have hxLk_hi : xR - LR * (ki : ℝ) < LR + (u * X_max + LR * η) := by
    have h1 : xR / LR - (u * (X_max / LR) + η) < (ki : ℝ) + 1 := hq_lo.trans_lt hlt_ki
    have h2 := mul_lt_mul_of_pos_left h1 hLpos
    have hmul : LR * (xR / LR - (u * (X_max / LR) + η)) = xR - (u * X_max + LR * η) := by
      field_simp [hLne]
    linarith
  have hxLk_abs : |xR - LR * (ki : ℝ)| ≤ LR + (u * X_max + LR * η) := by
    rw [abs_le]
    constructor <;> linarith
  have hLk_abs : |LR * (ki : ℝ)| ≤ (1 + u) * X_max + (1 + η) * LR := by
    have htri : |LR * (ki : ℝ)| ≤ |xR| + |xR - LR * (ki : ℝ)| := by
      calc |LR * (ki : ℝ)| = |xR - (xR - LR * (ki : ℝ))| := by ring_nf
        _ ≤ |xR| + |xR - LR * (ki : ℝ)| := abs_sub _ _
    linarith [hx, hxLk_abs]
  obtain ⟨δp, ηp, hpEq, hδp, hηp, _⟩ := Model.toReal_mul_standardModel L kF hfmt hpFin
  have hpBound : |Model.toReal p - LR * (ki : ℝ)| ≤
      u * ((1 + u) * X_max + (1 + η) * LR) + η := by
    have hsub : Model.toReal p - LR * (ki : ℝ) = LR * (ki : ℝ) * δp + ηp := by
      rw [hpEq, hkReal]; ring
    rw [hsub]
    calc |LR * (ki : ℝ) * δp + ηp|
        ≤ |LR * (ki : ℝ)| * |δp| + |ηp| := by
          simpa [abs_mul] using abs_add_le (LR * (ki : ℝ) * δp) ηp
      _ ≤ ((1 + u) * X_max + (1 + η) * LR) * u + η := by gcongr
      _ = u * ((1 + u) * X_max + (1 + η) * LR) + η := by ring
  have hwBound_raw : |Model.toReal w - (xR - Model.toReal p)| ≤ u * |xR - Model.toReal p| :=
    Model.abs_toReal_sub_sub_le_unitRoundoffAt x p hfmt hwFin
  have hxp_tri : |xR - Model.toReal p| ≤ |xR - LR * (ki : ℝ)| + |Model.toReal p - LR * (ki : ℝ)| := by
    calc |xR - Model.toReal p| = |(xR - LR * (ki : ℝ)) - (Model.toReal p - LR * (ki : ℝ))| := by ring_nf
      _ ≤ |xR - LR * (ki : ℝ)| + |Model.toReal p - LR * (ki : ℝ)| := abs_sub _ _
  have hwBound : |Model.toReal w - (xR - LR * (ki : ℝ))| ≤ err := by
    have htri : |Model.toReal w - (xR - LR * (ki : ℝ))| ≤
        |Model.toReal w - (xR - Model.toReal p)| + |Model.toReal p - LR * (ki : ℝ)| := by
      calc |Model.toReal w - (xR - LR * (ki : ℝ))|
          = |(Model.toReal w - (xR - Model.toReal p)) - (Model.toReal p - LR * (ki : ℝ))| := by ring_nf
        _ ≤ |Model.toReal w - (xR - Model.toReal p)| + |Model.toReal p - LR * (ki : ℝ)| := abs_sub _ _
    have hcalc : u * |xR - LR * (ki : ℝ)| + (1 + u) * |Model.toReal p - LR * (ki : ℝ)| ≤ err := by
      have herr_eq : err = u * (LR + (u * X_max + LR * η)) +
          (1 + u) * (u * ((1 + u) * X_max + (1 + η) * LR) + η) + η * LR := by
        dsimp [err, wrapAxisErr]; ring
      have hηL : 0 ≤ η * LR := mul_nonneg hη hLpos.le
      nlinarith [hxLk_abs, hpBound]
    have hw_u : u * |xR - Model.toReal p| ≤ u * (|xR - LR * (ki : ℝ)| + |Model.toReal p - LR * (ki : ℝ)|) :=
      mul_le_mul_of_nonneg_left hxp_tri hu
    linarith [hwBound_raw]
  have hux_le_err : u * X_max + LR * η ≤ err := by
    have hdiff : err - (u * X_max + LR * η) =
        u * (3 * u + u ^ 2) * X_max + u * (2 + u) * (1 + η) * LR + (1 + u) * η := by
      dsimp [err, wrapAxisErr]; ring
    have hdiff0 : 0 ≤ err - (u * X_max + LR * η) := by rw [hdiff]; positivity
    linarith
  have hle_iff := Model.Interval.le_iff_toReal_le_of_isFinite L w hLfin hwFin
  have hlt_iff := Model.compare_eq_some_lt_iff_toReal_lt_of_isFinite w (0 : Model fmt)
    hwFin (Model.isFinite_posZero fmt)
  have hzero_real : Model.toReal (0 : Model fmt) = 0 := Model.toReal_posZero fmt
  dsimp only [wrap1dModel]
  split_ifs with hLw hLt hLw'
  · have hLwR : LR ≤ Model.toReal w := hle_iff.mp hLw
    have hw_hi : Model.toReal w ≤ xR - LR * (ki : ℝ) + err := by linarith [(abs_le.mp hwBound).2]
    refine ⟨Model.isFinite_posZero fmt, by rw [hzero_real], by rw [hzero_real]; exact hLpos,
      ki + 1, ?_⟩
    rw [hzero_real, zero_sub, abs_neg]
    push_cast
    rw [abs_le]
    constructor <;> linarith [mul_nonneg hu hLpos.le]
  · have hw_neg : Model.toReal w < 0 := by
      have hcmp : Model.compare w (0 : Model fmt) = some .lt := hLt
      simpa [hzero_real] using hlt_iff.mp hcmp
    have hw_lo : -2 * err ≤ Model.toReal w := by
      have h1 : xR - LR * (ki : ℝ) - err ≤ Model.toReal w := by linarith [(abs_le.mp hwBound).1]
      linarith [hxLk_lo, hux_le_err]
    have hadd_pos : 0 < Model.toReal w + LR := by linarith
    have hadd_lt : Model.toReal w + LR < LR := by linarith
    have hw'abs : |Model.toReal w + LR| ≤ Model.toReal (Model.posMaxFinite fmt) := by
      rw [abs_of_pos hadd_pos]
      exact hadd_lt.le.trans (by
        have := Model.abs_toReal_le_posMaxFinite_of_isFinite L hLfin
        rwa [abs_of_pos hLpos] at this)
    have hw'Fin : Model.isFinite (Model.add w L) = true :=
      Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite w L hfmt hwFin hLfin hw'abs
    refine ⟨Model.isFinite_posZero fmt, by rw [hzero_real], by rw [hzero_real]; exact hLpos,
      ki, ?_⟩
    rw [hzero_real, zero_sub, abs_neg, abs_le]
    have hw_hi : xR - LR * (ki : ℝ) ≤ Model.toReal w + err := by linarith [(abs_le.mp hwBound).1]
    constructor <;> linarith [mul_nonneg hu hLpos.le]
  · have hw_neg : Model.toReal w < 0 := by
      have hcmp : Model.compare w (0 : Model fmt) = some .lt := hLt
      simpa [hzero_real] using hlt_iff.mp hcmp
    have hw_lo : -2 * err ≤ Model.toReal w := by
      have h1 : xR - LR * (ki : ℝ) - err ≤ Model.toReal w := by linarith [(abs_le.mp hwBound).1]
      linarith [hxLk_lo, hux_le_err]
    have hadd_pos : 0 < Model.toReal w + LR := by linarith
    have hadd_lt : Model.toReal w + LR < LR := by linarith
    have hw'abs : |Model.toReal w + LR| ≤ Model.toReal (Model.posMaxFinite fmt) := by
      rw [abs_of_pos hadd_pos]
      exact hadd_lt.le.trans (by
        have := Model.abs_toReal_le_posMaxFinite_of_isFinite L hLfin
        rwa [abs_of_pos hLpos] at this)
    have hw'Fin : Model.isFinite (Model.add w L) = true :=
      Model.isFinite_add_of_abs_toReal_add_le_posMaxFinite w L hfmt hwFin hLfin hw'abs
    have hle'_iff := Model.Interval.le_iff_toReal_le_of_isFinite L (Model.add w L) hLfin hw'Fin
    have hw'_lt : Model.toReal (Model.add w L) < LR := not_le.mp (mt hle'_iff.mpr hLw')
    obtain ⟨δ', hδ'Eq, hδ'⟩ := Model.toReal_add_eq_mul_one_add w L hfmt hw'Fin
    have h1δ' : 0 < 1 + δ' := by linarith [(abs_le.mp hδ').1]
    have hw'_pos : 0 < Model.toReal (Model.add w L) := by
      rw [hδ'Eq]
      exact mul_pos hadd_pos h1δ'
    have hw'_err : |Model.toReal (Model.add w L) - (Model.toReal w + LR)| ≤ u * LR := by
      have h1 : Model.toReal (Model.add w L) - (Model.toReal w + LR) = (Model.toReal w + LR) * δ' := by
        rw [hδ'Eq]; ring
      rw [h1, abs_mul, abs_of_pos hadd_pos, mul_comm u LR]
      exact mul_le_mul hadd_lt.le hδ' (abs_nonneg δ') hLpos.le
    refine ⟨hw'Fin, hw'_pos.le, hw'_lt, ki - 1, ?_⟩
    have htri : |Model.toReal (Model.add w L) - (xR - LR * ((ki - 1 : ℤ) : ℝ))| ≤
        |Model.toReal (Model.add w L) - (Model.toReal w + LR)| +
          |Model.toReal w - (xR - LR * (ki : ℝ))| := by
      have hid : Model.toReal (Model.add w L) - (xR - LR * ((ki - 1 : ℤ) : ℝ)) =
          (Model.toReal (Model.add w L) - (Model.toReal w + LR)) +
            (Model.toReal w - (xR - LR * (ki : ℝ))) := by
        push_cast; ring
      rw [hid]
      exact abs_add_le _ _
    linarith
  · have hw_nonneg : 0 ≤ Model.toReal w := by
      by_contra hneg
      have hlt : Model.toReal w < 0 := not_le.mp hneg
      have hcmp : Model.compare w (0 : Model fmt) = some .lt :=
        hlt_iff.mpr (by simpa [hzero_real] using hlt)
      exact hLt hcmp
    have hw_lt : Model.toReal w < LR := not_le.mp (mt hle_iff.mpr hLw)
    refine ⟨hwFin, hw_nonneg, hw_lt, ki, ?_⟩
    linarith [mul_nonneg hu hLpos.le]

/-- **M2-01**: Floating-point `wrap1dModel` maps any bounded coordinate into `[0, L)` within `wrapAxisErr + u * L` modulo integer box shifts. -/
theorem wrap1dModel_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hrange : (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent)
    {L x : Model fmt} {X_max : ℝ}
    (hLpos : 0 < Model.toReal L) (hx : |Model.toReal x| ≤ X_max)
    (hqFin : Model.isFinite (Model.div x L) = true)
    (hpFin : Model.isFinite (Model.mul L (Model.roundToIntegral (Model.div x L) .down)) = true)
    (hwFin : Model.isFinite (Model.sub x (Model.mul L (Model.roundToIntegral (Model.div x L) .down))) = true)
    (herrLt : 2 * wrapAxisErr (Model.toReal L) X_max (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) <
      Model.toReal L) :
    0 ≤ Model.toReal (wrap1dModel L x) ∧
    Model.toReal (wrap1dModel L x) < Model.toReal L ∧
    ∃ m : ℤ, |Model.toReal (wrap1dModel L x) - (Model.toReal x - Model.toReal L * (m : ℝ))| ≤
      wrapAxisErr (Model.toReal L) X_max (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) +
        Model.unitRoundoffAt fmt * Model.toReal L :=
  (wrap1dModel_error_aux hfmt hrange hLpos hx hqFin hpFin hwFin herrLt).2

/-- **M2-02**: Floating-point `cell1DModel` equals exact `CellList.cell1D` at a point within `cellAxisDeltaRound` of `x` under 1D PBC. -/
theorem cell1DModel_perturb
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hrange : (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent)
    {M : ℕ} (hM : 3 ≤ M)
    {L x : Model fmt} {X_max : ℝ}
    (hLpos : 0 < Model.toReal L) (hx : |Model.toReal x| ≤ X_max)
    (hqFin : Model.isFinite (Model.div x L) = true)
    (hpFin : Model.isFinite (Model.mul L (Model.roundToIntegral (Model.div x L) .down)) = true)
    (hwFin : Model.isFinite (Model.sub x (Model.mul L (Model.roundToIntegral (Model.div x L) .down))) = true)
    (hsFin : Model.isFinite (Model.div (Model.mul (wrap1dModel L x) (M : Model fmt)) L) = true)
    (hdelta : cellAxisDeltaRound (Model.toReal L) M X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < Model.toReal L / (M : ℝ)) :
    ∃ r' : ℝ,
      |PBC.minImage1D (Model.toReal L) (r' - Model.toReal x)| ≤
        cellAxisDeltaRound (Model.toReal L) M X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ∧
      cell1DModel M L x = CellList.cell1D M (Model.toReal L) r' := by
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  set LR := Model.toReal L
  set xR := Model.toReal x
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have hMpos : (0 : ℝ) < (M : ℝ) := by positivity
  have hM3 : (3 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
  have herrLt : 2 * wrapAxisErr LR X_max u η < LR := by
    have h1 := wrapAxisErr_le_cellAxisDeltaRound (L := LR) (M := M) (X_max := X_max) hLpos.le hu hη
    have h2 : LR / (M : ℝ) ≤ LR / 3 := div_le_div_of_nonneg_left hLpos.le (by norm_num) hM3
    linarith
  obtain ⟨huFin, hu0, huLt, m, hmErr⟩ :=
    wrap1dModel_error_aux hfmt hrange hLpos hx hqFin hpFin hwFin herrLt
  set uM := wrap1dModel L x
  set mF : Model fmt := (M : Model fmt)
  set um := Model.mul uM mF
  set s := Model.div um L
  obtain ⟨hLfin, _⟩ := Model.isFinite_of_isFinite_mul hfmt hpFin
  have humFin : Model.isFinite um = true := Model.isFinite_left_of_isFinite_div hfmt hsFin
  have hmFin : Model.isFinite mF = true := (Model.isFinite_of_isFinite_mul hfmt humFin).2
  have hmReal : Model.toReal mF = Model.roundAt fmt (M : ℝ) := by
    change Model.toReal ((M : ℕ) : Model fmt) = Model.roundAt fmt (M : ℝ)
    rw [Model.natCast_def]
    simpa [FloatLib.Numerics.Dyadic.toReal, FloatLib.Numerics.Dyadic.signedSignificand] using
      Model.toReal_roundDyadic_eq_roundAt fmt hfmt
        { negative := false, significand := M, exponent := 0 }
        (by simpa [← Model.natCast_def] using hmFin)
  have hmErrMix : MixedError (Model.toReal mF) (M : ℝ) u 0 := by
    rw [hmReal]
    exact Model.mixedError_roundAt_natCast fmt M
  have huExact : MixedError (Model.toReal uM) (Model.toReal uM) 0 0 := MixedError.refl _
  have hLexact : MixedError (Model.toReal L) LR 0 0 := MixedError.refl _
  have humErr := Model.mixedError_toReal_mul hfmt humFin huExact hmErrMix
  have hsErr := Model.mixedError_toReal_div hfmt hLfin hsFin humErr hLexact (by norm_num : (0 : ℝ) < 1)
  set eps_s := ((1 + u) ^ 3 - 1) * (M : ℝ) + (1 + u) * η / LR + η
  have hcell_eps : (LR / (M : ℝ)) * eps_s =
      ((1 + u) ^ 3 - 1) * LR + (1 + u) * η / (M : ℝ) + (LR / (M : ℝ)) * η := by
    have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
    have hLne : LR ≠ 0 := ne_of_gt hLpos
    dsimp [eps_s]; field_simp
  have heps_lt_one : eps_s < 1 := by
    have h0 : 0 ≤ wrapAxisErr LR X_max u η + u * LR :=
      add_nonneg (wrapAxisErr_nonneg hLpos.le ((abs_nonneg xR).trans hx) hu hη) (mul_nonneg hu hLpos.le)
    have hprod : (LR / (M : ℝ)) * eps_s < LR / (M : ℝ) := by
      have : cellAxisDeltaRound LR M X_max u η =
          wrapAxisErr LR X_max u η + u * LR + (LR / (M : ℝ)) * eps_s := by
        unfold cellAxisDeltaRound
        rw [hcell_eps]
        ring
      linarith
    have hwPos : 0 < LR / (M : ℝ) := div_pos hLpos hMpos
    nlinarith
  have hsBound : |Model.toReal s - Model.toReal uM * (M : ℝ) / LR| ≤ eps_s := by
    have h1 := hsErr.bound
    have hrel : (1 + u) * (((1 + u) * (0 + u + 0 * u) + u + 0) / (1 - 0)) + u = (1 + u) ^ 3 - 1 := by
      ring
    have habs : (1 + u) * (((1 + u) * ((1 + u) * 0 * |(M : ℝ)| + (1 + 0) * 0 * |Model.toReal uM| + 0 * 0) + η) /
        ((1 - 0) * |LR|)) + η = (1 + u) * η / LR + η := by
      rw [abs_of_pos hLpos]
      ring
    have hratio_nonneg : 0 ≤ Model.toReal uM * (M : ℝ) / LR := by positivity
    have hratio_lt : Model.toReal uM * (M : ℝ) / LR < (M : ℝ) := by
      have : Model.toReal uM / LR < 1 := (div_lt_one hLpos).mpr huLt
      calc Model.toReal uM * (M : ℝ) / LR = (Model.toReal uM / LR) * (M : ℝ) := by ring
        _ < 1 * (M : ℝ) := mul_lt_mul_of_pos_right this hMpos
        _ = (M : ℝ) := one_mul _
    rw [hrel, habs, abs_of_nonneg hratio_nonneg] at h1
    have h1u3 : 0 ≤ (1 + u) ^ 3 - 1 := by
      have : (1 : ℝ) ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
      linarith
    have hmul : ((1 + u) ^ 3 - 1) * (Model.toReal uM * (M : ℝ) / LR) ≤ ((1 + u) ^ 3 - 1) * (M : ℝ) :=
      mul_le_mul_of_nonneg_left hratio_lt.le h1u3
    linarith [show Model.toReal uM * (M : ℝ) / LR = (Model.toReal uM * (M : ℝ)) / LR by ring]
  have hnot0 : (M == 0 || decide (L ≤ (0 : Model fmt))) = false := by
    have hMne0 : (M == 0) = false := beq_false_of_ne (by omega)
    have hLnot0 : ¬ (L ≤ (0 : Model fmt)) := by
      change ¬ Model.Le L (0 : Model fmt)
      have hz : Model.toReal (0 : Model fmt) = 0 := Model.toReal_posZero fmt
      rw [Model.Interval.le_iff_toReal_le_of_isFinite L (0 : Model fmt) hLfin (Model.isFinite_posZero fmt), hz]
      linarith
    rw [Bool.or_eq_false_iff, decide_eq_false_iff_not]
    exact ⟨hMne0, hLnot0⟩
  have hsDown : Model.toReal (Model.roundToIntegral s .down) = (⌊Model.toReal s⌋ : ℝ) :=
    Model.toReal_roundToIntegral_down hfmt hrange s hsFin
  have hcellModel_eq : cell1DModel M L x =
      if ⌊Model.toReal s⌋ < 0 then 0
      else if (M : ℤ) ≤ ⌊Model.toReal s⌋ then M - 1
      else ⌊Model.toReal s⌋.toNat := by
    change (if (M == 0 || decide (L ≤ (0 : Model fmt))) = true then 0
      else if ⌊Model.toReal (Model.roundToIntegral s .down)⌋ < 0 then 0
      else if (M : ℤ) ≤ ⌊Model.toReal (Model.roundToIntegral s .down)⌋ then M - 1
      else ⌊Model.toReal (Model.roundToIntegral s .down)⌋.toNat) = _
    rw [hnot0, hsDown, Int.floor_intCast]
    simp
  have hwrap_self : ∀ y : ℝ, 0 ≤ y → y < LR →
      PBC.wrapPos1D LR (y + LR * (m : ℝ)) = y := fun y hy0 hyLt => by
    unfold PBC.wrapPos1D
    have hdiv : (y + LR * (m : ℝ)) / LR = y / LR + (m : ℝ) := by
      have := ne_of_gt hLpos; field_simp
    have hfl0 : ⌊y / LR⌋ = 0 := Int.floor_eq_zero_iff.mpr ⟨div_nonneg hy0 hLpos.le, (div_lt_one hLpos).mpr hyLt⟩
    rw [hdiv, Int.floor_add_intCast, hfl0, zero_add]
    ring
  have hcell_eq_wrap : ∀ y : ℝ, 0 ≤ y → y < LR →
      CellList.cell1D M LR (y + LR * (m : ℝ)) = Int.toNat ⌊y / (LR / (M : ℝ))⌋ := fun y hy0 hyLt => by
    unfold CellList.cell1D
    rw [hwrap_self y hy0 hyLt]
  have hratio_eq : Model.toReal uM / (LR / (M : ℝ)) = Model.toReal uM * (M : ℝ) / LR := by
    have := ne_of_gt hLpos; have := ne_of_gt hMpos; field_simp
  have hmin_le : ∀ r' : ℝ, |PBC.minImage1D LR (r' - xR)| ≤ |r' - xR| := fun r' => by
    have hLne : LR ≠ 0 := ne_of_gt hLpos
    have ha : |PBC.minImage1D LR (r' - xR)| =
        LR * |(r' - xR) / LR - (PBC.symRound ((r' - xR) / LR) : ℝ)| := by
      unfold PBC.minImage1D
      rw [show (r' - xR) - LR * (PBC.symRound ((r' - xR) / LR) : ℝ) =
        LR * ((r' - xR) / LR - (PBC.symRound ((r' - xR) / LR) : ℝ)) by field_simp]
      rw [abs_mul, abs_of_pos hLpos]
    have h0 := abs_sub_symRound_le_abs_sub_int ((r' - xR) / LR) 0
    have hmul := mul_le_mul_of_nonneg_left h0 hLpos.le
    rw [ha]
    calc LR * |(r' - xR) / LR - (PBC.symRound ((r' - xR) / LR) : ℝ)|
        ≤ LR * |(r' - xR) / LR - ((0 : ℤ) : ℝ)| := hmul
      _ = |r' - xR| := by
        rw [Int.cast_zero, sub_zero, abs_div, abs_of_pos hLpos]
        field_simp
  rw [hcellModel_eq]
  split_ifs with hneg hge
  · have hs_lt : Model.toReal s < 0 := by simpa using Int.floor_lt.mp hneg
    have hrat_nonneg : 0 ≤ Model.toReal uM * (M : ℝ) / LR := by positivity
    have hrat_lt1 : Model.toReal uM * (M : ℝ) / LR < 1 := by
      linarith [(abs_le.mp hsBound).1]
    have hfl0 : ⌊Model.toReal uM / (LR / (M : ℝ))⌋ = 0 := by
      rw [hratio_eq]
      exact Int.floor_eq_zero_iff.mpr ⟨hrat_nonneg, hrat_lt1⟩
    refine ⟨Model.toReal uM + LR * (m : ℝ), ?_, ?_⟩
    · calc |PBC.minImage1D LR (Model.toReal uM + LR * (m : ℝ) - xR)|
          ≤ |Model.toReal uM + LR * (m : ℝ) - xR| := hmin_le _
        _ = |Model.toReal uM - (xR - LR * (m : ℝ))| := by ring_nf
        _ ≤ wrapAxisErr LR X_max u η + u * LR := hmErr
        _ ≤ cellAxisDeltaRound LR M X_max u η := by
          have : cellAxisDeltaRound LR M X_max u η =
              wrapAxisErr LR X_max u η + u * LR + (LR / (M : ℝ)) * eps_s := by
            unfold cellAxisDeltaRound; rw [hcell_eps]; ring
          have heps0 : 0 ≤ (LR / (M : ℝ)) * eps_s := by
            have h1u3 : 0 ≤ (1 + u) ^ 3 - 1 := by
              have : (1 : ℝ) ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
              linarith
            have : 0 ≤ eps_s := by dsimp [eps_s]; positivity
            positivity
          linarith
    · rw [hcell_eq_wrap _ hu0 huLt, hfl0]
      rfl
  · have hs_ge : (M : ℝ) ≤ Model.toReal s := by exact_mod_cast Int.le_floor.mp hge
    have hrat_ge : (M : ℝ) - 1 < Model.toReal uM * (M : ℝ) / LR := by
      linarith [(abs_le.mp hsBound).2]
    have hrat_ltM : Model.toReal uM * (M : ℝ) / LR < (M : ℝ) := by
      have : Model.toReal uM / LR < 1 := (div_lt_one hLpos).mpr huLt
      calc Model.toReal uM * (M : ℝ) / LR = (Model.toReal uM / LR) * (M : ℝ) := by ring
        _ < 1 * (M : ℝ) := mul_lt_mul_of_pos_right this hMpos
        _ = (M : ℝ) := one_mul _
    have hflM : ⌊Model.toReal uM / (LR / (M : ℝ))⌋ = (M : ℤ) - 1 := by
      rw [hratio_eq, Int.floor_eq_iff]
      push_cast
      constructor <;> linarith
    refine ⟨Model.toReal uM + LR * (m : ℝ), ?_, ?_⟩
    · calc |PBC.minImage1D LR (Model.toReal uM + LR * (m : ℝ) - xR)|
          ≤ |Model.toReal uM + LR * (m : ℝ) - xR| := hmin_le _
        _ = |Model.toReal uM - (xR - LR * (m : ℝ))| := by ring_nf
        _ ≤ wrapAxisErr LR X_max u η + u * LR := hmErr
        _ ≤ cellAxisDeltaRound LR M X_max u η := by
          have : cellAxisDeltaRound LR M X_max u η =
              wrapAxisErr LR X_max u η + u * LR + (LR / (M : ℝ)) * eps_s := by
            unfold cellAxisDeltaRound; rw [hcell_eps]; ring
          have heps0 : 0 ≤ (LR / (M : ℝ)) * eps_s := by
            have h1u3 : 0 ≤ (1 + u) ^ 3 - 1 := by
              have : (1 : ℝ) ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
              linarith
            have : 0 ≤ eps_s := by dsimp [eps_s]; positivity
            positivity
          linarith
    · rw [hcell_eq_wrap _ hu0 huLt, hflM]
      omega
  · have hs_nonneg : 0 ≤ Model.toReal s := Int.floor_nonneg.mp (not_lt.mp hneg)
    have hs_lt : Model.toReal s < (M : ℝ) := Int.floor_lt.mp (by simpa using not_le.mp hge)
    set u' := Model.toReal s * (LR / (M : ℝ))
    have hu'0 : 0 ≤ u' := by positivity
    have hu'Lt : u' < LR := by
      have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
      calc Model.toReal s * (LR / (M : ℝ)) < (M : ℝ) * (LR / (M : ℝ)) :=
            mul_lt_mul_of_pos_right hs_lt (div_pos hLpos hMpos)
        _ = LR := by field_simp
    have hu'_div : u' / (LR / (M : ℝ)) = Model.toReal s := by
      have hLne : LR ≠ 0 := ne_of_gt hLpos
      have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
      dsimp [u']; field_simp
    have hu'_err : |u' - Model.toReal uM| ≤ (LR / (M : ℝ)) * eps_s := by
      have hLne : LR ≠ 0 := ne_of_gt hLpos
      have hMne : (M : ℝ) ≠ 0 := ne_of_gt hMpos
      have hid : u' - Model.toReal uM = (LR / (M : ℝ)) * (Model.toReal s - Model.toReal uM * (M : ℝ) / LR) := by
        dsimp [u']; field_simp
      rw [hid, abs_mul, abs_of_pos (div_pos hLpos hMpos)]
      exact mul_le_mul_of_nonneg_left hsBound (div_pos hLpos hMpos).le
    refine ⟨u' + LR * (m : ℝ), ?_, ?_⟩
    · have htri : |u' + LR * (m : ℝ) - xR| ≤ |u' - Model.toReal uM| + |Model.toReal uM - (xR - LR * (m : ℝ))| := by
        calc |u' + LR * (m : ℝ) - xR| = |(u' - Model.toReal uM) + (Model.toReal uM - (xR - LR * (m : ℝ)))| := by
              ring_nf
          _ ≤ |u' - Model.toReal uM| + |Model.toReal uM - (xR - LR * (m : ℝ))| := abs_add_le _ _
      have hsum : cellAxisDeltaRound LR M X_max u η =
          (LR / (M : ℝ)) * eps_s + (wrapAxisErr LR X_max u η + u * LR) := by
        unfold cellAxisDeltaRound; rw [hcell_eps]; ring
      calc |PBC.minImage1D LR (u' + LR * (m : ℝ) - xR)|
          ≤ |u' + LR * (m : ℝ) - xR| := hmin_le _
        _ ≤ (LR / (M : ℝ)) * eps_s + (wrapAxisErr LR X_max u η + u * LR) := by linarith
        _ = cellAxisDeltaRound LR M X_max u η := hsum.symm
    · rw [hcell_eq_wrap u' hu'0 hu'Lt, hu'_div]

/-- **M2-03**: Floating-point `cellOfModel` satisfies `CellPerturbBound` whenever `cellDeltaRound3D ≤ delta` and per-axis bounds fit within cell widths. -/
theorem cellOfModel_perturbBound
    {fmt : FloatFormat} {N : ℕ} (hfmt : fmt.isIEEE = true)
    (hrange : (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent)
    (boxM : PBC.Box (Model fmt)) (g : CellList.CellGrid)
    (pos : Fin N → Vec3 (Model fmt)) {X_max delta : ℝ}
    (hbox : (toRealBox boxM).pos) (hg : g.minCells) (hX : 0 ≤ X_max)
    (hdelta : cellDeltaRound3D (toRealBox boxM) g X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ≤ delta)
    (hcx : cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < Model.toReal boxM.lx / g.nx)
    (hcy : cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < Model.toReal boxM.ly / g.ny)
    (hcz : cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < Model.toReal boxM.lz / g.nz)
    (hpos : ∀ i : Fin N,
      |Model.toReal (pos i).x| ≤ X_max ∧
      |Model.toReal (pos i).y| ≤ X_max ∧
      |Model.toReal (pos i).z| ≤ X_max)
    (hfin : ∀ i : Fin N,
      let px := (pos i).x; let py := (pos i).y; let pz := (pos i).z
      Model.isFinite (Model.div px boxM.lx) = true ∧
      Model.isFinite (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down)) = true ∧
      Model.isFinite (Model.sub px (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lx px) (g.nx : Model fmt)) boxM.lx) = true ∧
      Model.isFinite (Model.div py boxM.ly) = true ∧
      Model.isFinite (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down)) = true ∧
      Model.isFinite (Model.sub py (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.ly py) (g.ny : Model fmt)) boxM.ly) = true ∧
      Model.isFinite (Model.div pz boxM.lz) = true ∧
      Model.isFinite (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down)) = true ∧
      Model.isFinite (Model.sub pz (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lz pz) (g.nz : Model fmt)) boxM.lz) = true) :
    CellPerturbBound (toRealBox boxM) g (fun i => toRealVec (pos i))
      (fun i => cellOfModel boxM g (pos i)) delta := by
  intro i
  rcases hpos i with ⟨hpx, hpy, hpz⟩
  rcases hfin i with ⟨hqx, hpxm, hwx, hsx, hqy, hpym, hwy, hsy, hqz, hpzm, hwz, hsz⟩
  obtain ⟨rx', hrx', hcx_eq⟩ := cell1DModel_perturb hfmt hrange hg.1 hbox.1 hpx hqx hpxm hwx hsx hcx
  obtain ⟨ry', hry', hcy_eq⟩ := cell1DModel_perturb hfmt hrange hg.2.1 hbox.2.1 hpy hqy hpym hwy hsy hcy
  obtain ⟨rz', hrz', hcz_eq⟩ := cell1DModel_perturb hfmt hrange hg.2.2 hbox.2.2 hpz hqz hpzm hwz hsz hcz
  refine ⟨⟨rx', ry', rz'⟩, ?_, ?_⟩
  · set m := max (cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
      (max (cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
        (cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt)))
    have hm0 : 0 ≤ m :=
      (cellAxisDeltaRound_nonneg hbox.1.le hX (Model.unitRoundoffAt_pos fmt).le
        (Model.underflowErrorAt_pos fmt).le).trans (le_max_left _ _)
    have hx_le : |PBC.minImage1D (Model.toReal boxM.lx) (rx' - Model.toReal (pos i).x)| ≤ m :=
      hrx'.trans (le_max_left _ _)
    have hy_le : |PBC.minImage1D (Model.toReal boxM.ly) (ry' - Model.toReal (pos i).y)| ≤ m :=
      hry'.trans ((le_max_left _ _).trans (le_max_right _ _))
    have hz_le : |PBC.minImage1D (Model.toReal boxM.lz) (rz' - Model.toReal (pos i).z)| ≤ m :=
      hrz'.trans ((le_max_right _ _).trans (le_max_right _ _))
    have hnormSq : Vec3.normSq (PBC.minImage (toRealBox boxM) (toRealVec (pos i)) ⟨rx', ry', rz'⟩) ≤
        3 * m ^ 2 := by
      change (PBC.minImage1D (Model.toReal boxM.lx) (rx' - Model.toReal (pos i).x)) *
          (PBC.minImage1D (Model.toReal boxM.lx) (rx' - Model.toReal (pos i).x)) +
        (PBC.minImage1D (Model.toReal boxM.ly) (ry' - Model.toReal (pos i).y)) *
          (PBC.minImage1D (Model.toReal boxM.ly) (ry' - Model.toReal (pos i).y)) +
        (PBC.minImage1D (Model.toReal boxM.lz) (rz' - Model.toReal (pos i).z)) *
          (PBC.minImage1D (Model.toReal boxM.lz) (rz' - Model.toReal (pos i).z)) ≤ 3 * m ^ 2
      have hx2 : PBC.minImage1D (Model.toReal boxM.lx) (rx' - Model.toReal (pos i).x) *
          PBC.minImage1D (Model.toReal boxM.lx) (rx' - Model.toReal (pos i).x) ≤ m ^ 2 := by
        nlinarith [abs_nonneg (PBC.minImage1D (Model.toReal boxM.lx) (rx' - Model.toReal (pos i).x)),
          sq_abs (PBC.minImage1D (Model.toReal boxM.lx) (rx' - Model.toReal (pos i).x))]
      have hy2 : PBC.minImage1D (Model.toReal boxM.ly) (ry' - Model.toReal (pos i).y) *
          PBC.minImage1D (Model.toReal boxM.ly) (ry' - Model.toReal (pos i).y) ≤ m ^ 2 := by
        nlinarith [abs_nonneg (PBC.minImage1D (Model.toReal boxM.ly) (ry' - Model.toReal (pos i).y)),
          sq_abs (PBC.minImage1D (Model.toReal boxM.ly) (ry' - Model.toReal (pos i).y))]
      have hz2 : PBC.minImage1D (Model.toReal boxM.lz) (rz' - Model.toReal (pos i).z) *
          PBC.minImage1D (Model.toReal boxM.lz) (rz' - Model.toReal (pos i).z) ≤ m ^ 2 := by
        nlinarith [abs_nonneg (PBC.minImage1D (Model.toReal boxM.lz) (rz' - Model.toReal (pos i).z)),
          sq_abs (PBC.minImage1D (Model.toReal boxM.lz) (rz' - Model.toReal (pos i).z))]
      linarith
    have hnorm : ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) ⟨rx', ry', rz'⟩‖ ≤
        Real.sqrt 3 * m := by
      rw [Vec3.norm_eq_norm]
      unfold Vec3.norm
      calc Real.sqrt (Vec3.normSq (PBC.minImage (toRealBox boxM) (toRealVec (pos i)) ⟨rx', ry', rz'⟩))
          ≤ Real.sqrt (3 * m ^ 2) := Real.sqrt_le_sqrt hnormSq
        _ = Real.sqrt 3 * m := by rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq hm0]
    have h74 : Real.sqrt 3 * m ≤ cellDeltaRound3D (toRealBox boxM) g X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) := by
      unfold cellDeltaRound3D toRealBox
      exact mul_le_mul_of_nonneg_right sqrt_three_le_seven_fourths hm0
    exact hnorm.trans (h74.trans hdelta)
  · unfold cellOfModel CellList.cellOf toRealBox
    exact Prod.ext hcx_eq (Prod.ext hcy_eq hcz_eq)

/-- **M2-04**: Floating-point 1D minimum-image error for both `div` (`f64`) and `mul invL` (`f32`) when `r_list + minImageQuotScaledErr < L / 2`. -/
theorem minImage1DModel_error
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {L invL ri rj out : Model fmt} {useDiv : Bool}
    {r_list X_max r_inv a_inv : ℝ}
    (hLpos : 0 < Model.toReal L)
    (hrList : 0 ≤ r_list) (hX : 0 ≤ X_max)
    (hri : |Model.toReal ri| ≤ X_max) (hrj : |Model.toReal rj| ≤ X_max)
    (hm : |PBC.minImage1D (Model.toReal L) (Model.toReal rj - Model.toReal ri)| ≤ r_list)
    (hLfin : Model.isFinite L = true)
    (hdRawFin : Model.isFinite (Model.sub rj ri) = true)
    (hqFin : Model.isFinite (if useDiv then Model.div (Model.sub rj ri) L else Model.mul (Model.sub rj ri) invL) = true)
    (hinvL : useDiv = false →
      Model.isFinite invL = true ∧
      MixedError (Model.toReal invL) (1 / Model.toReal L) r_inv a_inv)
    (hrinv0 : 0 ≤ r_inv) (hainv0 : 0 ≤ a_inv)
    (hquot : r_list + minImageQuotScaledErr (Model.toReal L) X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt)
      (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv) < Model.toReal L / 2)
    (hround : IsMinImage1DWithRound fmt L
      (if useDiv then Model.div (Model.sub rj ri) L else Model.mul (Model.sub rj ri) invL)
      (Model.sub rj ri) out)
    (houtFin : Model.isFinite out = true) :
    |Model.toReal out - PBC.minImage1D (Model.toReal L) (Model.toReal rj - Model.toReal ri)| ≤
      minImageAxisErr r_list X_max (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) := by
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  set LR := Model.toReal L
  set d₀ := Model.toReal rj - Model.toReal ri
  set m₀ := PBC.minImage1D LR d₀
  set k₀ := PBC.symRound (d₀ / LR)
  set dRaw := Model.sub rj ri
  set q := if useDiv then Model.div dRaw L else Model.mul dRaw invL
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have hLne : LR ≠ 0 := ne_of_gt hLpos
  have hd₀_abs : |d₀| ≤ 2 * X_max := by
    have : |Model.toReal rj - Model.toReal ri| ≤ |Model.toReal rj| + |Model.toReal ri| := abs_sub _ _
    linarith
  have hdRawErr : MixedError (Model.toReal dRaw) d₀ u 0 :=
    MixedError.of_abs_sub_le_mul hu (Model.abs_toReal_sub_sub_le_unitRoundoffAt rj ri hfmt hdRawFin)
  have hqScaled : LR * |Model.toReal q - d₀ / LR| ≤
      minImageQuotScaledErr LR X_max u η (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv) := by
    cases useDiv with
    | true =>
      have hqDiv : Model.isFinite (Model.div dRaw L) = true := hqFin
      have hLexact : MixedError (Model.toReal L) LR 0 0 := MixedError.refl _
      have hqMix := Model.mixedError_toReal_div hfmt hLfin hqDiv hdRawErr hLexact (by norm_num : (0 : ℝ) < 1)
      have hbnd := hqMix.bound
      have hrel : (1 + u) * ((u + 0) / (1 - 0)) + u = 2 * u + u ^ 2 := by ring
      have habs : (1 + u) * (0 / ((1 - 0) * |LR|)) + η = η := by ring
      rw [hrel, habs] at hbnd
      have hdiv_abs : |d₀ / LR| = |d₀| / LR := by rw [abs_div, abs_of_pos hLpos]
      rw [hdiv_abs] at hbnd
      have hmul := mul_le_mul_of_nonneg_left hbnd hLpos.le
      have hsimp : LR * ((2 * u + u ^ 2) * (|d₀| / LR) + η) = (2 * u + u ^ 2) * |d₀| + η * LR := by
        field_simp
      have hd₀_mul : (2 * u + u ^ 2) * |d₀| ≤ (2 * u + u ^ 2) * (2 * X_max) :=
        mul_le_mul_of_nonneg_left hd₀_abs (by positivity)
      have hquot_eq : minImageQuotScaledErr LR X_max u η 0 0 = (2 * u + u ^ 2) * (2 * X_max) + η * LR := by
        unfold minImageQuotScaledErr; ring
      dsimp only [q] at hmul ⊢
      simp only [↓reduceIte] at hmul ⊢
      rw [hquot_eq]
      linarith
    | false =>
      have hqMul : Model.isFinite (Model.mul dRaw invL) = true := hqFin
      obtain ⟨_, hinvErr⟩ := hinvL rfl
      have hqMix := Model.mixedError_toReal_mul hfmt hqMul hdRawErr hinvErr
      have hbnd := hqMix.bound
      have hd₀_inv : |d₀ * (1 / LR)| = |d₀| / LR := by
        rw [abs_mul, abs_div, abs_one, abs_of_pos hLpos, mul_one_div]
      have hinv_abs : |1 / LR| = 1 / LR := by rw [abs_div, abs_one, abs_of_pos hLpos]
      rw [show d₀ * (1 / LR) = d₀ / LR by ring] at hbnd
      have habs_d : |d₀ * (1 / LR)| = |d₀| / LR := by
        rw [show d₀ * (1 / LR) = d₀ / LR by ring, abs_div, abs_of_pos hLpos]
      have hmul := mul_le_mul_of_nonneg_left hbnd hLpos.le
      have h1r : (1 + r_inv) * 0 * |1 / LR| = 0 := by ring
      have h2a : (1 + 0) * 0 * (1 + u) = 0 := by ring
      have hsimp : LR * (((1 + u) * (u + r_inv + u * r_inv) + u) * |d₀ / LR| +
          ((1 + u) * ((1 + r_inv) * 0 * |1 / LR| + (1 + u) * a_inv * |d₀| + 0 * a_inv) + η)) =
          ((1 + u) * (u + r_inv + u * r_inv) + u) * |d₀| + (1 + u) ^ 2 * a_inv * |d₀| * LR + η * LR := by
        rw [abs_div, abs_of_pos hLpos]
        field_simp
        ring
      rw [hsimp] at hmul
      have hc1 : 0 ≤ (1 + u) * (u + r_inv + u * r_inv) + u := by positivity
      have hc2 : 0 ≤ (1 + u) ^ 2 * a_inv := by positivity
      have hle1 : ((1 + u) * (u + r_inv + u * r_inv) + u) * |d₀| ≤
          ((1 + u) * (u + r_inv + u * r_inv) + u) * (2 * X_max) :=
        mul_le_mul_of_nonneg_left hd₀_abs hc1
      have hle2 : (1 + u) ^ 2 * a_inv * |d₀| * LR ≤ (1 + u) ^ 2 * a_inv * (2 * X_max) * LR := by
        have : (1 + u) ^ 2 * a_inv * |d₀| ≤ (1 + u) ^ 2 * a_inv * (2 * X_max) :=
          mul_le_mul_of_nonneg_left hd₀_abs hc2
        exact mul_le_mul_of_nonneg_right this hLpos.le
      dsimp only [q, minImageQuotScaledErr] at hmul ⊢
      simp only [Bool.false_eq_true, ↓reduceIte] at hmul ⊢
      linarith
  have hm₀_eq : m₀ = d₀ - LR * (k₀ : ℝ) := rfl
  have hk₀_dist : |d₀ / LR - (k₀ : ℝ)| ≤ r_list / LR := by
    have h1 : |m₀| = LR * |d₀ / LR - (k₀ : ℝ)| := by
      dsimp [m₀, k₀, PBC.minImage1D]
      rw [show d₀ - LR * (PBC.symRound (d₀ / LR) : ℝ) = LR * (d₀ / LR - (PBC.symRound (d₀ / LR) : ℝ)) by
        field_simp]
      rw [abs_mul, abs_of_pos hLpos]
    have h2 : LR * |d₀ / LR - (k₀ : ℝ)| ≤ r_list := h1 ▸ hm
    exact (le_div_iff₀ hLpos).mpr (by linarith)
  have hq_k₀ : |Model.toReal q - (k₀ : ℝ)| < 1 / 2 := by
    have htri : |Model.toReal q - (k₀ : ℝ)| ≤ |Model.toReal q - d₀ / LR| + |d₀ / LR - (k₀ : ℝ)| := by
      calc |Model.toReal q - (k₀ : ℝ)| = |(Model.toReal q - d₀ / LR) + (d₀ / LR - (k₀ : ℝ))| := by ring_nf
        _ ≤ |Model.toReal q - d₀ / LR| + |d₀ / LR - (k₀ : ℝ)| := abs_add_le _ _
    have hq_div : |Model.toReal q - d₀ / LR| ≤
        minImageQuotScaledErr LR X_max u η (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv) / LR :=
      (le_div_iff₀ hLpos).mpr (by linarith)
    have hsum : (r_list + minImageQuotScaledErr LR X_max u η
        (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv)) / LR < 1 / 2 := by
      rw [div_lt_iff₀ hLpos]
      linarith
    have hadd : minImageQuotScaledErr LR X_max u η (if useDiv then 0 else r_inv)
        (if useDiv then 0 else a_inv) / LR + r_list / LR =
        (r_list + minImageQuotScaledErr LR X_max u η
          (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv)) / LR := by
      ring
    linarith
  rcases hround with ⟨kF, k, _, hkReal, hq_k, houtEq⟩
  have hk_eq_k₀ : k = k₀ := by
    have hdiff_lt : |(k : ℝ) - (k₀ : ℝ)| < 1 := by
      calc |(k : ℝ) - (k₀ : ℝ)| = |(Model.toReal q - (k₀ : ℝ)) - (Model.toReal q - (k : ℝ))| := by ring_nf
        _ ≤ |Model.toReal q - (k₀ : ℝ)| + |Model.toReal q - (k : ℝ)| := abs_sub _ _
        _ < 1 / 2 + 1 / 2 := by linarith
        _ = 1 := by norm_num
    by_contra hne
    have h1 : (1 : ℤ) ≤ |k - k₀| := Int.one_le_abs (sub_ne_zero.mpr hne)
    have h1R : (1 : ℝ) ≤ |(k : ℝ) - (k₀ : ℝ)| := by exact_mod_cast h1
    linarith
  subst hk_eq_k₀
  rw [houtEq] at houtFin ⊢
  have hmulFin : Model.isFinite (Model.mul L kF) = true :=
    (Model.isFinite_of_isFinite_sub hfmt houtFin).2
  obtain ⟨δm, ηm, hmEq, hδm, hηm, _⟩ := Model.toReal_mul_standardModel L kF hfmt hmulFin
  have hLk₀_abs : |LR * (k₀ : ℝ)| ≤ 2 * X_max + r_list := by
    have h1 : LR * (k₀ : ℝ) = d₀ - m₀ := by dsimp [m₀, k₀, PBC.minImage1D]; ring
    rw [h1]
    calc |d₀ - m₀| ≤ |d₀| + |m₀| := abs_sub _ _
      _ ≤ 2 * X_max + r_list := add_le_add hd₀_abs hm
  have hmul_err : |Model.toReal (Model.mul L kF) - LR * (k₀ : ℝ)| ≤ u * (2 * X_max + r_list) + η := by
    have hsub : Model.toReal (Model.mul L kF) - LR * (k₀ : ℝ) = LR * (k₀ : ℝ) * δm + ηm := by
      rw [hmEq, hkReal]; ring
    rw [hsub]
    calc |LR * (k₀ : ℝ) * δm + ηm| ≤ |LR * (k₀ : ℝ)| * |δm| + |ηm| := by
          simpa [abs_mul] using abs_add_le (LR * (k₀ : ℝ) * δm) ηm
      _ ≤ (2 * X_max + r_list) * u + η := by gcongr
      _ = u * (2 * X_max + r_list) + η := by ring
  have hsub_raw := Model.abs_toReal_sub_sub_le_unitRoundoffAt dRaw (Model.mul L kF) hfmt houtFin
  have hd_diff : |Model.toReal dRaw - Model.toReal (Model.mul L kF) - m₀| ≤
      u * (2 * X_max) + (u * (2 * X_max + r_list) + η) := by
    have hid : Model.toReal dRaw - Model.toReal (Model.mul L kF) - m₀ =
        (Model.toReal dRaw - d₀) - (Model.toReal (Model.mul L kF) - LR * (k₀ : ℝ)) := by
      rw [hm₀_eq]; ring
    have hd1 : |Model.toReal dRaw - d₀| ≤ u * (2 * X_max) :=
      hdRawErr.bound.trans (by
        have : u * |d₀| + 0 ≤ u * (2 * X_max) := by
          rw [add_zero]
          exact mul_le_mul_of_nonneg_left hd₀_abs hu
        exact this)
    calc |Model.toReal dRaw - Model.toReal (Model.mul L kF) - m₀|
        ≤ |Model.toReal dRaw - d₀| + |Model.toReal (Model.mul L kF) - LR * (k₀ : ℝ)| := by
          rw [hid]; exact abs_sub _ _
      _ ≤ u * (2 * X_max) + (u * (2 * X_max + r_list) + η) := add_le_add hd1 hmul_err
  have hm_tri : |Model.toReal dRaw - Model.toReal (Model.mul L kF)| ≤
      |m₀| + (u * (2 * X_max) + (u * (2 * X_max + r_list) + η)) := by
    calc |Model.toReal dRaw - Model.toReal (Model.mul L kF)|
        = |m₀ + (Model.toReal dRaw - Model.toReal (Model.mul L kF) - m₀)| := by ring_nf
      _ ≤ |m₀| + |Model.toReal dRaw - Model.toReal (Model.mul L kF) - m₀| := abs_add_le _ _
      _ ≤ |m₀| + (u * (2 * X_max) + (u * (2 * X_max + r_list) + η)) := by linarith
  have hfinal_tri : |Model.toReal (Model.sub dRaw (Model.mul L kF)) - m₀| ≤
      |Model.toReal (Model.sub dRaw (Model.mul L kF)) - (Model.toReal dRaw - Model.toReal (Model.mul L kF))| +
        |Model.toReal dRaw - Model.toReal (Model.mul L kF) - m₀| := by
    calc |Model.toReal (Model.sub dRaw (Model.mul L kF)) - m₀|
        = |(Model.toReal (Model.sub dRaw (Model.mul L kF)) - (Model.toReal dRaw - Model.toReal (Model.mul L kF))) +
            (Model.toReal dRaw - Model.toReal (Model.mul L kF) - m₀)| := by ring_nf
      _ ≤ _ := abs_add_le _ _
  have hcalc : u * (r_list + (u * (2 * X_max) + (u * (2 * X_max + r_list) + η))) +
      (u * (2 * X_max) + (u * (2 * X_max + r_list) + η)) = minImageAxisErr r_list X_max u η := by
    unfold minImageAxisErr; ring
  have hmul_u : u * |Model.toReal dRaw - Model.toReal (Model.mul L kF)| ≤
      u * (r_list + (u * (2 * X_max) + (u * (2 * X_max + r_list) + η))) :=
    mul_le_mul_of_nonneg_left (by linarith [hm]) hu
  linarith

private theorem isMinImage1DWithRound_nearestAway
    {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    (hrange : (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent)
    (L q d : Model fmt) (hqFin : Model.isFinite q = true) :
    IsMinImage1DWithRound fmt L q d (Model.sub d (Model.mul L (Model.roundToIntegral q .nearestAway))) := by
  have hkFin : Model.isFinite (Model.roundToIntegral q .nearestAway) = true :=
    Model.isFinite_roundToIntegral hfmt hrange q .nearestAway hqFin
  obtain ⟨k, hkEq⟩ := Model.exists_int_toReal_roundToIntegral hfmt hrange q .nearestAway hqFin
  have hhalf := Model.abs_toReal_roundToIntegral_nearestAway_sub_le hfmt hrange q hqFin
  rw [hkEq] at hhalf
  refine ⟨Model.roundToIntegral q .nearestAway, k, hkFin, hkEq, ?_, rfl⟩
  rwa [abs_sub_comm]

private theorem mixedError_dot3_triple {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {a b c : Model fmt} {a₀ b₀ c₀ e_d : ℝ}
    (he0 : 0 ≤ e_d)
    (ha : Model.isFinite a = true ∧ MixedError (Model.toReal a) a₀ 0 e_d)
    (hb : Model.isFinite b = true ∧ MixedError (Model.toReal b) b₀ 0 e_d)
    (hc : Model.isFinite c = true ∧ MixedError (Model.toReal c) c₀ 0 e_d)
    (hr2Fin : Model.isFinite (Model.fma c c (Model.fma b b (Model.mul a a))) = true) :
    let u := Model.unitRoundoffAt fmt
    let η := Model.underflowErrorAt fmt
    |Model.toReal (Model.fma c c (Model.fma b b (Model.mul a a))) - (a₀ * a₀ + b₀ * b₀ + c₀ * c₀)| ≤
      ((1 + u) ^ 3 - 1) * (a₀ * a₀ + b₀ * b₀ + c₀ * c₀) +
        (1 + u) ^ 3 * (2 * e_d * (|a₀| + |b₀| + |c₀|) + 3 * e_d ^ 2) +
        3 * (1 + u) ^ 2 * η := by
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have h1u : 0 ≤ 1 + u := by linarith
  obtain ⟨_, _, hbcFin⟩ := Model.isFinite_of_isFinite_fma hfmt hr2Fin
  obtain ⟨_, _, haFin⟩ := Model.isFinite_of_isFinite_fma hfmt hbcFin
  have ea := Model.mixedError_toReal_mul hfmt haFin ha.2 ha.2
  have eab := Model.mixedError_toReal_fma hfmt hbcFin hb.2 hb.2 ea
  have ea_bnd : |Model.toReal (Model.mul a a) - a₀ * a₀| ≤
      u * (a₀ * a₀) + (1 + u) * (2 * e_d * |a₀| + e_d ^ 2) + η := by
    have h1 := ea.bound
    rw [abs_of_nonneg (mul_self_nonneg a₀)] at h1
    linarith [show (1 + u) * (0 + 0 + 0 * 0) + u = u by ring,
      show (1 + u) * ((1 + 0) * e_d * |a₀| + (1 + 0) * e_d * |a₀| + e_d * e_d) + η =
        (1 + u) * (2 * e_d * |a₀| + e_d ^ 2) + η by ring]
  have eab_bnd : |Model.toReal (Model.fma b b (Model.mul a a)) - (b₀ * b₀ + a₀ * a₀)| ≤
      ((1 + u) ^ 2 - 1) * (a₀ * a₀ + b₀ * b₀) +
        (1 + u) ^ 2 * (2 * e_d * (|a₀| + |b₀|) + 2 * e_d ^ 2) + (2 + u) * η := by
    have h1 := eab.bound
    have hb0 : 0 ≤ b₀ * b₀ := mul_self_nonneg b₀
    have ha0 : 0 ≤ a₀ * a₀ := mul_self_nonneg a₀
    rw [abs_of_nonneg (add_nonneg hb0 ha0), abs_of_nonneg ha0] at h1
    have hsimp : u * (b₀ * b₀ + a₀ * a₀) +
        ((1 + u) * ((0 + 0 + 0 * 0) * |b₀ * b₀| +
          ((1 + 0) * e_d * |b₀| + (1 + 0) * e_d * |b₀| + e_d * e_d) +
          (((1 + u) * (0 + 0 + 0 * 0) + u) * (a₀ * a₀) +
            ((1 + u) * ((1 + 0) * e_d * |a₀| + (1 + 0) * e_d * |a₀| + e_d * e_d) + η))) + η) =
        ((1 + u) ^ 2 - 1) * (a₀ * a₀) + (u) * (b₀ * b₀) +
          (1 + u) ^ 2 * (2 * e_d * |a₀| + e_d ^ 2) + (1 + u) * (2 * e_d * |b₀| + e_d ^ 2) + (2 + u) * η := by
      ring
    rw [hsimp] at h1
    have hle_b : u * (b₀ * b₀) ≤ ((1 + u) ^ 2 - 1) * (b₀ * b₀) := by
      have : u ≤ (1 + u) ^ 2 - 1 := by nlinarith
      exact mul_le_mul_of_nonneg_right this hb0
    have hle_eb : (1 + u) * (2 * e_d * |b₀| + e_d ^ 2) ≤ (1 + u) ^ 2 * (2 * e_d * |b₀| + e_d ^ 2) := by
      have : 1 + u ≤ (1 + u) ^ 2 := by nlinarith
      exact mul_le_mul_of_nonneg_right this (by positivity)
    linarith [show ((1 + u) ^ 2 - 1) * (a₀ * a₀) + ((1 + u) ^ 2 - 1) * (b₀ * b₀) =
        ((1 + u) ^ 2 - 1) * (a₀ * a₀ + b₀ * b₀) by ring,
      show (1 + u) ^ 2 * (2 * e_d * |a₀| + e_d ^ 2) + (1 + u) ^ 2 * (2 * e_d * |b₀| + e_d ^ 2) =
        (1 + u) ^ 2 * (2 * e_d * (|a₀| + |b₀|) + 2 * e_d ^ 2) by ring]
  have eab_mix : MixedError (Model.toReal (Model.fma b b (Model.mul a a))) (b₀ * b₀ + a₀ * a₀)
      ((1 + u) ^ 2 - 1) ((1 + u) ^ 2 * (2 * e_d * (|a₀| + |b₀|) + 2 * e_d ^ 2) + (2 + u) * η) := by
    refine ⟨by nlinarith, by positivity, ?_⟩
    rw [abs_of_nonneg (add_nonneg (mul_self_nonneg b₀) (mul_self_nonneg a₀))]
    linarith [eab_bnd]
  have eabc := Model.mixedError_toReal_fma hfmt hr2Fin hc.2 hc.2 eab_mix
  have h1 := eabc.bound
  have hc0 : 0 ≤ c₀ * c₀ := mul_self_nonneg c₀
  have hba0 : 0 ≤ b₀ * b₀ + a₀ * a₀ := add_nonneg (mul_self_nonneg b₀) (mul_self_nonneg a₀)
  rw [abs_of_nonneg (add_nonneg hc0 hba0), abs_of_nonneg hba0] at h1
  have hsimp : u * (c₀ * c₀ + (b₀ * b₀ + a₀ * a₀)) +
      ((1 + u) * ((0 + 0 + 0 * 0) * |c₀ * c₀| +
        ((1 + 0) * e_d * |c₀| + (1 + 0) * e_d * |c₀| + e_d * e_d) +
        (((1 + u) ^ 2 - 1) * (b₀ * b₀ + a₀ * a₀) +
          ((1 + u) ^ 2 * (2 * e_d * (|a₀| + |b₀|) + 2 * e_d ^ 2) + (2 + u) * η))) + η) =
      ((1 + u) ^ 3 - 1) * (a₀ * a₀ + b₀ * b₀) + u * (c₀ * c₀) +
        (1 + u) ^ 3 * (2 * e_d * (|a₀| + |b₀|) + 2 * e_d ^ 2) +
        (1 + u) * (2 * e_d * |c₀| + e_d ^ 2) + ((1 + u) * (2 + u) + 1) * η := by
    ring
  rw [hsimp] at h1
  have hle_c : u * (c₀ * c₀) ≤ ((1 + u) ^ 3 - 1) * (c₀ * c₀) := by
    have : u ≤ (1 + u) ^ 3 - 1 := by
      have : (1 + u) ^ 3 - 1 - u = 2 * u + 3 * u ^ 2 + u ^ 3 := by ring
      have : 0 ≤ 2 * u + 3 * u ^ 2 + u ^ 3 := by positivity
      linarith
    exact mul_le_mul_of_nonneg_right this hc0
  have hle_ec : (1 + u) * (2 * e_d * |c₀| + e_d ^ 2) ≤ (1 + u) ^ 3 * (2 * e_d * |c₀| + e_d ^ 2) := by
    have : 1 + u ≤ (1 + u) ^ 3 := by
      have : (1 + u) ^ 3 - (1 + u) = 2 * u + 3 * u ^ 2 + u ^ 3 := by ring
      have : 0 ≤ 2 * u + 3 * u ^ 2 + u ^ 3 := by positivity
      linarith
    exact mul_le_mul_of_nonneg_right this (by positivity)
  have hle_eta : ((1 + u) * (2 + u) + 1) * η ≤ 3 * (1 + u) ^ 2 * η := by
    have : 3 * (1 + u) ^ 2 - ((1 + u) * (2 + u) + 1) = 2 * u ^ 2 + 3 * u := by ring
    have : 0 ≤ 2 * u ^ 2 + 3 * u := by positivity
    nlinarith
  have heq_target : Model.toReal (Model.fma c c (Model.fma b b (Model.mul a a))) - (a₀ * a₀ + b₀ * b₀ + c₀ * c₀) =
      Model.toReal (Model.fma c c (Model.fma b b (Model.mul a a))) - (c₀ * c₀ + (b₀ * b₀ + a₀ * a₀)) := by
    ring
  rw [heq_target]
  linarith [show ((1 + u) ^ 3 - 1) * (a₀ * a₀ + b₀ * b₀) + ((1 + u) ^ 3 - 1) * (c₀ * c₀) =
      ((1 + u) ^ 3 - 1) * (a₀ * a₀ + b₀ * b₀ + c₀ * c₀) by ring,
    show (1 + u) ^ 3 * (2 * e_d * (|a₀| + |b₀|) + 2 * e_d ^ 2) +
        (1 + u) ^ 3 * (2 * e_d * |c₀| + e_d ^ 2) =
      (1 + u) ^ 3 * (2 * e_d * (|a₀| + |b₀| + |c₀|) + 3 * e_d ^ 2) by ring]

private theorem mixedError_dot3_eval {fmt : FloatFormat} (hfmt : fmt.isIEEE = true)
    {d : Vec3 (Model fmt)} {r2 : Model fmt} {m₀ : Vec3 ℝ} {e_d : ℝ}
    (he0 : 0 ≤ e_d)
    (hd : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) m₀.x 0 e_d) ∧
          (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) m₀.y 0 e_d) ∧
          (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) m₀.z 0 e_d))
    (hr2Fin : Model.isFinite r2 = true)
    (heval : IsDot3Eval fmt d r2) :
    let u := Model.unitRoundoffAt fmt
    let η := Model.underflowErrorAt fmt
    |Model.toReal r2 - Vec3.normSq m₀| ≤
      ((1 + u) ^ 3 - 1) * Vec3.normSq m₀ +
        (1 + u) ^ 3 * (2 * Real.sqrt 3 * e_d * ‖m₀‖ + 3 * e_d ^ 2) +
        3 * (1 + u) ^ 2 * η := by
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have hcs : |m₀.x| + |m₀.y| + |m₀.z| ≤ Real.sqrt 3 * ‖m₀‖ := by
    have hsq : (|m₀.x| + |m₀.y| + |m₀.z|) ^ 2 ≤ 3 * Vec3.normSq m₀ := by
      have hnonneg : 0 ≤ (|m₀.x| - |m₀.y|) ^ 2 + (|m₀.y| - |m₀.z|) ^ 2 + (|m₀.z| - |m₀.x|) ^ 2 := by
        positivity
      change (|m₀.x| + |m₀.y| + |m₀.z|) ^ 2 ≤ 3 * (m₀.x * m₀.x + m₀.y * m₀.y + m₀.z * m₀.z)
      nlinarith [sq_abs m₀.x, sq_abs m₀.y, sq_abs m₀.z]
    have hns : Vec3.normSq m₀ = ‖m₀‖ ^ 2 := by rw [Vec3.normSq_eq_norm_sq, sq]
    rw [hns] at hsq
    calc |m₀.x| + |m₀.y| + |m₀.z| = Real.sqrt ((|m₀.x| + |m₀.y| + |m₀.z|) ^ 2) :=
          (Real.sqrt_sq (by positivity)).symm
      _ ≤ Real.sqrt (3 * ‖m₀‖ ^ 2) := Real.sqrt_le_sqrt hsq
      _ = Real.sqrt 3 * ‖m₀‖ := by rw [Real.sqrt_mul (by norm_num), Real.sqrt_sq (norm_nonneg m₀)]
  have hcs_mul : 2 * e_d * (|m₀.x| + |m₀.y| + |m₀.z|) ≤ 2 * Real.sqrt 3 * e_d * ‖m₀‖ := by
    nlinarith [mul_le_mul_of_nonneg_left hcs (by positivity : 0 ≤ 2 * e_d)]
  have h1u3 : 0 ≤ (1 + u) ^ 3 := by positivity
  have hnormSq_def : Vec3.normSq m₀ = m₀.x * m₀.x + m₀.y * m₀.y + m₀.z * m₀.z := rfl
  rcases heval with rfl | rfl | rfl
  · have h := mixedError_dot3_triple hfmt he0 hd.2.1 hd.1 hd.2.2 hr2Fin
    have hns : m₀.y * m₀.y + m₀.x * m₀.x + m₀.z * m₀.z = Vec3.normSq m₀ := by
      rw [hnormSq_def]; ring
    rw [hns] at h
    have habs : |m₀.y| + |m₀.x| + |m₀.z| = |m₀.x| + |m₀.y| + |m₀.z| := by ring
    rw [habs] at h
    nlinarith [mul_le_mul_of_nonneg_left hcs_mul h1u3]
  · have h := mixedError_dot3_triple hfmt he0 hd.1 hd.2.1 hd.2.2 hr2Fin
    rw [← hnormSq_def] at h
    nlinarith [mul_le_mul_of_nonneg_left hcs_mul h1u3]
  · obtain ⟨hxyFin, hzFin⟩ := Model.isFinite_of_isFinite_add hfmt hr2Fin
    obtain ⟨hxFin, hyFin⟩ := Model.isFinite_of_isFinite_add hfmt hxyFin
    have ex := Model.mixedError_toReal_mul hfmt hxFin hd.1.2 hd.1.2
    have ey := Model.mixedError_toReal_mul hfmt hyFin hd.2.1.2 hd.2.1.2
    have ez := Model.mixedError_toReal_mul hfmt hzFin hd.2.2.2 hd.2.2.2
    have exy := Model.mixedError_toReal_add_of_mul_nonneg hfmt hxyFin ex ey
      (mul_nonneg (mul_self_nonneg m₀.x) (mul_self_nonneg m₀.y))
    have exyz := Model.mixedError_toReal_add_of_mul_nonneg hfmt hr2Fin exy ez
      (mul_nonneg (add_nonneg (mul_self_nonneg m₀.x) (mul_self_nonneg m₀.y)) (mul_self_nonneg m₀.z))
    have hbnd := exyz.bound
    have hmul0 : (1 + u) * (0 + 0 + 0 * 0) + u = u := by ring
    have hmax2 : max ((1 + u) * u + u) u = (1 + u) * u + u := by
      apply max_eq_left; nlinarith
    rw [hmul0, max_self, hmax2] at hbnd
    have hrel : (1 + u) * ((1 + u) * u + u) + u = (1 + u) ^ 3 - 1 := by ring
    rw [hrel] at hbnd
    rw [show m₀.x * m₀.x + m₀.y * m₀.y + m₀.z * m₀.z = Vec3.normSq m₀ from rfl,
      abs_of_nonneg (Vec3.normSq_nonneg m₀)] at hbnd
    have habs_simp : (1 + u) * ((1 + u) *
        (((1 + u) * ((1 + 0) * e_d * |m₀.x| + (1 + 0) * e_d * |m₀.x| + e_d * e_d) + η) +
         ((1 + u) * ((1 + 0) * e_d * |m₀.y| + (1 + 0) * e_d * |m₀.y| + e_d * e_d) + η)) +
        ((1 + u) * ((1 + 0) * e_d * |m₀.z| + (1 + 0) * e_d * |m₀.z| + e_d * e_d) + η)) =
        (1 + u) ^ 3 * (2 * e_d * (|m₀.x| + |m₀.y|)) + (1 + u) ^ 2 * (2 * e_d * |m₀.z|) +
        (1 + u) ^ 3 * (2 * e_d ^ 2) + (1 + u) ^ 2 * e_d ^ 2 + (2 * (1 + u) ^ 2 + (1 + u)) * η := by
      ring
    rw [habs_simp] at hbnd
    have h1u2_le : (1 + u) ^ 2 ≤ (1 + u) ^ 3 := by nlinarith
    have h2 : (1 + u) ^ 2 * (2 * e_d * |m₀.z|) ≤ (1 + u) ^ 3 * (2 * e_d * |m₀.z|) :=
      mul_le_mul_of_nonneg_right h1u2_le (by positivity)
    have h3 : (1 + u) ^ 2 * e_d ^ 2 ≤ (1 + u) ^ 3 * e_d ^ 2 :=
      mul_le_mul_of_nonneg_right h1u2_le (by positivity)
    have h4 : (2 * (1 + u) ^ 2 + (1 + u)) * η ≤ 3 * (1 + u) ^ 2 * η := by
      have : 1 + u ≤ (1 + u) ^ 2 := by nlinarith
      nlinarith
    have hcs2 := mul_le_mul_of_nonneg_left hcs_mul h1u3
    linarith

/-- Schedule-polymorphic cutoff screening soundness for any `IsMinImage1DWithRound` and `IsDot3Eval`. -/
theorem cutoffScreenEval_bound
    {fmt : FloatFormat} {N : ℕ} (hfmt : fmt.isIEEE = true)
    (boxM invBoxM : PBC.Box (Model fmt)) (useDiv : Bool)
    (rList2M : Model fmt) (pos : Fin N → Vec3 (Model fmt))
    (accept : Fin N → Fin N → Prop)
    {r_list X_max delta r_inv a_inv r_r2 a_r2 : ℝ}
    (hbox : (toRealBox boxM).pos) (hrList : 0 < r_list) (hX : 0 ≤ X_max)
    (hdelta0 : 0 ≤ delta) (hdelta_le : delta ≤ r_list)
    (hcut : cutoffDeltaRound r_list X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) r_r2 a_r2 ≤ delta)
    (hquot_x : r_list + minImageQuotScaledErr (Model.toReal boxM.lx) X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt)
      (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv) < Model.toReal boxM.lx / 2)
    (hquot_y : r_list + minImageQuotScaledErr (Model.toReal boxM.ly) X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt)
      (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv) < Model.toReal boxM.ly / 2)
    (hquot_z : r_list + minImageQuotScaledErr (Model.toReal boxM.lz) X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt)
      (if useDiv then 0 else r_inv) (if useDiv then 0 else a_inv) < Model.toReal boxM.lz / 2)
    (hBoxFin : Model.isFinite boxM.lx = true ∧ Model.isFinite boxM.ly = true ∧
      Model.isFinite boxM.lz = true)
    (hinvBox : useDiv = false →
      (Model.isFinite invBoxM.lx = true ∧
        MixedError (Model.toReal invBoxM.lx) (1 / Model.toReal boxM.lx) r_inv a_inv) ∧
      (Model.isFinite invBoxM.ly = true ∧
        MixedError (Model.toReal invBoxM.ly) (1 / Model.toReal boxM.ly) r_inv a_inv) ∧
      (Model.isFinite invBoxM.lz = true ∧
        MixedError (Model.toReal invBoxM.lz) (1 / Model.toReal boxM.lz) r_inv a_inv))
    (hrinv0 : 0 ≤ r_inv) (hainv0 : 0 ≤ a_inv)
    (hrList2 : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (r_list ^ 2) r_r2 a_r2)
    (hpos : ∀ i : Fin N,
      |Model.toReal (pos i).x| ≤ X_max ∧
      |Model.toReal (pos i).y| ≤ X_max ∧
      |Model.toReal (pos i).z| ≤ X_max)
    (heval : ∀ i j : Fin N, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤ r_list - delta →
      ∃ d : Vec3 (Model fmt), ∃ r2 : Model fmt,
        let dRx := Model.sub (pos j).x (pos i).x
        let dRy := Model.sub (pos j).y (pos i).y
        let dRz := Model.sub (pos j).z (pos i).z
        let qx := if useDiv then Model.div dRx boxM.lx else Model.mul dRx invBoxM.lx
        let qy := if useDiv then Model.div dRy boxM.ly else Model.mul dRy invBoxM.ly
        let qz := if useDiv then Model.div dRz boxM.lz else Model.mul dRz invBoxM.lz
        Model.isFinite dRx = true ∧ Model.isFinite qx = true ∧ Model.isFinite d.x = true ∧
        Model.isFinite dRy = true ∧ Model.isFinite qy = true ∧ Model.isFinite d.y = true ∧
        Model.isFinite dRz = true ∧ Model.isFinite qz = true ∧ Model.isFinite d.z = true ∧
        IsMinImage1DWithRound fmt boxM.lx qx dRx d.x ∧
        IsMinImage1DWithRound fmt boxM.ly qy dRy d.y ∧
        IsMinImage1DWithRound fmt boxM.lz qz dRz d.z ∧
        Model.isFinite r2 = true ∧
        IsDot3Eval fmt d r2 ∧
        (Model.Le r2 rList2M → accept i j)) :
    CutoffScreenBound (toRealBox boxM) (fun i => toRealVec (pos i)) r_list delta accept := by
  intro i j hij hdist
  obtain ⟨d, r2, hdxRaw, hqx, hdx, hdyRaw, hqy, hdy, hdzRaw, hqz, hdz,
    hrx, hry, hrz, hr2Fin, hdot, hacc⟩ := heval i j hij hdist
  set box := toRealBox boxM
  set m₀ := PBC.minImage box (toRealVec (pos i)) (toRealVec (pos j))
  have hm₀_le : ‖m₀‖ ≤ r_list - delta := hdist
  have hm₀_r : ‖m₀‖ ≤ r_list := hm₀_le.trans (by linarith)
  have hm₀_sq : Vec3.normSq m₀ ≤ r_list ^ 2 := by
    rw [Vec3.normSq_eq_norm_sq]
    exact sq_le_sq' (by linarith [norm_nonneg m₀]) hm₀_r
  have hm₀_comp := minImage_comp_le hrList.le (by rw [← sq]; exact hm₀_sq)
  have hxErr := minImage1DModel_error hfmt hbox.1 hrList.le hX (hpos i).1 (hpos j).1
    hm₀_comp.1 hBoxFin.1 hdxRaw hqx (fun h => (hinvBox h).1) hrinv0 hainv0 hquot_x hrx hdx
  have hyErr := minImage1DModel_error hfmt hbox.2.1 hrList.le hX (hpos i).2.1 (hpos j).2.1
    hm₀_comp.2.1 hBoxFin.2.1 hdyRaw hqy (fun h => (hinvBox h).2.1) hrinv0 hainv0 hquot_y hry hdy
  have hzErr := minImage1DModel_error hfmt hbox.2.2 hrList.le hX (hpos i).2.2 (hpos j).2.2
    hm₀_comp.2.2 hBoxFin.2.2 hdzRaw hqz (fun h => (hinvBox h).2.2) hrinv0 hainv0 hquot_z hrz hdz
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  set e_d := minImageAxisErr r_list X_max u η
  have he_d0 : 0 ≤ e_d := by
    dsimp [e_d, minImageAxisErr]
    have := (Model.unitRoundoffAt_pos fmt).le
    have := (Model.underflowErrorAt_pos fmt).le
    positivity
  have hxErr' : |Model.toReal d.x - m₀.x| ≤ e_d := hxErr
  have hyErr' : |Model.toReal d.y - m₀.y| ≤ e_d := hyErr
  have hzErr' : |Model.toReal d.z - m₀.z| ≤ e_d := hzErr
  have hd_mix : (Model.isFinite d.x = true ∧ MixedError (Model.toReal d.x) m₀.x 0 e_d) ∧
      (Model.isFinite d.y = true ∧ MixedError (Model.toReal d.y) m₀.y 0 e_d) ∧
      (Model.isFinite d.z = true ∧ MixedError (Model.toReal d.z) m₀.z 0 e_d) :=
    ⟨⟨hdx, ⟨le_rfl, he_d0, by simpa [zero_mul, zero_add] using hxErr'⟩⟩,
     ⟨hdy, ⟨le_rfl, he_d0, by simpa [zero_mul, zero_add] using hyErr'⟩⟩,
     ⟨hdz, ⟨le_rfl, he_d0, by simpa [zero_mul, zero_add] using hzErr'⟩⟩⟩
  have hdot_bnd := mixedError_dot3_eval hfmt he_d0 hd_mix hr2Fin hdot
  have hr2_le : Model.toReal r2 ≤ Vec3.normSq m₀ +
      ((1 + u) ^ 3 - 1) * Vec3.normSq m₀ +
      (1 + u) ^ 3 * (2 * Real.sqrt 3 * e_d * ‖m₀‖ + 3 * e_d ^ 2) +
      3 * (1 + u) ^ 2 * η := by
    linarith [(abs_le.mp hdot_bnd).2]
  have hrList2_ge : r_list ^ 2 - (r_r2 * r_list ^ 2 + a_r2) ≤ Model.toReal rList2M := by
    have hb := hrList2.2.bound
    rw [abs_of_nonneg (sq_nonneg r_list)] at hb
    linarith [(abs_le.mp hb).1]
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have h1u3_1 : 0 ≤ (1 + u) ^ 3 - 1 := by
    have : (1 : ℝ) ≤ (1 + u) ^ 3 := one_le_pow₀ (by linarith)
    linarith
  have hm₀_sq_le_sq : Vec3.normSq m₀ ≤ (r_list - delta) ^ 2 := by
    calc Vec3.normSq m₀ = ‖m₀‖ ^ 2 := by rw [Vec3.normSq_eq_norm_sq, sq]
      _ ≤ (r_list - delta) ^ 2 := sq_le_sq' (by linarith [norm_nonneg m₀]) hm₀_le
  have hm₀_sq_le_r2 : ((1 + u) ^ 3 - 1) * Vec3.normSq m₀ ≤ ((1 + u) ^ 3 - 1) * r_list ^ 2 :=
    mul_le_mul_of_nonneg_left hm₀_sq h1u3_1
  have hsqrt_le : (1 + u) ^ 3 * (2 * Real.sqrt 3 * e_d * ‖m₀‖ + 3 * e_d ^ 2) ≤
      (1 + u) ^ 3 * ((7 / 2 : ℝ) * e_d * r_list + 3 * e_d ^ 2) := by
    have h1 : 2 * Real.sqrt 3 * e_d * ‖m₀‖ ≤ (7 / 2 : ℝ) * e_d * r_list := by
      have ha : 2 * Real.sqrt 3 * e_d ≤ (7 / 2 : ℝ) * e_d :=
        mul_le_mul_of_nonneg_right two_mul_sqrt_three_le_seven_halves he_d0
      calc 2 * Real.sqrt 3 * e_d * ‖m₀‖ ≤ (7 / 2 : ℝ) * e_d * ‖m₀‖ :=
            mul_le_mul_of_nonneg_right ha (norm_nonneg _)
        _ ≤ (7 / 2 : ℝ) * e_d * r_list :=
            mul_le_mul_of_nonneg_left hm₀_r (by positivity)
    have : 2 * Real.sqrt 3 * e_d * ‖m₀‖ + 3 * e_d ^ 2 ≤ (7 / 2 : ℝ) * e_d * r_list + 3 * e_d ^ 2 := by
      linarith
    exact mul_le_mul_of_nonneg_left this (by positivity)
  have hrList_ne : r_list ≠ 0 := ne_of_gt hrList
  have hE_eq : (((1 + u) ^ 3 - 1) + r_r2) * r_list ^ 2 +
      (1 + u) ^ 3 * ((7 / 2 : ℝ) * e_d * r_list + 3 * e_d ^ 2) +
      3 * (1 + u) ^ 2 * η + a_r2 =
      r_list * cutoffDeltaRound r_list X_max u η r_r2 a_r2 := by
    unfold cutoffDeltaRound
    dsimp [e_d]
    field_simp
    ring
  have hdiff_sq : r_list ^ 2 - (r_list - delta) ^ 2 = delta * (2 * r_list - delta) := by ring
  have hdelta_prod : r_list * cutoffDeltaRound r_list X_max u η r_r2 a_r2 ≤ delta * (2 * r_list - delta) := by
    have h1 : r_list * cutoffDeltaRound r_list X_max u η r_r2 a_r2 ≤ r_list * delta :=
      mul_le_mul_of_nonneg_left hcut hrList.le
    have h2 : r_list ≤ 2 * r_list - delta := by linarith
    have h3 : delta * r_list ≤ delta * (2 * r_list - delta) :=
      mul_le_mul_of_nonneg_left h2 hdelta0
    linarith
  have hr2_le_rList2 : Model.toReal r2 ≤ Model.toReal rList2M := by
    linarith
  exact hacc ((Model.Interval.le_iff_toReal_le_of_isFinite r2 rList2M hr2Fin hrList2.1).mpr hr2_le_rList2)

/-- **M2-05**: Emitted PTX cutoff test `cutoffAcceptPtx` satisfies `CutoffScreenBound` when `certifiedDeltaRound ≤ delta`. -/
theorem cutoffScreenModel_bound
    {fmt : FloatFormat} {N : ℕ} (hfmt : fmt.isIEEE = true)
    (hrange : (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent)
    (boxM invBoxM : PBC.Box (Model fmt)) (g : CellList.CellGrid) (useDiv : Bool)
    (rList2M : Model fmt) (pos : Fin N → Vec3 (Model fmt))
    {r_list X_max delta : ℝ}
    (hbox : (toRealBox boxM).pos) (hg : g.minCells) (hrList : 0 < r_list) (hX : 0 ≤ X_max)
    (hdelta0 : 0 ≤ delta) (hdelta_le : delta ≤ r_list)
    (hgx : r_list + delta ≤ Model.toReal boxM.lx / g.nx)
    (hgy : r_list + delta ≤ Model.toReal boxM.ly / g.ny)
    (hgz : r_list + delta ≤ Model.toReal boxM.lz / g.nz)
    (hcert : certifiedDeltaRound (toRealBox boxM) g r_list X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) useDiv ≤ delta)
    (hBoxFin : Model.isFinite boxM.lx = true ∧ Model.isFinite boxM.ly = true ∧
      Model.isFinite boxM.lz = true)
    (hinvBox : useDiv = false →
      (Model.isFinite invBoxM.lx = true ∧
        MixedError (Model.toReal invBoxM.lx) (1 / Model.toReal boxM.lx)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.ly = true ∧
        MixedError (Model.toReal invBoxM.ly) (1 / Model.toReal boxM.ly)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.lz = true ∧
        MixedError (Model.toReal invBoxM.lz) (1 / Model.toReal boxM.lz)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)))
    (hrList2 : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (r_list ^ 2)
        (4 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt))
    (hpos : ∀ i : Fin N,
      |Model.toReal (pos i).x| ≤ X_max ∧
      |Model.toReal (pos i).y| ≤ X_max ∧
      |Model.toReal (pos i).z| ≤ X_max)
    (hfin : ∀ i j : Fin N, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤ r_list - delta →
      let dRaw : Vec3 (Model fmt) :=
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
      let qx := if useDiv then Model.div dRaw.x boxM.lx else Model.mul dRaw.x invBoxM.lx
      let qy := if useDiv then Model.div dRaw.y boxM.ly else Model.mul dRaw.y invBoxM.ly
      let qz := if useDiv then Model.div dRaw.z boxM.lz else Model.mul dRaw.z invBoxM.lz
      let d := minImageVecModel boxM invBoxM useDiv dRaw
      Model.isFinite dRaw.x = true ∧ Model.isFinite qx = true ∧ Model.isFinite d.x = true ∧
      Model.isFinite dRaw.y = true ∧ Model.isFinite qy = true ∧ Model.isFinite d.y = true ∧
      Model.isFinite dRaw.z = true ∧ Model.isFinite qz = true ∧ Model.isFinite d.z = true ∧
      Model.isFinite (dotPtxModel d) = true) :
    CutoffScreenBound (toRealBox boxM) (fun i => toRealVec (pos i)) r_list delta
      (cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) := by
  set u := Model.unitRoundoffAt fmt
  set η := Model.underflowErrorAt fmt
  have hu : 0 ≤ u := (Model.unitRoundoffAt_pos fmt).le
  have hη : 0 ≤ η := (Model.underflowErrorAt_pos fmt).le
  have hcut : cutoffDeltaRound r_list X_max u η (4 * u) (2 * η) ≤ delta := by
    have : cutoffDeltaRound r_list X_max u η (4 * u) (2 * η) ≤
        certifiedDeltaRound (toRealBox boxM) g r_list X_max u η useDiv := by
      unfold certifiedDeltaRound
      exact (le_max_left _ _).trans (le_max_right _ _)
    exact this.trans hcert
  have hqx_le : minImageQuotScaledErr (Model.toReal boxM.lx) X_max u η
      (if useDiv then 0 else 2 * u) (if useDiv then 0 else 2 * η) ≤ delta := by
    have : minImageQuotScaledErr (Model.toReal boxM.lx) X_max u η
        (if useDiv then 0 else 2 * u) (if useDiv then 0 else 2 * η) ≤
        certifiedDeltaRound (toRealBox boxM) g r_list X_max u η useDiv := by
      unfold certifiedDeltaRound toRealBox
      dsimp only
      exact (le_max_left _ _).trans ((le_max_right _ _).trans (le_max_right _ _))
    exact this.trans hcert
  have hqy_le : minImageQuotScaledErr (Model.toReal boxM.ly) X_max u η
      (if useDiv then 0 else 2 * u) (if useDiv then 0 else 2 * η) ≤ delta := by
    have : minImageQuotScaledErr (Model.toReal boxM.ly) X_max u η
        (if useDiv then 0 else 2 * u) (if useDiv then 0 else 2 * η) ≤
        certifiedDeltaRound (toRealBox boxM) g r_list X_max u η useDiv := by
      unfold certifiedDeltaRound toRealBox
      dsimp only
      exact ((le_max_left _ _).trans (le_max_right _ _)).trans
        ((le_max_right _ _).trans (le_max_right _ _))
    exact this.trans hcert
  have hqz_le : minImageQuotScaledErr (Model.toReal boxM.lz) X_max u η
      (if useDiv then 0 else 2 * u) (if useDiv then 0 else 2 * η) ≤ delta := by
    have : minImageQuotScaledErr (Model.toReal boxM.lz) X_max u η
        (if useDiv then 0 else 2 * u) (if useDiv then 0 else 2 * η) ≤
        certifiedDeltaRound (toRealBox boxM) g r_list X_max u η useDiv := by
      unfold certifiedDeltaRound toRealBox
      dsimp only
      exact ((le_max_right _ _).trans (le_max_right _ _)).trans
        ((le_max_right _ _).trans (le_max_right _ _))
    exact this.trans hcert
  have hhalf_lt : ∀ L : ℝ, ∀ M : ℕ, 0 < L → 3 ≤ M → r_list + delta ≤ L / M →
      ∀ qerr : ℝ, qerr ≤ delta → r_list + qerr < L / 2 := fun L M hLpos hM hLM qerr hq => by
    have hM3 : (3 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
    have hL3 : L / (M : ℝ) ≤ L / 3 := div_le_div_of_nonneg_left hLpos.le (by norm_num) hM3
    have hL2 : L / 3 < L / 2 := by linarith
    linarith
  refine cutoffScreenEval_bound hfmt boxM invBoxM useDiv rList2M pos
    (cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) hbox hrList hX hdelta0 hdelta_le hcut
    (hhalf_lt _ g.nx hbox.1 hg.1 hgx _ hqx_le)
    (hhalf_lt _ g.ny hbox.2.1 hg.2.1 hgy _ hqy_le)
    (hhalf_lt _ g.nz hbox.2.2 hg.2.2 hgz _ hqz_le)
    hBoxFin hinvBox (by positivity) (by positivity) hrList2 hpos ?_
  intro i j hij hdist
  obtain ⟨hdxRaw, hqx, hdx, hdyRaw, hqy, hdy, hdzRaw, hqz, hdz, hr2Fin⟩ := hfin i j hij hdist
  set dRaw : Vec3 (Model fmt) :=
    ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
  refine ⟨minImageVecModel boxM invBoxM useDiv dRaw,
    dotPtxModel (minImageVecModel boxM invBoxM useDiv dRaw),
    hdxRaw, hqx, hdx, hdyRaw, hqy, hdy, hdzRaw, hqz, hdz, ?_, ?_, ?_, hr2Fin, Or.inl rfl, fun h => h⟩
  · cases useDiv with
    | true => exact isMinImage1DWithRound_nearestAway hfmt hrange boxM.lx _ dRaw.x hqx
    | false => exact isMinImage1DWithRound_nearestAway hfmt hrange boxM.lx _ dRaw.x hqx
  · cases useDiv with
    | true => exact isMinImage1DWithRound_nearestAway hfmt hrange boxM.ly _ dRaw.y hqy
    | false => exact isMinImage1DWithRound_nearestAway hfmt hrange boxM.ly _ dRaw.y hqy
  · cases useDiv with
    | true => exact isMinImage1DWithRound_nearestAway hfmt hrange boxM.lz _ dRaw.z hqz
    | false => exact isMinImage1DWithRound_nearestAway hfmt hrange boxM.lz _ dRaw.z hqz

/-- **M2-06**: End-to-end IEEE-754 floating-point Verlet neighbor-list completeness theorem. -/
theorem verletBuildFP_complete
    {fmt : FloatFormat} {N : ℕ} (hfmt : fmt.isIEEE = true)
    (hrange : (fmt.fracWidth : ℤ) ≤ fmt.maxNormalExponent)
    (boxM invBoxM : PBC.Box (Model fmt)) (g : CellList.CellGrid) (useDiv : Bool)
    (cfg : VerletConfig ℝ) (rList2M : Model fmt) (pos : Fin N → Vec3 (Model fmt))
    {X_max : ℝ} (maxNeighbors : ℕ)
    (hcfg : cfg.valid (toRealBox boxM) g) (hX : 0 ≤ X_max)
    (hcert : certifiedDeltaRound (toRealBox boxM) g cfg.rList X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) useDiv ≤ cfg.deltaRound)
    (hBoxFin : Model.isFinite boxM.lx = true ∧ Model.isFinite boxM.ly = true ∧
      Model.isFinite boxM.lz = true)
    (hinvBox : useDiv = false →
      (Model.isFinite invBoxM.lx = true ∧
        MixedError (Model.toReal invBoxM.lx) (1 / Model.toReal boxM.lx)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.ly = true ∧
        MixedError (Model.toReal invBoxM.ly) (1 / Model.toReal boxM.ly)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)) ∧
      (Model.isFinite invBoxM.lz = true ∧
        MixedError (Model.toReal invBoxM.lz) (1 / Model.toReal boxM.lz)
          (2 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt)))
    (hrList2 : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (cfg.rList ^ 2)
        (4 * Model.unitRoundoffAt fmt) (2 * Model.underflowErrorAt fmt))
    (hpos : ∀ i : Fin N,
      |Model.toReal (pos i).x| ≤ X_max ∧
      |Model.toReal (pos i).y| ≤ X_max ∧
      |Model.toReal (pos i).z| ≤ X_max)
    (hcellFin : ∀ i : Fin N,
      let px := (pos i).x; let py := (pos i).y; let pz := (pos i).z
      Model.isFinite (Model.div px boxM.lx) = true ∧
      Model.isFinite (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down)) = true ∧
      Model.isFinite (Model.sub px (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lx px) (g.nx : Model fmt)) boxM.lx) = true ∧
      Model.isFinite (Model.div py boxM.ly) = true ∧
      Model.isFinite (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down)) = true ∧
      Model.isFinite (Model.sub py (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.ly py) (g.ny : Model fmt)) boxM.ly) = true ∧
      Model.isFinite (Model.div pz boxM.lz) = true ∧
      Model.isFinite (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down)) = true ∧
      Model.isFinite (Model.sub pz (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lz pz) (g.nz : Model fmt)) boxM.lz) = true)
    (hcutFin : ∀ i j : Fin N, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤ cfg.rList - cfg.deltaRound →
      let dRaw : Vec3 (Model fmt) :=
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
      let qx := if useDiv then Model.div dRaw.x boxM.lx else Model.mul dRaw.x invBoxM.lx
      let qy := if useDiv then Model.div dRaw.y boxM.ly else Model.mul dRaw.y invBoxM.ly
      let qz := if useDiv then Model.div dRaw.z boxM.lz else Model.mul dRaw.z invBoxM.lz
      let d := minImageVecModel boxM invBoxM useDiv dRaw
      Model.isFinite dRaw.x = true ∧ Model.isFinite qx = true ∧ Model.isFinite d.x = true ∧
      Model.isFinite dRaw.y = true ∧ Model.isFinite qy = true ∧ Model.isFinite d.y = true ∧
      Model.isFinite dRaw.z = true ∧ Model.isFinite qz = true ∧ Model.isFinite d.z = true ∧
      Model.isFinite (dotPtxModel d) = true)
    (hovf : verletOverflowCount g (fun i => cellOfModel boxM g (pos i))
      (cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) maxNeighbors = 0) :
    ∀ i j, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      j ∈ verletStoredNeighbors g (fun i => cellOfModel boxM g (pos i))
        (cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) maxNeighbors i := by
  rcases hcfg with ⟨hbox, hrc, hrSkin, hdelta0, hdelta_le, hmin, hgx, hgy, hgz⟩
  have hrListPos : 0 < cfg.rList := by unfold VerletConfig.rList; linarith
  have hdelta_le_rList : cfg.deltaRound ≤ cfg.rList := by
    unfold VerletConfig.rList; linarith
  have hgx' : cfg.rList + cfg.deltaRound ≤ Model.toReal boxM.lx / g.nx := by
    unfold VerletConfig.rList; exact hgx
  have hgy' : cfg.rList + cfg.deltaRound ≤ Model.toReal boxM.ly / g.ny := by
    unfold VerletConfig.rList; exact hgy
  have hgz' : cfg.rList + cfg.deltaRound ≤ Model.toReal boxM.lz / g.nz := by
    unfold VerletConfig.rList; exact hgz
  have hcell3d : cellDeltaRound3D (toRealBox boxM) g X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ≤ cfg.deltaRound := by
    have : cellDeltaRound3D (toRealBox boxM) g X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ≤
        certifiedDeltaRound (toRealBox boxM) g cfg.rList X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) useDiv := by
      unfold certifiedDeltaRound; exact le_max_left _ _
    exact this.trans hcert
  have haxis_le : ∀ L : ℝ, ∀ M : ℕ, 0 < L → 3 ≤ M →
      cellAxisDeltaRound L M X_max (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ≤
        cellDeltaRound3D (toRealBox boxM) g X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) →
      cfg.rList + cfg.deltaRound ≤ L / M →
      cellAxisDeltaRound L M X_max (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < L / M := by
    intro L M _ _ ha hLM
    have h1 : cellAxisDeltaRound L M X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ≤ cfg.deltaRound :=
      ha.trans hcell3d
    linarith
  have hcx_lt : cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < Model.toReal boxM.lx / g.nx := by
    refine haxis_le _ g.nx hbox.1 hmin.1 ?_ hgx'
    unfold cellDeltaRound3D toRealBox
    have hm0 : 0 ≤ max (cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
        (max (cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
          (cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))) :=
      (cellAxisDeltaRound_nonneg hbox.1.le hX (Model.unitRoundoffAt_pos fmt).le
        (Model.underflowErrorAt_pos fmt).le).trans (le_max_left _ _)
    nlinarith [le_max_left (cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
      (max (cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
        (cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt)))]
  have hcy_lt : cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < Model.toReal boxM.ly / g.ny := by
    refine haxis_le _ g.ny hbox.2.1 hmin.2.1 ?_ hgy'
    unfold cellDeltaRound3D toRealBox
    have hm0 : 0 ≤ max (cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
        (max (cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
          (cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))) :=
      (cellAxisDeltaRound_nonneg hbox.1.le hX (Model.unitRoundoffAt_pos fmt).le
        (Model.underflowErrorAt_pos fmt).le).trans (le_max_left _ _)
    have hle : cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ≤
        max (cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
        (max (cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
          (cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))) :=
      (le_max_left _ _).trans (le_max_right _ _)
    nlinarith
  have hcz_lt : cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
      (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) < Model.toReal boxM.lz / g.nz := by
    refine haxis_le _ g.nz hbox.2.2 hmin.2.2 ?_ hgz'
    unfold cellDeltaRound3D toRealBox
    have hm0 : 0 ≤ max (cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
        (max (cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
          (cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))) :=
      (cellAxisDeltaRound_nonneg hbox.1.le hX (Model.unitRoundoffAt_pos fmt).le
        (Model.underflowErrorAt_pos fmt).le).trans (le_max_left _ _)
    have hle : cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
        (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt) ≤
        max (cellAxisDeltaRound (Model.toReal boxM.lx) g.nx X_max
          (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
        (max (cellAxisDeltaRound (Model.toReal boxM.ly) g.ny X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))
          (cellAxisDeltaRound (Model.toReal boxM.lz) g.nz X_max
            (Model.unitRoundoffAt fmt) (Model.underflowErrorAt fmt))) :=
      (le_max_right _ _).trans (le_max_right _ _)
    nlinarith
  have hcellBound := cellOfModel_perturbBound hfmt hrange boxM g pos hbox hmin hX hcell3d
    hcx_lt hcy_lt hcz_lt hpos hcellFin
  have hcutBound := cutoffScreenModel_bound hfmt hrange boxM invBoxM g useDiv rList2M pos
    hbox hmin hrListPos hX hdelta0 hdelta_le_rList hgx' hgy' hgz' hcert hBoxFin hinvBox hrList2
    hpos hcutFin
  exact verletBuild_complete (toRealBox boxM) g cfg (fun i => toRealVec (pos i))
    (fun i => cellOfModel boxM g (pos i))
    (cutoffAcceptPtx boxM invBoxM useDiv rList2M pos) maxNeighbors
    ⟨hbox, hrc, hrSkin, hdelta0, hdelta_le, hmin, hgx, hgy, hgz⟩
    hcellBound hcutBound hovf

/-- **M2-07**: `binary32` specialization (`useDiv = false`, `u = 2^-24`, `η = 2^-150`). -/
theorem verletBuildFP_complete_binary32
    {N : ℕ}
    (boxM invBoxM : PBC.Box (Model FloatFormat.binary32)) (g : CellList.CellGrid)
    (cfg : VerletConfig ℝ) (rList2M : Model FloatFormat.binary32)
    (pos : Fin N → Vec3 (Model FloatFormat.binary32))
    {X_max : ℝ} (maxNeighbors : ℕ)
    (hcfg : cfg.valid (toRealBox boxM) g) (hX : 0 ≤ X_max)
    (hcert : certifiedDeltaRound (toRealBox boxM) g cfg.rList X_max
      ((2 : ℝ) ^ (-24 : ℤ)) ((2 : ℝ) ^ (-150 : ℤ)) false ≤ cfg.deltaRound)
    (hBoxFin : Model.isFinite boxM.lx = true ∧ Model.isFinite boxM.ly = true ∧
      Model.isFinite boxM.lz = true)
    (hinvBox :
      (Model.isFinite invBoxM.lx = true ∧
        MixedError (Model.toReal invBoxM.lx) (1 / Model.toReal boxM.lx)
          (2 * (2 : ℝ) ^ (-24 : ℤ)) (2 * (2 : ℝ) ^ (-150 : ℤ))) ∧
      (Model.isFinite invBoxM.ly = true ∧
        MixedError (Model.toReal invBoxM.ly) (1 / Model.toReal boxM.ly)
          (2 * (2 : ℝ) ^ (-24 : ℤ)) (2 * (2 : ℝ) ^ (-150 : ℤ))) ∧
      (Model.isFinite invBoxM.lz = true ∧
        MixedError (Model.toReal invBoxM.lz) (1 / Model.toReal boxM.lz)
          (2 * (2 : ℝ) ^ (-24 : ℤ)) (2 * (2 : ℝ) ^ (-150 : ℤ))))
    (hrList2 : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (cfg.rList ^ 2)
        (4 * (2 : ℝ) ^ (-24 : ℤ)) (2 * (2 : ℝ) ^ (-150 : ℤ)))
    (hpos : ∀ i : Fin N,
      |Model.toReal (pos i).x| ≤ X_max ∧
      |Model.toReal (pos i).y| ≤ X_max ∧
      |Model.toReal (pos i).z| ≤ X_max)
    (hcellFin : ∀ i : Fin N,
      let px := (pos i).x; let py := (pos i).y; let pz := (pos i).z
      Model.isFinite (Model.div px boxM.lx) = true ∧
      Model.isFinite (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down)) = true ∧
      Model.isFinite (Model.sub px (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lx px) (g.nx : Model FloatFormat.binary32)) boxM.lx) = true ∧
      Model.isFinite (Model.div py boxM.ly) = true ∧
      Model.isFinite (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down)) = true ∧
      Model.isFinite (Model.sub py (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.ly py) (g.ny : Model FloatFormat.binary32)) boxM.ly) = true ∧
      Model.isFinite (Model.div pz boxM.lz) = true ∧
      Model.isFinite (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down)) = true ∧
      Model.isFinite (Model.sub pz (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lz pz) (g.nz : Model FloatFormat.binary32)) boxM.lz) = true)
    (hcutFin : ∀ i j : Fin N, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤ cfg.rList - cfg.deltaRound →
      let dRaw : Vec3 (Model FloatFormat.binary32) :=
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
      let qx := Model.mul dRaw.x invBoxM.lx
      let qy := Model.mul dRaw.y invBoxM.ly
      let qz := Model.mul dRaw.z invBoxM.lz
      let d := minImageVecModel boxM invBoxM false dRaw
      Model.isFinite dRaw.x = true ∧ Model.isFinite qx = true ∧ Model.isFinite d.x = true ∧
      Model.isFinite dRaw.y = true ∧ Model.isFinite qy = true ∧ Model.isFinite d.y = true ∧
      Model.isFinite dRaw.z = true ∧ Model.isFinite qz = true ∧ Model.isFinite d.z = true ∧
      Model.isFinite (dotPtxModel d) = true)
    (hovf : verletOverflowCount g (fun i => cellOfModel boxM g (pos i))
      (cutoffAcceptPtx boxM invBoxM false rList2M pos) maxNeighbors = 0) :
    ∀ i j, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      j ∈ verletStoredNeighbors g (fun i => cellOfModel boxM g (pos i))
        (cutoffAcceptPtx boxM invBoxM false rList2M pos) maxNeighbors i := by
  have hcert' : certifiedDeltaRound (toRealBox boxM) g cfg.rList X_max
      (Model.unitRoundoffAt FloatFormat.binary32) (Model.underflowErrorAt FloatFormat.binary32)
      false ≤ cfg.deltaRound := by
    rw [unitRoundoff_binary32, underflowError_binary32]
    exact hcert
  have hinvBox' : false = false →
      (Model.isFinite invBoxM.lx = true ∧
        MixedError (Model.toReal invBoxM.lx) (1 / Model.toReal boxM.lx)
          (2 * Model.unitRoundoffAt FloatFormat.binary32)
          (2 * Model.underflowErrorAt FloatFormat.binary32)) ∧
      (Model.isFinite invBoxM.ly = true ∧
        MixedError (Model.toReal invBoxM.ly) (1 / Model.toReal boxM.ly)
          (2 * Model.unitRoundoffAt FloatFormat.binary32)
          (2 * Model.underflowErrorAt FloatFormat.binary32)) ∧
      (Model.isFinite invBoxM.lz = true ∧
        MixedError (Model.toReal invBoxM.lz) (1 / Model.toReal boxM.lz)
          (2 * Model.unitRoundoffAt FloatFormat.binary32)
          (2 * Model.underflowErrorAt FloatFormat.binary32)) := by
    intro _
    rw [unitRoundoff_binary32, underflowError_binary32]
    exact hinvBox
  have hrList2' : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (cfg.rList ^ 2)
        (4 * Model.unitRoundoffAt FloatFormat.binary32)
        (2 * Model.underflowErrorAt FloatFormat.binary32) := by
    rw [unitRoundoff_binary32, underflowError_binary32]
    exact hrList2
  exact verletBuildFP_complete FloatFormat.isIEEE_binary32 (by decide)
    boxM invBoxM g false cfg rList2M pos maxNeighbors hcfg hX hcert' hBoxFin hinvBox' hrList2'
    hpos hcellFin (fun i j hij hd => by simpa using hcutFin i j hij hd) hovf

/-- **M2-08**: `binary64` specialization (`useDiv = true`, `u = 2^-53`, `η = 2^-1075`). -/
theorem verletBuildFP_complete_binary64
    {N : ℕ}
    (boxM invBoxM : PBC.Box (Model FloatFormat.binary64)) (g : CellList.CellGrid)
    (cfg : VerletConfig ℝ) (rList2M : Model FloatFormat.binary64)
    (pos : Fin N → Vec3 (Model FloatFormat.binary64))
    {X_max : ℝ} (maxNeighbors : ℕ)
    (hcfg : cfg.valid (toRealBox boxM) g) (hX : 0 ≤ X_max)
    (hcert : certifiedDeltaRound (toRealBox boxM) g cfg.rList X_max
      ((2 : ℝ) ^ (-53 : ℤ)) ((2 : ℝ) ^ (-1075 : ℤ)) true ≤ cfg.deltaRound)
    (hBoxFin : Model.isFinite boxM.lx = true ∧ Model.isFinite boxM.ly = true ∧
      Model.isFinite boxM.lz = true)
    (hrList2 : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (cfg.rList ^ 2)
        (4 * (2 : ℝ) ^ (-53 : ℤ)) (2 * (2 : ℝ) ^ (-1075 : ℤ)))
    (hpos : ∀ i : Fin N,
      |Model.toReal (pos i).x| ≤ X_max ∧
      |Model.toReal (pos i).y| ≤ X_max ∧
      |Model.toReal (pos i).z| ≤ X_max)
    (hcellFin : ∀ i : Fin N,
      let px := (pos i).x; let py := (pos i).y; let pz := (pos i).z
      Model.isFinite (Model.div px boxM.lx) = true ∧
      Model.isFinite (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down)) = true ∧
      Model.isFinite (Model.sub px (Model.mul boxM.lx (Model.roundToIntegral (Model.div px boxM.lx) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lx px) (g.nx : Model FloatFormat.binary64)) boxM.lx) = true ∧
      Model.isFinite (Model.div py boxM.ly) = true ∧
      Model.isFinite (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down)) = true ∧
      Model.isFinite (Model.sub py (Model.mul boxM.ly (Model.roundToIntegral (Model.div py boxM.ly) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.ly py) (g.ny : Model FloatFormat.binary64)) boxM.ly) = true ∧
      Model.isFinite (Model.div pz boxM.lz) = true ∧
      Model.isFinite (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down)) = true ∧
      Model.isFinite (Model.sub pz (Model.mul boxM.lz (Model.roundToIntegral (Model.div pz boxM.lz) .down))) = true ∧
      Model.isFinite (Model.div (Model.mul (wrap1dModel boxM.lz pz) (g.nz : Model FloatFormat.binary64)) boxM.lz) = true)
    (hcutFin : ∀ i j : Fin N, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤ cfg.rList - cfg.deltaRound →
      let dRaw : Vec3 (Model FloatFormat.binary64) :=
        ⟨Model.sub (pos j).x (pos i).x, Model.sub (pos j).y (pos i).y, Model.sub (pos j).z (pos i).z⟩
      let qx := Model.div dRaw.x boxM.lx
      let qy := Model.div dRaw.y boxM.ly
      let qz := Model.div dRaw.z boxM.lz
      let d := minImageVecModel boxM invBoxM true dRaw
      Model.isFinite dRaw.x = true ∧ Model.isFinite qx = true ∧ Model.isFinite d.x = true ∧
      Model.isFinite dRaw.y = true ∧ Model.isFinite qy = true ∧ Model.isFinite d.y = true ∧
      Model.isFinite dRaw.z = true ∧ Model.isFinite qz = true ∧ Model.isFinite d.z = true ∧
      Model.isFinite (dotPtxModel d) = true)
    (hovf : verletOverflowCount g (fun i => cellOfModel boxM g (pos i))
      (cutoffAcceptPtx boxM invBoxM true rList2M pos) maxNeighbors = 0) :
    ∀ i j, i ≠ j →
      ‖PBC.minImage (toRealBox boxM) (toRealVec (pos i)) (toRealVec (pos j))‖ ≤
        cfg.rList - cfg.deltaRound →
      j ∈ verletStoredNeighbors g (fun i => cellOfModel boxM g (pos i))
        (cutoffAcceptPtx boxM invBoxM true rList2M pos) maxNeighbors i := by
  have hcert' : certifiedDeltaRound (toRealBox boxM) g cfg.rList X_max
      (Model.unitRoundoffAt FloatFormat.binary64) (Model.underflowErrorAt FloatFormat.binary64)
      true ≤ cfg.deltaRound := by
    rw [unitRoundoff_binary64, underflowError_binary64]
    exact hcert
  have hrList2' : Model.isFinite rList2M = true ∧
      MixedError (Model.toReal rList2M) (cfg.rList ^ 2)
        (4 * Model.unitRoundoffAt FloatFormat.binary64)
        (2 * Model.underflowErrorAt FloatFormat.binary64) := by
    rw [unitRoundoff_binary64, underflowError_binary64]
    exact hrList2
  exact verletBuildFP_complete FloatFormat.isIEEE_binary64 (by decide)
    boxM invBoxM g true cfg rList2M pos maxNeighbors hcfg hX hcert' hBoxFin
    (fun h => by cases h) hrList2' hpos hcellFin
    (fun i j hij hd => by simpa using hcutFin i j hij hd) hovf

end AtomsLean.NeighborList

end
