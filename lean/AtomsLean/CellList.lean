module

public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.LennardJones
public import Mathlib.Data.Finset.Prod
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean.CellList

/-- 3D periodic cell-list grid dimensions `(nx, ny, nz)`. -/
structure CellGrid where
  nx : ℕ
  ny : ℕ
  nz : ℕ
  deriving Repr, BEq, DecidableEq

/-- Minimum 3 cells per axis ensures all 27 periodic neighbor offsets map to distinct cells. -/
def CellGrid.minCells (g : CellGrid) : Prop :=
  3 ≤ g.nx ∧ 3 ≤ g.ny ∧ 3 ≤ g.nz

/-- Grid validity: positive box, positive cutoff, `≥ 3` cells per axis, and cell width `L_k / M_k ≥ rc`. -/
def CellGrid.valid (g : CellGrid) (box : PBC.Box ℝ) (rc : ℝ) : Prop :=
  box.pos ∧ 0 < rc ∧ g.minCells ∧
    rc ≤ box.lx / g.nx ∧ rc ≤ box.ly / g.ny ∧ rc ≤ box.lz / g.nz

abbrev CellIdx := ℕ × ℕ × ℕ

noncomputable def cell1D (M : ℕ) (L x : ℝ) : ℕ :=
  Int.toNat ⌊PBC.wrapPos1D L x / (L / M)⌋

noncomputable def cellOf (box : PBC.Box ℝ) (g : CellGrid) (r : Vec3 ℝ) : CellIdx :=
  (cell1D g.nx box.lx r.x, cell1D g.ny box.ly r.y, cell1D g.nz box.lz r.z)

def neighbor1D (M c : ℕ) (d : ℤ) : ℕ :=
  Int.toNat (((c : ℤ) + d) % (M : ℤ))

def neighborCell (g : CellGrid) (c : CellIdx) (d : ℤ × ℤ × ℤ) : CellIdx :=
  (neighbor1D g.nx c.1 d.1, neighbor1D g.ny c.2.1 d.2.1, neighbor1D g.nz c.2.2 d.2.2)

def offsets1D : Finset ℤ := {-1, 0, 1}

def offsets3D : Finset (ℤ × ℤ × ℤ) :=
  offsets1D ×ˢ offsets1D ×ˢ offsets1D

def allCells (g : CellGrid) : Finset CellIdx :=
  Finset.range g.nx ×ˢ Finset.range g.ny ×ˢ Finset.range g.nz

noncomputable def atomsInCell {N : ℕ} (box : PBC.Box ℝ) (g : CellGrid)
    (r : Fin N → Vec3 ℝ) (c : CellIdx) : Finset (Fin N) :=
  Finset.univ.filter fun i => cellOf box g (r i) = c

noncomputable def cellPairBucket {N : ℕ} (box : PBC.Box ℝ) (g : CellGrid) (rc : ℝ)
    (r : Fin N → Vec3 ℝ) (c : CellIdx) (d : ℤ × ℤ × ℤ) : Finset (Fin N × Fin N) :=
  (atomsInCell box g r c ×ˢ atomsInCell box g r (neighborCell g c d)).filter fun ij =>
    ij.1 < ij.2 ∧ Vec3.normSq (PBC.minImage box (r ij.1) (r ij.2)) ≤ rc * rc

noncomputable def cellListPairs {N : ℕ} (box : PBC.Box ℝ) (g : CellGrid) (rc : ℝ)
    (r : Fin N → Vec3 ℝ) : Finset (Fin N × Fin N) :=
  (allCells g).biUnion fun c =>
    offsets3D.biUnion fun d =>
      cellPairBucket box g rc r c d

noncomputable def allCutoffPairs {N : ℕ} (box : PBC.Box ℝ) (rc : ℝ)
    (r : Fin N → Vec3 ℝ) : Finset (Fin N × Fin N) :=
  (Finset.univ ×ˢ Finset.univ).filter fun ij =>
    ij.1 < ij.2 ∧ Vec3.normSq (PBC.minImage box (r ij.1) (r ij.2)) ≤ rc * rc

noncomputable def cellListLJEnergy {N : ℕ} (box : PBC.Box ℝ) (g : CellGrid)
    (p : LennardJones.LJParams ℝ) (shifted : Bool := false) (r : Fin N → Vec3 ℝ) : ℝ :=
  ∑ c ∈ allCells g, ∑ d ∈ offsets3D, ∑ ij ∈ cellPairBucket box g p.rc r c d,
    LennardJones.ljEnergyPairPBC p shifted box (r ij.1) (r ij.2)

/-! ### Executable `Float` Cell-List Evaluator -/

/-- Construct a `CellGrid` from a periodic `Box Float` and cutoff `rc`, enforcing `3 ≤ nx, ny, nz` and `L_k / M_k ≥ rc`. -/
def CellGrid.fromBoxFloat (box : PBC.Box Float) (rc : Float) : Option CellGrid :=
  if !(box.lx.isFinite && box.ly.isFinite && box.lz.isFinite && rc.isFinite) then
    none
  else if box.lx <= 0.0 || box.ly <= 0.0 || box.lz <= 0.0 || rc <= 0.0 then
    none
  else
    let nxF := Float.floor (box.lx / rc)
    let nyF := Float.floor (box.ly / rc)
    let nzF := Float.floor (box.lz / rc)
    if !(nxF >= 3.0 && nyF >= 3.0 && nzF >= 3.0) then
      none
    else
      let cap : Nat := 64
      let toDim (l nf : Float) : Nat :=
        let m0 := if nf >= 64.0 then cap else nf.toUInt64.toNat
        if m0 > 3 && l / m0.toFloat < rc then m0 - 1 else m0
      let nx := toDim box.lx nxF
      let ny := toDim box.ly nyF
      let nz := toDim box.lz nzF
      if nx < 3 || ny < 3 || nz < 3 then none else some ⟨nx, ny, nz⟩

/-- Map coordinate `x` into cell index `[0, m - 1]`, clamping boundary rounding (`u * m / l` rounding up to `m`). -/
def cell1DFloat (m : Nat) (l x : Float) : Nat :=
  if m == 0 || l <= 0.0 then
    0
  else
    let u := PBC.wrapPos1DFloat l x
    let idxF := Float.floor (u * m.toFloat / l)
    if idxF <= 0.0 then
      0
    else if idxF >= m.toFloat then
      m - 1
    else
      let idx := idxF.toUInt64.toNat
      if idx >= m then m - 1 else idx

def neighbor1DFloat (m c : Nat) (d : Int) : Nat :=
  if m == 0 then
    0
  else
    let mInt : Int := (m : Int)
    let sum : Int := (c : Int) + d
    (((sum % mInt) + mInt) % mInt).toNat

def cellListPairsFloat (positions : Array (Vec3 Float)) (box : PBC.Box Float) (g : CellGrid) :
    Array (Nat × Nat) := Id.run do
  if g.nx < 3 || g.ny < 3 || g.nz < 3 then
    return #[]
  let n := positions.size
  let totalCells := g.nx * g.ny * g.nz
  let linIdx (cx cy cz : Nat) : Nat := (cx * g.ny + cy) * g.nz + cz
  let mut atomCells : Array (Nat × Nat × Nat) := Array.mkEmpty n
  let mut buckets : Array (Array Nat) := Array.replicate totalCells #[]
  for i in [:n] do
    let ri := positions[i]!
    let cx := cell1DFloat g.nx box.lx ri.x
    let cy := cell1DFloat g.ny box.ly ri.y
    let cz := cell1DFloat g.nz box.lz ri.z
    atomCells := atomCells.push (cx, cy, cz)
    buckets := buckets.modify (linIdx cx cy cz) (·.push i)
  let offs : Array Int := #[-1, 0, 1]
  let mut pairs : Array (Nat × Nat) := #[]
  for i in [:n] do
    let (cx, cy, cz) := atomCells[i]!
    for dx in offs do
      let ncx := neighbor1DFloat g.nx cx dx
      for dy in offs do
        let ncy := neighbor1DFloat g.ny cy dy
        for dz in offs do
          let ncz := neighbor1DFloat g.nz cz dz
          for j in buckets[linIdx ncx ncy ncz]! do
            if i < j then
              pairs := pairs.push (i, j)
  return pairs

def cellListLJEvalFloat (positions : Array (Vec3 Float)) (box : PBC.Box Float) (g : CellGrid)
    (p : LennardJones.LJParams Float) (shifted : Bool) : Float × Float × Array (Vec3 Float) :=
  LennardJones.ljEvalPairsFloat positions (some box) p shifted (cellListPairsFloat positions box g)

/-! ### Exact `ℝ` Proofs (M1-09, M1-10) -/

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

private theorem cell1D_lt {M : ℕ} (hM : 0 < M) {L : ℝ} (hL : 0 < L) (x : ℝ) :
    cell1D M L x < M := by
  unfold cell1D
  have ⟨h0, hlt⟩ := cell1D_bounds hM hL x
  omega

private theorem cellOf_mem_allCells {box : PBC.Box ℝ} {g : CellGrid} {rc : ℝ}
    (hg : g.valid box rc) (r : Vec3 ℝ) : cellOf box g r ∈ allCells g := by
  rcases hg with ⟨hpos, _, hmin, _, _, _⟩
  unfold CellGrid.minCells at hmin
  have hnx : 0 < g.nx := by omega
  have hny : 0 < g.ny := by omega
  have hnz : 0 < g.nz := by omega
  simp only [allCells, cellOf, Finset.mem_product, Finset.mem_range]
  exact ⟨cell1D_lt hnx hpos.1 r.x, cell1D_lt hny hpos.2.1 r.y, cell1D_lt hnz hpos.2.2 r.z⟩

private theorem coe_cell1D_eq_emod {M : ℕ} (hM : 0 < M) {L : ℝ} (hL : 0 < L) (x : ℝ) :
    (cell1D M L x : ℤ) = ⌊x / (L / (M : ℝ))⌋ % (M : ℤ) := by
  have ⟨h0, hlt⟩ := cell1D_bounds hM hL x
  have hcast : (cell1D M L x : ℤ) = ⌊PBC.wrapPos1D L x / (L / (M : ℝ))⌋ := by
    unfold cell1D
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
    ∃ d ∈ offsets1D, cell1D M L xj = neighbor1D M (cell1D M L xi) d := by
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
  have hd_mem : d ∈ offsets1D := by
    simp only [offsets1D, Finset.mem_insert, Finset.mem_singleton]
    omega
  refine ⟨d, hd_mem, ?_⟩
  have hmod : (cell1D M L xj : ℤ) = ((cell1D M L xi : ℤ) + d) % (M : ℤ) := by
    rw [coe_cell1D_eq_emod hM hL xj, coe_cell1D_eq_emod hM hL xi, hfloor]
    have hfl : ⌊xi / (L / (M : ℝ)) + dx / (L / (M : ℝ))⌋ + (M : ℤ) * k =
        (⌊xi / (L / (M : ℝ))⌋ + d) + (M : ℤ) * k := by
      dsimp [d]
      ring
    rw [hfl, Int.add_mul_emod_self_left]
    symm
    exact Int.emod_add_emod _ _ _
  unfold neighbor1D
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
    (hd₁ : d₁ ∈ offsets1D) (hd₂ : d₂ ∈ offsets1D)
    (heq : neighbor1D M c d₁ = neighbor1D M c d₂) : d₁ = d₂ := by
  have hMpos : (0 : ℤ) < (M : ℤ) := by omega
  have h1 : 0 ≤ ((c : ℤ) + d₁) % (M : ℤ) := Int.emod_nonneg _ (ne_of_gt hMpos)
  have h2 : 0 ≤ ((c : ℤ) + d₂) % (M : ℤ) := Int.emod_nonneg _ (ne_of_gt hMpos)
  unfold neighbor1D at heq
  have heqZ : ((c : ℤ) + d₁) % (M : ℤ) = ((c : ℤ) + d₂) % (M : ℤ) := by omega
  have hdvd : (M : ℤ) ∣ (d₁ - d₂) := by
    have hsub : (((c : ℤ) + d₁) - ((c : ℤ) + d₂)) % (M : ℤ) = 0 := by
      rw [Int.sub_emod, heqZ, sub_self, Int.zero_emod]
    have hdiff : ((c : ℤ) + d₁) - ((c : ℤ) + d₂) = d₁ - d₂ := by ring
    rw [hdiff] at hsub
    exact Int.dvd_of_emod_eq_zero hsub
  simp only [offsets1D, Finset.mem_insert, Finset.mem_singleton] at hd₁ hd₂
  rcases hd₁ with rfl | rfl | rfl <;> rcases hd₂ with rfl | rfl | rfl <;> try rfl
  all_goals
    rcases hdvd with ⟨q, hq⟩
    have hM3 : (3 : ℤ) ≤ (M : ℤ) := by omega
    rcases le_or_gt q 0 with hq0 | hq0
    · rcases eq_or_lt_of_le hq0 with rfl | hqn <;> nlinarith
    · nlinarith

private theorem neighborCell_inj {g : CellGrid} (hmin : g.minCells) (c : CellIdx)
    {d₁ d₂ : ℤ × ℤ × ℤ} (hd₁ : d₁ ∈ offsets3D) (hd₂ : d₂ ∈ offsets3D)
    (heq : neighborCell g c d₁ = neighborCell g c d₂) : d₁ = d₂ := by
  simp only [offsets3D, Finset.mem_product] at hd₁ hd₂
  unfold neighborCell at heq
  have hx := Prod.ext_iff.mp heq
  have hyz := Prod.ext_iff.mp hx.2
  have hx' := neighbor1D_inj hmin.1 hd₁.1 hd₂.1 hx.1
  have hy' := neighbor1D_inj hmin.2.1 hd₁.2.1 hd₂.2.1 hyz.1
  have hz' := neighbor1D_inj hmin.2.2 hd₁.2.2 hd₂.2.2 hyz.2
  ext <;> simp [hx', hy', hz']

/-- **M1-09**: The 27-neighbor periodic cell list enumerates the exact same pairs within cutoff `rc` as brute-force `allCutoffPairs`. -/
theorem cellList_pairs_eq_allPairs {N : ℕ} (box : PBC.Box ℝ) (g : CellGrid) (rc : ℝ)
    (hg : g.valid box rc) (r : Fin N → Vec3 ℝ) :
    cellListPairs box g rc r = allCutoffPairs box rc r := by
  ext ⟨i, j⟩
  simp only [cellListPairs, allCutoffPairs, cellPairBucket, atomsInCell,
    Finset.mem_biUnion, Finset.mem_filter, Finset.mem_product, Finset.mem_univ, true_and]
  constructor
  · rintro ⟨c, _, d, _, ⟨⟨hi, hj⟩, hij, hnorm⟩⟩
    exact ⟨hij, hnorm⟩
  · rintro ⟨hij, hnorm⟩
    have hpos := hg.1
    have hrc_pos := hg.2.1
    have hmin := hg.2.2.1
    unfold CellGrid.minCells at hmin
    have hrx := hg.2.2.2.1
    have hry := hg.2.2.2.2.1
    have hrz := hg.2.2.2.2.2
    have hcomp := minImage_comp_le (le_of_lt hrc_pos) hnorm
    have hdx_def : (PBC.minImage box (r i) (r j)).x = PBC.minImage1D box.lx (r j - r i).x := rfl
    have hdy_def : (PBC.minImage box (r i) (r j)).y = PBC.minImage1D box.ly (r j - r i).y := rfl
    have hdz_def : (PBC.minImage box (r i) (r j)).z = PBC.minImage1D box.lz (r j - r i).z := rfl
    have ⟨dx, hdx_mem, hdx_eq⟩ := minImage1D_cell_offset (by omega : 0 < g.nx) hpos.1 hrx
      (r i).x (r j).x (by simpa [hdx_def] using hcomp.1)
    have ⟨dy, hdy_mem, hdy_eq⟩ := minImage1D_cell_offset (by omega : 0 < g.ny) hpos.2.1 hry
      (r i).y (r j).y (by simpa [hdy_def] using hcomp.2.1)
    have ⟨dz, hdz_mem, hdz_eq⟩ := minImage1D_cell_offset (by omega : 0 < g.nz) hpos.2.2 hrz
      (r i).z (r j).z (by simpa [hdz_def] using hcomp.2.2)
    refine ⟨cellOf box g (r i), cellOf_mem_allCells hg (r i), (dx, dy, dz), ?_, ⟨⟨rfl, ?_⟩, hij, hnorm⟩⟩
    · simp only [offsets3D, Finset.mem_product]
      exact ⟨hdx_mem, hdy_mem, hdz_mem⟩
    · unfold cellOf neighborCell
      exact Prod.ext hdx_eq (Prod.ext hdy_eq hdz_eq)

private theorem cellPairBucket_disjoint {N : ℕ} (box : PBC.Box ℝ) (g : CellGrid) (rc : ℝ)
    (hg : g.valid box rc) (r : Fin N → Vec3 ℝ) :
    Set.PairwiseDisjoint (↑(allCells g ×ˢ offsets3D) : Set (CellIdx × (ℤ × ℤ × ℤ)))
      (fun cd => cellPairBucket box g rc r cd.1 cd.2) := by
  intro ⟨c₁, d₁⟩ h₁ ⟨c₂, d₂⟩ h₂ hne
  dsimp only [Function.onFun]
  rw [Finset.disjoint_left]
  intro ⟨i, j⟩ hij₁ hij₂
  simp only [cellPairBucket, Finset.mem_filter, Finset.mem_product, atomsInCell,
    Finset.mem_univ, true_and] at hij₁ hij₂
  have hc : c₁ = c₂ := hij₁.1.1.symm.trans hij₂.1.1
  subst hc
  have hn : neighborCell g c₁ d₁ = neighborCell g c₁ d₂ := hij₁.1.2.symm.trans hij₂.1.2
  simp only [Finset.mem_coe, Finset.mem_product] at h₁ h₂
  have hd : d₁ = d₂ := neighborCell_inj hg.2.2.1 c₁ h₁.2 h₂.2 hn
  subst hd
  exact hne rfl

/-- **M1-10**: Cell-list periodic LJ energy equals `O(N²)` brute-force `naivePBCLJEnergy`. -/
theorem cellList_energy_eq_naive {N : ℕ} (box : PBC.Box ℝ) (g : CellGrid)
    (p : LennardJones.LJParams ℝ) (shifted : Bool) (hg : g.valid box p.rc) (r : Fin N → Vec3 ℝ) :
    cellListLJEnergy box g p shifted r = LennardJones.naivePBCLJEnergy box p shifted r := by
  let f : Fin N × Fin N → ℝ := fun ij => LennardJones.ljEnergyPairPBC p shifted box (r ij.1) (r ij.2)
  have hcell : cellListLJEnergy box g p shifted r = ∑ ij ∈ cellListPairs box g p.rc r, f ij := by
    unfold cellListLJEnergy cellListPairs
    rw [← Finset.sum_product']
    have hbi : (allCells g).biUnion (fun c => offsets3D.biUnion (fun d => cellPairBucket box g p.rc r c d)) =
        (allCells g ×ˢ offsets3D).biUnion (fun cd => cellPairBucket box g p.rc r cd.1 cd.2) := by
      ext ij
      simp
    rw [hbi, Finset.sum_biUnion (cellPairBucket_disjoint box g p.rc hg r)]
  rw [hcell, cellList_pairs_eq_allPairs box g p.rc hg r]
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
  rw [hnaive]
  refine Finset.sum_subset ?_ ?_
  · intro ij hij
    simp only [allCutoffPairs, Finset.mem_filter, Finset.mem_product, Finset.mem_univ,
      true_and] at hij ⊢
    exact hij.1
  · intro ij hij hnot
    simp only [Finset.mem_filter, Finset.mem_product, Finset.mem_univ, true_and,
      allCutoffPairs, not_and] at hij hnot
    have hgt : ¬ Vec3.normSq (PBC.minImage box (r ij.1) (r ij.2)) ≤ p.rc * p.rc := hnot hij
    dsimp [f]
    unfold LennardJones.ljEnergyPairPBC LennardJones.ljEnergyDispCutoff
    exact ite_eq_right (fun h => absurd h hgt)

end AtomsLean.CellList

end
