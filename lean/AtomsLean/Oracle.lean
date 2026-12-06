module

public import Lean.Data.Json
public import AtomsLean.Vec3
public import AtomsLean.PBC
public import AtomsLean.LennardJones
public import AtomsLean.Verlet
public import AtomsLean.CellList
public import AtomsLean.NeighborList
public import AtomsLean.LJFloatError
public import AtomsLean.CertifiedBounds
public import AtomsLean.ForceField.Bonds
public import AtomsLean.ForceField.Angles
public import AtomsLean.ForceField.Dihedrals
public import AtomsLean.ForceField.Coulomb
public import AtomsLean.ForceField.Ewald
public import AtomsLean.ForceField.EwaldBounds
public import AtomsLean.ForceField.SPME
public import AtomsLean.ForceField.Symmetry

@[expose] public section

namespace AtomsLean.Oracle

def oracleVersion : String := "0.1.0"

/-! ### Full-Precision IEEE-754 Binary64 JSON Serialization -/

def bitLen : Nat → Nat
  | 0 => 0
  | n + 1 => 1 + bitLen ((n + 1) / 2)

def divPow2RoundEven (num shift : Nat) : Nat :=
  if shift == 0 then
    num
  else
    let q := num >>> shift
    let remMask : Nat := (1 <<< shift) - 1
    let rem := num &&& remMask
    let half := 1 <<< (shift - 1)
    if rem > half then
      q + 1
    else if rem < half then
      q
    else if (q &&& 1) == 1 then
      q + 1
    else
      q

def trimTrailingZeros (m : Nat) : Nat → Nat × Nat
  | 0 => (m, 0)
  | e + 1 =>
    if m == 0 then
      (0, 0)
    else if m % 10 == 0 then
      trimTrailingZeros (m / 10) e
    else
      (m, e + 1)

/-- Serialize an IEEE-754 binary64 `Float` to `Lean.JsonNumber` using `Float.toBits` with ≥ 19-20 significant digits (round-half-to-even), preserving bit-exact binary64 round-trip. -/
def floatToJsonNumber (x : Float) : Except String Lean.JsonNumber := do
  if !x.isFinite then
    throw "non-finite float cannot be serialized to JSON"
  let bits : UInt64 := x.toBits
  let sign : Bool := (bits >>> 63) != 0
  let expBits : Nat := ((bits >>> 52) &&& 0x7ff).toNat
  let fracBits : Nat := (bits &&& 0xfffffffffffff).toNat
  if expBits == 0 && fracBits == 0 then
    return Lean.JsonNumber.mk 0 0
  let (sig, exp2) : Nat × Int :=
    if expBits == 0 then
      (fracBits, -1074)
    else
      ((1 <<< 52) + fracBits, (expBits : Int) - 1075)
  if exp2 >= 0 then
    let mag := sig <<< exp2.toNat
    let mant : Int := if sign then -(mag : Int) else (mag : Int)
    return Lean.JsonNumber.mk mant 0
  else
    let negExp : Nat := (-exp2).toNat
    let (rawMag, rawExp10) : Nat × Nat :=
      if negExp <= 20 then
        (sig * (5 ^ negExp), negExp)
      else
        let log2Floor : Int := ((bitLen sig - 1 : Nat) : Int)
        let totalLog2 : Int := exp2 + log2Floor
        let log10Est : Int := (totalLog2 * 30103) / 100000
        let dInt : Int := 20 - log10Est
        let d : Nat := min negExp (Int.toNat (max 0 dInt))
        if d == negExp then
          (sig * (5 ^ negExp), negExp)
        else
          let shift := negExp - d
          let num := sig * (5 ^ d)
          (divPow2RoundEven num shift, d)
    let (m', e') := trimTrailingZeros rawMag rawExp10
    let mant : Int := if sign && m' != 0 then -(m' : Int) else (m' : Int)
    return Lean.JsonNumber.mk mant e'

def encodeFloat (x : Float) : Except String Lean.Json := do
  let jn ← floatToJsonNumber x
  return Lean.Json.num jn

def floatToRat (x : Float) (field : String) : Except String Rat :=
  let m : FloatLib.Floats.Formats.BinaryInterchange.Model
      FloatLib.Floats.Formats.BinaryInterchange.FloatFormat.binary64 :=
    FloatLib.Floats.Formats.BinaryInterchange.Model.ofNatBits x.toBits.toNat
  match FloatLib.Floats.Formats.BinaryInterchange.Model.toRat? m with
  | some q => pure q
  | none => throw s!"field '{field}' is not a finite binary64 float"

def encodeRatUpFloat (q : Rat) (field : String) : Except String Lean.Json := do
  let m := CertifiedBounds.roundRatUp64 q
  if !FloatLib.Floats.Formats.BinaryInterchange.Model.isFinite m then
    throw s!"{field}: certified bound overflowed binary64 float"
  let f := Float.ofBits (FloatLib.Floats.Formats.BinaryInterchange.Model.toNatBits m).toUInt64
  encodeFloat f

def ratToStr (q : Rat) : String :=
  if q.den == 1 then s!"{q.num}" else s!"{q.num}/{q.den}"

def encodeVec3 (v : Vec3 Float) : Except String Lean.Json := do
  let jx ← encodeFloat v.x
  let jy ← encodeFloat v.y
  let jz ← encodeFloat v.z
  return Lean.Json.arr #[jx, jy, jz]

def encodeVec3Array (vs : Array (Vec3 Float)) : Except String Lean.Json := do
  let mut out : Array Lean.Json := Array.mkEmpty vs.size
  for v in vs do
    out := out.push (← encodeVec3 v)
  return Lean.Json.arr out

def encodeNatArray (xs : Array Nat) : Lean.Json :=
  Lean.Json.arr (xs.map fun (n : Nat) => Lean.Json.num (Int.ofNat n))

def encodePairArray (ps : Array (Nat × Nat)) : Lean.Json :=
  Lean.Json.arr (ps.map fun (i, j) =>
    Lean.Json.arr #[Lean.Json.num (Int.ofNat i), Lean.Json.num (Int.ofNat j)])

/-! ### Strict JSON Decoders & Input Validation -/

def decodeFiniteFloat (j : Lean.Json) (field : String) : Except String Float :=
  match j with
  | Lean.Json.num jn =>
    let f := jn.toFloat
    if f.isFinite then
      pure f
    else
      throw s!"field '{field}' must be a finite number"
  | _ => throw s!"field '{field}' must be a JSON number"

def decodeVec3 (j : Lean.Json) (field : String) : Except String (Vec3 Float) := do
  let arr ← j.getArr?.mapError fun e => s!"field '{field}': {e}"
  if arr.size != 3 then
    throw s!"field '{field}' must be an array of length 3"
  let x ← decodeFiniteFloat arr[0]! s!"{field}[0]"
  let y ← decodeFiniteFloat arr[1]! s!"{field}[1]"
  let z ← decodeFiniteFloat arr[2]! s!"{field}[2]"
  return ⟨x, y, z⟩

def decodeVec3Array (j : Lean.Json) (field : String) : Except String (Array (Vec3 Float)) := do
  let arr ← j.getArr?.mapError fun e => s!"field '{field}': {e}"
  let mut out : Array (Vec3 Float) := Array.mkEmpty arr.size
  for i in [:arr.size] do
    out := out.push (← decodeVec3 arr[i]! s!"{field}[{i}]")
  return out

def decodeFloatArray (j : Lean.Json) (field : String) : Except String (Array Float) := do
  let arr ← j.getArr?.mapError fun e => s!"field '{field}': {e}"
  let mut out : Array Float := Array.mkEmpty arr.size
  for i in [:arr.size] do
    out := out.push (← decodeFiniteFloat arr[i]! s!"{field}[{i}]")
  return out

def decodePositiveBox (j : Lean.Json) (field : String) : Except String (PBC.Box Float) := do
  let v ← decodeVec3 j field
  if v.x <= 0.0 || v.y <= 0.0 || v.z <= 0.0 then
    throw s!"field '{field}' dimensions must be strictly positive"
  return ⟨v.x, v.y, v.z⟩

def getRequiredField (obj : Lean.Json) (key : String) : Except String Lean.Json :=
  obj.getObjVal? key |>.mapError fun _ => s!"missing required field '{key}'"

def decodeOptField (obj : Lean.Json) (key : String) : Option Lean.Json :=
  match obj.getObjVal? key with
  | Except.ok Lean.Json.null => none
  | Except.ok v => some v
  | Except.error _ => none

def decodeOptBox (obj : Lean.Json) (key : String := "box") : Except String (Option (PBC.Box Float)) :=
  match decodeOptField obj key with
  | none => pure none
  | some j => some <$> decodePositiveBox j key

def decodeNat (j : Lean.Json) (field : String) : Except String Nat :=
  j.getNat?.mapError fun e => s!"field '{field}': {e}"

def decodeAtomIdx (j : Lean.Json) (n : Nat) (field : String) : Except String Nat := do
  let idx ← decodeNat j field
  if idx >= n then
    throw s!"field '{field}' atom index {idx} out of bounds for {n} atoms"
  return idx

def decodeOptPosFloat (obj : Lean.Json) (key : String) : Except String (Option Float) :=
  match decodeOptField obj key with
  | none => pure none
  | some j => do
    let v ← decodeFiniteFloat j key
    if v <= 0.0 then
      throw s!"field '{key}' must be strictly positive"
    pure (some v)

def decodeOptBool (obj : Lean.Json) (key : String) (default : Bool) : Except String Bool :=
  match decodeOptField obj key with
  | none => pure default
  | some j => j.getBool?.mapError fun e => s!"field '{key}': {e}"

def decodeKmax (j : Lean.Json) (field : String) : Except String (Nat × Nat × Nat) := do
  let arr ← j.getArr?.mapError fun e => s!"field '{field}': {e}"
  if arr.size != 3 then
    throw s!"field '{field}' must be an array of length 3 [kx, ky, kz]"
  let kx ← decodeNat arr[0]! s!"{field}[0]"
  let ky ← decodeNat arr[1]! s!"{field}[1]"
  let kz ← decodeNat arr[2]! s!"{field}[2]"
  return (kx, ky, kz)

def decodeBondArray (j : Lean.Json) (n : Nat) :
    Except String (Array ForceField.Bonds.BondFloat) := do
  let arr ← j.getArr?.mapError fun e => s!"field 'bonds': {e}"
  let mut out : Array ForceField.Bonds.BondFloat := Array.mkEmpty arr.size
  for idx in [:arr.size] do
    let item ← arr[idx]!.getArr?.mapError fun e => s!"field 'bonds[{idx}]': {e}"
    if item.size != 4 then
      throw s!"field 'bonds[{idx}]' must have length 4 [i, j, r0, k]"
    let i ← decodeAtomIdx item[0]! n s!"bonds[{idx}][0]"
    let jIdx ← decodeAtomIdx item[1]! n s!"bonds[{idx}][1]"
    let r0 ← decodeFiniteFloat item[2]! s!"bonds[{idx}][2]"
    let k ← decodeFiniteFloat item[3]! s!"bonds[{idx}][3]"
    out := out.push ⟨i, jIdx, r0, k⟩
  return out

def decodeAngleArray (j : Lean.Json) (n : Nat) :
    Except String (Array (ForceField.Angles.AngleTerm Float)) := do
  let arr ← j.getArr?.mapError fun e => s!"field 'angles': {e}"
  let mut out : Array (ForceField.Angles.AngleTerm Float) := Array.mkEmpty arr.size
  for idx in [:arr.size] do
    let item ← arr[idx]!.getArr?.mapError fun e => s!"field 'angles[{idx}]': {e}"
    if item.size != 5 then
      throw s!"field 'angles[{idx}]' must have length 5 [i, j, k, theta0, k_theta]"
    let i ← decodeAtomIdx item[0]! n s!"angles[{idx}][0]"
    let jIdx ← decodeAtomIdx item[1]! n s!"angles[{idx}][1]"
    let kIdx ← decodeAtomIdx item[2]! n s!"angles[{idx}][2]"
    let theta0 ← decodeFiniteFloat item[3]! s!"angles[{idx}][3]"
    let kTheta ← decodeFiniteFloat item[4]! s!"angles[{idx}][4]"
    out := out.push ⟨i, jIdx, kIdx, theta0, kTheta⟩
  return out

def decodeDihedralArray (j : Lean.Json) (n : Nat) :
    Except String (Array (ForceField.Dihedrals.DihedralTerm Float)) := do
  let arr ← j.getArr?.mapError fun e => s!"field 'dihedrals': {e}"
  let mut out : Array (ForceField.Dihedrals.DihedralTerm Float) := Array.mkEmpty arr.size
  for idx in [:arr.size] do
    let item ← arr[idx]!.getArr?.mapError fun e => s!"field 'dihedrals[{idx}]': {e}"
    if item.size != 7 then
      throw s!"field 'dihedrals[{idx}]' must have length 7 [i, j, k, l, n, phase, k_phi]"
    let i ← decodeAtomIdx item[0]! n s!"dihedrals[{idx}][0]"
    let jIdx ← decodeAtomIdx item[1]! n s!"dihedrals[{idx}][1]"
    let kIdx ← decodeAtomIdx item[2]! n s!"dihedrals[{idx}][2]"
    let lIdx ← decodeAtomIdx item[3]! n s!"dihedrals[{idx}][3]"
    let mult ← decodeNat item[4]! s!"dihedrals[{idx}][4]"
    let phase ← decodeFiniteFloat item[5]! s!"dihedrals[{idx}][5]"
    let kPhi ← decodeFiniteFloat item[6]! s!"dihedrals[{idx}][6]"
    out := out.push ⟨i, jIdx, kIdx, lIdx, mult, phase, kPhi⟩
  return out

def decodePairArray (j : Lean.Json) (n : Nat) (field : String) :
    Except String (Array (Nat × Nat)) := do
  let arr ← j.getArr?.mapError fun e => s!"field '{field}': {e}"
  let mut out : Array (Nat × Nat) := Array.mkEmpty arr.size
  for idx in [:arr.size] do
    let item ← arr[idx]!.getArr?.mapError fun e => s!"field '{field}[{idx}]': {e}"
    if item.size != 2 then
      throw s!"field '{field}[{idx}]' must have length 2 [i, j]"
    let i ← decodeAtomIdx item[0]! n s!"{field}[{idx}][0]"
    let jIdx ← decodeAtomIdx item[1]! n s!"{field}[{idx}][1]"
    out := out.push (i, jIdx)
  return out

def decodeLJParams (obj : Lean.Json) : Except String (LennardJones.LJParams Float × Bool) := do
  let eps ← decodeFiniteFloat (← getRequiredField obj "epsilon") "epsilon"
  let sig ← decodeFiniteFloat (← getRequiredField obj "sigma") "sigma"
  let rc ← decodeFiniteFloat (← getRequiredField obj "rc") "rc"
  let shifted ← (← getRequiredField obj "shifted").getBool?.mapError fun e =>
    s!"field 'shifted': {e}"
  if eps < 0.0 then
    throw "field 'epsilon' must be non-negative"
  if sig < 0.0 then
    throw "field 'sigma' must be non-negative"
  if rc <= 0.0 then
    throw "field 'rc' must be strictly positive"
  return (⟨eps, sig, rc⟩, shifted)

/-! ### Command Handlers -/

def pingJson : Lean.Json :=
  Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("oracle", Lean.Json.str "atoms-oracle")
    , ("version", Lean.Json.str oracleVersion)
    ]

def errorJson (msg : String) : Lean.Json :=
  Lean.Json.mkObj
    [ ("status", Lean.Json.str "error")
    , ("message", Lean.Json.str msg)
    ]

def handleLJEval (obj : Lean.Json) : Except String Lean.Json := do
  let positions ← decodeVec3Array (← getRequiredField obj "positions") "positions"
  let box? ← decodeOptBox obj "box"
  let (params, shifted) ← decodeLJParams obj
  let (energy, lrc, forces) := LennardJones.ljEvalFloat positions box? params shifted
  let jEnergy ← encodeFloat energy
  let jLrc ← encodeFloat lrc
  let jForces ← encodeVec3Array forces
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("energy", jEnergy)
    , ("lrc", jLrc)
    , ("forces", jForces)
    ]

def handleLJCellEval (obj : Lean.Json) : Except String Lean.Json := do
  let positions ← decodeVec3Array (← getRequiredField obj "positions") "positions"
  let boxJson ← getRequiredField obj "box"
  if boxJson == Lean.Json.null then
    throw "field 'box' is required and cannot be null for lj_cell_eval"
  let box ← decodePositiveBox boxJson "box"
  let (params, shifted) ← decodeLJParams obj
  if params.rc > box.lx / 3.0 || params.rc > box.ly / 3.0 || params.rc > box.lz / 3.0 then
    throw "lj_cell_eval requires rc <= L_k / 3 for all axes"
  if Float.floor (box.lx / params.rc) < 3.0 ||
     Float.floor (box.ly / params.rc) < 3.0 ||
     Float.floor (box.lz / params.rc) < 3.0 then
    throw "lj_cell_eval requires floor(L_k / rc) >= 3 for all axes"
  let grid ← match CellList.CellGrid.fromBoxFloat box params.rc with
    | some g => pure g
    | none => throw "lj_cell_eval failed to construct valid CellGrid (require M_k >= 3)"
  let (energy, lrc, forces) := CellList.cellListLJEvalFloat positions box grid params shifted
  let jEnergy ← encodeFloat energy
  let jLrc ← encodeFloat lrc
  let jForces ← encodeVec3Array forces
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("energy", jEnergy)
    , ("lrc", jLrc)
    , ("forces", jForces)
    ]

def handleVerletStep (obj : Lean.Json) : Except String Lean.Json := do
  let positions ← decodeVec3Array (← getRequiredField obj "positions") "positions"
  let velocities ← decodeVec3Array (← getRequiredField obj "velocities") "velocities"
  let forces ← decodeVec3Array (← getRequiredField obj "forces") "forces"
  let masses ← decodeFloatArray (← getRequiredField obj "masses") "masses"
  let n := positions.size
  if velocities.size != n || forces.size != n || masses.size != n then
    throw "verlet_step requires positions, velocities, forces, and masses to have equal lengths"
  for i in [:n] do
    if masses[i]! <= 0.0 then
      throw s!"field 'masses[{i}]' must be strictly positive"
  let dt ← decodeFiniteFloat (← getRequiredField obj "dt") "dt"
  let box? ← decodeOptBox obj "box"
  let lj? ← match decodeOptField obj "lj" with
    | none => pure none
    | some jLj =>
      let (p, sh) ← decodeLJParams jLj
      pure (some (p, sh))
  let forcesNext? ← match decodeOptField obj "forces_next" with
    | none => pure none
    | some jFn =>
      let fn ← decodeVec3Array jFn "forces_next"
      if fn.size != n then
        throw "field 'forces_next' must have the same length as positions"
      pure (some fn)
  let (posNext, velNext, fNext) ← match lj?, forcesNext? with
    | some _, some _ =>
      throw "verlet_step: provide either 'lj' or 'forces_next', not both"
    | none, none =>
      throw "verlet_step: must provide either 'lj' or 'forces_next'"
    | some (params, shifted), none =>
      let (pn, vHalf) := Verlet.verletStepHalfFloat positions velocities forces masses dt
      let (_, _, fn) := LennardJones.ljEvalFloat pn box? params shifted
      let mut vn : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
      for i in [:n] do
        let m := masses[i]!
        vn := vn.set! i (vHalf[i]! + (dt / (2.0 * m)) • fn[i]!)
      pure (pn, vn, fn)
    | none, some fn =>
      let (pn, vn) := Verlet.verletStepWithForcesFloat positions velocities forces fn masses dt
      pure (pn, vn, fn)
  let jPos ← encodeVec3Array posNext
  let jVel ← encodeVec3Array velNext
  let jForces ← encodeVec3Array fNext
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("positions", jPos)
    , ("velocities", jVel)
    , ("forces", jForces)
    ]

def handleAmberEval (obj : Lean.Json) : Except String Lean.Json := do
  let positions ← decodeVec3Array (← getRequiredField obj "positions") "positions"
  let n := positions.size
  let box? ← decodeOptBox obj "box"
  let rc? ← decodeOptPosFloat obj "rc"
  let ke ← decodeFiniteFloat (← getRequiredField obj "coulomb_const") "coulomb_const"
  let lj14Scale ← decodeFiniteFloat (← getRequiredField obj "lj14_scale") "lj14_scale"
  let coul14Scale ← decodeFiniteFloat (← getRequiredField obj "coulomb14_scale") "coulomb14_scale"
  if ke < 0.0 then
    throw "field 'coulomb_const' must be non-negative"
  if lj14Scale < 0.0 then
    throw "field 'lj14_scale' must be non-negative"
  if coul14Scale < 0.0 then
    throw "field 'coulomb14_scale' must be non-negative"
  let charges ← decodeFloatArray (← getRequiredField obj "charges") "charges"
  let sigmas ← decodeFloatArray (← getRequiredField obj "sigmas") "sigmas"
  let epsilons ← decodeFloatArray (← getRequiredField obj "epsilons") "epsilons"
  if charges.size != n || sigmas.size != n || epsilons.size != n then
    throw "amber_eval requires charges, sigmas, and epsilons to have the same length as positions"
  for i in [:n] do
    if sigmas[i]! < 0.0 then
      throw s!"field 'sigmas[{i}]' must be non-negative"
    if epsilons[i]! < 0.0 then
      throw s!"field 'epsilons[{i}]' must be non-negative"
  let bonds ← decodeBondArray (← getRequiredField obj "bonds") n
  let angles ← decodeAngleArray (← getRequiredField obj "angles") n
  let dihedrals ← decodeDihedralArray (← getRequiredField obj "dihedrals") n
  let exclusions ← decodePairArray (← getRequiredField obj "exclusions") n "exclusions"
  let pairs14 ← decodePairArray (← getRequiredField obj "pairs14") n "pairs14"
  -- Match OpenMM's default `usesPeriodicBoundaryConditions = False` for bonded terms.
  let (eBond, fBond) := ForceField.Bonds.bondEvalFloat positions bonds none
  let (eAngle, fAngle) := ForceField.Angles.anglesEvalFloat positions angles none
  let (eDihedral, fDihedral) := ForceField.Dihedrals.dihedralsEvalFloat positions dihedrals none
  let (eLJ, eLJ14, fLJ) :=
    ForceField.Symmetry.ljAmberEvalSplitFloat positions sigmas epsilons lj14Scale exclusions pairs14 box? rc?
  let (eCoul, eCoul14, fCoul) :=
    ForceField.Coulomb.coulombEvalSplitFloat positions charges ke coul14Scale exclusions pairs14 box? rc?
  let totalEnergy := eBond + eAngle + eDihedral + eLJ + eCoul + eLJ14 + eCoul14
  let mut forces : Array (Vec3 Float) := Array.replicate n (0 : Vec3 Float)
  for i in [:n] do
    forces := forces.set! i (fBond[i]! + fAngle[i]! + fDihedral[i]! + fLJ[i]! + fCoul[i]!)
  let jEnergy ← encodeFloat totalEnergy
  let jBond ← encodeFloat eBond
  let jAngle ← encodeFloat eAngle
  let jDihedral ← encodeFloat eDihedral
  let jLJ ← encodeFloat eLJ
  let jCoul ← encodeFloat eCoul
  let jLJ14 ← encodeFloat eLJ14
  let jCoul14 ← encodeFloat eCoul14
  let jForces ← encodeVec3Array forces
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("energy", jEnergy)
    , ("terms", Lean.Json.mkObj
        [ ("bond", jBond)
        , ("angle", jAngle)
        , ("dihedral", jDihedral)
        , ("lj", jLJ)
        , ("coulomb", jCoul)
        , ("lj14", jLJ14)
        , ("coulomb14", jCoul14)
        ])
    , ("forces", jForces)
    ]

def handleEwaldEval (obj : Lean.Json) : Except String Lean.Json := do
  let positions ← decodeVec3Array (← getRequiredField obj "positions") "positions"
  let n := positions.size
  let boxJson ← getRequiredField obj "box"
  if boxJson == Lean.Json.null then
    throw "field 'box' is required and cannot be null for ewald_eval"
  let box ← decodePositiveBox boxJson "box"
  let charges ← decodeFloatArray (← getRequiredField obj "charges") "charges"
  if charges.size != n then
    throw "ewald_eval requires charges to have the same length as positions"
  let alpha ← decodeFiniteFloat (← getRequiredField obj "alpha") "alpha"
  if alpha <= 0.0 then
    throw "field 'alpha' must be strictly positive"
  let rc ← decodeFiniteFloat (← getRequiredField obj "rc") "rc"
  if rc <= 0.0 then
    throw "field 'rc' must be strictly positive"
  if rc > box.lx / 2.0 || rc > box.ly / 2.0 || rc > box.lz / 2.0 then
    throw "ewald_eval requires rc <= min(L) / 2"
  let kMode ← match decodeOptField obj "k_mode" with
    | none => pure ForceField.Ewald.KMode.box
    | some j => do
      let s ← j.getStr?.mapError fun e => s!"field 'k_mode': {e}"
      match s with
      | "box" => pure ForceField.Ewald.KMode.box
      | "sphere" => pure ForceField.Ewald.KMode.sphere
      | other => throw s!"field 'k_mode' must be 'box' or 'sphere', got '{other}'"
  let nSqOpt? ← match decodeOptField obj "n_sq_max" with
    | none => pure none
    | some j => some <$> decodeNat j "n_sq_max"
  let (kmax, nSqMax) ← match kMode with
    | ForceField.Ewald.KMode.box => do
      let kmJson ← getRequiredField obj "kmax"
      if kmJson == Lean.Json.null then
        throw "field 'kmax' is required and cannot be null for k_mode 'box'"
      let km ← decodeKmax kmJson "kmax"
      pure (km, nSqOpt?.getD 0)
    | ForceField.Ewald.KMode.sphere => do
      let kmOpt? ← match decodeOptField obj "kmax" with
        | none => pure none
        | some j => some <$> decodeKmax j "kmax"
      match nSqOpt?, kmOpt? with
      | some nSq, _ => pure (kmOpt?.getD (0, 0, 0), nSq)
      | none, some km => pure (km, km.1 * km.1 + 1)
      | none, none => throw "ewald_eval with k_mode 'sphere' requires 'n_sq_max' or 'kmax'"
  let ke := (← decodeOptPosFloat obj "coulomb_const").getD 138.935457644381984
  let exclusions ← match decodeOptField obj "exclusions" with
    | none => pure #[]
    | some j => decodePairArray j n "exclusions"
  let pairs14 ← match decodeOptField obj "pairs14" with
    | none => pure #[]
    | some j => decodePairArray j n "pairs14"
  let coul14Scale ← match decodeOptField obj "coulomb14_scale" with
    | none => pure (1.0 / 1.2)
    | some j => decodeFiniteFloat j "coulomb14_scale"
  let excPbc ← decodeOptBool obj "exc_pbc" false
  let includeBg ← decodeOptBool obj "include_background" true
  let includeDipole ← decodeOptBool obj "include_dipole" false
  let epsilonSurf := (← decodeOptPosFloat obj "epsilon_surf").getD 1.0
  let res := ForceField.Ewald.ewaldEvalFloat positions charges box alpha rc ke
    kMode kmax nSqMax exclusions pairs14 coul14Scale excPbc includeBg includeDipole epsilonSurf
  let jEnergy ← encodeFloat res.energy
  let jReal ← encodeFloat res.eReal
  let jRecip ← encodeFloat res.eRecip
  let jSelf ← encodeFloat res.eSelf
  let jBg ← encodeFloat res.eBg
  let jExcl ← encodeFloat res.eExcl
  let jDipole ← encodeFloat res.eDipole
  let jForces ← encodeVec3Array res.forces
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("energy", jEnergy)
    , ("terms", Lean.Json.mkObj
        [ ("real", jReal)
        , ("recip", jRecip)
        , ("self", jSelf)
        , ("bg", jBg)
        , ("excl", jExcl)
        , ("dipole", jDipole)
        ])
    , ("forces", jForces)
    ]

def decodeVerletInputs (obj : Lean.Json) (cmdName : String) :
    Except String (Array (Vec3 Float) × Array (Vec3 Float) × PBC.Box Float ×
      CellList.CellGrid × Float × Float × Float × Option Nat) := do
  let positions ← decodeVec3Array (← getRequiredField obj "positions") "positions"
  let refPositions ← match decodeOptField obj "ref_positions" with
    | none => pure positions
    | some jRef =>
      let refs ← decodeVec3Array jRef "ref_positions"
      if refs.size != positions.size then
        throw s!"{cmdName} requires ref_positions to have the same length as positions"
      pure refs
  let boxJson ← getRequiredField obj "box"
  if boxJson == Lean.Json.null then
    throw s!"field 'box' is required and cannot be null for {cmdName}"
  let box ← decodePositiveBox boxJson "box"
  let rc ← decodeFiniteFloat (← getRequiredField obj "rc") "rc"
  if rc <= 0.0 then
    throw "field 'rc' must be strictly positive"
  let rSkin ← decodeFiniteFloat (← getRequiredField obj "r_skin") "r_skin"
  if rSkin < 0.0 then
    throw "field 'r_skin' must be non-negative"
  let deltaRound ← match decodeOptField obj "delta_round" with
    | none => pure 0.0
    | some jDelta => decodeFiniteFloat jDelta "delta_round"
  if deltaRound < 0.0 then
    throw "field 'delta_round' must be non-negative"
  if deltaRound > rSkin then
    throw "field 'delta_round' must satisfy delta_round <= r_skin"
  let maxNeighbors? ← match decodeOptField obj "max_neighbors" with
    | none => pure none
    | some jCap => some <$> decodeNat jCap "max_neighbors"
  let rGrid := rc + rSkin + deltaRound
  if rGrid > box.lx / 3.0 || rGrid > box.ly / 3.0 || rGrid > box.lz / 3.0 then
    throw s!"{cmdName} requires rc + r_skin + delta_round <= L_k / 3 for all axes"
  if Float.floor (box.lx / rGrid) < 3.0 ||
     Float.floor (box.ly / rGrid) < 3.0 ||
     Float.floor (box.lz / rGrid) < 3.0 then
    throw s!"{cmdName} requires floor(L_k / (rc + r_skin + delta_round)) >= 3 for all axes"
  let grid ← match CellList.CellGrid.fromBoxFloat box rGrid with
    | some g => pure g
    | none => throw s!"{cmdName} failed to construct valid CellGrid (require M_k >= 3)"
  return (positions, refPositions, box, grid, rc, rSkin, deltaRound, maxNeighbors?)

def handleVerletNeighbors (obj : Lean.Json) : Except String Lean.Json := do
  let (positions, refPositions, box, grid, rc, rSkin, deltaRound, maxNeighbors?) ←
    decodeVerletInputs obj "verlet_neighbors"
  let res := NeighborList.buildVerletNeighborsFloat
    positions refPositions box grid rc rSkin deltaRound maxNeighbors?
  let jRList ← encodeFloat res.rList
  let jDispLimit ← encodeFloat res.dispLimit
  let jMaxDisp ← encodeFloat res.maxDisp
  let jTop2 ← encodeFloat res.top2DispSum
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("n_atoms", Lean.Json.num (Int.ofNat positions.size))
    , ("cell_grid", encodeNatArray #[res.cellGrid.nx, res.cellGrid.ny, res.cellGrid.nz])
    , ("r_list", jRList)
    , ("disp_limit", jDispLimit)
    , ("max_disp", jMaxDisp)
    , ("top2_disp_sum", jTop2)
    , ("needs_rebuild", Lean.Json.bool res.needsRebuild)
    , ("overflow", Lean.Json.bool (res.overflowCount > 0))
    , ("overflow_count", Lean.Json.num (Int.ofNat res.overflowCount))
    , ("counts", encodeNatArray res.counts)
    , ("offsets", encodeNatArray res.offsets)
    , ("indices", encodeNatArray res.indices)
    , ("pairs", encodePairArray res.pairs)
    ]

def handleLJVerletEval (obj : Lean.Json) : Except String Lean.Json := do
  let (positions, refPositions, box, grid, rc, rSkin, deltaRound, maxNeighbors?) ←
    decodeVerletInputs obj "lj_verlet_eval"
  let (params, shifted) ← decodeLJParams obj
  let res := NeighborList.buildVerletNeighborsFloat
    positions refPositions box grid rc rSkin deltaRound maxNeighbors?
  let (energy, lrc, forces) :=
    LennardJones.ljEvalPairsFloat positions (some box) params shifted res.pairs
  let jEnergy ← encodeFloat energy
  let jLrc ← encodeFloat lrc
  let jForces ← encodeVec3Array forces
  let jMaxDisp ← encodeFloat res.maxDisp
  let jTop2 ← encodeFloat res.top2DispSum
  let jDispLimit ← encodeFloat res.dispLimit
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("energy", jEnergy)
    , ("lrc", jLrc)
    , ("forces", jForces)
    , ("overflow", Lean.Json.bool (res.overflowCount > 0))
    , ("overflow_count", Lean.Json.num (Int.ofNat res.overflowCount))
    , ("needs_rebuild", Lean.Json.bool res.needsRebuild)
    , ("max_disp", jMaxDisp)
    , ("top2_disp_sum", jTop2)
    , ("disp_limit", jDispLimit)
    , ("pair_count", Lean.Json.num (Int.ofNat res.pairs.size))
    ]

def handleLJFpBound (obj : Lean.Json) : Except String Lean.Json := do
  let rMin ← decodeFiniteFloat (← getRequiredField obj "r_min") "r_min"
  if rMin <= 0.0 then
    throw "field 'r_min' must be strictly positive"
  let rMax ← decodeFiniteFloat (← getRequiredField obj "r_max") "r_max"
  if rMax < rMin then
    throw "field 'r_max' must satisfy r_max >= r_min"
  let sigma ← decodeFiniteFloat (← getRequiredField obj "sigma") "sigma"
  if sigma <= 0.0 then
    throw "field 'sigma' must be strictly positive"
  let epsilon ← decodeFiniteFloat (← getRequiredField obj "epsilon") "epsilon"
  if epsilon <= 0.0 then
    throw "field 'epsilon' must be strictly positive"
  let fmt ← (← getRequiredField obj "format").getStr?.mapError fun e => s!"field 'format': {e}"
  let (uQ, etaQ) : Rat × Rat ← match fmt with
    | "binary32" => pure ((1 : Rat) / (2 ^ 24), (1 : Rat) / (2 ^ 150))
    | "binary64" => pure ((1 : Rat) / (2 ^ 53), (1 : Rat) / (2 ^ 1075))
    | _ => throw s!"field 'format' must be 'binary32' or 'binary64', got '{fmt}'"
  let includeDiffD ← decodeOptBool obj "include_diff_d" false
  let nNeighbors ← match decodeOptField obj "n_neighbors" with
    | none => pure 1
    | some jN => decodeNat jN "n_neighbors"
  if nNeighbors == 0 then
    throw "field 'n_neighbors' must be >= 1"
  let rMinQ ← floatToRat rMin "r_min"
  let rMaxQ ← floatToRat rMax "r_max"
  let sigQ ← floatToRat sigma "sigma"
  let epsQ ← floatToRat epsilon "epsilon"
  let r_dQ : Rat := if includeDiffD then uQ else 0
  let r_s2Q : Rat := 2 * uQ
  let r2MinQ := rMinQ ^ 2
  let rSqQ := (1 + uQ) * (2 * r_dQ + r_dQ ^ 2) + uQ
  let rR2Q := (1 + uQ) ^ 2 * (1 + rSqQ) - 1
  let aR2Q := 3 * (1 + uQ) ^ 2 * etaQ
  let rR2EffQ := rR2Q + aR2Q / r2MinQ
  if !(rR2EffQ < 1) then
    throw "r_min is too small for certified rounding denominator (r_r2_eff >= 1)"
  let srQ := sigQ / rMinQ
  let sr2MaxQ := srQ ^ 2
  let sr6MaxQ := sr2MaxQ ^ 3
  let sr12MaxQ := sr6MaxQ ^ 2
  let tMaxQ := max (2 * sr12MaxQ) sr6MaxQ
  let fMaxQ := (24 * epsQ / rMinQ) * tMaxQ
  let pairCert := CertifiedBounds.ljForceErrorBoundCert rMinQ rMaxQ sigQ epsQ uQ etaQ r_dQ r_s2Q 68
  let multiCert := CertifiedBounds.ljMultiForceErrorBoundCert nNeighbors rMinQ sigQ epsQ uQ pairCert
  let jU ← encodeRatUpFloat uQ "u"
  let jEta ← encodeRatUpFloat etaQ "eta"
  let jRd ← encodeRatUpFloat r_dQ "r_d"
  let jRs2 ← encodeRatUpFloat r_s2Q "r_s2"
  let jFMax ← encodeRatUpFloat fMaxQ "f_max"
  let jPair ← encodeRatUpFloat pairCert "pair_bound"
  let jMulti ← encodeRatUpFloat multiCert "multi_bound"
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("format", Lean.Json.str fmt)
    , ("u", jU)
    , ("eta", jEta)
    , ("r_d", jRd)
    , ("r_s2", jRs2)
    , ("f_max", jFMax)
    , ("pair_bound", jPair)
    , ("multi_bound", jMulti)
    , ("bound", jMulti)
    , ("pair_bound_rat", Lean.Json.str (ratToStr pairCert))
    , ("multi_bound_rat", Lean.Json.str (ratToStr multiCert))
    , ("bound_rat", Lean.Json.str (ratToStr multiCert))
    , ("certified", Lean.Json.bool true)
    , ("n_neighbors", Lean.Json.num (Int.ofNat nNeighbors))
    , ("include_diff_d", Lean.Json.bool includeDiffD)
    ]

def handleChooseEwaldParams (obj : Lean.Json) : Except String Lean.Json := do
  let boxJson ← getRequiredField obj "box"
  if boxJson == Lean.Json.null then
    throw "field 'box' is required and cannot be null for choose_ewald_params"
  let box ← decodePositiveBox boxJson "box"
  let rc ← decodeFiniteFloat (← getRequiredField obj "rc") "rc"
  if rc <= 0.0 then
    throw "field 'rc' must be strictly positive"
  if rc > box.lx / 2.0 || rc > box.ly / 2.0 || rc > box.lz / 2.0 then
    throw "choose_ewald_params requires rc <= min(L) / 2"
  let tol ← decodeFiniteFloat (← getRequiredField obj "tol") "tol"
  if tol <= 0.0 then
    throw "field 'tol' must be strictly positive"
  let ke := (← decodeOptPosFloat obj "coulomb_const").getD 138.935457644381984
  let chargesOpt? ← match decodeOptField obj "charges" with
    | none => pure none
    | some j => some <$> decodeFloatArray j "charges"
  let qAbsOpt? ← match decodeOptField obj "q_abs_sum" with
    | none => pure none
    | some j => do
      let v ← decodeFiniteFloat j "q_abs_sum"
      if v < 0.0 then
        throw "field 'q_abs_sum' must be non-negative"
      pure (some v)
  let qSqOpt? ← match decodeOptField obj "q_sq_sum" with
    | none => pure none
    | some j => do
      let v ← decodeFiniteFloat j "q_sq_sum"
      if v < 0.0 then
        throw "field 'q_sq_sum' must be non-negative"
      pure (some v)
  if chargesOpt?.isSome && (qAbsOpt?.isSome || qSqOpt?.isSome) then
    throw "choose_ewald_params: provide either 'charges' or 'q_abs_sum'/'q_sq_sum', not both"
  let (q1, q2, q1Q, q2Q) ← match chargesOpt? with
    | some qs => do
      let qAbs := qs.foldl (fun acc q => acc + Float.abs q) 0.0
      let qSq := qs.foldl (fun acc q => acc + q * q) 0.0
      if !qAbs.isFinite || !qSq.isFinite then
        throw "choose_ewald_params: charge norm overflowed binary64 float"
      let mut q1Acc : Rat := 0
      let mut q2Acc : Rat := 0
      for i in [:qs.size] do
        let qiQ ← floatToRat qs[i]! s!"charges[{i}]"
        q1Acc := q1Acc + |qiQ|
        q2Acc := q2Acc + qiQ * qiQ
      pure (qAbs, qSq, q1Acc, q2Acc)
    | none => do
      let qAbs := qAbsOpt?.getD 1.0
      let qSq := qSqOpt?.getD 0.0
      let q1Acc ← floatToRat qAbs "q_abs_sum"
      let q2Acc ← floatToRat qSq "q_sq_sum"
      if q2Acc > q1Acc * q1Acc then
        throw "field 'q_sq_sum' must satisfy 0 <= q_sq_sum <= q_abs_sum^2"
      pure (qAbs, qSq, q1Acc, q2Acc)
  let boxQ : PBC.Box Rat := ⟨← floatToRat box.lx "box[0]", ← floatToRat box.ly "box[1]", ← floatToRat box.lz "box[2]"⟩
  let rcQ ← floatToRat rc "rc"
  let tolQ ← floatToRat tol "tol"
  let keQ ← floatToRat ke "coulomb_const"
  let dblMin : Float := 2.2250738585072014e-308
  if q1 > 0.0 then
    let realTargetF : Float := 0.499 * tol
    let slabTargetF : Float := realTargetF / 3.0
    if !realTargetF.isFinite || realTargetF < dblMin || !slabTargetF.isFinite || slabTargetF < dblMin then
      throw "choose_ewald_params: tolerance underflowed normal binary64 float"
    let piF : Float := 3.141592653589793
    let sqrtPiF : Float := Float.sqrt piF
    let q1SqF : Float := q1 * q1
    if !q1SqF.isFinite || q1SqF < dblMin then
      throw "choose_ewald_params: charge norm squared overflowed or underflowed binary64 float"
    let volF : Float := box.lx * box.ly * box.lz
    if !volF.isFinite || volF <= 0.0 then
      throw "choose_ewald_params: box volume overflowed or underflowed binary64 float"
    let twoPiOverVolF : Float := 2.0 * piF / volF
    if !twoPiOverVolF.isFinite || twoPiOverVolF <= 0.0 then
      throw "choose_ewald_params: 2*pi/vol overflowed or underflowed binary64 float"
    let recipPrefF : Float := ke * twoPiOverVolF * q1 * q1
    if !recipPrefF.isFinite || recipPrefF < dblMin then
      throw "choose_ewald_params: reciprocal prefactor overflowed or underflowed binary64 float"
    let qDiffF : Float := q1SqF - q2
    let qPairF : Float := if qDiffF > 0.0 then 0.5 * qDiffF else 0.0
    let cRealF : Float := (ke / (2.0 * sqrtPiF * rc)) * (qPairF + 3.6 * q1SqF)
    let exp4F : Float := Float.exp 4.0
    let argF : Float := (2.0 * cRealF) / (0.998 * tol)
    let aValF : Float := if exp4F >= argF then exp4F else argF
    let alphaEstF : Float := Float.sqrt (Float.log aValF) / rc
    if !alphaEstF.isFinite || alphaEstF <= 0.0 then
      throw "choose_ewald_params: alpha overflowed binary64 float"
    let laxF : Float := box.lx * alphaEstF
    let layF : Float := box.ly * alphaEstF
    let lazF : Float := box.lz * alphaEstF
    if !laxF.isFinite || laxF <= 0.0 || !layF.isFinite || layF <= 0.0 || !lazF.isFinite || lazF <= 0.0 then
      throw "choose_ewald_params: box * alpha overflowed or underflowed binary64 float"
    let invLaxF : Float := piF / laxF
    let invLayF : Float := piF / layF
    let invLazF : Float := piF / lazF
    let cxF : Float := invLaxF * invLaxF
    let cyF : Float := invLayF * invLayF
    let czF : Float := invLazF * invLazF
    if !cxF.isFinite || cxF <= 0.0 || !cyF.isFinite || cyF <= 0.0 || !czF.isFinite || czF <= 0.0 then
      throw "choose_ewald_params: reciprocal Gaussian exponent overflowed or underflowed binary64 float"
    let realDenomF : Float := sqrtPiF * alphaEstF * rc * rc
    if !realDenomF.isFinite || realDenomF <= 0.0 then
      throw "choose_ewald_params: real-space bound denominator overflowed or underflowed binary64 float"
  let res := CertifiedBounds.chooseEwaldParamsCert boxQ rcQ tolQ keQ q1Q q2Q
  if res.exceededCap then
    throw "choose_ewald_params: kmax search exceeded cap (tol too small relative to ke * q_abs_sum^2)"
  let alphaModel := CertifiedBounds.roundRatUp64 res.alpha
  if !FloatLib.Floats.Formats.BinaryInterchange.Model.isFinite alphaModel then
    throw "choose_ewald_params: alpha overflowed binary64 float"
  let alphaF := Float.ofBits (FloatLib.Floats.Formats.BinaryInterchange.Model.toNatBits alphaModel).toUInt64
  if !alphaF.isFinite || alphaF <= 0.0 then
    throw "choose_ewald_params: alpha overflowed binary64 float"
  if q1Q > 0 then
    let piF : Float := 3.141592653589793
    let checkKMin := fun (la : Float) (k : Nat) =>
      let kMin := 2.0 * piF * (k + 1).toFloat / la
      let kMinSq := kMin * kMin
      !kMinSq.isFinite || kMinSq <= 0.0
    if checkKMin box.lx res.kmax.1 || checkKMin box.ly res.kmax.2.1 || checkKMin box.lz res.kmax.2.2 then
      throw "choose_ewald_params: reciprocal wavevector norm overflowed or underflowed binary64 float"
  let realModel := CertifiedBounds.roundRatUp64 res.realBound
  let recipModel := CertifiedBounds.roundRatUp64 res.recipBound
  if !FloatLib.Floats.Formats.BinaryInterchange.Model.isFinite realModel then
    throw "real_bound: certified bound overflowed binary64 float"
  if !FloatLib.Floats.Formats.BinaryInterchange.Model.isFinite recipModel then
    throw "recip_bound: certified bound overflowed binary64 float"
  let realOutQ ← match FloatLib.Floats.Formats.BinaryInterchange.Model.toRat? realModel with
    | some q => pure q
    | none => throw "real_bound: non-finite binary64 output"
  let recipOutQ ← match FloatLib.Floats.Formats.BinaryInterchange.Model.toRat? recipModel with
    | some q => pure q
    | none => throw "recip_bound: non-finite binary64 output"
  let totalCertQ := max (res.realBound + res.recipBound) (realOutQ + recipOutQ)
  let totalModel := CertifiedBounds.roundRatUp64 totalCertQ
  if !FloatLib.Floats.Formats.BinaryInterchange.Model.isFinite totalModel then
    throw "total_bound: certified bound overflowed binary64 float"
  let totalOutQ ← match FloatLib.Floats.Formats.BinaryInterchange.Model.toRat? totalModel with
    | some q => pure q
    | none => throw "total_bound: non-finite binary64 output"
  if totalOutQ > tolQ then
    throw "choose_ewald_params: certified bound exceeded tol after binary64 upward rounding"
  let jAlpha ← encodeFloat alphaF
  let jReal ← encodeFloat (Float.ofBits (FloatLib.Floats.Formats.BinaryInterchange.Model.toNatBits realModel).toUInt64)
  let jRecip ← encodeFloat (Float.ofBits (FloatLib.Floats.Formats.BinaryInterchange.Model.toNatBits recipModel).toUInt64)
  let jTotal ← encodeFloat (Float.ofBits (FloatLib.Floats.Formats.BinaryInterchange.Model.toNatBits totalModel).toUInt64)
  let jTol ← encodeFloat tol
  let jRc ← encodeFloat rc
  let q1Model := CertifiedBounds.roundRatUp64 q1Q
  if !FloatLib.Floats.Formats.BinaryInterchange.Model.isFinite q1Model then
    throw "q_abs_sum: certified bound overflowed binary64 float"
  let q1OutQ ← match FloatLib.Floats.Formats.BinaryInterchange.Model.toRat? q1Model with
    | some q => pure q
    | none => throw "q_abs_sum: non-finite binary64 output"
  let q2Model := CertifiedBounds.roundRatDown64 q2Q
  if !FloatLib.Floats.Formats.BinaryInterchange.Model.isFinite q2Model then
    throw "q_sq_sum: certified bound overflowed binary64 float"
  let q2OutQ ← match FloatLib.Floats.Formats.BinaryInterchange.Model.toRat? q2Model with
    | some q => pure q
    | none => throw "q_sq_sum: non-finite binary64 output"
  if q2OutQ < 0 || q2OutQ > q1OutQ * q1OutQ then
    throw "q_sq_sum: downward rounding violated 0 <= q_sq_sum <= q_abs_sum^2"
  let jQ1 ← encodeFloat (Float.ofBits (FloatLib.Floats.Formats.BinaryInterchange.Model.toNatBits q1Model).toUInt64)
  let jQ2 ← encodeFloat (Float.ofBits (FloatLib.Floats.Formats.BinaryInterchange.Model.toNatBits q2Model).toUInt64)
  let jKe ← encodeFloat ke
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("alpha", jAlpha)
    , ("kmax", encodeNatArray #[res.kmax.1, res.kmax.2.1, res.kmax.2.2])
    , ("real_bound", jReal)
    , ("recip_bound", jRecip)
    , ("total_bound", jTotal)
    , ("alpha_rat", Lean.Json.str (ratToStr res.alpha))
    , ("real_bound_rat", Lean.Json.str (ratToStr res.realBound))
    , ("recip_bound_rat", Lean.Json.str (ratToStr res.recipBound))
    , ("total_bound_rat", Lean.Json.str (ratToStr totalCertQ))
    , ("certified", Lean.Json.bool true)
    , ("tol", jTol)
    , ("rc", jRc)
    , ("q_abs_sum", jQ1)
    , ("q_sq_sum", jQ2)
    , ("coulomb_const", jKe)
    ]

def decodeSPMEPairs14 (j : Lean.Json) (n : Nat) (defaultScale : Float) :
    Except String (Array (Nat × Nat × Float)) := do
  let arr ← j.getArr?.mapError fun e => s!"field 'pairs14': {e}"
  let mut out : Array (Nat × Nat × Float) := Array.mkEmpty arr.size
  for idx in [:arr.size] do
    let item ← arr[idx]!.getArr?.mapError fun e => s!"field 'pairs14[{idx}]': {e}"
    if item.size == 3 then
      let i ← decodeAtomIdx item[0]! n s!"pairs14[{idx}][0]"
      let jIdx ← decodeAtomIdx item[1]! n s!"pairs14[{idx}][1]"
      let s ← decodeFiniteFloat item[2]! s!"pairs14[{idx}][2]"
      out := out.push (i, jIdx, s)
    else if item.size == 2 then
      let i ← decodeAtomIdx item[0]! n s!"pairs14[{idx}][0]"
      let jIdx ← decodeAtomIdx item[1]! n s!"pairs14[{idx}][1]"
      out := out.push (i, jIdx, defaultScale)
    else
      throw s!"field 'pairs14[{idx}]' must have length 3 [i, j, scale] (or 2 [i, j])"
  return out

def handleSPME (obj : Lean.Json) : Except String Lean.Json := do
  let positions ← decodeVec3Array (← getRequiredField obj "positions") "positions"
  let n := positions.size
  let boxJson ← getRequiredField obj "box"
  if boxJson == Lean.Json.null then
    throw "field 'box' is required and cannot be null for spme"
  let box ← decodePositiveBox boxJson "box"
  let charges ← decodeFloatArray (← getRequiredField obj "charges") "charges"
  if charges.size != n then
    throw "spme requires charges to have the same length as positions"
  let alpha ← decodeFiniteFloat (← getRequiredField obj "alpha") "alpha"
  if alpha <= 0.0 then
    throw "field 'alpha' must be strictly positive"
  let rc ← decodeFiniteFloat (← getRequiredField obj "rc") "rc"
  if rc <= 0.0 then
    throw "field 'rc' must be strictly positive"
  if rc > box.lx / 2.0 || rc > box.ly / 2.0 || rc > box.lz / 2.0 then
    throw "spme requires rc <= min(L) / 2"
  let grid ← decodeKmax (← getRequiredField obj "grid") "grid"
  if grid.1 == 0 || grid.2.1 == 0 || grid.2.2 == 0 then
    throw "field 'grid' dimensions must be strictly positive"
  let order ← match decodeOptField obj "order" with
    | none => pure 5
    | some j => decodeNat j "order"
  if order < 2 then
    throw "field 'order' must be >= 2"
  let ke := (← decodeOptPosFloat obj "coulomb_const").getD 138.935457644381984
  let exclusions ← match decodeOptField obj "exclusions" with
    | none => pure #[]
    | some j => decodePairArray j n "exclusions"
  let default14Scale ← match decodeOptField obj "coulomb14_scale" with
    | none => pure (1.0 / 1.2)
    | some j => decodeFiniteFloat j "coulomb14_scale"
  let pairs14 ← match decodeOptField obj "pairs14" with
    | none => pure #[]
    | some j => decodeSPMEPairs14 j n default14Scale
  let excPbc ← decodeOptBool obj "exc_pbc" false
  let includeBg ← decodeOptBool obj "include_background" true
  let boundary ← match decodeOptField obj "boundary" with
    | none => pure "tinfoil"
    | some j => j.getStr?.mapError fun e => s!"field 'boundary': {e}"
  let (defaultDipole, defaultEps) ← match boundary with
    | "tinfoil" => pure (false, 1.0)
    | "vacuum" => pure (true, 1.0)
    | "dielectric" => pure (true, 1.0)
    | other => throw s!"field 'boundary' must be 'tinfoil', 'vacuum', or 'dielectric', got '{other}'"
  let includeDipole ← decodeOptBool obj "include_dipole" defaultDipole
  let epsilonSurf := (← decodeOptPosFloat obj "epsilon_surf").getD defaultEps
  let res := ForceField.SPME.spmeEvalFloat positions charges box alpha rc ke
    grid order exclusions pairs14 excPbc includeBg includeDipole epsilonSurf
  let jEnergy ← encodeFloat res.energy
  let jReal ← encodeFloat res.eReal
  let jRecip ← encodeFloat res.eRecip
  let jSelf ← encodeFloat res.eSelf
  let jBg ← encodeFloat res.eBg
  let jExcl ← encodeFloat res.eExcl
  let jDipole ← encodeFloat res.eDipole
  let jForces ← encodeVec3Array res.forces
  return Lean.Json.mkObj
    [ ("status", Lean.Json.str "ok")
    , ("ok", Lean.Json.bool true)
    , ("energy", jEnergy)
    , ("forces", jForces)
    , ("terms", Lean.Json.mkObj
        [ ("real", jReal)
        , ("recip", jRecip)
        , ("self", jSelf)
        , ("bg", jBg)
        , ("excl", jExcl)
        , ("dipole", jDipole)
        ])
    ]

def evalJsonRequest (raw : String) : Except String Lean.Json := do
  if raw.trimAscii.isEmpty then
    return pingJson
  let j ← Lean.Json.parse raw |>.mapError fun e => s!"invalid JSON: {e}"
  let cmd ← (← getRequiredField j "cmd").getStr?.mapError fun e => s!"field 'cmd': {e}"
  match cmd with
  | "ping" => return pingJson
  | "lj_eval" => handleLJEval j
  | "lj_cell_eval" => handleLJCellEval j
  | "verlet_neighbors" => handleVerletNeighbors j
  | "lj_verlet_eval" => handleLJVerletEval j
  | "lj_fp_bound" => handleLJFpBound j
  | "verlet_step" => handleVerletStep j
  | "amber_eval" => handleAmberEval j
  | "ewald_eval" => handleEwaldEval j
  | "spme" => handleSPME j
  | "choose_ewald_params" => handleChooseEwaldParams j
  | other => throw s!"unknown command '{other}'"

def runOracleJson (raw : String) : Bool × String :=
  match evalJsonRequest raw with
  | Except.ok res => (true, res.compress)
  | Except.error msg => (false, (errorJson msg).compress)

end AtomsLean.Oracle

end
