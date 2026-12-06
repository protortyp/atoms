module

public import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Ring

@[expose] public section

namespace AtomsLean

/-- Smoke theorem confirming exact ℝ arithmetic compiles cleanly. -/
theorem pair_symm (a b : ℝ) : (a - b) ^ 2 = (b - a) ^ 2 := by
  ring

end AtomsLean

end
