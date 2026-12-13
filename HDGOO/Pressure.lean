import HDGOO.Geometry

namespace HDGOO

/-- Squared volume ratio for R=n+1, h=1 and unit cone slope.
    The common ball-volume coefficient cancels. -/
def ratioSq (n : Nat) := (2*n+1)^3

theorem sample_identity (n : Nat) :
    (sliceSq (↑n+1) 1)^3 = (ratioSq n : Int) := by
  rw [slice_factor, Int.one_mul, show 2*((n:Int)+1)-1 = 2*n+1 by omega]
  simp [ratioSq, Int.natCast_pow, Int.natCast_add, Int.natCast_mul]

theorem exceeds (n : Nat) : n < ratioSq n := by
  have h := Nat.pow_le_pow_right (n := 2*n+1) (by omega) (show 1 ≤ 3 by decide)
  rw [Nat.pow_one] at h
  unfold ratioSq
  omega

/-- Every proposed natural bound is exceeded by a sample. -/
theorem unbounded : ∀ B : Nat, ∃ n, B < ratioSq n :=
  fun B => ⟨B, exceeds B⟩

/-- Cross-multiplied comparison of F/small and F/large. -/
theorem pressure_order (F small large : Nat) (hf : 0 < F)
    (_hs : 0 < small) (hlt : small < large) : F*small < F*large :=
  Nat.mul_lt_mul_of_pos_left hlt hf

end HDGOO
