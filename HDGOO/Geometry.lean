import Std

namespace HDGOO

/-- Squared slice radius, in integer units on a common grid. -/
def sliceSq (R h : Int) := R^2 - (R-h)^2

theorem slice_factor (R h : Int) : sliceSq R h = h*(2*R-h) := by
  unfold sliceSq
  rw [show (2:Int)*R = R+R by omega]
  simp only [Int.pow_succ, Int.pow_zero, Int.one_mul, Int.sub_mul, Int.mul_sub,
    Int.mul_add, Int.mul_comm h R]
  omega

theorem tangent (R : Int) : sliceSq R 0 = 0 := by simp [sliceSq]

theorem equator (R : Int) : sliceSq R R = R^2 := by simp [sliceSq]

/-- For a 45 degree half-angle the cone radius equals penetration. -/
theorem cone_smaller (R h : Int) (hp : 0 < h) (hs : h < R) :
    h^2 < sliceSq R h := by
  rw [slice_factor, Int.pow_succ, Int.pow_succ, Int.pow_zero, Int.one_mul]
  exact Int.mul_lt_mul_of_pos_left (by omega) hp

end HDGOO
