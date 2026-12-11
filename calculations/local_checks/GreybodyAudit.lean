import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds
import Mathlib.Data.Complex.Basic
import Mathlib.Tactic

/- Algebraic and elementary analytic components only.
No theorem here asserts the global Kerr scattering asymptotics. -/
namespace GreybodyAudit

theorem horizon_residues (M b : ℝ) :
    M * (1 + 1/b) - M * (1/b - 1) = 2*M := by ring

theorem rn_residue_sum (rp rm M : ℝ) (h : rp + rm = 2*M)
    (hne : rp - rm ≠ 0) : (rp^2 - rm^2)/(rp-rm) = 2*M := by
  apply (div_eq_iff hne).2
  rw [← h]
  ring

theorem rn_ratio_excess (b : ℝ) (hb : b ≠ 0) :
    (1+b)^2/(4*b) - 1 = (1-b)^2/(4*b) := by field_simp; ring

theorem rn_ratio_gt_one (b : ℝ) (hb : 0 < b) (hlt : b < 1) :
    1 < (1+b)^2/(4*b) := by
  have he := rn_ratio_excess b (ne_of_gt hb)
  have hp : 0 < (1-b)^2/(4*b) := div_pos (sq_pos_of_pos (by linarith)) (by positivity)
  linarith

theorem kerr_gap_positive (t : ℝ) (ht : 0 < t) :
    0 < Real.pi/2*(1-Real.cos t) + t - Real.sin t*Real.cos t := by
  have hs := Real.sin_lt (show 0 < 2*t by linarith)
  rw [Real.sin_two_mul] at hs
  have hc := Real.cos_le_one t
  have hp : 0 ≤ Real.pi/2*(1-Real.cos t) := mul_nonneg (by positivity) (by linarith)
  linarith

theorem kerr_gap_identity (b j t : ℝ) (hb : b ≠ 0) :
    b * (Real.pi*(1+1/b) - (3*Real.pi/2+j+(Real.pi/2-t)/b)) =
    Real.pi/2*(1-b)+t-j*b := by field_simp; ring

theorem index_shift_cancellation (q m : ℂ) :
    2*(-(q^2-m^2-3)/2)+2*m*(q-m)+(q-m)^2-3 = 0 := by ring

def cRad (q m : ℚ) : ℚ := 3*m^2/8+m*q/4+m-5*q^2/8+q+41/24
theorem c1_sum (q m : ℚ) :
    (m^2-q^2)/4+m+q-1/4+(47-12*m*(q-m)-9*(q-m)^2)/24 = cRad q m := by
  unfold cRad; ring
theorem c1_22 : cRad (-1) 2 = 37/12 := by norm_num [cRad]
theorem c1_33 : cRad 0 3 = 97/12 := by norm_num [cRad]
theorem c1_44 : cRad 1 4 = 157/12 := by norm_num [cRad]
theorem c1_20 : cRad 1 0 = 25/12 := by norm_num [cRad]
theorem c1_2minus2 : cRad 3 (-2) - 1 = -47/12 := by norm_num [cRad]
theorem c1_3minus3 : cRad 4 (-3) - 1 = -95/12 := by norm_num [cRad]

theorem ts_quartic_coefficient (v : ℝ) :
    (4*v^2-4)*(4*v^2-36) = 16*(v^2-1)*(v^2-9) := by ring

theorem ts_cubic_correction (q m : ℝ) :
    let v := q-m
    let L := -(q^2-m^2-3)/2
    (4*v^2-4)*(4*v*L+36*m)+(4*v^2-36)*(4*v*(L+2)+4*m)+384*v
      = -16*(m+q)*((q-m)^2-1)*((q-m)^2-9) := by dsimp; ring

theorem critical_points (r a : ℂ) :
    r^2+a^2 = 0 ↔ r=Complex.I*a ∨ r= -Complex.I*a := by
  have hf : r^2+a^2 = (r-Complex.I*a)*(r+Complex.I*a) := by
    calc
      r^2+a^2 = r^2-(Complex.I^2)*a^2 := by simp
      _ = (r-Complex.I*a)*(r+Complex.I*a) := by ring
  rw [hf, mul_eq_zero]
  constructor
  · intro h
    rcases h with h | h
    · left; linear_combination h
    · right; linear_combination h
  · intro h
    rcases h with h | h
    · left; rw [h]; ring
    · right; rw [h]; ring

theorem local_quadratic_coefficient (M a : ℂ) (hM : M ≠ 0) (ha : a ≠ 0) :
    (-2*Complex.I*a)/(2*Complex.I*M*a) = -1/M := by
  field_simp

theorem scaled_wronskian_ratio (a b c d k : ℂ) (hk : k ≠ 0) :
    (k*(a*d-b*c))/(k*(c*d-a*b)) = (a*d-b*c)/(c*d-a*b) := by
  exact mul_div_mul_left _ _ hk

theorem rn_complex_phase_product (P : ℂ) :
    ((-1:ℂ)/2+Complex.I*Real.sqrt 3/2) *
      (-(2*Real.sqrt Real.pi*P/3)*(1+Complex.I*Real.sqrt 3)) =
      4*Real.sqrt Real.pi*P/3 := by
  have h3 : (Real.sqrt 3:ℂ)^2 = 3 := by
    norm_cast
    exact Real.sq_sqrt (by norm_num)
  have hi : Complex.I^2 = -1 := Complex.I_sq
  linear_combination (Real.sqrt Real.pi*P/3)*h3 -
    (Real.sqrt Real.pi*P*(Real.sqrt 3)^2/3)*hi

#print axioms horizon_residues
#print axioms rn_residue_sum
#print axioms rn_ratio_excess
#print axioms rn_ratio_gt_one
#print axioms kerr_gap_positive
#print axioms kerr_gap_identity
#print axioms index_shift_cancellation
#print axioms c1_sum
#print axioms c1_22
#print axioms c1_33
#print axioms c1_44
#print axioms c1_20
#print axioms c1_2minus2
#print axioms c1_3minus3
#print axioms ts_quartic_coefficient
#print axioms ts_cubic_correction
#print axioms critical_points
#print axioms local_quadratic_coefficient
#print axioms scaled_wronskian_ratio
#print axioms rn_complex_phase_product
end GreybodyAudit
#check GreybodyAudit.c1_22
