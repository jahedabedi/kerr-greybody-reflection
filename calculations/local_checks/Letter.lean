import Mathlib.Tactic
import Mathlib.Data.Complex.Basic

namespace Letter

/-- Eliminate the unknown logarithmic power from the two measured secants. -/
theorem decay_rate (B p g₁ g₂ : ℝ) (hg : g₁ ≠ g₂) :
    ((B + p*g₂)*g₁ - (B + p*g₁)*g₂)/(g₁-g₂) = B := by
  apply (div_eq_iff (sub_ne_zero.mpr hg)).2
  ring

/-- Recover the logarithmic power when the exponential rate is also unknown. -/
theorem decay_power (B p g₁ g₂ : ℝ) (hg : g₁ ≠ g₂) :
    ((B + p*g₁) - (B + p*g₂))/(g₁-g₂) = p := by
  apply (div_eq_iff (sub_ne_zero.mpr hg)).2
  ring

/-- Eq. (14) of Keshet and Ben-Meir, with incident amplitude normalized to one. -/
theorem damped_amplitude (H P A : ℂ) (hne : H+P-1 ≠ 0)
    (h : H*A = A+(Complex.I-A)*P) : A = Complex.I*P/(H+P-1) := by
  apply (eq_div_iff hne).2
  linear_combination h

end Letter
