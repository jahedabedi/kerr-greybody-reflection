import Mathlib.Analysis.Complex.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

namespace KerrMatching
abbrev DataPair := ℂ × ℂ

def W (a b : DataPair) : ℂ := a.1*b.2-a.2*b.1

theorem amplitude_identity (a b h : DataPair) (i o : ℂ)
    (h₁ : h.1 = i*a.1+o*b.1) (h₂ : h.2 = i*a.2+o*b.2) :
    W a h = o*W a b ∧ W h b = i*W a b := by
  unfold W
  rw [h₁, h₂]
  constructor <;> ring

theorem wedge_bound (u v : DataPair) (K L : ℝ)
    (u₁ : ‖u.1‖ ≤ K) (u₂ : ‖u.2‖ ≤ K)
    (v₁ : ‖v.1‖ ≤ L) (v₂ : ‖v.2‖ ≤ L) : ‖W u v‖ ≤ 2*K*L := by
  apply (norm_sub_le _ _).trans
  rw [norm_mul, norm_mul]
  have a := mul_le_mul u₁ v₂ (norm_nonneg _) ((norm_nonneg _).trans u₂)
  have b := mul_le_mul u₂ v₁ (norm_nonneg _) ((norm_nonneg _).trans u₁)
  linarith

/-- e bounds each component error, K bounds each reference component. -/
theorem wedge_change (a b da db : DataPair) (K e : ℝ)
    (ha : ‖a.1‖ ≤ K ∧ ‖a.2‖ ≤ K) (hb : ‖b.1‖ ≤ K ∧ ‖b.2‖ ≤ K)
    (hda : ‖da.1‖ ≤ e ∧ ‖da.2‖ ≤ e) (hdb : ‖db.1‖ ≤ e ∧ ‖db.2‖ ≤ e) :
    ‖W (a+da) (b+db) - W a b‖ ≤ 4*K*e+2*e^2 := by
  have id : W (a+da) (b+db) - W a b = W a db + W da b + W da db := by
    simp [W]; ring
  rw [id]
  have hh := norm_add_le (W a db + W da b) (W da db)
  have hh' := norm_add_le (W a db) (W da b)
  linarith [wedge_bound a db K e ha.1 ha.2 hdb.1 hdb.2,
    wedge_bound da b e K hda.1 hda.2 hb.1 hb.2,
    wedge_bound da db e e hda.1 hda.2 hdb.1 hdb.2]

/-- Explicit denominator control and loss in the physical ratio.
N/D is the propagated ratio, k is the limiting model amplitude. -/
theorem ratio_change (N D D₀ k : ℂ) (d : ℝ) (h₀ : D₀ ≠ 0)
    (hD : ‖D-D₀‖ ≤ d) (hN : ‖N-k*D₀‖ ≤ d) (hd : d ≤ ‖D₀‖/2) :
    D ≠ 0 ∧ ‖N/D-k‖ ≤ 2*(1+‖k‖)*d/‖D₀‖ := by
  have hp : 0 < ‖D₀‖ := norm_pos_iff.mpr h₀
  have htriangle := norm_sub_le D (D-D₀)
  rw [sub_sub_cancel] at htriangle
  have hl : ‖D₀‖/2 ≤ ‖D‖ := by linarith
  have hpD : 0 < ‖D‖ := by linarith
  have hnD := norm_pos_iff.mp hpD
  refine ⟨hnD, ?_⟩
  have hi : N/D-k = ((N-k*D₀)-k*(D-D₀))/D := by field_simp; ring
  rw [hi, norm_div, div_le_iff₀ hpD]
  have ht := norm_sub_le (N-k*D₀) (k*(D-D₀))
  rw [norm_mul] at ht
  have hnum : ‖(N-k*D₀)-k*(D-D₀)‖ ≤ (1+‖k‖)*d := by
    nlinarith [mul_le_mul_of_nonneg_left hD (norm_nonneg k)]
  apply hnum.trans
  have he : (1+‖k‖)*d = (2*(1+‖k‖)*d/‖D₀‖)*(‖D₀‖/2) := by field_simp
  rw [he]
  have hdpos := (norm_nonneg (D-D₀)).trans hD
  exact mul_le_mul_of_nonneg_left hl (by positivity)

theorem energy_change (A k : ℂ) (e : ℝ) (h : ‖A-k‖ ≤ e) :
    |‖A‖^2-‖k‖^2| ≤ e*(2*‖k‖+e) := by
  have ha := abs_norm_sub_norm_le A k
  have hd := ha.trans h
  have hu := (abs_le.mp hd).2
  rw [sq_sub_sq, abs_mul, abs_of_nonneg (add_nonneg (norm_nonneg _) (norm_nonneg _))]
  rw [mul_comm (‖A‖ + ‖k‖)]
  exact mul_le_mul hd (by linarith) (by positivity) ((abs_nonneg _).trans hd)

/-- Inward relative integral equation with majorant q and data error eta. -/
theorem inward_control (E q η : ℝ) (hq : q < 1)
    (h : E ≤ η+q*(1+E)) : E ≤ (η+q)/(1-q) := by
  apply (le_div_iff₀ (by linarith : 0 < 1-q)).2
  linarith

theorem matching_balance (U : ℝ) (h : 0 < U) :
    1/U+Real.sqrt (U/U^3) = 2/U := by
  have he : U/U^3 = (1/U)^2 := by field_simp
  rw [he, Real.sqrt_sq (by positivity)]
  ring

/-- From all three input jet bounds directly to the scattering ratio.
The inputs are local Cauchy vectors in one common coordinate and sheet. -/
theorem three_wave_matching (f g h δf δg δh : DataPair) (α β : ℂ) (K e : ℝ)
    (hα : α ≠ 0) (hW : W f g ≠ 0)
    (h₁ : h.1 = α*f.1+β*g.1) (h₂ : h.2 = α*f.2+β*g.2)
    (hf : ‖f.1‖ ≤ K ∧ ‖f.2‖ ≤ K) (hg : ‖g.1‖ ≤ K ∧ ‖g.2‖ ≤ K)
    (hh : ‖h.1‖ ≤ K ∧ ‖h.2‖ ≤ K)
    (ef : ‖δf.1‖ ≤ e ∧ ‖δf.2‖ ≤ e) (eg : ‖δg.1‖ ≤ e ∧ ‖δg.2‖ ≤ e)
    (eh : ‖δh.1‖ ≤ e ∧ ‖δh.2‖ ≤ e)
    (hsmall : 4*K*e+2*e^2 ≤ ‖α*W f g‖/2) :
    W (h+δh) (g+δg) ≠ 0 ∧
    ‖W (f+δf) (h+δh) / W (h+δh) (g+δg) - β/α‖ ≤
      2*(1+‖β/α‖)*(4*K*e+2*e^2)/‖α*W f g‖ := by
  obtain ⟨hn, hd⟩ := amplitude_identity f g h α β h₁ h₂
  have hn' : W f h = β/α*(α*W f g) := by rw [hn]; field_simp
  apply ratio_change _ _ _ _ _ (mul_ne_zero hα hW) _ _ hsmall
  · rw [←hd]
    exact wedge_change h g δh δg K e hh hg eh eg
  · rw [←hn']
    exact wedge_change f h δf δh K e hf hh ef eh

/-- Bounds the potentially growing power in the inward Green kernel on a
straight ray, once the logarithmic rate of that power is below its
exponential decay rate. For the decreasing power one can set k=0. -/
theorem inward_ray_kernel (x t γ k : ℝ) (hx : 0 < x) (ht : x ≤ t)
    (hk : 0 ≤ k) (hmargin : k ≤ γ*x) :
    Real.exp (-γ*(t-x)+k*Real.log (t/x)) ≤ 1 := by
  apply Real.exp_le_one_iff.mpr
  have hp : 0 < t/x := div_pos (lt_of_lt_of_le hx ht) hx
  have hlog := mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hp) hk
  have hprod := mul_le_mul_of_nonneg_right hmargin (sub_nonneg.mpr ht)
  have hdiv : k*(t/x-1) ≤ γ*(t-x) := by
    apply (mul_le_mul_iff_left₀ hx).mp
    field_simp
    nlinarith
  linarith

open MeasureTheory

/-- The singular outer majorant integrated from the matching radius. -/
theorem outer_integral (ν U R : ℝ) (hν : 0 < ν) (hU : 0 < U) (hR : U/ν ≤ R) :
    (∫ t in U/ν..R, 1/(ν*t^2)) ≤ 1/U := by
  have hu : 0 < U/ν := div_pos hU hν
  have hr : 0 < R := hu.trans_le hR
  have hd (t : ℝ) (ht : t ∈ Set.uIcc (U/ν) R) :
      HasDerivAt (fun t : ℝ => (-1/ν)/t) (1/(ν*t^2)) t := by
    rw [Set.uIcc_of_le hR] at ht
    have htp := hu.trans_le ht.1
    convert ((hasDerivAt_const t (-1/ν)).div (hasDerivAt_id t) htp.ne') using 1
    dsimp
    field_simp
    ring
  have hc : ContinuousOn (fun t : ℝ => 1/(ν*t^2)) (Set.uIcc (U/ν) R) := by
    apply continuousOn_const.div (continuousOn_const.mul (continuousOn_id.pow 2))
    intro t ht
    rw [Set.uIcc_of_le hR] at ht
    exact mul_ne_zero hν.ne' (pow_ne_zero _ (hu.trans_le ht.1).ne')
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd hc.intervalIntegrable]
  have he : (-1/ν)/(U/ν) = -1/U := by field_simp
  rw [he]
  have hn : (-1/ν)/R ≤ 0 :=
    div_nonpos_of_nonpos_of_nonneg (div_nonpos_of_nonpos_of_nonneg (by norm_num) hν.le) hr.le
  rw [show (-1:ℝ)/U = -(1/U) by ring, sub_neg_eq_add]
  exact add_le_of_nonpos_left hn

/-- For t >= 1 the inner majorant t^(-1/2)+t^(-3/2)
is at most 2/sqrt(t). Its integral is bounded by 4 sqrt(U). -/
theorem inner_integral (T U : ℝ) (hT : 1 ≤ T) (hU : T ≤ U) :
    (∫ t in T..U, (1+1/t)/Real.sqrt t) ≤ 4*Real.sqrt U := by
  have htpos (t : ℝ) (ht : t ∈ Set.uIcc T U) : 0 < t := by
    rw [Set.uIcc_of_le hU] at ht
    linarith [ht.1]
  have hc : ContinuousOn (fun t : ℝ => 2/Real.sqrt t) (Set.uIcc T U) :=
    continuousOn_const.div Real.continuous_sqrt.continuousOn (fun t ht =>
      (Real.sqrt_pos.2 (htpos t ht)).ne')
  have hc' : ContinuousOn (fun t : ℝ => (1+1/t)/Real.sqrt t) (Set.uIcc T U) := by
    apply ContinuousOn.div _ Real.continuous_sqrt.continuousOn (fun t ht =>
      (Real.sqrt_pos.2 (htpos t ht)).ne')
    exact continuousOn_const.add (continuousOn_const.div continuousOn_id (fun t ht => (htpos t ht).ne'))
  have hm := intervalIntegral.integral_mono_on (μ := volume) hU hc'.intervalIntegrable
    hc.intervalIntegrable (fun t ht => by
      have ht1 := hT.trans ht.1
      have hs : 0 < t := by linarith
      have hi : 1/t ≤ 1 := (div_le_iff₀ hs).2 (by linarith)
      exact div_le_div_of_nonneg_right (by linarith) (Real.sqrt_nonneg t))
  have hd (t : ℝ) (ht : t ∈ Set.uIcc T U) :
      HasDerivAt (fun t : ℝ => 4*Real.sqrt t) (2/Real.sqrt t) t := by
    convert (Real.hasDerivAt_sqrt (htpos t ht).ne').const_mul 4 using 1
    ring
  apply hm.trans
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd hc.intervalIntegrable]
  linarith [Real.sqrt_nonneg T]

end KerrMatching
