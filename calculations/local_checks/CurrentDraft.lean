import GreybodyAudit
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Inverse
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Deriv
import Mathlib.Analysis.Calculus.Deriv.MeanValue

namespace CurrentDraft
open Real Filter

noncomputable def h (j : ℝ) := √(1-j^2)
noncomputable def depth (j : ℝ) := 3*π/2+j+arccos j/h j
noncomputable def tailT (M j : ℝ) := 1/(4*M*depth j)
noncomputable def hawkingT (M j : ℝ) := h j/(4*π*M*(1+h j))

/-- Ordering of the two supplied formulas on their full physical domain. -/
theorem scale_order (M j : ℝ) (hM : 0 < M) (hj : 0 < j) (hj1 : j < 1) :
    hawkingT M j < tailT M j := by
  have hb : 0 < h j := Real.sqrt_pos.2 (by nlinarith)
  have hd : 0 < depth j := by
    unfold depth
    have ha := Real.arccos_nonneg j
    positivity
  have hg := GreybodyAudit.kerr_gap_positive (arcsin j) (arcsin_pos.2 hj)
  rw [cos_arcsin, sin_arcsin (by linarith) (le_of_lt hj1)] at hg
  change 0 < π/2*(1-h j)+arcsin j-j*h j at hg
  have ident := GreybodyAudit.kerr_gap_identity (h j) j (arcsin j) hb.ne'
  have ha : 0 < h j * (π*(1+1/h j) - depth j) := by
    simpa only [depth, arccos_eq_pi_div_two_sub_arcsin, ident] using hg
  have hb' : h j * (π*(1+1/h j)-depth j) = π*(1+h j)-h j*depth j := by
    field_simp; ring
  rw [hb'] at ha
  unfold hawkingT tailT
  apply (div_lt_div_iff₀ (by positivity) (by positivity)).2
  nlinarith [mul_pos hM ha]

theorem static_depth : depth 0 = 2*π := by
  norm_num [depth,h, Real.arccos_zero]; ring

/-- Given the arguments of the two logarithms on the exterior sheet. -/
theorem phase_depth (M j b a : ℝ) :
    -M*j+M*(1+1/b)*(-3*π/4-a/2)-M*(1/b-1)*(-3*π/4+a/2)
    = -M*(3*π/2+j+a/b) := by ring

theorem corot_index (m : ℚ) : (-2:ℚ)/2-((m-3)-m)/4 = -1/4 := by ring

theorem corot_c1 (m : ℚ) : GreybodyAudit.cRad (m-3) m = 5*m-83/12 := by
  unfold GreybodyAudit.cRad; ring

theorem adjacent_c1 (m : ℚ) :
    GreybodyAudit.cRad (m+1-3) (m+1)-GreybodyAudit.cRad (m-3) m = 5 := by
  rw [corot_c1, corot_c1]; ring

theorem prefactor_step (m j a b : ℝ) :
    4*(j*(m+1)*a/(2*b)-j*m*a/(2*b)) = 2*j*a/b := by ring

/-- Common nonzero frequency factor, positive prefactors, arbitrary vanishing relative errors. -/
theorem adjacent_limit (f u v : ℝ → ℝ) (p q : ℝ)
    (hn : ∀ w, f w ≠ 0) (hp : p ≠ 0)
    (hu : Tendsto u atTop (nhds 1)) (hv : Tendsto v atTop (nhds 1)) :
    Tendsto (fun w => (q*f w*v w)/(p*f w*u w)) atTop (nhds (q/p)) := by
  have ht := (tendsto_const_nhds (x := q)).mul hv
  have hb := (tendsto_const_nhds (x := p)).mul hu
  have hh := ht.div hb (by simpa using hp)
  simp only [mul_one] at hh
  apply hh.congr
  intro w
  change q*v w/(p*u w) = q*f w*v w/(p*f w*u w)
  simp only [mul_right_comm _ (f w)]; exact (mul_div_mul_right _ _ (hn w)).symm

theorem log_double_ratio (x y z : ℝ) (hx : 0 < x) (hy : 0 < y) (hz : 0 < z) :
    log (z/y)-log (y/x) = log (z*x/y^2) := by
  rw [log_div hz.ne' hy.ne',log_div hy.ne' hx.ne',
      log_div (mul_ne_zero hz.ne' hx.ne') (pow_ne_zero 2 hy.ne'),log_mul hz.ne' hx.ne',log_pow]
  push_cast; ring

theorem double_first_order (u v c : ℝ → ℝ) (A : ℝ)
    (hu : Tendsto (fun w => c w * (u w-A)) atTop (nhds 5))
    (hv : Tendsto (fun w => c w * (v w-A)) atTop (nhds 5)) :
    Tendsto (fun w => c w*(v w-u w)) atTop (nhds 0) := by
  have hh := hv.sub hu
  rw [sub_self] at hh
  apply hh.congr
  intro w
  change c w*(v w-A)-c w*(u w-A)=_
  ring

/-- Change of independent variable applied to the truncated local potential. -/
theorem whittaker_scaling (w z k : ℂ) (hw : w ≠ 0) (hz : z ≠ 0) :
  let d := z/(2*Complex.I*w)
  (w^2+2*Complex.I*k*w/d+3/(16*d^2))/(2*Complex.I*w)^2 =
    -1/4+k/z+(1/4-(1/4)^2)/z^2 := by
  dsimp
  field_simp [Complex.I_ne_zero]
  ring_nf; simp [Complex.I_sq]

/-- Exact elimination of the normalized, complex monodromy amplitudes. -/
theorem monodromy (x y R T : ℂ) (hd : x+y-1 ≠ 0)
    (hr : x*R=R+(Complex.I-R)*y) (ht : T=1+Complex.I*R) :
    R=Complex.I*y/(x+y-1) ∧ T=(x-1)/(x+y-1) := by
  have hR : R*(x+y-1)=Complex.I*y := by linear_combination hr
  constructor
  · exact (eq_div_iff hd).2 hR
  · apply (eq_div_iff hd).2
    rw [ht]
    linear_combination Complex.I * hR + y * Complex.I_sq

/-- Eq. 15 in positive exponential variables a,b,X. -/
noncomputable def throat (a b X : ℝ) := (1+a)/(1+b)*(X+b)/(X+a)
theorem threshold (a b : ℝ) (ha : 0 < a) (hb : 0 < b) : throat a b 1 = 1 := by
  unfold throat; field_simp
theorem throat_slope (a b X : ℝ) (ha : 0 < a) (hab : a < b) (hx : 0 < X) :
    0 < X*(b-a)/((X+b)*(X+a)) ∧ X*(b-a)/((X+b)*(X+a)) < 1 := by
  have hb : 0 < b := by linarith
  have hp : 0 < b-a := sub_pos.mpr hab
  constructor
  · positivity
  · apply (div_lt_one (by positivity)).2
    nlinarith [mul_pos ha hb,mul_pos hx ha,sq_nonneg X]

theorem dominant_flux (M a w : ℝ) (hM : M ≠ 0) (ha : a ≠ 0) (hw : w ≠ 0) :
    (144*M^2*w^2)/(256*w^8)*(4*π)*(2*w)*(2*M*a)^4/((2*a)^14*(2*M))
    = 9*π/(4096*(a/M)^10*(M*w)^5) := by field_simp; ring

theorem inner_static (y : ℂ) (hy : y ≠ 0) :
    (y^2/4+3*Complex.I)/(Complex.I*y)^2 =
      -1/4+(3/2)/(Complex.I*y^2/2) := by
  field_simp [Complex.I_ne_zero]; ring_nf; simp [Complex.I_sq]

theorem stationary_residual (P P' P'' : ℝ) :
    (-(1/2:ℝ)*P''/P + (3/4:ℝ)*P'^2/P^2)
    = 3/4*(P'/P)^2 - P''/(2*P) := by ring

open scoped Topology

theorem angular_depth (j : ℝ) (hj : 0 < j) (hj1 : j < 1) :
    depth j = 3*π/2 + cos (arccos j) + arccos j / sin (arccos j) := by
  rw [cos_arccos (by linarith) (by linarith),sin_arccos]; rfl

theorem extremal_scale_angle (M : ℝ) (hm : 0 < M) :
    Tendsto (fun t : ℝ => 1/(4*M*(3*π/2 + cos t + t/sin t)))
      (𝓝[≠] 0) (𝓝 (1/(4*M*(3*π/2+2)))) := by
  have hs : Tendsto (fun t : ℝ => sin t / t) (𝓝[≠] 0) (𝓝 1) := by
    simpa [smul_eq_mul,div_eq_inv_mul] using (Real.hasDerivAt_sin 0).tendsto_slope_zero
  have hr : Tendsto (fun t : ℝ => t / sin t) (𝓝[≠] 0) (𝓝 1) := by
    simpa using hs.inv₀ (by norm_num : (1:ℝ) ≠ 0)
  have hc : Tendsto cos (𝓝[≠] (0:ℝ)) (𝓝 1) := by
    simpa using (Real.continuous_cos.continuousAt (x := 0)).tendsto.mono_left nhdsWithin_le_nhds
  have hden := (tendsto_const_nhds (x := 4*M)).mul
      (((tendsto_const_nhds (x := 3*π/2)).add hc).add hr)
  convert (tendsto_const_nhds (x := (1:ℝ))).div hden (by positivity) using 1 <;> ring_nf

theorem nh_derivative (a b X : ℝ) (ha : 0 < a) (hb : 0 < b) (hx : 0 < X) :
    HasDerivAt (throat a b) (((1+a)/(1+b))*(a-b)/(X+a)^2) X := by
  have hd := (((hasDerivAt_id X).add_const b).const_mul ((1+a)/(1+b))).div
      ((hasDerivAt_id X).add_const a) (by dsimp; positivity)
  convert hd using 1 <;> dsimp [throat] <;> ring

/-- Since X=exp((ω-mΩ_H)/T_H), this is the normalized physical log slope. -/
theorem scaled_log_slope (a b X : ℝ) (ha : 0 < a) (hb : 0 < b) (hx : 0 < X) :
    -X * deriv (fun t => log (throat a b t)) X =
      X*(b-a)/((X+b)*(X+a)) := by
  have hv : 0 < throat a b X := by unfold throat; positivity
  rw [((nh_derivative a b X ha hb hx).log hv.ne').deriv]
  unfold throat
  field_simp
  <;> ring

theorem upper_band_edge (a b : ℝ) (ha : 0 < a) (hb : 0 < b) :
    b*(b-a)/((b+b)*(b+a)) = (b-a)/(2*(b+a)) := by
  field_simp
  <;> ring

/-- The squared modulus of a two-term amplitude at opposite relative phases.
Here U,V are 1+|u|²,1+|v|², and p,q are the real parts of u,v. -/
theorem antipodal_flux_difference (U V p q : ℝ) (hp : V+2*q ≠ 0) (hm : V-2*q ≠ 0) :
    (U+2*p)/(V+2*q)-(U-2*p)/(V-2*q) =
      4*(p*V-q*U)/((V+2*q)*(V-2*q)) := by
  field_simp
  <;> ring

/-- For s=-2 at extremality the TS polynomial factorizes at the critical frequency. -/
theorem critical_flux_factorization (m d : ℝ) :
    let L := m^2-(3/2:ℝ)^2-d^2
    let P := fun u : ℝ => (u^2+1/4)*(u^2+9/4)
    ((L+2)^2+m^2)*(L^2+9*m^2) = P (m+d)*P (m-d) := by
  dsimp
  ring

/-- Bounds at outgoing constructive and destructive interference, for 0 ≤ i < o < 1.
The incoming modulus lies between 1-i and 1+i for every phase. -/
theorem separated_throat_phases (o i : ℝ) (hi : 0 ≤ i) (hio : i < o) (ho : o < 1) :
    ((1-o)/(1-i))^2 < 1 ∧ 1 < ((1+o)/(1+i))^2 := by
  have hminus : 0 < (1-o)/(1-i) := div_pos (by linarith) (by linarith)
  have hl : (1-o)/(1-i) < 1 := (div_lt_one (by linarith)).2 (by linarith)
  have hh : 1 < (1+o)/(1+i) := (one_lt_div (by linarith)).2 (by linarith)
  constructor
  · nlinarith [mul_pos (sub_pos.mpr hl) (show 0 < 1+(1-o)/(1-i) by linarith)]
  · nlinarith [mul_pos (sub_pos.mpr hh) (show 0 < (1+o)/(1+i)+1 by linarith)]

/-- Distinct limiting fluxes along two positive near-extremal sequences rule out a common limit. -/
theorem two_phase_limit (f : ℝ → ℝ) (u v : ℕ → ℝ) (A B : ℝ) (hab : A ≠ B)
    (hu : Tendsto u atTop (𝓝[>] 0)) (hv : Tendsto v atTop (𝓝[>] 0))
    (hA : Tendsto (f ∘ u) atTop (𝓝 A)) (hB : Tendsto (f ∘ v) atTop (𝓝 B)) :
    ¬ ∃ L : ℝ, Tendsto f (𝓝[>] 0) (𝓝 L) := by
  rintro ⟨L,hL⟩
  exact hab ((tendsto_nhds_unique hA (hL.comp hu)).trans
    (tendsto_nhds_unique (hL.comp hv) hB))

/-- Multiplier-free algebra of the coalescence scaling, for y ≠ 0. -/
theorem inner_potential (y rho : ℂ) (hy : y ≠ 0) :
    ((y^2+rho^2)^2 - 12*rho*y + 12*Complex.I*y^2 - 4*Complex.I*rho^2)/(4*y^2)
    = y^2/4+rho^2/2+3*Complex.I-3*rho/y+(rho^4-4*Complex.I*rho^2)/(4*y^2) := by
  field_simp; ring

/-- In the angle parametrization of the physical interval, D decreases with angle. -/
theorem depth_anti_angle :
    StrictAntiOn (fun t : ℝ => 3*π/2 + cos t + t/sin t) (Set.Ioc 0 (π/2)) := by
  apply strictAntiOn_of_deriv_neg (convex_Ioc _ _)
  · apply (continuousOn_const.add continuous_cos.continuousOn).add
    apply continuousOn_id.div continuous_sin.continuousOn
    intro t ht
    exact (sin_pos_of_pos_of_lt_pi ht.1 (by linarith [ht.2, pi_pos])).ne'
  · intro t ht
    rw [interior_Ioc] at ht
    have hs := sin_pos_of_pos_of_lt_pi ht.1 (by linarith [ht.2, pi_pos])
    have hc := cos_pos_of_mem_Ioo (x := t) ⟨by linarith [ht.1,pi_pos],ht.2⟩
    have hd := ((Real.hasDerivAt_cos t).const_add (3*π/2)).add
      ((hasDerivAt_id t).div (Real.hasDerivAt_sin t) hs.ne')
    change deriv ((fun x : ℝ => 3*π/2 + cos x) + id / sin) t < 0
    rw [hd.deriv]
    change -sin t + (1*sin t-t*cos t)/(sin t)^2 < 0
    have ht2 := sin_lt (show 0 < 2*t by linarith [ht.1])
    rw [sin_two_mul] at ht2
    have hg : sin t*cos t-t < 0 := by linarith
    have he : -sin t + (1*sin t-t*cos t)/(sin t)^2 =
        cos t*(sin t*cos t-t)/(sin t)^2 := by
      field_simp
      nlinarith [congrArg (fun v : ℝ => sin t*v) (sin_sq_add_cos_sq t)]
    rw [he]
    exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hc hg) (sq_pos_of_pos hs)

theorem depth_gt_static (j : ℝ) (hj : 0 < j) (hj1 : j < 1) : 2*π < depth j := by
  have hp := arccos_pos.2 hj1
  have hlt : arccos j < π/2 := by
    rw [arccos_eq_pi_div_two_sub_arcsin]; linarith [arcsin_pos.2 hj]
  have hh := depth_anti_angle (show arccos j ∈ Set.Ioc 0 (π/2) from ⟨hp,hlt.le⟩)
      (show π/2 ∈ Set.Ioc 0 (π/2) from ⟨pi_div_two_pos,le_rfl⟩) hlt
  rw [angular_depth j hj hj1]
  simp only [cos_pi_div_two,sin_pi_div_two,div_one,add_zero] at hh
  linarith

/-- The finite (2,2) Weber contribution from the listed rational Taylor jets.
The derivation of these jet values from the radial ODE is independently tested in weber.py. -/
theorem weber22_finite (a : ℂ) (ha : a ≠ 0) :
    let i := Complex.I
    let A := (1+i)*(2*a-i)/(12*a)
    let B := -(1+i)*(a-5*i)/(6*a)
    let C := i*(7*a^2-7*i*a-4)/(72*a^2)
    let E := -i*(a^2+17*i*a+11)/(72*a^2)
    (-B^2/4-(E-A*B)/2+(2*C-3*A^2)/2) =
      -i*(a^2-19*i*a-22)/(48*a^2) := by
  dsimp
  field_simp
  ring_nf
  simp [Complex.I_sq, pow_succ] <;> ring

end CurrentDraft
