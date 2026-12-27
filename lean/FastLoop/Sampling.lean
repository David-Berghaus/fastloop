import Mathlib.Probability.Independence.Basic
import Mathlib.Probability.Distributions.Exponential
import Mathlib.Data.Prod.Lex
import Mathlib.MeasureTheory.Function.SpecialFunctions.Basic

open MeasureTheory ProbabilityTheory Set
open scoped BigOperators ENNReal

namespace FastLoop

noncomputable section

variable {V : Type} [LinearOrder V]

/-- Smaller keys rank first: larger score, then smaller vocabulary index. -/
def scoreKey (scores : V → ℝ) (v : V) : ℝ ×ₗ V :=
  toLex (-scores v, v)

omit [LinearOrder V] in
theorem scoreKey_injective (scores : V → ℝ) : Function.Injective (scoreKey scores) :=
  fun _ _ h => congrArg (fun k => (ofLex k).2) h

/-- The maximizer on a nonempty support, with deterministic vocabulary tie-breaking. -/
def winner (S : Finset V) (hS : S.Nonempty) (scores : V → ℝ) : V :=
  (Finset.exists_min_image S (scoreKey scores) hS).choose

theorem winner_spec (S : Finset V) (hS : S.Nonempty) (scores : V → ℝ) :
    winner S hS scores ∈ S ∧
      ∀ u ∈ S, scoreKey scores (winner S hS scores) ≤ scoreKey scores u :=
  (Finset.exists_min_image S (scoreKey scores) hS).choose_spec

theorem winner_eq_iff (S : Finset V) (hS : S.Nonempty) (scores : V → ℝ) (v : V) :
    winner S hS scores = v ↔ v ∈ S ∧ ∀ u ∈ S, scoreKey scores v ≤ scoreKey scores u := by
  constructor
  · rintro rfl
    exact winner_spec S hS scores
  · rintro ⟨hv, h⟩
    obtain ⟨hw, hwMin⟩ := winner_spec S hS scores
    exact scoreKey_injective scores (le_antisymm (hwMin v hv) (h _ hw))

theorem measurableSet_winner {Ω : Type*} [MeasurableSpace Ω]
    (S : Finset V) (hS : S.Nonempty) (scores : Ω → V → ℝ)
    (hm : ∀ v, Measurable (fun ω => scores ω v)) (v : V) :
    MeasurableSet {ω | winner S hS (scores ω) = v} := by
  by_cases hv : v ∈ S
  · have eq : {ω | winner S hS (scores ω) = v} =
        ⋂ u : S, {ω | -scores ω v < -scores ω u} ∪
          ({ω | -scores ω v = -scores ω u} ∩ {ω : Ω | v ≤ (u : V)}) := by
      ext ω
      simp [winner_eq_iff, hv, scoreKey, Prod.Lex.toLex_le_toLex]
    rw [eq]
    exact MeasurableSet.iInter fun u =>
      (measurableSet_lt (hm v).neg (hm u).neg).union
        ((measurableSet_eq_fun (hm v).neg (hm u).neg).inter (by
          by_cases h : v ≤ (u : V) <;> simp [h]))
  · have eq : {ω | winner S hS (scores ω) = v} = ∅ := by
      ext ω
      simp [winner_eq_iff, hv]
    rw [eq]
    exact MeasurableSet.empty

/-- Standard Gumbel as the law of minus the logarithm of a rate-one exponential. -/
def standardGumbel : Measure ℝ :=
  (expMeasure 1).map (fun x => -Real.log x)

def IsStandardGumbel {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) (g : Ω → ℝ) : Prop :=
  μ.map g = standardGumbel

instance : IsProbabilityMeasure standardGumbel where
  measure_univ := by
    have prob := isProbabilityMeasureExponential (r := 1) zero_lt_one
    rw [standardGumbel, Measure.map_apply Real.measurable_log.neg MeasurableSet.univ,
      preimage_univ, measure_univ]

private theorem exponential_pos_ae : ∀ᵐ x ∂expMeasure 1, 0 < x := by
  have prob := isProbabilityMeasureExponential (r := 1) zero_lt_one
  have zero : expMeasure 1 (Iic 0) = 0 := by
    change volume.withDensity (exponentialPDF 1) (Iic 0) = 0
    rw [withDensity_apply _ measurableSet_Iic, lintegral_exponentialPDF_eq_antiDeriv zero_lt_one]
    simp
  rw [ae_iff]
  simpa only [not_lt] using zero

theorem standardGumbel_singleton (x : ℝ) : standardGumbel {x} = 0 := by
  rw [standardGumbel, Measure.map_apply Real.measurable_log.neg (measurableSet_singleton x)]
  have preimage : (fun t : ℝ => -Real.log t) ⁻¹' ({x} : Set ℝ) =ᵐ[expMeasure 1]
      ({Real.exp (-x)} : Set ℝ) := by
    filter_upwards [exponential_pos_ae] with t ht
    apply propext
    change -Real.log t = x ↔ t = Real.exp (-x)
    constructor
    · intro h
      rw [← h, neg_neg, Real.exp_log ht]
    · intro h
      rw [h, Real.log_exp, neg_neg]
  rw [measure_congr preimage]
  exact withDensity_absolutelyContinuous volume (exponentialPDF 1) (by simp)

theorem standardGumbel_Iio (x : ℝ) :
    standardGumbel (Iio x) = ENNReal.ofReal (Real.exp (-Real.exp (-x))) := by
  have prob := isProbabilityMeasureExponential (r := 1) zero_lt_one
  rw [standardGumbel, Measure.map_apply Real.measurable_log.neg measurableSet_Iio]
  have preimage : (fun t : ℝ => -Real.log t) ⁻¹' Iio x =ᵐ[expMeasure 1]
      Ioi (Real.exp (-x)) := by
    filter_upwards [exponential_pos_ae] with t ht
    apply propext
    change -Real.log t < x ↔ Real.exp (-x) < t
    calc
      -Real.log t < x ↔ -x < Real.log t := by constructor <;> intro h <;> linarith
      _ ↔ Real.exp (-x) < Real.exp (Real.log t) := Real.exp_lt_exp.symm
      _ ↔ Real.exp (-x) < t := by rw [Real.exp_log ht]
  rw [measure_congr preimage, ← compl_Iic, measure_compl measurableSet_Iic (measure_ne_top _ _),
    measure_univ]
  have cdfValue : expMeasure 1 (Iic (Real.exp (-x))) =
      ENNReal.ofReal (1 - Real.exp (-Real.exp (-x))) := by
    change volume.withDensity (exponentialPDF 1) (Iic (Real.exp (-x))) = _
    rw [withDensity_apply _ measurableSet_Iic, lintegral_exponentialPDF_eq_antiDeriv zero_lt_one]
    simp [le_of_lt (Real.exp_pos (-x))]
  rw [cdfValue, ← ENNReal.ofReal_one, ← ENNReal.ofReal_sub]
  · congr 1
    ring
  · exact sub_nonneg.mpr (Real.exp_le_one_iff.mpr (neg_nonpos.mpr (Real.exp_pos _).le))

/-- The usual standard Gumbel CDF. -/
theorem standardGumbel_Iic (x : ℝ) :
    standardGumbel (Iic x) = ENNReal.ofReal (Real.exp (-Real.exp (-x))) := by
  rw [← Iio_union_right, measure_union (by simp [Set.disjoint_left]; intro a h; exact ne_of_lt h) (measurableSet_singleton x),
    standardGumbel_singleton, add_zero, standardGumbel_Iio]

private theorem measurable_exp_neg (c : ℝ) :
    Measurable (fun x : ℝ => ENNReal.ofReal (Real.exp (-(c * x)))) :=
  (measurable_const.mul measurable_id).neg.exp.ennreal_ofReal

private theorem gumbel_lintegral (c : ℝ) (hc : 0 ≤ c) :
    (∫⁻ x, ENNReal.ofReal (Real.exp (-(c * Real.exp (-x)))) ∂standardGumbel) =
      ENNReal.ofReal (1 / (1 + c)) := by
  have hrate : 0 < 1 + c := by positivity
  have hm : Measurable (fun x : ℝ => ENNReal.ofReal (Real.exp (-(c * Real.exp (-x))))) :=
    (measurable_exp_neg c).comp measurable_id.neg.exp
  rw [standardGumbel, lintegral_map hm Real.measurable_log.neg]
  calc
    _ = ∫⁻ x, ENNReal.ofReal (Real.exp (-(c * x))) ∂expMeasure 1 := by
      apply lintegral_congr_ae
      filter_upwards [exponential_pos_ae] with x hx
      simp [Real.exp_log hx]
    _ = ∫⁻ x, exponentialPDF (1 + c) x * ENNReal.ofReal (1 / (1 + c)) := by
      change (∫⁻ x, ENNReal.ofReal (Real.exp (-(c * x)))
        ∂volume.withDensity (exponentialPDF 1)) = _
      rw [lintegral_withDensity_eq_lintegral_mul _ _
        (measurable_exp_neg c)]
      · apply lintegral_congr
        intro x
        change exponentialPDF 1 x * ENNReal.ofReal (Real.exp (-(c*x))) =
          exponentialPDF (1+c) x * ENNReal.ofReal (1/(1+c))
        by_cases hx : 0 ≤ x
        · simp only [exponentialPDF_of_nonneg hx, one_mul]
          rw [← ENNReal.ofReal_mul (Real.exp_pos (-x)).le,
            ← ENNReal.ofReal_mul (show 0 ≤ (1+c) * Real.exp (-((1+c)*x)) by positivity),
            ← Real.exp_add]
          congr 1
          have eq : -x + -(c * x) = -((1+c) * x) := by ring
          rw [eq]
          field_simp
        · simp [exponentialPDF_of_neg (lt_of_not_ge hx)]
      · exact (measurable_exponentialPDFReal 1).ennreal_ofReal
    _ = _ := by
      have hp : Measurable (exponentialPDF (1+c)) :=
        (measurable_exponentialPDFReal (1+c)).ennreal_ofReal
      rw [lintegral_mul_const _ hp, lintegral_exponentialPDF_eq_one hrate, one_mul]

omit [LinearOrder V] in
private theorem score_tie_null {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω)
    [IsProbabilityMeasure μ] (s : V → ℝ) (g : V → Ω → ℝ) (u v : V)
    (hm : ∀ i, Measurable (g i)) (hi : iIndepFun g μ)
    (hg : IsStandardGumbel μ (g v)) (hne : u ≠ v) :
    μ {ω | s u + g u ω = s v + g v ω} = 0 := by
  let A := {p : ℝ × ℝ | s u + p.1 = s v + p.2}
  have hA : MeasurableSet A :=
    measurableSet_eq_fun (measurable_const.add measurable_fst) (measurable_const.add measurable_snd)
  have law := (indepFun_iff_map_prod_eq_prod_map_map (hm u).aemeasurable
    (hm v).aemeasurable).mp (hi.indepFun hne)
  change μ ((fun ω => (g u ω, g v ω)) ⁻¹' A) = 0
  rw [← Measure.map_apply ((hm u).prodMk (hm v)) hA, law, hg, Measure.prod_apply hA]
  have fiber (x : ℝ) : Prod.mk x ⁻¹' A = {s u + x - s v} := by
    ext t
    change s u + x = s v + t ↔ t = s u + x - s v
    constructor <;> intro h <;> linarith
  simp_rw [fiber, standardGumbel_singleton, lintegral_zero]

/-- Finite Gumbel-max, including absence of score ties. -/
theorem gumbelMax {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
    (S : Finset V) (hS : S.Nonempty) (s : V → ℝ) (g : V → Ω → ℝ)
    (hm : ∀ v, Measurable (g v)) (hi : iIndepFun g μ)
    (hg : ∀ v ∈ S, IsStandardGumbel μ (g v)) :
    (∀ v ∈ S, μ {ω | winner S hS (fun u => s u + g u ω) = v} =
      ENNReal.ofReal (Real.exp (s v) / ∑ u ∈ S, Real.exp (s u))) ∧
    (∀ u ∈ S, ∀ v ∈ S, u ≠ v → μ {ω | s u + g u ω = s v + g v ω} = 0) := by
  have tie u (_ : u ∈ S) v (hv : v ∈ S) (huv : u ≠ v) :=
    score_tie_null μ s g u v hm hi (hg v hv) huv
  refine ⟨?_, tie⟩
  intro v hv
  let R := S.erase v
  let others (ω : Ω) (u : R) := g u ω
  let win := {p : ℝ × (R → ℝ) | ∀ u : R, p.2 u < s v + p.1 - s u}
  have hwin : MeasurableSet win := by
    have eq : win = ⋂ u : R, {p : ℝ × (R → ℝ) | p.2 u < s v + p.1 - s u} := by
      ext p
      simp [win]
    rw [eq]
    exact MeasurableSet.iInter fun u =>
      measurableSet_lt ((measurable_pi_apply u).comp measurable_snd)
        ((measurable_const.add measurable_fst).sub measurable_const)
  have agree : {ω | winner S hS (fun u => s u + g u ω) = v} =ᵐ[μ]
      (fun ω => (g v ω, others ω)) ⁻¹' win := by
    have ht : ∀ᵐ ω ∂μ, ∀ u : R, s u + g u ω ≠ s v + g v ω := by
      rw [ae_all_iff]
      intro u
      rw [ae_iff]
      have hu := Finset.mem_erase.mp u.property
      simpa using tie u hu.2 v hv hu.1
    filter_upwards [ht] with ω ht
    apply propext
    change winner S hS (fun u => s u + g u ω) = v ↔
      ∀ u : R, g u ω < s v + g v ω - s u
    simp only [ winner_eq_iff, hv, true_and, scoreKey, Prod.Lex.toLex_le_toLex,
      neg_lt_neg_iff, neg_inj]
    constructor
    · intro h u
      rcases h u (Finset.mem_of_mem_erase u.property) with lt | ⟨eq, _⟩
      · linarith
      · exact (ht u eq.symm).elim
    · intro h u hu
      by_cases eq : u = v
      · subst u
        exact Or.inr ⟨rfl, le_rfl⟩
      · have lt := h ⟨u, Finset.mem_erase.mpr ⟨eq, hu⟩⟩
        exact Or.inl (by linarith)
  have hothers : Measurable others := measurable_pi_lambda _ fun u => hm u
  have hdis : Disjoint ({v} : Finset V) R := by simp [R]
  have indep : IndepFun (g v) others μ :=
    (hi.indepFun_finset {v} R hdis hm).comp
      (measurable_pi_apply (⟨v, Finset.mem_singleton_self v⟩ : ↥({v} : Finset V))) measurable_id
  have pairLaw := (indepFun_iff_map_prod_eq_prod_map_map (hm v).aemeasurable
    hothers.aemeasurable).mp indep
  have othersLaw : μ.map others = Measure.pi (fun _ : R => standardGumbel) := by
    have restricted := hi.precomp (g := fun u : R => (u : V)) Subtype.val_injective
    rw [(iIndepFun_iff_map_fun_eq_pi_map (fun u : R => (hm u).aemeasurable)).mp restricted]
    congr 1
    funext u
    exact hg u (Finset.mem_of_mem_erase u.property)
  rw [measure_congr agree, ← Measure.map_apply ((hm v).prodMk hothers) hwin, pairLaw,
    hg v hv, othersLaw, Measure.prod_apply hwin]
  let c := ∑ u ∈ R, Real.exp (s u - s v)
  have hc : 0 ≤ c := Finset.sum_nonneg fun _ _ => (Real.exp_pos _).le
  have fiber (x : ℝ) : Prod.mk x ⁻¹' win = univ.pi (fun u : R => Iio (s v + x - s u)) := by
    ext f
    simp [win, Set.mem_pi]
  have eval (x : ℝ) :
      (Measure.pi (fun _ : R => standardGumbel)) (Prod.mk x ⁻¹' win) =
        ENNReal.ofReal (Real.exp (-(c * Real.exp (-x)))) := by
    rw [fiber, Measure.pi_pi]
    simp only [standardGumbel_Iio]
    rw [← ENNReal.ofReal_prod_of_nonneg (fun _ _ => (Real.exp_pos _).le),
      ← Real.exp_sum, Finset.sum_neg_distrib]
    congr 3
    simp only [c]
    rw [Finset.sum_subtype R (fun _ => Iff.rfl), Finset.sum_mul]
    apply Finset.sum_congr rfl
    intro u _
    rw [← Real.exp_add]
    congr 1
    ring
  simp_rw [eval]
  rw [gumbel_lintegral c hc]
  congr 1
  have denom : ∑ u ∈ S, Real.exp (s u) = Real.exp (s v) * (1 + c) := by
    rw [← Finset.sum_erase_add S _ hv, mul_add, mul_one]
    unfold c R
    rw [Finset.mul_sum]
    simp_rw [← Real.exp_add, show ∀ u, s v + (s u - s v) = s u from fun u => by ring]
    ring
  rw [denom]
  field_simp [ne_of_gt (Real.exp_pos (s v)), show 1 + c ≠ 0 by positivity]

/-- Preconditions for top-p sampling. -/
structure SamplingParams where
  temperature : ℝ
  threshold : ℝ
  temperature_pos : 0 < temperature
  threshold_pos : 0 < threshold
  threshold_le_one : threshold ≤ 1

variable [Fintype V] [Nonempty V]

def scaled (q : SamplingParams) (z : V → ℝ) (v : V) : ℝ :=
  z v / q.temperature

/-- A token is in the smallest prefix reaching the threshold exactly when the
    mass of the tokens strictly before it is still below the threshold. The
    common softmax denominator is cleared on both sides. -/
def nucleus (q : SamplingParams) (z : V → ℝ) : Finset V :=
  Finset.univ.filter fun v =>
    (∑ u ∈ Finset.univ.filter (fun u => scoreKey (scaled q z) u < scoreKey (scaled q z) v),
      Real.exp (scaled q z u)) < q.threshold * ∑ u, Real.exp (scaled q z u)

theorem nucleus_nonempty (q : SamplingParams) (z : V → ℝ) : (nucleus q z).Nonempty := by
  obtain ⟨v, _, hv⟩ := Finset.exists_min_image Finset.univ (scoreKey (scaled q z))
    Finset.univ_nonempty
  have empty : Finset.univ.filter (fun u => scoreKey (scaled q z) u <
      scoreKey (scaled q z) v) = ∅ := by
    ext u
    simp [not_lt_of_ge (hv u (Finset.mem_univ u))]
  have pos : 0 < ∑ u, Real.exp (scaled q z u) :=
    Finset.sum_pos (fun u _ => Real.exp_pos _) Finset.univ_nonempty
  exact ⟨v, by simp [nucleus, empty, mul_pos q.threshold_pos pos]⟩

def topPSample (q : SamplingParams) (z g : V → ℝ) : V :=
  winner (nucleus q z) (nucleus_nonempty q z) (fun v => scaled q z v + g v)

def topPMass (q : SamplingParams) (z : V → ℝ) (v : V) : ℝ≥0∞ :=
  if v ∈ nucleus q z then
    ENNReal.ofReal (Real.exp (scaled q z v) / ∑ u ∈ nucleus q z, Real.exp (scaled q z u))
  else 0

theorem measurableSet_topPSample {Ω : Type*} [MeasurableSpace Ω]
    {g : Ω → V → ℝ} (hm : ∀ u, Measurable (fun ω => g ω u))
    (q : SamplingParams) (z : V → ℝ) (v : V) :
    MeasurableSet {ω | topPSample q z (g ω) = v} :=
  measurableSet_winner _ _ _ (fun u => measurable_const.add (hm u)) v

theorem measure_topPSample {Ω : Type*} [MeasurableSpace Ω]
    (μ : Measure Ω) [IsProbabilityMeasure μ]
    (q : SamplingParams) (z : V → ℝ) (v : V) (g : V → Ω → ℝ)
    (hm : ∀ u, Measurable (g u)) (hi : iIndepFun g μ)
    (hg : ∀ u, IsStandardGumbel μ (g u)) :
    μ {ω | topPSample q z (fun u => g u ω) = v} = topPMass q z v := by
  by_cases hv : v ∈ nucleus q z
  · rw [topPMass, if_pos hv]
    exact (gumbelMax μ _ _ _ g hm hi
      (fun u _ => hg u)).1 v hv
  · have eq : {ω | topPSample q z (fun u => g u ω) = v} = ∅ := by
      ext ω
      simp [topPSample, winner_eq_iff, hv]
    rw [eq, measure_empty, topPMass, if_neg hv]

#print axioms gumbelMax

end

end FastLoop
