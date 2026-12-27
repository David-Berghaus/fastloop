import FastLoop.Exact
import FastLoop.Sampling

open MeasureTheory ProbabilityTheory Set
open scoped BigOperators ENNReal

namespace FastLoop

noncomputable section

variable {V Input State KV Out Noise : Type} [Fintype V] [Nonempty V] [LinearOrder V]
variable (C : Config) (M : Model V Input State KV Out (V → ℝ) Noise)
variable (B : Prefill V KV Out (V → ℝ) Noise) (q : SamplingParams)

/-- The deterministic maps are fixed. Only sampling consults the field. -/
def withGumbels (M : Model V Input State KV Out (V → ℝ) Noise)
    (q : SamplingParams) (g : ℕ → V → ℝ) : Model V Input State KV Out (V → ℝ) Noise :=
  { M with sample := fun z p => topPSample q z (g p) }

/-- Logits at generated offset n for a prescribed generated tape, starting
    from the last prefill logits. Only offsets strictly below n are used. -/
def nextLogits (y : ℕ → V) : ℕ → V → ℝ
  | 0 => B.lastLogits
  | n+1 => (finalOutput C M B (fun p => y (p - B.P)) (B.P + n)).1

private theorem forced_withGumbels (g : ℕ → V → ℝ) (z : ℕ → V) (t j : ℕ) :
    forced C (withGumbels M q g) B z t j = forced C M B z t j := by
  rw [forced_unfold, forced_unfold]
  have contexts : (fun (l : ℕ) (u : Past t) =>
      if hp : u.val < B.P then
        some (if matching C B t u.val then B.plane ⟨u.val, hp⟩ l else B.finalKV ⟨u.val, hp⟩)
      else (forced C (withGumbels M q g) B z u.val
        (if matching C B t u.val then l else C.K)).2) =
      (fun (l : ℕ) (u : Past t) =>
      if hp : u.val < B.P then
        some (if matching C B t u.val then B.plane ⟨u.val, hp⟩ l else B.finalKV ⟨u.val, hp⟩)
      else (forced C M B z u.val (if matching C B t u.val then l else C.K)).2) := by
    funext l u
    rw [forced_withGumbels g z u.val _]
  rw [contexts]
  generalize (fun (l : ℕ) (u : Past t) =>
    if hp : u.val < B.P then
      some (if matching C B t u.val then B.plane ⟨u.val, hp⟩ l else B.finalKV ⟨u.val, hp⟩)
    else (forced C M B z u.val (if matching C B t u.val then l else C.K)).2) = ctx
  change loops (withGumbels M q g) B t (input M B z t) ctx j =
    loops M B t (input M B z t) ctx j
  induction j with
  | zero => rfl
  | succ j ih => simp only [loops, ih]; rfl
termination_by t
decreasing_by exact u.isLt

private theorem outFinal_withGumbels (g : ℕ → V → ℝ) (z : ℕ → V) (t : ℕ) :
    outFinal C (withGumbels M q g) B z t = outFinal C M B z t := by
  rw [outFinal, outFinal]
  split
  · rfl
  · rw [forced_withGumbels C M B q g]
    have contexts : (fun u : Past t => outFinal C (withGumbels M q g) B z u.val) =
        fun u : Past t => outFinal C M B z u.val :=
      funext fun u => outFinal_withGumbels g z u.val
    rw [contexts]
    rfl
termination_by t
decreasing_by exact u.isLt

private theorem finalOutput_withGumbels (g : ℕ → V → ℝ) (z : ℕ → V) (t : ℕ) :
    finalOutput C (withGumbels M q g) B z t = finalOutput C M B z t := by
  unfold finalOutput
  rw [forced_withGumbels C M B q g]
  simp only [outFinal_withGumbels]
  rfl

omit [Fintype V] [Nonempty V] [LinearOrder V] in
private theorem finalOutput_agree {x y : ℕ → V} {t : ℕ}
    (ht : B.P ≤ t) (agree : ∀ p, B.P ≤ p → p ≤ t → x p = y p) :
    finalOutput C M B x t = finalOutput C M B y t := by
  have normalize (z : ℕ → V) :
      finalOutput C M B z t = finalOutput C M B (withPrompt B z) t := by
    unfold finalOutput
    rw [input_withPrompt M B z ht, forced_withPrompt C M B z ht]
    simp only [outFinal_withPrompt]
  rw [normalize x, normalize y]
  have ha : ∀ u ≤ t, withPrompt B x u = withPrompt B y u := by
    intro u hu
    by_cases hp : u < B.P
    · simp [withPrompt, hp]
    · simp [withPrompt, hp, agree u (by omega) hu]
  unfold finalOutput
  rw [input_congr M B ha, forced_congr C M B ha]
  congr 1
  funext u
  exact outFinal_congr C M B fun p hp => ha p (hp.trans u.isLt.le)

/-- The generated reference sequence, indexed from its first generated token. -/
def referenceTokens (g : ℕ → V → ℝ) (n : ℕ) : V :=
  reference C (withGumbels M q g) B (B.P + n)

theorem referenceTokens_step (g : ℕ → V → ℝ) (y : ℕ → V) (n : ℕ)
    (hprefix : ∀ k < n, referenceTokens C M B q g k = y k) :
    referenceTokens C M B q g n = topPSample q (nextLogits C M B y n) (g (B.P + n)) := by
  cases n with
  | zero =>
    simpa [referenceTokens, nextLogits, first, withGumbels] using
      reference_first C (withGumbels M q g) B
  | succ n =>
    have ht : B.P ≤ B.P + n := by omega
    rw [referenceTokens, Nat.add_succ, reference_next C (withGumbels M q g) B ht]
    unfold predictFinal
    rw [finalOutput_withGumbels C M B q g, finalOutput_agree C M B ht]
    · rfl
    · intro p hp hpt
      have eq : B.P + (p - B.P) = p := by omega
      simpa only [referenceTokens, eq] using hprefix (p - B.P) (by omega)

/-- Read the first token from prefill and later tokens from the bounded pass
    emissions. Pathwise progress ensures that the fallback is unreachable. -/
def parallelTokens (g : ℕ → V → ℝ) (draft : ℕ → Bool) (n : ℕ) : V := by
  classical
  exact if n = 0 then first (withGumbels M q g) B
    else if h : ∃ v, ∃ p < n * C.K,
      emitted C (withGumbels M q g) B draft p = some (B.P + n, v)
    then h.choose
    else first (withGumbels M q g) B

theorem parallelTokens_eq_reference (g : ℕ → V → ℝ) (draft : ℕ → Bool) :
    parallelTokens C M B q g draft = referenceTokens C M B q g := by
  funext n
  obtain ⟨hfirst, hexact, _, hprogress⟩ := pathwise_exactness C (withGumbels M q g) B draft
  by_cases hn : n = 0
  · simpa [parallelTokens, referenceTokens, hn] using hfirst
  · obtain ⟨p, hp, he⟩ := hprogress n (Nat.pos_of_ne_zero hn)
    have existsToken : ∃ v, ∃ p < n * C.K,
        emitted C (withGumbels M q g) B draft p = some (B.P + n, v) :=
      ⟨_, p, hp, he⟩
    obtain ⟨pass, _, eq⟩ := existsToken.choose_spec
    simpa [parallelTokens, referenceTokens, hn, existsToken] using
      (hexact pass _ _ eq).2

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) [IsProbabilityMeasure μ]
variable (G : Ω → ℕ → V → ℝ)

/-- Cylinder event specifying the first n generated tokens of a stream. -/
def prefixEvent (stream : Ω → ℕ → V) (y : ℕ → V) (n : ℕ) : Set Ω :=
  {ω | ∀ k < n, stream ω k = y k}

omit [MeasurableSpace Ω] in
private theorem reference_prefix_iff (ω : Ω) (y : ℕ → V) (n : ℕ) :
    ω ∈ prefixEvent (fun w => referenceTokens C M B q (G w)) y n ↔
    ∀ k < n, topPSample q (nextLogits C M B y k) (G ω (B.P + k)) = y k := by
  constructor
  · intro h k hk
    rw [← referenceTokens_step C M B q (G ω) y k (fun j hj => h j (hj.trans hk))]
    exact h k hk
  · intro h k hk
    induction k using Nat.strong_induction_on with
    | h k ih =>
      change referenceTokens C M B q (G ω) k = y k
      rw [referenceTokens_step C M B q (G ω) y k (fun j hj => ih j hj (hj.trans hk))]
      exact h k hk

omit [MeasurableSpace Ω] in
private theorem pastEvent_measurable {m : MeasurableSpace Ω} (y : ℕ → V) (n : ℕ)
    (hm : ∀ k < n, ∀ v, @Measurable Ω ℝ m _ (fun ω => G ω (B.P + k) v)) :
    @MeasurableSet Ω m (prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n) := by
  have eq : prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n =
      ⋂ k : Fin n, {ω | topPSample q (nextLogits C M B y k) (G ω (B.P + k)) = y k} := by
    ext ω
    rw [reference_prefix_iff]
    exact Set.mem_iInter.trans ⟨fun h k hk => h ⟨k, hk⟩, fun h k => h k k.isLt⟩ |>.symm
  rw [eq]
  exact MeasurableSet.iInter fun k =>
    measurableSet_topPSample (hm k k.isLt) q (nextLogits C M B y k) (y k)

theorem reference_prefix_probability
    (hm : ∀ i : ℕ × V, Measurable (fun ω => G ω i.1 i.2))
    (hi : iIndepFun (fun (i : ℕ × V) ω => G ω i.1 i.2) μ)
    (hg : ∀ p v, IsStandardGumbel μ (fun ω => G ω p v)) (y : ℕ → V) (n : ℕ) :
    μ (prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n) =
      ∏ k ∈ Finset.range n, topPMass q (nextLogits C M B y k) (y k) := by
  induction n with
  | zero => simp [prefixEvent]
  | succ n ih =>
    let A := prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n
    let D := {ω | topPSample q (nextLogits C M B y n) (G ω (B.P + n)) = y n}
    have eq : prefixEvent (fun ω => referenceTokens C M B q (G ω)) y (n+1) = A ∩ D := by
      ext ω
      change (∀ k < n+1, referenceTokens C M B q (G ω) k = y k) ↔ ω ∈ A ∧ ω ∈ D
      constructor
      · intro h
        have ha : ω ∈ A := fun k hk => h k (by omega)
        exact ⟨ha, (referenceTokens_step C M B q (G ω) y n ha).symm.trans (h n (by omega))⟩
      · rintro ⟨ha, hd⟩ k hk
        rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hk) with h | he
        · exact ha k h
        · subst k
          exact (referenceTokens_step C M B q (G ω) y n ha).trans hd
    let m (i : ℕ × V) := (inferInstance : MeasurableSpace ℝ).comap (fun ω => G ω i.1 i.2)
    let past : Set (ℕ × V) := {i | i.1 < B.P + n}
    let row : Set (ℕ × V) := {i | i.1 = B.P + n}
    have hdis : Disjoint past row := Set.disjoint_left.mpr fun i (h : i.1 < _) (h' : i.1 = _) =>
      (ne_of_lt h) h'
    have ind := indep_iSup_of_disjoint (m := m) (fun i => (hm i).comap_le) hi.iIndep hdis
    have ha : MeasurableSet[⨆ i ∈ past, m i] A := by
      apply pastEvent_measurable C M B q G y n
      intro k hk v
      exact Measurable.of_comap_le (le_iSup₂ (f := fun i (_ : i ∈ past) => m i) (B.P+k, v) (show B.P+k < B.P+n by omega))
    have hd : MeasurableSet[⨆ i ∈ row, m i] D := by
      apply @measurableSet_topPSample V _ _ _ Ω (⨆ i ∈ row, m i)
      intro v
      exact Measurable.of_comap_le (le_iSup₂ (f := fun i (_ : i ∈ row) => m i) (B.P+n, v) rfl)
    have choice : μ D = topPMass q (nextLogits C M B y n) (y n) := by
      exact measure_topPSample μ q _ _ _ (fun v => hm (B.P+n, v))
        (hi.precomp (g := fun v => (B.P+n, v)) (fun _ _ h => congrArg Prod.snd h)) (hg (B.P+n))
    rw [eq, ((Indep_iff _ _ μ).mp ind) A D ha hd, choice, Finset.prod_range_succ]
    exact congrArg (· * topPMass q (nextLogits C M B y n) (y n)) ih

/-- Conditioning on a positive-mass prefix gives its top-p transition. The
    length-(n+1) event conjoins the prefix with the specified next token. -/
theorem reference_next_conditional
    (hm : ∀ i : ℕ × V, Measurable (fun ω => G ω i.1 i.2))
    (hi : iIndepFun (fun (i : ℕ × V) ω => G ω i.1 i.2) μ)
    (hg : ∀ p v, IsStandardGumbel μ (fun ω => G ω p v)) (y : ℕ → V) (n : ℕ)
    (hpos : μ (prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n) ≠ 0) :
    μ (prefixEvent (fun ω => referenceTokens C M B q (G ω)) y (n+1)) /
      μ (prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n) =
        topPMass q (nextLogits C M B y n) (y n) := by
  rw [reference_prefix_probability C M B q μ G hm hi hg y (n+1), Finset.prod_range_succ,
    ← reference_prefix_probability C M B q μ G hm hi hg y n, mul_comm]
  exact ENNReal.mul_div_cancel_right hpos (measure_ne_top μ _)

theorem referenceTokens_measurable
    (hm : ∀ i : ℕ × V, Measurable (fun ω => G ω i.1 i.2)) :
    letI : MeasurableSpace V := ⊤
    Measurable (fun ω => referenceTokens C M B q (G ω)) := by
  classical
  letI : MeasurableSpace V := ⊤
  apply measurable_pi_lambda
  intro n
  apply measurable_to_countable'
  intro v
  let Y := {y : Fin (n+1) → V // y ⟨n, Nat.lt_succ_self n⟩ = v}
  let extend (y : Y) (k : ℕ) := if hk : k < n+1 then y.val ⟨k, hk⟩ else v
  have eq : ((fun ω => referenceTokens C M B q (G ω) n) ⁻¹' {v}) =
      ⋃ y : Y, prefixEvent (fun ω => referenceTokens C M B q (G ω)) (extend y) (n+1) := by
    ext ω
    simp only [mem_preimage, mem_singleton_iff, mem_iUnion]
    constructor
    · intro h
      refine ⟨⟨fun k => referenceTokens C M B q (G ω) k, h⟩, fun k hk => ?_⟩
      simp [extend, hk]
    · rintro ⟨y, hy⟩
      simpa [extend, Nat.lt_succ_self n, y.property] using hy n (Nat.lt_succ_self n)
  rw [eq]
  exact MeasurableSet.iUnion fun y =>
    pastEvent_measurable C M B q G (extend y) (n+1) (fun k _ v => hm (B.P+k, v))

/-- Given fixed model, prefill and auxiliary noise, both emitted streams have
    the same law and every cylinder has the autoregressive top-p probability.
    Even a field-dependent draft schedule is allowed by the pathwise theorem. -/
theorem distributional_exactness
    (hm : ∀ i : ℕ × V, Measurable (fun ω => G ω i.1 i.2))
    (hi : iIndepFun (fun (i : ℕ × V) ω => G ω i.1 i.2) μ)
    (hg : ∀ p v, IsStandardGumbel μ (fun ω => G ω p v))
    (draft : Ω → ℕ → Bool) :
    (letI : MeasurableSpace V := ⊤
     Measurable (fun ω => parallelTokens C M B q (G ω) (draft ω)) ∧
     Measurable (fun ω => referenceTokens C M B q (G ω)) ∧
     μ.map (fun ω => parallelTokens C M B q (G ω) (draft ω)) =
      μ.map (fun ω => referenceTokens C M B q (G ω))) ∧
    ∀ y n,
      MeasurableSet (prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n) ∧
      μ (prefixEvent (fun ω => parallelTokens C M B q (G ω) (draft ω)) y n) =
        ∏ k ∈ Finset.range n, topPMass q (nextLogits C M B y k) (y k) ∧
      μ (prefixEvent (fun ω => referenceTokens C M B q (G ω)) y n) =
        ∏ k ∈ Finset.range n, topPMass q (nextLogits C M B y k) (y k) := by
  have streams : (fun ω => parallelTokens C M B q (G ω) (draft ω)) =
      fun ω => referenceTokens C M B q (G ω) :=
    funext fun ω => parallelTokens_eq_reference C M B q (G ω) (draft ω)
  refine ⟨?_, fun y n => ?_⟩
  · rw [streams]
    exact ⟨referenceTokens_measurable C M B q G hm,
      referenceTokens_measurable C M B q G hm, rfl⟩
  · rw [streams]
    have law := reference_prefix_probability C M B q μ G hm hi hg y n
    exact ⟨pastEvent_measurable C M B q G y n (fun k _ v => hm (B.P+k, v)), law, law⟩

#print axioms distributional_exactness

end

end FastLoop
