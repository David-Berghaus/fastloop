import FastLoop.Machine

namespace FastLoop

variable {Token Input State KV Out Logits Noise : Type}
variable (C : Config) (M : Model Token Input State KV Out Logits Noise)
variable (B : Prefill Token KV Out Logits Noise)
variable {s : Machine Token State KV Out C}

def planeAt (z : Nat → Token) (u j : Nat) : Option KV :=
  if h : u < B.P then some (B.plane ⟨u, h⟩ j) else (forced C M B z u j).2

def finalAt (z : Nat → Token) (u : Nat) : Option KV :=
  if h : u < B.P then some (B.finalKV ⟨u, h⟩) else (forced C M B z u C.K).2

def Live (s : Machine Token State KV Out C) (t : Nat) : Prop :=
  s.L ≤ t ∧ t < s.L+s.n

def HasPlane (s : Machine Token State KV Out C) (u j : Nat) : Prop :=
  if u < s.L then depth C B u = C.K ∧ s.L-u < C.R ∧ j ≤ C.K ∧
    (s.L+1-u < C.R ∨ (s.rows s.L).count < j)
  else u < s.L+s.n ∧ j ≤ (s.rows u).count

/-- The canonical values are conditioned on the actual window tokens. Equality
    with the autoregressive reference is required only through the head. -/
structure Invariant (s : Machine Token State KV Out C) : Prop where
  prefillDone : B.P ≤ s.L
  nonempty : 0 < s.n
  width : s.n ≤ C.W
  belowK : ∀ t, Live C s t → (s.rows t).count < C.K
  decreasing : ∀ u t, Live C s u → Live C s t → u < t → (s.rows t).count < (s.rows u).count
  committedToken : ∀ u, B.P ≤ u → u < s.L → s.committed u = reference C M B u
  headToken : (s.rows s.L).token = reference C M B s.L
  state : ∀ t, Live C s t → 0 < (s.rows t).count →
    (s.rows t).state = some (forced C M B (tape C s) t (s.rows t).count).1
  finalKV : ∀ u < s.L, s.finalKV u = finalAt C M B (tape C s) u
  finalOut : ∀ u < s.L, s.finalOut u = outFinal C M B (tape C s) u
  plane : ∀ u j, 0 < j → HasPlane C B s u j →
    s.ring.read C u j = planeAt C M B (tape C s) u j

theorem planeAt_congr {z z' : Nat → Token} {u j : Nat}
    (h : ∀ v ≤ u, z v = z' v) :
    planeAt C M B z u j = planeAt C M B z' u j := by
  unfold planeAt
  rw [forced_congr C M B h]

theorem finalAt_congr {z z' : Nat → Token} {u : Nat}
    (h : ∀ v ≤ u, z v = z' v) :
    finalAt C M B z u = finalAt C M B z' u := by
  unfold finalAt
  rw [forced_congr C M B h]

theorem invariant_init : Invariant C M B (init C M B) := by
  have hR : 0 < C.R := Nat.lt_of_lt_of_le C.wPos C.wLeR
  constructor
  · exact Nat.le_refl _
  · exact Nat.zero_lt_one
  · exact C.wPos
  · intros
    exact C.kPos
  · simp [Live, init]
    omega
  · intro u hu hp
    exact False.elim (by change u < B.P at hp; omega)
  · exact (reference_first C M B).symm
  · simp [init, reset]
  · intro u hu
    change u < B.P at hu
    simp [init, finalAt, hu]
  · intro u hu
    change u < B.P at hu
    rw [outFinal]
    simp [init, hu]
  · intro u j hj valid
    by_cases hu : u < B.P
    · have valid' : depth C B u = C.K ∧ B.P-u < C.R ∧ j ≤ C.K := by
        simpa [HasPlane, init, hu, reset, hj] using valid
      obtain ⟨hd, near, hjk⟩ := valid'
      change (paint C _ _ _ _).read C u j = _
      rw [paint_read]
      · simp [show B.P+1-C.R ≤ u ∧ u < (B.P+1-C.R)+(B.P-(B.P+1-C.R)) by omega,
          hu, hd, hj, hjk, planeAt]
      · intro v hv hv' same _
        have := capacity_recent C
        exact slot_unique C (by omega) (by omega) same
    · simp [HasPlane, init, reset, hu] at valid
      omega

theorem head_live (ok : Invariant C M B s) : Live C s s.L :=
  ⟨Nat.le_refl _, Nat.lt_add_of_pos_right ok.nonempty⟩

theorem tape_reference (ok : Invariant C M B s) {u : Nat} (hu : u ≤ s.L) :
    tape C s u = reference C M B u ∨ u < B.P := by
  rcases Nat.lt_or_eq_of_le hu with hl | rfl
  · by_cases hp : B.P ≤ u
    · exact Or.inl (by simpa [tape, hl] using ok.committedToken u hp hl)
    · exact Or.inr (by omega)
  · exact Or.inl (by simpa [tape] using ok.headToken)

/-- Teacher-forced evaluations ignore the generated tape at prompt positions.
    This adjusted tape lets us apply prefix congruence even when the stored
    prompt tokens differ from the arbitrary filler in the reference stream. -/
def withPrompt (z : Nat → Token) (u : Nat) : Token :=
  if h : u < B.P then B.token ⟨u, h⟩ else z u

theorem input_withPrompt (z : Nat → Token) {t : Nat} (ht : B.P ≤ t) :
    input M B (withPrompt B z) t = input M B z t := by
  have h : ¬ t < B.P := by omega
  simp only [input, withPrompt, h, dite_false]
  congr 1
  funext u
  by_cases hu : u.val < B.P <;> simp [hu]

theorem forced_withPrompt (z : Nat → Token) {t j : Nat} (ht : B.P ≤ t) :
    forced C M B (withPrompt B z) t j = forced C M B z t j := by
  rw [forced_unfold, forced_unfold, input_withPrompt M B z ht]
  congr 1
  funext l u
  split
  · rfl
  · rename_i hu
    exact congrArg Prod.snd (forced_withPrompt z (by omega))
termination_by t
decreasing_by exact u.isLt

theorem outFinal_withPrompt (z : Nat → Token) (t : Nat) :
    outFinal C M B (withPrompt B z) t = outFinal C M B z t := by
  rw [outFinal, outFinal]
  split
  · rfl
  · rename_i h
    rw [input_withPrompt M B z (by omega), forced_withPrompt C M B z (by omega)]
    congr 3
    funext u
    exact outFinal_withPrompt z u.val
termination_by t

theorem predict_withPrompt (z : Nat → Token) {t : Nat} (ht : B.P ≤ t) :
    predictFinal C M B (withPrompt B z) t = predictFinal C M B z t := by
  unfold predictFinal finalOutput
  rw [input_withPrompt M B z ht, forced_withPrompt C M B z ht]
  simp only [outFinal_withPrompt]

theorem read_correct (ok : Invariant C M B s) {t : Nat} (ht : Live C s t)
    (u : Past t) :
    readKV C B s t ((s.rows t).count+1) u =
      if h : u.val < B.P then
        some (if matching C B t u.val then B.plane ⟨u.val, h⟩ ((s.rows t).count+1)
          else B.finalKV ⟨u.val, h⟩)
      else
        (forced C M B (tape C s) u.val
          (if matching C B t u.val then (s.rows t).count+1 else C.K)).2 := by
  have hut := u.isLt
  have hw := C.wLeR
  have hj := ok.belowK t ht
  have hwidth := ok.width
  obtain ⟨hLt, htend⟩ := ht
  by_cases hm : matching C B t u.val
  · have valid : HasPlane C B s u.val ((s.rows t).count+1) := by
      unfold matching at hm
      unfold HasPlane
      split
      · refine ⟨hm.1, by have := hm.2; omega, by omega, ?_⟩
        by_cases closer : s.L+1-u.val < C.R
        · exact Or.inl closer
        · have ht : t = s.L := by have := hm.2; omega
          exact Or.inr (by simp [ht])
      · rename_i hu
        have hc := ok.decreasing u.val t ⟨by omega, by omega⟩ ⟨hLt, htend⟩ hut
        exact ⟨by omega, by omega⟩
    simp [readKV, hm, ok.plane _ _ (Nat.zero_lt_succ _) valid, planeAt]
  · have before : u.val < s.L := by
      apply Decidable.byContradiction
      intro h
      have hP := ok.prefillDone
      have hd : depth C B u.val = C.K := by simp [depth, show ¬u.val < B.P by omega]
      exact hm ⟨hd, by omega⟩
    simp [readKV, hm, ok.finalKV _ before, finalAt]

theorem advance_correct (ok : Invariant C M B s) {t : Nat} (ht : Live C s t) :
    ((advance C M B s t).1, some (advance C M B s t).2) =
      forced C M B (tape C s) t ((s.rows t).count+1) := by
  rw [forced_unfold]
  let ctx := fun (l : Nat) (u : Past t) =>
    if h : u.val < B.P then
      some (if matching C B t u.val then B.plane ⟨u.val, h⟩ l else B.finalKV ⟨u.val, h⟩)
    else (forced C M B (tape C s) u.val (if matching C B t u.val then l else C.K)).2
  change _ = loops M B t (input M B (tape C s) t) ctx ((s.rows t).count+1)
  have hContext : readKV C B s t ((s.rows t).count+1) = ctx ((s.rows t).count+1) :=
    funext (read_correct C M B ok ht)
  have hState : startState C M B s t =
      (loops M B t (input M B (tape C s) t) ctx (s.rows t).count).1 := by
    unfold startState
    split
    · rename_i hz
      simp [hz, loops]
    · rename_i hn
      rw [ok.state t ht (by omega)]
      simp only [Option.getD_some]
      rw [forced_unfold]
  simp only [advance, loops, hContext, hState]

theorem output_head (ok : Invariant C M B s) (finish : commits C s) :
    postOutput C M B s s.L = finalOutput C M B (tape C s) s.L := by
  have hf := advance_correct C M B ok (head_live C M B ok)
  unfold commits at finish
  rw [finish] at hf
  have hState := congrArg Prod.fst hf
  change (advance C M B s s.L).1 = (forced C M B (tape C s) s.L C.K).1 at hState
  rw [postOutput, finalOutput, hState]
  congr 1
  funext u
  simp [u.isLt, ok.finalOut u.val u.isLt]

theorem proposal_head (ok : Invariant C M B s) (finish : commits C s) :
    propose C M B s s.L = reference C M B (s.L+1) := by
  have pred : propose C M B s s.L = predictFinal C M B (tape C s) s.L := by
    simp [propose, predictFinal, output_head C M B ok finish]
  rw [pred, reference_next C M B ok.prefillDone]
  rw [← predict_withPrompt C M B (tape C s) ok.prefillDone,
      ← predict_withPrompt C M B (reference C M B) ok.prefillDone]
  apply predictFinal_congr
  intro u hu
  rcases tape_reference C M B ok hu with heq | hp
  · simp [withPrompt, heq]
  · simp [withPrompt, hp]

/-- With the tighter capacity, the only forward alias of a recent committed
    token is the edge case where the query can only be the head and the writer
    is the last row in a full window. That row writes a plane the head has
    already finished. -/
theorem write_unique (ok : Invariant C M B s) {u j v : Nat}
    (near : s.L-u < C.R) (bound : u < s.L+s.n)
    (edge : u < s.L → s.L+1-u < C.R ∨ (s.rows s.L).count < j)
    (hv : s.L ≤ v) (hv' : v < s.L+s.n) (same : slot C v = slot C u)
    (writes : wrote C M B s v j ≠ none) : v = u := by
  have hw := ok.width
  have hcapacity := capacity_window C
  by_cases forward : v < u+C.capacity
  · exact slot_unique C forward (by omega) same
  · have committed : u < s.L := by omega
    have hcap := C.capacityGe
    have wTwo : 2 ≤ C.W := by
      have := C.wPos
      by_cases h : C.W = 1
      · simp [requiredCapacity, h] at hcap
        omega
      · omega
    simp [requiredCapacity, show C.W ≠ 1 by omega] at hcap
    have far : ¬s.L+1-u < C.R := by omega
    have tail : s.L < v := by omega
    have headAhead := ok.decreasing s.L v (head_live C M B ok) ⟨hv, hv'⟩ tail
    have plane : j = (s.rows v).count+1 := by
      by_cases heq : j = (s.rows v).count+1
      · exact heq
      · simp [wrote, heq] at writes
    have headPast := (edge committed).resolve_left far
    omega

theorem rotated_plane (ok : Invariant C M B s) {u j : Nat} (hj : 0 < j)
    (near : s.L-u < C.R) (bound : u < s.L+s.n)
    (valid : if u < s.L then depth C B u = C.K ∧ j ≤ C.K ∧
      (s.L+1-u < C.R ∨ (s.rows s.L).count < j) else j ≤ (s.rows u).count+1) :
    (rotatedRing C M B s).read C u j = planeAt C M B (tape C s) u j := by
  unfold rotatedRing
  rw [paint_read]
  · by_cases hu : u < s.L
    · simp only [hu, if_true] at valid
      have hp : HasPlane C B s u j := by
        simp only [HasPlane, hu, if_true]
        exact ⟨valid.1, near, valid.2⟩
      simpa [show ¬s.L ≤ u by omega] using ok.plane u j hj hp
    · have ht : Live C s u := ⟨by omega, bound⟩
      simp only [hu, if_false] at valid
      simp only [ht.1, bound, and_self, if_true, wrote]
      split
      · rename_i eq
        have eqKV := congrArg Prod.snd (advance_correct C M B ok ht)
        have hP := ok.prefillDone
        simpa [planeAt, show ¬u < B.P by omega, eq] using eqKV
      · have hp : HasPlane C B s u j := by
          simp [HasPlane, hu, bound, show j ≤ (s.rows u).count by omega]
        simpa using ok.plane u j hj hp
  · exact fun v hv hv' same writes => write_unique C M B ok near bound
      (fun hu => by simp only [hu, if_true] at valid; exact valid.2.2) hv hv' same writes

end FastLoop
