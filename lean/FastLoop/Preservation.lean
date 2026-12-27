import FastLoop.Invariant

namespace FastLoop

variable {Token Input State KV Out Logits Noise : Type} [DecidableEq Token]
variable (C : Config) (M : Model Token Input State KV Out Logits Noise)
variable (B : Prefill Token KV Out Logits Noise)
variable {s : Machine Token State KV Out C}

theorem cut_bounds (_ok : Invariant C M B s) :
    cut C M B s ≤ s.n-1 ∧ s.L < cutAt C M B s := by
  exact ⟨(firstMismatch_spec _ _).1, by unfold cutAt; omega⟩

theorem trimmed_bounds (ok : Invariant C M B s) :
    0 < trimmedSize C M B s ∧ trimmedSize C M B s ≤ s.n ∧
      s.L + trimmedSize C M B s ≤ cutAt C M B s + 1 := by
  have hn := ok.nonempty
  unfold trimmedSize cutAt
  omega

theorem core_bounds (ok : Invariant C M B s) :
    let next := coreStep C M B s
    s.L ≤ next.L ∧ next.L ≤ s.L+1 ∧ 0 < next.n ∧ next.n ≤ C.W := by
  obtain ⟨pos, bound, _⟩ := trimmed_bounds C M B ok
  have hw := ok.width
  have := C.wPos
  by_cases hc : commits C s <;> simp [coreStep, hc] <;> omega

theorem core_row (ok : Invariant C M B s) {t : Nat}
    (ht : Live C (coreStep C M B s) t) :
    (Live C s t ∧ t < cutAt C M B s ∧
      ((coreStep C M B s).rows t) = advancedRow C M B s t) ∨
    (t+1 = (coreStep C M B s).L + (coreStep C M B s).n ∧
      ((coreStep C M B s).rows t).count = 0) := by
  obtain ⟨pos, bound, last⟩ := trimmed_bounds C M B ok
  have hn := ok.nonempty
  have posCut := (cut_bounds C M B ok).2
  unfold Live at ht ⊢
  by_cases hc : commits C s
  · by_cases single : s.n = 1
    · simp [coreStep, hc, single, reset] at ht ⊢
      exact Or.inr (by omega)
    · have two : 2 ≤ trimmedSize C M B s := by
        unfold trimmedSize
        omega
      simp only [coreStep, hc, if_true, single, if_false] at ht ⊢
      by_cases hcut : t = cutAt C M B s
      · exact Or.inr ⟨by omega, by simp [trimmedRow, hcut, reset]⟩
      · exact Or.inl ⟨⟨by omega, by omega⟩, by omega, by simp [trimmedRow, hcut]⟩
  · simp only [coreStep, hc, if_false] at ht ⊢
    by_cases hcut : t = cutAt C M B s
    · exact Or.inr ⟨by omega, by simp [trimmedRow, hcut, reset]⟩
    · exact Or.inl ⟨⟨ht.1, by omega⟩, by omega, by simp [trimmedRow, hcut]⟩

theorem core_tape (ok : Invariant C M B s) {u : Nat}
    (hcut : u < cutAt C M B s) (bound : u < s.L+s.n) :
    tape C (coreStep C M B s) u = tape C s u := by
  have hn := ok.nonempty
  have hne : u ≠ cutAt C M B s := by omega
  by_cases hc : commits C s
  · by_cases hp : u < s.L
    · simp [tape, coreStep, hc, hp, show u < s.L+1 by omega, put, show u ≠ s.L by omega]
    · by_cases he : u = s.L
      · simp [he, tape, coreStep, hc, put]
      · simp [tape, coreStep, hc, hp, show ¬u < s.L+1 by omega, put, he,
          show s.n ≠ 1 by omega, trimmedRow, hne, advancedRow]
  · simp only [tape, coreStep, hc, if_false]
    split
    · rfl
    · simp [trimmedRow, hne, advancedRow]

theorem core_head (ok : Invariant C M B s) :
    ((coreStep C M B s).rows (coreStep C M B s).L).token =
      reference C M B (coreStep C M B s).L := by
  by_cases hc : commits C s
  · have head := proposal_head C M B ok hc
    by_cases single : s.n = 1
    · simpa [coreStep, hc, single, reset] using head
    · simp only [coreStep, hc, if_true, single, if_false]
      by_cases hzero : cut C M B s = 0
      · simpa [trimmedRow, cutAt, hzero, reset, replacement] using head
      · have ha : agrees C M B s 0 = true :=
          (firstMismatch_spec (agrees C M B s) (s.n-1)).2.1 0 (Nat.pos_of_ne_zero hzero)
        have he : propose C M B s s.L = (s.rows (s.L+1)).token := by
          simpa [agrees] using ha
        have hne : s.L+1 ≠ cutAt C M B s := by unfold cutAt; omega
        simpa [trimmedRow, hne, advancedRow, ← he] using head
  · have hne : s.L ≠ cutAt C M B s := Nat.ne_of_lt (cut_bounds C M B ok).2
    simpa [coreStep, hc, trimmedRow, hne, advancedRow] using ok.headToken

theorem core_old_fields (_ok : Invariant C M B s) {u : Nat}
    (hu : u < (coreStep C M B s).L) :
    ((coreStep C M B s).committed u =
        if u < s.L then s.committed u else (s.rows s.L).token) ∧
    ((coreStep C M B s).finalKV u =
        if u < s.L then s.finalKV u else some (advance C M B s s.L).2) ∧
    ((coreStep C M B s).finalOut u =
        if u < s.L then s.finalOut u else some (postOutput C M B s s.L).2) := by
  by_cases hc : commits C s
  · simp only [coreStep, hc, if_true] at hu ⊢
    by_cases h : u < s.L
    · simp [put, h, show u ≠ s.L by omega]
    · have : u = s.L := by omega
      simp [put, this]
  · simp only [coreStep, hc, if_false] at hu ⊢
    simp [hu]

theorem core_ring : (coreStep C M B s).ring = rotatedRing C M B s := by
  by_cases hc : commits C s <;> simp [coreStep, hc]

theorem invariant_core (ok : Invariant C M B s) :
    Invariant C M B (coreStep C M B s) := by
  let next := coreStep C M B s
  change Invariant C M B next
  obtain ⟨headLe, headBound, nPos, nWidth⟩ := core_bounds C M B ok
  change s.L ≤ next.L at headLe
  change next.L ≤ s.L+1 at headBound
  have cutPos := (cut_bounds C M B ok).2
  have PLe := ok.prefillDone
  have nOld := ok.nonempty
  have finishOf : s.L < next.L → commits C s := by
    intro h
    by_cases hc : commits C s
    · exact hc
    · simp [next, coreStep, hc] at h
  have finalEq (h : commits C s) :
      ((advance C M B s s.L).1, some (advance C M B s s.L).2) =
        forced C M B (tape C s) s.L C.K := by
    have h' := advance_correct C M B ok (head_live C M B ok)
    unfold commits at h
    rwa [h] at h'
  have prefixAgree (u : Nat) (hc : u < cutAt C M B s) (hu : u < s.L+s.n) :
      ∀ v ≤ u, tape C s v = tape C next v :=
    fun v hv => (core_tape C M B ok (by omega) (by omega)).symm
  constructor
  · omega
  · exact nPos
  · exact nWidth
  · intro t ht
    rcases core_row C M B ok ht with ⟨old, _, row⟩ | ⟨_, resetCount⟩
    · have b := ok.belowK t old
      rw [row]
      change (s.rows t).count + 1 < C.K
      by_cases hc : commits C s
      · have ht' : s.L < t := by
          have h := ht.1
          exact Nat.lt_of_succ_le (by simpa [next, coreStep, hc] using h)
        have hd := ok.decreasing s.L t (head_live C M B ok) old ht'
        unfold commits at hc
        omega
      · unfold commits at hc
        rcases Nat.eq_or_lt_of_le old.1 with rfl | h
        · omega
        · have hd := ok.decreasing s.L t (head_live C M B ok) old h
          have hk := ok.belowK s.L (head_live C M B ok)
          omega
    · rw [resetCount]
      exact C.kPos
  · intro u t hu ht less
    rcases core_row C M B ok hu with ⟨ou, _, ru⟩ | ⟨last, _⟩
    · rw [ru]
      rcases core_row C M B ok ht with ⟨ot, _, rt⟩ | ⟨_, rt⟩
      · rw [rt]
        exact Nat.succ_lt_succ (ok.decreasing u t ou ot less)
      · rw [rt]
        exact Nat.zero_lt_succ _
    · have h := ht.2
      change t < next.L+next.n at h
      change u+1 = next.L+next.n at last
      omega
  · intro u hp hu
    rw [(core_old_fields C M B ok hu).1]
    split
    · exact ok.committedToken u hp (by assumption)
    · rename_i h
      have eq : u = s.L := by omega
      simpa [eq] using ok.headToken
  · exact core_head C M B ok
  · intro t ht positive
    rcases core_row C M B ok ht with ⟨old, beforeCut, row⟩ | ⟨_, zeroCount⟩
    · rw [row]
      change some (advance C M B s t).1 =
        some (forced C M B (tape C next) t ((s.rows t).count+1)).1
      rw [← forced_congr C M B (prefixAgree t beforeCut old.2)]
      exact congrArg (fun x => some x.1) (advance_correct C M B ok old)
    · rw [zeroCount] at positive
      omega
  · intro u hu
    have near : u ≤ s.L := by omega
    rw [← finalAt_congr C M B (prefixAgree u (by omega) (by omega)),
      (core_old_fields C M B ok hu).2.1]
    split
    · exact ok.finalKV u (by assumption)
    · rename_i h
      have eq : u = s.L := by omega
      subst u
      simpa [finalAt, show ¬s.L < B.P by omega] using congrArg Prod.snd (finalEq (finishOf hu))
  · intro u hu
    have near : u ≤ s.L := by omega
    rw [← outFinal_congr C M B (prefixAgree u (by omega) (by omega)),
      (core_old_fields C M B ok hu).2.2]
    split
    · exact ok.finalOut u (by assumption)
    · rename_i h
      have eq : u = s.L := by omega
      subst u
      have hOut := output_head C M B ok (finishOf hu)
      rw [outFinal]
      simp [show ¬s.L < B.P by omega, hOut, finalOutput]
  · intro u j hj valid
    rw [core_ring]
    by_cases old : u < next.L
    · have hValid : depth C B u = C.K ∧ next.L-u < C.R ∧ j ≤ C.K ∧
          (next.L+1-u < C.R ∨ (next.rows next.L).count < j) := by
        simpa [HasPlane, old, next] using valid
      obtain ⟨hd, near, hjK, edge⟩ := hValid
      rw [← planeAt_congr C M B (prefixAgree u (by omega) (by omega))]
      apply rotated_plane C M B ok hj (by omega) (by omega)
      by_cases hu : u < s.L
      · simp only [hu, if_true]
        refine ⟨hd, hjK, ?_⟩
        by_cases closer : s.L+1-u < C.R
        · exact Or.inl closer
        · have sameHead : next.L = s.L := by omega
          have hc : ¬ commits C s := by
            intro hc
            simp [next, coreStep, hc] at sameHead
          have past := edge.resolve_left (by omega)
          rw [sameHead] at past
          have hne := Nat.ne_of_lt cutPos
          have advances : (next.rows s.L).count = (s.rows s.L).count+1 := by
            simp [next, coreStep, hc, trimmedRow, hne, advancedRow]
          exact Or.inr (by omega)
      · have he : u = s.L := by omega
        subst u
        have eq := finishOf old
        simp [commits] at eq
        simpa [eq] using hjK
    · have hValid : u < next.L+next.n ∧ j ≤ (next.rows u).count := by
        simpa [HasPlane, old, next] using valid
      have window : Live C next u := ⟨by omega, hValid.1⟩
      have hCount := hValid.2
      rcases core_row C M B ok window with ⟨prior, beforeCut, row⟩ | ⟨_, zeroCount⟩
      · rw [← planeAt_congr C M B (prefixAgree u beforeCut prior.2)]
        have hPos := Nat.lt_of_lt_of_le C.wPos C.wLeR
        have hge := prior.1
        apply rotated_plane C M B ok hj (by omega) prior.2
        simpa [show ¬u < s.L by omega, row, advancedRow, next] using hCount
      · rw [zeroCount] at hCount
        omega

omit [DecidableEq Token] in
/-- Appending a fresh draft changes no eligible cache entry or existing row. -/
theorem invariant_append (source : Machine Token State KV Out C) (allow : Bool)
    (ok : Invariant C M B s) : Invariant C M B (appendDraft C M B source s allow) := by
  unfold appendDraft
  split
  · rename_i canAppend
    obtain ⟨_, width, positiveTail⟩ := canAppend
    let endPos := s.L+s.n
    let next : Machine Token State KV Out C :=
      { s with n := s.n+1
               rows := put s.rows endPos (reset (propose C M B source (s.L+s.n-1))) }
    change Invariant C M B next
    have hn := ok.nonempty
    have oldRow (u : Nat) (hu : u < endPos) : next.rows u = s.rows u := by
      simp [next, put, show u ≠ endPos by omega]
    have newCount : (next.rows endPos).count = 0 := by simp [next, put, reset]
    have stable (u : Nat) (hu : u < endPos) : ∀ v ≤ u, tape C s v = tape C next v := by
      intro v hv
      simp [tape, show next.L = s.L from rfl, show next.committed = s.committed from rfl,
        oldRow v (by omega)]
    have layout (u : Nat) (hu : Live C next u) : Live C s u ∨ u = endPos := by
      change s.L ≤ u ∧ u < s.L+(s.n+1) at hu
      unfold Live endPos
      omega
    constructor
    · exact ok.prefillDone
    · exact Nat.zero_lt_succ _
    · exact Nat.succ_le_of_lt width
    · intro t ht
      rcases layout t ht with old | rfl
      · rw [oldRow t old.2]
        exact ok.belowK t old
      · rw [newCount]
        exact C.kPos
    · intro u t hu ht lt
      rcases layout t ht with oldT | rfl
      · have oldU : Live C s u := ⟨hu.1, Nat.lt_trans lt oldT.2⟩
        rw [oldRow u oldU.2, oldRow t oldT.2]
        exact ok.decreasing u t oldU oldT lt
      · rw [newCount, oldRow u lt]
        have hLast : Live C s (s.L+s.n-1) := ⟨by omega, by omega⟩
        change u < s.L+s.n at lt
        rcases Nat.lt_or_eq_of_le (show u ≤ s.L+s.n-1 by omega) with h | h
        · exact Nat.lt_trans positiveTail (ok.decreasing u _ ⟨hu.1, lt⟩ hLast h)
        · simpa [h] using positiveTail
    · exact ok.committedToken
    · change (next.rows s.L).token = reference C M B s.L
      rw [oldRow s.L (by unfold endPos; omega)]
      exact ok.headToken
    · intro t ht hp
      rcases layout t ht with old | rfl
      · rw [oldRow t old.2] at hp ⊢
        rw [← forced_congr C M B (stable t old.2)]
        exact ok.state t old hp
      · rw [newCount] at hp
        omega
    · intro u hu
      change u < s.L at hu
      rw [← finalAt_congr C M B (stable u (by unfold endPos; omega))]
      exact ok.finalKV u hu
    · intro u hu
      change u < s.L at hu
      rw [← outFinal_congr C M B (stable u (by unfold endPos; omega))]
      exact ok.finalOut u hu
    · intro u j hj hv
      have hl : next.L = s.L := rfl
      have hsize : next.L+next.n = endPos+1 := by simp [next, endPos, Nat.add_assoc]
      simp only [HasPlane, hl, hsize] at hv
      by_cases before : u < s.L
      · rw [← planeAt_congr C M B (stable u (by unfold endPos; omega))]
        have sameHead := oldRow s.L (by unfold endPos; omega)
        exact ok.plane u j hj (by simpa [HasPlane, before, sameHead] using hv)
      · simp only [before, if_false] at hv
        rcases Nat.lt_or_eq_of_le (show u ≤ endPos by omega) with less | rfl
        · rw [← planeAt_congr C M B (stable u less)]
          rw [oldRow u less] at hv
          exact ok.plane u j hj (by simpa [HasPlane, before] using (show u < s.L+s.n ∧ j ≤ (s.rows u).count from ⟨less, hv.2⟩))
        · rw [newCount] at hv
          omega
  · exact ok

theorem invariant_step (ok : Invariant C M B s) (allow : Bool) :
    Invariant C M B (step C M B s allow) :=
  invariant_append C M B s allow (invariant_core C M B ok)

end FastLoop
