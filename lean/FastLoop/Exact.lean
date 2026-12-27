import FastLoop.Preservation

namespace FastLoop

variable {Token Input State KV Out Logits Noise : Type} [DecidableEq Token]
variable (C : Config) (M : Model Token Input State KV Out Logits Noise)
variable (B : Prefill Token KV Out Logits Noise)

/-- The Boolean controls only optional appends. A committing head always
    installs its final prediction if it would otherwise leave the window empty. -/
def run (draft : Nat → Bool) : Nat → Machine Token State KV Out C
  | 0 => init C M B
  | passes+1 => step C M B (run draft passes) (draft passes)

theorem run_invariant (draft : Nat → Bool) (passes : Nat) :
    Invariant C M B (run C M B draft passes) := by
  induction passes with
  | zero => exact invariant_init C M B
  | succ n ih => exact invariant_step C M B ih (draft n)

/-- Prefill emits at P. This function reports subsequent emissions, from the
    pass numbered `passes` (the first advance is pass zero). -/
def emitted (draft : Nat → Bool) (passes : Nat) : Option (Nat × Token) :=
  let before := run C M B draft passes
  if commits C before then some (before.L+1, propose C M B before before.L) else none

theorem step_position (s : Machine Token State KV Out C) (allow : Bool) :
    (step C M B s allow).L = if commits C s then s.L+1 else s.L := by
  unfold step appendDraft
  split <;> by_cases hc : commits C s <;> simp [coreStep, hc]

theorem head_advances (s : Machine Token State KV Out C) (allow : Bool)
    (ok : Invariant C M B s) (hc : ¬commits C s) :
    ((step C M B s allow).rows s.L).count = (s.rows s.L).count+1 := by
  have hne := Nat.ne_of_lt (cut_bounds C M B ok).2
  have ht := (trimmed_bounds C M B ok).1
  unfold step appendDraft
  split <;> simp [coreStep, hc, put, show s.L ≠ s.L + trimmedSize C M B s by omega,
    trimmedRow, hne, advancedRow]

theorem emitted_exact (draft : Nat → Bool) (passes p : Nat) (token : Token)
    (h : emitted C M B draft passes = some (p, token)) :
    p = (run C M B draft passes).L+1 ∧ token = reference C M B p := by
  unfold emitted at h
  dsimp only at h
  split at h
  · rename_i hc
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h).symm
    exact ⟨rfl, proposal_head C M B (run_invariant C M B draft passes) hc⟩
  · cases h

def rank (s : Machine Token State KV Out C) : Nat := s.L * C.K + (s.rows s.L).count

theorem rank_step (s : Machine Token State KV Out C) (allow : Bool)
    (ok : Invariant C M B s) :
    rank C s + 1 ≤ rank C (step C M B s allow) := by
  unfold rank
  rw [step_position]
  by_cases hc : commits C s
  · simp only [hc, if_true, Nat.add_mul, Nat.one_mul]
    unfold commits at hc
    omega
  · simp only [hc, if_false, head_advances C M B s allow ok hc]
    omega

theorem rank_run (draft : Nat → Bool) (start extra : Nat) :
    rank C (run C M B draft start) + extra ≤ rank C (run C M B draft (start+extra)) := by
  induction extra with
  | zero => simp
  | succ n ih =>
    have next := rank_step C M B (run C M B draft (start+n)) (draft (start+n))
      (run_invariant C M B draft (start+n))
    change _ ≤ rank C (run C M B draft (start+n+1)) at next
    change rank C (run C M B draft start) + (n+1) ≤
      rank C (run C M B draft (start+n+1))
    omega

/-- From any pass boundary, there is at least one emission in the next K passes. -/
theorem progress_from (draft : Nat → Bool) (start : Nat) :
    (run C M B draft start).L < (run C M B draft (start+C.K)).L := by
  have h := rank_run C M B draft start C.K
  let prev := run C M B draft start
  let next := run C M B draft (start+C.K)
  change rank C prev + C.K ≤ rank C next at h
  change prev.L < next.L
  have below := (run_invariant C M B draft (start+C.K)).belowK next.L
    (head_live C M B (run_invariant C M B draft (start+C.K)))
  change (next.rows next.L).count < C.K at below
  unfold rank at h
  apply Nat.lt_of_not_ge
  intro le
  have mulLe := Nat.mul_le_mul_right C.K le
  omega

theorem prefix_bound (draft : Nat → Bool) (n : Nat) :
    B.P+n ≤ (run C M B draft (n*C.K)).L := by
  induction n with
  | zero => simp [run, init]
  | succ n ih =>
    have forward := progress_from C M B draft (n*C.K)
    rw [Nat.succ_mul]
    omega

/-- If the head has reached p, a pass emitted p (for positions after prefill). -/
theorem emission_reached (draft : Nat → Bool) (bound p : Nat)
    (hp : B.P < p) (reached : p ≤ (run C M B draft bound).L) :
    ∃ passes < bound, emitted C M B draft passes = some (p, reference C M B p) := by
  induction bound with
  | zero => simp [run, init] at reached; omega
  | succ n ih =>
    by_cases prior : p ≤ (run C M B draft n).L
    · obtain ⟨i, hi, eq⟩ := ih prior
      exact ⟨i, by omega, eq⟩
    · have move := step_position C M B (run C M B draft n) (draft n)
      change (run C M B draft (n+1)).L = _ at move
      by_cases hc : commits C (run C M B draft n)
      · rw [if_pos hc] at move
        have pos : (run C M B draft n).L+1 = p := by omega
        have sample := proposal_head C M B (run_invariant C M B draft n) hc
        exact ⟨n, Nat.lt_succ_self n, by simp [emitted, hc, sample, pos]⟩
      · rw [if_neg hc] at move
        omega

/-- Pathwise exactness and bounded progress for one fixed model, prefill, and
    noise field. All positions are absolute. The token at P is emitted before
    any pass. The next n tokens all appear within n*K passes. -/
theorem pathwise_exactness (draft : Nat → Bool) :
    first M B = reference C M B B.P ∧
    (∀ passes p token, emitted C M B draft passes = some (p, token) →
      p = (run C M B draft passes).L+1 ∧ token = reference C M B p) ∧
    (∀ start, (run C M B draft start).L < (run C M B draft (start+C.K)).L) ∧
    (∀ n > 0, ∃ passes < n*C.K,
      emitted C M B draft passes = some (B.P+n, reference C M B (B.P+n))) :=
  ⟨(reference_first C M B).symm, emitted_exact C M B draft, progress_from C M B draft,
    fun n hn => emission_reached C M B draft _ _ (by omega) (prefix_bound C M B draft n)⟩

#print axioms pathwise_exactness

end FastLoop
