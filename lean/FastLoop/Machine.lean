import FastLoop.Model

namespace FastLoop

/-- Planes are keyed by loop number. Each has exactly capacity addressable slots. -/
abbrev Ring (KV : Type) (capacity : Nat) := Nat → Fin capacity → Option KV

theorem capacity_window (C : Config) : C.W - 1 < C.capacity := by
  have hw := C.wPos
  have hR := C.wLeR
  have hc := C.capacityGe
  unfold requiredCapacity at hc
  split at hc <;> omega

theorem capacity_pos (C : Config) : 0 < C.capacity :=
  Nat.lt_of_le_of_lt (Nat.zero_le _) (capacity_window C)

theorem capacity_recent (C : Config) : C.R ≤ C.capacity := by
  have hw := C.wPos
  have hc := C.capacityGe
  unfold requiredCapacity at hc
  split at hc <;> omega

def slot (C : Config) (u : Nat) : Fin C.capacity :=
  ⟨u % C.capacity, Nat.mod_lt _ (capacity_pos C)⟩

def Ring.read {KV : Type} (C : Config) (ring : Ring KV C.capacity) (u j : Nat) :=
  ring j (slot C u)

/-- Write the batch in increasing position order. A missing value leaves the
    corresponding plane untouched. Computation of the batch uses the old ring. -/
def paint {KV : Type} (C : Config) (ring : Ring KV C.capacity) (lo : Nat)
    (data : Nat → Nat → Option KV) : Nat → Ring KV C.capacity
  | 0 => ring
  | n+1 => fun j address =>
      if slot C (lo+n) = address then
        (data (lo+n) j).or (paint C ring lo data n j address)
      else paint C ring lo data n j address

theorem slot_unique (C : Config) {u v : Nat} (hu : u < v + C.capacity)
    (hv : v < u + C.capacity) (same : slot C u = slot C v) : u = v := by
  have hm := congrArg Fin.val same
  change u % C.capacity = v % C.capacity at hm
  have hU := Nat.mod_add_div u C.capacity
  have hV := Nat.mod_add_div v C.capacity
  rcases Nat.lt_trichotomy (u / C.capacity) (v / C.capacity) with h | h | h
  · have hp := Nat.mul_le_mul_left C.capacity (show u / C.capacity + 1 ≤ v / C.capacity by omega)
    rw [Nat.mul_succ] at hp
    omega
  · rw [h] at hU
    omega
  · have hp := Nat.mul_le_mul_left C.capacity (show v / C.capacity + 1 ≤ u / C.capacity by omega)
    rw [Nat.mul_succ] at hp
    omega

theorem paint_read {KV : Type} (C : Config) (ring : Ring KV C.capacity) (lo n u j : Nat)
    (data : Nat → Nat → Option KV)
    (unique : ∀ v, lo ≤ v → v < lo+n → slot C v = slot C u →
      data v j ≠ none → v = u) :
    (paint C ring lo data n).read C u j =
      if lo ≤ u ∧ u < lo+n then (data u j).or (ring.read C u j) else ring.read C u j := by
  induction n with
  | zero => simp [paint, show ¬(lo ≤ u ∧ u < lo) by omega]
  | succ n ih =>
    unfold Ring.read at *
    simp only [paint, ih (fun v hv hv' => unique v hv (by omega))]
    by_cases equal : lo+n = u
    · have inside : lo ≤ u ∧ u < lo+(n+1) := by omega
      have outside : ¬(lo ≤ u ∧ u < lo+n) := by omega
      simp [equal, inside, outside]
    · have sameRange : (lo ≤ u ∧ u < lo+(n+1)) ↔ (lo ≤ u ∧ u < lo+n) := by omega
      simp only [sameRange]
      split
      · rename_i collision
        have empty : data (lo+n) j = none := by
          cases h : data (lo+n) j with
          | none => rfl
          | some value =>
            exact False.elim (equal (unique (lo+n) (by omega) (by omega) collision (by simp [h])))
        simp [empty]
      · rfl

/-- Scan the first n edges, returning n if they all agree. -/
def firstMismatch (agrees : Nat → Bool) : Nat → Nat
  | 0 => 0
  | n+1 =>
    let earlier := firstMismatch agrees n
    if earlier < n then earlier else if agrees n then n+1 else n

theorem firstMismatch_spec (agrees : Nat → Bool) (n : Nat) :
    let i := firstMismatch agrees n
    i ≤ n ∧ (∀ k < i, agrees k = true) ∧ (i < n → agrees i = false) := by
  induction n with
  | zero => simp [firstMismatch]
  | succ n ih =>
    obtain ⟨hle, before, atBad⟩ := ih
    simp only [firstMismatch]
    split
    · rename_i h
      exact ⟨by omega, before, fun _ => atBad h⟩
    · rename_i h
      have heq : firstMismatch agrees n = n := by omega
      rw [heq] at before
      split
      · rename_i hm
        exact ⟨Nat.le_refl _, fun k hk => by
          by_cases e : k = n
          · simpa [e] using hm
          · exact before k (by omega), by omega⟩
      · rename_i hm
        exact ⟨by omega, before, fun _ => by simpa using hm⟩

structure Row (Token State : Type) where
  token : Token
  count : Nat
  state : Option State

def reset {Token State : Type} (token : Token) : Row Token State := ⟨token, 0, none⟩

/-- Only rows in [L, L+n) are live. The unbounded backing functions for committed
    positions model the final caches; only the recurrent loop planes are rings. -/
structure Machine (Token State KV Out : Type) (C : Config) where
  L : Nat
  n : Nat
  rows : Nat → Row Token State
  committed : Nat → Token
  finalKV : Nat → Option KV
  finalOut : Nat → Option Out
  ring : Ring KV C.capacity

variable {Token Input State KV Out Logits Noise : Type}
variable (C : Config) (M : Model Token Input State KV Out Logits Noise)
variable (B : Prefill Token KV Out Logits Noise)
variable [DecidableEq Token]

def tape (s : Machine Token State KV Out C) (u : Nat) : Token :=
  if u < s.L then s.committed u else (s.rows u).token

def put {α : Type} (f : Nat → α) (u : Nat) (value : α) : Nat → α :=
  fun v => if v = u then value else f v

def init : Machine Token State KV Out C where
  L := B.P
  n := 1
  rows := fun _ => reset (first M B)
  committed := fun u => if h : u < B.P then B.token ⟨u, h⟩ else first M B
  finalKV := fun u => if h : u < B.P then some (B.finalKV ⟨u, h⟩) else none
  finalOut := fun u => if h : u < B.P then some (B.outputKV ⟨u, h⟩) else none
  ring := paint C (fun _ _ => none) (B.P+1-C.R) (fun u j =>
    if h : u < B.P then
      if depth C B u = C.K ∧ 0 < j ∧ j ≤ C.K then some (B.plane ⟨u, h⟩ j) else none
    else none) (B.P - (B.P+1-C.R))

def startState (s : Machine Token State KV Out C) (t : Nat) : State :=
  if (s.rows t).count = 0 then M.start (input M B (tape C s) t) t (B.noise t)
  else (s.rows t).state.getD (M.start (input M B (tape C s) t) t (B.noise t))

def readKV (s : Machine Token State KV Out C) (t j : Nat) (u : Past t) : Option KV :=
  if matching C B t u.val then s.ring.read C u.val j else s.finalKV u.val

def advance (s : Machine Token State KV Out C) (t : Nat) : State × KV :=
  let j := (s.rows t).count + 1
  M.F t j (input M B (tape C s) t) (startState C M B s t) (readKV C B s t j)

def advancedRow (s : Machine Token State KV Out C) (t : Nat) : Row Token State :=
  ⟨(s.rows t).token, (s.rows t).count + 1, some (advance C M B s t).1⟩

/-- Output-block KV is produced causally using the post-pass recurrent states
    of in-flight predecessors. Each may be at a different depth. -/
def postOutput (s : Machine Token State KV Out C) (t : Nat) : Logits × Out :=
  M.D t (input M B (tape C s) t) (advance C M B s t).1
    (fun u => if u.val < s.L then s.finalOut u.val else some (postOutput s u.val).2)
termination_by t

def propose (s : Machine Token State KV Out C) (t : Nat) : Token :=
  M.sample (postOutput C M B s t).1 (t+1)

def agrees (s : Machine Token State KV Out C) (i : Nat) : Bool :=
  decide (propose C M B s (s.L+i) = (s.rows (s.L+i+1)).token)

def cut (s : Machine Token State KV Out C) : Nat :=
  firstMismatch (agrees C M B s) (s.n-1)

def cutAt (s : Machine Token State KV Out C) : Nat := s.L + cut C M B s + 1

def replacement (s : Machine Token State KV Out C) : Token :=
  propose C M B s (s.L + cut C M B s)

def trimmedSize (s : Machine Token State KV Out C) : Nat :=
  min s.n (cut C M B s + 2)

def trimmedRow (s : Machine Token State KV Out C) (t : Nat) : Row Token State :=
  if t = cutAt C M B s then reset (replacement C M B s) else advancedRow C M B s t

def wrote (s : Machine Token State KV Out C) (t j : Nat) : Option KV :=
  if j = (s.rows t).count + 1 then some (advance C M B s t).2 else none

def rotatedRing (s : Machine Token State KV Out C) : Ring KV C.capacity :=
  paint C s.ring s.L (wrote C M B s) s.n

def commits (s : Machine Token State KV Out C) : Prop :=
  (s.rows s.L).count + 1 = C.K

instance (s : Machine Token State KV Out C) : Decidable (commits C s) :=
  inferInstanceAs (Decidable (_ = _))

/-- Advance, check the first mismatch, then commit. Physical loop writes
    include discarded rows, which cease to be live immediately. -/
def coreStep (s : Machine Token State KV Out C) : Machine Token State KV Out C :=
  if commits C s then
    { L := s.L+1
      n := max 1 (trimmedSize C M B s - 1)
      rows := if s.n = 1 then fun _ => reset (propose C M B s s.L) else trimmedRow C M B s
      committed := put s.committed s.L (s.rows s.L).token
      finalKV := put s.finalKV s.L (some (advance C M B s s.L).2)
      finalOut := put s.finalOut s.L (some (postOutput C M B s s.L).2)
      ring := rotatedRing C M B s }
  else
    { s with n := trimmedSize C M B s, rows := trimmedRow C M B s, ring := rotatedRing C M B s }

def appendDraft (source s : Machine Token State KV Out C) (allow : Bool) :
    Machine Token State KV Out C :=
  if allow = true ∧ s.n < C.W ∧ 0 < (s.rows (s.L+s.n-1)).count then
    { s with n := s.n+1
             rows := put s.rows (s.L+s.n) (reset (propose C M B source (s.L+s.n-1))) }
  else s

def step (s : Machine Token State KV Out C) (allow : Bool) : Machine Token State KV Out C :=
  appendDraft C M B s (coreStep C M B s) allow

end FastLoop
