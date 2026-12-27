import Std

namespace FastLoop

/-- Sufficient ring capacity, including the tighter bound at widths above one. -/
def requiredCapacity (R W : Nat) : Nat :=
  if W = 1 then R else R + W - 2

structure Config where
  K : Nat
  R : Nat
  W : Nat
  capacity : Nat
  kCtx : Nat
  kPos : 0 < K
  wPos : 0 < W
  wLeR : W ≤ R
  capacityGe : requiredCapacity R W ≤ capacity
  ctxPos : 0 < kCtx
  ctxLeK : kCtx ≤ K

/-- Absolute positions in the causal past of a query. -/
abbrev Past (t : Nat) := Fin t

structure Model (Token Input State KV Out Logits Noise : Type) where
  E : (t : Nat) → (Past t → Token) → Token → Input
  start : Input → Nat → Noise → State
  F : (t : Nat) → Nat → Input → State → (Past t → Option KV) → State × KV
  D : (t : Nat) → Input → State → (Past t → Option Out) → Logits × Out
  sample : Logits → Nat → Token

/-- Only prompt positions of the boundary fields are used. Loop entries
    at deep prompt positions still readable at decode start must be supplied. -/
structure Prefill (Token KV Out Logits Noise : Type) where
  P : Nat
  token : Past P → Token
  deep : Past P → Bool
  finalKV : Past P → KV
  plane : Past P → Nat → KV
  outputKV : Past P → Out
  lastLogits : Logits
  noise : Nat → Noise

variable {Token Input State KV Out Logits Noise : Type}
variable (C : Config) (M : Model Token Input State KV Out Logits Noise)
variable (B : Prefill Token KV Out Logits Noise)

def depth (u : Nat) : Nat :=
  if h : u < B.P then (if B.deep ⟨u, h⟩ then C.K else C.kCtx) else C.K

def matching (t u : Nat) : Prop :=
  depth C B u = C.K ∧ t - u < C.R

instance (t u : Nat) : Decidable (matching C B t u) :=
  inferInstanceAs (Decidable (_ ∧ _))

def input (z : Nat → Token) (t : Nat) : Input :=
  M.E t (fun u => if h : u.val < B.P then B.token ⟨u.val, h⟩ else z u.val) (z t)

/-- Loop zero carries an initial state and no recurrent KV. -/
def loops (t : Nat) (x : Input) (context : Nat → Past t → Option KV) :
    Nat → State × Option KV
  | 0 => (M.start x t (B.noise t), none)
  | j+1 =>
    let value := M.F t (j+1) x (loops t x context j).1 (context (j+1))
    (value.1, some value.2)

/-- Evaluate a supplied continuation in sequential position order. The function
    also has a value at prompt positions, but those values are never read. -/
def forced (z : Nat → Token) (t : Nat) (j : Nat) : State × Option KV :=
  loops M B t (input M B z t) (fun l u =>
    if h : u.val < B.P then
      some (if matching C B t u.val then B.plane ⟨u.val, h⟩ l else B.finalKV ⟨u.val, h⟩)
    else
      (forced z u.val (if matching C B t u.val then l else C.K)).2) j
termination_by t

theorem forced_unfold (z : Nat → Token) (t j : Nat) :
    forced C M B z t j =
      loops M B t (input M B z t) (fun l u =>
        if h : u.val < B.P then
          some (if matching C B t u.val then B.plane ⟨u.val, h⟩ l else B.finalKV ⟨u.val, h⟩)
        else
          (forced C M B z u.val (if matching C B t u.val then l else C.K)).2) j := by
  rw [forced]

def outFinal (z : Nat → Token) (u : Nat) : Option Out :=
  if h : u < B.P then some (B.outputKV ⟨u, h⟩)
  else some ((M.D u (input M B z u) (forced C M B z u C.K).1
    (fun v => outFinal z v.val)).2)
termination_by u

def finalOutput (z : Nat → Token) (t : Nat) : Logits × Out :=
  M.D t (input M B z t) (forced C M B z t C.K).1 (fun u => outFinal C M B z u.val)

def predictFinal (z : Nat → Token) (t : Nat) : Token :=
  M.sample (finalOutput C M B z t).1 (t+1)

theorem input_congr {z z' : Nat → Token} {t : Nat}
    (agree : ∀ u ≤ t, z u = z' u) :
    input M B z t = input M B z' t := by
  unfold input
  congr 1
  · funext u
    split
    · rfl
    · exact agree _ (Nat.le_of_lt u.isLt)
  · exact agree _ (Nat.le_refl _)

theorem forced_congr {z z' : Nat → Token} {t j : Nat}
    (agree : ∀ u ≤ t, z u = z' u) :
    forced C M B z t j = forced C M B z' t j := by
  rw [forced_unfold, forced_unfold, input_congr M B agree]
  congr 1
  funext l u
  split
  · rfl
  · exact congrArg Prod.snd
      (forced_congr (t := u.val) (agree := fun v hv => agree v (by have := u.isLt; omega)))
termination_by t

theorem outFinal_congr {z z' : Nat → Token} {t : Nat}
    (agree : ∀ u ≤ t, z u = z' u) :
    outFinal C M B z t = outFinal C M B z' t := by
  rw [outFinal, outFinal]
  split
  · rfl
  · rw [input_congr M B agree, forced_congr C M B agree]
    congr 3
    funext u
    exact outFinal_congr (t := u.val) (fun v hv => agree v (by have := u.isLt; omega))
termination_by t

theorem predictFinal_congr {z z' : Nat → Token} {t : Nat}
    (agree : ∀ u ≤ t, z u = z' u) :
    predictFinal C M B z t = predictFinal C M B z' t := by
  unfold predictFinal finalOutput
  rw [input_congr M B agree, forced_congr C M B agree]
  congr 3
  funext u
  exact outFinal_congr C M B fun v hv => agree v (by have := u.isLt; omega)

def first : Token := M.sample B.lastLogits B.P

/-- Sequential autoregressive reference. The filler is observationally irrelevant
    by prefix causality. The explicit predecessor argument gives Lean the
    decrease for each lookup made by the supplied prefix function. -/
def reference (t : Nat) : Token :=
  if h : B.P < t then
    predictFinal C M B
      (fun u => if _hu : u < t then reference u else first M B) (t-1)
  else first M B
termination_by t

theorem reference_first : reference C M B B.P = first M B := by
  rw [reference]
  simp

theorem reference_next {t : Nat} (ht : B.P ≤ t) :
    reference C M B (t+1) = predictFinal C M B (reference C M B) t := by
  rw [reference]
  have h : B.P < t+1 := by omega
  simp only [h, dite_true, Nat.add_sub_cancel]
  apply predictFinal_congr
  intro u hu
  simp [show u < t+1 by omega]

end FastLoop
