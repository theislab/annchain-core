/-
  annchain's planner contract, as a model with proofs. Check with `lean spec/Annchain.lean` (Lean 4 core, no Mathlib).

  Fields are opaque ids. A step declares the fields it reads and writes, and computes the written values from the
  read ones in any way at all. `check` is the planner: it decides from field sets alone, before any data exists.
  `exec` is execution: it runs on data, refusing a step whose read is missing or whose write would overwrite.

  Proved:
  1. `check_iff_exec`: the planner refuses exactly the chains execution refuses, and when it accepts, the fields it
     predicts are exactly the fields execution leaves.
  2. `exec_keeps_base`: execution never changes a value that was there before (a step only adds fields).
  3. `later_plan`: a later plan run on what an earlier one wrote (the base plus the fields it chose) is checked
     correctly by the same planner; `unwritten_is_refused`: a read of a field the earlier plan made but did not write
     is always refused.
-/

abbrev Field := Nat
abbrev Val := Nat
/-- Data: the value of each field that exists. -/
abbrev Data := Field → Option Val

structure Step where
  reads : List Field
  writes : List Field

/-- A step with its computation: written values from the read ones (any function: the contract does not care). -/
structure Impl where
  step : Step
  run : (Field → Val) → Field → Val

/-- What the planner checks of one step, knowing only which fields exist. -/
def fits (known : List Field) (s : Step) : Bool :=
  s.reads.all (fun f => decide (f ∈ known)) && s.writes.all (fun f => !decide (f ∈ known))

/-- The planner: the fields after the chain, or `none` if a step does not fit. No data is involved. -/
def check : List Field → List Step → Option (List Field)
  | known, [] => some known
  | known, s :: ss => if fits known s then check (s.writes ++ known) ss else none

def defined (d : Data) (f : Field) : Bool := (d f).isSome

/-- One step on data: its writes set from its reads, everything else as it was. -/
def apply (d : Data) (i : Impl) : Data :=
  fun f => if f ∈ i.step.writes then some (i.run (fun g => (d g).getD 0) f) else d f

/-- Execution: each step checked against the data as it is when the step runs. -/
def exec : Data → List Impl → Option Data
  | d, [] => some d
  | d, i :: is =>
    if i.step.reads.all (defined d) && i.step.writes.all (fun f => !defined d f) then exec (apply d i) is else none

/-- `known` lists exactly the fields `d` holds. -/
def Dom (d : Data) (known : List Field) : Prop := ∀ f, defined d f = true ↔ f ∈ known

theorem fits_iff (d : Data) (known : List Field) (h : Dom d known) (s : Step) :
    fits known s = (s.reads.all (defined d) && s.writes.all (fun f => !defined d f)) := by
  have e : ∀ f, decide (f ∈ known) = defined d f := by
    intro f
    rw [Bool.eq_iff_iff, decide_eq_true_iff]
    exact (h f).symm
  have e1 : (fun f => decide (f ∈ known)) = defined d := funext e
  have e2 : (fun f => !decide (f ∈ known)) = (fun f => !defined d f) := funext fun f => by rw [e f]
  unfold fits
  rw [e1, e2]

theorem dom_apply (d : Data) (known : List Field) (h : Dom d known) (i : Impl) :
    Dom (apply d i) (i.step.writes ++ known) := by
  intro f
  simp only [defined, apply, List.mem_append]
  by_cases hw : f ∈ i.step.writes
  · simp [hw]
  · simp only [hw, ite_false, false_or]; exact h f

/-- 1. The planner refuses exactly what execution refuses, and predicts exactly the fields execution leaves. -/
theorem check_iff_exec (is : List Impl) :
    ∀ (d : Data) (known : List Field), Dom d known →
      (check known (is.map Impl.step) = none ↔ exec d is = none) ∧
      (∀ known', check known (is.map Impl.step) = some known' → ∃ d', exec d is = some d' ∧ Dom d' known') := by
  induction is with
  | nil =>
    intro d known h
    refine ⟨by simp [check, exec], ?_⟩
    intro known' hc
    simp only [List.map, check, Option.some.injEq] at hc
    exact ⟨d, rfl, hc ▸ h⟩
  | cons i is ih =>
    intro d known h
    have hf := fits_iff d known h i.step
    simp only [List.map, check, exec]
    cases hfit : fits known i.step
    · rw [hfit] at hf
      simp [← hf]
    · rw [hfit] at hf
      simp only [← hf, ite_true]
      exact ih (apply d i) (i.step.writes ++ known) (dom_apply d known h i)

/-- 2. Execution never changes a value that was there before: a step only adds fields. -/
theorem exec_keeps_base (is : List Impl) :
    ∀ (d d' : Data), exec d is = some d' → ∀ f, defined d f = true → d' f = d f := by
  induction is with
  | nil => intro d d' he f _; simp [exec] at he; rw [he]
  | cons i is ih =>
    intro d d' he f hf
    simp only [exec] at he
    split at he
    · rename_i hok
      have hnot : f ∉ i.step.writes := by
        intro hm
        have := (List.all_eq_true.1 (Bool.and_eq_true_iff.1 hok).2) f hm
        simp_all
      have keep : apply d i f = d f := by simp [apply, hnot]
      have hdef : defined (apply d i) f = true := by simp only [defined, keep]; exact hf
      rw [ih (apply d i) d' he f hdef, keep]
    · contradiction

/-- What a later plan finds on disk: the base's fields and the fields the earlier plan chose to write. -/
def restrict (d : Data) (keep : List Field) : Data := fun f => if f ∈ keep then d f else none

theorem dom_restrict (d : Data) (known' keep : List Field) (h : Dom d known') (hk : ∀ f ∈ keep, f ∈ known') :
    Dom (restrict d keep) keep := by
  intro f
  simp only [defined, restrict]
  by_cases hm : f ∈ keep
  · simp only [hm, ite_true, iff_true]; exact (h f).2 (hk f hm)
  · simp [hm]

/-- 3. A later plan, run on what an earlier plan wrote (the base `known` and the chosen fields `written`, all of which
    the earlier plan's run holds), is checked correctly: the planner's verdict on `known ++ written` is execution's. -/
theorem later_plan (first second : List Impl) (d : Data) (known written after : List Field) (h : Dom d known)
    (hc : check known (first.map Impl.step) = some after) (hw : ∀ f ∈ written, f ∈ after) :
    ∃ d', exec d first = some d' ∧
      (check (known ++ written) (second.map Impl.step) = none ↔
        exec (restrict d' (known ++ written)) second = none) := by
  obtain ⟨d', he, hd⟩ := (check_iff_exec first d known h).2 after hc
  refine ⟨d', he, ?_⟩
  have base_in : ∀ f ∈ known, f ∈ after := by
    intro f hf
    have hdef : defined d f = true := (h f).2 hf
    have keep := exec_keeps_base first d d' he f hdef
    exact (hd f).1 (by simp only [defined, keep]; exact hdef)
  have sub : ∀ f ∈ known ++ written, f ∈ after := by
    intro f hf
    rcases List.mem_append.1 hf with hb | hw'
    · exact base_in f hb
    · exact hw f hw'
  exact (check_iff_exec second (restrict d' (known ++ written)) (known ++ written)
    (dom_restrict d' after (known ++ written) hd sub)).1

/-- A read of a field the earlier plan made but did not write (nor was in the base) is always refused. -/
theorem unwritten_is_refused (known written : List Field) (s : Step) (rest : List Step) (f : Field)
    (hr : f ∈ s.reads) (hn : f ∉ known ++ written) : check (known ++ written) (s :: rest) = none := by
  have : fits (known ++ written) s = false := by
    simp only [fits, Bool.and_eq_false_iff]
    left
    simp only [List.all_eq_false]  -- some read is missing
    exact ⟨f, hr, by simpa using hn⟩
  simp [check, this]
