/-
  annchain's planner contract, as a model with proofs. Check with `lean spec/Annchain.lean` (Lean 4 core, no Mathlib).

  Fields are opaque ids. A step declares the fields it reads and writes, and computes the written values from the
  read ones in any way at all. `check` is the planner: it decides from field sets alone, before any data exists.
  `exec` is execution: it runs on data, refusing a step whose read is missing or whose write would overwrite.

  Proved:
  1. `check_iff_exec`: the planner refuses exactly the chains execution refuses, and when it accepts, the fields it
     predicts are exactly the fields execution leaves.
  2. `exec_keeps_base`: execution never changes a value that was there before (a step only adds fields).
  3. `later_plan`: what the planner says a plan wrote (`seen`, as `_written_meta` computes it) is what the plan's run
     writes (`stored`, each target's fields; `seen_is_stored`), and a later plan checked against the first gets the
     same verdict as executing it on the second.
  4. `unprovided_is_refused`: a read that neither the start nor any step of the plan provides is refused, wherever in
     the plan it is.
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

/-- What a later plan finds on disk: the data restricted to the fields written there. -/
def restrict (d : Data) (keep : List Field) : Data := fun f => if f ∈ keep then d f else none

/-- A write target: `some fields`, or `none` for the one that takes every added field no other target names. -/
abbrev Target := Option (List Field)

def named (ts : List Target) : List Field := (ts.filterMap id).flatten

def catchAll (ts : List Target) : Bool := ts.any Option.isNone

def rest (added : List Field) (ts : List Target) : List Field := added.filter (fun f => !decide (f ∈ named ts))

/-- What the planner says a later plan sees of an object (`_written_meta`): the fields it had, the named ones, and,
    with a catch-all target, the rest of the fields the plan added. -/
def seen (known added : List Field) (ts : List Target) : List Field :=
  known ++ named ts ++ (if catchAll ts then rest added ts else [])

/-- What `run` writes: each target's fields, the catch-all taking the added fields no other target names. -/
def stored (added : List Field) (ts : List Target) : List Field :=
  (ts.map fun t => match t with
    | some fs => fs
    | none => rest added ts).flatten

theorem mem_stored (added : List Field) (ts : List Target) (f : Field) :
    f ∈ stored added ts ↔ f ∈ named ts ∨ (catchAll ts = true ∧ f ∈ rest added ts) := by
  simp only [stored, named, catchAll, List.mem_flatten, List.mem_map, List.mem_filterMap, id_eq,
    List.any_eq_true, Option.isNone_iff_eq_none]
  constructor
  · rintro ⟨l, ⟨t, ht, rfl⟩, hf⟩
    cases t with
    | some fs => exact Or.inl ⟨fs, ⟨some fs, ht, rfl⟩, hf⟩
    | none => exact Or.inr ⟨⟨none, ht, rfl⟩, hf⟩
  · rintro (⟨fs, ⟨t, ht, htfs⟩, hf⟩ | ⟨⟨t, ht, htn⟩, hf⟩)
    · subst htfs
      exact ⟨fs, ⟨some fs, ht, rfl⟩, hf⟩
    · subst htn
      exact ⟨rest added ts, ⟨none, ht, rfl⟩, hf⟩

/-- The planner's view of what a plan wrote is what the plan writes. -/
theorem seen_is_stored (known added : List Field) (ts : List Target) (f : Field) :
    f ∈ seen known added ts ↔ f ∈ known ++ stored added ts := by
  rw [List.mem_append, mem_stored]
  simp only [seen, List.mem_append]
  cases catchAll ts <;> simp [or_assoc]

theorem dom_restrict (d : Data) (after keep view : List Field) (h : Dom d after) (hk : ∀ f ∈ keep, f ∈ after)
    (hv : ∀ f, f ∈ view ↔ f ∈ keep) : Dom (restrict d keep) view := by
  intro f
  rw [hv f]
  simp only [defined, restrict]
  by_cases hm : f ∈ keep
  · simp only [hm, ite_true, iff_true]; exact (h f).2 (hk f hm)
  · simp [hm]

/-- 3. A later plan reads what an earlier plan wrote. The planner checks it against what it says the earlier plan
    wrote (`seen`, the base plus the targets' fields); execution runs it on what the earlier plan's run left on disk
    (`restrict`, to the base plus `stored`). For any targets naming fields the plan added, the verdicts agree. -/
theorem later_plan (first second : List Impl) (d : Data) (known after : List Field) (ts : List Target)
    (h : Dom d known) (hc : check known (first.map Impl.step) = some after)
    (hn : ∀ f ∈ named ts, f ∈ after ∧ f ∉ known) :
    ∃ d', exec d first = some d' ∧
      (check (seen known (after.filter (fun f => !decide (f ∈ known))) ts) (second.map Impl.step) = none ↔
        exec (restrict d' (known ++ stored (after.filter (fun f => !decide (f ∈ known))) ts)) second = none) := by
  obtain ⟨d', he, hd⟩ := (check_iff_exec first d known h).2 after hc
  refine ⟨d', he, ?_⟩
  have base_in : ∀ f ∈ known, f ∈ after := by
    intro f hf
    have hdef : defined d f = true := (h f).2 hf
    have keep := exec_keeps_base first d d' he f hdef
    exact (hd f).1 (by simp only [defined, keep]; exact hdef)
  have sub : ∀ f ∈ known ++ stored (after.filter (fun f => !decide (f ∈ known))) ts, f ∈ after := by
    intro f hf
    rcases List.mem_append.1 hf with hb | hs
    · exact base_in f hb
    · rcases (mem_stored _ ts f).1 hs with hnm | ⟨_, hr⟩
      · exact (hn f hnm).1
      · simp only [rest, List.mem_filter] at hr
        exact hr.1.1
  exact (check_iff_exec second _ _
    (dom_restrict d' after _ _ hd sub (seen_is_stored known _ ts))).1

theorem fits_reads (known : List Field) (s : Step) (h : fits known s = true) : ∀ f ∈ s.reads, f ∈ known := by
  intro f hf
  have := (List.all_eq_true.1 (Bool.and_eq_true_iff.1 h).1) f hf
  simpa using this

/-- 4. A read of a field that neither the start nor any step of the plan provides is refused, wherever in the plan it
    is: in particular, a later plan's read of an intermediate the earlier plan made but did not write. -/
theorem unprovided_is_refused (ss : List Step) :
    ∀ (known : List Field) (f : Field), f ∉ known → (∀ s ∈ ss, f ∉ s.writes) → (∃ s ∈ ss, f ∈ s.reads) →
      check known ss = none := by
  induction ss with
  | nil => intro _ _ _ _ ⟨_, hs, _⟩; cases hs
  | cons s rest ih =>
    intro known f hk hw ⟨t, ht, hr⟩
    simp only [check]
    cases hfit : fits known s
    · rfl
    · simp only [ite_true]
      rcases List.mem_cons.1 ht with rfl | ht'
      · exact absurd (fits_reads known t hfit f hr) hk
      · apply ih (s.writes ++ known) f
        · simp only [List.mem_append, not_or]; exact ⟨hw s List.mem_cons_self, hk⟩
        · exact fun u hu => hw u (List.mem_cons_of_mem s hu)
        · exact ⟨t, ht', hr⟩

/-- Not vacuous: had the planner counted every field a plan added as written (`known ++ added`), a later plan would see
    an intermediate the run never wrote. Field 5 is added, the only target names no fields, and 5 is not stored. -/
example : (5 : Field) ∈ ([] : List Field) ++ [5] ∧ (5 : Field) ∉ ([] : List Field) ++ stored [5] [some []] := by decide
