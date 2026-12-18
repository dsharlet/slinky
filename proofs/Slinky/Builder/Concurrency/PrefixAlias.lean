/-
Unwinding `PrefixEval` for non-serial loop targets through `aliasInPlace` (`OuterAllocMap`,
`InPlaceBodySteps`, lockstep / `checkStmts` / `checkBodyB` / `tryAliasTarget` / `aliasInPlaceStep`
/ `aliasInPlace` prefix-unwinding theorems).
-/

module

public import Slinky.Builder.Concurrency.PrefixEval

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: `OuterAllocMap` & `InPlaceBodySteps` -/

theorem allocCompat_trans {a₁ a₂ a₃ : Alloc}
    (h12 : AllocCompat a₁ a₂) (h23 : AllocCompat a₂ a₃) : AllocCompat a₁ a₃ := by
  refine ⟨h12.1.trans h23.1, h12.2.1.trans h23.2.1, h12.2.2.1.trans h23.2.2.1, ?_⟩
  rcases h12.2.2.2 with hEq12 | ⟨hL12, hU1, hU2⟩
  · rw [hEq12]; exact h23.2.2.2
  · rcases h23.2.2.2 with hEq23 | ⟨hL23, _, hU3⟩
    · rw [← hEq23]; exact Or.inr ⟨hL12, hU1, hU2⟩
    · exact Or.inr ⟨hL12.trans hL23, hU1, hU3⟩

/-- Injective allocation correspondence between optimized and raw states/environments on
    variables satisfying `mentions`. Used to relate outer buffer variables entering a parallel
    loop across `aliasInPlace` passes. -/
structure OuterAllocMap (mentions : Var → Bool) (φ : AllocId → Option AllocId)
    (stOpt stOrig : RuntimeState) (envOpt envOrig : Env) : Prop where
  val_rel : ∀ v, mentions v = true →
    match envOpt v, envOrig v with
    | none, none => True
    | some r₁, some r₂ => ValRel φ r₁ r₂
    | _, _ => False
  dom_lt : ∀ id₁ id₂, φ id₁ = some id₂ →
    id₁.id < stOpt.heap.allocs.length ∧ id₂.id < stOrig.heap.allocs.length
  inj : ∀ id₁ id₂ idOrig, φ id₁ = some idOrig → φ id₂ = some idOrig → id₁ = id₂
  alloc_compat : ∀ id₁ id₂ a₁ a₂, φ id₁ = some id₂ →
    stOpt.heap.get? id₁ = some a₁ → stOrig.heap.get? id₂ = some a₂ →
    AllocCompat a₁ a₂
  sems_eq : stOpt.sems = stOrig.sems

private theorem backingRel_bind {φ₁ φ₂ : AllocId → Option AllocId} {bk₁ bk₂ bk₃ : BufBacking}
    (h12 : BackingRel φ₁ bk₁ bk₂) (h23 : BackingRel φ₂ bk₂ bk₃) :
    BackingRel (fun id => (φ₁ id).bind φ₂) bk₁ bk₃ := by
  cases bk₁ <;> cases bk₂ <;> cases bk₃ <;> simp only [BackingRel] at h12 h23 ⊢
  · rw [h12]; exact h23
  · exact h12.trans h23

private theorem valRel_bind {φ₁ φ₂ : AllocId → Option AllocId} {r₁ r₂ r₃ : RuntimeVal}
    (h12 : ValRel φ₁ r₁ r₂) (h23 : ValRel φ₂ r₂ r₃) :
    ValRel (fun id => (φ₁ id).bind φ₂) r₁ r₃ := by
  cases r₁ <;> cases r₂ <;> cases r₃ <;> try exact False.elim h12
  all_goals try exact False.elim h23
  · exact h12.trans h23
  · exact ⟨h12.1.trans h23.1, h12.2.1.trans h23.2.1, h12.2.2.1.trans h23.2.2.1,
      backingRel_bind h12.2.2.2 h23.2.2.2⟩
  · rename_i p₁ p₂ p₃
    cases p₁ <;> cases p₂ <;> cases p₃ <;> try exact False.elim h12
    all_goals try exact False.elim h23
    · trivial
    · exact ⟨h12.1.trans h23.1, backingRel_bind h12.2 h23.2⟩
  · exact h12.trans h23

theorem OuterAllocMap.refl {mentions : Var → Bool} {st : RuntimeState} {env : Env}
    (hIds : EnvIdsLt st.heap.allocs.length env) :
    OuterAllocMap mentions (fun id => if id.id < st.heap.allocs.length then some id else none)
      st st env env where
  val_rel := fun v _ => by
    cases hv : env v with
    | none => trivial
    | some rv =>
      have hLt := hIds v rv hv
      cases rv with
      | int _ | task _ => rfl
      | buf b =>
        refine ⟨rfl, rfl, rfl, ?_⟩
        cases hBk : b.backing with
        | none => trivial
        | const _ => rfl
        | alloc id => simp [BackingRel, hLt id hBk]
      | ptr p? =>
        cases p? with
        | none => trivial
        | some p =>
          refine ⟨rfl, ?_⟩
          cases hBk : p.backing with
          | none => trivial
          | const _ => rfl
          | alloc id => simp [BackingRel, hLt id hBk]
  dom_lt := fun id₁ id₂ h => by
    split at h; · cases h; exact ⟨‹_›, ‹_›⟩
    · cases h
  inj := fun id₁ id₂ idO h1 h2 => by
    split at h1; swap; · cases h1
    split at h2; swap; · cases h2
    exact (Option.some.inj h1).trans (Option.some.inj h2).symm
  alloc_compat := fun id₁ id₂ a₁ a₂ h h1 h2 => by
    split at h; swap; · cases h
    cases h; rw [h1, Option.some.injEq] at h2; subst a₂; exact allocCompat_refl _
  sems_eq := rfl

theorem OuterAllocMap.trans {m₁ m₂ : Var → Bool} {φ₁ φ₂ : AllocId → Option AllocId}
    {st₁ st₂ st₃ : RuntimeState} {env₁ env₂ env₃ : Env}
    (hSub : ∀ v, m₁ v = true → m₂ v = true)
    (h12 : OuterAllocMap m₁ φ₁ st₁ st₂ env₁ env₂)
    (h23 : OuterAllocMap m₂ φ₂ st₂ st₃ env₂ env₃) :
    OuterAllocMap m₁ (fun id => (φ₁ id).bind φ₂) st₁ st₃ env₁ env₃ where
  val_rel := fun v hv => by
    have h1 := h12.val_rel v hv
    have h2 := h23.val_rel v (hSub v hv)
    cases e1 : env₁ v <;> cases e2 : env₂ v <;> cases e3 : env₃ v <;> simp only [e1, e2, e3] at h1 h2 ⊢
    exact valRel_bind h1 h2
  dom_lt := fun id₁ id₃ h => by
    cases h1 : φ₁ id₁ with
    | none => simp [h1] at h
    | some id₂ => rw [h1] at h; exact ⟨(h12.dom_lt _ _ h1).1, (h23.dom_lt _ _ h).2⟩
  inj := fun id₁ id₂ id₃ h1 h2 => by
    cases hf1 : φ₁ id₁ with
    | none => simp [hf1] at h1
    | some m1 =>
      cases hf2 : φ₁ id₂ with
      | none => simp [hf2] at h2
      | some m2 =>
        rw [hf1] at h1; rw [hf2] at h2
        have hEq := h23.inj m1 m2 id₃ h1 h2; subst hEq
        exact h12.inj id₁ id₂ m1 hf1 hf2
  alloc_compat := fun id₁ id₃ a₁ a₃ h hG1 hG3 => by
    cases h1 : φ₁ id₁ with
    | none => simp [h1] at h
    | some id₂ =>
      rw [h1] at h
      have hLt2 := (h12.dom_lt _ _ h1).2
      have hG2 : st₂.heap.get? id₂ = some (st₂.heap.allocs[id₂.id]'hLt2) := List.getElem?_eq_getElem hLt2
      exact allocCompat_trans (h12.alloc_compat _ _ _ _ h1 hG1 hG2) (h23.alloc_compat _ _ _ _ h hG2 hG3)
  sems_eq := h12.sems_eq.trans h23.sems_eq

theorem OuterAllocMap.of_state_env {mentions : Var → Bool} {n₀ : Nat}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hSt : StateRel n₀ φ mask stOpt stOrig)
    (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig) :
    OuterAllocMap mentions φ stOpt stOrig envOpt envOrig where
  val_rel := fun v _ => hE.val_rel v
  dom_lt := hSt.1.dom_lt
  inj := hSt.1.inj
  alloc_compat := fun i1 i2 a1 a2 hφ h1 h2 => (hSt.1.alloc_rel i1 i2 a1 a2 hφ h1 h2).1
  sems_eq := hSt.2.1

theorem OuterAllocMap.of_env_congr {mentions : Var → Bool} {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {envOpt envOpt' envOrig envOrig' : Env}
    (hM : OuterAllocMap mentions φ stOpt stOrig envOpt' envOrig')
    (hOpt : ∀ v, mentions v = true → envOpt v = envOpt' v)
    (hOrig : ∀ v, mentions v = true → envOrig v = envOrig' v) :
    OuterAllocMap mentions φ stOpt stOrig envOpt envOrig where
  val_rel := fun v hv => by rw [hOpt v hv, hOrig v hv]; exact hM.val_rel v hv
  dom_lt := hM.dom_lt
  inj := hM.inj
  alloc_compat := hM.alloc_compat
  sems_eq := hM.sems_eq

/-- Multi-step sequence of `aliasInPlaceStep` rewrites on a loop body. -/
inductive InPlaceBodySteps : Stmt → Stmt → Prop where
  | refl (s : Stmt) : InPlaceBodySteps s s
  | step {s₁ s₂ s₃ : Stmt} : aliasInPlaceStep s₁ = some s₂ → InPlaceBodySteps s₂ s₃ → InPlaceBodySteps s₁ s₃

theorem InPlaceBodySteps.trans {s₁ s₂ s₃ : Stmt}
    (h12 : InPlaceBodySteps s₁ s₂) (h23 : InPlaceBodySteps s₂ s₃) : InPlaceBodySteps s₁ s₃ := by
  induction h12 with
  | refl => exact h23
  | step hSt _ ih => exact .step hSt (ih h23)

private theorem option_ite_map_eq_some' {α β : Type} {c : Bool} {x : Option α} {f : α → β} {y : β}
    (h : (if c then none else x.map f) = some y) : c = false ∧ ∃ a, x = some a ∧ f a = y := by
  cases c with
  | false => simp only [Bool.false_eq_true, ↓reduceIte, Option.map_eq_some_iff] at h; exact ⟨rfl, h⟩
  | true => simp at h

theorem tryAliasTarget_mentions_sub {symA : Var} {storageA : MemoryType} {esA : Expr}
    {dimsA : List DimExpr} :
    ∀ {aliasesA shadowed : List Var} {s s' : Stmt},
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      ∀ v, stmtMentionsVar v s' = true → v = symA ∨ stmtMentionsVar v s = true
  | aliasesA, shadowed, s, s', hTry, v, hm => by
    match s with
    | .allocate symB storageB esB dimsB bodyB =>
      rcases tryAliasTarget_allocate_inv hTry with ⟨_, _, hDir⟩ | ⟨_, bodyB', hTryB, rfl⟩
      · rcases hDir with ⟨_, rfl⟩ | ⟨bounds, hComp, rfl⟩
        · rw [stmtMentionsVar_cloneBuffer] at hm; simp_bool at hm
          rcases hm with (h1 | h2) | h3
          · exact Or.inr (by simp [stmtMentionsVar_allocate, h1])
          · exact Or.inl h2.symm
          · exact Or.inr (by simp [stmtMentionsVar_allocate, h3])
        · obtain ⟨_, _, _, _, _, _, _, _, rfl, _, _⟩ := checkInPlaceCompat_inv hComp
          rw [stmtMentionsVar_cropBuffer] at hm; simp_bool at hm
          rcases hm with ((h1 | h2) | h3) | h4
          · exact Or.inr (by simp [stmtMentionsVar_allocate, h1])
          · exact Or.inl h2.symm
          · obtain ⟨_, hMem, hIv⟩ := List.any_eq_true.mp h3
            obtain ⟨de, hde, rfl⟩ := List.mem_map.mp hMem
            exact Or.inr (by
              rw [stmtMentionsVar_allocate]; simp_bool
              exact Or.inl (Or.inr (List.any_eq_true.mpr ⟨de, hde, by simp [dimExprMentionsVar, hIv]⟩)))
          · exact Or.inr (by simp [stmtMentionsVar_allocate, h4])
      · rw [stmtMentionsVar_allocate] at hm ⊢; simp_bool at hm ⊢
        rcases hm with ((h1 | h2) | h3) | h4
        · exact Or.inr (Or.inl (Or.inl (Or.inl h1)))
        · exact Or.inr (Or.inl (Or.inl (Or.inr h2)))
        · exact Or.inr (Or.inl (Or.inr h3))
        · exact (tryAliasTarget_mentions_sub hTryB v h4).imp id Or.inr
    | .makeBuffer sym base? es? dims body =>
      obtain ⟨_, body', hTryB, rfl⟩ := option_ite_map_eq_some' hTry
      rw [stmtMentionsVar_makeBuffer] at hm ⊢; simp_bool at hm ⊢
      rcases hm with (((h1 | h2) | h3) | h4) | h5
      · exact Or.inr (Or.inl (Or.inl (Or.inl (Or.inl h1))))
      · exact Or.inr (Or.inl (Or.inl (Or.inl (Or.inr h2))))
      · exact Or.inr (Or.inl (Or.inl (Or.inr h3)))
      · exact Or.inr (Or.inl (Or.inr h4))
      · exact (tryAliasTarget_mentions_sub hTryB v h5).imp id Or.inr
    | .cloneBuffer sym src body =>
      obtain ⟨_, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
      rw [stmtMentionsVar_cloneBuffer] at hm ⊢; simp_bool at hm ⊢
      rcases hm with (h1 | h2) | h3
      · exact Or.inr (Or.inl (Or.inl h1))
      · exact Or.inr (Or.inl (Or.inr h2))
      · exact (tryAliasTarget_mentions_sub hTryB v h3).imp id Or.inr
    | .cropBuffer sym src bounds body =>
      obtain ⟨_, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
      rw [stmtMentionsVar_cropBuffer] at hm ⊢; simp_bool at hm ⊢
      rcases hm with ((h1 | h2) | h3) | h4
      · exact Or.inr (Or.inl (Or.inl (Or.inl h1)))
      · exact Or.inr (Or.inl (Or.inl (Or.inr h2)))
      · exact Or.inr (Or.inl (Or.inr h3))
      · exact (tryAliasTarget_mentions_sub hTryB v h4).imp id Or.inr
    | .cropDim sym src dim bounds body =>
      obtain ⟨_, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
      rw [stmtMentionsVar_cropDim] at hm ⊢; simp_bool at hm ⊢
      rcases hm with ((h1 | h2) | h3) | h4
      · exact Or.inr (Or.inl (Or.inl (Or.inl h1)))
      · exact Or.inr (Or.inl (Or.inl (Or.inr h2)))
      · exact Or.inr (Or.inl (Or.inr h3))
      · exact (tryAliasTarget_mentions_sub hTryB v h4).imp id Or.inr
    | .sliceBuffer sym src atCoords body =>
      obtain ⟨_, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
      rw [stmtMentionsVar_sliceBuffer] at hm ⊢; simp_bool at hm ⊢
      rcases hm with ((h1 | h2) | h3) | h4
      · exact Or.inr (Or.inl (Or.inl (Or.inl h1)))
      · exact Or.inr (Or.inl (Or.inl (Or.inr h2)))
      · exact Or.inr (Or.inl (Or.inr h3))
      · exact (tryAliasTarget_mentions_sub hTryB v h4).imp id Or.inr
    | .sliceDim sym src dim atCoord body =>
      obtain ⟨_, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
      rw [stmtMentionsVar_sliceDim] at hm ⊢; simp_bool at hm ⊢
      rcases hm with ((h1 | h2) | h3) | h4
      · exact Or.inr (Or.inl (Or.inl (Or.inl h1)))
      · exact Or.inr (Or.inl (Or.inl (Or.inr h2)))
      · exact Or.inr (Or.inl (Or.inr h3))
      · exact (tryAliasTarget_mentions_sub hTryB v h4).imp id Or.inr
    | .transpose sym src perm body =>
      obtain ⟨_, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
      rw [stmtMentionsVar_transpose] at hm ⊢; simp_bool at hm ⊢
      rcases hm with (h1 | h2) | h3
      · exact Or.inr (Or.inl (Or.inl h1))
      · exact Or.inr (Or.inl (Or.inr h2))
      · exact (tryAliasTarget_mentions_sub hTryB v h3).imp id Or.inr
    | .letStmt lets body isCl isCo maxS =>
      obtain ⟨_, body', hTryB, rfl⟩ := option_ite_map_eq_some' hTry
      rw [stmtMentionsVar_let] at hm ⊢; simp_bool at hm ⊢
      rcases hm with h1 | h2
      · exact Or.inr (Or.inl h1)
      · exact (tryAliasTarget_mentions_sub hTryB v h2).imp id Or.inr
    | .nop | .callStmt .. | .copyStmt .. | .block _ | .loop .. | .async .. | .check _ =>
      simp [tryAliasTarget] at hTry

mutual

theorem aliasInPlaceStep_mentions_sub :
    ∀ {s s' : Stmt}, aliasInPlaceStep s = some s' →
      ∀ v, stmtMentionsVar v s' = true → stmtMentionsVar v s = true
  | .allocate sym storage es dims body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep
    cases hTry : tryAliasTarget sym storage es dims [sym] [sym] body with
    | some body' =>
      rw [hTry, Option.some.injEq] at hStep; subst s'
      rw [stmtMentionsVar_allocate] at hm ⊢; simp_bool at hm ⊢
      rcases hm with ((h1 | h2) | h3) | h4
      · exact Or.inl (Or.inl (Or.inl h1))
      · exact Or.inl (Or.inl (Or.inr h2))
      · exact Or.inl (Or.inr h3)
      · rcases tryAliasTarget_mentions_sub hTry v h4 with rfl | hB
        · exact Or.inl (Or.inl (Or.inl rfl))
        · exact Or.inr hB
    | none =>
      rw [hTry, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hB, rfl⟩
      rw [stmtMentionsVar_allocate] at hm ⊢; simp_bool at hm ⊢
      exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .letStmt lets body isCl isCo maxS, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_let] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .block stmts, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨stmts', hL, rfl⟩
    exact aliasInPlaceStepList_mentions_sub hL v hm
  | .loop sym mw bounds step? body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_loop] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .makeBuffer sym base? es? dims body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_makeBuffer] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .cloneBuffer sym src body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_cloneBuffer] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .cropBuffer sym src bounds body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_cropBuffer] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .cropDim sym src dim bounds body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_cropDim] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .sliceBuffer sym src atCoords body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_sliceBuffer] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .sliceDim sym src dim atCoord body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_sliceDim] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .transpose sym src perm body, s', hStep, v, hm => by
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep
    rcases hStep with ⟨body', hB, rfl⟩
    rw [stmtMentionsVar_transpose] at hm ⊢; simp_bool at hm ⊢
    exact hm.imp id (aliasInPlaceStep_mentions_sub hB v)
  | .nop, _, h, _, _ | .callStmt .., _, h, _, _ | .copyStmt .., _, h, _, _
  | .async .., _, h, _, _ | .check _, _, h, _, _ => by simp [aliasInPlaceStep] at h

theorem aliasInPlaceStepList_mentions_sub :
    ∀ {ss ss' : List Stmt}, aliasInPlaceStepList ss = some ss' →
      ∀ v, stmtListMentionsVar v ss' = true → stmtListMentionsVar v ss = true
  | [], _, h, _, _ => by cases h
  | s :: rest, ss', hStep, v, hm => by
    unfold aliasInPlaceStepList at hStep
    cases hs : aliasInPlaceStep s with
    | some s' =>
      rw [hs, Option.some.injEq] at hStep; cases hStep
      rw [stmtListMentionsVar_cons] at hm ⊢; simp_bool at hm ⊢
      exact hm.imp (aliasInPlaceStep_mentions_sub hs v) id
    | none =>
      rw [hs, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨rest', hR, rfl⟩
      rw [stmtListMentionsVar_cons] at hm ⊢; simp_bool at hm ⊢
      exact hm.imp id (aliasInPlaceStepList_mentions_sub hR v)

end

theorem InPlaceBodySteps.mentions_sub {s₁ s₂ : Stmt} (h : InPlaceBodySteps s₁ s₂) :
    ∀ v, stmtMentionsVar v s₂ = true → stmtMentionsVar v s₁ = true := by
  induction h with
  | refl => exact fun _ hm => hm
  | step hSt _ ih => exact fun v hm => aliasInPlaceStep_mentions_sub hSt v (ih v hm)

/-! ### Section 2: Shared Sync Helpers & `prefixEval_lockstep_parLoop` -/

local macro "sync_rel " hRel:term ", " hEv:ident " => " hOut:ident : tactic =>
  `(tactic| (
    have hRel__ := $hRel
    rw [$hEv:ident] at hRel__
    split at hRel__ <;> [skip; (rename_i hA__ hB__; first | cases hA__ | cases hB__); cases hRel__]
    rename_i hA__ hB__
    rcases hRel__ with ⟨hV__, hS1__, hS2__⟩
    simp only [Except.ok.injEq, Prod.mk.injEq] at hA__
    rcases hA__ with ⟨hE1__, hE2__⟩
    rw [← hV__, ← hE1__, hS2__] at hB__
    have hSt__ := (hE2__.trans hS1__).symm; try subst hSt__
    have $hOut:ident := hB__))

private theorem lookupBuf_of_envRel {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {tracked : List Var} {hOpt : Heap}
    {envOpt envOrig : Env} (hE : EnvRel n₀ φ mask tracked hOpt envOpt envOrig)
    {v : Var} {b1 : BufferVal} (h1 : envOpt.lookupBuf v = some b1) :
    ∃ b2, envOrig.lookupBuf v = some b2 ∧ BufRel φ b1 b2 ∧ BufCoordMapInRange b1 := by
  have h := envRel_lookupBuf hE v; rw [h1] at h
  cases h2 : envOrig.lookupBuf v with
  | none => simp [h2] at h
  | some b2 => rw [h2] at h; exact ⟨b2, rfl, h.1, h.2.2.1⟩

private theorem alloc_enter_lockstep {n₀ : Nat} {φ : AllocId → Option AllocId}
    {mask : AllocId → Coord → Prop} {tracked : List Var}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (sym : Var) (dims : List DimVal) (es : Int) (storage : MemoryType) :
    let rOpt := stOpt.heap.alloc dims es storage
    let rOrig := stOrig.heap.alloc dims es storage
    let φ₁ : AllocId → Option AllocId := fun id => if id == rOpt.1 then some rOrig.1 else φ id
    StateRel n₀ φ₁ mask { stOpt with heap := rOpt.2.2 } { stOrig with heap := rOrig.2.2 } ∧
    EnvRel n₀ φ₁ mask (tracked.filter (· != sym)) rOpt.2.2
      (envOpt.set sym (.buf rOpt.2.1)) (envOrig.set sym (.buf rOrig.2.1)) := by
  obtain ⟨hH, hExt, hM1, _, hBuf, hMask⟩ := heapRel_alloc_sync hSt.1 dims es storage
  exact ⟨hSt.withHeaps hH,
    envRel_set_buf_unmasked (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt hM1 hE) sym hBuf
      (fun id hBk k => by simp [Heap.alloc] at hBk; subst id; exact hMask k)
      (bufCoordMapInRange_alloc _ _ _ _)
      (fun id _ hBk hLt _ => by simp [Heap.alloc] at hBk; subst id; dsimp only at hLt; have := hSt.1.n0_le_opt; omega)⟩

private theorem stmtListIsPureSeq_append_cons {pre : List Stmt} {s₀ : Stmt} {post : List Stmt}
    (h : stmtListIsPureSeq (pre ++ s₀ :: post) = true) :
    stmtListIsPureSeq pre = true ∧ stmtIsPureSeq s₀ = true ∧ stmtListIsPureSeq post = true := by
  induction pre with
  | nil => simp only [List.nil_append, stmtListIsPureSeq, Bool.and_eq_true] at h; exact ⟨rfl, h.1, h.2⟩
  | cons x xs ih =>
    simp only [List.cons_append, stmtListIsPureSeq, Bool.and_eq_true] at h ⊢
    obtain ⟨h1, h2, h3⟩ := ih h.2; exact ⟨⟨h.1, h1⟩, h2, h3⟩

private theorem allCallsInSpecList_append_cons {spec : PipelineSpec}
    {pre : List Stmt} {s₀ : Stmt} {post : List Stmt}
    (h : AllCallsInSpecList spec (pre ++ s₀ :: post)) :
    AllCallsInSpecList spec pre ∧ AllCallsInSpec spec s₀ ∧ AllCallsInSpecList spec post := by
  induction pre with
  | nil => exact ⟨trivial, h.1, h.2⟩
  | cons x xs ih =>
    obtain ⟨h1, h2, h3⟩ := ih h.2; exact ⟨⟨h.1, h1⟩, h2, h3⟩

private theorem stmtListNoMaskEscape_append_cons {tracked : List Var}
    {pre : List Stmt} {s₀ : Stmt} {post : List Stmt}
    (h : stmtListNoMaskEscape tracked (pre ++ s₀ :: post) = true) :
    stmtListNoMaskEscape tracked pre = true ∧ stmtNoMaskEscape tracked s₀ = true ∧
    stmtListNoMaskEscape tracked post = true := by
  induction pre with
  | nil => simp only [List.nil_append, stmtListNoMaskEscape, Bool.and_eq_true] at h; exact ⟨rfl, h.1, h.2⟩
  | cons x xs ih =>
    simp only [List.cons_append, stmtListNoMaskEscape, Bool.and_eq_true] at h ⊢
    obtain ⟨h1, h2, h3⟩ := ih h.2; exact ⟨⟨h.1, h1⟩, h2, h3⟩

private theorem evalLoopIters_lockstep_sound_aux {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat} {sym : Var} {body : Stmt}
    {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : stmtIsPureSeq body = true) (hCalls : AllCallsInSpec spec body)
    (hEsc : stmtNoMaskEscape (tracked.filter (· != sym)) body = true) :
    ∀ {iters : List Int} {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
      {φ : AllocId → Option AllocId},
      StateRel n₀ φ mask stOpt stOrig → EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig →
      EvalLoopIters (rtEnvSpec opEnv) envOpt stOpt sym body iters (.ok stOpt') →
      ∃ φ' stOrig', EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧
        StateRel n₀ φ' mask stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap
  | [], _, envOrig, _, stOrig, _, φ, hSt, _, hL => by
    cases hL; exact ⟨φ, stOrig, .nil envOrig stOrig sym body, hSt, phiExt_refl _ _ _, heapMetaPreserved_refl _⟩
  | i :: _, _, _, _, _, _, _, hSt, hE, hL => by
    cases hL with | cons_ok hIt hRest =>
      obtain ⟨φ₁, stOrig₁, hIt', hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
        evalStmt_lockstep_sound_to_spec hRef hP hCalls hEsc hSt (envRel_set_int hE sym i) hIt
      obtain ⟨φ₂, stOrig₂, hRest', hSt2, hExt2, hM2Opt⟩ :=
        evalLoopIters_lockstep_sound_aux hRef hP hCalls hEsc hSt1
          (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE) hRest
      exact ⟨φ₂, stOrig₂, .cons_ok hIt' hRest', hSt2,
        phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
        heapMetaPreserved_trans hM1Opt hM2Opt⟩

/-- Lockstep transport of `PrefixEval` under `StateRel` + `EnvRel`, producing an `OuterAllocMap`
    at the reached target statement. -/
theorem prefixEval_lockstep_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat}
    {target : Stmt} {envT : Env} {stT : RuntimeState}
    {s : Stmt} {envOpt envOrig : Env} {stOpt stOrig : RuntimeState}
    {φ : AllocId → Option AllocId} {mask : AllocId → Coord → Prop} {tracked : List Var}
    (hP : stmtIsPureSeq s = true) (hCalls : AllCallsInSpec spec s) (hEsc : stmtNoMaskEscape tracked s = true)
    (hSt : StateRel n₀ φ mask stOpt stOrig) (hE : EnvRel n₀ φ mask tracked stOpt.heap envOpt envOrig)
    (hPre : PrefixEval (rtEnvSpec opEnv) target envT stT s envOpt stOpt) :
    ∃ φ' envOrigT stOrigT,
      PrefixEval (rtEnvSpec opEnv) target envOrigT stOrigT s envOrig stOrig ∧
      OuterAllocMap (fun v => stmtMentionsVar v target) φ' stT stOrigT envT envOrigT := by
  induction hPre generalizing φ tracked stOrig envOrig with
  | here => exact ⟨φ, envOrig, stOrig, .here, OuterAllocMap.of_state_env hSt hE⟩
  | @block stmts pre s₀ post env st st₁ hEq hPreS hSub ih =>
    subst hEq; rw [stmtIsPureSeq_block] at hP; rw [allCallsInSpec_block] at hCalls; rw [stmtNoMaskEscape_block] at hEsc
    obtain ⟨hPPre, hPS0, _⟩ := stmtListIsPureSeq_append_cons hP
    obtain ⟨hCPre, hCS0, _⟩ := allCallsInSpecList_append_cons hCalls
    obtain ⟨hEPre, hES0, _⟩ := stmtListNoMaskEscape_append_cons hEsc
    obtain ⟨φ₁, stOrig₁, hPreOrig, hSt1, hExt1, hM1Opt, _⟩ :=
      evalStmts_lockstep_sound_to_spec hRef hPPre hCPre hEPre hSt hE hPreS
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
      ih hPS0 hCS0 hES0 hSt1 (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE)
    exact ⟨φ', envOrigT, stOrigT, .block rfl hPreOrig hSubOrig, hMap⟩
  | @let_stmt lets body isCl isCo maxS env env₁ st st₁ hL hSub ih =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; rw [allCallsInSpec_let] at hCalls
    rw [stmtNoMaskEscape_let, Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    have hRel := evalLetExprBindings_rel (rtEnvSpec opEnv).exprFns (fun _ => true) lets env envOrig st stOrig hP.1 hE.val_rel
    rw [hL] at hRel
    cases hLOrig : evalLetExprBindings (rtEnvSpec opEnv).exprFns (fun _ => true) envOrig stOrig lets with
    | error _ => rw [hLOrig] at hRel; exact False.elim hRel
    | ok p2 =>
      rcases p2 with ⟨envOrig₁, stOrig₁⟩; rw [hLOrig] at hRel
      rcases hRel with ⟨_, hS1, hS2⟩; subst hS1; subst hS2
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
        ih hP.2 hCalls hEsc.2 hSt (envRel_applyLetEnv isCl hP.1 hEsc.1 hE hL hLOrig)
      exact ⟨φ', envOrigT, stOrigT, .let_stmt hLOrig hSubOrig, hMap⟩
  | @loop symL mwE bounds stepE? body env st st₁ st₂ st₃ st₄ mw step iv itersPre iterCur itersPost
      hMw hBnd hStp hIt hPreL hSub ih =>
    rw [stmtIsPureSeq_loop] at hP; rw [allCallsInSpec_loop] at hCalls; rw [stmtNoMaskEscape_loop] at hEsc; simp_bool at hP
    sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) hP.1.1.1 hE.val_rel, hMw => hMw'
    sync_rel evalIntervalExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) hP.1.1.2 hE.val_rel, hBnd => hBnd'
    sync_rel evalOptIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) 1 hP.1.2 hE.val_rel, hStp => hStp'
    obtain ⟨φ₁, stOrig₄, hPreL', hSt4, hExt4, hM4Opt⟩ :=
      evalLoopIters_lockstep_sound_aux hRef hP.2 hCalls hEsc hSt hE hPreL
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
      ih hP.2 hCalls hEsc hSt4 (envRel_set_int (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt4 hM4Opt hE) symL iterCur)
    exact ⟨φ', envOrigT, stOrigT, .loop hMw' hBnd' hStp' hIt hPreL' hSubOrig, hMap⟩
  | @allocate symA storage esE dims body env st st₁ st₂ elemSize rawDims id buf hAlloc
      hEs hDs hGe hExt hAl hSub ih =>
    rw [stmtIsPureSeq_allocate] at hP; rw [allCallsInSpec_allocate] at hCalls; rw [stmtNoMaskEscape_allocate] at hEsc; simp_bool at hP
    sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) hP.1.1 hE.val_rel, hEs => hEs'
    sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel, hDs => hDs'
    have hEnt := alloc_enter_lockstep hSt hE symA (dropTrailingBroadcasts rawDims) elemSize storage
    rw [hAl] at hEnt
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := ih hP.2 hCalls hEsc hEnt.1 hEnt.2
    exact ⟨φ', envOrigT, stOrigT, .allocate hEs' hDs' hGe hExt rfl hSubOrig, hMap⟩
  | @makeBuffer symM baseE? esE? dims body env st st₁ st₂ st₃ elemSize baseVal? rawDims buf
      hEs hBase hDs hBld hVal hSub ih =>
    rw [stmtIsPureSeq_makeBuffer] at hP; rw [allCallsInSpec_makeBuffer] at hCalls; rw [stmtNoMaskEscape_makeBuffer] at hEsc; simp_bool at hP hEsc
    sync_rel evalOptIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) 0 hP.1.1.2 hE.val_rel, hEs => hEs'
    obtain ⟨baseOrig?, hSt2Eq, hBaseOrig, hBaseRel, hBaseProps⟩ :=
      basePair_sound (stOrig := stOrig) (rtEnvSpec opEnv).exprFns (fun _ => true) hE baseE? baseVal?
        hP.1.1.1 hEsc.1 (by cases baseE? <;> exact hBase)
    subst st₂
    sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel, hDs => hDs'
    obtain ⟨bufOrig, hBld', hMR⟩ := (buildMakeBuffer_sync elemSize rawDims hBaseRel).1 hBld
    have hVal' : bufOrig.validate = true := by unfold BufferVal.validate at hVal ⊢; rw [← hMR.1, ← hMR.2.1]; exact hVal
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
      ih hP.2 hCalls hEsc.2 hSt (envRel_makeBuffer_step hE hBld hMR hBaseProps)
    exact ⟨φ', envOrigT, stOrigT, .makeBuffer hEs' (by cases baseE? <;> exact hBaseOrig) hDs' hBld' hVal' hSubOrig, hMap⟩
  | cloneBuffer hL _ ih =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls; rw [stmtNoMaskEscape_cloneBuffer] at hEsc
    obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := ih hP hCalls hEsc hSt (envRel_clone_step hE hL hL')
    exact ⟨φ', envOrigT, stOrigT, .cloneBuffer hL' hSubOrig, hMap⟩
  | @cropBuffer symC src bounds body env st st₁ srcBuf evB hL hEv _ ih =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropBuffer] at hCalls; rw [stmtNoMaskEscape_cropBuffer] at hEsc
    obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
    sync_rel evalOptIntervalList_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) hP.1 hE.val_rel, hEv => hEv'
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := ih hP.2 hCalls hEsc hSt (envRel_cropBuffer_step hE hL hL' evB)
    exact ⟨φ', envOrigT, stOrigT, .cropBuffer hL' hEv' hSubOrig, hMap⟩
  | @cropDim symC src dim bounds body env st st₁ srcBuf iv hL hEv _ ih =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropDim] at hCalls; rw [stmtNoMaskEscape_cropDim] at hEsc
    obtain ⟨srcOrig, hL', hRel, _⟩ := lookupBuf_of_envRel hE hL
    have hDefEq : (srcBuf.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hRel.2.1]
    rw [hDefEq] at hEv
    sync_rel evalIntervalExprWithDefault_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) (srcOrig.dim dim).bounds hP.1 hE.val_rel, hEv => hEv'
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := ih hP.2 hCalls hEsc hSt (envRel_cropDim_step hE hL hL' dim iv)
    exact ⟨φ', envOrigT, stOrigT, .cropDim hL' hEv' hSubOrig, hMap⟩
  | @sliceBuffer symC src atCoords body env st st₁ srcBuf vals hL hEv _ ih =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceBuffer] at hCalls; rw [stmtNoMaskEscape_sliceBuffer] at hEsc
    obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
    sync_rel evalOptIntExprList_rel (rtEnvSpec opEnv).exprFns (fun _ => true) atCoords env envOrig st stOrig hP.1 hE.val_rel, hEv => hEv'
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := ih hP.2 hCalls hEsc hSt (envRel_sliceBuffer_step hE hL hL' vals)
    exact ⟨φ', envOrigT, stOrigT, .sliceBuffer hL' hEv' hSubOrig, hMap⟩
  | @sliceDim symC src dim atCoord body env st st₁ srcBuf val hL hEv _ ih =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceDim] at hCalls; rw [stmtNoMaskEscape_sliceDim] at hEsc
    obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
    sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := st) (stOrig := stOrig) hP.1 hE.val_rel, hEv => hEv'
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := ih hP.2 hCalls hEsc hSt (envRel_sliceDim_step hE hL hL' dim val)
    exact ⟨φ', envOrigT, stOrigT, .sliceDim hL' hEv' hSubOrig, hMap⟩
  | @transpose symT src perm body env st srcBuf hL _ ih =>
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls
    rw [stmtNoMaskEscape_transpose, Bool.and_eq_true, Bool.not_eq_true'] at hEsc
    obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
    obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := ih hP hCalls hEsc.2 hSt (envRel_transpose_step hEsc.1 hE hL hL' perm)
    exact ⟨φ', envOrigT, stOrigT, .transpose hL' hSubOrig, hMap⟩

/-! ### Section 3: Unwinding `checkStmtsForInPlace` & `checkBodyBForInPlace` -/

private theorem checkStmts_cons_cases {aliasesA aliasesB : List Var} {s : Stmt} {rest : List Stmt}
    (h : checkStmtsForInPlace aliasesA aliasesB (s :: rest) = true) :
    (∃ opId inSyms outSyms scalars attrs, s = .callStmt opId inSyms outSyms scalars attrs ∧
      checkCallForInPlace aliasesA aliasesB inSyms outSyms attrs = true ∧
      exprListMentionsAny aliasesB scalars = false ∧
      stmtListMentionsAny aliasesA rest = false ∧ stmtListNoMaskEscape aliasesB rest = true) ∨
    (stmtMentionsAny aliasesB s = false ∧ checkStmtsForInPlace aliasesA aliasesB rest = true) := by
  unfold checkStmtsForInPlace at h; cases s with
  | callStmt opId inSyms outSyms scalars attrs =>
    dsimp only at h; split at h
    · rename_i hHit; simp_bool at hHit; exact Or.inl ⟨opId, inSyms, outSyms, scalars, attrs, rfl, hHit.1.1.1, hHit.1.1.2, hHit.1.2, hHit.2⟩
    · split at h <;> [(rename_i hN; simp_bool at hN; exact Or.inr ⟨hN, h⟩); cases h]
  | _ => dsimp only at h; split at h <;> [(rename_i hN; simp_bool at hN; exact Or.inr ⟨hN, h⟩); cases h]

private theorem stmtListMentionsAny_append_cons {ws : List Var} {pre : List Stmt} {s₀ : Stmt} {post : List Stmt}
    (h : stmtListMentionsAny ws (pre ++ s₀ :: post) = false) :
    stmtListMentionsAny ws pre = false ∧ stmtMentionsAny ws s₀ = false := by
  constructor
  · exact List.any_eq_false.mpr fun w hw hm =>
      List.any_eq_false.mp h w hw (by
        clear h hw
        induction pre with
        | nil => simp [stmtListMentionsVar] at hm
        | cons x xs ih =>
          simp only [List.cons_append, stmtListMentionsVar, Bool.or_eq_true] at hm ⊢
          exact hm.imp id ih)
  · exact List.any_eq_false.mpr fun w hw hm =>
      List.any_eq_false.mp h w hw (by
        clear h hw
        induction pre with
        | nil => simp [stmtListMentionsVar, hm]
        | cons x xs ih => simp [stmtListMentionsVar, ih])

theorem prefixEval_checkStmts_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} :
    ∀ {aliasesA aliasesB : List Var} {stmts pre : List Stmt} {s₀ : Stmt} {post : List Stmt}
      {φ : AllocId → Option AllocId} {stOpt stOpt₁ stOrig : RuntimeState} {envOpt envOrig : Env},
      stmts = pre ++ s₀ :: post →
      stmtListIsPureSeq stmts = true → AllCallsInSpecList spec stmts →
      checkStmtsForInPlace aliasesA aliasesB stmts = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      EvalStmts (rtEnvSpec opEnv) envOpt stOpt pre (.ok stOpt₁) →
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envT stT s₀ envOpt stOpt₁ →
      ∃ φ' envOrigT stOrigT stOrig₁,
        EvalStmts (rtEnvSpec opEnv) envOrig stOrig pre (.ok stOrig₁) ∧
        PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envOrigT stOrigT s₀ envOrig stOrig₁ ∧
        OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? bodyT)) φ' stT stOrigT envT envOrigT
  | _, _, [], _, _, _, _, _, _, _, _, _, _, _, _, hChk, _, _, _ => by simp [checkStmtsForInPlace] at hChk
  | aliasesA, aliasesB, s :: rest, pre, s₀, post, φ, stOpt, stOpt₁, stOrig, envOpt, envOrig,
      hEq, hP, ⟨hCallS, hCallRest⟩, hChk, hInv, hPre, hSub => by
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP
    cases pre with
    | nil =>
      simp only [List.nil_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
      cases hPre
      rcases checkStmts_cons_cases hChk with ⟨_, _, _, _, _, rfl, _, _, _, _⟩ | ⟨hNMB, _⟩
      · cases hSub
      · have hAgOpt := eraseVars_eq_of_not_mentions hNMB (env := envOpt)
        have hAgOrig := eraseVars_eq_of_not_mentions hNMB (env := envOrig)
        obtain ⟨envTEr, hSubEr, hAgTEr⟩ := prefixEval_env_congr_mentions hP.1 hAgOpt hSub
        obtain ⟨φ', envOrigTEr, stOrigT, hSubOrigEr, hMap⟩ :=
          prefixEval_lockstep_parLoop hRef hP.1 hCallS (stmtNoMaskEscape_nil hP.1) hInv.st_rel hInv.env_noB_rel hSubEr
        obtain ⟨envOrigT, hSubOrig, hAgOrigT⟩ :=
          prefixEval_env_congr_mentions hP.1 (fun v hv => (hAgOrig v hv).symm) hSubOrigEr
        exact ⟨φ', envOrigT, stOrigT, stOrig, .nil _ _, hSubOrig,
          hMap.of_env_congr hAgTEr (fun v hv => (hAgOrigT v hv).symm)⟩
    | cons hd preRest =>
      simp only [List.cons_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, hRestEq⟩
      cases hPre with | cons_ok hEvS hPreRest =>
        rcases checkStmts_cons_cases hChk with ⟨_, _, _, _, _, rfl, hChkCall, hNoBSc, hNoARest, hNoEscRest⟩ | ⟨hNMB, hChkRest⟩
        · obtain ⟨mask₁, stOrig₁, hCallOrig, hSt1, _, hEnv2, _, _⟩ :=
            phase1_call_sound hRef hInv hP.1 hCallS hChkCall hNoBSc hEvS
          subst hRestEq
          obtain ⟨hPPre, hPS0, _⟩ := stmtListIsPureSeq_append_cons hP.2
          obtain ⟨hCPre, hCS0, _⟩ := allCallsInSpecList_append_cons hCallRest
          obtain ⟨hEPre, hES0, _⟩ := stmtListNoMaskEscape_append_cons hNoEscRest
          obtain ⟨hNoAPre, hNoAS0⟩ := stmtListMentionsAny_append_cons hNoARest
          obtain ⟨φ₂, stOrig₂, hPreRestOrigEr, hSt2, hExt2, hM2Opt, _⟩ :=
            evalStmts_lockstep_sound_to_spec hRef hPPre hCPre hEPre hSt1 hEnv2
              (evalStmts_env_congr_mentions hPPre (eraseVars_eq_of_not_mentions_list hNoAPre) hPreRest)
          obtain ⟨envTEr, hSubEr, hAgTEr⟩ :=
            prefixEval_env_congr_mentions hPS0 (eraseVars_eq_of_not_mentions hNoAS0) hSub
          obtain ⟨φ', envOrigTEr, stOrigT, hSubOrigEr, hMap⟩ :=
            prefixEval_lockstep_parLoop hRef hPS0 hCS0 hES0 hSt2
              (envRel_of_step hSt1.1.n0_le_opt hSt1.1.mask_fresh hExt2 hM2Opt hEnv2) hSubEr
          obtain ⟨envOrigT, hSubOrig, hAgOrigT⟩ :=
            prefixEval_env_congr_mentions hPS0 (fun v hv => (eraseVars_eq_of_not_mentions hNoAS0 v hv).symm) hSubOrigEr
          exact ⟨φ', envOrigT, stOrigT, stOrig₂,
            .cons_ok hCallOrig (evalStmts_env_congr_mentions hPPre
              (fun v hv => (eraseVars_eq_of_not_mentions_list hNoAPre v hv).symm) hPreRestOrigEr),
            hSubOrig, hMap.of_env_congr hAgTEr (fun v hv => (hAgOrigT v hv).symm)⟩
        · obtain ⟨φ₁, stOrig₁, hEvSOrigEr, hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
            evalStmt_lockstep_sound_to_spec hRef hP.1 hCallS (stmtNoMaskEscape_nil hP.1)
              hInv.st_rel hInv.env_noB_rel (evalStmt_env_congr_mentions hP.1 (eraseVars_eq_of_not_mentions hNMB) hEvS)
          obtain ⟨φ', envOrigT, stOrigT, stOrig₂, hPreRestOrig, hSubOrig, hMap⟩ :=
            prefixEval_checkStmts_parLoop hRef hRestEq hP.2 hCallRest hChkRest
              (phase1Inv_of_before_step hInv hSt1 hExt1 hM1Opt hM1Orig) hPreRest hSub
          exact ⟨φ', envOrigT, stOrigT, stOrig₂,
            .cons_ok (evalStmt_env_congr_mentions hP.1 (fun v hv => (eraseVars_eq_of_not_mentions hNMB v hv).symm) hEvSOrigEr) hPreRestOrig,
            hSubOrig, hMap⟩

theorem prefixEval_checkBodyB_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat}
    {idA idAOrig idB : AllocId} {bufBOpt bufBOrig : BufferVal}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} :
    ∀ {bodyB : Stmt} {aliasesA aliasesB : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq bodyB = true → AllCallsInSpec spec bodyB →
      checkBodyBForInPlace aliasesA aliasesB bodyB = true →
      Phase1Inv n₀ idA idAOrig idB bufBOpt bufBOrig aliasesA aliasesB φ stOpt stOrig envOpt envOrig →
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envT stT bodyB envOpt stOpt →
      ∃ φ' envOrigT stOrigT,
        PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envOrigT stOrigT bodyB envOrig stOrig ∧
        OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? bodyT)) φ' stT stOrigT envT envOrigT := by
  intro bodyB aliasesA aliasesB φ stOpt stOrig envOpt envOrig hP hCalls hChk hInv hPre
  match bodyB with
  | .callStmt .. => cases hPre
  | .block stmts =>
    rw [stmtIsPureSeq_block] at hP; rw [allCallsInSpec_block] at hCalls; unfold checkBodyBForInPlace at hChk
    cases hPre with | block hEq hPreS hSub =>
      obtain ⟨φ', envOrigT, stOrigT, _, hPreOrig, hSubOrig, hMap⟩ :=
        prefixEval_checkStmts_parLoop hRef hEq hP hCalls hChk hInv hPreS hSub
      exact ⟨φ', envOrigT, stOrigT, .block hEq hPreOrig hSubOrig, hMap⟩
  | .allocate symX storage es dims body =>
    rw [stmtIsPureSeq_allocate] at hP; rw [allCallsInSpec_allocate] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    cases hPre with | allocate hEs hDs hGe hExt hAl hSub =>
      obtain ⟨rfl, hEs'⟩ := (phase1_evalIntExpr (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1.1 hChk.1.1.2).1 hEs
      obtain ⟨rfl, hDs'⟩ := (phase1_evalDimExprs (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1.2 hChk.1.2).1 hDs
      rcases hAlOrig : stOrig.heap.alloc (dropTrailingBroadcasts _) _ storage with ⟨_, _, _⟩
      obtain ⟨_, _, _, _, _, _, hInv1⟩ := phase1Inv_alloc hInv (varIn_eq_false.mp hChk.1.1.1.1) (varIn_eq_false.mp hChk.1.1.1.2) hAl hAlOrig
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChk.2 hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .allocate hEs' hDs' hGe hExt hAlOrig hSubOrig, hMap⟩
  | .makeBuffer symX baseE? esE? dims body =>
    rw [stmtIsPureSeq_makeBuffer] at hP; rw [allCallsInSpec_makeBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hP hChk
    cases hPre with | makeBuffer hEs hBase hDs hBld hVal hSub =>
      obtain ⟨rfl, hEs'⟩ := (phase1_evalOptIntExpr (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1.1.2 hChk.1.1.1.2).1 hEs
      obtain ⟨rfl, baseOrig?, bufOrig, hBaseOrig, hBld', hVal', hInv1⟩ :=
        phase1_makeBuffer_opt (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv
          hChk.1.1.1.1.1.2 hP.1.1.1 hChk.1.2 hChk.1.1.1.1.2 (by cases baseE? <;> exact hBase) hBld hVal
      obtain ⟨rfl, hDs'⟩ := (phase1_evalDimExprs (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1.2 hChk.1.1.2).1 hDs
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChk.2 hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .makeBuffer hEs' (by cases baseE? <;> exact hBaseOrig) hDs' hBld' hVal' hSubOrig, hMap⟩
  | .cloneBuffer symX src body =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk
    cases hPre with | cloneBuffer hL hSub =>
      by_cases hA : varIn aliasesA src = true
      · simp only [hA, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
        have hSrcNotB : src ∉ aliasesB := hInv.disj_AB src (varIn_eq_true.mp hA)
        obtain ⟨_, hL', hRel, hRng, _⟩ := hInv.lookupBuf_opt hSrcNotB hL
        have hInv1 := phase1Inv_set_view hInv hSrcNotB (varIn_eq_false.mp hChk.1) hL hL' (bufRel_clone hRel)
          (fun _ h => h) (fun _ h => h) hRng (fun hF => by rw [hA] at hF; cases hF)
        simp only [hA, ↓reduceIte] at hInv1
        obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP hCalls hChk.2 hInv1 hSub
        exact ⟨φ', envOrigT, stOrigT, .cloneBuffer hL' hSubOrig, hMap⟩
      · have hAF := Bool.eq_false_iff.mpr hA; simp only [hAF, Bool.false_eq_true, ↓reduceIte] at hChk
        by_cases hB : varIn aliasesB src = true
        · simp only [hB, ↓reduceIte, Bool.and_eq_true, Bool.not_eq_true'] at hChk
          obtain ⟨hE1, hE2⟩ := hInv.aliasesB_eq src (varIn_eq_true.mp hB)
          have hEqBuf := Option.some.inj (hL.symm.trans (env_lookupBuf_eq_some_iff.mpr hE1)); subst hEqBuf
          have hInv1 := phase1Inv_cloneB hInv (varIn_eq_false.mp hChk.1)
          obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP hCalls hChk.2 hInv1 hSub
          exact ⟨φ', envOrigT, stOrigT, .cloneBuffer (env_lookupBuf_eq_some_iff.mpr hE2) hSubOrig, hMap⟩
        · have hBF := Bool.eq_false_iff.mpr hB; simp only [hBF, Bool.false_eq_true, ↓reduceIte] at hChk; simp_bool at hChk
          obtain ⟨_, hL', hRel, hRng, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hBF) hL
          have hInv1 := phase1Inv_set_view hInv (varIn_eq_false.mp hBF) (varIn_eq_false.mp hChk.1.2) hL hL'
            (bufRel_clone hRel) (fun _ h => h) (fun _ h => h) hRng (fun _ => varIn_eq_false.mp hChk.1.1)
          simp only [hAF, Bool.false_eq_true, ↓reduceIte] at hInv1
          obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP hCalls hChk.2 hInv1 hSub
          exact ⟨φ', envOrigT, stOrigT, .cloneBuffer hL' hSubOrig, hMap⟩
  | .cropBuffer symX src bnds body =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    cases hPre with | cropBuffer hL hEv hSub =>
      obtain ⟨_, hL', hRel, hRng, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hChk.1.1) hL
      obtain ⟨rfl, hEv'⟩ := (phase1_evalOptIntervalList (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1 hChk.1.2).1 hEv
      obtain ⟨hChkB, hInv1⟩ := phase1_view hInv hChk.1.1 hChk.2 hL hL' (bufRel_cropBuffer hRel _)
        (fun b => backing_of_cropBuffer b _) (bufCoordMapInRange_cropBuffer hRng _)
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChkB hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .cropBuffer hL' hEv' hSubOrig, hMap⟩
  | .cropDim symX src dim bnds body =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropDim] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    cases hPre with | cropDim hL hEv hSub =>
      rename_i _ srcOpt _
      obtain ⟨srcOrig, hL', hRel, hRng, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hChk.1.1) hL
      have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hRel.2.1]
      rw [hDefEq] at hEv
      obtain ⟨rfl, hEv'⟩ := (phase1_evalIntervalWithDefault (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1 hChk.1.2).1 hEv
      obtain ⟨hChkB, hInv1⟩ := phase1_view hInv hChk.1.1 hChk.2 hL hL' (bufRel_cropDim hRel dim _ _)
        (fun b => backing_of_cropDim b dim _ _) (bufCoordMapInRange_cropDim hRng dim _ _)
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChkB hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .cropDim hL' hEv' hSubOrig, hMap⟩
  | .sliceBuffer symX src atCoords body =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceBuffer] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    cases hPre with | sliceBuffer hL hEv hSub =>
      obtain ⟨_, hL', hRel, hRng, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hChk.1.1) hL
      obtain ⟨rfl, hEv'⟩ := (phase1_evalOptIntExprList (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1 hChk.1.2).1 hEv
      obtain ⟨hChkB, hInv1⟩ := phase1_view hInv hChk.1.1 hChk.2 hL hL' (bufRel_sliceBuffer hRel _)
        (fun b => backing_of_sliceBuffer b _) (bufCoordMapInRange_sliceBuffer hRng _)
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChkB hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .sliceBuffer hL' hEv' hSubOrig, hMap⟩
  | .sliceDim symX src dim atCoord body =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceDim] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    cases hPre with | sliceDim hL hEv hSub =>
      obtain ⟨_, hL', hRel, hRng, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hChk.1.1) hL
      obtain ⟨rfl, hEv'⟩ := (phase1_evalIntExpr (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1 hChk.1.2).1 hEv
      obtain ⟨hChkB, hInv1⟩ := phase1_view hInv hChk.1.1 hChk.2 hL hL' (bufRel_sliceDim hRel dim _)
        (fun b => backing_of_sliceDim b dim _) (bufCoordMapInRange_sliceDim hRng dim _)
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChkB hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .sliceDim hL' hEv' hSubOrig, hMap⟩
  | .transpose symX src perm body =>
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    cases hPre with | transpose hL hSub =>
      obtain ⟨_, hL', hRel, _, _⟩ := hInv.lookupBuf_opt (varIn_eq_false.mp hChk.1) hL
      obtain ⟨hChkB, hInv1⟩ := phase1_view (f := fun b => b.transpose perm) hInv hChk.1 hChk.2 hL hL'
        (bufRel_transpose hRel perm) (fun _ => Or.inl rfl) (bufCoordMapInRange_transpose _ perm)
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP hCalls hChkB hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .transpose hL' hSubOrig, hMap⟩
  | .letStmt lets body isCl isCo maxS =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; rw [allCallsInSpec_let] at hCalls
    unfold checkBodyBForInPlace at hChk; simp_bool at hChk
    rcases hChk with ⟨⟨⟨⟨hIsClF, hNoBnd⟩, hNoMA⟩, hNoMB⟩, hChkB⟩; subst hIsClF
    cases hPre with | let_stmt hL hSub =>
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hSub
      obtain ⟨rfl, envOrig₁, hL', hInv1⟩ :=
        (phase1_let_step (fnEnv := (rtEnvSpec opEnv).exprFns) (td := fun _ => true) hInv hP.1 hNoBnd hNoMA hNoMB).1 hL
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChkB hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .let_stmt hL' (by simpa [applyLetEnv] using hSubOrig), hMap⟩
  | .nop | .copyStmt .. | .loop .. | .async .. | .check _ => simp [checkBodyBForInPlace] at hChk

/-! ### Section 4: Unwinding `tryAliasTarget`, `aliasInPlaceStep`, and `aliasInPlace` -/

theorem prefixEval_tryAliasTarget_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat}
    {symA : Var} {storageA : MemoryType} {esA : Expr} {dimsA : List DimExpr}
    {idA idAOrig : AllocId} {bufAOpt bufAOrig : BufferVal}
    {esValA : Int} {rawDimsA : List DimVal} {envAOpt envAOrig : Env}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} :
    ∀ {s s' : Stmt} {aliasesA shadowed : List Var} {φ : AllocId → Option AllocId}
      {stOpt stOrig : RuntimeState} {envOpt envOrig : Env},
      stmtIsPureSeq s = true → AllCallsInSpec spec s →
      tryAliasTarget symA storageA esA dimsA aliasesA shadowed s = some s' →
      TryAliasInv (rtEnvSpec opEnv).exprFns n₀ symA storageA esA dimsA idA idAOrig bufAOpt bufAOrig esValA rawDimsA
        envAOpt envAOrig aliasesA shadowed φ stOpt stOrig envOpt envOrig →
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envT stT s' envOpt stOpt →
      ∃ φ' envOrigT stOrigT,
        PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envOrigT stOrigT s envOrig stOrig ∧
        OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? bodyT)) φ' stT stOrigT envT envOrigT := by
  intro s s' aliasesA shadowed φ stOpt stOrig envOpt envOrig hP hCalls hTry hInv hPre
  match s with
  | .allocate symB storageB esB dimsB bodyB =>
    rw [stmtIsPureSeq_allocate] at hP; rw [allCallsInSpec_allocate] at hCalls; simp_bool at hP
    rcases tryAliasTarget_allocate_inv hTry with ⟨hSymBNotA, hChkB, hDir⟩ | ⟨hSymBNeA, bodyB', hTryB, rfl⟩
    · rcases hDir with ⟨hComp, rfl⟩ | ⟨bnds, hComp, rfl⟩
      · obtain ⟨rfl, rfl, _, hPDA, hPDB, hShEs, hShDA, _, hStrNone, hDimsBEquiv⟩ := checkInPlaceCompat_inv hComp
        obtain ⟨_, hEsOrig⟩ := hInv.evalEsA hShEs; obtain ⟨hDAOpt, hDAOrig⟩ := hInv.evalDimsA hShDA
        cases hPre with | cloneBuffer hLOpt hSub =>
          have hSrcEq := Option.some.inj (hLOpt.symm.trans hInv.lookupBuf_symA); subst hSrcEq
          rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsA) esValA storageA with ⟨idB, bufBOrig, hNewOrig⟩
          obtain ⟨_, _, hP1⟩ := direct_clone_phase1 hInv hSymBNotA hPDA hStrNone hDAOpt hAllocOrig
          obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
            prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChkB hP1 hSub
          exact ⟨φ', envOrigT, stOrigT, .allocate hEsOrig
            ((evalDimExprs_of_dimExprListEquiv hPDB hPDA hDimsBEquiv).mpr hDAOrig)
            hInv.esA_ge hInv.dimsA_ok hAllocOrig hSubOrig, hMap⟩
      · obtain ⟨rfl, rfl, _, hPDA, hPDB, hShEs, hShDA, _, rfl, hLenEq, hDimCompat⟩ := checkInPlaceCompat_inv hComp
        obtain ⟨_, hEsOrig⟩ := hInv.evalEsA hShEs; obtain ⟨hDAOpt, _⟩ := hInv.evalDimsA hShDA
        cases hPre with | cropBuffer hLOpt hEvBndOpt hSub =>
          have hSrcEq := Option.some.inj (hLOpt.symm.trans hInv.lookupBuf_symA); subst hSrcEq
          have hPBnd : (dimsB.map (·.bounds)).all isPureIntervalExpr = true := List.all_eq_true.mpr fun iv hiv => by
            obtain ⟨de, hde, rfl⟩ := List.mem_map.mp hiv
            have hp := (List.all_eq_true.mp hPDB) de hde; simp only [isPureDimExpr, Bool.and_eq_true] at hp; exact hp.1.1
          sync_rel evalOptIntervalList_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hPBnd hInv.env_rel.val_rel, hEvBndOpt => _hBndOrig
          obtain ⟨rawDimsB, hDBOpt, rfl, _⟩ := evalDimExprs_of_evalOptIntervalList_crop _ _ envOpt stOpt
            (checkDimCropCompat_shape hLenEq hDimCompat) (List.all_eq_true.mp hPDB) hEvBndOpt
          sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hPDB hInv.env_rel.val_rel, hDBOpt => hDBOrig
          rcases hAllocOrig : stOrig.heap.alloc (dropTrailingBroadcasts rawDimsB) esValA storageA with ⟨idB, bufBOrig, hNewOrig⟩
          obtain ⟨hDimsBOk, _, _, hP1⟩ := direct_crop_phase1 hInv hSymBNotA hPDA hPDB hLenEq hDimCompat hDAOpt hDBOpt hAllocOrig
          obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
            prefixEval_checkBodyB_parLoop hRef hP.2 hCalls hChkB hP1 hSub
          exact ⟨φ', envOrigT, stOrigT, .allocate hEsOrig hDBOrig hInv.esA_ge hDimsBOk hAllocOrig hSubOrig, hMap⟩
    · cases hPre with | allocate hEs hDs hGe hExt hAl hSub =>
        sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hInv.env_rel.val_rel, hEs => hEs'
        sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel, hDs => hDs'
        rcases hAlOrig : stOrig.heap.alloc (dropTrailingBroadcasts _) _ storageB with ⟨_, _, _⟩
        obtain ⟨_, _, _, _, _, hInv1⟩ := hInv.allocStep hSymBNeA hAl hAlOrig
        obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
          prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTryB hInv1 hSub
        exact ⟨φ', envOrigT, stOrigT, .allocate hEs' hDs' hGe hExt hAlOrig hSubOrig, hMap⟩
  | .makeBuffer symX baseE? esE? dims body =>
    rw [stmtIsPureSeq_makeBuffer] at hP; rw [allCallsInSpec_makeBuffer] at hCalls; simp_bool at hP
    obtain ⟨hBad, body', hTryB, rfl⟩ := option_ite_map_eq_some' hTry; simp_bool at hBad
    cases hPre with | makeBuffer hEs hBase hDs hBld hVal hSub =>
      rename_i _ st2Opt _ esV baseOpt? rawDims _
      sync_rel evalOptIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hInv.env_rel.val_rel, hEs => hEs'
      obtain ⟨baseOrig?, hSt2Eq, hBaseOrig, hBaseRel, hBaseProps⟩ :=
        basePair_sound (stOrig := stOrig) (rtEnvSpec opEnv).exprFns (fun _ => true) hInv.env_rel baseE? baseOpt?
          hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBase)
      subst st2Opt
      sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hInv.env_rel.val_rel, hDs => hDs'
      obtain ⟨bufOrig, hBld', hMR⟩ := (buildMakeBuffer_sync esV rawDims hBaseRel).1 hBld
      have hVal' : bufOrig.validate = true := by unfold BufferVal.validate at hVal ⊢; rw [← hMR.1, ← hMR.2.1]; exact hVal
      have hInv1 := hInv.makeBufferStep hBad.1 hBad.2 hP.1.1.1 (by cases baseE? <;> exact hBase) hBld hMR hBaseProps
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
        prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTryB hInv1 hSub
      exact ⟨φ', envOrigT, stOrigT, .makeBuffer hEs' (by cases baseE? <;> exact hBaseOrig) hDs' hBld' hVal' hSubOrig, hMap⟩
  | .cloneBuffer symX src body =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls
    obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hPre with | cloneBuffer hL hSub =>
      obtain ⟨_, hL', hRel, hRng⟩ := hInv.lookupBuf_opt hL
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_tryAliasTarget_parLoop hRef hP hCalls hTryB
        (tryAliasInv_set_view hInv hNe hL hL' (bufRel_clone hRel) (fun _ h => h) hRng) hSub
      exact ⟨φ', envOrigT, stOrigT, .cloneBuffer hL' hSubOrig, hMap⟩
  | .cropBuffer symX src bnds body =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropBuffer] at hCalls
    obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hPre with | cropBuffer hL hEv hSub =>
      sync_rel evalOptIntervalList_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel, hEv => hEv'
      obtain ⟨_, hL', hRel, hRng⟩ := hInv.lookupBuf_opt hL
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hL hL' (bufRel_cropBuffer hRel _)
          (backing_eq_or_none_imp (backing_of_cropBuffer _ _)) (bufCoordMapInRange_cropBuffer hRng _)) hSub
      exact ⟨φ', envOrigT, stOrigT, .cropBuffer hL' hEv' hSubOrig, hMap⟩
  | .cropDim symX src dim bnds body =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropDim] at hCalls
    obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hPre with | cropDim hL hEv hSub =>
      rename_i _ srcOpt _
      obtain ⟨srcOrig, hL', hRel, hRng⟩ := hInv.lookupBuf_opt hL
      have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hRel.2.1]
      rw [hDefEq] at hEv
      sync_rel evalIntervalExprWithDefault_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) (srcOrig.dim dim).bounds hP.1 hInv.env_rel.val_rel, hEv => hEv'
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hL hL' (bufRel_cropDim hRel dim _ _)
          (backing_eq_or_none_imp (backing_of_cropDim _ _ _ _)) (bufCoordMapInRange_cropDim hRng dim _ _)) hSub
      exact ⟨φ', envOrigT, stOrigT, .cropDim hL' hEv' hSubOrig, hMap⟩
  | .sliceBuffer symX src atCoords body =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceBuffer] at hCalls
    obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hPre with | sliceBuffer hL hEv hSub =>
      sync_rel evalOptIntExprList_rel (rtEnvSpec opEnv).exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel, hEv => hEv'
      obtain ⟨_, hL', hRel, hRng⟩ := hInv.lookupBuf_opt hL
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hL hL' (bufRel_sliceBuffer hRel _)
          (backing_eq_or_none_imp (backing_of_sliceBuffer _ _)) (bufCoordMapInRange_sliceBuffer hRng _)) hSub
      exact ⟨φ', envOrigT, stOrigT, .sliceBuffer hL' hEv' hSubOrig, hMap⟩
  | .sliceDim symX src dim atCoord body =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceDim] at hCalls
    obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hPre with | sliceDim hL hEv hSub =>
      sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hInv.env_rel.val_rel, hEv => hEv'
      obtain ⟨_, hL', hRel, hRng⟩ := hInv.lookupBuf_opt hL
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTryB
        (tryAliasInv_set_view hInv hNe hL hL' (bufRel_sliceDim hRel dim _)
          (backing_eq_or_none_imp (backing_of_sliceDim _ _ _)) (bufCoordMapInRange_sliceDim hRng dim _)) hSub
      exact ⟨φ', envOrigT, stOrigT, .sliceDim hL' hEv' hSubOrig, hMap⟩
  | .transpose symX src perm body =>
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls
    obtain ⟨hNe, body', hTryB, rfl⟩ := tryAlias_ne_inv hTry
    cases hPre with | transpose hL hSub =>
      obtain ⟨_, hL', hRel, _⟩ := hInv.lookupBuf_opt hL
      obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ := prefixEval_tryAliasTarget_parLoop hRef hP hCalls hTryB
        (tryAliasInv_set_view hInv hNe hL hL' (bufRel_transpose hRel perm) (fun _ h => h) (bufCoordMapInRange_transpose _ perm)) hSub
      exact ⟨φ', envOrigT, stOrigT, .transpose hL' hSubOrig, hMap⟩
  | .letStmt lets body isCl isCo maxS =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; rw [allCallsInSpec_let] at hCalls
    obtain ⟨hBad, body', hTryB, rfl⟩ := option_ite_map_eq_some' hTry; simp_bool at hBad
    rcases hBad with ⟨⟨hClF, hNoSymA⟩, hNoMA⟩; subst hClF
    cases hPre with | let_stmt hL hSub =>
      simp only [applyLetEnv, Bool.false_eq_true, ↓reduceIte] at hSub
      have hRel := evalLetExprBindings_rel (rtEnvSpec opEnv).exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hInv.env_rel.val_rel
      rw [hL] at hRel
      cases hL' : evalLetExprBindings (rtEnvSpec opEnv).exprFns (fun _ => true) envOrig stOrig lets with
      | error _ => rw [hL'] at hRel; exact False.elim hRel
      | ok p2 =>
        rcases p2 with ⟨envOrig₁, stOrig₁⟩; rw [hL'] at hRel
        rcases hRel with ⟨_, hS1, hS2⟩; subst hS1; subst hS2
        obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
          prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTryB (hInv.letStep hP.1 hNoSymA hNoMA hL hL') hSub
        exact ⟨φ', envOrigT, stOrigT, .let_stmt hL' (by simpa [applyLetEnv] using hSubOrig), hMap⟩
  | .nop | .callStmt .. | .copyStmt .. | .block _ | .loop .. | .async .. | .check _ =>
    simp [tryAliasTarget] at hTry

private theorem evalLoopIters_step_sound_aux {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat} {sym : Var} {body body' : Stmt}
    (hP : stmtIsPureSeq body = true) (hCalls : AllCallsInSpec spec body)
    (hStep : aliasInPlaceStep body = some body') :
    ∀ {iters : List Int} {envOpt envOrig : Env} {stOpt stOrig stOpt' : RuntimeState}
      {φ : AllocId → Option AllocId},
      StateRel n₀ φ (fun _ _ => True) stOpt stOrig →
      EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig →
      EvalLoopIters (rtEnvSpec opEnv) envOpt stOpt sym body' iters (.ok stOpt') →
      ∃ φ' stOrig', EvalLoopIters (rtEnvSpec opEnv) envOrig stOrig sym body iters (.ok stOrig') ∧
        StateRel n₀ φ' (fun _ _ => True) stOpt' stOrig' ∧
        PhiExt stOpt.heap stOrig.heap φ φ' ∧
        HeapMetaPreserved stOpt.heap stOpt'.heap
  | [], _, envOrig, _, stOrig, _, φ, hSt, _, hL => by
    cases hL; exact ⟨φ, stOrig, .nil envOrig stOrig sym body, hSt, phiExt_refl _ _ _, heapMetaPreserved_refl _⟩
  | i :: _, _, _, _, _, _, _, hSt, hE, hL => by
    cases hL with | cons_ok hIt hRest =>
      obtain ⟨φ₁, stOrig₁, hIt', hSt1, hExt1, hM1Opt, hM1Orig⟩ :=
        aliasInPlaceStep_sound_to_spec hRef hP hCalls hStep hSt (by simpa using envRel_set_int hE sym i) hIt
      obtain ⟨φ₂, stOrig₂, hRest', hSt2, hExt2, hM2Opt⟩ :=
        evalLoopIters_step_sound_aux hRef hP hCalls hStep hSt1
          (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE) hRest
      exact ⟨φ₂, stOrig₂, .cons_ok hIt' hRest', hSt2,
        phiExt_trans (heapMetaPreserved_length_le hM1Opt) (heapMetaPreserved_length_le hM1Orig) hExt1 hExt2,
        heapMetaPreserved_trans hM1Opt hM2Opt⟩

abbrev StepPrefixRet (opEnv : OpEnv) (sym : Var) (mwE : Expr) (bounds : IntervalExpr)
    (stepE? : Option Expr) (bodyT : Stmt) (envT : Env) (stT : RuntimeState)
    (s : Stmt) (envOrig : Env) (stOrig : RuntimeState) : Prop :=
  ∃ (rawBody : Stmt) (φ' : AllocId → Option AllocId) (envOrigT : Env) (stOrigT : RuntimeState),
    InPlaceBodySteps rawBody bodyT ∧
    PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envOrigT stOrigT s envOrig stOrig ∧
    OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? bodyT)) φ' stT stOrigT envT envOrigT

mutual

theorem prefixEval_aliasInPlaceStep_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState}
    {s s' : Stmt} {φ : AllocId → Option AllocId}
    {stOpt stOrig : RuntimeState} {envOpt envOrig : Env}
    (hP : stmtIsPureSeq s = true) (hCalls : AllCallsInSpec spec s) (hStep : aliasInPlaceStep s = some s')
    (hSt : StateRel n₀ φ (fun _ _ => True) stOpt stOrig)
    (hE : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig)
    (hPre : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envT stT s' envOpt stOpt) :
    StepPrefixRet opEnv sym mwE bounds stepE? bodyT envT stT s envOrig stOrig := by
  match s with
  | .allocate symA storage es dims body =>
    rw [stmtIsPureSeq_allocate] at hP; rw [allCallsInSpec_allocate] at hCalls; simp_bool at hP
    unfold aliasInPlaceStep at hStep
    cases hTry : tryAliasTarget symA storage es dims [symA] [symA] body with
    | some body' =>
      rw [hTry, Option.some.injEq] at hStep; subst s'
      cases hPre with | allocate hEs hDs hGe hExt hAl hSub =>
        sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hE.val_rel, hEs => hEs'
        sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel, hDs => hDs'
        have hEnt := alloc_direct_enter (symA := symA) (storageA := storage) hSt hE hP.1.1 hP.1.2 hEs hEs' hDs hDs' hGe hExt
        rw [hAl] at hEnt
        obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
          prefixEval_tryAliasTarget_parLoop hRef hP.2 hCalls hTry hEnt.1 hSub
        exact ⟨bodyT, φ', envOrigT, stOrigT, .refl _, .allocate hEs' hDs' hGe hExt rfl hSubOrig, hMap⟩
    | none =>
      rw [hTry, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
      cases hPre with | allocate hEs hDs hGe hExt hAl hSub =>
        rename_i _ _ esV rawDims _ _ _
        sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1.1 hE.val_rel, hEs => hEs'
        sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel, hDs => hDs'
        have hEnt := alloc_enter_lockstep hSt hE symA (dropTrailingBroadcasts rawDims) esV storage; rw [hAl] at hEnt
        obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
          prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hEnt.1 (by simpa using hEnt.2) hSub
        exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .allocate hEs' hDs' hGe hExt rfl hSubOrig, hMap⟩
  | .letStmt lets body isCl isCo maxS =>
    rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; rw [allCallsInSpec_let] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | let_stmt hL hSub =>
      rename_i envOpt₁ stOpt₁
      have hRel := evalLetExprBindings_rel (rtEnvSpec opEnv).exprFns (fun _ => true) lets envOpt envOrig stOpt stOrig hP.1 hE.val_rel
      rw [hL] at hRel
      cases hL' : evalLetExprBindings (rtEnvSpec opEnv).exprFns (fun _ => true) envOrig stOrig lets with
      | error _ => rw [hL'] at hRel; exact False.elim hRel
      | ok p2 =>
        rcases p2 with ⟨envOrig₁, stOrig₁⟩; rw [hL'] at hRel
        rcases hRel with ⟨_, hS1, hS2⟩; subst stOpt₁; subst stOrig₁
        have hE' : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap (applyLetEnv lets envOpt₁ isCl) (applyLetEnv lets envOrig₁ isCl) := by
          have := envRel_applyLetEnv isCl hP.1 (by rfl) hE hL hL'; cases isCl <;> simpa using this
        obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
          prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hSt hE' hSub
        exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .let_stmt hL' hSubOrig, hMap⟩
  | .block stmts =>
    rw [stmtIsPureSeq_block] at hP; rw [allCallsInSpec_block] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨stmts', hStepL, rfl⟩
    cases hPre with | block hEq hPreS hSub =>
      obtain ⟨rawBody, φ', envOrigT, stOrigT, preOrig, s₀Orig, postOrig, stOrig₁, hSteps, hEqOrig, hPreOrig, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStepList_parLoop hRef hP hCalls hStepL hEq hSt hE hPreS hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .block hEqOrig hPreOrig hSubOrig, hMap⟩
  | .loop symL mwL bndsL stpL body =>
    rw [stmtIsPureSeq_loop] at hP; rw [allCallsInSpec_loop] at hCalls; simp_bool at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with
    | here =>
      exact ⟨body, φ, envOrig, stOrig, .step hStepB (.refl _), .here, OuterAllocMap.of_state_env hSt hE⟩
    | loop hMw hBnd hStp hIt hPreL hSub =>
      sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1.1.1 hE.val_rel, hMw => hMw'
      sync_rel evalIntervalExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1.1.2 hE.val_rel, hBnd => hBnd'
      sync_rel evalOptIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 hP.1.2 hE.val_rel, hStp => hStp'
      obtain ⟨φ₁, stOrig₄, hPreL', hSt4, hExt4, hM4Opt⟩ := evalLoopIters_step_sound_aux hRef hP.2 hCalls hStepB hSt hE hPreL
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hSt4
          (by simpa using envRel_set_int (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt4 hM4Opt hE) symL _) hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .loop hMw' hBnd' hStp' hIt hPreL' hSubOrig, hMap⟩
  | .makeBuffer symM baseE? esE? dims body =>
    rw [stmtIsPureSeq_makeBuffer] at hP; rw [allCallsInSpec_makeBuffer] at hCalls; simp_bool at hP
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | makeBuffer hEs hBase hDs hBld hVal hSub =>
      rename_i _ st2Opt _ esV baseOpt? rawDims _
      sync_rel evalOptIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 0 hP.1.1.2 hE.val_rel, hEs => hEs'
      obtain ⟨baseOrig?, hSt2Eq, hBaseOrig, hBaseRel, hBaseProps⟩ :=
        basePair_sound (stOrig := stOrig) (rtEnvSpec opEnv).exprFns (fun _ => true) hE baseE? baseOpt?
          hP.1.1.1 (by cases baseE? <;> rfl) (by cases baseE? <;> exact hBase)
      subst st2Opt
      sync_rel evalDimExprs_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) 1 DimVal.unfolded hP.1.2 hE.val_rel, hDs => hDs'
      obtain ⟨bufOrig, hBld', hMR⟩ := (buildMakeBuffer_sync esV rawDims hBaseRel).1 hBld
      have hVal' : bufOrig.validate = true := by unfold BufferVal.validate at hVal ⊢; rw [← hMR.1, ← hMR.2.1]; exact hVal
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hSt
          (by simpa using envRel_makeBuffer_step hE hBld hMR hBaseProps) hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .makeBuffer hEs' (by cases baseE? <;> exact hBaseOrig) hDs' hBld' hVal' hSubOrig, hMap⟩
  | .cloneBuffer symC src body =>
    rw [stmtIsPureSeq_cloneBuffer] at hP; rw [allCallsInSpec_cloneBuffer] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | cloneBuffer hL hSub =>
      obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP hCalls hStepB hSt (by simpa [varIn] using envRel_clone_step hE hL hL') hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .cloneBuffer hL' hSubOrig, hMap⟩
  | .cropBuffer symC src bnds body =>
    rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropBuffer] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | cropBuffer hL hEv hSub =>
      obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
      sync_rel evalOptIntervalList_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hE.val_rel, hEv => hEv'
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using envRel_cropBuffer_step hE hL hL' _) hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .cropBuffer hL' hEv' hSubOrig, hMap⟩
  | .cropDim symC src dim bnds body =>
    rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_cropDim] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | cropDim hL hEv hSub =>
      rename_i _ srcOpt _
      obtain ⟨srcOrig, hL', hRel, _⟩ := lookupBuf_of_envRel hE hL
      have hDefEq : (srcOpt.dim dim).bounds = (srcOrig.dim dim).bounds := by simp [BufferVal.dim, hRel.2.1]
      rw [hDefEq] at hEv
      sync_rel evalIntervalExprWithDefault_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) (srcOrig.dim dim).bounds hP.1 hE.val_rel, hEv => hEv'
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using envRel_cropDim_step hE hL hL' dim _) hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .cropDim hL' hEv' hSubOrig, hMap⟩
  | .sliceBuffer symC src atCoords body =>
    rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceBuffer] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | sliceBuffer hL hEv hSub =>
      obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
      sync_rel evalOptIntExprList_rel (rtEnvSpec opEnv).exprFns (fun _ => true) atCoords envOpt envOrig stOpt stOrig hP.1 hE.val_rel, hEv => hEv'
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using envRel_sliceBuffer_step hE hL hL' _) hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .sliceBuffer hL' hEv' hSubOrig, hMap⟩
  | .sliceDim symC src dim atCoord body =>
    rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; rw [allCallsInSpec_sliceDim] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | sliceDim hL hEv hSub =>
      obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
      sync_rel evalIntExpr_rel (rtEnvSpec opEnv).exprFns (fun _ => true) (stOpt := stOpt) (stOrig := stOrig) hP.1 hE.val_rel, hEv => hEv'
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP.2 hCalls hStepB hSt (by simpa [varIn] using envRel_sliceDim_step hE hL hL' dim _) hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .sliceDim hL' hEv' hSubOrig, hMap⟩
  | .transpose symT src perm body =>
    rw [stmtIsPureSeq_transpose] at hP; rw [allCallsInSpec_transpose] at hCalls
    unfold aliasInPlaceStep at hStep; rw [Option.map_eq_some_iff] at hStep; rcases hStep with ⟨body', hStepB, rfl⟩
    cases hPre with | transpose hL hSub =>
      obtain ⟨_, hL', _⟩ := lookupBuf_of_envRel hE hL
      obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP hCalls hStepB hSt (by simpa [varIn] using envRel_transpose_step (by rfl) hE hL hL' perm) hSub
      exact ⟨rawBody, φ', envOrigT, stOrigT, hSteps, .transpose hL' hSubOrig, hMap⟩
  | .nop | .callStmt .. | .copyStmt .. | .async .. | .check _ => simp [aliasInPlaceStep] at hStep
termination_by structural s

theorem prefixEval_aliasInPlaceStepList_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec) {n₀ : Nat}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState}
    {ss ss' pre' : List Stmt} {s₀' : Stmt} {post' : List Stmt}
    {φ : AllocId → Option AllocId} {stOpt stOpt₁ stOrig : RuntimeState} {envOpt envOrig : Env}
    (hP : stmtListIsPureSeq ss = true) (hCalls : AllCallsInSpecList spec ss)
    (hStep : aliasInPlaceStepList ss = some ss') (hEq : ss' = pre' ++ s₀' :: post')
    (hSt : StateRel n₀ φ (fun _ _ => True) stOpt stOrig)
    (hE : EnvRel n₀ φ (fun _ _ => True) [] stOpt.heap envOpt envOrig)
    (hPre : EvalStmts (rtEnvSpec opEnv) envOpt stOpt pre' (.ok stOpt₁))
    (hSub : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyT) envT stT s₀' envOpt stOpt₁) :
    ∃ (rawBody : Stmt) (φ' : AllocId → Option AllocId) (envOrigT : Env) (stOrigT : RuntimeState)
      (preOrig : List Stmt) (s₀Orig : Stmt) (postOrig : List Stmt) (stOrig₁ : RuntimeState),
      InPlaceBodySteps rawBody bodyT ∧
      ss = preOrig ++ s₀Orig :: postOrig ∧
      EvalStmts (rtEnvSpec opEnv) envOrig stOrig preOrig (.ok stOrig₁) ∧
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? rawBody) envOrigT stOrigT s₀Orig envOrig stOrig₁ ∧
      OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? bodyT)) φ' stT stOrigT envT envOrigT := by
  match ss with
  | [] => cases hStep
  | s :: rest =>
    simp only [stmtListIsPureSeq, Bool.and_eq_true] at hP; rcases hCalls with ⟨hCS, hCRest⟩
    unfold aliasInPlaceStepList at hStep
    cases hs : aliasInPlaceStep s with
    | some s' =>
      rw [hs, Option.some.injEq] at hStep; cases hStep
      cases pre' with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
        cases hPre
        obtain ⟨rawBody, φ', envOrigT, stOrigT, hSteps, hSubOrig, hMap⟩ :=
          prefixEval_aliasInPlaceStep_parLoop hRef hP.1 hCS hs hSt hE hSub
        exact ⟨rawBody, φ', envOrigT, stOrigT, [], s, rest, stOrig, hSteps, rfl, .nil _ _, hSubOrig, hMap⟩
      | cons hd preRest =>
        simp only [List.cons_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, hRestEq⟩
        cases hPre with | cons_ok hEvS hPreRest =>
          obtain ⟨φ₁, stOrig₁, hEvSOrig, hSt1, hExt1, hM1Opt, _⟩ :=
            aliasInPlaceStep_sound_to_spec hRef hP.1 hCS hs hSt hE hEvS
          subst hRestEq
          obtain ⟨hPPre, hPS0, _⟩ := stmtListIsPureSeq_append_cons hP.2
          obtain ⟨hCPre, hCS0, _⟩ := allCallsInSpecList_append_cons hCRest
          have hE1 := envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE
          obtain ⟨φ₂, stOrig₂, hPreRestOrig, hSt2, hExt2, hM2Opt, _⟩ :=
            evalStmts_lockstep_sound_to_spec hRef hPPre hCPre (stmtListNoMaskEscape_nil hPPre) hSt1 hE1 hPreRest
          obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
            prefixEval_lockstep_parLoop hRef hPS0 hCS0 (stmtNoMaskEscape_nil hPS0) hSt2
              (envRel_of_step hSt1.1.n0_le_opt hSt1.1.mask_fresh hExt2 hM2Opt hE1) hSub
          exact ⟨bodyT, φ', envOrigT, stOrigT, s :: preRest, s₀', post', stOrig₂, .refl _, rfl,
            .cons_ok hEvSOrig hPreRestOrig, hSubOrig, hMap⟩
    | none =>
      rw [hs, Option.map_eq_some_iff] at hStep; rcases hStep with ⟨rest', hStepR, rfl⟩
      cases pre' with
      | nil =>
        simp only [List.nil_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, rfl⟩
        cases hPre
        obtain ⟨φ', envOrigT, stOrigT, hSubOrig, hMap⟩ :=
          prefixEval_lockstep_parLoop hRef hP.1 hCS (stmtNoMaskEscape_nil hP.1) hSt hE hSub
        exact ⟨bodyT, φ', envOrigT, stOrigT, [], s, rest, stOrig, .refl _, rfl, .nil _ _, hSubOrig, hMap⟩
      | cons hd preRest =>
        simp only [List.cons_append, List.cons.injEq] at hEq; rcases hEq with ⟨rfl, hRestEq⟩
        cases hPre with | cons_ok hEvS hPreRest =>
          obtain ⟨φ₁, stOrig₁, hEvSOrig, hSt1, hExt1, hM1Opt, _⟩ :=
            evalStmt_lockstep_sound_to_spec hRef hP.1 hCS (stmtNoMaskEscape_nil hP.1) hSt hE hEvS
          obtain ⟨rawBody, φ', envOrigT, stOrigT, preOrig, s₀Orig, postOrig, stOrig₂, hSteps, hEqOrig, hPreOrig, hSubOrig, hMap⟩ :=
            prefixEval_aliasInPlaceStepList_parLoop hRef hP.2 hCRest hStepR hRestEq hSt1
              (envRel_of_step hSt.1.n0_le_opt hSt.1.mask_fresh hExt1 hM1Opt hE) hPreRest hSub
          exact ⟨rawBody, φ', envOrigT, stOrigT, s :: preOrig, s₀Orig, postOrig, stOrig₂, hSteps,
            by simp [hEqOrig], .cons_ok hEvSOrig hPreOrig, hSubOrig, hMap⟩
termination_by structural ss

end

theorem prefixEval_aliasInPlaceLoop_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec)
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} :
    ∀ (fuel : Nat) {bodyOpt : Stmt} {envOpt : Env} {stOpt : RuntimeState}
      {s : Stmt} {env₀ : Env} {st₀ : RuntimeState},
      stmtIsPureSeq s = true → AllCallsInSpec spec s → EnvInitOk st₀.heap env₀ →
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyOpt) envOpt stOpt
        (aliasInPlaceLoop fuel s) env₀ st₀ →
      ∃ (bodyRaw : Stmt) (envRaw : Env) (stRaw : RuntimeState) (φ : AllocId → Option AllocId),
        InPlaceBodySteps bodyRaw bodyOpt ∧
        PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyRaw) envRaw stRaw s env₀ st₀ ∧
        OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? bodyOpt))
          φ stOpt stRaw envOpt envRaw
  | 0, bodyOpt, envOpt, stOpt, s, env₀, st₀, hP, _, hInit, hPre => by
    have hIds := (prefixEval_preserves_envIdsLt (stmtSyncWellFormed_of_pureSeq.1 _ hP)
      (envIdsLt_of_envInitOk hInit) hPre).1
    exact ⟨bodyOpt, envOpt, stOpt, _, .refl _, hPre, OuterAllocMap.refl hIds⟩
  | fuel + 1, bodyOpt, envOpt, stOpt, s, env₀, st₀, hP, hCalls, hInit, hPre => by
    unfold aliasInPlaceLoop at hPre
    cases hStep : aliasInPlaceStep s with
    | none =>
      rw [hStep] at hPre
      have hIds := (prefixEval_preserves_envIdsLt (stmtSyncWellFormed_of_pureSeq.1 _ hP)
        (envIdsLt_of_envInitOk hInit) hPre).1
      exact ⟨bodyOpt, envOpt, stOpt, _, .refl _, hPre, OuterAllocMap.refl hIds⟩
    | some s' =>
      rw [hStep] at hPre
      have hPres := aliasInPlaceStep_preserves spec s s' hStep
      obtain ⟨bodyMid, envMid, stMid, φ₁, hSteps1, hPreMid, hMap1⟩ :=
        prefixEval_aliasInPlaceLoop_parLoop hRef fuel (hPres.2.1 hP) (hPres.2.2.2 hCalls) hInit hPre
      obtain ⟨bodyRaw, φ₂, envRaw, stRaw, hSteps2, hPreRaw, hMap2⟩ :=
        prefixEval_aliasInPlaceStep_parLoop hRef hP hCalls hStep
          ⟨heapRel_init st₀.heap, rfl, rfl, rfl⟩ (envRel_init hInit) hPreMid
      have hSub : ∀ v, stmtMentionsVar v (.loop sym mwE bounds stepE? bodyOpt) = true →
          stmtMentionsVar v (.loop sym mwE bounds stepE? bodyMid) = true := fun v hv => by
        rw [stmtMentionsVar_loop] at hv ⊢; simp_bool at hv ⊢
        exact hv.imp id (hSteps1.mentions_sub v)
      exact ⟨bodyRaw, envRaw, stRaw, fun id => (φ₁ id).bind φ₂,
        hSteps2.trans hSteps1, hPreRaw, hMap1.trans hSub hMap2⟩

/-- Unwind `PrefixEval` for a loop target through top-level `aliasInPlace`. -/
theorem prefixEval_aliasInPlace_parLoop {opEnv : OpEnv} {spec : PipelineSpec}
    (hRef : RefinesSound (rtEnvSpec opEnv) opEnv spec)
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt}
    {envOpt : Env} {stOpt : RuntimeState}
    {s : Stmt} {env₀ : Env} {st₀ : RuntimeState}
    (hCalls : AllCallsInSpec spec s) (hInit : EnvInitOk st₀.heap env₀)
    (hWf : stmtSyncWellFormed s = true)
    (hPre : PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyOpt) envOpt stOpt
      (aliasInPlace s) env₀ st₀) :
    ∃ (bodyRaw : Stmt) (envRaw : Env) (stRaw : RuntimeState) (φ : AllocId → Option AllocId),
      InPlaceBodySteps bodyRaw bodyOpt ∧
      PrefixEval (rtEnvSpec opEnv) (.loop sym mwE bounds stepE? bodyRaw) envRaw stRaw s env₀ st₀ ∧
      OuterAllocMap (fun v => stmtMentionsVar v (.loop sym mwE bounds stepE? bodyOpt))
        φ stOpt stRaw envOpt envRaw ∧
      (stmtIsPureSeq s = false → bodyRaw = bodyOpt ∧ envRaw = envOpt ∧ stRaw = stOpt) := by
  unfold aliasInPlace at hPre
  cases hP : stmtIsPureSeq s with
  | true =>
    simp only [hP, ↓reduceIte] at hPre
    obtain ⟨bodyRaw, envRaw, stRaw, φ, hSteps, hPreRaw, hMap⟩ :=
      prefixEval_aliasInPlaceLoop_parLoop hRef (countAllocates s) hP hCalls hInit hPre
    exact ⟨bodyRaw, envRaw, stRaw, φ, hSteps, hPreRaw, hMap, fun hF => by cases hF⟩
  | false =>
    simp only [hP, Bool.false_eq_true, ↓reduceIte] at hPre
    have hIds := (prefixEval_preserves_envIdsLt hWf (envIdsLt_of_envInitOk hInit) hPre).1
    exact ⟨bodyOpt, envOpt, stOpt, _, .refl _, hPre, OuterAllocMap.refl hIds, fun _ => ⟨rfl, rfl, rfl⟩⟩

end Slinky.Builder
