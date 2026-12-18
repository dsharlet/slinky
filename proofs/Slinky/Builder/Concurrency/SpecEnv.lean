/-
Lifts terminating concurrent executions under an arbitrary refining `RuntimeOpEnv` (`rtEnv`)
to failure-free `NoFailTrace` executions under the canonical specification environment
`rtEnvSpec opEnv` (`concEvalPipeline_to_noFailTrace`).
-/

module

public import Slinky.Builder.Concurrency.NoFail

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Semaphore Relation & Pure/Sync Check Transport -/

def PtrRel (φ : AllocId → Option AllocId) (p₁ p₂ : BufPtr) : Prop :=
  p₁.coord = p₂.coord ∧ BackingRel φ p₁.backing p₂.backing

def SemsRel (φ : AllocId → Option AllocId) (s₁ s₂ : Semaphores) : Prop :=
  ∀ p₁ p₂, PtrRel φ p₁ p₂ → s₁ p₁ = s₂ p₂

abbrev EnvValRel (φ : AllocId → Option AllocId) (e₁ e₂ : Env) : Prop :=
  ∀ v, match e₁ v, e₂ v with | none, none => True | some r₁, some r₂ => ValRel φ r₁ r₂ | _, _ => False

theorem semsRel_set_of_inj {φ : AllocId → Option AllocId}
    (hInj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1)
    {s₁ s₂ : Semaphores} (hS : SemsRel φ s₁ s₂)
    {p₁ p₂ : BufPtr} (hp : PtrRel φ p₁ p₂) (c : Int) :
    SemsRel φ (s₁.set p₁ c) (s₂.set p₂ c) := by
  intro q₁ q₂ hq
  have hIff : q₁ = p₁ ↔ q₂ = p₂ := by
    rcases p₁ with ⟨bk1, co1⟩; rcases p₂ with ⟨bk2, co2⟩
    rcases q₁ with ⟨bk3, co3⟩; rcases q₂ with ⟨bk4, co4⟩
    simp only [PtrRel, BufPtr.mk.injEq] at hp hq ⊢
    constructor
    · rintro ⟨rfl, rfl⟩
      refine ⟨?_, hq.1.symm.trans hp.1⟩
      cases bk3 <;> cases bk2 <;> cases bk4 <;> simp [BackingRel] at hp hq ⊢
      · exact Option.some.inj (hq.2.symm.trans hp.2)
      · exact hq.2.symm.trans hp.2
    · rintro ⟨rfl, rfl⟩
      refine ⟨?_, hq.1.trans hp.1.symm⟩
      cases bk1 <;> cases bk4 <;> cases bk3 <;> simp [BackingRel] at hp hq ⊢
      · exact hInj _ _ _ hq.2 hp.2
      · exact hq.2.trans hp.2.symm
  simp only [Semaphores.set, beq_iff_eq]
  by_cases h1 : q₁ = p₁
  · simp [h1, hIff.mp h1]
  · simp [h1, mt hIff.mpr h1, hS q₁ q₂ hq]

theorem semsRel_foldl_add {φ : AllocId → Option AllocId}
    (hInj : ∀ i1 j1 i2, φ i1 = some i2 → φ j1 = some i2 → i1 = j1) (sign : Int) :
    ∀ {ps₁ ps₂ : List (BufPtr × Int)} {s₁ s₂ : Semaphores},
      List.Forall₂ (fun a b => PtrRel φ a.1 b.1 ∧ a.2 = b.2) ps₁ ps₂ →
      SemsRel φ s₁ s₂ →
      SemsRel φ (ps₁.foldl (fun s (p, c) => s.add p (sign * c)) s₁)
                (ps₂.foldl (fun s (p, c) => s.add p (sign * c)) s₂)
  | [], [], _, _, .nil, hS => hS
  | (p₁, c₁) :: _, (p₂, c₂) :: _, s₁, s₂, .cons ⟨hp, hc⟩ hr, hS => by
    subst hc
    simp only [List.foldl_cons]
    have hAdd : SemsRel φ (s₁.add p₁ (sign * c₁)) (s₂.add p₂ (sign * c₁)) := by
      have hEq1 : s₁.add p₁ (sign * c₁) = s₁.set p₁ (s₁ p₁ + sign * c₁) := by
        funext q; simp only [Semaphores.add, Semaphores.set, beq_iff_eq]; split <;> simp_all
      have hEq2 : s₂.add p₂ (sign * c₁) = s₂.set p₂ (s₂ p₂ + sign * c₁) := by
        funext q; simp only [Semaphores.add, Semaphores.set, beq_iff_eq]; split <;> simp_all
      rw [hEq1, hEq2, hS p₁ p₂ hp]
      exact semsRel_set_of_inj hInj hS hp (s₂ p₂ + sign * c₁)
    exact semsRel_foldl_add hInj sign hr hAdd

theorem evalSemPairs_rel {φ : AllocId → Option AllocId}
    (fnEnv : PureExprEnv) (td : TaskId → Bool) {e₁ e₂ : Env} {st₁ st₂ : RuntimeState}
    (fn : Intrinsic) :
    ∀ (args : List (Option Expr)), isPureExprOptList args = true → EnvValRel φ e₁ e₂ →
      ∀ pairs₁ st₁', evalSemPairs fnEnv td e₁ st₁ fn args = .ok (pairs₁, st₁') →
        st₁' = st₁ ∧ ∃ pairs₂, evalSemPairs fnEnv td e₂ st₂ fn args = .ok (pairs₂, st₂) ∧
          List.Forall₂ (fun a b => PtrRel φ a.1 b.1 ∧ a.2 = b.2) pairs₁ pairs₂
  | [], _, _, pairs₁, st₁', hEv => by
    simp only [evalSemPairs, Except.ok.injEq, Prod.mk.injEq] at hEv
    rcases hEv with ⟨rfl, rfl⟩; exact ⟨rfl, [], by simp [evalSemPairs], .nil⟩
  | [some _], _, _, _, _, hEv => by simp [evalSemPairs] at hEv
  | none :: _, _, _, _, _, hEv => by simp [evalSemPairs] at hEv
  | some semE :: cntE? :: rest, hP, hV, pairs₁, st₁', hEv => by
    simp only [isPureExprOptList, Bool.and_eq_true] at hP
    simp only [evalSemPairs, bind, Except.bind] at hEv
    cases hSem₁ : evalExpr fnEnv td e₁ st₁ semE with
    | error _ => rw [hSem₁] at hEv; cases hEv
    | ok pr₁ =>
      rcases pr₁ with ⟨sv₁, s₁⟩; rw [hSem₁] at hEv; dsimp only at hEv
      have hSemR := evalExpr_rel fnEnv td semE e₁ e₂ st₁ st₂ hP.1 hV
      rw [hSem₁] at hSemR
      cases hSem₂ : evalExpr fnEnv td e₂ st₂ semE with
      | error _ => rw [hSem₂] at hSemR; cases hSemR
      | ok pr₂ =>
        rcases pr₂ with ⟨sv₂, st₂'⟩
        rw [hSem₂] at hSemR; rcases hSemR with ⟨hSvR, hS1Eq, hSt2Eq⟩; subst s₁; subst st₂'
        cases sv₁ with
        | ptr op₁ =>
          cases op₁ with
          | none => cases hEv
          | some bp₁ =>
            dsimp only at hEv
            cases sv₂ with
            | ptr op₂ =>
              cases op₂ with
              | none => cases hSvR
              | some bp₂ =>
                have hPr : PtrRel φ bp₁ bp₂ := hSvR
                cases cntE? with
                | none =>
                  dsimp only at hEv
                  simp only [isPureExprOptList] at hP
                  cases hMore₁ : evalSemPairs fnEnv td e₁ st₁ fn rest with
                  | error _ => rw [hMore₁] at hEv; cases hEv
                  | ok mr₁ =>
                    rcases mr₁ with ⟨more₁, s₃⟩; rw [hMore₁] at hEv
                    simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                    obtain ⟨rfl, more₂, hMore₂, hRelM⟩ := evalSemPairs_rel fnEnv td (st₂ := st₂) fn rest hP.2 hV more₁ s₃ hMore₁
                    refine ⟨rfl, (bp₂, 1) :: more₂, ?_, .cons ⟨hPr, rfl⟩ hRelM⟩
                    simp only [evalSemPairs, bind, Except.bind, hSem₂, hMore₂]
                | some ce =>
                  dsimp only at hEv
                  simp only [isPureExprOptList, Bool.and_eq_true] at hP
                  cases hCe₁ : evalExpr fnEnv td e₁ st₁ ce with
                  | error _ => rw [hCe₁] at hEv; cases hEv
                  | ok cr₁ =>
                    rcases cr₁ with ⟨cv₁, s2'⟩; rw [hCe₁] at hEv; dsimp only at hEv
                    have hCeR := evalExpr_rel fnEnv td ce e₁ e₂ st₁ st₂ hP.2.1 hV
                    rw [hCe₁] at hCeR
                    cases hCe₂ : evalExpr fnEnv td e₂ st₂ ce with
                    | error _ => rw [hCe₂] at hCeR; cases hCeR
                    | ok cr₂ =>
                      rcases cr₂ with ⟨cv₂, s2''⟩
                      rw [hCe₂] at hCeR; rcases hCeR with ⟨hCvR, hS2Eq, hS22Eq⟩; subst s2'; subst s2''
                      cases cv₁ with
                      | int cnt₁ =>
                        cases cv₂ with
                        | int cnt₂ =>
                          simp only [ValRel] at hCvR; subst hCvR; dsimp only at hEv
                          cases hMore₁ : evalSemPairs fnEnv td e₁ st₁ fn rest with
                          | error _ => rw [hMore₁] at hEv; cases hEv
                          | ok mr₁ =>
                            rcases mr₁ with ⟨more₁, s₃⟩; rw [hMore₁] at hEv
                            simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                            obtain ⟨rfl, more₂, hMore₂, hRelM⟩ := evalSemPairs_rel fnEnv td (st₂ := st₂) fn rest hP.2.2 hV more₁ s₃ hMore₁
                            refine ⟨rfl, (bp₂, cnt₁) :: more₂, ?_, .cons ⟨hPr, rfl⟩ hRelM⟩
                            simp only [evalSemPairs, bind, Except.bind, hSem₂, hCe₂, hMore₂]
                        | _ => cases hCvR
                      | _ => cases hEv
            | _ => cases hSvR
        | _ => cases hEv

theorem list_forall₂_mem_right {α β : Type} {R : α → β → Prop} {xs : List α} {ys : List β}
    (h : List.Forall₂ R xs ys) : ∀ {b}, b ∈ ys → ∃ a ∈ xs, R a b := by
  induction h with
  | nil => intro _ hb; cases hb
  | cons hhd _ ih =>
    intro b hb
    rcases List.mem_cons.mp hb with rfl | hmem
    · exact ⟨_, List.mem_cons_self, hhd⟩
    · obtain ⟨a, ha, hr⟩ := ih hmem; exact ⟨a, List.mem_cons_of_mem _ ha, hr⟩

theorem evalSyncCheck_rel {φ φEnd : AllocId → Option AllocId}
    (fnEnv : PureExprEnv) (td : TaskId → Bool) {e₁ e₂ : Env} {st₁ st₂ st₁' : RuntimeState}
    {cond : Expr} {v₁ : RuntimeVal}
    (hSync : isSyncCheckExpr cond = true)
    (hSub : ∀ id1 id2, φ id1 = some id2 → φEnd id1 = some id2)
    (hInj : ∀ i1 j1 i2, φEnd i1 = some i2 → φEnd j1 = some i2 → i1 = j1)
    (hS : SemsRel φEnd st₁.sems st₂.sems)
    (hV : EnvValRel φ e₁ e₂)
    (hEv : evalExpr fnEnv td e₁ st₁ cond = .ok (v₁, st₁')) (hTr : v₁.isTruthy = true) :
    ∃ v₂ st₂', evalExpr fnEnv td e₂ st₂ cond = .ok (v₂, st₂') ∧ v₂.isTruthy = true ∧
      st₁'.heap = st₁.heap ∧ st₂'.heap = st₂.heap ∧
      st₁'.trace = st₁.trace ∧ st₂'.trace = st₂.trace ∧
      st₁'.nextTraceToken = st₁.nextTraceToken ∧ st₂'.nextTraceToken = st₂.nextTraceToken ∧
      SemsRel φEnd st₁'.sems st₂'.sems := by
  have hSubPtr : ∀ {p₁ p₂}, PtrRel φ p₁ p₂ → PtrRel φEnd p₁ p₂ := fun {p₁ p₂} hp => by
    refine ⟨hp.1, ?_⟩
    cases h1 : p₁.backing <;> cases h2 : p₂.backing <;> simp [PtrRel, BackingRel, h1, h2] at hp ⊢
    · exact hSub _ _ hp.2
    · exact hp.2
  unfold isSyncCheckExpr at hSync; simp only [Bool.or_eq_true] at hSync
  rcases hSync with hPure | hSem
  · have hR := evalExpr_rel fnEnv td cond e₁ e₂ st₁ st₂ hPure hV
    rw [hEv] at hR
    cases hEv₂ : evalExpr fnEnv td e₂ st₂ cond with
    | error _ => rw [hEv₂] at hR; cases hR
    | ok pr₂ =>
      rcases pr₂ with ⟨v₂, s2'⟩
      rw [hEv₂] at hR; rcases hR with ⟨hVR, hS1Eq, hS2Eq⟩; subst st₁'; subst s2'
      exact ⟨v₂, st₂, rfl, (valRel_isTruthy hVR).symm.trans hTr, rfl, rfl, rfl, rfl, rfl, rfl, hS⟩
  · cases cond with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      cases fn with
      | semaphoreInit =>
        rcases args with _ | ⟨_ | semE, _ | ⟨cntE?, _ | _⟩⟩ <;> try (simp [evalExpr] at hEv; done)
        simp only [isPureExprOptList, Bool.and_eq_true] at hSem
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hSem₁ : evalExpr fnEnv td e₁ st₁ semE with
        | error _ => rw [hSem₁] at hEv; cases hEv
        | ok pr₁ =>
          rcases pr₁ with ⟨sv₁, s₁⟩; rw [hSem₁] at hEv; dsimp only at hEv
          have hSemR := evalExpr_rel fnEnv td semE e₁ e₂ st₁ st₂ hSem.2.1 hV
          rw [hSem₁] at hSemR
          cases hSem₂ : evalExpr fnEnv td e₂ st₂ semE with
          | error _ => rw [hSem₂] at hSemR; cases hSemR
          | ok pr₂ =>
            rcases pr₂ with ⟨sv₂, s2'⟩
            rw [hSem₂] at hSemR; rcases hSemR with ⟨hSvR, hS1Eq, hS2Eq⟩; subst s₁; subst s2'
            cases sv₁ with
            | ptr op₁ =>
              cases op₁ with
              | none => cases hEv
              | some bp₁ =>
                dsimp only at hEv
                cases sv₂ with
                | ptr op₂ =>
                  cases op₂ with
                  | none => cases hSvR
                  | some bp₂ =>
                    have hPr : PtrRel φEnd bp₁ bp₂ := hSubPtr hSvR
                    cases cntE? with
                    | none =>
                      simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                      exact ⟨.int 1, { st₂ with sems := st₂.sems.set bp₂ 0 },
                        by simp [evalExpr, bind, Except.bind, hSem₂], rfl, rfl, rfl, rfl, rfl, rfl, rfl,
                        semsRel_set_of_inj hInj hS hPr 0⟩
                    | some ce =>
                      dsimp only at hEv
                      simp only [isPureExprOptList, Bool.and_true] at hSem
                      cases hCe₁ : evalExpr fnEnv td e₁ st₁ ce with
                      | error _ => rw [hCe₁] at hEv; cases hEv
                      | ok cr₁ =>
                        rcases cr₁ with ⟨cv₁, s2''⟩; rw [hCe₁] at hEv; dsimp only at hEv
                        have hCeR := evalExpr_rel fnEnv td ce e₁ e₂ st₁ st₂ hSem.2.2 hV
                        rw [hCe₁] at hCeR
                        cases hCe₂ : evalExpr fnEnv td e₂ st₂ ce with
                        | error _ => rw [hCe₂] at hCeR; cases hCeR
                        | ok cr₂ =>
                          rcases cr₂ with ⟨cv₂, s2'''⟩
                          rw [hCe₂] at hCeR; rcases hCeR with ⟨hCvR, hS2Eq, hS3Eq⟩; subst s2''; subst s2'''
                          cases cv₁ with
                          | int cnt₁ =>
                            cases cv₂ with
                            | int cnt₂ =>
                              simp only [ValRel] at hCvR; subst hCvR
                              simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                              exact ⟨.int 1, { st₂ with sems := st₂.sems.set bp₂ cnt₁ },
                                by simp [evalExpr, bind, Except.bind, hSem₂, hCe₂], rfl, rfl, rfl, rfl, rfl, rfl, rfl,
                                semsRel_set_of_inj hInj hS hPr cnt₁⟩
                            | _ => cases hCvR
                          | _ => cases hEv
                | _ => cases hSvR
            | _ => cases hEv
      | semaphoreSignal =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hPs₁ : evalSemPairs fnEnv td e₁ st₁ .semaphoreSignal args with
        | error _ => rw [hPs₁] at hEv; cases hEv
        | ok pr₁ =>
          rcases pr₁ with ⟨ps₁, s₁⟩; rw [hPs₁] at hEv
          simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
          obtain ⟨hS1Eq, ps₂, hPs₂, hRelP⟩ := evalSemPairs_rel fnEnv td (st₂ := st₂) .semaphoreSignal args hSem.2 hV ps₁ s₁ hPs₁
          subst s₁
          have hRelPEnd : List.Forall₂ (fun a b => PtrRel φEnd a.1 b.1 ∧ a.2 = b.2) ps₁ ps₂ :=
            hRelP.imp fun _ _ h => ⟨hSubPtr h.1, h.2⟩
          refine ⟨.int 1, { st₂ with sems := ps₂.foldl (fun s (p, c) => s.add p c) st₂.sems },
            by simp [evalExpr, bind, Except.bind, hPs₂], rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
          simpa using semsRel_foldl_add hInj 1 hRelPEnd hS
      | semaphoreWait =>
        simp only [evalExpr, bind, Except.bind] at hEv
        cases hPs₁ : evalSemPairs fnEnv td e₁ st₁ .semaphoreWait args with
        | error _ => rw [hPs₁] at hEv; cases hEv
        | ok pr₁ =>
          rcases pr₁ with ⟨ps₁, s₁⟩; rw [hPs₁] at hEv; dsimp only at hEv
          obtain ⟨hS1Eq, ps₂, hPs₂, hRelP⟩ := evalSemPairs_rel fnEnv td (st₂ := st₂) .semaphoreWait args hSem.2 hV ps₁ s₁ hPs₁
          subst s₁
          have hRelPEnd : List.Forall₂ (fun a b => PtrRel φEnd a.1 b.1 ∧ a.2 = b.2) ps₁ ps₂ :=
            hRelP.imp fun _ _ h => ⟨hSubPtr h.1, h.2⟩
          split at hEv
          · rename_i hAllGe
            simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
            have hAllGe₂ : ps₂.all (fun (p, c) => decide (st₂.sems p ≥ c)) = true := by
              rw [List.all_eq_true]; intro ⟨p₂, c₂⟩ hm₂
              obtain ⟨⟨p₁, c₁⟩, hm₁, hpR, hcEq⟩ := list_forall₂_mem_right hRelPEnd hm₂
              dsimp only at hpR hcEq
              have h1 := List.all_eq_true.mp hAllGe (p₁, c₁) hm₁
              simp only [decide_eq_true_eq] at h1 ⊢; rw [← hS p₁ p₂ hpR, ← hcEq]; exact h1
            refine ⟨.int 1, { st₂ with sems := ps₂.foldl (fun s (p, c) => s.add p (-c)) st₂.sems },
              by simp [evalExpr, bind, Except.bind, hPs₂, hAllGe₂], rfl, rfl, rfl, rfl, rfl, rfl, rfl, ?_⟩
            simpa using semsRel_foldl_add hInj (-1) hRelPEnd hS
          · cases hEv
      | _ => simp [isSemIntrinsic] at hSem
    | _ => simp at hSem

/-! ### Section 2: `SpecConcRelCore` & Helpers -/

private def BoundGe (n₀ : Nat) (bound : List Var) (e : Env) : Prop :=
  ∀ v ∈ bound, ∀ b id, e.lookupBuf v = some b → b.backing = .alloc id → n₀ ≤ id.id

private def FreeScoped (n₀ : Nat) (e : Env) (s : Stmt) : Prop :=
  ∃ bound, stmtFreeVarsBound bound s = true ∧ BoundGe n₀ bound e

private def FreeScopedList (n₀ : Nat) (e : Env) (ss : List Stmt) : Prop :=
  ∃ bound, stmtListFreeVarsBound bound ss = true ∧ BoundGe n₀ bound e

private theorem boundGe_filter_ne {n₀ : Nat} {bound : List Var} {e : Env}
    (hB : BoundGe n₀ bound e) (sym : Var) (rv : RuntimeVal) :
    BoundGe n₀ (bound.filter (· != sym)) (e.set sym rv) := by
  intro v hv b id hLk hBk
  simp only [List.mem_filter, bne_iff_ne, ne_eq] at hv
  have hLk' : e.lookupBuf v = some b := by simpa [Env.lookupBuf, Env.set, hv.2] using hLk
  exact hB v hv.1 b id hLk' hBk

private theorem evalLetExprBindings_lookup_other {fnEnv : PureExprEnv} {td : TaskId → Bool} :
    ∀ {lets : List (Var × Expr)} {e e' : Env} {st st' : RuntimeState},
      evalLetExprBindings fnEnv td e st lets = .ok (e', st') →
      ∀ v, lets.any (fun p => p.1 == v) = false → e' v = e v
  | [], _, _, _, _, h, _, _ => by
    simp only [evalLetExprBindings, Except.ok.injEq, Prod.mk.injEq] at h; rw [h.1]
  | (w, ex) :: rest, e, e', st, st', h, v, hNot => by
    simp only [List.any_cons, Bool.or_eq_false_iff, beq_eq_false_iff_ne] at hNot
    simp only [evalLetExprBindings, bind, Except.bind] at h
    cases hEv : evalExpr fnEnv td e st ex with
    | error _ => rw [hEv] at h; cases h
    | ok pr =>
      rcases pr with ⟨rv, s1⟩; rw [hEv] at h; dsimp only at h
      have hRest := evalLetExprBindings_lookup_other h v hNot.2
      rw [hRest, Env.set_ne _ _ (Ne.symm hNot.1)]

private theorem heapRel_free_sync {n₀ : Nat} {φ : AllocId → Option AllocId}
    {h₁ h₂ h₁' : Heap} {id₁ id₂ : AllocId}
    (hH : HeapRel n₀ φ (fun _ _ => True) h₁ h₂)
    (hφ : φ id₁ = some id₂) (hGe : n₀ ≤ id₁.id)
    (hFree1 : h₁.free id₁ = some h₁') :
    h₂.free id₂ = some (h₂.freeIfAlive id₂) ∧ h₁' = h₁.freeIfAlive id₁ ∧
      HeapRel n₀ φ (fun _ _ => True) (h₁.freeIfAlive id₁) (h₂.freeIfAlive id₂) := by
  unfold Heap.free at hFree1
  cases hg1 : h₁.allocs[id₁.id]? with
  | none => rw [hg1] at hFree1; cases hFree1
  | some a1 =>
    rw [hg1] at hFree1; dsimp only at hFree1
    cases hAl1 : a1.alive with
    | false => rw [hAl1] at hFree1; cases hFree1
    | true =>
      rw [hAl1] at hFree1; simp only [↓reduceIte, Option.some.injEq] at hFree1
      have hEq1 : h₁' = h₁.freeIfAlive id₁ := by
        subst hFree1; unfold Heap.freeIfAlive; simp [hg1, hAl1]
      obtain ⟨_, hLt2⟩ := hH.dom_lt id₁ id₂ hφ
      have hg2 : h₂.get? id₂ = some h₂.allocs[id₂.id] := List.getElem?_eq_getElem hLt2
      have hAlEq := (hH.alloc_rel id₁ id₂ a1 _ hφ hg1 hg2).1.2.2.1
      have hAl2 : h₂.allocs[id₂.id].alive = true := hAlEq.symm.trans hAl1
      have hFree2 : h₂.free id₂ = some (h₂.freeIfAlive id₂) := by
        unfold Heap.free Heap.freeIfAlive
        have hg2' : h₂.allocs[id₂.id]? = some h₂.allocs[id₂.id] := hg2
        simp [hg2', hAl2]
      exact ⟨hFree2, hEq1, heapRel_freeIfAlive_sync hH hφ hGe⟩

private inductive KontFrameRel (n₀ : Nat) (φ : AllocId → Option AllocId) (h₁ : Heap) :
    KontFrame → KontFrame → Prop where
  | seq {rest e₁ e₂} : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂ →
      FreeScopedList n₀ e₁ rest →
      KontFrameRel n₀ φ h₁ (.seq rest e₁) (.seq rest e₂)
  | restoreEnv {e₁ e₂} : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂ →
      KontFrameRel n₀ φ h₁ (.restoreEnv e₁) (.restoreEnv e₂)
  | freeOnExit {id₁ id₂ e₁ e₂} : φ id₁ = some id₂ → n₀ ≤ id₁.id →
      EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂ →
      KontFrameRel n₀ φ h₁ (.freeOnExit id₁ e₁) (.freeOnExit id₂ e₂)
  | loopNext {sym iters body e₁ e₂} : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂ →
      (∃ bound, stmtFreeVarsBound (bound.filter (· != sym)) body = true ∧ BoundGe n₀ bound e₁) →
      KontFrameRel n₀ φ h₁ (.loopNext sym iters body e₁) (.loopNext sym iters body e₂)
  | joinLoop {ch e₁ e₂} : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂ →
      KontFrameRel n₀ φ h₁ (.joinLoop ch e₁) (.joinLoop ch e₂)

private inductive TaskRel (n₀ : Nat) (φ : AllocId → Option AllocId) (h₁ : Heap) :
    TaskStatus → TaskStatus → Prop where
  | running {s e₁ e₂ k₁ k₂} : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂ →
      FreeScoped n₀ e₁ s →
      List.Forall₂ (KontFrameRel n₀ φ h₁) k₁ k₂ →
      TaskRel n₀ φ h₁ (.running s e₁ k₁) (.running s e₂ k₂)
  | returnOk {k₁ k₂} : List.Forall₂ (KontFrameRel n₀ φ h₁) k₁ k₂ →
      TaskRel n₀ φ h₁ (.returnOk k₁) (.returnOk k₂)
  | done {c} : TaskRel n₀ φ h₁ (.done c) (.done c)

private structure SpecConcRelCore (n₀ : Nat) (φ : AllocId → Option AllocId)
    (csRt csSpec : ConcState) : Prop where
  heap_rel : HeapRel n₀ φ (fun _ _ => True) csRt.shared.heap csSpec.shared.heap
  trace_eq : csRt.shared.trace = csSpec.shared.trace
  token_eq : csRt.shared.nextTraceToken = csSpec.shared.nextTraceToken
  tasks_rel : List.Forall₂ (TaskRel n₀ φ csRt.shared.heap) csRt.tasks csSpec.tasks

theorem list_forall₂_getElem? {α β : Type} {R : α → β → Prop} {xs : List α} {ys : List β}
    (h : List.Forall₂ R xs ys) {i : Nat} {a : α} (ha : xs[i]? = some a) :
    ∃ b, ys[i]? = some b ∧ R a b := by
  induction h generalizing i with
  | nil => simp at ha
  | cons hhd htl ih =>
    cases i with
    | zero => simp only [List.getElem?_cons_zero, Option.some.injEq] at ha; subst ha; exact ⟨_, rfl, hhd⟩
    | succ i' => exact ih ha

theorem list_forall₂_set {α β : Type} {R : α → β → Prop} {xs : List α} {ys : List β}
    (h : List.Forall₂ R xs ys) (i : Nat) {a : α} {b : β} (hab : R a b) :
    List.Forall₂ R (xs.set i a) (ys.set i b) := by
  induction h generalizing i with
  | nil => exact .nil
  | cons hhd htl ih =>
    cases i with
    | zero => exact .cons hab htl
    | succ i' => exact .cons hhd (ih i')

theorem list_forall₂_append {α β : Type} {R : α → β → Prop}
    {xs₁ xs₂ : List α} {ys₁ ys₂ : List β}
    (h1 : List.Forall₂ R xs₁ ys₁) (h2 : List.Forall₂ R xs₂ ys₂) :
    List.Forall₂ R (xs₁ ++ xs₂) (ys₁ ++ ys₂) := by
  induction h1 with
  | nil => exact h2
  | cons hhd _ ih => exact .cons hhd ih

theorem list_forall₂_map {α β γ : Type} {R : β → γ → Prop}
    (f : α → β) (g : α → γ) (h : ∀ a, R (f a) (g a)) :
    ∀ xs : List α, List.Forall₂ R (xs.map f) (xs.map g)
  | [] => .nil
  | a :: rest => .cons (h a) (list_forall₂_map f g h rest)

private theorem list_forall₂_isTaskDone {n₀ : Nat} {φ : AllocId → Option AllocId} {h₁ : Heap}
    {cs₁ cs₂ : ConcState} (h : List.Forall₂ (TaskRel n₀ φ h₁) cs₁.tasks cs₂.tasks) :
    cs₁.isTaskDone = cs₂.isTaskDone ∧ cs₁.allDone = cs₂.allDone ∧ cs₁.firstFailureCode = cs₂.firstFailureCode := by
  have hRC : ∀ tid, cs₁.taskReturnCode? tid = cs₂.taskReturnCode? tid := fun tid => by
    unfold ConcState.taskReturnCode?
    cases h1 : cs₁.tasks[tid.id]? with
    | none => rw [List.getElem?_eq_none (h.length_eq ▸ List.getElem?_eq_none_iff.mp h1)]
    | some t1 => obtain ⟨t2, h2, hr⟩ := list_forall₂_getElem? h h1; rw [h2]; cases hr <;> rfl
  have hTD : cs₁.isTaskDone = cs₂.isTaskDone := by
    funext tid; unfold ConcState.isTaskDone
    cases h1 : cs₁.tasks[tid.id]? with
    | none => rw [List.getElem?_eq_none (h.length_eq ▸ List.getElem?_eq_none_iff.mp h1)]
    | some t1 => obtain ⟨t2, h2, hr⟩ := list_forall₂_getElem? h h1; rw [h2]; cases hr <;> rfl
  refine ⟨hTD, by funext xs; simp [ConcState.allDone, hTD], by funext xs; simp [ConcState.firstFailureCode, hRC]⟩

private theorem envRel_of_free_ge {n₀ : Nat} {φ : AllocId → Option AllocId} {h₁ : Heap} {idF : AllocId}
    (hGe : n₀ ≤ idF.id) {e₁ e₂ : Env} (hE : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂) :
    EnvRel n₀ φ (fun _ _ => True) [] (h₁.freeIfAlive idF) e₁ e₂ where
  val_rel := hE.val_rel
  mask_ok _ _ _ _ _ _ _ _ _ := trivial
  tracked_ok _ _ _ _ _ _ _ := trivial
  range_ok := hE.range_ok
  init_live v rv id a hv hVal hLt hg' := by
    have hNe : id ≠ idF := fun heq => by rw [heq] at hLt; omega
    have hg : h₁.get? id = some a := by
      unfold Heap.freeIfAlive Heap.get? at hg'
      change h₁.allocs[id.id]? = some a
      cases hf : h₁.allocs[idF.id]? with
      | none => simpa [hf] using hg'
      | some af =>
        cases hAl : af.alive with
        | false => simpa [hf, hAl] using hg'
        | true =>
          simp only [hf, hAl, ↓reduceIte] at hg'
          have hNeId : idF.id ≠ id.id := fun e => hNe (by cases id; cases idF; simp at e; subst e; rfl)
          rwa [List.getElem?_set_ne hNeId] at hg'
    exact hE.init_live v rv id a hv hVal hLt hg

private theorem taskRel_of_step {n₀ : Nat} {φ φ' : AllocId → Option AllocId} {h₁ h₁' h₂ : Heap}
    (hn0 : n₀ ≤ h₁.allocs.length) (hExt : PhiExt h₁ h₂ φ φ') (hM : HeapMetaPreserved h₁ h₁')
    {t₁ t₂ : TaskStatus} (h : TaskRel n₀ φ h₁ t₁ t₂) : TaskRel n₀ φ' h₁' t₁ t₂ := by
  have hE := fun {e₁ e₂} (he : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂) =>
    envRel_of_step hn0 (fun _ _ _ => trivial) hExt hM he
  have hK : ∀ {k₁ k₂}, List.Forall₂ (KontFrameRel n₀ φ h₁) k₁ k₂ → List.Forall₂ (KontFrameRel n₀ φ' h₁') k₁ k₂ :=
    fun hk => hk.imp fun _ _ hf => by
      cases hf with
      | seq he hF => exact .seq (hE he) hF
      | restoreEnv he => exact .restoreEnv (hE he)
      | freeOnExit hφ hGe he => exact .freeOnExit (hExt.1 _ _ hφ) hGe (hE he)
      | loopNext he hF => exact .loopNext (hE he) hF
      | joinLoop he => exact .joinLoop (hE he)
  cases h with
  | running he hF hk => exact .running (hE he) hF (hK hk)
  | returnOk hk => exact .returnOk (hK hk)
  | done => exact .done

private theorem taskRel_of_free {n₀ : Nat} {φ : AllocId → Option AllocId} {h₁ : Heap} {idF : AllocId}
    (hGe : n₀ ≤ idF.id) {t₁ t₂ : TaskStatus} (h : TaskRel n₀ φ h₁ t₁ t₂) :
    TaskRel n₀ φ (h₁.freeIfAlive idF) t₁ t₂ := by
  have hK : ∀ {k₁ k₂}, List.Forall₂ (KontFrameRel n₀ φ h₁) k₁ k₂ →
      List.Forall₂ (KontFrameRel n₀ φ (h₁.freeIfAlive idF)) k₁ k₂ :=
    fun hk => hk.imp fun _ _ hf => by
      cases hf with
      | seq he hF => exact .seq (envRel_of_free_ge hGe he) hF
      | restoreEnv he => exact .restoreEnv (envRel_of_free_ge hGe he)
      | freeOnExit hφ hG he => exact .freeOnExit hφ hG (envRel_of_free_ge hGe he)
      | loopNext he hF => exact .loopNext (envRel_of_free_ge hGe he) hF
      | joinLoop he => exact .joinLoop (envRel_of_free_ge hGe he)
  cases h with
  | running he hF hk => exact .running (envRel_of_free_ge hGe he) hF (hK hk)
  | returnOk hk => exact .returnOk (hK hk)
  | done => exact .done

private theorem envRel_restrict_true {n₀ : Nat} {φ : AllocId → Option AllocId} {h₁ : Heap}
    {e₁ e₂ : Env} (hE : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂) (vs : List Var) :
    EnvRel n₀ φ (fun _ _ => True) [] h₁ (e₁.restrict vs) (e₂.restrict vs) where
  val_rel v := by
    by_cases hMem : v ∈ vs
    · simp only [Env.restrict, hMem, ↓reduceIte]; exact hE.val_rel v
    · simp only [Env.restrict, hMem, ↓reduceIte]
  mask_ok _ _ _ _ _ _ _ _ _ := trivial
  tracked_ok _ _ _ _ _ _ _ := trivial
  range_ok := envCoordMapInRange_restrict hE.range_ok vs
  init_live v rv id a hv hVal hLt hG := by
    unfold Env.restrict at hv; split at hv
    · exact hE.init_live v rv id a hv hVal hLt hG
    · cases hv

private theorem envRel_set_true {n₀ : Nat} {φ : AllocId → Option AllocId} {h₁ : Heap}
    {e₁ e₂ : Env} (hE : EnvRel n₀ φ (fun _ _ => True) [] h₁ e₁ e₂)
    (sym : Var) {r₁ r₂ : RuntimeVal} (hr : ValRel φ r₁ r₂)
    (hRng : ∀ b, r₁ = .buf b → BufCoordMapInRange b)
    (hInit : ∀ id a, ValHasAllocId id r₁ → id.id < n₀ → h₁.get? id = some a → a.alive = true) :
    EnvRel n₀ φ (fun _ _ => True) [] h₁ (e₁.set sym r₁) (e₂.set sym r₂) where
  val_rel v := by
    by_cases hEq : v = sym
    · subst hEq; simpa [Env.set_same] using hr
    · rw [Env.set_ne _ _ hEq, Env.set_ne _ _ hEq]; exact hE.val_rel v
  mask_ok _ _ _ _ _ _ _ _ _ := trivial
  tracked_ok _ _ _ _ _ _ _ := trivial
  range_ok v b hv := by
    by_cases hEq : v = sym
    · subst hEq; simp only [Env.set_same, Option.some.injEq] at hv; exact hRng b hv
    · rw [Env.set_ne _ _ hEq] at hv; exact hE.range_ok v b hv
  init_live v r id a hv hVal hLt hg := by
    by_cases hEq : v = sym
    · subst hEq; simp only [Env.set_same, Option.some.injEq] at hv; subst hv; exact hInit id a hVal hLt hg
    · rw [Env.set_ne _ _ hEq] at hv; exact hE.init_live v r id a hv hVal hLt hg

private theorem evalExpr_initLive {n₀ : Nat} {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {e₁ : Env} {st₁ st₁' : RuntimeState} {ex : Expr} {rv : RuntimeVal}
    (hP : isPureExpr ex = true)
    (hInit : ∀ v rv0 id a, e₁ v = some rv0 → ValHasAllocId id rv0 → id.id < n₀ → st₁.heap.get? id = some a → a.alive = true)
    (hEv : evalExpr fnEnv td e₁ st₁ ex = .ok (rv, st₁')) :
    ∀ id a, ValHasAllocId id rv → id.id < n₀ → st₁.heap.get? id = some a → a.alive = true := by
  intro id a hVal hLt hG
  by_contra hNotAlive
  exact evalExpr_noAllocId fnEnv td id ex e₁ st₁ st₁' rv hP
    (fun v rv0 hv _ hHas => hNotAlive (hInit v rv0 id a hv hHas hLt hG)) hEv hVal

private theorem evalLetExprBindings_initLive {n₀ : Nat} {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {lets : List (Var × Expr)} {e₁ e₁' : Env} {st₁ st₁' : RuntimeState}
    (hP : isPureExprLets lets = true)
    (hInit : ∀ v rv0 id a, e₁ v = some rv0 → ValHasAllocId id rv0 → id.id < n₀ → st₁.heap.get? id = some a → a.alive = true)
    (hEv : evalLetExprBindings fnEnv td e₁ st₁ lets = .ok (e₁', st₁')) :
    ∀ v rv id a, e₁' v = some rv → ValHasAllocId id rv → id.id < n₀ → st₁.heap.get? id = some a → a.alive = true := by
  intro v rv id a hv hVal hLt hG
  by_contra hNotAlive
  have hNo : ∀ u rvu, e₁ u = some rvu → exprMentionsVarLets u lets = true → ¬ ValHasAllocId id rvu :=
    fun u rvu hu _ hHas => hNotAlive (hInit u rvu id a hu hHas hLt hG)
  rcases evalLetExprBindings_noAllocId fnEnv td id lets e₁ st₁ e₁' st₁' hP hNo hEv v rv hv with hN | ⟨_, hOld⟩
  · exact hN hVal
  · exact hNotAlive (hInit v rv id a hOld hVal hLt hG)

theorem execCopyStmt_with_sems {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st : RuntimeState} {srcBuf dstBuf : BufferVal} {srcX : List Expr}
    {dstX : List Var} {padBuf? : Option BufferVal} (hP : isPureExprList srcX = true) (s : Semaphores) :
    execCopyStmt fnEnv td env { st with sems := s } srcBuf srcX dstBuf dstX padBuf? =
      (execCopyStmt fnEnv td env st srcBuf srcX dstBuf dstX padBuf?).map fun st' => { st' with sems := s } := by
  unfold execCopyStmt; split; · rfl
  let stepFn : RuntimeState → Coord → Except EvalError RuntimeState := fun curSt c =>
    let envC := bindOutputCoords env dstX c
    do
      let (cSrc, st₁) ← evalIntExprList fnEnv td envC curSt srcX
      if !srcBuf.isNull && srcBuf.containsCoord cSrc then
        match st₁.heap.readBuf srcBuf cSrc with
        | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
        | none => .error .outOfBounds
      else
        match padBuf? with
        | some padBuf =>
          if !padBuf.isNull && padBuf.containsCoord c then
            match st₁.heap.readBuf padBuf c with
            | some v => match st₁.heap.writeBuf dstBuf c v with | some h' => .ok { st₁ with heap := h' } | none => .error .outOfBounds
            | none => .error .outOfBounds
          else .error .outOfBounds
        | none => .ok st₁
  change (Box.allCoords dstBuf.domain).foldlM stepFn { st with sems := s } =
    ((Box.allCoords dstBuf.domain).foldlM stepFn st).map fun st' => { st' with sems := s }
  have hStep : ∀ (st₀ : RuntimeState) (c : Coord),
      stepFn { st₀ with sems := s } c = (stepFn st₀ c).map fun st' => { st' with sems := s } := by
    intro st₀ c; dsimp only [stepFn, bind, Except.bind]
    rw [evalIntExprList_of_isPure fnEnv td td (bindOutputCoords env dstX c) { st₀ with sems := s } st₀ srcX hP]
    cases hEv : evalIntExprList fnEnv td (bindOutputCoords env dstX c) st₀ srcX with
    | error _ => rfl
    | ok pr =>
      have hPr2 : pr.2 = st₀ := by
        have := evalIntExprList_of_isPure fnEnv td td (bindOutputCoords env dstX c) st₀ st₀ srcX hP
        rw [hEv] at this; exact (Prod.mk.inj (Except.ok.inj this)).2
      rcases pr with ⟨sc, cur₁⟩; dsimp only at hPr2; subst cur₁
      simp only [Except.map]
      split
      · cases st₀.heap.readBuf srcBuf sc with
        | none => rfl
        | some v => dsimp only; cases st₀.heap.writeBuf dstBuf c v <;> rfl
      · cases padBuf? with
        | none => rfl
        | some padBuf =>
          dsimp only; split
          · cases st₀.heap.readBuf padBuf c with
            | none => rfl
            | some v => dsimp only; cases st₀.heap.writeBuf dstBuf c v <;> rfl
          · rfl
  suffices ∀ (cs : List Coord) (st₀ : RuntimeState),
      cs.foldlM stepFn { st₀ with sems := s } = (cs.foldlM stepFn st₀).map fun st' => { st' with sems := s } from
    this (Box.allCoords dstBuf.domain) st
  intro cs; induction cs with
  | nil => intro _; rfl
  | cons c rest ih =>
    intro st₀; simp only [List.foldlM_cons, bind, Except.bind, hStep st₀ c]
    cases h1 : stepFn st₀ c with
    | error _ => rfl
    | ok st₁ => exact ih st₁

/-! ### Section 3: Pure-Evaluation Transport Helpers & Single-Step / Multi-Step Lifting -/

section PureRelOk
variable {φ : AllocId → Option AllocId} {fnEnv : PureExprEnv} {td : TaskId → Bool} {e₁ e₂ : Env}

theorem evalIntExpr_rel_ok {st₁ st₁' : RuntimeState} {e : Expr} {x : Int}
    (hP : isPureExpr e = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalIntExpr fnEnv td e₁ st₁ e = .ok (x, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalIntExpr fnEnv td e₂ st₂ e = .ok (x, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalIntExpr_rel fnEnv td hP hV (stOpt := st₁) (stOrig := st₁); rw [hEv] at hR
    cases h2 : evalIntExpr fnEnv td e₂ st₁ e <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalIntExpr_rel fnEnv td hP hV (stOpt := st₁) (stOrig := st₂); rw [hEv] at hR
  cases h2 : evalIntExpr fnEnv td e₂ st₂ e <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalOptIntExpr_rel_ok {st₁ st₁' : RuntimeState} {oe : Option Expr} {defV x : Int}
    (hP : isPureOptExpr oe = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalOptIntExpr fnEnv td e₁ st₁ oe defV = .ok (x, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalOptIntExpr fnEnv td e₂ st₂ oe defV = .ok (x, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalOptIntExpr_rel fnEnv td defV hP hV (stOpt := st₁) (stOrig := st₁); rw [hEv] at hR
    cases h2 : evalOptIntExpr fnEnv td e₂ st₁ oe defV <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalOptIntExpr_rel fnEnv td defV hP hV (stOpt := st₁) (stOrig := st₂); rw [hEv] at hR
  cases h2 : evalOptIntExpr fnEnv td e₂ st₂ oe defV <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalIntervalExpr_rel_ok {st₁ st₁' : RuntimeState} {ivE : IntervalExpr} {iv : Interval}
    (hP : isPureIntervalExpr ivE = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalIntervalExpr fnEnv td e₁ st₁ ivE = .ok (iv, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalIntervalExpr fnEnv td e₂ st₂ ivE = .ok (iv, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalIntervalExpr_rel fnEnv td hP hV (stOpt := st₁) (stOrig := st₁); rw [hEv] at hR
    cases h2 : evalIntervalExpr fnEnv td e₂ st₁ ivE <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalIntervalExpr_rel fnEnv td hP hV (stOpt := st₁) (stOrig := st₂); rw [hEv] at hR
  cases h2 : evalIntervalExpr fnEnv td e₂ st₂ ivE <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalIntervalExprWithDefault_rel_ok {st₁ st₁' : RuntimeState} {ivE : IntervalExpr} {defIv iv : Interval}
    (hP : isPureIntervalExpr ivE = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalIntervalExprWithDefault fnEnv td e₁ st₁ ivE defIv = .ok (iv, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalIntervalExprWithDefault fnEnv td e₂ st₂ ivE defIv = .ok (iv, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalIntervalExprWithDefault_rel fnEnv td defIv hP hV (stOpt := st₁) (stOrig := st₁); rw [hEv] at hR
    cases h2 : evalIntervalExprWithDefault fnEnv td e₂ st₁ ivE defIv <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalIntervalExprWithDefault_rel fnEnv td defIv hP hV (stOpt := st₁) (stOrig := st₂); rw [hEv] at hR
  cases h2 : evalIntervalExprWithDefault fnEnv td e₂ st₂ ivE defIv <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalOptIntervalList_rel_ok {st₁ st₁' : RuntimeState} {bs : List IntervalExpr}
    {vals : List (Option Int × Option Int)} (hP : bs.all isPureIntervalExpr = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalOptIntervalList fnEnv td e₁ st₁ bs = .ok (vals, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalOptIntervalList fnEnv td e₂ st₂ bs = .ok (vals, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalOptIntervalList_rel fnEnv td hP hV (stOpt := st₁) (stOrig := st₁); rw [hEv] at hR
    cases h2 : evalOptIntervalList fnEnv td e₂ st₁ bs <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalOptIntervalList_rel fnEnv td hP hV (stOpt := st₁) (stOrig := st₂); rw [hEv] at hR
  cases h2 : evalOptIntervalList fnEnv td e₂ st₂ bs <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalOptIntExprList_rel_ok {st₁ st₁' : RuntimeState} {es : List (Option Expr)}
    {vals : List (Option Int)} (hP : isPureExprOptList es = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalOptIntExprList fnEnv td e₁ st₁ es = .ok (vals, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalOptIntExprList fnEnv td e₂ st₂ es = .ok (vals, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalOptIntExprList_rel fnEnv td es e₁ e₂ st₁ st₁ hP hV; rw [hEv] at hR
    cases h2 : evalOptIntExprList fnEnv td e₂ st₁ es <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalOptIntExprList_rel fnEnv td es e₁ e₂ st₁ st₂ hP hV; rw [hEv] at hR
  cases h2 : evalOptIntExprList fnEnv td e₂ st₂ es <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalIntExprList_rel_ok {st₁ st₁' : RuntimeState} {es : List Expr} {vals : List Int}
    (hP : isPureExprList es = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalIntExprList fnEnv td e₁ st₁ es = .ok (vals, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalIntExprList fnEnv td e₂ st₂ es = .ok (vals, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalIntExprList_rel fnEnv td es e₁ e₂ st₁ st₁ hP hV; rw [hEv] at hR
    cases h2 : evalIntExprList fnEnv td e₂ st₁ es <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalIntExprList_rel fnEnv td es e₁ e₂ st₁ st₂ hP hV; rw [hEv] at hR
  cases h2 : evalIntExprList fnEnv td e₂ st₂ es <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalDimExprs_rel_ok {st₁ st₁' : RuntimeState} {ds : List DimExpr} {defS defF : Int}
    {vals : List DimVal} (hP : ds.all isPureDimExpr = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalDimExprs fnEnv td e₁ st₁ ds defS defF = .ok (vals, st₁')) :
    st₁' = st₁ ∧ ∀ st₂, evalDimExprs fnEnv td e₂ st₂ ds defS defF = .ok (vals, st₂) := by
  have h1 : st₁' = st₁ := by
    have hR := evalDimExprs_rel fnEnv td defS defF hP hV (stOpt := st₁) (stOrig := st₁); rw [hEv] at hR
    cases h2 : evalDimExprs fnEnv td e₂ st₁ ds defS defF <;> rw [h2] at hR <;> [cases hR; exact hR.2.1]
  refine ⟨h1, fun st₂ => ?_⟩
  have hR := evalDimExprs_rel fnEnv td defS defF hP hV (stOpt := st₁) (stOrig := st₂); rw [hEv] at hR
  cases h2 : evalDimExprs fnEnv td e₂ st₂ ds defS defF <;> rw [h2] at hR <;> [cases hR; (rcases hR with ⟨rfl, _, rfl⟩; rfl)]

theorem evalExpr_rel_ok {st₁ st₁' : RuntimeState} {e : Expr} {rv₁ : RuntimeVal}
    (hP : isPureExpr e = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalExpr fnEnv td e₁ st₁ e = .ok (rv₁, st₁')) :
    st₁' = st₁ ∧ ∃ rv₂, ValRel φ rv₁ rv₂ ∧ ∀ st₂, evalExpr fnEnv td e₂ st₂ e = .ok (rv₂, st₂) := by
  have hR0 := evalExpr_rel fnEnv td e e₁ e₂ st₁ st₁ hP hV; rw [hEv] at hR0
  cases h2 : evalExpr fnEnv td e₂ st₁ e with
  | error _ => rw [h2] at hR0; cases hR0
  | ok pr₂ =>
    rcases pr₂ with ⟨rv₂, s2'⟩
    rw [h2] at hR0; rcases hR0 with ⟨hVR, hSt1Eq, hS2Eq⟩; subst s2'
    refine ⟨hSt1Eq, rv₂, hVR, fun st₂ => ?_⟩
    rw [evalExpr_of_isPure fnEnv td td e₂ st₂ st₁ e hP, h2]; rfl

theorem evalLetExprBindings_rel_ok {st₁ st₁' : RuntimeState} {lets : List (Var × Expr)} {e₁' : Env}
    (hP : isPureExprLets lets = true) (hV : EnvValRel φ e₁ e₂)
    (hEv : evalLetExprBindings fnEnv td e₁ st₁ lets = .ok (e₁', st₁')) :
    st₁' = st₁ ∧ ∃ e₂', EnvValRel φ e₁' e₂' ∧ ∀ st₂, evalLetExprBindings fnEnv td e₂ st₂ lets = .ok (e₂', st₂) := by
  have hR0 := evalLetExprBindings_rel fnEnv td lets e₁ e₂ st₁ st₁ hP hV; rw [hEv] at hR0
  cases h2 : evalLetExprBindings fnEnv td e₂ st₁ lets with
  | error _ => rw [h2] at hR0; cases hR0
  | ok pr₂ =>
    rcases pr₂ with ⟨e₂', s2'⟩
    rw [h2] at hR0; rcases hR0 with ⟨hVR, hSt1Eq, hS2Eq⟩; subst s2'
    refine ⟨hSt1Eq, e₂', hVR, fun st₂ => ?_⟩
    rw [evalLetExprBindings_of_isPure fnEnv td td e₂ st₂ st₁ lets hP, h2]; rfl

end PureRelOk

theorem evalSyncCheck_preserves_nonSems {fnEnv : PureExprEnv} {td : TaskId → Bool}
    {env : Env} {st st' : RuntimeState} {cond : Expr} {v : RuntimeVal}
    (hSync : isSyncCheckExpr cond = true) (hEv : evalExpr fnEnv td env st cond = .ok (v, st')) :
    st'.heap = st.heap ∧ st'.trace = st.trace ∧ st'.nextTraceToken = st.nextTraceToken := by
  have hValRefl : EnvValRel (fun id => some id) env env := fun w => by
    cases env w with
    | none => trivial
    | some rv =>
      cases rv with
      | int _ | task _ => rfl
      | ptr p => cases p with | none => trivial | some bp => refine ⟨rfl, ?_⟩; cases bp.backing <;> simp [BackingRel]
      | buf b => refine ⟨rfl, rfl, rfl, ?_⟩; cases b.backing <;> simp [BackingRel]
  unfold isSyncCheckExpr at hSync; simp only [Bool.or_eq_true] at hSync
  rcases hSync with hPure | hSem
  · have := evalExpr_of_isPure fnEnv td td env st st cond hPure
    rw [hEv] at this; have hEq := (Prod.mk.inj (Except.ok.inj this)).2; rw [← hEq]; exact ⟨rfl, rfl, rfl⟩
  · cases cond with
    | intrinsic fn args =>
      simp only [Bool.and_eq_true] at hSem
      cases fn with
      | semaphoreInit =>
        rcases args with _ | ⟨_ | semE, _ | ⟨cntE?, _ | _⟩⟩ <;> try (simp [evalExpr] at hEv; done)
        simp only [isPureExprOptList, Bool.and_eq_true] at hSem
        simp only [evalExpr, bind, Except.bind] at hEv
        cases h1 : evalExpr fnEnv td env st semE with
        | error _ => rw [h1] at hEv; cases hEv
        | ok pr1 =>
          rcases pr1 with ⟨sv1, s1⟩; rw [h1] at hEv; dsimp only at hEv
          have hs1 : s1 = st := (evalExpr_rel_ok hSem.2.1 hValRefl h1).1; subst s1
          cases sv1 with
          | ptr op1 =>
            cases op1 with
            | none => cases hEv
            | some bp1 =>
              dsimp only at hEv
              cases cntE? with
              | none => simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨_, rfl⟩; exact ⟨rfl, rfl, rfl⟩
              | some ce =>
                dsimp only at hEv
                simp only [isPureExprOptList, Bool.and_true] at hSem
                cases hCe : evalExpr fnEnv td env st ce with
                | error _ => rw [hCe] at hEv; cases hEv
                | ok pr2 =>
                  rcases pr2 with ⟨cv, s2'⟩; rw [hCe] at hEv; dsimp only at hEv
                  have hs2 : s2' = st := (evalExpr_rel_ok hSem.2.2 hValRefl hCe).1; subst s2'
                  cases cv <;> simp at hEv; rcases hEv with ⟨_, rfl⟩; exact ⟨rfl, rfl, rfl⟩
          | _ => cases hEv
      | semaphoreSignal =>
        simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨⟨ps, s1⟩, hPs, hEq⟩; rcases hEq with ⟨_, rfl⟩
        have hs1 := (evalSemPairs_rel fnEnv td (st₂ := st) .semaphoreSignal args hSem.2 hValRefl ps s1 hPs).1; subst s1; exact ⟨rfl, rfl, rfl⟩
      | semaphoreWait =>
        simp only [evalExpr] at hEv; peel_monad at hEv; rcases hEv with ⟨⟨ps, s1⟩, hPs, hR⟩
        have hs1 := (evalSemPairs_rel fnEnv td (st₂ := st) .semaphoreWait args hSem.2 hValRefl ps s1 hPs).1; subst s1
        split at hR
        · simp at hR; rcases hR with ⟨_, rfl⟩; exact ⟨rfl, rfl, rfl⟩
        · cases hR
      | _ => simp [isSemIntrinsic] at hSem
    | _ => simp at hSem

/-- One-step lifting of a non-failing `ConcStep rtEnv` to `NoFailStep opEnv`. -/
private theorem concStep_to_noFailStep {spec : PipelineSpec} {opEnv : OpEnv} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} {φ : AllocId → Option AllocId}
    {csRt csRt' csSpec : ConcState}
    (hInv : ConcMachineInv spec csRt) (hNoErr : ∀ t ∈ csRt.tasks, ¬ t.isNonZeroError)
    (hNoErr' : ∀ t ∈ csRt'.tasks, ¬ t.isNonZeroError)
    (hCore : SpecConcRelCore n₀ φ csRt csSpec)
    (hStep : ConcStep rtEnv csRt csRt') :
    ∃ (tid : TaskId) (isPar : Bool) (φ' : AllocId → Option AllocId) (csSpec' : ConcState),
      (∀ i j, φ i = some j → φ' i = some j) ∧
      SpecConcRelCore n₀ φ' csRt' csSpec' ∧
      ∀ (φEnd : AllocId → Option AllocId),
        (∀ i j, φ' i = some j → φEnd i = some j) →
        (∀ i1 j1 i2, φEnd i1 = some i2 → φEnd j1 = some i2 → i1 = j1) →
        ∀ semsSpec, SemsRel φEnd csRt.shared.sems semsSpec →
          ∃ semsSpec', SemsRel φEnd csRt'.shared.sems semsSpec' ∧
            NoFailStep opEnv tid isPar
              { csSpec with shared := { csSpec.shared with sems := semsSpec } }
              { csSpec' with shared := { csSpec'.shared with sems := semsSpec' } } := by
  have hH := hCore.heap_rel
  obtain ⟨hTD, hAD, hFC⟩ := list_forall₂_isTaskDone hCore.tasks_rel
  have hFn : rtEnv.exprFns = opEnv.exprFns := hRef.exprFns_eq
  have hNoUnw : ∀ {tid : TaskId} {c k}, csRt.tasks[tid.id]? = some (.unwindFail c k) → False := fun hAt =>
    hNoErr _ (List.mem_of_getElem? hAt) (hInv.unwind_nz _ (List.mem_of_getElem? hAt) _ _ rfl)
  have hNoNewUnw : ∀ {tid : TaskId} {c k}, csRt'.tasks[tid.id]? = some (.unwindFail c k) → False := fun hAt =>
    have hInv' := concStep_preserves_machineInv hInv hStep
    hNoErr' _ (List.mem_of_getElem? hAt) (hInv'.unwind_nz _ (List.mem_of_getElem? hAt) _ _ rfl)
  have hNoNewUnwSet : ∀ {tid : TaskId} {c k sh},
      tid.id < csRt.tasks.length → csRt' = { csRt.setTask tid (.unwindFail c k) with shared := sh } → False := by
    intro tid c k sh hLen hEq
    exact hNoNewUnw (tid := tid) (c := c) (k := k) (by rw [hEq]; simp [ConcState.setTask, List.getElem?_set_self hLen])
  cases hStep with
  | @ret_done tid hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | returnOk hk =>
      cases hk
      exact ⟨tid, false, φ, csSpec.setTask tid (.done 0), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id .done⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_done hAt2⟩⟩
  | @ret_seq_nil tid _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | returnOk hk => cases hk with | cons hf hkr => cases hf with | seq _ _ =>
      exact ⟨tid, false, φ, csSpec.setTask tid (.returnOk _), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.returnOk hkr)⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_seq_nil hAt2⟩⟩
  | @ret_seq_cons tid s rest _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | returnOk hk => cases hk with | cons hf hkr => cases hf with | seq he hFS =>
      obtain ⟨bd, hBds, hGeB⟩ := hFS
      simp only [stmtListFreeVarsBound, Bool.and_eq_true] at hBds
      exact ⟨tid, false, φ, csSpec.setTask tid (.running s _ (.seq rest _ :: _)), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.running he ⟨bd, hBds.1, hGeB⟩ (.cons (.seq he ⟨bd, hBds.2, hGeB⟩) hkr))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_seq_cons hAt2⟩⟩
  | @ret_restoreEnv tid _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | returnOk hk => cases hk with | cons hf hkr => cases hf with | restoreEnv _ =>
      exact ⟨tid, false, φ, csSpec.setTask tid (.returnOk _), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.returnOk hkr)⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_restoreEnv hAt2⟩⟩
  | @ret_freeOnExit tid _ _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | returnOk hk => cases hk with | cons hf hkr => cases hf with | freeOnExit hφ hGe _ =>
      exact ⟨tid, false, φ, (csSpec.setTask tid (.returnOk _)).freeOnShared _, fun _ _ h => h,
        ⟨heapRel_freeIfAlive_sync hH hφ hGe, hCore.trace_eq, hCore.token_eq,
         (list_forall₂_set hCore.tasks_rel tid.id (.returnOk hkr)).imp fun _ _ ht => taskRel_of_free hGe ht⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_freeOnExit hAt2⟩⟩
  | @ret_loopNext_nil tid _ _ _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | returnOk hk => cases hk with | cons hf hkr => cases hf with | loopNext _ _ =>
      exact ⟨tid, false, φ, csSpec.setTask tid (.returnOk _), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.returnOk hkr)⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_loopNext_nil hAt2⟩⟩
  | @ret_loopNext_cons tid sym i rest body _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | returnOk hk => cases hk with | cons hf hkr => cases hf with | @loopNext _ _ _ _ env2 he hFL =>
      obtain ⟨bd, hFB, hGeB⟩ := hFL
      have he' := envRel_set_true he sym (r₁ := .int i) (r₂ := .int i) rfl
        (fun _ h => by cases h) (fun _ _ h => by simp [ValHasAllocId] at h)
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.int i)) (.loopNext sym rest body env2 :: _)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
          (.running he' ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.int i)⟩ (.cons (.loopNext he ⟨bd, hFB, hGeB⟩) hkr))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_loopNext_cons hAt2⟩⟩
  | @ret_joinLoop tid children _ k hAt hAll =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hFc0 : csRt.firstFailureCode children = 0 := by
      by_contra hNe
      have hLen : tid.id < csRt.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
      exact hNoNewUnw (tid := tid) (c := csRt.firstFailureCode children) (k := k)
        (by simp [ConcState.setTask, List.getElem?_set_self hLen, hNe])
    cases hr with | returnOk hk => cases hk with | cons hf hkr => cases hf with | joinLoop _ =>
      refine ⟨tid, false, φ, csSpec.setTask tid (.returnOk _), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, ?_⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .ret_joinLoop hAt2 (hAD ▸ hAll) (hFC ▸ hFc0)⟩⟩
      simpa [hFc0, ConcState.setTask] using list_forall₂_set hCore.tasks_rel tid.id (.returnOk hkr)
  | ret_joinAsync hAt _ =>
    have hw := hInv.wf _ (List.mem_of_getElem? hAt); simp [TaskStatus.syncFreeWellFormed, KontFrame.syncFreeWellFormed] at hw
  | fail_done hAt | fail_skip_seq hAt | fail_skip_restoreEnv hAt | fail_skip_loopNext hAt
  | fail_freeOnExit hAt | fail_joinLoop hAt _ | fail_joinAsync hAt _ => exact False.elim (hNoUnw hAt)
  | step_call_fail hAt _ _ _ _ _ _ | step_allocate_fail hAt _ _ _
  | step_makeBuffer_fail hAt _ _ _ _ _ | step_check_fail hAt _ _ =>
    exact False.elim (hNoNewUnwSet (List.getElem?_eq_some_iff.mp hAt).1 rfl)
  | step_async hAt =>
    have hw := hInv.wf _ (List.mem_of_getElem? hAt); simp [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed] at hw
  | @step_nop tid _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | running _ _ hk =>
      exact ⟨tid, false, φ, csSpec.setTask tid (.returnOk _), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.returnOk hk)⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_nop hAt2⟩⟩
  | @step_block tid stmts _ _ hAt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | running he hF hk =>
      exact ⟨tid, false, φ, csSpec.setTask tid (.returnOk (.seq stmts _ :: _)), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.returnOk (.cons (.seq he hF) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_block hAt2⟩⟩
  | @step_call_ok tid env k opId inSyms outSyms scalarExprs attrs inBufs outBufs scalars sh₁ cb h' hAt hIn hOut hSc hOp hCb =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    obtain ⟨f, hfMem, se, hfKind⟩ := (hInv.calls _ (List.mem_of_getElem? hAt)).1
    obtain ⟨opSpec, cb', hOpSpec, hCb', hMatch, _, _⟩ := hRef.ops_refine f hfMem opId se attrs hfKind
    rw [hOp, Option.some.injEq] at hCb'; subst cb'
    cases hr with | running he _ hk =>
      have hInR := envRel_lookupBuffers he inSyms; rw [hIn] at hInR
      cases hIn2 : lookupBuffers _ inSyms with | error _ => rw [hIn2] at hInR; cases hInR | ok inBufs2 =>
      rw [hIn2] at hInR
      have hOutR := envRel_lookupBuffers he outSyms; rw [hOut] at hOutR
      cases hOut2 : lookupBuffers _ outSyms with | error _ => rw [hOut2] at hOutR; cases hOutR | ok outBufs2 =>
      rw [hOut2] at hOutR
      obtain ⟨rfl, hSc2All⟩ := evalIntExprList_rel_ok hw.1 he.val_rel (hFn ▸ hSc)
      have hOutInitLive : ∀ ob ∈ outBufs, ∀ id a, ob.backing = .alloc id → id.id < n₀ → csRt.shared.heap.get? id = some a → a.alive = true := by
        intro ob hob id a hBk hLt hG; obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hob
        exact (hOutR.2 j _ _ (List.getElem?_eq_getElem hj) (List.getElem?_eq_getElem (hOutR.1 ▸ hj))).2.2.2 id a hBk hLt hG
      obtain ⟨hSpec', hCbSpec, hH', hMetaRt, _⟩ := cbSpec_step_of_rel hH hMatch hCb hInR.1
        (fun i b1 b2 h1 h2 => let r := hInR.2 i b1 b2 h1 h2; ⟨r.1, r.2.1⟩) hOutR.1
        (fun j b1 b2 h1 h2 => (hOutR.2 j b1 b2 h1 h2).1) hOutInitLive
        (fun id hid => let ⟨h1, h2, _⟩ := hH.init_fixed id hid; ⟨h1, h2⟩)
        hH.dom_lt hH.inj hH.mask_fresh
        (fun i1 i2 a1 a2 hφ g1 g2 => let ⟨hc, hcs⟩ := hH.alloc_rel i1 i2 a1 a2 hφ g1 g2; ⟨hc, fun hal k hk _ => hcs hal k hk⟩)
      exact ⟨tid, false, φ, { csSpec.setTask tid (.returnOk _) with shared := { csSpec.shared with heap := hSpec' } },
        fun _ _ h => h,
        ⟨hH', hCore.trace_eq, hCore.token_eq,
         (list_forall₂_set hCore.tasks_rel tid.id (.returnOk hk)).imp fun _ _ ht =>
           taskRel_of_step hH.n0_le_opt (phiExt_refl csRt.shared.heap csSpec.shared.heap φ) hMetaRt ht⟩,
        fun _ _ _ sS hS => ⟨sS, hS,
          NoFailStep.step_call_ok (cs := { csSpec with shared := { csSpec.shared with sems := sS } })
            (sh₁ := { csSpec.shared with sems := sS })
            hAt2 hIn2 hOut2 (hTD ▸ hSc2All { csSpec.shared with sems := sS }) hOpSpec hCbSpec⟩⟩
  | @step_copy tid env k copyOp src dst srcX dstX pad? srcBuf dstBuf padBuf? sh' hAt hSrc hDst hPad hCopy =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he _ hk =>
      have hSrcR := envRel_lookupBuf he src; rw [hSrc] at hSrcR
      cases hSrc2 : env2.lookupBuf src with | none => rw [hSrc2] at hSrcR; cases hSrcR | some srcBuf2 =>
      rw [hSrc2] at hSrcR
      have hDstR := envRel_lookupBuf he dst; rw [hDst] at hDstR
      cases hDst2 : env2.lookupBuf dst with | none => rw [hDst2] at hDstR; cases hDstR | some dstBuf2 =>
      rw [hDst2] at hDstR
      obtain ⟨padBuf2?, hPad2, hPadR⟩ : ∃ padBuf2?,
          (match (generalizing := false) pad? with | none => padBuf2? = none | some pv => ∃ pb, env2.lookupBuf pv = some pb ∧ padBuf2? = some pb) ∧
          (match (generalizing := false) padBuf?, padBuf2? with | none, none => True | some p1, some p2 => BufRel φ p1 p2 ∧ BufMaskOk (fun _ _ => True) csRt.shared.heap p1 | _, _ => False) := by
        cases pad? with
        | none => subst hPad; exact ⟨none, rfl, trivial⟩
        | some pv =>
          obtain ⟨pb1, hPb1, rfl⟩ := hPad; have hPr := envRel_lookupBuf he pv; rw [hPb1] at hPr
          cases hPb2 : env2.lookupBuf pv with | none => rw [hPb2] at hPr; cases hPr | some pb2 =>
          rw [hPb2] at hPr; exact ⟨some pb2, ⟨pb2, hPb2, rfl⟩, ⟨hPr.1, hPr.2.1⟩⟩
      have hStRel : StateRel n₀ φ (fun _ _ => True) csRt.shared { csSpec.shared with sems := csRt.shared.sems } :=
        ⟨hH, rfl, hCore.trace_eq, hCore.token_eq⟩
      have hCR := execCopyStmt_rel opEnv.exprFns csRt.isTaskDone (stOpt := csRt.shared)
        (stOrig := { csSpec.shared with sems := csRt.shared.sems }) (dstX := dstX)
        hw.1 hStRel he hSrcR.1 hSrcR.2.1 hDstR.1 hPadR
      rw [hFn] at hCopy; rw [hCopy] at hCR
      cases hCopy2 : execCopyStmt opEnv.exprFns csRt.isTaskDone env2 { csSpec.shared with sems := csRt.shared.sems } srcBuf2 srcX dstBuf2 dstX padBuf2? with
      | error _ => rw [hCopy2] at hCR; cases hCR
      | ok sh2' =>
        rw [hCopy2] at hCR; rcases hCR with ⟨hStRel', hMetaRt, _⟩
        have hSemsEq : sh'.sems = csRt.shared.sems := by
          have h1 := execCopyStmt_with_sems (fnEnv := opEnv.exprFns) (td := csRt.isTaskDone)
            (env := env) (st := csRt.shared) (srcBuf := srcBuf) (dstBuf := dstBuf)
            (dstX := dstX) (padBuf? := padBuf?) hw.1 csRt.shared.sems
          rw [show { csRt.shared with sems := csRt.shared.sems } = csRt.shared from rfl, hCopy] at h1
          simp only [Except.map, Except.ok.injEq] at h1; simpa using congrArg RuntimeState.sems h1
        refine ⟨tid, false, φ, { csSpec.setTask tid (.returnOk k2) with shared := sh2' }, fun _ _ h => h,
          ⟨hStRel'.1, hStRel'.2.2.1, hStRel'.2.2.2,
           (list_forall₂_set hCore.tasks_rel tid.id (.returnOk hk)).imp fun _ _ ht =>
             taskRel_of_step hH.n0_le_opt (phiExt_refl csRt.shared.heap csSpec.shared.heap φ) hMetaRt ht⟩,
          fun _ _ _ sS hS => ⟨sS, hSemsEq.symm ▸ hS, ?_⟩⟩
        have hCopy2S : execCopyStmt opEnv.exprFns csSpec.isTaskDone env2 { csSpec.shared with sems := sS } srcBuf2 srcX dstBuf2 dstX padBuf2? =
            .ok { sh2' with sems := sS } := by
          rw [← hTD]
          have h1 := execCopyStmt_with_sems (fnEnv := opEnv.exprFns) (td := csRt.isTaskDone)
            (env := env2) (st := { csSpec.shared with sems := csRt.shared.sems })
            (srcBuf := srcBuf2) (dstBuf := dstBuf2) (dstX := dstX) (padBuf? := padBuf2?) hw.1 sS
          simp only at h1; rw [h1, hCopy2]; rfl
        exact .step_copy hAt2 hSrc2 hDst2 hPad2 hCopy2S
  | @step_let tid env env₁ k lets body isCl isCo maxS sh₁ hAt hLets =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | running he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF
      simp only [stmtFreeVarsBound] at hFB
      obtain ⟨rfl, e₂', hV', hL2All⟩ := evalLetExprBindings_rel_ok hw.1.1 he.val_rel (hFn ▸ hLets)
      have he1 : EnvRel n₀ φ (fun _ _ => True) [] csRt.shared.heap env₁ e₂' :=
        ⟨hV', fun _ _ _ _ _ _ _ _ _ => trivial, fun _ _ _ _ _ _ _ => trivial,
         evalLetExprBindings_preserves_envCoordMapInRange _ _ lets env csRt.shared env₁ csRt.shared he.range_ok (hFn ▸ hLets),
         evalLetExprBindings_initLive hw.1.1 he.init_live (hFn ▸ hLets)⟩
      have heApp : EnvRel n₀ φ (fun _ _ => True) [] csRt.shared.heap (applyLetEnv lets env₁ isCl) (applyLetEnv lets e₂' isCl) := by
        unfold applyLetEnv; split; exact envRel_restrict_true he1 _; exact he1
      have hFBApp : FreeScoped n₀ (applyLetEnv lets env₁ isCl) body := by
        cases isCl with
        | true => exact ⟨[], by simpa using hFB, fun _ h => by cases h⟩
        | false =>
          refine ⟨bd.filter (fun v => !(lets.any fun p => p.1 == v)), by simpa using hFB, fun v hv b id hLk hBk => ?_⟩
          simp only [List.mem_filter, Bool.not_eq_true'] at hv
          have hEqV := evalLetExprBindings_lookup_other hLets v hv.2
          exact hGeB v hv.1 b id (by simpa [applyLetEnv, Env.lookupBuf, hEqV] using hLk) hBk
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (applyLetEnv lets e₂' isCl) (.restoreEnv _ :: _)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.running heApp hFBApp (.cons (.restoreEnv he) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_let hAt2 (hTD ▸ hL2All _)⟩⟩
  | @step_loop_serial tid env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃ hAt hMw hBnd hStp hIt _ =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | running he hF hk =>
      obtain ⟨rfl, hMw2⟩ := evalIntExpr_rel_ok hw.1.1.1.1 he.val_rel (hFn ▸ hMw)
      obtain ⟨rfl, hB2⟩ := evalIntervalExpr_rel_ok hw.1.1.1.2 he.val_rel (hFn ▸ hBnd)
      obtain ⟨rfl, hS2⟩ := evalOptIntExpr_rel_ok hw.1.1.2 he.val_rel (hFn ▸ hStp)
      exact ⟨tid, false, φ, csSpec.setTask tid (.returnOk (.loopNext sym iters body _ :: _)), fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.returnOk (.cons (.loopNext he hF) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_loop_serial hAt2 (hTD ▸ hMw2 _) (hTD ▸ hB2 _) (hTD ▸ hS2 _) hIt⟩⟩
  | @step_loop_parallel tid env k sym mwE bounds stepE? body mw step iv iters sh₁ sh₂ sh₃ hAt hMw hBnd hStp hIt hMwGt hItGt =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF
      simp only [stmtFreeVarsBound] at hFB
      obtain ⟨rfl, hMw2⟩ := evalIntExpr_rel_ok hw.1.1.1.1 he.val_rel (hFn ▸ hMw)
      obtain ⟨rfl, hB2⟩ := evalIntervalExpr_rel_ok hw.1.1.1.2 he.val_rel (hFn ▸ hBnd)
      obtain ⟨rfl, hS2⟩ := evalOptIntExpr_rel_ok hw.1.1.2 he.val_rel (hFn ▸ hStp)
      have hInitW : (initWorkerTask env body (some sym)).1 = (initWorkerTask env2 body (some sym)).1 ∧
          EnvRel n₀ φ (fun _ _ => True) [] csRt.shared.heap (initWorkerTask env body (some sym)).2 (initWorkerTask env2 body (some sym)).2 ∧
          ∀ i : Int, FreeScoped n₀ ((initWorkerTask env body (some sym)).2.set sym (.int i)) (initWorkerTask env body (some sym)).1 := by
        unfold initWorkerTask; cases body with
        | letStmt lets inner isCl _ _ =>
          cases isCl with
          | false => exact ⟨rfl, he, fun i => ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.int i)⟩⟩
          | true => exact ⟨rfl, envRel_restrict_true he _, fun _ => ⟨[], by simpa [stmtFreeVarsBound] using hFB, fun _ h => by cases h⟩⟩
        | _ => exact ⟨rfl, he, fun i => ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.int i)⟩⟩
      have hWorkersRel : List.Forall₂ (TaskRel n₀ φ csRt.shared.heap)
          (iters.map fun i => TaskStatus.running (initWorkerTask env body (some sym)).1 ((initWorkerTask env body (some sym)).2.set sym (.int i)) [])
          (iters.map fun i => TaskStatus.running (initWorkerTask env2 body (some sym)).1 ((initWorkerTask env2 body (some sym)).2.set sym (.int i)) []) := by
        have hW2 := hInitW.2.2; rw [hInitW.1] at hW2 ⊢
        exact list_forall₂_map _ _ (fun i =>
          .running (envRel_set_true hInitW.2.1 sym (r₁ := .int i) (r₂ := .int i) rfl
            (fun _ h => by cases h) (fun _ _ h => by simp [ValHasAllocId] at h)) (hW2 i) .nil) iters
      refine ⟨tid, true, φ, spawnParallelLoop csSpec csSpec.shared tid env2 k2 sym body iters, fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, ?_⟩,
        fun _ _ _ sS hS => ⟨sS, hS, ?_⟩⟩
      · unfold spawnParallelLoop ConcState.spawnTasks ConcState.setTask
        simp only [hCore.tasks_rel.length_eq, List.length_map]
        exact list_forall₂_set (list_forall₂_append hCore.tasks_rel hWorkersRel) tid.id (.returnOk (.cons (.joinLoop he) hk))
      · have hStep2 := NoFailStep.step_loop_parallel (opEnv := opEnv)
          (cs := { csSpec with shared := { csSpec.shared with sems := sS } })
          hAt2 (hTD ▸ hMw2 _) (hTD ▸ hB2 _) (hTD ▸ hS2 _) hIt hMwGt hItGt
        simpa [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] using hStep2
  | @step_allocate_ok tid env k sym storage esE dimExprs body elemSize rawDims id1 buf1 hAlloc1 sh₁ sh₂ hAt hEs hDs hGe hExt hAl1 =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF
      simp only [stmtFreeVarsBound] at hFB
      obtain ⟨rfl, hEs2⟩ := evalIntExpr_rel_ok hw.1.1.1 he.val_rel (hFn ▸ hEs)
      obtain ⟨rfl, hDs2⟩ := evalDimExprs_rel_ok hw.1.1.2 he.val_rel (hFn ▸ hDs)
      have hSync := heapRel_alloc_sync hH (dropTrailingBroadcasts rawDims) elemSize storage
      set r2 := csSpec.shared.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage
      obtain ⟨hH', hExtφ, hMeta1, _, hBufRel, _⟩ := hSync
      rw [hAl1] at hH' hExtφ hMeta1 hBufRel
      have hRng1 : BufCoordMapInRange buf1 := by
        have := bufCoordMapInRange_alloc csRt.shared.heap (dropTrailingBroadcasts rawDims) elemSize storage
        rw [hAl1] at this; exact this
      have hId1Ge : n₀ ≤ id1.id := by
        have hIdEq : id1 = ⟨csRt.shared.heap.allocs.length⟩ := (Prod.mk.inj hAl1).1.symm
        rw [hIdEq]; exact hH.n0_le_opt
      have hBuf1Bk : buf1.backing = .alloc id1 := by
        have hIdEq : id1 = ⟨csRt.shared.heap.allocs.length⟩ := (Prod.mk.inj hAl1).1.symm
        have hBufEq : buf1 = (csRt.shared.heap.alloc (dropTrailingBroadcasts rawDims) elemSize storage).2.1 :=
          (Prod.mk.inj (Prod.mk.inj hAl1).2).1.symm
        rw [hBufEq, hIdEq]; rfl
      have hInit1 : ∀ id a, ValHasAllocId id (.buf buf1) → id.id < n₀ → hAlloc1.get? id = some a → a.alive = true := by
        intro id _ hVal hLt _; simp only [ValHasAllocId] at hVal
        rw [hBuf1Bk, BufBacking.alloc.injEq] at hVal; subst hVal; omega
      have hFBBody : FreeScoped n₀ (env.set sym (.buf buf1)) body := by
        cases storage with
        | heap =>
          refine ⟨sym :: bd, by simpa using hFB, fun v hv b id hLk hBk => ?_⟩
          by_cases hEq : v = sym
          · subst hEq; simp only [Env.lookupBuf, Env.set, beq_self_eq_true, ↓reduceIte, RuntimeVal.asBuf?] at hLk
            cases hLk; rw [hBuf1Bk, BufBacking.alloc.injEq] at hBk; subst hBk; exact hId1Ge
          · rcases List.mem_cons.mp hv with rfl | hTl
            · exact absurd rfl hEq
            · exact hGeB v hTl b id (by simpa [Env.lookupBuf, Env.set, hEq] using hLk) hBk
        | automatic | stack =>
          exact ⟨bd.filter (· != sym), by simpa using hFB, boundGe_filter_ne hGeB sym (.buf buf1)⟩
      have he' := envRel_of_step hH.n0_le_opt (fun _ _ _ => trivial) hExtφ hMeta1 he
      have heSet := envRel_set_true he' sym (r₁ := .buf buf1) (r₂ := .buf r2.2.1) hBufRel
        (fun _ h => by cases h; exact hRng1) hInit1
      have hPhiId : (fun id => if id == id1 then some r2.1 else φ id) id1 = some r2.1 := by simp
      refine ⟨tid, false, fun id => if id == id1 then some r2.1 else φ id,
        { csSpec.setTask tid (.running body (env2.set sym (.buf r2.2.1)) (.freeOnExit r2.1 env2 :: k2)) with shared := { csSpec.shared with heap := r2.2.2 } },
        hExtφ.1,
        ⟨hH', hCore.trace_eq, hCore.token_eq,
         (list_forall₂_set (hCore.tasks_rel.imp fun _ _ ht => taskRel_of_step hH.n0_le_opt hExtφ hMeta1 ht) tid.id
           (.running heSet hFBBody (.cons (.freeOnExit hPhiId hId1Ge he') (hk.imp fun _ _ hf => by
             cases hf with
             | seq he0 hFS0 => exact .seq (envRel_of_step hH.n0_le_opt (fun _ _ _ => trivial) hExtφ hMeta1 he0) hFS0
             | restoreEnv he0 => exact .restoreEnv (envRel_of_step hH.n0_le_opt (fun _ _ _ => trivial) hExtφ hMeta1 he0)
             | freeOnExit hφ0 hG0 he0 => exact .freeOnExit (hExtφ.1 _ _ hφ0) hG0 (envRel_of_step hH.n0_le_opt (fun _ _ _ => trivial) hExtφ hMeta1 he0)
             | loopNext he0 hFL0 => exact .loopNext (envRel_of_step hH.n0_le_opt (fun _ _ _ => trivial) hExtφ hMeta1 he0) hFL0
             | joinLoop he0 => exact .joinLoop (envRel_of_step hH.n0_le_opt (fun _ _ _ => trivial) hExtφ hMeta1 he0)))))⟩,
        fun _ _ _ sS hS => ⟨sS, hS,
          NoFailStep.step_allocate_ok (cs := { csSpec with shared := { csSpec.shared with sems := sS } })
            hAt2 (hTD ▸ hEs2 _) (hTD ▸ hDs2 _) hGe hExt rfl⟩⟩
  | @step_makeBuffer_ok tid env k sym baseE? esE? dimExprs body elemSize baseVal? rawDims buf1 sh₁ sh₂ sh₃ hAt hEs hBase hDs hBld hVal =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF
      simp only [stmtFreeVarsBound] at hFB
      obtain ⟨rfl, hEs2⟩ := evalOptIntExpr_rel_ok hw.1.1.1.2 he.val_rel (hFn ▸ hEs)
      obtain ⟨hSh2Eq, baseVal2?, hBase2All, hBaseRel, hBaseInit⟩ : sh₂ = csRt.shared ∧ ∃ baseVal2?,
          (∀ st₂, match (generalizing := false) baseE? with
            | none => baseVal2? = none ∧ st₂ = st₂
            | some be => ∃ bv, evalExpr opEnv.exprFns csRt.isTaskDone env2 st₂ be = .ok (bv, st₂) ∧ baseVal2? = some bv) ∧
          (match (generalizing := false) baseVal?, baseVal2? with | none, none => True | some v1, some v2 => ValRel φ v1 v2 | _, _ => False) ∧
          (∀ v1, baseVal? = some v1 → ∀ id a, ValHasAllocId id v1 → id.id < n₀ → csRt.shared.heap.get? id = some a → a.alive = true) := by
        cases baseE? with
        | none => rcases hBase with ⟨hBNone, hS2⟩; subst hBNone; exact ⟨hS2, none, fun _ => ⟨rfl, rfl⟩, trivial, fun _ h => by cases h⟩
        | some be =>
          obtain ⟨bv1, hEv1, hBSome⟩ := hBase; subst hBSome
          obtain ⟨hS2, bv2, hVR, hEv2⟩ := evalExpr_rel_ok hw.1.1.1.1 he.val_rel (hFn ▸ hEv1)
          exact ⟨hS2, some bv2, fun st₂ => ⟨bv2, hEv2 st₂, rfl⟩, hVR, fun _ h => by cases h; exact evalExpr_initLive hw.1.1.1.1 he.init_live (hFn ▸ hEv1)⟩
      subst hSh2Eq
      obtain ⟨rfl, hDs2⟩ := evalDimExprs_rel_ok hw.1.1.2 he.val_rel (hFn ▸ hDs)
      have hBR := buildMakeBufferVal_rel elemSize rawDims hBaseRel; rw [hBld] at hBR
      cases hBld2 : buildMakeBufferVal baseVal2? elemSize rawDims with
      | error _ => rw [hBld2] at hBR; cases hBR
      | ok buf2 =>
        rw [hBld2] at hBR
        have hVal2 : buf2.validate = true := by unfold BufferVal.validate at hVal ⊢; rwa [← hBR.1, ← hBR.2.1]
        have hBufInit : ∀ id a, ValHasAllocId id (.buf buf1) → id.id < n₀ → csRt.shared.heap.get? id = some a → a.alive = true := by
          intro id a hHas hLt hG; simp only [ValHasAllocId] at hHas
          unfold buildMakeBufferVal at hBld
          cases baseVal? with
          | none => simp [Except.ok.injEq] at hBld; subst hBld; cases hHas
          | some bv1 =>
            cases bv1 with
            | int n => by_cases hn : n = 0 <;> simp [hn] at hBld; subst hBld; cases hHas
            | ptr p =>
              cases p with
              | none => simp at hBld; subst hBld; cases hHas
              | some bp => simp at hBld; subst hBld; exact hBaseInit (.ptr (some bp)) rfl id a hHas hLt hG
            | buf _ | task _ => simp at hBld
        have heSet := envRel_set_true he sym (r₁ := .buf buf1) (r₂ := .buf buf2) hBR
          (fun _ h => by cases h; exact bufCoordMapInRange_makeBuffer hBld) hBufInit
        exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.buf buf2)) (.restoreEnv env2 :: k2)),
          fun _ _ h => h,
          ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
            (.running heSet ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.buf buf1)⟩ (.cons (.restoreEnv he) hk))⟩,
          fun _ _ _ sS hS => ⟨sS, hS,
            NoFailStep.step_makeBuffer_ok (cs := { csSpec with shared := { csSpec.shared with sems := sS } })
              hAt2 (hTD ▸ hEs2 { csSpec.shared with sems := sS })
              (by
                have hTD' : ({ csSpec with shared := { csSpec.shared with sems := sS } } : ConcState).isTaskDone = csRt.isTaskDone := hTD.symm
                rw [hTD']; exact hBase2All { csSpec.shared with sems := sS })
              (hTD ▸ hDs2 { csSpec.shared with sems := sS }) hBld2 hVal2⟩⟩
  | @step_cloneBuffer tid env k sym src body srcBuf hAt hLk =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF; simp only [stmtFreeVarsBound] at hFB
      have hR := envRel_lookupBuf he src; rw [hLk] at hR
      cases hLk2 : env2.lookupBuf src with | none => rw [hLk2] at hR; cases hR | some srcBuf2 =>
      rw [hLk2] at hR
      have heSet := envRel_set_true he sym (r₁ := .buf srcBuf.clone) (r₂ := .buf srcBuf2.clone) (bufRel_clone hR.1)
        (fun _ h => by cases h; exact hR.2.2.1) hR.2.2.2
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.buf srcBuf2.clone)) (.restoreEnv env2 :: k2)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
          (.running heSet ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.buf srcBuf.clone)⟩ (.cons (.restoreEnv he) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_cloneBuffer hAt2 hLk2⟩⟩
  | @step_cropBuffer tid env k sym src bounds body srcBuf evalBounds sh₁ hAt hLk hEv =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF; simp only [stmtFreeVarsBound] at hFB
      have hR := envRel_lookupBuf he src; rw [hLk] at hR
      cases hLk2 : env2.lookupBuf src with | none => rw [hLk2] at hR; cases hR | some srcBuf2 =>
      rw [hLk2] at hR
      obtain ⟨rfl, hEv2⟩ := evalOptIntervalList_rel_ok hw.1.1 he.val_rel (hFn ▸ hEv)
      have hInitC : ∀ id a, (srcBuf.cropBuffer evalBounds).backing = .alloc id → id.id < n₀ → csRt.shared.heap.get? id = some a → a.alive = true := by
        intro id a hBk hLt hG
        have hBk0 : srcBuf.backing = .alloc id := by
          have : ∀ (bs : List ((Option Int × Option Int) × Nat)) (b : BufferVal),
              (bs.foldl (fun cur ((lo?, hi?), d) => if lo?.isSome || hi?.isSome then cur.cropDim d (lo?.getD (cur.dim d).min) (hi?.getD (cur.dim d).max) else cur) b).backing = .alloc id → b.backing = .alloc id := by
            intro bs; induction bs with
            | nil => intro _ h; exact h
            | cons p r ihr =>
              intro b hb; have h1 := ihr _ hb; dsimp only at h1; split at h1
              · unfold BufferVal.cropDim at h1; split at h1; dsimp only at h1; split at h1; cases h1; exact h1; exact h1
              · exact h1
          exact this evalBounds.zipIdx srcBuf hBk
        exact hR.2.2.2 id a hBk0 hLt hG
      have heSet := envRel_set_true he sym (r₁ := .buf (srcBuf.cropBuffer evalBounds)) (r₂ := .buf (srcBuf2.cropBuffer evalBounds))
        (bufRel_cropBuffer hR.1 evalBounds) (fun _ h => by cases h; exact bufCoordMapInRange_cropBuffer hR.2.2.1 evalBounds) hInitC
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.buf (srcBuf2.cropBuffer evalBounds))) (.restoreEnv env2 :: k2)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
          (.running heSet ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.buf (srcBuf.cropBuffer evalBounds))⟩ (.cons (.restoreEnv he) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_cropBuffer hAt2 hLk2 (hTD ▸ hEv2 _)⟩⟩
  | @step_cropDim tid env k sym src dim bounds body srcBuf iv sh₁ hAt hLk hEv =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF; simp only [stmtFreeVarsBound] at hFB
      have hR := envRel_lookupBuf he src; rw [hLk] at hR
      cases hLk2 : env2.lookupBuf src with | none => rw [hLk2] at hR; cases hR | some srcBuf2 =>
      rw [hLk2] at hR
      obtain ⟨rfl, hEv2⟩ := evalIntervalExprWithDefault_rel_ok hw.1.1 he.val_rel (hFn ▸ hEv)
      have hDimEq : (srcBuf.dim dim).bounds = (srcBuf2.dim dim).bounds := by simp [BufferVal.dim, hR.1.2.1]
      have hInitC : ∀ id a, (srcBuf.cropDim dim iv.min iv.max).backing = .alloc id → id.id < n₀ → csRt.shared.heap.get? id = some a → a.alive = true := by
        intro id a hBk hLt hG; unfold BufferVal.cropDim at hBk; split at hBk
        · dsimp only at hBk; split at hBk; cases hBk; exact hR.2.2.2 id a hBk hLt hG
        · exact hR.2.2.2 id a hBk hLt hG
      have heSet := envRel_set_true he sym (r₁ := .buf (srcBuf.cropDim dim iv.min iv.max)) (r₂ := .buf (srcBuf2.cropDim dim iv.min iv.max))
        (bufRel_cropDim hR.1 dim iv.min iv.max) (fun _ h => by cases h; exact bufCoordMapInRange_cropDim hR.2.2.1 dim iv.min iv.max) hInitC
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.buf (srcBuf2.cropDim dim iv.min iv.max))) (.restoreEnv env2 :: k2)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
          (.running heSet ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.buf (srcBuf.cropDim dim iv.min iv.max))⟩ (.cons (.restoreEnv he) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_cropDim hAt2 hLk2 (hDimEq ▸ hTD ▸ hEv2 _)⟩⟩
  | @step_sliceBuffer tid env k sym src atCoords body srcBuf vals sh₁ hAt hLk hEv =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF; simp only [stmtFreeVarsBound] at hFB
      have hR := envRel_lookupBuf he src; rw [hLk] at hR
      cases hLk2 : env2.lookupBuf src with | none => rw [hLk2] at hR; cases hR | some srcBuf2 =>
      rw [hLk2] at hR
      obtain ⟨rfl, hEv2⟩ := evalOptIntExprList_rel_ok hw.1.1 he.val_rel (hFn ▸ hEv)
      have hInitS : ∀ id a, (srcBuf.sliceBuffer vals).backing = .alloc id → id.id < n₀ → csRt.shared.heap.get? id = some a → a.alive = true := by
        intro id a hBk hLt hG
        have hBk0 : srcBuf.backing = .alloc id := by
          have : ∀ (xs : List (Option Int × Nat)) (b : BufferVal),
              (xs.foldl (fun cur (at?, d) => match at? with | some v => cur.sliceDim d v | none => cur) b).backing = .alloc id → b.backing = .alloc id := by
            intro xs; induction xs with
            | nil => intro _ h; exact h
            | cons p r ihr =>
              intro b hb; have h1 := ihr _ hb; rcases p with ⟨_ | v, d⟩
              · exact h1
              · dsimp only at h1; unfold BufferVal.sliceDim at h1; split at h1; dsimp only at h1; split at h1; exact h1; cases h1; exact h1
          exact this vals.zipIdx.reverse srcBuf hBk
        exact hR.2.2.2 id a hBk0 hLt hG
      have heSet := envRel_set_true he sym (r₁ := .buf (srcBuf.sliceBuffer vals)) (r₂ := .buf (srcBuf2.sliceBuffer vals))
        (bufRel_sliceBuffer hR.1 vals) (fun _ h => by cases h; exact bufCoordMapInRange_sliceBuffer hR.2.2.1 vals) hInitS
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.buf (srcBuf2.sliceBuffer vals))) (.restoreEnv env2 :: k2)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
          (.running heSet ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.buf (srcBuf.sliceBuffer vals))⟩ (.cons (.restoreEnv he) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_sliceBuffer hAt2 hLk2 (hTD ▸ hEv2 _)⟩⟩
  | @step_sliceDim tid env k sym src dim atCoord body srcBuf atVal sh₁ hAt hLk hEv =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF; simp only [stmtFreeVarsBound] at hFB
      have hR := envRel_lookupBuf he src; rw [hLk] at hR
      cases hLk2 : env2.lookupBuf src with | none => rw [hLk2] at hR; cases hR | some srcBuf2 =>
      rw [hLk2] at hR
      obtain ⟨rfl, hEv2⟩ := evalIntExpr_rel_ok hw.1.1 he.val_rel (hFn ▸ hEv)
      have hInitS : ∀ id a, (srcBuf.sliceDim dim atVal).backing = .alloc id → id.id < n₀ → csRt.shared.heap.get? id = some a → a.alive = true := by
        intro id a hBk hLt hG; unfold BufferVal.sliceDim at hBk; split at hBk
        · dsimp only at hBk; split at hBk; exact hR.2.2.2 id a hBk hLt hG; cases hBk
        · exact hR.2.2.2 id a hBk hLt hG
      have heSet := envRel_set_true he sym (r₁ := .buf (srcBuf.sliceDim dim atVal)) (r₂ := .buf (srcBuf2.sliceDim dim atVal))
        (bufRel_sliceDim hR.1 dim atVal) (fun _ h => by cases h; exact bufCoordMapInRange_sliceDim hR.2.2.1 dim atVal) hInitS
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.buf (srcBuf2.sliceDim dim atVal))) (.restoreEnv env2 :: k2)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
          (.running heSet ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.buf (srcBuf.sliceDim dim atVal))⟩ (.cons (.restoreEnv he) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_sliceDim hAt2 hLk2 (hTD ▸ hEv2 _)⟩⟩
  | @step_transpose tid env k sym src dims body srcBuf hAt hLk =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      obtain ⟨bd, hFB, hGeB⟩ := hF; simp only [stmtFreeVarsBound] at hFB
      have hR := envRel_lookupBuf he src; rw [hLk] at hR
      cases hLk2 : env2.lookupBuf src with | none => rw [hLk2] at hR; cases hR | some srcBuf2 =>
      rw [hLk2] at hR
      have heSet := envRel_set_true he sym (r₁ := .buf (srcBuf.transpose dims)) (r₂ := .buf (srcBuf2.transpose dims))
        (bufRel_transpose hR.1 dims) (fun _ h => by cases h; exact bufCoordMapInRange_transpose srcBuf dims) hR.2.2.2
      exact ⟨tid, false, φ, csSpec.setTask tid (.running body (env2.set sym (.buf (srcBuf2.transpose dims))) (.restoreEnv env2 :: k2)),
        fun _ _ h => h,
        ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id
          (.running heSet ⟨bd.filter (· != sym), hFB, boundGe_filter_ne hGeB sym (.buf (srcBuf.transpose dims))⟩ (.cons (.restoreEnv he) hk))⟩,
        fun _ _ _ sS hS => ⟨sS, hS, .step_transpose hAt2 hLk2⟩⟩
  | @step_check_pass tid env k cond v sh₁ hAt hEv hTr =>
    obtain ⟨_, hAt2, hr⟩ := list_forall₂_getElem? hCore.tasks_rel hAt
    have hw := hInv.wf _ (List.mem_of_getElem? hAt)
    simp only [TaskStatus.syncFreeWellFormed, stmtSyncFreeWellFormed, Bool.and_eq_true] at hw
    cases hr with | @running _ _ env2 _ k2 he hF hk =>
      unfold isSyncOrFreeCheckExpr at hw
      simp only [Bool.or_eq_true] at hw
      rcases hw.1 with hSync | hFreeCond
      · have hEvPres := evalSyncCheck_preserves_nonSems hSync (hFn ▸ hEv)
        refine ⟨tid, false, φ, csSpec.setTask tid (.returnOk k2), fun _ _ h => h,
          ⟨hEvPres.1.symm ▸ hH, hEvPres.2.1.trans hCore.trace_eq, hEvPres.2.2.trans hCore.token_eq,
           hEvPres.1.symm ▸ list_forall₂_set hCore.tasks_rel tid.id (.returnOk hk)⟩,
          fun φEnd hSubEnd hInjEnd sS hS => ?_⟩
        obtain ⟨v2, st2', hEv2, hTr2, _, hHp2, _, hTr2Eq, _, hTk2Eq, hS'⟩ :=
          evalSyncCheck_rel opEnv.exprFns csRt.isTaskDone (st₂ := { csSpec.shared with sems := sS })
            hSync hSubEnd hInjEnd hS he.val_rel (hFn ▸ hEv) hTr
        have hSt2Eq : st2' = { csSpec.shared with sems := st2'.sems } := by
          cases st2'; simp only at hHp2 hTr2Eq hTk2Eq; subst hHp2 hTr2Eq hTk2Eq; rfl
        refine ⟨st2'.sems, hS', ?_⟩
        change NoFailStep opEnv tid false { csSpec with shared := { csSpec.shared with sems := sS } }
          { csSpec.setTask tid (.returnOk k2) with shared := { csSpec.shared with sems := st2'.sems } }
        rw [← hSt2Eq]
        exact NoFailStep.step_check_pass (cs := { csSpec with shared := { csSpec.shared with sems := sS } })
          hAt2 (hTD ▸ hEv2) hTr2
      · cases cond with
        | intrinsic fn args =>
          cases fn with
          | free =>
            rcases args with _ | ⟨_ | argE, _ | _⟩ <;> try (simp at hFreeCond)
            cases argE with
            | var sym =>
              obtain ⟨bd, hFB, hGeB⟩ := hF
              simp only [stmtFreeVarsBound, List.contains_eq_mem, decide_eq_true_eq] at hFB
              simp only [evalExpr] at hEv
              cases hLk1 : env.lookupBuf sym with
              | none => rw [hLk1] at hEv; cases hEv
              | some b1 =>
                rw [hLk1] at hEv; dsimp only at hEv
                have hR := envRel_lookupBuf he sym; rw [hLk1] at hR
                cases hLk2 : env2.lookupBuf sym with
                | none => rw [hLk2] at hR; cases hR
                | some b2 =>
                  rw [hLk2] at hR
                  cases hBk1 : b1.backing with
                  | const _ => rw [hBk1] at hEv; cases hEv
                  | none =>
                    rw [hBk1] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                    have hBk2 : b2.backing = .none := by
                      have hb := hR.1.2.2.2; cases h2 : b2.backing <;> simp [hBk1, h2, BackingRel] at hb ⊢
                    refine ⟨tid, false, φ, csSpec.setTask tid (.returnOk k2), fun _ _ h => h,
                      ⟨hH, hCore.trace_eq, hCore.token_eq, list_forall₂_set hCore.tasks_rel tid.id (.returnOk hk)⟩,
                      fun _ _ _ sS hS => ⟨sS, hS, ?_⟩⟩
                    exact NoFailStep.step_check_pass (cs := { csSpec with shared := { csSpec.shared with sems := sS } })
                      (v := .int 1) hAt2 (by simp [evalExpr, hLk2, hBk2, ConcState.setTask]) rfl
                  | alloc id1 =>
                    rw [hBk1] at hEv; dsimp only at hEv
                    cases hFr1 : csRt.shared.heap.free id1 with
                    | none => rw [hFr1] at hEv; cases hEv
                    | some h1' =>
                      rw [hFr1] at hEv; simp only [Except.ok.injEq, Prod.mk.injEq] at hEv; rcases hEv with ⟨rfl, rfl⟩
                      have hBk2 : ∃ id2, b2.backing = .alloc id2 ∧ φ id1 = some id2 := by
                        have hb := hR.1.2.2.2; cases h2 : b2.backing <;> simp [hBk1, h2, BackingRel] at hb
                        exact ⟨_, rfl, hb⟩
                      obtain ⟨id2, hBk2, hφ⟩ := hBk2
                      have hGe1 : n₀ ≤ id1.id := hGeB sym hFB b1 id1 hLk1 hBk1
                      obtain ⟨hFr2, hEq1, hH'⟩ := heapRel_free_sync hH hφ hGe1 hFr1
                      refine ⟨tid, false, φ,
                        { csSpec.setTask tid (.returnOk k2) with shared := { csSpec.shared with heap := csSpec.shared.heap.freeIfAlive id2 } },
                        fun _ _ h => h,
                        ⟨hEq1.symm ▸ hH', hCore.trace_eq, hCore.token_eq,
                         hEq1.symm ▸ ((list_forall₂_set hCore.tasks_rel tid.id (.returnOk hk)).imp fun _ _ ht => taskRel_of_free hGe1 ht)⟩,
                        fun _ _ _ sS hS => ⟨sS, hS, ?_⟩⟩
                      exact NoFailStep.step_check_pass (cs := { csSpec with shared := { csSpec.shared with sems := sS } })
                        (v := .int 1) hAt2 (by simp [evalExpr, hLk2, hBk2, hFr2]) rfl
            | _ => simp at hFreeCond
          | _ => simp at hFreeCond
        | _ => simp at hFreeCond

/-- Multi-step lifting by `Relation.ReflTransGen.head_induction_on`, threading the final injective
    allocation map `φEnd` back to construct the matching initial `semsSpec₀`. -/
private theorem concSteps_to_noFailTrace_aux {spec : PipelineSpec} {opEnv : OpEnv} {rtEnv : RuntimeOpEnv}
    (hRef : RefinesSound rtEnv opEnv spec) {n₀ : Nat} {csEnd : ConcState}
    (hRoot : csEnd.tasks[0]? = some (.done 0))
    (hAllDone : ∀ t ∈ csEnd.tasks, ∃ c, t = .done c) :
    ∀ {csRt : ConcState}, ConcSteps rtEnv csRt csEnd →
      ∀ {φ : AllocId → Option AllocId} {csSpec : ConcState},
        ConcMachineInv spec csRt →
        (∀ t ∈ csRt.tasks, ¬ t.isNonZeroError) →
        SpecConcRelCore n₀ φ csRt csSpec →
        ∃ (φEnd : AllocId → Option AllocId) (steps : List (TaskId × Bool)) (csEndSpec : ConcState),
          (∀ i j, φ i = some j → φEnd i = some j) ∧
          HeapRel n₀ φEnd (fun _ _ => True) csEnd.shared.heap csEndSpec.shared.heap ∧
          List.Forall₂ (TaskRel n₀ φEnd csEnd.shared.heap) csEnd.tasks csEndSpec.tasks ∧
          ∀ semsSpec₀, SemsRel φEnd csRt.shared.sems semsSpec₀ →
            ∃ semsSpecEnd,
              NoFailTrace opEnv steps
                { csSpec with shared := { csSpec.shared with sems := semsSpec₀ } }
                { csEndSpec with shared := { csEndSpec.shared with sems := semsSpecEnd } } := by
  intro csRt hSteps
  induction hSteps using Relation.ReflTransGen.head_induction_on with
  | refl =>
    intro φ csSpec _ _ hCore
    exact ⟨φ, [], csSpec, fun _ _ h => h, hCore.heap_rel, hCore.tasks_rel,
      fun sS _ => ⟨sS, .nil _⟩⟩
  | @head csA csB hStep hRest ih =>
    intro φ csSpecA hInvA hNoErrA hCoreA
    have hInvB := concStep_preserves_machineInv hInvA hStep
    have hNoErrB := concSteps_no_nonZeroError hInvA (.single hStep) hRest hRoot hAllDone
    obtain ⟨tid, isPar, φB, csSpecB, hSubAB, hCoreB, hStepLift⟩ :=
      concStep_to_noFailStep hRef hInvA hNoErrA hNoErrB hCoreA hStep
    obtain ⟨φEnd, restSteps, csEndSpec, hSubBEnd, hHEnd, hTasksEnd, hRestLift⟩ :=
      ih hInvB hNoErrB hCoreB
    refine ⟨φEnd, (tid, isPar) :: restSteps, csEndSpec,
      fun i j h => hSubBEnd i j (hSubAB i j h), hHEnd, hTasksEnd, fun sA hSA => ?_⟩
    obtain ⟨sB, hSB, hNFStep⟩ := hStepLift φEnd hSubBEnd hHEnd.inj sA hSA
    obtain ⟨sEnd, hNFTrace⟩ := hRestLift sB hSB
    exact ⟨sEnd, .cons hNFStep hNFTrace⟩

/-- Top-level lifting from `ConcEvalPipeline rtEnv` to `NoFailTrace` on `rtEnvSpec opEnv`
    allowing scoped `free(sym)` checks inserted by `insertEarlyFree`. -/
theorem concEvalPipeline_to_noFailTrace_free {spec : PipelineSpec} {opEnv : OpEnv} {rtEnv : RuntimeOpEnv}
    {pipe : Pipeline} (hRef : RefinesSound rtEnv opEnv spec)
    (hWf : stmtSyncFreeWellFormed pipe.body = true)
    (hFB : stmtFreeVarsBound [] pipe.body = true)
    (hCalls : AllCallsInSpec spec pipe.body)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hInit : EnvInitOk st₀.heap (setupPipelineEnv pipe argVals inBufs outBufs))
    (hConc : ConcEvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁)) :
    ∃ (semsSpec₀ : Semaphores) (steps : List (TaskId × Bool)) (csEndSpec : ConcState),
      NoFailTrace opEnv steps
        { initConcPipeline pipe argVals inBufs outBufs st₀ with shared := { st₀ with sems := semsSpec₀ } }
        csEndSpec ∧
      csEndSpec.tasks[0]? = some (.done 0) ∧
      (∀ t ∈ csEndSpec.tasks, t = .done 0) ∧
      ∀ id : AllocId, id.id < st₀.heap.allocs.length → csEndSpec.shared.heap.get? id = st₁.heap.get? id := by
  obtain ⟨hA, hI, hO, csEnd, code, hSteps, hRoot, hAllDone, hOut⟩ := hConc
  have hCode0 : code = 0 := by
    by_cases hc : code = 0
    · exact hc
    · simp [hc] at hOut
  subst hCode0; simp only [beq_self_eq_true, ↓reduceIte, EvalOutcome.ok.injEq] at hOut; subst hOut
  set cs₀ := initConcPipeline pipe argVals inBufs outBufs st₀
  have hInv₀ : ConcMachineInv spec cs₀ :=
    { wf := fun t ht => by
        simp only [cs₀, initConcPipeline, List.mem_singleton] at ht; subst ht
        simp [TaskStatus.syncFreeWellFormed, hWf]
      calls := fun t ht => by
        simp only [cs₀, initConcPipeline, List.mem_singleton] at ht; subst ht
        exact ⟨hCalls, fun _ h => by cases h⟩
      unwind_nz := fun t ht _ _ heq => by
        simp only [cs₀, initConcPipeline, List.mem_singleton] at ht; subst ht; cases heq
      parent_tree := fun j _ hjLt => by
        simp only [cs₀, initConcPipeline, List.length_singleton] at hjLt; omega }
  have hNoErr₀ : ∀ t ∈ cs₀.tasks, ¬ t.isNonZeroError := fun t ht => by
    simp only [cs₀, initConcPipeline, List.mem_singleton] at ht; subst ht; simp [TaskStatus.isNonZeroError]
  have hH₀ := heapRel_init st₀.heap
  set φ₀ : AllocId → Option AllocId := fun id => if id.id < st₀.heap.allocs.length then some id else none
  have hEnv₀ : EnvRel st₀.heap.allocs.length φ₀ (fun _ _ => True) [] st₀.heap
      (setupPipelineEnv pipe argVals inBufs outBufs) (setupPipelineEnv pipe argVals inBufs outBufs) :=
    { val_rel := fun v => by
        cases hV : setupPipelineEnv pipe argVals inBufs outBufs v with
        | none => trivial
        | some rv =>
          have hLive := (hInit v rv hV).1
          cases rv with
          | int _ | task _ => rfl
          | ptr p =>
            cases p with
            | none => trivial
            | some bp =>
              refine ⟨rfl, ?_⟩
              cases hBk : bp.backing with
              | none | const _ => simp [BackingRel]
              | alloc id =>
                have hL := hLive id hBk; unfold Heap.isLive at hL
                cases hg : st₀.heap.get? id with | none => simp [hg] at hL | some _ =>
                have hLt := (List.getElem?_eq_some_iff.mp hg).1; simp [BackingRel, φ₀, hLt]
          | buf b =>
            refine ⟨rfl, rfl, rfl, ?_⟩
            cases hBk : b.backing with
            | none | const _ => simp [BackingRel]
            | alloc id =>
              have hL := hLive id hBk; unfold Heap.isLive at hL
              cases hg : st₀.heap.get? id with | none => simp [hg] at hL | some _ =>
              have hLt := (List.getElem?_eq_some_iff.mp hg).1; simp [BackingRel, φ₀, hLt]
      mask_ok := fun _ _ _ _ _ _ _ _ _ => trivial
      tracked_ok := fun _ _ _ _ _ _ _ => trivial
      range_ok := fun v b hv => (hInit v (.buf b) hv).2 b rfl
      init_live := fun v rv id a hv hHas _ hG => by
        have hL := (hInit v rv hv).1 id hHas; unfold Heap.isLive at hL; simp [hG] at hL; exact hL }
  have hCore₀ : SpecConcRelCore st₀.heap.allocs.length φ₀ cs₀ cs₀ :=
    ⟨hH₀, rfl, rfl, .cons (.running hEnv₀ ⟨[], hFB, fun _ h => by cases h⟩ .nil) .nil⟩
  obtain ⟨φEnd, steps, csEndSpec, _, hHEnd, hTasksEnd, hLift⟩ :=
    concSteps_to_noFailTrace_aux hRef hRoot hAllDone hSteps hInv₀ hNoErr₀ hCore₀
  classical
  let semsSpec₀ : Semaphores := fun p =>
    match p.backing with
    | .alloc id₂ => if h : ∃ id₁, φEnd id₁ = some id₂ then st₀.sems ⟨.alloc h.choose, p.coord⟩ else 0
    | _ => st₀.sems p
  have hSems₀ : SemsRel φEnd st₀.sems semsSpec₀ := fun p₁ p₂ hp => by
    rcases p₁ with ⟨bk1, c1⟩; rcases p₂ with ⟨bk2, c2⟩; rcases hp with ⟨rfl, hBk⟩
    cases bk1 <;> cases bk2 <;> simp [BackingRel, semsSpec₀] at hBk ⊢
    · rename_i id1 id2; have hEx : ∃ x, φEnd x = some id2 := ⟨id1, hBk⟩
      simp only [hEx, ↓reduceDIte]; rw [hHEnd.inj hEx.choose id1 id2 hEx.choose_spec hBk]
    · subst hBk; rfl
  obtain ⟨semsEnd, hTrace⟩ := hLift semsSpec₀ hSems₀
  have hEndZero := concMachineInv_end_all_zero (concSteps_preserves_machineInv hInv₀ hSteps) hRoot hAllDone
  refine ⟨semsSpec₀, steps, { csEndSpec with shared := { csEndSpec.shared with sems := semsEnd } }, hTrace, ?_, ?_, ?_⟩
  · obtain ⟨t2, hAt2, hr⟩ := list_forall₂_getElem? hTasksEnd hRoot; cases hr; exact hAt2
  · intro t ht; obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht; dsimp only at hi ⊢
    have hi1 : i < csEnd.tasks.length := hTasksEnd.length_eq ▸ hi
    obtain ⟨t2, hAt2, hr⟩ := list_forall₂_getElem? hTasksEnd (List.getElem?_eq_getElem hi1)
    rw [List.getElem?_eq_getElem hi, Option.some.injEq] at hAt2; rw [hAt2]
    have hZ := hEndZero csEnd.tasks[i] (List.getElem_mem hi1); rw [hZ] at hr; cases hr; rfl
  · intro id hid; exact (hHEnd.init_fixed id hid).2.2.symm

/-- Top-level lifting from `ConcEvalPipeline rtEnv` to `NoFailTrace` on `rtEnvSpec opEnv`
    with identical final heap on all pre-existing allocations `< st₀.heap.allocs.length`. -/
theorem concEvalPipeline_to_noFailTrace {spec : PipelineSpec} {opEnv : OpEnv} {rtEnv : RuntimeOpEnv}
    {pipe : Pipeline} (hRef : RefinesSound rtEnv opEnv spec)
    (hWf : stmtSyncWellFormed pipe.body = true) (hCalls : AllCallsInSpec spec pipe.body)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ st₁ : RuntimeState}
    (hInit : EnvInitOk st₀.heap (setupPipelineEnv pipe argVals inBufs outBufs))
    (hConc : ConcEvalPipeline rtEnv pipe argVals inBufs outBufs st₀ (.ok st₁)) :
    ∃ (semsSpec₀ : Semaphores) (steps : List (TaskId × Bool)) (csEndSpec : ConcState),
      NoFailTrace opEnv steps
        { initConcPipeline pipe argVals inBufs outBufs st₀ with shared := { st₀ with sems := semsSpec₀ } }
        csEndSpec ∧
      csEndSpec.tasks[0]? = some (.done 0) ∧
      (∀ t ∈ csEndSpec.tasks, t = .done 0) ∧
      ∀ id : AllocId, id.id < st₀.heap.allocs.length → csEndSpec.shared.heap.get? id = st₁.heap.get? id :=
  concEvalPipeline_to_noFailTrace_free hRef
    (stmtSyncWellFormed_to_syncFree.1 pipe.body hWf)
    (stmtSyncWellFormed_to_freeVarsBound.1 pipe.body [] hWf) hCalls hInit hConc

end Slinky.Builder
