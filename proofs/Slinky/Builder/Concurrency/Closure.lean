/-
Sequential exact equivalence (`wrapPipelineClosures_evalPipeline_iff`) and concurrent
stuttering-bisimulation soundness (`wrapPipelineClosures_conc_sound`) for `wrapParallelClosures`.
-/

module

public import Slinky.Builder.Concurrency.FreeVars

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Sequential Exact Equivalence (`EvalStmt` Soundness & Completeness) -/

section SeqEquiv

private theorem agreeOn_lookupBuf_iff {e₁ e₂ : Env} {v : Var} {b : BufferVal}
    (heq : e₁ v = e₂ v) : e₁.lookupBuf v = some b ↔ e₂.lookupBuf v = some b := by
  unfold Env.lookupBuf; rw [heq]

/-- Exact sequential equivalence of `wrapParallelClosures` (both soundness and completeness)
    by strong induction on statement size. -/
theorem wrapParallelClosures_evalStmt_iff {rtEnv : RuntimeOpEnv} :
    (∀ (s : Stmt) {inScope : List Var} {env₁ env₂ : Env} {st : RuntimeState} {out : EvalOutcome},
      EnvDom env₂ inScope → EnvAgreeOn (stmtFreeVars s) env₁ env₂ →
      (EvalStmt rtEnv env₁ st (wrapParallelClosures inScope s) out ↔ EvalStmt rtEnv env₂ st s out)) ∧
    (∀ (ss : List Stmt) {inScope : List Var} {env₁ env₂ : Env} {st : RuntimeState} {out : EvalOutcome},
      EnvDom env₂ inScope → EnvAgreeOn (stmtListFreeVars ss) env₁ env₂ →
      (EvalStmts rtEnv env₁ st (wrapParallelClosuresList inScope ss) out ↔ EvalStmts rtEnv env₂ st ss out)) := by
  suffices h : ∀ (n : Nat),
      (∀ (s : Stmt), sizeOf s ≤ n → ∀ {inScope : List Var} {env₁ env₂ : Env} {st : RuntimeState} {out : EvalOutcome},
        EnvDom env₂ inScope → EnvAgreeOn (stmtFreeVars s) env₁ env₂ →
        (EvalStmt rtEnv env₁ st (wrapParallelClosures inScope s) out ↔ EvalStmt rtEnv env₂ st s out)) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → ∀ {inScope : List Var} {env₁ env₂ : Env} {st : RuntimeState} {out : EvalOutcome},
        EnvDom env₂ inScope → EnvAgreeOn (stmtListFreeVars ss) env₁ env₂ →
        (EvalStmts rtEnv env₁ st (wrapParallelClosuresList inScope ss) out ↔ EvalStmts rtEnv env₂ st ss out)) by
    exact ⟨fun s => (h (sizeOf s)).1 s le_rfl, fun ss => (h (sizeOf ss)).2 ss le_rfl⟩
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    have ihS : ∀ (s : Stmt), sizeOf s < n → ∀ {inScope : List Var} {env₁ env₂ : Env} {st : RuntimeState} {out : EvalOutcome},
        EnvDom env₂ inScope → EnvAgreeOn (stmtFreeVars s) env₁ env₂ →
        (EvalStmt rtEnv env₁ st (wrapParallelClosures inScope s) out ↔ EvalStmt rtEnv env₂ st s out) :=
      fun s hl => (ih _ hl).1 s le_rfl
    have ihL : ∀ (ss : List Stmt), sizeOf ss < n → ∀ {inScope : List Var} {env₁ env₂ : Env} {st : RuntimeState} {out : EvalOutcome},
        EnvDom env₂ inScope → EnvAgreeOn (stmtListFreeVars ss) env₁ env₂ →
        (EvalStmts rtEnv env₁ st (wrapParallelClosuresList inScope ss) out ↔ EvalStmts rtEnv env₂ st ss out) :=
      fun ss hl => (ih _ hl).2 ss le_rfl
    constructor
    · intro s hle inScope env₁ env₂ st out hD hAg
      cases s with
      | nop => exact ⟨fun h => by cases h; exact .nop _ _, fun h => by cases h; exact .nop _ _⟩
      | callStmt opId ins outs scalars attrs =>
        simp only [wrapParallelClosures, stmtFreeVars] at hAg ⊢
        have hIn := lookupBuffers_agreeOn (envAgreeOn_append_left (envAgreeOn_append_left hAg))
        have hOut := lookupBuffers_agreeOn (envAgreeOn_append_right (envAgreeOn_append_left hAg))
        have hSc := evalIntExprList_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (envAgreeOn_append_right hAg)
        constructor
        · intro h; cases h with
          | call_ok a b c d e => exact .call_ok (hIn ▸ a) (hOut ▸ b) (hSc ▸ c) d e
          | call_fail a b c d e f => exact .call_fail (hIn ▸ a) (hOut ▸ b) (hSc ▸ c) d e f
        · intro h; cases h with
          | call_ok a b c d e => exact .call_ok (hIn.symm ▸ a) (hOut.symm ▸ b) (hSc.symm ▸ c) d e
          | call_fail a b c d e f => exact .call_fail (hIn.symm ▸ a) (hOut.symm ▸ b) (hSc.symm ▸ c) d e f
      | copyStmt copyOp src srcX dst dstX pad? =>
        simp only [wrapParallelClosures, stmtFreeVars] at hAg ⊢
        have hS := hAg src (List.mem_append_left _ (List.mem_append_left _ List.mem_cons_self))
        have hDs := hAg dst (List.mem_append_left _ (List.mem_append_left _ (List.mem_cons_of_mem _ List.mem_cons_self)))
        have hAgC := envAgreeOn_append_right hAg
        constructor
        · intro h; cases h with
          | copy_ok a b c d =>
            refine .copy_ok ((agreeOn_lookupBuf_iff hS).mp a) ((agreeOn_lookupBuf_iff hDs).mp b) ?_
              (execCopyStmt_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hAgC ▸ d)
            cases pad? with
            | none => exact c
            | some pv => obtain ⟨pb, hp, rfl⟩ := c; exact ⟨pb, (agreeOn_lookupBuf_iff (hAg pv (List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self)))).mp hp, rfl⟩
        · intro h; cases h with
          | copy_ok a b c d =>
            refine .copy_ok ((agreeOn_lookupBuf_iff hS).mpr a) ((agreeOn_lookupBuf_iff hDs).mpr b) ?_
              ((execCopyStmt_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hAgC).symm ▸ d)
            cases pad? with
            | none => exact c
            | some pv => obtain ⟨pb, hp, rfl⟩ := c; exact ⟨pb, (agreeOn_lookupBuf_iff (hAg pv (List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self)))).mpr hp, rfl⟩
      | letStmt lets body isCl isCo maxS =>
        unfold wrapParallelClosures; dsimp only; simp only [stmtFreeVars] at hAg
        cases isCl with
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at hAg ⊢
          constructor
          · intro h; cases h with
            | let_stmt hL hB =>
              obtain ⟨env₂', hL₂, hAg'⟩ := evalLetExprBindings_agreeOn_freeVars hAg hL
              exact .let_stmt hL₂ ((ihS body (by simp at hle; omega) (evalLetExprBindings_dom hD hL₂) (by simpa [applyLetEnv] using hAg')).mp hB)
          · intro h; cases h with
            | let_stmt hL hB =>
              obtain ⟨env₁', hL₁, hAg'⟩ := evalLetExprBindings_agreeOn_freeVars (envAgreeOn_symm hAg) hL
              exact .let_stmt hL₁ ((ihS body (by simp at hle; omega) (evalLetExprBindings_dom hD hL) (by simpa [applyLetEnv] using envAgreeOn_symm hAg')).mpr hB)
        | true =>
          simp only [↓reduceIte] at hAg ⊢
          have hSub : ∀ v ∈ exprLetsFreeVars lets (lets.map Prod.fst), v ∈ exprLetsFreeVars lets [] := fun v hv =>
            (exprLetsFreeVars_mem_bound hv).elim id fun ⟨h1, h2⟩ => absurd h1 h2
          have hAgL : EnvAgreeOn (exprLetsFreeVars lets (lets.map Prod.fst)) env₁ env₂ := envAgreeOn_mono hSub (envAgreeOn_append_left hAg)
          constructor
          · intro h; cases h with
            | let_stmt hL hB =>
              obtain ⟨env₂', hL₂, hAg'⟩ := evalLetExprBindings_agreeOn_freeVars hAgL hL
              have hEqR := restrict_eq_of_agreeOn hAg'
              exact .let_stmt hL₂ ((ihS body (by simp at hle; omega) (envDom_restrict_of_sub (evalLetExprBindings_dom hD hL₂) fun _ hv => List.mem_append_left _ hv)
                (fun _ _ => by simp [applyLetEnv, hEqR])).mp hB)
          · intro h; cases h with
            | let_stmt hL hB =>
              obtain ⟨env₁', hL₁, hAg'⟩ := evalLetExprBindings_agreeOn_freeVars (envAgreeOn_symm hAgL) hL
              have hEqR := restrict_eq_of_agreeOn (envAgreeOn_symm hAg')
              exact .let_stmt hL₁ ((ihS body (by simp at hle; omega) (envDom_restrict_of_sub (evalLetExprBindings_dom hD hL) fun _ hv => List.mem_append_left _ hv)
                (fun _ _ => by simp [applyLetEnv, hEqR])).mpr hB)
      | block stmts =>
        unfold wrapParallelClosures
        exact ⟨fun h => by cases h with | block hb => exact .block ((ihL stmts (by simp at hle; omega) hD hAg).mp hb),
               fun h => by cases h with | block hb => exact .block ((ihL stmts (by simp at hle; omega) hD hAg).mpr hb)⟩
      | loop sym mw bounds step? body =>
        unfold wrapParallelClosures; dsimp only; simp only [stmtFreeVars] at hAg
        have hMW := evalIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st)
          (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg)))
        have hBnd := fun s => evalIntervalExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s)
          (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg)))
        have hSt := fun s => evalOptIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s) (d := 1)
          (envAgreeOn_append_right (envAgreeOn_append_left hAg))
        have hAgBody := envAgreeOn_append_right hAg
        set body' := wrapParallelClosures (sym :: inScope) body
        set fvs := (stmtFreeVars body).eraseDups.filter (fun v => v ∈ sym :: inScope)
        set bodyW : Stmt := if isStaticSerial mw || isClosureStmt body then body'
          else .letStmt (fvs.map fun v => (v, .var v)) body' true false (some (stmtMaxVarId body'))
        have hStepIter : ∀ (i : Int) (s0 : RuntimeState) (o0 : EvalOutcome),
            EvalStmt rtEnv (env₁.set sym (.int i)) s0 bodyW o0 ↔ EvalStmt rtEnv (env₂.set sym (.int i)) s0 body o0 := fun i s0 o0 => by
          have hDi : EnvDom (env₂.set sym (.int i)) (sym :: inScope) := envDom_set hD sym (.int i)
          have hAgi : EnvAgreeOn (stmtFreeVars body) (env₁.set sym (.int i)) (env₂.set sym (.int i)) := envAgreeOn_set sym (.int i) hAgBody
          have hBodyIff := fun {e1} => ihS body (by simp at hle; omega) (env₁ := e1) (env₂ := env₂.set sym (.int i)) (st := s0) (out := o0) hDi
          by_cases hCond : (isStaticSerial mw || isClosureStmt body) = true
          · simp only [bodyW, hCond, ↓reduceIte]; exact hBodyIff hAgi
          · simp only [bodyW, hCond, Bool.false_eq_true, ↓reduceIte]
            have hBound : ∀ v ∈ fvs, ((env₁.set sym (.int i)) v).isSome = true := fun v hv => by
              have hvF := List.mem_filter.mp hv
              rw [hAgi v (List.mem_eraseDups.mp hvF.1)]; exact (hDi v).mpr (decide_eq_true_eq.mp hvF.2)
            have hId := evalLetExprBindings_identity_vars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s0) hBound
            have hMapFst : (fvs.map fun v => (v, Expr.var v)).map Prod.fst = fvs := by simp [List.map_map, Function.comp_def]
            have hAgRest : EnvAgreeOn (stmtFreeVars body) ((env₁.set sym (.int i)).restrict fvs) (env₂.set sym (.int i)) :=
              restrict_agreeOn_of_envDom hDi hAgi fun v hv hm => List.mem_filter.mpr ⟨List.mem_eraseDups.mpr hv, decide_eq_true_eq.mpr hm⟩
            constructor
            · intro hEv; cases hEv with
              | let_stmt hLets hIn =>
                rw [hId, Except.ok.injEq, Prod.mk.injEq] at hLets; rcases hLets with ⟨rfl, rfl⟩
                simp only [applyLetEnv, ↓reduceIte, hMapFst] at hIn
                exact (hBodyIff hAgRest).mp hIn
            · intro hEv
              exact .let_stmt hId (by simp only [applyLetEnv, ↓reduceIte, hMapFst]; exact (hBodyIff hAgRest).mpr hEv)
        have hItersIff : ∀ (iters : List Int) (s0 : RuntimeState) (o0 : EvalOutcome),
            EvalLoopIters rtEnv env₁ s0 sym bodyW iters o0 ↔ EvalLoopIters rtEnv env₂ s0 sym body iters o0 := fun iters => by
          induction iters with
          | nil => intro s0 o0; exact ⟨fun h => by cases h; exact .nil _ _ _ _, fun h => by cases h; exact .nil _ _ _ _⟩
          | cons i rest ihI =>
            intro s0 o0; constructor
            · intro h; cases h with
              | cons_ok hB hR => exact .cons_ok ((hStepIter i s0 _).mp hB) ((ihI _ _).mp hR)
              | cons_fail hB => exact .cons_fail ((hStepIter i s0 _).mp hB)
            · intro h; cases h with
              | cons_ok hB hR => exact .cons_ok ((hStepIter i s0 _).mpr hB) ((ihI _ _).mpr hR)
              | cons_fail hB => exact .cons_fail ((hStepIter i s0 _).mpr hB)
        have hLoopEq : (if isStaticSerial mw || isClosureStmt body then Stmt.loop sym mw bounds step? body'
            else Stmt.loop sym mw bounds step? (.letStmt (fvs.map fun v => (v, .var v)) body' true false (some (stmtMaxVarId body')))) =
            Stmt.loop sym mw bounds step? bodyW := by dsimp only [bodyW]; split <;> rfl
        rw [hLoopEq]; constructor
        · intro h; cases h with | loop h1 h2 h3 h4 h5 => exact .loop (hMW ▸ h1) (hBnd _ ▸ h2) (hSt _ ▸ h3) h4 ((hItersIff _ _ _).mp h5)
        · intro h; cases h with | loop h1 h2 h3 h4 h5 => exact .loop (hMW.symm ▸ h1) ((hBnd _).symm ▸ h2) ((hSt _).symm ▸ h3) h4 ((hItersIff _ _ _).mpr h5)
      | allocate sym storage es dims body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hES := evalIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (envAgreeOn_append_left (envAgreeOn_append_left hAg))
        have hDs := fun s => evalDimExprs_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s) (defSt := 1) (defFold := DimVal.unfolded)
          (envAgreeOn_append_right (envAgreeOn_append_left hAg))
        have hAgB := envAgreeOn_append_right hAg
        constructor
        · intro h; cases h with
          | allocate_ok a b c d e hB => exact .allocate_ok (hES ▸ a) (hDs _ ▸ b) c d e ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
          | allocate_fail a b c => exact .allocate_fail (hES ▸ a) (hDs _ ▸ b) c
        · intro h; cases h with
          | allocate_ok a b c d e hB => exact .allocate_ok (hES.symm ▸ a) ((hDs _).symm ▸ b) c d e ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
          | allocate_fail a b c => exact .allocate_fail (hES.symm ▸ a) ((hDs _).symm ▸ b) c
      | makeBuffer sym base? es? dims body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hES := evalOptIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (d := 0)
          (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg)))
        have hAgBase := envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg))
        have hDs := fun s => evalDimExprs_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := s) (defSt := 1) (defFold := DimVal.unfolded)
          (envAgreeOn_append_right (envAgreeOn_append_left hAg))
        have hAgB := envAgreeOn_append_right hAg
        constructor
        · intro h; cases h with
          | makeBuffer_ok a b c d e hB =>
            refine .makeBuffer_ok (hES ▸ a) ?_ (hDs _ ▸ c) d e ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
            cases base? with
            | none => exact b
            | some be => obtain ⟨bv, he, rfl⟩ := b; exact ⟨bv, evalExpr_agreeOn_freeVars hAgBase ▸ he, rfl⟩
          | makeBuffer_fail a b c d e =>
            refine .makeBuffer_fail (hES ▸ a) ?_ (hDs _ ▸ c) d e
            cases base? with
            | none => exact b
            | some be => obtain ⟨bv, he, rfl⟩ := b; exact ⟨bv, evalExpr_agreeOn_freeVars hAgBase ▸ he, rfl⟩
        · intro h; cases h with
          | makeBuffer_ok a b c d e hB =>
            refine .makeBuffer_ok (hES.symm ▸ a) ?_ ((hDs _).symm ▸ c) d e ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
            cases base? with
            | none => exact b
            | some be => obtain ⟨bv, he, rfl⟩ := b; exact ⟨bv, (evalExpr_agreeOn_freeVars hAgBase).symm ▸ he, rfl⟩
          | makeBuffer_fail a b c d e =>
            refine .makeBuffer_fail (hES.symm ▸ a) ?_ ((hDs _).symm ▸ c) d e
            cases base? with
            | none => exact b
            | some be => obtain ⟨bv, he, rfl⟩ := b; exact ⟨bv, (evalExpr_agreeOn_freeVars hAgBase).symm ▸ he, rfl⟩
      | cloneBuffer sym src body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hL := hAg src List.mem_cons_self; have hAgB : EnvAgreeOn _ env₁ env₂ := fun v hv => hAg v (List.mem_cons_of_mem _ hv)
        constructor
        · intro h; cases h with | cloneBuffer a hB => exact .cloneBuffer ((agreeOn_lookupBuf_iff hL).mp a) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
        · intro h; cases h with | cloneBuffer a hB => exact .cloneBuffer ((agreeOn_lookupBuf_iff hL).mpr a) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
      | cropBuffer sym src bounds body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hL := hAg src (List.mem_append_left _ List.mem_cons_self)
        have hEv := evalOptIntervalList_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st)
          (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv)))
        have hAgB := envAgreeOn_append_right hAg
        constructor
        · intro h; cases h with | cropBuffer a b hB => exact .cropBuffer ((agreeOn_lookupBuf_iff hL).mp a) (hEv ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
        · intro h; cases h with | cropBuffer a b hB => exact .cropBuffer ((agreeOn_lookupBuf_iff hL).mpr a) (hEv.symm ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
      | cropDim sym src dim bounds body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hL := hAg src (List.mem_append_left _ List.mem_cons_self)
        have hEv := fun defIv => evalIntervalExprWithDefault_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) (defIv := defIv)
          (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv)))
        have hAgB := envAgreeOn_append_right hAg
        constructor
        · intro h; cases h with | cropDim a b hB => exact .cropDim ((agreeOn_lookupBuf_iff hL).mp a) (hEv _ ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
        · intro h; cases h with | cropDim a b hB => exact .cropDim ((agreeOn_lookupBuf_iff hL).mpr a) ((hEv _).symm ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
      | sliceBuffer sym src atCoords body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hL := hAg src (List.mem_append_left _ List.mem_cons_self)
        have hEv := evalOptIntExprList_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st)
          (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv)))
        have hAgB := envAgreeOn_append_right hAg
        constructor
        · intro h; cases h with | sliceBuffer a b hB => exact .sliceBuffer ((agreeOn_lookupBuf_iff hL).mp a) (hEv ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
        · intro h; cases h with | sliceBuffer a b hB => exact .sliceBuffer ((agreeOn_lookupBuf_iff hL).mpr a) (hEv.symm ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
      | sliceDim sym src dim atCoord body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hL := hAg src (List.mem_append_left _ List.mem_cons_self)
        have hEv := evalIntExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st)
          (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv)))
        have hAgB := envAgreeOn_append_right hAg
        constructor
        · intro h; cases h with | sliceDim a b hB => exact .sliceDim ((agreeOn_lookupBuf_iff hL).mp a) (hEv ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
        · intro h; cases h with | sliceDim a b hB => exact .sliceDim ((agreeOn_lookupBuf_iff hL).mpr a) (hEv.symm ▸ b) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
      | transpose sym src dims body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hL := hAg src List.mem_cons_self; have hAgB : EnvAgreeOn _ env₁ env₂ := fun v hv => hAg v (List.mem_cons_of_mem _ hv)
        constructor
        · intro h; cases h with | transpose a hB => exact .transpose ((agreeOn_lookupBuf_iff hL).mp a) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mp hB)
        · intro h; cases h with | transpose a hB => exact .transpose ((agreeOn_lookupBuf_iff hL).mpr a) ((ihS body (by simp at hle; omega) (envDom_set hD sym _) (envAgreeOn_set sym _ hAgB)).mpr hB)
      | async sym? task body =>
        unfold wrapParallelClosures; simp only [stmtFreeVars] at hAg
        have hT := fun s0 o0 => ihS task (by simp at hle; omega) (st := s0) (out := o0) hD (envAgreeOn_append_left hAg)
        cases sym? with
        | none =>
          have hB := fun s0 o0 => ihS body (by simp at hle; omega) (st := s0) (out := o0) hD (envAgreeOn_append_right hAg)
          constructor
          · intro h; cases h with | async_seq a b => exact .async_seq ((hT _ _).mp a) ((hB _ _).mp b)
          · intro h; cases h with | async_seq a b => exact .async_seq ((hT _ _).mpr a) ((hB _ _).mpr b)
        | some v =>
          have hB := fun s0 o0 => ihS body (by simp at hle; omega) (st := s0) (out := o0)
            (envDom_set hD v (.task ⟨0⟩)) (envAgreeOn_set v (.task ⟨0⟩) (envAgreeOn_append_right hAg))
          constructor
          · intro h; cases h with | async_seq a b => exact .async_seq ((hT _ _).mp a) ((hB _ _).mp b)
          · intro h; cases h with | async_seq a b => exact .async_seq ((hT _ _).mpr a) ((hB _ _).mpr b)
      | check cond =>
        simp only [wrapParallelClosures, stmtFreeVars] at hAg ⊢
        have hE := evalExpr_agreeOn_freeVars (fnEnv := rtEnv.exprFns) (td := fun _ => true) (st := st) hAg
        constructor
        · intro h; cases h with | check_pass a b => exact .check_pass (hE ▸ a) b | check_fail a b => exact .check_fail (hE ▸ a) b
        · intro h; cases h with | check_pass a b => exact .check_pass (hE.symm ▸ a) b | check_fail a b => exact .check_fail (hE.symm ▸ a) b
    · intro ss hle inScope env₁ env₂ st out hD hAg
      cases ss with
      | nil => exact ⟨fun h => by cases h; exact .nil _ _, fun h => by cases h; exact .nil _ _⟩
      | cons s rest =>
        simp only [wrapParallelClosuresList, stmtListFreeVars] at hAg ⊢
        constructor
        · intro h; cases h with
          | cons_ok h1 h2 => exact .cons_ok ((ihS s (by simp at hle; omega) hD (envAgreeOn_append_left hAg)).mp h1) ((ihL rest (by simp at hle; omega) hD (envAgreeOn_append_right hAg)).mp h2)
          | cons_fail h1 => exact .cons_fail ((ihS s (by simp at hle; omega) hD (envAgreeOn_append_left hAg)).mp h1)
        · intro h; cases h with
          | cons_ok h1 h2 => exact .cons_ok ((ihS s (by simp at hle; omega) hD (envAgreeOn_append_left hAg)).mpr h1) ((ihL rest (by simp at hle; omega) hD (envAgreeOn_append_right hAg)).mpr h2)
          | cons_fail h1 => exact .cons_fail ((ihS s (by simp at hle; omega) hD (envAgreeOn_append_left hAg)).mpr h1)

theorem wrapPipelineClosures_evalPipeline_iff {rtEnv : RuntimeOpEnv} {pipe : Pipeline}
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState} {out : EvalOutcome} :
    EvalPipeline rtEnv (wrapPipelineClosures pipe) argVals inBufs outBufs st₀ out ↔
    EvalPipeline rtEnv pipe argVals inBufs outBufs st₀ out := by
  unfold EvalPipeline wrapPipelineClosures; dsimp only
  constructor
  · rintro ⟨hA, hI, hO, hEv⟩
    exact ⟨hA, hI, hO, (wrapParallelClosures_evalStmt_iff.1 pipe.body (envDom_setupPipelineEnv pipe argVals inBufs outBufs hA hI hO) fun _ _ => rfl).mp hEv⟩
  · rintro ⟨hA, hI, hO, hEv⟩
    exact ⟨hA, hI, hO, (wrapParallelClosures_evalStmt_iff.1 pipe.body (envDom_setupPipelineEnv pipe argVals inBufs outBufs hA hI hO) fun _ _ => rfl).mpr hEv⟩

end SeqEquiv

/-! ### Section 2: Concurrent Stuttering-Bisimulation Soundness (`ConcEvalPipeline`) -/

section ConcSound

/-- Continuation-stack correspondence between closure-wrapped (`kW`) and original (`kO`) executions,
    using explicit equality indices so dependent elimination succeeds cleanly on every `ConcStep`. -/
inductive WrapKontRel : List KontFrame → List KontFrame → Prop where
  | nil : WrapKontRel [] []
  | extraRestoreEnv (saved : Env) {kW kO : List KontFrame} :
      WrapKontRel kW kO → WrapKontRel (.restoreEnv saved :: kW) kO
  | seq (inScope : List Var) (ssW ss : List Stmt) (envW envO : Env) {kW kO : List KontFrame} :
      ssW = wrapParallelClosuresList inScope ss →
      stmtListHasNoClosures ss = true →
      EnvDom envO inScope → EnvAgreeOn (stmtListFreeVars ss) envW envO →
      WrapKontRel kW kO →
      WrapKontRel (.seq ssW envW :: kW) (.seq ss envO :: kO)
  | restoreEnv (savedW savedO : Env) {kW kO : List KontFrame} :
      WrapKontRel kW kO → WrapKontRel (.restoreEnv savedW :: kW) (.restoreEnv savedO :: kO)
  | freeOnExit (aid : AllocId) (savedW savedO : Env) {kW kO : List KontFrame} :
      WrapKontRel kW kO → WrapKontRel (.freeOnExit aid savedW :: kW) (.freeOnExit aid savedO :: kO)
  | loopNext (inScope : List Var) (sym : Var) (mw : Expr) (iters : List Int) (bodyW body : Stmt)
      (envW envO : Env) {kW kO : List KontFrame} :
      bodyW = (if isStaticSerial mw || isClosureStmt body then wrapParallelClosures (sym :: inScope) body
        else let b' := wrapParallelClosures (sym :: inScope) body
             let fvs := (stmtFreeVars body).eraseDups.filter (fun v => v ∈ sym :: inScope)
             .letStmt (fvs.map fun v => (v, .var v)) b' true false (some (stmtMaxVarId b'))) →
      stmtHasNoClosures body = true →
      EnvDom envO inScope → EnvAgreeOn ((stmtFreeVars body).filter (· != sym)) envW envO →
      WrapKontRel kW kO →
      WrapKontRel (.loopNext sym iters bodyW envW :: kW) (.loopNext sym iters body envO :: kO)
  | joinLoop (children : List TaskId) (savedW savedO : Env) {kW kO : List KontFrame} :
      WrapKontRel kW kO → WrapKontRel (.joinLoop children savedW :: kW) (.joinLoop children savedO :: kO)
  | joinAsync (child : TaskId) (savedW savedO : Env) {kW kO : List KontFrame} :
      WrapKontRel kW kO → WrapKontRel (.joinAsync child savedW :: kW) (.joinAsync child savedO :: kO)

/-- Per-task correspondence between closure-wrapped (`tsW`) and original (`tsO`) tasks. -/
inductive WrapTaskRel : TaskStatus → TaskStatus → Prop where
  | done (code : Int) : WrapTaskRel (.done code) (.done code)
  | returnOk {kW kO : List KontFrame} : WrapKontRel kW kO → WrapTaskRel (.returnOk kW) (.returnOk kO)
  | unwindFail (code : Int) {kW kO : List KontFrame} : WrapKontRel kW kO → WrapTaskRel (.unwindFail code kW) (.unwindFail code kO)
  | running (inScope : List Var) (sW s : Stmt) (envW envO : Env) {kW kO : List KontFrame} :
      sW = wrapParallelClosures inScope s →
      stmtHasNoClosures s = true →
      EnvDom envO inScope → EnvAgreeOn (stmtFreeVars s) envW envO → WrapKontRel kW kO →
      WrapTaskRel (.running sW envW kW) (.running s envO kO)
  | runningClosure (inScope : List Var) (fvs : List Var) (sW s : Stmt) (envW envO : Env) (maxS : Option Nat)
      {kW kO : List KontFrame} :
      sW = .letStmt (fvs.map fun v => (v, .var v)) (wrapParallelClosures inScope s) true false maxS →
      stmtHasNoClosures s = true →
      EnvDom envO inScope → EnvAgreeOn (stmtFreeVars s) envW envO →
      (∀ v ∈ fvs, v ∈ stmtFreeVars s ∧ v ∈ inScope) →
      (∀ v ∈ stmtFreeVars s, v ∈ inScope → v ∈ fvs) →
      WrapKontRel kW kO →
      WrapTaskRel (.running sW envW kW) (.running s envO kO)

/-- Global concurrent machine state correspondence (`csW` vs `csO`). -/
structure WrapStateRel (csW csO : ConcState) : Prop where
  shared_eq : csW.shared = csO.shared
  len_eq : csW.tasks.length = csO.tasks.length
  task_rel : ∀ (i : Nat), i < csW.tasks.length →
    ∀ tsW tsO, csW.tasks[i]? = some tsW → csO.tasks[i]? = some tsO → WrapTaskRel tsW tsO

private theorem wrapStateRel_isTaskDone {csW csO : ConcState} (hR : WrapStateRel csW csO) :
    csW.isTaskDone = csO.isTaskDone := funext fun tid => by
  unfold ConcState.isTaskDone
  by_cases hlt : tid.id < csW.tasks.length
  · have hltO : tid.id < csO.tasks.length := hR.len_eq ▸ hlt
    have hTR := hR.task_rel tid.id hlt _ _ (List.getElem?_eq_getElem hlt) (List.getElem?_eq_getElem hltO)
    rw [List.getElem?_eq_getElem hlt, List.getElem?_eq_getElem hltO]
    generalize csW.tasks[tid.id] = tsW at hTR; generalize csO.tasks[tid.id] = tsO at hTR
    cases hTR <;> rfl
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by rw [← hR.len_eq]; omega)]

private theorem wrapStateRel_taskReturnCode? {csW csO : ConcState} (hR : WrapStateRel csW csO) (tid : TaskId) :
    csW.taskReturnCode? tid = csO.taskReturnCode? tid := by
  unfold ConcState.taskReturnCode?
  by_cases hlt : tid.id < csW.tasks.length
  · have hltO : tid.id < csO.tasks.length := hR.len_eq ▸ hlt
    have hTR := hR.task_rel tid.id hlt _ _ (List.getElem?_eq_getElem hlt) (List.getElem?_eq_getElem hltO)
    rw [List.getElem?_eq_getElem hlt, List.getElem?_eq_getElem hltO]
    generalize csW.tasks[tid.id] = tsW at hTR; generalize csO.tasks[tid.id] = tsO at hTR
    cases hTR <;> rfl
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by rw [← hR.len_eq]; omega)]

private theorem wrapStateRel_allDone {csW csO : ConcState} (hR : WrapStateRel csW csO) (tids : List TaskId) :
    csW.allDone tids = csO.allDone tids := by unfold ConcState.allDone; rw [wrapStateRel_isTaskDone hR]

private theorem wrapStateRel_firstFailureCode {csW csO : ConcState} (hR : WrapStateRel csW csO) (tids : List TaskId) :
    csW.firstFailureCode tids = csO.firstFailureCode tids := by
  unfold ConcState.firstFailureCode
  suffices ∀ acc, tids.foldl (fun a tid => if a != 0 then a else match csW.taskReturnCode? tid with | some c => c | none => 0) acc =
      tids.foldl (fun a tid => if a != 0 then a else match csO.taskReturnCode? tid with | some c => c | none => 0) acc from this 0
  induction tids with
  | nil => intro _; rfl
  | cons t r ih => intro acc; rw [List.foldl_cons, List.foldl_cons, wrapStateRel_taskReturnCode? hR]; exact ih _

private theorem wrapStateRel_setTask {csW csO : ConcState} (hR : WrapStateRel csW csO)
    {tid : TaskId} {tsW tsO : TaskStatus} {sh : RuntimeState} (hTR : WrapTaskRel tsW tsO) :
    WrapStateRel { csW.setTask tid tsW with shared := sh } { csO.setTask tid tsO with shared := sh } :=
  ⟨rfl, by simp [ConcState.setTask, hR.len_eq], fun i hi a b ha hb => by
    simp only [ConcState.setTask] at hi ha hb
    by_cases heq : i = tid.id
    · subst heq
      rw [List.getElem?_set_self (by simpa using hi), Option.some.injEq] at ha
      rw [List.getElem?_set_self (by rw [← hR.len_eq]; simpa using hi), Option.some.injEq] at hb
      subst a b; exact hTR
    · rw [List.getElem?_set_ne (Ne.symm heq)] at ha hb
      exact hR.task_rel i (by simpa using hi) a b ha hb⟩

private theorem wrapStateRel_setTask_sameShared {csW csO : ConcState} (hR : WrapStateRel csW csO)
    {tid : TaskId} {tsW tsO : TaskStatus} (hTR : WrapTaskRel tsW tsO) :
    WrapStateRel (csW.setTask tid tsW) (csO.setTask tid tsO) := by
  have h := wrapStateRel_setTask hR (tid := tid) (sh := csO.shared) hTR
  simpa [ConcState.setTask, hR.shared_eq] using h

private theorem wrapStateRel_setTask_left {csW csO : ConcState} (hR : WrapStateRel csW csO)
    {tid : TaskId} {tsW tsO : TaskStatus} (hO : csO.tasks[tid.id]? = some tsO) (hTR : WrapTaskRel tsW tsO) :
    WrapStateRel (csW.setTask tid tsW) csO :=
  ⟨hR.shared_eq, by simp [ConcState.setTask, hR.len_eq], fun i hi a b ha hb => by
    simp only [ConcState.setTask] at hi ha
    by_cases heq : i = tid.id
    · subst heq; rw [List.getElem?_set_self (by simpa using hi), Option.some.injEq] at ha; rw [hO, Option.some.injEq] at hb; subst a b; exact hTR
    · rw [List.getElem?_set_ne (Ne.symm heq)] at ha; exact hR.task_rel i (by simpa using hi) a b ha hb⟩

private theorem wrapStateRel_spawnTasks {csW csO : ConcState} (hR : WrapStateRel csW csO)
    {sh : RuntimeState} {tid : TaskId} {kW kO : List KontFrame} {envW envO : Env}
    {wsW wsO : List TaskStatus} (hWLen : wsW.length = wsO.length)
    (hWRel : ∀ j < wsW.length, ∀ a b, wsW[j]? = some a → wsO[j]? = some b → WrapTaskRel a b)
    (hK : WrapKontRel kW kO) :
    let (cW, sW) := ({ csW with shared := sh } : ConcState).spawnTasks wsW
    let (cO, sO) := ({ csO with shared := sh } : ConcState).spawnTasks wsO
    WrapStateRel (sW.setTask tid (.returnOk (.joinLoop cW envW :: kW)))
      (sO.setTask tid (.returnOk (.joinLoop cO envO :: kO))) := by
  dsimp only [ConcState.spawnTasks]
  have hChildEq : ((List.range wsW.length).map fun k => (⟨csW.tasks.length + k⟩ : TaskId)) =
      ((List.range wsO.length).map fun k => (⟨csO.tasks.length + k⟩ : TaskId)) := by rw [hWLen, hR.len_eq]
  have hBase : WrapStateRel { tasks := csW.tasks ++ wsW, shared := sh } { tasks := csO.tasks ++ wsO, shared := sh } :=
    ⟨rfl, by simp [hR.len_eq, hWLen], fun i hi a b ha hb => by
      by_cases hlt : i < csW.tasks.length
      · rw [List.getElem?_append_left hlt] at ha; rw [List.getElem?_append_left (hR.len_eq ▸ hlt)] at hb
        exact hR.task_rel i hlt a b ha hb
      · have hge : csW.tasks.length ≤ i := Nat.le_of_not_lt hlt
        rw [List.getElem?_append_right hge] at ha; rw [List.getElem?_append_right (hR.len_eq ▸ hge), ← hR.len_eq] at hb
        exact hWRel (i - csW.tasks.length) (by simp at hi; omega) a b ha hb⟩
  exact wrapStateRel_setTask_sameShared hBase (.returnOk (hChildEq ▸ .joinLoop _ envW envO hK))

private theorem not_isClosureStmt_of_noClosures {s : Stmt} (h : stmtHasNoClosures s = true) :
    isClosureStmt s = false := by
  cases s with
  | letStmt _ _ isCl _ _ => cases isCl <;> simp [stmtHasNoClosures, isClosureStmt] at h ⊢
  | _ => rfl

private theorem wrapParallelClosures_not_closure {inScope : List Var} {s : Stmt} (h : stmtHasNoClosures s = true) :
    isClosureStmt (wrapParallelClosures inScope s) = false := by
  cases s with
  | letStmt _ _ isCl _ _ => cases isCl <;> simp [stmtHasNoClosures, wrapParallelClosures, isClosureStmt] at h ⊢
  | loop _ _ _ _ _ => unfold wrapParallelClosures; dsimp only; split <;> rfl
  | _ => rfl

private theorem initWorkerTask_of_not_closure (env : Env) {s : Stmt} (ex? : Option Var)
    (h : isClosureStmt s = false) : initWorkerTask env s ex? = (s, env) := by
  cases s with
  | letStmt _ _ isCl _ _ => cases isCl <;> simp [isClosureStmt, initWorkerTask] at h ⊢
  | _ => rfl

private theorem wrap_eq_loop_inv {inScope : List Var} {s : Stmt} {sym : Var} {mw : Expr}
    {bounds : IntervalExpr} {step? : Option Expr} {bodyW : Stmt}
    (h : .loop sym mw bounds step? bodyW = wrapParallelClosures inScope s) :
    ∃ body, s = .loop sym mw bounds step? body ∧
      bodyW = (if isStaticSerial mw || isClosureStmt body then wrapParallelClosures (sym :: inScope) body
        else let b' := wrapParallelClosures (sym :: inScope) body
             let fvs := (stmtFreeVars body).eraseDups.filter (fun v => v ∈ sym :: inScope)
             .letStmt (fvs.map fun v => (v, .var v)) b' true false (some (stmtMaxVarId b'))) := by
  cases s <;> try (simp only [wrapParallelClosures] at h; cases h)
  rename_i s' m' b' st' bd'
  rw [wrapParallelClosures] at h; dsimp only at h
  split_ifs at h with hCond
  · injection h with h1 h2 h3 h4 h5; subst h1 h2 h3 h4
    exact ⟨bd', rfl, by simp only [hCond, ↓reduceIte, h5]⟩
  · injection h with h1 h2 h3 h4 h5; subst h1 h2 h3 h4
    exact ⟨bd', rfl, by simp only [hCond, Bool.false_eq_true, ↓reduceIte, h5]⟩

private theorem wrap_getO {csW csO : ConcState} (hRel : WrapStateRel csW csO)
    {tid : TaskId} {tsW : TaskStatus} (hW : csW.tasks[tid.id]? = some tsW) :
    ∃ tsO, csO.tasks[tid.id]? = some tsO ∧ WrapTaskRel tsW tsO := by
  have hlt := (List.getElem?_eq_some_iff.mp hW).1
  have hltO : tid.id < csO.tasks.length := hRel.len_eq ▸ hlt
  exact ⟨csO.tasks[tid.id], List.getElem?_eq_getElem hltO, hRel.task_rel tid.id hlt _ _ hW (List.getElem?_eq_getElem hltO)⟩

private theorem wrap_getO_ret {csW csO : ConcState} (hRel : WrapStateRel csW csO)
    {tid : TaskId} {kW : List KontFrame} (hW : csW.tasks[tid.id]? = some (.returnOk kW)) :
    ∃ kO, csO.tasks[tid.id]? = some (.returnOk kO) ∧ WrapKontRel kW kO := by
  obtain ⟨tsO, hO, hTR⟩ := wrap_getO hRel hW
  match hTR with | .returnOk hK => exact ⟨_, hO, hK⟩

private theorem wrap_getO_fail {csW csO : ConcState} (hRel : WrapStateRel csW csO)
    {tid : TaskId} {code : Int} {kW : List KontFrame} (hW : csW.tasks[tid.id]? = some (.unwindFail code kW)) :
    ∃ kO, csO.tasks[tid.id]? = some (.unwindFail code kO) ∧ WrapKontRel kW kO := by
  obtain ⟨tsO, hO, hTR⟩ := wrap_getO hRel hW
  match hTR with | .unwindFail _ hK => exact ⟨_, hO, hK⟩

private theorem wrap_getO_running_nonLet {csW csO : ConcState} (hRel : WrapStateRel csW csO)
    {tid : TaskId} {sW : Stmt} {envW : Env} {kW : List KontFrame}
    (hW : csW.tasks[tid.id]? = some (.running sW envW kW))
    (hNotLet : ∀ a b c d e, sW ≠ .letStmt a b c d e) :
    ∃ inScope s envO kO, csO.tasks[tid.id]? = some (.running s envO kO) ∧
      sW = wrapParallelClosures inScope s ∧ stmtHasNoClosures s = true ∧
      EnvDom envO inScope ∧ EnvAgreeOn (stmtFreeVars s) envW envO ∧ WrapKontRel kW kO := by
  obtain ⟨tsO, hO, hTR⟩ := wrap_getO hRel hW
  match hTR with
  | .runningClosure _ _ _ _ _ _ _ hEq _ _ _ _ _ _ => exact absurd hEq (hNotLet _ _ _ _ _)
  | .running inScope _ s _ envO hEq hNC hD hAg hK => exact ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩

private theorem wrap_getO_running_let {csW csO : ConcState} (hRel : WrapStateRel csW csO)
    {tid : TaskId} {lets : List (Var × Expr)} {bodyW : Stmt} {isCl isCo : Bool} {maxS : Option Nat}
    {envW : Env} {kW : List KontFrame}
    (hW : csW.tasks[tid.id]? = some (.running (.letStmt lets bodyW isCl isCo maxS) envW kW)) :
    (∃ inScope body envO kO, csO.tasks[tid.id]? = some (.running (.letStmt lets body isCl isCo maxS) envO kO) ∧
      isCl = false ∧ bodyW = wrapParallelClosures (lets.map Prod.fst ++ inScope) body ∧
      stmtHasNoClosures body = true ∧ EnvDom envO inScope ∧
      EnvAgreeOn (exprLetsFreeVars lets (stmtFreeVars body)) envW envO ∧ WrapKontRel kW kO) ∨
    (∃ (inScope fvs : List Var) (s : Stmt) (envO : Env) (kO : List KontFrame), csO.tasks[tid.id]? = some (.running s envO kO) ∧
      lets = fvs.map (fun v => (v, Expr.var v)) ∧ bodyW = wrapParallelClosures inScope s ∧
      isCl = true ∧ isCo = false ∧ stmtHasNoClosures s = true ∧ EnvDom envO inScope ∧
      EnvAgreeOn (stmtFreeVars s) envW envO ∧
      (∀ v ∈ fvs, v ∈ stmtFreeVars s ∧ v ∈ inScope) ∧ (∀ v ∈ stmtFreeVars s, v ∈ inScope → v ∈ fvs) ∧
      WrapKontRel kW kO) := by
  obtain ⟨tsO, hO, hTR⟩ := wrap_getO hRel hW
  match hTR with
  | .runningClosure inScope fvs _ s _ envO _ hEq hNC hD hAg hFvsIn hFvsCov hK =>
    injection hEq with h1 h2 h3 h4 _
    exact Or.inr ⟨inScope, fvs, s, envO, _, hO, h1, h2, h3, h4, hNC, hD, hAg, hFvsIn, hFvsCov, hK⟩
  | .running inScope _ s _ envO hEq hNC hD hAg hK =>
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    rename_i body'
    simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC
    cases isCl with
    | true => simp at hNC
    | false =>
      simp only [stmtFreeVars, Bool.false_eq_true, ↓reduceIte] at hAg
      exact Or.inl ⟨inScope, body', envO, _, hO, rfl, rfl, hNC.2, hD, hAg, hK⟩

private theorem isStaticSerial_const_ne_one {n : Int} (h : n ≠ 1) : isStaticSerial (.const n) = false := by
  cases n with
  | ofNat k => cases k with
    | zero => rfl
    | succ m => cases m with | zero => exact absurd rfl h | succ _ => rfl
  | negSucc _ => rfl

private theorem wrap_step_loop_parallel_aux {rtEnv : RuntimeOpEnv} {csW csO : ConcState}
    (hRel : WrapStateRel csW csO) {tid : TaskId} {envW : Env} {kW : List KontFrame}
    {sym : Var} {mw : Expr} {bounds : IntervalExpr} {step? : Option Expr} {bodyW : Stmt}
    {maxWorkers stepVal : Int} {iv : Interval} {sh₁ sh₂ sh₃ : RuntimeState} {iters : List Int}
    (hW : csW.tasks[tid.id]? = some (.running (.loop sym mw bounds step? bodyW) envW kW))
    (hMW : evalIntExpr rtEnv.exprFns csW.isTaskDone envW csW.shared mw = .ok (maxWorkers, sh₁))
    (hB : evalIntervalExpr rtEnv.exprFns csW.isTaskDone envW sh₁ bounds = .ok (iv, sh₂))
    (hSt : evalOptIntExpr rtEnv.exprFns csW.isTaskDone envW sh₂ step? 1 = .ok (stepVal, sh₃))
    (hIt : loopIters iv stepVal = some iters)
    (hPar : maxWorkers > 1) (hLen : iters.length > 1) :
    ∃ csO', ConcSteps rtEnv csO csO' ∧
      WrapStateRel (spawnParallelLoop csW sh₃ tid envW kW sym bodyW iters) csO' := by
  have hTD := wrapStateRel_isTaskDone hRel; have hSh := hRel.shared_eq
  obtain ⟨inScope, s, envO, kO, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
  obtain ⟨body, rfl, hBodyEq⟩ := wrap_eq_loop_inv hEq
  simp only [stmtHasNoClosures] at hNC
  simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hMW; rw [hTD] at hB hSt
  refine ⟨_, .single (.step_loop_parallel hO
    (evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hMW)
    (evalIntervalExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hB)
    (evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hSt) hIt hPar hLen), ?_⟩
  unfold spawnParallelLoop
  have hNotCl := not_isClosureStmt_of_noClosures hNC
  have hNotSS : isStaticSerial mw = false := by
    cases mw with
    | const n => simp [evalIntExpr, evalExpr] at hMW; rcases hMW with ⟨rfl, _⟩; exact isStaticSerial_const_ne_one (by omega)
    | _ => rfl
  simp only [hNotSS, hNotCl, Bool.or_self, Bool.false_eq_true, ↓reduceIte] at hBodyEq
  rw [hBodyEq, initWorkerTask_of_not_closure envO (some sym) hNotCl]
  have hAgB := envAgreeOn_append_right hAg
  set fvs := (stmtFreeVars body).eraseDups.filter (fun v => v ∈ sym :: inScope)
  have hMapFst : (fvs.map fun v => (v, Expr.var v)).map Prod.fst = fvs := by simp [List.map_map, Function.comp_def]
  simp only [initWorkerTask, hMapFst]
  refine wrapStateRel_spawnTasks hRel (by simp) (fun j hj a b ha hb => ?_) hK
  simp only [List.length_map] at hj; rw [List.getElem?_map, List.getElem?_eq_getElem hj, Option.map_some, Option.some.injEq] at ha hb
  subst a b
  refine .running (sym :: inScope) _ body _ _ rfl hNC (envDom_set hD sym (.int _)) (fun v hv => ?_) .nil
  by_cases hvs : v = sym
  · subst hvs; simp [Env.set]
  · simp only [Env.set, beq_false_of_ne hvs, Env.restrict]
    have hVInBody : v ∈ (stmtFreeVars body).filter (· != sym) := List.mem_filter.mpr ⟨hv, bne_iff_ne.mpr hvs⟩
    by_cases hIn : v ∈ inScope
    · have hMemCap : v ∈ fvs.filter (fun w => some sym != some w) :=
        List.mem_filter.mpr ⟨List.mem_filter.mpr ⟨List.mem_eraseDups.mpr hv, decide_eq_true_eq.mpr (List.mem_cons_of_mem _ hIn)⟩, by simp [Ne.symm hvs]⟩
      simp [hMemCap, hAgB v hVInBody]
    · have hNone : envO v = none := Option.eq_none_iff_forall_ne_some.mpr fun _ h => hIn ((hD v).mp (by simp [h]))
      by_cases hM : v ∈ fvs.filter (fun w => some sym != some w) <;> simp [hM, hAgB v hVInBody, hNone]

private theorem wrap_step_async_aux {rtEnv : RuntimeOpEnv} {csW csO : ConcState}
    (hRel : WrapStateRel csW csO) {tid : TaskId} {envW : Env} {kW : List KontFrame}
    {sym? : Option Var} {taskW bodyW : Stmt}
    (hW : csW.tasks[tid.id]? = some (.running (.async sym? taskW bodyW) envW kW)) :
    ∃ csO', ConcSteps rtEnv csO csO' ∧
      WrapStateRel (spawnAsyncTask csW tid envW kW sym? taskW bodyW) csO' := by
  have hSh := hRel.shared_eq
  obtain ⟨inScope, s, envO, kO, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
  cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
  rename_i task body
  simp only [stmtHasNoClosures, Bool.and_eq_true] at hNC; simp only [stmtFreeVars] at hAg
  refine ⟨_, .single (.step_async hO), ?_⟩
  unfold spawnAsyncTask ConcState.spawnTask; dsimp only
  rw [initWorkerTask_of_not_closure _ none (wrapParallelClosures_not_closure hNC.1),
      initWorkerTask_of_not_closure _ none (not_isClosureStmt_of_noClosures hNC.1),
      initWorkerTask_of_not_closure _ none (wrapParallelClosures_not_closure hNC.2),
      initWorkerTask_of_not_closure _ none (not_isClosureStmt_of_noClosures hNC.2)]
  have hBase : WrapStateRel { csW with tasks := csW.tasks ++ [.running (wrapParallelClosures inScope task) envW []] }
      { csO with tasks := csO.tasks ++ [.running task envO []] } :=
    ⟨hSh, by simp [hRel.len_eq], fun i hi a b ha hb => by
      by_cases hlt : i < csW.tasks.length
      · rw [List.getElem?_append_left hlt] at ha; rw [List.getElem?_append_left (hRel.len_eq ▸ hlt)] at hb
        exact hRel.task_rel i hlt a b ha hb
      · have heq : i = csW.tasks.length := by simp at hi; omega
        subst heq; rw [List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at ha
        rw [hRel.len_eq, List.getElem?_append_right le_rfl, Nat.sub_self, List.getElem?_cons_zero, Option.some.injEq] at hb
        subst a b; exact .running inScope _ task envW envO rfl hNC.1 hD (envAgreeOn_append_left hAg) .nil⟩
  have hChId : (⟨csW.tasks.length⟩ : TaskId) = ⟨csO.tasks.length⟩ := congrArg TaskId.mk hRel.len_eq
  cases sym? with
  | none =>
    exact wrapStateRel_setTask_sameShared hBase (.running inScope _ body envW envO rfl hNC.2 hD (envAgreeOn_append_right hAg) (hChId ▸ .joinAsync _ envW envO hK))
  | some v =>
    exact wrapStateRel_setTask_sameShared hBase (.running (v :: inScope) _ body _ _ rfl hNC.2 (envDom_set hD v (.task _))
      (hChId ▸ envAgreeOn_set v (.task _) (envAgreeOn_append_right hAg)) (hChId ▸ .joinAsync _ envW envO hK))

/-- Single-step stuttering simulation: every `ConcStep` of a closure-wrapped state maps to
    0 or 1 `ConcStep` of the original state, preserving `WrapStateRel`. -/
theorem wrapParallelClosures_concStep_sim {rtEnv : RuntimeOpEnv} {csW csW' csO : ConcState}
    (hRel : WrapStateRel csW csO) (hStep : ConcStep rtEnv csW csW') :
    ∃ csO', ConcSteps rtEnv csO csO' ∧ WrapStateRel csW' csO' := by
  have hTD := wrapStateRel_isTaskDone hRel
  have hSh := hRel.shared_eq
  cases hStep with
  | ret_done hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .nil => exact ⟨_, .single (.ret_done hO), wrapStateRel_setTask_sameShared hRel (.done 0)⟩
  | ret_seq_nil hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .seq _ _ ss _ _ hEq _ _ _ hKR =>
      cases ss with | nil => exact ⟨_, .single (.ret_seq_nil hO), wrapStateRel_setTask_sameShared hRel (.returnOk hKR)⟩ | cons _ _ => simp [wrapParallelClosuresList] at hEq
  | ret_seq_cons hW =>
    rename_i tid sW restW envW kW
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .seq inScope _ ss _ envO hEq hNC hD hAg hKR =>
      cases ss with
      | nil => simp [wrapParallelClosuresList] at hEq
      | cons s rest =>
        simp only [wrapParallelClosuresList, List.cons.injEq] at hEq; simp only [stmtListFreeVars] at hAg; simp only [stmtListHasNoClosures, Bool.and_eq_true] at hNC
        exact ⟨_, .single (.ret_seq_cons hO), wrapStateRel_setTask_sameShared hRel
          (.running inScope _ s envW envO hEq.1 hNC.1 hD (envAgreeOn_append_left hAg) (.seq inScope _ rest envW envO hEq.2 hNC.2 hD (envAgreeOn_append_right hAg) hKR))⟩
  | ret_restoreEnv hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .extraRestoreEnv _ hKR => exact ⟨csO, .refl, wrapStateRel_setTask_left hRel hO (.returnOk hKR)⟩
    | .restoreEnv _ _ hKR => exact ⟨_, .single (.ret_restoreEnv hO), wrapStateRel_setTask_sameShared hRel (.returnOk hKR)⟩
  | ret_freeOnExit hW =>
    rename_i tid aid savedW kW
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .freeOnExit _ _ _ hKR =>
      exact ⟨_, .single (.ret_freeOnExit hO),
        by simpa [ConcState.freeOnShared, ConcState.setTask, hSh] using
          wrapStateRel_setTask hRel (tid := tid) (sh := { csO.shared with heap := csO.shared.heap.freeIfAlive aid }) (.returnOk hKR)⟩
  | ret_loopNext_nil hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .loopNext _ _ _ _ _ _ _ _ _ _ _ _ hKR => exact ⟨_, .single (.ret_loopNext_nil hO), wrapStateRel_setTask_sameShared hRel (.returnOk hKR)⟩
  | ret_loopNext_cons hW =>
    rename_i tid sym i rest bodyW envW kW
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .loopNext inScope _ mw _ _ body _ envO hEqB hNC hD hAg hKR =>
      have hDi := envDom_set hD sym (.int i); have hAgi := envAgreeOn_set sym (.int i) hAg
      have hKNext := WrapKontRel.loopNext inScope sym mw rest bodyW body envW envO hEqB hNC hD hAg hKR
      split at hEqB
      · exact ⟨_, .single (.ret_loopNext_cons hO), wrapStateRel_setTask_sameShared hRel (.running (sym :: inScope) bodyW body _ _ hEqB hNC hDi hAgi hKNext)⟩
      · exact ⟨_, .single (.ret_loopNext_cons hO), wrapStateRel_setTask_sameShared hRel
          (.runningClosure (sym :: inScope) ((stmtFreeVars body).eraseDups.filter (fun v => v ∈ sym :: inScope)) bodyW body _ _ _ hEqB hNC hDi hAgi
            (fun v hv => let h := List.mem_filter.mp hv; ⟨List.mem_eraseDups.mp h.1, decide_eq_true_eq.mp h.2⟩)
            (fun v hv hm => List.mem_filter.mpr ⟨List.mem_eraseDups.mpr hv, decide_eq_true_eq.mpr hm⟩) hKNext)⟩
  | ret_joinLoop hW hAll =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .joinLoop _ _ _ hKR =>
      rw [wrapStateRel_allDone hRel] at hAll; refine ⟨_, .single (.ret_joinLoop hO hAll), ?_⟩
      rw [wrapStateRel_firstFailureCode hRel]; split
      · exact wrapStateRel_setTask_sameShared hRel (.returnOk hKR)
      · exact wrapStateRel_setTask_sameShared hRel (.unwindFail _ hKR)
  | ret_joinAsync hW hCode =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_ret hRel hW; match hK with
    | .joinAsync _ _ _ hKR =>
      rw [wrapStateRel_taskReturnCode? hRel] at hCode; refine ⟨_, .single (.ret_joinAsync hO hCode), ?_⟩
      split
      · exact wrapStateRel_setTask_sameShared hRel (.returnOk hKR)
      · exact wrapStateRel_setTask_sameShared hRel (.unwindFail _ hKR)
  | fail_done hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_fail hRel hW; match hK with
    | .nil => exact ⟨_, .single (.fail_done hO), wrapStateRel_setTask_sameShared hRel (.done _)⟩
  | fail_skip_seq hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_fail hRel hW; match hK with
    | .seq _ _ _ _ _ _ _ _ _ hKR => exact ⟨_, .single (.fail_skip_seq hO), wrapStateRel_setTask_sameShared hRel (.unwindFail _ hKR)⟩
  | fail_skip_restoreEnv hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_fail hRel hW; match hK with
    | .extraRestoreEnv _ hKR => exact ⟨csO, .refl, wrapStateRel_setTask_left hRel hO (.unwindFail _ hKR)⟩
    | .restoreEnv _ _ hKR => exact ⟨_, .single (.fail_skip_restoreEnv hO), wrapStateRel_setTask_sameShared hRel (.unwindFail _ hKR)⟩
  | fail_skip_loopNext hW =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_fail hRel hW; match hK with
    | .loopNext _ _ _ _ _ _ _ _ _ _ _ _ hKR => exact ⟨_, .single (.fail_skip_loopNext hO), wrapStateRel_setTask_sameShared hRel (.unwindFail _ hKR)⟩
  | fail_freeOnExit hW =>
    rename_i tid code aid savedW kW
    obtain ⟨kO, hO, hK⟩ := wrap_getO_fail hRel hW; match hK with
    | .freeOnExit _ _ _ hKR =>
      exact ⟨_, .single (.fail_freeOnExit hO),
        by simpa [ConcState.freeOnShared, ConcState.setTask, hSh] using
          wrapStateRel_setTask hRel (tid := tid) (sh := { csO.shared with heap := csO.shared.heap.freeIfAlive aid }) (.unwindFail code hKR)⟩
  | fail_joinLoop hW hAll =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_fail hRel hW; match hK with
    | .joinLoop _ _ _ hKR =>
      rw [wrapStateRel_allDone hRel] at hAll
      exact ⟨_, .single (.fail_joinLoop hO hAll), wrapStateRel_setTask_sameShared hRel (.unwindFail _ hKR)⟩
  | fail_joinAsync hW hCode =>
    obtain ⟨kO, hO, hK⟩ := wrap_getO_fail hRel hW; match hK with
    | .joinAsync _ _ _ hKR =>
      rw [wrapStateRel_taskReturnCode? hRel] at hCode
      exact ⟨_, .single (.fail_joinAsync hO hCode), wrapStateRel_setTask_sameShared hRel (.unwindFail _ hKR)⟩
  | step_nop hW =>
    obtain ⟨_, s, _, _, hO, hEq, _, _, _, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    exact ⟨_, .single (.step_nop hO), wrapStateRel_setTask_sameShared hRel (.returnOk hK)⟩
  | step_block hW =>
    rename_i tid stmtsW envW kW
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    exact ⟨_, .single (.step_block hO), wrapStateRel_setTask_sameShared hRel (.returnOk (.seq inScope _ _ envW envO rfl hNC hD hAg hK))⟩
  | step_call_ok hW hIn hOut hSc hOp hCb =>
    obtain ⟨_, s, _, _, hO, hEq, _, _, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hSc
    exact ⟨_, .single (.step_call_ok hO (lookupBuffers_agreeOn (envAgreeOn_append_left (envAgreeOn_append_left hAg)) ▸ hIn)
      (lookupBuffers_agreeOn (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hOut)
      (evalIntExprList_agreeOn_freeVars (envAgreeOn_append_right hAg) ▸ hSc) hOp hCb), wrapStateRel_setTask hRel (.returnOk hK)⟩
  | step_call_fail hW hIn hOut hSc hOp hCb hNe =>
    obtain ⟨_, s, _, _, hO, hEq, _, _, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hSc
    exact ⟨_, .single (.step_call_fail hO (lookupBuffers_agreeOn (envAgreeOn_append_left (envAgreeOn_append_left hAg)) ▸ hIn)
      (lookupBuffers_agreeOn (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hOut)
      (evalIntExprList_agreeOn_freeVars (envAgreeOn_append_right hAg) ▸ hSc) hOp hCb hNe), wrapStateRel_setTask hRel (.unwindFail _ hK)⟩
  | step_copy hW hSrc hDst hPad hExec =>
    rename_i tid envW kW copyOp src srcX dst dstX pad? _ _ _ _
    obtain ⟨_, s, _, _, hO, hEq, _, _, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hExec
    refine ⟨_, .single (.step_copy hO ((agreeOn_lookupBuf_iff (hAg _ (List.mem_append_left _ (List.mem_append_left _ List.mem_cons_self)))).mp hSrc)
      ((agreeOn_lookupBuf_iff (hAg _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_cons_of_mem _ List.mem_cons_self))))).mp hDst)
      ?_ (execCopyStmt_agreeOn_freeVars (envAgreeOn_append_right hAg) ▸ hExec)), wrapStateRel_setTask hRel (.returnOk hK)⟩
    cases pad? with
    | none => exact hPad
    | some pv => obtain ⟨pb, hPb, rfl⟩ := hPad; exact ⟨pb, (agreeOn_lookupBuf_iff (hAg pv (List.mem_append_left _ (List.mem_append_right _ List.mem_cons_self)))).mp hPb, rfl⟩
  | step_let hW hLets =>
    rename_i tid envW env1 kW lets bodyW isCl isCo maxS sh1
    rcases wrap_getO_running_let hRel hW with
      ⟨inScope, body', envO, kO, hO, rfl, hBodyEq, hNC, hD, hAg, hK⟩ |
      ⟨inScope, fvs, s, envO, kO, hO, rfl, rfl, rfl, rfl, hNC, hD, hAg, hFvsIn, hFvsCov, hK⟩
    · rw [hTD, hSh] at hLets; obtain ⟨envO', hLetsO, hAg'⟩ := evalLetExprBindings_agreeOn_freeVars hAg hLets
      exact ⟨_, .single (.step_let hO hLetsO),
        wrapStateRel_setTask hRel (by simpa [applyLetEnv] using WrapTaskRel.running (lets.map Prod.fst ++ inScope) _ body' _ envO' hBodyEq hNC (evalLetExprBindings_dom hD hLetsO) hAg' (.restoreEnv envW envO hK))⟩
    · have hBound : ∀ v ∈ fvs, (envW v).isSome = true := fun v hv => by rw [hAg v (hFvsIn v hv).1]; exact (hD v).mpr (hFvsIn v hv).2
      have hId := evalLetExprBindings_identity_vars (fnEnv := rtEnv.exprFns) (td := csW.isTaskDone) (st := csW.shared) hBound
      rw [hId, Except.ok.injEq, Prod.mk.injEq] at hLets; rcases hLets with ⟨rfl, rfl⟩
      have hMapFst : (fvs.map fun v => (v, Expr.var v)).map Prod.fst = fvs := by simp [List.map_map, Function.comp_def]
      exact ⟨csO, .refl, by simpa [applyLetEnv, hMapFst, ConcState.setTask] using wrapStateRel_setTask_left hRel hO (.running inScope _ s (envW.restrict fvs) envO rfl hNC hD (restrict_agreeOn_of_envDom hD hAg hFvsCov) (.extraRestoreEnv envW hK))⟩
  | step_loop_serial hW hMW hB hSt hIt hSer =>
    rename_i tid envW kW sym mw bounds step? bodyW _ _ _ _ _ _ _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    obtain ⟨body, rfl, hBodyEq⟩ := wrap_eq_loop_inv hEq
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hMW; rw [hTD] at hB hSt
    exact ⟨_, .single (.step_loop_serial hO
      (evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hMW)
      (evalIntervalExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hB)
      (evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hSt) hIt hSer),
      wrapStateRel_setTask hRel (.returnOk (.loopNext inScope sym mw _ bodyW body envW envO hBodyEq hNC hD (envAgreeOn_append_right hAg) hK))⟩
  | step_loop_parallel hW hMW hB hSt hIt hPar hLen => exact wrap_step_loop_parallel_aux hRel hW hMW hB hSt hIt hPar hLen
  | step_allocate_ok hW hES hDs hGe hExt hAl =>
    rename_i tid envW kW sym storage esE dims bodyW _ _ _ _ _ _ _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hES; rw [hTD] at hDs
    exact ⟨_, .single (.step_allocate_ok hO (evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left hAg)) ▸ hES)
      (evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hDs) hGe hExt hAl),
      wrapStateRel_setTask hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ (envAgreeOn_append_right hAg)) (.freeOnExit _ envW envO hK))⟩
  | step_allocate_fail hW hES hDs hBad =>
    obtain ⟨_, s, _, _, hO, hEq, _, _, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hES; rw [hTD] at hDs
    exact ⟨_, .single (.step_allocate_fail hO (evalIntExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left hAg)) ▸ hES)
      (evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hDs) hBad), wrapStateRel_setTask hRel (.unwindFail (-1) hK)⟩
  | step_makeBuffer_ok hW hES hBase hDs hBld hVal =>
    rename_i tid envW kW sym base? es? dims bodyW _ _ _ _ _ _ _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hES; rw [hTD] at hDs
    refine ⟨_, .single (.step_makeBuffer_ok hO (evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hES)
      ?_ (evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hDs) hBld hVal),
      wrapStateRel_setTask hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ (envAgreeOn_append_right hAg)) (.restoreEnv envW envO hK))⟩
    cases base? with
    | none => exact hBase
    | some be => obtain ⟨bv, hE, rfl⟩ := hBase; rw [hTD] at hE; exact ⟨bv, evalExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hE, rfl⟩
  | step_makeBuffer_fail hW hES hBase hDs hBld hVal =>
    rename_i tid envW kW sym base? es? dims bodyW _ _ _ _ _ _ _
    obtain ⟨_, s, _, _, hO, hEq, _, _, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hES; rw [hTD] at hDs
    refine ⟨_, .single (.step_makeBuffer_fail hO (evalOptIntExpr_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hES)
      ?_ (evalDimExprs_agreeOn_freeVars (envAgreeOn_append_right (envAgreeOn_append_left hAg)) ▸ hDs) hBld hVal), wrapStateRel_setTask hRel (.unwindFail (-1) hK)⟩
    cases base? with
    | none => exact hBase
    | some be => obtain ⟨bv, hE, rfl⟩ := hBase; rw [hTD] at hE; exact ⟨bv, evalExpr_agreeOn_freeVars (envAgreeOn_append_left (envAgreeOn_append_left (envAgreeOn_append_left hAg))) ▸ hE, rfl⟩
  | step_cloneBuffer hW hL =>
    rename_i tid envW kW sym src bodyW _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg
    exact ⟨_, .single (.step_cloneBuffer hO ((agreeOn_lookupBuf_iff (hAg _ List.mem_cons_self)).mp hL)),
      wrapStateRel_setTask_sameShared hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ fun v hv => hAg v (List.mem_cons_of_mem _ hv)) (.restoreEnv envW envO hK))⟩
  | step_cropBuffer hW hL hEv =>
    rename_i tid envW kW sym src bounds bodyW _ _ _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hEv
    exact ⟨_, .single (.step_cropBuffer hO ((agreeOn_lookupBuf_iff (hAg _ (List.mem_append_left _ List.mem_cons_self))).mp hL)
      (evalOptIntervalList_agreeOn_freeVars (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv))) ▸ hEv)),
      wrapStateRel_setTask hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ (envAgreeOn_append_right hAg)) (.restoreEnv envW envO hK))⟩
  | step_cropDim hW hL hEv =>
    rename_i tid envW kW sym src dim bounds bodyW _ _ _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hEv
    exact ⟨_, .single (.step_cropDim hO ((agreeOn_lookupBuf_iff (hAg _ (List.mem_append_left _ List.mem_cons_self))).mp hL)
      (evalIntervalExprWithDefault_agreeOn_freeVars (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv))) ▸ hEv)),
      wrapStateRel_setTask hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ (envAgreeOn_append_right hAg)) (.restoreEnv envW envO hK))⟩
  | step_sliceBuffer hW hL hEv =>
    rename_i tid envW kW sym src atE bodyW _ _ _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hEv
    exact ⟨_, .single (.step_sliceBuffer hO ((agreeOn_lookupBuf_iff (hAg _ (List.mem_append_left _ List.mem_cons_self))).mp hL)
      (evalOptIntExprList_agreeOn_freeVars (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv))) ▸ hEv)),
      wrapStateRel_setTask hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ (envAgreeOn_append_right hAg)) (.restoreEnv envW envO hK))⟩
  | step_sliceDim hW hL hEv =>
    rename_i tid envW kW sym src dim atE bodyW _ _ _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hEv
    exact ⟨_, .single (.step_sliceDim hO ((agreeOn_lookupBuf_iff (hAg _ (List.mem_append_left _ List.mem_cons_self))).mp hL)
      (evalIntExpr_agreeOn_freeVars (fun v hv => hAg v (List.mem_append_left _ (List.mem_cons_of_mem _ hv))) ▸ hEv)),
      wrapStateRel_setTask hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ (envAgreeOn_append_right hAg)) (.restoreEnv envW envO hK))⟩
  | step_transpose hW hL =>
    rename_i tid envW kW sym src dims bodyW _
    obtain ⟨inScope, s, envO, _, hO, hEq, hNC, hD, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg
    exact ⟨_, .single (.step_transpose hO ((agreeOn_lookupBuf_iff (hAg _ List.mem_cons_self)).mp hL)),
      wrapStateRel_setTask_sameShared hRel (.running (sym :: inScope) _ _ _ _ rfl hNC (envDom_set hD _ _) (envAgreeOn_set _ _ fun v hv => hAg v (List.mem_cons_of_mem _ hv)) (.restoreEnv envW envO hK))⟩
  | step_async hW => exact wrap_step_async_aux hRel hW
  | step_check_pass hW hEv hTr =>
    obtain ⟨_, s, _, _, hO, hEq, _, _, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hEv
    exact ⟨_, .single (.step_check_pass hO (evalExpr_agreeOn_freeVars hAg ▸ hEv) hTr), wrapStateRel_setTask hRel (.returnOk hK)⟩
  | step_check_fail hW hEv hFa =>
    obtain ⟨_, s, _, _, hO, hEq, _, _, hAg, hK⟩ := wrap_getO_running_nonLet hRel hW (by intro _ _ _ _ _ h; cases h)
    cases s <;> (simp only [wrapParallelClosures] at hEq; first | cases hEq | split_ifs at hEq)
    simp only [stmtFreeVars] at hAg; rw [hTD, hSh] at hEv
    exact ⟨_, .single (.step_check_fail hO (evalExpr_agreeOn_freeVars hAg ▸ hEv) hFa), wrapStateRel_setTask hRel (.unwindFail 1 hK)⟩

/-- Multi-step concurrent simulation for `wrapParallelClosures`. -/
theorem wrapParallelClosures_concSteps_sim {rtEnv : RuntimeOpEnv} {csW csW' csO : ConcState}
    (hRel : WrapStateRel csW csO) (hSteps : ConcSteps rtEnv csW csW') :
    ∃ csO', ConcSteps rtEnv csO csO' ∧ WrapStateRel csW' csO' := by
  induction hSteps with
  | refl => exact ⟨csO, .refl, hRel⟩
  | tail _ hStep ih =>
    obtain ⟨csO₁, hStepsO₁, hRel₁⟩ := ih
    obtain ⟨csO₂, hStepsO₂, hRel₂⟩ := wrapParallelClosures_concStep_sim hRel₁ hStep
    exact ⟨csO₂, hStepsO₁.trans hStepsO₂, hRel₂⟩

/-- Top-level concurrent soundness of `wrapPipelineClosures`: every terminating concurrent
    execution of `wrapPipelineClosures pipe` produces a valid concurrent execution of `pipe`
    with the identical `EvalOutcome`. -/
theorem wrapPipelineClosures_conc_sound {rtEnv : RuntimeOpEnv} {pipe : Pipeline}
    (hNoCl : stmtHasNoClosures pipe.body = true)
    {argVals : List Int} {inBufs outBufs : List BufferVal} {st₀ : RuntimeState} {out : EvalOutcome}
    (hConc : ConcEvalPipeline rtEnv (wrapPipelineClosures pipe) argVals inBufs outBufs st₀ out) :
    ConcEvalPipeline rtEnv pipe argVals inBufs outBufs st₀ out := by
  obtain ⟨hA, hI, hO, csEndW, code, hStepsW, hRootW, hAllDoneW, hOutW⟩ := hConc
  have hInitRel : WrapStateRel (initConcPipeline (wrapPipelineClosures pipe) argVals inBufs outBufs st₀)
      (initConcPipeline pipe argVals inBufs outBufs st₀) :=
    ⟨rfl, rfl, fun i hi a b ha hb => by
      simp only [initConcPipeline, List.length_singleton] at hi
      obtain rfl : i = 0 := by omega
      simp only [initConcPipeline, List.getElem?_cons_zero, Option.some.injEq] at ha hb; subst a b
      exact .running (pipe.args ++ pipe.inputs ++ pipe.outputs) _ pipe.body _ _ rfl hNoCl
        (envDom_setupPipelineEnv pipe argVals inBufs outBufs hA hI hO) (fun _ _ => rfl) .nil⟩
  obtain ⟨csEndO, hStepsO, hEndRel⟩ := wrapParallelClosures_concSteps_sim hInitRel hStepsW
  have h0Lt : 0 < csEndW.tasks.length := (List.getElem?_eq_some_iff.mp hRootW).1
  have h0LtO : 0 < csEndO.tasks.length := hEndRel.len_eq ▸ h0Lt
  have hRootTR := hEndRel.task_rel 0 h0Lt _ _ hRootW (List.getElem?_eq_getElem h0LtO)
  have hRootO : csEndO.tasks[0]? = some (.done code) := by
    rw [List.getElem?_eq_getElem h0LtO]; generalize hE : csEndO.tasks[0] = ts0 at hRootTR; cases hRootTR; rfl
  refine ⟨hA, hI, hO, csEndO, code, hStepsO, hRootO, fun ts hts => ?_, hEndRel.shared_eq ▸ hOutW⟩
  obtain ⟨k, hk, rfl⟩ := List.getElem_of_mem hts
  have hkW : k < csEndW.tasks.length := hEndRel.len_eq.symm ▸ hk
  obtain ⟨c, hc⟩ := hAllDoneW csEndW.tasks[k] (List.getElem_mem hkW)
  have hTR := hEndRel.task_rel k hkW _ _ (by rw [List.getElem?_eq_getElem hkW, hc]) (List.getElem?_eq_getElem hk)
  generalize hE : csEndO.tasks[k] = tsk at hTR; cases hTR; exact ⟨c, rfl⟩

end ConcSound

end Slinky.Builder
