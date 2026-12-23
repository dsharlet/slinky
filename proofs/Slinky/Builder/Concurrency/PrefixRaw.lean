/-
Unwinding `PrefixEval` through `makeLoop`, buffer declarations, loop crops, and semaphore
initialization, yielding `RawLoopMatch` for any non-serial loop reached in `emitRawPipeline`.
-/

module

public import Slinky.Builder.Concurrency.PrefixEval
public import Slinky.Builder.Concurrency.SemReset
public import Slinky.Builder.Soundness.TopLevel

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Pure-Sequential & Check-Wrapper `PrefixEval` Utilities -/

theorem prefixEval_pureSeq_sub {rtEnv : RuntimeOpEnv} {target : Stmt} {envT : Env}
    {stT : RuntimeState} {s : Stmt} {env : Env} {st : RuntimeState}
    (hP : stmtIsPureSeq s = true) (hPre : PrefixEval rtEnv target envT stT s env st) :
    stmtIsPureSeq target = true := by
  induction hPre with
  | here => exact hP
  | @block _ pre s₀ post _ _ _ hEq _ _ ih =>
    subst hEq; rw [stmtIsPureSeq_block] at hP
    exact ih (stmtListIsPureSeq_iff.mp hP s₀ (by simp))
  | let_stmt _ _ ih => rw [stmtIsPureSeq_let, Bool.and_eq_true] at hP; exact ih hP.2
  | loop _ _ _ _ _ _ ih => rw [stmtIsPureSeq_loop] at hP; simp_bool at hP; exact ih hP.2
  | allocate _ _ _ _ _ _ ih => rw [stmtIsPureSeq_allocate] at hP; simp_bool at hP; exact ih hP.2
  | makeBuffer _ _ _ _ _ _ ih => rw [stmtIsPureSeq_makeBuffer] at hP; simp_bool at hP; exact ih hP.2
  | cloneBuffer _ _ ih => exact ih hP
  | cropBuffer _ _ _ ih => rw [stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at hP; exact ih hP.2
  | cropDim _ _ _ ih => rw [stmtIsPureSeq_cropDim, Bool.and_eq_true] at hP; exact ih hP.2
  | sliceBuffer _ _ _ ih => rw [stmtIsPureSeq_sliceBuffer, Bool.and_eq_true] at hP; exact ih hP.2
  | sliceDim _ _ _ ih => rw [stmtIsPureSeq_sliceDim, Bool.and_eq_true] at hP; exact ih hP.2
  | transpose _ _ ih => exact ih hP

private theorem stmtIsPureSeq_mkBlock_imp {xs : List Stmt} (h : stmtIsPureSeq (Stmt.mkBlock xs) = true) :
    ∀ s ∈ xs, stmtIsPureSeq s = true := by
  set flat := xs.flatMap fun | .nop => [] | .block ys => ys | s => [s]
  have hFlat : ∀ u ∈ flat, stmtIsPureSeq u = true := by
    unfold Stmt.mkBlock at h
    change stmtIsPureSeq (match flat with | [] => .nop | [s] => s | ys => .block ys) = true at h
    cases hF : flat with
    | nil => intro _ hu; simp at hu
    | cons a rs =>
      cases rs with
      | nil =>
        rw [hF] at h; intro u hu
        rw [List.mem_singleton] at hu; subst u; exact h
      | cons b bs =>
        rw [hF] at h; intro u hu
        exact stmtListIsPureSeq_iff.mp h u hu
  intro s hs
  cases s with
  | nop => rfl
  | block ys =>
    rw [stmtIsPureSeq_block, stmtListIsPureSeq_iff]
    intro y hy; exact hFlat y (List.mem_flatMap.mpr ⟨.block ys, hs, hy⟩)
  | _ => exact hFlat _ (List.mem_flatMap.mpr ⟨_, hs, by simp⟩)

private theorem stmtIsPureSeq_emitBufferDecl_imp {al : AliasedPipeline} {n : BufferNode} {body : Stmt}
    (h : stmtIsPureSeq (emitBufferDecl al n body) = true) : stmtIsPureSeq body = true := by
  have hCl : ∀ {s}, stmtIsPureSeq (match n.uncroppedSym with | some u => .cloneBuffer u n.sym s | none => s) = true →
      stmtIsPureSeq s = true := by
    intro s hs; cases hU : n.uncroppedSym with
    | none => simpa [hU] using hs
    | some _ => simp only [hU, stmtIsPureSeq_cloneBuffer] at hs; exact hs
  unfold emitBufferDecl at h; dsimp only at h
  cases hP : al.forest.parentOf? n.sym with
  | none =>
    rw [hP] at h; dsimp only at h
    cases hSh : al.forest.sharedSym? n.sym with
    | none =>
      rw [hSh] at h; simp only [stmtIsPureSeq_allocate] at h; simp_bool at h; exact hCl h.2
    | some _ =>
      rw [hSh] at h; simp only [stmtIsPureSeq_allocate, stmtIsPureSeq_cropBuffer] at h; simp_bool at h; exact hCl h.2.2
  | some pr =>
    rw [hP] at h; dsimp only at h
    cases hK : pr.2.emitKind with
    | cropOnly nc =>
      rw [hK] at h; cases nc with
      | true => simp only [↓reduceIte, stmtIsPureSeq_cloneBuffer] at h; exact hCl h
      | false => simp only [Bool.false_eq_true, ↓reduceIte, stmtIsPureSeq_cropBuffer] at h; simp_bool at h; exact hCl h.2
    | sliceView sl =>
      rw [hK] at h; cases hTmp : al.forest.viewTmpSym? n.sym with
      | none => rw [hTmp] at h; simp only [stmtIsPureSeq_sliceBuffer] at h; simp_bool at h; exact hCl h.2
      | some _ => rw [hTmp] at h; simp only [stmtIsPureSeq_sliceBuffer, stmtIsPureSeq_cropBuffer] at h; simp_bool at h; exact hCl h.2.2
    | transposeView perm nc =>
      rw [hK] at h; cases nc with
      | true => simp only [↓reduceIte, stmtIsPureSeq_transpose] at h; exact hCl h
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at h
        cases hTmp : al.forest.viewTmpSym? n.sym with
        | none => rw [hTmp] at h; simp only [stmtIsPureSeq_transpose] at h; exact hCl h
        | some _ => rw [hTmp] at h; simp only [stmtIsPureSeq_transpose, stmtIsPureSeq_cropBuffer] at h; simp_bool at h; exact hCl h.2
    | shiftedMakeBuffer offs inh =>
      rw [hK] at h; simp only [stmtIsPureSeq_makeBuffer] at h; simp_bool at h; exact hCl h.2

theorem stmtIsPureSeq_syncLoop_false {al : AliasedPipeline} {fuel : Nat} {r : LoopRef}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {sci : ScopeConcInfo} {semSym : Var}
    (hS : 2 ≤ sci.syncStages) (hSLe : sci.syncStages ≤ (al.ap.resolved.scopeItems r).length) :
    stmtIsPureSeq (.loop sa.loopVar sci.effectiveMaxWorkers sfi.loopBounds (some sa.step)
      ((al.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
      (emitLoopCrops al r
        ((sortNodesByAliasDepth al.forest (scopeOwnedNodes al.ap r)).foldr (emitBufferDecl al)
          (Stmt.mkBlock (((partitionSyncStages sci.syncStages ((al.ap.resolved.scopeItems r).map (scopeItemFn al fuel))).zipIdx).map
            fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)))))) = false := by
  by_contra hT; simp only [Bool.not_eq_false] at hT
  rw [stmtIsPureSeq_loop] at hT; simp_bool at hT
  have h1 : ∀ (cs : List (Var × Nat)) {b}, stmtIsPureSeq (cs.foldr (fun (buf, dim) acc =>
      .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) b) = true →
      stmtIsPureSeq b = true := fun cs => by
    induction cs with | nil => exact id | cons _ _ ih => intro b h; rw [List.foldr_cons, stmtIsPureSeq_cropDim, Bool.and_eq_true] at h; exact ih h.2
  have h2 : ∀ (ns : List BufferNode) {b}, stmtIsPureSeq (ns.foldr (fun n acc =>
      if al.isExtReadOnlyRoot n.sym then acc
      else match al.folded.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) b) = true →
      stmtIsPureSeq b = true := fun ns => by
    induction ns with
    | nil => exact id
    | cons n _ ih =>
      intro b h; rw [List.foldr_cons] at h
      cases hRo : al.isExtReadOnlyRoot n.sym <;> simp only [hRo, Bool.false_eq_true, ↓reduceIte] at h
      · cases hCB : al.folded.curBoundsAt r n.sym with
        | none => rw [hCB] at h; exact ih h
        | some _ => rw [hCB, stmtIsPureSeq_cropBuffer, Bool.and_eq_true] at h; exact ih h.2
      · exact ih h
  have h3 : ∀ (ns : List BufferNode) {b}, stmtIsPureSeq (ns.foldr (emitBufferDecl al) b) = true →
      stmtIsPureSeq b = true := fun ns => by
    induction ns with | nil => exact id | cons _ _ ih => intro b h; exact ih (stmtIsPureSeq_emitBufferDecl_imp h)
  have hB0 := h3 _ (h2 _ (h1 _ hT.2))
  have hLen : (partitionSyncStages sci.syncStages ((al.ap.resolved.scopeItems r).map (scopeItemFn al fuel))).length = sci.syncStages :=
    partitionSyncStages_length (by omega) (by simp [hSLe])
  have hPos : 0 < ((partitionSyncStages sci.syncStages ((al.ap.resolved.scopeItems r).map (scopeItemFn al fuel))).zipIdx).length := by
    simp [hLen]; omega
  have hMem0 : emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages 0
      ((partitionSyncStages sci.syncStages ((al.ap.resolved.scopeItems r).map (scopeItemFn al fuel)))[0]'(by omega)) ∈
      (((partitionSyncStages sci.syncStages ((al.ap.resolved.scopeItems r).map (scopeItemFn al fuel))).zipIdx).map
        fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs) := by
    refine List.mem_map.mpr ⟨(_, 0), ?_, rfl⟩
    have := List.getElem_mem hPos
    simpa [List.getElem_zipIdx] using this
  have hStg := stmtIsPureSeq_mkBlock_imp hB0 _ hMem0
  unfold emitSyncStage at hStg
  have hW := stmtIsPureSeq_mkBlock_imp hStg _ (List.mem_append_left _ (List.mem_append_left _ List.mem_cons_self))
  simp [stmtIsPureSeq, isPureExpr, isPureIntrinsic] at hW

theorem prefixEval_wrapChecks_loop {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} {cs : List Stmt} {body : Stmt} {env : Env} {st : RuntimeState}
    (hChks : ∀ s ∈ cs, ∃ c, s = .check c ∧ isPureExpr c = true)
    (hPre : PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
      (if cs.isEmpty then body else Stmt.mkBlock (cs ++ [body])) env st) :
    EvalStmts rtEnv env st cs (.ok st) ∧
    PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT body env st := by
  cases hEmp : cs.isEmpty with
  | true =>
    simp only [hEmp, ↓reduceIte] at hPre
    rw [List.isEmpty_iff.mp hEmp]; exact ⟨.nil _ _, hPre⟩
  | false =>
    simp only [hEmp, Bool.false_eq_true, ↓reduceIte] at hPre
    obtain ⟨pre, s₀, post, st₁, hEq, hPreEv, hSub⟩ :=
      prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) hPre
    cases post with
    | nil =>
      have hSnoc := List.append_inj_right' hEq rfl
      have hPreEq := List.append_inj_left' hEq rfl
      simp only [List.cons.injEq, and_true] at hSnoc; subst s₀; subst pre
      obtain ⟨rfl, _⟩ := evalStmts_checks_sound hChks hPreEv
      exact ⟨hPreEv, hSub⟩
    | cons y ys =>
      exfalso
      have hLen := congrArg List.length hEq; simp at hLen
      have hPreLt : pre.length < cs.length := by omega
      have hGet := congrArg (fun l => l[pre.length]?) hEq
      simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero,
        List.getElem?_append_left hPreLt] at hGet
      obtain ⟨c, hc, _⟩ := hChks _ (List.mem_of_getElem? hGet)
      rw [hc] at hSub; cases hSub

theorem evalStmt_wrapChecks_nop {rtEnv : RuntimeOpEnv} {env : Env} {cs : List Stmt} {st : RuntimeState}
    (hCs : EvalStmts rtEnv env st cs (.ok st)) :
    EvalStmt rtEnv env st (if cs.isEmpty then .nop else Stmt.mkBlock (cs ++ [.nop])) (.ok st) := by
  cases hEmp : cs.isEmpty with
  | true => simp only [↓reduceIte]; exact .nop env st
  | false =>
    simp only [Bool.false_eq_true, ↓reduceIte]
    exact evalStmt_mkBlock_ok_snoc_iff.mpr ⟨st, hCs, .nop env st⟩

private theorem prefixEval_emitCopyEdge_loop_false {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} {al : AliasedPipeline} {copyOp : Option CopyOpId}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {pad? : Option Var} {env : Env} {st : RuntimeState}
    (h : PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
      (emitCopyEdge al copyOp o sinp pad?) env st) : False := by
  unfold emitCopyEdge at h; dsimp only at h
  split at h
  · cases h with | cropBuffer _ _ h =>
    split at h
    · cases h with | cropBuffer _ _ h => split at h <;> [(cases h with | sliceBuffer _ _ h => cases h); cases h]
    · split at h <;> [(cases h with | sliceBuffer _ _ h => cases h); cases h]
  · split at h
    · cases h with | cropBuffer _ _ h => split at h <;> [(cases h with | sliceBuffer _ _ h => cases h); cases h]
    · split at h <;> [(cases h with | sliceBuffer _ _ h => cases h); cases h]

private theorem prefixEval_emitFunc_loop_false {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} {al : AliasedPipeline} {sf : SanitizedFunc} {env : Env} {st : RuntimeState}
    (h : PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (emitFunc al sf) env st) : False := by
  unfold emitFunc at h
  cases hK : sf.orig.kind with
  | call _ _ _ => rw [hK] at h; cases h
  | copy copyOp isPadded =>
    rw [hK] at h; dsimp only at h
    cases hO : sf.orig.outputs with
    | nil => rw [hO] at h; cases h
    | cons o rest =>
      cases rest with
      | cons _ _ => rw [hO] at h; cases h
      | nil =>
        rw [hO] at h; dsimp only at h
        cases isPadded with
        | true =>
          simp only [↓reduceIte] at h
          cases hIn : sf.inputs with
          | nil => rw [hIn] at h; cases h
          | cons a r1 =>
            cases r1 with
            | nil => rw [hIn] at h; cases h
            | cons b r2 =>
              cases r2 with
              | nil => rw [hIn] at h; exact prefixEval_emitCopyEdge_loop_false h
              | cons _ _ => rw [hIn] at h; cases h
        | false =>
          simp only [Bool.false_eq_true, ↓reduceIte] at h
          obtain ⟨_, s₀, _, _, hEq, _, hSub⟩ :=
            prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) h
          have hMem : s₀ ∈ (sf.inputs.zipIdx).filterMap fun (sinp, idx) =>
              if al.forest.isEliminatedEdge sf.orig.id idx then none else some (emitCopyEdge al copyOp o sinp none) := by
            rw [hEq]; simp
          obtain ⟨⟨sinp, idx⟩, _, hFm⟩ := List.mem_filterMap.mp hMem
          cases hEl : al.forest.isEliminatedEdge sf.orig.id idx <;> simp [hEl] at hFm
          subst s₀; exact prefixEval_emitCopyEdge_loop_false hSub

/-! ### Section 2: Declaration, Crop, and Sync-Buffer Prefix Entry Helpers -/

private theorem prefixEval_emitBufferDecl_to_declPath {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} {al : AliasedPipeline} {n : BufferNode} {body : Stmt}
    {env : Env} {st : RuntimeState}
    (hP : PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (emitBufferDecl al n body) env st) :
    ∃ envIn stIn,
      DeclPath rtEnv body envIn stIn (emitBufferDecl al n body) env st ∧
      PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT body envIn stIn := by
  have hCl : ∀ {e s}, PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
      (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) e s →
      ∃ envIn stIn,
        DeclPath rtEnv body envIn stIn (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) e s ∧
        PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT body envIn stIn := by
    intro e s h
    cases hU : n.uncroppedSym with
    | none => simp only [hU] at h ⊢; exact ⟨e, s, .here, h⟩
    | some u =>
      simp only [hU] at h ⊢
      cases h with | cloneBuffer hL hB => exact ⟨_, _, .cloneBuffer hL .here, hB⟩
  unfold emitBufferDecl at hP ⊢; dsimp only at hP ⊢
  cases hPar : al.forest.parentOf? n.sym with
  | none =>
    simp only [hPar] at hP ⊢
    cases hSh : al.forest.sharedSym? n.sym with
    | none =>
      simp only [hSh] at hP ⊢; cases hP with | allocate hEs hDs hGe hExt hAl hB =>
        obtain ⟨eI, sI, hD, hSub⟩ := hCl hB
        exact ⟨eI, sI, .allocate hEs hDs hGe hExt hAl hD, hSub⟩
    | some sh =>
      simp only [hSh] at hP ⊢; cases hP with | allocate hEs hDs hGe hExt hAl hC =>
        cases hC with | cropBuffer hL hEv hB =>
          obtain ⟨eI, sI, hD, hSub⟩ := hCl hB
          exact ⟨eI, sI, .allocate hEs hDs hGe hExt hAl (.cropBuffer hL hEv hD), hSub⟩
  | some pr =>
    simp only [hPar] at hP ⊢
    cases hK : pr.2.emitKind with
    | cropOnly nc =>
      simp only [hK] at hP ⊢; cases nc with
      | true =>
        simp only [↓reduceIte] at hP ⊢
        cases hP with | cloneBuffer hL hB =>
          obtain ⟨eI, sI, hD, hSub⟩ := hCl hB; exact ⟨eI, sI, .cloneBuffer hL hD, hSub⟩
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hP ⊢
        cases hP with | cropBuffer hL hEv hB =>
          obtain ⟨eI, sI, hD, hSub⟩ := hCl hB; exact ⟨eI, sI, .cropBuffer hL hEv hD, hSub⟩
    | sliceView sl =>
      simp only [hK] at hP ⊢; cases hTmp : al.forest.viewTmpSym? n.sym with
      | none =>
        simp only [hTmp] at hP ⊢; cases hP with | sliceBuffer hL hEv hB =>
          obtain ⟨eI, sI, hD, hSub⟩ := hCl hB; exact ⟨eI, sI, .sliceBuffer hL hEv hD, hSub⟩
      | some tmp =>
        simp only [hTmp] at hP ⊢; cases hP with | sliceBuffer hL hEv hC =>
          cases hC with | cropBuffer hL2 hEv2 hB =>
            obtain ⟨eI, sI, hD, hSub⟩ := hCl hB
            exact ⟨eI, sI, .sliceBuffer hL hEv (.cropBuffer hL2 hEv2 hD), hSub⟩
    | transposeView perm nc =>
      simp only [hK] at hP ⊢; cases nc with
      | true =>
        simp only [↓reduceIte] at hP ⊢; cases hP with | transpose hL hB =>
          obtain ⟨eI, sI, hD, hSub⟩ := hCl hB; exact ⟨eI, sI, .transpose hL hD, hSub⟩
      | false =>
        simp only [Bool.false_eq_true, ↓reduceIte] at hP ⊢
        cases hTmp : al.forest.viewTmpSym? n.sym with
        | none =>
          simp only [hTmp] at hP ⊢; cases hP with | transpose hL hB =>
            obtain ⟨eI, sI, hD, hSub⟩ := hCl hB; exact ⟨eI, sI, .transpose hL hD, hSub⟩
        | some tmp =>
          simp only [hTmp] at hP ⊢; cases hP with | transpose hL hC =>
            cases hC with | cropBuffer hL2 hEv2 hB =>
              obtain ⟨eI, sI, hD, hSub⟩ := hCl hB
              exact ⟨eI, sI, .transpose hL (.cropBuffer hL2 hEv2 hD), hSub⟩
    | shiftedMakeBuffer offs inh =>
      simp only [hK] at hP ⊢; cases hP with | makeBuffer hEs hBase hDs hBld hVal hB =>
        obtain ⟨eI, sI, hD, hSub⟩ := hCl hB
        exact ⟨eI, sI, .makeBuffer hEs hBase hDs hBld hVal hD, hSub⟩

private theorem declPath_trans {rtEnv : RuntimeOpEnv} {s₁ s₂ s₃ : Stmt}
    {e₁ e₂ e₃ : Env} {st₁ st₂ st₃ : RuntimeState}
    (h12 : DeclPath rtEnv s₂ e₂ st₂ s₁ e₁ st₁) (h23 : DeclPath rtEnv s₃ e₃ st₃ s₂ e₂ st₂) :
    DeclPath rtEnv s₃ e₃ st₃ s₁ e₁ st₁ := by
  induction h12 with
  | here => exact h23
  | allocate h1 h2 h3 h4 h5 _ ih => exact .allocate h1 h2 h3 h4 h5 ih
  | makeBuffer h1 h2 h3 h4 h5 _ ih => exact .makeBuffer h1 h2 h3 h4 h5 ih
  | cloneBuffer h1 _ ih => exact .cloneBuffer h1 ih
  | cropBuffer h1 h2 _ ih => exact .cropBuffer h1 h2 ih
  | sliceBuffer h1 h2 _ ih => exact .sliceBuffer h1 h2 ih
  | transpose h1 _ ih => exact .transpose h1 ih

private theorem prefixEval_foldr_emitBufferDecl_to_declPath {rtEnv : RuntimeOpEnv}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} {al : AliasedPipeline} {body : Stmt} :
    ∀ (nodes : List BufferNode) {env : Env} {st : RuntimeState},
      PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
        (nodes.foldr (emitBufferDecl al) body) env st →
      ∃ envIn stIn,
        DeclPath rtEnv body envIn stIn (nodes.foldr (emitBufferDecl al) body) env st ∧
        PrefixEval rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT body envIn stIn
  | [], env, st, hP => ⟨env, st, .here, hP⟩
  | n :: rest, _, _, hP => by
    obtain ⟨e1, s1, hD1, hSub1⟩ := prefixEval_emitBufferDecl_to_declPath hP
    obtain ⟨e2, s2, hD2, hSub2⟩ := prefixEval_foldr_emitBufferDecl_to_declPath rest hSub1
    exact ⟨e2, s2, declPath_trans hD1 hD2, hSub2⟩

private theorem loopCrops_enter_prefix {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis}
    (hFind : ctx.ap.findScope? r = some sa) {i step : Int} {body : Stmt}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} :
    ∀ (crops : List (Var × Nat)) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ p ∈ crops, p ∈ ctx.ap.resolved.loopCrops r) → (crops.map Prod.fst).Nodup → (∀ p ∈ crops, p.1 ∉ cropped) →
      EnterLoopInv ctx r i step parEnv env parLive live done st cropped →
      PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
        (crops.foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc) body) env st →
      ∃ env' live', EnterLoopInv ctx r i step parEnv env' parLive live' done st (crops.map Prod.fst ++ cropped) ∧
        PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT body env' st
  | [], _, env, _, live, _, _, _, _, _, _, hEnt, hP => ⟨env, live, by simpa using hEnt, hP⟩
  | (buf, dim) :: rest, _, env, _, _, _, st, _, hSub, hNd, hNotIn, hEnt, hP => by
    obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hEnt.hr1 hEnt.hrLt hFind
    obtain ⟨_, _, hLk, hEnt1⟩ := hEnt.cropDimStep hFind (hSub _ List.mem_cons_self) (hNotIn _ List.mem_cons_self)
    have hTileEv : ∀ defIv, evalIntervalExprWithDefault ctx.rtEnv.exprFns (fun _ => true) env st
        ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ defIv = .ok (⟨i, i + step - 1⟩, st) := by
      rw [ctx.hRef.exprFns_eq]; exact (evalTileInterval_ok hScV.step_safe.1 (hScV.loopVar_eq.symm ▸ hEnt.hLV) (hEnt.hStep sa hFind).1).1
    cases hP with | cropDim hLk' hEvIv hSubB =>
      rw [hLk] at hLk'; rw [hTileEv _] at hEvIv; peel_monad at hLk' hEvIv; rcases hEvIv with ⟨rfl, rfl⟩; subst hLk'
      have hNotInR : ∀ p ∈ rest, p.1 ∉ buf :: _ := fun p hp hMem => by
        rcases List.mem_cons.mp hMem with rfl | hOld
        · exact (List.nodup_cons.mp hNd).1 (List.mem_map.mpr ⟨p, hp, rfl⟩)
        · exact hNotIn p (List.mem_cons_of_mem _ hp) hOld
      obtain ⟨env', live', hEnt', hB'⟩ :=
        loopCrops_enter_prefix hFind rest (fun p hp => hSub p (List.mem_cons_of_mem _ hp))
          (List.nodup_cons.mp hNd).2 hNotInR hEnt1 hSubB
      exact ⟨env', live', hEnt'.congr_cropped fun _ => by simp [or_left_comm], hB'⟩

private theorem emitLoopCrops_enter_prefix {ctx : SimCtx} {r : LoopRef} {iterVal stepVal : Int}
    {sa : ScopeAnalysis} (hFind : ctx.ap.findScope? r = some sa) {body : Stmt}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState} :
    ∀ (nodes : List BufferNode) {parEnv env : Env} {parLive live : LiveMap}
      {done : DonePred} {st : RuntimeState} {cropped : List Var},
      (∀ n ∈ nodes, n ∈ loopCropNodes ctx.ap r) → (nodes.map (·.sym)).Nodup → (∀ n ∈ nodes, n.sym ∉ cropped) →
      EnterLoopInv ctx r iterVal stepVal parEnv env parLive live done st cropped →
      PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
        (nodes.foldr (fun n acc => if ctx.al.isExtReadOnlyRoot n.sym then acc
          else match ctx.fp.curBoundsAt r n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc) body) env st →
      ∃ env' live', EnterLoopInv ctx r iterVal stepVal parEnv env' parLive live' done st (nodes.map (·.sym) ++ cropped) ∧
        PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT body env' st
  | [], _, env, _, live, _, _, _, _, _, _, hEnt, hP => ⟨env, live, by simpa using hEnt, hP⟩
  | n :: rest, _, _, _, _, _, _, _, hSub, hNd, hNotIn, hEnt, hP => by
    have hnMemLC := hSub n List.mem_cons_self
    obtain ⟨hbMem, hbSym, _⟩ := mem_nodes_spec_buf ctx.ha (List.mem_filter.mp hnMemLC).1
    have hNotInR : ∀ m ∈ rest, m.sym ∉ n.sym :: _ := fun m hm hMem => by
      rcases List.mem_cons.mp hMem with hEq | hOld
      · exact (List.nodup_cons.mp hNd).1 (List.mem_map.mpr ⟨m, hm, hEq⟩)
      · exact hNotIn m (List.mem_cons_of_mem _ hm) hOld
    cases hRo : ctx.al.isExtReadOnlyRoot n.sym with
    | true =>
      simp only [List.foldr_cons, hRo, ↓reduceIte] at hP
      obtain ⟨e', l', hE', hB'⟩ := emitLoopCrops_enter_prefix hFind rest
        (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) (List.nodup_cons.mp hNd).2 hNotInR
        (hEnt.skipExtReadOnlyStep hnMemLC hRo) hP
      exact ⟨e', l', hE'.congr_cropped fun _ => by simp [or_left_comm], hB'⟩
    | false =>
      obtain ⟨_, curBox, _, hCurB, _, _, _, hCurSafe, _⟩ := ctx.hf.bounds_complete r hEnt.hrLt n.expr hbMem
      simp only [List.foldr_cons, hRo, Bool.false_eq_true, ↓reduceIte, hbSym ▸ hCurB] at hP
      cases hP with | cropBuffer hLk hEvList hSubB =>
        obtain ⟨hEvPure, rfl⟩ := (evalOptIntervalList_of_pure_ok_iff (boxSafe_true_of_foldScope hCurSafe)).mp hEvList
        obtain ⟨_, _, hLk1, hEnt1⟩ := hEnt.cropBufStep hFind hnMemLC hRo (hNotIn n List.mem_cons_self) (hbSym ▸ hCurB) (ctx.hRef.exprFns_eq ▸ hEvPure)
        rw [hLk1, Option.some.injEq] at hLk; subst hLk
        obtain ⟨e', l', hE', hB'⟩ := emitLoopCrops_enter_prefix hFind rest
          (fun m hm => hSub m (List.mem_cons_of_mem _ hm)) (List.nodup_cons.mp hNd).2 hNotInR hEnt1 hSubB
        exact ⟨e', l', hE'.congr_cropped fun _ => by simp [or_left_comm], hB'⟩

private theorem evalIntervalExpr_of_pure_ok {fnEnv} {env : Env} {st st' : RuntimeState}
    {bounds : IntervalExpr} {iv : Interval}
    (hpBnd : ∀ e, (bounds.min = some e ∨ bounds.max = some e) → isPureExpr e = true)
    (h : evalIntervalExpr fnEnv (fun _ => true) env st bounds = .ok (iv, st')) :
    evalPureInterval fnEnv env bounds = .ok (some iv.min, some iv.max) ∧ st' = st := by
  unfold evalIntervalExpr at h; unfold evalPureInterval
  rcases bounds with ⟨lo?, hi?⟩; dsimp only at hpBnd h ⊢
  cases lo? with
  | none => cases hi? <;> cases h
  | some eMin =>
    cases hi? with
    | none => cases h
    | some eMax =>
      simp only [bind, Except.bind] at h
      split_ok h : evalIntExpr fnEnv (fun _ => true) env st eMin => ⟨lo, sLo⟩, h1
      obtain ⟨hP1, hEq1⟩ := (evalIntExpr_of_pure_ok_iff (hpBnd eMin (Or.inl rfl))).mp h1; subst sLo
      split_ok h : evalIntExpr fnEnv (fun _ => true) env st eMax => ⟨hi, sHi⟩, h2
      obtain ⟨hP2, hEq2⟩ := (evalIntExpr_of_pure_ok_iff (hpBnd eMax (Or.inr rfl))).mp h2; subst sHi
      peel_monad at h; rcases h with ⟨hIv, rfl⟩; subst hIv
      exact ⟨by simp [hP1, hP2, bind, Except.bind, Except.map], rfl⟩

private theorem prefixEval_syncInit_enter {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis}
    {sfi : ScopeFoldInfo} {sci : ScopeConcInfo} {semSym initVar : Var}
    {env loopEnv : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState} {loopStmt : Stmt}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState}
    (hMwNe : mwE ≠ Stmt.loopSerial)
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hSci : ctx.fp.findScopeConc? r = some sci)
    (hS : 2 ≤ sci.syncStages) (hSem : sci.semSym? = some semSym) (hInit : sci.semInitVar? = some initVar)
    (hNeVar : semSym ≠ initVar)
    (hAgLoop : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → loopEnv w = env w)
    (hStepPosFn : ∀ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → 0 < step)
    (hInvLoopOfLB : ∀ iv : Interval, evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some iv.min, some iv.max) →
      SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done st ∧
      (∀ mv, sfi.origMinVar? = some mv → loopEnv mv = some (.int iv.min)))
    (hPre : PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT
      (emitSyncBuffers sci sa sfi loopStmt) loopEnv st) :
    ∃ (lbLo lbHi stepVal : Int) (st_init : RuntimeState),
      let semId : AllocId := ⟨st.heap.allocs.length⟩
      let numVal : Int := slinkyDiv (lbHi - lbLo) stepVal
      let colMaxVal : Int := max numVal (-1)
      let env_alloc : Env := loopEnv.set semSym (.buf (mkSemBuf semId sci.syncStages colMaxVal))
      evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) ∧
      evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal ∧
      0 < stepVal ∧
      st_init.heap.allocs.length = st.heap.allocs.length + 1 ∧
      SimInv ctx (ctx.spec.loops.parentOf r) env_alloc live done st_init ∧
      SeqSemInv semId sci.syncStages numVal 0 st_init.sems ∧
      (∀ v info, live v = some info → ∀ id, info.rootBacking = .alloc id → id.id < semId.id) ∧
      (∀ mv, sfi.origMinVar? = some mv → env_alloc mv = some (.int lbLo)) ∧
      PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT loopStmt env_alloc st_init := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
  have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
  have hParLt := Nat.lt_trans (LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt) hrLt
  have hAg0Loop : ∀ w, OkVarAtScope ctx.spec ctx.ap.resolved ctx.ap.sanitizer 0 w → loopEnv w = env w := fun w hw0 =>
    hAgLoop w (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff ctx.hf).mpr hw0))
  obtain ⟨eMin, hEMin, eMax, hEMax⟩ : ∃ eMin, sfi.loopBounds.min = some eMin ∧ ∃ eMax, sfi.loopBounds.max = some eMax := by
    have hB := hSFV.loopBounds_bounded; simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at hB
    obtain ⟨⟨a, ha⟩, ⟨b, hb⟩⟩ := hB; exact ⟨a, ha, b, hb⟩
  have hpMin : isPureExpr eMin = true := (hSFV.loopBounds_safe.1 eMin hEMin).1
  have hpMax : isPureExpr eMax = true := (hSFV.loopBounds_safe.2 eMax hEMax).1
  have hpStep : isPureExpr sa.step = true := hScV.step_safe.1
  let numE := Expr.div (.sub eMax eMin) sa.step
  let colMaxE := Expr.max numE (.const (-1))
  have hpNum : isPureExpr numE = true := by simp [numE, Expr.div, Expr.sub, isPureExpr, hpMax, hpMin, hpStep]
  have hpColMax : isPureExpr colMaxE = true := by simp [colMaxE, Expr.max, isPureExpr, hpNum]
  unfold emitSyncBuffers at hPre
  simp only [hS, ↓reduceIte, hSem, hInit, hEMin, hEMax, Option.getD_some] at hPre
  cases hPre with | @allocate _ _ _ _ _ _ _ st₁ st₂ elemSize rawDims id semBuf hAlloc hEvEl hEvDims _ _ hAllocEqS hB =>
    have hEl : elemSize = 1 ∧ st₁ = st := by
      simp only [evalIntExpr, evalExpr, bind, Except.bind, Except.ok.injEq, Prod.mk.injEq] at hEvEl
      exact ⟨hEvEl.1.symm, hEvEl.2.symm⟩
    rcases hEl with ⟨rfl, hSt1⟩; subst st₁
    have hC0 : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st (.const 0) = .ok (0, st) := by
      simp [evalIntExpr, evalExpr, bind, Except.bind]
    have hCS : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st (.const (sci.syncStages : Int)) = .ok ((sci.syncStages : Int), st) := by
      simp [evalIntExpr, evalExpr, bind, Except.bind]
    have hCN : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st (.const (-(sci.syncStages : Int))) = .ok (-(sci.syncStages : Int), st) := by
      simp [evalIntExpr, evalExpr, bind, Except.bind]
    simp only [evalDimExprs, List.foldlM_cons, List.foldlM_nil, evalDimExpr, evalIntervalExpr, evalOptIntExpr,
      bind, Except.bind, pure, Except.pure, hC0, hCS, hCN] at hEvDims
    cases hEvCM : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st (((eMax.sub eMin).div sa.step).max (.const (-1))) with
    | error _ => rw [hEvCM] at hEvDims; cases hEvDims
    | ok pCM =>
      rw [hEvCM] at hEvDims
      rcases pCM with ⟨cmVal, cmSt⟩
      simp only [Except.ok.injEq, Prod.mk.injEq] at hEvDims
      rcases hEvDims with ⟨rfl, rfl⟩
      have hEvCM' : evalIntExpr ctx.opEnv.exprFns (fun _ => true) loopEnv st colMaxE = .ok (cmVal, cmSt) := by
        simpa [colMaxE, numE, ctx.hRef.exprFns_eq] using hEvCM
      obtain ⟨hEvColMax, hP2Eq⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hpColMax).mp hEvCM'
      subst cmSt
      simp only [colMaxE, numE, Expr.max, Expr.div, Expr.sub, evalPureInt, evalPureExpr, evalExpr,
        bind, Except.bind, Except.map] at hEvColMax
      cases hMx : evalExpr ctx.opEnv.exprFns (fun _ => false) loopEnv {} eMax with
      | error _ => simp [hMx] at hEvColMax
      | ok pMx =>
      simp only [hMx] at hEvColMax
      cases hMn : evalExpr ctx.opEnv.exprFns (fun _ => false) loopEnv pMx.2 eMin with
      | error _ => simp [hMn] at hEvColMax
      | ok pMn =>
      simp only [hMn] at hEvColMax
      cases hSubOp : evalBinOp .sub pMx.1 pMn.1 with
      | error _ => simp [hSubOp] at hEvColMax
      | ok vSub =>
      simp only [hSubOp] at hEvColMax
      cases hSt : evalExpr ctx.opEnv.exprFns (fun _ => false) loopEnv pMn.2 sa.step with
      | error _ => simp [hSt] at hEvColMax
      | ok pSt =>
      simp only [hSt] at hEvColMax
      cases hDivOp : evalBinOp .div vSub pSt.1 with
      | error _ => simp [hDivOp] at hEvColMax
      | ok vDiv =>
      simp only [hDivOp] at hEvColMax
      rcases pMx with ⟨vMx, sMx⟩; rcases pMn with ⟨vMn, sMn⟩; rcases pSt with ⟨vSt, sSt⟩
      dsimp only at hSubOp hDivOp hMn hSt
      cases vMx with | buf _ | ptr _ | task _ => simp [evalBinOp] at hSubOp | int lbHi =>
      cases vMn with | buf _ | ptr _ | task _ => simp [evalBinOp] at hSubOp | int lbLo =>
      cases vSt with | buf _ | ptr _ | task _ => simp [evalBinOp, evalIntBinOp] at hSubOp; subst vSub; simp [evalBinOp] at hDivOp | int stepVal =>
      have hEvMax : evalPureInt ctx.opEnv.exprFns loopEnv eMax = .ok lbHi :=
        evalPureInt_eq_ok_iff.mpr ((evalExpr_of_pure_ok_iff hpMax).mp hMx).1
      have hPMx2 : sMx = {} := ((evalExpr_of_pure_ok_iff hpMax).mp hMx).2; subst sMx
      have hEvMin : evalPureInt ctx.opEnv.exprFns loopEnv eMin = .ok lbLo :=
        evalPureInt_eq_ok_iff.mpr ((evalExpr_of_pure_ok_iff hpMin).mp hMn).1
      have hPMn2 : sMn = {} := ((evalExpr_of_pure_ok_iff hpMin).mp hMn).2; subst sMn
      have hEvStp : evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal :=
        evalPureInt_eq_ok_iff.mpr ((evalExpr_of_pure_ok_iff hpStep).mp hSt).1
      have hLB : evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi) := by
        simp [evalPureInterval, hEMin, hEMax, hEvMin, hEvMax, bind, Except.bind, Except.map]
      have hPos : 0 < stepVal := hStepPosFn stepVal ((evalPureInt_agreeOn_scope hScV.step_safe hAg0Loop).symm.trans hEvStp)
      have hCmEq : cmVal = max (slinkyDiv (lbHi - lbLo) stepVal) (-1) := by
        simp [evalBinOp, evalIntBinOp] at hSubOp; subst vSub
        simp [evalBinOp, evalIntBinOp] at hDivOp; subst vDiv
        simp [evalBinOp, evalIntBinOp] at hEvColMax; exact hEvColMax.symm
      rw [hCmEq] at hAllocEqS
      have hDrop : dropTrailingBroadcasts
          [{ min := 0, max := ↑sci.syncStages, stride := 1, foldFactor := DimVal.unfolded },
           { min := -↑sci.syncStages, max := max (slinkyDiv (lbHi - lbLo) stepVal) (-1), stride := 1, foldFactor := DimVal.unfolded }] =
          [{ min := 0, max := ↑sci.syncStages, stride := 1, foldFactor := DimVal.unfolded },
           { min := -↑sci.syncStages, max := max (slinkyDiv (lbHi - lbLo) stepVal) (-1), stride := 1, foldFactor := DimVal.unfolded }] := by
        simp [dropTrailingBroadcasts, DimVal.isBroadcast]
      simp only [List.nil_append, List.cons_append] at hAllocEqS
      rw [hDrop] at hAllocEqS; unfold Heap.alloc at hAllocEqS
      simp only [Prod.mk.injEq] at hAllocEqS; rcases hAllocEqS with ⟨rfl, rfl, rfl⟩
      set S := sci.syncStages
      set semId : AllocId := ⟨st.heap.allocs.length⟩
      set numVal := slinkyDiv (lbHi - lbLo) stepVal
      set colMaxVal := max numVal (-1)
      set env_alloc := loopEnv.set semSym (.buf (mkSemBuf semId S colMaxVal))
      set st_alloc : RuntimeState := { st with heap := ⟨st.heap.allocs ++ [Alloc.empty
        [{ min := 0, max := (S : Int), stride := 1, foldFactor := DimVal.unfolded },
         { min := -(S : Int), max := colMaxVal, stride := 1, foldFactor := DimVal.unfolded }] 1 .stack]⟩ }
      obtain ⟨hInvLoop, hBindOMVLoop⟩ := hInvLoopOfLB ⟨lbLo, lbHi⟩ hLB
      have hInvAlloc : SimInv ctx (ctx.spec.loops.parentOf r) env_alloc live done st_alloc :=
        hInvLoop.alloc_semSym hSci hSem _ _
      have hEvNumLoop : evalPureInt ctx.opEnv.exprFns loopEnv numE = .ok numVal := by
        have hEvSub : evalPureInt ctx.opEnv.exprFns loopEnv (.sub eMax eMin) = .ok (lbHi - lbLo) := by
          simpa [Expr.sub, evalIntBinOp] using evalPureInt_binOp (op := .sub) hpMin hEvMax hEvMin
        simpa [numE, Expr.div, evalIntBinOp] using evalPureInt_binOp (op := .div) hpStep hEvSub hEvStp
      have hEvNumAlloc : evalPureInt ctx.opEnv.exprFns env_alloc numE = .ok numVal := by
        have hSafeNum : ExprSafe (OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r)) numE := by
          have hMinS := hSFV.loopBounds_safe.1 eMin hEMin
          have hMaxS := hSFV.loopBounds_safe.2 eMax hEMax
          have hStpS : ExprSafe (OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r)) sa.step :=
            ⟨hScV.step_safe.1, hScV.step_safe.2.1, fun w hw => okVarAtFoldScope_mono ctx.ha.spec_eq
              (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff ctx.hf).mpr (hScV.step_safe.2.2 w hw))⟩
          exact ⟨hpNum, by simp [numE, Expr.div, Expr.sub, exprHasNoBufField, hMaxS.2.1, hMinS.2.1, hStpS.2.1],
            fun w hw => by
              simp only [numE, Expr.div, Expr.sub, exprMentionsVar, Bool.or_eq_true] at hw
              rcases hw with (h | h) | h <;> [exact hMaxS.2.2 w h; exact hMinS.2.2 w h; exact hStpS.2.2 w h]⟩
        exact (evalPureInt_agreeOn_foldScope hSafeNum fun w hw =>
          Env.set_ne loopEnv _ (semVar_ne_okVarAtFoldScope hSci (by simp [hSem]) hw)).trans hEvNumLoop
      have hLkSem : env_alloc.lookupBuf semSym = some (mkSemBuf semId S colMaxVal) := by
        simp [env_alloc, env_lookupBuf_set_same]
      let initU := (List.range S).map fun (s : Nat) =>
        Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])
      let initBP := (List.range S).map fun (j : Nat) =>
        Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])
      let initL : Stmt := .loop initVar (.const 1) ⟨some (.const 0), some numE⟩ (some (.const 1))
        (Stmt.mkBlock ((List.range (S + 1)).map fun (s : Nat) =>
          .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)])))
      obtain ⟨pre, s₀, post, st_init, hEq, hPreEv, hSub⟩ :=
        prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) hB
      have hInitNoLoop : ∀ u ∈ initU ++ initBP ++ [initL], ∀ e s,
          PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT u e s → False := by
        intro u hu e s hU
        rcases List.mem_append.mp hu with h12 | h3
        · rcases List.mem_append.mp h12 with h1 | h2
          · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h1; cases hU
          · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h2; cases hU
        · rw [List.mem_singleton] at h3; subst u; dsimp only [initL] at hU
          cases hU with
          | here => exact hMwNe rfl
          | loop _ _ _ _ _ hIB =>
            obtain ⟨_, sI, _, _, hEqI, _, hSubI⟩ := prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) hIB
            have hIn : sI ∈ (List.range (S + 1)).map (fun (s : Nat) =>
                Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)])) := by
              rw [hEqI]; simp
            obtain ⟨_, _, rfl⟩ := List.mem_map.mp hIn; cases hSubI
      have hEq' : (initU ++ initBP ++ [initL]) ++ [loopStmt] = pre ++ s₀ :: post := by
        simpa [initU, initBP, initL, List.append_assoc] using hEq
      have hPostNil : post = [] := by
        cases post with
        | nil => rfl
        | cons y ys =>
          exfalso
          have hLen := congrArg List.length hEq'; simp only [List.length_append, List.length_cons, List.length_nil] at hLen
          have hPreLt : pre.length < (initU ++ initBP ++ [initL]).length := by
            simp only [List.length_append, List.length_cons, List.length_nil]; omega
          have hGet := congrArg (fun l => l[pre.length]?) hEq'
          simp only [List.getElem?_append_right (Nat.le_refl _), Nat.sub_self, List.getElem?_cons_zero,
            List.getElem?_append_left hPreLt] at hGet
          exact hInitNoLoop s₀ (List.mem_of_getElem? hGet) env_alloc st_init hSub
      subst hPostNil
      have hSnoc := List.append_inj_right' hEq' rfl
      have hPreEq := List.append_inj_left' hEq' rfl
      simp only [List.cons.injEq, and_true] at hSnoc; subst s₀; subst pre
      obtain ⟨st1, hEvU, hEvRest1⟩ := evalStmts_append_inv (by simpa [List.append_assoc] using hPreEv)
      obtain ⟨st2, hEvBP, hEvL⟩ := evalStmts_append_inv hEvRest1
      cases hEvL with | cons_ok hEvLoop hNil =>
      cases hNil
      obtain ⟨hH1, _, hU1, _⟩ := (initStageUnblocks_spec (ctx := ctx) (env := env_alloc) (st := st_alloc)
        (N := st.heap.allocs.length) hS (by omega) (Nat.le_refl _) hLkSem).sound st1 hEvU
      obtain ⟨hH2, _, hBP2, hO2⟩ := (initBackpressure_spec (ctx := ctx) (env := env_alloc) (st := st1)
        (N := st.heap.allocs.length) hS (by omega) (Nat.le_refl _) hLkSem).sound st2 hEvBP
      obtain ⟨hH3, _, hZ3, hO3⟩ := (initLoop_spec (ctx := ctx) (env := env_alloc) (st := st2)
        (N := st.heap.allocs.length) hS hNeVar hpNum hEvNumAlloc rfl (Nat.le_refl _) hLkSem).sound st_init hEvLoop
      have hU2 : ∀ s < S, st2.sems ⟨.alloc semId, [(s : Int), -1]⟩ = 1 := fun s hs =>
        (hO2 _ fun j _ _ h => by have := congrArg BufPtr.coord h; simp at this; omega).trans (hU1 s hs)
      have hSeq0 : SeqSemInv semId S numVal 0 st_init.sems :=
        ⟨fun s hs => by
          have := hO3 ⟨.alloc semId, [(s : Int), -1]⟩ fun _ _ j hj1 _ h => by have := congrArg BufPtr.coord h; simp at this; omega
          simpa using this.trans (hU2 s hs),
         fun j hj1 hj2 => by
          have := hO3 ⟨.alloc semId, [(S : Int), j]⟩ fun _ _ j' hj' _ h => by have := congrArg BufPtr.coord h; simp at this; omega
          exact this.trans (hBP2 j (by omega) (by omega)),
         fun s hs j hj1 hj2 => hZ3 s hs j (by omega) hj2⟩
      have hBindOMVAlloc : ∀ mv, sfi.origMinVar? = some mv → env_alloc mv = some (.int lbLo) := fun mv hOmv => by
        have hNe : mv ≠ semSym := by
          have := ctx.hf.semVars_disjoint_origMinVars sci (List.mem_of_find?_eq_some hSci) semSym (by simp [hSem]) sfi (List.mem_of_find?_eq_some hSfi) mv hOmv
          var_omega
        exact (Env.set_ne loopEnv _ hNe).trans (hBindOMVLoop mv hOmv)
      exact ⟨lbLo, lbHi, stepVal, st_init, hLB, hEvStp, hPos,
        by rw [hH3, hH2, hH1]; simp [st_alloc],
        hInvAlloc.of_heap_eq (hH3.trans (hH2.trans hH1)),
        hSeq0,
        fun v info hLv id hBk => hInvLoop.live_allocId_lt hLv hBk,
        hBindOMVAlloc,
        hSub⟩

/-! ### Section 3: `RawLoopMatch` and Unwinding `makeLoop` -/

/-- Named payload for a pipelined loop (`2 ≤ sci.syncStages`) matched in `makeLoop`. -/
structure RawPipelinedInfo (ctx : SimCtx) (r : LoopRef) (sa : ScopeAnalysis)
    (sfi : ScopeFoldInfo) (sci : ScopeConcInfo) (live : LiveMap)
    (envRaw : Env) (stRaw : RuntimeState) : Type where
  semSym : Var
  initVar : Var
  semId : AllocId
  lbLo : Int
  lbHi : Int
  stepVal : Int
  hS2 : 2 ≤ sci.syncStages
  hSLe : sci.syncStages ≤ (ctx.ap.resolved.scopeItems r).length
  hSem : sci.semSym? = some semSym
  hInit : sci.semInitVar? = some initVar
  hNeVar : semSym ≠ initVar
  hLenEq : semId.id + 1 = stRaw.heap.allocs.length
  hLB : evalPureInterval ctx.opEnv.exprFns envRaw sfi.loopBounds = .ok (some lbLo, some lbHi)
  hStp : evalPureInt ctx.opEnv.exprFns envRaw sa.step = .ok stepVal
  hPos : 0 < stepVal
  hLkSem : envRaw.lookupBuf semSym = some (mkSemBuf semId sci.syncStages (max (slinkyDiv (lbHi - lbLo) stepVal) (-1)))
  hSeq0 : SeqSemInv semId sci.syncStages (slinkyDiv (lbHi - lbLo) stepVal) 0 stRaw.sems
  hLiveLt : ∀ v info, live v = some info → ∀ id, info.rootBacking = .alloc id → id.id < semId.id

/-- Structural correspondence for a non-serial loop reached in `emitRawPipeline`. -/
structure RawLoopMatch (ctx : SimCtx)
    (sym : Var) (mwE : Expr) (bounds : IntervalExpr) (stepE? : Option Expr)
    (rawBody : Stmt) (envRaw : Env) (stRaw : RuntimeState) : Type where
  r : LoopRef
  hr1 : 1 ≤ r
  hrLt : r < ctx.spec.loops.size
  fuel : Nat
  hFuel : ctx.spec.loops.size - r < fuel + 1
  sa : ScopeAnalysis
  sfi : ScopeFoldInfo
  sci : ScopeConcInfo
  hFind : ctx.ap.findScope? r = some sa
  hSfi : ctx.fp.findScopeFold? r = some sfi
  hSci : ctx.fp.findScopeConc? r = some sci
  hScCV : ScopeConcValid ctx.spec ctx.fp r sa sfi sci
  hSymEq : sym = sa.loopVar
  hMwEq : mwE = sci.effectiveMaxWorkers
  hBndEq : bounds = sfi.loopBounds
  hStpEq : stepE? = some sa.step
  hRawBodyEq : rawBody =
    (ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
      .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
    (emitLoopCrops ctx.al r
      ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)).foldr (emitBufferDecl ctx.al)
        (if 2 ≤ sci.syncStages then
          match sci.semSym? with
          | some semSym =>
            Stmt.mkBlock (((partitionSyncStages sci.syncStages ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))).zipIdx).map
              fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
          | none => Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))
        else Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel)))))
  live : LiveMap
  done : DonePred
  hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live
  hStepPos : ∀ step, evalPureInt ctx.opEnv.exprFns envRaw sa.step = .ok step → 0 < step
  hInvLoopOfLB : ∀ iv : Interval, evalPureInterval ctx.opEnv.exprFns envRaw sfi.loopBounds = .ok (some iv.min, some iv.max) →
    SimInv ctx (ctx.spec.loops.parentOf r) envRaw live done stRaw ∧
    (∀ mv, sfi.origMinVar? = some mv → envRaw mv = some (.int iv.min))
  mode : (sci.dataParallel = true ∧ sci.syncStages = 0) ∨
    Nonempty (RawPipelinedInfo ctx r sa sfi sci live envRaw stRaw)

private theorem list_map_split {α β : Type} {f : α → β} :
    ∀ {xs : List α} {pre : List β} {y : β} {post : List β},
      xs.map f = pre ++ y :: post →
      ∃ pref x suff, xs = pref ++ x :: suff ∧ pre = pref.map f ∧ y = f x ∧ post = suff.map f
  | [], pre, _, _, h => by cases pre <;> simp at h
  | a :: rest, pre, y, post, h => by
    cases pre with
    | nil => simp only [List.map_cons, List.nil_append, List.cons.injEq] at h; exact ⟨[], a, rest, rfl, rfl, h.1.symm, h.2.symm⟩
    | cons b preRest =>
      simp only [List.map_cons, List.cons_append, List.cons.injEq] at h
      obtain ⟨pref, x, suff, rfl, hPre, hY, hPost⟩ := list_map_split h.2
      exact ⟨a :: pref, x, suff, rfl, by simp [h.1, hPre], hY, hPost⟩

private theorem evalLoopIters_makeLoop_body1_aux {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis}
    {sfi : ScopeFoldInfo} {fuel : Nat} {loopEnv : Env} {live : LiveMap} {stepVal lbLo lbHi : Int}
    {done0 : DonePred} {st0 : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live)
    (hEvLB : evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi))
    (hEvStp : evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal) (hPos : 0 < stepVal)
    (hBindOMV : ∀ mv, sfi.origMinVar? = some mv → loopEnv mv = some (.int lbLo))
    (hChild : ChildLoopHyp ctx fuel r)
    (hInv0 : SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done0 st0)
    (hPre0 : ScopePreDone ctx r loopEnv done0 []) :
    ∀ {pref suff : List Int} {curDone : DonePred} {curSt stEnd : RuntimeState},
      SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live curDone curSt →
      DonePreserved ctx r live done0 curDone →
      IterTiledDone ctx r loopEnv stepVal pref curDone →
      IterSlidePrev ctx r sa loopEnv pref curDone →
      (∀ i' ∈ suff, lbLo ≤ i') →
      (∀ p1 i1 p2, suff = p1 ++ i1 :: p2 →
        i1 = lbLo + ((pref.length + p1.length) : Int) * stepVal ∧
        (∀ x ∈ pref ++ p1, x + stepVal - 1 < i1) ∧
        (∀ q iPrev, pref ++ p1 = q ++ [iPrev] → iPrev = i1 - stepVal)) →
      EvalLoopIters ctx.rtEnv loopEnv curSt sa.loopVar
        ((ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
          (emitLoopCrops ctx.al r (scopeBody1 ctx.al fuel r))) suff (.ok stEnd) →
      ∃ doneEnd,
        SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live doneEnd stEnd ∧
        DonePreserved ctx r live done0 doneEnd ∧
        IterTiledDone ctx r loopEnv stepVal (pref ++ suff) doneEnd ∧
        IterSlidePrev ctx r sa loopEnv (pref ++ suff) doneEnd := by
  intro pref suff curDone curSt stEnd
  induction suff generalizing pref curDone curSt with
  | nil =>
    intro hInvC hPres hTD hSP _ _ hEv
    cases hEv; exact ⟨curDone, hInvC, hPres, by simpa using hTD, by simpa using hSP⟩
  | cons i rest ih =>
    intro hInvC hPres hTD hSP hLbLe hSplit hEv
    cases hEv with | cons_ok hIt hRest =>
      obtain ⟨hIEq, hPrefLtI, hPrevEq⟩ := hSplit [] i rest rfl
      simp only [List.append_nil, List.length_nil, Nat.cast_zero, add_zero] at hIEq hPrefLtI hPrevEq
      have hLBPar : ∀ sfi', ctx.fp.findScopeFold? r = some sfi' →
          ∃ a b, evalPureInterval ctx.opEnv.exprFns loopEnv sfi'.loopBounds = .ok (some a, some b) ∧
            ∀ mv, sfi'.origMinVar? = some mv → loopEnv mv = some (.int a) := fun sfi' h' => by
        rw [hSfi, Option.some.injEq] at h'; subst sfi'; exact ⟨lbLo, lbHi, hEvLB, hBindOMV⟩
      obtain ⟨_, hLCNDisj, hCovOut, hCovInt⟩ := loopCropNodes_cover_props hr1 hrLt hInvC
      have hv := ctx.ha.resolved_valid
      obtain ⟨envC, liveC, hEntC, hIffC, _⟩ :=
        loopCrops_enter_iff hFind (ctx.ap.resolved.loopCrops r) (fun _ h => h)
          (hv.loopCrops_valid r hr1 hrLt).2.1 (fun _ _ => by simp)
          (EnterLoopInv.init hr1 hrLt hFind hInvC hLCPar i hEvStp hPos hLBPar)
      obtain ⟨envR, liveR, hEntR, hEvBody1⟩ :=
        emitLoopCrops_enter_sound hFind (loopCropNodes ctx.ap r) (fun _ h => h)
          (loopCropNodes_cover_props hr1 hrLt hInvC).1
          (fun n hn => by simpa using hLCNDisj n hn) hEntC ((hIffC _).mp hIt)
      obtain ⟨hInvR, hLBSR⟩ := hEntR.to_simInv (by simp only [List.append_nil]; exact ⟨hCovOut, hCovInt⟩)
      obtain ⟨done1, hInvR1, hPostR1, _, _⟩ :=
        (makeLoop_body1_spec_of_child fuel hrLt hInvR hLBSR
          (enterLoop_scopePreDone hrLt hInv0 hPre0 hPres (fun _ _ => rfl) hEntR)
          (enterLoop_slideCarryInv hr1 hrLt hFind hSfi hEvLB hEntR hIEq (hLbLe i List.mem_cons_self) hPrevEq hSP)
          hChild).sound _ hEvBody1
      have hPresStep := DonePreserved.lift_parent (LoopNest.Ancestor.refl r) hEntR.hLiveDom
        (fun v iA iR hA hR => let ⟨hRS, _, hD, _, _, _, _, _, _, _, hSub, _⟩ := hEntR.hLiveSameBase v iA iR hA hR; ⟨hRS, hD, hSub⟩) hPostR1.1
      have hNext := ih (pref := pref ++ [i])
        (hInvR1.backToParent hEntR) (hPres.trans hPresStep)
        (iterTiledDone_step hr1 hrLt hFind hSfi hInvC hInvR hEntR hPostR1 hPresStep hPrefLtI hTD)
        (iterSlidePrev_step hr1 hrLt hFind hEntR hPostR1)
        (fun j hj => hLbLe j (List.mem_cons_of_mem _ hj))
        (fun p1 i1 p2 hEq => by
          obtain ⟨h1, h2, h3⟩ := hSplit (i :: p1) i1 p2 (by simp [hEq])
          refine ⟨by simp at h1 ⊢; rw [h1]; ring,
            fun x hx => h2 x (by simpa [List.append_assoc] using hx),
            fun q iP hq => h3 q iP (by simpa [List.append_assoc] using hq)⟩) hRest
      simpa [List.append_assoc] using hNext

private theorem evalLoopIters_makeLoop_sync_aux {ctx : SimCtx} {r : LoopRef} {sa : ScopeAnalysis}
    {sfi : ScopeFoldInfo} {sci : ScopeConcInfo} {semSym : Var} {semId : AllocId}
    {fuel : Nat} {loopEnv : Env} {live : LiveMap} {stepVal lbLo lbHi : Int} {lbMinE : Expr}
    {done0 : DonePred} {st0 : RuntimeState}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hSci : ctx.fp.findScopeConc? r = some sci) (hS : 2 ≤ sci.syncStages)
    (hSLe : sci.syncStages ≤ (ctx.ap.resolved.scopeItems r).length)
    (hSem : sci.semSym? = some semSym) (hEMin : sfi.loopBounds.min = some lbMinE)
    (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live)
    (hEvLB : evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some lbLo, some lbHi))
    (hEvStp : evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok stepVal) (hPos : 0 < stepVal)
    (hBindOMV : ∀ mv, sfi.origMinVar? = some mv → loopEnv mv = some (.int lbLo))
    (hLkSem : loopEnv.lookupBuf semSym = some (mkSemBuf semId sci.syncStages (max (slinkyDiv (lbHi - lbLo) stepVal) (-1))))
    (hChild : ChildLoopHyp ctx fuel r)
    (hInv0 : SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done0 st0)
    (hPre0 : ScopePreDone ctx r loopEnv done0 []) :
    ∀ {pref suff : List Int} {curDone : DonePred} {curSt stEnd : RuntimeState},
      semId.id < curSt.heap.allocs.length →
      SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live curDone curSt →
      DonePreserved ctx r live done0 curDone →
      IterTiledDone ctx r loopEnv stepVal pref curDone →
      IterSlidePrev ctx r sa loopEnv pref curDone →
      SeqSemInv semId sci.syncStages (slinkyDiv (lbHi - lbLo) stepVal) pref.length curSt.sems →
      (∀ i' ∈ suff, lbLo ≤ i' ∧ i' ≤ lbHi) →
      (∀ p1 i1 p2, suff = p1 ++ i1 :: p2 →
        i1 = lbLo + ((pref.length + p1.length) : Int) * stepVal ∧
        (∀ x ∈ pref ++ p1, x + stepVal - 1 < i1) ∧
        (∀ q iPrev, pref ++ p1 = q ++ [iPrev] → iPrev = i1 - stepVal)) →
      EvalLoopIters ctx.rtEnv loopEnv curSt sa.loopVar
        ((ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
          (emitLoopCrops ctx.al r
            ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)).foldr (emitBufferDecl ctx.al)
              (Stmt.mkBlock (((partitionSyncStages sci.syncStages ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))).zipIdx).map
                fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs))))) suff (.ok stEnd) →
      ∃ doneEnd,
        semId.id < stEnd.heap.allocs.length ∧
        SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live doneEnd stEnd ∧
        DonePreserved ctx r live done0 doneEnd ∧
        IterTiledDone ctx r loopEnv stepVal (pref ++ suff) doneEnd ∧
        IterSlidePrev ctx r sa loopEnv (pref ++ suff) doneEnd ∧
        SeqSemInv semId sci.syncStages (slinkyDiv (lbHi - lbLo) stepVal) (pref ++ suff).length stEnd.sems := by
  intro pref suff curDone curSt stEnd
  induction suff generalizing pref curDone curSt with
  | nil =>
    intro hSemLt hInvC hPres hTD hSP hSeq _ _ hEv
    cases hEv; exact ⟨curDone, hSemLt, hInvC, hPres, by simpa using hTD, by simpa using hSP, by simpa using hSeq⟩
  | cons i rest ih =>
    intro hSemLt hInvC hPres hTD hSP hSeq hBndI hSplit hEv
    cases hEv with | cons_ok hIt hRest =>
      obtain ⟨hIEq, hPrefLtI, hPrevEq⟩ := hSplit [] i rest rfl
      simp only [List.append_nil, List.length_nil, Nat.cast_zero, add_zero] at hIEq hPrefLtI hPrevEq
      have hv := ctx.ha.resolved_valid
      obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
      have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
      have hSemRange := ctx.hf.semVars_range sci (List.mem_of_find?_eq_some hSci) semSym (by simp [hSem])
      have hLBPar : ∀ sfi', ctx.fp.findScopeFold? r = some sfi' →
          ∃ a b, evalPureInterval ctx.opEnv.exprFns loopEnv sfi'.loopBounds = .ok (some a, some b) ∧
            ∀ mv, sfi'.origMinVar? = some mv → loopEnv mv = some (.int a) := fun sfi' h' => by
        rw [hSfi, Option.some.injEq] at h'; subst sfi'; exact ⟨lbLo, lbHi, hEvLB, hBindOMV⟩
      obtain ⟨_, hLCNDisj, hCovOut, hCovInt⟩ := loopCropNodes_cover_props hr1 hrLt hInvC
      obtain ⟨envC, liveC, hEntC, hIffC, _⟩ :=
        loopCrops_enter_iff hFind (ctx.ap.resolved.loopCrops r) (fun _ h => h)
          (hv.loopCrops_valid r hr1 hrLt).2.1 (fun _ _ => by simp)
          (EnterLoopInv.init hr1 hrLt hFind hInvC hLCPar i hEvStp hPos hLBPar)
      obtain ⟨envR, liveR, hEntR, hEvBody1⟩ :=
        emitLoopCrops_enter_sound hFind (loopCropNodes ctx.ap r) (fun _ h => h)
          (loopCropNodes_cover_props hr1 hrLt hInvC).1
          (fun n hn => by simpa using hLCNDisj n hn) hEntC ((hIffC _).mp hIt)
      obtain ⟨hInvR, hLBSR⟩ := hEntR.to_simInv (by simp only [List.append_nil]; exact ⟨hCovOut, hCovInt⟩)
      have hLkSemR : envR.lookupBuf semSym = some (mkSemBuf semId sci.syncStages (max (slinkyDiv (lbHi - lbLo) stepVal) (-1))) := by
        simp only [Env.lookupBuf, hEntR.hAgFoldFresh semSym hSemRange.1 hSemRange.2]; exact hLkSem
      have hLvR : envR sa.loopVar = some (.int (lbLo + (pref.length : Int) * stepVal)) := by
        rw [← hIEq]; exact hScV.loopVar_eq.symm ▸ hEntR.hLV
      have hEvMinR : evalPureInt ctx.opEnv.exprFns envR lbMinE = .ok lbLo := by
        have hMinL : evalPureInt ctx.opEnv.exprFns loopEnv lbMinE = .ok lbLo := by
          have h0 := ((evalPureInterval_iff ..).mp hEvLB).1; rwa [hEMin] at h0
        exact (evalPureInt_agreeOn_foldScope (hSFV.loopBounds_safe.1 lbMinE hEMin) hEntR.hAgPar).trans hMinL
      have hkLeNum : (pref.length : Int) ≤ slinkyDiv (lbHi - lbLo) stepVal := by
        have ⟨_, hILeHi⟩ := hBndI i List.mem_cons_self
        have hMulLe : (pref.length : Int) * stepVal ≤ lbHi - lbLo := by omega
        have hDiv := Int.ediv_le_ediv hPos hMulLe
        rw [Int.mul_ediv_cancel _ (by omega)] at hDiv
        rw [slinkyDiv_eq_ediv _ (by omega)]; exact hDiv
      simp only [hEMin, Option.getD_some] at hEvBody1
      obtain ⟨done1, hInvR1, hPostR1, hLen1, _, hSeq1⟩ :=
        (makeLoop_body1_sync_spec_of_child fuel hr1 hrLt hFind hSfi hSci hS hSLe hSem hEMin
          (Nat.le_refl _) hSemLt hkLeNum rfl hLkSemR hLvR hEvMinR (hEntR.hStep sa hFind).1 hPos hSeq
          hInvR hLBSR (enterLoop_scopePreDone hrLt hInv0 hPre0 hPres (fun _ _ => rfl) hEntR)
          (enterLoop_slideCarryInv hr1 hrLt hFind hSfi hEvLB hEntR hIEq (hBndI i List.mem_cons_self).1 hPrevEq hSP)
          hChild).sound _ hEvBody1
      have hPresStep := DonePreserved.lift_parent (LoopNest.Ancestor.refl r) hEntR.hLiveDom
        (fun v iA iR hA hR => let ⟨hRS, _, hD, _, _, _, _, _, _, _, hSub, _⟩ := hEntR.hLiveSameBase v iA iR hA hR; ⟨hRS, hD, hSub⟩) hPostR1.1
      have hNext := ih (pref := pref ++ [i]) (Nat.lt_of_lt_of_le hSemLt hLen1)
        (hInvR1.backToParent hEntR) (hPres.trans hPresStep)
        (iterTiledDone_step hr1 hrLt hFind hSfi hInvC hInvR hEntR hPostR1 hPresStep hPrefLtI hTD)
        (iterSlidePrev_step hr1 hrLt hFind hEntR hPostR1) (by simpa using hSeq1)
        (fun j hj => hBndI j (List.mem_cons_of_mem _ hj))
        (fun p1 i1 p2 hEq => by
          obtain ⟨h1, h2, h3⟩ := hSplit (i :: p1) i1 p2 (by simp [hEq])
          refine ⟨by simp at h1 ⊢; rw [h1]; ring,
            fun x hx => h2 x (by simpa [List.append_assoc] using hx),
            fun q iP hq => h3 q iP (by simpa [List.append_assoc] using hq)⟩) hRest
      simpa [List.append_assoc] using hNext

private theorem prefixEval_scopeItems_slice {ctx : SimCtx} {r : LoopRef} {fuel : Nat}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {bodyT : Stmt}
    {envT : Env} {stT : RuntimeState}
    (hrLt : r < ctx.spec.loops.size)
    {env_f : Env} {live_f : LiveMap} {done_in : DonePred} {st_in : RuntimeState}
    {pref slice tail : List ScopeItem}
    (hSplitAll : ctx.ap.resolved.scopeItems r = pref ++ slice ++ tail)
    (hInvF : SimInv ctx r env_f live_f done_in st_in) (hLCF : LiveComplete ctx r live_f)
    (hPreF : ScopePreDone ctx r env_f done_in pref) (hSlideF : SlideCarryInv ctx r env_f done_in pref)
    (hChild : ChildLoopHyp ctx fuel r)
    {preS : List Stmt} {s₀ : Stmt} {postS : List Stmt} {st₁ : RuntimeState}
    (hEq : slice.map (scopeItemFn ctx.al fuel) = preS ++ s₀ :: postS)
    (hPreEv : EvalStmts ctx.rtEnv env_f st_in preS (.ok st₁))
    (hSub : PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT s₀ env_f st₁) :
    ∃ (c : LoopRef) (done₁ : DonePred),
      1 ≤ c ∧ c < ctx.spec.loops.size ∧ ctx.spec.loops.parentOf c = r ∧
      SimInv ctx r env_f live_f done₁ st₁ ∧
      ScopePreDone ctx c env_f done₁ [] ∧
      PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? bodyT) envT stT (makeLoop ctx.al fuel c) env_f st₁ := by
  obtain ⟨prefI, it, suffI, hSliceEq, hPreMap, hS0Eq, _⟩ := list_map_split hEq
  subst hPreMap; subst hS0Eq
  have hSplit1 : ctx.ap.resolved.scopeItems r = pref ++ prefI ++ (it :: suffI ++ tail) := by
    rw [hSplitAll, hSliceEq]; simp [List.append_assoc]
  obtain ⟨done₁, hInv1, hPre1, _, _, _, _⟩ :=
    (scopeItems_slice_spec fuel hrLt hSplit1 hInvF hLCF hPreF hSlideF hChild).sound st₁ hPreEv
  have hSplitIt : ctx.ap.resolved.scopeItems r = (pref ++ prefI) ++ it :: (suffI ++ tail) := by
    simpa [List.append_assoc] using hSplit1
  have hItSnd := ctx.ha.resolved_valid.scopeItems_sound r hrLt it (by rw [hSplitIt]; simp)
  cases it with
  | directFunc fid =>
    obtain ⟨⟨f, hfMem, rfl⟩, _⟩ := hItSnd
    obtain ⟨sf, hFindSf, _⟩ := ctx.ha.sanFuncs_complete f hfMem
    simp only [scopeItemFn, hFindSf] at hSub
    exact False.elim (prefixEval_emitFunc_loop_false hSub)
  | childLoop c =>
    obtain ⟨hc1, hcLt, hParC⟩ := hItSnd
    exact ⟨c, done₁, hc1, hcLt, hParC, hInv1,
      hPre1.to_childLoop hrLt hc1 hcLt hParC hSplitIt (fun _ _ => rfl), hSub⟩

private theorem scopePreDone_nil_agreeOn_parent {ctx : SimCtx} {r : LoopRef} {env1 env2 : Env} {done : DonePred}
    (hPre : ScopePreDone ctx r env1 done [])
    (hAg : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → env2 w = env1 w) :
    ScopePreDone ctx r env2 done [] := by
  have hv := ctx.ha.resolved_valid
  refine ⟨fun _ _ _ _ _ hM => by simp at hM, fun a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE => ?_⟩
  obtain ⟨ob, eob, hOb, hEvOb, hD⟩ := hPre.2 a ha hne hAr c_r hcr f₁ hf₁ hAf₁ it₁ hit₁ hIdx o ho hMut hE
  obtain ⟨bo, hfbo, _⟩ := hv.funcs_outputs_valid f₁ hf₁ o ho
  have hboM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfbo
  have hAncPar := (LoopNest.Ancestor_parentOf_of_ne hne hAr).2
  exact ⟨ob, eob, hOb, (evalPureBox_agreeOn_foldScope (scopeDoneBoundsAt_safe ctx.hf ha hboM.1 (hboM.2 ▸ hOb)) fun v hvA =>
    hAg v (okVarAtFoldScope_mono ctx.ha.spec_eq hAncPar hvA)).trans hEvOb, hD⟩

private theorem prefixEval_makeLoop_nonSync_step {ctx : SimCtx} {r : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {sci : ScopeConcInfo}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {rawBody : Stmt}
    {envRaw : Env} {stRaw : RuntimeState}
    {env loopEnv : Env} {live : LiveMap} {done : DonePred} {st st1 st2 st3 st4 : RuntimeState}
    {mw step : Int} {iv : Interval} {preIters : List Int} {curIter : Int} {postIters : List Int}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hScCV : ScopeConcValid ctx.spec ctx.fp r sa sfi sci)
    (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live)
    (hPreIn : ScopePreDone ctx r env done [])
    (hAgLoop : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → loopEnv w = env w)
    (hStepPosLoop : ∀ step', evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok step' → 0 < step')
    (hInvLoopOfLB : ∀ iv : Interval, evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some iv.min, some iv.max) →
      SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done st ∧
      (∀ mv, sfi.origMinVar? = some mv → loopEnv mv = some (.int iv.min)))
    (hChild : ChildLoopHyp ctx fuel r)
    (hMw : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st sci.effectiveMaxWorkers = .ok (mw, st1))
    (hBnd : evalIntervalExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st1 sfi.loopBounds = .ok (iv, st2))
    (hStp : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) loopEnv st2 sa.step = .ok (step, st3))
    (hIters : loopIters iv step = some (preIters ++ curIter :: postIters))
    (hPreIters : EvalLoopIters ctx.rtEnv loopEnv st3 sa.loopVar
      ((ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al r (scopeBody1 ctx.al fuel r))) preIters (.ok st4))
    (hSubBody : PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      ((ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al r (scopeBody1 ctx.al fuel r))) (loopEnv.set sa.loopVar (.int curIter)) st4) :
    ∃ (c : LoopRef) (envC : Env) (liveC : LiveMap) (doneC : DonePred) (stC : RuntimeState),
      1 ≤ c ∧ c < ctx.spec.loops.size ∧ ctx.spec.loops.parentOf c = r ∧
      SimInv ctx r envC liveC doneC stC ∧ LiveComplete ctx r liveC ∧
      ScopePreDone ctx c envC doneC [] ∧
      PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw (makeLoop ctx.al fuel c) envC stC := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
  have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
  obtain ⟨_, rfl⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hScCV.effectiveMaxWorkers_safe.1).mp hMw
  obtain ⟨hEvLB, rfl⟩ := evalIntervalExpr_of_pure_ok
    (fun e he => he.elim (fun h => (hSFV.loopBounds_safe.1 e h).1) (fun h => (hSFV.loopBounds_safe.2 e h).1)) hBnd
  obtain ⟨hEvStp, rfl⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hScV.step_safe.1).mp hStp
  rw [ctx.hRef.exprFns_eq] at hEvLB hEvStp
  have hPos := hStepPosLoop _ hEvStp
  obtain ⟨hInvL0, hBindOMV⟩ := hInvLoopOfLB _ hEvLB
  have hPreL0 : ScopePreDone ctx r loopEnv done [] := scopePreDone_nil_agreeOn_parent hPreIn hAgLoop
  obtain ⟨hIEq, hLbLeI, hPrefLtI, hPrevEq⟩ := loopIters_split_props hPos hIters rfl
  obtain ⟨done4, hInv4, hPres4, _, hSP4⟩ := evalLoopIters_makeLoop_body1_aux hr1 hrLt hFind hSfi
    hLCPar hEvLB hEvStp hPos hBindOMV hChild hInvL0 hPreL0
    (pref := []) hInvL0 (DonePreserved.refl ..)
    (fun _ h => by simp at h) (fun p _ h => by cases p <;> simp at h)
    (fun x hx => by
      obtain ⟨p1, p2, rfl⟩ := List.append_of_mem hx
      exact (loopIters_split_props hPos hIters (pref := p1) (rest := p2 ++ curIter :: postIters) (by simp [List.append_assoc])).2.1)
    (fun p1 i1 p2 hEq => by
      have hS := loopIters_split_props hPos hIters (pref := p1) (i := i1) (rest := p2 ++ curIter :: postIters) (by rw [hEq]; simp [List.append_assoc])
      exact ⟨by simpa using hS.1, by simpa using hS.2.2.1, by simpa using hS.2.2.2⟩) hPreIters
  have hLBPar : ∀ sfi', ctx.fp.findScopeFold? r = some sfi' →
      ∃ a b, evalPureInterval ctx.opEnv.exprFns loopEnv sfi'.loopBounds = .ok (some a, some b) ∧
        ∀ mv, sfi'.origMinVar? = some mv → loopEnv mv = some (.int a) := fun sfi' h' => by
    rw [hSfi, Option.some.injEq] at h'; subst sfi'; exact ⟨_, _, hEvLB, hBindOMV⟩
  obtain ⟨_, hLCNDisj, hCovOut, hCovInt⟩ := loopCropNodes_cover_props hr1 hrLt hInv4
  obtain ⟨envC, liveC, hEntC, hSubCrops⟩ := loopCrops_enter_prefix hFind (ctx.ap.resolved.loopCrops r)
    (fun _ h => h) (hv.loopCrops_valid r hr1 hrLt).2.1 (fun _ _ => by simp)
    (EnterLoopInv.init hr1 hrLt hFind hInv4 hLCPar curIter hEvStp hPos hLBPar) hSubBody
  obtain ⟨envR, liveR, hEntR, hSubBody1⟩ := emitLoopCrops_enter_prefix hFind (loopCropNodes ctx.ap r)
    (fun _ h => h) (loopCropNodes_cover_props hr1 hrLt hInv4).1 (fun n hn => by simpa using hLCNDisj n hn) hEntC hSubCrops
  obtain ⟨hInvR, hLBSR⟩ := hEntR.to_simInv (by simp only [List.append_nil]; exact ⟨hCovOut, hCovInt⟩)
  obtain ⟨hSubN, hNdN, hNoneN, hOrdN, hParAvN, hNewEN, hOwnN, hMkLC⟩ := ownedSorted_preconditions (ctx := ctx) hrLt hLBSR
  obtain ⟨envIn, stIn, hPath, hSubBlk⟩ := prefixEval_foldr_emitBufferDecl_to_declPath _ hSubBody1
  obtain ⟨live_f, done_in, hInvF, hPreF, hSlideF, _, _, hLvOut, hLvIn, _, _, _⟩ :=
    scopeOwnedNodes_enter_declPath _ hSubN hNdN hNoneN hOrdN hParAvN (Nat.le_refl _) hNewEN hOwnN
      hInvR (enterLoop_scopePreDone hrLt hInvL0 hPreL0 hPres4 (fun _ _ => rfl) hEntR)
      (enterLoop_slideCarryInv hr1 hrLt hFind hSfi hEvLB hEntR hIEq hLbLeI hPrevEq (by simpa using hSP4)) hPath
  obtain ⟨preS, s₀, postS, st₁, hEq, hPreEv, hSubItem⟩ :=
    prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) hSubBlk
  obtain ⟨c, done₁, hc1, hcLt, hParC, hInv1, hPreC, hSubC⟩ :=
    prefixEval_scopeItems_slice hrLt (pref := []) (slice := ctx.ap.resolved.scopeItems r) (tail := [])
      (by simp) hInvF (hMkLC live_f hLvOut hLvIn) hPreF hSlideF hChild hEq hPreEv hSubItem
  exact ⟨c, envIn, live_f, done₁, st₁, hc1, hcLt, hParC, hInv1, hMkLC live_f hLvOut hLvIn, hPreC, hSubC⟩

private theorem prefixEval_makeLoop_sync_step {ctx : SimCtx} {r : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {sci : ScopeConcInfo} {semSym : Var} {semId : AllocId}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {rawBody : Stmt}
    {envRaw : Env} {stRaw : RuntimeState}
    {env_alloc : Env} {live : LiveMap} {done : DonePred} {st_init st1 st2 st3 st4 : RuntimeState}
    {lbLo lbHi stepVal mw step : Int} {iv : Interval} {preIters : List Int} {curIter : Int} {postIters : List Int}
    (hr1 : 1 ≤ r) (hrLt : r < ctx.spec.loops.size)
    (hFind : ctx.ap.findScope? r = some sa) (hSfi : ctx.fp.findScopeFold? r = some sfi)
    (hSci : ctx.fp.findScopeConc? r = some sci) (hScCV : ScopeConcValid ctx.spec ctx.fp r sa sfi sci)
    (hS2 : 2 ≤ sci.syncStages) (hSLe : sci.syncStages ≤ (ctx.ap.resolved.scopeItems r).length)
    (hSem : sci.semSym? = some semSym)
    (hLCPar : LiveComplete ctx (ctx.spec.loops.parentOf r) live)
    (hLBAlloc : evalPureInterval ctx.opEnv.exprFns env_alloc sfi.loopBounds = .ok (some lbLo, some lbHi))
    (hStpAlloc : evalPureInt ctx.opEnv.exprFns env_alloc sa.step = .ok stepVal) (hPos : 0 < stepVal)
    (hSemLt0 : semId.id < st_init.heap.allocs.length)
    (hInvInit : SimInv ctx (ctx.spec.loops.parentOf r) env_alloc live done st_init)
    (hPreL0 : ScopePreDone ctx r env_alloc done [])
    (hBindOMVAlloc : ∀ mv, sfi.origMinVar? = some mv → env_alloc mv = some (.int lbLo))
    (hLkSem : env_alloc.lookupBuf semSym = some (mkSemBuf semId sci.syncStages (max (slinkyDiv (lbHi - lbLo) stepVal) (-1))))
    (hSeq0 : SeqSemInv semId sci.syncStages (slinkyDiv (lbHi - lbLo) stepVal) 0 st_init.sems)
    (hChild : ChildLoopHyp ctx fuel r)
    (hMw : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) env_alloc st_init sci.effectiveMaxWorkers = .ok (mw, st1))
    (hBnd : evalIntervalExpr ctx.rtEnv.exprFns (fun _ => true) env_alloc st1 sfi.loopBounds = .ok (iv, st2))
    (hStp' : evalIntExpr ctx.rtEnv.exprFns (fun _ => true) env_alloc st2 sa.step = .ok (step, st3))
    (hIters : loopIters iv step = some (preIters ++ curIter :: postIters))
    (hPreIters : EvalLoopIters ctx.rtEnv env_alloc st3 sa.loopVar
      ((ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al r
          ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)).foldr (emitBufferDecl ctx.al)
            (Stmt.mkBlock (((partitionSyncStages sci.syncStages ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))).zipIdx).map
              fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)))))
      preIters (.ok st4))
    (hSubBody : PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
      ((ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops ctx.al r
          ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)).foldr (emitBufferDecl ctx.al)
            (Stmt.mkBlock (((partitionSyncStages sci.syncStages ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))).zipIdx).map
              fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)))))
      (env_alloc.set sa.loopVar (.int curIter)) st4) :
    ∃ (c : LoopRef) (envC : Env) (liveC : LiveMap) (doneC : DonePred) (stC : RuntimeState),
      1 ≤ c ∧ c < ctx.spec.loops.size ∧ ctx.spec.loops.parentOf c = r ∧
      SimInv ctx r envC liveC doneC stC ∧ LiveComplete ctx r liveC ∧
      ScopePreDone ctx c envC doneC [] ∧
      PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw (makeLoop ctx.al fuel c) envC stC := by
  have hv := ctx.ha.resolved_valid
  obtain ⟨_, _, hScV⟩ := ctx.ha.scopeValid_of_find hr1 hrLt hFind
  have hSFV := ctx.hf.scopeFoldValid hr1 hrLt hSfi
  obtain ⟨eMin, hEMin⟩ : ∃ eMin, sfi.loopBounds.min = some eMin := by
    have := hSFV.loopBounds_bounded; simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at this; exact this.1
  obtain ⟨_, rfl⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hScCV.effectiveMaxWorkers_safe.1).mp hMw
  obtain ⟨hEvLB', rfl⟩ := evalIntervalExpr_of_pure_ok
    (fun e he => he.elim (fun h => (hSFV.loopBounds_safe.1 e h).1) (fun h => (hSFV.loopBounds_safe.2 e h).1)) hBnd
  obtain ⟨hEvStp', rfl⟩ := (evalIntExpr_ok_iff_evalPureInt_ok hScV.step_safe.1).mp hStp'
  rw [ctx.hRef.exprFns_eq, hLBAlloc, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEvLB'
  rcases hEvLB' with ⟨hLoEq, hHiEq⟩; cases iv; simp only at hLoEq hHiEq; subst hLoEq; subst hHiEq
  rw [ctx.hRef.exprFns_eq, hStpAlloc, Except.ok.injEq] at hEvStp'; subst hEvStp'
  set numVal := slinkyDiv (lbHi - lbLo) stepVal
  set colMaxVal := max numVal (-1)
  obtain ⟨hIEq, hLbLeI, hPrefLtI, hPrevEq⟩ := loopIters_split_props hPos hIters rfl
  obtain ⟨done4, hSemLt4, hInv4, hPres4, _, hSP4, hSeq4⟩ := evalLoopIters_makeLoop_sync_aux hr1 hrLt hFind hSfi
    hSci hS2 hSLe hSem hEMin hLCPar hLBAlloc hStpAlloc hPos hBindOMVAlloc hLkSem hChild hInvInit hPreL0
    (pref := []) hSemLt0 hInvInit (DonePreserved.refl ..)
    (fun _ h => by simp at h) (fun p _ h => by cases p <;> simp at h) hSeq0
    (fun x hx => by
      have hMem : x ∈ preIters ++ curIter :: postIters := List.mem_append_left _ hx
      obtain ⟨its, hIts, hIff⟩ := mem_loopIters_pos (iv := ⟨lbLo, lbHi⟩) hPos x
      rw [hIters, Option.some.injEq] at hIts; subst its
      obtain ⟨k, rfl, h2⟩ := hIff.mp hMem
      have h0 : 0 ≤ (k : Int) * stepVal := Int.mul_nonneg (Int.natCast_nonneg k) (by omega)
      exact ⟨by dsimp only at *; omega, h2⟩)
    (fun p1 i1 p2 hEq => by
      have hS := loopIters_split_props hPos hIters (pref := p1) (i := i1) (rest := p2 ++ curIter :: postIters) (by rw [hEq]; simp [List.append_assoc])
      exact ⟨by simpa using hS.1, by simpa using hS.2.2.1, by simpa using hS.2.2.2⟩) hPreIters
  have hLBPar : ∀ sfi', ctx.fp.findScopeFold? r = some sfi' →
      ∃ a b, evalPureInterval ctx.opEnv.exprFns env_alloc sfi'.loopBounds = .ok (some a, some b) ∧
        ∀ mv, sfi'.origMinVar? = some mv → env_alloc mv = some (.int a) := fun sfi' h' => by
    rw [hSfi, Option.some.injEq] at h'; subst sfi'; exact ⟨lbLo, lbHi, hLBAlloc, hBindOMVAlloc⟩
  obtain ⟨_, hLCNDisj, hCovOut, hCovInt⟩ := loopCropNodes_cover_props hr1 hrLt hInv4
  obtain ⟨envC, liveC, hEntC, hSubCrops⟩ := loopCrops_enter_prefix hFind (ctx.ap.resolved.loopCrops r)
    (fun _ h => h) (hv.loopCrops_valid r hr1 hrLt).2.1 (fun _ _ => by simp)
    (EnterLoopInv.init hr1 hrLt hFind hInv4 hLCPar curIter hStpAlloc hPos hLBPar) hSubBody
  obtain ⟨envR, liveR, hEntR, hSubBody1⟩ := emitLoopCrops_enter_prefix hFind (loopCropNodes ctx.ap r)
    (fun _ h => h) (loopCropNodes_cover_props hr1 hrLt hInv4).1 (fun n hn => by simpa using hLCNDisj n hn) hEntC hSubCrops
  obtain ⟨hInvR, hLBSR⟩ := hEntR.to_simInv (by simp only [List.append_nil]; exact ⟨hCovOut, hCovInt⟩)
  obtain ⟨hSubN, hNdN, hNoneN, hOrdN, hParAvN, hNewEN, hOwnN, hMkLC⟩ := ownedSorted_preconditions (ctx := ctx) hrLt hLBSR
  obtain ⟨envIn, stIn, hPath, hSubBlk⟩ := prefixEval_foldr_emitBufferDecl_to_declPath _ hSubBody1
  obtain ⟨live_f, done_in, hInvF, hPreF, hSlideF, hAgFoldF, hAgFFF, hLvOut, hLvIn, _, hLenIn, hSemsIn⟩ :=
    scopeOwnedNodes_enter_declPath _ hSubN hNdN hNoneN hOrdN hParAvN (Nat.le_refl _) hNewEN hOwnN
      hInvR (enterLoop_scopePreDone hrLt hInvInit hPreL0 hPres4 (fun _ _ => rfl) hEntR)
      (enterLoop_slideCarryInv hr1 hrLt hFind hSfi hLBAlloc hEntR hIEq hLbLeI hPrevEq (by simpa using hSP4)) hPath
  have hLCF := hMkLC live_f hLvOut hLvIn
  have hSemRange := ctx.hf.semVars_range sci (List.mem_of_find?_eq_some hSci) semSym (by simp [hSem])
  have hLkSemF : envIn.lookupBuf semSym = some (mkSemBuf semId sci.syncStages colMaxVal) := by
    simp only [Env.lookupBuf, hAgFFF semSym hSemRange.1 hSemRange.2, hEntR.hAgFoldFresh semSym hSemRange.1 hSemRange.2]
    exact hLkSem
  have hLvF : envIn sa.loopVar = some (.int (lbLo + (preIters.length : Int) * stepVal)) := by
    have hOkLV : OkVarAtFoldScope ctx.fp r sa.loopVar :=
      .inl (ctx.ha.spec_eq.symm ▸ hScV.loopVar_eq ▸ okVarAtScope_loopVar hv ctx.ha.san_wf ctx.ha.san_init hr1 hrLt)
    rw [hAgFoldF sa.loopVar hOkLV, ← hIEq]; exact hScV.loopVar_eq.symm ▸ hEntR.hLV
  have hEvMinF : evalPureInt ctx.opEnv.exprFns envIn eMin = .ok lbLo := by
    have hMinL : evalPureInt ctx.opEnv.exprFns env_alloc eMin = .ok lbLo := by
      have h0 := ((evalPureInterval_iff ..).mp hLBAlloc).1; rwa [hEMin] at h0
    exact (evalPureInt_agreeOn_foldScope (hSFV.loopBounds_safe.1 eMin hEMin) fun w hw =>
      (hAgFoldF w (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.Ancestor.step (Nat.ne_of_gt hr1) (LoopNest.Ancestor.refl _)) hw)).trans
        (hEntR.hAgPar w hw)).trans hMinL
  have hEvStpF : evalPureInt ctx.opEnv.exprFns envIn sa.step = .ok stepVal :=
    (evalPureInt_agreeOn_scope hScV.step_safe fun w hw0 =>
      hAgFoldF w (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hrLt)
        ((okVarAtFoldScope_zero_iff ctx.hf).mpr hw0))).trans (hEntR.hStep sa hFind).1
  have hkLeNum : (preIters.length : Int) ≤ numVal := by
    obtain ⟨its, hIts, hIff⟩ := mem_loopIters_pos (iv := ⟨lbLo, lbHi⟩) hPos curIter
    rw [hIters, Option.some.injEq] at hIts; subst its
    have ⟨_, _, hILeHi⟩ := hIff.mp (by simp)
    dsimp only at hIEq hILeHi
    have hMulLe : (preIters.length : Int) * stepVal ≤ lbHi - lbLo := by omega
    have hDiv := Int.ediv_le_ediv hPos hMulLe
    rw [Int.mul_ediv_cancel _ (by omega)] at hDiv
    rw [show numVal = (lbHi - lbLo) / stepVal from slinkyDiv_eq_ediv _ (by omega)]; exact hDiv
  set itemStages := partitionItems sci.syncStages (ctx.ap.resolved.scopeItems r)
  have hStagesLen : itemStages.length = sci.syncStages := partitionItems_length (by omega) hSLe
  have hStagesFlat : itemStages.flatten = ctx.ap.resolved.scopeItems r := partitionItems_flatten (by omega)
  let stageStmtFn : List ScopeItem × Nat → Stmt := fun (its, s) =>
    emitSyncStage semSym sa.loopVar eMin sa.step sci.syncStages s (its.map (scopeItemFn ctx.al fuel))
  have hMapStages : ((partitionSyncStages sci.syncStages ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))).zipIdx).map
      (fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs) =
      (itemStages.zipIdx).map stageStmtFn := by
    simp only [hEMin, Option.getD_some, itemStages, stageStmtFn, partitionSyncStages_map]
    refine List.ext_getElem (by simp) fun idx h1 h2 => ?_; simp [List.getElem_zipIdx]
  rw [hMapStages] at hSubBlk
  obtain ⟨preStgStmts, curStgStmt, postStgStmts, stStage, hEqStg, hPreStgEv, hSubStg⟩ :=
    prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) hSubBlk
  obtain ⟨preZ, curZ, postZ, hZipEq, hPreZMap, hCurZEq, _⟩ := list_map_split hEqStg
  subst hPreZMap; subst hCurZEq
  have hAdvStages : ∀ (doneStgs remZ : List (List ScopeItem × Nat)) (remItems : List (List ScopeItem))
      (curDone : DonePred) (curSt stOut : RuntimeState),
      itemStages = doneStgs.map Prod.fst ++ remItems →
      remZ = remItems.zipIdx doneStgs.length →
      ∀ p1 p2, remZ = p1 ++ p2 →
        SimInv ctx r envIn live_f curDone curSt →
        ScopePreDone ctx r envIn curDone (doneStgs.map Prod.fst).flatten →
        SlideCarryInv ctx r envIn curDone (doneStgs.map Prod.fst).flatten →
        semId.id < curSt.heap.allocs.length →
        SeqSemInvStage semId sci.syncStages numVal preIters.length doneStgs.length curSt.sems →
        EvalStmts ctx.rtEnv envIn curSt (p1.map stageStmtFn) (.ok stOut) →
        ∃ doneOut, SimInv ctx r envIn live_f doneOut stOut ∧
          ScopePreDone ctx r envIn doneOut ((doneStgs ++ p1).map Prod.fst).flatten ∧
          SlideCarryInv ctx r envIn doneOut ((doneStgs ++ p1).map Prod.fst).flatten := by
    intro doneStgs remZ remItems curDone curSt stOut hItEq hRemZ p1
    induction p1 generalizing doneStgs remZ remItems curDone curSt with
    | nil =>
      intro p2 _ hIC hPC hSC _ _ hEv; cases hEv; exact ⟨curDone, hIC, by simpa using hPC, by simpa using hSC⟩
    | cons z restP ihP =>
      intro p2 hSp hIC hPC hSC hSLt hStgI hEv
      cases remItems with
      | nil => simp [hRemZ] at hSp
      | cons curSl tailIt =>
        simp only [List.zipIdx_cons, List.cons_append] at hRemZ hSp
        rw [hRemZ] at hSp; simp only [List.cons.injEq] at hSp; rcases hSp with ⟨rfl, hRestZ⟩
        cases hEv with | cons_ok hEv1 hEvRest =>
          rename_i st₁
          have hsLt : doneStgs.length < sci.syncStages := by
            have := congrArg List.length hItEq; simp [hStagesLen] at this; omega
          have hSplitAll : ctx.ap.resolved.scopeItems r = (doneStgs.map Prod.fst).flatten ++ curSl ++ tailIt.flatten := by
            rw [← hStagesFlat, hItEq]; simp [List.append_assoc]
          let PostH : Heap → Prop := fun h =>
            ∃ d1, SimInv ctx r envIn live_f d1 { curSt with heap := h } ∧
              ScopePreDone ctx r envIn d1 ((doneStgs.map Prod.fst).flatten ++ curSl) ∧
              SlideCarryInv ctx r envIn d1 ((doneStgs.map Prod.fst).flatten ++ curSl)
          obtain ⟨⟨d1, hI1, hP1, hS1⟩, hL1, _, hStg1⟩ :=
            (emitSyncStage_spec (PostHeap := PostH) hS2 hsLt (Nat.le_refl _) hSLt hkLeNum rfl hLkSemF
              (hSFV.loopBounds_safe.1 eMin hEMin).1 hScV.step_safe.1 hLvF hEvMinF hEvStpF hPos hStgI
              fun stW hWH =>
                (scopeItems_slice_spec fuel hrLt hSplitAll (hIC.of_heap_eq hWH) hLCF hPC hSC hChild).conseq
                  fun stM ⟨d1, hIM, hPM, hSM, _, hLM, hSemM⟩ => ⟨⟨d1, hIM.of_heap_eq rfl, hPM, hSM⟩, hLM, hSemM⟩).sound _ hEv1
          have hNext := ihP (doneStgs ++ [(curSl, doneStgs.length)])
            (tailIt.zipIdx (doneStgs.length + 1)) tailIt d1 st₁
            (by rw [hItEq]; simp [List.append_assoc]) (by simp) p2 (by simp [hRestZ])
            (hI1.of_heap_eq rfl) (by simpa using hP1) (by simpa using hS1)
            (Nat.lt_of_lt_of_le hSLt hL1) (by simpa using hStg1) hEvRest
          simpa [List.append_assoc] using hNext
  obtain ⟨doneStg, hInvStg, hPreStg, hSlideStg⟩ :=
    hAdvStages [] itemStages.zipIdx itemStages done_in stIn stStage rfl rfl preZ (curZ :: postZ) hZipEq
      hInvF hPreF hSlideF (Nat.lt_of_lt_of_le hSemLt4 hLenIn)
      (hSemsIn.symm ▸ (by simpa using hSeq4 : SeqSemInv semId sci.syncStages numVal preIters.length _).toStage0 (by omega)) hPreStgEv
  have hFlatSplit : ctx.ap.resolved.scopeItems r = (preZ.map Prod.fst).flatten ++ curZ.1 ++ (postZ.map Prod.fst).flatten := by
    rw [← hStagesFlat]
    have hMapFst : (itemStages.zipIdx).map Prod.fst = itemStages := by
      refine List.ext_getElem (by simp) fun i h1 h2 => ?_; simp
    rw [← hMapFst, hZipEq]; simp [List.append_assoc]
  unfold stageStmtFn emitSyncStage at hSubStg
  obtain ⟨preW, sW, postW, stW, hEqW, hEvW, hSubW⟩ :=
    prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) hSubStg
  cases preW with
  | nil =>
    simp only [List.nil_append, List.cons_append, List.cons.injEq] at hEqW
    rcases hEqW with ⟨rfl, _⟩; cases hSubW
  | cons hdW preRest =>
    simp only [List.cons_append, List.cons.injEq] at hEqW
    rcases hEqW with ⟨rfl, hRestW⟩
    cases hEvW with | cons_ok hEvWait hEvRest =>
      rename_i stAfterW
      have hHeapW : stAfterW.heap = stStage.heap := by
        cases hEvWait with | check_pass hEvC _ =>
          exact evalSyncCheck_heap_eq (by
            unfold isSyncCheckExpr; simp_bool; right
            split <;> simp [isSemIntrinsic, isPureExprOptList, semPtrExpr, Expr.bufferAt, isPureIntrinsic,
              Expr.div, Expr.sub, isPureExpr, (hSFV.loopBounds_safe.1 eMin hEMin).1, hScV.step_safe.1]) hEvC
      cases postW with
      | nil =>
        have hSnoc := List.append_inj_right' hRestW rfl
        simp only [List.cons.injEq, and_true] at hSnoc; subst sW; cases hSubW
      | cons yW ysW =>
        have hMemIn : preRest ++ sW :: (yW :: ysW).dropLast = curZ.1.map (scopeItemFn ctx.al fuel) := by
          have hDrop := congrArg List.dropLast hRestW
          rw [List.dropLast_append_of_ne_nil (List.cons_ne_nil _ _),
            List.dropLast_singleton, List.append_nil] at hDrop
          have hDropR : (preRest ++ sW :: yW :: ysW).dropLast = preRest ++ sW :: (yW :: ysW).dropLast := by
            rw [List.dropLast_append_of_ne_nil (List.cons_ne_nil _ _), List.dropLast_cons_of_ne_nil (List.cons_ne_nil _ _)]
          rw [hDropR] at hDrop; exact hDrop.symm
        obtain ⟨c, done₁, hc1, hcLt, hParC, hInv1, hPreC, hSubC⟩ :=
          prefixEval_scopeItems_slice hrLt hFlatSplit (hInvStg.of_heap_eq hHeapW) hLCF hPreStg hSlideStg hChild
            hMemIn.symm hEvRest hSubW
        exact ⟨c, envIn, live_f, done₁, stW, hc1, hcLt, hParC, hInv1, hLCF, hPreC, hSubC⟩

theorem prefixEval_makeLoop_parLoop {ctx : SimCtx}
    {sym : Var} {mwE : Expr} {bounds : IntervalExpr} {stepE? : Option Expr} {rawBody : Stmt}
    {envRaw : Env} {stRaw : RuntimeState}
    (hMwNe : mwE ≠ Stmt.loopSerial) :
    ∀ (fuel : Nat) (r : LoopRef) {env : Env} {live : LiveMap} {done : DonePred} {st : RuntimeState},
      r < ctx.spec.loops.size → ctx.spec.loops.size - r < fuel →
      SimInv ctx (ctx.spec.loops.parentOf r) env live done st →
      (r = 0 → LiveBeforeScope ctx 0 live) → (1 ≤ r → LiveComplete ctx (ctx.spec.loops.parentOf r) live) →
      ScopePreDone ctx r env done [] →
      PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw (makeLoop ctx.al fuel r) env st →
      Nonempty (RawLoopMatch ctx sym mwE bounds stepE? rawBody envRaw stRaw)
  | 0, _, _, _, _, _, _, hFuel, _, _, _, _, _ => by omega
  | fuel + 1, r, env, live, done, st, hrLt, hFuel, hInvIn, hLBS0, hLCPar, hPreIn, hPre => by
    have hv := ctx.ha.resolved_valid
    have hChild : ChildLoopHyp ctx fuel r := fun c hc1 hcLt hParC envC liveC doneC stC hInvC hLCC hPreC => by
      have hParLtC : r < c := hParC ▸ LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
      have hFuelC : ctx.spec.loops.size - c < fuel := Nat.lt_of_lt_of_le (Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC) (Nat.lt_succ_iff.mp hFuel)
      exact hParC ▸ makeLoop_spec fuel c hcLt hFuelC (hParC.symm ▸ hInvC) (fun h0 => absurd h0 (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCC) hPreC
    have hRecChild : ∀ {c : LoopRef} {envC : Env} {liveC : LiveMap} {doneC : DonePred} {stC : RuntimeState},
        1 ≤ c → c < ctx.spec.loops.size → ctx.spec.loops.parentOf c = r →
        SimInv ctx r envC liveC doneC stC → LiveComplete ctx r liveC →
        ScopePreDone ctx c envC doneC [] →
        PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw (makeLoop ctx.al fuel c) envC stC →
        Nonempty (RawLoopMatch ctx sym mwE bounds stepE? rawBody envRaw stRaw) :=
      fun {c _ _ _ _} hc1 hcLt hParC hInvC hLCC hPreC hSubC => by
        have hParLtC : r < c := hParC ▸ LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
        have hFuelC : ctx.spec.loops.size - c < fuel := Nat.lt_of_lt_of_le (Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC) (Nat.lt_succ_iff.mp hFuel)
        exact prefixEval_makeLoop_parLoop hMwNe fuel c hcLt hFuelC
          (hParC.symm ▸ hInvC) (fun h0 => absurd h0 (Nat.ne_of_gt hc1)) (fun _ => hParC.symm ▸ hLCC) hPreC hSubC
    by_cases hr0 : r = 0
    · subst hr0
      simp only [makeLoop, beq_self_eq_true, ↓reduceIte] at hPre
      obtain ⟨hSub, hNd, hNone, hOrd, hParAvail, hNewEmpty, hOwnedNew, hMkLC⟩ :=
        ownedSorted_preconditions (ctx := ctx) (st_r := st) hrLt (hLBS0 rfl)
      obtain ⟨envIn, stIn, hPath, hSubBlock⟩ := prefixEval_foldr_emitBufferDecl_to_declPath _ hPre
      obtain ⟨live_f, done_in, hInvF, hPreF, hSlideF, _, _, hLvOut, hLvIn, _, _, _⟩ :=
        scopeOwnedNodes_enter_declPath _ hSub hNd hNone hOrd hParAvail (Nat.le_refl _)
          hNewEmpty hOwnedNew hInvIn hPreIn (fun h => absurd h (by decide)) hPath
      obtain ⟨preS, s₀, postS, st₁, hEq, hPreEv, hSubItem⟩ :=
        prefixEval_mkBlock (by intro h; cases h) (fun _ h => by cases h) hSubBlock
      obtain ⟨c, done₁, hc1, hcLt, hParC, hInv1, hPreC, hSubC⟩ :=
        prefixEval_scopeItems_slice hrLt (pref := []) (slice := ctx.ap.resolved.scopeItems 0) (tail := [])
          (by simp) hInvF (hMkLC live_f hLvOut hLvIn) hPreF hSlideF hChild hEq hPreEv hSubItem
      exact hRecChild hc1 hcLt hParC hInv1 (hMkLC live_f hLvOut hLvIn) hPreC hSubC
    · have hr1 : 1 ≤ r := Nat.pos_of_ne_zero hr0
      obtain ⟨sa, _, hFind, _, hScV⟩ := ctx.ha.scopes_complete r hr1 hrLt
      obtain ⟨sfi, sa', hSfi, hSa', hSFV⟩ := ctx.hf.scopeFolds_complete r hr1 hrLt
      rw [hFind, Option.some.injEq] at hSa'; subst sa'
      obtain ⟨sa2, sfi2, sci, hSa2, hSfi2, hSci, hScCV⟩ := ctx.hf.scopeConcs_complete r hr1 hrLt
      rw [hFind, Option.some.injEq] at hSa2; subst sa2; rw [hSfi, Option.some.injEq] at hSfi2; subst sfi2
      have hEffMW : ctx.fp.effectiveMaxWorkersAt r = sci.effectiveMaxWorkers := by
        unfold FoldedPipeline.effectiveMaxWorkersAt; rw [hSci]
      simp only [makeLoop, beq_false_of_ne hr0, Bool.false_eq_true, ↓reduceIte, hFind, hSfi, hSci, hEffMW] at hPre
      have hParLtR := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hr1) hrLt
      have hParLt := Nat.lt_trans hParLtR hrLt
      set loopBody : Stmt :=
        (ctx.ap.resolved.loopCrops r).foldr (fun (buf, dim) acc =>
          .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
          (emitLoopCrops ctx.al r
            ((sortNodesByAliasDepth ctx.al.forest (scopeOwnedNodes ctx.ap r)).foldr (emitBufferDecl ctx.al)
              (if 2 ≤ sci.syncStages then
                match sci.semSym? with
                | some semSym =>
                  Stmt.mkBlock (((partitionSyncStages sci.syncStages ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))).zipIdx).map
                    fun (stgs, s) => emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages s stgs)
                | none => Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel))
              else Stmt.mkBlock ((ctx.ap.resolved.scopeItems r).map (scopeItemFn ctx.al fuel)))))
      set loopStmt : Stmt := .loop sa.loopVar sci.effectiveMaxWorkers sfi.loopBounds (some sa.step) loopBody
      have hStepPeel : (∀ step, evalPureInt ctx.opEnv.exprFns env sa.step = .ok step → 0 < step) ∧
          PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
            (match sfi.origMinVar? with
              | some mv => .letStmt [(mv, sfi.loopBounds.min.getD (.const 0))] (emitSyncBuffers sci sa sfi loopStmt)
              | none => emitSyncBuffers sci sa sfi loopStmt) env st := by
        by_cases hStat : isStaticPosConst sa.step = true
        · simp only [hStat, ↓reduceIte] at hPre
          exact ⟨fun step hEvS => by cases hSE : sa.step <;> simp_all [isStaticPosConst, evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind], hPre⟩
        · simp only [hStat, Bool.false_eq_true, ↓reduceIte] at hPre
          have hPureC : isPureExpr (.lt (.const 0) sa.step) = true := by simp [Expr.lt, isPureExpr, hScV.step_safe.1]
          obtain ⟨hCs, hSubW⟩ := prefixEval_wrapChecks_loop (cs := [.check (.lt (.const 0) sa.step)])
            (fun s hs => by rw [List.mem_singleton] at hs; exact ⟨_, hs, hPureC⟩) (by simpa using hPre)
          cases hCs with | cons_ok hChk hNil =>
          cases hChk with | check_pass hEvC hTr =>
          obtain ⟨hPureEv, _⟩ := (evalExpr_of_pure_ok_iff hPureC).mp hEvC
          refine ⟨fun step hEvS => ?_, hSubW⟩
          have hLtPure : evalPureExpr ctx.opEnv.exprFns env (.lt (.const 0) sa.step) = .ok (.int (ofBool (decide (0 < step)))) :=
            evalPureInt_eq_ok_iff.mp <| by
              simpa [Expr.lt, evalIntBinOp] using evalPureInt_binOp (op := .lt) hScV.step_safe.1
                (show evalPureInt ctx.opEnv.exprFns env (.const 0) = .ok 0 by simp [evalPureInt, evalPureExpr, evalExpr, Except.map, bind, Except.bind]) hEvS
          rw [ctx.hRef.exprFns_eq, hLtPure, Except.ok.injEq] at hPureEv; subst hPureEv
          simpa [evalExpr_ofBool_truthy] using hTr
      obtain ⟨hStepPosEnv, hAfterStep⟩ := hStepPeel
      have hOmvPeel : ∃ loopEnv : Env,
          (∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → loopEnv w = env w) ∧
          (∀ iv : Interval, evalPureInterval ctx.opEnv.exprFns loopEnv sfi.loopBounds = .ok (some iv.min, some iv.max) →
            SimInv ctx (ctx.spec.loops.parentOf r) loopEnv live done st ∧
            (∀ mv, sfi.origMinVar? = some mv → loopEnv mv = some (.int iv.min))) ∧
          PrefixEval ctx.rtEnv (.loop sym mwE bounds stepE? rawBody) envRaw stRaw
            (emitSyncBuffers sci sa sfi loopStmt) loopEnv st := by
        cases hOmv : sfi.origMinVar? with
        | none =>
          rw [hOmv] at hAfterStep
          exact ⟨env, fun _ _ => rfl, fun _ _ => ⟨hInvIn, fun _ hm => by cases hm⟩, hAfterStep⟩
        | some mv =>
          rw [hOmv] at hAfterStep
          obtain ⟨eMin, hEMin⟩ : ∃ eMin, sfi.loopBounds.min = some eMin := by
            have := hSFV.loopBounds_bounded; simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at this; exact this.1
          have hEMinSafe := hSFV.loopBounds_safe.1 eMin hEMin
          simp only [hEMin, Option.getD_some] at hAfterStep
          cases hAfterStep with | let_stmt hEvLets hSubSync =>
            simp only [evalLetExprBindings, bind, Except.bind] at hEvLets
            split_ok hEvLets : evalExpr ctx.rtEnv.exprFns (fun _ => true) env st eMin => ⟨val, st₁⟩, hEvVal
            peel_monad at hEvLets; rcases hEvLets with ⟨rfl, rfl⟩
            obtain ⟨hPureVal, rfl⟩ := (evalExpr_of_pure_ok_iff hEMinSafe.1).mp hEvVal
            rw [ctx.hRef.exprFns_eq] at hPureVal
            have hAgPar : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → (env.set mv val) w = env w := fun w hw =>
              Env.set_ne env _ (origMinVar_ne_of_okVarAtFoldScope_not_anc ctx.hf hr1 hrLt hParLt
                (fun hA => Nat.not_le.mpr hParLtR (LoopNest.Ancestor_le hv.tree_wf hParLt hA)) hSfi hOmv hw)
            refine ⟨env.set mv val, hAgPar, fun iv hEvLB => ?_, by simpa [applyLetEnv] using hSubSync⟩
            have hValEq : val = .int iv.min := Except.ok.inj (hPureVal.symm.trans
              ((evalPureExpr_agreeOn ctx.opEnv.exprFns eMin fun w hw => hAgPar w (hEMinSafe.2.2 w hw)).symm.trans
                (evalPureInt_eq_ok_iff.mp (by have h := ((evalPureInterval_iff ..).mp hEvLB).1; rwa [hEMin] at h))))
            subst val
            exact ⟨hInvIn.set_origMinVar hr1 hrLt hSfi hOmv iv.min, fun mv' hm' => by simp only [Option.some.injEq] at hm'; subst mv'; simp [Env.set]⟩
      obtain ⟨loopEnv, hAgLoop, hInvLoopOfLB, hSyncPre⟩ := hOmvPeel
      have hStepPosLoop : ∀ step, evalPureInt ctx.opEnv.exprFns loopEnv sa.step = .ok step → 0 < step := fun step hEvS =>
        hStepPosEnv step ((evalPureInt_agreeOn_scope hScV.step_safe fun w hw0 =>
          hAgLoop w (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hParLt)
            ((okVarAtFoldScope_zero_iff ctx.hf).mpr hw0))).symm.trans hEvS)
      rcases hScCV.mode_trichotomy with
          ⟨_, hS0, hEffSer, _, _⟩
        | ⟨hDP, hS0, _, _, _, _⟩
        | ⟨_, hS2, hSLe, _, semSym, initVar, hSem, hInit, hNeVar⟩
      · simp only [loopStmt, loopBody, hS0, show ¬ (2 ≤ (0 : Nat)) by omega, ↓reduceIte, emitSyncBuffers] at hSyncPre
        cases hSyncPre with
        | here => exact False.elim (hMwNe hEffSer)
        | loop hMw hBnd hStp hIters hPreIters hSubBody =>
          obtain ⟨c, envC, liveC, doneC, stC, hc1, hcLt, hParC, hInvC, hLCC, hPreC, hSubC⟩ :=
            prefixEval_makeLoop_nonSync_step hr1 hrLt hFind hSfi hScCV (hLCPar hr1) hPreIn hAgLoop
              hStepPosLoop hInvLoopOfLB hChild hMw hBnd hStp hIters hPreIters hSubBody
          exact hRecChild hc1 hcLt hParC hInvC hLCC hPreC hSubC
      · simp only [loopStmt, loopBody, hS0, show ¬ (2 ≤ (0 : Nat)) by omega, ↓reduceIte, emitSyncBuffers] at hSyncPre
        cases hSyncPre with
        | here =>
          exact ⟨⟨r, hr1, hrLt, fuel, hFuel, sa, sfi, sci, hFind, hSfi, hSci, hScCV,
            rfl, rfl, rfl, rfl, by simp [hS0], live, done, hLCPar hr1, hStepPosLoop, hInvLoopOfLB,
            Or.inl ⟨hDP, hS0⟩⟩⟩
        | loop hMw hBnd hStp hIters hPreIters hSubBody =>
          obtain ⟨c, envC, liveC, doneC, stC, hc1, hcLt, hParC, hInvC, hLCC, hPreC, hSubC⟩ :=
            prefixEval_makeLoop_nonSync_step hr1 hrLt hFind hSfi hScCV (hLCPar hr1) hPreIn hAgLoop
              hStepPosLoop hInvLoopOfLB hChild hMw hBnd hStp hIters hPreIters hSubBody
          exact hRecChild hc1 hcLt hParC hInvC hLCC hPreC hSubC
      · obtain ⟨lbLo, lbHi, stepVal, st_init, hLB, hStp, hPos, hLenInit, hInvInit, hSeq0, hLiveLt, hBindOMVAlloc, hLoopPre⟩ :=
          prefixEval_syncInit_enter hMwNe hr1 hrLt hFind hSfi hSci hS2 hSem hInit hNeVar hAgLoop hStepPosEnv hInvLoopOfLB hSyncPre
        set semId : AllocId := ⟨st.heap.allocs.length⟩
        set numVal := slinkyDiv (lbHi - lbLo) stepVal
        set colMaxVal := max numVal (-1)
        set env_alloc := loopEnv.set semSym (.buf (mkSemBuf semId sci.syncStages colMaxVal))
        have hAgAlloc : ∀ w, OkVarAtFoldScope ctx.fp (ctx.spec.loops.parentOf r) w → env_alloc w = loopEnv w := fun w hw =>
          Env.set_ne loopEnv _ (semVar_ne_okVarAtFoldScope hSci (by simp [hSem]) hw)
        have hLBAlloc : evalPureInterval ctx.opEnv.exprFns env_alloc sfi.loopBounds = .ok (some lbLo, some lbHi) :=
          (evalPureInterval_agreeOn_foldScope hSFV.loopBounds_safe hAgAlloc).trans hLB
        have hStpAlloc : evalPureInt ctx.opEnv.exprFns env_alloc sa.step = .ok stepVal :=
          (evalPureInt_agreeOn_scope hScV.step_safe fun w hw0 =>
            hAgAlloc w (okVarAtFoldScope_mono ctx.ha.spec_eq (LoopNest.root_ancestor hv.tree_wf hParLt) ((okVarAtFoldScope_zero_iff ctx.hf).mpr hw0))).trans hStp
        have hStepPosAlloc : ∀ step', evalPureInt ctx.opEnv.exprFns env_alloc sa.step = .ok step' → 0 < step' := fun step' h' => by
          rw [hStpAlloc, Except.ok.injEq] at h'; subst step'; exact hPos
        have hLkSem : env_alloc.lookupBuf semSym = some (mkSemBuf semId sci.syncStages colMaxVal) := by
          simp [env_alloc, env_lookupBuf_set_same]
        simp only [loopStmt, loopBody, hS2, ↓reduceIte, hSem] at hLoopPre
        generalize hEA : env_alloc = envA at hLoopPre
        cases hLoopPre with
        | here =>
          subst hEA
          refine ⟨⟨r, hr1, hrLt, fuel, hFuel, sa, sfi, sci, hFind, hSfi, hSci, hScCV,
            rfl, rfl, rfl, rfl, by simp [hS2, hSem], live, done, hLCPar hr1, hStepPosAlloc,
            fun iv hEv => by
              rw [hLBAlloc, Except.ok.injEq, Prod.mk.injEq, Option.some.injEq, Option.some.injEq] at hEv
              rcases iv with ⟨a, b⟩; simp only at hEv; rcases hEv with ⟨rfl, rfl⟩
              exact ⟨hInvInit, hBindOMVAlloc⟩,
            Or.inr ⟨⟨semSym, initVar, semId, lbLo, lbHi, stepVal, hS2, hSLe, hSem, hInit, hNeVar,
              hLenInit.symm, hLBAlloc, hStpAlloc, hPos, hLkSem, hSeq0, hLiveLt⟩⟩⟩⟩
        | loop hMw hBnd hStp' hIters hPreIters hSubBody =>
          subst hEA
          have hPreL0 : ScopePreDone ctx r env_alloc done [] :=
            scopePreDone_nil_agreeOn_parent hPreIn fun w hw => (hAgAlloc w hw).trans (hAgLoop w hw)
          obtain ⟨c, envC, liveC, doneC, stC, hc1, hcLt, hParC, hInvC, hLCC, hPreC, hSubC⟩ :=
            prefixEval_makeLoop_sync_step hr1 hrLt hFind hSfi hSci hScCV hS2 hSLe hSem (hLCPar hr1)
              hLBAlloc hStpAlloc hPos (by dsimp [semId]; omega) hInvInit hPreL0 hBindOMVAlloc hLkSem hSeq0 hChild
              hMw hBnd hStp' hIters hPreIters hSubBody
          exact hRecChild hc1 hcLt hParC hInvC hLCC hPreC hSubC

end Slinky.Builder
