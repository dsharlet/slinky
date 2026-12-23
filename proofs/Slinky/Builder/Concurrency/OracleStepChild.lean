/-
Child-loop entry, sync-buffer setup, and full `.running` statement dispatch (`step_execStmtSpec`)
for the concurrent swap oracle:
1. Structural, freshness, and sync-buffer helpers.
2. Child-loop entry & sync-buffer setup (`step_childPre`).
3. Full `.running` dispatch (`StepPostInvEx`, `step_rawScopeElem`, `step_scopeBody0_done`,
   `step_ownedDecls_full`, `step_emitLoopCrops_full`, `step_execStmtSpec`).
-/

module

public import Slinky.Builder.Concurrency.OracleStepCopy

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Structural, Freshness, & Sync-Buffer Helpers -/

theorem scopeEnvInv_clearLoc {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {rCur : LoopRef} {fuel : Nat} {loc : LocalAllocMap}
    {remCrops : List (Var × Nat)} {remEmitCrops remOwned : List BufferNode} {M : Var → Bool}
    (h : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc remCrops remEmitCrops remOwned M) :
    ScopeEnvInv oc envRawRoot rCur fuel env envRaw (fun _ => none) remCrops remEmitCrops remOwned M :=
  { hr1 := h.hr1, hrLt := h.hrLt, hFuel := h.hFuel, hSc := h.hSc, hBuf := h.hBuf
    hLoc := localLocPairOk_empty oc.N₀ oc.ctx.opEnv.exprFns env envRaw
    hRootCrops := h.hRootCrops, hOwnedRaw := h.hOwnedRaw }

/-- Purely syntactic scope-wrapper relation around `inner` (without variable-disjointness side
    conditions), used to align `implementCopiesAux` across `OuterWrapperStmt`. -/
inductive IsWrapperStep (inner : Stmt) : Stmt → Prop where
  | base : IsWrapperStep inner inner
  | cropDim {sym src d bnds body} : IsWrapperStep inner body → IsWrapperStep inner (.cropDim sym src d bnds body)
  | cloneBuffer {sym src body} : IsWrapperStep inner body → IsWrapperStep inner (.cloneBuffer sym src body)
  | cropBuffer {sym src bnds body} : IsWrapperStep inner body → IsWrapperStep inner (.cropBuffer sym src bnds body)
  | sliceBuffer {sym src atC body} : IsWrapperStep inner body → IsWrapperStep inner (.sliceBuffer sym src atC body)
  | sliceDim {sym src d atC body} : IsWrapperStep inner body → IsWrapperStep inner (.sliceDim sym src d atC body)
  | transpose {sym src perm body} : IsWrapperStep inner body → IsWrapperStep inner (.transpose sym src perm body)
  | allocate {sym stg es dims body} : IsWrapperStep inner body → IsWrapperStep inner (.allocate sym stg es dims body)
  | makeBuffer {sym base? es? dims body} : IsWrapperStep inner body → IsWrapperStep inner (.makeBuffer sym base? es? dims body)

theorem isWrapperStep_outerWrapper_implementCopies {semSym : Var} {kE : Expr}
    {rawInner optInner : List Stmt} {rawS : Stmt} {nxt : Nat}
    (hRaw : IsWrapperStep (.block rawInner) rawS)
    (hOpt : OuterWrapperStmt semSym kE (.block optInner) (implementCopiesAux rawS nxt).1) :
    (implementCopiesAux (.block rawInner) nxt).1 = .block optInner := by
  induction hRaw with
  | base =>
    simp only [implementCopiesAux] at hOpt ⊢
    cases hOpt with | base => rfl
  | cropDim _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | cropDim _ _ hB => exact ih hB
  | cloneBuffer _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | cloneBuffer _ _ hB => exact ih hB
  | cropBuffer _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | cropBuffer _ _ hB => exact ih hB
  | sliceBuffer _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | sliceBuffer _ _ hB => exact ih hB
  | sliceDim _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | sliceDim _ _ hB => exact ih hB
  | transpose _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | transpose _ _ hB => exact ih hB
  | allocate _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | allocate _ _ hB => exact ih hB
  | makeBuffer _ ih => simp only [implementCopiesAux] at hOpt; cases hOpt with | makeBuffer _ _ hB => exact ih hB

private theorem isWrapperStep_emitBufferDecl {al : AliasedPipeline} {n : BufferNode} {inner body : Stmt}
    (h : IsWrapperStep inner body) : IsWrapperStep inner (emitBufferDecl al n body) := by
  have hC : IsWrapperStep inner (match n.uncroppedSym with | some u => .cloneBuffer u n.sym body | none => body) := by
    cases n.uncroppedSym with | none => exact h | some _ => exact .cloneBuffer h
  unfold emitBufferDecl; dsimp only
  cases al.forest.parentOf? n.sym with
  | none =>
    dsimp only
    cases al.forest.sharedSym? n.sym with
    | none => exact .allocate hC
    | some _ => exact .allocate (.cropBuffer hC)
  | some pr =>
    dsimp only
    cases pr.2.emitKind with
    | cropOnly nc =>
      cases nc with
      | false => exact .cropBuffer hC
      | true => exact .cloneBuffer hC
    | sliceView _ =>
      cases al.forest.viewTmpSym? n.sym with
      | none => exact .sliceBuffer hC
      | some _ => exact .sliceBuffer (.cropBuffer hC)
    | transposeView _ nc =>
      cases nc with
      | true => exact .transpose hC
      | false =>
        cases al.forest.viewTmpSym? n.sym with
        | none => exact .transpose hC
        | some _ => exact .transpose (.cropBuffer hC)
    | shiftedMakeBuffer _ _ => exact .makeBuffer hC

theorem isWrapperStep_loopBody {oc : OracleLoopCtx} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} :
    IsWrapperStep (scopeBody0 oc rCur fuel sa sfi)
      ((oc.ctx.ap.resolved.loopCrops rCur).foldr (fun (buf, dim) acc =>
        .cropDim buf buf dim ⟨some (.var sa.loopVar), some (.sub (.add (.var sa.loopVar) sa.step) (.const 1))⟩ acc)
        (emitLoopCrops oc.ctx.al rCur
          ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr
            (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)))) := by
  have h1 : IsWrapperStep (scopeBody0 oc rCur fuel sa sfi)
      ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr
        (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) := by
    induction sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur) with
    | nil => exact .base
    | cons n _ ih => exact isWrapperStep_emitBufferDecl ih
  have h2 : IsWrapperStep (scopeBody0 oc rCur fuel sa sfi)
      (emitLoopCrops oc.ctx.al rCur ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr
        (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))) := by
    unfold emitLoopCrops
    induction loopCropNodes oc.ctx.ap rCur with
    | nil => exact h1
    | cons n _ ih =>
      simp only [List.foldr_cons]; split
      · exact ih
      · cases oc.ctx.fp.curBoundsAt rCur n.sym with | none => exact ih | some _ => exact .cropBuffer ih
  induction oc.ctx.ap.resolved.loopCrops rCur with
  | nil => exact h2
  | cons p _ ih => exact .cropDim ih

theorem scopeBody0_is_block_of_pipe {oc : OracleLoopCtx} {sci : ScopeConcInfo} {semSym : Var}
    (hSci : oc.ctx.fp.findScopeConc? oc.rRoot = some sci)
    (hS2 : 2 ≤ sci.syncStages) (hSLe : sci.syncStages ≤ (oc.ctx.ap.resolved.scopeItems oc.rRoot).length)
    (hSem : sci.semSym? = some semSym) :
    ∃ rawInner, scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot = .block rawInner := by
  unfold scopeBody0; rw [hSci]; dsimp only
  simp only [hS2, ↓reduceIte, hSem, mkBlock_eq_match_flat]
  set itemStmts := (oc.ctx.ap.resolved.scopeItems oc.rRoot).map (scopeItemFn oc.ctx.al oc.fuelRoot)
  set stages := partitionSyncStages sci.syncStages itemStmts
  have hLen : stages.length = sci.syncStages :=
    partitionSyncStages_length (by omega) (by simp only [itemStmts, List.length_map]; exact hSLe)
  have hGe2 : 2 ≤ (((stages.zipIdx).map fun (stgs, s) =>
      emitSyncStage semSym oc.saRoot.loopVar (oc.sfiRoot.loopBounds.min.getD (.const 0)) oc.saRoot.step sci.syncStages s stgs).flatMap flatStmtItem).length := by
    have hPos : 0 < stages.length := by omega
    cases hSt : stages with
    | nil => rw [hSt] at hPos; simp at hPos
    | cons s0 rest =>
      have hEach : ∀ stgs s, 2 ≤ (flatStmtItem (emitSyncStage semSym oc.saRoot.loopVar
          (oc.sfiRoot.loopBounds.min.getD (.const 0)) oc.saRoot.step sci.syncStages s stgs)).length := by
        intro stgs s; unfold emitSyncStage; rw [mkBlock_eq_match_flat]
        set wS : Stmt := .check (.intrinsic .semaphoreWait _)
        set sS : Stmt := .check (.intrinsic .semaphoreSignal _)
        have hF : ([wS] ++ stgs ++ [sS]).flatMap flatStmtItem = wS :: (stgs.flatMap flatStmtItem ++ [sS]) := by
          simp [flatStmtItem, wS, sS, List.flatMap_append]
        rw [hF]; cases stgs.flatMap flatStmtItem with
        | nil => simp [flatStmtItem]
        | cons _ _ => simp [flatStmtItem]
      simp only [List.zipIdx_cons, List.map_cons, List.flatMap_cons, List.length_append]
      have := hEach s0 0; omega
  cases hF : (((stages.zipIdx).map fun (stgs, s) =>
      emitSyncStage semSym oc.saRoot.loopVar (oc.sfiRoot.loopBounds.min.getD (.const 0)) oc.saRoot.step sci.syncStages s stgs).flatMap flatStmtItem) with
  | nil => rw [hF] at hGe2; simp at hGe2
  | cons a rest =>
    cases rest with
    | nil => rw [hF] at hGe2; simp at hGe2
    | cons b rs => exact ⟨a :: b :: rs, rfl⟩

private theorem sameOuterStmt_of_copyEdge {loc : LocalAllocMap} {oc : OracleLoopCtx}
    {copyOp : Option CopyOpId} {o : FuncOutput} {sinp : SanitizedFuncInput}
    {padSym? : Option Var} {s1 : Stmt}
    (hSO : SameOuterStmt loc (emitCopyEdge oc.ctx.al copyOp o sinp padSym?) s1) :
    s1 = emitCopyEdge oc.ctx.al copyOp o sinp padSym? := by
  have hS0 : ∀ {l : LocalAllocMap} {t : Stmt},
      SameOuterStmt l (copyEdgeS0 oc copyOp o sinp padSym?) t → t = copyEdgeS0 oc copyOp o sinp padSym? := by
    intro l t h; unfold copyEdgeS0 at h ⊢; cases h; rfl
  have hS1 : ∀ {l : LocalAllocMap} {t : Stmt},
      SameOuterStmt l (copyEdgeS1 oc copyOp o sinp padSym?) t → t = copyEdgeS1 oc copyOp o sinp padSym? := by
    intro l t h; unfold copyEdgeS1 at h ⊢; dsimp only at h ⊢
    by_cases hc : sinp.outputSlice.any Option.isSome = true
    · simp only [hc, ↓reduceIte] at h ⊢; cases h with | sliceBuffer hb => exact congrArg _ (hS0 hb)
    · simp only [hc] at h ⊢; exact hS0 h
  have hS2 : ∀ {l : LocalAllocMap} {t : Stmt},
      SameOuterStmt l (copyEdgeS2 oc copyOp o sinp padSym?) t → t = copyEdgeS2 oc copyOp o sinp padSym? := by
    intro l t h; unfold copyEdgeS2 at h ⊢; dsimp only at h ⊢
    by_cases hc : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) = true
    · simp only [hc, ↓reduceIte] at h ⊢; cases h with | cropBuffer hb => exact congrArg _ (hS1 hb)
    · simp only [hc] at h ⊢; exact hS1 h
  have hEq : emitCopyEdge oc.ctx.al copyOp o sinp padSym? =
      if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
      then .cropBuffer ⟨oc.ctx.al.nextVarId⟩ (inputSymForUse oc.ctx.ap sinp.orig.buffer) sinp.inputCrop
        (copyEdgeS2 oc copyOp o sinp padSym?)
      else copyEdgeS2 oc copyOp o sinp padSym? := by
    unfold emitCopyEdge copyEdgeS2 copyEdgeS1 copyEdgeS0; simp only [oc.ctx.ha.spec_eq]
  rw [hEq] at hSO ⊢
  by_cases hc : (!edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig) = true
  · simp only [hc, ↓reduceIte] at hSO ⊢; cases hSO with | cropBuffer hb => exact congrArg _ (hS2 hb)
  · simp only [hc] at hSO ⊢; exact hS2 hSO

private theorem implementCopiesListAux_append_local (xs ys : List Stmt) (nxt : Nat) :
    implementCopiesListAux (xs ++ ys) nxt =
      let r1 := implementCopiesListAux xs nxt
      let r2 := implementCopiesListAux ys r1.2
      (r1.1 ++ r2.1, r2.2) := by
  induction xs generalizing nxt with
  | nil => simp [implementCopiesListAux]
  | cons x rest ih => simp only [List.cons_append, implementCopiesListAux, ih]

private theorem implementCopiesAux_of_noHeap_aux :
    ∀ (n : Nat),
      (∀ (s : Stmt), sizeOf s ≤ n → stmtNoHeap s = true → ∀ nxt, implementCopiesAux s nxt = (s, nxt)) ∧
      (∀ (ss : List Stmt), sizeOf ss ≤ n → stmtListNoHeap ss = true → ∀ nxt, implementCopiesListAux ss nxt = (ss, nxt)) := by
  intro n; induction n using Nat.strong_induction_on with
  | ind n ih =>
    constructor
    · intro s hle hNH nxt
      cases s with
      | nop | check _ => rfl
      | callStmt _ _ _ _ _ | copyStmt _ _ _ _ _ _ | async _ _ _ => simp [stmtNoHeap] at hNH
      | block xs =>
        simp only [stmtNoHeap] at hNH
        simp only [implementCopiesAux, (ih _ (by simp at hle; omega)).2 xs le_rfl hNH nxt]
      | letStmt _ b _ _ _ | loop _ _ _ _ b | allocate _ _ _ _ b | makeBuffer _ _ _ _ b
      | cloneBuffer _ _ b | cropBuffer _ _ _ b | cropDim _ _ _ _ b | sliceBuffer _ _ _ b
      | sliceDim _ _ _ _ b | transpose _ _ _ b =>
        simp only [stmtNoHeap] at hNH
        simp only [implementCopiesAux, (ih _ (by simp at hle; omega)).1 b le_rfl hNH nxt]
    · intro ss hle hNH nxt
      cases ss with
      | nil => rfl
      | cons x rest =>
        simp only [stmtListNoHeap, Bool.and_eq_true] at hNH
        simp only [implementCopiesListAux,
          (ih _ (by simp at hle; omega)).1 x le_rfl hNH.1 nxt,
          (ih _ (by simp at hle; omega)).2 rest le_rfl hNH.2 nxt]

private theorem implementCopiesListAux_of_noHeap {ss : List Stmt} (hNH : ∀ u ∈ ss, stmtNoHeap u = true) (nxt : Nat) :
    implementCopiesListAux ss nxt = (ss, nxt) :=
  (implementCopiesAux_of_noHeap_aux (sizeOf ss)).2 ss le_rfl
    (stmtListNoHeap_iff_all.trans (List.all_eq_true.mpr hNH)) nxt

private theorem sameOuterStmtList_append_singleton {loc : LocalAllocMap} {xs ys : List Stmt} {last : Stmt}
    (h : SameOuterStmtList loc (xs ++ [last]) ys) :
    ∃ xs' last', ys = xs' ++ [last'] ∧ SameOuterStmtList loc xs xs' ∧ SameOuterStmt loc last last' := by
  induction xs generalizing ys with
  | nil =>
    cases h with
    | cons hLast hNil =>
      cases hNil with | nil => exact ⟨[], _, rfl, .nil loc, hLast⟩
  | cons a rest ih =>
    cases h with
    | cons hA hRest =>
      obtain ⟨xs', last', rfl, hSOxs, hSOlast⟩ := ih hRest
      exact ⟨_ :: xs', last', rfl, .cons hA hSOxs, hSOlast⟩

private theorem sameOuterStmtList_noHeap_notPipeSig {oc : OracleLoopCtx} {loc : LocalAllocMap}
    {xs ys : List Stmt} (hSO : SameOuterStmtList loc xs ys)
    (h : ∀ u ∈ xs, stmtNoHeap u = true ∧ notPipeSig oc u) :
    ∀ u ∈ ys, stmtNoHeap u = true ∧ notPipeSig oc u := by
  induction xs generalizing ys with
  | nil => cases hSO; intro _ hm; cases hm
  | cons a rest ih =>
    cases hSO with
    | cons hA hRest =>
      intro u hu
      rcases List.mem_cons.mp hu with rfl | hR
      · obtain ⟨hNH, hNS⟩ := h a List.mem_cons_self
        exact ⟨stmtNoHeap_sameOuter hA hNH, notPipeSig_sameOuter hA hNS⟩
      · exact ih hRest (fun x hx => h x (List.mem_cons_of_mem _ hx)) u hR

private theorem childLoopBody3_notClosure {oc : OracleLoopCtx} {fuelChild : Nat} {c : LoopRef}
    {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo} {loc : LocalAllocMap} {s1 : Stmt} {nxt : Nat}
    (hc1 : 1 ≤ c) (hSaC : oc.ctx.ap.findScope? c = some saC) (hSfiC : oc.ctx.fp.findScopeFold? c = some sfiC)
    (hSO : SameOuterStmt loc (childLoopBody3 oc fuelChild c saC sfiC) s1) :
    isClosureStmt (implementCopiesAux s1 nxt).1 = false := by
  have hML := stmtHasNoClosures_makeLoop oc.ctx.al (fuelChild + 1) c
  have hCNe0 : (c == 0) = false := beq_false_of_ne (Nat.ne_of_gt hc1)
  have hMakeEq : makeLoop oc.ctx.al (fuelChild + 1) c =
      if isStaticPosConst saC.step then childLoopWithOrigMin oc fuelChild c saC sfiC
      else Stmt.mkBlock [.check (.lt (.const 0) saC.step), childLoopWithOrigMin oc fuelChild c saC sfiC] := by
    simp only [makeLoop, hCNe0, Bool.false_eq_true, ↓reduceIte, hSaC, hSfiC]; rfl
  rw [hMakeEq] at hML
  have hOMV_NC : stmtHasNoClosures (childLoopWithOrigMin oc fuelChild c saC sfiC) = true := by
    split at hML
    · exact hML
    · have hFlatW : flatStmtItem (childLoopWithOrigMin oc fuelChild c saC sfiC) = [childLoopWithOrigMin oc fuelChild c saC sfiC] := by
        unfold childLoopWithOrigMin childLoopWithSync
        cases sfiC.origMinVar? with
        | some _ => rfl
        | none =>
          cases oc.ctx.fp.findScopeConc? c with
          | none => rfl
          | some sci => dsimp only; unfold emitSyncBuffers; split; · cases sci.semSym? <;> cases sci.semInitVar? <;> rfl
                        · rfl
      rw [mkBlock_eq_match_flat] at hML
      simp only [List.flatMap_cons, List.flatMap_nil, List.append_nil] at hML
      rw [hFlatW] at hML
      simp only [flatStmtItem, List.singleton_append, stmtHasNoClosures, stmtListHasNoClosures, Bool.true_and, Bool.and_true] at hML
      exact hML
  have hSync_NC : stmtHasNoClosures (childLoopWithSync oc fuelChild c saC sfiC) = true := by
    unfold childLoopWithOrigMin at hOMV_NC
    cases hM : sfiC.origMinVar? with
    | none => simpa [hM] using hOMV_NC
    | some _ => simpa [hM, stmtHasNoClosures] using hOMV_NC
  have hLoop_NC : stmtHasNoClosures (childLoopStmt oc fuelChild c saC sfiC) = true := by
    unfold childLoopWithSync at hSync_NC
    cases hSci : oc.ctx.fp.findScopeConc? c with
    | none => simpa [hSci] using hSync_NC
    | some sci =>
      simp only [hSci, emitSyncBuffers] at hSync_NC
      split at hSync_NC; swap; · exact hSync_NC
      cases hSem : sci.semSym? with
      | none => simp [hSem] at hSync_NC; exact hSync_NC
      | some semSym =>
        cases hInit : sci.semInitVar? with
        | none => simp [hSem, hInit] at hSync_NC; exact hSync_NC
        | some initVar =>
          simp only [hSem, hInit, stmtHasNoClosures] at hSync_NC
          rw [mkBlock_eq_match_flat] at hSync_NC
          set xs := ((List.range sci.syncStages).map fun (s : Nat) =>
              Stmt.check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])) ++
            ((List.range sci.syncStages).map fun (j : Nat) =>
              .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (sci.syncStages : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])) ++
            [.loop initVar (.const 1) ⟨some (.const 0), some (Expr.div (.sub (sfiC.loopBounds.max.getD (.const 0)) (sfiC.loopBounds.min.getD (.const 0))) saC.step)⟩ (some (.const 1))
              (Stmt.mkBlock ((List.range (sci.syncStages + 1)).map fun (s : Nat) =>
                .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]))),
             childLoopStmt oc fuelChild c saC sfiC]
          have hFlatMem : childLoopStmt oc fuelChild c saC sfiC ∈ xs.flatMap flatStmtItem :=
            List.mem_flatMap.mpr ⟨childLoopStmt oc fuelChild c saC sfiC, by simp [xs], List.mem_cons_self⟩
          cases hF : xs.flatMap flatStmtItem with
          | nil => rw [hF] at hFlatMem; cases hFlatMem
          | cons a rest =>
            rw [hF] at hSync_NC hFlatMem
            cases rest with
            | nil => simp only [List.mem_singleton] at hFlatMem; exact hFlatMem ▸ hSync_NC
            | cons b rs =>
              have hAll : ∀ ys, stmtListHasNoClosures ys = true → ∀ u ∈ ys, stmtHasNoClosures u = true := by
                intro ys; induction ys with
                | nil => intro _ _ h; cases h
                | cons y r ih =>
                  intro h u hu; simp only [stmtListHasNoClosures, Bool.and_eq_true] at h
                  exact (List.mem_cons.mp hu).elim (fun e => e ▸ h.1) (ih h.2 u)
              exact hAll _ hSync_NC _ hFlatMem
  have hBody3_NC : isClosureStmt (childLoopBody3 oc fuelChild c saC sfiC) = false := by
    unfold childLoopStmt at hLoop_NC; simp only [stmtHasNoClosures] at hLoop_NC
    cases hB : childLoopBody3 oc fuelChild c saC sfiC with
    | letStmt _ _ isCl _ _ => rw [hB] at hLoop_NC; cases isCl <;> simp [stmtHasNoClosures, isClosureStmt] at hLoop_NC ⊢
    | _ => rfl
  have hSO_nc : ∀ {l : LocalAllocMap} {a b : Stmt}, SameOuterStmt l a b → isClosureStmt a = false → isClosureStmt b = false := by
    intro l a b h hNC
    cases h with
    | @letStmt _ _ _ _ isCl _ _ _ => cases isCl <;> simp [isClosureStmt] at hNC ⊢
    | _ => rfl
  have hImp_nc : ∀ {s : Stmt}, isClosureStmt s = false → isClosureStmt (implementCopiesAux s nxt).1 = false := by
    intro s hNC
    cases s with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [isClosureStmt, implementCopiesAux] at hNC ⊢
    | copyStmt copyOp src srcX dst dstX pad? =>
      unfold implementCopiesAux lowerCopyStmt; split; · rfl
      cases dstX with
      | nil => rfl
      | cons d0 restX =>
        dsimp only; split
        · rfl
        · cases pad? <;> rfl
    | _ => simp [implementCopiesAux, isClosureStmt]
  exact hImp_nc (hSO_nc hSO hBody3_NC)

private theorem emitSyncBuffers_inits_props {oc : OracleLoopCtx} {sci : ScopeConcInfo}
    {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo} {semSym initVar : Var} {loopStmt : Stmt}
    (hS2 : 2 ≤ sci.syncStages) (hSem : sci.semSym? = some semSym) (hInit : sci.semInitVar? = some initVar)
    (hFlatLoop : flatStmtItem loopStmt = [loopStmt]) :
    let S := sci.syncStages
    let lbMinE := sfiC.loopBounds.min.getD (.const 0)
    let lbMaxE := sfiC.loopBounds.max.getD (.const 0)
    let numItersM1 := Expr.div (.sub lbMaxE lbMinE) saC.step
    let semDims : List DimExpr :=
      [ { bounds := ⟨some (.const 0), some (.const S)⟩, stride := none, foldFactor := none },
        { bounds := ⟨some (.const (-(S : Int))), some (Expr.max numItersM1 (.const (-1)))⟩, stride := none, foldFactor := none } ]
    ∃ inits : List Stmt,
      emitSyncBuffers sci saC sfiC loopStmt = .allocate semSym .stack (.const 1) semDims (.block (inits ++ [loopStmt])) ∧
      inits ≠ [] ∧
      ∀ u ∈ inits, stmtNoHeap u = true ∧ notPipeSig oc u := by
  dsimp only
  let S := sci.syncStages
  let lbMinE := sfiC.loopBounds.min.getD (.const 0)
  let lbMaxE := sfiC.loopBounds.max.getD (.const 0)
  let numItersM1 := Expr.div (.sub lbMaxE lbMinE) saC.step
  let initStageUnblocks : List Stmt := (List.range S).map fun (s : Nat) =>
    .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.const (-1))), some (.const 1)])
  let initBackpressure : List Stmt := (List.range S).map fun (j : Nat) =>
    .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (S : Int)) (.const (-((j + 1 : Nat) : Int)))), some (.const 1)])
  let initIterBody : Stmt := Stmt.mkBlock ((List.range (S + 1)).map fun (s : Nat) =>
    .check (.intrinsic .semaphoreInit [some (semPtrExpr semSym (.const (s : Int)) (.var initVar)), some (.const 0)]))
  let initLoop : Stmt := .loop initVar (.const 1) ⟨some (.const 0), some numItersM1⟩ (some (.const 1)) initIterBody
  let inits : List Stmt := initStageUnblocks ++ initBackpressure ++ [initLoop]
  refine ⟨inits, ?_, by simp [inits], fun u hu => ?_⟩
  · unfold emitSyncBuffers; simp only [hS2, ↓reduceIte, hSem, hInit]
    congr 1
    have hEqL : initStageUnblocks ++ initBackpressure ++ [initLoop, loopStmt] = inits ++ [loopStmt] := by
      simp [inits, List.append_assoc]
    rw [hEqL, mkBlock_eq_match_flat]
    have hFlatEach : ∀ x ∈ inits ++ [loopStmt], flatStmtItem x = [x] := fun x hx => by
      simp only [inits, List.mem_append, List.mem_singleton] at hx
      rcases hx with ((h1 | h2) | rfl) | rfl
      · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h1; rfl
      · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h2; rfl
      · rfl
      · exact hFlatLoop
    have hFlatId : ∀ xs : List Stmt, (∀ x ∈ xs, flatStmtItem x = [x]) → xs.flatMap flatStmtItem = xs := by
      intro xs hX; induction xs with
      | nil => rfl
      | cons a rest ih =>
        simp only [List.flatMap_cons, hX a List.mem_cons_self, List.singleton_append]
        exact congrArg (a :: ·) (ih fun y hy => hX y (List.mem_cons_of_mem _ hy))
    rw [hFlatId _ hFlatEach]
    have hLen : 2 ≤ (inits ++ [loopStmt]).length := by simp [inits, initStageUnblocks, initBackpressure]; omega
    cases hL : inits ++ [loopStmt] with
    | nil => rw [hL] at hLen; simp at hLen
    | cons a rest =>
      cases rest with
      | nil => rw [hL] at hLen; simp at hLen
      | cons _ _ => rfl
  · simp only [inits, List.mem_append, List.mem_singleton] at hu
    rcases hu with (h1 | h2) | rfl
    · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h1
      exact ⟨rfl, fun ps stg _ _ h => by unfold PipeSemSpec.sigStmt at h; cases h⟩
    · obtain ⟨_, _, rfl⟩ := List.mem_map.mp h2
      exact ⟨rfl, fun ps stg _ _ h => by unfold PipeSemSpec.sigStmt at h; cases h⟩
    · refine ⟨stmtNoHeap_mkBlock (List.all_eq_true.mpr fun x hx => ?_),
        fun ps stg _ _ h => by dsimp only [initLoop] at h; unfold PipeSemSpec.sigStmt at h; cases h⟩
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp hx; rfl

private theorem varInFpRange_fresh {ctx : SimCtx} {rCur : LoopRef} {w : Var}
    (hGe : ctx.ap.nextVarId ≤ w.id) (hLt : w.id < ctx.fp.nextVarId) :
    (∀ p ∈ ctx.ap.hoistedScalars, p.1 ≠ w) ∧
    (∀ v, isDeclaredBuf ctx rCur [] v →
      v ≠ w ∧ inputSymForUse ctx.ap v ≠ w ∧ emitBackingSymForAlias ctx.al v ≠ w) := by
  have hv := ctx.ha.resolved_valid
  have hSanI := ctx.ha.san_init; have hSanL := ctx.ha.san_wf.init_le; have hSanN := ctx.ha.san_next_le
  have hAlGe : ctx.fp.nextVarId ≤ ctx.al.nextVarId := ctx.hal.nextVarId_ge
  refine ⟨fun p hp hEq => by have := (ctx.ha.hoisted_ids_range p hp).2.1; rw [hEq] at this; omega, fun v hd => ?_⟩
  obtain ⟨vb, hfb⟩ := Option.isSome_iff_exists.mp (isDeclaredBuf_findBuffer?_isSome hd)
  have hvbM := (findBuffer?_eq_some_iff hv.buf_syms_nodup).mp hfb
  have hVlt := hvbM.2 ▸ (mem_buffers_sym_lt_nextVarId hv hvbM.1).2
  have hNeV : v ≠ w := fun h => by rw [h] at hVlt; omega
  have hNeIn : inputSymForUse ctx.ap v ≠ w := by
    unfold inputSymForUse; cases hfn : ctx.ap.findNode? v with
    | none => exact hNeV
    | some vn =>
      dsimp only; split
      · cases hu : vn.uncroppedSym with
        | none => exact hNeV
        | some u =>
          have huLt := (ctx.ha.uncropped_disjoint_hoisted vn ((findNode?_eq_some_iff ctx.ha.nodes_nodup).mp hfn).1 u hu).2.1
          intro h; simp only [Option.getD_some] at h; rw [h] at huLt; omega
      · exact hNeV
  have hNeBk : emitBackingSymForAlias ctx.al v ≠ w := by
    unfold emitBackingSymForAlias
    cases hExt : extOutAliasBaseSym? ctx.al v with
    | some extU =>
      unfold extOutAliasBaseSym? at hExt; split at hExt
      · obtain ⟨k, _, hEq⟩ := Option.map_eq_some_iff.mp hExt; subst extU
        intro h; have := congrArg Var.id h; dsimp only at this; omega
      · cases hExt
    | none =>
      unfold AliasedPipeline.backingSymForAlias
      cases hSh : ctx.al.forest.sharedSym? v with
      | some sh =>
        unfold AliasForest.sharedSym? at hSh
        obtain ⟨⟨_, s'⟩, hF, hS⟩ := Option.map_eq_some_iff.mp hSh; dsimp only at hS; subst s'
        have hShGe : ctx.fp.nextVarId ≤ sh.id :=
          (ctx.hal.fresh_syms_range sh (List.mem_append_left _ (List.mem_map.mpr ⟨_, List.mem_of_find?_eq_some hF, rfl⟩))).1
        dsimp only; intro h; rw [h] at hShGe; omega
      | none => exact hNeIn
  exact ⟨hNeV, hNeIn, hNeBk⟩

private theorem stmtMentionsVar_mkBlock_of_mem {xs : List Stmt} {u : Stmt} {v : Var}
    (hu : u ∈ xs.flatMap flatStmtItem) (hM : stmtMentionsVar v u = true) :
    stmtMentionsVar v (Stmt.mkBlock xs) = true := by
  have hAux : ∀ ys : List Stmt, u ∈ ys → stmtMentionsVar v u = true → stmtListMentionsVar v ys = true := by
    intro ys; induction ys with
    | nil => intro h; cases h
    | cons y rest ih =>
      intro h hm; simp only [stmtListMentionsVar, Bool.or_eq_true]
      exact (List.mem_cons.mp h).elim (fun e => .inl (e ▸ hm)) (fun hr => .inr (ih hr hm))
  rw [mkBlock_eq_match_flat]
  cases hF : xs.flatMap flatStmtItem with
  | nil => rw [hF] at hu; cases hu
  | cons a rest =>
    rw [hF] at hu
    cases rest with
    | nil => simp only [List.mem_singleton] at hu; exact hu ▸ hM
    | cons b rs => exact hAux (a :: b :: rs) hu hM

theorem stmtMentionsVar_scopeBody0_of_item {oc : OracleLoopCtx} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {it : ScopeItem} {u : Stmt} {v : Var}
    (hIt : it ∈ oc.ctx.ap.resolved.scopeItems rCur)
    (hu : u ∈ flatStmtItem (scopeItemFn oc.ctx.al fuel it))
    (hM : stmtMentionsVar v u = true) :
    stmtMentionsVar v (scopeBody0 oc rCur fuel sa sfi) = true := by
  have hInItemStmts : scopeItemFn oc.ctx.al fuel it ∈ (oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel) :=
    List.mem_map.mpr ⟨it, hIt, rfl⟩
  have hBase : stmtMentionsVar v (Stmt.mkBlock ((oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel))) = true :=
    stmtMentionsVar_mkBlock_of_mem (List.mem_flatMap.mpr ⟨_, hInItemStmts, hu⟩) hM
  unfold scopeBody0; dsimp only
  cases oc.ctx.fp.findScopeConc? rCur with
  | none => exact hBase
  | some sci =>
    dsimp only; split; swap; · exact hBase
    cases sci.semSym? with
    | none => exact hBase
    | some semSym =>
      dsimp only
      set itemStmts := (oc.ctx.ap.resolved.scopeItems rCur).map (scopeItemFn oc.ctx.al fuel)
      set stages := partitionSyncStages sci.syncStages itemStmts
      have hInFlat : scopeItemFn oc.ctx.al fuel it ∈ stages.flatten := by
        rw [partitionSyncStages_flatten (by omega)]; exact hInItemStmts
      obtain ⟨stgs, hStgsM, hXIn⟩ := List.mem_flatten.mp hInFlat
      obtain ⟨idx, hIdx, hGet⟩ := List.getElem_of_mem hStgsM
      have hPairMem : (stgs, idx) ∈ stages.zipIdx := by
        have hL : idx < stages.zipIdx.length := by simpa using hIdx
        have hG : stages.zipIdx[idx]'hL = (stgs, idx) := by simp [List.getElem_zipIdx, hGet]
        exact hG ▸ List.getElem_mem hL
      refine stmtMentionsVar_mkBlock_of_mem (u := u) ?_ hM
      refine List.mem_flatMap.mpr ⟨emitSyncStage semSym sa.loopVar (sfi.loopBounds.min.getD (.const 0)) sa.step sci.syncStages idx stgs,
        List.mem_map.mpr ⟨(stgs, idx), hPairMem, rfl⟩, ?_⟩
      unfold emitSyncStage; rw [mkBlock_eq_match_flat]
      set wS : Stmt := .check (.intrinsic .semaphoreWait _)
      set sS : Stmt := .check (.intrinsic .semaphoreSignal _)
      have hF : ([wS] ++ stgs ++ [sS]).flatMap flatStmtItem = wS :: (stgs.flatMap flatStmtItem ++ [sS]) := by
        simp [flatStmtItem, wS, sS, List.flatMap_append]
      rw [hF]
      have hUIn : u ∈ stgs.flatMap flatStmtItem := List.mem_flatMap.mpr ⟨_, hXIn, hu⟩
      cases hL : stgs.flatMap flatStmtItem with
      | nil => rw [hL] at hUIn; cases hUIn
      | cons h0 t0 =>
        rw [hL] at hUIn
        change u ∈ flatStmtItem (.block (wS :: (h0 :: t0 ++ [sS])))
        simp only [flatStmtItem, List.mem_cons, List.mem_append]; exact .inr (.inl (List.mem_cons.mp hUIn))

theorem stmtListMentionsVar_pipeStage {oc : OracleLoopCtx} {items : List ScopeItem} {v : Var}
    (hSub : ∀ it ∈ items, it ∈ oc.ctx.ap.resolved.scopeItems oc.rRoot)
    (hM : stmtListMentionsVar v ((items.map (scopeItemFn oc.ctx.al oc.fuelRoot)).flatMap flatStmtItem) = true) :
    stmtMentionsVar v (scopeBody0 oc oc.rRoot oc.fuelRoot oc.saRoot oc.sfiRoot) = true := by
  have hAux : ∀ xs : List Stmt, stmtListMentionsVar v xs = true → ∃ u ∈ xs, stmtMentionsVar v u = true := by
    intro xs; induction xs with
    | nil => intro h; cases h
    | cons x rest ih =>
      intro h; simp only [stmtListMentionsVar, Bool.or_eq_true] at h
      rcases h with h1 | h2
      · exact ⟨x, List.mem_cons_self, h1⟩
      · obtain ⟨u, hu, hm⟩ := ih h2; exact ⟨u, List.mem_cons_of_mem _ hu, hm⟩
  obtain ⟨u, hu, hMu⟩ := hAux _ hM
  obtain ⟨s, hs, huIn⟩ := List.mem_flatMap.mp hu
  obtain ⟨it, hit, rfl⟩ := List.mem_map.mp hs
  exact stmtMentionsVar_scopeBody0_of_item (hSub it hit) huIn hMu

/-! ### Section 2: Child-Loop Entry & Sync-Buffer Setup (`step_childPre`) -/

private theorem step_childPre_atLoop {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel fuelC c : Nat}
    {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo} {loc : LocalAllocMap} {s1 : Stmt} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hF : fuel = fuelC + 1) (hc1 : 1 ≤ c) (hcLt : c < oc.ctx.spec.loops.size)
    (hPar : oc.ctx.spec.loops.parentOf c = rCur)
    (hSaC : oc.ctx.ap.findScope? c = some saC) (hSfiC : oc.ctx.fp.findScopeFold? c = some sfiC)
    (hStpPos : ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv)
    (hTag : StageTagOk oc c tag?)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hOmv : ∀ mv, sfiC.origMinVar? = some mv → ∃ rv rvRaw : RuntimeVal,
      evalPureExpr oc.ctx.opEnv.exprFns envRaw (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw ∧
      ValRel oc.φ rv rvRaw ∧ env mv = some rv ∧ envRaw mv = some rvRaw)
    (hSO : SameOuterStmt loc (childLoopStmt oc fuelC c saC sfiC) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find hc1 hcLt hSaC
  have hSfV := oc.ctx.hf.scopeFoldValid hc1 hcLt hSfiC
  have hParLtC : rCur < c := hPar ▸ LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
  have hFuelC : oc.ctx.spec.loops.size - c < fuelC + 1 := by
    have h1 : oc.ctx.spec.loops.size - rCur < fuel + 1 := hEnv.hFuel
    rw [hF] at h1
    have hSubLt : oc.ctx.spec.loops.size - c < oc.ctx.spec.loops.size - rCur :=
      Nat.sub_lt_sub_left (Nat.lt_trans hParLtC hcLt) hParLtC
    omega
  have hCNeRoot : c ≠ oc.rRoot :=
    Nat.ne_of_gt (Nat.lt_of_le_of_lt (LoopNest.Ancestor_le hv.tree_wf hEnv.hrLt hEnv.hSc.hAncRoot) hParLtC)
  have hStepSafeR : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) saC.step :=
    exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
      (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
  have hLBSafeR : IntervalSafe (OkVarAtFoldScope oc.ctx.fp rCur) sfiC.loopBounds := hPar ▸ hSfV.loopBounds_safe
  have hMwSafeR : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (oc.ctx.fp.effectiveMaxWorkersAt c) := by
    obtain ⟨sa2, sfi2, sciC, hSa2, hSfi2, hSciC, hScCV⟩ := oc.ctx.hf.scopeConcs_complete c hc1 hcLt
    rw [hSaC, Option.some.injEq] at hSa2; subst sa2; rw [hSfiC, Option.some.injEq] at hSfi2; subst sfi2
    unfold FoldedPipeline.effectiveMaxWorkersAt; rw [hSciC]
    exact exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
      (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))) hScCV.effectiveMaxWorkers_safe
  cases hSO with
  | loop hBodySO =>
    rename_i body1
    simp only [implementCopiesAux] at hAt
    have hSubBody : ∀ v, stmtMentionsVar v body1 = true →
        stmtMentionsVar v (.loop saC.loopVar (oc.ctx.fp.effectiveMaxWorkersAt c) sfiC.loopBounds (some saC.step) body1) = true :=
      fun v h => by simp [stmtMentionsVar, h]
    have hMkBodySpec : ∀ {mw : Int} {iv : Interval} {step : Int} {sh₁ sh₂ sh₃ : RuntimeState},
        evalIntExpr oc.ctx.opEnv.exprFns cs.isTaskDone env cs.shared (oc.ctx.fp.effectiveMaxWorkersAt c) = .ok (mw, sh₁) →
        evalIntervalExpr oc.ctx.opEnv.exprFns cs.isTaskDone env sh₁ sfiC.loopBounds = .ok (iv, sh₂) →
        evalOptIntExpr oc.ctx.opEnv.exprFns cs.isTaskDone env sh₂ (some saC.step) 1 = .ok (step, sh₃) →
        ∀ x : Int, ExecStmtSpec oc envRawRoot tag? (implementCopiesAux body1 nxt).1 (env.set saC.loopVar (.int x)) := by
      intro mw iv step sh₁ sh₂ sh₃ hMw hBnd hStp x
      have hSh1 : sh₁ = cs.shared := (hEnv.hSc.evalInt_to_raw hMwSafeR (fun v h => by simp [stmtMentionsVar, h]) hMw).1
      subst hSh1
      obtain ⟨hSh2, hEvLB⟩ := hEnv.hSc.evalInterval_to_raw hLBSafeR (fun v h => by simp [stmtMentionsVar, h]) hBnd
      subst hSh2
      have hStpEv : evalIntExpr oc.ctx.opEnv.exprFns cs.isTaskDone env cs.shared saC.step = .ok (step, sh₃) := hStp
      obtain ⟨_, hEvStp⟩ := hEnv.hSc.evalInt_to_raw hStepSafeR (fun v h => by simp [stmtMentionsVar, h]) hStpEv
      have hStpSan : evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok step :=
        (evalPureInt_agreeOn_scope hScV.step_safe hEnv.hSc.hAg0).symm.trans hEvStp
      obtain ⟨sv, hSv, hSvPos⟩ := hStpPos
      have hStepPos : 0 < step := by rw [hStpSan, Except.ok.injEq] at hSv; omega
      have hOmvInt : ∀ mv, sfiC.origMinVar? = some mv →
          (stmtMentionsVar mv body1 = true → env mv = some (.int iv.min)) ∧ envRaw mv = some (.int iv.min) := fun mv hmv => by
        obtain ⟨rv, rvRaw, hEvMin, hVR, hEnvMv, hRawMv⟩ := hOmv mv hmv
        obtain ⟨eMin, hEMin⟩ : ∃ eMin, sfiC.loopBounds.min = some eMin := by
          have := hSfV.loopBounds_bounded; simp only [isBoundedInterval, Bool.and_eq_true, Option.isSome_iff_exists] at this; exact this.1
        rw [hEMin, Option.getD_some] at hEvMin
        have hMinPure : evalPureExpr oc.ctx.opEnv.exprFns envRaw eMin = .ok (.int iv.min) :=
          evalPureInt_eq_ok_iff.mp (by have h := ((evalPureInterval_iff ..).mp hEvLB).1; rwa [hEMin] at h)
        have hRvRawEq : rvRaw = .int iv.min := Except.ok.inj (hEvMin.symm.trans hMinPure)
        subst hRvRawEq
        have hRvEq : rv = .int iv.min := by cases rv <;> simp [ValRel] at hVR; exact congrArg RuntimeVal.int hVR
        subst hRvEq; exact ⟨fun _ => hEnvMv, hRawMv⟩
      have hEnvC : ScopeEnvInv oc envRawRoot c fuelC (env.set saC.loopVar (.int x)) (envRaw.set saC.loopVar (.int x))
          (killLoc saC.loopVar loc) (oc.ctx.ap.resolved.loopCrops c) (loopCropNodes oc.ctx.ap c)
          (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap c)) (stmtMentionsVar · body1) :=
        { hr1 := hc1, hrLt := hcLt, hFuel := hFuelC
          hSc := hEnv.hSc.enter_child hc1 hcLt hPar hSaC hSfiC hEvStp hStepPos hEvLB hOmvInt hSubBody
          hBuf := hEnv.hBuf.enter_child hc1 hcLt hPar hSaC hSubBody
          hLoc := localLocPairOk_kill_both hEnv.hLoc saC.loopVar (.int x) (.int x)
          hRootCrops := rootCropsEvalOk_enter_child hEnv.hRootCrops hc1 hcLt hPar hEnv.hSc.hAncRoot
          hOwnedRaw := ownedRawEvalOk_enter_child hEnv.hOwnedRaw hc1 hcLt hPar hSaC }
      exact .loopCrops false hSaC hSfiC (List.suffix_refl _) (fun h => by cases h)
        (fun _ => ⟨fun _ => hCNeRoot, hTag⟩) rfl hBodySO (by simp only [stmtMaxVarId] at hNxt; omega) hEnvC
    cases hStep with
    | step_loop_serial hA hMw hBnd hStp _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact stepPostInv_setReturn hTidLt fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .loopNextSpec hTagPh fun x _ => hMkBodySpec hMw hBnd hStp x)) .inl
    | step_loop_parallel hA hMw hBnd hStp _ _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      have hNoCl := childLoopBody3_notClosure (nxt := nxt) hc1 hSaC hSfiC hBodySO
      have hInitW : initWorkerTask env (implementCopiesAux body1 nxt).1 (some saC.loopVar) =
          ((implementCopiesAux body1 nxt).1, env) := by
        unfold initWorkerTask; cases hB : (implementCopiesAux body1 nxt).1 with
        | letStmt _ _ isCl _ _ => rw [hB] at hNoCl; cases isCl <;> simp [isClosureStmt] at hNoCl ⊢
        | _ => rfl
      refine stepPostInv_spawnPar hTidLt fun x _ => ?_
      rw [hInitW]; exact hMkBodySpec hMw hBnd hStp x
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

private theorem step_childPre_atSyncBlock {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel fuelC c : Nat}
    {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo} {loc : LocalAllocMap} {inits : List Stmt} {s1 : Stmt} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hF : fuel = fuelC + 1) (hItMem : .childLoop c ∈ oc.ctx.ap.resolved.scopeItems rCur)
    (hc1 : 1 ≤ c) (hcLt : c < oc.ctx.spec.loops.size) (hPar : oc.ctx.spec.loops.parentOf c = rCur)
    (hSaC : oc.ctx.ap.findScope? c = some saC) (hSfiC : oc.ctx.fp.findScopeFold? c = some sfiC)
    (hStpPos : ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv)
    (hTag : StageTagOk oc c tag?)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hOmv : ∀ mv, sfiC.origMinVar? = some mv → ∃ rv rvRaw : RuntimeVal,
      evalPureExpr oc.ctx.opEnv.exprFns envRaw (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw ∧
      ValRel oc.φ rv rvRaw ∧ env mv = some rv ∧ envRaw mv = some rvRaw)
    (hInitsP : ∀ u ∈ inits, stmtNoHeap u = true ∧ notPipeSig oc u)
    (hSO : SameOuterStmt loc (.block (inits ++ [childLoopStmt oc fuelC c saC sfiC])) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1))
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hSO with
  | block hSOList =>
    obtain ⟨inits1, loop1, rfl, hSOInits, hSOLoop⟩ := sameOuterStmtList_append_singleton hSOList
    simp only [implementCopiesAux] at hAt
    cases hStep with
    | step_block hA =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      have hInits1P := sameOuterStmtList_noHeap_notPipeSig hSOInits hInitsP
      have hImpInits : implementCopiesListAux inits1 nxt = (inits1, nxt) :=
        implementCopiesListAux_of_noHeap (fun u hu => (hInits1P u hu).1) nxt
      have hImpEq : (implementCopiesListAux (inits1 ++ [loop1]) nxt).1 = inits1 ++ [(implementCopiesAux loop1 nxt).1] := by
        rw [implementCopiesListAux_append_local, hImpInits]; rfl
      have hNxtLoop : stmtMaxVarId loop1 < nxt := by
        have hAux : ∀ xs : List Stmt, stmtMaxVarId loop1 ≤ stmtListMaxVarId (xs ++ [loop1]) := by
          intro xs; induction xs with
          | nil => simp [stmtListMaxVarId]
          | cons _ _ ih => simp only [List.cons_append, stmtListMaxVarId]; omega
        have := hAux inits1; simp only [stmtMaxVarId] at hNxt; omega
      have hSubLoop : ∀ v, stmtMentionsVar v loop1 = true → stmtMentionsVar v (.block (inits1 ++ [loop1])) = true := by
        intro v hv
        have hAux : ∀ xs : List Stmt, stmtListMentionsVar v (xs ++ [loop1]) = true := by
          intro xs; induction xs with
          | nil => simp [stmtListMentionsVar, hv]
          | cons _ _ ih => simp [stmtListMentionsVar, ih]
        exact hAux inits1
      refine stepPostInv_setReturn (sh' := cs.shared) hTidLt fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ ?_)) .inl
      rw [hImpEq]
      exact .seqSyncInitTail hTagPh hInits1P hF hItMem hc1 hcLt hPar hSaC hSfiC hStpPos hTag
        (.atLoop hOmv) hSOLoop hNxtLoop (hEnv.mono hSubLoop)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

private theorem step_childPre_atSync {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel fuelC c : Nat}
    {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo} {loc : LocalAllocMap} {s1 : Stmt} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hF : fuel = fuelC + 1) (hItMem : .childLoop c ∈ oc.ctx.ap.resolved.scopeItems rCur)
    (hc1 : 1 ≤ c) (hcLt : c < oc.ctx.spec.loops.size) (hPar : oc.ctx.spec.loops.parentOf c = rCur)
    (hSaC : oc.ctx.ap.findScope? c = some saC) (hSfiC : oc.ctx.fp.findScopeFold? c = some sfiC)
    (hStpPos : ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv)
    (hTag : StageTagOk oc c tag?)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hOmv : ∀ mv, sfiC.origMinVar? = some mv → ∃ rv rvRaw : RuntimeVal,
      evalPureExpr oc.ctx.opEnv.exprFns envRaw (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw ∧
      ValRel oc.φ rv rvRaw ∧ env mv = some rv ∧ envRaw mv = some rvRaw)
    (hSO : SameOuterStmt loc (childLoopWithSync oc fuelC c saC sfiC) s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1))
    (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hv := oc.ctx.ha.resolved_valid
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  unfold childLoopWithSync at hSO
  cases hSciC : oc.ctx.fp.findScopeConc? c with
  | none =>
    rw [hSciC] at hSO; dsimp only at hSO
    exact step_childPre_atLoop hF hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh hOmv hSO hNxt hEnv hAt hStep
  | some sciC =>
    rw [hSciC] at hSO; dsimp only at hSO
    by_cases hS2 : 2 ≤ sciC.syncStages
    · have hScCV := oc.ctx.hf.scopeConcValid hc1 hcLt hSaC hSfiC hSciC
      obtain ⟨semSym, initVar, hSem, hInit⟩ : ∃ semSym initVar, sciC.semSym? = some semSym ∧ sciC.semInitVar? = some initVar := by
        rcases hScCV.mode_trichotomy with h | h | ⟨_, _, _, _, s, i, hs, hi, _⟩
        · omega
        · omega
        · exact ⟨s, i, hs, hi⟩
      obtain ⟨inits, hEmitEq, hInitsNE, hInitsP⟩ := emitSyncBuffers_inits_props (oc := oc) hS2 hSem hInit
        (loopStmt := childLoopStmt oc fuelC c saC sfiC) rfl
      rw [hEmitEq] at hSO
      obtain ⟨_, _, hScV⟩ := oc.ctx.ha.scopeValid_of_find hc1 hcLt hSaC
      have hSfV := oc.ctx.hf.scopeFoldValid hc1 hcLt hSfiC
      have hStepSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) saC.step :=
        exprSafe_mono (fun _ hv0 => .inl (okVarAtScope_mono
          (oc.ctx.ha.spec_eq.symm ▸ loopNest_ancestor_zero hv.tree_wf hEnv.hrLt) (oc.ctx.ha.spec_eq.symm ▸ hv0))) hScV.step_safe
      have hLBSafe : IntervalSafe (OkVarAtFoldScope oc.ctx.fp rCur) sfiC.loopBounds := hPar ▸ hSfV.loopBounds_safe
      have hMinSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (sfiC.loopBounds.min.getD (.const 0)) := by
        cases hM : sfiC.loopBounds.min with
        | none => exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
        | some e => exact hLBSafe.1 e hM
      have hMaxSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (sfiC.loopBounds.max.getD (.const 0)) := by
        cases hM : sfiC.loopBounds.max with
        | none => exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
        | some e => exact hLBSafe.2 e hM
      have hColSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur)
          (Expr.max (Expr.div (.sub (sfiC.loopBounds.max.getD (.const 0)) (sfiC.loopBounds.min.getD (.const 0))) saC.step) (.const (-1))) := by
        refine ⟨by simp [Expr.max, Expr.div, Expr.sub, isPureExpr, hMaxSafe.1, hMinSafe.1, hStepSafe.1],
          by simp [Expr.max, Expr.div, Expr.sub, exprHasNoBufField, hMaxSafe.2.1, hMinSafe.2.1, hStepSafe.2.1],
          fun v hvM => ?_⟩
        simp only [Expr.max, Expr.div, Expr.sub, exprMentionsVar, Bool.or_eq_true, Bool.or_false] at hvM
        rcases hvM with (h1 | h2) | h3
        · exact hMaxSafe.2.2 v h1
        · exact hMinSafe.2.2 v h2
        · exact hStepSafe.2.2 v h3
      have hConstSafe : ∀ k : Int, ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (.const k) := fun _ =>
        ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
      have hBoxSafe : BoxSafe (OkVarAtFoldScope oc.ctx.fp rCur)
          (([ { bounds := ⟨some (.const 0), some (.const (sciC.syncStages : Int))⟩, stride := none, foldFactor := none },
              { bounds := ⟨some (.const (-(sciC.syncStages : Int))),
                  some (Expr.max (Expr.div (.sub (sfiC.loopBounds.max.getD (.const 0)) (sfiC.loopBounds.min.getD (.const 0))) saC.step) (.const (-1)))⟩,
                stride := none, foldFactor := none } ] : List DimExpr).map (·.bounds)) := by
        intro iv hiv; simp only [List.map_cons, List.map_nil, List.mem_cons, List.not_mem_nil, or_false] at hiv
        rcases hiv with rfl | rfl
        · exact ⟨fun e h => Option.some.inj h ▸ hConstSafe _, fun e h => Option.some.inj h ▸ hConstSafe _⟩
        · exact ⟨fun e h => Option.some.inj h ▸ hConstSafe _, fun e h => Option.some.inj h ▸ hColSafe⟩
      obtain ⟨body1, buf, _, f0, sh', hBodySO, _, hNxt1, hSub1, hF0, hCs', _, _, _, _, _, _, hLoc'⟩ :=
        step_localAlloc_like hSO hNxt hEnv.hSc hEnv.hLoc hN0Le (hConstSafe 1) hBoxSafe
          (fun d hd => by simp only [List.mem_cons, List.not_mem_nil, or_false] at hd; rcases hd with rfl | rfl <;> exact ⟨rfl, fun _ h => by cases h⟩)
          hAt hStep
      have hSciM := List.mem_of_find?_eq_some hSciC
      have hSemMem : semSym ∈ sciC.semSym?.toList ++ sciC.semInitVar?.toList := by simp [hSem]
      obtain ⟨hSemGe, hSemLt⟩ := oc.ctx.hf.semVars_range sciC hSciM semSym hSemMem
      obtain ⟨hNotHoist, hNotDecl⟩ := varInFpRange_fresh (rCur := rCur) hSemGe hSemLt
      have hNotOk : ∀ v, OkVarAtFoldScope oc.ctx.fp rCur v → v ≠ semSym := fun v hvOk hEq =>
        oc.ctx.hf.semVar_not_okVarAtFoldScope hSciM hSemMem (hEq ▸ hvOk)
      have hOmv' : ∀ mv, sfiC.origMinVar? = some mv → ∃ rv rvRaw : RuntimeVal,
          evalPureExpr oc.ctx.opEnv.exprFns envRaw (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw ∧
          ValRel oc.φ rv rvRaw ∧ (env.set semSym (.buf buf)) mv = some rv ∧ envRaw mv = some rvRaw := fun mv hmv => by
        obtain ⟨rv, rvRaw, h1, h2, h3, h4⟩ := hOmv mv hmv
        have hNe : mv ≠ semSym := by
          have := oc.ctx.hf.semVars_disjoint_origMinVars sciC hSciM semSym hSemMem sfiC (List.mem_of_find?_eq_some hSfiC) mv hmv
          var_omega
        exact ⟨rv, rvRaw, h1, h2, by rw [Env.set_ne env _ hNe]; exact h3, h4⟩
      have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel (env.set semSym (.buf buf)) envRaw (addLoc semSym _ loc)
          [] [] [] (stmtMentionsVar · body1) :=
        { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
          hSc := (hEnv.hSc.set_env_disj (.buf buf) hNotOk hNotHoist).mono hSub1
          hBuf := (hEnv.hBuf.set_fresh (.buf buf) hNotDecl).mono hSub1
          hLoc := hLoc'
          hRootCrops := hEnv.hRootCrops
          hOwnedRaw := hEnv.hOwnedRaw }
      rw [hCs']
      exact stepPostInv_setRunning hTidLt
        (.childPre hF hItMem hc1 hcLt hPar hSaC hSfiC hStpPos hTag
          (.atSyncBlock inits hOmv' hInitsP hInitsNE) hBodySO hNxt1 hEnv')
        (.cleanup (hF0.elim (fun ⟨id, h⟩ => .inr (.inl ⟨id, env, h⟩)) (fun h => .inl ⟨env, h⟩)))
        (fun _ _ h => by rcases hF0 with ⟨_, h1⟩ | h1 <;> rw [h1] at h <;> cases h)
    · simp only [emitSyncBuffers, hS2, ↓reduceIte] at hSO
      exact step_childPre_atLoop hF hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh hOmv hSO hNxt hEnv hAt hStep

private theorem step_childPre {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel fuelC c : Nat}
    {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo} {loc : LocalAllocMap} {rawS s1 : Stmt} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hF : fuel = fuelC + 1) (hItMem : .childLoop c ∈ oc.ctx.ap.resolved.scopeItems rCur)
    (hc1 : 1 ≤ c) (hcLt : c < oc.ctx.spec.loops.size) (hPar : oc.ctx.spec.loops.parentOf c = rCur)
    (hSaC : oc.ctx.ap.findScope? c = some saC) (hSfiC : oc.ctx.fp.findScopeFold? c = some sfiC)
    (hStpPos : ∃ sv : Int, evalPureInt oc.ctx.opEnv.exprFns oc.ctx.sanEnv saC.step = .ok sv ∧ 0 < sv)
    (hTag : StageTagOk oc c tag?)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hPhase : ChildPrePhase oc fuelC c saC sfiC env envRaw rawS)
    (hSO : SameOuterStmt loc rawS s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1))
    (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hPhase with
  | atSync hOmv =>
    exact step_childPre_atSync hF hItMem hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh hOmv hSO hNxt hEnv hN0Le hAt hStep
  | atSyncBlock inits hOmv hInitsP _ =>
    exact step_childPre_atSyncBlock hF hItMem hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh hOmv hInitsP hSO hNxt hEnv hAt hStep
  | atLoop hOmv =>
    exact step_childPre_atLoop hF hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh hOmv hSO hNxt hEnv hAt hStep
  | atOrigMin =>
    unfold childLoopWithOrigMin at hSO
    cases hMv : sfiC.origMinVar? with
    | none =>
      rw [hMv] at hSO; dsimp only at hSO
      exact step_childPre_atSync hF hItMem hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh
        (fun _ h => by rw [hMv] at h; cases h) hSO hNxt hEnv hN0Le hAt hStep
    | some mv =>
      rw [hMv] at hSO; dsimp only at hSO
      cases hSO with
      | letStmt hBodySO =>
        rename_i body1
        simp only [Bool.false_eq_true, ↓reduceIte, List.map_cons, List.map_nil] at hBodySO
        simp only [implementCopiesAux] at hAt
        cases hStep with
        | @step_let _ _ _ env₁ _ _ _ _ _ _ sh₁ hA hLets =>
          rw [hA, Option.some.injEq] at hAt; cases hAt
          simp only [evalLetExprBindings, bind_except_eq_ok, Except.ok.injEq, Prod.mk.injEq] at hLets
          obtain ⟨⟨rv, stMid⟩, hEvMin, rfl, rfl⟩ := hLets
          have hSfV := oc.ctx.hf.scopeFoldValid hc1 hcLt hSfiC
          have hMinSafe : ExprSafe (OkVarAtFoldScope oc.ctx.fp rCur) (sfiC.loopBounds.min.getD (.const 0)) := by
            cases hM : sfiC.loopBounds.min with
            | none => exact ⟨rfl, rfl, fun _ h => by simp [exprMentionsVar] at h⟩
            | some e => exact (hPar ▸ hSfV.loopBounds_safe).1 e hM
          obtain ⟨_, rvRaw, hVR, hEvRaw⟩ := hEnv.hSc.evalExpr_to_raw hMinSafe
            (fun v h => by simp [stmtMentionsVar, h]) hEvMin
          have hSub1 : ∀ v, stmtMentionsVar v body1 = true →
              stmtMentionsVar v (.letStmt [(mv, sfiC.loopBounds.min.getD (.const 0))] body1 false false none) = true :=
            fun v h => by simp [stmtMentionsVar, h]
          obtain ⟨hMvGe, hMvLt⟩ := oc.ctx.hf.origMinVars_range sfiC (List.mem_of_find?_eq_some hSfiC) mv hMv
          have hNotDecl := (varInFpRange_fresh (rCur := rCur) hMvGe hMvLt).2
          have hAgPar : ∀ w, OkVarAtFoldScope oc.ctx.fp rCur w → (envRaw.set mv rvRaw) w = envRaw w := fun w hw => by
            have hv := oc.ctx.ha.resolved_valid
            have hParLt := LoopNest.parentOf_lt hv.tree_wf (Nat.ne_of_gt hc1) hcLt
            have hNotAnc : ¬ oc.ctx.spec.loops.Ancestor c (oc.ctx.spec.loops.parentOf c) := fun hA =>
              Nat.not_le.mpr hParLt (LoopNest.Ancestor_le hv.tree_wf (Nat.lt_trans hParLt hcLt) hA)
            exact Env.set_ne envRaw rvRaw (origMinVar_ne_of_okVarAtFoldScope_not_anc oc.ctx.hf hc1 hcLt
              (Nat.lt_trans hParLt hcLt) hNotAnc hSfiC hMv (hPar.symm ▸ hw))
          have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel (env.set mv rv) (envRaw.set mv rvRaw)
              (killLocList [mv] loc) [] [] [] (stmtMentionsVar · body1) :=
            { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
              hSc := (hEnv.hSc.bind_origMinVar hc1 hcLt hPar hSfiC hMv hVR).mono hSub1
              hBuf := ((hEnv.hBuf.set_fresh rv hNotDecl).change_envRaw hEnv.hrLt hAgPar).mono hSub1
              hLoc := localLocPairOk_killList_both hEnv.hLoc
                (fun v hv => Env.set_ne env rv (fun h => hv (by simp [h])))
                (fun v hv => Env.set_ne envRaw rvRaw (fun h => hv (by simp [h])))
              hRootCrops := hEnv.hRootCrops
              hOwnedRaw := ownedRawEvalOk_change_envRaw hEnv.hOwnedRaw hEnv.hrLt hAgPar }
          have hEvRaw' : evalPureExpr oc.ctx.opEnv.exprFns (envRaw.set mv rvRaw) (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw := by
            rw [evalPureExpr_agreeOn oc.ctx.opEnv.exprFns _ fun w hw => hAgPar w (hMinSafe.2.2 w hw)]; exact hEvRaw
          have hOmv' : ∀ mv', sfiC.origMinVar? = some mv' → ∃ rv1 rvRaw1 : RuntimeVal,
              evalPureExpr oc.ctx.opEnv.exprFns (envRaw.set mv rvRaw) (sfiC.loopBounds.min.getD (.const 0)) = .ok rvRaw1 ∧
              ValRel oc.φ rv1 rvRaw1 ∧ (env.set mv rv) mv' = some rv1 ∧ (envRaw.set mv rvRaw) mv' = some rvRaw1 := fun mv' hmv' => by
            rw [hMv, Option.some.injEq] at hmv'; subst mv'
            exact ⟨rv, rvRaw, hEvRaw', hVR, Env.set_same .., Env.set_same ..⟩
          have hApp : applyLetEnv [(mv, sfiC.loopBounds.min.getD (.const 0))] (env.set mv rv) false = env.set mv rv := rfl
          rw [hApp]
          exact stepPostInv_setRunning hTidLt
            (.childPre hF hItMem hc1 hcLt hPar hSaC hSfiC hStpPos hTag (.atSync hOmv') hBodySO
              (by simp only [stmtMaxVarId] at hNxt; omega) hEnv')
            (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)
        | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

/-! ### Section 3: Full `.running` Dispatch (`step_execStmtSpec`) -/

/-- Existential-tag wrapper over `StepPostInv` so `step_execStmtSpec` can refine `tag?` when
    peeling `RawScopeElem` inside `scopeBody0`. -/
def StepPostInvEx (oc : OracleLoopCtx) (envRawRoot : Env)
    (phaseW? : Option Nat) (tid : TaskId) (k : List KontFrame) (cs cs' : ConcState) : Prop :=
  cs.tasks.length ≤ cs'.tasks.length ∧
  (∀ j, j ≠ tid.id → j < cs.tasks.length → cs'.tasks[j]? = cs.tasks[j]?) ∧
  (∀ ts', cs'.tasks[tid.id]? = some ts' →
    match ts' with
    | .running s' env' k' =>
        (∃ tag', (∀ tag, tag' = some tag → phaseW? = some (2 * tag.s + 1)) ∧
          ExecStmtSpec oc envRawRoot tag' s' env') ∧
        (∀ f ∈ k', f ∈ k ∨ KontFrameOuterOk oc envRawRoot phaseW? f) ∧
        (∀ stmts e rest, k' ≠ .seq stmts e :: rest)
    | .returnOk k' => ∀ f ∈ k', f ∈ k ∨ KontFrameOuterOk oc envRawRoot phaseW? f
    | _ => False) ∧
  (∀ j ts', cs.tasks.length ≤ j → cs'.tasks[j]? = some ts' →
    ∃ s' env' tag', ts' = .running s' env' [] ∧
      (∀ tag, tag' = some tag → phaseW? = some (2 * tag.s + 1)) ∧
      ExecStmtSpec oc envRawRoot tag' s' env')

private theorem StepPostInv.toEx {oc : OracleLoopCtx} {envRawRoot : Env} {tag? : Option (StageTag oc)}
    {phaseW? : Option Nat} {tid : TaskId} {k : List KontFrame} {cs cs' : ConcState}
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (h : StepPostInv oc envRawRoot tag? phaseW? tid k cs cs') :
    StepPostInvEx oc envRawRoot phaseW? tid k cs cs' := by
  refine ⟨h.1, h.2.1, fun ts' hAt => ?_, fun j ts' hGe hAt => ?_⟩
  · have hT := h.2.2.1 ts' hAt
    cases ts' with
    | running s' env' k' => exact ⟨⟨tag?, hTagPh, hT.1⟩, hT.2.1, hT.2.2⟩
    | returnOk k' => exact hT
    | unwindFail _ _ | done _ => exact hT
  · obtain ⟨s', env', hEq, hSp⟩ := h.2.2.2 j ts' hGe hAt
    exact ⟨s', env', tag?, hEq, hTagPh, hSp⟩

theorem execStmtSpec_of_rawScopeElem {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {rCur : LoopRef} {fuel : Nat} {loc : LocalAllocMap}
    {rawS s1 : Stmt} {nxt : Nat}
    (hEl : RawScopeElem oc rCur fuel tag? rawS) (hSO : SameOuterStmt loc rawS s1)
    (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1)) :
    ExecStmtSpec oc envRawRoot tag? (implementCopiesAux s1 nxt).1 env := by
  cases hEl with
  | noHeap hNH _ => exact .noHeap (stmtNoHeap_implementCopies.1 s1 nxt (stmtNoHeap_sameOuter hSO hNH))
  | callFunc sf opId scalars attrs hsf hComp hk hTag =>
    cases hSO; exact .call hsf hComp hk hTag hEnv
  | copyEdge sf copyOp isPadded o sinp idx padSym? hsf hComp hk ho hInp hNotElim hPad hTag =>
    have hEq := sameOuterStmt_of_copyEdge hSO; subst hEq
    exact .copyEdge hsf hComp hk ho hInp hNotElim hPad hTag .atInCrop hNxt hEnv
  | childLoop c fuelC saC sfiC hF hIt hc1 hcLt hPar hSaC hSfiC hStpPos hTag =>
    exact .childPre hF hIt hc1 hcLt hPar hSaC hSfiC hStpPos hTag .atOrigMin hSO hNxt hEnv

theorem notPipeSig_of_rawScopeElem {oc : OracleLoopCtx} {rCur : LoopRef} {fuel : Nat}
    {tag? : Option (StageTag oc)} {loc : LocalAllocMap} {rawS s1 : Stmt} {nxt : Nat}
    (hEl : RawScopeElem oc rCur fuel tag? rawS) (hSO : SameOuterStmt loc rawS s1) :
    notPipeSig oc (implementCopiesAux s1 nxt).1 := by
  refine notPipeSig_implementCopies (notPipeSig_sameOuter hSO ?_)
  cases hEl with
  | noHeap _ hNS => exact hNS
  | callFunc _ _ _ _ _ _ _ _ => intro ps stg _ _ h; unfold PipeSemSpec.sigStmt at h; cases h
  | copyEdge _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ =>
    intro ps stg _ _ h; unfold emitCopyEdge PipeSemSpec.sigStmt at h
    dsimp only at h; split at h <;> split at h <;> split at h <;> cases h
  | childLoop c fuelC saC sfiC _ _ _ _ _ _ _ _ _ =>
    intro ps stg _ _ h; unfold childLoopWithOrigMin childLoopWithSync emitSyncBuffers PipeSemSpec.sigStmt at h
    cases hM : sfiC.origMinVar? with
    | some _ => simp [hM] at h
    | none =>
      simp only [hM] at h
      cases hSci : oc.ctx.fp.findScopeConc? c with
      | none => simp [hSci, childLoopStmt] at h
      | some sci =>
        simp only [hSci] at h; split at h
        · cases hS : sci.semSym? <;> cases hI : sci.semInitVar? <;> simp [hS, hI, childLoopStmt] at h
        · simp [childLoopStmt] at h

private theorem step_rawScopeElem {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {loc : LocalAllocMap} {rawS s1 : Stmt} {nxt : Nat}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hEl : RawScopeElem oc rCur fuel tag? rawS)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hSO : SameOuterStmt loc rawS s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1))
    (hTid1 : 1 ≤ tid.id) (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInv oc envRawRoot tag? phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hEl with
  | noHeap hNH _ =>
    exact step_noHeap hAt (stmtNoHeap_implementCopies.1 s1 nxt (stmtNoHeap_sameOuter hSO hNH)) hStep
  | callFunc sf opId scalars attrs _ _ _ _ =>
    cases hSO; simp only [implementCopiesAux] at hAt
    cases hStep with
    | step_call_ok hA _ _ _ _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact stepPostInv_setReturn hTidLt (fun _ h => .inl h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | copyEdge sf copyOp isPadded o sinp idx padSym? hsf hComp hk ho hInp hNotElim hPad hTag =>
    have hEq := sameOuterStmt_of_copyEdge hSO; subst hEq
    exact step_copyEdge hsf hComp hk ho hInp hNotElim hPad hTag hTagPh .atInCrop hNxt hEnv hTid1 hCM hAt hStep
  | childLoop c fuelC saC sfiC hF hIt hc1 hcLt hPar hSaC hSfiC hStpPos hTag =>
    exact step_childPre hF hIt hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh .atOrigMin hSO hNxt hEnv hN0Le hAt hStep

private theorem step_scopeBody0_done {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {loc : LocalAllocMap} {s1 : Stmt} {nxt : Nat}
    {isTopPipe : Bool} {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = scopeBody0 oc rCur fuel sa sfi)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hSO : SameOuterStmt loc (scopeBody0 oc rCur fuel sa sfi) s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · s1))
    (hTid1 : 1 ≤ tid.id) (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInvEx oc envRawRoot phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases isTopPipe with
  | true =>
    obtain ⟨rfl, rfl, rfl, ps, hPipe, hLkSem, hBlk, rfl⟩ := hTopT rfl
    have hSaEq : sa = oc.saRoot := Option.some.inj (hSa.symm.trans oc.hSaRoot); subst sa
    have hSfiEq : sfi = oc.sfiRoot := Option.some.inj (hSfi.symm.trans oc.hSfiRoot); subst sfi
    rw [hBlk] at hAt
    cases hStep with
    | step_block hA =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact (stepPostInv_setReturn (tag? := none) (sh' := cs.shared) hTidLt fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .seqPipeStages hPipe (Nat.zero_le _) hLkSem (scopeEnvInv_clearLoc hEnv))) .inl).toEx
          (fun _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | false =>
    obtain ⟨hNePipe, hTagOk⟩ := hTopF rfl
    obtain ⟨rawFlat, hBodyEq, hRawFlat⟩ := rawFlatSeq_of_scopeBody0 (sa := sa) (sfi := sfi) hEnv.hrLt hEnv.hFuel hNePipe hTagOk
    rw [hBodyEq] at hSO
    cases rawFlat with
    | nil =>
      cases hSO; exact (step_noHeap hAt rfl hStep).toEx hTagPh
    | cons r0 rawRest =>
      cases rawRest with
      | nil =>
        cases hRawFlat with
        | deadCheck hc1 hcLt hSaC hNotPos =>
          cases hSO; simp only [implementCopiesAux] at hAt
          exact False.elim (deadStmt_of_stepCheck hEnv.hSc hc1 hcLt hSaC
            (fun v hv => by simpa [stmtMentionsVar] using hv) hNotPos tid isPar cs cs' k hAt hStep)
        | @cons _ _ tagElem? hTagE hEl _ =>
          have hTagEPh : ∀ (tE : StageTag oc), tagElem? = some tE → phaseW? = some (2 * tE.s + 1) := fun tE ht =>
            let ⟨tag, ht0, hSEq⟩ := hTagE tE ht; hSEq ▸ hTagPh tag ht0
          exact (step_rawScopeElem hEl hTagEPh hSO hNxt hEnv hTid1 hN0Le hCM hAt hStep).toEx hTagEPh
      | cons r1 rawRest2 =>
        cases hSO with
        | block hSOList =>
          simp only [implementCopiesAux] at hAt
          cases hStep with
          | step_block hA =>
            rw [hA, Option.some.injEq] at hAt; cases hAt
            exact (stepPostInv_setReturn (tag? := tag?) (sh' := cs.shared) hTidLt fun f hf =>
              (List.mem_cons.mp hf).elim
                (fun e => .inr (e ▸ .seqItems hTagPh hRawFlat hSOList (by simpa [stmtMaxVarId] using hNxt) hEnv)) .inl).toEx hTagPh
          | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

private theorem step_ownedDecls_full {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {loc : LocalAllocMap}
    {remOwned : List BufferNode} {rawS s1 : Stmt} {nxt : Nat} {isTopPipe : Bool}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : remOwned <:+ sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = rawS)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hRaw : rawS = remOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi))
    (hSO : SameOuterStmt loc rawS s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] remOwned (stmtMentionsVar · s1))
    (hTid1 : 1 ≤ tid.id) (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInvEx oc envRawRoot phaseW? tid k cs cs' := by
  cases remOwned with
  | nil =>
    rw [List.foldr_nil] at hRaw; subst rawS
    exact step_scopeBody0_done hSa hSfi hTagPh hTopT hTopF hSO hNxt hEnv hTid1 hN0Le hCM hAt hStep
  | cons n rest =>
    exact (step_ownedDecls hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv hN0Le hAt hStep
      (fun h => by cases h)).toEx hTagPh

private theorem step_emitLoopCrops_full {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {rCur : LoopRef} {fuel : Nat}
    {sa : ScopeAnalysis} {sfi : ScopeFoldInfo} {loc : LocalAllocMap}
    {remEmit : List BufferNode} {rawS s1 : Stmt} {nxt : Nat} {isTopPipe : Bool}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSa : oc.ctx.ap.findScope? rCur = some sa) (hSfi : oc.ctx.fp.findScopeFold? rCur = some sfi)
    (hSuf : remEmit <:+ loopCropNodes oc.ctx.ap rCur)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hTopT : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
      ∃ ps, oc.pipe? = some ps ∧
        env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
        (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
        s1 = rawS)
    (hTopF : isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧
      StageTagOk oc rCur tag?)
    (hRaw : rawS = remEmit.foldr (fun n acc => if oc.ctx.al.isExtReadOnlyRoot n.sym then acc
      else match oc.ctx.fp.curBoundsAt rCur n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc)
      ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al)
        (scopeBody0 oc rCur fuel sa sfi)))
    (hSO : SameOuterStmt loc rawS s1) (hNxt : stmtMaxVarId s1 < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] remEmit
      (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1))
    (hTid1 : 1 ≤ tid.id) (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running (implementCopiesAux s1 nxt).1 env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInvEx oc envRawRoot phaseW? tid k cs cs' := by
  induction remEmit generalizing rawS s1 with
  | nil =>
    rw [List.foldr_nil] at hRaw
    exact step_ownedDecls_full hSa hSfi (List.suffix_refl _) hTagPh hTopT hTopF hRaw hSO hNxt hEnv hTid1 hN0Le hCM hAt hStep
  | cons n rest ih =>
    have hnMem : n ∈ loopCropNodes oc.ctx.ap rCur := hSuf.subset List.mem_cons_self
    have hNdEmit : ((loopCropNodes oc.ctx.ap rCur).map (·.sym)).Nodup :=
      (List.Sublist.map BufferNode.sym List.filter_sublist).nodup oc.ctx.ha.nodes_nodup
    obtain ⟨pref, hPrefEq⟩ := hSuf
    have hNotInRest : ∀ n' ∈ rest, n'.sym ≠ n.sym := fun n' hn' hEq => by
      rw [← hPrefEq, List.map_append, List.map_cons, List.nodup_append, List.nodup_cons] at hNdEmit
      exact hNdEmit.2.1.1 (List.mem_map.mpr ⟨n', hn', hEq⟩)
    cases hRo : oc.ctx.al.isExtReadOnlyRoot n.sym with
    | true =>
      rw [List.foldr_cons] at hRaw; simp only [hRo, ↓reduceIte] at hRaw
      have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] rest
          (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1) :=
        { hEnv with
          hBuf := hEnv.hBuf.step_emitCrop hEnv.hr1 hEnv.hrLt hnMem hNotInRest (fun _ h => h) (.inl ⟨hRo, rfl⟩)
          hRootCrops := rootCropsEvalOk_step_emitCrop hEnv.hRootCrops hEnv.hSc.hAgRoot (.inl hRo) }
      exact ih (suffix_of_cons_suffix ⟨pref, hPrefEq⟩) hTopT hRaw hSO hNxt hEnv' hAt
    | false =>
      have hNodeM : n ∈ oc.ctx.ap.nodes := (List.mem_filter.mp hnMem).1
      obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf oc.ctx.ha hNodeM
      obtain ⟨_, curBox, _, hCurB, _, _, _, hCurSafe, _⟩ := oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
      rw [hbS] at hCurB
      rw [List.foldr_cons] at hRaw; simp only [hRo, Bool.false_eq_true, ↓reduceIte, hCurB] at hRaw
      subst rawS
      cases hSO with
      | cropBuffer hBodySO =>
        rename_i body1; simp only [implementCopiesAux] at hAt
        cases hStep with
        | @step_cropBuffer _ _ _ _ _ _ _ _ srcBuf evalBounds sh₁ hA hLk hEvBnd =>
          rw [hA, Option.some.injEq] at hAt; cases hAt
          have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hA).1
          obtain ⟨_, hEvCurRaw⟩ := hEnv.hSc.evalOptIntervalList_to_raw hCurSafe (fun v hv => by simp [stmtMentionsVar, hv]) hEvBnd
          have hFr := emitBufferDecl_vars_fresh hEnv.hrLt hNodeM
          have hSub : ∀ v, stmtMentionsVar v body1 = true → stmtMentionsVar v (.cropBuffer n.sym n.sym curBox body1) = true :=
            fun v hv => by simp [stmtMentionsVar, hv]
          have hEnv' : ScopeEnvInv oc envRawRoot rCur fuel (env.set n.sym (.buf (srcBuf.cropBuffer evalBounds))) envRaw
              (killLoc n.sym loc) [] rest (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur))
              (stmtMentionsVar · body1) :=
            { hr1 := hEnv.hr1, hrLt := hEnv.hrLt, hFuel := hEnv.hFuel
              hSc := (hEnv.hSc.set_env_disj _ hFr.1 hFr.2.2.2.2.1).mono hSub
              hBuf := hEnv.hBuf.step_emitCrop hEnv.hr1 hEnv.hrLt hnMem hNotInRest hSub
                (.inr ⟨hRo, curBox, evalBounds, srcBuf, hCurB, hEvCurRaw, hLk, by simp [stmtMentionsVar], rfl⟩)
              hLoc := localLocPairOk_kill_env hEnv.hLoc n.sym _
              hRootCrops := rootCropsEvalOk_step_emitCrop hEnv.hRootCrops hEnv.hSc.hAgRoot (.inr ⟨curBox, evalBounds, hCurB, hEvCurRaw⟩)
              hOwnedRaw := hEnv.hOwnedRaw }
          have hTopT' : isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
              ∃ ps, oc.pipe? = some ps ∧
                (env.set n.sym (.buf (srcBuf.cropBuffer evalBounds))).lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
                (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧
                body1 = rest.foldr (fun n acc => if oc.ctx.al.isExtReadOnlyRoot n.sym then acc
                  else match oc.ctx.fp.curBoundsAt rCur n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc)
                  ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al)
                    (scopeBody0 oc rCur fuel sa sfi)) := fun ht => by
            obtain ⟨r1, f1, t1, ps, hP, hLkS, hBlk, hEq1⟩ := hTopT ht
            exact ⟨r1, f1, t1, ps, hP, step_topPipe_env_lookup hLkS (var_ne_pipeSemSym_of_bufOrAux hP (.inl ⟨n.expr, hbM, hbS⟩)),
              hBlk, by injection hEq1⟩
          exact (stepPostInv_setRunning hTidLt
            (.emitLoopCrops isTopPipe hSa hSfi (suffix_of_cons_suffix ⟨pref, hPrefEq⟩) hTopT' hTopF rfl hBodySO
              (by simp only [stmtMaxVarId] at hNxt; omega) hEnv')
            (.cleanup (.inl ⟨_, rfl⟩)) (fun _ _ h => by cases h)).toEx hTagPh
        | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *

/-- Full `.running` step preservation for all 14 `ExecStmtSpec` constructors (when not executing
    a top-level Mode-2 `waitStmt` or `sigStmt`). -/
theorem step_execStmtSpec {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {phaseW? : Option Nat} {stmt : Stmt} {env : Env}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState} {k : List KontFrame}
    (hSpec : ExecStmtSpec oc envRawRoot tag? stmt env)
    (hTagPh : ∀ tag, tag? = some tag → phaseW? = some (2 * tag.s + 1))
    (hNotWait : ∀ ps s, oc.pipe? = some ps → s < ps.S → stmt = ps.waitStmt s →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False)
    (hNotSig : ∀ ps s, oc.pipe? = some ps → s < ps.S → stmt = ps.sigStmt s →
      env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) → False)
    (hTid1 : 1 ≤ tid.id) (hN0Le : oc.N₀ ≤ cs.shared.heap.allocs.length) (hCM : ConcCoordMapInRange cs)
    (hAt : cs.tasks[tid.id]? = some (.running stmt env k))
    (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    StepPostInvEx oc envRawRoot phaseW? tid k cs cs' := by
  have hTidLt : tid.id < cs.tasks.length := (List.getElem?_eq_some_iff.mp hAt).1
  cases hSpec with
  | noHeap hNH => exact (step_noHeap hAt hNH hStep).toEx hTagPh
  | dead hD => exact False.elim (hD tid isPar cs cs' k hAt hStep)
  | @loopCrops _ _ _ _ _ _ _ _ remCrops _ _ _ isTopPipe hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv =>
    cases remCrops with
    | nil =>
      rw [List.foldr_nil] at hRaw
      exact step_emitLoopCrops_full hSa hSfi (List.suffix_refl _) hTagPh hTopT hTopF hRaw hSO hNxt hEnv hTid1 hN0Le hCM hAt hStep
    | cons hd rest =>
      exact (step_loopCrops hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv hAt hStep
        (fun h _ => by cases h)).toEx hTagPh
  | emitLoopCrops isTopPipe hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv =>
    exact step_emitLoopCrops_full hSa hSfi hSuf hTagPh hTopT hTopF hRaw hSO hNxt hEnv hTid1 hN0Le hCM hAt hStep
  | ownedDecls isTopPipe hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv =>
    exact step_ownedDecls_full hSa hSfi hSuf hTagPh hTopT hTopF hRaw hSO hNxt hEnv hTid1 hN0Le hCM hAt hStep
  | declMid isTopPipe hSa hSfi hSuf hTopT hTopF hWC hMid hSO hNxt hEnv =>
    exact (step_declMid hSa hSfi hSuf hTopT hTopF hWC hMid hSO hNxt hEnv hAt hStep).toEx hTagPh
  | pipeBlock hPipe hLkSem hEnv =>
    cases hStep with
    | step_block hA =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact (stepPostInv_setReturn (tag? := none) (sh' := cs.shared) hTidLt fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .seqPipeStages hPipe (Nat.zero_le _) hLkSem hEnv)) .inl).toEx
          (fun _ h => by cases h)
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | pipeWait hPipe hs hLkSem => exact False.elim (hNotWait _ _ hPipe hs rfl hLkSem)
  | pipeSig hPipe hs hLkSem => exact False.elim (hNotSig _ _ hPipe hs rfl hLkSem)
  | itemsBlock hFlat hSOList hNxt hEnv =>
    cases hStep with
    | step_block hA =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact (stepPostInv_setReturn (tag? := tag?) (sh' := cs.shared) hTidLt fun f hf =>
        (List.mem_cons.mp hf).elim (fun e => .inr (e ▸ .seqItems hTagPh hFlat hSOList hNxt hEnv)) .inl).toEx hTagPh
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | childPre hF hIt hc1 hcLt hPar hSaC hSfiC hStpPos hTag hPhase hSO hNxt hEnv =>
    exact (step_childPre hF hIt hc1 hcLt hPar hSaC hSfiC hStpPos hTag hTagPh hPhase hSO hNxt hEnv hN0Le hAt hStep).toEx hTagPh
  | call _ _ _ _ _ =>
    cases hStep with
    | step_call_ok hA _ _ _ _ _ =>
      rw [hA, Option.some.injEq] at hAt; cases hAt
      exact (stepPostInv_setReturn (tag? := tag?) hTidLt (fun _ h => .inl h)).toEx hTagPh
    | _ => simp only [hAt, Option.some.injEq, TaskStatus.running.injEq, reduceCtorEq, false_and] at *
  | copyEdge hsf hComp hk ho hInp hNotElim hPad hTag hPhase hNxt hEnv =>
    exact (step_copyEdge hsf hComp hk ho hInp hNotElim hPad hTag hTagPh hPhase hNxt hEnv hTid1 hCM hAt hStep).toEx hTagPh
  | lowerCopy cm hTag hPhase =>
    exact (step_lowerCopy cm hTag hTagPh hPhase hTid1 hCM hAt hStep).toEx hTagPh

end Slinky.Builder
