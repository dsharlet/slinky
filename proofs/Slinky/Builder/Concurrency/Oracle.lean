/-
Concurrent adjacent-inversion disjointness oracle (`prefixLoopMatch_invSwapOracle`):
1. `OuterAccessSpec.transportHeap` across `OuterMetaInv`.
2. Normalization of `ExecStmtSpec` at actual heap R/W sites (`.callStmt` / `.copyStmt`).
3. Unified step footprint & outer-access extraction (`step_extract_footprint_and_outer`).
4. Mode-1 (data-parallel) and Mode-2 (pipelined) assembly into `InvSwapOracle`.
-/

module

public import Slinky.Builder.Concurrency.OracleDisjoint

@[expose] public section

namespace Slinky.Builder

/-! ### Section 1: Heap-Metadata Transport & Head-Constructor Helpers -/

/-- Transport an `OuterAccessSpec` across a heap transition that preserves outer `< oc.N₀` metadata. -/
def OuterAccessSpec.transportHeap {oc : OracleLoopCtx} {w : Nat} {envRawRoot : Env}
    {idOpt : AllocId} {key : Coord} {h₁ h₂ : Heap}
    (acc : OuterAccessSpec oc w envRawRoot idOpt key h₁)
    (hLt0 : idOpt.id < oc.N₀) (hOM : OuterMetaInv oc.N₀ h₁ h₂) :
    OuterAccessSpec oc w envRawRoot idOpt key h₂ :=
  { acc with
    hKey := by
      obtain ⟨a₁, hg₁, hFold₁⟩ := acc.hKey
      obtain ⟨a₂, hg₂, hMeta⟩ := hOM.meta_eq idOpt hLt0 a₁ hg₁
      exact ⟨a₂, hg₂, hMeta.1 ▸ hFold₁⟩ }

/-- Syntactic predicate: `s` is a heap-accessing statement (`.callStmt` or `.copyStmt`). -/
def stmtIsRW : Stmt → Bool
  | .callStmt _ _ _ _ _ | .copyStmt _ _ _ _ _ _ => true
  | _ => false

theorem stmtIsRW_implementCopies_false {s : Stmt} {nxt : Nat} (h : stmtIsRW s = false) :
    stmtIsRW (implementCopiesAux s nxt).1 = false := by
  cases s <;> simp [stmtIsRW, implementCopiesAux] at h ⊢

theorem stmtIsRW_sameOuter_false {loc : LocalAllocMap} {raw opt : Stmt}
    (hSO : SameOuterStmt loc raw opt) (h : stmtIsRW raw = false) : stmtIsRW opt = false := by
  cases hSO <;> simp [stmtIsRW] at h ⊢

theorem stmtIsRW_emitBufferDecl_false (al : AliasedPipeline) (n : BufferNode) (body : Stmt) :
    stmtIsRW (emitBufferDecl al n body) = false := by
  unfold emitBufferDecl
  cases al.forest.parentOf? n.sym with
  | none => cases al.forest.sharedSym? n.sym <;> rfl
  | some p =>
    rcases p with ⟨_, tr⟩
    dsimp only
    cases tr.emitKind with
    | cropOnly nc => cases nc <;> rfl
    | sliceView _ => cases al.forest.viewTmpSym? n.sym <;> rfl
    | transposeView _ nc => cases nc <;> [cases al.forest.viewTmpSym? n.sym <;> rfl; rfl]
    | shiftedMakeBuffer _ _ => rfl

theorem stmtIsRW_declMidKind_false {oc : OracleLoopCtx} {rCur : LoopRef} {env envRaw : Env}
    {n : BufferNode} {withClone rawMid : Stmt}
    (h : DeclMidKind oc rCur env envRaw n withClone rawMid) : stmtIsRW rawMid = false := by
  cases h <;> rfl

theorem stmtIsRW_childPrePhase_false {oc : OracleLoopCtx} {fuelC : Nat} {c : LoopRef}
    {saC : ScopeAnalysis} {sfiC : ScopeFoldInfo} {env envRaw : Env} {rawS : Stmt}
    (h : ChildPrePhase oc fuelC c saC sfiC env envRaw rawS) : stmtIsRW rawS = false := by
  cases h with
  | atOrigMin =>
    unfold childLoopWithOrigMin childLoopWithSync emitSyncBuffers
    cases sfiC.origMinVar? with
    | some _ => rfl
    | none =>
      cases oc.ctx.fp.findScopeConc? c with
      | none => rfl
      | some sci =>
        dsimp only; split
        · cases sci.semSym? <;> cases sci.semInitVar? <;> rfl
        · rfl
  | atSync _ =>
    unfold childLoopWithSync emitSyncBuffers
    cases oc.ctx.fp.findScopeConc? c with
    | none => rfl
    | some sci =>
      dsimp only; split
      · cases sci.semSym? <;> cases sci.semInitVar? <;> rfl
      · rfl
  | atSyncBlock _ _ _ _ => rfl
  | atLoop _ => rfl

/-! ### Section 2: Normalizing `ExecStmtSpec` at Heap R/W Sites -/

/-- Normalized specification for an executing `.callStmt` or `.copyStmt`. -/
inductive RWStmtSpec (oc : OracleLoopCtx) (envRawRoot : Env) (tag? : Option (StageTag oc)) :
    Stmt → Env → Prop where
  | call {rCur fuel sf opId scalars attrs env envRaw loc} :
      sf ∈ oc.ctx.ap.sanFuncs →
      oc.ctx.ap.resolved.computeAt sf.orig.id = rCur →
      sf.orig.kind = .call opId scalars attrs →
      StageTagFuncOk oc rCur tag? sf.orig.id →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] []
        (stmtMentionsVar · (.callStmt opId
          (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sf.orig.outputs.map (·.buffer))
          (sf.scalarVars.map fun (v, _) => Expr.var v) attrs)) →
      RWStmtSpec oc envRawRoot tag?
        (.callStmt opId
          (sf.inputs.map fun sinp => inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sf.orig.outputs.map (·.buffer))
          (sf.scalarVars.map fun (v, _) => Expr.var v) attrs) env
  | copy {rCur envRaw origEnv origSrcBuf origDstBuf origPadBuf? stmt env}
      (cm : CopyEdgeMeta oc envRawRoot rCur envRaw origEnv origSrcBuf origDstBuf origPadBuf?) :
      StageTagFuncOk oc rCur tag? cm.sf.orig.id →
      LowerCopyPhase cm.copyOp (cm.sinp.bounds.map fun iv => iv.min.getD (.const 0))
        origEnv origSrcBuf origDstBuf origPadBuf? cm.o.dims stmt env →
      RWStmtSpec oc envRawRoot tag? stmt env

/-- Peel a `CopyEdgePhase` that already reduced to `.copyStmt` (`hasInCrop = hasOutCrop = hasOutSlice = false`)
    directly into `RWStmtSpec.copy`. -/
private theorem copyEdge_to_rwSpec {oc : OracleLoopCtx} {envRawRoot env envRaw : Env}
    {tag? : Option (StageTag oc)} {rCur : LoopRef} {fuel : Nat} {loc : LocalAllocMap}
    {sf : SanitizedFunc} {copyOp : Option CopyOpId} {isPadded : Bool}
    {o : FuncOutput} {sinp : SanitizedFuncInput} {idx : Nat} {padSym? : Option Var}
    {rawS : Stmt} {nxt : Nat}
    (hsf : sf ∈ oc.ctx.ap.sanFuncs) (hComp : oc.ctx.ap.resolved.computeAt sf.orig.id = rCur)
    (hk : sf.orig.kind = .copy copyOp isPadded) (ho : sf.orig.outputs = [o])
    (hInp : sf.inputs[idx]? = some sinp)
    (hNotElim : isPadded = false → oc.ctx.al.forest.isEliminatedEdge sf.orig.id idx = false ∧ padSym? = none)
    (hPad : isPadded = true → idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧ padSym? = some padInp.orig.buffer)
    (hTag : StageTagFuncOk oc rCur tag? sf.orig.id)
    (hPhase : CopyEdgePhase oc rCur env envRaw sf copyOp isPadded o sinp idx padSym? rawS)
    (hNxt : stmtMaxVarId rawS < nxt)
    (hEnv : ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · rawS))
    (hRW : stmtIsRW (implementCopiesAux rawS nxt).1 = true) :
    RWStmtSpec oc envRawRoot tag? (implementCopiesAux rawS nxt).1 env := by
  have hSfP := oc.ctx.ha.sanFuncs_props sf hsf
  have hIdxLt : idx < sf.orig.inputs.length := by have := (List.getElem?_eq_some_iff.mp hInp).1; have := hSfP.inputs_len; omega
  have hInpP := hSfP.inputProps idx sinp sf.orig.inputs[idx] hInp (List.getElem?_eq_getElem hIdxLt)
  have hFromOutSlice : ∀ (srcBuf dstBuf0 dstAC : BufferVal) (outCropBox : List (Option Int × Option Int)),
      env.lookupBuf (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) = some srcBuf →
      OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer srcBuf →
      (IsMutableRoot oc.ctx sinp.orig.buffer →
        (!edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig) = true →
        ∀ cSrc, srcBuf.ContainsCoord cSrc →
          ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
            MathBuf.CoordInOptBox inCropBox cSrc) →
      CurBufProps oc.ctx oc.N₀ oc.φ oc.live oc.stRaw rCur envRaw false o.buffer dstBuf0 →
      env.lookupBuf (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
          then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer) = some dstAC →
      evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.outputCrop = .ok outCropBox →
      (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome)
          then dstAC = dstBuf0.cropBuffer outCropBox else dstAC = dstBuf0 ∧ ∀ c, MathBuf.CoordInOptBox outCropBox c) →
      stmtMaxVarId (copyEdgeS1 oc copyOp o sinp padSym?) < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · (copyEdgeS1 oc copyOp o sinp padSym?)) →
      stmtIsRW (implementCopiesAux (copyEdgeS1 oc copyOp o sinp padSym?) nxt).1 = true →
      RWStmtSpec oc envRawRoot tag? (implementCopiesAux (copyEdgeS1 oc copyOp o sinp padSym?) nxt).1 env := by
    intro srcBuf dstBuf0 dstAC outCropBox hLkSrc hSrcView hSrcInCrop hDstCur hLkDstAC hEvOC hDstAC hN1 hE1 hRW1
    have hOS : sinp.outputSlice.any Option.isSome = false := by
      cases h : sinp.outputSlice.any Option.isSome with
      | false => rfl
      | true => unfold copyEdgeS1 at hRW1; simp only [h, ↓reduceIte, implementCopiesAux, stmtIsRW] at hRW1; cases hRW1
    have hPadLookup : ∃ origPadBuf? : Option BufferVal,
        (match padSym?.map (inputSymForUse oc.ctx.ap), origPadBuf? with
         | none, none => True | some pv, some pb => env.lookupBuf pv = some pb | _, _ => False) ∧
        (match isPadded, origPadBuf? with
         | false, none => True
         | true, some padBuf => idx = 0 ∧ ∃ padInp, sf.inputs = [sinp, padInp] ∧
             OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw padInp.orig.buffer padBuf
         | _, _ => False) := by
      cases isPadded with
      | false => obtain ⟨_, rfl⟩ := hNotElim rfl; exact ⟨none, trivial, trivial⟩
      | true =>
        obtain ⟨rfl, padInp, hInpsS, rfl⟩ := hPad rfl
        have hLt1 : 1 < sf.orig.inputs.length := by have := hSfP.inputs_len; rw [hInpsS] at this; simp at this; omega
        have hPadIn : padInp.orig ∈ sf.orig.inputs :=
          (hSfP.inputProps 1 padInp sf.orig.inputs[1] (by simp [hInpsS]) (List.getElem?_eq_getElem hLt1)).orig_eq ▸ List.getElem_mem hLt1
        have hMentP : stmtMentionsVar (inputSymForUse oc.ctx.ap padInp.orig.buffer) (copyEdgeS1 oc copyOp o sinp (some padInp.orig.buffer)) = true := by
          unfold copyEdgeS1 copyEdgeS0; dsimp only; split <;> simp [stmtMentionsVar]
        obtain ⟨padBuf, hLkP, hViewP⟩ := hE1.hBuf.hInUse padInp.orig.buffer (isDeclaredBuf_of_funcInput hsf hComp hPadIn) hMentP
        exact ⟨some padBuf, hLkP, ⟨rfl, padInp, hInpsS, hViewP.hOuterView⟩⟩
    obtain ⟨origPadBuf?, hPadLk0, hPadInv⟩ := hPadLookup
    have hSlAllNone : sinp.outputSlice.all Option.isNone = true := List.all_eq_true.mpr fun s? hs? => by
      cases s? with | none => rfl | some e => have : sinp.outputSlice.any Option.isSome = true := List.any_eq_true.mpr ⟨some e, hs?, rfl⟩; rw [hOS] at this; cases this
    have hEvSlSan := evalOptIntExprList_of_all_none (fnEnv := oc.ctx.opEnv.exprFns) (td := fun _ => false) (env := oc.ctx.sanEnv) (st := {}) hSlAllNone
    have hBoundsM : ∀ e ∈ sinp.bounds.map (fun iv => iv.min.getD (.const 0)), ∀ v, exprMentionsVar v e = true →
        stmtMentionsVar v (copyEdgeS1 oc copyOp o sinp padSym?) = true := fun e he v hvM => by
      have hL := exprMentionsVarList_of_mem he hvM
      unfold copyEdgeS1 copyEdgeS0; dsimp only; split <;> simp [stmtMentionsVar, hL]
    let cm := copyEdgeMeta_of_atOutSlice (origEnv := env) (origPadBuf? := origPadBuf?) (dstFinal := dstAC)
      hsf hComp hk ho hInp hNotElim (by cases isPadded <;> cases origPadBuf? <;> exact hPadInv) hE1.hSc
      hE1.hRootCrops hE1.hOwnedRaw (fun _ _ => rfl) hBoundsM hSrcView hSrcInCrop hDstCur hEvOC hDstAC hEvSlSan (by simp [hOS])
    have hNxtS0 : stmtMaxVarId (.copyStmt copyOp
        (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer)
        (sinp.bounds.map fun iv => iv.min.getD (.const 0))
        (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer)
        o.dims (padSym?.map (inputSymForUse oc.ctx.ap))) < nxt := by
      unfold copyEdgeS1 copyEdgeS0 at hN1; dsimp only at hN1; simp only [hOS, Bool.false_eq_true, ↓reduceIte] at hN1; exact hN1
    have hSpec := loweredCopySpec_init (padBuf? := origPadBuf?) hNxtS0 hLkSrc hLkDstAC (by
      cases padSym? <;> cases origPadBuf? <;> [trivial; exact False.elim hPadLk0; exact False.elim hPadLk0; exact hPadLk0])
    have hEqS0 : (implementCopiesAux (copyEdgeS1 oc copyOp o sinp padSym?) nxt).1 =
        (lowerCopyStmt copyOp
          (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
            then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer)
          (sinp.bounds.map fun iv => iv.min.getD (.const 0))
          (if sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) then ⟨oc.ctx.al.nextVarId + 1⟩ else o.buffer)
          o.dims (padSym?.map (inputSymForUse oc.ctx.ap)) nxt).1 := by
      unfold copyEdgeS1 copyEdgeS0; dsimp only; simp only [hOS, Bool.false_eq_true, ↓reduceIte, implementCopiesAux]
    exact hEqS0 ▸ .copy cm hTag (.start hSpec)
  have hFromOutCrop : ∀ (srcBuf : BufferVal),
      env.lookupBuf (if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
          then ⟨oc.ctx.al.nextVarId⟩ else inputSymForUse oc.ctx.ap sinp.orig.buffer) = some srcBuf →
      OuterBufView oc.ctx oc.N₀ oc.φ oc.live oc.stRaw sinp.orig.buffer srcBuf →
      (IsMutableRoot oc.ctx sinp.orig.buffer →
        (!edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig) = true →
        ∀ cSrc, srcBuf.ContainsCoord cSrc →
          ∃ inCropBox, evalPureBox oc.ctx.opEnv.exprFns oc.ctx.sanEnv sinp.inputCrop = .ok inCropBox ∧
            MathBuf.CoordInOptBox inCropBox cSrc) →
      stmtMaxVarId (copyEdgeS2 oc copyOp o sinp padSym?) < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] [] (stmtMentionsVar · (copyEdgeS2 oc copyOp o sinp padSym?)) →
      stmtIsRW (implementCopiesAux (copyEdgeS2 oc copyOp o sinp padSym?) nxt).1 = true →
      RWStmtSpec oc envRawRoot tag? (implementCopiesAux (copyEdgeS2 oc copyOp o sinp padSym?) nxt).1 env := by
    intro srcBuf hLkSrc hSrcView hSrcInCrop hN2 hE2 hRW2
    have hOC : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) = false := by
      cases h : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) with
      | false => rfl
      | true => unfold copyEdgeS2 at hRW2; simp only [h, ↓reduceIte, implementCopiesAux, stmtIsRW] at hRW2; cases hRW2
    have hEq2 : copyEdgeS2 oc copyOp o sinp padSym? = copyEdgeS1 oc copyOp o sinp padSym? := by
      unfold copyEdgeS2; simp only [hOC, Bool.false_eq_true, ↓reduceIte]
    rw [hEq2] at hN2 hE2 hRW2 ⊢
    have hMentO : stmtMentionsVar o.buffer (copyEdgeS1 oc copyOp o sinp padSym?) = true := by
      unfold copyEdgeS1 copyEdgeS0; simp only [hOC, Bool.false_eq_true, ↓reduceIte]; split <;> simp [stmtMentionsVar]
    obtain ⟨dstBuf0, hLkO, hDstCur⟩ := hE2.hBuf.hCur o.buffer (isDeclaredBuf_of_funcOutput (o := o) hsf hComp (by simp [ho])) hMentO
    obtain ⟨hEvSan, hAllIn⟩ := evalPureBox_of_noCrop (fnEnv := oc.ctx.opEnv.exprFns) (ρ := oc.ctx.sanEnv) hOC
    exact hFromOutSlice srcBuf dstBuf0 dstBuf0 _ hLkSrc hSrcView hSrcInCrop hDstCur
      (by simp only [hOC, Bool.false_eq_true, ↓reduceIte]; exact hLkO) hEvSan
      (by simp only [hOC, Bool.false_eq_true, ↓reduceIte]; exact ⟨trivial, hAllIn⟩) hN2 hE2 hRW2
  cases hPhase with
  | atInCrop =>
    have hEqEmit : emitCopyEdge oc.ctx.al copyOp o sinp padSym? =
        if !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig
        then .cropBuffer ⟨oc.ctx.al.nextVarId⟩ (inputSymForUse oc.ctx.ap sinp.orig.buffer) sinp.inputCrop (copyEdgeS2 oc copyOp o sinp padSym?)
        else copyEdgeS2 oc copyOp o sinp padSym? := by
      unfold emitCopyEdge copyEdgeS2 copyEdgeS1 copyEdgeS0; simp only [oc.ctx.ha.spec_eq]
    rw [hEqEmit] at hNxt hEnv hRW ⊢
    have hIC : (!edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig) = false := by
      cases h : !edgeInputCropImplied o ((oc.ctx.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig with
      | false => rfl
      | true => simp only [h, ↓reduceIte, implementCopiesAux, stmtIsRW] at hRW; cases hRW
    simp only [hIC, Bool.false_eq_true, ↓reduceIte] at hNxt hEnv hRW ⊢
    have hMentS : stmtMentionsVar (inputSymForUse oc.ctx.ap sinp.orig.buffer) (copyEdgeS2 oc copyOp o sinp padSym?) = true := by
      unfold copyEdgeS2 copyEdgeS1 copyEdgeS0; simp only [hIC, Bool.false_eq_true, ↓reduceIte]; split <;> split <;> simp [stmtMentionsVar]
    obtain ⟨srcBuf0, hLkS, hSrcIn0⟩ := hEnv.hBuf.hInUse sinp.orig.buffer
      (isDeclaredBuf_of_funcInput hsf hComp (hInpP.orig_eq ▸ List.getElem_mem hIdxLt)) hMentS
    exact hFromOutCrop srcBuf0 (by simp only [hIC, Bool.false_eq_true, ↓reduceIte]; exact hLkS) hSrcIn0.hOuterView
      (fun _ h => by rw [hIC] at h; cases h) hNxt hEnv hRW
  | atOutCrop srcBuf hLkSrc hSrcView hSrcInCrop =>
    exact hFromOutCrop srcBuf hLkSrc hSrcView hSrcInCrop hNxt hEnv hRW
  | atOutSlice srcBuf dstBuf0 dstAC outCropBox hLkSrc hSrcView hSrcInCrop hDstCur hLkDstAC hEvOC hDstAC =>
    exact hFromOutSlice srcBuf dstBuf0 dstAC outCropBox hLkSrc hSrcView hSrcInCrop hDstCur hLkDstAC hEvOC hDstAC hNxt hEnv hRW

/-- Normalize any `ExecStmtSpec` whose statement is `.callStmt` or `.copyStmt` to `RWStmtSpec`,
    preserving Mode-2 stage `s`. -/
theorem execStmtSpec_to_rwSpec {oc : OracleLoopCtx} {envRawRoot : Env}
    {tag? : Option (StageTag oc)} {stmt : Stmt} {env : Env}
    (hSpec : ExecStmtSpec oc envRawRoot tag? stmt env)
    (hRW : stmtIsRW stmt = true) (hNotDead : ¬ DeadStmt oc.ctx.opEnv stmt env) :
    ∃ tag'?, (∀ t', tag'? = some t' → ∃ t, tag? = some t ∧ t'.s = t.s) ∧
      RWStmtSpec oc envRawRoot tag'? stmt env := by
  have hFromOwned : ∀ {rCur fuel sa sfi envRaw loc remOwned rawS s1 nxt isTopPipe},
      oc.ctx.ap.findScope? rCur = some sa → oc.ctx.fp.findScopeFold? rCur = some sfi →
      (isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧ env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧ s1 = rawS) →
      (isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧ StageTagOk oc rCur tag?) →
      rawS = remOwned.foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi) →
      SameOuterStmt loc rawS s1 → stmtMaxVarId s1 < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] [] remOwned (stmtMentionsVar · s1) →
      stmtIsRW (implementCopiesAux s1 nxt).1 = true →
      ∃ tag'?, (∀ t', tag'? = some t' → ∃ t, tag? = some t ∧ t'.s = t.s) ∧
        RWStmtSpec oc envRawRoot tag'? (implementCopiesAux s1 nxt).1 env := by
    intro rCur fuel sa sfi envRaw loc remOwned rawS s1 nxt isTopPipe _ _ hTopT hTopF hRaw hSO hNxt hEnv hRW1
    cases remOwned with
    | cons n rest =>
      rw [List.foldr_cons] at hRaw; subst rawS
      have hF := stmtIsRW_implementCopies_false (nxt := nxt) (stmtIsRW_sameOuter_false hSO (stmtIsRW_emitBufferDecl_false oc.ctx.al n _))
      rw [hF] at hRW1; cases hRW1
    | nil =>
      rw [List.foldr_nil] at hRaw; subst rawS
      cases isTopPipe with
      | true =>
        obtain ⟨_, _, _, ps, _, _, hBlk, rfl⟩ := hTopT rfl
        rw [hBlk] at hRW1; simp [stmtIsRW] at hRW1
      | false =>
        obtain ⟨hNePipe, hTagOk⟩ := hTopF rfl
        obtain ⟨rawFlat, hBodyEq, hRawFlat⟩ := rawFlatSeq_of_scopeBody0 (sa := sa) (sfi := sfi) hEnv.hrLt hEnv.hFuel hNePipe hTagOk
        rw [hBodyEq] at hSO
        cases rawFlat with
        | nil => cases hSO; simp [implementCopiesAux, stmtIsRW] at hRW1
        | cons r0 rawRest =>
          cases rawRest with
          | cons _ _ => cases hSO; simp [implementCopiesAux, stmtIsRW] at hRW1
          | nil =>
            cases hRawFlat with
            | deadCheck _ _ _ _ => cases hSO; simp [implementCopiesAux, stmtIsRW] at hRW1
            | @cons _ _ tagElem? hTagE hEl _ =>
              cases hEl with
              | noHeap hNH _ =>
                have hNH1 := stmtNoHeap_implementCopies.1 s1 nxt (stmtNoHeap_sameOuter hSO hNH)
                cases h1 : (implementCopiesAux s1 nxt).1 <;> simp [h1, stmtNoHeap, stmtIsRW] at hNH1 hRW1
              | callFunc sf opId scalars attrs hsf hComp hk hTagF =>
                cases hSO; exact ⟨tagElem?, hTagE, .call hsf hComp hk hTagF hEnv⟩
              | copyEdge sf copyOp isPadded o sinp idx padSym? hsf hComp hk ho hInp hNotElim hPad hTagF =>
                have hS1Eq : s1 = emitCopyEdge oc.ctx.al copyOp o sinp padSym? := by
                  unfold emitCopyEdge at hSO ⊢; dsimp only at hSO ⊢
                  cases h1 : !edgeInputCropImplied o ((oc.ctx.al.ap.spec.findBuffer? o.buffer).map (·.dims.length) |>.getD 0) sinp.orig <;>
                    simp only [h1, Bool.false_eq_true, ↓reduceIte] at hSO ⊢
                  · cases h2 : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) <;>
                      simp only [h2, Bool.false_eq_true, ↓reduceIte] at hSO ⊢
                    · cases h3 : sinp.outputSlice.any Option.isSome <;>
                        simp only [h3, Bool.false_eq_true, ↓reduceIte] at hSO ⊢
                      · cases hSO; rfl
                      · cases hSO with | sliceBuffer hSO3 => cases hSO3; rfl
                    · cases hSO with | cropBuffer hSO2 =>
                      cases h3 : sinp.outputSlice.any Option.isSome <;>
                        simp only [h3, Bool.false_eq_true, ↓reduceIte] at hSO2 ⊢
                      · cases hSO2; rfl
                      · cases hSO2 with | sliceBuffer hSO3 => cases hSO3; rfl
                  · cases hSO with | cropBuffer hSO1 =>
                    cases h2 : sinp.outputCrop.any (fun iv => iv.min.isSome || iv.max.isSome) <;>
                      simp only [h2, Bool.false_eq_true, ↓reduceIte] at hSO1 ⊢
                    · cases h3 : sinp.outputSlice.any Option.isSome <;>
                        simp only [h3, Bool.false_eq_true, ↓reduceIte] at hSO1 ⊢
                      · cases hSO1; rfl
                      · cases hSO1 with | sliceBuffer hSO3 => cases hSO3; rfl
                    · cases hSO1 with | cropBuffer hSO2 =>
                      cases h3 : sinp.outputSlice.any Option.isSome <;>
                        simp only [h3, Bool.false_eq_true, ↓reduceIte] at hSO2 ⊢
                      · cases hSO2; rfl
                      · cases hSO2 with | sliceBuffer hSO3 => cases hSO3; rfl
                subst s1
                exact ⟨tagElem?, hTagE, copyEdge_to_rwSpec hsf hComp hk ho hInp hNotElim hPad hTagF .atInCrop hNxt hEnv hRW1⟩
              | childLoop _ _ _ _ _ _ _ _ _ _ _ _ _ =>
                have hF := stmtIsRW_implementCopies_false (nxt := nxt)
                  (stmtIsRW_sameOuter_false hSO (stmtIsRW_childPrePhase_false (.atOrigMin (oc := oc) (env := env) (envRaw := envRaw))))
                rw [hF] at hRW1; cases hRW1
  have hFromEmit : ∀ {rCur fuel sa sfi envRaw loc remEmit rawS s1 nxt isTopPipe},
      oc.ctx.ap.findScope? rCur = some sa → oc.ctx.fp.findScopeFold? rCur = some sfi →
      remEmit <:+ loopCropNodes oc.ctx.ap rCur →
      (isTopPipe = true → rCur = oc.rRoot ∧ fuel = oc.fuelRoot ∧ tag? = none ∧
        ∃ ps, oc.pipe? = some ps ∧ env.lookupBuf ps.semSym = some (mkSemBuf ps.semId ps.S ps.colMaxVal) ∧
          (implementCopiesAux (scopeBody0 oc rCur fuel sa sfi) nxt).1 = .block (ps.stagesFrom 0) ∧ s1 = rawS) →
      (isTopPipe = false → (oc.pipe?.isSome = true → rCur ≠ oc.rRoot) ∧ StageTagOk oc rCur tag?) →
      rawS = remEmit.foldr (fun n acc => if oc.ctx.al.isExtReadOnlyRoot n.sym then acc
        else match oc.ctx.fp.curBoundsAt rCur n.sym with | some curBox => .cropBuffer n.sym n.sym curBox acc | none => acc)
        ((sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)).foldr (emitBufferDecl oc.ctx.al) (scopeBody0 oc rCur fuel sa sfi)) →
      SameOuterStmt loc rawS s1 → stmtMaxVarId s1 < nxt →
      ScopeEnvInv oc envRawRoot rCur fuel env envRaw loc [] remEmit
        (sortNodesByAliasDepth oc.ctx.al.forest (scopeOwnedNodes oc.ctx.ap rCur)) (stmtMentionsVar · s1) →
      stmtIsRW (implementCopiesAux s1 nxt).1 = true →
      ∃ tag'?, (∀ t', tag'? = some t' → ∃ t, tag? = some t ∧ t'.s = t.s) ∧
        RWStmtSpec oc envRawRoot tag'? (implementCopiesAux s1 nxt).1 env := by
    intro rCur fuel sa sfi envRaw loc remEmit rawS s1 nxt isTopPipe hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv hRW1
    induction remEmit generalizing rawS s1 with
    | nil =>
      rw [List.foldr_nil] at hRaw
      exact hFromOwned hSa hSfi hTopT hTopF hRaw hSO hNxt hEnv hRW1
    | cons n rest ih =>
      have hnMem := hSuf.subset List.mem_cons_self
      have hNdEmit : ((loopCropNodes oc.ctx.ap rCur).map (·.sym)).Nodup :=
        (List.Sublist.map BufferNode.sym List.filter_sublist).nodup oc.ctx.ha.nodes_nodup
      obtain ⟨pref, hPrefEq⟩ := hSuf
      have hNotInRest : ∀ n' ∈ rest, n'.sym ≠ n.sym := fun n' hn' hEq => by
        rw [← hPrefEq, List.map_append, List.map_cons, List.nodup_append, List.nodup_cons] at hNdEmit
        exact hNdEmit.2.1.1 (List.mem_map.mpr ⟨n', hn', hEq⟩)
      cases hRo : oc.ctx.al.isExtReadOnlyRoot n.sym with
      | true =>
        rw [List.foldr_cons] at hRaw; simp only [hRo, ↓reduceIte] at hRaw
        exact ih (suffix_of_cons_suffix ⟨pref, hPrefEq⟩) hTopT hRaw hSO hNxt
          { hEnv with
            hBuf := hEnv.hBuf.step_emitCrop hEnv.hr1 hEnv.hrLt hnMem hNotInRest (fun _ h => h) (.inl ⟨hRo, rfl⟩)
            hRootCrops := rootCropsEvalOk_step_emitCrop hEnv.hRootCrops hEnv.hSc.hAgRoot (.inl hRo) } hRW1
      | false =>
        obtain ⟨hbM, hbS, _⟩ := mem_nodes_spec_buf oc.ctx.ha (List.mem_filter.mp hnMem).1
        obtain ⟨_, curBox, _, hCurB, _⟩ := oc.ctx.hf.bounds_complete rCur hEnv.hrLt n.expr hbM
        rw [hbS] at hCurB; rw [List.foldr_cons] at hRaw; simp only [hRo, Bool.false_eq_true, ↓reduceIte, hCurB] at hRaw
        subst rawS; cases hSO; simp [implementCopiesAux, stmtIsRW] at hRW1
  cases hSpec with
  | noHeap hNH => cases stmt <;> simp [stmtNoHeap, stmtIsRW] at hNH hRW
  | dead hD => exact absurd hD hNotDead
  | pipeBlock _ _ _ | itemsBlock _ _ _ _ => simp [stmtIsRW] at hRW
  | pipeWait _ _ _ => unfold PipeSemSpec.waitStmt at hRW; simp [stmtIsRW] at hRW
  | pipeSig _ _ _ => unfold PipeSemSpec.sigStmt at hRW; simp [stmtIsRW] at hRW
  | declMid _ _ _ _ _ _ _ hMid hSO _ _ =>
    rw [stmtIsRW_implementCopies_false (stmtIsRW_sameOuter_false hSO (stmtIsRW_declMidKind_false hMid))] at hRW
    cases hRW
  | childPre _ _ _ _ _ _ _ _ _ hPh hSO _ _ =>
    rw [stmtIsRW_implementCopies_false (stmtIsRW_sameOuter_false hSO (stmtIsRW_childPrePhase_false hPh))] at hRW
    cases hRW
  | @loopCrops _ _ _ _ _ _ _ _ remCrops _ _ _ _ hSa hSfi _ hTopT hTopF hRaw hSO hNxt hEnv =>
    cases remCrops with
    | cons p rest =>
      rw [List.foldr_cons] at hRaw; subst hRaw; cases hSO; simp [implementCopiesAux, stmtIsRW] at hRW
    | nil =>
      rw [List.foldr_nil] at hRaw
      exact hFromEmit hSa hSfi (List.suffix_refl _) hTopT hTopF hRaw hSO hNxt hEnv hRW
  | emitLoopCrops _ hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv =>
    exact hFromEmit hSa hSfi hSuf hTopT hTopF hRaw hSO hNxt hEnv hRW
  | ownedDecls _ hSa hSfi _ hTopT hTopF hRaw hSO hNxt hEnv =>
    exact hFromOwned hSa hSfi hTopT hTopF hRaw hSO hNxt hEnv hRW
  | call hsf hComp hk hTag hEnv =>
    exact ⟨tag?, (fun t' ht => ⟨t', ht, rfl⟩), .call hsf hComp hk hTag hEnv⟩
  | copyEdge hsf hComp hk ho hInp hNotElim hPad hTag hPhase hNxt hEnv =>
    exact ⟨tag?, (fun t' ht => ⟨t', ht, rfl⟩), copyEdge_to_rwSpec hsf hComp hk ho hInp hNotElim hPad hTag hPhase hNxt hEnv hRW⟩
  | lowerCopy cm hTag hPhase =>
    exact ⟨tag?, (fun t' ht => ⟨t', ht, rfl⟩), .copy cm hTag hPhase⟩

/-! ### Section 3: Unified Step Footprint & Outer Access Extraction -/

private theorem lowerCopyPhase_ne_callStmt {copyOp : Option CopyOpId} {srcX : List Expr}
    {origEnv : Env} {origSrcBuf origDstBuf : BufferVal} {origPadBuf? : Option BufferVal}
    {origDstX : List Var} {stmt : Stmt} {env : Env}
    (hPh : LowerCopyPhase copyOp srcX origEnv origSrcBuf origDstBuf origPadBuf? origDstX stmt env) :
    ∀ opId ins outs sc attrs, stmt ≠ .callStmt opId ins outs sc attrs := by
  intro opId ins outs sc attrs hEq
  cases hPh with
  | @start _ _ dstX pad? _ _ _ =>
    cases dstX with
    | nil => unfold lowerCopyStmt at hEq; split at hEq <;> cases hEq
    | cons _ _ =>
      unfold lowerCopyStmt at hEq
      split at hEq
      · cases hEq
      · dsimp only at hEq; split at hEq
        · cases hEq
        · cases pad? <;> cases hEq
  | _ => cases hEq

/-- Extract certified footprint, ownership, semaphore check witness, and `OuterAccessSpec` for ANY
    worker step `NoFailStep oc.ctx.opEnv tid isPar cs cs'`. -/
theorem step_extract_footprint_and_outer {oc : OracleLoopCtx} {envRawOf : Nat → Env}
    {owner : TaskId → Nat} {ao : AllocId → Nat} {phase? : Option (Nat → Nat)}
    {tid : TaskId} {isPar : Bool} {cs cs' : ConcState}
    (hInv : ConcStepInv cs) (hAl : WorkerAllocInv oc.N₀ owner ao cs)
    (hOT : WorkerOuterTaskInv oc envRawOf owner phase? cs)
    (hNe0 : tid ≠ ⟨0⟩) (hStep : NoFailStep oc.ctx.opEnv tid isPar cs cs') :
    ∃ fp : StepFootprint,
      StepHasFootprint oc.ctx.opEnv tid isPar cs cs' fp ∧
      StepFootprintOwned oc.N₀ (owner tid) ao cs.shared.heap.allocs.length cs tid fp ∧
      (∀ p ∈ fp.semPtrs, ∃ env k cond, cs.tasks[tid.id]? = some (.running (.check cond) env k) ∧
        SyncCheckPtrsRel oc.ctx.opEnv.exprFns cs.isTaskDone env cond fp.semPtrs) ∧
      (∀ idOpt key, idOpt.id < oc.N₀ → fp.W (idOpt, key) →
        ∃ acc : OuterAccessSpec oc (owner tid) (envRawOf (owner tid)) idOpt key cs.shared.heap,
          acc.isWrite = true ∧
          (∀ t, acc.tag? = some t → phase?.map (· (owner tid)) = some (2 * t.s + 1)) ∧
          ∃ stmt env k, cs.tasks[tid.id]? = some (.running stmt env k) ∧ stmtIsRW stmt = true) ∧
      (∀ idOpt key, idOpt.id < oc.N₀ → fp.R (idOpt, key) →
        ∃ acc : OuterAccessSpec oc (owner tid) (envRawOf (owner tid)) idOpt key cs.shared.heap,
          acc.isWrite = false ∧
          (∀ t, acc.tag? = some t → phase?.map (· (owner tid)) = some (2 * t.s + 1)) ∧
          ∃ stmt env k, cs.tasks[tid.id]? = some (.running stmt env k) ∧ stmtIsRW stmt = true) := by
  have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
  have hTidMk : TaskId.mk tid.id = tid := by cases tid; rfl
  have hOther :
      (∀ env k op ins outs sc a, cs.tasks[tid.id]? ≠ some (.running (.callStmt op ins outs sc a) env k)) →
      (∀ env k cid s sx d dx p, cs.tasks[tid.id]? ≠ some (.running (.copyStmt cid s sx d dx p) env k)) →
      (∀ env k cond, cs.tasks[tid.id]? ≠ some (.running (.check cond) env k)) →
      ∃ fp : StepFootprint,
        StepHasFootprint oc.ctx.opEnv tid isPar cs cs' fp ∧
        StepFootprintOwned oc.N₀ (owner tid) ao cs.shared.heap.allocs.length cs tid fp ∧
        (∀ p ∈ fp.semPtrs, ∃ env k cond, cs.tasks[tid.id]? = some (.running (.check cond) env k) ∧
          SyncCheckPtrsRel oc.ctx.opEnv.exprFns cs.isTaskDone env cond fp.semPtrs) ∧
        (∀ idOpt key, idOpt.id < oc.N₀ → fp.W (idOpt, key) →
          ∃ acc : OuterAccessSpec oc (owner tid) (envRawOf (owner tid)) idOpt key cs.shared.heap,
            acc.isWrite = true ∧
            (∀ t, acc.tag? = some t → phase?.map (· (owner tid)) = some (2 * t.s + 1)) ∧
            ∃ stmt env k, cs.tasks[tid.id]? = some (.running stmt env k) ∧ stmtIsRW stmt = true) ∧
        (∀ idOpt key, idOpt.id < oc.N₀ → fp.R (idOpt, key) →
          ∃ acc : OuterAccessSpec oc (owner tid) (envRawOf (owner tid)) idOpt key cs.shared.heap,
            acc.isWrite = false ∧
            (∀ t, acc.tag? = some t → phase?.map (· (owner tid)) = some (2 * t.s + 1)) ∧
            ∃ stmt env k, cs.tasks[tid.id]? = some (.running stmt env k) ∧ stmtIsRW stmt = true) := by
    intro hNC hNCp hNCh
    obtain ⟨fp, hL, hRW, hSem, hFree, hJoin, hFP⟩ := stepHasFootprint_other hInv.wf hStep hNC hNCp hNCh
    exact ⟨fp, hFP, stepFootprintOwned_other hInv hAl hTidPos rfl hL hRW hFree hJoin,
      (by rw [hSem]; intro _ h; cases h), (fun _ _ _ h => False.elim ((hRW _).2 h)),
      (fun _ _ _ h => False.elim ((hRW _).1 h))⟩
  have hCheckHead :
      (∃ op ins outs sc a env k, cs.tasks[tid.id]? = some (.running (.callStmt op ins outs sc a) env k)) ∨
      (∃ cid s sx d dx p env k, cs.tasks[tid.id]? = some (.running (.copyStmt cid s sx d dx p) env k)) ∨
      (∃ cond env k, cs.tasks[tid.id]? = some (.running (.check cond) env k)) ∨
      ((∀ env k op ins outs sc a, cs.tasks[tid.id]? ≠ some (.running (.callStmt op ins outs sc a) env k)) ∧
       (∀ env k cid s sx d dx p, cs.tasks[tid.id]? ≠ some (.running (.copyStmt cid s sx d dx p) env k)) ∧
       (∀ env k cond, cs.tasks[tid.id]? ≠ some (.running (.check cond) env k))) := by
    cases hAt : cs.tasks[tid.id]? with
    | none => exact .inr (.inr (.inr ⟨by simp, by simp, by simp⟩))
    | some ts =>
      cases ts with
      | running s env k =>
        cases s with
        | callStmt op ins outs sc a => exact .inl ⟨op, ins, outs, sc, a, env, k, rfl⟩
        | copyStmt cid s sx d dx p => exact .inr (.inl ⟨cid, s, sx, d, dx, p, env, k, rfl⟩)
        | check cond => exact .inr (.inr (.inl ⟨cond, env, k, rfl⟩))
        | _ => exact .inr (.inr (.inr ⟨by simp, by simp, by simp⟩))
      | _ => exact .inr (.inr (.inr ⟨by simp, by simp, by simp⟩))
  rcases hCheckHead with ⟨_, _, _, _, _, _, _, hHead⟩ | ⟨_, _, _, _, _, _, _, _, hHead⟩ | ⟨_, _, _, hHead⟩ | ⟨hNC, hNCp, hNCh⟩
  · cases hStep with
    | @step_call_ok _ _ env k _ _ _ _ _ _ _ _ _ _ _ hAt hIn hOut hSc hOp hCb =>
      have hT := hOT tid.id _ hTidPos hAt; rw [hTidMk] at hT
      rcases hT with hDead | ⟨⟨tag?, hTagPh, hSpec⟩, _, _⟩
      · exact False.elim (hDead tid false cs _ k hAt (.step_call_ok hAt hIn hOut hSc hOp hCb))
      · obtain ⟨tag'?, hTagS, hRW⟩ := execStmtSpec_to_rwSpec hSpec rfl (fun hD => hD tid false cs _ k hAt (.step_call_ok hAt hIn hOut hSc hOp hCb))
        cases hRW with
        | call hsf hComp hk hTag hEnv =>
          obtain ⟨fp, hFP, hOwn, hSem, hW, hR⟩ := extract_call_footprint_and_access hInv hAl hTidPos rfl
            hsf hComp hk hTag hEnv hAt hIn hOut hSc hOp hCb rfl
          have hTagPh' : ∀ t', tag'? = some t' → phase?.map (· (owner tid)) = some (2 * t'.s + 1) := fun t' ht' => by
            obtain ⟨t, ht, hsEq⟩ := hTagS t' ht'; rw [hsEq]; exact hTagPh t ht
          refine ⟨fp, hFP, hOwn, (by rw [hSem]; intro _ h; cases h), ?_, ?_⟩
          · intro id key hLt hW'; obtain ⟨acc, hAW, hAT⟩ := hW id key hLt hW'
            exact ⟨acc, hAW, fun t ht => hTagPh' t (hAT.symm.trans ht), _, env, k, hAt, rfl⟩
          · intro id key hLt hR'; obtain ⟨acc, hAR, hAT⟩ := hR id key hLt hR'
            exact ⟨acc, hAR, fun t ht => hTagPh' t (hAT.symm.trans ht), _, env, k, hAt, rfl⟩
        | copy _ _ hPh => exact False.elim (lowerCopyPhase_ne_callStmt hPh _ _ _ _ _ rfl)
    | _ => simp_all
  · cases hStep with
    | @step_copy _ _ env k _ _ _ _ _ _ _ _ _ _ hAt hSrc hDst hPad hCopy =>
      have hT := hOT tid.id _ hTidPos hAt; rw [hTidMk] at hT
      rcases hT with hDead | ⟨⟨tag?, hTagPh, hSpec⟩, _, _⟩
      · exact False.elim (hDead tid false cs _ k hAt (.step_copy hAt hSrc hDst hPad hCopy))
      · obtain ⟨tag'?, hTagS, hRW⟩ := execStmtSpec_to_rwSpec hSpec rfl (fun hD => hD tid false cs _ k hAt (.step_copy hAt hSrc hDst hPad hCopy))
        cases hRW with
        | copy cm hTag hPh =>
          obtain ⟨fp, hFP, hOwn, hSem, hW, hR⟩ := extract_copy_footprint_and_access hInv hAl hTidPos rfl
            cm hTag hPh hAt hSrc hDst hPad hCopy rfl
          have hTagPh' : ∀ t', tag'? = some t' → phase?.map (· (owner tid)) = some (2 * t'.s + 1) := fun t' ht' => by
            obtain ⟨t, ht, hsEq⟩ := hTagS t' ht'; rw [hsEq]; exact hTagPh t ht
          refine ⟨fp, hFP, hOwn, (by rw [hSem]; intro _ h; cases h), ?_, ?_⟩
          · intro id key hLt hW'; obtain ⟨acc, hAW, hAT⟩ := hW id key hLt hW'
            exact ⟨acc, hAW, fun t ht => hTagPh' t (hAT.symm.trans ht), _, env, k, hAt, rfl⟩
          · intro id key hLt hR'; obtain ⟨acc, hAR, hAT⟩ := hR id key hLt hR'
            exact ⟨acc, hAR, fun t ht => hTagPh' t (hAT.symm.trans ht), _, env, k, hAt, rfl⟩
    | _ => simp_all
  · cases hStep with
    | @step_check_pass _ _ env k cond _ _ hAt hEv hTr =>
      obtain ⟨ptrs, hPtrsRel, _, hFP⟩ := stepHasFootprint_check hInv.wf hAt hEv hTr
      exact ⟨{ StepFootprint.empty with semPtrs := ptrs }, hFP, stepFootprintOwned_empty,
        (fun _ _ => ⟨env, k, cond, hAt, hPtrsRel⟩), (fun _ _ _ h => False.elim h), (fun _ _ _ h => False.elim h)⟩
    | _ => simp_all
  · exact hOther hNC hNCp hNCh

/-! ### Section 4: `TraceOwned` Helper & Mode-1 / Mode-2 Oracle Assembly -/

private theorem traceOwned_owner_lt {opEnv : OpEnv} {m : Nat}
    {owner₀ ownerFin : TaskId → Nat} {steps : List (TaskId × Bool)} {cs₀ cs₁ : ConcState} {keys : List Nat}
    (hWf : ConcWf cs₀) (hNo0 : ∀ p ∈ steps, p.1 ≠ ⟨0⟩)
    (hLt0 : ∀ j, 1 ≤ j → j < cs₀.tasks.length → owner₀ ⟨j⟩ < m)
    (hTr : TraceOwned opEnv owner₀ steps cs₀ cs₁ keys ownerFin) :
    ∀ j, 1 ≤ j → j < cs₁.tasks.length → ownerFin ⟨j⟩ < m := by
  induction hTr with
  | nil _ _ => exact hLt0
  | @cons owner owner' tid isPar _ cA cB cC _ hStep _ ih =>
    have hNe0 := hNo0 _ List.mem_cons_self
    have hTidPos : 1 ≤ tid.id := by have : tid.id ≠ 0 := fun h => hNe0 (by cases tid; simp_all); omega
    have hTidLt := noFailStep_tid_lt hStep
    have hLtB : ∀ j, 1 ≤ j → j < cB.tasks.length → updateOwner owner tid cA.tasks.length cB.tasks.length ⟨j⟩ < m := by
      intro j hj hJLt
      unfold updateOwner; split
      · have hEq : TaskId.mk tid.id = tid := by cases tid; rfl
        rw [← hEq]; exact hLt0 tid.id hTidPos hTidLt
      · have hOld : j < cA.tasks.length := by dsimp only at *; omega
        exact hLt0 j hj hOld
    exact ih (noFailStep_preserves_wf hWf hStep) (fun p hp => hNo0 p (List.mem_cons_of_mem _ hp)) hLtB

private theorem spawnParallelLoop_enter_invs {ctx : SimCtx} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    {k : List KontFrame} {iters : List Int}
    (hInvEnter : ConcStepInv (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
      stPre ⟨0⟩ envPre k sym bodyOpt iters)) :
    let csEnter := spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
      stPre ⟨0⟩ envPre k sym bodyOpt iters
    WorkerSpawnInv (1 + iters.length) (fun t => t.id - 1) csEnter ∧
    WorkerAllocInv stPre.heap.allocs.length (fun t => t.id - 1) (fun _ => 0) csEnter ∧
    ConcCoordMapInRange csEnter ∧
    (∀ j, 1 ≤ j → j < csEnter.tasks.length → (fun t : TaskId => t.id - 1) ⟨j⟩ < iters.length) ∧
    (pm.sci.syncStages = 0 → WorkerOnlySemInv stPre.heap.allocs.length (fun t => t.id - 1) (fun _ => 0) csEnter) := by
  dsimp only
  have hNoCl : isClosureStmt bodyOpt = false := by
    have hNC : stmtHasNoClosures bodyOpt = true := pm.hBodyOpt ▸ implementCopies_hasNoClosures pm.hS1NoCl
    cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [stmtHasNoClosures, isClosureStmt] at hNC ⊢
    | _ => rfl
  have hInitW : initWorkerTask envPre bodyOpt (some sym) = (bodyOpt, envPre) := by
    unfold initWorkerTask; cases bodyOpt with
    | letStmt _ _ isCl _ _ => cases isCl <;> simp [isClosureStmt] at hNoCl ⊢
    | _ => rfl
  have hTaskAt : ∀ j ts, 1 ≤ j →
      (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
        stPre ⟨0⟩ envPre k sym bodyOpt iters).tasks[j]? = some ts →
      ∃ x, iters[j - 1]? = some x ∧ ts = .running bodyOpt (envPre.set sym (.int x)) [] := by
    intro j ts hj hAt
    simp only [spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hAt
    rw [List.getElem?_set_ne (by omega), List.getElem?_append_right (by simp; omega), List.length_singleton,
      List.getElem?_map] at hAt
    obtain ⟨x, hx, hEq⟩ := Option.map_eq_some_iff.mp hAt
    rw [hInitW] at hEq; exact ⟨x, hx, hEq.symm⟩
  let csEnter := spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
    stPre ⟨0⟩ envPre k sym bodyOpt iters
  have hSp : WorkerSpawnInv (1 + iters.length) (fun t => t.id - 1) csEnter :=
    ⟨(by simp [csEnter, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask]; omega),
     (fun p ts ch sv hp hAt hMem => by obtain ⟨_, _, rfl⟩ := hTaskAt p ts hp hAt; cases hMem),
     (fun j hGe hLt => by simp [csEnter, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hLt; omega)⟩
  have hAl : WorkerAllocInv stPre.heap.allocs.length (fun t => t.id - 1) (fun _ => 0) csEnter :=
    workerAllocInv_of_enter hInvEnter rfl fun j ts hj hAt => by obtain ⟨_, _, rfl⟩ := hTaskAt j ts hj hAt; rfl
  have hCM : ConcCoordMapInRange csEnter := fun j ts hj hAt => by
    obtain ⟨x, _, rfl⟩ := hTaskAt j ts hj hAt
    exact ⟨envCoordMapInRange_set_nonBuf pm.hCoordRange sym (fun _ h => by cases h), fun _ h => by cases h⟩
  have hLt : ∀ j, 1 ≤ j → j < csEnter.tasks.length → (fun t : TaskId => t.id - 1) ⟨j⟩ < iters.length := fun j hj hJLt => by
    simp [csEnter, spawnParallelLoop, ConcState.spawnTasks, ConcState.setTask] at hJLt; dsimp only; omega
  refine ⟨hSp, hAl, hCM, hLt, fun hSync0 => ⟨fun j ts hj hAt => ?_⟩⟩
  obtain ⟨x, _, rfl⟩ := hTaskAt j ts hj hAt
  exact ⟨onlySemVars_mono.1 bodyOpt (fun _ h => False.elim h) (mode1_bodyOpt_onlySemVars pm hSync0),
    fun _ h => by cases h⟩

/-- Mode-1 (data-parallel) adjacent-inversion swap oracle. -/
private theorem prefixLoopMatch_invSwapOracle_mode1 {ctx : SimCtx} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    {iv : Interval} {step : Int} {iters : List Int} {k : List KontFrame}
    (hInvEnter : ConcStepInv (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
      stPre ⟨0⟩ envPre k sym bodyOpt iters))
    (hBndPure : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max))
    (hStpPure : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step)
    (hStepPos : 0 < step) (hIt : loopIters iv step = some iters)
    (hNotSerial : ctx.fp.isStaticSerialLoop pm.r = false)
    (hDP : pm.sci.dataParallel = true) (hSync0 : pm.sci.syncStages = 0) :
    InvSwapOracle ctx.opEnv
      (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
        stPre ⟨0⟩ envPre k sym bodyOpt iters)
      (fun t => t.id - 1) := by
  let oc := mkOracleLoopCtx_mode1 pm
  obtain ⟨hLB_raw, hStep_raw⟩ := prefixLoopMatch_eval_lb_step_raw pm hBndPure hStpPure
  obtain ⟨hSimPar, hOmvPar⟩ := pm.hInvLoopOfLB iv hLB_raw
  have hSfiDP : pm.sfi.dataParallel = true := by
    rcases pm.hScCV.mode_trichotomy with h | h | h
    · rw [hDP] at h; cases h.1
    · exact h.2.2.2.2.2
    · rw [hDP] at h; cases h.1
  let D : DisjCtx oc :=
    { sciRoot := pm.sci, hSciRoot := pm.hSci, hScCV := pm.hScCV, hNotSerial := hNotSerial,
      loopEnvRaw := pm.loopEnvRaw, done := pm.done, stPre := stPre, iv := iv, step := step, iters := iters,
      hN0Eq := rfl, hSimPar := hSimPar, hLCPar := pm.hLCPar, hOmvPar := hOmvPar,
      hLB := hLB_raw, hStep := hStep_raw, hStepPos := hStepPos, hIters := hIt,
      hAllocCompat := pm.hOuterMap.alloc_compat, hMode := .inl ⟨rfl, hDP, hSync0, hSfiDP⟩ }
  obtain ⟨hSpE, hAlE, hCME, hLtE, hOSEFn⟩ := spawnParallelLoop_enter_invs pm hInvEnter
  have hOSE := hOSEFn hSync0
  have hOTE := workerOuterTaskInv_of_enter_mode1 pm hBndPure hStpPure (iters := iters) (k := k)
  have hEnvEq : (fun w => pm.loopEnvRaw.set sym (.int (iters.getD w 0))) = D.envRawRoot := by
    funext w; simp [DisjCtx.envRawRoot, D, oc, mkOracleLoopCtx_mode1, pm.hSymEq]
  rw [hEnvEq] at hOTE
  intro prefSteps csA csB csC prefKeys ownerA tid₁ tid₂ isPar₁ isPar₂ hNo0 hT1Ne0 hT2Ne0 hTr hStep1 hStep2 hGt
  have hInvA := noFailTrace_preserves_stepInv hInvEnter hTr.toTrace
  have hInvB := noFailStep_preserves_stepInv hInvA hStep1
  have hSpA := traceOwned_preserves_workerSpawnInv hInvEnter hSpE hNo0 hTr
  obtain ⟨aoA, hAlA, hOSA⟩ := traceOwned_preserves_workerAllocAndOnlySemInv hInvEnter hAlE hOSE hNo0 hTr
  have hAlB := noFailStep_preserves_workerAllocInv hInvA hAlA hStep1 hT1Ne0
  have hOSB := noFailStep_preserves_workerOnlySemInv hInvA hAlA.n0_le hOSA hStep1 hT1Ne0
  have hOMA := traceOwned_preserves_outerMetaInv hInvEnter hAlE (outerMetaInv_refl le_rfl) hNo0 hTr
  have hOMB := noFailStep_preserves_outerMetaInv hInvA hAlA hOMA hT1Ne0 hStep1
  have hOMAB := noFailStep_preserves_outerMetaInv hInvA hAlA (outerMetaInv_refl hAlA.n0_le) hT1Ne0 hStep1
  have hCMA := traceOwned_preserves_concCoordMapInRange hCME hNo0 hTr
  have hOTA := traceOwned_preserves_workerOuterTaskInv_mode1 rfl hInvEnter hAlE (outerMetaInv_refl le_rfl) hCME hOTE hNo0 hTr
  have hOTB := noFailStep_preserves_workerOuterTaskInv hOTA (.inl ⟨rfl, rfl, rfl⟩) hT1Ne0 hAlA.n0_le hCMA hStep1
  have hLtA := traceOwned_owner_lt hInvEnter.wf hNo0 hLtE hTr
  have hLtB := traceOwned_owner_lt hInvA.wf (fun p hp => by simp only [List.mem_singleton] at hp; rw [hp]; exact hT1Ne0) hLtA
    (.cons hStep1 (.nil _ _))
  obtain ⟨fp₁, hFP1, hOwn1, hSem1, hW1, hR1⟩ := step_extract_footprint_and_outer hInvA hAlA hOTA hT1Ne0 hStep1
  obtain ⟨fp₂, hFP2, hOwn2, hSem2, hW2, hR2⟩ := step_extract_footprint_and_outer hInvB hAlB hOTB hT2Ne0 hStep2
  have hT1Pos : 1 ≤ tid₁.id := by have : tid₁.id ≠ 0 := fun h => hT1Ne0 (by cases tid₁; simp_all); omega
  have hT2Pos : 1 ≤ tid₂.id := by have : tid₂.id ≠ 0 := fun h => hT2Ne0 (by cases tid₂; simp_all); omega
  have hw1Lt : ownerA tid₁ < D.iters.length := by
    have := hLtA tid₁.id hT1Pos (noFailStep_tid_lt hStep1); rwa [show TaskId.mk tid₁.id = tid₁ by cases tid₁; rfl] at this
  have hw2Lt : updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ < D.iters.length := by
    have := hLtB tid₂.id hT2Pos (noFailStep_tid_lt hStep2); rwa [show TaskId.mk tid₂.id = tid₂ by cases tid₂; rfl] at this
  refine ⟨fp₁, fp₂, hFP1, hFP2, stepDisjoint_of_outer_disj hInvA hSpA hAlA hT1Ne0 hT2Ne0 hStep1 hStep2 hGt hOwn1 hOwn2 ?_ ?_ ?_⟩
  · intro id key hLt0 hW1'
    obtain ⟨acc₁, hAW1, _, _⟩ := hW1 id key hLt0 hW1'
    refine ⟨fun hR2' => ?_, fun hW2' => ?_⟩
    · obtain ⟨acc₂, _, _, _⟩ := hR2 id key hLt0 hR2'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inl hAW1) (fun _ h => by cases h)
    · obtain ⟨acc₂, _, _, _⟩ := hW2 id key hLt0 hW2'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inl hAW1) (fun _ h => by cases h)
  · intro id key hLt0 hW2'
    obtain ⟨acc₂, hAW2, _, _⟩ := hW2 id key hLt0 hW2'
    refine ⟨fun hR1' => ?_, fun hW1' => ?_⟩
    · obtain ⟨acc₁, _, _, _⟩ := hR1 id key hLt0 hR1'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inr hAW2) (fun _ h => by cases h)
    · obtain ⟨acc₁, _, _, _⟩ := hW1 id key hLt0 hW1'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inr hAW2) (fun _ h => by cases h)
  · refine sem_disj_of_fresh_ptrs (N₀ := stPre.heap.allocs.length)
      (N_A := csA.shared.heap.allocs.length) (N_B := csB.shared.heap.allocs.length) (aoA := aoA)
      (w₁ := ownerA tid₁) (w₂ := updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂) (by omega) ?_ ?_
    · intro p hp
      obtain ⟨env, k, cond, hAt, hRel⟩ := hSem1 p hp
      have hWf := hInvA.wf _ (List.mem_of_getElem? hAt); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      have hB := hInvA.tasks_bound _ (List.mem_of_getElem? hAt)
      have hO := (hOSA.tasks_onlySem tid₁.id _ hT1Pos hAt).1
      rw [show TaskId.mk tid₁.id = tid₁ by cases tid₁; rfl] at hO
      exact checkOnlySemVars_ptrs_fresh hWf.1 hB.1 hO hRel p hp
    · intro p hp
      obtain ⟨env, k, cond, hAt, hRel⟩ := hSem2 p hp
      have hWf := hInvB.wf _ (List.mem_of_getElem? hAt); simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf
      have hB := hInvB.tasks_bound _ (List.mem_of_getElem? hAt)
      have hO := (hOSB.tasks_onlySem tid₂.id _ hT2Pos hAt).1
      rw [show TaskId.mk tid₂.id = tid₂ by cases tid₂; rfl] at hO
      obtain ⟨id, hBk, hGe, _, hOwn⟩ := checkOnlySemVars_ptrs_fresh hWf.1 hB.1 hO hRel p hp
      exact ⟨id, hBk, hGe, hOwn⟩

/-- Mode-2 (pipelined semaphore) adjacent-inversion swap oracle. -/
private theorem prefixLoopMatch_invSwapOracle_mode2 {ctx : SimCtx} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    (pi : PipelinedLoopInfo ctx pm.r pm.sa pm.sfi pm.sci pm.live pm.rawLoopBody pm.s1Body envPre pm.loopEnvRaw stPre pm.stRaw)
    {iv : Interval} {step : Int} {iters : List Int} {k : List KontFrame}
    (hInvEnter : ConcStepInv (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
      stPre ⟨0⟩ envPre k sym bodyOpt iters))
    (hBndPure : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max))
    (hStpPure : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step)
    (hStepPos : 0 < step) (hIt : loopIters iv step = some iters) (hItGt : iters.length > 1)
    (hNotSerial : ctx.fp.isStaticSerialLoop pm.r = false) :
    InvSwapOracle ctx.opEnv
      (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
        stPre ⟨0⟩ envPre k sym bodyOpt iters)
      (fun t => t.id - 1) := by
  obtain ⟨mb⟩ := mode2_pipeSemSpec pm pi hBndPure hStpPure hIt hItGt
  let oc := mkOracleLoopCtx_mode2 pm pi mb
  obtain ⟨hLB_raw, hStep_raw⟩ := prefixLoopMatch_eval_lb_step_raw pm hBndPure hStpPure
  obtain ⟨hSimPar, hOmvPar⟩ := pm.hInvLoopOfLB iv hLB_raw
  have hDPF : pm.sci.dataParallel = false := by
    rcases pm.hScCV.mode_trichotomy with h | h | h
    · exact h.1
    · have := pi.hS2; omega
    · exact h.1
  let D : DisjCtx oc :=
    { sciRoot := pm.sci, hSciRoot := pm.hSci, hScCV := pm.hScCV, hNotSerial := hNotSerial,
      loopEnvRaw := pm.loopEnvRaw, done := pm.done, stPre := stPre, iv := iv, step := step, iters := iters,
      hN0Eq := rfl, hSimPar := hSimPar, hLCPar := pm.hLCPar, hOmvPar := hOmvPar,
      hLB := hLB_raw, hStep := hStep_raw, hStepPos := hStepPos, hIters := hIt,
      hAllocCompat := pm.hOuterMap.alloc_compat, hMode := .inr ⟨mb.ps, rfl, hDPF, pi.hS2, mb.hS⟩ }
  obtain ⟨hSpE, hAlE, hCME, hLtE, _⟩ := spawnParallelLoop_enter_invs pm hInvEnter
  have hStE := mb.hEnterInv (k := k)
  have hOTE := workerOuterTaskInv_of_enter_mode2 pm pi mb hBndPure hStpPure (k := k)
  have hEnvEq : (fun w => pm.loopEnvRaw.set sym (.int (iters.getD w 0))) = D.envRawRoot := by
    funext w; simp [DisjCtx.envRawRoot, D, oc, mkOracleLoopCtx_mode2, pm.hSymEq]
  rw [hEnvEq] at hOTE
  intro prefSteps csA csB csC prefKeys ownerA tid₁ tid₂ isPar₁ isPar₂ hNo0 hT1Ne0 hT2Ne0 hTr hStep1 hStep2 hGt
  have hInvA := noFailTrace_preserves_stepInv hInvEnter hTr.toTrace
  have hInvB := noFailStep_preserves_stepInv hInvA hStep1
  have hSpA := traceOwned_preserves_workerSpawnInv hInvEnter (mb.hM ▸ hSpE) hNo0 hTr
  obtain ⟨aoA, hAlA⟩ := traceOwned_preserves_workerAllocInv hInvEnter hAlE hNo0 hTr
  have hAlB := noFailStep_preserves_workerAllocInv hInvA hAlA hStep1 hT1Ne0
  have hOMA := traceOwned_preserves_outerMetaInv hInvEnter hAlE (outerMetaInv_refl le_rfl) hNo0 hTr
  have hOMB := noFailStep_preserves_outerMetaInv hInvA hAlA hOMA hT1Ne0 hStep1
  have hOMAB := noFailStep_preserves_outerMetaInv hInvA hAlA (outerMetaInv_refl hAlA.n0_le) hT1Ne0 hStep1
  have hCMA := traceOwned_preserves_concCoordMapInRange hCME hNo0 hTr
  obtain ⟨aoStA, phaseA, hStA, hOTA⟩ := traceOwned_preserves_workerOuterTaskInv_mode2 (oc := oc) rfl hInvEnter (mb.hM ▸ hSpE) hStE hCME hOTE hNo0 hTr
  obtain ⟨phaseB, hStB, hPhRel⟩ := noFailStep_preserves_workerStageInv hInvA hSpA hStA hStep1 hT1Ne0
  have hOTB := noFailStep_preserves_workerOuterTaskInv hOTA
    (.inr ⟨mb.ps, aoStA, _, phaseA, phaseB, rfl, rfl, rfl, hStA, hStB, hPhRel⟩) hT1Ne0 hStA.n0_le hCMA hStep1
  have hLtA := traceOwned_owner_lt hInvEnter.wf hNo0 hLtE hTr
  have hLtB := traceOwned_owner_lt hInvA.wf (fun p hp => by simp only [List.mem_singleton] at hp; rw [hp]; exact hT1Ne0) hLtA
    (.cons hStep1 (.nil _ _))
  obtain ⟨fp₁, hFP1, hOwn1, hSem1, hW1, hR1⟩ := step_extract_footprint_and_outer hInvA hAlA hOTA hT1Ne0 hStep1
  obtain ⟨fp₂, hFP2, hOwn2, hSem2, hW2, hR2⟩ := step_extract_footprint_and_outer hInvB hAlB hOTB hT2Ne0 hStep2
  have hT1Pos : 1 ≤ tid₁.id := by have : tid₁.id ≠ 0 := fun h => hT1Ne0 (by cases tid₁; simp_all); omega
  have hT2Pos : 1 ≤ tid₂.id := by have : tid₂.id ≠ 0 := fun h => hT2Ne0 (by cases tid₂; simp_all); omega
  have hw1Lt : ownerA tid₁ < D.iters.length := by
    have := hLtA tid₁.id hT1Pos (noFailStep_tid_lt hStep1); rwa [show TaskId.mk tid₁.id = tid₁ by cases tid₁; rfl] at this
  have hw2Lt : updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ < D.iters.length := by
    have := hLtB tid₂.id hT2Pos (noFailStep_tid_lt hStep2); rwa [show TaskId.mk tid₂.id = tid₂ by cases tid₂; rfl] at this
  have hMode2Ord : ∀ {stmt₁ env₁ k₁ stmt₂ env₂ k₂} {t₁? t₂? : Option (StageTag oc)},
      csA.tasks[tid₁.id]? = some (.running stmt₁ env₁ k₁) → stmtIsRW stmt₁ = true →
      csB.tasks[tid₂.id]? = some (.running stmt₂ env₂ k₂) → stmtIsRW stmt₂ = true →
      (∀ t₁, t₁? = some t₁ → (some phaseA).map (· (ownerA tid₁)) = some (2 * t₁.s + 1)) →
      (∀ t₂, t₂? = some t₂ → (some phaseB).map (· (updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂)) = some (2 * t₂.s + 1)) →
      ∀ ps, oc.pipe? = some ps →
        ownerA tid₁ - updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ < ps.S ∧
        ∀ t₁ t₂, t₁? = some t₁ → t₂? = some t₂ → t₁.s < t₂.s := by
    intro stmt₁ env₁ k₁ stmt₂ env₂ k₂ t₁? t₂? hAt1 hRW1 hAt2 hRW2 hPh1Fn hPh2Fn ps hPipe
    injection hPipe with hPsEq; subst ps
    have hRWOr : ∀ {s}, stmtIsRW s = true → (∃ op ins outs sc a, s = .callStmt op ins outs sc a) ∨
        (∃ cid s' sx d dx p, s = .copyStmt cid s' sx d dx p) := fun {s} h => by
      cases s <;> simp [stmtIsRW] at h
      · exact .inl ⟨_, _, _, _, _, rfl⟩
      · exact .inr ⟨_, _, _, _, _, _, rfl⟩
    obtain ⟨s₁, hs1, hw1M, hPhA1, _⟩ := workerStageInv_active_rw_stage_single hStA hT1Ne0 hAt1 (hRWOr hRW1)
    obtain ⟨s₂, hs2, _, hPhB2, _⟩ := workerStageInv_active_rw_stage_single hStB hT2Ne0 hAt2 (hRWOr hRW2)
    have hPh1Le := hPhRel.self_le
    have hSM := hStB.stage_mono (ownerA tid₁) (updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂) s₁ hGt hw1M hs1 (by omega)
    have hWin : ownerA tid₁ - updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂ < mb.ps.S := by
      by_contra hGe
      have := hStB.bp_mono (ownerA tid₁) (updateOwner ownerA tid₁ csA.tasks.length csB.tasks.length tid₂) (by omega) hw1M (by omega)
      omega
    refine ⟨hWin, fun t₁ t₂ ht1 ht2 => ?_⟩
    have hE1 := hPh1Fn t₁ ht1; simp only [Option.map_some, Option.some.injEq] at hE1
    have hE2 := hPh2Fn t₂ ht2; simp only [Option.map_some, Option.some.injEq] at hE2
    omega
  refine ⟨fp₁, fp₂, hFP1, hFP2, stepDisjoint_of_outer_disj hInvA hSpA hAlA hT1Ne0 hT2Ne0 hStep1 hStep2 hGt hOwn1 hOwn2 ?_ ?_ ?_⟩
  · intro id key hLt0 hW1'
    obtain ⟨acc₁, hAW1, hPh1, _, _, _, hAt1, hRW1⟩ := hW1 id key hLt0 hW1'
    refine ⟨fun hR2' => ?_, fun hW2' => ?_⟩
    · obtain ⟨acc₂, _, hPh2, _, _, _, hAt2, hRW2⟩ := hR2 id key hLt0 hR2'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inl hAW1)
        (hMode2Ord hAt1 hRW1 hAt2 hRW2 hPh1 hPh2)
    · obtain ⟨acc₂, _, hPh2, _, _, _, hAt2, hRW2⟩ := hW2 id key hLt0 hW2'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inl hAW1)
        (hMode2Ord hAt1 hRW1 hAt2 hRW2 hPh1 hPh2)
  · intro id key hLt0 hW2'
    obtain ⟨acc₂, hAW2, hPh2, _, _, _, hAt2, hRW2⟩ := hW2 id key hLt0 hW2'
    refine ⟨fun hR1' => ?_, fun hW1' => ?_⟩
    · obtain ⟨acc₁, _, hPh1, _, _, _, hAt1, hRW1⟩ := hR1 id key hLt0 hR1'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inr hAW2)
        (hMode2Ord hAt1 hRW1 hAt2 hRW2 hPh1 hPh2)
    · obtain ⟨acc₁, _, hPh1, _, _, _, hAt1, hRW1⟩ := hW1 id key hLt0 hW1'
      exact D.outerAccess_disjoint hw1Lt hw2Lt hGt hLt0 hOMB (acc₁.transportHeap hLt0 hOMAB) acc₂ (.inr hAW2)
        (hMode2Ord hAt1 hRW1 hAt2 hRW2 hPh1 hPh2)
  · exact workerStageInv_sem_disj hInvA hSpA hStA hT1Ne0 hT2Ne0 hStep1 hStep2 hGt hSem1 hSem2

/-- **Main Adjacent-Inversion Disjointness Oracle**: for any parallel or pipelined loop matched by
    `PrefixLoopMatch` that spawns `iters.length > 1` concurrent workers (`mw > 1`), every reachable
    adjacent inversion `(w₁ > w₂)` is `StepDisjoint`. -/
theorem prefixLoopMatch_invSwapOracle {ctx : SimCtx} {sym : Var} {mwE : Expr}
    {bounds : IntervalExpr} {stepE? : Option Expr} {bodyOpt : Stmt} {envPre : Env} {stPre : RuntimeState}
    (pm : PrefixLoopMatch ctx sym mwE bounds stepE? bodyOpt envPre stPre)
    {k : List KontFrame} {mw step : Int} {iv : Interval} {iters : List Int} {sh₁ sh₂ sh₃ : RuntimeState}
    (hInvBefore : ConcStepInv ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩)
    (hMw : evalIntExpr ctx.opEnv.exprFns
      (ConcState.mk [.running (.loop sym mwE bounds stepE? bodyOpt) envPre k] stPre).isTaskDone envPre stPre mwE = .ok (mw, sh₁))
    (hBnd : evalIntervalExpr ctx.opEnv.exprFns
      (ConcState.mk [.running (.loop sym mwE bounds stepE? bodyOpt) envPre k] stPre).isTaskDone envPre sh₁ bounds = .ok (iv, sh₂))
    (hStp : evalOptIntExpr ctx.opEnv.exprFns
      (ConcState.mk [.running (.loop sym mwE bounds stepE? bodyOpt) envPre k] stPre).isTaskDone envPre sh₂ stepE? 1 = .ok (step, sh₃))
    (hIt : loopIters iv step = some iters)
    (hMwGt : mw > 1) (hItGt : iters.length > 1) :
    InvSwapOracle ctx.opEnv
      (spawnParallelLoop ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
        sh₃ ⟨0⟩ envPre k sym bodyOpt iters)
      (fun t => t.id - 1) := by
  let csBefore : ConcState := ⟨[.running (.loop sym mwE bounds stepE? bodyOpt) envPre k], stPre⟩
  have hWf0 := hInvBefore.wf _ List.mem_cons_self
  simp only [TaskStatus.syncWellFormed, stmtSyncWellFormed, Bool.and_eq_true] at hWf0
  have hSh1 : sh₁ = stPre := (evalIntExpr_rel_ok hWf0.1.1.1.1 (envValRel_refl _) hMw).1; subst sh₁
  have hSh2 : sh₂ = stPre := (evalIntervalExpr_rel_ok hWf0.1.1.1.2 (envValRel_refl _) hBnd).1; subst sh₂
  have hSh3 : sh₃ = stPre := (evalOptIntExpr_rel_ok hWf0.1.1.2 (envValRel_refl _) hStp).1; subst sh₃
  have hInvEnter := noFailStep_preserves_stepInv hInvBefore (.step_loop_parallel (cs := csBefore) (tid := ⟨0⟩) rfl hMw hBnd hStp hIt hMwGt hItGt)
  have hStepPos : 0 < step := by
    unfold loopIters at hIt
    split at hIt; · cases hIt
    · split at hIt; · omega
      · injection hIt with hEq; subst hEq; simp at hItGt
  have hPureOfEval : ∀ {td : TaskId → Bool} {e : Expr} {stA : RuntimeState} {n : Int},
      isPureExpr e = true →
      evalIntExpr ctx.opEnv.exprFns td envPre stA e = .ok (n, stA) →
      evalPureInt ctx.opEnv.exprFns envPre e = .ok n := fun {td} {e} {stA} {n} hP hEv => by
    unfold evalIntExpr at hEv; rw [evalExpr_eq_evalPureExpr hP] at hEv
    unfold evalPureInt
    cases hE : evalPureExpr ctx.opEnv.exprFns envPre e with
    | error _ => simp [hE, bind, Except.bind, Except.map] at hEv
    | ok rv =>
      cases rv <;> simp [hE, bind, Except.bind, Except.map] at hEv ⊢
      exact hEv
  have hBndPure : evalPureInterval ctx.opEnv.exprFns envPre bounds = .ok (some iv.min, some iv.max) := by
    unfold evalIntervalExpr at hBnd; simp only [bind, Except.bind] at hBnd
    cases hMin : bounds.min with
    | none => simp [hMin] at hBnd
    | some eLo =>
      cases hMax : bounds.max with
      | none => simp [hMin, hMax] at hBnd
      | some eHi =>
        simp only [hMin, hMax] at hBnd
        cases h1 : evalIntExpr ctx.opEnv.exprFns csBefore.isTaskDone envPre stPre eLo with
        | error _ => rw [h1] at hBnd; cases hBnd
        | ok p1 =>
          rcases p1 with ⟨lo, st1⟩; rw [h1] at hBnd; dsimp only at hBnd
          cases h2 : evalIntExpr ctx.opEnv.exprFns csBefore.isTaskDone envPre st1 eHi with
          | error _ => rw [h2] at hBnd; cases hBnd
          | ok p2 =>
            rcases p2 with ⟨hi, st2⟩; rw [h2] at hBnd; simp only [Except.ok.injEq, Prod.mk.injEq] at hBnd
            have hP := hWf0.1.1.1.2; simp only [isPureIntervalExpr, hMin, hMax, Bool.and_eq_true] at hP
            have hSt1 : st1 = stPre := (evalIntExpr_rel_ok hP.1 (envValRel_refl _) h1).1; subst st1
            have hSt2 : st2 = stPre := (evalIntExpr_rel_ok hP.2 (envValRel_refl _) h2).1; subst st2
            rw [evalPureInterval_iff]; simp only [hMin, hMax, OptEndpointEval, ← hBnd.1]
            exact ⟨hPureOfEval hP.1 h1, hPureOfEval hP.2 h2⟩
  have hStpPure : evalPureInt ctx.opEnv.exprFns envPre pm.sa.step = .ok step := by
    rw [pm.hStpEq] at hStp hWf0; unfold evalOptIntExpr at hStp; dsimp only at hStp
    exact hPureOfEval hWf0.1.1.2 hStp
  have hNotSerial : ctx.fp.isStaticSerialLoop pm.r = false := by
    unfold FoldedPipeline.isStaticSerialLoop FoldedPipeline.effectiveMaxWorkersAt
    rw [pm.hSci]; dsimp only; rw [pm.hMwEq] at hMw
    cases hMW : pm.sci.effectiveMaxWorkers with
    | const c =>
      rw [hMW] at hMw; simp only [evalIntExpr, evalExpr] at hMw
      injection hMw with hPair; injection hPair with hC _; subst hC
      cases c with
      | ofNat n => cases n with | zero => rfl | succ m => cases m with | zero => (change (1 : Int) > 1 at hMwGt; omega) | succ _ => rfl
      | negSucc _ => rfl
    | _ => rfl
  rcases pm.mode with ⟨hDP, hSync0⟩ | ⟨⟨pi⟩⟩
  · exact @prefixLoopMatch_invSwapOracle_mode1 _ _ _ _ _ _ _ _ pm _ _ _ _ hInvEnter hBndPure hStpPure hStepPos hIt hNotSerial hDP hSync0
  · exact @prefixLoopMatch_invSwapOracle_mode2 _ _ _ _ _ _ _ _ pm pi _ _ _ _ hInvEnter hBndPure hStpPure hStepPos hIt hItGt hNotSerial

end Slinky.Builder
